"""One definition of a product moment across fixed-order and shower records."""
from copy import deepcopy
import json

import numpy as np
import pytest

from maxent_upgrade import MomentAccumulator, book_targets, fit_targets, load_moments, merge_bookings, profile_w
from maxent_upgrade.cli import main
from maxent_upgrade.nnlojet import _measurements


def calculation():
    return dict(
        config=dict(
            born={"y": dict(range=[-1., 1.], map="lin")},
            recoil={"pt": dict(range=[1., 4.], map="log", transition="windowed",
                               profile=dict(a=1., b=2.))},
            mixed={"yp": dict(observables=["y", "pt"], n=3, include_rate=False,
                              profile={"pt": "inherit"})},
            moment_selection=False, L2=0.),
        axes={"pt": "ptz", "y": "yz"},
        degrees={"y": [2], "pt": [1, 3], "yp": [[1, 0], [2, 1]]})


def test_weighted_single_axis_product_across_all_interfaces(tmp_path):
    setup = calculation()
    config, degrees = setup["config"], setup["degrees"]
    original = deepcopy(setup)
    x = np.linspace(-1., 1., 800)
    y = np.sin(29.*x)
    pt = 2.1 + 1.95*x
    window = profile_w(pt, 1., 2., 4.)
    prior = dict(pt=pt, y=y, weight=np.full(len(pt), 1.))
    # T_0 is constant. Its window still selects the recoil region.
    weights = np.exp(.4*y*window)
    scale = weights*np.exp(-.25*y*window)
    records = dict(prior, weight=weights, weight_scales=[weights, scale])
    labels, native = _measurements(setup)
    assert "yp:T1,0" in labels
    assert "yz 1 1 -1 1 0 0 0 0 0 0\nptz 0 2 1 4 0 0 1 2 4 0" in native
    book = MomentAccumulator(config, job_id="prior", degrees=degrees)
    book.fill_groups(np.arange(len(pt)), prior, weights)
    assert labels == book.raw_labels
    grouped = merge_bookings([book]).targets()
    targets = book_targets(records, config, degrees=degrees)
    assert setup == original
    for table in (grouped, targets):
        row = next(r for r in table["moments"] if list(np.atleast_1d(r["degree"])) == [1, 0])
        assert row["value"] == pytest.approx(np.average(y, weights=window*weights))
        assert table["rates"]["yp"]["value"] == pytest.approx(np.average(window, weights=weights))
        result = fit_targets(prior, json.loads(json.dumps(table)))
        assert result.central.report["feature_names"].count("pt_rate") == 1
        assert "yp_rate" not in result.central.report["feature_names"]
        np.testing.assert_allclose(result.central.weights, weights/weights.sum(), atol=1.e-11)
    np.testing.assert_allclose(result.weights["scale"][0], scale/scale.sum(), atol=1.e-11)
    source, sample, degrees_file, out = [tmp_path / f for f in
                                        ("model.json", "records.npz", "degrees.json", "targets.json")]
    source.write_text(json.dumps(config))
    degrees_file.write_text(json.dumps(degrees))
    np.savez(sample, **records)
    main(["moments", str(source), str(sample), str(out), "--degrees", str(degrees_file)])
    assert json.loads(out.read_text()) == targets


@pytest.mark.parametrize("invalid", [[0, 0], [-1, 1], [1, 4], [False, 1], [1., 0], [1, 2, 3]])
def test_invalid_degree_fails_in_booking_and_fit(invalid):
    setup = calculation()
    setup["degrees"]["yp"] = [invalid]
    with pytest.raises(ValueError, match="degree pair"):
        _measurements(setup)
    with pytest.raises(ValueError, match="degree pair"):
        fit_targets({}, dict(config=setup["config"],
                             moments=[dict(observable="yp", degree=invalid, value=.02)]))


def test_joint_recoil_window_is_explicit():
    setup = calculation()
    spec = setup["config"]["mixed"]["yp"]
    del spec["profile"]
    with pytest.raises(ValueError, match="inherit"):
        _measurements(setup)
    spec["profile"] = {"pt": None}
    labels, native = _measurements(setup)
    assert "yp:window" not in labels
    assert "ptz 0 2 1 4 0 0 0 0 0 0" in native


def test_jet_products_keep_their_booked_map(capsys):
    _, config = load_moments("zj", check_seam=False)
    setup = dict(config=config, axes={key: key for key in ("mll", "y_abs", "ptj1", "ptj2")})
    labels, native = _measurements(setup)
    assert "ptj1 1 2 30 1000 0 0 30 60 1000 0" in native
    assert "ptj1 1 2 10 1000 0 0 30 60 1000 0" in native
    assert "ptj1_x_ptj2:window" in labels
    main(["inspect", "zj"])
    report = capsys.readouterr().out.split("joint ptj1_x_ptj2")[-1]
    assert "10" in report and "1000" in report and "30" in report and "60" in report


def test_linear_angular_window_keeps_the_exact_map_in_saved_tables(tmp_path):
    c = np.linspace(-1., 1., 600)
    prior = dict(angle=1 + c, weight=np.ones_like(c))
    config = dict(recoil={"angle": dict(range=[0., 2.], map="lin", transition="windowed",
                                        profile=dict(a=.3, b=.4, c=1.6, d=1.7))},
                  moment_selection=False)
    setup = dict(config=config, axes={"angle": "one_plus_cos"}, orders=1)
    assert "one_plus_cos 1 1 0 2 " in _measurements(setup)[1]
    job = MomentAccumulator(config, job_id="angular", orders=1)
    job.fill_groups(np.arange(len(c)), prior, prior["weight"])
    path = tmp_path / "job.npz"
    job.save(path)
    # Each ramp is quintic in log(1+c). The two ramps have different
    # logarithmic widths, so this weighted mean need not vanish.
    expected = np.average(c, weights=profile_w(c + 1., .3, .4, 1.6, 1.7))
    for table in (book_targets(prior, config, orders=1), merge_bookings([path]).targets()):
        assert table["config"]["recoil"]["angle"]["soft_lo"] == 0.
        assert table["moments"][0]["value"] == pytest.approx(expected, abs=1.e-13)
        row = fit_targets(prior, table).constraint_checks["central"][1]
        assert row["prior"] == pytest.approx(np.mean(c * profile_w(c + 1., .3, .4, 1.6, 1.7)), abs=1.e-13)


def test_original_products_keep_declared_interval_when_single_used_old_floor():
    from maxent_upgrade import compute_fo_moments, joint_moment_residuals, upgrade

    x = np.linspace(-.91, .91, 401)
    y = .4 + .55*np.sin(31*x)
    weights = np.ones_like(x)
    prior = dict(x=x, y=y, weight=weights)
    window = dict(a=.1, b=.2, c=1.)
    config = dict(born=dict(y=dict(map="lin", range=[-1., 1.])),
                  recoil=dict(x=dict(map="lin", range=[-1., 1.], profile=window, transition="windowed")),
                  mixed=dict(yx=dict(observables=["y", "x"], profile={"x": window}, n=1,
                                     include_rate=False)), moment_selection=False)
    w = profile_w(x, **window)
    # Historically only the one-dimensional map used this lower endpoint.
    single = 2*(x - 1.e-6)/(1 - 1.e-6) - 1.
    rate = dict(value=w.mean())
    table = dict(config=config, rates=dict(x=rate, yx=rate), moments=[
        dict(observable="y", degree=1, value=y.mean()),
        dict(observable="x", degree=1, value=np.average(single, weights=w)),
        dict(observable="yx", degree=[1, 1], value=np.average(y*x, weights=w))])
    fit = fit_targets(prior, table)
    np.testing.assert_allclose(fit.central.weights, weights/len(x), atol=1.e-12, rtol=0.)
    booked = compute_fo_moments(prior, config, n_max=1)
    np.testing.assert_allclose(booked["recoil"]["x"]["window_values"], [np.average(x, weights=w)])
    q = upgrade(prior, booked, config).weights
    np.testing.assert_allclose(q, weights/len(x), atol=1.e-12, rtol=0.)
    assert joint_moment_residuals(prior, q, booked, config)["yx"]["moments"][0]["residual"] == pytest.approx(0.)


@pytest.mark.parametrize("variation", [False, True])
def test_conflicting_shared_window_fraction_is_rejected(variation):
    setup = calculation()
    x = np.linspace(0., 1., 250)
    events = dict(pt=.3 + 3.4*x, y=np.sin(x), weight=np.ones_like(x), weight_scales=[1 + x*0, 1 + x])
    table = book_targets(events, setup["config"], degrees=setup["degrees"])
    changed = table["variations"]["scale"][0] if variation else table
    changed["rates"]["yp"]["value"] *= .8
    with pytest.raises(ValueError, match="same window fraction"):
        fit_targets(events, table)


@pytest.mark.parametrize("profile", [False, [], {}, ""])
def test_malformed_window_cannot_disable_a_measurement(profile):
    setup = calculation()
    setup["config"]["mixed"]["yp"]["profile"]["pt"] = profile
    with pytest.raises(ValueError, match="window"):
        _measurements(setup)


def test_missing_product_map_means_the_declared_axis_map():
    from maxent_upgrade import compute_fo_moments
    x = np.linspace(1., 4., 401)
    records = dict(x=x, y=x[::-1], weight=np.ones_like(x))
    config = dict(born={name: dict(range=[1., 4.], map="lin") for name in ("x", "y")},
                  mixed=dict(xy=dict(observables=["x", "y"], n=1,
                                     range={"x": [1., 4.], "y": [1., 4.]})))
    block = compute_fo_moments(records, config, n_max=1)["mixed"]["xy"]
    assert block["values"][1, 1] == pytest.approx(-.335)
    portable = book_targets(records, config, orders=1)
    assert portable["moments"][-1]["value"] == pytest.approx(-.335)


@pytest.mark.parametrize("axes", [None, "yp", ["y", "y"], ["y", []], ["", "pt"]])
def test_product_requires_two_distinct_column_names(axes):
    setup = calculation()
    setup["config"]["mixed"]["yp"]["observables"] = axes
    with pytest.raises(ValueError, match="yp: observables"):
        _measurements(setup)


def test_missing_maximum_product_degree():
    setup = calculation()
    del setup["config"]["mixed"]["yp"]["n"]
    with pytest.raises(ValueError, match="yp: specify the maximum joint degree n"):
        _measurements(setup)


@pytest.mark.parametrize("fields, message", [
    ({"moments": None}, "moments must be a list"),
    ({"moments": [{"degree": 1, "value": 1.}]}, "observable ID"),
    ({"moments": [{"observable": "y", "value": .1}]}, "degree"),
    ({"moments": [{"observable": "y", "degree": 1}]}, "normalized value"),
    ({"rates": 0.1}, "rates must map"),
    ({"variations": []}, "variations must map"),
])
def test_bad_user_table_explains_field(fields, message):
    table = dict(config=dict(born={"y": dict(range=[0., 2.], map="lin")}),
                 moments=[dict(observable="y", degree=1, value=.1, error=.002)])
    table.update(fields)
    with pytest.raises(ValueError, match=message):
        fit_targets(dict(weight=np.ones(3), y=np.arange(3.)), table)
