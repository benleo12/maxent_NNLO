"""The portable target table is the user-facing definition of each fitted moment."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from maxent_upgrade import book_targets, fit_targets, released
from maxent_upgrade.cli import main


def inputs():
    x = np.linspace(-1, 1, 400)
    y = np.sin(14 * x)
    # Independent integration records, including signed contributions.
    w = np.where(np.arange(len(x)) % 4 == 0, -0.2, 1.0) * np.exp(0.3 * x + 0.2 * x * y)
    prior = dict(weight=1 + x[::2] / 10, x=x[::2], y=y[::2], event_id=np.arange(0, len(x), 2))
    fo = dict(x=x, y=y, weight=w, weight_scales=np.stack([w, w * (1.1 + 0.05 * x), 0.9 * w]),
              scale_labels=np.array(["central", "up", "down"]))
    config = {"born": {"x": {"range": [-1, 1], "map": "lin"}},
              "mixed": {"xy": {"observables": ["x", "y"], "range": {"x": [-1, 1], "y": [-1, 1]},
                               "map": {"x": "lin", "y": "lin"}, "n": 2}}, "moment_selection": False}
    return prior, fo, config


def test_signed_records_to_portable_targets_to_ordered_weights(tmp_path):
    prior, fo, config = inputs()
    cfg, sample, targets, showers, dest = [tmp_path / name for name in (
        "maps.json", "integration.npz", "targets.json", "prior.npz", "weighted.npz")]
    cfg.write_text(json.dumps(config))
    np.savez(sample, **fo)
    np.savez(showers, **prior)
    main(["moments", str(cfg), str(sample), str(targets), "--orders", "2", "--cross-section", "12.4",
          "--selection", "fiducial example"])
    table = json.loads(targets.read_text())
    assert table["selection"] == "fiducial example"
    table["moments"].reverse()
    for member in table["variations"]["scale"]:
        member["moments"].reverse()
    targets.write_text(json.dumps(table))
    main(["fit", str(showers), str(targets), str(dest)])
    with np.load(dest) as d:
        for name in prior:
            np.testing.assert_array_equal(d[name], prior[name])
        assert d["weight_scale"].shape == (2, len(prior["x"]))
        np.testing.assert_array_equal(d["labels_scale"], ["up", "down"])
        np.testing.assert_allclose(d["weight_scale"].sum(axis=1), 12.4 * fo["weight_scales"][1:].sum(axis=1) / fo["weight"].sum())
        assert d["weight_normalization"] == "pb"
        assert np.isclose(d["weight_upgraded"].sum(), 12.4)
        for original, result in zip(fo["weight_scales"], [d["weight_upgraded"], *d["weight_scale"]]):
            assert (result > 0).all()
            for f in (lambda x, y: x, lambda x, y: 2*x*x-1, lambda x, y: x*(2*y*y-1)):
                assert np.isclose(np.average(f(fo["x"], fo["y"]), weights=original),
                                  np.average(f(prior["x"], prior["y"]), weights=result), atol=1e-4)
    old = dest.read_bytes()
    with pytest.raises(SystemExit):
        main(["fit", str(showers), str(targets), str(dest)])
    assert dest.read_bytes() == old


def test_fixed_degrees_without_synthetic_error_or_cross_section():
    prior, fo, config = inputs()
    table = book_targets(fo, config, orders=2)
    for record in [table, *table["variations"]["scale"]]:
        for row in record["moments"]:
            del row["error"], row["stat_error"]
    fit = fit_targets(prior, table)
    out = fit.arrays()
    assert fit.central.chosen_moments == {"x": 2, "xy": 4}
    assert np.isnan(fit.central.max_pull)
    assert out["weight_normalization"] == "unit_area"
    assert "cross_section_upgraded_pb" not in out
    assert json.loads(str(out["provenance_json"]))["target_cross_section_pb"] is None
    np.testing.assert_allclose(out["weight_scale"].sum(axis=1), 1.)
    table["config"]["moment_selection"] = True
    with pytest.raises(ValueError, match="supply error"):
        fit_targets(prior, table)


@pytest.mark.parametrize("change,problem", [
    (lambda t: t["moments"][0].update(observable="unknown"), "undefined observable"),
    (lambda t: t["moments"].append(t["moments"][0]), "duplicate moment"),
    (lambda t: t["moments"][0].update(degree=0), "positive integer"),
    (lambda t: t["moments"][0].update(value=2), "outside prior support"),
    (lambda t: t["moments"][0].update(error=-1), "out of range"),
    (lambda t: t["config"]["born"]["x"].update(map="bw"), "pole mass"),
    (lambda t: t["config"]["born"]["x"].update(units_typo=True), "unrecognized"),
    (lambda t: t["variations"]["scale"][0]["moments"].pop(), "match the central"),
    (lambda t: t["variations"]["scale"][0].update(config={"born": {}}), "unrecognized variation"),
])
def test_reject_ambiguous_or_unmatched_inputs(change, problem):
    prior, fo, config = inputs()
    table = book_targets(fo, config, orders=2)
    change(table)
    with pytest.raises(ValueError, match=problem):
        fit_targets(prior, table)


def test_window_targets_and_alternate_prior_weights():
    prior, fo, _ = inputs()
    config = {"weight_key": "nominal", "moment_selection": False,
              "recoil": {"pt": {"range": [1, 4], "map": "log",
                                "profile": {"a": 1, "b": 2, "c": 3}, "transition": "windowed"}}}
    fo = dict(pt=2 + 2*fo["x"], nominal=fo["weight"])
    prior = dict(pt=2 + 2*prior["x"], nominal=prior["weight"], scale_up=1 + 0.7 * prior["x"])
    targets = book_targets(fo, config, orders=2)
    targets["variations"] = {"shower": [{"label": "up", "prior_weight_column": "scale_up"}]}
    fit = fit_targets(prior, targets)
    assert fit.weights["shower"].shape == (1, len(prior["nominal"]))
    assert not np.allclose(fit.central.weights, fit.weights["shower"][0])
    no_rates = deepcopy(targets)
    del no_rates["rates"]
    with pytest.raises(ValueError, match="window fraction"):
        fit_targets(prior, no_rates)
    with pytest.raises(ValueError, match="signed weight sum"):
        book_targets(dict(fo, nominal=-fo["nominal"]), config, orders=2)
    with pytest.raises(ValueError, match="signed weight sum"):
        book_targets(dict(fo, pt=np.zeros_like(fo["pt"])), config, orders=2)
    with pytest.raises(ValueError, match="one finite value"):
        book_targets(dict(fo, pt=fo["pt"][:-1]), config)
    with pytest.raises(ValueError, match="row zero"):
        book_targets(dict(fo, weight_scales=[-fo["nominal"]]), config)


@pytest.mark.parametrize("process, folder", [("dy", "own_prior"), ("ggh", "nnlojet_moments")])
def test_public_two_moment_example_matches_released_tables(process, folder):
    example = Path(__file__).resolve().parents[1] / "examples" / folder
    table = json.loads((example / "targets.json").read_text())
    scales = released.table(process)["scales"]
    assert [v["label"] for v in table["variations"]["scale"]] == scales[1:]
    for i, entry in enumerate([table, *table["variations"]["scale"]]):
        target, config = released.load_moments(process, born=["y_abs"], recoil=[], mixed=[], scale=i or None)
        axis = config["born"]["y_abs"]
        assert table["config"]["born"]["y_abs"] == {"map": axis["map"], "range": list(axis["range"])}
        assert entry["cross_section_pb"] == released.cross_section(process, scale=i or None)
        assert [(r["observable"], r["degree"]) for r in entry["moments"]] == [("y_abs", 1), ("y_abs", 2)]
        for key in ("value", "stat_error", "error"):
            expected = target["born"]["y_abs"][key + "s"][:2]
            np.testing.assert_allclose([r[key] for r in entry["moments"]], expected, rtol=1.e-12, atol=0.)


def test_higgs_rapidity_example_predicts_third_moment(tmp_path):
    examples = Path(__file__).resolve().parents[1] / "examples"
    folder = examples / "nnlojet_moments"
    targets = folder / "targets.json"
    setup = json.loads((folder / "calculation.json").read_text())
    table = json.loads(targets.read_text())
    assert table["config"] == setup["config"]
    assert table["selection"] == setup["selection"]
    assert setup["degrees"] == {"y_abs": [1, 2]}
    output = tmp_path / "rapidity.npz"
    main(["fit", str(examples / "data/applications/ggh_prior.npz"), str(targets), str(output)])
    with np.load(output) as events:
        u = np.minimum(events["y_abs"], 4.) / 2. - 1.
        assert json.loads(str(events["moment_degrees_json"])) == setup["degrees"]
        weights = np.vstack([events["weight_upgraded"], events["weight_scale"]])
        assert weights.shape == (7, len(u)) and np.all(weights > 0.)
        for w, row in zip(weights, [table, *table["variations"]["scale"]]):
            assert w.sum() == pytest.approx(row["cross_section_pb"], rel=1.e-12)
            for f, moment in zip((u, 2*u**2 - 1), row["moments"]):
                assert abs(np.average(f, weights=w) - moment["value"]) < moment["stat_error"]
        # The third moment is a prediction. Check the two rounded values in the tutorial.
        t3 = 4*u**3 - 3*u
        assert np.average(t3, weights=events["weight"]) == pytest.approx(.304, abs=.0005)
        assert np.average(t3, weights=weights[0]) == pytest.approx(.280, abs=.0005)
        assert released.table("ggh")["towers"]["y_abs"]["values"][2] == pytest.approx(.283, abs=.0005)
        assert weights[0, events["y_abs"] >= 2].sum() == pytest.approx(7.7, abs=.05)


def test_joint_axis_map_reused_or_checked_by_id():
    prior, fo, config = inputs()
    table = book_targets(fo, config, orders=2)
    baseline = fit_targets(prior, table).central.weights
    for field in ("map", "range"):
        del table["config"]["mixed"]["xy"][field]["x"]
    np.testing.assert_array_equal(baseline, fit_targets(prior, table).central.weights)
    table["config"]["mixed"]["xy"]["map"]["x"] = ["bw", 1.0, 0.1]
    with pytest.raises(ValueError, match="conflicting map definitions"):
        fit_targets(prior, table)


@pytest.mark.parametrize("select", [False, True])
def test_sparse_even_degrees_leave_odd_angular_moment_free(select):
    x = np.linspace(-1, 1, 1001)
    prior = dict(angle=x, weight=1.0 + 0.6*x)
    t2, t4 = 2*x*x - 1, 8*x**4 - 8*x*x + 1
    target_weights = prior["weight"] * np.exp(0.35*t2 - 0.15*t4)
    targets = {n: np.average(t, weights=target_weights) for n, t in [(2, t2), (4, t4)]}
    table = dict(config={"born": {"angle": {"range": [-1, 1], "map": "lin"}},
                         "moment_selection": select, "L2": 0.},
                 moments=[dict(observable="angle", degree=d, value=targets[d],
                               error=1.0 if select and d == 4 else .0001) for d in (4, 2)])
    changed = target_weights * np.exp(.1*t2)
    table["variations"] = {"scale": [dict(label="shift", moments=[
        dict(observable="angle", degree=d, value=np.average(t, weights=changed), error=.00001)
        for d, t in [(2, t2), (4, t4)]])]}
    e = fit_targets(prior, table)
    expected = [2] if select else [2, 4]
    assert e.central.report["fitted_degrees"] == {"angle": expected}
    assert e.central.report["feature_names"] == ["norm"] + [f"angle_T{d}" for d in expected]
    assert e.central.chosen_moments == {"angle": len(expected)}
    assert json.loads(str(e.arrays()["moment_degrees_json"])) == {"angle": expected}
    for fit_weights in (e.central.weights, e.weights["scale"][0]):
        assert np.isclose(fit_weights @ t2, np.average(t2, weights=target_weights if fit_weights is e.central.weights else changed))
        np.testing.assert_allclose(fit_weights / fit_weights[::-1], prior["weight"]/prior["weight"][::-1], rtol=1e-12)
    assert abs(e.central.weights @ x - np.average(x, weights=prior["weight"])) > .01
    if not select:
        np.testing.assert_allclose(e.central.weights, target_weights / target_weights.sum(), atol=1e-11)
        assert np.isclose(e.weights["scale"][0] @ t4, np.average(t4, weights=changed))
    else:
        assert e.central.report["towers"][0]["fitted_degrees"] != [2, 4]
        # The very precise fourth-degree variation did not change the central constraint set.
        assert abs(e.weights["scale"][0] @ t4 - np.average(t4, weights=changed)) > .01


@pytest.mark.parametrize("transition", ["windowed", "blend"])
def test_sparse_recoil_only_imposes_named_polynomial_in_the_window(transition):
    pt = np.linspace(0.1, 4.0, 600)
    prior = dict(pt=pt, weight=np.ones_like(pt))
    config = dict(recoil={"pt": {"range": [1, 4], "map": "log", "transition": transition,
                                 "profile": {"a": 1, "b": 2, "c": 4}}},
                  moment_selection=False, L2=0.)
    table = book_targets(dict(pt=pt, weight=1 + .15*pt), config, orders=3)
    table["moments"] = [row for row in table["moments"] if row["degree"] == 3]
    fit = fit_targets(prior, table).central
    assert fit.report["fitted_degrees"] == {"pt": [3]}
    assert "pt_T3" in fit.report["feature_names"]
    assert "pt_T1" not in fit.report["feature_names"]
    assert fit.max_pull < 1e-6


def test_identical_signed_central_and_scale_records_keep_same_rate():
    # In single precision, summing the three signed records would give zero.
    w = np.array([1.e8, 1., -1.e8], dtype=np.float32)
    records = dict(weight=w, x=np.full(len(w), .5), weight_scales=np.stack([w, w]))
    config = dict(born={"x": dict(map="lin", range=[0., 1.])})
    table = book_targets(records, config, orders=1, cross_section_pb=10.)
    assert table["variations"]["scale"][0]["cross_section_pb"] == 10.


@pytest.mark.parametrize("transition", ["windowed", "blend", "joint"])
@pytest.mark.parametrize("missing", [None, "moment", "fraction", "both"])
def test_paired_scales_without_covariance(transition, missing):
    x = np.linspace(0., 2., 400, endpoint=False)
    prior = dict(x=x, y=np.sin(31*x), weight=np.ones_like(x))
    config = dict(moment_selection=False, soft_constraints=True, soft_errors="total")
    if transition == "joint":
        config["mixed"] = {"xy": dict(observables=["x", "y"], n=1,
                                      map={"x": "lin", "y": "lin"},
                                      range={"x": [1., 2.], "y": [-1., 1.]},
                                      profile={"x": dict(a=1., b=1., c=2.)})}
        name, degree = "xy", [0, 1]
    else:
        config["recoil"] = {"x": dict(range=[1., 2.], map="lin", transition=transition)}
        name, degree = "x", 1

    moment_error, rate_error = np.hypot(.003, .025), np.hypot(.004, .05)

    def member(r, m):
        moment = dict(observable=name, degree=degree, value=m, error=moment_error)
        fraction = dict(value=r, error=rate_error)
        if missing not in ("moment", "both"):
            moment["stat_error"] = .003
        if missing not in ("fraction", "both"):
            fraction["stat_error"] = .004
        return dict(moments=[moment], rates={name: fraction})

    # r*m is unchanged. In the blend the complement has T1 = -1, so
    # the change in (1-r) contributes a scale half-range of .05.
    table = dict(config=config, **member(.5, .2),
                 variations={"scale": [dict(label="up", **member(.4, .25))]})
    fit = fit_targets(prior, table)
    checks = fit.constraint_checks
    for rows, r, m in [(checks["central"], .5, .2),
                       (checks["variations"]["scale"][0]["constraints"], .4, .25)]:
        row = rows[1]
        dr = m + 1. if transition == "blend" else m
        if missing is None:
            stat = np.hypot(r*.003, dr*.004)
            expected = np.hypot(stat, .05 if transition == "blend" else 0.)
            assert row["integration_error"] == pytest.approx(stat)
            assert row["input_error_model"] == "independent statistical errors and coherent scales"
        else:
            expected = np.hypot(r*moment_error, dr*rate_error)
            assert "integration_error" not in row
        assert row["input_error"] == pytest.approx(expected)
    assert fit.central.report["soft"]["sigma"][1] == pytest.approx(checks["central"][1]["input_error"])

@pytest.mark.parametrize("varied", [False, True])
def test_blend_requires_a_nonzero_complement_on_every_member(varied):
    prior = dict(pt=np.linspace(.25, 3.75, 150), weight=np.ones(150))
    table = dict(config=dict(recoil={"pt": {"range": [1., 4.], "map": "lin"}}),
                 moments=[dict(observable="pt", degree=1, value=.1, error=.001)],
                 rates={"pt": dict(value=1., error=.001)})
    if varied:
        table["variations"] = {"scale": [dict(label="up", rates=table["rates"],
                                             moments=table["moments"])]}
        table["rates"] = {"pt": dict(value=.65, error=.001)}
    with pytest.raises(ValueError, match="a blend requires"):
        fit_targets(prior, table)


def test_full_direct_window_over_entire_sample_is_allowed():
    prior = dict(pt=np.linspace(1.25, 3.75, 150), weight=np.ones(150))
    config = dict(recoil={"pt": dict(range=[1., 4.], map="lin", transition="windowed")},
                  moment_selection=False)
    table = book_targets(prior, config, orders=1)
    assert table["rates"]["pt"]["value"] == 1.
    fit = fit_targets(prior, table)
    np.testing.assert_allclose(fit.central.weights, 1. / len(prior["pt"]))
