"""Physics-facing diagnostics must distinguish a fitted marginal from a correlation."""
import numpy as np
import pytest

from maxent_upgrade import (bin_diagnostics, compute_fo_moments, joint_moment_residuals,
                            upgrade, weight_diagnostics)


def test_local_concentration_and_empty_reference_bins():
    values = np.array([0.2, 0.4, 1.0, 3.0])
    weights = np.array([1., 1., 8., 2.])
    edges = [0., 1., 2., 3., 4., 5.]
    result = bin_diagnostics(values, edges, weights, reference=np.ones(5))
    np.testing.assert_array_equal(result["counts"], [2, 1, 0, 1, 0])
    np.testing.assert_allclose(result["effective_events"], [2, 1, 0, 1, 0])
    np.testing.assert_allclose(result["largest_variance_fraction"], [.5, 1, 0, 1, 0])
    np.testing.assert_array_equal(result["empty_with_reference"], [False, False, True, False, True])
    scaled = bin_diagnostics(values, edges, weights * 123)
    for key in scaled:
        np.testing.assert_allclose(scaled[key], result[key])


def test_last_edge_included_and_out_of_range_events_not_misassigned():
    result = bin_diagnostics([-1., 0., 1., 2.], [0., .5, 1.], [1., 1., 1., 1.])
    np.testing.assert_array_equal(result["counts"], [1, 1])
    np.testing.assert_allclose(result["weight_fraction"], [.25, .25])


def test_retained_statistics_uses_weighted_prior():
    result = weight_diagnostics([1, 2, 3], [1, 2, 3])
    assert result["effective_fraction_retained"] == 1
    assert result["largest_variance_fraction"] == pytest.approx(9 / 14)
    assert result["effective_events"] == pytest.approx(36 / 14)
    with pytest.raises(ValueError):
        weight_diagnostics([1, 2], [1, 2, 3])


def test_unused_joint_moments_reveal_correlation_missing_from_separate_fit():
    x, y = np.meshgrid(np.linspace(-1, 1, 25), np.linspace(-1, 1, 25))
    events = dict(x=x.ravel(), y=y.ravel(), weight=np.ones(x.size))
    fo = dict(events, weight=np.exp(.2 * events["x"] + .7 * events["x"] * events["y"]))
    config = dict(born={k: dict(range=(-1, 1), map="lin") for k in ("x", "y")},
                  mixed={"xy": dict(observables=("x", "y"), n=2,
                                    range={k: (-1, 1) for k in ("x", "y")},
                                    map={k: "lin" for k in ("x", "y")})})
    moments = compute_fo_moments(fo, config, n_max=4)
    separate = upgrade(events, moments, dict(config, mixed={}))
    joint = upgrade(events, moments, config)
    before = joint_moment_residuals(events, separate.weights, moments, config)["xy"]
    after = joint_moment_residuals(events, joint.weights, moments, config)["xy"]
    expected = np.average(events["x"] * events["y"], weights=fo["weight"])
    assert before["moments"][0]["target"] == pytest.approx(expected)
    assert abs(before["moments"][0]["residual"]) > .05
    assert abs(after["moments"][0]["residual"]) < 1e-4
    assert after["moments"][0]["sample_error_fixed_weights"] > 0


def test_missing_joint_window_is_reported_without_a_fabricated_residual():
    events = dict(x=np.array([0., 1.]), y=np.array([0., 1.]))
    config = {"mixed": {"xy": dict(observables=("x", "y"), n=1,
                                    range={"x": (0, 5), "y": (0, 5)},
                                    map={"x": "lin", "y": "lin"},
                                    profile={"x": {"a": 2, "b": 3, "c": 5}})}}
    moments = {"mixed": {"xy": {"rate": .3, "values": {(1, 1): .2}}}}
    result = joint_moment_residuals(events, [1, 1], moments, config)["xy"]
    assert not result["available"] and result["moments"] == []
    assert result["target_window_rate"] == .3


def test_small_tail_after_large_peak_preserves_yields_and_errors():
    from maxent_upgrade import histogram_bands
    weights = np.array([1., 1.e-18, 2.e-18])
    values = [.5, 1., 2.]
    bins = [0., 1., 2.]
    result = bin_diagnostics(values, bins, weights)
    assert result["effective_events"][1] == pytest.approx(9/5)
    assert result["largest_weight_fraction"][1] == pytest.approx(2/3)
    assert result["largest_variance_fraction"][1] == pytest.approx(4/5)
    saved = {"weight_upgraded": weights}
    absolute = histogram_bands(values, bins, saved)
    np.testing.assert_allclose(absolute["central"], [1., 3.e-18], atol=0)
    np.testing.assert_allclose(absolute["sample_error"], [1., np.sqrt(5)*1.e-18], atol=0)
    shape = histogram_bands(values, bins, saved, unit_area=True)
    np.testing.assert_allclose(shape["sample_error"], np.full(2, np.sqrt(14)*1.e-18), atol=0)


def test_check_user_bins_with_named_prior_and_variation(tmp_path, capsys):
    from maxent_upgrade.cli import main
    path = tmp_path / "fit.npz"
    np.savez(path, mass=[.5, 1., 2.], nominal=[1., 1., 1.], weight_upgraded=[1., 1., 2.],
             uncertainty_sources=["scale"], labels_scale=["up"], weight_scale=[[1., 3., 1.]],
             provenance_json='{"configuration":{"weight_key":"nominal"}}')
    args = ["check", str(path), "--bins", "mass", "0", "1", "2", "3", "4"]
    main(args)
    out = " ".join(capsys.readouterr().out.split())
    assert "[3, 4] 0 0.00 0.00 -" in out
    main(args[:-2] + ["--source", "scale", "--member", "up"])
    assert "[1, 2] 2 2.00 1.60 75.00%" in " ".join(capsys.readouterr().out.split())
    with pytest.raises(SystemExit):
        main(args + ["--source", "scale", "--member", "down"])


@pytest.mark.parametrize("weights", [np.array([1., 1.e-24], np.float32),
                                     np.array([2**32, 1], np.int64)])
def test_external_weights_are_squared_in_double_precision(weights):
    from maxent_upgrade import histogram_bands
    h = histogram_bands([1, 2], [0, 1.5, 3], {"weight_upgraded": weights}, density=False)
    np.testing.assert_allclose(h["sample_error"], weights, atol=0.)
