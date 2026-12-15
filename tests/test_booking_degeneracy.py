"""Numerical cancellation in conditional moments and consistent booking intervals."""
import numpy as np
import pytest

from maxent_upgrade import MomentAccumulator, book_targets, fit_targets, merge_bookings
from maxent_upgrade.nnlojet import _measurements


def jet_table(values):
    jet = dict(map="lin", range=[1., 10.], transition="windowed", profile=dict(a=1., b=1.))
    config = dict(recoil={"nj": jet}, moment_selection=False)
    nj = np.tile(values, 300)
    events = dict(nj=nj, weight=np.ones_like(nj))
    book = MomentAccumulator(config, job_id="jets", orders=1)
    book.fill_groups(np.arange(len(nj)), events, events["weight"])
    return events, merge_bookings([book]).targets()


def test_constant_in_window_retains_only_the_rate_uncertainty():
    events, table = jet_table([0., 5.])
    row, = table["moments"]
    assert row["stat_error"] == row["covariance_with_rate"] == 0.
    rate_error = table["rates"]["nj"]["stat_error"]
    assert rate_error > 0.
    fit = fit_targets(events, table)
    joint = fit.constraint_checks["central"][1]
    assert joint["integration_error"] == pytest.approx(rate_error / 9.)
    np.testing.assert_allclose(fit.central.weights, 1. / len(events["nj"]))
    # A genuinely impossible user-supplied covariance must still be rejected.
    row["covariance_with_rate"] = 1.e-5
    with pytest.raises(ValueError, match="invalid statistical covariance"):
        fit_targets(events, table)


def test_small_but_resolved_variance_survives():
    _, table = jet_table([0., 5.5 - 1.e-9, 5.5 + 1.e-9])
    error = table["moments"][0]["stat_error"]
    assert 0. < error < 1.e-10


def test_mass_map_is_invertible_in_both_interfaces():
    config = dict(born={"m": dict(map=["bw", 91.2, 2.5], range=[-100., 100.])})
    setup = dict(config=config, axes={"m": "mll"}, orders=1)
    events = dict(m=np.array([80., 90.]), weight=np.ones(2))
    with pytest.raises(ValueError, match="nonnegative lower edge"):
        _measurements(setup)
    with pytest.raises(ValueError, match="nonnegative lower edge"):
        book_targets(events, config, orders=1)
    config["born"]["m"]["range"][0] = 0.
    assert "mll 1 3 0 100" in _measurements(setup)[1]
    assert np.isfinite(book_targets(events, config, orders=1)["moments"][0]["value"])


def test_recoil_window_validates_implicit_upper_cut_before_booking():
    profile = dict(a=1., b=6.)
    config = dict(recoil={"pt": dict(map="lin", range=[1., 5.], profile=profile)})
    setup = dict(config=config, axes={"pt": "ptz"}, orders=1)
    events = dict(pt=np.array([0., 7.]), weight=np.ones(2))
    with pytest.raises(ValueError, match="window edges"):
        _measurements(setup)
    with pytest.raises(ValueError, match="window edges"):
        book_targets(events, config, orders=1)
    # A window without an upper cut is distinct from the default endpoint.
    profile["c"] = None
    assert "ptz 1 1 1 5 0 0 1 6 0 0" in _measurements(setup)[1]
    assert book_targets(events, config, orders=1)["rates"]["pt"]["value"] == .5
