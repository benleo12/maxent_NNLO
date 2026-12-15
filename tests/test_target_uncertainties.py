"""Consistency of scale refits and numerical closure checks."""
import json

import numpy as np
import pytest

from maxent_upgrade import MomentAccumulator, book_targets, fit_targets, merge_bookings
from maxent_upgrade.cli import main


def test_scale_members_use_common_half_range_for_all_observables():
    x = np.linspace(-1., 1., 700)
    y = np.cos(np.arange(len(x)))
    events = dict(x=x, pt=4.5 * (y + 1.), weight=np.ones_like(x))
    scales = np.exp(np.outer([0., 1.2, -1.2], x + .5 * y))
    config = dict(
        born={"x": dict(map="lin", range=[-1., 1.])},
        recoil={"pt": dict(map="lin", range=[0., 10.], transition="windowed",
                           profile=dict(a=1., b=2., c=10.))},
        mixed={"xp": dict(observables=["x", "pt"], n=1, profile={"pt": "inherit"}, include_rate=False)},
        moment_selection=False, soft_constraints=True, soft_errors="total")
    direct = book_targets(dict(events, weight_scales=scales), config, orders=1)
    book = MomentAccumulator(config, job_id="one", orders=1, scale_labels=("central", "up", "down"))
    book.fill_groups(np.arange(len(x)), events, scales)
    grouped = merge_bookings([book]).targets()
    rows = [t["moments"] + list(t["rates"].values()) for t in (direct, *direct["variations"]["scale"])]
    for choices in zip(*rows):
        scale = np.ptp([c["value"] for c in choices]) / 2
        for c in choices:
            assert c["error"] == pytest.approx(np.hypot(c["stat_error"], scale))
    # The grouped sample covariance uses n - 1 in place of n.
    np.testing.assert_allclose(fit_targets(events, direct).weights["scale"],
                               fit_targets(events, grouped).weights["scale"], rtol=1.e-5)


@pytest.mark.parametrize("stat", [0., 1.e-6])
def test_hard_residual_checked_against_integration_error(tmp_path, capsys, stat):
    prior, targets, output = [tmp_path / s for s in ("events.npz", "targets.json", "fit.npz")]
    np.savez(prior, x=np.linspace(-1., 1., 700), weight=np.ones(700))
    table = dict(config=dict(born={"x": dict(map="lin", range=[-1, 1])}, L2=1.e-4),
                 moments=[dict(observable="x", degree=1, value=.5, error=.25, stat_error=stat)])
    targets.write_text(json.dumps(table))
    main(["fit", str(prior), str(targets), str(output)])
    text = capsys.readouterr().out
    assert "above its integration error" in text
    if stat == 0.:
        assert "nonzero residual for an input with zero MC error" in text
    main(["check", str(output)])
    assert "MC error" in capsys.readouterr().out
    with np.load(output) as data:
        row = json.loads(str(data["constraint_checks_json"]))["central"][1]
    assert row["integration_error"] == stat < abs(row["residual"]) < row["input_error"]


@pytest.mark.parametrize("transition,coefficient", [("windowed", 1.), ("blend", .5)])
def test_statistics_of_direct_and_complementary_fractions(transition, coefficient):
    config = dict(recoil={"pt": dict(map="lin", range=[1., 4.], transition=transition,
                                     profile=dict(a=1., b=1., c=3.))}, moment_selection=False)
    table = dict(config=config, rates={"pt": dict(value=.3, error=.12, stat_error=1.e-7)},
                 moments=[dict(observable="pt", degree=1, value=.04, error=.25, stat_error=.15)])
    # Half the events outside the window lie above its upper cut.
    events = dict(pt=np.linspace(.2, 3.8, 600), weight=np.ones(600))
    share = fit_targets(events, table).constraint_checks["central"][-1]
    assert share["input_error"] == pytest.approx(coefficient * .12)
    assert share["integration_error"] == pytest.approx(coefficient * 1.e-7)
