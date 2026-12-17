"""Check the angular fit against the released fiducial shapes."""
import numpy as np

from examples.dy_acoplanarity import DATA, TABLE, fit


def test_angular_fit_and_coherent_scale_change():
    with np.load(DATA / "herwig_public_prior.npz") as source:
        events = {key: source[key] for key in ("weight", "mll", "y_abs", "pT_ll", "phistar")}
    with np.load(TABLE.with_name("comparison.npz")) as reference:
        for angular, name in [(False, "base"), (True, "plus")]:
            central = fit(events, angular=angular)
            assert ("phistar" in central.chosen_moments) == angular
            variation = fit(events, angular=angular, scale=1, orders=central.chosen_moments)
            for scale, result in enumerate((central, variation)):
                assert np.all(result.weights > 0)
                np.testing.assert_allclose(result.weights.sum(), 1.)
                for field, obs in [("pT_ll", "qt"), ("phistar", "phistar")]:
                    edges = reference[f"{obs}_atlas_edges"]
                    counts = np.histogram(events[field], bins=edges, weights=result.weights)[0]
                    expected = reference[f"{obs}_atlas_herwig_{name}"][scale]
                    np.testing.assert_allclose(counts, expected, rtol=1.e-4, atol=1.e-8)


def test_tail_and_recoil_in_the_full_pythia_sample():
    with np.load(TABLE.with_name("comparison.npz")) as data:
        tail = data["phistar_atlas_edges"][:-1] >= 2.522
        denominator = data["phistar_atlas_ref"][0, tail].sum()
        before = data["phistar_atlas_pythia_base"][0, tail].sum() / denominator
        after = data["phistar_atlas_pythia_plus"][0, tail].sum() / denominator
        assert 1.12 < before < 1.14 and .97 < after < .99
        np.testing.assert_allclose(data["qt_fo_pythia_plus"][0],
                                   data["qt_fo_pythia_base"][0], rtol=.001)
