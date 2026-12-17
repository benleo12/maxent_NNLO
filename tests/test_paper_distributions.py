"""Lightweight cross-checks on the tables distributed with the paper."""
import hashlib
import json
from pathlib import Path

import numpy as np


DATA = Path(__file__).resolve().parents[1] / "examples/data/paper_distributions"


def test_catalogue_files():
    for path, digest in json.loads((DATA / "SHA256.json").read_text()).items():
        assert hashlib.sha256((DATA / path).read_bytes()).hexdigest() == digest, path


def test_higgs_transition_envelope_uses_only_nominal_lower_and_upper_onsets():
    with np.load(DATA / "higgs/fiducial.npz", allow_pickle=False) as source:
        members = json.loads(str(source["metadata_json"]))["window_indices"]
        assert members == {"nominal": 0, "down": 1, "up": 2}
        for observable in ("jet", "multiplicity", "diphoton_pt", "diphoton_absy", "inclusive_recoil"):
            def read(key):
                return source[f"{observable}_{key}"]

            window = read("posterior_window")[list(members.values())]
            np.testing.assert_allclose(window[0], read("posterior"))
            if observable in ("inclusive_recoil", "diphoton_pt"):
                high = read("edges")[:-1] >= 144.
                window[:, high] = window[0, high]
            np.testing.assert_allclose(window.min(axis=0), read("transition_low"))
            np.testing.assert_allclose(window.max(axis=0), read("transition_high"))


def test_jet_ratios_and_two_jet_normalizations():
    data = json.loads((DATA / "zj/jet_data.json").read_text())
    for spectrum in data["fig8"].values():
        reference = np.asarray(spectrum["spectra"]["fo"]["y"])
        edges = spectrum["ratio_edges"]
        assert len(edges) == len(reference) + 1
        np.testing.assert_allclose(spectrum["data_edges"][-len(edges):], edges)
        for model, values in spectrum["spectra"].items():
            expected = values["y"][-len(reference):] / reference
            np.testing.assert_allclose(spectrum["ratios"][model]["y"], expected)
    for panel in data["fig9"]["panels"].values():
        sample = np.array([bin_["probability"] for bin_ in panel])
        reference = np.array([bin_["lo_probability"] for bin_ in panel])
        np.testing.assert_allclose([sample.sum(), reference.sum()], 1.)
        shown = np.array([bin_["neff"] >= 10 for bin_ in panel])
        ratio = np.array([bin_["ratio"] for bin_ in panel], float)
        np.testing.assert_array_equal(np.isfinite(ratio), shown)
        np.testing.assert_allclose(ratio[shown], sample[shown] / reference[shown])


def test_displayed_degree_choice():
    for variable in ("mass", "rapidity", "recoil"):
        table = np.genfromtxt(DATA / f"drell_yan/source/depth_{variable}.dat", names=True)
        snr = table["shift"] / table["error"]
        np.testing.assert_allclose(snr, table["SNR"])
        selected, = table["D"][table["selected"] == 1]
        assert selected == np.max(table["D"][snr > 1])


def test_diphoton_reference_uses_the_fitted_nnlojet_runs():
    moments = json.loads((DATA.parents[2] / "moments/aa_nnlo_moments.json").read_text())
    fiducial = moments["sigma_fid_pb"]
    with np.load(DATA / "diphoton/mass_cs.npz", allow_pickle=False) as hist:
        rate = hist["sigma_fb"] / 1000
        np.testing.assert_allclose([rate[0], rate.min(), rate.max()],
                                   [fiducial[k] for k in ("value", "scale_lo", "scale_hi")])
        assert hist["mass_edges"][-1] == 1000
        for observable in ("mass", "cs"):
            edges = hist[observable + "_edges"]
            for key in ("reference", "v4_prediction", "v6_prediction"):
                members = hist[f"{observable}_{key}"]
                assert members.shape == (7, len(edges) - 1)
                assert np.all(np.isfinite(members) & (members >= 0))
                if observable == "cs":
                    np.testing.assert_allclose(members.sum(axis=1), 1., atol=1.e-7)
    with np.load(DATA / "diphoton/scale_spectra.npz", allow_pickle=False) as scales, \
            np.load(DATA / "diphoton/distributions.npz", allow_pickle=False) as atlas:
        for obs in ("m", "eta"):
            np.testing.assert_array_equal(scales[obs + "_edges"], atlas[obs + "_edges"])
            for tag in ("v4", "v6"):
                yields = scales[f"{tag}_{obs}"]
                assert yields.shape[0] == 7
                np.testing.assert_allclose(yields[0] / np.diff(scales[obs + "_edges"]),
                                           atlas[f"{tag}_{obs}_q_density"], rtol=3.e-7)


def test_higgs_fixed_order_ratios_use_gluon_fusion():
    panels = json.loads((DATA / "higgs/comparisons.json").read_text())
    with np.load(DATA / "higgs/higgs_fixed_order.npz", allow_pickle=False) as fo:
        for obs in ("jet", "multiplicity", "diphoton_pt", "diphoton_absy"):
            panel = panels[obs + "/fixed order"]
            valid = np.asarray(panel["valid"])
            np.testing.assert_array_equal(valid, fo[obs + "_valid"])
            expected = fo[obs + "_parton_members"][0] * fo[obs + "_particle_factor"]
            np.testing.assert_allclose(np.array(panel["denominator"], float)[valid], expected[valid])
        assert panels["multiplicity/fixed order"]["denominator"][-1] is None
        assert panels["multiplicity/data"]["valid"] == [True] * 4


def test_scale_variations_in_jet_and_acceptance_plots():
    jets = json.loads((DATA / "zj/jet_data.json").read_text())
    for panel in jets["fig8"].values():
        for kind in ("spectra", "ratios"):
            series = panel[kind]["minnlo"]
            members = np.asarray(series["scales"])
            assert members.shape[0] == 7 and np.isfinite(members).all()
            np.testing.assert_allclose([members[0], members.min(0), members.max(0)],
                                       [series["y"], series["lo"], series["hi"]])
    for panel in jets["fig9"]["panels"].values():
        q = np.array([cell["scale_probabilities"] for cell in panel])
        f = np.array([cell["lo_scale_probabilities"] for cell in panel])
        np.testing.assert_allclose([q.sum(0), f.sum(0)], np.ones((2, 7)))
        np.testing.assert_allclose(q / f, [cell["scale_ratios"] for cell in panel])
    regions = json.loads((DATA / "w/regional_acceptance.json").read_text())
    for charge in regions.values():
        for region in charge.values():
            shifts = np.asarray(region["scale_differences_pp"])
            assert shifts.shape == (7, 3, 3)
            np.testing.assert_allclose(shifts[0], region["difference_pp"])
