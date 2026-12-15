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
