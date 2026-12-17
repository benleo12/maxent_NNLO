"""Fit dilepton production, then add fixed-order lepton acoplanarity moments."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from maxent_upgrade import load_moments, upgrade


DATA = Path(__file__).resolve().parent / "data"
TABLE = DATA / "paper_distributions/drell_yan/angular_moments.json"


def fit(events, angular=False, scale=0, orders=None):
    """Use the same fixed-order scale for the production and angular moments."""
    moments, config = load_moments("dy", scale=scale)
    if angular:
        table = json.loads(TABLE.read_text())
        moments["recoil"]["phistar"] = table["scales"][scale]
        config["recoil"]["phistar"] = table["profile"]
    if orders is not None:
        config["fixed_orders"] = dict(orders)
    return upgrade(events, moments, config)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path, default=DATA / "dy_prior.npz")
    parser.add_argument("--output", type=Path, required=True, help="New event weight file (.npz)")
    args = parser.parse_args()
    if args.output.suffix != ".npz" or args.output.exists():
        parser.error("Choose a new .npz file for the weights.")
    with np.load(args.prior, allow_pickle=False) as sample:
        events = {key: sample[key] for key in ("weight", "pT_ll", "y_abs", "mll", "phistar")}

    production = fit(events)
    angular = fit(events, angular=True)
    weights = dict(prior=events["weight"] / events["weight"].sum(),
                   production=production.weights, angular=angular.weights)
    with args.output.open("xb") as stream:
        np.savez_compressed(stream, **weights)
    qt, phi = events["pT_ll"], events["phistar"]
    recoil = (80 <= qt) & (qt < 300)
    tail = (2.522 <= phi) & (phi < 10)
    print("Fiducial fractions     80 <= qT < 300 GeV      2.522 <= phi* < 10")
    for name, w in weights.items():
        print(f"{name:20s} {w[recoil].sum():16.3%} {w[tail].sum():23.3%}")


if __name__ == "__main__":
    main()
