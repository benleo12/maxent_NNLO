"""Render the W charge asymmetry and acceptance maps from released tables."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from matplotlib import colormaps
from matplotlib.colors import to_hex
import numpy as np


HERE = Path(__file__).resolve().parent
FIGURES = ("fig_w_asymmetry", "fig_w_recoil_polar")
MODELS = ("P", "R", "R+H+S")
CHARGES = ("WP", "WM")


def palette(work):
    """Use the same symmetric RdBu scale in both charges and all three columns."""
    cmap = colormaps["RdBu_r"]
    # TikZ displays the central half of a declared horizontal shading.
    lines = [r"\pgfdeclarehorizontalshading{acceptance}{100bp}{"]
    for x in [0, *range(25, 76, 5), 100]:
        rgb = cmap(min(1., max(0., (x - 25) / 50)))[:3]
        values = ",".join(f"{c:.5f}" for c in rgb)
        lines.append(f"rgb({x}bp)=({values})" + (";" if x < 100 else "}"))
    (work / "w_palette.tex").write_text("\n".join(lines) + "\n")
    return cmap


def regional_cells(data, work):
    """The shared scale extends from −1 to +1 percentage point."""
    regions = json.loads((data / "regional_acceptance.json").read_text())
    cmap = palette(work)
    for charge in CHARGES:
        for model in MODELS:
            table = regions[charge][model]
            diff = np.asarray(table["difference_pp"])
            error = np.asarray(table["error_pp"])
            if (diff.shape != (3, 3) or error.shape != diff.shape
                    or not np.all(np.isfinite(error) & (error > 0))
                    or not np.all(np.abs(diff) <= 1)):
                raise ValueError(f"Check {charge} {model} and the shared color range")
            shifts = np.asarray(table["scale_differences_pp"])
            if shifts.shape != (7, 3, 3) or not np.all(np.isfinite(shifts)):
                raise ValueError(f"Missing scale variations for {charge} {model}")
            np.testing.assert_allclose(shifts[0], diff)
            includes_zero = (shifts.min(axis=0) <= 0) & (shifts.max(axis=0) >= 0)
            lines = []
            for q, c in np.ndindex(diff.shape):
                value = diff[q, c]
                color = to_hex(cmap((1 + value) / 2))[1:]
                ink = "white" if abs(value) > .6 else "black"
                symbol = 1 if includes_zero[q, c] else (2 if abs(value) <= error[q, c] else 0)
                lines.append(rf"\cell{{{c}}}{{{q}}}{{{color}}}{{{symbol}}}{{{ink}}}{{{value:+.3f}}}")
            name = f"w_cells_{charge}_{model.replace('+', '')}.tex"
            (work / name).write_text("\n".join(lines) + "\n")


def tables(data, work):
    # The released exporter uses lo_ps_prior.csv for the original charge rates
    # and w_joint/charge_asymmetry.json for the separate 20 GeV NNLO campaign.
    subprocess.run([sys.executable, str(data / "source/export_asymmetry.py"),
                    str(data / "charge_asymmetry.npz"), "--output", str(work)], check=True)
    regional_cells(data, work)


def render(data, output):
    with TemporaryDirectory(prefix="plot_w_") as temp:
        work = Path(temp)
        tables(data, work)
        for name in FIGURES:
            shutil.copyfile(HERE / f"{name}.tex", work / f"{name}.tex")
            run = subprocess.run(["pdflatex", "-halt-on-error", "-interaction=nonstopmode",
                                  "-no-shell-escape", f"{name}.tex"],
                                 cwd=work, text=True, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT)
            if run.returncode:
                raise RuntimeError(run.stdout[-3000:])
            warnings = [line for line in run.stdout.splitlines()
                        if ("Warning:" in line or "Overfull" in line)
                        and not line.startswith("Package shellesc Warning: Shell escape disabled")]
            if warnings:
                print("\n".join(warnings), file=sys.stderr)
        output.mkdir(parents=True, exist_ok=True)
        for name in FIGURES:
            target = output / f"{name}.pdf"
            shutil.copyfile(work / target.name, target)
            print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE.parent,
                        help="examples/data/paper_distributions/w")
    parser.add_argument("--output", type=Path, default=Path.cwd())
    args = parser.parse_args()
    render(args.data.resolve(), args.output)
