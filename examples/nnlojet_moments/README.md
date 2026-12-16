# Reweighting the Higgs rapidity distribution

How much of the rapidity distribution can we recover from two moments? Following section 6 of the paper, we consider inclusive Higgs production in gluon fusion at 13 TeV, before any cuts on the decay products. We fit the first two Chebyshev moments of the absolute Higgs rapidity and leave the third for a check.

## Fit the supplied events

Run these commands from the repository root after `pip install .`. The [saved table](targets.json) contains the NNLO cross section and two normalized moments at seven scale choices, taken from the [released integration](../../moments/ggh_nnlo_moments.json). This step runs without NNLOJET.

```sh
maxent-upgrade fit examples/data/applications/ggh_prior.npz examples/nnlojet_moments/targets.json rapidity.npz
maxent-upgrade check rapidity.npz --selection
maxent-upgrade check rapidity.npz
```

The event column `y_abs` and the fixed-order observable `abs_yh` both mean $|y_H|$. We use $u=\min(|y_H|,4)/2-1$ and fit the averages of $u$ and $2u^2-1$. Events beyond $|y_H|=4$ contribute at $u=1$ and retain their original rapidity.

The first check shows why both degrees were selected. The differences between the shower and NNLO averages are large compared with their numerical uncertainties. The second check compares the fitted moments with the NNLO targets. Both residuals are smaller than the integration errors in the `MC error` column.

## Predict a moment outside the fit

Use `weight_upgraded` in place of `weight`. Its sum gives the inclusive NNLO rate in pb. Normalize by that sum when computing a moment.

```python
import numpy as np

with np.load("rapidity.npz") as events:
    u = np.minimum(events["y_abs"], 4) / 2 - 1
    t3 = 4*u**3 - 3*u
    for name in ("weight", "weight_upgraded"):
        print(name, np.average(t3, weights=events[name]))
    print("Cross section for |y_H| >= 2 in pb",
          events["weight_upgraded"][events["y_abs"] >= 2].sum())
```

The third moment moves from 0.304 to 0.280. The NNLO calculation gives 0.283, the third entry in `towers.y_abs.values` of the released integration. The first two moments already account for most of this change. The last line gives about 7.7 pb. Repeat the sum with each row of `weight_scale` for the six scale variations.

The [full Higgs example](../README.md#higgs-production-in-gluon-fusion) also constrains higher degrees and the Higgs transverse momentum. It uses the total cross section at N³LO for normalization.

## Calculate the two moments with NNLOJET

For a new calculation, install the [moment patch for NNLOJET v1.0.2](../../nnlojet_patch/generic/README.md), the Higgs process library and the CT18NNLO PDFs. The [run card](higgs.run) specifies the six contributions through NNLO, PDFs, scales and integration settings. The [calculation file](calculation.json) pairs the event column with the fixed-order observable and sets the interval and degrees. The command below integrates the moments, saves a new table and fits the events. Compare the results with the saved table using the integration errors of both calculations.

```sh
maxent-upgrade match examples/data/applications/ggh_prior.npz examples/nnlojet_moments/calculation.json upgraded.npz \
  --nnlojet /path/to/bin/NNLOJET --work-dir higgs_runs --jobs 4
maxent-upgrade check upgraded.npz --selection
maxent-upgrade check upgraded.npz
```

To use your own prior, replace the first argument with its path. It must contain the absolute rapidity of the Higgs before cuts on its decay products. This card supplies a production rate. For a forced decay, include the appropriate branching fraction once when converting that rate into a prediction for the decay channel. The output will identify the saved table. It can be used with `fit` on a second shower sample.

## Change the process or measurements

1. Supply a physical run card for a process implemented in your installation. Choose its infrared-safe observables, parton distributions, scales and fiducial cuts. Each requested scalar observable must be defined on every contributing configuration that passes the cuts.
2. In `axes`, map each column in the prior to its registered NNLOJET observable name. For a jet observable defined to be zero in events with too few jets, you can supply `{"observable":"ptj2","undefined":0}` as its entry. Use the identical convention in the prior. Without an explicit value, an undefined observable stops the integration. Define the range, map and any recoil window in `config`. The same definitions apply to the integration and the fit. In `degrees`, supply the desired degrees, including sparse lists or ordered pairs for products. [File formats and a product-moment example](../../docs/NEW_PROCESSES.md)
3. List independent seeds for each contribution. The driver assigns disjoint seed ranges to different contributions. The scale names default to the SCALES lines in the run card. To override them, give `scale_labels` in the same order, central first. The native output unit defaults to fb and is converted to pb. If the installation writes a different unit, set `output_unit` accordingly.

The driver adds integrated histograms to the run card and executes each contribution and seed in its own directory. It averages equal-statistics production runs within a contribution, sums the contributions and propagates the correlated numerator and denominator errors into the normalized moments. Use enough independent runs for the desired numerical precision. `--jobs` sets the number of simultaneous NNLOJET processes. Set `OMP_NUM_THREADS` for the cores available to each process.

Repeat the command with the same calculation and work directory to reuse completed runs after an interruption. List external run-card inputs under `dependencies`. Relative inputs are copied to the same relative paths in each run directory. To assign a different local path, supply a mapping such as `{"inputs/grid":"../shared/grid"}`. Use `--replicas N` for additional joint numerical variations. Scale variations use the common integration points of each run. For the independent-group interface to other integrators, see the [user guide](../../docs/NEW_PROCESSES.md).
