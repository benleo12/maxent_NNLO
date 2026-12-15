# Reproducing the results

This repository accompanies B. Assi, *Maximum-entropy reweighting of
color-singlet samples*. The [full-sample results](examples/data/paper_distributions/README.md)
include binned predictions and references. The checks below use the stored
results from the original W and two-jet studies. To fit another generator,
use the [example catalogue](examples/README.md) and
[event definitions](docs/INPUTS.md).

The compact samples distributed with the code are subsets of the full
productions. They allow new fits, which can give different moment choices
and statistical errors. Reproducing the original weights event by event
requires the full priors. The full event productions and raw NNLOJET outputs
are available from the authors on request.

## Running the examples

Run from the repository root and give each command a fresh output directory.

```sh
python -m pip install '.[plot]'
python examples/real_drell_yan.py --output dy_demo --plot
python examples/real_drell_yan.py --prior examples/data/herwig_public_prior.npz --output herwig_demo --plot
```

Each run fits one compact sample, saves the event weights and compares dilepton
recoil and acoplanarity with fixed order and ATLAS. The [Pythia](examples/data/DY_GENERATION.md)
and [Herwig](examples/data/HERWIG_GENERATION.md) records give the generation
and sampling details. For a different process, see the [NNLOJET example](examples/nnlojet_moments/README.md)
or [supply your own table of moments](docs/NEW_PROCESSES.md).

In the original 112,978-event Pythia example the fitted weights summed to
710.3611257 pb and gave 69,182 effective events, 101.03% of the weighted
prior's effective count. The [HepMC guide](docs/HEPMC.md#record-round-trip-check)
describes a separate test of weight assignment on 200 event records.

The released tables give weights in pb through the command line. The direct
`upgrade` function returns weights normalized to one. For the Higgs analysis
use the [48.58 pb gluon-fusion normalization](examples/README.md#inclusive-higgs-and-cuts-after-reweighting)
and include the decay branching fraction once.

## Full-sample comparisons

These commands read the supplied results without running another fit.

```sh
python examples/plot_dy_portability.py --output dy_comparison
python examples/plot_w_predictivity.py --output w_comparison
python examples/plot_zj_refinement.py --output jet_comparison
python examples/plot_joint_validation.py
```

`plot_zj_refinement.py` compares moments and merged histograms on a hard
two-jet sample. `plot_joint_validation.py` shows the predicted jet correlations
after fitting the inclusive Z+jet sample. See the
[numerical prescriptions](docs/TECHNICAL_NOTES.md) for the treatment of
input errors, reference errors and scale variations.

### W charge asymmetry

The [W spin study](examples/data/w_predictivity/full_study/README.md) uses
522,365 W⁺ and 490,046 W⁻ events. For both charges the reference fit `R`
constrains production and the polar angle, using direct windowed recoil
moments. For W⁻ it also includes six rapidity–angle products. Adding the two
sets of spin moments gives `R+H+S`, with 81 and 85 nonconstant functions
for W⁺ and W⁻ respectively.

For a charged-lepton threshold of 32 GeV, the root mean square difference
from the independent NNLO charge asymmetry over eleven bins falls from
**1.13 to 0.37 percentage points** when we include the spin moments.

```python
import json
import numpy as np

with np.load("examples/data/w_predictivity/full_study/asymmetry.npz") as data:
    meta = json.loads(str(data["metadata"]))
    bins = [meta["labels"].index(f"eta32_{i:02d}") for i in range(11)]
    for name in ("R", "R+H+S"):
        model = meta["models"].index(name)
        delta = data["means"][model, 0, bins] - data["reference"][0, bins]
        print(name, round(100 * np.sqrt(np.mean(delta**2)), 2))
```

The [W example](examples/README.md#w-production-and-the-charge-asymmetry)
gives commands for a fresh fit and shows how to form the asymmetry from
event weights. The [reference record](examples/data/w_predictivity/reference/README.md)
documents the statistical precision of each comparison. The earlier
[rapidity–angle study](examples/data/w_joint/README.md) determined the polar
and rapidity products. Its original 27 and 30 GeV tests are separate from
the 28 and 32 GeV predictions above.

### Jet balance

The [hard two-jet study](examples/data/zj_refinement/RESULTS.txt) fits 16,004
events with `60 <= ptj2 <= ptj1 < 1000` GeV. The two fits below use four
moments of each momentum, with four further products in `D4_J2`. For
`250 <= ptj1 < 500` GeV, the fraction of pairs with `ptj2 / ptj1 >= 0.75`
is **23.87%** with separate moments and **26.60%** with products. The
independent LO calculation gives **28.26%**.

The [bin definitions](examples/data/zj_benchmark/definitions.json) give six
balance bins in each of two leading-jet intervals. The two highest bins of
the second interval occupy columns 13 and 14, counting from zero.

```python
import numpy as np

with np.load("examples/data/zj_refinement/aggregate.npz") as data:
    for name in ("marg_D4", "D4_J2"):
        model = data["methods"].tolist().index(name)
        print(name, round(100 * data["predictions"][model, 0, 13:15].sum(), 2))
    print("LO", round(100 * data["reference"][0, 13:15].sum(), 2))
```

For a [new hard two-jet fit](examples/README.md#hard-two-jet-sample), use
`refinement_run/results.npz` in place of `aggregate.npz`. The
[original benchmark](examples/data/zj_benchmark/README.md) also retains the
prior, unmerged histograms and fits with missing support.

## Rebuilding the tables and checking earlier fits

The following sections document the original integrations and comparisons
with stored event weights. Section 2 includes the companion letter by
B. Assi, R. Poncelet and J. Whitehead, *Positive-weight moment matching at NNLO
and beyond*. Section 3 records checks on the application priors. The W rows
there use the earlier production or polar-angle inputs. For the spin fits,
use the [W comparison above](#w-charge-asymmetry).

For numerical compatibility with the earlier implementation, the
[tests](.github/workflows/tests.yml) run `tests/compare_previous.py` against
revision `881fa39`. The [earlier W analysis](examples/data/w_joint/README.md)
also records event-by-event comparisons of the four frozen fits on each
full prior and the checks of the integration covariance.

### 1. Moment tables from the original NNLOJET runs

1. Patch and build NNLOJET v1.0.2 with [`nnlojet_patch/`](nnlojet_patch/README.md) (the
   `winvar_*` patches only for the runs of the moved windows).
2. Run every card of [`runcards/`](runcards/README.md) once per perturbative channel and per
   seed. The `provenance` in each table lists the run directory, card, channels and seeds.
   The run-card README identifies the runs that produced the Vegas grids.
3. Set the paths to your run directories. The second directory contains `ggh_winvar`, `gg_winvar` and `ggh_cc`. Pool the runs with

   ```bash
   NNLOJET_ROOT=/path/to/runs NNLOJET_WINVAR_ROOT=/path/to/window_runs python export_moments.py
   ```

4. `python tests/test_released.py` checks that pooling the per-run accumulators shipped with
   every table reproduces every released number.

The following additional calculations were pooled separately from `export_moments.py`.

- the moved windows of Drell-Yan, W± and Z+jet (and an earlier central-scale booking of the 54 GeV
  Higgs window, which `ggh_nnlo_moments_winvar_cc` replaces), booked with the nominal window
  at the central scale from seed 101 in channels R, RV and RR (LO, V and R for Z+jet)
- the CT18NNLO members of W± and the Higgs boson, one full NNLO run per member at the central
  scale (seeds 101 and 102), and the Higgs members of the 54 GeV window (`ggh_nnlo_moments_pdf_cc`,
  channels R, RV and RR on the same phase-space points)

They were built from the per-seed channel sums of these runs. Each table's `provenance` names the
runs, its `conventions` say how they enter, and its `validation` gives the closure of the
nominal window, or of member 0, on the main table. The Z+jet acoplanarity tower `aco` is
integrated from the binned NLO distribution `dphil_a` of the `zj_moments2` runs. Its field
`binned` holds the bin edges and the in-bin averages (`moments/README.md`).

### 2. The letter and earlier fits using the original maps

For the original measurement maps use `load_moments(..., qt_basis="booked")`,
as in the letter and releases before 6 November 2026. The letter's
Higgs window is `window="down"`, since the default Higgs window is now the paper's 54 GeV one.

Each historical check used `upgrade(events, *load_moments(...))` on the
original prior. The comparison uses stored results and, where available,
the original event weights q_ref. The letter quotes the central Drell-Yan and gg → H values. Effective
statistics are N_eff/N, or for the sliced diphoton priors
the retained fraction N_eff/N_eff^p.

| solve | `load_moments` call | authors' solve | archived check | max \|q/q_ref − 1\| |
|---|---|---|---|---|
| Drell-Yan | `"dy"` | 99.9%; tilts in [0.97, 1.79] | 99.925%; [0.968, 1.789]; closure 9.9 × 10⁻⁵; max pull 0.041 | 1.7 × 10⁻¹⁴ |
| Drell-Yan, NNLO Z+jet recoil | `"dy", nnlo_zj=True` | 99.9%; tilts in [0.96, 3.95] | 99.875%; [0.964, 3.955]; closure 9.4 × 10⁻⁵ | 2.6 × 10⁻¹³ |
| Drell-Yan, six scale re-solves | `"dy", scale=k` | weights reproduced to 3 × 10⁻⁵ | 99.79–99.96% | ≤ 2.3 × 10⁻¹³ |
| Drell-Yan, 20 bootstrap re-solves | `"dy", runs=...` | | | ≤ 2.0 × 10⁻¹³ |
| Drell-Yan, linear mass map | `"dy"`, `mll` map `"lin"` | 10.8% | 10.80% | |
| W+ | `"wp"` | 99.8% | 99.762%; closure 5.2 × 10⁻⁴; max pull 0.026 | 5.2 × 10⁻¹⁴; scale re-solves ≤ 2.4 × 10⁻¹²; bootstrap ≤ 1.9 × 10⁻⁷ |
| W+, decay-angle window | `"wp", recoil=["pt_w", "ctw_window"]` | 99.7% | 99.722% | 1.5 × 10⁻¹³; scale ≤ 4.2 × 10⁻¹³; bootstrap ≤ 1.1 × 10⁻⁷ |
| W- | `"wm"` | 99.8% | 99.750%; closure 5.2 × 10⁻⁴; max pull 0.024 | 1.2 × 10⁻¹³; scale ≤ 1.2 × 10⁻⁷; bootstrap ≤ 1.5 × 10⁻⁶ |
| W-, decay-angle window | `"wm", recoil=["pt_w", "ctw_window"]` | 99.7% | 99.729% | 1.5 × 10⁻¹³; scale ≤ 3.0 × 10⁻¹³; bootstrap ≤ 1.3 × 10⁻⁶ |
| gg → H | `"ggh", window="down"` | 88.2%; tilts 0.27–2.0 | 88.207%; [0.269, 2.013] | 2.6 × 10⁻¹²; scale ≤ 3.1 × 10⁻¹¹; bootstrap ≤ 9.8 × 10⁻¹² |
| diphoton, merged prior | `"aa"` | 94.9%; tilts 0.54–2.6 | 94.868%; [0.541, 2.615]; max pull 0.013 | 0 (bit for bit) |
| diphoton, windows down, up | `"aa", window=w` | matching band | 94.54%, 94.91% | 0 (bit for bit) |
| diphoton, 2 → 2 prior | `"aa"`, `moment_selection=False` | 4.0%; tilts up to 3 × 10⁴ | 3.951%; up to 3.1 × 10⁴ | 1.5 × 10⁻¹¹ |
| Z+jet, jet towers | `"zj", mixed=[]` | 61.7% | 61.664% (the stored value to 4 × 10⁻¹⁴) | no stored weights |
| Z+jet, + 16 joint moments | `"zj"` | 35.9%; closure 6 × 10⁻² | 35.876% (to 1.4 × 10⁻¹³); 6.12 × 10⁻² | no stored weights |
| Z+jet, + acoplanarity tower | `"zj", recoil=["ptj1", "ptj2", "pimdphi"]` | 35.3% | 35.335%; 6.20 × 10⁻² | no stored weights |

For Z+jet, the sixteen joint moments reached by the two solves agree with the stored
values to 10⁻¹² of their uncertainty: up to 3.74σ from fixed order with the jet towers alone
(3.7σ in the stored solve) and within 0.41σ with the joint moments imposed (0.4σ). For Drell-Yan the
standard deviation of ln(q/p) is 0.025, as in the stored solve. The closures of all these solves are
below 10⁻³ except for Z+jet. Closure and max pull are taken over the moments. `describe()`
prints the window shares separately (the share above the Drell-Yan recoil cut, for instance, is
met to 0.78 of its Monte Carlo error).

**Drell-Yan cross-moments.** `load_moments("dy", mixed=["mll_x_abs_costh"])` adds the 16 joint
moments of m_ll and \|cos θ*\| of the letter's End Matter. The prior must then also carry
`abs_costh`.

**Re-solves.** The targets of the scale and bootstrap re-solves, pooled from the per-run files,
are bit-identical to those of the authors' own solves (checked for the worst cases above). The
re-solves start from the central multipliers (`lam0`) and hold its orders (`fixed_orders`), as
in `examples/bands_with_released_moments.py`. The bootstrap replicas drew
`np.random.default_rng(1).choice(n_runs, n_runs)` positions per replica. Where a re-solve
differs from the stored band weights by more than 10⁻¹⁰ (some W± bootstrap replicas and the
W- scale 4), the stored solve stopped at the solver's round-off floor: the same targets solved
from a cold start agree with the archived check to 4 × 10⁻⁸, and both meet the constraints equally
well.

**Window rates.** Each table takes a window rate as the mean over the runs of the per-run rate,
the convention of the authors' solves, and pools the moments as the ratio of summed
accumulators (`provenance.conventions` in each table). Pooling the rate too would change no
other number at its printed precision, but would move the merged diphoton prior from 94.87% to
94.85%. The rate of a moved window is the ratio of two run means (its own runs, the main runs).

**Orders imposed.** The earlier diphoton, Higgs and Z+jet fits imposed every order
`load_moments` returns (`moment_selection=False`). That is every booked order, except the Z+jet
second-jet and acoplanarity towers, booked to 8 and 12 orders and imposed to 6 and 4. On the authors' priors the default resolution criterion selects
every booked order anyway, except on the 2 → 2 diphoton prior, where it drops the sixth
\|cos θ*\| order (the default solve then retains 4.4%).

### 3. Compatibility checks with the application priors

These checks use the Drell–Yan, W± and Z+jet priors with matrix-element
corrections off. The gg → H and diphoton samples are the same as in section 2.
The W rows retain the earlier blended inputs and degrees. Each row compares a
new fit on the original prior with the stored results for that configuration.
- The central solves use the defaults of `load_moments` and `upgrade`. They are compared with
  the authors' stored weights q_ref.
- Each member re-solve holds the central solve's orders and starts from its multipliers
  (`fixed_orders`, `lam0`), as in `examples/bands_with_released_moments.py`. Each window re-solve
  holds the central solve's orders from a cold start (for Z+jet, the orders of the solve with
  the joint moments, plus the four acoplanarity orders).
- The stored variations give only the sums of event weights in each bin.
  The Drell–Yan comparison uses p_T^ℓℓ on a grid of 600 bins and three coarser grids,
  m_ll and |y_ll|. For W it uses |y_W|, |η_ℓ|, m_ℓν, p_T^W and cos θ*.
  The Higgs comparison uses p_T^H, p_T^j1, |y_H| and jet multiplicity.
  For Z+jet it uses p_T^j1, p_T^j2 and acoplanarity.

The last column is max \|q/q_ref − 1\| over the events, or over the bins for "bins".

| solve | `load_moments` call | N_eff/N, archived check (the authors' solve) | closure, max pull | max \|q/q_ref − 1\| |
|---|---|---|---|---|
| Drell-Yan | `"dy"` | 99.913% (99.913%) | 5.1 × 10⁻⁵; 0.039 | 0 |
| Drell-Yan, windows down, up | `"dy", window=w` | 99.907, 99.919% (the same) | ≤ 5.2 × 10⁻⁵ | ≤ 2.3 × 10⁻⁹ (bins) |
| W+ | `"wp"` | 99.751% (99.751%) | 5.5 × 10⁻⁴; 0.043 | 0 |
| W+, windows down, up | `"wp", window=w` | 99.692, 99.761% (the same) | ≤ 5.9 × 10⁻⁴ | ≤ 5.8 × 10⁻¹⁰ (bins) |
| W+, CT18NNLO members 1, 29, 58 | `"wp", pdf_member=k` | 99.737, 99.738, 99.758% (the same) | ≤ 6.7 × 10⁻⁴ | 0 (bins) |
| W+, decay-angle window | `"wp", recoil=["pt_w", "ctw_window"]` | 99.707% (99.707%) | 7.0 × 10⁻⁴; 0.044 | 0 |
| the same, windows down, up | `..., window=w` | 99.645, 99.719% (the same) | ≤ 7.5 × 10⁻⁴ | ≤ 5.6 × 10⁻¹⁰ (bins) |
| the same, members 1, 29, 58 | `..., pdf_member=k` | 99.698, 99.697, 99.715% (the same) | ≤ 8.3 × 10⁻⁴ | 0 (bins) |
| W- | `"wm"` | 99.730% (99.730%) | 5.1 × 10⁻³; 0.039 | 0 |
| W-, windows down, up | `"wm", window=w` | 99.682, 99.732% (the same) | ≤ 5.1 × 10⁻³ | ≤ 1.8 × 10⁻⁷ (bins) |
| W-, CT18NNLO members 1, 29, 58 | `"wm", pdf_member=k` | 99.716, 99.609, 99.731% (the same) | ≤ 5.6 × 10⁻³ | 0 (bins) |
| W-, decay-angle window | `"wm", recoil=["pt_w", "ctw_window"]` | 99.694% (99.694%) | 5.1 × 10⁻³; 0.040 | 0 |
| the same, windows down, up | `..., window=w` | 99.644, 99.697% (the same) | ≤ 5.1 × 10⁻³ | ≤ 1.7 × 10⁻⁷ (bins) |
| the same, members 1, 29, 58 | `..., pdf_member=k` | 99.678, 99.575, 99.695% (the same) | ≤ 5.6 × 10⁻³ | 0 (bins) |
| gg → H (54 GeV window) | `"ggh"` | 91.803% (91.803%) | 1.9 × 10⁻⁵; 0.29 | 0 |
| gg → H, windows down, up | `"ggh", window=w` | 88.147, 94.235% (the same) | ≤ 2.2 × 10⁻⁵ | 0 |
| gg → H, CT18NNLO members 1, 29, 58 | `"ggh", pdf_member=k` | 91.837, 91.664, 91.907% | ≤ 4.3 × 10⁻⁵ | |
| Z+jet, + 16 joint moments | `"zj"` | 92.588% (92.588%) | 7.2 × 10⁻³; 0.18 | 0 |
| Z+jet, + acoplanarity moments | `"zj", recoil=["ptj1", "ptj2", "aco"]` | 86.443% (86.443%) | 6.0 × 10⁻³; 0.17 | 0 |
| Z+jet, windows down, up | `"zj", window=w` | 91.966, 93.144% (the same) | ≤ 3.8 × 10⁻³ | 0 (bins) |
| Z+jet, + acoplanarity, windows down, up | `"zj", recoil=[..., "aco"], window=w` | 85.799, 87.690% (the same) | ≤ 5.3 × 10⁻³ | 0 (bins) |

These rows use the default `qt_basis="range"`: the p_T and jet towers on their acting range (a
moved window on the interval covering its own and the nominal tower's). The degrees used in these historical checks were
m_ll 12, \|y_ll\| 11 and p_T^ℓℓ 16 for Drell-Yan, and m_ℓν 12, \|y_W\| 10 (W+) or 12 (W-) and
p_T^W 16 (W+) or 17 (W-) for W. For Z+jet they are m_ll 4, \|y_ll\| 5, p_T^j1 12, p_T^j2 6 and 4
acoplanarity orders. On the merged diphoton prior the default criterion selects every booked
order (p_T^γγ 12). On the gg → H prior it selects all six \|y_H\| orders and 11 of the 12 p_T^H
orders of the 54 GeV window. The window re-solves hold the central solve's orders from a cold start,
since a moved window's polynomials can differ from the central solve's.

### Full priors used for the compatibility checks

| prior | events | used for |
|---|---|---|
| MG5_aMC LO pp → ℓ⁺ℓ⁻ + Pythia 8.312, 13 TeV, ATLAS fiducial selection on Born-level leptons | 747,028 | Drell-Yan |
| MG5_aMC LO pp → μ⁺ν, μ⁻ν̄ + Pythia 8.312, 7 TeV, the NNLOJET W selection | 521,316 (W+), 487,992 (W-) | W± |
| Pythia 8.312 gg → H, 13 TeV, inclusive | 2,000,000 | gg → H |
| merged MG5_aMC γγ + γγj (CKKW-L) with the Pythia gg box, nine slices, 8 TeV, ATLAS selection | 10,644,601 | diphoton (merged) |
| Pythia q q̄ → γγ and gg box, five slices, 8 TeV, ATLAS selection | 6,938,827 | diphoton (2 → 2) |
| MG5_aMC LO pp → ℓ⁺ℓ⁻ + Pythia 8.312, 13 TeV, parton-level jets, ≥ 1 jet | 934,906 | Z+jet |
| MG5_aMC LO pp → ℓ⁺ℓ⁻ (10⁷ events, mass window only) + Pythia 8.312, matrix-element corrections off, 13 TeV, ATLAS fiducial selection on Born-level leptons | 3,583,332 | Drell-Yan (the paper) |
| MG5_aMC LO pp → μν per charge + Pythia 8.312, matrix-element corrections off, 7 TeV, the NNLOJET W selection | 522,365 (W+), 490,046 (W-) | W± (the paper) |
| the same 10⁷ generated events as the paper's Drell-Yan prior, parton-level jets, ≥ 1 jet | 914,685 | Z+jet (the paper) |

For the generation settings see the appendix on Monte Carlo samples and the
[sample guide](docs/PAPER_SAMPLES.md). The repository distributes compact
samples for new fits and the numerical results of the full comparisons.
