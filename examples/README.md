# Examples

For a new process, start with [your prior and your calculation](../docs/NEW_PROCESSES.md). The [NNLOJET example](nnlojet_moments/README.md) books the requested moments and fits the original events in one command. The [HepMC and Rivet example](own_analysis/README.md) carries the weights into a fiducial analysis.
A [complete absolute-rapidity table](own_prior/targets.json) runs on either Drell–Yan prior.
The [two-shower recoil example](own_prior/README.md) fits the same fixed-order table to both samples and checks the resulting cut cross sections.

Run these examples from the repository root. Install the package with
`python -m pip install '.[plot]'` for the plots and reports, or `python -m pip install .`
for the basic fit. Use a new output name for each run.

## Fit the supplied events

Compare [Pythia](data/DY_GENERATION.md) and [Herwig](data/HERWIG_GENERATION.md)
with the same Drell–Yan inputs.

```sh
python examples/real_drell_yan.py --output dy_demo --plot
python examples/real_drell_yan.py --prior examples/data/herwig_public_prior.npz --output herwig_demo --plot
```

The fit writes `posterior.npz` with one weight per event. The comparison shows dilepton recoil and lepton acoplanarity against fixed order and ATLAS. The four `*_shape.npz` and `*_data.npz` files contain the normalized predictions, both denominators and numerical uncertainties. The report records the fit, the finite event statistics and an acceptance with a tighter lepton cut. Additional `recoil.npz` and `angle.npz` files retain the absolute cross-section checks.

To test how much the recoil fit predicts about the lepton directions, add fixed-order acoplanarity moments and compare the two fits on the same events.

```sh
python examples/dy_acoplanarity.py --output dy_weights.npz
python examples/dy_acoplanarity.py --prior examples/data/herwig_public_prior.npz --output herwig_weights.npz
```

The arrays `prior`, `production` and `angular` sum to one and follow the input event order. The [figure data](data/paper_distributions/drell_yan/comparison.md) include the scale variations, MiNNLO and ATLAS.

For full event records, [the HepMC example](../docs/HEPMC.md) reads, fits and
reattaches central and coherent variation weights by ID. The optional extension
tutorials [custom_observables.py](custom_observables.py) and
[custom_uncertainties.py](custom_uncertainties.py) use synthetic data to explain
new observables, joint constraints and uncertainty inputs. They also demonstrate
[held-out joint checks and local statistics](../docs/VALIDATION.md).

For the [W study](#w-production-and-the-charge-asymmetry), fit the two
charges separately. Each sample has 80,000 events. The program tests which
decay moments to include, then compares tighter lepton cuts with an independent
NNLO calculation.

```sh
python examples/w_constraint_workflow.py wp --output w_plus
python examples/w_constraint_workflow.py wm --output w_minus
```

Open `w_plus/report/report.html` and `w_minus/report/report.html`. The
[W tutorial](../docs/W_CONSTRAINT_TUTORIAL.md) describes the numerical errors
and how to reuse the fitted samples. The choices of moments can differ from
those on the full samples.

For Higgs, diphoton and inclusive Z+jet production, run

```sh
python examples/application_demo.py ggh --output ggh_demo --plot
python examples/application_demo.py aa --output aa_demo --plot
python examples/application_demo.py zj --output zj_demo --plot
```

The [sample notes](data/applications/README.md) give the selection and sampling
weights. Each example propagates the available integration, scale, transition
and PDF uncertainties. The plots use absolute cross sections. The output
`posterior.npz` retains the input arrays and the central and varied weights.
To change the generator, use a positive-weight sample with the same fiducial
selection and observable definitions.

## Released moment tables

```sh
python examples/paper_examples.py --list
python examples/paper_examples.py dy --inspect
```

Use `--inspect` to see the required arrays, maps and windows. A fit keeps
all input arrays in their original order. `weight_upgraded`
contains the new weights **in pb**. The direct `upgrade` call returns unit-normalized
weights, which must be multiplied by the desired cross section.

| Example name | Constraints | Further use |
|---|---|---|
| `dy` | mass, absolute rapidity, dilepton recoil | plot the unconstrained absolute Collins–Soper angle |
| `wp`, `wm` | mass, absolute rapidity, W recoil | production-only comparison |
| `wp-angle`, `wm-angle` | the same, plus decay-angle moments | earlier polar-angle comparison |
| `ggh` | absolute Higgs rapidity and recoil | inspect leading-jet momentum, jet multiplicity and fiducial acceptance |
| `aa` | diphoton mass, absolute Collins–Soper angle and recoil | inspect the unconstrained photon separation |
| `zj-no-joint` | mass, rapidity and separate jet moments | the control without joint jet constraints |
| `zj` | the same, plus joint jet moments | predict the joint jet spectrum and lepton acoplanarity |
| `zj-acoplanarity` | the same, plus acoplanarity moments | test the fitted acoplanarity spectrum |
| `dy-nnlo-zj` | Drell–Yan with the letter's NNLO Z+jet recoil moments | NNLO input for the hard recoil |
| `dy-joint` | Drell–Yan with joint mass and decay-angle moments | the letter's joint-moment example |

The [five-application input guide](../docs/INPUTS.md) gives the event-array
schemas and extraction instructions. The following sections show how to use
those arrays and the resulting weights.
Full fiducial definitions, jet and isolation settings are in
[the moment-table guide](../moments/README.md#what-your-prior-must-provide).

## Independent comparisons

The [paper figures and numerical results](data/paper_distributions/README.md)
include the bin contents and experimental references.

Use the saved full-sample results to redraw the comparisons without refitting
events. The [reproduction guide](../REPRODUCE.md) also shows how to recover
numerical results directly from the arrays.

```sh
python examples/plot_dy_portability.py --output dy_portability_plots
python examples/plot_w_predictivity.py --output w_predictivity_plots
python examples/plot_zj_refinement.py --output zj_refinement_plots
python examples/plot_zj_benchmark.py --output zj_benchmark_plots
python examples/plot_joint_validation.py
```

- The [Drell–Yan comparison](data/dy_portability/README.md) uses the full
  Pythia and Herwig productions.
- The [W comparison](data/w_predictivity/full_study/README.md) shows the 28 and
  32 GeV cuts. Its 30 GeV migration study uses a previously examined cut.
- The [two-jet study](data/zj_refinement/RESULTS.txt) compares moments with
  histograms after merging sparse cells. The [original benchmark](data/zj_benchmark/README.md)
  includes jet balance and unmerged histograms. Both use the hard two-jet selection.
- `plot_joint_validation.py` compares the [inclusive Z+jet fits](data/README.md)
  in bins of the two jet momenta. Each distribution is normalized over the
  displayed region.

## Drell–Yan

The required arrays are `mll`, `y_abs`, `pT_ll` and `weight`. They describe Born-level
leptons before QED radiation in the 13 TeV selection. Keep any additional analysis
observables in the file, for example `phistar` for lepton acoplanarity.

```bash
python examples/paper_examples.py dy examples/data/dy_prior.npz dy.npz
python examples/plot_result.py dy.npz pT_ll --label 'Dilepton transverse momentum' --unit GeV --log-x --range 2 500
python examples/plot_result.py dy.npz phistar --label 'Lepton acoplanarity' --log-x --range 0.001 10
```

For the letter's input or its joint moments, replace `dy` with `dy-nnlo-zj` or
`dy-joint`. These are separate from the `zj` application, which is an NLO calculation
with explicit jet constraints.

## W production and the charge asymmetry

The [spin study](../docs/W_CONSTRAINT_TUTORIAL.md) starts with a common set of
production and polar-angle constraints. The comparison labelled `R` uses direct
windowed recoil moments. `R+H+S` adds two sets of spin moments, one at hard
recoil and one weighted by powers of the transverse boost. The full samples
select both sets for both charges. See `selection.json` for the choice and its
stability on your sample.

To fit another generator, supply a separate file for each charge. At 7 TeV,
select events with charged-lepton pT above 20 GeV, |yℓ| below 2.5, neutrino pT
above 25 GeV and transverse mass above 40 GeV. Save unique `event_id` values,
a positive `weight` per event and the pre-QED charged-lepton and neutrino four-vectors
`l_born` and `nu` in `(px, py, pz, E)` order in GeV. The [example inputs](data/w_predictivity/README.md)
show the conventions for both charges.

```sh
python examples/w_constraint_workflow.py wp --prior my_wp.npz --output my_w_plus
python examples/w_constraint_workflow.py wm --prior my_wm.npz --output my_w_minus
```

To form the charge asymmetry after the 32 GeV cut, sum each charge's absolute
weights in the same eleven bins. The massless convention uses charged-lepton
rapidity for the pseudorapidity bins. This example uses the compact fits from
[above](#fit-the-supplied-events).

```python
import numpy as np
from examples.w_coordinates import coordinates
from examples.w_predictions import ETA_EDGES

def spectrum(prior, fit):
    with np.load(prior) as events, np.load(fit) as weights:
        np.testing.assert_array_equal(events["event_id"], weights["event_id"])
        obs = coordinates(events["l_born"], events["nu"])
        keep = obs["pt_l"] > 32
        return np.histogram(abs(obs["y_l"][keep]), bins=ETA_EDGES,
                            weights=weights["weight_upgraded"][keep])[0]

sp = spectrum("examples/data/w_predictivity/w_wp_prior.npz", "w_plus/weights.npz")
sm = spectrum("examples/data/w_predictivity/w_wm_prior.npz", "w_minus/weights.npz")
asymmetry = np.divide(sp - sm, sp + sm, out=np.full_like(sp, np.nan), where=sp + sm > 0)
print(asymmetry)
```

For a scale variation, use the same `weight_scale` row for both charges and
form the asymmetry again. Keep the absolute rates when combining the charges.

### Production-only and earlier angular fits

The `wp` and `wm` tables require `m_w`, `y_abs`, `pt_w` and `weight`. These
fits use a blended recoil spectrum. The compact W⁺ sample lacks events in
part of the recoil tail, so we explicitly limit the available recoil degrees
for this production-only example.

```sh
maxent-upgrade match examples/data/w_predictivity/w_wp_prior.npz wp wp_compact.npz --max-degree pt_w 8
maxent-upgrade match examples/data/w_predictivity/w_wm_prior.npz wm wm_compact.npz
```

The earlier `wp-angle` and `wm-angle` examples add `ctw1 = 1 + cos(theta*)`,
using the signed charged-lepton Collins–Soper angle for both charges.
The [earlier rapidity–angle study](data/w_joint/README.md) tested the
additional products through degree four. To redraw those comparisons, run
`python examples/plot_w_joint.py --output w_joint_plots --full-scans`.

## Higgs production in gluon fusion

To follow section 6, start with [two moments of the Higgs rapidity](nnlojet_moments/README.md).
The collider study below also uses higher moments and the Higgs transverse momentum.

Provide an inclusive prior with `y_abs`, `pT_H` and `weight`. Keep the leading-jet
momentum, jet count and a boolean analysis-selection array for subsequent analysis.
The default recoil transition begins at 54 GeV.

```bash
python examples/paper_examples.py ggh examples/data/applications/ggh_prior.npz higgs.npz --cross-section 48.58
```

The paper uses a total production cross section of 48.58 pb at N3LO. Without this
explicit override, the output uses the table's NNLO production cross section.
Use the stored photon selection `fid` to evaluate the acceptance.

```python
import numpy as np

with np.load("higgs.npz") as sample:
    accepted = sample["fid"].astype(bool)
    weights = sample["weight_upgraded"]
    acceptance = weights[accepted].sum() / weights.sum()
    fiducial_production_pb = weights[accepted].sum()
```

Multiply by the decay branching fraction when predicting a decay-channel cross
section from a sample with a forced decay. Retain the inclusive normalization when
histogramming accepted events. For the ATLAS jet-count comparison, the other Higgs
production modes must also be supplied separately, as described in the paper.

For the 37 GeV transition in the letter use
`load_moments("ggh", window="down", qt_basis="booked")`.

## Diphotons and prior dependence

Provide `m_aa`, `abs_costh_aa`, `pt_aa` and `weight` in the 8 TeV photon selection,
with the specified isolation. Preserve the relative slice weights when combining
generation slices. An unconstrained array such as `dphi_aa` can be plotted afterwards.

```bash
python examples/paper_examples.py aa examples/data/applications/aa_prior.npz aa_merged.npz
python examples/plot_result.py aa_merged.npz dphi_aa --label 'Photon azimuthal separation' --unit rad
```

Replace the supplied merged sample with your own shower-only prior and choose a
new output name for the second fit. The code selects the degrees separately for
each prior. The paper holds them fixed at 6, 6 and 12 for the mass, absolute
polar cosine and recoil respectively. To impose all three sets on either prior,
use `moments, config = load_moments("aa")` and
`upgrade(events, moments, {**config, "moment_selection": False})` with the
[Python interface](../docs/REFERENCE.md). The retained effective count
and weight spread expose the statistical cost of inadequate hard-emission coverage.
Agreement in a constrained distribution does not establish correct correlations.
The plotting example normalizes to unit area, as in the paper's data comparisons.

## Z+jet and joint constraints

Provide `mll`, `y_abs`, `ptj1`, `ptj2` and `weight` for events with at least one jet
in the table's selection. Set `ptj2 = 0` for events without a second jet. The added
acoplanarity constraint reads **`pimdphi = pi - Delta_phi(lepton, lepton)`**, in radians.

```bash
python examples/paper_examples.py zj-no-joint examples/data/applications/zj_prior.npz zj_separate.npz
python examples/paper_examples.py zj examples/data/applications/zj_prior.npz zj_joint.npz
python examples/paper_examples.py zj-acoplanarity examples/data/applications/zj_prior.npz zj_acoplanarity.npz
```

Use the same three fits with a second prior generated with lepton cuts to
study how the generation selection affects coverage. The inclusive joint fit
includes sixteen products and the joint window fraction. The last command
adds the binned NLO acoplanarity input under the table key `aco`.

### Hard two-jet sample

The jet-balance comparison uses a **separate fit** on events with
`60 <= ptj2 <= ptj1 < 1000` GeV. Start with your inclusive event file
`zj_prior.npz` before reweighting. Include the number of selected jets
`njet` and `pimdphi` in addition to the five arrays above. The program applies the two-jet selection
and normalizes the weights in that region.

```sh
python examples/zj_refinement.py zj_prior.npz refinement_run
python examples/plot_zj_refinement.py --results refinement_run --output refinement_plots
```

In `refinement_run/results.npz`, `marg_D4` fits four moments per jet on a
logarithmic map from 60 to 1000 GeV. `D4_J2` adds four products through degree
two. The balance distribution is conditional on `250 <= ptj1 < 500` GeV within
this hard sample. The [jet-balance example](../REPRODUCE.md#jet-balance) shows how to
extract the balanced fraction from the saved predictions.

The [refinement report](data/zj_refinement/RESULTS.txt) includes the effect
of sparse tails. A new fit needs a sample large enough to populate the hard
region. The compact inclusive example has different statistics from the
16,004-event hard sample in the paper. For a separate comparison with
unmerged histograms, follow the [original benchmark](data/zj_benchmark/README.md).

## Uncertainties and truncation

For the Higgs example, vary the transition with `--window`.

```bash
python examples/paper_examples.py ggh examples/data/applications/ggh_prior.npz higgs_down.npz --window down
python examples/paper_examples.py ggh examples/data/applications/ggh_prior.npz higgs_up.npz --window up
```

These commands choose the degrees afresh. To hold the central degrees fixed
and propagate the available variations with their NNLO rates, run

```bash
maxent-upgrade reweight ggh examples/data/applications/ggh_prior.npz ggh_bands.npz --uncertainties
maxent-upgrade histogram ggh_bands.npz pT_H ggh_recoil.npz --bins 30 --range 0 150
python examples/plot_result.py ggh_bands.npz pT_H --band pdf --range 0 150
```

The new output includes event arrays and coherent replacement weights in pb for
each variation. `--sources scale window` selects fewer sources. The histogram
command produces separate bands and weighted-sample statistical errors, for any
observable present in the event file. Use `--unit-area` for normalized shapes.

For an example with your own observable names and uncertainty inputs, run

```bash
python examples/custom_uncertainties.py
python examples/plot_result.py custom_bands.npz mass --label Mass --unit GeV
```

This example uses synthetic inputs to illustrate `upgrade_ensemble` and `Variation`.

The older [bands_with_released_moments.py](bands_with_released_moments.py) script provides the scale, input-statistical, matching and released PDF
re-solves. Its saved event weights sum to one. Matching `sigma_*_pb` arrays contain the
cross section for each scale, statistical replica or PDF member. For example,
`scale_w * sigma_scale_pb[:, None]` gives absolute event weights in pb.
The letter’s NNLO Z+jet table has no run replicas or moved windows, so that
part of the input cannot supply those variations. Shower
variations require the corresponding weights or alternate samples from the user's
generator and a new solve for each prior.

To vary the Drell–Yan mass degree while keeping all other degrees fixed, use

```python
import numpy as np
from maxent_upgrade import load_moments, upgrade

with np.load("examples/data/dy_prior.npz") as sample:
    events = dict(sample)
moments, config = load_moments("dy")
central = upgrade(events, moments, config)
orders = dict(central.report["moment_selection"]["chosen"])
for degree in (2, 4, 8, 12):
    trial = {**orders, "mll": degree}
    result = upgrade(events, moments, {**config, "fixed_orders": trial})
    print(degree, result.summary())
```

For sparse inputs, `fixed_orders` counts supplied degrees in ascending order.

## Comparing perturbative orders and mass maps

The same solver can compare NLO with NNLO moment inputs, or Breit–Wigner with
linear mass maps. These are additional controls users can perform with suitably
booked fixed-order inputs. See the [conditioning study](../docs/TECHNICAL_NOTES.md#response-bounds-and-conditioning)
for the effect of changing the polynomial basis.

For an NLO-input comparison, construct the moments from an NLO calculation with
the same observable definitions and selection, then call `upgrade` on the same
prior. Use the NLO cross section for an absolute prediction. Changing a table's
order label does not change its perturbative input.

For a linear-map comparison, supply your own independent fixed-order records
and selected shower events with the Drell–Yan columns.

```python
from maxent_upgrade import compute_fo_moments, load_moments, upgrade

def fit_linear_mass(fixed_order_events, events):
    _, linear_config = load_moments("dy")
    linear_config["born"]["mll"]["map"] = "lin"
    linear_moments = compute_fo_moments(fixed_order_events, linear_config)
    return upgrade(events, linear_moments, linear_config)
```

Estimate production uncertainties with independent integrator runs, as described in
the [new-process guide](../docs/NEW_PROCESSES.md#book-targets-or-supply-the-numbers). Relabeling
existing moments with a different map is not a valid map comparison. These
optional controls require target moments for the chosen order and map, together
with a compatible prior.

## Your own process

For a [controlled example](../docs/CONSTRAINT_TUTORIAL.md) with a known
correlation, run `python examples/constraint_workflow.py output/constraint_tutorial`.
The [study interface](../docs/STUDY_API.md) supports user-defined groups of
measurements and correlated integration errors.

Use [custom_observables.py](custom_observables.py) for separate and joint Born
moments, and [example_moments.py](example_moments.py) for a recoil window. Both are
synthetic, require no physics input files and use `compute_fo_moments` followed by
`upgrade`. The [new-process guide](../docs/NEW_PROCESSES.md) explains how to replace
the toy arrays with your own inputs and automate the same procedure.

`example_synthetic.py` exercises the older histogram interface for compatibility.
