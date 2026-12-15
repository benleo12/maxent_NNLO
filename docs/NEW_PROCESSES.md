# Reweight a sample for your process

Measure each observable on your prior and store the values in an NPZ file alongside a strictly positive `weight` per event. Keep the event ID when returning weights to the original event records. For HepMC input, your measurement function defines the fiducial cuts and event columns. [HepMC guide](HEPMC.md)

Choose a fixed-order calculation of the same process with the same observable definitions, fiducial region and units. A calculation file pairs each event column with an observable registered in NNLOJET. Supply the run card and define the Chebyshev maps and degrees as below. This command computes the cross section, the moments and their scale variations, then reweights the events:

```sh
maxent-upgrade match prior.npz calculation.json upgraded.npz
maxent-upgrade check upgraded.npz --selection
maxent-upgrade check upgraded.npz
```

For a jet transverse momentum defined to vanish when that jet is absent, the axis can declare that value explicitly. Use the identical definition on the prior. A [complete calculation and run card](../examples/nnlojet_moments/README.md) show how to change the process, add measurements and reuse the integration. For the same physics setup as a released calculation, replace `calculation.json` with its identifier. For a table you have already computed, use `maxent-upgrade fit prior.npz targets.json upgraded.npz`. Here is a complete illustrative table for an absolute rapidity. Replace the numbers with your calculation.

```json
{
  "config": {"born": {"y_abs": {"range": [0, 2.4], "map": "lin"}}},
  "cross_section_pb": 12.4,
  "moments": [
    {"observable": "y_abs", "degree": 1, "value": -0.12, "error": 0.004},
    {"observable": "y_abs", "degree": 2, "value": -0.31, "error": 0.006}
  ]
}
```

Each `value` is the normalized average of the polynomial. Give its absolute numerical or combined error. Include `stat_error` separately when `error` also contains a scale uncertainty. The optional `selection` string records the cuts applied upstream. A [table from an NNLO integration](../examples/own_prior/targets.json) shows how each scale choice carries its own moments and rate.

## Identify the measurement function

Define each ID once in `config`. A Born or recoil ID is the input event column.
For a joint ID, supply the two column names in the same order as the degree pair.
Each product uses the coordinates of its two axes. To use a different
interval in a product, declare its `range` explicitly in that block. For an
axis used only in products, give both the interval and map under `range` and
`map`. Always use the intervals of the **calculated** moments.

```json
{
  "born": {
    "mass": {"map": "lin", "range": [60, 140]},
    "angle": {"map": "lin", "range": [-1, 1]}
  },
  "mixed": {
    "mass_angle": {
      "observables": ["mass", "angle"], "n": 2
    }
  }
}
```

The target row
`{"observable":"mass_angle","degree":[1,2],"value":0.03,"error":0.002}`
specifies ⟨T₁(u_mass)T₂(u_angle)⟩. Supply the desired product degrees up to the
declared maximum. Individual observables can also supply a sparse set of degrees.
For an even correction, give degrees 2 and 4 alone. The fit then has no odd-degree
constraint. Supply target rows in any order. Automatic selection keeps the supplied
degrees up to the highest one it resolves against the prior. It needs an
`error` per central tower moment. To impose every supplied degree yourself, set
`"moment_selection":false` inside `config`. You may then omit the errors for a
whole tower. Input variations are refitted at the same degrees. Hard constraints
can omit errors on these variations. Soft constraints need the errors of each
member. Use `lin`, `log` or `["bw", pole_mass, width]`. The logarithmic map
requires a positive interval and the Breit–Wigner map a nonnegative mass range.
The coordinates clip to the declared interval.
`T_n(cos θ) = cos(nθ)` defines the Chebyshev convention.

For recoil, a smooth window can turn on fixed order above the singular region.
For example, declare `"recoil":{"pt":{"range":[20,500],"map":"log","profile":{"a":20,"b":40,"c":500}}}`
alongside the Born definitions. For this tower, each supplied moment is
⟨w T_n⟩/⟨w⟩. Provide the window fraction ⟨w⟩ separately under
`"rates":{"pt":{"value":0.31,"error":0.002}}` in the target file. The same rule
holds for a joint block carrying a window on either axis. Fixed-order booking and
reweighting use the same map, window and endpoints. The paper documents the physics
choice of transition for each process.

The recoil window rises from zero at `a` to one at `b` and cuts off at `c`.
For a recoil spectrum, omitting `c` places this cut at the upper map endpoint.
It must be at least as large as `b`. Set `"c": null` for no upper cut, or
give `d > c` for a smooth fall to zero between `c` and `d`. Use `"inherit"`
to apply the same window in a product. An independently specified product
window with no `c` has no upper cut.

## Products with a recoil window

Suppose you want to constrain a rapidity distribution at high transverse
momentum as well as the inclusive rapidity and recoil spectra. Use a direct
windowed recoil constraint and the same window for the products. The
following is a complete observable definition for the three columns
`weight`, `y_abs` and `pt` (in GeV).

```json
{
  "born": {"y_abs": {"range": [0, 3], "map": "lin"}},
  "recoil": {
    "pt": {
      "range": [20, 500], "map": "log", "transition": "windowed",
      "profile": {"a": 20, "b": 40, "c": 500}
    }
  },
  "mixed": {
    "y_pt": {
      "observables": ["y_abs", "pt"], "n": 2,
      "profile": {"pt": "inherit"}, "include_rate": false
    }
  }
}
```

Choose the degrees in a separate file `degrees.json`.

```json
{"y_abs": [1, 2], "pt": [1, 2, 3], "y_pt": [[1, 0], [1, 1]]}
```

The first product measures rapidity in the recoil window. Its second
polynomial is one, but its window still multiplies the event. The second
product also depends on the recoil within that window. Both conditional
averages need the same window fraction as the recoil spectrum. In a table
you supply yourself, give that fraction under both `rates.pt` and
`rates.y_pt`. Here `include_rate` is false because the recoil spectrum
already fixes the fraction. Keep the default when the product uses a distinct
window, for instance the product of two jet windows.

Set the product profile of each coupled recoil axis explicitly. Use
`"inherit"` for the same window, an object for a different one, or `null`
for an unwindowed axis. Coupled recoil spectra use `"transition": "windowed"`.
The default blended spectrum has a prior contribution in the transition
region and need not be consistent with a direct product constraint.
For a blend, the fixed-order window fraction must be strictly between zero
and one, and the prior must have a nonzero complementary contribution.
The direct window prescription also permits a fraction of one.

For independent integration records, save the first block as
`observables.json` and run

```sh
maxent-upgrade moments observables.json fixed_order.npz targets.json --degrees degrees.json
maxent-upgrade fit prior.npz targets.json upgraded.npz
maxent-upgrade check upgraded.npz --bins pt 0 20 40 100 200 500
```

For a new NNLOJET calculation put the two objects under `config` and
`degrees` in the calculation file. The integration supplies the window
fractions and their statistical correlations with the moments.

## Book targets or supply the numbers

Write the observable definitions in `observables.json`. With a signed fixed-order
sample, book all requested averages and their errors once:

```sh
maxent-upgrade moments observables.json fixed_order.npz targets.json --orders 6 --cross-section 12.4
maxent-upgrade fit prior.npz targets.json upgraded.npz
```

The two samples need one finite value per constrained observable per record,
and a `weight` column. Only the shower prior requires strictly positive individual
weights. Signed contributions in the integration sample must give a positive fiducial
total and positive window integrals. The fixed-order record ordering is independent
of that of the prior. If the records carry common scale choices, supply their absolute
integration weights in `weight_scales[choice, record]`, with row zero equal to
`weight`, and string `scale_labels[choice]` if available. These weights must have a
common overall normalization across choices. Member cross sections are the central
rate times the ratio of signed sums. An integrator with separately normalized samples
can instead supply each varied rate directly.

## Correlated subtraction terms and independent runs

Local subtraction terms share a phase-space point with the real contribution. Keep their signed contributions together when estimating a numerical error. If your integrator exposes independent trials, the accumulator takes the observable values for each trial and a matrix of signed weights, one row per scale and one column per contribution:

```python
from maxent_upgrade import MomentAccumulator

job = MomentAccumulator(config, degrees={"y_abs": [1, 2]}, job_id="real-001",
                        channel="real", scale_labels=["central", "up", "down"])
for trial_id, observables, weights_pb in trials:
    job.fill_group(trial_id, observables, weights_pb)
job.save("real-001.npz")
```

An independent trial contributes in pb **before** division by the number of trials. Include rejected trials with no contributions. Trial IDs increase within each job. Use independent streams and distinct job IDs. Split additive contributions by `channel`. If the integrator already returns complete equal-statistics run estimates in pb, use `unit="run"` and pass each run to `add_integrals` in the accumulator's `raw_labels` order. The first entry is always the fiducial cross section. Combine the saved jobs and fit the table:

```sh
maxent-upgrade merge-moments jobs/*.npz -o targets.json --replicas 100
maxent-upgrade fit prior.npz targets.json upgraded.npz
```

The merge averages independent trials within each channel and adds the channel estimates. It propagates the full central covariance of the raw integrals into the rates and normalized moments. By default numerical replicas draw the raw integrals together using that covariance. Set `keep_groups=True` on all jobs to resample complete trial vectors instead. Scale variations are evaluated separately with their own rate. [Measurement definitions](../MOMENT_CONSTRUCTION.md)

## Return variations to your analysis

The optional `variations` object groups member inputs by source. Each member gives
a `label`, its own `moments` and, for absolute predictions, its `cross_section_pb`.
The central map definitions apply to every row. Each varied input must identify
exactly the same degrees. Include all window fractions for that member. To vary
only a normalization, supply a label and a cross section. For shower variations on
the same events, supply the name of the positive replacement prior column as
`prior_weight_column`. Statistical replicas from independent integrations use the
source `stat` (at least two members). For a covariance-based calculation using
common-run integrals see the [correlated-input interface](STUDY_API.md).

The output records the number of fitted moments per ID in `moment_orders` and their
actual degrees in `moment_degrees_json`, for example `{"angle":[2,4]}`. For the
optional `fixed_orders` setting, give a count of supplied tower degrees in ascending
order. A count of one in this example imposes degree two.

The output contains all input fields plus `weight_upgraded` and, per source,
`weight_<source>[member,event]` and `labels_<source>`. Sum a weight array over
selected rows for the corresponding fiducial cross section. Without a supplied
central cross section the outputs sum to one. No second fit is needed when the
analysis selection changes.

## Check the moments returned by the fit

```sh
maxent-upgrade check dy_weights.npz --selection
maxent-upgrade check dy_weights.npz
maxent-upgrade check dy_weights.npz --source scale --member "muR = 2 m_ll, muF = 2 m_ll"
```

The selection report gives both means, their errors and the decision for every supplied degree. The signal-to-noise ratio (SNR) divides the absolute shift by the fixed-order error. The separate prior error assumes independent events. It gives a check on finite prior statistics and does not enter the selection rule. For individual spectra the default retains all supplied degrees through the highest with SNR above one, with at least one degree for recoil. Explicitly supplied products are imposed as a set. Their individual SNR values do not test a correlated set of moments. The last command uses a scale label from the absolute-rapidity example. Each
report compares the prior and fitted averages of the **same measurement function**
with its target. A windowed row shows the mean of the window times the polynomial
over the full fiducial sample. A blended row includes the complementary prior
contribution. Window fractions appear as separate rows when imposed. The signed
residual is the achieved mean minus the target. These dimensionless quantities
also apply to an output normalized in pb.

The NPZ field `constraint_checks_json` stores the central rows and each source's
labeled variation rows. Each row identifies its observable, degree, measurement
kind and hard or soft treatment. `input_error` gives the total error in
the same units as the constraint. Where the fit reports a separate numerical
uncertainty, `integration_error` appears under **MC error**. The fit warns
when a hard constraint misses its target by more than this error, using the
total error when no separate estimate is available. The warning ignores
absolute residuals below `1e-12`.

For a windowed moment or a blend, give `stat_error` on both the conditional
moment and its window fraction. Supply their statistical covariance as
`covariance_with_rate` on the moment row when available. For each entry in
`variations.scale` that supplies moments, the fit varies the moment and
fraction together. The scale error is half the range of the resulting
targets, including the central one, at fixed prior. Tables booked from
records or grouped contributions use this common half-range with each
member's own integration error. This affects the widths of soft constraints
when `"soft_errors": "total"` is selected.

With both statistical errors and paired scales, the fit assumes independent
statistical errors if the covariance is missing. The check records this
assumption in `input_error_model`. Without paired scales, any remaining
nonstatistical errors enter in quadrature. If either statistical error is
unknown, omit the covariance. The fit then combines the two marginal total
errors in quadrature, even when scale variations are present.
A joint significance test needs the integration covariance.

For hard constraints the package checks whether a weighted average of the actual
prior events could give the requested values. A contradiction may involve a
linear combination of moments even when each target lies inside its own range.
A separating bound is checked on every event before rejecting a target. A
nonconstant feature exactly at its minimum or maximum would require zeroing
events away from that endpoint. A target on a slanted face of the convex
hull can have the same problem. The support test checks nonnegative
feasibility. It warns when it identifies a boundary, and can be inconclusive. A larger shower sample may fill a missing region. To fit fewer moments, change `degrees` for a new calculation or supply `--max-degree OBS N` for a released calculation. This changes the constraints and is recorded with the weights. A feasible target can retain a residual from the regularized fit. Inspect the achieved values in
the saved check. Gaussian soft targets with positive widths can trade agreement
for a smaller change to the prior.

The same workflow is available in memory:

```python
from maxent_upgrade import book_targets, fit_targets

targets = book_targets(fixed_order, config, orders=6, cross_section_pb=12.4)
ensemble = fit_targets(prior, targets)
weights = ensemble.arrays()["weight_upgraded"]
```

For arbitrary event functions, covariance from common integration runs or variations
that deliberately change the measurement map, use the [direct API](REFERENCE.md) and
[correlated-input interface](STUDY_API.md). The package also supplies a [joint-moment
example](../examples/custom_observables.py) and an [uncertainty
example](../examples/custom_uncertainties.py).
