# Real Higgs, diphoton and Z+jet examples

These compact event samples make the remaining three paper applications runnable
without generating new events or requesting an authors' archive:

```bash
python examples/application_demo.py ggh --output ggh_demo --plot
python examples/application_demo.py aa --output aa_demo --plot
python examples/application_demo.py zj --output zj_demo --plot
```

Install with `python -m pip install '.[plot]'` first. Each command performs a new
fit to the released moments, followed by six coherent scale variations, twenty
common-run integration replicas and two transition variations. The Higgs input
also supplies 58 PDF members. Missing PDF/shower sources are recorded explicitly.
`--prior PATH` replaces the bundled sample; `--bootstrap N` controls the number
of integration replicas.

The outputs are `posterior.npz` (all original arrays and absolute pb weights),
two histogram files, `acceptance.npz`, `report.json` and, with `--plot`,
`comparison.pdf/png`. Every member has its own absolute normalization.

| Application | Constrained distribution | Further analysis |
|---|---|---|
| Higgs | Higgs transverse momentum | Leading-jet momentum and the stored photon fiducial selection |
| Diphotons | Pair transverse momentum | Photon separation and a subleading-photon threshold of 40 GeV |
| Z+jet | Second-jet momentum | Jet balance and a second-jet threshold of 60 GeV |

The plots show differential cross sections before and after reweighting. For
each observable, the scale and transition bands, PDF variations, target-integration
errors and finite-sample errors appear directly on the distribution whenever
available. The selected event weights keep their original normalization. The
[constraint-study workflow](../../../docs/STUDY_API.md) also evaluates the covariance
from refitting the prior.

The Higgs example uses the released NNLO rate, about 39.47 pb. The paper's Higgs
plots use a separate N3LO normalization of 48.58 pb; the compact example does not
silently substitute that rate. The diphoton mass map clips outside [80,700] GeV
as in its booked measurement functions; this interval is not an additional
fiducial cut. The compact Z+jet fit uses 200,000 events and the unchanged default
regularization; its central residual is below one integration MC error.
Its hardest bins still need a local-statistics check.
`input_agreement` records every central/varied fit, while `local_statistics`
records counts, effective counts and largest-event concentration. Inspect both
before using a tail prediction.

Moment residuals and the separate window-rate residuals are both recorded;
the figure's scalar residual summarizes the moments. On two numerical threads
on an Apple M6 with 24 GiB RAM, the full fit/variation steps took 3.27 s for
Higgs, 1.65 s for diphotons and 7.86 s for the 200,000-event Z+jet fixture.
These timings exclude event-file loading, output writing and plotting, and
depend on hardware and numerical libraries.

## Reading the checks on the compact samples

When using `maxent-upgrade match` with these events, run `maxent-upgrade check` on the output and compare the residuals with the integration errors. For a scale variation, give `--source scale --member` followed by the quoted scale label. Repeat the checks when changing generators.

* For Higgs production, `pT_H_above` measures the fraction above the 1 TeV upper edge of the recoil window. Regularization shifts this fraction by less than $2\times 10^{-8}$ in absolute terms. The integration error on the fraction is smaller still, which triggers the warning.
* For diphoton production, the mass map runs from 80 to 700 GeV. Events outside that interval contribute to the polynomials at the nearest endpoint. Their four-momenta and their contributions to the cross section are retained.
* For Z+jet production the support check can be inconclusive for some scale choices. The joint fit on this sample reproduces the moments within their integration errors. Check the effective statistics in the bins of interest before using the weights.

## Sampling and generation provenance

The Higgs and diphoton files contain 80,000 rows, and Z+jet contains 200,000,
selected uniformly without replacement using
seed731132 over the concatenated valid original rows in basename-sorted source
order. This rule was fixed before fitting. The
[exporter](../../export_application_fixture.py) preserves source-file index,
source row, unique event ID, original weight, source normalization and inclusion
probability. The JSON companion records every original file hash and count,
generator cross-section metadata and the final fixture hash.

The fit weight is exactly
`original_weight * source_normalization / inclusion_probability`.
For diphotons, **each source has its own `sigma_pb/n_generated` factor** before
concatenation. Omitting those factors would change the mixture of exclusive
hardness slices and merged/box contributions. Higgs and Z+jet retain the relative
weights used by the original analyses; the fitted target sets the final rate.

- **Higgs:** four existing Pythia on-shell gluon-fusion chunks, 2,000,000 inclusive
  events in total. The sample retains Higgs/leading-jet kinematics and the stored
  photon fiducial flag. The latter is applied after the inclusive fit.
- **Diphotons:** the existing merged MG5+Pythia sample and its loop-induced box
  contributions, 10,644,601 positive finite selected rows across nine sources.
  The original photon four-vectors are retained. The source generation already
  applies the paper's fiducial/isolation definitions; source normalization and
  merging metadata remain in the JSON companions.
- **Z+jet:** the no-MEC parton-level jet analysis of the existing DY production,
  with the original lepton selection and at least one selected jet; 914,685
  valid source rows. Jet definitions are anti-kT R=0.4, pT>20 GeV, |y|<4.4 and
  lepton separation>0.4. `gidx` retains the original generator association.

The compact fits have different statistics from the full paper productions.
Uniform sampling avoids adding new kinematic quotas; it does not guarantee
that all tails remain well populated. No full source archive is needed to run
these examples, and source paths in historical metadata are not runtime inputs.

The Z+jet size was chosen after a declared numerical-quality comparison of
80,000 and 200,000 uniform rows, at fixed constraint orders and three ridge
values. The smaller default-ridge fit left a 3.30-MC-error residual; the larger
one reduced it to 0.652 while retaining 91.1% of prior effective statistics.
Lowering the ridge on the smaller sample was less effective and the smallest
value failed. The complete [comparison](zj_sample_size_check.json), including
that failure, is retained. No independent prediction reference was used to
choose the size, and neither full-paper settings nor default regularization
were changed.

Continuous jet spectra exclude absent-jet sentinel values and require pT>20
GeV. Jet balance requires a second jet above 60 GeV. These are absolute spectra
with the original fitted normalization, not conditional shapes normalized to
the selected events. The report also records the unselected fractions.
