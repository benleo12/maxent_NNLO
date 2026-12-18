# Dilepton recoil and acoplanarity

[Figure](recoil_and_phistar.pdf) · [Binned predictions](comparison.npz) · [Angular moments](angular_moments.json) · [Fit example](../../../dy_acoplanarity.py)

The first fit uses dilepton mass, absolute rapidity and transverse momentum.
The second adds the rate and six Chebyshev moments in a window in lepton acoplanarity.
Both fits use fixed order. The ATLAS data only enter the comparison.

The figure uses all selected MG5+Pythia events and the [released Herwig sample](../../HERWIG_GENERATION.md).
The latter retains every event above 60 GeV in recoil and weights the sampled events below 60 GeV by the inverse sampling probability.
The example defaults to a smaller Pythia sample. Supply the released Herwig file to reproduce the Herwig results.
The tables retain the Born-level ATLAS bins up to 470 GeV in [recoil](https://doi.org/10.17182/hepdata.92377.v3/t4)
and up to 10 in [acoplanarity](https://doi.org/10.17182/hepdata.92377.v3/t5).

## Reading the arrays

Each row gives fractions of the full fiducial rate, including events outside the plot in the denominator.
To compare integrated fractions, sum the bins before taking their ratio.

```python
import numpy as np

with np.load("examples/data/paper_distributions/drell_yan/comparison.npz") as data:
    tail = data["phistar_atlas_edges"][:-1] >= 2.522
    measured = data["phistar_atlas_ref"][0, tail].sum()
    for model in ("pythia_prior", "pythia_base", "pythia_plus", "minnlo"):
        predicted = data[f"phistar_atlas_{model}"][0, tail].sum()
        print(model, round(predicted / measured, 3))
```

- Choose `qt` (GeV) or `phistar`, followed by `atlas` or `fo`. The suffixes `edges`, `ref` and `reference_stat` give boundaries, reference fractions and the experimental bin errors or fixed-order MC errors. Divide fractions by bin widths for densities. The top panels also use the separate `fine_fo_edges` and `fine_fo_density`.
- Choose `pythia` or `herwig`, followed by `prior`, `base` (production fit) or `plus` (additional angular fit). The independent `minnlo` sample uses signed weights without truncation.
- Priors and data have one row. Each theory calculation has seven rows in (renormalization, factorization) order (1,1), (2,2), (½,½), (2,1), (1,2), (½,1), (1,½). In ratios to fixed order, vary both fits together with the denominator. Compare each MiNNLO variation to the central fixed-order reference.
- The suffix `stat` gives MC errors at fixed weights. The 20 rows of `replicas` resample the integration runs. The figure combines their standard deviation with the MC error in quadrature. For the fit including acoplanarity, the diamonds carry MC statistical errors and the violet band gives the theory uncertainty. The fine fixed-order densities have corresponding statistical errors in `fine_fo_stat`.
- The suffix `halves` gives separate fits to odd and even integration runs. The four rows of `plus_tests` change the window start to 0.22 and 0.44, estimate the local power using the preceding bin, or use a constant density within bins.

The angular inputs use the same 298 integration runs as the production inputs.
The window rises from 0.33 to 0.66 and ends at 10. We use a logarithmic map from 0.33 to 10.
We interpolate the density inside each fixed-order bin by a power law with the local logarithmic slope, preserving its integral.
The configuration and seven target tables in `angular_moments.json` can be used directly with the example.
