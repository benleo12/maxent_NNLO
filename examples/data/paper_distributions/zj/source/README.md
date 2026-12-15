# Jet spectra and correlations

[Shape comparison](../shape_comparison.pdf) · [Spectra](../distributions.pdf) · [Joint spectra](../joint_jets.pdf) · [Binned values](../jet_data.json)

The hard two-jet study and the inclusive fits use different selections and
normalizations. All momenta are in GeV. The shower jets include multiparton
interactions and are clustered before hadronization.

- `fig7` gives the hard pair selection with both jet momenta in [60, 1000).
  The ratios in the 19 populated cells are prior divided by LO. The
  distance uses half the sum of absolute differences in cell probabilities,
  retaining the full hard-region normalization. See the [refinement study](../../zj_refinement/RESULTS.txt)
  for resampling, finer grids and extrapolation to sparsely populated cells.
- `fig8` gives each panel's spectra and ratios on its own grids. The
  central panel compares the two-jet balance within the hard sample for
  250 < leading jet momentum < 500. The separate fit uses four moments
  of each momentum and the joint fit adds four products. The reference is
  LO for two jets. The outer panels compare inclusive fits with NLO for
  one jet. Their numerical bars combine 200 shower refits and 20 independent
  integration-input refits in quadrature. The scale envelopes in the outer
  panels divide by the central reference. Those in the center use the same
  scale in numerator and denominator. The hatching for the joint fit combines
  shower and transition variations.
- `fig9` contains the [inclusive-fit probabilities](../joint_jets.csv)
  normalized over all fifteen two-jet cells. The joint fit adds the
  joint window fraction and sixteen products. All three panels include the
  hatched cell in the normalization.

The TeX files are standalone TikZ drawings. Run the following commands here
to reproduce them.

```sh
pdflatex shape_comparison.tex
pdflatex distributions.tex
pdflatex joint_jets.tex
```
