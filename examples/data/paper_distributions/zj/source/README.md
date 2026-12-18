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
  one jet. Their MC error bars combine 200 shower refits and 20 independent
  refits of the fixed-order moments in quadrature. The scale envelopes in the outer
  panels divide by the central reference. For the fits in the center we use the same
  scale in numerator and denominator. The hatching for the joint fit combines
  shower and transition variations.
- `fig9` contains the [inclusive-fit probabilities](../joint_jets.csv)
  normalized over all fifteen two-jet cells. The joint fit adds the
  joint window fraction and sixteen products. All three panels include the
  gray cell in the normalization. In both jet maps, gray denotes bins with limited statistics, as specified in the legend. Filled dots denote bins whose scale envelope includes unity.

The TeX files are standalone TikZ drawings. Run the following commands here
to reproduce them.

```sh
pdflatex shape_comparison.tex
pdflatex distributions.tex
pdflatex joint_jets.tex
```

## Scale variations

The existing JSON keys `fig7`, `fig8` and `fig9` identify the shape comparison, spectra and inclusive joint distribution, respectively. In the shape comparison and joint distribution the scale variations use the same scale pair in the fit and the reference. A dot marks a cell where the seven-point envelope includes one. Scale members and MC errors are separate.

The MiNNLOPS spectra use the Drell–Yan hard events showered with the same jet and lepton definitions as the LO+PS sample. We shower all hard events with an outgoing QCD parton above 40 GeV and a random quarter of the remainder. The latter carry four times their original weights. Signed weights are retained. We normalize each scale member over its full selection before dividing by the central fixed-order prediction. The seven rows give the central scale pair followed by (2,2), (½,½), (2,1), (1,2), (½,1) and (1,½) in renormalization and factorization scale order.
