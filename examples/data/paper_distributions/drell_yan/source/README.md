# Choosing a degree for the Drell–Yan moments

[Figure](../degree_scan.pdf) · [Mass](depth_mass.dat) · [Absolute rapidity](depth_rapidity.dat) · [Recoil](depth_recoil.dat)

Each row gives a maximum fitted degree `D`. The first two scans vary mass
and rapidity together, holding the recoil degree at 16. The recoil scan
holds the other two degrees at 12. The production fit selected (12, 11, 16)
individually.

- `median` gives 100 times the median absolute fractional difference from
  the fixed-order shape, with one entry per bin. `prior` gives the same
  quantity before reweighting. Each distribution is normalized over the
  compared bins.
- `shift` is the absolute difference between the fixed-order and prior
  moments. `error` combines the integration error and half the seven-point
  scale range in quadrature. Their ratio `SNR` sets a degree choice.
  `selected` marks the last degree for which the ratio exceeds one. The
  fit includes the lower degrees as well.
- Recoil uses 15 logarithmic bins from 30 to 500 GeV. `hard` repeats the
  comparison in the 11 bins wholly above 60 GeV with a fresh normalization.
  The shift and error refer to the conditional moment within the window.

The input moments for recoil were accumulated on the logarithmic map from
30 to 2500 GeV and re-expressed on 30 to 500 GeV. At high degree this
amplifies errors in the original integrals. For a new calculation, use the
desired map when booking the moments.

Run `pdflatex fig_depth.tex` in this directory with PGFPlots 1.18 to draw
the figure from the three tables.
