# Lepton charge asymmetry and acceptance

The [asymmetry](../figure.pdf) compares the same weighted events at three
lepton thresholds. The prior uses its original charge rates. The two fits
use the NNLO rate for each charge and both constrain production kinematics
and the polar angle. The second also uses moments of the decay angles and
recoil. At each threshold the NNLO reference and the fit vary
their scales and PDFs together. The [theory bands](../asymmetry_bands.npz) also include the shower and transition variations for both fits. Only the baseline cut at 20 GeV has an
[ATLAS measurement](https://arxiv.org/pdf/1109.5141).

The [acceptance map](../regional_acceptance.pdf) gives each bin's
contribution to the difference from NNLO at a lepton threshold of 30 GeV.
Its denominator is the full baseline cross section for the charge shown.
A filled dot marks a cell whose scale envelope includes zero. An open circle marks a cell where only the statistical uncertainty includes zero. The seven coherent differences are stored in `scale_differences_pp`. The
three recoil intervals start at 0, 25 and 50 GeV. The three polar intervals
are [0, 0.6], (0.6, 0.7) and [0.7, 1] in absolute polar cosine.

## Reproduce the figures

Use NumPy, Matplotlib, pdfLaTeX and PGFPlots 1.18. From this directory run

```sh
python3 plot_w.py --output proof
```

The script reads the [full-study tables](../) and calls
[the asymmetry exporter](export_asymmetry.py) to combine the baseline
NNLO integration with the other two thresholds. It writes two standalone
vector PDFs. The error bars on each prediction show MC statistical uncertainties. For the LO+PS prior we propagate independent Poisson errors on the two unweighted event counts, retaining the cross section per event for each charge. The fitted predictions and NNLO reference have separate uncertainties in the ratios.

## Check the 32 GeV acceptance

The [additional comparison](../acceptance.pdf) uses the entire baseline
sample and the subset with W transverse momentum above 50 GeV. Each
difference uses the appropriate denominator. The [acceptance table](../acceptance.csv)
includes paired errors for the changes between fits.

```sh
python3 export_acceptance.py ../../../w_predictivity/full_study
pdflatex fig_w_acceptance.tex
```
