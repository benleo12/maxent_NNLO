# Continuum diphoton mass and scattering angle

The [mass and Collins–Soper spectra](mass_cs.npz) and the fitted moments come from the same 40 NNLOJET runs with CT18NNLO and both scales set to the diphoton mass. See the [run card](../../../../runcards/gg_moments2.run). The mass grid combines whole bins up to 1 TeV. The Collins–Soper spectrum is an additional check on the angular moments.

The prefixes are `mass` and `cs`. The edges are in GeV for mass. The reference, original shower (`prior`) and reweighted (`prediction`) arrays contain probabilities per bin. Divide by bin widths for the densities. The reference and fit arrays have seven rows in run card order. Each row uses its own full fiducial cross section. The fixed-order ratios use row zero of the reference. The `mc` fields are MC errors at the central scales, including the covariance with the normalization. The fiducial cross sections are in `sigma_fb`.

The [ATLAS comparison](distributions.npz) uses the [measured mass bins](https://doi.org/10.17182/hepdata.77381.v1/t2) up to 1.7 TeV. The additional angular comparison uses the [measured pseudorapidity difference](https://doi.org/10.17182/hepdata.77381.v1/t6) through tanh(|Δη|/2). That observable differs from the Collins–Soper angle at finite recoil. The two angular histograms must be kept separate.

The [scale variations](scale_spectra.npz) store reweighted bin probabilities for the merged (`v6`) and shower-only (`v4`) samples. The suffixes `m`, `eta`, `dd` and `pt_atlas` denote the ATLAS grids. For fixed order use `pt` and the two sample-specific `angle` grids for the azimuthal separation. Each spectrum has a matching edges array. The seven rows follow the scale order in the run card.
