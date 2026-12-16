# maxent_upgrade

Use fixed-order QCD moments to reweight an existing positive-weight shower sample. The program returns one replacement weight per event and a set of weights for each supplied variation. Event IDs, kinematics and the order of the events stay unchanged.

## Reweight your events

Install the package from a checkout with `pip install .`. Put the prior weights in the `weight` column of an NPZ file and give each observable its own column. Keep any event IDs and quantities needed for later analysis in the same file. Use identical observable definitions, units and fiducial cuts for the prior and fixed order.

```sh
maxent-upgrade match prior.npz calculation.json upgraded.npz
maxent-upgrade check upgraded.npz --selection
maxent-upgrade check upgraded.npz
```

**For a new fixed-order calculation**, the calculation file pairs each event observable with its NNLOJET name and specifies the map, interval and polynomial degrees. A product moment identifies both observables and both degrees. The run card supplies the process, cuts, PDFs and scales. Install the NNLOJET moment patch once. The command then integrates the cross section and the requested moments together, saves a reusable table and fits the event weights. [Run card and working calculation file](examples/nnlojet_moments/README.md)

**For a calculation supplied with the code**, replace `calculation.json` with its identifier. This route needs only NumPy. For example, try the released Drell–Yan inputs on the accompanying events:

```sh
maxent-upgrade match examples/data/dy_prior.npz dy upgraded_dy.npz
maxent-upgrade check upgraded_dy.npz --bins pT_ll 0 30 60 100 200 500
```

Use `maxent-upgrade inspect dy` to see the cuts and required event columns before using your own generator. Available calculations cover neutral- and charged-current Drell–Yan (`dy`, `wp`, `wm`), gluon-fusion Higgs (`ggh`), diphoton (`aa`) and Z+jet (`zj`) production. The two charged-current identifiers use production moments. The [spin study](docs/W_CONSTRAINT_TUTORIAL.md) also constrains lepton angles. [All paper examples](examples/README.md)

**If you have your own moments**, use `maxent-upgrade fit prior.npz targets.json upgraded.npz`. Each table entry gives the observable ID, Chebyshev degree, normalized fixed-order average and numerical or combined error. Include the fiducial cross section for weights in pb. You can also accumulate these inputs in another integrator, including correlations between subtraction terms. [Own inputs, joint moments and correlated errors](docs/NEW_PROCESSES.md)

To follow section 6 of the paper, [fit two Higgs rapidity moments and predict a third](examples/nnlojet_moments/README.md). The example includes the shower events and the NNLO inputs, so you can run it without a new integration.

## Use the weights

Use `check --selection` to see the prior and fixed-order averages, their numerical errors and the degrees selected for each observable. The selection divides the shift by the quoted fixed-order error. Explicitly requested products enter the fit together. Use `check` to compare the achieved moments and window fractions with their targets. A regularized fit may leave a residual.

A large effective sample can still have a poorly populated tail. Run `check --bins` with **any saved observable** and the bin edges of your analysis. The output gives the raw count, the effective counts before and after the fit, and the fraction of each fitted bin carried by its largest event. For a cut, give the lower and upper edges of the accepted interval.

`weight_upgraded` already includes the prior weight. Sum it over a bin or cut. With a fiducial rate supplied, the result is in pb. The corresponding sum of each row of `weight_scale` gives the same prediction for the scale choice in `labels_scale`. For a new integration use `--replicas N` to propagate correlated numerical errors in additional fits. Scale and integration errors are reported separately. The fit can change predictions for other observables through their correlations in the prior.

The [HepMC guide](docs/HEPMC.md) explains how to measure your own observables and attach the fitted weights to the original records. A [Higgs example with Rivet](examples/own_analysis/README.md) compares fiducial cross sections and differential bins with direct sums after photon cuts.

[API reference](docs/REFERENCE.md) · [Moment definitions](MOMENT_CONSTRUCTION.md) · [Validation](docs/VALIDATION.md) · [Paper reproduction](REPRODUCE.md)

## Citation

Benoît Assi, *Maximum-entropy reweighting of color-singlet samples* (2026).

For the letter's NNLO Z+jet recoil moments (`load_moments("dy", nnlo_zj=True)`), also cite B. Assi, R. Poncelet and J. Whitehead, *Positive-weight moment matching at NNLO and beyond* (2026), IFJPAN-IV-2026-23, MCNET-26-35.

MIT license. See [LICENSE](LICENSE).
