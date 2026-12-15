# Changelog

## Unreleased

- Use `check --bins` to compare effective event counts and identify large weights in a chosen observable. The selection report includes prior sampling errors.
- Request sparse degree pairs with a zero index, preserve the window on that axis and check product definitions before starting an integration. The joint jet maps and windows are visible in `inspect zj`.
- Propagate the covariance of conditional moments and window fractions for independent weighted records. Retain additional supplied errors when there are no paired scale choices. Include the window fraction uncertainty in soft product constraints.
- Accumulate event histograms directly in each bin, including uncertainty variations, to preserve small tails. Flag large residuals against integration errors and possible support boundaries.
- Carry the scale component of an input uncertainty through soft fits at varied scales. Handle constant conditional moments in grouped integrations.
- Supply the eleven paper figures with the archived inputs, updated reproduction instructions and editable LaTeX sources for the spin, jet and degree studies. Correct the transition uncertainty for the Higgs fiducial plots without changing their central predictions.

## 1.4.0

- Match shower events using a supplied NNLOJET run card or a calculation distributed with the code. Book single and joint Chebyshev moments, retain completed integration runs and return weights for each scale.
- Accumulate signed contributions by independent trial or run. Propagate their covariance into window fractions, normalized moments and numerical replicas.
- Show the prior and fixed-order comparisons for every supplied degree with `maxent-upgrade check --selection`.
- Measure user-defined observables in HepMC and return named fitted weights and cross sections to the selected records. The Higgs example checks their normalization in Rivet.

## 1.3.1

- Save the prior average, fitted target and achieved value for each imposed
  constraint. Read the central or varied fit with `maxent-upgrade check`.
- Reject hard targets when the supplied events prove that their values are
  incompatible. Signed fixed-order inputs and fits with soft constraints remain supported.
- Add a reusable Drell–Yan recoil target with all seven scale choices. The
  [worked example](examples/own_prior/README.md) uses it with two shower generators.

## 1.3.0

- Match a user's positive-weight LO+PS events with a table of Chebyshev moments.
  Each input identifies the observable, its map and interval, and the polynomial
  degree. Joint moments identify both degrees in the declared order of the axes.
- Book the same table from signed fixed-order contributions or supply it directly
  from an integrator. Refitted variation weights carry their own cross sections
  and stay aligned with the original shower events.

## 2026-11-24 documentation

- Preserved the full paper sample inventory and original numerical tables,
  with the inputs and uncertainty checks for the acceptance and retained-statistics plots.
- Distinguished full-study sample counts from the compact runnable fixtures.
  Numerical code, fits and examples are unchanged.

## 1.2.0

- Added a supported constraint-study workflow using the existing fit solver:
  named physical feature blocks, complete common-run covariance, correlated
  training diagnostics, frozen fits and independent prediction checks.
- Propagate the fitted response to both numerical targets and prior sampling,
  including normalization, empirical-prior regularization and declared blended
  targets. Paired model differences retain shared fluctuations.
- Added a small executable tutorial and standalone PDF/PNG/HTML reports, with
  portable results, full covariance and provenance alongside the figures.
- Added optional self-contained frozen fits that retain exact features and
  prior-dependent target ingredients for reload in another numerical environment,
  with exact event/input/definition checks and no new solve.
- Added a real W training-to-validation tutorial using compact shower samples,
  physically declared spin blocks, complete training/reference covariance and
  split-half checks. It records every candidate, paired acceptance changes,
  local event statistics and reusable saved analyses.
- Included real compact priors for every application, preserving source weights,
  event identities and sampling corrections, plus a shared W physical-block
  builder. Higgs, diphoton and Z+jet demonstrations perform fresh fits with
  the available uncertainty sources and selected-observable plots.
- Fixed transition variations when the lower Higgs window comes from the main
  table, and report nonzero exact-target residuals without a misleading zero pull.
- Kept the existing `upgrade` interface, released targets, scientific caches and
  default fit objective unchanged. Plotting remains optional.

This is an additive repository release. No new package-index publication is implied.

## 2026-11-13

- A committed 112,978-event Drell–Yan fixture and complete fit with propagated
  uncertainties, hard-recoil closure, independent decay-angle reference and
  an example analysis cut. Sampling weights, IDs and reference provenance are retained.
- Configuration, input/table hashes and normalization in saved fit provenance.
- Held-out joint-moment residuals and local effective statistics/concentration.
- An optional streaming HepMC adapter with ID-based weight association, tested
  on real Herwig records and small deterministic records. Core solver unchanged.
- Documentation separates input-error propagation, constraint closure and
  independent physics validation.

## 2026-11-12

- A shorter quick start, a catalogue covering every paper configuration and prior
  comparison, and a worked guide to user-defined processes and observables.
- `maxent-upgrade inspect` shows the actual arrays, selection, maps and windows.
  `maxent-upgrade reweight` preserves event order and saves cross-section weights,
  with explicit unit-area and normalization options.
- A self-contained custom-process example demonstrates separate and joint moments.
  An optional plotting script works with any stored event observable.
- The current method is separated into constraints, reweighting, solver and result
  modules. Existing top-level calls and the older histogram imports remain available.
- Clearer result summaries and early errors for empty or non-vector event arrays.
- Band examples accept added constraints and save the cross sections corresponding
  to scale, statistical and PDF re-solves through `released.cross_section`.
- CI exercises supported Python versions, numerical compatibility with the previous
  implementation, command-line use and the complete custom-process example. Its
  Ubuntu 24.04 image supports both Python 3.9 and 3.13.

## Unreleased (2026-11-09)

- The Higgs transition region starts at 54 GeV, the matching scale with the gluon color factor
  C_A in place of C_F (the paper's criterion α_s (C_i/C_F) ln²(Q/p_T) < 0.2). `load_moments("ggh")`
  imposes the p_T^H window 54→108 GeV on its acting range [54, 1000] GeV, from new NNLOJET runs
  at all seven scales with per-run values (`moments/ggh_nnlo_moments_winvar_cc`, run card
  `runcards/ggh_winvar_cc.run`, patches `nnlojet_patch/winvar_cc_*.f90.patch`). The 37 GeV window
  booked in the same runs reproduces the main table (worst pull 2.07), and the 54 GeV window its
  earlier central-scale booking (pulls of at most 2.2).
- The matching uncertainty is the threshold 0.2 of the matching-scale rule varied by a factor of
  two: `load_moments(p, window="down")` and `window="up"` move the transition region to about
  [⅔ v_m, ⁴⁄₃ v_m] and [⁴⁄₃ v_m, ⁸⁄₃ v_m] for every process (for the Higgs boson 37→74 and
  72→144 GeV); `released.windows(p)` returns {"nominal", "down", "up"}. The window names A, B, C
  (and D for the Higgs boson) are gone, and so is the doubled width; their tables stay for the
  record. The letter's Higgs solve is `load_moments("ggh", window="down", qt_basis="booked")`.
- CT18NNLO members of the 54 GeV window (`moments/ggh_nnlo_moments_pdf_cc`), used by
  `load_moments("ggh", pdf_member=k)`. With `window="down"` the members of the 37 GeV window apply.
- `matching_scale(Q, color=...)` takes the color factor C_i/C_F (default 1): 54.3 GeV for
  Q = m_H with color = 9/4. New test `test_higgs_window_from_color_factor`.
- `REPRODUCE.md`: the gg → H rows re-solved with the new default.

## 2026-11-06

- `load_moments` returns the logarithmically mapped window towers (the p_T and jet towers) on
  their acting range, from the window's lower edge to its cut, as Chebyshev polynomials of the
  log map there (`qt_basis="range"`, the default). The booked maps run beyond this range, where
  the measurement functions are constant or zero, so their polynomials are nearly collinear on
  it and the solver's ridge suppressed directions the input resolves. Both maps are affine in
  ln v, so the new moments are exact combinations of the booked ones; values, run-to-run errors
  and scale envelopes are pooled from the per-run accumulators. `qt_basis="booked"` returns the
  moments as booked (the letter and earlier releases). The letter's NNLO Z+jet tower stays as
  booked.
- A window variant uses the interval that covers its own acting range and the main tower's, so
  that it imposes the central solve's polynomials wherever its range allows. A variant released
  without per-run values takes the main tower's errors in the same basis, scaled by the median
  ratio of its booked errors.
- New helpers `released.acting_range` and `released.cheb_affine`; new tests in
  `tests/test_qt_basis.py`. The table tests compare in the booked basis.
- `REPRODUCE.md` lists the paper's solves with this default.

## 2026-11-05

- The docs cite the paper, B. Assi, *Maximum-entropy reweighting of color-singlet samples*
  (2026), as the main reference. It covers every released table. The letter, B. Assi,
  R. Poncelet, J. Whitehead, *Positive-weight moment matching at NNLO and beyond*, stays the
  reference for the NNLO Z+jet p_T^ℓℓ moments. "The paper" now means the former.
- Matching-window variants A, B, C for Drell-Yan, W± and Z+jet (`moments/*_winvar.json`), and
  the Higgs variant D over (54, 108) GeV, through `load_moments(p, window=V)`. For Z+jet both jet
  towers and their joint block move. These variants are central-scale only.
- CT18NNLO member moments for W± and the Higgs boson (`moments/*_pdf.json`), through
  `load_moments(p, pdf_member=k)`. `released.hessian_band` forms the PDF band.
- The paper's Z+jet acoplanarity tower `aco` (window 0.687 → 1.374, log map on [0.687, π],
  4 of 8 orders by default), integrated from the binned NLO distribution:
  `load_moments("zj", recoil=["ptj1", "ptj2", "aco"])`. Optional, as before.
- `load_moments` refuses two recoil towers of one observable.
- `REPRODUCE.md` lists the paper's solves on its priors. Each agrees with the authors' stored
  weights to round-off.
- The examples loop over the new variants and members. No change to the solver.

## 2026-10-27

- The docs cite only the paper, B. Assi, R. Poncelet, J. Whitehead, *Positive-weight moment
  matching at NNLO and beyond*. "The paper" now means its Drell-Yan and gg → H solves only.
- The paper's NNLO Z+jet p_T^ℓℓ moments are released (`moments/ppzj-moments_NNLO_m0.xml`,
  `_m1.xml`). `load_moments("dy", nnlo_zj=True)` imposes them.
- Near round-off, where the dual can no longer resolve a step, the solver takes the full
  Newton step if it lowers the gradient and stops otherwise. It no longer runs out its
  iterations there.
- A recoil tower without `x_hi` is mapped on its booked range. `('bw', M)` takes the default
  width. `compute_fo_moments` books 12 Born and 20 recoil orders by default.
- `load_moments` rejects unknown processes, scales and run lists with a clear message.
- Table notes that named the paper are reworded. No number changes.
- The Quick start has a pointer for users without a sample.
- Small corrections: lepton definition, loader output, `compute_fo_moments` depth,
  `chebyshev_moment` signature, package metadata and a `test` extra.

## 1.1.0 (2026-10-26)

This release matches the paper, B. Assi, R. Poncelet, J. Whitehead, *Positive-weight moment
matching at NNLO and beyond*. Two things in 1.0.0 did not:

- **1.0.0 had only the windowed transition.** Its recoil towers imposed w(v) T_n(u) and the
  window rate w(v), with targets r ⟨T_n⟩_{FO, w} and r. The paper's results use the blended
  transition below, now the default.
- **1.0.0 shipped gluon-fusion Higgs moments from an off-shell production.** The NNLOJET run
  behind its `ggh` table (`ggh_moments2`, run card `ggh_moments.run`) used `decay_type = 0`, an
  off-shell Higgs boson, and its normalization did not reproduce the gg → H cross section (the
  table carried no cross section). The table is now regenerated from the on-shell production
  behind the paper.

### The method

- **Blended recoil targets (the default).** For a recoil tower the target of each order is
  μ_n = (1 − r) ⟨T_n⟩_{p, 1−w} + r ⟨T_n⟩_{FO, w}, formed by the solver from the released
  windowed moments and window rate; the measurement functions are the bare T_n(u(v)), clipped
  at the window's lower edge (and at d for a smooth upper edge c → d), so the ratio q/p is flat
  below the matching scale and the tilt crosses the window smoothly. A hard upper cut c adds
  one constraint, the share above c. This is the construction of the code behind the paper,
  ported unchanged.
- **`transition` per recoil tower**: `"blend"` (default) or `"windowed"` (the 1.0.0
  construction), reported in `result.report["windows"]` and by `describe()`.
- **Joint moments are imposed in the windowed form only.** A joint block that couples a recoil
  tower with `transition="blend"` raises a `ValueError`: blended towers are in general
  inconsistent with fixed-order joint moments. `load_moments` returns `transition="windowed"` for the Z+jet towers (the default
  configuration, also for the solve without joint moments) and for every recoil tower next to a
  windowed joint block.
- A recoil tower without a `profile` uses the step window [x_match, x_hi) under either
  transition (1.0.0 used a separate composite target for it).
- `closure` and `max_pull` are taken over the imposed moments; the
  window shares (a window rate, the share above a cut) are reported in `report["shares"]` and
  by `describe()`.

### The released moments

- `ggh` regenerated from the on-shell NNLOJET production `ggh_moments3` (`decay_type = 3`, run
  card `runcards/ggh_moments3.run`, which replaces `ggh_moments.run`). `sigma_fid("ggh")` is now
  its NNLO cross section, 39.47 pb, with a note that the paper normalizes every gluon-fusion
  sample to the YR4 N3LO cross section, 48.58 pb.
- **Matching-window variants** for gg → H and diphoton: `moments/{ggh,aa}_nnlo_moments_winvar`
  (JSON, CSV and per-run accumulators), from dedicated NNLOJET runs whose run cards
  (`runcards/ggh_winvar.run`, `gg_winvar.run`) and patches (`nnlojet_patch/winvar_*.patch`)
  ship too. `load_moments(process, window="A" | "B" | "C")` returns the main table with the
  recoil tower booked with that window; `released.windows(process)` lists them.
- Every table records its provenance: NNLOJET run directory, run name, run card, seeds and
  channels (and `decay_type` for the Higgs boson).
- Per-run, per-scale accumulators of every table (`<name>_runs.json.gz`, channel sums at full
  double precision), from which `load_moments(process, scale=k)` and
  `load_moments(process, runs=positions)` pool the scale variants and bootstrap replicas of the
  uncertainty bands.
- Window rates are the mean over the runs of the per-run rate, the convention of the authors'
  solves, so that the tables reproduce the authors' weights; 1.0.0 pooled them as the ratio of
  summed accumulators. The two differ by at most 0.05 statistical standard deviations, except
  for diphoton (0.34). Each table records its conventions in `provenance.conventions`.
- Joint blocks carry their `scale_errors`; window-rate scale errors are the half-range over all
  seven scales.

### The package

- `load_moments`, `sigma_fid` and the tables are part of the package (`maxent_upgrade.released`,
  installed with it); `moments/load_moments.py` remains as a command-line printer and keeps the
  1.0.0 name `load`.
- `upgrade()` checks its inputs and stops or warns with a message that names the problem; it
  also warns when a window's profile does not start where its moments were booked.
- New result fields: `effN_retained` (the fraction of a weighted prior's own effective count),
  `max_pull`, `report["towers"]`, `report["shares"]`, `report["q_over_p_range"]`, and
  `describe()`.
- `compute_fo_moments` honours the window profile of each recoil tower and builds the joint
  blocks of `config["mixed"]`.
- The maps and Chebyshev polynomials live in `maxent_upgrade.basis` (`dy_method` remains as an
  alias).
- `export_moments.py` is self-contained and also exports the window variants.
- `alpha_s` is now the two-loop coupling its docstring describes. In 1.0.0 its two-loop term
  carried an extra factor of alpha_s(m_Z), which left it almost one-loop. `matching_scale` now
  gives 28.0 GeV for Q = m_Z, 25.0 GeV for Q = m_W, 27.7 GeV for Q = 90 GeV and 37.3 GeV for
  Q = m_H (1.0.0 gave 27.9, 24.9, 27.6 and 37.1 GeV). The matching scales of the released
  tables (30, 25, 28 and 37 GeV) and the outcome of every `check_seam` call are unchanged.
- Tests (`tests/`), the flowchart (`docs/`), `REPRODUCE.md` and this changelog are new.

### Removed

- `eventlevel/`, the analysis scripts of earlier drafts (windowed-only construction, the
  off-shell Higgs production, earlier priors), `figures/plot_upgrade.py`,
  `examples/example_dy.py`, and the run cards of superseded productions (`dy_moments_full.run`,
  `gg_moments.run`, `ggh_moments.run`).

## 1.0.0

First public release: `upgrade()` with the windowed transition, the legacy histogram path, the
released moment tables with `moments/load_moments.py`, the NNLOJET patch and run cards.
