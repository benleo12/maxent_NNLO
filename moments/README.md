# Fixed-order moments, released for use with your own prior

These tables hold the fixed-order inputs of the paper (`../README.md`, Citation).
The NNLO Z+jet calculation of the letter (STRIPPER, R. Poncelet) is in the two
`ppzj-moments_NNLO_*.xml` files, as produced (m0 with p_T^ℓℓ > 30 GeV, m1 with p_T^ℓℓ > 5 GeV).
`load_moments("dy", nnlo_zj=True)` takes the p_T^ℓℓ moments of m0 in place of the Drell-Yan
recoil tower. The `zj` table is a separate NLO calculation with jet towers. Each JSON
file describes itself, and `maxent_upgrade.load_moments` turns it into the two inputs of
`upgrade()`:

```python
from maxent_upgrade import upgrade, load_moments

moments, config = load_moments("dy")       # the constraint set used in the paper
result = upgrade(events, moments, config)  # events: your prior, see below
print(result.describe())
```

`python moments/load_moments.py [dy wp wm aa ggh zj]` prints, for each table:
- each tower and the `events` array it reads (reference towers are never imposed);
- the maps and windows;
- where the numbers come from (NNLOJET run and run card);
- the default constraint set.

Complete scripts:
- `examples/upgrade_with_released_moments.py` (the upgrade);
- `examples/bands_with_released_moments.py` (the scale, bootstrap, matching and PDF bands).

| table | process | order | runs | default towers | also in the table |
| --- | --- | --- | --- | --- | --- |
| `dy_nnlo_moments` | pp → Z/γ* → ℓ⁺ℓ⁻, 13 TeV, ATLAS fiducial | NNLO | 298 | `mll` (BW, 12), `y_abs` (lin, 12, of which the SNR rule imposes 11 on the paper's prior), `pT_ll` window 30→60 GeV, cut 500 (log, 20) | `abs_costh` (\|cos θ*\|, lin [0, 1], 6), joint `mll_x_abs_costh` (16), lepton-pT reference towers `pT_l1` (log [27, 200], 6) and `pT_l2` (log [27, 150], 6); the moved `pT_ll` windows (`dy_nnlo_moments_winvar`) |
| `w_nnlo_moments_WP`, `_WM` | pp → W± → ℓν, 7 TeV, ATLAS fiducial | NNLO | 40 per charge | `m_w` (BW, 12), `y_abs` (lin, 12), `pt_w` window 25→50 GeV, cut 500 (log, 20) | decay-angle window `ctw_window` (flat for \|cos θ*\| < 0.6, zero beyond 0.7; lin, 6), optional; full-range `ctw_full` (8); joint `pt_w_x_ctw` (16); the moved `pt_w` windows (`w_nnlo_moments_W{P,M}_winvar`); CT18NNLO members (`w_nnlo_moments_W{P,M}_pdf`) |
| `aa_nnlo_moments` | pp → γγ, 8 TeV, ATLAS fiducial | NNLO | 40 | `m_aa` (log, 6), `abs_costh_aa` (\|cos θ*\|, lin [0, 1], 6), `pt_aa` window 28→56 GeV, cut 500 (log, 12) | the moved `pt_aa` windows (`aa_nnlo_moments_winvar`) |
| `ggh_nnlo_moments` | gg → H (on-shell, heavy-top limit), 13 TeV, inclusive | NNLO | 40 | `y_abs` (lin, 6), `pT_H` window 37→74 GeV, cut 1000 (log, 12); the default `pT_H` tower is the 54→108 GeV window of `ggh_nnlo_moments_winvar_cc` | the moved `pT_H` windows (`ggh_nnlo_moments_winvar_cc`; earlier ones in `ggh_nnlo_moments_winvar`); CT18NNLO members (`ggh_nnlo_moments_pdf`, `ggh_nnlo_moments_pdf_cc`) |
| `zj_nlo_moments` | pp → Z(→ℓ⁺ℓ⁻) + jet, 13 TeV, ATLAS fiducial, ≥ 1 jet | NLO | 40 | `mll` (BW, 6), `y_abs` (lin, 6), `ptj1` (12) and `ptj2` (6) windows 30→60 GeV, cut 1000, joint `ptj1_x_ptj2` (16), all windowed | `ptj2` to 8 orders; the paper's acoplanarity tower `aco`, window 0.687→1.374 (log [0.687, π], 8; the optional tower imposes 4); the earlier `pimdphi` window 0.05→0.2 (log, 12; the optional tower imposes 4); the moved windows of both jets (`zj_nlo_moments_winvar`) |

The default depths and transitions are part of each table
(`default_constraints.max_orders` and `.transition`), so `load_moments(process)` returns
the default constraint set without further arguments. The optional towers are one argument
away: `load_moments("wp", recoil=["pt_w", "ctw_window"])`,
`load_moments("zj", recoil=["ptj1", "ptj2", "aco"])`.

## Transitions

By default a recoil tower enters through the blend of the paper: the solver forms the targets
μ_n = (1 − r) ⟨T_n⟩_{p, 1−w} + r ⟨T_n⟩_{FO, w} from the windowed moments and the window rate
of the table, so the prior's spectrum is kept below the window and fixed order rules above it.
Joint moments are imposed in the windowed form only, and every tower a joint block couples
must be windowed too: `load_moments` returns `transition="windowed"` for every recoil tower
when a joint block with a window is requested, and for the Z+jet towers always, which is the
configuration behind the authors' Z+jet solves. On their earlier prior these keep 61.7% with
the jet towers, 35.9% with the joint moments and 35.3% with the `pimdphi` tower added. On the
paper's prior they keep 92.6% with the joint moments and 86.4% with the `aco` tower added.

For the inclusive Z+jet fit, both jet windows rise from 30 to 60 GeV. The
individual logarithmic maps span 30–1000 GeV in the fit. The 16 products use
the original 10–1000 GeV map on each axis, together with a separate constraint
on the mean product of the two windows. Changing the endpoints of the product
maps would also require terms with one index zero in the same double window.
Use `maxent-upgrade inspect zj` to see the definitions.

## Matching windows

The matching uncertainty moves the transition region of every recoil tower down to about
[⅔ v_m, ⁴⁄₃ v_m] and up to about [⁴⁄₃ v_m, ⁸⁄₃ v_m], where the expansion parameter of the
matching-scale rule is about 0.4 and 0.1: its threshold 0.2 varied by a factor of two.

| recoil tower | nominal (a, b) | `window="down"` | `window="up"` | upper edge | moved windows: table (key) |
|---|---|---|---|---|---|
| Drell-Yan `pT_ll` | (30, 60) | (20, 40) | (40, 80) | cut at 500 GeV | `dy_nnlo_moments_winvar` (A, B) |
| W± `pt_w` | (25, 50) | (17, 34) | (33, 66) | cut at 500 GeV | `w_nnlo_moments_W{P,M}_winvar` (A, B) |
| Higgs `pT_H` | (54, 108) | (37, 74) | (72, 144) | cut at 1000 GeV | `ggh_nnlo_moments_winvar_cc` (nominal D, up E); down is the main table's |
| diphoton `pt_aa` | (28, 56) | (19, 38) | (37, 74) | cut at 500 GeV | `aa_nnlo_moments_winvar` (A, B) |
| Z+jet `ptj1`, `ptj2`, `ptj1_x_ptj2` | (30, 60) | (20, 40) | (40, 80) | cut at 1000 GeV | `zj_nlo_moments_winvar` (A, B) |

The Higgs window starts at the color-corrected matching scale, 54 GeV, with the color factor C_A
in place of C_F. `load_moments("ggh")` imposes it on its own acting range [54, 1000] GeV. Its
lower window is the main table's (37, 74), the letter's window.

The window tables also hold windows the package no longer uses: the doubled width (v_m, 4 v_m)
(key C), the earlier Higgs windows around 37 GeV in `ggh_nnlo_moments_winvar`, an earlier
central-scale booking of (54, 108) there (key D) and the (54, 216) window of
`ggh_nnlo_moments_winvar_cc` (key F). They stay for the record.

`load_moments(process, window="down")` (or `"up"`) returns the main table with the recoil tower
replaced by the moved one: its moments, its rate and its `profile`, which the solver uses (do
not change it). For Z+jet both jet towers and their joint block move together. Every other tower
is the main table's, and the seam check is skipped for the moved window.
`released.windows(process)` gives the three profiles.

The Drell-Yan and W lower windows start below the lower end of their log map (30 and 25 GeV).
There the booked measurement function is w(v) T_n(−1), since u is clipped to [−1, 1]. The
package evaluates the prior's events the same way, so nothing changes in the call.

**The diphoton windows and the earlier Higgs windows around 37 GeV** come from dedicated NNLOJET
runs (channels R, RV and RR, seeds 101–140, `runcards/gg_winvar.run` and `ggh_winvar.run`), which
also book the nominal window: it reproduces the main table, with a worst pull of 2.1 (Higgs) and
0.7 (diphoton) over the twelve orders and window rates of 0.21659 against 0.21661 (Higgs) and
0.28041 against 0.28070 (diphoton), well within their errors (field `validation`). Their rates
are ratios of run means, not the main tables' mean of per-run rates. Their window rate
is W0_V / σ_fid, with σ_fid from the six channels of the main run. They carry per-run
accumulators at all seven scales.

**The Higgs windows from 54 GeV** (`ggh_nnlo_moments_winvar_cc`) come from runs like those
(channels R, RV and RR, seeds 101–140, the same phase-space points, `runcards/ggh_winvar_cc.run`
with the patches `nnlojet_patch/winvar_cc_*.f90.patch`), with per-run accumulators at all seven
scales. They also book the 37 GeV window, which reproduces the main table with a worst pull of
2.07 over the twelve orders. The nominal (54, 108) window reproduces its earlier central-scale
booking with pulls of at most 2.2.
Their CT18NNLO members (`ggh_nnlo_moments_pdf_cc`) come from the member runs below, with
channels R, RV and RR and the same phase-space points. Member 0 reproduces the main table with
worst pulls of 1.9 (`y_abs`) and 1.0 (`pT_H`).

**The other moved windows** (Drell-Yan, W±, Z+jet) come from runs at the central scale only,
with the channels whose windowed moments are nonzero (R, RV and RR; LO, V and R for Z+jet). Each
run books the nominal and the moved windows on the same phase-space points. A moved window V
enters by the difference method:
- ⟨T_n⟩_V = ⟨T_n⟩_nominal of the main table + (⟨T_n⟩_V − ⟨T_n⟩_nominal) of these runs;
- R_V = R_nominal of the main table + (ΣW0_V − ΣW0_nominal) of these runs / (n_runs σ_fid).

Its Monte Carlo error is the run jackknife of the difference, added in quadrature to the main
table's. Its scale errors are the main table's. These windows do not combine with `scale=` or
`runs=`. The nominal window of the new runs reproduces the main table within statistics (field
`validation`): worst pulls 1.93 (Drell-Yan), 1.97 and 1.23 (W+, W−), 0.76 and 1.04 (the two
jets) and 1.82 (Higgs). Each table's `provenance` names the runs.

## CT18NNLO members

For W± and the Higgs boson, `<table>_pdf.json` holds the moments of the CT18NNLO members 0–58,
the inputs of the PDF band. They come from one NNLOJET run per member, at full NNLO and the
central scale. Every member uses the Vegas grid of member 0 and the same seeds, so all members
integrate the same phase-space points and their differences are strongly correlated. The runs
are short and are meant for these differences only.

`load_moments(process, pdf_member=k)` adds member k minus member 0 to the central moments of
every imposed tower, and does the same for the window rate. `pdf_member=0` returns the central
moments. For the W towers the members cover `m_w`, `y_abs`, `pt_w`, `ctw_window` and
`ctw_full`. For the Higgs boson they cover `y_abs` and `pT_H`. `sigma_fid_ratio[k]` is the
member's fiducial cross section over member 0's. Re-solve once per member, with the orders and
multipliers of the central solve, and form the band with
`released.hessian_band(x)`, where x[k] is the result of member k. CT18NNLO is a 90% CL set, and
the band is divided by 1.645 for 68% CL unless `cl68=False`. Member 0 reproduces the main
tables within 2.2 standard deviations (field `validation`).

## The acoplanarity tower of the paper

`load_moments("zj", recoil=["ptj1", "ptj2", "aco"])` adds four moments of the lepton-pair
acoplanarity x = π − Δφ_ℓℓ to the default Z+jet constraint set. The window rises from 0.687 to
1.374 and the log map runs over [0.687, π]. 0.687 is the first bin edge of the NLO
distribution above 2 arctan(30 GeV / m_Z) = 0.636, the acoplanarity at the jets' matching scale.
Fixed order is valid there.

The tower is integrated from the binned NLO distribution of the same runs (`dphil_a`, 32
bins), not booked event by event. Its field `binned` holds the bin edges and the in-bin
average of w(x) T_n(u(x)) per bin, taken with the in-bin shape of the authors' Z+jet prior.
Per run and scale, each moment is the sum over bins of the bin fraction times that average.
The per-run file carries these sums (`aco_0` … `aco_8`, with `aco_norm` = 1), so `scale=` and
`runs=` work as for every other tower. The in-bin shape of another prior changes the four
imposed moments by at most 3 × 10⁻⁴ (`binning_errors`, not included in the errors). Built the
same way from their binned distributions, the event-level `ptj1` and `pimdphi` towers of the
table are reproduced within one standard deviation in their first four orders.

The earlier acoplanarity tower `pimdphi` (window 0.05 → 0.2) stays in the table. Both
constrain `events["pimdphi"]`, so impose one of them.

## What your prior must provide

`events` is a dict of equal-length arrays:
- the observables named by the table (the `observable` field of each tower, printed by
  `load_moments.py`);
- the strictly positive prior weights under `weight`.

Both sides must integrate the same phase space. Restrict your events to the table's `fiducial`
selection, with the observables defined as there. For the Higgs boson, use the inclusive table
with an inclusive prior. For Z+jet, keep only events with at least one jet; an event without a
second jet can carry `ptj2 = 0` (any value below the window gives the same result).
`pimdphi` (Z+jet) is π − Δφ of the two Born leptons, in radians. `m_w` (W) is the invariant
mass of the Born charged lepton and the neutrino.

Two definitions matter most:

* **Born-level leptons.** Every lepton observable is taken before QED final-state radiation
  (not a ΔR-dressed lepton), as in a QCD-only fixed-order calculation. Bare leptons make a
  mass tower spend its resolution undoing radiation.
* **Decay angles** are Collins-Soper angles in the boson rest frame.
  - For the Z and for the photon pair, the towers use the absolute value, \|cos θ*\| on
    [0, 1] (`abs_costh`, `abs_costh_aa`), with the Collins-Soper z axis along the pair's
    longitudinal momentum.  Compute
    \|cos θ*\| = \|p1⁺ p2⁻ − p1⁻ p2⁺\| / (m √(m² + p_T²)) with p± = E ± p_z of the two
    leptons (photons), exactly as NNLOJET's `eval_abscosthstCS_ll` (`_gam12`).
  - For the W, the table uses `ctw1 = cos θ* + 1` of the charged lepton, so that the window
    can be written on a positive variable.  This angle is SIGNED: cos θ* =
    sign(p_z^W) [(E_ℓ + p_zℓ)(E_ν − p_zν) − (E_ℓ − p_zℓ)(E_ν + p_zν)] / (m √(m² + p_T²))
    (`eval_costhCS_w`); the full-range reference tower `ctw_full` uses the same angle
    unshifted (`ctw`).

A prior that lacks the channels the corrections populate pays in effective statistics. Under
the same diphoton input, the authors' merged γγ + γγj prior retains 94.87% of its own effective
count (94.9% in the stored solve), and their Pythia 2 → 2 prior retains 3.95% (`result.effN_retained`;
4.0% in the stored solve). That 2 → 2 solve, like
every diphoton, Higgs and Z+jet solve of the authors, imposes every order `load_moments` returns
(`moment_selection=False`): every booked order, except the Z+jet second-jet and acoplanarity
towers, booked to 8 and 12 orders and imposed to 6 and 4. On the authors' other priors the resolution criterion selects every
booked order anyway; on the 2 → 2 prior it drops the sixth \|cos θ*\| order, and the default
solve retains 4.4%.

## Schema

One schema for every table.

**`towers[key]`** carries:
- `kind`: `born`, `window`, or `reference` (released for validation, never imposed);
- the `observable` name;
- `map`: `lin`, `log`, or `bw` with `bw = [M, Gamma]`;
- `range`, `orders`, `values`;
- `stat_errors`: the run-to-run scatter divided by the square root of the number of runs;
- `scale_errors`: the half-range over the seven-point variation;
- `numerator_tags` and `denominator_tag`: the NNLOJET accumulators the tower is pooled from.

Window towers add:
- `soft_lo`, the lower end of their logarithmic map;
- the `profile` `{a, b, c[, d]}` of the C² window: w = 6t⁵ − 15t⁴ + 10t³ with
  t = clip((ln x − ln a)/(ln b − ln a), 0, 1), a hard cut at `c`, or a C² fall between `c`
  and `d`;
- the window rate `window_rate` = ⟨w⟩/σ_fid (the mean over the runs of the per-run rate), with
  its two errors;
- `matching_scale_rule`, true where `a` is a recoil matching scale;
- for the acoplanarity tower `aco`, integrated from a histogram: `binned` (above) and
  `rate_norm_tag`, the accumulator its per-run rate is divided by.

**`joint[key]`** carries the joint moments ⟨w_x w_y T_m(u(x)) T_n(u(y))⟩/⟨w_x w_y⟩, keyed
`"m,n"`, with their errors and rate.

**At the top level:**
- `provenance`: the NNLOJET run directory, run name and run card (`../runcards/`), the seeds
  and channels pooled, and `decay_type` for the Higgs boson.
- `default_constraints` lists the default constraint set, with its depths in `max_orders` and
  the towers kept windowed in `transition`.
- `hard_scale_GeV` is the Q of the matching-scale rule α_s(p_T) ln²(Q/p_T) < 0.2.
  `load_moments` uses it to check every recoil window, and prints a warning if one disagrees.
- `scales` gives the seven (μ_R, μ_F) choices in the column order of that production's run
  card (central first; the order differs between run cards).
- `sigma_fid_pb` is the fixed-order cross section of the production inside its selection
  (inclusive for the Higgs boson), with its statistical and scale errors and, where needed, a
  `note`. The loader normalizes nothing; `sigma_fid(process)` returns it, and
  `examples/upgrade_with_released_moments.py` uses it to set the absolute rate of the upgraded
  sample.

**A window table** (`*_winvar.json`, `*_winvar_cc.json`) carries `variant_of`,
`replaces_tower`, its `provenance` (with the main run that supplies σ_fid) and `windows[V]` for
each booked window V, each shaped like a window tower. For Z+jet it carries `replaces_towers` and
`replaces_joint`, and each `windows[V]` holds a `profile`, the `towers` and the `joint` block. A
window without `numerator_tags` is central-scale only.

**A CT18NNLO member table** (`*_pdf.json`) carries `variant_of`, `n_members`, its
`provenance` and `towers[key]`, with `values[k]` per member k (and `window_rate[k]` for a
window tower), and `sigma_fid_ratio[k]`.

**`<table>_runs.json.gz`** holds `{runs, scales, channels, tags, acc[run][tag][scale]}`: every
accumulator above, summed over the perturbative channels of each independent run, at all seven
scales, at full double precision. A window-table file adds `reference`, the main run's
`norm_born` per run.
- Pooling all runs reproduces every released value, error and rate, to 10⁻⁸
  (`tests/test_released.py`). `sigma_fid_pb` is 2.002 × 10⁻³ times the run mean of
  `norm_born`, which NNLOJET stores in fb per unit bin width.
- `load_moments(process, scale=k)` pools at another scale choice.
- `load_moments(process, runs=positions)` pools over a resample of the runs, which is a
  bootstrap replica.

## Moment definitions

The maps are:
- u_lin = 2(v − lo)/(hi − lo) − 1;
- u_log = 2(ln v − ln lo)/(ln hi − ln lo) − 1;
- u_BW = 2(t(v) − t(lo))/(t(hi) − t(lo)) − 1, with t(v) = arctan((v² − M²)/(M Γ)).

Values outside the range sit at the edge (u is clipped to [−1, 1]), in the fixed-order code
and in the package alike.

The moments are:
- Born: μ_n = ⟨T_n(u(v))⟩ over the fiducial region;
- window: μ_n = ⟨w T_n(u(x))⟩/⟨w⟩, on the logarithmic map [`soft_lo`, `range[1]`].

Both are pooled over the independent runs as the ratio of summed numerators to summed
denominators. Each window rate is the mean over the runs of the per-run rate ⟨w⟩/σ_fid, the
convention of the authors' solves. The rate of a moved Higgs or diphoton window is the ratio of
its two run means (W0_V over its own runs, σ_fid over the main runs). The other moved windows add
a difference to the main table's rate. Every table states its conventions in
`provenance.conventions`.

## Caveats

* **Higgs cross section.** `sigma_fid("ggh")` is the inclusive NNLO cross section of the
  production, 39.47 pb (heavy-top limit, μ_R = μ_F = m_H, CT18NNLO). The paper normalizes every
  gluon-fusion sample to the inclusive N3LO cross section of the LHC Higgs Cross Section Working
  Group, 48.58 pb, as the ATLAS analysis it compares with does.
* **The Higgs table is fully inclusive.** Use it with an inclusive prior and cut afterwards.
  The acceptance of any later cut then carries shower accuracy.
* **Z+jet** is computed at μ_R = μ_F = H_T/2 and needs at least one jet. Every tower is
  windowed (above).
* **Reference towers** (\|cos θ*\| and lepton p_T for Drell-Yan, the full-range W decay
  angle) are released so that a user can check predictions against fixed order. They are not
  constraints.
  - The two lepton-p_T towers use the maps compiled into NNLOJET, log [27, 200] and
    log [27, 150].
  - The full-range decay angle has an edge at \|cos θ*\| ≃ 0.78, where the neutrino cut closes
    the Born phase space. Only the recoil and the W width populate the region beyond it, which a
    tower should not impose; the optional `ctw_window` imposes the bulk window instead.
* **The map and the window are part of the target.** The loader reproduces the maps and windows
  compiled into the fixed-order runs; do not change them. A different map converges with clean
  closure onto wrong constraints.
* **Window rates.** Each window rate is the mean over the runs of the per-run rate, the
  convention of the authors' solves, so that the tables reproduce the authors' stored weights
  ([`../REPRODUCE.md`](../REPRODUCE.md)). Pooling the rate as a ratio of sums, like the
  moments, would differ by at most 0.05 statistical standard deviations, except for diphoton
  (0.34), and would move the merged diphoton prior's retained fraction from 94.87% to 94.85%.
  The rate of a moved window is the ratio of two run means (its own runs, the main runs) either way.

All tables were produced by `export_moments.py` from the NNLOJET productions whose run cards
are in `../runcards/`. What they reproduce on the authors' priors is listed in
[`../REPRODUCE.md`](../REPRODUCE.md).
