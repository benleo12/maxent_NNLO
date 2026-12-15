"""Measurement functions and fixed-order moments for user-defined observables.

The same maps and windows must be used on the prior and in the fixed-order calculation.
"""
import warnings

import numpy as np

from ._config import _resolve_shorthand
from .basis import cheb as _cheb, umap as _umap


def resolved_order(snr, threshold=1.0) -> int:
    """Largest moment order n with SNR_n > threshold (0 if none)."""
    snr = np.asarray(snr, float)
    hits = [n for n in range(1, len(snr) + 1) if snr[n - 1] > threshold]
    return max(hits, default=0)


def chebyshev_moment(x, w, n_max, a, b, mp, *, return_error=False):
    r"""Event-level Chebyshev moments <T_1..T_n_max> of observable x under weights w.

        mu_n = sum_i w_i T_n(u(x_i)) / sum_i w_i ,   u = umap(x, a, b, mp)

    This is the weighted sum a fixed-order code performs when it books the observable
    T_n(u(x)); there is no binning.  `mp` is 'lin', 'log', 'bw' or ('bw', M, Gamma);
    values outside [a, b] are clipped to the edge, as in the NNLOJET patch.
    With return_error=True also return the independent-record standard errors.
    """
    x = np.asarray(x, float)
    w = np.asarray(w, float)
    u = _umap(np.clip(x, a, b), a, b, mp)
    C = _cheb(u, n_max)
    s = w.sum()
    means = np.array([(w * C[:, n]).sum() / s for n in range(1, n_max + 1)])
    if not return_error:
        return means
    errors = [np.sqrt(np.sum((w * (C[:, n] - mu))**2)) / s for n, mu in enumerate(means, 1)]
    return means, np.asarray(errors)


def alpha_s(mu, mz=91.1876, az=0.118, nf=5):
    """Two-loop running coupling, normalised at m_Z."""
    mu = np.asarray(mu, float)
    b0 = (33 - 2 * nf) / (12 * np.pi)
    b1 = (153 - 19 * nf) / (24 * np.pi ** 2)
    L = np.log(np.maximum(mu, 1.0) ** 2 / mz ** 2)
    x = np.maximum(1 + az * b0 * L, 1e-9)
    return az / (x + az * (b1 / b0) * np.log(x))


def matching_scale(Q, thr=0.2, lo=3.0, hi=None, n=4000, color=1.0):
    r"""The matching scale v_m for a process with hard scale Q, from power counting:

        v_m = min { pT :  alpha_s(pT) (C_i/C_F) ln^2(Q/pT)  <  thr }      (thr = 0.2)

    Below it unresummed Sudakov logarithms spoil the fixed-order series and the shower
    is kept; above it the fixed order is imposed.  `color` is C_i/C_F, the color factor of
    the incoming partons relative to quarks: 1 for quark-initiated processes, C_A/C_F = 9/4
    for gluon fusion.  With color = 1: 28.0 GeV for Q = m_Z, 25.0 GeV for Q = m_W, 27.7 GeV
    for Q = 90 GeV (diphoton), 37.3 GeV for Q = m_H.  With color = 9/4 and Q = m_H: 54.3 GeV,
    the released Higgs window.  Returns the scale in GeV.
    """
    Q = float(Q)
    hi = 0.9 * Q if hi is None else float(hi)
    pt = np.geomspace(lo, hi, int(n))
    v = float(color) * alpha_s(pt) * np.log(Q / np.minimum(pt, 0.99 * Q)) ** 2
    ok = np.where(v < thr)[0]
    if not len(ok):
        raise ValueError(f"no pT in [{lo}, {hi}] satisfies alpha_s ln^2 < {thr} for Q={Q}")
    return float(pt[ok[0]])


def check_seam(x_match, Q, tol=0.15, label="", thr=0.2):
    r"""Warn when a matching scale disagrees with `matching_scale(Q)` by more than `tol`.

    The matching scale is not a free parameter of the reweighting: the window is
    compiled into the fixed-order run (NNLOJET `eval_w_*`), and the targets are the
    windowed moments <w T_n>/<w> with that window, so `x_match` must mirror it.
    Changing it on the Python side alone imposes moments built with one window
    against features built with another.  This function therefore only warns (it
    prints); moving the matching scale means re-running the fixed order.
    `load_moments` calls it for every recoil window of a released table.

    Returns the rule's value in GeV.
    """
    want = matching_scale(Q, thr=thr)
    if abs(x_match - want) / want > tol:
        print(f"  [matching scale] {label or 'process'}: the window starts at x_match = {x_match:.1f} GeV, "
              f"but alpha_s ln^2(Q/pT) < {thr} at Q = {Q:g} GeV gives {want:.1f} GeV "
              f"({100 * (x_match - want) / want:+.0f}%).  The window is compiled into the fixed-order "
              f"run: to adopt {want:.1f} GeV, change it there and regenerate the moments.")
    return want


def _smootherstep(t):
    """C2 smootherstep 6t^5-15t^4+10t^3, clipped to [0,1]."""
    t = np.clip(t, 0.0, 1.0)
    return np.clip(t * t * t * (t * (t * 6.0 - 15.0) + 10.0), 0., 1.)


def profile_w(x, a, b, c=None, d=None):
    r"""The C^2 window w(x) in ln(x) (the paper's eq. for the recoil window).

    w = 0 for x <= a, rises as 6t^5 - 15t^4 + 10t^3 with t = ln(x/a)/ln(b/a) to 1 at b,
    stays 1, then either stops at a hard cut at c (d None) or falls C^2 to 0 between
    c and d; no upper edge if c is None.  a == b gives a hard lower step.
    The released tables give (a, b, c[, d]) as `profile`; `config` uses the same key.
    """
    x = np.asarray(x, float)
    lx = np.log(np.maximum(x, 1e-30))
    up = (_smootherstep((lx - np.log(a)) / (np.log(b) - np.log(a)))
          if b > a else (x >= a).astype(float))
    if c is None:
        return up
    if d is None or d <= c:
        down = (x < c).astype(float)
    else:
        down = 1.0 - _smootherstep((lx - np.log(c)) / (np.log(d) - np.log(c)))
    return up * down


def _window_fn(x, spec):
    """The window of one observable of a joint block: 1 without a profile, else profile_w."""
    if not spec:
        return np.ones(len(x))
    return profile_w(x, float(spec["a"]), float(spec["b"]),
                     None if spec.get("c") is None else float(spec["c"]),
                     None if spec.get("d") is None else float(spec["d"]))


def _positive_integer(value, label):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{label} must be a positive integer")
    return int(value)


def _degree_pair(pair, name, n):
    """One T0 factor keeps its window. The (0, 0) moment is the window rate."""
    if (not isinstance(pair, (tuple, list)) or len(pair) != 2
            or any(isinstance(d, (bool, np.bool_)) or not isinstance(d, (int, np.integer))
                   or not 0 <= d <= n for d in pair) or not any(pair)):
        raise ValueError(f"{name}: give a degree pair between 0 and {n}, excluding (0, 0)")
    return tuple(map(int, pair))


def _moment_degrees(config, orders, degrees):
    """Use the same set of measurement functions in every booking interface."""
    if orders is not None:
        orders = _positive_integer(orders, "orders")
    degrees = {} if degrees is None else degrees
    if not isinstance(degrees, dict):
        raise ValueError("degrees must name declared observable IDs")
    chosen = {}
    for role in ("born", "recoil", "mixed"):
        for name, spec in (config.get(role) or {}).items():
            if name in degrees and not isinstance(degrees[name], (list, tuple, range, np.ndarray)):
                raise ValueError(f"{name}: supply a list of degrees")
            if role == "mixed":
                n = _positive_integer(spec["n"], name)
                pairs = degrees.get(name, ((i, j) for i in range(1, n + 1) for j in range(1, n + 1)))
                actual = [_degree_pair(pair, name, n) for pair in pairs]
            else:
                default = orders or (12 if role == "born" else 20)
                actual = [_positive_integer(d, name) for d in degrees.get(name, range(1, default + 1))]
            if not actual or len(set(actual)) != len(actual):
                raise ValueError(f"{name}: supply a nonempty set of distinct degrees")
            chosen[name] = sorted(actual)
    if set(degrees).difference(chosen):
        raise ValueError("degrees must name declared observable IDs")
    return chosen


def compute_fo_moments(fo_events, config, x_match=None, x_hi=None, n_max=None,
                       weight_key="weight", scale_key="weight_scales", *, degrees=None):
    r"""Build the `moments` argument of `upgrade` from fixed-order EVENTS held in Python.

    Use this only if you have the fixed-order phase-space points in memory; otherwise
    accumulate the same weighted sums inside your fixed-order code (MOMENT_CONSTRUCTION.md)
    and fill the dict by hand.  `fo_events` is a dict of 1D arrays: every constrained
    observable, the weights under `weight_key`, and optionally a (n_scale, n_event) array
    under `scale_key` with the weight of each scale choice (row 0 = central).

    Pass degrees={ID: [orders or pairs]} for a sparse set of measurements.
    Otherwise use the following defaults.

    * Born towers: <T_n(u(v))> over the full declared range.
    * Recoil towers: the window of `config['recoil'][obs]['profile']` (a, b, c[, d]) when one
      is given, otherwise the hard window [x_match, x_hi).  They get the windowed moments
      <w T_n>/<w> and the window rate <w>/<1>; upgrade() forms the blended (or windowed)
      targets from them, so the same numbers serve either transition.
    * Joint blocks of `config['mixed']`: <w_x w_y T_m(u(x)) T_n(u(y))>/<w_x w_y> for
      m, n = 1..config['mixed'][key]['n'], keyed (m, n), and the joint rate <w_x w_y>/<1>
      (w = 1 for an observable the block gives no profile, as for two Born observables).

    n_max: depth of every tower (default 12 orders for Born towers, 20 for recoil towers).

    Errors: `stat_errors` is the weighted Monte Carlo error, `scale_errors` the half-range
    over the scale rows, `errors` (and `window_errors`) their quadrature sum.
    The pointwise statistical estimate assumes independent integration records.
    Use independent-run errors for correlated real and subtraction contributions.
    Individual weights may be signed. Each normalization sum must be positive.
    """
    config = _resolve_shorthand(config)
    born_cfg = config.get("born", {}) or {}
    recoil_cfg = config.get("recoil", {}) or {}
    mixed_cfg = config.get("mixed", {}) or {}
    w = np.asarray(fo_events[weight_key], float)
    if w.ndim != 1 or not len(w) or not np.isfinite(w).all():
        raise ValueError("fixed-order weights must be a nonempty, finite 1D array")
    fields = set(born_cfg) | set(recoil_cfg)
    for spec in mixed_cfg.values():
        fields.update(spec["observables"])
    for name in fields:
        values = np.asarray(fo_events[name], float)
        if values.shape != w.shape or not np.isfinite(values).all():
            raise ValueError(f"fixed-order {name!r} must have one finite value per weight")
    if n_max is not None and (not isinstance(n_max, (int, np.integer)) or n_max < 1):
        raise ValueError("n_max must be a positive integer")
    wsc = fo_events.get(scale_key)
    if wsc is not None:
        wsc = np.atleast_2d(np.asarray(wsc, float))
        if (wsc.ndim != 2 or wsc.shape[1] != len(w) or not len(wsc) or not np.isfinite(wsc).all()
                or not np.array_equal(wsc[0], w)):
            raise ValueError("weight_scales must be finite (choices, records) with central weight in row zero")

    def check_sums(central_sum, scale_sums, label):
        sums = np.r_[central_sum, scale_sums]
        if not np.isfinite(sums).all() or (sums <= 0).any():
            raise ValueError(f"{label}: the signed weight sum must be finite and positive at every scale")

    check_sums(w.sum(), [] if wsc is None else wsc.sum(axis=1), "fiducial sample")
    chosen = _moment_degrees(config, n_max, degrees)

    def averages(functions, window=None):
        """Accumulate normalized moments and their covariance with the window rate."""
        weights = w if window is None else w * window
        total = weights.sum()
        if window is not None:
            rate_delta = w * (window - total / w.sum()) / w.sum()
            rate_stat = float(np.sqrt((rate_delta * rate_delta).sum()))
        varied = wsc if window is None or wsc is None else wsc * window
        if varied is not None:
            denominators = varied.sum(axis=1)
        means, stat, scale, grouped = {}, {}, {}, {}
        for degree, f in functions:
            value = float((weights * f).sum() / total)
            means[degree] = value
            delta = weights * (f - value) / total
            stat[degree] = float(np.sqrt((delta * delta).sum()))
            if varied is not None:
                alternatives = varied @ f / denominators
                scale[degree] = float(.5 * np.ptp(alternatives))
            if window is not None:
                info = dict(cov=float((delta * rate_delta).sum()), moment_stat=stat[degree],
                            rate_stat=rate_stat, moment_scale=0., rate_scale=0.)
                if varied is not None and len(varied) > 1:
                    info.update(scale_moments=alternatives.tolist(),
                                scale_rates=(denominators / wsc.sum(axis=1)).tolist())
                grouped[degree] = info
        result = dict(values=means, stat_errors=stat,
                      errors={k: float(np.hypot(stat[k], scale.get(k, 0.))) for k in means})
        if grouped:
            result["grouped_errors"] = grouped
        if scale:
            result["scale_errors"] = scale
        return result

    def individual(name, x, lo, hi, mapping, window=None):
        orders = chosen[name]
        polynomials = _cheb(_umap(x, lo, hi, mapping), max(orders))
        results = averages(((n, polynomials[:, n]) for n in orders), window)
        block = {key: series if key == "grouped_errors" else list(series.values())
                 for key, series in results.items()}
        if degrees:
            block["degrees"] = orders
        return block

    def rate_of(wf):
        R = float((w * wf).sum() / w.sum())
        R_stat = float(np.sqrt(((w * (wf - R)) ** 2).sum()) / w.sum())
        R_scale = (0.0 if wsc is None else
                   float(0.5 * np.ptp([(wsc[r] * wf).sum() / wsc[r].sum() for r in range(wsc.shape[0])])))
        return R, R_stat, R_scale

    moments = {"born": {}, "recoil": {}}
    for o in born_cfg:
        a, b = born_cfg[o]["range"]
        mp = born_cfg[o].get("map", "lin")
        x = np.asarray(fo_events[o], float)
        moments["born"][o] = individual(o, x, a, b, mp)

    for obs, rc in recoil_cfg.items():
        xr = np.asarray(fo_events[obs], float)
        soft_lo = float(rc.get("soft_lo", rc["range"][0]))
        xhi = float(x_hi if x_hi is not None else rc["range"][1])
        mp = rc.get("map", "log")
        prof = rc.get("profile")
        if prof:
            a = float(prof.get("a", x_match))
            b = float(prof.get("b", a))
            c = prof.get("c", xhi)
            d = prof.get("d", None)
            if x_match is not None and not np.isclose(float(x_match), a):
                warnings.warn(
                    f"compute_fo_moments: {obs} has a window starting at a={a:g}; x_match={x_match:g} is ignored")
            wf = profile_w(xr, a, b, None if c is None else float(c),
                           None if d is None else float(d))
            xm = a
        else:
            xm = float(rc["range"][0] if x_match is None else x_match)
            wf = ((xr >= xm) & (xr < xhi)).astype(float)
        check_sums(w @ wf, [] if wsc is None else wsc @ wf, obs + " window")
        block = individual(obs, xr, soft_lo, xhi, mp, wf)
        R, R_stat, R_scale = rate_of(wf)
        values = block.pop("values")
        errors = block.pop("errors")
        block.update(window_values=values, window_errors=errors,
                     wprofile_values=values, wprofile_rate=R,
                     rate=R, rate_stat=R_stat, rate_scale=R_scale,
                     x_match=xm, x_hi=xhi, soft_lo=soft_lo)
        moments["recoil"][obs] = block

    if mixed_cfg:
        moments["mixed"] = {}
    for key, mc in mixed_cfg.items():
        ox, oy = mc["observables"]
        pairs = chosen[key]
        (ax, bx), (ay, by) = mc["range"][ox], mc["range"][oy]
        mpx = mc.get("map", {}).get(ox, "log")
        mpy = mc.get("map", {}).get(oy, "log")
        X = np.asarray(fo_events[ox], float)
        Y = np.asarray(fo_events[oy], float)
        prof = mc.get("profile") or {}
        wxy = _window_fn(X, prof.get(ox)) * _window_fn(Y, prof.get(oy))
        Cx = _cheb(_umap(X, ax, bx, mpx), max(i for i, _ in pairs))
        Cy = _cheb(_umap(Y, ay, by, mpy), max(j for _, j in pairs))
        check_sums(w @ wxy, [] if wsc is None else wsc @ wxy, key + " window")
        functions = (((i, j), Cx[:, i] * Cy[:, j]) for i, j in pairs)
        block = averages(functions, wxy if any(prof.values()) else None)
        R, R_stat, R_scale = rate_of(wxy)
        block.update(rate=R, rate_stat=R_stat, rate_scale=R_scale)
        moments["mixed"][key] = block
    return moments


def combine_moments(anchor, target, n=None):
    r"""Precision-weighted combination of two moment dicts for the SAME observable and map.

    `anchor` is the precise lower-order input (e.g. the released NLO Z+jet recoil tower,
    pooled over 40 NNLOJET runs); its scale half-range per moment, `scale_errors` (and `rate_scale` for
    the window rate), is taken as the prior width on the true higher-order value.
    `target` is the higher-order Monte Carlo (e.g. an NNLO Z+jet run with large errors);
    its `stat_errors` (and `rate_stat`) are the measurement widths.  Per moment

        1/s^2 = 1/sA^2 + 1/sT^2 ,      mu = (muA/sA^2 + muT/sT^2) * s^2 ,

    and the same for the rate.  Where the target's error is much larger than the anchor's
    scale width the combination stays at the anchor; where it is much smaller it follows
    the target.  The result is a dict shaped like `target` whose values/rate are the
    posterior means and whose `stat_errors`/`rate_stat` are the posterior widths; it is
    meant to be imposed with `soft_constraints=True` (the widths then set the penalty).
    `errors`/`window_errors` (the SNR veto's total error) are the posterior width (+) the
    anchor's scale half-range.  A `_combine` block records the target's weight per moment.
    Assumes the moments are independent (no covariance is shipped by either input) and,
    for a recoil dict, that both were computed on the same window and map (checked).
    """
    rec = "window_values" in target
    if rec != ("window_values" in anchor):
        raise ValueError("anchor and target must both be recoil dicts or both Born dicts")
    if rec:
        for k in ("x_match", "x_hi", "soft_lo"):
            if not np.isclose(float(anchor.get(k, np.nan)), float(target.get(k, np.nan)), rtol=1e-9, atol=1e-9):
                raise ValueError(
                    f"anchor and target differ in {k}: {anchor.get(k)} vs {target.get(k)}")
    vkey = "window_values" if rec else "values"
    ekey = "window_errors" if rec else "errors"
    muA = np.asarray(anchor[vkey], float)
    muT = np.asarray(target[vkey], float)
    N = min(len(muA), len(muT)) if n is None else int(n)
    if N < 1 or N > min(len(muA), len(muT)):
        raise ValueError("combine only degrees available for both inputs")
    degrees = list(target.get("degrees", range(1, len(muT) + 1)))[:N]
    if degrees != list(anchor.get("degrees", range(1, len(muA) + 1)))[:N]:
        raise ValueError("anchor and target must identify the same polynomial degrees")
    muA, muT = muA[:N], muT[:N]
    sA = np.asarray(anchor.get("scale_errors", np.zeros(N)), float)[:N]
    sT = np.asarray(target.get("stat_errors", target.get(ekey)), float)[:N]
    with np.errstate(divide="ignore", invalid="ignore"):
        pA = np.where(sA > 0, 1.0 / sA ** 2, np.inf)
        pT = np.where(sT > 0, 1.0 / sT ** 2, np.inf)
        both_inf = np.isinf(pA) & np.isinf(pT)
        wT = np.where(np.isinf(pA), 0.0, np.where(np.isinf(pT), 1.0, pT / (pA + pT)))
        wT = np.where(both_inf, 0.5, wT)
        s2 = np.where(np.isinf(pA) | np.isinf(pT), 0.0, 1.0 / (pA + pT))
    mu = (1.0 - wT) * muA + wT * muT
    s = np.sqrt(s2)
    out = dict(target)
    # The original covariance cannot be assigned to a new linear combination.
    out.pop("grouped_errors", None)
    out.pop("covariance_with_rate", None)
    if "degrees" in out:
        out["degrees"] = degrees
    out[vkey] = mu.tolist()
    out["stat_errors"] = s.tolist()
    out["scale_errors"] = sA.tolist()
    out[ekey] = np.hypot(s, sA).tolist()
    meta = dict(n=int(N), target_weight=wT.tolist())
    if rec:
        out["wprofile_values"] = out[vkey]
        RA = float(anchor.get("wprofile_rate", anchor["rate"]))
        RT = float(target.get("wprofile_rate", target["rate"]))
        rA = float(anchor.get("rate_scale", 0.0) or 0.0)
        rT = float(target.get("rate_stat", 0.0) or 0.0)
        if rA > 0 and rT > 0:
            pa, pt = 1.0 / rA ** 2, 1.0 / rT ** 2
            wR = pt / (pa + pt)
            R = (1 - wR) * RA + wR * RT
            rs = (pa + pt) ** -0.5
        elif rA == 0:
            wR, R, rs = 0.0, RA, 0.0
        else:
            wR, R, rs = 1.0, RT, 0.0
        out["rate"] = out["wprofile_rate"] = float(R)
        out["rate_stat"] = float(rs)
        out["rate_scale"] = rA
        meta.update(rate_target_weight=float(wR), rate_anchor=RA, rate_target=RT)
    out["_combine"] = meta
    return out
