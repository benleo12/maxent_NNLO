"""Common observable maps, windows and validation for booking and fitting."""
from copy import deepcopy
import warnings

import numpy as np


def _window_edges(prof, x_match, x_hi):
    """(a, b, c, d) of a recoil window; without a profile, the hard window [x_match, x_hi)."""
    if not prof:
        return float(x_match), float(x_match), float(x_hi), None
    a = float(prof.get("a", x_match))
    b = float(prof.get("b", a))
    c = prof.get("c", x_hi)
    d = prof.get("d", None)
    return a, b, (None if c is None else float(c)), (None if d is None else float(d))


# how a recoil tower meets the prior across its window (config['recoil'][obs]['transition'])
_TRANSITIONS = ("blend", "windowed")
_DEFAULT_TRANSITION = "blend"


def _transition(rcfg, obs):
    tr = rcfg.get("transition", _DEFAULT_TRANSITION)
    if tr not in _TRANSITIONS:
        raise ValueError(
            f"config['recoil']['{obs}']['transition'] must be 'blend' or 'windowed', got {tr!r}")
    return tr


def _check_transitions(config):
    """Reject incompatible measurement functions before booking or fitting."""
    recoil_cfg = config.get("recoil") or {}
    mixed_cfg = config.get("mixed") or {}
    for o, rc in recoil_cfg.items():
        _transition(rc, o)
    # Joint moments are imposed in the windowed form only: a blended tower mixes prior and
    # fixed order through its own window, while a joint moment is pure fixed order, so
    # blended towers are in general inconsistent with fixed-order joint moments.  Every tower
    # a joint block couples must therefore be windowed too.
    for key, mc in mixed_cfg.items():
        if not isinstance(mc.get("include_rate", True), (bool, np.bool_)):
            raise ValueError(f"config['mixed'][{key!r}]['include_rate'] must be boolean")
        if mc.get("transition", "windowed") != "windowed":
            raise ValueError(f"config['mixed']['{key}']['transition'] = {mc['transition']!r}: joint blocks are "
                             f"imposed in the windowed form only (blended towers are in general inconsistent with fixed-order joint moments)")
        for o in mc["observables"]:
            if o in recoil_cfg and _transition(recoil_cfg[o], o) == "blend":
                raise ValueError(
                    f"config['mixed']['{key}'] couples the recoil tower '{o}', whose transition is 'blend'. "
                    f"Joint moments are imposed in the windowed form, and blended towers are in general "
                    f"inconsistent with fixed-order joint moments: set config['recoil']['{o}']['transition'] = "
                    f"'windowed' for every tower the block couples (load_moments does this for a table's joint "
                    f"blocks)")


def _resolve_shorthand(config):
    """Expand portable product references in low-level calls only if needed.

    Explicit low-level maps keep the established defaults and need no copy.
    """
    singles = set(config.get("born") or {}) | set(config.get("recoil") or {})
    for key, block in (config.get("mixed") or {}).items():
        profiles = block.get("profile") or {}
        for axis in _joint_axes(key, block):
            if (profiles.get(axis) == "inherit" or axis not in block.get("range", {})
                    or (axis in singles and axis not in block.get("map", {}))):
                return _joint_maps(config)
    return config


def _number(value, name, *, minimum=None):
    if isinstance(value, bool) or not isinstance(value, (float, int, np.number)):
        raise ValueError(f"{name} must be a number")
    if not np.isfinite(value) or (minimum is not None and value < minimum):
        raise ValueError(f"{name} is out of range: {value}")
    return float(value)


def _fields(record, allowed, label):
    if not isinstance(record, dict):
        raise ValueError(f"{label} must be a JSON object")
    extra = set(record).difference(allowed)
    if extra:
        raise ValueError(f"unrecognized {label} fields: {sorted(extra)}")


def _joint_axes(name, block):
    """Validate IDs before expanding any inherited maps or profiles."""
    axes = block.get("observables")
    if (not isinstance(axes, (list, tuple)) or len(axes) != 2
            or not all(isinstance(x, str) and x.strip() for x in axes) or axes[0] == axes[1]):
        raise ValueError(f"{name}: observables must list two distinct event column names in degree order")
    return axes


def _mapping(name, interval, mapping):
    try:
        values = np.asarray(interval, float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name}: range must contain two finite, increasing endpoints") from exc
    if values.shape != (2,) or not np.isfinite(values).all() or values[1] <= values[0]:
        raise ValueError(f"{name}: range must contain two finite, increasing endpoints")
    if isinstance(mapping, (tuple, list)) and len(mapping) == 3 and mapping[0] == "bw":
        if values[0] < 0:
            raise ValueError(f"{name}: a Breit-Wigner mass interval requires a nonnegative lower edge")
        if all(_number(v, name) > 0 for v in mapping[1:]):
            return
    elif mapping == "lin" or (mapping == "log" and values[0] > 0):
        return
    raise ValueError(f"{name}: use lin, log with positive endpoints, or [bw, pole mass, width]")


def _profile(name, profile, *, default_c=None):
    _fields(profile, ("a", "b", "c", "d"), f"{name} window")
    if not {"a", "b"}.issubset(profile):
        raise ValueError(f"{name}: a window requires a and b")
    a, b = _number(profile["a"], "a"), _number(profile["b"], "b")
    c, d = profile.get("c", default_c), profile.get("d")
    if not 0 < a <= b or (c is not None and _number(c, "c") < b):
        raise ValueError(f"{name}: window edges must satisfy 0 < a <= b <= c")
    if d is not None and (c is None or _number(d, "d") <= c):
        raise ValueError(f"{name}: a smooth upper window requires d > c")


def _joint_maps(config, *, booking=True):
    """Resolve axis references without changing the caller's observable definitions."""
    if not isinstance(config, dict):
        raise ValueError("config must be an object of observable definitions")
    config = deepcopy(config)
    for role in ("born", "recoil", "mixed"):
        blocks = config.get(role, {})
        if not isinstance(blocks, dict) or not all(isinstance(spec, dict) for spec in blocks.values()):
            raise ValueError(f"{role} must map observable IDs to definition objects")
    axes = {}
    for role in ("born", "recoil"):
        for name, spec in config.get(role, {}).items():
            if "range" not in spec or "map" not in spec:
                raise ValueError(f"{name}: specify an interval in range and a map")
            _mapping(name, spec["range"], spec["map"])
            interval = list(spec["range"])
            if role == "recoil" and interval[0] < 1.e-6 and "soft_lo" not in spec:
                # Older tables used this lower bound even on a linear axis.
                # Record the exact endpoint explicitly on new bookings.
                spec["soft_lo"] = interval[0] if booking else 1.e-6
            elif role == "recoil" and "soft_lo" in spec:
                interval[0] = spec["soft_lo"]
            axes[name] = {"range": interval, "map": spec["map"]}
    # An explicit range in a product is local to that product. Single-axis
    # ranges remain the defaults (the inclusive jet measurements use both).
    singles = set(axes)
    for name, block in config.get("mixed", {}).items():
        for field in ("range", "map"):
            if not isinstance(block.get(field, {}), dict):
                raise ValueError(f"{name}: {field} must be keyed by axis")
            for axis, value in block.get(field, {}).items():
                if field == "range" and axis in singles:
                    continue
                defined = axes.setdefault(axis, {})
                if field in defined and not np.array_equal(value, defined[field]):
                    raise ValueError(f"conflicting {field} definitions for observable ID {axis!r}")
                defined[field] = value
    for name, block in config.get("mixed", {}).items():
        profiles = block.get("profile", {})
        if profiles is None:
            profiles = {}
        if not isinstance(profiles, dict):
            raise ValueError(f"{name}: profile must be keyed by axis")
        for axis in _joint_axes(name, block):
            for field in ("range", "map"):
                if field not in axes.get(axis, {}):
                    raise ValueError(f"declare the {field} of joint observable ID {axis!r}")
                block.setdefault(field, {}).setdefault(axis, axes[axis][field])
            if axis in config.get("recoil", {}):
                if axis not in profiles:
                    message = (f"{name}: set profile[{axis!r}] to 'inherit' for the recoil "
                               "window, a window definition, or null for no window")
                    if booking:
                        raise ValueError(message)
                    # Existing tables with no profile were computed without a
                    # window. Do not reinterpret the supplied numbers.
                    warnings.warn(message + ". Reading this table without that window.", stacklevel=3)
                    profiles[axis] = None
                    block["profile"] = profiles
                elif profiles[axis] == "inherit":
                    single = config["recoil"][axis]
                    a, b, c, d = _window_edges(single.get("profile"), *single["range"])
                    profiles[axis] = dict(a=a, b=b, c=c, d=d)
            prof = profiles.get(axis)
            if isinstance(prof, dict) and prof.get("d") is not None and prof["d"] == prof.get("c"):
                # Historical tables encode a hard upper cut as d = c.
                del prof["d"]
    return config


def _definitions(config):
    _fields(config, ("born", "recoil", "mixed", "weight_key", "moment_selection", "fixed_orders",
                     "snr_threshold", "L2", "soft_constraints", "soft_errors"), "config")
    for flag in ("moment_selection", "soft_constraints"):
        if flag in config and type(config[flag]) is not bool:
            raise ValueError(f"{flag} must be true or false")
    for key in ("snr_threshold", "L2"):
        if key in config:
            _number(config[key], key, minimum=0)
    if config.get("soft_errors", "stat") not in ("stat", "total"):
        raise ValueError("soft_errors must be stat or total")
    roles = {}
    for role in ("born", "recoil", "mixed"):
        for name, spec in config.get(role, {}).items():
            if not isinstance(name, str) or not name or name in roles:
                raise ValueError(f"observable IDs must be unique across all constraints: {name!r}")
            roles[name] = role
            if role == "mixed":
                _fields(spec, ("observables", "range", "map", "n", "profile", "transition", "include_rate"), name)
                axes = _joint_axes(name, spec)
                if type(spec.get("n")) is not int or spec["n"] < 1:
                    raise ValueError(f"{name}: specify the maximum joint degree n as a positive integer")
                profiles = spec.get("profile") or {}
                if set(spec["range"]) != set(axes) or set(spec["map"]) != set(axes) or set(profiles) - set(axes):
                    raise ValueError(f"{name}: joint map, range and window IDs must match the named axes")
                for axis, profile in profiles.items():
                    if profile is not None:
                        _profile(axis, profile)
                for axis in axes:
                    _mapping(axis, spec["range"][axis], spec["map"][axis])
            else:
                allowed = ("range", "map", "profile", "transition", "soft_lo") if role == "recoil" else ("range", "map")
                _fields(spec, allowed, name)
                if spec.get("profile") is not None:
                    _profile(name, spec["profile"], default_c=spec["range"][1])
                if "soft_lo" in spec:
                    lo = _number(spec["soft_lo"], "soft_lo")
                    _mapping(name, [lo, spec["range"][1]], spec["map"])
                if role == "recoil" and not spec.get("profile") and spec["range"][0] <= 0:
                    raise ValueError(f"{name}: supply a recoil profile with a positive lower edge")
    _check_transitions(config)
    if not roles:
        raise ValueError("config must define at least one observable in born, recoil or mixed")
    if not isinstance(config.get("fixed_orders", {}), dict):
        raise ValueError("fixed_orders must map observable IDs to degree counts")
    for name, order in config.get("fixed_orders", {}).items():
        if roles.get(name) not in ("born", "recoil") or type(order) is not int or order < int(roles[name] == "recoil"):
            raise ValueError(f"invalid fixed tower degree {name}: {order}")
    return roles
