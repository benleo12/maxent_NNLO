"""Portable Chebyshev targets identified by observable and polynomial degree."""
from copy import deepcopy

import numpy as np

from ._config import _definitions, _fields, _joint_maps, _number, _window_edges
from .constraints import compute_fo_moments, _degree_pair
from .uncertainty import Variation, upgrade_ensemble


def _read_values(entry, *, need_error=True):
    if "value" not in entry:
        raise ValueError("supply a normalized value for each moment and window fraction")
    value = _number(entry["value"], "value")
    if "error" not in entry:
        if need_error or "stat_error" in entry:
            raise ValueError("supply error for automatic degree selection, or set moment_selection to false "
                             "to impose the supplied degrees without input errors")
        return value, None, None
    error = _number(entry["error"], "error", minimum=0)
    stat = _number(entry.get("stat_error", error), "stat_error", minimum=0)
    if stat > error:
        raise ValueError("stat_error must not exceed total error")
    return value, error, stat


def _targets(config, payload, *, varied=False):
    roles = _definitions(config)
    by_name = {name: {} for name in roles}
    rate_covariance = {name: {} for name in roles}
    without_covariance = {name: [] for name in roles}
    if not isinstance(payload.get("moments"), (list, tuple)):
        raise ValueError("moments must be a list of entries with observable, degree and value")
    for row in payload["moments"]:
        _fields(row, ("observable", "degree", "value", "error", "stat_error", "covariance_with_rate"), "moment")
        name, degree = row.get("observable"), row.get("degree")
        if not isinstance(name, str) or not name.strip() or degree is None:
            raise ValueError("each moment needs an observable ID and a degree or degree pair")
        if name not in roles:
            raise ValueError(f"undefined observable ID {name!r}; declared IDs: {list(roles)}")
        if roles[name] == "mixed":
            degree = _degree_pair(degree, name, config["mixed"][name]["n"])
        elif type(degree) is not int or degree < 1:
            raise ValueError(f"{name}: degree must be a positive integer")
        if degree in by_name[name]:
            raise ValueError(f"duplicate moment {name} degree {degree}")
        need_error = (config.get("soft_constraints", False) or
                      (not varied and roles[name] != "mixed" and config.get("moment_selection", True)
                       and name not in config.get("fixed_orders", {})))
        entry = _read_values(row, need_error=need_error)
        if "covariance_with_rate" in row:
            rate_covariance[name][degree] = _number(row["covariance_with_rate"], "covariance_with_rate")
        elif "stat_error" in row:
            without_covariance[name].append(degree)
        by_name[name][degree] = entry

    packed = {"born": {}, "recoil": {}, "mixed": {}}
    if not isinstance(payload.get("rates", {}), dict):
        raise ValueError("rates must map observable IDs to window fractions")
    rates = dict(payload.get("rates", {}))
    for name, ordered in by_name.items():
        role = roles[name]
        spec = config[role][name]
        if not ordered:
            raise ValueError(f"no moment rows supplied for {name}")
        with_errors = [entry[1] is not None for entry in ordered.values()]
        if any(with_errors) and not all(with_errors):
            raise ValueError(f"{name}: supply errors for every degree or omit them all")
        if role == "mixed":
            keys = sorted(ordered)
            target = {column: {degree: ordered[degree][i] for degree in keys}
                      for i, column in enumerate(("values", "errors", "stat_errors"))}
        else:
            columns = ("values", "errors", "stat_errors") if role == "born" else (
                "window_values", "window_errors", "stat_errors")
            target = {column: [ordered[degree][i] for degree in sorted(ordered)]
                      for i, column in enumerate(columns)}
            target["degrees"] = sorted(ordered)
        if not all(with_errors):
            for key in ("errors", "window_errors", "stat_errors"):
                target.pop(key, None)
        if name in config.get("fixed_orders", {}) and config["fixed_orders"][name] > len(ordered):
            raise ValueError(f"{name}: fixed order count exceeds the number of supplied degrees")
        if role == "recoil":
            lo, hi = spec["range"]
            a = (spec.get("profile") or {}).get("a", lo)
            target.update(x_match=a, x_hi=hi, soft_lo=spec.get("soft_lo", lo))
        if role == "recoil" or (role == "mixed" and any((spec.get("profile") or {}).values())):
            if name not in rates:
                raise ValueError(f"supply the fixed-order window fraction in rates[{name!r}]")
            fraction = rates.pop(name)
            _fields(fraction, ("value", "error", "stat_error"), "window rate")
            rate, error, stat = _read_values(fraction, need_error=config.get("soft_constraints", False))
            if not 0 < rate <= 1:
                raise ValueError(f"{name}: window fraction must lie in (0,1], with stat_error <= error")
            target["rate"] = rate
            if error is not None:
                target.update(rate_stat=stat, rate_scale=np.sqrt(max(0., error**2 - stat**2)))
            # _read_values defaults a missing statistical error to the total.
            # Only separate the scale contribution when both components are explicit.
            if "stat_error" in fraction and without_covariance[name]:
                target["independent_stat_degrees"] = without_covariance[name]
        elif role == "mixed":
            target["rate"] = 1.0
        if rate_covariance[name]:
            if name not in payload.get("rates", {}):
                raise ValueError(f"{name}: covariance_with_rate needs a declared window fraction")
            sr = target.get("rate_stat")
            for degree, covariance in rate_covariance[name].items():
                sm = ordered[degree][2]
                if sr is None or sm is None or abs(covariance) > sm * sr * (1 + 1e-8) + 1e-18:
                    raise ValueError(f"{name} degree {degree}: invalid statistical covariance with the window rate")
            target["covariance_with_rate"] = rate_covariance[name]
        packed[role][name] = target
    for name, block in config.get("mixed", {}).items():
        profiles = {k: v for k, v in (block.get("profile") or {}).items() if v}
        if len(profiles) != 1:
            continue
        axis, profile = next(iter(profiles.items()))
        if axis not in packed["recoil"]:
            continue
        single = config["recoil"][axis]
        edges = _window_edges(single.get("profile"), *single["range"])
        product = (profile["a"], profile["b"], profile.get("c"), profile.get("d"))
        if edges == product and not np.isclose(packed["mixed"][name]["rate"],
                                               packed["recoil"][axis]["rate"], rtol=1.e-10, atol=0.):
            raise ValueError(f"{name} and {axis} must use the same window fraction")
    if rates:
        raise ValueError(f"unexpected window rates: {sorted(rates)}")
    return packed, {name: set(rows) for name, rows in by_name.items()}


def _rows(config, computed, *, central=None):
    """Use each member's own statistical error and the common scale half-range."""
    rows, rates = [], {}
    for role, blocks in computed.items():
        for name, target in blocks.items():
            source = target if central is None else central[role][name]
            scales = source.get("scale_errors")
            if role == "mixed":
                values = target["values"]
                degrees = sorted(values)
            else:
                values = target["window_values"] if role == "recoil" else target["values"]
                degrees = range(len(values))
            for i in degrees:
                if role == "mixed":
                    degree = list(i)
                else:
                    degree = target["degrees"][i] if "degrees" in target else i + 1
                stat = target["stat_errors"][i]
                row = dict(observable=name, degree=degree, value=values[i], stat_error=stat,
                           error=float(np.hypot(stat, 0. if scales is None else scales[i])))
                if "grouped_errors" in target:
                    key = i if role == "mixed" else degree
                    row["covariance_with_rate"] = target["grouped_errors"][key]["cov"]
                rows.append(row)
            if role == "recoil" or (role == "mixed" and any((config[role][name].get("profile") or {}).values())):
                stat = target["rate_stat"]
                rates[name] = dict(value=target["rate"], stat_error=stat,
                                   error=float(np.hypot(stat, source.get("rate_scale", 0.))))
    return dict(moments=rows, **({"rates": rates} if rates else {}))


def book_targets(fixed_order, config, *, orders=None, degrees=None, cross_section_pb=None, selection=None):
    """Book a portable table from independent integration records.

    For sparse measurements pass a dictionary such as
    degrees={"y": [2, 4], "y_pt": [[1, 0], [1, 2]]}. A zero index keeps
    the window of that axis. Scale weights share the central normalization.
    """
    declared = deepcopy(config)
    config = _joint_maps(config)
    _definitions(config)
    for name, spec in config.get("recoil", {}).items():
        if "soft_lo" in spec:
            declared["recoil"][name]["soft_lo"] = spec["soft_lo"]
    weight_key = config.get("weight_key", "weight")
    central = compute_fo_moments(fixed_order, config, n_max=orders, degrees=degrees, weight_key=weight_key)
    table = dict(config=declared, **_rows(config, central))
    if selection is not None:
        table["selection"] = str(selection)
    if cross_section_pb is not None:
        if _number(cross_section_pb, "cross_section_pb") <= 0:
            raise ValueError("cross_section_pb must be positive")
        table["cross_section_pb"] = cross_section_pb
    if "weight_scales" in fixed_order:
        sample = dict(fixed_order)
        scales = np.atleast_2d(np.asarray(sample.pop("weight_scales"), dtype=float))
        labels = sample.get("scale_labels", [f"scale {i}" for i in range(len(scales))])
        if np.asarray(labels).shape != (len(scales),) or len(set(map(str, labels))) != len(labels):
            raise ValueError("scale_labels must contain one distinct label per scale row, central first")
        variations = []
        central_sum = np.asarray(sample[weight_key], float).sum()
        for weights, label in zip(scales[1:], labels[1:]):
            sample[weight_key] = weights
            shifted = compute_fo_moments(sample, config, n_max=orders, degrees=degrees, weight_key=weight_key)
            member = dict(label=str(label), **_rows(config, shifted, central=central))
            if cross_section_pb is not None:
                member["cross_section_pb"] = float(cross_section_pb * (np.sum(weights) / central_sum))
            variations.append(member)
        if variations:
            table["variations"] = {"scale": variations}
    return table


def _attach_window_errors(central, variations):
    """Keep coherent scales and covariance for effective window numerator and blend errors."""
    scales = [central] + [v.moments for v in variations.get("scale", ()) if v.moments is not None]
    members = [central] + [v.moments for group in variations.values() for v in group if v.moments is not None]
    for member in members:
        for role in ("recoil", "mixed"):
            for name, block in member[role].items():
                covariances = block.get("covariance_with_rate", {})
                independent = block.pop("independent_stat_degrees", ())
                if len(scales) == 1:
                    independent = ()
                errors = {}
                for degree in (*covariances, *independent):
                    i = degree if role == "mixed" else block["degrees"].index(degree)
                    field = "values" if role == "mixed" else "window_values"
                    stat = block["stat_errors"][i]
                    info = dict(cov=covariances.get(degree, 0.), moment_stat=stat, rate_stat=block["rate_stat"])
                    if degree not in covariances:
                        info["assume_independent"] = True
                    if len(scales) > 1:
                        conditions = [m[role][name] for m in scales]
                        info.update(scale_moments=[c[field][i] for c in conditions],
                                    scale_rates=[c["rate"] for c in conditions])
                    else:
                        # A covariance between the statistical components says
                        # nothing about the rest of the supplied uncertainties.
                        total = block["errors" if role == "mixed" else "window_errors"][i]
                        info.update(moment_scale=np.sqrt(max(0., total**2 - stat**2)),
                                    rate_scale=block["rate_scale"])
                    errors[degree] = info
                if errors:
                    block["grouped_errors"] = errors


def fit_targets(events, table):
    """Fit every supplied member. Return an EnsembleResult with one row per event."""
    _fields(table, ("config", "selection", "moments", "rates", "cross_section_pb", "variations", "methods", "integration"), "target table")
    config = _joint_maps(table.get("config"), booking=False)
    central, ids = _targets(config, table)
    if "event_id" in events and np.shape(events["event_id"]) != np.shape(events[config.get("weight_key", "weight")]):
        raise ValueError("event_id must contain one ID per prior event")
    variations = {}
    if not isinstance(table.get("variations", {}), dict):
        raise ValueError("variations must map each source to its list of members")
    for source, records in table.get("variations", {}).items():
        if not isinstance(records, list) or not all(isinstance(r, dict) for r in records):
            raise ValueError(f"{source}: variations must be a list of labeled members")
        labels = [record.get("label") for record in records]
        if not all(isinstance(label, str) and label.strip() for label in labels) or len(set(labels)) != len(labels):
            raise ValueError(f"{source}: each variation needs a distinct nonempty label")
        shifts = []
        for member in records:
            _fields(member, ("label", "moments", "rates", "cross_section_pb", "prior_weight_column"), "variation")
            shifted = None
            if "moments" in member:
                shifted, varied_ids = _targets(config, member, varied=True)
                if ids != varied_ids:
                    raise ValueError(f"{source}: varied observable IDs and degrees must match the central table")
            elif "rates" in member:
                raise ValueError(f"{source}: supply the shifted moments together with their window rates")
            if "cross_section_pb" in member and "cross_section_pb" not in table:
                raise ValueError(f"{source}: member rates require a central cross_section_pb")
            if not {"moments", "cross_section_pb", "prior_weight_column"}.intersection(member):
                raise ValueError(f"{source}: supply shifted moments, a rate or a prior weight column")
            column = member.get("prior_weight_column")
            shifts.append(Variation(moments=shifted, label=member["label"],
                                    cross_section=member.get("cross_section_pb"),
                                    prior_weight=None if column is None else events[column]))
        variations[source] = shifts
    methods = table.get("methods", {})
    if set(methods).difference(variations):
        raise ValueError("each uncertainty method must name a supplied variation source")
    if "cross_section_pb" in table:
        if _number(table["cross_section_pb"], "cross_section_pb") <= 0:
            raise ValueError("cross_section_pb must be positive")
    _attach_window_errors(central, variations)
    result = upgrade_ensemble(events, central, config, variations, methods=methods, check_support=True,
                              cross_section=table.get("cross_section_pb", 1.0))
    result.unit_area_only = "cross_section_pb" not in table
    if "selection" in table:
        result.provenance["fiducial_selection"] = table["selection"]
    if result.unit_area_only:
        result.provenance["target_cross_section_pb"] = None
        for members in result.provenance["variations"].values():
            for member in members:
                member["cross_section_pb"] = None
    return result
