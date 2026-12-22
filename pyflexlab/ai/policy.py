"""Pure validation in SI units. Nothing in this module performs I/O."""
from math import isfinite, ulp
from threading import Lock

OTHER = {"volt": "curr", "curr": "volt"}
UNIT = {"volt": "V", "curr": "A"}
PROCESS_KEYS = ("max_points", "max_rounds", "max_remeasures", "max_wait_s", "stall_s")
_process_limits = {}
_limits_lock = Lock()


class Rejected(ValueError):
    def __init__(self, code, **details):
        self.reply = dict(ok=False, error=code, **details)
        super().__init__(str(self.reply))


def require(condition, code="invalid_request", **details):
    if not condition:
        raise Rejected(code, **details)


def fields(obj, required=(), optional=()):
    require(isinstance(obj, dict) and set(required) <= obj.keys()
            and not obj.keys() - set(required) - set(optional), "invalid_fields")


def number(value, name, *, positive=False):
    require(type(value) in (float, int) and -1e308 <= value <= 1e308
            and (not positive or value > 0), "invalid_number", field=name)
    return float(value)


def label(value):
    require(isinstance(value, str) and value.strip(), "invalid_identifier")
    return value


def target(value, limits):
    value = number(value, "target")
    require(limits["lower"] <= value <= limits["upper"], "out_of_range",
            point=value, allowed=[limits["lower"], limits["upper"]])
    return value


def within_step(delta, step):
    return abs(delta) <= step + 2 * ulp(step)


def common_limits(limits):
    options = dict(max_points=5000, max_rounds=10, max_remeasures=1,
                   heartbeat_s=60, disconnect_s=180, stall_s=600,
                   min_interval_s=0.2, max_wait_s=0)
    fields(limits, ["modes"], options)
    with _limits_lock:
        options.update(_process_limits)
    options.update(limits)
    for key in ("max_points", "max_rounds", "max_remeasures"):
        require(type(options[key]) is int and options[key] >= (key != "max_remeasures"),
                "invalid_quota", field=key)
    for key in ("heartbeat_s", "disconnect_s", "stall_s", "min_interval_s", "max_wait_s"):
        value = number(options[key], key, positive=key != "max_wait_s")
        require(value >= 0, "invalid_duration", field=key)
    require(options["heartbeat_s"] < options["disconnect_s"], "heartbeat_too_slow")
    return options


def set_process_limits(changes):
    """Use overrides in this Host interpreter only, without mutating package defaults."""
    fields(changes, optional=PROCESS_KEYS)
    require(changes, "empty_changes")
    common_limits(dict(modes={}, **changes))
    with _limits_lock:
        _process_limits.update(changes)
        return _process_limits.copy()


def policy(limits, safe_step, model, acceptance, unsupported):
    options = common_limits(limits)
    modes = options.pop("modes")
    require(isinstance(modes, dict) and modes and modes.keys() <= OTHER.keys(), "invalid_modes")
    modes_out = {}
    for mode, spec in modes.items():
        fields(spec, ["lower", "upper", "compliance"],
               ["max_step", "transition", "call_hold_s", "hold_value", "hold_s",
                "allow_unknown_trip", "change_threshold", "allow_pulse"])
        low = number(spec["lower"], "lower")
        high = number(spec["upper"], "upper")
        require(low < high and isfinite(high - low), "invalid_bounds")
        number(spec["compliance"], "compliance", positive=True)
        default_step = min((high - low) / 100, number(safe_step[mode], "safe_step", positive=True))
        step = number(spec.get("max_step", default_step), "max_step", positive=True)
        require(isfinite(max(abs(low), abs(high)) / step) and
                step >= max(ulp(low), ulp(high)), "unrepresentable_step")
        for flag in ("transition", "allow_unknown_trip", "allow_pulse"):
            require(type(spec.get(flag, False)) is bool, "invalid_flag", field=flag)
        require(low <= 0 <= high or spec.get("transition"), "confirm_zero_transition",
                path=[0, low if low > 0 else high, 0])
        query = mode not in unsupported
        require(query or spec.get("allow_unknown_trip"), "unknown_protection", mode=mode)
        if "call_hold_s" in spec:
            number(spec["call_hold_s"], "call_hold_s", positive=True)
        require("hold_value" not in spec or "hold_s" in spec, "incomplete_hold")
        if "hold_s" in spec:
            number(spec["hold_s"], "hold_s", positive=True)
        if "hold_value" in spec:
            target(spec["hold_value"], spec)
        if "change_threshold" in spec:
            number(spec["change_threshold"], "change_threshold", positive=True)
        if model != "SimMeter":
            require("change_threshold" in spec, "confirm_threshold", mode=mode)
        modes_out[mode] = dict(spec, max_step=step, unit=UNIT[mode],
                               sense_unit=UNIT[OTHER[mode]], trip_query=query,
                               transition_bounds=[min(0, low), max(0, high)])
        if (model, mode) in acceptance:
            modes_out[mode]["acceptance"] = label(acceptance[model, mode])
    return dict(options, model=model, modes=modes_out)


def mode_limits(config, mode):
    require(isinstance(mode, str) and mode in config["modes"], "mode_not_allowed")
    return config["modes"][mode]


def check_hold(data, limits):
    if "hold_value" in data:
        require("hold_s" in limits, "hold_not_allowed")
        value = target(data["hold_value"], limits)
        # Older Python grants may still specify a fixed between-round value.
        require("hold_value" not in limits or value == limits["hold_value"], "fixed_hold_value")


def recipe(plan, config):
    fields(plan, ["mode", "points", "unit"],
           ["experiment", "wait_s", "retry_of", "missing_ids", "reason", "point_ids", "hold_value"])
    require(plan.get("experiment", "iv") == "iv", "unsupported_experiment")
    limits = mode_limits(config, plan["mode"])
    require(plan["unit"] == limits["unit"], "wrong_unit")
    check_hold(plan, limits)
    duration = number(plan.get("wait_s", 0), "wait_s")
    require(0 <= duration <= config["max_wait_s"], "wait_not_allowed")
    points = plan["points"]
    require(isinstance(points, list) and 0 < len(points) <= config["max_points"], "point_count")
    for value in points:
        target(value, limits)
    retry_fields = {"retry_of", "missing_ids", "reason", "point_ids"}
    if retry_fields.intersection(plan):
        require(retry_fields <= plan.keys(), "incomplete_retry")
        label(plan["retry_of"])
        label(plan["reason"])
        for key in ("point_ids", "missing_ids"):
            ids = plan[key]
            require(isinstance(ids, list) and ids and all(type(i) is int and i > 0 for i in ids)
                    and sorted(set(ids)) == ids, "invalid_point_ids")
        require(len(plan["point_ids"]) == len(points)
                and set(plan["missing_ids"]) <= set(plan["point_ids"]), "invalid_retry_scope")
    return limits
