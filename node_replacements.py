from comfy_api.latest import io
from server import PromptServer


def to_option(old_node_id, new_node_id, selector, option, widgets=(), old_sigmas_input="sigmas", more_lists=(), renamed=None, constants=None, dropped=()):
    """An old sigmas node that became one dropdown option of a new node. Its widgets and further list inputs keep
    their names unless renamed gives a new one, constants sets option widgets the old node did not have, and
    dropped names old widgets the option does not have."""
    renamed = renamed or {}
    constants = constants or {}
    input_mapping = [
        {"new_id": "sigmas", "old_id": old_sigmas_input},
        {"new_id": selector, "set_value": option},
    ]
    for name in [*more_lists, *widgets]:
        if name not in dropped:
            input_mapping.append({"new_id": f"{selector}.{renamed.get(name, name)}", "old_id": name})
    for name, value in constants.items():
        input_mapping.append({"new_id": f"{selector}.{name}", "set_value": value})

    return io.NodeReplace(
        new_node_id=new_node_id,
        old_node_id=old_node_id,
        old_widget_ids=list(widgets),
        input_mapping=input_mapping,
        output_mapping=[{"new_idx": 0, "old_idx": 0}],
    )


def to_tan_curves(old_node_id, curves, widgets, dropped=()):
    """An old Tan Scheduler. Steps, start, end and pad keep their place, the other widgets move under the curves option, and
    dropped names old widgets the new node does not have."""
    input_mapping = [{"new_id": "curves", "set_value": curves}]
    for name in widgets:
        if name in dropped:
            continue
        if name in ("steps", "start", "end", "pad"):
            input_mapping.append({"new_id": name, "old_id": name})
        else:
            input_mapping.append({"new_id": f"curves.{name}", "old_id": name})

    return io.NodeReplace(
        new_node_id="TanSchedulerV2",
        old_node_id=old_node_id,
        old_widget_ids=list(widgets),
        input_mapping=input_mapping,
        output_mapping=[{"new_idx": 0, "old_idx": 0}],
    )


REPLACEMENTS = [
    io.NodeReplace(
        new_node_id="ManualSigmas",
        old_node_id="Sigmas From Text",
        old_widget_ids=["text"],
        input_mapping=[{"new_id": "sigmas", "old_id": "text"}],
        output_mapping=[{"new_idx": 0, "old_idx": 0}],
    ),
    to_option("Sigmas Abs",              "SigmasMath", "operation", "abs"),
    to_option("Sigmas Power",            "SigmasMath", "operation", "power", widgets=["power"]),
    to_option("Sigmas Unpad",            "SigmasEdit", "operation", "unpad"),
    to_option("Sigmas DeleteDuplicates", "SigmasEdit", "operation", "delete duplicates", old_sigmas_input="sigmas_1"),
    to_option("Sigmas Truncate",         "SigmasEdit", "operation", "truncate", widgets=["sigmas_until"]),
    to_option("Sigmas Start",            "SigmasEdit", "operation", "start", widgets=["sigmas_until"]),
    to_option("Sigmas Variance Floor",   "SigmasEdit", "operation", "variance floor"),
    to_option("Sigmas Split",            "SigmasEdit", "operation", "split", widgets=["sigmas_start", "sigmas_end"]),
    to_option("Sigmas SetFloor",         "SigmasEdit", "operation", "set floor", widgets=["floor", "new_floor"]),
    to_option("Sigmas DeleteBelowFloor", "SigmasEdit", "operation", "delete below floor", widgets=["floor"]),
    to_option("Sigmas Cleanup",          "SigmasEdit", "operation", "cleanup", widgets=["sigmin"]),
    to_option("Sigmas Modulus",          "SigmasMath", "operation", "modulus", widgets=["divisor"]),
    to_option("Sigmas Quotient",         "SigmasMath", "operation", "floor divide", widgets=["divisor"]),
    to_option("Sigmas Add",              "SigmasMath", "operation", "add", widgets=["addend"]),
    to_option("Sigmas Logarithm2",       "SigmasMath", "operation", "log2", widgets=["handle_negative", "epsilon"]),
    to_option("Sigmas Sigmoid",          "SigmasCurve", "curve", "sigmoid", widgets=["variant", "gain", "offset", "normalize_output"]),
    to_option("Sigmas Easing",           "SigmasCurve", "curve", "easing", widgets=["easing_type", "easing_mode", "normalize_input", "normalize_output", "strength"]),
    to_option("Sigmas ArcTangent",       "SigmasCurve", "curve", "arctangent", widgets=["scale_output", "out_min", "out_max"]),
    to_option("Sigmas SmoothStep",       "SigmasCurve", "curve", "smoothstep", widgets=["edge0", "edge1", "mode"]),
    to_option("Sigmas LinearSine",       "SigmasCurve", "curve", "add a wave", widgets=["amplitude", "frequency", "phase", "linear_weight"]),
    to_option("Sigmas KernelSmooth",     "SigmasCurve", "curve", "smooth", widgets=["kernel", "kernel_size", "sigma"]),
    to_option("Sigmas Mult",             "SigmasMath", "operation", "multiply", widgets=["multiplier"], more_lists=["sigmas2"]),
    to_option("Sigmas Concat",           "SigmasEdit", "operation", "concat", old_sigmas_input="sigmas_1", more_lists=["sigmas_2"]),
    to_option("Sigmas Append",           "SigmasEdit", "operation", "append", widgets=["value", "count"], more_lists=["additional_sigmas"]),
    to_option("Sigmas Lerp",             "SigmasMath", "operation", "lerp", widgets=["t", "ensure_length"], old_sigmas_input="sigmas_a", more_lists=["sigmas_b"]),
    to_option("Sigmas If",               "SigmasMath", "operation", "if", widgets=["threshold", "comp_type"], old_sigmas_input="condition_sigmas", more_lists=["true_sigmas", "false_sigmas"]),
    to_option("Sigmas2 Mult",            "SigmasMath", "operation", "multiply", old_sigmas_input="sigmas_1", more_lists=["sigmas_2"], renamed={"sigmas_2": "sigmas2"}, constants={"multiplier": 1.0}),
    to_option("Sigmas2 Add",             "SigmasMath", "operation", "add", old_sigmas_input="sigmas_1", more_lists=["sigmas_2"], renamed={"sigmas_2": "sigmas2"}, constants={"addend": 0.0}),
    to_option("Sigmas Fmod",             "SigmasMath", "operation", "modulus", widgets=["divisor"]),
    to_option("Sigmas ArcSine",          "SigmasCurve", "curve", "arcsine", widgets=["normalize_input", "scale_output", "out_min", "out_max"], dropped=["normalize_input"]),
    to_option("Sigmas Hyperbolic",       "SigmasCurve", "curve", "hyperbolic", widgets=["function", "scale", "normalize_output"]),
    to_option("Sigmas Gaussian",         "SigmasCurve", "curve", "gaussian", widgets=["mean", "std", "operation", "normalize_output"]),
    to_option("Sigmas SquareRoot",       "SigmasMath", "operation", "power", widgets=["handle_negative"], dropped=["handle_negative"], constants={"power": 0.5}),
    to_option("Sigmas Pad",              "SigmasEdit", "operation", "append", widgets=["value"], constants={"count": 1}),
    to_option("Sigmas GaussianCDF",      "SigmasCurve", "curve", "gaussian", widgets=["mu", "sigma", "normalize_output"], renamed={"mu": "mean", "sigma": "std"}, constants={"operation": "cdf"}),
    to_option("Sigmas InvLerp",          "SigmasCurve", "curve", "range", widgets=["min_value", "max_value"], renamed={"min_value": "in_min", "max_value": "in_max"},
              constants={"input_range": "values", "out_min": 0.0, "out_max": 1.0, "clip": True}),
    to_option("Sigmas Percentile",       "SigmasCurve", "curve", "range", widgets=["percentile_min", "percentile_max", "target_min", "target_max", "clip_outliers"],
              renamed={"percentile_min": "in_min", "percentile_max": "in_max", "target_min": "out_min", "target_max": "out_max", "clip_outliers": "clip"}, constants={"input_range": "percentiles"}),
    to_option("Sigmas QuantileNorm",     "SigmasMath", "operation", "match values", widgets=["target_distribution", "num_quantiles"], more_lists=["reference_sigmas"], dropped=["target_distribution"]),
    to_option("Sigmas ReactionDiffusion", "KormendiSigmas", "method", "reaction diffusion", widgets=["system", "iterations", "dt", "param_a", "param_b", "diffusion_a", "diffusion_b", "normalize_output"]),
    to_option("Sigmas Attractor",        "KormendiSigmas", "method", "attractor", widgets=["attractor", "iterations", "dt", "component", "normalize_output"]),
    to_option("Sigmas GammaBeta",        "KormendiSigmas", "method", "gamma beta", widgets=["function", "offset", "scale", "parameter_a", "parameter_b", "normalize_output"]),
    to_option("Sigmas GilbreathSequence", "KormendiSigmas", "method", "gilbreath sequence", widgets=["steps", "levels", "normalize_range", "min_value", "max_value"], renamed={"steps": "length"}),
    to_option("Sigmas ZetaEta",          "KormendiSigmas", "method", "zeta eta", widgets=["function", "offset", "scale", "normalize_output", "approx_terms"]),
    to_option("Sigmas LambertW",         "KormendiSigmas", "method", "lambert w", widgets=["branch", "scale", "normalize_output", "max_iterations"], dropped=["branch", "max_iterations"]),
    to_option("Sigmas AdaptiveStep",     "KormendiSigmas", "method", "adaptive step", widgets=["adaptation_type", "sensitivity", "min_step", "max_step", "target_steps"], renamed={"target_steps": "length"}),
    to_option("Sigmas RiemannianFlow",   "KormendiSigmas", "method", "riemannian flow", widgets=["steps", "metric_type", "curvature", "start_value", "end_value"], renamed={"steps": "length"}),
    to_tan_curves("Tan Scheduler",          "one",           ["steps", "offset", "slope", "start", "end", "sgm", "pad"], dropped=["sgm"]),
    to_tan_curves("Tan Scheduler 2",        "two, in steps", ["steps", "midpoint", "pivot_1", "pivot_2", "slope_1", "slope_2", "start", "middle", "end", "pad"]),
    to_tan_curves("Tan Scheduler 2 Simple", "two",           ["steps", "pivot_1", "pivot_2", "slope_1", "slope_2", "start", "middle", "end", "pad"]),
]

for replacement in REPLACEMENTS:
    PromptServer.instance.node_replace_manager.register(replacement)
