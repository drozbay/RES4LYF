from comfy_api.latest import io
from server import PromptServer


def to_option(old_node_id, new_node_id, selector, option, widgets=(), old_sigmas_input="sigmas"):
    """An old sigmas node that became one dropdown option of a new node, its widgets keeping their names."""
    input_mapping = [
        {"new_id": "sigmas", "old_id": old_sigmas_input},
        {"new_id": selector, "set_value": option},
    ]
    for widget in widgets:
        input_mapping.append({"new_id": f"{selector}.{widget}", "old_id": widget})

    return io.NodeReplace(
        new_node_id=new_node_id,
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
]

for replacement in REPLACEMENTS:
    PromptServer.instance.node_replace_manager.register(replacement)
