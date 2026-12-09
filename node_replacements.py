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
]

for replacement in REPLACEMENTS:
    PromptServer.instance.node_replace_manager.register(replacement)
