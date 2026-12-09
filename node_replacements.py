from comfy_api.latest import io
from server import PromptServer


REPLACEMENTS = [
    io.NodeReplace(
        new_node_id="ManualSigmas",
        old_node_id="Sigmas From Text",
        old_widget_ids=["text"],
        input_mapping=[{"new_id": "sigmas", "old_id": "text"}],
        output_mapping=[{"new_idx": 0, "old_idx": 0}],
    ),
]

for replacement in REPLACEMENTS:
    PromptServer.instance.node_replace_manager.register(replacement)
