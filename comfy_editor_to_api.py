
"""
ComfyUI Editor JSON -> Execution JSON converter

Usage:
    python comfy_editor_to_api.py input.json output.json

- Transforms the visual editor JSON (with nodes/links/groups/positions/etc.)
  into the minimal execution JSON where each node is keyed by its id string and
  contains {"class_type": ..., "inputs": {...}, "_meta": {...}}.

- Supports flattening simple subgraphs using the "<subgraphId>:<nodeId>" key style.

- Includes practical mappings for widget values -> named parameters for common nodes
  seen in the provided example. You can extend NODE_WIDGET_MAPPINGS if needed.

Author: ChatGPT
"""

import sys
import json
from datetime import datetime
from typing import Dict, Any, Tuple, List, Optional

# -----------------------------
# Helpers
# -----------------------------

def today_date_token(fmt: str = "%Y_%m_%d") -> str:
    return datetime.now().strftime(fmt)

def replace_date_tokens(s: str) -> str:
    """
    Replace %date:yyyy_MM_dd% style tokens with today's date.
    Supports patterns like %date:YYYY_MM_DD% (case-insensitive for letters YMD).
    """
    if not isinstance(s, str):
        return s
    def repl(m):
        fmt = m.group(1)
        # crude mapping for common tokens
        fmt_py = fmt
        fmt_py = fmt_py.replace("yyyy", "%Y").replace("YYYY", "%Y")
        fmt_py = fmt_py.replace("MM", "%m")
        fmt_py = fmt_py.replace("dd", "%d").replace("DD", "%d")
        try:
            return datetime.now().strftime(fmt_py)
        except Exception:
            return today_date_token()
    return __import__("re").sub(r"%date:([^%]+)%", repl, s)

def as_id_str(x: Any) -> str:
    return str(x)

# -----------------------------
# Link-index builders
# -----------------------------

def build_link_index(links: List[List[Any]]) -> Tuple[Dict[int, Tuple[str,int]], Dict[Tuple[str,int], Tuple[str,int]]]:
    """
    Build two indices:
      - link_id_to_edge[link_id] = (origin_node_id_str, origin_slot)
      - target_pin_to_origin[(target_node_id_str, target_slot)] = (origin_node_id_str, origin_slot)
    Links row format in editor JSON is typically: [link_id, origin_id, origin_slot, target_id, target_slot, type]
    """
    link_id_to_edge = {}
    target_pin_to_origin = {}
    for row in links or []:
        if not isinstance(row, list) or len(row) < 6:
            continue
        link_id, origin_id, origin_slot, target_id, target_slot, _typ = row[:6]
        o_id = as_id_str(origin_id)
        t_id = as_id_str(target_id)
        link_id_to_edge[int(link_id)] = (o_id, int(origin_slot))
        target_pin_to_origin[(t_id, int(target_slot))] = (o_id, int(origin_slot))
    return link_id_to_edge, target_pin_to_origin

# -----------------------------
# Subgraph flattening helpers
# -----------------------------

def analyze_subgraph(sg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Build structures describing a subgraph.
    Returns dict with:
      - 'id': subgraph id (string)
      - 'nodes': list of inner nodes
      - 'links': list of inner links
      - 'in_map': maps (inner_target_node_id, inner_target_slot) <- sub_input_slot
      - 'out_map': maps sub_output_slot -> (inner_origin_node_id, inner_origin_slot)
    """
    sg_id = as_id_str(sg.get("id"))
    nodes = sg.get("nodes", [])
    links = sg.get("links", [])
    in_map = []   # list of tuples: (inner_target_node_id_str, inner_target_slot, sub_input_slot)
    out_map = {}  # dict: sub_output_slot -> (inner_origin_node_id_str, inner_origin_slot)

    for l in links:
        # same format as main links
        if not isinstance(l, dict) and not isinstance(l, list):
            continue
        # Some exports use dicts, but in the provided JSON subgraph links look like dicts with keys id,type,origin_id,target_id,...
        if isinstance(l, dict):
            origin_id = l.get("origin_id")
            target_id = l.get("target_id")
            origin_slot = l.get("origin_slot", 0)
            target_slot = l.get("target_slot", 0)
        else:
            # fallback if it were list-like: [id, origin_id, origin_slot, target_id, target_slot, type]
            _, origin_id, origin_slot, target_id, target_slot, _ = l[:6]

        o_id = as_id_str(origin_id)
        t_id = as_id_str(target_id)

        if o_id == "-10":  # subgraph input node
            # map (inner target) to sub input slot index
            in_map.append( (as_id_str(target_id), int(target_slot), int(origin_slot)) )
        elif t_id == "-20":  # to subgraph output node
            out_map[int(target_slot)] = (as_id_str(origin_id), int(origin_slot))

    return {"id": sg_id, "nodes": nodes, "links": links, "in_map": in_map, "out_map": out_map}

# -----------------------------
# Widgets mapping for common nodes (extend as needed)
# -----------------------------

NODE_WIDGET_MAPPINGS = {
    "VAELoader": ["vae_name"],
    "UNETLoader": ["unet_name", "weight_dtype"],
    "DualCLIPLoader": ["clip_name1", "clip_name2", "type", "device"],
    "LoraLoader": ["lora_name", "strength_model", "strength_clip"],
    "CLIPTextEncode": ["text"],
    "FluxGuidance": ["guidance"],
    "KSampler": ["seed", None, "steps", "denoise", "sampler_name", "scheduler", "cfg"],  # None = ignored ("randomize")
    "Image Levels Adjustment": ["black_level", "mid_level", "white_level"],
    "ImageResize+": ["width", "height", "interpolation", "method", "condition", "multiple_of"],
    "RMBG": ["model", "sensitivity", "process_res", "mask_blur", "mask_offset", "invert_output", "refine_foreground", "background", "background_color"],
    "Image Rembg (Remove Background)": ["transparency", "model", "alpha_matting", "post_processing", "only_mask", "alpha_matting_foreground_threshold", "alpha_matting_background_threshold", "alpha_matting_erode_size", "background_color"],
    "LoadImage": ["image", "mode"],
    "SaveImage": ["filename_prefix"],
    "ComfyUIDeployExternalImage": ["input_id", "description", "display_name", "default_value_url_dummy", "default_value_url"],
    "GetImageSize": [],
    "VAEEncode": [],
    "VAEDecode": [],
    "ConditioningZeroOut": [],
    "ReferenceLatent": [],
    "KSamplerAdvanced": [],  # placeholder
    "Image Blending Mode": ["mode", "blend_percentage"],
    "FluxKontextImageScale": [],
}

def map_widgets_to_named_inputs(node_type: str, widgets_values: List[Any]) -> Dict[str, Any]:
    names = NODE_WIDGET_MAPPINGS.get(node_type, [])
    out = {}
    for i, val in enumerate(widgets_values or []):
        if i < len(names) and names[i]:
            out[names[i]] = val
    # special post-processing
    if node_type == "SaveImage" and "filename_prefix" in out:
        out["filename_prefix"] = replace_date_tokens(out["filename_prefix"])
    if node_type == "Image Rembg (Remove Background)":
        # reorder booleans/thresholds to match expected param names in example
        # (we already named them per mapping above)
        pass
    return out

# -----------------------------
# Core transformation
# -----------------------------

def transform(editor: Dict[str, Any]) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    links = editor.get("links", [])
    nodes = editor.get("nodes", [])
    definitions = editor.get("definitions", {}) or {}
    subgraphs = definitions.get("subgraphs", []) or []

    link_id_to_edge, target_pin_to_origin = build_link_index(links)

    # Build quick lookup for nodes by id
    nodes_by_id = {as_id_str(n["id"]): n for n in nodes}

    # Analyze subgraphs
    analyzed_subgraphs = [analyze_subgraph(sg) for sg in subgraphs]
    subgraph_by_id = { sg["id"]: sg for sg in analyzed_subgraphs }

    # Map from a subgraph output pin to the inside origin node/slot: (sg_id, sg_out_slot) -> ("sg_id:inner_node_id", inner_slot)
    sub_out_resolve: Dict[Tuple[str,int], Tuple[str,int]] = {}
    for sg in analyzed_subgraphs:
        for out_slot, (inner_id, inner_slot) in sg["out_map"].items():
            sub_out_resolve[(sg["id"], out_slot)] = (f"{sg['id']}:{inner_id}", inner_slot)

    # For each subgraph, we will also flatten its inner nodes into result with key "sg_id:node_id"
    def add_flat_node(key: str, node: Dict[str, Any]):
        node_type = node.get("type") or node.get("class_type") or node.get("name")
        out = {"class_type": node_type, "inputs": {}, "_meta": {}}
        # Meta title if present
        if "title" in node:
            out["_meta"]["title"] = node["title"]
        # Inputs by resolving inner links
        for idx, ip in enumerate(node.get("inputs", [])):
            # If link from -10 (subgraph input), we must map to main graph links that feed the parent subgraph's same slot.
            link_id = ip.get("link")
            ip_name = ip.get("name") or f"input_{idx}"
            if link_id is None:
                continue
            # subgraph stores links differently; find by matching target pin in sg.links dicts
            # We'll reconstruct a mapping for the subgraph's target pins
            inner_target = None
            for l in subgraph_by_id[key.split(":")[0]]["links"]:
                if isinstance(l, dict) and l.get("id") == link_id:
                    inner_target = l
                    break
            if not inner_target:
                continue
            origin_id = inner_target.get("origin_id")
            origin_slot = int(inner_target.get("origin_slot", 0))
            if str(origin_id) == "-10":
                # Find which sub-input slot this was
                sub_input_slot = int(inner_target.get("origin_slot", 0))
                # Now, in the main graph, find a link that targets the subgraph at this slot
                sg_id = key.split(":")[0]
                # search main links: (target == sg_id and target_slot == sub_input_slot)
                origin = None
                for (t_id, t_slot), (o_id, o_slot) in target_pin_to_origin.items():
                    if t_id == sg_id and t_slot == sub_input_slot:
                        origin = (o_id, o_slot)
                        break
                if origin:
                    out["inputs"][ip_name] = [origin[0], origin[1]]
            else:
                # origin is another inner node
                out["inputs"][ip_name] = [f"{key.split(':')[0]}:{as_id_str(origin_id)}", origin_slot]

        # Map widgets to named inputs if any
        wv = node.get("widgets_values", [])
        widgets_map = map_widgets_to_named_inputs(node_type, wv)
        out["inputs"].update({k: v for k, v in widgets_map.items() if k not in out["inputs"]})

        result[key] = out

    # First, flatten subgraphs
    for sg in analyzed_subgraphs:
        sg_id = sg["id"]
        # Build a lookup for inner nodes by id for convenience
        inner_nodes_by_id = { as_id_str(n["id"]): n for n in sg["nodes"] }
        for inner_id, inner_node in inner_nodes_by_id.items():
            key = f"{sg_id}:{inner_id}"
            add_flat_node(key, inner_node)

    # Now, handle main graph nodes
    for node in nodes:
        node_id = as_id_str(node["id"])
        node_type = node.get("type") or node.get("class_type") or node.get("name")
        class_type = node_type

        # Skip pure UI nodes
        if node_type in {"PreviewImage", "Fast Groups Bypasser (rgthree)"}:
            continue

        # Skip group definitions; they aren't nodes
        # Build base
        out = {"class_type": class_type, "inputs": {}, "_meta": {}}

        # Title -> _meta
        if "title" in node:
            out["_meta"]["title"] = node["title"]

        # Resolve inputs from links
        for idx, ip in enumerate(node.get("inputs", [])):
            ip_name = ip.get("name") or f"input_{idx}"
            # Connected?
            link_id = ip.get("link")
            if link_id is None:
                # Some inputs use embedded "widget": {"name": "..."} to indicate a named input that might be filled by link or constant.
                # We leave constants to widget mapping below.
                continue
            # Where does this link come from?
            origin = link_id_to_edge.get(int(link_id))
            if not origin:
                # Could be a link from a subgraph output. The main link table always points to the subgraph node id as origin.
                # We'll remap: (sg_id, origin_slot) -> ("sg_id:inner_id", inner_slot)
                # To detect we need the "links" array row, which we still have.
                pass
            o_id, o_slot = origin if origin else (None, None)

            # If origin is a subgraph, remap to inner
            if o_id in subgraph_by_id:
                mapped = sub_out_resolve.get((o_id, o_slot))
                if mapped:
                    out["inputs"][ip_name] = [mapped[0], mapped[1]]
                else:
                    # fallback: keep as reference to subgraph (rare)
                    out["inputs"][ip_name] = [o_id, o_slot]
            else:
                out["inputs"][ip_name] = [o_id, o_slot]

        # Map widget values to named constants for known nodes
        widgets_map = map_widgets_to_named_inputs(node_type, node.get("widgets_values", []))
        # Special cases: some nodes have input pins that are *also* controllable by widgets (e.g., ImageResize+ width/height).
        # If we already have a link for that input, do not overwrite.
        for k, v in widgets_map.items():
            if k not in out["inputs"]:
                out["inputs"][k] = v

        # ComfyUIDeployExternalImage: carry link of default_value if present
        if node_type == "ComfyUIDeployExternalImage":
            # Find input pin with name 'default_value' if linked
            for idx, ip in enumerate(node.get("inputs", [])):
                if (ip.get("name") == "default_value") and (ip.get("link") is not None):
                    origin = link_id_to_edge.get(int(ip["link"]))
                    if origin:
                        o_id, o_slot = origin
                        out["inputs"]["default_value"] = [o_id, o_slot]

        # Clean empty _meta
        if not out["_meta"]:
            out.pop("_meta", None)

        result[node_id] = out

    # Remove any subgraph *container* nodes themselves (we already flattened inner nodes with "sg:node" keys)
    for sg in analyzed_subgraphs:
        result.pop(sg["id"], None)

    # Tidy: if any inputs still have date tokens, replace them
    for _, node in result.items():
        for k, v in list(node.get("inputs", {}).items()):
            if isinstance(v, str):
                node["inputs"][k] = replace_date_tokens(v)

    return result


def main():
    if len(sys.argv) < 3:
        print("Usage: python comfy_editor_to_api.py <editor.json> <output.json>")
        sys.exit(1)
    inp = sys.argv[1]
    outp = sys.argv[2]
    with open(inp, "r", encoding="utf-8") as f:
        editor = json.load(f)
    converted = transform(editor)
    with open(outp, "w", encoding="utf-8") as f:
        json.dump(converted, f, ensure_ascii=False, indent=2)
    print(f"Saved: {outp}")

if __name__ == "__main__":
    main()
