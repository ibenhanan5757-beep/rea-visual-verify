"""Structured vector design-tree decomposition and anti-1:1 copy mutation gates."""
from __future__ import annotations

from typing import Any

import numpy as np
from skimage.color import deltaE_ciede2000, rgb2lab


def classify_depth(layer_name: str, rw: float, rh: float, ry: float, ltype: str) -> str:
    """Assign a design-tree node into a 5-layer stratigraphy (L0..L4)."""
    n = layer_name.lower()
    if n.startswith("bg") or "backdrop" in n or "wave" in n or (rw >= 0.85 and rh >= 0.85):
        return "L0_Backdrop"
    if n.startswith("hero") or "character" in n or "cutout" in n or "asset" in n:
        return "L1_HeroVisual"
    if any(k in n for k in ("panel", "card", "frame", "ribbon", "surface")) and not any(
        k in n for k in ("text", "title", "number", "label")
    ):
        return "L2_Surface"
    if any(k in n for k in ("pill", "badge", "sticker", "icon", "logo", "tag")):
        return "L3_Accent"
    if ltype.upper() == "TEXT" or any(k in n for k in ("title", "heading", "text", "label", "callout")):
        return "L4_Typography"
    return "L3_Accent" if ry < 0.23 else "L2_Surface"


def classify_zone(ry: float, rx: float, name: str) -> str:
    """Assign top-level node to standardized vertical layout zone Z1..Z4."""
    nl = name.lower()
    if nl.startswith("footer") or (ry >= 0.85 and rx <= 0.25):
        return "Z4_Footer"
    if ry < 0.23:
        return "Z1_Header"
    if ry >= 0.72:
        return "Z3_Bottom"
    return "Z2_Body"


def _norm_bbox(node: dict[str, Any], cw: float, ch: float) -> dict[str, float]:
    if all(k in node for k in ("rx", "ry", "rw", "rh")):
        rx, ry, rw, rh = float(node["rx"]), float(node["ry"]), float(node["rw"]), float(node["rh"])
    else:
        rx = float(node.get("x", 0.0)) / max(1.0, cw)
        ry = float(node.get("y", 0.0)) / max(1.0, ch)
        rw = float(node.get("w", node.get("width", 0.0))) / max(1.0, cw)
        rh = float(node.get("h", node.get("height", 0.0))) / max(1.0, ch)
    return {
        "rx": round(rx, 4),
        "ry": round(ry, 4),
        "rw": round(rw, 4),
        "rh": round(rh, 4),
        "area": max(0.0, rw * rh),
    }


def _box_iou(a: dict[str, float], b: dict[str, float]) -> float:
    ax1, ay1 = a["rx"] + a["rw"], a["ry"] + a["rh"]
    bx1, by1 = b["rx"] + b["rw"], b["ry"] + b["rh"]
    ix0, iy0 = max(a["rx"], b["rx"]), max(a["ry"], b["ry"])
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0.0:
        return 0.0
    union = a["area"] + b["area"] - inter
    return inter / union if union > 0.0 else 0.0


def decompose_design_tree(tree: dict[str, Any]) -> dict[str, Any]:
    """Normalize a vector/Figma scene-graph JSON into stratigraphy, zones, and color-role counts."""
    cw = float(tree.get("width", 1080.0))
    ch = float(tree.get("height", 1350.0))
    layers = tree.get("layers") or tree.get("children") or []

    nodes: list[dict[str, Any]] = []
    depth_counts: dict[str, int] = {}
    zone_counts: dict[str, int] = {}
    role_colors: dict[str, set[str]] = {"surface_fill": set(), "text_ink": set(), "stroke": set()}

    for idx, raw in enumerate(layers):
        name = str(raw.get("name") or f"layer_{idx}")
        ltype = str(raw.get("type") or "FRAME")
        bbox = _norm_bbox(raw, cw, ch)
        depth = classify_depth(name, bbox["rw"], bbox["rh"], bbox["ry"], ltype)
        zone = classify_zone(bbox["ry"], bbox["rx"], name)
        depth_counts[depth] = depth_counts.get(depth, 0) + 1
        zone_counts[zone] = zone_counts.get(zone, 0) + 1

        fill = raw.get("fill")
        if isinstance(fill, str) and fill.startswith("#"):
            role = "text_ink" if ltype.upper() == "TEXT" else "surface_fill"
            role_colors[role].add(fill.upper())
        stroke = raw.get("stroke")
        if isinstance(stroke, str) and stroke.startswith("#"):
            role_colors["stroke"].add(stroke.upper())

        nodes.append(
            {
                "id": str(raw.get("id") or idx),
                "name": name,
                "type": ltype,
                "depth": depth,
                "zone": zone,
                "bbox": bbox,
            }
        )

    return {
        "canvas": {"width": cw, "height": ch, "aspect_ratio": round(cw / max(1.0, ch), 4)},
        "node_count": len(nodes),
        "depth_distribution": depth_counts,
        "zone_distribution": zone_counts,
        "color_roles": {k: sorted(v) for k, v in role_colors.items()},
        "nodes": nodes,
    }


def _hex_to_rgb_unit(hex_color: str) -> tuple[float, float, float] | None:
    s = hex_color.strip().lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    if len(s) != 6:
        return None
    try:
        return (int(s[0:2], 16) / 255.0, int(s[2:4], 16) / 255.0, int(s[4:6], 16) / 255.0)
    except ValueError:
        return None


def _perceptual_palette_shift_count(cand_fills: set[str], ref_fills: set[str], min_delta_e: float) -> int:
    """Count surface fills differing by >= `min_delta_e` CIEDE2000, blocking 1-bit hex tweaks."""
    cand_rgb = [rgb for rgb in (_hex_to_rgb_unit(c) for c in sorted(cand_fills)) if rgb is not None]
    ref_rgb = [rgb for rgb in (_hex_to_rgb_unit(c) for c in sorted(ref_fills)) if rgb is not None]
    if not cand_rgb and not ref_rgb:
        return 0
    if not cand_rgb or not ref_rgb:
        return max(len(cand_rgb), len(ref_rgb))

    cand_lab = rgb2lab(np.array(cand_rgb, dtype=np.float64).reshape(-1, 1, 3)).reshape(-1, 3)
    ref_lab = rgb2lab(np.array(ref_rgb, dtype=np.float64).reshape(-1, 1, 3)).reshape(-1, 3)

    novel_cand = 0
    for cl in cand_lab:
        dists = [float(deltaE_ciede2000(cl.reshape(1, 1, 3), rl.reshape(1, 1, 3))[0, 0]) for rl in ref_lab]
        if min(dists) >= min_delta_e:
            novel_cand += 1

    retired_ref = 0
    for rl in ref_lab:
        dists = [float(deltaE_ciede2000(rl.reshape(1, 1, 3), cl.reshape(1, 1, 3))[0, 0]) for cl in cand_lab]
        if min(dists) >= min_delta_e:
            retired_ref += 1

    return novel_cand + retired_ref


def evaluate_mutation_gate(
    candidate_tree: dict[str, Any],
    reference_tree: dict[str, Any],
    *,
    max_mean_iou: float = 0.72,
    min_palette_shift: int = 1,
    min_palette_delta_e: float = 5.0,
) -> dict[str, Any]:
    """Ensure a mutated design does not remain an unacceptably close 1:1 copy of a reference skeleton."""
    cand = decompose_design_tree(candidate_tree)
    ref = decompose_design_tree(reference_tree)

    cand_fg = [n for n in cand["nodes"] if n["depth"] != "L0_Backdrop"]
    ref_fg = [n for n in ref["nodes"] if n["depth"] != "L0_Backdrop"]

    if not cand_fg or not ref_fg:
        mean_iou = 0.0
    else:
        best_ious = [max(_box_iou(cn["bbox"], rn["bbox"]) for rn in ref_fg) for cn in cand_fg]
        mean_iou = round(sum(best_ious) / len(best_ious), 4)

    cand_fills = set(cand["color_roles"]["surface_fill"])
    ref_fills = set(ref["color_roles"]["surface_fill"])
    palette_diff = len(cand_fills.symmetric_difference(ref_fills))
    perceptual_shift = _perceptual_palette_shift_count(cand_fills, ref_fills, min_palette_delta_e)

    passed = mean_iou <= max_mean_iou and perceptual_shift >= min_palette_shift
    return {
        "ok": passed,
        "mean_foreground_iou": mean_iou,
        "max_allowed_iou": max_mean_iou,
        "palette_symmetric_diff": palette_diff,
        "perceptual_palette_shift": perceptual_shift,
        "min_palette_delta_e": min_palette_delta_e,
        "min_required_palette_shift": min_palette_shift,
    }
