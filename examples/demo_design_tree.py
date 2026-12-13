"""Synthetic offline demo: design-tree stratigraphy decomposition and anti-1:1 mutation gate."""
from __future__ import annotations

from rea_visual_verify.design_tree import decompose_design_tree, evaluate_mutation_gate


def main() -> None:
    ref_tree = {
        "width": 1080,
        "height": 1350,
        "layers": [
            {"id": "1", "name": "bg_cream", "type": "RECTANGLE", "x": 0, "y": 0, "w": 1080, "h": 1350, "fill": "#F5F0E8"},
            {"id": "2", "name": "title_main", "type": "TEXT", "x": 80, "y": 70, "w": 920, "h": 140, "fill": "#111827"},
            {"id": "3", "name": "panel_data", "type": "FRAME", "x": 80, "y": 320, "w": 920, "h": 540, "fill": "#FFFFFF"},
        ],
    }
    mutated_tree = {
        "width": 1080,
        "height": 1350,
        "layers": [
            {"id": "1", "name": "bg_slate", "type": "RECTANGLE", "x": 0, "y": 0, "w": 1080, "h": 1350, "fill": "#0F172A"},
            {"id": "2", "name": "title_main", "type": "TEXT", "x": 120, "y": 110, "w": 700, "h": 110, "fill": "#F8FAFC"},
            {"id": "3", "name": "hero_chart", "type": "FRAME", "x": 80, "y": 640, "w": 460, "h": 420, "fill": "#1E293B"},
        ],
    }

    dec = decompose_design_tree(mutated_tree)
    gate = evaluate_mutation_gate(mutated_tree, ref_tree)
    print("Depth counts:", dec["depth_distribution"])
    print("Mutation gate ok:", gate["ok"], "| mean_iou:", gate["mean_foreground_iou"])


if __name__ == "__main__":
    main()
