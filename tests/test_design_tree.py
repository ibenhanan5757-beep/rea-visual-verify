"""Synthetic offline unit tests for rea_visual_verify.design_tree."""
from __future__ import annotations

import unittest

from rea_visual_verify.design_tree import (
    classify_depth,
    classify_zone,
    decompose_design_tree,
    evaluate_mutation_gate,
)


def _sample_tree(offset_x: int = 0, offset_y: int = 0, fill_surface: str = "#FFFFFF") -> dict:
    return {
        "width": 1080,
        "height": 1350,
        "layers": [
            {"id": "1", "name": "bg_backdrop", "type": "RECTANGLE", "x": 0, "y": 0, "w": 1080, "h": 1350, "fill": "#F4EFE6"},
            {"id": "2", "name": "title_hero", "type": "TEXT", "x": 80 + offset_x, "y": 70 + offset_y, "w": 840, "h": 140, "fill": "#111827"},
            {"id": "3", "name": "panel_stats", "type": "FRAME", "x": 80 + offset_x, "y": 360 + offset_y, "w": 420, "h": 420, "fill": fill_surface, "stroke": "#1F2937"},
            {"id": "4", "name": "badge_source", "type": "FRAME", "x": 80 + offset_x, "y": 1190, "w": 180, "h": 50, "fill": "#D97706"},
            {"id": "5", "name": "hero_cutout", "type": "IMAGE", "x": 540, "y": 420, "w": 400, "h": 500},
        ],
    }


class TestDesignTree(unittest.TestCase):
    def test_classify_depth_and_zone(self) -> None:
        self.assertEqual(classify_depth("bg_paper", 1.0, 1.0, 0.0, "RECTANGLE"), "L0_Backdrop")
        self.assertEqual(classify_depth("hero_character", 0.3, 0.4, 0.3, "IMAGE"), "L1_HeroVisual")
        self.assertEqual(classify_depth("panel_left", 0.4, 0.3, 0.35, "FRAME"), "L2_Surface")
        self.assertEqual(classify_depth("pill_tag", 0.2, 0.05, 0.1, "FRAME"), "L3_Accent")
        self.assertEqual(classify_depth("heading_main", 0.8, 0.1, 0.08, "TEXT"), "L4_Typography")

        self.assertEqual(classify_zone(0.08, 0.1, "title"), "Z1_Header")
        self.assertEqual(classify_zone(0.45, 0.2, "body_card"), "Z2_Body")
        self.assertEqual(classify_zone(0.80, 0.5, "bottom_note"), "Z3_Bottom")
        self.assertEqual(classify_zone(0.92, 0.1, "footer_credit"), "Z4_Footer")

    def test_decompose_design_tree_extracts_stratigraphy_and_roles(self) -> None:
        dec = decompose_design_tree(_sample_tree())
        self.assertEqual(dec["node_count"], 5)
        self.assertEqual(dec["canvas"]["aspect_ratio"], 0.8)
        self.assertIn("L0_Backdrop", dec["depth_distribution"])
        self.assertIn("L4_Typography", dec["depth_distribution"])
        self.assertIn("#111827", dec["color_roles"]["text_ink"])
        self.assertIn("#FFFFFF", dec["color_roles"]["surface_fill"])
        self.assertIn("#1F2937", dec["color_roles"]["stroke"])

    def test_evaluate_mutation_gate_blocks_identical_clone_and_allows_mutated(self) -> None:
        ref = _sample_tree()
        clone_res = evaluate_mutation_gate(_sample_tree(), ref)
        self.assertFalse(clone_res["ok"])
        self.assertGreater(clone_res["mean_foreground_iou"], 0.95)
        self.assertEqual(clone_res["palette_symmetric_diff"], 0)

        mutated = {
            "width": 1080,
            "height": 1350,
            "layers": [
                {"id": "1", "name": "bg_dark", "type": "RECTANGLE", "rx": 0.0, "ry": 0.0, "rw": 1.0, "rh": 1.0, "fill": "#0F172A"},
                {"id": "2", "name": "title_main", "type": "TEXT", "rx": 0.1, "ry": 0.74, "rw": 0.8, "rh": 0.1, "fill": "#F8FAFC"},
                {"id": "3", "name": "panel_new", "type": "FRAME", "rx": 0.52, "ry": 0.12, "rw": 0.38, "rh": 0.45, "fill": "#1E293B"},
            ],
        }
        mut_res = evaluate_mutation_gate(mutated, ref)
        self.assertTrue(mut_res["ok"])
        self.assertLess(mut_res["mean_foreground_iou"], 0.3)
        self.assertGreaterEqual(mut_res["palette_symmetric_diff"], 2)

    def test_classify_depth_heuristics_edge_cases(self) -> None:
        self.assertEqual(classify_depth("wave_bottom", 0.5, 0.2, 0.8, "VECTOR"), "L0_Backdrop")
        self.assertEqual(classify_depth("asset_microscope", 0.2, 0.2, 0.4, "IMAGE"), "L1_HeroVisual")
        self.assertEqual(classify_depth("header_decor", 0.1, 0.1, 0.1, "FRAME"), "L3_Accent")
        self.assertEqual(classify_depth("body_block", 0.4, 0.2, 0.5, "FRAME"), "L2_Surface")

    def test_decompose_empty_and_relative_coordinates(self) -> None:
        empty = decompose_design_tree({"width": 800, "height": 1000, "layers": []})
        self.assertEqual(empty["node_count"], 0)
        rel_tree = {
            "width": 1000,
            "height": 1000,
            "children": [{"name": "text_cap", "type": "TEXT", "rx": 0.1, "ry": 0.9, "rw": 0.5, "rh": 0.05}],
        }
        dec = decompose_design_tree(rel_tree)
        self.assertEqual(dec["nodes"][0]["zone"], "Z4_Footer")
        self.assertEqual(dec["nodes"][0]["depth"], "L4_Typography")

    def test_mutation_gate_rejects_palette_clone_even_if_shifted(self) -> None:
        ref = _sample_tree(offset_x=0, offset_y=0, fill_surface="#FFFFFF")
        shifted_same_palette = {
            "width": 1080,
            "height": 1350,
            "layers": [
                {"id": "1", "name": "bg_backdrop", "type": "RECTANGLE", "x": 0, "y": 0, "w": 1080, "h": 1350, "fill": "#F4EFE6"},
                {"id": "3", "name": "panel_stats", "type": "FRAME", "x": 550, "y": 700, "w": 300, "h": 300, "fill": "#FFFFFF"},
                {"id": "4", "name": "badge_source", "type": "FRAME", "x": 600, "y": 1100, "w": 180, "h": 50, "fill": "#D97706"},
            ],
        }
        res = evaluate_mutation_gate(shifted_same_palette, ref, min_palette_shift=1)
        self.assertFalse(res["ok"])
        self.assertEqual(res["palette_symmetric_diff"], 0)

    def test_mutation_gate_empty_foreground_handles_gracefully(self) -> None:
        bg_only = {"width": 100, "height": 100, "layers": [{"name": "bg", "x": 0, "y": 0, "w": 100, "h": 100, "fill": "#FFFFFF"}]}
        res = evaluate_mutation_gate(bg_only, bg_only, min_palette_shift=0)
        self.assertTrue(res["ok"])
        self.assertEqual(res["mean_foreground_iou"], 0.0)

    def test_mutation_gate_blocks_one_bit_hex_tweak(self) -> None:
        ref = _sample_tree(offset_x=0, offset_y=0, fill_surface="#FFFFFF")
        one_bit_tweak = {
            "width": 1080,
            "height": 1350,
            "layers": [
                {"id": "1", "name": "bg_backdrop", "type": "RECTANGLE", "x": 0, "y": 0, "w": 1080, "h": 1350, "fill": "#F4EFE7"},
                {"id": "3", "name": "panel_stats", "type": "FRAME", "x": 550, "y": 700, "w": 300, "h": 300, "fill": "#FFFFFE"},
                {"id": "4", "name": "badge_source", "type": "FRAME", "x": 600, "y": 1100, "w": 180, "h": 50, "fill": "#D87706"},
            ],
        }
        res = evaluate_mutation_gate(one_bit_tweak, ref, min_palette_shift=1)
        self.assertFalse(res["ok"])
        self.assertGreaterEqual(res["palette_symmetric_diff"], 2)
        self.assertEqual(res["perceptual_palette_shift"], 0)


if __name__ == "__main__":
    unittest.main()
