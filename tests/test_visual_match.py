"""Synthetic offline unit tests for rea_visual_verify.visual_match."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from rea_visual_verify.visual_match import (
    compare_visual_pair,
    compute_edge_iou,
    compute_worst_zones,
)


def _draw_scene(shifted: bool = False, recolor: bool = False) -> Image.Image:
    im = Image.new("RGB", (240, 180), (242, 238, 230))
    d = ImageDraw.Draw(im)
    d.rectangle([20, 20, 100, 90], fill=(35, 95, 165))
    box = [135, 70, 215, 150] if not shifted else [115, 45, 195, 125]
    color = (210, 90, 45) if not recolor else (40, 160, 110)
    d.ellipse(box, fill=color)
    return im


class TestVisualMatch(unittest.TestCase):
    def test_identical_images_score_high_fidelity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref = root / "ref.png"
            _draw_scene().save(ref)
            res = compare_visual_pair(ref, ref)
            self.assertAlmostEqual(res["ssim"], 1.0, places=3)
            self.assertAlmostEqual(res["edge_iou"], 1.0, places=3)
            self.assertEqual(res["mean_delta_e2000"], 0.0)
            self.assertGreaterEqual(res["composite_fidelity"], 99.0)

    def test_divergent_images_lower_fidelity_and_write_diagnostics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref = root / "ref.png"
            cand = root / "cand.png"
            _draw_scene(False, False).save(ref)
            _draw_scene(True, True).save(cand)
            out_dir = root / "diag"
            res = compare_visual_pair(cand, ref, out_dir=out_dir, shot_id="s01")
            self.assertLess(res["composite_fidelity"], 92.0)
            self.assertGreater(res["mean_delta_e2000"], 1.0)
            self.assertTrue(Path(res["strip_path"]).is_file())
            self.assertTrue(Path(res["crops_path"]).is_file())
            self.assertEqual(len(res["worst_zones"]), 3)

    def test_compute_edge_iou_identical_and_disjoint(self) -> None:
        a = np.asarray(_draw_scene(False), dtype=np.uint8)
        b = np.asarray(_draw_scene(True), dtype=np.uint8)
        self.assertEqual(compute_edge_iou(a, a), 1.0)
        self.assertLess(compute_edge_iou(a, b), 0.9)

    def test_compute_worst_zones_ranks_highest_error_first(self) -> None:
        err = np.zeros((100, 100), dtype=np.float64)
        err[75:100, 75:100] = 0.9
        err[0:25, 0:25] = 0.4
        zones = compute_worst_zones(err, 100, 100, grid=4, top_k=3)
        self.assertEqual((zones[0]["row"], zones[0]["col"]), (3, 3))
        self.assertEqual((zones[1]["row"], zones[1]["col"]), (0, 0))

    def test_missing_file_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref = root / "ref.png"
            _draw_scene().save(ref)
            with self.assertRaises(FileNotFoundError):
                compare_visual_pair(root / "missing.png", ref)
            with self.assertRaises(FileNotFoundError):
                compare_visual_pair(ref, root / "missing_ref.png")

    def test_missing_dinov2_weights_falls_back_gracefully(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref = root / "ref.png"
            _draw_scene().save(ref)
            res = compare_visual_pair(ref, ref, dinov2_model_path=root / "nonexistent.onnx")
            self.assertIsNone(res["dinov2_cosine"])
            self.assertGreaterEqual(res["composite_fidelity"], 99.0)

    def test_edge_iou_flat_images_returns_one(self) -> None:
        flat = np.full((64, 64, 3), 200, dtype=np.uint8)
        self.assertEqual(compute_edge_iou(flat, flat), 1.0)

    def test_compare_handles_different_aspect_resolutions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref = root / "ref.png"
            cand = root / "cand.png"
            _draw_scene().save(ref)
            _draw_scene().resize((480, 360), Image.Resampling.BICUBIC).save(cand)
            res = compare_visual_pair(cand, ref, work_width=256)
            self.assertGreater(res["composite_fidelity"], 92.0)

    def test_worst_zones_norm_boxes_stay_in_unit_bounds(self) -> None:
        err = np.random.default_rng(7).random((80, 120))
        zones = compute_worst_zones(err, 120, 80, grid=4, top_k=3)
        self.assertEqual(len(zones), 3)
        for z in zones:
            x0, y0, x1, y1 = z["norm_box"]
            self.assertTrue(0.0 <= x0 < x1 <= 1.0)
            self.assertTrue(0.0 <= y0 < y1 <= 1.0)

    def test_inverted_images_clamp_composite_non_negative(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref = root / "black.png"
            cand = root / "white.png"
            Image.new("RGB", (120, 90), (0, 0, 0)).save(ref)
            Image.new("RGB", (120, 90), (255, 255, 255)).save(cand)
            res = compare_visual_pair(cand, ref)
            self.assertGreaterEqual(res["composite_fidelity"], 0.0)
            self.assertLessEqual(res["composite_fidelity"], 100.0)


if __name__ == "__main__":
    unittest.main()
