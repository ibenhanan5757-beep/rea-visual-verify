"""Synthetic offline unit tests for rea_visual_verify.poster_decompose."""
from __future__ import annotations

import unittest

import numpy as np
from PIL import Image, ImageDraw

from rea_visual_verify.poster_decompose import (
    analyze_palette,
    check_ocr_claim_parity,
    compute_layout_vector,
    detect_opaque_cards,
    layout_correlation,
    oklab_distance,
    retrieve_mmr_references,
    wcag_contrast,
)


def _make_bento_poster() -> np.ndarray:
    im = Image.new("RGB", (300, 400), (240, 238, 232))
    d = ImageDraw.Draw(im)
    for y in (40, 140, 240):
        d.rectangle([20, y, 138, y + 78], fill=(255, 255, 255), outline=(40, 40, 40), width=2)
        d.rectangle([162, y, 280, y + 78], fill=(255, 255, 255), outline=(40, 40, 40), width=2)
    return np.asarray(im, dtype=np.uint8)


class TestPosterDecompose(unittest.TestCase):
    def test_oklab_distance_and_wcag_contrast(self) -> None:
        self.assertEqual(oklab_distance([0, 0, 0], [0, 0, 0]), 0.0)
        self.assertGreater(oklab_distance([0, 0, 0], [255, 255, 255]), 0.9)
        self.assertEqual(wcag_contrast([0, 0, 0], [255, 255, 255]), 21.0)
        self.assertEqual(wcag_contrast([120, 120, 120], [120, 120, 120]), 1.0)

    def test_analyze_palette_extracts_dominant_bg(self) -> None:
        arr = _make_bento_poster()
        pal = analyze_palette(arr, max_colors=4)
        self.assertGreaterEqual(len(pal["swatches"]), 2)
        self.assertGreater(pal["max_fg_contrast"], 1.5)

    def test_layout_vector_resolution_invariance(self) -> None:
        arr_small = _make_bento_poster()
        arr_big = np.asarray(Image.fromarray(arr_small).resize((600, 800), Image.Resampling.BICUBIC), dtype=np.uint8)
        v1 = compute_layout_vector(arr_small)
        v2 = compute_layout_vector(arr_big)
        self.assertEqual(len(v1), 640)
        self.assertGreater(layout_correlation(v1, v2), 0.75)
        self.assertEqual(layout_correlation([], v2), 0.0)

    def test_detect_opaque_cards_flags_bento_grid(self) -> None:
        res = detect_opaque_cards(_make_bento_poster())
        self.assertGreaterEqual(res["opaque_card_count"], 3)
        self.assertTrue(res["bento_risk"])

    def test_detect_opaque_cards_clean_gradient_has_no_bento_risk(self) -> None:
        grad = np.tile(np.linspace(20, 230, 300, dtype=np.uint8), (400, 1))
        rgb = np.stack([grad, grad, grad], axis=-1)
        res = detect_opaque_cards(rgb)
        self.assertFalse(res["bento_risk"])

    def test_retrieve_mmr_references_promotes_structural_diversity(self) -> None:
        vec_a = [1.0, 0.0, 1.0, 0.0]
        vec_b = [-1.0, 0.0, -1.0, 0.0]
        refs = [
            {"id": "A1", "title": "Editorial poster flow", "tags": ["editorial"], "layout_vector": vec_a},
            {"id": "A2", "title": "Editorial poster clone", "tags": ["editorial"], "layout_vector": vec_a},
            {"id": "B1", "title": "Editorial chart grid", "tags": ["editorial"], "layout_vector": vec_b},
        ]
        picked = retrieve_mmr_references(refs, "editorial", top_k=2, lambda_div=0.5)
        self.assertEqual(len(picked), 2)
        self.assertEqual({picked[0]["id"], picked[1]["id"]}, {"A1", "B1"})

    def test_check_ocr_claim_parity_passes_and_catches_drift(self) -> None:
        verified = "Survey (n=60) measured 74.2% literacy and 19.5% error reduction."
        ok_res = check_ocr_claim_parity("74.2% literacy across 60 students", verified)
        self.assertTrue(ok_res["ok"])

        bad_res = check_ocr_claim_parity("88.8% literacy across 60 students", verified)
        self.assertFalse(bad_res["ok"])
        self.assertIn("88.8%", bad_res["unverified_rendered_numbers"])

    def test_check_ocr_claim_parity_comma_decimal_and_ignores(self) -> None:
        verified = "Sample size 60 reached 74.2% literacy."
        ok_res = check_ocr_claim_parity("Figure 1: 74,2% across 60 cases (2026)", verified)
        self.assertTrue(ok_res["ok"])

    def test_check_ocr_claim_parity_thousands_empty_ignore_and_corruptions(self) -> None:
        self.assertTrue(check_ocr_claim_parity("Population 1,200 and 1,000,000 samples", "Tested 1200 to 1000000 items")["ok"])
        self.assertFalse(check_ocr_claim_parity("Population 1,200 samples", "Mean 1.2 samples")["ok"])
        strict_res = check_ocr_claim_parity("Figure 4 in 2026", "Figure 3 in 2025", ignore_tokens=set())
        self.assertFalse(strict_res["ok"])
        self.assertIn("2026", strict_res["unverified_rendered_numbers"])
        corrupt_res = check_ocr_claim_parity("Claims 4l over 12", "Claims 44 over 12")
        self.assertFalse(corrupt_res["ok"])
        self.assertIn("4l", corrupt_res["corrupted_ocr_tokens"])

    def test_retrieve_mmr_references_handles_empty_and_no_match(self) -> None:
        self.assertEqual(retrieve_mmr_references([], "editorial"), [])
        refs = [{"id": "X1", "title": "Chart", "tags": ["bar"]}]
        self.assertEqual(retrieve_mmr_references(refs, "", top_k=1)[0]["id"], "X1")
        self.assertEqual(retrieve_mmr_references(refs, "nonexistentterm", top_k=1)[0]["id"], "X1")

    def test_palette_accent_share_bounded(self) -> None:
        pal = analyze_palette(_make_bento_poster(), max_colors=5)
        self.assertGreaterEqual(pal["accent_share"], 0.0)
        self.assertLessEqual(pal["accent_share"], 1.0)

    def test_layout_correlation_mismatched_lengths_returns_zero(self) -> None:
        self.assertEqual(layout_correlation([1.0, 2.0], [1.0]), 0.0)

    def test_wcag_contrast_symmetric(self) -> None:
        self.assertEqual(wcag_contrast([30, 60, 90], [240, 240, 240]), wcag_contrast([240, 240, 240], [30, 60, 90]))


if __name__ == "__main__":
    unittest.main()
