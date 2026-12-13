"""Infographic perceptual palette, layout fingerprint, FTS5/MMR retrieval, and OCR claim parity."""
from __future__ import annotations

import math
import re
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter
from skimage.measure import label as sk_label, regionprops


def _lin(c: float) -> float:
    c /= 255.0
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _cbrt(x: float) -> float:
    return math.copysign(abs(x) ** (1.0 / 3.0), x)


def rgb_to_oklab(rgb: tuple[int, int, int] | list[int]) -> tuple[float, float, float]:
    """Convert 8-bit sRGB tuple to perceptual OKLab coordinates."""
    r, g, b = (_lin(float(x)) for x in rgb[:3])
    l = _cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b)
    m = _cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b)
    s = _cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b)
    return (
        0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
        1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
        0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s,
    )


def oklab_distance(rgb_a: tuple[int, int, int] | list[int], rgb_b: tuple[int, int, int] | list[int]) -> float:
    """Euclidean perceptual distance in OKLab color space."""
    return math.dist(rgb_to_oklab(rgb_a), rgb_to_oklab(rgb_b))


def wcag_contrast(fg: tuple[int, int, int] | list[int], bg: tuple[int, int, int] | list[int]) -> float:
    """Compute WCAG 2.1 contrast ratio between foreground and background RGB colors."""
    def rel_lum(c: tuple[int, int, int] | list[int]) -> float:
        return 0.2126 * _lin(float(c[0])) + 0.7152 * _lin(float(c[1])) + 0.0722 * _lin(float(c[2]))

    l1, l2 = rel_lum(fg), rel_lum(bg)
    hi, lo = max(l1, l2), min(l1, l2)
    return round((hi + 0.05) / (lo + 0.05), 2)


def analyze_palette(img_rgb: np.ndarray, *, max_colors: int = 6) -> dict[str, Any]:
    """Extract dominant quantized palette colors and background luminance metrics."""
    im = Image.fromarray(img_rgb).convert("RGB")
    small = im.resize((160, max(40, round(160 * im.height / max(1, im.width)))), Image.Resampling.BILINEAR)
    quant = small.quantize(colors=max_colors, method=Image.Quantize.MEDIANCUT)
    raw_palette = quant.getpalette() or []
    counts = quant.getcolors() or []
    total_px = sum(cnt for cnt, _ in counts) or 1

    swatches: list[dict[str, Any]] = []
    for cnt, idx in sorted(counts, reverse=True):
        base = idx * 3
        rgb = [raw_palette[base], raw_palette[base + 1], raw_palette[base + 2]]
        hex_code = "#{:02X}{:02X}{:02X}".format(*rgb)
        L, a, b = rgb_to_oklab(rgb)
        swatches.append(
            {
                "hex": hex_code,
                "rgb": rgb,
                "share": round(cnt / total_px, 4),
                "oklab_L": round(L, 3),
                "contrast_vs_black": wcag_contrast(rgb, [0, 0, 0]),
                "contrast_vs_white": wcag_contrast(rgb, [255, 255, 255]),
            }
        )

    bg_rgb = swatches[0]["rgb"] if swatches else [255, 255, 255]
    accent_share = sum(s["share"] for s in swatches[2:]) if len(swatches) > 2 else 0.0
    return {
        "dominant_bg": swatches[0]["hex"] if swatches else "#FFFFFF",
        "accent_share": round(accent_share, 4),
        "max_fg_contrast": max((wcag_contrast(s["rgb"], bg_rgb) for s in swatches[1:]), default=1.0),
        "swatches": swatches,
    }


def compute_layout_vector(img_rgb: np.ndarray, *, w: int = 32, h: int = 20) -> list[float]:
    """Compute resolution-invariant 32x20 z-score normalized edge-structure fingerprint."""
    norm_im = Image.fromarray(img_rgb).convert("L").resize((320, 400), Image.Resampling.LANCZOS)
    edges = norm_im.filter(ImageFilter.FIND_EDGES).resize((w, h), Image.Resampling.BILINEAR)
    arr = np.asarray(edges, dtype=np.float64).flatten()
    mu = float(np.mean(arr))
    sd = float(np.std(arr)) or 1.0
    return [round(float((x - mu) / sd), 3) for x in arr]


def layout_correlation(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute dot-product correlation between two z-score normalized layout vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    return round(sum(a * b for a, b in zip(vec_a, vec_b)) / len(vec_a), 4)


def detect_opaque_cards(img_rgb: np.ndarray, *, min_area_ratio: float = 0.018, max_area_ratio: float = 0.45) -> dict[str, Any]:
    """Detect uniform rectangular Bento-style card blocks that signal template rigidity."""
    h, w = img_rgb.shape[:2]
    gray = np.asarray(Image.fromarray(img_rgb).convert("L"), dtype=np.uint8)
    edges = np.asarray(Image.fromarray(gray).filter(ImageFilter.FIND_EDGES), dtype=np.uint8) > 28

    # Estimate flat rectangular interior regions away from edges
    flat_mask = ~edges
    labeled = sk_label(flat_mask, connectivity=1)
    total_area = float(max(1, h * w))
    cards: list[dict[str, Any]] = []

    for prop in regionprops(labeled):
        minr, minc, maxr, maxc = prop.bbox
        bh, bw = maxr - minr, maxc - minc
        box_area = float(bh * bw)
        area_ratio = box_area / total_area
        if area_ratio < min_area_ratio or area_ratio > max_area_ratio:
            continue
        if bw >= w * 0.96 and bh >= h * 0.90:
            continue
        rect_fill = float(prop.area) / max(1.0, box_area)
        if rect_fill < 0.85:
            continue
        patch = gray[minr:maxr, minc:maxc]
        if float(np.std(patch)) > 14.0:
            continue
        cards.append(
            {
                "bbox_norm": [round(minc / w, 3), round(minr / h, 3), round(maxc / w, 3), round(maxr / h, 3)],
                "area_ratio": round(area_ratio, 4),
                "rect_fill": round(rect_fill, 3),
            }
        )

    return {"opaque_card_count": len(cards), "bento_risk": len(cards) >= 3, "cards": cards}


def _cosine(vec_a: list[float], vec_b: list[float]) -> float:
    na = math.sqrt(sum(a * a for a in vec_a))
    nb = math.sqrt(sum(b * b for b in vec_b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return sum(a * b for a, b in zip(vec_a, vec_b)) / (na * nb)


def retrieve_mmr_references(
    candidates: list[dict[str, Any]],
    query: str,
    *,
    top_k: int = 5,
    lambda_div: float = 0.65,
) -> list[dict[str, Any]]:
    """Retrieve diverse visual references using SQLite FTS5 BM25 + Maximal Marginal Relevance."""
    if not candidates:
        return []

    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("CREATE VIRTUAL TABLE refs_fts USING fts5(ref_id UNINDEXED, title, tags, style_notes)")
        meta_map: dict[str, dict[str, Any]] = {}
        for item in candidates:
            rid = str(item["id"])
            meta_map[rid] = item
            conn.execute(
                "INSERT INTO refs_fts (ref_id, title, tags, style_notes) VALUES (?, ?, ?, ?)",
                (rid, str(item.get("title", "")), " ".join(item.get("tags", [])), str(item.get("style_notes", ""))),
            )

        tokens = [t for t in re.findall(r"[a-z0-9]+", query.lower()) if len(t) >= 2]
        if not tokens:
            return candidates[:top_k]
        rows = conn.execute(
            "SELECT ref_id, bm25(refs_fts) AS rank FROM refs_fts WHERE refs_fts MATCH ? ORDER BY rank ASC LIMIT ?",
            (" OR ".join(tokens), max(top_k * 4, 20)),
        ).fetchall()
    finally:
        conn.close()

    if not rows:
        return candidates[:top_k]

    max_abs = max(abs(float(r["rank"])) for r in rows) or 1.0
    scored = [(str(r["ref_id"]), abs(float(r["rank"])) / max_abs) for r in rows]

    selected: list[dict[str, Any]] = []
    selected_vecs: list[list[float]] = []
    remaining = list(scored)

    while remaining and len(selected) < top_k:
        best_idx = 0
        best_mmr = -1e9
        for i, (rid, rel) in enumerate(remaining):
            vec = meta_map[rid].get("layout_vector") or []
            if not selected_vecs or not vec:
                max_sim = 0.0
            else:
                sims = [_cosine(vec, sv) for sv in selected_vecs if len(sv) == len(vec)]
                max_sim = max(sims) if sims else 0.0
            mmr = lambda_div * rel - (1.0 - lambda_div) * max_sim
            if mmr > best_mmr:
                best_mmr = mmr
                best_idx = i
        pick_id, pick_rel = remaining.pop(best_idx)
        entry = dict(meta_map[pick_id])
        entry["relevance_score"] = round(pick_rel, 4)
        selected.append(entry)
        if entry.get("layout_vector"):
            selected_vecs.append(entry["layout_vector"])

    return selected


DEFAULT_OCR_IGNORE_TOKENS = {"1", "2", "3", "4", "5", "2025", "2026"}
_OCR_VALID_UNITS = {
    "s", "ms", "min", "h", "hr", "d", "b", "kb", "mb", "gb", "tb",
    "k", "m", "px", "pt", "dpi", "x", "st", "nd", "rd", "th",
}


def _extract_numeric_strings(text: str) -> set[str]:
    tokens: set[str] = set()
    for m in re.finditer(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?%?|\d+(?:[.,]\d+)?%?", text):
        raw = m.group(0)
        is_pct = raw.endswith("%")
        core = raw[:-1] if is_pct else raw
        if re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?", core):
            norm = core.replace(",", "").rstrip(".")
        else:
            norm = core.replace(",", ".").rstrip(".")
        if is_pct:
            tokens.add(norm + "%")
        tokens.add(norm)
    return tokens


def _detect_corrupted_ocr_tokens(text: str) -> list[str]:
    bad: list[str] = []
    for m in re.finditer(r"\b(\d+)([A-Za-z]+)\b", text):
        if m.group(2).lower() not in _OCR_VALID_UNITS:
            bad.append(m.group(0))
    for m in re.finditer(r"\b(?:[OoIl]\.\d+|\d+\.[A-Za-z]+)\b", text):
        bad.append(m.group(0))
    return sorted(set(bad))


def check_ocr_claim_parity(
    rendered_text: str,
    verified_claim_text: str,
    *,
    ignore_tokens: set[str] | None = None,
) -> dict[str, Any]:
    """Verify subset accuracy: every statistic rendered in a figure/poster must exist in the verified claim bank."""
    ignores = DEFAULT_OCR_IGNORE_TOKENS if ignore_tokens is None else {t.strip() for t in ignore_tokens}
    rendered_nums = {t for t in _extract_numeric_strings(rendered_text) if t not in ignores}
    verified_nums = _extract_numeric_strings(verified_claim_text)
    corrupted = _detect_corrupted_ocr_tokens(rendered_text)

    unverified = sorted(
        tok for tok in rendered_nums if tok not in verified_nums and tok.rstrip("%") not in verified_nums
    )
    return {
        "ok": len(unverified) == 0 and len(corrupted) == 0,
        "rendered_token_count": len(rendered_nums),
        "unverified_rendered_numbers": unverified,
        "corrupted_ocr_tokens": corrupted,
    }
