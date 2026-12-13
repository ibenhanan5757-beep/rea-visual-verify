"""Synthetic offline demo: infographic palette analysis, MMR retrieval, and OCR claim parity."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from rea_visual_verify.poster_decompose import (
    analyze_palette,
    check_ocr_claim_parity,
    compute_layout_vector,
    retrieve_mmr_references,
)


def main() -> None:
    im = Image.new("RGB", (360, 450), (248, 246, 240))
    draw = ImageDraw.Draw(im)
    draw.rectangle([24, 24, 336, 92], fill=(20, 52, 96))
    draw.rectangle([24, 120, 170, 260], fill=(255, 255, 255), outline=(40, 40, 40), width=2)
    draw.rectangle([190, 120, 336, 260], fill=(255, 255, 255), outline=(40, 40, 40), width=2)

    arr = np.asarray(im, dtype=np.uint8)
    pal = analyze_palette(arr)
    vec = compute_layout_vector(arr)
    print("Dominant background:", pal["dominant_bg"], "| Max contrast:", pal["max_fg_contrast"], "| Layout dim:", len(vec))

    refs = [
        {"id": "R1", "title": "Clean Editorial Grid", "tags": ["editorial", "grid"], "layout_vector": vec},
        {"id": "R2", "title": "Split Chart Editorial", "tags": ["editorial", "chart"], "layout_vector": [-v for v in vec]},
    ]
    picked = retrieve_mmr_references(refs, "editorial grid", top_k=2)
    print("MMR picked order:", [r["id"] for r in picked])

    parity_ok = check_ocr_claim_parity("Coverage reached 74.2% across 60 samples.", "Survey (n=60) measured 74.2% coverage.")
    parity_bad = check_ocr_claim_parity("Coverage reached 99.9% across 60 samples.", "Survey (n=60) measured 74.2% coverage.")
    print("Parity OK:", parity_ok["ok"], "| Unverified detected:", parity_bad["unverified_rendered_numbers"])


if __name__ == "__main__":
    main()
