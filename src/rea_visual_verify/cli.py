"""Command-line interface for rea-visual-verify."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from .design_tree import decompose_design_tree, evaluate_mutation_gate
from .poster_decompose import (
    analyze_palette,
    check_ocr_claim_parity,
    compute_layout_vector,
    detect_opaque_cards,
)
from .visual_match import compare_visual_pair


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rea-verify",
        description="CPU-only visual fidelity comparison, infographic claim parity, and design-tree verification.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_cmp = sub.add_parser("compare", help="Compare candidate image 1:1 against reference image")
    p_cmp.add_argument("candidate", type=Path)
    p_cmp.add_argument("reference", type=Path)
    p_cmp.add_argument("--out-dir", type=Path)
    p_cmp.add_argument("--dinov2", type=Path, help="Optional path to dinov2_small_int8.onnx")

    p_dec = sub.add_parser("decompose", help="Extract palette, layout fingerprint, and Bento risk from an image")
    p_dec.add_argument("image", type=Path)

    p_par = sub.add_parser("claim-parity", help="Verify OCR numeric tokens against a verified claim file")
    p_par.add_argument("ocr_text_file", type=Path)
    p_par.add_argument("--claims", required=True, type=Path)

    p_dt = sub.add_parser("design-tree", help="Decompose a vector/Figma scene-graph JSON into L0-L4 stratigraphy")
    p_dt.add_argument("tree_json", type=Path)

    p_mg = sub.add_parser("mutation-gate", help="Check anti-1:1 copy distance between candidate and reference design trees")
    p_mg.add_argument("candidate_json", type=Path)
    p_mg.add_argument("reference_json", type=Path)

    return parser


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "compare":
        res = compare_visual_pair(
            args.candidate,
            args.reference,
            out_dir=args.out_dir,
            dinov2_model_path=args.dinov2,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.command == "decompose":
        with Image.open(args.image) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
        res = {
            "palette": analyze_palette(arr),
            "layout_vector_dim": len(compute_layout_vector(arr)),
            "bento_check": detect_opaque_cards(arr),
        }
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.command == "claim-parity":
        ocr_txt = args.ocr_text_file.read_text(encoding="utf-8-sig")
        claims_txt = args.claims.read_text(encoding="utf-8-sig")
        res = check_ocr_claim_parity(ocr_txt, claims_txt)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res["ok"] else 1

    if args.command == "design-tree":
        tree = json.loads(args.tree_json.read_text(encoding="utf-8-sig"))
        print(json.dumps(decompose_design_tree(tree), indent=2, ensure_ascii=False))
        return 0

    if args.command == "mutation-gate":
        cand = json.loads(args.candidate_json.read_text(encoding="utf-8-sig"))
        ref = json.loads(args.reference_json.read_text(encoding="utf-8-sig"))
        res = evaluate_mutation_gate(cand, ref)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res["ok"] else 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
