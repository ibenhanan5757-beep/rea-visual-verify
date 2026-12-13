"""Synthetic offline demo: CPU-only 1:1 visual comparison and diagnostic strip export."""
from __future__ import annotations

import tempfile
from pathlib import Path

from PIL import Image, ImageDraw

from rea_visual_verify.visual_match import compare_visual_pair


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        ref = Image.new("RGB", (320, 240), (245, 242, 236))
        d_ref = ImageDraw.Draw(ref)
        d_ref.rectangle([28, 32, 160, 120], fill=(32, 92, 168))
        d_ref.ellipse([190, 80, 290, 180], fill=(210, 95, 45))
        ref_path = root / "ref.png"
        ref.save(ref_path)

        cand = ref.copy()
        d_cand = ImageDraw.Draw(cand)
        d_cand.rectangle([190, 80, 290, 180], fill=(40, 140, 90))
        cand_path = root / "cand.png"
        cand.save(cand_path)

        res = compare_visual_pair(cand_path, ref_path, out_dir=root / "out", shot_id="demo")
        print("Composite fidelity:", res["composite_fidelity"], "| SSIM:", res["ssim"], "| EdgeIoU:", res["edge_iou"])
        print("Top worst zone norm_box:", res["worst_zones"][0]["norm_box"])


if __name__ == "__main__":
    main()
