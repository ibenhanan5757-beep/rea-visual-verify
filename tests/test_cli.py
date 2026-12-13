"""Synthetic offline CLI integration tests for rea_visual_verify.cli."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

from rea_visual_verify.cli import main


class TestVisualCli(unittest.TestCase):
    def _save_png(self, path: Path, accent: tuple[int, int, int]) -> None:
        im = Image.new("RGB", (200, 200), (245, 245, 245))
        d = ImageDraw.Draw(im)
        d.rectangle([25, 25, 160, 95], fill=accent)
        im.save(path)

    def test_cli_compare_decompose_claim_parity_and_design_tree(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p1 = root / "a.png"
            p2 = root / "b.png"
            self._save_png(p1, (30, 80, 170))
            self._save_png(p2, (170, 50, 40))

            self.assertEqual(main(["compare", str(p1), str(p2), "--out-dir", str(root / "out")]), 0)
            self.assertEqual(main(["decompose", str(p1)]), 0)

            ocr = root / "ocr.txt"
            claims = root / "claims.txt"
            ocr.write_text("Accuracy 91.96% in trial", encoding="utf-8")
            claims.write_text("Field trial reached 91.96% accuracy.", encoding="utf-8")
            self.assertEqual(main(["claim-parity", str(ocr), "--claims", str(claims)]), 0)

            ocr_bad = root / "ocr_bad.txt"
            ocr_bad.write_text("Accuracy 99.9% in trial", encoding="utf-8")
            self.assertEqual(main(["claim-parity", str(ocr_bad), "--claims", str(claims)]), 1)

            t_ref = root / "t_ref.json"
            t_mut = root / "t_mut.json"
            t_ref.write_text(
                json.dumps({"width": 100, "height": 100, "layers": [{"name": "panel_a", "x": 10, "y": 10, "w": 40, "h": 40, "fill": "#FFFFFF"}]}),
                encoding="utf-8",
            )
            t_mut.write_text(
                json.dumps({"width": 100, "height": 100, "layers": [{"name": "panel_b", "x": 55, "y": 55, "w": 35, "h": 35, "fill": "#111111"}]}),
                encoding="utf-8",
            )
            self.assertEqual(main(["design-tree", str(t_ref)]), 0)
            self.assertEqual(main(["mutation-gate", str(t_mut), str(t_ref)]), 0)
            self.assertEqual(main(["mutation-gate", str(t_ref), str(t_ref)]), 1)

    def test_cli_help_subprocess(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        proc = subprocess.run(
            [sys.executable, "-m", "rea_visual_verify.cli", "--help"],
            cwd=str(repo_root),
            env={**os.environ, "PYTHONPATH": str(repo_root / "src")},
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("mutation-gate", proc.stdout)


if __name__ == "__main__":
    unittest.main()
