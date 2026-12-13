# `rea-visual-verify`

[![CI](https://github.com/ibenhanan5757-beep/rea-visual-verify/actions/workflows/ci.yml/badge.svg)](https://github.com/ibenhanan5757-beep/rea-visual-verify/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Release v1.0.0](https://img.shields.io/badge/Release-v1.0.0-green.svg)](https://github.com/ibenhanan5757-beep/rea-visual-verify/releases/tag/v1.0.0)

CPU-only deterministic visual fidelity comparison, infographic layout and OCR numeric-claim parity, and vector design-tree reverse engineering.

- **License:** MIT
- **Python:** 3.10+ (`numpy`, `pillow`, `scikit-image`; optional `[cv]` and `[dinov2]` extras)
- **Author:** Benhanan El-Barqie ([ORCID `0009-0006-9744-4223`](https://orcid.org/0009-0006-9744-4223), MAN Insan Cendekia Pekalongan)
- **Research Portal & Preprint PDF:** [https://ibenhanan5757-beep.github.io/](https://ibenhanan5757-beep.github.io/) · [Preprint & `repro_bundle.zip` (`v1.0.0`)](https://github.com/ibenhanan5757-beep/sci-agent-guard/releases/tag/v1.0.0)

![Architecture](docs/architecture.svg)

## 4-Stage Closed-Loop Scientific Pipeline

| Stage | Repository | Responsibility |
|---|---|---|
| Stage 1 · Acquisition | [`sci-lit-harvester`](https://github.com/ibenhanan5757-beep/sci-lit-harvester) | Multi-DB search, gap radar, snowballing, retraction check, `_manifest.json` ledger, PDF & AST stoichiometry |
| Stage 2 · Provenance & Eval | [`sci-agent-guard`](https://github.com/ibenhanan5757-beep/sci-agent-guard) | Consumes `_manifest.json` 1:1, audits JSONL execution traces, `AB/BA` blinding, `STOP@k`, FTS5 routing, stylometry |
| Stage 3 · Visual Parity | **`rea-visual-verify`** (this repo) | CPU-only SSIM, EdgeIoU, CIELAB $\Delta E_{2000}$, INT8 DINOv2, infographic OKLab/OCR parity, Figma/vector mutation gate |
| Stage 4 · Telemetry & Calibration | [`sci-eval-telemetry`](https://github.com/ibenhanan5757-beep/sci-eval-telemetry) | Stage-gate contracts, cohort-stratified human-vs-LLM calibration, mutation invariants, IDE friction scan, FTS5 memory |

## Why `rea-visual-verify`?

Single scalar ratings from vision-language models often miss localized geometric drift, unreadable contrast, unverified numbers baked into rendered charts, or near-duplicate layouts. `rea-visual-verify` replaces subjective visual guesswork with fast CPU-only checks over images and vector design trees:

1. **1:1 Visual Diff & Worst-Zone Crops (`visual_match`):** Combines SSIM, dilated Canny EdgeIoU, CIELAB $\Delta E_{2000}$, and optional INT8 DINOv2-small ONNX similarity, outputting a 3-panel heatmap strip and cropped high-error regions.
2. **Infographic Decomposition & OCR Claim Parity (`poster_decompose`):** Computes OKLab dominant palettes, WCAG 2.1 contrast, resolution-invariant 32x20 layout fingerprints, FTS5 + MMR reference diversity retrieval, opaque Bento-card detection, and numeric-claim subset verification.
3. **Design-Tree Mutation Gate (`design_tree`):** Maps vector/Figma scene-graph JSON into `L0..L4` depth stratigraphy and `Z1..Z4` canvas zones, checking foreground IoU and palette shift against reference skeletons.

## 60-Second Quickstart

```bash
git clone https://github.com/ibenhanan5757-beep/rea-visual-verify.git
cd rea-visual-verify
pip install -e .
python -m unittest discover -s tests -v
```

Run the synthetic offline demonstrations:

```bash
python examples/demo_visual_diff.py
python examples/demo_poster_parity.py
python examples/demo_design_tree.py
```

## CLI Commands

| Command | Module | Purpose |
|---|---|---|
| `rea-verify compare <cand.png> <ref.png>` | `visual_match` | Compute SSIM, EdgeIoU, CIELAB $\Delta E_{2000}$, and optional diff strip/crops |
| `rea-verify decompose <img.png>` | `poster_decompose` | Extract OKLab palette, WCAG contrast, layout fingerprint, and Bento risk |
| `rea-verify claim-parity <ocr.txt> --claims <bank.txt>` | `poster_decompose` | Verify that rendered numeric tokens appear in the verified claim bank |
| `rea-verify design-tree <tree.json>` | `design_tree` | Classify nodes into `L0..L4` depth layers and `Z1..Z4` zones |
| `rea-verify mutation-gate <cand.json> <ref.json>` | `design_tree` | Reject near-1:1 foreground copies without layout or palette mutation |

## Citation

See [`CITATION.cff`](CITATION.cff) or [`paper/paper.md`](paper/paper.md).
