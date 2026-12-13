---
title: 'rea-visual-verify: CPU-Only Multimodal Visual Verification, Infographic Claim Parity, and Design-Tree Reverse Engineering'
tags:
  - Python
  - computer vision
  - visual verification
  - infographics
  - design systems
authors:
  - name: Benhanan El-Barqie
    orcid: 0009-0006-9744-4223
    affiliation: 1
affiliations:
  - name: MAN Insan Cendekia Pekalongan, Indonesia
    index: 1
date: 13 December 2026
bibliography: paper.bib
---

# Summary

Automated pipelines that generate scientific figures, infographics, user interfaces, or 3D scene previews often rely on single scalar ratings from vision-language models (VLMs). In practice, coarse VLM scores miss local geometric drift, low-contrast typography, ungrounded statistics rendered onto posters, and near-duplicate template layouts.

`rea-visual-verify` is a CPU-only Python package providing deterministic verification across pixels, structured scene graphs, and rendered numeric text: (1) 1:1 visual fidelity evaluation combining structural similarity (SSIM), dilated Canny edge Intersection-over-Union (EdgeIoU), CIELAB $\Delta E_{2000}$, optional INT8 DINOv2 ONNX embeddings, and localized worst-zone diagnostic crops (`visual_match`), (2) perceptual OKLab palette analysis, WCAG 2.1 contrast auditing, resolution-invariant layout fingerprinting, SQLite FTS5 Maximal Marginal Relevance (MMR) retrieval, Bento-card detection, and OCR numeric-claim subset parity (`poster_decompose`), and (3) Figma/vector JSON scene-graph stratigraphy and anti-1:1 copy mutation gates (`design_tree`).

# Statement of Need

Researchers and engineering teams working on consumer non-GPU laptops cannot run heavy multimodal judge models on every build iteration, yet pure scalar pixel RMSE fails to pinpoint where a rendered scene or diagram diverges from its specification. Similarly, automated infographic and scientific-figure generators frequently introduce unverified numbers inside image text or collapse into uniform rectangular card templates that look identical to reference posters.

`rea-visual-verify` solves both problems deterministically on standard CPU hardware. Pixel-level verification pairs SSIM [@wang2004ssim], dilated edge overlap, and CIELAB $\Delta E_{2000}$ [@sharma2005ciede2000] with optional quantized DINOv2 embeddings [@oquab2023dinov2], exporting a three-panel diff strip and cropped high-error subregions so downstream inspection targets exact spatial defects. At the document and vector level, layout decomposition uses OKLab perceptual distances, resolution-invariant z-score edge vectors with MMR diversity reranking [@carbonell1998mmr], numeric subset parity between rendered figure text and verified claim tables, and bounding-box IoU mutation gates over scene-graph JSON trees.

# Software Architecture and Key Modules

The codebase exposes three focused modules through both a Python API and the `rea-verify` command-line tool:

1. **`visual_match` (`compare`):** Evaluates candidate vs. reference images at normalized working resolution using SSIM, Canny EdgeIoU (using `scikit-image` by default with an optional OpenCV fast path), and CIELAB $\Delta E_{2000}$, plus optional ONNX Runtime CPU inference for INT8 DINOv2-small vectors. Writes three-panel heatmap diff strips and side-by-side crops of the top three worst spatial grid cells.
2. **`poster_decompose` (`decompose`, `claim-parity`):** Extracts quantized dominant palettes in OKLab space, checks WCAG 2.1 contrast ratios, computes 32x20 z-score normalized edge fingerprints invariant to input resolution, detects flat opaque Bento-style card clusters, ranks reference layouts with SQLite FTS5 + MMR, and verifies that every statistic rendered in figure text traces back to a verified claim table.
3. **`design_tree` (`design-tree`, `mutation-gate`):** Parses Figma or vector JSON node lists into five stratigraphy layers (`L0_Backdrop` through `L4_Typography`) and four vertical canvas zones (`Z1_Header` through `Z4_Footer`), computes semantic color roles, and enforces foreground IoU and palette-shift thresholds against reference templates.

`rea-visual-verify` complements the text and provenance toolkit `sci-agent-guard`, keeping heavy image dependencies isolated from standard-library citation and transcript audits.

# References
