"""CPU-only 1:1 visual fidelity verification (SSIM + Canny EdgeIoU + CIELAB dE2000 + DINOv2 INT8).

Designed to run deterministically on consumer CPU hardware using numpy, Pillow, and
scikit-image, with optional OpenCV acceleration and optional INT8 quantized DINOv2-small
ONNX semantic embedding similarity.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from skimage.color import deltaE_ciede2000, rgb2lab
from skimage.feature import canny
from skimage.filters import gaussian
from skimage.metrics import structural_similarity
from skimage.morphology import dilation, square

try:
    import cv2  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]

try:
    import onnxruntime as ort  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    ort = None  # type: ignore[assignment]

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def compute_edge_iou(arr_a: np.ndarray, arr_b: np.ndarray) -> float:
    """Compute dilated Canny edge Intersection-over-Union between two RGB arrays."""
    if cv2 is not None:
        ga = cv2.GaussianBlur(cv2.cvtColor(arr_a, cv2.COLOR_RGB2GRAY), (3, 3), 0)
        gb = cv2.GaussianBlur(cv2.cvtColor(arr_b, cv2.COLOR_RGB2GRAY), (3, 3), 0)
        ea = cv2.Canny(ga, 60, 160) > 0
        eb = cv2.Canny(gb, 60, 160) > 0
        kernel = np.ones((3, 3), dtype=np.uint8)
        da = cv2.dilate(ea.astype(np.uint8), kernel, iterations=1) > 0
        db = cv2.dilate(eb.astype(np.uint8), kernel, iterations=1) > 0
    else:
        ga = np.asarray(Image.fromarray(arr_a).convert("L"), dtype=np.float64) / 255.0
        gb = np.asarray(Image.fromarray(arr_b).convert("L"), dtype=np.float64) / 255.0
        ea = canny(gaussian(ga, sigma=0.8), sigma=1.2)
        eb = canny(gaussian(gb, sigma=0.8), sigma=1.2)
        selem = square(3)
        da = dilation(ea, selem)
        db = dilation(eb, selem)

    union = int(np.sum(np.logical_or(da, db)))
    if union == 0:
        return 1.0
    inter = int(np.sum(np.logical_and(da, db)))
    return float(inter / union)


def compute_worst_zones(error_map: np.ndarray, width: int, height: int, grid: int = 4, top_k: int = 3) -> list[dict[str, Any]]:
    """Select top-k spatial grid cells with the highest localized error for targeted inspection."""
    candidates: list[tuple[float, int, int, int, int, int, int]] = []
    for r in range(grid):
        y0 = (r * height) // grid
        y1 = ((r + 1) * height) // grid
        for c in range(grid):
            x0 = (c * width) // grid
            x1 = ((c + 1) * width) // grid
            patch = error_map[y0 : max(y0 + 1, y1), x0 : max(x0 + 1, x1)]
            score = float(np.mean(patch)) if patch.size else 0.0
            candidates.append((score, r, c, x0, y0, x1, y1))
    candidates.sort(key=lambda item: item[0], reverse=True)

    zones: list[dict[str, Any]] = []
    for rank, (score, r, c, x0, y0, x1, y1) in enumerate(candidates[:top_k], 1):
        zones.append(
            {
                "rank": rank,
                "row": r,
                "col": c,
                "error_score": round(score, 4),
                "norm_box": [
                    round(x0 / max(1, width), 4),
                    round(y0 / max(1, height), 4),
                    round(x1 / max(1, width), 4),
                    round(y1 / max(1, height), 4),
                ],
            }
        )
    return zones


def _extract_dinov2_embedding(image: Image.Image, model_path: Path) -> np.ndarray | None:
    if ort is None or not model_path.is_file() or model_path.stat().st_size < 1_000_000:
        return None
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    sess = ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])
    resized = image.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC)
    arr = (np.asarray(resized, dtype=np.float32) / 255.0 - _IMAGENET_MEAN) / _IMAGENET_STD
    tensor = np.expand_dims(np.transpose(arr, (2, 0, 1)), axis=0).astype(np.float32)
    input_name = sess.get_inputs()[0].name
    outputs = sess.run(None, {input_name: tensor})
    seq = outputs[0][0] if isinstance(outputs[0], np.ndarray) and outputs[0].ndim == 3 else outputs[0].reshape(-1)
    vec = (seq[0] if seq.ndim == 2 else seq).astype(np.float32)
    norm = float(np.linalg.norm(vec)) or 1.0
    return vec / norm


def _error_to_heatmap_rgb(error_map: np.ndarray) -> np.ndarray:
    """Map normalized [0, 1] error matrix to a false-color RGB heatmap without external colormaps."""
    v = np.clip(error_map, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * v - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * v - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * v - 1.0), 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


def _write_diagnostics(
    ref_orig: Image.Image,
    cand_orig: Image.Image,
    arr_r: np.ndarray,
    arr_c: np.ndarray,
    error_map: np.ndarray,
    worst_zones: list[dict[str, Any]],
    out_dir: Path,
    shot_id: str,
    metrics: dict[str, Any],
) -> tuple[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    h_pan = 280
    w_pan = max(140, round(h_pan * (arr_r.shape[1] / max(1, arr_r.shape[0]))))
    hdr_h = 34

    ref_pan = Image.fromarray(arr_r).resize((w_pan, h_pan), Image.Resampling.BILINEAR)
    cand_pan = Image.fromarray(arr_c).resize((w_pan, h_pan), Image.Resampling.BILINEAR)
    heat_rgb = _error_to_heatmap_rgb(error_map)
    blend = np.clip(0.45 * arr_c.astype(np.float32) + 0.55 * heat_rgb.astype(np.float32), 0, 255).astype(np.uint8)
    heat_pan = Image.fromarray(blend).resize((w_pan, h_pan), Image.Resampling.BILINEAR)

    draw_h = ImageDraw.Draw(heat_pan)
    for z in worst_zones:
        nx0, ny0, nx1, ny1 = z["norm_box"]
        bx0, by0 = int(nx0 * w_pan), int(ny0 * h_pan)
        bx1, by1 = max(bx0 + 2, int(nx1 * w_pan) - 1), max(by0 + 2, int(ny1 * h_pan) - 1)
        draw_h.rectangle([bx0, by0, bx1, by1], outline=(255, 50, 50), width=3)

    gap = 10
    canvas = Image.new("RGB", (w_pan * 3 + gap * 2, h_pan + hdr_h), (20, 24, 30))
    canvas.paste(ref_pan, (0, hdr_h))
    canvas.paste(cand_pan, (w_pan + gap, hdr_h))
    canvas.paste(heat_pan, (w_pan * 2 + gap * 2, hdr_h))
    dc = ImageDraw.Draw(canvas)
    dc.text((8, 9), f"REFERENCE ({shot_id})", fill=(235, 240, 248))
    dc.text((w_pan + gap + 8, 9), f"CANDIDATE ({metrics['composite_fidelity']:.1f}%)", fill=(135, 245, 185))
    dc.text((w_pan * 2 + gap * 2 + 8, 9), f"DIFF SSIM={metrics['ssim']:.2f} IoU={metrics['edge_iou']:.2f}", fill=(255, 195, 110))

    strip_path = out_dir / f"strip-diff-{shot_id}.png"
    canvas.save(strip_path, format="PNG")

    crop_w, crop_h = 240, 160
    row_h = crop_h + 24
    crop_canvas = Image.new("RGB", (crop_w * 2 + 12, row_h * max(1, len(worst_zones))), (20, 24, 30))
    dc_c = ImageDraw.Draw(crop_canvas)
    rw, rh = ref_orig.size
    cw, ch = cand_orig.size
    for idx, z in enumerate(worst_zones):
        nx0, ny0, nx1, ny1 = z["norm_box"]
        rc = ref_orig.crop((int(nx0 * rw), int(ny0 * rh), max(int(nx0 * rw) + 4, int(nx1 * rw)), max(int(ny0 * rh) + 4, int(ny1 * rh)))).resize((crop_w, crop_h), Image.Resampling.BILINEAR)
        cc = cand_orig.crop((int(nx0 * cw), int(ny0 * ch), max(int(nx0 * cw) + 4, int(nx1 * cw)), max(int(ny0 * ch) + 4, int(ny1 * ch)))).resize((crop_w, crop_h), Image.Resampling.BILINEAR)
        y_off = idx * row_h
        dc_c.text((6, y_off + 4), f"ZONE #{z['rank']} REF", fill=(235, 240, 248))
        dc_c.text((crop_w + 18, y_off + 4), f"ZONE #{z['rank']} CAND (err={z['error_score']:.2f})", fill=(255, 155, 125))
        crop_canvas.paste(rc, (0, y_off + 22))
        crop_canvas.paste(cc, (crop_w + 12, y_off + 22))

    crops_path = out_dir / f"crops-{shot_id}.png"
    crop_canvas.save(crops_path, format="PNG")
    return str(strip_path), str(crops_path)


def compare_visual_pair(
    candidate_img: str | Path,
    reference_img: str | Path,
    *,
    out_dir: str | Path | None = None,
    shot_id: str | None = None,
    dinov2_model_path: Path | None = None,
    work_width: int = 384,
) -> dict[str, Any]:
    """Compare a candidate image 1:1 against a reference image using CPU-only CV metrics."""
    cand_path = Path(candidate_img)
    ref_path = Path(reference_img)
    if not cand_path.is_file():
        raise FileNotFoundError(f"Candidate image not found: {cand_path}")
    if not ref_path.is_file():
        raise FileNotFoundError(f"Reference image not found: {ref_path}")

    sid = shot_id or cand_path.stem
    with Image.open(ref_path) as im_r_raw, Image.open(cand_path) as im_c_raw:
        ref_orig = im_r_raw.convert("RGB")
        cand_orig = im_c_raw.convert("RGB")

        work_h = max(96, round(work_width * (ref_orig.height / max(1, ref_orig.width))))
        arr_r = np.asarray(ref_orig.resize((work_width, work_h), Image.Resampling.BILINEAR), dtype=np.uint8)
        arr_c = np.asarray(cand_orig.resize((work_width, work_h), Image.Resampling.BILINEAR), dtype=np.uint8)

        ssim_val, ssim_map = structural_similarity(arr_c, arr_r, channel_axis=-1, data_range=255, full=True)
        ssim_err = 1.0 - np.clip(np.mean(ssim_map, axis=2), 0.0, 1.0)
        edge_iou = compute_edge_iou(arr_c, arr_r)

        lab_r = rgb2lab(arr_r.astype(np.float64) / 255.0)
        lab_c = rgb2lab(arr_c.astype(np.float64) / 255.0)
        de_map = deltaE_ciede2000(lab_r, lab_c)
        mean_de = float(np.mean(de_map))
        color_sim = math.exp(-mean_de / 22.0)

        combined_err = np.clip(0.55 * ssim_err + 0.45 * np.clip(de_map / 40.0, 0.0, 1.0), 0.0, 1.0)
        worst_zones = compute_worst_zones(combined_err, work_width, work_h)

        dino_cos: float | None = None
        if dinov2_model_path is not None:
            v_r = _extract_dinov2_embedding(ref_orig, dinov2_model_path)
            v_c = _extract_dinov2_embedding(cand_orig, dinov2_model_path)
            if v_r is not None and v_c is not None:
                dino_cos = round(float(np.dot(v_r, v_c)), 4)

        ssim_clamped = max(0.0, min(1.0, float(ssim_val)))
        if dino_cos is not None:
            dino_clamped = max(0.0, min(1.0, float(dino_cos)))
            composite = (0.40 * dino_clamped + 0.25 * edge_iou + 0.20 * ssim_clamped + 0.15 * color_sim) * 100.0
        else:
            composite = (0.40 * edge_iou + 0.35 * ssim_clamped + 0.25 * color_sim) * 100.0

        metrics: dict[str, Any] = {
            "shot_id": sid,
            "ssim": round(float(ssim_val), 4),
            "edge_iou": round(float(edge_iou), 4),
            "mean_delta_e2000": round(mean_de, 3),
            "color_similarity": round(color_sim, 4),
            "dinov2_cosine": dino_cos,
            "composite_fidelity": round(composite, 2),
            "worst_zones": worst_zones,
            "strip_path": None,
            "crops_path": None,
        }

        if out_dir is not None:
            strip_p, crops_p = _write_diagnostics(
                ref_orig, cand_orig, arr_r, arr_c, combined_err, worst_zones, Path(out_dir), sid, metrics
            )
            metrics["strip_path"] = strip_p
            metrics["crops_path"] = crops_p

        return metrics
