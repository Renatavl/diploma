from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np


# -----------------------------------------------------------------------------
# Constants / defaults
# -----------------------------------------------------------------------------

MIN_COMPONENT_AREA_PX = 120
MIN_COMPONENT_AREA_RATIO = 0.002
BBOX_SOFT_EXPAND_RATIO = 0.15
MIN_MASK_SOLIDITY = 0.62
MIN_MASK_ASPECT = 1.25
MAX_BORDER_TOUCH_FRACTION = 0.08
CONTOUR_SMOOTH_WINDOW = 11
CONTOUR_SMOOTH_ITERATIONS = 1
CONTOUR_RESAMPLE_STEP_PX = 1.5
WIDTH_PROFILE_SMOOTH_KSIZE = 9


# -----------------------------------------------------------------------------
# Small helpers
# -----------------------------------------------------------------------------


def normalize_to_u8(arr: np.ndarray) -> np.ndarray:
    arr = arr.astype(np.float32)
    mn = float(arr.min())
    mx = float(arr.max())
    if mx - mn < 1e-6:
        return np.zeros(arr.shape, dtype=np.uint8)
    out = (arr - mn) * 255.0 / (mx - mn)
    return np.clip(out, 0, 255).astype(np.uint8)


def smooth_1d(arr: np.ndarray, ksize: int = 21) -> np.ndarray:
    ksize = max(3, int(ksize) | 1)
    arr2 = arr.astype(np.float32)[None, :]
    return cv2.GaussianBlur(arr2, (ksize, 1), 0)[0]


def _ensure_debug_dir(debug: bool, debug_dir: str | None) -> Path | None:
    if not debug:
        return None
    base = Path(debug_dir or "volume_debug")
    run_dir = base / f"run_{int(time.time() * 1000)}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _write_debug_image(debug_dir_path: Path | None, name: str, image: np.ndarray) -> None:
    if debug_dir_path is not None:
        cv2.imwrite(str(debug_dir_path / f"{name}.png"), image)


def _to_color_vis(gray_like: np.ndarray) -> np.ndarray:
    return cv2.applyColorMap(normalize_to_u8(gray_like), cv2.COLORMAP_TURBO)


def _overlay_mask(image_bgr: np.ndarray, mask_u8: np.ndarray, color=(0, 255, 255), alpha: float = 0.45) -> np.ndarray:
    out = image_bgr.copy()
    layer = np.zeros_like(out)
    layer[mask_u8 > 0] = color
    blended = cv2.addWeighted(out, 1.0, layer, alpha, 0)
    out[mask_u8 > 0] = blended[mask_u8 > 0]
    return out


def keep_largest_component(mask: np.ndarray) -> np.ndarray:
    mask = (mask > 0).astype(np.uint8) * 255
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return mask
    largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    out = np.zeros_like(mask)
    out[labels == largest_label] = 255
    return out


def fill_holes(mask: np.ndarray) -> np.ndarray:
    mask = (mask > 0).astype(np.uint8) * 255
    h, w = mask.shape[:2]
    flood = mask.copy()
    flood_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    cv2.floodFill(flood, flood_mask, (0, 0), 255)
    holes = cv2.bitwise_not(flood)
    return cv2.bitwise_or(mask, holes)


def rotate_same_size(
    img: np.ndarray,
    angle_deg: float,
    interp: int = cv2.INTER_LINEAR,
    border_value: int | tuple[int, int, int] = 0,
):
    h, w = img.shape[:2]
    center = (w / 2.0, h / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    rotated = cv2.warpAffine(
        img,
        matrix,
        (w, h),
        flags=interp,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_value,
    )
    return rotated, matrix


def crop_roi(image: np.ndarray, bbox_xywh, pad: int = 25):
    height, width = image.shape[:2]
    x, y, w, h = [float(v) for v in bbox_xywh]
    x1 = max(0, int(np.floor(x)) - pad)
    y1 = max(0, int(np.floor(y)) - pad)
    x2 = min(width, int(np.ceil(x + w)) + pad)
    y2 = min(height, int(np.ceil(y + h)) + pad)
    roi = image[y1:y2, x1:x2].copy()
    if roi.size == 0:
        raise ValueError("ROI is empty")
    return roi, (x1, y1, x2, y2)


def fit_main_axis(mask_or_points: np.ndarray) -> float:
    if mask_or_points.ndim == 2:
        ys, xs = np.where(mask_or_points > 0)
        if len(xs) < 30:
            raise RuntimeError("Not enough points for main axis fit")
        pts = np.column_stack([xs.astype(np.float32), ys.astype(np.float32)])
    else:
        pts = mask_or_points.astype(np.float32)
        if len(pts) < 30:
            raise RuntimeError("Not enough points for main axis fit")
    line = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01)
    vx = float(np.asarray(line[0]).item())
    vy = float(np.asarray(line[1]).item())
    return math.degrees(math.atan2(vy, vx))


def rect_long_side_angle_deg(rect) -> float:
    (_, _), (w, h), angle = rect
    ang = float(angle) if w >= h else float(angle) + 90.0
    while ang <= -90.0:
        ang += 180.0
    while ang > 90.0:
        ang -= 180.0
    return ang


def angle_distance_deg(a_deg: float, b_deg: float) -> float:
    diff = abs(float(a_deg) - float(b_deg)) % 180.0
    return min(diff, 180.0 - diff)


# -----------------------------------------------------------------------------
# Component selection / quality
# -----------------------------------------------------------------------------


def _component_border_touch(mask: np.ndarray, edge_px: int = 2) -> float:
    mask = (mask > 0).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return 1.0
    cnt = max(contours, key=cv2.contourArea)
    pts = cnt.reshape(-1, 2)
    if len(pts) == 0:
        return 1.0
    h, w = mask.shape[:2]
    touch = (
        (pts[:, 0] <= edge_px)
        | (pts[:, 0] >= w - 1 - edge_px)
        | (pts[:, 1] <= edge_px)
        | (pts[:, 1] >= h - 1 - edge_px)
    )
    return float(np.count_nonzero(touch) / max(1, len(pts)))


def mask_quality(mask: np.ndarray, preferred_center: tuple[float, float] | None = None) -> dict[str, float | bool]:
    mask = (mask > 0).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return {"ok": False, "score": -1e9, "area": 0.0, "solidity": 0.0, "aspect": 0.0, "border_touch": 1.0}
    cnt = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(cnt))
    if area < 20:
        return {"ok": False, "score": -1e9, "area": area, "solidity": 0.0, "aspect": 0.0, "border_touch": 1.0}

    hull = cv2.convexHull(cnt)
    hull_area = max(1.0, float(cv2.contourArea(hull)))
    solidity = area / hull_area
    (cx, cy), (rw, rh), _ = cv2.minAreaRect(cnt)
    long_side = max(float(rw), float(rh), 1.0)
    short_side = max(min(float(rw), float(rh)), 1.0)
    aspect = long_side / short_side
    border_touch = _component_border_touch(mask)
    h, w = mask.shape[:2]
    area_ratio = area / max(1.0, float(h * w))
    if preferred_center is not None:
        center_dist = math.hypot(cx - preferred_center[0], cy - preferred_center[1]) / max(1.0, 0.5 * math.hypot(w, h))
    else:
        center_dist = math.hypot(cx - w / 2.0, cy - h / 2.0) / max(1.0, 0.5 * math.hypot(w, h))

    score = (
        2.2 * min(solidity, 1.0)
        + 1.4 * min(aspect / 4.5, 1.0)
        + 0.9 * min(area_ratio / 0.30, 1.0)
        + 0.8 * max(0.0, 1.0 - border_touch * 10.0)
        + 0.5 * max(0.0, 1.0 - center_dist)
    )
    ok = bool(solidity >= MIN_MASK_SOLIDITY and aspect >= MIN_MASK_ASPECT and border_touch <= MAX_BORDER_TOUCH_FRACTION)
    return {
        "ok": ok,
        "score": float(score),
        "area": area,
        "solidity": float(solidity),
        "aspect": float(aspect),
        "border_touch": float(border_touch),
        "area_ratio": float(area_ratio),
    }


def pick_best_component_mask(
    mask: np.ndarray,
    expected_angle_deg: float | None = None,
    preferred_center: tuple[float, float] | None = None,
) -> np.ndarray:
    mask_u8 = (mask > 0).astype(np.uint8) * 255
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    if num_labels <= 1:
        return mask_u8

    roi_h, roi_w = mask_u8.shape[:2]
    roi_area = max(1.0, float(roi_h * roi_w))
    min_area = max(MIN_COMPONENT_AREA_PX, int(roi_area * MIN_COMPONENT_AREA_RATIO))
    best_score = -1e9
    best_label = None

    for label in range(1, num_labels):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        candidate = np.zeros_like(mask_u8)
        candidate[labels == label] = 255
        q = mask_quality(candidate, preferred_center=preferred_center)
        score = float(q["score"])

        if expected_angle_deg is not None:
            contours, _ = cv2.findContours(candidate, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                rect = cv2.minAreaRect(max(contours, key=cv2.contourArea))
                score += 0.5 * max(0.0, 1.0 - angle_distance_deg(rect_long_side_angle_deg(rect), expected_angle_deg) / 70.0)

        if preferred_center is not None:
            cx_seed = int(round(float(preferred_center[0])))
            cy_seed = int(round(float(preferred_center[1])))
            if 0 <= cx_seed < roi_w and 0 <= cy_seed < roi_h and labels[cy_seed, cx_seed] == label:
                score += 0.8

        if score > best_score:
            best_score = score
            best_label = label

    if best_label is None:
        return keep_largest_component(mask_u8)
    out = np.zeros_like(mask_u8)
    out[labels == best_label] = 255
    return out


def normalize_component(
    mask: np.ndarray,
    expected_angle_deg: float | None = None,
    preferred_center: tuple[float, float] | None = None,
) -> np.ndarray:
    return keep_largest_component(pick_best_component_mask(mask, expected_angle_deg, preferred_center))


# -----------------------------------------------------------------------------
# OpenCV-only detector: saliency seed + GrabCut
# -----------------------------------------------------------------------------


def _bbox_gate(roi_shape, bbox_xywh, roi_rect, expand_ratio: float = BBOX_SOFT_EXPAND_RATIO) -> np.ndarray:
    roi_h, roi_w = roi_shape[:2]
    x1_roi, y1_roi, _, _ = roi_rect
    bx, by, bw, bh = [float(v) for v in bbox_xywh]
    bbox_x_roi = bx - x1_roi
    bbox_y_roi = by - y1_roi
    pad_x = max(2, int(expand_ratio * bw))
    pad_y = max(2, int(expand_ratio * bh))
    x0 = max(0, int(round(bbox_x_roi - pad_x)))
    y0 = max(0, int(round(bbox_y_roi - pad_y)))
    x1 = min(roi_w, int(round(bbox_x_roi + bw + pad_x)))
    y1 = min(roi_h, int(round(bbox_y_roi + bh + pad_y)))
    gate = np.zeros((roi_h, roi_w), dtype=np.uint8)
    gate[y0:y1, x0:x1] = 255
    return gate


def _feature_maps(roi: np.ndarray, bbox_gate: np.ndarray) -> dict[str, np.ndarray | str | dict[str, float]]:
    roi_h, roi_w = roi.shape[:2]
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    # Border median is a robust background estimate for this black-table setup.
    bp = min(25, max(4, roi_h // 4), max(4, roi_w // 4))
    border_samples = np.vstack([
        lab[:bp, :, :].reshape(-1, 3),
        lab[-bp:, :, :].reshape(-1, 3),
        lab[:, :bp, :].reshape(-1, 3),
        lab[:, -bp:, :].reshape(-1, 3),
    ])
    bg_lab = np.median(border_samples, axis=0)
    lab_dist = np.linalg.norm(lab - bg_lab, axis=2)

    gray_eq = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(gray)
    gray_smooth = cv2.bilateralFilter(gray_eq, 7, 30, 30)
    gx = cv2.Scharr(gray_smooth, cv2.CV_32F, 1, 0)
    gy = cv2.Scharr(gray_smooth, cv2.CV_32F, 0, 1)
    grad_mag = cv2.magnitude(gx, gy)

    gray_f = gray.astype(np.float32)
    mean_local = cv2.boxFilter(gray_f, -1, (7, 7), normalize=True)
    sq_local = cv2.boxFilter(gray_f * gray_f, -1, (7, 7), normalize=True)
    local_var = np.maximum(0.0, sq_local - mean_local * mean_local)

    rgbf = roi.astype(np.float32)
    chroma = rgbf.max(axis=2) - rgbf.min(axis=2)
    sat = hsv[:, :, 1].astype(np.float32)

    bg_score = normalize_to_u8(lab_dist)
    grad_score = normalize_to_u8(grad_mag)
    local_var_score = normalize_to_u8(local_var)
    chroma_score = normalize_to_u8(chroma)
    sat_score = normalize_to_u8(sat)

    canny_lo = max(20, int(np.percentile(grad_score, 70)))
    canny_hi = max(canny_lo + 30, int(np.percentile(grad_score, 92)))
    canny = cv2.Canny(gray_smooth, canny_lo, canny_hi)
    canny_dil = cv2.dilate(canny, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1)
    canny_density = cv2.boxFilter(canny_dil.astype(np.float32), -1, (17, 17), normalize=True)
    canny_density_score = normalize_to_u8(canny_density)

    gate = bbox_gate > 0
    if not np.any(gate):
        gate = np.ones((roi_h, roi_w), dtype=bool)

    sat_m = float(np.mean(sat_score[gate]))
    chroma_m = float(np.mean(chroma_score[gate]))
    var_m = float(np.mean(local_var_score[gate]))

    # We only use this to choose classical-CV weights, not as a semantic classifier.
    if sat_m < 38 and chroma_m < 42 and var_m > 36:
        bottle_case = "transparent_clear"
        weights = {"bg": 0.35, "grad": 0.16, "var": 0.30, "sat": 0.03, "chroma": 0.04, "edge": 0.12}
    elif sat_m > 55 or chroma_m > 60:
        bottle_case = "opaque_or_labeled"
        weights = {"bg": 0.42, "grad": 0.17, "var": 0.07, "sat": 0.14, "chroma": 0.16, "edge": 0.04}
    else:
        bottle_case = "transparent_colored"
        weights = {"bg": 0.35, "grad": 0.18, "var": 0.18, "sat": 0.10, "chroma": 0.12, "edge": 0.07}

    combined_f = (
        weights["bg"] * bg_score.astype(np.float32)
        + weights["grad"] * grad_score.astype(np.float32)
        + weights["var"] * local_var_score.astype(np.float32)
        + weights["sat"] * sat_score.astype(np.float32)
        + weights["chroma"] * chroma_score.astype(np.float32)
        + weights["edge"] * canny_density_score.astype(np.float32)
    )
    # Dense edge regions are usually ribs/text/glare. Do not let them dominate foreground.
    penalty = np.clip(canny_density_score.astype(np.float32) - 96.0, 0.0, 255.0)
    combined_f -= (0.10 if bottle_case == "transparent_clear" else 0.06) * penalty
    combined = cv2.GaussianBlur(np.clip(combined_f, 0, 255).astype(np.uint8), (5, 5), 0)

    return {
        "gray": gray,
        "gray_eq": gray_eq,
        "lab_dist": bg_score,
        "grad": grad_score,
        "local_var": local_var_score,
        "sat": sat_score,
        "chroma": chroma_score,
        "canny": canny,
        "canny_density": canny_density_score,
        "combined": combined,
        "bottle_case": bottle_case,
        "weights": weights,
    }


def _prepare_external_mask_roi(external_mask: np.ndarray, roi_rect, roi_shape) -> np.ndarray:
    x1, y1, x2, y2 = roi_rect
    roi_h, roi_w = roi_shape[:2]
    mask = external_mask
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    mask = (normalize_to_u8(mask) > 0).astype(np.uint8) * 255
    if mask.shape[:2] == (roi_h, roi_w):
        return mask
    cropped = mask[y1:y2, x1:x2]
    if cropped.shape[:2] != (roi_h, roi_w):
        cropped = cv2.resize(cropped, (roi_w, roi_h), interpolation=cv2.INTER_NEAREST)
    return (cropped > 0).astype(np.uint8) * 255


def _rough_saliency_mask(roi: np.ndarray, bbox_gate: np.ndarray, feats: dict[str, np.ndarray]) -> np.ndarray:
    combined = feats["combined"]
    gate_values = combined[bbox_gate > 0]
    if gate_values.size == 0:
        gate_values = combined.reshape(-1)

    # Otsu + percentile; union is more robust for clear PET where one threshold alone
    # often misses a transparent shoulder/neck.
    _, mask_otsu = cv2.threshold(combined, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    pct = 63 if feats.get("bottle_case") == "transparent_clear" else 68
    mask_pct = (combined >= np.percentile(gate_values, pct)).astype(np.uint8) * 255
    mask = cv2.bitwise_or(mask_otsu, mask_pct)
    mask = cv2.bitwise_and(mask, bbox_gate)

    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k9, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k5, iterations=1)
    mask = fill_holes(mask)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k3, iterations=1)
    return normalize_component(mask, preferred_center=(roi.shape[1] / 2, roi.shape[0] / 2))


def _grabcut_from_seed(roi: np.ndarray, seed_mask: np.ndarray, bbox_gate: np.ndarray, feats: dict[str, np.ndarray]) -> np.ndarray:
    h, w = roi.shape[:2]
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

    seed_mask = (seed_mask > 0).astype(np.uint8) * 255
    if cv2.countNonZero(seed_mask) < 30:
        return seed_mask

    gc_mask = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)
    border = max(5, min(h, w) // 28)
    gc_mask[:border, :] = cv2.GC_BGD
    gc_mask[-border:, :] = cv2.GC_BGD
    gc_mask[:, :border] = cv2.GC_BGD
    gc_mask[:, -border:] = cv2.GC_BGD
    gc_mask[bbox_gate == 0] = cv2.GC_BGD

    combined = feats["combined"]
    low_combined = combined <= np.percentile(combined[bbox_gate > 0], 28) if np.any(bbox_gate > 0) else combined <= np.percentile(combined, 28)
    low_var = feats["local_var"] <= np.percentile(feats["local_var"], 35)
    low_grad = feats["grad"] <= np.percentile(feats["grad"], 35)
    sure_bg = low_combined & low_var & low_grad
    gc_mask[sure_bg] = cv2.GC_BGD

    sure_fg = cv2.erode(seed_mask, k5, iterations=1)
    prob_fg = cv2.dilate(seed_mask, k9, iterations=1)

    # Strong distinctive foreground pixels help labels/caps/colored bottles.
    gate = bbox_gate > 0
    if np.any(gate):
        bg_thr = np.percentile(feats["lab_dist"][gate], 80)
        sat_thr = np.percentile(feats["sat"][gate], 82)
        chroma_thr = np.percentile(feats["chroma"][gate], 82)
    else:
        bg_thr = np.percentile(feats["lab_dist"], 80)
        sat_thr = np.percentile(feats["sat"], 82)
        chroma_thr = np.percentile(feats["chroma"], 82)

    strong_fg = (
        (feats["lab_dist"] >= bg_thr)
        | (feats["sat"] >= sat_thr)
        | (feats["chroma"] >= chroma_thr)
    ).astype(np.uint8) * 255
    strong_fg = cv2.bitwise_and(strong_fg, cv2.dilate(seed_mask, k9, iterations=2))
    sure_fg = cv2.bitwise_or(sure_fg, strong_fg)

    gc_mask[prob_fg > 0] = cv2.GC_PR_FGD
    gc_mask[sure_fg > 0] = cv2.GC_FGD

    try:
        bgd_model = np.zeros((1, 65), dtype=np.float64)
        fgd_model = np.zeros((1, 65), dtype=np.float64)
        cv2.grabCut(roi, gc_mask, (0, 0, w, h), bgd_model, fgd_model, 4, cv2.GC_INIT_WITH_MASK)
        out = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    except Exception:
        out = seed_mask.copy()

    out = cv2.bitwise_and(out, bbox_gate)
    out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, k5, iterations=1)
    out = cv2.morphologyEx(out, cv2.MORPH_OPEN, k3, iterations=1)
    out = fill_holes(out)
    out = normalize_component(out, preferred_center=(w / 2, h / 2))
    return out


def _resample_closed_contour(contour: np.ndarray, n_points: int) -> np.ndarray:
    """Resample a closed contour to uniformly spaced points along arc length."""
    pts = contour.reshape(-1, 2).astype(np.float32)
    if len(pts) < 3:
        return pts.reshape(-1, 1, 2)

    # Close the contour explicitly for interpolation.
    if not np.allclose(pts[0], pts[-1]):
        pts = np.vstack([pts, pts[0]])

    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    total = float(seg.sum())
    if total < 1e-6:
        return pts[:-1].reshape(-1, 1, 2)

    dist = np.concatenate([[0.0], np.cumsum(seg)])
    targets = np.linspace(0.0, total, int(n_points), endpoint=False)
    xs = np.interp(targets, dist, pts[:, 0])
    ys = np.interp(targets, dist, pts[:, 1])
    return np.column_stack([xs, ys]).astype(np.float32).reshape(-1, 1, 2)


def _smooth_closed_contour(
    contour: np.ndarray,
    image_shape,
    window: int = CONTOUR_SMOOTH_WINDOW,
    iterations: int = CONTOUR_SMOOTH_ITERATIONS,
    resample_step_px: float = CONTOUR_RESAMPLE_STEP_PX,
) -> np.ndarray:
    """Smooth a contour as a closed periodic curve, not as a polygon.

    approxPolyDP alone often leaves straight broken segments and visible zig-zags.
    For the bottle overlay/measurement we instead resample the contour uniformly and
    apply a circular moving average to x/y coordinates. This keeps neck/body changes
    but removes one-pixel dents from ribs, labels, glare, and mask noise.
    """
    pts0 = contour.reshape(-1, 2)
    if len(pts0) < 5:
        return contour.astype(np.int32)

    per = max(1.0, float(cv2.arcLength(contour, True)))
    n_points = int(np.clip(per / max(0.75, float(resample_step_px)), 80, 900))
    pts = _resample_closed_contour(contour, n_points).reshape(-1, 2)

    n = len(pts)
    k = int(window) | 1
    k = max(3, min(k, (max(3, n // 6) | 1)))
    if k >= n:
        k = max(3, (n // 3) | 1)
    kernel = np.ones(k, dtype=np.float32) / float(k)
    pad = k // 2

    smoothed = pts.astype(np.float32)
    for _ in range(max(1, int(iterations))):
        xs = np.pad(smoothed[:, 0], (pad, pad), mode="wrap")
        ys = np.pad(smoothed[:, 1], (pad, pad), mode="wrap")
        smoothed[:, 0] = np.convolve(xs, kernel, mode="valid")
        smoothed[:, 1] = np.convolve(ys, kernel, mode="valid")

    h, w = image_shape[:2]
    smoothed[:, 0] = np.clip(smoothed[:, 0], 0, w - 1)
    smoothed[:, 1] = np.clip(smoothed[:, 1], 0, h - 1)
    return np.round(smoothed).astype(np.int32).reshape(-1, 1, 2)


def _smooth_mask_for_measurement(mask: np.ndarray) -> np.ndarray:
    """Return a filled mask with a visually smooth outer contour.

    This is deliberately stronger than normal morphology because the final yellow
    contour is used for display and for the rotated width-profile integration.
    The selected mask can still come from GrabCut/saliency, but the jagged boundary
    is converted into a smooth closed curve before measurement.
    """
    mask = (mask > 0).astype(np.uint8) * 255
    if cv2.countNonZero(mask) == 0:
        return mask

    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k5, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k3, iterations=1)
    mask = fill_holes(keep_largest_component(mask))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return mask
    cnt = max(contours, key=cv2.contourArea)

    smooth_cnt = _smooth_closed_contour(cnt, mask.shape)
    out = np.zeros_like(mask)
    cv2.drawContours(out, [smooth_cnt], -1, 255, thickness=cv2.FILLED)
    out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, k5, iterations=1)
    out = fill_holes(out)
    return keep_largest_component(out)


def _fallback_capsule_mask(shape, center: tuple[float, float], angle_deg: float, bbox_w: float, bbox_h: float, rough_mask: np.ndarray | None = None) -> np.ndarray:
    h, w = shape[:2]
    theta = math.radians(angle_deg)
    ux, uy = abs(math.cos(theta)), abs(math.sin(theta))
    length_px = max(10.0, 0.82 * (bbox_w * ux + bbox_h * uy))
    width_px = max(6.0, 0.54 * (bbox_w * uy + bbox_h * ux))

    if rough_mask is not None and cv2.countNonZero(rough_mask) > 50:
        try:
            cnts, _ = cv2.findContours(rough_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            rect = cv2.minAreaRect(max(cnts, key=cv2.contourArea))
            rw, rh = rect[1]
            r_long = max(float(rw), float(rh))
            r_short = min(float(rw), float(rh))
            if r_long > 10 and r_short > 4:
                length_px = max(length_px * 0.75, min(length_px, r_long * 1.08))
                width_px = max(width_px * 0.75, min(width_px, r_short * 1.12))
        except Exception:
            pass

    mask = np.zeros((h, w), dtype=np.uint8)
    cx, cy = center
    u = (math.cos(theta), math.sin(theta))
    half = max(1.0, 0.5 * (length_px - width_px))
    p1 = (int(round(cx - u[0] * half)), int(round(cy - u[1] * half)))
    p2 = (int(round(cx + u[0] * half)), int(round(cy + u[1] * half)))
    cv2.line(mask, p1, p2, 255, thickness=max(3, int(round(width_px))), lineType=cv2.LINE_AA)
    _, mask = cv2.threshold(mask, 1, 255, cv2.THRESH_BINARY)
    return keep_largest_component(mask)


# -----------------------------------------------------------------------------
# Measurement: rotated mask profile integration
# -----------------------------------------------------------------------------


def _width_profile_from_mask(mask: np.ndarray, axis_angle_deg: float) -> dict[str, Any]:
    rotated, matrix = rotate_same_size(mask, -axis_angle_deg, interp=cv2.INTER_NEAREST, border_value=0)
    rotated = (rotated > 0).astype(np.uint8) * 255
    h, w = rotated.shape[:2]
    widths = np.zeros(w, dtype=np.float32)
    top = np.full(w, np.nan, dtype=np.float32)
    bottom = np.full(w, np.nan, dtype=np.float32)

    for x in range(w):
        ys = np.where(rotated[:, x] > 0)[0]
        if len(ys) >= 2:
            top[x] = float(ys[0])
            bottom[x] = float(ys[-1])
            widths[x] = float(ys[-1] - ys[0] + 1)

    valid = widths > 0
    if valid.sum() < 3:
        return {
            "rotated_mask": rotated,
            "matrix": matrix,
            "valid_x": np.array([], dtype=np.int32),
            "widths_px": np.array([], dtype=np.float32),
            "top_px": top,
            "bottom_px": bottom,
        }

    valid_x = np.where(valid)[0]
    x0, x1 = int(valid_x.min()), int(valid_x.max())
    full_x = np.arange(x0, x1 + 1)
    interp_widths = np.interp(full_x, valid_x, widths[valid]).astype(np.float32)
    # Light smoothing preserves neck/cap changes but removes single-column noise.
    smooth_widths = smooth_1d(interp_widths, WIDTH_PROFILE_SMOOTH_KSIZE)
    smooth_widths = np.maximum(smooth_widths, 0.0)

    return {
        "rotated_mask": rotated,
        "matrix": matrix,
        "valid_x": full_x.astype(np.int32),
        "widths_px": smooth_widths.astype(np.float32),
        "top_px": top,
        "bottom_px": bottom,
    }


def compute_integral_volume_from_mask(
    mask_roi: np.ndarray,
    axis_angle_deg: float,
    image_shape,
    fov_size_mm: float,
) -> dict[str, Any]:
    """Estimate bottle volume by integrating cylinder slices along the long axis.

    Each column of the rotated silhouette gives a local diameter d(x). The bottle is
    approximated as a stack of thin circular cylinders:

        V = sum(pi * (d_i / 2)^2 * dx)

    where d_i and dx are converted from pixels to mm.
    """
    img_h, img_w = image_shape[:2]
    mm_per_px_x = float(fov_size_mm) / float(img_w)
    mm_per_px_y = float(fov_size_mm) / float(img_h)

    theta = math.radians(float(axis_angle_deg))
    # Physical step along the rotated x axis and physical scale in perpendicular direction.
    axis_step_mm = math.hypot(mm_per_px_x * math.cos(theta), mm_per_px_y * math.sin(theta))
    perp_scale_mm = math.hypot(mm_per_px_x * math.sin(theta), mm_per_px_y * math.cos(theta))

    profile = _width_profile_from_mask(mask_roi, axis_angle_deg)
    widths_px = profile["widths_px"]
    valid_x = profile["valid_x"]
    if len(widths_px) == 0:
        return {
            "volume_l": 0.0,
            "volume_ml": 0.0,
            "length_px_profile": 0.0,
            "length_mm_profile": 0.0,
            "max_width_px_profile": 0.0,
            "max_width_mm_profile": 0.0,
            "mean_width_mm_profile": 0.0,
            "equivalent_diameter_mm": 0.0,
            "width_profile_px": [],
            "width_profile_mm": [],
        }

    widths_mm = widths_px.astype(np.float64) * perp_scale_mm
    slice_areas_mm2 = math.pi * (widths_mm * 0.5) ** 2
    volume_mm3 = float(np.sum(slice_areas_mm2 * axis_step_mm))
    volume_l = volume_mm3 / 1_000_000.0
    length_px = float(len(widths_px))
    length_mm = length_px * axis_step_mm
    max_width_mm = float(np.percentile(widths_mm, 95))
    mean_width_mm = float(np.mean(widths_mm))
    equivalent_diameter_mm = float(2.0 * math.sqrt((volume_mm3 / max(length_mm, 1e-9)) / math.pi)) if length_mm > 0 else 0.0

    # Keep profile compact in output; enough for plotting/debug without huge JSON.
    if len(widths_px) > 160:
        idx = np.linspace(0, len(widths_px) - 1, 160).astype(int)
    else:
        idx = np.arange(len(widths_px))

    return {
        "volume_l": volume_l,
        "volume_ml": volume_l * 1000.0,
        "length_px_profile": length_px,
        "length_mm_profile": length_mm,
        "max_width_px_profile": float(np.percentile(widths_px, 95)),
        "max_width_mm_profile": max_width_mm,
        "mean_width_mm_profile": mean_width_mm,
        "equivalent_diameter_mm": equivalent_diameter_mm,
        "axis_step_mm": axis_step_mm,
        "perp_scale_mm": perp_scale_mm,
        "width_profile_px": np.round(widths_px[idx], 3).tolist(),
        "width_profile_mm": np.round(widths_mm[idx], 3).tolist(),
    }


# -----------------------------------------------------------------------------
# Public API compatible with previous volume.py
# -----------------------------------------------------------------------------


def find_bottle_unified(
    image: np.ndarray,
    bbox_xywh,
    pad: int = 25,
    long_expand: float = 1.0,
    short_expand: float = 1.0,
    debug: bool = False,
    debug_dir: str | None = None,
    external_mask: np.ndarray | None = None,
):
    debug_dir_path = _ensure_debug_dir(debug, debug_dir)
    roi, roi_rect = crop_roi(image, bbox_xywh, pad=pad)
    roi_h, roi_w = roi.shape[:2]
    x1_roi, y1_roi, _, _ = roi_rect

    bx, by, bw, bh = [float(v) for v in bbox_xywh]
    det_center_roi = (bx + bw * 0.5 - x1_roi, by + bh * 0.5 - y1_roi)

    bbox_gate = _bbox_gate(roi.shape, bbox_xywh, roi_rect, expand_ratio=BBOX_SOFT_EXPAND_RATIO)
    feats = _feature_maps(roi, bbox_gate)
    feats_np: dict[str, np.ndarray] = {k: v for k, v in feats.items() if isinstance(v, np.ndarray)}
    bottle_case = str(feats["bottle_case"])

    if debug:
        combined_map = feats_np.get("combined", np.zeros((roi_h, roi_w), dtype=np.uint8))
        lab_dist_map = feats_np.get("lab_dist", np.zeros((roi_h, roi_w), dtype=np.uint8))
        local_var_map = feats_np.get("local_var", np.zeros((roi_h, roi_w), dtype=np.uint8))
        grad_map = feats_np.get("grad", np.zeros((roi_h, roi_w), dtype=np.uint8))
        canny_map = feats_np.get("canny", np.zeros((roi_h, roi_w), dtype=np.uint8))
        original_dbg = image.copy()
        cv2.rectangle(original_dbg, (int(round(bx)), int(round(by))), (int(round(bx + bw)), int(round(by + bh))), (255, 0, 0), 2)
        _write_debug_image(debug_dir_path, "00_original_with_bbox", original_dbg)
        _write_debug_image(debug_dir_path, "01_roi", roi)
        _write_debug_image(debug_dir_path, "02_bbox_gate", bbox_gate)
        _write_debug_image(debug_dir_path, "03_combined_score", _to_color_vis(combined_map))
        _write_debug_image(debug_dir_path, "04_lab_distance", _to_color_vis(lab_dist_map))
        _write_debug_image(debug_dir_path, "05_local_var", _to_color_vis(local_var_map))
        _write_debug_image(debug_dir_path, "06_gradient", _to_color_vis(grad_map))
        _write_debug_image(debug_dir_path, "07_canny", canny_map)

    if external_mask is not None:
        rough_mask = _prepare_external_mask_roi(external_mask, roi_rect, roi.shape)
        rough_mask = cv2.bitwise_and(rough_mask, bbox_gate)
        rough_mask = normalize_component(rough_mask, preferred_center=det_center_roi)
    else:
        rough_mask = _rough_saliency_mask(roi, bbox_gate, feats_np)

    if debug:
        _write_debug_image(debug_dir_path, "08_rough_mask", rough_mask)

    grabcut_mask = _grabcut_from_seed(roi, rough_mask, bbox_gate, feats_np)
    if debug:
        _write_debug_image(debug_dir_path, "09_grabcut_mask", grabcut_mask)

    # Prefer GrabCut in production.
    # The benchmark showed GrabCut wins most often, and visually it is less likely
    # to follow internal bottle ribs/labels than saliency. Saliency is used only
    # when GrabCut is clearly worse or invalid.
    grabcut_clean = _smooth_mask_for_measurement(grabcut_mask)
    grabcut_q = mask_quality(grabcut_clean, preferred_center=det_center_roi)

    saliency_clean = _smooth_mask_for_measurement(rough_mask)
    saliency_q = mask_quality(saliency_clean, preferred_center=det_center_roi)

    if (
        bool(grabcut_q.get("ok", False))
        or float(grabcut_q["score"]) >= float(saliency_q["score"]) - 0.35
    ):
        best_name = "grabcut"
        best_mask = grabcut_clean
        best_q = grabcut_q
    else:
        best_name = "saliency"
        best_mask = saliency_clean
        best_q = saliency_q

    candidate_qualities = {
        "grabcut": grabcut_q,
        "saliency": saliency_q,
    }

    try:
        main_axis_angle_deg = fit_main_axis(best_mask)
    except Exception:
        contours, _ = cv2.findContours(best_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if contours:
            main_axis_angle_deg = rect_long_side_angle_deg(cv2.minAreaRect(max(contours, key=cv2.contourArea)))
        else:
            main_axis_angle_deg = 0.0 if bw >= bh else 90.0

    # If selected mask is geometrically poor, use capsule fallback only for measurement.
    fallback_used = False
    if not bool(best_q.get("ok", False)) or cv2.countNonZero(best_mask) < 80:
        fallback_mask = _fallback_capsule_mask((roi_h, roi_w), det_center_roi, main_axis_angle_deg, bw, bh, rough_mask=best_mask)
        fallback_mask = cv2.bitwise_and(fallback_mask, bbox_gate)
        fallback_mask = normalize_component(fallback_mask, expected_angle_deg=main_axis_angle_deg, preferred_center=det_center_roi)
        fallback_q = mask_quality(fallback_mask, preferred_center=det_center_roi)
        # Use fallback only if it is not obviously worse. This keeps real masks when they are usable.
        candidate_qualities["fallback_capsule"] = fallback_q
        if float(fallback_q["score"]) >= float(best_q["score"]) - 0.25:
            best_name = "fallback_capsule"
            best_mask = fallback_mask
            best_q = fallback_q
            fallback_used = True

    best_mask = _smooth_mask_for_measurement(best_mask)
    best_mask = fill_holes(best_mask)
    best_mask = keep_largest_component(best_mask)

    if debug:
        _write_debug_image(debug_dir_path, "10_final_mask", best_mask)
        _write_debug_image(debug_dir_path, "11_final_overlay_roi", _overlay_mask(roi, best_mask))

    contours, _ = cv2.findContours(best_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise RuntimeError("No final contour found")
    cnt = max(contours, key=cv2.contourArea)
    (cx, cy), (rw, rh), rect_angle = cv2.minAreaRect(cnt)

    # Public output still includes a rotated rectangle, but volume no longer comes from
    # a single average cylinder. It comes from the integrated width profile.
    if rw >= rh:
        rw *= float(long_expand)
        rh *= float(short_expand)
    else:
        rh *= float(long_expand)
        rw *= float(short_expand)

    rect = ((cx, cy), (rw, rh), rect_angle)
    box = cv2.boxPoints(rect)
    x1, y1, _, _ = roi_rect

    cnt_global = cnt.reshape(-1, 2).astype(np.float32)
    cnt_global[:, 0] += x1
    cnt_global[:, 1] += y1

    box_global = box.astype(np.float32)
    box_global[:, 0] += x1
    box_global[:, 1] += y1
    rect_global = ((cx + x1, cy + y1), (rw, rh), rect_angle)

    if debug:
        final_overlay = image.copy()
        cv2.drawContours(final_overlay, [cnt_global.astype(np.int32).reshape(-1, 1, 2)], -1, (0, 255, 255), 2)
        cv2.polylines(final_overlay, [box_global.astype(np.int32)], True, (0, 255, 0), 2)
        _write_debug_image(debug_dir_path, "12_final_contour_on_original", final_overlay)

    return {
        "method": best_name if not fallback_used else "fallback_capsule",
        "mask_roi": best_mask,
        "contour_global": cnt_global,
        "rotated_box_global": box_global,
        "rect_global": rect_global,
        "roi_rect": roi_rect,
        "main_axis_angle_deg": float(main_axis_angle_deg),
        "bottle_case": bottle_case,
        "quality": best_q,
        "candidate_qualities": candidate_qualities,
        "debug_dir": str(debug_dir_path) if debug_dir_path is not None else None,
    }


def build_metric_payload(
    result: dict[str, Any],
    image_shape,
    camera_height_mm: float,
    fov_size_mm: float,
):
    height, width = image_shape[:2]
    mm_per_px_x = float(fov_size_mm) / float(width)
    mm_per_px_y = float(fov_size_mm) / float(height)
    mm_per_px_avg = (mm_per_px_x + mm_per_px_y) / 2.0

    rect_center_px = result["rect_global"][0]
    rect_size_px = result["rect_global"][1]
    rect_angle_deg = float(result["rect_global"][2])

    long_side_px = max(float(rect_size_px[0]), float(rect_size_px[1]))
    short_side_px = min(float(rect_size_px[0]), float(rect_size_px[1]))
    long_side_mm = long_side_px * mm_per_px_avg
    short_side_mm = short_side_px * mm_per_px_avg

    rect_center_mm = (
        float(rect_center_px[0]) * mm_per_px_x,
        float(rect_center_px[1]) * mm_per_px_y,
    )

    rotated_bbox_points_px = result["rotated_box_global"]
    rotated_bbox_points_mm = [
        [float(pt[0]) * mm_per_px_x, float(pt[1]) * mm_per_px_y]
        for pt in rotated_bbox_points_px
    ]
    contour_points_px = result["contour_global"]
    angle_long_side_deg = rect_long_side_angle_deg(result["rect_global"])

    volume_profile = compute_integral_volume_from_mask(
        mask_roi=result["mask_roi"],
        axis_angle_deg=float(result["main_axis_angle_deg"]),
        image_shape=image_shape,
        fov_size_mm=fov_size_mm,
    )

    return {
        "selected_method": result["method"],
        "camera_height_mm": round(float(camera_height_mm), 3),
        "fov_size_mm": round(float(fov_size_mm), 3),
        "fov_width_mm": round(float(fov_size_mm), 3),
        "fov_height_mm": round(float(fov_size_mm), 3),
        "image_width_px": width,
        "image_height_px": height,
        "mm_per_px_x": round(float(mm_per_px_x), 6),
        "mm_per_px_y": round(float(mm_per_px_y), 6),
        "mm_per_px_avg": round(float(mm_per_px_avg), 6),
        "rotated_bbox_points_px": np.round(rotated_bbox_points_px, 2).tolist(),
        "rotated_bbox_points_mm": np.round(rotated_bbox_points_mm, 2).tolist(),
        "contour_points_px": np.round(contour_points_px, 2).tolist(),
        "rect_center_px": np.round(rect_center_px, 2).tolist(),
        "rect_center_mm": np.round(rect_center_mm, 2).tolist(),
        "rect_size_px": np.round(rect_size_px, 2).tolist(),
        "rect_size_mm_estimated": np.round(
            [float(rect_size_px[0]) * mm_per_px_avg, float(rect_size_px[1]) * mm_per_px_avg],
            2,
        ).tolist(),
        "long_side_px": round(float(long_side_px), 2),
        "short_side_px": round(float(short_side_px), 2),
        "long_side_mm": round(float(long_side_mm), 2),
        "short_side_mm": round(float(short_side_mm), 2),
        "rect_angle_deg_raw": round(float(rect_angle_deg), 2),
        "angle_long_side_deg": round(float(angle_long_side_deg), 2),
        "main_axis_angle_deg": round(float(result["main_axis_angle_deg"]), 2),
        "roi_rect": result["roi_rect"],
        "integral_volume_profile": {
            key: (round(float(value), 6) if isinstance(value, (float, int, np.floating, np.integer)) else value)
            for key, value in volume_profile.items()
        },
    }


def compute_bottle_volumes(width_mm: float, length_mm: float, scale_factor: float = 0.7):
    """Legacy cylinder formula kept for backward compatibility.

    estimate_bottle_metrics uses integrated silhouette volume for final output.
    This helper remains available for existing imports/tests and returns
    (raw_volume_liters, scaled_volume_liters).
    """
    volume = (((width_mm / 2.0) ** 2) * math.pi * length_mm) / 1_000_000.0
    scaled_volume = volume * float(scale_factor)
    return volume, scaled_volume


def estimate_bottle_metrics(
    image_bgr: np.ndarray,
    bbox_xywh,
    camera_height_mm: float,
    fov_size_mm: float,
    big_volume_threshold: float | None = None,
    small_volume_threshold: float | None = None,
    medium_volume_threshold: float | None = None,
    pad: int = 25,
    long_expand: float = 1.0,
    short_expand: float = 1.0,
    debug: bool = False,
    debug_dir: str | None = None,
    external_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    result = find_bottle_unified(
        image=image_bgr,
        bbox_xywh=bbox_xywh,
        pad=pad,
        long_expand=long_expand,
        short_expand=short_expand,
        debug=debug,
        debug_dir=debug_dir,
        external_mask=external_mask,
    )
    payload = build_metric_payload(
        result=result,
        image_shape=image_bgr.shape,
        camera_height_mm=camera_height_mm,
        fov_size_mm=fov_size_mm,
    )

    profile = payload["integral_volume_profile"]
    raw_volume_l = float(profile["volume_l"])

    width_mm = float(profile["max_width_mm_profile"])
    length_mm = float(profile["length_mm_profile"])

    medium_thr = medium_volume_threshold
    if medium_thr is None:
        medium_thr = big_volume_threshold if big_volume_threshold is not None else 1.25
    small_thr = small_volume_threshold
    if small_thr is None:
        small_thr = float(medium_thr) * 0.6

    small_thr = float(small_thr)
    medium_thr = float(medium_thr)
    if medium_thr < small_thr:
        small_thr, medium_thr = medium_thr, small_thr

    if raw_volume_l < small_thr:
        volume_size_label = "small"
    elif raw_volume_l < medium_thr:
        volume_size_label = "medium"
    else:
        volume_size_label = "big"

    return {
        **payload,
        "width_mm": round(width_mm, 2),
        "length_mm": round(length_mm, 2),
        # Same output key as before, but now this is integrated silhouette volume in liters.
        "volume": round(float(raw_volume_l), 4),
        "volume_ml": round(float(raw_volume_l * 1000.0), 2),
        "volume_small_threshold": round(float(small_thr), 2),
        "volume_medium_threshold": round(float(medium_thr), 2),
        "volume_big_threshold": round(float(medium_thr), 2),
        "volume_size_label": volume_size_label,
        "bbox_xywh": [round(float(value), 2) for value in bbox_xywh],
        "bottle_case": result.get("bottle_case"),
        "quality": result.get("quality"),
        "candidate_qualities": result.get("candidate_qualities"),
        "debug_dir": result.get("debug_dir"),
        "max_width_mm": round(float(profile["max_width_mm_profile"]), 2),
        "mean_width_mm": round(float(profile["mean_width_mm_profile"]), 2),
        "equivalent_diameter_mm": round(float(profile["equivalent_diameter_mm"]), 2),
    }
