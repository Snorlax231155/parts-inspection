"""Part-level presence/absence verification using oriented-gradient template matching."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .io_utils import PartSpec


@dataclass(frozen=True)
class DetectorConfig:
    """Thresholds and hyperparameters for CAD-to-Real part presence verification."""

    large_part_dim: int = 600
    search_radius_small: int = 30
    search_radius_large: int = 8
    small_score_threshold: float = 0.368
    small_cos_threshold: float = 0.415
    large_boundary_cov_threshold: float = 0.45
    large_score_threshold: float = 0.35
    max_flat_paint_ratio: float = 0.88
    displacement_prior_weight: float = 0.0008


@dataclass(frozen=True)
class PartResult:
    """Inspection result for a single CAD part."""

    stencil_value: int
    name: str
    node_id: int
    status: str  # "PRESENT", "ABSENT", or "OCCLUDED"
    visible_in_cad: bool
    confidence: float
    combined_score: float
    cosine_similarity: float
    edge_recall: float
    boundary_coverage: float
    flat_ratio: float
    shift_dx: int
    shift_dy: int
    shift_px: float
    cad_bbox: Optional[Tuple[int, int, int, int]]
    real_bbox: Optional[Tuple[int, int, int, int]]

    def to_dict(self) -> dict:
        return asdict(self)


def _oriented_gradient_features(
    gx: np.ndarray,
    gy: np.ndarray,
    scale_ref: float,
) -> np.ndarray:
    """Compute polarity-invariant 3-channel oriented gradient representation.

    Using double-angle representation [w, w*cos(2θ), w*sin(2θ)] makes the dot product
    between CAD and Real gradients equal to w_fg * w_bg * (1 + cos(2*(θ_fg - θ_bg))),
    which is invariant to contrast polarity reversals (dark-on-light vs light-on-dark)
    while strictly rewarding matching edge orientations.
    """
    mag = np.sqrt(gx * gx + gy * gy) + 1e-6
    weight = np.tanh((mag / (scale_ref + 1e-6)) ** 1.3)
    nx = gx / mag
    ny = gy / mag
    cos2 = nx * nx - ny * ny
    sin2 = 2.0 * nx * ny
    return np.stack([weight, weight * cos2, weight * sin2], axis=-1).astype(np.float32)


def _score_to_confidence(score: float, threshold: float, present: bool) -> float:
    """Map raw detection score relative to decision threshold onto [0.5, 0.99]."""
    margin = (score - threshold) if present else (threshold - score)
    prob = 1.0 / (1.0 + np.exp(-14.0 * margin))
    return float(np.clip(0.5 + 0.5 * (prob - 0.5) * 2.0 if present else prob, 0.01, 0.99))


def detect_parts_presence(
    parts: List[PartSpec],
    clean_masks_cad: Dict[int, np.ndarray],
    fg_warped: np.ndarray,
    bg_bgr: np.ndarray,
    homography: np.ndarray,
    config: DetectorConfig | None = None,
) -> Tuple[List[PartResult], Dict[int, np.ndarray]]:
    """Evaluate every part from the CAD BOM against the aligned real photograph."""
    cfg = config or DetectorConfig()
    h, w = bg_bgr.shape[:2]

    # Warp each cleaned part mask onto the Real coordinate frame.
    warped_clean_masks: Dict[int, np.ndarray] = {}
    composite_mask = np.zeros((h, w), dtype=np.int32)
    for spec in parts:
        if not spec.visible or spec.stencil_value not in clean_masks_cad:
            continue
        m_w = cv2.warpPerspective(
            clean_masks_cad[spec.stencil_value],
            homography,
            (w, h),
            flags=cv2.INTER_NEAREST,
        )
        if int(m_w.sum()) < 50:
            continue
        warped_clean_masks[spec.stencil_value] = m_w
        composite_mask[m_w > 0] = spec.stencil_value

    # Compute smoothed grayscale gradients for CAD (warped) and Real.
    fg_gray = cv2.GaussianBlur(cv2.cvtColor(fg_warped, cv2.COLOR_BGR2GRAY).astype(np.float32), (5, 5), 1.0)
    bg_gray = cv2.GaussianBlur(cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32), (5, 5), 1.0)
    fg_gx = cv2.Sobel(fg_gray, cv2.CV_32F, 1, 0, ksize=3)
    fg_gy = cv2.Sobel(fg_gray, cv2.CV_32F, 0, 1, ksize=3)
    bg_gx = cv2.Sobel(bg_gray, cv2.CV_32F, 1, 0, ksize=3)
    bg_gy = cv2.Sobel(bg_gray, cv2.CV_32F, 0, 1, ksize=3)
    fg_g = np.sqrt(fg_gx * fg_gx + fg_gy * fg_gy)
    bg_g = np.sqrt(bg_gx * bg_gx + bg_gy * bg_gy)

    # Assembly-level boundary gradient reference scales.
    comp_u16 = composite_mask.astype(np.uint16)
    m_grad = cv2.morphologyEx(comp_u16, cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8)) > 0
    if m_grad.any():
        ref_bg_edge = max(float(np.percentile(cv2.dilate(bg_g, np.ones((5, 5)))[m_grad], 50)), 25.0)
        ref_fg_edge = max(float(np.percentile(fg_g[m_grad], 50)), 10.0)
    else:
        ref_bg_edge, ref_fg_edge = 35.0, 20.0

    # Pixel-level flat-paint indicator (synthetic brush/fill edits lack natural sensor noise).
    bg_raw_g = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2GRAY).astype(np.int16)
    dx_raw = np.abs(np.diff(bg_raw_g, axis=1, prepend=bg_raw_g[:, :1]))
    dy_raw = np.abs(np.diff(bg_raw_g, axis=0, prepend=bg_raw_g[:1, :]))
    is_flat_px = ((dx_raw <= 1) & (dy_raw <= 1)).astype(np.float32)

    bg_strong_dil = cv2.dilate(bg_g, np.ones((11, 11))) > 0.45 * ref_bg_edge
    area_map = {sv: int(m.sum()) for sv, m in warped_clean_masks.items()}

    results: List[PartResult] = []
    for spec in parts:
        sv = spec.stencil_value
        if sv not in warped_clean_masks:
            results.append(
                PartResult(
                    stencil_value=sv,
                    name=spec.name,
                    node_id=spec.node_id,
                    status="OCCLUDED",
                    visible_in_cad=False,
                    confidence=1.0,
                    combined_score=0.0,
                    cosine_similarity=0.0,
                    edge_recall=0.0,
                    boundary_coverage=0.0,
                    flat_ratio=0.0,
                    shift_dx=0,
                    shift_dy=0,
                    shift_px=0.0,
                    cad_bbox=spec.bbox,
                    real_bbox=None,
                )
            )
            continue

        cm = warped_clean_masks[sv]
        ys, xs = np.where(cm > 0)
        y0, y1_m = int(ys.min()), int(ys.max()) + 1
        x0, x1_m = int(xs.min()), int(xs.max()) + 1
        part_w, part_h = x1_m - x0, y1_m - y0
        is_large = max(part_w, part_h) > cfg.large_part_dim

        # Exclude smaller occluding foreground parts (e.g., bolt head on top of washer).
        my_area = area_map[sv]
        smaller_mask = np.zeros((h, w), dtype=np.uint8)
        for other_sv, other_m in warped_clean_masks.items():
            if other_sv != sv and area_map[other_sv] < my_area * 0.8:
                smaller_mask |= other_m

        support_mask = cv2.dilate(cm, np.ones((7, 7), np.uint8)) & (
            ~cv2.dilate(smaller_mask, np.ones((7, 7), np.uint8))
        )
        pure_int = cv2.erode(cm, np.ones((5, 5), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0) & (
            ~cv2.dilate(smaller_mask, np.ones((5, 5), np.uint8))
        )

        # Boundary band coverage (key indicator for large plates/housings).
        band = (
            cv2.dilate(cm, np.ones((7, 7), np.uint8))
            - cv2.erode(cm, np.ones((7, 7), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
        ) > 0
        boundary_cov = float(bg_strong_dil[band].mean()) if band.any() else 0.0

        rad = cfg.search_radius_large if is_large else cfg.search_radius_small
        wy1, wy2 = max(0, y0 - rad), min(h, y1_m + rad)
        wx1, wx2 = max(0, x0 - rad), min(w, x1_m + rad)

        tm_mask = support_mask[y0:y1_m, x0:x1_m].astype(np.float32)
        if tm_mask.sum() < 50:
            tm_mask = cm[y0:y1_m, x0:x1_m].astype(np.float32)

        f_fg = (
            _oriented_gradient_features(fg_gx[y0:y1_m, x0:x1_m], fg_gy[y0:y1_m, x0:x1_m], ref_fg_edge)
            * tm_mask[:, :, None]
        )
        f_bg = _oriented_gradient_features(bg_gx[wy1:wy2, wx1:wx2], bg_gy[wy1:wy2, wx1:wx2], ref_bg_edge)
        f_bg_blur = cv2.GaussianBlur(f_bg, (5, 5), 1.3)

        resp = None
        for ch in range(3):
            r = cv2.matchTemplate(f_bg_blur[:, :, ch], f_fg[:, :, ch], cv2.TM_CCORR)
            resp = r if resp is None else (resp + r)

        fg_energy = float((f_fg[:, :, 0] ** 2).sum())
        bg_energy = cv2.matchTemplate(f_bg_blur[:, :, 0] ** 2, tm_mask, cv2.TM_CCORR)
        cos_map = resp / (np.sqrt(2.0 * fg_energy * bg_energy) + 1e-6)
        rec_map = resp / (2.0 * fg_energy + 1e-6)
        comb_map = 0.45 * cos_map + 0.55 * np.minimum(rec_map, 1.0)

        yc0, xc0 = y0 - wy1, x0 - wx1
        yy, xx = np.ogrid[: comb_map.shape[0], : comb_map.shape[1]]
        dist_map = np.sqrt((yy - yc0) ** 2 + (xx - xc0) ** 2)
        reg_map = comb_map - cfg.displacement_prior_weight * dist_map
        iy, ix = np.unravel_index(np.argmax(reg_map), reg_map.shape)

        best_score = float(comb_map[iy, ix])
        best_cos = float(cos_map[iy, ix])
        best_rec = float(rec_map[iy, ix])
        dx, dy = int(ix - xc0), int(iy - yc0)
        shift_px = float(np.hypot(dx, dy))

        by1, bx1 = wy1 + iy, wx1 + ix
        pi_mask = pure_int[y0:y1_m, x0:x1_m] > 0
        if pi_mask.any():
            sub_flat = is_flat_px[by1 : by1 + part_h, bx1 : bx1 + part_w]
            flat_ratio = float(sub_flat[pi_mask].mean())
        else:
            flat_ratio = 0.0

        if is_large:
            present = (
                boundary_cov >= cfg.large_boundary_cov_threshold
                and best_score >= cfg.large_score_threshold
            )
            conf = _score_to_confidence(boundary_cov, cfg.large_boundary_cov_threshold, present)
        else:
            present = (
                best_score >= cfg.small_score_threshold
                and best_cos >= cfg.small_cos_threshold
                and flat_ratio < cfg.max_flat_paint_ratio
            )
            conf = _score_to_confidence(best_score, cfg.small_score_threshold, present)

        real_bbox = (x0 + dx, y0 + dy, part_w, part_h)
        results.append(
            PartResult(
                stencil_value=sv,
                name=spec.name,
                node_id=spec.node_id,
                status="PRESENT" if present else "ABSENT",
                visible_in_cad=True,
                confidence=round(conf, 4),
                combined_score=round(best_score, 4),
                cosine_similarity=round(best_cos, 4),
                edge_recall=round(best_rec, 4),
                boundary_coverage=round(boundary_cov, 4),
                flat_ratio=round(flat_ratio, 4),
                shift_dx=dx,
                shift_dy=dy,
                shift_px=round(shift_px, 2),
                cad_bbox=spec.bbox,
                real_bbox=real_bbox,
            )
        )

    return results, warped_clean_masks
