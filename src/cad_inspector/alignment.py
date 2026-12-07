"""Cross-domain CAD-to-Real geometric alignment via gradient-based ECC homography."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class AlignmentResult:
    """Result of registering the CAD render onto the real photograph."""

    homography: np.ndarray  # 3x3 float32 matrix mapping CAD (FG) coords -> Real (BG) coords
    ecc_correlation: float
    fg_warped: np.ndarray
    mask_warped: np.ndarray


def _normalized_gradient_magnitude(bgr: np.ndarray) -> np.ndarray:
    """Compute contrast-normalized Sobel gradient magnitude invariant to lighting/color shifts."""
    gray = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (5, 5), 1.2)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    scale = float(np.percentile(mag, 98)) + 1e-6
    return np.clip(mag / scale, 0.0, 1.0).astype(np.float32)


def _coarse_translation_init(
    bg_grad: np.ndarray,
    fg_grad_masked: np.ndarray,
    fg_mask_dil: np.ndarray,
) -> Tuple[float, float]:
    """Estimate initial (dx, dy) via normalized gradient cross-correlation if needed."""
    ys, xs = np.where(fg_mask_dil > 0)
    if len(ys) == 0:
        return 0.0, 0.0
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    tmpl = fg_grad_masked[y0:y1, x0:x1]
    if tmpl.shape[0] >= bg_grad.shape[0] or tmpl.shape[1] >= bg_grad.shape[1]:
        return 0.0, 0.0
    res = cv2.matchTemplate(bg_grad, tmpl, cv2.TM_CCOEFF_NORMED)
    _, _, _, max_loc = cv2.minMaxLoc(res)
    return float(max_loc[0] - x0), float(max_loc[1] - y0)


def align_cad_to_real(
    fg_bgr: np.ndarray,
    bg_bgr: np.ndarray,
    mask: np.ndarray,
    max_work_dim: int = 1024,
    max_iters: int = 300,
) -> AlignmentResult:
    """Align CAD image and stencil mask onto the real camera image via gradient ECC homography.

    Raw RGB feature matchers (SIFT/ORB) struggle across synthetic CAD renders and real photos
    because material reflectance, paint color, and lighting differ drastically. Edge/gradient
    magnitudes are largely domain-invariant, enabling sub-few-pixel homography estimation.
    """
    h_fg, w_fg = fg_bgr.shape[:2]
    h_bg, w_bg = bg_bgr.shape[:2]
    scale = min(1.0, max_work_dim / float(max(h_fg, w_fg, h_bg, w_bg)))

    fg_s = cv2.resize(fg_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    bg_s = cv2.resize(bg_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    m_s = cv2.resize((mask > 0).astype(np.uint8), None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)

    m_dil = cv2.dilate(m_s, np.ones((7, 7), np.uint8))
    fg_grad = _normalized_gradient_magnitude(fg_s) * m_dil
    bg_grad = _normalized_gradient_magnitude(bg_s)

    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, max_iters, 1e-6)
    warp_homog = np.eye(3, 3, dtype=np.float32)

    # Try direct Homography ECC first; if it fails (large shift), initialize via template translation.
    try:
        ecc_cc, warp_out = cv2.findTransformECC(
            bg_grad, fg_grad, warp_homog, cv2.MOTION_HOMOGRAPHY, criteria, inputMask=m_dil * 255
        )
    except cv2.error:
        dx, dy = _coarse_translation_init(bg_grad, fg_grad, m_dil)
        # Note: ECC maps template (bg) -> input (fg), so initial inverse shift is (-dx, -dy).
        warp_affine = np.array([[1.0, 0.0, -dx], [0.0, 1.0, -dy]], dtype=np.float32)
        try:
            _, warp_affine = cv2.findTransformECC(
                bg_grad, fg_grad, warp_affine, cv2.MOTION_AFFINE, criteria, inputMask=m_dil * 255
            )
            warp_homog[:2, :] = warp_affine
        except cv2.error:
            warp_homog[0, 2] = -dx
            warp_homog[1, 2] = -dy
        try:
            ecc_cc, warp_out = cv2.findTransformECC(
                bg_grad, fg_grad, warp_homog, cv2.MOTION_HOMOGRAPHY, criteria, inputMask=m_dil * 255
            )
        except cv2.error:
            warp_out = warp_homog
            ecc_cc = 0.0

    # Convert scaled ECC warp (BG_s -> FG_s) back to full-resolution FG -> BG homography.
    s_mat = np.diag([scale, scale, 1.0]).astype(np.float64)
    s_inv = np.diag([1.0 / scale, 1.0 / scale, 1.0]).astype(np.float64)
    h_bg_to_fg = s_inv @ warp_out.astype(np.float64) @ s_mat
    h_fg_to_bg = np.linalg.inv(h_bg_to_fg).astype(np.float32)

    fg_warped = cv2.warpPerspective(fg_bgr, h_fg_to_bg, (w_bg, h_bg), flags=cv2.INTER_LINEAR)
    mask_warped = cv2.warpPerspective(mask, h_fg_to_bg, (w_bg, h_bg), flags=cv2.INTER_NEAREST)

    return AlignmentResult(
        homography=h_fg_to_bg,
        ecc_correlation=float(ecc_cc),
        fg_warped=fg_warped,
        mask_warped=mask_warped,
    )
