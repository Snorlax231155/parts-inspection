"""I/O utilities and stencil mask artifact filtering for CAD-to-Real inspection."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class PartSpec:
    """Metadata and cleaned CAD mask for a single part listed in the JSON BOM."""

    stencil_value: int
    name: str
    node_id: int
    visible: bool
    raw_pixel_count: int
    clean_pixel_count: int
    bbox: Optional[Tuple[int, int, int, int]]  # (x, y, w, h) in CAD coordinates


def load_part_metadata(json_path: str | Path) -> List[dict]:
    """Load the part-to-stencil mapping list from a CAD metadata JSON file."""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        for val in data.values():
            if isinstance(val, list):
                return val
    if isinstance(data, list):
        return data
    raise ValueError(f"Unsupported JSON schema in {json_path}")


def load_stencil_mask(mask_path: str | Path) -> np.ndarray:
    """Load a CAD stencil mask as a single-channel uint8/uint16 array of stencil IDs."""
    raw = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(f"Could not read stencil mask: {mask_path}")
    if raw.ndim == 2:
        return raw
    # In VizExperts/Unreal-style BMP stencil masks, StencilValue is stored in the Red channel (idx 2 in BGR).
    if raw[:, :, 0].max() == 0 and raw[:, :, 1].max() == 0:
        return raw[:, :, 2]
    if np.array_equal(raw[:, :, 0], raw[:, :, 2]):
        return raw[:, :, 2]
    return raw[:, :, 2]


def load_bgr_image(image_path: str | Path) -> np.ndarray:
    """Load an image as 3-channel BGR uint8, compositing alpha over black if RGBA."""
    img = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        alpha = img[:, :, 3:4].astype(np.float32) / 255.0
        bgr = img[:, :, :3].astype(np.float32)
        # Preserve original RGB where alpha > 0; composite semi-transparent edges over black.
        if (img[:, :, 3] < 255).any():
            return np.clip(bgr * alpha, 0, 255).astype(np.uint8)
        return img[:, :, :3].copy()
    return img[:, :, :3].copy()


def extract_clean_parts(
    mask: np.ndarray,
    metadata: List[dict],
    min_eroded_area: int = 50,
    min_component_area: int = 150,
    min_component_eroded: int = 25,
) -> Tuple[List[PartSpec], Dict[int, np.ndarray]]:
    """Filter out stencil anti-aliasing boundary slivers and identify truly visible CAD parts.

    3D renderers that apply MSAA/bilinear filtering when exporting stencil BMPs produce
    1-pixel-wide intermediate stencil IDs along object borders. Morphological erosion with
    constant zero padding separates genuine 2D part projections from 1px edge bleed.
    """
    kernel3 = np.ones((3, 3), np.uint8)
    parts: List[PartSpec] = []
    clean_masks: Dict[int, np.ndarray] = {}

    for entry in metadata:
        sv = int(entry["StencilValue"])
        name = str(entry["Name"])
        node_id = int(entry.get("NodeId", 0))

        raw_m = (mask == sv).astype(np.uint8)
        raw_count = int(raw_m.sum())
        if raw_count == 0:
            parts.append(PartSpec(sv, name, node_id, False, 0, 0, None))
            continue

        eroded = cv2.erode(raw_m, kernel3, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        if int(eroded.sum()) < min_eroded_area:
            parts.append(PartSpec(sv, name, node_id, False, raw_count, 0, None))
            continue

        num_cc, labels, stats, _ = cv2.connectedComponentsWithStats(raw_m)
        clean_m = np.zeros_like(raw_m)
        for idx in range(1, num_cc):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            if area < min_component_area:
                continue
            x, y, w, h = (
                int(stats[idx, cv2.CC_STAT_LEFT]),
                int(stats[idx, cv2.CC_STAT_TOP]),
                int(stats[idx, cv2.CC_STAT_WIDTH]),
                int(stats[idx, cv2.CC_STAT_HEIGHT]),
            )
            # Pad by 1px zero border before eroding so bounding-box edges aren't padded with 1s.
            sub = np.pad((labels[y : y + h, x : x + w] == idx).astype(np.uint8), 1, mode="constant")
            sub_ero = cv2.erode(sub, kernel3, borderType=cv2.BORDER_CONSTANT, borderValue=0)
            if int(sub_ero.sum()) >= min_component_eroded:
                clean_m[labels == idx] = 1

        clean_count = int(clean_m.sum())
        if clean_count == 0:
            parts.append(PartSpec(sv, name, node_id, False, raw_count, 0, None))
            continue

        ys, xs = np.where(clean_m > 0)
        bbox = (int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
        parts.append(PartSpec(sv, name, node_id, True, raw_count, clean_count, bbox))
        clean_masks[sv] = clean_m

    return parts, clean_masks
