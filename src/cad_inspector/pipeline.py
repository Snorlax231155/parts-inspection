"""End-to-end CAD-to-Real part presence inspection pipeline."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional

from .alignment import align_cad_to_real
from .detector import DetectorConfig, PartResult, detect_parts_presence
from .io_utils import extract_clean_parts, load_bgr_image, load_part_metadata, load_stencil_mask
from .visualizer import render_inspection_dashboard


@dataclass(frozen=True)
class InspectionConfig:
    """Configuration for the complete CAD-to-Real inspection pipeline."""

    min_eroded_area: int = 50
    min_component_area: int = 150
    min_component_eroded: int = 25
    max_align_dim: int = 1024
    detector: DetectorConfig = DetectorConfig()


@dataclass
class InspectionReport:
    """Structured inspection outcome for a single CAD + Real image pair."""

    sample_name: str
    cad_image: str
    real_image: str
    mask_image: str
    metadata_json: str
    ecc_correlation: float
    total_bom_parts: int
    visible_parts_count: int
    present_parts_count: int
    absent_parts_count: int
    occluded_parts_count: int
    present_parts: List[str]
    absent_parts: List[str]
    occluded_parts: List[str]
    parts: List[PartResult]
    dashboard_path: Optional[str] = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["parts"] = [p.to_dict() for p in self.parts]
        return d

    def save_json(self, json_out: str | Path) -> Path:
        out = Path(json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
        return out


def inspect_sample(
    cad_path: str | Path,
    real_path: str | Path,
    mask_path: str | Path,
    json_path: str | Path,
    sample_name: str | None = None,
    output_image_path: str | Path | None = None,
    output_json_path: str | Path | None = None,
    config: InspectionConfig | None = None,
) -> InspectionReport:
    """Run full CAD-to-Real inspection on a single sample pair."""
    cfg = config or InspectionConfig()
    cad_p, real_p, mask_p, json_p = Path(cad_path), Path(real_path), Path(mask_path), Path(json_path)
    title = sample_name or f"{real_p.parent.name}/{real_p.name}"

    fg_bgr = load_bgr_image(cad_p)
    bg_bgr = load_bgr_image(real_p)
    mask = load_stencil_mask(mask_p)
    metadata = load_part_metadata(json_p)

    part_specs, clean_masks_cad = extract_clean_parts(
        mask,
        metadata,
        min_eroded_area=cfg.min_eroded_area,
        min_component_area=cfg.min_component_area,
        min_component_eroded=cfg.min_component_eroded,
    )

    align_res = align_cad_to_real(fg_bgr, bg_bgr, mask, max_work_dim=cfg.max_align_dim)

    part_results, warped_masks = detect_parts_presence(
        parts=part_specs,
        clean_masks_cad=clean_masks_cad,
        fg_warped=align_res.fg_warped,
        bg_bgr=bg_bgr,
        homography=align_res.homography,
        config=cfg.detector,
    )

    present = [r.name for r in part_results if r.status == "PRESENT"]
    absent = [r.name for r in part_results if r.status == "ABSENT"]
    occluded = [r.name for r in part_results if r.status == "OCCLUDED"]

    dash_str: Optional[str] = None
    if output_image_path is not None:
        rendered = render_inspection_dashboard(
            sample_title=title,
            fg_bgr=fg_bgr,
            bg_bgr=bg_bgr,
            cad_masks=clean_masks_cad,
            warped_masks=warped_masks,
            results=part_results,
            ecc_correlation=align_res.ecc_correlation,
            output_path=output_image_path,
        )
        dash_str = str(rendered)

    report = InspectionReport(
        sample_name=title,
        cad_image=str(cad_p),
        real_image=str(real_p),
        mask_image=str(mask_p),
        metadata_json=str(json_p),
        ecc_correlation=round(align_res.ecc_correlation, 4),
        total_bom_parts=len(part_results),
        visible_parts_count=len(present) + len(absent),
        present_parts_count=len(present),
        absent_parts_count=len(absent),
        occluded_parts_count=len(occluded),
        present_parts=present,
        absent_parts=absent,
        occluded_parts=occluded,
        parts=part_results,
        dashboard_path=dash_str,
    )

    if output_json_path is not None:
        report.save_json(output_json_path)

    return report
