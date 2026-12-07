#!/usr/bin/env python3
"""CLI runner for CAD-to-Real assembly part presence inspection."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from cad_inspector.pipeline import inspect_sample


def discover_default_cases(data_root: Path) -> List[Tuple[str, Path, Path, Path, Path]]:
    """Discover TestCase1 (4 real images) and TestCase2 in the assignment dataset."""
    cases: List[Tuple[str, Path, Path, Path, Path]] = []

    tc1_bgs = [
        ("TestCase1_BG_00", "BG_00.png"),
        ("TestCase1_TestImage1", "BG_00_TestImage.png"),
        ("TestCase1_TestImage2", "BG_00_TestImage2.png"),
        ("TestCase1_TestImage3", "BG_00_TestImage3.png"),
    ]
    for label, bg_name in tc1_bgs:
        bg_path = data_root / bg_name
        if bg_path.exists():
            cases.append((
                label,
                data_root / "FG_00.png",
                bg_path,
                data_root / "Mask_00_00.bmp",
                data_root / "0000.json",
            ))

    tc2_dir = data_root / "TestCase2"
    if (tc2_dir / "BG_00.png").exists():
        cases.append((
            "TestCase2_BG_00",
            tc2_dir / "FG_00.png",
            tc2_dir / "BG_00.png",
            tc2_dir / "Mask_00_00.bmp",
            tc2_dir / "0000.json",
        ))
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description="CAD-to-Real Assembly Part Presence Inspector")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "AI_sample_CAD")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--cad", type=Path, help="Path to single CAD image (FG_00.png)")
    parser.add_argument("--real", type=Path, help="Path to single Real image (BG_00.png)")
    parser.add_argument("--mask", type=Path, help="Path to CAD stencil mask (Mask_00_00.bmp)")
    parser.add_argument("--json", type=Path, help="Path to part-to-stencil JSON (0000.json)")
    parser.add_argument("--name", type=str, default=None, help="Sample display name")
    args = parser.parse_args()

    if args.cad or args.real or args.mask or args.json:
        if not all([args.cad, args.real, args.mask, args.json]):
            parser.error("--cad, --real, --mask, and --json must all be provided for single-sample mode.")
        name = args.name or args.real.stem
        report = inspect_sample(
            cad_path=args.cad,
            real_path=args.real,
            mask_path=args.mask,
            json_path=args.json,
            sample_name=name,
            output_image_path=args.out_dir / f"{name}_dashboard.png",
            output_json_path=args.out_dir / f"{name}_report.json",
        )
        print(f"[{report.sample_name}] Present: {report.present_parts_count}/{report.visible_parts_count} | Absent: {report.absent_parts}")
        return

    cases = discover_default_cases(args.data_root)
    if not cases:
        raise FileNotFoundError(f"No sample cases found under {args.data_root}")

    for label, cad_p, real_p, mask_p, json_p in cases:
        report = inspect_sample(
            cad_path=cad_p,
            real_path=real_p,
            mask_path=mask_p,
            json_path=json_p,
            sample_name=label,
            output_image_path=args.out_dir / f"{label}_dashboard.png",
            output_json_path=args.out_dir / f"{label}_report.json",
        )
        absent_str = ", ".join(report.absent_parts) if report.absent_parts else "None"
        print(
            f"[{label}] ECC={report.ecc_correlation:.3f} | "
            f"Present={report.present_parts_count}/{report.visible_parts_count} | "
            f"Absent={report.absent_parts_count} ({absent_str}) | "
            f"Occluded={report.occluded_parts_count}"
        )


if __name__ == "__main__":
    main()
