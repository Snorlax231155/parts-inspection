#!/usr/bin/env python3
"""Generate inspection outputs, README showcase PNGs, and animated demo GIF."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cad_inspector.pipeline import inspect_sample
from cad_inspector.visualizer import build_demo_gif
from run_inspection import discover_default_cases


def main() -> None:
    data_root = ROOT / "data" / "AI_sample_CAD"
    out_dir = ROOT / "outputs"
    assets_dir = ROOT / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    cases = discover_default_cases(data_root)
    dashboards = []
    for label, cad_p, real_p, mask_p, json_p in cases:
        dash_path = out_dir / f"{label}_dashboard.png"
        json_path = out_dir / f"{label}_report.json"
        report = inspect_sample(
            cad_path=cad_p,
            real_path=real_p,
            mask_path=mask_p,
            json_path=json_p,
            sample_name=label,
            output_image_path=dash_path,
            output_json_path=json_path,
        )
        dashboards.append(dash_path)
        print(
            f"Generated {dash_path.name}: present={report.present_parts_count}/{report.visible_parts_count}, "
            f"absent={report.absent_parts}"
        )

    # Copy key screenshots into assets/ for README & assignment form submission.
    shutil.copy2(out_dir / "TestCase2_BG_00_dashboard.png", assets_dir / "hero_result.png")
    shutil.copy2(out_dir / "TestCase1_TestImage1_dashboard.png", assets_dir / "testcase1_missing_bolt_washer.png")
    shutil.copy2(out_dir / "TestCase1_TestImage3_dashboard.png", assets_dir / "testcase1_missing_bolt_scribbled.png")
    shutil.copy2(out_dir / "TestCase1_BG_00_dashboard.png", assets_dir / "testcase1_all_present.png")

    gif_path = build_demo_gif(
        [
            out_dir / "TestCase2_BG_00_dashboard.png",
            out_dir / "TestCase1_TestImage1_dashboard.png",
            out_dir / "TestCase1_TestImage3_dashboard.png",
            out_dir / "TestCase1_TestImage2_dashboard.png",
            out_dir / "TestCase1_BG_00_dashboard.png",
        ],
        assets_dir / "demo.gif",
        width=1280,
        duration_ms=2400,
    )
    print(f"Generated animated GIF: {gif_path}")


if __name__ == "__main__":
    main()
