"""Automated test suite for CAD-to-Real Part Presence Inspection."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from cad_inspector.io_utils import extract_clean_parts, load_part_metadata, load_stencil_mask
from cad_inspector.pipeline import inspect_sample

DATA_ROOT = ROOT / "data" / "AI_sample_CAD"


def test_stencil_artifact_filtering_synthetic():
    """1px anti-aliasing border slivers should be rejected as occluded/noise."""
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[10:60, 10:60] = 2  # valid solid part
    mask[10:60, 60:61] = 1  # 1px anti-aliased edge artifact
    metadata = [
        {"NodeId": 0, "Name": "border_artifact", "StencilValue": 1},
        {"NodeId": 0, "Name": "solid_part", "StencilValue": 2},
        {"NodeId": 0, "Name": "absent_from_view", "StencilValue": 3},
    ]
    specs, clean_masks = extract_clean_parts(mask, metadata)
    by_sv = {s.stencil_value: s for s in specs}
    assert by_sv[1].visible is False
    assert by_sv[2].visible is True
    assert by_sv[3].visible is False
    assert 2 in clean_masks and 1 not in clean_masks


@pytest.mark.skipif(not (DATA_ROOT / "FG_00.png").exists(), reason="Sample dataset not present")
def test_testcase1_clean_visibility_counts():
    mask = load_stencil_mask(DATA_ROOT / "Mask_00_00.bmp")
    meta = load_part_metadata(DATA_ROOT / "0000.json")
    specs, _ = extract_clean_parts(mask, meta)
    visible = [s for s in specs if s.visible]
    assert len(specs) == 32
    assert len(visible) == 14


@pytest.mark.skipif(not (DATA_ROOT / "TestCase2" / "FG_00.png").exists(), reason="TestCase2 not present")
def test_testcase2_clean_visibility_counts():
    tc2 = DATA_ROOT / "TestCase2"
    mask = load_stencil_mask(tc2 / "Mask_00_00.bmp")
    meta = load_part_metadata(tc2 / "0000.json")
    specs, _ = extract_clean_parts(mask, meta)
    visible = [s for s in specs if s.visible]
    assert len(specs) == 32
    assert len(visible) == 8


@pytest.mark.skipif(not (DATA_ROOT / "FG_00.png").exists(), reason="Sample dataset not present")
@pytest.mark.parametrize(
    "bg_file,expected_absent",
    [
        ("BG_00.png", set()),
        ("BG_00_TestImage.png", {"large_washer_1", "hex nut style 1 gradeab_iso-7_BRep_1.021"}),
        ("BG_00_TestImage2.png", set()),
        ("BG_00_TestImage3.png", {"hex nut style 1 gradeab_iso-7_BRep_1.017"}),
    ],
)
def test_testcase1_presence_detection(bg_file: str, expected_absent: set[str]):
    report = inspect_sample(
        cad_path=DATA_ROOT / "FG_00.png",
        real_path=DATA_ROOT / bg_file,
        mask_path=DATA_ROOT / "Mask_00_00.bmp",
        json_path=DATA_ROOT / "0000.json",
        sample_name=bg_file,
    )
    assert report.ecc_correlation > 0.65
    assert report.visible_parts_count == 14
    assert set(report.absent_parts) == expected_absent


@pytest.mark.skipif(not (DATA_ROOT / "TestCase2" / "FG_00.png").exists(), reason="TestCase2 not present")
def test_testcase2_presence_detection():
    tc2 = DATA_ROOT / "TestCase2"
    report = inspect_sample(
        cad_path=tc2 / "FG_00.png",
        real_path=tc2 / "BG_00.png",
        mask_path=tc2 / "Mask_00_00.bmp",
        json_path=tc2 / "0000.json",
        sample_name="TestCase2",
    )
    assert report.ecc_correlation > 0.65
    assert report.visible_parts_count == 8
    assert set(report.absent_parts) == {"Bolts_M8_1", "Bolts_M8_2"}
