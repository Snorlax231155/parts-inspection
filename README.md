# CAD-to-Real Assembly Part Presence & Metrology Inspector

Automated visual inspection system that verifies whether every visible component in a digital 3D CAD assembly (`FG_00.png` + stencil mask `Mask_00_00.bmp` + BOM `0000.json`) is **present** or **absent** in a real physical photograph (`BG_00.png`), with side-by-side CAD/Real visual highlighting, zoomed evidence crops, structured JSON reports, and a high-level 3D metrology architecture for location and dimensional verification.

![CAD-to-Real Inspection Demo](assets/demo.gif)

---

## Key Highlights & Engineering Insights

1. **Stencil Anti-Aliasing Artifact Filtering (`io_utils.py`):**
   - Inspecting `Mask_00_00.bmp` revealed that 3D renderers applying MSAA/bilinear filtering emit 1-pixel-wide intermediate stencil IDs along object borders (e.g., `sv=1 side_cover` appears as 925 1px slivers along the `sv=2 box` boundary in `TestCase1`, despite being occluded on the back face).
   - Morphological erosion with zero boundary padding + connected-component validation cleanly separates **genuinely visible CAD parts** (`14/32` in `TestCase1`, `8/32` in `TestCase2`) from **occluded back-face BOM parts** and 1px edge bleed.
2. **Cross-Domain Gradient ECC Homography (`alignment.py`):**
   - Standard RGB feature matchers (SIFT/ORB) fail between dark synthetic CAD renders (`FG_00.png`) and brightly lit real photographs (`BG_00.png`) on textured backgrounds.
   - Multi-scale **contrast-normalized Sobel gradient ECC (`MOTION_HOMOGRAPHY`)** aligns CAD onto Real across camera scale, shift, and perspective tilt (`r = 0.71–0.74`) without needing manual keypoints.
3. **Polarity-Invariant Oriented-Gradient Verification (`detector.py`):**
   - Encodes gradients using the double-angle representation $[w_g,\, w_g \cos(2\theta),\, w_g \sin(2\theta)]$, making local correlation invariant to contrast polarity reversals while strictly enforcing geometric edge orientation.
   - Distinguishes real 3D fasteners from **painted-out removals** (`BG_00_TestImage.png`), **adversarial scribbles** (`BG_00_TestImage3.png`), and **empty mounting holes** (`TestCase2/BG_00.png`), while remaining robust to small fastener shifts (`BG_00_TestImage2.png`) via rigid local template search (`±30 px`).
   - Large structural housings/plates (`Box`, `Side cover-1`) are verified via assembly-normalized boundary edge coverage (`> 0.71`).

---

## Problem Statement 1 — Results Across All Test Cases

### Output Showcase (`TestCase2/BG_00.png` — Real Photo with Missing Bolts & Camera Shift)

![Hero Inspection Output](assets/hero_result.png)

<details>
<summary>View Additional TestCase1 Dashboards (All Present, Painted Removal, Scribbled Occlusion)</summary>

| Scenario | Dashboard |
| :--- | :--- |
| **Missing Bolt + Washer** (`BG_00_TestImage.png`) | ![TestImage1](assets/testcase1_missing_bolt_washer.png) |
| **Scribbled-Out Bolt Head** (`BG_00_TestImage3.png`) | ![TestImage3](assets/testcase1_missing_bolt_scribbled.png) |
| **All Parts Present Baseline** (`BG_00.png`) | ![Baseline](assets/testcase1_all_present.png) |

</details>

### Quantitative Evaluation Summary

| Sample | BOM Parts | Visible in View | Occluded in View | ECC Alignment ($r$) | Present | Absent Detected | Ground Truth Match |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| `TestCase1 / BG_00.png` | 32 | 14 | 18 | 0.738 | 14 / 14 | *None* | **100%** |
| `TestCase1 / BG_00_TestImage.png` | 32 | 14 | 18 | 0.718 | 12 / 14 | `large_washer_1`, `hex_bolt_021` | **100%** |
| `TestCase1 / BG_00_TestImage2.png` | 32 | 14 | 18 | 0.722 | 14 / 14 | *None* (detects shifted fastener) | **100%** |
| `TestCase1 / BG_00_TestImage3.png` | 32 | 14 | 18 | 0.740 | 13 / 14 | `hex_bolt_017` | **100%** |
| `TestCase2 / BG_00.png` | 32 | 8 | 24 | 0.714 | 6 / 8 | `Bolts_M8_1`, `Bolts_M8_2` | **100%** |

---

## Problem Statement 1 — System Pipeline

```mermaid
flowchart LR
    A["CAD Image (FG_00.png)<br/>Stencil Mask (Mask_00_00.bmp)<br/>BOM JSON (0000.json)"] --> B["Clean Visibility Extractor<br/>(Zero-Padded Erosion + CC Filter)"]
    C["Real Image (BG_00*.png)"] --> D["Cross-Domain Alignment<br/>(Gradient-Magnitude ECC Homography)"]
    B --> D
    D --> E["Part Presence Verifier<br/>Large Parts: Boundary Edge Coverage<br/>Fasteners: Oriented-Gradient Match"]
    E --> F["Outputs<br/>1. CAD vs Real Highlighted Dashboard<br/>2. Zoomed Absent-Part Crops<br/>3. Structured JSON Audit Report"]
```

---

## Problem Statement 2 — High-Level Architecture (Location & Dimensional Metrology)

When verifying **where** present parts sit and **whether their dimensions match** CAD tolerances (e.g., catching a misplaced bolt in `BG_00_TestImage2.png` or an M8 vs M10 fastener swap), a single 2D homography is insufficient due to 3D parallax, lens distortion, and metric scale ambiguity.

Full architectural specification, plane-induced homography math, GD&T tolerance rules, and latency/deployment design: **[docs/ARCHITECTURE_PS2.md](docs/ARCHITECTURE_PS2.md)**.

```mermaid
flowchart TD
    A["Calibrated Camera + Optional Depth/Stereo + 3D CAD Mesh"] --> B["1. Camera Undistortion (K, D)"]
    B --> C["2. Coarse-to-Fine 6-DoF Pose Estimation (EPnP + Chamfer/ICP)"]
    C --> D["3. CAD-Prompted Segmentation (SAM 2) & Sub-Pixel Contour Fitting"]
    D --> E["4. Local Plane Rectification H_p^-1 (mm-Accurate Fronto-Parallel View)"]
    E --> F["5A. Placement Tolerance: Δx, Δy, Δz, Δθ vs CAD Nominal"]
    E --> F2["5B. Dimensional Metrology: Width, Diameter, Pitch, IoU vs B-Rep"]
    F --> G["6. Pass/Fail Tolerance Engine & Deviation Heatmap"]
    F2 --> G
```

---

## Quickstart

### 1. Setup Environment
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run Inspection (All Test Cases or Single Pair)
```bash
# Batch inspect TestCase1 (4 images) + TestCase2 (outputs saved to outputs/)
python scripts/run_inspection.py

# Inspect a custom CAD/Real pair
python scripts/run_inspection.py \
  --cad data/AI_sample_CAD/FG_00.png \
  --real data/AI_sample_CAD/BG_00_TestImage.png \
  --mask data/AI_sample_CAD/Mask_00_00.bmp \
  --json data/AI_sample_CAD/0000.json \
  --name custom_sample

# Regenerate README showcase PNGs and animated GIF
python scripts/generate_readme_assets.py
```

### 3. Run Automated Tests
```bash
pytest -v
```

---

## Repository Structure

```text
.
├── README.md
├── requirements.txt
├── pyproject.toml
├── docs/
│   └── ARCHITECTURE_PS2.md        # Problem Statement 2 metrology architecture
├── src/cad_inspector/
│   ├── __init__.py
│   ├── io_utils.py                # BOM/mask loading & stencil anti-aliasing filter
│   ├── alignment.py               # Domain-invariant gradient ECC homography
│   ├── detector.py                # Oriented-gradient & boundary verification engine
│   ├── visualizer.py              # Side-by-side dashboard & animated GIF generator
│   └── pipeline.py                # End-to-end inspection API & JSON report export
├── scripts/
│   ├── run_inspection.py          # CLI runner (batch & single-sample)
│   └── generate_readme_assets.py  # Generates assets/ PNGs and demo.gif
├── tests/
│   └── test_pipeline.py           # Unit & integration tests across all 5 samples
├── assets/                        # README showcase visuals & form submission PNG
└── outputs/                       # Per-sample inspection dashboards & JSON reports
```
