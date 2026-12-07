# Problem Statement 2 — High-Level Architecture for Part Location & Dimensional Metrology

> **Goal:** Extend CAD-to-Real part presence inspection to verify whether every detected physical part is positioned at its **correct 3D/2D location** and fabricated to its **correct nominal dimensions** within engineering tolerance compared to the digital CAD model.

---

## 1. Why 2D Homography Alone Is Not Enough

In Problem Statement 1, a global 2D projective homography ($H \in \mathbb{R}^{3\times 3}$) aligns the CAD render onto the real image accurately enough to verify part presence. However, **geometric location and dimensional inspection** cannot rely on a single global 2D homography alone because:

1. **Out-of-Plane 3D Parallax:** A 2D homography is exact only for a single plane (or pure camera rotation). Assemblies like the metal box in this dataset have **non-coplanar features** (front face bolts, outer side-edge bolts, recessed inner-wall nuts). Any viewpoint offset between the CAD virtual camera and the physical camera introduces depth-dependent parallax across different faces.
2. **Scale & Camera Intrinsics Ambiguity:** Without calibrated camera intrinsics $K$ and metric scale (or depth $Z$), pixel measurements cannot distinguish between *"a bolt is 10% too small"* and *"the physical camera stood 10% farther away."*
3. **Foreshortening:** Tilted surfaces (e.g., `slanted_plate` or angled walls) appear compressed in 2D pixel space depending on surface normal orientation.

---

## 2. End-to-End Metrology Architecture

```mermaid
flowchart TD
    A["Inputs: Calibrated Camera Frame I_real + Depth/Stereo (opt) + 3D CAD B-Rep / Mesh + BOM JSON"] --> B["Stage 1: Camera Calibration & Undistortion (K, D)"]
    B --> C["Stage 2: Coarse-to-Fine 6-DoF Assembly Pose Estimation (R, t)"]
    C --> D["Stage 3: CAD-Prompted Instance Segmentation & Sub-Pixel Edge Extraction"]
    D --> E["Stage 4: Plane-Rectified / 3D Back-Projection to CAD Coordinate Frame"]
    E --> F["Stage 5A: Location & Orientation Verification (Δx, Δy, Δz, Δθ vs GD&T)"]
    E --> F2["Stage 5B: Dimensional Metrology (Width, Height, Diameter, Pitch, IoU vs CAD)"]
    F --> G["Stage 6: Tolerance Decision Engine, 3D/2D Deviation Heatmap & Audit Report"]
    F2 --> G
```

---

## 3. Detailed Pipeline Stages

### Stage 1: Camera Calibration & Metric Scale Anchoring
- **Intrinsic Calibration:** Pre-calibrate the inspection camera using a ChArUco board to obtain intrinsic matrix $K$ and lens distortion coefficients $(k_1, k_2, p_1, p_2, k_3)$. Undistort `BG_00` before any spatial measurement to eliminate radial barrel/pincushion error near image borders (critical for corner bolts).
- **Metric Scale Resolution (3 Deployment Tiers):**
  - *Tier A (Single Monocular RGB + Known CAD Scale):* Because the rigid 3D CAD assembly has known metric dimensions in millimeters (e.g., box width $W_{\text{CAD}}$ mm), **Perspective-n-Point (PnP)** against 3D CAD keypoints directly solves the camera-to-object metric translation $t \in \mathbb{R}^3$ up to exact CAD units (mm).
  - *Tier B (RGB-D / Structured Light / Stereo Camera):* Provides direct per-pixel depth $Z(u,v)$, eliminating monocular scale drift and enabling full 3D point-cloud ICP.
  - *Tier C (Fiducial / Turntable Fixture):* Fixed inspection rig with known camera-to-jig transform $T_{\text{cam}\leftarrow\text{jig}}$.

### Stage 2: 6-DoF CAD-to-Real Assembly Pose Estimation
To handle arbitrary camera angles (like `TestCase1` vs `TestCase2` or larger viewpoint shifts):
1. **Coarse Pose Initialization:**
   - Render a multi-view template bank (or use a zero-shot CAD pose estimator such as **FoundationPose** / **MegaPose**) over the 3D CAD model to retrieve the top-$k$ candidate viewpoints $(R_0, t_0)$.
   - Extract 2D–3D correspondences using domain-invariant edge/contour descriptors or learned cross-domain keypoint matchers (e.g., LoFTR / LightGlue on edge-enhanced images) and solve **EPnP + RANSAC**.
2. **Fine Pose Refinement:**
   - Refine $(R, t) \in SE(3)$ by minimizing **point-to-plane ICP** (if depth is available) or **differentiable CAD silhouette & internal edge Chamfer loss** against the real image's Canny/Sobel distance transform.
   - Output: Precision assembly pose $T_{\text{cam}\leftarrow\text{CAD}} = [R \mid t]$ and per-part projected 3D planes/masks.

### Stage 3: CAD-Prompted Instance Segmentation & Sub-Pixel Geometry Fitting
Once $T_{\text{cam}\leftarrow\text{CAD}}$ projects each CAD part $p$ into the undistorted real image:
1. **Local Refinement & Segmentation:**
   - Prompt an open-world/fine-tuned instance segmenter (**SAM 2** with CAD projected bounding boxes/centroids, or a fine-tuned **Mask R-CNN / YOLOv8-Seg**) inside a padded search ROI around the expected location.
   - Refine part contours to **sub-pixel precision** (~0.1–0.2 px) using **Steger's / Zernike-moment sub-pixel edge localization** along normals of the projected CAD boundary.
2. **Geometric Primitive Fitting (for Metrology):**
   - Fit analytical primitives matched to each CAD part's B-Rep class:
     - *Circular washers & drilled holes:* **RANSAC Ellipse Fitting** (accounting for perspective projection of 3D circles into 2D ellipses).
     - *Hexagonal bolt heads & nuts:* **6-Line RANSAC Polygon / Inscribed-Circle Fitting** (extracts flat-to-flat wrench size, circumscribed diameter, and rotational phase $\theta$).
     - *Plates, covers, slots, brackets:* **Minimum-Area Oriented Bounding Box (OBB)** + corner/slot line intersections.

### Stage 4: Local Coordinate Mapping (2D Rectification vs 3D Back-Projection)
For each part $p$ lying on a local CAD support plane $\Pi_p$ (with unit normal $\mathbf{n}_p$ and offset $d_p$ in CAD space, derived directly from the CAD mesh):
- **Plane-Induced Homography Rectification:** Given $T_{\text{cam}\leftarrow\text{CAD}} = [R \mid t]$ and intrinsics $K$, the exact metric mapping between the part's 3D CAD plane $\Pi_p$ and the camera image is:
  $$H_p = K \left( R - \frac{t \mathbf{n}_p^\top}{d_p} \right) K^{-1}$$
- Warping the real ROI by $H_p^{-1}$ produces an **orthographic, fronto-parallel view in exact millimeters**, eliminating perspective foreshortening even for tilted or recessed faces!
- **Wait — What if only 2D CAD+Mask is given (no 3D mesh)?** We can still compute per-face planar homographies from 4+ structural anchor corners of the parent face (`Box`, `Side cover-1`) and report relative normalized deviations ($\Delta x / W_{\text{box}}, \Delta y / H_{\text{box}}, \Delta s / s_{\text{CAD}}$).

### Stage 5: Location & Dimensional Verification Engine

| Check Type | Extracted Measurement | CAD Ground Truth | Tolerance Decision Rule |
| :--- | :--- | :--- | :--- |
| **Translation Offset** | Orthographic centroid $\hat{\mathbf{c}}_p = (\hat{x}, \hat{y})$ | Nominal centroid $\mathbf{c}_p^{\text{CAD}}$ | $\|\hat{\mathbf{c}}_p - \mathbf{c}_p^{\text{CAD}}\|_2 \le \tau_{\text{pos}}$ (e.g., $\pm 1.5\text{ mm}$) |
| **Orientation Error** | Principal axis / hex angle $\hat{\theta}_p$ | Nominal angle $\theta_p^{\text{CAD}}$ | $\min_k \|\hat{\theta}_p - \theta_p^{\text{CAD}} - k\cdot\frac{2\pi}{m}\| \le \tau_{\theta}$ ($m$-fold symmetry) |
| **Linear Dimensions** | Rectified OBB $(\hat{w}_p, \hat{h}_p)$ in mm | B-Rep dimensions $(w_p, h_p)$ | $|\hat{w}_p - w_p| \le \tau_w$ and $|\hat{h}_p - h_p| \le \tau_h$ |
| **Circular / Hex Size** | Fitted circle diameter $\hat{D}_p$ / wrench width | Nominal $D_p^{\text{CAD}}$ (e.g., M8 vs M10) | $|\hat{D}_p - D_p^{\text{CAD}}| \le \tau_D$ (catches wrong fastener grade!) |
| **Shape & Contour IoU** | Rectified mask $\hat{M}_p$ vs $M_p^{\text{CAD}}$ | Nominal 2D projection $M_p^{\text{CAD}}$ | $\text{IoU}(\hat{M}_p, M_p^{\text{CAD}}) \ge 0.85$ & Hausdorff $d_H \le \tau_{\text{shape}}$ |

> **Concrete Example from This Dataset:** In `TestCase1/BG_00_TestImage2.png`, our PS1 detector already flags a `~21–30 px` displacement vector on the top-right fastener (`hex_bolt_021` / `large_washer_1`). Under PS2, converting that pixel shift via $H_p^{-1}$ against the known box width immediately quantifies the exact millimeter placement error and triggers a **MISPLACED** alert rather than just **PRESENT**.

### Stage 6: Multi-View Fusion & Occlusion Handling
Notice that in both `TestCase1` (18/32 parts occluded) and `TestCase2` (24/32 parts occluded), a single camera angle cannot observe interior nuts, rear plates, or opposite-wall bolts.
- **Multi-View Active Inspection:** Aggregate per-view visibility masks and detections across 3–6 calibrated viewpoints (turntable or robotic arm).
- **Bayesian Part State Fusion:** Each BOM part maintains a joint state `(presence_prob, 3D_pose_cov, dimension_est)` updated only by views where the CAD ray-cast visibility fraction exceeds e.g. $60\%$.

---

## 4. Production Considerations & Failure Mitigation
- **Lighting & Specular Highlights:** Metallic bolts/washers produce strong specular glints (seen in `BG_00.png`). Using **polarized or diffuse dome lighting** plus **gradient-orientation / SAM2 features** prevents specular glare from breaking edge fitting.
- **Sub-Pixel Uncertainty Propagation:** Propagate pose estimation covariance $\Sigma_{R,t}$ and edge localization noise $\sigma_{\text{edge}}$ into a confidence interval on every millimeter dimension so borderline parts trigger human review rather than silent false fails.
- **Latency Budget (Edge GPU):**
  - Undistortion + Pose Refinement: ~15–25 ms
  - CAD-Prompted SAM2 / Batch ROI Edge Fitting: ~35–50 ms
  - Tolerance Verification & Deviation Overlay Rendering: ~10 ms
  - **Total:** ~60–85 ms per camera frame (~12–15 FPS real-time line inspection).
