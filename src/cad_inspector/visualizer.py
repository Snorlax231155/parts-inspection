"""Publication-grade visualizers for CAD-to-Real inspection dashboards and demo GIFs."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .detector import PartResult

# Colors in RGB for PIL and BGR for OpenCV
C_BG_DARK = (15, 23, 42)
C_CARD = (30, 41, 59)
C_BORDER = (51, 65, 85)
C_TEXT = (241, 245, 249)
C_MUTED = (148, 163, 184)
C_GREEN_RGB = (16, 185, 129)
C_GREEN_BGR = (129, 185, 16)
C_RED_RGB = (239, 68, 68)
C_RED_BGR = (68, 68, 239)
C_AMBER_RGB = (245, 158, 11)


def _load_font(name: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    font_dir = Path(matplotlib.__file__).parent / "mpl-data" / "fonts" / "ttf"
    path = font_dir / name
    if path.exists():
        return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def _shorten_name(name: str, max_len: int = 28) -> str:
    short = name.replace("hex nut style 1 gradeab_iso-7_BRep_1.", "hex_bolt_")
    if len(short) <= max_len:
        return short
    return short[: max_len - 3] + "..."


def _lift_dark_cad_for_display(fg_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Apply mild gamma lift on dark CAD pixels so metallic edges are clear on dark UI."""
    out = fg_bgr.copy()
    fg_region = mask > 0
    if not fg_region.any():
        return out
    mean_val = float(out[fg_region].mean())
    if mean_val < 85.0:
        lut = np.array([((i / 255.0) ** 0.72) * 255.0 for i in range(256)], dtype=np.uint8)
        lifted = cv2.LUT(out, lut)
        out[fg_region] = lifted[fg_region]
    return out


def _draw_dashed_rect(
    img_bgr: np.ndarray,
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    color: Tuple[int, int, int],
    thickness: int = 4,
    dash_len: int = 18,
) -> None:
    x1, y1 = pt1
    x2, y2 = pt2
    for (sx, sy), (ex, ey) in [
        ((x1, y1), (x2, y1)),
        ((x2, y1), (x2, y2)),
        ((x2, y2), (x1, y2)),
        ((x1, y2), (x1, y1)),
    ]:
        dist = int(np.hypot(ex - sx, ey - sy))
        if dist == 0:
            continue
        for i in range(0, dist, dash_len * 2):
            t1 = i / dist
            t2 = min(1.0, (i + dash_len) / dist)
            p1 = (int(sx + (ex - sx) * t1), int(sy + (ey - sy) * t1))
            p2 = (int(sx + (ex - sx) * t2), int(sy + (ey - sy) * t2))
            cv2.line(img_bgr, p1, p2, color, thickness, cv2.LINE_AA)


def _overlay_parts_on_image(
    base_bgr: np.ndarray,
    results: List[PartResult],
    masks: Dict[int, np.ndarray],
    is_real_view: bool,
) -> np.ndarray:
    """Highlight PRESENT parts in green and ABSENT parts in red on CAD or Real image."""
    vis = base_bgr.copy()
    img_area = vis.shape[0] * vis.shape[1]

    # Sort largest -> smallest so small fasteners render cleanly on top of large plates.
    visible_res = [r for r in results if r.visible_in_cad and r.stencil_value in masks]
    visible_res.sort(key=lambda r: int(masks[r.stencil_value].sum()), reverse=True)

    # 1. Translucent fills (skip huge base housing fill so image remains crisp; keep its perimeter).
    overlay = vis.copy()
    for r in visible_res:
        m = masks[r.stencil_value]
        area = int(m.sum())
        if is_real_view and r.status == "PRESENT" and (r.shift_dx != 0 or r.shift_dy != 0):
            # Shift mask visually by detected offset for small/medium shifted parts.
            mat = np.float32([[1, 0, r.shift_dx], [0, 1, r.shift_dy]])
            m_draw = cv2.warpAffine(m, mat, (vis.shape[1], vis.shape[0]), flags=cv2.INTER_NEAREST)
        else:
            m_draw = m

        if r.status == "ABSENT":
            overlay[m_draw > 0] = C_RED_BGR
        elif area < 0.03 * img_area:
            overlay[m_draw > 0] = C_GREEN_BGR

    # Blend present fills lightly and absent fills more prominently.
    absent_union = np.zeros(vis.shape[:2], dtype=bool)
    present_small_union = np.zeros(vis.shape[:2], dtype=bool)
    for r in visible_res:
        m = masks[r.stencil_value]
        if is_real_view and r.status == "PRESENT" and (r.shift_dx != 0 or r.shift_dy != 0):
            mat = np.float32([[1, 0, r.shift_dx], [0, 1, r.shift_dy]])
            m = cv2.warpAffine(m, mat, (vis.shape[1], vis.shape[0]), flags=cv2.INTER_NEAREST)
        if r.status == "ABSENT":
            absent_union |= m > 0
        elif int(m.sum()) < 0.03 * img_area:
            present_small_union |= m > 0

    vis[present_small_union] = cv2.addWeighted(
        vis, 0.80, overlay, 0.20, 0
    )[present_small_union]
    vis[absent_union] = cv2.addWeighted(
        vis, 0.50, overlay, 0.50, 0
    )[absent_union]

    # 2. Crisp contours & dashed callout boxes for ABSENT parts.
    for r in visible_res:
        m = masks[r.stencil_value]
        if is_real_view and r.status == "PRESENT" and (r.shift_dx != 0 or r.shift_dy != 0):
            mat = np.float32([[1, 0, r.shift_dx], [0, 1, r.shift_dy]])
            m = cv2.warpAffine(m, mat, (vis.shape[1], vis.shape[0]), flags=cv2.INTER_NEAREST)

        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if r.status == "PRESENT":
            cv2.drawContours(vis, contours, -1, C_GREEN_BGR, 5, cv2.LINE_AA)
        else:
            cv2.drawContours(vis, contours, -1, C_RED_BGR, 8, cv2.LINE_AA)
            ys, xs = np.where(m > 0)
            if len(xs) > 0:
                pad = 24
                x1, y1 = max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad)
                x2, y2 = min(vis.shape[1] - 1, int(xs.max()) + pad), min(vis.shape[0] - 1, int(ys.max()) + pad)
                _draw_dashed_rect(vis, (x1, y1), (x2, y2), C_RED_BGR, thickness=6, dash_len=20)

    # 3. Callout pill annotations via PIL for razor-sharp typography.
    pil_img = Image.fromarray(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)
    font_badge = _load_font("DejaVuSans-Bold.ttf", max(26, vis.shape[1] // 95))
    font_miss = _load_font("DejaVuSans-Bold.ttf", max(32, vis.shape[1] // 72))

    placed_boxes: List[Tuple[int, int, int, int]] = []
    # Label ABSENT parts prominently first, then small/medium PRESENT parts with [SV] badges.
    ordered = [r for r in visible_res if r.status == "ABSENT"] + [
        r for r in visible_res if r.status == "PRESENT" and int(masks[r.stencil_value].sum()) < 0.25 * img_area
    ]

    for r in ordered:
        m = masks[r.stencil_value]
        ys, xs = np.where(m > 0)
        if len(xs) == 0:
            continue
        dx = r.shift_dx if (is_real_view and r.status == "PRESENT") else 0
        dy = r.shift_dy if (is_real_view and r.status == "PRESENT") else 0
        x_min, x_max = int(xs.min()) + dx, int(xs.max()) + dx
        y_min, y_max = int(ys.min()) + dy, int(ys.max()) + dy

        if r.status == "ABSENT":
            prefix = "MISSING" if is_real_view else "ABSENT"
            text = f" {prefix}: {_shorten_name(r.name, 22)} (#{r.stencil_value}) "
            font = font_miss
            bg_col = C_RED_RGB
            # Try placing above or below bbox without overlapping existing labels.
            tb = draw.textbbox((0, 0), text, font=font)
            tw, th = tb[2] - tb[0] + 18, tb[3] - tb[1] + 14
            candidates = [
                (max(10, min(vis.shape[1] - tw - 10, x_min)), max(10, y_min - th - 32)),
                (max(10, min(vis.shape[1] - tw - 10, x_min)), min(vis.shape[0] - th - 10, y_max + 28)),
                (max(10, x_max + 20), max(10, y_min)),
            ]
            bx, by = candidates[0]
            for cx, cy in candidates:
                overlap = any(
                    not (cx + tw < px1 or cx > px2 or cy + th < py1 or cy > py2)
                    for px1, py1, px2, py2 in placed_boxes
                )
                if not overlap:
                    bx, by = cx, cy
                    break
            placed_boxes.append((bx, by, bx + tw, by + th))
            draw.rounded_rectangle([bx, by, bx + tw, by + th], radius=10, fill=bg_col, outline=(255, 255, 255), width=3)
            draw.text((bx + 9, by + 5), text, font=font, fill=(255, 255, 255))
        else:
            # Compact stencil badge for present parts.
            text = f"#{r.stencil_value}"
            font = font_badge
            tb = draw.textbbox((0, 0), text, font=font)
            tw, th = tb[2] - tb[0] + 14, tb[3] - tb[1] + 10
            bx = max(8, min(vis.shape[1] - tw - 8, x_min))
            by = max(8, y_min - th - 6)
            for px1, py1, px2, py2 in placed_boxes:
                if not (bx + tw < px1 or bx > px2 or by + th < py1 or by > py2):
                    by = min(vis.shape[0] - th - 8, y_max + 6)
                    break
            placed_boxes.append((bx, by, bx + tw, by + th))
            draw.rounded_rectangle([bx, by, bx + tw, by + th], radius=6, fill=(6, 95, 70), outline=C_GREEN_RGB, width=2)
            draw.text((bx + 7, by + 4), text, font=font, fill=(236, 253, 245))

    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


def _fit_image_into_box(img_bgr: np.ndarray, box_w: int, box_h: int) -> Image.Image:
    h, w = img_bgr.shape[:2]
    scale = min(box_w / w, box_h / h)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    return Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))


def render_inspection_dashboard(
    sample_title: str,
    fg_bgr: np.ndarray,
    bg_bgr: np.ndarray,
    cad_masks: Dict[int, np.ndarray],
    warped_masks: Dict[int, np.ndarray],
    results: List[PartResult],
    ecc_correlation: float,
    output_path: str | Path,
) -> Path:
    """Create a complete side-by-side CAD vs Real inspection dashboard PNG."""
    canvas_w, canvas_h = 1920, 1240
    canvas = Image.new("RGB", (canvas_w, canvas_h), C_BG_DARK)
    draw = ImageDraw.Draw(canvas)

    f_title = _load_font("DejaVuSans-Bold.ttf", 28)
    f_sub = _load_font("DejaVuSans.ttf", 16)
    f_sec = _load_font("DejaVuSans-Bold.ttf", 18)
    f_tbl_h = _load_font("DejaVuSans-Bold.ttf", 14)
    f_tbl = _load_font("DejaVuSans.ttf", 13)
    f_mono = _load_font("DejaVuSansMono.ttf", 13)
    f_pill = _load_font("DejaVuSans-Bold.ttf", 16)

    visible = [r for r in results if r.visible_in_cad]
    present = [r for r in visible if r.status == "PRESENT"]
    absent = [r for r in visible if r.status == "ABSENT"]
    occluded = [r for r in results if not r.visible_in_cad]

    # --- Header Bar ---
    draw.rectangle([0, 0, canvas_w, 86], fill=(9, 14, 28))
    draw.line([(0, 86), (canvas_w, 86)], fill=C_BORDER, width=2)
    draw.text((28, 16), "CAD-to-Real Assembly Part Presence Inspection", font=f_title, fill=C_TEXT)
    sub_txt = (
        f"Sample: {sample_title}   |   BOM Parts: {len(results)}   |   "
        f"Visible in View: {len(visible)}   |   Occluded: {len(occluded)}   |   "
        f"ECC Edge Alignment r = {ecc_correlation:.3f}"
    )
    draw.text((28, 52), sub_txt, font=f_sub, fill=C_MUTED)

    if len(absent) == 0:
        badge_text = f"PASS  —  {len(present)}/{len(visible)} VISIBLE PARTS PRESENT"
        badge_bg = (6, 95, 70)
        badge_border = C_GREEN_RGB
    else:
        badge_text = f"ALERT  —  {len(absent)}/{len(visible)} PARTS ABSENT IN REAL"
        badge_bg = (127, 29, 29)
        badge_border = C_RED_RGB
    tb = draw.textbbox((0, 0), badge_text, font=f_pill)
    bw = tb[2] - tb[0] + 36
    draw.rounded_rectangle([canvas_w - bw - 28, 22, canvas_w - 28, 64], radius=10, fill=badge_bg, outline=badge_border, width=2)
    draw.text((canvas_w - bw - 10, 33), badge_text, font=f_pill, fill=(255, 255, 255))

    # --- Middle Comparison Cards ---
    # Lift dark CAD image slightly for clear display, then draw highlights.
    fg_union = np.zeros(fg_bgr.shape[:2], dtype=np.uint8)
    for m in cad_masks.values():
        fg_union |= m
    fg_disp = _lift_dark_cad_for_display(fg_bgr, fg_union)

    cad_vis = _overlay_parts_on_image(fg_disp, results, cad_masks, is_real_view=False)
    real_vis = _overlay_parts_on_image(bg_bgr, results, warped_masks, is_real_view=True)

    card_y, card_h = 104, 650
    card_w = 922
    left_x, right_x = 24, 974

    for cx, title_txt, img_bgr in [
        (left_x, "Digital CAD Reference (FG_00 + Stencil Mask)", cad_vis),
        (right_x, "Real Physical Image (Aligned & Verified)", real_vis),
    ]:
        draw.rounded_rectangle([cx, card_y, cx + card_w, card_y + card_h], radius=12, fill=C_CARD, outline=C_BORDER, width=2)
        draw.text((cx + 16, card_y + 12), title_txt, font=f_sec, fill=C_TEXT)
        # Legend dots on card header
        draw.ellipse([cx + card_w - 220, card_y + 16, cx + card_w - 208, card_y + 28], fill=C_GREEN_RGB)
        draw.text((cx + card_w - 202, card_y + 13), "Present", font=f_tbl, fill=C_TEXT)
        draw.ellipse([cx + card_w - 115, card_y + 16, cx + card_w - 103, card_y + 28], fill=C_RED_RGB)
        draw.text((cx + card_w - 97, card_y + 13), "Absent", font=f_tbl, fill=C_TEXT)

        fitted = _fit_image_into_box(img_bgr, card_w - 20, card_h - 54)
        ix = cx + 10 + (card_w - 20 - fitted.width) // 2
        iy = card_y + 44 + (card_h - 54 - fitted.height) // 2
        canvas.paste(fitted, (ix, iy))

    # --- Bottom Left: Zoomed Evidence Crops ---
    bot_y, bot_h = 772, 444
    crop_card_w = 780
    draw.rounded_rectangle([left_x, bot_y, left_x + crop_card_w, bot_y + bot_h], radius=12, fill=C_CARD, outline=C_BORDER, width=2)

    focus_parts = absent[:3] if absent else [
        r for r in present if r.stencil_value in warped_masks and int(warped_masks[r.stencil_value].sum()) < 100000
    ][:3]
    crop_title = (
        "Zoomed Evidence — Absent Parts (CAD Expected vs Real Observed)"
        if absent
        else "Zoomed Evidence — Sample Verified Fasteners (CAD vs Real)"
    )
    draw.text((left_x + 16, bot_y + 12), crop_title, font=f_sec, fill=C_TEXT)

    if focus_parts:
        slot_w = (crop_card_w - 32 - 16 * (len(focus_parts) - 1)) // max(1, len(focus_parts))
        for idx, r in enumerate(focus_parts):
            sx = left_x + 16 + idx * (slot_w + 16)
            sy = bot_y + 48
            sh = bot_h - 64
            border_col = C_RED_RGB if r.status == "ABSENT" else C_GREEN_RGB
            draw.rounded_rectangle([sx, sy, sx + slot_w, sy + sh], radius=8, fill=(15, 23, 42), outline=border_col, width=2)
            draw.text((sx + 10, sy + 8), f"#{r.stencil_value} {_shorten_name(r.name, 24)}", font=f_tbl_h, fill=C_TEXT)
            draw.text(
                (sx + 10, sy + 27),
                f"{r.status} | s={r.combined_score:.2f} c={r.cosine_similarity:.2f}",
                font=f_mono,
                fill=border_col,
            )

            # Extract square crops around part bbox in CAD and Real
            m_cad = cad_masks.get(r.stencil_value)
            m_real = warped_masks.get(r.stencil_value)
            if m_cad is not None and m_real is not None:
                c_ys, c_xs = np.where(m_cad > 0)
                r_ys, r_xs = np.where(m_real > 0)
                pad_c = 55
                cy1, cy2 = max(0, int(c_ys.min()) - pad_c), min(fg_disp.shape[0], int(c_ys.max()) + pad_c)
                cx1, cx2 = max(0, int(c_xs.min()) - pad_c), min(fg_disp.shape[1], int(c_xs.max()) + pad_c)
                cad_crop = fg_disp[cy1:cy2, cx1:cx2]

                dx = r.shift_dx if r.status == "PRESENT" else 0
                dy = r.shift_dy if r.status == "PRESENT" else 0
                ry1 = max(0, int(r_ys.min()) + dy - pad_c)
                ry2 = min(bg_bgr.shape[0], int(r_ys.max()) + dy + pad_c)
                rx1 = max(0, int(r_xs.min()) + dx - pad_c)
                rx2 = min(bg_bgr.shape[1], int(r_xs.max()) + dx + pad_c)
                real_crop = bg_bgr[ry1:ry2, rx1:rx2]

                if len(focus_parts) == 1:
                    half_w = (slot_w - 30) // 2
                    img_h = sh - 80
                    cad_pil = _fit_image_into_box(cad_crop, half_w, img_h)
                    real_pil = _fit_image_into_box(real_crop, half_w, img_h)
                    draw.text((sx + 10, sy + 50), "CAD Expected:", font=f_tbl, fill=C_MUTED)
                    canvas.paste(cad_pil, (sx + 10 + (half_w - cad_pil.width) // 2, sy + 72 + (img_h - cad_pil.height) // 2))
                    rx_off = sx + 20 + half_w
                    draw.text((rx_off, sy + 50), "Real Observed:", font=f_tbl, fill=C_MUTED)
                    canvas.paste(real_pil, (rx_off + (half_w - real_pil.width) // 2, sy + 72 + (img_h - real_pil.height) // 2))
                else:
                    img_h = (sh - 96) // 2
                    img_w = slot_w - 20
                    cad_pil = _fit_image_into_box(cad_crop, img_w, img_h)
                    real_pil = _fit_image_into_box(real_crop, img_w, img_h)

                    draw.text((sx + 10, sy + 48), "CAD Expected:", font=f_tbl, fill=C_MUTED)
                    canvas.paste(cad_pil, (sx + 10 + (img_w - cad_pil.width) // 2, sy + 66))
                    real_top = sy + 66 + img_h + 6
                    draw.text((sx + 10, real_top), "Real Observed:", font=f_tbl, fill=C_MUTED)
                    canvas.paste(real_pil, (sx + 10 + (img_w - real_pil.width) // 2, real_top + 18))

    # --- Bottom Right: Part Inspection Table ---
    tbl_x = left_x + crop_card_w + 20
    tbl_w = canvas_w - tbl_x - 24
    draw.rounded_rectangle([tbl_x, bot_y, tbl_x + tbl_w, bot_y + bot_h], radius=12, fill=C_CARD, outline=C_BORDER, width=2)
    draw.text((tbl_x + 16, bot_y + 12), f"Visible CAD Parts Ledger ({len(visible)} checked)", font=f_sec, fill=C_TEXT)

    # Sort ABSENT first so missing parts are immediately visible at top of table.
    sorted_vis = sorted(visible, key=lambda r: (0 if r.status == "ABSENT" else 1, r.stencil_value))

    hy = bot_y + 44
    draw.rectangle([tbl_x + 12, hy, tbl_x + tbl_w - 12, hy + 26], fill=(15, 23, 42))
    cols = [
        (tbl_x + 20, "SV"),
        (tbl_x + 65, "Part Name"),
        (tbl_x + 410, "Score"),
        (tbl_x + 490, "Cos"),
        (tbl_x + 565, "Shift"),
        (tbl_x + 655, "BndCov"),
        (tbl_x + 760, "Status"),
    ]
    for cx_col, chdr in cols:
        draw.text((cx_col, hy + 5), chdr, font=f_tbl_h, fill=C_MUTED)

    max_rows = 14
    row_h = 24
    for i, r in enumerate(sorted_vis[:max_rows]):
        ry = hy + 30 + i * row_h
        if i % 2 == 1:
            draw.rectangle([tbl_x + 12, ry, tbl_x + tbl_w - 12, ry + row_h - 2], fill=(36, 49, 70))
        row_col = (254, 202, 202) if r.status == "ABSENT" else C_TEXT
        draw.text((tbl_x + 20, ry + 3), f"{r.stencil_value:02d}", font=f_mono, fill=row_col)
        draw.text((tbl_x + 65, ry + 3), _shorten_name(r.name, 34), font=f_tbl, fill=row_col)
        draw.text((tbl_x + 410, ry + 3), f"{r.combined_score:.3f}", font=f_mono, fill=row_col)
        draw.text((tbl_x + 490, ry + 3), f"{r.cosine_similarity:.3f}", font=f_mono, fill=row_col)
        draw.text((tbl_x + 565, ry + 3), f"{r.shift_px:4.1f}px", font=f_mono, fill=row_col)
        draw.text((tbl_x + 655, ry + 3), f"{r.boundary_coverage:.2f}", font=f_mono, fill=row_col)

        st_col = C_RED_RGB if r.status == "ABSENT" else C_GREEN_RGB
        st_bg = (127, 29, 29) if r.status == "ABSENT" else (6, 95, 70)
        draw.rounded_rectangle([tbl_x + 755, ry + 1, tbl_x + 845, ry + row_h - 3], radius=5, fill=st_bg, outline=st_col, width=1)
        draw.text((tbl_x + 768, ry + 3), r.status, font=f_mono, fill=(255, 255, 255))

    footer_y = bot_y + bot_h - 28
    footer_txt = (
        f"Occluded / Back-face BOM parts excluded from view check: {len(occluded)}   |   "
        f"Showing {min(len(sorted_vis), max_rows)}/{len(sorted_vis)} visible parts"
    )
    draw.text((tbl_x + 16, footer_y), footer_txt, font=f_tbl, fill=C_MUTED)

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(out_p), format="PNG", optimize=True)
    return out_p


def build_demo_gif(
    image_paths: Sequence[str | Path],
    output_gif: str | Path,
    width: int = 1280,
    duration_ms: int = 2400,
) -> Path:
    """Assemble inspection dashboards into an animated GIF for README presentation."""
    frames: List[Image.Image] = []
    for p in image_paths:
        im = Image.open(p).convert("RGB")
        h = int(im.height * (width / im.width))
        im_r = im.resize((width, h), Image.Resampling.LANCZOS)
        frames.append(im_r.quantize(colors=256, method=Image.Quantize.MEDIANCUT))

    out_p = Path(output_gif)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        str(out_p),
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    return out_p
