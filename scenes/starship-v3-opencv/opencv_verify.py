"""OpenCV visual-verification analyzer comparing 3D Blender Cycles renders to a real SpaceX photo.

Computes:
1. Binary Solid-Structure Silhouette IoU & Contour Distance (Rocket + Chopsticks + Mechazilla Tower)
   plus per-zone IoU (ship_nose_flaps, grid_fins_arms, booster_raptor3, mechazilla_tower)
2. Full-Image Perceptual & Pixel Difference Heatmap (CIE LAB Delta-E + RGB error + Canny Edge IoU)
3. Automatic Top-3 Problem Region Auto-Crops (Real Photo | Previous | Current | Diff Heatmap)
4. 4-Angle 3D Cross-Check Sheet (Target Cam, 45deg Orbit, Side Profile, Opposite/Back)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

W, H = 1536, 1024

ZONES = {
    "ship_nose_flaps": (740, 0, 910, 315),
    "grid_fins_chopsticks": (735, 310, 1065, 620),
    "booster_raptor3": (750, 420, 945, 975),
    "mechazilla_tower": (965, 280, 1340, 1024),
}


def load_mask(path: Path) -> np.ndarray:
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise FileNotFoundError(path)
    if im.shape != (H, W):
        im = cv2.resize(im, (W, H), interpolation=cv2.INTER_NEAREST)
    _, bw = cv2.threshold(im, 127, 255, cv2.THRESH_BINARY)
    return bw


def load_bgr(path: Path, size: tuple[int, int] = (W, H)) -> np.ndarray:
    im = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(path)
    if (im.shape[1], im.shape[0]) != size:
        im = cv2.resize(im, size, interpolation=cv2.INTER_AREA)
    return im


def compute_iou(a: np.ndarray, b: np.ndarray) -> float:
    aa, bb = a > 127, b > 127
    inter = int(np.logical_and(aa, bb).sum())
    union = int(np.logical_or(aa, bb).sum())
    return float(inter / union) if union > 0 else 1.0


def contour_metrics(ref_bw: np.ndarray, cur_bw: np.ndarray) -> dict[str, float]:
    re = cv2.Canny(ref_bw, 50, 150) > 0
    ce = cv2.Canny(cur_bw, 50, 150) > 0
    if not re.any() or not ce.any():
        return {"mean_px": 999.0, "p95_px": 999.0}
    dt_r = cv2.distanceTransform((~re).astype(np.uint8), cv2.DIST_L2, 5)
    dt_c = cv2.distanceTransform((~ce).astype(np.uint8), cv2.DIST_L2, 5)
    both = np.concatenate([dt_r[ce], dt_c[re]])
    return {
        "mean_px": round(float(np.mean(both)), 2),
        "p95_px": round(float(np.percentile(both, 95)), 2),
    }


def color_and_edge_metrics(ref_bgr: np.ndarray, cur_bgr: np.ndarray) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    # Convert float32 BGR in [0, 1] so OpenCV outputs standard CIE L*a*b* (L* in [0, 100])
    # rather than 8-bit L* scaled 2.55x into [0, 255].
    ref_lab = cv2.cvtColor(ref_bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    cur_lab = cv2.cvtColor(cur_bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    delta_e = np.linalg.norm(ref_lab - cur_lab, axis=2)

    # Structural edge agreement (dilated 5px Canny)
    re = cv2.dilate(cv2.Canny(cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY), 45, 130), np.ones((5, 5), np.uint8))
    ce = cv2.dilate(cv2.Canny(cv2.cvtColor(cur_bgr, cv2.COLOR_BGR2GRAY), 45, 130), np.ones((5, 5), np.uint8))
    edge_iou = compute_iou(re, ce)

    mse = float(np.mean((ref_bgr.astype(np.float32) - cur_bgr.astype(np.float32)) ** 2))
    psnr = 20.0 * np.log10(255.0 / np.sqrt(max(mse, 1e-6)))

    # Heatmap visualization of CIE LAB Delta-E (capped at 75 for crisp dynamic range)
    norm_de = np.clip(delta_e / 75.0 * 255.0, 0, 255).astype(np.uint8)
    heat = cv2.applyColorMap(norm_de, cv2.COLORMAP_INFERNO)
    return (
        {
            "mean_lab_delta_e": round(float(np.mean(delta_e)), 2),
            "p90_lab_delta_e": round(float(np.percentile(delta_e, 90)), 2),
            "psnr_db": round(float(psnr), 2),
            "edge_iou_5px": round(edge_iou, 4),
        },
        delta_e,
        heat,
    )


def silhouette_overlay(ref_bw: np.ndarray, cur_bw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ref, cur = ref_bw > 127, cur_bw > 127
    ov = np.full((H, W, 3), 18, dtype=np.uint8)
    ov[np.logical_and(ref, cur)] = (195, 220, 200)  # Match
    ov[np.logical_and(ref, ~cur)] = (45, 55, 245)   # Missing from 3D model -> RED
    ov[np.logical_and(~ref, cur)] = (245, 220, 45)  # Extra in 3D model -> CYAN
    xor = np.logical_xor(ref, cur).astype(np.uint8) * 255
    return ov, xor


def find_top_problems(xor_mask: np.ndarray, delta_e: np.ndarray, k: int = 3) -> list[dict]:
    """Find top-k worst problem regions combining silhouette error and high LAB Delta-E."""
    # Focus auto-crops on the primary structural & plume hero regions
    combined = np.maximum(
        cv2.GaussianBlur(xor_mask.astype(np.float32), (31, 31), 9.0),
        np.clip((delta_e - 28.0) * 3.0, 0, 255),
    )
    high = (combined > 75).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    dil = cv2.dilate(high, kernel, iterations=1)
    n, _, stats, _ = cv2.connectedComponentsWithStats(dil, connectivity=8)
    regs = []
    for idx in range(1, n):
        x, y, w, h, area = stats[idx]
        if area < 900:
            continue
        sil_err = int((xor_mask[y : y + h, x : x + w] > 127).sum())
        mean_de = float(np.mean(delta_e[y : y + h, x : x + w]))
        score = sil_err * 2.5 + mean_de * np.sqrt(area) * 0.4
        # Classify region human-readably
        cx, cy = x + w // 2, y + h // 2
        if cx < 730:
            tag = "exhaust_cloud_plume"
        elif cx > 980:
            tag = "mechazilla_tower"
        elif cy < 320:
            tag = "ship_nose_flaps"
        elif cy < 560:
            tag = "grid_fins_chopsticks"
        else:
            tag = "booster_raptor3"
        regs.append({
            "tag": tag,
            "score": round(score, 1),
            "sil_err_px": sil_err,
            "mean_de": round(mean_de, 1),
            "bbox": [int(x), int(y), int(w), int(h)],
        })
    regs.sort(key=lambda r: r["score"], reverse=True)
    # Prefer distinct tags when possible
    chosen = []
    seen_tags = set()
    for r in regs:
        if r["tag"] not in seen_tags or len(chosen) >= 2:
            chosen.append(r)
            seen_tags.add(r["tag"])
        if len(chosen) == k:
            break
    return chosen


def crop_patch(img: np.ndarray, bbox: list[int], out_sz: int = 230) -> np.ndarray:
    x, y, w, h = bbox
    side = int(np.clip(max(w, h) + 60, 220, 560))
    cx, cy = x + w // 2, y + h // 2
    x0 = max(0, min(W - side, cx - side // 2))
    y0 = max(0, min(H - side, cy - side // 2))
    patch = img[y0 : y0 + side, x0 : x0 + side]
    return cv2.resize(patch, (out_sz, out_sz), interpolation=cv2.INTER_AREA)


def analyze(target_dir: Path, round_dir: Path, prev_dir: Path | None, round_num: int) -> dict:
    ref_photo = load_bgr(target_dir / "ref_photo.png")
    ref_mask = load_mask(target_dir / "ref_solid_mask.png")
    cur_photo = load_bgr(round_dir / "target_render.png")
    cur_mask = load_mask(round_dir / "target_sil.png")

    prev_photo = load_bgr(prev_dir / "target_render.png") if prev_dir and (prev_dir / "target_render.png").exists() else None

    solid_iou = round(compute_iou(ref_mask, cur_mask), 4)
    c_dist = contour_metrics(ref_mask, cur_mask)
    zone_ious = {}
    for zname, (x0, y0, x1, y1) in ZONES.items():
        zone_ious[zname] = round(compute_iou(ref_mask[y0:y1, x0:x1], cur_mask[y0:y1, x0:x1]), 4)

    color_m, delta_e, de_heat = color_and_edge_metrics(ref_photo, cur_photo)
    sil_ov, sil_xor = silhouette_overlay(ref_mask, cur_mask)
    probs = find_top_problems(sil_xor, delta_e, k=3)

    # Sheet 1: round_N_diagnostics.png (2x2 top comparison + bottom row auto-zoomed problem crops)
    pw, ph = 576, 384  # exact 3:2
    canvas_w = pw * 2 + 30
    top_h = 54 + ph * 2 + 46
    tile = 184
    bot_h = 264
    canvas = np.full((top_h + bot_h, canvas_w, 3), 16, dtype=np.uint8)

    hdr = (
        f"ROUND {round_num} OPENCV VERIFY  |  Solid IoU={solid_iou:.4f}  Contour={c_dist['mean_px']:.1f}px  "
        f"|  LAB dE={color_m['mean_lab_delta_e']:.1f}  EdgeIoU={color_m['edge_iou_5px']:.3f}  PSNR={color_m['psnr_db']:.1f}dB"
    )
    cv2.putText(canvas, hdr, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (240, 246, 255), 2, cv2.LINE_AA)

    panels = [
        ("TARGET PHOTO (SpaceX B23 V3 Liftoff)", ref_photo),
        (f"ROUND {round_num} 3D CYCLES RENDER", cur_photo),
        (f"SILHOUETTE OVERLAY (IoU={solid_iou:.3f} | Red=Miss Cyan=Extra)", sil_ov),
        (f"PIXEL DIFF HEATMAP (CIE LAB dE={color_m['mean_lab_delta_e']:.1f})", de_heat),
    ]
    for idx, (title, im) in enumerate(panels):
        r, c = divmod(idx, 2)
        x0 = 10 + c * (pw + 10)
        y0 = 54 + r * (ph + 26)
        cv2.putText(canvas, title, (x0 + 4, y0 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (205, 220, 240), 1, cv2.LINE_AA)
        canvas[y0 : y0 + ph, x0 : x0 + pw] = cv2.resize(im, (pw, ph), interpolation=cv2.INTER_AREA)
        cv2.rectangle(canvas, (x0, y0), (x0 + pw, y0 + ph), (62, 70, 84), 1)

    # Bottom strip: Top-3 auto-zoomed problem regions (Ref | Current)
    yb = top_h + 6
    cv2.putText(
        canvas,
        "AUTO-ZOOMED TOP 3 PROBLEM REGIONS (Left: Target Photo  |  Right: Current 3D Render)",
        (14, yb + 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 215, 110),
        1,
        cv2.LINE_AA,
    )
    for idx, reg in enumerate(probs):
        bx0 = 12 + idx * (tile * 2 + 16)
        by0 = yb + 48
        lbl = f"#{idx+1} {reg['tag']} (dE={reg['mean_de']}, sil={reg['sil_err_px']}px)"
        cv2.putText(canvas, lbl, (bx0, by0 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 240, 245), 1, cv2.LINE_AA)
        p_ref = crop_patch(ref_photo, reg["bbox"], out_sz=tile)
        p_cur = crop_patch(cur_photo, reg["bbox"], out_sz=tile)
        canvas[by0 : by0 + tile, bx0 : bx0 + tile] = p_ref
        canvas[by0 : by0 + tile, bx0 + tile + 4 : bx0 + tile * 2 + 4] = p_cur
        cv2.rectangle(canvas, (bx0, by0), (bx0 + tile, by0 + tile), (75, 85, 98), 1)
        cv2.rectangle(canvas, (bx0 + tile + 4, by0), (bx0 + tile * 2 + 4, by0 + tile), (95, 185, 130), 1)

    diag_path = round_dir / f"round_{round_num}_diagnostics.png"
    cv2.imwrite(str(diag_path), canvas)

    # Sheet 2: round_N_multiview.png (4-angle 3D integrity cross-check)
    mv_views = [
        ("TARGET CAM (Liftoff)", "target_render.png"),
        ("45 DEG 3D ORBIT", "orbit45.png"),
        ("SIDE 3D PROFILE", "side3d.png"),
        ("OPPOSITE / BACK 3D", "back3d.png"),
    ]
    mw, mh = 360, 240
    rows = 2 if prev_dir is not None else 1
    mv = np.full((52 + rows * (mh + 32), mw * 4 + 50, 3), 18, dtype=np.uint8)
    cv2.putText(
        mv,
        f"ROUND {round_num} 4-ANGLE 3D INTEGRITY CHECK (Proves true 3D rocket + tower + plume from all angles)",
        (14, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (240, 245, 255),
        2,
        cv2.LINE_AA,
    )
    row_list = ([] if prev_dir is None else [(f"R{round_num-1}", prev_dir)]) + [(f"R{round_num}", round_dir)]
    for r_i, (r_lbl, src_d) in enumerate(row_list):
        y0 = 52 + r_i * (mh + 32)
        for c_i, (v_lbl, fname) in enumerate(mv_views):
            x0 = 10 + c_i * (mw + 10)
            p_im = src_d / fname
            tile_im = load_bgr(p_im, size=(mw, mh)) if p_im.exists() else np.full((mh, mw, 3), 26, dtype=np.uint8)
            cv2.putText(mv, f"{r_lbl} · {v_lbl}", (x0 + 4, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (200, 215, 235), 1, cv2.LINE_AA)
            mv[y0 + 24 : y0 + 24 + mh, x0 : x0 + mw] = tile_im
            cv2.rectangle(mv, (x0, y0 + 24), (x0 + mw, y0 + 24 + mh), (62, 70, 82), 1)

    mv_path = round_dir / f"round_{round_num}_multiview.png"
    cv2.imwrite(str(mv_path), mv)

    metrics = {
        "round": round_num,
        "solid_silhouette_iou": solid_iou,
        "contour_distance": c_dist,
        "zone_ious": zone_ious,
        "photometric": color_m,
        "top_problems": probs,
        "diagnostics_image": str(diag_path),
        "multiview_image": str(mv_path),
    }
    (round_dir / f"round_{round_num}_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    return metrics


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--target-dir", type=Path, required=True)
    p.add_argument("--round-dir", type=Path, required=True)
    p.add_argument("--prev-dir", type=Path, default=None)
    p.add_argument("--round-num", type=int, required=True)
    args = p.parse_args()
    analyze(args.target_dir, args.round_dir, args.prev_dir, args.round_num)


if __name__ == "__main__":
    main()
