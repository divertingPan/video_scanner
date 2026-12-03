"""Prototype for Option 1: Source-side Slit Background Modeling + Shadow-Aware Streak Replacement.

Reads the source video directly (reusing v040's StripPlanner / sample_strip / PyAV decoder),
builds a sub-pixel aligned background model B(y, x) on the narrow slit window, tracks per-frame
micro-jitter, computes a solid foreground alpha mask using background + shadow-invariant +
static-vs-moving temporal cues, and replaces background pixels with shadow-preserving smooth
horizontal streaks lambda_t(y) * B_bar(y).

Usage example:
    python v040/tools/test_option1_bg.py ^
        --manifest DSCF2440_1/manifest.json ^
        --max-cols 20000
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_V040_DIR = os.path.dirname(_THIS_DIR)
if _V040_DIR not in sys.path:
    sys.path.insert(0, _V040_DIR)

from core.config import DecoderConfig, WidthSchedule
from core.hwaccel import open_capture
from core.subpixel import INTERP_FLAGS, StripPlanner, chunk_source_start, sample_strip
from core.video_io import RawFrame


def read_image(path: str) -> np.ndarray:
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"Failed to read image: {path}")
    return img


def write_jpeg(path: str, img: np.ndarray, quality: int = 100) -> None:
    ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(img), [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise IOError(f"Failed to encode JPEG: {path}")
    tmp = path + ".tmp"
    buf.tofile(tmp)
    os.replace(tmp, path)


def _shift_subpixel(img: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Warp img so out(y, x) = img(y + dy, x + dx)."""
    h, w = img.shape[:2]
    M = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
    return cv2.warpAffine(
        img, M, (w, h),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )


def _estimate_micro_shift(
    ref_gray_strips: List[np.ndarray],
    rf: RawFrame,
    rois: List[Tuple[int, int, int, int]],
    max_shift: float = 4.0,
) -> Tuple[float, float]:
    """Estimate sub-pixel camera tremor (dx, dy) using phaseCorrelate on Y-plane static ROIs."""
    gray = rf.gray()
    dxs, dys, ws = [], [], []
    for ref_g, (y0, y1, x0, x1) in zip(ref_gray_strips, rois):
        cur_g = gray[y0:y1, x0:x1].astype(np.float32)
        (dx, dy), resp = cv2.phaseCorrelate(ref_g, cur_g)
        if resp > 0.15 and abs(dx) <= max_shift and abs(dy) <= max_shift:
            dxs.append(dx)
            dys.append(dy)
            ws.append(resp)
    if not ws:
        return 0.0, 0.0
    w_arr = np.asarray(ws, dtype=np.float64)
    return float(np.average(dxs, weights=w_arr)), float(np.average(dys, weights=w_arr))


def _choose_bg_rois(
    h: int,
    w: int,
    obj_mask: Optional[Tuple[int, int, int, int]],
    position: Optional[int] = None,
) -> List[Tuple[int, int, int, int]]:
    """Pick a compact power-of-2 (256x256) textured static-background ROI near the slit."""
    cx = position if position is not None else w // 2
    rw = min(256, w)
    x0 = max(0, min(w - rw, cx - rw // 2))
    x1 = x0 + rw
    rh = min(256, h // 4)
    if obj_mask is not None:
        yt, yb, _, _ = obj_mask
        if h - yb >= rh + 16:
            y0 = h - rh - 16
            return [(y0, y0 + rh, x0, x1)]
        if yt >= rh + 16:
            return [(16, 16 + rh, x0, x1)]
    y0 = max(0, h - rh - 16)
    return [(y0, y0 + rh, x0, x1)]


def _bt_envelope_distance(
    cur: np.ndarray,
    ref_lo: np.ndarray,
    ref_hi: np.ndarray,
) -> np.ndarray:
    """Fast 0.5 * L1_mean + 0.5 * Linf_max distance from ``cur`` to [ref_lo, ref_hi] per pixel."""
    ad = np.maximum(0.0, np.maximum(cur - ref_hi, ref_lo - cur))
    a0, a1, a2 = ad[:, :, 0], ad[:, :, 1], ad[:, :, 2]
    return (a0 + a1 + a2) * (0.5 / 3.0) + np.maximum(np.maximum(a0, a1), a2) * 0.5


def _crop_shifted_core(
    src: np.ndarray,
    cx0: int,
    core_w: int,
    dx: float,
    dy: float,
) -> np.ndarray:
    """Sample core band out(y, x) = src(y + dy, x + cx0 + dx) of shape (H, core_w, C)."""
    h = src.shape[0]
    M = np.array([[1.0, 0.0, cx0 + dx], [0.0, 1.0, dy]], dtype=np.float32)
    return cv2.warpAffine(
        src, M, (core_w, h),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )


def _make_subpixel_envelope(img: np.ndarray, rad: float = 0.75) -> Tuple[np.ndarray, np.ndarray]:
    """Fast 8-neighbor sub-pixel [lo, hi] envelope via cv2.erode/dilate (0.4ms vs 8.7ms)."""
    if rad <= 0.0:
        return img, img
    k = np.ones((3, 3), dtype=np.uint8)
    lo_1 = cv2.erode(img, k, borderType=cv2.BORDER_REPLICATE)
    hi_1 = cv2.dilate(img, k, borderType=cv2.BORDER_REPLICATE)
    if rad >= 1.0:
        return lo_1, hi_1
    a = float(rad)
    lo = img * (1.0 - a) + lo_1 * a
    hi = img * (1.0 - a) + hi_1 * a
    return lo, hi


def _exact_period_mean_row(B_roi: np.ndarray, pos_local: float, w: float) -> np.ndarray:
    """Exact continuous-integral mean of B_roi(y, x) over x in [pos_local, pos_local + w).

    Returns shape (H, 3) float32: the 100% ripple-free horizontal streak color for each row y.
    """
    h, rw = B_roi.shape[:2]
    x0 = pos_local
    x1 = pos_local + w
    j0 = max(0, int(math.floor(x0 - 0.5)))
    j1 = min(rw - 1, int(math.ceil(x1 + 0.5)))
    js = np.arange(j0, j1 + 1, dtype=np.float64)
    lo = np.maximum(js - 0.5, x0)
    hi = np.minimum(js + 0.5, x1)
    weights = np.maximum(0.0, hi - lo)
    weights /= max(1e-9, weights.sum())
    return np.tensordot(B_roi[:, j0:j1 + 1, :], weights.astype(np.float32), axes=([1], [0]))


def build_slit_background(
    video_path: str,
    roi_x0: int,
    roi_x1: int,
    max_frames: int,
    obj_mask: Optional[Tuple[int, int, int, int]] = None,
    position: Optional[int] = None,
    max_bg_frames: int = 25,
) -> Tuple[np.ndarray, List[np.ndarray], List[Tuple[int, int, int, int]], List[int]]:
    """Automatically detect quiet empty-background frames and build median slit model B(y, x).

    Fast-path checks the first 150 frames first; if >= 8 quiet empty-background frames are
    found (p95(|I_{t+1} - I_t|) <= 12), stops immediately without decoding the whole clip!
    """
    cap, _ = open_capture(video_path, DecoderConfig(kind="software"))
    try:
        quick_limit = min(150, max_frames - 1)
        sample_stride = max(1, max_frames // 100)
        cand_indices = set(range(0, quick_limit, 3))
        need_frames = set()
        for idx in cand_indices:
            need_frames.add(idx)
            need_frames.add(idx + 1)

        stored_slits = {}
        stored_full = {}
        rois = None
        quiet_count = 0
        extra_planned = False
        last_need = quick_limit

        for idx, avf in enumerate(cap.iter_frames()):
            if idx > last_need:
                if not extra_planned:
                    if quiet_count >= 8 or max_frames <= quick_limit + 2:
                        break
                    extra_cands = set(range(quick_limit + 1, max_frames - 1, sample_stride))
                    cand_indices.update(extra_cands)
                    for eidx in extra_cands:
                        need_frames.add(eidx)
                        need_frames.add(eidx + 1)
                    last_need = max(need_frames)
                    extra_planned = True
                else:
                    break

            if idx not in need_frames and rois is not None:
                continue

            rf = RawFrame.from_av_frame(avf, cap.rotation)
            if rois is None:
                rois = _choose_bg_rois(rf.height, rf.width, obj_mask, position=position)
            if idx in need_frames:
                slit, ox, _ = rf.crop_bgr(roi_x0, 0, roi_x1, rf.height)
                off = roi_x0 - ox
                stored_slits[idx] = slit[:, off:off + (roi_x1 - roi_x0)].copy()
                if idx in cand_indices:
                    gray = rf.gray()
                    stored_full[idx] = [gray[y0:y1, x0:x1].astype(np.float32).copy() for (y0, y1, x0, x1) in rois]
                if idx <= quick_limit and (idx - 1) in cand_indices and (idx - 1) in stored_slits:
                    p95 = float(np.percentile(np.abs(
                        stored_slits[idx].astype(np.float32) - stored_slits[idx - 1].astype(np.float32)
                    ).max(axis=2), 95))
                    if p95 <= 12.0:
                        quiet_count += 1
    finally:
        cap.release()

    assert rois is not None
    # Score each candidate frame by p95 temporal stillness across the entire slit height
    scored = []
    for idx in sorted(cand_indices):
        if idx in stored_slits and (idx + 1) in stored_slits:
            a = stored_slits[idx].astype(np.float32)
            b = stored_slits[idx + 1].astype(np.float32)
            p95 = float(np.percentile(np.abs(a - b).max(axis=2), 95))
            scored.append((p95, idx))
    scored.sort(key=lambda t: t[0])

    # Keep frames whose stillness is close to the quietest frame (true empty background)
    best_p95 = scored[0][0]
    thresh = max(best_p95 * 1.8 + 2.0, 12.0)
    picked = [idx for p95, idx in scored if p95 <= thresh][:max_bg_frames]
    if len(picked) < 3:
        picked = [idx for _, idx in scored[:min(7, len(scored))]]

    ref_idx = picked[0]
    ref_gray_strips = stored_full[ref_idx]

    # Sub-pixel align each picked background slit to ref_idx before median
    aligned = []
    for idx in picked:
        slit_f = stored_slits[idx].astype(np.float32)
        if idx == ref_idx:
            aligned.append(slit_f)
            continue
        dxs, dys, ws = [], [], []
        for rg, cg in zip(ref_gray_strips, stored_full[idx]):
            (dx, dy), resp = cv2.phaseCorrelate(rg, cg)
            if resp > 0.15 and abs(dx) <= 4.0 and abs(dy) <= 4.0:
                dxs.append(dx)
                dys.append(dy)
                ws.append(resp)
        if ws:
            dx = float(np.average(dxs, weights=ws))
            dy = float(np.average(dys, weights=ws))
            slit_f = _shift_subpixel(slit_f, dx, dy)
        aligned.append(slit_f)

    B_roi = np.median(np.stack(aligned, axis=0), axis=0).astype(np.float32)
    return B_roi, ref_gray_strips, rois, picked


def _bt_envelope_distance_1d(cur: np.ndarray, ref_lo: np.ndarray, ref_hi: np.ndarray) -> np.ndarray:
    """Fast 1-channel distance from ``cur`` to [ref_lo, ref_hi]."""
    return np.maximum(0.0, np.maximum(cur - ref_hi, ref_lo - cur))


def _grad_xy_luma(img: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Fast 1-channel luma signed spatial gradients (gx, gy) scaled to pixel-step units."""
    luma = (img[:, :, 0] + img[:, :, 1] + img[:, :, 2]) * (1.0 / 3.0)
    gx = cv2.Sobel(luma, cv2.CV_32F, 1, 0, ksize=3, scale=0.25, borderType=cv2.BORDER_REPLICATE)
    gy = cv2.Sobel(luma, cv2.CV_32F, 0, 1, ksize=3, scale=0.25, borderType=cv2.BORDER_REPLICATE)
    return gx, gy


def apply_mask_hole_fill(alpha_pano: np.ndarray, w_ref: float) -> np.ndarray:
    """Fix 1: Panorama-level foreground hole filling + narrow horizontal notch bridging."""
    h, w_img = alpha_pano.shape[:2]
    fg_bin = (alpha_pano >= 0.55).astype(np.uint8)
    bg_bin = 1 - fg_bin

    # 1. Fill enclosed small interior holes (4-connected background not touching image border)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bg_bin, connectivity=4)
    max_hole_w = max(12, int(round(w_ref * 1.6)))
    max_hole_h = 36
    max_hole_area = 900
    fill_lut = np.zeros(num_labels, dtype=np.uint8)
    for lbl in range(1, num_labels):
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if x == 0 or y == 0 or (x + bw) >= w_img or (y + bh) >= h:
            continue
        if area <= max_hole_area and (bw <= max_hole_w or bh <= max_hole_h):
            fill_lut[lbl] = 1
    enclosed_fill = fill_lut[labels].astype(np.float32)

    # 2. Narrow horizontal closing to bridge semi-open periodic comb notches (< 1 period wide)
    kw = max(5, int(round(w_ref * 0.72))) | 1
    k_h = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, 3))
    a_hclose = cv2.morphologyEx(alpha_pano, cv2.MORPH_CLOSE, k_h)
    k_v = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    a_vclose = cv2.morphologyEx(alpha_pano, cv2.MORPH_CLOSE, k_v)

    merged = np.maximum(alpha_pano, np.maximum(enclosed_fill, np.maximum(a_hclose, a_vclose)))
    delta = merged - alpha_pano
    if float(delta.max()) > 1e-4:
        soft = cv2.GaussianBlur(merged, (3, 3), 0.6, borderType=cv2.BORDER_REPLICATE)
        out = np.where(delta > 0.02, np.maximum(alpha_pano, soft), alpha_pano)
        return np.clip(out, 0.0, 1.0).astype(np.float32)
    return alpha_pano.astype(np.float32)


def recomposite_with_alpha(
    raw_img: np.ndarray,
    bg_img: np.ndarray,
    alpha_f: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Composite uint8 output and uint8 mask from raw panorama, streak bg, and float alpha."""
    a3 = alpha_f[:, :, None]
    out_f = raw_img.astype(np.float32) * a3 + bg_img.astype(np.float32) * (1.0 - a3)
    out_u8 = np.clip(out_f + 0.5, 0, 255).astype(np.uint8)
    mask_u8 = np.clip(alpha_f * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return out_u8, mask_u8


def compute_strip_alpha_and_clean(
    cur_roi: np.ndarray,
    prev_roi: Optional[np.ndarray],
    prev_ddx: float,
    prev_ddy: float,
    B_roi: np.ndarray,
    dx: float,
    dy: float,
    B_bar: np.ndarray,
    pos_local: int,
    w: float,
    direction: int,
    fg_low: float = 7.0,
    fg_high: float = 18.0,
    env_rad: float = 0.55,
    strict_shadow: bool = False,
    grad_mismatch: bool = False,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Compute (bg_streak, alpha_core, core_x0) on the narrow core sampling band."""
    h, rw = cur_roi.shape[:2]
    cx0 = max(0, pos_local - 5)
    cx1 = min(rw, pos_local + int(math.ceil(w)) + 6)
    core_w = cx1 - cx0

    cur_c = np.ascontiguousarray(cur_roi[:, cx0:cx1])
    if abs(dx) > 0.03 or abs(dy) > 0.03:
        B_c = _crop_shifted_core(B_roi, cx0, core_w, -dx, -dy)
    else:
        B_c = np.ascontiguousarray(B_roi[:, cx0:cx1])

    # Color + luma-gradient envelopes (tighter grad_rad prevents Sobel+erode double-widening!)
    B_lo, B_hi = _make_subpixel_envelope(B_c, rad=env_rad)
    cur_gx, cur_gy = _grad_xy_luma(cur_c)
    B_gx, B_gy = _grad_xy_luma(B_c)
    grad_rad = min(0.20, env_rad * 0.35)
    Bgx_lo, Bgx_hi = _make_subpixel_envelope(B_gx, rad=grad_rad)
    Bgy_lo, Bgy_hi = _make_subpixel_envelope(B_gy, rad=grad_rad)

    def _combine_grad(dgx: np.ndarray, dgy: np.ndarray) -> np.ndarray:
        if grad_mismatch:
            return np.hypot(dgx, dgy)
        return 0.5 * (dgx + dgy)

    # 1. Direct color + gradient background distance
    d_col_raw = _bt_envelope_distance(cur_c, B_lo, B_hi)
    d_grad_raw = _combine_grad(
        _bt_envelope_distance_1d(cur_gx, Bgx_lo, Bgx_hi),
        _bt_envelope_distance_1d(cur_gy, Bgy_lo, Bgy_hi),
    )
    d_raw = np.maximum(d_col_raw, d_grad_raw * 1.35)

    # Optimal local scalar gain lam = (cur . B) / (B . B + eps), spatially smoothed
    dot_cb = cur_c[:, :, 0] * B_c[:, :, 0] + cur_c[:, :, 1] * B_c[:, :, 1] + cur_c[:, :, 2] * B_c[:, :, 2]
    dot_bb = B_c[:, :, 0] * B_c[:, :, 0] + B_c[:, :, 1] * B_c[:, :, 1] + B_c[:, :, 2] * B_c[:, :, 2] + 36.0
    lam_raw = np.clip(dot_cb / dot_bb, 0.18, 1.25).astype(np.float32)
    lam_sm = cv2.boxFilter(lam_raw, cv2.CV_32F, (5, 5), borderType=cv2.BORDER_REPLICATE)

    # Fix 3: Shadow-invariant local gradient structure consistency
    if grad_mismatch:
        cur_gmag = cv2.boxFilter(np.hypot(cur_gx, cur_gy), cv2.CV_32F, (5, 5), borderType=cv2.BORDER_REPLICATE)
        B_gmag = cv2.boxFilter(np.hypot(B_gx, B_gy), cv2.CV_32F, (5, 5), borderType=cv2.BORDER_REPLICATE)
        g_dot = cv2.boxFilter(cur_gx * B_gx + cur_gy * B_gy, cv2.CV_32F, (5, 5), borderType=cv2.BORDER_REPLICATE)
        g_nc = np.sqrt(cv2.boxFilter(cur_gx * cur_gx + cur_gy * cur_gy, cv2.CV_32F, (5, 5), borderType=cv2.BORDER_REPLICATE) + 4.0)
        g_nb = np.sqrt(cv2.boxFilter(B_gx * B_gx + B_gy * B_gy, cv2.CV_32F, (5, 5), borderType=cv2.BORDER_REPLICATE) + 4.0)
        cos_g = g_dot / (g_nc * g_nb)
        dir_bad = np.clip((0.65 - cos_g) / 0.50, 0.0, 1.0)

        def _struct_penalty(lam_map: np.ndarray) -> np.ndarray:
            exp_g = B_gmag * lam_map
            tex_loss = np.maximum(0.0, exp_g - cur_gmag * 1.15)
            return np.maximum(tex_loss * 1.8, exp_g * dir_bad * 1.5)
    else:
        _struct_penalty = None

    # 2. Mild AE/lighting-compensated distance
    lam_mild = np.clip(lam_sm, 0.80, 1.18)
    lm3 = lam_mild[:, :, None]
    d_mild_grad = _combine_grad(
        _bt_envelope_distance_1d(cur_gx, Bgx_lo * lam_mild, Bgx_hi * lam_mild),
        _bt_envelope_distance_1d(cur_gy, Bgy_lo * lam_mild, Bgy_hi * lam_mild),
    )
    d_mild = np.maximum(_bt_envelope_distance(cur_c, B_lo * lm3, B_hi * lm3), d_mild_grad * 1.35)
    if _struct_penalty is not None:
        d_mild = np.maximum(d_mild, _struct_penalty(lam_mild))

    # 3. Deep shadow-compensated distance (heavy train shadow on textured rail/ballast)
    lam_deep = np.clip(lam_sm, 0.20, 1.18)
    ld3 = lam_deep[:, :, None]
    d_deep_col = _bt_envelope_distance(cur_c, B_lo * ld3, B_hi * ld3)
    d_deep_grad = _combine_grad(
        _bt_envelope_distance_1d(cur_gx, Bgx_lo * lam_deep, Bgx_hi * lam_deep),
        _bt_envelope_distance_1d(cur_gy, Bgy_lo * lam_deep, Bgy_hi * lam_deep),
    )
    d_deep_raw = np.maximum(d_deep_col, d_deep_grad * 1.35)
    if _struct_penalty is not None:
        d_deep_raw = np.maximum(d_deep_raw, _struct_penalty(lam_deep))
    d_deep = d_deep_raw / np.maximum(np.sqrt(lam_deep), 0.55)

    if prev_roi is not None:
        if abs(prev_ddx) > 0.03 or abs(prev_ddy) > 0.03:
            prev_c = _crop_shifted_core(prev_roi, cx0, core_w, prev_ddx, prev_ddy)
        else:
            prev_c = np.ascontiguousarray(prev_roi[:, cx0:cx1])
        p_lo, p_hi = _make_subpixel_envelope(prev_c, rad=env_rad)
        d_static = _bt_envelope_distance(cur_c, p_lo, p_hi)

        shift_move = -w if direction == 1 else +w
        prev_moved_c = _crop_shifted_core(prev_roi, cx0, core_w, shift_move + prev_ddx, prev_ddy)
        pm_lo, pm_hi = _make_subpixel_envelope(prev_moved_c, rad=env_rad)
        d_move = _bt_envelope_distance(cur_c, pm_lo, pm_hi)

        inv_l = np.minimum(1.0 / np.maximum(lam_deep, 0.25), 2.5)
        d_static_n = d_static * inv_l
        d_move_n = d_move * inv_l

        still_w = np.clip((14.0 - d_static_n) / 8.0, 0.0, 1.0)
        if strict_shadow:
            # Fix 2: Remove the motion-blind tex_bg_w bypass; require genuine non-moving motion evidence.
            non_moving_w = np.clip(((d_move_n - d_static_n) - 3.0) / 7.0, 0.0, 1.0)
            deep_shadow_ok = still_w * non_moving_w

            lam_tight = np.clip(lam_sm, 0.90, 1.12)
            lt3 = lam_tight[:, :, None]
            d_tight_grad = _combine_grad(
                _bt_envelope_distance_1d(cur_gx, Bgx_lo * lam_tight, Bgx_hi * lam_tight),
                _bt_envelope_distance_1d(cur_gy, Bgy_lo * lam_tight, Bgy_hi * lam_tight),
            )
            d_mild_tight = np.maximum(_bt_envelope_distance(cur_c, B_lo * lt3, B_hi * lt3), d_tight_grad * 1.35)
            if _struct_penalty is not None:
                d_mild_tight = np.maximum(d_mild_tight, _struct_penalty(lam_tight))
            d_mild_use = d_mild_tight * (1.0 - non_moving_w) + d_mild * non_moving_w

            d_eff = d_raw * (1.0 - still_w) + np.minimum(d_raw, d_mild_use * 1.05) * still_w
            d_eff = d_eff * (1.0 - deep_shadow_ok) + np.minimum(d_eff, d_deep * 1.10) * deep_shadow_ok
        else:
            b_tex = np.abs(B_gx) + np.abs(B_gy)
            non_moving_w = np.clip(((d_move_n - d_static_n) - 3.0) / 8.0, 0.0, 1.0)
            tex_bg_w = np.clip((b_tex - 6.0) / 10.0, 0.0, 1.0)
            deep_shadow_ok = still_w * np.maximum(non_moving_w, tex_bg_w * np.clip((10.0 - d_deep) / 6.0, 0.0, 1.0))

            d_eff = d_raw * (1.0 - still_w) + np.minimum(d_raw, d_mild * 1.05) * still_w
            d_eff = d_eff * (1.0 - deep_shadow_ok) + np.minimum(d_eff, d_deep * 1.10) * deep_shadow_ok
    else:
        d_eff = np.minimum(d_raw, d_mild * 1.05)

    denom = max(1e-3, fg_high - fg_low)
    alpha = np.clip((d_eff - fg_low) / denom, 0.0, 1.0).astype(np.float32)

    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    a_open = cv2.morphologyEx(alpha, cv2.MORPH_OPEN, k3)
    alpha = np.where((alpha < 0.65) & (a_open < 0.15), a_open, alpha)

    bg_w = (1.0 - alpha).astype(np.float32)
    b_luma = (B_c[:, :, 0] + B_c[:, :, 1] + B_c[:, :, 2]) * (1.0 / 3.0)
    w_pix = bg_w * np.maximum(b_luma, 8.0)
    num_row = np.sum(w_pix * lam_deep, axis=1)
    den_row = np.sum(w_pix, axis=1)
    lam_row = (num_row + 80.0 * 1.0) / (den_row + 80.0)
    lam_row = cv2.GaussianBlur(lam_row.reshape(-1, 1), (1, 11), 0).ravel()
    lam_row = np.clip(lam_row, 0.20, 1.18)

    bg_streak = (B_bar * lam_row[:, None]).astype(np.float32)
    return bg_streak, alpha, cx0


def build_four_way_compare(
    orig: np.ndarray,
    opt3: Optional[np.ndarray],
    opt1: np.ndarray,
    fg_mask: np.ndarray,
    crops: List[Tuple[str, int, int, int, int]],
) -> np.ndarray:
    """Create 1:1 visual montage: [Original | Option 3 | Option 1 | Option 1 FG Mask]."""
    rows_imgs = []
    for title, y0, y1, x0, x1 in crops:
        y0, y1 = max(0, y0), min(opt1.shape[0], y1)
        x0, x1 = max(0, x0), min(opt1.shape[1], x1)
        panels = [(orig[y0:y1, x0:x1].copy(), f"{title} - ORIGINAL")]
        if opt3 is not None and opt3.shape[:2] == opt1.shape[:2]:
            panels.append((opt3[y0:y1, x0:x1].copy(), f"{title} - OPTION 3"))
        panels.append((opt1[y0:y1, x0:x1].copy(), f"{title} - OPTION 1 (VIDEO BG)"))
        panels.append((cv2.cvtColor(fg_mask[y0:y1, x0:x1], cv2.COLOR_GRAY2BGR), f"{title} - OPT1 FG MASK"))

        sep = np.full((y1 - y0, 6, 3), (40, 220, 255), dtype=np.uint8)
        row_parts = []
        for idx, (panel, label) in enumerate(panels):
            if idx > 0:
                row_parts.append(sep)
            cv2.rectangle(panel, (8, 8), (min(panel.shape[1] - 8, 560), 44), (0, 0, 0), -1)
            cv2.putText(panel, label, (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (255, 255, 255), 2, cv2.LINE_AA)
            row_parts.append(panel)
        rows_imgs.append(np.hstack(row_parts))

    h_sep = np.full((8, rows_imgs[0].shape[1], 3), (40, 220, 255), dtype=np.uint8)
    stacked = []
    for i, r in enumerate(rows_imgs):
        if i > 0:
            stacked.append(h_sep)
        stacked.append(r)
    return np.vstack(stacked)


def build_fix_compare(
    orig: np.ndarray,
    baseline: np.ndarray,
    fixed: np.ndarray,
    fixed_mask: np.ndarray,
    fix_label: str,
    crops: List[Tuple[str, int, int, int, int]],
) -> np.ndarray:
    """Create 4-panel montage for one optimization: [Original | Baseline OPT1 | Fix | Fix FG Mask]."""
    rows_imgs = []
    for title, y0, y1, x0, x1 in crops:
        y0, y1 = max(0, y0), min(fixed.shape[0], y1)
        x0, x1 = max(0, x0), min(fixed.shape[1], x1)
        panels = [
            (orig[y0:y1, x0:x1].copy(), f"{title} - ORIGINAL"),
            (baseline[y0:y1, x0:x1].copy(), f"{title} - BASELINE OPT1"),
            (fixed[y0:y1, x0:x1].copy(), f"{title} - {fix_label}"),
            (cv2.cvtColor(fixed_mask[y0:y1, x0:x1], cv2.COLOR_GRAY2BGR), f"{title} - {fix_label} MASK"),
        ]
        sep = np.full((y1 - y0, 6, 3), (40, 220, 255), dtype=np.uint8)
        row_parts = []
        for idx, (panel, label) in enumerate(panels):
            if idx > 0:
                row_parts.append(sep)
            cv2.rectangle(panel, (8, 8), (min(panel.shape[1] - 8, 620), 44), (0, 0, 0), -1)
            cv2.putText(panel, label, (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2, cv2.LINE_AA)
            row_parts.append(panel)
        rows_imgs.append(np.hstack(row_parts))

    h_sep = np.full((8, rows_imgs[0].shape[1], 3), (40, 220, 255), dtype=np.uint8)
    stacked = []
    for i, r in enumerate(rows_imgs):
        if i > 0:
            stacked.append(h_sep)
        stacked.append(r)
    return np.vstack(stacked)


def build_ablation_closeup(
    variants: List[Tuple[str, np.ndarray]],
    crops: List[Tuple[str, int, int, int, int, int]],
) -> np.ndarray:
    """Create zoomed side-by-side montage across all variants.

    Each crop entry is (title, y0, y1, x0, x1, zoom).
    """
    rows_imgs = []
    h_img, w_img = variants[0][1].shape[:2]
    for title, y0, y1, x0, x1, zoom in crops:
        y0, y1 = max(0, y0), min(h_img, y1)
        x0, x1 = max(0, x0), min(w_img, x1)
        out_h = (y1 - y0) * zoom
        out_w = (x1 - x0) * zoom
        sep = np.full((out_h, 6, 3), (40, 220, 255), dtype=np.uint8)
        row_parts = []
        for idx, (vname, img) in enumerate(variants):
            if idx > 0:
                row_parts.append(sep)
            patch = img[y0:y1, x0:x1]
            if zoom > 1:
                patch = cv2.resize(patch, (out_w, out_h), interpolation=cv2.INTER_NEAREST)
            else:
                patch = patch.copy()
            label = f"{title} ({zoom}x) - {vname}"
            cv2.rectangle(patch, (6, 6), (min(out_w - 6, 560), 40), (0, 0, 0), -1)
            cv2.putText(patch, label, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
            row_parts.append(patch)
        rows_imgs.append(np.hstack(row_parts))

    max_w = max(r.shape[1] for r in rows_imgs)
    padded_rows = []
    for r in rows_imgs:
        if r.shape[1] < max_w:
            pad = np.zeros((r.shape[0], max_w - r.shape[1], 3), dtype=np.uint8)
            r = np.hstack([r, pad])
        padded_rows.append(r)

    h_sep = np.full((8, max_w, 3), (40, 220, 255), dtype=np.uint8)
    stacked = []
    for i, r in enumerate(padded_rows):
        if i > 0:
            stacked.append(h_sep)
        stacked.append(r)
    return np.vstack(stacked)


def print_ablation_metrics(
    raw_img: np.ndarray,
    results: List[Tuple[str, np.ndarray, np.ndarray]],
    w_ref: float,
) -> None:
    """Print objective periodic-artifact & hole metrics on key train-body and background ROIs."""
    rois = [
        ("Loco Skirt Lower (body, y=1480-1520)", 1480, 1520, 17000, 17900),
        ("Wagon Bottom Rib (body, y=1460-1540)", 1460, 1540, 10900, 11900),
        ("Wagon Mid Wall   (body, y=1260-1300)", 1260, 1300, 11000, 11900),
        ("Loco Bogie Gaps  (mix,  y=1560-1700)", 1560, 1700, 16950, 18050),
        ("Wagon Bogie Gaps (mix,  y=1560-1700)", 1560, 1700, 10850, 11950),
        ("Empty Rail+Fence (bg,   y=1460-1760)", 1460, 1760, 18500, 19500),
    ]
    print("\n=== Ablation Quantitative Metrics (Harmonic RMS at T = w/1..4, lower is smoother) ===")
    for name, y0, y1, x0, x1 in rois:
        xs = np.arange(x1 - x0, dtype=np.float32)
        cs = [np.exp(-2j * np.pi * (k / w_ref) * xs) for k in range(1, 5)]

        def harm_rms(img: np.ndarray) -> float:
            g = img[y0:y1, x0:x1].astype(np.float32).mean(axis=2)
            g = g - g.mean(axis=1, keepdims=True)
            return float(sum(np.abs(g @ c * (2.0 / len(xs))).mean() ** 2 for c in cs) ** 0.5)

        parts = [f"RAW={harm_rms(raw_img):.2f}"]
        for tag, img, msk in results:
            holes = float((msk[y0:y1, x0:x1] < 250).mean()) * 100.0
            parts.append(f"{tag}={harm_rms(img):.2f}(hole:{holes:.1f}%)")
        print(f"  {name:38s} | " + " | ".join(parts))


def run_option1_scan(
    manifest_path: str,
    max_cols: int = 20000,
    fg_low: float = 7.0,
    fg_high: float = 18.0,
    env_rad: float = 0.55,
    track_tremor: bool = True,
    hole_fill: bool = False,
    strict_shadow: bool = False,
    grad_mismatch: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Run Option 1 streaming scan on the first ``max_cols`` columns of the video."""
    raw_disp, variants, m, _ = run_option1_variants(
        manifest_path,
        variant_specs=[("run", hole_fill, strict_shadow, grad_mismatch)],
        max_cols=max_cols,
        fg_low=fg_low,
        fg_high=fg_high,
        env_rad=env_rad,
        track_tremor=track_tremor,
    )
    out_disp, mask_disp = variants["run"]
    return raw_disp, out_disp, mask_disp, m


def run_option1_variants(
    manifest_path: str,
    variant_specs: List[Tuple[str, bool, bool, bool]],
    max_cols: int = 20000,
    fg_low: float = 7.0,
    fg_high: float = 18.0,
    env_rad: float = 0.55,
    track_tremor: bool = True,
) -> Tuple[np.ndarray, dict, dict, float]:
    """Single-pass scan evaluating multiple (name, hole_fill, strict_shadow, grad_mismatch) configs."""
    with open(manifest_path, "r", encoding="utf-8") as f:
        m = json.load(f)

    params = m["params"]
    video_path = params["video_path"]
    position = int(params["position"])
    direction = int(m.get("direction_effective", params.get("direction", 1)))
    interp_name = params.get("interpolation", "cubic")
    interp = INTERP_FLAGS[interp_name]
    obj_mask = tuple(params["mask"]) if params.get("mask") else None

    if params.get("mode") == "adaptive":
        segs = [(int(s), abs(float(w))) for s, w in params["segments"]]
    else:
        segs = [(0, abs(float(params["width"])))]
    sched = WidthSchedule(segs)
    w_max = sched.max_width()

    planner_count = StripPlanner(sched, direction)
    cols_est = 0
    n_frames = 0
    while cols_est < max_cols and n_frames < int(m["frames_processed"]):
        _, n, _ = planner_count.next(n_frames)
        cols_est += n
        n_frames += 1

    fw = int(m["video"]["width"])
    fh = int(m["video"]["height"])
    pad = int(math.ceil(w_max)) + 16
    roi_x0 = max(0, position - pad)
    roi_x1 = min(fw, position + int(math.ceil(w_max)) + pad)
    pos_local = position - roi_x0

    print(f"Stage 1: Building slit background model on x=[{roi_x0}, {roi_x1}) ({roi_x1 - roi_x0}px wide)...")
    t0 = time.perf_counter()
    B_roi, ref_gray_strips, rois, picked = build_slit_background(
        video_path, roi_x0, roi_x1, max_frames=n_frames, obj_mask=obj_mask, position=position,
    )
    print(f"  Picked {len(picked)} quiet background frames (e.g. {picked[:8]}), built B_roi in {time.perf_counter() - t0:.2f}s")

    b_bar_cache = {}
    def get_b_bar(ww: float) -> np.ndarray:
        key = round(ww, 4)
        arr = b_bar_cache.get(key)
        if arr is None:
            arr = _exact_period_mean_row(B_roi, float(pos_local), ww)
            b_bar_cache[key] = arr
        return arr

    compute_keys, need_bg = [], {}
    for _, hf, ss, gm in variant_specs:
        k = (ss, gm)
        if k not in need_bg:
            compute_keys.append(k)
            need_bg[k] = False
        if hf:
            need_bg[k] = True

    print(f"Stage 2: Single-pass scan for {len(variant_specs)} variant(s) ({len(compute_keys)} compute pass(es)), {n_frames} frames -> {max_cols} cols...")
    t1 = time.perf_counter()
    planner = StripPlanner(sched, direction)
    raw_growth = np.empty((fh, max_cols, 3), dtype=np.uint8)
    out_map = {k: np.empty((fh, max_cols, 3), dtype=np.uint8) for k in compute_keys}
    alpha_map = {k: np.empty((fh, max_cols), dtype=np.float32) for k in compute_keys}
    bg_map = {k: np.empty((fh, max_cols, 3), dtype=np.uint8) for k in compute_keys if need_bg[k]}
    fill, w_sum, w_cnt, max_tremor = 0, 0.0, 0, 0.0

    cap, _ = open_capture(video_path, DecoderConfig(kind="software"))
    prev_roi: Optional[np.ndarray] = None
    prev_dx, prev_dy = 0.0, 0.0
    roi_w = roi_x1 - roi_x0
    try:
        for fidx, avf in enumerate(cap.iter_frames()):
            if fidx >= n_frames:
                break
            phase, n, ww = planner.next(fidx)
            if n <= 0:
                continue
            w_sum += ww
            w_cnt += 1

            rf = RawFrame.from_av_frame(avf, cap.rotation)
            slit_patch, ox, _ = rf.crop_bgr(roi_x0, 0, roi_x1, fh)
            off = roi_x0 - ox
            cur_u8 = slit_patch[:, off:off + roi_w]
            cur_roi = cur_u8.astype(np.float32)

            if track_tremor:
                dx, dy = _estimate_micro_shift(ref_gray_strips, rf, rois)
                max_tremor = max(max_tremor, math.hypot(dx, dy))
            else:
                dx, dy = 0.0, 0.0

            B_bar = get_b_bar(ww)
            B_bar_t = _shift_subpixel(B_bar[:, None, :], 0.0, -dy)[:, 0, :] if abs(dy) > 0.03 else B_bar
            x0_local = chunk_source_start(position, phase, direction, feather=0) - roi_x0
            raw_strip = sample_strip(cur_u8, x0_local, n, interp)
            raw_f = raw_strip.astype(np.float32)
            take = min(n, max_cols - fill)
            raw_growth[:, fill:fill + take] = (raw_strip[:, ::-1] if direction == 1 else raw_strip)[:, :take]

            for k in compute_keys:
                ss, gm = k
                bg_streak, alpha_core, core_x0 = compute_strip_alpha_and_clean(
                    cur_roi, prev_roi, prev_dx - dx, prev_dy - dy,
                    B_roi, dx, dy, B_bar_t, pos_local, ww, direction,
                    fg_low=fg_low, fg_high=fg_high, env_rad=env_rad,
                    strict_shadow=ss, grad_mismatch=gm,
                )
                a_strip = sample_strip(alpha_core[:, :, None], x0_local - core_x0, n, cv2.INTER_LINEAR)
                a_strip = np.clip(a_strip[:, :, 0] if a_strip.ndim == 3 else a_strip, 0.0, 1.0).astype(np.float32)
                o_strip = np.clip(raw_f * a_strip[:, :, None] + bg_streak[:, None, :] * (1.0 - a_strip[:, :, None]) + 0.5, 0, 255).astype(np.uint8)
                if direction == 1:
                    o_strip, a_strip = o_strip[:, ::-1], a_strip[:, ::-1]
                out_map[k][:, fill:fill + take] = o_strip[:, :take]
                alpha_map[k][:, fill:fill + take] = a_strip[:, :take]
                if k in bg_map:
                    bg_map[k][:, fill:fill + take] = np.clip(bg_streak + 0.5, 0, 255).astype(np.uint8)[:, None, :]

            prev_roi, prev_dx, prev_dy = cur_roi, dx, dy
            fill += take
            if fill >= max_cols:
                break
    finally:
        cap.release()

    dt = time.perf_counter() - t1
    print(f"  Scanned {fill} cols in {dt:.2f}s ({n_frames / dt:.1f} fps), max_tremor={max_tremor:.2f}px")

    w_ref = w_sum / max(1, w_cnt)
    flip = (direction == 1)
    raw_disp = np.ascontiguousarray(raw_growth[:, :fill][:, ::-1] if flip else raw_growth[:, :fill])
    results = {}
    for name, hf, ss, gm in variant_specs:
        k = (ss, gm)
        a_disp = np.ascontiguousarray(alpha_map[k][:, :fill][:, ::-1] if flip else alpha_map[k][:, :fill])
        if hf:
            t_hf = time.perf_counter()
            bg_disp = np.ascontiguousarray(bg_map[k][:, :fill][:, ::-1] if flip else bg_map[k][:, :fill])
            a_fixed = apply_mask_hole_fill(a_disp, w_ref)
            out_disp, mask_disp = recomposite_with_alpha(raw_disp, bg_disp, a_fixed)
            print(f"  [{name}] Applied panorama hole-fill in {time.perf_counter() - t_hf:.2f}s")
        else:
            out_disp = np.ascontiguousarray(out_map[k][:, :fill][:, ::-1] if flip else out_map[k][:, :fill])
            mask_disp = np.clip(a_disp * 255.0 + 0.5, 0, 255).astype(np.uint8)
        results[name] = (out_disp, mask_disp)
    return raw_disp, results, m, w_ref


def main() -> None:
    ap = argparse.ArgumentParser(description="Option 1 source-side slit background removal prototype.")
    ap.add_argument("--manifest", required=True, help="Path to manifest.json from a video_scanner run")
    ap.add_argument("--max-cols", type=int, default=20000, help="Number of panorama columns to scan (20000 = tile 10)")
    ap.add_argument("--out-dir", default=None, help="Output directory (defaults to manifest directory)")
    ap.add_argument("--fg-low", type=float, default=7.0, help="Diff <= fg_low -> 100%% background")
    ap.add_argument("--fg-high", type=float, default=18.0, help="Diff >= fg_high -> 100%% foreground")
    ap.add_argument("--env-rad", type=float, default=0.55, help="Sub-pixel Birchfield-Tomasi envelope radius")
    ap.add_argument("--no-tremor", action="store_true", help="Disable per-frame micro-tremor tracking")
    ap.add_argument("--hole-fill", action="store_true", help="Fix 1: panorama hole filling + narrow notch bridge")
    ap.add_argument("--strict-shadow", action="store_true", help="Fix 2: remove tex_bg_w bypass; require motion evidence")
    ap.add_argument("--grad-mismatch", action="store_true", help="Fix 3: Euclidean grad + shadow-invariant structure penalty")
    ap.add_argument("--ablation", action="store_true", help="Run Baseline + Fix 1/2/3 in one pass and save comparison images")
    ap.add_argument("--quality", type=int, default=100, help="Output JPEG quality")
    args = ap.parse_args()

    manifest_path = os.path.abspath(args.manifest)
    out_dir = os.path.abspath(args.out_dir) if args.out_dir else os.path.dirname(manifest_path)

    crops = [
        ("Loco Bogies & Wheel Gaps", 1280, 1880, 16950, 18050),
        ("Loco Nose + Coupler + Rail", 1280, 1880, 17900, 19000),
        ("Wagon Bogie + Gaps + Container", 820, 1880, 10850, 11950),
        ("Pantograph + 9600kW", 450, 1520, 17150, 18250),
    ]

    if args.ablation:
        specs = [
            ("base", False, False, False),
            ("fix1_holefill", True, False, False),
            ("fix2_strict_shadow", False, True, False),
            ("fix3_grad_mismatch", False, False, True),
        ]
        raw_img, variants, m, w_ref = run_option1_variants(
            manifest_path, specs, max_cols=args.max_cols, fg_low=args.fg_low,
            fg_high=args.fg_high, env_rad=args.env_rad, track_tremor=not args.no_tremor,
        )
        stem = os.path.splitext(os.path.basename(m["params"]["video_path"]))[0]
        base_img, base_mask = variants["base"]

        fix_meta = [
            ("fix1_holefill", "FIX1 (HOLE FILL)"),
            ("fix2_strict_shadow", "FIX2 (STRICT SHADOW)"),
            ("fix3_grad_mismatch", "FIX3 (GRAD MISMATCH)"),
        ]
        metric_rows = [("BASE", base_img, base_mask)]
        closeup_variants = [("ORIGINAL", raw_img), ("BASELINE", base_img)]

        for key, label in fix_meta:
            img, msk = variants[key]
            full_path = os.path.join(out_dir, f"{stem}_10_opt1_{key}.jpg")
            comp_path = os.path.join(out_dir, f"{stem}_10_opt1_{key}_compare.jpg")
            write_jpeg(full_path, img, quality=args.quality)
            write_jpeg(comp_path, build_fix_compare(raw_img, base_img, img, msk, label, crops), quality=95)
            print(f"Saved: {full_path} (fg_ratio={float((msk >= 128).mean()) * 100.0:.1f}%)")
            print(f"Saved: {comp_path}")
            metric_rows.append((key.split("_")[0].upper(), img, msk))
            closeup_variants.append((label, img))

        closeup_crops = [
            ("Loco Skirt Lower", 1420, 1580, 17150, 17650, 2),
            ("Wagon Bottom Rib", 1400, 1580, 11050, 11550, 2),
            ("Loco Bogie & Gaps", 1500, 1780, 17100, 17850, 1),
            ("Wagon Bogie & Gaps", 1500, 1780, 10950, 11700, 1),
            ("Loco Nose & Fence", 1360, 1680, 17950, 18650, 1),
        ]
        closeup_path = os.path.join(out_dir, f"{stem}_10_opt1_fixes_closeup.jpg")
        write_jpeg(closeup_path, build_ablation_closeup(closeup_variants, closeup_crops), quality=95)
        print(f"Saved: {closeup_path}")
        print_ablation_metrics(raw_img, metric_rows, w_ref)
        return

    raw_img, opt1_img, fg_mask, m = run_option1_scan(
        manifest_path, max_cols=args.max_cols, fg_low=args.fg_low, fg_high=args.fg_high,
        env_rad=args.env_rad, track_tremor=not args.no_tremor,
        hole_fill=args.hole_fill, strict_shadow=args.strict_shadow, grad_mismatch=args.grad_mismatch,
    )

    stem = os.path.splitext(os.path.basename(m["params"]["video_path"]))[0]
    tags = [t for t, on in [("fix1", args.hole_fill), ("fix2", args.strict_shadow), ("fix3", args.grad_mismatch)] if on]
    suffix = ("_" + "_".join(tags)) if tags else ""

    out_path = os.path.join(out_dir, f"{stem}_10_opt1{suffix}_bg.jpg")
    mask_path = os.path.join(out_dir, f"{stem}_10_opt1{suffix}_fg_mask.jpg")
    write_jpeg(out_path, opt1_img, quality=args.quality)
    write_jpeg(mask_path, fg_mask, quality=92)
    print(f"Saved: {out_path} (fg_ratio={float((fg_mask >= 128).mean()) * 100.0:.1f}%)")
    print(f"Saved: {mask_path}")

    opt3_path = os.path.join(out_dir, f"{stem}_10_deperiod.jpg")
    opt3_img = read_image(opt3_path) if os.path.isfile(opt3_path) else None
    if opt3_img is not None and opt3_img.shape[:2] == opt1_img.shape[:2]:
        comp_path = os.path.join(out_dir, f"{stem}_10_opt1{suffix}_vs_opt3.jpg")
        write_jpeg(comp_path, build_four_way_compare(raw_img, opt3_img, opt1_img, fg_mask, crops), quality=95)
        print(f"Saved: {comp_path}")


if __name__ == "__main__":
    main()





