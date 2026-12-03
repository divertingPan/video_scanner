"""Prototype for Option 3: Periodicity-Gated Exact-w Non-Negative De-Periodization.

Removes periodic static-background artifacts from video_scanner stitched panoramas
WITHOUT FFT Gibbs ringing or foreground color bleeding.

Usage example:
    python v040/tools/test_deperiod.py ^
        --image DSCF2440_1/DSCF2440_1_10.jpg ^
        --manifest DSCF2440_1/manifest.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import List, Tuple

import cv2
import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_V040_DIR = os.path.dirname(_THIS_DIR)
if _V040_DIR not in sys.path:
    sys.path.insert(0, _V040_DIR)

from core.config import WidthSchedule
from core.subpixel import StripPlanner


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


def build_tile_width_runs(manifest_path: str, tile_filename: str) -> List[Tuple[int, int, float]]:
    """Replay StripPlanner from manifest.json and return [(x0, x1, w), ...] for one tile."""
    with open(manifest_path, "r", encoding="utf-8") as f:
        m = json.load(f)

    params = m["params"]
    direction = int(m.get("direction_effective", params.get("direction", 1)))
    total_frames = int(m["frames_processed"])
    pano_w = int(m["panorama_width"])

    if params.get("mode") == "adaptive":
        segs = [(int(s), abs(float(w))) for s, w in params["segments"]]
    else:
        segs = [(0, abs(float(params["width"])))]

    sched = WidthSchedule(segs)
    planner = StripPlanner(sched, direction)

    tiles = m["tiles"]
    target_base = os.path.basename(tile_filename).lower()
    disp_x0 = 0
    tile_w = None
    for t in tiles:
        tw = int(t["width"])
        if os.path.basename(t["file"]).lower() == target_base:
            tile_w = tw
            break
        disp_x0 += tw
    if tile_w is None:
        raise ValueError(f"Tile '{tile_filename}' not found in manifest: {manifest_path}")
    disp_x1 = disp_x0 + tile_w

    growth_runs: List[Tuple[int, int, float]] = []
    g_pos = 0
    for fidx in range(total_frames):
        _, n, w = planner.next(fidx)
        if n <= 0:
            continue
        if growth_runs and abs(growth_runs[-1][2] - w) < 1e-6:
            s0, _, ww = growth_runs[-1]
            growth_runs[-1] = (s0, g_pos + n, ww)
        else:
            growth_runs.append((g_pos, g_pos + n, w))
        g_pos += n

    disp_runs: List[Tuple[int, int, float]] = []
    for g0, g1, w in growth_runs:
        dx0, dx1 = (pano_w - g1, pano_w - g0) if direction == 1 else (g0, g1)
        ix0 = max(dx0, disp_x0) - disp_x0
        ix1 = min(dx1, disp_x1) - disp_x0
        if ix1 > ix0:
            disp_runs.append((ix0, ix1, w))

    disp_runs.sort(key=lambda r: r[0])
    merged: List[Tuple[int, int, float]] = []
    for x0, x1, w in disp_runs:
        if merged and merged[-1][1] == x0 and abs(merged[-1][2] - w) < 1e-6:
            merged[-1] = (merged[-1][0], x1, w)
        else:
            merged.append((x0, x1, w))
    return merged


def exact_box_kernel_1d(w: float) -> np.ndarray:
    """Symmetric, strictly non-negative 1D box kernel of exact fractional width ``w``."""
    if w <= 1.0:
        return np.array([1.0], dtype=np.float32)
    r = 0.5 * w
    k_rad = int(math.floor(r + 0.5))
    js = np.arange(-k_rad, k_rad + 1, dtype=np.float64)
    lo = np.maximum(js - 0.5, -r)
    hi = np.minimum(js + 0.5, r)
    weights = np.maximum(0.0, hi - lo)
    weights /= weights.sum()
    return weights.astype(np.float32)


def _build_envelope(
    img: np.ndarray,
    jitter_y: float = 1.0,
    jitter_x: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Precompute shift-invariant (lo, hi) envelope ONCE per chunk (zero peak-shaving).

    For fractional shifts rounded to ``round(k * w)``, a 3-pixel horizontal neighborhood
    ``{-1, 0, +1}`` around ``round(k * w)`` always brackets ``[k*w - 0.5, k*w + 0.5]``
    with exact un-interpolated pixels.
    """
    lo = img.copy()
    hi = img.copy()

    # Horizontal envelope (exact integer taps, no bilinear peak attenuation)
    if jitter_x > 0.0:
        rad_x = max(1, int(math.ceil(jitter_x + 0.5)))
        kh = np.ones((1, 2 * rad_x + 1), dtype=np.uint8)
        lo = cv2.erode(lo, kh, borderType=cv2.BORDER_REPLICATE)
        hi = cv2.dilate(hi, kh, borderType=cv2.BORDER_REPLICATE)

    # Vertical envelope within [-jitter_y, +jitter_y]
    if jitter_y >= 1.0:
        k_h = int(round(jitter_y)) * 2 + 1
        kv = np.ones((k_h, 1), dtype=np.uint8)
        lo = cv2.erode(lo, kv, borderType=cv2.BORDER_REPLICATE)
        hi = cv2.dilate(hi, kv, borderType=cv2.BORDER_REPLICATE)
    elif jitter_y > 0.0:
        b = float(jitter_y)
        lo_u = np.empty_like(lo)
        lo_u[1:] = (1.0 - b) * lo[1:] + b * lo[:-1]
        lo_u[0] = lo[0]
        lo_d = np.empty_like(lo)
        lo_d[:-1] = (1.0 - b) * lo[:-1] + b * lo[1:]
        lo_d[-1] = lo[-1]
        hi_u = np.empty_like(hi)
        hi_u[1:] = (1.0 - b) * hi[1:] + b * hi[:-1]
        hi_u[0] = hi[0]
        hi_d = np.empty_like(hi)
        hi_d[:-1] = (1.0 - b) * hi[:-1] + b * hi[1:]
        hi_d[-1] = hi[-1]
        np.minimum(lo, lo_u, out=lo)
        np.minimum(lo, lo_d, out=lo)
        np.maximum(hi, hi_u, out=hi)
        np.maximum(hi, hi_d, out=hi)

    return lo, hi


def _envelope_diff_at_shift(
    img: np.ndarray,
    lo_env: np.ndarray,
    hi_env: np.ndarray,
    dx_int: int,
    buf_a: np.ndarray,
    buf_b: np.ndarray,
) -> np.ndarray:
    """Zero-copy shifted distance from ``img(y, x)`` to ``[lo_env, hi_env](y, x + dx_int)``."""
    h, w = img.shape[:2]
    diff = np.empty((h, w), dtype=np.float32)

    def _calc(a: np.ndarray, lo: np.ndarray, hi: np.ndarray, out_2d: np.ndarray) -> None:
        sub_w = a.shape[1]
        ba = buf_a[:, :sub_w]
        bb = buf_b[:, :sub_w]
        np.subtract(a, hi, out=ba)
        np.subtract(lo, a, out=bb)
        np.maximum(ba, bb, out=ba)
        np.maximum(ba, 0.0, out=ba)
        # 0.5 * mean + 0.5 * max across BGR channels without extra 3D allocations
        b0, b1, b2 = ba[:, :, 0], ba[:, :, 1], ba[:, :, 2]
        np.add(b0, b1, out=out_2d)
        np.add(out_2d, b2, out=out_2d)
        out_2d *= (0.5 / 3.0)
        mx = bb[:, :, 0]
        np.maximum(b0, b1, out=mx)
        np.maximum(mx, b2, out=mx)
        mx *= 0.5
        np.add(out_2d, mx, out=out_2d)

    if dx_int == 0:
        _calc(img, lo_env, hi_env, diff)
        return diff
    if dx_int > 0:
        d = min(dx_int, w - 1)
        _calc(img[:, :w - d], lo_env[:, d:], hi_env[:, d:], diff[:, :w - d])
        diff[:, w - d:] = diff[:, w - d - 1:w - d]
    else:
        d = min(-dx_int, w - 1)
        _calc(img[:, d:], lo_env[:, :w - d], hi_env[:, :w - d], diff[:, d:])
        diff[:, :d] = diff[:, d:d + 1]
    return diff



def _one_sided_box_mean_1d(arr: np.ndarray, length: int, side: str) -> np.ndarray:
    length = max(1, int(length))
    if length == 1:
        return arr.copy()
    kernel = np.ones((1, length), dtype=np.float32) / float(length)
    anchor = (0, 0) if side == "right" else (length - 1, 0)
    return cv2.filter2D(arr, cv2.CV_32F, kernel, anchor=anchor, borderType=cv2.BORDER_REPLICATE)


def deperiod_chunk(
    chunk_bgr: np.ndarray,
    w: float,
    diff_low: float = 4.0,
    diff_high: float = 14.0,
    jitter_y: float = 1.0,
    jitter_x: float = 0.5,
    patch_frac: float = 0.45,
    periods: int = 4,
    refine_mask: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Process one chunk with constant strip width ``w``.

    Returns (out_bgr uint8, bg_prob float32 in [0, 1]).
    """
    h, cw = chunk_bgr.shape[:2]
    img = chunk_bgr.astype(np.float32)

    patch_len = max(3, int(round(w * patch_frac)))
    periods = max(1, int(periods))

    # Precompute shift-invariant (lo, hi) envelope ONCE per chunk
    lo_env, hi_env = _build_envelope(img, jitter_y=jitter_y, jitter_x=jitter_x)
    buf_a = np.empty_like(img)
    buf_b = np.empty_like(img)

    # Multi-period one-sided check: real static background repeats for >= 4 periods,
    # whereas accidental repeats on the object (e.g. '9600' = 4 digits) fail at 4w.
    err_L = np.zeros((h, cw), dtype=np.float32)
    err_R = np.zeros((h, cw), dtype=np.float32)
    for k in range(1, periods + 1):
        d = int(round(k * w))
        e_pix_L = _envelope_diff_at_shift(img, lo_env, hi_env, -d, buf_a, buf_b)
        e_pix_R = _envelope_diff_at_shift(img, lo_env, hi_env, +d, buf_a, buf_b)
        e_patch_L = _one_sided_box_mean_1d(e_pix_L, patch_len, side="left")
        e_patch_R = _one_sided_box_mean_1d(e_pix_R, patch_len, side="right")
        np.maximum(err_L, np.maximum(e_pix_L, e_patch_L), out=err_L)
        np.maximum(err_R, np.maximum(e_pix_R, e_patch_R), out=err_R)

    border = int(math.ceil(periods * w)) + 4
    if cw > 2 * border:
        err_L[:, :border] = err_R[:, :border]
        err_R[:, -border:] = err_L[:, -border:]

    err = np.minimum(err_L, err_R)

    denom = max(1e-3, diff_high - diff_low)
    bg_prob = np.clip((diff_high - err) / denom, 0.0, 1.0).astype(np.float32)
    bg_prob_L = np.clip((diff_high - err_L) / denom, 0.0, 1.0).astype(np.float32)
    bg_prob_R = np.clip((diff_high - err_R) / denom, 0.0, 1.0).astype(np.float32)

    if refine_mask:
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        bg_opened = cv2.morphologyEx(bg_prob, cv2.MORPH_OPEN, k3)
        bg_prob = np.minimum(bg_prob, np.maximum(bg_opened, bg_prob * 0.5))

    # Exact fractional-width non-negative box filter (zero ringing)
    kern = exact_box_kernel_1d(w)
    box_mean = cv2.sepFilter2D(
        img, cv2.CV_32F, kern, np.array([1.0], dtype=np.float32),
        borderType=cv2.BORDER_REPLICATE,
    )

    # Foreground-safe, side-locked boundary completion:
    # A centered window is valid iff its entire w-wide span is consistent background.
    # For pixels near an object edge, ONLY pull from the side(s) that actually matched
    # (prevents sky background from bleeding onto a flat-colored train nose and vice versa!).
    win_bg = cv2.sepFilter2D(
        bg_prob, cv2.CV_32F, kern, np.array([1.0], dtype=np.float32),
        borderType=cv2.BORDER_REPLICATE,
    )
    valid = win_bg >= 0.96

    cols = np.arange(cw, dtype=np.int32)[None, :]
    left_idx = np.maximum.accumulate(np.where(valid, cols, -1), axis=1)
    right_idx = np.minimum.accumulate(np.where(valid, cols, cw)[:, ::-1], axis=1)[:, ::-1]

    max_reach = int(math.ceil(2.5 * w)) + 4
    d_left = np.where(left_idx >= 0, cols - left_idx, max_reach + 1)
    d_right = np.where(right_idx < cw, right_idx - cols, max_reach + 1)
    # Lock allowed lookup side to the side(s) that matched periodically!
    allow_L = bg_prob_L >= 0.25
    allow_R = bg_prob_R >= 0.25
    has_left = (d_left <= max_reach) & allow_L
    has_right = (d_right <= max_reach) & allow_R

    rows = np.arange(h, dtype=np.int32)[:, None]
    val_l = box_mean[rows, np.clip(left_idx, 0, cw - 1)]
    val_r = box_mean[rows, np.clip(right_idx, 0, cw - 1)]

    # If neither locked side has a valid full-period neighbor within reach, keep original pixel!
    bg_smooth = img.copy()
    both = has_left & has_right
    only_l = has_left & (~has_right)
    only_r = (~has_left) & has_right

    dl_f = d_left.astype(np.float32)
    dr_f = d_right.astype(np.float32)
    blend_lr = (dr_f[:, :, None] * val_l + dl_f[:, :, None] * val_r) / np.maximum(dl_f + dr_f, 1.0)[:, :, None]

    bg_smooth = np.where(both[:, :, None], blend_lr, bg_smooth)
    bg_smooth = np.where(only_l[:, :, None], val_l, bg_smooth)
    bg_smooth = np.where(only_r[:, :, None], val_r, bg_smooth)
    bg_smooth = np.where(valid[:, :, None], box_mean, bg_smooth)

    g = bg_prob[:, :, None]
    out = img * (1.0 - g) + bg_smooth * g
    return np.clip(out + 0.5, 0, 255).astype(np.uint8), bg_prob

def process_image(
    img: np.ndarray,
    runs: List[Tuple[int, int, float]],
    chunk_width: int = 3072,
    **kwargs,
) -> Tuple[np.ndarray, np.ndarray]:
    """Process full tile in memory-friendly overlapping horizontal chunks."""
    h, full_w = img.shape[:2]
    out = np.empty_like(img)
    mask_u8 = np.empty((h, full_w), dtype=np.uint8)

    periods = max(1, int(kwargs.get("periods", 2)))
    for rx0, rx1, w in runs:
        margin = int(math.ceil((periods + 2.5) * w)) + 16
        pos = rx0
        while pos < rx1:
            sub_x0 = pos
            sub_x1 = min(rx1, pos + chunk_width)
            pad_x0 = max(0, sub_x0 - margin)
            pad_x1 = min(full_w, sub_x1 + margin)

            chunk = img[:, pad_x0:pad_x1]
            c_out, c_bg = deperiod_chunk(chunk, w, **kwargs)

            loc0 = sub_x0 - pad_x0
            loc1 = sub_x1 - pad_x0
            out[:, sub_x0:sub_x1] = c_out[:, loc0:loc1]
            mask_u8[:, sub_x0:sub_x1] = np.clip(c_bg[:, loc0:loc1] * 255.0 + 0.5, 0, 255).astype(np.uint8)
            pos = sub_x1

    return out, mask_u8


def build_comparison_sheet(
    orig: np.ndarray,
    proc: np.ndarray,
    bg_mask: np.ndarray,
    crops: List[Tuple[str, int, int, int, int]],
) -> np.ndarray:
    """Create a 1:1 visual comparison montage: [Original | De-periodized | BG Mask] per crop."""
    rows_imgs = []
    for title, y0, y1, x0, x1 in crops:
        y0, y1 = max(0, y0), min(orig.shape[0], y1)
        x0, x1 = max(0, x0), min(orig.shape[1], x1)
        c_orig = orig[y0:y1, x0:x1].copy()
        c_proc = proc[y0:y1, x0:x1].copy()
        c_mask = cv2.cvtColor(bg_mask[y0:y1, x0:x1], cv2.COLOR_GRAY2BGR)

        for panel, label in (
            (c_orig, f"{title} - ORIGINAL"),
            (c_proc, f"{title} - OPTION 3 (DE-PERIOD)"),
            (c_mask, f"{title} - BG MASK (white=bg, black=fg)"),
        ):
            cv2.rectangle(panel, (8, 8), (580, 44), (0, 0, 0), -1)
            cv2.putText(panel, label, (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)

        sep = np.full((y1 - y0, 6, 3), (40, 220, 255), dtype=np.uint8)
        rows_imgs.append(np.hstack([c_orig, sep, c_proc, sep, c_mask]))

    h_sep = np.full((8, rows_imgs[0].shape[1], 3), (40, 220, 255), dtype=np.uint8)
    stacked = []
    for i, r in enumerate(rows_imgs):
        if i > 0:
            stacked.append(h_sep)
        stacked.append(r)
    return np.vstack(stacked)


def main() -> None:
    ap = argparse.ArgumentParser(description="Option 3 de-periodization prototype for video_scanner.")
    ap.add_argument("--image", required=True, help="Path to stitched tile JPEG")
    ap.add_argument("--manifest", default=None, help="Path to manifest.json (auto-detected if omitted)")
    ap.add_argument("--width", type=float, default=None, help="Manual strip width override (ignores manifest)")
    ap.add_argument("--out-dir", default=None, help="Output directory (defaults to image's directory)")
    ap.add_argument("--diff-low", type=float, default=4.0, help="Error <= diff_low -> 100%% background")
    ap.add_argument("--diff-high", type=float, default=14.0, help="Error >= diff_high -> 100%% foreground")
    ap.add_argument("--jitter-y", type=float, default=1.0, help="Vertical jitter search radius in px")
    ap.add_argument("--jitter-x", type=float, default=0.5, help="Horizontal jitter search radius in px")
    ap.add_argument("--patch-frac", type=float, default=0.45, help="One-sided patch length as fraction of w")
    ap.add_argument("--periods", type=int, default=4, help="Consecutive periods required on at least one side")
    ap.add_argument("--quality", type=int, default=100, help="Output JPEG quality")
    ap.add_argument("--no-compare", action="store_true", help="Skip generating zoomed comparison sheet")
    args = ap.parse_args()

    img_path = os.path.abspath(args.image)
    out_dir = os.path.abspath(args.out_dir) if args.out_dir else os.path.dirname(img_path)
    stem = os.path.splitext(os.path.basename(img_path))[0]

    print(f"Loading {img_path} ...")
    t0 = time.perf_counter()
    img = read_image(img_path)
    h, w_img = img.shape[:2]
    print(f"  shape={w_img}x{h} loaded in {time.perf_counter() - t0:.2f}s")

    if args.width is not None:
        runs = [(0, w_img, float(args.width))]
        print(f"Using manual width: w={args.width}")
    else:
        manifest = args.manifest or os.path.join(os.path.dirname(img_path), "manifest.json")
        if not os.path.isfile(manifest):
            raise FileNotFoundError(f"manifest.json not found at {manifest}; pass --width or --manifest")
        runs = build_tile_width_runs(manifest, img_path)
        print(f"Resolved {len(runs)} width run(s) from manifest:")
        for x0, x1, ww in runs:
            print(f"  x=[{x0}, {x1}) -> w={ww:.4f} px")

    t1 = time.perf_counter()
    out, bg_mask = process_image(
        img, runs,
        diff_low=args.diff_low,
        diff_high=args.diff_high,
        jitter_y=args.jitter_y,
        jitter_x=args.jitter_x,
        patch_frac=args.patch_frac,
        periods=args.periods,
    )
    dt = time.perf_counter() - t1
    bg_ratio = float((bg_mask >= 128).mean()) * 100.0
    print(f"Processed in {dt:.2f}s ({w_img * h / dt / 1e6:.2f} MP/s), bg_ratio={bg_ratio:.1f}%")

    out_path = os.path.join(out_dir, f"{stem}_deperiod.jpg")
    mask_path = os.path.join(out_dir, f"{stem}_deperiod_mask.jpg")
    write_jpeg(out_path, out, quality=args.quality)
    write_jpeg(mask_path, bg_mask, quality=92)
    print(f"Saved: {out_path}")
    print(f"Saved: {mask_path}")

    if not args.no_compare and w_img >= 2000:
        if w_img >= 19000 and h >= 1900:
            crops = [
                ("Loco Nose + Pantograph + Rail", 450, 1920, 17300, 18900),
                ("Container + Wagon + Bogie", 750, 1920, 10800, 12400),
            ]
        else:
            cw = min(1400, w_img)
            crops = [("Center 1:1", 0, h, (w_img - cw) // 2, (w_img + cw) // 2)]
        comp = build_comparison_sheet(img, out, bg_mask, crops)
        comp_path = os.path.join(out_dir, f"{stem}_deperiod_compare.jpg")
        write_jpeg(comp_path, comp, quality=95)
        print(f"Saved: {comp_path}")


if __name__ == "__main__":
    main()


