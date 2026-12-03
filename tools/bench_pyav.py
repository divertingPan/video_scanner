"""Benchmark Plan B (PyAV decode + crop-before-color-convert) vs current OpenCV path.

Usage (from v040/):
    python -m tools.bench_pyav
    python -m tools.bench_pyav ../DSCF2440_1.mov --frames 600 --cx0 231 --cx1 258 --gpu-mon
"""
from __future__ import annotations

import argparse
import os
import queue
import subprocess
import sys
import threading
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
V040 = os.path.dirname(HERE)
ROOT = os.path.dirname(V040)
if V040 not in sys.path:
    sys.path.insert(0, V040)

import av  # noqa: E402
from av.codec.hwaccel import HWAccel, hwdevices_available  # noqa: E402

from core.config import DecoderConfig  # noqa: E402
from core.hwaccel import _enum_dxgi_adapters  # noqa: E402


def _open_cv_capture(video: str, dec: DecoderConfig):
    if dec.kind == "d3d11" and hasattr(cv2, "CAP_PROP_HW_ACCELERATION"):
        params = [cv2.CAP_PROP_HW_ACCELERATION, getattr(cv2, "VIDEO_ACCELERATION_D3D11", 2)]
        if dec.device >= 0:
            params += [cv2.CAP_PROP_HW_DEVICE, int(dec.device)]
        cap = cv2.VideoCapture(video, cv2.CAP_FFMPEG, params)
        if cap.isOpened() and int(cap.get(cv2.CAP_PROP_HW_ACCELERATION)) != 0:
            return cap, True
        cap.release()
    return cv2.VideoCapture(video), False


def _list_cv_decoders() -> List[DecoderConfig]:
    opts = [DecoderConfig("software", -1, "Software (CPU)")]
    if sys.platform.startswith("win"):
        for idx, name, _vid in _enum_dxgi_adapters():
            opts.append(DecoderConfig("d3d11", idx, f"D3D11 · {name}"))
    return opts


class NvidiaDecMonitor:
    """Sample nvidia-smi dmon (dec / sm %) while a benchmark runs."""

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self._proc: Optional[subprocess.Popen] = None
        self.dec_samples: List[int] = []
        self.sm_samples: List[int] = []

    def __enter__(self) -> "NvidiaDecMonitor":
        if not self.enabled:
            return self
        try:
            self._proc = subprocess.Popen(
                ["nvidia-smi", "dmon", "-s", "u", "-d", "1"],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
            )
        except Exception:
            self._proc = None
        return self

    def __exit__(self, *exc) -> None:
        if self._proc is None:
            return
        try:
            self._proc.terminate()
            out, _ = self._proc.communicate(timeout=3)
        except Exception:
            try:
                self._proc.kill()
            except Exception:
                pass
            return
        for line in out.splitlines():
            parts = line.strip().split()
            if len(parts) >= 5 and parts[1].isdigit() and parts[4].isdigit():
                self.sm_samples.append(int(parts[1]))
                self.dec_samples.append(int(parts[4]))

    def summary(self) -> str:
        if not self.enabled or not self.dec_samples:
            return "n/a"
        decs = self.dec_samples[1:] if len(self.dec_samples) > 1 else self.dec_samples
        sms = self.sm_samples[1:] if len(self.sm_samples) > 1 else self.sm_samples
        return f"dec={sum(decs)/len(decs):4.1f}%(max {max(decs):2d}%) sm={sum(sms)/len(sms):3.0f}%"


def bench_opencv(video: str, dec: DecoderConfig, n_frames: int,
                 cx0: int, cx1: int, gpu_mon: bool = False):
    cap, hw_active = _open_cv_capture(video, dec)
    if not cap.isOpened():
        return f"OpenCV | {dec.label}", 0.0, None, "open failed"
    ok, first = cap.read()
    if not ok:
        cap.release()
        return f"OpenCV | {dec.label}", 0.0, None, "read failed"
    first_strip = np.ascontiguousarray(first[:, cx0:cx1])
    with NvidiaDecMonitor(gpu_mon) as mon:
        t0 = time.perf_counter()
        n = 0
        for _ in range(n_frames):
            ok, frame = cap.read()
            if not ok:
                break
            _strip = np.ascontiguousarray(frame[:, cx0:cx1])
            n += 1
        dt = time.perf_counter() - t0
    cap.release()
    note = f"hw={hw_active}" + (f" | {mon.summary()}" if gpu_mon else "")
    return f"OpenCV | {dec.label}", (n / dt if dt > 0 else 0.0), first_strip, note


def _open_pyav(video: str, hw_type: Optional[str] = None, device: Optional[int] = None):
    kwargs = {}
    if hw_type:
        kwargs["hwaccel"] = HWAccel(
            device_type=hw_type,
            device=str(device) if device is not None else None,
            allow_software_fallback=False,
        )
    container = av.open(video, **kwargs)
    stream = container.streams.video[0]
    if not hw_type:
        stream.thread_type = "AUTO"
    return container, stream


def _build_crop_graph(frame: av.VideoFrame, stream, ex0: int, ex1: int) -> av.filter.Graph:
    graph = av.filter.Graph()
    src = graph.add_buffer(
        width=frame.width, height=frame.height,
        format=frame.format, time_base=stream.time_base,
    )
    # Use even-aligned bounds so 4:2:0 chroma subsampling never silently shrinks width
    crop = graph.add("crop", f"w={ex1 - ex0}:h={frame.height}:x={ex0}:y=0")
    fmt = graph.add("format", "pix_fmts=bgr24")
    sink = graph.add("buffersink")
    src.link_to(crop)
    crop.link_to(fmt)
    fmt.link_to(sink)
    graph.configure()
    return graph


def _crop_yuv_plane_to_bgr(frame: av.VideoFrame, cx0: int, cx1: int) -> np.ndarray:
    """Slice NV12/YUV420P planes first, then cvtColor only the narrow strip."""
    fmt = frame.format.name
    h, w = frame.height, frame.width
    ex0 = cx0 & ~1
    ex1 = min(w, (cx1 + 1) & ~1)
    ew = ex1 - ex0
    pad_l = cx0 - ex0
    out_w = cx1 - cx0

    if fmt in ("nv12", "nv21"):
        y_s = frame.planes[0].line_size
        uv_s = frame.planes[1].line_size
        y2d = np.frombuffer(frame.planes[0], np.uint8).reshape(h, y_s)[:, ex0:ex1]
        uv2d = np.frombuffer(frame.planes[1], np.uint8).reshape(h // 2, uv_s)[:, ex0:ex1]
        nv12 = np.empty((h + h // 2, ew), np.uint8)
        nv12[:h, :] = y2d
        nv12[h:, :] = uv2d
        code = cv2.COLOR_YUV2BGR_NV12 if fmt == "nv12" else cv2.COLOR_YUV2BGR_NV21
        bgr = cv2.cvtColor(nv12, code)
        return np.ascontiguousarray(bgr[:, pad_l:pad_l + out_w])

    if fmt in ("yuv420p", "yuvj420p"):
        y_s, u_s, v_s = (frame.planes[i].line_size for i in range(3))
        y2d = np.frombuffer(frame.planes[0], np.uint8).reshape(h, y_s)[:, ex0:ex1]
        u2d = np.frombuffer(frame.planes[1], np.uint8).reshape(h // 2, u_s)[:, ex0 // 2:ex1 // 2]
        v2d = np.frombuffer(frame.planes[2], np.uint8).reshape(h // 2, v_s)[:, ex0 // 2:ex1 // 2]
        i420 = np.empty((h + h // 2, ew), np.uint8)
        i420[:h, :] = y2d
        half = (h // 2) * (ew // 2)
        uv = i420[h:, :].ravel()
        uv[:half] = u2d.ravel()
        uv[half:2 * half] = v2d.ravel()
        bgr = cv2.cvtColor(i420, cv2.COLOR_YUV2BGR_I420)
        return np.ascontiguousarray(bgr[:, pad_l:pad_l + out_w])

    return np.ascontiguousarray(frame.to_ndarray(format="bgr24")[:, cx0:cx1])


def _extract_y_gray(frame: av.VideoFrame) -> np.ndarray:
    fmt = frame.format.name
    if fmt in ("nv12", "nv21", "yuv420p", "yuvj420p", "yuv422p", "yuv444p", "gray"):
        h, w = frame.height, frame.width
        return np.frombuffer(frame.planes[0], np.uint8).reshape(h, frame.planes[0].line_size)[:, :w]
    return frame.to_ndarray(format="gray")


def bench_pyav_decode_only(video: str, label: str, hw_type: Optional[str],
                           device: Optional[int], n_frames: int, gpu_mon: bool = False):
    try:
        container, stream = _open_pyav(video, hw_type, device)
    except Exception as e:
        return label, 0.0, f"init err: {e}"
    try:
        it = container.decode(stream)
        first = next(it)
        fmt_name = first.format.name
        with NvidiaDecMonitor(gpu_mon) as mon:
            t0 = time.perf_counter()
            n = 0
            for _ in it:
                n += 1
                if n >= n_frames:
                    break
            dt = time.perf_counter() - t0
        note = f"fmt={fmt_name}" + (f" | {mon.summary()}" if gpu_mon else "")
        return label, (n / dt if dt > 0 else 0.0), note
    except Exception as e:
        return label, 0.0, f"err: {e}"
    finally:
        container.close()


def bench_pyav_filter(video: str, label: str, hw_type: Optional[str], device: Optional[int],
                      n_frames: int, cx0: int, cx1: int, gpu_mon: bool = False):
    try:
        container, stream = _open_pyav(video, hw_type, device)
    except Exception as e:
        return label, 0.0, None, f"init err: {e}"
    try:
        it = container.decode(stream)
        first = next(it)
        fmt_name = first.format.name
        ex0 = cx0 & ~1
        ex1 = min(first.width, (cx1 + 1) & ~1)
        pad_l = cx0 - ex0
        out_w = cx1 - cx0
        graph = _build_crop_graph(first, stream, ex0, ex1)
        graph.push(first)
        first_strip = np.ascontiguousarray(graph.pull().to_ndarray(format="bgr24")[:, pad_l:pad_l + out_w])
        with NvidiaDecMonitor(gpu_mon) as mon:
            t0 = time.perf_counter()
            n = 0
            for frame in it:
                graph.push(frame)
                bgr = graph.pull().to_ndarray(format="bgr24")
                _strip = bgr[:, pad_l:pad_l + out_w]
                n += 1
                if n >= n_frames:
                    break
            dt = time.perf_counter() - t0
        note = f"fmt={fmt_name}" + (f" | {mon.summary()}" if gpu_mon else "")
        return label, (n / dt if dt > 0 else 0.0), first_strip, note
    except Exception as e:
        return label, 0.0, None, f"err: {e}"
    finally:
        container.close()


def bench_pyav_plane_crop(video: str, label: str, hw_type: Optional[str], device: Optional[int],
                          n_frames: int, cx0: int, cx1: int, gpu_mon: bool = False):
    try:
        container, stream = _open_pyav(video, hw_type, device)
    except Exception as e:
        return label, 0.0, None, f"init err: {e}"
    try:
        it = container.decode(stream)
        first = next(it)
        fmt_name = first.format.name
        first_strip = _crop_yuv_plane_to_bgr(first, cx0, cx1)
        with NvidiaDecMonitor(gpu_mon) as mon:
            t0 = time.perf_counter()
            n = 0
            for frame in it:
                _strip = _crop_yuv_plane_to_bgr(frame, cx0, cx1)
                n += 1
                if n >= n_frames:
                    break
            dt = time.perf_counter() - t0
        note = f"fmt={fmt_name}" + (f" | {mon.summary()}" if gpu_mon else "")
        return label, (n / dt if dt > 0 else 0.0), first_strip, note
    except Exception as e:
        return label, 0.0, None, f"err: {e}"
    finally:
        container.close()


def bench_pyav_pipelined(video: str, label: str, hw_type: Optional[str], device: Optional[int],
                         n_frames: int, cx0: int, cx1: int, gpu_mon: bool = False):
    """2-stage pipeline: thread 1 decodes AVFrame -> queue -> thread 2 slices YUV & cvtColor."""
    try:
        container, stream = _open_pyav(video, hw_type, device)
    except Exception as e:
        return label, 0.0, f"init err: {e}"
    q: "queue.Queue[Optional[av.VideoFrame]]" = queue.Queue(maxsize=16)
    err: List[BaseException] = []
    fmt_box: List[str] = []

    def producer():
        try:
            it = container.decode(stream)
            first = next(it)
            fmt_box.append(first.format.name)
            cnt = 0
            for frame in it:
                q.put(frame)
                cnt += 1
                if cnt >= n_frames:
                    break
        except BaseException as e:
            err.append(e)
        finally:
            q.put(None)

    try:
        th = threading.Thread(target=producer, daemon=True)
        with NvidiaDecMonitor(gpu_mon) as mon:
            t0 = time.perf_counter()
            th.start()
            n = 0
            while True:
                fr = q.get()
                if fr is None:
                    break
                _strip = _crop_yuv_plane_to_bgr(fr, cx0, cx1)
                n += 1
            th.join()
            dt = time.perf_counter() - t0
        if err:
            return label, 0.0, f"err: {err[0]}"
        fmt_name = fmt_box[0] if fmt_box else "?"
        note = f"fmt={fmt_name}" + (f" | {mon.summary()}" if gpu_mon else "")
        return label, (n / dt if dt > 0 else 0.0), note
    finally:
        container.close()


def bench_pyav_cuvid_crop(video: str, n_frames: int, cx0: int, cx1: int, gpu_mon: bool = False):
    """Bonus probe: check if PyAV's FFmpeg build supports *_cuvid GPU-side crop."""
    label = "PyAV   | *_cuvid (GPU-side crop)"
    try:
        with av.open(video) as probe:
            vs = probe.streams.video[0]
            w, cname = vs.width, vs.codec_context.name
        cuvid_name = f"{cname}_cuvid"
        if cuvid_name not in av.codecs_available:
            return label, 0.0, None, f"{cuvid_name} unavailable"
        ex0 = cx0 & ~1
        ex1 = min(w, (cx1 + 1) & ~1)
        container = av.open(video)
        stream = container.streams.video[0]
        ctx = av.Codec(cuvid_name, "r").create()
        ctx.extradata = stream.codec_context.extradata
        ctx.options = {"crop": f"0x0x{ex0}x{w - ex1}", "surfaces": "16"}
        ctx.open()
    except Exception as e:
        return label, 0.0, None, f"init err: {e}"
    try:
        first_strip = None
        actual_shape = "?"
        n, t0 = 0, None
        with NvidiaDecMonitor(gpu_mon) as mon:
            for pkt in container.demux(stream):
                for fr in ctx.decode(pkt):
                    if first_strip is None:
                        actual_shape = f"{fr.width}x{fr.height}/{fr.format.name}"
                        bgr = fr.to_ndarray(format="bgr24")
                        first_strip = np.ascontiguousarray(bgr[:, (cx0 - ex0):(cx0 - ex0 + cx1 - cx0)])
                        t0 = time.perf_counter()
                        continue
                    _bgr = fr.to_ndarray(format="bgr24")
                    n += 1
                    if n >= n_frames:
                        break
                if n >= n_frames:
                    break
            dt = (time.perf_counter() - t0) if t0 is not None else 0.0
        note = f"out={actual_shape}" + (f" | {mon.summary()}" if gpu_mon else "")
        return label, (n / dt if dt > 0 else 0.0), first_strip, note
    except Exception as e:
        return label, 0.0, None, f"err: {e}"
    finally:
        container.close()


def bench_stab_prep_opencv(video: str, dec: DecoderConfig, n_frames: int, detect_width: int = 960):
    cap, _ = _open_cv_capture(video, dec)
    ok, first = cap.read()
    if not ok:
        cap.release()
        return 0.0
    h, w = first.shape[:2]
    scale = min(1.0, detect_width / float(w))
    small_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    t0 = time.perf_counter()
    n = 0
    for _ in range(n_frames):
        ok, f = cap.read()
        if not ok:
            break
        small = cv2.resize(f, small_size, interpolation=cv2.INTER_AREA) if scale < 1.0 else f
        _gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        n += 1
    dt = time.perf_counter() - t0
    cap.release()
    return n / dt if dt > 0 else 0.0


def bench_stab_prep_pyav(video: str, hw_type: Optional[str], device: Optional[int],
                         n_frames: int, detect_width: int = 960):
    try:
        container, stream = _open_pyav(video, hw_type, device)
    except Exception:
        return 0.0
    try:
        it = container.decode(stream)
        first = next(it)
        w, h = first.width, first.height
        scale = min(1.0, detect_width / float(w))
        small_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
        t0 = time.perf_counter()
        n = 0
        for frame in it:
            y = _extract_y_gray(frame)
            _small = cv2.resize(y, small_size, interpolation=cv2.INTER_AREA) if scale < 1.0 else y
            n += 1
            if n >= n_frames:
                break
        dt = time.perf_counter() - t0
        return n / dt if dt > 0 else 0.0
    finally:
        container.close()


def compare_strips(ref: Optional[np.ndarray], cand: Optional[np.ndarray]) -> str:
    if ref is None or cand is None:
        return "n/a"
    if ref.shape != cand.shape:
        return f"SHAPE MISMATCH {ref.shape} vs {cand.shape}"
    d = np.abs(ref.astype(np.int16) - cand.astype(np.int16))
    return f"max_diff={int(d.max()):2d} mean={d.mean():.2f}"


def main() -> None:
    default_video = os.path.join(ROOT, "DSCF2440_1.mov")
    ap = argparse.ArgumentParser(description="Benchmark Plan B (PyAV) vs OpenCV decoding.")
    ap.add_argument("video", nargs="?", default=default_video, help="Path to test video")
    ap.add_argument("--frames", type=int, default=600, help="Frames per benchmark case")
    ap.add_argument("--cx0", type=int, default=231, help="Strip crop x0 (inclusive)")
    ap.add_argument("--cx1", type=int, default=258, help="Strip crop x1 (exclusive)")
    ap.add_argument("--gpu-mon", action="store_true", help="Sample nvidia-smi dmon dec%% during tests")
    ap.add_argument("--section", type=str, default="1,2,3,4,5,6,7",
                    help="Comma-separated section numbers to run (e.g. 1,3,4)")
    args = ap.parse_args()
    sections = {s.strip() for s in args.section.split(",") if s.strip()}

    if not os.path.isfile(args.video):
        print(f"ERROR: video not found: {args.video}")
        sys.exit(1)

    print("=" * 102)
    print(f"Video     : {args.video}")
    print(f"Frames    : {args.frames} | Strip crop x=[{args.cx0}, {args.cx1}) (width={args.cx1 - args.cx0}px)")
    print(f"OpenCV    : {cv2.__version__}")
    print(f"PyAV      : {av.__version__} | hwdevices_available={hwdevices_available()}")
    cuvid_codecs = sorted(c for c in av.codecs_available if "cuvid" in c)
    print(f"CUVID decs: {cuvid_codecs if cuvid_codecs else '(none)'}")
    with av.open(args.video) as c:
        vs = c.streams.video[0]
        cc = vs.codec_context
        print(f"Stream    : {vs.width}x{vs.height} codec={cc.name} pix_fmt={cc.pix_fmt} "
              f"fps={float(vs.average_rate or 0):.2f} frames={vs.frames}")
    print("=" * 102)

    ref_strip = None
    cv_decs = _list_cv_decoders()
    if "1" in sections:
        print("\n[1] OpenCV Baselines (cap.read + strip crop)", flush=True)
        print("-" * 102, flush=True)
        for dec in cv_decs:
            lbl, fps, strip, note = bench_opencv(args.video, dec, args.frames, args.cx0, args.cx1, args.gpu_mon)
            if ref_strip is None and strip is not None:
                ref_strip = strip
            print(f"{lbl:50s} | {fps:7.1f} fps | {note:30s} | {compare_strips(ref_strip, strip)}", flush=True)
    elif sections & {"3", "4", "6"}:
        # Grab reference frame 0 from OpenCV for pixel diff verification
        cap, _ = _open_cv_capture(args.video, cv_decs[0])
        ok, first = cap.read()
        if ok:
            ref_strip = np.ascontiguousarray(first[:, args.cx0:args.cx1])
        cap.release()

    pyav_configs = [
        ("PyAV   | Software (CPU, AUTO threads)", None, None),
        ("PyAV   | D3D11VA device=0 (AMD iGPU)", "d3d11va", 0),
        ("PyAV   | D3D11VA device=1 (RTX 3050)", "d3d11va", 1),
        ("PyAV   | D3D12VA device=1 (RTX 3050)", "d3d12va", 1),
        ("PyAV   | CUDA    device=0 (RTX 3050)", "cuda", 0),
    ]

    if "2" in sections:
        print("\n[2] PyAV Decode-Only Ceiling (frames in CPU RAM, no crop / no BGR)", flush=True)
        print("-" * 102, flush=True)
        for lbl, hw, dev in pyav_configs:
            name, fps, note = bench_pyav_decode_only(args.video, lbl, hw, dev, args.frames, args.gpu_mon)
            print(f"{name:50s} | {fps:7.1f} fps | {note}", flush=True)

    if "3" in sections:
        print("\n[3] PyAV Plan B-1: libavfilter (crop -> bgr24, 100% pixel-format generic)", flush=True)
        print("-" * 102, flush=True)
        for lbl, hw, dev in pyav_configs:
            name, fps, strip, note = bench_pyav_filter(
                args.video, lbl, hw, dev, args.frames, args.cx0, args.cx1, args.gpu_mon
            )
            print(f"{name:50s} | {fps:7.1f} fps | {note:30s} | {compare_strips(ref_strip, strip)}", flush=True)

    if "4" in sections:
        print("\n[4] PyAV Plan B-2: YUV plane slice -> cv2.cvtColor (strip only)", flush=True)
        print("-" * 102, flush=True)
        for lbl, hw, dev in pyav_configs:
            name, fps, strip, note = bench_pyav_plane_crop(
                args.video, lbl, hw, dev, args.frames, args.cx0, args.cx1, args.gpu_mon
            )
            print(f"{name:50s} | {fps:7.1f} fps | {note:30s} | {compare_strips(ref_strip, strip)}", flush=True)

    if "5" in sections:
        print("\n[5] PyAV Plan B-3: 2-Thread Pipelined (Decode thread -> Plane-crop thread)", flush=True)
        print("-" * 102, flush=True)
        for lbl, hw, dev in [
            ("PyAV   | Software (pipelined)", None, None),
            ("PyAV   | D3D11VA device=1 (pipelined)", "d3d11va", 1),
            ("PyAV   | CUDA    device=0 (pipelined)", "cuda", 0),
        ]:
            name, fps, note = bench_pyav_pipelined(
                args.video, lbl, hw, dev, args.frames, args.cx0, args.cx1, args.gpu_mon
            )
            print(f"{name:50s} | {fps:7.1f} fps | {note}", flush=True)

    if "6" in sections:
        print("\n[6] Bonus Probe: PyAV *_cuvid GPU-side crop (zero external exe)", flush=True)
        print("-" * 102, flush=True)
        name, fps, strip, note = bench_pyav_cuvid_crop(args.video, args.frames, args.cx0, args.cx1, args.gpu_mon)
        print(f"{name:50s} | {fps:7.1f} fps | {note:30s} | {compare_strips(ref_strip, strip)}", flush=True)

    if "7" in sections:
        print("\n[7] Stabilizer Prep Simulation (decode -> 960px grayscale)", flush=True)
        print("-" * 102, flush=True)
        n_stab = min(args.frames, 400)
        for dec in cv_decs:
            fps = bench_stab_prep_opencv(args.video, dec, n_stab)
            print(f"{'OpenCV | ' + dec.label + ' (read+resize+gray)':50s} | {fps:7.1f} fps", flush=True)
        for lbl, hw, dev in [
            ("PyAV   | Software (Y-plane + resize)", None, None),
            ("PyAV   | D3D11VA device=1 (Y-plane + resize)", "d3d11va", 1),
            ("PyAV   | CUDA    device=0 (Y-plane + resize)", "cuda", 0),
        ]:
            fps = bench_stab_prep_pyav(args.video, hw, dev, n_stab)
            print(f"{lbl:50s} | {fps:7.1f} fps", flush=True)


if __name__ == "__main__":
    main()


