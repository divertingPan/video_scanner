"""PyAV hardware / software decoder enumeration, opening, seeking and probing.

Decoding is powered by PyAV (FFmpeg C libraries) so decoded frames stay in
their native pixel format (YUV420P / NV12 / 10-bit / etc.) until cropped or
converted, avoiding OpenCV's mandatory full-frame CPU ``sws_scale`` bottleneck.
"""
from __future__ import annotations

import glob
import math
import os
import struct
import sys
import time
from dataclasses import dataclass
from typing import Iterator, List, Optional, Tuple

import av
import cv2
import numpy as np

from .config import DecoderConfig

try:
    from av.codec.hwaccel import HWAccel, hwdevices_available
except ImportError:  # pragma: no cover - PyAV < 14 fallback
    HWAccel = None  # type: ignore

    def hwdevices_available() -> List[str]:
        return []


_LEGACY_KIND_MAP = {
    "d3d11": "d3d11va",
    "avfoundation": "videotoolbox",
    "any": "auto",
}


def normalize_decoder(decoder: Optional[DecoderConfig]) -> DecoderConfig:
    """Map legacy OpenCV decoder kinds to PyAV equivalents."""
    if decoder is None:
        return DecoderConfig()
    kind = _LEGACY_KIND_MAP.get(decoder.kind.lower(), decoder.kind.lower())
    if kind == decoder.kind:
        return decoder
    return DecoderConfig(kind=kind, device=decoder.device, label=decoder.label)


def _available_hw_set() -> set[str]:
    try:
        return set(hwdevices_available())
    except Exception:
        return set()


# --------------------------------------------------------------------------- enumeration
def _enum_dxgi_adapters() -> List[Tuple[int, str, int]]:
    """Return [(adapter_index, description, vendor_id)] of hardware DXGI adapters (Windows)."""
    import ctypes
    from ctypes import wintypes

    class GUID(ctypes.Structure):
        _fields_ = [("Data1", ctypes.c_uint32), ("Data2", ctypes.c_uint16),
                    ("Data3", ctypes.c_uint16), ("Data4", ctypes.c_ubyte * 8)]

    class LUID(ctypes.Structure):
        _fields_ = [("LowPart", wintypes.DWORD), ("HighPart", wintypes.LONG)]

    class DXGI_ADAPTER_DESC1(ctypes.Structure):
        _fields_ = [("Description", ctypes.c_wchar * 128),
                    ("VendorId", ctypes.c_uint), ("DeviceId", ctypes.c_uint),
                    ("SubSysId", ctypes.c_uint), ("Revision", ctypes.c_uint),
                    ("DedicatedVideoMemory", ctypes.c_size_t),
                    ("DedicatedSystemMemory", ctypes.c_size_t),
                    ("SharedSystemMemory", ctypes.c_size_t),
                    ("AdapterLuid", LUID), ("Flags", ctypes.c_uint)]

    iid = GUID(0x770AAE78, 0xF26F, 0x4DBA,
               (ctypes.c_ubyte * 8)(0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87))
    dxgi = ctypes.WinDLL("dxgi")
    factory = ctypes.c_void_p()
    hr = dxgi.CreateDXGIFactory1(ctypes.byref(iid), ctypes.byref(factory))
    if hr != 0 or not factory:
        return []

    HRESULT = ctypes.c_long

    def vtbl(obj):
        return ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)))[0]

    release_t = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)
    enum1_t = ctypes.WINFUNCTYPE(HRESULT, ctypes.c_void_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p))
    desc1_t = ctypes.WINFUNCTYPE(HRESULT, ctypes.c_void_p, ctypes.POINTER(DXGI_ADAPTER_DESC1))

    out: List[Tuple[int, str, int]] = []
    try:
        enum1 = enum1_t(vtbl(factory)[12])
        i = 0
        while i < 16:
            adapter = ctypes.c_void_p()
            hr = enum1(factory, i, ctypes.byref(adapter))
            if hr != 0 or not adapter:
                break
            try:
                desc = DXGI_ADAPTER_DESC1()
                if desc1_t(vtbl(adapter)[10])(adapter, ctypes.byref(desc)) == 0:
                    if not (desc.Flags & 2):  # DXGI_ADAPTER_FLAG_SOFTWARE
                        out.append((i, desc.Description.strip(), int(desc.VendorId)))
            finally:
                release_t(vtbl(adapter)[2])(adapter)
            i += 1
    finally:
        release_t(vtbl(factory)[2])(factory)
    return out


def _enum_drm_nodes() -> List[Tuple[int, str, str]]:
    """Return [(index, node_path, label)] for Linux DRM render nodes."""
    vendors = {"0x8086": "Intel", "0x1002": "AMD", "0x10de": "NVIDIA"}
    out: List[Tuple[int, str, str]] = []
    for i, node in enumerate(sorted(glob.glob("/dev/dri/renderD*"))):
        name = os.path.basename(node)
        vendor = ""
        try:
            with open(f"/sys/class/drm/{name}/device/vendor") as f:
                v = f.read().strip()
                vendor = vendors.get(v, v)
        except OSError:
            pass
        out.append((i, node, f"{vendor} {name}".strip()))
    return out


def list_decoders() -> List[DecoderConfig]:
    """All decoder choices for the current platform (software first)."""
    opts = [DecoderConfig("software", -1, "Software (CPU)")]
    avail = _available_hw_set()
    if not avail or HWAccel is None:
        return opts

    if sys.platform == "darwin":
        if "videotoolbox" in avail:
            opts.append(DecoderConfig("videotoolbox", -1, "VideoToolbox (Hardware)"))
        return opts

    if sys.platform.startswith("win"):
        adapters: List[Tuple[int, str, int]] = []
        try:
            adapters = _enum_dxgi_adapters()
        except Exception:
            adapters = []
        if adapters:
            nv_idx = 0
            for idx, name, vendor_id in adapters:
                if "d3d12va" in avail:
                    opts.append(DecoderConfig("d3d12va", idx, f"D3D12VA · {name}"))
                if "d3d11va" in avail:
                    opts.append(DecoderConfig("d3d11va", idx, f"D3D11VA · {name}"))
                if "cuda" in avail and (vendor_id == 0x10DE or "nvidia" in name.lower()):
                    opts.append(DecoderConfig("cuda", nv_idx, f"CUDA · {name}"))
                    nv_idx += 1
        else:
            if "d3d12va" in avail:
                opts.append(DecoderConfig("d3d12va", -1, "D3D12VA (Hardware)"))
            if "d3d11va" in avail:
                opts.append(DecoderConfig("d3d11va", -1, "D3D11VA (Hardware)"))
            if "cuda" in avail:
                opts.append(DecoderConfig("cuda", 0, "CUDA (NVIDIA)"))
        return opts

    if "vaapi" in avail:
        for idx, _node, name in _enum_drm_nodes():
            opts.append(DecoderConfig("vaapi", idx, f"VAAPI · {name}"))
    if "cuda" in avail and os.path.exists("/dev/nvidia0"):
        opts.append(DecoderConfig("cuda", 0, "CUDA (NVIDIA)"))
    return opts


# --------------------------------------------------------------------------- rotation & strip filter
def detect_rotation(stream: av.video.stream.VideoStream,
                    frame: Optional[av.VideoFrame] = None) -> int:
    """Return clockwise display rotation in {0, 90, 180, 270}."""
    rot = None
    meta = getattr(stream, "metadata", None) or {}
    if "rotate" in meta:
        try:
            rot = int(round(float(meta["rotate"])))
        except (ValueError, TypeError):
            rot = None
    if rot is None and frame is not None:
        try:
            for sd in frame.side_data:
                if getattr(sd.type, "name", "") == "DISPLAYMATRIX":
                    raw = bytes(sd)
                    if len(raw) >= 36:
                        m = struct.unpack("<9i", raw[:36])
                        angle = -math.degrees(math.atan2(m[1] / 65536.0, m[0] / 65536.0))
                        rot = int(round(angle / 90.0)) * 90
                        break
        except Exception:
            pass
    if rot is None:
        return 0
    return (rot % 360) if (rot % 90 == 0) else 0


def rotate_ndarray(arr: np.ndarray, rotation: int) -> np.ndarray:
    """Apply clockwise rotation (0/90/180/270) to a 2D or 3D image array."""
    if rotation == 90:
        return cv2.rotate(arr, cv2.ROTATE_90_CLOCKWISE)
    if rotation == 180:
        return cv2.rotate(arr, cv2.ROTATE_180)
    if rotation == 270:
        return cv2.rotate(arr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return arr


def build_strip_filter(frame: av.VideoFrame, stream: av.video.stream.VideoStream,
                       cx0: int, cx1: int, rotation: int = 0) -> Tuple[av.filter.Graph, int, int]:
    """Build a format-agnostic libavfilter graph: crop (even-aligned) -> rotate -> bgr24.

    Returns ``(graph, pad_left, out_width)`` so the caller slices
    ``bgr[:, pad_left:pad_left + out_width]`` to get exact ``[cx0, cx1)`` columns
    in logical (post-rotation) coordinates.
    """
    raw_w, raw_h = frame.width, frame.height
    log_w = raw_h if rotation in (90, 270) else raw_w
    cx0 = max(0, min(int(cx0), log_w - 1))
    cx1 = max(cx0 + 1, min(int(cx1), log_w))
    out_w = cx1 - cx0

    if rotation == 0:
        rx0 = cx0 & ~1
        rx1 = min(raw_w, (cx1 + 1) & ~1)
        ry0, ry1 = 0, raw_h
        pad_l = cx0 - rx0
    elif rotation == 180:
        rx0 = (raw_w - cx1) & ~1
        rx1 = min(raw_w, (raw_w - cx0 + 1) & ~1)
        ry0, ry1 = 0, raw_h
        pad_l = rx1 - (raw_w - cx0)
    elif rotation == 90:
        rx0, rx1 = 0, raw_w
        ry0 = (raw_h - cx1) & ~1
        ry1 = min(raw_h, (raw_h - cx0 + 1) & ~1)
        pad_l = ry1 - (raw_h - cx0)
    else:  # 270 CW
        rx0, rx1 = 0, raw_w
        ry0 = cx0 & ~1
        ry1 = min(raw_h, (cx1 + 1) & ~1)
        pad_l = cx0 - ry0

    graph = av.filter.Graph()
    src = graph.add_buffer(
        width=raw_w, height=raw_h, format=frame.format, time_base=stream.time_base,
    )
    node = graph.add("crop", f"w={rx1 - rx0}:h={ry1 - ry0}:x={rx0}:y={ry0}")
    src.link_to(node)

    if rotation == 90:
        rnode = graph.add("transpose", "clock")
        node.link_to(rnode)
        node = rnode
    elif rotation == 270:
        rnode = graph.add("transpose", "cclock")
        node.link_to(rnode)
        node = rnode
    elif rotation == 180:
        hf = graph.add("hflip")
        vf = graph.add("vflip")
        node.link_to(hf)
        hf.link_to(vf)
        node = vf

    fmt = graph.add("format", "pix_fmts=bgr24")
    sink = graph.add("buffersink")
    node.link_to(fmt)
    fmt.link_to(sink)
    graph.configure()
    return graph, int(pad_l), int(out_w)


# --------------------------------------------------------------------------- opening & capture
@dataclass
class DecodeInfo:
    requested: str
    hw_active: bool
    fell_back: bool
    message: str = ""


def _resolve_hw_device(kind: str, device: int) -> Optional[str]:
    if device < 0:
        return None
    if kind == "vaapi":
        nodes = _enum_drm_nodes()
        if 0 <= device < len(nodes):
            return nodes[device][1]
        return f"/dev/dri/renderD{128 + device}"
    return str(device)


def _hw_candidates(decoder: DecoderConfig) -> List[Tuple[str, Optional[str]]]:
    avail = _available_hw_set()
    if HWAccel is None or not avail or decoder.kind == "software":
        return []
    if decoder.kind == "auto":
        order = ("videotoolbox", "d3d12va", "d3d11va", "cuda", "vaapi")
        return [(k, None) for k in order if k in avail]
    if decoder.kind in avail:
        return [(decoder.kind, _resolve_hw_device(decoder.kind, decoder.device))]
    return []


def _open_raw_container(path: str, hw_type: Optional[str] = None,
                        hw_device: Optional[str] = None) -> Tuple[av.container.InputContainer, av.video.stream.VideoStream]:
    kwargs = {}
    if hw_type and HWAccel is not None:
        kwargs["hwaccel"] = HWAccel(
            device_type=hw_type,
            device=hw_device,
            allow_software_fallback=False,
        )
    container = av.open(path, **kwargs)
    if not container.streams.video:
        container.close()
        raise IOError(f"no video stream in {path}")
    stream = container.streams.video[0]
    if not hw_type:
        stream.thread_type = "AUTO"
    return container, stream


class PyAVCapture:
    """Unified PyAV video reader with validated hardware fallback, rotation and seeking."""

    def __init__(self, path: str, decoder: Optional[DecoderConfig] = None):
        self.path = path
        self.decoder = normalize_decoder(decoder)
        self.container: Optional[av.container.InputContainer] = None
        self.stream: Optional[av.video.stream.VideoStream] = None
        self._iter: Optional[Iterator[av.VideoFrame]] = None
        self._first_frame: Optional[av.VideoFrame] = None
        self._first_consumed = False
        self._first_pts: int = 0
        self._next_index: int = 0
        self.rotation: int = 0
        self.raw_width: int = 0
        self.raw_height: int = 0
        self.width: int = 0
        self.height: int = 0
        self.fps: float = 0.0
        self.total_frames: int = 0
        self.codec_name: str = ""
        self.decode_info = DecodeInfo(self.decoder.label, False, False, "")
        self._open()

    def _init_from_opened(self, container: av.container.InputContainer,
                          stream: av.video.stream.VideoStream,
                          first: av.VideoFrame,
                          info: DecodeInfo) -> None:
        self.container = container
        self.stream = stream
        self._first_frame = first
        self._first_consumed = False
        self._first_pts = int(first.pts) if first.pts is not None else int(stream.start_time or 0)
        self._next_index = 0
        self.rotation = detect_rotation(stream, first)
        self.raw_width = int(first.width)
        self.raw_height = int(first.height)
        if self.rotation in (90, 270):
            self.width, self.height = self.raw_height, self.raw_width
        else:
            self.width, self.height = self.raw_width, self.raw_height
        rate = stream.average_rate or stream.guessed_rate
        self.fps = float(rate) if rate else 0.0
        n = int(stream.frames or 0)
        if n <= 0 and stream.duration and stream.time_base and self.fps > 0:
            n = int(round(float(stream.duration * stream.time_base) * self.fps))
        self.total_frames = max(0, n)
        self.codec_name = str(stream.codec_context.name or "")
        self.decode_info = info

    def _open(self) -> None:
        dec = self.decoder
        candidates = _hw_candidates(dec)
        last_err = ""
        for hw_type, hw_dev in candidates:
            c = None
            try:
                c, s = _open_raw_container(self.path, hw_type, hw_dev)
                it = c.decode(s)
                first = next(it)
                self._iter = it
                self._init_from_opened(
                    c, s, first,
                    DecodeInfo(dec.label, True, False, f"hardware decoding active ({hw_type})"),
                )
                return
            except Exception as e:
                last_err = str(e)
                if c is not None:
                    try:
                        c.close()
                    except Exception:
                        pass

        fell_back = dec.kind != "software"
        msg = (f"hardware decoder unavailable ({last_err}), using software"
               if (fell_back and last_err) else
               ("hardware decoder unavailable for this video, using software"
                if fell_back else "software decoding"))
        c = None
        try:
            c, s = _open_raw_container(self.path, None, None)
            it = c.decode(s)
            first = next(it)
            self._iter = it
            self._init_from_opened(c, s, first, DecodeInfo(dec.label, False, fell_back, msg))
        except Exception:
            if c is not None:
                try:
                    c.close()
                except Exception:
                    pass
            self.container = None
            self.stream = None
            self.decode_info = DecodeInfo(dec.label, False, fell_back, "cannot open video")

    def isOpened(self) -> bool:
        return self.container is not None and self.stream is not None

    def release(self) -> None:
        if self.container is not None:
            try:
                self.container.close()
            except Exception:
                pass
        self.container = None
        self.stream = None
        self._iter = None
        self._first_frame = None

    close = release

    def _next_raw_frame(self) -> Optional[av.VideoFrame]:
        if not self.isOpened():
            return None
        if not self._first_consumed and self._first_frame is not None:
            self._first_consumed = True
            fr = self._first_frame
            self._first_frame = None
            self._next_index += 1
            return fr
        if self._iter is None:
            self._iter = self.container.decode(self.stream)
        try:
            fr = next(self._iter)
            self._next_index += 1
            return fr
        except StopIteration:
            return None

    def iter_frames(self) -> Iterator[av.VideoFrame]:
        """Iterate all frames sequentially from the current position."""
        while True:
            fr = self._next_raw_frame()
            if fr is None:
                return
            yield fr

    def read_bgr(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Decode the next frame as a logically-oriented BGR24 ndarray."""
        fr = self._next_raw_frame()
        if fr is None:
            return False, None
        bgr = fr.to_ndarray(format="bgr24")
        if self.rotation:
            bgr = rotate_ndarray(bgr, self.rotation)
        return True, bgr

    def seek_to_frame(self, index: int) -> Optional[av.VideoFrame]:
        """Seek (if needed) and return the decoded VideoFrame at ``index``."""
        if not self.isOpened() or self.stream is None:
            return None
        index = max(0, int(index))
        if index == self._next_index:
            return self._next_raw_frame()
        self._first_consumed = True
        self._first_frame = None

        tb = float(self.stream.time_base) if self.stream.time_base else 0.0
        if index == 0 or self.fps <= 0.0 or tb <= 0.0:
            self.container.seek(0, stream=self.stream, backward=True)
            self._iter = self.container.decode(self.stream)
            self._next_index = 0
            fr = None
            for _ in range(index + 1):
                fr = self._next_raw_frame()
                if fr is None:
                    return None
            return fr

        step_pts = (1.0 / self.fps) / tb
        target_pts = self._first_pts + int(round(index * step_pts))
        seek_pts = max(self._first_pts, int(target_pts - step_pts * 0.5))
        try:
            self.container.seek(seek_pts, stream=self.stream, backward=True)
        except Exception:
            self.container.seek(0, stream=self.stream, backward=True)
        self._iter = self.container.decode(self.stream)

        tol = max(1.0, step_pts * 0.45)
        last_fr: Optional[av.VideoFrame] = None
        for fr in self._iter:
            last_fr = fr
            if fr.pts is None or fr.pts >= target_pts - tol:
                self._next_index = index + 1
                return fr
        self._next_index = index + 1
        return last_fr

    def read_frame_at(self, index: int) -> Optional[np.ndarray]:
        """Seek and decode frame ``index`` as a logically-oriented BGR24 ndarray."""
        fr = self.seek_to_frame(index)
        if fr is None:
            return None
        bgr = fr.to_ndarray(format="bgr24")
        if self.rotation:
            bgr = rotate_ndarray(bgr, self.rotation)
        return bgr


def open_capture(path: str, decoder: Optional[DecoderConfig] = None) -> Tuple[PyAVCapture, DecodeInfo]:
    """Open ``path`` with PyAV using ``decoder``; fall back to software on failure."""
    cap = PyAVCapture(path, decoder)
    return cap, cap.decode_info


@dataclass
class ProbeResult:
    ok: bool
    hw_active: bool
    fell_back: bool
    fps: float
    message: str


def probe_decoder(path: str, decoder: DecoderConfig, n_frames: int = 60) -> ProbeResult:
    """Open ``path`` with PyAV, decode & strip-crop ``n_frames`` and measure real FPS."""
    try:
        cap, info = open_capture(path, decoder)
    except Exception as e:  # pragma: no cover - defensive
        return ProbeResult(False, False, True, 0.0, str(e))
    try:
        if not cap.isOpened() or cap.stream is None:
            return ProbeResult(False, False, True, 0.0, "cannot open video")
        it = cap.iter_frames()
        first = next(it, None)
        if first is None:
            return ProbeResult(False, info.hw_active, info.fell_back, 0.0, "cannot read frames")
        cx0 = max(0, (cap.width // 2) - 16)
        cx1 = min(cap.width, cx0 + 32)
        graph, pad_l, out_w = build_strip_filter(first, cap.stream, cx0, cx1, cap.rotation)
        graph.push(first)
        _ = graph.pull().to_ndarray(format="bgr24")[:, pad_l:pad_l + out_w]

        t0 = time.perf_counter()
        n = 0
        for fr in it:
            graph.push(fr)
            _ = graph.pull().to_ndarray(format="bgr24")[:, pad_l:pad_l + out_w]
            n += 1
            if n >= n_frames:
                break
        dt = time.perf_counter() - t0
        fps = n / dt if dt > 0 and n else 0.0
        return ProbeResult(True, info.hw_active, info.fell_back, fps, info.message)
    except Exception as e:
        return ProbeResult(False, info.hw_active, info.fell_back, 0.0, str(e))
    finally:
        cap.release()
