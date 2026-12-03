"""PyAV video metadata, lightweight RawFrame carrier, and threaded FrameReader."""
from __future__ import annotations

import queue
import threading
from dataclasses import dataclass
from typing import Callable, Iterator, Optional, Tuple, Union

import av
import cv2
import numpy as np

from .config import DecoderConfig
from .hwaccel import (
    DecodeInfo,
    PyAVCapture,
    build_strip_filter,
    detect_rotation,
    open_capture,
    rotate_ndarray,
)

_EOF = object()


@dataclass
class VideoInfo:
    path: str
    fps: float
    total_frames: int     # as reported by the container -- may be inaccurate!
    width: int
    height: int
    fourcc: str


def read_info(path: str) -> VideoInfo:
    """Read container metadata via PyAV (dimensions reflect display rotation)."""
    try:
        container = av.open(path)
    except Exception as e:
        raise IOError(f"cannot open video: {path} ({e})") from e
    try:
        if not container.streams.video:
            raise IOError(f"no video stream in: {path}")
        stream = container.streams.video[0]
        rate = stream.average_rate or stream.guessed_rate
        fps = float(rate) if rate else 0.0
        n = int(stream.frames or 0)
        if n <= 0 and stream.duration and stream.time_base and fps > 0:
            n = int(round(float(stream.duration * stream.time_base) * fps))
        first = None
        try:
            first = next(container.decode(stream), None)
        except Exception:
            first = None
        rot = detect_rotation(stream, first)
        raw_w = int(first.width if first is not None else stream.width)
        raw_h = int(first.height if first is not None else stream.height)
        w, h = (raw_h, raw_w) if rot in (90, 270) else (raw_w, raw_h)
        codec = str(stream.codec_context.name or "")
        return VideoInfo(
            path=path,
            fps=fps,
            total_frames=max(0, n),
            width=w,
            height=h,
            fourcc=codec,
        )
    finally:
        container.close()


def make_preview(frame: np.ndarray, max_width: int = 960) -> np.ndarray:
    h, w = frame.shape[:2]
    if w <= max_width:
        return frame.copy()
    s = max_width / w
    return cv2.resize(frame, (max_width, max(1, int(round(h * s)))), interpolation=cv2.INTER_AREA)


def make_preview_from_av(frame: av.VideoFrame, rotation: int = 0, max_width: int = 960) -> np.ndarray:
    """Downscale and convert a single PyAV frame to BGR24 for live preview."""
    raw_w, raw_h = frame.width, frame.height
    log_w = raw_h if rotation in (90, 270) else raw_w
    if log_w > max_width:
        s = max_width / float(log_w)
        tw = max(2, int(round(raw_w * s)) & ~1)
        th = max(2, int(round(raw_h * s)) & ~1)
        bgr = frame.reformat(width=tw, height=th, format="bgr24").to_ndarray()
    else:
        bgr = frame.to_ndarray(format="bgr24")
    if rotation:
        bgr = rotate_ndarray(bgr, rotation)
    return np.ascontiguousarray(bgr)


class RawFrame:
    """Thread-safe decoded frame holding native YUV planes (fast path) or BGR24 (fallback).

    Avoids full-frame YUV->BGR conversion in the stabilizer path:
      * ``gray()`` returns the Y plane directly with zero color conversion;
      * ``crop_bgr(x0, y0, x1, y1)`` converts only the narrow strip bounding box
        needed after motion estimation.
    """

    __slots__ = ("width", "height", "fmt", "y", "uv", "u", "v", "bgr")

    def __init__(self, width: int, height: int, fmt: str,
                 y: Optional[np.ndarray] = None,
                 uv: Optional[np.ndarray] = None,
                 u: Optional[np.ndarray] = None,
                 v: Optional[np.ndarray] = None,
                 bgr: Optional[np.ndarray] = None):
        self.width = width
        self.height = height
        self.fmt = fmt
        self.y = y
        self.uv = uv
        self.u = u
        self.v = v
        self.bgr = bgr

    @property
    def shape(self) -> Tuple[int, int, int]:
        return (self.height, self.width, 3)

    @classmethod
    def from_av_frame(cls, frame: av.VideoFrame, rotation: int = 0) -> "RawFrame":
        fmt = frame.format.name
        w, h = frame.width, frame.height
        if rotation == 0 and (w & 1) == 0 and (h & 1) == 0:
            if fmt in ("nv12", "nv21"):
                ys = frame.planes[0].line_size
                uvs = frame.planes[1].line_size
                y = np.ascontiguousarray(np.frombuffer(frame.planes[0], np.uint8).reshape(h, ys)[:, :w])
                uv = np.ascontiguousarray(np.frombuffer(frame.planes[1], np.uint8).reshape(h // 2, uvs)[:, :w])
                return cls(w, h, fmt, y=y, uv=uv)
            if fmt in ("yuv420p", "yuvj420p"):
                ys, us, vs = (frame.planes[i].line_size for i in range(3))
                y = np.ascontiguousarray(np.frombuffer(frame.planes[0], np.uint8).reshape(h, ys)[:, :w])
                u = np.ascontiguousarray(np.frombuffer(frame.planes[1], np.uint8).reshape(h // 2, us)[:, :w // 2])
                v = np.ascontiguousarray(np.frombuffer(frame.planes[2], np.uint8).reshape(h // 2, vs)[:, :w // 2])
                return cls(w, h, "yuv420p", y=y, u=u, v=v)
        bgr = frame.to_ndarray(format="bgr24")
        if rotation:
            bgr = rotate_ndarray(bgr, rotation)
        bgr = np.ascontiguousarray(bgr)
        return cls(bgr.shape[1], bgr.shape[0], "bgr24", bgr=bgr)

    def gray(self) -> np.ndarray:
        if self.y is not None:
            return self.y
        return cv2.cvtColor(self.bgr, cv2.COLOR_BGR2GRAY)

    def crop_bgr(self, x0: int, y0: int, x1: int, y1: int) -> Tuple[np.ndarray, int, int]:
        """Convert only the sub-rectangle [x0:x1, y0:y1] to BGR24.

        Returns ``(bgr_patch, origin_x, origin_y)``.
        """
        ex0 = max(0, x0 & ~1)
        ey0 = max(0, y0 & ~1)
        ex1 = min(self.width, (x1 + 1) & ~1)
        ey1 = min(self.height, (y1 + 1) & ~1)
        if ex1 <= ex0:
            ex0 = max(0, min(self.width - 2, ex0))
            ex1 = min(self.width, ex0 + 2)
        if ey1 <= ey0:
            ey0 = max(0, min(self.height - 2, ey0))
            ey1 = min(self.height, ey0 + 2)
        pw, ph = ex1 - ex0, ey1 - ey0

        if self.bgr is not None:
            return np.ascontiguousarray(self.bgr[ey0:ey1, ex0:ex1]), ex0, ey0

        if self.fmt in ("nv12", "nv21"):
            buf = np.empty((ph + ph // 2, pw), np.uint8)
            buf[:ph, :] = self.y[ey0:ey1, ex0:ex1]
            buf[ph:, :] = self.uv[ey0 // 2:ey1 // 2, ex0:ex1]
            code = cv2.COLOR_YUV2BGR_NV12 if self.fmt == "nv12" else cv2.COLOR_YUV2BGR_NV21
            return cv2.cvtColor(buf, code), ex0, ey0

        buf = np.empty((ph + ph // 2, pw), np.uint8)
        buf[:ph, :] = self.y[ey0:ey1, ex0:ex1]
        half = (ph // 2) * (pw // 2)
        uv_flat = buf[ph:, :].ravel()
        uv_flat[:half] = self.u[ey0 // 2:ey1 // 2, ex0 // 2:ex1 // 2].ravel()
        uv_flat[half:2 * half] = self.v[ey0 // 2:ey1 // 2, ex0 // 2:ex1 // 2].ravel()
        return cv2.cvtColor(buf, cv2.COLOR_YUV2BGR_I420), ex0, ey0

    def to_bgr(self) -> np.ndarray:
        if self.bgr is not None:
            return self.bgr
        patch, _, _ = self.crop_bgr(0, 0, self.width, self.height)
        return patch

    def make_preview(self, max_width: int = 960) -> np.ndarray:
        return make_preview(self.to_bgr(), max_width)


class FrameReader:
    """Decode frames in a background thread into a bounded queue.

    Each item is ``(frame_index, data, preview)``:
      * ``data`` is the full frame, or only columns ``crop[0]:crop[1]`` when
        ``crop`` is given (then the full frame is dropped immediately, which
        keeps the memory footprint tiny);
      * ``preview`` is a downscaled copy of the full frame, produced only when
        ``want_preview()`` returns True (pull model, see plan section 3).

    Iteration ends at the real end of the stream (the container frame count
    is never trusted). Errors in the reader thread are re-raised in the
    consumer.
    """

    def __init__(self, path: str, decoder: Optional[DecoderConfig] = None,
                 cancel: Optional[threading.Event] = None, queue_size: int = 8,
                 crop: Optional[Tuple[int, int]] = None,
                 want_preview: Optional[Callable[[], bool]] = None,
                 start_frame: int = 0):
        self.path = path
        self.decoder = decoder
        self.cancel = cancel or threading.Event()
        self._stop_ev = threading.Event()
        self.q: "queue.Queue" = queue.Queue(maxsize=max(1, queue_size))
        self.crop = crop
        self.want_preview = want_preview
        self.start_frame = start_frame
        self.decode_info: Optional[DecodeInfo] = None
        self._error: Optional[BaseException] = None
        self._opened = threading.Event()
        self._thread = threading.Thread(target=self._run, name="FrameReader", daemon=True)

    # ------------------------------------------------------------------ thread
    def start(self) -> "FrameReader":
        self._thread.start()
        self._opened.wait(timeout=30)
        return self

    def _stopped(self) -> bool:
        return self._stop_ev.is_set() or self.cancel.is_set()

    def _put(self, item) -> bool:
        while not self._stopped():
            try:
                self.q.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def _run(self) -> None:
        cap: Optional[PyAVCapture] = None
        try:
            cap, self.decode_info = open_capture(self.path, self.decoder)
            self._opened.set()
            if not cap.isOpened() or cap.stream is None:
                raise IOError(f"cannot open video: {self.path}")

            idx = self.start_frame
            if self.start_frame > 0:
                first_fr = cap.seek_to_frame(self.start_frame)
                if first_fr is None:
                    return
                frame_iter = self._chain_first(first_fr, cap.iter_frames())
            else:
                frame_iter = cap.iter_frames()

            graph = None
            pad_l = 0
            out_w = 0
            for av_frame in frame_iter:
                if self._stopped():
                    break
                preview = None
                if self.want_preview is not None and self.want_preview():
                    preview = make_preview_from_av(av_frame, cap.rotation)

                if self.crop is not None:
                    if graph is None:
                        graph, pad_l, out_w = build_strip_filter(
                            av_frame, cap.stream, self.crop[0], self.crop[1], cap.rotation
                        )
                    graph.push(av_frame)
                    bgr = graph.pull().to_ndarray(format="bgr24")
                    data: Union[np.ndarray, RawFrame] = np.ascontiguousarray(bgr[:, pad_l:pad_l + out_w])
                else:
                    data = RawFrame.from_av_frame(av_frame, cap.rotation)

                if not self._put((idx, data, preview)):
                    break
                idx += 1
        except BaseException as e:  # forwarded to the consumer
            self._error = e
        finally:
            self._opened.set()
            if cap is not None:
                cap.release()
            # the sentinel must get through unless we were cancelled
            while True:
                try:
                    self.q.put(_EOF, timeout=0.1)
                    break
                except queue.Full:
                    if self._stopped():
                        try:
                            self.q.get_nowait()
                        except queue.Empty:
                            pass

    @staticmethod
    def _chain_first(first: av.VideoFrame, rest: Iterator[av.VideoFrame]) -> Iterator[av.VideoFrame]:
        yield first
        yield from rest

    # ------------------------------------------------------------------ consumer
    def __iter__(self) -> Iterator[Tuple[int, Union[np.ndarray, RawFrame], Optional[np.ndarray]]]:
        while True:
            item = self.q.get()
            if item is _EOF:
                if self._error is not None:
                    raise self._error
                return
            yield item

    def stop(self) -> None:
        self._stop_ev.set()

    def join(self, timeout: Optional[float] = None) -> None:
        self._thread.join(timeout)


def read_frame_at(cap: Union[PyAVCapture, cv2.VideoCapture], index: int) -> Optional[np.ndarray]:
    if isinstance(cap, PyAVCapture):
        return cap.read_frame_at(index)
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(index)))
    ok, frame = cap.read()
    return frame if ok else None
