"""Entry point for video_scanner v0.4.1."""
from __future__ import annotations

from contextlib import suppress
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


def _resource_candidates(*rel_parts: str) -> list[str]:
    roots = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        roots.append(meipass)
    roots.append(HERE)
    roots.append(os.path.dirname(HERE))
    return [os.path.join(r, *rel_parts) for r in roots]


def find_asset(*rel_parts: str) -> str | None:
    for p in _resource_candidates(*rel_parts):
        if os.path.isfile(p):
            return p
    return None


def _set_windows_app_id() -> None:
    if sys.platform.startswith("win"):
        with suppress(Exception):
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
                "divertingPan.VideoScanner.v041"
            )


def load_window_icon(icon_path: str | None):
    """Load QIcon from .ico/.png, with built-in PNG-in-ICO fallback (no qico.dll needed)."""
    from PySide6 import QtGui

    if not icon_path or not os.path.isfile(icon_path):
        return QtGui.QIcon()
    icon = QtGui.QIcon(icon_path)
    if not icon.isNull() and icon.availableSizes():
        return icon

    # Fallback: parse PNG-compressed entries embedded in .ico directly via core PNG loader
    with suppress(Exception):
        with open(icon_path, "rb") as f:
            data = f.read()
        if len(data) >= 6 and data[:4] == b"\x00\x00\x01\x00":
            count = struct.unpack("<H", data[4:6])[0]
            built = QtGui.QIcon()
            for i in range(count):
                off = 6 + i * 16
                if off + 16 > len(data):
                    break
                _w, _h, _cc, _res, _planes, _bpp, sz, doff = struct.unpack("<BBBBHHII", data[off:off + 16])
                chunk = data[doff:doff + sz]
                if chunk.startswith(b"\x89PNG"):
                    pm = QtGui.QPixmap()
                    if pm.loadFromData(chunk, "PNG") and not pm.isNull():
                        built.addPixmap(pm)
            if not built.isNull():
                return built
    return icon


def _apply_windows_taskbar_icon(win, icon_path: str | None) -> None:
    """Explicitly assign Win32 ICON_BIG / ICON_SMALL on the top-level HWND (fixes taskbar icon)."""
    if (not sys.platform.startswith("win")
            or os.environ.get("QT_QPA_PLATFORM") == "offscreen"
            or not icon_path
            or not os.path.isfile(icon_path)):
        return
    with suppress(Exception):
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        user32.LoadImageW.argtypes = [
            wintypes.HINSTANCE, wintypes.LPCWSTR, wintypes.UINT,
            ctypes.c_int, ctypes.c_int, wintypes.UINT,
        ]
        user32.LoadImageW.restype = wintypes.HANDLE
        user32.SendMessageW.argtypes = [
            wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM,
        ]
        user32.SendMessageW.restype = ctypes.c_ssize_t
        set_cls_ptr = getattr(user32, "SetClassLongPtrW", user32.SetClassLongW)
        set_cls_ptr.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_void_p]
        set_cls_ptr.restype = ctypes.c_void_p

        hwnd = int(win.winId())
        if not hwnd:
            return
        IMAGE_ICON = 1
        LR_LOADFROMFILE = 0x0010
        WM_SETICON = 0x0080
        ICON_SMALL = 0
        ICON_BIG = 1
        GCLP_HICON = -14
        GCLP_HICONSM = -34
        SM_CXICON = 11
        SM_CYICON = 12
        SM_CXSMICON = 49
        SM_CYSMICON = 50

        big_w = user32.GetSystemMetrics(SM_CXICON) or 32
        big_h = user32.GetSystemMetrics(SM_CYICON) or 32
        sm_w = user32.GetSystemMetrics(SM_CXSMICON) or 16
        sm_h = user32.GetSystemMetrics(SM_CYSMICON) or 16

        h_big = user32.LoadImageW(None, icon_path, IMAGE_ICON, big_w, big_h, LR_LOADFROMFILE)
        h_small = user32.LoadImageW(None, icon_path, IMAGE_ICON, sm_w, sm_h, LR_LOADFROMFILE)
        if h_big:
            user32.SendMessageW(hwnd, WM_SETICON, ICON_BIG, h_big)
            set_cls_ptr(hwnd, GCLP_HICON, h_big)
        if h_small:
            user32.SendMessageW(hwnd, WM_SETICON, ICON_SMALL, h_small)
            set_cls_ptr(hwnd, GCLP_HICONSM, h_small)
        # Keep handles alive for the lifetime of the window
        win._win32_hicons = (h_big, h_small)


def _has_pyi_splash() -> bool:
    with suppress(ModuleNotFoundError):
        import pyi_splash  # type: ignore  # noqa: F401
        return True
    return False


def _close_pyi_splash() -> None:
    with suppress(ModuleNotFoundError, Exception):
        import pyi_splash  # type: ignore

        pyi_splash.update_text("loaded...")
        pyi_splash.close()


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv if argv is None else argv
    _set_windows_app_id()

    from PySide6 import QtCore, QtGui, QtWidgets

    QtWidgets.QApplication.setHighDpiScaleFactorRoundingPolicy(
        QtCore.Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QtWidgets.QApplication(argv)
    app.setApplicationName("VideoScanner")
    app.setOrganizationName("divertingPan")

    icon_path = find_asset("assets", "icon.ico") or find_asset("assets", "icon.png")
    app_icon = load_window_icon(icon_path)
    if not app_icon.isNull():
        app.setWindowIcon(app_icon)

    qt_splash: QtWidgets.QSplashScreen | None = None
    if not _has_pyi_splash() and os.environ.get("QT_QPA_PLATFORM") != "offscreen":
        splash_path = find_asset("assets", "startup.png") or find_asset("startup.png")
        if splash_path:
            pm = QtGui.QPixmap(splash_path)
            if not pm.isNull():
                if pm.width() > 560:
                    pm = pm.scaledToWidth(
                        560, QtCore.Qt.TransformationMode.SmoothTransformation
                    )
                qt_splash = QtWidgets.QSplashScreen(
                    pm, QtCore.Qt.WindowType.WindowStaysOnTopHint
                )
                qt_splash.show()
                app.processEvents()

    from gui.main_window import MainWindow

    win = MainWindow(app)
    if not app_icon.isNull():
        win.setWindowIcon(app_icon)
    win.show()
    _apply_windows_taskbar_icon(win, icon_path)

    if qt_splash is not None:
        qt_splash.finish(win)
    _close_pyi_splash()

    if len(argv) > 1 and os.path.isfile(argv[1]):
        QtCore.QTimer.singleShot(0, lambda: win.load_video(argv[1]))

    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
