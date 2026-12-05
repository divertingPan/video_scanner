"""Entry point for video_scanner v0.4.1."""
from __future__ import annotations

from contextlib import suppress
import os
import struct
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


def _resource_candidates(*rel_parts: str) -> list[str]:
    roots = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        roots.append(meipass)
    if getattr(sys, "frozen", False):
        exe_dir = os.path.dirname(os.path.abspath(sys.executable))
        roots.append(exe_dir)
        if sys.platform == "darwin":
            roots.append(os.path.abspath(os.path.join(exe_dir, "..", "Resources")))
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


def _get_pyi_splash():
    """Return the pyi_splash module if running under a PyInstaller splash bootloader.

    PyInstaller's pyi_splash deletes ``_PYI_SPLASH_IPC`` from ``os.environ`` on first
    import, so we must check ``sys.modules`` before checking the environment variable.
    """
    mod = sys.modules.get("pyi_splash")
    if mod is not None:
        return mod
    if not os.environ.get("_PYI_SPLASH_IPC"):
        return None
    with suppress(ModuleNotFoundError, Exception):
        import pyi_splash  # type: ignore

        return pyi_splash
    return None


def _has_pyi_splash() -> bool:
    mod = _get_pyi_splash()
    if mod is None:
        return False
    with suppress(Exception):
        is_alive = getattr(mod, "is_alive", None)
        return bool(is_alive()) if callable(is_alive) else True
    return False


def _close_pyi_splash() -> None:
    mod = _get_pyi_splash()
    if mod is None:
        return
    with suppress(Exception):
        is_alive = getattr(mod, "is_alive", None)
        if not callable(is_alive) or is_alive():
            with suppress(Exception):
                mod.update_text("loaded...")
            mod.close()


def _show_qt_splash(app, splash_path: str | None):
    """Create, show, and flush a Qt splash screen across Windows/Linux/macOS."""
    if not splash_path or not os.path.isfile(splash_path):
        return None, 0.0

    from PySide6 import QtCore, QtGui, QtWidgets

    pm = QtGui.QPixmap(splash_path)
    if pm.isNull():
        return None, 0.0

    target_logical_w = 560
    screen = app.primaryScreen()
    dpr = float(screen.devicePixelRatio()) if screen is not None else 1.0
    if dpr < 1.0:
        dpr = 1.0
    if pm.width() > target_logical_w:
        target_px_w = min(pm.width(), int(round(target_logical_w * dpr)))
        if target_px_w < pm.width():
            pm = pm.scaledToWidth(
                target_px_w, QtCore.Qt.TransformationMode.SmoothTransformation
            )
        pm.setDevicePixelRatio(pm.width() / float(target_logical_w))

    splash = QtWidgets.QSplashScreen(
        pm, QtCore.Qt.WindowType.WindowStaysOnTopHint
    )
    if screen is not None:
        geo = screen.availableGeometry()
        splash.move(
            geo.x() + (geo.width() - splash.width()) // 2,
            geo.y() + (geo.height() - splash.height()) // 2,
        )

    splash.show()
    splash.raise_()
    splash.repaint()
    app.processEvents()

    # On Linux (X11/Wayland) and macOS, window mapping & expose happen asynchronously.
    # Pump events briefly until exposed so the image is actually rendered on screen
    # before heavy synchronous imports (cv2, av, pyqtgraph, MainWindow) block Qt.
    deadline = time.monotonic() + 0.25
    handle = splash.windowHandle()
    while time.monotonic() < deadline:
        app.processEvents(QtCore.QEventLoop.ProcessEventsFlag.AllEvents, 20)
        if handle is None:
            handle = splash.windowHandle()
        if handle is not None and handle.isExposed():
            splash.repaint()
            app.processEvents()
            break
        time.sleep(0.01)

    return splash, time.monotonic()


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
    splash_shown_at = 0.0
    if not _has_pyi_splash() and os.environ.get("QT_QPA_PLATFORM") != "offscreen":
        splash_path = find_asset("assets", "startup.png") or find_asset("startup.png")
        qt_splash, splash_shown_at = _show_qt_splash(app, splash_path)

    try:
        from gui.main_window import MainWindow

        if qt_splash is not None:
            app.processEvents()

        win = MainWindow(app)
    except Exception:
        if qt_splash is not None:
            qt_splash.close()
        _close_pyi_splash()
        raise

    if not app_icon.isNull():
        win.setWindowIcon(app_icon)

    # Ensure Qt splash stays visible long enough to avoid a 1-frame flash on fast startups
    if qt_splash is not None and splash_shown_at > 0.0:
        min_display_sec = 0.5
        remaining = min_display_sec - (time.monotonic() - splash_shown_at)
        while remaining > 0:
            app.processEvents(QtCore.QEventLoop.ProcessEventsFlag.AllEvents, 20)
            time.sleep(min(0.02, remaining))
            remaining = min_display_sec - (time.monotonic() - splash_shown_at)

    win.show()
    _apply_windows_taskbar_icon(win, icon_path)
    app.processEvents()

    if qt_splash is not None:
        qt_splash.finish(win)
    _close_pyi_splash()

    if len(argv) > 1 and os.path.isfile(argv[1]):
        QtCore.QTimer.singleShot(0, lambda: win.load_video(argv[1]))

    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
