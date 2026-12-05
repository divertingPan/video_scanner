# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for VideoScanner v0.4.1.

Usage (run inside the project directory):
    pyinstaller build_exe.spec
"""
import os
import sys

from PyInstaller.utils.hooks import collect_dynamic_libs, collect_submodules

HERE = os.path.abspath(SPECPATH)
ASSETS_DIR = os.path.join(HERE, "assets")
ICON_FILE = os.path.join(ASSETS_DIR, "icon.ico")
SPLASH_FILE = os.path.join(ASSETS_DIR, "startup.png")

IS_WIN = sys.platform.startswith("win")
IS_MAC = sys.platform == "darwin"
USE_PYI_SPLASH = IS_WIN and os.path.isfile(SPLASH_FILE)


def _collect_pyav():
    """Collect PyAV Cython submodules and bundled FFmpeg shared libraries."""
    hidden = collect_submodules("av")
    bins = list(collect_dynamic_libs("av"))
    seen = {os.path.normcase(os.path.abspath(src)) for src, _ in bins}
    try:
        import av  # noqa: WPS433

        av_dir = os.path.dirname(os.path.abspath(av.__file__))
        site_dir = os.path.dirname(av_dir)
        # delvewheel (Windows/Linux: ../av.libs) and delocate (macOS: av/.dylibs)
        for lib_dir, target_dir in (
            (os.path.join(site_dir, "av.libs"), "av.libs"),
            (os.path.join(av_dir, ".dylibs"), os.path.join("av", ".dylibs")),
        ):
            if os.path.isdir(lib_dir):
                for fname in os.listdir(lib_dir):
                    fpath = os.path.join(lib_dir, fname)
                    if not os.path.isfile(fpath):
                        continue
                    key = os.path.normcase(os.path.abspath(fpath))
                    if key not in seen:
                        bins.append((fpath, target_dir))
                        seen.add(key)
    except Exception:
        pass
    return hidden, bins


def _collect_qt_ico_plugins():
    """Ensure PySide6 ICO imageformat plugin is always bundled for QIcon(.ico)."""
    bins = []
    try:
        import PySide6  # noqa: WPS433

        img_dir = os.path.join(os.path.dirname(os.path.abspath(PySide6.__file__)), "plugins", "imageformats")
        if os.path.isdir(img_dir):
            for fname in os.listdir(img_dir):
                if fname.lower().startswith("qico."):
                    bins.append((os.path.join(img_dir, fname), os.path.join("PySide6", "plugins", "imageformats")))
    except Exception:
        pass
    return bins


av_hiddenimports, av_binaries = _collect_pyav()
qt_ico_binaries = _collect_qt_ico_plugins()

a = Analysis(
    [os.path.join(HERE, "main.py")],
    pathex=[HERE],
    binaries=[*av_binaries, *qt_ico_binaries],
    datas=[
        (ICON_FILE, "assets"),
        (SPLASH_FILE, "assets"),
    ],
    hiddenimports=["pyqtgraph", *av_hiddenimports],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "matplotlib", *([] if USE_PYI_SPLASH else ["pyi_splash"])],
    noarchive=False,
)

pyz = PYZ(a.pure)

# Windows builds a single-file exe with PyInstaller's native bootloader Splash (instant
# display during onefile extraction). Linux and macOS build onedir bundles (no extraction
# delay) with pyi_splash excluded, using Qt's QSplashScreen with assets/startup.png.
splash_items = []
if USE_PYI_SPLASH:
    splash = Splash(
        SPLASH_FILE,
        binaries=a.binaries,
        datas=a.datas,
        text_pos=(20, 460),
        text_size=10,
        text_color="#4a5568",
        max_img_size=(800, 480),
        minify_script=True,
        always_on_top=True,
    )
    splash_items = [splash, splash.binaries]

if IS_WIN:
    exe = EXE(
        pyz,
        a.scripts,
        a.binaries,
        a.datas,
        *splash_items,
        [],
        name="VideoScanner_v0.4.1",
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        upx_exclude=[],
        runtime_tmpdir=None,
        console=False,
        disable_windowed_traceback=False,
        icon=ICON_FILE if os.path.isfile(ICON_FILE) else None,
    )
else:
    exe = EXE(
        pyz,
        a.scripts,
        [],
        exclude_binaries=True,
        name="VideoScanner_v0.4.1",
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        console=False,
        icon=ICON_FILE if os.path.isfile(ICON_FILE) else None,
    )
    coll = COLLECT(
        exe,
        a.binaries,
        a.datas,
        strip=False,
        upx=False,
        upx_exclude=[],
        name="VideoScanner_v0.4.1",
    )
    if IS_MAC:
        app = BUNDLE(
            coll,
            name="VideoScanner_v0.4.1.app",
            icon=ICON_FILE if os.path.isfile(ICON_FILE) else None,
            bundle_identifier="com.divertingpan.videoscanner",
        )

