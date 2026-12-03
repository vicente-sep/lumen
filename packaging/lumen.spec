# PyInstaller: pyinstaller packaging/lumen.spec
import sys
from pathlib import Path

ROOT = Path(SPECPATH).parent
icon = None
if sys.platform == "win32" and (ROOT / "packaging/lumen.ico").exists():
    icon = str(ROOT / "packaging/lumen.ico")
elif sys.platform == "darwin" and (ROOT / "packaging/lumen.icns").exists():
    icon = str(ROOT / "packaging/lumen.icns")

EXCLUDE = ["tkinter", "matplotlib", "torch", "torchvision", "ultralytics", "pandas", "scipy", "IPython",
           "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.Qt3DCore", "PySide6.QtQuick",
           "PySide6.QtQml", "PySide6.QtMultimedia", "PySide6.QtCharts", "PySide6.QtDataVisualization",
           "PySide6.QtPdf", "PySide6.QtBluetooth", "PySide6.QtNetworkAuth", "PySide6.QtSql", "PySide6.QtTest"]

a = Analysis(
    [str(ROOT / "packaging/lumen_app.py")],
    pathex=[str(ROOT)],
    datas=[(str(ROOT / "models"), "models"), (str(ROOT / "lumen/ui/fonts"), "lumen/ui/fonts")],
    hiddenimports=["PySide6.QtSvg", "rawpy", "onnxruntime"],
    excludes=EXCLUDE,
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="Lumen", console=False, icon=icon,
          upx=False)
coll = COLLECT(exe, a.binaries, a.datas, name="Lumen", upx=False)
if sys.platform == "darwin":
    app = BUNDLE(coll, name="Lumen.app", icon=icon, bundle_identifier="app.lumen.editor",
                 info_plist={"NSHighResolutionCapable": True, "CFBundleShortVersionString": "0.2.0"})
