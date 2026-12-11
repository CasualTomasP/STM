# PyInstaller spec: two executables sharing one _internal\ folder.
#   stm.exe                  console (CLI + MCP stdio server)
#   StrategyTestMockUp.exe   windowed (app window + tray icon, no console)
# Build: python -m PyInstaller --noconfirm --clean --distpath dist --workpath build scripts\stm.spec
import os

from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))
ICON = os.path.join(ROOT, "src", "stm", "ui", "static", "img", "icon.ico")

hidden = []
for pkg in ("uvicorn", "fastapi", "mcp", "stm", "pystray", "google.protobuf"):
    hidden += collect_submodules(pkg)
# data files of stm, including its .py sources: strategy export vendors stm_runtime from them
# and reads library strategy sources (inspect.getsource)
datas = collect_data_files("stm", include_py_files=True)
binaries = []
wv_datas, wv_bins, wv_hidden = collect_all("webview")
datas += wv_datas
binaries += wv_bins
hidden += wv_hidden

a = Analysis(
    [os.path.join(ROOT, "src", "stm", "__main__.py")],
    pathex=[os.path.join(ROOT, "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hidden,
    excludes=["pytest", "_pytest"],
    noarchive=False,
)
pyz = PYZ(a.pure)

cli = EXE(pyz, a.scripts, [], exclude_binaries=True, name="stm", console=True, icon=ICON,
          upx=False, version=None)
gui = EXE(pyz, a.scripts, [], exclude_binaries=True, name="StrategyTestMockUp", console=False, icon=ICON,
          upx=False, version=None)

coll = COLLECT(cli, gui, a.binaries, a.datas, upx=False, name="stm")
