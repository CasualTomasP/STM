"""Entry point for `python -m stm` and both PyInstaller executables:

stm.exe                  console: CLI, MCP stdio server (no arguments: starts the windowed app)
StrategyTestMockUp.exe   windowed: app window + tray icon, no console (stm.gui)
"""

import multiprocessing
import sys
from pathlib import Path

if __name__ == "__main__":
    multiprocessing.freeze_support()   # parallel robustness workers in the frozen exe
    if getattr(sys, "frozen", False) and Path(sys.executable).stem.lower() == "strategytestmockup":
        from stm.gui import main as gui_main

        gui_main()
    else:
        from stm.workspace.cli import main

        main()
