"""Export every slide to PNG via PowerPoint COM (Windows) for visual QA:  python presentation/export_png.py [outdir]"""
import sys
from pathlib import Path

import win32com.client as w

here = Path(__file__).resolve().parent
out = Path(sys.argv[1]) if len(sys.argv) > 1 else here / "preview"
out.mkdir(exist_ok=True)
app = w.Dispatch("PowerPoint.Application")
pr = app.Presentations.Open(str(here / "Dynamic_WinBack_NBA_End_to_End.pptx"), WithWindow=False)
pr.Export(str(out), "PNG", 1600, 900)
pr.Close()
print("exported", len(list(out.glob("*.PNG")) + list(out.glob("*.png"))))
