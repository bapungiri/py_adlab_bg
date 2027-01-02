"""Autoroute tetrode_plater.kicad_pcb with Freerouting, then fill zones.

  python route.py export   -> tetrode_plater.dsn
  (java -jar freerouting.jar -de tetrode_plater.dsn -do tetrode_plater.ses ...)
  python route.py import   -> tracks into tetrode_plater.kicad_pcb, zones filled
"""
import sys
from pathlib import Path
import pcbnew

HERE = Path(__file__).parent
PCB = str(HERE / "tetrode_plater.kicad_pcb")
board = pcbnew.LoadBoard(PCB)
if sys.argv[1] == "export":
    ok = pcbnew.ExportSpecctraDSN(board, str(HERE / "tetrode_plater.dsn"))
    print("dsn exported", ok)
else:
    ok = pcbnew.ImportSpecctraSES(board, str(HERE / "tetrode_plater.ses"))
    # Freerouting sometimes necks a track at a pad below the board minimum; restore it.
    # Necks above the minimum are deliberate (power tracks entering fine-pitch pins).
    fixed, wmin = 0, pcbnew.FromMM(0.09)
    for t in board.GetTracks():
        if t.GetClass() == "PCB_TRACK" and t.GetWidth() < wmin:
            t.SetWidth(wmin)
            fixed += 1
    print("tracks widened to the 0.09 mm minimum:", fixed)
    pcbnew.ZONE_FILLER(board).Fill(board.Zones())
    board.Save(PCB)
    print("ses imported", ok, "tracks:", len(board.GetTracks()))
