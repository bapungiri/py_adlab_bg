"""Delete all tracks and vias of the named nets so Freerouting can redo just those."""
import sys
import pcbnew
b = pcbnew.LoadBoard("tetrode_plater.kicad_pcb")
gone = [t for t in b.GetTracks() if t.GetNetname() in sys.argv[1:]]
for t in gone:
    b.Remove(t)
b.Save("tetrode_plater.kicad_pcb")
pcbnew.ExportSpecctraDSN(b, "tetrode_plater_fix.dsn")
print("removed", len(gone), "items from", sys.argv[1:])
