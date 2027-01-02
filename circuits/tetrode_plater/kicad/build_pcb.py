"""Build tetrode_plater.kicad_pcb from the netlist: 4 layers, outline, placement, GND plane.

Run with KiCad's Python. Routing is done afterwards by route.py (Freerouting).
Layers: F.Cu signal, In1.Cu GND plane, In2.Cu signal, B.Cu signal (Hirose only part there).
"""
import re
from pathlib import Path
import pcbnew
from sexp import parse, find, first

HERE = Path(__file__).parent
FPDIR = Path("C:/Program Files/KiCad/9.0/share/kicad/footprints")
W, H = 100.0, 72.0
OX, OY = 100.0, 100.0
mm = pcbnew.FromMM

net_tree = parse((HERE / "tetrode_plater.net").read_text(encoding="utf8"))[0]
comps = {}
for c in find(first(net_tree, "components"), "comp"):
    fields = {first(f, "name")[1]: f[-1] for f in find(first(c, "fields") or [], "field") if isinstance(f[-1], str)}
    comps[first(c, "ref")[1]] = dict(value=first(c, "value")[1],
                                    fp=first(c, "footprint")[1], mpn=fields.get("MPN", ""))
pad_net = {}
for n in find(first(net_tree, "nets"), "net"):
    name = first(n, "name")[1]
    for nd in find(n, "node"):
        pad_net[(first(nd, "ref")[1], first(nd, "pin")[1])] = name

from design import parts
group = {p["ref"]: p["group"] for p in parts}

board = pcbnew.NewBoard(str(HERE / "tetrode_plater.kicad_pcb"))
board.SetCopperLayerCount(4)
board.SetLayerType(pcbnew.In1_Cu, pcbnew.LT_POWER)
nets = {}
for name in sorted(set(pad_net.values())):
    ni = pcbnew.NETINFO_ITEM(board, name)
    board.Add(ni)
    nets[name] = ni


def line(x1, y1, x2, y2, layer=pcbnew.Edge_Cuts):
    s = pcbnew.PCB_SHAPE(board)
    s.SetShape(pcbnew.SHAPE_T_SEGMENT)
    s.SetStart(pcbnew.VECTOR2I(mm(OX + x1), mm(OY + y1)))
    s.SetEnd(pcbnew.VECTOR2I(mm(OX + x2), mm(OY + y2)))
    s.SetLayer(layer)
    s.SetWidth(mm(0.1))
    board.Add(s)


for a, b in (((0, 0), (W, 0)), ((W, 0), (W, H)), ((W, H), (0, H)), ((0, H), (0, 0))):
    line(*a, *b)

fps = {}
for ref, c in comps.items():
    lib, name = c["fp"].split(":")
    path = HERE / "tetrode_plater.pretty" if lib == "tetrode_plater" else FPDIR / f"{lib}.pretty"
    fp = pcbnew.FootprintLoad(str(path), name)
    if fp is None:
        raise SystemExit(f"footprint not found: {c['fp']}")
    fp.SetReference(ref)
    fp.SetValue(c["value"])
    fp.SetFPID(pcbnew.LIB_ID(lib, name))
    fp.Value().SetVisible(False)
    r = fp.Reference()
    r.SetTextSize(pcbnew.VECTOR2I(mm(0.8), mm(0.8)))
    r.SetTextThickness(mm(0.12))
    if ref.startswith("H") or ref.startswith("J2") or ref.startswith("J3"):
        r.SetVisible(False)
    if c["mpn"]:
        fp.SetField("MPN", c["mpn"]) if hasattr(fp, "SetField") else None
    for pad in fp.Pads():
        n = pad_net.get((ref, pad.GetNumber()))
        if n:
            pad.SetNet(nets[n])
    board.Add(fp)
    fps[ref] = fp


def put(ref, x, y, rot=0, bottom=False):
    fp = fps[ref]
    fp.SetPosition(pcbnew.VECTOR2I(mm(OX + x), mm(OY + y)))
    if bottom:
        fp.Flip(fp.GetPosition(), pcbnew.FLIP_DIRECTION_LEFT_RIGHT)
    fp.SetOrientationDegrees(rot)


# ---- fixed placement (mm from the board's top-left corner)
EIB = (24.0, 24.0)
put("J1", *EIB, 0, bottom=True)
mux_xy = {1: (8, 37), 2: (17, 37), 3: (26, 37), 4: (35, 37), 5: (44, 37),
          6: (44, 11), 7: (35, 11), 8: (26, 11), 9: (17, 11)}
for k, (x, y) in mux_xy.items():
    put(f"U{k}", x, y, 0)
put("U11", 57, 10, 0)   # range mux
put("U12", 57, 22, 0)   # front end
put("U10", 57, 36, 0)   # calibration mux
put("U15", 69, 8, 0)    # DAC
put("U13", 69, 26.5, 0)   # bipolar stage + x21
put("U14", 86, 22, 90)  # ADC
put("U20", 9, 48, 0)
put("U21", 19, 48, 0)
put("PS1", 82, 3.5, 90)
put("U16", 96, 12, 0)
put("U17", 96, 37, 0)
put("J4", 69, 35)
# Teensy 4.1: USB end (pin 1) at the right edge, left column toward the board centre
put("J2", 96.0, 54.0, 270)
put("J3", 96.0, 54.0 + 15.24, 270)
for ref, (x, y) in {"H1": (3.5, 3.5), "H2": (3.5, 68.5), "H3": (30, 68.5),
                    "H4": (60, 3.5)}.items():
    put(ref, x, y)

# ---- passives: a small grid beside the part they serve
anchor = {f"mux{k}": (x - 3.2, y + 5.2) for k, (x, y) in mux_xy.items()}
anchor.update({"rng": (52, 15), "fe": (52, 27), "cal": (52, 41), "dac": (64.5, 12.5),
               "adc": (77, 30), "dec": (4, 53.5), "pwr": (77, 10)})
cols = {"dec": 6, "fe": 4, "adc": 5, "dac": 3, "pwr": 4, "cal": 4, "rng": 3}
slot = {}
for p in parts:
    ref = p["ref"]
    if ref in fps and ref[0] in "RC" and ref[1:].isdigit():
        g = p["group"]
        i = slot.get(g, 0)
        slot[g] = i + 1
        ax, ay = anchor[g]
        n = cols.get(g, 3)
        put(ref, ax + (i % n) * 3.8, ay + (i // n) * 2.8, 0)

# ---- GND plane on In1
zone = pcbnew.ZONE(board)
zone.SetLayer(pcbnew.In1_Cu)
zone.SetNet(nets["GND"])
ol = zone.Outline()
ol.NewOutline()
for x, y in ((0.3, 0.3), (W - 0.3, 0.3), (W - 0.3, H - 0.3), (0.3, H - 0.3)):
    ol.Append(mm(OX + x), mm(OY + y))
zone.SetMinThickness(mm(0.2))
zone.SetLocalClearance(mm(0.2))
board.Add(zone)

# ---- silkscreen notes
def text(s, x, y, layer=pcbnew.F_SilkS, size=1.0):
    t = pcbnew.PCB_TEXT(board)
    t.SetText(s)
    t.SetPosition(pcbnew.VECTOR2I(mm(OX + x), mm(OY + y)))
    t.SetLayer(layer)
    t.SetTextSize(pcbnew.VECTOR2I(mm(size), mm(size)))
    t.SetTextThickness(mm(size * 0.15))
    if layer == pcbnew.B_SilkS:
        t.SetMirrored(True)
    board.Add(t)

text("ADLab tetrode plater v0.1", 20, 62, size=1.0)
text("TEENSY 4.1 (USB ->)", 66, 61.6, size=1.0)
text("BATH", 69, 37.6, size=0.9)
text("EIB (bottom)", 24, 24, pcbnew.B_SilkS, 1.0)
board.Save(str(HERE / "tetrode_plater.kicad_pcb"))
print("placed", len(fps), "footprints;", len(nets), "nets")
