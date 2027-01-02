"""Build channel_map.csv: EIB tetrode/wire -> Hirose pin -> plater mux channel.

Pin groups come from 'rat_64ch_eib/even more custom 64ch eib.kicad_pcb'. The
script re-reads that board and fails if any wire is not on the expected pin.
Wire 0 is the innermost hole, wire 3 the outermost (silkscreen arrows point out).
Hirose pin numbers are the EIB footprint's pad numbers.

The plater muxes all 70 connector positions: position p goes to mux U((p-1)//8 + 1),
input S((p-1)%8 + 1). The DF40 is not polarised, so two mating orientations exist:
'normal' (EIB pin n on plater position n) and 'rotated' (EIB pin n on position
n+35, wrapping at 70). Which one is real must be checked once by continuity.
"""
import csv
import re
from pathlib import Path

here = Path(__file__).parent
board = here.parent / "rat_64ch_eib" / "even more custom 64ch eib.kicad_pcb"

# silkscreen tetrode -> (EIB reference, pins for wires 0..3)
TETRODES = {
    1: ("U21", [49, 50, 51, 52]), 2: ("U17", [45, 46, 47, 48]),
    3: ("U22", [41, 42, 43, 44]), 4: ("U18", [40, 39, 38, 34]),
    5: ("U4", [33, 32, 31, 30]), 6: ("U9", [29, 28, 27, 26]),
    7: ("U3", [25, 24, 23, 22]), 8: ("U8", [21, 20, 19, 18]),
    9: ("U2", [14, 15, 16, 17]), 10: ("U7", [10, 11, 12, 13]),
    11: ("U1", [6, 7, 8, 9]), 12: ("U6", [2, 3, 4, 5]),
    13: ("U19", [65, 66, 67, 68]), 14: ("U15", [64, 63, 62, 61]),
    15: ("U20", [60, 59, 58, 57]), 16: ("U16", [56, 55, 54, 53]),
}


def board_pads():
    """Return {reference: {pad: net}} for every footprint on the EIB."""
    out = {}
    for f in re.split(r"\n\s*\(footprint ", board.read_text(encoding="utf8"))[1:]:
        ref = re.search(r'fp_text reference "([^"]*)"', f).group(1)
        out[ref] = dict(
            re.findall(r'\(pad "([^"]*)".*?\(net \d+ "([^"]*)"\)', f, re.S)
        )
    return out


pads = board_pads()
rows = []
for tt, (ref, pins) in TETRODES.items():
    for wire, pin in enumerate(pins):
        assert pads[ref][str(wire)] == pads["U12"][str(pin)], (tt, wire, pin)
        row = [(tt - 1) * 4 + wire, tt, wire, ref, pin]
        for pos in (pin, (pin + 34) % 70 + 1):  # normal, rotated
            row += [pos, f"U{(pos - 1) // 8 + 1}", f"S{(pos - 1) % 8 + 1}"]
        rows.append(row)
assert len({r[4] for r in rows}) == 64

with open(here / "channel_map.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow("channel tetrode wire eib_ref eib_pin normal_pos normal_mux normal_input "
                "rotated_pos rotated_mux rotated_input".split())
    w.writerows(rows)
print("64 channels verified against the EIB board file")
