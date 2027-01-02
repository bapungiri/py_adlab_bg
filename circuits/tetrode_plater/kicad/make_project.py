"""Write tetrode_plater.kicad_pro: net classes and design rules.

Fine-pitch rules (0.1 mm track/space, 0.45/0.2 mm vias) are needed to fan out the
0.4 mm pitch Hirose pads; check them against the board house before ordering.
"""
import json

def cls(name, clearance, track, via_d, via_h, prio):
    return {"name": name, "clearance": clearance, "track_width": track,
            "via_diameter": via_d, "via_drill": via_h, "microvia_diameter": 0.3,
            "microvia_drill": 0.1, "diff_pair_gap": 0.25, "diff_pair_width": 0.2,
            "diff_pair_via_gap": 0.25, "wire_width": 6, "bus_width": 12, "line_style": 0,
            "schematic_color": "rgba(0, 0, 0, 0.000)", "pcb_color": "rgba(0, 0, 0, 0.000)",
            "priority": prio}

pro = {
    "meta": {"filename": "tetrode_plater.kicad_pro", "version": 3},
    "board": {"design_settings": {
        "rules": {"min_clearance": 0.09, "min_track_width": 0.09, "min_via_diameter": 0.45,
                  "min_via_annular_width": 0.1, "min_through_hole_diameter": 0.2,
                  "min_hole_clearance": 0.2, "min_hole_to_hole": 0.25,
                  "min_copper_edge_clearance": 0.3, "min_silk_clearance": 0.0},
        "defaults": {"board_outline_line_width": 0.1},
    }},
    "net_settings": {
        "meta": {"version": 4},
        "classes": [cls("Default", 0.15, 0.2, 0.6, 0.3, 2147483647),
                    cls("Fine", 0.1, 0.1, 0.45, 0.2, 0),
                    cls("Power", 0.2, 0.4, 0.7, 0.35, 1)],
        "netclass_patterns": [{"netclass": "Fine", "pattern": "EIB_*"}] + [
            {"netclass": "Power", "pattern": p}
            for p in ("+5V", "+5VA", "-5VA", "+9V", "-9V", "+3V3")],
        "netclass_assignments": None,
    },
    "schematic": {"drawing": {}, "legacy_lib_dir": "", "legacy_lib_list": []},
    "sheets": [], "text_variables": {},
}
json.dump(pro, open("tetrode_plater.kicad_pro", "w"), indent=2)
