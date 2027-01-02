"""Load KiCad library symbols (flattening 'extends') and list their pins."""
import copy
from pathlib import Path
from sexp import parse, find, first, Q

SYMDIR = Path("C:/Program Files/KiCad/9.0/share/kicad/symbols")
LOCAL = Path(__file__).parent / "tetrode_plater.kicad_sym"
_cache = {}


def _lib(name):
    if name not in _cache:
        p = LOCAL if name == "tetrode_plater" else SYMDIR / f"{name}.kicad_sym"
        root = parse(p.read_text(encoding="utf8"))[0]
        _cache[name] = {s[1]: s for s in find(root, "symbol")}
    return _cache[name]


def symbol(lib_id):
    """Return a flattened copy of the symbol, renamed to the full lib_id."""
    lib, name = lib_id.split(":")
    s = copy.deepcopy(_lib(lib)[name])
    ext = first(s, "extends")
    if ext:
        parent = symbol(f"{lib}:{ext[1]}")
        props = {p[1]: p for p in find(s, "property")}
        body = []
        for x in parent[2:]:
            if isinstance(x, list) and x[0] == "property":
                body.append(props.pop(x[1], x))
            elif isinstance(x, list) and x[0] == "symbol":
                y = copy.deepcopy(x)
                y[1] = Q(y[1].replace(ext[1], name, 1)) if y[1].startswith(ext[1]) else y[1]
                body.append(y)
            else:
                body.append(x)
        body += list(props.values())
        s = ["symbol", Q(name)] + body
    # sub-units are named NAME_u_s; rename prefix to the plain symbol name
    pname = lib_id.split(":")[1]
    parent_name = None
    for u in find(s, "symbol"):
        base = u[1].rsplit("_", 2)[0]
        u[1] = Q(pname + "_" + "_".join(u[1].rsplit("_", 2)[1:]))
    s[1] = Q(lib_id)
    return s


def pins(lib_id):
    """Return list of dicts: number, name, type, unit, x, y, angle, length, hidden."""
    s = symbol(lib_id)
    out = []
    for u in find(s, "symbol"):
        unit = int(u[1].rsplit("_", 2)[1])
        for p in find(u, "pin"):
            at = first(p, "at")
            out.append(dict(
                number=first(p, "number")[1], name=first(p, "name")[1], type=p[1],
                unit=unit, x=float(at[1]), y=float(at[2]), angle=float(at[3]),
                hidden="hide" in p or bool(first(p, "hide")),
            ))
    return out


def units(lib_id):
    return sorted({p["unit"] for p in pins(lib_id)} - {0}) or [1]


if __name__ == "__main__":
    import sys
    for lid in sys.argv[1:]:
        s = symbol(lid)
        fp = [p for p in find(s, "property") if p[1] == "Footprint"]
        print("##", lid, fp[0][2] if fp else "", "units", units(lid))
        for p in sorted(pins(lid), key=lambda p: (p["unit"], int(p["number"]) if p["number"].isdigit() else 999)):
            print(f'  u{p["unit"]} {p["number"]:>3} {p["name"]:12s} {p["type"]:12s} ({p["x"]},{p["y"]},{p["angle"]}){" H" if p["hidden"] else ""}')
