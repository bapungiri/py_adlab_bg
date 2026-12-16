"""Small graduation cap (mortarboard) as a printable STL.

A cylinder cap of diameter 'cap_d' carries a thin square board turned 45 deg
(a point faces forward). The board's top face is left flat so the STL is
written upside down (board on the bed) and prints without supports. A short
cord and tapered tassel hang from the board's underside just inside one
corner, so in print orientation they stand on the board. Everything is
unioned in manifold3d into one watertight solid sitting on z = 0.

Needs numpy + manifold3d (the GuideArrayDesigner venv has both):
    python make_grad_cap.py [--cap-d 10] [--board 16] -> grad_cap_d<cap_d>.stl
"""

import argparse
import math
import struct
from pathlib import Path

import numpy as np
from manifold3d import Manifold

HERE = Path(__file__).resolve().parent
SEG = 96


def rod(a, b, r0, r1=None):
    """Cylinder from point a to point b, radius r0 -> r1, with spherical ends."""
    r1 = r0 if r1 is None else r1
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    L = float(np.linalg.norm(d))
    c = Manifold.cylinder(L, r0, r1, SEG)
    # rotate +z onto d
    tilt = math.degrees(math.acos(np.clip(d[2] / L, -1, 1)))
    yaw = math.degrees(math.atan2(d[1], d[0]))
    c = c.rotate((0, tilt, 0)).rotate((0, 0, yaw)).translate(tuple(a))
    ends = Manifold.sphere(r0, SEG).translate(tuple(a)) + Manifold.sphere(r1, SEG).translate(tuple(b))
    return c + ends


def build(cap_d, cap_h, board, board_t, flip=True):
    r = cap_d / 2
    # cap: cylinder with a slightly rounded bottom rim (a 0.4 mm chamfer)
    cap = Manifold.cylinder(cap_h - 0.4, r, r, SEG).translate((0, 0, 0.4))
    cap += Manifold.cylinder(0.4, r - 0.4, r, SEG)
    top = cap_h
    b = Manifold.cube((board, board, board_t), center=True).rotate((0, 0, 45))
    b = b.translate((0, 0, top + board_t / 2))
    # The board's top face stays flat (no button or cord on it), so the cap
    # prints upside down with the board on the bed and needs no supports.
    # The tassel hangs from the board's underside just inside one corner: in
    # print orientation it stands on the board as a short pillar.
    half_diag = board / math.sqrt(2)  # corner distance from centre (board turned 45 deg)
    tx = half_diag - 1.9  # tassel axis; board is ~3.8 mm wide here, tassel <= 2.5 mm
    assert tx - 1.25 > r + 0.8, "tassel would touch the cap cylinder: enlarge the board"
    cr = 0.55  # cord radius (1.1 mm thick: printable with a 0.4 mm nozzle)
    t_top = top - 1.6  # tassel top, below the cord
    t_len = 4.5
    cord = Manifold.cylinder(top - t_top + 0.2, cr, cr, SEG).translate((tx, 0, t_top - 0.1))
    tassel = Manifold.cylinder(t_len, 1.25, 0.75, SEG).translate((tx, 0, t_top - t_len))
    tassel += Manifold.sphere(1.25, SEG).scale((1, 1, 0.5)).translate((tx, 0, t_top - t_len))
    tassel += Manifold.cylinder(0.6, 0.95, 0.95, SEG).translate((tx, 0, t_top - 0.9))

    m = cap + b + cord + tassel
    if flip:  # print orientation: flat board face down on the bed
        m = m.rotate((180, 0, 0))
    m = m.translate((0, 0, -m.bounding_box()[2]))
    assert m.status().name == "NoError", m.status()
    return m


def write_stl(m, path):
    mesh = m.to_mesh()
    v = np.asarray(mesh.vert_properties)[:, :3]
    tri = v[np.asarray(mesh.tri_verts)]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    rec = np.zeros(len(tri), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = n, tri
    with open(path, "wb") as fh:
        fh.write(b"graduation cap".ljust(80, b" "))
        fh.write(struct.pack("<I", len(tri)))
        fh.write(rec.tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap-d", type=float, default=10.0, help="cap cylinder diameter, mm")
    ap.add_argument("--cap-h", type=float, default=5.0, help="cap cylinder height, mm")
    ap.add_argument("--board", type=float, default=16.0, help="board side length, mm")
    ap.add_argument("--board-t", type=float, default=1.2, help="board thickness, mm")
    ap.add_argument("--upright", action="store_true", help="write it cap-down (display orientation) instead of board-down")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or str(HERE / f"grad_cap_d{a.cap_d:g}.stl")
    m = build(a.cap_d, a.cap_h, a.board, a.board_t, flip=not a.upright)
    write_stl(m, out)
    bb = m.bounding_box()
    print(f"{out}: genus {m.genus()}, volume {m.volume():.0f} mm3, "
          f"size {bb[3] - bb[0]:.1f} x {bb[4] - bb[1]:.1f} x {bb[5] - bb[2]:.1f} mm")


if __name__ == "__main__":
    main()
