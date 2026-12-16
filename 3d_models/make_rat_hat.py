"""Graduation cap fitted to a specific rat figurine's head.

The cap (see make_grad_cap.py) has a flat-topped board so it prints board-down
without supports. Here its cylinder is lowered onto the rat's head and its
underside carved to the head's shape: the rat's top surface is rasterised to a
heightmap, grown by a clearance, and the solid under that surface is
subtracted from the cap. Anything under the cap that sticks up (the ears) is
carved out too, so the cap slides straight down onto the printed rat.

Works in printed mm: the rat STL is scaled by '--rat-scale' (the scale it was
printed at) before fitting.

Needs numpy + scipy + manifold3d (the GuideArrayDesigner venv has all three):
    python make_rat_hat.py "<rat>.stl" --rat-scale 0.549 [--cx 2 --cy -8] [--preview]
      -> rat_hat.stl (board-down, ready to slice)
"""

import argparse
import math
from pathlib import Path

import numpy as np
from manifold3d import Manifold, Mesh
from scipy import ndimage

from make_grad_cap import SEG, write_stl

HERE = Path(__file__).resolve().parent


def load_stl(path):
    raw = Path(path).read_bytes()
    n = int(np.frombuffer(raw[80:84], "<u4")[0])
    if 84 + 50 * n != len(raw):
        raise ValueError("not a binary STL")
    d = np.frombuffer(raw, dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")], offset=84, count=n)
    return d["v"].astype(np.float64)


def heightmap(tri, x0, y0, nx, ny, g):
    """Highest rat surface over each g x g cell (NaN where there is none).

    Triangles are sampled densely enough (barycentric grid) that every cell they
    cross gets a sample; edge length / g subdivisions per triangle.
    """
    H = np.full((nx, ny), -np.inf)
    e = np.linalg.norm(tri[:, [1, 2, 0]] - tri, axis=2).max(1)
    sub = np.clip(np.ceil(e / (0.5 * g)).astype(int), 1, 64)
    for k in np.unique(sub):
        t = tri[sub == k]
        a, b = np.meshgrid(np.arange(k + 1), np.arange(k + 1), indexing="ij")
        m = a + b <= k
        w = np.stack([a[m], b[m]], 1) / k  # barycentric (u, v)
        p = t[:, None, 0] + w[None, :, :1] * (t[:, None, 1] - t[:, None, 0]) + w[None, :, 1:] * (t[:, None, 2] - t[:, None, 0])
        p = p.reshape(-1, 3)
        ix = np.floor((p[:, 0] - x0) / g).astype(int)
        iy = np.floor((p[:, 1] - y0) / g).astype(int)
        ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        np.maximum.at(H, (ix[ok], iy[ok]), p[ok, 2])
    return H


def heightfield_solid(H, x0, y0, g, z_floor):
    """Closed solid between z_floor and the surface H (nx x ny cell values)."""
    nx, ny = H.shape
    # node heights: max of the (up to 4) cells touching each node, so the
    # surface never dips below any cell's height
    P = np.pad(H, 1, constant_values=z_floor)
    Z = np.maximum.reduce([P[:-1, :-1], P[1:, :-1], P[:-1, 1:], P[1:, 1:]])
    Z = np.maximum(Z, z_floor + 0.01)
    X, Y = np.meshgrid(x0 + g * np.arange(nx + 1), y0 + g * np.arange(ny + 1), indexing="ij")
    top = np.stack([X, Y, Z], -1).reshape(-1, 3)
    bot = np.stack([X, Y, np.full_like(X, z_floor)], -1).reshape(-1, 3)
    N = top.shape[0]
    idx = np.arange(N).reshape(nx + 1, ny + 1)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    faces = [np.stack([a, b, c], 1), np.stack([a, c, d], 1),  # top, CCW seen from +z
             np.stack([a, c, b], 1) + N, np.stack([a, d, c], 1) + N]  # bottom, CCW seen from -z
    ring = np.concatenate([idx[:, 0], idx[-1, 1:], idx[-2::-1, -1], idx[0, -2:0:-1]])  # CCW boundary
    r0, r1 = ring, np.roll(ring, -1)
    faces += [np.stack([r0, r0 + N, r1], 1), np.stack([r1, r0 + N, r1 + N], 1)]
    verts = np.vstack([top, bot]).astype(np.float32)
    f = np.vstack(faces).astype(np.uint32)
    m = Manifold(Mesh(vert_properties=verts, tri_verts=f))
    if m.status().name != "NoError" or m.volume() < 0:
        m = Manifold(Mesh(vert_properties=verts, tri_verts=f[:, ::-1].copy()))
    assert m.status().name == "NoError", m.status()
    return m


def build(rat_tri, cx, cy, cap_d, board, board_t, crown, clearance, tassel_dir, g=0.15):
    r = cap_d / 2
    half_diag = board / math.sqrt(2)
    # heightmap over the whole board footprint (the tassel hangs near a corner)
    span = half_diag + 2.0
    x0, y0 = cx - span, cy - span
    n = int(math.ceil(2 * span / g))
    H = heightmap(rat_tri, x0, y0, n, n, g)
    has = np.isfinite(H)
    # clearance: grow sideways (disc max filter) and lift
    rad = max(1, int(round(clearance / g)))
    yy, xx = np.mgrid[-rad:rad + 1, -rad:rad + 1]
    Hc = ndimage.grey_dilation(np.where(has, H, -1e3), footprint=(xx**2 + yy**2) <= rad**2)
    Hc = np.where(Hc > -1e2, Hc + clearance, -1e3)

    X, Y = np.meshgrid(x0 + g * (np.arange(n) + 0.5), y0 + g * (np.arange(n) + 0.5), indexing="ij")
    inside = (X - cx) ** 2 + (Y - cy) ** 2 <= r**2
    rim = inside & ((X - cx) ** 2 + (Y - cy) ** 2 >= (r - 0.6) ** 2)
    if not np.isfinite(H[inside]).all() or (H[inside] < -1e2).any():
        raise SystemExit("cap footprint hangs off the head: move --cx/--cy or shrink --cap-d")
    z_bot = H[rim].min() - 0.3  # cylinder wall reaches down to the lowest point of its rim
    z_top = Hc[inside].max() + crown  # at least 'crown' mm of solid over the highest point

    cyl = Manifold.cylinder(z_top - z_bot, r, r, SEG).translate((cx, cy, z_bot))
    brd = Manifold.cube((board, board, board_t), center=True).rotate((0, 0, 45))
    brd = brd.translate((cx, cy, z_top + board_t / 2))
    # tassel hangs from the board's underside just inside one corner
    a = math.radians(tassel_dir)
    tx, ty = cx + (half_diag - 1.9) * math.cos(a), cy + (half_diag - 1.9) * math.sin(a)
    t_top, t_len, cr = z_top - 1.6, 4.5, 0.55
    tassel = Manifold.cylinder(z_top - t_top + 0.2, cr, cr, SEG).translate((tx, ty, t_top - 0.1))
    tassel += Manifold.cylinder(t_len, 1.25, 0.75, SEG).translate((tx, ty, t_top - t_len))
    tassel += Manifold.sphere(1.25, SEG).scale((1, 1, 0.5)).translate((tx, ty, t_top - t_len))
    tassel += Manifold.cylinder(0.6, 0.95, 0.95, SEG).translate((tx, ty, t_top - 0.9))
    hat = cyl + brd + tassel

    head = heightfield_solid(Hc, x0, y0, g, z_bot - 30)
    fitted = hat - head
    info = dict(z_bot=z_bot, z_top=z_top, wall_depth=z_top - z_bot,
                tassel_clear=float(np.nanmax(np.where(
                    (X - tx) ** 2 + (Y - ty) ** 2 <= 1.3**2, Hc, -1e3))) - (t_top - t_len - 0.6))
    return fitted, hat, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rat", help="rat figurine STL (binary)")
    ap.add_argument("--rat-scale", type=float, default=0.549, help="scale the rat was printed at")
    ap.add_argument("--cx", type=float, default=None, help="cap centre x on the scaled rat, mm")
    ap.add_argument("--cy", type=float, default=None, help="cap centre y on the scaled rat, mm")
    ap.add_argument("--cap-d", type=float, default=10.0)
    ap.add_argument("--board", type=float, default=16.0)
    ap.add_argument("--board-t", type=float, default=1.2)
    ap.add_argument("--crown", type=float, default=1.2, help="solid above the head's highest point, mm")
    ap.add_argument("--clearance", type=float, default=0.25, help="gap to the head, mm")
    ap.add_argument("--tassel-dir", type=float, default=0.0, choices=[0.0, 90.0, 180.0, 270.0],
                    help="board corner the tassel hangs from, deg from +x (rat faces -y)")
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--out", default=str(HERE / "rat_hat.stl"))
    a = ap.parse_args()

    tri = load_stl(a.rat) * a.rat_scale
    cx = 2.0 * a.rat_scale / 0.549 if a.cx is None else a.cx
    cy = -8.0 * a.rat_scale / 0.549 if a.cy is None else a.cy
    fitted, _, info = build(tri, cx, cy, a.cap_d, a.board, a.board_t, a.crown, a.clearance, a.tassel_dir)
    print({k: round(v, 2) for k, v in info.items()})
    if info["tassel_clear"] > 0:
        print("warning: the tassel reaches into the head/ears; try another --tassel-dir")
    assert fitted.status().name == "NoError" and fitted.genus() >= 0
    if a.preview:
        preview(tri, fitted, cx, cy, str(Path(a.out).with_name(Path(a.out).stem + "_preview.png")))
    printable = fitted.rotate((180, 0, 0))
    printable = printable.translate((0, 0, -printable.bounding_box()[2]))
    write_stl(printable, a.out)
    bb = printable.bounding_box()
    print(f"{a.out}: genus {printable.genus()}, volume {printable.volume():.0f} mm3, "
          f"size {bb[3] - bb[0]:.1f} x {bb[4] - bb[1]:.1f} x {bb[5] - bb[2]:.1f} mm (board-down)")


def preview(tri, hat, cx, cy, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    mesh = hat.to_mesh()
    hv = np.asarray(mesh.vert_properties)[:, :3]
    ht = hv[np.asarray(mesh.tri_verts)]
    zc = ht[:, :, 2].min() - 0.5
    c = np.array([cx, cy, zc + 4])
    near = np.abs(tri.mean(1) - c).max(1) < 16
    rt = tri[near]
    fig = plt.figure(figsize=(18, 6))
    for i, (elev, azim) in enumerate([(20, -90), (20, 0), (45, 135)]):
        ax = fig.add_subplot(1, 3, i + 1, projection="3d")
        for t, col in [(rt, (0.75, 0.6, 0.45)), (ht, (0.25, 0.25, 0.3))]:
            nrm = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
            nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
            l = (np.abs(nrm @ np.array([0.4, -0.5, 0.8])) * 0.65 + 0.35)[:, None]
            ax.add_collection3d(Poly3DCollection(t, facecolors=np.clip(l * np.array(col), 0, 1), edgecolor="none"))
        ax.set(xlim=(c[0] - 13, c[0] + 13), ylim=(c[1] - 13, c[1] + 13), zlim=(c[2] - 13, c[2] + 13))
        ax.view_init(elev, azim)
        ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    print("preview:", path)


if __name__ == "__main__":
    main()
