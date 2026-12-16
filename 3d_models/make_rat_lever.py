"""Rat pressing an angled lever, as a printable STL (decorative figurine).

A rearing rat (hind feet on the floor, body tilted up) presses with both
forepaws on a lever that sticks out of a wall at a downward angle. The rat is
an implicit surface: ellipsoids and tapered capsules blended with a smooth
minimum, meshed by marching cubes. The base plate, wall and lever are boxes
and cylinders unioned on with manifold3d, so their edges stay crisp and the
result is one watertight solid.

Units are mm, z up, floor top at z = 0. The rat faces +x toward the wall.

Needs numpy + scikit-image + manifold3d (the GuideArrayDesigner venv has all three):
    python make_rat_lever.py [--step 0.3] [--scale 1.0] [--preview]
      -> rat_lever_press.stl (and rat_lever_press_preview.png with --preview)
"""

import argparse
import math
import struct
from pathlib import Path

import numpy as np
from manifold3d import Manifold, Mesh
from skimage.measure import marching_cubes

HERE = Path(__file__).resolve().parent

# ---- scene layout (mm) ----
WALL_X = 70.0  # rat-facing wall surface
WALL_T = 5.0
WALL_W = 60.0
WALL_H = 58.0
PLATE = (-58.0, WALL_X + WALL_T, -34.0, 34.0, 4.0)  # x0, x1, y0, y1, thickness
LEVER_PIVOT_Z = 25.0  # height of the lever's hinge at the wall
LEVER_LEN = 22.0
LEVER_W = 18.0
LEVER_T = 3.0
LEVER_TILT = math.radians(14)  # free end dips this far below horizontal (pressed)


def lever_top_z(x):
    """Height of the lever's top surface at x (x <= WALL_X)."""
    return LEVER_PIVOT_Z + LEVER_T / 2 - (WALL_X - x) * math.tan(LEVER_TILT)


# ---- SDF primitives (vectorised over P with shape (..., 3)) ----
def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b + (a - b) * h - k * h * (1.0 - h)


def frame(u):
    u = np.asarray(u, float)
    u /= np.linalg.norm(u)
    v = np.cross([0.0, 0.0, 1.0], u)
    if np.linalg.norm(v) < 1e-6:
        v = np.array([0.0, 1.0, 0.0])
    v /= np.linalg.norm(v)
    w = np.cross(u, v)
    return np.stack([u, v, w])  # rows: local axes


def ellipsoid(P, c, r, axis=(1, 0, 0)):
    """Ellipsoid centred at c, radii r=(along axis, lateral, up-ish)."""
    R = frame(axis)
    q = (P - np.asarray(c, np.float32)) @ R.T.astype(np.float32)
    r = np.asarray(r, np.float32)
    k0 = np.linalg.norm(q / r, axis=-1)
    k1 = np.linalg.norm(q / (r * r), axis=-1)
    return k0 * (k0 - 1.0) / np.maximum(k1, 1e-6)


def capsule(P, a, b, ra, rb=None):
    """Capsule a->b, radius tapering linearly ra->rb."""
    rb = ra if rb is None else rb
    a = np.asarray(a, np.float32)
    ba = np.asarray(b, np.float32) - a
    pa = P - a
    t = np.clip((pa @ ba) / (ba @ ba), 0.0, 1.0)
    return np.linalg.norm(pa - t[..., None] * ba, axis=-1) - (ra + (rb - ra) * t)


def chain(P, pts, r0, r1, k=0.6):
    """Smooth tube through a polyline, radius tapering r0 -> r1."""
    n = len(pts) - 1
    d = None
    for i in range(n):
        ra = r0 + (r1 - r0) * i / n
        rb = r0 + (r1 - r0) * (i + 1) / n
        di = capsule(P, pts[i], pts[i + 1], ra, rb)
        d = di if d is None else smin(d, di, k)
    return d


def rat_sdf(P):
    tilt = math.radians(32)
    body_ax = (math.cos(tilt), 0, math.sin(tilt))

    # torso: haunch + chest, blended
    d = ellipsoid(P, (2, 0, 15), (17, 12.5, 13), body_ax)
    d = smin(d, ellipsoid(P, (24, 0, 27.5), (13, 9.5, 10), body_ax), 6)
    d = smin(d, ellipsoid(P, (34, 0, 33), (8, 7, 7.5), (1, 0, 0.6)), 5)  # neck

    # head pointing forward-down at the lever, tapering snout, nose
    head_ax = (1, 0, -0.38)
    d = smin(d, ellipsoid(P, (42, 0, 37), (9.5, 6.6, 6.8), head_ax), 4)
    d = smin(d, capsule(P, (45, 0, 35.8), (55.5, 0, 31.5), 5.4, 2.0), 3)
    d = smin(d, ellipsoid(P, (56.2, 0, 31.3), (1.6, 2.0, 1.6)), 0.8)

    for s in (-1, 1):
        # ears: thin rounded discs, cupped slightly outward
        ear = ellipsoid(P, (39.5, s * 6.0, 45.0), (1.1, 4.6, 4.2), (1, s * 0.35, 0.25))
        d = smin(d, ear, 1.5)
        # eyes: small bulges
        d = smin(d, ellipsoid(P, (47.3, s * 4.3, 39.3), (1.7, 1.2, 1.5), (1, s * 0.6, 0)), 0.6)

        # hind leg: thigh bulge, shin to heel, long flat foot on the floor
        d = smin(d, ellipsoid(P, (3, s * 8.5, 11), (9, 4.5, 8), (1, 0, 0.4)), 3)
        d = smin(d, capsule(P, (-2, s * 9.5, 7), (-3, s * 9.5, 1.5), 2.6, 2.0), 2)
        d = smin(d, ellipsoid(P, (5, s * 10.0, 1.2), (9, 2.9, 1.7)), 1.5)
        for j, dy in enumerate((-1.8, -0.6, 0.6, 1.8)):
            d = smin(d, capsule(P, (12, s * 10 + dy, 1.0), (16.0 - abs(j - 1.5) * 0.8, s * 10 + dy * 1.4, 0.8), 0.9), 0.5)

        # forelimbs: shoulder -> elbow -> wrist resting on the lever
        px = 54.5
        pz = lever_top_z(px) + 1.1
        sh = (28, s * 6, 25)
        el = (35, s * 8.5, 19.5)
        wr = (px - 3, s * 6.5, pz + 0.6)
        d = smin(d, capsule(P, sh, el, 3.6, 2.7), 2.5)
        d = smin(d, capsule(P, el, wr, 2.6, 1.9), 1.2)
        d = smin(d, ellipsoid(P, (px, s * 6.5, pz), (3.4, 2.8, 1.3), (1, 0, -math.tan(LEVER_TILT))), 1.0)
        for j, dy in enumerate((-2.0, -0.7, 0.7, 2.0)):
            tip_x = px + 4.6 - abs(j - 1.5) * 0.9
            d = smin(d, capsule(P, (px + 1.5, s * 6.5 + dy * 0.8, pz),
                                (tip_x, s * 6.5 + dy, lever_top_z(tip_x) + 0.75), 0.85), 0.5)

    # tail: lies on the floor, curling round to the rat's left
    tail = [(-13, 0, 8), (-21, 1.5, 3.5), (-30, 6, 2.0), (-38, 14, 1.4),
            (-41, 23, 1.1), (-36, 29, 0.9), (-27, 30.5, 0.8)]
    d = smin(d, chain(P, tail, 3.6, 1.2), 2.0)
    return d


def rat_mesh(step):
    lo = np.array([-48.0, -36.0, -2.0])
    hi = np.array([62.0, 36.0, 54.0])
    axes = [np.arange(lo[i], hi[i] + step, step, dtype=np.float32) for i in range(3)]
    shape = tuple(len(a) for a in axes)
    vol = np.empty(shape, np.float32)
    X, Y = np.meshgrid(axes[0], axes[1], indexing="ij")
    for k, z in enumerate(axes[2]):  # slice-wise to keep memory small
        P = np.stack([X, Y, np.full_like(X, z)], axis=-1)
        vol[:, :, k] = rat_sdf(P)
    verts, faces, _, _ = marching_cubes(vol, level=0.0, spacing=(step,) * 3)
    verts = verts + lo
    m = Manifold(Mesh(vert_properties=verts.astype(np.float32), tri_verts=faces.astype(np.uint32)))
    if m.status().name != "NoError" or m.volume() <= 0:
        m = Manifold(Mesh(vert_properties=verts.astype(np.float32),
                          tri_verts=faces[:, ::-1].astype(np.uint32)))
    assert m.status().name == "NoError", m.status()
    return m


def props():
    x0, x1, y0, y1, t = PLATE
    plate = Manifold.cube((x1 - x0, y1 - y0, t)).translate((x0, y0, -t))
    wall = Manifold.cube((WALL_T, WALL_W, WALL_H)).translate((WALL_X, -WALL_W / 2, -0.5))
    # lever: a paddle hinged at the wall, free end dipped (pressed position)
    lever = Manifold.cube((LEVER_LEN + 2, LEVER_W, LEVER_T)).translate((-LEVER_LEN, -LEVER_W / 2, -LEVER_T / 2))
    lever = lever.rotate((0, -math.degrees(LEVER_TILT), 0)).translate((WALL_X + 1, 0, LEVER_PIVOT_Z))
    # hinge barrel along y, plus a bracket on the wall either side
    hub = Manifold.cylinder(LEVER_W + 6, 3.2, 3.2, 48).rotate((90, 0, 0))
    hub = hub.translate((WALL_X - 1.5, (LEVER_W + 6) / 2, LEVER_PIVOT_Z))
    # mounting plate on the wall face behind the lever
    mount = Manifold.cube((1.5, LEVER_W + 14, 16)).translate((WALL_X - 1.5, -(LEVER_W + 14) / 2, LEVER_PIVOT_Z - 8))
    return plate + wall + lever + hub + mount


def write_stl(m, path):
    mesh = m.to_mesh()
    v = np.asarray(mesh.vert_properties)[:, :3]
    f = np.asarray(mesh.tri_verts)
    tri = v[f]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    rec = np.zeros(len(f), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = n, tri
    with open(path, "wb") as fh:
        fh.write(b"rat lever press".ljust(80, b" "))
        fh.write(struct.pack("<I", len(f)))
        fh.write(rec.tobytes())
    return len(f)


def preview(m, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    mesh = m.to_mesh()
    v = np.asarray(mesh.vert_properties)[:, :3]
    tri = v[np.asarray(mesh.tri_verts)]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    fig = plt.figure(figsize=(16, 6))
    for i, (elev, azim) in enumerate([(15, -55), (2, -90), (30, -150)]):
        ax = fig.add_subplot(1, 3, i + 1, projection="3d")
        e, a = math.radians(elev), math.radians(azim)
        view = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
        light = np.abs(n @ (view + np.array([0, 0, 0.6]))) / 1.3 * 0.7 + 0.25
        pc = Poly3DCollection(tri, facecolors=plt.cm.gray(light), edgecolor="none")
        ax.add_collection3d(pc)
        c, r = np.array([18.0, 0.0, 26.0]), 34.0  # frame the rat, not the plate
        ax.set(xlim=(c[0] - r, c[0] + r), ylim=(c[1] - r, c[1] + r), zlim=(c[2] - r, c[2] + r))
        ax.view_init(elev, azim)
        ax.set_box_aspect((1, 1, 1), zoom=1.35)
        ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=float, default=0.3, help="marching-cubes grid step, mm")
    ap.add_argument("--scale", type=float, default=1.0, help="uniform scale of the whole model")
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--out", default=str(HERE / "rat_lever_press.stl"))
    a = ap.parse_args()

    model = rat_mesh(a.step) + props()
    if a.scale != 1.0:
        model = model.scale((a.scale,) * 3)
    model = model.translate((0, 0, -model.bounding_box()[2]))  # sit on z = 0
    assert model.status().name == "NoError"
    ntri = write_stl(model, a.out)
    bb = model.bounding_box()
    print(f"{a.out}: {ntri} triangles, genus {model.genus()}, volume {model.volume() / 1000:.1f} cm3, "
          f"size {bb[3] - bb[0]:.1f} x {bb[4] - bb[1]:.1f} x {bb[5] - bb[2]:.1f} mm")
    if a.preview:
        p = str(Path(a.out).with_name(Path(a.out).stem + "_preview.png"))
        preview(model.simplify(0.15) if hasattr(model, "simplify") else model, p)
        print("preview:", p)


if __name__ == "__main__":
    main()
