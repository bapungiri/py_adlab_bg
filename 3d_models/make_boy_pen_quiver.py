"""Side-of-PC pen holder: chibi boy in a bamboo cone hat, quiver on his back.

The quiver's flat back (x = 0) goes against the PC, held by four disc magnets
in pockets or by double-sided tape. Two pens slide down two parallel tilted
bores, through the back of the hat into the quiver.

Every part is an implicit surface with a colour name. The parts are merged into
one solid for the STL; the colours are only used for the preview ('--colors').
Units are mm, z up, x points away from the PC, the boy's right side is -y.

Needs the GuideArrayDesigner venv (numpy, scipy, scikit-image, manifold3d):
    python make_boy_pen_quiver.py [--pen-d 11] [--magnet-d 10 --magnet-t 3]
      -> boy_pen_quiver.stl      (--magnet-d 0 leaves the back plain, for tape)
"""

import argparse
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from manifold3d import Manifold, Mesh
from skimage.measure import marching_cubes

from make_rat_lever import capsule, ellipsoid, smin, write_stl

HERE = Path(__file__).resolve().parent
UP = (0, 0, 1)  # for ellipsoid(): radii are then (z, y, x)

COLORS = dict(skin=(.93, .68, .50), hair=(.03, .02, .02), white=(.95, .95, .95), iris=(.25, .10, .03),
              jacket=(.80, .20, .05), pants=(.10, .12, .20), sash=(.55, .02, .03), gold=(.80, .50, .10),
              leather=(.22, .09, .03), straw=(.80, .58, .25), wrap=(.04, .04, .05), blush=(.92, .42, .33))

# quiver frame: 's' runs up the pens, 't' across them, both in the plane of the PC side
TILT = math.radians(22)
Q_C = np.array([0.0, 0.0, 32.5])
Q_S = np.array([0.0, -math.sin(TILT), math.cos(TILT)])
Q_T = np.array([0.0, math.cos(TILT), math.sin(TILT)])
Q_HALF = 28.0  # half length
FLOOR, WALL = 3.0, 2.0
HEAD = np.array([31.0, 0.0, 49.0])
HAT_R, HAT_H, HAT_TILT = 32.0, 23.0, math.radians(11)


class Dims:
    def __init__(self, pen_d, clearance, magnet_d, magnet_t):
        self.r = (pen_d + clearance) / 2
        self.pitch = 2 * self.r + 1.4
        self.mag_r, self.mag_t = (magnet_d + 0.3) / 2, magnet_t + 0.2
        self.x_pen = (self.mag_t + 1.5 if magnet_d else 2.5) + self.r  # bore axis distance from the PC
        self.q_front = self.x_pen + self.r + WALL
        self.q_half_w = self.pitch / 2 + self.r + WALL


def ell2(u, v, cu, cv, ru, rv):
    """Approximate distance to an ellipse in a 2D projection."""
    k = np.hypot((u - cu) / ru, (v - cv) / rv)
    return (k - 1) * min(ru, rv)


def seg2(u, v, a, b, r):
    du, dv = b[0] - a[0], b[1] - a[1]
    t = np.clip(((u - a[0]) * du + (v - a[1]) * dv) / (du * du + dv * dv), 0, 1)
    return np.hypot(u - a[0] - t * du, v - a[1] - t * dv) - r


def parts(P, q):
    """List of (colour, signed distance) at points P."""
    x, y, z = P[..., 0], P[..., 1], P[..., 2]
    ay = np.abs(y)
    out = []
    add = lambda c, d: out.append((c, d))
    both = np.stack([x, ay, z], -1)  # mirrored copy for symmetric parts

    # ---- head ----
    head = ellipsoid(P, HEAD, (18, 21, 19), UP)
    head = smin(head, ellipsoid(both, (39, 9, 42), (7, 8.5, 8.5), UP), 5)
    add("skin", head)
    add("skin", ellipsoid(both, (30, 21, 46), (4, 2, 2.8), UP))
    add("skin", np.linalg.norm(P - np.float32([50.6, 0, 43]), axis=-1) - 1.5)

    def decal(color, shape, lift):  # raised patch following the head, front only
        add(color, np.maximum.reduce([shape, head - lift, 33 - x]))

    decal("white", ell2(ay, z, 8.6, 47.5, 5.0, 5.6), 0.4)
    decal("iris", ell2(ay, z, 8.0, 47.2, 3.7, 4.6), 0.7)
    decal("hair", ell2(ay, z, 8.0, 47.2, 2.2, 2.9), 0.95)
    decal("white", ell2(y, z, 9.2, 49.4, 1.25, 1.35), 1.2)
    decal("white", ell2(y, z, -6.8, 49.4, 1.25, 1.35), 1.2)
    lid = np.maximum(ell2(ay, z, 8.7, 47.9, 6.1, 6.6), -ell2(ay, z, 8.6, 47.1, 5.1, 5.7))
    decal("hair", np.maximum(lid, 48.5 - z), 0.95)
    decal("hair", seg2(ay, z, (4.2, 55.2), (12.0, 57.0), 0.85), 0.9)
    decal("blush", ell2(ay, z, 14.2, 40.2, 2.8, 1.8), 0.3)
    smile = np.maximum(np.abs(np.hypot(y, z - 42.0) - 4.6) - 0.55, z - 39.6)
    decal("hair", smile, 0.6)

    # hair: cap with sideburns and a zigzag fringe
    line = np.where(x > 38, 58.5 + 1.1 * np.abs(((y / 5.0) % 2) - 1), np.where(x > 29, 48.0, 36.0))
    add("hair", np.maximum(head - 1.3, (line - z) * 0.7))
    # chin cord holding the hat
    cord = np.abs(x - 34.5 - (56 - z) * 0.28) - 0.9
    add("sash", np.maximum.reduce([cord, head - 1.5, z - 60]))

    # ---- hat: solid shallow cone, tipped back so the face shows ----
    dx, dz = x - HEAD[0], z - 58.5
    hx = dx * math.cos(HAT_TILT) + dz * math.sin(HAT_TILT)
    h = -dx * math.sin(HAT_TILT) + dz * math.cos(HAT_TILT)
    rho = np.hypot(hx, y)
    phi = np.arctan2(y, hx)
    top = HAT_H * (1 - np.sqrt(rho ** 2 + 6) / HAT_R) + 1.0
    # woven bamboo: alternating raised strips, faded out near the apex
    ring = np.floor(rho / 3.2)
    weave = np.cos(np.pi * (rho / 3.2 - ring - 0.5)) * (0.55 + 0.45 * np.cos(24 * phi + np.pi * ring))
    top = top + 0.55 * weave * np.clip((rho - 3) / 6, 0, 1)
    slope = math.cos(math.atan(HAT_H / HAT_R))
    add("straw", np.maximum.reduce([(h - top) * slope * 0.9, 5 * (1 - rho / HAT_R) - 1 - h, rho - HAT_R]))
    add("leather", np.hypot(rho - HAT_R, h - 0.2) - 1.6)  # rim binding

    # ---- body ----
    torso = smin(ellipsoid(P, (28.5, 0, 25), (12, 12, 10.5), UP), ellipsoid(P, (28.5, 0, 16), (6, 14, 12), UP), 4)
    torso = np.maximum(torso, 12.5 - z)
    add("jacket", torso)

    def band(color, shape, lift, x0=20):
        add(color, np.maximum.reduce([shape, torso - lift, x0 - x]))

    band("gold", ay - 0.5, 0.4, 30)
    for zb in (22.3, 30.0):
        band("gold", np.maximum(ay - 3.6, np.abs(z - zb) - 0.65), 0.8, 30)
        band("gold", ell2(y, z, 0, zb, 1.3, 1.3), 1.4, 30)
    band("leather", np.abs((z - 26) * 0.74 + y * 0.67) - 1.7, 1.1)
    band("sash", np.abs(z - 17.6) - 2.0, 1.4)
    band("gold", np.abs(z - 13.1) - 0.7, 0.5)
    add("sash", ellipsoid(P, (41.5, 4, 17.6), (2.4, 2.8, 1.9), UP))
    add("sash", capsule(P, (41.8, 3.6, 16.5), (42.0, 1.5, 8.5), 1.2, 1.7))
    add("sash", capsule(P, (41.8, 4.6, 16.5), (41.2, 7.6, 9.8), 1.2, 1.7))

    # legs, ankle wraps, sandals
    add("pants", smin(capsule(both, (28.5, 5, 14), (29.5, 7.6, 7.6), 6.5, 5.6), ellipsoid(P, (28.5, 0, 13), (4, 9, 8), UP), 2))
    add("wrap", capsule(both, (29.5, 7.8, 5), (29.5, 7.9, 2.5), 4.0, 3.7))
    add("skin", ellipsoid(both, (33.5, 8.2, 2.3), (2.4, 4.0, 6.8), UP))
    sole = np.hypot(np.maximum(np.abs(x - 32.5) - 4.5, 0), ay - 8.2) - 4.5
    add("leather", np.maximum(sole, z - 1.3))
    add("leather", np.maximum(np.abs(x - 35.5) - 1.0, ellipsoid(both, (33.5, 8.2, 2.3), (3.1, 4.6, 7.5), UP)))

    # right arm: fist on the hip
    sh, el, wr = (28.5, -9, 31), (29.5, -18.5, 25), (35.5, -17, 20.0)
    add("jacket", smin(capsule(P, sh, el, 4.2, 4.6), capsule(P, el, (33.5, -17.6, 21.6), 4.5, 4.9), 1))
    add("wrap", capsule(P, (34.5, -17.3, 20.8), wr, 3.5, 3.3))
    add("skin", ellipsoid(P, (38, -15.8, 18.6), (3.5, 3.4, 3.6), UP))
    for j in range(4):
        add("skin", capsule(P, (39.5, -18.2 + 1.65 * j, 20.0), (40.6, -18.0 + 1.6 * j, 17.0), 1.15))

    # left arm: raised, waving
    sh, el, hand = np.array([28.5, 9, 30]), np.array([31, 19.5, 27]), np.array([36.5, 26.5, 34.5])
    f = (hand - el) / np.linalg.norm(hand - el)
    cuff = el + 0.55 * (hand - el)
    add("jacket", smin(capsule(P, sh, el, 4.2, 4.5), capsule(P, el, cuff, 4.4, 5.0), 1))
    add("wrap", capsule(P, cuff, el + 0.8 * (hand - el), 3.6, 3.3))
    side = np.cross(f, [1, 0, 0]); side /= np.linalg.norm(side)
    palm = ellipsoid(P, hand, (3.7, 3.3, 3.3), f)
    for j in range(4):
        o = j - 1.5
        palm = smin(palm, capsule(P, hand + 1.5 * f + 1.7 * o * side, hand + (6.4 - 0.5 * abs(o)) * f + 2.5 * o * side, 1.4, 1.2), 0.4)
    palm = smin(palm, capsule(P, hand, hand + 2.0 * f - 5.0 * side, 1.6, 1.3), 0.5)
    add("skin", palm)

    # ---- quiver ----
    v = P - Q_C.astype(np.float32)
    s, t = v @ Q_S.astype(np.float32), v @ Q_T.astype(np.float32)

    def box(s0, s1, grow, rad=4.0):
        e = np.stack([np.abs(x - (q.q_front - 8) / 2) - (q.q_front + 8) / 2 - grow, np.abs(t) - q.q_half_w - grow], -1) + rad
        d2 = np.linalg.norm(np.maximum(e, 0), axis=-1) + np.minimum(e.max(-1), 0) - rad
        return np.maximum(d2, np.abs(s - (s0 + s1) / 2) - (s1 - s0) / 2)

    add("leather", box(-Q_HALF, Q_HALF, 0))
    for s0 in (-Q_HALF, -Q_HALF + 13, Q_HALF - 4):
        add("gold", box(s0, s0 + 3.2, 0.9))
    return out


def mesh_union(step, q):
    lo, hi = np.array([-1.5, -36.0, -1.0]), np.array([66.0, 36.0, 84.0])
    ax = [np.arange(lo[i], hi[i] + step, step, dtype=np.float32) for i in range(3)]
    vol = np.empty([len(a) for a in ax], np.float32)
    X, Y = np.meshgrid(ax[0], ax[1], indexing="ij")

    def fill(k):
        P = np.stack([X, Y, np.full_like(X, ax[2][k])], -1)
        vol[:, :, k] = np.minimum.reduce([d for _, d in parts(P, q)])

    with ThreadPoolExecutor(6) as ex:
        list(ex.map(fill, range(len(ax[2]))))
    vol = np.pad(vol, 1, constant_values=5.0)
    v, f, _, _ = marching_cubes(vol, 0.0, spacing=(step,) * 3)
    v = (v + lo - step).astype(np.float32)
    m = Manifold(Mesh(vert_properties=v, tri_verts=f.astype(np.uint32)))
    if m.status().name != "NoError" or m.volume() <= 0:
        m = Manifold(Mesh(vert_properties=v, tri_verts=f[:, ::-1].astype(np.uint32)))
    assert m.status().name == "NoError", m.status()
    return m


def along_pens(m, x, t):
    """Move a solid built on +z (z = 0 at the quiver's bottom end) onto a pen axis."""
    o = Q_C - Q_HALF * Q_S + t * Q_T
    return m.rotate((math.degrees(TILT), 0, 0)).translate((x, float(o[1]), float(o[2])))


def pens(q, r, length, start=FLOOR):
    out = Manifold()
    for sg in (-1, 1):
        out += along_pens(Manifold.cylinder(length, r, r, 96).translate((0, 0, start)), q.x_pen, sg * q.pitch / 2)
    return out


def build(q, step):
    m = mesh_union(step, q)
    m -= pens(q, q.r, 200)
    m -= pens(q, 1.0, FLOOR + 6, -5)  # drain holes, so resin is not trapped
    m = m.trim_by_plane((1, 0, 0), 0).trim_by_plane((0, 0, 1), 0)
    if q.mag_r > 1:
        for s in (-19.0, 13.0):
            for t in (-7.5, 7.5):
                c = Q_C + s * Q_S + t * Q_T
                disc = Manifold.cylinder(q.mag_t + 1, q.mag_r, q.mag_r, 64).rotate((0, 90, 0))
                m -= disc.translate((-1, float(c[1]), float(c[2])))
    bodies = m.simplify(0.01).decompose()
    bodies.sort(key=lambda b: -b.volume())
    # the booleans can leave zero-volume specks; anything bigger is a design error
    assert all(abs(b.volume()) < 0.01 for b in bodies[1:]), [b.volume() for b in bodies]
    return bodies[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pen-d", type=float, default=11.0, help="widest pen that should fit, mm")
    ap.add_argument("--clearance", type=float, default=0.8)
    ap.add_argument("--magnet-d", type=float, default=10.0, help="disc magnet diameter, 0 for none")
    ap.add_argument("--magnet-t", type=float, default=3.0)
    ap.add_argument("--step", type=float, default=0.3, help="marching-cubes grid step, mm")
    ap.add_argument("--out", default=str(HERE / "boy_pen_quiver.stl"))
    ap.add_argument("--colors", help="also write vertices, faces and face colours to this .npz")
    a = ap.parse_args()

    q = Dims(a.pen_d, a.clearance, a.magnet_d, a.magnet_t)
    m = build(q, a.step)
    print("pen overlap mm3:", round((m ^ pens(q, a.pen_d / 2, 145)).volume(), 3))
    back = m.rotate((0, 90, 0)).slice(-0.05).area()
    print(f"flat back area {back:.0f} mm2")
    n = write_stl(m, a.out)
    b = m.bounding_box()
    print(f"{a.out}: {n} triangles, volume {m.volume() / 1000:.1f} cm3, "
          f"size {b[3] - b[0]:.1f} (out from PC) x {b[4] - b[1]:.1f} x {b[5] - b[2]:.1f} mm")
    if a.colors:
        mesh = m.to_mesh()
        v, f = np.asarray(mesh.vert_properties)[:, :3], np.asarray(mesh.tri_verts)
        pl = parts(v[f].mean(1).astype(np.float32), q)
        rgb = np.array([COLORS[c] for c, _ in pl])[np.argmin([d for _, d in pl], axis=0)]
        np.savez(a.colors, v=v, f=f, rgb=rgb, x_pen=q.x_pen, pitch=q.pitch,
                 o=Q_C - Q_HALF * Q_S, s=Q_S, t=Q_T)


if __name__ == "__main__":
    main()
