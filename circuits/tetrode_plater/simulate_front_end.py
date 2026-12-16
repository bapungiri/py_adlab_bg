"""Check the plater front end: closed-loop stability and impedance accuracy.

Circuit: node N (selected wire) -> unity buffer A1 -> R1 -> inverting integrator
A2 (Cc) -> Riso -> bath node B. Rset feeds the set current into N; Rf || Cf sits
from B to N. Values marked 'est.' are estimates, so they are swept or pessimistic.

Stability uses the closed-loop poles of the linear circuit (G + sC) x = 0, not a
phase margin, because this circuit has nested loops.
"""
import itertools
import numpy as np
from scipy.linalg import eig

A0, ZO = 1e6, 375.0  # open-loop gain; open-loop output impedance, est.
RF, RON = 100e6, 300.0  # mux on-resistance at +/-5 V, est.
N, A1, O1, M, A2, O2, B, E = range(8)


def build(rs, ce, cf, cc, cin, cbath, r1, riso, rset, gbw=10e6, buffered=True):
    """Return (G, C). Electrode = rs in series with capacitance ce (None: rs only)."""
    G, C = np.zeros((8, 8)), np.zeros((8, 8))

    def link(X, i, j, y):
        for p, q, v in ((i, i, y), (j, j, y), (i, j, -y), (j, i, -y)):
            X[p, q] += v

    G[N, N] += 1 / rset
    C[N, N] += cin
    link(G, B, N, 1 / RF)
    link(C, B, N, cf)
    link(G, B, E, 1 / (rs + RON))
    if ce is None:
        link(G, E, N, 1e6)
    else:
        link(C, E, N, ce)
    # op-amps: (1/A0 + s/(2 pi GBW)) * a = vplus - vminus, then ZO to the pin
    for a, o in ((A1, O1), (A2, O2)):
        G[a, a] += 1 / A0
        C[a, a] += 1 / (2 * np.pi * gbw)
        G[o, o] += 1 / ZO
        G[o, a] -= 1 / ZO
    G[A1, N] -= 1
    G[A1, O1] += 1
    G[A2, M] += 1
    link(G, O1 if buffered else N, M, 1 / r1)
    link(C, M, O2, cc)
    C[M, M] += 8e-12
    link(G, O2, B, 1 / riso)
    C[B, B] += cbath
    return G, C


def worst(rs, ce, **d):
    """Return (largest real part of any pole, lowest damping ratio) over corners."""
    re, zeta = -np.inf, np.inf
    for ci, cb, rset in itertools.product(
            (50e-12, 150e-12, 400e-12), (1e-10, 1e-9, 5e-9), (1e6, 1e7)):
        G, C = build(rs, ce, cin=ci, cbath=cb, rset=rset, **d)
        p = eig(-G, C, right=False)
        p = p[np.isfinite(p) & (abs(p) < 1e12)]
        re, zeta = max(re, p.real.max()), min(zeta, (-p.real / abs(p)).min())
    return re, zeta


def reading(z, f=1005.0, c_sib=0.0, **d):
    """Return bath voltage per amp of set current, for complex electrode z."""
    s = 2j * np.pi * f
    G, C = build(1e15, None, **d)
    Y = G + s * C
    y = 1 / (z + RON) + s * c_sib
    for p, q, v in ((B, B, y), (N, N, y), (B, N, -y), (N, B, -y)):
        Y[p, q] += v
    b = np.zeros(8, complex)
    b[N] = -1
    return np.linalg.solve(Y, b)[B]


cap = lambda z: 1 / (2 * np.pi * 1e3 * z)
loads = {
    "short (park)": (1.0, None), "100k cal": (1e5, None), "1M cal": (1e6, None),
    "10M cal": (1e7, None), "50k electrode": (5e3, cap(50e3)),
    "250k electrode": (5e3, cap(250e3)), "2M electrode": (5e3, cap(2e6)),
    "open": (1e12, None),
    "cal 5k+560p": (5e3, 560e-12), "cal 5k+100p": (5e3, 100e-12),
    "high-Rs 50k+1n": (50e3, 1e-9),
}
base = dict(r1=10e3, riso=470.0)
designs = {
    "Cc330p Cf3.3": dict(base, cc=330e-12, cf=3.3e-12),
    "Cc1n Cf3.3": dict(base, cc=1e-9, cf=3.3e-12),
    "Cc1n Cf10": dict(base, cc=1e-9, cf=10e-12),
    "Cc2.2n Cf10": dict(base, cc=2.2e-9, cf=10e-12),
}
print("Lowest damping ratio over Cin 50-400 pF, Cbath 0.1-5 nF, Rset 1M/10M")
print("(UNSTABLE = a pole in the right half-plane; >0.5 is comfortable)")
print(" " * 16 + "".join(n.rjust(14) for n in designs))
for name, (rs, ce) in loads.items():
    cells = []
    for d in designs.values():
        re, z = worst(rs, ce, **d)
        cells.append("UNSTABLE" if re > 1e-3 else f"{z:.2f}")
    print(f"{name:16s}" + "".join(c.rjust(14) for c in cells))

k = dict(designs["Cc1n Cf10"], cin=150e-12, cbath=1e-9, rset=1e7)
# The circuit is linear, so reading m = (a z + b) / (c z + 1): three known loads
# (short, 1M, open) give a, b, c.
m0, m1, minf = (reading(z, **k) for z in (0.0, 1e6, 1e13))
c = (m1 - m0) / (1e6 * (minf - m1))
fix = lambda m: (m - m0) / (c * (minf - m))
print("\n|Z| error at 1005 Hz, Cc1n Cf10: raw / calibrated / calibrated with "
      "30 pF coupling to sibling wires (pessimistic est.)")
for z in (50e3, 100e3, 250e3, 1e6, 2e6, 5e6):
    ze = 5e3 + z * 1j ** -0.9
    ms = reading(ze, **k), reading(ze, c_sib=30e-12, **k)
    e = [100 * (abs(q) / abs(ze) - 1) for q in (ms[0], fix(ms[0]), fix(ms[1]))]
    print(f"  {z/1e3:6.0f}k  " + "  ".join(f"{v:7.2f}%" for v in e))
