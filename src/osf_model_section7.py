import numpy as np
from scipy.optimize import fsolve

P = dict(gam=0.95, dlt=0.80, th=6.0, n=2)          # gamma, delta, theta, Hill exponent
K = 0.5                                             # Hill half-saturation

def g(x, n):
    """Influence of transitioned neighbours. n = 1 is linear, n >= 2 cooperative."""
    return x if n == 1 else x ** n / (K ** n + x ** n)

def rhs(e, f, gam, dlt, th, n, dr=0.0, t_em=1.0, t_me=1.0):
    """de/dt for the one-dimensional reduction of section 7.1, with m = 1 - e."""
    m = 1.0 - e
    tau_em = t_em * f * (1.0 - gam * e + th * g(m, n))
    tau_me = t_me * (1.0 - dlt * m)
    return e * m * dr + tau_me * m - tau_em * e

def interior_roots(f, gridsize=200001, **kw):
    """Interior fixed points by sign change on a dense grid, refined by bisection."""
    xs = np.linspace(1e-9, 1 - 1e-9, gridsize)
    v = np.array([rhs(x, f, **kw) for x in xs])
    out = []
    for i in np.where(np.sign(v[:-1]) * np.sign(v[1:]) < 0)[0]:
        a, b = xs[i], xs[i + 1]
        for _ in range(80):
            c = 0.5 * (a + b)
            if np.sign(rhs(a, f, **kw)) == np.sign(rhs(c, f, **kw)):
                a = c
            else:
                b = c
        out.append(0.5 * (a + b))
    return out

# --- Result 1: linear influence is monostable across the scanned grid -------------
multi = []
for th in (1, 3, 6, 10):
    for gam in (0.5, 0.8, 0.95, 1.0):
        for dlt in (0.5, 0.8, 0.95, 1.0):
            for f in np.linspace(0.1, 4, 80):
                if len(interior_roots(f, 20001, gam=gam, dlt=dlt, th=th, n=1)) > 1:
                    multi.append((th, gam, dlt, f))
print("linear influence: parameter sets with >1 interior fixed point =", len(multi))   # 0 of 5120

# --- Result 2: exact fold points under cooperative influence ----------------------
def d_rhs(e, f, h=1e-7, **kw):
    return (rhs(e + h, f, **kw) - rhs(e - h, f, **kw)) / (2 * h)

def fold(seed):
    return fsolve(lambda v: [rhs(v[0], v[1], **P), d_rhs(v[0], v[1], **P)], seed)

lo, hi = fold([0.61, 0.164]), fold([0.95, 0.322])
print("lower fold: e* = %.4f at f = %.5f" % (lo[0], lo[1]))   # 0.6097, 0.16351
print("upper fold: e* = %.4f at f = %.5f" % (hi[0], hi[1]))   # 0.9531, 0.32244
