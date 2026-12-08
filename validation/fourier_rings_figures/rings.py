"""Reference implementation of the Fourier-ring line kernel (see the write-up).

A ring is a closed curve of constant disc radius r, parameterised by a smooth
2pi-periodic coordinate phi and sampled at M equispaced points. From the samples
of the redshift g and the weight W (= emissivity x g^3 x |Jacobian|) we form the
trigonometric interpolants, locate the extrema of g, split the circle into arcs
on which g is monotone, and integrate W over the sublevel set {g < l} exactly
with the termwise antiderivative of W.
"""
import numpy as np
from numpy.polynomial.legendre import leggauss


class Ring:
    def __init__(self, g, W, oversample=16):
        g = np.asarray(g, float)
        W = np.asarray(W, float)
        self.M = M = len(g)
        self.cg = np.fft.rfft(g) / M
        self.cw = np.fft.rfft(W) / M
        m = np.arange(len(self.cg))
        # weights so that f(phi) = Re sum_m fac_m c_m e^{i m phi}
        fac = np.full(len(m), 2.0)
        fac[0] = 1.0
        if M % 2 == 0:
            fac[-1] = 1.0  # Nyquist term counted once
        self.m, self.fac = m, fac
        self.total = 2 * np.pi * self.cw[0].real
        self.oversample = oversample
        self._find_extrema()

    # ---- trig-polynomial evaluation
    def g(self, phi, k=0):
        phi = np.atleast_1d(phi)
        e = np.exp(1j * np.outer(phi, self.m))
        return (e @ (self.fac * self.cg * (1j * self.m) ** k)).real

    def W(self, phi):
        phi = np.atleast_1d(phi)
        e = np.exp(1j * np.outer(phi, self.m))
        return (e @ (self.fac * self.cw)).real

    def C(self, phi):
        """Antiderivative of W from 0, valid on the whole real line."""
        phi = np.atleast_1d(phi)
        mm = self.m[1:]
        e = (np.exp(1j * np.outer(phi, mm)) - 1.0) / (1j * mm)
        return self.cw[0].real * phi + (e @ (self.fac[1:] * self.cw[1:])).real

    # ---- extrema and monotone arcs
    def _find_extrema(self):
        L = self.M * self.oversample
        p = np.arange(L) * 2 * np.pi / L
        d = self.g(p, 1)
        s = np.sign(d)
        idx = np.nonzero(s != np.roll(s, -1))[0]
        if len(idx) == 0:  # g constant on the ring (face-on): no extrema
            self.ext = np.array([])
            self.gext = np.array([])
            return
        h = 2 * np.pi / L
        x = p[idx] + h * d[idx] / (d[idx] - np.roll(d, -1)[idx])
        for _ in range(8):  # Newton on g'
            x = x - self.g(x, 1) / self.g(x, 2)
        x = np.sort(np.mod(x, 2 * np.pi))
        self.ext = x
        self.gext = self.g(x)

    def cumulative(self, levels):
        """G(l) = int_0^{2pi} W(phi) H(l - g(phi)) dphi for each level l."""
        levels = np.atleast_1d(levels)
        out = np.zeros(len(levels))
        if len(self.ext) == 0:
            return np.where(levels > self.g(0.0)[0], self.total, 0.0)
        n = len(self.ext)
        for k in range(n):
            a, b = self.ext[k], self.ext[(k + 1) % n]
            if b <= a:
                b += 2 * np.pi
            ga, gb = self.gext[k], self.gext[(k + 1) % n]
            Ca, Cb = self.C(np.array([a, b]))
            rising = gb > ga
            lo, hi = min(ga, gb), max(ga, gb)
            full = levels >= hi
            out[full] += Cb - Ca
            mid = (levels > lo) & (levels < hi)
            if np.any(mid):
                th = self._root_on_arc(levels[mid], a, b, ga, gb)
                Ct = self.C(th)
                out[mid] += (Ct - Ca) if rising else (Cb - Ct)
        return out

    def _root_on_arc(self, lv, a, b, ga, gb):
        """Unique root of g = lv on the monotone arc [a, b]: safeguarded Newton."""
        lo = np.full(len(lv), a)
        hi = np.full(len(lv), b)
        x = a + (b - a) * (lv - ga) / (gb - ga)  # secant start
        rising = gb > ga
        width = hi - lo
        for _ in range(100):
            f = self.g(x) - lv
            below = (f < 0) if rising else (f > 0)
            lo = np.where(below, x, lo)
            hi = np.where(below, hi, x)
            xn = x - f / self.g(x, 1)
            # Bisect if Newton leaves the bracket, or if the bracket failed to
            # halve on the last step (Newton can cycle inside the bracket).
            new_width = hi - lo
            bad = (xn <= lo) | (xn >= hi) | ~np.isfinite(xn) | (new_width > 0.5 * width)
            xn = np.where(bad, 0.5 * (lo + hi), xn)
            width = new_width
            if np.max(np.abs(xn - x)) < 1e-15 or np.max(hi - lo) < 1e-15:
                x = xn
                break
            x = xn
        return x

    def binned(self, edges):
        return np.diff(self.cumulative(edges))


# ---------------------------------------------------------------------------
def ring_samples(d, r, M, emissivity):
    phi = np.arange(M) * 2 * np.pi / M
    R = np.full(M, r)
    g = d.g(R, phi)
    return g, emissivity(r) * g**3 * d.jac(R, phi)


def kernel_gauss(d, levels, n_r, M, emissivity):
    """Cumulative kernel int G_l(r) dr with plain Gauss-Legendre in log r."""
    x, w = leggauss(n_r)
    la, ls = np.log(d.r_in), np.log(d.r_out / d.r_in)
    r = np.exp(la + 0.5 * (x + 1) * ls)
    wr = r * ls * 0.5 * w
    out = np.zeros(len(levels))
    for rk, wk in zip(r, wr):
        out += wk * Ring(*ring_samples(d, rk, M, emissivity)).cumulative(levels)
    return out


class ChebRings:
    """Ring samples on a Chebyshev grid in log r, interpolated to any r
    (barycentric formula), so per-edge radial panels cost no new rays."""

    def __init__(self, d, n_c, M, emissivity):
        self.d, self.M = d, M
        k = np.arange(n_c)
        self.t = np.cos(np.pi * k / (n_c - 1))  # Chebyshev points, 2nd kind
        self.la, self.ls = np.log(d.r_in), np.log(d.r_out / d.r_in)
        r = np.exp(self.la + 0.5 * (self.t + 1) * self.ls)
        self.G = np.empty((n_c, M))
        self.Wv = np.empty((n_c, M))
        for i, ri in enumerate(r):
            self.G[i], self.Wv[i] = ring_samples(d, ri, M, emissivity)
        bw = (-1.0) ** k
        bw[0] *= 0.5
        bw[-1] *= 0.5
        self.bw = bw
        self.n_rays = n_c * M

    def at(self, r):
        t = 2 * (np.log(r) - self.la) / self.ls - 1
        diff = t - self.t
        j = np.argmin(np.abs(diff))
        if abs(diff[j]) < 1e-14:
            return self.G[j], self.Wv[j]
        q = self.bw / diff
        q /= q.sum()
        return q @ self.G, q @ self.Wv

    def ring(self, r):
        return Ring(*self.at(r))


def extremal_curves(src, rs):
    gmin, gmax = np.empty(len(rs)), np.empty(len(rs))
    for i, r in enumerate(rs):
        R = src(r)
        gmin[i], gmax[i] = R.gext.min(), R.gext.max()
    return gmin, gmax


def kink_radii(src, level, rs, gmin, gmax):
    """Radii where level = g_min(r) or g_max(r), bracketed on the scan rs and
    refined by bisection on the extremal value of the ring."""
    out = []
    for arr, pick in ((gmin, np.min), (gmax, np.max)):
        f = arr - level
        for i in np.nonzero(np.sign(f[:-1]) != np.sign(f[1:]))[0]:
            a, b = rs[i], rs[i + 1]
            fa = f[i]
            for _ in range(50):
                c = 0.5 * (a + b)
                fc = pick(src(c).gext) - level
                if np.sign(fc) == np.sign(fa):
                    a, fa = c, fc
                else:
                    b = c
            out.append(0.5 * (a + b))
    return sorted(out)


def kernel_panels(d, src, levels, n, n_scan=200):
    """int G_l(r) dr for each level, with panels split at the kink radii of
    that level and the map r = a + (b-a)(1-cos(pi t))/2 on each panel."""
    rs = np.geomspace(d.r_in, d.r_out, n_scan)
    gmin, gmax = extremal_curves(src, rs)
    x, w = leggauss(n)
    t = 0.5 * (x + 1)
    wt = 0.5 * w
    u = 0.5 * (1 - np.cos(np.pi * t))
    du = 0.5 * np.pi * np.sin(np.pi * t)
    out = np.zeros(len(levels))
    for j, lv in enumerate(levels):
        brk = [d.r_in] + kink_radii(src, lv, rs, gmin, gmax) + [d.r_out]
        for a, b in zip(brk[:-1], brk[1:]):
            for tk, wk, uk, dk in zip(t, wt, u, du):
                r = a + (b - a) * uk
                out[j] += wk * (b - a) * dk * src(r).cumulative([lv])[0]
    return out
