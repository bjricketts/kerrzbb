"""Fourier-ring line kernels: exact energy binning of a line on rings of
constant disc radius (see the Fourier-ring write-up).

A ring is sampled at M equispaced values of a periodic coordinate (in
kerrzbb, s_j = 2 pi j / M with image angle tan(theta) = sqrt(cos i) tan(s); see
image.traceRing). From the samples of the redshift g and the
weight W (emissivity x g^3 x |Jacobian|) we form trigonometric interpolants,
find the extrema of g, and integrate W exactly over the sublevel set
{g < l} for each bin edge l, using the crossings of g = l and the termwise
antiderivative of W.

RingBatch processes many rings as arrays and assumes two extrema per ring;
Ring is the general (slower) version used when that assumption fails.
src/rings.zig is the compiled version (validation/ring_kernel.zig times it).
"""
import numpy as np
from numpy.polynomial.legendre import leggauss


def _fac(H, M):
    fac = np.full(H, 2.0)
    fac[0] = 1.0
    if M % 2 == 0:
        fac[-1] = 1.0
    return fac


class TwoExtremaError(ValueError):
    pass


class RingBatch:
    """Q rings given as sample arrays g, W of shape (Q, M)."""

    def __init__(self, g, W, oversample=16):
        g = np.atleast_2d(np.asarray(g, float))
        W = np.atleast_2d(np.asarray(W, float))
        Q, M = g.shape
        self.M = M
        self.cg = np.fft.rfft(g, axis=1) / M
        self.cw = np.fft.rfft(W, axis=1) / M
        H = self.cg.shape[1]
        self.m = np.arange(H)
        self.fac = _fac(H, M)
        self.total = 2 * np.pi * self.cw[:, 0].real
        self._extrema(oversample)

    def _powers(self, phi, H):
        z = np.exp(1j * phi)
        e = np.empty(phi.shape + (H,), complex)
        e[..., 0] = 1.0
        if H > 1:
            np.cumprod(np.broadcast_to(z[..., None], phi.shape + (H - 1,)), axis=-1, out=e[..., 1:])
        return e

    def _eval(self, c, phi, k=0, rows=None):
        cc = c if rows is None else c[rows]
        e = self._powers(phi, len(self.m))
        coef = (self.fac * cc * (1j * self.m) ** k)[:, None, :]
        return np.einsum("qph,qph->qp", e, coef).real

    def g(self, phi, k=0, rows=None):
        return self._eval(self.cg, phi, k, rows)

    def C(self, phi):
        """Antiderivative of W from 0, valid on the whole real line."""
        mm = self.m[1:]
        e = (self._powers(phi, len(self.m))[..., 1:] - 1.0) / (1j * mm)
        coef = (self.fac[1:] * self.cw[:, 1:])[:, None, :]
        return self.cw[:, 0].real[:, None] * phi + np.einsum("qph,qph->qp", e, coef).real

    def _extrema(self, q):
        Q, M = self.cg.shape[0], self.M
        L = q * M
        spec = np.zeros((Q, L // 2 + 1), complex)
        spec[:, : self.cg.shape[1]] = self.fac * self.cg * (1j * self.m) / 2
        spec[:, 0] *= 2
        dg = np.fft.irfft(spec * L, n=L, axis=1)
        nxt = np.roll(dg, -1, axis=1)
        p = np.arange(L) * 2 * np.pi / L
        down = (dg > 0) & (nxt <= 0)
        up = (dg < 0) & (nxt >= 0)
        if not (np.all(down.sum(1) == 1) and np.all(up.sum(1) == 1)):
            raise TwoExtremaError("a ring has other than two extrema")
        h = 2 * np.pi / L
        rows = np.arange(Q)

        def start(mask):
            j = np.argmax(mask, axis=1)
            a, b = dg[rows, j], nxt[rows, j]
            return p[j] + h * a / (a - b)

        x = np.stack([start(up), start(down)], axis=1)
        for _ in range(6):
            x = x - self.g(x, 1) / self.g(x, 2)
        x = np.mod(x, 2 * np.pi)
        self.phimin, self.phimax = x[:, 0], x[:, 1]
        gx = self.g(x)
        self.gmin, self.gmax = gx[:, 0], gx[:, 1]

    def _roots(self, lv, a, b, rising, iters=60):
        """Unique root of g = lv on [a, b] per (ring, level): safeguarded
        Newton, bisecting whenever a step leaves the bracket or the bracket
        failed to halve; converged entries drop out."""
        Q, P = lv.shape
        ga, gb = self.g(a), self.g(b)
        x0 = a + (b - a) * (lv - ga) / (gb - ga)
        rows = np.repeat(np.arange(Q), P)
        X, LO, HI, LV = x0.ravel().copy(), a.ravel().copy(), b.ravel().copy(), lv.ravel()
        WID = HI - LO
        act = np.arange(Q * P)
        res = X.copy()
        for _ in range(iters):
            if act.size == 0:
                break
            r_, x_ = rows[act], X[act]
            f = self.g(x_[:, None], 0, r_)[:, 0] - LV[act]
            d1 = self.g(x_[:, None], 1, r_)[:, 0]
            below = (f < 0) if rising else (f > 0)
            lo = np.where(below, x_, LO[act])
            hi = np.where(below, HI[act], x_)
            with np.errstate(divide="ignore", invalid="ignore"):
                xn = x_ - f / d1
            nw = hi - lo
            bad = (xn <= lo) | (xn >= hi) | ~np.isfinite(xn) | (nw > 0.5 * WID[act])
            xn = np.where(bad, 0.5 * (lo + hi), xn)
            LO[act], HI[act], WID[act], X[act] = lo, hi, nw, xn
            conv = (np.abs(xn - x_) < 1e-15) | (nw < 1e-15)
            res[act[conv]] = xn[conv]
            act = act[~conv]
        res[act] = X[act]
        return res.reshape(Q, P)

    def cumulative(self, levels):
        """G = int W H(l - g) dphi for each ring and level. `levels` has shape
        (P,) (same levels on every ring) or (Q, P)."""
        Q = self.cg.shape[0]
        levels = np.asarray(levels, float)
        lv = np.broadcast_to(levels, (Q, levels.shape[-1])).copy()
        out = np.zeros_like(lv)
        gmin, gmax = self.gmin[:, None], self.gmax[:, None]
        full = lv >= gmax
        out[full] = np.broadcast_to(self.total[:, None], lv.shape)[full]
        mid = (lv > gmin) & (lv < gmax)
        if not mid.any():
            return out
        pmin = self.phimin[:, None] * np.ones_like(lv)
        pmax = self.phimax[:, None] * np.ones_like(lv)
        pmax_r = np.where(pmax > pmin, pmax, pmax + 2 * np.pi)
        pmin_f = np.where(pmin > pmax, pmin, pmin + 2 * np.pi)
        l_safe = np.where(mid, lv, 0.5 * (gmin + gmax))
        phr = self._roots(l_safe, pmin, pmax_r, True)
        phf = self._roots(l_safe, pmax, pmin_f, False)
        # {g < l} = [phf, pmin_f] U [pmin, phr] = [phf - 2 pi, phr] (mod 2 pi)
        phf = np.where(phf > phr, phf - 2 * np.pi, phf)
        val = self.C(phr) - self.C(phf)
        out[mid] = val[mid]
        return out


class Ring:
    """One ring, any number of extrema (general, slow)."""

    def __init__(self, g, W, oversample=16):
        g = np.asarray(g, float)
        W = np.asarray(W, float)
        self.M = M = len(g)
        self.cg = np.fft.rfft(g) / M
        self.cw = np.fft.rfft(W) / M
        self.m = np.arange(len(self.cg))
        self.fac = _fac(len(self.m), M)
        self.total = 2 * np.pi * self.cw[0].real
        L = M * oversample
        p = np.arange(L) * 2 * np.pi / L
        d = self.g(p, 1)
        s = np.sign(d)
        idx = np.nonzero(s != np.roll(s, -1))[0]
        if len(idx) == 0:
            self.ext, self.gext = np.array([]), np.array([])
            return
        h = 2 * np.pi / L
        x = p[idx] + h * d[idx] / (d[idx] - np.roll(d, -1)[idx])
        for _ in range(8):
            x = x - self.g(x, 1) / self.g(x, 2)
        self.ext = np.sort(np.mod(x, 2 * np.pi))
        self.gext = self.g(self.ext)

    def g(self, phi, k=0):
        e = np.exp(1j * np.outer(np.atleast_1d(phi), self.m))
        return (e @ (self.fac * self.cg * (1j * self.m) ** k)).real

    def C(self, phi):
        phi = np.atleast_1d(phi)
        mm = self.m[1:]
        e = (np.exp(1j * np.outer(phi, mm)) - 1.0) / (1j * mm)
        return self.cw[0].real * phi + (e @ (self.fac[1:] * self.cw[1:])).real

    def _root(self, lv, a, b, rising):
        lo, hi = a, b
        ga, gb = self.g(a)[0], self.g(b)[0]
        x, width = a + (b - a) * (lv - ga) / (gb - ga), b - a
        for _ in range(100):
            f = self.g(x)[0] - lv
            if (f < 0) == rising:
                lo = x
            else:
                hi = x
            xn = x - f / self.g(x, 1)[0]
            nw = hi - lo
            if not (lo < xn < hi) or nw > 0.5 * width:
                xn = 0.5 * (lo + hi)
            width = nw
            if abs(xn - x) < 1e-15 or nw < 1e-15:
                return xn
            x = xn
        return x

    def cumulative(self, levels):
        levels = np.atleast_1d(levels)
        if len(self.ext) == 0:
            return np.where(levels > self.g(0.0)[0], self.total, 0.0)
        out = np.zeros(len(levels))
        n = len(self.ext)
        for k in range(n):
            a, b = self.ext[k], self.ext[(k + 1) % n]
            if b <= a:
                b += 2 * np.pi
            ga, gb = self.gext[k], self.gext[(k + 1) % n]
            Ca, Cb = self.C(np.array([a, b]))
            rising = gb > ga
            for i, lv in enumerate(levels):
                if lv >= max(ga, gb):
                    out[i] += Cb - Ca
                elif lv > min(ga, gb):
                    Ct = self.C(self._root(lv, a, b, rising))[0]
                    out[i] += (Ct - Ca) if rising else (Cb - Ct)
        return out


def cumulative(g, W, levels):
    """G for rings g, W of shape (Q, M) at `levels` ((P,) or (Q, P)); batched
    when every ring has two extrema, else ring by ring."""
    try:
        return RingBatch(g, W).cumulative(levels)
    except TwoExtremaError:
        levels = np.asarray(levels, float)
        lv = np.broadcast_to(levels, (len(g), levels.shape[-1]))
        return np.array([Ring(gq, wq).cumulative(lq) for gq, wq, lq in zip(g, W, lv)])


def extremal_values(g, W):
    try:
        R = RingBatch(g, W)
        return R.gmin, R.gmax
    except TwoExtremaError:
        rings = [Ring(gq, wq) for gq, wq in zip(g, W)]
        return np.array([r.gext.min() for r in rings]), np.array([r.gext.max() for r in rings])


# ---------------------------------------------------------------------------
class ChebRings:
    """Ring samples traced at Chebyshev points in log r, interpolated to any
    radius with the barycentric formula."""

    def __init__(self, radii, G, W):
        self.radii = np.asarray(radii, float)
        self.r_in, self.r_out = self.radii.min(), self.radii.max()
        self.la = np.log(self.r_in)
        self.ls = np.log(self.r_out / self.r_in)
        self.t = 2 * (np.log(self.radii) - self.la) / self.ls - 1
        self.G, self.W = np.asarray(G, float), np.asarray(W, float)
        n = len(self.radii)
        lam = (-1.0) ** np.arange(n)
        lam[0] *= 0.5
        lam[-1] *= 0.5
        self.lam = lam

    def samples(self, r):
        t = 2 * (np.log(np.atleast_1d(r)) - self.la) / self.ls - 1
        diff = t[:, None] - self.t[None, :]
        exact = np.abs(diff) < 1e-14
        diff[exact] = 1.0
        B = self.lam / diff
        B /= B.sum(axis=1, keepdims=True)
        rows = exact.any(axis=1)
        B[rows] = exact[rows].astype(float)
        return B @ self.G, B @ self.W


def kink_radii(src, levels, n_scan=200, iters=50):
    """Radii where each level equals the minimum or maximum of g on a ring:
    bracketed on a scan, refined by batched bisection."""
    rs = np.geomspace(src.r_in, src.r_out, n_scan)
    gmin, gmax = extremal_values(*src.samples(rs))
    out = [[] for _ in levels]
    J, which, a, b, fa = [], [], [], [], []
    for w_, arr in ((0, gmin), (1, gmax)):
        f = arr[None, :] - levels[:, None]
        s = np.sign(f)
        jj, ii = np.nonzero(s[:, :-1] != s[:, 1:])
        J += list(jj)
        which += [w_] * len(jj)
        a += list(rs[ii])
        b += list(rs[ii + 1])
        fa += list(f[jj, ii])
    if not J:
        return out
    J, which, a, b, fa = map(np.array, (J, which, a, b, fa))
    for _ in range(iters):
        c = 0.5 * (a + b)
        lo, hi = extremal_values(*src.samples(c))
        fc = np.where(which == 0, lo, hi) - levels[J]
        same = np.sign(fc) == np.sign(fa)
        a, fa, b = np.where(same, c, a), np.where(same, fc, fa), np.where(same, b, c)
    for j, rr in zip(J, 0.5 * (a + b)):
        out[j].append(rr)
    return [sorted(o) for o in out]


def kernel_panels(src, levels, n):
    """int G_l(r) dr for each level l, with [r_in, r_out] split at that
    level's kink radii and, on each panel [a, b],
    log r = log a + (log b - log a)(1 - cos pi t)/2: the panels span decades
    in r, and the cosine map makes a square-root kink at either end smooth."""
    kinks = kink_radii(src, levels)
    x, w = leggauss(n)
    t = 0.5 * (x + 1)
    wt = 0.5 * w
    u = 0.5 * (1 - np.cos(np.pi * t))
    du = 0.5 * np.pi * np.sin(np.pi * t)
    radii, wts, lev, idx = [], [], [], []
    for j, lv in enumerate(levels):
        brk = [src.r_in] + kinks[j] + [src.r_out]
        for a, b in zip(brk[:-1], brk[1:]):
            la, lb = np.log(a), np.log(b)
            r = np.exp(la + (lb - la) * u)
            radii.append(r)
            wts.append(wt * (lb - la) * du * r)
            lev.append(np.full(n, lv))
            idx.append(np.full(n, j))
    radii, wts = np.concatenate(radii), np.concatenate(wts)
    lev, idx = np.concatenate(lev), np.concatenate(idx)
    G = cumulative(*src.samples(radii), lev[:, None])[:, 0]
    out = np.zeros(len(levels))
    np.add.at(out, idx, wts * G)
    return out
