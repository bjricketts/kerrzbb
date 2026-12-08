"""Toy disc-image model for comparing disc-integration schemes.

Schwarzschild (M = 1) with Beloborodov's (2002) light-bending approximation,
1 - cos(alpha) = (1 - cos(psi)) (1 - 2/r), which gives a smooth analytic map
from the disc (r, phi) to the image plane (b, theta). Only the direct image.
The point is not GR accuracy: it is a map with the same smoothness structure
as the real one (curved inner-edge contour, smooth periodic g(phi) on rings),
so that convergence orders of the quadrature schemes carry over.

Image-plane angle theta and disc azimuth phi are related by
tan(phi) = tan(theta) cos(i), so lines of constant theta are disc radials here
(not true in Kerr; irrelevant for the convergence arguments).
"""
import numpy as np
from numpy.polynomial.legendre import leggauss


class Disc:
    def __init__(self, incl_deg=60.0, r_in=6.0, r_out=60.0):
        self.i = np.radians(incl_deg)
        self.si, self.ci = np.sin(self.i), np.cos(self.i)
        self.r_in, self.r_out = r_in, r_out

    # ---- forward map (works with complex r, phi for complex-step derivatives)
    def b_of(self, r, phi):
        u = 2.0 / r
        cpsi = self.si * np.cos(phi)
        calpha = 1.0 - (1.0 - cpsi) * (1.0 - u)
        salpha = np.sqrt(1.0 - calpha**2)
        return r * salpha / np.sqrt(1.0 - u)

    def xy(self, r, phi):
        b = self.b_of(r, phi)
        spsi = np.sqrt(1.0 - (self.si * np.cos(phi)) ** 2)
        return b * np.cos(phi) * self.ci / spsi, b * np.sin(phi) / spsi

    def g(self, r, phi):
        b = self.b_of(r, phi)
        spsi = np.sqrt(1.0 - (self.si * np.cos(phi)) ** 2)
        lam = b * np.sin(phi) / spsi * self.si
        return np.sqrt(1.0 - 3.0 / r) / (1.0 - r**-1.5 * lam)

    def jac(self, r, phi):
        """|d(x, y)/d(r, phi)| by complex step."""
        h = 1e-30
        xr, yr = self.xy(r + 1j * h, phi)
        xp, yp = self.xy(r, phi + 1j * h)
        return np.abs(xr.imag * yp.imag - xp.imag * yr.imag) / h**2

    # ---- image-plane helpers
    def phi_of_theta(self, theta):
        return np.arctan2(np.sin(theta) * self.ci, np.cos(theta))

    def r_of_b(self, b, phi, iters=60):
        """Invert b(r; phi) for r (b monotone in r for r >= r_in here)."""
        lo = np.full_like(b, self.r_in * 0.5)
        hi = np.full_like(b, self.r_out * 4.0)
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            big = self.b_of(mid, phi) > b
            hi = np.where(big, mid, hi)
            lo = np.where(big, lo, mid)
        return 0.5 * (lo + hi)


# ---------------------------------------------------------------------------
# Emission models
def temperature(r, r_in, eta=0.0):
    """Zero-torque-like T(r) (Newtonian form); eta > 0 adds a finite inner flux."""
    f = r**-3.0 * (1.0 - (1.0 - eta) * np.sqrt(r_in / r))
    f = np.maximum(f, 0.0)
    f0 = (r_in * 49 / 36) ** -3.0 * (1 - 6 / 7)  # peak of eta=0 case, ~ normalisation
    return (f / f0) ** 0.25


def continuum_weight(d, r, g, E, eta=0.0):
    T = temperature(r, d.r_in, eta)
    x = E / np.maximum(g * T, 1e-300)
    with np.errstate(over="ignore"):
        bb = np.where(T > 0, E**2 / np.expm1(np.minimum(x, 700.0)), 0.0)
    return g**3 * bb


def line_emissivity(r):
    return r**-3.0


# ---------------------------------------------------------------------------
# Schemes producing (r, phi, g, weight) samples on the image plane
def b1_samples(d, n_theta, n_rho):
    """kerrzbb B1: trapezoid in theta, Gauss-Legendre in log(rho) between the
    contours of r_in and r_out."""
    theta = (np.arange(n_theta) + 0.5) * 2 * np.pi / n_theta
    phi = d.phi_of_theta(theta)
    b_in, b_out = d.b_of(d.r_in, phi), d.b_of(d.r_out, phi)
    x, w = leggauss(n_rho)
    la, lspan = np.log(b_in), np.log(b_out / b_in)
    u = 0.5 * (x + 1)
    rho = np.exp(la[:, None] + u[None, :] * lspan[:, None])
    wt = (rho**2 * lspan[:, None] * 0.5 * w[None, :]) * (2 * np.pi / n_theta)
    PHI = np.broadcast_to(phi[:, None], rho.shape)
    r = d.r_of_b(rho, PHI)
    return r.ravel(), PHI.ravel(), d.g(r, PHI).ravel(), wt.ravel()


def reltrans_samples(d, n_ro, n_phi, rn_min=None, rn_max=None):
    """reltrans getrgrid + strans: elliptical polar camera (beta scaled by
    mueff = cos i), log-spaced in rho, midpoint in rho and phi_n; a cell is
    kept iff its centre ray lands on the disc."""
    mu = d.ci
    rn_min = rn_min if rn_min is not None else 0.5 * d.b_of(d.r_in, np.pi)
    if rn_max is None:
        pp = np.linspace(0, 2 * np.pi, 2001)
        rn_max = 1.02 * np.max(d.b_of(d.r_out, pp) / np.sqrt(1 - (d.si * np.cos(pp)) ** 2))
    k = np.arange(n_ro + 1)
    rar = rn_min * (rn_max / rn_min) ** (k / n_ro)
    rn = 0.5 * (rar[1:] + rar[:-1])
    dom = rn * np.diff(rar) * mu * 2 * np.pi / n_phi
    phin = (np.arange(n_phi) + 0.5) * 2 * np.pi / n_phi
    RN, PN = np.meshgrid(rn, phin, indexing="ij")
    W = np.broadcast_to(dom[:, None], RN.shape)
    # reltrans: alpha = rn sin(phin), beta = -rn cos(phin) mueff. Our sky
    # x is along the projected spin axis, y perpendicular to it.
    X, Y = -RN * np.cos(PN) * mu, RN * np.sin(PN)
    b = np.hypot(X, Y)
    theta = np.arctan2(Y, X)
    phi = d.phi_of_theta(theta)
    keep = (b >= d.b_of(d.r_in, phi)) & (b <= d.b_of(d.r_out, phi))
    b, phi, W = b[keep], phi[keep], W[keep]
    r = d.r_of_b(b, phi)
    return r, phi, d.g(r, phi), W


def histogram(g, w, edges):
    out = np.zeros(len(edges) - 1)
    idx = np.searchsorted(edges, g) - 1
    ok = (idx >= 0) & (idx < len(out))
    np.add.at(out, idx[ok], w[ok])
    return out


# ---------------------------------------------------------------------------
# Ring-based line schemes: (r, phi) quadrature with dOmega = |J| dr dphi
def ring_data(d, r, n_phi):
    phi = (np.arange(n_phi)) * 2 * np.pi / n_phi
    R, P = np.meshgrid(r, phi, indexing="ij")
    return phi, d.g(R, P), d.jac(R, P)


def fourier_binned_ring(gk, Wk, edges, oversample=32):
    """Exact-binning of one ring: int W(phi) 1[g(phi) in bin] dphi, where g
    and W are the trigonometric interpolants of samples on a uniform phi grid.
    Crossings of each bin edge are found on a fine grid and refined by Newton
    on the trig polynomial; W is integrated with its termwise antiderivative."""
    n = len(gk)
    cg, cw = np.fft.rfft(gk) / n, np.fft.rfft(Wk) / n
    m = np.arange(len(cg))
    fac = np.where((m == 0) | ((n % 2 == 0) & (m == n // 2)), 1.0, 2.0)

    def ev(c, p, deriv=0):
        e = np.exp(1j * np.outer(p, m))
        return np.real(e @ (fac * c * (1j * m) ** deriv))

    def antider(p):  # int_0^p W
        mm = m[1:]
        terms = fac[1:] * cw[1:] * (np.exp(1j * np.outer(p, mm)) - 1) / (1j * mm)
        return np.real(cw[0]) * p + np.real(terms.sum(axis=1))

    nf = n * oversample
    pf = np.arange(nf) * 2 * np.pi / nf
    gf = ev(cg, pf)
    total = antider(np.array([2 * np.pi]))[0]
    cum = np.empty(len(edges))  # int W 1[g < edge]
    for j, E in enumerate(edges):
        s = gf - E
        if np.all(s < 0):
            cum[j] = total
            continue
        if np.all(s >= 0):
            cum[j] = 0.0
            continue
        sgn = s >= 0
        idx = np.nonzero(sgn != np.roll(sgn, -1))[0]
        p0 = pf[idx] + (2 * np.pi / nf) * s[idx] / (s[idx] - np.roll(s, -1)[idx])
        for _ in range(4):
            p0 = p0 - (ev(cg, p0) - E) / ev(cg, p0, 1)
        p0 = np.mod(p0, 2 * np.pi)
        order = np.argsort(p0)
        p0 = p0[order]
        rising = ev(cg, p0, 1) > 0  # g crosses E upward: leaving {g < E}
        A = antider(p0)
        # sum over intervals [down-crossing, up-crossing] where g < E
        acc = 0.0
        for k in range(len(p0)):
            if not rising[k]:
                kn = (k + 1) % len(p0)
                a, b_ = A[k], A[kn]
                acc += (b_ - a) if kn > k else (total - a + b_)
        cum[j] = acc
    return np.diff(cum)


def line_fourier_rings(d, edges, n_r, n_phi):
    x, w = leggauss(n_r)
    la, lspan = np.log(d.r_in), np.log(d.r_out / d.r_in)
    r = np.exp(la + 0.5 * (x + 1) * lspan)
    wr = r * lspan * 0.5 * w
    _, G, J = ring_data(d, r, n_phi)
    out = np.zeros(len(edges) - 1)
    for k in range(n_r):
        W = line_emissivity(r[k]) * G[k] ** 3 * J[k]
        out += wr[k] * fourier_binned_ring(G[k], W, edges)
    return out


def line_cunningham_kerrz(d, edges, n_r, n_phi, n_gstar, h=1.2e-4):
    """kerrz TableIntegrator-style: per ring, f(g*) on both branches from
    linear interpolation of the traced (g*, f) points, then a uniform g* grid
    on [h, 1-h] with a left-point rule, edges dropped, nearest-bin deposit.
    Radial: same Gauss rule as the Fourier scheme, so only the g treatment
    differs."""
    x, w = leggauss(n_r)
    la, lspan = np.log(d.r_in), np.log(d.r_out / d.r_in)
    r = np.exp(la + 0.5 * (x + 1) * lspan)
    wr = r * lspan * 0.5 * w
    phi, G, J = ring_data(d, r, n_phi)
    gs = np.linspace(h, 1 - h, n_gstar)
    dgs = gs[1] - gs[0]
    out = np.zeros(len(edges) - 1)
    from scipy.optimize import minimize_scalar
    for k in range(n_r):
        g, Jk = G[k], J[k]
        i0, i1 = np.argmin(g), np.argmax(g)
        # refine the extrema (as kerrz optimiseExtrema / Gradus _search_extremal)
        dphi = phi[1] - phi[0]
        ext = []
        for ii, sgn in ((i0, 1.0), (i1, -1.0)):
            res = minimize_scalar(lambda p: sgn * d.g(r[k], p), method="bounded",
                                  bounds=(phi[ii] - dphi, phi[ii] + dphi),
                                  options={"xatol": 1e-13})
            ext.append(res.x)
        # insert the refined extrema into the ring samples
        phi_k = np.concatenate([phi, np.mod(ext, 2 * np.pi)])
        o = np.argsort(phi_k)
        phi_k = phi_k[o]
        g = d.g(r[k], phi_k)
        Jk = d.jac(np.full_like(phi_k, r[k]), phi_k)
        i0, i1 = np.argmin(g), np.argmax(g)
        gmin, gmax = g[i0], g[i1]
        # two monotone branches between the extrema; dOmega = J dphi =
        # J |dphi/dg| dg, which is Cunningham's f up to factors.
        dg = d.g(r[k], phi_k + 1e-30j).imag / 1e-30
        integrand = line_emissivity(r[k]) * g**3 * Jk / np.maximum(np.abs(dg), 1e-300)
        # multiply by sqrt(g*(1-g*)) to get the finite 'f', as CTF codes store
        gst = (g - gmin) / (gmax - gmin)
        f = integrand * np.sqrt(np.clip(gst * (1 - gst), 0, None)) * (gmax - gmin)
        flux_g = np.zeros_like(gs)
        for a_, b_ in ((i0, i1), (i1, i0)):
            idx = np.arange(a_, a_ + ((b_ - a_) % len(g)) + 1) % len(g)
            gb, fb = gst[idx], f[idx]
            o = np.argsort(gb)
            flux_g += np.interp(gs, gb[o], fb[o])
        val = flux_g / np.sqrt(gs * (1 - gs)) * dgs  # left-point
        gphys = gmin + (gmax - gmin) * gs
        out += wr[k] * histogram(gphys, val, edges)
    return out
