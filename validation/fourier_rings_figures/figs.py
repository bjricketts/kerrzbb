"""Figures for the Fourier-ring write-up. No titles (house style)."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.abspath(__file__))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from toy import *
from rings import *

C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
INK, MUTED, GRID = "#222222", "#666666", "#e5e5e5"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False,
                     "savefig.bbox": "tight", "savefig.dpi": 200})
OUT = os.path.join(HERE, "figures", "")
em = line_emissivity


def grid(a):
    a.grid(True, color=GRID, lw=0.6)
    a.set_axisbelow(True)


# ---------------------------------------------------------------- Fig 1
def fig_geometry():
    d = Disc(60, 6, 60)
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw={"width_ratios": [1, 1.25]})
    # (a) image plane coloured by g with ring contours
    phi = np.linspace(0, 2 * np.pi, 400)
    rr = np.geomspace(6, 30, 160)
    R, P = np.meshgrid(rr, phi, indexing="ij")
    X, Y = d.xy(R, P)
    G = d.g(R, P)
    pc = ax[0].pcolormesh(Y, X, G, cmap="RdBu_r", shading="gouraud", vmin=0.55, vmax=1.45)
    ax[0].contour(Y, X, G, levels=[0.8, 0.95, 1.1, 1.25], colors=INK, linewidths=0.6,
                  linestyles=":")
    for rk in (6, 8, 12, 20, 30):
        x, y = d.xy(np.full_like(phi, rk), phi)
        ax[0].plot(y, x, color=INK, lw=0.7)
    for rk, p0, dy, va in ((6, 0.0, -0.8, "top"), (30, np.pi, 0.8, "bottom")):
        x, y = d.xy(np.array([float(rk)]), np.array([p0]))
        ax[0].text(y[0], x[0] + dy, f"$r={rk}$", fontsize=7, color=INK, ha="center", va=va)
    # one image-angle ray for orientation
    ax[0].set_aspect("equal")
    ax[0].set_xlabel(r"$\alpha$  [$r_g$]")
    ax[0].set_ylabel(r"$\beta$  [$r_g$]")
    cb = fig.colorbar(pc, ax=ax[0], fraction=0.046, pad=0.03)
    cb.set_label("$g$")
    ax[0].text(0.02, 0.98, "(a)", transform=ax[0].transAxes, va="top")
    # (b) g(phi) on one ring, with a level and its sublevel set
    rk = 8.0
    g, W = ring_samples(d, rk, 32, em)
    Rg = Ring(g, W)
    pp = np.linspace(0, 2 * np.pi, 800)
    gp = Rg.g(pp)
    lv = 0.95
    ax[1].fill_between(pp, 0.5, 1.3, where=gp < lv, color=C[0], alpha=0.12, lw=0,
                       label=r"sublevel set $\{\varphi: g<\ell\}$")
    ax[1].plot(pp, gp, color=C[0], lw=2, label=r"$g_M(\varphi)$ (trig. interpolant)")
    ph = np.arange(32) * 2 * np.pi / 32
    ax[1].plot(ph, g, "o", ms=3.5, color=C[0], mfc="white", label="samples $g_j$, $M=32$")
    ax[1].axhline(lv, color=C[1], lw=1.2, ls="--", label=r"bin edge $\ell$")
    ax[1].plot(Rg.ext, Rg.gext, "s", ms=6, color=C[2], label=r"extrema $\varphi^\pm$")
    for k in range(2):
        a, b = Rg.ext[k], Rg.ext[(k + 1) % 2]
        b = b + 2 * np.pi if b <= a else b
        th = Rg._root_on_arc(np.array([lv]), a, b, Rg.gext[k], Rg.gext[(k + 1) % 2])
        ax[1].plot(np.mod(th, 2 * np.pi), [lv], "^", ms=7, color=C[1])
    ax[1].plot([], [], "^", color=C[1], ms=7, label=r"crossings $\varphi_c$")
    ax[1].set_xlim(0, 2 * np.pi)
    ax[1].set_ylim(0.5, 1.3)
    ax[1].set_xticks([0, np.pi / 2, np.pi, 3 * np.pi / 2, 2 * np.pi],
                     ["0", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"])
    ax[1].set_xlabel(r"ring parameter $\varphi$ (disc azimuth)")
    ax[1].set_ylabel("$g$")
    grid(ax[1])
    ax[1].legend(fontsize=6.5, loc="upper right")
    ax[1].text(0.02, 0.98, f"(b)  $r={rk:g}$", transform=ax[1].transAxes, va="top")
    fig.tight_layout()
    fig.savefig(OUT + "fig_geometry.pdf")


# ---------------------------------------------------------------- Fig 2
def fig_coeffs():
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.8), sharey=True)
    m = np.arange(1, 200)
    for a, incl in zip(ax[:2], (60, 80)):
        d = Disc(incl, 6, 60)
        for k, rk in enumerate((6, 12, 40)):
            g, W = ring_samples(d, rk, 512, em)
            R = Ring(g, W)
            a.semilogy(m, np.abs(R.cg[m]) / abs(R.cg[0]), color=C[k], lw=1.6, label=f"$r={rk}$")
        beta = np.sin(np.radians(incl)) / np.sqrt(6.0)
        rho = (1 - np.sqrt(1 - beta**2)) / beta
        a.semilogy(m, 2 * rho**m, color=C[0], lw=1, ls=":", label=r"Doppler only, $r=6$")
        sig = np.arctanh(np.cos(np.radians(incl)))
        a.semilogy(m, np.exp(-sig * m), color=INK, lw=1, ls="--", label=r"$e^{-\sigma_c m}$")

    # (c) stretched coordinate at 85 deg
    incl = 85
    d = Disc(incl, 6, 60)
    sig = np.arctanh(np.cos(np.radians(incl)))
    kopt = np.sqrt(1 / np.tanh(sig / 2))
    Mx = 1024
    s_ = np.arange(Mx) * 2 * np.pi / Mx
    for k, kap in enumerate((1.0, 2.0, kopt)):
        phi = 2 * np.arctan2(kap * np.sin(s_ / 2), np.cos(s_ / 2))
        g = d.g(np.full(Mx, 6.0), phi)
        c = np.abs(np.fft.rfft(g)) / Mx
        ax[2].semilogy(m, c[m] / c[0], color=C[k], lw=1.6,
                       label=fr"$\kappa={kap:.1f}$" + (" (opt.)" if k == 2 else ""))
    se = 2 * np.arctanh(1 / kopt)
    ax[2].semilogy(m, np.exp(-sig * m), color=INK, lw=1, ls="--")
    ax[2].semilogy(m, np.exp(-se * m), color=C[2], lw=1, ls="--")

    for a in ax:
        a.set_ylim(1e-16, 1)
        a.set_xlim(0, 200)
        a.set_xlabel("harmonic $m$")
        grid(a)
        a.legend(fontsize=6.5, loc="upper right", bbox_to_anchor=(1.0, 0.9))
    ax[2].legend(fontsize=6.5, loc="lower left")
    ax[0].set_ylabel(r"$|\hat g_m| / \hat g_0$")
    for a, lab in zip(ax, ("(a)  $i=60^\\circ$", "(b)  $i=80^\\circ$", "(c)  $i=85^\\circ$, $r=6$")):
        a.text(0.97, 0.97, lab, transform=a.transAxes, ha="right", va="top")
    fig.tight_layout()
    fig.savefig(OUT + "fig_coeffs.pdf")


# ---------------------------------------------------------------- Fig 3
def fig_kinks():
    d = Disc(60, 6, 60)
    rs = np.geomspace(6, 60, 1500)
    src = lambda r: Ring(*ring_samples(d, r, 64, em))
    gmin, gmax = extremal_curves(src, rs)
    lv0, lv1 = 1.10, 1.12
    G0 = np.array([src(r).cumulative([lv0, lv1]) for r in rs])
    K = G0[:, 1] - G0[:, 0]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
    ax[0].plot(rs, gmax, color=C[1], lw=2, label=r"$g_{\max}(r)$")
    ax[0].plot(rs, gmin, color=C[0], lw=2, label=r"$g_{\min}(r)$")
    for lv in (lv0, lv1):
        ax[0].axhline(lv, color=MUTED, lw=0.8, ls="--")
    rk = kink_radii(src, lv0, np.geomspace(6, 60, 200), *extremal_curves(src, np.geomspace(6, 60, 200)))
    rk += kink_radii(src, lv1, np.geomspace(6, 60, 200), *extremal_curves(src, np.geomspace(6, 60, 200)))
    for r_ in rk:
        ax[0].axvline(r_, color=C[2], lw=1)
    ax[0].set_xscale("log")
    ax[0].set_xlabel("$r$  [$r_g$]")
    ax[0].set_ylabel("$g$")
    ax[0].legend(fontsize=7, loc="lower right")
    ax[0].text(0.03, 0.72, "(a)", transform=ax[0].transAxes, va="bottom")
    grid(ax[0])
    ax[1].plot(rs, K, color=C[0], lw=2)
    for r_ in rk:
        ax[1].axvline(r_, color=C[2], lw=1, label=r"kink radii $r^\star$" if r_ == rk[0] else None)
    ax[1].set_xscale("log")
    ax[1].set_xlabel("$r$  [$r_g$]")
    ax[1].set_ylabel(fr"$K_k(r)$, bin $[{lv0}, {lv1})$")
    ax[1].legend(fontsize=7, loc="center right")
    ax[1].text(0.97, 0.97, "(b)", transform=ax[1].transAxes, ha="right", va="top")
    grid(ax[1])
    fig.tight_layout()
    fig.savefig(OUT + "fig_kinks.pdf")


# ---------------------------------------------------------------- Fig 4
def fig_convergence():
    edges = np.geomspace(0.35, 1.45, 121)
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
    # (a) azimuthal: M at fixed radial rule (panel-split, n = 24 per panel)
    for k, incl in enumerate((30, 60, 80)):
        d = Disc(incl, 6, 60)
        Ms = (8, 12, 16, 24, 32, 48, 64, 96, 128)
        ref = None
        vals = []
        rs = np.array([7.0, 15.0, 40.0])
        refs = [Ring(*ring_samples(d, r, 1024, em)).binned(edges) for r in rs]
        for M in Ms:
            e = 0.0
            for r, rf in zip(rs, refs):
                e = max(e, np.abs(Ring(*ring_samples(d, r, M, em)).binned(edges) - rf).sum() / rf.sum())
            vals.append(e)
        ax[0].semilogy(Ms, np.maximum(vals, 1e-16), "o-", color=C[k], lw=1.6, ms=4, label=f"$i={incl}^\\circ$")
        if incl == 80:
            sig = np.arctanh(np.cos(np.radians(incl)))
            kap = np.sqrt(1 / np.tanh(sig / 2))
            vals = []
            for M in Ms:
                e = 0.0
                for r, rf in zip(rs, refs):
                    s_ = np.arange(M) * 2 * np.pi / M
                    ph = 2 * np.arctan2(kap * np.sin(s_ / 2), np.cos(s_ / 2))
                    dph = kap / (np.cos(s_ / 2) ** 2 + kap**2 * np.sin(s_ / 2) ** 2)
                    R_ = np.full(M, r)
                    g_ = d.g(R_, ph)
                    W_ = em(r) * g_**3 * d.jac(R_, ph) * dph
                    e = max(e, np.abs(Ring(g_, W_).binned(edges) - rf).sum() / rf.sum())
                vals.append(e)
            ax[0].semilogy(Ms, np.maximum(vals, 1e-16), "o--", color=C[k], lw=1.6, ms=4,
                           label=fr"$i={incl}^\circ$, stretched ($\kappa={kap:.1f}$)")
    ax[0].set_xlabel("samples per ring $M$")
    ax[0].set_ylabel("L1 error of binned ring (worst of 3 radii)")
    ax[0].legend(fontsize=7)
    grid(ax[0])
    ax[0].text(0.02, 0.03, "(a)", transform=ax[0].transAxes)
    # (b) radial
    sty = {"gauss": (C[1], "s", r"Gauss in $\log r$"),
           "cheb_panel": (C[0], "o", "Chebyshev rings + split panels")}
    for incl, ls in ((60, "-"), (80, "--")):
        res = json.load(open(os.path.join(HERE, f"conv_{incl}.json")))
        for key, (c, mk, lab) in sty.items():
            x, y = np.array(res[key]).T
            ax[1].loglog(x, np.maximum(y, 1e-16), ls=ls, marker=mk, color=c, lw=1.6, ms=4,
                         label=f"{lab}, $i={incl}^\\circ$")
    ax[1].set_xlabel("rays traced")
    ax[1].set_ylabel("L1 error of binned line profile")
    ax[1].legend(fontsize=6.5, loc="lower left")
    grid(ax[1])
    ax[1].text(0.97, 0.97, "(b)", transform=ax[1].transAxes, ha="right", va="top")
    fig.tight_layout()
    fig.savefig(OUT + "fig_convergence.pdf")


# ---------------------------------------------------------------- Fig 5
def fig_derivative():
    edges = np.geomspace(0.35, 1.45, 121)
    gc = np.sqrt(edges[1:] * edges[:-1])
    h = np.radians(0.05)

    def ring_kernel(incl_rad):
        d = Disc(np.degrees(incl_rad), 6, 60)
        cr = ChebRings(d, 24, 64, em)
        return np.diff(kernel_panels(d, cr.ring, edges, 16))


    cache = os.path.join(HERE, "deriv.npz")
    i0 = np.radians(60)
    if os.path.exists(cache):
        z = np.load(cache)
        dK, frozen, fd_hist = z["dK"], z["frozen"], z["fd_hist"]
    else:
        dK = (ring_kernel(i0 + h) - ring_kernel(i0 - h)) / (2 * h)

        def b1(incl_rad):
            d = Disc(np.degrees(incl_rad), 6, 60)
            r, p, g, w = b1_samples(d, 256, 128)
            return g, r**-3 * g**3 * w

        g0, _ = b1(i0)
        bins0 = np.searchsorted(edges, g0) - 1
        gp, wp = b1(i0 + h)
        gm, wm = b1(i0 - h)
        frozen = np.zeros(len(gc))
        ok = (bins0 >= 0) & (bins0 < len(gc))
        np.add.at(frozen, bins0[ok], ((wp - wm) / (2 * h))[ok])
        fd_hist = (histogram(gp, wp, edges) - histogram(gm, wm, edges)) / (2 * h)
        np.savez(cache, dK=dK, frozen=frozen, fd_hist=fd_hist)
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
    scale = np.abs(dK).max()
    for a, lim in zip(ax, ((0.35, 1.45), (0.5, 1.19))):
        a.plot(gc, fd_hist / scale, color=MUTED, lw=0.8, label="histogram, finite difference")
        a.plot(gc, frozen / scale, color=C[1], lw=1.6, label="histogram, autodiff (bins fixed)")
        a.plot(gc, dK / scale, color=C[0], lw=2, label="Fourier rings")
        a.set_xlim(*lim)
        a.set_xlabel("$g$ (bin centre)")
        grid(a)
    sel = (gc > 0.5) & (gc < 1.19)
    ymax = 1.3 * np.abs(dK[sel] / scale).max()
    ax[1].set_ylim(-ymax, ymax)
    ax[0].set_ylabel(r"$\partial N_k/\partial i$  (normalised)")
    ax[0].legend(fontsize=6.5, loc="lower left")
    ax[0].text(0.03, 0.97, "(a)", transform=ax[0].transAxes, va="top")
    ax[1].text(0.03, 0.97, "(b) zoom", transform=ax[1].transAxes, va="top")
    fig.tight_layout()
    fig.savefig(OUT + "fig_derivative.pdf")


if __name__ == "__main__":

    os.makedirs(OUT, exist_ok=True)
    which = sys.argv[1:] or ["geometry", "coeffs", "kinks", "convergence", "derivative"]
    for w in which:
        globals()["fig_" + w]()
        print("done", w, flush=True)
