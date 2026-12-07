"""Fig. A1 (fig_grids.pdf): the boundary-fitted nodes and the fixed polar
pixel grid on the image plane, a = 0.9, i = 70 deg, r_in = r_ms, r_br = 60,
over the bolometric brightness g^4 ftilde (zero-torque flux)."""

import argparse

import numpy as np

import kzfig as K

M_BF, N_BF = 36, 10           # boundary-fitted nodes
M_PX, N_PX = 36, 22           # pixel grid cells
XLIM, YLIM = (-68, 68), (-28, 30)
ZOOM = (-6.5, 6.5), (-4.5, 6.5)   # inset around the r_in contour
SUB = 6                       # sub-rays per cell side for the straddle test


def brightness(xlim, ylim, nx=900, ny=400):
    al = np.linspace(*xlim, nx)
    be = np.linspace(*ylim, ny)
    A, B = np.meshgrid(al, be)
    r, g, f0 = K.rays(A, B)
    with np.errstate(invalid="ignore"):
        b = np.where(np.isfinite(r) & (f0 > 0), g**4 * f0, np.nan)
    return al, be, b / np.nanmax(b)


def straddling_cells(r_in):
    """Cells of the pixel grid whose area holds rays both inside and outside
    the disc domain r_in <= r < r_br (they straddle a contour)."""
    th_c, rho_c, _ = K.pixel_centres(M_PX, N_PX)
    dth = 2 * np.pi / M_PX
    dlog = np.log(1.2 * K.R_BR / 0.5) / N_PX
    u = (np.arange(SUB) + 0.5) / SUB - 0.5
    TH = th_c[:, None, None, None] + dth * u[None, None, :, None]
    LR = np.log(rho_c)[None, :, None, None] + dlog * u[None, None, None, :]
    TH, LR = np.broadcast_arrays(TH, LR)
    rho = np.exp(LR)
    r, _, _ = K.rays(rho * np.cos(TH), rho * np.sin(TH))
    inside = np.isfinite(r) & (r >= r_in) & (r < K.R_BR)
    frac = inside.reshape(M_PX, N_PX, -1).mean(-1)
    return (frac > 0) & (frac < 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="fig_grids.pdf")
    args = ap.parse_args()

    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm, LinearSegmentedColormap
    from matplotlib.patches import Wedge

    K.style()
    r_in = K.r_ms(K.A_SPIN)
    al, be, b = brightness(XLIM, YLIM)
    contours = [K.contour(r_in), K.contour(K.R_BR)]
    nodes = K.bf(M_BF, N_BF)
    cut = straddling_cells(r_in)

    greys = LinearSegmentedColormap.from_list("bg", ["#ffffff", "#5a5a5a"])
    zb = brightness(*ZOOM, nx=500, ny=420)
    fig, axes = plt.subplots(1, 2, figsize=(K.TEXTWIDTH, 0.47 * K.TEXTWIDTH * (YLIM[1] - YLIM[0]) / (XLIM[1] - XLIM[0]) + 0.45),
                             sharey=True, constrained_layout=True)
    th_e = 2 * np.pi * np.arange(M_PX + 1) / M_PX
    rho_e = 0.5 * np.exp(np.log(1.2 * K.R_BR / 0.5) * np.arange(N_PX + 1) / N_PX)
    t = np.linspace(0, 2 * np.pi, 1441)

    def draw(ax, bgrid, panel, lw):
        im = ax.pcolormesh(bgrid[0], bgrid[1], bgrid[2], norm=LogNorm(1e-3, 1), cmap=greys,
                           shading="auto", rasterized=True)
        if panel == 0:
            ax.plot(nodes["alpha"].ravel(), nodes["beta"].ravel(), "o", ms=1.6 if lw < 0.8 else 2.2,
                    mfc=K.GREEN, mec="none", zorder=3)
        else:
            for j in range(M_PX):
                for i in range(N_PX):
                    if cut[j, i]:
                        ax.add_patch(Wedge((0, 0), rho_e[i + 1], np.degrees(th_e[j]), np.degrees(th_e[j + 1]),
                                           width=rho_e[i + 1] - rho_e[i], fc=K.ORANGE, ec="none", alpha=0.8, zorder=2))
            for rr in rho_e:
                ax.plot(rr * np.cos(t), rr * np.sin(t), color="0.35", lw=0.3)
            for th in th_e[:-1]:
                ax.plot([rho_e[0] * np.cos(th), rho_e[-1] * np.cos(th)],
                        [rho_e[0] * np.sin(th), rho_e[-1] * np.sin(th)], color="0.35", lw=0.3)
        for th, rho in contours:
            ax.plot(rho * np.cos(th), rho * np.sin(th), color=K.BLUE, lw=lw, zorder=4)
        ax.set_aspect("equal")
        return im

    for k, ax in enumerate(axes):
        im = draw(ax, (al, be, b), k, 0.9)
        ax.set_xlim(*XLIM)
        ax.set_ylim(*YLIM)
        ax.set_xlabel(r"$\alpha$ ($r_g$)")
        K.label(ax, "(a)" if k == 0 else "(b)")
        ins = ax.inset_axes([0.735, 0.015, 0.26, 0.42])
        draw(ins, zb, k, 0.8)
        ins.set_xlim(*ZOOM[0])
        ins.set_ylim(*ZOOM[1])
        ins.tick_params(labelsize=5, length=2, pad=1)
        for sp in ins.spines.values():
            sp.set_linewidth(0.5)
        ax.indicate_inset_zoom(ins, edgecolor="0.3", lw=0.5, alpha=1)
    axes[0].set_ylabel(r"$\beta$ ($r_g$)")
    cb = fig.colorbar(im, ax=axes, shrink=0.9, pad=0.01, aspect=25)
    cb.set_label(r"$g^4\tilde f$ (normalised)")
    fig.savefig(args.out)
    print("wrote", args.out, f"({int(cut.sum())} straddling cells of {M_PX * N_PX})")


if __name__ == "__main__":
    main()