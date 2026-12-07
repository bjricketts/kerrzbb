"""Fig. A2 (fig_li05_grid.pdf): the image grid of Li et al. (2005), uniform
in ln r' and phi' on the image plane projected onto the disc plane
(alpha = r' cos phi', beta = r' sin phi' cos i), at a = 0.9, i = 70 deg, with
the image of r_in = r_ms ray traced with kerrz. 48 x 22 elements, from
r' = r_in to r' = R_MAX (display only)."""

import argparse

import numpy as np

import kzfig as K

N_PHI, N_R = 48, 22
R_MAX = K.R_BR          # outer end of the displayed grid
SUB = 6                 # sub-rays per element side for the cut test
ZOOM = 16               # half-width of panels (a) and (b), in r_g


def element_rays(r_in, ci, sub):
    """Rays at sub x sub points in each element: inside = lands below r_in or captured."""
    dphi = 2 * np.pi / N_PHI
    dl = np.log(R_MAX / r_in) / N_R
    u = (np.arange(sub) + 0.5) / sub
    PH = (np.arange(N_PHI)[:, None, None, None] + u[None, None, :, None]) * dphi
    LR = np.log(r_in) + (np.arange(N_R)[None, :, None, None] + u[None, None, None, :]) * dl
    PH, LR = np.broadcast_arrays(PH, LR)
    rp = np.exp(LR)
    r, _, _ = K.rays(rp * np.cos(PH), rp * np.sin(PH) * ci, r_in=r_in)
    return (~np.isfinite(r)) | (r < r_in)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="fig_li05_grid.pdf")
    args = ap.parse_args()

    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    from matplotlib.patches import Rectangle

    K.style()
    r_in = K.r_ms(K.A_SPIN)
    ci = np.cos(np.radians(K.INCL))
    th, rho = K.contour(r_in, n=1440)
    ca, cb = rho * np.cos(th), rho * np.sin(th)            # image of r_in on the sky
    cx, cy = ca, cb / ci                                   # ... on the projected disc plane
    c_rp = np.hypot(cx, cy)
    c_phi = np.mod(np.arctan2(cy, cx), 2 * np.pi)

    # Element classification: one ray at the centre decides; sub-rays find the cut elements.
    centre = element_rays(r_in, ci, 1)[..., 0, 0]
    inside = element_rays(r_in, ci, SUB).reshape(N_PHI, N_R, -1).mean(-1)
    cut = (inside > 0) & (inside < 1)

    # Brightness on the sky for panel (b).
    al = np.linspace(-ZOOM, ZOOM, 700)
    be = np.linspace(-ZOOM * 0.62, ZOOM * 0.62, 440)
    A, B = np.meshgrid(al, be)
    r, g, f0 = K.rays(A, B)
    with np.errstate(invalid="ignore"):
        bright = np.where(np.isfinite(r) & (f0 > 0), g**4 * f0, np.nan)
    bright /= np.nanmax(bright)

    phi_e = 2 * np.pi * np.arange(N_PHI + 1) / N_PHI
    rp_e = r_in * np.exp(np.log(R_MAX / r_in) * np.arange(N_R + 1) / N_R)
    t = np.linspace(0, 2 * np.pi, 721)
    gl = dict(color="0.4", lw=0.3)

    fig = plt.figure(figsize=(K.TEXTWIDTH, 0.36 * K.TEXTWIDTH))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.2, 1.25], wspace=0.28,
                          left=0.06, right=0.99, bottom=0.17, top=0.97)
    axa, axb, axc = (fig.add_subplot(gs[k]) for k in range(3))

    # (a) projected disc plane
    for rr in rp_e:
        axa.plot(rr * np.cos(t), rr * np.sin(t), **gl)
    for p in phi_e[:-1]:
        axa.plot([rp_e[0] * np.cos(p), rp_e[-1] * np.cos(p)], [rp_e[0] * np.sin(p), rp_e[-1] * np.sin(p)], **gl)
    axa.plot(r_in * np.cos(t), r_in * np.sin(t), color="k", lw=0.8, ls="--")
    axa.plot(cx, cy, color=K.BLUE, lw=1.0)
    axa.set_xlim(-ZOOM, ZOOM)
    axa.set_ylim(-ZOOM, ZOOM)
    axa.set_aspect("equal")
    axa.set_xlabel(r"$r^{\prime}\cos\varphi^{\prime}$ ($r_g$)")
    axa.set_ylabel(r"$r^{\prime}\sin\varphi^{\prime}$ ($r_g$)")
    K.label(axa, "(a)")

    # (b) on the sky
    greys = LinearSegmentedColormap.from_list("bg", ["#ffffff", "#5a5a5a"])
    axb.pcolormesh(al, be, bright, norm=LogNorm(1e-3, 1), cmap=greys, shading="auto", rasterized=True)
    for rr in rp_e:
        axb.plot(rr * np.cos(t), rr * np.sin(t) * ci, **gl)
    for p in phi_e[:-1]:
        axb.plot([rp_e[0] * np.cos(p), rp_e[-1] * np.cos(p)],
                 [rp_e[0] * np.sin(p) * ci, rp_e[-1] * np.sin(p) * ci], **gl)
    axb.plot(ca, cb, color=K.BLUE, lw=1.0)
    axb.set_xlim(al[0], al[-1])
    axb.set_ylim(be[0], be[-1])
    axb.set_aspect("equal")
    axb.set_xlabel(r"$\alpha$ ($r_g$)")
    axb.set_ylabel(r"$\beta$ ($r_g$)")
    K.label(axb, "(b)")

    # (c) the computational grid
    dphi = 360 / N_PHI
    for j in range(N_PHI):
        for i in range(N_R):
            fc = K.ORANGE if cut[j, i] else ("0.72" if centre[j, i] else None)
            if fc is not None:
                axc.add_patch(Rectangle((np.degrees(phi_e[j]), np.log(rp_e[i])), dphi,
                                        np.log(rp_e[i + 1] / rp_e[i]), fc=fc, ec="none",
                                        alpha=0.85 if cut[j, i] else 1.0))
    for p in phi_e:
        axc.axvline(np.degrees(p), **gl)
    for rr in rp_e:
        axc.axhline(np.log(rr), **gl)
    order = np.argsort(c_phi)
    axc.plot(np.degrees(c_phi[order]), np.log(c_rp[order]), color=K.BLUE, lw=1.0)
    axc.set_xlim(0, 360)
    axc.set_xticks([0, 90, 180, 270, 360])
    axc.set_ylim(np.log(rp_e[0]), np.log(rp_e[-1]))
    yt = [3, 5, 10, 20, 50]
    axc.set_yticks(np.log(yt))
    axc.set_yticklabels([str(v) for v in yt])
    axc.set_xlabel(r"$\varphi^{\prime}$ (deg)")
    axc.set_ylabel(r"$r^{\prime}$ ($r_g$, log scale)")
    axc.text(0.02, 0.97, "(c)", transform=axc.transAxes, ha="left", va="top", fontsize=8,
             bbox=dict(fc="white", ec="none", pad=1))

    fig.savefig(args.out)
    print("wrote", args.out)
    print(f"image of r_in: r' from {c_rp.min():.2f} (near side) to {c_rp.max():.2f} (far side); "
          f"{int(centre.sum())} elements inside r_in, {int(cut.sum())} cut")


if __name__ == "__main__":
    main()