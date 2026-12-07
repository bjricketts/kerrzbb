"""Shared helpers for the appendix figures: the kerrzbb ray-tracing driver
(validation/appendix_figures.zig), the figure style and the common grids."""

import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

# Palette of the main-text figures.
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
BLUE, ORANGE, GREEN, YELLOW, PINK = C

# MNRAS widths (inches): \textwidth = 174 mm, \columnwidth = 84 mm.
TEXTWIDTH = 174 / 25.4
COLUMNWIDTH = 84 / 25.4

A_SPIN = 0.9
INCL = 70.0
R_BR = 60.0


def driver():
    """Path of the appendix-figures executable (zig-out/bin of the kerrzbb checkout)."""
    exe = os.environ.get("KERRZBB_APPENDIX")
    if exe:
        return Path(exe)
    repo = Path(os.environ.get("KERRZBB_DIR", Path(__file__).resolve().parent.parent))
    exe = repo / "zig-out" / "bin" / "appendix-figures"
    if not exe.is_file():
        raise FileNotFoundError(
            f"{exe} not found: build it in the kerrzbb checkout with "
            "`zig build appendix-figures -Doptimize=ReleaseFast` and set KERRZBB_DIR")
    return exe


def _run(*args):
    subprocess.run([str(driver()), *map(str, args)], check=True)


def rays(alpha, beta, a=A_SPIN, incl=INCL, r_in=None):
    """First equatorial crossing radius (nan if captured), redshift and the
    zero-torque flux for rays at impact parameters (alpha, beta)."""
    r_in = r_ms(a) if r_in is None else r_in
    alpha = np.asarray(alpha, float)
    shape = alpha.shape
    ab = np.empty((alpha.size, 2))
    ab[:, 0] = alpha.ravel()
    ab[:, 1] = np.asarray(beta, float).ravel()
    with tempfile.TemporaryDirectory() as d:
        fin, fout = Path(d) / "in.bin", Path(d) / "out.bin"
        ab.tofile(fin)
        _run("rays", fout, fin, a, incl, r_in)
        out = np.fromfile(fout).reshape(-1, 3)
    r = np.where(out[:, 0] < 0, np.nan, out[:, 0])
    return r.reshape(shape), out[:, 1].reshape(shape), out[:, 2].reshape(shape)


def contour(r, n=720, a=A_SPIN, incl=INCL):
    """Image of the disc radius r: (theta, rho) at theta = 2 pi j / n, closed."""
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "c.bin"
        _run("contour", f, a, incl, r, n)
        rho = np.fromfile(f)
    theta = 2 * np.pi * np.arange(n) / n
    return np.append(theta, 2 * np.pi), np.append(rho, rho[0])


def bf(m, n, a=A_SPIN, incl=INCL, r_in=None, r_br=R_BR):
    """Boundary-fitted nodes: dict of alpha, beta, w, r, g, f0 (m x n)."""
    r_in = r_ms(a) if r_in is None else r_in
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "bf.bin"
        _run("bf", f, a, incl, r_in, r_br, m, n)
        rows = np.fromfile(f).reshape(m, n, 6)
    return dict(zip(("alpha", "beta", "w", "r", "g", "f0"), np.moveaxis(rows, -1, 0)))


def edge(m, n, lo, hi, steps, a=A_SPIN, incl=INCL, r_br=R_BR):
    """Boundary-fitted sum w g^4 r^-3 and its AD derivative in r_in."""
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "edge.bin"
        _run("edge", f, a, incl, r_br, m, n, lo, hi, steps)
        rows = np.fromfile(f).reshape(-1, 3)
    return rows[:, 0], rows[:, 1], rows[:, 2]


def r_ms(a):
    """Marginally stable orbit (prograde for a > 0)."""
    z1 = 1 + (1 - a * a) ** (1 / 3) * ((1 + a) ** (1 / 3) + (1 - a) ** (1 / 3))
    z2 = np.sqrt(3 * a * a + z1 * z1)
    return 3 + z2 - np.sign(a) * np.sqrt((3 - z1) * (3 + z1 + 2 * z2))


def pixel_centres(m, n, rho_min=0.5, rho_max=1.2 * R_BR):
    """Fixed polar pixel grid: centres (theta [m], rho [n]) and the cell area
    factor rho^2 dlog dtheta [n]; theta_j = 2 pi (j + 1/2) / m."""
    dlog = np.log(rho_max / rho_min) / n
    theta = 2 * np.pi * (np.arange(m) + 0.5) / m
    rho = rho_min * np.exp(dlog * (np.arange(n) + 0.5))
    return theta, rho, rho**2 * dlog * (2 * np.pi / m)


def style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "lines.linewidth": 1.0,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
    })


def label(ax, text, color="k"):
    """Panel label inside the axes, top left."""
    ax.text(0.02, 0.97, text, transform=ax.transAxes, ha="left", va="top", fontsize=8,
            color=color)