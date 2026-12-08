"""Table 2 of the paper, recomputed: L1 errors of the binned line on the test
disc, against (a) the reference of conv.py (exact rings at the same M, 48-node
panels; the table's convention) and (b) a reference at much higher M, which
also counts the azimuthal error of the M-sample rings."""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.abspath(__file__))
import numpy as np
from toy import Disc, b1_samples, reltrans_samples, histogram, line_emissivity
from rings import Ring, ring_samples, ChebRings, kernel_panels, kernel_gauss

incl, M, M_hi = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
em = line_emissivity
edges = np.geomspace(0.35, 1.45, 121)
d = Disc(incl, 6, 60)
t0 = time.time()
ref = np.diff(kernel_panels(d, lambda r: Ring(*ring_samples(d, r, M, em)), edges, 48))
ref_hi = np.diff(kernel_panels(d, lambda r: Ring(*ring_samples(d, r, M_hi, em)), edges, 48))
L1 = lambda K, R: float(np.abs(K - R).sum() / R.sum())
rows = [("ref(M) vs ref(M_hi)", 0, L1(ref, ref_hi), 0.0)]

def add(name, rays, K):
    rows.append((name, int(rays), L1(K, ref), L1(K, ref_hi)))
    print(f"{incl:3.0f} {name:32s} rays={rays:9d}  vs ref(M)={rows[-1][2]:.2e}  vs ref(M_hi)={rows[-1][3]:.2e}", flush=True)

s = reltrans_samples(d, 1600, 1600)
add("binned polar camera 1600^2", 1600 * 1600, histogram(s[2], s[0] ** -3 * s[2] ** 3 * s[3], edges))
if incl == 60:
    s = b1_samples(d, 1024, 512)
    add("boundary-fitted 1024x512", 1024 * 512, histogram(s[2], s[0] ** -3 * s[2] ** 3 * s[3], edges))
add("rings, Gauss n_r=400", 400 * M, np.diff(kernel_gauss(d, edges, 400, M, em)))
for nc in ((16, 24) if incl == 60 else (16,)):
    cr = ChebRings(d, nc, M, em)
    add(f"rings, Chebyshev Nc={nc}", cr.n_rays, np.diff(kernel_panels(d, cr.ring, edges, 32)))
json.dump(rows, open(os.path.join(HERE, f"table2_{int(incl)}.json"), "w"), indent=1)
print(f"ref(M) vs ref(M_hi): {rows[0][2]:.2e}   ({time.time()-t0:.0f} s)")
