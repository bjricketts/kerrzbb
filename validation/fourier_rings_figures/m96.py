"""Table 2: the Nc=24 rows at M=80 and 96 (and Nc=32, M=96) at 60 deg, against exact rings with M=192."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.abspath(__file__))
import numpy as np
from toy import Disc, line_emissivity
from rings import Ring, ring_samples, ChebRings, kernel_panels
em = line_emissivity; edges = np.geomspace(0.35, 1.45, 121); d = Disc(60.0, 6, 60)
ref = np.diff(kernel_panels(d, lambda r: Ring(*ring_samples(d, r, 192, em)), edges, 48))
L1 = lambda K: float(np.abs(K - ref).sum() / ref.sum())
out = []
for nc, M in ((24, 80), (24, 96), (32, 96)):
    cr = ChebRings(d, nc, M, em)
    out.append((nc, M, cr.n_rays, L1(np.diff(kernel_panels(d, cr.ring, edges, 32)))))
    print(out[-1], flush=True)
json.dump(out, open(os.path.join(HERE, "m96.json"), "w"))
