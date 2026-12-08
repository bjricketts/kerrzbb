import os, sys, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from toy import *
from rings import *
incl = float(sys.argv[1]); M = int(sys.argv[2])
d = Disc(incl, 6, 60); em = line_emissivity
edges = np.geomspace(0.35, 1.45, 121)
exact = lambda r: Ring(*ring_samples(d, r, M, em))
t = time.time()
ref = np.diff(kernel_panels(d, exact, edges, 48)); tot = ref.sum()
L1 = lambda K: float(np.abs(K - ref).sum() / tot)
res = {"panel_exact": [], "gauss": [], "cheb_panel": []}
for n in (4, 6, 8, 12, 16, 24, 32):
    res["panel_exact"].append((n, L1(np.diff(kernel_panels(d, exact, edges, n)))))
for nr in (25, 50, 100, 200, 400):
    res["gauss"].append((nr * M, L1(np.diff(kernel_gauss(d, edges, nr, M, em)))))
for nc in (8, 12, 16, 24, 32, 48, 64):
    cr = ChebRings(d, nc, M, em)
    res["cheb_panel"].append((cr.n_rays, L1(np.diff(kernel_panels(d, cr.ring, edges, 32)))))
print(json.dumps(res), f"# {time.time()-t:.0f}s")
json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"conv_{int(incl)}.json"), "w"))
