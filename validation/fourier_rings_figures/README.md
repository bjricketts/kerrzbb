# Fourier-rings paper: main-text figures and Table 2

Needs Python 3 with numpy, scipy and matplotlib.

- `toy.py`: Schwarzschild test disc in the Beloborodov approximation
- `rings.py`: the Fourier-ring line kernel
- `figs.py`: Figs 1–5, written to `figures/` as `fig_geometry.pdf`, `fig_coeffs.pdf`, `fig_kinks.pdf`, `fig_derivative.pdf` and `fig_convergence.pdf`
- `conv.py`: data for Fig. 5(b) (`conv_60.json`, `conv_80.json`, included)
- `table2.py`, `m96.py`: Table 2 and the abstract numbers

Figures (Fig. 4 caches `deriv.npz` on its first run):

```
python3 figs.py
```

One figure at a time:

```
python3 figs.py geometry coeffs kinks derivative convergence
```

Regenerating the Fig. 5(b) data (about 6 min at 60° and 10 min at 80° on two cores):

```
python3 conv.py 60 64
python3 conv.py 80 128
```

Table 2 (each run takes about 10 min):

```
python3 table2.py 60 64 192
python3 table2.py 80 128 384
python3 m96.py
```
