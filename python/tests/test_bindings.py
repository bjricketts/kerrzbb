"""Tests for the Python bindings. Run with `python -m pytest python/tests`
or directly with `python python/tests/test_bindings.py`."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kerrzbb import KERRBB_PARAMETERS, PARAMETERS, PLUNGING_PARAMETERS, KerrzBB, KerrzBBError  # noqa: E402

FAST = dict(n_theta=48, n_rho=32, n_outer=16)
EDGES = np.array([0.3, 1.0, 3.0, 8.0])
BASE = dict(eta=0.1, a=0.8, incl=50.0, mass=8.0, mdot=1.2, distance=7.0,
            fcol=1.6, norm=1.0, r_in=3.5)


def test_value_and_jacobian():
    model = KerrzBB(**FAST)
    flux = model(EDGES, **BASE)
    assert flux.shape == (3,) and np.all(flux > 0)

    flux2, jac = model(EDGES, **BASE, free=KERRBB_PARAMETERS)
    assert jac.shape == (3, 9)
    np.testing.assert_array_equal(flux, flux2)

    for k, name in enumerate(KERRBB_PARAMETERS):
        rel = 3e-4 if name in ("a", "incl", "r_in") else 1e-5
        h = rel * max(1.0, abs(BASE[name]))
        up = dict(BASE, **{name: BASE[name] + h})
        dn = dict(BASE, **{name: BASE[name] - h})
        fd = (model(EDGES, **up) - model(EDGES, **dn)) / (2 * h)
        np.testing.assert_allclose(jac[:, k], fd, rtol=3e-5, atol=1e-6 * flux.max(),
                                   err_msg=name)


def test_column_order_follows_parameters():
    model = KerrzBB(**FAST)
    _, full = model(EDGES, **BASE, free=KERRBB_PARAMETERS)
    _, part = model(EDGES, **BASE, free=("fcol", "a"))
    assert model.free_order(("fcol", "a")) == ("a", "fcol")
    np.testing.assert_allclose(part[:, 0], full[:, PARAMETERS.index("a")], rtol=1e-12)
    np.testing.assert_allclose(part[:, 1], full[:, PARAMETERS.index("fcol")], rtol=1e-12)


def test_cache_and_threads():
    serial = KerrzBB(**FAST)
    threaded = KerrzBB(**FAST, n_threads=3)
    for mdot in (1.0, 1.5):
        a = serial(EDGES, **dict(BASE, mdot=mdot), returning_radiation=True)
        b = threaded(EDGES, **dict(BASE, mdot=mdot), returning_radiation=True)
        np.testing.assert_array_equal(a, b)
    try:
        KerrzBB(n_energy=0)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for invalid options")


def test_errors():
    model = KerrzBB(**FAST)
    try:
        model(EDGES, **dict(BASE, a=0.0, r_in=None))
    except KerrzBBError as err:
        assert err.code == 2
    else:
        raise AssertionError("expected KerrzBBError")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)


def test_image_samples_sum_to_spectrum():
    model = KerrzBB(**FAST)
    kw = dict(a=0.9, incl=60, mass=10, mdot=1, distance=10, eta=0.3,
              limb_darkening=True, returning_radiation=True)
    s = model.image_samples(**kw)
    n = model.options.n_theta * (model.options.n_rho + model.options.n_outer)
    assert s.size == n
    edges = np.geomspace(0.5, 20, 41)
    flux = model(edges, **kw)
    # integrate sum_k N_k(E) over each bin in ln E
    x, w = np.polynomial.legendre.leggauss(16)
    le = np.log(edges)
    mid, half = 0.5 * (le[1:] + le[:-1]), 0.5 * (le[1:] - le[:-1])
    E = np.exp(mid[:, None] + half[:, None] * x)
    em = s[s["weight"] > 0]
    nE = (em["weight"] * E[..., None] ** 2 / np.expm1(np.minimum(em["x0"] * E[..., None], 700))).sum(-1)
    ours = (nE * E * w).sum(-1) * half
    np.testing.assert_allclose(ours, flux, rtol=1e-6)
    assert np.all(s["area"] >= 0)
    # weak-field samples: alpha = r cos phi, beta = r sin phi cos i
    outer = s[model.options.n_theta * model.options.n_rho:]
    np.testing.assert_allclose(np.hypot(outer["alpha"], outer["beta"] / np.cos(np.radians(60))),
                               outer["r"], rtol=1e-12)


PLUNGE = dict(a=0.3, incl=55.0, mass=8.5, mdot=1.2, distance=3.0, fcol=1.7, norm=1.1,
              delta_j=0.04, fcol_isco=1.9, xi=1.5)


def test_plunging_value_and_jacobian():
    model = KerrzBB(**FAST, n_plunge=24)
    flux = model(EDGES, **PLUNGE, plunging=True)
    flux2, jac = model(EDGES, **PLUNGE, plunging=True, free=PLUNGING_PARAMETERS)
    np.testing.assert_array_equal(flux, flux2)
    assert jac.shape == (3, len(PLUNGING_PARAMETERS))
    # Columns are in PARAMETERS order, which PLUNGING_PARAMETERS follows.
    assert model.free_order(PLUNGING_PARAMETERS) == PLUNGING_PARAMETERS
    for k, name in enumerate(PLUNGING_PARAMETERS):
        rel = 3e-4 if name in ("a", "incl") else 1e-5
        h = rel * max(1.0, abs(PLUNGE[name]))
        up = dict(PLUNGE, **{name: PLUNGE[name] + h})
        dn = dict(PLUNGE, **{name: PLUNGE[name] - h})
        fd = (model(EDGES, **up, plunging=True) - model(EDGES, **dn, plunging=True)) / (2 * h)
        np.testing.assert_allclose(jac[:, k], fd, rtol=3e-5, atol=1e-6 * flux.max(),
                                   err_msg=name)
    # With no ISCO stress there is no emission inside the ISCO, eta(delta_J) = 0
    # and the true and effective accretion rates coincide: plain kerrbb.
    no_stress = model(EDGES, **dict(PLUNGE, delta_j=0.0), plunging=True)
    kerrbb = model(EDGES, **{k: v for k, v in PLUNGE.items()
                             if k not in ("delta_j", "fcol_isco", "xi")})
    np.testing.assert_allclose(no_stress, kerrbb, rtol=1e-12)


def test_plunging_errors_and_image():
    model = KerrzBB(**FAST, n_plunge=24)
    for kwargs, free in ((dict(eta=0.1), ()), (dict(r_in=6.0), ()), ({}, ("eta",))):
        try:
            model(EDGES, **PLUNGE, **kwargs, plunging=True, free=free)
        except KerrzBBError:
            pass
        else:
            raise AssertionError(f"expected an error for {kwargs}, free={free}")
    try:
        model(EDGES, **{k: v for k, v in PLUNGE.items() if k not in ("delta_j", "fcol_isco", "xi")},
              free=("xi",))
    except KerrzBBError as e:
        assert e.code == 11
    else:
        raise AssertionError("expected an error for free xi without plunging")

    samples = model.image_samples(**PLUNGE, plunging=True)
    assert samples.size == 48 * (24 + 32 + 16)
    edges = np.geomspace(0.3, 8.0, 61)
    e = np.sqrt(edges[1:] * edges[:-1])
    w = samples["weight"][:, None]
    x = np.outer(samples["x0"], e)
    dens = np.where(w > 0, w * e**2 / np.expm1(np.minimum(x, 700)), 0).sum(axis=0)
    flux = model(edges, **PLUNGE, plunging=True)
    # Midpoint rule against the model's Gauss-Legendre bins.
    np.testing.assert_allclose(dens * np.diff(edges), flux, rtol=2e-3)


def test_plunging_with_returning_radiation():
    model = KerrzBB(**FAST, n_plunge=24, n_radii=16, n_psi=16, n_chi=8,
                    n_plunge_radii=8, n_plunge_psi=8)
    plain = model(EDGES, **PLUNGE, plunging=True)
    flux, jac = model(EDGES, **PLUNGE, plunging=True, returning_radiation=True,
                      free=("a", "delta_j"))
    assert np.all(flux > plain)
    h = 1e-5
    up = model(EDGES, **dict(PLUNGE, delta_j=PLUNGE["delta_j"] + h), plunging=True,
               returning_radiation=True)
    dn = model(EDGES, **dict(PLUNGE, delta_j=PLUNGE["delta_j"] - h), plunging=True,
               returning_radiation=True)
    np.testing.assert_allclose(jac[:, 1], (up - dn) / (2 * h), rtol=1e-4)
