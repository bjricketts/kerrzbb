"""Python bindings for kerrzbb (ctypes over the C ABI in include/kerrzbb.h).

    import numpy as np
    from kerrzbb import KerrzBB

    model = KerrzBB()
    edges = np.geomspace(0.1, 50, 201)
    flux = model(edges, a=0.9, incl=60, mass=10, mdot=1, distance=10)
    flux, jac = model(edges, a=0.9, incl=60, mass=10, mdot=1, distance=10,
                      free=("a", "incl"))

    # With emission from inside the ISCO (fullkerr; mdot is then the true rate):
    flux = model(edges, a=0.2, incl=35, mass=8.5, mdot=1.0, distance=3,
                 plunging=True, delta_j=0.04, fcol_isco=1.7, xi=1.7)

The shared library is located from, in order: the `library` argument, the
KERRZBB_LIBRARY environment variable, and zig-out/lib in the repository.
Build it with `zig build lib -Doptimize=ReleaseSafe`.
"""

import ctypes
import os
import sys
from pathlib import Path

import numpy as np

__all__ = ["KerrzBB", "KerrzBBError", "PARAMETERS", "KERRBB_PARAMETERS",
           "PLUNGING_PARAMETERS", "IMAGE_FIELDS"]

#: Parameter names in Jacobian-column order (bit k of the free mask).
PARAMETERS = ("eta", "a", "incl", "mass", "mdot", "distance", "fcol", "norm", "r_in",
              "delta_j", "fcol_isco", "xi")
#: The parameters that can be free without the plunging region ...
KERRBB_PARAMETERS = PARAMETERS[:9]
#: ... and with it.
PLUNGING_PARAMETERS = ("a", "incl", "mass", "mdot", "distance", "fcol", "norm",
                       "delta_j", "fcol_isco", "xi")


class _Params(ctypes.Structure):
    _fields_ = [(name, ctypes.c_double) for name in PARAMETERS[:9]] + [
        ("use_r_in", ctypes.c_int),
        ("limb_darkening", ctypes.c_int),
        ("returning_radiation", ctypes.c_int),
        ("plunging", ctypes.c_int),
        ("delta_j", ctypes.c_double),
        ("fcol_isco", ctypes.c_double),
        ("xi", ctypes.c_double),
    ]


class _Options(ctypes.Structure):
    _fields_ = [
        ("n_theta", ctypes.c_size_t),
        ("n_rho", ctypes.c_size_t),
        ("n_outer", ctypes.c_size_t),
        ("n_energy", ctypes.c_size_t),
        ("r_break", ctypes.c_double),
        ("r_out", ctypes.c_double),
        ("observer_distance", ctypes.c_double),
        ("n_radii", ctypes.c_size_t),
        ("n_psi", ctypes.c_size_t),
        ("n_chi", ctypes.c_size_t),
        ("r_max", ctypes.c_double),
        ("n_threads", ctypes.c_size_t),
        ("energy_grid", ctypes.c_int),
        ("grid_step", ctypes.c_double),
        ("n_plunge", ctypes.c_size_t),
        ("horizon_offset", ctypes.c_double),
        ("plunge_alpha", ctypes.c_double),
        ("plunge_steps", ctypes.c_size_t),
        ("n_plunge_radii", ctypes.c_size_t),
        ("n_plunge_psi", ctypes.c_size_t),
    ]


class _ImageSample(ctypes.Structure):
    _fields_ = [(name, ctypes.c_double) for name in
                ("alpha", "beta", "area", "r", "g", "cos_em", "flux", "weight", "x0")]


#: Fields of the structured array returned by KerrzBB.image_samples.
IMAGE_FIELDS = tuple(name for name, _ in _ImageSample._fields_)


class KerrzBBError(RuntimeError):
    def __init__(self, code, message):
        super().__init__(f"kerrzbb error {code}: {message}")
        self.code = code


def _find_library(explicit=None):
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    if os.environ.get("KERRZBB_LIBRARY"):
        candidates.append(Path(os.environ["KERRZBB_LIBRARY"]))
    suffix = ".dylib" if sys.platform == "darwin" else ".dll" if os.name == "nt" else ".so"
    repo = Path(__file__).resolve().parents[2]
    candidates.append(repo / "zig-out" / "lib" / f"libkerrzbb{suffix}")
    for c in candidates:
        if c.is_file():
            return str(c)
    raise FileNotFoundError(
        "libkerrzbb not found; build it with `zig build lib` or set KERRZBB_LIBRARY. "
        f"Tried: {', '.join(map(str, candidates))}"
    )


def _make_params(eta, a, incl, mass, mdot, distance, fcol, norm, r_in, limb_darkening,
                 returning_radiation, plunging, delta_j, fcol_isco, xi):
    return _Params(
        eta=eta, a=a, incl=incl, mass=mass, mdot=mdot, distance=distance,
        fcol=fcol, norm=norm, r_in=0.0 if r_in is None else r_in,
        use_r_in=int(r_in is not None), limb_darkening=int(limb_darkening),
        returning_radiation=int(returning_radiation), plunging=int(plunging),
        delta_j=delta_j, fcol_isco=fcol_isco, xi=xi,
    )


class KerrzBB:
    """Callable kerrzbb model with a cache of the ray tracing.

    Keyword options override the numerical defaults: n_theta, n_rho, n_outer,
    n_energy, r_break, r_out, observer_distance (image), n_radii, n_psi, n_chi,
    r_max (returning radiation), n_threads (0: one per CPU), energy_grid,
    grid_step, n_plunge, horizon_offset, plunge_alpha, plunge_steps,
    n_plunge_radii, n_plunge_psi (plunging region). Calls that change only mass, mdot, distance, fcol, eta, norm,
    delta_j, fcol_isco or xi reuse the cached ray tracing. An instance is not
    thread-safe.
    """

    def __init__(self, library=None, **options):
        self._lib = ctypes.CDLL(_find_library(library))
        lib = self._lib
        lib.kzbb_default_options.restype = _Options
        lib.kzbb_free_count.argtypes = [ctypes.c_uint32]
        lib.kzbb_free_count.restype = ctypes.c_int
        lib.kzbb_evaluate.argtypes = [
            ctypes.POINTER(_Params), ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_double), ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(_Options),
        ]
        lib.kzbb_evaluate.restype = ctypes.c_int
        lib.kzbb_model_create.argtypes = [ctypes.POINTER(_Options)]
        lib.kzbb_model_create.restype = ctypes.c_void_p
        lib.kzbb_model_destroy.argtypes = [ctypes.c_void_p]
        lib.kzbb_model_destroy.restype = None
        lib.kzbb_model_evaluate.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(_Params), ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_double), ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ]
        lib.kzbb_model_evaluate.restype = ctypes.c_int
        lib.kzbb_status_string.argtypes = [ctypes.c_int]
        lib.kzbb_status_string.restype = ctypes.c_char_p
        lib.kzbb_version.restype = ctypes.c_char_p
        lib.kzbb_image_sample_count.argtypes = [ctypes.POINTER(_Params), ctypes.POINTER(_Options)]
        lib.kzbb_image_sample_count.restype = ctypes.c_size_t
        lib.kzbb_image_samples.argtypes = [
            ctypes.POINTER(_Params), ctypes.POINTER(_Options),
            ctypes.POINTER(_ImageSample), ctypes.c_size_t,
        ]
        lib.kzbb_image_samples.restype = ctypes.c_int

        self.options = lib.kzbb_default_options()
        for key, value in options.items():
            if key not in dict(_Options._fields_):
                raise TypeError(f"unknown option {key!r}")
            setattr(self.options, key, int(value) if key == "energy_grid" else value)
        self._model = lib.kzbb_model_create(ctypes.byref(self.options))
        if not self._model:
            raise ValueError("invalid options")

    def __del__(self):
        model = getattr(self, "_model", None)
        if model:
            self._lib.kzbb_model_destroy(model)
            self._model = None

    @property
    def version(self):
        return self._lib.kzbb_version().decode()

    def __call__(self, edges, *, a, incl, mass, mdot, distance, eta=0.0, fcol=1.7,
                 norm=1.0, r_in=None, limb_darkening=False,
                 returning_radiation=False, plunging=False, delta_j=0.0,
                 fcol_isco=1.7, xi=0.0, free=()):
        """Photon flux per bin (photons cm^-2 s^-1) for bin edges in keV.

        Returns `flux` if `free` is empty, otherwise `(flux, jacobian)` with
        `jacobian[b, k] = d flux[b] / d free_k`, the columns ordered as in
        PARAMETERS (not as given in `free`). The inclination is in degrees,
        and so is its derivative.

        With `plunging=True` the model includes emission from inside the ISCO
        (fullkerr, Mummery et al. 2024), parameterised by the ISCO stress
        `delta_j`, the ISCO colour correction `fcol_isco` and its index `xi`;
        `mdot` is then the true accretion rate, `eta` must be 0 and `r_in`
        None. With `returning_radiation` the plunging region also irradiates
        the disc and is irradiated itself. The parameters that can be free are
        KERRBB_PARAMETERS without plunging and PLUNGING_PARAMETERS with it.
        """
        edges = np.ascontiguousarray(edges, dtype=np.float64)
        if edges.ndim != 1 or edges.size < 2:
            raise ValueError("edges must be a 1-d array with at least two values")
        n_bins = edges.size - 1

        mask = 0
        for name in free:
            if name not in PARAMETERS:
                raise ValueError(f"unknown parameter {name!r}")
            mask |= 1 << PARAMETERS.index(name)
        n_free = self._lib.kzbb_free_count(mask)

        params = _make_params(eta, a, incl, mass, mdot, distance, fcol, norm, r_in,
                              limb_darkening, returning_radiation, plunging, delta_j,
                              fcol_isco, xi)
        flux = np.empty(n_bins)
        jac = np.empty((n_bins, n_free)) if n_free else None
        dp = ctypes.POINTER(ctypes.c_double)
        status = self._lib.kzbb_model_evaluate(
            self._model, ctypes.byref(params), mask, edges.ctypes.data_as(dp), n_bins,
            flux.ctypes.data_as(dp), jac.ctypes.data_as(dp) if n_free else None,
        )
        if status != 0:
            raise KerrzBBError(status, self._lib.kzbb_status_string(status).decode())
        return (flux, jac) if n_free else flux

    def image_samples(self, *, a, incl, mass, mdot, distance, eta=0.0, fcol=1.7,
                      norm=1.0, r_in=None, limb_darkening=False,
                      returning_radiation=False, plunging=False, delta_j=0.0,
                      fcol_isco=1.7, xi=0.0):
        """The image-plane samples behind the spectrum, as a structured array.

        Fields (see IMAGE_FIELDS): alpha, beta (image plane, r_g), area
        (d alpha d beta, r_g^2; 0 for captured rays), r, g, cos_em, flux
        (ftilde_out(r)), weight and x0, such that

            N(E) = sum_k weight_k E^2 / (exp(x0_k E) - 1)

        in photons keV^-1 cm^-2 s^-1; kT_k = 1 / x0_k keV is the observed colour
        temperature. The first n_theta * (n_plunge + n_rho) samples form the
        strong-field polar grid (theta-major; for each angle the n_plunge
        plunging-region samples come first, only with `plunging`), the rest
        the weak-field region beyond r_break. Uses this object's options; not
        cached.
        """
        params = _make_params(eta, a, incl, mass, mdot, distance, fcol, norm, r_in,
                              limb_darkening, returning_radiation, plunging, delta_j,
                              fcol_isco, xi)
        n = self._lib.kzbb_image_sample_count(ctypes.byref(params), ctypes.byref(self.options))
        buf = (_ImageSample * n)()
        status = self._lib.kzbb_image_samples(ctypes.byref(params), ctypes.byref(self.options), buf, n)
        if status != 0:
            raise KerrzBBError(status, self._lib.kzbb_status_string(status).decode())
        dtype = np.dtype([(name, np.float64) for name in IMAGE_FIELDS])
        return np.frombuffer(bytes(buf), dtype=dtype).copy()

    def free_order(self, free):
        """The Jacobian column order for a given set of free parameters."""
        return tuple(p for p in PARAMETERS if p in set(free))
