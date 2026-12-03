// XSPEC local-model wrapper for kerrzbb.
//
// The shared library is loaded at run time with dlopen, so the XSPEC build
// needs no extra link flags. Point KERRZBB_LIBRARY at libkerrzbb (built with
// `zig build lib -Doptimize=ReleaseSafe`) before starting XSPEC:
//
//     export KERRZBB_LIBRARY=/path/to/kerrzbb/zig-out/lib/libkerrzbb.dylib
//     cd xspec && initpackage kerrzbb lmodel_kerrzbb.dat . && hmake
//     xspec> lmod kerrzbb /path/to/kerrzbb/xspec
//
// Two models (lmodel_kerrzbb.dat); XSPEC supplies the additive norm.
//
// kerrzbb (as kerrbb): eta, a, i [deg], Mbh [M_sun], Mdd [1e18 g/s, Mdot_eff],
// Dbh [kpc], hd (fcol), rflag, lflag.
//
// kerrzbbpl, with emission from inside the ISCO (fullkerr, Mummery et al.
// 2024): a, i [deg], Mbh [M_sun], Mdd [1e18 g/s, the true accretion rate],
// Dbh [kpc], hd (fcol outside the ISCO, fullkerr f1), deltaJ (ISCO stress),
// hdI (fcol at the ISCO, fullkerr f2), xi (fcol = hdI (r_isco/r)^xi inside
// the ISCO), rflag, lflag. With rflag the plunging region irradiates the
// disc and is itself irradiated.
//
// Each model keeps one cached instance per process, so fits that vary only
// Mbh, Mdd, Dbh, hd, eta (kerrzbb) or deltaJ, hdI, xi (kerrzbbpl) skip the
// ray tracing. KERRZBB_THREADS sets the number of threads per evaluation
// (default 1, 0 for one per CPU).

#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>

extern "C" {
#include "../include/kerrzbb.h"
}

namespace {

typedef kzbb_Options (*default_options_fn)(void);
typedef kzbb_Model *(*create_fn)(const kzbb_Options *);
typedef int (*model_evaluate_fn)(kzbb_Model *, const kzbb_Params *, uint32_t,
                                 const double *, size_t, double *, double *);
typedef const char *(*status_fn)(int);

struct Library {
    model_evaluate_fn evaluate = nullptr;
    status_fn status_string = nullptr;
    kzbb_Model *model = nullptr;          // kerrzbb
    kzbb_Model *plunging_model = nullptr; // kerrzbbpl (separate geometry cache)
    bool tried = false;
};

Library &library() {
    static Library lib;
    if (!lib.tried) {
        lib.tried = true;
        const char *path = std::getenv("KERRZBB_LIBRARY");
        if (!path) {
            std::fprintf(stderr, "kerrzbb: set KERRZBB_LIBRARY to the path of libkerrzbb\n");
            return lib;
        }
        void *handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        if (!handle) {
            std::fprintf(stderr, "kerrzbb: dlopen failed: %s\n", dlerror());
            return lib;
        }
        auto defaults = reinterpret_cast<default_options_fn>(dlsym(handle, "kzbb_default_options"));
        auto create = reinterpret_cast<create_fn>(dlsym(handle, "kzbb_model_create"));
        lib.status_string = reinterpret_cast<status_fn>(dlsym(handle, "kzbb_status_string"));
        if (!defaults || !create) {
            std::fprintf(stderr, "kerrzbb: library is missing kzbb_model_create\n");
            return lib;
        }
        kzbb_Options options = defaults();
        if (const char *threads = std::getenv("KERRZBB_THREADS"))
            options.n_threads = static_cast<size_t>(std::strtoul(threads, nullptr, 10));
        lib.model = create(&options);
        lib.plunging_model = create(&options);
        lib.evaluate = reinterpret_cast<model_evaluate_fn>(dlsym(handle, "kzbb_model_evaluate"));
    }
    return lib;
}

void evaluate(Library &lib, kzbb_Model *model, const kzbb_Params &p,
              const double *energy, int nFlux, double *flux, const char *name) {
    const int status = lib.evaluate(model, &p, 0u, energy, static_cast<size_t>(nFlux), flux, nullptr);
    if (status != KZBB_SUCCESS) {
        std::fprintf(stderr, "%s: %s (a = %g, i = %g)\n", name,
                     lib.status_string ? lib.status_string(status) : "error", p.a, p.incl);
        for (int i = 0; i < nFlux; ++i) flux[i] = 0.0;
    }
}

} // namespace

extern "C" void kerrzbbxs(const double *energy, int nFlux, const double *parameter,
                          int spectrum, double *flux, double *fluxError,
                          const char *init) {
    (void)spectrum;
    (void)fluxError;
    (void)init;
    for (int i = 0; i < nFlux; ++i) flux[i] = 0.0;

    Library &lib = library();
    if (!lib.evaluate || !lib.model) return;

    kzbb_Params p;
    p.eta = parameter[0];
    p.a = parameter[1];
    p.incl = parameter[2];
    p.mass = parameter[3];
    p.mdot = parameter[4];
    p.distance = parameter[5];
    p.fcol = parameter[6];
    p.norm = 1.0;
    p.r_in = 0.0;
    p.use_r_in = 0;
    p.returning_radiation = std::lround(parameter[7]) > 0 ? 1 : 0;
    p.limb_darkening = std::lround(parameter[8]) > 0 ? 1 : 0;
    p.plunging = 0;
    p.delta_j = 0.0;
    p.fcol_isco = 1.7;
    p.xi = 0.0;

    evaluate(lib, lib.model, p, energy, nFlux, flux, "kerrzbb");
}

extern "C" void kerrzbbplxs(const double *energy, int nFlux, const double *parameter,
                            int spectrum, double *flux, double *fluxError,
                            const char *init) {
    (void)spectrum;
    (void)fluxError;
    (void)init;
    for (int i = 0; i < nFlux; ++i) flux[i] = 0.0;

    Library &lib = library();
    if (!lib.evaluate || !lib.plunging_model) return;

    kzbb_Params p;
    p.eta = 0.0;
    p.a = parameter[0];
    p.incl = parameter[1];
    p.mass = parameter[2];
    p.mdot = parameter[3];
    p.distance = parameter[4];
    p.fcol = parameter[5];
    p.norm = 1.0;
    p.r_in = 0.0;
    p.use_r_in = 0;
    p.returning_radiation = std::lround(parameter[9]) > 0 ? 1 : 0;
    p.limb_darkening = std::lround(parameter[10]) > 0 ? 1 : 0;
    p.plunging = 1;
    p.delta_j = parameter[6];
    p.fcol_isco = parameter[7];
    p.xi = parameter[8];

    evaluate(lib, lib.plunging_model, p, energy, nFlux, flux, "kerrzbbpl");
}
