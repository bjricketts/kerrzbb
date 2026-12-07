//! kerrzbb: a multi-temperature blackbody model for a thin accretion disc
//! around a Kerr black hole (Li et al. 2005, KERRBB), ray traced on the fly
//! with kerrz and differentiable through kerrz's dual numbers. Optionally it
//! includes the plunging region inside the ISCO (Mummery et al. 2024) and the
//! disc's self-irradiation by returning radiation.
//!
//! How a call flows
//! ----------------
//!
//!   kerrzbb.evaluate / kerrzbb.Model.evaluate      user units, Jacobian
//!     -> spectrum.Spectrum.initCached              the pipeline:
//!          image.traceImage                        1. ray trace the disc image
//!          returning.buildKernel, .solve           2. (rflag) returning radiation
//!          plunge.Disc                             3. (plunging) flux inside the ISCO
//!          spectrum/emission.zig                   4. what each image sample emits
//!     -> Spectrum.binned (spectrum/energy.zig)     5. sum blackbodies per energy bin
//!
//! c_api.zig wraps kerrzbb.zig for C, and through it Python, Julia and XSPEC.
//!
//! Modules, from the bottom up
//! ---------------------------
//!
//! - expr: infix arithmetic on dual numbers, parsed at compile time.
//! - constants: physical constants and the spectral normalisation.
//! - disc: circular orbits, the ISCO, and the intrinsic flux of a thin disc
//!   with a torque at its inner edge (Page-Thorne).
//! - plunge: the flux and colour correction inside the ISCO.
//! - quadrature, parallel: Gauss-Legendre rules and a thread pool.
//! - image: the disc image as weighted samples on the observer's sky.
//! - rings: Fourier-ring line kernels, exact energy binning of a line on rings
//!   of constant radius (used by the ring benchmark; not yet by the pipeline).
//! - returning: the returning-radiation operator and the self-consistent
//!   flux it implies.
//! - spectrum: the spectrum from the image samples, and the cache.
//! - kerrzbb: parameters in user units and the Jacobian.
//! - c_api: the C interface.
//!
//! Conventions
//! -----------
//!
//! - Units: G = c = M = 1 inside the physics, so radii are in r_g = GM/c^2.
//!   cgs appears only where a quantity says so.
//! - Generic code: nearly everything is written `fn X(comptime T: type)` for
//!   a kerrz dual-number type T, so one code path gives values (T with no
//!   slots) or values with exact derivatives. Zig has no operator
//!   overloading, so arithmetic on T goes through `T.Algebra` (`A.add`,
//!   `A.mult`, ...). Equations are written as strings for `expr.eval`,
//!   e.g. `eval("(1 + eta) * mdot", .{ .eta = eta, .mdot = mdot })`, which
//!   compiles to the same `T.Algebra` calls; single operations stay as calls.
//! - Radii: `r_in` is the disc's inner edge, `r_isco` the innermost stable
//!   circular orbit (they coincide unless the user sets r_in, and always in
//!   plunging mode). Comments quoting Mummery et al. write r_I for r_isco.
//! - Fluxes: `ftilde` is the dimensionless flux of Li et al. eq. (13),
//!   8 pi F / (3 Mdot_eff); F_0 is the intrinsic disc flux, F_in the absorbed
//!   returning radiation, F_S the stress term, F_p the intrinsic plunging flux.
//! - `eta` is always kerrbb's torque parameter. kerrz's `geod.eta` is the
//!   reduced Carter constant Q/E^2, called `carter` in this code.
//! - Equation numbers refer to Li et al. (2005) unless another paper is named.
//! - Tests sit at the bottom of each file and check physical claims
//!   (analytic limits, conservation, reference codes, finite differences).

/// Re-export of the kerrz dependency (dual numbers, metric, geodesics).
pub const kerrz = @import("kerrz");
pub const constants = @import("constants.zig");
pub const expr = @import("expr.zig");
pub const disc = @import("disc.zig");
pub const quadrature = @import("quadrature.zig");
pub const parallel = @import("parallel.zig");
pub const image = @import("image.zig");
pub const rings = @import("rings.zig");
pub const spectrum = @import("spectrum.zig");
pub const returning = @import("returning.zig");
pub const plunge = @import("plunge.zig");
pub const kerrzbb = @import("kerrzbb.zig");
pub const c_api = @import("c_api.zig");

// ---------------------------------------------------------------------------
// Tests

test {
    @import("std").testing.refAllDecls(@This());
}
