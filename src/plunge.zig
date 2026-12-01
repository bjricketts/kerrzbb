//! Emission from inside the ISCO (the plunging region), following fullkerr
//! (Mummery et al. 2024, MNRAS 531, 366; Mummery et al. 2025,
//! arXiv:2505.13119).
//!
//! The disc is parameterised by the ISCO stress parameter delta_J and the
//! true accretion rate Mdot, as in fullkerr. Outside the ISCO the emission is
//! kerrbb's with eta = eta(delta_J, a) (`disc.etaFromDeltaJ`) and
//! Mdot_eff = (1 + eta) Mdot. Inside the ISCO the flux continues from its ISCO
//! value with an intra-ISCO profile, and the colour correction is
//! f_col,I (r_I / r)^xi.
//!
//! Intra-ISCO profile: for now the closed form of Mummery & Balbus (2023,
//! eq. 67; eq. 3 of Mummery et al. 2025), valid for a gas-pressure dominated
//! flow with electron-scattering opacity,
//!
//!     F(r) = F_I (r_I / r)^5 [1 + |u^r(r)| / u_I]^(-5/4),
//!     |u^r(r)| = sqrt(2 / (3 r_I)) (r_I / r - 1)^(3/2),
//!
//! where u_I is the radial velocity at the ISCO (in c). fullkerr instead
//! integrates the intra-ISCO thermodynamics with gas and radiation pressure
//! and free-free opacity, which sets u_I; that replaces this profile later.

const std = @import("std");
const disc = @import("disc.zig");

pub fn Parameters(comptime T: type) type {
    return struct {
        /// ISCO stress parameter delta_J (fullkerr), >= 0.
        delta_j: T,
        /// Colour-correction factor at the ISCO (fullkerr f2).
        fcol_isco: T,
        /// Colour-correction index inside the ISCO, f_col = f_col,I (r_I/r)^xi
        /// (fullkerr chi / xi), >= 0.
        xi: T,
        /// Radial velocity at the ISCO in c, for the closed-form profile.
        u_isco: T,

        pub fn valid(self: @This()) bool {
            return self.delta_j.x >= 0 and self.fcol_isco.x > 0 and self.xi.x >= 0 and
                self.u_isco.x > 0 and self.u_isco.x < 1;
        }
    };
}

/// Local emission of a disc with a plunging region, in the units of
/// `disc.fluxNoReturn` (ftilde = 8 pi F / (3 Mdot_eff)).
pub fn Disc(comptime T: type) type {
    const A = T.Algebra;
    return struct {
        const Self = @This();

        a: T,
        r_isco: T,
        /// Torque parameter equivalent to delta_J.
        eta: T,
        /// ftilde at the ISCO.
        f_isco: T,
        /// sqrt(2 / (3 r_I)) / u_I.
        plunge_coeff: T,
        fcol_isco: T,
        xi: T,

        /// `r_isco` is `disc.iscoRadius(T, a)` (possibly lifted onto other
        /// derivative slots).
        pub fn init(a: T, r_isco: T, p: Parameters(T)) Self {
            const eta = disc.etaFromDeltaJ(T, a, p.delta_j);
            return .{
                .a = a,
                .r_isco = r_isco,
                .eta = eta,
                .f_isco = disc.fluxNoReturn(T, r_isco, a, r_isco, eta),
                .plunge_coeff = A.div(A.sqrt(A.div(.promote(2.0 / 3.0), r_isco)), p.u_isco),
                .fcol_isco = p.fcol_isco,
                .xi = p.xi,
            };
        }

        /// kerrbb's Mdot_eff = (1 + eta) Mdot for the true accretion rate.
        pub fn mdotEff(self: Self, mdot: T) T {
            return A.mult(A.add(.one, self.eta), mdot);
        }

        pub fn inside(self: Self, r: T) bool {
            return r.x < self.r_isco.x;
        }

        /// ftilde at r (any r between the horizon and r_out).
        pub fn flux(self: Self, r: T) T {
            if (!self.inside(r)) return disc.fluxNoReturn(T, r, self.a, self.r_isco, self.eta);
            const q = A.div(self.r_isco, r);
            const t = A.sub(q, .one);
            const ur_ratio = A.mult(self.plunge_coeff, A.mult(t, A.sqrt(t)));
            // (1 + ur_ratio)^(-5/4)
            const base = A.add(.one, ur_ratio);
            const damp = A.div(.one, A.mult(base, A.sqrt(A.sqrt(base))));
            return A.mult(A.mult(self.f_isco, A.powi(q, 5)), damp);
        }

        /// Local colour-correction factor inside the ISCO; null outside, where
        /// the disc's f_col applies.
        pub fn fcolInside(self: Self, r: T) ?T {
            if (!self.inside(r)) return null;
            return A.mult(self.fcol_isco, A.exp(A.mult(self.xi, A.log(A.div(self.r_isco, r)))));
        }
    };
}

// ---------------------------------------------------------------------------
// Tests

const kerrz = @import("kerrz");
const D0 = kerrz.DualNumber(f64, 0);

test "flux and colour correction are continuous at the ISCO" {
    for ([_]f64{ -0.5, 0.1, 0.9 }) |a| {
        const r_isco = disc.iscoRadius(D0, .promote(a));
        const d = Disc(D0).init(.promote(a), r_isco, .{
            .delta_j = .promote(0.05),
            .fcol_isco = .promote(2.0),
            .xi = .promote(0.5),
            .u_isco = .promote(0.1),
        });
        const below: D0 = .promote(r_isco.x * (1 - 1e-9));
        const above: D0 = .promote(r_isco.x * (1 + 1e-9));
        try std.testing.expectApproxEqRel(d.flux(above).x, d.flux(below).x, 1e-6);
        try std.testing.expectApproxEqRel(2.0, d.fcolInside(below).?.x, 1e-8);
        try std.testing.expect(d.fcolInside(above) == null);
        // Mummery & Balbus (2023): F ~ r^-5 near the ISCO, falling off once
        // the flow has accelerated.
        const r_mid: D0 = .promote(0.5 * (r_isco.x + kerrz.KerrMetric(D0).init(.one, .promote(a)).horizon_radius.x));
        try std.testing.expect(d.flux(r_mid).x > 0 and d.flux(r_mid).x < d.f_isco.x * std.math.pow(f64, r_isco.x / r_mid.x, 5));
    }
}

test "zero stress means no emission at or inside the ISCO" {
    const r_isco = disc.iscoRadius(D0, .promote(0.5));
    const d = Disc(D0).init(.promote(0.5), r_isco, .{
        .delta_j = .zero,
        .fcol_isco = .promote(1.7),
        .xi = .zero,
        .u_isco = .promote(0.1),
    });
    try std.testing.expectEqual(@as(f64, 0), d.eta.x);
    try std.testing.expectApproxEqAbs(0.0, d.flux(.promote(0.9 * r_isco.x)).x, 1e-15);
}
