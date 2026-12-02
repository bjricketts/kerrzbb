//! Local frames of the absorbing and emitting gas, and the photon energies
//! measured in them. Used by the returning-radiation kernel (kernel.zig).
//!
//! Gas on a circular orbit (the disc) uses the closed forms of Li et al.
//! (2005), Appendix C. Gas in the plunging region has a radial velocity too,
//! so its frame is built as a boost of the locally non-rotating frame (LNRF).

const std = @import("std");
const kerrz = @import("kerrz");
const disc = @import("../disc.zig");

/// Frame of gas on the circular orbit at r (Li et al. 2005, Appendix C).
/// At the equator, with Delta = r^2 - 2r + a^2,
///
///     A = (r^2 + a^2)^2 - a^2 Delta = r^4 + a^2 r (r + 2),
///     chi = sqrt(r^2 Delta / A)             (lapse of the LNRF),
///     gamma = chi / (E - Omega L)           (Lorentz factor relative to the LNRF),
///     b = gamma sqrt(A) / r,    v = L / b   (eqs. C14, D9).
pub fn CircularFrame(comptime T: type) type {
    const A = T.Algebra;
    return struct {
        const Self = @This();
        orb: disc.Orbit(T),
        /// Gamma (A/r^2)^{1/2}: converts the local azimuthal direction cosine
        /// into specific angular momentum (eqs. C14, D9).
        b: T,
        /// Lorentz factor relative to the locally non-rotating frame.
        gamma: T,
        /// Azimuthal velocity relative to the locally non-rotating frame.
        v: T,

        pub fn init(r: T, a: T) Self {
            const orb = disc.Orbit(T).init(r, a);
            const r2 = A.powi(r, 2);
            const delta = A.add(A.sub(r2, A.mult(.promote(2), r)), A.powi(a, 2));
            const big_a = A.add(A.powi(r2, 2), A.mult(A.powi(a, 2), A.mult(r, A.add(r, .promote(2)))));
            const chi = A.sqrt(A.div(A.mult(r2, delta), big_a));
            const gamma = A.div(chi, orb.energyFactor());
            const b = A.mult(gamma, A.div(A.sqrt(big_a), r));
            return .{ .orb = orb, .b = b, .gamma = gamma, .v = A.div(orb.ang_mom, b) };
        }

        /// E_inf / E_local for a photon of reduced angular momentum lambda.
        pub fn redshiftFactor(self: Self, lambda: T) T {
            return A.div(self.orb.energyFactor(), A.sub(.one, A.mult(self.orb.omega, lambda)));
        }

        /// The prefactor of eq. (D12): F_S(r) = prefactor(r) * integral.
        pub fn stressPrefactor(self: Self) T {
            return A.div(self.orb.dOmegaDr(), A.mult(self.orb.r, A.powi(self.orb.energyFactor(), 2)));
        }
    };
}

/// Locally non-rotating frame (LNRF) at the equator, with A as above:
///
///     alpha = sqrt(r^2 Delta / A)    (lapse),
///     omega = 2 a r / A              (frame dragging),
///     sqrt(g_phph) = sqrt(A) / r,    sqrt(g_rr) = r / sqrt(Delta).
pub fn Lnrf(comptime T: type) type {
    const A = T.Algebra;
    return struct {
        alpha: T,
        omega: T,
        sqrt_gphph: T,
        sqrt_grr: T,

        pub fn init(r: T, a: T) @This() {
            const r2 = A.powi(r, 2);
            const delta = A.add(A.sub(r2, A.mult(.promote(2), r)), A.powi(a, 2));
            const big_a = A.add(A.powi(r2, 2), A.mult(A.powi(a, 2), A.mult(r, A.add(r, .promote(2)))));
            return .{
                .alpha = A.sqrt(A.div(A.mult(r2, delta), big_a)),
                .omega = A.div(A.mult(A.mult(.promote(2), a), r), big_a),
                .sqrt_gphph = A.div(A.sqrt(big_a), r),
                .sqrt_grr = A.div(r, A.sqrt(delta)),
            };
        }
    };
}

/// Comoving frame of gas with four-velocity u (no theta component) at the
/// equator: a boost of the LNRF by the gas's LNRF velocity
///
///     gamma = alpha u^t,
///     beta_r = sqrt(g_rr) u^r / gamma,    beta_ph = sqrt(g_phph) (u^ph - omega u^t) / gamma.
///
/// A four-vector k (in-plane components) transforms as
///
///     k'_t = gamma (k_t - beta.k),    k' = k + (gamma^2 / (gamma + 1) beta.k - gamma k_t) beta,
///
/// and back with beta -> -beta.
pub fn GasFrame(comptime T: type) type {
    const A = T.Algebra;
    return struct {
        const Self = @This();
        lnrf: Lnrf(T),
        gamma: T,
        beta: [2]T,
        /// gamma^2 / (gamma + 1) = (gamma - 1) / beta^2, regular at beta = 0.
        boost_k: T,
        /// Aberrated black-hole direction and its in-plane normal, in
        /// comoving (r, phi) components.
        e1: [2]T,
        e2: [2]T,

        pub fn init(r: T, a: T, u: kerrz.FourVector(T)) Self {
            const l = Lnrf(T).init(r, a);
            const gamma = A.mult(l.alpha, u.t);
            const beta = [2]T{
                A.div(A.mult(l.sqrt_grr, u.r), gamma),
                A.div(A.mult(l.sqrt_gphph, A.sub(u.ph, A.mult(l.omega, u.t))), gamma),
            };
            var f: Self = .{
                .lnrf = l,
                .gamma = gamma,
                .beta = beta,
                .boost_k = A.div(A.powi(gamma, 2), A.add(gamma, .one)),
                .e1 = undefined,
                .e2 = undefined,
            };
            // A photon arriving from the black hole moves radially outward
            // in the LNRF; its source direction in the comoving frame:
            const k = f.toComoving(.one, .{ .one, .zero });
            const e1 = [2]T{ A.div(k.v[0], k.t).neg(), A.div(k.v[1], k.t).neg() };
            f.e1 = e1;
            f.e2 = .{ e1[1], e1[0].neg() };
            return f;
        }

        const Vec = struct { t: T, v: [2]T };

        /// LNRF -> comoving components of a four-vector (in-plane part; the
        /// theta component is unchanged).
        fn toComoving(self: Self, kt: T, kv: [2]T) Vec {
            const bk = A.add(A.mult(self.beta[0], kv[0]), A.mult(self.beta[1], kv[1]));
            const c = A.sub(A.mult(self.boost_k, bk), A.mult(self.gamma, kt));
            return .{
                .t = A.mult(self.gamma, A.sub(kt, bk)),
                .v = .{ A.add(kv[0], A.mult(c, self.beta[0])), A.add(kv[1], A.mult(c, self.beta[1])) },
            };
        }

        /// Comoving -> LNRF.
        fn toLnrf(self: Self, kt: T, kv: [2]T) Vec {
            const bk = A.add(A.mult(self.beta[0], kv[0]), A.mult(self.beta[1], kv[1]));
            const c = A.add(A.mult(self.boost_k, bk), A.mult(self.gamma, kt));
            return .{
                .t = A.mult(self.gamma, A.add(kt, bk)),
                .v = .{ A.add(kv[0], A.mult(c, self.beta[0])), A.add(kv[1], A.mult(c, self.beta[1])) },
            };
        }
    };
}

/// Per unit local energy, the constants of a photon arriving at an absorber
/// from the direction n (back along its path), and n's comoving components.
pub fn Launch(comptime T: type) type {
    return struct { geod: kerrz.NullGeodesic(T), E: T, nphi: T, nz: T };
}

/// The absorbing gas at one node: on a circular orbit (disc, and the ISCO)
/// or plunging.
pub fn Absorber(comptime T: type) type {
    const A = T.Algebra;
    return union(enum) {
        const Self = @This();
        circular: CircularFrame(T),
        plunging: struct { frame: GasFrame(T), r: T },

        pub fn init(metric: kerrz.KerrMetric(T), r_a: T, a: T, plunging: bool) Self {
            if (!plunging) return .{ .circular = CircularFrame(T).init(r_a, a) };
            const u = kerrz.orbits.plungingFourVelocity(T, metric, r_a);
            return .{ .plunging = .{ .frame = GasFrame(T).init(r_a, a, u), .r = r_a } };
        }

        /// The photon arriving at r_a from the comoving direction
        ///
        ///     n = cos(psi) e1 + sin(psi) cos(chi) e2 + sin(psi) sin(chi) e_z,
        ///
        /// where e1 points (aberrated) at the black hole and e2 is its
        /// in-plane normal; psi in [0, pi] and chi in [0, pi] cover the upper
        /// hemisphere. Returns its constants of motion per unit local energy
        /// and a geodesic set up to follow its path backwards (upwards, away
        /// from the disc).
        pub fn launch(self: Self, r_a: T, psi: T, chi: f64) Launch(T) {
            const c_psi = A.cos(psi);
            const s_psi = A.sin(psi);
            const s_cchi = A.mult(s_psi, .promote(@cos(chi)));
            const nz = A.mult(s_psi, .promote(@sin(chi)));
            const x: kerrz.FourVector(T) = .{ .t = .zero, .r = r_a, .th = .promote(std.math.pi / 2.0), .ph = .zero };
            switch (self) {
                .circular => |loc| {
                    // Orthonormal basis around the (aberrated) black hole direction,
                    // in (e_r, e_phi, e_z) components.
                    const e1 = [2]T{ A.div(.one, loc.gamma).neg(), loc.v };
                    const e2 = [2]T{ loc.v, A.div(.one, loc.gamma) };
                    const nr = A.add(A.mult(c_psi, e1[0]), A.mult(s_cchi, e2[0]));
                    const nphi = A.add(A.mult(c_psi, e1[1]), A.mult(s_cchi, e2[1]));

                    // Constants of the arriving photon (direction -n) per unit local
                    // energy (eqs. C14, C15, C17):
                    //     E = E_orb - b Omega n_phi,   L = L_orb - b n_phi,   Q = r^2 n_z^2.
                    const E = A.sub(loc.orb.energy, A.mult(A.mult(loc.b, loc.orb.omega), nphi));
                    const L = A.sub(loc.orb.ang_mom, A.mult(loc.b, nphi));
                    const Q = A.mult(A.powi(r_a, 2), A.powi(nz, 2));

                    // Follow the path back: upward (theta decreasing) and along n_r.
                    var geod = kerrz.NullGeodesic(T).fromConstantsOfMotion(x, E, L, Q);
                    geod.theta_sign = -1;
                    geod.radial_sign = if (nr.x >= 0) 1 else -1;
                    return .{ .geod = geod, .E = E, .nphi = nphi, .nz = nz };
                },
                .plunging => |p| {
                    const f = p.frame;
                    const nr = A.add(A.mult(c_psi, f.e1[0]), A.mult(s_cchi, f.e2[0]));
                    const nphi = A.add(A.mult(c_psi, f.e1[1]), A.mult(s_cchi, f.e2[1]));
                    // Arriving photon k' = (1, -n) in the comoving frame, in
                    // the LNRF, then its constants:
                    //     L = sqrt(g_phph) k^phi,   E = alpha k^t + omega L,   Q = r^2 n_z^2.
                    const k = f.toLnrf(.one, .{ nr.neg(), nphi.neg() });
                    const L = A.mult(f.lnrf.sqrt_gphph, k.v[1]);
                    const E = A.add(A.mult(f.lnrf.alpha, k.t), A.mult(f.lnrf.omega, L));
                    const Q = A.mult(A.powi(r_a, 2), A.powi(nz, 2));
                    var geod = kerrz.NullGeodesic(T).fromConstantsOfMotion(x, E, L, Q);
                    geod.theta_sign = -1;
                    // Back along the path: against the photon's LNRF radial motion.
                    geod.radial_sign = if (k.v[0].x <= 0) 1 else -1;
                    return .{ .geod = geod, .E = E, .nphi = nphi, .nz = nz };
                },
            }
        }
    };
}

/// Local energy, per unit energy at infinity, of a photon with reduced
/// constants lambda = L/E and carter = Q/E^2, at the equatorial point r of gas
/// with four-velocity u:
///
///     E_local / E = u^t - lambda u^phi - (p_r / E) u^r,    p_r / E = s sqrt(R(r)) / Delta,
///     R(r) = (r^2 + a^2 - a lambda)^2 - Delta (carter + (lambda - a)^2).
///
/// sqrt(R) is computed from the reduced constants, so s is the sign of
/// p_r / E: the sign of the photon's radial momentum times the sign of E,
/// which is negative for photons with negative energy at infinity (possible
/// inside the ergosphere).
pub fn localEnergy(comptime T: type, a: T, r: T, lambda: T, carter: T, s: f64, u: kerrz.FourVector(T)) T {
    const A = T.Algebra;
    const r2 = A.powi(r, 2);
    const a2 = A.powi(a, 2);
    const delta = A.add(A.sub(r2, A.mult(.promote(2), r)), a2);
    const big_r = A.sub(
        A.powi(A.sub(A.add(r2, a2), A.mult(a, lambda)), 2),
        A.mult(delta, A.add(carter, A.powi(A.sub(lambda, a), 2))),
    );
    const k_r = A.mult(.promote(s), A.div(A.sqrt(A.abs(big_r)), delta));
    return A.sub(A.sub(u.t, A.mult(lambda, u.ph)), A.mult(k_r, u.r));
}

// ---------------------------------------------------------------------------
// Tests

const testing = std.testing;
const D0 = kerrz.DualNumber(f64, 0);

test "gas frame of a circular orbit reproduces the disc launch" {
    // GasFrame is the general (radial and azimuthal) boost used for plunging
    // absorbers; for a circular orbit it must give the same photon as the
    // closed forms of eqs. (C14-C17), and E must be E_inf per unit local
    // energy, i.e. the circular orbit's redshift factor.
    for ([_]f64{ -0.7, 0.3, 0.95 }) |a_v| {
        const a: D0 = .promote(a_v);
        const metric = kerrz.KerrMetric(D0).init(.one, a);
        for ([_]f64{ 1.05, 2.0, 30.0 }) |fac| {
            const r: D0 = .promote(fac * metric.isco.x);
            const loc = CircularFrame(D0).init(r, a);
            const u = kerrz.orbits.circularFourVelocity(D0, metric, r);
            const gen: Absorber(D0) = .{ .plunging = .{ .frame = GasFrame(D0).init(r, a, u), .r = r } };
            const circ: Absorber(D0) = .{ .circular = loc };
            for ([_]f64{ 0.1, 1.0, 2.5 }) |psi| for ([_]f64{ 0.2, 1.5, 2.9 }) |chi| {
                const l1 = circ.launch(r, .promote(psi), chi);
                const l2 = gen.launch(r, .promote(psi), chi);
                try testing.expectApproxEqRel(l1.E.x, l2.E.x, 1e-12);
                try testing.expectApproxEqAbs(l1.geod.lambda.x, l2.geod.lambda.x, 1e-11 * @max(1, @abs(l1.geod.lambda.x)));
                try testing.expectApproxEqAbs(l1.geod.eta.x, l2.geod.eta.x, 1e-11 * @max(1, l1.geod.eta.x));
                try testing.expectApproxEqAbs(l1.nphi.x, l2.nphi.x, 1e-13);
                try testing.expectApproxEqRel(loc.redshiftFactor(l1.geod.lambda).x, l1.E.x, 1e-12);
                // Same backward radial direction (away from the tangent case).
                if (@abs(l1.geod.lambda.x) > 0) try testing.expectEqual(l1.geod.radial_sign, l2.geod.radial_sign);
            };
        }
    }
}

test "plunging absorber frame: photons have unit local energy" {
    // The launch constants of a plunging absorber, put back through
    // localEnergy with kerrz's plunging velocity, give local energy 1, and
    // n_z is the comoving vertical direction cosine sqrt(Q) / r. Includes
    // photons with E < 0 inside the ergosphere, which need sign(E) in the
    // radial term.
    var worst: f64 = 0;
    var worst_nz: f64 = 0;
    var n_neg: usize = 0;
    var n_all: usize = 0;
    for ([_]f64{ -0.7, 0.3, 0.95 }) |a_v| {
        const a: D0 = .promote(a_v);
        const metric = kerrz.KerrMetric(D0).init(.one, a);
        const r_h = metric.horizon_radius.x;
        for ([_]f64{ 0.1, 0.5, 0.95 }) |s| {
            const r: D0 = .promote(r_h * 1.02 + s * (metric.isco.x - r_h * 1.02));
            const u = kerrz.orbits.plungingFourVelocity(D0, metric, r);
            const ab = Absorber(D0).init(metric, r, a, true);
            for ([_]f64{ 0.05, 0.7, 1.6, 2.5, 3.1 }) |psi| for ([_]f64{ 0.1, 1.0, 2.0, 3.0 }) |chi| {
                const l = ab.launch(r, .promote(psi), chi);
                const E = l.E.x;
                const lam = l.geod.lambda.x;
                const carter = l.geod.eta.x;
                // Physical radial sign of the arriving photon: opposite to the backward trace.
                const s_phys: f64 = -@as(f64, @floatFromInt(l.geod.radial_sign));
                const sE = std.math.sign(E);
                const eps = localEnergy(D0, a, r, .promote(lam), .promote(carter), s_phys * sE, u).x;
                worst = @max(worst, @abs(E * eps - 1));
                worst_nz = @max(worst_nz, @abs(@abs(E) * @sqrt(carter) / r.x - l.nz.x));
                if (E < 0) n_neg += 1;
                n_all += 1;
            };
        }
    }
    try testing.expect(worst < 1e-8 and worst_nz < 1e-12 and n_neg > 0);
}
