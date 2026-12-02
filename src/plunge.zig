//! Emission from inside the ISCO: the plunging region.
//!
//! Model: Mummery, Ingram, Davis & Fabian (2024, MNRAS 531, 366; "M24"),
//! Appendix A, built on Mummery & Balbus (2022, 2023). Notation follows M24,
//! with r_I = r_isco and lengths in r_g = GM/c^2 unless marked cgs.
//!
//! Parameters. The disc is set by the ISCO stress delta_J and the true
//! accretion rate Mdot (M24's parameterisation). Outside the ISCO this is
//! kerrbb's disc with torque eta(delta_J) (`disc.etaFromDeltaJ`) and
//! Mdot_eff = (1 + eta) Mdot.
//!
//! Inside the ISCO the gas falls on the ISCO geodesic and evolves
//! adiabatically (M24 eq. A24),
//!
//!     de = h drho,    h = (P + e) / rho,
//!
//! with gas and radiation pressure (A25-A28),
//!
//!     P = rho b T_c + a T_c^4 / 3,    e = (3/2) rho b T_c + a T_c^4,    b = k_B / (mu m_p),
//!
//! vertical balance in the plunging gravity (A29), rho = Sigma / H with
//! H = c_s r^2 / sqrt(2 G M r_I), mass conservation (A30-A32),
//!
//!     Sigma = Mdot / (2 pi r |U^r|),    |U^r| = c sqrt(2 / (3 r_I)) (r_I/r - 1)^(3/2) + alpha^(1/2) c_s,I,
//!
//! and the surface temperature T_R from T_c^4 = (3 kappa Sigma / 8) T_R^4 with
//! kappa = kappa_es + kappa_ff (Kramers). The emitted flux is sigma T_R^4.
//!
//! Method. The ODE for T_c is integrated inwards from the ISCO with RK4 in
//! y = sqrt(r_I/r - 1), which removes the square-root singularity of U^r at
//! the ISCO, on a grid clustered towards the ISCO, and interpolated with
//! cubic Hermite polynomials. At the ISCO, c_s,I and T_c,I follow from the
//! outer disc's T_R by solving the closure of M24 including its
//! radiation-pressure term (the published fullkerr code drops it), with
//! kappa self-consistent. Everything is generic over the
//! dual-number type, so the profile carries derivatives in a, M, Mdot and
//! delta_J.
//!
//! Colour correction inside the ISCO: f_col = f_col,I (r_I/r)^xi (M24 eq. 24).

const std = @import("std");
const kerrz = @import("kerrz");
const disc = @import("disc.zig");
const constants = @import("constants.zig");

pub fn Parameters(comptime T: type) type {
    return struct {
        /// ISCO stress parameter delta_J (fullkerr), >= 0.
        delta_j: T,
        /// Colour-correction factor at the ISCO (fullkerr f2 / f_I).
        fcol_isco: T,
        /// Colour-correction index inside the ISCO, f_col = f_col,I (r_I/r)^xi
        /// (fullkerr chi / xi), >= 0.
        xi: T,

        pub fn valid(self: @This()) bool {
            return self.delta_j.x >= 0 and self.fcol_isco.x > 0 and self.xi.x >= 0;
        }
    };
}

pub const Options = struct {
    /// Shakura-Sunyaev alpha, which sets the radial velocity at the ISCO,
    /// alpha^(1/2) c_s,I (fullkerr hard-codes 0.1).
    alpha: f64 = 0.1,
    /// RK4 steps from the ISCO to the horizon.
    n_steps: usize = 256,
    /// The integration stops at r_+ (1 + end_offset); image samples must lie
    /// outside it (image.Options.horizon_offset is larger).
    end_offset: f64 = 5e-3,
    /// Physics switches, for tests of the analytic limits.
    gas_pressure: bool = true,
    radiation_pressure: bool = true,
    free_free: bool = true,
};

// Physical constants (cgs).
const k_B = constants.k_B;
const c_light = constants.c;
const sigma_sb = constants.sigma_SB;
const a_rad = 4.0 * sigma_sb / c_light;
const m_p: f64 = 1.67262192e-24; // g
const mu_mol: f64 = 0.615;
const kappa_es: f64 = 0.34; // cm^2 g^-1 (fullkerr: 0.034 m^2 kg^-1)
/// Kramers free-free opacity kappa_ff = kappa_ff0 rho T^(-7/2), cgs.
const kappa_ff0: f64 = 6.4e22;
const b_gas = k_B / (mu_mol * m_p);

/// Local emission of a disc with a plunging region, in the units of
/// `disc.fluxNoReturn` (ftilde = 8 pi r_g^2 F / (3 Mdot_eff c^2)).
pub fn Disc(comptime T: type) type {
    const A = T.Algebra;
    return struct {
        const Self = @This();

        allocator: std.mem.Allocator,
        opts: Options,
        a: T,
        r_isco: T,
        /// Torque parameter equivalent to delta_J.
        eta: T,
        fcol_isco: T,
        xi: T,

        // Physical scales (cgs).
        r_g: T,
        mdot: T,
        /// sigma T^4 = flux_scale * ftilde.
        flux_scale: T,
        /// sqrt(2 G M r_I) in cgs.
        sqrt_2gmri: T,
        /// sqrt(2 / (3 r_I)) (dimensionless plunge velocity coefficient).
        s_plunge: T,
        /// alpha^(1/2) c_s,I / c.
        eps0: T,

        /// Solution on the grid y_k = sqrt(r_I / r - 1).
        y: []f64,
        tc: []T,
        dtc: []T,

        /// `r_isco` is `disc.iscoRadius(T, a)` (possibly lifted onto other
        /// derivative slots). `mass` in M_sun, `mdot` (true accretion rate)
        /// in 1e18 g/s.
        pub fn init(
            allocator: std.mem.Allocator,
            a: T,
            r_isco: T,
            mass: T,
            mdot: T,
            p: Parameters(T),
            opts: Options,
        ) error{OutOfMemory}!Self {
            const eta = disc.etaFromDeltaJ(T, a, p.delta_j);
            const r_g = A.mult(mass, .promote(constants.r_g_sun));
            const mdot_cgs = A.mult(mdot, .promote(1e18));
            const mdot_eff = A.mult(A.add(.one, eta), mdot_cgs);
            const flux_scale = A.div(
                A.mult(.promote(3 * c_light * c_light), mdot_eff),
                A.mult(.promote(8 * std.math.pi), A.powi(r_g, 2)),
            );
            const r_i_cgs = A.mult(r_isco, r_g);
            const gm = A.mult(r_g, .promote(c_light * c_light));
            var self: Self = .{
                .allocator = allocator,
                .opts = opts,
                .a = a,
                .r_isco = r_isco,
                .eta = eta,
                .fcol_isco = p.fcol_isco,
                .xi = p.xi,
                .r_g = r_g,
                .mdot = mdot_cgs,
                .flux_scale = flux_scale,
                .sqrt_2gmri = A.sqrt(A.mult(.promote(2), A.mult(gm, r_i_cgs))),
                .s_plunge = A.sqrt(A.div(.promote(2.0 / 3.0), r_isco)),
                .eps0 = .zero,
                .y = &.{},
                .tc = &.{},
                .dtc = &.{},
            };

            // Radiative temperature at the ISCO from the outer disc.
            const f_isco = disc.fluxNoReturn(T, r_isco, a, r_isco, eta);
            if (!(f_isco.x > 0)) return self; // delta_J = 0: no emission inside.
            const tr4 = A.div(A.mult(flux_scale, f_isco), .promote(sigma_sb));
            const isco = self.iscoState(tr4);
            self.eps0 = isco.eps0;

            // Grid in y, clustered towards the ISCO.
            const metric = kerrz.KerrMetric(T).init(.one, a);
            const r_end = metric.horizon_radius.x * (1 + opts.end_offset);
            const y_max = @sqrt(r_isco.x / r_end - 1);
            const n = opts.n_steps;
            self.y = try allocator.alloc(f64, n + 1);
            errdefer allocator.free(self.y);
            self.tc = try allocator.alloc(T, n + 1);
            errdefer allocator.free(self.tc);
            self.dtc = try allocator.alloc(T, n + 1);
            for (self.y, 0..) |*yk, k| {
                const u = @as(f64, @floatFromInt(k)) / @as(f64, @floatFromInt(n));
                yk.* = y_max * u * u;
            }

            var tc = isco.tc;
            self.tc[0] = tc;
            self.dtc[0] = self.rhs(self.y[0], tc);
            for (1..n + 1) |k| {
                const y0 = self.y[k - 1];
                const h = self.y[k] - y0;
                const k1 = self.dtc[k - 1];
                const k2 = self.rhs(y0 + 0.5 * h, A.add(tc, A.mult(.promote(0.5 * h), k1)));
                const k3 = self.rhs(y0 + 0.5 * h, A.add(tc, A.mult(.promote(0.5 * h), k2)));
                const k4 = self.rhs(y0 + h, A.add(tc, A.mult(.promote(h), k3)));
                const incr = A.add(A.add(k1, k4), A.mult(.promote(2), A.add(k2, k3)));
                tc = A.add(tc, A.mult(.promote(h / 6.0), incr));
                self.tc[k] = tc;
                self.dtc[k] = self.rhs(self.y[k], tc);
            }
            return self;
        }

        pub fn deinit(self: Self) void {
            self.allocator.free(self.y);
            self.allocator.free(self.tc);
            self.allocator.free(self.dtc);
        }

        /// kerrbb's Mdot_eff = (1 + eta) Mdot for the true accretion rate.
        pub fn mdotEff(self: Self, mdot: T) T {
            return A.mult(A.add(.one, self.eta), mdot);
        }

        pub fn inside(self: Self, r: T) bool {
            return r.x < self.r_isco.x;
        }

        // ------------------------------------------------------------------
        // Thermodynamics

        // Radial position is y = sqrt(r_I / r - 1) throughout.

        fn radiusCgs(self: Self, y: T) T {
            return A.div(A.mult(self.r_isco, self.r_g), A.add(.one, A.powi(y, 2)));
        }

        /// |U^r| / c = sqrt(2 / (3 r_I)) y^3 + alpha^(1/2) c_s,I / c.
        fn radialVelocity(self: Self, y: T) T {
            return A.add(A.mult(self.s_plunge, A.powi(y, 3)), self.eps0);
        }

        /// Surface density (cgs).
        fn surfaceDensity(self: Self, y: T) T {
            const r_cgs = self.radiusCgs(y);
            return A.div(
                self.mdot,
                A.mult(A.mult(.promote(2 * std.math.pi * c_light), r_cgs), self.radialVelocity(y)),
            );
        }

        /// K = Sigma sqrt(2 G M r_I) / r^2 (cgs), so that rho = K / c_s and
        /// P = K c_s.
        fn kFactor(self: Self, y: T) T {
            return A.div(A.mult(self.surfaceDensity(y), self.sqrt_2gmri), A.powi(self.radiusCgs(y), 2));
        }

        const State = struct { cs: T, rho: T };

        /// Sound speed and density at K and T_c. With rho = K / c_s and
        /// P = K c_s, P = rho b T_c + P_rad becomes
        ///
        ///     K c_s^2 - P_rad c_s - K b T_c = 0,
        ///     c_s = (P_rad + sqrt(P_rad^2 + 4 K^2 b T_c)) / (2 K).
        fn state(self: Self, k: T, tc: T) State {
            const p_rad = self.pRad(tc);
            const b_tc = self.bT(tc);
            const discriminant = A.add(A.powi(p_rad, 2), A.mult(.promote(4), A.mult(A.powi(k, 2), b_tc)));
            const cs = A.div(A.add(p_rad, A.sqrt(discriminant)), A.mult(.promote(2), k));
            return .{ .cs = cs, .rho = A.div(k, cs) };
        }

        fn pRad(self: Self, tc: T) T {
            if (!self.opts.radiation_pressure) return .zero;
            return A.mult(.promote(a_rad / 3.0), A.powi(tc, 4));
        }

        fn bT(self: Self, tc: T) T {
            if (!self.opts.gas_pressure) return .zero;
            return A.mult(.promote(b_gas), tc);
        }

        fn opacity(self: Self, rho: T, tc: T) T {
            if (!self.opts.free_free) return .promote(kappa_es);
            // kappa_ff0 rho T^(-7/2)
            const t72 = A.mult(A.powi(tc, 3), A.sqrt(tc));
            return A.add(.promote(kappa_es), A.div(A.mult(.promote(kappa_ff0), rho), t72));
        }

        /// dT_c/dy from the adiabatic condition de = h drho.
        ///
        /// All the radius dependence of e and rho is in K = Sigma sqrt(2GM r_I) / r^2,
        /// so with e(K, T_c) and rho(K, T_c),
        ///
        ///     dT_c/dK = -(de/dK - h drho/dK) / (de/dT_c - h drho/dT_c),
        ///
        /// where c_s(K, T_c) enters through F = K c_s^2 - (a T_c^4/3) c_s - K b T_c = 0,
        /// so dc_s/dK = -F_K / F_c and dc_s/dT_c = -F_T / F_c. With x = y^2 = r_I/r - 1,
        /// K is proportional to 1 / (r^3 |U^r|), and
        ///
        ///     dT_c/dy = dT_c/dK  K  (d ln K / dx)  2y,
        ///     d ln K / dx = 3 / (1 + x) - (3/2) s_plunge sqrt(x) / |U^r|.
        fn rhs(self: Self, y: f64, tc: T) T {
            const y_t: T = .promote(y);
            const k = self.kFactor(y_t);
            const cs = self.state(k, tc).cs;
            const cs2 = A.powi(cs, 2);
            const a_r = if (self.opts.radiation_pressure) a_rad else 0.0;
            const b: T = .promote(if (self.opts.gas_pressure) b_gas else 0.0);
            const tc3 = A.powi(tc, 3);
            const tc4 = A.mult(tc3, tc);

            // Partial derivatives of F(c_s, K, T_c), and the implicit ones of c_s.
            const f_c = A.sub(A.mult(.promote(2), A.mult(k, cs)), A.mult(.promote(a_r / 3.0), tc4));
            const f_k = A.sub(cs2, A.mult(b, tc));
            const f_t = A.add(A.mult(.promote(4 * a_r / 3.0), A.mult(tc3, cs)), A.mult(k, b)).neg();
            const dcs_dk = A.div(f_k, f_c).neg();
            const dcs_dt = A.div(f_t, f_c).neg();

            // e = (3/2) K b T_c / c_s + a T_c^4 and rho = K / c_s, differentiated.
            const de_dk = A.mult(A.mult(.promote(1.5), b), A.sub(A.div(tc, cs), A.div(A.mult(A.mult(k, tc), dcs_dk), cs2)));
            const de_dt = A.add(
                A.mult(A.mult(.promote(1.5), b), A.sub(A.div(k, cs), A.div(A.mult(A.mult(k, tc), dcs_dt), cs2))),
                A.mult(.promote(4 * a_r), tc3),
            );
            const drho_dk = A.sub(A.div(.one, cs), A.div(A.mult(k, dcs_dk), cs2));
            const drho_dt = A.div(A.mult(k, dcs_dt), cs2).neg();

            // h = (P + e) / rho = c_s^2 + (3/2) b T_c + a T_c^4 c_s / K.
            const enthalpy = A.add(A.add(cs2, A.mult(A.mult(.promote(1.5), b), tc)), A.div(A.mult(.promote(a_r), A.mult(tc4, cs)), k));
            const dtc_dk = A.div(
                A.sub(de_dk, A.mult(enthalpy, drho_dk)),
                A.sub(de_dt, A.mult(enthalpy, drho_dt)),
            ).neg();
            const dlnk_dx = A.sub(
                A.div(.promote(3), .promote(1 + y * y)),
                A.div(A.mult(.promote(1.5 * y), self.s_plunge), self.radialVelocity(y_t)),
            );
            return A.mult(A.mult(dtc_dk, A.mult(k, dlnk_dx)), .promote(2 * y));
        }

        /// c_s,I and T_c,I from the ISCO surface temperature, given as
        /// T_R,I^4 (`tr4`). At the ISCO, |U^r| = alpha^(1/2) c_s, so
        ///
        ///     Sigma_I = q / c_s,    q = Mdot / (2 pi r_I alpha^(1/2)),
        ///     H_I = c_s r_I^2 / sqrt(2 G M r_I),
        ///     T_c^4 = (3 kappa Sigma_I / 8) T_R,I^4,  i.e.  T_c = tq c_s^(-1/4),  tq = (3 kappa q T_R,I^4 / 8)^(1/4),
        ///     c_s^2 = b T_c + P_rad / rho.
        ///
        /// Eliminating T_c gives (M24's closure, fullkerr's `csI`)
        ///
        ///     c_s^(9/4) - B c_s^(5/4) - A = 0,
        ///     A = b tq,    B = sigma kappa T_R,I^4 r_I^2 / (2 c sqrt(2 G M r_I)).
        ///
        /// The root is unique; Newton's method from c_s = A^(4/9) + B decreases
        /// monotonically onto it. kappa = kappa_es + kappa_ff(rho, T_c) depends
        /// on the result, so it is iterated to self-consistency. Where kappa_ff
        /// dominates, the plain update maps kappa to ~C / kappa and would
        /// oscillate, so each update takes the geometric mean of old and new.
        fn iscoState(self: Self, tr4: T) struct { tc: T, eps0: T } {
            const sqrt_alpha = @sqrt(self.opts.alpha);
            const r_i_cgs = A.mult(self.r_isco, self.r_g);
            const q = A.div(self.mdot, A.mult(.promote(2 * std.math.pi * sqrt_alpha), r_i_cgs));
            const max_iter = 200;
            var kappa: T = .promote(kappa_es);
            var iter: usize = 1;
            while (true) : (iter += 1) {
                const st = self.closureAtOpacity(kappa, q, tr4, r_i_cgs);
                const sigma_i = A.div(q, st.cs);
                const h_i = A.div(A.mult(st.cs, A.powi(r_i_cgs, 2)), self.sqrt_2gmri);
                const next = self.opacity(A.div(sigma_i, h_i), st.tc);
                const done = @abs(next.x / kappa.x - 1) < 1e-14 or iter == max_iter;
                kappa = A.sqrt(A.mult(kappa, next));
                if (done) return .{ .tc = st.tc, .eps0 = A.mult(.promote(sqrt_alpha / c_light), st.cs) };
            }
        }

        /// c_s,I and T_c,I at a fixed opacity `kappa`: the root of
        /// c_s^(9/4) - B c_s^(5/4) - A = 0 by Newton's method (see `iscoState`).
        fn closureAtOpacity(self: Self, kappa: T, q: T, tr4: T, r_i_cgs: T) struct { cs: T, tc: T } {
            const tq = A.sqrt(A.sqrt(A.mult(A.mult(.promote(3.0 / 8.0), kappa), A.mult(q, tr4))));
            const coef_a = A.mult(.promote(if (self.opts.gas_pressure) b_gas else 0.0), tq);
            // B; zero without radiation pressure.
            const coef_b: T = if (self.opts.radiation_pressure) A.div(
                A.mult(A.mult(.promote(sigma_sb / (2 * c_light)), A.mult(kappa, tr4)), A.powi(r_i_cgs, 2)),
                self.sqrt_2gmri,
            ) else .zero;
            // Newton on g(c) = c^(9/4) - B c^(5/4) - A, from c = A^(4/9) + B.
            var cs = A.add(A.exp(A.mult(.promote(4.0 / 9.0), A.log(A.add(coef_a, .promote(1e-300))))), coef_b);
            for (0..60) |_| {
                const c14 = A.sqrt(A.sqrt(cs));
                const c54 = A.mult(cs, c14);
                const g = A.sub(A.sub(A.mult(cs, c54), A.mult(coef_b, c54)), coef_a);
                const dg = A.sub(A.mult(.promote(2.25), c54), A.mult(A.mult(.promote(1.25), coef_b), c14));
                const step = A.div(g, dg);
                cs = A.sub(cs, step);
                if (@abs(step.x) <= 1e-15 * cs.x) break;
            }
            return .{ .cs = cs, .tc = A.div(tq, A.sqrt(A.sqrt(cs))) };
        }

        /// Central temperature (cubic Hermite in y on the RK4 grid).
        fn centralTemperature(self: Self, yv: T) T {
            const n = self.y.len - 1;
            // Interval containing y (the grid is fixed, in f64).
            var lo: usize = 0;
            var hi: usize = n;
            while (hi - lo > 1) {
                const mid = (lo + hi) / 2;
                if (self.y[mid] <= yv.x) lo = mid else hi = mid;
            }
            const h = self.y[hi] - self.y[lo];
            const t = A.div(A.sub(yv, .promote(self.y[lo])), .promote(h));
            const t2 = A.powi(t, 2);
            const t3 = A.mult(t2, t);
            const h00 = A.add(A.sub(A.mult(.promote(2), t3), A.mult(.promote(3), t2)), .one);
            const h10 = A.add(A.sub(t3, A.mult(.promote(2), t2)), t);
            const h01 = A.add(A.mult(.promote(-2), t3), A.mult(.promote(3), t2));
            const h11 = A.sub(t3, t2);
            var out = A.mult(h00, self.tc[lo]);
            out = A.add(out, A.mult(A.mult(h10, .promote(h)), self.dtc[lo]));
            out = A.add(out, A.mult(h01, self.tc[hi]));
            out = A.add(out, A.mult(A.mult(h11, .promote(h)), self.dtc[hi]));
            return out;
        }

        /// T_R^4 = 8 T_c^4 / (3 kappa Sigma) at y, from the central temperature.
        fn radiative4(self: Self, y: T, tc: T) T {
            const sigma = self.surfaceDensity(y);
            const st = self.state(self.kFactor(y), tc);
            const kappa = self.opacity(st.rho, tc);
            return A.div(A.mult(.promote(8.0 / 3.0), A.powi(tc, 4)), A.mult(kappa, sigma));
        }

        // ------------------------------------------------------------------

        /// ftilde at r (any r between r_+ (1 + end_offset) and r_out).
        pub fn flux(self: Self, r: T) T {
            if (!self.inside(r)) return disc.fluxNoReturn(T, r, self.a, self.r_isco, self.eta);
            if (self.y.len == 0) return .zero;
            const y = A.sqrt(A.sub(A.div(self.r_isco, r), .one));
            const tr4 = self.radiative4(y, self.centralTemperature(y));
            return A.div(A.mult(.promote(sigma_sb), tr4), self.flux_scale);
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

const D0 = kerrz.DualNumber(f64, 0);
const testing = std.testing;

fn testDisc(a: f64, mass: f64, mdot: f64, dj: f64, opts: Options) !Disc(D0) {
    return Disc(D0).init(
        testing.allocator,
        .promote(a),
        disc.iscoRadius(D0, .promote(a)),
        .promote(mass),
        .promote(mdot),
        .{ .delta_j = .promote(dj), .fcol_isco = .promote(2.0), .xi = .promote(0.5) },
        opts,
    );
}

fn horizon(a: f64) f64 {
    return kerrz.KerrMetric(D0).init(.one, .promote(a)).horizon_radius.x;
}

test "flux and colour correction are continuous at the ISCO" {
    for ([_]f64{ -0.5, 0.1, 0.9 }) |a| {
        const d = try testDisc(a, 10, 1.4, 0.05, .{});
        defer d.deinit();
        const r_isco = d.r_isco.x;
        const below: D0 = .promote(r_isco * (1 - 1e-9));
        const above: D0 = .promote(r_isco * (1 + 1e-9));
        try testing.expectApproxEqRel(d.flux(above).x, d.flux(below).x, 1e-6);
        try testing.expectApproxEqRel(2.0, d.fcolInside(below).?.x, 1e-8);
        try testing.expect(d.fcolInside(above) == null);
    }
}

test "zero stress means no emission inside the ISCO" {
    const d = try testDisc(0.5, 10, 1.4, 0, .{});
    defer d.deinit();
    try testing.expectEqual(@as(f64, 0), d.eta.x);
    try testing.expectEqual(@as(f64, 0), d.flux(.promote(0.9 * d.r_isco.x)).x);
}

/// Mummery et al. (2024) eqs. A33 / A34: T_R = T_R,I (r_I/r)^p
/// [eps^-1 (r_I/r - 1)^(3/2) + 1]^(-q), eps = alpha^(1/2) c_s,I / c sqrt(3 r_I / 2).
fn analyticLimit(d: Disc(D0), r: f64, p: f64, q: f64) f64 {
    const r_i = d.r_isco.x;
    const eps = d.eps0.x / d.s_plunge.x;
    const tri = std.math.pow(f64, d.flux(.promote(r_i * (1 - 1e-12))).x, 0.25);
    return tri * std.math.pow(f64, r_i / r, p) *
        std.math.pow(f64, std.math.pow(f64, r_i / r - 1, 1.5) / eps + 1, -q);
}

test "gas- and radiation-pressure limits match Mummery & Balbus (2023)" {
    // Electron scattering only, as the analytic limits assume.
    const cases = [_]struct { opts: Options, p: f64, q: f64 }{
        .{ .opts = .{ .radiation_pressure = false, .free_free = false }, .p = 5.0 / 4.0, .q = 1.0 / 4.0 },
        .{ .opts = .{ .gas_pressure = false, .free_free = false }, .p = 17.0 / 28.0, .q = 1.0 / 28.0 },
    };
    for (cases) |c| for ([_]f64{ 0.0, 0.7 }) |a| {
        const d = try testDisc(a, 10, 1.4, 0.05, c.opts);
        defer d.deinit();
        const r_h = horizon(a);
        for ([_]f64{ 0.999, 0.99, 0.9, 0.5, 0.1, 0.02 }) |s| {
            const r = r_h * 1.01 + s * (d.r_isco.x - r_h * 1.01);
            const ours = std.math.pow(f64, d.flux(.promote(r)).x, 0.25);
            try testing.expectApproxEqRel(analyticLimit(d, r, c.p, c.q), ours, 1e-6);
        }
    };
}

test "profile is converged in the number of steps" {
    for ([_]f64{ 0.0, 0.9 }) |a| for ([_]f64{ 0.14, 1.4, 14 }) |mdot| {
        const d = try testDisc(a, 10, mdot, 0.05, .{});
        defer d.deinit();
        const fine = try testDisc(a, 10, mdot, 0.05, .{ .n_steps = 2048 });
        defer fine.deinit();
        const r_h = horizon(a);
        for ([_]f64{ 0.99, 0.7, 0.3, 0.02 }) |s| {
            const r: D0 = .promote(r_h * 1.01 + s * (d.r_isco.x - r_h * 1.01));
            try testing.expectApproxEqRel(fine.flux(r).x, d.flux(r).x, 1e-6);
        }
    };
}

test "profile derivatives match finite differences" {
    const N = 4;
    const D = kerrz.DualNumber(f64, N);
    const v0 = [N]f64{ 0.3, 8.5, 1.2, 0.04 }; // a, M, Mdot, delta_J
    const make = struct {
        fn f(comptime U: type, v: [N]f64, seed: bool) !Disc(U) {
            var s: [N]U = @splat(.zero);
            inline for (0..N) |j| {
                s[j] = .promote(v[j]);
                if (U.N > 0 and seed) s[j].dx[j % @max(U.N, 1)] = 1;
            }
            return Disc(U).init(
                testing.allocator,
                s[0],
                disc.iscoRadius(U, s[0]),
                s[1],
                s[2],
                .{ .delta_j = s[3], .fcol_isco = .promote(1.7), .xi = .zero },
                .{},
            );
        }
    };
    const d = try make.f(D, v0, true);
    defer d.deinit();
    const r_h = horizon(v0[0]);
    for ([_]f64{ 0.95, 0.6, 0.2 }) |s| {
        // Fixed fraction of the plunging region, so r moves with a.
        const rv = r_h * 1.01 + s * (d.r_isco.x - r_h * 1.01);
        const val = d.flux(.promote(rv));
        for (0..N) |j| {
            const h = 1e-5 * @max(1.0, @abs(v0[j]));
            var vp = v0;
            var vm = v0;
            vp[j] += h;
            vm[j] -= h;
            const dp = try make.f(D0, vp, false);
            defer dp.deinit();
            const dm = try make.f(D0, vm, false);
            defer dm.deinit();
            const fd = (dp.flux(.promote(rv)).x - dm.flux(.promote(rv)).x) / (2 * h);
            testing.expectApproxEqRel(fd, val.dx[j], 1e-5) catch |e| {
                std.debug.print("s {d} param {d}: fd {e} dual {e}\n", .{ s, j, fd, val.dx[j] });
                return e;
            };
        }
    }
}

test "ISCO opacity iteration converges where free-free opacity dominates" {
    // As delta_J -> 0 the ISCO temperature falls and free-free opacity takes
    // over; the plunging flux must then fall smoothly with delta_J (the
    // undamped iteration oscillated and left it nearly constant below 1e-8).
    var prev: f64 = 0;
    for ([_]f64{ 1e-12, 1e-10, 1e-8, 1e-6, 1e-4 }) |dj| {
        const d = try Disc(D0).init(testing.allocator, .promote(0.3), disc.iscoRadius(D0, .promote(0.3)), .promote(10), .promote(1.4), .{
            .delta_j = .promote(dj),
            .fcol_isco = .promote(1.7),
            .xi = .zero,
        }, .{});
        defer d.deinit();
        const f = d.flux(.promote(0.8 * d.r_isco.x)).x;
        try testing.expect(std.math.isFinite(f) and f > 0);
        // At least ~ delta_J^0.9 per decade pair: well above the stalled 1.02.
        if (prev > 0) try testing.expect(f / prev > 50);
        prev = f;
    }
}
