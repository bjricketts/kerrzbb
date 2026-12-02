//! Returning radiation (self-irradiation), Li et al. (2005) §3.1 and
//! Appendix D.
//!
//! The emitted flux satisfies F_out = F0 + F_in[F_out] + F_S[F_out] (eq. D17),
//! where the flux of returning radiation F_in (eq. D16) and the work done by
//! its stress, F_S (eqs. D12, D19), are linear in F_out. Discretising F_out on a
//! radial grid gives a matrix K with F_in + F_S = K F_out, and the solution is
//! one linear solve, (I - K) F_out = F0, instead of the paper's fixed-point
//! iteration. K depends only on the spin, the inner radius and the emission
//! law (isotropic or limb-darkened).
//!
//! Construction of K. For each absorbing radius r_a, the upper hemisphere of
//! the disc frame is sampled with a grid concentrated around the (aberrated)
//! direction of the black hole. Each direction is traced backwards along the
//! arriving photon's path to the equatorial plane. If the ray started on the
//! disc at r_e >= r_in, it contributes
//!
//!     I_in = g_hat^4 F_out(r_e) Upsilon(cos theta_e) / pi,    g_hat = G(r_e) / G(r_a),
//!
//! with G(r) = (E - Omega L)(r) / (1 - Omega(r) lambda) (eqs. C21, C22), to
//! F_in and to the stress S. Everything is in the dimensionless units of
//! eq. (13), ftilde = 8 pi F / (3 Mdot_eff).
//!
//! F_out between grid nodes is interpolated as r^-3 times a function that is
//! piecewise linear in log r. Beyond the last node r_max,
//! F_in ~ F_in(r_max) (r_max / r)^3 and F_S keeps the form of eq. (D12) with
//! the stress integral frozen at its r_max value.
//!
//! Plunging region (`Options.plunging`, r_in = r_isco). The disc continues
//! inside the ISCO (plunge.zig), so backward rays that land between
//! r_lo = r_+ (1 + horizon_offset) and r_isco are no longer lost: they see
//! the plunging gas, whose velocity has u^r != 0 (kerrz
//! `orbits.plungingFourVelocity`). Its emitted flux is
//! F_out = F_p + F_in inside the ISCO: the intrinsic flux F_p of the plunging
//! flow plus the returning radiation it absorbs and re-emits thermally, as
//! the disc does (no albedo). The gas is in free fall, so it has no stress
//! term, and the momentum the absorbed photons deposit in it is neglected.
//! F_in inside the ISCO is computed on `n_inner` extra nodes (absorbers in
//! the plunging frame), which makes F_out continuous at the ISCO
//! (F_p(r_isco) = F_0(r_isco), S(r_isco) = 0). The unknowns are F_out on the
//! disc nodes followed by F_out on the inner nodes, and the system is still
//! one linear solve. With `irradiate_plunging = false` the plunging gas only
//! emits (F_out = F_p inside the ISCO).

const std = @import("std");
const kerrz = @import("kerrz");
const disc = @import("disc.zig");
const plunge = @import("plunge.zig");
const quadrature = @import("quadrature.zig");
const parallel = @import("parallel.zig");
const trace_guard = @import("trace_guard.zig");

pub const Options = struct {
    /// Radial nodes between r_in and r_max, clustered toward r_in.
    n_radii: usize = 48,
    /// Gauss-Legendre nodes in log(psi), the angle from the black hole direction.
    n_psi: usize = 48,
    /// Midpoint nodes in the azimuth around the black hole direction (upper hemisphere).
    n_chi: usize = 24,
    /// Outermost node.
    r_max: f64 = 1e4,
    /// Threads for building the kernel (0: one per CPU).
    n_threads: usize = 1,
    /// The disc continues inside the ISCO (plunging region); r_in must be
    /// the ISCO.
    plunging: bool = false,
    /// Plunging: nodes between r_lo and r_isco (uniform in log r).
    n_inner: usize = 16,
    /// Plunging: Gauss-Legendre nodes in psi for the rays that land between
    /// r_lo and r_isco (the panel below the r_isco edge).
    n_psi_inner: usize = 24,
    /// Plunging: rays count from r_lo = r_+ (1 + horizon_offset); must exceed
    /// the end of the intra-ISCO solution (plunge.Options.end_offset) and
    /// kerrz's capture radius 1.01 r_+.
    horizon_offset: f64 = 0.02,
    /// Plunging: include the returning radiation absorbed and re-emitted by
    /// the plunging gas (otherwise it only emits F_p).
    irradiate_plunging: bool = true,
};

pub const Error = std.mem.Allocator.Error || error{SingularSystem};

/// Quantities of the circular orbit at r that the kernel needs.
fn Local(comptime T: type) type {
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

        fn init(r: T, a: T) Self {
            const orb = disc.Orbit(T).init(r, a);
            const r2 = A.powi(r, 2);
            const delta = A.add(A.sub(r2, A.mult(.promote(2), r)), A.powi(a, 2));
            const kerr_a = A.add(A.powi(r2, 2), A.mult(A.powi(a, 2), A.mult(r, A.add(r, .promote(2)))));
            const chi = A.sqrt(A.div(A.mult(r2, delta), kerr_a));
            const gamma = A.div(chi, orb.energyFactor());
            const b = A.mult(gamma, A.div(A.sqrt(kerr_a), r));
            return .{ .orb = orb, .b = b, .gamma = gamma, .v = A.div(orb.ang_mom, b) };
        }

        /// E_inf / E_local for a photon of reduced angular momentum lambda.
        fn redshiftFactor(self: Self, lambda: T) T {
            return A.div(self.orb.energyFactor(), A.sub(.one, A.mult(self.orb.omega, lambda)));
        }

        /// The prefactor of eq. (D12): F_S(r) = prefactor(r) * integral.
        fn stressPrefactor(self: Self) T {
            return A.div(self.orb.dOmegaDr(), A.mult(self.orb.r, A.powi(self.orb.energyFactor(), 2)));
        }
    };
}

/// Locally non-rotating frame at the equator: lapse alpha, frame-dragging
/// omega, sqrt(g_phph) and sqrt(g_rr).
fn Lnrf(comptime T: type) type {
    const A = T.Algebra;
    return struct {
        alpha: T,
        omega: T,
        sqrt_gphph: T,
        sqrt_grr: T,

        fn init(r: T, a: T) @This() {
            const r2 = A.powi(r, 2);
            const delta = A.add(A.sub(r2, A.mult(.promote(2), r)), A.powi(a, 2));
            const kerr_a = A.add(A.powi(r2, 2), A.mult(A.powi(a, 2), A.mult(r, A.add(r, .promote(2)))));
            return .{
                .alpha = A.sqrt(A.div(A.mult(r2, delta), kerr_a)),
                .omega = A.div(A.mult(A.mult(.promote(2), a), r), kerr_a),
                .sqrt_gphph = A.div(A.sqrt(kerr_a), r),
                .sqrt_grr = A.div(r, A.sqrt(delta)),
            };
        }
    };
}

/// Comoving frame of gas with four-velocity u (no theta component) at the
/// equator: a boost of the LNRF by beta = (beta_r, beta_ph).
fn GasFrame(comptime T: type) type {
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

        fn init(r: T, a: T, u: kerrz.FourVector(T)) Self {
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
fn Launch(comptime T: type) type {
    return struct { geod: kerrz.NullGeodesic(T), E: T, nphi: T, nz: T };
}

/// The absorbing gas at one node: on a circular orbit (disc, and the ISCO)
/// or plunging.
fn Absorber(comptime T: type) type {
    const A = T.Algebra;
    return union(enum) {
        const Self = @This();
        circular: Local(T),
        plunging: struct { frame: GasFrame(T), r: T },

        fn init(metric: kerrz.KerrMetric(T), r_a: T, a: T, plunging: bool) Self {
            if (!plunging) return .{ .circular = Local(T).init(r_a, a) };
            const u = kerrz.orbits.plungingFourVelocity(T, metric, r_a);
            return .{ .plunging = .{ .frame = GasFrame(T).init(r_a, a, u), .r = r_a } };
        }

        fn launch(self: Self, r_a: T, psi: T, chi: f64) Launch(T) {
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
                    // energy (eqs. C14, C15, C17).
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
                    // Arriving photon k' = (1, -n) in the comoving frame.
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

/// Local energy, per unit energy at infinity, of a photon (reduced constants
/// lambda = L/E, eta = Q/E^2) at the equatorial point r of gas with
/// four-velocity u: u^t - lambda u^phi - (p_r / E) u^r, with
/// p_r / E = s sqrt(R(r)) / Delta. Because sqrt(R) is computed from the
/// reduced constants, s is the sign of p_r / E: the sign of the photon's
/// radial momentum times the sign of E, which is negative for photons with
/// negative energy at infinity inside the ergosphere.
fn localEnergy(comptime T: type, a: T, r: T, lambda: T, eta: T, s: f64, u: kerrz.FourVector(T)) T {
    const A = T.Algebra;
    const r2 = A.powi(r, 2);
    const a2 = A.powi(a, 2);
    const delta = A.add(A.sub(r2, A.mult(.promote(2), r)), a2);
    const big_r = A.sub(
        A.powi(A.sub(A.add(r2, a2), A.mult(a, lambda)), 2),
        A.mult(delta, A.add(eta, A.powi(A.sub(lambda, a), 2))),
    );
    const k_r = A.mult(.promote(s), A.div(A.sqrt(A.abs(big_r)), delta));
    return A.sub(A.sub(u.t, A.mult(lambda, u.ph)), A.mult(k_r, u.r));
}

/// The discretised operator, K = K_in + D K_S. Unknowns are F_out on the
/// disc `nodes`, then (plunging) on the `inner_nodes` between r_lo and r_in.
pub fn Kernel(comptime T: type) type {
    return struct {
        const Self = @This();

        allocator: std.mem.Allocator,
        a: T,
        r_in: T,
        nodes: []T,
        /// Empty unless the kernel was built for the plunging region; the
        /// last one is r_in.
        inner_nodes: []T,
        /// F_in at unknown i = sum_j k_in[i, j] F_out(unknown j), size total^2.
        k_in: []T,
        /// S at disc node i = sum_j k_s[i, j] F_out(unknown j); rows of inner
        /// nodes are zero.
        k_s: []T,

        pub fn deinit(self: Self) void {
            self.allocator.free(self.nodes);
            self.allocator.free(self.inner_nodes);
            self.allocator.free(self.k_in);
            self.allocator.free(self.k_s);
        }

        /// Disc nodes.
        pub fn n(self: Self) usize {
            return self.nodes.len;
        }

        /// All unknowns.
        pub fn total(self: Self) usize {
            return self.nodes.len + self.inner_nodes.len;
        }

        /// Map every quantity through `ctx.apply(q) U`, e.g. to lift the
        /// derivative slots onto a different dual type.
        pub fn convert(self: Self, comptime U: type, allocator: std.mem.Allocator, ctx: anytype) Error!Kernel(U) {
            const nodes = try allocator.alloc(U, self.nodes.len);
            errdefer allocator.free(nodes);
            const inner = try allocator.alloc(U, self.inner_nodes.len);
            errdefer allocator.free(inner);
            const k_in = try allocator.alloc(U, self.k_in.len);
            errdefer allocator.free(k_in);
            const k_s = try allocator.alloc(U, self.k_s.len);
            for (nodes, self.nodes) |*o, q| o.* = ctx.apply(q);
            for (inner, self.inner_nodes) |*o, q| o.* = ctx.apply(q);
            for (k_in, self.k_in) |*o, q| o.* = ctx.apply(q);
            for (k_s, self.k_s) |*o, q| o.* = ctx.apply(q);
            return .{
                .allocator = allocator,
                .a = ctx.apply(self.a),
                .r_in = ctx.apply(self.r_in),
                .nodes = nodes,
                .inner_nodes = inner,
                .k_in = k_in,
                .k_s = k_s,
            };
        }
    };
}

/// Inner nodes: r_j = r_lo (r_in / r_lo)^(j / (m - 1)).
fn makeInnerNodes(comptime T: type, nodes: []T, r_lo: T, r_in: T) void {
    const A = T.Algebra;
    const span = A.log(A.div(r_in, r_lo));
    const m = nodes.len;
    for (nodes, 0..) |*r, j| {
        const s = @as(f64, @floatFromInt(j)) / @as(f64, @floatFromInt(m - 1));
        r.* = A.mult(r_lo, A.exp(A.mult(span, .promote(s))));
    }
    nodes[m - 1] = r_in;
}

/// Radial grid: r_j = r_in exp(X s_j^2), s_j = j / (n - 1), X = log(r_max / r_in).
fn makeNodes(comptime T: type, nodes: []T, r_in: T, r_max: f64) void {
    const A = T.Algebra;
    const span = A.log(A.div(.promote(r_max), r_in));
    const n = nodes.len;
    for (nodes, 0..) |*r, j| {
        const s = @as(f64, @floatFromInt(j)) / @as(f64, @floatFromInt(n - 1));
        r.* = A.mult(r_in, A.exp(A.mult(span, .promote(s * s))));
    }
    nodes[0] = r_in;
}

/// Interpolation weights of F_out(r) on the nodes: at most two non-zero,
/// returned as (index, weight) pairs; index = maxInt(usize) marks unused.
fn Weights(comptime T: type) type {
    return struct { idx: [2]usize, w: [2]T };
}

fn weights(comptime T: type, nodes: []const T, r: T) Weights(T) {
    const A = T.Algebra;
    const none = std.math.maxInt(usize);
    const n = nodes.len;
    if (r.x >= nodes[n - 1].x) {
        return .{ .idx = .{ n - 1, none }, .w = .{ A.powi(A.div(nodes[n - 1], r), 3), .zero } };
    }
    // Largest j with nodes[j] <= r.
    var lo: usize = 0;
    var hi: usize = n - 1;
    while (hi - lo > 1) {
        const mid = (lo + hi) / 2;
        if (nodes[mid].x <= r.x) lo = mid else hi = mid;
    }
    const l0 = A.log(nodes[lo]);
    const t = A.div(A.sub(A.log(r), l0), A.sub(A.log(nodes[hi]), l0));
    return .{
        .idx = .{ lo, hi },
        .w = .{
            A.mult(A.sub(.one, t), A.powi(A.div(nodes[lo], r), 3)),
            A.mult(t, A.powi(A.div(nodes[hi], r), 3)),
        },
    };
}

/// A backward ray from the absorbing radius, launched in the absorber's frame
/// at angle psi from the black hole direction and azimuth chi around it.
fn Ray(comptime T: type) type {
    const A = T.Algebra;
    return struct {
        const Self = @This();

        geod: kerrz.NullGeodesic(T),
        /// Photon energy at infinity per unit local energy at the absorber.
        E: T,
        /// Direction cosines of n (back along the arriving photon) in the
        /// absorber's frame: azimuthal and vertical.
        nphi: T,
        nz: T,
        r_e: T,
        /// Sign of the photon's (physical) radial momentum where it left the
        /// disc; only set for plunging emitters, where u^r != 0.
        kr_sign_e: f64,
        /// The ray started on the equatorial plane (not at the horizon or
        /// infinity) at a finite radius.
        crossed: bool,

        fn trace(
            metric: kerrz.KerrMetric(T),
            absorber: Absorber(T),
            r_a: T,
            psi: T,
            chi: f64,
        ) Self {
            // Rays that kerrz cannot trace safely are moved by a
            // tiny relative change of psi (see trace_guard.zig).
            var l = absorber.launch(r_a, psi, chi);
            var k: usize = 0;
            while (trace_guard.unsafe(metric.a.x, l.geod.eta.x, l.geod.lambda.x, r_a.x)) : (k += 1) {
                if (k == trace_guard.nudges.len) {
                    return .{ .geod = l.geod, .E = l.E, .nphi = l.nphi, .nz = l.nz, .r_e = .zero, .kr_sign_e = 1, .crossed = false };
                }
                l = absorber.launch(r_a, A.mult(psi, .promote(1.0 + trace_guard.nudges[k])), chi);
            }
            const res = l.geod.traceToAngle(metric, .promote(std.math.pi / 2.0), .{});
            const crossed = res.status != .event_horizon and res.status != .infinity and
                std.math.isFinite(res.r.x) and res.r.x > 0;
            const kr_sign_e: f64 = if (crossed and res.r.x < metric.isco.x)
                backwardRadialSign(metric, l.geod, res).neg_physical
            else
                1;
            return .{ .geod = l.geod, .E = l.E, .nphi = l.nphi, .nz = l.nz, .r_e = res.r, .kr_sign_e = kr_sign_e, .crossed = crossed };
        }
    };
}

/// Direction of r along the backward trace at its end, from r one small
/// step back in Mino time. kerrz's `TraceResult.velocity` takes the sign of
/// the radial component from sign(sn) alone, which matches dr/d(Mino time)
/// for its radial cases II and III but not case I (see PLAN.md), so the
/// trajectory itself is used. The Mino time grows backward in time, so the
/// photon's physical k^r has the opposite sign. Near a radial turning point
/// the sign is ill-defined, but there k^r ~ 0 and does not matter.
fn backwardRadialSign(
    metric: anytype,
    geod: anytype,
    res: anytype,
) struct { neg_physical: f64 } {
    const V = kerrz.DualNumber(f64, 0);
    const m0 = metric.adapt(V);
    const g0 = geod.adapt(V);
    const tau = res.mino_time.x;
    const h = 1e-7 * tau;
    const r_prev = g0.atMinoTime(m0, .promote(tau - h), .{}).r.x;
    // dr/dtau along the backward trace: (r_e - r_prev) / h.
    return .{ .neg_physical = if (res.r.x - r_prev > 0) -1 else 1 };
}

/// Smallest psi (at fixed chi) whose backward ray starts on the disc at
/// r_e >= r_in, with derivatives from the implicit function theorem when the
/// boundary is the r_e = r_in contour. Returns null if no ray returns to the
/// disc.
fn innerEdge(
    comptime T: type,
    a: T,
    r_a: T,
    r_in: T,
    chi: f64,
    psi_min: f64,
    plunging_absorber: bool,
) ?T {
    const V = kerrz.DualNumber(f64, 0);
    const metric_v = kerrz.KerrMetric(V).init(.one, .promote(a.x));
    const loc_v = Absorber(V).init(metric_v, .promote(r_a.x), .promote(a.x), plunging_absorber);
    const Probe = struct {
        fn onDisc(m: kerrz.KerrMetric(V), l: Absorber(V), ra: f64, rin: f64, psi: f64, c: f64) bool {
            const ray = Ray(V).trace(m, l, .promote(ra), .promote(psi), c);
            return ray.crossed and ray.r_e.x >= rin;
        }
    };

    // Scan psi upward, then bisect. The scan merges points uniform in log(psi)
    // (resolving the edge when it lies close to the black hole direction) with
    // points uniform in psi: near the disc plane (chi -> 0) the rays land on
    // the disc only in a window ~0.05 rad wide around psi ~ 1.7, which a scan
    // in log(psi) alone steps over, dropping the whole chi column.
    const n_log = 48;
    const n_lin = 160;
    const span = @log(std.math.pi / psi_min);
    var prev = psi_min;
    if (Probe.onDisc(metric_v, loc_v, r_a.x, r_in.x, psi_min, chi)) return .promote(psi_min);
    var found: ?f64 = null;
    var k_log: usize = 1;
    var k_lin: usize = 1;
    while (k_log <= n_log or k_lin <= n_lin) {
        const p_log = if (k_log <= n_log) psi_min * @exp(span * @as(f64, @floatFromInt(k_log)) / n_log) else std.math.inf(f64);
        const p_lin = if (k_lin <= n_lin) psi_min + (std.math.pi - psi_min) * @as(f64, @floatFromInt(k_lin)) / n_lin else std.math.inf(f64);
        const psi = @min(p_log, p_lin);
        if (p_log <= p_lin) k_log += 1;
        if (p_lin <= p_log) k_lin += 1;
        if (Probe.onDisc(metric_v, loc_v, r_a.x, r_in.x, psi, chi)) {
            found = psi;
            break;
        }
        prev = psi;
    }
    var hi = found orelse return null;
    var lo = prev;
    for (0..60) |_| {
        const mid = 0.5 * (lo + hi);
        if (Probe.onDisc(metric_v, loc_v, r_a.x, r_in.x, mid, chi)) hi = mid else lo = mid;
        if (hi - lo <= 1e-14 * hi) break;
    }
    var edge: T = .promote(hi);
    if (T.N == 0) return edge;

    // If the boundary is the r_e = r_in contour, differentiate it:
    // d psi / dp = -(dF/dp) / (dF/d psi) with F = r_e(psi, p) - r_in(p).
    const T1 = T.PushSlot();
    const metric1 = kerrz.KerrMetric(T1).init(.one, a.pushSlot());
    const loc1 = Absorber(T1).init(metric1, r_a.pushSlot(), a.pushSlot(), plunging_absorber);
    const ray = Ray(T1).trace(metric1, loc1, r_a.pushSlot(), T1.promote(hi).diff(0), chi);
    if (!ray.crossed or @abs(ray.r_e.x - r_in.x) > 1e-6 * r_in.x) return edge;
    const F = T1.Algebra.sub(ray.r_e, r_in.pushSlot());
    if (F.dx[0] == 0) return edge;
    inline for (0..T.N) |k| edge.dx[k] = -F.dx[k + 1] / F.dx[0];
    return edge;
}

/// Kernel rows for a range of absorbing radii (see `buildKernel`).
fn KernelRows(comptime T: type) type {
    const A = T.Algebra;
    return struct {
        const Self = @This();
        nodes: []const T,
        inner_nodes: []const T,
        k_in: []T,
        k_s: []T,
        metric: kerrz.KerrMetric(T),
        horizon: f64,
        dchi: f64,
        xg: []const f64,
        wg: []const f64,
        /// Gauss-Legendre rule for the panel below the r_in edge.
        xp: []const f64,
        wp: []const f64,
        a: T,
        r_in: T,
        /// Inner end of the plunging region (plunging only).
        r_lo: T,
        limb_darkening: bool,
        opts: Options,

        /// Kernel rows for unknowns [start, end).
        fn run(c: Self, start: usize, end: usize) Error!void {
            const n = c.nodes.len;
            const m = c.inner_nodes.len;
            for (start..end) |i| {
                if (i >= n and !c.opts.irradiate_plunging) continue;
                const r_a = if (i < n) c.nodes[i] else c.inner_nodes[i - n];
                // Plunging frame strictly inside the ISCO; at r_in (u^r = 0)
                // the gas is on the circular orbit.
                const plunging_absorber = i >= n and i < n + m - 1;
                const absorber = Absorber(T).init(c.metric, r_a, c.a, plunging_absorber);
                const psi_min = 0.02 * @min(1.0, c.horizon / r_a.x);

                for (0..c.opts.n_chi) |ic| {
                    const chi = (@as(f64, @floatFromInt(ic)) + 0.5) * c.dchi;
                    // Edge of the rays that land on the disc at r_e >= r_in, and
                    // (plunging) of those that land at r_e >= r_lo.
                    const psi_in = innerEdge(T, c.a, r_a, c.r_in, chi, psi_min, plunging_absorber);
                    if (m > 0) {
                        const psi_lo = innerEdge(T, c.a, r_a, c.r_lo, chi, psi_min, plunging_absorber) orelse continue;
                        const top: T = psi_in orelse .promote(std.math.pi);
                        if (top.x > psi_lo.x) {
                            // Plain Gauss-Legendre on [psi_lo, top]: the rays that
                            // land on the plunging region (the integrand only
                            // has a kink at the r_in contour, where F_out is
                            // continuous).
                            const width = A.sub(top, psi_lo);
                            for (c.xp, c.wp) |x, w| {
                                const psi = A.add(psi_lo, A.mult(width, .promote(0.5 * (x + 1))));
                                const w_ray = A.mult(A.mult(width, A.sin(psi)), .promote(0.5 * w * c.dchi));
                                c.accumulate(i, absorber, r_a, psi, chi, w_ray);
                            }
                        }
                    }
                    const edge = psi_in orelse continue;

                    // psi = psi_in + (pi - psi_in) (e^{kappa t} - 1) / (e^kappa - 1),
                    // clustering nodes on a scale ~0.1 psi_in above the edge.
                    const width = A.sub(.promote(std.math.pi), edge);
                    const kappa = A.log(A.add(.one, A.div(width, A.mult(.promote(0.1), edge))));
                    const denom = A.sub(A.exp(kappa), .one);

                    for (0..c.opts.n_psi) |ip| {
                        const t = 0.5 * (c.xg[ip] + 1);
                        const e_kt = A.exp(A.mult(kappa, .promote(t)));
                        const psi = A.add(edge, A.div(A.mult(width, A.sub(e_kt, .one)), denom));
                        const dpsi_dt = A.div(A.mult(A.mult(width, kappa), e_kt), denom);
                        // d Omega = sin(psi) d psi d chi
                        const w_ray = A.mult(A.mult(dpsi_dt, A.sin(psi)), .promote(0.5 * c.wg[ip] * c.dchi));
                        c.accumulate(i, absorber, r_a, psi, chi, w_ray);
                    }
                }
            }
        }

        /// Trace one backward ray from unknown i and add its contribution
        /// (solid-angle weight w_ray) to row i of K_in and K_S.
        fn accumulate(c: Self, i: usize, absorber: Absorber(T), r_a: T, psi: T, chi: f64, w_ray: T) void {
            const n = c.nodes.len;
            const total = n + c.inner_nodes.len;
            const ray = Ray(T).trace(c.metric, absorber, r_a, psi, chi);
            if (!ray.crossed) return;
            const r_e = ray.r_e;
            const inside = r_e.x < c.r_in.x;
            if (inside and (c.inner_nodes.len == 0 or r_e.x < c.r_lo.x)) return;
            const lambda = ray.geod.lambda;

            // Redshift g_hat = E_local(absorber) / E_local(emitter) and the
            // emission angle.
            var g_hat: T = undefined;
            var cos_e: T = undefined;
            if (!inside) {
                const src = Local(T).init(r_e, c.a);
                // E per unit local energy at the absorber: the circular
                // absorber's own closed form keeps the disc-only kernel as before.
                const e_abs = switch (absorber) {
                    .circular => |loc| loc.redshiftFactor(lambda),
                    .plunging => ray.E,
                };
                g_hat = A.div(src.redshiftFactor(lambda), e_abs);
                if (c.limb_darkening) {
                    // cos theta_e = sqrt(eta) (E - Omega L)_e / (r_e |1 - Omega_e lambda|)  (eq. C23)
                    const d = A.abs(A.sub(.one, A.mult(src.orb.omega, lambda)));
                    cos_e = A.div(A.mult(A.sqrt(ray.geod.eta), src.orb.energyFactor()), A.mult(r_e, d));
                }
            } else {
                // Plunging emitter: local energy per unit energy at infinity.
                // E < 0 is possible inside the ergosphere; see localEnergy.
                const sign_e: f64 = if (ray.E.x < 0) -1 else 1;
                const u_e = kerrz.orbits.plungingFourVelocity(T, c.metric, r_e);
                const eps_e = localEnergy(T, c.a, r_e, lambda, ray.geod.eta, ray.kr_sign_e * sign_e, u_e);
                const e_local = A.mult(ray.E, eps_e);
                g_hat = A.div(.one, e_local);
                // No theta velocity: cos theta_e = (sqrt(Q) / r) / E_local,
                // with sqrt(Q) = |E| sqrt(eta).
                if (c.limb_darkening) cos_e = A.div(A.mult(A.abs(ray.E), A.sqrt(ray.geod.eta)), A.mult(r_e, e_local));
            }
            if (!(g_hat.x > 0)) return;

            var coeff = A.mult(A.div(w_ray, .promote(std.math.pi)), A.mult(A.powi(g_hat, 4), ray.nz));
            if (c.limb_darkening) coeff = A.mult(coeff, A.add(.promote(0.5), A.mult(.promote(0.75), cos_e)));
            // Stress only for absorbers on the disc (circular orbits outside r_in).
            const coeff_s: ?T = if (i < n) switch (absorber) {
                .circular => |loc| A.mult(coeff, A.mult(loc.b, ray.nphi)),
                .plunging => unreachable,
            } else null;

            const wt = if (inside) weights(T, c.inner_nodes, r_e) else weights(T, c.nodes, r_e);
            const offset: usize = if (inside) n else 0;
            inline for (0..2) |k| {
                const jj = wt.idx[k];
                if (jj != std.math.maxInt(usize)) {
                    const j = offset + jj;
                    c.k_in[i * total + j] = A.add(c.k_in[i * total + j], A.mult(coeff, wt.w[k]));
                    if (coeff_s) |cs| c.k_s[i * total + j] = A.add(c.k_s[i * total + j], A.mult(cs, wt.w[k]));
                }
            }
        }
    };
}

/// Build the returning-radiation kernel for spin `a` and inner radius `r_in`.
///
/// At each absorbing radius and azimuth chi around the black hole direction,
/// the angle psi runs from the edge psi_in(chi), where backward rays first
/// land on the disc at r_in, to pi. The integrand jumps at psi_in (F_out(r_in)
/// is the finite returning flux there), so the quadrature starts exactly on
/// that edge, clustered toward it; psi_in carries parameter derivatives.
/// With `opts.plunging` a second panel covers the rays below that edge that
/// land on the plunging region, from the edge of those landing at r_lo, and
/// rows for the inner nodes are added (see the file comment).
pub fn buildKernel(
    comptime T: type,
    allocator: std.mem.Allocator,
    a: T,
    r_in: T,
    limb_darkening: bool,
    opts: Options,
) Error!Kernel(T) {
    const n = opts.n_radii;
    std.debug.assert(n >= 3);
    const m: usize = if (opts.plunging) opts.n_inner else 0;
    std.debug.assert(m == 0 or m >= 3);
    const total = n + m;

    const metric = kerrz.KerrMetric(T).init(.one, a);
    const r_lo = T.Algebra.mult(metric.horizon_radius, .promote(1 + opts.horizon_offset));

    const nodes = try allocator.alloc(T, n);
    errdefer allocator.free(nodes);
    makeNodes(T, nodes, r_in, opts.r_max);
    const inner_nodes = try allocator.alloc(T, m);
    errdefer allocator.free(inner_nodes);
    if (m > 0) makeInnerNodes(T, inner_nodes, r_lo, r_in);
    const k_in = try allocator.alloc(T, total * total);
    errdefer allocator.free(k_in);
    const k_s = try allocator.alloc(T, total * total);
    errdefer allocator.free(k_s);
    @memset(k_in, .zero);
    @memset(k_s, .zero);

    const xg = try allocator.alloc(f64, opts.n_psi);
    defer allocator.free(xg);
    const wg = try allocator.alloc(f64, opts.n_psi);
    defer allocator.free(wg);
    quadrature.gaussLegendre(xg, wg);
    const xp = try allocator.alloc(f64, if (m > 0) opts.n_psi_inner else 0);
    defer allocator.free(xp);
    const wp = try allocator.alloc(f64, xp.len);
    defer allocator.free(wp);
    if (m > 0) quadrature.gaussLegendre(xp, wp);

    const horizon = metric.horizon_radius.x;
    const dchi = std.math.pi / @as(f64, @floatFromInt(opts.n_chi));

    const Ctx = KernelRows(T);
    try parallel.forRange(Error, opts.n_threads, total, Ctx{
        .nodes = nodes,
        .inner_nodes = inner_nodes,
        .k_in = k_in,
        .k_s = k_s,
        .metric = metric,
        .horizon = horizon,
        .dchi = dchi,
        .xg = xg,
        .wg = wg,
        .xp = xp,
        .wp = wp,
        .a = a,
        .r_in = r_in,
        .r_lo = r_lo,
        .limb_darkening = limb_darkening,
        .opts = opts,
    }, Ctx.run);

    return .{ .allocator = allocator, .a = a, .r_in = r_in, .nodes = nodes, .inner_nodes = inner_nodes, .k_in = k_in, .k_s = k_s };
}

/// The self-consistent emitted flux profile ftilde_out(r).
pub fn Profile(comptime T: type) type {
    const A = T.Algebra;
    return struct {
        const Self = @This();

        allocator: std.mem.Allocator,
        a: T,
        r_in: T,
        eta: T,
        nodes: []T,
        /// ftilde_out at the nodes.
        out: []T,
        /// ftilde_in at the nodes.
        in: []T,
        /// Stress S (same units) at the nodes.
        stress: []T,
        /// Cumulative integral of (E - Omega L) S r dr from r_in to each node.
        stress_integral: []T,
        /// Plunging region (empty otherwise): nodes between r_lo and r_in,
        /// and ftilde_out and ftilde_in there.
        inner_nodes: []T,
        inner_out: []T,
        inner_in: []T,

        pub fn deinit(self: Self) void {
            self.allocator.free(self.nodes);
            self.allocator.free(self.out);
            self.allocator.free(self.in);
            self.allocator.free(self.stress);
            self.allocator.free(self.stress_integral);
            self.allocator.free(self.inner_nodes);
            self.allocator.free(self.inner_out);
            self.allocator.free(self.inner_in);
        }

        fn interpolateInner(self: Self, values: []const T, r: T) T {
            if (self.inner_nodes.len == 0 or r.x < self.inner_nodes[0].x) return .zero;
            const w = weights(T, self.inner_nodes, r);
            var v = A.mult(w.w[0], values[w.idx[0]]);
            if (w.idx[1] != std.math.maxInt(usize)) v = A.add(v, A.mult(w.w[1], values[w.idx[1]]));
            return v;
        }

        fn interpolate(self: Self, values: []const T, r: T) T {
            const w = weights(T, self.nodes, r);
            var v = A.mult(w.w[0], values[w.idx[0]]);
            if (w.idx[1] != std.math.maxInt(usize)) v = A.add(v, A.mult(w.w[1], values[w.idx[1]]));
            return v;
        }

        /// Emitted flux ftilde_out(r); inside r_in only in the plunging
        /// region (interpolated; spectra use the exact intrinsic flux plus
        /// `returningIn`).
        pub fn flux(self: Self, r: T) T {
            if (r.x < self.r_in.x) return self.interpolateInner(self.inner_out, r);
            const last = self.nodes.len - 1;
            if (r.x <= self.nodes[last].x) return self.interpolate(self.out, r);
            return A.add(
                disc.fluxNoReturn(T, r, self.a, self.r_in, self.eta),
                A.add(self.returningIn(r), self.stressFlux(r)),
            );
        }

        /// ftilde_in(r), including the plunging region.
        pub fn returningIn(self: Self, r: T) T {
            if (r.x < self.r_in.x) return self.interpolateInner(self.inner_in, r);
            return self.interpolate(self.in, r);
        }

        /// S(r); beyond the last node it is taken to vanish.
        pub fn stressAt(self: Self, r: T) T {
            if (r.x < self.r_in.x or r.x > self.nodes[self.nodes.len - 1].x) return .zero;
            return self.interpolate(self.stress, r);
        }

        /// ftilde_S(r) from eq. (D12).
        pub fn stressFlux(self: Self, r: T) T {
            const last = self.nodes.len - 1;
            const loc = Local(T).init(r, self.a);
            const integral = if (r.x >= self.nodes[last].x)
                self.stress_integral[last]
            else
                self.interpolateIntegral(r);
            return A.mult(loc.stressPrefactor(), integral);
        }

        fn interpolateIntegral(self: Self, r: T) T {
            // Linear in r between nodes.
            var lo: usize = 0;
            while (lo + 1 < self.nodes.len - 1 and self.nodes[lo + 1].x <= r.x) lo += 1;
            const t = A.div(A.sub(r, self.nodes[lo]), A.sub(self.nodes[lo + 1], self.nodes[lo]));
            return A.add(self.stress_integral[lo], A.mult(t, A.sub(self.stress_integral[lo + 1], self.stress_integral[lo])));
        }
    };
}

/// Solve (I - K_in - D K_S) u = ftilde_0 on the kernel's nodes. For a
/// plunging kernel, `plunging` gives the intrinsic flux F_p of the plunging
/// region (the source on the inner nodes), and `eta` must be its eta(delta_J).
pub fn solve(
    comptime T: type,
    allocator: std.mem.Allocator,
    kernel: Kernel(T),
    eta: T,
    plunging: ?plunge.Disc(T),
) Error!Profile(T) {
    const A = T.Algebra;
    const n = kernel.n();
    const total = kernel.total();
    const m = total - n;
    const nodes = kernel.nodes;
    const a = kernel.a;
    const r_in = kernel.r_in;

    // D: F_S(node i) = P_i * sum_j trap[i, j] (E - Omega L)_j r_j S_j.
    const d = try allocator.alloc(T, n * n);
    defer allocator.free(d);
    @memset(d, .zero);
    const locs = try allocator.alloc(Local(T), n);
    defer allocator.free(locs);
    for (locs, nodes) |*l, r| l.* = Local(T).init(r, a);
    for (1..n) |i| {
        const p = locs[i].stressPrefactor();
        for (0..i) |j| {
            // Trapezoid on [r_j, r_{j+1}] contributes half the width to both ends.
            const half = A.mult(.promote(0.5), A.sub(nodes[j + 1], nodes[j]));
            inline for (.{ j, j + 1 }) |k| {
                const g = A.mult(A.mult(half, locs[k].orb.energyFactor()), nodes[k]);
                d[i * n + k] = A.add(d[i * n + k], A.mult(p, g));
            }
        }
    }

    // M = I - K_in - D K_S (no stress on the inner rows), rhs = ftilde_0
    // on the disc and the intrinsic plunging flux on the inner nodes.
    const mat = try allocator.alloc(T, total * total);
    defer allocator.free(mat);
    for (0..total) |i| for (0..total) |j| {
        var v = kernel.k_in[i * total + j];
        if (i < n) {
            var dk: T = .zero;
            for (0..n) |k| dk = A.add(dk, A.mult(d[i * n + k], kernel.k_s[k * total + j]));
            v = A.add(v, dk);
        }
        v = v.neg();
        if (i == j) v = A.add(v, .one);
        mat[i * total + j] = v;
    };
    const sol = try allocator.alloc(T, total);
    defer allocator.free(sol);
    for (sol[0..n], nodes) |*x, r| x.* = disc.fluxNoReturn(T, r, a, r_in, eta);
    for (sol[n..], kernel.inner_nodes) |*x, r| x.* = if (plunging) |p| p.flux(r) else .zero;
    try luSolve(T, mat, sol, total);

    const u = try allocator.dupe(T, sol[0..n]);
    errdefer allocator.free(u);
    const inner_out = try allocator.dupe(T, sol[n..]);
    errdefer allocator.free(inner_out);
    const in = try allocator.alloc(T, n);
    errdefer allocator.free(in);
    const inner_in = try allocator.alloc(T, m);
    errdefer allocator.free(inner_in);
    const stress = try allocator.alloc(T, n);
    errdefer allocator.free(stress);
    for (0..total) |i| {
        var fi: T = .zero;
        var si: T = .zero;
        for (0..total) |j| {
            fi = A.add(fi, A.mult(kernel.k_in[i * total + j], sol[j]));
            if (i < n) si = A.add(si, A.mult(kernel.k_s[i * total + j], sol[j]));
        }
        if (i < n) {
            in[i] = fi;
            stress[i] = si;
        } else inner_in[i - n] = fi;
    }
    const integral = try allocator.alloc(T, n);
    errdefer allocator.free(integral);
    integral[0] = .zero;
    for (1..n) |i| {
        const half = A.mult(.promote(0.5), A.sub(nodes[i], nodes[i - 1]));
        const g0 = A.mult(A.mult(locs[i - 1].orb.energyFactor(), nodes[i - 1]), stress[i - 1]);
        const g1 = A.mult(A.mult(locs[i].orb.energyFactor(), nodes[i]), stress[i]);
        integral[i] = A.add(integral[i - 1], A.mult(half, A.add(g0, g1)));
    }

    const nodes_copy = try allocator.dupe(T, nodes);
    errdefer allocator.free(nodes_copy);
    const inner_copy = try allocator.dupe(T, kernel.inner_nodes);
    return .{
        .allocator = allocator,
        .a = a,
        .r_in = r_in,
        .eta = eta,
        .nodes = nodes_copy,
        .out = u,
        .in = in,
        .stress = stress,
        .stress_integral = integral,
        .inner_nodes = inner_copy,
        .inner_out = inner_out,
        .inner_in = inner_in,
    };
}

/// In-place LU solve with partial pivoting of the n x n row-major system.
fn luSolve(comptime T: type, m: []T, b: []T, n: usize) Error!void {
    const A = T.Algebra;
    for (0..n) |col| {
        var piv = col;
        for (col + 1..n) |r| {
            if (@abs(m[r * n + col].x) > @abs(m[piv * n + col].x)) piv = r;
        }
        if (m[piv * n + col].x == 0) return Error.SingularSystem;
        if (piv != col) {
            for (0..n) |k| std.mem.swap(T, &m[col * n + k], &m[piv * n + k]);
            std.mem.swap(T, &b[col], &b[piv]);
        }
        const inv = A.div(.one, m[col * n + col]);
        for (col + 1..n) |r| {
            const f = A.mult(m[r * n + col], inv);
            if (f.x == 0 and T.N == 0) continue;
            for (col..n) |k| m[r * n + k] = A.sub(m[r * n + k], A.mult(f, m[col * n + k]));
            b[r] = A.sub(b[r], A.mult(f, b[col]));
        }
    }
    var i = n;
    while (i > 0) {
        i -= 1;
        var s = b[i];
        for (i + 1..n) |k| s = A.sub(s, A.mult(m[i * n + k], b[k]));
        b[i] = A.div(s, m[i * n + i]);
    }
}

// ---------------------------------------------------------------------------
// Tests

const testing = std.testing;
const D0 = kerrz.DualNumber(f64, 0);

/// Integrate h(r) r dr from r_in to r_hi in log r (composite Gauss-Legendre).
fn integrate(r_in: f64, r_hi: f64, ctx: anytype) f64 {
    var x: [16]f64 = undefined;
    var w: [16]f64 = undefined;
    quadrature.gaussLegendre(&x, &w);
    const panels = 200;
    const t0 = @log(r_in);
    const width = (@log(r_hi) - t0) / panels;
    var sum: f64 = 0;
    for (0..panels) |p| {
        // Cluster panels toward r_in: t = t0 + width * panels * (p/panels)^2 ...
        const lo = t0 + width * @as(f64, @floatFromInt(p));
        for (x, w) |xi, wi| {
            const r = @exp(lo + 0.5 * width * (xi + 1));
            sum += 0.5 * width * wi * ctx.h(r) * r * r;
        }
    }
    return sum;
}

test "stress flux of eq. (D12) carries no net energy" {
    // For any stress profile S, int (E F_S + Omega S) r dr = 0 over the whole
    // disc, since F_S only redistributes the work done by the stress.
    const a = 0.7;
    const r_in = disc.iscoRadius(D0, .promote(a)).x;
    const K = 200000;
    const h = @log(1e6 / r_in) / @as(f64, K);
    var integral: f64 = 0;
    var net: f64 = 0;
    var scale: f64 = 0;
    var prev_r = r_in;
    var prev_g: f64 = 0; // (E - Omega L) S r at prev_r
    var prev_h: f64 = 0; // (E F_S + Omega S) r at prev_r
    var prev_abs: f64 = 0;
    for (1..K + 1) |k| {
        const r = r_in * @exp(h * @as(f64, @floatFromInt(k)));
        const l = Local(D0).init(.promote(r), .promote(a));
        const stress = (r - r_in) * @exp(-r / 7.0);
        const g = l.orb.energyFactor().x * stress * r;
        integral += 0.5 * (r - prev_r) * (g + prev_g);
        const fs = l.stressPrefactor().x * integral;
        const hh = (l.orb.energy.x * fs + l.orb.omega.x * stress) * r;
        const ha = @abs(l.orb.omega.x * stress) * r;
        net += 0.5 * (r - prev_r) * (hh + prev_h);
        scale += 0.5 * (r - prev_r) * (ha + prev_abs);
        prev_r = r;
        prev_g = g;
        prev_h = hh;
        prev_abs = ha;
    }
    try testing.expectApproxEqAbs(0.0, net / scale, 1e-4);
}

const Budget = struct { emitted: f64, returned: f64, net: f64, eps: f64 };

/// Energy-at-infinity budget of a solved profile (eqs. 6, 8, D22):
/// emitted 4pi int E F_out r dr, returned 4pi int (E F_in - Omega S) r dr,
/// all in units of Mdot_eff (i.e. multiplied by 3/2 from ftilde).
fn budget(profile: Profile(D0), a: f64) Budget {
    const r_in = profile.r_in.x;
    const Em = struct {
        p: Profile(D0),
        a: f64,
        pub fn h(self: @This(), r: f64) f64 {
            const l = Local(D0).init(.promote(r), .promote(self.a));
            return l.orb.energy.x * self.p.flux(.promote(r)).x;
        }
    };
    const Ret = struct {
        p: Profile(D0),
        a: f64,
        pub fn h(self: @This(), r: f64) f64 {
            const l = Local(D0).init(.promote(r), .promote(self.a));
            return l.orb.energy.x * self.p.returningIn(.promote(r)).x - l.orb.omega.x * self.p.stressAt(.promote(r)).x;
        }
    };
    const emitted = 1.5 * integrate(r_in, 1e7, Em{ .p = profile, .a = a });
    const returned = 1.5 * integrate(r_in, 1e7, Ret{ .p = profile, .a = a });
    const eps = 1 - disc.Orbit(D0).init(.promote(r_in), .promote(a)).energy.x;
    return .{ .emitted = emitted, .returned = returned, .net = emitted - returned, .eps = eps };
}

test "returning radiation: energy conservation and returned fractions" {
    // Li et al. (2005) section 3.1: eta = 0, isotropic emission. The fraction
    // of the emitted power that returns to the disc is 1.7% at a = 0 and 27%
    // at a = 0.9999 (their Fig. 2).
    const cases = [_]struct { a: f64, iota_ret: f64 }{
        .{ .a = 0.001, .iota_ret = 0.017 },
        .{ .a = 0.9999, .iota_ret = 0.27 },
    };
    for (cases) |c| {
        const a: D0 = .promote(c.a);
        const r_in = disc.iscoRadius(D0, a);
        const kernel = try buildKernel(D0, testing.allocator, a, r_in, false, .{});
        defer kernel.deinit();
        const profile = try solve(D0, testing.allocator, kernel, .zero, null);
        defer profile.deinit();
        const b = budget(profile, c.a);
        const iota = b.returned / b.emitted;
        std.debug.print("a={d}: emitted/eps={d:.5} net/eps={d:.5} iota_ret={d:.4} (paper {d})\n", .{ c.a, b.emitted / b.eps, b.net / b.eps, iota, c.iota_ret });
        // Net power must equal eps_in Mdot_eff (eq. 8 with eq. 3).
        try testing.expectApproxEqRel(b.eps, b.net, 5e-3);
        try testing.expectApproxEqRel(c.iota_ret, iota, 0.1);
    }
}

test "kernel at a spin where a ray hits kerrz's root cancellation" {
    // Found by an MCMC run: at this spin one backward ray (r_a = 156.7,
    // psi = 0.00707) has P = 2.7e-8 in kerrz's resolvent cubic, whose roots
    // then came out NaN and aborted the process (see trace_guard.zig).
    const a = -0.999780280584246;
    const r_in = disc.iscoRadius(D0, .promote(a));
    const k = try buildKernel(D0, std.testing.allocator, .promote(a), r_in, false, .{});
    defer k.deinit();
    for (k.k_in) |v| try std.testing.expect(std.math.isFinite(v.x));
}

test "kernel at a spin where the inner-edge bisection meets a double root" {
    // Found by an MCMC run: the bisection for psi_in at r_a = 3.02 converges
    // onto the critical curve, where kerrz's case III parameter k rounds above
    // 1 (see trace_guard.zig).
    const a = 0.7859251380181365;
    const r_in = disc.iscoRadius(D0, .promote(a));
    const k = try buildKernel(D0, std.testing.allocator, .promote(a), r_in, false, .{});
    defer k.deinit();
    for (k.k_in) |v| try std.testing.expect(std.math.isFinite(v.x));
}

test "kernel at a spin where a tangential ergosphere ray breaks case I" {
    // Found by an MCMC run: at r_a = 1.9965 a near-zero-energy backward ray
    // starts almost at a turning point and kerrz's |x1| <= 1 check fails
    // (see trace_guard.zig).
    const a = 0.9432202041806631;
    const r_in = disc.iscoRadius(D0, .promote(a));
    const k = try buildKernel(D0, std.testing.allocator, .promote(a), r_in, false, .{});
    defer k.deinit();
    for (k.k_in) |v| try std.testing.expect(std.math.isFinite(v.x));
}

test "returning radiation near the inner edge matches Li et al. (2005) Fig. 1" {
    // F_in for a = 0.999, eta = 0, isotropic emission, digitised from the
    // paper's Fig. 1 (log ftilde, ~0.005 dex). Close to r_in the backward
    // rays reach the disc only through a narrow window in psi at small chi;
    // a scan that steps over it drops whole chi columns and F_in falls
    // ~0.1 dex low between log r = 0.15 and 0.25.
    const a: D0 = .promote(0.999);
    const r_in = disc.iscoRadius(D0, a);
    const kernel = try buildKernel(D0, testing.allocator, a, r_in, false, .{});
    defer kernel.deinit();
    const profile = try solve(D0, testing.allocator, kernel, .zero, null);
    defer profile.deinit();
    const cases = [_][2]f64{ .{ 0.175, -1.666 }, .{ 0.2, -1.748 }, .{ 0.225, -1.823 }, .{ 0.5, -2.555 }, .{ 1.0, -3.882 } };
    for (cases) |c| {
        const r: D0 = .promote(std.math.pow(f64, 10, c[0]));
        const log_fin = std.math.log10(profile.returningIn(r).x);
        try testing.expectApproxEqAbs(c[1], log_fin, 0.03);
    }
}

// ---------------------------------------------------------------------------
// Plunging region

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
            const loc = Local(D0).init(r, a);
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

test "emitter redshift: general form, and the photon's radial direction at plunging emitters" {
    // localEnergy with the circular velocity equals the disc's closed form,
    // and kr_sign_e (from kerrz's backward-trace tangent) is the physical
    // sign of k^r where the photon left the plunging gas, checked against
    // finite differences of r(Mino time) on backward rays from plunging and
    // disc absorbers, including rays that leave the gas moving inward.
    var n_plunge: usize = 0;
    var n_inward: usize = 0;
    for ([_]f64{ -0.5, 0.2, 0.9 }) |a_v| {
        const a: D0 = .promote(a_v);
        const metric = kerrz.KerrMetric(D0).init(.one, a);
        const r_isco = metric.isco.x;
        const r_h = metric.horizon_radius.x;
        for ([_]f64{ 0.4, 0.9 }) |s_frac| for ([_]bool{ true, false }) |plunging_abs| {
            const r_a: D0 = .promote(if (plunging_abs) r_h * 1.02 + s_frac * (r_isco - r_h * 1.02) else r_isco * (1 + 3 * s_frac));
            const abs = Absorber(D0).init(metric, r_a, a, plunging_abs);
            for (0..12) |ic| for (0..40) |ip| {
                const chi = (@as(f64, @floatFromInt(ic)) + 0.5) * std.math.pi / 12.0;
                const psi = 0.02 + 3.1 * @as(f64, @floatFromInt(ip)) / 40.0;
                const ray = Ray(D0).trace(metric, abs, r_a, .promote(psi), chi);
                if (!ray.crossed or ray.r_e.x < r_h * 1.02) continue;
                const res = ray.geod.traceToAngle(metric, .promote(std.math.pi / 2.0), .{});
                if (ray.r_e.x >= r_isco) {
                    const src = Local(D0).init(ray.r_e, a);
                    const u = kerrz.orbits.circularFourVelocity(D0, metric, ray.r_e);
                    const eps = localEnergy(D0, a, ray.r_e, ray.geod.lambda, ray.geod.eta, 1, u);
                    try testing.expectApproxEqRel(1 / src.redshiftFactor(ray.geod.lambda).x, eps.x, 1e-10);
                    continue;
                }
                const h = 1e-6 * res.mino_time.x;
                const rp = ray.geod.atMinoTime(metric, .promote(res.mino_time.x + h), .{}).r.x;
                const rm = ray.geod.atMinoTime(metric, .promote(res.mino_time.x - h), .{}).r.x;
                try testing.expectEqual(-std.math.sign(rp - rm), ray.kr_sign_e);
                n_plunge += 1;
                if (ray.kr_sign_e < 0) n_inward += 1;
            };
        };
    }
    try testing.expect(n_plunge > 200 and n_inward > 10);
}

test "plunging kernel without a source or irradiation is the disc kernel" {
    // With F_p = 0 and irradiate_plunging = false, nothing reaches the disc
    // from inside the ISCO, so the disc rows and the solved profile are the
    // same as without the plunging region (the r_in panel is unchanged; the
    // extra panel and the inner columns only carry zeros).
    const a: D0 = .promote(0.6);
    const r_in = disc.iscoRadius(D0, a);
    const o: Options = .{ .n_radii = 16, .n_psi = 16, .n_chi = 8 };
    var op = o;
    op.plunging = true;
    op.irradiate_plunging = false;
    const k0 = try buildKernel(D0, testing.allocator, a, r_in, false, o);
    defer k0.deinit();
    const k1 = try buildKernel(D0, testing.allocator, a, r_in, false, op);
    defer k1.deinit();
    const n = k0.n();
    const tot = k1.total();
    for (0..n) |i| for (0..n) |j| {
        try testing.expectEqual(k0.k_in[i * n + j].x, k1.k_in[i * tot + j].x);
        try testing.expectEqual(k0.k_s[i * n + j].x, k1.k_s[i * tot + j].x);
    };
    const p0 = try solve(D0, testing.allocator, k0, .zero, null);
    defer p0.deinit();
    const p1 = try solve(D0, testing.allocator, k1, .zero, null);
    defer p1.deinit();
    for (p0.out, p1.out) |x, y| try testing.expectEqual(x.x, y.x);
    for (p1.inner_out) |x| try testing.expectEqual(@as(f64, 0), x.x);
}

fn plungeDisc(a: f64, dj: f64) !plunge.Disc(D0) {
    const r_isco = disc.iscoRadius(D0, .promote(a));
    return plunge.Disc(D0).init(testing.allocator, .promote(a), r_isco, .promote(10), .promote(1.4), .{
        .delta_j = .promote(dj),
        .fcol_isco = .promote(1.7),
        .xi = .zero,
    }, .{});
}

test "plunging region: continuity at the ISCO and resolution" {
    // F_out = F_p + F_in inside the ISCO joins F_0 + F_in + F_S outside
    // (F_S = 0 at r_in), and the returning flux, inside and outside, is
    // converged in the new grids: doubling n_inner or n_psi_inner from their
    // defaults changes it by <= 1.5e-3. (The azimuth grid n_chi, shared with
    // the disc-only kernel, dominates: 16 -> 32 changes F_in by up to 0.8 %.)
    for ([_]f64{ 0.2, 0.9 }) |a_v| {
        const a: D0 = .promote(a_v);
        const r_in = disc.iscoRadius(D0, a);
        const pd = try plungeDisc(a_v, 0.05);
        defer pd.deinit();
        const coarse: Options = .{ .n_radii = 32, .n_psi = 32, .n_chi = 16, .plunging = true };
        var fine = coarse;
        fine.n_inner = 2 * coarse.n_inner;
        fine.n_psi_inner = 2 * coarse.n_psi_inner;
        var prof: [2]Profile(D0) = undefined;
        for ([_]Options{ coarse, fine }, 0..) |o, k| {
            const kern = try buildKernel(D0, testing.allocator, a, r_in, false, o);
            defer kern.deinit();
            prof[k] = try solve(D0, testing.allocator, kern, pd.eta, pd);
        }
        defer for (prof) |pr| pr.deinit();
        const p = prof[0];
        // The two node values at r_in agree.
        try testing.expectApproxEqRel(p.out[0].x, p.inner_out[p.inner_out.len - 1].x, 1e-12);
        const below = p.flux(.promote(r_in.x * (1 - 1e-9))).x;
        const above = p.flux(.promote(r_in.x * (1 + 1e-9))).x;
        try testing.expectApproxEqRel(above, below, 1e-6);

        const r_h = kerrz.KerrMetric(D0).init(.one, a).horizon_radius.x;
        var max_in: f64 = 0;
        for ([_]f64{ 0.1, 0.5, 0.9 }) |s| {
            const r: D0 = .promote(r_h * 1.05 + s * (r_in.x - r_h * 1.05));
            const c = prof[0].returningIn(r).x;
            const f = prof[1].returningIn(r).x;
            max_in = @max(max_in, @abs(c / f - 1));
            try testing.expect(f > 0);
        }
        var max_out: f64 = 0;
        for ([_]f64{ 1.01, 1.5, 3, 10, 100 }) |fac| {
            const r: D0 = .promote(fac * r_in.x);
            max_out = @max(max_out, @abs(prof[0].returningIn(r).x / prof[1].returningIn(r).x - 1));
        }
        std.debug.print("a={d}: F_in resolution inside {e:.2}, outside {e:.2}\n", .{ a_v, max_in, max_out });
        try testing.expect(max_in < 3e-3 and max_out < 3e-3);
    }
}

test "plunging region adds returning radiation to the disc" {
    // At fixed (eta, F_0) the plunging region can only add returning flux:
    // compare the disc's F_in with the plunging source on and off.
    const a_v = 0.5;
    const a: D0 = .promote(a_v);
    const r_in = disc.iscoRadius(D0, a);
    const pd = try plungeDisc(a_v, 0.05);
    defer pd.deinit();
    const o: Options = .{ .n_radii = 24, .n_psi = 24, .n_chi = 12, .plunging = true, .n_inner = 12, .n_psi_inner = 16 };
    var off = o;
    off.irradiate_plunging = false;
    const k_on = try buildKernel(D0, testing.allocator, a, r_in, false, o);
    defer k_on.deinit();
    const k_disc = try buildKernel(D0, testing.allocator, a, r_in, false, .{ .n_radii = 24, .n_psi = 24, .n_chi = 12 });
    defer k_disc.deinit();
    const with = try solve(D0, testing.allocator, k_on, pd.eta, pd);
    defer with.deinit();
    const without = try solve(D0, testing.allocator, k_disc, pd.eta, null);
    defer without.deinit();
    for ([_]f64{ 1.01, 1.3, 2, 5, 20 }) |fac| {
        const r: D0 = .promote(fac * r_in.x);
        const gain = with.returningIn(r).x / without.returningIn(r).x - 1;
        std.debug.print("r/r_isco={d}: F_in gain from the plunging region {d:.3}\n", .{ fac, gain });
        try testing.expect(gain > 0);
    }
}

test "plunging absorber frame: photons have unit local energy" {
    // The launch constants of a plunging absorber, put back through
    // localEnergy with kerrz's plunging velocity, give local energy 1, and
    // n_z is the comoving vertical direction cosine sqrt(Q) / r. Includes
    // photons with E < 0 inside the ergosphere, which need sign(E) in the
    // radial term (a missing sign there was a bug).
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
                const eta = l.geod.eta.x;
                // Physical radial sign of the arriving photon: opposite to the backward trace.
                const s_phys: f64 = -@as(f64, @floatFromInt(l.geod.radial_sign));
                const sE = std.math.sign(E);
                const eps = localEnergy(D0, a, r, .promote(lam), .promote(eta), s_phys * sE, u).x;
                worst = @max(worst, @abs(E * eps - 1));
                worst_nz = @max(worst_nz, @abs(@abs(E) * @sqrt(eta) / r.x - l.nz.x));
                if (E < 0) n_neg += 1;
                n_all += 1;
            };
        }
    }
    try testing.expect(worst < 1e-8 and worst_nz < 1e-12 and n_neg > 0);
}
