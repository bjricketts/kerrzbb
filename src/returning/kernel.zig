//! The discretised returning-radiation operator K (see returning.zig for
//! the physics). For each absorbing node, backward rays are launched over the
//! upper hemisphere of the gas frame and traced to where they left the disc;
//! each one adds its share of F_out at that radius to F_in and S at the node.

const std = @import("std");
const kerrz = @import("kerrz");
const quadrature = @import("../quadrature.zig");
const parallel = @import("../parallel.zig");
const returning = @import("../returning.zig");
const frames = @import("frames.zig");
const eval = @import("../expr.zig").eval;

const Options = returning.Options;
const Error = returning.Error;
const CircularFrame = frames.CircularFrame;
const Absorber = frames.Absorber;
const localEnergy = frames.localEnergy;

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
        r.* = eval("r_lo * exp(span * s)", .{ .r_lo = r_lo, .span = span, .s = s });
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
        r.* = eval("r_in * exp(span * (s * s))", .{ .r_in = r_in, .span = span, .s = s });
    }
    nodes[0] = r_in;
}

/// Interpolation weights of F_out(r) on the nodes: at most two non-zero,
/// returned as (index, weight) pairs; index = maxInt(usize) marks unused.
pub fn Weights(comptime T: type) type {
    return struct { idx: [2]usize, w: [2]T };
}

/// The interpolation weights of F_out at `r` on `nodes`: r^3 F_out linear
/// in log r between nodes, F_out ~ r^-3 beyond the last one.
pub fn weights(comptime T: type, nodes: []const T, r: T) Weights(T) {
    const A = T.Algebra;
    const none = std.math.maxInt(usize);
    const n = nodes.len;
    if (r.x >= nodes[n - 1].x) {
        return .{ .idx = .{ n - 1, none }, .w = .{ eval("(r_n / r)^3", .{ .r_n = nodes[n - 1], .r = r }), .zero } };
    }
    // Largest j with nodes[j] <= r.
    var lo: usize = 0;
    var hi: usize = n - 1;
    while (hi - lo > 1) {
        const mid = (lo + hi) / 2;
        if (nodes[mid].x <= r.x) lo = mid else hi = mid;
    }
    // Linear in log r for r^3 F_out, between r_lo and r_hi.
    const v = .{ .r = r, .r_lo = nodes[lo], .r_hi = nodes[hi], .l0 = A.log(nodes[lo]) };
    const t = eval("(log(r) - l0) / (log(r_hi) - l0)", v);
    return .{
        .idx = .{ lo, hi },
        .w = .{
            eval("(1 - t) * (r_lo / r)^3", .{ .t = t, .r_lo = v.r_lo, .r = r }),
            eval("t * (r_hi / r)^3", .{ .t = t, .r_hi = v.r_hi, .r = r }),
        },
    };
}

/// A backward ray from the absorbing radius, launched in the absorber's frame
/// at angle psi from the black hole direction and azimuth chi around it.
pub fn Ray(comptime T: type) type {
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

        /// Launch the backward ray at angles (psi, chi) in the absorber's frame
        /// and trace it to where it left the disc.
        pub fn trace(
            metric: kerrz.KerrMetric(T),
            absorber: Absorber(T),
            r_a: T,
            psi: T,
            chi: f64,
        ) Self {
            const l = absorber.launch(r_a, psi, chi);
            const res = l.geod.traceToAngle(metric, .promote(std.math.pi / 2.0), .{});
            // A NaN radius (an elliptic integral outside its domain, which
            // kerrz reports as NaN) is not a crossing.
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
/// for its radial cases II and III but not case I, so the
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
                    c.column(i, absorber, r_a, chi, psi_min, plunging_absorber);
                }
            }
        }

        /// The rays of absorber i at azimuth chi: from the edge of the rays
        /// that land on the disc at r_e >= r_in and, with a plunging region,
        /// from the edge of those that land at r_e >= r_lo.
        fn column(c: Self, i: usize, absorber: Absorber(T), r_a: T, chi: f64, psi_min: f64, plunging_absorber: bool) void {
            const psi_in = innerEdge(T, c.a, r_a, c.r_in, chi, psi_min, plunging_absorber);
            if (c.inner_nodes.len > 0) {
                const psi_lo = innerEdge(T, c.a, r_a, c.r_lo, chi, psi_min, plunging_absorber) orelse return;
                const top: T = psi_in orelse .promote(std.math.pi);
                if (top.x > psi_lo.x) c.plungingPanel(i, absorber, r_a, chi, psi_lo, top);
            }
            const edge = psi_in orelse return;
            c.discPanel(i, absorber, r_a, chi, edge);
        }

        /// Plain Gauss-Legendre on [psi_lo, top]: the rays that land on the
        /// plunging region (the integrand only has a kink at the r_in
        /// contour, where F_out is continuous).
        fn plungingPanel(c: Self, i: usize, absorber: Absorber(T), r_a: T, chi: f64, psi_lo: T, top: T) void {
            const width = A.sub(top, psi_lo);
            for (c.xp, c.wp) |x, w| {
                const psi = eval("psi_lo + width * (0.5 * (x + 1))", .{ .psi_lo = psi_lo, .width = width, .x = x });
                const w_ray = eval("width * sin(psi) * (0.5 * w * dchi)", .{ .width = width, .psi = psi, .w = w, .dchi = c.dchi });
                c.accumulate(i, absorber, r_a, psi, chi, w_ray);
            }
        }

        /// The rays that land on the disc, psi in [psi_in, pi]:
        ///
        ///     psi = psi_in + (pi - psi_in) (e^{kappa t} - 1) / (e^kappa - 1),
        ///
        /// clustering nodes on a scale ~0.1 psi_in above the edge.
        fn discPanel(c: Self, i: usize, absorber: Absorber(T), r_a: T, chi: f64, edge: T) void {
            const width = eval("pi - edge", .{ .edge = edge });
            const kappa = eval("log(1 + width / (0.1 * edge))", .{ .width = width, .edge = edge });
            const denom = eval("exp(kappa) - 1", .{ .kappa = kappa });

            for (0..c.opts.n_psi) |ip| {
                const t = 0.5 * (c.xg[ip] + 1);
                const e_kt = eval("exp(kappa * t)", .{ .kappa = kappa, .t = t });
                const v = .{ .edge = edge, .width = width, .kappa = kappa, .e_kt = e_kt, .denom = denom };
                const psi = eval("edge + width * (e_kt - 1) / denom", v);
                const dpsi_dt = eval("width * kappa * e_kt / denom", v);
                // d Omega = sin(psi) d psi d chi
                const w_ray = eval("dpsi_dt * sin(psi) * (0.5 * w * dchi)", .{ .dpsi_dt = dpsi_dt, .psi = psi, .w = c.wg[ip], .dchi = c.dchi });
                c.accumulate(i, absorber, r_a, psi, chi, w_ray);
            }
        }

        /// Trace one backward ray from unknown i and add its contribution
        /// (solid-angle weight w_ray) to row i of K_in and K_S:
        ///
        ///     K_in[i, j] += (w_ray / pi) g_hat^4 n_z Upsilon(cos theta_e) w_j(r_e),
        ///     K_S[i, j]  += the same times b n_phi (the photon's angular momentum),
        ///
        /// where w_j(r_e) are the interpolation weights of F_out at the radius
        /// r_e where the ray left the disc.
        fn accumulate(c: Self, i: usize, absorber: Absorber(T), r_a: T, psi: T, chi: f64, w_ray: T) void {
            const n = c.nodes.len;
            const total = n + c.inner_nodes.len;
            const ray = Ray(T).trace(c.metric, absorber, r_a, psi, chi);
            if (!ray.crossed) return;
            const r_e = ray.r_e;
            const inside = r_e.x < c.r_in.x;
            if (inside and (c.inner_nodes.len == 0 or r_e.x < c.r_lo.x)) return;

            const view = c.emitterView(absorber, ray, inside);
            if (!(view.g_hat.x > 0)) return;

            // w_ray g^4 n_z / pi, with the limb-darkening law (1/2 + 3/4 cos theta_e).
            var coeff = eval("w_ray / pi * (g_hat^4 * nz)", .{ .w_ray = w_ray, .g_hat = view.g_hat, .nz = ray.nz });
            if (view.cos_e) |cos_e| coeff = eval("coeff * (0.5 + 0.75 * cos_e)", .{ .coeff = coeff, .cos_e = cos_e });
            // Stress only for absorbers on the disc (circular orbits outside r_in).
            const coeff_s: ?T = if (i < n) switch (absorber) {
                .circular => |loc| eval("coeff * (b * nphi)", .{ .coeff = coeff, .b = loc.b, .nphi = ray.nphi }),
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

        /// How the absorber sees the emitter of `ray`: the energy ratio
        /// g_hat = E_local(absorber) / E_local(emitter) and the emission angle
        /// cos theta_e (null without limb darkening, which is the only use of
        /// it). The photon's local energy at the absorber is 1 by construction
        /// (`Absorber.launch`).
        fn emitterView(c: Self, absorber: Absorber(T), ray: Ray(T), inside: bool) struct { g_hat: T, cos_e: ?T } {
            const r_e = ray.r_e;
            const lambda = ray.geod.lambda;
            // Reduced Carter constant Q / E^2 (kerrz calls it `eta`).
            const carter = ray.geod.eta;
            if (!inside) {
                // Emitter on a circular orbit (eqs. C21-C23):
                //     g_hat = G(r_e) / G(r_a),  G = (E - Omega L) / (1 - Omega lambda),
                //     cos theta_e = sqrt(carter) (E - Omega L)_e / (r_e |1 - Omega_e lambda|).
                const src = CircularFrame(T).init(r_e, c.a);
                // G(r_a) is the photon's E per unit local energy at the
                // absorber: the closed form for a circular absorber, the launch
                // constant for a plunging one.
                const e_abs = switch (absorber) {
                    .circular => |loc| loc.redshiftFactor(lambda),
                    .plunging => ray.E,
                };
                const cos_e: ?T = if (c.limb_darkening) eval("sqrt(carter) * ef / (r_e * abs(1 - omega * lambda))", .{
                    .carter = carter,
                    .ef = src.orb.energyFactor(),
                    .r_e = r_e,
                    .omega = src.orb.omega,
                    .lambda = lambda,
                }) else null;
                return .{ .g_hat = eval("g_e / g_a", .{ .g_e = src.redshiftFactor(lambda), .g_a = e_abs }), .cos_e = cos_e };
            }
            // Plunging emitter (u^r != 0):
            //     E_local(emitter) = E (u^t - lambda u^phi - (p_r / E) u^r),
            //     cos theta_e = sqrt(Q) / (r_e E_local),  sqrt(Q) = |E| sqrt(carter),
            // with the sign of p_r / E from the photon's radial direction
            // and sign(E) (E < 0 is possible inside the ergosphere).
            const sign_e: f64 = if (ray.E.x < 0) -1 else 1;
            const u_e = kerrz.orbits.plungingFourVelocity(T, c.metric, r_e);
            const eps_e = localEnergy(T, c.a, r_e, lambda, carter, ray.kr_sign_e * sign_e, u_e);
            const e_local = eval("E * eps_e", .{ .E = ray.E, .eps_e = eps_e });
            const cos_e: ?T = if (c.limb_darkening)
                eval("abs(E) * sqrt(carter) / (r_e * e_local)", .{ .E = ray.E, .carter = carter, .r_e = r_e, .e_local = e_local })
            else
                null;
            return .{ .g_hat = eval("1 / e_local", .{ .e_local = e_local }), .cos_e = cos_e };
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
    try parallel.forRangeOn(Error, opts.pool, opts.n_threads, total, Ctx{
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

// ---------------------------------------------------------------------------
// Tests

const testing = std.testing;
const D0 = kerrz.DualNumber(f64, 0);
const disc = @import("../disc.zig");

test "kernel at a spin where a ray hits kerrz's root cancellation" {
    // At this spin one backward ray (r_a = 156.7, psi = 0.00707) has
    // P = 2.7e-8 in kerrz's resolvent cubic, where the closed-form roots
    // cancel; the kernel must stay finite.
    const a = -0.999780280584246;
    const r_in = disc.iscoRadius(D0, .promote(a));
    const k = try buildKernel(D0, std.testing.allocator, .promote(a), r_in, false, .{});
    defer k.deinit();
    for (k.k_in) |v| try std.testing.expect(std.math.isFinite(v.x));
}

test "kernel at a spin where the inner-edge bisection meets a double root" {
    // The bisection for psi_in at r_a = 3.02 converges onto the critical
    // curve, where kerrz's case III parameter k can round above 1 (kerrz
    // then returns NaN and the ray is dropped); the kernel must stay finite.
    const a = 0.7859251380181365;
    const r_in = disc.iscoRadius(D0, .promote(a));
    const k = try buildKernel(D0, std.testing.allocator, .promote(a), r_in, false, .{});
    defer k.deinit();
    for (k.k_in) |v| try std.testing.expect(std.math.isFinite(v.x));
}

test "kernel at a spin where a tangential ergosphere ray breaks case I" {
    // At r_a = 1.9965 a near-zero-energy backward ray starts almost at a
    // turning point, with roots spanning +-1e6, where rounding puts kerrz's
    // case I variable |x1| above 1 (kerrz clamps it); the kernel must stay
    // finite.
    const a = 0.9432202041806631;
    const r_in = disc.iscoRadius(D0, .promote(a));
    const k = try buildKernel(D0, std.testing.allocator, .promote(a), r_in, false, .{});
    defer k.deinit();
    for (k.k_in) |v| try std.testing.expect(std.math.isFinite(v.x));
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
                    const src = CircularFrame(D0).init(ray.r_e, a);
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
