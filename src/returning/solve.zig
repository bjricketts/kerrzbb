//! The self-consistent emitted flux: one linear solve of
//! (I - K_in - D K_S) F_out = F_0, and the profile it defines.

const std = @import("std");
const kerrz = @import("kerrz");
const disc = @import("../disc.zig");
const eval = @import("../expr.zig").eval;
const plunge = @import("../plunge.zig");
const returning = @import("../returning.zig");
const frames = @import("frames.zig");
const kernel_mod = @import("kernel.zig");

const Error = returning.Error;
const Kernel = kernel_mod.Kernel;
const CircularFrame = frames.CircularFrame;
const weights = kernel_mod.weights;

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
        f_out: []T,
        /// ftilde_in at the nodes.
        f_in: []T,
        /// Stress S (same units) at the nodes.
        stress: []T,
        /// Cumulative integral of (E - Omega L) S r dr from r_in to each node.
        stress_integral: []T,
        /// Plunging region (empty otherwise): nodes between r_lo and r_in,
        /// and ftilde_out and ftilde_in there.
        inner_nodes: []T,
        inner_f_out: []T,
        inner_f_in: []T,

        pub fn deinit(self: Self) void {
            self.allocator.free(self.nodes);
            self.allocator.free(self.f_out);
            self.allocator.free(self.f_in);
            self.allocator.free(self.stress);
            self.allocator.free(self.stress_integral);
            self.allocator.free(self.inner_nodes);
            self.allocator.free(self.inner_f_out);
            self.allocator.free(self.inner_f_in);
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
            if (r.x < self.r_in.x) return self.interpolateInner(self.inner_f_out, r);
            const last = self.nodes.len - 1;
            if (r.x <= self.nodes[last].x) return self.interpolate(self.f_out, r);
            return eval("f_0 + (f_in + f_s)", .{
                .f_0 = disc.fluxNoReturn(T, r, self.a, self.r_in, self.eta),
                .f_in = self.returningIn(r),
                .f_s = self.stressFlux(r),
            });
        }

        /// ftilde_in(r), including the plunging region.
        pub fn returningIn(self: Self, r: T) T {
            if (r.x < self.r_in.x) return self.interpolateInner(self.inner_f_in, r);
            return self.interpolate(self.f_in, r);
        }

        /// S(r); beyond the last node it is taken to vanish.
        pub fn stressAt(self: Self, r: T) T {
            if (r.x < self.r_in.x or r.x > self.nodes[self.nodes.len - 1].x) return .zero;
            return self.interpolate(self.stress, r);
        }

        /// ftilde_S(r) from eq. (D12).
        pub fn stressFlux(self: Self, r: T) T {
            const last = self.nodes.len - 1;
            const loc = CircularFrame(T).init(r, self.a);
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
            return eval("i_0 + (r - r_0) / (r_1 - r_0) * (i_1 - i_0)", .{
                .r = r,
                .r_0 = self.nodes[lo],
                .r_1 = self.nodes[lo + 1],
                .i_0 = self.stress_integral[lo],
                .i_1 = self.stress_integral[lo + 1],
            });
        }
    };
}

/// Solve for the emitted flux u = ftilde_out on the kernel's nodes,
///
///     u_i = F_0(r_i) + sum_j K_in[i, j] u_j + F_S(r_i)    (disc nodes),
///     u_i = F_p(r_i) + sum_j K_in[i, j] u_j               (plunging nodes),
///
/// where the stress flux of eq. (D12),
///
///     F_S(r_i) = P(r_i) int_{r_in}^{r_i} (E - Omega L) S r dr,    S_k = sum_j K_S[k, j] u_j,
///
/// is linear in u through the trapezoid matrix D: F_S = D S. So
/// (I - K_in - D K_S) u = source, one LU solve. `eta` is the torque in F_0;
/// for a plunging kernel, `plunging` gives the intrinsic flux F_p of the
/// plunging gas, and `eta` must be its eta(delta_J).
pub fn solve(
    comptime T: type,
    allocator: std.mem.Allocator,
    kernel: Kernel(T),
    eta: T,
    plunging: ?plunge.Disc(T),
) Error!Profile(T) {
    const n = kernel.n();
    const total = kernel.total();
    const nodes = kernel.nodes;

    const locs = try allocator.alloc(CircularFrame(T), n);
    defer allocator.free(locs);
    for (locs, nodes) |*l, r| l.* = CircularFrame(T).init(r, kernel.a);

    const d = try stressMatrix(T, allocator, nodes, locs);
    defer allocator.free(d);
    const mat = try systemMatrix(T, allocator, kernel, d);
    defer allocator.free(mat);

    // The source: ftilde_0 on the disc, the intrinsic plunging flux inside.
    const sol = try allocator.alloc(T, total);
    defer allocator.free(sol);
    for (sol[0..n], nodes) |*x, r| x.* = disc.fluxNoReturn(T, r, kernel.a, kernel.r_in, eta);
    for (sol[n..], kernel.inner_nodes) |*x, r| x.* = if (plunging) |p| p.flux(r) else .zero;
    try luSolve(T, mat, sol, total);

    return profileFromSolution(T, allocator, kernel, eta, locs, sol);
}

/// D (n x n): F_S(node i) = P_i sum_j trap[i, j] (E - Omega L)_j r_j S_j,
/// with the trapezoid rule on [r_in, r_i].
fn stressMatrix(comptime T: type, allocator: std.mem.Allocator, nodes: []const T, locs: []const CircularFrame(T)) Error![]T {
    const n = nodes.len;
    const d = try allocator.alloc(T, n * n);
    @memset(d, .zero);
    for (1..n) |i| {
        const p = locs[i].stressPrefactor();
        for (0..i) |j| {
            // Trapezoid on [r_j, r_{j+1}] contributes half the width to both ends.
            const half = eval("0.5 * (r_1 - r_0)", .{ .r_0 = nodes[j], .r_1 = nodes[j + 1] });
            inline for (.{ j, j + 1 }) |k| {
                d[i * n + k] = eval("d + p * (half * ef * r)", .{
                    .d = d[i * n + k],
                    .p = p,
                    .half = half,
                    .ef = locs[k].orb.energyFactor(),
                    .r = nodes[k],
                });
            }
        }
    }
    return d;
}

/// M = I - K_in - D K_S, with no stress on the plunging (inner) rows.
fn systemMatrix(comptime T: type, allocator: std.mem.Allocator, kernel: Kernel(T), d: []const T) Error![]T {
    const A = T.Algebra;
    const n = kernel.n();
    const total = kernel.total();
    const mat = try allocator.alloc(T, total * total);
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
    return mat;
}

/// The profile from the solved flux `sol` (disc nodes, then inner nodes):
/// F_in = K_in sol everywhere, S = K_S sol on the disc, and the running
/// trapezoid integral of (E - Omega L) r S for F_S.
fn profileFromSolution(
    comptime T: type,
    allocator: std.mem.Allocator,
    kernel: Kernel(T),
    eta: T,
    locs: []const CircularFrame(T),
    sol: []const T,
) Error!Profile(T) {
    const A = T.Algebra;
    const n = kernel.n();
    const total = kernel.total();
    const nodes = kernel.nodes;

    const u = try allocator.dupe(T, sol[0..n]);
    errdefer allocator.free(u);
    const inner_f_out = try allocator.dupe(T, sol[n..]);
    errdefer allocator.free(inner_f_out);
    const in = try allocator.alloc(T, n);
    errdefer allocator.free(in);
    const inner_f_in = try allocator.alloc(T, total - n);
    errdefer allocator.free(inner_f_in);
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
        } else inner_f_in[i - n] = fi;
    }
    const integral = try allocator.alloc(T, n);
    errdefer allocator.free(integral);
    integral[0] = .zero;
    for (1..n) |i| {
        // Trapezoid in r of (E - Omega L) r S.
        integral[i] = eval("prev + 0.5 * (r_1 - r_0) * (ef_0 * r_0 * s_0 + ef_1 * r_1 * s_1)", .{
            .prev = integral[i - 1],
            .r_0 = nodes[i - 1],
            .r_1 = nodes[i],
            .ef_0 = locs[i - 1].orb.energyFactor(),
            .ef_1 = locs[i].orb.energyFactor(),
            .s_0 = stress[i - 1],
            .s_1 = stress[i],
        });
    }

    const nodes_copy = try allocator.dupe(T, nodes);
    errdefer allocator.free(nodes_copy);
    const inner_copy = try allocator.dupe(T, kernel.inner_nodes);
    return .{
        .allocator = allocator,
        .a = kernel.a,
        .r_in = kernel.r_in,
        .eta = eta,
        .nodes = nodes_copy,
        .f_out = u,
        .f_in = in,
        .stress = stress,
        .stress_integral = integral,
        .inner_nodes = inner_copy,
        .inner_f_out = inner_f_out,
        .inner_f_in = inner_f_in,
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
        const l = CircularFrame(D0).init(.promote(r), .promote(a));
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
