//! Returning radiation (self-irradiation): light from the disc that the
//! black hole bends back onto it. Li et al. (2005) §3.1 and Appendix D.
//!
//! Physics. The disc emits F_out = F_0 + F_in + F_S (eq. D17): the intrinsic
//! flux F_0 (`disc.fluxNoReturn`), the returning radiation it absorbs and
//! re-emits, F_in (eq. D16), and the work done by the stress that the
//! returning photons' angular momentum exerts, F_S (eqs. D12, D19). F_in and
//! F_S are linear in F_out, so on a radial grid F_in + F_S = K F_out, and the
//! whole problem is one linear solve, (I - K) F_out = F_0, rather than the
//! paper's fixed-point iteration. K depends only on the spin, the inner
//! radius and the emission law (isotropic or limb-darkened), so it is cached.
//! Fluxes are in the dimensionless units of eq. (13), ftilde = 8 pi F / (3 Mdot_eff).
//!
//! Each absorbing node sees the disc through backward rays: for each
//! direction in its upper hemisphere, the ray is traced back to where it left
//! the disc, at r_e, and contributes
//!
//!     I_in = g_hat^4 F_out(r_e) Upsilon(cos theta_e) / pi,    g_hat = E_local(absorber) / E_local(emitter).
//!
//! Between nodes F_out is interpolated as r^-3 times a function linear in
//! log r. Beyond the last node, F_in ~ (r_max / r)^3 and the stress integral
//! of F_S is frozen at its value there.
//!
//! Plunging region (`Options.plunging`; r_in is then the ISCO). The disc
//! continues inside the ISCO (plunge.zig), so rays that land between
//! r_lo = r_+ (1 + horizon_offset) and the ISCO see the plunging gas, which
//! has a radial velocity. Inside the ISCO, F_out = F_p + F_in: the intrinsic
//! flux of the plunging gas plus the returning radiation it absorbs and
//! re-emits (no albedo, as for the disc). The gas is in free fall, so there
//! is no stress term, and the momentum the absorbed photons deposit in it is
//! neglected. F_in there is solved on `n_inner` extra nodes, which keeps
//! F_out continuous at the ISCO (F_p = F_0 and F_S = 0 there).
//!
//! Layout:
//! - returning/frames.zig: the gas frames (circular and plunging) and photon
//!   energies measured in them;
//! - returning/kernel.zig: the backward rays and the matrix K;
//! - returning/solve.zig: the linear solve and the resulting flux profile.

const std = @import("std");
const kerrz = @import("kerrz");
const disc = @import("disc.zig");
const plunge = @import("plunge.zig");
const quadrature = @import("quadrature.zig");
const parallel = @import("parallel.zig");
/// Gas frames and photon energies measured in them.
pub const frames = @import("returning/frames.zig");
const kernel_mod = @import("returning/kernel.zig");
const solve_mod = @import("returning/solve.zig");

/// Grids of the returning-radiation kernel and the plunging-region
/// switches.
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
    /// A thread pool to run the kernel on instead of starting `n_threads` threads
    /// (see `parallel.Pool`); set by `kerrzbb.Model`. Results do not depend
    /// on it.
    pool: ?*parallel.Pool = null,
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

/// Errors of building and solving the kernel: allocation, or a singular
/// linear system.
pub const Error = std.mem.Allocator.Error || error{SingularSystem};

const CircularFrame = frames.CircularFrame;

pub const Kernel = kernel_mod.Kernel;
pub const buildKernel = kernel_mod.buildKernel;
pub const Profile = solve_mod.Profile;
pub const solve = solve_mod.solve;

// ---------------------------------------------------------------------------
// Tests

test {
    _ = frames;
    _ = kernel_mod;
    _ = solve_mod;
}

const testing = std.testing;
const D0 = kerrz.DualNumber(f64, 0);

/// Integrate h(r) r dr from r_in to r_hi in log r (composite Gauss-Legendre).
fn integrate(r_in: f64, r_hi: f64, ctx: anytype) f64 {
    var x: [16]f64 = @splat(0);
    var w: [16]f64 = @splat(0);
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

const Budget = struct { emitted: f64, returned: f64, net: f64, eps: f64 };

/// Energy-at-infinity budget of a solved profile (eqs. 6, 8, D22):
/// emitted 4pi int E F_out r dr, returned 4pi int (E F_in - Omega S) r dr,
/// all in units of Mdot_eff (i.e. multiplied by 3/2 from ftilde).
fn budget(profile: Profile(D0), a: f64) Budget {
    const r_in = profile.r_in.x;
    const Em = struct {
        p: Profile(D0),
        a: f64,
        /// Integrand of the emitted energy: E F_out.
        pub fn h(self: @This(), r: f64) f64 {
            const l = CircularFrame(D0).init(.promote(r), .promote(self.a));
            return l.orb.energy.x * self.p.flux(.promote(r)).x;
        }
    };
    const Ret = struct {
        p: Profile(D0),
        a: f64,
        /// Integrand of the returned energy: E F_in - Omega S.
        pub fn h(self: @This(), r: f64) f64 {
            const l = CircularFrame(D0).init(.promote(r), .promote(self.a));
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
        // Net power must equal eps_in Mdot_eff (eq. 8 with eq. 3).
        try testing.expectApproxEqRel(b.eps, b.net, 5e-3);
        try testing.expectApproxEqRel(c.iota_ret, iota, 0.1);
    }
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
    for (p0.f_out, p1.f_out) |x, y| try testing.expectEqual(x.x, y.x);
    for (p1.inner_f_out) |x| try testing.expectEqual(@as(f64, 0), x.x);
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
        const solveWith = struct {
            fn f(a_: D0, r_in_: D0, pd_: anytype, o: Options) !Profile(D0) {
                const kern = try buildKernel(D0, testing.allocator, a_, r_in_, false, o);
                defer kern.deinit();
                return solve(D0, testing.allocator, kern, pd_.eta, pd_);
            }
        }.f;
        const p = try solveWith(a, r_in, pd, coarse);
        defer p.deinit();
        const p_fine = try solveWith(a, r_in, pd, fine);
        defer p_fine.deinit();
        // The two node values at r_in agree.
        try testing.expectApproxEqRel(p.f_out[0].x, p.inner_f_out[p.inner_f_out.len - 1].x, 1e-12);
        const below = p.flux(.promote(r_in.x * (1 - 1e-9))).x;
        const above = p.flux(.promote(r_in.x * (1 + 1e-9))).x;
        try testing.expectApproxEqRel(above, below, 1e-6);

        const r_h = kerrz.KerrMetric(D0).init(.one, a).horizon_radius.x;
        var max_in: f64 = 0;
        for ([_]f64{ 0.1, 0.5, 0.9 }) |s| {
            const r: D0 = .promote(r_h * 1.05 + s * (r_in.x - r_h * 1.05));
            const c = p.returningIn(r).x;
            const f = p_fine.returningIn(r).x;
            max_in = @max(max_in, @abs(c / f - 1));
            try testing.expect(f > 0);
        }
        var max_out: f64 = 0;
        for ([_]f64{ 1.01, 1.5, 3, 10, 100 }) |fac| {
            const r: D0 = .promote(fac * r_in.x);
            max_out = @max(max_out, @abs(p.returningIn(r).x / p_fine.returningIn(r).x - 1));
        }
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
        try testing.expect(gain > 0);
    }
}
