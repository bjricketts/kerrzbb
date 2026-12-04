//! Locally emitted flux sigma T^4 of the disc with its plunging region, and
//! the part of it that escapes the black hole, as in Mummery et al. (2025,
//! Fig. 2): F_esc(r) = [1 - f_bh(r)] F(r), with f_bh the fraction of photons
//! emitted at r that end in the horizon.
//!
//!     zig build escaping-flux -- a delta_j mass mdot [n_r r_max rflag]
//!
//! mass in M_sun, mdot (true rate) in 1e18 g/s. Prints r (r_g), F (erg s^-1
//! cm^-2, gas rest frame, no returning radiation) and f_bh, one radius per
//! line, from r_+ (1 + plunge end_offset) to r_max. With rflag = 1 a fourth
//! column gives F with returning radiation (disc and plunging region both
//! emit and absorb; Li et al. eq. D12 plus the stress term), from
//! r_+ (1 + horizon_offset) outwards and nan below. The escaping fraction is
//! the same with or without it: returning radiation changes what the gas
//! emits, not where its photons go.
//!
//! The gas emits isotropically from its surface in its own frame (circular
//! orbit outside the ISCO, plunging inside), so photons are counted with
//! weight cos(angle to the disc normal). A photon is captured if no radial
//! turning point lies between it and the horizon in its direction of motion:
//! the disc is treated as transparent, so photons that cross it are followed
//! to the horizon or infinity.

const std = @import("std");
const kbb = @import("kerrzbb");
const kerrz = kbb.kerrz;

const D0 = kerrz.DualNumber(f64, 0);
const A = D0.Algebra;
const n_psi = 1024;
const n_chi = 512;
/// Inner end of the returning-radiation kernel, r_+ (1 + horizon_offset):
/// the lowest the C interface allows.
const horizon_offset = 0.012;

pub fn main() !void {
    var gpa_state: std.heap.DebugAllocator(.{}) = .init;
    defer _ = gpa_state.deinit();
    const gpa = gpa_state.allocator();

    const args = try std.process.argsAlloc(gpa);
    defer std.process.argsFree(gpa, args);
    if (args.len < 5) {
        std.debug.print("usage: escaping-flux a delta_j mass mdot [n_r r_max rflag]\n", .{});
        return error.MissingArgument;
    }
    const a = try std.fmt.parseFloat(f64, args[1]);
    const delta_j = try std.fmt.parseFloat(f64, args[2]);
    const mass = try std.fmt.parseFloat(f64, args[3]);
    const mdot = try std.fmt.parseFloat(f64, args[4]);
    const n_r = if (args.len > 5) try std.fmt.parseInt(usize, args[5], 10) else 200;
    const r_max = if (args.len > 6) try std.fmt.parseFloat(f64, args[6]) else 20;
    const rflag = args.len > 7 and std.mem.eql(u8, args[7], "1");

    const metric = kerrz.KerrMetric(D0).init(.one, .promote(a));
    const r_isco = kbb.disc.iscoRadius(D0, .promote(a));
    const opts: kbb.plunge.Options = .{};
    const d = try kbb.plunge.Disc(D0).init(gpa, .promote(a), r_isco, .promote(mass), .promote(mdot), .{
        .delta_j = .promote(delta_j),
        .fcol_isco = .promote(1.7),
        .xi = .zero,
    }, opts);
    defer d.deinit();

    // The self-consistent profile with returning radiation.
    const kernel_opts: kbb.returning.Options = .{
        .plunging = true,
        .horizon_offset = horizon_offset,
        .n_radii = 64,
        .n_inner = 32,
        .n_psi_inner = 48,
        .n_threads = 2,
    };
    const profile: ?kbb.returning.Profile(D0) = if (rflag) blk: {
        const kernel = try kbb.returning.buildKernel(D0, gpa, .promote(a), r_isco, false, kernel_opts);
        defer kernel.deinit();
        break :blk try kbb.returning.solve(D0, gpa, kernel, d.eta, d);
    } else null;
    defer if (profile) |p| p.deinit();
    const r_kernel = metric.horizon_radius.x * (1 + horizon_offset);

    var buf: [4096]u8 = @splat(0);
    var w = std.fs.File.stdout().writer(&buf);
    const out = &w.interface;
    try out.print("# a = {d}, delta_j = {d}, M = {d} M_sun, mdot = {d} 1e18 g/s, r_isco = {d}\n", .{ a, delta_j, mass, mdot, r_isco.x });
    try out.print("# r [r_g]  F [erg/s/cm^2]  f_bh{s}\n", .{if (rflag) "  F_returning [erg/s/cm^2]" else ""});

    const r_lo = metric.horizon_radius.x * (1 + 1.2 * opts.end_offset);
    for (0..n_r) |k| {
        const u = @as(f64, @floatFromInt(k)) / @as(f64, @floatFromInt(n_r - 1));
        const r = r_lo * std.math.pow(f64, r_max / r_lo, u);
        const flux = d.flux_scale.x * d.flux(.promote(r)).x;
        try out.print("{d:.6} {e:.6} {d:.6}", .{ r, flux, captureFraction(metric, a, r, r_isco.x) });
        if (profile) |p| {
            // As the spectrum does (spectrum/emission.zig): inside the ISCO the
            // exact intrinsic flux plus the absorbed returning radiation.
            const rt: D0 = .promote(r);
            const f_tilde = if (d.inside(rt)) A.add(d.flux(rt), p.returningIn(rt)) else p.flux(rt);
            const f_ret = if (r >= r_kernel) d.flux_scale.x * f_tilde.x else std.math.nan(f64);
            try out.print(" {e:.6}", .{f_ret});
        }
        try out.print("\n", .{});
    }
    try out.flush();
}

/// Fraction of the photons emitted at r (isotropic intensity from the disc
/// surface in the gas frame) that end in the horizon.
fn captureFraction(metric: kerrz.KerrMetric(D0), a: f64, r: f64, r_isco: f64) f64 {
    const absorber = kbb.returning.frames.Absorber(D0).init(metric, .promote(r), .promote(a), r < r_isco);
    const r_h = metric.horizon_radius.x;
    var captured: f64 = 0;
    var total: f64 = 0;
    for (0..n_chi) |ic| {
        const chi = (@as(f64, @floatFromInt(ic)) + 0.5) * std.math.pi / n_chi;
        for (0..n_psi) |ip| {
            const psi = (@as(f64, @floatFromInt(ip)) + 0.5) * std.math.pi / n_psi;
            // launch() builds the photon arriving along -n with n in the
            // upper hemisphere; by reflection in the disc plane it has the
            // fate of the photon emitted along (-n_r, -n_phi, n_z), whose
            // weight is its cosine to the normal, n_z, times d Omega.
            const l = absorber.launch(.promote(r), .promote(psi), chi);
            const weight = @sin(psi) * l.nz.x;
            total += weight;
            // launch() sets radial_sign for the backward trace.
            const outward = l.geod.radial_sign < 0;
            if (isCaptured(metric, l.geod.eta, l.geod.lambda, r, r_h, outward)) captured += weight;
        }
    }
    return captured / total;
}

/// A photon at r with reduced constants (carter, lambda) is captured unless
/// a radial turning point above the horizon sends it outward: always if it
/// is below the inner turning point of an allowed outer region, never if it
/// is beyond the outer one, and otherwise by its direction of motion.
fn isCaptured(metric: kerrz.KerrMetric(D0), carter: D0, lambda: D0, r: f64, r_h: f64, outward: bool) bool {
    const roots = kerrz.potentials.rootsOfRadialPotential(D0, metric, carter, lambda);
    const tol = 1e-9 * r;
    if (roots.r4.isReal() and roots.r3.isReal()) {
        const r3 = roots.r3.real().x;
        const r4 = roots.r4.real().x;
        if (std.math.isFinite(r4) and r4 > r_h) {
            if (r >= r4 - tol) return false;
            if (r <= r3 + tol) return true;
        }
    }
    return !outward;
}
