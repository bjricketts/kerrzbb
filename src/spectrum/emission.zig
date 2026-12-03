//! What each image sample emits: the local flux ftilde(r) (Page-Thorne,
//! self-irradiated, or plunging), and from it the sample's weight and x0 in
//! N_k(E) = weight E^2 / (exp(x0 E) - 1).

const std = @import("std");
const constants = @import("../constants.zig");
const eval = @import("../expr.zig").eval;
const disc = @import("../disc.zig");
const returning = @import("../returning.zig");
const plunge = @import("../plunge.zig");
const spectrum = @import("../spectrum.zig");

const Params = spectrum.Params;
const Error = spectrum.Error;

/// The self-irradiated profile; in plunging mode with eta(delta_J) and the
/// intrinsic flux of the plunging region as the source inside the ISCO.
pub fn solveProfile(
    comptime T: type,
    allocator: std.mem.Allocator,
    params: Params(T),
    kernel: returning.Kernel(T),
    r_in: T,
    plunge_opts: plunge.Options,
) Error!returning.Profile(T) {
    const pp = params.plunging orelse return returning.solve(T, allocator, kernel, params.eta, null);
    const d = try plunge.Disc(T).init(allocator, params.a, r_in, params.mass, params.mdot, pp, plunge_opts);
    defer d.deinit();
    return returning.solve(T, allocator, kernel, d.eta, d);
}

/// Per-sample emission: the local flux ftilde, and the emitter's weight
/// (norm N0 w Upsilon, rescaled by the local colour correction) and
/// x0 = mu / (g ftilde^{1/4}). Null when the sample does not emit.
pub fn EmissionModel(comptime T: type) type {
    const A = T.Algebra;
    return struct {
        const Self = @This();
        params: Params(T),
        r_in: T,
        profile: ?returning.Profile(T),
        plunging: ?plunge.Disc(T),
        n0: T,
        mu: T,

        pub fn init(
            allocator: std.mem.Allocator,
            params: Params(T),
            r_in: T,
            profile: ?returning.Profile(T),
            plunge_opts: plunge.Options,
        ) Error!Self {
            const pd: ?plunge.Disc(T) = if (params.plunging) |pp|
                try plunge.Disc(T).init(allocator, params.a, r_in, params.mass, params.mdot, pp, plunge_opts)
            else
                null;
            const mdot_eff = if (pd) |d| d.mdotEff(params.mdot) else params.mdot;
            return .{
                .params = params,
                .r_in = r_in,
                .profile = profile,
                .plunging = pd,
                .n0 = A.mult(params.norm, constants.normalisation(T, params.fcol, params.mass, params.distance)),
                .mu = constants.temperatureScale(T, params.fcol, mdot_eff, params.mass),
            };
        }

        pub fn deinit(self: Self) void {
            if (self.plunging) |d| d.deinit();
        }

        /// ftilde_out(r): the emitted flux at r, with returning radiation and the
        /// plunging region when they are on.
        pub fn flux(self: Self, r: T) T {
            if (self.plunging) |d| {
                const pr = self.profile orelse return d.flux(r);
                // Inside the ISCO: the exact intrinsic flux plus the
                // re-emitted returning radiation.
                if (d.inside(r)) return A.add(d.flux(r), pr.returningIn(r));
                return pr.flux(r);
            }
            if (self.profile) |pr| return pr.flux(r);
            return disc.fluxNoReturn(T, r, self.params.a, self.r_in, self.params.eta);
        }

        /// The blackbody of one image sample of solid angle `area`: its flux f,
        /// weight N0 area Upsilon, and x0 = E / kT_obs per keV. Null where the
        /// disc does not emit.
        pub fn emitter(self: Self, area: T, r: T, g: T, cos_em: T) ?struct { f: T, weight: T, x0: T } {
            const f = self.flux(r);
            if (!(f.x > 0)) return null;
            const upsilon: T = if (self.params.limb_darkening) eval("0.5 + 0.75 * cos_em", .{ .cos_em = cos_em }) else .one;
            var weight = eval("n0 * (area * upsilon)", .{ .n0 = self.n0, .area = area, .upsilon = upsilon });
            // x0 = mu / (g ftilde^(1/4)): E / kT_obs per keV.
            var x0 = eval("mu / (g * sqrt(sqrt(f)))", .{ .mu = self.mu, .g = g, .f = f });
            if (self.plunging) |d| if (d.fcolInside(r)) |fc| {
                // N0 ~ fcol^-4 and mu ~ fcol^-1 were set with the disc's fcol.
                const ratio = A.div(self.params.fcol, fc);
                weight = eval("weight * ratio^4", .{ .weight = weight, .ratio = ratio });
                x0 = A.mult(x0, ratio);
            };
            return .{ .f = f, .weight = weight, .x0 = x0 };
        }
    };
}
