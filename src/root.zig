//! kerrzbb: a multi-temperature blackbody model for a thin accretion disc
//! around a Kerr black hole (Li et al. 2005, KERRBB), ray traced on the fly
//! with kerrz and differentiable through kerrz's dual numbers.

/// Re-export of the kerrz dependency (dual numbers, metric, geodesics).
pub const kerrz = @import("kerrz");
pub const constants = @import("constants.zig");
pub const disc = @import("disc.zig");
pub const quadrature = @import("quadrature.zig");
pub const parallel = @import("parallel.zig");
pub const trace_guard = @import("trace_guard.zig");
pub const image = @import("image.zig");
pub const spectrum = @import("spectrum.zig");
pub const returning = @import("returning.zig");
pub const plunge = @import("plunge.zig");
pub const kerrbb = @import("kerrbb.zig");
pub const c_api = @import("c_api.zig");

test {
    @import("std").testing.refAllDecls(@This());
}
