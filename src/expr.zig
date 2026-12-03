//! Infix arithmetic for dual numbers, parsed at compile time.
//!
//!     const g = expr.eval("c * c54 - B * c54 - A", .{ .c = cs, .c54 = c54, .B = coef_b, .A = coef_a });
//!
//! is the same code as
//!
//!     A.sub(A.sub(A.mult(cs, c54), A.mult(coef_b, c54)), coef_a)
//!
//! The string is parsed while compiling and lowered to exactly those
//! `T.Algebra` calls, so there is no runtime cost and the result is bitwise
//! what the nested calls would give. Names are the fields of `args`; a typo
//! is a compile error.
//!
//! Grammar (usual precedence; `-x^2` is `-(x^2)`):
//!
//!     expr    = term {("+" | "-") term}
//!     term    = unary {("*" | "/") unary}
//!     unary   = "-" unary | power
//!     power   = primary ["^" integer]
//!     primary = number | name | name "(" expr ["," expr] ")" | "(" expr ")"
//!     name    = ident {"." ident | "[" integer "]"}
//!
//! A name reads fields and array elements: `orb.omega` is `args.orb.omega`,
//! `k.v[1]` is `args.k.v[1]`. `pi` is
//! std.math.pi unless `args` has a field of that name.
//! Functions of one argument: sqrt, exp, log, abs, sin, cos, tan, asin, acos,
//! atan. Of two: max, min, atan2.
//!
//! Plain f64 sub-expressions (numbers and f64 arguments) are computed in
//! f64 and promoted only where they meet a dual, as `.promote(4 * a_r / 3.0)`
//! would be. Operators group left to right, as written: `a * b * c` is
//! `(a * b) * c`, so match the parentheses of the nested calls you replace
//! if the last bit matters.

const std = @import("std");

/// Evaluate the infix expression `src` with the variables in `args`.
pub inline fn eval(comptime src: []const u8, args: anytype) Result(src, @TypeOf(args)) {
    return evalNode(Parse(src), args);
}

/// The result type: the dual type of `Args` if the expression uses a dual,
/// f64 otherwise.
pub fn Result(comptime src: []const u8, comptime Args: type) type {
    return NodeType(Parse(src), Args);
}

// The parse tree is built from types, one per node: Zig interns types, so
// each expression is parsed once and passing a subtree around costs nothing
// at compile time.

const Kind = enum { num, name, neg, add, sub, mul, div, pow, call };

fn NumNode(comptime v: f64) type {
    return struct {
        const kind: Kind = .num;
        const value = v;
    };
}

fn NameNode(comptime n: []const u8) type {
    return struct {
        const kind: Kind = .name;
        const name = n;
    };
}

/// `neg` (X) or `pow` (X ^ e).
fn UnaryNode(comptime k: Kind, comptime X: type, comptime e: i32) type {
    return struct {
        const kind: Kind = k;
        const Arg = X;
        const exp = e;
    };
}

fn BinaryNode(comptime k: Kind, comptime L: type, comptime R: type) type {
    return struct {
        const kind: Kind = k;
        const Lhs = L;
        const Rhs = R;
    };
}

/// Function call with one (`R == void`) or two arguments.
fn CallNode(comptime f: []const u8, comptime L: type, comptime R: type) type {
    return struct {
        const kind: Kind = .call;
        const name = f;
        const Lhs = L;
        const Rhs = R;
    };
}

/// Parse tree of `src`.
fn Parse(comptime src: []const u8) type {
    @setEvalBranchQuota(100_000);
    comptime var p: Parser = .{ .src = src };
    const Root = comptime p.expr();
    comptime p.skipSpace();
    if (p.pos != src.len) p.fail("unexpected character");
    return Root;
}

const Parser = struct {
    src: []const u8,
    pos: usize = 0,

    fn fail(p: *const Parser, comptime msg: []const u8) noreturn {
        @compileError(std.fmt.comptimePrint("expr: {s} at {d} in \"{s}\"", .{ msg, p.pos, p.src }));
    }

    fn skipSpace(p: *Parser) void {
        while (p.pos < p.src.len and p.src[p.pos] == ' ') p.pos += 1;
    }

    fn peek(p: *Parser) u8 {
        p.skipSpace();
        return if (p.pos < p.src.len) p.src[p.pos] else 0;
    }

    fn expect(p: *Parser, c: u8) void {
        if (p.peek() != c) p.fail("expected '" ++ [_]u8{c} ++ "'");
        p.pos += 1;
    }

    fn expr(p: *Parser) type {
        var lhs = p.term();
        while (true) {
            const c = p.peek();
            if (c != '+' and c != '-') return lhs;
            p.pos += 1;
            lhs = BinaryNode(if (c == '+') .add else .sub, lhs, p.term());
        }
    }

    fn term(p: *Parser) type {
        var lhs = p.unary();
        while (true) {
            const c = p.peek();
            if (c != '*' and c != '/') return lhs;
            p.pos += 1;
            lhs = BinaryNode(if (c == '*') .mul else .div, lhs, p.unary());
        }
    }

    fn unary(p: *Parser) type {
        if (p.peek() == '-') {
            p.pos += 1;
            return UnaryNode(.neg, p.unary(), 0);
        }
        return p.power();
    }

    fn power(p: *Parser) type {
        const base = p.primary();
        if (p.peek() != '^') return base;
        p.pos += 1;
        p.skipSpace();
        const start = p.pos;
        if (p.pos < p.src.len and p.src[p.pos] == '-') p.pos += 1;
        while (p.pos < p.src.len and std.ascii.isDigit(p.src[p.pos])) p.pos += 1;
        const e = std.fmt.parseInt(i32, p.src[start..p.pos], 10) catch p.fail("expected an integer exponent");
        return UnaryNode(.pow, base, e);
    }

    fn isNameChar(c: u8) bool {
        return std.ascii.isAlphanumeric(c) or c == '_' or c == '.';
    }

    fn primary(p: *Parser) type {
        const c = p.peek();
        if (c == '(') {
            p.pos += 1;
            const e = p.expr();
            p.expect(')');
            return e;
        }
        if (std.ascii.isDigit(c) or c == '.') {
            const start = p.pos;
            while (p.pos < p.src.len and (std.ascii.isDigit(p.src[p.pos]) or p.src[p.pos] == '.' or
                p.src[p.pos] == 'e' or ((p.src[p.pos] == '-' or p.src[p.pos] == '+') and p.src[p.pos - 1] == 'e'))) p.pos += 1;
            const v = std.fmt.parseFloat(f64, p.src[start..p.pos]) catch p.fail("bad number");
            return NumNode(v);
        }
        if (std.ascii.isAlphabetic(c) or c == '_') {
            const start = p.pos;
            while (p.pos < p.src.len and isNameChar(p.src[p.pos])) p.pos += 1;
            // Indices become path segments: "k.v[1]" -> "k.v.1".
            var name: []const u8 = p.src[start..p.pos];
            while (p.pos < p.src.len and p.src[p.pos] == '[') {
                const open = p.pos + 1;
                p.pos = open;
                while (p.pos < p.src.len and std.ascii.isDigit(p.src[p.pos])) p.pos += 1;
                if (p.pos == open or p.pos >= p.src.len or p.src[p.pos] != ']') p.fail("expected an integer index");
                name = name ++ "." ++ p.src[open..p.pos];
                p.pos += 1;
                while (p.pos < p.src.len and isNameChar(p.src[p.pos])) p.pos += 1;
            }
            if (p.peek() == '(') {
                p.pos += 1;
                const arg = p.expr();
                if (p.peek() == ',') {
                    p.pos += 1;
                    const arg2 = p.expr();
                    p.expect(')');
                    return CallNode(name, arg, arg2);
                }
                p.expect(')');
                return CallNode(name, arg, void);
            }
            return NameNode(name);
        }
        p.fail("expected a number, name or '('");
    }
};

fn isDual(comptime V: type) bool {
    return V != f64 and V != comptime_float and V != comptime_int;
}

fn isPi(comptime Args: type, comptime name: []const u8) bool {
    return std.mem.eql(u8, name, "pi") and !@hasField(Args, "pi");
}

/// The type of the field path `name` ("a.b.0") in `Args`.
fn PathType(comptime Args: type, comptime name: []const u8) type {
    var V = Args;
    var it = std.mem.splitScalar(u8, name, '.');
    while (it.next()) |field| {
        if (std.ascii.isDigit(field[0])) {
            V = std.meta.Elem(V);
        } else {
            if (!@hasField(V, field)) @compileError("expr: no variable '" ++ name ++ "'");
            V = @FieldType(V, field);
        }
    }
    return V;
}

inline fn getPath(args: anytype, comptime name: []const u8) PathType(@TypeOf(args), name) {
    const dot = comptime std.mem.indexOfScalar(u8, name, '.');
    const head = name[0 .. dot orelse name.len];
    const value = if (comptime std.ascii.isDigit(head[0]))
        args[comptime std.fmt.parseInt(usize, head, 10) catch unreachable]
    else
        @field(args, head);
    if (dot) |d| return getPath(value, name[d + 1 ..]);
    return value;
}

/// f64, or the dual type, of node N.
fn NodeType(comptime N: type, comptime Args: type) type {
    return switch (N.kind) {
        .num => f64,
        .name => if (isPi(Args, N.name)) f64 else blk: {
            const V = PathType(Args, N.name);
            break :blk if (isDual(V)) V else f64;
        },
        .neg, .pow => NodeType(N.Arg, Args),
        .call, .add, .sub, .mul, .div => blk: {
            const L = NodeType(N.Lhs, Args);
            if (isDual(L) or N.Rhs == void) break :blk L;
            break :blk NodeType(N.Rhs, Args);
        },
    };
}

inline fn promoteTo(comptime Out: type, x: anytype) Out {
    return if (comptime isDual(@TypeOf(x))) x else .promote(x);
}

inline fn evalNode(comptime N: type, args: anytype) NodeType(N, @TypeOf(args)) {
    const Out = NodeType(N, @TypeOf(args));
    switch (N.kind) {
        .num => return N.value,
        .name => return if (comptime isPi(@TypeOf(args), N.name)) std.math.pi else getPath(args, N.name),
        .neg => {
            const x = evalNode(N.Arg, args);
            return if (comptime isDual(Out)) x.neg() else -x;
        },
        .pow => {
            const x = evalNode(N.Arg, args);
            return if (comptime isDual(Out)) Out.Algebra.powi(x, N.exp) else std.math.pow(f64, x, N.exp);
        },
        .call => {
            const eq = std.mem.eql;
            if (N.Rhs != void) {
                const l = evalNode(N.Lhs, args);
                const r = evalNode(N.Rhs, args);
                if (comptime isDual(Out)) return @field(Out.Algebra, N.name)(promoteTo(Out, l), promoteTo(Out, r));
                if (comptime eq(u8, N.name, "max")) return @max(l, r);
                if (comptime eq(u8, N.name, "min")) return @min(l, r);
                return @field(std.math, N.name)(l, r);
            }
            const x = evalNode(N.Lhs, args);
            if (comptime isDual(Out)) return @field(Out.Algebra, N.name)(x);
            if (comptime eq(u8, N.name, "sqrt")) return @sqrt(x);
            if (comptime eq(u8, N.name, "exp")) return @exp(x);
            if (comptime eq(u8, N.name, "log")) return @log(x);
            if (comptime eq(u8, N.name, "abs")) return @abs(x);
            if (comptime eq(u8, N.name, "sin")) return @sin(x);
            if (comptime eq(u8, N.name, "cos")) return @cos(x);
            if (comptime eq(u8, N.name, "tan")) return @tan(x);
            return @field(std.math, N.name)(x);
        },
        .add, .sub, .mul, .div => {
            const l = evalNode(N.Lhs, args);
            const r = evalNode(N.Rhs, args);
            if (comptime !isDual(Out)) return switch (N.kind) {
                .add => l + r,
                .sub => l - r,
                .mul => l * r,
                .div => l / r,
                .num, .name, .neg, .pow, .call => unreachable,
            };
            const A = Out.Algebra;
            const lv = promoteTo(Out, l);
            const rv = promoteTo(Out, r);
            return switch (N.kind) {
                .add => A.add(lv, rv),
                .sub => A.sub(lv, rv),
                .mul => A.mult(lv, rv),
                .div => A.div(lv, rv),
                .num, .name, .neg, .pow, .call => unreachable,
            };
        },
    }
}

// ---------------------------------------------------------------------------
// Tests

const testing = std.testing;
const kerrz = @import("kerrz");

test "lowers to the same Algebra calls, bitwise" {
    const D = kerrz.DualNumber(f64, 2);
    const A = D.Algebra;
    var k: D = .promote(1.3);
    k.dx[0] = 1;
    var tc: D = .promote(0.7);
    tc.dx[1] = 1;
    const cs: D = A.add(A.mult(k, .promote(0.4)), tc);
    const b: D = .promote(0.31);
    const a_r: f64 = 0.02;
    const cs2 = A.powi(cs, 2);
    const tc3 = A.powi(tc, 3);
    const tc4 = A.mult(tc3, tc);

    // plunge.rhs: f_t and the enthalpy.
    const f_t_calls = A.add(A.mult(.promote(4 * a_r / 3.0), A.mult(tc3, cs)), A.mult(k, b)).neg();
    const f_t_expr = eval("-(4 * a_r / 3.0 * (tc3 * cs) + k * b)", .{ .a_r = a_r, .tc3 = tc3, .cs = cs, .k = k, .b = b });
    try testing.expectEqual(f_t_calls, f_t_expr);

    const h_calls = A.add(A.add(cs2, A.mult(A.mult(.promote(1.5), b), tc)), A.div(A.mult(.promote(a_r), A.mult(tc4, cs)), k));
    const h_expr = eval("cs^2 + 1.5 * b * tc + a_r * (tc4 * cs) / k", .{ .cs = cs, .b = b, .tc = tc, .a_r = a_r, .tc4 = tc4, .k = k });
    try testing.expectEqual(h_calls, h_expr);

    // Functions, unary minus and powers.
    const g_calls = A.sub(A.sqrt(A.div(k, tc)), A.powi(cs, 3).neg());
    const g_expr = eval("sqrt(k / tc) - -cs^3", .{ .k = k, .tc = tc, .cs = cs });
    try testing.expectEqual(g_calls, g_expr);
}

test "field paths and two-argument functions" {
    const D = kerrz.DualNumber(f64, 1);
    const A = D.Algebra;
    var x: D = .promote(0.3);
    x.dx[0] = 1;
    const orb = .{ .omega = A.mult(x, x), .r = @as(f64, 2) };
    try testing.expectEqual(A.max(A.mult(orb.omega, .promote(orb.r)), x), eval("max(orb.omega * orb.r, x)", .{ .orb = orb, .x = x }));
    try testing.expectEqual(@as(f64, 0.3), eval("x.x", .{ .x = x }));
    const k = .{ .v = [2]D{ x, orb.omega } };
    try testing.expectEqual(A.add(k.v[1], k.v[0]), eval("k.v[1] + k.v[0]", .{ .k = k }));
    try testing.expectEqual(@as(f64, 2 * std.math.pi), eval("2 * pi", .{}));
}

test "pure f64 expressions stay f64" {
    const x = eval("2 * y^2 - sqrt(y)", .{ .y = @as(f64, 4) });
    try testing.expectEqual(f64, @TypeOf(x));
    try testing.expectEqual(@as(f64, 30), x);
}
