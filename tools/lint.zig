//! kerrzbb's style linter: the conventions in src/root.zig, and checks that
//! follow the Zen of Zig (`zig zen`), that neither the compiler nor `zig fmt`
//! enforces. One rule, `int-float-arithmetic`, instead catches a class of
//! compile error early, for code that is written where it cannot be built.
//!
//!     zig build lint                  lint src/
//!     zig build lint -- FILE|DIR ...  lint the given files and directories
//!     zig build lint -- --help        list the rules
//!
//! Findings print as `path:line:column: rule: message`; the exit status is
//! 1 if there were any. To accept one finding, end its line with
//! `// lint-allow: <rule>`, or put that comment on the line above; give
//! the reason after the rule name. `// lint-allow-file: <rule> <reason>`
//! accepts a rule for the whole file.
//!
//! The linter works on the token stream and syntax tree from std.zig.Ast,
//! so strings and comments are never mistaken for code. It has no type
//! information: rules look at names and shapes of code only.

// lint-allow-file: else-prong switches over std.zig.Token.Tag handle a few of its ~120 tags.

const std = @import("std");
const Ast = std.zig.Ast;

/// The rules; `--help` lists them with their descriptions.
pub const Rule = enum {
    no_undefined,
    debug_print_outside_test,
    carter_name,
    history_comment,
    pub_doc,
    long_equation,
    fmt,
    catch_unreachable,
    float_equality,
    int_float_arithmetic,
    long_function,
    deep_nesting,
    alloc_cleanup,
    fallible_deinit,
    no_safety_off,
    else_prong,
    test_header,

    /// The rule's name in output and in `lint-allow` comments.
    pub fn name(r: Rule) []const u8 {
        return switch (r) {
            .no_undefined => "no-undefined",
            .debug_print_outside_test => "debug-print-outside-test",
            .carter_name => "carter-name",
            .history_comment => "history-comment",
            .pub_doc => "pub-doc",
            .long_equation => "long-equation",
            .fmt => "fmt",
            .catch_unreachable => "catch-unreachable",
            .float_equality => "float-equality",
            .int_float_arithmetic => "int-float-arithmetic",
            .long_function => "long-function",
            .deep_nesting => "deep-nesting",
            .alloc_cleanup => "alloc-cleanup",
            .fallible_deinit => "fallible-deinit",
            .no_safety_off => "no-safety-off",
            .else_prong => "else-prong",
            .test_header => "test-header",
        };
    }

    /// What the rule asks for, for `--help`.
    pub fn description(r: Rule) []const u8 {
        return switch (r) {
            .no_undefined => "every variable starts with a defined value; use an optional when " ++
                "a value may be absent",
            .debug_print_outside_test => "std.debug.print only in tests and expect... test helpers " ++
                "(to report a failure)",
            .carter_name => "a local holding kerrz's geod.eta (reduced Carter constant) is named " ++
                "`carter`; `eta` is the torque",
            .history_comment => "comments describe the code as it is, not its history or " ++
                "unfinished work",
            .pub_doc => "public declarations have a /// doc comment (re-exports and " ++
                "init/deinit/lessThan/format are exempt)",
            .long_equation => std.fmt.comptimePrint("an expression of more than {d} nested `A.op(...)` " ++
                "calls is written with expr.eval (tests are exempt)", .{max_algebra_calls}),
            // Zen: focus on code rather than style.
            .fmt => "the file is formatted by zig fmt",
            // Zen: runtime crashes are better than bugs.
            .catch_unreachable => "no `catch unreachable` outside comptime and tests: in ReleaseFast it is " ++
                "undefined behaviour; propagate the error, `catch |e| std.debug.panic(...)`, or " ++
                "`catch |e| switch (e) {}` for an empty error set",
            // Zen: edge cases matter.
            .float_equality => "no `==` or `!=` against a float literal (exact 0 is allowed); compare " ++
                "with a tolerance or say why exact equality is meant",
            // Zen: compile errors are better than runtime crashes; seeing them sooner is better still.
            .int_float_arithmetic => "no arithmetic between a float (literal, std.math constant, " ++
                "float-typed name or float builtin) and an integer (`.len`, integer-typed name, range " ++
                "loop index or integer builtin), nor division of a comptime float by an integer " ++
                "constant: Zig rejects both; convert with @floatFromInt or @as(f64, ...), or write " ++
                "the constant as a float",
            // Zen: reduce the amount one must remember.
            .long_function => std.fmt.comptimePrint("functions have at most {d} lines of code " ++
                "(type-returning functions are exempt)", .{max_function_lines}),
            .deep_nesting => std.fmt.comptimePrint("control flow nests at most {d} levels deep " ++
                "inside a function", .{max_nesting}),
            // Zen: resource allocation may fail; deallocation must succeed. Memory is a resource.
            .alloc_cleanup => "an allocation is followed by `defer` or `errdefer` cleanup before the " ++
                "next `try`",
            .fallible_deinit => "deinit cannot fail: it does not return an error union",
            // Zen: runtime crashes are better than bugs.
            .no_safety_off => "no @setRuntimeSafety(false)",
            // Zen: edge cases matter; compile errors are better than runtime crashes.
            .else_prong => "switches list their cases instead of `else =>`, so a new case is a " ++
                "compile error (switches on integers: lint-allow with the reason)",
            // Zen: reduce the amount one must remember.
            .test_header => "a file's tests all follow one header, a dashed line and `// Tests`",
        };
    }

    fn fromName(s: []const u8) ?Rule {
        inline for (std.meta.fields(Rule)) |f| {
            const r: Rule = @enumFromInt(f.value);
            if (std.mem.eql(u8, s, r.name())) return r;
        }
        return null;
    }
};

/// One rule violation at a position in a file.
pub const Finding = struct {
    /// 1-based.
    line: usize,
    /// 1-based, in bytes.
    column: usize,
    rule: Rule,
    message: []const u8,
    /// The offending phrase, for `history_comment`; empty otherwise.
    detail: []const u8 = "",
};

/// Phrases that mark a comment as history or unfinished work. Matched
/// case-insensitively, on word boundaries.
pub const history_phrases = [_][]const u8{
    "previously",   "used to be",  "no longer", "was changed", "we changed",
    "changed from", "old version", "old code",  "new code",    "mcmc",
    "plan.md",      "stage a",     "stage b",   "for now",     "hack",
    "todo",         "fixme",       "xxx",
};

/// Most `A.op(...)` calls (A = T.Algebra) one expression may nest before
/// `long-equation` asks for expr.eval.
pub const max_algebra_calls = 2;

/// Most lines of code (non-blank, non-comment) in one function body.
pub const max_function_lines = 60;

/// Deepest nesting of control-flow blocks (if, else, for, while, switch
/// prongs, catch/orelse blocks, labelled blocks) inside one function.
pub const max_nesting = 4;

/// Allocator methods that `alloc-cleanup` follows.
const alloc_methods = [_][]const u8{ "alloc", "alignedAlloc", "allocSentinel", "create", "dupe", "dupeZ" };

/// Functions whose conventional names say what they do.
const self_documenting_fns = [_][]const u8{ "init", "deinit", "lessThan", "format" };

/// Lint one Zig source file. Findings are appended to `out` in source order;
/// their `message` and `detail` point to static strings.
pub fn lintSource(gpa: std.mem.Allocator, source: [:0]const u8, out: *std.ArrayList(Finding)) !void {
    var tree = try Ast.parse(gpa, source, .zig);
    defer tree.deinit(gpa);

    var l: Linter = .{
        .gpa = gpa,
        .tree = &tree,
        .source = source,
        .tags = tree.tokens.items(.tag),
        .starts = tree.tokens.items(.start),
        .out = .empty,
        .allows = .empty,
        .tests = .empty,
        .bodies = .empty,
        .kinds = .empty,
    };
    defer l.out.deinit(gpa);
    defer l.allows.deinit(gpa);
    defer l.tests.deinit(gpa);
    defer l.bodies.deinit(gpa);
    defer l.kinds.deinit(gpa);

    try l.collectTestRanges();
    try l.collectFunctionBodies();
    try l.collectNumberKinds();
    try l.scanComments();
    try l.scanTokens();
    try l.checkFormat();
    try l.checkTestHeader();
    try l.checkFunctions();

    std.mem.sort(Finding, l.out.items, {}, struct {
        fn lessThan(_: void, a: Finding, b: Finding) bool {
            return a.line < b.line or (a.line == b.line and a.column < b.column);
        }
    }.lessThan);
    for (l.out.items) |f| {
        if (!l.allowed(f)) try out.append(gpa, f);
    }
}

/// What the linter can tell about a number from tokens alone.
const NumKind = enum { unknown, comptime_int, runtime_int, comptime_float, runtime_float };

/// std.math constants, which are comptime floats.
const math_float_constants = [_][]const u8{ "pi", "e", "tau", "phi", "sqrt2", "sqrt1_2", "ln2", "ln10", "log2e", "log10e", "two_sqrtpi" };

/// Builtins that return a runtime integer, a comptime integer, or a float.
const int_builtins = [_][]const u8{ "@intCast", "@intFromFloat", "@intFromEnum", "@intFromBool", "@intFromPtr", "@divTrunc", "@divFloor", "@divExact", "@mod", "@rem", "@truncate", "@popCount", "@clz", "@ctz" };
const comptime_int_builtins = [_][]const u8{ "@sizeOf", "@bitSizeOf", "@alignOf", "@offsetOf", "@bitOffsetOf" };
const float_builtins = [_][]const u8{ "@floatFromInt", "@floatCast", "@sqrt", "@sin", "@cos", "@tan", "@exp", "@exp2", "@log", "@log2", "@log10", "@floor", "@ceil", "@trunc", "@round" };

/// A `lint-allow` comment covers its own line, or, when it stands alone on
/// its line, the next one; `lint-allow-file` (line 0) covers every line.
const Allow = struct { line: usize, rule: Rule };
const TokenRange = struct { first: Ast.TokenIndex, last: Ast.TokenIndex };

/// A function body: its braces and the name token.
const Body = struct { lbrace: usize, rbrace: usize, name: usize, returns_type: bool };

const Linter = struct {
    gpa: std.mem.Allocator,
    tree: *const Ast,
    source: [:0]const u8,
    tags: []const std.zig.Token.Tag,
    starts: []const Ast.ByteOffset,
    out: std.ArrayList(Finding),
    allows: std.ArrayList(Allow),
    tests: std.ArrayList(TokenRange),
    bodies: std.ArrayList(Body),
    /// The numeric kind of each name declared in the file, where all its
    /// declarations agree (see `collectNumberKinds`).
    kinds: std.StringHashMapUnmanaged(NumKind),

    /// Test code: test blocks, and test helpers, which follow std.testing
    /// in being named `expect...`.
    fn collectTestRanges(l: *Linter) !void {
        for (l.tree.nodes.items(.tag), 0..) |tag, i| {
            if (tag != .test_decl and tag != .fn_decl) continue;
            const node: Ast.Node.Index = @enumFromInt(i);
            const first = l.tree.firstToken(node);
            if (tag == .fn_decl and !l.isTestHelper(first)) continue;
            try l.tests.append(l.gpa, .{ .first = first, .last = l.tree.lastToken(node) });
        }
    }

    fn isTestHelper(l: *const Linter, first: Ast.TokenIndex) bool {
        var t: usize = first;
        while (t + 1 < l.tags.len and l.tags[t] != .keyword_fn) : (t += 1) {}
        return l.tags[t + 1] == .identifier and std.mem.startsWith(u8, l.text(@intCast(t + 1)), "expect");
    }

    fn collectFunctionBodies(l: *Linter) !void {
        for (l.tree.nodes.items(.tag), 0..) |tag, i| {
            if (tag != .fn_decl) continue;
            const node: Ast.Node.Index = @enumFromInt(i);
            const body = l.tree.nodeData(node).node_and_node[1];
            const lbrace: usize = l.tree.firstToken(body);
            var name: usize = l.tree.firstToken(node);
            while (name < lbrace and l.tags[name] != .keyword_fn) name += 1;
            name += 1;
            try l.bodies.append(l.gpa, .{
                .lbrace = lbrace,
                .rbrace = l.tree.lastToken(body),
                .name = name,
                .returns_type = l.isIdent(lbrace - 1, "type"),
            });
        }
    }

    fn inTest(l: *const Linter, tok: Ast.TokenIndex) bool {
        for (l.tests.items) |r| {
            if (tok >= r.first and tok <= r.last) return true;
        }
        return false;
    }

    fn allowed(l: *const Linter, f: Finding) bool {
        for (l.allows.items) |a| {
            if (a.rule == f.rule and (a.line == f.line or a.line == 0)) return true;
        }
        return false;
    }

    fn text(l: *const Linter, tok: Ast.TokenIndex) []const u8 {
        return l.tree.tokenSlice(tok);
    }

    fn isIdent(l: *const Linter, tok: usize, s: []const u8) bool {
        return tok < l.tags.len and l.tags[tok] == .identifier and std.mem.eql(u8, l.text(@intCast(tok)), s);
    }

    fn report(l: *Linter, offset: usize, rule: Rule, message: []const u8, detail: []const u8) !void {
        const pos = lineColumn(l.source, offset);
        try l.out.append(l.gpa, .{ .line = pos.line, .column = pos.column, .rule = rule, .message = message, .detail = detail });
    }

    // ---- comments ----------------------------------------------------------

    /// Plain `//` comments are not tokens: find them in the gaps between
    /// tokens. Doc comments are tokens and are checked as they are.
    fn scanComments(l: *Linter) !void {
        var gap_start: usize = 0;
        for (l.tags, l.starts, 0..) |tag, start, i| {
            try l.scanGap(gap_start, start);
            const end = start + l.text(@intCast(i)).len;
            if (tag == .doc_comment or tag == .container_doc_comment) try l.checkComment(start, end);
            gap_start = end;
        }
        try l.scanGap(gap_start, l.source.len);
    }

    fn scanGap(l: *Linter, from: usize, to: usize) !void {
        var i = from;
        while (std.mem.indexOfPos(u8, l.source[0..to], i, "//")) |c| {
            const end = std.mem.indexOfScalarPos(u8, l.source[0..to], c, '\n') orelse to;
            try l.checkComment(c, end);
            i = end;
        }
    }

    fn checkComment(l: *Linter, start: usize, end: usize) !void {
        const body = l.source[start..end];
        if (std.mem.indexOf(u8, body, "lint-allow-file:")) |k| {
            var it = std.mem.tokenizeAny(u8, body[k + "lint-allow-file:".len ..], " ,\t");
            while (it.next()) |word| {
                const r = Rule.fromName(word) orelse break;
                try l.allows.append(l.gpa, .{ .line = 0, .rule = r });
            }
            return;
        }
        if (std.mem.indexOf(u8, body, "lint-allow:")) |k| {
            var it = std.mem.tokenizeAny(u8, body[k + "lint-allow:".len ..], " ,\t");
            const pos = lineColumn(l.source, start);
            const alone = std.mem.trim(u8, l.source[start + 1 - pos.column .. start], " \t").len == 0;
            const line = if (alone) pos.line + 1 else pos.line;
            while (it.next()) |word| {
                const r = Rule.fromName(word) orelse break;
                try l.allows.append(l.gpa, .{ .line = line, .rule = r });
            }
            return;
        }
        for (history_phrases) |phrase| {
            if (findWord(body, phrase)) |k| {
                try l.report(start + k, .history_comment, "comment describes history or unfinished work", phrase);
            }
        }
    }

    // ---- code --------------------------------------------------------------

    fn scanTokens(l: *Linter) !void {
        // End of the outermost algebra call being skipped by long-equation.
        var algebra_end: usize = 0;
        for (l.tags, 0..) |tag, i| {
            const tok: Ast.TokenIndex = @intCast(i);
            switch (tag) {
                .identifier => {
                    const s = l.text(tok);
                    if (i >= algebra_end and l.isAlgebraCall(i)) {
                        algebra_end = l.matchingParen(i + 3);
                        if (!l.inTest(tok) and l.countAlgebraCalls(i, algebra_end) > max_algebra_calls) {
                            try l.report(l.starts[i], .long_equation, "long T.Algebra expression: write it with expr.eval", "");
                        }
                    } else if (std.mem.eql(u8, s, "undefined")) {
                        try l.report(l.starts[i], .no_undefined, "initialise with a value (or use an optional)", "");
                    } else if (std.mem.eql(u8, s, "std") and l.isPath(i, &.{ "std", "debug", "print" }) and !l.inTest(tok)) {
                        try l.report(l.starts[i], .debug_print_outside_test, "std.debug.print outside a test", "");
                    }
                },
                .keyword_const, .keyword_var => {
                    try l.checkCarterName(i);
                    if (!l.inTest(tok)) try l.checkAllocCleanup(i);
                },
                .keyword_pub => try l.checkPubDoc(i),
                .keyword_catch => if (!l.inTest(tok)) try l.checkCatchUnreachable(i),
                .equal_equal, .bang_equal => if (!l.inTest(tok)) try l.checkFloatEquality(i),
                .asterisk, .slash, .plus, .minus, .percent => if (l.isBinaryOperator(i)) try l.checkIntFloat(i),
                .asterisk_equal, .slash_equal, .plus_equal, .minus_equal, .percent_equal => try l.checkIntFloat(i),
                .keyword_else => if (!l.inTest(tok) and i + 1 < l.tags.len and l.tags[i + 1] == .equal_angle_bracket_right) {
                    try l.report(l.starts[i], .else_prong, "`else =>` hides new cases: list them", "");
                },
                .builtin => if (std.mem.eql(u8, l.text(tok), "@setRuntimeSafety") and l.isIdent(i + 2, "false")) {
                    try l.report(l.starts[i], .no_safety_off, "runtime safety switched off", "");
                },
                else => {},
            }
        }
    }

    /// `catch unreachable` or `catch |e| unreachable`, unless the statement
    /// is evaluated at comptime.
    fn checkCatchUnreachable(l: *Linter, i: usize) !void {
        var j = i + 1;
        if (j < l.tags.len and l.tags[j] == .pipe) j += 3;
        if (j >= l.tags.len or l.tags[j] != .keyword_unreachable) return;
        var k = i;
        while (k > 0) : (k -= 1) {
            switch (l.tags[k - 1]) {
                .semicolon, .l_brace, .r_brace => break,
                .keyword_comptime => return,
                else => {},
            }
        }
        try l.report(l.starts[i], .catch_unreachable, "`catch unreachable` is undefined behaviour in ReleaseFast", "");
    }

    fn isFloatLiteral(l: *const Linter, tok: usize) bool {
        if (tok >= l.tags.len or l.tags[tok] != .number_literal) return false;
        const t = l.text(@intCast(tok));
        if (std.mem.startsWith(u8, t, "0x") or std.mem.startsWith(u8, t, "0b") or std.mem.startsWith(u8, t, "0o")) return false;
        return std.mem.indexOfAny(u8, t, ".eE") != null;
    }

    /// `x == 1.5`, `0.0 != y`, `x == -1e-3`; exact `0` is allowed.
    fn checkFloatEquality(l: *Linter, i: usize) !void {
        const rhs = if (i + 1 < l.tags.len and l.tags[i + 1] == .minus) i + 2 else i + 1;
        const literal = if (l.isFloatLiteral(rhs)) rhs else if (i > 0 and l.isFloatLiteral(i - 1)) i - 1 else return;
        const t = l.text(@intCast(literal));
        if (std.fmt.parseFloat(f64, t) catch 1 == 0) return;
        try l.report(l.starts[i], .float_equality, "exact comparison with a float literal", "");
    }

    // ---- int-float-arithmetic ----------------------------------------------

    /// Record the numeric kind of names from their declarations: `name: T`
    /// (parameters, typed locals and fields), `const name = <literal>;` or a
    /// constant expression of known comptime names and literals (`const
    /// two_pi = 2.0 * std.math.pi;`), and the captures of range loops
    /// (`for (0..n) |k|`). Other declarations and captures record the name as
    /// unknown, so a name declared with different kinds anywhere in the file
    /// is unknown.
    fn collectNumberKinds(l: *Linter) !void {
        for (l.tags, 0..) |tag, i| {
            switch (tag) {
                .identifier => if (i + 2 < l.tags.len and l.tags[i + 1] == .colon and l.tags[i + 2] == .identifier and
                    (i == 0 or l.tags[i - 1] != .period))
                {
                    try l.recordKind(i, typeKind(l.text(@intCast(i + 2))));
                },
                .keyword_const, .keyword_var => if (i + 4 < l.tags.len and l.tags[i + 1] == .identifier and l.tags[i + 2] == .equal) {
                    try l.recordKind(i + 1, if (tag == .keyword_const) l.constantKind(i + 3) else .unknown);
                },
                .keyword_for => try l.recordRangeCaptures(i),
                .r_paren => if (i + 1 < l.tags.len and l.tags[i + 1] == .pipe) {
                    const open = l.matchingOpenParen(i);
                    if (open == 0 or l.tags[open - 1] != .keyword_for) try l.recordCaptures(i + 2);
                },
                else => {},
            }
        }
    }

    /// The kind of the initializer starting at token s of a `const`, if it
    /// is a comptime integer or float expression ending the declaration.
    fn constantKind(l: *const Linter, s: usize) NumKind {
        const start = if (s < l.tags.len and l.tags[s] == .minus) s + 1 else s;
        const sum = l.sumStartingAt(start);
        if (sum.end + 1 >= l.tags.len or l.tags[sum.end + 1] != .semicolon) return .unknown;
        return switch (sum.kind) {
            .comptime_int, .comptime_float => sum.kind,
            .unknown, .runtime_int, .runtime_float => .unknown,
        };
    }

    /// Payload captures (`if (x) |v|`, `while (it.next()) |v|`) from token
    /// `k` to the closing `|`: unknown.
    fn recordCaptures(l: *Linter, k: usize) !void {
        var j = k;
        while (j < l.tags.len and l.tags[j] != .pipe) : (j += 1) {
            if (l.tags[j] == .identifier) try l.recordKind(j, .unknown);
        }
    }

    fn recordKind(l: *Linter, name_tok: usize, kind: NumKind) !void {
        const name = l.text(@intCast(name_tok));
        const entry = try l.kinds.getOrPut(l.gpa, name);
        if (!entry.found_existing) {
            entry.value_ptr.* = kind;
        } else if (entry.value_ptr.* != kind) {
            entry.value_ptr.* = .unknown;
        }
    }

    /// In `for (a, 0.., b) |x, k, y|`, the capture of each range is a usize.
    fn recordRangeCaptures(l: *Linter, i: usize) !void {
        if (i + 1 >= l.tags.len or l.tags[i + 1] != .l_paren) return;
        const close = l.matchingParen(i + 1);
        if (close + 1 >= l.tags.len or l.tags[close + 1] != .pipe) return;
        // Which arguments are ranges.
        var is_range: [16]bool = @splat(false);
        var arg: usize = 0;
        var depth: usize = 0;
        for (l.tags[i + 2 .. close]) |t| {
            switch (t) {
                .l_paren, .l_bracket, .l_brace => depth += 1,
                .r_paren, .r_bracket, .r_brace => depth -= 1,
                .comma => if (depth == 0) {
                    arg += 1;
                },
                .ellipsis2 => if (depth == 0 and arg < is_range.len) {
                    is_range[arg] = true;
                },
                else => {},
            }
        }
        // The captures, in the same order.
        var cap: usize = 0;
        var k = close + 2;
        while (k < l.tags.len and l.tags[k] != .pipe) : (k += 1) {
            switch (l.tags[k]) {
                .comma => cap += 1,
                .identifier => try l.recordKind(k, if (cap < is_range.len and is_range[cap]) .runtime_int else .unknown),
                else => {},
            }
        }
    }

    fn typeKind(t: []const u8) NumKind {
        if (std.mem.eql(u8, t, "comptime_int")) return .comptime_int;
        if (std.mem.eql(u8, t, "comptime_float")) return .comptime_float;
        if (std.mem.eql(u8, t, "usize") or std.mem.eql(u8, t, "isize") or std.mem.startsWith(u8, t, "c_")) {
            return if (std.mem.eql(u8, t, "c_longdouble")) .runtime_float else .runtime_int;
        }
        if (t.len >= 2 and (t[0] == 'u' or t[0] == 'i' or t[0] == 'f')) {
            for (t[1..]) |ch| {
                if (!std.ascii.isDigit(ch)) return .unknown;
            }
            return if (t[0] == 'f') .runtime_float else .runtime_int;
        }
        return .unknown;
    }

    fn literalKind(l: *const Linter, tok: usize) NumKind {
        return if (l.isFloatLiteral(tok)) .comptime_float else .comptime_int;
    }

    fn builtinKind(l: *const Linter, b: usize) NumKind {
        const name = l.text(@intCast(b));
        if (std.mem.eql(u8, name, "@as")) {
            if (b + 3 < l.tags.len and l.tags[b + 2] == .identifier and l.tags[b + 3] == .comma) {
                return typeKind(l.text(@intCast(b + 2)));
            }
            return .unknown;
        }
        for (int_builtins) |n| if (std.mem.eql(u8, name, n)) return .runtime_int;
        for (comptime_int_builtins) |n| if (std.mem.eql(u8, name, n)) return .comptime_int;
        for (float_builtins) |n| if (std.mem.eql(u8, name, n)) return .runtime_float;
        return .unknown;
    }

    /// The kind of the field chain ending at `e` (`x.len`, `std.math.pi`).
    fn chainKind(l: *const Linter, e: usize) NumKind {
        const name = l.text(@intCast(e));
        if (std.mem.eql(u8, name, "len")) return .runtime_int;
        if (e >= 4 and l.isPath(e - 4, &.{ "std", "math", name })) {
            for (math_float_constants) |c| if (std.mem.eql(u8, name, c)) return .comptime_float;
        }
        return .unknown;
    }

    fn nameKind(l: *const Linter, tok: usize) NumKind {
        return l.kinds.get(l.text(@intCast(tok))) orelse .unknown;
    }

    /// The kind of the operand that ends at token `e`.
    fn kindEndingAt(l: *const Linter, e: usize) NumKind {
        return switch (l.tags[e]) {
            .number_literal => l.literalKind(e),
            .identifier => if (e > 0 and l.tags[e - 1] == .period) l.chainKind(e) else l.nameKind(e),
            .r_paren => blk: {
                const open = l.matchingOpenParen(e);
                if (open == 0) break :blk .unknown;
                break :blk switch (l.tags[open - 1]) {
                    .builtin => l.builtinKind(open - 1),
                    .identifier, .r_paren, .r_bracket => .unknown,
                    else => l.groupKind(open, e),
                };
            },
            else => .unknown,
        };
    }

    /// The kind of the parenthesised expression from `open` to `close`,
    /// when it is a sum of products.
    fn groupKind(l: *const Linter, open: usize, close: usize) NumKind {
        const sum = l.sumStartingAt(open + 1);
        return if (sum.end + 1 == close) sum.kind else .unknown;
    }

    /// The kind and last token of the sum of products that starts at `s`.
    fn sumStartingAt(l: *const Linter, s: usize) struct { kind: NumKind, end: usize } {
        var p = l.productStartingAt(s);
        var kind = p.kind;
        while (p.end + 2 < l.tags.len and (l.tags[p.end + 1] == .plus or l.tags[p.end + 1] == .minus)) {
            p = l.productStartingAt(p.end + 2);
            kind = combine(kind, p.kind);
        }
        return .{ .kind = kind, .end = p.end };
    }

    /// The kind of the operand that starts at token `s`.
    fn kindStartingAt(l: *const Linter, s: usize) NumKind {
        if (s >= l.tags.len) return .unknown;
        switch (l.tags[s]) {
            .number_literal => return l.literalKind(s),
            .builtin => {
                if (s + 1 >= l.tags.len or l.tags[s + 1] != .l_paren) return .unknown;
                const close = l.matchingParen(s + 1);
                if (close + 1 < l.tags.len and (l.tags[close + 1] == .period or l.tags[close + 1] == .l_bracket)) return .unknown;
                return l.builtinKind(s);
            },
            .l_paren => {
                const close = l.matchingParen(s);
                if (close + 1 < l.tags.len) {
                    switch (l.tags[close + 1]) {
                        .l_paren, .l_bracket, .period_asterisk, .period => return .unknown,
                        else => {},
                    }
                }
                return l.groupKind(s, close);
            },
            .identifier => {
                var k = s;
                while (k + 2 < l.tags.len and l.tags[k + 1] == .period and l.tags[k + 2] == .identifier) k += 2;
                if (k + 1 < l.tags.len) {
                    switch (l.tags[k + 1]) {
                        .l_paren, .l_bracket, .period_asterisk, .period => return .unknown,
                        else => {},
                    }
                }
                return if (k == s) l.nameKind(s) else l.chainKind(k);
            },
            else => return .unknown,
        }
    }

    /// Index of the `(` matching the `)` at `close`.
    fn matchingOpenParen(l: *const Linter, close: usize) usize {
        var depth: usize = 0;
        var k = close;
        while (true) : (k -= 1) {
            switch (l.tags[k]) {
                .r_paren => depth += 1,
                .l_paren => {
                    depth -= 1;
                    if (depth == 0) return k;
                },
                else => {},
            }
            if (k == 0) return 0;
        }
    }

    /// Whether the operator at `i` is binary: an operand ends just before it.
    fn isBinaryOperator(l: *const Linter, i: usize) bool {
        if (i == 0) return false;
        return switch (l.tags[i - 1]) {
            .identifier, .number_literal, .r_paren, .r_bracket => true,
            else => false,
        };
    }

    /// The last token of the operand starting at `s`, including postfix
    /// field access, calls, indexing and dereference.
    fn operandEnd(l: *const Linter, s: usize) usize {
        var end = switch (l.tags[s]) {
            .number_literal, .identifier => s,
            .builtin => if (s + 1 < l.tags.len and l.tags[s + 1] == .l_paren) l.matchingParen(s + 1) else s,
            .l_paren => l.matchingParen(s),
            else => return s,
        };
        while (end + 1 < l.tags.len) {
            switch (l.tags[end + 1]) {
                .period => if (end + 2 < l.tags.len and l.tags[end + 2] == .identifier) {
                    end += 2;
                } else return end,
                .l_paren => end = l.matchingParen(end + 1),
                .l_bracket => end = l.matchingBracket(end + 1),
                .period_asterisk, .question_mark => end += 1,
                else => return end,
            }
        }
        return end;
    }

    /// The first token of the operand ending at `e`.
    fn operandStart(l: *const Linter, e: usize) usize {
        var k = e;
        while (true) {
            switch (l.tags[k]) {
                .identifier => if (k >= 2 and l.tags[k - 1] == .period and l.tags[k - 2] != .period) {
                    k -= 2;
                } else return k,
                .r_paren => {
                    const open = l.matchingOpenParen(k);
                    if (open == 0) return 0;
                    switch (l.tags[open - 1]) {
                        .builtin => return open - 1,
                        .identifier, .r_paren, .r_bracket => k = open - 1,
                        else => return open,
                    }
                },
                .r_bracket => k = l.matchingOpenBracket(k) -| 1,
                .period_asterisk, .question_mark => k -|= 1,
                else => return k,
            }
            if (k == 0) return 0;
        }
    }

    fn isMulOp(tag: std.zig.Token.Tag) bool {
        return tag == .asterisk or tag == .slash or tag == .percent;
    }

    /// The kind of the product (factors joined by `*`, `/`, `%`) that ends
    /// at token `e`.
    fn productKindEndingAt(l: *const Linter, e: usize) NumKind {
        var kind = l.kindEndingAt(e);
        var start = l.operandStart(e);
        while (start >= 2 and isMulOp(l.tags[start - 1]) and l.isBinaryOperator(start - 1)) {
            kind = combine(kind, l.kindEndingAt(start - 2));
            start = l.operandStart(start - 2);
        }
        return kind;
    }

    /// The kind and last token of the product that starts at token `s`.
    fn productStartingAt(l: *const Linter, s: usize) struct { kind: NumKind, end: usize } {
        if (s >= l.tags.len) return .{ .kind = .unknown, .end = s };
        var kind = l.kindStartingAt(s);
        var end = l.operandEnd(s);
        while (end + 2 < l.tags.len and isMulOp(l.tags[end + 1])) {
            const next = if (l.tags[end + 2] == .minus) end + 3 else end + 2;
            if (next >= l.tags.len) break;
            kind = combine(kind, l.kindStartingAt(next));
            end = l.operandEnd(next);
        }
        return .{ .kind = kind, .end = end };
    }

    fn isFloatKind(k: NumKind) bool {
        return k == .comptime_float or k == .runtime_float;
    }

    /// The kind of `a op b` for an arithmetic `op`. With one side unknown,
    /// a float or runtime-integer other side decides it (any other result
    /// would itself be a compile error); a comptime integer does not.
    fn combine(a: NumKind, b: NumKind) NumKind {
        if (a == .unknown or b == .unknown) {
            const known = if (a == .unknown) b else a;
            return switch (known) {
                .comptime_float, .runtime_float => .runtime_float,
                .runtime_int => .runtime_int,
                .comptime_int, .unknown => .unknown,
            };
        }
        if (isFloatKind(a) or isFloatKind(b)) {
            const comptime_only = a != .runtime_float and b != .runtime_float and a != .runtime_int and b != .runtime_int;
            return if (comptime_only) .comptime_float else .runtime_float;
        }
        return if (a == .runtime_int or b == .runtime_int) .runtime_int else .comptime_int;
    }

    /// The operands of the arithmetic operator at `i`, by precedence.
    fn operandKinds(l: *const Linter, i: usize) [2]NumKind {
        const rs = if (i + 1 < l.tags.len and l.tags[i + 1] == .minus) i + 2 else i + 1;
        switch (l.tags[i]) {
            .asterisk, .slash, .percent => return .{ l.productKindEndingAt(i - 1), l.kindStartingAt(rs) },
            .plus, .minus => return .{ l.productKindEndingAt(i - 1), l.productStartingAt(rs).kind },
            else => {
                // Compound assignment: the right side only when it is one
                // product that ends the expression.
                const right = l.productStartingAt(rs);
                const ends = right.end + 1 < l.tags.len and switch (l.tags[right.end + 1]) {
                    .semicolon, .comma, .r_paren, .r_brace => true,
                    else => false,
                };
                return .{ l.kindEndingAt(i - 1), if (ends) right.kind else .unknown };
            },
        }
    }

    /// `10.0 * x.len`, `n / 2.0` with `n: usize`, `2.0 * std.math.pi / m`
    /// with `const m = 64;`, `acc += k` with `acc: f64` and `k` a range index.
    fn checkIntFloat(l: *Linter, i: usize) !void {
        const k = l.operandKinds(i);
        const division = switch (l.tags[i]) {
            .slash, .percent, .slash_equal, .percent_equal => true,
            else => false,
        };
        const runtime_mix = (k[0] == .runtime_int and isFloatKind(k[1])) or (k[1] == .runtime_int and isFloatKind(k[0]));
        const comptime_div = division and ((k[0] == .comptime_float and k[1] == .comptime_int) or
            (k[0] == .comptime_int and k[1] == .comptime_float));
        if (runtime_mix) {
            try l.report(l.starts[i], .int_float_arithmetic, "integer and float in one operation: convert with @floatFromInt or @as(f64, ...)", "");
        } else if (comptime_div) {
            try l.report(l.starts[i], .int_float_arithmetic, "comptime float divided by an integer constant: Zig rejects a non-zero remainder; write the constant as a float", "");
        }
    }

    /// `const x = try a.alloc(...);` must be followed by a `defer` or
    /// `errdefer` that names x before the next `try`, the end of the block,
    /// or a `return`. Only a `try` and an allocation outside any brackets of
    /// the initializer count, so a container whose methods allocate is not
    /// such a declaration.
    fn checkAllocCleanup(l: *Linter, i: usize) !void {
        if (i + 2 >= l.tags.len or l.tags[i + 1] != .identifier) return;
        const name = l.text(@intCast(i + 1));
        // The statement: tokens up to the `;` at depth 0.
        var end = i;
        var depth: isize = 0;
        var has_try = false;
        var allocates = false;
        while (end < l.tags.len) : (end += 1) {
            switch (l.tags[end]) {
                .l_paren, .l_brace, .l_bracket => depth += 1,
                .r_paren, .r_brace, .r_bracket => depth -= 1,
                .semicolon => if (depth == 0) break,
                .keyword_try => has_try = has_try or depth == 0,
                .period => if (depth == 0 and end + 2 < l.tags.len and l.tags[end + 1] == .identifier and l.tags[end + 2] == .l_paren) {
                    for (alloc_methods) |m| {
                        if (std.mem.eql(u8, l.text(@intCast(end + 1)), m)) allocates = true;
                    }
                },
                else => {},
            }
            if (depth < 0) return;
        }
        if (!has_try or !allocates) return;
        // What follows, in the same block.
        depth = 0;
        var k = end + 1;
        while (k < l.tags.len) : (k += 1) {
            switch (l.tags[k]) {
                .l_brace => depth += 1,
                .r_brace => {
                    depth -= 1;
                    if (depth < 0) return;
                },
                .keyword_return => if (depth == 0) return,
                .keyword_defer, .keyword_errdefer => if (l.statementNames(k, name)) return,
                .keyword_try => break,
                else => {},
            }
        }
        try l.report(l.starts[i + 1], .alloc_cleanup, "allocation without defer/errdefer cleanup before the next `try`", "");
    }

    /// Whether the defer/errdefer statement at `k` mentions `name`.
    fn statementNames(l: *const Linter, k: usize, name: []const u8) bool {
        var depth: isize = 0;
        var j = k + 1;
        while (j < l.tags.len) : (j += 1) {
            switch (l.tags[j]) {
                .l_paren, .l_brace, .l_bracket => depth += 1,
                .r_paren, .r_brace, .r_bracket => {
                    depth -= 1;
                    if (depth < 0) return false;
                    if (depth == 0 and l.tags[j] == .r_brace) return false;
                },
                .semicolon => if (depth == 0) return false,
                .identifier => if (std.mem.eql(u8, l.text(@intCast(j)), name)) return true,
                else => {},
            }
        }
        return false;
    }

    // ---- whole-file and per-function checks ---------------------------------

    fn checkFormat(l: *Linter) !void {
        if (l.tree.errors.len > 0) return;
        const rendered = try l.tree.renderAlloc(l.gpa);
        defer l.gpa.free(rendered);
        if (std.mem.eql(u8, rendered, l.source)) return;
        const n = @min(rendered.len, l.source.len);
        const diff = std.mem.indexOfDiff(u8, rendered[0..n], l.source[0..n]) orelse n;
        const line_start = if (std.mem.lastIndexOfScalar(u8, l.source[0..diff], '\n')) |k| k + 1 else 0;
        try l.report(line_start, .fmt, "not formatted: run zig fmt", "");
    }

    /// The header is a line of 10 or more dashes after `// `, then `// Tests`.
    fn testHeaderOffset(l: *const Linter) ?usize {
        var lines = std.mem.splitScalar(u8, l.source, '\n');
        var prev_dashes = false;
        while (lines.next()) |line| {
            const trimmed = std.mem.trimRight(u8, line, " \r");
            if (prev_dashes and std.mem.eql(u8, trimmed, "// Tests")) {
                return @intFromPtr(line.ptr) - @intFromPtr(l.source.ptr);
            }
            prev_dashes = std.mem.startsWith(u8, trimmed, "// ----------") and
                std.mem.trim(u8, trimmed[3..], "-").len == 0;
        }
        return null;
    }

    fn checkTestHeader(l: *Linter) !void {
        const header = l.testHeaderOffset();
        for (l.tree.rootDecls()) |decl| {
            if (l.tree.nodeTag(decl) != .test_decl) continue;
            const start = l.starts[l.tree.firstToken(decl)];
            if (header) |h| {
                if (start > h) continue;
                try l.report(start, .test_header, "test above the `// Tests` header: move it below", "");
            } else {
                try l.report(start, .test_header, "tests without a `// Tests` header", "");
            }
            return;
        }
    }

    fn checkFunctions(l: *Linter) !void {
        for (l.bodies.items) |b| {
            if (l.inTest(@intCast(b.lbrace))) continue;
            if (std.mem.eql(u8, l.text(@intCast(b.name)), "deinit")) {
                for (b.name..b.lbrace) |k| {
                    if (l.tags[k] == .bang) {
                        try l.report(l.starts[b.name], .fallible_deinit, "deinit returns an error union", "");
                        break;
                    }
                }
            }
            if (b.returns_type) continue;
            if (l.codeLines(b.lbrace, b.rbrace) > max_function_lines) {
                try l.report(l.starts[b.name], .long_function, "function longer than the limit: split it", "");
            }
            try l.checkNesting(b);
        }
    }

    /// Distinct source lines holding code tokens between two tokens,
    /// leaving out nested function bodies (checked on their own).
    fn codeLines(l: *const Linter, from: usize, to: usize) usize {
        var n: usize = 0;
        var last_line: usize = 0;
        var k = from;
        while (k <= to) : (k += 1) {
            if (k != from and l.tags[k] == .l_brace) {
                if (l.bodyAt(k)) |inner| {
                    k = inner.rbrace;
                    continue;
                }
            }
            if (l.tags[k] == .doc_comment) continue;
            const line = lineColumn(l.source, l.starts[k]).line;
            if (line != last_line) n += 1;
            last_line = line;
        }
        return n;
    }

    /// Control-flow blocks open with `{` after `)` (if, while, for, but not
    /// switch), a capture `|x|`, `else`, `=>`, a label `:`, `catch` or
    /// `orelse`. Nested function bodies are checked on their own.
    fn checkNesting(l: *Linter, b: Body) !void {
        var stack: std.ArrayList(bool) = .empty;
        defer stack.deinit(l.gpa);
        var depth: usize = 0;
        var k = b.lbrace + 1;
        while (k < b.rbrace) : (k += 1) {
            switch (l.tags[k]) {
                .l_brace => {
                    // Skip nested function bodies.
                    if (l.bodyAt(k)) |inner| {
                        k = inner.rbrace;
                        continue;
                    }
                    const control = l.isControlBrace(k);
                    try stack.append(l.gpa, control);
                    if (control) {
                        depth += 1;
                        if (depth > max_nesting) {
                            try l.report(l.starts[k], .deep_nesting, "control flow nested too deeply: extract a function", "");
                            return;
                        }
                    }
                },
                .r_brace => if (stack.pop()) |control| {
                    if (control) depth -= 1;
                },
                else => {},
            }
        }
    }

    fn bodyAt(l: *const Linter, lbrace: usize) ?Body {
        for (l.bodies.items) |b| {
            if (b.lbrace == lbrace) return b;
        }
        return null;
    }

    fn isControlBrace(l: *const Linter, k: usize) bool {
        if (k == 0) return false;
        return switch (l.tags[k - 1]) {
            .pipe, .keyword_else, .equal_angle_bracket_right, .colon, .keyword_catch, .keyword_orelse => true,
            .r_paren => !l.isSwitchParen(k - 1),
            else => false,
        };
    }

    /// Whether the `)` at `r` closes `switch (...)`.
    fn isSwitchParen(l: *const Linter, r: usize) bool {
        var depth: usize = 0;
        var k = r;
        while (true) : (k -= 1) {
            switch (l.tags[k]) {
                .r_paren => depth += 1,
                .l_paren => {
                    depth -= 1;
                    if (depth == 0) return k > 0 and l.tags[k - 1] == .keyword_switch;
                },
                else => {},
            }
            if (k == 0) return false;
        }
    }

    /// `A.op(` at token `i`.
    fn isAlgebraCall(l: *const Linter, i: usize) bool {
        return l.isIdent(i, "A") and i + 3 < l.tags.len and l.tags[i + 1] == .period and
            l.tags[i + 2] == .identifier and l.tags[i + 3] == .l_paren;
    }

    /// Index of the `)` closing the `(` at `open` (or the last token).
    fn matchingParen(l: *const Linter, open: usize) usize {
        var depth: usize = 0;
        for (l.tags[open..], open..) |tag, k| {
            switch (tag) {
                .l_paren => depth += 1,
                .r_paren => {
                    depth -= 1;
                    if (depth == 0) return k;
                },
                else => {},
            }
        }
        return l.tags.len - 1;
    }

    /// Index of the `]` closing the `[` at `open` (or the last token).
    fn matchingBracket(l: *const Linter, open: usize) usize {
        var depth: usize = 0;
        for (l.tags[open..], open..) |tag, k| {
            switch (tag) {
                .l_bracket => depth += 1,
                .r_bracket => {
                    depth -= 1;
                    if (depth == 0) return k;
                },
                else => {},
            }
        }
        return l.tags.len - 1;
    }

    /// Index of the `[` matching the `]` at `close` (or 0).
    fn matchingOpenBracket(l: *const Linter, close: usize) usize {
        var depth: usize = 0;
        var k = close;
        while (true) : (k -= 1) {
            switch (l.tags[k]) {
                .r_bracket => depth += 1,
                .l_bracket => {
                    depth -= 1;
                    if (depth == 0) return k;
                },
                else => {},
            }
            if (k == 0) return 0;
        }
    }

    fn countAlgebraCalls(l: *const Linter, from: usize, to: usize) usize {
        var n: usize = 0;
        for (from..to + 1) |k| {
            if (l.isAlgebraCall(k)) n += 1;
        }
        return n;
    }

    /// Whether the tokens from `i` are the identifiers `path` joined by dots.
    fn isPath(l: *const Linter, i: usize, path: []const []const u8) bool {
        for (path, 0..) |part, k| {
            if (!l.isIdent(i + 2 * k, part)) return false;
            if (k + 1 < path.len and (i + 2 * k + 1 >= l.tags.len or l.tags[i + 2 * k + 1] != .period)) return false;
        }
        return true;
    }

    /// `const NAME = a.b.geod.eta;` (optionally `.x`) must use NAME = carter.
    fn checkCarterName(l: *Linter, i: usize) !void {
        if (i + 3 >= l.tags.len or l.tags[i + 1] != .identifier or l.tags[i + 2] != .equal) return;
        // The initialiser must be a plain field chain ending in geod.eta[.x].
        var parts: [16][]const u8 = @splat("");
        var n: usize = 0;
        var j = i + 3;
        while (j < l.tags.len and n < parts.len) : (j += 2) {
            if (l.tags[j] != .identifier) return;
            parts[n] = l.text(@intCast(j));
            n += 1;
            if (j + 1 >= l.tags.len) return;
            if (l.tags[j + 1] == .semicolon) break;
            if (l.tags[j + 1] != .period) return;
        } else return;
        var end = n;
        if (end >= 1 and std.mem.eql(u8, parts[end - 1], "x")) end -= 1;
        if (end < 2 or !std.mem.eql(u8, parts[end - 1], "eta") or !std.mem.eql(u8, parts[end - 2], "geod")) return;
        if (!std.mem.eql(u8, l.text(@intCast(i + 1)), "carter")) {
            try l.report(l.starts[i + 1], .carter_name, "geod.eta is the reduced Carter constant: name it `carter`", "");
        }
    }

    fn checkPubDoc(l: *Linter, i: usize) !void {
        if (l.inTest(@intCast(i))) return;
        if (i > 0 and l.tags[i - 1] == .doc_comment) return;
        if (l.isReexport(i + 1)) return;
        if (i + 2 < l.tags.len and l.tags[i + 1] == .keyword_fn and l.tags[i + 2] == .identifier) {
            for (self_documenting_fns) |f| {
                if (std.mem.eql(u8, l.text(@intCast(i + 2)), f)) return;
            }
        }
        try l.report(l.starts[i], .pub_doc, "public declaration without a /// doc comment", "");
    }

    /// `const X = @import(...);` or `const X = a.b.c;`.
    fn isReexport(l: *const Linter, i: usize) bool {
        if (i + 3 >= l.tags.len or l.tags[i] != .keyword_const or l.tags[i + 1] != .identifier or l.tags[i + 2] != .equal) return false;
        const j = i + 3;
        if (l.tags[j] == .builtin and std.mem.eql(u8, l.text(@intCast(j)), "@import")) return true;
        var k = j;
        while (k + 1 < l.tags.len and l.tags[k] == .identifier) : (k += 2) {
            if (l.tags[k + 1] == .semicolon) return true;
            if (l.tags[k + 1] != .period) return false;
        }
        return false;
    }
};

/// Index of `phrase` in `text`, case-insensitive, not inside a longer word.
fn findWord(text: []const u8, phrase: []const u8) ?usize {
    if (text.len < phrase.len) return null;
    var i: usize = 0;
    while (i + phrase.len <= text.len) : (i += 1) {
        if (!std.ascii.eqlIgnoreCase(text[i..][0..phrase.len], phrase)) continue;
        const before_ok = i == 0 or !std.ascii.isAlphanumeric(text[i - 1]);
        const after = i + phrase.len;
        const after_ok = after == text.len or !std.ascii.isAlphanumeric(text[after]);
        if (before_ok and after_ok) return i;
    }
    return null;
}

fn lineColumn(source: []const u8, offset: usize) struct { line: usize, column: usize } {
    const line = std.mem.count(u8, source[0..offset], "\n") + 1;
    const line_start = if (std.mem.lastIndexOfScalar(u8, source[0..offset], '\n')) |k| k + 1 else 0;
    return .{ .line = line, .column = offset - line_start + 1 };
}

// ---- command line -----------------------------------------------------------

/// Lint the files and directories given on the command line (default
/// src), print the findings, and exit with status 1 if there are any.
pub fn main() !void {
    var gpa_state: std.heap.DebugAllocator(.{}) = .init;
    defer _ = gpa_state.deinit();
    const gpa = gpa_state.allocator();

    var out_buf: [4096]u8 = @splat(0);
    var stdout = std.fs.File.stdout().writer(&out_buf);
    const w = &stdout.interface;

    const args = try std.process.argsAlloc(gpa);
    defer std.process.argsFree(gpa, args);

    var paths: std.ArrayList([]const u8) = .empty;
    defer paths.deinit(gpa);
    for (args[1..]) |a| {
        if (std.mem.eql(u8, a, "--help") or std.mem.eql(u8, a, "-h")) {
            try w.writeAll("usage: lint [FILE|DIR ...]   (default: src)\n\nrules:\n");
            inline for (std.meta.fields(Rule)) |f| {
                const r: Rule = @enumFromInt(f.value);
                try w.print("  {s:<26} {s}\n", .{ r.name(), r.description() });
            }
            try w.writeAll("\nSuppress one finding with `// lint-allow: <rule>` at the end of its line or on the line above,\n" ++
                "or a rule for a whole file with `// lint-allow-file: <rule> <reason>`.\n");
            try w.flush();
            return;
        }
        try paths.append(gpa, a);
    }
    if (paths.items.len == 0) try paths.append(gpa, "src");

    var files: std.ArrayList([]u8) = .empty;
    defer {
        for (files.items) |f| gpa.free(f);
        files.deinit(gpa);
    }
    for (paths.items) |p| try collectFiles(gpa, p, &files);
    std.mem.sort([]u8, files.items, {}, struct {
        fn lessThan(_: void, a: []u8, b: []u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.lessThan);

    var total: usize = 0;
    var findings: std.ArrayList(Finding) = .empty;
    defer findings.deinit(gpa);
    for (files.items) |path| {
        const source = try std.fs.cwd().readFileAllocOptions(gpa, path, 1 << 26, null, .of(u8), 0);
        defer gpa.free(source);
        findings.clearRetainingCapacity();
        try lintSource(gpa, source, &findings);
        for (findings.items) |f| {
            try w.print("{s}:{d}:{d}: {s}: {s}", .{ path, f.line, f.column, f.rule.name(), f.message });
            if (f.detail.len > 0) try w.print(" ('{s}')", .{f.detail});
            try w.writeAll("\n");
        }
        total += findings.items.len;
    }
    try w.print("{d} finding{s} in {d} file{s}\n", .{ total, if (total == 1) "" else "s", files.items.len, if (files.items.len == 1) "" else "s" });
    try w.flush();
    if (total > 0) std.process.exit(1);
}

fn collectFiles(gpa: std.mem.Allocator, path: []const u8, files: *std.ArrayList([]u8)) !void {
    const cwd = std.fs.cwd();
    const stat = try cwd.statFile(path);
    if (stat.kind != .directory) {
        try files.append(gpa, try gpa.dupe(u8, path));
        return;
    }
    var dir = try cwd.openDir(path, .{ .iterate = true });
    defer dir.close();
    var walker = try dir.walk(gpa);
    defer walker.deinit();
    while (try walker.next()) |entry| {
        if (entry.kind != .file or !std.mem.endsWith(u8, entry.basename, ".zig")) continue;
        if (std.mem.indexOf(u8, entry.path, ".zig-cache") != null) continue;
        try files.append(gpa, try std.fs.path.join(gpa, &.{ path, entry.path }));
    }
}

// ---------------------------------------------------------------------------
// Tests

const testing = std.testing;

fn expectRules(source: [:0]const u8, expected: []const Rule) !void {
    var found: std.ArrayList(Finding) = .empty;
    defer found.deinit(testing.allocator);
    try lintSource(testing.allocator, source, &found);
    var got: std.ArrayList(Rule) = .empty;
    defer got.deinit(testing.allocator);
    // Snippets are not zig fmt output and have no test header, unless the
    // test is about those rules.
    for (found.items) |f| {
        const whole_file = f.rule == .fmt or f.rule == .test_header;
        if (!whole_file or std.mem.indexOfScalar(Rule, expected, f.rule) != null) try got.append(testing.allocator, f.rule);
    }
    try testing.expectEqualSlices(Rule, expected, got.items);
}

test "undefined is flagged in code but not in comments or strings" {
    try expectRules(
        \\fn f() void {
        \\    var x: [4]f64 = undefined; // undefined here is fine
        \\    _ = "undefined";
        \\    _ = &x;
        \\}
    , &.{.no_undefined});
}

test "std.debug.print is allowed only in tests" {
    try expectRules(
        \\const std = @import("std");
        \\fn f() void {
        \\    std.debug.print("x\n", .{});
        \\}
        \\test "t" {
        \\    std.debug.print("y\n", .{});
        \\}
        \\fn expectClose() void {
        \\    std.debug.print("z\n", .{});
        \\}
    , &.{.debug_print_outside_test});
}

test "a local copy of geod.eta must be called carter" {
    try expectRules(
        \\fn f(ray: anytype) void {
        \\    const eta = ray.geod.eta;
        \\    const carter = ray.geod.eta;
        \\    const q = ray.geod.eta.x;
        \\    const torque = p.eta;
        \\    _ = .{ eta, carter, q, torque };
        \\}
    , &.{ .carter_name, .carter_name });
}

test "history phrases in comments, on word boundaries" {
    try expectRules(
        \\// This used to be computed twice.
        \\/// Exact for polynomials (no TODO).
        \\// The kernel is constant inside a mode; todos is not a phrase.
        \\const x = 1; // was changed in review
    , &.{ .history_comment, .history_comment, .history_comment });
}

test "public declarations need doc comments, re-exports do not" {
    try expectRules(
        \\pub const a = @import("a.zig");
        \\pub const B = a.B;
        \\/// Documented.
        \\pub fn f() void {}
        \\pub fn g() void {}
        \\pub fn init() void {}
    , &.{.pub_doc});
}

test "long T.Algebra expressions, outside tests" {
    try expectRules(
        \\fn f(x: T, y: T) T {
        \\    const a = A.add(x, A.mult(x, y));
        \\    const b = A.add(A.div(x, y), A.mult(.promote(2), A.sqrt(y)));
        \\    const c = A.sub(A.add(x, y), A.add(
        \\        x,
        \\        y,
        \\    )).neg();
        \\    return A.add(a, A.add(b, c));
        \\}
        \\test "t" {
        \\    _ = A.add(x, A.mult(x, A.sqrt(y)));
        \\}
    , &.{ .long_equation, .long_equation });
}

test "fmt: unformatted files" {
    try expectRules("const x  = 1;\n", &.{.fmt});
    try expectRules("const x = 1;\n", &.{});
}

test "catch unreachable, except at comptime" {
    try expectRules(
        \\fn f() void {
        \\    g() catch unreachable;
        \\    g() catch |e| unreachable;
        \\    const n = comptime std.fmt.parseInt(u8, "1", 10) catch unreachable;
        \\    g() catch |err| switch (err) {};
        \\    _ = n;
        \\}
    , &.{ .catch_unreachable, .catch_unreachable });
}

test "float equality against literals; exact zero is allowed" {
    try expectRules(
        \\fn f(x: f64, y: f64) bool {
        \\    return x == 1.5 or 2e3 != y or x == -0.25 or x == 0 or x == 0.0 or y == 3;
        \\}
    , &.{ .float_equality, .float_equality, .float_equality });
}

test "integers and floats in one operation" {
    try expectRules(
        \\fn f(s: []const f64, n: usize, x: f64) f64 {
        \\    const m = 64;
        \\    var acc: f64 = 0;
        \\    acc += 10.0 * s.len;
        \\    acc += 2.0 * std.math.pi / m;
        \\    acc += x / n;
        \\    for (s, 0..) |v, k| acc += v * 1.5 + k;
        \\    acc += @intCast(n) * 0.5;
        \\    return acc;
        \\}
    , &.{ .int_float_arithmetic, .int_float_arithmetic, .int_float_arithmetic, .int_float_arithmetic, .int_float_arithmetic });
}

test "constant expressions and parentheses carry their kinds" {
    try expectRules(
        \\const two_pi = 2.0 * std.math.pi;
        \\const factor = 2;
        \\fn f(x: f64, n: usize) f64 {
        \\    const m = 16;
        \\    const a = two_pi * 3 / (factor * m);
        \\    const b = (x + 1.0) * (n - 1);
        \\    const c = two_pi * 3 / @as(f64, factor * m) + (x + 2) / (factor + m);
        \\    return a + b + c;
        \\}
    , &.{ .int_float_arithmetic, .int_float_arithmetic });
}

test "conversions, comptime products and unknown operands pass" {
    try expectRules(
        \\fn f(s: []const f64, n: usize, x: f64, p: *const f64) f64 {
        \\    const m = 64;
        \\    const nf: f64 = @floatFromInt(n);
        \\    var acc: f64 = 2.0 * m + x / 2 + p.* * 2.0 + x * 2.0 / m;
        \\    acc += 2.0 * std.math.pi / @as(f64, m) + nf * 0.5 + s[0] * 1.5;
        \\    acc += @as(f64, @floatFromInt(s.len)) * 0.5 + x * std.math.pi / 2.0;
        \\    for (s) |v| acc += v * 1.5;
        \\    return acc;
        \\}
    , &.{});
}

test "allocations need cleanup before the next try" {
    try expectRules(
        \\fn f(a: Allocator) !Thing {
        \\    const good = try a.alloc(f64, 4);
        \\    defer a.free(good);
        \\    const owned = try a.alloc(f64, 4);
        \\    errdefer a.free(owned);
        \\    const leaky = try a.alloc(f64, 4);
        \\    try g();
        \\    const last = try a.dupe(u8, "x");
        \\    return .{ owned, leaky, last };
        \\}
        \\const Table = struct {
        \\    tab: []f64,
        \\    fn init(a: Allocator) !Table {
        \\        const tab = try a.alloc(f64, 4);
        \\        return .{ .tab = tab };
        \\    }
        \\};
    , &.{.alloc_cleanup});
}

test "deinit cannot fail" {
    try expectRules(
        \\fn deinit(self: S) !void {
        \\    _ = self;
        \\}
        \\fn close(self: S) !void {
        \\    _ = self;
        \\}
    , &.{.fallible_deinit});
}

test "runtime safety stays on" {
    try expectRules(
        \\fn f() void {
        \\    @setRuntimeSafety(false);
        \\    @setRuntimeSafety(true);
        \\}
    , &.{.no_safety_off});
}

test "else prongs hide new cases" {
    try expectRules(
        \\fn f(k: Kind) u8 {
        \\    return switch (k) {
        \\        .a => 1,
        \\        else => 2,
        \\    };
        \\}
    , &.{.else_prong});
}

test "deep nesting counts control blocks, not literals or switch bodies" {
    try expectRules(
        \\fn f(xs: []u8) void {
        \\    for (xs) |x| {
        \\        if (x > 0) {
        \\            while (true) {
        \\                switch (x) {
        \\                    1 => {
        \\                        const s = .{ .a = 1 };
        \\                        _ = s;
        \\                    },
        \\                    2 => {
        \\                        if (x == 2) {
        \\                            return;
        \\                        }
        \\                    },
        \\                }
        \\            }
        \\        }
        \\    }
        \\}
    , &.{.deep_nesting});
}

test "long functions; type-returning functions are exempt" {
    const body = "    x += 1;\n" ** (max_function_lines + 1);
    try expectRules("fn f() void {\n    var x: u8 = 0;\n" ++ body ++ "}\n", &.{.long_function});
    try expectRules("fn F() type {\n    var x: u8 = 0;\n" ++ body ++ "    return struct {};\n}\n", &.{});
    // A local struct's methods are separate functions.
    try expectRules("fn f() void {\n    const S = struct {\n        fn g() void {\n            var x: u8 = 0;\n" ++ body ++ "        }\n    };\n    _ = S;\n}\n", &.{.long_function});
}

test "lint-allow suppresses one rule on its line or the next" {
    try expectRules(
        \\fn f() void {
        \\    // lint-allow: no-undefined (filled by the next call)
        \\    var a: [2]f64 = undefined;
        \\    var b: [2]f64 = undefined; // lint-allow: no-undefined
        \\    var c: [2]f64 = undefined; // lint-allow: pub-doc
        \\    _ = .{ &a, &b, &c };
        \\}
    , &.{.no_undefined});
}

test "tests follow the header" {
    const header = "// " ++ "-" ** 75 ++ "\n// Tests\n\n";
    try expectRules("fn f() void {}\n\n" ++ header ++ "test \"a\" {}\n", &.{});
    try expectRules("fn f() void {}\n\ntest \"a\" {}\n", &.{.test_header});
    try expectRules("test \"a\" {}\n\n" ++ header ++ "test \"b\" {}\n", &.{.test_header});
    try expectRules("fn f() void {}\n", &.{});
}

test "lint-allow-file covers the whole file" {
    try expectRules(
        \\// lint-allow-file: no-undefined buffers filled by the next call
        \\fn f() void {
        \\    var a: [2]f64 = undefined;
        \\    var b: [2]f64 = undefined;
        \\    _ = .{ &a, &b };
        \\}
    , &.{});
}

test "findWord respects word boundaries and case" {
    try testing.expectEqual(@as(?usize, 3), findWord("// TODO: x", "todo"));
    try testing.expectEqual(@as(?usize, null), findWord("// todos", "todo"));
    try testing.expectEqual(@as(?usize, null), findWord("// shack", "hack"));
}
