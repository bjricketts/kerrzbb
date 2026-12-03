//! kerrzbb's style linter: the conventions in src/root.zig that neither the
//! compiler nor `zig fmt` checks.
//!
//!     zig build lint                  lint src/
//!     zig build lint -- FILE|DIR ...  lint the given files and directories
//!     zig build lint -- --help        list the rules
//!
//! Findings print as `path:line:column: rule: message`; the exit status is
//! 1 if there were any. To accept one finding, end its line with
//! `// lint-allow: <rule>`, or put that comment on the line above; give
//! the reason after the rule name.
//!
//! The linter works on the token stream and syntax tree from std.zig.Ast,
//! so strings and comments are never mistaken for code. It has no type
//! information: rules look at names and shapes of code only.

const std = @import("std");
const Ast = std.zig.Ast;

pub const Rule = enum {
    no_undefined,
    debug_print_outside_test,
    carter_name,
    history_comment,
    pub_doc,
    long_equation,

    pub fn name(r: Rule) []const u8 {
        return switch (r) {
            .no_undefined => "no-undefined",
            .debug_print_outside_test => "debug-print-outside-test",
            .carter_name => "carter-name",
            .history_comment => "history-comment",
            .pub_doc => "pub-doc",
            .long_equation => "long-equation",
        };
    }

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
    };
    defer l.out.deinit(gpa);
    defer l.allows.deinit(gpa);
    defer l.tests.deinit(gpa);

    try l.collectTestRanges();
    try l.scanComments();
    try l.scanTokens();

    std.mem.sort(Finding, l.out.items, {}, struct {
        fn lessThan(_: void, a: Finding, b: Finding) bool {
            return a.line < b.line or (a.line == b.line and a.column < b.column);
        }
    }.lessThan);
    for (l.out.items) |f| {
        if (!l.allowed(f)) try out.append(gpa, f);
    }
}

/// A `lint-allow` comment covers its own line, or, when it stands alone on
/// its line, the next one.
const Allow = struct { line: usize, rule: Rule };
const TokenRange = struct { first: Ast.TokenIndex, last: Ast.TokenIndex };

const Linter = struct {
    gpa: std.mem.Allocator,
    tree: *const Ast,
    source: [:0]const u8,
    tags: []const std.zig.Token.Tag,
    starts: []const Ast.ByteOffset,
    out: std.ArrayList(Finding),
    allows: std.ArrayList(Allow),
    tests: std.ArrayList(TokenRange),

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

    fn inTest(l: *const Linter, tok: Ast.TokenIndex) bool {
        for (l.tests.items) |r| {
            if (tok >= r.first and tok <= r.last) return true;
        }
        return false;
    }

    fn allowed(l: *const Linter, f: Finding) bool {
        for (l.allows.items) |a| {
            if (a.rule == f.rule and a.line == f.line) return true;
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
                .keyword_const, .keyword_var => try l.checkCarterName(i),
                .keyword_pub => try l.checkPubDoc(i),
                else => {},
            }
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
            try w.writeAll("\nSuppress one finding with `// lint-allow: <rule>` at the end of its line or on the line above.\n");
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

// ---- tests ------------------------------------------------------------------

const testing = std.testing;

fn expectRules(source: [:0]const u8, expected: []const Rule) !void {
    var found: std.ArrayList(Finding) = .empty;
    defer found.deinit(testing.allocator);
    try lintSource(testing.allocator, source, &found);
    var got: std.ArrayList(Rule) = .empty;
    defer got.deinit(testing.allocator);
    for (found.items) |f| try got.append(testing.allocator, f.rule);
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

test "findWord respects word boundaries and case" {
    try testing.expectEqual(@as(?usize, 3), findWord("// TODO: x", "todo"));
    try testing.expectEqual(@as(?usize, null), findWord("// todos", "todo"));
    try testing.expectEqual(@as(?usize, null), findWord("// shack", "hack"));
}
