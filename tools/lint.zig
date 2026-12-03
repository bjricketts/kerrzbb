//! kerrzbb's style linter: the conventions in src/root.zig, and checks that
//! follow the Zen of Zig (`zig zen`), that neither the compiler nor `zig fmt`
//! enforces.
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
    };
    defer l.out.deinit(gpa);
    defer l.allows.deinit(gpa);
    defer l.tests.deinit(gpa);
    defer l.bodies.deinit(gpa);

    try l.collectTestRanges();
    try l.collectFunctionBodies();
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

    /// `const x = try a.alloc(...);` must be followed by a `defer` or
    /// `errdefer` that names x before the next `try`, the end of the block,
    /// or a `return`.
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
                .keyword_try => has_try = true,
                .period => if (end + 2 < l.tags.len and l.tags[end + 1] == .identifier and l.tags[end + 2] == .l_paren) {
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
