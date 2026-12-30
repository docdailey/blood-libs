"""Writes pkg/llm/unicode.blood from Python's copy of the Unicode character database: which code points are
letters, numbers, marks and white space, and how characters compose (NFC).

usage: python3 tools/unicode_tables.py unicode.blood
"""
import sys, unicodedata
def ranges(pred):
    out, start = [], None
    for c in range(0x110000):
        if pred(c):
            if start is None: start = c
        elif start is not None:
            out.append((start, c - 1)); start = None
    if start is not None: out.append((start, 0x10FFFF))
    return out
WS = {9, 10, 11, 12, 13, 32, 0x85, 0xA0, 0x1680, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000} | set(range(0x2000, 0x200B))
L = ranges(lambda c: unicodedata.category(chr(c))[0] == "L")
N = ranges(lambda c: unicodedata.category(chr(c))[0] == "N")
M = ranges(lambda c: unicodedata.category(chr(c))[0] == "M")
W = ranges(lambda c: c in WS)
HANGUL = range(0xAC00, 0xD7A4)
apart, pairs, classes = [], [], []
for c in range(0x110000):
    ch = chr(c)
    if 0xD800 <= c <= 0xDFFF: continue
    d = unicodedata.normalize("NFD", ch)
    if d != ch and c not in HANGUL:
        assert len(d) <= 4
        apart.append([c] + [ord(x) for x in d] + [0] * (4 - len(d)))
    raw = unicodedata.decomposition(ch)
    if raw and not raw.startswith("<") and c not in HANGUL:
        parts = [int(x, 16) for x in raw.split()]
        if len(parts) == 2 and unicodedata.normalize("NFC", chr(parts[0]) + chr(parts[1])) == ch: pairs.append((parts[0], parts[1], c))
pairs.sort()
C = []
for cls in sorted({unicodedata.combining(chr(c)) for c in range(0x110000)} - {0}):
    C += [(a, b, cls) for a, b in ranges(lambda c, cls=cls: unicodedata.combining(chr(c)) == cls)]
C.sort()
seconds = {b for _, b, _ in pairs}
U = ranges(lambda c: not (0xD800 <= c <= 0xDFFF) and (unicodedata.combining(chr(c)) != 0 or unicodedata.normalize("NFC", chr(c)) != chr(c) or c in seconds or 0x1161 <= c <= 0x1175 or 0x11A8 <= c <= 0x11C2))
def rows(name, doc, width, data):
    flat = [x for r in data for x in r]
    lines = ["    " + ", ".join("0x%X" % x for x in flat[i:i + 15]) + "," for i in range(0, len(flat), 15)]
    return "/// %s\npriv const %s: [u32; %d] = [\n%s\n]\n" % (doc, name, len(flat), "\n".join(lines))
def table(name, doc, rs):
    flat = [x for r in rs for x in r]
    lines = ["    " + ", ".join("0x%X" % x for x in flat[i:i + 16]) + "," for i in range(0, len(flat), 16)]
    return "/// %s Pairs of first and last code point, in order.\npriv const %s: [u32; %d] = [\n%s\n]\n" % (doc, name, len(flat), "\n".join(lines))
src = '''/// Which code points are letters, numbers, marks and white space, and how characters compose, as Unicode %s defines
/// them. `tools/unicode_tables.py` writes this file from the Unicode character database: don't edit it by hand.
namespace llm

%s
%s
%s
%s
%s
%s
%s
%s
priv fn within(table: [u32], c: u32) -> bool {
    // The last range that starts at or before `c`.
    let lo: u64 = 0
    let hi: u64 = table.len() / 2
    while lo < hi {
        let mid = (lo + hi) / 2
        if table[2 * mid] <= c { lo = mid + 1 } else { hi = mid }
    }
    lo > 0 && c <= table[2 * lo - 1]
}

/// Whether `c` is a letter of any script (general category L).
pub fn is_letter(c: u32) -> bool {
    if c < 128 { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') }
    within(LETTERS, c)
}

/// Whether `c` is a digit or another kind of number, such as a fraction or a Roman numeral (general category N).
pub fn is_number(c: u32) -> bool {
    if c < 128 { return c >= '0' && c <= '9' }
    within(NUMBERS, c)
}

/// Whether `c` is a mark that joins the character before it, such as a separate accent (general category M).
pub fn is_mark(c: u32) -> bool { c >= 0x300 && within(MARKS, c) }

/// Whether `c` is white space (the White_Space property).
pub fn is_space(c: u32) -> bool {
    if c < 128 { return c == ' ' || (c >= 9 && c <= 13) }
    within(SPACES, c)
}

/// Whether composing could change any of `chars`. Text in which nothing can is composed already.
pub fn unsettled(chars: [u32]) -> bool {
    for c in chars { if c >= 0x300 && within(UNSETTLED, c) { return true } }
    false
}

/// How a mark sorts among the marks on one base character (its canonical combining class). 0 for a base.
priv fn class_of(c: u32) -> u32 {
    if c < 0x300 { return 0 }
    let lo: u64 = 0
    let hi: u64 = CLASSES.len() / 3
    while lo < hi {
        let mid = (lo + hi) / 2
        if CLASSES[3 * mid] <= c { lo = mid + 1 } else { hi = mid }
    }
    if lo > 0 && c <= CLASSES[3 * lo - 2] { CLASSES[3 * lo - 1] } else { 0 }
}

/// The character that `a` followed by `b` composes into.
priv fn pair(a: u32, b: u32) -> Option<u32> {
    // Korean syllables compose by arithmetic.
    if a >= 0x1100 && a <= 0x1112 && b >= 0x1161 && b <= 0x1175 { return .Some(0xAC00 + ((a - 0x1100) * 21 + (b - 0x1161)) * 28) }
    if a >= 0xAC00 && a <= 0xD7A3 && (a - 0xAC00) %% 28 == 0 && b >= 0x11A8 && b <= 0x11C2 { return .Some(a + (b - 0x11A7)) }
    let lo: u64 = 0
    let hi: u64 = PAIRS.len() / 3
    while lo < hi {
        let mid = (lo + hi) / 2
        if PAIRS[3 * mid] < a || (PAIRS[3 * mid] == a && PAIRS[3 * mid + 1] < b) { lo = mid + 1 } else { hi = mid }
    }
    if lo < PAIRS.len() / 3 && PAIRS[3 * lo] == a && PAIRS[3 * lo + 1] == b { .Some(PAIRS[3 * lo + 2]) } else { .None }
}

/// `chars` in Unicode's composed form (NFC): every base character joined with the marks that follow it
/// wherever one character exists for the combination.
pub fn composed(chars: [u32]) -> Vec<u32> {
    // Everything apart.
    let apart: Vec<u32> = []
    for c in chars {
        if c >= 0xAC00 && c <= 0xD7A3 {
            let s = c - 0xAC00
            apart.push(0x1100 + s / 588)
            apart.push(0x1161 + s %% 588 / 28)
            if s %% 28 != 0 { apart.push(0x11A7 + s %% 28) }
            continue
        }
        let lo: u64 = 0
        let hi: u64 = APART.len() / 5
        while lo < hi {
            let mid = (lo + hi) / 2
            if APART[5 * mid] < c { lo = mid + 1 } else { hi = mid }
        }
        if c >= 0xC0 && lo < APART.len() / 5 && APART[5 * lo] == c {
            for k in 1..5u64 { if APART[5 * lo + k] != 0 { apart.push(APART[5 * lo + k]) } }
        } else {
            apart.push(c)
        }
    }
    // Marks on one base, in their fixed order.
    for i in 1..apart.len() {
        let cc = class_of(apart[i])
        let j = i
        while cc != 0 && j > 0 && class_of(apart[j - 1]) > cc {
            let above = apart[j - 1]
            apart[j - 1] = apart[j]
            apart[j] = above
            j -= 1
        }
    }
    // Back together. A mark joins its base unless a mark of the same or a later class, or another base, is in between.
    let out: Vec<u32> = []
    let base = std.u64.MAX
    let last: u32 = 0
    for c in apart {
        let cc = class_of(c)
        if base != std.u64.MAX && (last == 0 || last < cc) {
            if pair(out[base], c) is .Some(joined) {
                out[base] = joined
                continue
            }
        }
        if cc == 0 {
            base = out.len()
            last = 0
        } else {
            last = cc
        }
        out.push(c)
    }
    out
}
''' % (unicodedata.unidata_version, table("LETTERS", "Letters.", L), table("NUMBERS", "Numbers.", N), table("MARKS", "Marks that join the character before them.", M), table("SPACES", "White space.", W),
       rows("APART", "Characters that come apart: each row is the character, then up to four characters it becomes, padded with 0.", 5, apart),
       rows("PAIRS", "Rows of two characters and the one they compose into, in order.", 3, pairs),
       rows("CLASSES", "Rows of first and last code point and the combining class of everything between, in order.", 3, C),
       table("UNSETTLED", "Characters that composing might change, or that might change a neighbor.", U))
print("apart", len(apart), "pairs", len(pairs), "class ranges", len(C), "unsettled ranges", len(U))
open(sys.argv[1], "w").write(src)
print("unicode", unicodedata.unidata_version, "letters", len(L), "numbers", len(N), "spaces", len(W), "bytes", len(src))
