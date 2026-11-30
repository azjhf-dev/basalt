// src/models/ernie55/tokenizer/pretok_ernie5.cpp - the ernie5 pre-tokenizer: the text split into the pieces BPE
// merges. Transcribed from baidu/ERNIE-5.5-Flash-Preview's tokenizer.json (a Sequence of Digits + five Splits; the
// digit Splits capture the runs Digits would group, and ByteLevel is the byte step the gpt2 BPE model already
// implies). Five regexes apply in turn, each splitting the pieces the previous one left; text a regex does not
// match stays a piece for the next:
//   \p{Nd}{1,510}(?=(?>\p{Nd}{510})*(?:\P{Nd}|$))|\G\p{Nd}{510}     digit runs, end-aligned 510 chunks
//   \A\p{Nd}{1,2}(?=(?:\p{Nd}{3})+\z)                               leading 1-2 digits of a triple-grouped run
//   \A\p{Nd}{3}|\G\p{Nd}{3}                                         triples
//   [\x{4e00}-\x{9fa5}\x{3040}-\x{309f}\x{30a0}-\x{30ff}]+          CJK runs
//   [!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
//     | ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+              words/punct/space, joyai-llm's third regex
// by hand, without backtracking. Oniguruma reads `{3}+` as repeated groups of three; Python regex reads it as a
// possessive {3} - the grouping here is the Oniguruma reading, which tools/tokenizer.py encodes explicitly.
// tools/tokenizer.py runs the regexes themselves; the parity test holds the two together.
//
// \p{Nd} is decimal digits only, not \p{N}: the flags table's kNumber covers No/Nl too (superscripts, Roman
// numerals), so the digit classes use their own range table, generated from the Python `regex` module (version
// 2026.9.29) that the reference tokenizer runs - the C++ split is held to that module's \p{Nd} exactly.
#include "models/ernie55/adapter.hpp"

#include "unicode_flags.hpp"

#include <cstdint>
#include <string_view>
#include <utility>
#include <vector>

namespace basalt::models::ernie55 {

namespace {

using program::tokenizer::cpt_flag_table;
using program::tokenizer::decode_cp;
using program::tokenizer::kLetter;
using program::tokenizer::kMark;
using program::tokenizer::kWhitespace;

constexpr uint16_t kPunctuation = 0x0020, kSymbol = 0x0040;

struct Span { size_t a, b; };

// \p{Nd} runs, generated from the Python `regex` module (see the header comment). Inclusive bounds.
constexpr std::pair<uint32_t, uint32_t> kNdRanges[] = {
    {0x000030, 0x000039}, {0x000660, 0x000669}, {0x0006F0, 0x0006F9}, {0x0007C0, 0x0007C9},
    {0x000966, 0x00096F}, {0x0009E6, 0x0009EF}, {0x000A66, 0x000A6F}, {0x000AE6, 0x000AEF},
    {0x000B66, 0x000B6F}, {0x000BE6, 0x000BEF}, {0x000C66, 0x000C6F}, {0x000CE6, 0x000CEF},
    {0x000D66, 0x000D6F}, {0x000DE6, 0x000DEF}, {0x000E50, 0x000E59}, {0x000ED0, 0x000ED9},
    {0x000F20, 0x000F29}, {0x001040, 0x001049}, {0x001090, 0x001099}, {0x0017E0, 0x0017E9},
    {0x001810, 0x001819}, {0x001946, 0x00194F}, {0x0019D0, 0x0019D9}, {0x001A80, 0x001A89},
    {0x001A90, 0x001A99}, {0x001B50, 0x001B59}, {0x001BB0, 0x001BB9}, {0x001C40, 0x001C49},
    {0x001C50, 0x001C59}, {0x00A620, 0x00A629}, {0x00A8D0, 0x00A8D9}, {0x00A900, 0x00A909},
    {0x00A9D0, 0x00A9D9}, {0x00A9F0, 0x00A9F9}, {0x00AA50, 0x00AA59}, {0x00ABF0, 0x00ABF9},
    {0x00FF10, 0x00FF19}, {0x0104A0, 0x0104A9}, {0x010D30, 0x010D39}, {0x010D40, 0x010D49},
    {0x011066, 0x01106F}, {0x0110F0, 0x0110F9}, {0x011136, 0x01113F}, {0x0111D0, 0x0111D9},
    {0x0112F0, 0x0112F9}, {0x011450, 0x011459}, {0x0114D0, 0x0114D9}, {0x011650, 0x011659},
    {0x0116C0, 0x0116C9}, {0x0116D0, 0x0116E3}, {0x011730, 0x011739}, {0x0118E0, 0x0118E9},
    {0x011950, 0x011959}, {0x011BF0, 0x011BF9}, {0x011C50, 0x011C59}, {0x011D50, 0x011D59},
    {0x011DA0, 0x011DA9}, {0x011DE0, 0x011DE9}, {0x011F50, 0x011F59}, {0x016130, 0x016139},
    {0x016A60, 0x016A69}, {0x016AC0, 0x016AC9}, {0x016B50, 0x016B59}, {0x016D70, 0x016D79},
    {0x01CCF0, 0x01CCF9}, {0x01D7CE, 0x01D7FF}, {0x01E140, 0x01E149}, {0x01E2F0, 0x01E2F9},
    {0x01E4F0, 0x01E4F9}, {0x01E5F1, 0x01E5FA}, {0x01E950, 0x01E959}, {0x01FBF0, 0x01FBF9},
};

bool is_nd(uint32_t c) {
    size_t lo = 0, hi = sizeof(kNdRanges) / sizeof(kNdRanges[0]);
    while (lo < hi) {
        const size_t mid = (lo + hi) / 2;
        if (c < kNdRanges[mid].first) hi = mid;
        else if (c > kNdRanges[mid].second) lo = mid + 1;
        else return true;
    }
    return false;
}

bool is_cjk(uint32_t c) {
    return (c >= 0x4e00 && c <= 0x9fa5) || (c >= 0x3040 && c <= 0x309f) || (c >= 0x30a0 && c <= 0x30ff);
}

bool ascii_punct(uint32_t c) {
    return c < 0x80 && c != 0 && std::string_view("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~").find((char) c) != std::string_view::npos;
}

bool ascii_letter(uint32_t c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); }

// The end of the digit run starting at p (p itself may be a non-digit: run length 0), bounded by the piece.
size_t digit_run_end(const std::vector<uint32_t>& cps, size_t p, size_t end) {
    size_t q = p;
    while (q < end && is_nd(cps[q])) ++q;
    return q;
}

// Regex 1: \p{Nd}{1,510}(?=(?>\p{Nd}{510})*(?:\P{Nd}|$))|\G\p{Nd}{510} - a digit run leaves as a leading
// (len mod 510) piece followed by 510-chunks. At any position the greedy match with the end-aligned lookahead
// is (remaining mod 510), or 510 when the remainder divides evenly, so the \G arm is subsumed.
size_t match_digit_chunks(const std::vector<uint32_t>& cps, size_t p, size_t end) {
    if (!is_nd(cps[p])) return p;
    const size_t len = digit_run_end(cps, p, end) - p;
    return p + (len % 510 ? len % 510 : 510);
}

// Regex 2: \A\p{Nd}{1,2}(?=(?:\p{Nd}{3})+\z) - only at a piece's start, only when the whole piece is digits
// whose length mod 3 is 1 or 2, and at least one full triple follows.
size_t match_digit_lead(const std::vector<uint32_t>& cps, size_t a, size_t p, size_t end) {
    if (p != a || !is_nd(cps[p])) return p;
    const size_t len = digit_run_end(cps, p, end) - p;
    if (len != end - p) return p;            // the lookahead's \z spans the whole piece
    const size_t rem = len % 3;
    if (rem == 0 || len - rem < 3) return p;
    return p + rem;
}

// Regex 3: \A\p{Nd}{3}|\G\p{Nd}{3} - triples from the piece start; matches land only at triple boundaries.
size_t match_digit_triple(const std::vector<uint32_t>& cps, size_t p, size_t end) {
    if (!is_nd(cps[p])) return p;
    return digit_run_end(cps, p, end) - p >= 3 ? p + 3 : p;
}

/// The end of the fifth regex's match at `p` in [p, end); `p` when it does not match there. Identical to
/// deepseek41's joyai-llm third regex (same pattern string in both checkpoints).
size_t match_words(const std::vector<uint32_t>& cps, const std::vector<uint16_t>& fl, size_t p, size_t end) {
    const auto word = [&](size_t i) { return i < end && (fl[i] & (kLetter | kMark)) != 0; };
    const auto mark = [&](size_t i) { return i < end && (fl[i] & (kPunctuation | kSymbol)) != 0; };
    const auto space = [&](size_t i) { return i < end && (fl[i] & kWhitespace) != 0; };
    const auto newline = [&](size_t i) { return i < end && (cps[i] == '\r' || cps[i] == '\n'); };
    const uint32_t c0 = cps[p];
    if (ascii_punct(c0) && p + 1 < end && ascii_letter(cps[p + 1])) {
        size_t q = p + 1;
        while (q < end && ascii_letter(cps[q])) ++q;
        return q;
    }
    const bool lead = c0 != '\r' && c0 != '\n' && (fl[p] & (kLetter | kPunctuation | kSymbol)) == 0;
    if (lead && word(p + 1)) {
        size_t q = p + 1;
        while (word(q)) ++q;
        return q;
    }
    if (word(p)) {
        size_t q = p;
        while (word(q)) ++q;
        return q;
    }
    const size_t m = c0 == ' ' && mark(p + 1) ? p + 1 : p;
    if (mark(m)) {
        size_t q = m;
        while (mark(q)) ++q;
        while (newline(q)) ++q;
        return q;
    }
    if (!space(p)) return p;
    size_t run = p;
    size_t last_newline = end;
    while (space(run)) {
        if (newline(run)) last_newline = run;
        ++run;
    }
    if (last_newline != end) return last_newline + 1;
    if (run == end) return run;
    return run - p >= 2 ? run - 1 : run;
}

}  // namespace

void pretok_ernie5(const char* text, size_t size, std::vector<size_t>& ends) {
    ends.clear();
    const uint8_t* s = (const uint8_t*) text;
    const uint16_t* table = cpt_flag_table();
    std::vector<uint32_t> cps;
    std::vector<uint16_t> fl;
    std::vector<size_t> off;
    cps.reserve(size);
    fl.reserve(size);
    off.reserve(size + 1);
    for (size_t i = 0; i < size;) {
        size_t len = 0;
        const uint32_t c = decode_cp(s, size, i, len);
        off.push_back(i);
        cps.push_back(c);
        fl.push_back(table[c]);
        i += len;
    }
    off.push_back(size);
    if (cps.empty()) return;

    // one regex over the pieces: matches and the text between them become pieces; the matcher sees the
    // piece's start for the \A-anchored digit rules
    const auto split = [](const std::vector<Span>& in, auto match_at) {
        std::vector<Span> out;
        out.reserve(in.size());
        for (const Span& piece : in) {
            size_t gap = piece.a;
            for (size_t p = piece.a; p < piece.b;) {
                const size_t q = match_at(piece.a, p, piece.b);
                if (q == p) { ++p; continue; }
                if (p > gap) out.push_back({gap, p});
                out.push_back({p, q});
                p = gap = q;
            }
            if (gap < piece.b) out.push_back({gap, piece.b});
        }
        return out;
    };
    std::vector<Span> pieces{{0, cps.size()}};
    pieces = split(pieces, [&](size_t, size_t p, size_t end) { return match_digit_chunks(cps, p, end); });
    pieces = split(pieces, [&](size_t a, size_t p, size_t end) { return match_digit_lead(cps, a, p, end); });
    pieces = split(pieces, [&](size_t, size_t p, size_t end) { return match_digit_triple(cps, p, end); });
    pieces = split(pieces, [&](size_t, size_t p, size_t end) {
        size_t q = p;
        while (q < end && is_cjk(cps[q])) ++q;
        return q;
    });
    pieces = split(pieces, [&](size_t, size_t p, size_t end) { return match_words(cps, fl, p, end); });
    ends.reserve(pieces.size());
    for (const Span& piece : pieces) ends.push_back(off[piece.b]);
}

}  // namespace basalt::models::ernie55
