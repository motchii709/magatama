// magatama_infer.cpp - Standalone Zero-Python C++17 Native Inference CLI for Magatama
// Links directly against magatama_cuda.lib (include/magatama_cuda.h)
// Self-contained HuggingFace tokenizer.json (ByteLevel BPE) + Batched Prefill + M=1 Decode

#include "magatama_cuda.h"
#include "magatama_spec_sched.hpp"
#include "magatama_suffix_drafter.hpp"
#include "mgtm_http.hpp"
#include "mgtm_prefix_cache.hpp"
#include "mgtm_unicode_tables.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iostream>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <shellapi.h>
#include <winnls.h>
#pragma comment(lib, "shell32.lib")
#pragma comment(lib, "normaliz.lib")
#endif

namespace {

static std::vector<std::string> get_utf8_args(int argc, char** argv) {
    std::vector<std::string> args;
#ifdef _WIN32
    int wargc = 0;
    LPWSTR* wargv = CommandLineToArgvW(GetCommandLineW(), &wargc);
    if (wargv) {
        args.reserve(wargc);
        for (int i = 0; i < wargc; ++i) {
            // Issue #83: allocate exact buffer size including NUL, then pop trailing NUL (no 1-byte overflow)
            int len = WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, nullptr, 0, nullptr, nullptr);
            std::string s;
            if (len > 1) {
                s.resize((size_t)len);
                WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, &s[0], len, nullptr, nullptr);
                s.pop_back();
            }
            args.push_back(std::move(s));
        }
        LocalFree(wargv);
        return args;
    }
#endif
    args.reserve(argc);
    for (int i = 0; i < argc; ++i) args.emplace_back(argv[i]);
    return args;
}

static inline void utf8_append_cp(std::string& out, uint32_t cp) {
    if (cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) {
        cp = 0xFFFD;
    }
    if (cp <= 0x7F) {
        out.push_back((char)cp);
    } else if (cp <= 0x7FF) {
        out.push_back((char)(0xC0 | (cp >> 6)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        out.push_back((char)(0xE0 | (cp >> 12)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else {
        out.push_back((char)(0xF0 | (cp >> 18)));
        out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    }
}

// Validated UTF-8 decoder (Issue #57): rejects invalid continuation bytes,
// overlong encodings, UTF-16 surrogates (U+D800..U+DFFF), and > U+10FFFF.
static inline uint32_t utf8_decode_one(const std::string& s, size_t& pos) {
    unsigned char c = (unsigned char)s[pos];
    if (c < 0x80) { pos += 1; return c; }
    if ((c & 0xE0) == 0xC0) {
        if (pos + 1 < s.size()) {
            unsigned char c1 = (unsigned char)s[pos + 1];
            if ((c1 & 0xC0) == 0x80) {
                uint32_t cp = ((uint32_t)(c & 0x1F) << 6) | (c1 & 0x3F);
                if (cp >= 0x80) { pos += 2; return cp; }
            }
        }
        pos += 1;
        return 0xFFFD;
    }
    if ((c & 0xF0) == 0xE0) {
        if (pos + 2 < s.size()) {
            unsigned char c1 = (unsigned char)s[pos + 1];
            unsigned char c2 = (unsigned char)s[pos + 2];
            if ((c1 & 0xC0) == 0x80 && (c2 & 0xC0) == 0x80) {
                uint32_t cp = ((uint32_t)(c & 0x0F) << 12) |
                              ((uint32_t)(c1 & 0x3F) << 6) |
                              (uint32_t)(c2 & 0x3F);
                if (cp >= 0x800 && !(cp >= 0xD800 && cp <= 0xDFFF)) {
                    pos += 3; return cp;
                }
            }
        }
        pos += 1;
        return 0xFFFD;
    }
    if ((c & 0xF8) == 0xF0) {
        if (pos + 3 < s.size()) {
            unsigned char c1 = (unsigned char)s[pos + 1];
            unsigned char c2 = (unsigned char)s[pos + 2];
            unsigned char c3 = (unsigned char)s[pos + 3];
            if ((c1 & 0xC0) == 0x80 && (c2 & 0xC0) == 0x80 && (c3 & 0xC0) == 0x80) {
                uint32_t cp = ((uint32_t)(c & 0x07) << 18) |
                              ((uint32_t)(c1 & 0x3F) << 12) |
                              ((uint32_t)(c2 & 0x3F) << 6) |
                              (uint32_t)(c3 & 0x3F);
                if (cp >= 0x10000 && cp <= 0x10FFFF) {
                    pos += 4; return cp;
                }
            }
        }
        pos += 1;
        return 0xFFFD;
    }
    pos += 1;
    return 0xFFFD;
}

// Portable NFC canonical composition (Issue #14): handles Japanese Kana dakuten/handakuten,
// Hangul Jamo algorithmic composition (Unicode §3.12), and common Latin diacritics.
static uint32_t nfc_compose_pair(uint32_t base, uint32_t comb) {
    // Japanese Hiragana / Katakana combining dakuten (U+3099) & handakuten (U+309A)
    if (comb == 0x3099) {
        // Hiragana ka..to (304B..3068) & ha..ho (306F..307B)
        if ((base >= 0x304B && base <= 0x3061 && (base & 1) == 1) ||
            (base >= 0x3064 && base <= 0x3068 && (base & 1) == 0) ||
            (base == 0x306F || base == 0x3072 || base == 0x3075 || base == 0x3078 || base == 0x307B)) {
            return base + 1;
        }
        if (base == 0x3046) return 0x3094; // う + ゛ -> ゔ
        if (base == 0x309D) return 0x309E; // ゝ + ゛ -> ゞ
        // Katakana ka..to (30AB..30C8) & ha..ho (30CF..30DB)
        if ((base >= 0x30AB && base <= 0x30C1 && (base & 1) == 1) ||
            (base >= 0x30C4 && base <= 0x30C8 && (base & 1) == 0) ||
            (base == 0x30CF || base == 0x30D2 || base == 0x30D5 || base == 0x30D8 || base == 0x30DB)) {
            return base + 1;
        }
        if (base == 0x30A6) return 0x30F4; // ウ + ゛ -> ヴ
        if (base == 0x30EF) return 0x30F7; // ワ + ゛ -> ヷ
        if (base == 0x30F0) return 0x30F8; // ヰ + ゛ -> ヸ
        if (base == 0x30F1) return 0x30F9; // ヱ + ゛ -> ヹ
        if (base == 0x30F2) return 0x30FA; // ヲ + ゛ -> ヺ
        if (base == 0x30FD) return 0x30FE; // ヽ + ゛ -> ヾ
        return 0;
    }
    if (comb == 0x309A) {
        if (base == 0x306F || base == 0x3072 || base == 0x3075 || base == 0x3078 || base == 0x307B ||
            base == 0x30CF || base == 0x30D2 || base == 0x30D5 || base == 0x30D8 || base == 0x30DB) {
            return base + 2;
        }
        return 0;
    }
    // Hangul L + V -> LV, LV + T -> LVT
    if (base >= 0x1100 && base <= 0x1112 && comb >= 0x1161 && comb <= 0x1175) {
        return 0xAC00 + ((base - 0x1100) * 21 + (comb - 0x1161)) * 28;
    }
    if (base >= 0xAC00 && base <= 0xD7A3 && ((base - 0xAC00) % 28) == 0 &&
        comb >= 0x11A8 && comb <= 0x11C2) {
        return base + (comb - 0x11A7);
    }
    // Common Latin-1 combining marks (grave, acute, circumflex, tilde, diaeresis, ring, cedilla)
    struct Pair { uint32_t b, c, r; };
    static const Pair kLatin[] = {
        {'A', 0x0300, 0x00C0}, {'A', 0x0301, 0x00C1}, {'A', 0x0302, 0x00C2},
        {'A', 0x0303, 0x00C3}, {'A', 0x0308, 0x00C4}, {'A', 0x030A, 0x00C5},
        {'C', 0x0327, 0x00C7}, {'E', 0x0300, 0x00C8}, {'E', 0x0301, 0x00C9},
        {'E', 0x0302, 0x00CA}, {'E', 0x0308, 0x00CB}, {'I', 0x0300, 0x00CC},
        {'I', 0x0301, 0x00CD}, {'I', 0x0302, 0x00CE}, {'I', 0x0308, 0x00CF},
        {'N', 0x0303, 0x00D1}, {'O', 0x0300, 0x00D2}, {'O', 0x0301, 0x00D3},
        {'O', 0x0302, 0x00D4}, {'O', 0x0303, 0x00D5}, {'O', 0x0308, 0x00D6},
        {'U', 0x0300, 0x00D9}, {'U', 0x0301, 0x00DA}, {'U', 0x0302, 0x00DB},
        {'U', 0x0308, 0x00DC}, {'Y', 0x0301, 0x00DD},
        {'a', 0x0300, 0x00E0}, {'a', 0x0301, 0x00E1}, {'a', 0x0302, 0x00E2},
        {'a', 0x0303, 0x00E3}, {'a', 0x0308, 0x00E4}, {'a', 0x030A, 0x00E5},
        {'c', 0x0327, 0x00E7}, {'e', 0x0300, 0x00E8}, {'e', 0x0301, 0x00E9},
        {'e', 0x0302, 0x00EA}, {'e', 0x0308, 0x00EB}, {'i', 0x0300, 0x00EC},
        {'i', 0x0301, 0x00ED}, {'i', 0x0302, 0x00EE}, {'i', 0x0308, 0x00EF},
        {'n', 0x0303, 0x00F1}, {'o', 0x0300, 0x00F2}, {'o', 0x0301, 0x00F3},
        {'o', 0x0302, 0x00F4}, {'o', 0x0303, 0x00F5}, {'o', 0x0308, 0x00F6},
        {'u', 0x0300, 0x00F9}, {'u', 0x0301, 0x00FA}, {'u', 0x0302, 0x00FB},
        {'u', 0x0308, 0x00FC}, {'y', 0x0301, 0x00FD}, {'y', 0x0308, 0x00FF},
    };
    if (comb >= 0x0300 && comb <= 0x0327 && base < 0x80) {
        for (const auto& p : kLatin) {
            if (p.b == base && p.c == comb) return p.r;
        }
    }
    return 0;
}

static std::string nfc_normalize_utf8_portable(const std::string& input) {
    if (input.empty()) return input;
    std::vector<uint32_t> cps;
    cps.reserve(input.size());
    size_t pos = 0;
    while (pos < input.size()) {
        uint32_t cp = utf8_decode_one(input, pos);
        if (!cps.empty()) {
            uint32_t comp = nfc_compose_pair(cps.back(), cp);
            if (comp != 0) {
                cps.back() = comp;
                continue;
            }
        }
        cps.push_back(cp);
    }
    std::string out;
    out.reserve(input.size());
    for (uint32_t cp : cps) utf8_append_cp(out, cp);
    return out;
}

static std::string nfc_normalize_utf8(const std::string& input) {
    if (input.empty()) return input;
    // Issue #167: pure ASCII is already NFC; skip UTF-16/NormalizeString round-trips.
    bool ascii_only = true;
    for (unsigned char c : input) {
        if (c >= 0x80u) { ascii_only = false; break; }
    }
    if (ascii_only) return input;
#ifdef _WIN32
    int wlen = MultiByteToWideChar(CP_UTF8, 0, input.data(), (int)input.size(), nullptr, 0);
    if (wlen <= 0) return nfc_normalize_utf8_portable(input);
    std::wstring ws(wlen, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, input.data(), (int)input.size(), &ws[0], wlen);
    int nlen = NormalizeString(NormalizationC, ws.data(), wlen, nullptr, 0);
    if (nlen <= 0) return nfc_normalize_utf8_portable(input);
    std::wstring nws(nlen, L'\0');
    nlen = NormalizeString(NormalizationC, ws.data(), wlen, &nws[0], nlen);
    if (nlen <= 0) return nfc_normalize_utf8_portable(input);
    int ulen = WideCharToMultiByte(CP_UTF8, 0, nws.data(), nlen, nullptr, 0, nullptr, nullptr);
    if (ulen <= 0) return nfc_normalize_utf8_portable(input);
    std::string out(ulen, '\0');
    WideCharToMultiByte(CP_UTF8, 0, nws.data(), nlen, &out[0], ulen, nullptr, nullptr);
    return out;
#else
    return nfc_normalize_utf8_portable(input);
#endif
}

static inline bool is_unicode_space(uint32_t cp) {
    if (cp == 0x20 || (cp >= 0x09 && cp <= 0x0D)) return true;
    if (cp == 0x85 || cp == 0xA0 || cp == 0x1680 || cp == 0x2028 || cp == 0x2029 ||
        cp == 0x202F || cp == 0x205F || cp == 0x3000) return true;
    return (cp >= 0x2000 && cp <= 0x200A);
}

// Issue #86: full Unicode 15.0.0 \p{N}, \p{M}, \p{L} range tables (all planes 0..16)
static inline bool is_unicode_number(uint32_t cp) {
    if (cp < 0x80u) return (cp >= '0' && cp <= '9');
    return mgtm_unicode::in_ranges(mgtm_unicode::kNumberRanges, mgtm_unicode::kNumberRangesCount, cp);
}

static inline bool is_unicode_mark(uint32_t cp) {
    if (cp < 0x80u) return false;
    return mgtm_unicode::in_ranges(mgtm_unicode::kMarkRanges, mgtm_unicode::kMarkRangesCount, cp);
}

static inline bool is_unicode_letter(uint32_t cp) {
    if (cp < 0x80u) return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
    return mgtm_unicode::in_ranges(mgtm_unicode::kLetterRanges, mgtm_unicode::kLetterRangesCount, cp);
}

static inline bool is_LM(uint32_t cp) { return is_unicode_letter(cp) || is_unicode_mark(cp); }
static inline bool is_LN(uint32_t cp) { return is_unicode_letter(cp) || is_unicode_number(cp); }
static inline bool is_SLMN(uint32_t cp) {
    return is_unicode_space(cp) || is_unicode_letter(cp) || is_unicode_mark(cp) || is_unicode_number(cp);
}

static inline char ascii_lower(uint32_t cp) {
    return (cp >= 'A' && cp <= 'Z') ? (char)(cp + 32) : (cp < 128 ? (char)cp : 0);
}

// Exact Qwen3.5 regex pre-tokenizer:
// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
static void qwen_pretokenize(const std::string& text, std::vector<std::string>& out) {
    struct CpPos { uint32_t cp; size_t byte_off; };
    std::vector<CpPos> cps;
    cps.reserve(text.size());
    size_t pos = 0;
    while (pos < text.size()) {
        size_t off = pos;
        uint32_t cp = utf8_decode_one(text, pos);
        cps.push_back({cp, off});
    }
    const size_t n = cps.size();
    auto slice = [&](size_t a, size_t b) {
        size_t b0 = cps[a].byte_off;
        size_t b1 = (b < n) ? cps[b].byte_off : text.size();
        out.emplace_back(text.data() + b0, b1 - b0);
    };

    size_t i = 0;
    while (i < n) {
        uint32_t c0 = cps[i].cp;

        // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if (c0 == '\'' && i + 1 < n) {
            char c1 = ascii_lower(cps[i + 1].cp);
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                slice(i, i + 2); i += 2; continue;
            }
            if (i + 2 < n) {
                char c2 = ascii_lower(cps[i + 2].cp);
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                    slice(i, i + 3); i += 3; continue;
                }
            }
        }

        // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if (c0 != '\r' && c0 != '\n' && !is_LN(c0) && i + 1 < n && is_LM(cps[i + 1].cp)) {
            size_t j = i + 2;
            while (j < n && is_LM(cps[j].cp)) ++j;
            slice(i, j); i = j; continue;
        }
        if (is_LM(c0)) {
            size_t j = i + 1;
            while (j < n && is_LM(cps[j].cp)) ++j;
            slice(i, j); i = j; continue;
        }

        // 3. \p{N}
        if (is_unicode_number(c0)) {
            slice(i, i + 1); i += 1; continue;
        }

        // 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        if ((c0 == ' ' && i + 1 < n && !is_SLMN(cps[i + 1].cp)) || !is_SLMN(c0)) {
            size_t j = (c0 == ' ') ? (i + 2) : (i + 1);
            while (j < n && !is_SLMN(cps[j].cp)) ++j;
            while (j < n && (cps[j].cp == '\r' || cps[j].cp == '\n')) ++j;
            slice(i, j); i = j; continue;
        }

        // 5, 6, 7. Whitespace runs: \s*[\r\n]+ | \s+(?!\S) | \s+
        if (is_unicode_space(c0)) {
            size_t j = i;
            size_t last_nl = (size_t)-1;
            while (j < n && is_unicode_space(cps[j].cp)) {
                if (cps[j].cp == '\r' || cps[j].cp == '\n') last_nl = j;
                ++j;
            }
            if (last_nl != (size_t)-1) {
                slice(i, last_nl + 1); i = last_nl + 1; continue;
            }
            if (j == n) {
                slice(i, j); i = j; continue;
            }
            if (j - i >= 2) {
                slice(i, j - 1); i = j - 1; continue;
            }
            slice(i, j); i = j; continue;
        }

        // Fallback (should not happen)
        slice(i, i + 1); i += 1;
    }
}

// Fast zero-dependency streaming JSON cursor for HuggingFace tokenizer.json
struct JsonCursor {
    const char* p;
    const char* end;

    inline void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p;
    }

    inline bool consume(char c) {
        skip_ws();
        if (p < end && *p == c) { ++p; return true; }
        return false;
    }

    static inline int hex_val(char c) {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    }

    bool parse_u16(uint32_t& out) {
        if (p + 4 > end) return false;
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            int h = hex_val(p[i]);
            if (h < 0) return false;
            v = (v << 4) | (uint32_t)h;
        }
        p += 4;
        out = v;
        return true;
    }

    bool parse_string(std::string& out) {
        skip_ws();
        if (p >= end || *p != '"') return false;
        ++p;
        // Issue #166: fast-path unescaped JSON strings with a single assign() instead of byte-by-byte push_back.
        const char* start = p;
        while (p < end && *p != '"' && *p != '\\') ++p;
        if (p < end && *p == '"') {
            out.assign(start, (size_t)(p - start));
            ++p;
            return true;
        }
        out.assign(start, (size_t)(p - start));
        while (p < end) {
            char c = *p++;
            if (c == '"') return true;
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (p >= end) return false;
            char e = *p++;
            switch (e) {
                case '"':  out.push_back('"');  break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/');  break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = 0;
                    if (!parse_u16(cp)) return false;
                    if (cp >= 0xD800 && cp <= 0xDBFF) {
                        if (p + 6 > end || p[0] != '\\' || p[1] != 'u') return false;
                        p += 2;
                        uint32_t lo = 0;
                        if (!parse_u16(lo) || lo < 0xDC00 || lo > 0xDFFF) return false;
                        cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                    } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                        return false; // Reject lone low surrogate (Issue #57)
                    }
                    utf8_append_cp(out, cp);
                    break;
                }
                default: out.push_back(e); break;
            }
        }
        return false;
    }

    bool parse_int(int32_t& out) {
        skip_ws();
        if (p >= end) return false;
        bool neg = false;
        if (*p == '-') { neg = true; ++p; }
        if (p >= end || *p < '0' || *p > '9') return false;
        // Issue #83: prevent int64 overflow and silent int32 wraparound
        uint64_t v = 0;
        const uint64_t limit = neg ? (uint64_t)INT32_MAX + 1ull : (uint64_t)INT32_MAX;
        while (p < end && *p >= '0' && *p <= '9') {
            uint64_t d = (uint64_t)(*p - '0');
            if (v > (limit - d) / 10ull) return false;
            v = v * 10ull + d;
            ++p;
        }
        out = neg ? (v == (uint64_t)INT32_MAX + 1ull ? INT32_MIN : -(int32_t)v) : (int32_t)v;
        return true;
    }

    bool parse_bool(bool& out) {
        skip_ws();
        if (p + 4 <= end && std::memcmp(p, "true", 4) == 0) { p += 4; out = true; return true; }
        if (p + 5 <= end && std::memcmp(p, "false", 5) == 0) { p += 5; out = false; return true; }
        return false;
    }

    bool skip_value() {
        skip_ws();
        if (p >= end) return false;
        char c = *p;
        if (c == '"') {
            std::string tmp;
            return parse_string(tmp);
        }
        if (c == '{') {
            ++p;
            if (consume('}')) return true;
            std::string k;
            while (p < end) {
                if (!parse_string(k) || !consume(':') || !skip_value()) return false;
                if (consume('}')) return true;
                if (!consume(',')) return false;
            }
            return false;
        }
        if (c == '[') {
            ++p;
            if (consume(']')) return true;
            while (p < end) {
                if (!skip_value()) return false;
                if (consume(']')) return true;
                if (!consume(',')) return false;
            }
            return false;
        }
        while (p < end && *p != ',' && *p != '}' && *p != ']' &&
               *p != ' ' && *p != '\t' && *p != '\r' && *p != '\n') {
            ++p;
        }
        return true;
    }
};

struct AddedToken {
    int32_t id = -1;
    std::string content;
    bool special = false;
    bool single_word = false;
    bool lstrip = false;
    bool rstrip = false;
    bool normalized = true;
};

struct MergeTarget {
    int32_t rank;
    int32_t merged_id;
};

class ByteLevelBPETokenizer {
public:
    std::string byte_to_utf8[256];
    int16_t cp_to_byte[512];
    int32_t byte_token_id[256];
    int32_t unk_token_id = -1;

    std::unordered_map<std::string, int32_t> vocab;
    std::vector<std::string> id_to_token;
    std::unordered_map<uint64_t, MergeTarget> merges;
    std::vector<AddedToken> added_tokens;
    std::vector<size_t> added_by_first_byte[256];
    std::unordered_map<int32_t, AddedToken> id_to_added;

    ByteLevelBPETokenizer() {
        init_byte_level_tables();
    }

    void init_byte_level_tables() {
        for (int i = 0; i < 512; ++i) cp_to_byte[i] = -1;
        for (int i = 0; i < 256; ++i) byte_token_id[i] = -1;

        bool direct[256] = {};
        for (int b = 33; b <= 126; ++b) direct[b] = true;
        for (int b = 161; b <= 172; ++b) direct[b] = true;
        for (int b = 174; b <= 255; ++b) direct[b] = true;

        uint32_t extra = 256;
        for (int b = 0; b < 256; ++b) {
            uint32_t cp = direct[b] ? (uint32_t)b : extra++;
            byte_to_utf8[b].clear();
            utf8_append_cp(byte_to_utf8[b], cp);
            cp_to_byte[cp] = (int16_t)b;
        }
    }

    static inline uint64_t pair_key(int32_t a, int32_t b) {
        return ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
    }

    bool load_from_file(const std::string& path) {
        std::ifstream ifs(path, std::ios::binary | std::ios::ate);
        if (!ifs) {
            std::fprintf(stderr, "[ERROR] Cannot open tokenizer: %s\n", path.c_str());
            return false;
        }
        std::streamsize sz = ifs.tellg();
        ifs.seekg(0, std::ios::beg);
        std::string data((size_t)sz, '\0');
        if (sz > 0 && !ifs.read(&data[0], sz)) {
            std::fprintf(stderr, "[ERROR] Failed reading tokenizer: %s\n", path.c_str());
            return false;
        }

        JsonCursor cur{data.data(), data.data() + data.size()};
        if (!cur.consume('{')) return false;

        std::vector<std::pair<std::string, std::string>> raw_merges;
        raw_merges.reserve(256000);
        vocab.reserve(262144);

        std::string key;
        while (cur.p < cur.end) {
            if (cur.consume('}')) break;
            if (!cur.parse_string(key) || !cur.consume(':')) return false;

            if (key == "added_tokens") {
                if (!parse_added_tokens(cur)) return false;
            } else if (key == "model") {
                if (!parse_model(cur, raw_merges)) return false;
            } else {
                if (!cur.skip_value()) return false;
            }
            if (cur.consume('}')) break;
            if (!cur.consume(',')) return false;
        }

        // Build id_to_token table (Issue #83: cap max_id to prevent OOM on crafted tokenizer.json)
        constexpr int32_t kMaxTokenizerId = 2000000;
        int32_t max_id = 0;
        for (const auto& kv : vocab) {
            if (kv.second < 0 || kv.second > kMaxTokenizerId) return false;
            if (kv.second > max_id) max_id = kv.second;
        }
        for (const auto& at : added_tokens) {
            if (at.id < 0 || at.id > kMaxTokenizerId) return false;
            if (at.id > max_id) max_id = at.id;
        }
        id_to_token.assign((size_t)max_id + 1, std::string());
        for (const auto& kv : vocab) {
            if (kv.second >= 0) id_to_token[(size_t)kv.second] = kv.first;
        }
        for (const auto& at : added_tokens) {
            if (at.id >= 0) id_to_token[(size_t)at.id] = at.content;
            id_to_added[at.id] = at;
        }

        // Sort added_tokens by length descending for greedy longest-match, and index by first byte (Issue #13)
        std::sort(added_tokens.begin(), added_tokens.end(),
                  [](const AddedToken& a, const AddedToken& b) {
                      return a.content.size() > b.content.size();
                  });
        for (int b = 0; b < 256; ++b) added_by_first_byte[b].clear();
        for (size_t i = 0; i < added_tokens.size(); ++i) {
            if (!added_tokens[i].content.empty()) {
                added_by_first_byte[(unsigned char)added_tokens[i].content[0]].push_back(i);
            }
        }

        // Cache single-byte token IDs and validate 256-byte coverage (Issue #57)
        int missing_bytes = 0;
        for (int b = 0; b < 256; ++b) {
            auto it = vocab.find(byte_to_utf8[b]);
            if (it != vocab.end()) byte_token_id[b] = it->second;
            else missing_bytes++;
        }
        unk_token_id = -1;
        for (const char* cand : {"<unk>", "<|unk|>", "<|endoftext|>"}) {
            auto it = vocab.find(cand);
            if (it != vocab.end()) { unk_token_id = it->second; break; }
        }
        if (missing_bytes > 0) {
            std::fprintf(stderr,
                "[WARN][Tokenizer] %d/256 ByteLevel byte symbols missing from vocab (fallback unk_id=%d)\n",
                missing_bytes, unk_token_id);
        }

        // Build integer-ID merge table (Issue #166: reuse single scratch string across 248k merges)
        merges.reserve(raw_merges.size() * 2);
        std::string ab;
        ab.reserve(128);
        for (size_t rank = 0; rank < raw_merges.size(); ++rank) {
            auto it_a = vocab.find(raw_merges[rank].first);
            if (it_a == vocab.end()) continue;
            auto it_b = vocab.find(raw_merges[rank].second);
            if (it_b == vocab.end()) continue;
            ab.assign(raw_merges[rank].first);
            ab.append(raw_merges[rank].second);
            auto it_ab = vocab.find(ab);
            if (it_ab == vocab.end()) continue;
            uint64_t k = pair_key(it_a->second, it_b->second);
            merges.emplace(k, MergeTarget{(int32_t)rank, it_ab->second});
        }
        // Issue #167: O(1) decode lookup tables (lazy byte decode cache + flat added-token flags)
        raw_bytes_cache.assign(id_to_token.size(), std::string());
        raw_bytes_ready.assign(id_to_token.size(), 0);
        is_special_id.assign(id_to_token.size(), 0);
        for (const auto& at : added_tokens) {
            if (at.id >= 0 && (size_t)at.id < id_to_token.size()) {
                raw_bytes_cache[(size_t)at.id] = at.content;
                raw_bytes_ready[(size_t)at.id] = 1;
                if (at.special) is_special_id[(size_t)at.id] = 1;
            }
        }
        return !vocab.empty();
    }

    static inline bool is_word_cp(uint32_t cp) {
        return is_unicode_letter(cp) || is_unicode_number(cp) || cp == '_';
    }

    static bool check_single_word_bounds(const std::string& text, size_t start, size_t len) {
        if (start > 0) {
            // Walk back to the start of the previous UTF-8 codepoint
            size_t p = start - 1;
            while (p > 0 && (((unsigned char)text[p] & 0xC0) == 0x80)) --p;
            size_t tmp = p;
            uint32_t prev_cp = utf8_decode_one(text, tmp);
            if (is_word_cp(prev_cp)) return false;
        }
        size_t end = start + len;
        if (end < text.size()) {
            size_t tmp = end;
            uint32_t next_cp = utf8_decode_one(text, tmp);
            if (is_word_cp(next_cp)) return false;
        }
        return true;
    }

    std::vector<int32_t> encode(const std::string& raw_text) const {
        std::vector<int32_t> out;
        size_t pos = 0;
        std::string segment;

        auto flush_segment = [&]() {
            if (segment.empty()) return;
            std::string norm = nfc_normalize_utf8(segment);
            std::vector<std::string> pieces;
            qwen_pretokenize(norm, pieces);
            for (const auto& piece : pieces) {
                encode_piece(piece, out);
            }
            segment.clear();
        };

        while (pos < raw_text.size()) {
            const AddedToken* matched = nullptr;
            const auto& bucket = added_by_first_byte[(unsigned char)raw_text[pos]];
            for (size_t idx : bucket) {
                const auto& at = added_tokens[idx];
                if (pos + at.content.size() <= raw_text.size() &&
                    std::memcmp(raw_text.data() + pos, at.content.data(), at.content.size()) == 0) {
                    if (at.single_word && !check_single_word_bounds(raw_text, pos, at.content.size())) {
                        continue;
                    }
                    matched = &at;
                    break;
                }
            }
            if (matched) {
                if (matched->lstrip) {
                    while (!segment.empty()) {
                        size_t p = segment.size() - 1;
                        while (p > 0 && (((unsigned char)segment[p] & 0xC0) == 0x80)) --p;
                        size_t tmp = p;
                        uint32_t cp = utf8_decode_one(segment, tmp);
                        if (is_unicode_space(cp)) segment.resize(p);
                        else break;
                    }
                }
                flush_segment();
                out.push_back(matched->id);
                pos += matched->content.size();
                if (matched->rstrip) {
                    while (pos < raw_text.size()) {
                        size_t tmp = pos;
                        uint32_t cp = utf8_decode_one(raw_text, tmp);
                        if (is_unicode_space(cp)) pos = tmp;
                        else break;
                    }
                }
            } else {
                segment.push_back(raw_text[pos++]);
            }
        }
        flush_segment();
        return out;
    }

    mutable std::vector<std::string> raw_bytes_cache;
    mutable std::vector<uint8_t> raw_bytes_ready;
    std::vector<uint8_t> is_special_id;

    const std::string& decode_token_raw_bytes_ref(int32_t id, bool skip_special = false) const {
        static const std::string kEmpty;
        if (id < 0 || (size_t)id >= id_to_token.size()) return kEmpty;
        const size_t uid = (size_t)id;
        if (skip_special && is_special_id[uid]) return kEmpty;
        if (!raw_bytes_ready[uid]) {
            const std::string& tok = id_to_token[uid];
            std::string& raw = raw_bytes_cache[uid];
            raw.reserve(tok.size());
            size_t p = 0;
            while (p < tok.size()) {
                uint32_t cp = utf8_decode_one(tok, p);
                if (cp < 512 && cp_to_byte[cp] >= 0) {
                    raw.push_back((char)(unsigned char)cp_to_byte[cp]);
                } else {
                    utf8_append_cp(raw, cp);
                }
            }
            raw_bytes_ready[uid] = 1;
        }
        return raw_bytes_cache[uid];
    }

    std::string decode_token_raw_bytes(int32_t id, bool skip_special = false) const {
        return decode_token_raw_bytes_ref(id, skip_special);
    }

    std::string decode(const std::vector<int32_t>& ids, bool skip_special = false) const {
        std::string out;
        for (int32_t id : ids) out += decode_token_raw_bytes(id, skip_special);
        return out;
    }

    // Streaming UTF-8 decoder (Issue #57): validates continuation bytes, overlong,
    // surrogates, and >U+10FFFF; replaces invalid bytes with U+FFFD while buffering
    // incomplete multi-byte sequences until complete.
    std::string decode_streaming(int32_t id, std::string& pending, bool skip_special = false) const {
        pending += decode_token_raw_bytes_ref(id, skip_special);
        std::string ready;
        ready.reserve(pending.size());
        size_t i = 0;
        while (i < pending.size()) {
            unsigned char c = (unsigned char)pending[i];
            if (c < 0x80) {
                ready.push_back((char)c);
                i += 1;
                continue;
            }
            size_t need = 0;
            if ((c & 0xE0) == 0xC0) need = 2;
            else if ((c & 0xF0) == 0xE0) need = 3;
            else if ((c & 0xF8) == 0xF0) need = 4;
            else {
                utf8_append_cp(ready, 0xFFFD);
                i += 1;
                continue;
            }
            if (i + need > pending.size()) {
                // Check already-available continuation bytes; if any are invalid, emit U+FFFD now
                bool cont_ok = true;
                for (size_t k = 1; i + k < pending.size(); ++k) {
                    if (((unsigned char)pending[i + k] & 0xC0) != 0x80) { cont_ok = false; break; }
                }
                if (cont_ok) break; // valid incomplete tail: wait for next token
                utf8_append_cp(ready, 0xFFFD);
                i += 1;
                continue;
            }
            size_t next_i = i;
            uint32_t cp = utf8_decode_one(pending, next_i);
            utf8_append_cp(ready, cp);
            i = next_i;
        }
        pending.erase(0, i);
        return ready;
    }

    // Drain a trailing incomplete UTF-8 sequence at end-of-stream as U+FFFD so JSON/stdout
    // never contains a truncated multi-byte character (Issue #133).
    std::string flush_pending_utf8(const std::string& pending) const {
        std::string out;
        size_t i = 0;
        while (i < pending.size()) {
            unsigned char c = (unsigned char)pending[i];
            if (c < 0x80) { out.push_back((char)c); i += 1; continue; }
            size_t need = 0;
            if ((c & 0xE0) == 0xC0) need = 2;
            else if ((c & 0xF0) == 0xE0) need = 3;
            else if ((c & 0xF8) == 0xF0) need = 4;
            else { utf8_append_cp(out, 0xFFFD); i += 1; continue; }
            if (i + need > pending.size()) { utf8_append_cp(out, 0xFFFD); break; }
            size_t next_i = i;
            uint32_t cp = utf8_decode_one(pending, next_i);
            utf8_append_cp(out, cp);
            i = next_i;
        }
        return out;
    }

private:
    // O(L log L) BPE merge using doubly-linked list + min-heap (Issue #13)
    void encode_piece(const std::string& piece, std::vector<int32_t>& out) const {
        if (piece.empty()) return;
        std::vector<int32_t> val;
        val.reserve(piece.size());
        for (unsigned char b : piece) {
            int32_t tid = byte_token_id[b];
            if (tid >= 0) val.push_back(tid);
            else if (unk_token_id >= 0) val.push_back(unk_token_id);
        }
        const size_t n = val.size();
        if (n <= 1) {
            if (n == 1) out.push_back(val[0]);
            return;
        }

        std::vector<int32_t> prev(n), next(n);
        std::vector<uint8_t> alive(n, 1);
        for (size_t i = 0; i < n; ++i) {
            prev[i] = (i == 0) ? -1 : (int32_t)(i - 1);
            next[i] = (i + 1 < n) ? (int32_t)(i + 1) : -1;
        }

        struct Cand {
            int32_t rank;
            int32_t left;
            int32_t right;
            int32_t a;
            int32_t b;
            int32_t merged;
            bool operator>(const Cand& o) const {
                if (rank != o.rank) return rank > o.rank;
                return left > o.left;
            }
        };
        std::priority_queue<Cand, std::vector<Cand>, std::greater<Cand>> pq;

        auto push_pair = [&](int32_t l, int32_t r) {
            if (l < 0 || r < 0) return;
            auto it = merges.find(pair_key(val[l], val[r]));
            if (it != merges.end()) {
                pq.push(Cand{it->second.rank, l, r, val[l], val[r], it->second.merged_id});
            }
        };

        for (size_t i = 0; i + 1 < n; ++i) {
            push_pair((int32_t)i, (int32_t)(i + 1));
        }

        while (!pq.empty()) {
            Cand c = pq.top();
            pq.pop();
            if (!alive[c.left] || !alive[c.right]) continue;
            if (next[c.left] != c.right) continue;
            if (val[c.left] != c.a || val[c.right] != c.b) continue;

            val[c.left] = c.merged;
            alive[c.right] = 0;
            int32_t rr = next[c.right];
            next[c.left] = rr;
            if (rr >= 0) prev[rr] = c.left;

            push_pair(prev[c.left], c.left);
            push_pair(c.left, rr);
        }

        for (int32_t i = 0; i >= 0; i = next[i]) {
            if (alive[i]) out.push_back(val[i]);
        }
    }

    bool parse_added_tokens(JsonCursor& cur) {
        if (!cur.consume('[')) return false;
        if (cur.consume(']')) return true;
        while (cur.p < cur.end) {
            if (!cur.consume('{')) return false;
            AddedToken at;
            if (!cur.consume('}')) {
                std::string k;
                while (cur.p < cur.end) {
                    if (!cur.parse_string(k) || !cur.consume(':')) return false;
                    if (k == "id") { if (!cur.parse_int(at.id)) return false; }
                    else if (k == "content") { if (!cur.parse_string(at.content)) return false; }
                    else if (k == "special") { if (!cur.parse_bool(at.special)) return false; }
                    else if (k == "single_word") { if (!cur.parse_bool(at.single_word)) return false; }
                    else if (k == "lstrip") { if (!cur.parse_bool(at.lstrip)) return false; }
                    else if (k == "rstrip") { if (!cur.parse_bool(at.rstrip)) return false; }
                    else if (k == "normalized") { if (!cur.parse_bool(at.normalized)) return false; }
                    else { if (!cur.skip_value()) return false; }
                    if (cur.consume('}')) break;
                    if (!cur.consume(',')) return false;
                }
            }
            if (at.id >= 0 && !at.content.empty()) added_tokens.push_back(std::move(at));
            if (cur.consume(']')) return true;
            if (!cur.consume(',')) return false;
        }
        return false;
    }

    bool parse_model(JsonCursor& cur, std::vector<std::pair<std::string, std::string>>& raw_merges) {
        if (!cur.consume('{')) return false;
        if (cur.consume('}')) return true;
        std::string k;
        while (cur.p < cur.end) {
            if (!cur.parse_string(k) || !cur.consume(':')) return false;
            if (k == "vocab") {
                if (!cur.consume('{')) return false;
                if (!cur.consume('}')) {
                    std::string tok;
                    int32_t id = 0;
                    while (cur.p < cur.end) {
                        if (!cur.parse_string(tok) || !cur.consume(':') || !cur.parse_int(id)) return false;
                        vocab.emplace(std::move(tok), id);
                        if (cur.consume('}')) break;
                        if (!cur.consume(',')) return false;
                    }
                }
            } else if (k == "merges") {
                if (!cur.consume('[')) return false;
                if (!cur.consume(']')) {
                    std::string a, b, pair_str;
                    while (cur.p < cur.end) {
                        cur.skip_ws();
                        if (cur.p < cur.end && *cur.p == '[') {
                            ++cur.p;
                            if (!cur.parse_string(a) || !cur.consume(',') ||
                                !cur.parse_string(b) || !cur.consume(']')) return false;
                            raw_merges.emplace_back(std::move(a), std::move(b));
                        } else {
                            if (!cur.parse_string(pair_str)) return false;
                            size_t sp = pair_str.find(' ');
                            if (sp != std::string::npos) {
                                raw_merges.emplace_back(pair_str.substr(0, sp), pair_str.substr(sp + 1));
                            }
                        }
                        if (cur.consume(']')) break;
                        if (!cur.consume(',')) return false;
                    }
                }
            } else {
                if (!cur.skip_value()) return false;
            }
            if (cur.consume('}')) return true;
            if (!cur.consume(',')) return false;
        }
        return false;
    }
};

} // namespace

static void print_usage(const char* prog) {
    std::fprintf(stderr,
        "Usage: %s [options]\n"
        "  --model <path>         Path to .mgtm model file\n"
        "  --tokenizer <path>     Path to HuggingFace tokenizer.json\n"
        "  --prompt <text>        Input prompt text (UTF-8)\n"
        "  --prompt-file <path>   Read UTF-8 prompt from file\n"
        "  --system <text>        Optional system prompt for --chat / --interactive / --serve\n"
        "  --max-tokens <N>       Max generated tokens (default: 128)\n"
        "  --max-ctx <C>          Max context length (default: 4096)\n"
        "  --device <N>           CUDA device index (default: MAGATAMA_DEVICE env or 0)\n"
        "  --temp <float>         Sampling temperature (0.0 = greedy fast path, default: 0.0)\n"
        "  --top-p <float>        Nucleus sampling threshold in (0, 1] (default: 1.0)\n"
        "  --top-k <K>            Top-K sampling cutoff (0 = disabled, default: 0)\n"
        "  --seed <N>             PRNG seed for stochastic sampling (0 = auto)\n"
        "  --vram-margin-mb <MB>  VRAM safety margin for WDDM paging guard (default: 256 Win / 128 Linux)\n"
        "  --mode <mode>          Decode mode: baseline|mtp|dflash|dspark|dfly (default: baseline)\n"
        "  --mtp <path>           Path to native MTP drafter .mgtm file\n"
        "  --dflash <path>        Path to native DFlash drafter .mgtm file\n"
        "  --verify-m <2|4|8|16>  Override fixed verify width M for mtp/dflash\n"
        "  --chat                 Wrap prompt in Qwen3.5 chat template\n"
        "  --think                Allow model thinking in --chat / --interactive / --serve (default)\n"
        "  --no-think             Insert empty <think>\\n\\n</think>\\n\\n prefix in --chat / --interactive / --serve\n"
        "  --interactive, -i      Start multi-turn interactive REPL (preserves KV + DeltaNet state)\n"
        "  --serve                Start OpenAI-compatible HTTP server (/v1/chat/completions)\n"
        "  --host <addr>          HTTP bind address for --serve (default: 127.0.0.1)\n"
        "  --port <port>          HTTP listen port for --serve (default: 8080)\n"
        "  --prefix-cache-slots <N> Host-RAM LRU prefix cache slots for --serve (default: 8, 0 disables)\n"
        "  --prefix-cache-mb <M>  Host-RAM LRU prefix cache memory cap in MiB (default: 1024)\n"
        "  --bench                Print detailed prefill/decode benchmark breakdown\n"
        "  --print-ids            Print generated token IDs after output\n"
        "  --tokenize-only        Print encoded token IDs and round-trip decode, then exit\n",
        prog);
}

int main(int argc, char** argv) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif
    using Clock = std::chrono::steady_clock;

    auto getenv_str = [](const char* k) -> std::string {
#ifdef _WIN32
        char* buf = nullptr;
        size_t len = 0;
        if (_dupenv_s(&buf, &len, k) == 0 && buf != nullptr) {
            std::string s(buf);
            std::free(buf);
            return s;
        }
        return std::string();
#else
        const char* v = std::getenv(k);
        return v ? std::string(v) : std::string();
#endif
    };
    std::string model_path  = getenv_str("MAGATAMA_MODEL");
    std::string tok_path    = getenv_str("MAGATAMA_TOKENIZER");
    std::string prompt      = "Hello! Introduce yourself briefly.";
    std::string prompt_file;
    std::string system_prompt;
    std::string mode_str    = "baseline";
    std::string mtp_path    = getenv_str("MAGATAMA_MTP");
    std::string dflash_path = getenv_str("MAGATAMA_DFLASH");
    std::string eagle3_path = getenv_str("MAGATAMA_EAGLE3");
    int32_t verify_m   = 0;
    int32_t max_tokens = 128;
    int32_t max_ctx    = 4096;
    int32_t device_id  = -1; // < 0 => defer to MAGATAMA_DEVICE env var or device 0
    float   temperature = 0.0f;
    float   top_p       = 1.0f;
    int32_t top_k       = 0;
    uint64_t seed       = 0;
    int32_t vram_margin_mb = -1;
    bool use_chat      = false;
    bool no_think      = false;
    bool interactive   = false;
    bool serve_mode    = false;
    std::string serve_host = "127.0.0.1";
    int32_t serve_port = 8080;
    int32_t prefix_cache_slots = 8;
    int32_t prefix_cache_mb    = 1024;
    bool bench_mode    = false;
    bool print_ids     = false;
    bool tokenize_only = false;

    auto args = get_utf8_args(argc, argv);
    for (size_t i = 1; i < args.size(); ++i) {
        const std::string& a = args[i];
        if ((a == "--model" || a == "-m") && i + 1 < args.size()) {
            model_path = args[++i];
        } else if ((a == "--tokenizer" || a == "-t") && i + 1 < args.size()) {
            tok_path = args[++i];
        } else if ((a == "--prompt" || a == "-p") && i + 1 < args.size()) {
            prompt = args[++i];
        } else if (a == "--prompt-file" && i + 1 < args.size()) {
            prompt_file = args[++i];
        } else if (a == "--system" && i + 1 < args.size()) {
            system_prompt = args[++i];
        } else if (a == "--mode" && i + 1 < args.size()) {
            mode_str = args[++i];
        } else if (a == "--mtp" && i + 1 < args.size()) {
            mtp_path = args[++i];
        } else if (a == "--dflash" && i + 1 < args.size()) {
            dflash_path = args[++i];
        } else if (a == "--eagle3" && i + 1 < args.size()) {
            eagle3_path = args[++i];
        } else if (a == "--verify-m" && i + 1 < args.size()) {
            const std::string& val = args[++i];
            char* endp = nullptr; errno = 0;
            long v = std::strtol(val.c_str(), &endp, 10);
            if (errno != 0 || !endp || *endp != '\0' || v < INT_MIN || v > INT_MAX) {
                std::fprintf(stderr, "[ERROR] Invalid integer for %s: %s\n", a.c_str(), val.c_str()); return 1;
            }
            verify_m = (int32_t)v;
        } else if ((a == "--max-tokens" || a == "-n") && i + 1 < args.size()) {
            const std::string& val = args[++i];
            char* endp = nullptr; errno = 0;
            long v = std::strtol(val.c_str(), &endp, 10);
            if (errno != 0 || !endp || *endp != '\0' || v < 0 || v > INT_MAX) {
                std::fprintf(stderr, "[ERROR] Invalid integer for %s: %s\n", a.c_str(), val.c_str()); return 1;
            }
            max_tokens = (int32_t)v;
        } else if ((a == "--max-ctx" || a == "-c") && i + 1 < args.size()) {
            const std::string& val = args[++i];
            char* endp = nullptr; errno = 0;
            long v = std::strtol(val.c_str(), &endp, 10);
            if (errno != 0 || !endp || *endp != '\0' || v <= 0 || v > INT_MAX) {
                std::fprintf(stderr, "[ERROR] Invalid integer for %s: %s\n", a.c_str(), val.c_str()); return 1;
            }
            max_ctx = (int32_t)v;
        } else if (a == "--device" && i + 1 < args.size()) {
            const std::string& val = args[++i];
            char* endp = nullptr; errno = 0;
            long v = std::strtol(val.c_str(), &endp, 10);
            if (errno != 0 || !endp || *endp != '\0' || v < 0 || v > INT_MAX) {
                std::fprintf(stderr, "[ERROR] Invalid integer for %s: %s\n", a.c_str(), val.c_str()); return 1;
            }
            device_id = (int32_t)v;
        } else if ((a == "--temp" || a == "--temperature") && i + 1 < args.size()) {
            const std::string& val = args[++i];
            char* endp = nullptr; errno = 0;
            float v = std::strtof(val.c_str(), &endp);
            if (errno != 0 || !endp || *endp != '\0' || !std::isfinite(v) || v < 0.0f) {
                std::fprintf(stderr, "[ERROR] Invalid float for %s: %s\n", a.c_str(), val.c_str()); return 1;
            }
            temperature = v;
        } else if (a == "--top-p" && i + 1 < args.size()) {
            const std::string& val = args[++i];
            char* endp = nullptr; errno = 0;
            float v = std::strtof(val.c_str(), &endp);
            if (errno != 0 || !endp || *endp != '\0' || !std::isfinite(v) || v < 0.0f || v > 1.0f) {
                std::fprintf(stderr, "[ERROR] Invalid float for %s: %s\n", a.c_str(), val.c_str()); return 1;
            }
            top_p = v;
        } else if (a == "--top-k" && i + 1 < args.size()) {
            const std::string& val = args[++i];
            char* endp = nullptr; errno = 0;
            long v = std::strtol(val.c_str(), &endp, 10);
            if (errno != 0 || !endp || *endp != '\0' || v < 0 || v > INT_MAX) {
                std::fprintf(stderr, "[ERROR] Invalid integer for %s: %s\n", a.c_str(), val.c_str()); return 1;
            }
            top_k = (int32_t)v;
        } else if (a == "--seed" && i + 1 < args.size()) {
            const std::string& val = args[++i];
            char* endp = nullptr; errno = 0;
            unsigned long long v = std::strtoull(val.c_str(), &endp, 10);
            if (errno != 0 || !endp || *endp != '\0') {
                std::fprintf(stderr, "[ERROR] Invalid uint64 for %s: %s\n", a.c_str(), val.c_str()); return 1;
            }
            seed = (uint64_t)v;
        } else if (a == "--vram-margin-mb" && i + 1 < args.size()) {
            const std::string& val = args[++i];
            char* endp = nullptr; errno = 0;
            long v = std::strtol(val.c_str(), &endp, 10);
            if (errno != 0 || !endp || *endp != '\0' || v < 0 || v > INT_MAX) {
                std::fprintf(stderr, "[ERROR] Invalid integer for %s: %s\n", a.c_str(), val.c_str()); return 1;
            }
            vram_margin_mb = (int32_t)v;
        } else if (a == "--chat") {
            use_chat = true;
        } else if (a == "--think") {
            no_think = false;
        } else if (a == "--no-think") {
            no_think = true;
        } else if (a == "--interactive" || a == "-i") {
            interactive = true;
        } else if (a == "--serve") {
            serve_mode = true;
        } else if (a == "--host" && i + 1 < args.size()) {
            serve_host = args[++i];
        } else if (a == "--port" && i + 1 < args.size()) {
            const std::string& val = args[++i];
            char* endp = nullptr; errno = 0;
            long v = std::strtol(val.c_str(), &endp, 10);
            if (errno != 0 || !endp || *endp != '\0' || v <= 0 || v > 65535) {
                std::fprintf(stderr, "[ERROR] Invalid port for %s: %s\n", a.c_str(), val.c_str()); return 1;
            }
            serve_port = (int32_t)v;
        } else if (a == "--prefix-cache-slots" && i + 1 < args.size()) {
            const std::string& val = args[++i];
            char* endp = nullptr; errno = 0;
            long v = std::strtol(val.c_str(), &endp, 10);
            if (errno != 0 || !endp || *endp != '\0' || v < 0 || v > INT_MAX) {
                std::fprintf(stderr, "[ERROR] Invalid integer for %s: %s\n", a.c_str(), val.c_str()); return 1;
            }
            prefix_cache_slots = (int32_t)v;
        } else if (a == "--prefix-cache-mb" && i + 1 < args.size()) {
            const std::string& val = args[++i];
            char* endp = nullptr; errno = 0;
            long v = std::strtol(val.c_str(), &endp, 10);
            if (errno != 0 || !endp || *endp != '\0' || v < 0 || v > INT_MAX) {
                std::fprintf(stderr, "[ERROR] Invalid integer for %s: %s\n", a.c_str(), val.c_str()); return 1;
            }
            prefix_cache_mb = (int32_t)v;
        } else if (a == "--bench") {
            bench_mode = true;
        } else if (a == "--print-ids") {
            print_ids = true;
        } else if (a == "--tokenize-only") {
            tokenize_only = true;
        } else if (a == "--help" || a == "-h") {
            print_usage(args[0].c_str());
            return 0;
        } else {
            std::fprintf(stderr, "[ERROR] Unknown argument: %s\n", a.c_str());
            print_usage(args[0].c_str());
            return 1;
        }
    }

    magatama::SpecMode spec_mode = magatama::SpecMode::BASELINE;
    if (mode_str == "baseline")      spec_mode = magatama::SpecMode::BASELINE;
    else if (mode_str == "mtp")      spec_mode = magatama::SpecMode::MTP;
    else if (mode_str == "dflash")   spec_mode = magatama::SpecMode::DFLASH;
    else if (mode_str == "dspark")   spec_mode = magatama::SpecMode::DSPARK;
    else if (mode_str == "dfly")     spec_mode = magatama::SpecMode::DFLY;
    else if (mode_str == "suffix")   spec_mode = magatama::SpecMode::SUFFIX;
    else if (mode_str == "eagle3")      spec_mode = magatama::SpecMode::EAGLE3;
    else if (mode_str == "eagle3-tree") spec_mode = magatama::SpecMode::EAGLE3_TREE;
    else {
        std::fprintf(stderr, "[ERROR] Unknown --mode: %s (expected baseline|mtp|dflash|dspark|dfly|suffix|eagle3|eagle3-tree)\n", mode_str.c_str());
        return 1;
    }

    if (verify_m != 0 && verify_m != 2 && verify_m != 4 && verify_m != 8 && verify_m != 16) {
        std::fprintf(stderr, "[ERROR] Invalid --verify-m %d (expected 2, 4, 8, or 16)\n", verify_m);
        return 1;
    }

    if (!prompt_file.empty()) {
        std::ifstream pf(prompt_file, std::ios::binary);
        if (!pf) {
            std::fprintf(stderr, "[ERROR] Cannot open prompt file: %s\n", prompt_file.c_str());
            return 1;
        }
        prompt.assign((std::istreambuf_iterator<char>(pf)), std::istreambuf_iterator<char>());
    }

    if (serve_mode && interactive) {
        std::fprintf(stderr, "[ERROR] --serve and --interactive cannot be used together.\n");
        return 1;
    }

    if (tok_path.empty()) {
        std::fprintf(stderr, "[ERROR] Missing required --tokenizer <path> (or MAGATAMA_TOKENIZER env var)\n");
        print_usage(args[0].c_str());
        return 1;
    }
    if (!tokenize_only && model_path.empty()) {
        std::fprintf(stderr, "[ERROR] Missing required --model <path> (or MAGATAMA_MODEL env var)\n");
        print_usage(args[0].c_str());
        return 1;
    }

    auto t_tok0 = Clock::now();
    ByteLevelBPETokenizer tok;
    if (!tok.load_from_file(tok_path)) {
        std::fprintf(stderr, "[ERROR] Failed to load tokenizer from %s\n", tok_path.c_str());
        return 1;
    }
    double tok_load_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_tok0).count();

    std::string full_prompt = prompt;
    if (use_chat) {
        full_prompt.clear();
        if (!system_prompt.empty()) {
            full_prompt += "<|im_start|>system\n" + system_prompt + "<|im_end|>\n";
        }
        full_prompt += "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n";
        if (no_think) full_prompt += "<think>\n\n</think>\n\n";
    }

    std::vector<int32_t> prompt_ids = tok.encode(full_prompt);
    if (prompt_ids.empty()) {
        std::fprintf(stderr, "[ERROR] Encoded prompt is empty.\n");
        return 1;
    }

    if (tokenize_only) {
        std::printf("Tokenizer loaded in %.1f ms (vocab=%zu, merges=%zu, added=%zu)\n",
                    tok_load_ms, tok.vocab.size(), tok.merges.size(), tok.added_tokens.size());
        std::printf("Token count: %zu\nIDs: [", prompt_ids.size());
        for (size_t i = 0; i < prompt_ids.size(); ++i) {
            std::printf("%d%s", prompt_ids[i], (i + 1 < prompt_ids.size()) ? ", " : "");
        }
        std::printf("]\nDecoded: %s\n", tok.decode(prompt_ids, false).c_str());
        return 0;
    }

    // Configure VRAM safety margin before model load (Issue #28, #83)
    if (vram_margin_mb >= 0) {
        int32_t mrc = magatama_set_vram_margin_mb(vram_margin_mb);
        if (mrc != 0) {
            std::fprintf(stderr, "[WARN] magatama_set_vram_margin_mb(%d) failed (rc=%d)\n", vram_margin_mb, mrc);
        }
    }

    // Load model via magatama_cuda.lib
    void* handle = nullptr;
    MgtmModelInfo info{};
    auto t_load0 = Clock::now();
    int32_t rc = (device_id >= 0)
        ? magatama_model_load_on_device(device_id, model_path.c_str(), max_ctx, &handle, &info)
        : magatama_model_load(model_path.c_str(), max_ctx, &handle, &info);
    double load_s = std::chrono::duration<double>(Clock::now() - t_load0).count();
    if (rc != 0 || !handle) {
        std::fprintf(stderr, "[ERROR] magatama_model_load failed (rc=%d)\n", rc);
        return 1;
    }

    // Apply GPU sampling configuration (Issue #27)
    {
        MgtmSamplingParams sp{};
        sp.temperature = temperature;
        sp.top_p       = top_p;
        sp.top_k       = top_k;
        sp.seed        = (seed != 0) ? seed : (uint64_t)std::time(nullptr);
        int32_t src = magatama_model_set_sampling(handle, &sp);
        if (src != 0) {
            std::fprintf(stderr, "[WARN] magatama_model_set_sampling failed (rc=%d)\n", src);
        }
    }

    std::printf("[LOADED] model=%.2fs | tokenizer=%.1fms | layers=%d hidden=%d vocab=%d max_ctx=%d\n"
                "  VRAM weights=%.1f MiB | state+KV=%.1f MiB | host_embed=%.1f MiB | free_VRAM=%.1f MiB | guard_margin=%d MiB\n",
                load_s, tok_load_ms, info.num_layers, info.hidden_size, info.vocab_size, info.max_ctx,
                (double)info.vram_weights_bytes / 1048576.0,
                (double)info.vram_state_kv_bytes / 1048576.0,
                (double)info.host_embed_bytes / 1048576.0,
                (double)info.free_vram_after_load / 1048576.0,
                magatama_get_vram_margin_mb());
    std::fflush(stdout);

    const int32_t n_prompt = (int32_t)prompt_ids.size();
    if (n_prompt >= max_ctx) {
        std::fprintf(stderr, "[ERROR] Prompt length (%d) >= max_ctx (%d)\n", n_prompt, max_ctx);
        magatama_model_free(handle);
        return 1;
    }

    // Load native speculative drafter(s) according to --mode
    void* mtp_handle    = nullptr;
    void* dflash_handle = nullptr;
    void* eagle3_handle = nullptr;
    auto cleanup_all = [&]() {
        if (eagle3_handle) { magatama_eagle3_free(eagle3_handle); eagle3_handle = nullptr; }
        if (dflash_handle) { magatama_dflash_free(dflash_handle); dflash_handle = nullptr; }
        if (mtp_handle)    { magatama_mtp_free(mtp_handle);       mtp_handle    = nullptr; }
        if (handle)        { magatama_model_free(handle);         handle        = nullptr; }
    };

    const bool want_eagle3 = (spec_mode == magatama::SpecMode::EAGLE3)
                          || (spec_mode == magatama::SpecMode::EAGLE3_TREE)
                          || (spec_mode == magatama::SpecMode::DSPARK && !eagle3_path.empty());
    const bool want_mtp = (spec_mode == magatama::SpecMode::MTP)
                       || (spec_mode == magatama::SpecMode::DFLY)
                       || (spec_mode == magatama::SpecMode::DSPARK && !want_eagle3 && (!mtp_path.empty() || dflash_path.empty()));
    const bool want_dflash = (spec_mode == magatama::SpecMode::DFLASH)
                          || (spec_mode == magatama::SpecMode::DFLY)
                          || (spec_mode == magatama::SpecMode::DSPARK && !want_eagle3 && !dflash_path.empty());

    if (want_eagle3 && eagle3_path.empty()) {
        std::fprintf(stderr, "[ERROR] --mode %s requires --eagle3 <path> (or MAGATAMA_EAGLE3 env var)\n", mode_str.c_str());
        cleanup_all();
        return 1;
    }
    if (want_mtp && mtp_path.empty()) {
        std::fprintf(stderr, "[ERROR] --mode %s requires --mtp <path> (or MAGATAMA_MTP env var)\n", mode_str.c_str());
        cleanup_all();
        return 1;
    }
    if (want_dflash && dflash_path.empty()) {
        std::fprintf(stderr, "[ERROR] --mode %s requires --dflash <path> (or MAGATAMA_DFLASH env var)\n", mode_str.c_str());
        cleanup_all();
        return 1;
    }

    if (want_eagle3) {
        auto t_e0 = Clock::now();
        rc = magatama_eagle3_load(handle, eagle3_path.c_str(), max_ctx, &eagle3_handle);
        double e_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_e0).count();
        if (rc != 0 || !eagle3_handle) {
            std::fprintf(stderr, "[ERROR] magatama_eagle3_load failed (%s, rc=%d)\n", eagle3_path.c_str(), rc);
            cleanup_all();
            return 1;
        }
        int32_t e_taps[3] = {2, 16, 29};
        int32_t e_h = 0, e_v = 0;
        uint64_t e_bytes = 0;
        magatama_eagle3_get_info(eagle3_handle, e_taps, &e_h, &e_v, &e_bytes);
        std::printf("[LOADED] EAGLE-3 drafter=%s (H=%d, draft_vocab=%d, taps=[%d,%d,%d], VRAM=%.1f MiB, %.1f ms)\n",
                    eagle3_path.c_str(), e_h, e_v, e_taps[0], e_taps[1], e_taps[2],
                    (double)e_bytes / 1048576.0, e_ms);
    }
    if (want_mtp) {
        auto t_m0 = Clock::now();
        rc = magatama_mtp_load(handle, mtp_path.c_str(), max_ctx, &mtp_handle);
        double m_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_m0).count();
        if (rc != 0 || !mtp_handle) {
            std::fprintf(stderr, "[ERROR] magatama_mtp_load failed (%s, rc=%d)\n", mtp_path.c_str(), rc);
            cleanup_all();
            return 1;
        }
        std::printf("[LOADED] MTP drafter=%s (%.1f ms)\n", mtp_path.c_str(), m_ms);
    }
    if (want_dflash) {
        auto t_d0 = Clock::now();
        rc = magatama_dflash_load(handle, dflash_path.c_str(), max_ctx, &dflash_handle);
        double d_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_d0).count();
        if (rc != 0 || !dflash_handle) {
            std::fprintf(stderr, "[ERROR] magatama_dflash_load failed (%s, rc=%d)\n", dflash_path.c_str(), rc);
            cleanup_all();
            return 1;
        }
        std::printf("[LOADED] DFlash drafter=%s (%.1f ms)\n", dflash_path.c_str(), d_ms);
    }

    // Configure target hidden-state tap layers BEFORE prefill
    if (eagle3_handle) {
        int32_t e_taps[3] = {2, 16, 29};
        magatama_eagle3_get_info(eagle3_handle, e_taps, nullptr, nullptr, nullptr);
        rc = magatama_model_set_tap_layers(handle, e_taps, 3);
    } else if (mtp_handle && dflash_handle) {
        static const int32_t kTaps9[9] = {1, 5, 9, 13, 17, 21, 25, 29, 31};
        rc = magatama_model_set_tap_layers(handle, kTaps9, 9);
    } else if (dflash_handle) {
        static const int32_t kTaps8[8] = {1, 5, 9, 13, 17, 21, 25, 29};
        rc = magatama_model_set_tap_layers(handle, kTaps8, 8);
    } else if (mtp_handle) {
        static const int32_t kTaps1[1] = {31};
        rc = magatama_model_set_tap_layers(handle, kTaps1, 1);
    } else {
        rc = magatama_model_set_tap_layers(handle, nullptr, 0);
    }
    if (rc != 0) {
        std::fprintf(stderr, "[ERROR] magatama_model_set_tap_layers failed (rc=%d)\n", rc);
        cleanup_all();
        return 1;
    }
    if (dflash_handle) {
        const bool need_m = (spec_mode == magatama::SpecMode::DSPARK || spec_mode == magatama::SpecMode::DFLY);
        magatama_dflash_warmup(handle, dflash_handle, need_m ? 1 : 0);
    }
    // Pre-capture CUDA Graph instances for batch verification + prefill M in {1, 2, 4, 8, 16[, 32, 64]}
    // with both want_logits=1 and want_logits=0 (Issues #23, #24, #153), and warn on failure (Issue #128).
    // Cap at 0x1F (M<=16) when dflash_handle is active so d_tap_buf (MAX_BATCH=16) is never exceeded.
    {
        auto t_w0 = Clock::now();
        const bool is_spec = (spec_mode != magatama::SpecMode::BASELINE);
        const int32_t m_mask = dflash_handle ? 0x1F : 0x7F;
        const int32_t l_mask = 0x3;  // both want_logits=1 (bit0) and want_logits=0 (bit1)
        int32_t w_rc = magatama_model_warmup_graphs(handle, m_mask, l_mask, is_spec ? 1 : 0);
        double w_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_w0).count();
        if (w_rc != 0) {
            std::fprintf(stderr, "[WARN] magatama_model_warmup_graphs failed (rc=%d, %.1f ms); continuing with fallback\n", w_rc, w_ms);
        } else if (bench_mode) {
            int32_t pp = magatama_model_is_deltanet_pingpong(handle);
            std::printf("[WARMUP] CUDA Graphs pre-captured (mask=0x%X, %.1f ms) | DeltaNet Ping-Pong=%s\n",
                        m_mask, w_ms, (pp == 1) ? "VRAM (0ms rollback)" : "host-fallback");
        }
    }
    std::fflush(stdout);

    // Resolve EOS token IDs (Issue #68): metadata JSON -> tokenizer special tokens -> Qwen3.5 fallback
    std::vector<int32_t> eos_ids;
    {
        int32_t meta_eos[16];
        int32_t n_meta_eos = magatama_model_get_eos_ids(handle, meta_eos, 16);
        for (int32_t i = 0; i < n_meta_eos; ++i) {
            if (std::find(eos_ids.begin(), eos_ids.end(), meta_eos[i]) == eos_ids.end()) {
                eos_ids.push_back(meta_eos[i]);
            }
        }
        for (const auto& at : tok.added_tokens) {
            if (at.content == "<|im_end|>" || at.content == "<|endoftext|>") {
                if (std::find(eos_ids.begin(), eos_ids.end(), at.id) == eos_ids.end()) {
                    eos_ids.push_back(at.id);
                }
            }
        }
        if (eos_ids.empty()) {
            eos_ids.push_back(248046);
            eos_ids.push_back(248044);
        }
    }
    auto is_eos = [&](int32_t tid) -> bool {
        for (int32_t e : eos_ids) { if (tid == e) return true; }
        return false;
    };
    const int32_t primary_eos_id = eos_ids.front();

    // Shared batched prefill helper (compute_logits=0 only): advances `pos` across `n` tokens
    auto run_prefill_no_logits = [&](const int32_t* ids_ptr, int32_t n, int32_t& pos_io, double* out_gpu_ms) -> int32_t {
        static const int32_t kC[7] = {64, 32, 16, 8, 4, 2, 1};
        const int32_t max_chunk = dflash_handle ? 16 : 64;
        if (n <= 0) {
            if (out_gpu_ms) *out_gpu_ms = 0.0;
            return 0;
        }
        if (pos_io + n >= max_ctx) return -1;
        int32_t dummy[64];
        int32_t idx = 0;
        double gpu_ms = 0.0;
        while (idx < n) {
            int32_t rem = n - idx;
            int32_t chunk = 1;
            for (int c = 0; c < 7; ++c) {
                if (kC[c] <= rem && kC[c] <= max_chunk) { chunk = kC[c]; break; }
            }
            float ms = 0.0f;
            int32_t err = magatama_model_step_batch(handle, ids_ptr + idx, chunk, pos_io, 0, dummy, &ms);
            if (err != 0) return err;
            if (dflash_handle) {
                err = magatama_dflash_ingest_ctx(handle, dflash_handle, chunk, pos_io);
                if (err != 0) return err;
            }
            gpu_ms += (double)ms;
            idx += chunk;
            pos_io += chunk;
        }
        if (out_gpu_ms) *out_gpu_ms = gpu_ms;
        return 0;
    };

    // Shared batched prefill helper: advances `pos` across `ids` and outputs first predicted token
    auto run_prefill_ids = [&](const std::vector<int32_t>& ids, int32_t& pos_io, int32_t& out_first_tok, double* out_gpu_ms) -> int32_t {
        int32_t n = (int32_t)ids.size();
        if (n <= 0 || pos_io + n >= max_ctx) return -1;
        double gpu_ms = 0.0;
        if (n > 1) {
            int32_t err = run_prefill_no_logits(ids.data(), n - 1, pos_io, &gpu_ms);
            if (err != 0) return err;
        }
        {
            float ms = 0.0f;
            int32_t err = magatama_model_step_batch(handle, &ids[(size_t)(n - 1)], 1, pos_io, 1, &out_first_tok, &ms);
            if (err != 0) return err;
            if (dflash_handle) {
                err = magatama_dflash_ingest_ctx(handle, dflash_handle, 1, pos_io);
                if (err != 0) return err;
            }
            gpu_ms += (double)ms;
            pos_io += 1;
        }
        if (out_gpu_ms) *out_gpu_ms = gpu_ms;
        return 0;
    };

    auto reset_drafters = [&]() {
        if (dflash_handle) magatama_dflash_crop_kv(dflash_handle, 0);
        if (mtp_handle)    magatama_mtp_sync_kv_pos(mtp_handle, 0);
        if (eagle3_handle) magatama_eagle3_sync_kv_pos(eagle3_handle, 0);
    };

    // Issue #111: Dedicated background detokenize + stdout printer thread so Windows console/pipe I/O
    // never stalls GPU dispatch between decode/verify steps.
    struct AsyncTokenPrinter {
        const ByteLevelBPETokenizer& tokenizer;
        std::mutex mu;
        std::condition_variable cv;
        std::vector<int32_t> ring;
        bool done = false;
        std::thread worker;

        explicit AsyncTokenPrinter(const ByteLevelBPETokenizer& t) : tokenizer(t) {
            ring.reserve(64);
            worker = std::thread([this]() {
                std::string pending;
                std::vector<int32_t> batch;
                batch.reserve(64);
                for (;;) {
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv.wait(lk, [&]() { return !ring.empty() || done; });
                        if (ring.empty() && done) break;
                        batch.swap(ring);
                    }
                    std::string out_chunk;
                    for (int32_t tid : batch) {
                        std::string s = tokenizer.decode_streaming(tid, pending, true);
                        if (!s.empty()) out_chunk += s;
                    }
                    batch.clear();
                    if (!out_chunk.empty()) {
                        std::fwrite(out_chunk.data(), 1, out_chunk.size(), stdout);
                        std::fflush(stdout);
                    }
                }
                if (!pending.empty()) {
                    std::string tail = tokenizer.flush_pending_utf8(pending);
                    std::fwrite(tail.data(), 1, tail.size(), stdout);
                    std::fflush(stdout);
                }
            });
        }

        void push(int32_t tok_id) {
            {
                std::lock_guard<std::mutex> lk(mu);
                ring.push_back(tok_id);
            }
            cv.notify_one();
        }

        void finish() {
            if (!worker.joinable()) return;
            {
                std::lock_guard<std::mutex> lk(mu);
                done = true;
            }
            cv.notify_one();
            worker.join();
        }

        ~AsyncTokenPrinter() { finish(); }
    };

    // Issue #92: Shared SpeculativeScheduler decode helper used by Batch, REPL, and --serve
    auto run_spec_decode = [&](int32_t first_token,
                               int32_t& pos_io,
                               int32_t max_rem_tokens,
                               const std::vector<int32_t>& suffix_seed_ids,
                               const std::function<bool(int32_t)>& on_token,
                               magatama::SpecStats* out_stats,
                               double* out_gpu_ms) -> int32_t {
        if (max_rem_tokens <= 0 || pos_io >= max_ctx) return 0;

        struct SpecRuntime {
            void* target = nullptr;
            void* mtp    = nullptr;
            void* dflash = nullptr;
            void* eagle3 = nullptr;
            int32_t max_ctx = 4096;
            int32_t mtp_saved_kv_pos = 0;
            int32_t last_draft_count = 0;
            int32_t last_draft_token = -1;
            int32_t last_draft_pos = 0;
        } rt{handle, mtp_handle, dflash_handle, eagle3_handle, max_ctx, 0, 0};

        magatama::TargetCallbacks target_cb;
        target_cb.handle = handle;
        target_cb.step = [&](void* h, int32_t token_id, int32_t p, int32_t compute_logits,
                             int32_t* out_next_token, float* out_step_ms) -> int32_t {
            return magatama_model_step_batch(h, &token_id, 1, p, compute_logits, out_next_token, out_step_ms);
        };
        target_cb.step_batch = [&](void* h, const int32_t* token_ids, int32_t M, int32_t pos0,
                                   int32_t compute_logits, int32_t* out_next_tokens, float* out_step_ms) -> int32_t {
            return magatama_model_step_batch(h, token_ids, M, pos0, compute_logits, out_next_tokens, out_step_ms);
        };
        target_cb.verify_batch = [](void* h, const int32_t* token_ids, int32_t M, int32_t pos0,
                                    int32_t eos_tok, int32_t* out_n_acc, int32_t* out_n_emit,
                                    int32_t* out_hit_eos, int32_t* out_emitted, float* out_step_ms) -> int32_t {
            MgtmVerifyPacket pkt{};
            int32_t err = magatama_model_verify_batch(h, token_ids, M, pos0, eos_tok, &pkt, out_step_ms);
            if (err != 0) return err;
            if (out_n_acc)   *out_n_acc   = pkt.n_accepted;
            if (out_n_emit)  *out_n_emit  = pkt.n_emitted;
            if (out_hit_eos) *out_hit_eos = pkt.hit_eos;
            if (out_emitted) {
                const int32_t copy_n = pkt.n_accepted + 1;
                for (int32_t i = 0; i < copy_n && i < 16; ++i) {
                    out_emitted[i] = pkt.emitted_tokens[i];
                }
            }
            return 0;
        };
        target_cb.snapshot_state    = magatama_model_snapshot_state;
        target_cb.restore_state     = magatama_model_restore_state;
        target_cb.rollback_deltanet = magatama_model_rollback_deltanet;
        target_cb.step_tree         = magatama_model_step_tree;
        target_cb.commit_tree_path  = magatama_model_commit_tree_path;

        magatama::DrafterCallbacks mtp_cb;
        if (eagle3_handle) {
            mtp_cb.kind = magatama::DrafterKind::MTP;
            mtp_cb.user_data = &rt;
            mtp_cb.max_k = 7;
            mtp_cb.is_autoregressive = true;
            mtp_cb.draft_block = [](void* ud, const magatama::DraftRequest& req, magatama::DraftOutput* out) -> int32_t {
                auto* r = static_cast<SpecRuntime*>(ud);
                r->mtp_saved_kv_pos = magatama_eagle3_get_kv_pos(r->eagle3);
                int32_t rem = (std::min)(r->max_ctx - req.pos - 1, r->max_ctx - r->mtp_saved_kv_pos - 1);
                int32_t k_eff = (std::min)(req.max_draft_tokens, rem);
                if (k_eff <= 0) { out->count = 0; out->has_margins = false; out->draft_ms = 0.0f; return 0; }
                r->last_draft_count = k_eff;
                r->last_draft_pos = req.pos;
                float dms = 0.0f;
                int32_t err = magatama_eagle3_draft(
                    r->target, r->eagle3,
                    req.last_token, req.pos, req.tap_row_idx, k_eff,
                    out->tokens, out->margins, &dms
                );
                if (err != 0) return err;
                r->last_draft_token = out->tokens[k_eff - 1];
                out->count = k_eff;
                out->has_margins = true;
                out->draft_ms = dms;
                return 0;
            };
            mtp_cb.draft_step = [](void* ud, int32_t step, int32_t prev_token, int32_t p,
                                   int32_t tap_row, int32_t, int32_t* out_tok, float* out_margin, bool* out_has_m) -> int32_t {
                auto* r = static_cast<SpecRuntime*>(ud);
                if (step == 0) {
                    r->mtp_saved_kv_pos = magatama_eagle3_get_kv_pos(r->eagle3);
                    r->last_draft_count = 0;
                    r->last_draft_pos = p;
                    r->last_draft_token = -1;
                }
                int32_t cur_kv = magatama_eagle3_get_kv_pos(r->eagle3);
                if (p + 1 >= r->max_ctx || cur_kv + 1 >= r->max_ctx) return -6;
                float dms = 0.0f;
                int32_t err = magatama_eagle3_draft(
                    r->target, r->eagle3,
                    prev_token, p, (step == 0) ? tap_row : -1, 1,
                    out_tok, out_margin, &dms
                );
                if (err != 0) return err;
                r->last_draft_count = step + 1;
                r->last_draft_token = *out_tok;
                if (out_has_m) *out_has_m = true;
                return 0;
            };
            mtp_cb.on_commit = [](void* ud, int32_t, int32_t n_emitted, int32_t, int32_t, int32_t, int32_t) {
                auto* r = static_cast<SpecRuntime*>(ud);
                int32_t adv = (n_emitted < r->last_draft_count) ? n_emitted : r->last_draft_count;
                magatama_eagle3_sync_kv_pos(r->eagle3, r->mtp_saved_kv_pos + adv);
                // Issue #136: On full accept (n_emitted == K+1), ingest the final accepted draft token
                // into the drafter KV cache so context never permanently lags target by 1 token.
                if (n_emitted > r->last_draft_count && r->last_draft_count > 0 && r->last_draft_token >= 0 &&
                    r->mtp_saved_kv_pos + r->last_draft_count + 1 < r->max_ctx) {
                    int32_t dummy_tok = 0;
                    float dummy_ms = 0.0f;
                    magatama_eagle3_draft(
                        r->target, r->eagle3,
                        r->last_draft_token, r->last_draft_pos + r->last_draft_count,
                        r->last_draft_count - 1, 1, &dummy_tok, nullptr, &dummy_ms
                    );
                }
            };
            mtp_cb.draft_tree = [](void* ud, int32_t last_tok, int32_t p, int32_t tap_row,
                                   magatama::SpecTree* tree, float* out_ms) -> int32_t {
                auto* r = static_cast<SpecRuntime*>(ud);
                r->mtp_saved_kv_pos = magatama_eagle3_get_kv_pos(r->eagle3);
                return magatama_eagle3_draft_tree(
                    r->target, r->eagle3, last_tok, p, tap_row,
                    tree->num_nodes, tree->parent, tree->depth, tree->tokens, out_ms
                );
            };
            mtp_cb.on_commit_tree = [](void* ud, const int32_t* accepted_nodes, int32_t num_accepted) {
                auto* r = static_cast<SpecRuntime*>(ud);
                magatama_eagle3_commit_tree_kv(r->eagle3, r->mtp_saved_kv_pos, accepted_nodes, num_accepted);
            };
        } else if (mtp_handle) {
            mtp_cb.kind = magatama::DrafterKind::MTP;
            mtp_cb.user_data = &rt;
            mtp_cb.max_k = 7;
            mtp_cb.is_autoregressive = true;
            mtp_cb.draft_block = [](void* ud, const magatama::DraftRequest& req, magatama::DraftOutput* out) -> int32_t {
                auto* r = static_cast<SpecRuntime*>(ud);
                r->mtp_saved_kv_pos = magatama_mtp_get_kv_pos(r->mtp);
                int32_t rem = (std::min)(r->max_ctx - req.pos - 1, r->max_ctx - r->mtp_saved_kv_pos - 1);
                int32_t k_eff = (std::min)(req.max_draft_tokens, rem);
                if (k_eff <= 0) { out->count = 0; out->has_margins = false; out->draft_ms = 0.0f; return 0; }
                r->last_draft_count = k_eff;
                r->last_draft_pos = req.pos;
                float dms = 0.0f;
                int32_t err = magatama_mtp_draft(
                    r->target, r->mtp,
                    req.last_token, req.pos, req.tap_row_idx, k_eff,
                    out->tokens, out->margins, &dms
                );
                if (err != 0) return err;
                r->last_draft_token = out->tokens[k_eff - 1];
                out->count = k_eff;
                out->has_margins = true;
                out->draft_ms = dms;
                return 0;
            };
            mtp_cb.draft_step = [](void* ud, int32_t step, int32_t prev_token, int32_t p,
                                   int32_t tap_row, int32_t, int32_t* out_tok, float* out_margin, bool* out_has_m) -> int32_t {
                auto* r = static_cast<SpecRuntime*>(ud);
                if (step == 0) {
                    r->mtp_saved_kv_pos = magatama_mtp_get_kv_pos(r->mtp);
                    r->last_draft_count = 0;
                    r->last_draft_pos = p;
                    r->last_draft_token = -1;
                }
                int32_t cur_kv = magatama_mtp_get_kv_pos(r->mtp);
                if (p + 1 >= r->max_ctx || cur_kv + 1 >= r->max_ctx) return -6;
                float dms = 0.0f;
                int32_t err = magatama_mtp_draft(
                    r->target, r->mtp,
                    prev_token, p, (step == 0) ? tap_row : -1, 1,
                    out_tok, out_margin, &dms
                );
                if (err != 0) return err;
                r->last_draft_count = step + 1;
                r->last_draft_token = *out_tok;
                if (out_has_m) *out_has_m = true;
                return 0;
            };
            mtp_cb.on_commit = [](void* ud, int32_t, int32_t n_emitted, int32_t, int32_t, int32_t, int32_t) {
                auto* r = static_cast<SpecRuntime*>(ud);
                int32_t adv = (n_emitted < r->last_draft_count) ? n_emitted : r->last_draft_count;
                magatama_mtp_sync_kv_pos(r->mtp, r->mtp_saved_kv_pos + adv);
                // Issue #136: On full accept (n_emitted == K+1), ingest the final accepted draft token
                // into the MTP KV cache so context never permanently lags target by 1 token.
                if (n_emitted > r->last_draft_count && r->last_draft_count > 0 && r->last_draft_token >= 0 &&
                    r->mtp_saved_kv_pos + r->last_draft_count + 1 < r->max_ctx) {
                    int32_t dummy_tok = 0;
                    float dummy_ms = 0.0f;
                    magatama_mtp_draft(
                        r->target, r->mtp,
                        r->last_draft_token, r->last_draft_pos + r->last_draft_count,
                        r->last_draft_count - 1, 1, &dummy_tok, nullptr, &dummy_ms
                    );
                }
            };
        }

        magatama::DrafterCallbacks dflash_cb;
        const bool dflash_need_margins = (spec_mode == magatama::SpecMode::DSPARK || spec_mode == magatama::SpecMode::DFLY);
        if (dflash_handle) {
            dflash_cb.kind = magatama::DrafterKind::DFLASH;
            dflash_cb.user_data = &rt;
            dflash_cb.max_k = 15;
            dflash_cb.is_autoregressive = false;
            dflash_cb.draft_block = [dflash_need_margins](void* ud, const magatama::DraftRequest& req, magatama::DraftOutput* out) -> int32_t {
                auto* r = static_cast<SpecRuntime*>(ud);
                int32_t bs = 4;
                if (req.max_draft_tokens + 1 > 8) bs = 16;
                else if (req.max_draft_tokens + 1 > 4) bs = 8;
                if (req.pos + bs > r->max_ctx) {
                    if (req.pos + 8 <= r->max_ctx) bs = 8;
                    else if (req.pos + 4 <= r->max_ctx) bs = 4;
                    else { out->count = 0; out->has_margins = false; out->draft_ms = 0.0f; return 0; }
                }
                int32_t err = magatama_dflash_crop_kv(r->dflash, req.pos);
                if (err != 0) return err;
                float dms = 0.0f;
                err = magatama_dflash_draft(
                    r->target, r->dflash,
                    req.last_token, req.pos, bs,
                    out->tokens, dflash_need_margins ? out->margins : nullptr, &dms
                );
                if (err != 0) return err;
                out->count = (std::min)(req.max_draft_tokens, bs - 1);
                out->has_margins = dflash_need_margins;
                out->draft_ms = dms;
                return 0;
            };
            dflash_cb.on_commit = [](void* ud, int32_t, int32_t n_emit, int32_t, int32_t new_pos, int32_t, int32_t) {
                auto* r = static_cast<SpecRuntime*>(ud);
                int32_t old_pos = new_pos - n_emit;
                if (old_pos < 0) old_pos = 0;
                magatama_dflash_crop_kv(r->dflash, old_pos);
                if (n_emit > 0) {
                    magatama_dflash_ingest_ctx(r->target, r->dflash, n_emit, old_pos);
                }
            };
        }

        magatama::SpecConfig cfg;
        cfg.mode      = spec_mode;
        cfg.max_ctx   = max_ctx;
        cfg.eos_token = primary_eos_id;
        if (verify_m > 0) {
            cfg.mtp_m    = verify_m;
            cfg.eagle3_m = verify_m;
            cfg.dflash_m = verify_m;
        }

        magatama::SuffixDrafter suffix_state;
        if (!suffix_seed_ids.empty()) {
            suffix_state.seed(suffix_seed_ids.data(), suffix_seed_ids.size());
        }
        suffix_state.append(first_token);
        const char* sa_env = std::getenv("MAGATAMA_SUFFIX_ASSIST");
        const bool enable_suffix = (spec_mode == magatama::SpecMode::SUFFIX) || !(sa_env && sa_env[0] == '0');
        const int32_t suffix_min_match = (spec_mode == magatama::SpecMode::SUFFIX) ? 3 : 4;

        magatama::DrafterCallbacks suffix_cb;
        if (enable_suffix) {
            suffix_cb.kind = magatama::DrafterKind::SUFFIX;
            suffix_cb.user_data = &suffix_state;
            suffix_cb.max_k = 7;
            suffix_cb.is_autoregressive = false;
            suffix_cb.draft_block = [suffix_min_match](void* ud, const magatama::DraftRequest& req, magatama::DraftOutput* out) -> int32_t {
                auto* s = static_cast<magatama::SuffixDrafter*>(ud);
                int32_t mlen = 0;
                int32_t cnt = s->propose(req.max_draft_tokens, suffix_min_match, out->tokens, &mlen);
                if (mlen < 6 && cnt > 3) cnt = 3;
                out->count = cnt;
                out->has_margins = false;
                out->draft_ms = 0.01f;
                return 0;
            };
        }

        magatama::SpeculativeScheduler sched(target_cb, cfg, mtp_cb, dflash_cb);
        if (enable_suffix) {
            sched.set_suffix_drafter(suffix_cb);
        }
        std::vector<int32_t> spec_tokens;
        int32_t err = sched.generate(first_token, pos_io, max_rem_tokens, &spec_tokens, 0, 1,
            [&](int32_t tok_id) -> bool {
                suffix_state.append(tok_id);
                return on_token(tok_id);
            });
        pos_io = sched.current_pos();
        magatama::SpecStats st = sched.finalized_stats();
        if (out_stats) *out_stats = st;
        if (out_gpu_ms) *out_gpu_ms = st.draft_ms + st.verify_ms + st.rollback_ms;
        return err;
    };

    // Issue #29 Mode A: Interactive multi-turn REPL preserving KV + DeltaNet state
    if (interactive) {
        bool repl_use_spec = (spec_mode != magatama::SpecMode::BASELINE);
        if (repl_use_spec && temperature > 0.0f) {
            std::fprintf(stderr, "[WARN] Speculative decoding requires greedy sampling (temp=0); falling back to BASELINE in REPL for temp=%.3f.\n", temperature);
            repl_use_spec = false;
        }
        std::printf("\n[REPL] Interactive mode ready (mode=%s, commands: /reset, /exit). State is preserved across turns.\n",
                    repl_use_spec ? magatama::spec_mode_name(spec_mode) : "BASELINE");
        std::fflush(stdout);
        int32_t repl_pos = 0;
        int32_t repl_exit = 0;
        bool first_turn = true;
        std::vector<int32_t> repl_history;
        std::string line;
        for (;;) {
            std::printf("\n>>> ");
            std::fflush(stdout);
            if (!std::getline(std::cin, line)) break;
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
            if (line.empty()) continue;
            if (line == "/exit" || line == "/quit") break;
            if (line == "/reset") {
                magatama_model_reset(handle);
                reset_drafters();
                repl_pos = 0;
                first_turn = true;
                repl_history.clear();
                std::printf("[REPL] KV cache & DeltaNet state reset.\n");
                continue;
            }

            std::string delta_text;
            if (first_turn) {
                if (!system_prompt.empty()) {
                    delta_text += "<|im_start|>system\n" + system_prompt + "<|im_end|>\n";
                }
                delta_text += "<|im_start|>user\n" + line + "<|im_end|>\n<|im_start|>assistant\n";
                if (no_think) delta_text += "<think>\n\n</think>\n\n";
                first_turn = false;
            } else {
                // Append delta turn directly onto existing KV + DeltaNet state without re-prefilling history
                delta_text = "<|im_end|>\n<|im_start|>user\n" + line + "<|im_end|>\n<|im_start|>assistant\n";
                if (no_think) delta_text += "<think>\n\n</think>\n\n";
            }

            std::vector<int32_t> turn_ids = tok.encode(delta_text);
            if (repl_pos + (int32_t)turn_ids.size() + 2 >= max_ctx) {
                std::printf("[REPL] Context limit (%d) reached. Use /reset to start a new conversation.\n", max_ctx);
                continue;
            }
            int32_t next_tok = -1;
            double pf_ms = 0.0;
            rc = run_prefill_ids(turn_ids, repl_pos, next_tok, &pf_ms);
            if (rc != 0) {
                std::fprintf(stderr, "[REPL ERROR] prefill failed (rc=%d)\n", rc);
                continue;
            }
            repl_history.insert(repl_history.end(), turn_ids.begin(), turn_ids.end());

            int32_t gen_n = 0;
            auto t0 = Clock::now();
            {
                AsyncTokenPrinter printer(tok);
                if (!is_eos(next_tok) && gen_n < max_tokens && repl_pos < max_ctx) {
                    printer.push(next_tok);
                    repl_history.push_back(next_tok);
                    gen_n++;
                    if (gen_n < max_tokens && repl_pos < max_ctx) {
                        if (repl_use_spec) {
                            rc = run_spec_decode(next_tok, repl_pos, max_tokens - gen_n, repl_history,
                                [&](int32_t tok_id) -> bool {
                                    repl_history.push_back(tok_id);
                                    if (is_eos(tok_id)) return false;
                                    printer.push(tok_id);
                                    gen_n++;
                                    return (gen_n < max_tokens);
                                }, nullptr, nullptr);
                            if (rc != 0) { std::fprintf(stderr, "\n[REPL ERROR] spec decode failed (rc=%d)\n", rc); repl_exit = 1; }
                        } else {
                            while (gen_n < max_tokens && repl_pos < max_ctx) {
                                int32_t step_tok = -1;
                                float ms = 0.0f;
                                rc = magatama_model_step(handle, next_tok, repl_pos, 1, &step_tok, &ms);
                                if (rc != 0) { std::fprintf(stderr, "\n[REPL ERROR] decode failed (rc=%d)\n", rc); repl_exit = 1; break; }
                                repl_pos++;
                                next_tok = step_tok;
                                repl_history.push_back(next_tok);
                                if (is_eos(next_tok)) break;
                                printer.push(next_tok);
                                gen_n++;
                            }
                        }
                    }
                }
                printer.finish();
            }
            double wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            double tps = (wall_ms > 0.0 && gen_n > 0) ? ((double)gen_n * 1000.0 / wall_ms) : 0.0;
            std::printf("\n[%d tok | %.1f tok/s | ctx=%d/%d]\n", gen_n, tps, repl_pos, max_ctx);
            std::fflush(stdout);
        }
        cleanup_all();
        return repl_exit;
    }

    // Issue #29 Mode B: Lightweight OpenAI-compatible HTTP server (--serve)
    if (serve_mode) {
        std::string model_name = model_path;
        size_t slash = model_name.find_last_of("/\\");
        if (slash != std::string::npos) model_name = model_name.substr(slash + 1);
        uint64_t req_counter = 0;
        std::vector<int32_t> fed_ids;  // Issue #150: tokens materialized in KV + DeltaNet state for Tier-0 prefix reuse
        magatama::PrefixCache prefix_cache(
            (size_t)(prefix_cache_slots > 0 ? prefix_cache_slots : 0),
            (size_t)(prefix_cache_mb > 0 ? prefix_cache_mb : 0) * 1024ULL * 1024ULL
        );
        auto export_prefix_checkpoint = [&](const std::vector<int32_t>& prefix_tokens) {
            if (!prefix_cache.enabled() || prefix_tokens.empty()) return;
            if (prefix_cache.has_exact(prefix_tokens)) return;
            const int32_t plen = (int32_t)prefix_tokens.size();
            const size_t t_bytes = magatama_model_prefix_state_bytes(handle, plen);
            if (t_bytes == 0) return;
            const size_t d_bytes = dflash_handle ? magatama_dflash_kv_bytes(dflash_handle, plen) : 0;
            const size_t total_entry_bytes = prefix_tokens.size() * sizeof(int32_t) + t_bytes + d_bytes;
            if (total_entry_bytes > prefix_cache.max_bytes()) return;

            std::vector<uint8_t> t_buf(t_bytes);
            if (magatama_model_export_prefix_state(handle, plen, t_buf.data(), t_buf.size()) != 0) {
                return;
            }
            std::vector<uint8_t> d_buf;
            if (dflash_handle && d_bytes > 0) {
                d_buf.resize(d_bytes);
                if (magatama_dflash_export_kv(dflash_handle, plen, d_buf.data(), d_buf.size()) != 0) {
                    return;
                }
            }
            prefix_cache.put(prefix_tokens, std::move(t_buf), std::move(d_buf));
        };
        // Issue #168: Per-message token cache across multi-turn --serve requests.
        std::unordered_map<std::string, std::vector<int32_t>> msg_tok_cache;
        auto encode_msg_cached = [&](const std::string& segment) -> const std::vector<int32_t>& {
            auto it = msg_tok_cache.find(segment);
            if (it != msg_tok_cache.end()) return it->second;
            if (msg_tok_cache.size() >= 512) msg_tok_cache.clear();
            return msg_tok_cache.emplace(segment, tok.encode(segment)).first->second;
        };

        int srv_rc = magatama::http::HttpServer::serve(serve_host, serve_port,
            [&](const magatama::http::HttpRequest& req, const magatama::http::SocketWriter& writer) {
                if (req.method == "GET" && req.path == "/health") {
                    std::string body = "{\"status\":\"ok\",\"engine\":\"magatama\",\"model\":\"" +
                        magatama::http::json_escape(model_name) + "\",\"max_ctx\":" +
                        std::to_string(max_ctx) + "}";
                    writer.send_json(200, "OK", body);
                    return;
                }
                if (req.method == "GET" && req.path == "/v1/models") {
                    std::string body = "{\"object\":\"list\",\"data\":[{\"id\":\"" +
                        magatama::http::json_escape(model_name) +
                        "\",\"object\":\"model\",\"owned_by\":\"magatama\"}]}";
                    writer.send_json(200, "OK", body);
                    return;
                }
                if (req.method != "POST" || req.path != "/v1/chat/completions") {
                    writer.send_json(404, "Not Found", "{\"error\":{\"message\":\"Not found\"}}");
                    return;
                }

                magatama::http::ChatCompletionRequest creq;
                creq.model = model_name;
                creq.max_tokens = max_tokens;
                creq.temperature = temperature;
                creq.top_p = top_p;
                creq.top_k = top_k;
                creq.seed = seed;
                if (!magatama::http::parse_chat_completion_request(req.body, creq) || creq.messages.empty()) {
                    writer.send_json(400, "Bad Request", "{\"error\":{\"message\":\"Invalid chat completion JSON or empty messages\"}}");
                    return;
                }

                // Encode per-message with cache (Issue #168) so multi-turn histories avoid O(history) BPE re-encoding.
                std::vector<int32_t> ids;
                int32_t sys_end_len = 0;
                {
                    bool has_client_system = false;
                    for (const auto& m : creq.messages) {
                        if (m.role == "system") { has_client_system = true; break; }
                    }
                    if (!system_prompt.empty() && !has_client_system) {
                        const auto& seg = encode_msg_cached("<|im_start|>system\n" + system_prompt + "<|im_end|>\n");
                        ids.insert(ids.end(), seg.begin(), seg.end());
                        sys_end_len = (int32_t)ids.size();
                    }
                    bool merged_default_system = false;
                    for (const auto& m : creq.messages) {
                        std::string role = (m.role == "system" || m.role == "user" || m.role == "assistant") ? m.role : "user";
                        std::string seg_str;
                        if (role == "system" && !system_prompt.empty() && !merged_default_system) {
                            seg_str = "<|im_start|>system\n" + system_prompt + "\n\n" + m.content + "<|im_end|>\n";
                            merged_default_system = true;
                        } else {
                            seg_str = "<|im_start|>" + role + "\n" + m.content + "<|im_end|>\n";
                        }
                        const auto& seg = encode_msg_cached(seg_str);
                        ids.insert(ids.end(), seg.begin(), seg.end());
                        if (role == "system") {
                            sys_end_len = (int32_t)ids.size();
                        }
                    }
                    const auto& tail_seg = encode_msg_cached(no_think ? "<|im_start|>assistant\n<think>\n\n</think>\n\n" : "<|im_start|>assistant\n");
                    ids.insert(ids.end(), tail_seg.begin(), tail_seg.end());
                }
                int32_t req_max_tok = (creq.max_tokens > 0) ? creq.max_tokens : max_tokens;
                if (ids.empty() || (int32_t)ids.size() + 1 >= max_ctx) {
                    writer.send_json(400, "Bad Request", "{\"error\":{\"message\":\"Prompt exceeds max_ctx\"}}");
                    return;
                }

                const bool req_use_spec = (spec_mode != magatama::SpecMode::BASELINE && creq.temperature <= 0.0f);
                // Tier-0 (live GPU fed_ids strict prefix, non-drafter path only) vs.
                // Tier-1 (Host-RAM LRU PrefixCache longest strict prefix, works with or without drafters).
                const bool tier0_ok = !req_use_spec && !dflash_handle && !mtp_handle && !eagle3_handle &&
                                      !fed_ids.empty() && fed_ids.size() < ids.size() &&
                                      std::equal(fed_ids.begin(), fed_ids.end(), ids.begin());
                const int32_t tier0_len = tier0_ok ? (int32_t)fed_ids.size() : 0;

                const magatama::PrefixSlot* tier1_slot = prefix_cache.enabled()
                    ? prefix_cache.find_best_strict_prefix(ids)
                    : nullptr;
                const int32_t tier1_len = (tier1_slot && (!dflash_handle || !tier1_slot->dflash_kv.empty()))
                    ? (int32_t)tier1_slot->tokens.size()
                    : 0;

                int32_t cached_tokens = 0;
                int32_t cur_pos = 0;
                double restore_ms = 0.0;
                if (tier0_len >= tier1_len && tier0_len > 0) {
                    cached_tokens = tier0_len;
                    cur_pos = tier0_len;
                } else if (tier1_len > 0) {
                    auto t_res0 = Clock::now();
                    fed_ids.clear();
                    int32_t imp_rc = magatama_model_import_prefix_state(
                        handle, tier1_len, tier1_slot->target_state.data(), tier1_slot->target_state.size());
                    if (imp_rc == 0 && dflash_handle) {
                        imp_rc = magatama_dflash_import_kv(
                            dflash_handle, tier1_len, tier1_slot->dflash_kv.data(), tier1_slot->dflash_kv.size());
                    }
                    restore_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_res0).count();
                    if (imp_rc == 0) {
                        if (mtp_handle)    magatama_mtp_sync_kv_pos(mtp_handle, 0);
                        if (eagle3_handle) magatama_eagle3_sync_kv_pos(eagle3_handle, 0);
                        cached_tokens = tier1_len;
                        cur_pos = tier1_len;
                        fed_ids.assign(ids.begin(), ids.begin() + tier1_len);
                    } else {
                        int32_t reset_rc = magatama_model_reset(handle);
                        if (reset_rc != 0) {
                            writer.send_json(500, "Internal Server Error", "{\"error\":{\"message\":\"Model state reset failed\"}}");
                            return;
                        }
                        reset_drafters();
                    }
                } else {
                    fed_ids.clear();
                    int32_t reset_rc = magatama_model_reset(handle);
                    if (reset_rc != 0) {
                        writer.send_json(500, "Internal Server Error", "{\"error\":{\"message\":\"Model state reset failed\"}}");
                        return;
                    }
                    reset_drafters();
                }

                // Configure per-request sampling (Issues #127, #152)
                MgtmSamplingParams sp{};
                sp.temperature = (creq.temperature > 0.0f) ? creq.temperature : 0.0f;
                sp.top_p       = creq.top_p;
                sp.top_k       = creq.top_k;
                sp.seed        = (sp.temperature > 0.0f)
                               ? ((creq.seed != 0) ? creq.seed : (uint64_t)std::time(nullptr) + req_counter)
                               : 0x9E3779B97F4A7C15ULL;
                int32_t src = magatama_model_set_sampling(handle, &sp);
                if (src != 0) {
                    writer.send_json(500, "Internal Server Error", "{\"error\":{\"message\":\"Sampling configuration failed\"}}");
                    return;
                }

                // Prefill only tokens not already materialized by prefix reuse, checkpointing system prompt & full prompt.
                auto t_pf0 = Clock::now();
                if (prefix_cache.enabled() && sys_end_len >= 64 &&
                    cur_pos < sys_end_len && sys_end_len < (int32_t)ids.size()) {
                    std::vector<int32_t> sys_prefix(ids.begin(), ids.begin() + sys_end_len);
                    if (!prefix_cache.has_exact(sys_prefix)) {
                        int32_t sys_err = run_prefill_no_logits(
                            ids.data() + cur_pos, sys_end_len - cur_pos, cur_pos, nullptr);
                        if (sys_err != 0) {
                            fed_ids.clear();
                            writer.send_json(500, "Internal Server Error", "{\"error\":{\"message\":\"Prefill failed\"}}");
                            return;
                        }
                        export_prefix_checkpoint(sys_prefix);
                    }
                }
                int32_t next_tok = -1;
                std::vector<int32_t> suffix(ids.begin() + cur_pos, ids.end());
                int32_t err = run_prefill_ids(suffix, cur_pos, next_tok, nullptr);
                if (err != 0) {
                    fed_ids.clear();
                    writer.send_json(500, "Internal Server Error", "{\"error\":{\"message\":\"Prefill failed\"}}");
                    return;
                }
                fed_ids = ids;
                double prefill_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_pf0).count();

                if (prefix_cache.enabled() && ids.size() >= 64 &&
                    ids.size() > (size_t)cached_tokens + 32 && !prefix_cache.has_exact(ids)) {
                    export_prefix_checkpoint(ids);
                }

                std::string comp_id = "chatcmpl-mgtm-" + std::to_string(++req_counter);
                int64_t created = (int64_t)std::time(nullptr);
                std::string pending;
                std::string full_text;
                std::string finish_reason = "length";
                int32_t comp_tokens = 0;
                bool client_gone = false;

                magatama::http::SseChunkFormatter sse_fmt(comp_id, creq.model, created);
                if (creq.stream) {
                    if (!writer.begin_sse()) return;
                    if (!writer.send_str(sse_fmt.format("", "", true))) return;
                }

                auto emit_serve_token = [&](int32_t tok_id) -> bool {
                    if (is_eos(tok_id)) {
                        finish_reason = "stop";
                        return false;
                    }
                    std::string piece = tok.decode_streaming(tok_id, pending, true);
                    if (!piece.empty()) {
                        if (creq.stream) {
                            if (!writer.send_str(sse_fmt.format(piece, ""))) {
                                client_gone = true;
                                return false;
                            }
                        } else {
                            full_text += piece;
                        }
                    }
                    comp_tokens++;
                    return (comp_tokens < req_max_tok);
                };

                int32_t gen_err = 0;
                if (comp_tokens < req_max_tok && cur_pos < max_ctx) {
                    if (emit_serve_token(next_tok) && comp_tokens < req_max_tok && cur_pos < max_ctx) {
                        if (req_use_spec) {
                            gen_err = run_spec_decode(next_tok, cur_pos, req_max_tok - comp_tokens, ids, emit_serve_token, nullptr, nullptr);
                            fed_ids.clear(); // speculative verify may advance state past early-stopped stream tokens
                        } else {
                            while (comp_tokens < req_max_tok && cur_pos < max_ctx) {
                                int32_t step_tok = -1;
                                float ms = 0.0f;
                                gen_err = magatama_model_step(handle, next_tok, cur_pos, 1, &step_tok, &ms);
                                if (gen_err != 0) break;
                                fed_ids.push_back(next_tok);
                                cur_pos++;
                                next_tok = step_tok;
                                if (!emit_serve_token(next_tok)) break;
                            }
                        }
                    }
                }
                if (gen_err != 0 || (int32_t)fed_ids.size() != cur_pos) {
                    fed_ids.clear();
                }
                // Issue #133: replace incomplete trailing UTF-8 bytes with U+FFFD instead of emitting invalid UTF-8 JSON
                if (!pending.empty() && !client_gone) {
                    std::string safe_tail = tok.flush_pending_utf8(pending);
                    pending.clear();
                    if (creq.stream) {
                        if (!writer.send_str(sse_fmt.format(safe_tail, ""))) {
                            client_gone = true;
                        }
                    } else {
                        full_text += safe_tail;
                    }
                }

                if (creq.stream) {
                    if (!client_gone) {
                        const std::string fr = (gen_err != 0) ? "error" : finish_reason;
                        writer.send_str(sse_fmt.format("", fr));
                        if (creq.stream_include_usage) {
                            writer.send_str(magatama::http::build_sse_usage_chunk(
                                comp_id, created, creq.model, (int32_t)ids.size(), comp_tokens, cached_tokens));
                        }
                        writer.send_str("data: [DONE]\n\n");
                    }
                } else if (gen_err != 0) {
                    writer.send_json(500, "Internal Server Error", "{\"error\":{\"message\":\"Decode failed\"}}");
                } else {
                    std::string resp = magatama::http::build_chat_completion_json(
                        comp_id, creq.model, created, full_text, (int32_t)ids.size(), comp_tokens, finish_reason, cached_tokens);
                    writer.send_json(200, "OK", resp);
                }

                const double cache_pct = ids.empty() ? 0.0 : (100.0 * (double)cached_tokens / (double)ids.size());
                std::printf("[SERVE] cached=%d/%d (%.1f%%) restore=%.1fms prefill=%.1fms gen=%d\n",
                            cached_tokens, (int32_t)ids.size(), cache_pct, restore_ms, prefill_ms, comp_tokens);
                std::fflush(stdout);
            });
        cleanup_all();
        return (srv_rc == 0) ? 0 : 1;
    }

    // Batched Prefill: greedy chunking over {64, 32, 16, 8, 4, 2, 1} (capped to <=16 when DFlash is active)
    // compute_logits=0 for [0 .. n_prompt-2], compute_logits=1 for final token [n_prompt-1]
    static const int32_t kChunks[7] = {64, 32, 16, 8, 4, 2, 1};
    const int32_t max_prefill_chunk = dflash_handle ? 16 : 64;
    double prefill_gpu_ms = 0.0;
    int32_t first_tok = -1;
    int32_t dummy_out[64];
    int prefill_calls = 0;

    auto t_pf0 = Clock::now();
    int32_t pos = 0;
    while (pos < n_prompt - 1) {
        int32_t rem = (n_prompt - 1) - pos;
        int32_t chunk = 1;
        for (int c = 0; c < 7; ++c) {
            if (kChunks[c] <= rem && kChunks[c] <= max_prefill_chunk) { chunk = kChunks[c]; break; }
        }
        float step_ms = 0.0f;
        rc = magatama_model_step_batch(handle, &prompt_ids[(size_t)pos], chunk, pos, 0, dummy_out, &step_ms);
        if (rc != 0) {
            std::fprintf(stderr, "[ERROR] prefill batch failed at pos=%d M=%d rc=%d\n", pos, chunk, rc);
            cleanup_all();
            return 1;
        }
        if (dflash_handle) {
            rc = magatama_dflash_ingest_ctx(handle, dflash_handle, chunk, pos);
            if (rc != 0) {
                std::fprintf(stderr, "[ERROR] dflash prefill ingest failed at pos=%d M=%d rc=%d\n", pos, chunk, rc);
                cleanup_all();
                return 1;
            }
        }
        prefill_gpu_ms += (double)step_ms;
        pos += chunk;
        prefill_calls++;
    }
    {
        float step_ms = 0.0f;
        rc = magatama_model_step_batch(handle, &prompt_ids[(size_t)(n_prompt - 1)], 1, n_prompt - 1, 1, &first_tok, &step_ms);
        if (rc != 0) {
            std::fprintf(stderr, "[ERROR] final prefill step failed at pos=%d rc=%d\n", n_prompt - 1, rc);
            cleanup_all();
            return 1;
        }
        if (dflash_handle) {
            rc = magatama_dflash_ingest_ctx(handle, dflash_handle, 1, n_prompt - 1);
            if (rc != 0) {
                std::fprintf(stderr, "[ERROR] dflash final prefill ingest failed at pos=%d rc=%d\n", n_prompt - 1, rc);
                cleanup_all();
                return 1;
            }
        }
        prefill_gpu_ms += (double)step_ms;
        pos = n_prompt;
        prefill_calls++;
    }
    double ttft_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_pf0).count();

    // Baseline M=1 Decode loop using magatama_model_step
    std::vector<int32_t> generated;
    generated.reserve((size_t)max_tokens);
    generated.push_back(first_tok);

    std::printf("\n=== GENERATED OUTPUT ===\n");
    std::fflush(stdout);

    double decode_gpu_ms = 0.0;
    int32_t dec_steps = 0;
    int32_t cur_tok = first_tok;
    magatama::SpecStats spec_stats{};
    bool used_spec = (spec_mode != magatama::SpecMode::BASELINE);
    if (used_spec && temperature > 0.0f) {
        std::fprintf(stderr, "[WARN] Speculative decoding requires greedy sampling (temp=0); falling back to BASELINE for reproducible temp=%.3f.\n", temperature);
        used_spec = false;
    }

    double decode_wall_ms = 0.0;
    {
        AsyncTokenPrinter printer(tok);
        if (!is_eos(first_tok)) {
            printer.push(first_tok);
        }

        auto t_dec0 = Clock::now();
        if (!used_spec) {
            for (int32_t step = 1; step < max_tokens; ++step) {
                if (is_eos(cur_tok) || pos >= max_ctx) break;
                int32_t next_tok = -1;
                float step_ms = 0.0f;
                rc = magatama_model_step(handle, cur_tok, pos, 1, &next_tok, &step_ms);
                if (rc != 0) {
                    std::fprintf(stderr, "\n[ERROR] decode step failed at pos=%d rc=%d\n", pos, rc);
                    break;
                }
                decode_gpu_ms += (double)step_ms;
                dec_steps++;
                cur_tok = next_tok;
                generated.push_back(cur_tok);
                pos++;

                if (!is_eos(cur_tok)) {
                    printer.push(cur_tok);
                }
            }
        } else if (!is_eos(cur_tok) && max_tokens > 1 && pos < max_ctx) {
            rc = run_spec_decode(first_tok, pos, max_tokens - 1, prompt_ids,
                [&](int32_t tok_id) -> bool {
                    cur_tok = tok_id;
                    generated.push_back(tok_id);
                    dec_steps++;
                    if (is_eos(tok_id)) {
                        return false;
                    }
                    printer.push(tok_id);
                    return true;
                }, &spec_stats, &decode_gpu_ms);
            if (rc != 0) {
                std::fprintf(stderr, "\n[ERROR] SpeculativeScheduler::generate failed (rc=%d)\n", rc);
            }
        }
        decode_wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_dec0).count();
        printer.finish();
    }
    std::printf("\n========================\n");

    if (print_ids) {
        std::printf("GEN_IDS (%zu): [", generated.size());
        for (size_t i = 0; i < generated.size(); ++i) {
            std::printf("%d%s", generated[i], (i + 1 < generated.size()) ? ", " : "");
        }
        std::printf("]\n");
    }

    double prefill_gpu_tps  = (prefill_gpu_ms > 0.0) ? ((double)n_prompt * 1000.0 / prefill_gpu_ms) : 0.0;
    double prefill_wall_tps = (ttft_ms > 0.0)        ? ((double)n_prompt * 1000.0 / ttft_ms) : 0.0;
    double dec_gpu_ms_tok   = (dec_steps > 0)        ? (decode_gpu_ms / (double)dec_steps) : 0.0;
    double dec_gpu_tps      = (decode_gpu_ms > 0.0)  ? ((double)dec_steps * 1000.0 / decode_gpu_ms) : 0.0;
    double dec_wall_ms_tok  = (dec_steps > 0)        ? (decode_wall_ms / (double)dec_steps) : 0.0;
    double dec_wall_tps     = (decode_wall_ms > 0.0) ? ((double)dec_steps * 1000.0 / decode_wall_ms) : 0.0;

    std::printf("[TIMING]\n"
                "  Prefill : %d tok (%d calls) | GPU=%.2f ms (%.2f tok/s) | Wall/TTFT=%.2f ms (%.2f tok/s)\n"
                "  Decode  : %d steps (%zu total tok) | GPU=%.2f ms/tok (%.2f tok/s) | Wall=%.2f ms/tok (%.2f tok/s)\n",
                n_prompt, prefill_calls, prefill_gpu_ms, prefill_gpu_tps, ttft_ms, prefill_wall_tps,
                dec_steps, generated.size(), dec_gpu_ms_tok, dec_gpu_tps, dec_wall_ms_tok, dec_wall_tps);
    if (used_spec) {
        spec_stats.print_summary(stdout, magatama::spec_mode_name(spec_mode));
    }
    if (bench_mode) {
        std::printf("  EOS hit : %s | First tok ID=%d | Last tok ID=%d\n",
                    is_eos(cur_tok) ? "yes" : "no",
                    first_tok, cur_tok);
    }

    cleanup_all();
    return 0;
}
