#pragma once
// include/mgtm_http.hpp - Zero-dependency cross-platform HTTP/1.1 + OpenAI-compatible
// JSON/SSE helpers for Magatama's `--serve` API server (Issue #29).

#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <queue>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#pragma comment(lib, "ws2_32.lib")
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

namespace magatama {
namespace http {

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned int)c);
                    out += buf;
                } else {
                    out.push_back((char)c);
                }
                break;
        }
    }
    return out;
}

struct ChatMessage {
    std::string role;
    std::string content;
};

struct ChatCompletionRequest {
    std::string model = "magatama";
    std::vector<ChatMessage> messages;
    int32_t max_tokens = 256;
    float temperature = 0.0f;
    float top_p = 1.0f;
    int32_t top_k = 0;
    uint64_t seed = 0;
    bool stream = false;
    bool stream_include_usage = false;
    bool has_temperature = false;
    bool has_top_p = false;
    bool has_top_k = false;
    bool has_seed = false;
};

namespace detail {

inline void append_utf8_cp(std::string& out, uint32_t cp) {
    // Issue #85: guard against lone surrogates and >U+10FFFF (replace with U+FFFD)
    if (cp > 0x10FFFFu || (cp >= 0xD800u && cp <= 0xDFFFu)) {
        cp = 0xFFFDu;
    }
    if (cp <= 0x7Fu) {
        out.push_back((char)cp);
    } else if (cp <= 0x7FFu) {
        out.push_back((char)(0xC0 | (cp >> 6)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFFu) {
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

struct MiniJson {
    const char* p;
    const char* end;

    void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p;
    }

    bool consume(char c) {
        skip_ws();
        if (p < end && *p == c) { ++p; return true; }
        return false;
    }

    static int hex_val(char c) {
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
        out.clear();
        while (p < end) {
            char c = *p++;
            if (c == '"') return true;
            if (c != '\\') { out.push_back(c); continue; }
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
                    // Issue #85: reject lone low surrogates and unpaired/invalid high surrogates
                    if (cp >= 0xDC00u && cp <= 0xDFFFu) return false;
                    if (cp >= 0xD800u && cp <= 0xDBFFu) {
                        if (p + 6 > end || p[0] != '\\' || p[1] != 'u') return false;
                        p += 2;
                        uint32_t lo = 0;
                        if (!parse_u16(lo) || lo < 0xDC00u || lo > 0xDFFFu) return false;
                        cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                    }
                    append_utf8_cp(out, cp);
                    break;
                }
                default: out.push_back(e); break;
            }
        }
        return false;
    }

    bool parse_number(double& out) {
        skip_ws();
        if (p >= end) return false;
        const char* start = p;
        if (*p == '-') ++p;
        if (p >= end || (*p < '0' || *p > '9')) return false;
        while (p < end && *p >= '0' && *p <= '9') ++p;
        if (p < end && *p == '.') {
            ++p;
            while (p < end && *p >= '0' && *p <= '9') ++p;
        }
        if (p < end && (*p == 'e' || *p == 'E')) {
            ++p;
            if (p < end && (*p == '+' || *p == '-')) ++p;
            while (p < end && *p >= '0' && *p <= '9') ++p;
        }
        std::string tmp(start, (size_t)(p - start));
        out = std::strtod(tmp.c_str(), nullptr);
        return true;
    }

    bool parse_bool(bool& out) {
        skip_ws();
        if (p + 4 <= end && std::memcmp(p, "true", 4) == 0)  { p += 4; out = true;  return true; }
        if (p + 5 <= end && std::memcmp(p, "false", 5) == 0) { p += 5; out = false; return true; }
        return false;
    }

    bool parse_null() {
        skip_ws();
        if (p + 4 <= end && std::memcmp(p, "null", 4) == 0) { p += 4; return true; }
        return false;
    }

    bool skip_value() {
        skip_ws();
        if (p >= end) return false;
        char c = *p;
        if (c == '"') { std::string tmp; return parse_string(tmp); }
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
               *p != ' ' && *p != '\t' && *p != '\r' && *p != '\n') ++p;
        return true;
    }
};

} // namespace detail

inline bool parse_chat_completion_request(const std::string& body, ChatCompletionRequest& out) {
    detail::MiniJson cur{body.data(), body.data() + body.size()};
    if (!cur.consume('{')) return false;
    if (cur.consume('}')) return true;
    auto clamp_i32 = [](double v, int32_t lo, int32_t hi) -> int32_t {
        if (!std::isfinite(v)) return lo;
        if (v < (double)lo) return lo;
        if (v > (double)hi) return hi;
        return (int32_t)v;
    };
    std::string k;
    while (cur.p < cur.end) {
        if (!cur.parse_string(k) || !cur.consume(':')) return false;
        if (k == "model") {
            if (!cur.parse_null() && !cur.parse_string(out.model)) return false;
        } else if (k == "max_tokens" || k == "max_completion_tokens") {
            if (!cur.parse_null()) {
                double v = 0.0;
                if (!cur.parse_number(v)) return false;
                out.max_tokens = clamp_i32(v, 0, 1000000);
            }
        } else if (k == "temperature") {
            if (!cur.parse_null()) {
                double v = 0.0;
                if (!cur.parse_number(v)) return false;
                if (!std::isfinite(v) || v < 0.0) v = 0.0;
                if (v > 100.0) v = 100.0;
                out.temperature = (float)v;
                out.has_temperature = true;
            }
        } else if (k == "top_p") {
            if (!cur.parse_null()) {
                double v = 1.0;
                if (!cur.parse_number(v)) return false;
                if (!std::isfinite(v) || v <= 0.0) v = 0.0;
                if (v > 1.0) v = 1.0;
                out.top_p = (float)v;
                out.has_top_p = true;
            }
        } else if (k == "top_k") {
            if (!cur.parse_null()) {
                double v = 0.0;
                if (!cur.parse_number(v)) return false;
                out.top_k = clamp_i32(v, 0, 1000000);
                out.has_top_k = true;
            }
        } else if (k == "seed") {
            if (!cur.parse_null()) {
                double v = 0.0;
                if (!cur.parse_number(v)) return false;
                if (!std::isfinite(v) || v < 0.0) v = 0.0;
                if (v > 9007199254740991.0) v = 9007199254740991.0;
                out.seed = (uint64_t)v;
                out.has_seed = true;
            }
        } else if (k == "stream") {
            if (!cur.parse_null() && !cur.parse_bool(out.stream)) return false;
        } else if (k == "stream_options") {
            if (!cur.parse_null()) {
                if (!cur.consume('{')) return false;
                if (!cur.consume('}')) {
                    std::string sk;
                    while (cur.p < cur.end) {
                        if (!cur.parse_string(sk) || !cur.consume(':')) return false;
                        if (sk == "include_usage") {
                            if (!cur.parse_null() && !cur.parse_bool(out.stream_include_usage)) return false;
                        } else {
                            if (!cur.skip_value()) return false;
                        }
                        if (cur.consume('}')) break;
                        if (!cur.consume(',')) return false;
                    }
                }
            }
        } else if (k == "messages") {
            if (!cur.consume('[')) return false;
            if (!cur.consume(']')) {
                while (cur.p < cur.end) {
                    if (!cur.consume('{')) return false;
                    ChatMessage msg;
                    if (!cur.consume('}')) {
                        std::string mk;
                        while (cur.p < cur.end) {
                            if (!cur.parse_string(mk) || !cur.consume(':')) return false;
                            if (mk == "role") {
                                if (!cur.parse_string(msg.role)) return false;
                            } else if (mk == "content") {
                                cur.skip_ws();
                                if (cur.p < cur.end && *cur.p == '"') {
                                    if (!cur.parse_string(msg.content)) return false;
                                } else if (cur.parse_null()) {
                                    msg.content.clear();
                                } else if (cur.consume('[')) {
                                    // Issue #132: support OpenAI multimodal content array by concatenating text parts
                                    if (!cur.consume(']')) {
                                        while (cur.p < cur.end) {
                                            if (cur.consume('{')) {
                                                std::string part_type, part_text;
                                                if (!cur.consume('}')) {
                                                    std::string pk;
                                                    while (cur.p < cur.end) {
                                                        if (!cur.parse_string(pk) || !cur.consume(':')) return false;
                                                        if (pk == "type") {
                                                            if (!cur.parse_string(part_type)) return false;
                                                        } else if (pk == "text") {
                                                            if (!cur.parse_null() && !cur.parse_string(part_text)) return false;
                                                        } else {
                                                            if (!cur.skip_value()) return false;
                                                        }
                                                        if (cur.consume('}')) break;
                                                        if (!cur.consume(',')) return false;
                                                    }
                                                }
                                                if ((part_type.empty() || part_type == "text") && !part_text.empty()) {
                                                    msg.content += part_text;
                                                }
                                            } else {
                                                if (!cur.skip_value()) return false;
                                            }
                                            if (cur.consume(']')) break;
                                            if (!cur.consume(',')) return false;
                                        }
                                    }
                                } else {
                                    if (!cur.skip_value()) return false;
                                }
                            } else {
                                if (!cur.skip_value()) return false;
                            }
                            if (cur.consume('}')) break;
                            if (!cur.consume(',')) return false;
                        }
                    }
                    if (!msg.role.empty() && msg.role != "system" && msg.role != "user" && msg.role != "assistant") {
                        return false;
                    }
                    out.messages.push_back(std::move(msg));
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

inline std::string format_qwen_chat_prompt(
    const std::vector<ChatMessage>& messages,
    bool no_think = true,
    const std::string& default_system = "")
{
    std::string out;
    size_t est_bytes = default_system.size() + 128;
    for (const auto& m : messages) est_bytes += m.content.size() + 32;
    out.reserve(est_bytes);
    bool has_client_system = false;
    for (const auto& m : messages) {
        if (m.role == "system") { has_client_system = true; break; }
    }
    if (!default_system.empty() && !has_client_system) {
        out += "<|im_start|>system\n" + default_system + "<|im_end|>\n";
    }
    bool merged_default_system = false;
    for (const auto& m : messages) {
        std::string role = (m.role == "system" || m.role == "user" || m.role == "assistant")
                         ? m.role : "user";
        if (role == "system" && !default_system.empty() && !merged_default_system) {
            out += "<|im_start|>system\n" + default_system + "\n\n" + m.content + "<|im_end|>\n";
            merged_default_system = true;
        } else {
            out += "<|im_start|>" + role + "\n" + m.content + "<|im_end|>\n";
        }
    }
    out += "<|im_start|>assistant\n";
    if (no_think) out += "<think>\n\n</think>\n\n";
    return out;
}

inline std::string build_chat_completion_json(
    const std::string& id,
    const std::string& model,
    int64_t created,
    const std::string& content,
    int32_t prompt_tokens,
    int32_t completion_tokens,
    const std::string& finish_reason,
    int32_t cached_tokens = 0)
{
    return std::string("{\"id\":\"") + json_escape(id) +
        "\",\"object\":\"chat.completion\",\"created\":" + std::to_string(created) +
        ",\"model\":\"" + json_escape(model) +
        "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"" +
        json_escape(content) + "\"},\"finish_reason\":\"" + json_escape(finish_reason) +
        "\"}],\"usage\":{\"prompt_tokens\":" + std::to_string(prompt_tokens) +
        ",\"completion_tokens\":" + std::to_string(completion_tokens) +
        ",\"total_tokens\":" + std::to_string(prompt_tokens + completion_tokens) +
        ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(cached_tokens) + "}}}";
}

inline std::string build_sse_usage_chunk(
    const std::string& id,
    int64_t created,
    const std::string& model,
    int32_t prompt_tokens,
    int32_t completion_tokens,
    int32_t cached_tokens = 0)
{
    return std::string("data: {\"id\":\"") + json_escape(id) +
        "\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) +
        ",\"model\":\"" + json_escape(model) +
        "\",\"choices\":[],\"usage\":{\"prompt_tokens\":" + std::to_string(prompt_tokens) +
        ",\"completion_tokens\":" + std::to_string(completion_tokens) +
        ",\"total_tokens\":" + std::to_string(prompt_tokens + completion_tokens) +
        ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(cached_tokens) + "}}}\n\n";
}

inline std::string build_sse_chunk(
    const std::string& id,
    const std::string& model,
    int64_t created,
    const std::string& delta_content,
    const std::string& finish_reason,
    bool include_role = false)
{
    std::string delta = "{";
    bool need_comma = false;
    if (include_role) {
        delta += "\"role\":\"assistant\"";
        need_comma = true;
    }
    if (!delta_content.empty()) {
        if (need_comma) delta += ",";
        delta += "\"content\":\"" + json_escape(delta_content) + "\"";
    }
    delta += "}";
    std::string fr = finish_reason.empty() ? "null" : ("\"" + json_escape(finish_reason) + "\"");
    return std::string("data: {\"id\":\"") + json_escape(id) +
        "\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) +
        ",\"model\":\"" + json_escape(model) +
        "\",\"choices\":[{\"index\":0,\"delta\":" + delta +
        ",\"finish_reason\":" + fr + "}]}\n\n";
}

// Issue #170: Pre-builds the static SSE envelope once per request and reuses a single buffer
// so streamed tokens avoid per-token id/model/created re-escaping and heap churn.
class SseChunkFormatter {
public:
    SseChunkFormatter(const std::string& id, const std::string& model, int64_t created) {
        prefix_ = "data: {\"id\":\"" + json_escape(id) +
                  "\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) +
                  ",\"model\":\"" + json_escape(model) +
                  "\",\"choices\":[{\"index\":0,\"delta\":{";
        buf_.reserve(prefix_.size() + 128);
    }

    const std::string& format(const std::string& delta_content,
                              const std::string& finish_reason,
                              bool include_role = false) {
        buf_.assign(prefix_);
        bool need_comma = false;
        if (include_role) {
            buf_.append("\"role\":\"assistant\"");
            need_comma = true;
        }
        if (!delta_content.empty()) {
            if (need_comma) buf_.push_back(',');
            buf_.append("\"content\":\"");
            buf_.append(json_escape(delta_content));
            buf_.push_back('\"');
        }
        buf_.append("},\"finish_reason\":");
        if (finish_reason.empty()) {
            buf_.append("null");
        } else {
            buf_.push_back('\"');
            buf_.append(json_escape(finish_reason));
            buf_.push_back('\"');
        }
        buf_.append("}]}\n\n");
        return buf_;
    }

private:
    std::string prefix_;
    std::string buf_;
};

struct HttpRequest {
    std::string method;
    std::string path;
    std::map<std::string, std::string> headers;
    std::string body;
    bool keep_alive = true;
};

class SocketWriter {
public:
#ifdef _WIN32
    using SocketHandle = SOCKET;
#else
    using SocketHandle = int;
#endif
    explicit SocketWriter(SocketHandle fd) : fd_(fd) {}

    bool send_all(const char* data, size_t len) const {
        size_t sent = 0;
        while (sent < len) {
#ifdef _WIN32
            int n = ::send(fd_, data + sent, (int)(len - sent), 0);
#elif defined(MSG_NOSIGNAL)
            ssize_t n = ::send(fd_, data + sent, len - sent, MSG_NOSIGNAL);
#else
            ssize_t n = ::send(fd_, data + sent, len - sent, 0);
#endif
            if (n <= 0) return false;
            sent += (size_t)n;
        }
        return true;
    }

    bool send_str(const std::string& s) const {
        return send_all(s.data(), s.size());
    }

    void set_keep_alive(bool ka) const { keep_alive_ = ka; }
    bool is_keep_alive() const { return keep_alive_; }

    bool send_json(int status, const char* status_text, const std::string& json) const {
        return send_json(status, status_text, json, keep_alive_);
    }

    bool send_json(int status, const char* status_text, const std::string& json, bool keep_alive) const {
        // Issue #171: Coalesce response headers and body into a single send() syscall.
        std::string resp;
        resp.reserve(256 + json.size());
        resp.append("HTTP/1.1 ");
        resp.append(std::to_string(status));
        resp.push_back(' ');
        resp.append(status_text);
        resp.append("\r\nContent-Type: application/json; charset=utf-8\r\n"
                    "Access-Control-Allow-Origin: *\r\n"
                    "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
                    "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                    "Content-Length: ");
        resp.append(std::to_string(json.size()));
        resp.append(keep_alive ? "\r\nConnection: keep-alive\r\n\r\n" : "\r\nConnection: close\r\n\r\n");
        resp.append(json);
        return send_str(resp);
    }

    bool send_cors_preflight() const {
        std::string full =
            "HTTP/1.1 204 No Content\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            "Content-Length: 0\r\n";
        full += (keep_alive_ ? "Connection: keep-alive\r\n\r\n" : "Connection: close\r\n\r\n");
        return send_str(full);
    }

    bool begin_sse() const {
        keep_alive_ = false;
        const std::string hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream; charset=utf-8\r\n"
            "Cache-Control: no-cache\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
            "Connection: close\r\n\r\n";
        return send_str(hdr);
    }

private:
    SocketHandle fd_;
    mutable bool keep_alive_ = false;
};

inline bool parse_http_request(
    const std::string& raw,
    HttpRequest& out,
    size_t& header_end,
    size_t& content_length,
    bool* out_bad_content_length = nullptr)
{
    if (out_bad_content_length) *out_bad_content_length = false;
    size_t sep = raw.find("\r\n\r\n");
    if (sep == std::string::npos) return false;
    header_end = sep + 4;
    std::string_view raw_sv(raw);
    size_t line_end = raw_sv.find("\r\n");
    if (line_end == std::string_view::npos) return false;
    std::string_view req_line = raw_sv.substr(0, line_end);
    size_t sp1 = req_line.find(' ');
    if (sp1 == std::string_view::npos) return false;
    size_t sp2 = req_line.find(' ', sp1 + 1);
    if (sp2 == std::string_view::npos) return false;
    out.method.assign(req_line.substr(0, sp1));
    std::string_view path_sv = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
    size_t qpos = path_sv.find('?');
    if (qpos != std::string_view::npos) path_sv = path_sv.substr(0, qpos);
    out.path.assign(path_sv);
    std::string_view ver_sv = req_line.substr(sp2 + 1);
    out.keep_alive = (ver_sv.find("1.0") == std::string_view::npos);

    out.headers.clear();
    content_length = 0;
    size_t pos = line_end + 2;
    while (pos < sep) {
        size_t nl = raw_sv.find("\r\n", pos);
        if (nl == std::string_view::npos || nl > sep) break;
        std::string_view line = raw_sv.substr(pos, nl - pos);
        size_t colon = line.find(':');
        if (colon != std::string_view::npos) {
            std::string key(line.substr(0, colon));
            for (char& ch : key) ch = (char)std::tolower((unsigned char)ch);
            size_t vs = colon + 1;
            while (vs < line.size() && (line[vs] == ' ' || line[vs] == '\t')) ++vs;
            size_t ve = line.size();
            while (ve > vs && (line[ve - 1] == ' ' || line[ve - 1] == '\t')) --ve;
            std::string_view val_sv = line.substr(vs, ve - vs);
            std::string& val = out.headers[std::move(key)];
            val.assign(val_sv);
            if (colon == 14 &&
                std::tolower((unsigned char)line[0]) == 'c' &&
                out.headers.find("content-length") != out.headers.end() &&
                val.data() == out.headers["content-length"].data()) {
                bool digits_ok = !val.empty();
                for (char ch : val) {
                    if (ch < '0' || ch > '9') { digits_ok = false; break; }
                }
                if (!digits_ok) {
                    if (out_bad_content_length) *out_bad_content_length = true;
                    return true;
                }
                errno = 0;
                char* endp = nullptr;
                unsigned long long parsed = std::strtoull(val.c_str(), &endp, 10);
                if (errno == ERANGE || !endp || *endp != '\0') {
                    if (out_bad_content_length) *out_bad_content_length = true;
                    return true;
                }
                content_length = (size_t)parsed;
            }
        }
        pos = nl + 2;
    }
    auto conn_it = out.headers.find("connection");
    if (conn_it != out.headers.end()) {
        std::string low = conn_it->second;
        for (char& ch : low) ch = (char)std::tolower((unsigned char)ch);
        if (low.find("close") != std::string::npos) out.keep_alive = false;
        else if (low.find("keep-alive") != std::string::npos) out.keep_alive = true;
    }
    return true;
}

class HttpServer {
public:
    using Handler = std::function<void(const HttpRequest&, const SocketWriter&)>;

    static int serve(const std::string& host, int port, const Handler& handler) {
#ifdef _WIN32
        WSADATA wsa{};
        if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
            std::fprintf(stderr, "[HTTP] WSAStartup failed\n");
            return -1;
        }
        SOCKET listen_fd = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (listen_fd == INVALID_SOCKET) {
            std::fprintf(stderr, "[HTTP] socket() failed\n");
            WSACleanup();
            return -1;
        }
        BOOL opt = TRUE;
        ::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, (const char*)&opt, sizeof(opt));
#else
        // Issue #125: ignore SIGPIPE so SSE client disconnects never terminate the server
        ::signal(SIGPIPE, SIG_IGN);
        int listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (listen_fd < 0) {
            std::fprintf(stderr, "[HTTP] socket() failed\n");
            return -1;
        }
        int opt = 1;
        ::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
#endif
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons((uint16_t)port);
        if (host.empty() || host == "0.0.0.0") {
            addr.sin_addr.s_addr = INADDR_ANY;
        } else {
            if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
                addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
            }
        }
        if (::bind(listen_fd, (sockaddr*)&addr, sizeof(addr)) != 0) {
            std::fprintf(stderr, "[HTTP] bind(%s:%d) failed\n", host.c_str(), port);
#ifdef _WIN32
            ::closesocket(listen_fd);
            WSACleanup();
#else
            ::close(listen_fd);
#endif
            return -2;
        }
        if (::listen(listen_fd, 16) != 0) {
            std::fprintf(stderr, "[HTTP] listen() failed\n");
#ifdef _WIN32
            ::closesocket(listen_fd);
            WSACleanup();
#else
            ::close(listen_fd);
#endif
            return -3;
        }

        std::printf("[HTTP] Magatama OpenAI-compatible server listening on http://%s:%d (workers=8)\n"
                    "  Endpoints: GET /health | GET /v1/models | POST /v1/chat/completions (stream & non-stream)\n",
                    host.c_str(), port);
        std::fflush(stdout);

#ifdef _WIN32
        using ClientSocket = SOCKET;
#else
        using ClientSocket = int;
#endif
        constexpr size_t kNumWorkers = 8;
        constexpr size_t kMaxQueued  = 64;
        constexpr auto   kInferWaitTimeout = std::chrono::seconds(120);

        std::mutex q_mu;
        std::condition_variable q_cv;
        std::queue<ClientSocket> conn_queue;
        std::timed_mutex infer_mu;

        auto close_sock = [](ClientSocket s) {
#ifdef _WIN32
            ::closesocket(s);
#else
            ::close(s);
#endif
        };

        auto handle_client = [&](ClientSocket cfd) {
#ifdef _WIN32
            // Issue #84: bound recv/send so half-open clients cannot stall a worker indefinitely
            DWORD rcv_ms = 30000;
            DWORD snd_ms = 60000;
            ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, (const char*)&rcv_ms, sizeof(rcv_ms));
            ::setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, (const char*)&snd_ms, sizeof(snd_ms));
            // SSE streams many small writes; disable Nagle to avoid delayed-ACK stalls
            int nodelay = 1;
            ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, (const char*)&nodelay, sizeof(nodelay));
#else
            timeval rcv_tv{30, 0};
            timeval snd_tv{60, 0};
            ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &rcv_tv, sizeof(rcv_tv));
            ::setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &snd_tv, sizeof(snd_tv));
            int nodelay = 1;
            ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
#endif
            std::string raw;
            raw.reserve(4096);
            char buf[16384];
            constexpr size_t kMaxReqBytes = 4u * 1024u * 1024u;

            auto ci_contains = [](const std::string& hay, const char* needle) -> bool {
                const size_t nlen = std::strlen(needle);
                if (nlen == 0) return true;
                if (hay.size() < nlen) return false;
                for (size_t i = 0; i + nlen <= hay.size(); ++i) {
                    size_t j = 0;
                    while (j < nlen && std::tolower((unsigned char)hay[i + j]) == (unsigned char)needle[j]) ++j;
                    if (j == nlen) return true;
                }
                return false;
            };

            auto decode_chunked_complete = [&](const std::string& s, size_t& cursor, std::string& decoded,
                                               size_t& end_pos, bool& bad_chunk, bool& too_large) -> bool {
                bad_chunk = false;
                too_large = false;
                while (true) {
                    size_t pos = cursor;
                    size_t crlf = s.find("\r\n", pos);
                    if (crlf == std::string::npos) return false;
                    std::string_view sz_line(s.data() + pos, crlf - pos);
                    size_t semi = sz_line.find(';');
                    if (semi != std::string_view::npos) sz_line = sz_line.substr(0, semi);
                    while (!sz_line.empty() && (sz_line.back() == ' ' || sz_line.back() == '\t')) sz_line.remove_suffix(1);
                    if (sz_line.empty()) { bad_chunk = true; return false; }
                    size_t chunk_sz = 0;
                    for (char ch : sz_line) {
                        int hv = detail::MiniJson::hex_val(ch);
                        if (hv < 0) { bad_chunk = true; return false; }
                        if (chunk_sz > (kMaxReqBytes >> 4)) { too_large = true; return false; }
                        chunk_sz = (chunk_sz << 4) | (size_t)hv;
                    }
                    pos = crlf + 2;
                    if (chunk_sz == 0) {
                        if (pos + 2 <= s.size() && s[pos] == '\r' && s[pos + 1] == '\n') {
                            end_pos = pos + 2;
                            return true;
                        }
                        size_t trl = s.find("\r\n\r\n", pos);
                        if (trl != std::string::npos) {
                            end_pos = trl + 4;
                            return true;
                        }
                        return false;
                    }
                    if (chunk_sz > kMaxReqBytes || decoded.size() > kMaxReqBytes - chunk_sz) { too_large = true; return false; }
                    if (pos + chunk_sz + 2 > s.size()) return false;
                    decoded.append(s, pos, chunk_sz);
                    if (s[pos + chunk_sz] != '\r' || s[pos + chunk_sz + 1] != '\n') { bad_chunk = true; return false; }
                    cursor = pos + chunk_sz + 2;
                }
            };

            auto dispatch = [&](const HttpRequest& r, SocketWriter& w) {
                if (r.method == "OPTIONS") {
                    w.send_cors_preflight();
                    return;
                }
                // Issue #98: Read-only endpoints bypass the GPU lock; inference requests serialize via timed GPU queue
                if (r.method == "GET" && (r.path == "/health" || r.path == "/v1/models")) {
                    handler(r, w);
                    return;
                }
                std::unique_lock<std::timed_mutex> lk(infer_mu, std::defer_lock);
                if (!lk.try_lock_for(kInferWaitTimeout)) {
                    w.send_json(503, "Service Unavailable",
                                "{\"error\":{\"message\":\"Inference queue timeout\",\"type\":\"server_busy\"}}");
                    return;
                }
                handler(r, w);
            };

            HttpRequest req;
            std::string chunked_body;
            for (int ka_iter = 0; ka_iter < 128; ++ka_iter) {
                req.method.clear();
                req.path.clear();
                req.headers.clear();
                req.body.clear();
                req.keep_alive = true;
                chunked_body.clear();

                size_t header_end = 0;
                size_t content_len = 0;
                size_t chunk_cursor = 0;
                size_t chunk_end_pos = 0;
                bool headers_ready = false;
                bool is_chunked = false;
                bool sent_continue = false;
                bool payload_too_large = false;
                bool bad_content_length = false;
                bool read_timed_out = false;
                bool chunk_done = false;
                bool chunk_bad = false;
                const auto read_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);

                auto process_headers = [&]() -> bool {
                    headers_ready = parse_http_request(raw, req, header_end, content_len, &bad_content_length);
                    if (bad_content_length) return true;
                    if (headers_ready) {
                        auto te_it = req.headers.find("transfer-encoding");
                        if (te_it != req.headers.end() && ci_contains(te_it->second, "chunked")) {
                            is_chunked = true;
                            chunk_cursor = header_end;
                        }
                        if (!is_chunked && (header_end > kMaxReqBytes || content_len > kMaxReqBytes - header_end)) {
                            payload_too_large = true;
                            return true;
                        }
                        if (!is_chunked && content_len > 0 && raw.capacity() < header_end + content_len) {
                            raw.reserve(header_end + content_len);
                        }
                        auto exp_it = req.headers.find("expect");
                        if (!sent_continue && exp_it != req.headers.end() && ci_contains(exp_it->second, "100-continue")) {
                            const char* cont = "HTTP/1.1 100 Continue\r\n\r\n";
                            SocketWriter(cfd).send_all(cont, std::strlen(cont));
                            sent_continue = true;
                        }
                    }
                    return false;
                };

                bool need_more = true;
                if (!raw.empty()) {
                    if (process_headers()) {
                        need_more = false;
                    } else if (headers_ready) {
                        if (is_chunked) {
                            chunk_done = decode_chunked_complete(raw, chunk_cursor, chunked_body, chunk_end_pos, chunk_bad, payload_too_large);
                            if (chunk_done || chunk_bad || payload_too_large) need_more = false;
                        } else if (raw.size() >= header_end + content_len) {
                            need_more = false;
                        }
                    }
                }

                while (need_more && raw.size() < kMaxReqBytes) {
                    if (std::chrono::steady_clock::now() > read_deadline) {
                        read_timed_out = true;
                        break;
                    }
#ifdef _WIN32
                    int n = ::recv(cfd, buf, sizeof(buf), 0);
                    if (n <= 0) {
                        if (n < 0 && WSAGetLastError() == WSAETIMEDOUT) read_timed_out = true;
                        break;
                    }
#else
                    ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
                    if (n <= 0) {
                        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) read_timed_out = true;
                        break;
                    }
#endif
                    if ((size_t)n > kMaxReqBytes - raw.size()) {
                        payload_too_large = true;
                        break;
                    }
                    raw.append(buf, (size_t)n);
                    if (!headers_ready && process_headers()) break;
                    if (headers_ready) {
                        if (is_chunked) {
                            chunk_done = decode_chunked_complete(raw, chunk_cursor, chunked_body, chunk_end_pos, chunk_bad, payload_too_large);
                            if (chunk_done || chunk_bad || payload_too_large) break;
                        } else if (raw.size() >= header_end + content_len) {
                            break;
                        }
                    }
                }

                // Clean idle EOF on keep-alive connection before any bytes of next request
                if (raw.empty() && !payload_too_large && (!read_timed_out || ka_iter > 0)) {
                    break;
                }

                SocketWriter writer(cfd);
                writer.set_keep_alive(req.keep_alive);
                if (payload_too_large) {
                    writer.send_json(413, "Payload Too Large", "{\"error\":{\"message\":\"Request exceeds 4 MiB limit\"}}", false);
                    break;
                } else if (read_timed_out) {
                    writer.send_json(408, "Request Timeout", "{\"error\":{\"message\":\"Request read timed out\"}}", false);
                    break;
                } else if (bad_content_length) {
                    writer.send_json(400, "Bad Request", "{\"error\":{\"message\":\"Invalid Content-Length header\"}}", false);
                    break;
                } else if (headers_ready) {
                    size_t consumed = 0;
                    if (is_chunked) {
                        if (chunk_bad || !chunk_done) {
                            writer.send_json(400, "Bad Request", "{\"error\":{\"message\":\"Malformed chunked request body\"}}", false);
                            break;
                        }
                        req.body = std::move(chunked_body);
                        consumed = chunk_end_pos;
                    } else {
                        if (content_len > 0 && raw.size() >= header_end) {
                            size_t avail = raw.size() - header_end;
                            req.body.assign(raw, header_end, (avail < content_len) ? avail : content_len);
                        }
                        consumed = header_end + content_len;
                    }
                    dispatch(req, writer);
                    if (!writer.is_keep_alive() || !req.keep_alive) break;
                    if (raw.size() > consumed) raw.erase(0, consumed);
                    else raw.clear();
                } else {
                    writer.send_json(400, "Bad Request", "{\"error\":{\"message\":\"Malformed HTTP request\"}}", false);
                    break;
                }
            }
            close_sock(cfd);
        };

        // Issue #98: Spawn bounded worker pool so slow clients and long generations never stall accept() or /health
        std::vector<std::thread> workers;
        workers.reserve(kNumWorkers);
        for (size_t i = 0; i < kNumWorkers; ++i) {
            workers.emplace_back([&]() {
                for (;;) {
                    ClientSocket cfd;
                    {
                        std::unique_lock<std::mutex> lk(q_mu);
                        q_cv.wait(lk, [&]() { return !conn_queue.empty(); });
                        cfd = conn_queue.front();
                        conn_queue.pop();
                    }
                    handle_client(cfd);
                }
            });
        }

        for (;;) {
            sockaddr_in cli{};
#ifdef _WIN32
            int cli_len = sizeof(cli);
            SOCKET cfd = ::accept(listen_fd, (sockaddr*)&cli, &cli_len);
            if (cfd == INVALID_SOCKET) continue;
#else
            socklen_t cli_len = sizeof(cli);
            int cfd = ::accept(listen_fd, (sockaddr*)&cli, &cli_len);
            if (cfd < 0) continue;
#endif
            bool accepted = false;
            {
                std::lock_guard<std::mutex> lk(q_mu);
                if (conn_queue.size() < kMaxQueued) {
                    conn_queue.push(cfd);
                    accepted = true;
                }
            }
            if (accepted) {
                q_cv.notify_one();
            } else {
                SocketWriter writer(cfd);
                writer.send_json(503, "Service Unavailable",
                                 "{\"error\":{\"message\":\"Server overloaded\",\"type\":\"server_busy\"}}");
                close_sock(cfd);
            }
        }
        return 0;
    }
};

} // namespace http
} // namespace magatama
