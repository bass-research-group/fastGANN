#pragma once
// The config files of load_params and the index manifest of build_index: a TOML subset of tables ([a.b]) and
// key = value lines, where a value is a "string", an integer, a float (inf included), true or false, or a one-line
// list of integers. Host-only.

#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

namespace fastgann::config {

/** @brief One value and the line it came from. */
struct Value {
    std::variant<std::string, int64_t, double, bool, std::vector<int64_t>> data;
    int line = 0;
};

/** @brief The tables of a file, each a map of keys to values; "" holds the keys before the first table. */
struct Document {
    std::string path;
    std::map<std::string, std::map<std::string, Value>> tables;
    std::map<std::string, int> table_lines;  // the line of each table's header
};

/** @brief "path:line: message", as an std::invalid_argument. */
inline std::invalid_argument error(const std::string& path, int line, const std::string& message) {
    return std::invalid_argument(path + ":" + std::to_string(line) + ": " + message);
}

namespace detail {

inline std::string trim(const std::string& s) {
    const size_t first = s.find_first_not_of(" \t\r");
    if (first == std::string::npos) return "";
    return s.substr(first, s.find_last_not_of(" \t\r") - first + 1);
}

inline bool bare(const std::string& s) {
    if (s.empty()) return false;
    for (char c : s) {
        if (!std::isalnum(static_cast<unsigned char>(c)) && c != '_' && c != '-') return false;
    }
    return true;
}

/** @brief The line without its comment: a # outside a string. */
inline std::string strip_comment(const std::string& line) {
    bool quoted = false;
    for (size_t i = 0; i < line.size(); ++i) {
        if (line[i] == '\\' && quoted) ++i;
        else if (line[i] == '"') quoted = !quoted;
        else if (line[i] == '#' && !quoted) return line.substr(0, i);
    }
    return line;
}

inline bool integer(const std::string& s, int64_t& out) {
    std::string digits;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '_' && i > 0 && i + 1 < s.size() && std::isdigit(static_cast<unsigned char>(s[i - 1])) &&
            std::isdigit(static_cast<unsigned char>(s[i + 1])))
            continue;
        digits += s[i];
    }
    if (digits.empty()) return false;
    size_t start = digits[0] == '+' || digits[0] == '-';
    if (start == digits.size()) return false;
    for (size_t i = start; i < digits.size(); ++i) {
        if (!std::isdigit(static_cast<unsigned char>(digits[i]))) return false;
    }
    errno = 0;
    char* end = nullptr;
    out = std::strtoll(digits.c_str(), &end, 10);
    return errno == 0 && *end == '\0';
}

inline bool real(const std::string& s, double& out) {
    if (s == "inf" || s == "+inf") return out = INFINITY, true;
    if (s == "-inf") return out = -INFINITY, true;
    if (s.find_first_of(".eE") == std::string::npos) return false;
    char* end = nullptr;
    out = std::strtod(s.c_str(), &end);
    return !s.empty() && *end == '\0' && std::isfinite(out);
}

inline Value value(const std::string& text, const std::string& path, int line) {
    Value v{{}, line};
    int64_t i = 0;
    double d = 0;
    if (text.size() >= 2 && text.front() == '"' && text.back() == '"') {
        std::string s;
        for (size_t k = 1; k + 1 < text.size(); ++k) {
            if (text[k] == '"') throw error(path, line, "unexpected quote in " + text);
            if (text[k] != '\\') {
                s += text[k];
                continue;
            }
            if (++k + 1 >= text.size()) throw error(path, line, "unfinished escape in " + text);
            const char c = text[k];
            s += c == 'n' ? '\n' : c == 't' ? '\t' : c;
            if (c != 'n' && c != 't' && c != '"' && c != '\\') throw error(path, line, "unknown escape in " + text);
        }
        v.data = s;
    } else if (text == "true" || text == "false") {
        v.data = text == "true";
    } else if (integer(text, i)) {
        v.data = i;
    } else if (real(text, d)) {
        v.data = d;
    } else if (text.size() >= 2 && text.front() == '[' && text.back() == ']') {
        std::vector<int64_t> list;
        std::stringstream items(text.substr(1, text.size() - 2));
        std::string item;
        while (std::getline(items, item, ',')) {
            item = trim(item);
            if (item.empty() && items.eof() && !list.empty()) break;  // a trailing comma
            if (!integer(item, i)) throw error(path, line, "a list holds integers only: " + text);
            list.push_back(i);
        }
        v.data = list;
    } else {
        throw error(path, line, "cannot read the value " + text + "; a string needs double quotes");
    }
    return v;
}

}  // namespace detail

/** @brief Parse a document from text; path names it in errors. */
inline Document parse(const std::string& text, const std::string& path) {
    Document doc{path, {}, {}};
    std::string table;
    std::stringstream in(text);
    std::string raw;
    int line = 0;
    while (std::getline(in, raw)) {
        ++line;
        const std::string s = detail::trim(detail::strip_comment(raw));
        if (s.empty()) continue;
        if (s.front() == '[') {
            if (s.back() != ']' || s.size() < 3) throw error(path, line, "a table header is [name]: " + s);
            table = detail::trim(s.substr(1, s.size() - 2));
            std::stringstream parts(table);
            std::string part;
            while (std::getline(parts, part, '.')) {
                if (!detail::bare(part)) throw error(path, line, "a table name is letters, digits, _ and -: " + s);
            }
            if (doc.tables.count(table)) throw error(path, line, "table [" + table + "] appears twice");
            doc.tables[table];
            doc.table_lines[table] = line;
            continue;
        }
        const size_t eq = s.find('=');
        if (eq == std::string::npos) throw error(path, line, "expected key = value: " + s);
        const std::string key = detail::trim(s.substr(0, eq));
        if (!detail::bare(key)) throw error(path, line, "a key is letters, digits, _ and -: " + key);
        auto& entries = doc.tables[table];
        if (entries.count(key)) throw error(path, line, "key " + key + " appears twice");
        entries[key] = detail::value(detail::trim(s.substr(eq + 1)), path, line);
    }
    return doc;
}

/** @brief Read and parse a file; throws std::runtime_error when it cannot be read. */
inline Document read(const std::string& path) {
    if (!std::filesystem::is_regular_file(path)) throw std::runtime_error("No config file " + path);
    std::ifstream f(path);
    std::stringstream text;
    if (!f || (f.peek() != EOF && !(text << f.rdbuf())) || f.bad()) {
        throw std::runtime_error("Cannot read config file " + path);
    }
    return parse(text.str(), path);
}

/** @brief Write one value as the parser reads it back. */
inline std::string format(const Value& v) {
    if (const auto* s = std::get_if<std::string>(&v.data)) {
        std::string out = "\"";
        for (char c : *s) {
            if (c == '"') out += "\\\"";
            else if (c == '\\') out += "\\\\";
            else if (c == '\n') out += "\\n";
            else if (c == '\t') out += "\\t";
            else out += c;
        }
        return out + "\"";
    }
    if (const auto* i = std::get_if<int64_t>(&v.data)) return std::to_string(*i);
    if (const auto* b = std::get_if<bool>(&v.data)) return *b ? "true" : "false";
    if (const auto* d = std::get_if<double>(&v.data)) {
        if (std::isinf(*d)) return *d > 0 ? "inf" : "-inf";
        std::ostringstream out;
        out.precision(9);
        out << *d;
        std::string s = out.str();
        if (s.find_first_of(".eE") == std::string::npos) s += ".0";
        return s;
    }
    const auto& list = std::get<std::vector<int64_t>>(v.data);
    std::string out = "[";
    for (size_t k = 0; k < list.size(); ++k) out += (k ? ", " : "") + std::to_string(list[k]);
    return out + "]";
}

}  // namespace fastgann::config
