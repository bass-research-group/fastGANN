#pragma once

#include <cstdarg>
#include <cstdio>
#include <string>
#include <utility>

#include "fastgann/fastgann.hpp"

/**
 * @brief The public console levels (fastgann::LogLevel), set with fastgann::set_log_level. The theta planner and
 * cache traces (GpuLoadParams::theta_trace, cache_trace) print independently of the level.
 */
using fastgann::LogLevel;

/** @brief The rule printed between output sections: the run's inputs, the loading, and each sweep point. */
inline constexpr const char* LOG_RULE = "========================================================================";

/** @brief The process level: warn until set_log_level changes it. */
inline LogLevel& log_level() {
    static LogLevel level = LogLevel::warn;
    return level;
}

/** @brief This thread's line prefix, such as "[shard 1] "; empty unless a LogPrefix sets it. */
inline std::string& log_prefix() {
    thread_local std::string prefix;
    return prefix;
}

/** @brief Set this thread's line prefix for the object's lifetime, then restore the previous one. */
struct LogPrefix {
    std::string saved;
    explicit LogPrefix(std::string prefix) : saved(std::move(log_prefix())) { log_prefix() = std::move(prefix); }
    ~LogPrefix() { log_prefix() = std::move(saved); }
    LogPrefix(const LogPrefix&) = delete;
    LogPrefix& operator=(const LogPrefix&) = delete;
};

/** @brief Write one message with this thread's prefix in a single call, so lines from parallel shards do not mix. */
inline void log_write(FILE* stream, const char* format, va_list args) {
    va_list again;
    va_copy(again, args);
    std::string text(256, '\0');
    const int n = std::vsnprintf(text.data(), text.size(), format, args);
    if (n >= static_cast<int>(text.size())) {
        text.resize(static_cast<size_t>(n) + 1);
        std::vsnprintf(text.data(), text.size(), format, again);
    }
    va_end(again);
    if (n < 0) return;
    text.resize(static_cast<size_t>(n));
    std::fprintf(stream, "%s%s", log_prefix().c_str(), text.c_str());
}

/** @brief Print a printf-style message at a level when the process level admits it. */
inline void log_va(LogLevel level, const char* format, va_list args) {
    if (level > log_level()) return;
    log_write(level <= LogLevel::warn ? stderr : stdout, format, args);
}

/** @brief A trace line (theta or cache trace): printed at every level, with the thread's prefix. */
__attribute__((format(printf, 1, 2))) inline void log_trace(const char* format, ...) {
    va_list args;
    va_start(args, format);
    log_write(stdout, format, args);
    va_end(args);
}

/** @brief An error: the run cannot go on. Printed at every level. */
__attribute__((format(printf, 1, 2))) inline void log_error(const char* format, ...) {
    va_list args;
    va_start(args, format);
    log_va(LogLevel::error, format, args);
    va_end(args);
}

/** @brief A warning: the run goes on without something the user asked for. Shown by default. */
__attribute__((format(printf, 1, 2))) inline void log_warn(const char* format, ...) {
    va_list args;
    va_start(args, format);
    log_va(LogLevel::warn, format, args);
    va_end(args);
}

/** @brief What the run loaded and decided, once per index or search. Shown at info. */
__attribute__((format(printf, 1, 2))) inline void log_info(const char* format, ...) {
    va_list args;
    va_start(args, format);
    log_va(LogLevel::info, format, args);
    va_end(args);
}

/** @brief Planning, resource and timing detail. Shown at debug. */
__attribute__((format(printf, 1, 2))) inline void log_debug(const char* format, ...) {
    va_list args;
    va_start(args, format);
    log_va(LogLevel::debug, format, args);
    va_end(args);
}
