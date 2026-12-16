#pragma once
// Output files written under a temporary name next to them, then renamed, so a failed write leaves no partial file.
// Host-only.

#include <fcntl.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <ios>
#include <random>
#include <stdexcept>
#include <string>

/** @brief A new empty file next to `path`, under a name no file has, removed on scope exit unless renamed. */
class TemporaryFile {
public:
    explicit TemporaryFile(const std::string& path) {
        // not mkstemp, whose files only their owner can read: an output keeps the permissions of any new file
        std::random_device random;
        int file = -1;
        do {
            path_ = path + ".tmp." + std::to_string(random());
            file = open(path_.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0666);
        } while (file < 0 && errno == EEXIST);
        if (file < 0) throw std::runtime_error("Cannot write " + path + ": " + std::strerror(errno));
        close(file);
    }
    TemporaryFile(const TemporaryFile&) = delete;
    TemporaryFile& operator=(const TemporaryFile&) = delete;
    ~TemporaryFile() {
        if (!path_.empty()) std::remove(path_.c_str());
    }

    const std::string& path() const { return path_; }
    /** @brief Make this the file at `path`, replacing one that is there. */
    void rename(const std::string& path) {
        if (std::rename(path_.c_str(), path.c_str()) != 0) {
            throw std::runtime_error("Cannot write " + path + ": " + std::strerror(errno));
        }
        path_.clear();
    }

private:
    std::string path_;
};

/** @brief Write the file at `path` with write(stream); it appears only once complete. Throws on a write error. */
template <typename Write>
void write_file(const std::string& path, Write write) {
    TemporaryFile file(path);
    {
        std::ofstream f(file.path(), std::ios::binary | std::ios::trunc);
        write(f);
        if (!f.flush()) throw std::runtime_error("Write failed: " + path);
    }
    file.rename(path);
}
