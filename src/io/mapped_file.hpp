#pragma once
// A whole file mapped read-only. Host-only.

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

/** @brief A whole file mapped read-only, so a large graph or base is read through the page cache, not copied. */
class MappedFile {
public:
    explicit MappedFile(const std::string& path) {
        const int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("Cannot open " + path);
        struct stat info {};
        if (fstat(fd, &info) != 0 || info.st_size <= 0) {
            close(fd);
            throw std::runtime_error("Cannot read " + path);
        }
        size_ = static_cast<size_t>(info.st_size);
        void* map = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (map == MAP_FAILED) throw std::runtime_error("Cannot map " + path);
        data_ = static_cast<const uint8_t*>(map);
    }
    ~MappedFile() { munmap(const_cast<uint8_t*>(data_), size_); }
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;

    const uint8_t* data() const { return data_; }
    size_t size() const { return size_; }

private:
    const uint8_t* data_ = nullptr;
    size_t size_ = 0;
};
