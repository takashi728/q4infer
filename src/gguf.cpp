#include "gguf.h"
#include <algorithm>
#include <bit>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <regex>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
namespace q4 {
void require(bool ok, const std::string &s) {
    if (!ok)
        throw std::runtime_error(s);
}
static_assert(std::endian::native == std::endian::little);
namespace {
struct Reader {
    std::span<const uint8_t> bytes;
    size_t pos = 0;
    auto take(size_t n) {
        require(n <= bytes.size() - pos, "truncated GGUF");
        auto b = bytes.subspan(pos, n);
        pos += n;
        return b;
    }
    template <class T> T get() {
        T x;
        auto b = take(sizeof x);
        std::memcpy(&x, b.data(), sizeof x);
        return x;
    }
    std::string str() {
        auto b = take(get<uint64_t>());
        return {reinterpret_cast<const char *>(b.data()), b.size()};
    }
    uint64_t integral(unsigned t) {
        switch (t) {
        case 0:
        case 7:
            return get<uint8_t>();
        case 1:
            return get<int8_t>();
        case 2:
            return get<uint16_t>();
        case 3:
            return get<int16_t>();
        case 4:
            return get<uint32_t>();
        case 5:
            return get<int32_t>();
        case 10:
            return get<uint64_t>();
        case 11:
            return get<int64_t>();
        default:
            throw std::runtime_error("unknown GGUF metadata type");
        }
    }
    Meta meta(unsigned t) {
        if (t == 8)
            return str();
        if (t == 6)
            return double(get<float>());
        if (t == 12)
            return get<double>();
        if (t != 9)
            return integral(t);
        auto elem = get<uint32_t>();
        auto n = get<uint64_t>();
        require(n <= bytes.size() - pos && n <= 10000000, "invalid GGUF array length");
        if (elem == 8) {
            std::vector<std::string> v;
            while (n--)
                v.push_back(str());
            return v;
        }
        if (elem == 6 || elem == 12) {
            std::vector<double> v;
            while (n--)
                v.push_back(elem == 6 ? get<float>() : get<double>());
            return v;
        }
        std::vector<uint64_t> v;
        while (n--)
            v.push_back(integral(elem));
        return v;
    }
};
uint64_t val(const auto &m, const std::string &k, uint64_t fallback) {
    return m.contains(k) ? std::get<uint64_t>(m.at(k)) : fallback;
}
} // namespace
Gguf::Gguf(const std::string &path) {
    std::smatch match;
    bool named = std::regex_match(path, match, std::regex(R"((.*)-([0-9]{5})-of-([0-9]{5})\.gguf)"));
    unsigned count = named ? std::stoul(match[3]) : 1;
    require(count > 0 && (!named || (std::stoul(match[2]) >= 1 && std::stoul(match[2]) <= count)),
            "bad shard filename");
    uint64_t expected = 0;
    for (unsigned shard = 0; shard < count; ++shard) {
        char suffix[40];
        std::snprintf(suffix, sizeof suffix, "-%05u-of-%05u.gguf", shard + 1, count);
        auto file = named ? match[1].str() + suffix : path;
        int fd = open(file.c_str(), O_RDONLY | O_CLOEXEC);
        require(fd >= 0, "cannot open " + file);
        struct stat st{};
        bool ok = fstat(fd, &st) == 0 && st.st_size >= 24;
        void *ptr = ok ? mmap(nullptr, st.st_size, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0) : MAP_FAILED;
        close(fd);
        require(ptr != MAP_FAILED, "cannot map " + file);
        maps.emplace_back(ptr, [size = st.st_size](void *p) { munmap(p, size); });
        Reader r{{static_cast<const uint8_t *>(ptr), size_t(st.st_size)}};
        require(r.get<uint32_t>() == 0x46554747 && r.get<uint32_t>() == 3, "expected GGUF v3");
        auto nt = r.get<uint64_t>(), nk = r.get<uint64_t>();
        std::map<std::string, Meta> kv;
        while (nk--) {
            auto k = r.str();
            auto v = r.meta(r.get<uint32_t>());
            require(kv.emplace(k, std::move(v)).second, "duplicate key " + k);
        }
        require(val(kv, "split.count", 1) == count && val(kv, "split.no", count == 1 ? 0 : count) == shard,
                "shard metadata mismatch");
        auto total = val(kv, "split.tensors.count", nt);
        if (!shard)
            expected = total;
        require(total == expected, "split tensor count mismatch");
        auto align = val(kv, "general.alignment", 32);
        require(align && align <= 65536 && !(align & (align - 1)), "invalid alignment");
        struct Entry {
            std::string key;
            Tensor tensor;
            size_t off, len;
        };
        std::vector<Entry> entries;
        while (nt--) {
            Entry e{};
            e.key = r.str();
            unsigned nd = r.get<uint32_t>();
            require(nd > 0 && nd <= 4, "invalid rank");
            for (unsigned j = 0; j < nd; j++) {
                auto d = r.get<uint64_t>();
                require(d > 0 && d <= INT32_MAX, "invalid tensor extent");
                e.tensor.dims.push_back(d);
            }
            e.tensor.type = r.get<uint32_t>();
            e.off = r.get<uint64_t>();
            e.len = row_bytes(e.tensor.type, e.tensor.dims[0]);
            for (unsigned j = 1; j < nd; j++) {
                require(e.len <= SIZE_MAX / e.tensor.dims[j], "tensor size overflow");
                e.len *= e.tensor.dims[j];
            }
            entries.push_back(std::move(e));
        }
        size_t base = (r.pos + align - 1) & ~(align - 1);
        std::sort(entries.begin(), entries.end(), [](auto &a, auto &b) { return a.off < b.off; });
        size_t end = 0;
        for (auto &e : entries) {
            require(base <= r.bytes.size() && e.off >= end && e.off % align == 0 &&
                        e.off <= r.bytes.size() - base && e.len <= r.bytes.size() - base - e.off,
                    "invalid tensor range " + e.key);
            e.tensor.data = r.bytes.subspan(base + e.off, e.len);
            end = e.off + e.len;
            require(tensors.emplace(e.key, std::move(e.tensor)).second, "duplicate tensor " + e.key);
        }
        if (!shard)
            metadata = std::move(kv);
    }
    require(tensors.size() == expected, "missing split tensors");
}
uint64_t Gguf::integer(const std::string &k) const { return std::get<uint64_t>(metadata.at(k)); }
double Gguf::number(const std::string &k) const {
    auto &v = metadata.at(k);
    return std::holds_alternative<double>(v) ? std::get<double>(v) : double(integer(k));
}
const std::vector<uint64_t> &Gguf::array(const std::string &k) const {
    return std::get<std::vector<uint64_t>>(metadata.at(k));
}
std::vector<float> Tensor::row(size_t i) const {
    require(i < rows(), "row outside tensor");
    auto n = row_bytes(type, dims[0]);
    return unpack(type, data.subspan(i * n, n), dims[0]);
}
} // namespace q4
