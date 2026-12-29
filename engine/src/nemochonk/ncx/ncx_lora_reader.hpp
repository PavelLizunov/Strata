#pragma once

// Host-side GGUF v3 reader for standard LoRA on the NemoChonk output head.
// GGUF's fastest axis is first: a[k * input_dim + i], b[token * rank + k].
#include <cstdint>
#include <cstring>
#include <fstream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace ncxlora {
struct Adapter {
    int rank;
    float alpha;
    std::vector<float> a, b;
};

namespace gguf_detail {
constexpr uint64_t file_limit = 128ull << 20; // rank 64, 3072 x 262144, F32 needs ~65 MiB

inline void insist(bool ok, const char *why) {
    if (!ok) throw std::runtime_error(std::string("NemoChonk LoRA: ") + why);
}

struct Cursor {
    const std::vector<uint8_t>& data;
    uint64_t pos = 0;
    const uint8_t *take(uint64_t count) {
        insist(count <= data.size() - pos, "truncated GGUF");
        const auto *p = data.data() + pos;
        pos += count;
        return p;
    }
    template <class T> T get() {
        T v;
        std::memcpy(&v, take(sizeof(v)), sizeof(v));
        return v;
    }
    std::string text() {
        const auto n = get<uint64_t>();
        insist(n <= 65535, "oversized name");
        return std::string(reinterpret_cast<const char *>(take(n)), size_t(n));
    }
    void skip_value(uint32_t type) {
        uint64_t count = 1;
        if (type == 9) { // array of scalar metadata, e.g. general.tags
            type = get<uint32_t>();
            count = get<uint64_t>();
            insist(count <= data.size(), "bad array count");
        }
        if (type == 8) {
            for (uint64_t i = 0; i < count; ++i) take(get<uint64_t>());
            return;
        }
        constexpr uint8_t widths[] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
        insist(type < sizeof(widths) && widths[type], "unsupported metadata type");
        take(count * widths[type]);
    }
};

// Check exponent bits explicitly, even in builds using fast-math.
inline float fp32(uint32_t bits) {
    insist((bits & 0x7f800000u) != 0x7f800000u, "non-finite float");
    float v;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}
inline float fp16(uint16_t bits) {
    const unsigned exponent = (bits >> 10) & 31;
    const unsigned fraction = bits & 1023;
    insist(exponent != 31, "non-finite half");
    if (!exponent) return float(fraction) * ((bits & 0x8000) ? -0x1p-24f : 0x1p-24f);
    return fp32((uint32_t(bits & 0x8000) << 16) | ((exponent + 112) << 23) | (fraction << 13));
}

struct Matrix {
    uint64_t x = 0, y = 0, offset = 0;
    uint32_t type = 0;
    uint64_t bytes() const { return x * y * (type ? 2 : 4); }
    std::vector<float> load(const std::vector<uint8_t>& data, uint64_t base) const {
        Cursor cur{data, base + offset};
        std::vector<float> out(x * y);
        for (float& f : out) f = type ? fp16(cur.get<uint16_t>()) : fp32(cur.get<uint32_t>());
        return out;
    }
};

inline Adapter decode(const std::vector<uint8_t>& data, int input_dim, int vocab) {
    static_assert(sizeof(float) == 4, "expected IEEE-754 float");
    Cursor cur{data};
    insist(input_dim > 0 && vocab > 0 && data.size() <= file_limit, "invalid dimensions or file size");
    insist(cur.get<uint32_t>() == 0x46554747 && cur.get<uint32_t>() == 3, "expected little-endian GGUF v3");
    insist(cur.get<uint64_t>() == 2, "expected only the two output LoRA matrices");
    const auto nmeta = cur.get<uint64_t>();
    insist(nmeta <= 4096, "too many metadata entries");
    std::set<std::string> seen;
    uint32_t alignment = 32;
    float alpha = 0;
    for (uint64_t i = 0; i < nmeta; ++i) {
        const auto key = cur.text();
        insist(!key.empty() && seen.insert(key).second, "empty or duplicate metadata key");
        const auto type = cur.get<uint32_t>();
        if (key == "general.architecture")
            insist(type == 8 && cur.text() == "nemochonk", "wrong architecture");
        else if (key == "general.type")
            insist(type == 8 && cur.text() == "adapter", "expected an adapter");
        else if (key == "adapter.type")
            insist(type == 8 && cur.text() == "lora", "expected a LoRA");
        else if (key == "adapter.lora.alpha") {
            insist(type == 6, "expected float32 alpha");
            alpha = fp32(cur.get<uint32_t>());
            insist(alpha > 0, "expected positive alpha");
        } else if (key == "general.alignment") {
            insist(type == 4, "expected uint32 alignment");
            alignment = cur.get<uint32_t>();
            insist(alignment >= 8 && !(alignment & (alignment - 1)), "bad alignment");
        } else {
            insist(key.compare(0, 8, "adapter.") != 0, "unsupported adapter extension");
            cur.skip_value(type);
        }
    }
    insist(seen.count("general.architecture") && seen.count("general.type") &&
           seen.count("adapter.type") && seen.count("adapter.lora.alpha"), "missing LoRA metadata");
    Matrix a, b;
    for (int i = 0; i < 2; ++i) {
        const auto name = cur.text();
        insist(name == "output.weight.lora_a" || name == "output.weight.lora_b", "unexpected tensor name");
        Matrix& t = name.back() == 'a' ? a : b;
        insist(!t.x && cur.get<uint32_t>() == 2, "duplicate or non-matrix tensor");
        t.x = cur.get<uint64_t>();
        t.y = cur.get<uint64_t>();
        t.type = cur.get<uint32_t>();
        t.offset = cur.get<uint64_t>();
        insist(t.x && t.y && t.type <= 1, "expected nonempty F32 or F16 tensor");
    }
    // These bounds make all subsequent byte counts and additions safe.
    insist(a.x == uint64_t(input_dim) && b.y == uint64_t(vocab) &&
           a.y == b.x && a.y <= 64, "incompatible dimensions or rank");
    cur.take((alignment - cur.pos % alignment) % alignment);
    const auto remaining = data.size() - cur.pos;
    for (const Matrix *t : {&a, &b})
        insist(!(t->offset % alignment) && t->offset <= remaining &&
               t->bytes() <= remaining - t->offset, "misaligned or truncated tensor");
    insist(a.offset + a.bytes() <= b.offset || b.offset + b.bytes() <= a.offset, "overlapping tensors");
    return {int(a.y), alpha, a.load(data, cur.pos), b.load(data, cur.pos)};
}
} // namespace gguf_detail

inline Adapter read(const std::string& path, int input_dim, int vocab) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const std::streamoff size = file.tellg();
    gguf_detail::insist(size > 0 && uint64_t(size) <= gguf_detail::file_limit, "cannot open file or invalid size");
    std::vector<uint8_t> data(static_cast<size_t>(size));
    file.seekg(0);
    gguf_detail::insist(bool(file.read(reinterpret_cast<char *>(data.data()), size)), "read failed");
    return gguf_detail::decode(data, input_dim, vocab);
}
} // namespace ncxlora
