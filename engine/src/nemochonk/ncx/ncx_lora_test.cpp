// Standalone C++17 test. Only the host parser is needed.
#include "ncx_lora_reader.hpp"
#include <iostream>

int main() {
    using ncxlora::gguf_detail::decode;
    using Bytes = std::vector<uint8_t>;
    Bytes data;
    auto put = [&](auto value) {
        const size_t offset = data.size();
        data.resize(offset + sizeof(value));
        std::memcpy(data.data() + offset, &value, sizeof(value));
        return offset;
    };
    auto text = [&](const std::string& s) {
        put(uint64_t(s.size()));
        data.insert(data.end(), s.begin(), s.end());
        return data.size() - s.size();
    };
    auto meta = [&](const char* key, uint32_t type) { text(key); put(type); };

    put(0x46554747u); put(3u); put(uint64_t(2)); put(uint64_t(6));
    meta("general.type", 8); text("adapter");
    meta("general.architecture", 8); const auto arch = text("nemochonk");
    meta("adapter.type", 8); text("lora");
    meta("adapter.lora.alpha", 6); const auto alpha = put(0.8f);
    meta("general.alignment", 4); const auto align = put(64u);
    meta("general.tags", 9); put(8u); const auto count = put(uint64_t(1)); text("test");

    // Directory order B, A; payload order A, B. Rank 2 exposes transposition bugs.
    const auto name = text("output.weight.lora_b");
    put(2u); const auto rank = put(uint64_t(2)); put(uint64_t(4));
    const auto type = put(0u); const auto offset = put(uint64_t(64));
    text("output.weight.lora_a");
    put(2u); put(uint64_t(3)); put(uint64_t(2)); put(1u); put(uint64_t(0));
    data.resize((data.size() + 63) / 64 * 64);
    const size_t a = data.size();
    for (int h : {0x3c00, 0xc000, 0x0001, 0x83ff, 0x7bff, 0x8000}) put(uint16_t(h));
    data.resize(a + 64);
    for (float f : {1.5f, 2.f, 3.f, 4.f, -1.f, 0.f, 5.f, 6.f}) put(f);

    const auto adapter = decode(data, 3, 4);
    if (adapter.rank != 2 || adapter.alpha != 0.8f ||
        adapter.a != std::vector<float>{1, -2, 0x1p-24f, -1023 * 0x1p-24f, 65504, 0} ||
        adapter.b != std::vector<float>{1.5f, 2, 3, 4, -1, 0, 5, 6})
        throw std::runtime_error("unexpected LoRA layout or conversion");

    auto reject = [](const Bytes& bytes, int dim = 3, int vocab = 4) {
        try { (void)decode(bytes, dim, vocab); }
        catch (const std::runtime_error&) { return; }
        throw std::runtime_error("invalid LoRA accepted");
    };
    auto corrupt = [&](size_t pos, auto value) {
        Bytes bad = data;
        std::memcpy(&bad.at(pos), &value, sizeof(value));
        reject(bad);
    };
    reject(data, 4, 4);
    reject(data, 3, 5);
    corrupt(0, 'X');
    corrupt(4, 2u);
    corrupt(8, uint64_t(3));
    corrupt(arch, 'X');
    corrupt(name + sizeof("output.weight.lora_") - 1, 'a'); // Duplicate A
    corrupt(rank, UINT64_MAX);
    corrupt(type, 2u);
    corrupt(align, 63u);
    corrupt(count, UINT64_MAX);
    corrupt(offset, uint64_t(0)); // Overlap
    corrupt(offset, uint64_t(1));
    corrupt(offset, UINT64_MAX - 63);
    corrupt(alpha, 0.f);
    corrupt(alpha, 0x7fc00000u);
    corrupt(a, uint16_t(0x7c00));
    corrupt(a + 64, 0xff800000u);
    for (size_t n = 0; n < data.size(); ++n) reject(Bytes(data.begin(), data.begin() + n));
    std::cout << "LoRA reader passed\n";
}
