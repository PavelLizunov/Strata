// Standalone CUDA test, no model or tokenizer required.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <stdexcept>
using bf16 = __nv_bfloat16;
#define CK(call) do { cudaError_t err = (call); if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err)); } while (0)
#include "ncx_lora.cuh"

int main() {
    constexpr int rows = 6, dim = 3072, vocab = 257;
    // Force contributions from different warps and the final projected element.
    ncxlora::Adapter w{2, 1.f, std::vector<float>(2 * dim), std::vector<float>(2 * vocab)};
    w.a[31] = 2.f;
    w.a[dim - 1] = -1.f;
    w.a[dim + 47] = 4.f;
    for (int v = 0; v < vocab; ++v) {
        w.b[2 * v] = float(v);
        w.b[2 * v + 1] = 1.f;
    }
    ncxlora::Heads heads;
    for (int i = 0; i < 2; ++i) heads.push_back(std::make_unique<ncxlora::Head>(w, vocab, rows));
    std::vector<bf16> h(rows * dim);
    for (int i = 0; i < rows * dim; ++i) h[i] = __float2bfloat16(float(i / dim + 1));
    bf16* hidden;
    float* dst;
    CK(cudaMalloc(&hidden, h.size() * sizeof(bf16)));
    CK(cudaMalloc(&dst, rows * vocab * sizeof(float)));
    CK(cudaMemcpy(hidden, h.data(), h.size() * sizeof(bf16), cudaMemcpyHostToDevice));
    auto check = [&](int n, const char* scales, float expected) {
        if (!ncxlora::select(heads, scales)) throw std::runtime_error("bad selection");
        std::vector<float> logits(n * vocab, 3.f);
        CK(cudaMemcpy(dst, logits.data(), logits.size() * sizeof(float), cudaMemcpyHostToDevice));
        for (const auto& head : heads) head->apply(hidden, dim, dst, vocab, n, nullptr);
        CK(cudaMemcpy(logits.data(), dst, logits.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int i = 0; i < n; ++i)
            for (int v = 0; v < vocab; ++v)
                if (logits[i * vocab + v] != 3.f + expected * (i + 1) * (v + 4))
                    throw std::runtime_error("unexpected output head correction");
    };
    check(1, "1,0", 0.5f);
    check(rows, "0.5,1", 0.75f);
    check(rows, "", 0.f);
    for (auto bad : {"1", "1,2,3", "1,", "nan,0", "-1,0", "0,inf"})
        if (ncxlora::select(heads, bad)) throw std::runtime_error("invalid scale accepted");
    CK(cudaFree(dst));
    CK(cudaFree(hidden));
    std::puts("LoRA CUDA test passed");
}
