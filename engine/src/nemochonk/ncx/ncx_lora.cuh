#pragma once
#include "ncx_lora_reader.hpp"
#include <cstdlib>
#include <memory>

// CUDA, one engine per process. The target head runs outside the draft graphs.
namespace ncxlora {
__global__ void project(const bf16* hidden, const float* a, float* tmp, int dim) {
    const int t = threadIdx.x;
    float x = 0;
    for (int i = t; i < dim; i += blockDim.x)
        x += __bfloat162float(hidden[blockIdx.y * dim + i]) * a[blockIdx.x * dim + i];
    __shared__ float sums[8];
    for (int j = 16; j; j >>= 1)
        x += __shfl_down_sync(0xffffffffu, x, j);
    if (!(t & 31)) sums[t >> 5] = x;
    __syncthreads();
    if (t < 32) {
        x = t < 8 ? sums[t] : 0.f;
        for (int j = 16; j; j >>= 1)
            x += __shfl_down_sync(0xffffffffu, x, j);
        if (!t) tmp[blockIdx.y * gridDim.x + blockIdx.x] = x;
    }
}

__global__ void add(const float* tmp, const float* b, float* logits, int vocab, int r, float gain) {
    int v = blockDim.x * blockIdx.x + threadIdx.x;
    if (v >= vocab) return;
    tmp += blockIdx.y * r;
    float y = tmp[0] * b[v];
    for (int k = 1; k < r; ++k)
        y += tmp[k] * b[k * vocab + v];
    logits[blockIdx.y * vocab + v] += gain * y;
}

struct Head {
    int rank;
    float gain, scale = 0;
    float *a = nullptr, *b = nullptr, *tmp = nullptr;

    Head(const Adapter& w, int vocab, int rows) : rank(w.rank), gain(w.alpha / rank) {
        // Store B by rank for contiguous loads across neighbouring tokens.
        std::vector<float> bt(w.b.size());
        for (int k = 0; k < rank; ++k)
            for (int v = 0; v < vocab; ++v)
                bt[k * vocab + v] = w.b[v * rank + k];
        CK(cudaMalloc(&a, w.a.size() * sizeof(float)));
        CK(cudaMalloc(&b, bt.size() * sizeof(float)));
        CK(cudaMalloc(&tmp, rows * rank * sizeof(float)));
        CK(cudaMemcpy(a, w.a.data(), w.a.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(b, bt.data(), bt.size() * sizeof(float), cudaMemcpyHostToDevice));
    }
    Head(const Head&) = delete;
    Head& operator=(const Head&) = delete;
    ~Head() {
        cudaFree(a);
        cudaFree(b);
        cudaFree(tmp);
    }
    void apply(const bf16* h, int dim, float* dst, int vocab, int rows, cudaStream_t stream) const {
        if (!scale) return;
        project<<<dim3(rank, rows), 256, 0, stream>>>(h, a, tmp, dim);
        add<<<dim3((vocab + 255) / 256, rows), 256, 0, stream>>>(tmp, b, dst, vocab, rank, gain * scale);
        CK(cudaPeekAtLastError());
    }
};

using Heads = std::vector<std::unique_ptr<Head>>;

// A missing key always starts a fresh request with every adapter disabled.
inline bool select(Heads& heads, const std::string& csv) {
    for (auto& head : heads)
        head->scale = 0;
    if (csv.empty()) return true;
    const char* p = csv.c_str();
    for (size_t i = 0; i < heads.size(); ++i) {
        char* end = nullptr;
        float value = std::strtof(p, &end);
        uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        if (end == p || (bits & 0x7f800000u) == 0x7f800000u || value < 0 || value > 2) return false;
        heads[i]->scale = value;
        if (i + 1 == heads.size()) return end == csv.data() + csv.size();
        if (*end != ',') return false;
        p = end + 1;
    }
    return false;
}
} // namespace ncxlora
