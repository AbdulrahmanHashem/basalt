// src/core/card_link_probe.cu - tiny UVA peer read/write integrity probe kernel for src/core/card_link.cpp.
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::core::detail {
namespace {

constexpr int kProbeThreads = 256;

__device__ inline void peer_uva_copy_xor_stage(uint32_t* __restrict__ dst, const uint32_t* __restrict__ src,
                                               size_t n_words, uint32_t mask, unsigned int bx) {
    const size_t i = (size_t) bx * kProbeThreads + threadIdx.x;
    if (i < n_words) dst[i] = src[i] ^ mask;
}

__global__ void __launch_bounds__(kProbeThreads)
peer_uva_copy_xor_kernel(uint32_t* __restrict__ dst, const uint32_t* __restrict__ src, size_t n_words, uint32_t mask) {
    peer_uva_copy_xor_stage(dst, src, n_words, mask, blockIdx.x);
}

__global__ void __launch_bounds__(1)
peer_mrd_flush_kernel(const uint32_t* peer_ptr, uint32_t* local_sink) {
    uint32_t v;
    asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(peer_ptr) : "memory");
    *local_sink = v;
}

}  // namespace

cudaError_t launch_peer_uva_copy_xor(uint32_t* dst, const uint32_t* src, size_t n_words, uint32_t mask,
                                     cudaStream_t stream) {
    if (n_words == 0) return cudaSuccess;
    const unsigned int blocks = (unsigned int) ((n_words + kProbeThreads - 1) / kProbeThreads);
    peer_uva_copy_xor_kernel<<<blocks, kProbeThreads, 0, stream>>>(dst, src, n_words, mask);
    return cudaGetLastError();
}

cudaError_t launch_peer_mrd_flush(const void* peer_ptr, uint32_t* local_sink, cudaStream_t stream) {
    if (peer_ptr == nullptr || local_sink == nullptr) return cudaSuccess;
    const uintptr_t aligned = reinterpret_cast<uintptr_t>(peer_ptr) & ~(uintptr_t) 3u;
    peer_mrd_flush_kernel<<<1, 1, 0, stream>>>(reinterpret_cast<const uint32_t*>(aligned), local_sink);
    return cudaGetLastError();
}

}  // namespace basalt::core::detail
