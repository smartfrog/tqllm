#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace tqllm::fitq {

struct DeviceCode { int state, coarse, fine, mul_coarse, mul_fine; };

__host__ __device__ constexpr DeviceCode device_code(int code) {
    constexpr DeviceCode codes[] = {
        {32, 8, 0, 0, 0}, {32, 10, 0, 0, 0}, {32, 12, 0, 0, 0},
        {24, 6, 2, 1, 4}, {32, 8, 2, 1, 4}, {32, 8, 3, 4, 7}, {32, 8, 4, 4, 3},
    };
    return codes[code];
}

template<int Code> inline constexpr int tile_words = 2 * (device_code(Code).coarse + 4 * device_code(Code).fine);

template<int State, int Ring = 0>
__device__ __forceinline__ uint32_t window(const uint32_t * words, int bits, int end) {
    const int first = (end + bits - State) % bits;
    if constexpr (Ring == 256) {
        // Full matrix tiles have a whole number of coarse words.
        const int word = first / 32, shift = first % 32;
        uint32_t v = words[word] << shift;
        if (shift) v |= words[(word + 1) % (bits / 32)] >> (32 - shift);
        return v >> (32 - State);
    } else {
        // Short rings can wrap inside a word, before its zero padding.
        uint32_t v = 0;
        int pos = first;
        for (int left = State; left > 0;) {
            const int count = min(left, min(bits - pos, 32 - pos % 32));
            const uint32_t chunk = (words[pos / 32] << (pos % 32)) >> (32 - count);
            v = count == 32 ? chunk : (v << count) | chunk;
            left -= count;
            pos += count;
            if (pos == bits) pos = 0;
        }
        return v;
    }
}

template<int Fine>
__device__ __forceinline__ uint32_t fine_lanes(const uint32_t * words, int step) {
    if constexpr (Fine == 3) {
        const int g = 3 * (step / 8), i = step % 8;
        if (i < 6) return (words[g + i / 2] >> (3 * (i % 2))) & 0x07070707u;
        if (i == 6) return ((words[g] >> 6) & 0x03030303u) | ((words[g + 1] >> 4) & 0x04040404u);
        return ((words[g + 1] >> 7) & 0x01010101u) | ((words[g + 2] >> 5) & 0x06060606u);
    } else {
        constexpr int per_word = 8 / Fine;
        const uint32_t mask = ((1u << Fine) - 1) * 0x01010101u;
        return (words[step / per_word] >> (Fine * (step % per_word))) & mask;
    }
}

// Four decoded weights in byte lanes, as specified by FORMAT.md 6.2/6.3.
template<int Code, int Ring = 0>
__device__ __forceinline__ uint32_t decode4(const uint32_t * words, int step, int count = Ring) {
    constexpr auto c = device_code(Code);
    const int bits = count / 4 * c.coarse;
    const uint32_t state = window<c.state, Ring>(words, bits, (step + 1) * c.coarse);
    const int phase = step % 4;
    if constexpr (!c.fine) {
        constexpr uint32_t mix[] = {0x229c08b7, 0x1721c301, 0x1cbe79b1, 0xef93fded};
        const uint32_t x = state * mix[phase];
        return x + (x & 0x87878787u) * 17u;
    } else {
        constexpr uint32_t lo[] = {0xa4b0a0d3, 0x56a38bfb, 0x67bc822d, 0xed744423};
        constexpr uint32_t hi[] = {0xca260199, 0xe0a3bae7, 0x30541ca5, 0x6764aa37};
        constexpr uint32_t mask = 0x0f0f0f0fu;
        const uint32_t x = state * lo[phase];
        uint32_t coarse = (x & mask) + ((x >> 4) & mask);
        if constexpr (c.state == 32) coarse += (state * hi[phase]) & mask;
        return c.mul_coarse * coarse + c.mul_fine * fine_lanes<c.fine>(words + (bits + 31) / 32, step);
    }
}

} // namespace tqllm::fitq
