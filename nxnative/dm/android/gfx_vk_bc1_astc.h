// Direct BC1 (DXT1) -> ASTC 4x4 block transcoder for GPUs without native BC
// support (Arm Mali, PowerVR) that support hardware ASTC LDR.
// - Opaque 4-color BC1 (c0 > c1): exact lossless ASTC 4x4 single-plane CEM 8
//   (block mode 0x042: 4x4 weight grid, 2-bit weights, 8-bit direct RGB endpoints).
// - 3-color BC1 (c0 <= c1) without punch-through texels: ASTC 4x4 CEM 8.
// - 3-color BC1_RGBA (c0 <= c1) with punch-through alpha (idx == 3): ASTC 4x4
//   dual-plane CEM 12 (block mode 0x441: 4x4 1-bit weights, CCS=3 Alpha, 8-bit
//   direct RGBA endpoints), preserving exact 1-bit transparency.
#pragma once
#include <stddef.h>
#include <stdint.h>
#include <string.h>

static inline uint32_t vk_bitrev32(uint32_t x) {
#if defined(__clang__)
    return __builtin_bitreverse32(x);
#else
    x = ((x >> 1) & 0x55555555u) | ((x & 0x55555555u) << 1);
    x = ((x >> 2) & 0x33333333u) | ((x & 0x33333333u) << 2);
    x = ((x >> 4) & 0x0f0f0f0fu) | ((x & 0x0f0f0f0fu) << 4);
    x = ((x >> 8) & 0x00ff00ffu) | ((x & 0x00ff00ffu) << 8);
    return (x >> 16) | (x << 16);
#endif
}

static inline void vk_bc1_block_to_astc4x4(int is_rgba, const uint8_t src[8], uint8_t dst[16]) {
    uint16_t c0, c1;
    uint32_t idx;
    memcpy(&c0, src, 2);
    memcpy(&c1, src + 2, 2);
    memcpy(&idx, src + 4, 4);

    uint32_t r0 = (c0 >> 11) & 31u; r0 = (r0 << 3) | (r0 >> 2);
    uint32_t g0 = (c0 >> 5) & 63u;  g0 = (g0 << 2) | (g0 >> 4);
    uint32_t b0 = c0 & 31u;         b0 = (b0 << 3) | (b0 >> 2);
    uint32_t r1 = (c1 >> 11) & 31u; r1 = (r1 << 3) | (r1 >> 2);
    uint32_t g1 = (c1 >> 5) & 63u;  g1 = (g1 << 2) | (g1 >> 4);
    uint32_t b1 = c1 & 31u;         b1 = (b1 << 3) | (b1 >> 2);

    // ASTC CEM 8 / CEM 12 triggers blue-contraction when v1+v3+v5 < v0+v2+v4.
    // Keep r1+g1+b1 >= r0+g0+b0 by swapping endpoints and flipping weights.
    int swapped = 0;
    if (r1 + g1 + b1 < r0 + g0 + b0) {
        uint32_t t;
        t = r0; r0 = r1; r1 = t;
        t = g0; g0 = g1; g1 = t;
        t = b0; b0 = b1; b1 = t;
        swapped = 1;
    }

    int has_idx3 = 0;
    if (c0 <= c1) {
        uint32_t both = (idx & (idx >> 1)) & 0x55555555u;
        has_idx3 = both != 0;
    }

    uint64_t lo, hi;
    if (c0 <= c1 && is_rgba && has_idx3) {
        // Dual-plane ASTC 4x4: block mode 0x441 (D=1, H=0, W=4, H=4, R=2 -> 1-bit weights),
        // 1 partition, CEM 12 (LDR RGBA direct, 8x8-bit endpoints), CCS=3 (Alpha on plane 1).
        lo = 0x18441ull |
             ((uint64_t)r0 << 17) | ((uint64_t)r1 << 25) |
             ((uint64_t)g0 << 33) | ((uint64_t)g1 << 41) |
             ((uint64_t)b0 << 49) | ((uint64_t)b1 << 57);
        hi = (uint64_t)(b1 >> 7) | ((uint64_t)255u << 9) | (3ull << 30);

        uint32_t w32 = 0;
        for (int i = 0; i < 16; i++) {
            uint32_t k = (idx >> (2 * i)) & 3u;
            uint32_t wr, wa;
            if (k == 3u) { wr = 0u; wa = 0u; }
            else {
                wa = 1u;
                if (k == 0u) wr = swapped ? 1u : 0u;
                else if (k == 1u) wr = swapped ? 0u : 1u;
                else wr = 0u;
            }
            w32 |= (wr | (wa << 1)) << (2 * i);
        }
        hi |= (uint64_t)vk_bitrev32(w32) << 32;
    } else {
        // Single-plane ASTC 4x4: block mode 0x042 (D=0, H=0, W=4, H=4, R=4 -> 2-bit weights),
        // 1 partition, CEM 8 (LDR RGB direct, 6x8-bit endpoints, alpha = 255).
        static const uint32_t lut4_norm[4] = {0u, 3u, 1u, 2u};
        static const uint32_t lut4_swap[4] = {3u, 0u, 2u, 1u};
        static const uint32_t lut3_norm[4] = {0u, 3u, 1u, 0u};
        static const uint32_t lut3_swap[4] = {3u, 0u, 2u, 0u};
        const uint32_t *lut = (c0 > c1)
            ? (swapped ? lut4_swap : lut4_norm)
            : (swapped ? lut3_swap : lut3_norm);

        lo = 0x10042ull |
             ((uint64_t)r0 << 17) | ((uint64_t)r1 << 25) |
             ((uint64_t)g0 << 33) | ((uint64_t)g1 << 41) |
             ((uint64_t)b0 << 49) | ((uint64_t)b1 << 57);
        hi = (uint64_t)(b1 >> 7);

        uint32_t w32 = 0;
        for (int i = 0; i < 16; i++)
            w32 |= lut[(idx >> (2 * i)) & 3u] << (2 * i);
        hi |= (uint64_t)vk_bitrev32(w32) << 32;
    }

    memcpy(dst, &lo, 8);
    memcpy(dst + 8, &hi, 8);
}

static inline void vk_bc1_to_astc4x4_slices(int is_rgba, const uint8_t *src, size_t pitch, size_t slice,
                                            uint32_t w, uint32_t h, uint32_t z, uint8_t *dst) {
    uint32_t bx = (w + 3u) / 4u, by = (h + 3u) / 4u;
    size_t dst_row = (size_t)bx * 16u;
    for (uint32_t s = 0; s < z; s++) {
        const uint8_t *sp = src + (size_t)s * slice;
        for (uint32_t y = 0; y < by; y++) {
            const uint8_t *sr = sp + (size_t)y * pitch;
            uint8_t *dr = dst + ((size_t)s * by + y) * dst_row;
            for (uint32_t x = 0; x < bx; x++)
                vk_bc1_block_to_astc4x4(is_rgba, sr + (size_t)x * 8u, dr + (size_t)x * 16u);
        }
    }
}
