// Direct BC1/BC3 -> ASTC 4x4 and BC4/BC5 -> ETC2/EAC block transcoders for GPUs
// without native BC support (Arm Mali, PowerVR) that support hardware ASTC / ETC2.
//
// - BC1 (DXT1) -> ASTC 4x4:
//   * Opaque 4-color (c0 > c1): exact lossless single-plane CEM 8 (mode 0x042).
//   * 3-color (c0 <= c1) opaque: single-plane CEM 8 (mode 0x042).
//   * 3-color BC1_RGBA with punch-through alpha (idx == 3): dual-plane CEM 12
//     (mode 0x441, 1-bit weights, CCS=3 Alpha, 8-bit direct RGBA endpoints).
// - BC3 (DXT5) -> ASTC 4x4:
//   * Constant alpha == 255: exact single-plane CEM 8 (mode 0x042).
//   * Constant alpha < 255: exact single-plane CEM 12 (mode 0x042, 8-bit RGBA).
//   * Variable alpha: dual-plane CEM 12 (mode 0x442, 2-bit RGB + 2-bit Alpha
//     weights, CCS=3 Alpha, BISE range 0..47 trit+4-bit RGBA endpoints in 45 bits).
// - BC4 / BC5 -> ETC2 EAC_R11 / EAC_R11G11 (UNORM & SNORM):
//   * 1:1 block size (8 B/block BC4, 16 B/block BC5), 2x less VRAM/BW for BC5.
#pragma once
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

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

static inline uint64_t vk_bitrev64(uint64_t x) {
#if defined(__clang__)
    return __builtin_bitreverse64(x);
#else
    return ((uint64_t)vk_bitrev32((uint32_t)x) << 32) | (uint64_t)vk_bitrev32((uint32_t)(x >> 32));
#endif
}

// Encode 5 trits (t0..t4 in 0..2) into 8-bit ASTC BISE trit block T[7:0] per Khronos ASTC spec.
static inline uint8_t vk_astc_pack_5trits(unsigned t0, unsigned t1, unsigned t2, unsigned t3, unsigned t4) {
    unsigned C;
    if (t2 == 2u) {
        if (t1 == 2u) C = (3u << 2) | t0;                          // C[3:2]=11, C[1:0]=t0 (t0!=3)
        else          C = (t1 << 4) | ((t0 & 2u) << 2) | ((t0 & 1u) << 2) | 3u;
    } else {
        C = (t2 << 4) | (t1 << 2) | t0;
    }
    // Fix t2==2, t1!=2 encoding: C[1:0]=3, C[4]=t1, C[3:2] = t0==0?0 : t0==1?1 : 2 (C[3], C[2]&~C[3] -> 00=0, 01=1, 10=2)
    if (t2 == 2u && t1 != 2u)
        C = (t1 << 4) | (t0 << 2) | 3u;

    if (t4 == 2u && t3 == 2u) {
        // T[4:2] = 7, C = {T[7:5], T[1:0]}
        return (uint8_t)(((C & 0x1cu) << 3) | (7u << 2) | (C & 3u));
    }
    if (t4 == 2u) {
        // T[4:0] = C, T[6:5] = 3, T[7] = t3
        return (uint8_t)((t3 << 7) | (3u << 5) | C);
    }
    // T[4:0] = C, T[6:5] = t3, T[7] = t4
    return (uint8_t)((t4 << 7) | (t3 << 5) | C);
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

static inline void vk_bc3_block_to_astc4x4(const uint8_t src[16], uint8_t dst[16]) {
    // 1. Decode BC4 alpha block (bytes 0..7)
    uint32_t a0 = src[0], a1 = src[1];
    uint32_t apal[8];
    apal[0] = a0; apal[1] = a1;
    if (a0 > a1) {
        apal[2] = (6u * a0 + 1u * a1 + 3u) / 7u;
        apal[3] = (5u * a0 + 2u * a1 + 3u) / 7u;
        apal[4] = (4u * a0 + 3u * a1 + 3u) / 7u;
        apal[5] = (3u * a0 + 4u * a1 + 3u) / 7u;
        apal[6] = (2u * a0 + 5u * a1 + 3u) / 7u;
        apal[7] = (1u * a0 + 6u * a1 + 3u) / 7u;
    } else {
        apal[2] = (4u * a0 + 1u * a1 + 2u) / 5u;
        apal[3] = (3u * a0 + 2u * a1 + 2u) / 5u;
        apal[4] = (2u * a0 + 3u * a1 + 2u) / 5u;
        apal[5] = (1u * a0 + 4u * a1 + 2u) / 5u;
        apal[6] = 0u;
        apal[7] = 255u;
    }
    uint64_t abits = 0;
    memcpy(&abits, src + 2, 6);
    uint32_t aval[16], amin = 255u, amax = 0u;
    for (int i = 0; i < 16; i++) {
        uint32_t v = apal[(abits >> (3 * i)) & 7u];
        aval[i] = v;
        if (v < amin) amin = v;
        if (v > amax) amax = v;
    }

    // Fast exact paths when alpha is constant across the 4x4 block.
    if (amin == amax) {
        if (amin == 255u) {
            vk_bc1_block_to_astc4x4(0, src + 8, dst);
            return;
        }
        uint16_t c0, c1; uint32_t idx;
        memcpy(&c0, src + 8, 2); memcpy(&c1, src + 10, 2); memcpy(&idx, src + 12, 4);
        uint32_t r0 = (c0 >> 11) & 31u; r0 = (r0 << 3) | (r0 >> 2);
        uint32_t g0 = (c0 >> 5) & 63u;  g0 = (g0 << 2) | (g0 >> 4);
        uint32_t b0 = c0 & 31u;         b0 = (b0 << 3) | (b0 >> 2);
        uint32_t r1 = (c1 >> 11) & 31u; r1 = (r1 << 3) | (r1 >> 2);
        uint32_t g1 = (c1 >> 5) & 63u;  g1 = (g1 << 2) | (g1 >> 4);
        uint32_t b1 = c1 & 31u;         b1 = (b1 << 3) | (b1 >> 2);
        int swapped = 0;
        if (r1 + g1 + b1 < r0 + g0 + b0) {
            uint32_t t; t = r0; r0 = r1; r1 = t; t = g0; g0 = g1; g1 = t; t = b0; b0 = b1; b1 = t; swapped = 1;
        }
        static const uint32_t lut4_norm[4] = {0u, 3u, 1u, 2u};
        static const uint32_t lut4_swap[4] = {3u, 0u, 2u, 1u};
        const uint32_t *lut = swapped ? lut4_swap : lut4_norm;
        // Single-plane mode 0x042, 1 partition, CEM 12 (LDR RGBA direct, 8x8-bit endpoints)
        uint64_t lo = 0x18042ull |
                      ((uint64_t)r0 << 17) | ((uint64_t)r1 << 25) |
                      ((uint64_t)g0 << 33) | ((uint64_t)g1 << 41) |
                      ((uint64_t)b0 << 49) | ((uint64_t)b1 << 57);
        uint64_t hi = (uint64_t)(b1 >> 7) | ((uint64_t)amin << 1) | ((uint64_t)amin << 9);
        uint32_t w32 = 0;
        for (int i = 0; i < 16; i++) w32 |= lut[(idx >> (2 * i)) & 3u] << (2 * i);
        hi |= (uint64_t)vk_bitrev32(w32) << 32;
        memcpy(dst, &lo, 8); memcpy(dst + 8, &hi, 8);
        return;
    }

    // Variable alpha: ASTC 4x4 Dual-Plane mode 0x442 (D=1, H=0, W=4, H=4, R=4 -> 2-bit RGB + 2-bit Alpha weights),
    // 1 partition, CEM 12 (LDR RGBA direct), CCS=3 (Alpha on plane 1), 8 endpoints in 45 bits (BISE range 0..47: trit + 4 bits).
    uint16_t c0, c1; uint32_t idx;
    memcpy(&c0, src + 8, 2); memcpy(&c1, src + 10, 2); memcpy(&idx, src + 12, 4);
    uint32_t r0 = (c0 >> 11) & 31u; r0 = (r0 << 3) | (r0 >> 2);
    uint32_t g0 = (c0 >> 5) & 63u;  g0 = (g0 << 2) | (g0 >> 4);
    uint32_t b0 = c0 & 31u;         b0 = (b0 << 3) | (b0 >> 2);
    uint32_t r1 = (c1 >> 11) & 31u; r1 = (r1 << 3) | (r1 >> 2);
    uint32_t g1 = (c1 >> 5) & 63u;  g1 = (g1 << 2) | (g1 >> 4);
    uint32_t b1 = c1 & 31u;         b1 = (b1 << 3) | (b1 >> 2);

    // Khronos ASTC spec Table C.2.15 (QUANT_48 = 1 trit + 4 bits, range 0..47):
    // Hardware unquantization uses bit-inversion on odd m (m & 1), so scrambled BISE
    // index q = (trit << 4) | m is non-monotonic (e.g. q=1 decodes to 255, not 5).
    static const uint8_t astc_unq47[48] = {
          0, 255,  16, 239,  32, 223,  48, 207,  65, 190,  81, 174,  97, 158, 113, 142,
          5, 250,  21, 234,  38, 217,  54, 201,  70, 185,  86, 169, 103, 152, 119, 136,
         11, 244,  27, 228,  43, 212,  59, 196,  76, 179,  92, 163, 108, 147, 124, 131
    };
    static const uint8_t astc_q47[256] = {
          0,   0,   0,  16,  16,  16,  16,  16,  32,  32,  32,  32,  32,  32,   2,   2,
          2,   2,   2,  18,  18,  18,  18,  18,  34,  34,  34,  34,  34,  34,   4,   4,
          4,   4,   4,  20,  20,  20,  20,  20,  20,  36,  36,  36,  36,  36,   6,   6,
          6,   6,   6,  22,  22,  22,  22,  22,  22,  38,  38,  38,  38,  38,  38,   8,
          8,   8,   8,   8,  24,  24,  24,  24,  24,  40,  40,  40,  40,  40,  40,  10,
         10,  10,  10,  10,  26,  26,  26,  26,  26,  42,  42,  42,  42,  42,  42,  12,
         12,  12,  12,  12,  28,  28,  28,  28,  28,  28,  44,  44,  44,  44,  44,  14,
         14,  14,  14,  14,  30,  30,  30,  30,  30,  30,  46,  46,  46,  46,  46,  46,
         47,  47,  47,  47,  47,  47,  31,  31,  31,  31,  31,  31,  15,  15,  15,  15,
         15,  45,  45,  45,  45,  45,  29,  29,  29,  29,  29,  29,  13,  13,  13,  13,
         13,  43,  43,  43,  43,  43,  43,  27,  27,  27,  27,  27,  11,  11,  11,  11,
         11,  41,  41,  41,  41,  41,  41,  25,  25,  25,  25,  25,   9,   9,   9,   9,
          9,  39,  39,  39,  39,  39,  39,  23,  23,  23,  23,  23,  23,   7,   7,   7,
          7,   7,  37,  37,  37,  37,  37,  21,  21,  21,  21,  21,  21,   5,   5,   5,
          5,   5,  35,  35,  35,  35,  35,  35,  19,  19,  19,  19,  19,   3,   3,   3,
          3,   3,  33,  33,  33,  33,  33,  33,  17,  17,  17,  17,  17,   1,   1,   1
    };

    // Quantize to scrambled BISE 0..47 first, then check blue-contraction on unquantized values.
    uint32_t q[8];
    q[0] = astc_q47[r0];   q[1] = astc_q47[r1];
    q[2] = astc_q47[g0];   q[3] = astc_q47[g1];
    q[4] = astc_q47[b0];   q[5] = astc_q47[b1];
    q[6] = astc_q47[amin]; q[7] = astc_q47[amax];

    int swapped = 0;
    if ((uint32_t)astc_unq47[q[1]] + astc_unq47[q[3]] + astc_unq47[q[5]] <
        (uint32_t)astc_unq47[q[0]] + astc_unq47[q[2]] + astc_unq47[q[4]]) {
        uint32_t t;
        t = q[0]; q[0] = q[1]; q[1] = t;
        t = q[2]; q[2] = q[3]; q[3] = t;
        t = q[4]; q[4] = q[5]; q[5] = t;
        swapped = 1;
    }

    uint32_t T0 = vk_astc_pack_5trits(q[0] >> 4, q[1] >> 4, q[2] >> 4, q[3] >> 4, q[4] >> 4);
    uint32_t T1 = vk_astc_pack_5trits(q[5] >> 4, q[6] >> 4, q[7] >> 4, 0u, 0u);

    // Pack 45-bit BISE endpoint stream (28 bits for q[0..4] + 17 bits for q[5..7]) into ep (bits 0..44)
    uint64_t ep = 0;
    ep |= (uint64_t)(q[0] & 15u) << 0;
    ep |= (uint64_t)(T0 & 3u) << 4;
    ep |= (uint64_t)(q[1] & 15u) << 6;
    ep |= (uint64_t)((T0 >> 2) & 3u) << 10;
    ep |= (uint64_t)(q[2] & 15u) << 12;
    ep |= (uint64_t)((T0 >> 4) & 1u) << 16;
    ep |= (uint64_t)(q[3] & 15u) << 17;
    ep |= (uint64_t)((T0 >> 5) & 3u) << 21;
    ep |= (uint64_t)(q[4] & 15u) << 23;
    ep |= (uint64_t)((T0 >> 7) & 1u) << 27;
    // Second trit block (3 values: 17 bits at 28..44)
    ep |= (uint64_t)(q[5] & 15u) << 28;
    ep |= (uint64_t)(T1 & 3u) << 32;
    ep |= (uint64_t)(q[6] & 15u) << 34;
    ep |= (uint64_t)((T1 >> 2) & 3u) << 38;
    ep |= (uint64_t)(q[7] & 15u) << 40;
    ep |= (uint64_t)((T1 >> 4) & 1u) << 44;

    // Header (0..16): mode 0x442 | (CEM 12 << 13) = 0x18442; endpoints (17..61); CCS=3 (62..63)
    uint64_t lo = 0x18442ull | (ep << 17) | (3ull << 62);

    static const uint32_t lut4_norm[4] = {0u, 3u, 1u, 2u};
    static const uint32_t lut4_swap[4] = {3u, 0u, 2u, 1u};
    const uint32_t *lut = swapped ? lut4_swap : lut4_norm;
    uint32_t arange = amax - amin;
    uint32_t ahalf = arange >> 1;
    uint64_t w64 = 0;
    for (int i = 0; i < 16; i++) {
        uint64_t wr = lut[(idx >> (2 * i)) & 3u];
        uint64_t wa = ((aval[i] - amin) * 3u + ahalf) / arange;
        if (wa > 3u) wa = 3u;
        w64 |= (wr | (wa << 2)) << (4 * i);
    }
    uint64_t hi = vk_bitrev64(w64);

    memcpy(dst, &lo, 8);
    memcpy(dst + 8, &hi, 8);
}

// Direct BC4 -> ETC2 EAC_R11 (UNORM or SNORM), 8 bytes -> 8 bytes.
static inline void vk_bc4_block_to_eac_r11(int is_signed, const uint8_t src[8], uint8_t dst[8]) {
    int32_t pal[8];
    if (is_signed) {
        int32_t a0 = (int8_t)src[0], a1 = (int8_t)src[1];
        if (a0 == -128) a0 = -127;
        if (a1 == -128) a1 = -127;
        pal[0] = a0; pal[1] = a1;
        if (a0 > a1) {
            pal[2] = (6 * a0 + 1 * a1) / 7;
            pal[3] = (5 * a0 + 2 * a1) / 7;
            pal[4] = (4 * a0 + 3 * a1) / 7;
            pal[5] = (3 * a0 + 4 * a1) / 7;
            pal[6] = (2 * a0 + 5 * a1) / 7;
            pal[7] = (1 * a0 + 6 * a1) / 7;
        } else {
            pal[2] = (4 * a0 + 1 * a1) / 5;
            pal[3] = (3 * a0 + 2 * a1) / 5;
            pal[4] = (2 * a0 + 3 * a1) / 5;
            pal[5] = (1 * a0 + 4 * a1) / 5;
            pal[6] = -127;
            pal[7] = 127;
        }
    } else {
        int32_t a0 = src[0], a1 = src[1];
        pal[0] = a0; pal[1] = a1;
        if (a0 > a1) {
            pal[2] = (6 * a0 + 1 * a1 + 3) / 7;
            pal[3] = (5 * a0 + 2 * a1 + 3) / 7;
            pal[4] = (4 * a0 + 3 * a1 + 3) / 7;
            pal[5] = (3 * a0 + 4 * a1 + 3) / 7;
            pal[6] = (2 * a0 + 5 * a1 + 3) / 7;
            pal[7] = (1 * a0 + 6 * a1 + 3) / 7;
        } else {
            pal[2] = (4 * a0 + 1 * a1 + 2) / 5;
            pal[3] = (3 * a0 + 2 * a1 + 2) / 5;
            pal[4] = (2 * a0 + 3 * a1 + 2) / 5;
            pal[5] = (1 * a0 + 4 * a1 + 2) / 5;
            pal[6] = 0;
            pal[7] = 255;
        }
    }

    uint64_t bbits = 0;
    memcpy(&bbits, src + 2, 6);
    int32_t lo = 256, hi = -256;
    uint8_t idx16[16];
    for (int i = 0; i < 16; i++) {
        uint8_t k = (uint8_t)((bbits >> (3 * i)) & 7u);
        idx16[i] = k;
        int32_t v = pal[k];
        if (v < lo) lo = v;
        if (v > hi) hi = v;
    }

    uint64_t word = 0;
    if (lo == hi) {
        // Constant block: table 13 has modifier 0 at index 4, mult=0 -> exact base codeword.
        uint8_t base = is_signed ? (uint8_t)(int8_t)lo : (uint8_t)lo;
        word = ((uint64_t)base << 56) | (13ull << 48) | 0x924924924924ull; // 16 x (4 = 0b100)
    } else {
        // Evaluate 3 complementary EAC modifier tables (tab13: fine step-1 with exact 0 for smooth normal maps;
        // tab15: near-uniform span 17; tab1: wide span 25 for full 0..255) and pick lowest L1 error on the block.
        static const int8_t tabs[3][8] = {
            {-1, -2, -3, -10, 0, 1, 2, 9},      // table 13: exact 0 and +-1..3 for smooth gradients/normals
            {-3, -5, -7, -9,  2, 4, 6, 8},      // table 15: uniform mid-range
            {-3, -7, -10, -13, 2, 6, 9, 12},    // table 1: full dynamic range
        };
        static const uint8_t tab_ids[3] = {13u, 15u, 1u};
        static const int32_t tab_spans[3] = {6, 17, 25};
        static const int32_t tab_bias[3] = {0, 1, 1};
        int32_t bmin = is_signed ? -127 : 0, bmax = is_signed ? 127 : 255;
        int32_t range = hi - lo;

        // Histogram of the 8 BC4 palette indices in this 4x4 block (weights each palette entry by pixel count).
        uint8_t cnt[8] = {0};
        for (int i = 0; i < 16; i++) cnt[idx16[i]]++;

        int32_t best_err = 0x7fffffff;
        int32_t best_base = lo, best_mult = 1;
        uint32_t best_tid = 15u;
        uint8_t best_lut[8] = {0};

        for (int ti = 0; ti < 3; ti++) {
            const int8_t *tab = tabs[ti];
            int32_t span = tab_spans[ti];
            int32_t m0 = (range + (span >> 1)) / span;
            if (m0 < 1) m0 = 1;
            if (m0 > 15) m0 = 15;
            // Try m0 (and for tab13 also m=1 when range <= 20 so smooth normals hit exact +-1..3 & +-10)
            int32_t m_cands[2] = {m0, (ti == 0 && m0 > 1 && range <= 20) ? 1 : 0};
            for (int mi = 0; mi < 2; mi++) {
                int32_t mult = m_cands[mi];
                if (!mult) continue;
                int32_t base_i = (lo + hi + tab_bias[ti] * mult) >> 1;
                if (base_i < bmin) base_i = bmin;
                if (base_i > bmax) base_i = bmax;

                int16_t cand[8];
                for (int j = 0; j < 8; j++) {
                    int32_t c = base_i + (int32_t)tab[j] * mult;
                    if (c < bmin) c = bmin;
                    if (c > bmax) c = bmax;
                    cand[j] = (int16_t)c;
                }
#if defined(__ARM_NEON) || defined(__aarch64__)
                int16x8_t vcand = vld1q_s16(cand);
                static const uint16_t idx_lanes[8] = {0, 1, 2, 3, 4, 5, 6, 7};
                uint16x8_t vidx = vld1q_u16(idx_lanes);
#endif
                int32_t err = 0;
                uint8_t lut[8];
                for (int k = 0; k < 8; k++) {
                    if (!cnt[k]) { lut[k] = 0; continue; }
#if defined(__ARM_NEON) || defined(__aarch64__)
                    uint16x8_t vd = vreinterpretq_u16_s16(vabdq_s16(vdupq_n_s16((int16_t)pal[k]), vcand));
                    // Pack (distance << 3) | lane_idx so vminvq_u16 finds min distance AND lowest tie-breaking index in 1 op!
                    uint16_t best_packed = vminvq_u16(vorrq_u16(vshlq_n_u16(vd, 3), vidx));
                    lut[k] = (uint8_t)(best_packed & 7u);
                    err += (int32_t)(best_packed >> 3) * (int32_t)cnt[k];
#else
                    int32_t target = pal[k], bd = 10000;
                    uint8_t bj = 0;
                    for (int j = 0; j < 8; j++) {
                        int32_t d = target - (int32_t)cand[j];
                        if (d < 0) d = -d;
                        if (d < bd) { bd = d; bj = (uint8_t)j; }
                    }
                    lut[k] = bj;
                    err += bd * (int32_t)cnt[k];
#endif
                }
                if (err < best_err) {
                    best_err = err; best_base = base_i; best_mult = mult; best_tid = tab_ids[ti];
                    memcpy(best_lut, lut, 8);
                    if (err == 0) goto eac_done;
                }
            }
        }
    eac_done:;
        uint8_t base = is_signed ? (uint8_t)(int8_t)best_base : (uint8_t)best_base;
        word = ((uint64_t)base << 56) | ((uint64_t)best_mult << 52) | ((uint64_t)best_tid << 48);
        // EAC pixels are column-major (x*4 + y), MSB-first in bits 47..0.
        for (int y = 0; y < 4; y++) {
            for (int x = 0; x < 4; x++) {
                uint64_t ei = best_lut[idx16[y * 4 + x]];
                word |= ei << (45 - 3 * (x * 4 + y));
            }
        }
    }
    uint64_t be = __builtin_bswap64(word);
    memcpy(dst, &be, 8);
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

static inline void vk_bc3_to_astc4x4_slices(const uint8_t *src, size_t pitch, size_t slice,
                                            uint32_t w, uint32_t h, uint32_t z, uint8_t *dst) {
    uint32_t bx = (w + 3u) / 4u, by = (h + 3u) / 4u;
    size_t dst_row = (size_t)bx * 16u;
    for (uint32_t s = 0; s < z; s++) {
        const uint8_t *sp = src + (size_t)s * slice;
        for (uint32_t y = 0; y < by; y++) {
            const uint8_t *sr = sp + (size_t)y * pitch;
            uint8_t *dr = dst + ((size_t)s * by + y) * dst_row;
            for (uint32_t x = 0; x < bx; x++)
                vk_bc3_block_to_astc4x4(sr + (size_t)x * 16u, dr + (size_t)x * 16u);
        }
    }
}

static inline void vk_bc4_to_eac_slices(int is_signed, const uint8_t *src, size_t pitch, size_t slice,
                                        uint32_t w, uint32_t h, uint32_t z, uint8_t *dst) {
    uint32_t bx = (w + 3u) / 4u, by = (h + 3u) / 4u;
    size_t dst_row = (size_t)bx * 8u;
    for (uint32_t s = 0; s < z; s++) {
        const uint8_t *sp = src + (size_t)s * slice;
        for (uint32_t y = 0; y < by; y++) {
            const uint8_t *sr = sp + (size_t)y * pitch;
            uint8_t *dr = dst + ((size_t)s * by + y) * dst_row;
            for (uint32_t x = 0; x < bx; x++)
                vk_bc4_block_to_eac_r11(is_signed, sr + (size_t)x * 8u, dr + (size_t)x * 8u);
        }
    }
}

static inline void vk_bc5_to_eac_slices(int is_signed, const uint8_t *src, size_t pitch, size_t slice,
                                        uint32_t w, uint32_t h, uint32_t z, uint8_t *dst) {
    uint32_t bx = (w + 3u) / 4u, by = (h + 3u) / 4u;
    size_t dst_row = (size_t)bx * 16u;
    for (uint32_t s = 0; s < z; s++) {
        const uint8_t *sp = src + (size_t)s * slice;
        for (uint32_t y = 0; y < by; y++) {
            const uint8_t *sr = sp + (size_t)y * pitch;
            uint8_t *dr = dst + ((size_t)s * by + y) * dst_row;
            for (uint32_t x = 0; x < bx; x++) {
                const uint8_t *sb = sr + (size_t)x * 16u;
                uint8_t *db = dr + (size_t)x * 16u;
                vk_bc4_block_to_eac_r11(is_signed, sb, db);
                vk_bc4_block_to_eac_r11(is_signed, sb + 8, db + 8);
            }
        }
    }
}

// Unified dispatch for hw_bc: 1=BC1_RGB->ASTC, 2=BC1_RGBA->ASTC, 3=BC3->ASTC, 4=BC4_U->EAC, 5=BC4_S->EAC, 6=BC5_U->EAC, 7=BC5_S->EAC
static inline size_t vk_hw_bc_dst_bpb(uint8_t hw_bc) {
    return (hw_bc == 4u || hw_bc == 5u) ? 8u : 16u;
}
typedef struct {
    uint8_t hw_bc;
    uint32_t bx, by, s;
    const uint8_t *sp;
    uint8_t *dp;
    size_t pitch, dst_row;
} vk_hw_bc_job_t;
static inline void vk_hw_bc_run_rows(uint32_t y0, uint32_t y1, void *ctx) {
    const vk_hw_bc_job_t *j = (const vk_hw_bc_job_t *)ctx;
    uint32_t bx = j->bx;
    for (uint32_t y = y0; y < y1; y++) {
        const uint8_t *sr = j->sp + (size_t)y * j->pitch;
        uint8_t *dr = j->dp + (size_t)y * j->dst_row;
        switch (j->hw_bc) {
        case 1: for (uint32_t x = 0; x < bx; x++) vk_bc1_block_to_astc4x4(0, sr + (size_t)x * 8u, dr + (size_t)x * 16u); break;
        case 2: for (uint32_t x = 0; x < bx; x++) vk_bc1_block_to_astc4x4(1, sr + (size_t)x * 8u, dr + (size_t)x * 16u); break;
        case 3: for (uint32_t x = 0; x < bx; x++) vk_bc3_block_to_astc4x4(sr + (size_t)x * 16u, dr + (size_t)x * 16u); break;
        case 4: for (uint32_t x = 0; x < bx; x++) vk_bc4_block_to_eac_r11(0, sr + (size_t)x * 8u, dr + (size_t)x * 8u); break;
        case 5: for (uint32_t x = 0; x < bx; x++) vk_bc4_block_to_eac_r11(1, sr + (size_t)x * 8u, dr + (size_t)x * 8u); break;
        case 6: for (uint32_t x = 0; x < bx; x++) { const uint8_t *sb = sr + (size_t)x * 16u; uint8_t *db = dr + (size_t)x * 16u; vk_bc4_block_to_eac_r11(0, sb, db); vk_bc4_block_to_eac_r11(0, sb + 8, db + 8); } break;
        case 7: for (uint32_t x = 0; x < bx; x++) { const uint8_t *sb = sr + (size_t)x * 16u; uint8_t *db = dr + (size_t)x * 16u; vk_bc4_block_to_eac_r11(1, sb, db); vk_bc4_block_to_eac_r11(1, sb + 8, db + 8); } break;
        }
    }
}
static inline void vk_hw_bc_transcode(uint8_t hw_bc, const uint8_t *src, size_t pitch, size_t slice,
                                      uint32_t w, uint32_t h, uint32_t z, uint8_t *dst) {
    extern __attribute__((weak)) void nvn_bc_parallel_for(uint32_t ny, void (*fn)(uint32_t, uint32_t, void *), void *ctx);
    uint32_t bx = (w + 3u) / 4u, by = (h + 3u) / 4u;
    size_t dst_row = (size_t)bx * vk_hw_bc_dst_bpb(hw_bc);
    int use_mt = nvn_bc_parallel_for && (size_t)bx * by >= 4096u && by >= 8u;
    for (uint32_t s = 0; s < z; s++) {
        vk_hw_bc_job_t job = {hw_bc, bx, by, s, src + (size_t)s * slice, dst + (size_t)s * by * dst_row, pitch, dst_row};
        if (use_mt) nvn_bc_parallel_for(by, vk_hw_bc_run_rows, &job);
        else vk_hw_bc_run_rows(0, by, &job);
    }
}
