//     (x%64/32)·256 + (y%8/2)·64 + (x%32/16)·32 + (y%2)·16 + x%16
// Tegra X1 block-linear layout (public descriptions: deko3d / Ryujinx BlockLinearLayout):
//   GOB = 64 bytes × 8 rows = 512 bytes; offset of (x byte, y row) within a GOB =
//     (x%64/32)·256 + (y%8/2)·64 + (x%32/16)·32 + (y%2)·16 + x%16
//   block = 1 GOB wide × 2^tileH GOBs high × 2^tileD GOBs deep, ordered y first then z within a block; blocks fill the level in x → y → z row-major order.
// Level / layer start offsets and the actual block height and block depth of this level come from nvn_tex.c; here we only do intra-level addressing and copying.
#include "nvn_deswizzle.h"
#include <string.h>
#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

static uint32_t gob_off(uint32_t x, uint32_t y) {
    return (x % 64 / 32) * 256 + (y % 8 / 2) * 64 + (x % 32 / 16) * 32 + (y % 2) * 16 + x % 16;
}

uint64_t nvn_bl_offset(uint32_t x, uint32_t y, uint32_t z, uint32_t row_bytes, uint32_t rows, unsigned th, unsigned td) {
    uint32_t bh = 1u << th, bd = 1u << td;
    uint64_t gobs_x = (row_bytes + 63) / 64, blocks_y = (rows + 8 * bh - 1) / (8 * bh);
    uint64_t block = 512ull * bh * bd;                                  // bytes in one block
    return (z / bd) * gobs_x * blocks_y * block                        // which block layer (along depth)
         + (y / (8 * bh)) * gobs_x * block                             // which block row
         + (x / 64) * block                                            // which block column
         + ((z % bd) * bh + (y % (8 * bh)) / 8) * 512ull               // which GOB within the block
         + gob_off(x, y);
}

static uint32_t mip(uint32_t s, unsigned l) { s >>= l; return s ? s : 1; }

// Geometry of this level: width-in-blocks byte count, block row count, slice count, and where this level and layer starts in storage; returns -1 for unsupported textures
int nvn_deswizzle_geom(const nvn_texdesc *d, unsigned level, unsigned layer,
                       uint32_t *row_bytes, uint32_t *rows, uint32_t *slices, uint64_t *base, unsigned *th, unsigned *td, uint32_t *bpb) {
    if (d->target == 5 || d->target == 6 || d->target == 10 || (d->flags & 0x10) || d->samples > 1) return -1;   // MS / BUFFER / LINEAR
    int bw, bh; *bpb = (uint32_t)nvn_fmt_bpb(d->format, &bw, &bh);
    if (!*bpb || level >= (d->levels ? d->levels : 1)) return -1;
    nvn_texlayout L; nvn_tex_layout(d, &L);
    if (layer >= L.layers) return -1;
    int one_d = d->target == 0 || d->target == 3;
    uint32_t w = mip(d->width, level), h = one_d ? 1 : mip(d->height, level);
    *slices = d->target == 2 ? mip(d->depth ? d->depth : 1, level) : 1;
    *row_bytes = (w + bw - 1) / bw * *bpb; *rows = (h + bh - 1) / bh;
    *base = (uint64_t)layer * L.layer_size + nvn_tex_level_offset(d, level);
    nvn_tex_level_tiles(d, level, th, td);
    return 0;
}

static int move(const nvn_texdesc *d, unsigned level, unsigned layer, uint8_t *bl, uint8_t *lin, size_t pitch, int to_linear) {
    uint32_t row_bytes, rows, slices, bpb; uint64_t base; unsigned th, td;
    if (nvn_deswizzle_geom(d, level, layer, &row_bytes, &rows, &slices, &base, &th, &td, &bpb)) return -1;
    if (pitch < row_bytes) return -1;
    bl += base; uint32_t lb = nvn_tex_level_gobs(d, level) * 64;   // the row as laid out (padded in a sparse texture's tiled levels)
    if (lb < row_bytes) lb = row_bytes;
    uint32_t bh = 1u << th, bd = 1u << td;
    uint32_t bh8 = bh << 3, bh8_mask = bh8 - 1u, bd_mask = bd - 1u;
    uint64_t gobs_x = (lb + 63u) >> 6;
    uint64_t blocks_y = (rows + bh8 - 1u) / bh8;
    uint64_t block = 512ull * bh * bd;
    uint64_t row_block_stride = gobs_x * block;
    uint64_t slice_block_stride = blocks_y * row_block_stride;
    uint32_t full_gobs = row_bytes >> 6;
    uint32_t tail_x = full_gobs << 6;
    for (uint32_t z = 0; z < slices; z++) {
        uint64_t z_off = (uint64_t)(z >> td) * slice_block_stride + (uint64_t)(z & bd_mask) * bh * 512ull;
        for (uint32_t y = 0; y < rows; y++) {
            uint8_t *row = lin + ((size_t)z * rows + y) * pitch;
            uint32_t y_in_blk = y & bh8_mask;
            uint32_t y_in_gob = ((y & 7u) >> 1) * 64u + (y & 1u) * 16u;
            uint8_t *bl_row = bl + z_off + (uint64_t)(y >> (th + 3u)) * row_block_stride + (uint64_t)(y_in_blk >> 3) * 512ull + y_in_gob;
            if (to_linear) {
                for (uint32_t gx = 0; gx < full_gobs; gx++) {
                    uint8_t *p = bl_row + (uint64_t)gx * block;
                    uint8_t *dst = row + ((size_t)gx << 6);
#if defined(__ARM_NEON) || defined(__aarch64__)
                    uint8x16_t v0 = vld1q_u8(p + 0);
                    uint8x16_t v1 = vld1q_u8(p + 32);
                    uint8x16_t v2 = vld1q_u8(p + 256);
                    uint8x16_t v3 = vld1q_u8(p + 288);
                    vst1q_u8(dst + 0, v0);
                    vst1q_u8(dst + 16, v1);
                    vst1q_u8(dst + 32, v2);
                    vst1q_u8(dst + 48, v3);
#else
                    memcpy(dst + 0, p + 0, 16);
                    memcpy(dst + 16, p + 32, 16);
                    memcpy(dst + 32, p + 256, 16);
                    memcpy(dst + 48, p + 288, 16);
#endif
                }
            } else {
                for (uint32_t gx = 0; gx < full_gobs; gx++) {
                    uint8_t *p = bl_row + (uint64_t)gx * block;
                    const uint8_t *src = row + ((size_t)gx << 6);
#if defined(__ARM_NEON) || defined(__aarch64__)
                    uint8x16_t v0 = vld1q_u8(src + 0);
                    uint8x16_t v1 = vld1q_u8(src + 16);
                    uint8x16_t v2 = vld1q_u8(src + 32);
                    uint8x16_t v3 = vld1q_u8(src + 48);
                    vst1q_u8(p + 0, v0);
                    vst1q_u8(p + 32, v1);
                    vst1q_u8(p + 256, v2);
                    vst1q_u8(p + 288, v3);
#else
                    memcpy(p + 0, src + 0, 16);
                    memcpy(p + 32, src + 16, 16);
                    memcpy(p + 256, src + 32, 16);
                    memcpy(p + 288, src + 48, 16);
#endif
                }
            }
            for (uint32_t x = tail_x; x < row_bytes; x += 16) {
                uint32_t n = row_bytes - x < 16 ? row_bytes - x : 16;
                uint8_t *p = bl_row + (uint64_t)(x >> 6) * block + ((x & 32u) ? 256u : 0u) + ((x & 16u) ? 32u : 0u);
                if (to_linear) memcpy(row + x, p, n); else memcpy(p, row + x, n);
            }
        }
    }
    return 0;
}

int nvn_deswizzle(const nvn_texdesc *d, unsigned level, unsigned layer, const void *src, void *dst, size_t dst_pitch) {
    return move(d, level, layer, (uint8_t *)src, (uint8_t *)dst, dst_pitch, 1);
}
int nvn_swizzle(const nvn_texdesc *d, unsigned level, unsigned layer, const void *src, size_t src_pitch, void *dst) {
    return move(d, level, layer, (uint8_t *)dst, (uint8_t *)src, src_pitch, 0);
}
