// Android port, Vulkan backend: formats, textures, views, samplers and the texture / sampler ID tables (see gfx_vk.h).
//   A texture object's image is found by its storage: textures over the same pool, offset and description share one image (as nvn_mtl.m's storage-sharing
//   table), which is how a render target and the texture a later pass samples it through meet. A packaged texture (packaged layout, CPU-written) is filled
//   from the guest's block-linear bytes (nvn_deswizzle on the CPU into scratch memory, copied in by the upload command buffer) and filled again when the
//   dirty-page tracker saw a write to its pages; any other texture is the GPU's (render targets, images), filled only by GPU work.
//   Version 1 keeps every image in VK_IMAGE_LAYOUT_GENERAL after its first use, ordered by whole-pipeline barriers.
#include "gfx_vk.h"
#include "nvn_tex.h"
#include "../gfx/tex/nvn_deswizzle.h"
#include "nvn_hmap.h"
#include <string.h>
#include <math.h>
#include <stdatomic.h>
#include <zlib.h>
#include <android/asset_manager.h>
#include "../gfx/tex/nvn_bc.h"

extern __attribute__((weak)) AAssetManager *dm_front_assets(void);
extern __attribute__((weak)) int dm_overlay_xbox_layout(void);
extern __attribute__((weak)) int dm_overlay_pad_style(void);

#define SHADOW_BTNIMG_BYTES 491520u
#define SONIC_BTNIMG_BYTES  774144u
#define SONIC_PLT_BAND_BYTES 258048u
#define SONIC_PLT_PITCH     5376u
static _Atomic uint32_t g_pad_btnimg_gen = 1;
static pthread_mutex_t g_btnimg_mu = PTHREAD_MUTEX_INITIALIZER;
static uint8_t *g_shadow_btnimg_orig;
static uint8_t *g_sonic_pltf1_orig;
static uint8_t *g_sonic_pltf1_ps;
static uint8_t *g_sonic_pltf2_orig;
static uint8_t *g_sonic_pltf2_xbox;
static uint8_t *g_sonic_pltf2_ps;
static uint8_t *g_sonic_xbox_rows;
static uint8_t *g_sonic_ps_rows;

void vk_tex_pad_layout_changed(void) { atomic_fetch_add(&g_pad_btnimg_gen, 1); }

static uint64_t btnimg_fnv1a64(const uint8_t *p, size_t n) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < n; i++) {
        h ^= p[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

static const uint8_t *btnimg_asset_bc7(const char *asset_name, size_t expected_bytes, uint8_t **cache_slot, int *tried_slot) {
    static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_lock(&mu);
    if (!*tried_slot) {
        *tried_slot = 1;
        AAssetManager *am = dm_front_assets ? dm_front_assets() : NULL;
        AAsset *a = am ? AAssetManager_open(am, asset_name, AASSET_MODE_BUFFER) : NULL;
        if (a) {
            off_t clen = AAsset_getLength(a);
            const void *cbuf = AAsset_getBuffer(a);
            if (clen > 0 && cbuf) {
                uint8_t *raw = malloc(expected_bytes);
                uLongf dst_len = (uLongf)expected_bytes;
                if (raw && uncompress(raw, &dst_len, (const Bytef *)cbuf, (uLong)clen) == Z_OK && dst_len == expected_bytes) {
                    *cache_slot = raw;
                    VKLOG("[input] loaded button atlas asset %s (%lu -> %lu bytes BC7)", asset_name, (unsigned long)clen, (unsigned long)dst_len);
                } else {
                    free(raw);
                    VKLOG("[input] failed to decompress %s (len=%ld)", asset_name, (long)clen);
                }
            }
            AAsset_close(a);
        }
    }
    const uint8_t *ret = *cache_slot;
    pthread_mutex_unlock(&mu);
    return ret;
}
static const uint8_t *shadow_xbox_btnimg_bc7(void) {
    static uint8_t *cached = NULL; static int tried = 0;
    return btnimg_asset_bc7("overlay/shadow_xbox_btnimg.bc7.z", SHADOW_BTNIMG_BYTES, &cached, &tried);
}
static const uint8_t *shadow_ps_btnimg_bc7(void) {
    static uint8_t *cached = NULL; static int tried = 0;
    return btnimg_asset_bc7("overlay/shadow_ps_btnimg.bc7.z", SHADOW_BTNIMG_BYTES, &cached, &tried);
}
static const uint8_t *sonic_ps_band_bc7(void) {
    static uint8_t *cached = NULL; static int tried = 0;
    return btnimg_asset_bc7("overlay/sonic_ps_band.bc7.z", SONIC_PLT_BAND_BYTES, &cached, &tried);
}

static int is_shadow_btnimg_candidate(const tex_t *t, const vkimg_t *im) {
    return im->orig_levels == 1 && im->layers == 1 &&
           (t->d.format == 0x4d || t->d.format == 0x4e) &&
           ((t->d.width == 768 && t->d.height == 640) || (t->d.width == 1344 && t->d.height == 576));
}

// Swap pairs of 96x96 cells (24x24 BC7 blocks = 384 bytes/row across 24 block rows) in-place.
static void sonic_swap_face_cells(uint8_t *band_top_row, unsigned c0, unsigned c1) {
    const size_t cell_row_bytes = 24u * 16u;
    uint8_t tmp[24u * 16u];
    for (unsigned br = 0; br < 24u; br++) {
        uint8_t *row = band_top_row + (size_t)br * SONIC_PLT_PITCH;
        uint8_t *p0 = row + (size_t)c0 * cell_row_bytes;
        uint8_t *p1 = row + (size_t)c1 * cell_row_bytes;
        memcpy(tmp, p0, cell_row_bytes);
        memcpy(p0, p1, cell_row_bytes);
        memcpy(p1, tmp, cell_row_bytes);
    }
}

// g_btnimg_mu held.
static void sonic_build_pltf2_variants_locked(void) {
    if (!g_sonic_pltf2_orig) return;
    if (!g_sonic_pltf2_xbox && g_sonic_xbox_rows) {
        uint8_t *xb = malloc(SONIC_BTNIMG_BYTES);
        if (xb) {
            memcpy(xb, g_sonic_pltf2_orig, SONIC_BTNIMG_BYTES);
            memcpy(xb + 2u * SONIC_PLT_BAND_BYTES, g_sonic_xbox_rows, SONIC_PLT_BAND_BYTES);
            g_sonic_pltf2_xbox = xb;
        }
    }
    if (!g_sonic_pltf2_ps && g_sonic_ps_rows) {
        uint8_t *ps = malloc(SONIC_BTNIMG_BYTES);
        if (ps) {
            memcpy(ps, g_sonic_pltf2_orig, SONIC_BTNIMG_BYTES);
            memcpy(ps + 2u * SONIC_PLT_BAND_BYTES, g_sonic_ps_rows, SONIC_PLT_BAND_BYTES);
            g_sonic_pltf2_ps = ps;
        }
    }
}
static int current_pad_style(void) {
    if (dm_overlay_pad_style) return dm_overlay_pad_style();
    return (dm_overlay_xbox_layout && dm_overlay_xbox_layout()) ? 1 : 0;
}

static const uint8_t *btnimg_inspect_and_get(vkimg_t *im, const uint8_t *tight, uint32_t w, uint32_t h, size_t bytes, const char *via) {
    if (!im || !tight || im->orig_levels != 1 || im->layers != 1 || (im->nvn_format != 0x4d && im->nvn_format != 0x4e)) return NULL;
    int style = current_pad_style();

    if (w == 768 && h == 640 && bytes == SHADOW_BTNIMG_BYTES) {
        if (!im->is_shadow_btnimg) {
            if (btnimg_fnv1a64(tight, 4096) != 0x80d7b543a30c4741ULL) return NULL;
            if (btnimg_fnv1a64(tight, SHADOW_BTNIMG_BYTES) != 0x0f6651d8258f8a5bULL) return NULL;
            pthread_mutex_lock(&g_btnimg_mu);
            if (!g_shadow_btnimg_orig) {
                g_shadow_btnimg_orig = malloc(SHADOW_BTNIMG_BYTES);
                if (g_shadow_btnimg_orig) memcpy(g_shadow_btnimg_orig, tight, SHADOW_BTNIMG_BYTES);
            }
            pthread_mutex_unlock(&g_btnimg_mu);
            im->is_shadow_btnimg = 1;
            VKLOG("[input] matched Shadow button atlas via %s (%ux%u fmt %#x)", via, w, h, im->nvn_format);
        }
        im->btnimg_gen = atomic_load(&g_pad_btnimg_gen);
        return style == 2 ? shadow_ps_btnimg_bc7() : style == 1 ? shadow_xbox_btnimg_bc7() : NULL;
    }

    if (w == 1344 && h == 576 && bytes == SONIC_BTNIMG_BYTES) {
        uint64_t h4k = im->is_shadow_btnimg == 2 ? 0xbd01e817dfeb741fULL
                     : im->is_shadow_btnimg == 3 ? 0x5d5a2bb80ec406c1ULL
                     : btnimg_fnv1a64(tight, 4096);
        if (im->is_shadow_btnimg == 3 || h4k == 0x5d5a2bb80ec406c1ULL) {
            pthread_mutex_lock(&g_btnimg_mu);
            int need = !g_sonic_xbox_rows || !g_sonic_ps_rows || !g_sonic_pltf1_orig || !g_sonic_pltf1_ps;
            pthread_mutex_unlock(&g_btnimg_mu);
            if (need && (im->is_shadow_btnimg == 3 || btnimg_fnv1a64(tight, SONIC_BTNIMG_BYTES) == 0x72ac530b8aee55f4ULL)) {
                uint8_t *rows_xb = malloc(SONIC_PLT_BAND_BYTES);
                uint8_t *rows_ps = malloc(SONIC_PLT_BAND_BYTES);
                uint8_t *p1_orig = malloc(SONIC_BTNIMG_BYTES);
                uint8_t *p1_ps = malloc(SONIC_BTNIMG_BYTES);
                if (rows_xb && rows_ps && p1_orig && p1_ps) {
                    memcpy(rows_xb, tight + SONIC_PLT_BAND_BYTES, SONIC_PLT_BAND_BYTES);
                    sonic_swap_face_cells(rows_xb, 0, 1);
                    sonic_swap_face_cells(rows_xb, 2, 3);
                    const uint8_t *ps_band = sonic_ps_band_bc7();
                    memcpy(rows_ps, ps_band ? ps_band : tight, SONIC_PLT_BAND_BYTES);
                    sonic_swap_face_cells(rows_ps, 0, 1);
                    sonic_swap_face_cells(rows_ps, 2, 3);
                    memcpy(p1_orig, tight, SONIC_BTNIMG_BYTES);
                    memcpy(p1_ps, tight, SONIC_BTNIMG_BYTES);
                    memcpy(p1_ps + SONIC_PLT_BAND_BYTES, ps_band ? ps_band : tight, SONIC_PLT_BAND_BYTES);
                    int notify = 0;
                    pthread_mutex_lock(&g_btnimg_mu);
                    if (!g_sonic_xbox_rows) { g_sonic_xbox_rows = rows_xb; rows_xb = NULL; }
                    if (!g_sonic_ps_rows) { g_sonic_ps_rows = rows_ps; rows_ps = NULL; }
                    if (!g_sonic_pltf1_orig) { g_sonic_pltf1_orig = p1_orig; p1_orig = NULL; }
                    if (!g_sonic_pltf1_ps) { g_sonic_pltf1_ps = p1_ps; p1_ps = NULL; }
                    if (g_sonic_pltf2_orig) {
                        sonic_build_pltf2_variants_locked();
                        notify = (g_sonic_pltf2_xbox != NULL || g_sonic_pltf2_ps != NULL);
                    }
                    pthread_mutex_unlock(&g_btnimg_mu);
                    VKLOG("[input] cached Sonic Xbox/PlayStation button rows via %s", via);
                    if (notify) vk_tex_pad_layout_changed();
                }
                free(rows_xb); free(rows_ps); free(p1_orig); free(p1_ps);
            }
            if (!im->is_shadow_btnimg) {
                im->is_shadow_btnimg = 3;
                VKLOG("[input] matched Sonic PC/Console button atlas via %s (%ux%u fmt %#x)", via, w, h, im->nvn_format);
            }
            im->btnimg_gen = atomic_load(&g_pad_btnimg_gen);
            const uint8_t *ret = NULL;
            if (style == 2) {
                pthread_mutex_lock(&g_btnimg_mu);
                ret = g_sonic_pltf1_ps;
                pthread_mutex_unlock(&g_btnimg_mu);
            }
            return ret;
        }
        if (im->is_shadow_btnimg == 2 ||
            (!im->is_shadow_btnimg && h4k == 0xbd01e817dfeb741fULL && btnimg_fnv1a64(tight, SONIC_BTNIMG_BYTES) == 0xdddc63fc61f63beaULL)) {
            const uint8_t *ret = NULL;
            pthread_mutex_lock(&g_btnimg_mu);
            if (!g_sonic_pltf2_orig) {
                g_sonic_pltf2_orig = malloc(SONIC_BTNIMG_BYTES);
                if (g_sonic_pltf2_orig) memcpy(g_sonic_pltf2_orig, tight, SONIC_BTNIMG_BYTES);
            }
            sonic_build_pltf2_variants_locked();
            ret = style == 2 ? g_sonic_pltf2_ps : style == 1 ? g_sonic_pltf2_xbox : NULL;
            pthread_mutex_unlock(&g_btnimg_mu);
            if (!im->is_shadow_btnimg) {
                im->is_shadow_btnimg = 2;
                VKLOG("[input] matched Sonic Switch button atlas via %s (%ux%u fmt %#x)", via, w, h, im->nvn_format);
            }
            im->btnimg_gen = atomic_load(&g_pad_btnimg_gen);
            return ret;
        }
    }
    return NULL;
}

const uint8_t *vk_btnimg_copy_b2t(vkimg_t *im, const uint8_t *src, size_t row_stride, uint32_t w, uint32_t h,
                                  uint32_t mip, int32_t ox, int32_t oy, size_t *out_pitch, size_t *out_bytes) {
    if (!im || !src || mip != 0 || ox != 0 || oy != 0 || im->orig_levels != 1 || im->layers != 1 ||
        (im->nvn_format != 0x4d && im->nvn_format != 0x4e)) return NULL;
    size_t pitch = 0, bytes = 0; uint32_t rows = 0;
    if (w == 768 && h == 640) { pitch = 3072u; rows = 160u; bytes = SHADOW_BTNIMG_BYTES; }
    else if (w == 1344 && h == 576) { pitch = SONIC_PLT_PITCH; rows = 144u; bytes = SONIC_BTNIMG_BYTES; }
    else return NULL;
    if (row_stride && row_stride < pitch) return NULL;
    const uint8_t *ov = NULL;
    if (!row_stride || row_stride == pitch) {
        ov = btnimg_inspect_and_get(im, src, w, h, bytes, "copy_b2t");
    } else {
        uint8_t *tight = malloc(bytes);
        if (!tight) return NULL;
        for (uint32_t y = 0; y < rows; y++) memcpy(tight + (size_t)y * pitch, src + (size_t)y * row_stride, pitch);
        ov = btnimg_inspect_and_get(im, tight, w, h, bytes, "copy_b2t");
        free(tight);
    }
    if (ov) {
        if (out_pitch) *out_pitch = pitch;
        if (out_bytes) *out_bytes = bytes;
    }
    return ov;
}

static void maybe_swap_shadow_btnimg(vkimg_t *im, const tex_t *t, unsigned lv, unsigned ly, size_t slab, uint8_t *blocks) {
    if (lv != 0 || ly != 0 || !is_shadow_btnimg_candidate(t, im)) return;
    size_t want = (t->d.width == 768 && t->d.height == 640) ? SHADOW_BTNIMG_BYTES : SONIC_BTNIMG_BYTES;
    if (slab != want) return;
    const uint8_t *ov = btnimg_inspect_and_get(im, blocks, t->d.width, t->d.height, slab, "pkg_upload");
    if (ov) memcpy(blocks, ov, slab);
}

int nvn_dirty_since_span(const void *span, const void *addr, size_t len, uint64_t stamp);
const void *nvn_dirty_span(const void *addr, size_t len);
void nvn_dirty_protect(const void *addr, size_t len); void nvn_dirty_release(const void *addr, size_t len); uint64_t nvn_dirty_released(void); int nvn_dirty_runs(void);
uint64_t nvn_dirty_now(void);

// ---------------- formats ----------------
enum { K_NONE, K_FLOAT, K_INT, K_SINT };
typedef struct { VkFormat vk; uint8_t noalpha, rb, kind; } fent;
#define F(v) {v, 0, 0, K_FLOAT}
#define FX(v) {v, 1, 0, K_FLOAT}
#define U(v) {v, 0, 0, K_INT}
#define UX(v) {v, 1, 0, K_INT}
#define I(v) {v, 0, 0, K_SINT}
#define IX(v) {v, 1, 0, K_SINT}
static const fent FT[0x9D] = {
    [0x01] = F(VK_FORMAT_R8_UNORM), F(VK_FORMAT_R8_SNORM), U(VK_FORMAT_R8_UINT), I(VK_FORMAT_R8_SINT),
    [0x05] = F(VK_FORMAT_R16_SFLOAT), F(VK_FORMAT_R16_UNORM), F(VK_FORMAT_R16_SNORM), U(VK_FORMAT_R16_UINT), I(VK_FORMAT_R16_SINT),
    [0x0A] = F(VK_FORMAT_R32_SFLOAT), U(VK_FORMAT_R32_UINT), I(VK_FORMAT_R32_SINT),
    [0x0D] = F(VK_FORMAT_R8G8_UNORM), F(VK_FORMAT_R8G8_SNORM), U(VK_FORMAT_R8G8_UINT), I(VK_FORMAT_R8G8_SINT),
    [0x11] = F(VK_FORMAT_R16G16_SFLOAT), F(VK_FORMAT_R16G16_UNORM), F(VK_FORMAT_R16G16_SNORM), U(VK_FORMAT_R16G16_UINT), I(VK_FORMAT_R16G16_SINT),
    [0x16] = F(VK_FORMAT_R32G32_SFLOAT), U(VK_FORMAT_R32G32_UINT), I(VK_FORMAT_R32G32_SINT),
    // 0x19-0x24 three-component formats: not sampleable on mobile GPUs (vertex input only, see vk_vertex_format)
    [0x25] = F(VK_FORMAT_R8G8B8A8_UNORM), F(VK_FORMAT_R8G8B8A8_SNORM), U(VK_FORMAT_R8G8B8A8_UINT), I(VK_FORMAT_R8G8B8A8_SINT),
    [0x29] = F(VK_FORMAT_R16G16B16A16_SFLOAT), F(VK_FORMAT_R16G16B16A16_UNORM), F(VK_FORMAT_R16G16B16A16_SNORM), U(VK_FORMAT_R16G16B16A16_UINT), I(VK_FORMAT_R16G16B16A16_SINT),
    [0x2E] = F(VK_FORMAT_R32G32B32A32_SFLOAT), U(VK_FORMAT_R32G32B32A32_UINT), I(VK_FORMAT_R32G32B32A32_SINT),
    [0x31] = U(VK_FORMAT_S8_UINT), F(VK_FORMAT_D16_UNORM), F(VK_FORMAT_X8_D24_UNORM_PACK32), F(VK_FORMAT_D32_SFLOAT), F(VK_FORMAT_D24_UNORM_S8_UINT), F(VK_FORMAT_D32_SFLOAT_S8_UINT),
    [0x37] = FX(VK_FORMAT_R8G8B8A8_SRGB), F(VK_FORMAT_R8G8B8A8_SRGB),
    // NVN packed names run from low bits to high bits; Vulkan PACK16 names
    // run from high bits to low bits. RGB565 has R in bits 0..4, B in 11..15.
    [0x39] = F(VK_FORMAT_A4B4G4R4_UNORM_PACK16), FX(VK_FORMAT_A1B5G5R5_UNORM_PACK16_KHR), F(VK_FORMAT_A1B5G5R5_UNORM_PACK16_KHR), F(VK_FORMAT_B5G6R5_UNORM_PACK16),
    [0x3D] = F(VK_FORMAT_A2B10G10R10_UNORM_PACK32), U(VK_FORMAT_A2B10G10R10_UINT_PACK32), F(VK_FORMAT_B10G11R11_UFLOAT_PACK32), F(VK_FORMAT_E5B9G9R9_UFLOAT_PACK32),
    [0x41] = F(VK_FORMAT_BC1_RGB_UNORM_BLOCK), F(VK_FORMAT_BC1_RGBA_UNORM_BLOCK), F(VK_FORMAT_BC2_UNORM_BLOCK), F(VK_FORMAT_BC3_UNORM_BLOCK),
             F(VK_FORMAT_BC1_RGB_SRGB_BLOCK), F(VK_FORMAT_BC1_RGBA_SRGB_BLOCK), F(VK_FORMAT_BC2_SRGB_BLOCK), F(VK_FORMAT_BC3_SRGB_BLOCK),
    [0x49] = F(VK_FORMAT_BC4_UNORM_BLOCK), F(VK_FORMAT_BC4_SNORM_BLOCK), F(VK_FORMAT_BC5_UNORM_BLOCK), F(VK_FORMAT_BC5_SNORM_BLOCK),
             F(VK_FORMAT_BC7_UNORM_BLOCK), F(VK_FORMAT_BC7_SRGB_BLOCK), F(VK_FORMAT_BC6H_SFLOAT_BLOCK), F(VK_FORMAT_BC6H_UFLOAT_BLOCK),
    // *_UI2F / *_I2F: integer storage read as float without normalization = Vulkan's scaled formats
    [0x51] = F(VK_FORMAT_R8_USCALED), F(VK_FORMAT_R8_SSCALED), F(VK_FORMAT_R16_USCALED), F(VK_FORMAT_R16_SSCALED), U(VK_FORMAT_R32_UINT), I(VK_FORMAT_R32_SINT),
    [0x57] = F(VK_FORMAT_R8G8_USCALED), F(VK_FORMAT_R8G8_SSCALED), F(VK_FORMAT_R16G16_USCALED), F(VK_FORMAT_R16G16_SSCALED), U(VK_FORMAT_R32G32_UINT), I(VK_FORMAT_R32G32_SINT),
    [0x63] = F(VK_FORMAT_R8G8B8A8_USCALED), F(VK_FORMAT_R8G8B8A8_SSCALED), F(VK_FORMAT_R16G16B16A16_USCALED), F(VK_FORMAT_R16G16B16A16_SSCALED), U(VK_FORMAT_R32G32B32A32_UINT), I(VK_FORMAT_R32G32B32A32_SINT),
    [0x69] = F(VK_FORMAT_A2B10G10R10_SNORM_PACK32), I(VK_FORMAT_A2B10G10R10_SINT_PACK32), F(VK_FORMAT_A2B10G10R10_USCALED_PACK32), F(VK_FORMAT_A2B10G10R10_SSCALED_PACK32),
    [0x6D] = FX(VK_FORMAT_R8G8B8A8_UNORM), FX(VK_FORMAT_R8G8B8A8_SNORM), UX(VK_FORMAT_R8G8B8A8_UINT), IX(VK_FORMAT_R8G8B8A8_SINT),
    [0x71] = FX(VK_FORMAT_R16G16B16A16_SFLOAT), FX(VK_FORMAT_R16G16B16A16_UNORM), FX(VK_FORMAT_R16G16B16A16_SNORM), UX(VK_FORMAT_R16G16B16A16_UINT), IX(VK_FORMAT_R16G16B16A16_SINT),
    [0x76] = FX(VK_FORMAT_R32G32B32A32_SFLOAT), UX(VK_FORMAT_R32G32B32A32_UINT), IX(VK_FORMAT_R32G32B32A32_SINT),
    [0x95] = F(VK_FORMAT_R5G6B5_UNORM_PACK16), FX(VK_FORMAT_A1R5G5B5_UNORM_PACK16), F(VK_FORMAT_A1R5G5B5_UNORM_PACK16), F(VK_FORMAT_R5G5B5A1_UNORM_PACK16),
    [0x99] = FX(VK_FORMAT_B8G8R8A8_UNORM), F(VK_FORMAT_B8G8R8A8_UNORM), FX(VK_FORMAT_B8G8R8A8_SRGB), F(VK_FORMAT_B8G8R8A8_SRGB),
};
#include "gfx_vk_bc1_astc.h"
#include "bc7dec_comp.spv.h"
static struct { VkPipeline p; VkPipelineLayout pl; VkDescriptorSetLayout dl; VkBuffer out_buf; VkDeviceMemory out_mem; VkDeviceSize out_cap; int bad; } g_bc7;
static int gpu_bc7_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("DM_VK_GPU_BC7"); on = (e && *e) ? (atoi(e) != 0) : !V.has_bc; }
    return on;
}
static int gpu_bc7_init(VkDeviceSize need) {
    if (g_bc7.bad) return 0;
    if (!g_bc7.p) {
        void vk_dsl_register(VkDescriptorSetLayout l, const VkDescriptorSetLayoutBinding *b, uint32_t n);
        VkDescriptorSetLayoutBinding lb[2] = {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL}
        };
        VkDescriptorSetLayoutCreateInfo li = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL, 0, 2, lb};
        VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 20};
        VkShaderModuleCreateInfo mi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, sizeof bc7dec_comp_spv, bc7dec_comp_spv};
        VkShaderModule sm = VK_NULL_HANDLE;
        VkPipelineLayoutCreateInfo pli = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 1, &g_bc7.dl, 1, &pr};
        VkComputePipelineCreateInfo ci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, NULL, 0, {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_COMPUTE_BIT, VK_NULL_HANDLE, "main", NULL}};
        int ok = !vkCreateDescriptorSetLayout(V.dev, &li, NULL, &g_bc7.dl) &&
                 !vkCreateShaderModule(V.dev, &mi, NULL, &sm) &&
                 !vkCreatePipelineLayout(V.dev, &pli, NULL, &g_bc7.pl) &&
                 (ci.stage.module = sm, ci.layout = g_bc7.pl, !vkCreateComputePipelines(V.dev, V.pcache, 1, &ci, NULL, &g_bc7.p));
        if (sm) vkDestroyShaderModule(V.dev, sm, NULL);
        if (!ok) { g_bc7.p = VK_NULL_HANDLE; g_bc7.bad = 1; VKLOG("[vk] GPU BC7 compute pipeline init failed: falling back to CPU BC7 decode"); return 0; }
        vk_dsl_register(g_bc7.dl, lb, 2);
    }
    if (need > g_bc7.out_cap) {
        if (g_bc7.out_buf) vk_defer_free_buffer(g_bc7.out_buf, g_bc7.out_mem);
        g_bc7.out_buf = VK_NULL_HANDLE; g_bc7.out_mem = VK_NULL_HANDLE; g_bc7.out_cap = 0;
        VkDeviceSize sz = need < (4ull << 20) ? (4ull << 20) : ((need + 0xfffffull) & ~0xfffffull);
        VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_SHARING_MODE_EXCLUSIVE};
        if (vkCreateBuffer(V.dev, &bi, NULL, &g_bc7.out_buf)) return 0;
        VkMemoryRequirements rq; vkGetBufferMemoryRequirements(V.dev, g_bc7.out_buf, &rq);
        VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, rq.size, vk_mem_type(rq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0)};
        if (vkAllocateMemory(V.dev, &ai, NULL, &g_bc7.out_mem)) { vkDestroyBuffer(V.dev, g_bc7.out_buf, NULL); g_bc7.out_buf = VK_NULL_HANDLE; return 0; }
        vkBindBufferMemory(V.dev, g_bc7.out_buf, g_bc7.out_mem, 0);
        g_bc7.out_cap = sz;
    }
    return 1;
}
static int gpu_bc7_upload(VkCommandBuffer cb, vkimg_t *im, uint32_t lv, uint32_t ly,
                          uint32_t w, uint32_t h, uint32_t z, uint32_t bx, uint32_t by,
                          const uint8_t *blocks, size_t slab) {
    if (!gpu_bc7_on()) return 0;
    uint32_t n = bx * by * z;
    if (n < 256u) return 0;
    VkDeviceSize out_bytes = (VkDeviceSize)w * h * z * 4u;
    if (out_bytes > V.props.limits.maxStorageBufferRange || slab > V.props.limits.maxStorageBufferRange) return 0;
    VkDeviceSize al = V.props.limits.minStorageBufferOffsetAlignment > 16 ? V.props.limits.minStorageBufferOffsetAlignment : 16;
    if (!gpu_bc7_init(out_bytes)) return 0;
    VkBuffer sb; VkDeviceSize so;
    uint8_t *sp = vk_scratch(slab, al, &sb, &so);
    if (!sp) return 0;
    memcpy(sp, blocks, slab);
    VkDescriptorSet set = vk_alloc_set(g_bc7.dl);
    VkDescriptorBufferInfo bi[2] = {{sb, so, slab}, {g_bc7.out_buf, 0, out_bytes}};
    VkWriteDescriptorSet wr[2] = {
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, set, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi[0], NULL},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, set, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi[1], NULL}
    };
    vkUpdateDescriptorSets(V.dev, 2, wr, 0, NULL);
    uint32_t pc[5] = {bx, by, w, h, n};
    uint32_t groups = (n + 63u) / 64u, gx = groups < 65535u ? groups : 65535u, gy = (groups + gx - 1u) / gx;
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_bc7.p);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_bc7.pl, 0, 1, &set, 0, NULL);
    vkCmdPushConstants(cb, g_bc7.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, pc);
    vkCmdDispatch(cb, gx, gy, 1);
    VkMemoryBarrier mb0 = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb0, 0, NULL, 0, NULL);
    VkBufferImageCopy r = {0, 0, 0, {im->aspect & VK_IMAGE_ASPECT_COLOR_BIT ? VK_IMAGE_ASPECT_COLOR_BIT : VK_IMAGE_ASPECT_DEPTH_BIT, lv, ly, 1}, {0, 0, 0}, {w, h, z}};
    vkCmdCopyBufferToImage(cb, g_bc7.out_buf, im->img, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
    VkMemoryBarrier mb1 = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb1, 0, NULL, 0, NULL);
    static int logged; if (!logged++) VKLOG("GPU BC7 compute decoder active (first: %ux%ux%u)", w, h, z);
    return 1;
}
static vkfmt_t g_fmt[0x9D]; static uint8_t g_fmt_done[0x9D];
static int bc1_astc_on(void) {
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("DM_VK_BC1_ASTC");
        on = V.has_astc && !(e && !atoi(e));
    }
    return on;
}
static int bc3_astc_on(void) {
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("DM_VK_BC3_ASTC");
        on = V.has_astc && !(e && !atoi(e));
    }
    return on;
}
static int bc45_eac_on(void) {
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("DM_VK_BC45_EAC");
        on = V.has_etc2 && !(e && !atoi(e));
    }
    return on;
}
// BC decoded on the CPU: what each BC format decodes into (dec 1 BC1 RGB, 2 BC1, 3 BC2, 4 BC3, 5 / 6 BC4 unsigned / signed, 7 / 8 BC5, 9 / 10 BC6H unsigned / signed, 11 BC7)
static void bc_target(vkfmt_t *o) {
    int srgb = o->vk == VK_FORMAT_BC1_RGB_SRGB_BLOCK || o->vk == VK_FORMAT_BC1_RGBA_SRGB_BLOCK || o->vk == VK_FORMAT_BC2_SRGB_BLOCK || o->vk == VK_FORMAT_BC3_SRGB_BLOCK || o->vk == VK_FORMAT_BC7_SRGB_BLOCK;
    VkFormat rgba = srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;
    VkFormat astc = srgb ? VK_FORMAT_ASTC_4x4_SRGB_BLOCK : VK_FORMAT_ASTC_4x4_UNORM_BLOCK;
    switch (o->vk) {
    case VK_FORMAT_BC1_RGB_UNORM_BLOCK: case VK_FORMAT_BC1_RGB_SRGB_BLOCK:
        o->dec = 1;
        if (bc1_astc_on()) { o->vk = astc; o->dbpp = 0; o->hw_bc = 1; } else { o->vk = rgba; o->dbpp = 4; }
        break;
    case VK_FORMAT_BC1_RGBA_UNORM_BLOCK: case VK_FORMAT_BC1_RGBA_SRGB_BLOCK:
        o->dec = 2;
        if (bc1_astc_on()) { o->vk = astc; o->dbpp = 0; o->hw_bc = 2; } else { o->vk = rgba; o->dbpp = 4; }
        break;
    case VK_FORMAT_BC2_UNORM_BLOCK: case VK_FORMAT_BC2_SRGB_BLOCK: o->dec = 3; o->vk = rgba; o->dbpp = 4; break;
    case VK_FORMAT_BC3_UNORM_BLOCK: case VK_FORMAT_BC3_SRGB_BLOCK:
        o->dec = 4;
        if (bc3_astc_on()) { o->vk = astc; o->dbpp = 0; o->hw_bc = 3; } else { o->vk = rgba; o->dbpp = 4; }
        break;
    case VK_FORMAT_BC4_UNORM_BLOCK:
        o->dec = 5;
        if (bc45_eac_on()) { o->vk = VK_FORMAT_EAC_R11_UNORM_BLOCK; o->dbpp = 0; o->hw_bc = 4; } else { o->vk = VK_FORMAT_R8_UNORM; o->dbpp = 1; }
        break;
    case VK_FORMAT_BC4_SNORM_BLOCK:
        o->dec = 6;
        if (bc45_eac_on()) { o->vk = VK_FORMAT_EAC_R11_SNORM_BLOCK; o->dbpp = 0; o->hw_bc = 5; } else { o->vk = VK_FORMAT_R8_SNORM; o->dbpp = 1; }
        break;
    case VK_FORMAT_BC5_UNORM_BLOCK:
        o->dec = 7;
        if (bc45_eac_on()) { o->vk = VK_FORMAT_EAC_R11G11_UNORM_BLOCK; o->dbpp = 0; o->hw_bc = 6; } else { o->vk = VK_FORMAT_R8G8_UNORM; o->dbpp = 2; }
        break;
    case VK_FORMAT_BC5_SNORM_BLOCK:
        o->dec = 8;
        if (bc45_eac_on()) { o->vk = VK_FORMAT_EAC_R11G11_SNORM_BLOCK; o->dbpp = 0; o->hw_bc = 7; } else { o->vk = VK_FORMAT_R8G8_SNORM; o->dbpp = 2; }
        break;
    case VK_FORMAT_BC6H_UFLOAT_BLOCK: o->dec = 9; o->vk = VK_FORMAT_R16G16B16A16_SFLOAT; o->dbpp = 8; break;
    case VK_FORMAT_BC6H_SFLOAT_BLOCK: o->dec = 10; o->vk = VK_FORMAT_R16G16B16A16_SFLOAT; o->dbpp = 8; break;
    default: o->dec = 11; o->vk = rgba; o->dbpp = 4; break;   // BC7
    }
}
// Decodes BC blocks (rows of whole blocks pitch bytes apart, (h + 3) / 4 rows a slice, z slices) into w x h x z texels of f->vk, rows of w * f->dbpp bytes
static void bc_decode(const vkfmt_t *f, const uint8_t *src, size_t pitch, uint32_t w, uint32_t h, uint32_t z, uint8_t *dst) {
    // Retain the renderer's tight-output interface; the shared decoder also
    // accepts explicit row/slice pitches and buffer bounds for copy paths.
    static const uint8_t formats[] = {0, 0x41, 0x42, 0x43, 0x44, 0x49, 0x4a, 0x4b, 0x4c, 0x50, 0x4f, 0x4d};
    if (!w || !h || !z || !f->dbpp || h > UINT32_MAX - 3 || f->dec >= sizeof formats || !formats[f->dec])
        die("[vk] invalid CPU BC decode dimensions or format");
    size_t rows = (h + 3) / 4;
    if (pitch > SIZE_MAX / rows || pitch * rows > SIZE_MAX / z ||
        (size_t)w > SIZE_MAX / f->dbpp || (size_t)w * f->dbpp > SIZE_MAX / h ||
        (size_t)w * f->dbpp * h > SIZE_MAX / z) die("[vk] CPU BC decode size overflow");
    size_t row = (size_t)w * f->dbpp, slice = pitch * rows;
    if (nvn_bc_decode(formats[f->dec], w, h, z, src, slice * z, pitch, slice,
                      dst, row * h * z, row, row * h)) die("[vk] invalid CPU BC decode layout");
}
void vk_bc_decode(const vkfmt_t *f, const uint8_t *src, size_t pitch, uint32_t w, uint32_t h, uint32_t z, uint8_t *dst) { bc_decode(f, src, pitch, w, h, z, dst); }
static inline float bc_h2f(uint16_t h) {
    _Float16 v;
    memcpy(&v, &h, sizeof v);
    return (float)v;
}
static inline uint16_t bc_f2h(float v) {
    // Round to nearest even, including carries into the exponent at powers of two.
    _Float16 half = (_Float16)(!isfinite(v) ? 0.0f : v > 65504.f ? 65504.f : v < -65504.f ? -65504.f : v);
    uint16_t bits;
    memcpy(&bits, &half, sizeof bits);
    return bits;
}
// Work in linear light for sRGB colour channels. The narrowest sRGB step
// exceeds 1/4096, so each bin can cross at most one rounding boundary.
static pthread_once_t bc_srgb_once = PTHREAD_ONCE_INIT;
static float bc_linear[256], bc_threshold[256];
static uint8_t bc_encoded[4097];
static float bc_linearize(float v) {
    return v <= 0.04045f ? v / 12.92f : powf((v + 0.055f) / 1.055f, 2.4f);
}
static void bc_init_srgb(void) {
    for (unsigned i = 0; i < 256; i++) {
        bc_linear[i] = bc_linearize(i / 255.f);
        bc_threshold[i] = i == 255 ? 2.f : bc_linearize((i + 0.5f) / 255.f);
    }
    unsigned code = 0;
    for (unsigned i = 0; i <= 4096; i++) {
        while (i / 4096.f >= bc_threshold[code]) code++;
        bc_encoded[i] = (uint8_t)code;
    }
}
void vk_bc_downsample_2x(const vkfmt_t *f, const uint8_t *src, uint32_t sw, uint32_t sh, uint8_t *dst) {
    uint32_t dw = sw > 1 ? sw >> 1 : 1, dh = sh > 1 ? sh >> 1 : 1;
    uint32_t dbpp = f->dbpp;
    int srgb = dbpp == 4 && f->vk == VK_FORMAT_R8G8B8A8_SRGB;
    if (srgb) pthread_once(&bc_srgb_once, bc_init_srgb);
    for (uint32_t y = 0; y < dh; y++) {
        uint32_t y0 = y * 2u < sh ? y * 2u : sh - 1u;
        uint32_t y1 = y0 + 1u < sh ? y0 + 1u : y0;
        const uint8_t *r0 = src + (size_t)y0 * sw * dbpp;
        const uint8_t *r1 = src + (size_t)y1 * sw * dbpp;
        uint8_t *out = dst + (size_t)y * dw * dbpp;
        uint32_t x = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
        if (dbpp == 4 && !srgb && sw >= 8) {
            for (; x + 4 <= dw && (x + 4) * 2u <= sw; x += 4) {
                uint32x4x2_t a = vld2q_u32((const uint32_t *)(r0 + (size_t)x * 8u));
                uint32x4x2_t b = vld2q_u32((const uint32_t *)(r1 + (size_t)x * 8u));
                uint8x16_t a0 = vreinterpretq_u8_u32(a.val[0]), a1 = vreinterpretq_u8_u32(a.val[1]);
                uint8x16_t b0 = vreinterpretq_u8_u32(b.val[0]), b1 = vreinterpretq_u8_u32(b.val[1]);
                uint16x8_t lo = vaddq_u16(vaddl_u8(vget_low_u8(a0), vget_low_u8(a1)), vaddl_u8(vget_low_u8(b0), vget_low_u8(b1)));
                uint16x8_t hi = vaddq_u16(vaddl_u8(vget_high_u8(a0), vget_high_u8(a1)), vaddl_u8(vget_high_u8(b0), vget_high_u8(b1)));
                vst1q_u8(out + (size_t)x * 4u, vcombine_u8(vrshrn_n_u16(lo, 2), vrshrn_n_u16(hi, 2)));
            }
        }
#endif
        for (; x < dw; x++) {
            uint32_t x0 = x * 2u < sw ? x * 2u : sw - 1u;
            uint32_t x1 = x0 + 1u < sw ? x0 + 1u : x0;
            const uint8_t *p00 = r0 + (size_t)x0 * dbpp, *p10 = r0 + (size_t)x1 * dbpp;
            const uint8_t *p01 = r1 + (size_t)x0 * dbpp, *p11 = r1 + (size_t)x1 * dbpp;
            uint8_t *dp = out + (size_t)x * dbpp;
            if (dbpp == 8) {
                const uint16_t *h00 = (const uint16_t *)p00, *h10 = (const uint16_t *)p10;
                const uint16_t *h01 = (const uint16_t *)p01, *h11 = (const uint16_t *)p11;
                uint16_t *hd = (uint16_t *)dp;
                for (int c = 0; c < 4; c++) {
                    float avg = 0.25f * (bc_h2f(h00[c]) + bc_h2f(h10[c]) + bc_h2f(h01[c]) + bc_h2f(h11[c]));
                    hd[c] = bc_f2h(avg);
                }
            } else if (srgb) {
                for (unsigned c = 0; c < 3; c++) {
                    float avg = 0.25f * (bc_linear[p00[c]] + bc_linear[p10[c]] + bc_linear[p01[c]] + bc_linear[p11[c]]);
                    unsigned code = bc_encoded[(unsigned)(avg * 4096.f)];
                    dp[c] = (uint8_t)(code + (avg >= bc_threshold[code]));
                }
                dp[3] = (uint8_t)((p00[3] + p10[3] + p01[3] + p11[3] + 2u) >> 2);
            } else {
                for (uint32_t c = 0; c < dbpp; c++)
                    dp[c] = (uint8_t)(((uint32_t)p00[c] + p10[c] + p01[c] + p11[c] + 2u) >> 2);
            }
        }
    }
}
static int bc_cpu_half_on(void) {
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("DM_VK_BC_CPU_HALF");
        on = (e && *e) ? (atoi(e) != 0) : (vk_sys_ram_mb() <= 6656ull || vk_is_mali() || vk_is_adreno6xx());
    }
    return on;
}
static int bc_half_eligible(const tex_t *t, const vkfmt_t *f) {
    if (V.has_bc || !f || !f->dec || f->hw_bc || !bc_cpu_half_on()) return 0;
    const nvn_texdesc *d = &t->d;
    if (d->samples > 1 || d->target == NVN_TEXTURE_TARGET_BUFFER || d->target == NVN_TEXTURE_TARGET_3D) return 0;
    if (d->flags & (NVN_TEXTURE_FLAGS_LINEAR | NVN_TEXTURE_FLAGS_LINEAR_RENDER_TARGET | NVN_TEXTURE_FLAGS_IMAGE)) return 0;
    uint32_t min_dim = vk_sys_ram_mb() <= 4608ull ? 256u : 512u;
    if (d->width < 4 || d->height < 4 || (d->width < min_dim && d->height < min_dim)) return 0;
    return f->vk == VK_FORMAT_R8G8B8A8_UNORM || f->vk == VK_FORMAT_R8G8B8A8_SRGB ||
           f->vk == VK_FORMAT_R8_UNORM || f->vk == VK_FORMAT_R8G8_UNORM ||
           f->vk == VK_FORMAT_R16G16B16A16_SFLOAT;
}
// Each strip starts on a BC block row and a 2x2 filter boundary.
// An odd last row is discarded by the original floor-sized filter.
void vk_bc_decode_half(const vkfmt_t *f, const uint8_t *src, size_t pitch, uint32_t w, uint32_t h, uint8_t *tmp, uint8_t *dst) {
    size_t stride = (size_t)(w > 1 ? w >> 1 : 1) * f->dbpp;
    for (uint32_t y = 0; y < h; ) {
        uint32_t rows = h - y > VK_BC_STRIP_ROWS ? VK_BC_STRIP_ROWS : h - y;
        if (rows == 1 && y) break;
        bc_decode(f, src + (size_t)(y / 4) * pitch, pitch, w, rows, 1, tmp);
        vk_bc_downsample_2x(f, tmp, w, rows, dst + (y / 2) * stride);
        y += rows;
    }
}
static pthread_mutex_t g_fmt_mu = PTHREAD_MUTEX_INITIALIZER;
const vkfmt_t *vk_fmt(int f) {
    if (f <= 0 || f >= 0x9D) return NULL;
    if (__atomic_load_n(&g_fmt_done[f], __ATOMIC_ACQUIRE)) return g_fmt[f].kind ? &g_fmt[f] : NULL;   // made already: no lock (the replay looks formats up for every texture it binds)
    pthread_mutex_lock(&g_fmt_mu);
    if (!g_fmt_done[f]) {
        vkfmt_t *o = &g_fmt[f]; memset(o, 0, sizeof *o);
        fent e = FT[f];
        if (f >= 0x79 && f <= 0x94) { int k = (f - 0x79) % 14; e = (fent){(VkFormat)(VK_FORMAT_ASTC_4x4_UNORM_BLOCK + 2 * k + (f >= 0x87)), 0, 0, K_FLOAT}; }
        if (e.vk) {
            int bw, bh; o->bpb = (uint8_t)nvn_fmt_bpb(f, &bw, &bh); o->bw = (uint8_t)bw; o->bh = (uint8_t)bh;
            o->vk = e.vk;
            if (f == 0x33) {   // DEPTH24: X8_D24 where the device renders to it, else D32
                VkFormatProperties fp; vkGetPhysicalDeviceFormatProperties(V.pd, VK_FORMAT_X8_D24_UNORM_PACK32, &fp);
                if (!(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT)) o->vk = VK_FORMAT_D32_SFLOAT;
            }
            if (f == 0x35) {   // DEPTH24_STENCIL8: D24_S8 where supported, else D32F_S8 (ARM Mali lacks D24S8)
                VkFormatProperties fp; vkGetPhysicalDeviceFormatProperties(V.pd, VK_FORMAT_D24_UNORM_S8_UINT, &fp);
                if (!(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT)) {
                    o->vk = VK_FORMAT_D32_SFLOAT_S8_UINT;
                    VKLOG("texture format %#x (D24S8): not supported as depth-stencil attachment on %s, using D32F_S8", f, V.props.deviceName);
                }
            }
            if (f == 0x31) {   // STENCIL8 alone: a combined format where the device has no S8 attachments
                VkFormatProperties fp; vkGetPhysicalDeviceFormatProperties(V.pd, VK_FORMAT_S8_UINT, &fp);
                if (!(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT)) {
                    VkFormatProperties fp2; vkGetPhysicalDeviceFormatProperties(V.pd, VK_FORMAT_D24_UNORM_S8_UINT, &fp2);
                    o->vk = (fp2.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) ? VK_FORMAT_D24_UNORM_S8_UINT : VK_FORMAT_D32_SFLOAT_S8_UINT;
                }
            }
            o->depth = f >= 0x32 && f <= 0x36; o->stencil = f == 0x31 || f == 0x35 || f == 0x36 || (f == 0x31);
            o->compressed = o->bw > 1 || o->bh > 1;
            o->is_int = e.kind == K_INT || e.kind == K_SINT; o->is_sint = e.kind == K_SINT; o->kind = 1;
            o->swz = (VkComponentMapping){VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY, e.noalpha ? VK_COMPONENT_SWIZZLE_ONE : VK_COMPONENT_SWIZZLE_IDENTITY};
            if (o->compressed && o->vk >= VK_FORMAT_BC1_RGB_UNORM_BLOCK && o->vk <= VK_FORMAT_BC7_SRGB_BLOCK && !V.has_bc) {
                // no BC on the device: transcode BC1/BC3 to ASTC 4x4 and BC4/BC5 to EAC where supported, else decode on the CPU
                VkFormat bc = o->vk; bc_target(o); o->compressed = o->hw_bc ? 1 : 0;
                const char *how = o->hw_bc >= 4 ? "transcoded to EAC" : o->hw_bc ? "transcoded to ASTC 4x4" : "decoded on the CPU";
                VKLOG("texture format %#x (VkFormat %d): the device has no BC textures, %s into VkFormat %d",
                      f, bc, how, o->vk);
            }
            if (o->vk >= VK_FORMAT_ASTC_4x4_UNORM_BLOCK && o->vk <= VK_FORMAT_ASTC_12x12_SRGB_BLOCK && !V.has_astc) {
                o->kind = 0;   // said once per format: these textures went missing with nothing in the log
                VKLOG("[RED] texture format %#x (VkFormat %d) needs ASTC (textureCompressionASTC_LDR), which the device lacks: textures in it are not drawn", f, o->vk);
            }
        }
        __atomic_store_n(&g_fmt_done[f], 1, __ATOMIC_RELEASE);   // published once complete
    }
    pthread_mutex_unlock(&g_fmt_mu);
    return g_fmt[f].kind ? &g_fmt[f] : NULL;
}
static VkImageAspectFlags aspect_of(const vkfmt_t *f) {
    if (f->vk == VK_FORMAT_S8_UINT) return VK_IMAGE_ASPECT_STENCIL_BIT;
    if (f->depth || f->stencil) return VK_IMAGE_ASPECT_DEPTH_BIT | (f->vk == VK_FORMAT_D24_UNORM_S8_UINT || f->vk == VK_FORMAT_D32_SFLOAT_S8_UINT ? VK_IMAGE_ASPECT_STENCIL_BIT : 0);
    return VK_IMAGE_ASPECT_COLOR_BIT;
}

// ---------------- images ----------------
static unsigned layers_of(const nvn_texdesc *d) { return d->target == 4 || d->target == 9 ? (d->depth ? d->depth : 1) : d->target == 8 ? 6 : d->target == 3 ? (d->height ? d->height : 1) : 1; }
static VkImageViewType vtype_of(int target) {
    switch (target) {
    case 0: return VK_IMAGE_VIEW_TYPE_1D; case 3: return VK_IMAGE_VIEW_TYPE_1D_ARRAY; case 2: return VK_IMAGE_VIEW_TYPE_3D;
    case 4: case 6: return VK_IMAGE_VIEW_TYPE_2D_ARRAY; case 8: return VK_IMAGE_VIEW_TYPE_CUBE; case 9: return VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
    default: return VK_IMAGE_VIEW_TYPE_2D;
    }
}
// storage key: textures with the same pool, offset and description share one image
// Keep a storage-capable linear allocation for each mutable-format family.
// X and A formats have identical storage; each descriptor retains its own
// sampled alpha mapping and linear/sRGB conversion in its image view.
static NVNformat texture_backing_format(NVNformat format) {
    switch (format) {
        case NVN_FORMAT_RGBX8: case NVN_FORMAT_RGBX8_SRGB: case NVN_FORMAT_RGBA8_SRGB:
            return NVN_FORMAT_RGBA8;
        case NVN_FORMAT_BGRX8: case NVN_FORMAT_BGRX8_SRGB: case NVN_FORMAT_BGRA8_SRGB:
            return NVN_FORMAT_BGRA8;
        default: return format;
    }
}
typedef struct { uint64_t pool; int64_t off; nvn_texdesc d; uint8_t family; } akey;
static nvn_hmap g_by_key = {.klen = sizeof(akey)};     // akey → vkimg_t*
static nvn_hmap g_by_serial = {.klen = sizeof(uint64_t)};  // serial → vkimg_t* (images with no storage key: no pool memory)
typedef struct { int64_t off, end; vkimg_t *im; } imgspan;
typedef struct { imgspan *v; akey *k; uint32_t n, cap; } imgpool;
static nvn_hmap g_pool_imgs = {.klen = sizeof(uint64_t)};
static void imgpool_add(vkimg_t *im, const akey *k) {
    imgpool *p = nvn_hm_get(&g_pool_imgs, &im->pool);
    if (!p) { if (!(p = calloc(1, sizeof *p))) abort(); nvn_hm_put(&g_pool_imgs, &im->pool, p); }
    if (p->n == p->cap) { p->cap = p->cap ? 2 * p->cap : 8; p->v = realloc(p->v, p->cap * sizeof *p->v); p->k = realloc(p->k, p->cap * sizeof *p->k); if (!p->v || !p->k) abort(); }
    p->v[p->n] = (imgspan){im->off, im->off + im->size, im}; memcpy(&p->k[p->n], k, sizeof *k); im->pix = ++p->n;
}
static void imgpool_del(vkimg_t *im) {
    imgpool *p = im->pix ? nvn_hm_get(&g_pool_imgs, &im->pool) : NULL; if (!p) return;
    uint32_t i = im->pix - 1, l = --p->n; im->pix = 0;
    if (i != l) { p->v[i] = p->v[l]; memcpy(&p->k[i], &p->k[l], sizeof(akey)); p->v[i].im->pix = i + 1; }
    if (!l) { nvn_hm_del(&g_pool_imgs, &im->pool); free(p->v); free(p->k); free(p); }
}
static pthread_mutex_t g_img_mu = PTHREAD_MUTEX_INITIALIZER;
// Each owning key remains unique. Exact descriptions win, including packaged/plain
// peers. A family admits a metadata peer only after that exact format has joined;
// metadata then closes membership, while existing aliases keep their shared data.
static unsigned texture_family_bit(NVNformat format) {
    switch (format) {
    case NVN_FORMAT_RGBA8: case NVN_FORMAT_BGRA8: return 1;
    case NVN_FORMAT_RGBA8_SRGB: case NVN_FORMAT_BGRA8_SRGB: return 2;
    case NVN_FORMAT_RGBX8: case NVN_FORMAT_BGRX8: return 4;
    case NVN_FORMAT_RGBX8_SRGB: case NVN_FORMAT_BGRX8_SRGB: return 8;
    default: return 0;
    }
}
// g_img_mu held. On a miss, k selects the sole owning key of the new image.
static vkimg_t *texture_storage_lookup(akey *k, const tex_t *t) {
    vkimg_t *im = nvn_hm_get(&g_by_key, k); if (im) return im;
    unsigned bit = texture_family_bit(t->d.format);
    if (!bit || !t->mem || (t->pool->flags & NVN_MEMORY_POOL_FLAGS_VIRTUAL) || t->d.samples > 1 ||
        (t->d.target != NVN_TEXTURE_TARGET_2D && t->d.target != NVN_TEXTURE_TARGET_2D_ARRAY) ||
        (t->d.flags & (NVN_TEXTURE_FLAGS_LINEAR | NVN_TEXTURE_FLAGS_LINEAR_RENDER_TARGET))) return NULL;
    akey family = *k; family.family = 1; family.d.format = texture_backing_format(t->d.format);
    int metadata = t->has_layout || t->has_pkg_data;
    im = nvn_hm_get(&g_by_key, &family);
    if (im && ((im->family_formats & bit) || (!metadata && !im->family_closed))) {
        im->family_formats |= bit; if (metadata) im->family_closed = 1;
        return im;
    }
    if (!im && !metadata) *k = family;
    return NULL;
}
static void tex_akey(const tex_t *t, const vkfmt_t *f, akey *k) {
    memset(k, 0, sizeof *k); k->pool = (uint64_t)(uintptr_t)t->pool; k->off = t->off; k->d = t->d;
    k->d.flags &= NVN_TEXTURE_FLAGS_LINEAR | NVN_TEXTURE_FLAGS_SPARSE | NVN_TEXTURE_FLAGS_LINEAR_RENDER_TARGET |
                  NVN_TEXTURE_FLAGS_MINIMAL_LAYOUT | (f->depth || f->stencil ? 0 : NVN_TEXTURE_FLAGS_IMAGE);
}
// The sRGB / UNORM twin of a format (the one reinterpretation games make of uncompressed colour targets), VK_FORMAT_UNDEFINED when it has none
static VkFormat srgb_twin(VkFormat f) {
    switch (f) {
    case VK_FORMAT_R8G8B8A8_UNORM: return VK_FORMAT_R8G8B8A8_SRGB; case VK_FORMAT_R8G8B8A8_SRGB: return VK_FORMAT_R8G8B8A8_UNORM;
    case VK_FORMAT_B8G8R8A8_UNORM: return VK_FORMAT_B8G8R8A8_SRGB; case VK_FORMAT_B8G8R8A8_SRGB: return VK_FORMAT_B8G8R8A8_UNORM;
    case VK_FORMAT_A8B8G8R8_UNORM_PACK32: return VK_FORMAT_A8B8G8R8_SRGB_PACK32; case VK_FORMAT_A8B8G8R8_SRGB_PACK32: return VK_FORMAT_A8B8G8R8_UNORM_PACK32;
    case VK_FORMAT_ASTC_4x4_UNORM_BLOCK: return VK_FORMAT_ASTC_4x4_SRGB_BLOCK; case VK_FORMAT_ASTC_4x4_SRGB_BLOCK: return VK_FORMAT_ASTC_4x4_UNORM_BLOCK;
    default: return VK_FORMAT_UNDEFINED;
    }
}
// the uint (sint) format of a texel size, for a storage view that reads or writes the raw bits of a float or unorm texture (gfx_vk_exec.c tex_desc_for). VK_FORMAT_UNDEFINED
// when the size has none, or the device cannot store into that format
VkFormat vk_int_fmt(uint32_t bytes, int sint) {
    VkFormat f;
    switch (bytes) {
    case 1: f = sint ? VK_FORMAT_R8_SINT : VK_FORMAT_R8_UINT; break;
    case 2: f = sint ? VK_FORMAT_R16_SINT : VK_FORMAT_R16_UINT; break;
    case 4: f = sint ? VK_FORMAT_R32_SINT : VK_FORMAT_R32_UINT; break;
    case 8: f = sint ? VK_FORMAT_R32G32_SINT : VK_FORMAT_R32G32_UINT; break;
    case 16: f = sint ? VK_FORMAT_R32G32B32A32_SINT : VK_FORMAT_R32G32B32A32_UINT; break;
    default: return VK_FORMAT_UNDEFINED;
    }
    VkFormatProperties fp; vkGetPhysicalDeviceFormatProperties(V.pd, f, &fp);
    return fp.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT ? f : VK_FORMAT_UNDEFINED;
}
// DM_VK_UBWC (start-up, bits): 1, uncompressed colour images get a format list (their format and its sRGB twin) instead of a free MUTABLE_FORMAT, which Adreno
// needs to keep UBWC framebuffer compression; views in another format then use the image's own (vk_tex_view). 2, depth / stencil images are made without
// MUTABLE_FORMAT and EXTENDED_USAGE (their views always take the image's own format). Unicorn Overlord on an Adreno 730: 1 cut GPU time by 35-40%. Both are the
// default (3): Super Mario Bros. Wonder's world map on the Adreno 830 took 8.7-8.9 ms of GPU a frame instead of 11.8, the same picture (1 alone: 9.5-10.0 ms).
// Xenoblade Chronicles 3's field took 22.9-23.0 ms against 23.0-23.6 (its own shading dominates), with clouds in every frame of a sky turn and no idle flicker;
// Graveyard Keeper 2, Advance Wars and DKCR drew the same pictures. A colour view in another format than the image's and its twin is logged [RED] (vk_tex_view):
// such a game wants DM_VK_UBWC=2 in its profile. 4 (off by default): with 1, colour images flagged as images also list the uint and the sint format of their texel
// size, for storage views that read or write their raw bits (tex_desc_for). A cross-class list may make Adreno / Turnip drop UBWC on those images, which was not
// measured, so only a profile that needs it turns it on (DM_VK_UBWC=7); without it such a view falls back to the image's own format (vk_tex_view_as)
static int ubwc_mode(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("DM_VK_UBWC");
        // Shadow's final composite reads its RGBA8 output as packed R32ui.
        // Keep integer views on 4-byte colour targets (bit 8) without dropping UBWC on 8-byte HDR targets.
        int sxsg = (DM_GAME_PROGRAM_ID & ~0xfffull) == 0x01005EA01C0FC000ull;
        v = e ? atoi(e) : vk_is_xclipse() ? 0 : sxsg ? 11 : 3;
    }
    return v;
}
static int sparse_tex(const tex_t *t);
static vkimg_t *img_new(const tex_t *t, const vkfmt_t *f) {
    vkimg_t *im = calloc(1, sizeof *im);
    const nvn_texdesc *d = &t->d;
    im->w = d->width ? d->width : 1; im->h = d->target == 0 || d->target == 3 ? 1 : (d->height ? d->height : 1);
    im->d = d->target == 2 ? (d->depth ? d->depth : 1) : 1; im->layers = layers_of(d);
    im->levels = d->levels ? d->levels : 1; im->orig_levels = im->levels; im->samples = d->samples > 1 ? d->samples : 1; im->target = d->target; im->nvn_format = d->format;
    im->pkg_sparse = sparse_tex(t);
    if (bc_half_eligible(t, f)) {
        uint64_t ram = vk_sys_ram_mb();
        int is_btn_atlas = (d->width == 768 && d->height == 640) || (d->width == 1344 && d->height == 576);
        uint8_t sh = 1u;
        if (!is_btn_atlas) {
            if (ram <= 4608ull && (d->width >= 512 || d->height >= 512)) sh = 2u;
            else if (im->orig_levels > 2 && (d->width >= 1024 || d->height >= 1024) &&
                     (ram <= 6656ull || vk_is_mali_low())) sh = 2u;
        }
        im->bc_half = sh;
        im->w = im->w > (1u << sh) ? (im->w >> sh) : 1;
        im->h = im->h > (1u << sh) ? (im->h >> sh) : 1;
        if (im->levels > sh) im->levels -= sh; else im->levels = 1;
    }
    im->fmt = f->vk; im->vtype = vtype_of(d->target); im->aspect = aspect_of(f);
    VkFormatProperties fp; vkGetPhysicalDeviceFormatProperties(V.pd, f->vk, &fp);
    VkImageUsageFlags u = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT) u |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    if (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) u |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    if ((d->flags & NVN_TEXTURE_FLAGS_IMAGE) && (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT)) u |= VK_IMAGE_USAGE_STORAGE_BIT;
    // a block-compressed texture can be drawn into through a view in the uncompressed format of its block size (Mario Kart 8 Deluxe writes BC3 blocks into its
    // reflection cubemaps through RGBA32UI views): with EXTENDED_USAGE the image may carry a usage its own format lacks, and an attachment view needs it on the image
    if (f->compressed && !f->dec && (f->bpb == 16 || f->bpb == 8)) { VkFormatProperties up; vkGetPhysicalDeviceFormatProperties(V.pd, f->bpb == 16 ? VK_FORMAT_R32G32B32A32_UINT : VK_FORMAT_R32G32_UINT, &up);
        if (up.optimalTilingFeatures & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT) u |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT; }
    VkImageCreateInfo ci = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, NULL,
        // a square single-sample 2D array with at least six layers too: shaders read one as a cube (Pokémon Legends: Arceus's reflection probes; the view was refused by the validation layer without the flag)
        VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT | (d->target == 8 || d->target == 9 || (d->target != 0 && d->target != 2 && d->target != 3 && im->layers >= 6 && im->w == im->h && im->samples <= 1) ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0) |
        (d->target == 2 ? VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT : 0) | (f->compressed && !f->dec ? VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT : 0),
        d->target == 2 ? VK_IMAGE_TYPE_3D : d->target == 0 || d->target == 3 ? VK_IMAGE_TYPE_1D : VK_IMAGE_TYPE_2D, f->vk,
        {im->w, im->h, im->d}, im->levels, im->layers, (VkSampleCountFlagBits)im->samples, VK_IMAGE_TILING_OPTIMAL, u, VK_SHARING_MODE_EXCLUSIVE, 0, NULL, VK_IMAGE_LAYOUT_UNDEFINED};
    if (im->samples > 1) ci.flags &= ~(VkImageCreateFlags)VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT;
    VkFormat fl[4] = {f->vk, srgb_twin(f->vk), 0, 0}; uint32_t nfl = fl[1] ? 2 : 1;
    VkImageFormatListCreateInfo fli = {VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO, NULL, nfl, fl};
    if (f->hw_bc) {
        // Transcoded BC -> ASTC/EAC images never use uncompressed or cross-class views.
        // Drop EXTENDED_USAGE (and MUTABLE_FORMAT when there is no sRGB twin, e.g. EAC)
        // and pass an explicit format list for ASTC UNORM/SRGB so Mali drivers do not
        // fault in vkCmdCopyBufferToImage on unconstrained mutable compressed images.
        im->fixed_fmt = 1; im->fmt2 = fl[1];
        ci.flags &= ~(VkImageCreateFlags)VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
        if (nfl == 1) ci.flags &= ~(VkImageCreateFlags)VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
        else if (V.has_img_fmt_list) ci.pNext = &fli;
    } else if (!f->compressed && V.has_img_fmt_list && (ubwc_mode() & (im->aspect == VK_IMAGE_ASPECT_COLOR_BIT ? 1 : 2))) {   // (a depth format has no twin: a list of itself, no MUTABLE_FORMAT)
        im->fixed_fmt = 1; im->fmt2 = fl[1]; ci.pNext = &fli;
        // a colour image flagged as an image may be stored into as integers (a shader declares r32ui over an RGBA8 texture, FINAL FANTASY TACTICS' UI composite:
        // tex_desc_for): with DM_VK_UBWC bit 4 (or bit 8 for 4-byte formats), its list takes the uint and the sint format of its texel size, which a storage view in them then may use
        if (((ubwc_mode() & 4) || ((ubwc_mode() & 8) && f->bpb == 4)) &&
            (d->flags & NVN_TEXTURE_FLAGS_IMAGE) && im->aspect == VK_IMAGE_ASPECT_COLOR_BIT) {   // (DM_VK_UBWC bit 4 / 8)
            im->fmt_cls[0] = vk_int_fmt(f->bpb, 0); im->fmt_cls[1] = vk_int_fmt(f->bpb, 1);
            if (im->fmt_cls[0]) fl[nfl++] = im->fmt_cls[0];
            if (im->fmt_cls[1]) fl[nfl++] = im->fmt_cls[1];
            fli.viewFormatCount = nfl; }
        ci.flags &= ~(VkImageCreateFlags)VK_IMAGE_CREATE_EXTENDED_USAGE_BIT; if (nfl == 1) ci.flags &= ~(VkImageCreateFlags)VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
    }
    im->usage = ci.usage; im->cflags = ci.flags;
    VkResult r = vkCreateImage(V.dev, &ci, NULL, &im->img);
    if (r && f->compressed && (ci.usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)) {   // the driver refused the attachment usage on a compressed image: as before, without it
        VKRED_ONCE(96, "compressed image format %#x refused colour-attachment usage (%d): created without it", d->format, r);
        ci.usage &= ~(VkImageUsageFlags)VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT; im->usage = ci.usage; r = vkCreateImage(V.dev, &ci, NULL, &im->img); }
    if (r) { VKRED_ONCE(10, "vkCreateImage failed (%d): %ux%ux%u format %#x (vk %d) target %d levels %u layers %u samples %u", r, im->w, im->h, im->d, d->format, f->vk, d->target, im->levels, im->layers, im->samples); free(im); return NULL; }
    VkMemoryRequirements req; vkGetImageMemoryRequirements(V.dev, im->img, &req);
    if ((ci.usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)) && im->w >= 256) { static int n; if (n++ < 16)   // UBWC check: a compressed target takes room for its metadata
        VKLOG("target %ux%u format %d%s: %llu bytes", im->w, im->h, f->vk, im->fixed_fmt ? " (format-listed)" : "", (unsigned long long)req.size); }
    VkDeviceSize moff;
    if (!(im->mem = vk_image_memory(&req, vk_mem_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT), &moff, &im->sub))) {
        VKRED_ONCE(11, "image memory allocation failed (%llu bytes)", (unsigned long long)req.size); vkDestroyImage(V.dev, im->img, NULL); free(im); return NULL; }
    im->gpu_bytes = req.size;
    VKCHK(vkBindImageMemory(V.dev, im->img, im->mem, moff));
    im->layout = VK_IMAGE_LAYOUT_UNDEFINED;
    return im;
}
void vk_tex_prepare(VkCommandBuffer cb, vkimg_t *im) {
    if (im->layout == VK_IMAGE_LAYOUT_GENERAL) return;
    VkImageMemoryBarrier b = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, NULL, 0, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, im->img, {im->aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS}};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, NULL, 0, NULL, 1, &b);
    im->layout = VK_IMAGE_LAYOUT_GENERAL;
    // A new image's contents are undefined in Vulkan, where new Switch memory reads 0 (nxnative's Metal backend zeroes new textures too). Xenoblade Chronicles 3's water keeps
    // a texture that builds on its previous frame: made again by the switch to docked mode, it started from leftover memory, and blocks of it stayed on the water from then on.
    // So an image starts as zeros, before an upload or a draw replaces them. Block-compressed images can't be cleared; they are always uploaded
    const vkfmt_t *f = vk_fmt(im->nvn_format);
    if (!(im->usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT) || (f && f->compressed)) return;
    VkImageSubresourceRange r = {im->aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
    if (im->aspect & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) { VkClearDepthStencilValue z = {0, 0}; vkCmdClearDepthStencilImage(cb, im->img, VK_IMAGE_LAYOUT_GENERAL, &z, 1, &r); }
    else { VkClearColorValue z = {{0, 0, 0, 0}}; vkCmdClearColorImage(cb, im->img, VK_IMAGE_LAYOUT_GENERAL, &z, 1, &r); }
    VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
}
// Upload a packaged texture from guest memory: each level and layer deswizzled into scratch memory, copied in by the upload command buffer.
// A texture of a sparse virtual pool (hle_nvn.c: OCTOPATH TRAVELER streams each texture into a virtual pool of its own and maps its tiles from physical pools) has no memory at its
// address on Android: private memory cannot be aliased on Linux (darwin_compat.c vm_remap), so its bytes are read through the pool's page table (nvn_sparse_copy, unmapped pages as 0)
// and uploaded again when a mapping in its range changes or the CPU writes a physical page behind it (nvn_sparse_since), as the Mac's replay does
int nvn_sparse_pool(const void *pool); uint64_t nvn_sparse_gen(void); uint64_t nvn_sparse_copy(const void *pool, void *dst, uint64_t a, uint64_t n);
int nvn_sparse_since(const void *pool, uint64_t a, uint64_t n, uint64_t gen, uint64_t stamp); void nvn_sparse_protect(const void *pool, uint64_t a, uint64_t n);
int nvn_sparse_mapped(const void *pool, uint64_t a, uint64_t n);
static void vk_tex_view_drop_all(vkimg_t *im);
static int mem_any(const uint8_t *p, uint64_t n);
static int sparse_tex(const tex_t *t) { return t->pool && nvn_sparse_pool(t->pool); }
uint64_t g_pkg_n, g_pkg_bytes, g_pkg_ns;   // packaged texture uploads: count, bytes, CPU time (the replay's per-frame line)
static void pkg_upload_(vkimg_t *im, const tex_t *t, const vkfmt_t *f);
static uint64_t pkg_hash(const uint8_t *m, size_t n) {   // FNV-1a over 8-byte words
    uint64_t h = 1469598103934665603ull; size_t i = 0;
    for (; i + 8 <= n; i += 8) { uint64_t w; memcpy(&w, m + i, 8); h = (h ^ w) * 1099511628211ull; }
    for (; i < n; i++) h = (h ^ m[i]) * 1099511628211ull;
    return h;
}
static inline const uint8_t *tex_mem(const tex_t *t) {
    if (t->mem) return t->mem;
    if (t->pool) {
        uint8_t *pm = __atomic_load_n(&t->pool->mem, __ATOMIC_ACQUIRE);
        if (pm) return pm + t->off;
    }
    return NULL;
}
static int sparse_level_mapped(const tex_t *t, const uint8_t *tmem, unsigned lv, unsigned ly) {
    uint64_t layer_off = (uint64_t)ly * t->L.layer_size;
    uint64_t lv_off = nvn_tex_level_offset(&t->d, lv);
    unsigned nlv = t->d.levels ? t->d.levels : 1;
    uint64_t lv_end = (lv + 1 < nlv) ? nvn_tex_level_offset(&t->d, lv + 1) : t->L.layer_size;
    if (layer_off + lv_off >= t->L.size) return 1;
    if (layer_off + lv_end > t->L.size) lv_end = t->L.size - layer_off;
    if (lv_end <= lv_off) return 1;
    return nvn_sparse_mapped(t->pool, (uint64_t)(uintptr_t)tmem + layer_off + lv_off, lv_end - lv_off);
}
static __thread uint8_t *g_pkg_tmp;
static __thread size_t g_pkg_tmp_cap;
static uint8_t *pkg_tmp_get(size_t need, int *owned) {
    if (need <= (8u << 20)) {
        if (need > g_pkg_tmp_cap) {
            size_t cap = need < (256u << 10) ? (256u << 10) : need;
            uint8_t *p = realloc(g_pkg_tmp, cap);
            if (!p) { *owned = 0; return NULL; }
            g_pkg_tmp = p; g_pkg_tmp_cap = cap;
        }
        *owned = 0;
        return g_pkg_tmp;
    }
    *owned = 1;
    return malloc(need);
}
static void pkg_upload(vkimg_t *im, const tex_t *t, const vkfmt_t *f) {
    struct timespec a, b; clock_gettime(CLOCK_MONOTONIC, &a);
    pkg_upload_(im, t, f);
    clock_gettime(CLOCK_MONOTONIC, &b); g_pkg_ns += (uint64_t)((b.tv_sec - a.tv_sec) * 1000000000ll + (b.tv_nsec - a.tv_nsec)); g_pkg_n++; g_pkg_bytes += t->L.size;
}
static void pkg_upload_(vkimg_t *im, const tex_t *t, const vkfmt_t *f) {
    const uint8_t *tmem = tex_mem(t);
    int is_sparse = sparse_tex(t);
    if (!tmem) return;
    { static int n; const char *e = getenv("DM_VK_LOG_UPLOADS"); if (e && atoi(e) && n < 60) { n++;   // which packaged textures are (re-)uploaded
        VKLOG("upload: serial %llu %ux%ux%u nvn format %#x (vk %d) target %d levels %u layers %u flags %#x stride %u size %llu mem %p, tileH*100+pkg_block_h %d%s",
              (unsigned long long)t->serial, t->d.width, t->d.height, t->d.depth, t->d.format, f->vk, t->d.target, im->levels, im->layers, t->d.flags, t->d.stride, (unsigned long long)t->L.size,
              (const void *)tmem, (int)t->L.tileH * 100 + t->d.pkg_block_h, im->packaged > 1 ? " (again)" : ""); } }
    if (im->packaged < 100) im->packaged++;
    VkCommandBuffer cb = vk_upload_cmd();
    int use_tdst = f->hw_bc != 0;
    if (!use_tdst && im->layout != VK_IMAGE_LAYOUT_GENERAL) vk_tex_prepare(cb, im);
    const uint8_t *mem = tmem; uint8_t *copy = NULL; uint64_t miss = 0; uint32_t old_valid = im->pkg_mip_valid;
    if ((im->pkg_sparse = is_sparse)) {   // through the page table (see above); its physical pages stay protected, so no sweep releases them (pkg_mem NULL)
        im->pkg_vgen = nvn_sparse_gen(); im->pkg_vseen = im->pkg_vgen; nvn_sparse_protect(t->pool, (uint64_t)(uintptr_t)tmem, t->L.size); im->pkg_stamp = nvn_dirty_now(); im->pkg_seen = im->pkg_stamp;
        im->pkg_span = NULL; im->pkg_mem = NULL; im->pkg_len = 0; im->pkg_released = 0;
        if (!(copy = malloc(t->L.size))) return;
        miss = nvn_sparse_copy(t->pool, copy, (uint64_t)(uintptr_t)tmem, t->L.size); mem = copy;
        uint64_t shash = pkg_hash(copy, t->L.size);
        if (im->gpu_w && (shash == im->pkg_hash || !mem_any(copy, t->L.size))) {
            im->pkg_hash = shash;
            free(copy);
            return;
        }
        im->pkg_hash = shash;
        { static int n; const char *e = getenv("DM_VK_LOG_SPARSE"); if (e && atoi(e) && n < 400) { n++;   // which sparse textures are read, and how much of them was not mapped yet
            VKLOG("sparse upload: serial %llu %ux%ux%u format %#x levels %u flags %#x size %#llx mem %p pool %p tileH %u: %#llx bytes not mapped%s", (unsigned long long)t->serial, t->d.width, t->d.height,
                  t->d.depth, t->d.format, im->levels, t->d.flags, (unsigned long long)t->L.size, (const void *)tmem, t->pool, t->L.tileH, (unsigned long long)miss, im->packaged > 1 ? " (again)" : ""); } }
    } else {
        nvn_dirty_protect(tmem, t->L.size);
        im->pkg_stamp = nvn_dirty_now(); im->pkg_span = nvn_dirty_span(tmem, t->L.size); im->pkg_seen = im->pkg_stamp;
        im->pkg_mem = tmem; im->pkg_len = t->L.size; im->pkg_released = 0; im->pkg_hash = pkg_hash(tmem, t->L.size);
    }
    int linear = (t->d.flags & (NVN_TEXTURE_FLAGS_LINEAR | NVN_TEXTURE_FLAGS_LINEAR_RENDER_TARGET)) != 0;
    unsigned bw = f->bw ? f->bw : 1, bh = f->bh ? f->bh : 1, bpb = f->bpb;
    if (!bpb) { free(copy); VKRED_ONCE(12, "packaged texture format %#x has no block size", t->d.format); return; }
    if (use_tdst) {
        VkImageMemoryBarrier b = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, NULL,
            im->layout == VK_IMAGE_LAYOUT_UNDEFINED ? 0 : (VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT),
            VK_ACCESS_TRANSFER_WRITE_BIT, im->layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, im->img,
            {im->aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS}};
        vkCmdPipelineBarrier(cb, im->layout == VK_IMAGE_LAYOUT_UNDEFINED ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT : VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1, &b);
        im->layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    }
    if (im->bc_half && im->orig_levels > im->bc_half) {
        for (unsigned lv = 0; lv < im->levels; lv++) {
            unsigned slv = lv + (unsigned)im->bc_half;
            uint32_t w = im->w >> lv ? im->w >> lv : 1, h = im->h >> lv ? im->h >> lv : 1, z = im->d >> lv ? im->d >> lv : 1;
            uint32_t bx = (w + bw - 1) / bw, by = (h + bh - 1) / bh; size_t pitch = (size_t)bx * bpb, slab = pitch * by * z;
            int lv_mapped = 1;
            for (unsigned ly = 0; ly < im->layers; ly++) {
                int mapped = (!is_sparse || miss == 0) ? 1 : sparse_level_mapped(t, tmem, slv, ly);
                if (!mapped) lv_mapped = 0;
                if (is_sparse && !mapped && lv < 32 && (im->pkg_mip_valid & (1u << lv))) continue;
                int owned = 0; uint8_t *blocks = pkg_tmp_get(slab, &owned);
                if (!blocks) { free(copy); return; }
                if (nvn_deswizzle(&t->d, slv, ly, mem, blocks, pitch)) { if (owned) free(blocks); free(copy); VKRED_ONCE(13, "deswizzle refused texture format %#x target %d", t->d.format, t->d.target); return; }
                if (f->dec == 11 && gpu_bc7_upload(cb, im, lv, ly, w, h, z, bx, by, blocks, slab)) { if (owned) free(blocks); continue; }
                VkBuffer sb; VkDeviceSize so; uint8_t *dst = vk_scratch((size_t)w * h * z * f->dbpp, 16, &sb, &so);
                bc_decode(f, blocks, pitch, w, h, z, dst); if (owned) free(blocks);
                VkBufferImageCopy r = {so, 0, 0, {im->aspect & VK_IMAGE_ASPECT_COLOR_BIT ? VK_IMAGE_ASPECT_COLOR_BIT : VK_IMAGE_ASPECT_DEPTH_BIT, lv, ly, 1}, {0, 0, 0}, {w, h, z}};
                vkCmdCopyBufferToImage(cb, sb, im->img, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
            }
            if (is_sparse && lv_mapped && lv < 32) im->pkg_mip_valid |= (1u << lv);
        }
    } else if (im->bc_half) {
        unsigned slv = (im->bc_half == 2 && im->orig_levels == 2) ? 1u : 0u;
        uint32_t sw = t->d.width ? ((uint32_t)t->d.width >> slv) : 1; if (!sw) sw = 1;
        uint32_t sh = t->d.height ? ((uint32_t)t->d.height >> slv) : 1; if (!sh) sh = 1;
        uint32_t dsh = (uint32_t)im->bc_half - slv;
        uint32_t bx = (sw + bw - 1) / bw, by = (sh + bh - 1) / bh; size_t pitch = (size_t)bx * bpb, slab = pitch * by;
        size_t strip_bytes = (size_t)sw * (sh < VK_BC_STRIP_ROWS ? sh : VK_BC_STRIP_ROWS) * f->dbpp, half_bytes = (size_t)im->w * im->h * f->dbpp;
        uint32_t half_w = sw > 1 ? sw >> 1 : 1, half_h = sh > 1 ? sh >> 1 : 1;
        int lv_mapped = 1;
        for (unsigned ly = 0; ly < im->layers; ly++) {
            int mapped = (!is_sparse || miss == 0) ? 1 : sparse_level_mapped(t, tmem, slv, ly);
            if (!mapped) lv_mapped = 0;
            if (is_sparse && !mapped && (im->pkg_mip_valid & 1u)) continue;
            uint8_t *blocks = malloc(slab), *full = malloc(strip_bytes);
            uint8_t *half_buf = dsh >= 2 ? malloc((size_t)half_w * half_h * f->dbpp) : NULL;
            if (!blocks || !full || (dsh >= 2 && !half_buf)) { free(blocks); free(full); free(half_buf); free(copy); return; }
            if (nvn_deswizzle(&t->d, slv, ly, mem, blocks, pitch)) { free(blocks); free(full); free(half_buf); free(copy); VKRED_ONCE(13, "deswizzle refused texture format %#x target %d", t->d.format, t->d.target); return; }
            if (slv == 0) maybe_swap_shadow_btnimg(im, t, 0, ly, slab, blocks);
            VkBuffer sb; VkDeviceSize so; uint8_t *dst = vk_scratch(half_bytes, 16, &sb, &so);
            if (dsh >= 2) {
                vk_bc_decode_half(f, blocks, pitch, sw, sh, full, half_buf);
                vk_bc_downsample_2x(f, half_buf, half_w, half_h, dst);
            } else {
                vk_bc_decode_half(f, blocks, pitch, sw, sh, full, dst);
            }
            free(blocks); free(full); free(half_buf);
            VkBufferImageCopy r = {so, 0, 0, {im->aspect & VK_IMAGE_ASPECT_COLOR_BIT ? VK_IMAGE_ASPECT_COLOR_BIT : VK_IMAGE_ASPECT_DEPTH_BIT, 0, ly, 1}, {0, 0, 0}, {im->w, im->h, 1}};
            vkCmdCopyBufferToImage(cb, sb, im->img, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
        }
        if (is_sparse && lv_mapped) im->pkg_mip_valid |= 1u;
    } else for (unsigned lv = 0; lv < im->levels; lv++) {
        uint32_t w = im->w >> lv ? im->w >> lv : 1, h = im->h >> lv ? im->h >> lv : 1, z = im->d >> lv ? im->d >> lv : 1;
        uint32_t bx = (w + bw - 1) / bw, by = (h + bh - 1) / bh; size_t pitch = (size_t)bx * bpb, slab = pitch * by * z;
        int lv_mapped = 1;
        for (unsigned ly = 0; ly < im->layers; ly++) {
            int mapped = (!is_sparse || miss == 0) ? 1 : sparse_level_mapped(t, tmem, lv, ly);
            if (!mapped) lv_mapped = 0;
            if (is_sparse && !mapped && lv < 32 && (im->pkg_mip_valid & (1u << lv))) continue;
            int need_btnimg = (lv == 0 && ly == 0 && is_shadow_btnimg_candidate(t, im) && (slab == SHADOW_BTNIMG_BYTES || slab == SONIC_BTNIMG_BYTES));
            int owned = 0;
            VkBuffer sb; VkDeviceSize so; uint8_t *blocks = (f->dec || need_btnimg) ? pkg_tmp_get(slab, &owned) : NULL, *dst = blocks ? blocks : vk_scratch(slab, 16, &sb, &so);
            if ((f->dec || need_btnimg) && !blocks) { free(copy); return; }
            if (linear) {   // linear storage: rows of the texture's stride, one level, one layer
                size_t stride = t->d.stride ? t->d.stride : pitch;
                for (uint32_t y = 0; y < by * z; y++) memcpy(dst + y * pitch, mem + (size_t)y * stride, pitch);
            } else if (nvn_deswizzle(&t->d, lv, ly, mem, dst, pitch)) { if (owned) free(blocks); free(copy); VKRED_ONCE(13, "deswizzle refused texture format %#x target %d", t->d.format, t->d.target); return; }
            if (need_btnimg) maybe_swap_shadow_btnimg(im, t, lv, ly, slab, blocks);
            if (blocks) {
                if (f->hw_bc) { dst = vk_scratch((size_t)bx * by * z * vk_hw_bc_dst_bpb(f->hw_bc), 16, &sb, &so); vk_hw_bc_transcode(f->hw_bc, blocks, pitch, pitch * by, w, h, z, dst); }
                else if (f->dec == 11 && gpu_bc7_upload(cb, im, lv, ly, w, h, z, bx, by, blocks, slab)) { if (owned) free(blocks); continue; }
                else if (f->dec) { dst = vk_scratch((size_t)w * h * z * f->dbpp, 16, &sb, &so); bc_decode(f, blocks, pitch, w, h, z, dst); }
                else { dst = vk_scratch(slab, 16, &sb, &so); memcpy(dst, blocks, slab); }
                if (owned) free(blocks);
            }   // (BC the device lacks or live button atlas swap)
            VkBufferImageCopy r = {so, 0, 0, {im->aspect & VK_IMAGE_ASPECT_COLOR_BIT ? VK_IMAGE_ASPECT_COLOR_BIT : VK_IMAGE_ASPECT_DEPTH_BIT, lv, ly, 1}, {0, 0, 0}, {w, h, z}};
            vkCmdCopyBufferToImage(cb, sb, im->img, use_tdst ? VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL, 1, &r);
        }
        if (is_sparse && lv_mapped && lv < 32) im->pkg_mip_valid |= (1u << lv);
    }
    if (use_tdst) {
        VkImageMemoryBarrier b = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, NULL,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, im->img,
            {im->aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS}};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, NULL, 0, NULL, 1, &b);
        im->layout = VK_IMAGE_LAYOUT_GENERAL;
    }
    if (is_sparse && im->pkg_mip_valid != old_valid && old_valid != 0) vk_tex_view_drop_all(im);
    free(copy);
}

static void btnimg_refresh_upload(vkimg_t *im, const vkfmt_t *f) {
    if (!im || !f || !im->is_shadow_btnimg) return;
    int style = current_pad_style();
    uint32_t sw = 0, sh = 0; size_t pitch = 0, bytes = 0;
    const uint8_t *src = NULL;
    if (im->is_shadow_btnimg == 1) {
        sw = 768; sh = 640; pitch = 3072u; bytes = SHADOW_BTNIMG_BYTES;
        if (style == 2) src = shadow_ps_btnimg_bc7();
        else if (style == 1) src = shadow_xbox_btnimg_bc7();
        else { pthread_mutex_lock(&g_btnimg_mu); src = g_shadow_btnimg_orig; pthread_mutex_unlock(&g_btnimg_mu); }
    } else if (im->is_shadow_btnimg == 2) {
        sw = 1344; sh = 576; pitch = SONIC_PLT_PITCH; bytes = SONIC_BTNIMG_BYTES;
        pthread_mutex_lock(&g_btnimg_mu);
        src = style == 2 ? g_sonic_pltf2_ps : style == 1 ? g_sonic_pltf2_xbox : g_sonic_pltf2_orig;
        pthread_mutex_unlock(&g_btnimg_mu);
    } else if (im->is_shadow_btnimg == 3) {
        sw = 1344; sh = 576; pitch = SONIC_PLT_PITCH; bytes = SONIC_BTNIMG_BYTES;
        pthread_mutex_lock(&g_btnimg_mu);
        src = (style == 2) ? g_sonic_pltf1_ps : g_sonic_pltf1_orig;
        pthread_mutex_unlock(&g_btnimg_mu);
    }
    if (!src) return;
    VkCommandBuffer cb = vk_upload_cmd();
    int use_tdst = f->hw_bc != 0;
    if (!use_tdst && im->layout != VK_IMAGE_LAYOUT_GENERAL) vk_tex_prepare(cb, im);
    VkBuffer sb; VkDeviceSize so;
    uint32_t cw = sw, ch = sh;
    if (f->dec && im->bc_half) {
        size_t strip_bytes = (size_t)sw * (sh < VK_BC_STRIP_ROWS ? sh : VK_BC_STRIP_ROWS) * f->dbpp, half_bytes = (size_t)im->w * im->h * f->dbpp;
        uint8_t *full = malloc(strip_bytes);
        if (!full) return;
        uint8_t *dst = vk_scratch(half_bytes, 16, &sb, &so);
        vk_bc_decode_half(f, src, pitch, sw, sh, full, dst);
        free(full);
        cw = im->w; ch = im->h;
    } else if (f->dec) {
        uint8_t *dst = vk_scratch((size_t)sw * sh * f->dbpp, 16, &sb, &so);
        bc_decode(f, src, pitch, sw, sh, 1, dst);
    } else {
        uint8_t *dst = vk_scratch(bytes, 16, &sb, &so);
        memcpy(dst, src, bytes);
    }
    VkBufferImageCopy r = {so, 0, 0, {im->aspect & VK_IMAGE_ASPECT_COLOR_BIT ? VK_IMAGE_ASPECT_COLOR_BIT : VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1}, {0, 0, 0}, {cw, ch, 1}};
    vkCmdCopyBufferToImage(cb, sb, im->img, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
    im->btnimg_gen = atomic_load(&g_pad_btnimg_gen);
}
// A stand-in's image of a BC format the device lacks holds texels, so the game's blocks are only in guest memory: each level and layer deswizzled from there into
// the stand-in (its levels are the image's in blocks: bc_standin_ok), so that a pass that covers part of a level leaves the rest as the game made it.
// Sparse and linear storage are not read here: such a stand-in starts as zeros. -1 when scratch memory ran out (the caller tries again at the next pass)
int vk_bc_seed(VkCommandBuffer cb, vkimg_t *d) {
    const tex_t *t = d->bc_tex; const vkimg_t *p = d->bc_of; const vkfmt_t *f = t ? vk_fmt(t->d.format) : NULL;
    if (!t || !p || !f || !f->bpb || !t->mem || sparse_tex(t) || (t->d.flags & (NVN_TEXTURE_FLAGS_LINEAR | NVN_TEXTURE_FLAGS_LINEAR_RENDER_TARGET))) return 0;
    int is3d = p->vtype == VK_IMAGE_VIEW_TYPE_3D;
    for (uint32_t lv = 0; lv < p->levels && lv < d->levels; lv++) {
        uint32_t bx = d->w >> lv ? d->w >> lv : 1, by = d->h >> lv ? d->h >> lv : 1, z = is3d && p->d >> lv ? p->d >> lv : 1; size_t pitch = (size_t)bx * f->bpb, slab = pitch * by * z;
        for (uint32_t ly = 0; ly < p->layers; ly++) {
            VkBuffer sb; VkDeviceSize so; uint8_t *dst = vk_scratch(slab, 16, &sb, &so);
            if (!dst) return -1;
            if (nvn_deswizzle(&t->d, lv, ly, t->mem, dst, pitch)) { VKRED_ONCE(197, "stand-in of a BC texture the device lacks (format %#x): its blocks could not be read from guest memory", t->d.format); return 0; }
            VkBufferImageCopy r = {so, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, lv, ly, 1}, {0, 0, 0}, {bx, by, z}};
            vkCmdCopyBufferToImage(cb, sb, d->img, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
        }
    }
    return 1;
}
static int packaged_tex(const tex_t *t);
static int cpu_content_tex(const tex_t *t, const vkfmt_t *f);
static int lin_copy(vkimg_t *im, const tex_t *t, const vkfmt_t *f);
static void vk_tex_view_drop_all(vkimg_t *im);
// Images over the same memory with different descriptions (the storage key differs) are separate Vulkan images: on the Switch a texture sees what another
// one over its memory rendered, here it does not. They are linked both ways at creation (up to 8 each). The diagnostic below tracks attachment-view requests,
// not confirmed draws or clears; it flags candidate aliases for investigation, not proof that the guest memory was written.
static uint64_t g_wseq;
static void alias_link(vkimg_t *im) {
    const imgpool *p = nvn_hm_get(&g_pool_imgs, &im->pool);
    for (uint32_t i = 0; p && i < p->n; i++) {
        vkimg_t *o = p->v[i].im; if (o == im || p->v[i].off >= im->off + im->size || im->off >= p->v[i].end) continue;
        if (im->novl < 8 && o->novl < 8) { im->ovl[im->novl++] = o; o->ovl[o->novl++] = im; }
    }
}
static void alias_unlink(vkimg_t *im) {
    for (int i = 0; i < im->novl; i++) { vkimg_t *o = im->ovl[i]; for (int j = 0; j < o->novl; j++) if (o->ovl[j] == im) { o->ovl[j] = o->ovl[--o->novl]; break; } }
    im->novl = 0;
}
static void alias_check(vkimg_t *im) {   // im is about to be sampled
    for (int i = 0; i < im->novl; i++) {
        vkimg_t *o = im->ovl[i]; if (o->wseq <= im->wseq || o->wseq <= im->rseen) continue;
        im->rseen = o->wseq;
        static int n; if (n++ < 200) VKLOG("[alias] candidate stale read: %ux%u fmt %#x levels %u at %+lld..%+lld sampled after attachment-view request for overlapping %ux%u fmt %#x levels %u at %+lld..%+lld",
            im->w, im->h, im->nvn_format, im->levels, (long long)im->off, (long long)(im->off + im->size), o->w, o->h, o->nvn_format, o->levels, (long long)o->off, (long long)(o->off + o->size));
    }
}
extern uint64_t g_tex_frame;   // presents so far, for the packaged textures' last use (vk_tex_sweep)
// Images are kept per storage key until their pool goes, so a texture the game streams into memory another texture had before gets an image of its own and the old one
// stayed: Xenoblade Chronicles 3 streams its field textures through pools that live for good, the device's GPU memory grew by about 470 MB a minute while walking (6.3 GB
// after 20 minutes) and Android's low-memory killer ended the game. A new image takes over: the images of the same pool over its memory that were not looked up in the
// last EVICT_KEEP presents go (their memory now holds another texture; one drawn again is made and filled again). Called with g_img_mu held
enum { EVICT_KEEP = 60 };
static uint64_t g_img_n, g_img_bytes, g_img_evicted;   // live images and their bytes, images evicted so far (vk_tex_sweep's line)
static uint64_t g_img_drop_gen;
typedef struct { uint64_t dgen, serial; const void *pool; int64_t off; uint32_t fmt, flags; vkimg_t *im; } tex_l1_ent;
static __thread tex_l1_ent g_tex_l1[128];
static void img_drop(vkimg_t *im) { __atomic_fetch_add(&g_img_drop_gen, 1, __ATOMIC_RELEASE); if (im->bc_draw) { vkimg_t *d = im->bc_draw; vk_lrz_forget(d); vk_tex_view_drop_all(d); if (d->sub) vk_defer_free_image_sub(d->img, d->sub); else vk_defer_free_image(d->img, d->mem); free(d->bc_tex); free(d); }
    vk_lrz_forget(im); if (im->lin_mem) nvn_dirty_release(im->lin_mem, im->lin_len); if (im->packaged && !im->pkg_released && im->pkg_mem) nvn_dirty_release(im->pkg_mem, im->pkg_len); g_img_n--; g_img_bytes -= im->gpu_bytes ? im->gpu_bytes : (im->size > 0 ? (uint64_t)im->size : 0); imgpool_del(im); alias_unlink(im); vk_tex_view_drop_all(im); if (im->sub) vk_defer_free_image_sub(im->img, im->sub); else vk_defer_free_image(im->img, im->mem); free(im); }
static void evict_overlaps(uint64_t pool, int64_t off, int64_t size) {
    akey ks[64]; int n = 0;
    const imgpool *p = nvn_hm_get(&g_pool_imgs, &pool);
    for (uint32_t i = 0; p && i < p->n && n < 64; i++) {
        if (p->v[i].off >= off + size || off >= p->v[i].end || g_tex_frame - p->v[i].im->used < EVICT_KEEP) continue;
        memcpy(&ks[n++], &p->k[i], sizeof(akey));
    }
    for (int j = 0; j < n; j++) { vkimg_t *o = nvn_hm_del(&g_by_key, &ks[j]); if (!o) continue; img_drop(o); g_img_evicted++; }
}
static vkimg_t *vk_tex_(const tex_t *t);
vkimg_t *vk_tex(const tex_t *t) { extern int g_prof_on; extern uint64_t g_prof_ns[8]; struct timespec a, b; if (g_prof_on) clock_gettime(CLOCK_MONOTONIC, &a);
    vkimg_t *im = vk_tex_(t); if (g_prof_on) { clock_gettime(CLOCK_MONOTONIC, &b); g_prof_ns[1] += (uint64_t)((b.tv_sec - a.tv_sec) * 1000000000ll + (b.tv_nsec - a.tv_nsec)); } return im; }
static vkimg_t *vk_tex_(const tex_t *t) {
    if (!t || !t->serial || t->magic != MAGIC('T', 'E', 'X', 0)) return NULL;
    const vkfmt_t *f = vk_fmt(t->d.format);
    if (!f) { VKRED_ONCE(14, "texture format %#x has no Vulkan counterpart here (first case %ux%u target %d)", t->d.format, t->d.width, t->d.height, t->d.target); return NULL; }
    if (t->d.target == NVN_TEXTURE_TARGET_BUFFER) return NULL;   // buffer textures: texel buffer views of the pool (vk_tex_view)
    vkimg_t *im = NULL;
    uint64_t dgen = __atomic_load_n(&g_img_drop_gen, __ATOMIC_ACQUIRE);
    tex_l1_ent *l1 = &g_tex_l1[(t->serial ^ (t->serial >> 7)) & 127u];
    if (vk_sub_open() && l1->im && l1->dgen == dgen && l1->serial == t->serial &&
        l1->pool == t->pool && l1->off == t->off && l1->fmt == t->d.format && l1->flags == t->d.flags) {
        im = l1->im;
        im->used = g_tex_frame; im->released = 0;
    } else {
        // flags that do not change the storage's layout are not part of the key: on the Switch two textures over the same memory that differ only in them see the
        // same texels. Xenoblade Chronicles 3 renders its shadow maps and depth-stencil buffer through textures with COMPRESSIBLE and samples them through others with
        // IMAGE added; as separate images those were never written, the shadows were total and the stencil's material tags 0, and its lit scene black. IMAGE stays
        // in the key for colour formats (it gives the image storage usage), not for depth and stencil, which cannot be storage images
        akey k; tex_akey(t, f, &k);
        int keyed = t->pool != NULL;
        // CPU-write marks affect uploads below, never storage identity. Packaged
        // initialization metadata may close a family but cannot split existing peers.
        pthread_mutex_lock(&g_img_mu);
        im = keyed ? texture_storage_lookup(&k, t) : nvn_hm_get(&g_by_serial, &t->serial);
        if (!im) {
            if (keyed) evict_overlaps(k.pool, t->off, (int64_t)t->L.size);
            im = img_new(t, vk_fmt(k.d.format)); if (!im) { pthread_mutex_unlock(&g_img_mu); return NULL; }
            if (k.family) im->family_formats = texture_family_bit(t->d.format);
            im->pool = k.pool; im->off = t->off; im->size = (int64_t)t->L.size; im->flags = t->d.flags; g_img_n++; g_img_bytes += im->gpu_bytes ? im->gpu_bytes : t->L.size;
            if (keyed) { alias_link(im); nvn_hm_put(&g_by_key, &k, im); imgpool_add(im, &k); } else nvn_hm_put(&g_by_serial, &t->serial, im);
        }
        im->used = g_tex_frame; im->released = 0;
        dgen = __atomic_load_n(&g_img_drop_gen, __ATOMIC_ACQUIRE);
        pthread_mutex_unlock(&g_img_mu);
        *l1 = (tex_l1_ent){dgen, t->serial, t->pool, t->off, t->d.format, t->d.flags, im};
    }
    if (!vk_sub_open()) return __atomic_load_n(&im->looked, __ATOMIC_ACQUIRE) ? im : NULL;   // looked up outside a submission (present): nothing can be recorded, a new image has no contents yet
    int first = !__atomic_exchange_n(&im->looked, 1, __ATOMIC_ACQ_REL);   // its first use is the first lookup inside a submission, not its creation (which may have been outside one)
    const uint8_t *tmem = tex_mem(t);
    int first_mem = tmem && !__atomic_exchange_n(&im->had_mem, 1, __ATOMIC_ACQ_REL);
    // a texture's first use: written by the CPU since it was registered (profile tex_dirty_upload), it is CPU-written from now on, as at nvn_mtl.m's first resolution;
    // otherwise only a later nvn_ft_poll pass finds it, and its first draws read zeros
    int nvn_ft_written(const tex_t *);
    if (tmem && lin_copy(im, t, f)) {}
    else if (tmem && (packaged_tex(t) || ((first || first_mem) && (nvn_ft_written(t) || cpu_content_tex(t, f))))) {
        im->pkg_used = g_tex_frame;
        if (!im->packaged) { im->packaged = 1; pkg_upload(im, t, f); }
        else if (im->is_shadow_btnimg && im->btnimg_gen != atomic_load(&g_pad_btnimg_gen)) { pkg_upload(im, t, f); }
        else {
            uint64_t now = nvn_dirty_now();
            if (im->pkg_sparse) {
                uint64_t vg = nvn_sparse_gen();
                if (now != im->pkg_seen || vg != im->pkg_vseen) {
                    if (nvn_sparse_since(t->pool, (uint64_t)(uintptr_t)tmem, t->L.size, im->pkg_vgen, im->pkg_stamp)) pkg_upload(im, t, f);
                    else im->pkg_vseen = vg;
                }
            }   // mapped or written since
            else if (now != im->pkg_seen && nvn_dirty_since_span(im->pkg_span, tmem, t->L.size, im->pkg_stamp)) {   // pages written since the upload
                // The GPU wrote the image since (a compute shader's image stores, a copy, a render) and its storage still holds the bytes of the upload: the writes were around
                // it on shared pages, and an upload would put the CPU's bytes over the GPU's. Monster Hunter Rise's spot light profiles (512x1x64 R16F, written by a compute
                // shader into memory the game had zeroed) were uploaded again as zeros at presents 60 and 1079: every spot light's profile read 0 and the faces lit only by
                // those lights (the character maker, cutscenes) came out black. A sparse texture has no memory at t->mem to hash (it takes the branch above)
                if (im->gpu_w && pkg_hash(tmem, t->L.size) == im->pkg_hash) { nvn_dirty_protect(tmem, t->L.size); im->pkg_stamp = nvn_dirty_now(); im->pkg_released = 0;
                    static int nl; if (nl++ < 16) VKLOG("texture %ux%u nvn format %#x at %p: its pages were written, its bytes are as uploaded and the GPU wrote it: kept", t->d.width, t->d.height, t->d.format, (const void *)tmem); }
                else pkg_upload(im, t, f);
            }
            if (now > im->pkg_seen) im->pkg_seen = now;
        }
    } else if (first) vk_tex_prepare(vk_upload_cmd(), im);
    if (im->is_shadow_btnimg && !im->packaged && im->btnimg_gen != atomic_load(&g_pad_btnimg_gen))
        btnimg_refresh_upload(im, f);
    return im;
}
// Packaged textures give up their write protection (nvn_dirty_release; drawn again, they are uploaded and protected again) when not drawn for PKG_IDLE presents, and the
// least recently drawn ones beyond that while the protected runs, each splitting its pool's mapping, are more than PKG_RUNS (textures stay protected until the game writes them).
// Textures drawn in the last PKG_KEEP presents keep theirs (released, they would be uploaded again at once). Swept every 300 presents, with the pools whose mapping the
// protection has split most mapped again in one piece (nvn_dirty_defrag: Xenoblade Chronicles 3 went from 43,000 mappings after 25 minutes of walking, toward the kernel's
// limit of 65,530, to about 17,500)
enum { PKG_IDLE = 1800, PKG_KEEP = 60, PKG_RUNS = 8000 };   // about 60 s and 2 s at 30 fps; at most about 16,000 mappings for the protection
uint64_t g_tex_frame;
typedef struct { uint64_t used; vkimg_t *im; } pkg_age;
static int pkg_age_cmp(const void *a, const void *b) { uint64_t x = ((const pkg_age *)a)->used, y = ((const pkg_age *)b)->used; return x < y ? -1 : x > y; }
typedef struct { uint64_t used; akey k; } evict_ent;
static int evict_ent_cmp(const void *a, const void *b) { uint64_t x = ((const evict_ent *)a)->used, y = ((const evict_ent *)b)->used; return x < y ? -1 : x > y; }
void vk_tex_sweep(void) {
    uint64_t ram_mb = vk_sys_ram_mb();
    uint64_t sweep_mod = ram_mb <= 4608ull ? 30ull : ram_mb <= 6656ull ? 120ull : 300ull;
    int tight_gpu = (vk_is_mali() || vk_is_adreno6xx() || vk_is_adreno7xx() || vk_is_xclipse()) && ram_mb > 4608ull && ram_mb <= 6656ull;
    int ram8g = ram_mb > 6656ull && ram_mb <= 9216ull;
    if (tight_gpu) sweep_mod = 45ull;
    else if (ram8g) sweep_mod = 120ull;
    if (++g_tex_frame % sweep_mod) return;
    if (ram_mb <= 6656ull && g_bc7.out_buf && g_bc7.out_cap > 0) {
        vk_defer_free_buffer(g_bc7.out_buf, g_bc7.out_mem);
        g_bc7.out_buf = VK_NULL_HANDLE; g_bc7.out_mem = VK_NULL_HANDLE; g_bc7.out_cap = 0;
    }
    uint64_t idle = 0, lru = 0, before = nvn_dirty_released();
    pthread_mutex_lock(&g_img_mu);
    pkg_age *v = NULL; size_t nv = 0, cap = 0;
    for (int m = 0; m < 2; m++) {
        nvn_hmap *h = m ? &g_by_serial : &g_by_key;
        for (uint32_t i = 0; i < h->cap; i++) {
            vkimg_t *im = h->vals[i];
            if (!im || !im->packaged || im->pkg_released || !im->pkg_mem) continue;
            if (g_tex_frame - im->pkg_used >= PKG_IDLE) { nvn_dirty_release(im->pkg_mem, im->pkg_len); im->pkg_released = 1; idle++; continue; }
            if (g_tex_frame - im->pkg_used < PKG_KEEP) continue;
            if (nv == cap) { cap = cap ? cap * 2 : 4096; pkg_age *nw = realloc(v, cap * sizeof *v); if (!nw) break; v = nw; }
            v[nv++] = (pkg_age){im->pkg_used, im};
        }
    }
    { int vk_pool_remap_ro(void *mem, size_t len); int nvn_dirty_defrag(int (*)(void *, size_t)); struct timespec t0, t1; clock_gettime(CLOCK_MONOTONIC, &t0); int d = nvn_dirty_defrag(vk_pool_remap_ro); clock_gettime(CLOCK_MONOTONIC, &t1); static uint64_t nd;
        if (d && (nd += d) <= 8) VKLOG("dirty-page tracking: %d pool(s) mapped again in one piece in %.1f ms (%llu so far)", d, (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) / 1e6, (unsigned long long)nd); }
    int runs = nvn_dirty_runs();
    if (runs > PKG_RUNS && nv) {   // the least recently drawn first, in batches, until the runs are well under the budget
        qsort(v, nv, sizeof *v, pkg_age_cmp);
        for (size_t i = 0; i < nv && runs > PKG_RUNS * 3 / 4; ) {
            for (size_t e = i + 256; i < nv && i < e; i++) { nvn_dirty_release(v[i].im->pkg_mem, v[i].im->pkg_len); v[i].im->pkg_released = 1; lru++; }
            runs = nvn_dirty_runs();
        }
    }
    uint64_t rel_ev = 0, rel_bytes = 0;
    uint64_t rel_idle = ram_mb <= 4608ull ? 15ull : tight_gpu ? 30ull : 60ull;
    {
        akey rks[1024]; int nrk = 0;
        for (uint32_t i = 0; i < g_by_key.cap && nrk < 1024; i++) {
            vkimg_t *im = g_by_key.vals[i];
            if (!im || !im->released || !im->packaged || im->gpu_w || im->wseq || im->novl || g_tex_frame <= im->used || g_tex_frame - im->used < rel_idle) continue;
            memcpy(&rks[nrk++], g_by_key.keys + (size_t)i * g_by_key.klen, sizeof(akey));
        }
        for (int i = 0; i < nrk; i++) {
            vkimg_t *o = nvn_hm_get(&g_by_key, &rks[i]);
            if (!o || !o->released || !o->packaged || o->gpu_w || o->wseq || o->novl) continue;
            uint64_t sz = o->gpu_bytes ? o->gpu_bytes : (o->size > 0 ? (uint64_t)o->size : 0);
            nvn_hm_del(&g_by_key, &rks[i]); img_drop(o); g_img_evicted++; rel_ev++; rel_bytes += sz;
        }
        uint64_t rss[256]; int nrs = 0;
        for (uint32_t i = 0; i < g_by_serial.cap && nrs < 256; i++) {
            vkimg_t *im = g_by_serial.vals[i];
            if (!im || !im->released || !im->packaged || im->gpu_w || im->wseq || im->novl || g_tex_frame <= im->used || g_tex_frame - im->used < rel_idle) continue;
            memcpy(&rss[nrs++], g_by_serial.keys + (size_t)i * g_by_serial.klen, sizeof(uint64_t));
        }
        for (int i = 0; i < nrs; i++) {
            vkimg_t *o = nvn_hm_get(&g_by_serial, &rss[i]);
            if (!o || !o->released || !o->packaged || o->gpu_w || o->wseq || o->novl) continue;
            uint64_t sz = o->gpu_bytes ? o->gpu_bytes : (o->size > 0 ? (uint64_t)o->size : 0);
            nvn_hm_del(&g_by_serial, &rss[i]); img_drop(o); g_img_evicted++; rel_ev++; rel_bytes += sz;
        }
    }
    uint64_t cold_ev = 0, cold_bytes = 0;
    uint64_t trig_bytes = ram_mb <= 4608ull ? (96ull << 20)  : tight_gpu ? (160ull << 20) : ram_mb <= 6656ull ? (256ull << 20) : ram8g ? (384ull << 20) : (512ull << 20);
    uint64_t tgt_bytes  = ram_mb <= 4608ull ? (64ull << 20)  : tight_gpu ? (112ull << 20) : ram_mb <= 6656ull ? (192ull << 20) : ram8g ? (288ull << 20) : (448ull << 20);
    uint64_t cold_idle  = ram_mb <= 4608ull ? 60ull : tight_gpu ? 120ull : ram_mb <= 6656ull ? 240ull : ram8g ? 360ull : 600ull;
    uint64_t ev_cap     = ram_mb <= 4608ull ? 512ull : tight_gpu ? 384ull : 256ull;
    if (g_img_bytes > trig_bytes) {
        evict_ent *ev = NULL; size_t nev = 0, ecap = 0;
        for (uint32_t i = 0; i < g_by_key.cap; i++) {
            vkimg_t *im = g_by_key.vals[i];
            if (!im || !im->packaged || im->gpu_w || im->wseq || im->novl || g_tex_frame <= im->used || g_tex_frame - im->used < cold_idle) continue;
            if (nev == ecap) { ecap = ecap ? ecap * 2 : 512; evict_ent *nw = realloc(ev, ecap * sizeof *ev); if (!nw) break; ev = nw; }
            ev[nev].used = im->used;
            memcpy(&ev[nev].k, g_by_key.keys + (size_t)i * g_by_key.klen, sizeof(akey));
            nev++;
        }
        if (nev) {
            qsort(ev, nev, sizeof *ev, evict_ent_cmp);
            for (size_t i = 0; i < nev && g_img_bytes > tgt_bytes && cold_ev < ev_cap; i++) {
                vkimg_t *o = nvn_hm_get(&g_by_key, &ev[i].k);
                if (!o || !o->packaged || o->gpu_w || o->wseq || o->novl) continue;
                uint64_t sz = o->gpu_bytes ? o->gpu_bytes : (o->size > 0 ? (uint64_t)o->size : 0);
                nvn_hm_del(&g_by_key, &ev[i].k);
                img_drop(o);
                g_img_evicted++;
                cold_ev++;
                cold_bytes += sz;
            }
        }
        free(ev);
    }
    uint64_t live_n = g_img_n, live_bytes = g_img_bytes, live_evicted = g_img_evicted;
    pthread_mutex_unlock(&g_img_mu);
    free(v);
    static uint64_t total; total += idle + lru;
    if (idle || lru) __atomic_fetch_add(&g_pkg_rel_gen, 1, __ATOMIC_RELEASE);
    if (rel_ev) VKLOG("images: reclaimed %llu finalized textures (%.1f MB freed; %llu live, %.0f MB left)", (unsigned long long)rel_ev, rel_bytes / 1048576.0, (unsigned long long)live_n, live_bytes / 1048576.0);
    if (cold_ev) VKLOG("images: evicted %llu cold packaged textures (%.1f MB freed; %llu live, %.0f MB left)", (unsigned long long)cold_ev, cold_bytes / 1048576.0, (unsigned long long)live_n, live_bytes / 1048576.0);
    if (g_tex_frame % 3000 == 0) VKLOG("images: %llu live, %.0f MB of textures, %llu evicted so far (a newer texture over their memory)", (unsigned long long)live_n, live_bytes / 1048576.0, (unsigned long long)live_evicted);
    if ((idle || lru) && (g_tex_frame % 3000 == 0 || lru)) VKLOG("packaged textures: %llu not drawn for %d presents and %llu least recently drawn released their write protection (%llu pages; %llu so far); %d protected runs",
                    (unsigned long long)idle, PKG_IDLE, (unsigned long long)lru, (unsigned long long)(nvn_dirty_released() - before), (unsigned long long)total, runs);
}
// The keys are gathered first, 64 a pass, then deleted (a delete rehashes the table): a rescan from the start after each delete went over the whole table once per image,
// under the lock the replay's texture lookups take, for each of the pools Pokémon Scarlet drops while a capture loads
void vk_tex_drop_pool(const void *pool) {   // the pool is finalized: its textures' images go once the GPU is done with them
    pthread_mutex_lock(&g_img_mu);
    uint64_t key = (uint64_t)(uintptr_t)pool;
    for (const imgpool *p; (p = nvn_hm_get(&g_pool_imgs, &key));) {
        vkimg_t *im = p->v[p->n - 1].im; nvn_hm_del(&g_by_key, &p->k[p->n - 1]); img_drop(im);
    }
    pthread_mutex_unlock(&g_img_mu);
}
// CPU-written textures (WriteTexels / a dirty first use): packaged from now on
static nvn_hmap g_cpu_written = {.klen = sizeof(uint64_t)}; static pthread_mutex_t g_cw_mu = PTHREAD_MUTEX_INITIALIZER;
void mtl_tex_cpu_written(const tex_t *t) { if (!t->serial) return; pthread_mutex_lock(&g_cw_mu); nvn_hm_put(&g_cpu_written, &t->serial, (void *)1); pthread_mutex_unlock(&g_cw_mu); }
// Linear textures (LINEAR) in a pool are their storage on the Switch: the CPU writes the pool memory and the GPU reads it (Metal's tex_linear makes them on the pool buffer).
// Hades II rasterizes its glyphs on the CPU into a 1024x1216 R8 IMAGE|LINEAR atlas (pool CPU_UNCACHED|GPU_CACHED, no flush, no WriteTexels) and decodes its Bink movies
// into linear planes: as GPU-only images of zeros all text, the title art and the movies were blank. A Vulkan image cannot be bound to the pool's memory (a dedicated
// AHardwareBuffer import, bound to its buffer), so each upload command buffer that a submission's draws need it in copies it from the pool buffer on the GPU (lin_copy).
// The packaged path (CPU upload, re-upload on written pages) is the fallback; as the only path the page faults of the CPU's writes cost Hades II about 120 a frame and
// 2 million while loading. Not LINEAR_RENDER_TARGET: the GPU draws into those, and a copy from storage would replace what it drew
static int linear_tex(const tex_t *t) { return t->pool && (t->d.flags & (NVN_TEXTURE_FLAGS_LINEAR | NVN_TEXTURE_FLAGS_LINEAR_RENDER_TARGET)) == NVN_TEXTURE_FLAGS_LINEAR; }
// lin_copy takes LINEAR_RENDER_TARGET textures too: Super Mario Bros. Wonder's CPU writes its sky's four 64x1 RGBA16F gradients straight into such textures (NVN flags 0x40)
// that nothing draws into, and as GPU-only images of zeros the sky drew diagonal bands of saturated colour over every level. What the GPU draws into one (gpu_w) stays, as for a
// cleared or copied linear texture, until the CPU writes its storage again. The packaged path (linear_tex) still leaves them out: a re-upload there would replace a drawing
static int linear_storage(const tex_t *t) { return t->pool && (t->d.flags & (NVN_TEXTURE_FLAGS_LINEAR | NVN_TEXTURE_FLAGS_LINEAR_RENDER_TARGET)); }
extern uint64_t g_up_gen;
static int lin_copy(vkimg_t *im, const tex_t *t, const vkfmt_t *f) {   // 1 = the image holds its storage as of this upload buffer
    const uint8_t *tmem = tex_mem(t);
    if (!tmem || !linear_storage(t) || im->levels != 1 || im->d != 1 || im->layers != 1 || f->bw > 1 || f->bh > 1 || !f->bpb || im->aspect != VK_IMAGE_ASPECT_COLOR_BIT) return 0;
    size_t stride = t->d.stride ? t->d.stride : (size_t)im->w * f->bpb; VkBuffer b; VkDeviceSize o; vkpool_t *p = NULL;
    uint64_t addr = (uint64_t)(uintptr_t)tmem, len = stride * (im->h - 1) + (uint64_t)im->w * f->bpb;
    if (stride % f->bpb || stride < (size_t)im->w * f->bpb || !vk_buf_pool_at(addr, 1, &b, &o, &p) || !p || o % f->bpb || p->hi <= addr) return 0;
    int split = len > p->hi - addr;
    if (split && len > (8ull << 20)) return 0;   // never allocate a large temporary just to join pool chunks
    // the GPU wrote it (a clear, a copy, a storage write): it holds that until the CPU writes its storage again, which its pages, set read-only, tell
    if (im->gpu_w && !im->lin_mem) { nvn_dirty_protect(tmem, len); im->lin_stamp = nvn_dirty_now(); im->lin_span = nvn_dirty_span(tmem, len); im->lin_mem = tmem; im->lin_len = len; return 1; }
    if (im->gpu_w) { if (!nvn_dirty_since_span(im->lin_span, tmem, len, im->lin_stamp)) return 1; nvn_dirty_release(im->lin_mem, im->lin_len); im->lin_mem = NULL; im->gpu_w = 0; im->lin_gen = 0; }
    VkCommandBuffer cb = vk_upload_cmd();
    if (im->lin_gen == g_up_gen) return 1;
    uint64_t old_gen = im->lin_gen; im->lin_gen = g_up_gen;
    if (split) {
        vk_scratch(len, 16, &b, &o);
        vk_barrier_transfer_before(cb);   // gather the game's range from its independent pool buffers
        if (!vk_buf_copy_chunks(cb, addr, len, b, o, 0)) { im->lin_gen = old_gen; return 0; }
        vk_barrier_transfer_after(cb);
        vk_barrier_transfer_before(cb);
        { static int n; if (n++ < 4) VKLOG("linear texture %ux%u crosses a pool chunk; gathered through scratch", im->w, im->h); }
    } else vk_barrier_transfer_before(cb);   // after the reads of earlier submissions
    if (im->layout != VK_IMAGE_LAYOUT_GENERAL) vk_tex_prepare(cb, im);
    VkBufferImageCopy r = {o, (uint32_t)(stride / f->bpb), 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {im->w, im->h, 1}};
    vkCmdCopyBufferToImage(cb, b, im->img, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
    return 1;
}
// A texture the CPU filled before its first use, as nxnative's tex_cpu_content (nvn_mtl.m) takes it: a sampled block-compressed texture (BC and ASTC are not colour-renderable, so
// data in its storage at first use is the CPU's), or an uncompressed 3D texture with none of the flags below (upstream 6a16b7d3, #1050: Xenoblade Chronicles 3's particle steering
// fields, 10x10x10 RGBA8 and RGBA16F, flags 0; as GPU textures of zeros every send-off particle moved along (-1, -1, -1)). It is made CPU-written: uploaded now, again when its pages
// change. The compressed case was missing here: Xenoblade Chronicles 3's particle sprites (the husks' 128x128 BC7 sRGB, flags 0) were images of zeros, so the particle
// pixel shader read alpha 0 and discarded every pixel (no red husk particles, no send-off ones). A pool the CPU cannot access is filled from its storage once in the same way, as the
// Mac's tex_init_fill does (the game cannot write it again). DM_NVN_STORAGE_FIRST_USE=0 turns this off
static int mem_any(const uint8_t *p, uint64_t n) {   // whether any byte is non-zero (stops at the first)
    uint64_t i = 0, v;
    for (; i + 8 <= n; i += 8) { memcpy(&v, p + i, 8); if (v) return 1; }
    for (; i < n; i++) if (p[i]) return 1;
    return 0;
}
// An uncompressed texture may alias a render target. Its CPU storage is not authoritative
// after the GPU wrote any overlapping image, even when this description is looked up for the first time.
static int cpu_storage_gpu_written(const tex_t *t) {
    int written = 0;
    uint64_t pk = (uint64_t)(uintptr_t)t->pool;
    int64_t tend = t->off + (int64_t)t->L.size;
    pthread_mutex_lock(&g_img_mu);
    const imgpool *p = nvn_hm_get(&g_pool_imgs, &pk);
    for (uint32_t i = 0; p && i < p->n; i++) {
        const vkimg_t *im = p->v[i].im;
        if (im->gpu_w && p->v[i].off < tend && t->off < p->v[i].end) { written = 1; break; }
    }
    pthread_mutex_unlock(&g_img_mu);
    return written;
}
static int cpu_content_tex(const tex_t *t, const vkfmt_t *f) {
    static int on = -1; if (on < 0) { const char *e = getenv("DM_NVN_STORAGE_FIRST_USE"); on = !e || atoi(e) != 0; }
    const uint8_t *tmem = tex_mem(t);
    if (!on || !t->pool || !tmem || t->has_layout || t->d.samples > 1) return 0;
    if ((t->pool->flags & NVN_MEMORY_POOL_FLAGS_VIRTUAL) && sparse_tex(t)) return 0;
    // On devices without BC support, vk_fmt replaces the host format with RGBA and clears
    // `compressed`; `dec` still identifies the guest storage as BC. Keep first-use decisions
    // based on the guest format, not the host's decoded upload representation.
    int source_compressed = f->compressed || f->dec;
    // COMPRESSIBLE leaves out what the GPU may render into, which a block-compressed format never is: there the flag says nothing about who wrote the storage. With the
    // profile's tex_cpu_uncached it does not leave such a texture out: Cardfight!! Vanguard Dear Days 2 sets the flag on every texture and copies its BC7 font arrays
    // (1024x1024, 4 to 18 layers) into CPU-uncached pools with no flush; left out, they were images of zeros and no text was drawn anywhere
    static int tex2d = -1; if (tex2d < 0) { const char *e = getenv("DM_NVN_CPU_TEX2D_FIRST_USE"); tex2d = e && atoi(e) != 0; }
    int is_cube = (t->d.target == NVN_TEXTURE_TARGET_CUBEMAP || t->d.target == NVN_TEXTURE_TARGET_CUBEMAP_ARRAY);
    int allow_comp = DM_GAME_TEX_CPU_UNCACHED && (source_compressed || is_cube || t->d.target == NVN_TEXTURE_TARGET_3D || tex2d);
    if (t->d.flags & ((allow_comp ? 0 : NVN_TEXTURE_FLAGS_COMPRESSIBLE) | NVN_TEXTURE_FLAGS_LINEAR | NVN_TEXTURE_FLAGS_LINEAR_RENDER_TARGET | NVN_TEXTURE_FLAGS_SPARSE)) return 0;
    // IMAGE (a render target or storage image) does not exclude a compressed texture: BC and ASTC are neither, so its bytes at first use are the CPU's.
    if (!source_compressed && (t->d.flags & NVN_TEXTURE_FLAGS_IMAGE)) return 0;
    // CPU-filled 2D tables need the same first upload as compressed/3D textures. NieR's
    // 256x16 RGBA8 LUT had 16,384 nonzero storage bytes but an all-black GPU image; its
    // final colour pass consequently erased an otherwise correct title image.
    // Off unless the profile sets DM_NVN_CPU_TEX2D_FIRST_USE=1: the alias walk and a wrong upload over render-target content stay out of other games.
    if (!source_compressed && t->d.target != 2 && !is_cube && !tex2d) return 0;
    if (!source_compressed && t->d.target != 2 &&
        (f->depth || f->stencil || (t->pool->flags & NVN_MEMORY_POOL_FLAGS_CPU_NO_ACCESS) ||
         (t->d.flags & (NVN_TEXTURE_FLAGS_DISPLAY | NVN_TEXTURE_FLAGS_VIDEO_DECODE)) || cpu_storage_gpu_written(t))) return 0;
    if (!mem_any(tmem, t->L.size)) return 0;
    static int n; if (n++ < 8) VKLOG("texture %ux%ux%u nvn format %#x at %p (pool flags %#x): the CPU filled it before its first use: uploaded from its storage", t->d.width, t->d.height, t->d.depth, t->d.format, (const void *)tmem, t->pool->flags);
    mtl_tex_cpu_written(t);
    return 1;
}
static int packaged_tex(const tex_t *t) {
    if (t->has_layout || linear_tex(t) || sparse_tex(t)) return 1;
    pthread_mutex_lock(&g_cw_mu); int r = nvn_hm_get(&g_cpu_written, &t->serial) != NULL; pthread_mutex_unlock(&g_cw_mu);
    return r;
}
void mtl_tex_init(const tex_t *t) { (void)t; }
// A released serial's mark goes once no queued job can still bind it: under asynchronous replay (nvn_jobs_queued, hle_nvn.c) a texture Finalized between submit and replay is still
// drawn by that submission, whose first use of it decides its content, and a mark deleted at once would have made it a GPU-only image of zeros there. The deletion waits for the
// replay of the first job queued after the release (vk_tex_release_drain, from vk_exec_reset); without a replay thread it is at once
uint64_t nvn_jobs_queued(void); uint64_t nvn_replaying_job(void);
typedef struct { uint64_t serial, seq; } cwrel_t;
static cwrel_t *g_cwrel; static int g_ncwrel, g_capcwrel;   // under g_cw_mu
typedef struct { akey k; uint64_t serial, seq; uint8_t keyed; } imgrel_t;
static imgrel_t *g_imgrel; static int g_nimgrel, g_capimgrel;   // under g_cw_mu
static void mark_img_released(const imgrel_t *r) {   // g_img_mu held (never inside g_cw_mu)
    vkimg_t *im = NULL;
    if (r->keyed) {
        im = nvn_hm_get(&g_by_key, &r->k);
        if (!im) {
            unsigned bit = texture_family_bit(r->k.d.format);
            if (bit) { akey fam = r->k; fam.family = 1; fam.d.format = texture_backing_format(r->k.d.format); im = nvn_hm_get(&g_by_key, &fam); }
        }
    } else {
        im = nvn_hm_get(&g_by_serial, &r->serial);
    }
    if (im) im->released = 1;
}
void mtl_tex_release(tex_t *t) {   // mark finalized textures so vk_tex_sweep reclaims VRAM once queued jobs finish
    if (!t || !t->serial) return;
    uint64_t seq = nvn_jobs_queued();
    imgrel_t ir; int has_ir = 0;
    if (t->d.target != NVN_TEXTURE_TARGET_BUFFER) {
        const vkfmt_t *f = vk_fmt(t->d.format);
        if (f) {
            has_ir = 1; ir.serial = t->serial; ir.seq = seq; ir.keyed = t->pool != NULL;
            if (ir.keyed) tex_akey(t, f, &ir.k); else memset(&ir.k, 0, sizeof ir.k);
        }
    }
    pthread_mutex_lock(&g_cw_mu);
    if (!seq) nvn_hm_del(&g_cpu_written, &t->serial);
    else if (nvn_hm_get(&g_cpu_written, &t->serial)) {
        if (g_ncwrel == g_capcwrel) { g_capcwrel = g_capcwrel ? 2 * g_capcwrel : 256; g_cwrel = realloc(g_cwrel, sizeof *g_cwrel * (size_t)g_capcwrel); if (!g_cwrel) die("[vk] texture release list allocation failed"); }
        g_cwrel[g_ncwrel++] = (cwrel_t){t->serial, seq};
    }
    if (has_ir && seq) {
        if (g_nimgrel == g_capimgrel) { g_capimgrel = g_capimgrel ? 2 * g_capimgrel : 256; g_imgrel = realloc(g_imgrel, sizeof *g_imgrel * (size_t)g_capimgrel); if (!g_imgrel) die("[vk] image release list allocation failed"); }
        g_imgrel[g_nimgrel++] = ir;
    }
    pthread_mutex_unlock(&g_cw_mu);
    if (has_ir && !seq) { pthread_mutex_lock(&g_img_mu); mark_img_released(&ir); pthread_mutex_unlock(&g_img_mu); }
}
void vk_tex_release_drain(void) {   // the replay thread, at each submission (vk_exec_reset): the releases made before the job being replayed was queued
    uint64_t job = nvn_replaying_job(); if (!job) return;
    imgrel_t stack_buf[64]; imgrel_t *ready = stack_buf; int nready = 0, capready = 64;
    pthread_mutex_lock(&g_cw_mu);
    int o = 0; for (int i = 0; i < g_ncwrel; i++) { if (g_cwrel[i].seq < job) nvn_hm_del(&g_cpu_written, &g_cwrel[i].serial); else g_cwrel[o++] = g_cwrel[i]; }
    g_ncwrel = o;
    o = 0;
    for (int i = 0; i < g_nimgrel; i++) {
        if (g_imgrel[i].seq < job) {
            if (nready == capready) {
                capready *= 2;
                imgrel_t *nw = (ready == stack_buf) ? malloc(sizeof *ready * (size_t)capready) : realloc(ready, sizeof *ready * (size_t)capready);
                if (!nw) die("[vk] image release drain allocation failed");
                if (ready == stack_buf) memcpy(nw, stack_buf, sizeof *ready * (size_t)nready);
                ready = nw;
            }
            ready[nready++] = g_imgrel[i];
        } else g_imgrel[o++] = g_imgrel[i];
    }
    g_nimgrel = o;
    pthread_mutex_unlock(&g_cw_mu);
    if (nready) {
        pthread_mutex_lock(&g_img_mu);
        for (int i = 0; i < nready; i++) mark_img_released(&ready[i]);
        pthread_mutex_unlock(&g_img_mu);
        if (ready != stack_buf) free(ready);
    }
}
int mtl_tex_gpu_owned(uint64_t serial) { (void)serial; return 0; }

// ---------------- views ----------------
typedef struct vview { VkImageView v; VkImageViewType type; VkFormat fmt; uint32_t lv0, nlv, ly0, nly; VkComponentMapping swz; VkImageAspectFlags aspect; int attach; VkImageUsageFlags usage; struct vview *next; } vview;   // attach: an attachment view (its usage differs from a sampling view's)
static nvn_hmap g_views = {.klen = sizeof(vkimg_t *)};   // vkimg_t* → vview list
static pthread_mutex_t g_view_mu = PTHREAD_MUTEX_INITIALIZER;
extern uint64_t g_tex_gen, g_view_drop_gen;
static void vk_tex_view_drop_all(vkimg_t *im) {
    pthread_mutex_lock(&g_view_mu);
    vview *v = nvn_hm_get(&g_views, &im);
    __atomic_fetch_add(&g_tex_gen, 1, __ATOMIC_RELEASE);
    __atomic_fetch_add(&g_view_drop_gen, 1, __ATOMIC_RELEASE);
    while (v) { vview *n = v->next; vk_defer_free_view(v->v); free(v); v = n; }
    if (im->full) { vk_defer_free_view(im->full); im->full = VK_NULL_HANDLE; }
    nvn_hm_del(&g_views, &im);
    pthread_mutex_unlock(&g_view_mu);
}
static VkComponentSwizzle swz_comp(int nvn) {   // NVN swizzle enum: 0 zero 1 one 2 R 3 G 4 B 5 A
    switch (nvn) { case 0: return VK_COMPONENT_SWIZZLE_ZERO; case 1: return VK_COMPONENT_SWIZZLE_ONE; case 2: return VK_COMPONENT_SWIZZLE_R; case 3: return VK_COMPONENT_SWIZZLE_G; case 4: return VK_COMPONENT_SWIZZLE_B; default: return VK_COMPONENT_SWIZZLE_A; }
}
static VkComponentSwizzle apply(VkComponentSwizzle outer, const VkComponentMapping *inner, VkComponentSwizzle self) {   // outer picks a channel of what inner produces
    if (outer == VK_COMPONENT_SWIZZLE_IDENTITY) outer = self;
    switch (outer) {
    case VK_COMPONENT_SWIZZLE_R: return inner->r == VK_COMPONENT_SWIZZLE_IDENTITY ? VK_COMPONENT_SWIZZLE_R : inner->r;
    case VK_COMPONENT_SWIZZLE_G: return inner->g == VK_COMPONENT_SWIZZLE_IDENTITY ? VK_COMPONENT_SWIZZLE_G : inner->g;
    case VK_COMPONENT_SWIZZLE_B: return inner->b == VK_COMPONENT_SWIZZLE_IDENTITY ? VK_COMPONENT_SWIZZLE_B : inner->b;
    case VK_COMPONENT_SWIZZLE_A: return inner->a == VK_COMPONENT_SWIZZLE_IDENTITY ? VK_COMPONENT_SWIZZLE_A : inner->a;
    default: return outer;
    }
}
static VkComponentMapping sample_swizzle(const VkComponentMapping *format, const tex_t *t, const view_t *v, int attachment) {
    if (attachment) return (VkComponentMapping){0};
    // NVN view selectors override texture selectors; both refer to the NVN
    // format's channels. Applying the texture first composes two selectors
    // and can turn a requested mask channel into a different component.
    int sw[4];
    if (v && v->set_swizzle) for (int c=0;c<4;c++) sw[c]=v->swz[c];
    else if (t->set_swz) for (int c=0;c<4;c++) sw[c]=(t->swz>>(3*c))&7;
    else return *format;
    return (VkComponentMapping){
        apply(swz_comp(sw[0]),format,VK_COMPONENT_SWIZZLE_R),
        apply(swz_comp(sw[1]),format,VK_COMPONENT_SWIZZLE_G),
        apply(swz_comp(sw[2]),format,VK_COMPONENT_SWIZZLE_B),
        apply(swz_comp(sw[3]),format,VK_COMPONENT_SWIZZLE_A)};
}
__thread VkFormat vk_view_fmt; __thread uint32_t vk_view_layers; __thread VkImageUsageFlags vk_view_usage;
VkImageView vk_tex_view(const tex_t *t, const view_t *vw, int dim, int arrayed, int as_attachment, vkimg_t **img_out) {
    return vk_tex_view_as(t, vw, dim, arrayed, as_attachment, img_out, 0);
}
// Whether a block-compressed image drawn into through a view of format vf (one texel a block) takes a stand-in (vk_tex_view_as, DM_VK_BC_DRAW = mode), and the
// stand-in's size in blocks. Only where every level is whole in blocks of the stand-in's own chain, and its levels fit that chain: a 32x32x16 BC4 image of 6 levels
// is an 8x8x16 stand-in of 5 at most (Vulkan's mipLevels limit, max(width, height, depth)), so it keeps the direct path. The image's format is BC the device
// samples, or BC it lacks that bcdec.comp decodes (BC1-BC5). A format both compressed and decoded on the host (vkfmt_t.dec on a compressed format: a BC format the
// host converts into another compressed one) holds neither the game's blocks nor texels the decode writes, so it keeps the direct path too
static int bc_standin_ok(const vkimg_t *im, const vkfmt_t *cf, const vkfmt_t *vf, int mode, uint32_t *bw_out, uint32_t *bh_out) {
    if (!mode || !(mode > 1 || im->vtype == VK_IMAGE_VIEW_TYPE_3D) || !cf || !vf || !(cf->compressed ? !cf->dec : vk_bc_gpu_decodes(cf)) || vf->compressed || !cf->bw || !cf->bh || cf->bpb != vf->bpb || im->samples > 1) return 0;
    uint32_t bw = (im->w + cf->bw - 1) / cf->bw, bh = (im->h + cf->bh - 1) / cf->bh;
    for (uint32_t l = 0; l < im->levels; l++) { uint32_t w = im->w >> l ? im->w >> l : 1, h = im->h >> l ? im->h >> l : 1;
        if ((w + cf->bw - 1) / cf->bw != (bw >> l ? bw >> l : 1) || (h + cf->bh - 1) / cf->bh != (bh >> l ? bh >> l : 1)) return 0; }
    uint32_t m = bw > bh ? bw : bh, full = 1; if (im->vtype == VK_IMAGE_VIEW_TYPE_3D && im->d > m) m = im->d;
    while (m >> full) full++;
    if (im->levels > full) return 0;
    *bw_out = bw; *bh_out = bh; return 1;
}
VkImageView vk_tex_view_as(const tex_t *t, const view_t *vw, int dim, int arrayed, int as_attachment, vkimg_t **img_out, VkFormat vfmt) {
    vkimg_t *im = vk_tex(t); if (img_out) *img_out = im;
    if (!im) return VK_NULL_HANDLE;
    if (as_attachment) { im->wseq = ++g_wseq; im->gpu_w = 1; } else if (im->novl) alias_check(im);
    vk_watch(im, as_attachment ? "attachment" : "sampled or image");
    if (!as_attachment) { void vk_texdump_note(vkimg_t *im); vk_texdump_note(im); }
    const vkfmt_t *f = vk_fmt(vw && vw->set_format ? vw->format : t->d.format); if (!f) f = vk_fmt(t->d.format);
    uint32_t lv0 = vw && vw->set_levels ? vw->base_level : 0;
    uint32_t nlv = vw && vw->set_levels ? vw->nlevels : 0;
    // Guest levels 0 and 1 share physical level 0. Remap both ends of a
    // partial view so it cannot sample one smaller mip beyond its range.
    if (im->bc_half && im->orig_levels > im->bc_half) {
        uint32_t sh = im->bc_half;
        if (lv0 >= sh) lv0 -= sh;
        else {
            if (nlv > 0) nlv = (nlv > (sh - lv0)) ? (nlv - (sh - lv0)) : 1u;
            lv0 = 0;
        }
    }
    if (lv0 >= im->levels) lv0 = im->levels - 1;
    if (!nlv || nlv > im->levels - lv0) nlv = im->levels - lv0;
    // a 3D image drawn into: the view's layers are depth slices of its level (the image is 2D-array compatible). Xenoblade Chronicles 3 renders its 16x16x16 colour grading
    // LUT one slice per pass through 2D views at layers 0-15; clamped to the image's one layer, every slice went to slice 0, and the graded title sky came out flat blue
    uint32_t nlay = as_attachment && im->vtype == VK_IMAGE_VIEW_TYPE_3D ? (im->d >> lv0 ? im->d >> lv0 : 1) : im->layers;
    uint32_t ly0 = vw && vw->set_layers ? vw->min_layer : 0, nly = vw && vw->set_layers ? vw->nlayers : nlay - ly0;
    if (ly0 >= nlay) ly0 = nlay - 1; if (!nly || ly0 + nly > nlay) nly = nlay - ly0;
    if (!as_attachment && im->pkg_sparse && im->pkg_mip_valid && lv0 < 32 && !(im->pkg_mip_valid & (1u << lv0))) {
        uint32_t first = (uint32_t)__builtin_ctz(im->pkg_mip_valid);
        if (first < im->levels && first > lv0) {
            nlv = (nlv > (first - lv0)) ? (nlv - (first - lv0)) : 1u;
            lv0 = first;
            if (nlv > im->levels - lv0) nlv = im->levels - lv0;
        }
    }
    // A block-compressed image drawn into through an uncompressed view of its block size (the game compresses on the GPU: one texel a block). Breath of the Wild
    // makes its 32x32x32 BC4 noise this way, each depth slice of each level through an RGBA16UI view; on Adreno 830 with Turnip 26.2.3 the image read back as zeros
    // in every slice and level afterwards, and the shaders that dissolve Link in a teleport by that noise discarded every pixel at once. With the stand-in it
    // holds noise (18,542 of its 18,744 bytes not zero) and he dissolves and comes back gradually. So such a pass draws into a stand-in in the view's format, the
    // image's size in blocks (bc_standin_ok): gfx_vk_exec.c bc_fill copies the level and layers it draws from the image into it before the pass, and bc_draw_back
    // copies them back as blocks after it, each through a buffer. DM_VK_BC_DRAW (start-up): 0 (default) draws into the image itself as before, 1 stands in for
    // 3D images, 2 for every block-compressed image. The same encoder is in other games (Super Mario 3D World + Bowser's Fury, Animal Crossing: New Horizons,
    // Captain Toad), so a profile turns it on where it was seen to help (Breath of the Wild's android.tsv); a player can try it on another with an env.txt line.
    // Where the device lacks BC the image holds texels decoded on the CPU (vkfmt_t.dec): the stand-in is seeded from guest memory (vk_bc_seed), and bc_draw_back
    // decodes its blocks into the image on the GPU (bc_decode_back)
    { static int mode = -1; if (mode < 0) { const char *e = getenv("DM_VK_BC_DRAW"); mode = e ? atoi(e) : 0; }
      const vkfmt_t *cf = vk_fmt(im->nvn_format); uint32_t bw = 0, bh = 0;
      if (as_attachment && vw && vw->set_format && bc_standin_ok(im, cf, f, mode, &bw, &bh)) {
          if (!im->bc_draw && !im->bc_tried) {
              im->bc_tried = 1;
              tex_t ct = *t; ct.d.format = vw->format; ct.d.width = (int)bw; ct.d.height = (int)bh;
              vkimg_t *d = img_new(&ct, f);
              if (d) { d->bc_of = im; im->bc_draw = d; if (cf->dec && (d->bc_tex = malloc(sizeof *t))) *d->bc_tex = *t; }
              static int n; if (n++ < 8) VKLOG("block-compressed image %ux%ux%u, %u levels (nvn format %#x), drawn into through views of format %#x: %s", im->w, im->h, im->d, im->levels, im->nvn_format, vw->format,
                                               d ? "its passes draw into a stand-in in blocks, filled from it before each and copied into it after (DM_VK_BC_DRAW)" : "the stand-in could not be made: drawn into itself"); }
          if (im->bc_draw) { im = im->bc_draw; im->bc_lv = lv0; im->bc_ly = ly0; im->bc_nly = nly; im->gpu_w = 1; if (img_out) *img_out = im; } } }
    int target = vw && vw->set_target ? vw->target : im->target;
    VkImageViewType type = vtype_of(target);
    // what the shader declares wins over the object's target (a 2D render target sampled as an array, a cube face read as 2D)
    if (dim != 0xff && !as_attachment) {
        VkImageViewType want = dim == 0 ? (arrayed ? VK_IMAGE_VIEW_TYPE_1D_ARRAY : VK_IMAGE_VIEW_TYPE_1D) : dim == 1 ? (arrayed ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D) :
                               dim == 2 ? VK_IMAGE_VIEW_TYPE_3D : dim == 3 ? (arrayed ? VK_IMAGE_VIEW_TYPE_CUBE_ARRAY : VK_IMAGE_VIEW_TYPE_CUBE) : type;
        if (want == VK_IMAGE_VIEW_TYPE_2D && type == VK_IMAGE_VIEW_TYPE_2D_ARRAY) nly = 1;
        if (want == VK_IMAGE_VIEW_TYPE_CUBE || want == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY) {
            // Returning a 2D view for a cube shader bypassed tex_desc_for's typed dummy. The saved creation flag also requires a square,
            // single-sample 2D image; having six layers alone is insufficient. When an array subview requests fewer than 6 layers (e.g. vw->nlayers == 1),
            // clamp to a valid cube / cube-array layer count inside the compatible image instead of failing to black dummy.
            if (!(im->cflags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) || im->layers < 6 || ly0 + 6 > im->layers) {
                VKRED_ONCE(106, "cube view refused: image %ux%ux%u layers %u cflags %#x, levels %u+%u range %u+%u type %d", im->w, im->h, im->d, im->layers, im->cflags, lv0, nlv, ly0, nly, want);
                return VK_NULL_HANDLE;
            }
            if (want == VK_IMAGE_VIEW_TYPE_CUBE) {
                nly = 6;
            } else {
                uint32_t avail = ((im->layers - ly0) / 6) * 6;
                nly = (nly < 6) ? 6 : (nly / 6) * 6;
                if (nly > avail) nly = avail;
            }
        } else {
            if (want == VK_IMAGE_VIEW_TYPE_3D && im->d == 1) want = type;
            if ((want == VK_IMAGE_VIEW_TYPE_1D || want == VK_IMAGE_VIEW_TYPE_1D_ARRAY) != (type == VK_IMAGE_VIEW_TYPE_1D || type == VK_IMAGE_VIEW_TYPE_1D_ARRAY)) want = type;
        }
        type = want;
    }
    if (as_attachment) { type = im->layers > 1 && nly > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : (im->vtype == VK_IMAGE_VIEW_TYPE_3D ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D); nlv = 1; }
    if (type == VK_IMAGE_VIEW_TYPE_2D || type == VK_IMAGE_VIEW_TYPE_1D || type == VK_IMAGE_VIEW_TYPE_3D) nly = 1;
    VkImageAspectFlags aspect = im->aspect;
    if (aspect == (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT) && !as_attachment)
        aspect = (!f->depth || t->stencil || (vw && vw->set_dsmode && vw->dsmode == 1)) ? VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_DEPTH_BIT;   // (STENCIL8 alone may be stored combined)
    VkComponentMapping swz = sample_swizzle(&f->swz,t,vw,as_attachment);
    VkFormat fmt = f->vk;
    const vkfmt_t *imf = vk_fmt(im->nvn_format);   // (a BC format decoded on the CPU counts as compressed: its view keeps the decoded image's format)
    // A block-compressed image drawn into through an uncompressed view of its block size (RGBA32UI over BC3: Mario Kart 8 Deluxe's reflection cubes, Tomodachi Life's Mii
    // face pictures) keeps the view's format: the image is BLOCK_TEXEL_VIEW_COMPATIBLE (img_new) for exactly that, one level and one layer a view. Given the image's own
    // BC3 format by the rule below, the attachment was a compressed view, which nothing can draw into: the Mii maker's alternative-face tiles stayed blank (Odin 3, 2026-11-14)
    int block_view = as_attachment && (im->cflags & VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT) && imf && imf->compressed && !imf->dec &&
                     !f->compressed && !f->dec && f->bpb == imf->bpb && nlv == 1 && nly == 1;
    if (!block_view && ((im->aspect & ~VK_IMAGE_ASPECT_COLOR_BIT) || (f->compressed || f->dec) != (imf->compressed || imf->dec) || (f->dec && f->dbpp != imf->dbpp))) fmt = im->fmt;   // depth views and block-size changes keep the image's format
    // a storage view in the integer class of the shader's declaration (vfmt, the caller's texel size): identity swizzle, as an image takes no channel mapping. Only where the
    // image allows it: its format list (fixed_fmt) names it, else the image is MUTABLE_FORMAT
    if (vfmt && !as_attachment && im->aspect == VK_IMAGE_ASPECT_COLOR_BIT && (!im->fixed_fmt || vfmt == im->fmt_cls[0] || vfmt == im->fmt_cls[1])) { fmt = vfmt; swz = (VkComponentMapping){0}; }
    if (im->fixed_fmt && fmt != im->fmt && fmt != srgb_twin(im->fmt) && fmt != im->fmt_cls[0] && fmt != im->fmt_cls[1]) { fmt = im->fmt; static int n; if (n++ < 8) VKLOG("[RED] view format %d of a format-listed image (%d, DM_VK_UBWC): the image's own used", f->vk, im->fmt); }
    pthread_mutex_lock(&g_view_mu);
    vview *head = nvn_hm_get(&g_views, &im);
    for (vview *v = head; v; v = v->next)
        if (v->type == type && v->fmt == fmt && v->lv0 == lv0 && v->nlv == nlv && v->ly0 == ly0 && v->nly == nly && v->aspect == aspect && v->attach == (as_attachment != 0) && !memcmp(&v->swz, &swz, sizeof swz)) { pthread_mutex_unlock(&g_view_mu); vk_view_fmt = fmt; vk_view_layers = nly; vk_view_usage = v->usage; return v->v; }
    VkImageViewUsageCreateInfo uci = {VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO, NULL, 0};
    VkFormatProperties fp; vkGetPhysicalDeviceFormatProperties(V.pd, fmt, &fp);
    uci.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (as_attachment) uci.usage = (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT ? VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT : 0) | (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT : 0);
    else if ((t->d.flags & NVN_TEXTURE_FLAGS_IMAGE) && (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT)) uci.usage |= VK_IMAGE_USAGE_STORAGE_BIT;
    VkImageViewCreateInfo ci = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, &uci, 0, im->img, type, fmt, swz, {aspect, lv0, nlv, ly0, nly}};
    VkImageView view; VkResult r = vkCreateImageView(V.dev, &ci, NULL, &view);
    if (r) { pthread_mutex_unlock(&g_view_mu); VKRED_ONCE(15, "vkCreateImageView failed (%d): type %d format %d levels %u+%u layers %u+%u of image %ux%ux%u", r, type, fmt, lv0, nlv, ly0, nly, im->w, im->h, im->layers); return VK_NULL_HANDLE; }
    vview *nv = calloc(1, sizeof *nv); *nv = (vview){view, type, fmt, lv0, nlv, ly0, nly, swz, aspect, as_attachment != 0, uci.usage, head};
    nvn_hm_put(&g_views, &im, nv);
    pthread_mutex_unlock(&g_view_mu);
    vk_view_fmt = fmt; vk_view_layers = nly; vk_view_usage = uci.usage;
    return view;
}

// ---------------- texture / sampler ID tables ----------------
// A registration as the replay of each submission sees it. NVN's texture pool is memory the GPU reads as it runs, and a game rewrites an ID once the work
// that used it is done; with the replay on its own thread (DM_NVN_ASYNC) a submission is replayed after the game has gone on, and Xenoblade Chronicles 3
// rewrites about 90 IDs a second with other textures: a frame replayed late drew with the next frame's textures (whole-screen garbage while the camera
// turned). So each registration keeps the number of replay jobs queued when it was made, and a job sees the newest one made before it was queued
// (nvn_jobs_queued / nvn_replaying_job, gfx/nvn/hle_nvn.c); without a replay thread that is always the newest. TREG_OLD older ones per ID, kept for IDs rewritten
enum { TREG_OLD = 3 };
typedef struct { tex_t t; view_t v; uint8_t ok, has_v; uint64_t seq; } treg_ver;
typedef struct { treg_ver cur; treg_ver *old; } treg_t;   // old: TREG_OLD earlier versions, newest first (allocated at the first rewrite)
static treg_t *g_treg; static int g_ntreg;
uint64_t g_tex_gen = 1;   // changes whenever a texture ID is registered again or views go (gfx_vk_exec.c's view cache)
uint64_t g_view_drop_gen = 1;   // changes only when views/images are destroyed (persistent descriptor pool rotation)
uint64_t g_pkg_rel_gen = 1;     // changes when vk_tex_sweep releases write protection on packaged textures
uint64_t g_samp_gen = 1;  // changes whenever a sampler ID is registered with other parameters (gfx_vk_exec.c samp_cached and the descriptor set memo)
static samp_par *g_sreg; static uint8_t *g_sreg_ok; static VkSampler *g_samp; static VkSampler *g_samp_unclamped; static int g_nsreg;
static int g_vk_tex_quality = 2;
// Samplers as a bind saw them. Super Mario Odyssey hands out sampler IDs from a cache of slots and registers a slot again with other parameters while a command
// buffer it has not submitted yet still binds that ID: the first pass of its bloom (a 400x228 chain, the level read chosen by the sampler's LOD range 0..0) bound a
// sampler that was then registered again as LOD 1..1 to 3..3, and read the chain's previous upsampled level. The bloom came out 2.7 times too strong for that frame:
// the glow around the moon flashed while the camera turned, in about 1% of frames (3 of 332 first passes; issue #42). Every registration that changes an ID's
// parameters counts (g_sregs), each bind records the count when it was made (mtl_samp_seq, hle_nvn.c), and a bind resolves its sampler to the newest version
// registered before it (vk_samp_at): SREG_OLD earlier versions are kept per ID. DM_NVN_SAMP_SNAP=0 (live, gfx_vk_exec.c): the newest, as before
enum { SREG_OLD = 3 };
typedef struct { samp_par p; uint64_t seq; } sreg_ver;
static uint64_t *g_sseq; static sreg_ver *g_sold; static uint64_t g_sregs;   // the current version's count, SREG_OLD older ones per ID (newest first)
uint64_t mtl_samp_seq(void) { return __atomic_load_n(&g_sregs, __ATOMIC_ACQUIRE); }
static pthread_mutex_t g_rmu = PTHREAD_MUTEX_INITIALIZER;
__attribute__((weak)) uint64_t nvn_jobs_queued(void) { return 0; }
__attribute__((weak)) uint64_t nvn_replaying_job(void) { return 0; }
void mtl_reg_tex(int tid, const tex_t *t, const view_t *v) {
    if (tid < 0) return;
    uint64_t seq = nvn_jobs_queued();
    pthread_mutex_lock(&g_rmu);
    if (tid >= g_ntreg) { int n = tid + 1024; g_treg = realloc(g_treg, n * sizeof *g_treg); memset(g_treg + g_ntreg, 0, (n - g_ntreg) * sizeof *g_treg); g_ntreg = n; }
    __atomic_fetch_add(&g_tex_gen, 1, __ATOMIC_RELEASE);
    treg_t *r = &g_treg[tid];
    if (r->cur.ok && seq) {   // keep the one replaced for the jobs queued before this registration
        if (!r->old) r->old = calloc(TREG_OLD, sizeof *r->old);
        if (r->old) { memmove(r->old + 1, r->old, sizeof *r->old * (TREG_OLD - 1)); r->old[0] = r->cur; }
    }
    r->cur.ok = t != NULL; if (t) r->cur.t = *t; r->cur.has_v = v != NULL; if (v) r->cur.v = *v; r->cur.seq = seq;
    pthread_mutex_unlock(&g_rmu);
}
void mtl_set_tex_pool_n(int n) { (void)n; }
static __thread treg_ver t_treg;   // the version a lookup found, copied (the table may be rewritten or grow meanwhile)
vkimg_t *vk_tex_by_id(int tid, const view_t **view_out, const tex_t **tex_out) {
    uint64_t job = nvn_replaying_job();
    pthread_mutex_lock(&g_rmu);
    const treg_ver *r = tid > 0 && tid < g_ntreg ? &g_treg[tid].cur : NULL;
    if (r && job && r->seq >= job && g_treg[tid].old)   // registered after this job was queued: the newest earlier one
        for (int k = 0; k < TREG_OLD; k++) { const treg_ver *o = &g_treg[tid].old[k]; if (!o->ok) break; r = o; if (o->seq < job) break; }
    int ok = r && r->ok; if (ok) t_treg = *r;
    pthread_mutex_unlock(&g_rmu);
    if (!ok) return NULL;
    if (view_out) *view_out = t_treg.has_v ? &t_treg.v : NULL; if (tex_out) *tex_out = &t_treg.t;
    return (vkimg_t *)1;   // presence only: the caller makes the view with vk_tex_view
}
static VkSamplerAddressMode wrap(int w) {
    switch (w) { case 1: return VK_SAMPLER_ADDRESS_MODE_REPEAT; case 6: return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT; case 2: case 3: return VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE;
                 case 4: case 5: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER; default: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE; }
}
static VkCompareOp cmp_op(int f) { return f >= 1 && f <= 8 ? (VkCompareOp)(f - 1) : VK_COMPARE_OP_ALWAYS; }   // NVN NEVER..ALWAYS = 1..8, Vulkan 0..7 in the same order
int dm_program_index(void);
static VkSampler make_sampler_ex(const samp_par *p, int unclamped) {
    VkSamplerCustomBorderColorCreateInfoEXT cb = {VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT};
    VkSamplerReductionModeCreateInfo rd = {VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO, NULL, p->reduction == 1 ? VK_SAMPLER_REDUCTION_MODE_MIN : p->reduction == 2 ? VK_SAMPLER_REDUCTION_MODE_MAX : VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE};
    VkSamplerCreateInfo ci = {VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, p->reduction ? &rd : NULL};
    ci.magFilter = p->magf ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    ci.minFilter = p->minf == 1 || p->minf == 3 || p->minf == 5 ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    ci.mipmapMode = p->minf == 4 || p->minf == 5 ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
    ci.addressModeU = wrap(p->ws); ci.addressModeV = wrap(p->wt); ci.addressModeW = wrap(p->wr);
    // Vulkan requires |mipLodBias| <= maxSamplerLodBias, maxLod >= minLod,
    // and the samplerAnisotropy feature for anisotropy (gated by V.max_aniso).
    // NVN's bias range is -16..15.99; no mipmap filter: level 0 only (GL's rule).
    float bias_limit = V.props.limits.maxSamplerLodBias;
    ci.mipLodBias = fminf(fminf(15.99f, bias_limit), fmaxf(fmaxf(-16, -bias_limit), p->lod_bias));
    ci.maxAnisotropy = fminf(V.max_aniso, fmaxf(1, floorf(p->aniso)));
    if ((vk_is_mali() || vk_is_adreno6xx()) && (DM_GAME_PROGRAM_ID & ~0xfffull) == 0x01005EA01C0FC000ull && dm_program_index() == 1) {
        float cap = vk_is_mali_low() ? 2.0f : 4.0f;
        if (ci.maxAnisotropy > cap) ci.maxAnisotropy = cap;
    }
    { const char *af = getenv("DM_VK_AF");
      if (af && *af && strcmp(af, "auto")) {
          float cap = fminf(V.max_aniso, fmaxf(1.0f, strtof(af, NULL)));
          if (ci.maxAnisotropy > cap) ci.maxAnisotropy = cap;
      } }
    ci.anisotropyEnable = ci.maxAnisotropy > 1;
    ci.compareEnable = p->cmp_mode == 1; ci.compareOp = cmp_op(p->cmp_func);
    ci.minLod = p->minf >= 2 ? fmaxf(0, p->lod_min) : 0;
    ci.maxLod = p->minf >= 2 ? fmaxf(ci.minLod, p->lod_max) : 0.25f;
    // Shadow Generations binds repeating samplers whose higher mip levels contain uninitialized/garbage bytes on Switch sparse uploads:
    // clamp 2D asset repeating samplers to mip 0, while keeping full LOD ranges for cubemaps, 3D light fields, and GPU-written targets (bloom/glow).
    if ((DM_GAME_PROGRAM_ID & ~0xfffull) == 0x01005EA01C0FC000ull &&
        dm_program_index() == 0 && !unclamped &&
        (p->ws == NVN_WRAP_MODE_REPEAT || p->ws == NVN_WRAP_MODE_MIRRORED_REPEAT ||
         p->wt == NVN_WRAP_MODE_REPEAT || p->wt == NVN_WRAP_MODE_MIRRORED_REPEAT)) {
        ci.minLod = 0.0f;
        ci.maxLod = 0.0f;
        ci.anisotropyEnable = VK_FALSE;
        ci.maxAnisotropy = 1.0f;
    } else if ((DM_GAME_PROGRAM_ID & ~0xfffull) == 0x01005EA01C0FC000ull && dm_program_index() == 0) {
        // Preserve the established Shadow policy for its non-repeating views.
        ci.anisotropyEnable = VK_FALSE;
        ci.maxAnisotropy = 1.0f;
    }
    // DM_VK_MIP_MAX=<level> (A/B): cap every sampler's chosen mip at this level (0 = always level 0). A ground plane seen at a shallow angle picks a very high mip;
    // if a material reads flat while its neighbours are detailed, this says whether the mip choice or the texture/UVs is at fault
    { static int mm = -2; if (mm < -1) { const char *e = getenv("DM_VK_MIP_MAX"); mm = e && *e ? atoi(e) : -1; }   // -2: not read, -1: unset
      if (mm >= 0) { if (ci.maxLod > (float)mm) ci.maxLod = (float)mm; if (ci.minLod > ci.maxLod) ci.minLod = ci.maxLod; if (ci.mipLodBias < 0) ci.mipLodBias = 0; } }   // (maxLod < minLod is invalid Vulkan usage)
    int border = ci.addressModeU == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER || ci.addressModeV == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER || ci.addressModeW == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    ci.borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
    if (border) {
        const float *b = p->border;
        if (b[0] == 0 && b[1] == 0 && b[2] == 0 && b[3] == 1) ci.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
        else if (b[0] == 1 && b[1] == 1 && b[2] == 1 && b[3] == 1) ci.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
        else if ((b[0] || b[1] || b[2] || b[3]) && V.has_custom_border) {
            ci.borderColor = VK_BORDER_COLOR_FLOAT_CUSTOM_EXT; memcpy(cb.customBorderColor.float32, b, 16); cb.format = VK_FORMAT_UNDEFINED;
            cb.pNext = (void *)ci.pNext; ci.pNext = &cb;
        }
    }
    VkSampler s; VkResult sr = vkCreateSampler(V.dev, &ci, NULL, &s);
    if (sr) {   // silent before: a sampler the driver refuses made the material that uses it sample with whatever the default binding gives (a flat colour)
        VKRED_ONCE(90, "vkCreateSampler failed (%d): filters %d/%d, mip %d, wrap %d/%d/%d, border %d, custom border %d, aniso %.1f (max %.1f), compare %d, lod %g..%g bias %g",
                   sr, ci.magFilter, ci.minFilter, ci.mipmapMode, ci.addressModeU, ci.addressModeV, ci.addressModeW, ci.borderColor, ci.pNext == &cb, p->aniso, V.max_aniso, ci.compareOp, ci.minLod, ci.maxLod, ci.mipLodBias);
        return VK_NULL_HANDLE; }
    return s;
}
static VkSampler make_sampler(const samp_par *p) { return make_sampler_ex(p, 0); }
volatile int g_vk_samp_log;   // DM_VK_SAMP_LOG=<n> (live, gfx_vk_exec.c x_read): the next n sampler registrations, in time order with the replay's lines
volatile int g_vk_samp_log_boot;   // the start-up value mtl_reg_samp took below, which x_read's first read must not arm a second time
void mtl_reg_samp(int sid, const samp_par *sp) {
    if (sid < 0) return;
    { static int once; if (!once) { once = 1; const char *e = getenv("DM_VK_SAMP_LOG"); if (e && atoi(e) > 0) g_vk_samp_log_boot = g_vk_samp_log = atoi(e); } }   // (games register samplers at start, before the replay's live switches are read)
    if (g_vk_samp_log > 0) { extern uint64_t g_tex_frame; g_vk_samp_log--; LOG("[vk] sampler registered: id %d lod %g..%g min %d wrap %d/%d/%d aniso %.1f compare %d border %.2f,%.2f,%.2f,%.2f (present %llu, thread %d)",
        sid, sp->lod_min, sp->lod_max, sp->minf, sp->ws, sp->wt, sp->wr, sp->aniso, sp->cmp_mode, sp->border[0], sp->border[1], sp->border[2], sp->border[3], (unsigned long long)g_tex_frame, (int)gettid()); }
    pthread_mutex_lock(&g_rmu);
    if (sid >= g_nsreg) { int n = sid + 256; g_sreg = realloc(g_sreg, n * sizeof *g_sreg); g_sreg_ok = realloc(g_sreg_ok, n); g_samp = realloc(g_samp, n * sizeof *g_samp);
        g_samp_unclamped = realloc(g_samp_unclamped, n * sizeof *g_samp_unclamped);
        g_sseq = realloc(g_sseq, n * sizeof *g_sseq); g_sold = realloc(g_sold, (size_t)n * SREG_OLD * sizeof *g_sold);
        memset(g_sreg_ok + g_nsreg, 0, n - g_nsreg); memset(g_samp + g_nsreg, 0, (n - g_nsreg) * sizeof *g_samp); memset(g_samp_unclamped + g_nsreg, 0, (n - g_nsreg) * sizeof *g_samp_unclamped); memset(g_sseq + g_nsreg, 0, (n - g_nsreg) * sizeof *g_sseq);
        memset(g_sold + (size_t)g_nsreg * SREG_OLD, 0, (size_t)(n - g_nsreg) * SREG_OLD * sizeof *g_sold); g_nsreg = n; }
    if (!g_sreg_ok[sid] || memcmp(&g_sreg[sid], sp, sizeof *sp)) {
        sreg_ver *o = g_sold + (size_t)sid * SREG_OLD;
        if (g_sreg_ok[sid]) { memmove(o + 1, o, sizeof *o * (SREG_OLD - 1)); o[0] = (sreg_ver){g_sreg[sid], g_sseq[sid]}; }
        g_sreg[sid] = *sp; g_sreg_ok[sid] = 1; g_samp[sid] = g_samp_unclamped[sid] = VK_NULL_HANDLE; g_sseq[sid] = __atomic_add_fetch(&g_sregs, 1, __ATOMIC_RELEASE); __atomic_fetch_add(&g_samp_gen, 1, __ATOMIC_RELEASE); }   // samplers are cached by parameters below
    pthread_mutex_unlock(&g_rmu);
}
static int samp_cache_slot(void) {
    return ((DM_GAME_PROGRAM_ID & ~0xfffull) == 0x01005EA01C0FC000ull && dm_program_index() == 1)
        ? __atomic_load_n(&g_vk_tex_quality, __ATOMIC_RELAXED) : 2;
}
void vk_tex_set_quality(int preset) {
    int p = preset < 0 ? 0 : preset > 2 ? 2 : preset;
    pthread_mutex_lock(&g_rmu);
    if (__atomic_load_n(&g_vk_tex_quality, __ATOMIC_RELAXED) != p) {
        __atomic_store_n(&g_vk_tex_quality, p, __ATOMIC_RELEASE);
        if (g_nsreg > 0) {
            if (g_samp) memset(g_samp, 0, (size_t)g_nsreg * sizeof *g_samp);
            if (g_samp_unclamped) memset(g_samp_unclamped, 0, (size_t)g_nsreg * sizeof *g_samp_unclamped);
        }
        __atomic_fetch_add(&g_samp_gen, 1, __ATOMIC_RELEASE);
    }
    pthread_mutex_unlock(&g_rmu);
}
static nvn_hmap g_samp_cache[3] = {{.klen = sizeof(samp_par)}, {.klen = sizeof(samp_par)}, {.klen = sizeof(samp_par)}};   // samp_par → VkSampler per quality preset (VkSamplers are never destroyed: few distinct parameter sets)
static nvn_hmap g_samp_cache_unclamped[3] = {{.klen = sizeof(samp_par)}, {.klen = sizeof(samp_par)}, {.klen = sizeof(samp_par)}};
static const samp_par *samp_at(int sid, uint64_t seq);
void vk_samp_describe_at(int sid, uint64_t seq, char *out, size_t n) {   // the registered parameters a bind made after seq registrations sees (traces; 0: the newest)
    pthread_mutex_lock(&g_rmu);
    if (sid > 0 && sid < g_nsreg && g_sreg_ok[sid]) { const samp_par *p = samp_at(sid, seq); snprintf(out, n, "sampler %d: wrap %d %d %d min %d mag %d lod %g..%g bias %g aniso %g cmp %d/%d red %d border %g %g %g %g", sid, p->ws, p->wt, p->wr,
        p->minf, p->magf, p->lod_min, p->lod_max, p->lod_bias, p->aniso, p->cmp_mode, p->cmp_func, p->reduction, p->border[0], p->border[1], p->border[2], p->border[3]); }
    else snprintf(out, n, "sampler %d: not registered (dummy)", sid);
    pthread_mutex_unlock(&g_rmu);
}
void vk_samp_describe(int sid, char *out, size_t n) { vk_samp_describe_at(sid, 0, out, n); }
static const samp_par *samp_at(int sid, uint64_t seq) {   // under g_rmu: the version a bind made after seq registrations sees; NULL when not registered
    if (sid <= 0 || sid >= g_nsreg || !g_sreg_ok[sid]) return NULL;
    if (!seq || g_sseq[sid] <= seq) return &g_sreg[sid];
    const sreg_ver *o = g_sold + (size_t)sid * SREG_OLD;
    for (int k = 0; k < SREG_OLD; k++) if (o[k].seq && o[k].seq <= seq) return &o[k].p;
    return &g_sreg[sid];   // older than what is kept: the newest
}
VkSampler vk_samp_at_ex(int sid, uint64_t seq, int nearest, int unclamped) {   // the sampler a bind made after seq registrations sees (gfx_vk_exec.c samp_for)
    pthread_mutex_lock(&g_rmu);
    VkSampler s = VK_NULL_HANDLE; const samp_par *q = samp_at(sid, seq);
    if (q) { samp_par p = *q; int qi = samp_cache_slot();
        if (nearest) { p.magf = 0; p.minf = p.minf == 1 ? 0 : p.minf == 3 || p.minf == 4 || p.minf == 5 ? 2 : p.minf; p.aniso = 1; p.reduction = 0; }
        nvn_hmap *hm = !nearest && unclamped ? &g_samp_cache_unclamped[qi] : &g_samp_cache[qi];
        if (!(s = nvn_hm_get(hm, &p)) && (s = make_sampler_ex(&p, !nearest && unclamped))) nvn_hm_put(hm, &p, s); }
    pthread_mutex_unlock(&g_rmu);
    return s;
}
VkSampler vk_samp_at(int sid, uint64_t seq, int nearest) { return vk_samp_at_ex(sid, seq, nearest, 0); }
VkSampler vk_samp_by_id(int sid) {
    pthread_mutex_lock(&g_rmu);
    VkSampler s = VK_NULL_HANDLE;
    if (sid > 0 && sid < g_nsreg && g_sreg_ok[sid]) {
        int qi = samp_cache_slot();
        s = g_samp[sid];
        if (!s) { s = nvn_hm_get(&g_samp_cache[qi], &g_sreg[sid]); if (!s) { s = make_sampler_ex(&g_sreg[sid], 0); if (s) nvn_hm_put(&g_samp_cache[qi], &g_sreg[sid], s); } g_samp[sid] = s; }
    }
    pthread_mutex_unlock(&g_rmu);
    return s;
}
VkSampler vk_samp_by_id_unclamped(int sid) {
    pthread_mutex_lock(&g_rmu);
    VkSampler s = VK_NULL_HANDLE;
    if (sid > 0 && sid < g_nsreg && g_sreg_ok[sid]) {
        int qi = samp_cache_slot();
        s = g_samp_unclamped[sid];
        if (!s) { s = nvn_hm_get(&g_samp_cache_unclamped[qi], &g_sreg[sid]); if (!s) { s = make_sampler_ex(&g_sreg[sid], 1); if (s) nvn_hm_put(&g_samp_cache_unclamped[qi], &g_sreg[sid], s); } g_samp_unclamped[sid] = s; }
    }
    pthread_mutex_unlock(&g_rmu);
    return s;
}
// The same sampler without filtering, for integer views: Maxwell reads integer texels unfiltered whatever the sampler says, while Vulkan forbids linear filtering of
// formats without SAMPLED_IMAGE_FILTER_LINEAR (Pokémon Legends: Arceus samples R8_UINT and R32_UINT views with trilinear samplers; the validation layer named them)
VkSampler vk_samp_by_id_nearest(int sid) {   // cached by its parameters, as the samplers themselves
    pthread_mutex_lock(&g_rmu);
    VkSampler s = VK_NULL_HANDLE;
    if (sid > 0 && sid < g_nsreg && g_sreg_ok[sid]) {
        int qi = samp_cache_slot();
        samp_par p = g_sreg[sid]; p.magf = 0; p.minf = p.minf == 1 ? 0 : p.minf == 3 || p.minf == 4 || p.minf == 5 ? 2 : p.minf; p.aniso = 1; p.reduction = 0;
        if (!(s = nvn_hm_get(&g_samp_cache[qi], &p)) && (s = make_sampler(&p))) nvn_hm_put(&g_samp_cache[qi], &p, s);
    }
    pthread_mutex_unlock(&g_rmu);
    return s;
}
VkSampler vk_dummy_sampler(void) {
    static VkSampler s; if (s) return s;
    samp_par p = {0}; p.magf = 1; p.minf = 1; p.lod_max = 1000; p.aniso = 1; s = make_sampler(&p); return s;
}
// ---------------- dummies: what an unbound slot reads (zeros) ----------------
VkImageView vk_dummy_view(int dim, int arrayed, int ms, int storage, int is_int) {
    static VkImageView cache[4][2][2][2][2]; static vkimg_t *imgs[4][2][2][2]; static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    int d = dim == 0 ? 0 : dim == 2 ? 2 : dim == 3 ? 3 : 1; arrayed = !!arrayed; ms = !!ms && d == 1; storage = !!storage; is_int = !!is_int;
    pthread_mutex_lock(&mu);
    VkImageView v = cache[d][arrayed][ms][storage][is_int];
    if (!v) {
        vkimg_t **pi = &imgs[d][ms][storage][is_int];
        if (!*pi) {
            tex_t t; memset(&t, 0, sizeof t); t.magic = MAGIC('T', 'E', 'X', 0); t.serial = 1;
            t.d.format = is_int ? 0x27 : 0x25; t.d.width = t.d.height = 1; t.d.depth = d == 3 ? 12 : 6; t.d.levels = 1; t.d.samples = ms ? 4 : 0;
            t.d.target = d == 0 ? 3 : d == 2 ? 2 : d == 3 ? 9 : ms ? 6 : 4; t.d.flags = storage ? NVN_TEXTURE_FLAGS_IMAGE : 0;
            if (d == 2) t.d.depth = 1;
            *pi = img_new(&t, vk_fmt(t.d.format));
            VkCommandBuffer cb = vk_upload_cmd(); vk_tex_prepare(cb, *pi);
            VkClearColorValue z = {{0}}; VkImageSubresourceRange rg = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, VK_REMAINING_ARRAY_LAYERS};
            if (!ms) vkCmdClearColorImage(cb, (*pi)->img, VK_IMAGE_LAYOUT_GENERAL, &z, 1, &rg);
        }
        vkimg_t *im = *pi;
        VkImageViewType type = d == 0 ? (arrayed ? VK_IMAGE_VIEW_TYPE_1D_ARRAY : VK_IMAGE_VIEW_TYPE_1D) : d == 2 ? VK_IMAGE_VIEW_TYPE_3D : d == 3 ? (arrayed ? VK_IMAGE_VIEW_TYPE_CUBE_ARRAY : VK_IMAGE_VIEW_TYPE_CUBE) : (arrayed ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D);
        uint32_t nly = type == VK_IMAGE_VIEW_TYPE_CUBE ? 6 : type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY ? 12 : arrayed ? im->layers : 1;
        VkImageViewCreateInfo ci = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, NULL, 0, im->img, type, im->fmt, {0}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, nly}};
        VKCHK(vkCreateImageView(V.dev, &ci, NULL, &v)); cache[d][arrayed][ms][storage][is_int] = v;
    }
    pthread_mutex_unlock(&mu);
    return v;
}
VkBufferView vk_dummy_tbuf(int storage) {
    static VkBufferView v[2]; static VkBuffer b; static VkDeviceMemory m; storage = !!storage;
    if (v[storage]) return v[storage];
    if (!b) {
        VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, 65536, VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE};
        VKCHK(vkCreateBuffer(V.dev, &bi, NULL, &b)); VkMemoryRequirements req; vkGetBufferMemoryRequirements(V.dev, b, &req);
        VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, req.size, vk_mem_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0)};
        VKCHK(vkAllocateMemory(V.dev, &ai, NULL, &m)); VKCHK(vkBindBufferMemory(V.dev, b, m, 0));
        void *p; VKCHK(vkMapMemory(V.dev, m, 0, VK_WHOLE_SIZE, 0, &p)); memset(p, 0, 65536);
    }
    VkBufferViewCreateInfo ci = {VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO, NULL, 0, b, VK_FORMAT_R32_UINT, 0, 65536};
    VKCHK(vkCreateBufferView(V.dev, &ci, NULL, &v[storage]));
    return v[storage];
}
// a buffer texture's texel buffer view over its pool (cached by texture contents: the registered copy).
// Vulkan 1.3 / VK_EXT_texel_buffer_alignment supports single-texel element alignment (uniform/storageTexelBufferOffsetSingleTexelAlignment),
// allowing buffer views to be created directly on the live GPU pool buffer (zero copy, same as Metal on iOS/macOS).
// Final Fantasy Resonance (Unreal Engine 5.6) binds its Niagara sprite particles' parameters (R32F, 44/36 elements: colours, sizes)
// at offsets 36 bytes past a multiple of Adreno's 64, computed by GPU compute shaders into the pool buffer.
// If the driver rejects the offset, a read-only view falls back to the CPU copy (vk_ubd_read) into aligned scratch, made per bind: it reads the bytes as last copied
// back, so parameters a compute shader wrote earlier in the same submission are stale there; a storage one keeps the dummy (its writes would go to the copy).
typedef struct { uint64_t mem, pool; uint32_t fmt, n; } tbkey;   // pool: the chunk's serial (vkpool_t.serial)
static nvn_hmap g_tbuf_cache = {.klen = sizeof(tbkey)}; static pthread_mutex_t g_tbuf_mu = PTHREAD_MUTEX_INITIALIZER;
// A pool chunk goes (gfx_vk_core.c mtl_pool_del): the views over its buffer leave the cache and are destroyed once the GPU is past the submission open or next (vk_defer_free_bview,
// listed before the buffer itself). Keyed by the serial they were never handed out again (a pool made at the same address has another serial), but never destroyed either: one
// VkBufferView and one entry per buffer texture bound from every pool ever made stayed for the life of the process (a game that makes and drops pools as it streams kept growing)
void vk_tbuf_drop_pool(uint64_t serial) {
    for (int n = 64; n == 64;) {   // 64 keys a pass (nvn_hm_del rehashes), the views destroyed outside the lock
        tbkey ks[64]; VkBufferView vs[64]; n = 0;
        pthread_mutex_lock(&g_tbuf_mu);
        for (uint32_t i = 0; i < g_tbuf_cache.cap && n < 64; i++) {
            if (!g_tbuf_cache.vals[i]) continue;
            memcpy(&ks[n], g_tbuf_cache.keys + (size_t)i * g_tbuf_cache.klen, sizeof ks[n]);
            if (ks[n].pool == serial) n++;
        }
        int nv = 0; for (int j = 0; j < n; j++) { VkBufferView v = nvn_hm_del(&g_tbuf_cache, &ks[j]); if (v) vs[nv++] = v; }
        pthread_mutex_unlock(&g_tbuf_mu);
        for (int j = 0; j < nv; j++) vk_defer_free_bview(vs[j]);
    }
}
VkBufferView vk_tbuf_view(const tex_t *t, int storage) {
    // keyed by the pool too: a pool finalized and another made at the same address has a new VkBuffer, and the old one's memory is freed once the GPU is past it. Keyed by address
    // alone, the view over the old buffer was handed out again and shaders read and wrote freed memory, which the kernel gives to newer buffers (Xenoblade Chronicles 3: the
    // allocator kept inside one of its memory pools had its tree bins overwritten during the opening movie, and malloc crashed at the next scene)
    vkpool_t *pl = t->mem ? vk_pool_of((uint64_t)(uintptr_t)t->mem, 1) : NULL;
    tbkey k = {(uint64_t)(uintptr_t)t->mem, pl ? pl->serial : 0, (uint32_t)t->d.format, t->d.width};
    pthread_mutex_lock(&g_tbuf_mu);
    VkBufferView v = nvn_hm_get(&g_tbuf_cache, &k);
    if (!v) {
        const vkfmt_t *f = vk_fmt(t->d.format); VkBuffer b; VkDeviceSize off = 0;
        VkDeviceSize al = V.props.limits.minTexelBufferOffsetAlignment;
        // The pool and scratch buffers carry both UNIFORM_TEXEL_BUFFER and STORAGE_TEXEL_BUFFER usage (POOL_USAGE), so both rules apply to every view
        // (VUID-VkBufferViewCreateInfo-buffer-02750 / -02751), whatever the descriptor kind; the cache key has no storage either, one view serves both kinds.
        // Single-texel alignment allows a multiple of min(alignment, texel size); without it only a multiple of the alignment itself. Take the stricter of the two.
        VkDeviceSize eu = V.tbuf_align_uniform ? V.tbuf_align_uniform : al;
        VkDeviceSize es = V.tbuf_align_storage ? V.tbuf_align_storage : al;
        VkDeviceSize sa = al; if (eu > sa) sa = eu; if (es > sa) sa = es;   // scratch copies satisfy both rules too
        uint64_t addr = (uint64_t)(uintptr_t)t->mem;
        VkDeviceSize n = f && f->bpb ? (VkDeviceSize)t->d.width * f->bpb : 0;
        vkpool_t *pl = NULL;
        int in = n && t->mem && vk_buf_pool_at(addr, 1, &b, &off, &pl) && pl && pl->hi > addr && n <= pl->hi - addr;
        // A guest NVN pool can be split into several Vulkan buffers (ZC_CHUNK). A texel-buffer
        // view cannot span those buffers, although the full range is still inside the guest pool.
        // Keep that distinction so read-only views can use the same CPU snapshot fallback as a
        // misaligned direct view, instead of treating valid pool memory as an unbound texture.
        int in_pool = in || (n && t->mem && mtl_addr(addr, n, NULL, NULL));
        if (in && f->bpb) {
            VkDeviceSize need_u = V.tbuf_single_uniform && f->bpb < eu ? f->bpb : eu;
            VkDeviceSize need_s = V.tbuf_single_storage && f->bpb < es ? f->bpb : es;
            VkDeviceSize need = need_u > need_s ? need_u : need_s;
            int ok_align = (off % need == 0);
            if (ok_align) {
                VkBufferViewCreateInfo ci = {VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO, NULL, 0, b, f->vk, off, (VkDeviceSize)t->d.width * f->bpb};
                if (!vkCreateBufferView(V.dev, &ci, NULL, &v)) {
                    nvn_hm_put(&g_tbuf_cache, &k, v);
                    if (off % al != 0) {
                        static unsigned nc; if (nc++ < 4) VKLOG("buffer texture at a misaligned offset (%llu, not a multiple of %llu; format %#x, %u elements): direct GPU buffer view created", (unsigned long long)off, (unsigned long long)al, t->d.format, t->d.width);
                    }
                } else {
                    v = VK_NULL_HANDLE;
                }
            }
        }
        if (!v && in_pool && !storage) {
            // The bind is already inside a render pass (prepare_draw begins it before stage_set): record no copy there, as Vulkan forbids it. The CPU copy the host used
            // before direct views is also the only single-buffer representation of a range split
            // across Vulkan chunks. GPU writes earlier in this submission are not visible here.
            VkDeviceSize so; VkBuffer sb; void vk_ubd_read(uint64_t a, uint64_t n, uint8_t *dst);
            uint8_t *p = vk_scratch(n, sa, &sb, &so); vk_ubd_read(addr, n, p);
            VkBufferViewCreateInfo ci = {VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO, NULL, 0, sb, f->vk, so, n};
            if (vkCreateBufferView(V.dev, &ci, NULL, &v)) v = VK_NULL_HANDLE; else vk_defer_free_bview(v);
            static unsigned nc; if (nc++ < 4) VKLOG("buffer texture (%#x, %u elements): read from a CPU copy (%s)", t->d.format, t->d.width,
                                                       in ? "direct Vulkan view unavailable" : "range crosses Vulkan pool chunks");
            pthread_mutex_unlock(&g_tbuf_mu); return v;   // (not cached: a copy of this bind's bytes)
        } else if (!v && in_pool && storage && !in) VKRED_ONCE(16, "storage buffer texture spans Vulkan pool chunks (format %#x, %u elements): no single Vulkan buffer view", t->d.format, t->d.width);
        else if (!v && in_pool) VKRED_ONCE(16, "storage buffer texture at an unusable offset: %llu, required alignment %llu (format %#x, %u elements): zeros", (unsigned long long)off, (unsigned long long)sa, t->d.format, t->d.width);
        else if (!v) VKRED_ONCE(16, "buffer texture not in a pool (format %#x, %u elements)", t->d.format, t->d.width);
    }
    pthread_mutex_unlock(&g_tbuf_mu);
    return v;
}
// A depth / stencil image read back by the CPU (mtl_read_texels) is copied aspect by aspect: a buffer copy of the depth aspect holds 2 bytes a texel (D16) or 4 (D32F; D24
// in the low 24 bits of 4) and one of the stencil aspect 1, tightly packed, whatever the combined texel's size. The guest's texels (bpb bytes each) are rebuilt from them:
// DEPTH32F_STENCIL8 the float, then the stencil byte, then 3 zero bytes (Maxwell's ZF32_X24S8); DEPTH24_STENCIL8 the depth's low 24 bits with the stencil in the top byte
// (the depth where the copy puts it, as before); STENCIL8 the stencil alone (also where it is kept in a combined image); DEPTH24 kept as D32F (a device without X8_D24
// attachments) back to 24-bit unorm; DEPTH16 and DEPTH32F as copied. Before, the depth aspect alone was copied at the guest's pitch: DEPTH32F_STENCIL8's 8-byte rows over
// 4-byte texels misread every row after the first (the rest stale scratch bytes), and STENCIL8 in a combined image read depth
static void ds_texels(int nvn_format, VkFormat host, const uint8_t *dep, const uint8_t *sten, size_t n, uint8_t *out) {
    for (size_t i = 0; i < n; i++) {
        uint32_t d = 0; if (dep) memcpy(&d, dep + (host == VK_FORMAT_D16_UNORM ? 2 : 4) * i, host == VK_FORMAT_D16_UNORM ? 2 : 4);
        uint8_t st = sten ? sten[i] : 0;
        switch (nvn_format) {
        case 0x31: out[i] = st; break;   // STENCIL8
        case 0x32: memcpy(out + 2 * i, &d, 2); break;   // DEPTH16
        case 0x33:   // DEPTH24
        case 0x35:   // DEPTH24_STENCIL8
            // A D32 fallback stores a float, including when stencil is present.
            if (host == VK_FORMAT_D32_SFLOAT || host == VK_FORMAT_D32_SFLOAT_S8_UINT) {
                float x; memcpy(&x, &d, 4);
                d = !(x > 0) ? 0 : x >= 1 ? 0xffffffu : (uint32_t)((double)x * 16777215.0 + 0.5);
            }
            d &= 0xffffffu;
            if (nvn_format == 0x35) d |= (uint32_t)st << 24;
            memcpy(out + 4 * i, &d, 4);
            break;
        case 0x36: memcpy(out + 8 * i, &d, 4); out[8 * i + 4] = st; memset(out + 8 * i + 5, 0, 3); break;   // DEPTH32F_STENCIL8
        default: memcpy(out + 4 * i, &d, 4); break;   // DEPTH32F
        }
    }
}
// CPU readback of texels (ReadTexels): the image copied to scratch memory by a submission of its own, waited for
void mtl_read_texels(const tex_t *t, unsigned level, unsigned layer0, const NVNcopyRegion *r, uint8_t *dst, size_t row, size_t img) {
    void mtl_sub_begin(void); uint64_t mtl_sub_commit(void); int mtl_wait(uint64_t, uint64_t);
    mtl_sub_begin();
    vkimg_t *im = vk_tex(t); const vkfmt_t *f = vk_fmt(t->d.format);
    size_t depth = r->depth ? r->depth : 1;
    if (!im || !f) { mtl_sub_commit(); for (size_t z = 0; z < depth; z++) for (int y = 0; y < r->height; y++) memset(dst + z * img + (size_t)y * row, 0, row); return; }
    if (f->dec) { VKRED_ONCE(17, "ReadTexels of a BC texture decoded on the CPU: zeros returned"); mtl_sub_commit(); for (size_t z = 0; z < depth; z++) for (int y = 0; y < (r->height + 3) / 4; y++) memset(dst + z * img + (size_t)y * row, 0, row); return; }
    unsigned bw = f->bw ? f->bw : 1, bh = f->bh ? f->bh : 1;
    size_t pitch = (size_t)((r->width + bw - 1) / bw) * f->bpb, rows = (r->height + bh - 1) / bh;
    int is3d = im->d > 1;
    if (!(im->aspect & VK_IMAGE_ASPECT_COLOR_BIT)) {   // depth / stencil: each aspect copied apart, then the guest's texels (ds_texels above)
        size_t n = (size_t)r->width * rows * depth, db = im->fmt == VK_FORMAT_D16_UNORM ? 2 : 4;
        int want_d = (im->aspect & VK_IMAGE_ASPECT_DEPTH_BIT) && t->d.format != 0x31, want_s = (im->aspect & VK_IMAGE_ASPECT_STENCIL_BIT) && (t->d.format == 0x31 || t->d.format == 0x35 || t->d.format == 0x36);
        VkBuffer db_b = VK_NULL_HANDLE, sb_b = VK_NULL_HANDLE; VkDeviceSize db_o = 0, sb_o = 0; uint8_t *dp = NULL, *sp = NULL;
        if (want_d) dp = vk_scratch(n * db, 16, &db_b, &db_o);
        if (want_s) sp = vk_scratch(n, 16, &sb_b, &sb_o);
        VkCommandBuffer cb = vk_cmd(); vk_tex_prepare(cb, im); vk_img_barrier_all(cb);
        for (int a = 0; a < 2; a++) { if (!(a ? sp : dp)) continue;
            VkBufferImageCopy c = {a ? sb_o : db_o, 0, 0, {a ? VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_DEPTH_BIT, level, is3d ? 0 : layer0 + (uint32_t)r->zoffset, is3d ? 1 : (uint32_t)depth},
                                   {r->xoffset, r->yoffset, is3d ? r->zoffset : 0}, {(uint32_t)r->width, (uint32_t)r->height, is3d ? (uint32_t)depth : 1}};
            vkCmdCopyImageToBuffer(cb, im->img, VK_IMAGE_LAYOUT_GENERAL, a ? sb_b : db_b, 1, &c); }
        mtl_wait(mtl_sub_commit(), ~0ull);
        uint8_t *line = malloc(pitch); if (!line) { for (size_t z = 0; z < depth; z++) for (size_t y = 0; y < rows; y++) memset(dst + z * img + y * row, 0, row); return; }
        for (size_t z = 0; z < depth; z++) for (size_t y = 0; y < rows; y++) { size_t k = (z * rows + y) * (size_t)r->width;
            ds_texels(t->d.format, im->fmt, dp ? dp + k * db : NULL, sp ? sp + k : NULL, (size_t)r->width, line); memcpy(dst + z * img + y * row, line, pitch < row ? pitch : row); }
        free(line); return;
    }
    VkBuffer sb; VkDeviceSize so; uint8_t *p = vk_scratch(pitch * rows * depth, 16, &sb, &so);
    VkCommandBuffer cb = vk_cmd(); vk_tex_prepare(cb, im); vk_img_barrier_all(cb);
    VkBufferImageCopy c = {so, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, level, is3d ? 0 : layer0 + (uint32_t)r->zoffset, is3d ? 1 : (uint32_t)depth},
                           {r->xoffset, r->yoffset, is3d ? r->zoffset : 0}, {(uint32_t)r->width, (uint32_t)r->height, is3d ? (uint32_t)depth : 1}};
    vkCmdCopyImageToBuffer(cb, im->img, VK_IMAGE_LAYOUT_GENERAL, sb, 1, &c);
    mtl_wait(mtl_sub_commit(), ~0ull);
    for (size_t z = 0; z < depth; z++) for (size_t y = 0; y < rows; y++) memcpy(dst + z * img + y * row, p + (z * rows + y) * pitch, pitch < row ? pitch : row);
}
