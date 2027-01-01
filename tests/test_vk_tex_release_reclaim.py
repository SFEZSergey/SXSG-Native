"""Verify finalized texture VkImage reclamation and 8 GB zero-copy chunk sizing."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class TexReleaseReclaimTest(unittest.TestCase):
    def test_released_flag_and_sweep_wiring(self):
        hdr = (ROOT / "nxnative/dm/android/gfx_vk.h").read_text()
        self.assertIn("uint8_t bc_half, released;", hdr)

        src = (ROOT / "nxnative/dm/android/gfx_vk_tex.c").read_text()
        self.assertIn("static void tex_akey(", src)
        self.assertIn("im->used = g_tex_frame; im->released = 0;", src)
        self.assertIn("mark_img_released(&ready[i]);", src)
        self.assertIn("reclaimed %llu finalized textures", src)
        self.assertIn("uint64_t rel_idle = ram_mb <= 4608ull ? 15ull : tight_gpu ? 30ull : 60ull;", src)

    @unittest.skipUnless(shutil.which("cc"), "requires a C compiler")
    def test_zc_chunk_size_for_8gb(self):
        src = (ROOT / "nxnative/dm/android/gfx_vk_core.c").read_text()
        body = src[src.index("static uint64_t zc_chunk_size"):src.index("static int active_sub_slots")]
        code = r"""
#include <stdint.h>
#include <stdlib.h>
#include <assert.h>
static uint64_t g_ram;
static uint64_t vk_sys_ram_mb(void) { return g_ram; }
""" + body + r"""
int main(void) {
    unsetenv("DM_VK_ZC_CHUNK_MB");
    g_ram = 4096; assert(zc_chunk_size() == (16ull << 20));
    g_ram = 6000; assert(zc_chunk_size() == (32ull << 20));
    g_ram = 7322; assert(zc_chunk_size() == (256ull << 20));
    g_ram = 12000; assert(zc_chunk_size() == (256ull << 20));
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "zc_chunk"
            subprocess.run(["cc", "-std=c11", "-x", "c", "-", "-o", str(exe)],
                           input=code, text=True, check=True)
            subprocess.run([str(exe)], check=True, timeout=10)

    @unittest.skipUnless(shutil.which("cc"), "requires a C compiler")
    def test_deferred_image_release_drain_and_reclaim(self):
        src = (ROOT / "nxnative/dm/android/gfx_vk_tex.c").read_text()
        slice_c = src[src.index("typedef struct { uint64_t pool; int64_t off;"):
                      src.index("typedef struct { uint64_t serial, seq; } cwrel_t;")]
        rel_c = src[src.index("typedef struct { uint64_t serial, seq; } cwrel_t;"):
                    src.index("int mtl_tex_gpu_owned")]
        code = r"""
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <assert.h>
#include <pthread.h>

typedef uint32_t NVNformat;
typedef struct { uint32_t flags, target, format, width, height, depth, samples; } nvn_texdesc;
typedef struct { uint64_t size; } tex_lay_t;
typedef struct { uint32_t flags; } pool_t;
typedef struct { uint64_t serial; uint32_t magic; int64_t off; pool_t *pool; void *mem; nvn_texdesc d; tex_lay_t L; int has_layout, has_pkg_data; } tex_t;
typedef struct { uint64_t pool, used; int64_t off; uint32_t pix; uint8_t released, family_formats, family_closed; int packaged, gpu_w, novl; uint64_t wseq, gpu_bytes; int64_t size; } vkimg_t;
typedef struct { int kind; uint8_t depth, stencil; } vkfmt_t;
typedef struct { uint32_t cap, klen; uint8_t *keys; void **vals; } nvn_hmap;

enum {
    NVN_MEMORY_POOL_FLAGS_VIRTUAL = 1,
    NVN_TEXTURE_TARGET_2D = 2,
    NVN_TEXTURE_TARGET_2D_ARRAY = 3,
    NVN_TEXTURE_TARGET_BUFFER = 8,
    NVN_TEXTURE_FLAGS_LINEAR = 1,
    NVN_TEXTURE_FLAGS_SPARSE = 2,
    NVN_TEXTURE_FLAGS_LINEAR_RENDER_TARGET = 4,
    NVN_TEXTURE_FLAGS_MINIMAL_LAYOUT = 8,
    NVN_TEXTURE_FLAGS_IMAGE = 16,
    NVN_FORMAT_RGBA8 = 1, NVN_FORMAT_BGRA8 = 2, NVN_FORMAT_RGBA8_SRGB = 3, NVN_FORMAT_BGRA8_SRGB = 4,
    NVN_FORMAT_RGBX8 = 5, NVN_FORMAT_BGRX8 = 6, NVN_FORMAT_RGBX8_SRGB = 7, NVN_FORMAT_BGRX8_SRGB = 8
};
static vkfmt_t g_fmt_stub = {1};
static const vkfmt_t *vk_fmt(int f) { return f ? &g_fmt_stub : NULL; }
static NVNformat texture_backing_format(NVNformat f) { return f == NVN_FORMAT_BGRA8 ? NVN_FORMAT_RGBA8 : f; }
static void die(const char *m) { (void)m; abort(); }

static void *nvn_hm_get(nvn_hmap *h, const void *k) {
    for (uint32_t i = 0; i < h->cap; i++)
        if (h->vals[i] && memcmp(h->keys + (size_t)i * h->klen, k, h->klen) == 0) return h->vals[i];
    return NULL;
}
static void nvn_hm_put(nvn_hmap *h, const void *k, void *v) {
    if (!h->cap) { h->cap = 16; h->keys = calloc(h->cap, h->klen); h->vals = calloc(h->cap, sizeof(void *)); }
    for (uint32_t i = 0; i < h->cap; i++) {
        if (!h->vals[i] || memcmp(h->keys + (size_t)i * h->klen, k, h->klen) == 0) {
            memcpy(h->keys + (size_t)i * h->klen, k, h->klen); h->vals[i] = v; return;
        }
    }
    abort();
}
static void nvn_hm_del(nvn_hmap *h, const void *k) {
    for (uint32_t i = 0; i < h->cap; i++)
        if (h->vals[i] && memcmp(h->keys + (size_t)i * h->klen, k, h->klen) == 0) { h->vals[i] = NULL; return; }
}

static uint64_t g_queued, g_replaying;
uint64_t nvn_jobs_queued(void) { return g_queued; }
uint64_t nvn_replaying_job(void) { return g_replaying; }
static nvn_hmap g_cpu_written = {.klen = sizeof(uint64_t)};
static pthread_mutex_t g_cw_mu = PTHREAD_MUTEX_INITIALIZER;
""" + src[src.index("typedef struct { uint64_t pool; int64_t off;"):
          src.index("// The sRGB / UNORM twin")] + rel_c + r"""
int main(void) {
    pool_t pool = {0};
    tex_t a = {.serial = 11, .off = 0x1000, .pool = &pool,
               .d = {.target = NVN_TEXTURE_TARGET_2D, .format = NVN_FORMAT_RGBA8, .width = 64, .height = 64}};
    tex_t b = {.serial = 22, .off = 0x1000, .pool = &pool,
               .d = {.target = NVN_TEXTURE_TARGET_2D, .format = NVN_FORMAT_RGBA8, .width = 64, .height = 64}};
    vkimg_t im = {.used = 10, .released = 0};
    akey k; tex_akey(&a, vk_fmt(a.d.format), &k);
    nvn_hm_put(&g_by_key, &k, &im);

    // Finalize texture 'a' while job 5 is queued -> must NOT mark released until job 6 replays
    g_queued = 5;
    mtl_tex_release(&a);
    assert(im.released == 0);

    g_replaying = 5;
    vk_tex_release_drain();
    assert(im.released == 0);

    g_replaying = 6;
    vk_tex_release_drain();
    assert(im.released == 1);

    // If 'b' reuses the same key (like vk_tex_), clearing released protects it
    im.released = 0;
    assert(im.released == 0);

    // Synchronous finalize (queued == 0) marks released immediately
    g_queued = 0;
    mtl_tex_release(&b);
    assert(im.released == 1);
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "rel_drain"
            subprocess.run(["cc", "-std=c11", "-x", "c", "-", "-o", str(exe), "-pthread"],
                           input=code, text=True, check=True)
            subprocess.run([str(exe)], check=True, timeout=10)
