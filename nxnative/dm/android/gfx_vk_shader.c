// Android port, Vulkan backend: the game's shaders (see gfx_vk.h).
// The bundle (written by dm/android/tools/shader_vk.py; its format in dm/android/tools/dmsv.py) is mapped read-only: entries sorted by key, each the SPIR-V of one Switch
// shader and its binary reflection. Version 2 stores each SPIR-V module as one zstd frame (dm/third_party/zstd), decompressed when the shader is first made (bundle_spv).
// The translator numbers every stage's bindings from 0 in set 0; at module creation each stage's bindings move to a set of its own (vertex 0, fragment 1,
// geometry 2, tessellation 3 / 4; compute 0) by rewriting the DescriptorSet decorations, so a program's stages never collide.
#include "gfx_vk.h"
#include "nvn_hmap.h"
#include "zstd.h"
#include "vk_spv_vertex.h"
#include <CommonCrypto/CommonDigest.h>
#include <fcntl.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

// spv_size: 0 = the SPIR-V is stored as it is (spv_len bytes; every version 1 entry), else a zstd frame of spv_len bytes that decompresses to spv_size (version 2)
typedef struct __attribute__((packed)) { uint64_t key; uint32_t stage, spv_off, spv_len, refl_off, refl_len, spv_size; } bent;
static const uint8_t *g_bundle; static uint32_t g_nent; static const bent *g_ent;
static int g_bundle_vs_reads_mem = -1;
// Validate only the index before publishing pointers into the mapping. Payloads
// and reflection headers stay untouched until their shader is requested.
void vk_shaders_open(const char *path) {
    int fd = open(path, O_RDONLY | O_CLOEXEC); struct stat st;
    if (fd < 0 || fstat(fd, &st)) { if (getenv("DM_GL_ACTIVE")) VKLOG("no shader bundle at %s: an OpenGL ES game (gl_android.c) needs none", path);
                                    else VKLOG("[RED] no shader bundle at %s: nothing will be drawn", path); if (fd >= 0) close(fd); return; }
    const uint8_t *b = st.st_size >= 12 ? mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0) : MAP_FAILED; close(fd);
    if (b == MAP_FAILED || memcmp(b, "DMSV", 4)) { VKLOG("[RED] %s is not a shader bundle", path); if (b != MAP_FAILED) munmap((void *)b, (size_t)st.st_size); return; }
    uint32_t ver, n, nz = 0, bad = 0; memcpy(&ver, b + 4, 4); memcpy(&n, b + 8, 4); const bent *t = (const bent *)(b + 12); uint64_t sz = (uint64_t)st.st_size, raw = 0, stored = 0;
    if (ver < 1 || ver > 2) { VKLOG("[RED] %s: shader bundle version %u, this host reads 1 and 2: nothing will be drawn", path, ver); munmap((void *)b, (size_t)sz); return; }
    uint64_t table_end = 12 + 32ull * n;
    if (table_end > sz) bad = 1;
    else for (uint32_t i = 0; i < n; i++) { const bent *e = &t[i];
        if (e->stage > 5 || (i && e->key <= t[i - 1].key) || (ver == 1 && e->spv_size) ||
            e->spv_off < table_end || (uint64_t)e->spv_off + e->spv_len > sz ||
            e->refl_off < table_end || (uint64_t)e->refl_off + e->refl_len > sz || e->refl_len < 20) { bad++; continue; }
        raw += e->spv_size ? e->spv_size : e->spv_len; stored += e->spv_len; nz += e->spv_size != 0; }
    if (bad) { VKLOG("[RED] %s: invalid shader index (%u bad records, %u shaders, %llu bytes): nothing will be drawn", path, bad, n, (unsigned long long)sz); munmap((void *)b, (size_t)sz); return; }
    g_bundle = b; g_nent = n; g_ent = t;
    __atomic_store_n(&g_bundle_vs_reads_mem, -1, __ATOMIC_RELEASE);
    if (vk_sys_ram_mb() <= 9216ull) madvise((void *)b, (size_t)sz, MADV_RANDOM);
    VKLOG("shader bundle %s: version %u, %u shaders (%u zstd-compressed), %.1f MB; SPIR-V %.1f MB stored, %.1f MB decompressed", path, ver, n, nz, sz / 1048576.0, stored / 1048576.0, raw / 1048576.0);
}
static void bundle_open_once(void) {
    const char *p = getenv("DM_VK_SHADERS"); char buf[1024];
    if (!p) { const char *r = getenv("DM_ROOT"); snprintf(buf, sizeof buf, "%s/shaders.dmsv", r ? r : "."); p = buf; }
    vk_shaders_open(p);
}
// once, and every caller waits until it is open: the replay and the prewarm threads both look shaders up at start, and a lookup that ran before the bundle
// was open cached its shader as missing for good (every draw skipped as "no program" in some runs)
static void bundle_auto(void) { static pthread_once_t once = PTHREAD_ONCE_INIT; pthread_once(&once, bundle_open_once); }
int vk_shader_keys(uint32_t stage, uint64_t *out, int max) {   // the bundle's shaders of one stage (gfx_vk_exec.c compute_warm)
    bundle_auto(); int n = 0;
    for (uint32_t i = 0; i < g_nent && n < max; i++) { uint32_t st; memcpy(&st, &g_ent[i].stage, 4); if (st == stage) memcpy(&out[n++], &g_ent[i].key, 8); }
    return n;
}
static const bent *find(uint64_t key) {
    uint32_t lo = 0, hi = g_nent;
    while (lo < hi) { uint32_t m = (lo + hi) / 2; uint64_t k; memcpy(&k, &g_ent[m].key, 8); if (k < key) lo = m + 1; else hi = m; }
    if (lo < g_nent) { uint64_t k; memcpy(&k, &g_ent[lo].key, 8); if (k == key) return &g_ent[lo]; }
    return NULL;
}
int vk_shader_stage(uint64_t key) { bundle_auto(); const bent *e = g_bundle ? find(key) : NULL; return e ? (int)e->stage : -1; }   // the NVN stage the bundle has this shader as
static int bind_reads_mem_vs(uint8_t k) {
    return k == RK_SBUF || k == RK_UBO_PTR || k == RK_SBUF_UBO || k == RK_TEX || k == RK_TBUF ||
           k == RK_IMG || k == RK_IMG_TBUF || k == RK_TEX_C2A || k == RK_TEX_UBO ||
           k == RK_TBUF_UBO || k == RK_IMG_UBO || k == RK_TEXD || k == RK_UNKNOWN;
}
static int bent_vs_reads_mem(const bent *e) {
    uint32_t roff = 0, rlen = 0;
    memcpy(&roff, &e->refl_off, 4); memcpy(&rlen, &e->refl_len, 4);
    if (rlen < 20) return 1;
    const uint8_t *r = g_bundle + roff; uint32_t nbind = 0; memcpy(&nbind, r, 4);
    if (20 + 20ull * nbind > rlen) return 1;
    const dmsv_bind *b = (const dmsv_bind *)(r + 20);
    for (uint32_t i = 0; i < nbind; i++) if (bind_reads_mem_vs(b[i].kind)) return 1;
    return 0;
}
int vk_bundle_any_vs_reads_mem(void) {
    bundle_auto();
    int v = __atomic_load_n(&g_bundle_vs_reads_mem, __ATOMIC_ACQUIRE);
    if (v >= 0) return v;
    if (!g_bundle) return 1;
    int any = 0;
    for (uint32_t i = 0; i < g_nent; i++) {
        uint32_t st = 0; memcpy(&st, &g_ent[i].stage, 4);
        if (st == 0 && bent_vs_reads_mem(&g_ent[i])) { any = 1; break; }
    }
    __atomic_store_n(&g_bundle_vs_reads_mem, any, __ATOMIC_RELEASE);
    return any;
}
int vk_shader_vs_reads_mem_key(uint64_t key) {
    bundle_auto();
    const bent *e = g_bundle ? find(key) : NULL;
    if (!e) return 0;
    uint32_t st = 0; memcpy(&st, &e->stage, 4);
    return st == 0 ? bent_vs_reads_mem(e) : 0;
}
// A shader's SPIR-V as the host's own copy (patched at module creation, then kept for the variants: vkshader_t spv), copied out of the mapping or decompressed from its zstd
// frame. Called outside g_sh_mu: the replay thread looks its shaders up under that lock while the prewarm threads make theirs. Decompression contexts (94 KB each) are kept
// for the next shader, one per thread decompressing at once. NULL, logged, when the module is not SPIR-V of its entry's length
static ZSTD_DCtx *g_dctx[8]; static int g_ndctx; static pthread_mutex_t g_dctx_mu = PTHREAD_MUTEX_INITIALIZER;
static uint64_t g_unz_n, g_unz_bytes, g_unz_ns;   // modules decompressed, their bytes, the time it took (the log line at 64, 128, 256 ...)
static uint32_t *bundle_spv(const bent *e, uint32_t *nw) {
    uint32_t n = e->spv_size ? e->spv_size : e->spv_len, *w = n >= 20 && !(n & 3) ? malloc(n) : NULL; size_t r = n; char why[96] = "";
    if (w && !e->spv_size) memcpy(w, g_bundle + e->spv_off, n);
    else if (w) {
        struct timespec a, b; clock_gettime(CLOCK_MONOTONIC, &a);
        ZSTD_DCtx *dc = NULL; pthread_mutex_lock(&g_dctx_mu); if (g_ndctx) dc = g_dctx[--g_ndctx]; pthread_mutex_unlock(&g_dctx_mu);
        if (!dc) dc = ZSTD_createDCtx();
        r = dc ? ZSTD_decompressDCtx(dc, w, n, g_bundle + e->spv_off, e->spv_len) : 0;   // checks the frame's checksum too
        pthread_mutex_lock(&g_dctx_mu); if (dc && g_ndctx < 8) { g_dctx[g_ndctx++] = dc; dc = NULL; } pthread_mutex_unlock(&g_dctx_mu); ZSTD_freeDCtx(dc);
        clock_gettime(CLOCK_MONOTONIC, &b);
        uint64_t k = __atomic_add_fetch(&g_unz_n, 1, __ATOMIC_RELAXED), by = __atomic_add_fetch(&g_unz_bytes, n, __ATOMIC_RELAXED),
                 ns = __atomic_add_fetch(&g_unz_ns, (uint64_t)((b.tv_sec - a.tv_sec) * 1000000000ll + (b.tv_nsec - a.tv_nsec)), __ATOMIC_RELAXED);
        if (k >= 64 && !(k & (k - 1))) VKLOG("shaders: %llu decompressed so far, %.1f MB of SPIR-V in %.1f ms", (unsigned long long)k, by / 1048576.0, ns / 1e6);
    }
    if (!w) snprintf(why, sizeof why, "%u bytes of SPIR-V in its entry, not a module", n);
    else if (ZSTD_isError(r)) snprintf(why, sizeof why, "its SPIR-V does not decompress (zstd error %d, zstd_errors.h)", (int)ZSTD_getErrorCode(r));
    else if (r != n) snprintf(why, sizeof why, "its SPIR-V decompresses to %zu bytes, its entry says %u", r, n);
    else if (w[0] != 0x07230203) snprintf(why, sizeof why, "not SPIR-V (first word %#x)", w[0]);
    else if (w[4]) snprintf(why, sizeof why, "invalid SPIR-V schema %u", w[4]);
    else if (w[1] < 0x10000 || w[1] > 0x10300 || (w[1] & 0xff)) snprintf(why, sizeof why, "unsupported SPIR-V version %#x", w[1]);
    // Our translator emits SPIR-V 1.3 for Vulkan 1.1; check framing before any
    // runtime patcher walks instructions. This is not semantic spirv-val.
    if (!*why) for (uint32_t at = 5; at < n / 4;) {
        uint32_t count = w[at] >> 16;
        if (!count || count > n / 4 - at) { snprintf(why, sizeof why, "invalid SPIR-V instruction at word %u", at); break; }
        at += count;
    }
    if (*why) { VKLOG("[RED] shader %016llx: %s: left out as if missing", (unsigned long long)e->key, why); free(w); return NULL; }
    *nw = n / 4; return w;
}

// Run-time capture: a shader a draw needs that the bundle does not have is saved as DM_ROOT/captured_shaders/<key>.bin ("DMSC", u32 control length, u32 code length, the control
// section as its key hashed it, the code area), and the porter translates the folder into the bundle at the next port (porter/pipeline.py, shader_vk.py --capture).
// Xenoblade Chronicles 3 sets hundreds of programs whose code is in no game file (GLSLC outputs of its Firehawk effects, and vertex / pixel shaders of models: a machine near
// the camera in Everlight Plain drew as a black silhouette, its depth pre-pass drawn and its G-buffer draw skipped); 51 of them in the opening and the first field.
// The game may free a control section once SetShaders returns, so SetShaders keeps a copy of each one the bundle lacks (shader_set); the file is written only when a draw misses
// the key (vk_shader_missing) and the code area then still hashes to it
typedef struct { uint64_t key, data; uint32_t nctl, ncode; uint8_t *ctl; } pend_t;
enum { NPEND = 4096 };
static pend_t g_pend[NPEND]; static unsigned g_npend; static pthread_mutex_t g_pend_mu = PTHREAD_MUTEX_INITIALIZER;
static void shader_set(const uint8_t k[8], const void *control, uint64_t data, uint32_t ncode) {
    uint64_t key = 0; for (int i = 0; i < 8; i++) key = key << 8 | k[i];
    if (!key || !control || !data || !ncode || ncode >= (1u << 24) || vk_shader_stage(key) >= 0) return;
    uint32_t nctl = 0x880, own; memcpy(&own, (const uint8_t *)control + 0x20, 4); if (own >= 0x760 && own < 0x880) nctl = own;   // as hle_nvn.c keys_hash
    uint8_t *c = malloc(nctl); if (!c) return; memcpy(c, control, nctl);
    pthread_mutex_lock(&g_pend_mu);
    pend_t *p = &g_pend[g_npend++ % NPEND]; free(p->ctl); *p = (pend_t){key, data, nctl, ncode, c};   // the oldest goes: a draw needs a program soon after it is set
    pthread_mutex_unlock(&g_pend_mu);
}
__attribute__((constructor)) static void shader_set_on(void) { extern void (*g_nvn_on_shader)(const uint8_t *, const void *, uint64_t, uint32_t); g_nvn_on_shader = shader_set; }
void vk_shader_missing(uint64_t key) {
    pend_t p = {0};
    pthread_mutex_lock(&g_pend_mu);
    for (unsigned i = 0; i < NPEND && i < g_npend; i++) if (g_pend[i].key == key && g_pend[i].ctl) { p = g_pend[i]; p.ctl = malloc(p.nctl); if (p.ctl) memcpy(p.ctl, g_pend[i].ctl, p.nctl); break; }
    pthread_mutex_unlock(&g_pend_mu);
    if (!p.ctl) { VKLOG("[RED] shader %016llx is not in the bundle (and was not set while the capture could see it)", (unsigned long long)key); return; }
    uint8_t md[CC_SHA256_DIGEST_LENGTH]; CC_SHA256_CTX hc; CC_SHA256_Init(&hc); CC_SHA256_Update(&hc, p.ctl, p.nctl); CC_SHA256_Update(&hc, (const void *)(uintptr_t)p.data, p.ncode); CC_SHA256_Final(md, &hc);
    uint64_t now = 0; for (int i = 0; i < 8; i++) now = now << 8 | md[i];
    if (now != key) { VKLOG("[RED] shader %016llx is not in the bundle; its code area changed since SetShaders, not saved", (unsigned long long)key); free(p.ctl); return; }
    const char *r = getenv("DM_ROOT"); char dir[1024], path[1100], tmp[1110]; snprintf(dir, sizeof dir, "%s/captured_shaders", r ? r : "."); mkdir(dir, 0755);
    snprintf(path, sizeof path, "%s/%016llx.bin", dir, (unsigned long long)key); snprintf(tmp, sizeof tmp, "%s.part", path);
    struct stat st; if (!stat(path, &st)) { VKLOG("[RED] shader %016llx is not in the bundle: captured in %s by an earlier run, the next port translates it", (unsigned long long)key, path); free(p.ctl); return; }
    FILE *f = fopen(tmp, "wb"); uint32_t hdr[3] = {0x43534d44, p.nctl, p.ncode};   // "DMSC"
    int ok = f && fwrite(hdr, 1, 12, f) == 12 && fwrite(p.ctl, 1, p.nctl, f) == p.nctl && fwrite((const void *)(uintptr_t)p.data, 1, p.ncode, f) == p.ncode;
    if (f && fclose(f)) ok = 0;
    if (!ok || rename(tmp, path)) { VKLOG("[RED] shader %016llx is not in the bundle, and %s could not be written", (unsigned long long)key, path); unlink(tmp); }
    else VKLOG("[RED] shader %016llx is not in the bundle: saved to %s, the next port translates it", (unsigned long long)key, path);
    free(p.ctl);
}
static VkShaderStageFlags stage_flag(int st) {
    switch (st) { case 0: return VK_SHADER_STAGE_VERTEX_BIT; case 1: return VK_SHADER_STAGE_FRAGMENT_BIT; case 2: return VK_SHADER_STAGE_GEOMETRY_BIT;
                  case 3: return VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT; case 4: return VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT; default: return VK_SHADER_STAGE_COMPUTE_BIT; }
}
static int set_of(int st) { return st == 5 ? 0 : st == 0 ? 0 : st == 1 ? 1 : st == 2 ? 2 : st; }
static VkDescriptorType desc_type(int d) {
    switch (d) { case RD_UBO: return VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER; case RD_SSBO: return VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; case RD_SAMPLED: return VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                 case RD_STORAGE: return VK_DESCRIPTOR_TYPE_STORAGE_IMAGE; case RD_TBUF: return VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER; case RD_STORAGE_TBUF: return VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
                 case RD_IMAGE: return VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE; default: return VK_DESCRIPTOR_TYPE_SAMPLER; }
}
// Stage interfaces. Vulkan requires every input location of a stage to be declared as an output of the stage before it (VUID-RuntimeSpirv-OpEntryPoint-08743);
// the translator writes each stage apart, so a stage may read locations the one before never declares. Xenoblade Chronicles 3's passthrough geometry shaders
// (written out as ordinary ones, forwarding all 16 attributes) follow vertex shaders with two outputs, and Adreno refused those pipelines (VK_ERROR_UNKNOWN).
// The earlier stage then gets a variant that declares the missing vec4 outputs and leaves them unwritten; a vertex shader's variant then stores (0, 0, 0, 1) to them
// as to its own outputs (spv_vs_init), the values Maxwell gives unwritten outputs, where Vulkan leaves them undefined.
static int spv_is_vec4(const uint32_t *w, uint32_t fn, uint32_t t) {   // a vec4 of 32-bit floats, or an array of them (per-vertex inputs)
    for (int depth = 0; depth < 3; depth++) { uint32_t i = 5, found = 0;
        while (i < fn) { uint32_t n = w[i] >> 16; if (!n) return 0; if (w[i + 1] == t && ((w[i] & 0xffff) == 23 || (w[i] & 0xffff) == 28 || (w[i] & 0xffff) == 32)) { found = i; break; } i += n; }
        if (!found) return 0; uint32_t op = w[found] & 0xffff;
        if (op == 32) { t = w[found + 3]; continue; }   // OpTypePointer
        if (op == 28) { t = w[found + 2]; continue; }   // OpTypeArray
        if (w[found + 3] != 4) return 0; for (i = 5; i < fn;) { if ((w[i] & 0xffff) == 22 && w[i + 1] == w[found + 2]) return w[i + 2] == 32; i += w[i] >> 16; } return 0; }
    return 0;
}
static void spv_io_locs(const uint32_t *w, uint32_t nw, uint32_t *in, uint32_t *out) {
    *in = *out = 0; uint32_t fn = nw;
    for (uint32_t i = 5; i < nw;) { uint32_t n = w[i] >> 16; if (!n) return; if ((w[i] & 0xffff) == 54) { fn = i; break; } i += n; }
    for (uint32_t i = 5; i < fn;) { uint32_t n = w[i] >> 16;
        if ((w[i] & 0xffff) == 71 && n == 4 && w[i + 2] == 30 && w[i + 3] < 32) {   // OpDecorate Location
            uint32_t v = w[i + 1];
            for (uint32_t j = 5; j < fn;) { uint32_t m = w[j] >> 16; if ((w[j] & 0xffff) == 59 && w[j + 2] == v) {
                    if (spv_is_vec4(w, fn, w[j + 1])) { if (w[j + 3] == 1) *in |= 1u << w[i + 3]; else if (w[j + 3] == 3) *out |= 1u << w[i + 3]; }
                    else if (w[j + 3] == 3) *out |= 1u << w[i + 3];   // an output of another type still takes its location
                    break; }
                j += m; } }
        i += n; }
}
// A vertex shader's outputs start as (0, 0, 0, 1), as on Maxwell: the translator stores only the components the shader writes and Vulkan leaves the rest
// undefined (dmsh_build.py vs_init does the same for the Apple chain, found on Link's Awakening's lighting). Pokémon Legends: Arceus's deferred lighting draws
// with vertex shader 1327af7c2b78070e, which writes out0.xy only, and its pixel shaders divide by in0.w: every lit pixel was wrong (a washed-out picture,
// dark hair and cloth turned white). Each vec4 output with a Location gets that value stored at the entry point's start. NULL when the module is not as expected
static uint32_t *spv_vs_init(const uint32_t *w, uint32_t nw, uint32_t *onw) {
    uint32_t bound = w[3], fn = 0, ep = 0, f32 = 0, v4 = 0, c0 = 0, c1 = 0; uint8_t *ptr = calloc(bound, 1), *loc = calloc(bound, 1); uint32_t vars[32], nv = 0;
    for (uint32_t i = 5; i < nw;) { uint32_t n = w[i] >> 16, op = w[i] & 0xffff; if (!n || i + n > nw) goto fail;
        if (op == 54) { fn = i; break; }
        if (op == 15 && n >= 3 && w[i + 1] == 0) ep = w[i + 2];   // OpEntryPoint Vertex
        if (op == 22 && n == 3 && w[i + 2] == 32) f32 = w[i + 1];
        if (op == 23 && n == 4 && w[i + 2] == f32 && w[i + 3] == 4 && f32) v4 = w[i + 1];
        if (op == 32 && n == 4 && w[i + 2] == 3 && v4 && w[i + 3] == v4 && w[i + 1] < bound) ptr[w[i + 1]] = 1;   // OpTypePointer Output vec4
        if (op == 43 && n == 4 && w[i + 1] == f32 && f32) { if (w[i + 3] == 0) c0 = w[i + 2]; else if (w[i + 3] == 0x3f800000) c1 = w[i + 2]; }
        if (op == 71 && n == 4 && w[i + 2] == 30 && w[i + 1] < bound) loc[w[i + 1]] = 1;   // Location
        i += n; }
    if (!fn || !ep || !v4) goto fail;
    for (uint32_t i = 5; i < fn;) { uint32_t n = w[i] >> 16; if ((w[i] & 0xffff) == 59 && n >= 4 && w[i + 3] == 3 && w[i + 1] < bound && ptr[w[i + 1]] && w[i + 2] < bound && loc[w[i + 2]] && nv < 32) vars[nv++] = w[i + 2]; i += n; }
    if (!nv) goto fail;
    uint32_t at = 0;   // the entry point's first block, after its OpVariables
    for (uint32_t i = fn; i < nw;) { uint32_t n = w[i] >> 16, op = w[i] & 0xffff; if (!n) goto fail;
        if (op == 54 && w[i + 2] == ep) { uint32_t j = i + n; while (j < nw && (w[j] & 0xffff) != 248) j += w[j] >> 16; j += 2;
            while (j < nw && ((w[j] & 0xffff) == 59 || (w[j] & 0xffff) == 8 || (w[j] & 0xffff) == 317)) j += w[j] >> 16; at = j; break; }
        i += n; }
    if (!at || at >= nw) goto fail;
    uint32_t dec[16], nd = 0, id = bound;
    if (!c0) { c0 = id++; dec[nd++] = 4u << 16 | 43; dec[nd++] = f32; dec[nd++] = c0; dec[nd++] = 0; }
    if (!c1) { c1 = id++; dec[nd++] = 4u << 16 | 43; dec[nd++] = f32; dec[nd++] = c1; dec[nd++] = 0x3f800000; }
    uint32_t cv = id++; dec[nd++] = 7u << 16 | 44; dec[nd++] = v4; dec[nd++] = cv; dec[nd++] = c0; dec[nd++] = c0; dec[nd++] = c0; dec[nd++] = c1;   // OpConstantComposite
    uint32_t *o = malloc(((size_t)nw + nd + 3 * nv) * 4), no = 0;
    memcpy(o, w, (size_t)fn * 4); no = fn; o[3] = id;
    memcpy(&o[no], dec, nd * 4); no += nd;
    memcpy(&o[no], &w[fn], (size_t)(at - fn) * 4); no += at - fn;
    for (uint32_t k = 0; k < nv; k++) { o[no++] = 3u << 16 | 62; o[no++] = vars[k]; o[no++] = cv; }   // OpStore
    memcpy(&o[no], &w[at], (size_t)(nw - at) * 4); no += nw - at;
    free(ptr); free(loc); *onw = no; return o;
fail:
    free(ptr); free(loc); return NULL;
}
static uint32_t *spv_add_outputs(const uint32_t *w, uint32_t nw, uint32_t mask, uint32_t *onw) {
    uint32_t fn = nw, ep = 0, lastdec = 0, bound = w[3], f32 = 0, v4 = 0, pv4 = 0;
    for (uint32_t i = 5; i < nw;) { uint32_t n = w[i] >> 16, op = w[i] & 0xffff; if (!n) return NULL; if (op == 54) { fn = i; break; }
        if (op == 15 && !ep) ep = i; if (op == 71 || op == 72) lastdec = i + n;
        if (op == 22 && w[i + 2] == 32) f32 = w[i + 1];
        i += n; }
    if (!ep || !lastdec || !f32) return NULL;
    for (uint32_t i = 5; i < fn;) { if ((w[i] & 0xffff) == 23 && w[i + 2] == f32 && w[i + 3] == 4) v4 = w[i + 1]; i += w[i] >> 16; }
    if (v4) for (uint32_t i = 5; i < fn;) { if ((w[i] & 0xffff) == 32 && w[i + 2] == 3 && w[i + 3] == v4) pv4 = w[i + 1]; i += w[i] >> 16; }
    int k = __builtin_popcount(mask); uint32_t ids[32], nid = 0;
    uint32_t *o = malloc(((size_t)nw + 16 * k + 16) * 4), no = 5; memcpy(o, w, 20);
    for (int l = 0; l < 32; l++) if (mask >> l & 1) ids[nid++] = bound++;
    uint32_t tv4 = v4 ? v4 : bound++, tpv4 = pv4 ? pv4 : bound++;
    for (uint32_t i = 5; i < fn;) { uint32_t n = w[i] >> 16;
        if (i == ep) { o[no++] = (n + nid) << 16 | 15; memcpy(&o[no], &w[i + 1], (n - 1) * 4); no += n - 1; memcpy(&o[no], ids, nid * 4); no += nid; }   // the entry point lists them
        else { memcpy(&o[no], &w[i], n * 4); no += n; }
        i += n;
        if (i == lastdec) { uint32_t q = 0; for (int l = 0; l < 32; l++) if (mask >> l & 1) { o[no++] = 4u << 16 | 71; o[no++] = ids[q++]; o[no++] = 30; o[no++] = (uint32_t)l; } }   // Location
    }
    if (!v4) { o[no++] = 4u << 16 | 23; o[no++] = tv4; o[no++] = f32; o[no++] = 4; }
    if (!pv4) { o[no++] = 4u << 16 | 32; o[no++] = tpv4; o[no++] = 3; o[no++] = tv4; }
    for (uint32_t q = 0; q < nid; q++) { o[no++] = 4u << 16 | 59; o[no++] = tpv4; o[no++] = ids[q]; o[no++] = 3; }   // OpVariable Output
    memcpy(&o[no], &w[fn], (nw - fn) * 4); no += nw - fn;
    o[3] = bound; *onw = no; return o;
}
static nvn_hmap g_shaders = {.klen = 16};   // {key, stage} → vkshader_t*
static pthread_mutex_t g_sh_mu = PTHREAD_MUTEX_INITIALIZER;
// Shared layouts keep pipeline layouts and descriptor bindings reusable across shaders; g_sh_mu protects this cache too.
static VkDescriptorSetLayout shader_layout(const VkDescriptorSetLayoutBinding *b, uint32_t n) {
    struct { uint32_t n, b[96][4]; } k = {.n = n};
    static nvn_hmap cache = {.klen = sizeof k};
    for (uint32_t i = 0; i < n; i++) {
        uint32_t j = i;
        while (j && k.b[j - 1][0] > b[i].binding) { memcpy(k.b[j], k.b[j - 1], sizeof k.b[j]); j--; }
        k.b[j][0] = b[i].binding; k.b[j][1] = b[i].descriptorType; k.b[j][2] = b[i].descriptorCount; k.b[j][3] = b[i].stageFlags;
    }
    VkDescriptorSetLayout layout = nvn_hm_get(&cache, &k);
    if (!layout) {
        VkDescriptorSetLayoutCreateInfo li = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL, 0, n, b};
        VKCHK(vkCreateDescriptorSetLayout(V.dev, &li, NULL, &layout));
        void vk_dsl_register(VkDescriptorSetLayout l, const VkDescriptorSetLayoutBinding *b, uint32_t n); vk_dsl_register(layout, b, n);
        nvn_hm_put(&cache, &k, layout);
    }
    return layout;
}
static vkshader_t *vk_shader_q(uint64_t key, int stage, int quiet);
static uint32_t *shader_patch_spv(vkshader_t *s, uint32_t *w, uint32_t *nw_io, int stage, uint64_t key, int init_meta);
static int spv_writes_mem(const uint32_t *w, uint32_t n) {
    if (!w || n < 5 || w[0] != 0x07230203u) return 1;
    uint32_t bound = w[3];
    uint8_t *mp = calloc(bound ? bound : 1, 1);
    if (!mp) return 1;
    int wr = 0;
    for (uint32_t i = 5; i < n && !wr;) {
        uint32_t op = w[i] & 0xffffu, wc = w[i] >> 16;
        if (!wc || i + wc > n) break;
        const uint32_t *o = w + i;
        if (op == 32 && wc >= 4 && o[1] < bound && (o[2] == 2 || o[2] == 11 || o[2] == 12 || o[2] == 5349)) mp[o[1]] = 1;
        else if ((op == 59 || op == 65 || op == 66 || op == 67 || op == 60) && wc >= 3 && o[1] < bound && o[2] < bound && mp[o[1]] == 1) mp[o[2]] = 2;
        else if ((op == 62 || op == 63) && wc >= 3 && o[1] < bound && mp[o[1]] == 2) wr = 1;
        else if (op == 99) wr = 1;
        else if ((op >= 228 && op <= 242) || op == 5614 || op == 5615 || op == 6035) wr = 1;
        i += wc;
    }
    free(mp);
    return wr;
}
vkshader_t *vk_shader(uint64_t key, int stage) { return vk_shader_q(key, stage, 0); }
vkshader_t *vk_shader_quiet(uint64_t key, int stage) { return vk_shader_q(key, stage, 1); }
// A geometry shader's input primitive is fixed when it is translated, and Maxwell's shader header doesn't give it: shader_vk.py translates each geometry shader for
// triangles under its own key and for the other four kinds under derived keys. Read as triangles, the points Xenoblade Chronicles 3's particle updates draw were taken
// three at a time (Vulkan leaves a mismatch undefined), and the particles' records came out wrong: no husk particles, send-off particles or item orbs
vkshader_t *vk_shader_gs_topo(vkshader_t *gs, VkPrimitiveTopology topo) {
    int t;
    switch (topo) {
    case VK_PRIMITIVE_TOPOLOGY_POINT_LIST: t = 0; break;
    case VK_PRIMITIVE_TOPOLOGY_LINE_LIST: case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP: t = 1; break;
    case VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY: case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY: t = 2; break;
    case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY: case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY: t = 4; break;
    default: return gs;   // triangles (lists, strips, fans): the shader's own translation
    }
    if (!gs) return gs;
    vkshader_t *v = vk_shader_q(gs->key ^ ((uint64_t)(t + 1) * 0x9E3779B97F4A7C15ull), 2, 1);
    { static int n; if (n < 8) { n++; VKLOG("geometry shader %016llx drawn with topology %d: %s", (unsigned long long)gs->key, (int)topo, v ? "its translation for that input" : "[RED] no translation for that input in the bundle, the triangles one"); } }
    if (!v) return gs;
    v->xfb = gs->xfb; memcpy(v->xfb_stride, gs->xfb_stride, sizeof v->xfb_stride);
    return v;
}
// Sonic X Shadow Generations: MRT G-buffer shaders encode integer material flags k as (float(k) + 0.5f) * 0x3b808081
// before RGBA8_UNORM ROP rounding, which rounds up to k + 1 in FP32 and for 122/256 values (including Shadow SSSS skin)
// in FP16, while tiled deferred compute / post shaders decode via Trunc(gbuf0.a * 255.0). Replace +0.5f with +0.0f
// and Trunc(x * 255.0) with RoundEven(x * 255.0) so all 256/256 material flags round-trip in both FP32 and FP16.
static void spv_shadow_gbuf_unorm8(uint32_t *w, uint32_t nw, int stage, uint64_t key) {
    // Both programs share the base title ID; Sonic uses a different renderer.
    int dm_program_index(void);
    if ((DM_GAME_PROGRAM_ID & ~0xfffull) != 0x01005EA01C0FC000ull || dm_program_index() != 0) return;
    if (stage != 1 && stage != 5) return;
    // Only the two tiled deferred compute shaders decode material flags.
    if (stage == 5 && key != 0x0ac18878bfffc3eaull && key != 0xb8615fe92535c6faull) return;
    static int on = -1;
    if (on < 0) { const char *e = getenv("DM_SXS_GBUF_UNORM8"); on = !(e && !strcmp(e, "0")); }
    if (!on || !w || nw < 20 || w[0] != 0x07230203u || !w[3] || w[3] > (1u << 20)) return;
    uint32_t bound = w[3], fn = 0, glsl = 0, f32_ty = 0, zero_id = 0, out_mask = 0;
    uint8_t constants = 0;
    uint8_t *tag = calloc(bound, 1);
    if (!tag) return;
    for (uint32_t i = 5; i < nw;) {
        uint32_t n = w[i] >> 16, op = w[i] & 0xffff;
        if (!n || i + n > nw) { free(tag); return; }
        if (op == 54) { fn = i; break; }
        if (op == 11 && n >= 5 && !memcmp(&w[i + 2], "GLSL.std.450", 12)) glsl = w[i + 1];
        else if (op == 22 && n == 3 && w[i + 2] == 32 && w[i + 1] < bound) f32_ty = w[i + 1];
        else if (op == 43 && n == 4 && f32_ty && w[i + 1] == f32_ty && w[i + 2] < bound) {
            uint32_t id = w[i + 2], bits = w[i + 3];
            if (bits == 0x00000000u) zero_id = id;
            else if (bits == 0x3f000000u) tag[id] |= 1;
            else if (bits == 0x3b808081u) tag[id] |= 2;
            else if (bits == 0x437f0000u) tag[id] |= 4;
            constants |= tag[id];
        } else if (op == 71 && n >= 4 && w[i + 1] < bound && w[i + 2] == 30 && w[i + 3] < 8u) {
            // Output variable IDs and constant IDs are disjoint. Reserve bit 7 for locations.
            tag[w[i + 1]] = (uint8_t)(128u | (w[i + 3] << 3));
        } else if (op == 59 && n >= 4 && w[i + 2] < bound && (tag[w[i + 2]] & 128u)) {
            if (w[i + 3] == 3u) out_mask |= 1u << ((tag[w[i + 2]] >> 3) & 7u);
            tag[w[i + 2]] = 0;
        }
        i += n;
    }
    if (!fn) { free(tag); return; }
    int do_enc = ((constants & 3) == 3 && stage == 1 && zero_id && __builtin_popcount(out_mask) >= 3);
    // Issues #14/#15 report the same Shadow MRT shader failing on Mali; #15 includes the exact compiler crash stack.
    // The checked-in SPIR-V scan confirms the encode rewrite changes its module;
    // leave that instruction untouched on the affected driver while retaining the correction elsewhere.
    if (do_enc && key == 0x4f17add66262207aull && vk_quirk(VQ_MALI_SHADOW_MRT_GBUF_ENCODE)) {
        do_enc = 0;
        static int logged;
        if (!logged++) VKLOG("Mali quirk: kept Shadow G-buffer encode shader %016llx original", (unsigned long long)key);
    }
    int do_dec = glsl && (constants & 4);
    if (!do_enc && !do_dec) { free(tag); return; }
    // Store the operand offset directly. Decode-only shaders need no offset table.
    uint32_t *add_pos = do_enc ? calloc(bound, sizeof *add_pos) : NULL;
    if (do_enc && !add_pos) { free(tag); return; }
    int n_enc = 0, n_dec = 0;
    for (uint32_t i = fn; i < nw;) {
        uint32_t n = w[i] >> 16, op = w[i] & 0xffff;
        if (!n || i + n > nw) break;
        if (do_enc) {
            if ((op == 111 || op == 112) && n == 4 && w[i + 2] < bound) {
                tag[w[i + 2]] |= 8;
            } else if (op == 129 && n == 5 && w[i + 2] < bound && w[i + 3] < bound && w[i + 4] < bound) {
                uint32_t a = w[i + 3], b = w[i + 4];
                if ((tag[a] & 8) && (tag[b] & 1)) add_pos[w[i + 2]] = i + 4;
                else if ((tag[b] & 8) && (tag[a] & 1)) add_pos[w[i + 2]] = i + 3;
            } else if (op == 133 && n == 5 && w[i + 3] < bound && w[i + 4] < bound) {
                uint32_t a = w[i + 3], b = w[i + 4];
                if (add_pos[a] && (tag[b] & 2)) { w[add_pos[a]] = zero_id; add_pos[a] = 0; n_enc++; }
                if (add_pos[b] && (tag[a] & 2)) { w[add_pos[b]] = zero_id; add_pos[b] = 0; n_enc++; }
            }
        }
        if (do_dec) {
            // Fragment material flags are the alpha component of a direct image
            // fetch. Gathered samples and ordinary colour packing also contain
            // Trunc(x*255), but are not the G-buffer material decoder.
            if (stage == 1) {
                if ((op == 95 || op == 98) && n >= 5 && w[i + 2] < bound)
                    tag[w[i + 2]] |= 32;
                else if (op == 79 && n == 9 && w[i + 2] < bound && w[i + 3] < bound &&
                         (tag[w[i + 3]] & 32) && w[i + 5] == 0 && w[i + 6] == 1 && w[i + 7] == 2 && w[i + 8] == 3)
                    tag[w[i + 2]] |= 32;
                else if (op == 62 && n >= 3 && w[i + 1] < bound && w[i + 2] < bound && (tag[w[i + 2]] & 32))
                    tag[w[i + 1]] |= 32;
                else if (op == 61 && n >= 4 && w[i + 2] < bound && w[i + 3] < bound && (tag[w[i + 3]] & 32))
                    tag[w[i + 2]] |= 32;
                else if (op == 81 && n == 5 && w[i + 2] < bound && w[i + 3] < bound && w[i + 4] == 3 && (tag[w[i + 3]] & 32))
                    tag[w[i + 2]] |= 64;
            }
            if (op == 133 && n == 5 && w[i + 2] < bound && w[i + 3] < bound && w[i + 4] < bound &&
                (((tag[w[i + 3]] & 4) && (stage == 5 || (tag[w[i + 4]] & 64))) ||
                 ((tag[w[i + 4]] & 4) && (stage == 5 || (tag[w[i + 3]] & 64))))) {
                tag[w[i + 2]] |= 16;
            } else if (op == 12 && n == 6 && w[i + 3] == glsl && w[i + 4] == 3 && w[i + 5] < bound && (tag[w[i + 5]] & 16)) {
                w[i + 4] = 2;   // Trunc -> RoundEven
                n_dec++;
            }
        }
        i += n;
    }
    free(add_pos); free(tag);
    if (n_enc) { static int logged_enc; if (logged_enc++ < 16) VKLOG("Shadow G-buffer UNORM8: shader %016llx stage %d patched encode (+0.5 -> +0.0) x%d", (unsigned long long)key, stage, n_enc); }
    if (n_dec) { static int logged_dec; if (logged_dec++ < 16) VKLOG("Shadow G-buffer UNORM8: shader %016llx stage %d patched decode (Trunc -> RoundEven) x%d", (unsigned long long)key, stage, n_dec); }
}
// Sonic X Shadow Generations: tiled_deferred_rendering.ncs (0ac18878bfffc3ea, b8615fe92535c6fa) splits skin/foliage diffuse lighting
// into a separate HDR buffer and schedules two 34-tap RGBA16F fullscreen blur passes (ssss_blur.ps, ~15 ms/frame on Adreno).
// Disabling ONLY the indirect-draw tile mark (first SSSS branch) and switching the final diffuse split branch (last SSSS branch)
// to its else path makes compute write diffuse+specular directly into main HDR while preserving non-metallic material setup.
int g_vk_sxs_ssss_patched;
static void spv_shadow_fast_ssss(uint32_t *w, uint32_t nw, uint64_t key) {
    if ((DM_GAME_PROGRAM_ID & ~0xfffull) != 0x01005EA01C0FC000ull) return;
    if (key != 0x0ac18878bfffc3eaull && key != 0xb8615fe92535c6faull) return;
    static int on = -1;
    if (on < 0) { const char *e = getenv("DM_SXS_FAST_SSSS"); on = !(e && !strcmp(e, "0")); }
    if (!on || nw < 6 || !w[3] || w[3] > (1u << 20)) return;
    uint32_t bound = w[3];
    uint8_t *tag = calloc(bound, 1);
    if (!tag) return;
    uint32_t bool_ty = 0, false_id = 0, fn = 0;
    for (uint32_t i = 5; i < nw;) {
        uint32_t n = w[i] >> 16, op = w[i] & 0xffff;
        if (!n || i + n > nw) { free(tag); return; }
        if (op == 54) { fn = i; break; }
        if (op == 20 && n == 2) bool_ty = w[i + 1];
        else if (op == 21 && n == 4 && w[i + 2] == 32 && w[i + 1] < bound) tag[w[i + 1]] |= 1;
        else if (op == 42 && n == 3 && w[i + 1] == bool_ty) false_id = w[i + 2];
        else if (op == 43 && n == 4 && w[i + 1] < bound && (tag[w[i + 1]] & 1) && w[i + 2] < bound) {
            if (w[i + 3] == 7) tag[w[i + 2]] |= 2;
            else if (w[i + 3] == 3) tag[w[i + 2]] |= 4;
        }
        i += n;
    }
    if (!fn || !bool_ty || !false_id) { free(tag); return; }
    uint32_t bool_var = 0, prev_merge = 0;
    struct { uint32_t pos, t_lbl, f_lbl, m_lbl; } br[16]; int nb = 0;
    for (uint32_t i = fn; i < nw;) {
        uint32_t n = w[i] >> 16, op = w[i] & 0xffff;
        if (!n || i + n > nw) break;
        if (op == 199 && n == 5 && w[i + 2] < bound && w[i + 3] < bound && w[i + 4] < bound && ((tag[w[i + 3]] & 2) || (tag[w[i + 4]] & 2))) {
            tag[w[i + 2]] |= 8;
        } else if (op == 62 && n >= 3 && w[i + 1] < bound && w[i + 2] < bound) {
            if (tag[w[i + 2]] & 8) tag[w[i + 1]] |= 16;
            if ((tag[w[i + 2]] & 64) && !bool_var) bool_var = w[i + 1];
        } else if (op == 61 && n >= 4 && w[i + 2] < bound && w[i + 3] < bound) {
            if (tag[w[i + 3]] & 16) tag[w[i + 2]] |= 32;
            if (bool_var && w[i + 3] == bool_var) tag[w[i + 2]] |= 128;
        } else if (op == 170 && n == 5 && w[i + 2] < bound && w[i + 3] < bound && w[i + 4] < bound &&
                   (((tag[w[i + 3]] & 32) && (tag[w[i + 4]] & 4)) || ((tag[w[i + 4]] & 32) && (tag[w[i + 3]] & 4)))) {
            tag[w[i + 2]] |= 64;
        }
        if (op == 247 && n >= 3) {
            prev_merge = w[i + 1];
        } else if (op == 250 && n >= 4) {
            if (w[i + 1] < bound && (tag[w[i + 1]] & 128) && nb < 16) {
                br[nb].pos = i; br[nb].t_lbl = w[i + 2]; br[nb].f_lbl = w[i + 3]; br[nb].m_lbl = prev_merge; nb++;
            }
            prev_merge = 0;
        } else {
            prev_merge = 0;
        }
        i += n;
    }
    free(tag);
    if (nb >= 2 && br[nb - 1].m_lbl && br[nb - 1].t_lbl != br[nb - 1].m_lbl && br[nb - 1].f_lbl != br[nb - 1].m_lbl) {
        w[br[0].pos + 1] = false_id;
        w[br[nb - 1].pos + 1] = false_id;
        __atomic_add_fetch(&g_vk_sxs_ssss_patched, 1, __ATOMIC_RELAXED);
        VKLOG("Shadow fast SSSS: direct-combine patched compute shader %016llx (2 branches)", (unsigned long long)key);
    } else if (nb == 0 && nw < 40000u) {
        __atomic_add_fetch(&g_vk_sxs_ssss_patched, 1, __ATOMIC_RELAXED);
        VKLOG("Shadow fast SSSS: pre-patched optimized compute shader %016llx", (unsigned long long)key);
    } else {
        VKLOG("[RED] Shadow fast SSSS: unexpected pattern in %016llx (nb=%d, false=%u)", (unsigned long long)key, nb, false_id);
    }
}

// Shadow Generations Chaos Control blur shader fb08db52af5d4b28 increments its signed int loop
// counter via OpBitcast(float) -> OpFAdd(+1.0f) -> OpBitcast(int). Negative counters (-4) become
// quiet/signaling -NaN; Mali preserves the NaN sign bit on FADD, looping forever (4.1s timeout).
// Replace that OpBitcast(int) result with OpIAdd(int, src, int_1).
static uint32_t *spv_shadow_fix_cc_loop(uint32_t *w, uint32_t *nw_io, uint64_t key) {
    if (key != 0xfb08db52af5d4b28ull || !w || !nw_io || *nw_io < 20 || w[0] != 0x07230203u || !w[3] || w[3] > (1u << 20)) return w;
    uint32_t nw = *nw_io, bound = w[3];
    uint32_t int_ty = 0, flt_ty = 0, int_1 = 0, flt_1 = 0;
    uint32_t *bc_i2f = calloc(bound, sizeof(uint32_t));
    uint32_t *fadd_1 = calloc(bound, sizeof(uint32_t));
    if (!bc_i2f || !fadd_1) { free(bc_i2f); free(fadd_1); return w; }
    uint32_t match_pos = 0, match_res = 0, match_src = 0;
    for (uint32_t i = 5; i < nw;) {
        uint32_t wc = w[i] >> 16, op = w[i] & 0xffffu;
        if (!wc || i + wc > nw) break;
        if (op == 21 && wc >= 4 && w[i + 2] == 32 && w[i + 3] == 1) int_ty = w[i + 1];
        else if (op == 22 && wc >= 3 && w[i + 2] == 32) flt_ty = w[i + 1];
        else if (op == 43 && wc >= 4) {
            if (int_ty && w[i + 1] == int_ty && w[i + 3] == 1u) int_1 = w[i + 2];
            else if (flt_ty && w[i + 1] == flt_ty && w[i + 3] == 0x3f800000u) flt_1 = w[i + 2];
        } else if (op == 124 && wc == 4) {
            if (flt_ty && w[i + 1] == flt_ty && w[i + 2] < bound) bc_i2f[w[i + 2]] = w[i + 3];
            else if (int_ty && w[i + 1] == int_ty && w[i + 3] < bound && fadd_1[w[i + 3]] != 0) {
                match_pos = i; match_res = w[i + 2]; match_src = fadd_1[w[i + 3]];
                break;
            }
        } else if (op == 129 && wc == 5 && flt_ty && w[i + 1] == flt_ty && w[i + 2] < bound && flt_1) {
            if (w[i + 3] < bound && bc_i2f[w[i + 3]] && w[i + 4] == flt_1) fadd_1[w[i + 2]] = bc_i2f[w[i + 3]];
            else if (w[i + 4] < bound && bc_i2f[w[i + 4]] && w[i + 3] == flt_1) fadd_1[w[i + 2]] = bc_i2f[w[i + 4]];
        }
        i += wc;
    }
    free(bc_i2f); free(fadd_1);
    if (match_pos && int_ty && int_1) {
        uint32_t *out = malloc((nw + 1) * sizeof(uint32_t));
        if (out) {
            memcpy(out, w, match_pos * sizeof(uint32_t));
            out[match_pos] = (5u << 16) | 128u;
            out[match_pos + 1] = int_ty;
            out[match_pos + 2] = match_res;
            out[match_pos + 3] = match_src;
            out[match_pos + 4] = int_1;
            memcpy(out + match_pos + 5, w + match_pos + 4, (nw - (match_pos + 4)) * sizeof(uint32_t));
            free(w); w = out; *nw_io = nw + 1;
            static int logged;
            if (!logged++) VKLOG("Shadow Chaos Control fix: shader %016llx patched float-bitcast loop increment to OpIAdd", (unsigned long long)key);
        }
    }
    return w;
}

// Clamp dynamic indices into Private/Function-scope arrays (OpVariable Private/Function)
// to [0 .. N-1]. On Arm Mali, out-of-bounds Private/Function-array accesses index past the
// per-core TLS region and raise GROUP_ERROR_FATAL TRANSLATION_FAULT_0 (0x2c0) (e.g., 516
// Sonic shaders with uint[8] including Chemical Plant's ae6b9c6e262d5a7a and 0161d87252894c03,
// plus 4 Shadow shaders with length 132).
static uint32_t *spv_clamp_fn_array_idx(uint32_t *w, uint32_t *nw_io, uint64_t key) {
    if (!w || !nw_io || *nw_io < 20 || w[0] != 0x07230203u || !w[3] || w[3] > (1u << 20)) return w;
    uint32_t nw = *nw_io, bound = w[3], first_fn = 0, bool_ty = 0;
    uint8_t *is_i32 = calloc(bound, 1);
    uint8_t *is_const = calloc(bound, 1);
    uint32_t *const_val = calloc(bound, sizeof(uint32_t));
    uint32_t *res_ty = calloc(bound, sizeof(uint32_t));
    uint32_t *arr_len = calloc(bound, sizeof(uint32_t));
    uint32_t *ptr_fn_arr_len = calloc(bound, sizeof(uint32_t));
    uint32_t *fn_var_len = calloc(bound, sizeof(uint32_t));
    if (!is_i32 || !is_const || !const_val || !res_ty || !arr_len || !ptr_fn_arr_len || !fn_var_len) goto cleanup;

    uint32_t n_dyn = 0, need_bool = 0;
    for (uint32_t i = 5; i < nw;) {
        uint32_t wc = w[i] >> 16, op = w[i] & 0xffffu;
        if (!wc || i + wc > nw) break;
        if (!first_fn && op == 54) first_fn = i;
        if (op == 20 && wc == 2) bool_ty = w[i + 1];
        else if (op == 21 && wc >= 4 && w[i + 1] < bound && w[i + 2] == 32) is_i32[w[i + 1]] = 1;
        else if (op == 43 && wc >= 4 && w[i + 2] < bound) {
            is_const[w[i + 2]] = 1;
            const_val[w[i + 2]] = w[i + 3];
            res_ty[w[i + 2]] = w[i + 1];
        } else if (op == 28 && wc >= 4 && w[i + 1] < bound && w[i + 3] < bound && is_const[w[i + 3]]) {
            arr_len[w[i + 1]] = const_val[w[i + 3]];
        } else if (op == 32 && wc >= 4 && w[i + 1] < bound && (w[i + 2] == 6 || w[i + 2] == 7) &&
                   w[i + 3] < bound && arr_len[w[i + 3]] > 0) {
            ptr_fn_arr_len[w[i + 1]] = arr_len[w[i + 3]];
        } else if (op == 59 && wc >= 4 && w[i + 2] < bound && (w[i + 3] == 6 || w[i + 3] == 7) &&
                   w[i + 1] < bound && ptr_fn_arr_len[w[i + 1]] > 0) {
            fn_var_len[w[i + 2]] = ptr_fn_arr_len[w[i + 1]];
        } else if ((op == 65 || op == 66) && wc >= 5 && w[i + 2] < bound) {
            res_ty[w[i + 2]] = w[i + 1];
            if (w[i + 3] < bound && fn_var_len[w[i + 3]] > 0 && w[i + 4] < bound &&
                !is_const[w[i + 4]] && res_ty[w[i + 4]] < bound && is_i32[res_ty[w[i + 4]]]) {
                uint32_t N = fn_var_len[w[i + 3]];
                if ((N & (N - 1u)) != 0) need_bool = 1;
                n_dyn++;
            }
        } else if ((op == 1 || op == 12 || op == 55 || op == 57 ||
                   (op >= 59 && op <= 245 && op != 62 && op != 63 && op != 64 &&
                    !(op >= 71 && op <= 75) && op != 99 && op != 224 && op != 225 && op != 226)) &&
                   wc >= 3 && w[i + 2] < bound) {
            res_ty[w[i + 2]] = w[i + 1];
        }
        i += wc;
    }
    if (!n_dyn || !first_fn) goto cleanup;

    uint32_t new_bound = bound;
    int emit_bool = (need_bool && !bool_ty);
    if (emit_bool) bool_ty = new_bound++;

    // Collect only the distinct (ity, val) constants needed for clamping dynamic accesses.
    typedef struct { uint32_t ty, val, id; int is_new; } spv_clamp_ctab_t;
    spv_clamp_ctab_t ctab[64];
    int nctab = 0;
    for (uint32_t i = first_fn; i < nw;) {
        uint32_t wc = w[i] >> 16, op = w[i] & 0xffffu;
        if (!wc || i + wc > nw) break;
        if ((op == 65 || op == 66) && wc >= 5 && w[i + 3] < bound && fn_var_len[w[i + 3]] > 0 &&
            w[i + 4] < bound && !is_const[w[i + 4]] && res_ty[w[i + 4]] < bound && is_i32[res_ty[w[i + 4]]]) {
            uint32_t N = fn_var_len[w[i + 3]], ity = res_ty[w[i + 4]];
            uint32_t need_vals[2] = {0, 0}; int nn = 0;
            if ((N & (N - 1u)) == 0) { need_vals[nn++] = N - 1u; }
            else { need_vals[nn++] = N; need_vals[nn++] = 0u; }
            for (int v = 0; v < nn; v++) {
                int found = 0;
                for (int k = 0; k < nctab; k++) {
                    if (ctab[k].ty == ity && ctab[k].val == need_vals[v]) { found = 1; break; }
                }
                if (!found && nctab < 64) {
                    ctab[nctab++] = (spv_clamp_ctab_t){ity, need_vals[v], 0u, 0};
                }
            }
        }
        i += wc;
    }
    if (!nctab) goto cleanup;

    // Match against existing global OpConstants, allocating new IDs only for missing ones.
    for (uint32_t i = 5; i < first_fn;) {
        uint32_t wc = w[i] >> 16, op = w[i] & 0xffffu;
        if (!wc || i + wc > first_fn) break;
        if (op == 43 && wc >= 4 && w[i + 1] < bound && is_i32[w[i + 1]]) {
            for (int k = 0; k < nctab; k++) {
                if (ctab[k].id == 0u && ctab[k].ty == w[i + 1] && ctab[k].val == w[i + 3]) {
                    ctab[k].id = w[i + 2];
                    ctab[k].is_new = 0;
                }
            }
        }
        i += wc;
    }
    uint32_t n_new_consts = 0;
    for (int k = 0; k < nctab; k++) {
        if (ctab[k].id == 0u) {
            ctab[k].id = new_bound++;
            ctab[k].is_new = 1;
            n_new_consts++;
        }
    }

    uint32_t *out = malloc((size_t)(nw + 16u + n_new_consts * 4u + n_dyn * 11u) * sizeof(uint32_t));
    if (!out) goto cleanup;
    memcpy(out, w, 5 * sizeof(uint32_t));
    uint32_t o = 5, n_clamped = 0;
    for (uint32_t i = 5; i < nw;) {
        uint32_t wc = w[i] >> 16, op = w[i] & 0xffffu;
        if (!wc || i + wc > nw) break;
        if (i == first_fn) {
            if (emit_bool) {
                out[o++] = (2u << 16) | 20u;
                out[o++] = bool_ty;
            }
            for (int k = 0; k < nctab; k++) if (ctab[k].is_new) {
                out[o++] = (4u << 16) | 43u;
                out[o++] = ctab[k].ty;
                out[o++] = ctab[k].id;
                out[o++] = ctab[k].val;
            }
        }
        if ((op == 65 || op == 66) && wc >= 5 && w[i + 3] < bound && fn_var_len[w[i + 3]] > 0 &&
            w[i + 4] < bound && !is_const[w[i + 4]] && res_ty[w[i + 4]] < bound && is_i32[res_ty[w[i + 4]]]) {
            uint32_t N = fn_var_len[w[i + 3]], idx = w[i + 4], ity = res_ty[idx];
            uint32_t clamped_id = 0;
            if ((N & (N - 1u)) == 0) {
                uint32_t mask_id = 0;
                for (int k = 0; k < nctab; k++) if (ctab[k].ty == ity && ctab[k].val == N - 1u) { mask_id = ctab[k].id; break; }
                if (mask_id) {
                    clamped_id = new_bound++;
                    out[o++] = (5u << 16) | 199u; // OpBitwiseAnd
                    out[o++] = ity; out[o++] = clamped_id; out[o++] = idx; out[o++] = mask_id;
                }
            } else {
                uint32_t n_id = 0, z_id = 0;
                for (int k = 0; k < nctab; k++) {
                    if (ctab[k].ty == ity && ctab[k].val == N) n_id = ctab[k].id;
                    if (ctab[k].ty == ity && ctab[k].val == 0u) z_id = ctab[k].id;
                }
                if (n_id && z_id) {
                    uint32_t cmp_id = new_bound++;
                    clamped_id = new_bound++;
                    out[o++] = (5u << 16) | 176u; // OpULessThan
                    out[o++] = bool_ty; out[o++] = cmp_id; out[o++] = idx; out[o++] = n_id;
                    out[o++] = (6u << 16) | 169u; // OpSelect
                    out[o++] = ity; out[o++] = clamped_id; out[o++] = cmp_id; out[o++] = idx; out[o++] = z_id;
                }
            }
            memcpy(out + o, w + i, wc * sizeof(uint32_t));
            if (clamped_id) {
                out[o + 4] = clamped_id;
                n_clamped++;
            }
            o += wc;
        } else {
            memcpy(out + o, w + i, wc * sizeof(uint32_t));
            o += wc;
        }
        i += wc;
    }
    out[3] = new_bound;
    free(w); w = out; *nw_io = o;
    if (n_clamped) {
        static int logged;
        if (logged++ < 8) VKLOG("Mali TLS guard: shader %016llx clamped %u dynamic Private/Function-array index(es)", (unsigned long long)key, n_clamped);
    }

cleanup:
    free(is_i32); free(is_const); free(const_val); free(res_ty); free(arr_len); free(ptr_fn_arr_len); free(fn_var_len);
    return w;
}

// Ryujinx's Maxwell translator inserts an OpIsNan + OpSelect(b, 0.0, uv) guard before nearly every OpImageSample* /
// OpImageFetch* instruction (112k+ across SXSG). Stripping guards whose select result feeds ONLY OpImage* coordinates
// eliminates redundant scalar compares/selects per texture fetch and unlocks Arm Mali's hardware V2T Varying-to-Texture path.
static uint32_t *spv_strip_uv_nan_guard(uint32_t *w, uint32_t *nw_io, uint64_t key) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("DM_VK_STRIP_UV_NAN"); on = !(e && !strcmp(e, "0")); }
    uint32_t nw = *nw_io;
    if (!on || !w || nw < 20 || w[0] != 0x07230203u || !w[3] || w[3] > (1u << 20)) return w;
    uint32_t bound = w[3];
    // flags: 1=f32 type, 2=f32 vector type, 4=all-zero f32/fvec constant, 8=has OpDecorate/OpName, 16=non-coord use, 32=strip select, 64=strip isnan
    uint8_t *flags = calloc(bound, 1);
    uint32_t *src_id = calloc(bound, sizeof(uint32_t));
    uint32_t *cond_id = calloc(bound, sizeof(uint32_t));
    uint32_t *def_pos = calloc(bound, sizeof(uint32_t));
    uint32_t *use_cnt = calloc(bound, sizeof(uint32_t));
    if (!flags || !src_id || !cond_id || !def_pos || !use_cnt) goto cleanup;

    // Pass 1: collect zero constants, named/decorated IDs, OpIsNan and matching OpSelect(isnan, 0, uv) candidates.
    int in_fn = 0;
    for (uint32_t i = 5; i < nw;) {
        uint32_t wc = w[i] >> 16, op = w[i] & 0xffffu;
        if (!wc || i + wc > nw) break;
        if (op == 54) in_fn = 1;
        else if (!in_fn) {
            if (op == 22 && wc >= 3 && w[i + 1] < bound) flags[w[i + 1]] |= 1u;
            else if (op == 23 && wc >= 4 && w[i + 1] < bound && w[i + 2] < bound && (flags[w[i + 2]] & 1u)) flags[w[i + 1]] |= 2u;
            else if (op == 43 && wc == 4 && w[i + 1] < bound && w[i + 2] < bound && (flags[w[i + 1]] & 1u) && w[i + 3] == 0u) flags[w[i + 2]] |= 4u;
            else if (op == 46 && wc == 3 && w[i + 1] < bound && w[i + 2] < bound && (flags[w[i + 1]] & 3u)) flags[w[i + 2]] |= 4u;
            else if (op == 44 && wc >= 4 && w[i + 1] < bound && w[i + 2] < bound && (flags[w[i + 1]] & 2u)) {
                int all_z = 1;
                for (uint32_t k = 3; k < wc; k++) if (w[i + k] >= bound || !(flags[w[i + k]] & 4u)) { all_z = 0; break; }
                if (all_z) flags[w[i + 2]] |= 4u;
            } else if ((op == 5 || op == 6 || op == 71 || op == 72 || op == 332 || op == 5632 || op == 5633) && wc >= 2 && w[i + 1] < bound) {
                flags[w[i + 1]] |= 8u;
                if (op == 332) for (uint32_t k = 3; k < wc; k++) if (w[i + k] < bound) flags[w[i + k]] |= 8u;
            }
        } else {
            if (op == 156 && wc == 4 && w[i + 2] < bound && w[i + 3] < bound) {
                uint32_t id = w[i + 2];
                src_id[id] = w[i + 3];
                def_pos[id] = i;
            } else if (op == 169 && wc == 6 && w[i + 2] < bound && w[i + 3] < bound && w[i + 4] < bound && w[i + 5] < bound) {
                uint32_t id = w[i + 2], c = w[i + 3], o1 = w[i + 4], o2 = w[i + 5];
                if (def_pos[c] && src_id[c] && (flags[o1] & 4u) && o2 == src_id[c]) {
                    cond_id[id] = c;
                    src_id[id] = o2;
                    def_pos[id] = i;
                }
            }
        }
        i += wc;
    }

    // Pass 2: count all SSA operand uses inside functions and mark any non-OpImage*-coordinate use of candidates.
    in_fn = 0;
    for (uint32_t i = 5; i < nw;) {
        uint32_t wc = w[i] >> 16, op = w[i] & 0xffffu;
        if (!wc || i + wc > nw) break;
        if (op == 54) in_fn = 1;
        else if (in_fn && op != 8 && op != 317) {
            if (op >= 87 && op <= 97 && wc >= 5) {
                for (uint32_t k = 3; k < wc; k++) {
                    if (k == 5) continue; // ImageOperands literal bitmask
                    uint32_t id = w[i + k];
                    if (id >= bound) continue;
                    use_cnt[id]++;
                    if (k != 4) flags[id] |= 16u;
                }
            } else {
                uint32_t lo = 1u, hi = wc;
                if (op == 12) lo = 5u;
                else if (op == 79 || op == 82) hi = wc >= 5u ? 5u : wc;
                else if (op == 81) hi = wc >= 4u ? 4u : wc;
                else if (op == 246 || op == 247) hi = 0u;
                for (uint32_t k = lo; k < hi; k++) {
                    uint32_t id = w[i + k];
                    if (id >= bound) continue;
                    if (k == 2u && def_pos[id] == i) continue;
                    use_cnt[id]++;
                    flags[id] |= 16u;
                }
            }
        }
        i += wc;
    }

    uint32_t n_strip = 0;
    for (uint32_t id = 1; id < bound; id++) {
        uint32_t c = cond_id[id];
        if (!c || !def_pos[id] || (flags[id] & 24u) || use_cnt[id] == 0u) continue;
        if (!def_pos[c] || (flags[c] & 8u) || use_cnt[c] != 1u) continue;
        flags[id] |= 32u;
        flags[c] |= 64u;
        n_strip++;
    }
    if (!n_strip) goto cleanup;

    // Pass 3: replace coordinate operand on OpImage* and compact out dead OpIsNan + OpSelect pairs in-place.
    uint32_t out = 5u;
    for (uint32_t i = 5; i < nw;) {
        uint32_t wc = w[i] >> 16, op = w[i] & 0xffffu;
        if (!wc || i + wc > nw) break;
        if ((op == 156 && wc == 4 && w[i + 2] < bound && (flags[w[i + 2]] & 64u) && def_pos[w[i + 2]] == i) ||
            (op == 169 && wc == 6 && w[i + 2] < bound && (flags[w[i + 2]] & 32u) && def_pos[w[i + 2]] == i)) {
            i += wc;
            continue;
        }
        if (out != i) memmove(&w[out], &w[i], wc * sizeof(uint32_t));
        if (op >= 87 && op <= 97 && wc >= 5) {
            uint32_t uv = w[out + 4];
            if (uv < bound && (flags[uv] & 32u)) w[out + 4] = src_id[uv];
        }
        out += wc;
        i += wc;
    }
    *nw_io = out;
    { static int logged; if (logged++ < 16) VKLOG("spv_strip_uv_nan: shader %016llx stripped %u UV NaN guard(s)", (unsigned long long)key, n_strip); }

cleanup:
    free(flags); free(src_id); free(cond_id); free(def_pos); free(use_cnt);
    return w;
}

// Sonic X Shadow Generations: the 6 ~1 MB HBAO+SSS shaders (258-261 depth samples per 960x540 px) start with a depth-cutoff
// early return that outputs vec4(1, 1, 1, 1). Forcing that first OpBranchConditional + its 4 OpSelect guards to true lets the
// driver's compiler fold the 54k-line shader into ~584 bytes (saves 133M+ texture fetches/frame).
static uint32_t *spv_shadow_fast_ao(uint32_t *w, uint32_t *nw_io, uint64_t key) {
    uint32_t nw = *nw_io;
    if ((DM_GAME_PROGRAM_ID & ~0xfffull) != 0x01005EA01C0FC000ull) return w;
    if (key != 0x04a06bd9a3eb9513ull && key != 0x2eabf2d9e1d0b58full &&
        key != 0x6b94643677044033ull && key != 0x090c64d6295296b3ull &&
        key != 0x80c1a3cc3b265b3dull && key != 0xbebf81ee4e183ac3ull) return w;
    static int on = -1;
    if (on < 0) { const char *e = getenv("DM_SXS_FAST_AO"); on = !(e && !strcmp(e, "0")); }
    if (!on || nw < 6 || !w[3] || w[3] > (1u << 20)) return w;
    uint32_t bool_ty = 0, true_id = 0, fn = 0;
    for (uint32_t i = 5; i < nw;) {
        uint32_t n = w[i] >> 16, op = w[i] & 0xffff;
        if (!n || i + n > nw) return w;
        if (op == 54) { fn = i; break; }
        if (op == 20 && n == 2) bool_ty = w[i + 1];
        else if (op == 41 && n == 3 && w[i + 1] == bool_ty) true_id = w[i + 2];
        i += n;
    }
    if (!fn || !bool_ty) return w;
    uint32_t bc_pos = 0, true_lbl = 0, sel_pos[4] = {0}; int nsel = 0, in_true = 0, hit_ret = 0;
    for (uint32_t i = fn; i < nw;) {
        uint32_t n = w[i] >> 16, op = w[i] & 0xffff;
        if (!n || i + n > nw) break;
        if (!bc_pos && op == 250 && n >= 4) {
            bc_pos = i; true_lbl = w[i + 2];
        } else if (bc_pos && !in_true && op == 248 && n >= 2 && w[i + 1] == true_lbl) {
            in_true = 1;
        } else if (in_true) {
            if (op == 169 && n == 6) {
                if (nsel >= 4) break;
                sel_pos[nsel++] = i;
            } else if (op == 253) {
                hit_ret = 1; break;
            } else if (op == 248 || op == 249 || op == 250) {
                break;
            }
        }
        i += n;
    }
    if (!bc_pos || nsel != 4 || !hit_ret) {
        VKLOG("[RED] Shadow fast AO: unexpected pattern in %016llx (bc=%u, nsel=%d, ret=%d)", (unsigned long long)key, bc_pos, nsel, hit_ret);
        return w;
    }
    if (!true_id) {
        uint32_t bound = w[3];
        uint32_t *o = malloc(((size_t)nw + 3) * 4);
        if (!o) return w;
        memcpy(o, w, (size_t)fn * 4);
        o[3] = bound + 1;
        o[fn] = 3u << 16 | 41; o[fn + 1] = bool_ty; o[fn + 2] = bound;   // OpConstantTrue
        memcpy(&o[fn + 3], &w[fn], (size_t)(nw - fn) * 4);
        free(w); w = o; nw += 3; true_id = bound;
        bc_pos += 3; for (int k = 0; k < 4; k++) sel_pos[k] += 3;
    }
    w[bc_pos + 1] = true_id;
    for (int k = 0; k < 4; k++) w[sel_pos[k] + 3] = true_id;
    *nw_io = nw;
    VKLOG("Shadow fast AO: early-return patched HBAO shader %016llx (%u B->fast)", (unsigned long long)key, nw * 4);
    return w;
}

static int spv_is_fsq_vs(const uint32_t *w, uint32_t nw, uint32_t in_locs, uint32_t vattr_mask) {
    if (!w || nw < 20 || nw > 4096 || in_locs || vattr_mask) return 0;
    uint32_t bound = w[3];
    if (!bound || bound > 65536) return 0;
    uint32_t fn = 0;
    int has_vi = 0, has_inst = 0, has_neg1 = 0;
    for (uint32_t i = 5; i < nw;) {
        uint32_t n = w[i] >> 16, op = w[i] & 0xffff;
        if (!n || i + n > nw) return 0;
        if (op == 54) { fn = i; break; }
        if (op == 71 && n >= 4 && w[i + 2] == 11) {
            if (w[i + 3] == 42 || w[i + 3] == 5) has_vi = 1;
            if (w[i + 3] == 43) has_inst = 1;
        }
        if (op == 43 && n == 4 && w[i + 3] == 0xbf800000u) has_neg1 = 1;
        i += n;
    }
    if (!fn || !has_vi || has_inst || !has_neg1) return 0;
    uint8_t *tag = calloc(bound, 1);
    uint8_t *pos_comp = calloc(bound, 1);
    int32_t *ci = malloc((size_t)bound * sizeof(int32_t));
    if (!tag || !pos_comp || !ci) { free(tag); free(pos_comp); free(ci); return 0; }
    for (uint32_t i = 0; i < bound; i++) ci[i] = -1;
    // tag bits: 1=mem/input taint ptr, 2=tainted value, 4=vi var, 8=pos struct/var, 16=ptr to pos struct
    for (uint32_t i = 5; i < fn;) {
        uint32_t n = w[i] >> 16, op = w[i] & 0xffff;
        if (op == 43 && n == 4 && w[i + 2] < bound && w[i + 3] <= 3u) ci[w[i + 2]] = (int32_t)w[i + 3];
        else if (op == 71 && n >= 4 && w[i + 1] < bound && w[i + 2] == 11) {
            if (w[i + 3] == 42 || w[i + 3] == 5) tag[w[i + 1]] |= 4;
            if (w[i + 3] == 0) tag[w[i + 1]] |= 8;
        } else if (op == 72 && n >= 5 && w[i + 1] < bound && w[i + 3] == 11 && w[i + 4] == 0 && w[i + 2] <= 3u) {
            tag[w[i + 1]] |= 8;
            pos_comp[w[i + 1]] = (uint8_t)(w[i + 2] + 1);   // member index + 1
        } else if (op == 32 && n >= 4 && w[i + 1] < bound && w[i + 3] < bound) {
            uint32_t sc = w[i + 2];
            if (sc == 2 || sc == 12 || sc == 11 || sc == 5349) tag[w[i + 1]] |= 1;
            if (sc == 3 && (tag[w[i + 3]] & 8)) { tag[w[i + 1]] |= 16; pos_comp[w[i + 1]] = pos_comp[w[i + 3]]; }
        } else if (op == 59 && n >= 4 && w[i + 1] < bound && w[i + 2] < bound) {
            uint32_t sc = w[i + 3];
            if (sc == 2 || sc == 12 || sc == 11 || sc == 5349 || (tag[w[i + 1]] & 1)) tag[w[i + 2]] |= 1;
            else if (sc == 1 && !(tag[w[i + 2]] & 4)) tag[w[i + 2]] |= 1;
            if (sc == 3 && ((tag[w[i + 1]] & 16) || (tag[w[i + 2]] & 8))) {
                tag[w[i + 2]] |= 8;
                if (tag[w[i + 1]] & 16) pos_comp[w[i + 2]] = pos_comp[w[i + 1]];
            }
        }
        i += n;
    }
    int pos_bad = 0, wrote_xy = 0;
    for (int pass = 0; pass < 2; pass++) {
        for (uint32_t i = fn; i < nw;) {
            uint32_t n = w[i] >> 16, op = w[i] & 0xffff;
            if (!n || i + n > nw) break;
            if ((op == 65 || op == 66) && n >= 4 && w[i + 2] < bound && w[i + 3] < bound) {
                uint32_t res = w[i + 2], base = w[i + 3];
                if (tag[base] & 1) tag[res] |= 1;
                if ((tag[base] & 8) && pos_comp[base]) {
                    uint8_t mem = pos_comp[base] - 1;
                    if (n >= 5 && w[i + 4] < bound && ci[w[i + 4]] == mem) {
                        if (n == 5) { tag[res] |= 32; pos_comp[res] = 10; }
                        else if (n == 6 && w[i + 5] < bound) {
                            tag[res] |= 32;
                            pos_comp[res] = ci[w[i + 5]] >= 0 && ci[w[i + 5]] <= 3 ? (uint8_t)(ci[w[i + 5]] + 1) : 5;
                        }
                    }
                }
            } else if (op == 61 && n >= 4 && w[i + 2] < bound && w[i + 3] < bound) {
                if (tag[w[i + 3]] & 3) tag[w[i + 2]] |= 2;
            } else if (op == 62 && n >= 3 && w[i + 1] < bound && w[i + 2] < bound) {
                uint32_t dst = w[i + 1], val = w[i + 2];
                if (tag[val] & 2) {
                    tag[dst] |= 2;
                    if (tag[dst] & 32) {
                        uint8_t c = pos_comp[dst];
                        if (c == 10 || c == 1 || c == 2 || c == 4 || c == 5) pos_bad = 1;
                    } else if (tag[dst] & 8) pos_bad = 1;
                }
                if (tag[dst] & 32) {
                    uint8_t c = pos_comp[dst];
                    if (c == 1) wrote_xy |= 1;
                    else if (c == 2) wrote_xy |= 2;
                    else if (c == 10) wrote_xy |= 3;
                }
            } else if (n >= 3 && w[i + 2] < bound && op != 54 && op != 55 && op != 59 && op != 248 && op != 71 && op != 72) {
                for (uint32_t j = 3; j < n; j++) {
                    if (op == 245 && ((j - 3) & 1)) continue;   // OpPhi block label
                    if (w[i + j] < bound && (tag[w[i + j]] & 2)) { tag[w[i + 2]] |= 2; break; }
                }
            }
            i += n;
        }
    }
    free(tag); free(pos_comp); free(ci);
    return !pos_bad && wrote_xy == 3;
}
static int spv_fp16_safe_glsl(uint32_t eo) {
    // Exclude transcendental/division ops (Pow, Exp, Log, Exp2, Log2, Sqrt,
    // InverseSqrt, Length, Normalize, Reflect) whose intermediate values overflow
    // FP16 (>65504 in HDR explosions) or underflow near zero into NaN/Inf.
    return eo == 4 || eo == 6 || eo == 37 || eo == 40 || eo == 43 || eo == 46 || eo == 48 ||
           eo == 49 || eo == 50 || eo == 79 || eo == 80 || eo == 81;
}
static int spv_fp16_range_glsl(uint32_t eo) {
    // Range/precision-sensitive transcendentals and vector norms (Pow, Exp, Log,
    // Exp2, Log2, Sqrt, InverseSqrt, Length, Distance, Normalize): their input
    // chains must stay FP32 so world-space distances (>256m -> len^2 > 65504)
    // and exponentials/logs cannot overflow or underflow FP16.
    return (eo >= 26 && eo <= 32) || eo == 66 || eo == 67 || eo == 69;
}
static void spv_fp16_op_range(uint32_t op, uint32_t n, uint32_t *lo, uint32_t *hi, uint32_t *step) {
    *step = 1u;
    if (op == 12) { *lo = 5u; *hi = n; }
    else if (op == 61) { *lo = 3u; *hi = n >= 4u ? 4u : 3u; }
    else if (op == 65 || op == 66) { *lo = 3u; *hi = n; }
    else if (op == 79) { *lo = 3u; *hi = n >= 5u ? 5u : n; }
    else if (op == 80) { *lo = 3u; *hi = n; }
    else if (op == 81) { *lo = 3u; *hi = n >= 4u ? 4u : 3u; }
    else if (op == 82) { *lo = 3u; *hi = n >= 5u ? 5u : n; }
    else if (op == 83) { *lo = 3u; *hi = n >= 4u ? 4u : 3u; }
    else if (op == 169) { *lo = 3u; *hi = n; }
    else if (op == 245) { *lo = 3u; *hi = n; *step = 2u; }
    else if (op == 127 || op == 129 || op == 131 || op == 133 || op == 136 || op == 139 || op == 140 ||
             (op >= 142 && op <= 148) || op == 156 || op == 157 || (op >= 180 && op <= 191)) {
        *lo = 3u; *hi = n;
    } else { *lo = 0u; *hi = 0u; }
}
static uint32_t *spv_fp16_relax_ex(uint32_t *w, uint32_t *nw_io, int is_cs) {
    static int on = -1, on_cs = -1;
    if (on < 0) { const char *e = getenv("DM_VK_FP16"); on = e ? atoi(e) : (!strcmp(vk_driver_kind(), "mali") ? 0 : 1); if (on < 0) on = 0; }
    if (on_cs < 0) { const char *e = getenv("DM_VK_FP16_CS"); on_cs = !(e && !atoi(e)); }
    uint32_t nw = *nw_io;
    if ((is_cs == 2 ? !on : is_cs ? !on_cs : !on) || !w || nw < 20 || w[0] != 0x07230203u) return w;
    uint32_t bound = w[3];
    if (!bound || bound > (1u << 20)) return w;
    uint32_t fn = 0, insert_pos = 0, glsl_ext = 0, f32_ty = 0, out_mask = 0;
    uint8_t *tag = calloc(bound, 1);
    uint8_t *ptr_sc = calloc(bound, 1);
    uint8_t *out_loc = calloc(bound, 1);
    uint32_t *ptr_root = calloc(bound, sizeof(uint32_t));
    if (!tag || !ptr_sc || !out_loc || !ptr_root) { free(tag); free(ptr_sc); free(out_loc); free(ptr_root); return w; }
    // tag bits: 1=f32/f32vec type, 2=already RelaxedPrecision, 4=forward taint, 8=backward taint, 16=candidate
    for (uint32_t i = 5; i < nw;) {
        uint32_t n = w[i] >> 16, op = w[i] & 0xffff;
        if (!n || i + n > nw) { free(tag); free(ptr_sc); free(out_loc); free(ptr_root); return w; }
        if (!insert_pos && ((op >= 19 && op <= 51) || op == 59 || op == 54)) insert_pos = i;
        if (op == 54) { fn = i; break; }
        if (op == 11 && n >= 5 && !memcmp(&w[i + 2], "GLSL.std.450", 12)) glsl_ext = w[i + 1];
        else if (op == 22 && n == 3 && w[i + 2] == 32 && w[i + 1] < bound) { f32_ty = w[i + 1]; tag[f32_ty] |= 1; }
        else if (op == 23 && n == 4 && f32_ty && w[i + 2] == f32_ty && w[i + 1] < bound) tag[w[i + 1]] |= 1;
        else if (op == 32 && n >= 4 && w[i + 1] < bound) {
            uint32_t sc = w[i + 2];
            ptr_sc[w[i + 1]] = (uint8_t)(sc < 254u ? sc + 1u : 255u);
        } else if (op == 59 && n >= 4 && w[i + 2] < bound) {
            uint32_t sc = w[i + 3], vid = w[i + 2];
            ptr_sc[vid] = (uint8_t)(sc < 254u ? sc + 1u : 255u);
            ptr_root[vid] = vid;
            if (sc == 3u && out_loc[vid]) out_mask |= 1u << (out_loc[vid] - 1u);
        } else if (op == 71 && n >= 3 && w[i + 1] < bound) {
            if (w[i + 2] == 0 || w[i + 2] == 42) tag[w[i + 1]] |= 2;   // RelaxedPrecision or NoContraction
            else if (w[i + 2] == 30 && n >= 4 && w[i + 3] < 8u) out_loc[w[i + 1]] = (uint8_t)(w[i + 3] + 1u);
            else if (w[i + 2] == 11 && n >= 4 &&
                     (w[i + 3] == 15 || (is_cs && (w[i + 3] == 26 || w[i + 3] == 27 || w[i + 3] == 28 || w[i + 3] == 29 || w[i + 3] == 41 || w[i + 3] == 4420))))
                tag[w[i + 1]] |= 4;   // BuiltIn FragCoord / compute invocation IDs
        }
        i += n;
    }
    free(out_loc);
    if (!fn || !insert_pos || !f32_ty || (!is_cs && on == 2 && __builtin_popcount(out_mask) < 3)) { free(tag); free(ptr_sc); free(ptr_root); return w; }
    uint32_t *ioff = malloc((size_t)(nw - fn) * sizeof(uint32_t));
    uint8_t *fetch_multi = calloc(bound, 1);
    uint8_t *prec_res = calloc(bound, 1);
    if (!ioff || !fetch_multi || !prec_res) { free(ioff); free(fetch_multi); free(prec_res); free(tag); free(ptr_sc); free(ptr_root); return w; }
    uint32_t ni = 0; int has_imgw = 0;
    for (uint32_t i = fn; i < nw;) {
        uint32_t n = w[i] >> 16, op = w[i] & 0xffff;
        if (!n || i + n > nw) break;
        ioff[ni++] = i;
        if (op == 99) has_imgw = 1;
        if (op == 59 && n >= 4 && w[i + 2] < bound) {
            uint32_t sc = w[i + 3], vid = w[i + 2];
            ptr_sc[vid] = (uint8_t)(sc < 254u ? sc + 1u : 255u);
            ptr_root[vid] = vid;
        } else if ((op == 65 || op == 66) && n >= 4 && w[i + 2] < bound && w[i + 3] < bound) {
            uint32_t res = w[i + 2], base = w[i + 3];
            ptr_sc[res] = ptr_sc[base];
            ptr_root[res] = ptr_root[base] ? ptr_root[base] : base;
        } else if (op == 79 && n >= 6) {
            if (w[i + 3] < bound) fetch_multi[w[i + 3]] = 1;
            if (w[i + 4] < bound) fetch_multi[w[i + 4]] = 1;
        } else if (op == 81 && n >= 5 && w[i + 4] > 0u) {
            if (w[i + 3] < bound) fetch_multi[w[i + 3]] = 1;
        }
        i += n;
    }
    if (is_cs && !has_imgw) { free(ioff); free(fetch_multi); free(prec_res); free(tag); free(ptr_sc); free(ptr_root); return w; }
    for (uint32_t k = 0; k < ni; k++) {
        uint32_t i = ioff[k], n = w[i] >> 16, op = w[i] & 0xffff;
        if (op == 87 || op == 88 || op == 91 || op == 92 || op == 95 || op == 98 || op == 105) {
            if (n >= 5 && w[i + 4] < bound) tag[w[i + 4]] |= 8;
            if (op != 105 && n > 6) for (uint32_t j = 6; j < n; j++) if (w[i + j] < bound) tag[w[i + j]] |= 8;
            if (op == 98 && n >= 3 && w[i + 2] < bound) tag[w[i + 2]] |= 4;
            else if (op == 95 && n >= 3 && w[i + 2] < bound && !fetch_multi[w[i + 2]]) tag[w[i + 2]] |= 4;
        } else if (op == 89 || op == 90 || op == 93 || op == 94 || op == 96 || op == 97) {
            if (n >= 5 && w[i + 4] < bound) tag[w[i + 4]] |= 8;
            if (n >= 6 && w[i + 5] < bound) tag[w[i + 5]] |= 8;
            if (n > 7) for (uint32_t j = 7; j < n; j++) if (w[i + j] < bound) tag[w[i + j]] |= 8;
        } else if (op == 99) {
            if (n >= 3 && w[i + 2] < bound) tag[w[i + 2]] |= 8;   // Coordinate stays FP32; pixel compute Texel output may be FP16
            if (!is_cs && n >= 4 && w[i + 3] < bound) tag[w[i + 3]] |= 8;
            if (n > 5) for (uint32_t j = 5; j < n; j++) if (w[i + j] < bound) tag[w[i + j]] |= 8;
        } else if ((op >= 207 && op <= 215) || op == 109 || op == 110 || op == 124) {
            for (uint32_t j = 3; j < n; j++) if (w[i + j] < bound) tag[w[i + j]] |= 8;
            if (n >= 3 && w[i + 2] < bound) {
                tag[w[i + 2]] |= 8;
                if (op == 124) tag[w[i + 2]] |= 4;
            }
        } else if (op == 57) {
            for (uint32_t j = 4; j < n; j++) if (w[i + j] < bound) tag[w[i + j]] |= 8;
            if (n >= 3 && w[i + 2] < bound) tag[w[i + 2]] |= (4 | 8);
        } else if (op == 62 && n >= 3) {
            uint32_t dst = w[i + 1], val = w[i + 2];
            uint8_t sc = dst < bound ? ptr_sc[dst] : 0;
            if ((sc == 13u || sc == 255u || (is_cs && sc == 5u)) && val < bound) tag[val] |= 8;
        } else if (op >= 227 && op <= 244) {
            for (uint32_t j = 3; j < n; j++) if (w[i + j] < bound) tag[w[i + j]] |= 8;
            if (n >= 3 && w[i + 2] < bound) tag[w[i + 2]] |= (4 | 8);
        } else if (op == 136 && n >= 5) {
            if (w[i + 3] < bound) tag[w[i + 3]] |= 8;
            if (w[i + 4] < bound) tag[w[i + 4]] |= 8;
            if (w[i + 2] < bound) prec_res[w[i + 2]] = 1;
        } else if (op == 12 && n >= 6 && glsl_ext && w[i + 3] == glsl_ext && spv_fp16_range_glsl(w[i + 4])) {
            for (uint32_t j = 5; j < n; j++) if (w[i + j] < bound) tag[w[i + j]] |= 8;
            if (w[i + 2] < bound && (w[i + 4] == 32 || w[i + 4] == 27 || w[i + 4] == 29)) prec_res[w[i + 2]] = 1;
        }
    }
    for (int p = 0; p < 3; p++) {
        for (uint32_t k = 0; k < ni; k++) {
            uint32_t i = ioff[k], n = w[i] >> 16, op = w[i] & 0xffff;
            if (op == 62 && n >= 3 && w[i + 1] < bound && w[i + 2] < bound && prec_res[w[i + 2]]) {
                uint8_t sc = ptr_sc[w[i + 1]];
                if (sc == 7u || sc == 8u) {
                    prec_res[w[i + 1]] = 1;
                    if (ptr_root[w[i + 1]] < bound) prec_res[ptr_root[w[i + 1]]] = 1;
                }
            } else if (op == 61 && n >= 4 && w[i + 2] < bound && w[i + 3] < bound) {
                uint32_t rt = ptr_root[w[i + 3]];
                if (prec_res[w[i + 3]] || (rt && rt < bound && prec_res[rt])) prec_res[w[i + 2]] = 1;
            } else if (op == 127 && n >= 4 && w[i + 2] < bound && w[i + 3] < bound && prec_res[w[i + 3]]) {
                prec_res[w[i + 2]] = 1;
                tag[w[i + 2]] |= 2;
            }
        }
    }
    for (uint32_t k = 0; k < ni; k++) {
        uint32_t i = ioff[k], n = w[i] >> 16, op = w[i] & 0xffff;
        if ((op == 129 || op == 131 || op == 133 || op == 142 ||
             (op == 12 && n >= 8 && glsl_ext && w[i + 3] == glsl_ext && w[i + 4] == 50)) && w[i + 2] < bound) {
            uint32_t lo = op == 12 ? 5u : 3u;
            for (uint32_t j = lo; j < n; j++) {
                if (w[i + j] < bound && prec_res[w[i + j]]) { tag[w[i + 2]] |= 2; break; }
            }
        }
    }
    for (int iter = 0; iter < 16; iter++) {
        int changed = 0;
        for (uint32_t k = 0; k < ni; k++) {
            uint32_t i = ioff[k], n = w[i] >> 16, op = w[i] & 0xffff;
            if (op == 62 && n >= 3) {
                uint32_t dst = w[i + 1], val = w[i + 2];
                if (val < bound && (tag[val] & 4) && dst < bound) {
                    uint8_t sc = ptr_sc[dst];
                    if (sc == 7u || sc == 8u) {
                        if (!(tag[dst] & 4)) { tag[dst] |= 4; changed = 1; }
                        uint32_t rt = ptr_root[dst];
                        if (rt && rt < bound && !(tag[rt] & 4)) { tag[rt] |= 4; changed = 1; }
                    }
                }
            } else if (op == 61 && n >= 4) {
                uint32_t res = w[i + 2], ptr = w[i + 3];
                uint32_t rt = ptr < bound ? ptr_root[ptr] : 0;
                uint8_t psc = ptr < bound ? ptr_sc[ptr] : 0;
                if (!psc && rt && rt < bound) psc = ptr_sc[rt];
                if (res < bound && !(tag[res] & 4) &&
                    ((is_cs && (psc == 5u || psc == 255u)) ||
                     (ptr < bound && (tag[ptr] & 4)) || (rt && rt < bound && (tag[rt] & 4)))) {
                    tag[res] |= 4; changed = 1;
                }
            } else if (n >= 3 && w[i + 2] < bound && !(tag[w[i + 2]] & 4)) {
                uint32_t lo = 0, hi = 0, step = 1;
                spv_fp16_op_range(op, n, &lo, &hi, &step);
                for (uint32_t j = lo; j < hi; j += step) {
                    if (w[i + j] < bound && (tag[w[i + j]] & 4)) { tag[w[i + 2]] |= 4; changed = 1; break; }
                }
            }
        }
        for (uint32_t k = ni; k > 0; k--) {
            uint32_t i = ioff[k - 1], n = w[i] >> 16, op = w[i] & 0xffff;
            if (op == 62 && n >= 3) {
                uint32_t dst = w[i + 1], val = w[i + 2];
                uint32_t rt = dst < bound ? ptr_root[dst] : 0;
                if (val < bound && !(tag[val] & 8) &&
                    ((dst < bound && (tag[dst] & 8)) || (rt && rt < bound && (tag[rt] & 8)))) {
                    tag[val] |= 8; changed = 1;
                }
            } else if (op == 61 && n >= 4) {
                uint32_t res = w[i + 2], ptr = w[i + 3];
                uint32_t rt = ptr < bound ? ptr_root[ptr] : 0;
                if (res < bound && (tag[res] & 8)) {
                    if (ptr < bound && !(tag[ptr] & 8)) { tag[ptr] |= 8; changed = 1; }
                    if (rt && rt < bound && !(tag[rt] & 8)) { tag[rt] |= 8; changed = 1; }
                }
            } else if (n >= 3 && w[i + 2] < bound && (tag[w[i + 2]] & 8)) {
                uint32_t lo = 0, hi = 0, step = 1;
                spv_fp16_op_range(op, n, &lo, &hi, &step);
                for (uint32_t j = lo; j < hi; j += step) {
                    uint32_t oid = w[i + j];
                    if (oid < bound && !(tag[oid] & 8)) { tag[oid] |= 8; changed = 1; }
                }
            }
        }
        if (!changed) break;
    }
    for (uint32_t k = 0; k < ni; k++) {
        uint32_t i = ioff[k], n = w[i] >> 16, op = w[i] & 0xffff;
        if (n >= 4 && w[i + 1] < bound && w[i + 2] < bound && (tag[w[i + 1]] & 1)) {
            int ok = (op == 127 || op == 129 || op == 131 || op == 133 || op == 142 || op == 148) ||
                     (op == 12 && n >= 5 && glsl_ext && w[i + 3] == glsl_ext && spv_fp16_safe_glsl(w[i + 4]));
            if (ok && !(tag[w[i + 2]] & (2 | 4 | 8))) tag[w[i + 2]] |= 16;
        }
    }
    uint32_t nadd = 0;
    for (uint32_t id = 1; id < bound; id++) if ((tag[id] & (16 | 8 | 4 | 2)) == 16) nadd++;
    if (!nadd) { free(ioff); free(fetch_multi); free(prec_res); free(tag); free(ptr_sc); free(ptr_root); return w; }
    uint32_t new_nw = nw + 3u * nadd;
    uint32_t *out = malloc((size_t)new_nw * 4);
    if (!out) { free(ioff); free(fetch_multi); free(prec_res); free(tag); free(ptr_sc); free(ptr_root); return w; }
    memcpy(out, w, (size_t)insert_pos * 4);
    uint32_t at = insert_pos;
    for (uint32_t id = 1; id < bound; id++) {
        if ((tag[id] & (16 | 8 | 4 | 2)) == 16) {
            out[at++] = (3u << 16) | 71u;
            out[at++] = id;
            out[at++] = 0u;
        }
    }
    memcpy(out + at, w + insert_pos, (size_t)(nw - insert_pos) * 4);
    free(ioff);
    free(fetch_multi);
    free(prec_res);
    free(tag);
    free(ptr_sc);
    free(ptr_root);
    free(w);
    *nw_io = new_nw;
    return out;
}
static uint32_t *spv_fp16_relax(uint32_t *w, uint32_t *nw_io) { return spv_fp16_relax_ex(w, nw_io, 0); }
static vkshader_t *vk_shader_q(uint64_t key, int stage, int quiet) {
    bundle_auto();
    struct { uint64_t key; uint64_t stage; } hk = {key, (uint64_t)stage};
    pthread_mutex_lock(&g_sh_mu);
    vkshader_t *s = nvn_hm_get(&g_shaders, &hk);
    if (s) { pthread_mutex_unlock(&g_sh_mu); return s == (void *)1 ? NULL : s; }
    const bent *e = g_bundle ? find(key) : NULL;
    if (!e) { nvn_hm_put(&g_shaders, &hk, (void *)1); pthread_mutex_unlock(&g_sh_mu);
              static int n; if (!quiet && n++ < 16) VKLOG("[RED] shader %016llx (stage %d) is not in the bundle", (unsigned long long)key, stage); return NULL; }
    pthread_mutex_unlock(&g_sh_mu);
    uint32_t nw = 0, *w = bundle_spv(e, &nw);   // copied or decompressed outside the lock
    pthread_mutex_lock(&g_sh_mu);
    if ((s = nvn_hm_get(&g_shaders, &hk))) { pthread_mutex_unlock(&g_sh_mu); free(w); return s == (void *)1 ? NULL : s; }   // another thread made it meanwhile
    if (!w) { nvn_hm_put(&g_shaders, &hk, (void *)1); pthread_mutex_unlock(&g_sh_mu); return NULL; }
    // reflection
    const uint8_t *r = g_bundle + e->refl_off; uint32_t hdr[5]; memcpy(hdr, r, 20);
    // Counts must fit this record, not merely the mapped file; widen before multiplying.
    if (20 + 20ull * hdr[0] + hdr[1] > e->refl_len) {
        VKLOG("[RED] shader %016llx: reflection exceeds its record: left out as if missing", (unsigned long long)key);
        free(w); nvn_hm_put(&g_shaders, &hk, (void *)1); pthread_mutex_unlock(&g_sh_mu); return NULL;
    }
    s = calloc(1, sizeof *s); s->key = key; s->stage = stage; s->set = set_of(stage);
    s->nbind = (int)hdr[0]; s->c1_len = hdr[1]; memcpy(s->local, hdr + 2, 12);
    s->b = (const dmsv_bind *)(r + 20); s->c1 = r + 20 + (size_t)20 * s->nbind;
    w = shader_patch_spv(s, w, &nw, stage, key, 1);
    s->wmem = spv_writes_mem(w, nw) ? 1 : 2;
    VkShaderModuleCreateInfo ci = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, (size_t)nw * 4, w};
    VkResult vr = vkCreateShaderModule(V.dev, &ci, NULL, &s->mod);
    if (vr) { VKLOG("[RED] shader %016llx: vkCreateShaderModule %d", (unsigned long long)key, vr); free(w); free(s); nvn_hm_put(&g_shaders, &hk, (void *)1); pthread_mutex_unlock(&g_sh_mu); return NULL; }
    if (vk_sys_ram_mb() <= 4608ull) { free(w); s->spv = NULL; s->nspv = 0; }
    else if (vk_sys_ram_mb() <= 6656ull && (vk_is_mali() || vk_is_adreno6xx() || vk_is_adreno7xx())) { free(w); s->spv = NULL; s->nspv = 0; }
    else { s->spv = w; s->nspv = nw; }
    // descriptor set layout: one entry per binding
    // The game's constant buffers and the driver segment are dynamic uniform buffers: their offset is given when the set is bound, so a set matches any draw's
    // with the same buffers (Unity updates a constant buffer before nearly every draw, and each update is a shadow at a new offset: NEO made a new set for
    // 94% of its draws, 5 ms a frame). Up to half the device's limit per stage, as the vertex and fragment sets share a pipeline layout. DM_VK_DYN_UBO=0: none.
    static int dyn_on = -1, dyn_sb_on = -1;
    if (dyn_on < 0) { const char *e = getenv("DM_VK_DYN_UBO"); dyn_on = !(e && !atoi(e)); }
    if (dyn_sb_on < 0) { const char *e = getenv("DM_VK_DYN_SSBO"); dyn_sb_on = (e && atoi(e) != 0); }
    uint32_t dynmax_ub = dyn_on ? V.props.limits.maxDescriptorSetUniformBuffersDynamic / 2 : 0;
    uint32_t dynmax_sb = (dyn_on && dyn_sb_on && V.props.limits.minStorageBufferOffsetAlignment <= 256)
        ? V.props.limits.maxDescriptorSetStorageBuffersDynamic / 2 : 0;
    VkDescriptorSetLayoutBinding lb[96]; uint32_t nl = 0, ndyn_ub = 0, ndyn_sb = 0;
    // Classify once, including shaders whose sets later hit the descriptor cache.
    // Keep the conservative path if the layout loop cannot visit every binding.
    s->direct_handles = s->readback_safe = s->nbind <= 96;
    s->vs_reads_mem = (stage == 0 && s->nbind > 96) ? 1 : 0;
    for (int i = 0; i < s->nbind && nl < 96; i++) {
        const dmsv_bind *b = &s->b[i];
        int k = b->kind, d = b->desc;
        if (stage == 0 && bind_reads_mem_vs((uint8_t)k))
            s->vs_reads_mem = 1;
        if (k == RK_TEX_UBO || k == RK_TBUF_UBO || k == RK_IMG_UBO || k == RK_SBUF_UBO || b->samp == RS_UBO)
            s->direct_handles = 0;
        if (k == RK_SBUF || k == RK_SBUF_UBO || k == RK_IMG || k == RK_IMG_UBO || k == RK_IMG_TBUF ||
            (d != RD_UBO && d != RD_SAMPLED && d != RD_TBUF && d != RD_IMAGE && d != RD_SAMPLER))
            s->readback_safe = 0;
        int dyn = 0;
        VkDescriptorType dtype = desc_type(b->desc);
        if (i < 64 && ((s->ubo_as_ssbo >> i) & 1ull)) {
            if (b->count == 1 && ndyn_sb < dynmax_sb) {
                dyn = 2; ndyn_sb++; s->ndyn++; dtype = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
            } else {
                dtype = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            }
        } else if (b->desc == RD_UBO && (b->kind == RK_CBUF || b->kind == RK_DRV) && b->count == 1 && ndyn_ub < dynmax_ub) {
            dyn = 1; ndyn_ub++; s->ndyn++; dtype = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
        } else if (b->desc == RD_SSBO && b->kind == RK_SBUF && b->count == 1 && ndyn_sb < dynmax_sb) {
            dyn = 2; ndyn_sb++; s->ndyn++; dtype = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
        }
        s->dyn[i] = (uint8_t)dyn;
        lb[nl++] = (VkDescriptorSetLayoutBinding){b->binding, dtype, b->count ? b->count : 32, stage_flag(stage), NULL};
    }
    s->dsl = shader_layout(lb, nl);
    nvn_hm_put(&g_shaders, &hk, s);
    pthread_mutex_unlock(&g_sh_mu);
    return s;
}
// Devices without shaderClipDistance must not receive shader modules that write
// the ClipDistance built-in. Shadow's translated vertex shaders carry it in the
// gl_PerVertex output block even on paths where clipping is optional. Remove
// that output member and its stores when the physical device does not advertise
// the feature; all other vertex outputs and their member indices stay intact.
static int spv_disable_clip_distance(uint32_t *w, uint32_t *nw_io, uint64_t key) {
    if (!w || !nw_io || *nw_io < 5 || w[0] != 0x07230203u) return 0;
    uint32_t nw = *nw_io, bound = w[3];
    if (!bound || bound > (1u << 20)) return 0;
    uint32_t clip_struct = 0, clip_member = UINT32_MAX;
    uint32_t *pointee = calloc(bound, sizeof *pointee), *constant = calloc(bound, sizeof *constant);
    uint8_t *ptr_storage = calloc(bound, 1), *constant_ok = calloc(bound, 1);
    uint8_t *output_var = calloc(bound, 1), *drop_id = calloc(bound, 1);
    if (!pointee || !constant || !ptr_storage || !constant_ok || !output_var || !drop_id) {
        free(pointee); free(constant); free(ptr_storage); free(constant_ok); free(output_var); free(drop_id);
        return 0;
    }
    int valid = 1, changed = 0;
    for (uint32_t i = 5; i < nw;) {
        uint32_t n = w[i] >> 16, op = w[i] & 0xffff;
        if (!n || i + n > nw) { valid = 0; break; }
        if (op == 72 && n >= 5 && w[i + 3] == 11 && w[i + 4] == 3) {
            if (clip_struct && (clip_struct != w[i + 1] || clip_member != w[i + 2])) { valid = 0; break; }
            clip_struct = w[i + 1]; clip_member = w[i + 2];
        } else if (op == 32 && n >= 4 && w[i + 1] < bound) {
            ptr_storage[w[i + 1]] = (uint8_t)(w[i + 2] < 255 ? w[i + 2] + 1 : 255);
            pointee[w[i + 1]] = w[i + 3];
        } else if (op == 43 && n == 4 && w[i + 2] < bound) {
            constant[w[i + 2]] = w[i + 3]; constant_ok[w[i + 2]] = 1;
        }
        i += n;
    }
    if (!valid || !clip_struct) goto done;
    for (uint32_t i = 5; i < nw;) {
        uint32_t n = w[i] >> 16, op = w[i] & 0xffff;
        if (op == 59 && n >= 4 && w[i + 2] < bound && w[i + 3] == 3 && w[i + 1] < bound &&
            ptr_storage[w[i + 1]] == 4 && pointee[w[i + 1]] == clip_struct) output_var[w[i + 2]] = 1;
        i += n;
    }
    for (uint32_t pass = 0; pass < bound; pass++) {
        int added = 0;
        for (uint32_t i = 5; i < nw;) {
            uint32_t n = w[i] >> 16, op = w[i] & 0xffff;
            if ((op == 65 || op == 66) && n >= 5 && w[i + 2] < bound && w[i + 3] < bound &&
                ((drop_id[w[i + 3]]) || (output_var[w[i + 3]] && w[i + 4] < bound && constant_ok[w[i + 4]] && constant[w[i + 4]] == clip_member))) {
                if (!drop_id[w[i + 2]]) { drop_id[w[i + 2]] = 1; added = changed = 1; }
            }
            i += n;
        }
        if (!added) break;
    }
    // ClipDistance is an output-only built-in in these shaders. Refuse an
    // incomplete rewrite rather than leave dangling SPIR-V references.
    for (uint32_t i = 5; i < nw;) {
        uint32_t n = w[i] >> 16, op = w[i] & 0xffff;
        if (op == 61 && n >= 4 && w[i + 3] < bound && drop_id[w[i + 3]]) { valid = 0; break; }
        if ((op == 63 || op == 64) && n >= 3 && w[i + 2] < bound && drop_id[w[i + 2]] &&
            (w[i + 1] >= bound || !drop_id[w[i + 1]])) { valid = 0; break; }
        i += n;
    }
    if (!valid) goto done;
    {
        uint32_t o = 5; int saw_clip_capability = 0;
        for (uint32_t i = 5; i < nw;) {
            uint32_t n = w[i] >> 16, op = w[i] & 0xffff;
            int drop = 0;
            if (op == 17 && n == 2 && w[i + 1] == 32) { drop = 1; saw_clip_capability = 1; }
            else if (op == 72 && n >= 5 && w[i + 1] == clip_struct) {
                if (w[i + 2] == clip_member && w[i + 3] == 11 && w[i + 4] == 3) drop = 1;
                else if (w[i + 2] > clip_member) w[i + 2]--;
            } else if (op == 6 && n >= 4 && w[i + 1] == clip_struct) {
                if (w[i + 2] == clip_member) drop = 1;
                else if (w[i + 2] > clip_member) w[i + 2]--;
            } else if (op == 30 && n >= 3 && w[i + 1] == clip_struct) {
                if (clip_member >= n - 2) { valid = 0; break; }
                uint32_t before = 2 + clip_member, after = before + 1;
                w[o] = w[i] - (1u << 16); w[o + 1] = w[i + 1];
                if (before > 2) memmove(w + o + 2, w + i + 2, (before - 2) * sizeof *w);
                memmove(w + o + before, w + i + after, (n - after) * sizeof *w);
                o += n - 1; i += n; changed = 1; continue;
            } else if ((op == 65 || op == 66) && n >= 3 && w[i + 2] < bound && drop_id[w[i + 2]]) drop = 1;
            else if (op == 62 && n >= 2 && w[i + 1] < bound && drop_id[w[i + 1]]) drop = 1;
            else if (op == 63 && n >= 3 && w[i + 1] < bound && drop_id[w[i + 1]]) drop = 1;
            else if (op == 5 && n >= 3 && w[i + 1] < bound && drop_id[w[i + 1]]) drop = 1;
            else if (op == 71 && n >= 3 && w[i + 1] < bound && drop_id[w[i + 1]]) drop = 1;
            if (!drop) { memmove(w + o, w + i, n * sizeof *w); o += n; }
            else changed = 1;
            i += n;
        }
        if (!valid) goto done;
        *nw_io = o;
        if (changed) {
            static int logged;
            if (logged++ < 8) VKLOG("shader %016llx: device lacks shaderClipDistance; removed ClipDistance output", (unsigned long long)key);
        }
        (void)saw_clip_capability;
    }
done:
    free(pointee); free(constant); free(ptr_storage); free(constant_ok); free(output_var); free(drop_id);
    return valid && changed;
}

// Arm Mali proprietary drivers (Issues #7/#10/#13/#14/#15/#21) miscompile or SIGSEGV in cmpbe_v2_compile_multiple_shaders
// when a shader indexes a Uniform vec4[N] with a dynamic vector-component OpAccessChain followed by scalar OpLoad.
// Rewrite each such OpAccessChain + OpLoad into a vec4 OpLoad, four OpCompositeExtract, and static OpIEqual/OpLogicalOr/OpSelect.
static uint32_t *spv_mali_ubo_dyn_comp(uint32_t *w, uint32_t *nw_io, uint64_t key) {
    if (!vk_quirk(VQ_MALI_UBO_DYN_COMP)) return w;
    if (!w || !nw_io || *nw_io < 20 || w[0] != 0x07230203u || !w[3] || w[3] > (1u << 20)) return w;
    uint32_t nw = *nw_io, bound = w[3], fn = 0;
    uint32_t *ty_pos = calloc(bound, sizeof *ty_pos);
    uint32_t *id_ty = calloc(bound, sizeof *id_ty);
    uint32_t *const_val = calloc(bound, sizeof *const_val);
    uint8_t *is_const = calloc(bound, 1);
    uint8_t *is_ubovar = calloc(bound, 1);
    uint8_t *ac_cand = calloc(bound, 1);
    uint8_t *bad_ptr = calloc(bound, 1);
    uint32_t *ac_comp = calloc(bound, sizeof *ac_comp);
    uint32_t *ac_vec_ty = calloc(bound, sizeof *ac_vec_ty);
    uint32_t *ac_ptr_vec_ty = calloc(bound, sizeof *ac_ptr_vec_ty);
    if (!ty_pos || !id_ty || !const_val || !is_const || !is_ubovar || !ac_cand || !bad_ptr || !ac_comp || !ac_vec_ty || !ac_ptr_vec_ty) {
        free(ty_pos); free(id_ty); free(const_val); free(is_const); free(is_ubovar);
        free(ac_cand); free(bad_ptr); free(ac_comp); free(ac_vec_ty); free(ac_ptr_vec_ty);
        return w;
    }
    uint32_t bool_ty = 0;
    for (uint32_t i = 5; i < nw;) {
        uint32_t n = w[i] >> 16, op = w[i] & 0xffff;
        if (!n || i + n > nw) { fn = 0; break; }
        if (op == 54) { fn = i; break; }
        if (op == 20 && n == 2 && w[i + 1] < bound) { bool_ty = w[i + 1]; ty_pos[w[i + 1]] = i; }
        else if ((op == 21 || op == 22 || op == 23 || op == 24 || op == 28 || op == 29 || op == 30 || op == 32) && n >= 2 && w[i + 1] < bound) {
            ty_pos[w[i + 1]] = i;
        } else if (op == 43 && n == 4 && w[i + 2] < bound) {
            id_ty[w[i + 2]] = w[i + 1];
            const_val[w[i + 2]] = w[i + 3];
            is_const[w[i + 2]] = 1;
        } else if (op == 59 && n >= 4 && w[i + 2] < bound && w[i + 1] < bound) {
            id_ty[w[i + 2]] = w[i + 1];
            if (w[i + 3] == 2u) is_ubovar[w[i + 2]] = 1;
        }
        i += n;
    }
    if (!fn) goto out;
    uint32_t ncand = 0;
    for (uint32_t i = fn; i < nw;) {
        uint32_t n = w[i] >> 16, op = w[i] & 0xffff;
        if (!n || i + n > nw) goto out;
        if (n >= 3 && op != 59 && op != 62 && op != 71 && op != 72 && op != 73 && op != 245 && op != 246 && op != 247 &&
            op != 248 && op != 249 && op != 250 && op != 251 && op != 252 && op != 253 && op != 254 && op != 56 && op != 55 &&
            w[i + 1] < bound && w[i + 2] < bound && ty_pos[w[i + 1]]) {
            id_ty[w[i + 2]] = w[i + 1];
        }
        if ((op == 65 || op == 66) && n >= 6 && w[i + 1] < bound && w[i + 2] < bound && w[i + 3] < bound && is_ubovar[w[i + 3]]) {
            uint32_t res_pty = w[i + 1], res_id = w[i + 2], base = w[i + 3], comp = w[i + n - 1];
            uint32_t rp = ty_pos[res_pty];
            uint32_t bp = id_ty[base] < bound ? ty_pos[id_ty[base]] : 0;
            uint32_t comp_ty = comp < bound ? id_ty[comp] : 0;
            uint32_t cp = comp_ty < bound ? ty_pos[comp_ty] : 0;
            if (rp && (w[rp] & 0xffffu) == 32 && w[rp + 2] == 2u &&
                bp && (w[bp] & 0xffffu) == 32 && w[bp + 2] == 2u &&
                comp < bound && !is_const[comp] && cp && (w[cp] & 0xffffu) == 21 && (w[cp] >> 16) >= 4 && w[cp + 2] == 32u) {
                uint32_t scalar_ty = w[rp + 3];
                uint32_t sp = scalar_ty < bound ? ty_pos[scalar_ty] : 0;
                uint32_t sop = sp ? (w[sp] & 0xffffu) : 0;
                if ((sop == 22 || sop == 21) && (w[sp] >> 16) >= 3 && w[sp + 2] == 32u) {
                    uint32_t cur = w[bp + 3];
                    for (uint32_t k = 4; k < n - 1 && cur && cur < bound; k++) {
                        uint32_t tp = ty_pos[cur]; if (!tp) { cur = 0; break; }
                        uint32_t top = w[tp] & 0xffffu, tn = w[tp] >> 16;
                        if (top == 30) {
                            uint32_t idx = w[i + k];
                            if (idx >= bound || !is_const[idx] || const_val[idx] + 2u >= tn) { cur = 0; break; }
                            cur = w[tp + 2u + const_val[idx]];
                        } else if (top == 28 || top == 29 || top == 24) {
                            cur = w[tp + 2];
                        } else {
                            cur = 0; break;
                        }
                    }
                    uint32_t vp = (cur && cur < bound) ? ty_pos[cur] : 0;
                    if (vp && (w[vp] & 0xffffu) == 23 && (w[vp] >> 16) == 4 && w[vp + 2] == scalar_ty && w[vp + 3] == 4u) {
                        ac_cand[res_id] = 1;
                        ac_comp[res_id] = comp;
                        ac_vec_ty[res_id] = cur;
                        ncand++;
                    }
                }
            }
        }
        i += n;
    }
    if (!ncand) goto out;
    for (uint32_t i = fn; i < nw;) {
        uint32_t n = w[i] >> 16, op = w[i] & 0xffff;
        if (op == 61 && n >= 4 && w[i + 3] < bound && ac_cand[w[i + 3]]) {
            uint32_t ptr = w[i + 3];
            uint32_t vp = ty_pos[ac_vec_ty[ptr]];
            if (w[i + 1] != w[vp + 2]) bad_ptr[ptr] = 1;
            for (uint32_t k = 4; k < n; k++) if (w[i + k] < bound && ac_cand[w[i + k]]) bad_ptr[w[i + k]] = 1;
        } else if ((op == 65 || op == 66) && n >= 3 && w[i + 2] < bound && ac_cand[w[i + 2]]) {
            for (uint32_t k = 3; k < n; k++) if (w[i + k] < bound && ac_cand[w[i + k]]) bad_ptr[w[i + k]] = 1;
        } else if (op == 12 && n >= 5) {
            for (uint32_t k = 5; k < n; k++) if (w[i + k] < bound && ac_cand[w[i + k]]) bad_ptr[w[i + k]] = 1;
        } else if ((op == 79 || op == 82) && n >= 5) {
            for (uint32_t k = 3; k < 5; k++) if (w[i + k] < bound && ac_cand[w[i + k]]) bad_ptr[w[i + k]] = 1;
        } else if (op == 81 && n >= 4) {
            if (w[i + 3] < bound && ac_cand[w[i + 3]]) bad_ptr[w[i + 3]] = 1;
        } else {
            uint32_t start = (n >= 3 && op != 59 && op != 62 && op != 245 && op != 246 && op != 247 &&
                              op != 248 && op != 249 && op != 250 && op != 251 && op != 252 && op != 253 && op != 254 && op != 56) ? 3u : 1u;
            for (uint32_t k = start; k < n; k++) if (w[i + k] < bound && ac_cand[w[i + k]]) bad_ptr[w[i + k]] = 1;
        }
        i += n;
    }
    uint32_t active_loads = 0;
    for (uint32_t i = fn; i < nw;) {
        uint32_t n = w[i] >> 16, op = w[i] & 0xffff;
        if (op == 61 && n >= 4 && w[i + 3] < bound && ac_cand[w[i + 3]] && !bad_ptr[w[i + 3]]) active_loads++;
        i += n;
    }
    if (!active_loads) goto out;
    uint32_t new_bound = bound, decl_words = 0;
    uint32_t emit_bool_id = bool_ty ? 0 : (bool_ty = new_bound++);
    if (emit_bool_id) decl_words += 2;
    struct { uint32_t vec_ty, ptr_ty, emit; } ptr_map[8]; int nptr_map = 0;
    struct { uint32_t int_ty, k[3], emit[3]; } const_map[4]; int nconst_map = 0;
    for (uint32_t i = fn; i < nw;) {
        uint32_t n = w[i] >> 16, op = w[i] & 0xffff;
        if ((op == 65 || op == 66) && n >= 6 && w[i + 2] < bound && ac_cand[w[i + 2]] && !bad_ptr[w[i + 2]]) {
            uint32_t pid = w[i + 2], vty = ac_vec_ty[pid], cty = id_ty[ac_comp[pid]];
            uint32_t pty = 0;
            for (int m = 0; m < nptr_map; m++) if (ptr_map[m].vec_ty == vty) { pty = ptr_map[m].ptr_ty; break; }
            if (!pty) {
                for (uint32_t j = 5; j < fn;) {
                    uint32_t jn = w[j] >> 16, jop = w[j] & 0xffff;
                    if (jop == 32 && jn == 4 && w[j + 2] == 2u && w[j + 3] == vty) { pty = w[j + 1]; break; }
                    j += jn;
                }
                if (nptr_map >= 8) goto out;
                uint32_t emit = pty ? 0 : 1u;
                if (!pty) { pty = new_bound++; decl_words += 4; }
                ptr_map[nptr_map].vec_ty = vty;
                ptr_map[nptr_map].ptr_ty = pty;
                ptr_map[nptr_map].emit = emit;
                nptr_map++;
            }
            ac_ptr_vec_ty[pid] = pty;
            int cm = -1;
            for (int m = 0; m < nconst_map; m++) if (const_map[m].int_ty == cty) { cm = m; break; }
            if (cm < 0) {
                if (nconst_map >= 4) goto out;
                cm = nconst_map++;
                memset(&const_map[cm], 0, sizeof const_map[cm]);
                const_map[cm].int_ty = cty;
                for (uint32_t j = 5; j < fn;) {
                    uint32_t jn = w[j] >> 16, jop = w[j] & 0xffff;
                    if (jop == 43 && jn == 4 && w[j + 1] == cty && w[j + 3] >= 1u && w[j + 3] <= 3u)
                        const_map[cm].k[w[j + 3] - 1u] = w[j + 2];
                    j += jn;
                }
                for (int c = 0; c < 3; c++) if (!const_map[cm].k[c]) {
                    const_map[cm].k[c] = new_bound++;
                    const_map[cm].emit[c] = 1;
                    decl_words += 4;
                }
            }
        }
        i += n;
    }
    uint64_t max_nw = (uint64_t)nw + decl_words + 58ull * active_loads;
    if (max_nw > (1u << 24)) goto out;
    uint32_t *out = malloc((size_t)max_nw * sizeof *out);
    if (!out) goto out;
    memcpy(out, w, (size_t)fn * sizeof *out);
    uint32_t o = fn;
    if (emit_bool_id) { out[o++] = (2u << 16) | 20u; out[o++] = emit_bool_id; }
    for (int m = 0; m < nptr_map; m++) if (ptr_map[m].emit) {
        out[o++] = (4u << 16) | 32u; out[o++] = ptr_map[m].ptr_ty; out[o++] = 2u; out[o++] = ptr_map[m].vec_ty;
    }
    for (int m = 0; m < nconst_map; m++) for (int c = 0; c < 3; c++) if (const_map[m].emit[c]) {
        out[o++] = (4u << 16) | 43u; out[o++] = const_map[m].int_ty; out[o++] = const_map[m].k[c]; out[o++] = (uint32_t)(c + 1);
    }
    uint32_t rewritten = 0;
    for (uint32_t i = fn; i < nw;) {
        uint32_t n = w[i] >> 16, op = w[i] & 0xffff;
        if ((op == 65 || op == 66) && n >= 6 && w[i + 2] < bound && ac_cand[w[i + 2]] && !bad_ptr[w[i + 2]]) {
            uint32_t pid = w[i + 2];
            out[o++] = ((n - 1u) << 16) | op;
            out[o++] = ac_ptr_vec_ty[pid];
            out[o++] = pid;
            for (uint32_t k = 3; k < n - 1u; k++) out[o++] = w[i + k];
        } else if (op == 61 && n >= 4 && w[i + 3] < bound && ac_cand[w[i + 3]] && !bad_ptr[w[i + 3]]) {
            uint32_t scalar_ty = w[i + 1], val_id = w[i + 2], ptr_id = w[i + 3];
            uint32_t vec_ty = ac_vec_ty[ptr_id], comp_id = ac_comp[ptr_id], cty = id_ty[comp_id];
            const uint32_t *k = NULL;
            for (int m = 0; m < nconst_map; m++) if (const_map[m].int_ty == cty) { k = const_map[m].k; break; }
            uint32_t vtmp = new_bound++, c0 = new_bound++, c1 = new_bound++, c2 = new_bound++, c3 = new_bound++;
            uint32_t e1 = new_bound++, e2 = new_bound++, e3 = new_bound++;
            uint32_t s01 = new_bound++, s23 = new_bound++, hi = new_bound++;
            out[o++] = (n << 16) | 61u; out[o++] = vec_ty; out[o++] = vtmp; out[o++] = ptr_id;
            for (uint32_t m = 4; m < n; m++) out[o++] = w[i + m];
            out[o++] = (5u << 16) | 81u; out[o++] = scalar_ty; out[o++] = c0; out[o++] = vtmp; out[o++] = 0u;
            out[o++] = (5u << 16) | 81u; out[o++] = scalar_ty; out[o++] = c1; out[o++] = vtmp; out[o++] = 1u;
            out[o++] = (5u << 16) | 81u; out[o++] = scalar_ty; out[o++] = c2; out[o++] = vtmp; out[o++] = 2u;
            out[o++] = (5u << 16) | 81u; out[o++] = scalar_ty; out[o++] = c3; out[o++] = vtmp; out[o++] = 3u;
            out[o++] = (5u << 16) | 170u; out[o++] = bool_ty; out[o++] = e1; out[o++] = comp_id; out[o++] = k[0];
            out[o++] = (5u << 16) | 170u; out[o++] = bool_ty; out[o++] = e2; out[o++] = comp_id; out[o++] = k[1];
            out[o++] = (5u << 16) | 170u; out[o++] = bool_ty; out[o++] = e3; out[o++] = comp_id; out[o++] = k[2];
            out[o++] = (6u << 16) | 169u; out[o++] = scalar_ty; out[o++] = s01; out[o++] = e1; out[o++] = c1; out[o++] = c0;
            out[o++] = (6u << 16) | 169u; out[o++] = scalar_ty; out[o++] = s23; out[o++] = e3; out[o++] = c3; out[o++] = c2;
            out[o++] = (5u << 16) | 167u; out[o++] = bool_ty; out[o++] = hi; out[o++] = e2; out[o++] = e3;
            out[o++] = (6u << 16) | 169u; out[o++] = scalar_ty; out[o++] = val_id; out[o++] = hi; out[o++] = s23; out[o++] = s01;
            rewritten++;
        } else {
            memcpy(out + o, w + i, (size_t)n * sizeof *out);
            o += n;
        }
        i += n;
    }
    out[3] = new_bound;
    *nw_io = o;
    free(w);
    w = out;
    { static int logged; if (logged++ < 8) VKLOG("Mali quirk: shader %016llx rewrote %u dynamic UBO vector-component loads", (unsigned long long)key, rewritten); }
out:
    free(ty_pos); free(id_ty); free(const_val); free(is_const); free(is_ubovar);
    free(ac_cand); free(bad_ptr); free(ac_comp); free(ac_vec_ty); free(ac_ptr_vec_ty);
    return w;
}

// Arm Mali Bifrost GPUs (e.g. Mali-G52 MC2, Issue #21) miscompile dynamic array indexing into Uniform
// buffers (bone matrix palettes), stretching skinned 3D character models. Promote dynamically-indexed
// RK_CBUF Uniform variables to NonWritable StorageBuffer (StorageClass 12) so reads use LD_BUFFER.
static int mali_ubo_ssbo_on(void) {
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("DM_VK_MALI_UBO_SSBO");
        on = (e && *e) ? (atoi(e) != 0) : vk_quirk(VQ_MALI_UBO_DYN_COMP);
    }
    return on;
}

static uint32_t *spv_mali_ubo_to_ssbo(vkshader_t *s, uint32_t *w, uint32_t *nw_io, uint64_t key, int init_meta) {
    if (!mali_ubo_ssbo_on() || !s || !s->b || !s->nbind) return w;
    if (!w || !nw_io || *nw_io < 20 || w[0] != 0x07230203u || w[1] < 0x00010300u || !w[3] || w[3] > (1u << 20)) return w;
    uint32_t nw = *nw_io, bound = w[3], fn = 0;
    uint32_t dec_end = 5, first_var = 0;
    uint32_t *var_binding = malloc(bound * sizeof *var_binding);
    uint8_t *has_nonwritable = calloc(bound, 1);
    uint8_t *is_const = calloc(bound, 1);
    uint32_t *ptr_storage = calloc(bound, sizeof *ptr_storage);
    uint32_t *ptr_pointee = calloc(bound, sizeof *ptr_pointee);
    uint32_t *var_pty = calloc(bound, sizeof *var_pty);
    int16_t *var_bind_idx = malloc(bound * sizeof *var_bind_idx);
    uint32_t *ptr_root = calloc(bound, sizeof *ptr_root);
    uint32_t *ac_pty = calloc(bound, sizeof *ac_pty);
    uint8_t *want_promote = calloc(bound, 1);
    uint8_t *bad_var = calloc(bound, 1);
    uint8_t *promote_var = calloc(bound, 1);
    uint32_t *var_sb_pty = calloc(bound, sizeof *var_sb_pty);
    uint32_t *ac_sb_pty = calloc(bound, sizeof *ac_sb_pty);
    if (!var_binding || !has_nonwritable || !is_const || !ptr_storage || !ptr_pointee || !var_pty ||
        !var_bind_idx || !ptr_root || !ac_pty || !want_promote || !bad_var || !promote_var ||
        !var_sb_pty || !ac_sb_pty) {
        goto out;
    }
    for (uint32_t i = 0; i < bound; i++) { var_binding[i] = UINT32_MAX; var_bind_idx[i] = -1; }
    for (uint32_t i = 5; i < nw;) {
        uint32_t n = w[i] >> 16, op = w[i] & 0xffff;
        if (!n || i + n > nw) { fn = 0; break; }
        if (op == 54) { fn = i; break; }
        if (dec_end == 5 && ((op >= 19 && op <= 52) || op == 59)) dec_end = i;
        if (!first_var && op == 59) first_var = i;
        if (op == 71 && n >= 4 && w[i + 1] < bound && w[i + 2] == 33u) {
            var_binding[w[i + 1]] = w[i + 3];
        } else if (op == 71 && n >= 3 && w[i + 1] < bound && w[i + 2] == 24u) {
            has_nonwritable[w[i + 1]] = 1;
        } else if (op >= 41 && op <= 52 && n >= 3 && w[i + 2] < bound) {
            is_const[w[i + 2]] = 1;
        } else if (op == 32 && n == 4 && w[i + 1] < bound) {
            ptr_storage[w[i + 1]] = w[i + 2];
            ptr_pointee[w[i + 1]] = w[i + 3];
        } else if (op == 59 && n >= 4 && w[i + 1] < bound && w[i + 2] < bound && w[i + 3] == 2u) {
            uint32_t vid = w[i + 2];
            var_pty[vid] = w[i + 1];
            uint32_t bnum = var_binding[vid];
            if (bnum != UINT32_MAX && ptr_storage[w[i + 1]] == 2u && ptr_pointee[w[i + 1]]) {
                for (int bi = 0; bi < s->nbind && bi < 64; bi++) {
                    if (s->b[bi].binding == bnum && s->b[bi].desc == RD_UBO && s->b[bi].kind == RK_CBUF && s->b[bi].count == 1) {
                        if (init_meta || ((s->ubo_as_ssbo >> bi) & 1ull)) {
                            var_bind_idx[vid] = (int16_t)bi;
                            ptr_root[vid] = vid;
                        }
                        break;
                    }
                }
            }
        }
        i += n;
    }
    if (!fn) goto out;
    if (!first_var) first_var = fn;
    for (uint32_t i = fn; i < nw;) {
        uint32_t n = w[i] >> 16, op = w[i] & 0xffff;
        if (!n || i + n > nw) goto out;
        if ((op == 65 || op == 66) && n >= 4 && w[i + 1] < bound && w[i + 2] < bound && w[i + 3] < bound) {
            uint32_t root = ptr_root[w[i + 3]];
            if (root) {
                ptr_root[w[i + 2]] = root;
                ac_pty[w[i + 2]] = w[i + 1];
                for (uint32_t k = 4; k < n; k++) {
                    if (w[i + k] >= bound || !is_const[w[i + k]]) { want_promote[root] = 1; break; }
                }
            }
        }
        i += n;
    }
    for (uint32_t i = fn; i < nw;) {
        uint32_t n = w[i] >> 16, op = w[i] & 0xffff;
        if (op == 61 && n >= 4) {
            for (uint32_t k = 4; k < n; k++) if (w[i + k] < bound && ptr_root[w[i + k]]) bad_var[ptr_root[w[i + k]]] = 1;
        } else if ((op == 65 || op == 66) && n >= 4) {
            for (uint32_t k = 4; k < n; k++) if (w[i + k] < bound && ptr_root[w[i + k]]) bad_var[ptr_root[w[i + k]]] = 1;
        } else {
            uint32_t start = (n >= 3 && op != 59 && op != 62 && op != 55 && op != 56 &&
                              !(op >= 71 && op <= 75) && !(op >= 245 && op <= 254)) ? 3u : 1u;
            for (uint32_t k = start; k < n; k++) if (w[i + k] < bound && ptr_root[w[i + k]]) bad_var[ptr_root[w[i + k]]] = 1;
        }
        i += n;
    }
    uint32_t ssbo_count = 0;
    for (int bi = 0; bi < s->nbind; bi++) if (s->b[bi].desc == RD_SSBO) ssbo_count++;
    uint32_t ssbo_max = V.props.limits.maxPerStageDescriptorStorageBuffers ? V.props.limits.maxPerStageDescriptorStorageBuffers : 16u;
    uint32_t promoted = 0;
    for (uint32_t i = 5; i < fn;) {
        uint32_t n = w[i] >> 16, op = w[i] & 0xffff;
        if (op == 59 && n >= 4 && w[i + 2] < bound && w[i + 3] == 2u) {
            uint32_t vid = w[i + 2];
            if (var_bind_idx[vid] >= 0 && want_promote[vid] && !bad_var[vid]) {
                if (!init_meta || ssbo_count < ssbo_max) {
                    promote_var[vid] = 1;
                    ssbo_count++;
                    promoted++;
                }
            }
        }
        i += n;
    }
    if (!promoted) goto out;
    struct { uint32_t pointee, sb_pty, emit; } sb_map[32];
    int nsb_map = 0;
    uint32_t new_bound = bound, emit_ptrs = 0, emit_nw = 0;
    for (uint32_t i = 5; i < fn;) {
        uint32_t n = w[i] >> 16, op = w[i] & 0xffff;
        if (op == 59 && n >= 4 && w[i + 2] < bound && promote_var[w[i + 2]]) {
            uint32_t vid = w[i + 2], pt = ptr_pointee[var_pty[vid]];
            uint32_t sb_pty = 0;
            for (int m = 0; m < nsb_map; m++) if (sb_map[m].pointee == pt) { sb_pty = sb_map[m].sb_pty; break; }
            if (!sb_pty) {
                for (uint32_t j = 5; j < fn;) {
                    uint32_t jn = w[j] >> 16, jop = w[j] & 0xffff;
                    if (jop == 32 && jn == 4 && w[j + 2] == 12u && w[j + 3] == pt) { sb_pty = w[j + 1]; break; }
                    j += jn;
                }
                if (nsb_map >= 32) goto out;
                uint32_t em = sb_pty ? 0u : 1u;
                if (!sb_pty) { sb_pty = new_bound++; emit_ptrs++; }
                sb_map[nsb_map].pointee = pt; sb_map[nsb_map].sb_pty = sb_pty; sb_map[nsb_map].emit = em;
                nsb_map++;
            }
            var_sb_pty[vid] = sb_pty;
            if (!has_nonwritable[vid]) emit_nw++;
        }
        i += n;
    }
    for (uint32_t i = fn; i < nw;) {
        uint32_t n = w[i] >> 16, op = w[i] & 0xffff;
        if ((op == 65 || op == 66) && n >= 4 && w[i + 2] < bound) {
            uint32_t rid = w[i + 2], root = ptr_root[rid];
            if (root && promote_var[root]) {
                uint32_t pt = ptr_pointee[ac_pty[rid]];
                if (!pt || ptr_storage[ac_pty[rid]] != 2u) goto out;
                uint32_t sb_pty = 0;
                for (int m = 0; m < nsb_map; m++) if (sb_map[m].pointee == pt) { sb_pty = sb_map[m].sb_pty; break; }
                if (!sb_pty) {
                    for (uint32_t j = 5; j < fn;) {
                        uint32_t jn = w[j] >> 16, jop = w[j] & 0xffff;
                        if (jop == 32 && jn == 4 && w[j + 2] == 12u && w[j + 3] == pt) { sb_pty = w[j + 1]; break; }
                        j += jn;
                    }
                    if (nsb_map >= 32) goto out;
                    uint32_t em = sb_pty ? 0u : 1u;
                    if (!sb_pty) { sb_pty = new_bound++; emit_ptrs++; }
                    sb_map[nsb_map].pointee = pt; sb_map[nsb_map].sb_pty = sb_pty; sb_map[nsb_map].emit = em;
                    nsb_map++;
                }
                ac_sb_pty[rid] = sb_pty;
            }
        }
        i += n;
    }
    uint64_t max_nw = (uint64_t)nw + 3ull * emit_nw + 4ull * emit_ptrs;
    if (max_nw > (1u << 24)) goto out;
    uint32_t *out = malloc((size_t)max_nw * sizeof *out);
    if (!out) goto out;
    memcpy(out, w, (size_t)dec_end * sizeof *out);
    uint32_t o = dec_end;
    for (uint32_t i = 5; i < fn;) {
        uint32_t n = w[i] >> 16, op = w[i] & 0xffff;
        if (op == 59 && n >= 4 && w[i + 2] < bound && promote_var[w[i + 2]] && !has_nonwritable[w[i + 2]]) {
            out[o++] = (3u << 16) | 71u; out[o++] = w[i + 2]; out[o++] = 24u;
        }
        i += n;
    }
    if (first_var > dec_end) {
        memcpy(out + o, w + dec_end, (size_t)(first_var - dec_end) * sizeof *out);
        o += first_var - dec_end;
    }
    for (uint32_t i = first_var; i < fn;) {
        uint32_t n = w[i] >> 16, op = w[i] & 0xffff;
        if (op == 59 && n >= 4 && w[i + 2] < bound && promote_var[w[i + 2]]) {
            uint32_t sb_pty = var_sb_pty[w[i + 2]];
            for (int m = 0; m < nsb_map; m++) {
                if (sb_map[m].sb_pty == sb_pty && sb_map[m].emit) {
                    out[o++] = (4u << 16) | 32u; out[o++] = sb_map[m].sb_pty; out[o++] = 12u; out[o++] = sb_map[m].pointee;
                    sb_map[m].emit = 0;
                    break;
                }
            }
        }
        memcpy(out + o, w + i, (size_t)n * sizeof *out);
        if (op == 59 && n >= 4 && w[i + 2] < bound && promote_var[w[i + 2]]) {
            out[o + 1] = var_sb_pty[w[i + 2]];
            out[o + 3] = 12u;
        }
        o += n;
        i += n;
    }
    for (int m = 0; m < nsb_map; m++) if (sb_map[m].emit) {
        out[o++] = (4u << 16) | 32u; out[o++] = sb_map[m].sb_pty; out[o++] = 12u; out[o++] = sb_map[m].pointee;
    }
    for (uint32_t i = fn; i < nw;) {
        uint32_t n = w[i] >> 16, op = w[i] & 0xffff;
        memcpy(out + o, w + i, (size_t)n * sizeof *out);
        if ((op == 65 || op == 66) && n >= 4 && w[i + 2] < bound) {
            uint32_t rid = w[i + 2], root = ptr_root[rid];
            if (root && promote_var[root]) out[o + 1] = ac_sb_pty[rid];
        }
        o += n;
        i += n;
    }
    out[3] = new_bound;
    *nw_io = o;
    free(w);
    w = out;
    if (init_meta) {
        for (uint32_t v = 0; v < bound; v++) if (promote_var[v] && var_bind_idx[v] >= 0) s->ubo_as_ssbo |= 1ull << var_bind_idx[v];
        static int logged;
        if (logged++ < 8) VKLOG("Mali quirk: shader %016llx promoted %u dynamic-index UBO(s) to StorageBuffer (mask %#llx)", (unsigned long long)key, promoted, (unsigned long long)s->ubo_as_ssbo);
    }
out:
    free(var_binding); free(has_nonwritable); free(is_const); free(ptr_storage); free(ptr_pointee);
    free(var_pty); free(var_bind_idx); free(ptr_root); free(ac_pty); free(want_promote);
    free(bad_var); free(promote_var); free(var_sb_pty); free(ac_sb_pty);
    return w;
}

static uint32_t *shader_patch_spv(vkshader_t *s, uint32_t *w, uint32_t *nw_io, int stage, uint64_t key, int init_meta) {
    uint32_t nw = *nw_io;
    int clip_builtin = 0, clip_cap = 0;
    int interlock_used = 0;
    int f64_used = 0, fs_discard = 0, xfb_seen = 0, depth_repl = 0; uint32_t xb = 4;
    for (uint32_t i = 5; i < nw;) { uint32_t n = w[i] >> 16, op = w[i] & 0xffff; if (!n) break;
        if (op == 71 && n >= 4 && w[i + 2] == 34) w[i + 3] = (uint32_t)s->set;
        if (op == 5364 || op == 5365) interlock_used = 1;
        if (op == 17 && n == 2 && w[i + 1] == 32) clip_cap = 1;
        if ((op == 72 && n == 5 && w[i + 3] == 11 && w[i + 4] == 3) ||
            (op == 71 && n == 4 && w[i + 2] == 11 && w[i + 3] == 3)) clip_builtin = 1;
        if (op == 22 && n == 3 && w[i + 2] == 64) f64_used = 1;
        if (op == 16 && n >= 3 && w[i + 2] == 11) xfb_seen = 1;
        if (op == 16 && n >= 3 && (w[i + 2] == 12 || w[i + 2] == 14 || w[i + 2] == 15)) depth_repl = 1;
        if (stage == 1 && (op == 252 || op == 4416 || op == 5380)) fs_discard = 1;
        if (init_meta) {
            uint32_t d = op == 71 && n >= 4 ? w[i + 2] : op == 72 && n >= 5 ? w[i + 3] : 0;
            uint32_t v = op == 71 ? w[i + 3] : op == 72 && n >= 5 ? w[i + 4] : 0;
            if (d == 36) xb = v; else if (d == 37 && xb < 4) s->xfb_stride[xb] = v;
        }
        i += n;
    }
    if (init_meta) { s->xfb = xfb_seen; s->depth_repl = depth_repl; s->fs_discard = (uint8_t)fs_discard; }
    if (xfb_seen && !V.has_xfb) { uint32_t o = 5;
        for (uint32_t i = 5; i < nw;) { uint32_t n = w[i] >> 16, op = w[i] & 0xffff; if (!n || i + n > nw) { while (i < nw) w[o++] = w[i++]; break; }
            int drop = (op == 17 && n == 2 && w[i + 1] == 53) || (op == 16 && n >= 3 && w[i + 2] == 11) ||
                       (op == 71 && n >= 3 && (w[i + 2] == 36 || w[i + 2] == 37)) || (op == 72 && n >= 4 && (w[i + 3] == 36 || w[i + 3] == 37));
            if (drop) i += n; else for (uint32_t k = 0; k < n; k++) w[o++] = w[i++]; }
        nw = o; if (init_meta) { s->xfb = 0; VKRED_ONCE(90, "the device has no transform feedback: shaders that capture it run without"); }
    }
    // Shadow VS b20e095ec78448cc writes a computed ClipDistance without
    // OpCapability ClipDistance. Reuse an unused Float64 declaration when possible.
    int need_clip = V.has_clip_distance && clip_builtin && !clip_cap;
    if (!f64_used) for (uint32_t i = 5; i < nw;) {
        uint32_t n = w[i] >> 16, op = w[i] & 0xffff;
        if (!n || op != 17) break;
        if (n == 2 && w[i + 1] == 10) {
            w[i + 1] = need_clip ? 32u : 1u;
            need_clip = 0;
        }
        i += n;
    }
    if (need_clip) {
        uint32_t *expanded = realloc(w, ((size_t)nw + 2) * sizeof *w);
        if (expanded) {
            w = expanded;
            memmove(w + 7, w + 5, (nw - 5) * sizeof *w);
            w[5] = (2u << 16) | 17u;
            w[6] = 32;
            nw += 2;
        } else VKLOG("[RED] shader %016llx: no memory for ClipDistance capability", (unsigned long long)key);
    }
    // Capabilities and extensions precede the module body. Compact just this
    // prefix, then move the unchanged tail once.
    if (!interlock_used) {
        uint32_t i = 5, o = 5;
        while (i < nw) {
            uint32_t n = w[i] >> 16, op = w[i] & 0xffff;
            if (!n || n > nw - i || (op != 17 && op != 10)) break;
            int drop = (op == 17 && n == 2 && (w[i + 1] == 5378 || w[i + 1] == 5363 || w[i + 1] == 5372)) ||
                       (op == 10 && n >= 10 && !memcmp(w + i + 1, "SPV_EXT_fragment_shader_interlock", 33));
            if (!drop) {
                if (o != i) memmove(w + o, w + i, n * sizeof *w);
                o += n;
            }
            i += n;
        }
        if (o != i) {
            memmove(w + o, w + i, (nw - i) * sizeof *w);
            nw -= i - o;
        }
    }
    static int one_lane = -1; if (one_lane < 0) { const char *e = getenv("DM_VK_SUBGROUP_ONE_LANE"); one_lane = !(e && !atoi(e)); if (!one_lane) VKLOG("subgroups: no one-invocation rewrite (DM_VK_SUBGROUP_ONE_LANE=0)"); }
    if (one_lane) { uint32_t ops = (V.sg_size > 0 && V.sg_size < 32) ? 0 : (V.sg_stages & stage_flag(stage) ? V.sg_ops : 0); if (stage != 1 && stage != 5 && !V.sg_quad_all) ops &= ~(uint32_t)VK_SUBGROUP_FEATURE_QUAD_BIT;
      char why[64]; uint32_t n2 = 0, *w2 = spv_one_lane(w, nw, ops, &n2, why, sizeof why);
      if (w2) { free(w); w = w2; nw = n2; if (init_meta) VKLOG("shader %016llx (stage %d): subgroups of one invocation (the device's subgroup operations in this stage: %#x)", (unsigned long long)key, stage, ops); }
      else if (why[0] && init_meta) VKLOG("[RED] shader %016llx (stage %d) uses subgroup operations the device lacks in this stage (it has %#x), and %s is not covered by the one-invocation rewrite: left as it is", (unsigned long long)key, stage, ops, why); }
    if (stage == 0) { uint32_t n2 = 0, *w2 = spv_vs_init(w, nw, &n2); if (w2) { free(w); w = w2; nw = n2; } }
    { static int on = -1; if (on < 0) { const char *e = getenv("DM_VK_NAN_MINMAX"); on = !(e && !strcmp(e, "0")); }
      uint32_t glsl = 0;
      for (uint32_t i = 5; on && i < nw;) { uint32_t n = w[i] >> 16, op = w[i] & 0xffff; if (!n || i + n > nw) break;
          if (op == 11 && n >= 3 && !memcmp(&w[i + 2], "GLSL.std.450", 12)) glsl = w[i + 1];
          else if (op == 12 && n >= 5 && glsl && w[i + 3] == glsl) { uint32_t *x = &w[i + 4];
              if (*x == 37) *x = 79; else if (*x == 40) *x = 80; else if (*x == 43) *x = 81; }
          i += n; } }
    w = spv_mali_ubo_dyn_comp(w, &nw, key);
    w = spv_mali_ubo_to_ssbo(s, w, &nw, key, init_meta);
    spv_shadow_gbuf_unorm8(w, nw, stage, key);
    if (stage == 5) spv_shadow_fast_ssss(w, nw, key);
    if (stage == 1) w = spv_shadow_fast_ao(w, &nw, key);
    if (stage == 1) w = spv_shadow_fix_cc_loop(w, &nw, key);
    w = spv_clamp_fn_array_idx(w, &nw, key);
    w = spv_strip_uv_nan_guard(w, &nw, key);
    if (stage == 1 && !s->depth_repl) w = spv_fp16_relax(w, &nw);
    else if (stage == 5) {
        int sxs_light_cs = (DM_GAME_PROGRAM_ID & ~0xfffull) == 0x01005EA01C0FC000ull &&
                           (key == 0xb8615fe92535c6faull || key == 0x0ac18878bfffc3eaull);
        w = spv_fp16_relax_ex(w, &nw, sxs_light_cs ? 2 : 1);
    }
    if (stage == 0 && clip_builtin && !V.has_clip_distance) spv_disable_clip_distance(w, &nw, key);
    if (init_meta) {
        spv_io_locs(w, nw, &s->in_locs, &s->out_locs);
        if (stage == 0) s->vs_fsq = (uint8_t)spv_is_fsq_vs(w, nw, s->in_locs, s->local[0]);
    }
    *nw_io = nw;
    return w;
}
// Integer texels. Maxwell's texture instructions return the texel's 32-bit words as they are, and the shader decides what they mean; the translator declares
// every sampled image as float, which matches only float views. A view of an integer format, or the stencil of a depth-stencil texture (DepthStencilMode
// STENCIL), must be read through a uint / int image in Vulkan, and Adreno converts the value otherwise. Xenoblade Chronicles 3 tags each pixel's material
// for its lighting from the stencil's bit 3 (shader 094f4afb9c876459 tests the raw word & 8): read as float, every tag was 0 and the lit scene was black.
// A variant of the module retypes those bindings' images to uint / int and bitcasts each texel read back to float, which gives the shader the raw words.
// Storage texel buffers too: a store (OpImageWrite) of a vec4 of floats into a retyped image is bitcast to the integer type first, so the words land as written.
// Final Fantasy Resonance (Unreal Engine 5.6) builds its particle index tables in R32UI buffers its compute shaders write through float images (812650f2ed1cba0d
// stores four floats of a uniform buffer); through the R32_UINT views its battle's haze and dust sprites (vertex shader fb570ef861debd17) drew nothing, with the
// variant they draw (a frame with that shader left out differs in those areas)
typedef struct { const uint32_t *w; uint32_t fn, bound, *at, *nt, nnt; struct { uint32_t old, kind, id; } map[64]; int nmap; } spvi;
static uint32_t spvi_find(const uint32_t *a, uint32_t lo, uint32_t hi, uint32_t op, const uint32_t *ops, uint32_t nops) {   // a declaration op with these operands (after the result id)
    for (uint32_t j = lo; j < hi;) { uint32_t m = a[j] >> 16; if (!m) break; if ((a[j] & 0xffff) == op && m == nops + 2 && !memcmp(&a[j + 2], ops, nops * 4)) return a[j + 1]; j += m; }
    return 0;
}
static uint32_t spvi_decl(spvi *c, uint32_t op, const uint32_t *ops, uint32_t nops, int reuse) {   // an existing declaration, or a new one
    uint32_t id = reuse ? spvi_find(c->w, 5, c->fn, op, ops, nops) : 0; if (!id && reuse) id = spvi_find(c->nt, 0, c->nnt, op, ops, nops);
    if (id || c->nnt + nops + 2 > 4096) return id;
    id = c->bound++; c->nt[c->nnt++] = (nops + 2) << 16 | op; c->nt[c->nnt++] = id; memcpy(&c->nt[c->nnt], ops, nops * 4); c->nnt += nops; return id;
}
static uint32_t spvi_scalar(spvi *c, uint32_t k) { uint32_t o[2] = {32, k - 1}; return spvi_decl(c, 21, o, 2, 1); }   // OpTypeInt 32, unsigned (kind 1) / signed (2)
static uint32_t spvi_vec4(spvi *c, uint32_t k) { uint32_t o[2] = {spvi_scalar(c, k), 4}; return spvi_decl(c, 23, o, 2, 1); }
// the type for old with its image's sampled type made uint / int: images, sampled images, arrays of them, pointers to those
static uint32_t spvi_type(spvi *c, uint32_t old, uint32_t k) {
    for (int j = 0; j < c->nmap; j++) if (c->map[j].old == old && c->map[j].kind == k) return c->map[j].id;
    uint32_t i = old < c->bound ? c->at[old] : 0; if (!i) return 0;
    uint32_t n = c->w[i] >> 16, op = c->w[i] & 0xffff, d[12]; if (n > 12 || n < 3) return 0; memcpy(d, &c->w[i + 2], (n - 2) * 4);
    if (op == 25) d[0] = spvi_scalar(c, k);                                                                          // OpTypeImage: the sampled type
    else if (op == 27 || op == 28 || op == 29) { if (!(d[0] = spvi_type(c, d[0], k))) return 0; }                  // OpTypeSampledImage, OpTypeArray, OpTypeRuntimeArray
    else if (op == 32 && n == 4) { if (!(d[1] = spvi_type(c, d[1], k))) return 0; }                                // OpTypePointer
    else return 0;
    uint32_t id = spvi_decl(c, op, d, n - 2, op != 28 && op != 29); if (!id) return 0;
    if (c->nmap < 64) c->map[c->nmap++] = (typeof(c->map[0])){old, k, id};
    return id;
}
static uint32_t *spv_int_images(const uint32_t *w, uint32_t nw, const uint16_t *bind, const uint8_t *kind, int nb, uint32_t *onw) {
    spvi c = {.w = w, .fn = nw, .bound = w[3]};
    for (uint32_t i = 5; i < nw;) { uint32_t n = w[i] >> 16; if (!n) return NULL; if ((w[i] & 0xffff) == 54) { c.fn = i; break; } i += n; }   // the first OpFunction
    uint32_t base = c.bound; c.at = calloc(base, sizeof *c.at); c.nt = malloc(4096 * 4);
    uint8_t *taint = calloc(base, 1);   // ids that are (pointers to) the retyped images: their kind
    for (uint32_t i = 5; i < c.fn;) { uint32_t n = w[i] >> 16, op = w[i] & 0xffff;
        if (op >= 19 && op <= 39 && w[i + 1] < base) c.at[w[i + 1]] = i;   // OpType*
        if (op == 71 && n >= 4 && w[i + 2] == 33) for (int k = 0; k < nb; k++) if (w[i + 3] == bind[k] && w[i + 1] < base) taint[w[i + 1]] = kind[k];   // OpDecorate Binding
        i += n; }
    // the functions, rewritten apart: every new type they need is known before the declarations are written
    uint32_t *fb = malloc(((size_t)(nw - c.fn) * 2 + 16) * 4), nf = 0, *mv = malloc(1024 * 4), nmv = 0; int ok = 1;
    for (uint32_t i = 5; i < c.fn && ok;) { uint32_t n = w[i] >> 16;   // the retyped variables, with their new pointer types
        if ((w[i] & 0xffff) == 59 && w[i + 2] < base && taint[w[i + 2]]) { uint32_t t = spvi_type(&c, w[i + 1], taint[w[i + 2]]); if (!t || nmv + n > 1024) ok = 0; else { memcpy(&mv[nmv], &w[i], n * 4); mv[nmv + 1] = t; nmv += n; } }
        i += n; }
    for (uint32_t i = c.fn; i < nw && ok;) { uint32_t n = w[i] >> 16, op = w[i] & 0xffff; if (!n) { ok = 0; break; }
        uint32_t *x = &fb[nf]; memcpy(x, &w[i], n * 4); nf += n;
        uint32_t src = n >= 4 ? w[i + 3] : 0, k = src && src < base ? taint[src] : 0;
        if (op == 99 && n >= 4 && w[i + 1] < base && taint[w[i + 1]]) {   // ImageWrite image coord texel: the texel (a vec4 of floats) bitcast to the integer vec4
            uint32_t kk = taint[w[i + 1]], tx = w[i + 3], tt = 0;
            for (uint32_t j = c.fn; j < nw;) { uint32_t m = w[j] >> 16; if (!m) break; if (m >= 3 && w[j + 2] == tx && (w[j] & 0xffff) != 71 && (w[j] & 0xffff) != 72) { tt = w[j + 1]; break; } j += m; }
            uint32_t ti = tt && tt < base ? c.at[tt] : 0, ci = ti && (w[ti] & 0xffff) == 23 && w[ti] >> 16 == 4 && w[ti + 3] == 4 && w[ti + 2] < base ? c.at[w[ti + 2]] : 0;
            if (ci && (w[ci] & 0xffff) == 21) { i += n; continue; }   // integer texels already (an image the translator typed uint): as it is
            if (!ci || (w[ci] & 0xffff) != 22 || w[ci + 2] != 32) { ok = 0; break; }   // not a vec4 of 32-bit floats: no variant
            uint32_t r2 = c.bound++; nf -= n; fb[nf++] = 4u << 16 | 124; fb[nf++] = spvi_vec4(&c, kk); fb[nf++] = r2; fb[nf++] = tx;   // OpBitcast
            x = &fb[nf]; memcpy(x, &w[i], n * 4); x[3] = r2; nf += n;
        } else if (k && (op == 61 || op == 65 || op == 66 || op == 83 || op == 100 || op == 86)) {   // Load, AccessChain, InBoundsAccessChain, CopyObject, Image, SampledImage
            uint32_t t = spvi_type(&c, x[1], k); if (!t) { ok = 0; break; } x[1] = t; if (x[2] < base) taint[x[2]] = (uint8_t)k;
        } else if (k && (op == 87 || op == 88 || op == 91 || op == 92 || op == 95 || op == 96 || op == 98)) {   // Sample{Implicit,Explicit}Lod, SampleProj*, Fetch, Gather, Read: a vec4 of the integer type, bitcast back
            uint32_t ft = x[1], r = x[2], r2 = c.bound++; x[1] = spvi_vec4(&c, k); x[2] = r2;
            fb[nf++] = 4u << 16 | 124; fb[nf++] = ft; fb[nf++] = r; fb[nf++] = r2;   // OpBitcast
        }
        i += n; }
    uint32_t *o = NULL, no = 5;
    if (ok && c.nnt < 4096) {
        o = malloc(((size_t)c.fn + c.nnt + nmv + nf + 8) * 4); memcpy(o, w, 20); o[3] = c.bound;
        for (uint32_t i = 5; i < c.fn;) { uint32_t n = w[i] >> 16; if (!((w[i] & 0xffff) == 59 && w[i + 2] < base && taint[w[i + 2]])) { memcpy(&o[no], &w[i], n * 4); no += n; } i += n; }
        memcpy(&o[no], c.nt, c.nnt * 4); no += c.nnt; memcpy(&o[no], mv, nmv * 4); no += nmv; memcpy(&o[no], fb, nf * 4); no += nf;
        *onw = no;
    }
    free(c.at); free(c.nt); free(taint); free(fb); free(mv);
    return o;
}
// A variant of a fragment shader that writes gl_FragDepth = gl_FragCoord.z before each return of its entry point (DepthReplacing): the same depth, tested after the
// shader instead of by Adreno's early culling (gfx_vk_exec.c fdz says when). NULL when the shader writes its depth already or the module is not as expected
static uint32_t *spv_frag_depth(const uint32_t *w, uint32_t nw, uint32_t *onw) {
    spvi c = {.w = w, .fn = nw, .bound = w[3]};
    uint32_t ep = 0, epfn = 0, firsttype = 0, coord = 0, c2 = 0;
    for (uint32_t i = 5; i < nw;) { uint32_t n = w[i] >> 16, op = w[i] & 0xffff; if (!n || i + n > nw) return NULL;
        if (op == 15) { if (ep || n < 3 || w[i + 1] != 4) return NULL; ep = i; epfn = w[i + 2]; }   // one entry point, a Fragment one
        if (op == 71 && n >= 4 && w[i + 2] == 11 && w[i + 3] == 22) return NULL;   // BuiltIn FragDepth: written already
        if (op == 71 && n >= 4 && w[i + 2] == 11 && w[i + 3] == 15) coord = w[i + 1];   // BuiltIn FragCoord
        if (!firsttype && ((op >= 19 && op <= 39) || (op >= 41 && op <= 52) || op == 59)) firsttype = i;   // the first type, constant or variable: the annotations end here
        if (op == 54) { c.fn = i; break; }   // the first OpFunction
        i += n; }
    if (!ep || !firsttype || c.fn == nw) return NULL;
    c.nt = malloc(4096 * 4);
    uint32_t o32[1] = {32}; uint32_t f32 = spvi_decl(&c, 22, o32, 1, 1), i32 = spvi_scalar(&c, 2);
    uint32_t ov4[2] = {f32, 4}; uint32_t v4 = spvi_decl(&c, 23, ov4, 2, 1);
    uint32_t op1[2] = {1, v4}, op2[2] = {1, f32}, op3[2] = {3, f32}; uint32_t pin4 = spvi_decl(&c, 32, op1, 2, 1), pinf = spvi_decl(&c, 32, op2, 2, 1), poutf = spvi_decl(&c, 32, op3, 2, 1);
    if (!f32 || !i32 || !v4 || !pin4 || !pinf || !poutf || c.nnt + 16 > 4096) { free(c.nt); return NULL; }
    for (uint32_t i = 5; i < c.fn;) { uint32_t n = w[i] >> 16; if ((w[i] & 0xffff) == 43 && n == 4 && w[i + 1] == i32 && w[i + 3] == 2) c2 = w[i + 2]; i += n; }   // OpConstant int 2
    if (!c2) { c2 = c.bound++; c.nt[c.nnt++] = 4u << 16 | 43; c.nt[c.nnt++] = i32; c.nt[c.nnt++] = c2; c.nt[c.nnt++] = 2; }
    int newcoord = !coord; if (newcoord) { coord = c.bound++; c.nt[c.nnt++] = 4u << 16 | 59; c.nt[c.nnt++] = pin4; c.nt[c.nnt++] = coord; c.nt[c.nnt++] = 1; }   // OpVariable Input
    uint32_t dv = c.bound++; c.nt[c.nnt++] = 4u << 16 | 59; c.nt[c.nnt++] = poutf; c.nt[c.nnt++] = dv; c.nt[c.nnt++] = 3;   // OpVariable Output
    uint32_t nret = 0; for (uint32_t i = c.fn; i < nw;) { uint32_t n = w[i] >> 16; if (!n) { free(c.nt); return NULL; } nret += (w[i] & 0xffff) == 253; i += n; }
    uint32_t *o = malloc(((size_t)nw + c.nnt + 16 + 12 * nret) * 4), no = 5; memcpy(o, w, 20);
    for (uint32_t i = 5; i < c.fn;) { uint32_t n = w[i] >> 16;
        if (i == firsttype) { uint32_t d[8] = {4u << 16 | 71, dv, 11, 22, 4u << 16 | 71, coord, 11, 15}; memcpy(&o[no], d, (newcoord ? 8 : 4) * 4); no += newcoord ? 8 : 4; }   // BuiltIn FragDepth (FragCoord)
        if (i == ep) { o[no++] = (n + 1 + newcoord) << 16 | 15; memcpy(&o[no], &w[i + 1], (n - 1) * 4); no += n - 1; o[no++] = dv; if (newcoord) o[no++] = coord;   // the entry point lists them
                       o[no++] = 3u << 16 | 16; o[no++] = epfn; o[no++] = 12; }   // OpExecutionMode DepthReplacing
        else { memcpy(&o[no], &w[i], n * 4); no += n; }
        i += n; }
    memcpy(&o[no], c.nt, c.nnt * 4); no += c.nnt;
    int in_ep = 0;
    for (uint32_t i = c.fn; i < nw;) { uint32_t n = w[i] >> 16, op = w[i] & 0xffff;
        if (op == 54) in_ep = w[i + 2] == epfn; else if (op == 56) in_ep = 0;   // OpFunction / OpFunctionEnd
        if (op == 253 && in_ep) { uint32_t a = c.bound++, b = c.bound++, x[12] = {5u << 16 | 65, pinf, a, coord, c2, 4u << 16 | 61, f32, b, a, 3u << 16 | 62, dv, b};   // AccessChain .z, Load, Store
                                  memcpy(&o[no], x, sizeof x); no += 12; }
        memcpy(&o[no], &w[i], n * 4); no += n; i += n; }
    o[3] = c.bound; *onw = no; free(c.nt); return o;
}
// Separate only GS buffer effects that do not drive its rasterization. User UBOs
// and textures could alias a written buffer, so this first path accepts only the
// host's immutable driver/support/constant segments and direct storage buffers.
int vk_shader_gs_split_ready(vkshader_t *s) {
    if (!s || s->stage != 2 || s->xfb || !V.has_gs_pointsize) return 0;
    pthread_mutex_lock(&g_sh_mu);
    if (s->gs_split) { int ok = s->gs_split == 1; pthread_mutex_unlock(&g_sh_mu); return ok; }
    for (int i = 0; i < s->nbind; i++) {
        int k = s->b[i].kind;
        if (k != RK_SUPPORT && k != RK_DRV && k != RK_C1 && k != RK_SBUF) { s->gs_split = 2; pthread_mutex_unlock(&g_sh_mu); return 0; }
    }
    uint32_t *tmp_spv = NULL; const uint32_t *src_spv = s->spv; uint32_t src_nw = s->nspv;
    if (!src_spv) {
        const bent *e = g_bundle ? find(s->key) : NULL;
        if (!e) { s->gs_split = 2; pthread_mutex_unlock(&g_sh_mu); return 0; }
        pthread_mutex_unlock(&g_sh_mu);
        uint32_t bnw = 0, *bw = bundle_spv(e, &bnw);
        pthread_mutex_lock(&g_sh_mu);
        if (s->gs_split) { int ok = s->gs_split == 1; pthread_mutex_unlock(&g_sh_mu); free(bw); return ok; }
        if (!bw) { s->gs_split = 2; pthread_mutex_unlock(&g_sh_mu); return 0; }
        if (s->spv) { free(bw); src_spv = s->spv; src_nw = s->nspv; }
        else { tmp_spv = shader_patch_spv(s, bw, &bnw, s->stage, s->key, 0); src_spv = tmp_spv; src_nw = bnw; }
    }
    s->gs_split = 2;
    uint32_t nr = 0, ne = 0, *r = NULL, *e = NULL; char why[128];
    r = spv_gs_split(src_spv, src_nw, 2, &nr, why, sizeof why);
    if (r) e = spv_gs_split(src_spv, src_nw, 1, &ne, why, sizeof why);
    if (e) {
        // Adreno's GS subgroup includes the physical output-vertex threads. Run
        // guest warp scalarization in singleton groups in the effects pass.
        uint32_t nn = 0, *one = spv_one_lane(e, ne, 0, &nn, why, sizeof why);
        if (one) { free(e); e = one; ne = nn; }
        else if (why[0]) { free(e); e = NULL; }
    }
    if (e && r) {
        VkShaderModuleCreateInfo ei = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, (size_t)ne * 4, e};
        VkShaderModuleCreateInfo ri = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, (size_t)nr * 4, r};
        VkResult a = vkCreateShaderModule(V.dev, &ei, NULL, &s->gs_mod[0]);
        VkResult b = a ? a : vkCreateShaderModule(V.dev, &ri, NULL, &s->gs_mod[1]);
        if (!a && !b) { s->gs_split = 1; VKLOG("geometry shader %016llx: buffer effects separated from rasterization", (unsigned long long)s->key); }
        else { if (s->gs_mod[0]) vkDestroyShaderModule(V.dev, s->gs_mod[0], NULL); if (s->gs_mod[1]) vkDestroyShaderModule(V.dev, s->gs_mod[1], NULL); s->gs_mod[0] = s->gs_mod[1] = VK_NULL_HANDLE; }
    }
    free(e); free(r); free(tmp_spv); int ok = s->gs_split == 1;
    pthread_mutex_unlock(&g_sh_mu); return ok;
}

// DM_VK_SPV_DIR=<dir> with DM_VK_SPV_ALT=1 (live, debugging): pipelines made while it is on use <dir>/<key>.spv in place of the bundle's code where the file
// exists (same bindings), so two compilations of a shader can be compared in one run: the translator's module through spirv-opt, its GLSL through glslc...
static VkShaderModule alt_module(vkshader_t *s) {
    const char *dir = getenv("DM_VK_SPV_DIR"); char path[512]; if (!dir) return s->mod;
    snprintf(path, sizeof path, "%s/%016llx.spv", dir, (unsigned long long)s->key); FILE *f = fopen(path, "rb"); if (!f) return s->mod;
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET); uint32_t *w = n > 20 && !(n & 3) ? malloc((size_t)n) : NULL; VkShaderModule m = s->mod;
    if (w && fread(w, 1, (size_t)n, f) == (size_t)n) { VkShaderModuleCreateInfo ci = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, (size_t)n, w};
        for (uint32_t i = 5, nw = (uint32_t)(n / 4); i < nw;) { uint32_t k = w[i] >> 16; if (!k) break; if ((w[i] & 0xffff) == 71 && k >= 4 && w[i + 2] == 34) w[i + 3] = (uint32_t)s->set; i += k; }   // the stage's set, as at load
        if (vkCreateShaderModule(V.dev, &ci, NULL, &m)) m = s->mod; else VKLOG("shader %016llx: alternative code from %s", (unsigned long long)s->key, path); }
    free(w); fclose(f); return m;
}
// A fragment shader's dual-source variant (gfx_vk_exec.c pkey dual): its output at location 1 becomes location 0, index 1, the second source of target 0's blend.
// NULL when it has no output at location 1, or outputs past it (one dual-source attachment at most: maxFragmentDualSrcAttachments)
static uint32_t *spv_dual(const uint32_t *w, uint32_t nw, uint32_t *onw) {
    uint32_t bound = w[3], fn = nw, at = 0, v1 = 0; uint8_t *out = calloc(bound, 1); int past = 0;
    for (uint32_t i = 5; i < nw;) { uint32_t n = w[i] >> 16, op = w[i] & 0xffff; if (!n || i + n > nw) { free(out); return NULL; }
        if (op == 54) { fn = i; break; }
        if (op == 59 && n >= 4 && w[i + 3] == 3 && w[i + 2] < bound) out[w[i + 2]] = 1;   // OpVariable ... Output
        i += n; }
    for (uint32_t i = 5; i < fn;) { uint32_t n = w[i] >> 16, op = w[i] & 0xffff;
        if (op == 71 && n == 4 && w[i + 2] == 30 && w[i + 1] < bound && out[w[i + 1]]) { if (w[i + 3] == 1) { at = i; v1 = w[i + 1]; } else if (w[i + 3] > 1) past = 1; }   // Location
        if (op == 71 && n == 4 && w[i + 2] == 32) past = 1;   // an Index already: not a shader this is for
        i += n; }
    free(out);
    if (!at || past) return NULL;
    uint32_t *o = malloc(((size_t)nw + 4) * 4); memcpy(o, w, (size_t)(at + 4) * 4); o[at + 3] = 0;   // Location 1 → 0
    o[at + 4] = 4u << 16 | 71; o[at + 5] = v1; o[at + 6] = 32; o[at + 7] = 1;   // OpDecorate ... Index 1
    memcpy(&o[at + 8], &w[at + 4], (size_t)(nw - at - 4) * 4); *onw = nw + 4;
    return o;
}
static uint32_t *spv_vs_depth_neg1(const uint32_t *w, uint32_t nw, uint32_t *onw) {
    if (!w || nw < 5 || w[0] != 0x07230203u || !w[3] || w[3] > (1u << 20)) return NULL;
    uint32_t bound = w[3], fn = nw;
    uint32_t *ptr_pointee = calloc(bound, sizeof *ptr_pointee);
    if (!ptr_pointee) return NULL;
    uint32_t entry_fn = 0, bare_pos_var = 0, pos_struct = 0, pos_mem = 0;
    int has_pos_mem = 0, is_struct = 0;
    uint32_t pos_var = 0, f32 = 0, i32 = 0, u32 = 0, ptr_out_f32 = 0;
    uint32_t c_half = 0, c_2 = 0, c_3 = 0, c_pos_mem = 0;
    for (uint32_t i = 5; i < nw;) {
        uint32_t n = w[i] >> 16, op = w[i] & 0xffffu;
        if (!n || i + n > nw) { free(ptr_pointee); return NULL; }
        if (op == 54) { fn = i; break; }
        if (op == 15 && n >= 4 && w[i + 1] == 0 && !entry_fn) entry_fn = w[i + 2];
        else if (op == 71 && n == 4 && w[i + 2] == 11 && w[i + 3] == 0) bare_pos_var = w[i + 1];
        else if (op == 72 && n == 5 && w[i + 3] == 11 && w[i + 4] == 0) {
            pos_struct = w[i + 1]; pos_mem = w[i + 2]; has_pos_mem = 1;
        } else if (op == 22 && n == 3 && w[i + 2] == 32) f32 = w[i + 1];
        else if (op == 21 && n == 4 && w[i + 2] == 32 && w[i + 3] == 1) i32 = w[i + 1];
        else if (op == 21 && n == 4 && w[i + 2] == 32 && w[i + 3] == 0) u32 = w[i + 1];
        else if (op == 32 && n == 4 && w[i + 2] == 3 && w[i + 1] < bound) {
            ptr_pointee[w[i + 1]] = w[i + 3];
            if (f32 && w[i + 3] == f32) ptr_out_f32 = w[i + 1];
        } else if (op == 59 && n >= 4 && w[i + 3] == 3 && w[i + 1] < bound) {
            if (bare_pos_var && w[i + 2] == bare_pos_var) { pos_var = w[i + 2]; is_struct = 0; }
            else if (has_pos_mem && ptr_pointee[w[i + 1]] == pos_struct) { pos_var = w[i + 2]; is_struct = 1; }
        }
        i += n;
    }
    if (!entry_fn || !pos_var || !f32) { free(ptr_pointee); return NULL; }
    if (!ptr_out_f32) {
        for (uint32_t i = 5; i < fn;) {
            uint32_t n = w[i] >> 16, op = w[i] & 0xffffu;
            if (op == 32 && n == 4 && w[i + 2] == 3 && w[i + 3] == f32) { ptr_out_f32 = w[i + 1]; break; }
            i += n;
        }
    }
    uint32_t idx_ty = i32 ? i32 : u32;
    for (uint32_t i = 5; i < fn;) {
        uint32_t n = w[i] >> 16, op = w[i] & 0xffffu;
        if (op == 43 && n == 4) {
            if (w[i + 1] == f32 && w[i + 3] == 0x3f000000u) c_half = w[i + 2];
            else if (idx_ty && w[i + 1] == idx_ty) {
                if (w[i + 3] == 2u) c_2 = w[i + 2];
                if (w[i + 3] == 3u) c_3 = w[i + 2];
                if (is_struct && w[i + 3] == pos_mem) c_pos_mem = w[i + 2];
            }
        }
        i += n;
    }
    uint32_t dec[32], nd = 0;
    if (!idx_ty) {
        idx_ty = bound++;
        dec[nd++] = 4u << 16 | 21u; dec[nd++] = idx_ty; dec[nd++] = 32u; dec[nd++] = 1u;
    }
    if (!ptr_out_f32) {
        ptr_out_f32 = bound++;
        dec[nd++] = 4u << 16 | 32u; dec[nd++] = ptr_out_f32; dec[nd++] = 3u; dec[nd++] = f32;
    }
    if (!c_half) {
        c_half = bound++;
        dec[nd++] = 4u << 16 | 43u; dec[nd++] = f32; dec[nd++] = c_half; dec[nd++] = 0x3f000000u;
    }
    if (!c_2) {
        c_2 = bound++;
        dec[nd++] = 4u << 16 | 43u; dec[nd++] = idx_ty; dec[nd++] = c_2; dec[nd++] = 2u;
    }
    if (!c_3) {
        c_3 = bound++;
        dec[nd++] = 4u << 16 | 43u; dec[nd++] = idx_ty; dec[nd++] = c_3; dec[nd++] = 3u;
    }
    if (is_struct && !c_pos_mem) {
        if (pos_mem == 2u) c_pos_mem = c_2;
        else if (pos_mem == 3u) c_pos_mem = c_3;
        else {
            c_pos_mem = bound++;
            dec[nd++] = 4u << 16 | 43u; dec[nd++] = idx_ty; dec[nd++] = c_pos_mem; dec[nd++] = pos_mem;
        }
    }
    uint32_t nret = 0; int in_entry = 0;
    for (uint32_t i = fn; i < nw;) {
        uint32_t n = w[i] >> 16, op = w[i] & 0xffffu;
        if (!n || i + n > nw) { free(ptr_pointee); return NULL; }
        if (op == 54 && n >= 3 && w[i + 2] == entry_fn) in_entry = 1;
        else if (op == 56) in_entry = 0;
        else if (in_entry && op == 253) nret++;
        i += n;
    }
    if (!nret) { free(ptr_pointee); return NULL; }
    uint32_t *out = malloc((size_t)(nw + nd + nret * 34u) * sizeof *out);
    if (!out) { free(ptr_pointee); return NULL; }
    uint32_t no = 0;
    memcpy(out, w, (size_t)fn * 4); no += fn;
    if (nd) { memcpy(out + no, dec, (size_t)nd * 4); no += nd; }
    in_entry = 0;
    for (uint32_t i = fn; i < nw;) {
        uint32_t n = w[i] >> 16, op = w[i] & 0xffffu;
        if (op == 54 && n >= 3 && w[i + 2] == entry_fn) in_entry = 1;
        else if (op == 56) in_entry = 0;
        else if (in_entry && op == 253) {
            uint32_t pz = bound++, pw = bound++, zv = bound++, wv = bound++, sv = bound++, hv = bound++;
            if (is_struct) {
                out[no++] = 6u << 16 | 65u; out[no++] = ptr_out_f32; out[no++] = pz; out[no++] = pos_var; out[no++] = c_pos_mem; out[no++] = c_2;
                out[no++] = 6u << 16 | 65u; out[no++] = ptr_out_f32; out[no++] = pw; out[no++] = pos_var; out[no++] = c_pos_mem; out[no++] = c_3;
            } else {
                out[no++] = 5u << 16 | 65u; out[no++] = ptr_out_f32; out[no++] = pz; out[no++] = pos_var; out[no++] = c_2;
                out[no++] = 5u << 16 | 65u; out[no++] = ptr_out_f32; out[no++] = pw; out[no++] = pos_var; out[no++] = c_3;
            }
            out[no++] = 4u << 16 | 61u; out[no++] = f32; out[no++] = zv; out[no++] = pz;
            out[no++] = 4u << 16 | 61u; out[no++] = f32; out[no++] = wv; out[no++] = pw;
            out[no++] = 5u << 16 | 129u; out[no++] = f32; out[no++] = sv; out[no++] = zv; out[no++] = wv;
            out[no++] = 5u << 16 | 133u; out[no++] = f32; out[no++] = hv; out[no++] = sv; out[no++] = c_half;
            out[no++] = 3u << 16 | 62u; out[no++] = pz; out[no++] = hv;
        }
        memcpy(out + no, w + i, (size_t)n * 4); no += n;
        i += n;
    }
    out[3] = bound; *onw = no;
    free(ptr_pointee);
    return out;
}
static VkShaderModule vk_shader_module_(vkshader_t *s, uint64_t um, uint64_t im, uint32_t xo, int fd, uint64_t vi);
VkShaderModule vk_shader_module(vkshader_t *s, uint64_t um, uint64_t im, uint32_t xo, int fd, uint64_t vi) { extern int g_prof_on; extern uint64_t g_prof_ns[8]; struct timespec a, b; if (g_prof_on) clock_gettime(CLOCK_MONOTONIC, &a);
    VkShaderModule m = vk_shader_module_(s, um, im, xo, fd, vi); if (g_prof_on) { clock_gettime(CLOCK_MONOTONIC, &b); g_prof_ns[3] += (uint64_t)((b.tv_sec - a.tv_sec) * 1000000000ll + (b.tv_nsec - a.tv_nsec)); } return m; }
static VkShaderModule vk_shader_module_(vkshader_t *s, uint64_t um, uint64_t im, uint32_t xo, int fd, uint64_t vi) {
    int neg1 = (fd >> 2) & 1; int dual = (fd >> 1) & 1; fd &= 1;   // fd bit 1: dual-source; bit 2: [-1,1] clip depth
    if (fd && (s->stage != 1 || s->depth_repl)) fd = 0;
    if (dual && s->stage != 1) dual = 0;
    if (neg1 && s->stage != 0) neg1 = 0;
    int vfd = fd | (dual << 1) | (neg1 << 2);
    if (!(um | im | xo | (uint32_t)vfd | vi)) return s->mod;
    if (!vi && xo == 1u << 31) {   // DM_VK_SPV_ALT
        pthread_mutex_lock(&g_sh_mu); for (int i = 0; i < s->nvar; i++) if (s->var[i].um == 0 && s->var[i].im == 0 && s->var[i].xo == xo) { VkShaderModule m = s->var[i].mod; pthread_mutex_unlock(&g_sh_mu); return m; }
        VkShaderModule m = alt_module(s); if (s->nvar < 8) s->var[s->nvar++] = (typeof(s->var[0])){0, 0, xo, 0, m}; pthread_mutex_unlock(&g_sh_mu); return m; }
    xo &= ~(1u << 31);
    pthread_mutex_lock(&g_sh_mu);
    for (int i = 0; i < s->nvar; i++) if (s->var[i].um == um && s->var[i].im == im && s->var[i].xo == xo && s->var[i].fd == vfd && s->var[i].vi == vi) { VkShaderModule m = s->var[i].mod; pthread_mutex_unlock(&g_sh_mu); return m; }
    uint32_t *tmp_spv = NULL; const uint32_t *src_spv = s->spv; uint32_t src_nw = s->nspv;
    if (!src_spv) {
        const bent *e = g_bundle ? find(s->key) : NULL;
        if (!e) { pthread_mutex_unlock(&g_sh_mu); return vi ? VK_NULL_HANDLE : s->mod; }
        pthread_mutex_unlock(&g_sh_mu);
        uint32_t bnw = 0, *bw = bundle_spv(e, &bnw);
        pthread_mutex_lock(&g_sh_mu);
        for (int i = 0; i < s->nvar; i++) if (s->var[i].um == um && s->var[i].im == im && s->var[i].xo == xo && s->var[i].fd == vfd && s->var[i].vi == vi) { VkShaderModule m = s->var[i].mod; pthread_mutex_unlock(&g_sh_mu); free(bw); return m; }
        if (!bw) { pthread_mutex_unlock(&g_sh_mu); return vi ? VK_NULL_HANDLE : s->mod; }
        if (s->spv) { free(bw); src_spv = s->spv; src_nw = s->nspv; }
        else { tmp_spv = shader_patch_spv(s, bw, &bnw, s->stage, s->key, 0); src_spv = tmp_spv; src_nw = bnw; }
    }
    uint16_t bind[64]; uint8_t kind[64]; int nb = 0;
    for (int i = 0; i < s->nbind && i < 64; i++) if ((um | im) >> i & 1) { bind[nb] = s->b[i].binding; kind[nb++] = um >> i & 1 ? 1 : 2; }
    uint32_t nw = src_nw, *w = nb ? spv_int_images(src_spv, src_nw, bind, kind, nb, &nw) : NULL; VkShaderModule m = vi ? VK_NULL_HANDLE : s->mod;
    if (xo && (w || !nb)) { uint32_t n2 = 0, *w2 = spv_add_outputs(w ? w : src_spv, nw, xo, &n2); free(w); w = w2; nw = n2;
        if (w && s->stage == 0) { uint32_t n3 = 0, *w3 = spv_vs_init(w, nw, &n3); if (w3) { free(w); w = w3; nw = n3; } } }   // the added outputs start as (0, 0, 0, 1) too
    if (fd && (w || !(nb || xo))) { uint32_t n2 = 0, *w2 = spv_frag_depth(w ? w : src_spv, nw, &n2); free(w); w = w2; nw = n2; }
    if (dual && (w || !(nb || xo || fd))) { uint32_t n2 = 0, *w2 = spv_dual(w ? w : src_spv, nw, &n2); free(w); w = w2; nw = n2; }
    if (vi && (w || !(nb || xo || fd || dual))) { uint32_t n2 = 0, *w2 = spv_vertex_signedness(w ? w : src_spv, nw, vi, &n2); free(w); w = w2; nw = n2; }
    if (neg1 && (w || !(nb || xo || fd || dual || vi))) { uint32_t n2 = 0, *w2 = spv_vs_depth_neg1(w ? w : src_spv, nw, &n2); free(w); w = w2; nw = n2; }
    free(tmp_spv);
    if (w) { VkShaderModuleCreateInfo ci = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, (size_t)nw * 4, w};
        if (vkCreateShaderModule(V.dev, &ci, NULL, &m)) { m = vi ? VK_NULL_HANDLE : s->mod; VKLOG("[RED] shader %016llx: its variant was refused (bindings %#llx / %#llx, outputs %#x, fragment depth %d, dual source %d, neg1 %d)", (unsigned long long)s->key, (unsigned long long)um, (unsigned long long)im, xo, fd, dual, neg1); }
        else VKLOG("shader %016llx: variant for bindings %#llx (uint texels) %#llx (int texels), outputs added %#x, fragment depth written %d, dual source %d, neg1 %d", (unsigned long long)s->key, (unsigned long long)um, (unsigned long long)im, xo, fd, dual, neg1);
        free(w); }
    else VKLOG("[RED] shader %016llx: no variant could be made (bindings %#llx / %#llx, outputs %#x, fragment depth %d, dual source %d, neg1 %d)", (unsigned long long)s->key, (unsigned long long)um, (unsigned long long)im, xo, fd, dual, neg1);
    // A base module with incompatible vertex types cannot be submitted as a fallback.
    if (vi && !m) { pthread_mutex_unlock(&g_sh_mu); return VK_NULL_HANDLE; }
    if (s->nvar < 8) s->var[s->nvar++] = (typeof(s->var[0])){um, im, xo, vfd, m, vi};
    pthread_mutex_unlock(&g_sh_mu);
    return m;
}
// Static support, zero and disabled-attribute buffers. Maxwell supplies (0,0,0,1) for disabled generic attributes; its register words are float bit patterns even when a shader reads them as integers.
static VkBuffer static_buf(int which) {
    static VkBuffer b[4]; static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    { VkBuffer r = __atomic_load_n(&b[which], __ATOMIC_ACQUIRE); if (r) return r; }   // made already: no lock (every draw binds them)
    pthread_mutex_lock(&mu);
    if (!b[which]) {
        VkBuffer nb; VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, which == 3 ? 4096 : 65536, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE};
        VKCHK(vkCreateBuffer(V.dev, &bi, NULL, &nb)); VkMemoryRequirements req; vkGetBufferMemoryRequirements(V.dev, nb, &req);
        VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, req.size, vk_mem_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0)};
        VkDeviceMemory m; VKCHK(vkAllocateMemory(V.dev, &ai, NULL, &m)); VKCHK(vkBindBufferMemory(V.dev, nb, m, 0));
        void *p; VKCHK(vkMapMemory(V.dev, m, 0, VK_WHOLE_SIZE, 0, &p)); memset(p, 0, bi.size);
        if (which == 0) for (int i = 0; i < 73; i++) *(float *)((uint8_t *)p + 192 + 16 * i) = 1.0f;   // render_scale[i].x (SupportBuffer.cs layout)
        if (which == 2) ((float *)p)[3] = 1.0f;   // Odyssey's depth pre-pass reads an absent attribute's .w as its flower displacement weight; zero disagrees with the material pass and leaves stale colour.
        if (which == 3) *(float *)((uint8_t *)p + 0x610) = 2047.0f;   // immutable c0 driver segment when no SSBO is bound and base_instance == 0
        __atomic_store_n(&b[which], nb, __ATOMIC_RELEASE);   // published once filled
    }
    pthread_mutex_unlock(&mu);
    return b[which];
}
VkBuffer vk_support_buffer(void) { return static_buf(0); }
VkBuffer vk_zero_buffer(void) { return static_buf(1); }
VkBuffer vk_default_attribute_buffer(void) { return static_buf(2); }
VkBuffer vk_drv0_const_buffer(void) { return static_buf(3); }
// a shader's c1 constants: copied once into a buffer of their own (the bundle bytes do not change; the reflection is never compressed)
void vk_shader_c1(vkshader_t *s, VkBuffer *buf, VkDeviceSize *off, VkDeviceSize *len) {
    if (!s->c1_len) { *buf = vk_zero_buffer(); *off = 0; *len = 65536; return; }
    if (!s->c1_buf) {
        VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, (s->c1_len + 255) & ~255u, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE};
        VKCHK(vkCreateBuffer(V.dev, &bi, NULL, &s->c1_buf)); VkMemoryRequirements req; vkGetBufferMemoryRequirements(V.dev, s->c1_buf, &req);
        VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, req.size, vk_mem_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0)};
        VkDeviceMemory m; VKCHK(vkAllocateMemory(V.dev, &ai, NULL, &m)); VKCHK(vkBindBufferMemory(V.dev, s->c1_buf, m, 0));
        void *p; VKCHK(vkMapMemory(V.dev, m, 0, VK_WHOLE_SIZE, 0, &p)); memset(p, 0, bi.size); memcpy(p, s->c1, s->c1_len);
    }
    *buf = s->c1_buf; *off = 0; *len = (s->c1_len + 255) & ~255u;
}
// pipeline layouts by the set layouts of their stages (an empty layout fills the sets of absent stages)
VkPipelineLayout vk_pipeline_layout(VkDescriptorSetLayout sets[5], int nsets) {
    static VkDescriptorSetLayout empty; static nvn_hmap cache = {.klen = 5 * sizeof(VkDescriptorSetLayout)}; static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_lock(&mu);
    if (!empty) { VkDescriptorSetLayoutCreateInfo li = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO}; VKCHK(vkCreateDescriptorSetLayout(V.dev, &li, NULL, &empty)); }
    VkDescriptorSetLayout k[5]; for (int i = 0; i < 5; i++) { k[i] = i < nsets && sets[i] ? sets[i] : (i < nsets ? empty : VK_NULL_HANDLE); if (i < nsets) sets[i] = k[i]; }   // absent stages get the empty layout (the caller allocates their sets from it)
    VkPipelineLayout pl = nvn_hm_get(&cache, k);
    if (!pl) {
        VkPipelineLayoutCreateInfo ci = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, (uint32_t)nsets, k};
        VKCHK(vkCreatePipelineLayout(V.dev, &ci, NULL, &pl)); nvn_hm_put(&cache, k, pl);
    }
    pthread_mutex_unlock(&mu);
    return pl;
}
