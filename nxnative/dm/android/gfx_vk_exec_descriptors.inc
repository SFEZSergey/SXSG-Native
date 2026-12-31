// ---------------- descriptors ----------------
static uint64_t c2_handle(int st, int off) {   // the driver's handle table c2, as dmsh_build.py lays it out
    if (off >= 0x20 && off < 0x120) return S.tex[st][(off - 0x20) / 8];
    if (off >= 0x120 && off < 0x160) return S.img[st][(off - 0x120) / 8];
    if (off >= 0x168 && off < 0x568) return S.tex[st][128 + (off - 0x168) / 8];
    if (off >= 0x568 && off < 0x968) return S.samp[st][(off - 0x568) / 8];
    return 0;
}
// nxnative shader_cpu_ready/uniform_ready: finish CPU-decoded descriptor
// dependencies before this command can allocate scratch or descriptor sets.
static void cpu_ready(uint64_t addr, uint64_t size) {
    if (!g_vk_cpu_ready || !size || addr > UINT64_MAX - size) return;
    for (int i = 0; S.pass_open && g_lin_back && (g_pass_draws || P_cleared) && i < S.ncol && i < 8; i++) {
        const tex_t *t = S.rt_has_col[i] ? &S.rt_col[i] : NULL;
        if (!t || !t->mem || !(t->d.flags & NVN_TEXTURE_FLAGS_LINEAR_RENDER_TARGET)) continue;
        uint64_t base = (uintptr_t)t->mem;
        if (addr < base ? base - addr < size : addr - base < t->L.size) { vk_end_pass(); break; }
    }
    vk_cpu_ready(addr, size);
}
static void uniform_ready(int stage, int reg, int64_t off, uint32_t count) {
    if (stage < 0 || stage >= 6 || reg < 0 || reg >= 16 || off < 0 || !count) return;
    const p_bind_buf *u = &S.ubo[stage][reg];
    uint64_t extent = u->size ? u->size : 4;   // target ubo_word treats size zero as one word
    if (!u->addr || (uint64_t)off >= extent || u->addr > UINT64_MAX - (uint64_t)off) return;
    uint64_t size = 8ull * (count - 1) + 4;
    if (size > extent - (uint64_t)off) size = extent - (uint64_t)off;
    cpu_ready(u->addr + off, size);
}
static void shader_cpu_ready(const vkshader_t *s, int stage) {
    if (!g_vk_cpu_ready || !s) return;
    for (int i = 0; i < s->nbind; i++) {
        const dmsv_bind *b = &s->b[i];
        if (b->kind == RK_TEX_UBO || b->kind == RK_TBUF_UBO || b->kind == RK_IMG_UBO)
            uniform_ready(stage, b->reg, b->off, b->count ? b->count : b->kind == RK_TEX_UBO ? 32 : 1);
        if (b->kind == RK_SBUF_UBO) {
            if (stage < 0 || stage >= 6 || b->reg < 0 || b->reg >= 16 || b->off < 0) continue;
            const p_bind_buf *u = &S.ubo[stage][b->reg];
            uint64_t extent = u->size ? u->size : 4;
            if (u->addr && extent >= 4 && (uint64_t)b->off <= extent - 4 && u->addr <= UINT64_MAX - (uint64_t)b->off - 8)
                cpu_ready(u->addr + b->off, extent - (uint64_t)b->off >= 8 ? 8 : 4);
        }
        if (b->samp == RS_UBO) uniform_ready(stage, b->samp_arg & 0xff, b->samp_arg >> 8, 1);
    }
}
static void graphics_cpu_ready(void) { if (!g_vk_cpu_ready) return; for (int st = 0; st < 3; st++) if (S.sh[st] && !S.sh[st]->direct_handles) shader_cpu_ready(S.sh[st], st); }
static uint32_t ubo_word(int st, int reg, int off) {
    const p_bind_buf *u = reg >= 0 && reg < 16 ? &S.ubo[st][reg] : NULL; uint32_t v = 0;
    if (u && u->addr && off >= 0 && (uint64_t)off + 4 <= (u->size ? u->size : 4) && vk_pool_of(u->addr + off, 4)) vk_ubd_read(u->addr + off, 4, (uint8_t *)&v);   // with the deferred updates
    return v;
}
// The texture and sampler pools the replayed command buffer last bound, as bases in the host's tables (hle_nvn.c dpool_base; 0 for the first pool of each kind). Handles that bind
// calls pass were rebased when recorded (hle_nvn.c bind_handles); handles the replay reads from the game's own memory (bindless: a uniform buffer word) are rebased here. DARK SOULS:
// REMASTERED binds one of 12 sampler pools and reads its scene's texture handles from its uniform buffers: every texture took the sampler of the same ID in the first pool, and its
// tiled walls and floors (texture coordinates of -3.5 and so on) were clamped into streaks
static int g_pool_tex_base, g_pool_samp_base;
int nvn_dpool_base(const void *pool, int tex);
static uint64_t mem_handle(uint64_t h) {
    uint64_t tid = h & 0xfffff, sid = h >> 20 & 0xfff;
    if (tid) tid += (uint64_t)g_pool_tex_base;
    if (sid) sid += (uint64_t)g_pool_samp_base;
    return tid | sid << 20;
}
static uint32_t g_dispatch[3], g_draw_binst;
static uint64_t g_ssbo_gen[6];
static struct { uint64_t epoch, pset_gen, ssbo_gen; uint32_t binst; VkBuffer b; VkDeviceSize o; int is_const; } g_drv0_fast[3];
uint64_t nvn_sparse_gen(void);
int nvn_sparse_pool(const void *pool);
typedef struct { uint64_t gtex, vdrop, prel, dnow, vgen, fence, samp_seq; } stage_snap_t;
static stage_snap_t g_tex_snap; static int g_tex_snap_on;
#define SB_ALIGN 256   // storage buffers are bound from this boundary below their address (dm/android/tools/shader_vk.py SB_ALIGN, which the shaders were translated for)
static void drv_segment(int st, int bank, uint8_t *d, int dyn) {
    memset(d, 0, bank ? 0x968 : 0x648);
    if (bank == 0) {
        // Geometry's index-building shaders read the bound storage addresses at
        // c0[0x410 + 16*r]; leaving them zero also leaves the later indirect draws empty.
        int base = st == 0 ? 0x110 : st == 2 ? 0x410 : st == 5 ? 0x310 : st == 1 ? 0x510 : -1;
        if (base >= 0) for (int r = 0; r < 16; r++) { uint64_t a = S.ssbo[st][r].addr; uint32_t n = (uint32_t)S.ssbo[st][r].size; memcpy(d + base + 16 * r, &a, 8); memcpy(d + base + 16 * r + 8, &n, 4); }
        if (st != 5) { const float mp = 2047.0f; memcpy(d + 0x610, &mp, 4); memcpy(d + 0x644, &g_draw_binst, 4); }
        else { memcpy(d + 0x200, g_dispatch, 12); for (int r = 0; r < 16; r++) { uint64_t a = S.ubo[5][r].addr; uint32_t n = (uint32_t)S.ubo[5][r].size; memcpy(d + 0x210 + 16 * r, &a, 8); memcpy(d + 0x210 + 16 * r + 8, &n, 4); } }
    } else if (!dyn) {
        // The four contiguous ranges are the same slots c2_handle maps. The
        // earlier memset retains the zero header and the gap at 0x160.
        memcpy(d + 0x20, S.tex[st], 32 * sizeof(uint64_t));
        memcpy(d + 0x120, S.img[st], 8 * sizeof(uint64_t));
        memcpy(d + 0x168, S.tex[st] + 128, 128 * sizeof(uint64_t));
        memcpy(d + 0x568, S.samp[st], 128 * sizeof(uint64_t));
    } else {
        // Slot-index handles only for profiles declaring tex_dyn_slots.
        for (int r = 0; r < 8; r++) { uint32_t h = (uint32_t)S.img[st][r]; memcpy(d + 0x120 + 8*r, &h, 4); }
        for (int r = 0; r < 32; r++) { uint64_t h = S.tex[st][r]; uint32_t v = h ? (uint32_t)r | ((h >> 20) ? (uint32_t)r << 20 : 0) : 0; memcpy(d + 0x20 + 8*r, &v, 4); }
        for (int r = 0; r < 128; r++) {
            uint32_t v = S.tex[st][128+r] ? (uint32_t)r : 0; memcpy(d + 0x168 + 8*r, &v, 4);
            v = S.samp[st][r] ? (uint32_t)r << 20 : 0; memcpy(d + 0x568 + 8*r, &v, 4);
        }
    }
}
// vk_samp_by_id without the registry lock while no sampler ID was registered with other parameters (g_samp_gen): a 32-slot texture array took the lock
// per slot, a lock the game thread takes for every texture it registers (DM_NVN_ASYNC). VkSamplers are never destroyed, so a kept handle stays valid
extern uint64_t g_samp_gen;
static VkSampler samp_cached(int sid) {
    enum { SC = 1024 }; static struct { uint64_t gen; int sid; VkSampler s; } c[SC]; unsigned k = (unsigned)sid % SC;
    uint64_t g = __atomic_load_n(&g_samp_gen, __ATOMIC_ACQUIRE);   // read before the lookup: a registration racing it leaves the entry outdated, never wrong and current
    if (c[k].gen == g && c[k].sid == sid) return c[k].s;
    VkSampler s = vk_samp_by_id(sid); c[k].gen = g; c[k].sid = sid; c[k].s = s; return s;
}
static VkSampler samp_cached_unclamped(int sid) {
    enum { SC = 1024 }; static struct { uint64_t gen; int sid; VkSampler s; } c[SC]; unsigned k = (unsigned)sid % SC;
    uint64_t g = __atomic_load_n(&g_samp_gen, __ATOMIC_ACQUIRE);
    if (c[k].gen == g && c[k].sid == sid) return c[k].s;
    VkSampler s = vk_samp_by_id_unclamped(sid); c[k].gen = g; c[k].sid = sid; c[k].s = s; return s;
}
static uint64_t g_tex_sseq;   // stage_set: the bind count of the texture slot being collected (0 for handles read from memory)
static VkSampler samp_for(int st, const dmsv_bind *b, uint64_t texh, int nearest, int unclamped) {   // nearest: its unfiltered twin (integer views); unclamped: full LOD (cubemaps/3D/bloom)
    int sid = 0; uint64_t seq = 0;
    switch (b->samp) {
    case RS_TEX: sid = (int)(texh >> 20); seq = g_tex_sseq; break;
    case RS_SLOT: sid = b->samp_arg >= 0 && b->samp_arg < 128 ? (int)(S.samp[st][b->samp_arg] >> 20) : 0; seq = sid ? S.samp_sseq[st][b->samp_arg] : 0; break;
    case RS_ID: sid = b->samp_arg; break;
    case RS_UBO: sid = (int)(mem_handle(ubo_word(st, b->samp_arg & 0xff, b->samp_arg >> 8) & ~0xfffffull) >> 20); break;
    default: break;
    }
    VkSampler vk_samp_by_id_nearest(int sid); uint64_t mtl_samp_seq(void);
    uint64_t samp_seq = 0;
    if (g_samp_snap) {
        if (g_tex_snap_on) {
            if (g_tex_snap.samp_seq == UINT64_MAX) g_tex_snap.samp_seq = mtl_samp_seq();
            samp_seq = g_tex_snap.samp_seq;
        } else {
            samp_seq = mtl_samp_seq();
        }
    }
    if (!g_samp_snap || seq >= samp_seq) seq = 0;   // no registration since the bind: the newest (the cached lookups)
    VkSampler s = !sid ? VK_NULL_HANDLE : seq ? vk_samp_at_ex(sid, seq, nearest, unclamped) : nearest ? vk_samp_by_id_nearest(sid) : unclamped ? samp_cached_unclamped(sid) : samp_cached(sid);
    static int nsl; if (g_tracing || (g_x_logfs && S.sh[1] && S.sh[1]->key == g_x_logfs && nsl++ < 60)) { char d[256]; void vk_samp_describe_at(int sid, uint64_t seq, char *out, size_t n); vk_samp_describe_at(sid, seq, d, sizeof d); VKLOG("  %sbinding %d: %s (texture handle %#llx, present %llu, pass %d, thread %d)", g_tracing ? "" : "logfs ", b->binding, d, (unsigned long long)texh, (unsigned long long)g_tex_frame, g_sub_pass - 1, (int)gettid()); }
    return s ? s : vk_dummy_sampler();
}
// texture views by ID within a submission: a draw's texture arrays (32 slots) looked every slot up again, each through the registry's and the view table's
// locks (NEO: about 2 ms a frame). An entry holds while no texture ID is registered again and no view is dropped (g_tex_gen)
extern uint64_t g_tex_gen;
uint64_t nvn_dirty_now(void);
uint64_t mtl_samp_seq(void);
enum { TVC = 8192 };
static struct { uint64_t epoch, gen, vdrop, dirty, pkg_rel, vgen; int tid, dim, arr, num, sc; uint8_t unclamped, persist; VkImageView v; vkimg_t *im; } g_tvc[TVC];
// what a view's texels are, as gfx_vk_shader.c's integer-texel variants need it: 0 float, 1 uint (unsigned integer formats, a stencil), 2 int
static int view_num(const tex_t *t, const view_t *v) {
    const vkfmt_t *f = vk_fmt(v && v->set_format ? v->format : t->d.format); if (!f) return 0;
    if (f->depth || f->stencil) return f->stencil && (!f->depth || t->stencil || (v && v->set_dsmode && v->dsmode == 1));   // vk_tex_view's aspect
    return f->is_int ? (f->is_sint ? 2 : 1) : 0;
}
// the integer class a storage image binding's shader declares, from the SPIR-V image format the translator recorded (dmsv_bind.fmt, shader_vk.py): 1 uint, 2 sint,
// 0 float or none declared (the format 0, Unknown, is left alone)
static int img_fmt_cls(uint8_t f) {
    switch (f) {
    case 30: case 31: case 32: case 33: case 34: case 35: case 36: case 37: case 38: case 39: case 40: return 1;   // Rgba32ui .. R64ui
    case 21: case 22: case 23: case 24: case 25: case 26: case 27: case 28: case 29: case 41: return 2;           // Rgba32i .. R8i, R64i
    }
    return 0;
}
static const vkimg_t *g_fb_src_im;
static VkImageView g_fb_dst_view;
static inline int fb_im_match(const vkimg_t *im) {
    if (!g_fb_src_im || !im) return 0;
    if (im == g_fb_src_im) return 1;
    return im->pool == g_fb_src_im->pool && im->off == g_fb_src_im->off &&
           im->w == g_fb_src_im->w && im->h == g_fb_src_im->h;
}
static uint64_t g_num_um, g_num_im;   // stage_set: the sampled bindings of the stage being built that got uint / int views (bit = binding index)
static int tex_desc_for(int st, const dmsv_bind *b, uint64_t h, VkDescriptorImageInfo *ii, int storage, vkimg_t **im_out, int *pkind_out) {   // the view's view_num
    int tid = (int)(h & 0xfffff); const view_t *v = NULL; const tex_t *t = NULL;
    ii->imageLayout = VK_IMAGE_LAYOUT_GENERAL; ii->sampler = VK_NULL_HANDLE; ii->imageView = VK_NULL_HANDLE;
    if (im_out) *im_out = NULL;
    if (pkind_out) *pkind_out = 0;
    int sc = storage ? img_fmt_cls(b->fmt) : 0;   // FINAL FANTASY TACTICS' UI composite declares its window image r32ui over an RGBA8 texture: the view is in the shader's class
    int unclamped = (b->dim == 2 || b->dim == 3);   // 3D textures, cubemaps, cubemap arrays keep full mip range
    unsigned ck = ((unsigned)tid * 2654435761u ^ (unsigned)b->dim * 97u ^ (unsigned)(b->flags & 1) ^ (unsigned)sc * 0x9E37u) & (TVC - 1);
    int logfs = g_x_logfs && S.sh[1] && S.sh[1]->key == g_x_logfs && st == 1; static int nlogfs; if (logfs && nlogfs >= 60) logfs = 0;
    uint64_t gtex = g_tex_snap_on ? g_tex_snap.gtex : __atomic_load_n(&g_tex_gen, __ATOMIC_ACQUIRE);
    uint64_t vdrop = g_tex_snap_on ? g_tex_snap.vdrop : __atomic_load_n(&g_view_drop_gen, __ATOMIC_ACQUIRE);
    uint64_t prel = g_tex_snap_on ? g_tex_snap.prel : __atomic_load_n(&g_pkg_rel_gen, __ATOMIC_ACQUIRE);
    uint64_t dnow = g_tex_snap_on ? g_tex_snap.dnow : nvn_dirty_now();
    uint64_t vgen = g_tex_snap_on ? g_tex_snap.vgen : nvn_sparse_gen();
    uint64_t fence = g_tex_snap_on ? g_tex_snap.fence : mtl_last_fence() + 1;
    int tvc_ok = g_tvc[ck].gen == gtex && g_tvc[ck].tid == tid && g_tvc[ck].dim == b->dim && g_tvc[ck].arr == (b->flags & 1) && g_tvc[ck].sc == sc &&
        (g_tvc[ck].epoch == g_set_epoch ||
         (g_persist_desc && g_tvc[ck].persist && g_tvc[ck].vdrop == vdrop &&
          (g_tvc[ck].persist == 1 ||
           (g_tvc[ck].dirty == dnow && g_tvc[ck].pkg_rel == prel &&
            (g_tvc[ck].persist != 3 || g_tvc[ck].vgen == vgen)))));
    if (tid && g_var_now != 3 && !g_tracing && !logfs && tvc_ok) {
        vkimg_t *im = g_tvc[ck].im;
        ii->imageView = g_tvc[ck].v;
        if (!storage && fb_im_match(im)) ii->imageView = g_fb_dst_view;
        if (im) {
            im->used = g_tex_frame; im->last_use = fence;
            if (im->packaged) im->pkg_used = g_tex_frame;
            if (storage) im->gpu_w = 1;
            vk_watch(im, "sampled");
        }
        vk_texdump_note(im);
        if (im_out) *im_out = im;
        if (pkind_out) *pkind_out = g_tvc[ck].persist;
        if (!storage) {
            int u = unclamped || g_tvc[ck].unclamped || (im && im->wseq != 0);
            ii->sampler = samp_for(st, b, h, g_tvc[ck].num != 0, u);
        }
        return g_tvc[ck].num;
    }
    int num = 0, u = unclamped, pk = 0; vkimg_t *im = NULL;
    if (tid && g_var_now != 3 && vk_tex_by_id(tid, &v, &t) && t) {
        // a storage image the shader declares as integers over a float or unorm texture of the same texel size: a view of the same image in that class, so the shader
        // reads the texels' bits (FINAL FANTASY TACTICS' UI composite loads its RGBA8 window as r32ui; through a float view its blend came out yellow and white). Integer
        // textures keep their own views and the shader variants of gfx_vk_shader.c
        extern __thread VkFormat vk_view_fmt;
        VkFormat vf = 0; const vkfmt_t *tf = sc && !view_num(t, v) ? vk_fmt(v && v->set_format ? v->format : t->d.format) : NULL;
        if (tf && !tf->compressed && !tf->dec && !tf->depth && !tf->stencil) vf = vk_int_fmt(tf->bpb, sc == 2);
        ii->imageView = vf ? vk_tex_view_as(t, v, b->dim, b->flags & 1, 0, &im, vf) : vk_tex_view(t, v, b->dim, b->flags & 1, 0, &im); if (storage && im) im->gpu_w = 1;
        if (vf && ii->imageView && vk_view_fmt == vf) { static int once; if (!once++) VKLOG("storage image: nvn format %#x viewed as vk %d for a %s image binding", t->d.format, vf, sc == 1 ? "uint" : "int"); }
        // DM_VK_BIND_DUMP=<pixel shader key hex>:<binding>: write the storage of the texture that binding really resolved to (slots alone are polluted by stale
        // entries from earlier draws and say nothing about which binding reads which); deswizzle it offline with the dimensions in the line
        { static int bd_read; static const char *bd; if (!bd_read) { bd = getenv("DM_VK_BIND_DUMP"); bd_read = 1; }   // read once: this runs for every texture binding of every game
          if (bd && S.sh[1] && t->mem && t->L.size) {
              char want[64]; snprintf(want, sizeof want, "%016llx:%d", (unsigned long long)S.sh[1]->key, (int)b->binding);
              size_t wl = strlen(want);
              if (!strncmp(bd, want, wl) && (bd[wl] == 0 || bd[wl] == ':' || bd[wl] == ',')) {
                  static char done[8][64]; static int nd; int seen = 0;
                  for (int i = 0; i < nd; i++) if (!strcmp(done[i], want)) seen = 1;
                  const char *root = getenv("DM_ROOT"); char path[1024];
                  if (!seen && nd < 8) {
                      snprintf(path, sizeof path, "%s/bind_%016llx_b%d_%ux%u_f%x_s%llu.bin", root ? root : ".", (unsigned long long)S.sh[1]->key, (int)b->binding,
                               t->d.width, t->d.height, t->d.format, (unsigned long long)t->serial);
                      FILE *f = fopen(path, "wb");
                      if (f) { fwrite(t->mem, 1, t->L.size, f); fclose(f); snprintf(done[nd++], sizeof done[0], "%s", want);
                               VKLOG("bind dump: %s: %ux%u nvn format %#x levels %u, %llu bytes", path, t->d.width, t->d.height, t->d.format, t->d.levels, (unsigned long long)t->L.size); }
                  }
              }
          } }
        if (logfs) nlogfs++;
        if (g_tracing || logfs) VKLOG("  %stexture binding %d handle %#llx id %d: %ux%u nvn format %#x target %d serial %llu pool %p+%#llx size %#llx (mem %p, flags %#x, pool flags %#x, packaged layout %d) → image %p (%ux%u fmt %d layers %u levels %u, gpu-written %d) view %p", logfs ? "logfs " : "", b->binding, (unsigned long long)h, tid, t->d.width, t->d.height, t->d.format, t->d.target,
                             (unsigned long long)t->serial, (const void *)t->pool, (unsigned long long)t->off, (unsigned long long)t->L.size, (const void *)t->mem, (unsigned)t->d.flags, t->pool ? (unsigned)t->pool->flags : 0u, (int)t->has_layout, (void *)im, im ? im->w : 0, im ? im->h : 0, im ? im->fmt : 0, im ? im->layers : 0, im ? im->levels : 0, im ? (int)im->gpu_w : -1, (void *)ii->imageView);
        if (im) {
            im->used = g_tex_frame; im->last_use = fence;
            if (im->packaged) im->pkg_used = g_tex_frame;
            u |= (im->wseq != 0) || im->vtype == VK_IMAGE_VIEW_TYPE_CUBE || im->vtype == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY || im->vtype == VK_IMAGE_VIEW_TYPE_3D;
        }
        if (ii->imageView) {
            num = view_num(t, v);
            if (im && !im->lin_mem && !im->novl && !(im->flags & (NVN_TEXTURE_FLAGS_LINEAR | NVN_TEXTURE_FLAGS_LINEAR_RENDER_TARGET))) {
                int is_sp = im->pkg_sparse || (t && t->pool && nvn_sparse_pool(t->pool));
                pk = is_sp ? 3 : im->packaged ? 2 : 1;
            }
            g_tvc[ck].epoch = g_set_epoch; g_tvc[ck].gen = gtex; g_tvc[ck].vdrop = vdrop; g_tvc[ck].dirty = dnow; g_tvc[ck].pkg_rel = prel; g_tvc[ck].vgen = vgen;
            g_tvc[ck].tid = tid; g_tvc[ck].dim = b->dim; g_tvc[ck].arr = b->flags & 1; g_tvc[ck].v = ii->imageView; g_tvc[ck].im = im;
            g_tvc[ck].num = num; g_tvc[ck].sc = sc; g_tvc[ck].unclamped = (uint8_t)u; g_tvc[ck].persist = (uint8_t)pk;
        }
        if (!storage && ii->imageView && fb_im_match(im)) ii->imageView = g_fb_dst_view;
    }
    if (!ii->imageView) {
        // A registered non-cube image bound where a cube is required cannot
        // form a valid Vulkan view. Record the shader and binding once per
        // stage so the source of the existing typed-dummy fallback is visible.
        if (t && b->dim == 3 && st >= 0 && st < 6) {
            static unsigned warned[6];
            if (warned[st] < 3) {
                warned[st]++;
                VKLOG("[vk] cube fallback: stage %d shader %016llx binding %u texture id %d target %d %ux%u format %#x", st,
                      (unsigned long long)(S.sh[st] ? S.sh[st]->key : 0), (unsigned)b->binding, tid,
                      t->d.target, (unsigned)t->d.width, (unsigned)t->d.height, (unsigned)t->d.format);
            }
        }
        if (g_tracing) VKLOG("  texture binding %d handle %#llx id %d: no texture (%s) → a dummy view", b->binding, (unsigned long long)h, tid, !tid ? "ID 0" : g_var_now == 3 ? "variant 3" : !t ? "the ID is not registered" : "no view");
        const vkfmt_t *f = t ? vk_fmt(t->d.format) : NULL;
        ii->imageView = vk_dummy_view(b->dim == 0xff ? 1 : b->dim, b->flags & 1, (b->flags & 2) != 0, storage, f && f->is_int); num = f && f->is_int ? (f->is_sint ? 2 : 1) : 0;
        if (!tid && g_var_now != 3) pk = 1;
    }
    if (im_out) *im_out = im;
    if (pkind_out) *pkind_out = pk;
    if (!storage) ii->sampler = samp_for(st, b, h, num != 0, u);
    return num;
}
// Reuse within a submission (the cache is emptied when it begins, vk_exec_reset): descriptor sets by their whole content (layout, and every buffer range,
// view, sampler and texel buffer view written), and driver segments by their bytes. Unity draws many times with the same bindings, and every new set
// is an allocation and a vkUpdateDescriptorSets; the driver segment's copy is shared so that a set using it can match.
enum { SETC = 16384, DRVC = 1024 };
typedef struct { uint64_t h, epoch; VkDescriptorSetLayout l; VkDescriptorSet set; size_t off, n; } setc_ent_t;
static setc_ent_t g_setc[SETC], g_psetc[SETC];
// A hash collision must not reuse different descriptors (#2). Keys own explicit Vulkan fields, never scratch pointers or C padding.
// The CPU arena is bounded at 16 MiB and reused at the next submission/pool rotation. When full, new sets simply stay uncached.
enum { SET_KEY_WORDS = 2048, SET_KEY_ARENA_WORDS = 2 * 1024 * 1024 };
static uint64_t g_set_keys[SET_KEY_ARENA_WORDS], g_set_key_epoch;
static uint64_t g_pset_keys[SET_KEY_ARENA_WORDS], g_pset_gen, g_pset_vdrop, g_pset_pgen;
static size_t g_set_key_used, g_pset_key_used;
static int g_pset_safe = 1;   // false while an invalidated persistent pool cannot be rotated
uint32_t vk_pool_gen(void);
static void persist_sync(void) {
    uint64_t vdrop = __atomic_load_n(&g_view_drop_gen, __ATOMIC_ACQUIRE);
    uint64_t pgen = (uint64_t)vk_pool_gen();
    uint64_t pg = vk_persist_pool_gen();
    if ((g_pset_vdrop && g_pset_vdrop != vdrop) || (g_pset_pgen && g_pset_pgen != pgen)) {
        if (!vk_persist_pool_rotate()) {
            // Preserve the last accepted generations so the next call retries.
            // Until then no descriptor from the invalidated pool may be reused.
            g_pset_safe = 0;
            return;
        }
        pg = vk_persist_pool_gen();
    }
    g_pset_safe = 1;
    if (pg != g_pset_gen || vdrop != g_pset_vdrop || pgen != g_pset_pgen) {
        g_pset_gen = pg; g_pset_vdrop = vdrop; g_pset_pgen = pgen;
        g_pset_key_used = 0;
    }
}
static unsigned setc_find(const setc_ent_t *tab, const uint64_t *arena, uint64_t ep, uint64_t h, VkDescriptorSetLayout l, const uint64_t *key, size_t nk) {
    unsigned k0 = (unsigned)(h & (SETC - 1)), k1 = k0 ^ 1u;
    if (tab[k0].epoch == ep && tab[k0].h == h && tab[k0].l == l && tab[k0].n == nk && !memcmp(arena + tab[k0].off, key, nk * sizeof *key)) return k0;
    if (tab[k1].epoch == ep && tab[k1].h == h && tab[k1].l == l && tab[k1].n == nk && !memcmp(arena + tab[k1].off, key, nk * sizeof *key)) return k1;
    return SETC;
}
static void setc_put(setc_ent_t *tab, uint64_t *arena, size_t *used, uint64_t ep, uint64_t h, VkDescriptorSetLayout l, VkDescriptorSet set, const uint64_t *key, size_t nk, uint64_t seq) {
    unsigned k0 = (unsigned)(h & (SETC - 1)), k1 = k0 ^ 1u;
    unsigned ins = tab[k0].epoch != ep ? k0 : tab[k1].epoch != ep ? k1 : ((seq & 1u) ? k1 : k0);
    memcpy(arena + *used, key, nk * sizeof *key);
    tab[ins].h = h; tab[ins].epoch = ep; tab[ins].l = l; tab[ins].set = set; tab[ins].off = *used; tab[ins].n = nk;
    *used += nk;
}
// Keep equality bytes in ordinary CPU memory: mapped scratch may be uncached.
// The maximum live prefix is c2's 0x968 bytes; bytes beyond each prefix are zero.
// GPU-written segments must stay outside this immutable cache.
static struct { uint64_t h, epoch; VkBuffer b; VkDeviceSize o; size_t n; uint8_t data[0x968]; } g_drvc[DRVC];
uint64_t g_set_key_bypass;   // cacheable misses left uncached because the per-submission key arena is full
uint64_t g_set_hits, g_set_new, g_ns_set_build, g_ns_set_hash, g_ns_set_new;   // descriptor sets: reused, new; time collecting their descriptors, hashing them, allocating and writing new ones
// Static descriptor content only: stage_set has already moved dynamic buffer offsets to the bind.
// 2048 words cover its 96 writes, 384 image entries and 96 buffer/texel entries; larger keys bypass caching.
static size_t set_key(uint64_t key[SET_KEY_WORDS], VkDescriptorSetLayout layout, const VkWriteDescriptorSet *w, uint32_t nw) {
    size_t n = 0; key[n++] = (uint64_t)layout; key[n++] = nw;
    for (uint32_t i = 0; i < nw; i++) {
        const VkWriteDescriptorSet *x = &w[i]; unsigned kind = x->pBufferInfo ? 1 : x->pImageInfo ? 2 : x->pTexelBufferView ? 3 : 0;
        size_t stride = kind == 3 ? 1 : kind ? 3 : 0;
        if (!kind || SET_KEY_WORDS - n < 5 || x->descriptorCount > (SET_KEY_WORDS - n - 5) / stride) return 0;
        key[n++] = x->dstBinding; key[n++] = x->dstArrayElement; key[n++] = (uint64_t)x->descriptorType; key[n++] = x->descriptorCount; key[n++] = kind;
        for (uint32_t j = 0; j < x->descriptorCount; j++) {
            if (kind == 1) { const VkDescriptorBufferInfo *b = &x->pBufferInfo[j]; key[n++] = (uint64_t)b->buffer; key[n++] = b->offset; key[n++] = b->range; }
            else if (kind == 2) { const VkDescriptorImageInfo *im = &x->pImageInfo[j]; key[n++] = (uint64_t)im->sampler; key[n++] = (uint64_t)im->imageView; key[n++] = (uint64_t)im->imageLayout; }
            else key[n++] = (uint64_t)x->pTexelBufferView[j];
        }
    }
    return n;
}
// Four independent accumulators hide the dependency chain of a long descriptor
// key. Hashes only select candidates: setc_find also compares the entire key.
static uint64_t set_hash(const uint64_t *p, size_t n) {
    uint64_t a = 0xcbf29ce484222325ull, b = 0x9e3779b97f4a7c15ull;
    uint64_t c = 0x243f6a8885a308d3ull, d = 0x13198a2e03707344ull;
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        a = (a ^ p[i]) * 0x9e3779b97f4a7c15ull;
        b = (b ^ p[i + 1]) * 0xc2b2ae3d27d4eb4full;
        c = (c ^ p[i + 2]) * 0x165667b19e3779f9ull;
        d = (d ^ p[i + 3]) * 0x85ebca77c2b2ae63ull;
    }
    uint64_t h = a ^ (b >> 7 | b << 57) ^ (c >> 19 | c << 45) ^ (d >> 31 | d << 33) ^ n;
    for (; i < n; i++) h = (h ^ p[i]) * 0x9e3779b97f4a7c15ull;
    h ^= h >> 33; h *= 0xff51afd7ed558ccdull; h ^= h >> 33;
    return h;
}
// Driver segments are byte arrays with no guaranteed uint64_t alignment.
// Their normal sizes are multiples of eight; memcpy keeps all loads defined.
// The caches compare the bytes as well as this hash.
static uint64_t driver_hash(const void *data, size_t n) {
    if (n & 7u) return fnv(0xcbf29ce484222325ull, data, n);
    const uint8_t *p = data; size_t i = 0;
    uint64_t a = 0xcbf29ce484222325ull, b = 0x9e3779b97f4a7c15ull;
    uint64_t c = 0x243f6a8885a308d3ull, d = 0x13198a2e03707344ull;
    for (; i + 32 <= n; i += 32) {
        uint64_t w, x, y, z;
        memcpy(&w, p + i, 8); memcpy(&x, p + i + 8, 8);
        memcpy(&y, p + i + 16, 8); memcpy(&z, p + i + 24, 8);
        a = (a ^ w) * 0x9e3779b97f4a7c15ull;
        b = (b ^ x) * 0xc2b2ae3d27d4eb4full;
        c = (c ^ y) * 0x165667b19e3779f9ull;
        d = (d ^ z) * 0x85ebca77c2b2ae63ull;
    }
    uint64_t h = a ^ (b >> 7 | b << 57) ^ (c >> 19 | c << 45) ^ (d >> 31 | d << 33) ^ n;
    for (; i < n; i += 8) { uint64_t w; memcpy(&w, p + i, 8); h = (h ^ w) * 0x9e3779b97f4a7c15ull; }
    h ^= h >> 33; h *= 0xff51afd7ed558ccdull; h ^= h >> 33;
    return h;
}
static void drv_shared(int st, int bank, VkBuffer *buf, VkDeviceSize *off, int dyn, int *is_const_out) {   // the driver segment: built, then one copy per distinct content in the submission
    if (is_const_out) *is_const_out = 0;
    if (bank == 0 && st < 3 && !g_draw_binst && !g_ssbo_nonzero[st] && !g_x_nodrvc) {
        *buf = vk_drv0_const_buffer(); *off = 0;
        if (is_const_out) *is_const_out = 1;
        return;
    }
    if (bank == 0 && st < 3 && !g_x_nodrvc &&
        g_drv0_fast[st].epoch == g_set_epoch &&
        (!g_drv0_fast[st].is_const || (g_pset_safe && g_drv0_fast[st].pset_gen == g_pset_gen)) &&
        g_drv0_fast[st].ssbo_gen == g_ssbo_gen[st] &&
        g_drv0_fast[st].binst == g_draw_binst) {
        *buf = g_drv0_fast[st].b; *off = g_drv0_fast[st].o;
        if (is_const_out) *is_const_out = g_drv0_fast[st].is_const;
        return;
    }
    uint8_t d[0x968]; drv_segment(st, bank, d, dyn);
    // only the bytes drv_segment can write are hashed (bank 0 ends at 0x648, the c2 table at 0x968; the rest is always zero): 4 KB was 512 hash steps a segment
    size_t n = bank ? 0x968 : 0x648;
    uint64_t h = driver_hash(d, n);
    if (bank == 0 && st < 3 && !g_x_nodrvc && g_persist_desc && g_pset_safe && vk_pdrv_get(d, n, h, buf, off)) {
        if (is_const_out) *is_const_out = 1;
        g_drv0_fast[st] = (typeof(g_drv0_fast[0])){g_set_epoch, g_pset_gen, g_ssbo_gen[st], g_draw_binst, *buf, *off, 1};
        return;
    }
    unsigned k = (unsigned)(h % DRVC);
    // If different banks hash alike, include the longer live prefix so its tail
    // cannot be mistaken for the shorter bank's implicit zeros.
    size_t compare = n > g_drvc[k].n ? n : g_drvc[k].n;
    int equal = 0;
    if (g_drvc[k].epoch == g_set_epoch && g_drvc[k].h == h && !g_x_nodrvc) {
        // drv_segment initializes only its live prefix. A longer cached bank
        // must be compared against the short bank's implicit zero tail.
        if (n < compare) memset(d + n, 0, compare - n);
        equal = !memcmp(g_drvc[k].data, d, compare);
    }
    if (equal) {
        *buf = g_drvc[k].b; *off = g_drvc[k].o;
        if (bank == 0 && st < 3) g_drv0_fast[st] = (typeof(g_drv0_fast[0])){g_set_epoch, g_pset_gen, g_ssbo_gen[st], g_draw_binst, *buf, *off, 0};
        return;
    }
    uint8_t *p = vk_scratch(0x1000, V.props.limits.minUniformBufferOffsetAlignment, buf, off); memcpy(p, d, n); memset(p + n, 0, 0x1000 - n);
    g_drvc[k].h = h; g_drvc[k].epoch = g_set_epoch; g_drvc[k].b = *buf; g_drvc[k].o = *off; g_drvc[k].n = n;
    memcpy(g_drvc[k].data, d, n); memset(g_drvc[k].data + n, 0, sizeof g_drvc[k].data - n);
    if (bank == 0 && st < 3 && !g_x_nodrvc) g_drv0_fast[st] = (typeof(g_drv0_fast[0])){g_set_epoch, g_pset_gen, g_ssbo_gen[st], g_draw_binst, *buf, *off, 0};
}
// A binding that runs past its chunk's end into the pool's next chunk (pools over ZC_CHUNK come in chunks, each its own buffer, and the replay looks a binding up by its first byte):
// the GPU would read past the buffer, and with robustBufferAccess off it saw zeros. Found with smaller chunks in a fork: Pokemon Pokopia's per-frame constants, a 64 MB ring, crossed
// a 16 MB chunk's end about 2.5 times a second on an AYN Thor, one frame of black objects with a white bloom halo or a model's bones collapsed each time a draw read past it (7 in 3
// minutes at one spot, 0 with this). A constant buffer is bound from a copy of the whole range out of CPU memory (vk_ubd_read, as a deferred update's shadow); a storage or index
// range is memory the GPU may write, so it is counted and named, not copied
extern uint64_t g_ubd_gen;
static uint64_t g_cross[4];   // ranges across a chunk's end: constant buffers copied, storage buffers, vertex buffers (their bound range), index buffers (the draw's indices)
static void vk_cross(int k, uint64_t a, uint64_t n, const vkpool_t *p) {
    // vertex buffers: the stream's bound range, which a draw may read only part of (Pokopia, 16 MB chunks: 32,768 such bindings in 3 minutes of ~1 MB ranges, no wrong frame)
    static const char *const what[4] = {"constant buffer ranges (bound from a copy)", "storage buffer ranges", "vertex buffer bound ranges (a draw may read less)", "index ranges"};
    uint64_t c = ++g_cross[k]; if (!(c & (c - 1))) VKLOG("%s%llu %s across a memory pool chunk's end (this one %#llx +%#llx, the chunk ends at %#llx)", k == 1 || k == 3 ? "[RED] " : "", (unsigned long long)c, what[k],
                                                           (unsigned long long)a, (unsigned long long)n, (unsigned long long)p->hi);
}
// a constant buffer binding's descriptor (stage_set, set_memo_get): its pool's buffer from the alignment boundary below it, or the shadow of the deferred updates over it
static void cbuf_desc(int st, const vkshader_t *s, const dmsv_bind *b, VkDescriptorBufferInfo *bi, int *scratch_out) {
    if (scratch_out) *scratch_out = 0;
    int bidx = (s && s->b) ? (int)(b - s->b) : -1;
    int as_ssbo = (bidx >= 0 && bidx < 64 && ((s->ubo_as_ssbo >> bidx) & 1ull));
    VkDeviceSize al = V.props.limits.minUniformBufferOffsetAlignment;
    if (as_ssbo && V.props.limits.minStorageBufferOffsetAlignment > al) al = V.props.limits.minStorageBufferOffsetAlignment;
    const p_bind_buf *u = b->reg >= 0 && b->reg < 16 ? &S.ubo[st][b->reg] : NULL;
    uint64_t n = u && u->size ? (u->size > 65536 ? 65536 : u->size) : 65536; VkBuffer buf; VkDeviceSize off;
    static struct { uint32_t gen; vkpool_t *p; } cbuf_pc[4]; static unsigned cbuf_pi;
    vkpool_t *p = NULL;
    if (g_var_now != 9 && u && u->addr) {
        uint32_t pg = vk_pool_gen();
        for (int k = 0; k < 4; k++) {
            if (cbuf_pc[k].gen == pg && cbuf_pc[k].p && u->addr >= cbuf_pc[k].p->lo && u->addr < cbuf_pc[k].p->hi) {
                p = cbuf_pc[k].p; break;
            }
        }
        if (!p) {
            p = vk_pool_of(u->addr, 1);
            if (p) { unsigned s_ = cbuf_pi++ & 3u; cbuf_pc[s_].gen = pg; cbuf_pc[s_].p = p; }
        }
    }
    if (!p) { *bi = (VkDescriptorBufferInfo){vk_zero_buffer(), 0, 65536}; return; }
    buf = p->buf; off = u->addr - p->lo;
    if (off + n > p->hi - p->lo) {
        if (p->hi < p->end && u->addr + n <= p->end) {   // into the pool's next chunk (vk_cross): the whole range from CPU memory, one copy per submission
            static struct { uint64_t a, n, ep, gen; VkBuffer b; VkDeviceSize o; } cc[16]; unsigned k = (unsigned)(u->addr >> 8) % 16;
            if (cc[k].a != u->addr || cc[k].n != n || cc[k].ep != g_set_epoch || cc[k].gen != g_ubd_gen) {
                uint8_t *d = vk_scratch(n, al, &buf, &off); vk_ubd_read(u->addr, n, d); vk_cross(0, u->addr, n, p);
                cc[k].a = u->addr; cc[k].n = n; cc[k].ep = g_set_epoch; cc[k].gen = g_ubd_gen; cc[k].b = buf; cc[k].o = off;
            } else { buf = cc[k].b; off = cc[k].o; }
            if (__builtin_expect(g_ubolog_key != 0, 0)) ubo_log(s, st, b->reg, u->addr, n);
            if (scratch_out) *scratch_out = 1;
            *bi = (VkDescriptorBufferInfo){buf, off, n}; return;
        }
        n = p->hi - p->lo - off;
    }
    if (__builtin_expect(g_ubolog_key != 0, 0)) ubo_log(s, st, b->reg, u->addr, n);
    if (__builtin_expect(g_vk_nubd != 0, 0) && vk_ubd_shadow(u->addr, n, &buf, &off)) { if (scratch_out) *scratch_out = 1; *bi = (VkDescriptorBufferInfo){buf, off, n}; return; }   // deferred updates in it: their shadow
    if (off % al) VKRED_ONCE(40, "uniform buffer at an offset not aligned to %llu", (unsigned long long)al);
    *bi = (VkDescriptorBufferInfo){buf, p->boff + off - off % al, n + off % al};   // (off is from the pool's start, its buffer starts boff before it)
}
// The set a stage's last draw got, and what it was built from. Between two draws most stages change no texture, sampler, image or storage buffer, only
// the offsets of their constant buffers, which go to the bind (dynamic uniform buffers). Then nothing is collected or hashed: the constant buffers alone are
// looked at again, and their buffer and range must be the same (the offset too for one that is not dynamic). It holds within one submission (the sets and
// the driver segments' copies are its own) while the stage's shader and bindings (g_bind_gen, g_ubo_gen; only real changes count), the texture IDs (g_tex_gen),
// sampler IDs (g_samp_gen), memory pools (vk_pool_gen) and the base instance (the driver segment's c0 + 0x644) are unchanged. Images keep the last_use the
// first build gave them: the fence it names is the same for the whole submission. Not for compute (its driver segment holds the dispatch size and its storage
// buffers are marked written), nor for a shader that reads handles or addresses from uniform buffer memory (that memory changes under the same bindings).
// DM_VK_X_NOSETMEMO=1 (live): always collected. DM_VK_X_SETVERIFY=1 (live): one hit in 64 is collected anyway and compared, [RED] on a difference
enum { MEMO_CB = 16, MEMO_SB = 16, MEMO_REFS = 48, MEMO_BUCKETS = 512, MEMO_WAYS = 8 };
enum { REF_TEX_SLOT = 1, REF_SAMP_SLOT = 2, REF_IMG_SLOT = 3, REF_SBUF_SLOT = 4 };
static uint64_t g_ssbo_slot_gen[6][16];
// storage buffer / ubo-ptr descriptor (stage_set, set_memo_get)
static void sbuf_desc(int st, const vkshader_t *s, const dmsv_bind *b, uint64_t a, uint64_t n, VkDescriptorBufferInfo *bi) {
    static struct { uint32_t gen; vkpool_t *p; } sbuf_pc[4]; static unsigned sbuf_pi;
    vkpool_t *p = NULL;
    if (a) {
        uint32_t pg = vk_pool_gen();
        for (int k = 0; k < 4; k++) {
            if (sbuf_pc[k].gen == pg && sbuf_pc[k].p && a >= sbuf_pc[k].p->lo && a < sbuf_pc[k].p->hi) {
                p = sbuf_pc[k].p; break;
            }
        }
        if (!p) {
            p = vk_pool_of(a, 1);
            if (p) { unsigned s_ = sbuf_pi++ & 3u; sbuf_pc[s_].gen = pg; sbuf_pc[s_].p = p; }
        }
    }
    if (!p) { *bi = (VkDescriptorBufferInfo){vk_zero_buffer(), 0, 65536}; return; }
    VkBuffer buf = p->buf; VkDeviceSize off = a - p->lo;
    if (n && off + n > p->hi - p->lo && p->hi < p->end) {
        vk_cross(1, a, n, p);
        // The declared range crosses chunks; log the shader and the retained descriptor size.
        if (g_cross[1] == 1) VKLOG("[RED] storage range truncated: stage %d shader %016llx binding %u requested %#llx bytes, retained %#llx", st,
            (unsigned long long)s->key, (unsigned)b->binding, (unsigned long long)n,
            (unsigned long long)(p->hi - p->lo - off));
    }
    if (!n || off + n > p->hi - p->lo) n = p->hi - p->lo - off;
    // bound from the 256-byte boundary below it, the boundary the translator offsets every access from (shader_vk.py SB_ALIGN; a multiple of any device's minimum alignment)
    const VkDeviceSize al = SB_ALIGN; if (V.props.limits.minStorageBufferOffsetAlignment > al) VKRED_ONCE(41, "storage buffer alignment %llu above %llu", (unsigned long long)V.props.limits.minStorageBufferOffsetAlignment, (unsigned long long)al);
    *bi = (VkDescriptorBufferInfo){buf, p->boff + off - off % al, n + off % al};
    if (st == 5 && b->kind != RK_UBO_PTR) { void vk_gpu_wrote(uint64_t a, uint64_t n); vk_gpu_wrote(a, n); }   // a dispatch's storage buffers: taken as written
}
typedef struct {
    vkshader_t *s;
    uint64_t epoch, pset_gen, vdrop, dirty, pkg_rel, vgen;
    uint64_t bind, ubo, ubd, tex, samp, ssbo_gen;
    uint64_t h, um, im, cgen[MEMO_CB], sgen[MEMO_SB];
    uint64_t img_w0_mask, img_stor_mask;
    uint32_t pool, binst, dofs[96];
    uint8_t persist, has_pkg, has_sparse, has_drv0, drv0_pos, ncb, nsb, nrefs, nimgs;
    uint8_t ci[MEMO_CB], cpos[MEMO_CB], si[MEMO_SB], spos[MEMO_SB];
    VkBuffer drv0_buf;
    VkDescriptorBufferInfo cd[MEMO_CB], sd[MEMO_SB];
    uint8_t rkind[MEMO_REFS]; uint16_t rslot[MEMO_REFS]; uint64_t rval[MEMO_REFS], rsseq[MEMO_REFS];
    vkimg_t *imgs[MEMO_REFS];
    VkDescriptorSet set;
} set_memo_t;
static set_memo_t g_smemo[3][MEMO_BUCKETS][MEMO_WAYS];
static uint8_t g_smemo_next[3][MEMO_BUCKETS];
static uint8_t g_smemo_last[3][MEMO_BUCKETS];   // try the last successful way first; every hit still passes the full validity checks below
static uint64_t g_bind_gen[6], g_ubo_gen[6], g_ubo_slot_gen[6][16];   // a stage's handles or storage buffers changed (bind_handles_rec, OP_BIND_SSBO), its uniform buffers (OP_BIND_UBO)
uint64_t g_set_memo, g_set_memo_bad;   // memo hits, and differences the verify mode found
// Opt-in DM_VK_PROF_SLOW counters: hit, same-shader invalidation,
// absent/full, absent/free, occupied replacement, and immediate-evictee return.
uint64_t g_set_memo_stats[3][6];
static vkshader_t *g_memo_last_evicted[3][MEMO_BUCKETS];
static int g_memo_diag_active;
static void memo_diag_set(int on) {
    if (on && !g_memo_diag_active) memset(g_memo_last_evicted, 0, sizeof g_memo_last_evicted);
    g_memo_diag_active = on;
}
extern uint64_t g_ubd_gen;
static inline unsigned memo_bucket_for(int st, const vkshader_t *s) {
    uint64_t k = s->key ^ (s->key >> 17);
    for (int i = 0; i < (int)s->memo_ntex; i++) {
        uint64_t h = vk_tex_slot_handle(S.tex[st], S.img[st], s->memo_tex_slot[i]);
        k = (k ^ h) * 0x9e3779b97f4a7c15ull;
    }
    k ^= k >> 33;
    return (unsigned)(k & (MEMO_BUCKETS - 1));
}
static int set_memo_ok(vkshader_t *s) {
    if (!s->setmemo) {
        int ok = 1, ncb = 0, nsb = 0, nrefs = 0, nimgs = 0, ntex = 0;
        for (int i = 0; i < s->nbind; i++) {
            const dmsv_bind *b = &s->b[i];
            int k = b->kind;
            int k_ok = (k == RK_SUPPORT || k == RK_C1 || k == RK_CBUF || k == RK_DRV || k == RK_SBUF ||
                        (k == RK_TEX && b->count == 1) || (k == RK_IMG && b->count <= 1));
            ok &= k_ok && b->samp != RS_UBO && i < 256;
            ncb += (k == RK_CBUF);
            if (k == RK_TEX && b->count == 1 && b->reg >= 0 && b->reg < 256 && ntex < 16)
                s->memo_tex_slot[ntex++] = (uint8_t)b->reg;
            if (k == RK_TEX || k == RK_IMG) { nrefs++; nimgs++; if (b->samp == RS_SLOT) nrefs++; }
            else if (k == RK_SBUF) { if (s->dyn[i] == 2) nsb++; else nrefs++; }
        }
        s->memo_ntex = (uint8_t)ntex;
        s->setmemo = (ok && ncb <= MEMO_CB && nsb <= MEMO_SB && nrefs <= MEMO_REFS && nimgs <= MEMO_REFS) ? 1 : 2;
    }
    return s->setmemo == 1;
}
static int set_memo_get(int st, vkshader_t *s, uint32_t *dofs, int *bk_out, int *way_out) {
    uint64_t gtex = __atomic_load_n(&g_tex_gen, __ATOMIC_ACQUIRE);
    uint64_t gsamp = __atomic_load_n(&g_samp_gen, __ATOMIC_ACQUIRE);
    uint64_t vdrop = __atomic_load_n(&g_view_drop_gen, __ATOMIC_ACQUIRE);
    uint64_t prel = __atomic_load_n(&g_pkg_rel_gen, __ATOMIC_ACQUIRE);
    uint64_t dnow = nvn_dirty_now();
    uint64_t vgen = nvn_sparse_gen();
    uint32_t gpool = vk_pool_gen();
    unsigned bk = memo_bucket_for(st, s);
    unsigned first = g_smemo_last[st][bk] & (MEMO_WAYS - 1);
    int stats = g_prof_on, matched = 0, occupied = 0;
    for (int probe = 0; probe < MEMO_WAYS; probe++) {
        int way = (int)((first + (unsigned)probe) & (MEMO_WAYS - 1));
        set_memo_t *m = &g_smemo[st][bk][way];
        if (stats) { matched |= m->s == s; occupied += m->s != NULL; }
        if (m->s != s || m->tex != gtex || m->samp != gsamp || m->pool != gpool || m->binst != g_draw_binst) continue;
        if (m->persist) {
            if (!g_persist_desc || !g_pset_safe || m->pset_gen != g_pset_gen || m->vdrop != vdrop) continue;
            if (m->has_pkg && (m->dirty != dnow || m->pkg_rel != prel)) continue;
            if (m->has_sparse && (m->dirty != dnow || m->pkg_rel != prel || m->vgen != vgen)) continue;
        } else {
            if (m->epoch != g_set_epoch) continue;
        }
        if (m->has_drv0 && (!g_pset_safe || m->epoch != g_set_epoch || m->ssbo_gen != g_ssbo_gen[st] || m->binst != g_draw_binst)) {
            if (m->drv0_pos == 0xff) continue;
            VkBuffer sb; VkDeviceSize so; int dc = 0;
            drv_shared(st, 0, &sb, &so, 0, &dc);
            if (sb != m->drv0_buf || (m->persist && !dc)) continue;
            m->dofs[m->drv0_pos] = (uint32_t)so;
        }
        if (m->nsb && (m->epoch != g_set_epoch || m->ssbo_gen != g_ssbo_gen[st])) {
            int ok = 1, same_ep = (m->epoch == g_set_epoch);
            for (int k = 0; k < m->nsb; k++) {
                const dmsv_bind *sb = &s->b[m->si[k]];
                int reg = sb->reg;
                uint64_t sg = (reg >= 0 && reg < 16) ? g_ssbo_slot_gen[st][reg] : 0;
                if (same_ep && m->sgen[k] == sg) continue;
                uint64_t a = (reg >= 0 && reg < 16) ? S.ssbo[st][reg].addr : 0;
                uint64_t n = (reg >= 0 && reg < 16) ? S.ssbo[st][reg].size : 0;
                VkDescriptorBufferInfo d; sbuf_desc(st, s, sb, a, n, &d);
                if (d.buffer != m->sd[k].buffer || d.range != m->sd[k].range || (m->spos[k] == 0xff && d.offset != m->sd[k].offset)) { ok = 0; break; }
                if (m->spos[k] != 0xff) m->dofs[m->spos[k]] = (uint32_t)d.offset;
                m->sgen[k] = sg;
            }
            if (!ok) continue;
        }
        int w0_bad = 0;
        for (int j = 0; j < m->nimgs; j++) {
            if (m->imgs[j] && ((m->img_w0_mask >> j) & 1ull) && m->imgs[j]->wseq != 0) { w0_bad = 1; break; }
        }
        if (w0_bad) continue;
        if (m->epoch != g_set_epoch || m->bind != g_bind_gen[st]) {
            int ok = 1;
            for (int r = 0; r < m->nrefs; r++) {
                uint16_t sl = m->rslot[r];
                switch (m->rkind[r]) {
                case REF_TEX_SLOT: {
                    uint64_t cur = vk_tex_slot_handle(S.tex[st], S.img[st], sl);
                    uint64_t sq = (g_samp_snap && sl < 256) ? S.tex_sseq[st][sl] : 0;
                    if (cur != m->rval[r] || (g_samp_snap && sq != m->rsseq[r])) ok = 0;
                    break;
                }
                case REF_SAMP_SLOT: {
                    uint64_t cur = sl < 128 ? S.samp[st][sl] : 0;
                    uint64_t sq = (g_samp_snap && sl < 128) ? S.samp_sseq[st][sl] : 0;
                    if (cur != m->rval[r] || (g_samp_snap && sq != m->rsseq[r])) ok = 0;
                    break;
                }
                case REF_IMG_SLOT: {
                    uint64_t cur = sl < 32 ? S.img[st][sl] : 0;
                    if (cur != m->rval[r]) ok = 0;
                    break;
                }
                case REF_SBUF_SLOT: {
                    uint64_t a = sl < 16 ? S.ssbo[st][sl].addr : 0;
                    uint64_t sz = sl < 16 ? S.ssbo[st][sl].size : 0;
                    if (a != m->rval[r] || sz != m->rsseq[r]) ok = 0;
                    break;
                }
                default: ok = 0; break;
                }
                if (!ok) break;
            }
            if (!ok) continue;
        }
        if (m->epoch != g_set_epoch || m->ubo != g_ubo_gen[st] || m->ubd != g_ubd_gen) {   // only re-resolve UBO slots whose binding or deferred updates changed
            int ok = 1, ubd_same = (m->epoch == g_set_epoch && m->ubd == g_ubd_gen);
            for (int c = 0; c < m->ncb; c++) {
                const dmsv_bind *cb = &s->b[m->ci[c]];
                uint64_t sg = (cb->reg >= 0 && cb->reg < 16) ? g_ubo_slot_gen[st][cb->reg] : 0;
                if (ubd_same && m->cgen[c] == sg) continue;
                VkDescriptorBufferInfo d; int sc = 0; cbuf_desc(st, s, cb, &d, &sc);
                if (sc && m->persist) { ok = 0; break; }
                if (d.buffer != m->cd[c].buffer || d.range != m->cd[c].range || (m->cpos[c] == 0xff && d.offset != m->cd[c].offset)) { ok = 0; break; }
                if (m->cpos[c] != 0xff) m->dofs[m->cpos[c]] = (uint32_t)d.offset;
                m->cgen[c] = sg;
            }
            if (!ok) continue;
            m->ubo = g_ubo_gen[st]; m->ubd = g_ubd_gen;
        }
        m->epoch = g_set_epoch; m->bind = g_bind_gen[st]; m->ssbo_gen = g_ssbo_gen[st];
        if (m->persist) vk_persist_pool_mark_used();
        uint64_t f = mtl_last_fence() + 1;
        for (int j = 0; j < m->nimgs; j++) {
            vkimg_t *im = m->imgs[j];
            if (!im) continue;
            im->used = g_tex_frame; im->last_use = f;
            if (im->packaged) im->pkg_used = g_tex_frame;
            if ((m->img_stor_mask >> j) & 1ull) im->gpu_w = 1;
            vk_watch(im, "sampled");
        }
        memcpy(dofs, m->dofs, sizeof *dofs * (size_t)s->ndyn); g_num_um = m->um; g_num_im = m->im;
        g_smemo_last[st][bk] = (uint8_t)way;
        *bk_out = (int)bk; *way_out = way;
        if (stats) __atomic_fetch_add(&g_set_memo_stats[st][0], 1, __ATOMIC_RELAXED);
        return 1;
    }
    if (stats) {
        int reason = matched ? 1 : occupied == MEMO_WAYS ? 2 : 3;
        __atomic_fetch_add(&g_set_memo_stats[st][reason], 1, __ATOMIC_RELAXED);
        if (!matched && g_memo_last_evicted[st][bk] == s)
            __atomic_fetch_add(&g_set_memo_stats[st][5], 1, __ATOMIC_RELAXED);
    }
    return 0;
}
// dofs (at least s->ndyn entries): the dynamic offsets of the set's dynamic uniform buffers, in binding order as vkCmdBindDescriptorSets takes them
// indirect_c0 (compute only): a fresh segment for this dispatch's GPU-written counts; never put mutable bytes in drv_shared's content cache.
static VkDescriptorSet stage_set(int st, vkshader_t *s, uint32_t *dofs, VkDescriptorBufferInfo *indirect_c0) {
    // Check before descriptor memo hits: storage/unknown descriptors can write beyond tracked transfer ranges.
    if (g_vk_readback_ranges && !s->readback_safe) vk_readback_unknown();
    persist_sync();
    int memo = st < 3 && !g_fb_src_im && !g_x_nosetmemo && !g_tracing && !g_var_now && !g_x_nosetc && !g_x_nodrvc && !g_ubolog_key && g_td_off < 0 && set_memo_ok(s), verify = 0;
    uint32_t vd[96]; uint64_t vum = 0, vim = 0; int hit_bk = 0, hit_way = 0;   // verify: what the memo gave
    if (memo && set_memo_get(st, s, dofs, &hit_bk, &hit_way)) { static unsigned nv; if (!g_x_setverify || ++nv % 64) { g_set_memo++; return g_smemo[st][hit_bk][hit_way].set; }
        verify = 1; memcpy(vd, dofs, sizeof *dofs * (size_t)s->ndyn); vum = g_num_um; vim = g_num_im; }
    uint64_t gtex = __atomic_load_n(&g_tex_gen, __ATOMIC_ACQUIRE), gsamp = __atomic_load_n(&g_samp_gen, __ATOMIC_ACQUIRE);   // before collecting: a change racing it (game thread) leaves the memo outdated
    uint64_t vdrop = __atomic_load_n(&g_view_drop_gen, __ATOMIC_ACQUIRE), prel = __atomic_load_n(&g_pkg_rel_gen, __ATOMIC_ACQUIRE), dnow = nvn_dirty_now(), vgen = nvn_sparse_gen();
    uint32_t gpool = vk_pool_gen();
    g_tex_snap = (stage_snap_t){gtex, vdrop, prel, dnow, vgen, mtl_last_fence() + 1, UINT64_MAX};
    g_tex_snap_on = 1;
    VkDescriptorSet set = VK_NULL_HANDLE; struct { uint32_t b, o; int i; } dp[96]; int nd = 0; uint64_t tb0 = tick();
    VkWriteDescriptorSet w[96]; VkDescriptorBufferInfo bi[96]; VkDescriptorImageInfo ii[96 * 4]; VkBufferView bv[128]; uint32_t nw = 0, nii = 0, nbv = 0;
    int ncb = 0, nsb = 0; uint8_t mci[MEMO_CB], msi[MEMO_SB]; VkDescriptorBufferInfo mcd[MEMO_CB], msd[MEMO_SB];   // the dynamic/constant buffers, for the memo
    int persist_ok = g_persist_desc && !g_fb_src_im && g_pset_safe && st < 3 && !indirect_c0 && !g_tracing && !g_var_now && !g_x_nosetc && !g_x_nodrvc && g_td_off < 0;
    int has_pkg = 0, has_sparse = 0, has_drv0 = 0, drv0_bi = -1, used_pdrv = 0, nrefs = 0, nimgs = 0; uint64_t img_w0_mask = 0, img_stor_mask = 0;
    VkBuffer drv0_buf = VK_NULL_HANDLE;
    uint8_t mrkind[MEMO_REFS]; uint16_t mrslot[MEMO_REFS]; uint64_t mrval[MEMO_REFS], mrsseq[MEMO_REFS]; vkimg_t *mimgs[MEMO_REFS];
    g_num_um = g_num_im = 0;
    int dynslots = 0;
    if (DM_GAME_TEX_DYN_SLOTS) for (int j = 0; j < s->nbind; j++)
        if (s->b[j].kind == RK_TEXD || s->b[j].kind == RK_SAMPD) dynslots = 1;
    for (int i = 0; i < s->nbind && nw < 96; i++) {
        const dmsv_bind *b = &s->b[i];
        VkWriteDescriptorSet *wr = &w[nw];
        *wr = (VkWriteDescriptorSet){
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = set,
            .dstBinding = b->binding,
            .descriptorCount = 1,
        };
        VkBuffer buf; VkDeviceSize off, len;
        switch (b->kind) {
        case RK_SUPPORT: bi[nw] = (VkDescriptorBufferInfo){vk_support_buffer(), 0, 65536}; break;
        case RK_C1: vk_shader_c1(s, &buf, &off, &len); bi[nw] = (VkDescriptorBufferInfo){buf, off, len}; break;
        case RK_CBUF: { int cb_sc = 0; cbuf_desc(st, s, b, &bi[nw], &cb_sc); if (cb_sc) persist_ok = 0; if (ncb < MEMO_CB) { mci[ncb] = (uint8_t)i; mcd[ncb++] = bi[nw]; } break; }
        case RK_DRV: {
            if (indirect_c0 && st == 5 && b->reg == 0) {
                if (!indirect_c0->buffer) {   // several bindings of c0 in one shader share this dispatch's segment
                    uint8_t *d = vk_scratch(0x1000, V.props.limits.minUniformBufferOffsetAlignment, &indirect_c0->buffer, &indirect_c0->offset);
                    drv_segment(st, 0, d, dynslots); memset(d + 0x648, 0, 0x1000 - 0x648); indirect_c0->range = 0x1000;
                }
                bi[nw] = *indirect_c0;   // retain the real offset before dynamic descriptors move it into dofs
                persist_ok = 0;
            } else {
                VkBuffer sb; VkDeviceSize so; int drv_const = 0;
                drv_shared(st, b->reg, &sb, &so, dynslots, &drv_const);
                bi[nw] = (VkDescriptorBufferInfo){sb, so, 0x1000};
                if (!drv_const) persist_ok = 0;
                if (b->reg == 0) { has_drv0 = 1; drv0_bi = i; drv0_buf = sb; if (drv_const && sb != vk_drv0_const_buffer()) used_pdrv = 1; }
            }
            break; }
        case RK_SBUF: case RK_UBO_PTR: case RK_SBUF_UBO: {
            uint64_t a = 0, n = 0;
            if (b->kind == RK_SBUF && b->reg >= 0 && b->reg < 16) {
                a = S.ssbo[st][b->reg].addr; n = S.ssbo[st][b->reg].size;
                if (s->dyn[i] != 2 && nrefs < MEMO_REFS) { mrkind[nrefs] = REF_SBUF_SLOT; mrslot[nrefs] = (uint16_t)b->reg; mrval[nrefs] = a; mrsseq[nrefs++] = n; }
            }
            else if (b->kind == RK_UBO_PTR && b->reg >= 0 && b->reg < 16) { a = S.ubo[st][b->reg].addr; n = S.ubo[st][b->reg].size; persist_ok = 0; }
            else if (b->kind == RK_SBUF_UBO) { a = (uint64_t)ubo_word(st, b->reg, b->off) | (uint64_t)ubo_word(st, b->reg, b->off + 4) << 32; persist_ok = 0; }
            sbuf_desc(st, s, b, a, n, &bi[nw]);
            if (b->kind == RK_SBUF && s->dyn[i] == 2 && nsb < MEMO_SB) { msi[nsb] = (uint8_t)i; msd[nsb++] = bi[nw]; }
            break; }
        case RK_TEX: case RK_TEX_UBO: case RK_TEX_C2A: {
            int cnt = b->count ? b->count : 32;
            // Twelve 32-entry arrays fill ii; even a scalar after them needs a capacity check, never a truncated write.
            if (nii + (uint32_t)cnt > sizeof ii / sizeof *ii) die("[RED] [vk] image descriptor array exceeds capacity");
            if (b->kind != RK_TEX || cnt > 1) persist_ok = 0;
            for (int k = 0; k < cnt; k++) {
                uint64_t h = b->kind == RK_TEX ? vk_tex_slot_handle(S.tex[st], S.img[st], (unsigned)b->reg) :
                             b->kind == RK_TEX_UBO ? mem_handle(ubo_word(st, b->reg, b->off + 8 * k)) : (b->off >= 0 ? c2_handle(st, b->off + 8 * k) : 0);
                g_tex_sseq = b->kind == RK_TEX && b->reg >= 0 && b->reg < 256 ? S.tex_sseq[st][b->reg] : 0;
                vkimg_t *im = NULL; int pk = 0;
                int num = tex_desc_for(st, b, h, &ii[nii + k], 0, &im, &pk);
                if (num && i < 64) { if (num == 1) g_num_um |= 1ull << i; else g_num_im |= 1ull << i; }
                if (pk == 0) persist_ok = 0; else if (pk == 2) has_pkg = 1; else if (pk == 3) { has_pkg = 1; has_sparse = 1; }
                if (b->kind == RK_TEX && cnt == 1) {
                    if (nrefs < MEMO_REFS) { mrkind[nrefs] = REF_TEX_SLOT; mrslot[nrefs] = (uint16_t)(unsigned)b->reg; mrval[nrefs] = h; mrsseq[nrefs++] = g_tex_sseq; }
                    if (b->samp == RS_SLOT && nrefs < MEMO_REFS) {
                        uint16_t ss = (uint16_t)b->samp_arg;
                        mrkind[nrefs] = REF_SAMP_SLOT; mrslot[nrefs] = ss;
                        mrval[nrefs] = ss < 128 ? S.samp[st][ss] : 0;
                        mrsseq[nrefs++] = ss < 128 ? S.samp_sseq[st][ss] : 0;
                    }
                    if (nimgs < MEMO_REFS) {
                        if (im && im->wseq == 0) img_w0_mask |= 1ull << nimgs;
                        mimgs[nimgs++] = im;
                    }
                }
            }
            wr->pImageInfo = &ii[nii]; nii += (uint32_t)cnt; wr->descriptorCount = (uint32_t)cnt; wr->descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; nw++;
            continue; }
        case RK_TEXD: case RK_SAMPD: {
            persist_ok = 0;
            int cnt = b->count ? b->count : 32;
            if (b->desc == RD_TBUF) {
                if (cnt > 32 || nbv + (uint32_t)cnt > sizeof bv / sizeof *bv) die("[RED] [vk] dynamic texel buffer array exceeds capacity");
                for (int k = 0; k < cnt; k++) {
                    uint64_t h = dynslots ? (S.tex[st][128+k] ? S.tex[st][128+k] : S.tex[st][k]) : 0;
                    const view_t *v = NULL; const tex_t *t = NULL;
                    int tid = (int)(h & 0xfffff);
                    bv[nbv + k] = tid && vk_tex_by_id(tid, &v, &t) && t && t->d.target == NVN_TEXTURE_TARGET_BUFFER && !view_num(t, NULL) ? vk_tbuf_view(t, 0) : VK_NULL_HANDLE;   // these arrays declare float texels: an integer-format buffer takes the dummy, as the texture array below
                    if (!bv[nbv + k]) bv[nbv + k] = vk_dummy_tbuf(0);
                }
                if (dynslots) { static int noted; if (!noted++) VKLOG("dynamic texel buffer slot arrays enabled (32 entries)"); }
                wr->pTexelBufferView = &bv[nbv]; nbv += (uint32_t)cnt; wr->descriptorCount = (uint32_t)cnt;
                wr->descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
                nw++; continue;
            }
            if (cnt > 32 || nii + (uint32_t)cnt > sizeof ii / sizeof *ii) die("[RED] [vk] dynamic texture array exceeds capacity");
            for (int k = 0; k < cnt; k++) {
                VkDescriptorImageInfo *di = &ii[nii + k]; memset(di, 0, sizeof *di);
                if (b->kind == RK_SAMPD) {
                    int sid = dynslots ? (int)(S.samp[st][k] >> 20) : 0;
                    if (!sid && dynslots) sid = (int)(S.tex[st][k] >> 20);
                    di->sampler = sid ? vk_samp_by_id(sid) : VK_NULL_HANDLE;
                    if (!di->sampler) di->sampler = vk_dummy_sampler();
                } else {
                    uint64_t h = dynslots ? (S.tex[st][k] ? S.tex[st][k] : S.tex[st][128+k]) : 0;
                    const view_t *v = NULL; const tex_t *t = NULL;
                    int tid = (int)(h & 0xfffff), fits = 0;
                    if (tid && vk_tex_by_id(tid, &v, &t) && t) {
                        int target = v && v->set_target ? v->target : t->d.target;
                        fits = b->dim == 3 ? (t->d.width == t->d.height && (target == 8 || target == 9 || (target == 4 && t->d.depth >= 6))) :
                               b->dim == 2 ? target == 2 : b->dim == 1 ? (target == 1 || target == 4 || target == 8 || target == 9) : (target == 0 || target == 3);
                        if (view_num(t, v)) fits = 0; // these arrays declare floating-point texels
                    }
                    dmsv_bind vb = *b; vb.samp = RS_TEX;
                    tex_desc_for(st, &vb, fits ? h : 0, di, 0, NULL, NULL);
                    di->sampler = VK_NULL_HANDLE; // separate sampled image, not combined
                }
            }
            if (dynslots) { static int noted; if (!noted++) VKLOG("dynamic texture slot arrays enabled (32 entries)"); }
            wr->pImageInfo = &ii[nii]; nii += (uint32_t)cnt; wr->descriptorCount = (uint32_t)cnt;
            wr->descriptorType = b->kind == RK_TEXD ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE : VK_DESCRIPTOR_TYPE_SAMPLER;
            nw++; continue;
        }
        case RK_IMG: case RK_IMG_UBO: {
            if (nii >= sizeof ii / sizeof *ii) die("[RED] [vk] storage image descriptor exceeds capacity");
            uint64_t h = b->kind == RK_IMG ? (b->reg >= 0 && b->reg < 32 ? S.img[st][b->reg] : 0) : mem_handle(ubo_word(st, b->reg, b->off));
            vkimg_t *im = NULL; int pk = 0;
            tex_desc_for(st, b, h, &ii[nii], 1, &im, &pk); wr->pImageInfo = &ii[nii++]; wr->descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE; nw++;
            if (b->kind != RK_IMG || pk == 0) persist_ok = 0; else if (pk == 2) has_pkg = 1; else if (pk == 3) { has_pkg = 1; has_sparse = 1; }
            if (b->kind == RK_IMG && b->reg >= 0 && b->reg < 32) {
                if (nrefs < MEMO_REFS) { mrkind[nrefs] = REF_IMG_SLOT; mrslot[nrefs] = (uint16_t)b->reg; mrval[nrefs] = h; mrsseq[nrefs++] = 0; }
                if (nimgs < MEMO_REFS) {
                    if (im && im->wseq == 0) img_w0_mask |= 1ull << nimgs;
                    img_stor_mask |= 1ull << nimgs;
                    mimgs[nimgs++] = im;
                }
            }
            continue; }
        case RK_TBUF: case RK_TBUF_UBO: case RK_IMG_TBUF: {
            persist_ok = 0;
            if (nbv >= sizeof bv / sizeof *bv) die("[RED] [vk] texel buffer descriptor exceeds capacity");
            uint64_t h = b->kind == RK_TBUF ? vk_tex_slot_handle(S.tex[st], S.img[st], (unsigned)b->reg) : b->kind == RK_IMG_TBUF ? (b->reg >= 0 && b->reg < 32 ? S.img[st][b->reg] : 0) : mem_handle(ubo_word(st, b->reg, b->off));
            const view_t *v; const tex_t *t = NULL; int tid = (int)(h & 0xfffff);
            bv[nbv] = tid && vk_tex_by_id(tid, &v, &t) && t && t->d.target == NVN_TEXTURE_TARGET_BUFFER ? vk_tbuf_view(t, b->kind == RK_IMG_TBUF) : VK_NULL_HANDLE;
            if ((g_tracing && g_x_tracepass >= 0) || (st == 5 && g_x_tracepass == -2)) VKLOG("  texel buffer binding %d (kind %d, cbuf %d +%d): handle %#llx → %s format %#x, %u elements at %#llx%s", b->binding, b->kind, b->reg, b->off,
                (unsigned long long)h, t ? "texture" : "no texture", t ? t->d.format : 0, t ? t->d.width : 0, t ? (unsigned long long)(uintptr_t)t->mem : 0ull, bv[nbv] ? "" : " (the dummy: zeros)");
            if (!bv[nbv]) bv[nbv] = vk_dummy_tbuf(b->kind == RK_IMG_TBUF);
            else if (i < 64) { int num = view_num(t, NULL); if (num == 1) g_num_um |= 1ull << i; else if (num == 2) g_num_im |= 1ull << i; }   // texel buffers read and write their words alike (storage ones too: gfx_vk_shader.c spv_int_images)
            wr->pTexelBufferView = &bv[nbv++]; wr->descriptorType = b->kind == RK_IMG_TBUF ? VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER : VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER; nw++;
            continue; }
        default: {   // unknown: the descriptor type it was declared with, filled with what reads zero
            if (b->desc == RD_UBO || b->desc == RD_SSBO) bi[nw] = (VkDescriptorBufferInfo){vk_zero_buffer(), 0, 65536};
            else if (b->desc == RD_SAMPLED || b->desc == RD_STORAGE) {
                int cnt = b->count ? b->count : 32;
                if (nii + (uint32_t)cnt > sizeof ii / sizeof *ii) die("[RED] [vk] fallback image descriptor array exceeds capacity");
                ii[nii] = (VkDescriptorImageInfo){b->desc == RD_SAMPLED ? vk_dummy_sampler() : VK_NULL_HANDLE, vk_dummy_view(b->dim == 0xff ? 1 : b->dim, b->flags & 1, (b->flags & 2) != 0, b->desc == RD_STORAGE, 0), VK_IMAGE_LAYOUT_GENERAL};
                for (int k = 1; k < cnt; k++) ii[nii + k] = ii[nii];
                wr->pImageInfo = &ii[nii]; nii += (uint32_t)cnt; wr->descriptorCount = (uint32_t)cnt;
                wr->descriptorType = b->desc == RD_SAMPLED ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE; nw++; continue;
            } else if (b->desc == RD_TBUF || b->desc == RD_STORAGE_TBUF) {
                if (nbv >= sizeof bv / sizeof *bv) die("[RED] [vk] texel buffer descriptor exceeds capacity");
                bv[nbv] = vk_dummy_tbuf(b->desc == RD_STORAGE_TBUF); wr->pTexelBufferView = &bv[nbv++];
                wr->descriptorType = b->desc == RD_TBUF ? VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER; nw++; continue; }
            else continue;
        }
        }
        wr->pBufferInfo = &bi[nw]; wr->descriptorType = (b->desc == RD_SSBO || (i < 64 && ((s->ubo_as_ssbo >> i) & 1ull))) ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        if (s->dyn[i]) {   // the offset goes to the bind, so the set's content (and its reuse) does not depend on it
            if (bi[nw].offset > UINT32_MAX) VKRED_ONCE(42, "dynamic %s buffer offset past 4 GB", s->dyn[i] == 2 ? "storage" : "uniform");
            int j = nd++; while (j > 0 && dp[j - 1].b > b->binding) { dp[j] = dp[j - 1]; j--; }
            dp[j].b = b->binding; dp[j].o = (uint32_t)bi[nw].offset; dp[j].i = i; bi[nw].offset = 0;
            wr->descriptorType = s->dyn[i] == 2 ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
        }
        nw++;
    }
    g_tex_snap_on = 0;
    for (int j = 0; j < nd; j++) dofs[j] = dp[j].o;
    if (g_tracing) for (int j = 0; j < nd; j++) VKLOG("  stage %d binding %u: dynamic offset %u", st, dp[j].b, dp[j].o);
    if (g_tracing) for (uint32_t i = 0; i < nw; i++) {   // the refused draw (bisection): every descriptor it is given
        const VkWriteDescriptorSet *x = &w[i];
        if (x->pBufferInfo) VKLOG("  stage %d binding %u type %d: buffer %p +%llu size %llu", st, x->dstBinding, x->descriptorType, (void *)x->pBufferInfo->buffer, (unsigned long long)x->pBufferInfo->offset, (unsigned long long)x->pBufferInfo->range);
        else if (x->pImageInfo) for (uint32_t k = 0; k < x->descriptorCount && k < 4; k++) VKLOG("  stage %d binding %u[%u] type %d: view %p sampler %p", st, x->dstBinding, k, x->descriptorType, (void *)x->pImageInfo[k].imageView, (void *)x->pImageInfo[k].sampler);
        else if (x->pTexelBufferView) VKLOG("  stage %d binding %u type %d: texel buffer view %p", st, x->dstBinding, x->descriptorType, (void *)x->pTexelBufferView[0]);
    }
    // the set's content, then an earlier identical set of this submission or a new one
    uint64_t tb1 = tick(); g_ns_set_build += tb1 - tb0;
    uint64_t key[SET_KEY_WORDS]; size_t nk = set_key(key, s->dsl, w, nw);
    uint64_t h = set_hash(key, nk);
    if (g_set_key_epoch != g_set_epoch) { g_set_key_used = 0; g_set_key_epoch = g_set_epoch; }
    uint64_t tb2 = tick(); g_ns_set_hash += tb2 - tb1;
    int cacheable = nk && !g_tracing && !g_x_nosetc;
    int used_persist = 0;
    if (cacheable && persist_ok) {
        unsigned hit_p = setc_find(g_psetc, g_pset_keys, g_pset_gen, h, s->dsl, key, nk);
        if (hit_p < SETC) {
            g_set_hits++; set = g_psetc[hit_p].set; used_persist = 1; vk_persist_pool_mark_used();
        } else {
            set = vk_alloc_persist_set(s->dsl);
            if (set) {
                uint64_t pg_now = vk_persist_pool_gen();
                if (pg_now != g_pset_gen) {
                    g_pset_gen = pg_now; g_pset_key_used = 0;
                    if (used_pdrv) { persist_ok = 0; set = VK_NULL_HANDLE; }
                }
                if (set) {
                    g_set_new++;
                    for (uint32_t i = 0; i < nw; i++) w[i].dstSet = set;
                    vkUpdateDescriptorSets(V.dev, nw, w, 0, NULL);
                    if (nk <= SET_KEY_ARENA_WORDS - g_pset_key_used)
                        setc_put(g_psetc, g_pset_keys, &g_pset_key_used, g_pset_gen, h, s->dsl, set, key, nk, g_set_new);
                    else g_set_key_bypass++;
                    vk_persist_pool_mark_used();
                    used_persist = 1;
                    g_ns_set_new += tick() - tb2;
                }
            } else {
                persist_ok = 0;
            }
        }
    }
    if (!used_persist) {
        unsigned hit_k = cacheable ? setc_find(g_setc, g_set_keys, g_set_epoch, h, s->dsl, key, nk) : SETC;
        if (hit_k < SETC) { g_set_hits++; set = g_setc[hit_k].set; }
        else { set = vk_alloc_set(s->dsl); g_set_new++;
            for (uint32_t i = 0; i < nw; i++) w[i].dstSet = set;
            vkUpdateDescriptorSets(V.dev, nw, w, 0, NULL);
            if (cacheable && nk <= SET_KEY_ARENA_WORDS - g_set_key_used)
                setc_put(g_setc, g_set_keys, &g_set_key_used, g_set_epoch, h, s->dsl, set, key, nk, g_set_new);
            else if (cacheable) g_set_key_bypass++;
            g_ns_set_new += tick() - tb2; }
    }
    // verify: the same content (hash), integer-texel bindings and dynamic offsets as the memo gave. A lone difference in dofs alone can be a driver segment
    // copied again after its g_drvc entry was taken by another (the memo's copy is as good); anything repeated is a dependency the memo misses
    if (verify && (h != g_smemo[st][hit_bk][hit_way].h || g_num_um != vum || g_num_im != vim || memcmp(vd, dofs, sizeof *dofs * (size_t)s->ndyn))) { g_set_memo_bad++; static int n;
        if (n++ < 20) VKLOG("[RED] descriptor set memo: stage %d shader %016llx: a fresh set differs from the memo's (hash %016llx / %016llx, um %#llx / %#llx, im %#llx / %#llx, dynamic offsets %s)", st, (unsigned long long)s->key,
                            (unsigned long long)h, (unsigned long long)g_smemo[st][hit_bk][hit_way].h, (unsigned long long)g_num_um, (unsigned long long)vum, (unsigned long long)g_num_im, (unsigned long long)vim, memcmp(vd, dofs, sizeof *dofs * (size_t)s->ndyn) ? "differ" : "same"); }
    if (memo) {
        unsigned bk = memo_bucket_for(st, s);
        int slot = -1;
        for (int w_i = 0; w_i < MEMO_WAYS; w_i++) if (g_smemo[st][bk][w_i].s == s && g_smemo[st][bk][w_i].h == h) { slot = w_i; break; }
        if (slot < 0) for (int w_i = 0; w_i < MEMO_WAYS; w_i++) if (!g_smemo[st][bk][w_i].s) { slot = w_i; break; }
        if (slot < 0) slot = (int)(g_smemo_next[st][bk]++ & (MEMO_WAYS - 1));
        set_memo_t *m = &g_smemo[st][bk][slot];   // (set_memo_ok: at most MEMO_CB constant buffers)
        if (g_prof_on && m->s && m->s != s) {
            g_memo_last_evicted[st][bk] = m->s;
            __atomic_fetch_add(&g_set_memo_stats[st][4], 1, __ATOMIC_RELAXED);
        }
        m->s = s; m->epoch = g_set_epoch; m->pset_gen = g_pset_gen; m->vdrop = vdrop; m->dirty = dnow; m->pkg_rel = prel; m->vgen = vgen;
        m->bind = g_bind_gen[st]; m->ubo = g_ubo_gen[st]; m->ubd = g_ubd_gen; m->tex = gtex; m->samp = gsamp; m->ssbo_gen = g_ssbo_gen[st];
        m->pool = gpool; m->binst = g_draw_binst;
        m->h = h; m->um = g_num_um; m->im = g_num_im; m->set = set;
        g_smemo_last[st][bk] = (uint8_t)slot;
        m->persist = (uint8_t)(persist_ok && used_persist && set != VK_NULL_HANDLE);
        m->has_pkg = (uint8_t)has_pkg; m->has_sparse = (uint8_t)has_sparse; m->has_drv0 = (uint8_t)has_drv0; m->drv0_buf = drv0_buf;
        m->drv0_pos = 0xff; if (drv0_bi >= 0) for (int j = 0; j < nd; j++) if (dp[j].i == drv0_bi) m->drv0_pos = (uint8_t)j;
        m->img_w0_mask = img_w0_mask; m->img_stor_mask = img_stor_mask;
        m->nrefs = (uint8_t)nrefs; m->nimgs = (uint8_t)nimgs;
        if (nrefs) {
            memcpy(m->rkind, mrkind, (size_t)nrefs);
            memcpy(m->rslot, mrslot, sizeof *mrslot * (size_t)nrefs);
            memcpy(m->rval, mrval, sizeof *mrval * (size_t)nrefs);
            memcpy(m->rsseq, mrsseq, sizeof *mrsseq * (size_t)nrefs);
        }
        if (nimgs) memcpy(m->imgs, mimgs, sizeof *mimgs * (size_t)nimgs);
        memcpy(m->dofs, dofs, sizeof *dofs * (size_t)s->ndyn); m->ncb = (uint8_t)ncb; m->nsb = (uint8_t)nsb;
        if (ncb) { memcpy(m->ci, mci, (size_t)ncb); memcpy(m->cd, mcd, sizeof *mcd * (size_t)ncb); }
        for (int c = 0; c < ncb; c++) {
            int reg = s->b[mci[c]].reg;
            m->cgen[c] = (reg >= 0 && reg < 16) ? g_ubo_slot_gen[st][reg] : 0;
            m->cpos[c] = 0xff; for (int j = 0; j < nd; j++) if (dp[j].i == mci[c]) m->cpos[c] = (uint8_t)j;
        }
        if (nsb) { memcpy(m->si, msi, (size_t)nsb); memcpy(m->sd, msd, sizeof *msd * (size_t)nsb); }
        for (int k = 0; k < nsb; k++) {
            int reg = s->b[msi[k]].reg;
            m->sgen[k] = (reg >= 0 && reg < 16) ? g_ssbo_slot_gen[st][reg] : 0;
            m->spos[k] = 0xff; for (int j = 0; j < nd; j++) if (dp[j].i == msi[k]) m->spos[k] = (uint8_t)j;
        } }
    return set;
}

