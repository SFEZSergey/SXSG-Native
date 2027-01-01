// Multi-module loading (playing the role of Horizon's rtld): mapping, claiming thread slots, gate registration, cross-module relocation, take-over by name, segment permissions.
// The code area (original text and patch area) is set to read-only+execute as soon as it is copied in, and from then on the loader only writes data: on iOS these two blocks must be embedded as is as signed code segments.
#include "dm.h"
#include "dm_pacing.h"   // the frame-pacing policy
#include <TargetConditionals.h>
#include <fcntl.h>
#include <math.h>
#include <stdatomic.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <mach-o/getsect.h>
#include <mach-o/ldsyms.h>
#include "hle.h"

module_t g_mod[MAX_MOD];
int g_nmod;
// Stable module addresses live in g_mod; lookup order follows activation, including unload/reload.
static module_t *g_loaded[MAX_MOD]; static int g_nloaded;
static pthread_rwlock_t g_modules_mu = PTHREAD_RWLOCK_INITIALIZER;
pthread_key_t g_key18, g_keytls, g_keytlr, g_keygate;
enum { KEY_K18, KEY_KTLS, KEY_KTLR, KEY_KGATE, KEY_N };

uint64_t resolve_import(module_t *m, const char *name);
int hle_implements(const char *name);
void gate_register(uint64_t ret_addr, const char *kind, int arg, uint64_t orig);

static pthread_key_t key_value(unsigned i) {
    switch (i) {
    case KEY_K18: return g_key18; case KEY_KTLS: return g_keytls; case KEY_KTLR: return g_keytlr;
    default: return g_keygate;
    }
}
#if defined(__APPLE__)
static void create_keys(void) {
    if (pthread_key_create(&g_key18, NULL) || pthread_key_create(&g_keytls, NULL) ||
        pthread_key_create(&g_keytlr, NULL) || pthread_key_create(&g_keygate, NULL)) die("cannot create the host key");
    LOG("key numbers K18=%lu KTLS=%lu KTLR=%lu KGATE=%lu", g_key18, g_keytls, g_keytlr, g_keygate);
}

// K slot check: the pthread TSD layout is fixed, slot = tpidrro_el0 + 8*key
static void tsd_check(void) {
    pthread_setspecific(g_key18, (void *)0x1234);
    uint64_t base; __asm__ volatile("mrs %0, tpidrro_el0" : "=r"(base));
    uint64_t off = *(uint64_t *)(g_mod[0].base + g_mod[0].key_page_off + g_mod[0].key_idx[KEY_K18] * 8);
    if (((uint64_t *)(base & ~7ull))[off / 8] != 0x1234) die("TSD layout mismatch");
    pthread_setspecific(g_key18, 0);
}
#else
// Android: bionic owns tpidr_el0 (its TLS) and 64-bit tasks read 0 from tpidrro_el0. Each thread that runs guest code gets a block of slots whose address
// sits in bionic's TLS_SLOT_APP (tpidr_el0[2], reserved for app use); the "keys" are indices 1..4 into it (0 stays unused: the loader takes a 0 key page
// entry as a missing key), and the rewriter (DM_TARGET=android) reads a slot as tpidr_el0[2] + key page entry. The block is freed when the thread exits.
#define TLS_SLOT_APP 2
#define TSD_SLOTS 8
static pthread_key_t g_tsd_free;
static uint64_t **tp_now(void) { uint64_t **tp; __asm__ volatile("mrs %0, tpidr_el0" : "=r"(tp)); return tp; }
static void tsd_block_free(void *b) { uint64_t **tp = tp_now(); if (tp[TLS_SLOT_APP] == b) tp[TLS_SLOT_APP] = NULL; free(b); }
static uint64_t *tsd_block(void) {
    uint64_t **tp = tp_now(), *b = tp[TLS_SLOT_APP];
    if (!b) {
        if (!(b = calloc(TSD_SLOTS, sizeof *b))) die("guest thread slot block allocation failed");
        tp[TLS_SLOT_APP] = b; pthread_setspecific(g_tsd_free, b);
    }
    return b;
}
void dm_tsd_set(pthread_key_t k, const void *v) { tsd_block()[k] = (uint64_t)(uintptr_t)v; }
void *dm_tsd_get(pthread_key_t k) { return (void *)(uintptr_t)tsd_block()[k]; }
static void create_keys(void) {
    if (pthread_key_create(&g_tsd_free, tsd_block_free)) die("cannot create the slot block key");
    uint64_t **tp = tp_now();
    if (tp[TLS_SLOT_APP]) die("bionic's TLS_SLOT_APP is already in use on this thread (%p): the guest thread slots cannot live there", (void *)tp[TLS_SLOT_APP]);
    g_key18 = 1; g_keytls = 2; g_keytlr = 3; g_keygate = 4;
    LOG("guest thread slots in TLS_SLOT_APP blocks: K18=%lu KTLS=%lu KTLR=%lu KGATE=%lu", (unsigned long)g_key18, (unsigned long)g_keytls, (unsigned long)g_keytlr, (unsigned long)g_keygate);
}
// K slot check: the slot the rewritten code reads (tpidr_el0[2] + the key page entry) is the one dm_tsd_set wrote
static void tsd_check(void) {
    dm_tsd_set(g_key18, (void *)0x1234);
    uint64_t off = *(uint64_t *)(g_mod[0].base + g_mod[0].key_page_off + g_mod[0].key_idx[KEY_K18] * 8);
    if (*(uint64_t *)((uint8_t *)tp_now()[TLS_SLOT_APP] + off) != 0x1234) die("guest thread slot layout mismatch");
    dm_tsd_set(g_key18, 0);
}
#endif

static void build_symhash(module_t *m);
static void parse_dynamic(module_t *m) {
    uint32_t mod0 = *(uint32_t *)(m->base + 4);
    if (memcmp(m->base + mod0, "MOD0", 4)) die("%s: no MOD0", m->name);
    m->dyn = (const Elf64_Dyn *)(m->base + mod0 + *(int32_t *)(m->base + mod0 + 4));
    for (const Elf64_Dyn *d = m->dyn; d->d_tag; d++) switch (d->d_tag) {
        case DT_SYMTAB: m->symtab = (const Elf64_Sym *)(m->base + d->d_un.d_ptr); break;
        case DT_STRTAB: m->strtab = (const char *)(m->base + d->d_un.d_ptr); break;
        case DT_INIT: m->init = d->d_un.d_ptr; break;
        case DT_FINI: m->fini = d->d_un.d_ptr; break;
        case DT_INIT_ARRAY: m->init_array = d->d_un.d_ptr; break;
        case DT_INIT_ARRAYSZ: m->init_arraysz = d->d_un.d_val; break;
    }
    m->nsym = (unsigned)(((const uint8_t *)m->strtab - (const uint8_t *)m->symtab) / sizeof(Elf64_Sym));
    build_symhash(m);
}

static void *module_sym_linear(module_t *m, const char *name) {
    for (unsigned i = 1; i < m->nsym; i++) {
        const Elf64_Sym *s = &m->symtab[i];
        if (s->st_shndx && !strcmp(m->strtab + s->st_name, name)) return m->base + s->st_value;
    }
    return NULL;
}
// Symbol name hash table: inserted in ascending index order, not overwritten if the same name is already there ⇒ lookup results are identical, entry by entry, to a linear scan (the first defined symbol with that name).
// Of the 91–99 ms of ① host loading, relocation + forced take-over took 77–86 ms, mainly because every by-name relocation scanned the symbol tables of two modules linearly
static uint32_t sym_hash(const char *s) { uint32_t h = 2166136261u; while (*s) h = (h ^ (uint8_t)*s++) * 16777619u; return h; }
static void build_symhash(module_t *m) {
    unsigned cap = 16; while (cap < m->nsym * 2) cap <<= 1;
    m->symh = calloc(cap, sizeof *m->symh); m->symh_mask = cap - 1;
    for (unsigned i = 1; i < m->nsym; i++) {
        const Elf64_Sym *s = &m->symtab[i]; if (!s->st_shndx) continue;
        const char *nm = m->strtab + s->st_name;
        for (unsigned j = sym_hash(nm) & m->symh_mask;; j = (j + 1) & m->symh_mask) {
            if (!m->symh[j]) { m->symh[j] = i; break; }
            if (!strcmp(m->strtab + m->symtab[m->symh[j]].st_name, nm)) break;   // The same name already exists with a smaller index: keep that one
        }
    }
}
static unsigned long g_symchk_n, g_symchk_bad;
void *module_sym(module_t *m, const char *name) {
    unsigned long nq; (void)nq;
    if (!m->symh) return module_sym_linear(m, name);
    void *r = NULL;
    for (unsigned j = sym_hash(name) & m->symh_mask; m->symh[j]; j = (j + 1) & m->symh_mask) {
        const Elf64_Sym *s = &m->symtab[m->symh[j]];
        if (!strcmp(m->strtab + s->st_name, name)) { r = m->base + s->st_value; break; }
    }
    static int chk = -1; if (chk < 0) chk = getenv("DM_SYMCHECK") != NULL;
    if (chk) { void *l = module_sym_linear(m, name); g_symchk_n++; nq = g_symchk_n;
               if (l != r) { g_symchk_bad++; LOG("[RED] DM_SYMCHECK: %s in %s hash %p ≠ linear %p", name, m->name, r, l); } }
    return r;
}
static void *loaded_sym(const char *name) {   // caller holds g_modules_mu, or is doing startup relocation before guest threads run
    for (int i = 0; i < g_nloaded; i++) { void *p = module_sym(g_loaded[i], name); if (p) return p; }
    return NULL;
}
void *guest_sym(const char *name) {
    pthread_rwlock_rdlock(&g_modules_mu); void *p = loaded_sym(name); pthread_rwlock_unlock(&g_modules_mu);
    return p;
}
// For modules with the patch area before the base (patch_off < 0) addresses in the patch area count too, as for modules whose patch area follows the image (crash reports, the GC pause's "in guest code" test)
module_t *module_of(const void *p) {
    for (int i = 0; i < g_nmod; i++) {
        const uint8_t *b = g_mod[i].base;
        if ((const uint8_t *)p >= b && (const uint8_t *)p < b + g_mod[i].size) return &g_mod[i];
        if (g_mod[i].patch_off < 0 && (const uint8_t *)p >= b + g_mod[i].patch_off && (const uint8_t *)p < b + g_mod[i].patch_off + g_mod[i].patch_len) return &g_mod[i];
    }
    return NULL;
}

// Whether main imports a symbol whose name starts with prefix (an undefined dynamic symbol: one main calls but another module defines), for behaviour that follows what the game uses
int dm_main_imports(const char *prefix) {
    size_t n = strlen(prefix);
    for (int i = 0; i < g_nmod; i++) if (!strcmp(g_mod[i].name, "main")) {
        module_t *m = &g_mod[i];
        for (unsigned k = 1; k < m->nsym; k++) if (!m->symtab[k].st_shndx && !strncmp(m->strtab + m->symtab[k].st_name, prefix, n)) return 1;
    }
    return 0;
}

// SDK major version, from the version string the SDK's libraries keep in the sdk module's read-only data ("NintendoSDK_nnSdk-10_4_0"; SDK 12 spells it NintendoSdk_).
// Behaviour that follows the SDK version is decided by it (the NVN API version, the shared-font layout), not by the game profile. 0 = no sdk module or no version string
int dm_sdk_major(void) {
    static int major = -1;
    if (major >= 0) return major;
    major = 0;
    for (int i = 0; i < g_nmod; i++) if (!strcmp(g_mod[i].name, "sdk")) {
        const char *b = (const char *)g_mod[i].base + g_mod[i].ro_off, *e = (const char *)g_mod[i].base + g_mod[i].key_page_off;   // read-only data, data and bss
        for (const char *p = b; (p = memmem(p, (size_t)(e - p), "_nnSdk-", 7)); p += 7)
            if (p - b >= 11 && !strncasecmp(p - 11, "NintendoSDK", 11) && p[7] >= '0' && p[7] <= '9') {
                major = atoi(p + 7); LOG("sdk: NintendoSDK nnSdk-%.12s (major %d)", p + 7, major); break; }
    }
    if (!major) LOG("[RED] sdk: no SDK version string in the sdk module; SDK-dependent behaviour takes the newer SDKs' side");
    return major;
}

// Cross-module symbol resolution: first look for a definition in the loaded modules, and only if not found hand over to HLE / stubs
static uint64_t resolve_sym(module_t *m, const char *name) {
    void *p = loaded_sym(name); if (p) return (uint64_t)p;
    return resolve_import(m, name);
}

// Forced take-over table (hle.h HLE_FORCE, the __DATA,swforce section): a hit overrides the definition inside the module
static const hle_force_ent *g_force; static unsigned g_nforce; static unsigned *g_force_hits;
static void force_init(void) {
    unsigned long sz; g_force = (const hle_force_ent *)getsectiondata(&_mh_execute_header, "__DATA", "swforce", &sz);
    g_nforce = g_force ? (unsigned)(sz / sizeof *g_force) : 0;
    g_force_hits = calloc(g_nforce + 1, sizeof *g_force_hits);
    for (unsigned i = 0; i < g_nforce; i++)
        for (unsigned j = i + 1; j < g_nforce; j++)
            if (!strcmp(g_force[i].name, g_force[j].name)) die("duplicate entry in the forced takeover list: %s", g_force[i].name);
}
static void *force_lookup(const char *name) {
    for (unsigned i = 0; i < g_nforce; i++)
        if (!strcmp(g_force[i].name, name)) {
            if (!g_force_hits[i]++ && g_flag.imports) LOG("force %s  (%s)", name, g_force[i].why);
            void *hlecount_wrap(const char *, const char *, void *); return hlecount_wrap("FORCE", name, g_force[i].fn);   // A counting stub when DM_HLECOUNT is set
        }
    return NULL;
}
// Generic host: the list serves several games, so entries a game does not reference are only noted; with DM_FORCE_STRICT=1 it still fails loudly (for checking a mistyped list)
static void force_check(void) {
    unsigned unused = 0; int strict = getenv("DM_FORCE_STRICT") != NULL;
    for (unsigned i = 0; i < g_nforce; i++)
        if (!g_force_hits[i]) { if (strict || g_flag.imports) LOG("forced takeover entry with no reference at all: %s", g_force[i].name); unused++; }
    if (unused && strict) die("forced takeover list is wrong");
    LOG("force: %u entries hit, %u not referenced by this game", g_nforce - unused, unused);
}

// Read the rewriter table header (segment boundaries, slot numbers); any row beyond the header means an old-format build output (code modified at load time), which is rejected
static void read_layout(module_t *m, const char *dir) {
    char path[1024]; snprintf(path, sizeof path, "%s/%s.fixups.tsv", dir, m->name);
    FILE *f = fopen(path, "r");
    if (!f) die("open %s", path);
    static const char *kn[KEY_N] = {"K18", "KTLS", "KTLR", "KGATE"};
    char line[256], key[32], target[16] = "apple"; unsigned long v; unsigned seen = 0;   // an output without TARGET predates the Android port: Apple
    while (fgets(line, sizeof line, f)) {
        if (!strncmp(line, "# TARGET", 8)) { sscanf(line + 8, "%15s", target); continue; }
        if (sscanf(line, "# %31s %lx", key, &v) != 2) die("%s: the output comes from an old rewriter; rewrite the modules again with dm/tools/patch_nso.py", path);
        if (!strcmp(key, "PATCH_OFF")) m->patch_off = strtoll(line + 2 + strlen(key), NULL, 16);   // may be negative (patch area before the base)
        else if (!strcmp(key, "IMAGE_SIZE")) m->image_size = v;
        else if (!strcmp(key, "FILE_IMAGE_LEN")) m->file_image_len = v;
        else if (!strcmp(key, "KEY_PAGE_OFF")) m->key_page_off = v;
        else if (!strcmp(key, "KEY_PAGE_SIZE")) m->key_page_size = v;
        else if (!strcmp(key, "TEXT_END")) m->text_end = v;
        else if (!strcmp(key, "RO_OFF")) m->ro_off = v;
        else if (!strcmp(key, "DATA_OFF")) m->data_off = v;
        else if (!strcmp(key, "FPS_STATE_OFF")) m->fps_state_off = v;
        else if (!strcmp(key, "BUILD_ID")) sscanf(line, "# %*s %32s", m->build_id);
        else for (int k = 0; k < KEY_N; k++) {
            size_t n = strlen(kn[k]);
            if (!strncmp(key, "KEY_", 4) && !strncmp(key + 4, kn[k], n) && !strcmp(key + 4 + n, "_IDX")) {
                m->key_idx[k] = (unsigned)strtoul(strrchr(line, '\t') + 1, 0, 10); seen |= 1u << k;
            }
        }
    }
    fclose(f);
#if defined(__APPLE__)
    static const char *const want = "apple";
#else
    static const char *const want = "android";
#endif
    if (strcmp(target, want)) die("%s: the module was rewritten for %s, this host runs on %s: rewrite it with DM_TARGET=%s dm/tools/patch_nso.py", path, target, want, want);
    if (!m->patch_off || m->key_page_off % 0x4000 || m->key_page_size != 0x4000 || seen != (1u << KEY_N) - 1)
        die("%s: the output comes from an old rewriter; rewrite the modules again with dm/tools/patch_nso.py", path);
    if (m->patch_off < 0 && (!m->image_size || !m->file_image_len || m->file_image_len % 0x4000 || m->patch_off % 0x4000 || m->key_page_off + m->key_page_size > m->image_size))
        die("%s: patch area before the base, but IMAGE_SIZE / FILE_IMAGE_LEN missing or wrong", path);
}

// Frame step state (the page after the key page, read-write; layout in patch_nso.py FRAME_STEP): the rewriter's stubs step the game by the host's whole vsyncs capped at this
// target, 0 = the game's own interval logic. The profile's fps_target, overridden by DM_FPS_TARGET (0, 30 or 60); the graphics layer decides the steps and paces presents
// (hle_nvn.c fstep_tick)
uint8_t *dm_fps_state;
static const char *g_fps_mod;   // the module holding the state page (for the log)
static void install_fps_state(module_t *m) {
    if (m->fps_state_off + 0x40 > m->size || m->fps_state_off < m->key_page_off + m->key_page_size) die("%s: frame step state page out of range", m->name);
    dm_fps_state = m->base + m->fps_state_off; g_fps_mod = m->name;
}
// The settings in the state page, written when the game starts (main.c, after host loading): on iOS the loading runs at app launch, before the launcher has set DM_FPS_TARGET and
// DM_RENDER_SCALE (Launcher.swift), and nothing reads the page before the game runs
void dm_fps_state_apply(void) {
    dm_pacing_log();   // every game's pacing policy, in one line (dm_pacing.c); main.c calls this once the switches are set
    if (!dm_fps_state) return;
    const char *src; int t = dm_pacing_target(&src);   // dm_pacing.c
    float f = (float)t; memcpy(dm_fps_state, &f, sizeof f);
    // Render scale of the 3D views (the stubs at Tears of the Kingdom's main+0xd5cc0, Breath of the Wild's main+0x1266880): 1.0 keeps the game's own size and dynamic resolution;
    // another factor fixes the size at that fraction (DM_RENDER_SCALE, 0.5 to 1.0). Independent of the frame step: written at target 0 too
    const char *rs = getenv("DM_RENDER_SCALE"); float sc = 1.0f;
    if (rs) { char *end; sc = strtof(rs, &end); if (end == rs || *end || !(sc >= 0.5f && sc <= 1.0f)) { LOG("[RED] DM_RENDER_SCALE=%s: must be 0.5 to 1.0; keeping the game's size", rs); sc = 1.0f; } else LOG("%s: 3D views rendered at %.2f of the game's size (DM_RENDER_SCALE)", g_fps_mod, sc); }
    memcpy(dm_fps_state + 0x10, &sc, sizeof sc);
    char cap[32]; snprintf(cap, sizeof cap, ", capped at %d fps", t);
    LOG("%s: frame step %s%s (%s)", g_fps_mod, !t ? "as the game sets it" : "in whole vsyncs decided by the host", t ? cap : "", src);
}
static void install_key_page(module_t *m) {
    if (m->key_page_off + m->key_page_size > m->size) die("%s: key page out of range", m->name);
    uint64_t *page = (uint64_t *)(m->base + m->key_page_off);
    memset(page, 0, m->key_page_size);
    for (unsigned i = 0; i < KEY_N; i++) page[m->key_idx[i]] = (uint64_t)key_value(i) * 8;
    for (int k = 0; k < KEY_N; k++) if (!page[m->key_idx[k]]) die("%s: key page entry %d is 0 (host key not created) -- the game would read TSD slot 0", m->name, k);
    if (mprotect(m->base + m->key_page_off, m->key_page_size, PROT_READ)) die("%s key page mprotect", m->name);
    if (m->fps_state_off) install_fps_state(m);
}

static void register_gates(module_t *m, const char *dir) {
    char path[1024], line[256]; snprintf(path, sizeof path, "%s/%s.gates.tsv", dir, m->name);
    FILE *f = fopen(path, "r");
    int ng = 0;
    if (f) {
        unsigned long ret, orig; char kind[16]; int arg;
        while (fgets(line, sizeof line, f))
            if (sscanf(line, "%lx %15s %d %lx", &ret, kind, &arg, &orig) == 4) { gate_register((uint64_t)m->base + ret, kind, arg, orig); ng++; }
        fclose(f);
    }
    LOG("%s: gates %d patch_off %#llx keys %lu/%lu/%lu/%lu", m->name, ng, m->patch_off, g_key18, g_keytls, g_keytlr, g_keygate);
}

// DT_RELR (from SDK 20; all three modules of The Legend of Zelda: Breath of the Wild 1.9.0 have it): a compact table of relative relocations with the addend in the slot (*slot += base).
// Each 8-byte entry: even = a new start offset (relocate it, the pointer moves to the next slot); odd = a bitmap whose bits 1-63 stand for the 63 slots after the pointer, which then moves on by 63 slots.
// Without it main's GOT and vtables hold module offsets (main's RELA keeps only symbol relocations)
static unsigned relr_apply(module_t *m, uint64_t relr, uint64_t relrsz, uint64_t delta) {
    const uint64_t *e = (const uint64_t *)(m->base + relr); uint64_t *where = NULL; unsigned n = 0;
    for (uint64_t i = 0; i < relrsz / 8; i++) {
        uint64_t v = e[i];
        if (!(v & 1)) { where = (uint64_t *)(m->base + v); *where++ += delta; n++; continue; }
        if (!where) die("%s: DT_RELR bitmap entry with no start before it", m->name);
        for (unsigned b = 0; (v >>= 1); b++) if (v & 1) { where[b] += delta; n++; }
        where += 63;
    }
    return n;
}

// The address a symbol relocation of module m binds to, as Horizon's rtld would with the modules loaded now (forced take-over, then the loaded modules in load order, then HLE / stub).
// *other: the module's own definition was taken over by an earlier module's; *weak0: an undefined weak symbol nothing defines, bound to 0
static uint64_t bind_sym(module_t *m, const Elf64_Sym *s, int *other, int *weak0) {
    uint64_t v = (uint64_t)force_lookup(m->strtab + s->st_name);
    *other = *weak0 = 0;
    // Symbols the module defines itself are also looked up globally in load order (the ELF default; Horizon's rtld does the same): the definition of an earlier-loaded module overrides a later one; only local / non-default visibility binds to itself.
    // Engage's main defines its own operator new / delete (Unity's memory manager) and sdk has a copy too (forwarding to malloc / free): previously sdk bound its own delete,
    // so blocks from main's new were freed by sdk's libc++ string code into the SDK heap, and CentralHeap::Free reported NotNMallocPtr
    if (!v && s->st_shndx) {
        uint64_t self = (uint64_t)m->base + s->st_value;
        v = ELF64_ST_BIND(s->st_info) == STB_LOCAL || ELF64_ST_VISIBILITY(s->st_other) != STV_DEFAULT ? self : resolve_sym(m, m->strtab + s->st_name);
        if (!v) v = self;
        *other = v != self;
    }
    // An undefined weak symbol that no module defines and the host does not implement is 0, as Horizon's rtld binds it: the code tests its address before calling it.
    // Octopath Traveler 0's main imports the thread_local init function _ZTHN13LowLevelTasks5FTask10ActiveTaskE weakly; a named stub made it look defined and the game called it
    const char *nm = m->strtab + s->st_name;
    *weak0 = !v && !s->st_shndx && ELF64_ST_BIND(s->st_info) == STB_WEAK && !loaded_sym(nm) && !hle_implements(nm);
    if (!v && !*weak0) v = resolve_sym(m, nm);
    return v;
}

typedef struct { const Elf64_Rela *tab[2]; uint64_t n[2]; uint64_t relr, relrsz; } relocs_t;
static relocs_t relocs_of(const module_t *m) {
    uint64_t rela = 0, relasz = 0, jmprel = 0, pltsz = 0; relocs_t r = {0};
    for (const Elf64_Dyn *d = m->dyn; d->d_tag; d++) switch (d->d_tag) {
        case DT_RELA: rela = d->d_un.d_ptr; break;
        case DT_RELASZ: relasz = d->d_un.d_val; break;
        case DT_JMPREL: jmprel = d->d_un.d_ptr; break;
        case DT_PLTRELSZ: pltsz = d->d_un.d_val; break;
        case DT_RELR: r.relr = d->d_un.d_ptr; break;
        case DT_RELRSZ: r.relrsz = d->d_un.d_val; break;
    }
    r.tab[0] = (const Elf64_Rela *)(m->base + rela); r.tab[1] = (const Elf64_Rela *)(m->base + jmprel);
    r.n[0] = relasz / sizeof(Elf64_Rela); r.n[1] = pltsz / sizeof(Elf64_Rela);
    return r;
}

static void relocate(module_t *m) {
    relocs_t rl = relocs_of(m);
    int cnt[3] = {0}, nint = 0, nweak0 = 0;
    unsigned nrelr = rl.relr ? relr_apply(m, rl.relr, rl.relrsz, (uint64_t)m->base) : 0;
    for (int t = 0; t < 2; t++)
        for (uint64_t i = 0; i < rl.n[t]; i++) {
            const Elf64_Rela *r = &rl.tab[t][i];
            uint64_t *where = (uint64_t *)(m->base + r->r_offset);
            unsigned type = ELF64_R_TYPE(r->r_info), si = ELF64_R_SYM(r->r_info);
            if (type == R_AARCH64_RELATIVE) { *where = (uint64_t)m->base + r->r_addend; cnt[0]++; continue; }
            const Elf64_Sym *s = &m->symtab[si]; int other, weak0;
            uint64_t v = bind_sym(m, s, &other, &weak0);
            if (other && nint++ < 8) LOG("%s: %s bound to an earlier module's definition (%s)", m->name, m->strtab + s->st_name, module_of((void *)v) ? module_of((void *)v)->name : "?");
            if (weak0 && nweak0++ < 8) LOG("%s: undefined weak %s bound to 0", m->name, m->strtab + s->st_name);
            if (type == R_AARCH64_JUMP_SLOT) { *where = v; cnt[2]++; }
            else { *where = v + r->r_addend; cnt[1]++; }       // ABS64 / GLOB_DAT
        }
    if (!m->nro || m->loads <= 1)
        LOG("%s: reloc relative=%d relr=%u abs/glob=%d jump=%d%s", m->name, cnt[0], nrelr, cnt[1], cnt[2], nint ? " (some bound to an earlier module's definition)" : "");
    if (nint > 8) LOG("%s: %d bound to an earlier module's definition in all", m->name, nint);
}

// ---- NRO modules (nn::ro, hle_ro.c) ----
// A game may load modules at run time: nn::ro::LoadModule hands over an NRO image it read from its files (Super Smash Bros. Ultimate: the fighters' code, 98 NROs in data.arc, whose
// exports main imports: 1,045 lua2cpp::create_agent_* functions). iOS runs no code loaded at run time, so the NROs are rewritten offline like the other modules (dm/tools/nro_collect.py,
// patch_nso.py) and listed in <patched dir>/nro.tsv with their SHA-256. All are mapped at start (code read-only + execute from then on); none takes part in symbol lookups until the game
// loads it. A load restores the NRO's data and bss as rewritten (after the first), relocates it against the modules loaded then, in load order (Horizon's rtld does the same), and binds the
// symbol relocations of the modules loaded before it that it defines and nothing loaded defined (Horizon: BindVariables, and functions bound lazily at their first call): main's lua2cpp
// imports are stubs until then. Only data is written, so the same works with code embedded in the iOS executable. An unload binds every relocation that pointed into the NRO again
static void map_image(module_t *m, const char *dir);
static uint8_t g_refused[16][32]; static int g_nrefused;   // NROs the pack refused (online SDKs, nro.tsv rows named "refused")
int nro_refused(const uint8_t sha256[32]) {
    for (int i = 0; i < g_nrefused && i < 16; i++) if (!memcmp(g_refused[i], sha256, 32)) return 1;
    return 0;
}
static void preload_nros(const char *dir) {
    char path[1024], line[512]; snprintf(path, sizeof path, "%s/nro.tsv", dir);
    const char *off = getenv("DM_NRO");
    if (off && !atoi(off)) { LOG("NRO: loading off (DM_NRO=0): every LoadModule fails"); return; }
    FILE *f = fopen(path, "r");
    if (!f) return;
    int n0 = g_nmod; size_t data = 0;
    while (fgets(line, sizeof line, f)) {
        if (line[0] == '#' || line[0] == '\n') continue;
        char name[16], hex[65]; unsigned size;
        if (sscanf(line, "%15s %64s %u", name, hex, &size) != 3 || strlen(hex) != 64) die("%s: bad row %s", path, line);
        if (!strcmp(name, "refused")) {   // an online SDK the pack left out (dm/tools/nro_collect.py ONLINE_SDKS): LoadModule refuses its hash
            if (g_nrefused < (int)(sizeof g_refused / sizeof *g_refused)) for (int k = 0; k < 32; k++) sscanf(hex + 2 * k, "%2hhx", &g_refused[g_nrefused][k]);
            g_nrefused++; continue;
        }
        if (g_nmod >= MAX_MOD) die("%s: more NROs than module slots (MAX_MOD %d)", path, MAX_MOD);
        module_t *m = &g_mod[g_nmod];
        strlcpy(m->name, name, sizeof m->name); m->nro = 1; m->nro_size = size;
        for (int k = 0; k < 32; k++) sscanf(hex + 2 * k, "%2hhx", &m->sha256[k]);
        read_layout(m, dir); map_image(m, dir); parse_dynamic(m); register_gates(m, dir);
        m->pristine_len = m->key_page_off - m->data_off;
        if (!(m->pristine = malloc(m->pristine_len))) die("%s: pristine data copy", m->name);
        memcpy(m->pristine, m->base + m->data_off, m->pristine_len); data += m->pristine_len;
        g_nmod++;
    }
    fclose(f);
    LOG("NRO: %d modules mapped (%s), loaded when the game asks; data and bss kept as rewritten %.1f MB", g_nmod - n0, path, data / 1048576.0);
}

module_t *nro_find(const uint8_t sha256[32]) {
    for (int i = 0; i < g_nmod; i++) if (g_mod[i].nro && !memcmp(g_mod[i].sha256, sha256, 32)) return &g_mod[i];
    return NULL;
}

// Bind the symbol relocations of module k again: those whose symbol nm defines (load) or whose slot points into nm (unload). Returns how many changed
static unsigned rebind(module_t *k, module_t *nm, int load) {
    relocs_t rl = relocs_of(k); unsigned n = 0;
    uint64_t lo = (uint64_t)nm->base, hi = lo + nm->size;
    for (int t = 0; t < 2; t++)
        for (uint64_t i = 0; i < rl.n[t]; i++) {
            const Elf64_Rela *r = &rl.tab[t][i];
            unsigned type = ELF64_R_TYPE(r->r_info);
            if (type == R_AARCH64_RELATIVE) continue;
            const Elf64_Sym *s = &k->symtab[ELF64_R_SYM(r->r_info)];
            uint64_t *where = (uint64_t *)(k->base + r->r_offset), add = type == R_AARCH64_JUMP_SLOT ? 0 : (uint64_t)r->r_addend, cur = *where - add;
            if (load ? s->st_shndx || !module_sym(nm, k->strtab + s->st_name) : !(cur >= lo && cur < hi)) continue;
            int other, weak0; uint64_t v = bind_sym(k, s, &other, &weak0);
            if (v != cur) { *where = v + add; n++; }
        }
    return n;
}

void nro_load(module_t *m) {
    pthread_rwlock_wrlock(&g_modules_mu);
    if (m->loads) memcpy(m->base + m->data_off, m->pristine, m->pristine_len);
    m->loads++; m->loaded = 1; g_loaded[g_nloaded++] = m;
    relocate(m);
    unsigned n = 0;
    for (int i = 0; i < g_nmod; i++) if (g_mod[i].loaded && &g_mod[i] != m) n += rebind(&g_mod[i], m, 1);
    pthread_rwlock_unlock(&g_modules_mu);
    LOG("NRO %s loaded (load %u, base %p): %u imports of the modules loaded before bound to it", m->name, m->loads, m->base, n);
}

void nro_unload(module_t *m) {
    pthread_rwlock_wrlock(&g_modules_mu);
    m->loaded = 0;
    for (int i = 0; i < g_nloaded; i++) if (g_loaded[i] == m) { memmove(g_loaded + i, g_loaded + i + 1, (size_t)(--g_nloaded - i) * sizeof *g_loaded); break; }
    unsigned n = 0;
    for (int i = 0; i < g_nmod; i++) if (g_mod[i].loaded) n += rebind(&g_mod[i], m, 0);
    pthread_rwlock_unlock(&g_modules_mu);
    LOG("NRO %s unloaded: %u imports that pointed into it bound again", m->name, n);
}

// DM_LOADHASH=1 (diagnostics): after loading, output an address-independent sha256 per module, to prove that the load results of "early start / no early start" are byte-identical.
// Module base addresses and host ASLR differ every run, and only the values of the relocation slots change with them: copy the image and, using the same relocation table, replace every slot with an address-independent token --
// RELATIVE → (0, addend); symbol target falls in some module → (1 + module number, offset within the module); otherwise (host forced take-over / host symbol) → (name FNV, addend); all other bytes as is.
#include <CommonCrypto/CommonDigest.h>
void loader_hash_log(void) {
    if (!getenv("DM_LOADHASH")) return;
    for (int k = 0; k < g_nmod; k++) {
        module_t *m = &g_mod[k];
        uint8_t *cp = malloc(m->size); memcpy(cp, m->base, m->size);
        uint64_t rela = 0, relasz = 0, jmprel = 0, pltsz = 0, relr = 0, relrsz = 0;
        for (const Elf64_Dyn *d = m->dyn; d->d_tag; d++) switch (d->d_tag) {
            case DT_RELA: rela = d->d_un.d_ptr; break; case DT_RELASZ: relasz = d->d_un.d_val; break;
            case DT_JMPREL: jmprel = d->d_un.d_ptr; break; case DT_PLTRELSZ: pltsz = d->d_un.d_val; break;
            case DT_RELR: relr = d->d_un.d_ptr; break; case DT_RELRSZ: relrsz = d->d_un.d_val; break;
        }
        // DT_RELR slots: subtracting the base makes them address-independent (done on the copy, reusing relr_apply's walk)
        if (relr) { uint8_t *b = m->base; m->base = cp; relr_apply(m, relr, relrsz, -(uint64_t)b); m->base = b; }
        const Elf64_Rela *tabs[2] = {(const Elf64_Rela *)(m->base + rela), (const Elf64_Rela *)(m->base + jmprel)};
        uint64_t sizes[2] = {relasz, pltsz}; unsigned nslot = 0;
        for (int t = 0; t < 2; t++)
            for (uint64_t i = 0; i < sizes[t] / sizeof(Elf64_Rela); i++) {
                const Elf64_Rela *r = &tabs[t][i]; uint64_t tok[1] = {0};
                if (ELF64_R_TYPE(r->r_info) != R_AARCH64_RELATIVE) {
                    uint64_t v = *(const uint64_t *)(m->base + r->r_offset); int hit = 0;
                    for (int j = 0; j < g_nmod; j++) if (v >= (uint64_t)g_mod[j].base && v < (uint64_t)g_mod[j].base + g_mod[j].size) { tok[0] = 1 + j; hit = 1; break; }
                    if (!hit) { const char *nm = m->strtab + m->symtab[ELF64_R_SYM(r->r_info)].st_name; uint64_t h = 0xcbf29ce484222325ull;
                                for (; *nm; nm++) h = (h ^ (uint8_t)*nm) * 0x100000001b3ull; tok[0] = h | 1ull << 63; }
                }
                memcpy(cp + r->r_offset, &tok[0], 8);                // The 8 slot bytes are replaced by the token head; the token tail is appended below in slot order
                nslot++;
            }
        CC_SHA256_CTX c; CC_SHA256_Init(&c); CC_SHA256_Update(&c, cp, (CC_LONG)m->size);
        for (int t = 0; t < 2; t++)                                // Token tails (addend / offset) are appended in slot order, and together with the slot head uniquely determine the slot value
            for (uint64_t i = 0; i < sizes[t] / sizeof(Elf64_Rela); i++) {
                const Elf64_Rela *r = &tabs[t][i]; uint64_t tail = (uint64_t)r->r_addend;
                if (ELF64_R_TYPE(r->r_info) != R_AARCH64_RELATIVE) {
                    uint64_t v = *(const uint64_t *)(m->base + r->r_offset);
                    for (int j = 0; j < g_nmod; j++) if (v >= (uint64_t)g_mod[j].base && v < (uint64_t)g_mod[j].base + g_mod[j].size) { tail = v - (uint64_t)g_mod[j].base; break; }
                }
                CC_SHA256_Update(&c, &tail, 8);
            }
        uint8_t d[32]; CC_SHA256_Final(d, &c); free(cp);
        char hx[65]; for (int i = 0; i < 32; i++) sprintf(hx + 2 * i, "%02x", d[i]);
        LOG("DM_LOADHASH %s size %#zx relocation slots %u sha256 %s", m->name, m->size, nslot, hx);
    }
}

#if TARGET_OS_IPHONE
// iOS does not allow code loaded at run time to execute, and Apple allows an executable only one segment with execute permission (ITMS-90999): the image is compiled into this executable by dm/ios/tools/gen_embed.py --
// the two code blocks (original text, patch area) are sections in __TEXT, and W (the rest of ro + data + bss) is a separate RW segment. The three blocks are not adjacent in the file; here one contiguous address range is reserved,
// and they are vm_remap'ed back at their original relative positions: code pages with copy=FALSE (sharing the same signed pages with __TEXT, r-x), W with copy=TRUE (copy-on-write, paged only when used).
// The run-time layout is byte-identical to the original image. Remapping signed pages to a new address and then executing them on iOS is exactly what libffi's trampoline table (FFI_EXEC_TRAMPOLINE_TABLE) does
#include <mach/mach.h>
static void remap_at(module_t *m, vm_address_t to, const void *from, unsigned long size, boolean_t copy, vm_prot_t need) {
    vm_address_t a = to; vm_prot_t cur = 0, max = 0;
    kern_return_t kr = vm_remap(mach_task_self(), &a, size, 0, VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE, mach_task_self(), (vm_address_t)from, copy, &cur, &max, VM_INHERIT_NONE);
    if (kr != KERN_SUCCESS || a != to) die("%s vm_remap %p → %#lx (%#lx bytes) failed: %d", m->name, from, (unsigned long)to, size, kr);
    if ((cur & need) != need) die("%s permissions after vm_remap %#x, missing %#x", m->name, cur, need);
}
#define IMAGE_MH (&_mh_execute_header)
// The NRO modules (loader.c "NRO modules") are packed instead of getting sections of their own: a Mach-O file has at most 255 sections, and Super Smash Bros. Ultimate's 98 NROs would
// take 294. gen_embed.py puts their pieces one after another, each 16K aligned, in __TEXT,__dm_nro_x0 / __DM_NRO_W,__img / __TEXT,__dm_nro_x1, and __DATA,__dm_nro_tab lists them:
// 32 bytes of name, then the offset and length of its x0, W and x1 pieces in their sections (u64 each). A module name never holds an underscore, so these names meet no module's
typedef struct { char name[32]; uint64_t off[3][2]; } nro_ent;
static int nro_pieces(const char *name, const uint8_t **x0, unsigned long *z0, const uint8_t **w, unsigned long *zw, const uint8_t **x1, unsigned long *z1) {
    unsigned long zt, s0, sw, s1;
    const nro_ent *t = (const nro_ent *)getsectiondata(IMAGE_MH, "__DATA", "__dm_nro_tab", &zt);
    const uint8_t *b0 = getsectiondata(IMAGE_MH, "__TEXT", "__dm_nro_x0", &s0), *bw = getsectiondata(IMAGE_MH, "__DM_NRO_W", "__img", &sw), *b1 = getsectiondata(IMAGE_MH, "__TEXT", "__dm_nro_x1", &s1);
    if (!t || !b0 || !bw || !b1) return 0;
    for (unsigned long i = 0; i < zt / sizeof *t; i++) if (!strncmp(t[i].name, name, sizeof t[i].name)) {
        *x0 = b0 + t[i].off[0][0]; *z0 = t[i].off[0][1]; *w = bw + t[i].off[1][0]; *zw = t[i].off[1][1]; *x1 = b1 + t[i].off[2][0]; *z1 = t[i].off[2][1];
        return 1;
    }
    return 0;
}
static void map_image(module_t *m, const char *dir) {
    (void)dir;
    char sx0[17], sx1[17], dm[17]; snprintf(sx0, sizeof sx0, "__dm%sx0", m->name); snprintf(sx1, sizeof sx1, "__dm%sx1", m->name); snprintf(dm, sizeof dm, "__DM%sW", m->name);
    unsigned long z0 = 0, zw = 0, z1 = 0;
    const uint8_t *x0 = NULL, *w = NULL, *x1 = NULL;
    if (m->nro) { if (!nro_pieces(m->name, &x0, &z0, &w, &zw, &x1, &z1)) die("NRO %s: not in the embedded NRO table (__DATA,__dm_nro_tab)", m->name); }
    else { x0 = getsectiondata(IMAGE_MH, "__TEXT", sx0, &z0); w = getsectiondata(IMAGE_MH, dm, "__img", &zw); x1 = getsectiondata(IMAGE_MH, "__TEXT", sx1, &z1); }
    if (!x0 || !w || !x1) die("embedded sections %s / %s / %s missing", sx0, dm, sx1);
    // Patch area before the base (patch_off < 0): W ends at the end of data (FILE_IMAGE_LEN); bss and the key page are zero pages from vm_allocate and are not in the executable
    int front = m->patch_off < 0;
    if (z0 + zw != (front ? m->file_image_len : (uint64_t)m->patch_off) || (z0 & 0x3FFF) || (zw & 0x3FFF) || (z1 & 0x3FFF) || ((uintptr_t)x0 & 0x3FFF) || ((uintptr_t)w & 0x3FFF) || ((uintptr_t)x1 & 0x3FFF))
        die("%s embedded section layout mismatch (x0 %#lx w %#lx x1 %#lx, PATCH_OFF %#llx)", m->name, z0, zw, z1, (unsigned long long)m->patch_off);
    m->size = front ? m->image_size : m->patch_off + z1;
    uint64_t pre = front ? (uint64_t)-m->patch_off : 0;
    if (front) m->patch_len = z1;
    vm_address_t base = 0;
    if (vm_allocate(mach_task_self(), &base, pre + m->size, VM_FLAGS_ANYWHERE) != KERN_SUCCESS) die("%s failed to reserve %#llx bytes of address space", m->name, (unsigned long long)(pre + m->size));
    base += pre;
    remap_at(m, base, x0, z0, FALSE, VM_PROT_READ | VM_PROT_EXECUTE);
    remap_at(m, base + z0, w, zw, TRUE, VM_PROT_READ | VM_PROT_WRITE);
    remap_at(m, base + m->patch_off, x1, z1, FALSE, VM_PROT_READ | VM_PROT_EXECUTE);
    m->base = (uint8_t *)base; install_key_page(m);
}
#else
static uint8_t *slurp(const char *path, size_t *n) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) die("open %s", path);
    struct stat st; fstat(fd, &st);
    uint8_t *p = malloc(st.st_size);
    if (read(fd, p, st.st_size) != st.st_size) die("read %s", path);
    close(fd); *n = st.st_size; return p;
}

// Seal the code area immediately after copying into anonymous pages (16 KB pages): [0, text_end) and the patch area are read-only+execute, and from then on any write to the code area crashes on the spot;
// what lies between (ro and data on the same page can only go together) is writable
static void map_image(module_t *m, const char *dir) {
    char path[1024]; snprintf(path, sizeof path, "%s/%s.patched.bin", dir, m->name);
    size_t sz; uint8_t *raw = slurp(path, &sz);
    if (m->patch_off < 0) {
        // Patch area before the base: file = the first part of the image (text + ro + data) + patch area; bss and the key page are anonymous zero pages. The gap from the patch area's end to the base is left inaccessible (PROT_NONE)
        uint64_t pre = (uint64_t)-m->patch_off, fl = m->file_image_len;
        if (sz < fl) die("%s is shorter than FILE_IMAGE_LEN %#llx", path, (unsigned long long)fl);
        m->size = m->image_size; m->patch_len = (sz - fl + 0x3FFF) & ~0x3FFFull;
        if (m->patch_len > pre) die("%s patch area of %#llx bytes does not fit in the %#llx before the base", path, (unsigned long long)m->patch_len, (unsigned long long)pre);
        uint8_t *a = mmap(NULL, pre + m->size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (a == MAP_FAILED) die("%s mmap %#llx", m->name, (unsigned long long)(pre + m->size));
        m->base = a + pre;
        memcpy(m->base, raw, fl); memcpy(a, raw + fl, sz - fl); free(raw); install_key_page(m);
        uint64_t rx = (m->text_end + 0x3FFF) & ~0x3FFFull;
        if (mprotect(m->base, rx, PROT_READ | PROT_EXEC)) die("%s mprotect text", m->name);
        if (mprotect(a, m->patch_len, PROT_READ | PROT_EXEC)) die("%s mprotect patch", m->name);
        if (pre > m->patch_len && mprotect(a + m->patch_len, pre - m->patch_len, PROT_NONE)) die("%s mprotect gap", m->name);
        return;
    }
    m->size = (sz + 0x3FFF) & ~0x3FFFull;
    m->base = mmap(NULL, m->size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (m->base == MAP_FAILED) die("%s mmap", m->name);
    memcpy(m->base, raw, sz); free(raw); install_key_page(m);
    uint64_t rx = (m->text_end + 0x3FFF) & ~0x3FFFull;
    if (mprotect(m->base, rx, PROT_READ | PROT_EXEC)) die("%s mprotect text", m->name);
    uint64_t po = m->patch_off & ~0x3FFFull;
    if (mprotect(m->base + po, m->size - po, PROT_READ | PROT_EXEC)) die("%s mprotect patch", m->name);
}
#endif

// Sonic X Shadow Generations ships two guest programs in one title: program 0 is Shadow
// (main build 29245... / 3aeba...), program 1 is Sonic (cf183... / d91c...). The Graphics
// setting is an engine patch, not just a presentation-rate request. Restrict every write to
// the exact NSO builds and expected instruction words observed in the game's 1.0.0/1.0.1
// FPSLocker patches and our extracted modules. Unknown updates are left untouched.
typedef struct { module_t *m; uint32_t off, want; uint32_t was[24]; } game_code_word;
static int game_code_word_ok(const game_code_word *w) {
    if (!w->m || (uint64_t)w->off + 4 > w->m->text_end) return 0;
    uint32_t cur; memcpy(&cur, w->m->base + w->off, sizeof cur);
    if (cur == w->want) return 1;
    for (unsigned i = 0; i < sizeof w->was / sizeof w->was[0]; i++) if (w->was[i] && cur == w->was[i]) return 1;
    return 0;
}
static int game_code_apply_words(game_code_word *w, unsigned n, int fps) {
    uint8_t *pages[64]; unsigned np = 0;
    if (!n) return 0;
    for (unsigned i = 0; i < n; i++) {
        if (!game_code_word_ok(&w[i])) {
            LOG("[patch] refused request %d: %s+%#x has an unexpected instruction", fps, w[i].m ? w[i].m->name : "?", w[i].off);
            return 0;
        }
        uint8_t *page = (uint8_t *)((uintptr_t)(w[i].m->base + w[i].off) & ~(uintptr_t)0x3fff);
        unsigned j; for (j = 0; j < np && pages[j] != page; j++);
        if (j == np) {
            if (np == sizeof pages / sizeof pages[0]) {
                LOG("[patch] too many guest code pages for request %d", fps);
                return 0;
            }
            pages[np++] = page;
        }
    }
    unsigned made = 0;
    for (; made < np; made++) if (mprotect(pages[made], 0x4000, PROT_READ | PROT_WRITE | PROT_EXEC)) break;
    if (made != np) {
        while (made) mprotect(pages[--made], 0x4000, PROT_READ | PROT_EXEC);
        LOG("[patch] could not open guest code pages for request %d", fps); return 0;
    }
    for (unsigned i = 0; i < n; i++) __atomic_store_n((uint32_t *)(void *)(w[i].m->base + w[i].off), w[i].want, __ATOMIC_RELEASE);
    for (unsigned i = 0; i < n; i++) __builtin___clear_cache((char *)(w[i].m->base + w[i].off), (char *)(w[i].m->base + w[i].off + 4));
    int ok = 1;
    for (unsigned i = 0; i < np; i++) if (mprotect(pages[i], 0x4000, PROT_READ | PROT_EXEC)) ok = 0;
    if (!ok) LOG("[RED] [patch] guest code page could not be restored RX");
    return ok;
}

// Live target frame period for Sonic v0's main loop wait (initialized to stock 30 fps 0.031746f).
static _Atomic uint32_t g_sonic_target_dt_bits = 0x3d020821u;

static uint32_t sonic_f32_bits(float v) {
    uint32_t u;
    memcpy(&u, &v, sizeof u);
    return u;
}

static uint32_t sonic_a64_bl(uint32_t from_off, uint32_t to_off) {
    return 0x94000000u | (((uint32_t)((int32_t)(to_off - from_off) >> 2)) & 0x03ffffffu);
}

static int sonic_tramps_install(module_t *main) {
    static uint8_t *installed_base;
    if (!main || main->patch_off <= 0 || main->size < 0x52aa000) return 0;
    if (installed_base == main->base) return 1;
    uint8_t *page = main->base + 0x52a8000;
    if (mprotect(page, 0x4000, PROT_READ | PROT_WRITE | PROT_EXEC)) {
        LOG("[fps] sonic tramps mprotect RWX failed");
        return 0;
    }

    // T0 at +0x52a9000: load live target dt float from g_sonic_target_dt_bits into s0.
    uint32_t *t0 = (uint32_t *)(void *)(main->base + 0x52a9000);
    t0[0] = 0x58000090u; // ldr x16, .+0x10 (+0x52a9010)
    t0[1] = 0xbd400200u; // ldr s0, [x16]
    t0[2] = 0xd65f03c0u; // ret
    t0[3] = 0xd503201fu; // nop
    uint64_t p_dt = (uint64_t)(uintptr_t)&g_sonic_target_dt_bits;
    memcpy(&t0[4], &p_dt, 8);

    // T1 at +0x52a9040: clamp hkpCharacterProxy::checkSupport (0x00e7c830) dt to >= 1/60.0f
    // so the downward support probe distance (1.0 m/s * dt) stays >= 0.01667 m at 120 FPS
    // instead of 0.00833 m (which falls short of Havok's ~0.010 m ground separation, falsely
    // returning UNSUPPORTED and causing MoveByProxy to accumulate a -35 m/s^2 gravity sawtooth
    // in m_Velocity.y that breaks both camera tracking and moving jump height).
    uint32_t *t1 = (uint32_t *)(void *)(main->base + 0x52a9040);
    t1[0] = 0x52911130u; // mov  w16, #0x8889
    t1[1] = 0x72a79110u; // movk w16, #0x3c88, lsl #16 (0x3c888889 = 1/60.0f)
    t1[2] = 0x1e270208u; // fmov s8, w16
    t1[3] = 0x1e286808u; // fmaxnm s8, s0, s8
    t1[4] = 0xd65f03c0u; // ret

    __builtin___clear_cache((char *)(main->base + 0x52a9000), (char *)(main->base + 0x52a9080));
    if (mprotect(page, 0x4000, PROT_READ | PROT_EXEC)) {
        LOG("[RED] [fps] sonic tramps page could not be restored RX");
        return 0;
    }
    installed_base = main->base;
    return 1;
}

void dm_game_fps_patch(int fps) {
    if (fps != 0 && fps != 30 && fps != 60 && fps != 120) return;
    int requested = fps; if (fps == 0) fps = 30;   // Graphics 0 restores the game's verified stock 30-fps code path
    module_t *main = NULL;
    for (int i = 0; i < g_nmod; i++) {
        if (!strcmp(g_mod[i].name, "main")) main = &g_mod[i];
    }
    if (!main) return;
    int shadow_v0 = !strcmp(main->build_id, "29245e5bfa9bc355b168da16e9346b2a");
    int shadow_v110 = !strcmp(main->build_id, "c8cdbfd621a6b29b9ddfa452d2ca705e");
    int shadow = shadow_v0 || shadow_v110 || !strcmp(main->build_id, "3aeba262cc1d26d3d54d77d0fd759359");
    int sonic = !strcmp(main->build_id, "cf18321e388fe490cdf35e548c70716f") || !strcmp(main->build_id, "d91c67509c6aed8d949e33c6b1aee307");
    if (!shadow && !sonic) {
        LOG("[fps] no verified Sonic X Shadow patch for main build %s; module left unchanged", main->build_id[0] ? main->build_id : "unknown"); return;
    }
    game_code_word words[128]; unsigned n = 0;
    if (shadow) {
        uint32_t off = shadow_v0 ? 0x12e3f1c : shadow_v110 ? 0x137407cu : 0x1327b4c;
        words[n++] = (game_code_word){main, off, fps == 30 ? 0x1e2e1002u : 0x1e281002u, {0x1e2e1002u, 0x1e281002u}};
        if (shadow_v0 || shadow_v110) {
            // Also update the fallback frame-step period constant (s1 = 1/60s -> 1/120s)
            // used when the caller's target rate field is <= 0.
            uint32_t fb_off = shadow_v0 ? 0x12e3f24u : 0x1374084u;
            uint32_t spin_off = shadow_v0 ? 0x12e40d0u : 0x1374230u;
            words[n++] = (game_code_word){main, fb_off, fps == 120 ? 0x72a78108u : 0x72a79108u, {0x72a79108u, 0x72a78108u}};
            // Keep the engine's clock read and accumulator bookkeeping. Skip the sub-ms busy-spin tail at 30, 60, and 120 FPS;
            // Graphics 0 restores stock.
            words[n++] = (game_code_word){main, spin_off, requested == 0 ? 0x54ffff24u : 0xd503201fu,
                                         {0x54ffff24u, 0xd503201fu}};
        }
    } else {
        int sonic_v0 = !strcmp(main->build_id, "cf18321e388fe490cdf35e548c70716f");
        uint32_t dt_bits = fps == 120 ? sonic_f32_bits(0.00831f)
                         : fps == 60  ? sonic_f32_bits(0.01575f)
                                      : 0x3d020821u;
        atomic_store_explicit(&g_sonic_target_dt_bits, dt_bits, memory_order_release);
        int tramps_ok = sonic_v0 && sonic_tramps_install(main);

        words[n++] = (game_code_word){main, 0x007e4a28, fps == 30 ? 0x52810438u : fps == 60 ? 0x52981838u : 0x52911138u,
            {0x52810438u, 0x52981838u, 0x52911138u}};
        words[n++] = (game_code_word){main, 0x007e4a2c, fps == 30 ? 0x72a7a058u : fps == 60 ? 0x72a78818u : 0x72a78118u,
            {0x72a7a058u, 0x72a78818u, 0x72a78118u}};
        // Replace Sonic's SleepThread(0) busy-yield loop (main+0x7e4a7c, ~32k yields/sec)
        // with a short timed sleep (~65 us at 120 fps, ~131 us at 60 fps, ~262 us at 30 fps) so waiting for frame pacing does not peg core 0.
        words[n++] = (game_code_word){main, 0x007e4a7c, fps == 120 ? 0xd2a00020u : fps == 60 ? 0xd2a00040u : 0xd2a00080u,
            {0xaa1f03e0u, 0xd2a00020u, 0xd2a00040u, 0xd2a00080u}};
        if (tramps_ok) {
            // Load live target frame period into s0 via T0 so 30/60/120 wait pacing updates live
            // without dt oscillation (8.18ms @ 120fps stays under 120.0Hz vsync while eliminating 126Hz bursts).
            uint32_t bl_t0 = sonic_a64_bl(0x007e4a70u, 0x52a9000u);
            words[n++] = (game_code_word){main, 0x007e4a70u, requested == 0 ? 0x1e270300u : bl_t0,
                {0x1e270300u, bl_t0}};
            words[n++] = (game_code_word){main, 0x007e4a78u, 0x540001c5u,
                {0x540001c5u, 0x1400000eu}};
        } else {
            // Non-v0 or fallback: bypass stale w24 frame-wait loop at 60/120 fps.
            words[n++] = (game_code_word){main, 0x007e4a78, fps == 30 ? 0x540001c5u : 0x1400000eu,
                {0x540001c5u, 0x1400000eu}};
        }
        if (sonic_v0) {
            // Fix Sonic Generations 120 FPS White Space hub & standing movement stall:
            // 1. Scale all Stand -> Walk thresholds from 0.2f (0x3e4ccccd) to 0.04f (0x3d23d70a) at 120 FPS:
            //    CSonicStateStand::EnterState/Update, CSonicClassicStateStand::EnterState/Update,
            //    CSonicSpStateStand::Update, and StandToWalkVelocity default.
            uint32_t slo = fps == 120 ? 0x529ae148u : 0x529999a8u;
            uint32_t shi = fps == 120 ? 0x72a7a468u : 0x72a7c988u;
            static const uint32_t stand_walk_offs[] = {
                0x1a06bd4, 0x1a0733c, 0x1b0361c, 0x1b03c8c, 0x1b7bac8, 0x1beb598,
            };
            for (unsigned i = 0; i < sizeof stand_walk_offs / sizeof stand_walk_offs[0]; i++) {
                words[n++] = (game_code_word){main, stand_walk_offs[i],     slo, {0x529999a8u, 0x529ae148u}};
                words[n++] = (game_code_word){main, stand_walk_offs[i] + 4, shi, {0x72a7c988u, 0x72a7a468u}};
            }
            // 2. Scale CPlayerSpeedStateWalk::EnterState (0x1cc632c) and ::Update (0x1cc69c8)
            //    Walk -> Stand velocity drop-out from 0.15f (0x3e19999a) to 0.02f (0x3ca3d70a) at 120 FPS,
            //    preventing Stand <-> Walk ping-pong lock when 1-frame velocity is between 0.04 and 0.15.
            uint32_t wlo = fps == 120 ? 0x529ae148u : 0x52933348u;
            uint32_t whi = fps == 120 ? 0x72a79468u : 0x72a7c328u;
            words[n++] = (game_code_word){main, 0x1cc632c, wlo, {0x52933348u, 0x529ae148u}};
            words[n++] = (game_code_word){main, 0x1cc6330, whi, {0x72a7c328u, 0x72a79468u}};
            words[n++] = (game_code_word){main, 0x1cc69c8, wlo, {0x52933348u, 0x529ae148u}};
            words[n++] = (game_code_word){main, 0x1cc69cc, whi, {0x72a7c328u, 0x72a79468u}};
            // 3. Scale CSonicSpStateStand::Update per-frame velocity damping from 0.98f (0x3f7ae148)
            //    to sqrt(0.98) ~= 0.99f (0x3f7d70a4) at 120 FPS to match 60 FPS per-second decay.
            words[n++] = (game_code_word){main, 0x1b7bc1c, fps == 120 ? 0x528e1489u : 0x529c2909u,
                {0x529c2909u, 0x528e1489u}};
            words[n++] = (game_code_word){main, 0x1b7bc20, fps == 120 ? 0x72a7efa9u : 0x72a7ef49u,
                {0x72a7ef49u, 0x72a7efa9u}};
            // 4. Fix 3D camera jitter on grass/bumpy terrain at 120 FPS:
            //    CPlayer3DNormalCamera::Update hardcodes 1/60.0f (0x3c888889) in 7 smoothing springs
            //    instead of using real dt (leaving 0x8180c8 untouched because it already multiplies by dt).
            //    Change the upper movk halfword 0x3c88 -> 0x3c08 (1/120.0f = 0x3c088889) at 120 FPS.
            uint32_t cam_w9 = fps == 120 ? 0x72a78109u : 0x72a79109u;
            uint32_t cam_w8 = fps == 120 ? 0x72a78108u : 0x72a79108u;
            words[n++] = (game_code_word){main, 0x0817410, cam_w9, {0x72a79109u, 0x72a78109u}};
            words[n++] = (game_code_word){main, 0x08177f8, cam_w9, {0x72a79109u, 0x72a78109u}};
            words[n++] = (game_code_word){main, 0x0817c60, cam_w8, {0x72a79108u, 0x72a78108u}};
            words[n++] = (game_code_word){main, 0x0817f98, cam_w8, {0x72a79108u, 0x72a78108u}};
            words[n++] = (game_code_word){main, 0x0817fcc, cam_w8, {0x72a79108u, 0x72a78108u}};
            words[n++] = (game_code_word){main, 0x0818008, cam_w8, {0x72a79108u, 0x72a78108u}};
            words[n++] = (game_code_word){main, 0x0818834, cam_w8, {0x72a79108u, 0x72a78108u}};
            // 5. Fix White Space hub (AccelerationForce = 7 -> 0.0583 m/s per 120-Hz frame) velocity-zeroing
            //    and small-velocity skip thresholds in CPlayerSpeedPostureCommon / Posture2D / Stand / CPathController:
            //    - 0x1c5b9cc (PostureCommon::MoveByProxy): |vel|^2 < 0.0025f (0.05^2) wipes proxy velocity to 0
            //      and writes 0 back into m_Velocity; lower to 0.0001f (0.01^2 = 0x38d1b717) at 120 FPS.
            words[n++] = (game_code_word){main, 0x1c5b9cc, fps == 120 ? 0x5296e2e8u : 0x529ae168u,
                {0x529ae168u, 0x5296e2e8u}};
            words[n++] = (game_code_word){main, 0x1c5b9d0, fps == 120 ? 0x72a71a28u : 0x72a76468u,
                {0x72a76468u, 0x72a71a28u}};
            //    - 0x1c5d868 (PostureCommon::MoveByProxy): |vel|^2 <= 0.01f (0.10^2) skips CCharacterProxy::Move;
            //      lower to 0.0004f (0.02^2 = 0x39d1b717) at 120 FPS.
            words[n++] = (game_code_word){main, 0x1c5d868, fps == 120 ? 0x5296e2e8u : 0x529ae148u,
                {0x529ae148u, 0x5296e2e8u}};
            words[n++] = (game_code_word){main, 0x1c5d86c, fps == 120 ? 0x72a73a28u : 0x72a78468u,
                {0x72a78468u, 0x72a73a28u}};
            //    - 0.1f (0x3dcccccd) -> 0.02f (0x3ca3d70a) in Posture2DStandard::CStateNormal::Update (0x1c4ffdc),
            //      CSonicStateStand::Update (0x1a07544), and CSonicClassicStateStand::Update (0x1b03e7c).
            uint32_t v01_lo = fps == 120 ? 0x529ae148u : 0x529999a8u;
            uint32_t v01_hi = fps == 120 ? 0x72a79468u : 0x72a7b988u;
            static const uint32_t vel_01_offs[] = {
                0x1c4ffdc, 0x1a07544, 0x1b03e7c,
            };
            for (unsigned i = 0; i < sizeof vel_01_offs / sizeof vel_01_offs[0]; i++) {
                words[n++] = (game_code_word){main, vel_01_offs[i],     v01_lo, {0x529999a8u, 0x529ae148u}};
                words[n++] = (game_code_word){main, vel_01_offs[i] + 4, v01_hi, {0x72a7b988u, 0x72a79468u}};
            }
            //    - CPathController::StepAlongPath (0x01890bb0): 1-frame step <= 0.001f (0x3a83126f) aborts path
            //      movement with 0 displacement, causing Posture2DCommon to wipe v_x to 0 at 120 FPS (7*dt^2 = 0.000486m).
            //      Lower ONLY the entry guard at 0x01890d28/2c from 0.001f to 1e-5f (0x3727c5ac) at 120 FPS.
            //      Do NOT lower the loop termination threshold at 0x01890da4/a8: it must remain stock 0.001f,
            //      otherwise large world coordinates in Modern Sonic stages cause float32 ULP quantization
            //      (delta_pos rounding to 0) and an unbounded infinite loop in CPathController::StepAlongPath.
            words[n++] = (game_code_word){main, 0x01890d28u, fps == 120 ? 0x5298b589u : 0x52824de9u,
                {0x52824de9u, 0x5298b589u}};
            words[n++] = (game_code_word){main, 0x01890d2cu, fps == 120 ? 0x72a6e4e9u : 0x72a75069u,
                {0x72a75069u, 0x72a6e4e9u}};
            // 6. Fix CPlayer3DForwardCamera::Update (3D stage running camera in Green Hill Act 2 etc.):
            //    Halve 5 dt-unscaled per-frame smoothing factors at 120 FPS so camera stiffness matches 60 FPS:
            //    0x809b84 (0.05->0.025), 0x809ca8 (0.075->0.0375), 0x809d64 (0.08->0.04),
            //    0x809da8 (fmov #0.5 -> #0.25), 0x809e14 (0.10->0.05).
            words[n++] = (game_code_word){main, 0x0809b84, fps == 120 ? 0x72a79989u : 0x72a7a989u,
                {0x72a7a989u, 0x72a79989u}};
            words[n++] = (game_code_word){main, 0x0809ca8, fps == 120 ? 0x72a7a328u : 0x72a7b328u,
                {0x72a7b328u, 0x72a7a328u}};
            words[n++] = (game_code_word){main, 0x0809d64, fps == 120 ? 0x72a7a468u : 0x72a7b468u,
                {0x72a7b468u, 0x72a7a468u}};
            words[n++] = (game_code_word){main, 0x0809da8, fps == 120 ? 0x1e2a1017u : 0x1e2c1017u,
                {0x1e2c1017u, 0x1e2a1017u}};
            words[n++] = (game_code_word){main, 0x0809e14, fps == 120 ? 0x72a7a988u : 0x72a7b988u,
                {0x72a7b988u, 0x72a7a988u}};
            // 7a. Enable CheckGround (0x01b990b4) built-in high-FPS snap-distance compensation
            //     s5 = s4 / (dt * 60.0f) unconditionally at 120 FPS by NOPing the flag[0x6d] gate at 0x01b9912c.
            //     Without this, 5.0 m/s * (1/120) = 0.0417 m < Havok m_keepDistance (0.050 m), causing
            //     CheckGround to fail every frame and accumulate a -33 m/s^2 gravity sawtooth in m_Velocity.y.
            words[n++] = (game_code_word){main, 0x01b9912cu, fps == 120 ? 0xd503201fu : 0x34000108u,
                {0x34000108u, 0xd503201fu}};
            // 7b. Clamp hkpCharacterProxy::checkSupport dt to >= 1/60.0f at 120 FPS via T1 (restore stock at 30/60 FPS).
            if (tramps_ok) {
                uint32_t bl_t1 = sonic_a64_bl(0x00e7c830u, 0x52a9040u);
                words[n++] = (game_code_word){main, 0x00e7c830u, fps == 120 ? bl_t1 : 0x1e204008u,
                    {0x1e204008u, bl_t1}};
            }
            // 8. Fix Classic & Modern 120 FPS walking/turning control delay and Death Egg Robot
            //    Left <-> Right reversal stall (CStateNormal <-> CStateBrake ping-pong):
            //    Scale the unscaled 0.1f (0x3dcccccd) velocity floor in UpdateYaw (0x01c5af94/98)
            //    and the paired 0.1f brake exit/entry thresholds in BrakeHelper (0x01c5f818/1c) and
            //    all 7 ground+air posture CheckBrake callers in exact lockstep to 0.05f (0x3d4ccccd) at 120 FPS.
            //    Only the upper movk halfword (off + 4) changes: 0x72a7b988u (0.1f) -> 0x72a7a988u (0.05f).
            //    (Do NOT touch 0x01c5f858 in BrakeHelper — that 0.1f is stick magnitude, not velocity.)
            uint32_t tb_hi = fps == 120 ? 0x72a7a988u : 0x72a7b988u;
            static const uint32_t turn_brake_01_hi_offs[] = {
                0x01c5af98u, // CPlayerSpeedPostureCommon::UpdateYaw speed floor
                0x01c5f81cu, // CPlayerSpeedPostureCommon::BrakeHelper speed exit
                0x01c485a0u, // Posture2DAir::CStateNormal::Update air brake entry
                0x01c51498u, // Posture3DAir::CStateNormal::Update air brake entry
                0x01c4f948u, // Posture2DStandard::Update brake entry (was 0.02f in opt14..20)
                0x01c57210u, // Posture3DStandard::Update brake entry
                0x01c52b00u, // Posture3DCommon::Update brake entry
                0x01c4b3e0u, // Posture2D (alt) brake entry
                0x01b64df0u, // Posture (Super/Classic) brake entry
            };
            for (unsigned i = 0; i < sizeof turn_brake_01_hi_offs / sizeof turn_brake_01_hi_offs[0]; i++) {
                words[n++] = (game_code_word){main, turn_brake_01_hi_offs[i], tb_hi,
                    {0x72a7b988u, 0x72a7a988u}};
            }
            // 9. Scale CPlayerSpeedPostureInputOnPath::CCorrectOnAir::Update (0x01c67a68/6c)
            //    per-frame latched air-input damping from stock 0.98f (0x3f7ae148) to 0.90f (0x3f666666) at 120 FPS
            //    (instead of 0.99f from opt21, which held ghost stick input for 1.9 s after release and caused overshoots);
            //    0.90^22 < 0.1 decays within ~0.183 s (22 frames) while still bridging brief path tangent dips.
            words[n++] = (game_code_word){main, 0x01c67a68u, fps == 120 ? 0x528cccc8u : 0x529c2908u,
                {0x529c2908u, 0x528e1488u, 0x528cccc8u}};
            words[n++] = (game_code_word){main, 0x01c67a6cu, fps == 120 ? 0x72a7ecc8u : 0x72a7ef48u,
                {0x72a7ef48u, 0x72a7efa8u, 0x72a7ecc8u}};
            // 10. Halve CPlayerSpeedPostureCommon::Update (0x01c5a694) unscaled per-frame
            //     orientation slerp/yaw blend factor from 0.2f (0x3e4ccccd) to 0.1f (0x3dcccccd)
            //     at 120 FPS so character orientation [x19+0x550] matches 60 FPS real-time rate.
            words[n++] = (game_code_word){main, 0x01c5a694u, fps == 120 ? 0x72a7b988u : 0x72a7c988u,
                {0x72a7c988u, 0x72a7b988u}};
        }
    }
    for (int i = 0; i < g_nmod; i++) {
        module_t *sdk = &g_mod[i];
        if (strcmp(sdk->name, "sdk") || strcmp(sdk->build_id, "311deab1f062b504f3d646a49ddcd4e8")) continue;
        // Fl4sh's v1.0.0 interval patch targets this SDK build.
        uint32_t interval = fps == 120 ? 0x5280000bu : fps == 60 ? 0x5280002bu : 0xb94f26abu;
        words[n++] = (game_code_word){sdk, 0x18a2f0, interval, {0xb94f26abu, 0x5280002bu, 0x5280000bu}};
        break;
    }
    if (!game_code_apply_words(words, n, fps)) return;
    LOG("[fps] applied verified Sonic X Shadow %s 1.0.x game patch: %d fps%s", shadow ? "Shadow" : "Sonic", fps, requested == 0 ? " (stock reset)" : "");
    if (sonic && fps == 120 && !strcmp(main->build_id, "cf18321e388fe490cdf35e548c70716f")) {
        LOG("[fps] sonic 120fps opt23d low-latency+physics+camera+air/turn/brake+spin/adpf/fifo patches active");
    }
}

// These render-target dimension instructions were checked against the 1.0.0 NSOs
// and the earlier launcher patch implementation. Keep this separate from swapchain
// sizing: it changes the guest's internal view dimensions.
static const int sxsg_render_heights[] = {1080, 720, 540, 480, 360, 900};
static const int sxsg_render_widths[]  = {1920, 1280, 960, 854, 640, 1600};
static const float sxsg_render_scales[] = {0.50f, 0.75f, 1.00f};
static const uint32_t shadow_render_offsets[] = {0x178b194, 0x178b198, 0x17e70d8, 0x17e70dc, 0x124d36c, 0x124d370};
static const uint32_t shadow_render_stock[]   = {0x2a0303f9, 0x2a0203fa, 0xb94002b5, 0xb9400294, 0x2a0203f3, 0x2a0103f4};
static const uint32_t shadow_size_offsets[]   = {0x12df480, 0x12df488, 0x12df48c, 0x12df4a0};
static const uint32_t shadow_size_stock[]     = {0xd280a009, 0xf2c05a09, 0x9a89c108, 0x9a88c28a};
static const uint32_t shadow_render_offsets_v110[] = {0x1820f04, 0x1820f08, 0x187ce78, 0x187ce7c, 0x12dd99c, 0x12dd9a0};
static const uint32_t shadow_size_offsets_v110[]   = {0x136f5b0, 0x136f5b8, 0x136f5bc, 0x136f5d0};
static const uint32_t sonic_render_offsets[]  = {0x007e54a8, 0x007e54b4, 0x007e54cc, 0x007e54d4, 0x007e6920, 0x007e6928};
static const uint32_t sonic_render_stock[]    = {0x5280f009, 0x5280a00a, 0x52808708, 0x52805a0a, 0xd280a008, 0xf2c05a08};

static void sxsg_render_instructions(int sonic, int width, int height, uint32_t out[6]) {
    if (sonic) {
        out[0] = 0x52800009u | ((uint32_t)width << 5);
        out[1] = 0x5280000au | ((uint32_t)width << 5);
        out[2] = 0x52800008u | ((uint32_t)height << 5);
        out[3] = 0x5280000au | ((uint32_t)height << 5);
        out[4] = 0xd2800008u | ((uint32_t)width << 5);
        out[5] = 0xf2c00008u | ((uint32_t)height << 5);
    } else {
        out[0] = 0x52800019u | ((uint32_t)height << 5);
        out[1] = 0x5280001au | ((uint32_t)width << 5);
        out[2] = 0x52800015u | ((uint32_t)width << 5);
        out[3] = 0x52800014u | ((uint32_t)height << 5);
        out[4] = 0x52800013u | ((uint32_t)height << 5); // mov w19, #height at 0x124d36c
        out[5] = 0x52800014u | ((uint32_t)width << 5);  // mov w20, #width at 0x124d370
    }
}

static void sxsg_shadow_size_instructions(int width, int height, uint32_t out[4]) {
    // Shadow stores its selected draw size as a packed (height << 32 | width) pair.
    out[0] = 0xd2800009u | ((uint32_t)width << 5);
    out[1] = 0xf2c00009u | ((uint32_t)height << 5);
    out[2] = 0xaa0903e8u; // mov x8,x9: force the selected render size
    out[3] = 0xaa0803eau; // mov x10,x8: bypass the game's stale 720p override
}

static uint64_t loader_sys_ram_mb(void) {
#if defined(_SC_PHYS_PAGES) && defined(_SC_PAGE_SIZE)
    long pages = sysconf(_SC_PHYS_PAGES), psz = sysconf(_SC_PAGE_SIZE);
    if (pages > 0 && psz > 0) return ((uint64_t)pages * (uint64_t)psz) >> 20;
#endif
    return 8192ull;
}

int dm_game_is_v110(void) {
    for (int i = 0; i < g_nmod; i++) {
        if (!strcmp(g_mod[i].name, "main")) {
            return !strcmp(g_mod[i].build_id, "c8cdbfd621a6b29b9ddfa452d2ca705e") ||
                   !strcmp(g_mod[i].build_id, "d91c67509c6aed8d949e33c6b1aee307");
        }
    }
    return 0;
}

void dm_game_render_patch(int width, int height) {
    int valid = 0;
    for (unsigned r = 0; r < sizeof sxsg_render_heights / sizeof sxsg_render_heights[0]; r++)
        for (unsigned s = 0; s < sizeof sxsg_render_scales / sizeof sxsg_render_scales[0]; s++) {
            int w = ((int)(sxsg_render_widths[r] * sxsg_render_scales[s] + 0.5f)) & ~1;
            int h = ((int)(sxsg_render_heights[r] * sxsg_render_scales[s] + 0.5f)) & ~1;
            if (width == w && height == h) valid = 1;
        }
    if (!valid) { LOG("[render] refused unsupported internal dimensions %dx%d", width, height); return; }

    module_t *main = NULL;
    for (int i = 0; i < g_nmod; i++) if (!strcmp(g_mod[i].name, "main")) { main = &g_mod[i]; break; }
    if (!main) return;
    int shadow_v0 = !strcmp(main->build_id, "29245e5bfa9bc355b168da16e9346b2a");
    int shadow_v110 = !strcmp(main->build_id, "c8cdbfd621a6b29b9ddfa452d2ca705e");
    int shadow = shadow_v0 || shadow_v110;
    int sonic = !strcmp(main->build_id, "cf18321e388fe490cdf35e548c70716f") || !strcmp(main->build_id, "d91c67509c6aed8d949e33c6b1aee307");
    if (!shadow && !sonic) {
        LOG("[render] no verified Sonic X Shadow render patch for build %s; module left unchanged", main->build_id[0] ? main->build_id : "unknown"); return;
    }
    const uint32_t *offs = sonic ? sonic_render_offsets : (shadow_v110 ? shadow_render_offsets_v110 : shadow_render_offsets);
    const uint32_t *stock = sonic ? sonic_render_stock : shadow_render_stock;
    unsigned n = 6;
    uint32_t want[6] = {0}; sxsg_render_instructions(sonic, width, height, want);
    game_code_word words[16] = {0};
    for (unsigned i = 0; i < n; i++) {
        words[i].m = main; words[i].off = offs[i]; words[i].want = want[i];
        unsigned k = 0; words[i].was[k++] = stock[i];
        for (unsigned r = 0; r < sizeof sxsg_render_heights / sizeof sxsg_render_heights[0]; r++)
            for (unsigned scale_i = 0; scale_i < sizeof sxsg_render_scales / sizeof sxsg_render_scales[0]; scale_i++) {
                int w = ((int)(sxsg_render_widths[r] * sxsg_render_scales[scale_i] + 0.5f)) & ~1;
                int h = ((int)(sxsg_render_heights[r] * sxsg_render_scales[scale_i] + 0.5f)) & ~1;
                uint32_t states[6] = {0}; sxsg_render_instructions(sonic, w, h, states);
                uint32_t candidate = states[i]; int duplicate = 0;
                for (unsigned j = 0; j < k; j++) if (words[i].was[j] == candidate) duplicate = 1;
                if (!duplicate && k < sizeof words[i].was / sizeof words[i].was[0]) words[i].was[k++] = candidate;
            }
    }
    if (shadow) {
        // These four checked instructions select Shadow's actual scene size;
        // changing only the view and viewport leaves the 3D targets at 720p.
        uint32_t size_want[4]; sxsg_shadow_size_instructions(width, height, size_want);
        const uint32_t *sz_offs = shadow_v110 ? shadow_size_offsets_v110 : shadow_size_offsets;
        for (unsigned i = 0; i < 4; i++) {
            game_code_word *w = &words[n++]; w->m = main; w->off = sz_offs[i]; w->want = size_want[i];
            unsigned k = 0; w->was[k++] = shadow_size_stock[i];
            for (unsigned r = 0; r < sizeof sxsg_render_heights / sizeof sxsg_render_heights[0]; r++)
                for (unsigned si = 0; si < sizeof sxsg_render_scales / sizeof sxsg_render_scales[0]; si++) {
                    int rw = ((int)(sxsg_render_widths[r] * sxsg_render_scales[si] + 0.5f)) & ~1;
                    int rh = ((int)(sxsg_render_heights[r] * sxsg_render_scales[si] + 0.5f)) & ~1;
                    uint32_t states[4]; sxsg_shadow_size_instructions(rw, rh, states);
                    unsigned duplicate = 0; for (unsigned j = 0; j < k; j++) if (w->was[j] == states[i]) duplicate = 1;
                    if (!duplicate && k < sizeof w->was / sizeof w->was[0]) w->was[k++] = states[i];
                }
        }
        // Expand Rsdx-Default Allocator nvn (main+0x6071f4 v1.00 / 0x646854 v1.10) from 600 MiB to 1024 MiB
        // only for >720p renders on >6.5 GiB RAM devices; keep stock 600 MiB at <=720p to prevent 8 GB OOM kills.
        int expand_pool = (height > 720) && (loader_sys_ram_mb() > 6656ull);
        words[n++] = (game_code_word){main, shadow_v110 ? 0x646854u : 0x6071f4u, expand_pool ? 0x52a80008u : 0x52a4b008u, {0x52a4b008u, 0x52a80008u}};
        if (!game_code_apply_words(words, n, height)) return;
        LOG("[render] applied verified Shadow internal scene and view dimensions %dx%d (nvn GPU pool %d MiB)", width, height, expand_pool ? 1024 : 600);
        return;
    }
    if (!game_code_apply_words(words, n, height)) return;
    if (sonic) LOG("[render] applied verified Sonic internal resolution %dx%d", width, height);
}

static int sxs_env_opt(const char *name) {
    const char *e = getenv(name);
    if (!e || !*e || !strcmp(e, "auto")) return -1;
    return atoi(e);
}
void dm_game_quality_patch(int preset) {
    preset = preset < 0 ? 0 : preset > 2 ? 2 : preset;
    int ov_shad = sxs_env_opt("DM_SXS_SHADOWS");
    int ov_casc = sxs_env_opt("DM_SXS_CASCADES");
    int ov_bloom = sxs_env_opt("DM_SXS_BLOOM");
    int ov_ssao = sxs_env_opt("DM_SXS_SSAO");
    int ov_refl = sxs_env_opt("DM_SXS_REFL");
    int ov_ssr = sxs_env_opt("DM_SXS_SSR");
    int ov_planar = sxs_env_opt("DM_SXS_PLANAR");
    int ov_godrays = sxs_env_opt("DM_SXS_GODRAYS");
    int ov_lights = sxs_env_opt("DM_SXS_LIGHTS");
    int ov_lshad = sxs_env_opt("DM_SXS_LIGHT_SHAD");
    int ov_fog = sxs_env_opt("DM_SXS_FOG");
    int ov_clouds = sxs_env_opt("DM_SXS_CLOUDS");
    int ov_decals = sxs_env_opt("DM_SXS_DECALS");
    int ov_occl = sxs_env_opt("DM_SXS_OCCL");
    int ov_scatter = sxs_env_opt("DM_SXS_SCATTER");
    module_t *main = NULL;
    for (int i = 0; i < g_nmod; i++) if (!strcmp(g_mod[i].name, "main")) { main = &g_mod[i]; break; }
    if (!main) return;
    int shadow_v0 = !strcmp(main->build_id, "29245e5bfa9bc355b168da16e9346b2a");
    int shadow_v110 = !strcmp(main->build_id, "c8cdbfd621a6b29b9ddfa452d2ca705e");
    int shadow = shadow_v0 || shadow_v110;
    int sonic_v0 = !strcmp(main->build_id, "cf18321e388fe490cdf35e548c70716f");
    int sonic_v110 = !strcmp(main->build_id, "d91c67509c6aed8d949e33c6b1aee307");
    int sonic = sonic_v0 || sonic_v110;
    if (!shadow && !sonic) {
        LOG("[quality] no verified graphics preset patch for build %s; module left unchanged",
            main->build_id[0] ? main->build_id : "unknown");
        return;
    }
    static const char *const names[3] = {"Low", "Medium", "High"};
    game_code_word words[128] = {0};
    unsigned n = 0;
    if (shadow) {
        int bloom_on   = ov_bloom >= 0   ? (ov_bloom != 0) : (preset >= 1);
        int refl_p     = ov_refl >= 0    ? (ov_refl > 2 ? 2 : ov_refl) : preset;
        int ssr_on     = ov_ssr >= 0     ? (ov_ssr != 0) : (refl_p == 2);
        int planar_on  = ov_planar >= 0  ? (ov_planar != 0) : (refl_p >= 1);
        int godrays_on = ov_godrays >= 0 ? (ov_godrays != 0) : (refl_p == 2);
        int fog_on     = ov_fog >= 0     ? (ov_fog != 0) : (preset >= 1);
        int clouds_on  = ov_clouds >= 0  ? (ov_clouds != 0) : fog_on;
        int decals_on  = ov_decals >= 0  ? (ov_decals != 0) : fog_on;
        int occl_on    = ov_occl >= 0    ? (ov_occl != 0) : fog_on;
        int scatter_on = ov_scatter >= 0 ? (ov_scatter != 0) : fog_on;
        int shad_res   = ov_shad >= 0    ? (ov_shad > 3 ? 3 : ov_shad) : (preset == 0 ? 0 : preset == 1 ? 2 : 3);
        int shad_on    = shad_res > 0;
        int shad_sz    = shad_res <= 1 ? 0 : shad_res == 2 ? 1 : 2;
        int casc_p     = (ov_casc == 1 || ov_casc == 2 || ov_casc == 4) ? ov_casc : (shad_on ? 2 : 0);
        int cmov       = (casc_p == 1) ? 0x52800029u : (casc_p == 2) ? 0x52800049u : 0x52800089u;
        int ccmp       = (casc_p == 1) ? 0x7100051fu : (casc_p == 2) ? 0x7100091fu : 0x7100111fu;
        int c_mov      = casc_p ? cmov : 0x52800029u;
        int c_cmp      = casc_p ? ccmp : 0x7100051fu;
        int c_orr      = (casc_p == 4) ? 0xb2400eb5u : (casc_p == 2) ? 0xb24006b5u : 0xb24002b5u;
        int c_and      = (casc_p == 4) ? 0x92400d35u : (casc_p == 2) ? 0x92400535u : 0x92400135u;
        int c_mask     = (casc_p == 0 && !shad_on) ? 0xaa1f03e2u : 0xaa1503e2u;
        if (ov_refl == 2) {
            if (ov_ssr < 0) ssr_on = 1;
            if (ov_planar < 0) planar_on = 0;
            if (ov_godrays < 0) godrays_on = 0;
        } else if (ov_refl >= 3) {
            if (ov_ssr < 0) ssr_on = 1;
            if (ov_planar < 0) planar_on = 1;
            if (ov_godrays < 0) godrays_on = 1;
        }
        if (ov_fog == 1 && ov_clouds < 0) clouds_on = decals_on = occl_on = 0;
        int ssao_on    = ov_ssao >= 0    ? (ov_ssao != 0) : (preset == 2);
        int lights_on  = ov_lights >= 0  ? (ov_lights != 0) : (preset >= 1);
        int lights_sh  = ov_lshad >= 0   ? (ov_lshad != 0) : (ov_lights >= 0 ? (ov_lights > 1 ? 1 : (ov_lights != 0 && preset == 2)) : (preset == 2));
        // 1. Bloom / emissive object glow (Low off, Medium/High on): keep BloomJob::UpdateEnable stock so
        //    PostEffectPipelineJob never ghosts; skip BloomJob::Execute early and zero bloomScale/Tonemap/CombineJob on Low.
        words[n++] = (game_code_word){main, 0x16fa408u, !bloom_on ? 0x1400025bu : 0x54004b61u, {0x54004b61u, 0x1400025bu}}; // BloomJob::Execute early return (skips 3.1ms downsample+upsample on Low)
        words[n++] = (game_code_word){main, 0x16fa86cu, !bloom_on ? 0x1e2703ebu : 0xbd40070bu, {0xbd40070bu, 0x1e2703ebu}}; // BloomJob::Execute bloomScale = 0.0f
        words[n++] = (game_code_word){main, 0x16fc234u, !bloom_on ? 0x2a1f03e9u : 0x39400129u, {0x39400129u, 0x2a1f03e9u}}; // Tonemap FxBloomParameter->enable
        words[n++] = (game_code_word){main, 0x16dcec8u, !bloom_on ? 0x2a1f03e8u : 0x39400128u, {0x39400128u, 0x2a1f03e8u}}; // CombineJob FxBloomParameter->enable
        // 2. Native OcclusionCapsule, local light shadow, and Detail UBOs (keep SSSS and SHLightField intact on all tiers).
        words[n++] = (game_code_word){main, 0x16d4ce0u, !occl_on ? 0x2a1f03f5u : 0x39404015u, {0x39404015u, 0x2a1f03f5u}}; // DeferredShadingJob FxOcclusionCapsuleParameter->enable
        words[n++] = (game_code_word){main, 0x16d5aacu, lights_sh ? 0x1a9f07e8u : 0x2a1f03e8u, {0x1a9f07e8u, 0x2a1f03e8u}}; // DeferredShadingJob enable_local_light_shadow
        words[n++] = (game_code_word){main, 0x1695f3cu, !occl_on ? 0x2a1f03e8u : 0x39404008u, {0x39404008u, 0x2a1f03e8u}}; // SceneParam FxOcclusionCapsuleParameter UBO enable
        words[n++] = (game_code_word){main, 0x169600cu, !fog_on ? 0x29007d1fu : 0x2d000500u, {0x2d000500u, 0x29007d1fu}}; // SceneParam FxDetailParameter UBO = {0,0} on Low
        // 3. Coordinated SSAO disable across all 7 sites (Low/Medium off, High stock).
        words[n++] = (game_code_word){main, 0x17182acu, ssao_on ? 0x1a9f07e1u : 0x2a1f03e1u, {0x1a9f07e1u, 0x2a1f03e1u}}; // SSAOJob::UpdateEnable
        words[n++] = (game_code_word){main, 0x17182bcu, ssao_on ? 0x394002a8u : 0x2a1f03e8u, {0x394002a8u, 0x2a1f03e8u}}; // SSAOJob valid-bit guard
        words[n++] = (game_code_word){main, 0x16d4cd4u, ssao_on ? 0x39402013u : 0x2a1f03f3u, {0x39402013u, 0x2a1f03f3u}}; // DeferredShadingJob enable_ao read
        words[n++] = (game_code_word){main, 0x16d4ee8u, ssao_on ? 0x1a9f07e8u : 0x2a1f03e8u, {0x1a9f07e8u, 0x2a1f03e8u}}; // DeferredShadingJob enable_ssao OR result
        words[n++] = (game_code_word){main, 0x16d5078u, ssao_on ? 0x39400d08u : 0x2a1f03e8u, {0x39400d08u, 0x2a1f03e8u}}; // DeferredShadingJob SSAO type==11 read
        words[n++] = (game_code_word){main, 0x16ef578u, ssao_on ? 0x39402008u : 0x2a1f03e8u, {0x39402008u, 0x2a1f03e8u}}; // SSAO consumer enable
        words[n++] = (game_code_word){main, 0x1695f20u, ssao_on ? 0x1e280da0u : 0x1e2e1000u, {0x1e280da0u, 0x1e2e1000u}}; // SceneParam u_ssao_param.x = 1.0f cleanly disables SSAO without crushing blacks
        // 4. Coordinated screen-space reflections (RLRJob + UBO/consumer sites): OFF on Low/Medium, ON on High.
        words[n++] = (game_code_word){main, 0x1706f8cu, ssr_on ? 0x1a9f07e1u : 0x2a1f03e1u, {0x1a9f07e1u, 0x2a1f03e1u}}; // RLRJob::UpdateEnable
        words[n++] = (game_code_word){main, 0x1695ac4u, ssr_on ? 0x394002c8u : 0x2a1f03e8u, {0x394002c8u, 0x2a1f03e8u}}; // RLR UBO enable #1
        words[n++] = (game_code_word){main, 0x1695af4u, ssr_on ? 0x394002c8u : 0x2a1f03e8u, {0x394002c8u, 0x2a1f03e8u}}; // RLR UBO enable #2
        words[n++] = (game_code_word){main, 0x16ef554u, ssr_on ? 0x39402008u : 0x2a1f03e8u, {0x39402008u, 0x2a1f03e8u}}; // RLR consumer enable
        // 5. Planar reflections, clouds, occlusion capsules, deferred decals, light scattering, and height fog: OFF on Low, ON on Medium/High.
        words[n++] = (game_code_word){main, 0x1283338u, !planar_on ? 0x2a1f03e1u : 0x1a9f07e1u, {0x1a9f07e1u, 0x2a1f03e1u}}; // PlanarReflection SetEnable loop
        words[n++] = (game_code_word){main, 0x16cde34u, !clouds_on ? 0x2a1f03e9u : 0x394892a9u, {0x394892a9u, 0x2a1f03e9u}}; // CloudShadowJob::UpdateEnable
        words[n++] = (game_code_word){main, 0x16f2f84u, !occl_on ? 0x2a1f03e8u : 0x394002a8u, {0x394002a8u, 0x2a1f03e8u}}; // OcclusionCapsuleJob::UpdateEnable #1
        words[n++] = (game_code_word){main, 0x16f2fa0u, !occl_on ? 0x2a1f03e8u : 0x394002a8u, {0x394002a8u, 0x2a1f03e8u}}; // OcclusionCapsuleJob::UpdateEnable #2
        words[n++] = (game_code_word){main, 0x16e7148u, !decals_on ? 0x140000bau : 0xb4001748u, {0xb4001748u, 0x140000bau}}; // DeferredDecalJob::Execute skip to 0x16e7430
        words[n++] = (game_code_word){main, 0x1694828u, !scatter_on ? 0x2a1f03e8u : 0x39400348u, {0x39400348u, 0x2a1f03e8u}}; // FxLightScatteringParameter->enable
        words[n++] = (game_code_word){main, 0x1694e5cu, !fog_on ? 0x2a1f03e8u : 0x3940b348u, {0x3940b348u, 0x2a1f03e8u}}; // FxFogParameter->heightFog.enable (keeps distanceFog intact for White Space)
        // 6. Safe non-PostEffect side-chain jobs (keep PostEffectPipelineJob children intact: no BloomJob::UpdateEnable, DOF2Job, DirectionalRadialBlurJob, ScreenBlurJob, HeatHazeJob, ScreenSpaceGodrayJob, SSGIJob).
        words[n++] = (game_code_word){main, 0x16ecc38u, godrays_on ? 0x394002a8u : 0x2a1f03e8u, {0x394002a8u, 0x2a1f03e8u}}; // GodrayJob::UpdateEnable
        words[n++] = (game_code_word){main, 0x166d448u, preset >= 0 ? 0x2a1f03e1u : 0x1a9f07e1u, {0x1a9f07e1u, 0x2a1f03e1u}}; // VolumetricShadow UpdateEnable (off on all tiers)
        words[n++] = (game_code_word){main, 0x1699810u, preset >= 0 ? 0x2a1f03e9u : 0x39400109u, {0x39400109u, 0x2a1f03e9u}}; // VolumetricShadow scatter #1 (off on all tiers)
        words[n++] = (game_code_word){main, 0x1699820u, preset >= 0 ? 0x2a1f03e8u : 0x39400108u, {0x39400108u, 0x2a1f03e8u}}; // VolumetricShadow scatter #2 (off on all tiers)
        // 7. Real live Shadow UBO/shader gating + cascade count (1/2/4) + all 4 Shadow render jobs.
        words[n++] = (game_code_word){main, 0x173568cu, !shad_on ? 0x2a1f03e9u : 0x39400509u, {0x39400509u, 0x2a1f03e9u}}; // Shadow UBO FxShadowMapParameter->enable
        words[n++] = (game_code_word){main, 0x17356a8u, cmov, {0x52800089u, 0x52800049u, 0x52800029u}}; // Shadow UBO max cascades mov w9,#N
        words[n++] = (game_code_word){main, 0x17356acu, ccmp, {0x7100111fu, 0x7100091fu, 0x7100051fu}}; // Shadow UBO max cascades cmp w8,#N
        words[n++] = (game_code_word){main, 0x1735bc4u, !shad_on ? 0x2a1f03e9u : 0x39400509u, {0x39400509u, 0x2a1f03e9u}}; // Shadow cascade split loop enable
        words[n++] = (game_code_word){main, 0x1735bfcu, cmov, {0x52800089u, 0x52800049u, 0x52800029u}}; // Shadow cascade split loop mov w9,#N
        words[n++] = (game_code_word){main, 0x1735c00u, ccmp, {0x7100111fu, 0x7100091fu, 0x7100051fu}}; // Shadow cascade split loop cmp w8,#N
        words[n++] = (game_code_word){main, 0x173813cu, !shad_on ? 0x2a1f03e8u : 0x39400508u, {0x39400508u, 0x2a1f03e8u}}; // ShadowMapRenderJob::UpdateEnable
        words[n++] = (game_code_word){main, 0x17388a0u, !shad_on ? 0x2a1f03e9u : 0x39400509u, {0x39400509u, 0x2a1f03e9u}}; // ShadowMapRenderJob::Execute
        words[n++] = (game_code_word){main, 0x16ebb2cu, !shad_on ? 0x2a1f03e8u : 0x39400508u, {0x39400508u, 0x2a1f03e8u}}; // enable_shadow shader bool
        words[n++] = (game_code_word){main, 0x17389a4u, c_orr, {0xb2400eb5u, 0xb24006b5u, 0xb24002b5u}};
        words[n++] = (game_code_word){main, 0x1738998u, c_and, {0x92400d35u, 0x92400535u, 0x92400135u}};
        words[n++] = (game_code_word){main, 0x1738960u, c_mov, {0x52800089u, 0x52800049u, 0x52800029u}};
        words[n++] = (game_code_word){main, 0x1738964u, c_cmp, {0x7100111fu, 0x7100091fu, 0x7100051fu}};
        words[n++] = (game_code_word){main, 0x1738a40u, c_mask, {0xaa1503e2u, 0xaa1f03e2u}}; // ShadowMapRenderJob::Execute cascade mask arg
        words[n++] = (game_code_word){main, 0x173c7bcu, !shad_on ? 0x2a1f03e9u : 0x39400509u, {0x39400509u, 0x2a1f03e9u}}; // ShadowModelRenderJob enable
        words[n++] = (game_code_word){main, 0x173138cu, !shad_on ? 0x2a1f03e9u : 0x39400509u, {0x39400509u, 0x2a1f03e9u}}; // ShadowCacheModelRenderJob enable
        // CachedShadowMapRenderJob (active stage shadow pipeline).
        words[n++] = (game_code_word){main, 0x17286ccu, !shad_on ? 0x2a1f03e9u : 0x39400509u, {0x39400509u, 0x2a1f03e9u}}; // CachedShadowMap Shadow UBO enable
        words[n++] = (game_code_word){main, 0x17286e8u, cmov, {0x52800089u, 0x52800049u, 0x52800029u}}; // CachedShadowMap Shadow UBO max cascades mov w9,#N
        words[n++] = (game_code_word){main, 0x17286ecu, ccmp, {0x7100111fu, 0x7100091fu, 0x7100051fu}}; // CachedShadowMap Shadow UBO max cascades cmp w8,#N
        words[n++] = (game_code_word){main, 0x17289ecu, !shad_on ? 0x2a1f03e9u : 0x39400509u, {0x39400509u, 0x2a1f03e9u}}; // CachedShadowMap cascade split loop enable
        words[n++] = (game_code_word){main, 0x1728a14u, cmov, {0x52800089u, 0x52800049u, 0x52800029u}}; // CachedShadowMap cascade split loop mov w9,#N
        words[n++] = (game_code_word){main, 0x1728a18u, ccmp, {0x7100111fu, 0x7100091fu, 0x7100051fu}}; // CachedShadowMap cascade split loop cmp w8,#N
        words[n++] = (game_code_word){main, 0x172a894u, !shad_on ? 0x2a1f03e8u : 0x39400508u, {0x39400508u, 0x2a1f03e8u}}; // CachedShadowMapRenderJob GPU pass
        words[n++] = (game_code_word){main, 0x172a8bcu, cmov, {0x52800089u, 0x52800049u, 0x52800029u}}; // CachedShadowMap max cascades mov w9,#N
        words[n++] = (game_code_word){main, 0x172a8c4u, ccmp, {0x7100111fu, 0x7100091fu, 0x7100051fu}}; // CachedShadowMap cache cascades cmp w8,#N
        words[n++] = (game_code_word){main, 0x172a8d0u, ccmp, {0x7100111fu, 0x7100091fu, 0x7100051fu}}; // CachedShadowMap draw cascades cmp w8,#N
        words[n++] = (game_code_word){main, 0x172c2d0u, !shad_on ? 0x2a1f03e9u : 0x39400509u, {0x39400509u, 0x2a1f03e9u}}; // CachedShadowMap submit loop
        words[n++] = (game_code_word){main, 0x172c2f0u, ccmp, {0x7100111fu, 0x7100091fu, 0x7100051fu}}; // CachedShadowMap submit loop cmp w8,#N
        words[n++] = (game_code_word){main, 0x172c2f4u, cmov, {0x52800089u, 0x52800049u, 0x52800029u}}; // CachedShadowMap submit loop mov w9,#N
        // 8. Strictly power-of-two shadow map dimensions: 256x256, 512x512, 1024x1024.
        words[n++] = (game_code_word){main, 0x128f044u, shad_sz == 0 ? 0xf2c02008u : shad_sz == 1 ? 0xf2c04008u : 0xf2c08008u, {0xf2c08008u, 0xf2c04008u, 0xf2c02008u}}; // FxRenderTargetSetting ctor width
        words[n++] = (game_code_word){main, 0x128f04cu, shad_sz == 0 ? 0x52802008u : shad_sz == 1 ? 0x52804008u : 0x52808008u, {0x52808008u, 0x52804008u, 0x52802008u}}; // FxRenderTargetSetting ctor height
        words[n++] = (game_code_word){main, 0x0520740u, shad_sz == 0 ? 0x52802016u : shad_sz == 1 ? 0x52804016u : 0x52808016u, {0x52808016u, 0x52804016u, 0x52802016u}}; // CreateFxRenderTargetSetting h
        words[n++] = (game_code_word){main, 0x0520748u, shad_sz == 0 ? 0xf2c02015u : shad_sz == 1 ? 0xf2c04015u : 0xf2c08015u, {0xf2c08015u, 0xf2c04015u, 0xf2c02015u}}; // CreateFxRenderTargetSetting w
        words[n++] = (game_code_word){main, 0x0520684u, shad_sz == 2 ? 0xf9400268u : 0xb9400268u, {0xf9400268u, 0xb9400268u}}; // SetFxRenderTargetSetting load dofScale
        words[n++] = (game_code_word){main, 0x0520688u, shad_sz == 0 ? 0x52802009u : shad_sz == 1 ? 0x52804009u : 0xb9400a69u, {0xb9400a69u, 0x52804009u, 0x52802009u}}; // SetFxRenderTargetSetting 256/512 vs [x19,#8]
        words[n++] = (game_code_word){main, 0x052068cu, shad_sz == 2 ? 0xb9001289u : 0xb9000a88u, {0xb9001289u, 0xb9000a88u}}; // SetFxRenderTargetSetting store dofScale
        words[n++] = (game_code_word){main, 0x0520690u, shad_sz == 2 ? 0xf9000688u : 0x2901a689u, {0xf9000688u, 0x2901a689u}}; // SetFxRenderTargetSetting stp vs str x8
        words[n++] = (game_code_word){main, 0x166bc1cu, shad_sz == 0 ? 0x52802008u : shad_sz == 1 ? 0x52804008u : 0xb9400428u, {0xb9400428u, 0x52804008u, 0x52802008u}}; // FxRenderTargetSetting cb width compare
        words[n++] = (game_code_word){main, 0x166bc2cu, shad_sz == 0 ? 0x52802008u : shad_sz == 1 ? 0x52804008u : 0xb9400828u, {0xb9400828u, 0x52804008u, 0x52802008u}}; // FxRenderTargetSetting cb height compare
        // 9. Local point/spot light cuts (keep IBL, reflection probes, and directional specular intact so dark areas keep true blacks).
        words[n++] = (game_code_word){main, 0x174e22cu, !lights_on ? 0x2a1f03e8u : 0x39404108u, {0x39404108u, 0x2a1f03e8u}}; // FxRenderOption->enableLocalLight=0 on Low (skips tile point-light loop)
        words[n++] = (game_code_word){main, 0x174ce58u, lights_sh ? 0xb9401508u : 0x2a1f03e8u, {0xb9401508u, 0x2a1f03e8u}}; // FxRenderOption->localLightShadowCount=0 on Low/Med
        if (shadow_v110) {
            static const uint32_t shadow_q_v110[71] = {
                0x1790a58u, 0x1790ebcu, 0x1792884u, 0x1773518u, 0x176b330u, 0x176c0fcu, 0x172c54cu, 0x172c61cu,
                0x17ae92cu, 0x17ae93cu, 0x176b324u, 0x176b538u, 0x176b6c8u, 0x1785bc8u, 0x172c530u, 0x179d5dcu,
                0x172c0d4u, 0x172c104u, 0x1785ba4u, 0x1313628u, 0x1764484u, 0x17895d4u, 0x17895f0u, 0x177d798u,
                0x172ae38u, 0x172b46cu, 0x1783288u, 0x1703a58u, 0x172fe20u, 0x172fe30u, 0x17cbd0cu, 0x17cbd28u,
                0x17cbd2cu, 0x17cc244u, 0x17cc27cu, 0x17cc280u, 0x17ce7bcu, 0x17cef20u, 0x178217cu, 0x17cf024u,
                0x17cf018u, 0x17cefe0u, 0x17cefe4u, 0x17cf0c0u, 0x17d2e3cu, 0x17c7a0cu, 0x17bed4cu, 0x17bed68u,
                0x17bed6cu, 0x17bf06cu, 0x17bf094u, 0x17bf098u, 0x17c0f14u, 0x17c0f3cu, 0x17c0f44u, 0x17c0f50u,
                0x17c2950u, 0x17c2970u, 0x17c2974u, 0x131f394u, 0x131f39cu, 0x55c810u, 0x55c818u, 0x55c754u,
                0x55c758u, 0x55c75cu, 0x55c760u, 0x170222cu, 0x170223cu, 0x17e48bcu, 0x17e34d8u,
            };
            for (unsigned i = 0; i < 71 && i < n; i++) words[i].off = shadow_q_v110[i];
        }
        if (!game_code_apply_words(words, n, preset)) return;
        LOG("[quality] applied verified Shadow graphics preset: %s (bloom=%s, ssao=%s, refl=%s, lights=%s, fog=%s, shadows=%s)",
            names[preset], bloom_on ? "on" : "off", ssao_on ? "on" : "off",
            refl_p == 2 ? "full" : refl_p == 1 ? "planar" : "off",
            lights_on ? "on" : "off", fog_on ? "on" : "off",
            !shad_on ? "off" : shad_sz == 0 ? "256x256" : shad_sz == 1 ? "512x512" : "1024x1024");
    } else {
        int sn_shad = ov_shad >= 0 ? (ov_shad <= 1 ? 0 : ov_shad == 2 ? 1 : 2) : preset;
        int sn_blur = ov_ssao >= 0 ? (ov_ssao != 0) : (preset == 2);
        int sn_fxaa = ov_planar >= 0 ? (ov_planar != 0) : (ov_refl >= 0 ? (ov_refl != 0) : (preset >= 1));
        int sn_fog  = ov_scatter >= 0 ? (ov_scatter != 0) : (ov_fog >= 0 ? (ov_fog != 0) : (preset >= 1));
        // Sonic Generations (main cf18321e v1.00 / d91c6750 v1.10): shadow map size, g_BlurRate motion/boost blur, g_UseFXAA, and g_LightScatteringMode.
        if (sonic_v0) {
            words[n++] = (game_code_word){main, 0x2282c30u, sn_shad == 0 ? 0x52800029u : sn_shad == 1 ? 0x52800049u : 0xb95fc289u, {0xb95fc289u, 0x52800049u, 0x52800029u}};
        }
        words[n++] = (game_code_word){main, sonic_v110 ? 0x228adc4u : 0x228a8e4u, sn_blur ? 0x0d408180u : 0xd503201fu, {0x0d408180u, 0xd503201fu}};
        words[n++] = (game_code_word){main, sonic_v110 ? 0x228b650u : 0x228b170u, !sn_fxaa ? 0x2a1f03ecu : 0x3956818cu, {0x3956818cu, 0x2a1f03ecu}};
        words[n++] = (game_code_word){main, sonic_v110 ? 0x2287488u : 0x2286fa8u, !sn_fog ? 0xd503201fu : 0x6e040420u, {0x6e040420u, 0xd503201fu}}; // g_LightScatteringMode = 0.0f on Low
        if (!game_code_apply_words(words, n, preset)) return;
        LOG("[quality] applied verified Sonic graphics preset: %s (shadows=%s, blur=%s, fxaa=%s, scatter=%s)",
            names[preset], sn_shad == 0 ? "512x512" : sn_shad == 1 ? "1024x1024" : "2048x2048",
            sn_blur ? "on" : "off", sn_fxaa ? "on" : "off", sn_fog ? "on" : "off");
    }
}

void load_modules(const char *dir, const char **names, int n) {
    // Map everything and parse the symbol tables first, then relocate all at once (cross-module symbols must all be in place first)
    // DM_BOOTPROF: breakdown of ① host loading (milliseconds), to set the upper bound for ③ pre-relocation / mmap
    uint64_t t0 = now_ns(), tm = 0, tp = 0, tg = 0, tr = 0, t;
    for (int i = 0; i < n; i++) {
        module_t *m = &g_mod[i];
        strlcpy(m->name, names[i], sizeof m->name);
        read_layout(m, dir);
    }
    create_keys();
    for (int i = 0; i < n; i++) {
        module_t *m = &g_mod[i];
        t = now_ns(); map_image(m, dir); tm += now_ns() - t;   // On return the code area is already read-only+execute; from here on the loader only writes data
        if (!i) tsd_check();
        t = now_ns(); parse_dynamic(m); tp += now_ns() - t;
        t = now_ns(); register_gates(m, dir); tg += now_ns() - t;
        LOG("%s: base %p size %#zx", names[i], m->base, m->size);
        m->loaded = 1; g_loaded[g_nloaded++] = m; g_nmod++;
    }
    force_init();
    t = now_ns(); for (int i = 0; i < g_nmod; i++) relocate(&g_mod[i]); tr = now_ns() - t;
    force_check();
    { const char *fps = getenv("DM_GAMEPATCH_FPS"); if (fps && *fps) dm_game_fps_patch(atoi(fps)); }
    { const char *ew = getenv("DM_GAME_RENDER_WIDTH"), *eh = getenv("DM_GAME_RENDER_HEIGHT"); if (ew && eh) dm_game_render_patch(atoi(ew), atoi(eh)); }
    { const char *q = getenv("DM_SXS_QUALITY");
      if (q && *q) {
          int qp = !strcmp(q, "low") || !strcmp(q, "perf") ? 0
                 : !strcmp(q, "med") || !strcmp(q, "medium") ? 1
                 : !strcmp(q, "high") ? 2 : atoi(q);
          dm_game_quality_patch(qp < 0 ? 0 : qp > 2 ? 2 : qp);
      } }
    { const char *pl = getenv("DM_PAD_LABEL"); if (!pl) pl = getenv("DM_PAD_XBOX");
      if (pl && atoi(pl) != 0) dm_game_pad_layout_patch(1); }
    preload_nros(dir);   // mapped now, relocated when the game loads them (hle_ro.c)
    { void hlecount_seal(void); hlecount_seal(); }   // DM_HLECOUNT: relocation done, seal the counting stub pages as read-only executable
    if (getenv("DM_SYMCHECK")) LOG("DM_SYMCHECK: %lu symbol lookups at load time, hash and linear disagree %lu", g_symchk_n, g_symchk_bad);
    if (g_flag.bootprof) LOG("① breakdown: mapping (read + copy + seal pages) %.1f ms, dynamic section parsing %.1f ms, gate registration %.1f ms, relocation + forced takeover %.1f ms, total %.1f ms",
                             tm / 1e6, tp / 1e6, tg / 1e6, tr / 1e6, (now_ns() - t0) / 1e6);
}

// Plays the role of rtld's InitModules (rtld+0x830): call each module's DT_INIT in forward order of the load list.
// The timing is decided by nn::init::Start: after nninitStartup and _init_libc2, before nnMain (the 4th argument callback of Start).
void run_module_inits(void) {
    for (int i = 0; i < g_nmod; i++) {
        module_t *m = &g_mod[i];
        if (!m->init || m->nro) continue;   // an NRO's init runs when the game loads it (hle_ro.c)
        LOG("%s: DT_INIT +%#llx (init_array %llu entries)", m->name, m->init, m->init_arraysz / 8);
        ((void (*)(void))(m->base + m->init))();
    }
}

extern __attribute__((weak)) void vk_tex_pad_layout_changed(void);

typedef struct { module_t *m; uint32_t off, want, stock, alt; } game_rodata_word;

static int game_rodata_apply_words(const game_rodata_word *w, unsigned n, int tag) {
    uint8_t *pages[64]; unsigned np = 0;
    if (!n) return 0;
    for (unsigned i = 0; i < n; i++) {
        if (!w[i].m || (uint64_t)w[i].off + 4 > w[i].m->size) {
            LOG("[patch] refused rodata request %d: %s+%#x out of range", tag, w[i].m ? w[i].m->name : "?", w[i].off);
            return 0;
        }
        uint32_t cur; memcpy(&cur, w[i].m->base + w[i].off, sizeof cur);
        int match = (cur == w[i].want || cur == w[i].stock || cur == w[i].alt);
        if (!match) {
            LOG("[patch] refused rodata request %d: %s+%#x has unexpected value %#x", tag, w[i].m->name, w[i].off, cur);
            return 0;
        }
        uint8_t *page = (uint8_t *)((uintptr_t)(w[i].m->base + w[i].off) & ~(uintptr_t)0x3fff);
        unsigned j; for (j = 0; j < np && pages[j] != page; j++);
        if (j == np) {
            if (np == sizeof pages / sizeof pages[0]) return 0;
            pages[np++] = page;
        }
    }
    unsigned made = 0;
    for (; made < np; made++) if (mprotect(pages[made], 0x4000, PROT_READ | PROT_WRITE)) break;
    if (made != np) {
        while (made) mprotect(pages[--made], 0x4000, PROT_READ);
        LOG("[patch] could not open guest rodata pages for request %d", tag);
        return 0;
    }
    for (unsigned i = 0; i < n; i++) __atomic_store_n((uint32_t *)(void *)(w[i].m->base + w[i].off), w[i].want, __ATOMIC_RELEASE);
    int ok = 1;
    for (unsigned i = 0; i < np; i++) if (mprotect(pages[i], 0x4000, PROT_READ)) ok = 0;
    if (!ok) LOG("[RED] [patch] guest rodata page could not be restored RO");
    return ok;
}

typedef struct { uint8_t *page; int executable; } game_pad_page;

// Validate the full Sonic UI/input patch before changing any guest memory, then
// open all required pages together. This keeps prompts and action tables in sync
// if one instruction or rodata value no longer matches the known game build.
static int game_pad_apply_words(game_code_word *code, unsigned ncode,
                                game_rodata_word *data, unsigned ndata, int mode) {
    game_pad_page pages[64]; unsigned np = 0;
    if (!ncode || !ndata) return 0;
    for (unsigned kind = 0; kind < 2; kind++) {
        unsigned n = kind ? ndata : ncode;
        for (unsigned i = 0; i < n; i++) {
            module_t *m; uint32_t off, cur; int match = 0, executable = !kind;
            if (!kind) {
                game_code_word *w = &code[i]; m = w->m; off = w->off;
                if (!m || (uint64_t)off + 4 > m->text_end) {
                    LOG("[patch] refused button layout %d: %s+%#x out of code range", mode, m ? m->name : "?", off);
                    return 0;
                }
                memcpy(&cur, m->base + off, sizeof cur);
                match = cur == w->want;
                for (unsigned j = 0; !match && j < sizeof w->was / sizeof w->was[0]; j++)
                    if (w->was[j] && cur == w->was[j]) match = 1;
            } else {
                game_rodata_word *w = &data[i]; m = w->m; off = w->off;
                if (!m || (uint64_t)off + 4 > m->size) {
                    LOG("[patch] refused button layout %d: %s+%#x out of data range", mode, m ? m->name : "?", off);
                    return 0;
                }
                memcpy(&cur, m->base + off, sizeof cur);
                match = cur == w->want || cur == w->stock || cur == w->alt;
            }
            if (!match) {
                LOG("[patch] refused button layout %d: %s+%#x has unexpected %s %#x", mode, m->name, off, kind ? "data" : "instruction", cur);
                return 0;
            }
            uint8_t *page = (uint8_t *)((uintptr_t)(m->base + off) & ~(uintptr_t)0x3fff);
            unsigned j; for (j = 0; j < np && pages[j].page != page; j++);
            if (j == np) {
                if (np == sizeof pages / sizeof pages[0]) {
                    LOG("[patch] too many pages for button layout %d", mode);
                    return 0;
                }
                pages[np++] = (game_pad_page){page, executable};
            } else if (executable) pages[j].executable = 1;
        }
    }
    unsigned opened = 0;
    for (; opened < np; opened++) {
        int prot = PROT_READ | PROT_WRITE | (pages[opened].executable ? PROT_EXEC : 0);
        if (mprotect(pages[opened].page, 0x4000, prot)) break;
    }
    if (opened != np) {
        while (opened) {
            game_pad_page *p = &pages[--opened];
            mprotect(p->page, 0x4000, PROT_READ | (p->executable ? PROT_EXEC : 0));
        }
        LOG("[patch] could not open all pages for button layout %d", mode);
        return 0;
    }
    for (unsigned i = 0; i < ndata; i++)
        __atomic_store_n((uint32_t *)(void *)(data[i].m->base + data[i].off), data[i].want, __ATOMIC_RELEASE);
    for (unsigned i = 0; i < ncode; i++) {
        __atomic_store_n((uint32_t *)(void *)(code[i].m->base + code[i].off), code[i].want, __ATOMIC_RELEASE);
        __builtin___clear_cache((char *)(code[i].m->base + code[i].off), (char *)(code[i].m->base + code[i].off + 4));
    }
    int ok = 1;
    for (unsigned i = 0; i < np; i++)
        if (mprotect(pages[i].page, 0x4000, PROT_READ | (pages[i].executable ? PROT_EXEC : 0))) ok = 0;
    if (!ok) LOG("[RED] [patch] button-layout pages could not all be restored read-only");
    return ok;
}

int dm_game_pad_layout_patch(int xbox) {
    module_t *main = NULL;
    for (int i = 0; i < g_nmod; i++) if (!strcmp(g_mod[i].name, "main")) { main = &g_mod[i]; break; }
    if (!main) return 0;
    int shadow_v0 = !strcmp(main->build_id, "29245e5bfa9bc355b168da16e9346b2a");
    int shadow_v110 = !strcmp(main->build_id, "c8cdbfd621a6b29b9ddfa452d2ca705e");
    if (shadow_v0 || shadow_v110) {
        game_code_word w = {main, shadow_v110 ? 0x64cd70u : 0x60d710u, xbox ? 0x12197908u : 0x321a0108u, {0x321a0108u, 0x12197908u}};
        if (!game_code_apply_words(&w, 1, xbox ? 1 : 0)) return -1;
        if (shadow_v0 && main->size > 0x2a224f8u) {
            uint8_t **slot = *(uint8_t ***)(main->base + 0x2a224f0u);
            if (slot && *slot) {
                if (xbox) (*slot)[24] &= (uint8_t)~0x40u;
                else (*slot)[24] |= 0x40u;
            }
        }
        LOG("[input] applied Shadow UI confirm/cancel layout: %s", xbox ? "Xbox (Bottom=Confirm, Right=Cancel)" : "Nintendo (Right=Confirm, Bottom=Cancel)");
        if (vk_tex_pad_layout_changed) vk_tex_pad_layout_changed();
        return 1;
    } else if (!strcmp(main->build_id, "cf18321e388fe490cdf35e548c70716f") || !strcmp(main->build_id, "d91c67509c6aed8d949e33c6b1aee307")) {
        int sonic_v110 = !strcmp(main->build_id, "d91c67509c6aed8d949e33c6b1aee307");
        static const struct { uint32_t off, orig; } sonic_icon_sites[] = {
            {0x0eb636cu, 0x39407d08u}, {0x0eda778u, 0x39407d08u}, {0x0f07cd0u, 0x39407d08u}, {0x0f141ccu, 0x39407d08u},
            {0x0f33ba8u, 0x39407d08u}, {0x0f72778u, 0x39407d08u}, {0x0f72890u, 0x39407d08u}, {0x0f729a4u, 0x39407d08u},
            {0x0f72ac0u, 0x39407d08u}, {0x0f72bd4u, 0x39407d08u}, {0x0f72cf0u, 0x39407d08u}, {0x0f779e8u, 0x39407d08u},
            {0x0fea8ecu, 0x39407d08u}, {0x100d35cu, 0x39407d08u}, {0x100dbe4u, 0x39407d08u}, {0x10259a0u, 0x39407d08u},
            {0x1029ff0u, 0x39407d08u}, {0x19aabfcu, 0x39407d08u}, {0x19aad18u, 0x39407d08u}, {0x19aafecu, 0x39407d08u},
            {0x19ab54cu, 0x39407d08u}, {0x19ab700u, 0x39407d08u}, {0x19ab8a4u, 0x39407d08u}, {0x19aba10u, 0x39407d08u},
            {0x19abbd4u, 0x39407d08u}, {0x19abd04u, 0x39407d08u}, {0x19abe98u, 0x39407d08u}, {0x19b255cu, 0x39407d08u},
            {0x1db5b08u, 0x39407d28u}, {0x1db5c38u, 0x39407d28u}, {0x1db63b8u, 0x39407d28u}, {0x1db66b8u, 0x39407d28u},
            {0x1eb3134u, 0x39407d08u}, {0x1eb3190u, 0x39407d08u}, {0x1eb38f4u, 0x39407d08u}, {0x1ebe4c4u, 0x39407d08u},
            {0x1ebf690u, 0x39407d08u}, {0x1ebf6ecu, 0x39407d08u}, {0x1ec283cu, 0x39407d08u}, {0x2195040u, 0x39407d08u},
        };
        static const struct { uint32_t off, orig; } sonic_icon_sites_v110[] = {
            {0x0eb636cu, 0x39407d08u}, {0x0eda778u, 0x39407d08u}, {0x0f07cd0u, 0x39407d08u}, {0x0f141ccu, 0x39407d08u},
            {0x0f33ba8u, 0x39407d08u}, {0x0f72778u, 0x39407d08u}, {0x0f72890u, 0x39407d08u}, {0x0f729a4u, 0x39407d08u},
            {0x0f72ac0u, 0x39407d08u}, {0x0f72bd4u, 0x39407d08u}, {0x0f72cf0u, 0x39407d08u}, {0x0f779e8u, 0x39407d08u},
            {0x0fea90cu, 0x39407d08u}, {0x100d37cu, 0x39407d08u}, {0x100dc04u, 0x39407d08u}, {0x10259c0u, 0x39407d08u},
            {0x102a010u, 0x39407d08u}, {0x19ab25cu, 0x39407d08u}, {0x19ab378u, 0x39407d08u}, {0x19ab64cu, 0x39407d08u},
            {0x19abbacu, 0x39407d08u}, {0x19abd60u, 0x39407d08u}, {0x19abf04u, 0x39407d08u}, {0x19ac234u, 0x39407d08u},
            {0x19ac364u, 0x39407d08u}, {0x19b2bbcu, 0x39407d08u}, {0x1eb3994u, 0x39407d08u}, {0x1eb39f0u, 0x39407d08u},
            {0x1eb4174u, 0x39407d08u}, {0x1ebee84u, 0x39407d08u}, {0x1ec0050u, 0x39407d08u}, {0x1ec00acu, 0x39407d08u},
            {0x1ec31fcu, 0x39407d08u}, {0x2195510u, 0x39407d08u},
        };
        const unsigned n_icons = sonic_v110
            ? (unsigned)(sizeof sonic_icon_sites_v110 / sizeof sonic_icon_sites_v110[0])
            : (unsigned)(sizeof sonic_icon_sites / sizeof sonic_icon_sites[0]);
        game_code_word cwords[sizeof sonic_icon_sites / sizeof sonic_icon_sites[0] + 2];
        memset(cwords, 0, sizeof cwords);
        for (unsigned i = 0; i < n_icons; i++) {
            uint32_t ioff = sonic_v110 ? sonic_icon_sites_v110[i].off : sonic_icon_sites[i].off;
            uint32_t iorig = sonic_v110 ? sonic_icon_sites_v110[i].orig : sonic_icon_sites[i].orig;
            cwords[i].m = main;
            cwords[i].off = ioff;
            cwords[i].want = xbox ? 0x52800028u : iorig; // mov w8, #1 (Xbox) vs ldrb w8, [x*, #31]
            cwords[i].was[0] = iorig;
            cwords[i].was[1] = 0x52800028u;
        }
        // Boot init (InputConfig[31] = 1 Xbox vs 5 Switch) and Options reset-to-default (byte 31).
        cwords[n_icons] = (game_code_word){main, sonic_v110 ? 0x01db5454u : 0x01db4c84u, xbox ? 0x72a6402bu : 0x72a640abu, {0x72a640abu, 0x72a6402bu}};
        cwords[n_icons + 1] = (game_code_word){main, sonic_v110 ? 0x01eb1740u : 0x01eb0ee0u, xbox ? 0x52802008u : 0x5280a008u, {0x5280a008u, 0x52802008u}};
        static const struct { uint32_t off, stock, xb; } sonic_ro_entries[] = {
            // bitmask_table (0x257ffd4..0x257ffe0): A=1, B=2, X=8, Y=16 <-> Xbox Bottom=2, Right=1, Left=16, Top=8
            {0x257ffd4u, 1u, 2u}, {0x257ffd8u, 2u, 1u}, {0x257ffdcu, 8u, 16u}, {0x257ffe0u, 16u, 8u},
            // table0 (Standard): Jump(0), Homing(1), Stomp/Slide(2), Light Dash(3)
            {0x257fb2cu, 1u, 0u}, {0x257fb3cu, 3u, 2u}, {0x257fb4cu, 0u, 1u}, {0x257fb5cu, 2u, 3u},
            // table1 (Classic): Jump(0), Homing(1), Stomp/Slide(2), Light Dash(3), Classic Boost(4)
            {0x257fda4u, 1u, 0u}, {0x257fdb4u, 1u, 0u}, {0x257fdc4u, 0u, 1u}, {0x257fdd4u, 2u, 3u}, {0x257fde4u, 3u, 2u},
        };
        static int g_sonic_boot_xbox = -1;
        if (g_sonic_boot_xbox < 0) g_sonic_boot_xbox = xbox ? 1 : 0;
        game_rodata_word rwords[sizeof sonic_ro_entries / sizeof sonic_ro_entries[0]];
        memset(rwords, 0, sizeof rwords);
        uint32_t ro_delta = sonic_v110 ? 0x10a0u : 0u;
        for (unsigned i = 0; i < sizeof sonic_ro_entries / sizeof sonic_ro_entries[0]; i++) {
            rwords[i].m = main;
            rwords[i].off = sonic_ro_entries[i].off + ro_delta;
            rwords[i].want = g_sonic_boot_xbox ? sonic_ro_entries[i].xb : sonic_ro_entries[i].stock;
            rwords[i].stock = sonic_ro_entries[i].stock;
            rwords[i].alt = sonic_ro_entries[i].xb;
        }
        if (!game_pad_apply_words(cwords, n_icons + 2,
                                  rwords, sizeof rwords / sizeof rwords[0], xbox ? 1 : 0)) return -1;
        LOG("[input] applied Sonic UI prompts & controls layout: %s", xbox ? "Xbox (Bottom=Confirm/Jump, Right=Cancel/Stomp)" : "Nintendo (Right=Confirm, Bottom=Jump)");
        if (vk_tex_pad_layout_changed) vk_tex_pad_layout_changed();
        return 1;
    }
    LOG("[input] no native face-button patch for main build %s; applying the generic overlay setting only", main->build_id);
    return 0;
}
