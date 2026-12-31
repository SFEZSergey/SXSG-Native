#include "nvn_bc.h"
#include <limits.h>
#include <pthread.h>
#include <string.h>

#define BCDEC_STATIC
#define BCDEC_BC4BC5_PRECISE
#define BCDEC_IMPLEMENTATION
#include "../../third_party/bcdec/bcdec.h"

unsigned nvn_bc_pixel_size(int f) {
    if (f < 0x41 || f > 0x50) return 0;
    return f == 0x49 || f == 0x4a ? 1 : f == 0x4b || f == 0x4c ? 2 : f >= 0x4f ? 8 : 4;
}
unsigned nvn_bc_block_size(int f) {
    if (!nvn_bc_pixel_size(f)) return 0;
    return f == 0x41 || f == 0x42 || f == 0x45 || f == 0x46 || f == 0x49 || f == 0x4a ? 8 : 16;
}
// Validate with divisions before any pitch multiplication or pointer arithmetic.
static int fits(size_t size, size_t row, size_t slice, size_t bytes, unsigned rows, unsigned depth) {
    if (row < bytes || !rows || !depth || row > SIZE_MAX / rows || slice < row * rows) return 0;
    return slice <= SIZE_MAX / depth && size >= (size_t)(depth - 1) * slice + (size_t)(rows - 1) * row + bytes;
}

typedef struct {
    int f;
    unsigned w, h, z, nx, ny, y0, y1, pixel, block;
    const uint8_t *src; size_t src_row, src_slice;
    uint8_t *dst; size_t dst_row, dst_slice;
} bc_job_t;

static void decode_rows(const bc_job_t *j) {
    int f = j->f;
    unsigned y0 = j->y0, y1 = j->y1, nx = j->nx, z = j->z;
    size_t src_row = j->src_row, dst_row = j->dst_row;
    const uint8_t *src_base = j->src + (size_t)z * j->src_slice;
    uint8_t *dst_base = j->dst + (size_t)z * j->dst_slice;
    int bc1_opaque = (f == 0x41 || f == 0x45);

    for (unsigned y = y0; y < y1; y++) {
        unsigned rows = j->h - y * 4 < 4 ? j->h - y * 4 : 4;
        const uint8_t *srow = src_base + (size_t)y * src_row;
        uint8_t *drow = dst_base + (size_t)y * 4 * dst_row;
        for (unsigned x = 0; x < nx; x++) {
            const uint8_t *blk = srow + (size_t)x * j->block;
            unsigned cols = j->w - x * 4 < 4 ? j->w - x * 4 : 4;
            if (cols == 4 && rows == 4 && f < 0x4f && dst_row <= (size_t)INT_MAX) {
                uint8_t *dp = drow + (size_t)x * 4 * j->pixel;
                switch (f) {
                case 0x41: case 0x42: case 0x45: case 0x46: bcdec_bc1(blk, dp, (int)dst_row); break;
                case 0x43: case 0x47: bcdec_bc2(blk, dp, (int)dst_row); break;
                case 0x44: case 0x48: bcdec_bc3(blk, dp, (int)dst_row); break;
                case 0x49: case 0x4a: bcdec_bc4(blk, dp, (int)dst_row, f == 0x4a); break;
                case 0x4b: case 0x4c: bcdec_bc5(blk, dp, (int)dst_row, f == 0x4c); break;
                case 0x4d: case 0x4e: bcdec_bc7(blk, dp, (int)dst_row); break;
                }
                if (bc1_opaque) {
                    for (unsigned r = 0; r < 4; r++) {
                        uint8_t *rp = dp + (size_t)r * dst_row;
                        rp[3] = 255; rp[7] = 255; rp[11] = 255; rp[15] = 255;
                    }
                }
                continue;
            }
            uint64_t out[16] = {0};
            switch (f) {
            case 0x41: case 0x42: case 0x45: case 0x46: bcdec_bc1(blk, out, 16); break;
            case 0x43: case 0x47: bcdec_bc2(blk, out, 16); break;
            case 0x44: case 0x48: bcdec_bc3(blk, out, 16); break;
            case 0x49: case 0x4a: bcdec_bc4(blk, out, 4, f == 0x4a); break;
            case 0x4b: case 0x4c: bcdec_bc5(blk, out, 8, f == 0x4c); break;
            case 0x4d: case 0x4e: bcdec_bc7(blk, out, 16); break;
            case 0x4f: case 0x50: {
                uint16_t rgb[48]; bcdec_bc6h_half(blk, rgb, 12, f == 0x4f);
                uint16_t *rgba = (uint16_t *)out;
                for (unsigned i = 0; i < 16; i++) {
                    memcpy(rgba + 4 * i, rgb + 3 * i, 6); rgba[4 * i + 3] = 0x3c00; // alpha 1
                }
                break;
            }
            }
            if (bc1_opaque) for (unsigned i = 0; i < 16; i++) ((uint8_t *)out)[4 * i + 3] = 255;
            uint8_t *dp = drow + (size_t)x * 4 * j->pixel;
            for (unsigned r = 0; r < rows; r++)
                memcpy(dp + (size_t)r * dst_row, (uint8_t *)out + (size_t)r * 4 * j->pixel, (size_t)cols * j->pixel);
        }
    }
}

// Persistent 3-worker pool shared by CPU BC decode and BC->ASTC/EAC transcode.
enum { BC_POOL_WORKERS = 3 };
typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv_work, cv_done;
    pthread_t th[BC_POOL_WORKERS];
    int inited, nworkers;
    uint64_t gen;
    int pending;
    void (*fn)(uint32_t y0, uint32_t y1, void *ctx);
    void *ctx;
    uint32_t y0[BC_POOL_WORKERS], y1[BC_POOL_WORKERS];
} bc_pool_t;
static bc_pool_t g_bc_pool = { .mu = PTHREAD_MUTEX_INITIALIZER, .cv_work = PTHREAD_COND_INITIALIZER, .cv_done = PTHREAD_COND_INITIALIZER };

static void *bc_pool_worker(void *arg) {
    int id = (int)(intptr_t)arg;
#ifdef __ANDROID__
    extern __attribute__((weak)) void dm_perf_guest_thread(void);
    if (dm_perf_guest_thread) dm_perf_guest_thread();
#endif
    uint64_t seen = 0;
    for (;;) {
        pthread_mutex_lock(&g_bc_pool.mu);
        while (g_bc_pool.gen == seen) pthread_cond_wait(&g_bc_pool.cv_work, &g_bc_pool.mu);
        seen = g_bc_pool.gen;
        void (*fn)(uint32_t, uint32_t, void *) = g_bc_pool.fn;
        void *ctx = g_bc_pool.ctx;
        uint32_t a = g_bc_pool.y0[id], b = g_bc_pool.y1[id];
        pthread_mutex_unlock(&g_bc_pool.mu);
        if (fn && b > a) fn(a, b, ctx);
        pthread_mutex_lock(&g_bc_pool.mu);
        if (--g_bc_pool.pending == 0) pthread_cond_signal(&g_bc_pool.cv_done);
        pthread_mutex_unlock(&g_bc_pool.mu);
    }
    return NULL;
}

static void bc_pool_init_locked(void) {
    if (g_bc_pool.inited) return;
    g_bc_pool.inited = 1;
    for (int i = 0; i < BC_POOL_WORKERS; i++) {
        if (!pthread_create(&g_bc_pool.th[i], NULL, bc_pool_worker, (void *)(intptr_t)i)) {
            pthread_detach(g_bc_pool.th[i]);
            g_bc_pool.nworkers++;
        }
    }
}

void nvn_bc_parallel_for(uint32_t ny, void (*fn)(uint32_t y0, uint32_t y1, void *ctx), void *ctx) {
    if (!fn || ny == 0) return;
    if (ny < 8) { fn(0, ny, ctx); return; }
    static pthread_mutex_t call_mu = PTHREAD_MUTEX_INITIALIZER;
    if (pthread_mutex_trylock(&call_mu) != 0) { fn(0, ny, ctx); return; }
    pthread_mutex_lock(&g_bc_pool.mu);
    bc_pool_init_locked();
    int nw = g_bc_pool.nworkers;
    if (nw <= 0) {
        pthread_mutex_unlock(&g_bc_pool.mu);
        pthread_mutex_unlock(&call_mu);
        fn(0, ny, ctx);
        return;
    }
    int ntot = nw + 1;
    g_bc_pool.fn = fn;
    g_bc_pool.ctx = ctx;
    for (int i = 0; i < nw; i++) {
        g_bc_pool.y0[i] = (ny * (uint32_t)i) / (uint32_t)ntot;
        g_bc_pool.y1[i] = (ny * (uint32_t)(i + 1)) / (uint32_t)ntot;
    }
    uint32_t my0 = (ny * (uint32_t)nw) / (uint32_t)ntot;
    g_bc_pool.pending = nw;
    g_bc_pool.gen++;
    pthread_cond_broadcast(&g_bc_pool.cv_work);
    pthread_mutex_unlock(&g_bc_pool.mu);

    if (ny > my0) fn(my0, ny, ctx);

    pthread_mutex_lock(&g_bc_pool.mu);
    while (g_bc_pool.pending > 0) pthread_cond_wait(&g_bc_pool.cv_done, &g_bc_pool.mu);
    pthread_mutex_unlock(&g_bc_pool.mu);
    pthread_mutex_unlock(&call_mu);
}

static void decode_rows_range(uint32_t y0, uint32_t y1, void *ctx) {
    bc_job_t j = *(const bc_job_t *)ctx;
    j.y0 = y0; j.y1 = y1;
    decode_rows(&j);
}

int nvn_bc_decode(int f, unsigned w, unsigned h, unsigned d,
                  const void *src, size_t src_size, size_t src_row, size_t src_slice,
                  void *dst, size_t dst_size, size_t dst_row, size_t dst_slice) {
    unsigned pixel = nvn_bc_pixel_size(f), block = nvn_bc_block_size(f);
    if (!pixel || !src || !dst || !w || !h || !d || w > UINT_MAX - 3 || h > UINT_MAX - 3) return -1;
    unsigned nx = (w + 3) / 4, ny = (h + 3) / 4;
    if ((size_t)nx > SIZE_MAX / block || (size_t)w > SIZE_MAX / pixel ||
        !fits(src_size, src_row, src_slice, (size_t)nx * block, ny, d) ||
        !fits(dst_size, dst_row, dst_slice, (size_t)w * pixel, h, d)) return -1;
    int mt = (size_t)d * nx * ny >= 2048 && ny >= 8;
    for (unsigned z = 0; z < d; z++) {
        bc_job_t job = {f, w, h, z, nx, ny, 0, ny, pixel, block, src, src_row, src_slice, dst, dst_row, dst_slice};
        if (!mt) decode_rows(&job);
        else nvn_bc_parallel_for(ny, decode_rows_range, &job);
    }
    return 0;
}
