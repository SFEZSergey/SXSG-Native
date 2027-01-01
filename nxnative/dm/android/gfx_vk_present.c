// Android port, Vulkan backend: presentation (see gfx_vk.h).
// With a window (the app's ANativeWindow, dm_front_window): the game's swap chain texture is scaled into a Vulkan swapchain image (aspect kept, black borders) and
// presented with FIFO (vsync) pacing. Headless (dmhost from adb shell): frames are counted, and DM_VK_SHOT=n1,n2,... writes those presented frames as PPM files to
// DM_VK_SHOT_DIR (default DM_ROOT), which is how a run without a screen is checked.
#include "gfx_vk.h"
#include "dm_pacing.h"   // the frame-pacing policy
#include <android/native_window.h>
#include <jni.h>
#include <string.h>
#include <strings.h>
#include <math.h>
#include <sys/resource.h>
#include <time.h>
#include "overlay_layout.h"
#include "pixel_font.h"
#include "overlay_vert.spv.h"
#include "overlay_frag.spv.h"
#include "rot_vert.spv.h"
#include "rot_frag.spv.h"
#include "cas_vert.spv.h"
#include "cas_frag.spv.h"

__attribute__((weak)) ANativeWindow *dm_front_window(void) { return NULL; }
__attribute__((weak)) int dm_external_active(void) { return 0; }
static uint64_t g_presents;
// Vulkan present IDs include overlay redraws; only the game's tickets have a time for the NVN frame statistics.
enum { PRES_TIMES = 64 };
static struct { uint64_t ticket, ns; } g_pres_t[PRES_TIMES];
static struct { uint32_t id; uint64_t ticket; } g_pres_ids[PRES_TIMES];
static pthread_mutex_t g_pres_mu = PTHREAD_MUTEX_INITIALIZER;
static uint64_t g_pres_recorded;   // display times recorded so far (present_time_record): none after 240 presents with display timing on, the hand-over time stands in
static void present_time_begin(uint64_t ticket, uint64_t ns) {   // ns: the time to report now (no display times on this device), or 0 for the display's
    pthread_mutex_lock(&g_pres_mu);
    g_pres_t[ticket % PRES_TIMES] = (typeof(g_pres_t[0])){ticket, ns};
    pthread_mutex_unlock(&g_pres_mu);
}
static void present_time_map(uint32_t id, uint64_t ticket) {   // the present thread, under g_present_mu
    g_pres_ids[id % PRES_TIMES] = (typeof(g_pres_ids[0])){id, ticket};
}
static void present_time_record(uint32_t id, uint64_t ns) {   // the present thread, under g_present_mu
    typeof(g_pres_ids[0]) *m = &g_pres_ids[id % PRES_TIMES];
    if (m->id != id || !m->ticket || !ns) return;
    pthread_mutex_lock(&g_pres_mu);
    typeof(g_pres_t[0]) *p = &g_pres_t[m->ticket % PRES_TIMES];
    if (p->ticket == m->ticket) p->ns = ns;
    pthread_mutex_unlock(&g_pres_mu); g_pres_recorded++;
}
static void present_time_reset(void) {   // the old swapchain's pending results cannot describe the new one
    memset(g_pres_ids, 0, sizeof g_pres_ids);
    pthread_mutex_lock(&g_pres_mu); memset(g_pres_t, 0, sizeof g_pres_t); pthread_mutex_unlock(&g_pres_mu);
}
static double present_time_get(uint64_t ticket) {
    pthread_mutex_lock(&g_pres_mu);
    typeof(g_pres_t[0]) *p = &g_pres_t[ticket % PRES_TIMES];
    double t = ticket && p->ticket == ticket ? p->ns / 1e9 : 0;
    pthread_mutex_unlock(&g_pres_mu);
    return t;
}
static VkSurfaceKHR g_surf; static VkSwapchainKHR g_swap; static VkImage g_simg[8]; static uint32_t g_nsimg; static VkExtent2D g_sext; static VkFormat g_sfmt;
// The swapchain's format follows the window texture's sRGB-ness: a blit from an sRGB image into a UNORM one decodes to linear and stores that unencoded, which darkened the whole
// picture (Donkey Kong Country Returns HD presents RGBA8_SRGB, NVN format 0x38; issue #4). The Switch scans the window texture's bytes out as they are, and an SRGB -> SRGB blit
// decodes and encodes them again. UNORM games keep the UNORM swapchain. The overlay drawn after the blit is encoded too in an sRGB swapchain, so it shows a little lighter there
static VkFormat g_want = VK_FORMAT_R8G8B8A8_UNORM;
static VkSemaphore g_acq[8], g_done_sem[8]; static VkFence g_pfence[8]; static VkCommandPool g_ppool; static VkCommandBuffer g_pcb[8]; static uint32_t g_pi;
static ANativeWindow *g_win;
static VkImageView g_sview[8];
// Where the game's picture lies in the window (fractions: x, y, width, height; aspect kept, black borders around it), for the front end's touch points, which hle_touch.c
// takes relative to the picture: normalized by the whole window, a tap in Unpacking's 3040x1904 window (97 px borders) was off by up to 5% of the height
static _Atomic uint32_t g_pic[4] = {0, 0, 1u << 20, 1u << 20};
static void vk_pic_set(float x, float y, float w, float h) { atomic_store(&g_pic[0], (uint32_t)(x * (1 << 20))); atomic_store(&g_pic[1], (uint32_t)(y * (1 << 20))); atomic_store(&g_pic[2], (uint32_t)(w * (1 << 20))); atomic_store(&g_pic[3], (uint32_t)(h * (1 << 20))); }
void dm_picture_rect(float r[4]) { for (int i = 0; i < 4; i++) r[i] = (float)atomic_load(&g_pic[i]) / (1 << 20); }
__attribute__((weak)) int dm_overlay_visible(void) { return 0; }
__attribute__((weak)) float dm_overlay_scale(void) { return 1; }
__attribute__((weak)) void dm_overlay_knob(int stick, float *dx, float *dy) { (void)stick; *dx = *dy = 0; }
__attribute__((weak)) int64_t dm_overlay_pressed(int ctl, uint64_t bit) { (void)ctl; (void)bit; return 0; }
__attribute__((weak)) int dm_menu_state(void) { return -1; }
__attribute__((weak)) int dm_menu_audio_available(void) { return 0; }
__attribute__((weak)) int dm_overlay_fps(void) { return 0; }   // front_android.c: the pause menu's Show FPS
__attribute__((weak)) int dm_save_note(char *out, int cap) { if (cap > 0) out[0] = 0; return OVX_IDLE; }   // front_android.c: the save manager's rows
__attribute__((weak)) int dm_save_rows(ov_srow rows[OVM_ROWS]) { (void)rows; return 0; }
__attribute__((weak)) int dm_overlay_custom(int layout, int ctl, float *x, float *y, float *s) { (void)layout; (void)ctl; (void)x; (void)y; *s = 1; return 0; }
__attribute__((weak)) int dm_overlay_custom_ver(void) { return 0; }
__attribute__((weak)) int dm_overlay_hidden(int layout, int ctl) { (void)layout; (void)ctl; return 0; }
__attribute__((weak)) int dm_overlay_off(int layout, int ctl) { (void)layout; (void)ctl; return 0; }
__attribute__((weak)) float dm_overlay_opacity(void) { return 0.6f; }
__attribute__((weak)) int dm_overlay_layout(void) { return 0; }
__attribute__((weak)) int dm_text_entry(char *title, int tcap, char *text, int xcap, int *sel, int *shift) { (void)title; (void)tcap; (void)text; (void)xcap; (void)sel; (void)shift; return 0; }
static void pace_reset(void); static void cas_fb_drop(void); static void ov_fb_drop(void);
// Pre-rotation. A landscape window on a panel whose own orientation is portrait (the Retroid Pocket 5: 1080x1920, the window 1920x1080, currentTransform
// ROTATE_90) left the turn to Android's compositor, and its display hardware does not rotate such a layer: SurfaceFlinger composited it on the GPU every
// frame ("CLIENT", "ROT_90" in its layer table) and showed a new frame only every second vsync, 30 fps on screen whatever the game made. With the surface's
// rotation as the swapchain's preTransform the images are in the panel's orientation and the display shows them as they are: the frame is composed as before
// (blit and overlay) into an image in the window's orientation (g_rot.img), and one draw (shaders/rot.*) copies it turned into the swapchain image.
// DM_VK_PRETRANSFORM=0 (at the next swapchain) leaves the turn to the compositor; it needs dynamic rendering, else the compositor turns it as before
static VkSurfaceTransformFlagBitsKHR g_pre = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;   // the swapchain's preTransform
static VkExtent2D g_next;   // the swapchain images' extent: the window's (g_sext), or the panel's orientation when pre-rotated
static struct { VkImage img; VkDeviceMemory mem; VkImageView view; VkDescriptorSetLayout dsl; VkPipelineLayout layout; VkDescriptorPool pool; VkDescriptorSet set;
                VkSampler samp; VkPipeline pipe; VkFormat pfmt; } g_rot;
static void rot_drop_image(void) {
    if (g_rot.view) vkDestroyImageView(V.dev, g_rot.view, NULL);
    if (g_rot.img) vkDestroyImage(V.dev, g_rot.img, NULL);
    if (g_rot.mem) vkFreeMemory(V.dev, g_rot.mem, NULL);
    g_rot.view = VK_NULL_HANDLE; g_rot.img = VK_NULL_HANDLE; g_rot.mem = VK_NULL_HANDLE;
}
static void swap_destroy(void) {
    pace_reset();
    present_time_reset();
    if (g_swap) { vkDeviceWaitIdle(V.dev); cas_fb_drop(); ov_fb_drop(); for (uint32_t i = 0; i < g_nsimg; i++) if (g_sview[i]) { vkDestroyImageView(V.dev, g_sview[i], NULL); g_sview[i] = VK_NULL_HANDLE; }
                  vkDestroySwapchainKHR(V.dev, g_swap, NULL); g_swap = VK_NULL_HANDLE; rot_drop_image(); g_pre = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR; }
    if (g_surf) { vkDestroySurfaceKHR(V.inst, g_surf, NULL); g_surf = VK_NULL_HANDLE; }
}
// The objects of the rotated copy: the pipeline (once per swapchain format) and the image the frame is composed into (the window's size); 0 = not available
static int rot_setup(void) {
    if (!g_rot.dsl) {
        VkDescriptorSetLayoutBinding b = {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL};
        VkDescriptorSetLayoutCreateInfo li = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL, 0, 1, &b};
        VkPushConstantRange pr = {VK_SHADER_STAGE_VERTEX_BIT, 0, 6 * sizeof(float)};
        VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1}; VkDescriptorPoolCreateInfo pi = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, NULL, 0, 1, 1, &ps};
        VkSamplerCreateInfo si = {VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, NULL, 0, VK_FILTER_NEAREST, VK_FILTER_NEAREST, VK_SAMPLER_MIPMAP_MODE_NEAREST,
            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE};
        VkResult r = vkCreateDescriptorSetLayout(V.dev, &li, NULL, &g_rot.dsl);
        VkPipelineLayoutCreateInfo pl = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 1, &g_rot.dsl, 1, &pr};
        if (!r) r = vkCreatePipelineLayout(V.dev, &pl, NULL, &g_rot.layout);
        if (!r) r = vkCreateDescriptorPool(V.dev, &pi, NULL, &g_rot.pool);
        VkDescriptorSetAllocateInfo ai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, NULL, g_rot.pool, 1, &g_rot.dsl};
        if (!r) r = vkAllocateDescriptorSets(V.dev, &ai, &g_rot.set);
        if (!r) r = vkCreateSampler(V.dev, &si, NULL, &g_rot.samp);
        if (r) { VKRED_ONCE(110, "pre-rotation: descriptor set, layout or sampler: %d; the compositor turns the picture", r); return 0; }
    }
    if (g_rot.pfmt != g_sfmt) {
        if (g_rot.pipe) { vkDestroyPipeline(V.dev, g_rot.pipe, NULL); g_rot.pipe = VK_NULL_HANDLE; }
        VkShaderModule vm = VK_NULL_HANDLE, fm = VK_NULL_HANDLE;
        VkShaderModuleCreateInfo vc = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, sizeof rot_vert_spv, rot_vert_spv};
        VkShaderModuleCreateInfo fc = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, sizeof rot_frag_spv, rot_frag_spv};
        VkResult r = vkCreateShaderModule(V.dev, &vc, NULL, &vm); if (!r) r = vkCreateShaderModule(V.dev, &fc, NULL, &fm);
        VkPipelineShaderStageCreateInfo ss[2] = {{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main", NULL},
                                                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main", NULL}};
        VkPipelineVertexInputStateCreateInfo vi = {VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia = {VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, NULL, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, 0};
        VkPipelineViewportStateCreateInfo vs = {VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, NULL, 0, 1, NULL, 1, NULL};
        VkPipelineRasterizationStateCreateInfo rs = {VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, NULL, 0, 0, 0, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, 0, 0, 0, 0, 1};
        VkPipelineMultisampleStateCreateInfo ms = {VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, NULL, 0, VK_SAMPLE_COUNT_1_BIT};
        VkPipelineColorBlendAttachmentState ba = {0, 0, 0, 0, 0, 0, 0, 0xf};
        VkPipelineColorBlendStateCreateInfo cbs = {VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, NULL, 0, 0, 0, 1, &ba};
        VkDynamicState dyn[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR}; VkPipelineDynamicStateCreateInfo dy = {VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, NULL, 0, 2, dyn};
        VkPipelineRenderingCreateInfo rci = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, NULL, 0, 1, &g_sfmt};
        VkGraphicsPipelineCreateInfo ci = {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &rci, 0, 2, ss, &vi, &ia, NULL, &vs, &rs, &ms, NULL, &cbs, &dy, g_rot.layout, VK_NULL_HANDLE};
        if (!r) { vk_pipeline_cache_pipeline_begin(); r = vkCreateGraphicsPipelines(V.dev, V.pcache, 1, &ci, NULL, &g_rot.pipe); vk_pipeline_cache_pipeline_end(); }
        vk_pipeline_cache_changed();
        if (vm) vkDestroyShaderModule(V.dev, vm, NULL); if (fm) vkDestroyShaderModule(V.dev, fm, NULL);
        if (r) { g_rot.pipe = VK_NULL_HANDLE; VKRED_ONCE(111, "pre-rotation: pipeline for format %d: %d; the compositor turns the picture", g_sfmt, r); return 0; }
        g_rot.pfmt = g_sfmt;
    }
    rot_drop_image();
    VkImageCreateInfo ic = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, NULL, 0, VK_IMAGE_TYPE_2D, g_sfmt, {g_sext.width, g_sext.height, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, NULL, VK_IMAGE_LAYOUT_UNDEFINED};
    VkResult r = vkCreateImage(V.dev, &ic, NULL, &g_rot.img);
    VkMemoryRequirements rq = {0}; if (!r) vkGetImageMemoryRequirements(V.dev, g_rot.img, &rq);
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, rq.size, vk_mem_type(rq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0)};
    if (!r) r = vkAllocateMemory(V.dev, &ai, NULL, &g_rot.mem);
    if (!r) r = vkBindImageMemory(V.dev, g_rot.img, g_rot.mem, 0);
    VkImageViewCreateInfo vi = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, NULL, 0, g_rot.img, VK_IMAGE_VIEW_TYPE_2D, g_sfmt, {0}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    if (!r) r = vkCreateImageView(V.dev, &vi, NULL, &g_rot.view);
    if (r) { rot_drop_image(); VKRED_ONCE(112, "pre-rotation: the %ux%u image: %d; the compositor turns the picture", g_sext.width, g_sext.height, r); return 0; }
    VkDescriptorImageInfo ii = {g_rot.samp, g_rot.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet wr = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, g_rot.set, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ii};
    vkUpdateDescriptorSets(V.dev, 1, &wr, 0, NULL);
    return 1;
}
static struct {
    VkDescriptorSetLayout dsl; VkPipelineLayout layout; VkDescriptorPool pool;
    VkDescriptorSet set[9]; VkSampler samp; VkPipeline pipe[4]; VkFormat pfmt;
    VkRenderPass rp[2]; VkFormat rp_fmt;
    VkFramebuffer fb[8]; VkImageView fbview[8]; VkExtent2D fbext[8];
    VkImage mid_img; VkDeviceMemory mid_mem; VkImageView mid_view; VkFramebuffer mid_fb;
    VkExtent2D mid_ext; VkFormat mid_fmt;
} g_cas;
static void cas_mid_drop(void) {
    if (g_cas.mid_fb) { vkDestroyFramebuffer(V.dev, g_cas.mid_fb, NULL); g_cas.mid_fb = VK_NULL_HANDLE; }
    if (g_cas.mid_view) { vkDestroyImageView(V.dev, g_cas.mid_view, NULL); g_cas.mid_view = VK_NULL_HANDLE; }
    if (g_cas.mid_img) { vkDestroyImage(V.dev, g_cas.mid_img, NULL); g_cas.mid_img = VK_NULL_HANDLE; }
    if (g_cas.mid_mem) { vkFreeMemory(V.dev, g_cas.mid_mem, NULL); g_cas.mid_mem = VK_NULL_HANDLE; }
    g_cas.mid_ext = (VkExtent2D){0, 0}; g_cas.mid_fmt = VK_FORMAT_UNDEFINED;
}
static void cas_fb_drop(void) {
    for (int i = 0; i < 8; i++) {
        if (g_cas.fb[i]) vkDestroyFramebuffer(V.dev, g_cas.fb[i], NULL);
        g_cas.fb[i] = VK_NULL_HANDLE; g_cas.fbview[i] = VK_NULL_HANDLE; g_cas.fbext[i] = (VkExtent2D){0, 0};
    }
    cas_mid_drop();
}
static VkRenderPass cas_rp(int clear) {
    int idx = clear ? 1 : 0;
    if (g_cas.rp[idx] && g_cas.rp_fmt == g_sfmt) return g_cas.rp[idx];
    if (g_cas.rp_fmt != g_sfmt) {
        cas_fb_drop();
        for (int i = 0; i < 2; i++) if (g_cas.rp[i]) { vkDestroyRenderPass(V.dev, g_cas.rp[i], NULL); g_cas.rp[i] = VK_NULL_HANDLE; }
        g_cas.rp_fmt = g_sfmt;
    }
    VkAttachmentDescription a = {0, g_sfmt, VK_SAMPLE_COUNT_1_BIT,
        clear ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_STORE,
        VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE,
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference r = {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sp = {0, VK_PIPELINE_BIND_POINT_GRAPHICS, 0, NULL, 1, &r, NULL, NULL, 0, NULL};
    VkRenderPassCreateInfo ci = {VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, NULL, 0, 1, &a, 1, &sp, 0, NULL};
    if (vkCreateRenderPass(V.dev, &ci, NULL, &g_cas.rp[idx])) {
        VKRED_ONCE(115, "present CAS render pass failed"); g_cas.rp[idx] = VK_NULL_HANDLE;
    }
    return g_cas.rp[idx];
}
static VkFramebuffer cas_fb(uint32_t idx, VkImageView view, VkExtent2D ext) {
    VkRenderPass rp = cas_rp(0);
    if (idx >= 8 || !view || !rp) return VK_NULL_HANDLE;
    if (g_cas.fb[idx] && g_cas.fbview[idx] == view && g_cas.fbext[idx].width == ext.width && g_cas.fbext[idx].height == ext.height) return g_cas.fb[idx];
    if (g_cas.fb[idx]) vkDestroyFramebuffer(V.dev, g_cas.fb[idx], NULL);
    VkFramebufferCreateInfo ci = {VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, NULL, 0, rp, 1, &view, ext.width, ext.height, 1};
    if (vkCreateFramebuffer(V.dev, &ci, NULL, &g_cas.fb[idx])) {
        VKRED_ONCE(116, "present CAS framebuffer failed"); g_cas.fb[idx] = VK_NULL_HANDLE; return VK_NULL_HANDLE;
    }
    g_cas.fbview[idx] = view; g_cas.fbext[idx] = ext;
    return g_cas.fb[idx];
}
static int cas_enabled(void) {
    const char *e = getenv("DM_VK_CAS");
    return !(e && !atoi(e));
}
static float cas_sharp(void) {
    const char *e = getenv("DM_VK_CAS_SHARP");
    if (!e || !*e) return 0.35f;
    float s = strtof(e, NULL);
    return s < 0.0f ? 0.0f : s > 1.0f ? 1.0f : s;
}
static float cas_sharp_effective(float mode_sharp) {
    const char *e = getenv("DM_VK_SHARP_OVERRIDE");
    if (!e || !*e || !strcmp(e, "auto")) return mode_sharp;
    float s = strtof(e, NULL);
    return s < 0.0f ? 0.0f : s > 1.0f ? 1.0f : s;
}
static int cas_gpu_allow_easu(uint32_t vendor_id, uint32_t device_id, const char *name) {
    if (vendor_id == 0x5143u || (name && strstr(name, "Adreno"))) {
        if (vendor_id == 0x5143u && device_id >= 0x03000000u && device_id <= 0x09ffffffu) {
            uint32_t gen = (device_id >> 24) & 0xffu, tier = (device_id >> 16) & 0xffu;
            return !(gen < 6u || (gen == 6u && tier < 5u));
        }
        if (name) {
            static const char *const slow_adreno[] = {"Adreno (TM) 5", "Adreno (TM) 60", "Adreno (TM) 61", "Adreno (TM) 62", "Adreno (TM) 63", "Adreno (TM) 64"};
            for (size_t i = 0; i < sizeof slow_adreno / sizeof slow_adreno[0]; i++)
                if (strstr(name, slow_adreno[i])) return 0;
        }
        return 1;
    }
    if (vendor_id == 0x13b5u || (name && strstr(name, "Mali-"))) {
        if (name) {
            static const char *const slow_mali[] = {"Mali-T", "Mali-G5", "Mali-G6", "Mali-G76", "Mali-G77", "Mali-G78", "Mali-G610"};
            for (size_t i = 0; i < sizeof slow_mali / sizeof slow_mali[0]; i++)
                if (strstr(name, slow_mali[i])) return 0;
            static const char *const mali_g7x[] = {"Mali-G71", "Mali-G72"};
            for (size_t i = 0; i < sizeof mali_g7x / sizeof mali_g7x[0]; i++) {
                const char *m = strstr(name, mali_g7x[i]);
                if (m && (m[8] < '0' || m[8] > '9')) return 0;
            }
        }
        return 1;
    }
    if (vendor_id == 0x144du || (name && strstr(name, "Xclipse"))) {
        if (name && strstr(name, "Xclipse 5")) return 0;
        return 1;
    }
    if (vendor_id == 0x1010u) return 0;
    return 1;
}
static int cas_allow_easu(void) {
    static int allow = -1;
    if (allow < 0) {
        const char *e = getenv("DM_VK_FSR_EASU");
        if (e && !strcmp(e, "0")) allow = 0;
        else if (e && !strcmp(e, "1")) allow = 1;
        else allow = cas_gpu_allow_easu(V.props.vendorID, V.props.deviceID, V.props.deviceName);
        VKLOG("present FSR: %s for %s (vendor %#x, device %#x)", allow ? "full EASU+RCAS (12-tap)" : "fast bilinear+RCAS (5-tap)", V.props.deviceName, V.props.vendorID, V.props.deviceID);
    }
    return allow;
}
static int cas_want_easu(int cw, int ch, int dw, int dh) {
    if (!cas_allow_easu()) return 0;
    // Low preset skips 12-tap EASU in favor of fast 5-tap RCAS to cut present GPU heat & bandwidth.
    const char *q = getenv("DM_SXS_QUALITY");
    if (q && (!strcmp(q, "0") || !strcmp(q, "low"))) return 0;
    // Skip heavy 12-tap EASU when resolution scaling is near 1:1 (<= 15% upscale).
    return (int64_t)dw * 100 > (int64_t)cw * 115 || (int64_t)dh * 100 > (int64_t)ch * 115;
}
static int cas_setup(void) {
    if (!g_cas.dsl) {
        VkDescriptorSetLayoutBinding b = {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL};
        VkDescriptorSetLayoutCreateInfo li = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL, 0, 1, &b};
        VkPushConstantRange pr = {VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 20 * sizeof(float)};
        VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 9};
        VkDescriptorPoolCreateInfo pi = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, NULL, 0, 9, 1, &ps};
        VkSamplerCreateInfo si = {VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, NULL, 0, VK_FILTER_LINEAR, VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_NEAREST,
            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE};
        VkResult r = vkCreateDescriptorSetLayout(V.dev, &li, NULL, &g_cas.dsl);
        VkPipelineLayoutCreateInfo pl = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 1, &g_cas.dsl, 1, &pr};
        if (!r) r = vkCreatePipelineLayout(V.dev, &pl, NULL, &g_cas.layout);
        if (!r) r = vkCreateDescriptorPool(V.dev, &pi, NULL, &g_cas.pool);
        VkDescriptorSetLayout layouts[9]; for (int i = 0; i < 9; i++) layouts[i] = g_cas.dsl;
        VkDescriptorSetAllocateInfo ai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, NULL, g_cas.pool, 9, layouts};
        if (!r) r = vkAllocateDescriptorSets(V.dev, &ai, g_cas.set);
        if (!r) r = vkCreateSampler(V.dev, &si, NULL, &g_cas.samp);
        if (r) { VKRED_ONCE(113, "present CAS: descriptor/sampler init failed (%d); falling back to blit", r); return 0; }
    }
    if (g_cas.pfmt != g_sfmt) {
        for (int m = 0; m < 4; m++) if (g_cas.pipe[m]) { vkDestroyPipeline(V.dev, g_cas.pipe[m], NULL); g_cas.pipe[m] = VK_NULL_HANDLE; }
        VkShaderModule vm = VK_NULL_HANDLE, fm = VK_NULL_HANDLE;
        VkShaderModuleCreateInfo vc = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, sizeof cas_vert_spv, cas_vert_spv};
        VkShaderModuleCreateInfo fc = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, sizeof cas_frag_spv, cas_frag_spv};
        VkResult r = vkCreateShaderModule(V.dev, &vc, NULL, &vm);
        if (!r) r = vkCreateShaderModule(V.dev, &fc, NULL, &fm);
        int32_t spec_val = 0;
        VkSpecializationMapEntry spec_ent = {0, 0, sizeof spec_val};
        VkSpecializationInfo spec = {1, &spec_ent, sizeof spec_val, &spec_val};
        VkPipelineShaderStageCreateInfo ss[2] = {
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main", NULL},
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main", &spec}
        };
        VkPipelineVertexInputStateCreateInfo vi = {VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia = {VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, NULL, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, 0};
        VkPipelineViewportStateCreateInfo vs = {VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, NULL, 0, 1, NULL, 1, NULL};
        VkPipelineRasterizationStateCreateInfo rs = {VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, NULL, 0, 0, 0, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, 0, 0, 0, 0, 1};
        VkPipelineMultisampleStateCreateInfo ms = {VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, NULL, 0, VK_SAMPLE_COUNT_1_BIT};
        VkPipelineColorBlendAttachmentState ba = {0, 0, 0, 0, 0, 0, 0, 0xf};
        VkPipelineColorBlendStateCreateInfo cbs = {VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, NULL, 0, 0, 0, 1, &ba};
        VkDynamicState dyn[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dy = {VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, NULL, 0, 2, dyn};
        VkPipelineRenderingCreateInfo rci = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, NULL, 0, 1, &g_sfmt};
        VkRenderPass crp = V.has_dynrender ? VK_NULL_HANDLE : cas_rp(0);
        if (!V.has_dynrender && !crp) {
            if (vm) vkDestroyShaderModule(V.dev, vm, NULL);
            if (fm) vkDestroyShaderModule(V.dev, fm, NULL);
            return 0;
        }
        VkGraphicsPipelineCreateInfo ci = {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, crp ? NULL : &rci, 0, 2, ss, &vi, &ia, NULL, &vs, &rs, &ms, NULL, &cbs, &dy, g_cas.layout, crp};
        for (int m = 0; m < 4 && !r; m++) {
            spec_val = m;
            vk_pipeline_cache_pipeline_begin();
            r = vkCreateGraphicsPipelines(V.dev, V.pcache, 1, &ci, NULL, &g_cas.pipe[m]);
            vk_pipeline_cache_pipeline_end();
        }
        vk_pipeline_cache_changed();
        if (vm) vkDestroyShaderModule(V.dev, vm, NULL);
        if (fm) vkDestroyShaderModule(V.dev, fm, NULL);
        if (r) {
            for (int m = 0; m < 4; m++) if (g_cas.pipe[m]) { vkDestroyPipeline(V.dev, g_cas.pipe[m], NULL); g_cas.pipe[m] = VK_NULL_HANDLE; }
            VKRED_ONCE(114, "present CAS: pipeline for format %d failed (%d); falling back to blit", g_sfmt, r); return 0;
        }
        g_cas.pfmt = g_sfmt;
    }
    return 1;
}
static int cas_mid_ensure(uint32_t w, uint32_t h) {
    if (!w || !h) return 0;
    if (g_cas.mid_img && g_cas.mid_ext.width == w && g_cas.mid_ext.height == h && g_cas.mid_fmt == g_sfmt && (V.has_dynrender || g_cas.mid_fb)) return 1;
    vkDeviceWaitIdle(V.dev);
    cas_mid_drop();
    VkImageCreateInfo ic = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, NULL, 0, VK_IMAGE_TYPE_2D, g_sfmt, {w, h, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, NULL, VK_IMAGE_LAYOUT_UNDEFINED};
    VkResult r = vkCreateImage(V.dev, &ic, NULL, &g_cas.mid_img);
    VkMemoryRequirements rq = {0}; if (!r) vkGetImageMemoryRequirements(V.dev, g_cas.mid_img, &rq);
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, rq.size, vk_mem_type(rq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0)};
    if (!r) r = vkAllocateMemory(V.dev, &ai, NULL, &g_cas.mid_mem);
    if (!r) r = vkBindImageMemory(V.dev, g_cas.mid_img, g_cas.mid_mem, 0);
    VkImageViewCreateInfo vi = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, NULL, 0, g_cas.mid_img, VK_IMAGE_VIEW_TYPE_2D, g_sfmt, {0}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    if (!r) r = vkCreateImageView(V.dev, &vi, NULL, &g_cas.mid_view);
    if (!r && !V.has_dynrender) {
        VkRenderPass rp = cas_rp(0);
        if (!rp) r = VK_ERROR_INITIALIZATION_FAILED;
        else {
            VkFramebufferCreateInfo fi = {VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, NULL, 0, rp, 1, &g_cas.mid_view, w, h, 1};
            r = vkCreateFramebuffer(V.dev, &fi, NULL, &g_cas.mid_fb);
        }
    }
    if (r) { cas_mid_drop(); return 0; }
    g_cas.mid_ext = (VkExtent2D){w, h}; g_cas.mid_fmt = g_sfmt;
    VkDescriptorImageInfo ii = {g_cas.samp, g_cas.mid_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet wr = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, g_cas.set[8], 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ii};
    vkUpdateDescriptorSets(V.dev, 1, &wr, 0, NULL);
    return 1;
}
static int swap_make(void) {
    ANativeWindow *w = dm_front_window();
    if (w != g_win) { swap_destroy(); g_win = w; }
    if (!w) return 0;
    int ww = ANativeWindow_getWidth(w), wh = ANativeWindow_getHeight(w);
    if (g_swap && ww > 0 && wh > 0 && ((uint32_t)ww != g_sext.width || (uint32_t)wh != g_sext.height)) swap_destroy();
    if (g_swap) return 1;
    VkAndroidSurfaceCreateInfoKHR si = {VK_STRUCTURE_TYPE_ANDROID_SURFACE_CREATE_INFO_KHR, NULL, 0, w};
    if (vkCreateAndroidSurfaceKHR(V.inst, &si, NULL, &g_surf)) return 0;
    VkSurfaceCapabilitiesKHR caps; vkGetPhysicalDeviceSurfaceCapabilitiesKHR(V.pd, g_surf, &caps);
    uint32_t nf = 0; vkGetPhysicalDeviceSurfaceFormatsKHR(V.pd, g_surf, &nf, NULL); VkSurfaceFormatKHR sf[32]; if (nf > 32) nf = 32; vkGetPhysicalDeviceSurfaceFormatsKHR(V.pd, g_surf, &nf, sf);
    g_sfmt = sf[0].format; for (uint32_t i = 0; i < nf; i++) if (sf[i].format == VK_FORMAT_R8G8B8A8_UNORM) g_sfmt = sf[i].format;
    for (uint32_t i = 0; i < nf; i++) if (sf[i].format == g_want) g_sfmt = g_want;   // the window texture's sRGB-ness (g_want), so the blit copies its bytes as they are
    if (g_sfmt != g_want) VKRED_ONCE(95, "the surface offers no format %d for the window texture: its picture is %s", g_want, g_want == VK_FORMAT_R8G8B8A8_SRGB ? "darker" : "lighter");
    g_sext = (VkExtent2D){(uint32_t)ANativeWindow_getWidth(w), (uint32_t)ANativeWindow_getHeight(w)};   // the window as it is now; Android's compositor rotates (identity transform)
    if (!g_sext.width || !g_sext.height) g_sext = caps.currentExtent;
    uint32_t want_n = vk_sys_ram_mb() <= 6656 ? 3 : 4;
    { const char *e = getenv("DM_VK_SWAP_IMAGES"); int v = e && *e ? atoi(e) : 0; if (v >= 2 && v <= 8) want_n = (uint32_t)v; }
    uint32_t n = caps.minImageCount < want_n ? want_n : caps.minImageCount; if (caps.maxImageCount && n > caps.maxImageCount) n = caps.maxImageCount; if (n > 8) n = 8;
    int want = 1; { const char *e = getenv("DM_VK_PRETRANSFORM"); if (e && *e) want = atoi(e) != 0; }
    VkPresentModeKHR pm[16]; uint32_t npm = 16;
    if (vkGetPhysicalDeviceSurfacePresentModesKHR(V.pd, g_surf, &npm, pm) != VK_SUCCESS) npm = 0;
    VkPresentModeKHR pmode = VK_PRESENT_MODE_FIFO_KHR;
    { const char *e = getenv("DM_VK_PRESENT_MODE"); if (e && !strcasecmp(e, "mailbox")) {
        for (uint32_t i = 0; i < npm; i++) if (pm[i] == VK_PRESENT_MODE_MAILBOX_KHR) { pmode = VK_PRESENT_MODE_MAILBOX_KHR; break; }
    } }
    VkSurfaceTransformFlagBitsKHR turn = (VkSurfaceTransformFlagBitsKHR)(caps.currentTransform & (VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR | VK_SURFACE_TRANSFORM_ROTATE_270_BIT_KHR));
    int can_pre = (cas_enabled() && cas_setup()) || (V.has_dynrender && rot_setup());
    g_pre = want && turn && (caps.supportedTransforms & turn) && can_pre ? turn : VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    g_next = g_pre == VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR ? g_sext : (VkExtent2D){g_sext.height, g_sext.width};
    VkSwapchainCreateInfoKHR ci = {VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR, NULL, 0, g_surf, n, g_sfmt, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR, g_next, 1,
        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, NULL, g_pre,
        (caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR) ? VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR : VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR, pmode, 1, VK_NULL_HANDLE};
    VkResult r = vkCreateSwapchainKHR(V.dev, &ci, NULL, &g_swap);
    if (r) { VKLOG("[RED] swapchain creation failed: %d", r); swap_destroy(); return 0; }
    g_nsimg = 8; vkGetSwapchainImagesKHR(V.dev, g_swap, &g_nsimg, g_simg);
    for (uint32_t i = 0; i < g_nsimg; i++) { VkImageViewCreateInfo vi = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, NULL, 0, g_simg[i], VK_IMAGE_VIEW_TYPE_2D, g_sfmt, {0}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        VKCHK(vkCreateImageView(V.dev, &vi, NULL, &g_sview[i])); }
    if (!g_ppool) {
        VkCommandPoolCreateInfo pci = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, NULL, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, V.qf}; VKCHK(vkCreateCommandPool(V.dev, &pci, NULL, &g_ppool));
        VkCommandBufferAllocateInfo ai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, NULL, g_ppool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 8}; VKCHK(vkAllocateCommandBuffers(V.dev, &ai, g_pcb));
        for (int i = 0; i < 8; i++) {
            VkSemaphoreCreateInfo s = {VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO}; VKCHK(vkCreateSemaphore(V.dev, &s, NULL, &g_acq[i])); VKCHK(vkCreateSemaphore(V.dev, &s, NULL, &g_done_sem[i]));
            VkFenceCreateInfo f = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, NULL, VK_FENCE_CREATE_SIGNALED_BIT}; VKCHK(vkCreateFence(V.dev, &f, NULL, &g_pfence[i]));
        }
    }
    const char *pmode_str = pmode == VK_PRESENT_MODE_MAILBOX_KHR ? "mailbox" : "fifo";
    if (g_pre != VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR) VKLOG("swapchain %ux%u format %d, %u images, %s, pre-rotated (transform %#x; the window %ux%u)", g_next.width, g_next.height, g_sfmt, g_nsimg, pmode_str, (unsigned)g_pre, g_sext.width, g_sext.height);
    else VKLOG("swapchain %ux%u format %d, %u images, %s%s", g_sext.width, g_sext.height, g_sfmt, g_nsimg, pmode_str, turn ? " (the compositor turns the picture)" : "");
    return 1;
}
static void barrier_stage(VkCommandBuffer cb, VkImage img, VkImageLayout from, VkImageLayout to, VkPipelineStageFlags ss, VkAccessFlags sa, VkPipelineStageFlags ds, VkAccessFlags da) {
    VkImageMemoryBarrier b = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, NULL, sa, da, from, to,
        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    vkCmdPipelineBarrier(cb, ss, ds, 0, 0, NULL, 0, NULL, 1, &b);
}
static void barrier(VkCommandBuffer cb, VkImage img, VkImageLayout from, VkImageLayout to) {
    barrier_stage(cb, img, from, to, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT,
                  VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
}
// ---- the on-screen gamepad: rasterized on the CPU once per window size (half resolution), blended over each frame ----
// The texture is the static layer (w x h), a strip of sprites under it (sh rows) and the pause menu's panel under that (pw x ph). The sprites: each stick's
// knob, drawn every frame where the finger holds it; the menu button, drawn on its own at OV_MENU_ALPHA whether the gamepad is shown or not; a white disc, the
// glow over a pressed round button (a wider one glows in its own shape); a black block, the dimming behind the menu. sp: each sprite in the strip (centre x, y,
// half width and height, texels; 0 = none). The panel is rasterized again whenever the menu's state (dm_menu_state) changes. Under the panel, the frame rate
// counter's characters (OV_FPS_CHARS, gh rows: one cell each), from which the counter is put together on every present, so a changing number needs no upload.
// With a theme in the APK (overlay_theme.c), the gamepad is its sprites instead: an atlas per layout in a texture of its own (g_tt), uploaded once, every
// control drawn from it on each present; the procedural layer is then only the menu's panel, the dimming and the counter.
enum { SP_DISC = OV_N, SP_BLACK, SP_WHITE, SP_ACCENT, SP_N };   // (black, white, accent: solid blocks, the dimming and the layout editor's frames)
#define OV_FPS_CHARS "0123456789 FPS-CBATO"   // (the temperature rows: "SOC 52C", "BAT 38C")
static struct { VkImage img; VkDeviceMemory mem; VkImageView view; VkSampler samp; VkDescriptorSetLayout dsl; VkPipelineLayout layout; VkDescriptorPool pool; VkDescriptorSet set;
                VkPipeline pipe; VkFormat pfmt; uint32_t w, h, sh, pw, ph, gh, gs; VkBuffer up; VkDeviceMemory upm; uint8_t *px; int uploaded, panel, lay, cver; float sp[SP_N][4];
                VkRenderPass rp; VkFramebuffer fb[8]; VkImageView fbview[8]; VkExtent2D fbext[8]; } g_ov;
static struct { const ov_theme *t; VkImage img; VkDeviceMemory mem; VkImageView view; VkDescriptorSet set; VkBuffer up; VkDeviceMemory upm; uint32_t upk; int ready, theme_key; } g_tt[2];   // per layout
// Without dynamic rendering (a Vulkan 1.1 / 1.2 device, V.has_dynrender) the overlay draws in a render pass object over the swapchain image: one pass for the swapchain's
// format (load and store, the image already in COLOR_ATTACHMENT_OPTIMAL), and a framebuffer per swapchain image, made again when its view or the extent changes
static VkRenderPass ov_rp(void) {
    static VkFormat fmt; if (g_ov.rp && fmt == g_sfmt) return g_ov.rp;
    if (g_ov.rp) { vkDestroyRenderPass(V.dev, g_ov.rp, NULL); g_ov.rp = VK_NULL_HANDLE; }   // the swapchain's format changed (g_want); swap_destroy dropped its framebuffers
    fmt = g_sfmt;
    VkAttachmentDescription a = {0, g_sfmt, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE, VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                                 VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference r = {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sp = {0, VK_PIPELINE_BIND_POINT_GRAPHICS, 0, NULL, 1, &r, NULL, NULL, 0, NULL};
    VkRenderPassCreateInfo ci = {VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, NULL, 0, 1, &a, 1, &sp, 0, NULL};
    if (vkCreateRenderPass(V.dev, &ci, NULL, &g_ov.rp)) { VKRED_ONCE(93, "overlay render pass failed"); g_ov.rp = VK_NULL_HANDLE; }
    return g_ov.rp;
}
// every overlay framebuffer goes with the views or the pass it was made for: a view handle made again later may have the same value (ov_fb would take it for its own)
static void ov_fb_drop(void) { for (int i = 0; i < 8; i++) { if (g_ov.fb[i]) vkDestroyFramebuffer(V.dev, g_ov.fb[i], NULL); g_ov.fb[i] = VK_NULL_HANDLE; g_ov.fbview[i] = VK_NULL_HANDLE; g_ov.fbext[i] = (VkExtent2D){0, 0}; } }
static VkFramebuffer ov_fb(uint32_t idx) {
    if (idx >= 8 || !ov_rp()) return VK_NULL_HANDLE;
    if (g_ov.fb[idx] && g_ov.fbview[idx] == g_sview[idx] && g_ov.fbext[idx].width == g_sext.width && g_ov.fbext[idx].height == g_sext.height) return g_ov.fb[idx];
    if (g_ov.fb[idx]) vkDestroyFramebuffer(V.dev, g_ov.fb[idx], NULL);   // (swap_destroy drops them all with the views; here only an extent change)
    VkFramebufferCreateInfo ci = {VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, NULL, 0, g_ov.rp, 1, &g_sview[idx], g_sext.width, g_sext.height, 1};
    if (vkCreateFramebuffer(V.dev, &ci, NULL, &g_ov.fb[idx])) { VKRED_ONCE(94, "overlay framebuffer failed"); g_ov.fb[idx] = VK_NULL_HANDLE; return VK_NULL_HANDLE; }
    g_ov.fbview[idx] = g_sview[idx]; g_ov.fbext[idx] = g_sext;
    return g_ov.fb[idx];
}
static _Atomic uint64_t g_fps_frames;   // the game's frames shown (mtl_present), which the counter counts
uint64_t vk_present_frames(void) { return atomic_load(&g_fps_frames); }
static int ov_round(const ov_ctl *c) { return c->w == c->h; }
static uint32_t ov_layout_sprites(uint32_t w, uint32_t h) {   // places the sprites, returns the strip's height
    float x = 4, top = (float)h, mr = 0, disc = 0, b[4];
    for (int i = 0; i < OV_N; i++) { ov_box(&OV_CTLS[i], (float)w, (float)h, b); if (OV_CTLS[i].kind == OV_BUTTON && ov_round(&OV_CTLS[i]) && b[2] > disc) disc = b[2]; }
    for (int i = 0; i < SP_N; i++) {
        const ov_ctl *c = i < OV_N ? &OV_CTLS[i] : NULL; float hw = 0, hh = 0;
        if (!c) hw = hh = i == SP_DISC ? disc : 6;
        else { ov_box(c, (float)w, (float)h, b);
            if (c->kind == OV_STICK_L || c->kind == OV_STICK_R) hw = hh = b[2] * OV_KNOB;
            else if (c->kind == OV_MENU || (c->kind == OV_BUTTON && !ov_round(c))) { hw = b[2]; hh = b[3]; } }   // a wider button's glow is its own shape
        g_ov.sp[i][2] = hw; g_ov.sp[i][3] = hh; if (!hw) continue; g_ov.sp[i][0] = x + hw + 2; x += 2 * hw + 8; if (hh > mr) mr = hh;
    }
    for (int i = 0; i < SP_N; i++) g_ov.sp[i][1] = top + mr + 4;
    return (uint32_t)(2 * mr + 8);
}
static void ov_plot(uint8_t *px, uint32_t w, uint32_t h, int x, int y, uint8_t a, uint8_t v) {
    if (x < 0 || y < 0 || (uint32_t)x >= w || (uint32_t)y >= h) return;
    uint8_t *p = px + 4 * ((size_t)y * w + (size_t)x); if (p[3] >= a) return;
    p[0] = p[1] = p[2] = v; p[3] = a;
}
static void ov_circle(uint8_t *px, uint32_t w, uint32_t h, float cx, float cy, float r, float ring) {
    for (int y = (int)(cy - r - 2); y <= (int)(cy + r + 2); y++) for (int x = (int)(cx - r - 2); x <= (int)(cx + r + 2); x++) {
        float d = sqrtf((x - cx) * (x - cx) + (y - cy) * (y - cy));
        if (d <= r && d >= r - ring) ov_plot(px, w, h, x, y, 150, 255);   // the ring
        else if (d < r - ring) ov_plot(px, w, h, x, y, 50, 30);           // a dark, see-through inside
    }
}
static void ov_box_ring(uint8_t *px, uint32_t w, uint32_t h, const ov_ctl *c, const float b[4], float ring) {   // ov_circle for any control's shape (b: ov_box)
    for (int y = (int)(b[1] - b[3] - 2); y <= (int)(b[1] + b[3] + 2); y++) for (int x = (int)(b[0] - b[2] - 2); x <= (int)(b[0] + b[2] + 2); x++) {
        float d = ov_sdf(c, b, x - b[0], y - b[1]);
        if (d <= 0 && d >= -ring) ov_plot(px, w, h, x, y, 150, 255);
        else if (d < -ring) ov_plot(px, w, h, x, y, 50, 30);
    }
}
const uint8_t *dm_overlay_font(void);   // overlay_theme.c
typedef struct { uint8_t *px; uint32_t w, h; } ov_plain;
static void ov_text_plot(void *u, int x, int y) { const ov_plain *o = u; ov_plot(o->px, o->w, o->h, x, y, 220, 255); }
static void ov_text(uint8_t *px, uint32_t w, uint32_t h, float cx, float cy, const char *s, int scale) {
    const uint8_t *f = dm_overlay_font(); ov_plain o = {px, w, h};
    pf_draw(f, s, (int)(cx - pf_width(f, s) * scale / 2.0f), (int)(cy + PF_CAP * scale / 2.0f), scale, ov_text_plot, &o);
}
// colour drawing for the menu button and the panel: straight alpha, "over" blending, shapes antialiased by their distance
typedef struct { uint8_t *px; uint32_t stride, x0, y0, w, h; } ov_canvas;   // a w x h window of rows `stride` texels wide, at (x0, y0)
static void cv_blend(const ov_canvas *cv, int x, int y, const uint8_t c[4], float cov) {
    if (x < 0 || y < 0 || (uint32_t)x >= cv->w || (uint32_t)y >= cv->h || cov <= 0) return;
    uint8_t *p = cv->px + 4 * ((size_t)(cv->y0 + y) * cv->stride + cv->x0 + x);
    float a = c[3] / 255.0f * (cov > 1 ? 1 : cov), da = p[3] / 255.0f, oa = a + da * (1 - a);
    if (oa <= 0) return;
    for (int k = 0; k < 3; k++) p[k] = (uint8_t)((c[k] * a + p[k] * da * (1 - a)) / oa + 0.5f);
    p[3] = (uint8_t)(oa * 255 + 0.5f);
}
static void cv_rrect(const ov_canvas *cv, float x0, float y0, float x1, float y1, float rad, const uint8_t c[4]) {   // a filled rounded rectangle
    float cx = (x0 + x1) / 2, cy = (y0 + y1) / 2, hx = (x1 - x0) / 2 - rad, hy = (y1 - y0) / 2 - rad;
    for (int y = (int)y0 - 1; y <= (int)y1 + 1; y++) for (int x = (int)x0 - 1; x <= (int)x1 + 1; x++) {
        float qx = fabsf(x + 0.5f - cx) - hx, qy = fabsf(y + 0.5f - cy) - hy, ox = qx > 0 ? qx : 0, oy = qy > 0 ? qy : 0;
        float d = sqrtf(ox * ox + oy * oy) + fminf(fmaxf(qx, qy), 0) - rad;
        cv_blend(cv, x, y, c, 0.5f - d);
    }
}
static void cv_disc(const ov_canvas *cv, float cx, float cy, float r, const uint8_t c[4]) { cv_rrect(cv, cx - r, cy - r, cx + r, cy + r, r, c); }
static void cv_box(const ov_canvas *cv, const ov_ctl *c, const float b[4], float inset, const uint8_t col[4]) {   // a control's shape filled (b: ov_box), inset texels in
    for (int y = (int)(b[1] - b[3]) - 1; y <= (int)(b[1] + b[3]) + 1; y++) for (int x = (int)(b[0] - b[2]) - 1; x <= (int)(b[0] + b[2]) + 1; x++)
        cv_blend(cv, x, y, col, 0.5f - (ov_sdf(c, b, x + 0.5f - b[0], y + 0.5f - b[1]) + inset));
}
static void cv_ring(const ov_canvas *cv, float cx, float cy, float r, float t, const uint8_t c[4]) {
    for (int y = (int)(cy - r) - 1; y <= (int)(cy + r) + 1; y++) for (int x = (int)(cx - r) - 1; x <= (int)(cx + r) + 1; x++) {
        float d = sqrtf((x + 0.5f - cx) * (x + 0.5f - cx) + (y + 0.5f - cy) * (y + 0.5f - cy));
        cv_blend(cv, x, y, c, fminf(0.5f - (d - r), 0.5f + (d - (r - t))));
    }
}
static float cv_text_w(const char *s, int scale) { return (float)(pf_width(dm_overlay_font(), s) * scale); }
typedef struct { const ov_canvas *cv; const uint8_t *c; } cv_ink;
static void cv_text_plot(void *u, int x, int y) { const cv_ink *k = u; cv_blend(k->cv, x, y, k->c, 1); }
static void cv_text(const ov_canvas *cv, float x, float cy, const char *s, int scale, const uint8_t c[4]) {   // x: the left edge
    cv_ink k = {cv, c}; pf_draw(dm_overlay_font(), s, (int)(x + 0.5f), (int)(cy + PF_CAP * scale / 2.0f + 0.5f), scale, cv_text_plot, &k);
}
static const uint8_t C_WHITE[4] = {255, 255, 255, 255}, C_ACCENT[4] = {255, 60, 142, 255}, C_HOT[4] = {255, 64, 48, 255};
__attribute__((weak)) int dm_program_index(void);
static int ov_is_sonic(void) { return dm_program_index && dm_program_index() == 1; }
typedef struct {
    uint8_t bg[4], bg_bot[4], border[4], bevel[4], panel2[4], accent[4], accent2[4], gold[4],
            tab_on[4], tab_off[4], btn_face[4], btn_sel[4], btn_fade[4],
            sw_off[4], sw_on[4], dim[4], text[4];
} ov_ui_pal;
static const ov_ui_pal *ov_ui_theme(void) {
    static const ov_ui_pal sonic = {
        .bg       = {16, 42, 108, 242},
        .bg_bot   = {7, 16, 48, 246},
        .border   = {0, 210, 255, 255},
        .bevel    = {190, 238, 255, 130},
        .panel2   = {18, 44, 102, 236},
        .accent   = {0, 174, 255, 255},
        .accent2  = {28, 108, 238, 255},
        .gold     = {255, 214, 38, 255},
        .tab_on   = {12, 120, 235, 250},
        .tab_off  = {12, 26, 64, 224},
        .btn_face = {20, 48, 102, 236},
        .btn_sel  = {16, 134, 232, 215},
        .btn_fade = {14, 42, 110, 48},
        .sw_off   = {30, 48, 86, 255},
        .sw_on    = {0, 200, 255, 255},
        .dim      = {162, 198, 238, 255},
        .text     = {248, 252, 255, 255},
    };
    static const ov_ui_pal shadow = {
        .bg       = {26, 18, 26, 244},
        .bg_bot   = {10, 8, 13, 248},
        .border   = {232, 26, 58, 255},
        .bevel    = {148, 134, 146, 115},
        .panel2   = {28, 18, 28, 240},
        .accent   = {228, 24, 56, 255},
        .accent2  = {156, 14, 38, 255},
        .gold     = {255, 194, 42, 255},
        .tab_on   = {168, 18, 44, 248},
        .tab_off  = {24, 18, 24, 226},
        .btn_face = {38, 24, 34, 236},
        .btn_sel  = {178, 20, 48, 210},
        .btn_fade = {58, 12, 22, 42},
        .sw_off   = {50, 40, 50, 255},
        .sw_on    = {232, 28, 60, 255},
        .dim      = {198, 170, 178, 255},
        .text     = {252, 246, 248, 255},
    };
    return ov_is_sonic() ? &sonic : &shadow;
}
static float cv_chamfer_sdf(float x, float y, float cx, float cy, float hw, float hh, float cut) {
    float ax = fabsf(x - cx), ay = fabsf(y - cy);
    return fmaxf(fmaxf(ax - hw, ay - hh), (ax + ay - (hw + hh - cut)) * 0.70710678f);
}
static uint8_t cv_clampu8(int v) { return (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v); }
static void cv_chamfer(const ov_canvas *cv, float x0, float y0, float x1, float y1, float cut, const uint8_t c_top[4], const uint8_t c_bot[4], int pat) {
    float cx = (x0 + x1) * 0.5f, cy = (y0 + y1) * 0.5f, hw = (x1 - x0) * 0.5f, hh = (y1 - y0) * 0.5f;
    float h = y1 - y0; if (h < 1) h = 1;
    for (int y = (int)y0 - 1; y <= (int)y1 + 1; y++) {
        float t = (y + 0.5f - y0) / h; if (t < 0) t = 0; else if (t > 1) t = 1;
        for (int x = (int)x0 - 1; x <= (int)x1 + 1; x++) {
            float d = cv_chamfer_sdf(x + 0.5f, y + 0.5f, cx, cy, hw, hh, cut);
            if (d >= 0.5f) continue;
            uint8_t col[4];
            for (int k = 0; k < 4; k++) col[k] = (uint8_t)(c_top[k] + (c_bot[k] - c_top[k]) * t + 0.5f);
            if (pat == 1) {
                int s = (x + y) % 22; if (s < 0) s += 22;
                int dlt = (s < 5 ? 11 : 0) + (t < 0.24f ? (int)((0.24f - t) * 70.0f) : 0);
                col[0] = cv_clampu8(col[0] + dlt / 2); col[1] = cv_clampu8(col[1] + dlt); col[2] = cv_clampu8(col[2] + dlt);
            } else if (pat == 2) {
                int a = (x + y) & 7, b = (x - y) & 7;
                int w = ((a < 2) ^ (b < 2)) ? 6 : -3;
                int glow = t > 0.75f ? (int)((t - 0.75f) * 68.0f) : 0;
                col[0] = cv_clampu8(col[0] + w + glow); col[1] = cv_clampu8(col[1] + w); col[2] = cv_clampu8(col[2] + w + glow / 4);
            }
            cv_blend(cv, x, y, col, 0.5f - d);
        }
    }
}
static void cv_chamfer_border(const ov_canvas *cv, float x0, float y0, float x1, float y1, float cut, float thick, const uint8_t c[4]) {
    float cx = (x0 + x1) * 0.5f, cy = (y0 + y1) * 0.5f, hw = (x1 - x0) * 0.5f, hh = (y1 - y0) * 0.5f;
    for (int y = (int)y0 - 1; y <= (int)y1 + 1; y++) for (int x = (int)x0 - 1; x <= (int)x1 + 1; x++) {
        float d = cv_chamfer_sdf(x + 0.5f, y + 0.5f, cx, cy, hw, hh, cut);
        cv_blend(cv, x, y, c, fminf(0.5f - d, 0.5f + d + thick));
    }
}
static void cv_skew(const ov_canvas *cv, float x0, float y0, float x1, float y1, float skew, const uint8_t c_top[4], const uint8_t c_bot[4]) {
    float h = y1 - y0; if (h < 1) h = 1;
    int xmin = (int)(fminf(x0, x0 + skew) - fabsf(skew) * 0.5f) - 1;
    int xmax = (int)(fmaxf(x1, x1 + skew) + fabsf(skew) * 0.5f) + 1;
    for (int y = (int)y0 - 1; y <= (int)y1 + 1; y++) {
        float t = (y + 0.5f - y0) / h; if (t < 0) t = 0; else if (t > 1) t = 1;
        float sh = skew * (0.5f - t), xl = x0 + sh, xr = x1 + sh;
        float vc = fminf(y + 0.5f - y0, y1 - (y + 0.5f)) + 0.5f; if (vc <= 0) continue;
        uint8_t col[4]; for (int k = 0; k < 4; k++) col[k] = (uint8_t)(c_top[k] + (c_bot[k] - c_top[k]) * t + 0.5f);
        for (int x = xmin; x <= xmax; x++) {
            float hc = fminf(x + 0.5f - xl, xr - (x + 0.5f)) + 0.5f;
            cv_blend(cv, x, y, col, fminf(hc, vc));
        }
    }
}
static void cv_grad_h(const ov_canvas *cv, float x0, float y0, float x1, float y1, float cut, const uint8_t cl[4], const uint8_t cr[4]) {
    float cx = (x0 + x1) * 0.5f, cy = (y0 + y1) * 0.5f, hw = (x1 - x0) * 0.5f, hh = (y1 - y0) * 0.5f;
    float w = x1 - x0; if (w < 1) w = 1;
    for (int y = (int)y0 - 1; y <= (int)y1 + 1; y++) for (int x = (int)x0 - 1; x <= (int)x1 + 1; x++) {
        float d = cv_chamfer_sdf(x + 0.5f, y + 0.5f, cx, cy, hw, hh, cut);
        if (d >= 0.5f) continue;
        float u = (x + 0.5f - x0) / w; if (u < 0) u = 0; else if (u > 1) u = 1;
        uint8_t col[4]; for (int k = 0; k < 4; k++) col[k] = (uint8_t)(cl[k] + (cr[k] - cl[k]) * u + 0.5f);
        cv_blend(cv, x, y, col, 0.5f - d);
    }
}
static void ov_panel_backdrop(const ov_canvas *cv, float x0, float y0, float x1, float y1, float cut) {
    const ov_ui_pal *ui = ov_ui_theme();
    int sonic = ov_is_sonic();
    cv_chamfer(cv, x0, y0, x1, y1, cut, ui->bg, ui->bg_bot, sonic ? 1 : 2);
    cv_chamfer_border(cv, x0, y0, x1, y1, cut, 2.2f, ui->border);
    cv_chamfer_border(cv, x0 + 2.2f, y0 + 2.2f, x1 - 2.2f, y1 - 2.2f, fmaxf(2, cut - 2), 1.0f, ui->bevel);
    float sw = fmaxf(5.0f, (y1 - y0) * 0.015f), sk = sw * 1.4f, sh = fmaxf(6.0f, (y1 - y0) * 0.025f);
    cv_skew(cv, x0 + cut, y0 + 2.5f, x1 - cut - sw * 7.0f, y0 + 2.5f + fmaxf(2.5f, sh * 0.45f), sk, ui->gold, ui->accent);
    for (int i = 0; i < 3; i++) {
        float sx = x1 - cut - sw * 1.5f - i * (sw * 1.65f);
        cv_skew(cv, sx - sw, y0 + 2.0f, sx, y0 + 2.0f + sh, sk, i == 0 ? ui->gold : ui->accent, ui->border);
    }
}
static void ov_menu_icon(const ov_canvas *cv, const ov_ctl *c, const float b[4]) {   // the menu button: a themed pill with a ring and three bars
    const ov_ui_pal *ui = ov_ui_theme();
    float r = b[3], t = fmaxf(2, r * 0.08f);
    for (int y = (int)(b[1] - b[3]) - 1; y <= (int)(b[1] + b[3]) + 1; y++) for (int x = (int)(b[0] - b[2]) - 1; x <= (int)(b[0] + b[2]) + 1; x++) {
        float d = ov_sdf(c, b, x + 0.5f - b[0], y + 0.5f - b[1]);
        cv_blend(cv, x, y, ui->bg, 0.5f - d); cv_blend(cv, x, y, ui->border, fminf(0.5f - d, 0.5f + d + t));
    }
    float bw = r * 0.50f, bt = fmaxf(2, r * 0.11f), gap = r * 0.30f, cx = b[0], cy = b[1];
    for (int k = -1; k <= 1; k++) cv_rrect(cv, cx - bw, cy + k * gap - bt / 2, cx + bw, cy + k * gap + bt / 2, bt / 2, k == 0 ? ui->gold : ui->text);
}
// the text entry (front_android.c front_text_input), in the pause menu's panel: the game's title for it, the field with the text and a caret, the keyboard
// (overlay_layout.h ov_kb_*: the same rectangles the touches are tested against) with the highlighted key, and the controller's keys
static void ov_text_panel(const ov_canvas *cv) {
    char title[128], text[256]; int sel, shift; if (!dm_text_entry(title, sizeof title, text, sizeof text, &sel, &shift)) return;
    const ov_ui_pal *ui = ov_ui_theme();
    float W = (float)cv->w, H = (float)cv->h, p[4] = {0, 0, W, H}, pad = W * 0.03f, cut = H * 0.04f;
    ov_panel_backdrop(cv, 0, 0, W, H, cut);
    int ts = (int)fmaxf(1, roundf(H * 0.045f / PF_CAP)), xs = (int)fmaxf(1, roundf(H * 0.06f / PF_CAP)), ks = (int)fmaxf(1, roundf(H * 0.05f / PF_CAP)), hs = (int)fmaxf(1, roundf(H * 0.036f / PF_CAP));
    float room = W - 4 * pad;
    while (title[0] && cv_text_w(title, ts) > room) pf_chop(title, strlen(title));   // a long title is cut
    cv_text(cv, (W - cv_text_w(title, ts)) / 2, H * 0.07f, title, ts, ui->gold);
    cv_rrect(cv, pad, H * 0.14f, W - pad, H * 0.27f, H * 0.02f, ui->panel2);
    char shown[260]; snprintf(shown, sizeof shown, "%s_", text);   // the caret
    const char *s = shown; while (*s && cv_text_w(s, xs) > room) pf_next(&s);   // the end of a long text
    cv_text(cv, 2 * pad, H * 0.205f, s, xs, ui->text);
    static const char *wide[4] = {"Shift", "Space", "Del", "OK"};
    for (int i = 0; i < OVK_N; i++) {
        float r[4]; ov_kb_key(i, p, r);
        int on = i == sel || (i == OVK_SHIFT && shift);
        float kcut = r[3] * 0.22f;
        cv_chamfer(cv, r[0], r[1], r[0] + r[2], r[1] + r[3], kcut, i == sel ? ui->accent : on ? ui->btn_sel : ui->btn_face, i == sel ? ui->accent2 : ui->tab_off, 0);
        if (i == sel || i == OVK_OK) cv_chamfer_border(cv, r[0], r[1], r[0] + r[2], r[1] + r[3], kcut, 1.3f, i == sel ? ui->gold : ui->border);
        char one[2] = {(char)ov_kb_char(i, shift), 0}; const char *l = i < 40 ? one : wide[i - 40];
        int ls = ks; while (ls > 1 && cv_text_w(l, ls) > r[2] * 0.85f) ls--;   // a wide key's word fits inside it
        cv_text(cv, r[0] + (r[2] - cv_text_w(l, ls)) / 2, r[1] + r[3] / 2, l, ls, i == OVK_OK && i != sel ? ui->gold : ui->text);
    }
    const char *k = "A key  B delete  Y shift  + OK  - cancel";   // one line, centred, smaller until it fits
    while (hs > 1 && cv_text_w(k, hs) > W - 2 * pad) hs--;
    cv_text(cv, (W - cv_text_w(k, hs)) / 2, H * 0.95f, k, hs, ui->dim);
}
static const uint8_t C_BG[4] = {14, 14, 20, 236}, C_LINE[4] = {255, 255, 255, 40}, C_HI[4] = {255, 255, 255, 34}, C_DIM[4] = {200, 200, 210, 255}, C_OFF[4] = {80, 80, 92, 255},
                     C_KNOB_OFF[4] = {215, 215, 222, 255};
static void cv_button_s(const ov_canvas *cv, const float b[4], const char *l, int fill, int held, int max_s) {   // a game-styled chamfered plate button
    const ov_ui_pal *ui = ov_ui_theme();
    float cut = b[3] * (ov_is_sonic() ? 0.26f : 0.34f);
    cv_chamfer(cv, b[0], b[1], b[0] + b[2], b[1] + b[3], cut, held ? ui->btn_sel : fill ? ui->accent : ui->btn_face, held ? ui->accent2 : fill ? ui->accent2 : ui->tab_off, 0);
    cv_chamfer_border(cv, b[0], b[1], b[0] + b[2], b[1] + b[3], cut, held || fill ? 1.8f : 1.3f, held || fill ? ui->gold : ui->border);
    int s = max_s > 0 ? max_s : (int)fmaxf(1, roundf(b[3] * 0.45f / PF_CAP));
    while (s > 1 && (PF_CAP * s > b[3] * 0.88f || cv_text_w(l, s) > b[2] * 0.88f)) s--;
    cv_text(cv, b[0] + (b[2] - cv_text_w(l, s)) / 2, b[1] + b[3] / 2, l, s, ui->text);
}
static void cv_button(const ov_canvas *cv, const float b[4], const char *l, int fill, int held) { cv_button_s(cv, b, l, fill, held, 0); }
// The pause menu (overlay_layout.h: the rows, the tabs, the slider's track), in the raster's panel rectangle. Its letters are as large as a row allows (0.30 of
// its height, about 2.7 mm on a 6.7" phone and 3.6 mm on the 8.8" tablet) and smaller only when the widest row would not fit beside its control
static const char *const OVM_LABELS[OVM_N] = {[OVM_OVERLAY] = "Show gamepad", [OVM_OPACITY] = "Opacity", [OVM_EDIT] = "Edit layout", [OVM_RUMBLE] = "Rumble", [OVM_PAD] = "Face buttons", [OVM_SCHEME] = "Control style", [OVM_FPS] = "Show FPS", [OVM_MODE] = "Resolution (restart)", [OVM_EXPORT] = "Export save", [OVM_IMPORT] = "Import save", [OVM_AUDIO] = "Audio output", [OVM_UPDATE] = "Install Update (.nsp)", [OVM_DLC] = "Install DLC (.nsp)", [OVM_LSFG] = "Frame Gen (LSFG)", [OVM_LSFG_DLL] = "Import Lossless.dll", [OVM_MODS] = "RomFS Mods (restart)", [OVM_SCALE] = "3D scale (restart)", [OVM_DRIVER] = "Vulkan driver (restart)", [OVM_TARGET] = "FPS target", [OVM_FSR] = "Upscaler", [OVM_QUALITY] = "Graphics", [OVM_DIAGNOSTICS] = "Diagnostics (restart)", [OVM_V_SHADOWS] = "Shadows", [OVM_V_CASC] = "Shadow cascades", [OVM_V_BLOOM] = "Post-FX", [OVM_V_SSAO] = "SSAO / Blur", [OVM_V_REFL] = "Reflections", [OVM_V_LIGHTS] = "Lighting", [OVM_V_FOG] = "Environment", [OVM_V_SHARP] = "Sharpness", [OVM_V_TEX] = "Textures (restart)", [OVM_V_ANISO] = "Anisotropy (restart)", [OVM_V_FP16] = "FP16 shaders (restart)", [OVM_V_ALL] = "All visuals", [OVM_V_RESET] = "Visual overrides", [OVM_RESUME] = "Resume", [OVM_TAB] = ""};
static const char *const OVM_BUTTONS[OVM_N] = {[OVM_EDIT] = "Edit", [OVM_EXPORT] = "Export", [OVM_IMPORT] = "Import", [OVM_AUDIO] = "Select", [OVM_UPDATE] = "Install", [OVM_DLC] = "Install", [OVM_LSFG] = "Off", [OVM_LSFG_DLL] = "Select", [OVM_MODS] = "Manage", [OVM_V_ALL] = "Customize", [OVM_V_RESET] = "Reset"};   // the rows that are a button: its word
static const char *const OVM_RESOLUTIONS[6] = {"1080p", "720p", "540p", "480p", "360p", "900p"};
static const char *const OVM_SCALES[3] = {"0.50x", "0.75x", "1.00x"};
static const char *const OVM_DRIVERS[2] = {"System", "Turnip"};
static const char *const OVM_PADS[2] = {"Nintendo", "Xbox"};   // a controller's face buttons (front_android.c pad_labels)
static const char *const OVM_SCHEMES[3] = {"Auto", "Standard", "Classic"};
static const char *const OVM_FSR_MODES[3] = {"Off", "SGSR", "FSR 1.0"};
static const char *const OVM_QUALITIES[3] = {"Low", "Medium", "High"};
__attribute__((weak)) void dm_driver_label(char *out, int cap) { if (cap > 0) out[0] = 0; }
__attribute__((weak)) void dm_menu_update_label(char *out, int cap) { snprintf(out, (size_t)cap, "Install"); }
__attribute__((weak)) void dm_menu_dlc_label(char *out, int cap) { snprintf(out, (size_t)cap, "Install"); }
__attribute__((weak)) void dm_menu_lsfg_label(char *out, int cap) { snprintf(out, (size_t)cap, "Off"); }
__attribute__((weak)) void dm_menu_lsfg_dll_label(char *out, int cap) { snprintf(out, (size_t)cap, "Select"); }
__attribute__((weak)) void dm_menu_pad_label(char *out, int cap) { snprintf(out, (size_t)cap, "Nintendo"); }
__attribute__((weak)) void dm_menu_visual_label(int item, char *out, int cap) { (void)item; snprintf(out, (size_t)cap, "Auto"); }
__attribute__((weak)) void dm_menu_mods_label(char *out, int cap) { snprintf(out, (size_t)cap, "Manage"); }
static void ov_menu_panel(const ov_canvas *cv, int st) {
    const ov_ui_pal *ui = ov_ui_theme();
    int sonic = ov_is_sonic();
    float p[4] = {0, 0, (float)cv->w, (float)cv->h}, r[4]; ov_menu_rowrect(p, 0, r);
    float rh = r[3], rw = r[2], gap = rh * 0.30f, sh = rh * 0.34f, sw = sh * 1.85f, cut = rh * (sonic ? 0.32f : 0.42f);
    int tab = ov_menu_state_tab(st), sel = (st >> 4 & 15) - 1, op = st >> 9 & 127;
    int is = (int)fmaxf(1, roundf(rh * 0.44f / PF_CAP));
    for (; is > 1; is--) {   // the widest row: its label, a gap and its control
        float need = 0;
        for (int i = 0; i < OVM_RESUME; i++) {
            float lw = cv_text_w(OVM_LABELS[i], is), cw = i == OVM_TARGET ? cv_text_w("120 FPS", is) + 2 * sh : i == OVM_DRIVER ? cv_text_w("System only", is) + 2 * sh : i == OVM_SCHEME ? cv_text_w("Standard", is) + 2 * sh : i == OVM_QUALITY ? cv_text_w("Medium", is) + 2 * sh : i == OVM_FSR ? cv_text_w("FSR 1.0", is) + 2 * sh : (i >= OVM_V_SHADOWS && i <= OVM_V_SHARP) ? cv_text_w("Auto:Bloom+", is) + 2 * sh : i == OVM_MODE ? cv_text_w(OVM_RESOLUTIONS[0], is) + 2 * sh : i == OVM_SCALE ? cv_text_w(OVM_SCALES[0], is) + 2 * sh : i == OVM_PAD ? cv_text_w(OVM_PADS[0], is) + 2 * sh : OVM_BUTTONS[i] ? cv_text_w(OVM_BUTTONS[i], is) + 2 * sh : sw + gap + cv_text_w("OFF", is);
            need = fmaxf(need, i == OVM_OPACITY ? fmaxf(lw / 0.38f, cv_text_w("80%", is) / 0.14f) : lw + gap + cw + rh * 0.55f);
        }
        if (need <= rw && cv_text_w("Graphics", is) < rw / OVM_TABS - sh) break;
    }
    ov_panel_backdrop(cv, 0, 0, p[2], p[3], cut);
    for (int row = 0; row < OVM_ROWS; row++) {
        int it = ov_menu_item(tab, row); ov_menu_rowrect(p, row, r); float cy = r[1] + rh / 2, x1 = r[0] + rw - rh * 0.15f;
        if (it < 0) continue;
        if (row == sel) {
            float rcut = rh * (sonic ? 0.16f : 0.24f);
            cv_grad_h(cv, r[0], r[1] + rh * 0.08f, r[0] + rw, r[1] + rh * 0.92f, rcut, ui->btn_sel, ui->btn_fade);
            if (sonic) cv_ring(cv, r[0] + rh * 0.22f, cy, rh * 0.17f, fmaxf(2.0f, rh * 0.06f), ui->gold);
            else cv_skew(cv, r[0] + rh * 0.08f, r[1] + rh * 0.16f, r[0] + rh * 0.22f, r[1] + rh * 0.84f, rh * 0.12f, ui->gold, ui->accent);
        }
        if (it == OVM_TAB) {   // angled Sonic / chamfered Shadow game tabs
            float th = rh * 0.72f, tw = rw / OVM_TABS, sk = sonic ? rh * 0.22f : rh * 0.12f;
            float ty0 = cy - th / 2, ty1 = cy + th / 2;
            for (int k = 0; k < OVM_TABS; k++) {
                float tx0 = r[0] + k * tw + 2.0f, tx1 = r[0] + (k + 1) * tw - 2.0f;
                if (sonic) {
                    cv_skew(cv, tx0 + sk * 0.5f, ty0, tx1 - sk * 0.5f, ty1, sk, k == tab ? ui->tab_on : ui->tab_off, k == tab ? ui->accent2 : ui->bg_bot);
                    if (k == tab) cv_skew(cv, tx0 + sk * 0.6f, ty1 - 3.0f, tx1 - sk * 0.6f, ty1, sk * 0.25f, ui->gold, ui->gold);
                } else {
                    cv_chamfer(cv, tx0, ty0, tx1, ty1, rh * 0.20f, k == tab ? ui->tab_on : ui->tab_off, k == tab ? ui->accent2 : ui->bg_bot, 0);
                    cv_chamfer_border(cv, tx0, ty0, tx1, ty1, rh * 0.20f, k == tab ? 1.6f : 1.0f, k == tab ? ui->gold : ui->bevel);
                }
                cv_text(cv, r[0] + k * tw + (tw - cv_text_w(OVM_TAB_NAMES[k], is)) / 2, cy, OVM_TAB_NAMES[k], is, k == tab ? ui->gold : ui->dim);
            }
            cv_rrect(cv, r[0], r[1] + rh - 1.5f, r[0] + rw, r[1] + rh, 0.5f, ui->border);
            continue;
        }
        if (it == OVM_RESUME) {
            cv_rrect(cv, r[0], r[1], r[0] + rw, r[1] + 1, 0.5f, ui->bevel);
            float bw = fminf(rw * 0.65f, cv_text_w("Resume", is) + rh * 1.2f);
            float bx0 = r[0] + (rw - bw) / 2, by0 = cy - rh * 0.36f, bx1 = bx0 + bw, by1 = cy + rh * 0.36f, rcut = rh * 0.24f;
            cv_chamfer(cv, bx0, by0, bx1, by1, rcut, row == sel ? ui->accent : ui->tab_on, ui->accent2, 0);
            cv_chamfer_border(cv, bx0, by0, bx1, by1, rcut, 1.8f, ui->gold);
            cv_text(cv, r[0] + (rw - cv_text_w("Resume", is)) / 2, cy, "Resume", is, ui->text);
            continue;
        }
        cv_text(cv, r[0] + rh * 0.48f, cy, OVM_LABELS[it], is, row == sel ? ui->text : ui->dim);
        if (it == OVM_OPACITY) {   // chamfered slider track + golden Sonic ring / Chaos diamond knob
            float t[3]; ov_menu_track(p, row, t); float f = (float)(op - OV_OPACITY_MIN) / (OV_OPACITY_MAX - OV_OPACITY_MIN), th = fmaxf(2, rh * 0.10f), kr = rh * 0.21f;
            f = f < 0 ? 0 : f > 1 ? 1 : f;
            cv_chamfer(cv, t[0], t[1] - th / 2, t[0] + t[2], t[1] + th / 2, th * 0.4f, ui->sw_off, ui->bg_bot, 0);
            cv_chamfer(cv, t[0], t[1] - th / 2, t[0] + f * t[2], t[1] + th / 2, th * 0.4f, ui->accent, ui->accent2, 0);
            if (sonic) { cv_disc(cv, t[0] + f * t[2], t[1], kr, ui->gold); cv_disc(cv, t[0] + f * t[2], t[1], kr * 0.56f, ui->text); }
            else { float kx = t[0] + f * t[2]; cv_chamfer(cv, kx - kr, t[1] - kr, kx + kr, t[1] + kr, kr * 0.55f, ui->gold, ui->accent, 0); }
            char v[8]; snprintf(v, sizeof v, "%d%%", op); cv_text(cv, x1 - cv_text_w(v, is), cy, v, is, ui->gold);
        } else if (it == OVM_EXPORT && (st >> 20 & 15) != OVX_IDLE) {   // the export's outcome in place of its button: its name, or why there is none
            char nm[64], v[80]; int x = dm_save_note(nm, sizeof nm), vs = is;
            snprintf(v, sizeof v, "%s", x == OVX_BUSY ? "Exporting..." : x == OVX_DONE ? nm : x == OVX_NOSAVE ? "No save yet" : "Failed");
            while (vs > 1 && cv_text_w(v, vs) > rw - cv_text_w(OVM_LABELS[it], is) - gap - rh * 0.3f) vs--;
            cv_text(cv, x1 - cv_text_w(v, vs), cy, v, vs, x == OVX_FAILED ? ui->accent : x == OVX_DONE ? ui->gold : ui->text);
        } else if (it == OVM_SCALE) {
            int sc = (st >> 20) & 3;
            const char *val = OVM_SCALES[sc];
            float bw = cv_text_w(val, is) + 2 * sh, b[4] = {x1 - bw, cy - rh * 0.36f, bw, rh * 0.72f};
            cv_button_s(cv, b, val, 0, 0, is);
        } else if (it == OVM_MODE) {
            int ri = (st >> OVM_RESOLUTION_SHIFT) & 7;
            if (ri > 5) ri = 0;
            const char *val = OVM_RESOLUTIONS[ri];
            float bw = cv_text_w(val, is) + 2 * sh, b[4] = {x1 - bw, cy - rh * 0.36f, bw, rh * 0.72f};
            cv_button_s(cv, b, val, 0, 0, is);
        } else if (it == OVM_DRIVER) {
            int drv = (st >> 22) & 1, allowed = (st >> 27) & 1;
            char drv_buf[80] = "";
            dm_driver_label(drv_buf, (int)sizeof drv_buf);
            const char *val = drv_buf[0] ? drv_buf : drv && allowed ? OVM_DRIVERS[1] : allowed ? OVM_DRIVERS[0] : "System only";
            float max_bw = rw - cv_text_w(OVM_LABELS[OVM_DRIVER], is) - gap - rh * 0.3f;
            float bw = fminf(cv_text_w(val, is) + 2 * sh, max_bw), b[4] = {x1 - bw, cy - rh * 0.36f, bw, rh * 0.72f};
            cv_button_s(cv, b, val, 0, 0, is);
        } else if (it == OVM_TARGET) {
            const char *value = OVM_TARGET_VALUES[ov_menu_state_fps(st)];
            float bw = cv_text_w(value, is) + 2 * sh, b[4] = {x1 - bw, cy - rh * 0.36f, bw, rh * 0.72f};
            cv_button_s(cv, b, value, 0, 0, is);
        } else if (it == OVM_SCHEME) {
            int cur = (st >> 26) & 3;
            if (cur > 2) cur = 0;
            const char *value = OVM_SCHEMES[cur];
            float bw = cv_text_w(value, is) + 2 * sh, b[4] = {x1 - bw, cy - rh * 0.36f, bw, rh * 0.72f};
            cv_button_s(cv, b, value, 0, 0, is);
        } else if (it == OVM_FSR) {
            int fm = (st >> OVM_FSR_SHIFT) & 3;
            if (fm > 2) fm = 0;
            const char *val = OVM_FSR_MODES[fm];
            float bw = cv_text_w(val, is) + 2 * sh, b[4] = {x1 - bw, cy - rh * 0.36f, bw, rh * 0.72f};
            cv_button_s(cv, b, val, 0, 0, is);
        } else if (it == OVM_QUALITY) {
            int q = (st >> OVM_QUALITY_SHIFT) & 3;
            if (q > 2) q = 2;
            const char *val = OVM_QUALITIES[q];
            float bw = cv_text_w(val, is) + 2 * sh, b[4] = {x1 - bw, cy - rh * 0.36f, bw, rh * 0.72f};
            cv_button_s(cv, b, val, 0, 0, is);
        } else if (it == OVM_UPDATE) {
            char v[32]; dm_menu_update_label(v, (int)sizeof v);
            float bw = cv_text_w(v, is) + 2 * sh, b[4] = {x1 - bw, cy - rh * 0.36f, bw, rh * 0.72f};
            cv_button_s(cv, b, v, 0, 0, is);
        } else if (it == OVM_DLC) {
            char v[32]; dm_menu_dlc_label(v, (int)sizeof v);
            float bw = cv_text_w(v, is) + 2 * sh, b[4] = {x1 - bw, cy - rh * 0.36f, bw, rh * 0.72f};
            cv_button_s(cv, b, v, 0, 0, is);
        } else if (it == OVM_LSFG) {
            char v[32]; dm_menu_lsfg_label(v, (int)sizeof v);
            float bw = cv_text_w(v, is) + 2 * sh, b[4] = {x1 - bw, cy - rh * 0.36f, bw, rh * 0.72f};
            cv_button_s(cv, b, v, 0, 0, is);
        } else if (it == OVM_LSFG_DLL) {
            char v[32]; dm_menu_lsfg_dll_label(v, (int)sizeof v);
            float bw = cv_text_w(v, is) + 2 * sh, b[4] = {x1 - bw, cy - rh * 0.36f, bw, rh * 0.72f};
            cv_button_s(cv, b, v, 0, 0, is);
        } else if (it == OVM_MODS) {
            char v[32]; dm_menu_mods_label(v, (int)sizeof v);
            float bw = cv_text_w(v, is) + 2 * sh, b[4] = {x1 - bw, cy - rh * 0.36f, bw, rh * 0.72f};
            cv_button_s(cv, b, v, 0, 0, is);
        } else if (it >= OVM_V_SHADOWS && it <= OVM_V_SHARP) {
            char v[32]; dm_menu_visual_label(it, v, (int)sizeof v);
            float bw = cv_text_w(v, is) + 2 * sh, b[4] = {x1 - bw, cy - rh * 0.36f, bw, rh * 0.72f};
            cv_button_s(cv, b, v, 0, 0, is);
        } else if (OVM_BUTTONS[it]) {   // a button
            float bw = cv_text_w(OVM_BUTTONS[it], is) + 2 * sh, b[4] = {x1 - bw, cy - rh * 0.36f, bw, rh * 0.72f}; cv_button_s(cv, b, OVM_BUTTONS[it], 0, 0, is);
        } else if (it == OVM_PAD) {   // face buttons: Nintendo | Xbox | PlayStation
            char value[32]; dm_menu_pad_label(value, (int)sizeof value);
            float bw = cv_text_w(value, is) + 2 * sh, b[4] = {x1 - bw, cy - rh * 0.36f, bw, rh * 0.72f};
            cv_button_s(cv, b, value, 0, 0, is);
        } else if (it == OVM_DIAGNOSTICS) {
            char value[32]; dm_menu_diag_label(value, (int)sizeof value);
            float bw = cv_text_w(value, is) + 2 * sh, b[4] = {x1 - bw, cy - rh * 0.36f, bw, rh * 0.72f};
            cv_button_s(cv, b, value, strcmp(value, "Off") != 0, 0, is);
        } else {   // a switch
            int on = st >> (it == OVM_OVERLAY ? 0 : it == OVM_RUMBLE ? 1 : it == OVM_DIAGNOSTICS ? OVM_DIAGNOSTICS_BIT : 3) & 1; float sx0 = x1 - sw;
            float sc = sh * (sonic ? 0.35f : 0.42f), padk = fmaxf(2, sh * 0.12f), kr = sh / 2 - padk, kx = on ? x1 - sh / 2 : sx0 + sh / 2;
            cv_chamfer(cv, sx0, cy - sh / 2, x1, cy + sh / 2, sc, on ? ui->sw_on : ui->sw_off, on ? ui->accent2 : ui->bg_bot, 0);
            cv_chamfer_border(cv, sx0, cy - sh / 2, x1, cy + sh / 2, sc, 1.1f, on ? ui->gold : ui->bevel);
            if (sonic) cv_disc(cv, kx, cy, kr, on ? ui->text : C_KNOB_OFF);
            else cv_chamfer(cv, kx - kr, cy - kr, kx + kr, cy + kr, kr * 0.4f, on ? ui->gold : C_KNOB_OFF, on ? ui->text : ui->dim, 0);
            const char *word = on ? "ON" : "OFF"; cv_text(cv, sx0 - gap - cv_text_w(word, is), cy, word, is, on ? ui->gold : ui->dim);
        }
    }
}
// The layout editor's toolbar and prompt (overlay_layout.h ov_ed_*), at half the window's scale in the raster's panel rectangle: the toolbar at its top, the
// prompt under it (gfx_vk_present.c ov_render draws each where overlay_layout.h puts it)
static void ov_ed_rects_for(float W, float H, float pw, float ph, float tb[4], float pr[4]) {
    float a[4], b[4]; ov_ed_rect(W, H, a); ov_ed_prompt_rect(W, H, b);
    tb[0] = 0; tb[1] = 0; tb[2] = fminf(a[2] / 2, pw); tb[3] = a[3] / 2;
    pr[0] = 0; pr[1] = tb[3] + 2; pr[2] = fminf(b[2] / 2, pw); pr[3] = fminf(b[3] / 2, ph - pr[1]);
}
static void ov_ed_rects(float tb[4], float pr[4]) { ov_ed_rects_for((float)g_sext.width, (float)g_sext.height, (float)g_ov.pw, (float)g_ov.ph, tb, pr); }
static const char *ov_ctl_name(const ov_ctl *c) {
    return c->kind == OV_STICK_L ? "Left stick" : c->kind == OV_STICK_R ? "Right stick" : c->kind == OV_DPAD ? "D-pad" : c->kind == OV_MENU ? "Menu button"
         : !strcmp(c->label, "-") ? "Minus" : !strcmp(c->label, "+") ? "Plus" : c->label;
}
static void ov_edit_panel(const ov_canvas *cv, int st, float W, float H) {
    const ov_ui_pal *ui = ov_ui_theme();
    float tb[4], pr[4]; ov_ed_rects_for(W, H, (float)cv->w, (float)cv->h, tb, pr);
    int held = (st >> 4 & 15) - 1, sel = (st >> 8 & 255) - 1;
    static const char *const words[OVE_ALL] = {"-", "+", "Reset", "Cancel", "Save", "Snap to grid: Off", "Hide", "Discard", "Keep editing"};
    ov_panel_backdrop(cv, tb[0], tb[1], tb[0] + tb[2], tb[1] + tb[3], tb[3] * 0.16f);
    char hint[96]; int hid = (st & OVE_SEL_HIDDEN) != 0, can_hide = sel >= 0 && sel < OV_N && OV_CTLS[sel].kind != OV_MENU;
    if (sel >= 0 && sel < OV_N && hid) snprintf(hint, sizeof hint, "%s: hidden, Show", ov_ctl_name(&OV_CTLS[sel]));
    else if (sel >= 0 && sel < OV_N) snprintf(hint, sizeof hint, "%s: drag, pinch, - +", ov_ctl_name(&OV_CTLS[sel]));   // (short: 2x-scale letters on a phone)
    else snprintf(hint, sizeof hint, "Drag to move, pinch to resize");
    int hs = (int)fmaxf(1, roundf(tb[3] * 0.11f / PF_CAP)); while (hs > 1 && cv_text_w(hint, hs) > tb[2] * 0.94f) hs--;
    cv_text(cv, tb[0] + (tb[2] - cv_text_w(hint, hs)) / 2, tb[1] + tb[3] * 0.14f, hint, hs, sel >= 0 ? ui->gold : ui->dim);
    for (int i = 0; i < OVE_N; i++) { float b[4]; ov_ed_button(i, tb, b); int grid = i == OVE_GRID && (st & OVE_GRID_ON);
        if (i == OVE_HIDE && !can_hide) { cv_rrect(cv, b[0], b[1], b[0] + b[2], b[1] + b[3], b[3] * 0.3f, ui->sw_off); int ws = (int)fmaxf(1, roundf(b[3] * 0.45f / 7));
            while (ws > 1 && cv_text_w(words[i], ws) > b[2] * 0.9f) ws--; cv_text(cv, b[0] + (b[2] - cv_text_w(words[i], ws)) / 2, b[1] + b[3] / 2, words[i], ws, ui->dim); continue; }   // nothing to hide
        cv_button(cv, b, i == OVE_HIDE && hid ? "Show" : grid ? "Snap to grid: On" : words[i], i == OVE_SAVE || grid || (i == OVE_HIDE && hid), i == held); }
    if (!(st & 1)) return;
    ov_panel_backdrop(cv, pr[0], pr[1], pr[0] + pr[2], pr[1] + pr[3], pr[3] * 0.14f);
    const char *q = "Discard your changes?"; int qs = (int)fmaxf(1, roundf(pr[3] * 0.13f / PF_CAP)); while (qs > 1 && cv_text_w(q, qs) > pr[2] * 0.9f) qs--;
    cv_text(cv, pr[0] + (pr[2] - cv_text_w(q, qs)) / 2, pr[1] + pr[3] * 0.27f, q, qs, ui->text);
    for (int i = OVE_DISCARD; i <= OVE_KEEP; i++) { float b[4]; ov_ed_button(i, pr, b); cv_button(cv, b, words[i], i == OVE_DISCARD, i == held); }
}
// The save picker (overlay_layout.h OVS_*): the menu panel's rows, as front_android.c fills them (dm_save_rows); letters as the menu's (notes a little smaller),
// each kind of row at one size: the largest at which all its rows' two texts fit
static void ov_save_panel(const ov_canvas *cv, int st) {
    ov_srow rows[OVM_ROWS]; if (!dm_save_rows(rows)) return;
    const ov_ui_pal *ui = ov_ui_theme();
    int sonic = ov_is_sonic();
    float p[4] = {0, 0, (float)cv->w, (float)cv->h}, r[4]; ov_menu_rowrect(p, 0, r);
    float rh = r[3], rw = r[2], gap = rh * 0.35f, room = rw - rh * 0.6f, cut = rh * (sonic ? 0.32f : 0.42f);
    int sel = (st >> 4 & 15) - 1, is0 = (int)fmaxf(1, roundf(rh * 0.42f / PF_CAP)), size[OVS_BACK + 1];
    for (int k = 0; k <= OVS_BACK; k++) size[k] = k == OVS_NOTE ? (int)fmaxf(1, roundf(is0 * 0.8f)) : is0;
    for (int row = 0; row < OVM_ROWS; row++) { const ov_srow *q = &rows[row]; int *s = &size[q->style];
        while (*s > 1 && cv_text_w(q->left, *s) + (q->right[0] ? gap + cv_text_w(q->right, *s) : 0) > room) --*s; }
    ov_panel_backdrop(cv, 0, 0, p[2], p[3], cut);
    for (int row = 0; row < OVM_ROWS; row++) {
        const ov_srow *q = &rows[row]; ov_menu_rowrect(p, row, r); float cy = r[1] + rh / 2, x0 = r[0] + rh * 0.48f, x1 = r[0] + rw - rh * 0.15f;
        if (q->style == OVS_EMPTY) continue;
        int is = size[q->style];
        if (row == sel && q->style != OVS_BUTTON && q->style != OVS_BACK) {
            float rcut = rh * (sonic ? 0.16f : 0.24f);
            cv_grad_h(cv, r[0], r[1] + rh * 0.08f, r[0] + rw, r[1] + rh * 0.92f, rcut, ui->btn_sel, ui->btn_fade);
            if (sonic) cv_ring(cv, r[0] + rh * 0.22f, cy, rh * 0.17f, fmaxf(2.0f, rh * 0.06f), ui->gold);
            else cv_skew(cv, r[0] + rh * 0.08f, r[1] + rh * 0.16f, r[0] + rh * 0.22f, r[1] + rh * 0.84f, rh * 0.12f, ui->gold, ui->accent);
        }
        if (q->style == OVS_BACK) {
            cv_rrect(cv, r[0], r[1], r[0] + rw, r[1] + 1, 0.5f, ui->bevel);
            float bw = fminf(rw * 0.65f, cv_text_w(q->left, is) + rh * 1.2f);
            float bx0 = r[0] + (rw - bw) / 2, by0 = cy - rh * 0.36f, bx1 = bx0 + bw, by1 = cy + rh * 0.36f, bcut = rh * 0.24f;
            cv_chamfer(cv, bx0, by0, bx1, by1, bcut, row == sel ? ui->accent : ui->tab_on, ui->accent2, 0);
            cv_chamfer_border(cv, bx0, by0, bx1, by1, bcut, 1.8f, ui->gold);
            cv_text(cv, r[0] + (rw - cv_text_w(q->left, is)) / 2, cy, q->left, is, ui->text);
            continue;
        }
        if (q->style == OVS_BUTTON) { float bw = fminf(rw, cv_text_w(q->left, is) + 4 * gap), b[4] = {r[0] + (rw - bw) / 2, cy - rh * 0.34f, bw, rh * 0.68f}; cv_button(cv, b, q->left, 1, row == sel); continue; }
        cv_text(cv, q->style == OVS_TITLE ? r[0] + rh * 0.22f : x0, cy, q->left, is, q->style == OVS_TITLE ? ui->gold : row == sel ? ui->text : ui->dim);
        if (q->right[0]) {
            int active_hi = !strcmp(q->right, "Enabled") || !strcmp(q->right, "Selected") || strchr(q->right, '*') != NULL;
            cv_text(cv, x1 - cv_text_w(q->right, is), cy, q->right, is, active_hi ? ui->gold : q->style == OVS_TITLE ? ui->border : ui->dim);
        }
        if (q->style == OVS_TITLE) cv_rrect(cv, r[0], r[1] + rh - 1.5f, r[0] + rw, r[1] + rh, 0.5f, ui->border);
    }
}
static void ov_panel(int st) {   // the pause menu, the text entry or the layout editor, for menu state st (dm_menu_state), into the panel's rows of the upload buffer
    ov_canvas cv = {g_ov.px, g_ov.w, 0, g_ov.h + g_ov.sh, g_ov.pw, g_ov.ph};
    for (uint32_t y = 0; y < g_ov.ph; y++) memset(g_ov.px + 4 * ((size_t)(cv.y0 + y) * g_ov.w), 0, (size_t)g_ov.pw * 4);
    if (st & OVT_ST) ov_text_panel(&cv);   // a text entry is open (dm_menu_state)
    else if (st & OVE_ST) ov_edit_panel(&cv, st, (float)g_sext.width, (float)g_sext.height);
    else if (st & OVS_ST) ov_save_panel(&cv, st);
    else ov_menu_panel(&cv, st);
}
// The phone window uses the same menu raster as Vulkan, independently of the external swapchain.
JNIEXPORT jint JNICALL Java_org_nx2a_ExternalActivity_externalMenuState(JNIEnv *env, jclass cls) { (void)env; (void)cls; return dm_menu_state(); }
JNIEXPORT jintArray JNICALL Java_org_nx2a_ExternalActivity_externalMenuPixels(JNIEnv *env, jclass cls, jint W, jint H, jint st) {
    (void)cls;
    if (W <= 0 || H <= 0 || W > 8192 || H > 8192 || st < 0) return NULL;
    float r[4]; ov_menu_rect((float)W, (float)H, r);
    uint32_t w = (uint32_t)(r[2] / 2) + 1, h = (uint32_t)(r[3] / 2) + 1, maxw = (uint32_t)W / 2;
    if (w > maxw) w = maxw;
    if (!w || !h || (size_t)w * h > 16 * 1024 * 1024) return NULL;
    uint8_t *pixels = calloc((size_t)w * h, 4); if (!pixels) return NULL;
    ov_canvas cv = {pixels, w, 0, 0, w, h};
    if (st & 0x10000) ov_text_panel(&cv);
    else if (st & OVE_ST) ov_edit_panel(&cv, st, (float)W, (float)H);
    else if (st & OVS_ST) ov_save_panel(&cv, st);
    else ov_menu_panel(&cv, st);
    size_t count = (size_t)w * h; jint *argb = malloc((count + 2) * sizeof *argb);
    if (!argb) { free(pixels); return NULL; }
    argb[0] = (jint)w; argb[1] = (jint)h;
    for (size_t i = 0; i < count; i++) { uint8_t *p = pixels + i * 4; argb[i + 2] = (jint)((uint32_t)p[3] << 24 | (uint32_t)p[0] << 16 | (uint32_t)p[1] << 8 | p[2]); }
    jintArray out = (*env)->NewIntArray(env, (jsize)(count + 2));
    if (out) (*env)->SetIntArrayRegion(env, out, 0, (jsize)(count + 2), argb);
    free(argb); free(pixels); return out;
}
static const char *ov_display_label(const ov_ctl *c) {
    if (!dm_overlay_xbox_layout || !dm_overlay_xbox_layout()) return c->label;
    if (c->btn == DM_BTN_A) return "B";
    if (c->btn == DM_BTN_B) return "A";
    if (c->btn == DM_BTN_X) return "Y";
    if (c->btn == DM_BTN_Y) return "X";
    if (c->btn == DM_BTN_ZL) return "LT";
    if (c->btn == DM_BTN_L) return "LB";
    if (c->btn == DM_BTN_R) return "RB";
    if (c->btn == DM_BTN_ZR) return "RT";
    return c->label;
}
static void ov_raster(uint8_t *px, uint32_t w, uint32_t h, uint32_t sh) {
    memset(px, 0, (size_t)w * (h + sh) * 4);
    int ts = h > 600 ? 3 : 2;
    for (int i = 0; i < OV_N && g_tt[g_ov.lay].ready != 1; i++) {   // (with a theme the controls are its sprites: the static layer stays empty)
        const ov_ctl *c = &OV_CTLS[i]; float b[4]; ov_box(c, (float)w, (float)h, b);
        if (c->kind == OV_MENU || ov_off(c)) continue;   // a sprite only; hidden by the player (the editor's open and close rasterize again)
        if (c->kind == OV_DPAD) {
            for (int k = 0; k < 4; k++) { float ox, oy, dr; ov_dpad_dir(k, &ox, &oy, &dr); ov_circle(px, w, h, b[0] + ox * b[2], b[1] + oy * b[2], dr * b[2], 2.5f); }
            continue;
        }
        if (ov_round(c)) ov_circle(px, w, h, b[0], b[1], b[2], c->kind == OV_BUTTON ? 2.5f : 3.0f);
        else ov_box_ring(px, w, h, c, b, 2.5f);
        int ls = ts; while (ls > 1 && PF_CAP * ls > fminf(b[2], b[3])) ls--;   // smaller on a small button (-, +)
        const char *lbl = ov_display_label(c);
        if (lbl[0]) ov_text(px, w, h, b[0], b[1], lbl, ls);
    }
    ov_canvas strip = {px, w, 0, 0, w, h + sh};
    for (int i = 0; i < SP_N; i++) {   // the sprites (the knobs are drawn only as sprites, where the finger has them)
        float x = g_ov.sp[i][0], y = g_ov.sp[i][1], r = g_ov.sp[i][2], b[4] = {x, y, r, g_ov.sp[i][3]}; if (!r) continue;
        if (i == SP_DISC) cv_disc(&strip, x, y, r, C_WHITE);
        else if (i == SP_BLACK || i == SP_WHITE || i == SP_ACCENT) { static const uint8_t k[4] = {0, 0, 0, 255}; cv_rrect(&strip, x - r, y - r, x + r, y + r, 0, i == SP_BLACK ? k : i == SP_WHITE ? C_WHITE : ov_ui_theme()->accent); }
        else if (OV_CTLS[i].kind == OV_MENU) ov_menu_icon(&strip, &OV_CTLS[i], b);
        else if (OV_CTLS[i].kind == OV_BUTTON) cv_box(&strip, &OV_CTLS[i], b, fminf(b[2], b[3]) * 0.07f, C_WHITE);   // inset as the disc's 0.93
        else ov_circle(px, w, h + sh, x, y, r, 2.5f);
    }
}
typedef struct { float pos[4], uv[4], alpha, rot; } ov_quad;
static float g_ov_rot;
static void ov_draw(VkCommandBuffer cb, const ov_quad *q) {
    ov_quad d = *q; d.rot = g_ov_rot;
    vkCmdPushConstants(cb, g_ov.layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof d, &d);
    vkCmdDraw(cb, 6, 1, 0, 0);
}
static void ov_rect(VkCommandBuffer cb, float x0, float y0, float x1, float y1, float u0, float v0, float u1, float v1, float alpha) {   // screen pixels, texels
    float W = (float)g_sext.width, H = (float)g_sext.height, tw = (float)g_ov.w, th = (float)(g_ov.h + g_ov.sh + g_ov.ph + g_ov.gh);
    ov_quad q = {{x0 / W * 2 - 1, y0 / H * 2 - 1, x1 / W * 2 - 1, y1 / H * 2 - 1}, {u0 / tw, v0 / th, u1 / tw, v1 / th}, alpha}; ov_draw(cb, &q);
}
static void ov_sprite(VkCommandBuffer cb, int i, float sx, float sy, float r, float alpha) {   // sprite i centred on screen pixel (sx, sy), r screen pixels in half width
    float k = r / g_ov.sp[i][2], hx = g_ov.sp[i][2] + 3, hy = g_ov.sp[i][3] + 3;
    ov_rect(cb, sx - hx * k, sy - hy * k, sx + hx * k, sy + hy * k, g_ov.sp[i][0] - hx, g_ov.sp[i][1] - hy, g_ov.sp[i][0] + hx, g_ov.sp[i][1] + hy, alpha);
}
// The theme's sprites (overlay_layout.h ov_tsprite): the design's CSS pixels scaled by the window's height over the design's (and dm_overlay_scale), each at its
// offset from its control's centre. Decorations first, then each control in the table's order: a held button, d-pad direction or stick in its held sprite,
// a stick's knob where the finger has it (as far as the design lets it travel); the menu button last (ov_theme_menu), over everything
static void ov_tsp(VkCommandBuffer cb, const ov_theme *t, const ov_tsprite *s, float cx, float cy, float k, float alpha) {
    float W = (float)g_sext.width, H = (float)g_sext.height, x0 = cx + s->ox * k, y0 = cy + s->oy * k, x1 = x0 + s->w / t->scale * k, y1 = y0 + s->h / t->scale * k;
    ov_quad q = {{x0 / W * 2 - 1, y0 / H * 2 - 1, x1 / W * 2 - 1, y1 / H * 2 - 1}, {s->u / t->w, s->v / t->h, (s->u + s->w) / t->w, (s->v + s->h) / t->h}, alpha}; ov_draw(cb, &q);
}
static float ov_glow(int64_t t, int64_t now) {   // a held button's glow: bright at the press, fading to a steady one
    if (!t) return 0;
    float f = (float)(now - t) / OV_FLASH_NS; return f >= 1 ? 0.22f : 0.22f + 0.48f * (1 - f) * (1 - f);
}
// The frame rate counter: the game's frames shown per second, measured over half a second, in the window's top left corner on a dark block
static float ov_fps_cell(void) {   // a character cell's width in texels: the widest advance of OV_FPS_CHARS (8 columns: A, O, T), a clear texel each side
    static int adv;
    if (!adv) for (const char *c = OV_FPS_CHARS; *c; c++) { char one[2] = {*c, 0}; int a = pf_width(dm_overlay_font(), one); if (a > adv) adv = a; }
    return (float)adv * g_ov.gs + 2;
}
static void ov_fps_glyphs(void) {   // the characters into the rows under the panel
    ov_canvas cv = {g_ov.px, g_ov.w, 0, g_ov.h + g_ov.sh + g_ov.ph, g_ov.w, g_ov.gh};
    int n = (int)strlen(OV_FPS_CHARS);   // white, then the same characters in red (a temperature too hot: ov_fps) after them
    for (int i = 0; i < 2 * n; i++) { char one[2] = {OV_FPS_CHARS[i % n], 0}; cv_text(&cv, i * ov_fps_cell() + 1 + g_ov.gs * 0.5f, g_ov.gh / 2.0f, one, (int)g_ov.gs, i < n ? C_WHITE : C_HOT); }
}
__attribute__((weak)) void dm_android_temps(int *soc, int *bat) { (void)soc; (void)bat; }   // (front_android.c; absent in other builds)
static void ov_fps(VkCommandBuffer cb, int64_t now) {   // one value a row: FPS, then the chip's and the battery's temperature where the device gives them
    static uint64_t n0; static int64_t t0; static int fps = -1;
    uint64_t n = atomic_load(&g_fps_frames);
    if (!t0 || now - t0 > 2000000000ll) { t0 = now; n0 = n; fps = -1; }   // the first frame, or after a pause in the presents (the menu, the background): measure anew
    else if (now - t0 >= 500000000ll) { fps = (int)((double)(n - n0) * 1e9 / (double)(now - t0) + 0.5); t0 = now; n0 = n; }
    char rows[3][16]; int nr = 0, hot[3] = {0};
    if (fps < 0) snprintf(rows[nr++], 16, "FPS --"); else snprintf(rows[nr++], 16, "FPS %d", fps > 999 ? 999 : fps);
    int soc = -1000, bat = -1000; dm_android_temps(&soc, &bat);   // front_android.c: the chip's hottest CPU / GPU zone and the battery, whole degrees C (-1000: not known)
    // red from where it is dangerously hot: the chip at 80 C (phones throttle hard in the high 80s), the battery at 45 C (Android's warnings and charging limits)
    if (soc > -100 && soc < 1000) { hot[nr] = soc >= 80; snprintf(rows[nr++], 16, "SOC %dC", soc); }
    if (bat > -100 && bat < 1000) { hot[nr] = bat >= 45; snprintf(rows[nr++], 16, "BAT %dC", bat); }
    float k = (float)g_sext.width / g_ov.w, cw = ov_fps_cell() * k, ch = (float)g_ov.gh * k, m = (float)g_sext.height * 0.02f, pad = ch * 0.2f, lh = ch * 1.1f;
    float bx = g_ov.sp[SP_BLACK][0], by = g_ov.sp[SP_BLACK][1], ax = g_ov.sp[SP_ACCENT][0], ay = g_ov.sp[SP_ACCENT][1], gy = (float)(g_ov.h + g_ov.sh + g_ov.ph); size_t wmax = 0;
    for (int r = 0; r < nr; r++) if (strlen(rows[r]) > wmax) wmax = strlen(rows[r]);
    float bar_w = fmaxf(3.0f, ch * 0.14f), box_y1 = m + 2 * pad + ch + (nr - 1) * lh;
    float box_x1 = m + bar_w + ch * 0.45f + wmax * cw, line_h = fmaxf(2.0f, ch * 0.08f);
    ov_rect(cb, m, m, box_x1, box_y1, bx - 2, by - 2, bx + 2, by + 2, 0.58f);
    ov_rect(cb, m, m, m + bar_w, box_y1, ax - 2, ay - 2, ax + 2, ay + 2, 0.95f);
    ov_rect(cb, m, m, box_x1, m + line_h, ax - 2, ay - 2, ax + 2, ay + 2, 0.85f);
    for (int r = 0; r < nr; r++) {
        float x = m + bar_w + ch * 0.22f, y = m + pad + r * lh;
        for (int i = 0; rows[r][i]; i++, x += cw) {
            const char *c = strchr(OV_FPS_CHARS, rows[r][i]); if (!c || rows[r][i] == ' ') continue;
            float u = (float)(c - OV_FPS_CHARS + (hot[r] ? (int)strlen(OV_FPS_CHARS) : 0)) * ov_fps_cell(); ov_rect(cb, x, y, x + cw, y + ch, u, gy, u + ov_fps_cell(), gy + g_ov.gh, 1);
        }
    }
}
static void ov_theme_draw(VkCommandBuffer cb, const ov_theme *t, float alpha) {   // (alpha: the player's opacity; each control at its own size factor)
    float W = (float)g_sext.width, H = (float)g_sext.height, k = H / t->dh * dm_overlay_scale(), b[4]; const ov_ctl *L = OV_LAYOUTS[t->layout];
    for (int j = 0; j < t->n; j++) if (t->sp[j].state == OVT_DECOR) { const ov_ctl *c = &L[t->sp[j].ctl]; if (ov_off(c)) continue; ov_box(c, W, H, b); ov_tsp(cb, t, &t->sp[j], b[0], b[1], k * ov_cscale(c), alpha); }
    for (int i = 0; i < OV_N; i++) {
        const ov_ctl *c = &L[i]; if (c->kind == OV_MENU || ov_off(c)) continue;
        ov_box(c, W, H, b); float kc = k * ov_cscale(c); int stick = c->kind == OV_STICK_L || c->kind == OV_STICK_R, held = c->kind != OV_DPAD && dm_overlay_pressed(i, 0) != 0;
        float kx = 0, ky = 0; if (stick) { dm_overlay_knob(c->kind == OV_STICK_R, &kx, &ky); kx *= t->travel * kc; ky *= t->travel * kc; }
        for (int j = 0; j < t->n; j++) {
            const ov_tsprite *s = &t->sp[j]; if (s->ctl != i || s->state == OVT_DECOR) continue;
            if (s->state == OVT_KNOB) { ov_tsp(cb, t, s, b[0] + kx, b[1] + ky, kc, alpha); continue; }
            int on = c->kind == OV_DPAD ? s->dir >= 0 && dm_overlay_pressed(i, OV_DPAD_BITS[s->dir]) != 0 : held;
            if (s->state == (on ? OVT_HELD : OVT_IDLE)) ov_tsp(cb, t, s, b[0], b[1], kc, alpha);
        }
    }
}
static void ov_theme_menu(VkCommandBuffer cb, const ov_theme *t, int i, float alpha) {
    const ov_ctl *c = &OV_LAYOUTS[t->layout][i]; float W = (float)g_sext.width, H = (float)g_sext.height, b[4]; ov_box(c, W, H, b);
    int held = dm_overlay_pressed(i, 0) != 0;
    for (int j = 0; j < t->n; j++) if (t->sp[j].ctl == i && t->sp[j].state == (held ? OVT_HELD : OVT_IDLE)) ov_tsp(cb, t, &t->sp[j], b[0], b[1], H / t->dh * dm_overlay_scale() * ov_cscale(c), alpha);
}
static void ov_block(VkCommandBuffer cb, int sp, float x0, float y0, float x1, float y1, float alpha) {   // a solid rectangle in a block sprite's colour
    float bx = g_ov.sp[sp][0], by = g_ov.sp[sp][1]; ov_rect(cb, x0, y0, x1, y1, bx - 2, by - 2, bx + 2, by + 2, alpha);
}
static void ov_frame(VkCommandBuffer cb, int sp, const float b[4], float t, float alpha) {   // a rectangle's outline around a control's box (b: ov_box), t pixels thick
    float x0 = b[0] - b[2] - t, x1 = b[0] + b[2] + t, y0 = b[1] - b[3] - t, y1 = b[1] + b[3] + t;
    ov_block(cb, sp, x0, y0, x1, y0 + t, alpha); ov_block(cb, sp, x0, y1 - t, x1, y1, alpha); ov_block(cb, sp, x0, y0 + t, x0 + t, y1 - t, alpha); ov_block(cb, sp, x1 - t, y0 + t, x1, y1 - t, alpha);
}
static void ov_render(VkCommandBuffer cb, int mode, int menu, int fps) {
    float W = (float)g_sext.width, H = (float)g_sext.height, op = dm_overlay_opacity();
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); int64_t now = (int64_t)ts.tv_sec * 1000000000 + ts.tv_nsec;
    int edit = menu >= 0 && !(menu & OVT_ST) && (menu & OVE_ST);   // the layout editor: the gamepad over the held frame, every control (shown or not)
    if (edit) mode = 1;
    float bx = g_ov.sp[SP_BLACK][0], by = g_ov.sp[SP_BLACK][1];
    if (menu >= 0 && !edit) {   // paused: the frame dimmed, the panel, and the menu button (which closes it)
        ov_rect(cb, 0, 0, W, H, bx - 2, by - 2, bx + 2, by + 2, 0.55f);
        float r[4]; ov_menu_rect(W, H, r);
        ov_rect(cb, r[0], r[1], r[0] + r[2], r[1] + r[3], 0, (float)(g_ov.h + g_ov.sh), (float)g_ov.pw, (float)(g_ov.h + g_ov.sh + g_ov.ph), 1);
    } else if (edit) {
        ov_rect(cb, 0, 0, W, H, bx - 2, by - 2, bx + 2, by + 2, 0.30f);
        if (menu & OVE_GRID_ON) {
            float step = H / OVE_GRID_ROWS, t = fmaxf(1, H * 0.001f);
            for (int i = 1; i * step < W; i++) { float x = i * step; ov_block(cb, SP_WHITE, x - t / 2, 0, x + t / 2, H, 0.20f); }
            for (int i = 1; i < OVE_GRID_ROWS; i++) { float y = i * step; ov_block(cb, SP_WHITE, 0, y - t / 2, W, y + t / 2, 0.20f); }
        }
    }
    const ov_theme *th = g_tt[g_ov.lay].ready == 1 ? g_tt[g_ov.lay].t : NULL; int tbound = 0;   // (the theme's texture bound)
    if ((menu < 0 || edit) && mode == 1 && th) {
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, g_ov.layout, 0, 1, &g_tt[g_ov.lay].set, 0, NULL); tbound = 1;
        ov_theme_draw(cb, th, op);
    } else if ((menu < 0 || edit) && mode == 1) {   // without a theme: the outlines (their opacity: 60% looks as they always did), the knobs and the glows
        float fo = fminf(1, op / 0.6f);
        ov_rect(cb, 0, 0, W, H, 0, 0, (float)g_ov.w, (float)g_ov.h, fo);
        for (int i = 0; i < OV_N; i++) { const ov_ctl *c = &OV_CTLS[i]; float b[4]; ov_box(c, W, H, b); if (ov_off(c)) continue;
            if (c->kind == OV_STICK_L || c->kind == OV_STICK_R) {
                float dx, dy; dm_overlay_knob(c->kind == OV_STICK_R, &dx, &dy); float travel = b[2] * (1 - OV_KNOB);   // the knob's edge reaches the ring
                ov_sprite(cb, i, b[0] + dx * travel, b[1] + dy * travel, b[2] * OV_KNOB, fo);
            } else if (c->kind == OV_BUTTON) { float g = ov_glow(dm_overlay_pressed(i, 0), now); if (g <= 0) continue;
                if (!ov_round(c)) ov_sprite(cb, i, b[0], b[1], b[2], g); else ov_sprite(cb, SP_DISC, b[0], b[1], b[2] * 0.93f, g); }
            else if (c->kind == OV_DPAD) for (int k = 0; k < 4; k++) {
                float g = ov_glow(dm_overlay_pressed(i, OV_DPAD_BITS[k]), now), ox, oy, dr; if (g <= 0) continue;
                ov_dpad_dir(k, &ox, &oy, &dr); ov_sprite(cb, SP_DISC, b[0] + ox * b[2], b[1] + oy * b[2], dr * b[2] * 0.93f, g);
            }
        }
    }
    for (int i = 0; i < OV_N; i++) if (OV_CTLS[i].kind == OV_MENU && mode && !ov_off(&OV_CTLS[i])) {   // the menu button, on top of the controls, where the player put it (not with DM_MENU_BUTTON=0)
        float ma = mode == 1 && (menu < 0 || edit) ? fmaxf(op, 0.5f) : OV_MENU_ALPHA;   // (findable at any opacity)
        if (th) { if (!tbound) { vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, g_ov.layout, 0, 1, &g_tt[g_ov.lay].set, 0, NULL); tbound = 1; }
                  ov_theme_menu(cb, th, i, ma); continue; }
        const ov_ctl *c = &OV_CTLS[i]; float b[4], g = ov_glow(dm_overlay_pressed(i, 0), now); ov_box(c, W, H, b);
        ov_sprite(cb, i, b[0], b[1], b[2], ma);
        if (g > 0) ov_sprite(cb, i, b[0], b[1], b[2], g);
    }
    if (tbound) vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, g_ov.layout, 0, 1, &g_ov.set, 0, NULL);   // the rest is the procedural texture's
    if (edit) {   // every control's box faintly, the chosen one in the accent colour; the toolbar; the prompt over a darker frame
        int sel = (menu >> 8 & 255) - 1; float t = fmaxf(2, H * 0.003f);
        for (int i = 0; i < OV_N; i++) { float b[4]; ov_box(&OV_CTLS[i], W, H, b);
            if (dm_overlay_hidden(dm_overlay_layout(), i)) ov_block(cb, SP_BLACK, b[0] - b[2], b[1] - b[3], b[0] + b[2], b[1] + b[3], 0.60f);   // hidden in play: darkened here
            if (i == sel) ov_frame(cb, SP_ACCENT, b, 2 * t, 1); else ov_frame(cb, SP_WHITE, b, t, 0.35f); }
        float tb[4], pr[4], a[4], p[4], y0 = (float)(g_ov.h + g_ov.sh); ov_ed_rects(tb, pr); ov_ed_rect(W, H, a); ov_ed_prompt_rect(W, H, p);
        ov_rect(cb, a[0], a[1], a[0] + a[2], a[1] + a[3], tb[0], y0 + tb[1], tb[0] + tb[2], y0 + tb[1] + tb[3], 1);
        if (menu & 1) {
            ov_rect(cb, 0, 0, W, H, bx - 2, by - 2, bx + 2, by + 2, 0.45f);
            ov_rect(cb, p[0], p[1], p[0] + p[2], p[1] + p[3], pr[0], y0 + pr[1], pr[0] + pr[2], y0 + pr[1] + pr[3], 1);
        }
    }
    if (fps && menu < 0) ov_fps(cb, now);
}
// the theme's atlas for a layout into its texture, once (overlay_theme.c reads it at the first present that shows the gamepad in that layout): copied in this
// present's command buffer; its staging buffer goes at a later present, once the copy has run (its slot's fence signalled, or the slot came round again)
static void ov_theme_upload(VkCommandBuffer cb, uint32_t k, int lay) {
    typeof(g_tt[0]) *T = &g_tt[lay];
    int theme_key = dm_overlay_theme_key();
    if (T->theme_key != theme_key && (T->ready || T->img || T->up)) {
        if (vkDeviceWaitIdle(V.dev) != VK_SUCCESS) { VKRED_ONCE(96, "could not wait for the GPU before changing the gamepad atlas"); return; }
        if (T->t) dm_overlay_theme_reload(T->t);
        if (T->up) { vkDestroyBuffer(V.dev, T->up, NULL); vkFreeMemory(V.dev, T->upm, NULL); T->up = VK_NULL_HANDLE; T->upm = VK_NULL_HANDLE; }
        if (T->view) vkDestroyImageView(V.dev, T->view, NULL);
        if (T->img) vkDestroyImage(V.dev, T->img, NULL);
        if (T->mem) vkFreeMemory(V.dev, T->mem, NULL);
        T->t = NULL; T->view = VK_NULL_HANDLE; T->img = VK_NULL_HANDLE; T->mem = VK_NULL_HANDLE; T->ready = 0;
    }
    T->theme_key = theme_key;
    if (T->up && (k == T->upk || vkWaitForFences(V.dev, 1, &g_pfence[T->upk], 1, 0) == VK_SUCCESS)) { vkDestroyBuffer(V.dev, T->up, NULL); vkFreeMemory(V.dev, T->upm, NULL); T->up = VK_NULL_HANDLE; T->upm = VK_NULL_HANDLE; }
    if (T->ready) return;
    const ov_theme *t = dm_overlay_theme(lay); T->ready = -1;
    if (!t || !t->px) return;
    VkImageCreateInfo ic = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, NULL, 0, VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, {(uint32_t)t->w, (uint32_t)t->h, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT,
        VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, NULL, VK_IMAGE_LAYOUT_UNDEFINED};
    VKCHK(vkCreateImage(V.dev, &ic, NULL, &T->img)); VkMemoryRequirements rq; vkGetImageMemoryRequirements(V.dev, T->img, &rq);
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, rq.size, vk_mem_type(rq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0)};
    VKCHK(vkAllocateMemory(V.dev, &ai, NULL, &T->mem)); VKCHK(vkBindImageMemory(V.dev, T->img, T->mem, 0));
    VkImageViewCreateInfo vi = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, NULL, 0, T->img, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, {0}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    VKCHK(vkCreateImageView(V.dev, &vi, NULL, &T->view));
    VkDeviceSize n = (VkDeviceSize)t->w * t->h * 4;
    VkBufferCreateInfo bc = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, n, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_SHARING_MODE_EXCLUSIVE};
    VKCHK(vkCreateBuffer(V.dev, &bc, NULL, &T->up)); VkMemoryRequirements bq; vkGetBufferMemoryRequirements(V.dev, T->up, &bq);
    VkMemoryAllocateInfo bi = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, bq.size, vk_mem_type(bq.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0)};
    VKCHK(vkAllocateMemory(V.dev, &bi, NULL, &T->upm)); VKCHK(vkBindBufferMemory(V.dev, T->up, T->upm, 0));
    void *px; VKCHK(vkMapMemory(V.dev, T->upm, 0, VK_WHOLE_SIZE, 0, &px)); memcpy(px, t->px, (size_t)n);   // (freeing the memory unmaps it)
    dm_overlay_theme_done(t);
    if (!T->set) {
        VkDescriptorSetAllocateInfo da = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, NULL, g_ov.pool, 1, &g_ov.dsl};
        if (vkAllocateDescriptorSets(V.dev, &da, &T->set)) { VKRED_ONCE(95, "overlay theme descriptor set failed: the gamepad is drawn without its theme"); return; }
    }
    VkDescriptorImageInfo ii = {g_ov.samp, T->view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet wr = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, T->set, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ii};
    vkUpdateDescriptorSets(V.dev, 1, &wr, 0, NULL);
    VkImageMemoryBarrier b = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, NULL, 0, VK_ACCESS_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, T->img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1, &b);
    VkBufferImageCopy c = {0, (uint32_t)t->w, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {(uint32_t)t->w, (uint32_t)t->h, 1}};
    vkCmdCopyBufferToImage(cb, T->up, T->img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c);
    b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT; b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL; b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, NULL, 0, NULL, 1, &b);
    T->t = t; T->upk = k; T->ready = 1;
}
static int overlay_ready(VkCommandBuffer cb, uint32_t k, int menu) {   // k: this present's slot (its fence is not signalled yet)
    uint32_t w = g_sext.width / 2, h = g_sext.height / 2; int lay = dm_overlay_layout();
    if (!g_ov.dsl) {
        VkDescriptorSetLayoutBinding b = {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL};
        VkDescriptorSetLayoutCreateInfo li = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL, 0, 1, &b}; VKCHK(vkCreateDescriptorSetLayout(V.dev, &li, NULL, &g_ov.dsl));
        VkPushConstantRange pr = {VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(ov_quad)};
        VkPipelineLayoutCreateInfo pl = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 1, &g_ov.dsl, 1, &pr}; VKCHK(vkCreatePipelineLayout(V.dev, &pl, NULL, &g_ov.layout));
        VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 3}; VkDescriptorPoolCreateInfo pi = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, NULL, 0, 3, 1, &ps};   // the procedural texture, a theme atlas per layout
        VKCHK(vkCreateDescriptorPool(V.dev, &pi, NULL, &g_ov.pool));
        VkDescriptorSetAllocateInfo ai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, NULL, g_ov.pool, 1, &g_ov.dsl}; VKCHK(vkAllocateDescriptorSets(V.dev, &ai, &g_ov.set));
        VkSamplerCreateInfo si = {VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, NULL, 0, VK_FILTER_LINEAR, VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_NEAREST,
            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE};
        VKCHK(vkCreateSampler(V.dev, &si, NULL, &g_ov.samp));
    }
    if (g_ov.pfmt != g_sfmt) {   // the pipeline renders into the swapchain's format (the last format's goes: swap_destroy waited for the device on every path that changes g_sfmt)
        if (g_ov.pipe) { vkDestroyPipeline(V.dev, g_ov.pipe, NULL); g_ov.pipe = VK_NULL_HANDLE; }
        VkShaderModule vm, fm;
        VkShaderModuleCreateInfo vc = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, sizeof overlay_vert_spv, overlay_vert_spv}; VKCHK(vkCreateShaderModule(V.dev, &vc, NULL, &vm));
        VkShaderModuleCreateInfo fc = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, sizeof overlay_frag_spv, overlay_frag_spv}; VKCHK(vkCreateShaderModule(V.dev, &fc, NULL, &fm));
        VkPipelineShaderStageCreateInfo ss[2] = {{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main", NULL},
                                                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main", NULL}};
        VkPipelineVertexInputStateCreateInfo vi = {VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia = {VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, NULL, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, 0};
        VkPipelineViewportStateCreateInfo vs = {VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, NULL, 0, 1, NULL, 1, NULL};
        VkPipelineRasterizationStateCreateInfo rs = {VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, NULL, 0, 0, 0, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, 0, 0, 0, 0, 1};
        VkPipelineMultisampleStateCreateInfo ms = {VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, NULL, 0, VK_SAMPLE_COUNT_1_BIT};
        VkPipelineColorBlendAttachmentState ba = {1, VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_OP_ADD, VK_BLEND_FACTOR_ZERO, VK_BLEND_FACTOR_ONE, VK_BLEND_OP_ADD, 0xf};
        VkPipelineColorBlendStateCreateInfo cbs = {VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, NULL, 0, 0, 0, 1, &ba};
        VkDynamicState dyn[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR}; VkPipelineDynamicStateCreateInfo dy = {VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, NULL, 0, 2, dyn};
        VkPipelineRenderingCreateInfo rci = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, NULL, 0, 1, &g_sfmt};
        if (!V.has_dynrender && g_ov.rp) { ov_fb_drop(); vkDestroyRenderPass(V.dev, g_ov.rp, NULL); g_ov.rp = VK_NULL_HANDLE; }   // the pass follows the swapchain's format, as the pipeline does
        VkRenderPass orp = V.has_dynrender ? VK_NULL_HANDLE : ov_rp();
        if (!V.has_dynrender && !orp) { vkDestroyShaderModule(V.dev, vm, NULL); vkDestroyShaderModule(V.dev, fm, NULL); return 0; }
        VkGraphicsPipelineCreateInfo ci = {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, orp ? NULL : &rci, 0, 2, ss, &vi, &ia, NULL, &vs, &rs, &ms, NULL, &cbs, &dy, g_ov.layout, orp};
        vk_pipeline_cache_pipeline_begin();
        VkResult r = vkCreateGraphicsPipelines(V.dev, V.pcache, 1, &ci, NULL, &g_ov.pipe);
        vk_pipeline_cache_pipeline_end();
        vk_pipeline_cache_changed();
        vkDestroyShaderModule(V.dev, vm, NULL); vkDestroyShaderModule(V.dev, fm, NULL);
        if (r) { VKRED_ONCE(92, "overlay pipeline failed: %d", r); return 0; }
        g_ov.pfmt = g_sfmt;
    }
    ov_theme_upload(cb, k, lay);
    if (g_ov.w != w || g_ov.h != h || g_ov.lay != lay || (g_tt[lay].ready != 1 && g_ov.cver != dm_overlay_custom_ver())) {   // (re)rasterize for this window size and layout
        g_ov.cver = dm_overlay_custom_ver();   // (and, without a theme, the player's own layout: the outlines are in the static layer)
        vkDeviceWaitIdle(V.dev);
        if (g_ov.view) { vkDestroyImageView(V.dev, g_ov.view, NULL); vkDestroyImage(V.dev, g_ov.img, NULL); vkFreeMemory(V.dev, g_ov.mem, NULL); vkDestroyBuffer(V.dev, g_ov.up, NULL); vkFreeMemory(V.dev, g_ov.upm, NULL); }
        g_ov.lay = lay; uint32_t sh = ov_layout_sprites(w, h); float mr[4]; ov_menu_rect((float)g_sext.width, (float)g_sext.height, mr);
        g_ov.pw = (uint32_t)(mr[2] / 2) + 1; g_ov.ph = (uint32_t)(mr[3] / 2) + 1; if (g_ov.pw > w) g_ov.pw = w;
        g_ov.gs = (uint32_t)fmaxf(2, roundf(h * 0.022f / PF_CAP)); g_ov.gh = PF_CAP * g_ov.gs + 4;   // the counter's characters: 2.2% of the window's height
        uint32_t th = h + sh + g_ov.ph + g_ov.gh;
        VkImageCreateInfo ic = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, NULL, 0, VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, {w, th, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, NULL, VK_IMAGE_LAYOUT_UNDEFINED};
        VKCHK(vkCreateImage(V.dev, &ic, NULL, &g_ov.img)); VkMemoryRequirements rq; vkGetImageMemoryRequirements(V.dev, g_ov.img, &rq);
        VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, rq.size, vk_mem_type(rq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0)};
        VKCHK(vkAllocateMemory(V.dev, &ai, NULL, &g_ov.mem)); VKCHK(vkBindImageMemory(V.dev, g_ov.img, g_ov.mem, 0));
        VkImageViewCreateInfo vi = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, NULL, 0, g_ov.img, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, {0}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        VKCHK(vkCreateImageView(V.dev, &vi, NULL, &g_ov.view));
        VkBufferCreateInfo bc = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, (VkDeviceSize)w * th * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_SHARING_MODE_EXCLUSIVE};
        VKCHK(vkCreateBuffer(V.dev, &bc, NULL, &g_ov.up)); VkMemoryRequirements bq; vkGetBufferMemoryRequirements(V.dev, g_ov.up, &bq);
        VkMemoryAllocateInfo bi = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, bq.size, vk_mem_type(bq.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0)};
        VKCHK(vkAllocateMemory(V.dev, &bi, NULL, &g_ov.upm)); VKCHK(vkBindBufferMemory(V.dev, g_ov.up, g_ov.upm, 0));
        void *px; VKCHK(vkMapMemory(V.dev, g_ov.upm, 0, VK_WHOLE_SIZE, 0, &px)); g_ov.px = px;
        g_ov.w = w; g_ov.h = h; g_ov.sh = sh; ov_raster(g_ov.px, w, h, sh); memset(g_ov.px + (size_t)w * (h + sh) * 4, 0, (size_t)w * (g_ov.ph + g_ov.gh) * 4); ov_fps_glyphs();
        VkDescriptorImageInfo ii = {g_ov.samp, g_ov.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkWriteDescriptorSet wr = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, g_ov.set, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ii};
        vkUpdateDescriptorSets(V.dev, 1, &wr, 0, NULL);
        g_ov.uploaded = 0; g_ov.panel = -1;
    }
    uint32_t y0 = 0, rows = g_ov.h + g_ov.sh + g_ov.ph + g_ov.gh;   // the rows to upload
    if (g_ov.uploaded && menu >= 0 && menu != g_ov.panel) {   // only the panel, after the last copy out of the buffer has run
        VkFence f[8]; uint32_t n = 0; for (uint32_t i = 0; i < 8; i++) if (i != k) f[n++] = g_pfence[i];
        vkWaitForFences(V.dev, n, f, 1, 1000000000ull);
        y0 = g_ov.h + g_ov.sh; rows = g_ov.ph; g_ov.uploaded = 0;
    }
    if (menu >= 0 && menu != g_ov.panel) { ov_panel(menu); g_ov.panel = menu; }
    if (!g_ov.uploaded) {
        VkImageMemoryBarrier b = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, NULL, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, y0 ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, g_ov.img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1, &b);
        VkBufferImageCopy c = {(VkDeviceSize)y0 * g_ov.w * 4, g_ov.w, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, (int32_t)y0, 0}, {g_ov.w, rows, 1}};
        vkCmdCopyBufferToImage(cb, g_ov.up, g_ov.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c);
        b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT; b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL; b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, NULL, 0, NULL, 1, &b);
        g_ov.uploaded = 1;
    }
    return 1;
}
// ---- frame pacing on the display (VK_GOOGLE_display_timing) ----
// Without a time of its own a frame goes on screen at the first vsync after it is latched. Mario vs. Donkey Kong at 60 fps on the Legion Y700's 120 Hz panel was ready about
// 4.6 ms before that latch (SurfaceFlinger's latency: 12.9 ms from ready to shown, GPU 9.5-10.5 ms a frame), and about one frame in ten missed it by a millisecond or so: shown
// for three vsyncs, the next one for one (11 of 125 frames each way, a visible stutter; Hades II's title, ready far earlier, showed every frame for two). Each frame now gets a
// desired present time: the last one's plus the game's period, on the display's vsync grid (anchored at a past frame's actual present time), half a vsync before that vsync so
// it cannot go out early. A frame that would not be ready in time moves the cadence to the first vsync it can make (a "resync": one longer frame, and from then on a vsync of
// slack). The pause menu's redraws carry no time. DM_VK_PACE=0 (live) presents without times
static uint64_t g_refresh_ns, g_pace_target, g_pace_ideal, g_pace_anchor, g_pace_n, g_pace_resync, g_pace_slip; static uint32_t g_pace_id; static int g_pace_on = 1;
static uint64_t mono_ns(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec; }
static void pace_reset(void) { g_pace_target = g_pace_ideal = g_pace_anchor = g_refresh_ns = 0; }
static uint64_t pace_snap(uint64_t t) {   // the first vsync at or after t on the grid through the anchor
    uint64_t r = g_refresh_ns, a = g_pace_anchor;
    if (t <= a) return a - (a - t) / r * r;
    return a + (t - a + r - 1) / r * r;
}
static uint64_t pace_desired(double period) {   // the frame's desired present time (0 = none)
    if (!V.has_dtiming || !g_swap) return 0;
    if (g_pace_n % 30 == 0) { const char *e = getenv("DM_VK_PACE"); g_pace_on = !(e && !atoi(e)); }
    uint64_t requested_ns = period > 0 ? (uint64_t)(period * 1e9) : 0;
    static uint64_t last_req_ns; static unsigned mode_poll;
    if (requested_ns != last_req_ns) { last_req_ns = requested_ns; mode_poll = 30; }
    // Poll immediately on mode changes, or sooner while the panel is slower than requested.
    unsigned poll_frames = mode_poll ? 1 : (requested_ns && requested_ns + 100000 < g_refresh_ns ? 15 : 120);
    if (mode_poll) mode_poll--;
    if (!g_refresh_ns || g_pace_n % poll_frames == 0) {
        VkRefreshCycleDurationGOOGLE rc;
        if (vkGetRefreshCycleDurationGOOGLE(V.dev, g_swap, &rc) == VK_SUCCESS && rc.refreshDuration > 1000000) {
            uint64_t delta = rc.refreshDuration > g_refresh_ns
                ? rc.refreshDuration - g_refresh_ns : g_refresh_ns - rc.refreshDuration;
            // Driver timing varies by a few microseconds within one display mode.
            if (delta > 100000) {
                g_refresh_ns = rc.refreshDuration;
                g_pace_target = g_pace_anchor = 0;
                VKLOG("[perf] display timing: refresh %.3f ms", g_refresh_ns / 1e6);
            }
        }
    }
    VkPastPresentationTimingGOOGLE pt[16]; uint32_t np = 16;
    if (vkGetPastPresentationTimingGOOGLE(V.dev, g_swap, &np, pt) >= 0)
        for (uint32_t i = 0; i < np; i++) {
            present_time_record(pt[i].presentID, pt[i].actualPresentTime);
            if (pt[i].actualPresentTime > g_pace_anchor) g_pace_anchor = pt[i].actualPresentTime;
            if (pt[i].desiredPresentTime && pt[i].actualPresentTime > pt[i].desiredPresentTime + g_refresh_ns) g_pace_slip++;   // went out a vsync or more after its own
        }
    g_pace_n++;
    if (g_pace_n % 600 == 0) VKLOG("[perf] display timing: %llu frames, %llu resyncs, %llu shown a vsync or more after their time (cumulative)%s",
                                   (unsigned long long)g_pace_n, (unsigned long long)g_pace_resync, (unsigned long long)g_pace_slip, g_pace_on ? "" : "; off (DM_VK_PACE=0)");
    if (!g_pace_on || !g_refresh_ns || !g_pace_anchor || period <= 0) { g_pace_target = 0; return 0; }
    // One frame per vsync (e.g. 120 fps on a 120 Hz panel, or target faster than the current panel mode):
    // do not schedule synthetic future present times that push ready frames out by extra vsyncs.
    if (requested_ns > 0 && requested_ns <= g_refresh_ns + 500000) { g_pace_target = 0; return 0; }
    // The earliest vsync this frame can make: its GPU work (submitted just before), the blit, then the latch a vsync before it is shown. When the cadence's next vsync is
    // earlier, the cadence restarts half a vsync further out than that, so the next frames have room for the jitter: restarting at the earliest itself made 31 long frames
    // in 4,200 (5 shown late), and going on until the target was under a vsync away made 54 in 3,600 go out late
    double vk_gpu_ms_recent(void); double g = vk_gpu_ms_recent();
    uint64_t gpu = (uint64_t)((g > 2 ? g : 2) * 1e6) + 1500000;
    if (requested_ns > g_refresh_ns && gpu > requested_ns - g_refresh_ns / 2)
        gpu = requested_ns - g_refresh_ns / 2;
    uint64_t now = mono_ns(), t = 0;
    if (g_pace_target) {
        uint64_t step = requested_ns > g_refresh_ns ? requested_ns : g_refresh_ns;
        g_pace_ideal += step;
        t = pace_snap(g_pace_ideal - g_refresh_ns / 2);
    }
    if (t < now + gpu + g_refresh_ns / 2) {
        if (g_pace_target) g_pace_resync++;
        t = pace_snap(now + gpu + g_refresh_ns);
        g_pace_ideal = t;
    }
    g_pace_target = t;
    return t - g_refresh_ns / 2;
}
extern __attribute__((weak)) void dm_android_temps(int *soc, int *bat);
extern __attribute__((weak)) int dm_android_thermal_status(void);
static int present_is_warm(void) {
    static int64_t last_ns; static int cached;
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    int64_t now = (int64_t)ts.tv_sec * 1000000000ll + ts.tv_nsec;
    if (now - last_ns < 2000000000ll) return cached;
    last_ns = now;
    int soc = -1000, bat = -1000, st = dm_android_thermal_status ? dm_android_thermal_status() : -1;
    if (dm_android_temps) dm_android_temps(&soc, &bat);
    cached = (soc > -100 && soc >= 60) || (bat > -100 && bat >= 36) || st >= 2;
    return cached;
}
static void present_window(vkimg_t *im, const int crop[4], double period, uint64_t ticket) {   // period: the game's frame period (s); < 0 for a redraw (ticket 0)
    uint32_t k = g_pi++ % 8;
    vkWaitForFences(V.dev, 1, &g_pfence[k], 1, UINT64_MAX);
    static uint32_t max_inflight;
    if (!max_inflight) {
        const char *e = getenv("DM_VK_MAX_INFLIGHT"); int v = e && *e ? atoi(e) : 8;
        max_inflight = (uint32_t)(v < 1 ? 1 : v > 8 ? 8 : v);
    }
    if (max_inflight < 8) vkWaitForFences(V.dev, 1, &g_pfence[(k + 8 - max_inflight) % 8], 1, UINT64_MAX);
    VkFormat want = im->fmt == VK_FORMAT_R8G8B8A8_SRGB || im->fmt == VK_FORMAT_B8G8R8A8_SRGB || im->fmt == VK_FORMAT_A8B8G8R8_SRGB_PACK32 ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;
    if (!g_swap) { g_want = want; if (!swap_make()) return; }
    else if (ticket && want != g_want) { g_want = want; swap_destroy(); if (!swap_make()) return; }   // once, at the first present of the other kind
    uint32_t idx; VkResult r = vkAcquireNextImageKHR(V.dev, g_swap, UINT64_MAX, g_acq[k], VK_NULL_HANDLE, &idx);
    if (r == VK_ERROR_OUT_OF_DATE_KHR) { swap_destroy(); if (!swap_make()) return; r = vkAcquireNextImageKHR(V.dev, g_swap, UINT64_MAX, g_acq[k], VK_NULL_HANDLE, &idx); }
    if (r < 0) { VKRED_ONCE(90, "vkAcquireNextImageKHR: %d", r); return; }
    vkResetFences(V.dev, 1, &g_pfence[k]);
    int turned = g_pre != VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;   // composed into g_rot.img, then copied turned into the swapchain image
    VkImage tgt = turned ? g_rot.img : g_simg[idx]; VkImageView tview = turned ? g_rot.view : g_sview[idx];
    VkCommandBuffer cb = g_pcb[k];
    VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT}; vkBeginCommandBuffer(cb, &bi);
    int cx = crop ? crop[0] : 0, cy = crop ? crop[1] : 0, cw = crop && crop[2] ? crop[2] : (int)im->w, ch = crop && crop[3] ? crop[3] : (int)im->h;
    // A window can keep its previous crop while replacing its output texture.
    // A Vulkan blit must stay inside the texture it actually received.
    if (cx < 0 || cy < 0 || cx >= (int)im->w || cy >= (int)im->h) cx = cy = 0;
    if (cw < 1 || cw > (int)im->w - cx) cw = (int)im->w - cx;
    if (ch < 1 || ch > (int)im->h - cy) ch = (int)im->h - cy;
    static int log_extents = -1;
    if (log_extents < 0) {
        const char *setting = getenv("DM_VK_PRESENT_EXTENTS");
        log_extents = setting && atoi(setting) != 0;
    }
    if (log_extents) {
        // present_window runs under g_present_mu, including redraws.
        static int last[6];
        static unsigned changes;
        int current[] = {(int)im->w, (int)im->h, cx, cy, cw, ch};
        if (memcmp(last, current, sizeof current)) {
            memcpy(last, current, sizeof current);
            if (changes++ < 64)
                VKLOG("present %llu: source %ux%u crop %d,%d %dx%d",
                      (unsigned long long)ticket, im->w, im->h, cx, cy, cw, ch);
        }
    }
    double s = fmin((double)g_sext.width / cw, (double)g_sext.height / ch); int dw = (int)(cw * s), dh = (int)(ch * s), dx = ((int)g_sext.width - dw) / 2, dy = ((int)g_sext.height - dh) / 2;
    vk_pic_set((float)dx / g_sext.width, (float)dy / g_sext.height, (float)dw / g_sext.width, (float)dh / g_sext.height);
    int external = dm_external_active();
    int ovm = external ? 0 : dm_overlay_visible(), menu = external ? -1 : dm_menu_state(), fps = dm_overlay_fps();
    int want_ov = (ovm || menu >= 0 || fps);
    int use_cas = cas_enabled() && im->img && (im->usage & VK_IMAGE_USAGE_SAMPLED_BIT) &&
                  im->vtype == VK_IMAGE_VIEW_TYPE_2D && im->samples == 1 && cas_setup();
    if (use_cas && !turned && !want_ov && cas_sharp() <= 0.0f) use_cas = 0;
    int direct_rot = 0;
    VkImage out_img = VK_NULL_HANDLE;
    VkImageView out_view = VK_NULL_HANDLE;
    VkExtent2D out_ext = g_sext;
    VkFramebuffer cfb = VK_NULL_HANDLE;
    if (use_cas) {
        direct_rot = turned;
        out_img = direct_rot ? g_simg[idx] : tgt;
        out_view = direct_rot ? g_sview[idx] : tview;
        out_ext = direct_rot ? g_next : g_sext;
        if (!V.has_dynrender && !(cfb = cas_fb(idx, out_view, out_ext))) use_cas = 0;
    }
    float sharp = cas_sharp();
    int two_pass_fsr = use_cas && sharp >= 0.65f && !present_is_warm() &&
                       ((int64_t)dw * 100 > (int64_t)cw * 110 || (int64_t)dh * 100 > (int64_t)ch * 110) &&
                       cas_mid_ensure((uint32_t)dw, (uint32_t)dh);
    vk_barrier_present(cb, use_cas);   // after everything submitted before on this queue
    if (use_cas && !im->full) {
        VkImageViewCreateInfo vi = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, NULL, 0, im->img, VK_IMAGE_VIEW_TYPE_2D, im->fmt, {0}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        if (vkCreateImageView(V.dev, &vi, NULL, &im->full) != VK_SUCCESS) { im->full = VK_NULL_HANDLE; use_cas = 0; two_pass_fsr = 0; }
    }
    VkImageLayout lay;
    if (use_cas) {
        int has_ov = want_ov && overlay_ready(cb, k, menu);
        if (im->layout == VK_IMAGE_LAYOUT_UNDEFINED) {
            barrier_stage(cb, im->img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
            im->layout = VK_IMAGE_LAYOUT_GENERAL;
        }
        VkDescriptorImageInfo ii = {g_cas.samp, im->full, VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet wr = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, g_cas.set[k], 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ii};
        vkUpdateDescriptorSets(V.dev, 1, &wr, 0, NULL);
        float iw = (float)im->w, ih = (float)im->h;
        float u0 = cx / iw, u1 = (cx + cw) / iw;
        float v0 = vk_window_bottom_up() ? (cy + ch) / ih : cy / ih;
        float v1 = vk_window_bottom_up() ? cy / ih : (cy + ch) / ih;
        float rot_flag = direct_rot ? (g_pre == VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR ? 1.0f : -1.0f) : 0.0f;
        if (two_pass_fsr) {
            // Pass 1 (Pure 12-tap EASU): src -> mid_img at exact display content size (dw x dh).
            barrier_stage(cb, g_cas.mid_img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                          VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
            if (V.has_dynrender) {
                VkRenderingAttachmentInfo mca = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, NULL, g_cas.mid_view, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                                 0, NULL, VK_IMAGE_LAYOUT_UNDEFINED, VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_STORE, {{0}}};
                VkRenderingInfo mri = {VK_STRUCTURE_TYPE_RENDERING_INFO, NULL, 0, {{0, 0}, g_cas.mid_ext}, 1, 0, 1, &mca, NULL, NULL};
                vkCmdBeginRendering(cb, &mri);
            } else {
                VkRenderPassBeginInfo mrbi = {VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, NULL, cas_rp(0), g_cas.mid_fb, {{0, 0}, g_cas.mid_ext}, 0, NULL};
                vkCmdBeginRenderPass(cb, &mrbi, VK_SUBPASS_CONTENTS_INLINE);
            }
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, g_cas.pipe[2]);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, g_cas.layout, 0, 1, &g_cas.set[k], 0, NULL);
            VkViewport mvp = {0, 0, (float)g_cas.mid_ext.width, (float)g_cas.mid_ext.height, 0, 1};
            VkRect2D msc = {{0, 0}, g_cas.mid_ext};
            vkCmdSetViewport(cb, 0, 1, &mvp); vkCmdSetScissor(cb, 0, 1, &msc);
            float mpc[20] = {
                -1.0f, -1.0f, 1.0f, 1.0f,
                u0, v0, u1 - u0, v1 - v0,
                iw, ih, 1.0f / iw, 1.0f / ih,
                (cx + 0.5f) / iw, (cy + 0.5f) / ih, (cx + cw - 0.5f) / iw, (cy + ch - 0.5f) / ih,
                cas_sharp_effective(sharp), 2.0f, 0.0f, 0.0f
            };
            vkCmdPushConstants(cb, g_cas.layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof mpc, mpc);
            vkCmdDraw(cb, 6, 1, 0, 0);
            if (V.has_dynrender) vkCmdEndRendering(cb); else vkCmdEndRenderPass(cb);
            barrier_stage(cb, g_cas.mid_img, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                          VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
        }
        barrier_stage(cb, out_img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
        int borders = (dx > 0 || dy > 0 || dw < (int)g_sext.width || dh < (int)g_sext.height);
        VkRenderingAttachmentInfo ca = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, NULL, out_view, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, 0, NULL, VK_IMAGE_LAYOUT_UNDEFINED,
                                        borders ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_STORE, {.color = {{0, 0, 0, 1}}}};
        VkRenderingInfo ri = {VK_STRUCTURE_TYPE_RENDERING_INFO, NULL, 0, {{0, 0}, out_ext}, 1, 0, 1, &ca, NULL, NULL};
        int fsr_idx = two_pass_fsr ? 1 : (sharp <= 0.0f ? 0 : (sharp < 0.65f ? 3 : 1));
        if (V.has_dynrender) {
            vkCmdBeginRendering(cb, &ri);
        } else {
            VkClearValue cv = {.color = {{0, 0, 0, 1}}};
            VkRenderPassBeginInfo rbi = {VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, NULL, cas_rp(borders), cfb, {{0, 0}, out_ext}, borders ? 1u : 0u, borders ? &cv : NULL};
            vkCmdBeginRenderPass(cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
        }
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, g_cas.pipe[fsr_idx]);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, g_cas.layout, 0, 1, &g_cas.set[two_pass_fsr ? 8 : k], 0, NULL);
        VkViewport cvp = {0, 0, (float)out_ext.width, (float)out_ext.height, 0, 1};
        VkRect2D csc = {{0, 0}, out_ext};
        vkCmdSetViewport(cb, 0, 1, &cvp); vkCmdSetScissor(cb, 0, 1, &csc);
        float mw = (float)g_cas.mid_ext.width, mh = (float)g_cas.mid_ext.height;
        float pc[20] = {
            (float)dx / g_sext.width * 2.0f - 1.0f, (float)dy / g_sext.height * 2.0f - 1.0f,
            (float)(dx + dw) / g_sext.width * 2.0f - 1.0f, (float)(dy + dh) / g_sext.height * 2.0f - 1.0f,
            two_pass_fsr ? 0.0f : u0, two_pass_fsr ? 0.0f : v0, two_pass_fsr ? 1.0f : (u1 - u0), two_pass_fsr ? 1.0f : (v1 - v0),
            two_pass_fsr ? mw : iw, two_pass_fsr ? mh : ih, two_pass_fsr ? (1.0f / mw) : (1.0f / iw), two_pass_fsr ? (1.0f / mh) : (1.0f / ih),
            two_pass_fsr ? (0.5f / mw) : ((cx + 0.5f) / iw), two_pass_fsr ? (0.5f / mh) : ((cy + 0.5f) / ih),
            two_pass_fsr ? (1.0f - 0.5f / mw) : ((cx + cw - 0.5f) / iw), two_pass_fsr ? (1.0f - 0.5f / mh) : ((cy + ch - 0.5f) / ih),
            (cas_sharp_effective(sharp) != sharp) ? cas_sharp_effective(sharp) : (two_pass_fsr ? 0.78f : sharp), (float)fsr_idx, rot_flag, 0.0f
        };
        vkCmdPushConstants(cb, g_cas.layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof pc, pc);
        vkCmdDraw(cb, 6, 1, 0, 0);
        if (has_ov) {
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, g_ov.pipe);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, g_ov.layout, 0, 1, &g_ov.set, 0, NULL);
            vkCmdSetViewport(cb, 0, 1, &cvp); vkCmdSetScissor(cb, 0, 1, &csc);
            g_ov_rot = rot_flag;
            ov_render(cb, ovm, menu, fps);
            g_ov_rot = 0.0f;
        }
        if (V.has_dynrender) vkCmdEndRendering(cb); else vkCmdEndRenderPass(cb);
        lay = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    } else {
        if (turned && !g_rot.img) {
            if (rot_setup()) {
                tgt = g_rot.img; tview = g_rot.view;
            } else {
                // If g_rot setup fails during fallback, blit directly to swapchain image.
                tgt = g_simg[idx]; tview = g_sview[idx]; turned = 0;
            }
        }
        barrier_stage(cb, tgt, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
        if (dx > 0 || dy > 0 || dw < (int)g_sext.width || dh < (int)g_sext.height) {
            VkClearColorValue black = {{0, 0, 0, 1}}; VkImageSubresourceRange rg = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            vkCmdClearColorImage(cb, tgt, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1, &rg);
        }
        VkImageBlit b = {{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {{cx, cy, 0}, {cx + cw, cy + ch, 1}}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {{dx, dy, 0}, {dx + dw, dy + dh, 1}}};
        if (vk_window_bottom_up()) { b.srcOffsets[0].y = cy + ch; b.srcOffsets[1].y = cy; }   // lower-left origin: the window image is stored bottom-up (gfx_vk_exec.c)
        if (im->layout == VK_IMAGE_LAYOUT_UNDEFINED) { barrier_stage(cb, im->img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT); im->layout = VK_IMAGE_LAYOUT_GENERAL; }   // an imported frame buffer, first shown (gl_android.c)
        vkCmdBlitImage(cb, im->img, VK_IMAGE_LAYOUT_GENERAL, tgt, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &b, VK_FILTER_LINEAR);
        lay = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        if (want_ov && overlay_ready(cb, k, menu) && (V.has_dynrender || ov_fb(idx))) {   // without dynamic rendering, only with the image's framebuffer
            barrier_stage(cb, tgt, lay, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                          VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
            lay = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            VkRenderingAttachmentInfo ca = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, NULL, tview, lay, 0, NULL, VK_IMAGE_LAYOUT_UNDEFINED, VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE};
            VkRenderingInfo ri = {VK_STRUCTURE_TYPE_RENDERING_INFO, NULL, 0, {{0, 0}, g_sext}, 1, 0, 1, &ca, NULL, NULL};
            VkFramebuffer ofb = V.has_dynrender ? VK_NULL_HANDLE : ov_fb(idx);
            if (V.has_dynrender) vkCmdBeginRendering(cb, &ri);
            else { VkRenderPassBeginInfo rbi = {VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, NULL, g_ov.rp, ofb, {{0, 0}, g_sext}, 0, NULL};
                   vkCmdBeginRenderPass(cb, &rbi, VK_SUBPASS_CONTENTS_INLINE); }
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, g_ov.pipe);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, g_ov.layout, 0, 1, &g_ov.set, 0, NULL);
            VkViewport vp = {0, 0, (float)g_sext.width, (float)g_sext.height, 0, 1}; VkRect2D sc = {{0, 0}, g_sext};
            vkCmdSetViewport(cb, 0, 1, &vp); vkCmdSetScissor(cb, 0, 1, &sc);
            ov_render(cb, ovm, menu, fps);
            if (V.has_dynrender) vkCmdEndRendering(cb); else vkCmdEndRenderPass(cb);
        }
    }
    if (turned && !direct_rot) {
        VkPipelineStageFlags src_s = lay == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL ? VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT : VK_PIPELINE_STAGE_TRANSFER_BIT;
        VkAccessFlags src_a = lay == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL ? VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT : VK_ACCESS_TRANSFER_WRITE_BIT;
        VkImageMemoryBarrier rb[2] = {
            {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, NULL, src_a, VK_ACCESS_SHADER_READ_BIT, lay, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
             VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, g_rot.img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
            {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, NULL, 0, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
             VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, g_simg[idx], {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}}
        };
        vkCmdPipelineBarrier(cb, src_s | VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0, 0, NULL, 0, NULL, 2, rb);
        VkRenderingAttachmentInfo ra = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, NULL, g_sview[idx], VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, 0, NULL, VK_IMAGE_LAYOUT_UNDEFINED,
                                        VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_STORE};
        VkRenderingInfo rri = {VK_STRUCTURE_TYPE_RENDERING_INFO, NULL, 0, {{0, 0}, g_next}, 1, 0, 1, &ra, NULL, NULL};
        vkCmdBeginRendering(cb, &rri);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, g_rot.pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, g_rot.layout, 0, 1, &g_rot.set, 0, NULL);
        VkViewport vp = {0, 0, (float)g_next.width, (float)g_next.height, 0, 1}; VkRect2D sc = {{0, 0}, g_next};
        vkCmdSetViewport(cb, 0, 1, &vp); vkCmdSetScissor(cb, 0, 1, &sc);
        // Where each point (u, v) of the panel's image reads the window's picture: the turn the compositor would have made, a quarter turn clockwise for
        // ROTATE_90 (u, v) -> (v, 1 - u), anticlockwise for ROTATE_270 (u, v) -> (1 - v, u)
        static const float cw[6] = {0, 1, -1, 0, 0, 1}, ccw[6] = {0, -1, 1, 0, 1, 0};
        vkCmdPushConstants(cb, g_rot.layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof cw, g_pre == VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR ? cw : ccw);
        vkCmdDraw(cb, 3, 1, 0, 0);
        vkCmdEndRendering(cb);
        barrier_stage(cb, g_simg[idx], VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                      VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0);
    } else {
        barrier_stage(cb, g_simg[idx], lay, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                      lay == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL ? VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT : VK_PIPELINE_STAGE_TRANSFER_BIT,
                      lay == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL ? VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT : VK_ACCESS_TRANSFER_WRITE_BIT,
                      VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0);
    }
    vkEndCommandBuffer(cb);
    VkPipelineStageFlags ws = (turned || use_cas) ? VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT : VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO, NULL, 1, &g_acq[k], &ws, 1, &cb, 1, &g_done_sem[k]};
    extern pthread_mutex_t g_vk_queue_mu;
    pthread_mutex_lock(&g_vk_queue_mu);
    r = vkQueueSubmit(V.q, 1, &si, g_pfence[k]);
    if (r) { pthread_mutex_unlock(&g_vk_queue_mu); VKRED_ONCE(91, "present submit failed (%d)", r); return; }
    VkPresentInfoKHR pi = {VK_STRUCTURE_TYPE_PRESENT_INFO_KHR, NULL, 1, &g_done_sem[k], 1, &g_swap, &idx, NULL};
    VkPresentTimeGOOGLE ptm = {++g_pace_id, period >= 0 ? pace_desired(period) : 0};
    VkPresentTimesInfoGOOGLE pti = {VK_STRUCTURE_TYPE_PRESENT_TIMES_INFO_GOOGLE, NULL, 1, &ptm};
    if (V.has_dtiming) pi.pNext = &pti;
    r = vkQueuePresentKHR(V.q, &pi);
    if (V.has_dtiming && r >= 0) present_time_map(ptm.presentID, ticket);
    pthread_mutex_unlock(&g_vk_queue_mu);
    if (r == VK_ERROR_OUT_OF_DATE_KHR) swap_destroy();
    else if (r == VK_SUBOPTIMAL_KHR && g_pre != VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR) {   // the device turned over (ROTATE_90 <-> ROTATE_270): a swapchain for the new turn
        VkSurfaceCapabilitiesKHR c; vkGetPhysicalDeviceSurfaceCapabilitiesKHR(V.pd, g_surf, &c);
        if ((c.currentTransform & (VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR | VK_SURFACE_TRANSFORM_ROTATE_270_BIT_KHR)) != (VkSurfaceTransformFlagsKHR)g_pre) swap_destroy();
    }
}
// headless frame shots
static int shot_wanted(uint64_t n) {
    static uint64_t until; const char *k = getenv("DM_VK_SHOTS");   // a DM_CTL "env DM_VK_SHOTS=N" line: each of the next N presents (a transition caught frame by frame)
    if (k && atoi(k) > 0) { until = n + (uint64_t)atoi(k); setenv("DM_VK_SHOTS", "0", 1); VKLOG("frame shots: presents %llu to %llu", (unsigned long long)n, (unsigned long long)until - 1); }
    if (n < until) return 1;
    static const char *e; static int init; if (!init) { init = 1; e = getenv("DM_VK_SHOT"); }
    if (!e) return 0;
    for (const char *p = e; *p;) { char *end; unsigned long long v = strtoull(p, &end, 10); if (end == p) break; if (v == n) return 1; p = *end == ',' ? end + 1 : end; }
    return 0;
}
static void shot(vkimg_t *im, uint64_t n) {
    void mtl_sub_begin(void); uint64_t mtl_sub_commit(void); int mtl_wait(uint64_t, uint64_t);
    uint32_t w = im->w, h = im->h; VkBuffer sb; VkDeviceSize so;
    mtl_sub_begin();
    uint8_t *p = vk_scratch((VkDeviceSize)w * h * 4, 16, &sb, &so);
    VkCommandBuffer cb = vk_cmd(); vk_img_barrier_all(cb);
    VkBufferImageCopy c = {so, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {w, h, 1}};
    vkCmdCopyImageToBuffer(cb, im->img, VK_IMAGE_LAYOUT_GENERAL, sb, 1, &c);
    mtl_wait(mtl_sub_commit(), ~0ull);
    const char *dir = getenv("DM_VK_SHOT_DIR"); if (!dir) dir = getenv("DM_ROOT"); if (!dir) dir = ".";
    char path[1024]; snprintf(path, sizeof path, "%s/frame_%06llu.ppm", dir, (unsigned long long)n);
    FILE *f = fopen(path, "wb");
    if (!f) { VKLOG("[RED] cannot write %s", path); return; }
    fprintf(f, "P6\n%u %u\n255\n", w, h);
    int bgra = im->fmt == VK_FORMAT_B8G8R8A8_UNORM || im->fmt == VK_FORMAT_B8G8R8A8_SRGB;
    uint8_t *row = malloc((size_t)w * 3);
    for (uint32_t y = 0; y < h; y++) { const uint8_t *s = p + (size_t)y * w * 4; for (uint32_t x = 0; x < w; x++) { row[3 * x] = s[4 * x + (bgra ? 2 : 0)]; row[3 * x + 1] = s[4 * x + 1]; row[3 * x + 2] = s[4 * x + (bgra ? 0 : 2)]; } fwrite(row, 1, (size_t)w * 3, f); }
    free(row); fclose(f);
    VKLOG("frame %llu written to %s (%ux%u)", (unsigned long long)n, path, w, h);
}
static pthread_mutex_t g_present_mu = PTHREAD_MUTEX_INITIALIZER;   // the swapchain against the window going away (vk_window_lost, on the main thread)
void vk_window_lost(void) { pthread_mutex_lock(&g_present_mu); swap_destroy(); g_win = NULL; pthread_mutex_unlock(&g_present_mu); }
// The present thread: mtl_present only queues the frame and returns (as on Apple), so the game thread never waits in vkAcquireNextImageKHR or on the
// swapchain's fences (a FIFO swapchain blocks there until a vsync); the window texture is not drawn again before its blit, because NVN's acquire waits for
// its ticket (mtl_present_wait), and the blit's submission comes after the frame's own on the one queue. DM_VK_SYNC_PRESENT=1 presents on the game thread.
#define PQ_N 4
static struct { vkimg_t *im; int crop[4], has_crop; uint64_t n; double period; } g_pq[PQ_N];
static uint64_t g_pq_head, g_pq_tail, g_pq_done;   // queued [tail, head), presents up to ticket g_pq_done are blitted
static pthread_mutex_t g_pq_mu = PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t g_pq_cv = PTHREAD_COND_INITIALIZER;
// While the game is held (the pause menu) no frame comes: dm_overlay_redraw presents the last one again with what the overlay now shows.
static _Atomic int g_redraw;
void dm_overlay_redraw(void) { atomic_store(&g_redraw, 1); pthread_mutex_lock(&g_pq_mu); pthread_cond_broadcast(&g_pq_cv); pthread_mutex_unlock(&g_pq_mu); }
static void *present_thread(void *arg) {
    (void)arg; pthread_setname_np(pthread_self(), "vk present");
    extern __attribute__((weak)) void dm_perf_guest_thread(void);
    if (dm_perf_guest_thread) dm_perf_guest_thread();
    typeof(g_pq[0]) last = {0};
    for (;;) {
        pthread_mutex_lock(&g_pq_mu);
        while (g_pq_tail == g_pq_head && !atomic_load(&g_redraw)) pthread_cond_wait(&g_pq_cv, &g_pq_mu);
        atomic_store(&g_redraw, 0);
        if (g_pq_tail == g_pq_head) {   // a redraw, no new frame
            pthread_mutex_unlock(&g_pq_mu);
            if (last.im) { pthread_mutex_lock(&g_present_mu); if (swap_make()) present_window(last.im, last.has_crop ? last.crop : NULL, -1, 0); pthread_mutex_unlock(&g_present_mu); }
            continue;
        }
        typeof(g_pq[0]) e = g_pq[g_pq_tail % PQ_N];
        pthread_mutex_unlock(&g_pq_mu);
        if (e.im) {
            last = e;
            extern int vk_fg_frame(vkimg_t *game, vkimg_t *gen_out[3], uint64_t *hold_ns, uint64_t vsync_ns);
            vkimg_t *fg_gen[3] = {0}; uint64_t fg_hold = 0;
            uint64_t vsync_ns = g_refresh_ns ? g_refresh_ns : 16666667ull;
            int fg_n = vk_fg_frame(e.im, fg_gen, &fg_hold, vsync_ns);
            if (fg_n > 0) atomic_fetch_add(&g_fps_frames, (uint64_t)fg_n);
            pthread_mutex_lock(&g_present_mu);
            if (swap_make()) {
                if (fg_n > 0) {
                    double sub_p = e.period > 0 ? e.period / (double)(fg_n + 1) : (fg_hold > 0 ? (double)fg_hold / 1e9 : -1);
                    for (int g = 0; g < fg_n; g++) {
                        if (fg_gen[g]) present_window(fg_gen[g], e.has_crop ? e.crop : NULL, sub_p, 0);
                    }
                    present_window(e.im, e.has_crop ? e.crop : NULL, sub_p, e.n);
                } else {
                    present_window(e.im, e.has_crop ? e.crop : NULL, e.period, e.n);
                }
            }
            pthread_mutex_unlock(&g_present_mu);
        }
        pthread_mutex_lock(&g_pq_mu); g_pq_tail++; g_pq_done = e.n; pthread_cond_broadcast(&g_pq_cv); pthread_mutex_unlock(&g_pq_mu);
    }
    return NULL;
}
static void present_thread_start(void) { pthread_t t; pthread_create(&t, NULL, present_thread, NULL); pthread_detach(t); }
static uint64_t present_enqueue(vkimg_t *im, const int crop[4], uint64_t n, double period) {   // im NULL: nothing to show, the ticket still completes in order
    static int sync = -1; static pthread_once_t once = PTHREAD_ONCE_INIT;
    if (sync < 0) sync = getenv("DM_VK_SYNC_PRESENT") != NULL;
    if (sync || !dm_front_window()) {   // headless: nothing to show; or presenting on this thread
        if (sync && im) { pthread_mutex_lock(&g_present_mu); if (swap_make()) present_window(im, crop, period, n); pthread_mutex_unlock(&g_present_mu); }
        pthread_mutex_lock(&g_pq_mu); if (g_pq_tail == g_pq_head) g_pq_done = n; pthread_mutex_unlock(&g_pq_mu);   // done at once (after any queued ones)
        return n;
    }
    pthread_once(&once, present_thread_start);
    pthread_mutex_lock(&g_pq_mu);
    static uint64_t pq_max;
    if (!pq_max) {
        const char *e = getenv("DM_VK_PQ_MAX"); int v = e && *e ? atoi(e) : PQ_N;
        pq_max = (uint64_t)(v < 1 ? 1 : v > PQ_N ? PQ_N : v);
    }
    while (g_pq_head - g_pq_tail >= pq_max) pthread_cond_wait(&g_pq_cv, &g_pq_mu);
    typeof(g_pq[0]) *e = &g_pq[g_pq_head % PQ_N]; e->im = im; e->n = n; e->period = period; e->has_crop = crop != NULL; if (crop) memcpy(e->crop, crop, sizeof e->crop);
    g_pq_head++; pthread_cond_broadcast(&g_pq_cv);
    pthread_mutex_unlock(&g_pq_mu);
    return n;
}
static void *pcache_timer_save(void *unused) {
    (void)unused;
    pthread_setname_np(pthread_self(), "vk pcache save");
    setpriority(PRIO_PROCESS, 0, 15);
    extern __attribute__((weak)) void dm_perf_guest_thread(void);
    if (dm_perf_guest_thread) dm_perf_guest_thread();
    void vk_pipeline_cache_save(void);
    vk_pipeline_cache_save();
    return NULL;
}
void dm_perf_frame(double period); void dm_perf_window(ANativeWindow *w, double fps); void dm_perf_frame_cost(int64_t replay_ns, int64_t gpu_ns);   // perf_android.c
uint64_t mtl_present(const tex_t *t, double period, const int crop[4]) {
    vk_init();
    { uint64_t vk_replay_ns(void); double vk_gpu_ms_recent(void);   // what else the frame costs: its replay and its GPU time
      static uint64_t last_exec; uint64_t ex = vk_replay_ns(), rp = ex - last_exec; last_exec = ex; double g = vk_gpu_ms_recent(); int64_t gn = g > 0 ? (int64_t)(g * 1e6) : 0;
      dm_perf_frame_cost((int64_t)rp, gn); }
    dm_perf_frame(period);   // paced to the game's frame period, and its work time reported to ADPF
    // A longer period goes to the window only once it has held for 60 presents; a shorter one at once. Super Mario Bros. Wonder's own controller (main+0xcfd24) asks
    // for interval 2 for a frame or a few and then 1 again: each ask was a vote (176 in 3 minutes of its first level on the Y700, 27-60 a run in issue #64's log of an
    // Adreno 750 phone with a 60 Hz display), and where the display changes its mode for a vote, the switch itself lengthens the next frames (issue #45: 30-40 fps)
    // DM_VK_WINDOW_GAME_RATE=1 (live, read every 60 presents): the window asks for the game's own rate (nvn_game_fps), not the period a frame-step hold or the adaptive
    // rate lengthened. Held at 2 vsyncs for 60 presents, Breath of the Wild's window asked for 30 fps and a Galaxy S25 Ultra's display went to 30 Hz (refresh 33.3 ms);
    // every trial back to 60 then ran its first frames on that 30 Hz display, showed them late and failed within 5 presents, at 1-2 ms of GPU work a frame on its
    // title screen, and the game stayed at 30 fps for the run (the display at 30 Hz in each of four 30 fps runs, never in the runs that held 60)
    static int game_rate = -1; static uint64_t game_rate_at; double wperiod = period;
    if (game_rate < 0 || g_presents - game_rate_at >= 60) { game_rate = dm_pacing_window_game_rate(); game_rate_at = g_presents; }
    if (game_rate) { int nvn_game_fps(void); int gf = nvn_game_fps(); if (gf > 0 && 1.0 / gf < wperiod) wperiod = 1.0 / gf; }
    { extern int vk_fg_get_mode(void); int fg_mode = vk_fg_get_mode(); if (fg_mode > 0 && wperiod > 0) wperiod /= (double)(fg_mode >= 2 ? 3 : 2); }
    static ANativeWindow *rate_win; static double rate_period, want_period; static uint64_t want_since;
    if (wperiod != want_period) { want_period = wperiod; want_since = g_presents; }
    if (g_win && (g_win != rate_win || (wperiod != rate_period && (wperiod < rate_period || g_presents - want_since >= 60)))) { rate_win = g_win; rate_period = wperiod; dm_perf_window(g_win, wperiod > 0 ? 1.0 / wperiod : 60); }
    uint64_t n = ++g_presents;
    // without display times (no VK_GOOGLE_display_timing, no window, or none came back) the hand-over time stands in, as before: the governor's late check needs readings
    { int disp = V.has_dtiming && dm_front_window() && (n <= 240 || g_pres_recorded); struct timespec ts; if (!disp) clock_gettime(CLOCK_MONOTONIC, &ts);
      present_time_begin(n, disp ? 0 : (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec); }
    vkimg_t *im = vk_tex(t);
    static uint64_t no_img, undrawn, shown;
    if (n == 600) { void crash_handlers_check(const char *when); crash_handlers_check("after 600 presents"); }
    if (n % 600 == 0) {
        extern struct { uint64_t draws, skip_prog, skip_rt, skip_pipe, passes, folded, dispatches, pipes_built, rt_kept, ns_exec, ns_desc, ns_pipe, max_pass_draws; } g_vkst; extern uint64_t g_ubd_landed, g_ubd_superseded, g_ubd_shadows, g_ubd_bytes, g_ns_submit, g_gpu_ns, g_pkg_n, g_pkg_bytes, g_pkg_ns, g_set_hits, g_set_new, g_set_key_bypass, g_ubd_racy, g_ns_set_build, g_ns_set_hash, g_ns_set_new, g_set_memo, g_set_memo_bad;
        static uint64_t psb, psh, psn, pe, pd, pp, ps, pb, pdr, pg, pkn, pkb, pkt, psm;
        VKLOG("replay up to present %llu: draws %llu, skipped (no program %llu, no target %llu, no pipeline %llu), passes %llu, clears folded %llu, dispatches %llu, pipelines %llu; presents shown %llu, no image %llu, never drawn %llu; uniform updates landed %llu (superseded %llu, shadows %llu, CPU reads racing a GPU write %llu), same targets kept %llu, most draws in one pass %llu",
              (unsigned long long)n, (unsigned long long)g_vkst.draws, (unsigned long long)g_vkst.skip_prog, (unsigned long long)g_vkst.skip_rt, (unsigned long long)g_vkst.skip_pipe,
              (unsigned long long)g_vkst.passes, (unsigned long long)g_vkst.folded, (unsigned long long)g_vkst.dispatches, (unsigned long long)__atomic_load_n(&g_vkst.pipes_built, __ATOMIC_RELAXED),
              (unsigned long long)shown, (unsigned long long)no_img, (unsigned long long)undrawn, (unsigned long long)g_ubd_landed, (unsigned long long)g_ubd_superseded, (unsigned long long)g_ubd_shadows, (unsigned long long)g_ubd_racy, (unsigned long long)g_vkst.rt_kept, (unsigned long long)g_vkst.max_pass_draws);
        double nd = g_vkst.draws > pdr ? (double)(g_vkst.draws - pdr) / 600 : 0;
        VKLOG("replay per frame (last 600): %.0f draws, replay %.2f ms (descriptor sets %.2f, pipeline keys %.2f), queue submit %.2f ms, uniform shadows %.0f KB; GPU busy %.2f ms; texture uploads %.1f (%.2f MB, %.2f ms); descriptor sets reused %llu, new %llu, key arena bypasses %llu (collecting %.2f ms, hashing %.2f, new ones %.2f), kept per stage %.0f a frame (memo differences %llu)",
              nd, (__atomic_load_n(&g_vkst.ns_exec, __ATOMIC_RELAXED) - pe) / 6e8, (g_vkst.ns_desc - pd) / 6e8, (g_vkst.ns_pipe - pp) / 6e8, (g_ns_submit - ps) / 6e8, (g_ubd_bytes - pb) / 600.0 / 1024, (g_gpu_ns - pg) / 6e8, (g_pkg_n - pkn) / 600.0, (g_pkg_bytes - pkb) / 600.0 / 1048576, (g_pkg_ns - pkt) / 6e8, (unsigned long long)g_set_hits, (unsigned long long)g_set_new, (unsigned long long)g_set_key_bypass, (g_ns_set_build - psb) / 6e8, (g_ns_set_hash - psh) / 6e8, (g_ns_set_new - psn) / 6e8,
              (g_set_memo - psm) / 600.0, (unsigned long long)g_set_memo_bad);
        { extern uint64_t g_set_memo_stats[3][6]; static uint64_t prev[3][6]; uint64_t d[3][6], total = 0;
          for (int st = 0; st < 3; st++) for (int k = 0; k < 6; k++) { uint64_t now = __atomic_load_n(&g_set_memo_stats[st][k], __ATOMIC_RELAXED); d[st][k] = now - prev[st][k]; prev[st][k] = now; total += d[st][k]; }
          if (total) VKLOG("descriptor memo diagnostic (last 600 presents; hit/invalid/full/empty/replaced/recent-return): VS %llu/%llu/%llu/%llu/%llu/%llu, FS %llu/%llu/%llu/%llu/%llu/%llu, GS %llu/%llu/%llu/%llu/%llu/%llu",
              (unsigned long long)d[0][0], (unsigned long long)d[0][1], (unsigned long long)d[0][2], (unsigned long long)d[0][3], (unsigned long long)d[0][4], (unsigned long long)d[0][5],
              (unsigned long long)d[1][0], (unsigned long long)d[1][1], (unsigned long long)d[1][2], (unsigned long long)d[1][3], (unsigned long long)d[1][4], (unsigned long long)d[1][5],
              (unsigned long long)d[2][0], (unsigned long long)d[2][1], (unsigned long long)d[2][2], (unsigned long long)d[2][3], (unsigned long long)d[2][4], (unsigned long long)d[2][5]); }
        { extern uint64_t g_tbdr_stats[4]; static uint64_t prev[4]; uint64_t d[4], total = 0;
          for (int k = 0; k < 4; k++) { uint64_t now = __atomic_load_n(&g_tbdr_stats[k], __ATOMIC_RELAXED); d[k] = now - prev[k]; prev[k] = now; total += d[k]; }
          if (total) VKLOG("TBDR pass opts (last 600 presents): fast_clear %llu, dep_drop %llu, depth_store_none %llu, stencil_none %llu",
                           (unsigned long long)d[0], (unsigned long long)d[1], (unsigned long long)d[2], (unsigned long long)d[3]); }
        { extern uint64_t g_order_kept, g_order_ended; static uint64_t pk, pn;   // gfx_vk_exec.c g_order_keep
          if (g_order_kept + g_order_ended > pk + pn) VKLOG("order-only barriers per frame (last 600): %.1f kept inside their pass, %.1f ended it", (g_order_kept - pk) / 600.0, (g_order_ended - pn) / 600.0);
          pk = g_order_kept; pn = g_order_ended; }
        void vk_pass_report(void); vk_pass_report();
        pe = __atomic_load_n(&g_vkst.ns_exec, __ATOMIC_RELAXED); pd = g_vkst.ns_desc; pp = g_vkst.ns_pipe; ps = g_ns_submit; pb = g_ubd_bytes; pdr = g_vkst.draws; pg = g_gpu_ns; pkn = g_pkg_n; pkb = g_pkg_bytes; pkt = g_pkg_ns; psb = g_ns_set_build; psh = g_ns_set_hash; psn = g_ns_set_new; psm = g_set_memo;
    }
    { void vk_sxs_ssss_frame_reset(void); vk_sxs_ssss_frame_reset(); }
    if (!im) { no_img++; return present_enqueue(NULL, NULL, n, period); }
    if (im->layout != VK_IMAGE_LAYOUT_GENERAL) { undrawn++; return present_enqueue(NULL, NULL, n, period); }   // never drawn into: nothing to show yet
    shown++; atomic_fetch_add(&g_fps_frames, 1);
    if (shot_wanted(n)) shot(im, n);
    { void vk_pass_dump_poll(uint64_t done); uint64_t vk_fence_done(void); vk_pass_dump_poll(vk_fence_done()); void vk_pass_frame(void); vk_pass_frame(); void vk_tex_sweep(void); vk_tex_sweep(); }
    int vk_pipeline_cache_dirty(void);
    if (n % 1800 == 0 && vk_pipeline_cache_dirty()) {   // every ~30 s when dirty: save pipeline cache on a low-priority off-Prime thread
        pthread_t th; pthread_attr_t a; pthread_attr_init(&a); pthread_attr_setdetachstate(&a, PTHREAD_CREATE_DETACHED);
        pthread_create(&th, &a, pcache_timer_save, NULL); pthread_attr_destroy(&a);
    }
    // A game that crops its layer through vi (hle_vi.c) and not through its NVN window: The Legend of Zelda: Link's Awakening in handheld mode keeps a 1920x1080
    // window texture, draws into its 1280x720 corner and calls vi::SetLayerCrop 0,0 1280x720. Without the window's own crop the whole texture was shown and the picture
    // sat at its own size in one corner of the screen. The vi crop stands in only when the window has none and it lies inside the image
    int vcrop[4];
    if (im && !(crop && crop[2] > 0 && crop[3] > 0)) {
        void dm_vi_layer_crop(int c[4]); dm_vi_layer_crop(vcrop);
        if (vcrop[2] > 0 && vcrop[3] > 0 && vcrop[0] + vcrop[2] <= (int)im->w && vcrop[1] + vcrop[3] <= (int)im->h) crop = vcrop;
    }
    return present_enqueue(im, crop, n, period);
}
// OpenGL ES games (gl_android.c): their frames are AHardwareBuffers the device's GL driver drew, imported as images and shown as an NVN window texture is
vkimg_t *vk_image_from_ahb(AHardwareBuffer *ahb, uint32_t w, uint32_t h) {
    vk_init();
    VkAndroidHardwareBufferPropertiesANDROID ap = {VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_PROPERTIES_ANDROID};
    if (vkGetAndroidHardwareBufferPropertiesANDROID(V.dev, ahb, &ap)) { VKRED_ONCE(92, "vkGetAndroidHardwareBufferPropertiesANDROID failed for a GL frame buffer"); return NULL; }
    VkExternalMemoryImageCreateInfo ei = {VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO, NULL, VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID};
    VkImageCreateInfo ci = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, &ei, 0, VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, {w, h, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
                            VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, NULL, VK_IMAGE_LAYOUT_UNDEFINED};
    vkimg_t *im = calloc(1, sizeof *im);
    if (vkCreateImage(V.dev, &ci, NULL, &im->img)) { VKRED_ONCE(93, "vkCreateImage for a GL frame buffer failed"); free(im); return NULL; }
    VkImportAndroidHardwareBufferInfoANDROID imp = {VK_STRUCTURE_TYPE_IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID, NULL, ahb};
    VkMemoryDedicatedAllocateInfo ded = {VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, &imp, im->img, VK_NULL_HANDLE};
    uint32_t mt = 0; while (mt < 32 && !(ap.memoryTypeBits & (1u << mt))) mt++;
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &ded, ap.allocationSize, mt};
    if (vkAllocateMemory(V.dev, &ai, NULL, &im->mem) || vkBindImageMemory(V.dev, im->img, im->mem, 0)) { VKRED_ONCE(94, "importing a GL frame buffer into Vulkan failed");
        if (im->mem) vkFreeMemory(V.dev, im->mem, NULL); vkDestroyImage(V.dev, im->img, NULL); free(im); return NULL; }   // (tried again at the next frame: nothing of this one stays)
    im->fmt = VK_FORMAT_R8G8B8A8_UNORM; im->w = w; im->h = h; im->d = im->layers = im->levels = im->samples = 1; im->aspect = VK_IMAGE_ASPECT_COLOR_BIT; im->layout = VK_IMAGE_LAYOUT_UNDEFINED;
    VKLOG("GL frame buffer %ux%u imported (memory type %u, %llu bytes)", w, h, mt, (unsigned long long)ap.allocationSize);
    return im;
}
uint64_t vk_present_vkimg(vkimg_t *im, double period) {
    vk_init();
    dm_perf_frame(period);
    uint64_t n = ++g_presents;
    { int disp = V.has_dtiming && dm_front_window() && (n <= 240 || g_pres_recorded); struct timespec ts; if (!disp) clock_gettime(CLOCK_MONOTONIC, &ts);
      present_time_begin(n, disp ? 0 : (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec); }
    atomic_fetch_add(&g_fps_frames, 1);
    if (shot_wanted(n) && im->layout == VK_IMAGE_LAYOUT_GENERAL) shot(im, n);
    return present_enqueue(im, NULL, n, period);
}
void mtl_present_wait(uint64_t tk) {   // NVN acquire: the window texture's last present has been blitted (the game may draw into it again)
    if (!tk) return;
    pthread_mutex_lock(&g_pq_mu);
    struct timespec dl; clock_gettime(CLOCK_REALTIME, &dl); dl.tv_sec += 1;
    while (g_pq_done < tk && pthread_cond_timedwait(&g_pq_cv, &g_pq_mu, &dl) == 0) {}
    pthread_mutex_unlock(&g_pq_mu);
}
double mtl_presented_time(uint64_t n) { return present_time_get(n); }
double vk_refresh_ms(void) { return V.has_dtiming && g_pres_recorded && g_refresh_ns ? g_refresh_ns / 1e6 : 0; }   // perf_android.c's late check: the display's refresh, when display times are what it gets
uint32_t mtl_present_qos(void) { return 0; }
int mtl_link_active(void) { return 0; }
int mtl_link_wait_tick(int vsyncs, uint64_t timeout_ns) { (void)vsyncs; (void)timeout_ns; return 0; }
int mtl_has_window(void) { return dm_front_window() != NULL; }
int mtl_display_hz(void) { return 60; }
int mtl_fps_target(void) { return DM_GAME_FPS_TARGET > 0 ? DM_GAME_FPS_TARGET : 60; }
// The adaptive frame rate's ceiling (perf_android.c fps_cap_step): the profile's fps_ceiling (30, or 0 for none; Cardfight!! Vanguard Dear Days 2 and Pokémon Mystery Dungeon Rescue Team DX set it), which
// DM_FPS_CEILING overrides (porter's --fps60 writes 0). A game whose host frame step is on (the rewriter's state page, loader.c dm_fps_state) gets none whatever the key says:
// its holds are the frame step's (Breath of the Wild's VFR override fixes its step at one vsync, which a 30 fps ceiling would run at half speed)
extern uint8_t *dm_fps_state;
int dm_fps_ceiling(void) {
    static int c = -1;
    if (c < 0) { c = dm_pacing_ceiling(); if (c != 30 || dm_fps_state) c = 0; }   // dm_pacing.c
    return c;
}
void mtl_xv_window_tex(uint64_t serial) { (void)serial; }
void mtl_prog_release(prog_t *p) { (void)p; }
