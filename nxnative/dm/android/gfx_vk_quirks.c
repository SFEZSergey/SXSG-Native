// GPU driver quirks (gfx_vk_quirks.h): which GPU and driver the device has, and the table of workarounds for it.
// Add a row when a fix is needed by one vendor's hardware or one driver only; keep it off for the others until a device of theirs shows it is needed.
#include "gfx_vk.h"   // the Vulkan declarations, then gfx_vk_quirks.h
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { VENDOR_QUALCOMM = 0x5143, VENDOR_ARM = 0x13B5, VENDOR_IMG = 0x1010, VENDOR_SAMSUNG = 0x144D };

unsigned char g_vk_quirks[VQ_COUNT];
vk_gpu g_vk_gpu;

static int adreno(const vk_gpu *g) { return g->vendor == VENDOR_QUALCOMM; }   // both drivers: Qualcomm's own and Mesa's Turnip
static int off_default(const vk_gpu *g) { (void)g; return 0; }
static int mali_shadow_mrt(const vk_gpu *g) {
    // Older Android Mali drivers (e.g. the Vulkan 1.1 Mali-G68 in issue #15) may not expose
    // VK_KHR_driver_properties, leaving driverID zero. Fall back only for an ARM Mali device.
    return g->driver == VK_DRIVER_ID_ARM_PROPRIETARY ||
           (g->vendor == VENDOR_ARM && g->driver == 0 &&
            VK_API_VERSION_MAJOR(g->api) == 1 && VK_API_VERSION_MINOR(g->api) <= 1 &&
            !strncmp(g->dev_name, "Mali-", 5));
}

static const struct {
    enum vk_quirk q; const char *name, *setting; int (*match)(const vk_gpu *); const char *why;
} ROWS[] = {
    // found with NEO's menu wipe and Xenoblade Chronicles 3's cloud dome
    {VQ_LRZ_TOUCH, "lrz_touch", "DM_VK_QUIRK_LRZ_TOUCH", adreno,
     "Adreno's low-resolution Z keeps depth from before a command-buffer cut or a pass switch: draws behind objects vanish"},
    // written for NieR:Automata
    {VQ_GS_SPLIT, "gs_split", "DM_VK_QUIRK_GS_SPLIT", adreno,
     "geometry-shader draws split into vertex and fragment passes: written and checked on Adreno only"},
    // Issues #14/#15 report Shadow loading failures on Mali; their logs point to this same six-target shader compile.
    // The checked-in SPIR-V scan shows the G-buffer encode rewrite changes this module by one byte.
    // Keep an A/B switch for that change; issue #15 reports no improvement from disabling RelaxedPrecision.
    {VQ_MALI_SHADOW_MRT_GBUF_ENCODE, "mali_shadow_mrt_gbuf_encode", "DM_VK_QUIRK_MALI_SHADOW_MRT_GBUF_ENCODE", mali_shadow_mrt,
     "keep original G-buffer encoding for Shadow pixel shader 4f17add66262207a on Arm Mali drivers"},
    // Issues #7/#10/#13/#14/#15/#21: off by default once VS SPIR-V is pre-optimized (still overridable via DM_VK_QUIRK_MALI_UBO_DYN_COMP=1).
    {VQ_MALI_UBO_DYN_COMP, "mali_ubo_dyn_comp", "DM_VK_QUIRK_MALI_UBO_DYN_COMP", off_default,
     "rewrite dynamic Uniform vector-component OpAccessChain loads into vec4 load + static select on Arm Mali drivers"}
};
_Static_assert(sizeof ROWS / sizeof *ROWS == VQ_COUNT, "one row a quirk");

static int has_driver_properties(VkPhysicalDevice pd) {
    uint32_t n = 0;
    if (vkEnumerateDeviceExtensionProperties(pd, NULL, &n, NULL) != VK_SUCCESS || !n) return 0;
    VkExtensionProperties *e = calloc(n, sizeof *e);
    if (!e) return 0;
    int found = 0;
    if (vkEnumerateDeviceExtensionProperties(pd, NULL, &n, e) == VK_SUCCESS)
        for (uint32_t i = 0; i < n; i++) if (!strcmp(e[i].extensionName, "VK_KHR_driver_properties")) { found = 1; break; }
    free(e);
    return found;
}

int vk_is_mali(void) {
    return g_vk_gpu.vendor == VENDOR_ARM || g_vk_gpu.driver == VK_DRIVER_ID_ARM_PROPRIETARY || g_vk_gpu.driver == VK_DRIVER_ID_MESA_PANVK;
}

int vk_is_mali_low(void) {
    if (!vk_is_mali()) return 0;
    const char *n = g_vk_gpu.dev_name;
    return strstr(n, "MC1") != NULL || strstr(n, "MC2") != NULL ||
           strstr(n, "G31") != NULL || strstr(n, "G51") != NULL ||
           strstr(n, "G52") != NULL || strstr(n, "G57") != NULL;
}

int vk_is_mali_high(void) {
    if (!vk_is_mali() || vk_is_mali_low()) return 0;
    const char *n = g_vk_gpu.dev_name;
    return strstr(n, "Immortalis") != NULL || strstr(n, "G710") != NULL ||
           strstr(n, "G715") != NULL || strstr(n, "G720") != NULL ||
           strstr(n, "G725") != NULL || strstr(n, "G925") != NULL;
}

int vk_is_adreno6xx(void) {
    if (g_vk_gpu.vendor != VENDOR_QUALCOMM) return 0;
    if (((g_vk_gpu.device >> 24) & 0xffu) == 6u) return 1;
    return strstr(g_vk_gpu.dev_name, "Adreno (TM) 6") != NULL || strstr(g_vk_gpu.dev_name, "Adreno 6") != NULL;
}

int vk_is_adreno7xx(void) {
    if (g_vk_gpu.vendor != VENDOR_QUALCOMM) return 0;
    if (((g_vk_gpu.device >> 24) & 0xffu) == 7u) return 1;
    return strstr(g_vk_gpu.dev_name, "Adreno (TM) 7") != NULL || strstr(g_vk_gpu.dev_name, "Adreno 7") != NULL;
}

int vk_is_xclipse(void) {
    return g_vk_gpu.vendor == VENDOR_SAMSUNG || g_vk_gpu.driver == VK_DRIVER_ID_SAMSUNG_PROPRIETARY ||
           strstr(g_vk_gpu.dev_name, "Xclipse") != NULL;
}

const char *vk_driver_kind(void) {
    switch (g_vk_gpu.driver) {
    case VK_DRIVER_ID_QUALCOMM_PROPRIETARY: return "qualcomm";
    case VK_DRIVER_ID_MESA_TURNIP: return "turnip";
    case VK_DRIVER_ID_ARM_PROPRIETARY: return "mali";
    case VK_DRIVER_ID_MESA_PANVK: return "panvk";
    case VK_DRIVER_ID_SAMSUNG_PROPRIETARY: return "xclipse";
    case VK_DRIVER_ID_IMAGINATION_PROPRIETARY: return "powervr";
    default:
        if (g_vk_gpu.vendor == VENDOR_QUALCOMM) return "adreno (driver not named)";
        if (g_vk_gpu.vendor == VENDOR_ARM) return "mali";
        if (g_vk_gpu.vendor == VENDOR_SAMSUNG) return "xclipse";
        return "unknown";
    }
}

void vk_quirks_init(VkPhysicalDevice pd, const VkPhysicalDeviceProperties *p) {
    vk_gpu *g = &g_vk_gpu; memset(g, 0, sizeof *g);
    g->vendor = p->vendorID; g->device = p->deviceID; g->version = p->driverVersion; g->api = p->apiVersion;
    snprintf(g->dev_name, sizeof g->dev_name, "%s", p->deviceName);
    uint32_t api_major = VK_API_VERSION_MAJOR(p->apiVersion), api_minor = VK_API_VERSION_MINOR(p->apiVersion);
    int core12 = api_major > 1 || (api_major == 1 && api_minor >= 2);
    // Issue #15 is Vulkan 1.1: VK_KHR_driver_properties exposes the driver ID there too.
    if (core12 || ((api_major > 1 || (api_major == 1 && api_minor >= 1)) && has_driver_properties(pd))) {
        VkPhysicalDeviceDriverProperties dp = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
        VkPhysicalDeviceProperties2 p2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &dp};
        vkGetPhysicalDeviceProperties2(pd, &p2);
        g->driver = (int)dp.driverID; snprintf(g->name, sizeof g->name, "%s", dp.driverName);
    }
    char list[512]; size_t n = 0; list[0] = 0;
    for (size_t i = 0; i < sizeof ROWS / sizeof *ROWS; i++) {
        int on = ROWS[i].match(g); const char *e = getenv(ROWS[i].setting), *how = "";
        if (e && *e) { on = atoi(e) != 0; how = " (forced)"; }
        g_vk_quirks[ROWS[i].q] = (unsigned char)on;
        n += (size_t)snprintf(list + n, n < sizeof list ? sizeof list - n : 0, "%s%s %s%s", i ? ", " : "", ROWS[i].name, on ? "on" : "off", how);
        if (n >= sizeof list) n = sizeof list - 1;
    }
    VKLOG("driver %s (%s, id %d); quirks: %s", vk_driver_kind(), g->name[0] ? g->name : "no name", g->driver, list);
}
