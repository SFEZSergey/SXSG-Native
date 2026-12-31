// GPU driver quirks: one table of the workarounds the Vulkan backend applies for a GPU or driver (gfx_vk_quirks.c), decided once when the device is made.
// A workaround that only one vendor's hardware or one driver needs is a row there, keyed by vendor, driver and version, instead of a check where it is used.
// Each row has a settings registry switch (DM_VK_QUIRK_<NAME>=0/1, nxnative/dm/settings.tsv) that forces it, to test it on another GPU.
#pragma once
// No includes: gfx_vk.h includes this header at its end, after the Vulkan declarations (VK_NO_PROTOTYPES: the entry points are loaded), and test harnesses
// that copy gfx_vk.h bring their own. Include gfx_vk.h, not this header.
#include <stdint.h>

enum vk_quirk {
    VQ_LRZ_TOUCH,    // Adreno LRZ: one-texel depth reads around passes that load depth (gfx_vk_exec_passes.inc lrz_touch); default of DM_VK_LRZ_TOUCH
    VQ_GS_SPLIT,     // geometry-shader split draws (gfx_vk_gs_split.c) run on this GPU when a profile asks (DM_VK_GS_SPLIT=1)
    VQ_MALI_SHADOW_MRT_GBUF_ENCODE, // Mali #14/#15: keep shader 4f17add66262207a's original G-buffer encoding
    VQ_MALI_UBO_DYN_COMP,           // Mali #7/#10/#13/#14/#15/#21: rewrite dynamic UBO vec4 component OpAccessChain
    VQ_COUNT
};

typedef struct {
    uint32_t vendor, device, version, api;   // VkPhysicalDeviceProperties
    int driver;                              // VkDriverId, 0 when the device does not say (Vulkan 1.1 without VK_KHR_driver_properties)
    char name[64];                           // the driver's own name ("Qualcomm Technologies Inc. Adreno Vulkan Driver", "turnip Mesa driver")
    char dev_name[64];                       // physical device name (VkPhysicalDeviceProperties.deviceName)
} vk_gpu;

extern unsigned char g_vk_quirks[VQ_COUNT];
extern vk_gpu g_vk_gpu;
void vk_quirks_init(VkPhysicalDevice pd, const VkPhysicalDeviceProperties *p);   // after vkGetPhysicalDeviceProperties: fills both and logs the table
static inline int vk_quirk(enum vk_quirk q) { return g_vk_quirks[q]; }
const char *vk_driver_kind(void);   // "qualcomm", "turnip", "mali", ... or "unknown": for logs and porter's driver choice
int vk_is_mali(void);                // ARM Mali (proprietary or PanVK)
int vk_is_mali_low(void);            // Low-end/entry Mali (MC1/MC2 or G31/G51/G52/G57)
int vk_is_mali_high(void);           // High-end Valhall/5th-gen Mali (G710/G715/G720/G725/G925/Immortalis)
int vk_is_adreno6xx(void);           // Adreno 6xx family (e.g. A610/A618/A619/A640/A650/A660)
int vk_is_adreno7xx(void);           // Adreno 7xx family (e.g. A710/A720/A725/A730/A740/A750)
int vk_is_xclipse(void);             // Samsung Xclipse (AMD RDNA mobile GPU + proprietary Vulkan)
