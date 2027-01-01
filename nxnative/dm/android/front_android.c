// Android port: the host front end (dm/host/front.h), in two forms.
//   dmhost executable (adb shell): headless, the guest runs on the calling thread as on the Mac without DM_WINDOW; no window, no input, no text entry.
//   libdmhost.so in the app (a NativeActivity, no Java): ANativeActivity_onCreate lays out the game's files in the app's external files folder
//   (/sdcard/Android/data/<package>/files: mods/ = the rewritten modules, RomFS/ (or env.txt's DM_ROMFS: romfs_readable), shaders.dmsv; env.txt = KEY=VALUE switches)
//   and writes log.txt / log.prev.txt in /sdcard/Android/media/<package>/ (falling back to files/ if unavailable), keeps saves in
//   internal storage, and starts the host on a thread of its own. The window goes to the Vulkan backend's swapchain (dm_front_window); game controllers
//   (KEYCODE_BUTTON_*, sticks, triggers, hat) are each a player of their own, the first one used player 1 (pad_slots.h); touches go to the game's touch screen and
//   the touch gamepad is player 1's; shaking the device shakes player 1's controller and turning it turns the controller's six-axis sensor (the gyroscope);
//   leaving and coming back pauses as on iOS.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "dm.h"
#include "front.h"
#include "dm_input.h"
#include "pad_slots.h"
#include "overlay_layout.h"
#include "pixel_font.h"
#include "saves_android.h"
#include <math.h>
#include <time.h>
#include <android/asset_manager.h>
#include <android/configuration.h>
#include <android/input.h>
#include "external_input_event.h"
#include <android/log.h>
#include <android/looper.h>
#include <android/native_activity.h>
#include <android/window.h>
#include <android/native_window.h>
#include <android/native_window_jni.h>
#include <android/sensor.h>
#include <dirent.h>
#include <errno.h>
#include <dlfcn.h>
#include <jni.h>
#include <limits.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/system_properties.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <unistd.h>

void front_run(void (*guest)(void)) { guest(); }
void *front_metal_layer(void) { return NULL; }
int front_screen_max_fps(void) { return 0; }
void front_screen_match(int fps) { (void)fps; }
// front_text_input (the game's software keyboard, hle_swkbd.c) is further down, with the text entry

// ---------------- the app ----------------
static ANativeActivity *g_act;
static jmethodID g_audio_menu_method, g_driver_picker_method, g_update_picker_method, g_dlc_picker_method, g_lsfg_picker_method, g_mods_picker_method;
static _Atomic int g_dlc_installed_count, g_mods_active_count;
void dm_overlay_redraw(void);
static void menu_call_activity_void(jmethodID mid, const char *what) {
    if (!g_act || !g_act->vm || !g_act->clazz || !mid) return;
    JNIEnv *e = NULL; int attached = 0;
    if ((*g_act->vm)->GetEnv(g_act->vm, (void **)&e, JNI_VERSION_1_6) != JNI_OK) {
        if ((*g_act->vm)->AttachCurrentThread(g_act->vm, &e, NULL) != JNI_OK) return;
        attached = 1;
    }
    (*e)->CallVoidMethod(e, g_act->clazz, mid);
    if ((*e)->ExceptionCheck(e)) { (*e)->ExceptionClear(e); LOG("[menu] %s failed", what); }
    if (attached) (*g_act->vm)->DetachCurrentThread(g_act->vm);
}
JNIEXPORT void JNICALL Java_org_nx2a_GameActivity_nativeOnDlcInstalled(JNIEnv *env, jclass cls, jint count, jstring jerr) {
    (void)cls;
    const char *err = jerr ? (*env)->GetStringUTFChars(env, jerr, NULL) : NULL;
    if ((!err || !*err) && count > 0) atomic_fetch_add(&g_dlc_installed_count, count);
    if (err) (*env)->ReleaseStringUTFChars(env, jerr, err);
    dm_overlay_redraw();
}
JNIEXPORT void JNICALL Java_org_nx2a_GameActivity_nativeOnLsfgImported(JNIEnv *env, jclass cls, jstring jpath, jstring jerr) {
    (void)cls; (void)jpath;
    const char *err = jerr ? (*env)->GetStringUTFChars(env, jerr, NULL) : NULL;
    if (!err || !*err) { extern void vk_fg_dll_imported(void); vk_fg_dll_imported(); }
    if (err) (*env)->ReleaseStringUTFChars(env, jerr, err);
    dm_overlay_redraw();
}
static void mods_on_imported(int count);
JNIEXPORT void JNICALL Java_org_nx2a_GameActivity_nativeOnModsChanged(JNIEnv *env, jclass cls, jint count) {
    (void)env; (void)cls;
    mods_on_imported(count);
}
void dm_menu_mods_label(char *out, int cap) {
    int c = atomic_load(&g_mods_active_count);
    if (c > 0) snprintf(out, (size_t)cap, "%d active", c);
    else snprintf(out, (size_t)cap, "Manage");
}
static int scan_installed_dlc_count(const char *root) {
    if (!root || !*root) return 0;
    char dirp[640];
    snprintf(dirp, sizeof dirp, "%s/aoc", root);
    DIR *d = opendir(dirp);
    if (!d) return 0;
    int n = 0;
    struct dirent *e;
    while ((e = readdir(d))) {
        if (e->d_name[0] < '0' || e->d_name[0] > '9') continue;
        n++;
    }
    closedir(d);
    return n;
}
void dm_menu_update_label(char *out, int cap) {
    extern __attribute__((weak)) int dm_game_is_v110(void);
    if (dm_game_is_v110 && dm_game_is_v110()) snprintf(out, (size_t)cap, "v1.1.0");
    else snprintf(out, (size_t)cap, "Install");
}
void dm_menu_dlc_label(char *out, int cap) {
    int c = atomic_load(&g_dlc_installed_count);
    if (c == 0) {
        const char *root = getenv("DM_ROOT");
        if (root && *root) {
            int found = scan_installed_dlc_count(root);
            if (found > 0) { atomic_store(&g_dlc_installed_count, found); c = found; }
        }
    }
    if (c > 0) snprintf(out, (size_t)cap, "+%d Installed", c);
    else snprintf(out, (size_t)cap, "Install");
}
void dm_menu_lsfg_label(char *out, int cap) {
    extern int vk_fg_get_mode(void);
    extern int vk_fg_status(const char **why);
    extern int vk_fg_dll_readable(void);
    int m = vk_fg_get_mode();
    if (m == 0) { snprintf(out, (size_t)cap, "Off"); return; }
    const char *base = m >= 2 ? "3x" : "2x";
    int st = vk_fg_status(NULL);
    if (!vk_fg_dll_readable()) snprintf(out, (size_t)cap, "%s (Import DLL)", base);
    else if (st == -1) snprintf(out, (size_t)cap, "%s (Unavail)", base);
    else if (st == 1) snprintf(out, (size_t)cap, "%s (Active)", base);
    else snprintf(out, (size_t)cap, "%s", base);
}
void dm_menu_lsfg_dll_label(char *out, int cap) {
    extern int vk_fg_dll_readable(void);
    snprintf(out, (size_t)cap, "%s", vk_fg_dll_readable() ? "Ready" : "Select");
}
int dm_menu_audio_available(void) { return g_audio_menu_method != NULL; }
AAssetManager *dm_front_assets(void) { return g_act ? g_act->assetManager : NULL; }   // the APK's assets (overlay_theme.c: the gamepad's theme)
static pthread_mutex_t g_win_mu = PTHREAD_MUTEX_INITIALIZER;
static ANativeWindow *g_win, *g_external_win;
static _Atomic int g_external_active;
static _Atomic unsigned g_external_epoch;
static _Atomic uint64_t g_ext_buttons, g_ext_presses;
static _Atomic int g_ext_lx, g_ext_ly, g_ext_rx, g_ext_ry, g_ext_menu;
ANativeWindow *dm_front_window(void) { pthread_mutex_lock(&g_win_mu); ANativeWindow *w = g_external_win ? g_external_win : g_win; pthread_mutex_unlock(&g_win_mu); return w; }
static ANativeWindow *phone_window(void) { pthread_mutex_lock(&g_win_mu); ANativeWindow *w = g_win; pthread_mutex_unlock(&g_win_mu); return w; }
int dm_external_active(void) { return atomic_load(&g_external_active); }
__attribute__((weak)) void vk_window_lost(void) {}   // the backend lets go of the window's swapchain before the window goes
static _Atomic int g_want_display_hz;
void dm_perf_window(ANativeWindow *w, double fps);

static void front_jni_clear(JNIEnv *env) {
    if ((*env)->ExceptionCheck(env)) (*env)->ExceptionClear(env);
}

// Lock Android's WindowManager preferredDisplayModeId / preferredRefreshRate on the UI thread
// so LTPO panels (e.g. OnePlus 120 Hz) stop pinning the surface to 60 Hz when 120 FPS is selected.
static void front_apply_display_mode_ui(ANativeActivity *act, int target_hz) {
    if (!act || !act->vm || !act->clazz) return;
    if (target_hz <= 0) return;
    JNIEnv *env = NULL;
    if ((*act->vm)->GetEnv(act->vm, (void **)&env, JNI_VERSION_1_6) != JNI_OK || !env) return;

    jclass act_cls = (*env)->GetObjectClass(env, act->clazz);
    if (!act_cls) { front_jni_clear(env); return; }

    jmethodID m_get_win = (*env)->GetMethodID(env, act_cls, "getWindow", "()Landroid/view/Window;");
    jmethodID m_get_wm = (*env)->GetMethodID(env, act_cls, "getWindowManager", "()Landroid/view/WindowManager;");
    (*env)->DeleteLocalRef(env, act_cls);
    if (!m_get_win || !m_get_wm) { front_jni_clear(env); return; }

    jobject win = (*env)->CallObjectMethod(env, act->clazz, m_get_win);
    if ((*env)->ExceptionCheck(env) || !win) { front_jni_clear(env); if (win) (*env)->DeleteLocalRef(env, win); return; }

    jobject wm = (*env)->CallObjectMethod(env, act->clazz, m_get_wm);
    if ((*env)->ExceptionCheck(env) || !wm) {
        front_jni_clear(env);
        if (wm) (*env)->DeleteLocalRef(env, wm);
        (*env)->DeleteLocalRef(env, win);
        return;
    }

    jclass wm_cls = (*env)->GetObjectClass(env, wm);
    jmethodID m_def_disp = wm_cls ? (*env)->GetMethodID(env, wm_cls, "getDefaultDisplay", "()Landroid/view/Display;") : NULL;
    if (wm_cls) (*env)->DeleteLocalRef(env, wm_cls);
    if (!m_def_disp) {
        front_jni_clear(env);
        (*env)->DeleteLocalRef(env, wm);
        (*env)->DeleteLocalRef(env, win);
        return;
    }

    jobject disp = (*env)->CallObjectMethod(env, wm, m_def_disp);
    (*env)->DeleteLocalRef(env, wm);
    if ((*env)->ExceptionCheck(env) || !disp) {
        front_jni_clear(env);
        if (disp) (*env)->DeleteLocalRef(env, disp);
        (*env)->DeleteLocalRef(env, win);
        return;
    }

    jclass disp_cls = (*env)->GetObjectClass(env, disp);
    jmethodID m_get_mode = disp_cls ? (*env)->GetMethodID(env, disp_cls, "getMode", "()Landroid/view/Display$Mode;") : NULL;
    jmethodID m_get_modes = disp_cls ? (*env)->GetMethodID(env, disp_cls, "getSupportedModes", "()[Landroid/view/Display$Mode;") : NULL;
    if (disp_cls) (*env)->DeleteLocalRef(env, disp_cls);
    if (!m_get_mode || !m_get_modes) {
        front_jni_clear(env);
        (*env)->DeleteLocalRef(env, disp);
        (*env)->DeleteLocalRef(env, win);
        return;
    }

    jobject cur_mode = (*env)->CallObjectMethod(env, disp, m_get_mode);
    jobjectArray modes = (jobjectArray)(*env)->CallObjectMethod(env, disp, m_get_modes);
    (*env)->DeleteLocalRef(env, disp);
    if ((*env)->ExceptionCheck(env) || !cur_mode || !modes) {
        front_jni_clear(env);
        if (cur_mode) (*env)->DeleteLocalRef(env, cur_mode);
        if (modes) (*env)->DeleteLocalRef(env, modes);
        (*env)->DeleteLocalRef(env, win);
        return;
    }

    jclass mode_cls = (*env)->GetObjectClass(env, cur_mode);
    jmethodID m_id = mode_cls ? (*env)->GetMethodID(env, mode_cls, "getModeId", "()I") : NULL;
    jmethodID m_pw = mode_cls ? (*env)->GetMethodID(env, mode_cls, "getPhysicalWidth", "()I") : NULL;
    jmethodID m_ph = mode_cls ? (*env)->GetMethodID(env, mode_cls, "getPhysicalHeight", "()I") : NULL;
    jmethodID m_hz = mode_cls ? (*env)->GetMethodID(env, mode_cls, "getRefreshRate", "()F") : NULL;
    if (mode_cls) (*env)->DeleteLocalRef(env, mode_cls);

    int best_id = 0;
    float best_hz = 0.0f;
    if (m_id && m_pw && m_ph && m_hz) {
        int cur_w = (*env)->CallIntMethod(env, cur_mode, m_pw);
        int cur_h = (*env)->CallIntMethod(env, cur_mode, m_ph);
        jsize n = (*env)->GetArrayLength(env, modes);
        float want_max = (float)target_hz + 1.5f;
        float best_diff = 1e9f;
        for (jsize i = 0; i < n; i++) {
            jobject m = (*env)->GetObjectArrayElement(env, modes, i);
            if (!m) continue;
            int w = (*env)->CallIntMethod(env, m, m_pw);
            int h = (*env)->CallIntMethod(env, m, m_ph);
            float hz = (*env)->CallFloatMethod(env, m, m_hz);
            int id = (*env)->CallIntMethod(env, m, m_id);
            (*env)->DeleteLocalRef(env, m);
            if ((*env)->ExceptionCheck(env)) { front_jni_clear(env); continue; }
            if (w != cur_w || h != cur_h) continue;
            if (target_hz > 65) {
                if (hz <= want_max && hz > best_hz) {
                    best_hz = hz;
                    best_id = id;
                }
            } else {
                float diff = hz > 60.0f ? (hz - 60.0f) : (60.0f - hz);
                if (diff < best_diff) {
                    best_diff = diff;
                    best_hz = hz;
                    best_id = id;
                }
            }
        }
    } else {
        front_jni_clear(env);
    }
    (*env)->DeleteLocalRef(env, cur_mode);
    (*env)->DeleteLocalRef(env, modes);

    if (best_id != 0) {
        jclass win_cls = (*env)->GetObjectClass(env, win);
        jmethodID m_get_attr = win_cls ? (*env)->GetMethodID(env, win_cls, "getAttributes", "()Landroid/view/WindowManager$LayoutParams;") : NULL;
        jmethodID m_set_attr = win_cls ? (*env)->GetMethodID(env, win_cls, "setAttributes", "(Landroid/view/WindowManager$LayoutParams;)V") : NULL;
        if (win_cls) (*env)->DeleteLocalRef(env, win_cls);
        if (m_get_attr && m_set_attr) {
            jobject lp = (*env)->CallObjectMethod(env, win, m_get_attr);
            if (!(*env)->ExceptionCheck(env) && lp) {
                jclass lp_cls = (*env)->GetObjectClass(env, lp);
                jfieldID f_mode = lp_cls ? (*env)->GetFieldID(env, lp_cls, "preferredDisplayModeId", "I") : NULL;
                jfieldID f_rate = lp_cls ? (*env)->GetFieldID(env, lp_cls, "preferredRefreshRate", "F") : NULL;
                if (lp_cls) (*env)->DeleteLocalRef(env, lp_cls);
                jint cur_mode_id = f_mode ? (*env)->GetIntField(env, lp, f_mode) : best_id;
                if ((*env)->ExceptionCheck(env)) { front_jni_clear(env); cur_mode_id = best_id; }
                jfloat cur_rate = f_rate ? (*env)->GetFloatField(env, lp, f_rate) : 0.0f;
                if ((*env)->ExceptionCheck(env)) { front_jni_clear(env); cur_rate = 0.0f; }
                jfloat want_rate = target_hz > 65 ? (jfloat)target_hz : best_hz;
                int diff_mode = f_mode && cur_mode_id != best_id;
                int diff_rate = f_rate && fabsf(cur_rate - want_rate) >= 0.5f;
                if (diff_mode || diff_rate) {
                    if (f_mode) (*env)->SetIntField(env, lp, f_mode, best_id);
                    else front_jni_clear(env);
                    if (f_rate) (*env)->SetFloatField(env, lp, f_rate, want_rate);
                    else front_jni_clear(env);
                    (*env)->CallVoidMethod(env, win, m_set_attr, lp);
                    front_jni_clear(env);
                }
                (*env)->DeleteLocalRef(env, lp);
            } else {
                front_jni_clear(env);
                if (lp) (*env)->DeleteLocalRef(env, lp);
            }
        } else {
            front_jni_clear(env);
        }
    }
    (*env)->DeleteLocalRef(env, win);
}

static void front_call_game_activity_fps(ANativeActivity *act, float fps) {
    if (!act || !act->vm || !act->clazz) return;
    JNIEnv *env = NULL;
    int attached = 0;
    jint st = (*act->vm)->GetEnv(act->vm, (void **)&env, JNI_VERSION_1_6);
    if (st == JNI_EDETACHED) {
        if ((*act->vm)->AttachCurrentThread(act->vm, &env, NULL) != JNI_OK || !env) return;
        attached = 1;
    } else if (st != JNI_OK || !env) {
        return;
    }
    jclass cls = (*env)->GetObjectClass(env, act->clazz);
    if (cls) {
        jmethodID m = (*env)->GetMethodID(env, cls, "setPreferredRefreshRate", "(F)V");
        if (m) {
            (*env)->CallVoidMethod(env, act->clazz, m, (jfloat)fps);
        }
        front_jni_clear(env);
        (*env)->DeleteLocalRef(env, cls);
    } else {
        front_jni_clear(env);
    }
    if (attached) (*act->vm)->DetachCurrentThread(act->vm);
}

static void on_window_created(ANativeActivity *a, ANativeWindow *w) { pthread_mutex_lock(&g_win_mu); g_win = w; pthread_mutex_unlock(&g_win_mu); front_apply_display_mode_ui(a, atomic_load(&g_want_display_hz)); }
static void on_window_destroyed(ANativeActivity *a, ANativeWindow *w) { (void)a; (void)w; pthread_mutex_lock(&g_win_mu); g_win = NULL; pthread_mutex_unlock(&g_win_mu); vk_window_lost(); }
JNIEXPORT void JNICALL Java_org_nx2a_ExternalActivity_externalSurface(JNIEnv *env, jclass cls, jobject surface) {
    (void)cls;
    ANativeWindow *next = surface ? ANativeWindow_fromSurface(env, surface) : NULL;
    pthread_mutex_lock(&g_win_mu); ANativeWindow *old = g_external_win; g_external_win = next; atomic_fetch_add(&g_external_epoch, 1); atomic_store(&g_external_active, next != NULL); pthread_mutex_unlock(&g_win_mu);
    vk_window_lost();
    if (old) ANativeWindow_release(old);
    if (!next) { atomic_store(&g_ext_buttons, 0); atomic_store(&g_ext_presses, 0); atomic_store(&g_ext_menu, 0); dm_input_set(0, 0, 0, 0, 0); }
}

void dm_focus_set(int st); void dm_audio_suspend(int on); void guest_clock_freeze_for(int reason, int on); void dm_gfx_suspend(int on);
// ---- settings (the pause menu's), kept in the files folder as KEY=VALUE lines ----
static char g_root[512];
static char g_internal_dir[512];
static _Atomic int g_set_overlay = 1, g_set_rumble = 1, g_set_fps;   // the gamepad shown; rumble and tap vibration; the frame rate counter (top left)
static _Atomic int g_set_opacity = 60;   // the gamepad's opacity, percent (OV_OPACITY_MIN..MAX: the menu's Opacity slider)
static _Atomic int g_set_grid;   // the layout editor's Snap to grid
// the menu button in play (issue #397): env.txt's DM_MENU_BUTTON=0 (porter port --no-menu-button) leaves it out, as a control the player hid (dm_overlay_hidden):
// not drawn and not touchable, on the gamepad and over the pause menu, so its corner of the screen is the game's. Back (the system's back gesture or key) and a
// controller's Home/Menu key open the menu (handle_event); the layout editor shows it darkened. The external screen's gamepad keeps it (externalOverlay)
static _Atomic int g_menu_btn = 1;
static _Atomic int g_set_labels = -1;   // a controller's face buttons by their label (1) or their position (0); -1: as env.txt says (pad_labels)
// One-shot fallback for the reported Sonic Xbox splash A touch; it never changes the persistent face-button map.
static _Atomic int g_sonic_xbox_intro_a_assist;
static _Atomic int g_sonic_xbox_intro_a_touch;
static _Atomic int g_set_scheme;        // 0 = Auto, 1 = Standard, 2 = Classic
int dm_overlay_scheme(void) { return atomic_load(&g_set_scheme); }
int dm_overlay_legacy_controls(void);
int dm_overlay_legacy_touch(void);
// the player's own layout (overlay_layout.h dm_overlay_custom): [0] the saved one (settings.txt ui= rows), [1] the layout editor's while it is open; per layout
// and control: x + 1, y + 1 in 1/10000 of the window's width and height (0 = the layout's place), the size factor in 1/1000 (0 = 1), 1 when hidden
#define CUST_K 4
static _Atomic int g_cust[2][2][DM_AOV_N][CUST_K], g_cust_ver, g_edit;
static const char *const LAYOUT_NAMES[2] = {"tablet", "phone"};
static int ctl_named(const char *n) { for (int i = 0; i < OV_N; i++) if (!strcmp(OV_LAYOUTS[0][i].name, n)) return i; return -1; }
int dm_opmode(void);   // hle_oe.c: the operation mode selected independently of internal resolution
static _Atomic int g_target_fps, g_graphics_diagnostics;
static _Atomic int g_set_quality;
static _Atomic int g_v_shadows, g_v_casc, g_v_bloom, g_v_ssao, g_v_refl, g_v_lights, g_v_fog, g_v_sharp, g_v_tex, g_v_aniso, g_v_fp16, g_vis_ver;
static void set_opt_env(const char *k, int v, int maxv) {
    if (v <= 0 || v > maxv) unsetenv(k);
    else { char b[4]; snprintf(b, sizeof b, "%d", v - 1); setenv(k, b, 1); }
}
static void visual_settings_apply(int apply_live) {
    int sh = atomic_load(&g_v_shadows), ca = atomic_load(&g_v_casc), bl = atomic_load(&g_v_bloom);
    int rf = atomic_load(&g_v_refl),    lt = atomic_load(&g_v_lights), fg = atomic_load(&g_v_fog);
    int sr = atomic_load(&g_v_sharp),   tx = atomic_load(&g_v_tex),    af = atomic_load(&g_v_aniso);
    int fp = atomic_load(&g_v_fp16);
    set_opt_env("DM_SXS_SHADOWS", sh, 4);
    if (ca <= 0) unsetenv("DM_SXS_CASCADES");
    else setenv("DM_SXS_CASCADES", ca == 1 ? "1" : ca == 2 ? "2" : "4", 1);
    if (bl == 0) { unsetenv("DM_SXS_BLOOM"); unsetenv("DM_SXS_SSAO"); }
    else if (bl == 1) { setenv("DM_SXS_BLOOM", "0", 1); setenv("DM_SXS_SSAO", "0", 1); }
    else if (bl == 2) { setenv("DM_SXS_BLOOM", "1", 1); setenv("DM_SXS_SSAO", "0", 1); }
    else { setenv("DM_SXS_BLOOM", "1", 1); setenv("DM_SXS_SSAO", "1", 1); }
    unsetenv("DM_SXS_SSR"); unsetenv("DM_SXS_PLANAR"); unsetenv("DM_SXS_GODRAYS");
    set_opt_env("DM_SXS_REFL", rf, 4);
    unsetenv("DM_SXS_LIGHT_SHAD");
    set_opt_env("DM_SXS_LIGHTS", lt, 3);
    unsetenv("DM_SXS_CLOUDS"); unsetenv("DM_SXS_DECALS"); unsetenv("DM_SXS_OCCL"); unsetenv("DM_SXS_SCATTER");
    set_opt_env("DM_SXS_FOG", fg, 3);
    if (sr <= 0 || sr > 5) unsetenv("DM_VK_SHARP_OVERRIDE");
    else { static const char *const sv[5] = {"0.00", "0.25", "0.50", "0.75", "1.00"}; setenv("DM_VK_SHARP_OVERRIDE", sv[sr - 1], 1); }
    if (!apply_live) {
        if (tx > 0) setenv("DM_VK_BC_CPU_HALF", tx == 1 ? "1" : "0", 1);
        if (af > 0) setenv("DM_VK_AF", af == 1 ? "1" : af == 2 ? "2" : af == 3 ? "4" : af == 4 ? "8" : "16", 1);
        if (fp > 0) setenv("DM_VK_FP16", fp == 1 ? "0" : fp == 2 ? "1" : "2", 1);
    } else {
        dm_game_quality_patch(atomic_load(&g_set_quality));
    }
}
int dm_program_index(void);
void dm_menu_visual_label(int item, char *out, int cap) {
    if (cap <= 0) return;
    int q = atomic_load(&g_set_quality); q = q < 0 ? 0 : q > 2 ? 2 : q;
    int sonic = dm_program_index() == 1;
    static const char *const sh_n[5] = {"Auto", "Off", "256", "512", "1024"};
    static const char *const sh_s[4] = {"Auto", "512", "1024", "2048"};
    static const char *const ca_n[4] = {"Auto", "1", "2", "4"};
    static const char *const bl_n[4] = {"Auto", "Off", "Bloom", "Bloom+AO"};
    static const char *const bl_s[3] = {"Auto", "Off", "Blur"};
    static const char *const rf_n[5] = {"Auto", "Off", "Planar", "SSR", "Full"};
    static const char *const lt_n[4] = {"Auto", "Off", "Local", "Loc+Sh"};
    static const char *const fg_n[4] = {"Auto", "Off", "Fog", "Full"};
    static const char *const sr_n[6] = {"Auto", "0%", "25%", "50%", "75%", "100%"};
    static const char *const tx_n[3] = {"Auto", "Half", "Full"};
    static const char *const af_n[6] = {"Auto", "Off", "2x", "4x", "8x", "16x"};
    static const char *const fp_n[4] = {"Auto", "Off", "Safe", "Full"};
    if (item == OVM_V_SHADOWS) {
        int v = atomic_load(&g_v_shadows);
        if (!v) snprintf(out, (size_t)cap, "Auto:%s", sonic ? sh_s[q + 1] : (q == 0 ? "Off" : q == 1 ? "512" : "1024"));
        else snprintf(out, (size_t)cap, "%s", sonic ? sh_s[v < 4 ? v : 1] : sh_n[v < 5 ? v : 0]);
        return;
    }
    if (item == OVM_V_CASC) {
        int v = atomic_load(&g_v_casc), sh = atomic_load(&g_v_shadows);
        if (!v) snprintf(out, (size_t)cap, "Auto:%s", sonic ? "-" : (sh == 1 || (!sh && q == 0)) ? "0" : "2");
        else snprintf(out, (size_t)cap, "%s", ca_n[v < 4 ? v : 0]);
        return;
    }
    if (item == OVM_V_BLOOM) {
        int v = atomic_load(&g_v_bloom);
        if (!v) snprintf(out, (size_t)cap, "Auto:%s", sonic ? (q == 2 ? "Blur" : "Off") : (q == 0 ? "Off" : q == 1 ? "Bloom" : "Bloom+"));
        else snprintf(out, (size_t)cap, "%s", sonic ? bl_s[v < 3 ? v : 2] : bl_n[v < 4 ? v : 0]);
        return;
    }
    if (item == OVM_V_REFL) {
        int v = atomic_load(&g_v_refl);
        if (!v) snprintf(out, (size_t)cap, "Auto:%s", sonic ? (q >= 1 ? "FXAA" : "Off") : (q == 0 ? "Off" : q == 1 ? "Planar" : "Full"));
        else snprintf(out, (size_t)cap, "%s", sonic ? (v == 1 ? "Off" : "FXAA") : rf_n[v < 5 ? v : 0]);
        return;
    }
    if (item == OVM_V_LIGHTS) {
        int v = atomic_load(&g_v_lights);
        if (!v) snprintf(out, (size_t)cap, "Auto:%s", sonic ? "-" : (q == 0 ? "Off" : q == 1 ? "Local" : "Loc+Sh"));
        else snprintf(out, (size_t)cap, "%s", lt_n[v < 4 ? v : 0]);
        return;
    }
    if (item == OVM_V_FOG) {
        int v = atomic_load(&g_v_fog);
        if (!v) snprintf(out, (size_t)cap, "Auto:%s", q == 0 ? "Off" : sonic ? "Scatter" : "Full");
        else snprintf(out, (size_t)cap, "%s", sonic ? (v == 1 ? "Off" : "Scatter") : fg_n[v < 4 ? v : 0]);
        return;
    }
    const char *s = "Auto";
    if (item == OVM_V_SHARP)       { int v = atomic_load(&g_v_sharp); s = sr_n[v >= 0 && v < 6 ? v : 0]; }
    else if (item == OVM_V_TEX)    { int v = atomic_load(&g_v_tex);   s = tx_n[v >= 0 && v < 3 ? v : 0]; }
    else if (item == OVM_V_ANISO)  { int v = atomic_load(&g_v_aniso); s = af_n[v >= 0 && v < 6 ? v : 0]; }
    else if (item == OVM_V_FP16)   { int v = atomic_load(&g_v_fp16);  s = fp_n[v >= 0 && v < 4 ? v : 0]; }
    snprintf(out, (size_t)cap, "%s", s);
}
enum { DIAG_MODE_COUNT = 6 };
static const char *const DIAG_MODE_NAMES[DIAG_MODE_COUNT] = {
    "Off", "Timing", "Flat VS", "DynRP+Raw", "NoCull", "NoZeroCopy"
};
void dm_menu_diag_label(char *out, int cap) {
    int m = atomic_load(&g_graphics_diagnostics);
    if (m < 0 || m >= DIAG_MODE_COUNT) m = 0;
    snprintf(out, (size_t)cap, "%s", DIAG_MODE_NAMES[m]);
}
void nvn_present_config(int hz, int display_mode);
static void graphics_diagnostics_start(void) {
    int m = atomic_load(&g_graphics_diagnostics);
    if (m <= 0 || m >= DIAG_MODE_COUNT) return;
    if (m == 1) {
        char path[700];
        snprintf(path, sizeof path, "%s/fps-timing.tsv", g_root);
        setenv("DM_NVN_TSV", path, 1);
        setenv("DM_NVN_TSV_CALLS", "0", 1);
        // The TSV already stores every frame; avoid one synchronous log write per dropped frame.
        unsetenv("DM_SLOWFRAME");
        setenv("DM_VK_SAMP_LOG", "128", 1);
        setenv("DM_VK_LOG_UPLOADS", "1", 1);
        setenv("DM_VK_LOG_SPARSE", "1", 1);
        setenv("DM_VK_PRESENT_EXTENTS", "1", 0);
        setenv("DM_VK_PIPE_LOG", "2", 0);
        setenv("DM_VK_MEM_DIAG", "1", 1);
        setenv("DM_VK_PASS_TIMES", "1", 1);
        setenv("DM_VK_PASS_SPIKE", "100", 0);
        setenv("DM_VK_CRUMBS", "1", 1);
        // Frame dumps perform synchronous GPU readback. Keep them opt-in via
        // env.txt so ordinary timing captures do not stall a loading transition.
    } else if (m == 2) {
        setenv("DM_VK_X_FLAT_VS", "ffffffffffffffff:1", 1);
    } else if (m == 3) {
        setenv("DM_VK_RP", "0", 1);
        setenv("DM_VK_FP16", "0", 1);
        setenv("DM_VK_MALI_UBO_SSBO", "0", 1);
        setenv("DM_VK_QUIRK_MALI_UBO_DYN_COMP", "0", 1);
        setenv("DM_VK_DYN_SSBO", "0", 1);
        setenv("DM_VK_NARROW_BAR", "0", 1);
        setenv("DM_VK_UBWC", "0", 1);
        setenv("DM_VK_FAST_CLEAR", "0", 1);
        setenv("DM_VK_STRIP_UV_NAN", "0", 1);
    } else if (m == 4) {
        setenv("DM_VK_NOCULL", "1", 1);
    } else if (m == 5) {
        setenv("DM_VK_NO_ZEROCOPY", "1", 1);
    }
    LOG("[diag] diagnostic profile active: %s (%d)", DIAG_MODE_NAMES[m], m);
}
static const int TARGET_FPS[] = {0, 30, 60, 120};
static _Atomic int g_set_render_scale = 2; // 0=0.50x, 1=0.75x, 2=1.00x of the selected internal resolution
static _Atomic int g_set_resolution = 1; // 0=1080p, 1=720p, 2=540p, 3=480p, 4=360p, 5=900p
static _Atomic int g_set_driver = 0;       // 0=System, 1=Turnip (built-in or custom)
static _Atomic int g_set_fsr;
static _Atomic int g_set_quality = 2;
static _Atomic int g_turnip_allowed;
static _Atomic int g_adrenotools_present;
static _Atomic int g_drv_ver;
static long sxsg_cpu_max_mhz(void);
static uint64_t sxsg_sys_ram_mb(void);
static char g_turnip_driver[128];          // bundled APK Turnip library name
static pthread_mutex_t g_drv_mu = PTHREAD_MUTEX_INITIALIZER;
static char g_custom_driver[512];          // selected custom driver absolute .so path (empty when System or built-in Turnip)
static char g_custom_driver_name[80];
typedef struct { int kind; char name[80]; char path[512]; } dm_driver_entry;
#define DRV_MAX 64
static dm_driver_entry g_drv_list[DRV_MAX];
static int g_drv_count;
static const int GAME_RENDER_WIDTHS[6] = {1920, 1280, 960, 854, 640, 1600};
static const int GAME_RENDER_HEIGHTS[6] = {1080, 720, 540, 480, 360, 900};
static const char *const RENDER_SCALE_VALUES[3] = {"0.50", "0.75", "1.00"};
static int turnip_supported_device(void) {
    char value[PROP_VALUE_MAX] = {0};
    const char *keys[] = {"ro.hardware.vulkan", "ro.hardware.egl"};
    for (unsigned i = 0; i < sizeof keys / sizeof keys[0]; i++) {
        value[0] = 0;
        if (__system_property_get(keys[i], value) <= 0) continue;
        for (char *p = value; *p; p++) if (*p >= 'A' && *p <= 'Z') *p += 'a' - 'A';
        if (strstr(value, "adreno") || strstr(value, "freedreno")) return 1;
        if (strstr(value, "mali") || strstr(value, "xclipse") || strstr(value, "vivante") || strstr(value, "powervr")) return 0;
    }
    return 0; // unknown GPUs keep Android's system Vulkan driver
}
static int is_mali_device(void) {
    char value[PROP_VALUE_MAX] = {0};
    const char *keys[] = {"ro.hardware.vulkan", "ro.hardware.egl"};
    for (unsigned i = 0; i < sizeof keys / sizeof keys[0]; i++) {
        value[0] = 0;
        if (__system_property_get(keys[i], value) <= 0) continue;
        for (char *p = value; *p; p++) if (*p >= 'A' && *p <= 'Z') *p += 'a' - 'A';
        if (strstr(value, "mali")) return 1;
    }
    return 0;
}
static int is_xclipse_device(void) {
    char value[PROP_VALUE_MAX] = {0};
    const char *keys[] = {"ro.hardware.vulkan", "ro.hardware.egl"};
    for (unsigned i = 0; i < sizeof keys / sizeof keys[0]; i++) {
        value[0] = 0;
        if (__system_property_get(keys[i], value) <= 0) continue;
        for (char *p = value; *p; p++) if (*p >= 'A' && *p <= 'Z') *p += 'a' - 'A';
        if (strstr(value, "xclipse") || strstr(value, "s5e")) return 1;
    }
    return 0;
}
static void trim_eol(char *s) {
    size_t n = strlen(s);
    while (n > 0 && (s[n - 1] == '\n' || s[n - 1] == '\r' || s[n - 1] == ' ' || s[n - 1] == '\t')) s[--n] = 0;
}
static void driver_stem_name(const char *path, char *out, size_t cap) {
    const char *b = strrchr(path, '/');
    b = (b && b[1]) ? b + 1 : path;
    snprintf(out, cap, "%s", b);
    size_t n = strlen(out);
    if (n > 3 && !strcmp(out + n - 3, ".so")) out[n - 3] = 0;
}
static void json_str_field(const char *buf, const char *key, char *out, size_t cap) {
    if (!cap) return;
    out[0] = 0;
    char pat[64];
    snprintf(pat, sizeof pat, "\"%s\"", key);
    const char *p = strstr(buf, pat);
    if (!p) return;
    p += strlen(pat);
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    if (*p != ':') return;
    p++;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    if (*p != '"') return;
    p++;
    size_t k = 0;
    while (*p && *p != '"' && *p != '\r' && *p != '\n' && k + 1 < cap) {
        if (*p == '\\' && p[1]) p++;
        out[k++] = *p++;
    }
    out[k] = 0;
}
static void driver_add_entry(int kind, const char *name, const char *path) {
    if (g_drv_count >= DRV_MAX) return;
    for (int i = 0; i < g_drv_count; i++) {
        if (g_drv_list[i].kind == kind && !strcmp(g_drv_list[i].path, path)) return;
    }
    dm_driver_entry *e = &g_drv_list[g_drv_count++];
    e->kind = kind;
    snprintf(e->name, sizeof e->name, "%s", name && *name ? name : "Custom");
    snprintf(e->path, sizeof e->path, "%s", path ? path : "");
}
static void driver_scan_dir(const char *dir_path) {
    if (!dir_path || !*dir_path) return;
    DIR *d = opendir(dir_path);
    if (!d) return;
    struct dirent *de;
    while ((de = readdir(d)) != NULL && g_drv_count < DRV_MAX) {
        if (de->d_name[0] == '.') continue;
        char entry_path[512];
        snprintf(entry_path, sizeof entry_path, "%s/%s", dir_path, de->d_name);
        struct stat st;
        if (stat(entry_path, &st) != 0) continue;
        if (S_ISREG(st.st_mode)) {
            size_t nl = strlen(de->d_name);
            if (nl > 3 && !strcasecmp(de->d_name + nl - 3, ".so") && access(entry_path, R_OK) == 0) {
                char nm[80];
                driver_stem_name(entry_path, nm, sizeof nm);
                driver_add_entry(2, nm, entry_path);
            }
            continue;
        }
        if (!S_ISDIR(st.st_mode)) continue;
        char name[80] = "", lib[160] = "";
        char info_path[560];
        snprintf(info_path, sizeof info_path, "%s/driver.info", entry_path);
        FILE *inf = fopen(info_path, "r");
        if (inf) {
            char ln[256];
            while (fgets(ln, sizeof ln, inf)) {
                trim_eol(ln);
                if (!strncmp(ln, "name=", 5)) snprintf(name, sizeof name, "%s", ln + 5);
                else if (!strncmp(ln, "lib=", 4)) snprintf(lib, sizeof lib, "%s", ln + 4);
            }
            fclose(inf);
        }
        if (!lib[0]) {
            char meta_path[560];
            snprintf(meta_path, sizeof meta_path, "%s/meta.json", entry_path);
            FILE *mf = fopen(meta_path, "r");
            if (mf) {
                char jbuf[4096];
                size_t nr = fread(jbuf, 1, sizeof jbuf - 1, mf);
                fclose(mf);
                jbuf[nr] = 0;
                if (!name[0]) json_str_field(jbuf, "name", name, sizeof name);
                json_str_field(jbuf, "libraryName", lib, sizeof lib);
            }
        }
        if (!lib[0]) {
            DIR *sd = opendir(entry_path);
            if (sd) {
                struct dirent *sde;
                char first_so[160] = "";
                while ((sde = readdir(sd)) != NULL) {
                    size_t sl = strlen(sde->d_name);
                    if (sl <= 3 || strcasecmp(sde->d_name + sl - 3, ".so")) continue;
                    if (!first_so[0]) snprintf(first_so, sizeof first_so, "%s", sde->d_name);
                    if (strcasestr(sde->d_name, "vulkan") || strcasestr(sde->d_name, "freedreno") || strcasestr(sde->d_name, "adreno")) {
                        snprintf(lib, sizeof lib, "%s", sde->d_name);
                        break;
                    }
                }
                if (!lib[0] && first_so[0]) snprintf(lib, sizeof lib, "%s", first_so);
                closedir(sd);
            }
        }
        if (!lib[0]) continue;
        char full_so[560];
        snprintf(full_so, sizeof full_so, "%s/%s", entry_path, lib);
        if (access(full_so, R_OK) != 0) continue;
        if (!name[0]) snprintf(name, sizeof name, "%s", de->d_name);
        driver_add_entry(2, name, full_so);
    }
    closedir(d);
}
static int drv_entry_cmp(const void *a, const void *b) {
    const dm_driver_entry *da = (const dm_driver_entry *)a, *db = (const dm_driver_entry *)b;
    return strcasecmp(da->name, db->name);
}
static void driver_scan_all(void) {
    pthread_mutex_lock(&g_drv_mu);
    g_drv_count = 0;
    driver_add_entry(0, "System", "");
    if (atomic_load(&g_turnip_allowed) && g_turnip_driver[0])
        driver_add_entry(1, "Turnip (built-in)", g_turnip_driver);
    int fixed = g_drv_count;
    char dpath[560];
    if (g_internal_dir[0]) {
        snprintf(dpath, sizeof dpath, "%s/drivers", g_internal_dir);
        driver_scan_dir(dpath);
    }
    if (g_root[0] && strcmp(g_root, g_internal_dir) != 0) {
        snprintf(dpath, sizeof dpath, "%s/drivers", g_root);
        driver_scan_dir(dpath);
    }
    if (g_drv_count > fixed + 1)
        qsort(&g_drv_list[fixed], (size_t)(g_drv_count - fixed), sizeof g_drv_list[0], drv_entry_cmp);
    if (g_custom_driver[0]) {
        int found = 0;
        for (int i = 0; i < g_drv_count; i++) {
            if (g_drv_list[i].kind == 2 && !strcmp(g_drv_list[i].path, g_custom_driver)) {
                snprintf(g_custom_driver_name, sizeof g_custom_driver_name, "%s", g_drv_list[i].name);
                found = 1;
                break;
            }
        }
        if (!found && !g_custom_driver_name[0])
            driver_stem_name(g_custom_driver, g_custom_driver_name, sizeof g_custom_driver_name);
    }
    pthread_mutex_unlock(&g_drv_mu);
}
static void graphics_driver_select(int use_custom_or_turnip, const char *custom_path, const char *custom_name) {
    if (custom_path && custom_path[0]) {
        if (!atomic_load(&g_adrenotools_present) || access(custom_path, R_OK) != 0) {
            LOG("[graphics] custom Vulkan driver unavailable (%s); using system Vulkan", custom_path);
            use_custom_or_turnip = 0;
            custom_path = NULL;
        }
    }
    pthread_mutex_lock(&g_drv_mu);
    if (use_custom_or_turnip && custom_path && custom_path[0]) {
        snprintf(g_custom_driver, sizeof g_custom_driver, "%s", custom_path);
        if (custom_name && custom_name[0]) snprintf(g_custom_driver_name, sizeof g_custom_driver_name, "%s", custom_name);
        else driver_stem_name(custom_path, g_custom_driver_name, sizeof g_custom_driver_name);
        atomic_store(&g_set_driver, 1);
        setenv("DM_VK_DRIVER", g_custom_driver, 1);
        LOG("[graphics] custom Vulkan driver selected: %s (%s) (restart required)", g_custom_driver_name, g_custom_driver);
    } else {
        g_custom_driver[0] = 0;
        g_custom_driver_name[0] = 0;
        int use_turnip = !!use_custom_or_turnip && atomic_load(&g_turnip_allowed) && g_turnip_driver[0];
        if (use_custom_or_turnip && !use_turnip)
            LOG("[graphics] bundled Turnip is unavailable for this GPU or APK; using system Vulkan");
        atomic_store(&g_set_driver, use_turnip);
        if (use_turnip) {
            setenv("DM_VK_DRIVER", g_turnip_driver, 1);
            LOG("[graphics] bundled Turnip selected: %s (restart required)", g_turnip_driver);
        } else {
            unsetenv("DM_VK_DRIVER");
            LOG("[graphics] system Vulkan selected (restart required)");
        }
    }
    pthread_mutex_unlock(&g_drv_mu);
    atomic_fetch_add(&g_drv_ver, 1);
}
static void graphics_driver_apply(int use_turnip) {
    graphics_driver_select(use_turnip, NULL, NULL);
}
void dm_driver_label(char *out, int cap) {
    if (!out || cap <= 0) return;
    if (!atomic_load(&g_adrenotools_present)) { snprintf(out, (size_t)cap, "System only"); return; }
    if (!atomic_load(&g_set_driver)) { snprintf(out, (size_t)cap, "System"); return; }
    pthread_mutex_lock(&g_drv_mu);
    if (g_custom_driver[0]) {
        snprintf(out, (size_t)cap, "%s", g_custom_driver_name[0] ? g_custom_driver_name : "Custom");
    } else if (atomic_load(&g_turnip_allowed)) {
        snprintf(out, (size_t)cap, "Turnip");
    } else {
        snprintf(out, (size_t)cap, "System");
    }
    pthread_mutex_unlock(&g_drv_mu);
}
static void graphics_settings_apply(void) {
    int ri = atomic_load(&g_set_resolution), si = atomic_load(&g_set_render_scale);
    if (ri < 0 || ri >= 6) ri = 0;
    if (si < 0 || si >= 3) si = 2;
    float scale = si == 0 ? 0.50f : si == 1 ? 0.75f : 1.00f;
    int width = ((int)(GAME_RENDER_WIDTHS[ri] * scale + 0.5f)) & ~1;
    int height = ((int)(GAME_RENDER_HEIGHTS[ri] * scale + 0.5f)) & ~1;
    char value[16];
    snprintf(value, sizeof value, "%d", width); setenv("DM_GAME_RENDER_WIDTH", value, 1);
    snprintf(value, sizeof value, "%d", height); setenv("DM_GAME_RENDER_HEIGHT", value, 1);
    setenv("DM_RENDER_SCALE", RENDER_SCALE_VALUES[si], 1); // retained for other games' frame-step scale state
    LOG("[graphics] internal view %dx%d (%dp × %.2f), output scale unchanged", width, height, GAME_RENDER_HEIGHTS[ri], scale);
}
static const char *const FSR_SHARP_VALUES[3] = {"0", "0.45", "0.85"};
static void graphics_fsr_apply(int mode) {
    int m = mode < 0 ? 0 : mode > 2 ? 2 : mode;
    atomic_store(&g_set_fsr, m);
    setenv("DM_VK_CAS", "1", 1);
    setenv("DM_VK_CAS_SHARP", FSR_SHARP_VALUES[m], 1);
    LOG("[graphics] upscaler %s (DM_VK_CAS_SHARP=%s)", m == 0 ? "Off" : m == 1 ? "SGSR" : "FSR 1.0", FSR_SHARP_VALUES[m]);
}
static void graphics_fsr_init(int fsr_setting) {
    const char *env_cas = getenv("DM_VK_CAS");
    const char *env_sharp = getenv("DM_VK_CAS_SHARP");
    if (fsr_setting >= 0) {
        graphics_fsr_apply(fsr_setting);
    } else if (env_cas && !atoi(env_cas)) {
        atomic_store(&g_set_fsr, 0);
    } else if (env_sharp && *env_sharp) {
        float s = strtof(env_sharp, NULL);
        atomic_store(&g_set_fsr, s <= 0.0f ? 0 : s >= 0.65f ? 2 : 1);
    } else if (env_cas && atoi(env_cas)) {
        // An explicit environment opt-in keeps the renderer's default sharpness.
        atomic_store(&g_set_fsr, 1);
    } else {
        // CAS sharpening adds a presentation pass (five or twelve texture taps).
        // A low CPU clock does not show that the GPU needs sharpening; on Mali G57,
        // the issue #13 report saw most texture artifacts disappear with CAS off.
        graphics_fsr_apply(0);
    }
}
extern void vk_tex_set_quality(int preset) __attribute__((weak));
static void graphics_quality_apply(int preset, int apply_live) {
    static const char *const q_names[3] = {"Low", "Medium", "High"};
    static const char *const q_env[3] = {"0", "1", "2"};
    int p = preset < 0 ? 0 : preset > 2 ? 2 : preset;
    atomic_store(&g_set_quality, p);
    setenv("DM_SXS_QUALITY", q_env[p], 1);
    if (vk_tex_set_quality) vk_tex_set_quality(p);
    if (apply_live) dm_game_quality_patch(p);
    LOG("[graphics] graphics preset: %s", q_names[p]);
}
static int sxsg_auto_tier(void) {
    uint64_t ram_mb = sxsg_sys_ram_mb();
    long cpu_mhz = sxsg_cpu_max_mhz();
    int mali = is_mali_device();
    int xclipse = is_xclipse_device();
    if ((ram_mb > 0 && ram_mb <= 4608ull) || (cpu_mhz > 0 && cpu_mhz < 2300)) return 0;
    if (mali || xclipse || (ram_mb > 0 && ram_mb <= 6656ull) || (cpu_mhz > 0 && cpu_mhz < 2900)) return 1;
    return 2;
}
static void graphics_quality_init(int quality_setting) {
    const char *env_q = getenv("DM_SXS_QUALITY");
    if (quality_setting >= 0) {
        graphics_quality_apply(quality_setting, 0);
    } else if (env_q && *env_q) {
        int p = !strcmp(env_q, "low") || !strcmp(env_q, "perf") ? 0
              : !strcmp(env_q, "med") || !strcmp(env_q, "medium") ? 1
              : !strcmp(env_q, "high") ? 2 : atoi(env_q);
        graphics_quality_apply(p, 0);
    } else {
        int tier = sxsg_auto_tier();
        graphics_quality_apply(tier, 0);
        LOG("[graphics] auto quality tier %d (RAM=%llu MB, CPU=%ld MHz, GPU=%s)",
            tier, (unsigned long long)sxsg_sys_ram_mb(), sxsg_cpu_max_mhz(),
            is_mali_device() ? "Mali" : is_xclipse_device() ? "Xclipse" : "Adreno/Other");
    }
}
static int pad_style(void);
static int pad_labels(void);
int dm_program_index(void);
static void settings_save(void);
static void settings_load(void) {
    const char *env_driver = getenv("DM_VK_DRIVER");
    const char *packaged_driver = (env_driver && env_driver[0] && env_driver[0] != '/') ? env_driver : NULL;
    int has_adrenotools = 0;
    {
        Dl_info di;
        if (dladdr((void *)settings_load, &di) && di.dli_fname && strrchr(di.dli_fname, '/')) {
            char dir[512], at_path[560], drv_path[560];
            snprintf(dir, sizeof dir, "%.*s", (int)(strrchr(di.dli_fname, '/') - di.dli_fname), di.dli_fname);
            snprintf(at_path, sizeof at_path, "%s/libadrenotools.so", dir);
            has_adrenotools = (access(at_path, R_OK) == 0);
            if (!packaged_driver) {
                snprintf(drv_path, sizeof drv_path, "%s/libvulkan_freedreno.so", dir);
                if (has_adrenotools && !access(drv_path, R_OK)) packaged_driver = "libvulkan_freedreno.so";
            }
        }
    }
    atomic_store(&g_adrenotools_present, has_adrenotools);
    snprintf(g_turnip_driver, sizeof g_turnip_driver, "%s", packaged_driver ? packaged_driver : "");
    atomic_store(&g_turnip_allowed, has_adrenotools && g_turnip_driver[0] && turnip_supported_device());
    int driver_setting = -1; // absent means use the APK's packaged driver when this GPU supports it
    int fsr_setting = -1, graphics_setting = -1, legacy_quality = -1, res_setting = -1;
    char custom_setting[512] = "";
    char p[600]; snprintf(p, sizeof p, "%s/settings.txt", g_root); FILE *f = fopen(p, "r"); char line[600];
    if (!f) {
        if (env_driver && env_driver[0] == '/' && access(env_driver, R_OK) == 0 && has_adrenotools)
            graphics_driver_select(1, env_driver, NULL);
        else
            graphics_driver_apply(atomic_load(&g_turnip_allowed));
        driver_scan_all();
        int auto_res = (sxsg_sys_ram_mb() > 0 && sxsg_sys_ram_mb() <= 4608ull) ? 3 : (sxsg_auto_tier() == 0 ? 2 : 1);
        atomic_store(&g_set_resolution, auto_res);
        graphics_fsr_init(-1);
        graphics_quality_init(-1);
        graphics_settings_apply();
    } else {
    while (fgets(line, sizeof line, f)) { int v; if (sscanf(line, "overlay=%d", &v) == 1) atomic_store(&g_set_overlay, v != 0); else if (sscanf(line, "rumble=%d", &v) == 1) atomic_store(&g_set_rumble, v != 0);
        else if (sscanf(line, "fps=%d", &v) == 1) atomic_store(&g_set_fps, v != 0);
        else if (sscanf(line, "graphics_diagnostics=%d", &v) == 1) atomic_store(&g_graphics_diagnostics, (v >= 0 && v < DIAG_MODE_COUNT) ? v : 0);
        else if (sscanf(line, "lsfg_mode=%d", &v) == 1) { extern void vk_fg_set_mode(int); vk_fg_set_mode(v); }
        else if (sscanf(line, "target_fps=%d", &v) == 1) {
            for (int i = 1; i < 4; i++) if (v == TARGET_FPS[i]) {
                atomic_store(&g_target_fps, i);
                atomic_store(&g_want_display_hz, v);
                setenv("DM_PRESENT_INTERVAL", "display", 1);
                setenv("DM_PRESENT_HZ", v == 30 ? "30" : v == 60 ? "60" : "120", 1);
                setenv("DM_VK_WINDOW_GAME_RATE", "1", 1);
                setenv("DM_GAMEPATCH_FPS", v == 30 ? "30" : v == 60 ? "60" : "120", 1);
                // A 120 Hz request is an engine/display ceiling, not the host's
                // 60 Hz frame-step cap. Keep the game's own frame pacing active
                // and let the engine patch plus display cadence reach 120.
                setenv("DM_FPS_TARGET", v == 30 ? "30" : v == 60 ? "60" : "0", 1);
                dm_game_fps_patch(v == 30 ? 30 : v == 60 ? 60 : 120);
                nvn_present_config(v, 1);
                setenv("DM_FPS_CEILING", "0", 1);
                setenv("DM_ADAPTIVE_FPS", "0", 1);
                break;
            }
        }
        else if (sscanf(line, "render_scale=%d", &v) == 1) {
            atomic_store(&g_set_render_scale, v < 0 ? 2 : v > 2 ? 2 : v);
        }
        else if (sscanf(line, "driver=%d", &v) == 1) driver_setting = v != 0;
        else if (!strncmp(line, "custom_driver=", 14)) {
            snprintf(custom_setting, sizeof custom_setting, "%s", line + 14);
            trim_eol(custom_setting);
        }
        else if (sscanf(line, "fsr=%d", &v) == 1) fsr_setting = v < 0 ? 0 : v > 2 ? 2 : v;
        else if (sscanf(line, "graphics=%d", &v) == 1) graphics_setting = v < 0 ? 0 : v > 2 ? 2 : v;
        else if (sscanf(line, "quality=%d", &v) == 1) legacy_quality = (v != 0);
        else if (sscanf(line, "resolution=%d", &v) == 1 && v >= 0 && v < 6) res_setting = v;
        else if (sscanf(line, "opacity=%d", &v) == 1) atomic_store(&g_set_opacity, v < OV_OPACITY_MIN ? OV_OPACITY_MIN : v > OV_OPACITY_MAX ? OV_OPACITY_MAX : v);
        else if (sscanf(line, "grid=%d", &v) == 1) atomic_store(&g_set_grid, v != 0);
        else if (sscanf(line, "labels=%d", &v) == 1) atomic_store(&g_set_labels, (v >= 0 && v <= 2) ? v : (v != 0));
        else if (sscanf(line, "scheme=%d", &v) == 1) atomic_store(&g_set_scheme, v % 3);
        else if (sscanf(line, "v_shadows=%d", &v) == 1 && v >= 0 && v < 5) atomic_store(&g_v_shadows, v);
        else if (sscanf(line, "v_casc=%d", &v) == 1 && v >= 0 && v < 4) atomic_store(&g_v_casc, v);
        else if (sscanf(line, "v_bloom=%d", &v) == 1 && v >= 0 && v < 4) atomic_store(&g_v_bloom, v);
        else if (sscanf(line, "v_refl=%d", &v) == 1 && v >= 0 && v < 5) atomic_store(&g_v_refl, v);
        else if (sscanf(line, "v_lights=%d", &v) == 1 && v >= 0 && v < 4) atomic_store(&g_v_lights, v);
        else if (sscanf(line, "v_fog=%d", &v) == 1 && v >= 0 && v < 4) atomic_store(&g_v_fog, v);
        else if (sscanf(line, "v_sharp=%d", &v) == 1 && v >= 0 && v < 6) atomic_store(&g_v_sharp, v);
        else if (sscanf(line, "v_tex=%d", &v) == 1 && v >= 0 && v < 3) atomic_store(&g_v_tex, v);
        else if (sscanf(line, "v_aniso=%d", &v) == 1 && v >= 0 && v < 6) atomic_store(&g_v_aniso, v);
        else if (sscanf(line, "v_fp16=%d", &v) == 1 && v >= 0 && v < 4) atomic_store(&g_v_fp16, v);
        else if (!strncmp(line, "ui=", 3)) {   // ui=<layout>,<control>,<x>,<y>,<size>[,<hidden>]: x, y in 1/10000 of the window (-1 the layout's place), size in 1/1000
            char lay[16], name[32]; int x, y, z, hid = 0, l, i;
            if (sscanf(line + 3, "%15[^,],%31[^,],%d,%d,%d,%d", lay, name, &x, &y, &z, &hid) < 5 || (i = ctl_named(name)) < 0) continue;
            for (l = 0; l < 2 && strcmp(lay, LAYOUT_NAMES[l]); l++) {}
            if (l == 2) continue;
            if (x >= 0 && x <= 10000 && y >= 0 && y <= 10000) { atomic_store(&g_cust[0][l][i][0], x + 1); atomic_store(&g_cust[0][l][i][1], y + 1); }
            if (z >= OVE_SCALE_MIN * 1000 && z <= OVE_SCALE_MAX * 1000) atomic_store(&g_cust[0][l][i][2], z);
            if (hid == 1 && OV_LAYOUTS[l][i].kind != OV_MENU) atomic_store(&g_cust[0][l][i][3], 1);
        } else if (sscanf(line, "menu_x=%d", &v) == 1 && v >= 0 && v <= 10000) { int m = ctl_named("menu"); for (int l = 0; l < 2 && m >= 0; l++) atomic_store(&g_cust[0][l][m][0], v + 1); }   // before
        else if (sscanf(line, "menu_y=%d", &v) == 1 && v >= 0 && v <= 10000) { int m = ctl_named("menu"); for (int l = 0; l < 2 && m >= 0; l++) atomic_store(&g_cust[0][l][m][1], v + 1); }   // the editor
    }
    fclose(f);
    if (res_setting >= 0) atomic_store(&g_set_resolution, res_setting);
    else {
        int auto_res = (sxsg_sys_ram_mb() > 0 && sxsg_sys_ram_mb() <= 4608ull) ? 3 : (sxsg_auto_tier() == 0 ? 2 : 1);
        atomic_store(&g_set_resolution, auto_res);
    }
    if (driver_setting == 1 && custom_setting[0] && access(custom_setting, R_OK) == 0 && has_adrenotools)
        graphics_driver_select(1, custom_setting, NULL);
    else if (driver_setting < 0 && env_driver && env_driver[0] == '/' && access(env_driver, R_OK) == 0 && has_adrenotools)
        graphics_driver_select(1, env_driver, NULL);
    else
        graphics_driver_apply(driver_setting < 0 ? atomic_load(&g_turnip_allowed) : driver_setting);
    driver_scan_all();
    graphics_fsr_init(fsr_setting);
    graphics_quality_init(graphics_setting >= 0 ? graphics_setting : legacy_quality >= 0 ? (legacy_quality ? 1 : 2) : -1);
    visual_settings_apply(0);
    graphics_settings_apply();
    }
    {
        extern int vk_fg_get_mode(void);
        int fg_mode = vk_fg_get_mode();
        if (fg_mode > 0) {
            int t = atomic_load(&g_target_fps);
            int base_hz = (t == 1) ? 30 : (t == 2) ? 60 : (t == 3) ? 120 : 0;
            int mult = fg_mode >= 2 ? 3 : 2;
            int eff_hz = base_hz > 0 ? base_hz * mult : (mult == 3 ? 120 : 60);
            if (eff_hz > 120) eff_hz = 120;
            atomic_store(&g_want_display_hz, eff_hz);
            setenv("DM_PRESENT_HZ", eff_hz >= 120 ? "120" : "60", 1);
        }
    }
    setenv("DM_PAD_LABEL", pad_style() == 2 ? "2" : pad_style() == 1 ? "1" : "0", 1);
    atomic_store(&g_sonic_xbox_intro_a_assist, (dm_program_index() == 1 && pad_labels()) ? 4 : 0);

    const char *active_drv = getenv("DM_VK_DRIVER");
    if (active_drv && *active_drv) {
        char guard[600];
        snprintf(guard, sizeof guard, "%s/.driver_boot_pending", g_root);
        if (access(guard, F_OK) == 0) {
            unlink(guard);
            LOG("[RED] [graphics] previous custom Vulkan driver failed to initialize; reverting to System Vulkan");
            graphics_driver_apply(0);
            settings_save();
        } else {
            FILE *gf = fopen(guard, "w");
            if (gf) {
                fputs(active_drv, gf);
                fclose(gf);
                setenv("DM_VK_DRIVER_GUARD", guard, 1);
            }
        }
    } else {
        unsetenv("DM_VK_DRIVER_GUARD");
    }
}
static void settings_save(void) {
    char p[600], tmp[610]; snprintf(p, sizeof p, "%s/settings.txt", g_root); snprintf(tmp, sizeof tmp, "%s.new", p);
    FILE *f = fopen(tmp, "w"); if (!f) { LOG("[RED] cannot write %s", tmp); return; }
    fprintf(f, "overlay=%d\nrumble=%d\nresolution=%d\nfps=%d\nopacity=%d\ngrid=%d\n", atomic_load(&g_set_overlay), atomic_load(&g_set_rumble), atomic_load(&g_set_resolution), atomic_load(&g_set_fps),
            atomic_load(&g_set_opacity), atomic_load(&g_set_grid));
    fprintf(f, "graphics_diagnostics=%d\n", atomic_load(&g_graphics_diagnostics));
    fprintf(f, "render_scale=%d\n", atomic_load(&g_set_render_scale));
    fprintf(f, "driver=%d\n", atomic_load(&g_set_driver));
    pthread_mutex_lock(&g_drv_mu);
    if (g_custom_driver[0]) fprintf(f, "custom_driver=%s\n", g_custom_driver);
    pthread_mutex_unlock(&g_drv_mu);
    fprintf(f, "fsr=%d\n", atomic_load(&g_set_fsr));
    fprintf(f, "graphics=%d\n", atomic_load(&g_set_quality));
    { extern int vk_fg_get_mode(void); fprintf(f, "lsfg_mode=%d\n", vk_fg_get_mode()); }
    int target = atomic_load(&g_target_fps);
    if (target) fprintf(f, "target_fps=%d\n", TARGET_FPS[target]);
    if (atomic_load(&g_set_labels) >= 0) fprintf(f, "labels=%d\n", atomic_load(&g_set_labels));   // (only once the player chose: until then env.txt decides)
    fprintf(f, "scheme=%d\n", atomic_load(&g_set_scheme));
    fprintf(f, "v_shadows=%d\nv_casc=%d\nv_bloom=%d\nv_refl=%d\nv_lights=%d\nv_fog=%d\nv_sharp=%d\nv_tex=%d\nv_aniso=%d\nv_fp16=%d\n",
            atomic_load(&g_v_shadows), atomic_load(&g_v_casc), atomic_load(&g_v_bloom), atomic_load(&g_v_refl),
            atomic_load(&g_v_lights), atomic_load(&g_v_fog), atomic_load(&g_v_sharp), atomic_load(&g_v_tex),
            atomic_load(&g_v_aniso), atomic_load(&g_v_fp16));
    for (int l = 0; l < 2; l++) for (int i = 0; i < OV_N; i++) {
        _Atomic int *c = g_cust[0][l][i]; int x = atomic_load(&c[0]), y = atomic_load(&c[1]), z = atomic_load(&c[2]), hid = atomic_load(&c[3]);
        if ((x && y) || z || hid) fprintf(f, "ui=%s,%s,%d,%d,%d,%d\n", LAYOUT_NAMES[l], OV_LAYOUTS[0][i].name, x && y ? x - 1 : -1, x && y ? y - 1 : -1, z ? z : 1000, hid);
    }
    fclose(f); rename(tmp, p);
}
void dm_lan_android_start(ANativeActivity *act);   // lan_android.c: the Wi-Fi multicast lock for local play over the LAN (DM_LAN=1)
void dm_haptics_android_start(ANativeActivity *act, int on); void dm_haptics_android_tap(void); void dm_haptics_android_device(int id); void dm_haptics_android_set(int on);
void dm_haptics_suspend(unsigned reason, int suspended);
__attribute__((weak)) void dm_overlay_redraw(void) {}   // the backend presents the last frame again (the pause menu changed while the game is held)

// ---- holding the game: in the background and while the pause menu is open. Its clock reads wait (reason 1) and its audio goes to the silent sink ----
static _Atomic int g_running, g_bg, g_menu;
int dm_overlay_legacy_touch(void) { return !atomic_load(&g_menu) && dm_overlay_legacy_controls(); }
static pthread_mutex_t g_hold_mu = PTHREAD_MUTEX_INITIALIZER; static int g_held;
static _Atomic int g_ime_on;
static _Atomic int g_tx_on;   // text entry open (front_text_input): the game is held as by the menu
static void hold_sync(void) {
    pthread_mutex_lock(&g_hold_mu);
    int want = atomic_load(&g_bg) || atomic_load(&g_menu) || atomic_load(&g_tx_on) || atomic_load(&g_ime_on);
    if (want != g_held) { g_held = want; if (want) { dm_movie_hold(1); dm_audio_suspend(1); guest_clock_freeze_for(1, 1); } else { guest_clock_freeze_for(1, 0); dm_audio_suspend(0); dm_movie_hold(0); } }
    pthread_mutex_unlock(&g_hold_mu);
}
static void shake_sensor(int on);   // the accelerometer, off in the background (input, below)
static void go_background(void) { if (!atomic_load(&g_running) || atomic_exchange(&g_bg, 1)) return; dm_focus_set(2); dm_focus_set(3);   // through OutOfFocus, as a game sees HOME and then the suspension (front_mac.m does the same)
    hold_sync(); dm_gfx_suspend(1); shake_sensor(0); }
static void go_foreground(void) { if (!atomic_load(&g_running) || !atomic_exchange(&g_bg, 0)) return; dm_gfx_suspend(0); hold_sync(); dm_focus_set(2); shake_sensor(1); }
void dm_perf_gpu_release(void);   // perf_android.c: the GPU's clock control back to its governor (DM_GPU_TURBO)
// The clock control goes back after go_background: its dm_gfx_suspend waits for the presents in progress, and one of them could otherwise set the GPU's power control again
static void on_pause(ANativeActivity *a) { (void)a; go_background(); dm_perf_gpu_release(); }
// Back in front, the game is out of focus until the window has the input focus again (Android sends it after onResume): without this it stayed OutOfFocus for good,
// and Blasphemous 2's Unity, which asks for focus notifications, kept its title paused and ignored every press after a trip to another app. A window losing focus while in
// front (a system dialog, the notification shade) is OutOfFocus as on the Switch's HOME overlay
static void on_window_focus(ANativeActivity *a, int focused) { if (focused) front_apply_display_mode_ui(a, atomic_load(&g_want_display_hz)); if (atomic_load(&g_running) && !atomic_load(&g_bg)) dm_focus_set(focused ? 1 : 2); }
// A save manager's request, or a RomFS the app cannot read (romfs_readable), asked the app to end (ANativeActivity_onCreate): Activity.finish() when it is resumed, through JNI on the main thread.
// ANativeActivity_finish, from onCreate or from here, left the activity on the screen (Y700, Android 16), and porter's am start -W waited out its timeout
static int g_quit;
static void act_finish(ANativeActivity *a) {
    JNIEnv *E = a->env; jclass c = (*E)->GetObjectClass(E, a->clazz); jmethodID m = c ? (*E)->GetMethodID(E, c, "finish", "()V") : NULL;
    if (m) (*E)->CallVoidMethod(E, a->clazz, m);
    if (!m || (*E)->ExceptionCheck(E)) { (*E)->ExceptionClear(E); LOG("[RED] Activity.finish() failed: the app ends itself"); _exit(0); }
}
// #294: Game Mode can change while the app is paused. Query on every resume, including NativeActivity without Java helpers.
extern void dm_perf_game_mode(int mode);
static void activity_game_mode(ANativeActivity *a) {
    int mode = 0; JNIEnv *E = a->env;
    if (a->sdkVersion >= 31) {
        if ((*E)->PushLocalFrame(E, 8) < 0) (*E)->ExceptionClear(E);
        else {
            do {
                jclass c = (*E)->GetObjectClass(E, a->clazz); if ((*E)->ExceptionCheck(E) || !c) break;
                jmethodID service = (*E)->GetMethodID(E, c, "getSystemService", "(Ljava/lang/String;)Ljava/lang/Object;"); if ((*E)->ExceptionCheck(E) || !service) break;
                jstring name = (*E)->NewStringUTF(E, "game"); if ((*E)->ExceptionCheck(E) || !name) break;
                jobject manager = (*E)->CallObjectMethod(E, a->clazz, service, name); if ((*E)->ExceptionCheck(E) || !manager) break;
                c = (*E)->GetObjectClass(E, manager); if ((*E)->ExceptionCheck(E) || !c) break;
                jmethodID get = (*E)->GetMethodID(E, c, "getGameMode", "()I"); if ((*E)->ExceptionCheck(E) || !get) break;
                int value = (*E)->CallIntMethod(E, manager, get); if ((*E)->ExceptionCheck(E)) break;
                mode = value;
            } while (0);
            if ((*E)->ExceptionCheck(E)) (*E)->ExceptionClear(E);
            (*E)->PopLocalFrame(E, NULL);
        }
    }
    dm_perf_game_mode(mode);   // absent service / older Android keeps the standard policy
}
static void on_resume(ANativeActivity *a) { if (g_quit) { act_finish(a); return; } activity_game_mode(a); front_apply_display_mode_ui(a, atomic_load(&g_want_display_hz)); go_foreground(); }
static void on_destroy(ANativeActivity *a) { (void)a; int dm_program_index(void); LOG("[switch-trace] on_destroy called (program=%d)", dm_program_index()); dm_perf_gpu_release(); _exit(0); }   // one game per process

// ---- input ----
static AInputQueue *g_queue; static ALooper *g_ilooper;
// Java's dialog has its own input channel; hand its events to the normal input thread.
typedef struct ext_touch { const AInputEvent *event; struct ext_touch *next; unsigned epoch; } ext_touch;
static pthread_mutex_t g_ext_touch_mu = PTHREAD_MUTEX_INITIALIZER;
static ext_touch *g_ext_touch_head, *g_ext_touch_tail;
static _Atomic int g_ext_touch_enabled;
typedef const AInputEvent *(*motion_from_java_fn)(JNIEnv *, jobject);
typedef const AInputEvent *(*key_from_java_fn)(JNIEnv *, jobject);
typedef void (*input_release_fn)(const AInputEvent *);
static motion_from_java_fn g_motion_from_java;
static key_from_java_fn g_key_from_java;
static input_release_fn g_input_release;
static pthread_once_t g_ext_touch_once = PTHREAD_ONCE_INIT;
static void ext_touch_init(void) {
    g_motion_from_java = (motion_from_java_fn)dlsym(RTLD_DEFAULT, "AMotionEvent_fromJava");
    g_key_from_java = (key_from_java_fn)dlsym(RTLD_DEFAULT, "AKeyEvent_fromJava");
    g_input_release = (input_release_fn)dlsym(RTLD_DEFAULT, "AInputEvent_release");
}
static jboolean external_event(JNIEnv *env, jobject java_event, int key, int touch) {
    pthread_once(&g_ext_touch_once, ext_touch_init);
    if (!java_event || !dm_external_active() || !g_input_release || (key ? !g_key_from_java : !g_motion_from_java)) return JNI_FALSE;
    unsigned epoch = atomic_load(&g_external_epoch);
    const AInputEvent *event = key ? g_key_from_java(env, java_event) : g_motion_from_java(env, java_event);
    ext_touch *item = event ? malloc(sizeof *item) : NULL;
    if (!item) { if (event) g_input_release(event); return JNI_FALSE; }
    *item = (ext_touch){event, NULL, epoch};
    pthread_mutex_lock(&g_ext_touch_mu);
    if (g_ext_touch_tail && g_ext_touch_tail->epoch == item->epoch && external_moves_match(g_ext_touch_tail->event, event)) {
        g_input_release(g_ext_touch_tail->event); g_ext_touch_tail->event = event; free(item);
    } else {
        if (g_ext_touch_tail) g_ext_touch_tail->next = item; else g_ext_touch_head = item;
        g_ext_touch_tail = item;
    }
    if (touch) atomic_store(&g_ext_touch_enabled, 1);
    pthread_mutex_unlock(&g_ext_touch_mu);
    if (g_ilooper) ALooper_wake(g_ilooper);
    return JNI_TRUE;
}
JNIEXPORT jboolean JNICALL Java_org_nx2a_ExternalActivity_externalTouch(JNIEnv *env, jclass cls, jobject event) { (void)cls; return external_event(env, event, 0, 1); }
JNIEXPORT jboolean JNICALL Java_org_nx2a_ExternalActivity_externalControllerKey(JNIEnv *env, jclass cls, jobject event) { (void)cls; return external_event(env, event, 1, 0); }
JNIEXPORT jboolean JNICALL Java_org_nx2a_ExternalActivity_externalControllerMotion(JNIEnv *env, jclass cls, jobject event) { (void)cls; return external_event(env, event, 0, 0); }
void dm_audio_route_device(int32_t id);
int32_t dm_aaudio_get_device(void);
JNIEXPORT void JNICALL Java_org_nx2a_ExternalActivity_externalAudio(JNIEnv *env, jclass cls, jint id) { (void)env; (void)cls; dm_audio_route_device(id); }
JNIEXPORT jint JNICALL Java_org_nx2a_ExternalActivity_externalAudioSelected(JNIEnv *env, jclass cls) { (void)env; (void)cls; return dm_aaudio_get_device(); }
JNIEXPORT void JNICALL Java_org_nx2a_ExternalActivity_externalHaptic(JNIEnv *env, jclass cls) { (void)env; (void)cls; dm_haptics_android_tap(); }
JNIEXPORT void JNICALL Java_org_nx2a_ExternalActivity_externalInput(JNIEnv *env, jclass cls, jlong buttons, jint lx, jint ly, jint rx, jint ry, jboolean menu) {
    (void)env; (void)cls;
    uint64_t old = atomic_exchange(&g_ext_buttons, (uint64_t)buttons);
    atomic_fetch_or(&g_ext_presses, (uint64_t)buttons & ~old);
    if (((uint64_t)buttons & ~old) || menu) dm_haptics_android_tap();
    atomic_store(&g_ext_lx, lx); atomic_store(&g_ext_ly, ly); atomic_store(&g_ext_rx, rx); atomic_store(&g_ext_ry, ry);
    if (menu) atomic_fetch_add(&g_ext_menu, 1);
    if (g_ilooper) ALooper_wake(g_ilooper);
}
// Each controller is a player of its own, as on the Mac (front_mac.m): it takes a slot (pad_slots.h) the first time it sends input that counts (a mapped key, or
// an axis past its dead zone or threshold: a device that says it is a gamepad and sends nothing or only idle reports takes none, issues #22 and #210), player 1
// first. Only a controller as pad_watch counts one takes a slot (not virtual, a gamepad or a joystick); every other device's input (a keyboard's or a remote's keys,
// `adb shell input`) is player 1's, as before. A controller that comes back gets its player back by its InputDevice descriptor (read at its first input, pad_key_now,
// as a DualSense sends input before pad_watch sees it), also when it comes back under a new id before pad_watch's next poll freed the old one, and pad_watch frees
// the slot when the device goes. The touch gamepad, shaking and the game's rumble stay player 1's. DM_PAD_MERGE=1: every controller is player 1, as before
static uint64_t g_btn[DM_PLAYERS]; static float g_ax[DM_PLAYERS][8]; static int g_pad_used;   // per player: lx ly rx ry lt rt hatx haty
static pad_slots g_slots; static int g_pad_merge = -1;
static struct { int id, style; char key[64]; } g_dev_key[16]; static int g_ndev_key;   // each controller's descriptor (its name when it has none), from pad_watch
static _Atomic int g_auto_pad_dev = -1;
static pthread_mutex_t g_slot_mu = PTHREAD_MUTEX_INITIALIZER;   // the slots, the keys and the per-player state: the input thread and pad_watch
static int jx(JNIEnv *E) { if (!(*E)->ExceptionCheck(E)) return 0; (*E)->ExceptionClear(E); return 1; }
static JavaVM *g_vm; static jclass g_in_cls; static jmethodID g_in_get, g_in_desc, g_in_name, g_in_src, g_in_virt, g_in_ven;   // InputDevice for the input thread (input_thread attaches it)
static void pad_key_now(int id, char *out, size_t n) {   // input thread: a controller's descriptor (its name when it has none) before pad_watch learns it; "" when unknown
    JNIEnv *E = NULL; out[0] = 0;
    if (!g_vm || !g_in_cls || (*g_vm)->GetEnv(g_vm, (void **)&E, JNI_VERSION_1_6) != JNI_OK) return;
    jobject d = (*E)->CallStaticObjectMethod(E, g_in_cls, g_in_get, id); if (jx(E) || !d) return;
    jmethodID m[2] = { g_in_desc, g_in_name };
    for (int k = 0; k < 2 && !out[0]; k++) {
        jstring s = m[k] ? (*E)->CallObjectMethod(E, d, m[k]) : NULL; const char *c = !jx(E) && s ? (*E)->GetStringUTFChars(E, s, NULL) : NULL;
        if (c) { snprintf(out, n, "%s", c); (*E)->ReleaseStringUTFChars(E, s, c); }
        if (s) (*E)->DeleteLocalRef(E, s);
    }
    (*E)->DeleteLocalRef(E, d);
}
// input thread: a device by pad_watch's test. 1: a controller (not virtual, a gamepad or a joystick); 0: not one; -1: gone (InputDevice.getDevice gives null);
// -2: unknown (Java cannot be asked on this thread)
static int pad_dev_kind(int id) {
    JNIEnv *E = NULL;
    if (!g_vm || !g_in_cls || !g_in_src || !g_in_virt || (*g_vm)->GetEnv(g_vm, (void **)&E, JNI_VERSION_1_6) != JNI_OK) return -2;
    jobject d = (*E)->CallStaticObjectMethod(E, g_in_cls, g_in_get, id); if (jx(E)) return -2; if (!d) return -1;
    jint src = (*E)->CallIntMethod(E, d, g_in_src); jboolean virt = (*E)->CallBooleanMethod(E, d, g_in_virt); int bad = jx(E);
    (*E)->DeleteLocalRef(E, d);
    return bad ? -2 : !virt && ((src & AINPUT_SOURCE_GAMEPAD) == AINPUT_SOURCE_GAMEPAD || (src & AINPUT_SOURCE_JOYSTICK) == AINPUT_SOURCE_JOYSTICK);
}
// Nintendo (0) vs Xbox (1) vs PlayStation (2) face-button mode in the pause menu (settings.txt labels=).
static int pad_style(void) {
    int s = atomic_load(&g_set_labels); if (s >= 0 && s <= 2) return s;
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("DM_PAD_LABEL"); if (!e) e = getenv("DM_PAD_XBOX");
        int v = e ? atoi(e) : 0;
        on = (v == 2) ? 2 : (v != 0) ? 1 : 0;
    }
    return on;
}
static int pad_labels(void) { return pad_style() != 0; }
int dm_overlay_pad_style(void) { return pad_style(); }
int dm_overlay_xbox_layout(void) { return pad_style() == 1; }
void dm_menu_pad_label(char *out, int cap) {
    int st = pad_style();
    snprintf(out, (size_t)cap, "%s", st == 2 ? "PlayStation" : st == 1 ? "Xbox" : "Nintendo");
}
// A/B and X/Y stay in the native physical positions: Shadow's West=Homing/Interact
// and North=Chaos Spear already match Xbox X/Y and PlayStation Square/Triangle.
int dm_overlay_swap_abxy(void) { return 0; }
int dm_program_index(void);
int dm_overlay_swap_xy(void) { return 0; }
static uint64_t key_bit(int32_t k) {
    uint64_t bit;
    switch (k) {
    case AKEYCODE_BUTTON_A: bit = DM_BTN_B; break; case AKEYCODE_BUTTON_B: bit = DM_BTN_A; break; case AKEYCODE_BUTTON_X: bit = DM_BTN_Y; break; case AKEYCODE_BUTTON_Y: bit = DM_BTN_X; break;
    case AKEYCODE_BUTTON_L1: bit = DM_BTN_L; break; case AKEYCODE_BUTTON_R1: bit = DM_BTN_R; break; case AKEYCODE_BUTTON_L2: bit = DM_BTN_ZL; break; case AKEYCODE_BUTTON_R2: bit = DM_BTN_ZR; break;
    case AKEYCODE_BUTTON_THUMBL: bit = DM_BTN_LS; break; case AKEYCODE_BUTTON_THUMBR: bit = DM_BTN_RS; break; case AKEYCODE_BUTTON_START: bit = DM_BTN_PLUS; break; case AKEYCODE_BUTTON_SELECT: bit = DM_BTN_MINUS; break;
    case AKEYCODE_DPAD_UP: bit = DM_BTN_UP; break; case AKEYCODE_DPAD_DOWN: bit = DM_BTN_DOWN; break; case AKEYCODE_DPAD_LEFT: bit = DM_BTN_LEFT; break; case AKEYCODE_DPAD_RIGHT: bit = DM_BTN_RIGHT; break;
    default: bit = 0; break;
    }
    return ov_xbox_swap_xy_bits(bit);
}
static int32_t axis(float v) { if (v > -0.12f && v < 0.12f) return 0; return (int32_t)(v * DM_STICK_MAX); }
static uint64_t g_shake_btn;   // DM_BTN_SHAKE while the device is being shaken (below); input thread only
static uint64_t pad_axis_buttons(const float axes[8]) {
    uint64_t b = 0;
    if (axes[4] > 0.5f) b |= DM_BTN_ZL;
    if (axes[5] > 0.5f) b |= DM_BTN_ZR;
    if (axes[6] < -0.5f) b |= DM_BTN_LEFT;
    if (axes[6] > 0.5f) b |= DM_BTN_RIGHT;
    if (axes[7] < -0.5f) b |= DM_BTN_UP;
    if (axes[7] > 0.5f) b |= DM_BTN_DOWN;
    return b;
}
static void pad_publish(int p) {   // caller holds g_slot_mu
    uint64_t b = g_btn[p] | (p ? 0 : g_shake_btn) | pad_axis_buttons(g_ax[p]);
    int32_t lx = axis(g_ax[p][0]), ly = -axis(g_ax[p][1]), rx = axis(g_ax[p][2]), ry = -axis(g_ax[p][3]);
    if (p == 0 && dm_program_index() == 1 && pad_labels()) {
        static uint64_t prev_b;
        uint64_t down_b = b & ~prev_b;
        prev_b = b;
        if ((b & ~DM_BTN_B) || lx || ly || rx || ry) {
            atomic_store(&g_sonic_xbox_intro_a_assist, 0);
        } else if (down_b & DM_BTN_B) {
            int rem = atomic_load(&g_sonic_xbox_intro_a_assist);
            if (rem > 0) {
                atomic_compare_exchange_strong(&g_sonic_xbox_intro_a_assist, &rem, rem - 1);
                atomic_store(&g_sonic_xbox_intro_a_touch, 1);
            }
        }
        if (atomic_load(&g_sonic_xbox_intro_a_touch)) {
            if (b & DM_BTN_B) b |= DM_BTN_PLUS;
            else atomic_store(&g_sonic_xbox_intro_a_touch, 0);
        }
    }
    dm_pad_set_player(p, b, lx, ly, rx, ry);   // Android's y grows downward, the Switch's upward
}
static const void *pad_owner(int id) { return (const void *)((uintptr_t)(uint32_t)id + 1); }   // the slot table's key for a device id (never null)
// Devices that sent input and hold no slot, so the input thread asks Java about each once: st 0, not a controller as pad_watch counts one (a keyboard's or a
// remote's keys, `adb shell input`'s virtual device): its input is player 1's, as all input was before, and it takes no slot; 1, a controller that has sent
// only idle reports so far (issue #210's silent system device: it never takes a player); 2, a controller refused because every player is taken (logged once,
// and asked about again only when a player is free, pad_gone). Caller holds g_slot_mu
static struct { int id, st; } g_noslot[16]; static int g_nnoslot;
// The player of a device's input: its slot, taken the first time it sends input that counts (take: a mapped key going down, or an axis past its dead zone or threshold, the
// test pad_mark_used is called on); 0 for a device that is not a controller; -1 for a controller with no player. Caller holds g_slot_mu
static int pad_player(int id, int32_t src, int take) {
    if (g_pad_merge < 0) { const char *e = getenv("DM_PAD_MERGE"); g_pad_merge = e && atoi(e) != 0; }
    if (g_pad_merge) return 0;
    int p = pad_slot_of(&g_slots, pad_owner(id)); if (p >= 0) return p;
    int i = 0; while (i < g_nnoslot && g_noslot[i].id != id) i++;
    if (i == g_nnoslot) {   // its first input: pad_watch's test (not virtual, a gamepad or a joystick); the event's source stands in when Java cannot be asked
        int k = pad_dev_kind(id);
        if (k == -2) k = id >= 0 && ((src & AINPUT_SOURCE_GAMEPAD) == AINPUT_SOURCE_GAMEPAD || (src & AINPUT_SOURCE_JOYSTICK) == AINPUT_SOURCE_JOYSTICK);
        if (i == 16) { memmove(g_noslot, g_noslot + 1, 15 * sizeof *g_noslot); i = 15; } else g_nnoslot++;
        g_noslot[i].id = id; g_noslot[i].st = k == 1;   // (gone already: pad_watch would not count it either)
        if (k != 1) LOG("[input] device %d is not a controller: its input is player 1's, and it takes no player", id);
    }
    if (!g_noslot[i].st) return 0;
    if (g_noslot[i].st == 2 || !take) return -1;
    const char *key = ""; for (int j = 0; j < g_ndev_key; j++) if (g_dev_key[j].id == id) key = g_dev_key[j].key;
    char now[64]; if (!*key) { pad_key_now(id, now, sizeof now); key = now; }
    int q = pad_slot_named(&g_slots, key);   // a fast reconnect: the same controller back under a new id before pad_watch's next poll freed the old one
    if (q >= 0) { int old = (int)((uintptr_t)g_slots.owner[q] - 1);
        if (pad_dev_kind(old) == -1) { pad_slot_free(&g_slots, g_slots.owner[q]); LOG("[input] controller (device %d) is back as device %d", old, id); } }
    p = pad_slot_take(&g_slots, pad_owner(id), key);
    if (p < 0) { g_noslot[i].st = 2; LOG("[input] controller (device %d): all %d players are taken, it is not used until one is free", id, DM_PLAYERS); return -1; }
    g_noslot[i] = g_noslot[--g_nnoslot];   // (it holds a slot now)
    g_btn[p] = 0; memset(g_ax[p], 0, sizeof g_ax[p]);
    LOG("[input] controller (device %d) is player %d (npad %#x)", id, p + 1, dm_player_npad(p));
    return p;
}
static int ci_contains(const char *hay, const char *needle) {
    if (!hay || !needle || !*needle) return 0;
    size_t nlen = strlen(needle);
    for (const char *p = hay; *p; p++) {
        size_t i = 0;
        while (i < nlen && p[i]) {
            char a = p[i], b = needle[i];
            if (a >= 'A' && a <= 'Z') a += 'a' - 'A';
            if (b >= 'A' && b <= 'Z') b += 'a' - 'A';
            if (a != b) break;
            i++;
        }
        if (i == nlen) return 1;
    }
    return 0;
}
static int pad_detect_style(int vendor_id, const char *name) {
    if (vendor_id == 0x054c ||
        ci_contains(name, "dualsense") || ci_contains(name, "dualshock") ||
        ci_contains(name, "playstation") || ci_contains(name, "wireless controller") ||
        ci_contains(name, "sixaxis") || ci_contains(name, "ps5") ||
        ci_contains(name, "ps4") || ci_contains(name, "ps3")) {
        return 2;
    }
    if (vendor_id == 0x057e ||
        ci_contains(name, "nintendo") || ci_contains(name, "joy-con") ||
        ci_contains(name, "joycon") || ci_contains(name, "pro controller") ||
        ci_contains(name, "switch") || ci_contains(name, "famicom")) {
        return 0;
    }
    return 1;
}
static int pad_dev_style_now(int id) {
    pthread_mutex_lock(&g_slot_mu);
    for (int i = 0; i < g_ndev_key; i++) {
        if (g_dev_key[i].id == id && g_dev_key[i].style >= 0) {
            int st = g_dev_key[i].style;
            pthread_mutex_unlock(&g_slot_mu);
            return st;
        }
    }
    pthread_mutex_unlock(&g_slot_mu);
    JNIEnv *E = NULL;
    if (!g_vm || !g_in_cls || !g_in_get || (*g_vm)->GetEnv(g_vm, (void **)&E, JNI_VERSION_1_6) != JNI_OK) return -1;
    jobject d = (*E)->CallStaticObjectMethod(E, g_in_cls, g_in_get, id);
    if (jx(E) || !d) return -1;
    jint ven = g_in_ven ? (*E)->CallIntMethod(E, d, g_in_ven) : 0; jx(E);
    jstring s = g_in_name ? (*E)->CallObjectMethod(E, d, g_in_name) : NULL;
    const char *nm = (!jx(E) && s) ? (*E)->GetStringUTFChars(E, s, NULL) : NULL;
    int st = pad_detect_style((int)ven, nm ? nm : "");
    if (nm) (*E)->ReleaseStringUTFChars(E, s, nm);
    if (s) (*E)->DeleteLocalRef(E, s);
    (*E)->DeleteLocalRef(E, d);
    return st;
}
static int pad_apply_style(int next, int save_to_disk, const char *reason) {
    if (next < 0 || next > 2) return -1;
    if (dm_game_pad_layout_patch(next != 0) >= 0) {
        extern __attribute__((weak)) void vk_tex_pad_layout_changed(void);
        atomic_store(&g_set_labels, next);
        setenv("DM_PAD_LABEL", next == 2 ? "2" : next == 1 ? "1" : "0", 1);
        if (vk_tex_pad_layout_changed) vk_tex_pad_layout_changed();
        atomic_store(&g_sonic_xbox_intro_a_assist, (dm_program_index() == 1 && next != 0) ? 4 : 0);
        atomic_store(&g_sonic_xbox_intro_a_touch, 0);
        atomic_fetch_add(&g_cust_ver, 1);
        if (save_to_disk) settings_save();
        dm_overlay_redraw();
        LOG("[input] switched face-button layout to %s (%s)",
            next == 2 ? "PlayStation" : next == 1 ? "Xbox" : "Nintendo", reason ? reason : "manual");
        return 1;
    }
    LOG("[input] kept %s face-button setting because the game rejected the layout patch",
        pad_style() == 2 ? "PlayStation" : pad_style() == 1 ? "Xbox" : "Nintendo");
    return -1;
}
static void pad_learn(int id, const char *key, int style) {   // pad_watch: a controller's descriptor, kept for when it takes a slot (and on the slot it holds already)
    pthread_mutex_lock(&g_slot_mu);
    int i = 0; while (i < g_ndev_key && g_dev_key[i].id != id) i++;
    if (i == 16) { memmove(g_dev_key, g_dev_key + 1, 15 * sizeof *g_dev_key); i = 15; } else if (i == g_ndev_key) g_ndev_key++;
    g_dev_key[i].id = id; g_dev_key[i].style = style; snprintf(g_dev_key[i].key, sizeof g_dev_key[i].key, "%s", key);
    int p = pad_slot_of(&g_slots, pad_owner(id)); if (p >= 0) snprintf(g_slots.last[p], sizeof g_slots.last[p], "%s", key);
    pthread_mutex_unlock(&g_slot_mu);
}
static void pad_gone(int id) {   // pad_watch: the device went; its player is free, with nothing left pressed, and a controller refused for want of a player may take it
    if (id == atomic_load(&g_auto_pad_dev)) atomic_store(&g_auto_pad_dev, -1);
    pthread_mutex_lock(&g_slot_mu);
    int p = pad_slot_free(&g_slots, pad_owner(id));
    for (int i = 0; i < g_nnoslot; ) if (g_noslot[i].id == id) g_noslot[i] = g_noslot[--g_nnoslot]; else { if (p >= 0 && g_noslot[i].st == 2) g_noslot[i].st = 1; i++; }
    if (p >= 0) { g_btn[p] = 0; memset(g_ax[p], 0, sizeof g_ax[p]); pad_publish(p); dm_pad_players(pad_slot_mask(&g_slots) | 1); LOG("[input] player %d is free", p + 1); }
    // player 1's controller went: its rumble back to the phone until the next player 1 sends input (pad_mark_used); pad_watch hands it back only when no controller is
    // in use, so with player 2's still in use the game's rumble went to a device that was gone. (Under the lock: a controller taking player 1 next routes it after this)
    if (p == 0) dm_haptics_android_device(-1);
    pthread_mutex_unlock(&g_slot_mu);
}
// ---- the on-screen gamepad (overlay_layout.h): a pointer that goes down on a control keeps it until it lifts; every other pointer is the game's touch screen ----
static _Atomic int g_overlay = 1;   // shown until a controller sends input, restored at the next touch if enabled
static _Atomic int g_pads;          // controllers attached and used (pad_watch), for the vibration handoff
static _Atomic int g_pad_in = -1;   // the device that last sent a controller's input (handle_event), which pad_watch then counts
static _Atomic int g_knob[2][2];    // the sticks' knob offsets, in 1/10000 of the stick radius
static _Atomic int64_t g_press_t[16], g_menu_t, g_stick_t[2];   // when each overlay button (by DM_BTN_* bit), the menu button and each stick went down, 0 = not held
static _Atomic uint64_t g_touch_btn;   // the overlay buttons held, cleared by the menu or keyboard
static int64_t mono_ns(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return (int64_t)ts.tv_sec * 1000000000 + ts.tv_nsec; }
// A system input device can report itself as an active controller (issues #22, #210). The saved choice must still work, and the menu must stay reachable.
int dm_overlay_visible(void) {
    if (atomic_load(&g_set_overlay) && atomic_load(&g_overlay)) return 1;
    return atomic_load(&g_menu_btn) ? 2 : 0;
}
int dm_overlay_layout(void) {   // the phone's layout in a window at least OV_PHONE_ASPECT wide for its height (overlay_layout.h)
    static int last_w = -1, last_h = -1, phone;
    ANativeWindow *w = phone_window(); int ww = w ? ANativeWindow_getWidth(w) : 0, wh = w ? ANativeWindow_getHeight(w) : 0;
    if (ww != last_w || wh != last_h) { last_w = ww; last_h = wh; phone = ov_layout_for_size(ww, wh);
        if (wh > 0) LOG("[overlay] window %dx%d: the %s layout", ww, wh, phone ? "phone" : "tablet"); }
    return phone;
}
int dm_overlay_custom(int layout, int ctl, float *x, float *y, float *s) {   // (the editor's own while it is open)
    if (layout < 0 || layout > 1 || ctl < 0 || ctl >= OV_N) return 0;
    _Atomic int *c = g_cust[atomic_load(&g_edit) ? 1 : 0][layout][ctl]; int cx = atomic_load(&c[0]), cy = atomic_load(&c[1]), z = atomic_load(&c[2]);
    *s = z ? z / 1000.0f : 1;
    if (!cx || !cy) return 0;
    *x = (cx - 1) / 10000.0f; *y = (cy - 1) / 10000.0f; return 1;
}
int dm_overlay_custom_ver(void) { return atomic_load(&g_cust_ver); }
int dm_overlay_hidden(int layout, int ctl) {
    return layout >= 0 && layout <= 1 && ctl >= 0 && ctl < OV_N
        && (atomic_load(&g_cust[atomic_load(&g_edit) ? 1 : 0][layout][ctl][3]) || (OV_LAYOUTS[layout][ctl].kind == OV_MENU && !atomic_load(&g_menu_btn)));
}
int dm_overlay_off(int layout, int ctl) { return !atomic_load(&g_edit) && dm_overlay_hidden(layout, ctl); }
float dm_overlay_opacity(void) { return atomic_load(&g_set_opacity) / 100.0f; }
static void cust_place(int set, int l, int i, float x, float y) { atomic_store(&g_cust[set][l][i][0], 1 + (int)lroundf(x * 10000)); atomic_store(&g_cust[set][l][i][1], 1 + (int)lroundf(y * 10000)); }
int64_t dm_overlay_pressed(int ctl, uint64_t bit) {
    if (ctl < 0 || ctl >= OV_N) return 0;
    if (OV_CTLS[ctl].kind == OV_MENU) return atomic_load(&g_menu_t);
    if (OV_CTLS[ctl].kind == OV_STICK_L || OV_CTLS[ctl].kind == OV_STICK_R) return atomic_load(&g_stick_t[OV_CTLS[ctl].kind == OV_STICK_R]);
    if (OV_CTLS[ctl].kind == OV_BUTTON) {
        bit = OV_CTLS[ctl].btn;
        if (bit == DM_BTN_ZR && dm_overlay_legacy_touch()) bit = DM_BTN_Y;
        else bit = ov_xbox_swap_xy_bits(bit);
    }
    return bit && bit < 1u << 16 ? atomic_load(&g_press_t[__builtin_ctzll(bit)]) : 0;
}
static int g_dpi;   // the display's density (AConfiguration), 0 = unknown
float dm_overlay_scale(void) {
    static int last_w = -1, last_h = -1; static float s = 1;
    ANativeWindow *w = phone_window(); int ww = w ? ANativeWindow_getWidth(w) : 0, h = w ? ANativeWindow_getHeight(w) : 0;
    if (h != last_h || ww != last_w) { last_w = ww; last_h = h; s = 1;   // (the width picks the layout, whose buttons are sized for its form factor)
        float face = 0.1f; const ov_ctl *L = OV_CTLS; for (int i = 0; i < OV_N; i++) if (L[i].kind == OV_BUTTON && L[i].btn == DM_BTN_A) face = L[i].w;   // A's width, in window heights
        if (h > 0 && g_dpi > 0 && g_dpi < 0xfffe) { float mm = face * (float)h / (float)g_dpi * 25.4f; s = OV_MIN_MM / mm; if (s < 1) s = 1; if (s > 1.45f) s = 1.45f; s = ov_fit_scale(OV_CTLS, (float)ww, (float)h, s); }   // (no further than the controls fit the window)
        LOG("[overlay] window %dx%d, density %d dpi: face buttons %.1f mm, controls x%.2f", ww, h, g_dpi, h > 0 && g_dpi > 0 && g_dpi < 0xfffe ? face * h / g_dpi * 25.4f : 0, s); }
    return s;
}
void dm_overlay_knob(int stick, float *dx, float *dy) { *dx = atomic_load(&g_knob[stick][0]) / 10000.0f; *dy = atomic_load(&g_knob[stick][1]) / 10000.0f; }
// Geometry and state come from the same tables and saved settings as native hit-testing.
JNIEXPORT jfloatArray JNICALL Java_org_nx2a_ExternalActivity_externalOverlay(JNIEnv *env, jclass cls, jint width, jint height) {
    (void)cls;
    if (width <= 0 || height <= 0) return NULL;
    int layout = ov_layout_for_size(width, height);
    jfloat values[5 + OV_N * 9];
    int state = dm_menu_state();
    values[0] = layout; values[1] = dm_overlay_scale(); values[2] = dm_overlay_opacity(); values[3] = state < 0 ? -1 : state & 0xffffff;
    for (int i = 0; i < OV_N; i++) {
        const ov_ctl *c = &OV_LAYOUTS[layout][i]; float b[4], kx = 0, ky = 0;
        ov_box(c, (float)width, (float)height, b);
        if (c->kind == OV_STICK_L || c->kind == OV_STICK_R) dm_overlay_knob(c->kind == OV_STICK_R, &kx, &ky);
        uint64_t held = 0;
        if (c->kind == OV_DPAD) { for (int d = 0; d < 4; d++) if (dm_overlay_pressed(i, OV_DPAD_BITS[d])) held |= 1u << d; }
        else if (dm_overlay_pressed(i, 0)) held = 1;
        jfloat *v = &values[4 + i * 9];
        // v[0] = -1: hidden by the player (ExternalActivity draws nothing of it). The menu button stays: the second screen's own way to the menu, beside the game
        v[0] = ov_off(c) && c->kind != OV_MENU ? -1 : c->kind; v[1] = b[0]; v[2] = b[1]; v[3] = b[2]; v[4] = b[3]; v[5] = (jfloat)held; v[6] = kx; v[7] = ky; v[8] = ov_cscale(c);
    }
    values[4 + OV_N * 9] = dm_overlay_visible();
    jfloatArray out = (*env)->NewFloatArray(env, (jsize)(5 + OV_N * 9));
    if (out) (*env)->SetFloatArrayRegion(env, out, 0, (jsize)(5 + OV_N * 9), values);
    return out;
}
static int g_ptr_ctl[32];   // pointer id → control index + 1 (0 = the touch screen)
static int ctl_at(float x, float y, float W, float H) {   // the control under (x, y) in pixels, -1 if none (in the layout editor: every control, shown or not)
    int best = -1, vis = atomic_load(&g_edit) ? 1 : dm_overlay_visible(), shown = vis == 1; float bd = 1e9f;
    if (!vis) return -1;   // no overlay: every touch is the game's
    for (int i = 0; i < OV_N; i++) {
        const ov_ctl *c = &OV_CTLS[i]; if (!shown && c->kind != OV_MENU) continue;   // hidden: only the menu button answers
        if (ov_off(c)) continue;   // hidden by the player in the layout editor
        float b[4]; ov_box(c, W, H, b);
        float d = ov_sdf(c, b, x - b[0], y - b[1]), reach = ov_reach(c, b, H), m = fminf(b[2], b[3]);
        if (d < reach && (d + m) / (m + reach) < bd) { bd = (d + m) / (m + reach); best = i; }   // between two, the one the touch is deeper into, for its size
    }
    if (shown && !atomic_load(&g_edit) && (best < 0 || (OV_CTLS[best].kind == OV_BUTTON && (OV_CTLS[best].btn & (DM_BTN_A | DM_BTN_B | DM_BTN_X | DM_BTN_Y))))) {
        uint64_t pair = ov_face_combo(OV_CTLS, x, y, W, H);
        if (pair) for (int i = 0; i < OV_N; i++) if (OV_CTLS[i].kind == OV_BUTTON && (OV_CTLS[i].btn & pair)) return i;
    }
    return best;
}
// dragging the menu button: the pointer holding it, whether it has moved past OV_DRAG_SLOP, where it went down and the finger's offset from the button's centre
static struct { int id, moved; float x0, y0, gx, gy; } g_drag = {-1};
static void menu_grab(int id, const ov_ctl *m, float x, float y, float W, float H) {
    float b[4]; ov_box(m, W, H, b);
    g_drag.id = id; g_drag.moved = 0; g_drag.x0 = x; g_drag.y0 = y; g_drag.gx = b[0] - x; g_drag.gy = b[1] - y;
}
static void menu_drag(const ov_ctl *m, float x, float y, float W, float H) {   // the button follows the finger once it has moved, kept whole on the screen
    if (!g_drag.moved && hypotf(x - g_drag.x0, y - g_drag.y0) < OV_DRAG_SLOP * H) return;
    g_drag.moved = 1;
    float b[4]; ov_box(m, W, H, b);
    float px = ov_drag_pos(x + g_drag.gx, b[2], W, 0), py = ov_drag_pos(y + g_drag.gy, b[3], H, 0); int l, i = ov_index(m, &l);
    cust_place(0, l, i, px / W, py / H); atomic_fetch_add(&g_cust_ver, 1);
}

// ---- controllers attached: InputDevice's list, read once a second through JNI (a code-less NativeActivity has no InputManager listener). A device counts
// when it is a gamepad or a joystick and not virtual (the tablet's own keys, touch screen and pen are neither), and once it has sent input: Xiaomi phones
// keep a system device "uinput-xiaomi" attached for good that says it is a gamepad (issues #22, #210). The count controls vibration routing.
// Read the rotated log once on a background thread. ExecuteProgram switches
// processes, so the latest package exit alone need not belong to this log.
static char g_log_dir[512];
static void previous_exit_log(JNIEnv *env) {
    char path[720], line[128];
    snprintf(path, sizeof path, "%s/log.prev.txt", g_log_dir);
    FILE *fp = fopen(path, "r");
    if (!fp) return;
    int pid = 0;
    long long started = 0;
    int parsed = fgets(line, sizeof line, fp) &&
        sscanf(line, "[dm] [session] pid=%d started_ms=%lld", &pid, &started) == 2;
    fclose(fp);
    if (!parsed || pid <= 0 || started <= 0 || !g_act || !g_act->clazz) return;
    jclass cls = (*env)->GetObjectClass(env, g_act->clazz);
    if (jx(env) || !cls) return;
    jmethodID method = (*env)->GetMethodID(env, cls, "previousGameExit", "(IJ)Ljava/lang/String;");
    if (!jx(env) && method) {
        jstring info = (*env)->CallObjectMethod(env, g_act->clazz, method, (jint)pid, (jlong)started);
        if (!jx(env) && info) {
            const char *text = (*env)->GetStringUTFChars(env, info, NULL);
            if (text) {
                LOG("[previous-exit] pid=%d %s", pid, text);
                (*env)->ReleaseStringUTFChars(env, info, text);
            }
            jx(env);
            (*env)->DeleteLocalRef(env, info);
        }
    }
    (*env)->DeleteLocalRef(env, cls);
}

// When the last used controller goes, the overlay can return and vibration returns to the phone ----
static void *pad_watch(void *a) {
    JavaVM *vm = a; JNIEnv *E; pthread_setname_np(pthread_self(), "padwatch");
    setpriority(PRIO_PROCESS, 0, 10);
    extern __attribute__((weak)) void dm_perf_guest_thread(void);
    if (dm_perf_guest_thread) dm_perf_guest_thread();
    if ((*vm)->AttachCurrentThread(vm, &E, NULL) != JNI_OK) { LOG("[RED] [input] cannot attach to the Java VM: attached controllers are not watched"); return NULL; }
    previous_exit_log(E);
    jclass cID = (*E)->FindClass(E, "android/view/InputDevice");
    jmethodID mIds = cID ? (*E)->GetStaticMethodID(E, cID, "getDeviceIds", "()[I") : NULL, mGet = cID ? (*E)->GetStaticMethodID(E, cID, "getDevice", "(I)Landroid/view/InputDevice;") : NULL;
    jmethodID mSrc = cID ? (*E)->GetMethodID(E, cID, "getSources", "()I") : NULL, mVirt = cID ? (*E)->GetMethodID(E, cID, "isVirtual", "()Z") : NULL;
    jmethodID mName = cID ? (*E)->GetMethodID(E, cID, "getName", "()Ljava/lang/String;") : NULL;
    jmethodID mDesc = cID ? (*E)->GetMethodID(E, cID, "getDescriptor", "()Ljava/lang/String;") : NULL; jx(E);   // optional: the name stands in without it
    jmethodID mVen = cID ? (*E)->GetMethodID(E, cID, "getVendorId", "()I") : NULL, mProd = cID ? (*E)->GetMethodID(E, cID, "getProductId", "()I") : NULL;
    if (jx(E) || !mIds || !mGet || !mSrc || !mVirt || !mName || !mVen || !mProd) { LOG("[RED] [input] InputDevice methods missing: attached controllers are not watched"); return NULL; }
    int prev[16], used[16], np = 0;
    int prev_raw[64], prev_raw_n = -1, prev_in = -2, last_nu = 0;
    for (;;) {
        if (atomic_load(&g_bg)) { sleep(2); continue; }
        int ids[16], on[16], n = 0, nu = 0, in = atomic_load(&g_pad_in);
        jintArray arr = (*E)->CallStaticObjectMethod(E, cID, mIds);
        if (!jx(E) && arr) {
            jsize len = (*E)->GetArrayLength(E, arr); jint *v = (*E)->GetIntArrayElements(E, arr, NULL);
            if (v && len >= 0 && len <= 64 && (int)len == prev_raw_n && in == prev_in &&
                (len == 0 || !memcmp(v, prev_raw, (size_t)len * sizeof(jint)))) {
                (*E)->ReleaseIntArrayElements(E, arr, v, JNI_ABORT);
                (*E)->DeleteLocalRef(E, arr);
                sleep(last_nu ? 1 : 2);
                continue;
            }
            if (v && len >= 0 && len <= 64) {
                if (len) memcpy(prev_raw, v, (size_t)len * sizeof(jint));
                prev_raw_n = (int)len;
                prev_in = in;
            } else {
                prev_raw_n = -1;
            }
            for (jsize i = 0; v && i < len && n < 16; i++) {
                jobject d = (*E)->CallStaticObjectMethod(E, cID, mGet, v[i]); if (jx(E) || !d) continue;
                jint src = (*E)->CallIntMethod(E, d, mSrc); jboolean virt = (*E)->CallBooleanMethod(E, d, mVirt);
                if (!jx(E) && !virt && ((src & AINPUT_SOURCE_GAMEPAD) == AINPUT_SOURCE_GAMEPAD || (src & AINPUT_SOURCE_JOYSTICK) == AINPUT_SOURCE_JOYSTICK)) {
                    int known = 0, was = 0; for (int k = 0; k < np; k++) if (prev[k] == v[i]) { known = 1; was = used[k]; }
                    ids[n] = v[i]; on[n] = was || v[i] == in; nu += on[n];
                    if (!known) {
                        jstring s = (*E)->CallObjectMethod(E, d, mName); const char *nm = !jx(E) && s ? (*E)->GetStringUTFChars(E, s, NULL) : NULL;
                        jint ven = (*E)->CallIntMethod(E, d, mVen), prod = (*E)->CallIntMethod(E, d, mProd); jx(E);
                        LOG("[input] controller attached: %s (device %d, sources 0x%x, %04x:%04x)", nm ? nm : "?", v[i], src, ven, prod);
                        jstring ds = mDesc ? (*E)->CallObjectMethod(E, d, mDesc) : NULL; const char *dk = !jx(E) && ds ? (*E)->GetStringUTFChars(E, ds, NULL) : NULL;
                        pad_learn(v[i], dk && *dk ? dk : nm ? nm : "", pad_detect_style((int)ven, nm ? nm : ""));
                        if (dk) (*E)->ReleaseStringUTFChars(E, ds, dk);
                        if (ds) (*E)->DeleteLocalRef(E, ds);
                        if (nm) (*E)->ReleaseStringUTFChars(E, s, nm);
                        if (s) (*E)->DeleteLocalRef(E, s);
                    }
                    if (on[n] && !was) LOG("[input] controller in use (device %d)", v[i]);
                    n++;
                }
                (*E)->DeleteLocalRef(E, d);
            }
            if (v) (*E)->ReleaseIntArrayElements(E, arr, v, JNI_ABORT);
            (*E)->DeleteLocalRef(E, arr);
        } else {
            prev_raw_n = -1;
        }
        for (int k = 0; k < np; k++) { int still = 0; for (int i = 0; i < n; i++) still |= ids[i] == prev[k]; if (!still) { LOG("[input] controller detached (device %d)", prev[k]); pad_gone(prev[k]); } }
        if (atomic_exchange(&g_pads, nu) && !nu) {   // the last one went: the device's motor for rumble
            atomic_store(&g_overlay, 1); dm_haptics_android_device(-1); dm_overlay_redraw();
            LOG("[input] no controller in use: vibration returns to the phone");
        }
        memcpy(prev, ids, sizeof ids); memcpy(used, on, sizeof on); np = n;
        last_nu = nu;
        sleep(nu ? 1 : 2);
    }
    return NULL;
}

// ---- temperatures for the frame rate counter (gfx_vk_present.c ov_fps): read every 2 s while the counter is shown ----
// Battery: the sticky ACTION_BATTERY_CHANGED intent's "temperature" (tenths of a degree), which any app may read. Chip: the hottest of the kernel's
// thermal zones whose type starts with "cpu" or "gpu" and whose temp file the app may read (SELinux keeps them from apps on some phones: then none).
static _Atomic int g_temp_soc = -1000, g_temp_bat = -1000, g_temp_status = -1;   // whole degrees C (-1000 = unknown), AThermalStatus (-1 = unknown)
static _Atomic int64_t g_temp_want;                           // when the counter last asked (CLOCK_MONOTONIC ns)
void dm_android_temps(int *soc, int *bat) { atomic_store(&g_temp_want, mono_ns()); *soc = atomic_load(&g_temp_soc); *bat = atomic_load(&g_temp_bat); }
int dm_android_thermal_status(void) { atomic_store(&g_temp_want, mono_ns()); return atomic_load(&g_temp_status); }
static int zone_is_soc(const char *t) {
    char lt[48]; size_t i = 0;
    for (; t[i] && i + 1 < sizeof lt; i++) { char c = t[i]; lt[i] = (c >= 'A' && c <= 'Z') ? (char)(c + 'a' - 'A') : c; }
    lt[i] = 0;
    lt[strcspn(lt, "\r\n")] = 0;
    // Qualcomm/Oplus exposes "socd" as thermal HAL type 8 (battery
    // discharge/state-of-charge metric), not a chip-temperature sensor.
    // Its name matches "soc" but its percentage must never be shown or
    // consumed by CPU/GPU thermal policies as degrees Celsius.
    if (!strcmp(lt, "socd")) return 0;
    if (strstr(lt, "trip")) return 0;
    if (!strncmp(lt, "cpu", 3) || !strncmp(lt, "gpu", 3)) return 1;
    if (strstr(lt, "bat") || strstr(lt, "chg") || strstr(lt, "usb") || strstr(lt, "wifi") ||
        strstr(lt, "modem") || strstr(lt, "flash") || strstr(lt, "pmic")) return 0;
    return strstr(lt, "cpu") || strstr(lt, "gpu") || strstr(lt, "soc") || strstr(lt, "mtktscpu") ||
           strstr(lt, "tsens") || strstr(lt, "g3d") || strstr(lt, "big") || strstr(lt, "little") ||
           strstr(lt, "cluster") || strstr(lt, "ap_ntc") != NULL;
}
static void *temp_watch(void *a) {
    JavaVM *vm = a; JNIEnv *E = NULL; pthread_setname_np(pthread_self(), "tempwatch");
    setpriority(PRIO_PROCESS, 0, 10);
    extern __attribute__((weak)) void dm_perf_guest_thread(void);
    if (dm_perf_guest_thread) dm_perf_guest_thread();
    char zones[64][64], sub_zones[64][64]; int nz = 0, nsub = 0;
    for (int i = 0; i < 200 && nz < 64; i++) {   // the chip's zones the app can read
        char p[96], t[48] = {0}; snprintf(p, sizeof p, "/sys/class/thermal/thermal_zone%d/type", i); FILE *f = fopen(p, "r"); if (!f) { if (errno == ENOENT) break; continue; }
        if (!fgets(t, sizeof t, f)) t[0] = 0; fclose(f);
        if (!zone_is_soc(t)) continue;
        snprintf(p, sizeof p, "/sys/class/thermal/thermal_zone%d/mode", i); f = fopen(p, "r");
        if (f) { char m[16] = {0}; if (!fgets(m, sizeof m, f)) m[0] = 0; fclose(f); if (!strncmp(m, "disabled", 8)) continue; }   // a zone the kernel does not poll
        snprintf(p, sizeof p, "/sys/class/thermal/thermal_zone%d/temp", i); f = fopen(p, "r"); if (!f) continue; long v; int ok = fscanf(f, "%ld", &v) == 1; fclose(f);
        if (ok) {
            snprintf(zones[nz++], sizeof zones[0], "%s", p);
            if ((strstr(t, "cpuss") || strstr(t, "gpuss")) && nsub < 64) snprintf(sub_zones[nsub++], sizeof sub_zones[0], "%s", p);
        }
    }
    if (nsub > 0) { memcpy(zones, sub_zones, (size_t)nsub * sizeof zones[0]); nz = nsub; }
    typedef struct AThermalManager AThermalManager;
    AThermalManager *tm = NULL;
    void (*fn_rel)(AThermalManager *) = NULL;
    int32_t (*fn_get_status)(AThermalManager *) = NULL;
    void *lib_a = dlopen("libandroid.so", RTLD_NOW);
    if (lib_a) {
        AThermalManager *(*fn_acq)(void) = (AThermalManager *(*)(void))dlsym(lib_a, "AThermal_acquireManager");
        fn_rel = (void (*)(AThermalManager *))dlsym(lib_a, "AThermal_releaseManager");
        fn_get_status = (int32_t (*)(AThermalManager *))dlsym(lib_a, "AThermal_getCurrentThermalStatus");
        if (fn_acq && fn_get_status) tm = fn_acq();
        if (!tm && !fn_get_status) dlclose(lib_a);
    }
    jobject filter = NULL; jstring k_temp = NULL; jmethodID mReg = NULL, mInt = NULL;
    if ((*vm)->AttachCurrentThread(vm, &E, NULL) == JNI_OK) {
        jclass cF = (*E)->FindClass(E, "android/content/IntentFilter"); jmethodID mF = cF ? (*E)->GetMethodID(E, cF, "<init>", "(Ljava/lang/String;)V") : NULL;
        jstring act = (*E)->NewStringUTF(E, "android.intent.action.BATTERY_CHANGED");
        jobject fl = mF && act ? (*E)->NewObject(E, cF, mF, act) : NULL; if (!jx(E) && fl) filter = (*E)->NewGlobalRef(E, fl);
        jstring kt = (*E)->NewStringUTF(E, "temperature");
        if (!jx(E) && kt) k_temp = (*E)->NewGlobalRef(E, kt);
        if (kt) (*E)->DeleteLocalRef(E, kt);
        jclass cA = (*E)->GetObjectClass(E, g_act->clazz);
        mReg = cA ? (*E)->GetMethodID(E, cA, "registerReceiver", "(Landroid/content/BroadcastReceiver;Landroid/content/IntentFilter;)Landroid/content/Intent;") : NULL;
        jclass cI = (*E)->FindClass(E, "android/content/Intent"); mInt = cI ? (*E)->GetMethodID(E, cI, "getIntExtra", "(Ljava/lang/String;I)I") : NULL;
        if (jx(E)) mReg = NULL;
    }
    LOG("[perf] temperatures for the counter: %d chip zones readable, battery %s, AThermal %s", nz,
        filter && k_temp && mReg && mInt ? "from the battery intent" : "not readable", (tm && fn_get_status) ? "available" : "unavailable");
    if (!nz && !(filter && k_temp && mReg && mInt) && !(tm && fn_get_status)) { if (tm && fn_rel) fn_rel(tm); return NULL; }
    for (;;) {
        struct timespec d = {2, 0}; nanosleep(&d, NULL);
        if (atomic_load(&g_bg) || mono_ns() - atomic_load(&g_temp_want) > 5000000000ll) continue;   // the counter is off or backgrounded
        long hi = -1000000;
        for (int i = 0; i < nz; i++) { FILE *f = fopen(zones[i], "r"); long v; if (f) { if (fscanf(f, "%ld", &v) == 1) { if (v > 1000) v /= 1000; if (v > hi && v < 200) hi = v; } fclose(f); } }   // millidegrees on most kernels
        if (nz) atomic_store(&g_temp_soc, hi > -1000000 ? (int)hi : -1000);
        if (tm && fn_get_status) atomic_store(&g_temp_status, (int)fn_get_status(tm));
        if (filter && k_temp && mReg && mInt) {
            jobject in = (*E)->CallObjectMethod(E, g_act->clazz, mReg, NULL, filter);
            jint t = in && !jx(E) ? (*E)->CallIntMethod(E, in, mInt, k_temp, -10000) : -10000; if (jx(E)) t = -10000;
            atomic_store(&g_temp_bat, t > -10000 ? (t + 5) / 10 : -1000);
            if (in) (*E)->DeleteLocalRef(E, in);
        }
    }
    if (tm && fn_rel) fn_rel(tm);
    return NULL;
}

static long tp_read_long(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    long v = -1;
    if (fscanf(f, "%ld", &v) != 1) v = -1;
    fclose(f);
    return v;
}

static void *therm_prof_thread(void *a) {
    JavaVM *vm = a; JNIEnv *E = NULL;
    pthread_setname_np(pthread_self(), "thermprof");
    setpriority(PRIO_PROCESS, 0, 10);
    extern __attribute__((weak)) void dm_perf_guest_thread(void);
    if (dm_perf_guest_thread) dm_perf_guest_thread();
    extern __attribute__((weak)) uint64_t vk_present_frames(void);
    extern __attribute__((weak)) double mtl_gpu_ms_recent(void);
    int dm_program_index(void);

    long ncpus = sysconf(_SC_NPROCESSORS_CONF);
    if (ncpus < 1) ncpus = 1; else if (ncpus > 16) ncpus = 16;
    long cpu_max[16] = {0}, hi_mhz = 0, lo_mhz = 0;
    for (long c = 0; c < ncpus; c++) {
        char p[96]; snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%ld/cpufreq/cpuinfo_max_freq", c);
        long khz = tp_read_long(p);
        cpu_max[c] = khz > 0 ? khz / 1000 : 0;
        if (cpu_max[c] > hi_mhz) hi_mhz = cpu_max[c];
        if (cpu_max[c] > 0 && (!lo_mhz || cpu_max[c] < lo_mhz)) lo_mhz = cpu_max[c];
    }

    jobject bm = NULL, filt = NULL; jstring k_volt = NULL;
    jmethodID mProp = NULL, mReg = NULL, mInt = NULL;
    if (vm && (*vm)->AttachCurrentThread(vm, &E, NULL) == JNI_OK && E && g_act && g_act->clazz) {
        jclass cA = (*E)->GetObjectClass(E, g_act->clazz);
        jmethodID mSvc = cA ? (*E)->GetMethodID(E, cA, "getSystemService", "(Ljava/lang/String;)Ljava/lang/Object;") : NULL;
        jstring sBm = mSvc ? (*E)->NewStringUTF(E, "batterymanager") : NULL;
        jobject obm = sBm ? (*E)->CallObjectMethod(E, g_act->clazz, mSvc, sBm) : NULL;
        if (!jx(E) && obm) {
            jclass cBm = (*E)->GetObjectClass(E, obm);
            mProp = cBm ? (*E)->GetMethodID(E, cBm, "getIntProperty", "(I)I") : NULL;
            if (!jx(E) && mProp) bm = (*E)->NewGlobalRef(E, obm);
            if (cBm) (*E)->DeleteLocalRef(E, cBm);
        }
        if (obm) (*E)->DeleteLocalRef(E, obm);
        if (sBm) (*E)->DeleteLocalRef(E, sBm);

        jclass cF = (*E)->FindClass(E, "android/content/IntentFilter");
        jmethodID mF = cF ? (*E)->GetMethodID(E, cF, "<init>", "(Ljava/lang/String;)V") : NULL;
        jstring sAct = (*E)->NewStringUTF(E, "android.intent.action.BATTERY_CHANGED");
        jobject fl = (mF && sAct) ? (*E)->NewObject(E, cF, mF, sAct) : NULL;
        if (!jx(E) && fl) filt = (*E)->NewGlobalRef(E, fl);
        jstring kv = (*E)->NewStringUTF(E, "voltage");
        if (!jx(E) && kv) k_volt = (*E)->NewGlobalRef(E, kv);
        mReg = cA ? (*E)->GetMethodID(E, cA, "registerReceiver", "(Landroid/content/BroadcastReceiver;Landroid/content/IntentFilter;)Landroid/content/Intent;") : NULL;
        jclass cI = (*E)->FindClass(E, "android/content/Intent");
        mInt = cI ? (*E)->GetMethodID(E, cI, "getIntExtra", "(Ljava/lang/String;I)I") : NULL;
        if (jx(E)) mReg = NULL;
        if (kv) (*E)->DeleteLocalRef(E, kv);
        if (fl) (*E)->DeleteLocalRef(E, fl);
        if (sAct) (*E)->DeleteLocalRef(E, sAct);
        if (cF) (*E)->DeleteLocalRef(E, cF);
        if (cI) (*E)->DeleteLocalRef(E, cI);
        if (cA) (*E)->DeleteLocalRef(E, cA);
    }

    char tsv_path[700]; snprintf(tsv_path, sizeof tsv_path, "%s/therm_prof.tsv", g_root);
    FILE *tsv = fopen(tsv_path, "a");
    if (tsv) {
        if (ftell(tsv) == 0)
            fprintf(tsv, "sec\tprog\tqual\tres\tscale\tfps\tgpu_ms\tsoc_c\tbat_c\tts\tbat_mv\tbat_ma\tbat_mw\tcpu_cur_mhz\tgpu_mhz\tgpu_busy\ttot_cpu_pct\tprime_cpu_pct\ttop_threads\n");
        fflush(tsv);
    }

    struct tp_thr { int tid, cpu; char name[20]; uint64_t ut, st; };
    struct tp_row { char name[20]; int cpu; double tot_pct, sys_pct; };
    struct tp_thr *prev = calloc(256, sizeof *prev), *cur = calloc(256, sizeof *cur);
    struct tp_row *rows = calloc(256, sizeof *rows);
    int nprev = 0;
    uint64_t t_boot = (uint64_t)mono_ns(), t_prev = t_boot;
    uint64_t f_prev = vk_present_frames ? vk_present_frames() : 0;
    long clk_tck = sysconf(_SC_CLK_TCK); if (clk_tck <= 0) clk_tck = 100;

    for (;;) {
        sleep(5);
        if (atomic_load(&g_bg)) {
            t_prev = (uint64_t)mono_ns();
            if (vk_present_frames) f_prev = vk_present_frames();
            continue;
        }
        uint64_t now = (uint64_t)mono_ns();
        double dt = (double)(now - t_prev) / 1e9;
        if (dt < 0.2) dt = 5.0;
        t_prev = now;
        long sec = (long)((now - t_boot) / 1000000000ull);

        uint64_t f_now = vk_present_frames ? vk_present_frames() : 0;
        double fps = vk_present_frames ? (double)(f_now - f_prev) / dt : 0.0;
        f_prev = f_now;
        double gpu_ms = mtl_gpu_ms_recent ? mtl_gpu_ms_recent() : -1.0;

        int soc = -1000, bat = -1000;
        dm_android_temps(&soc, &bat);
        int ts = dm_android_thermal_status();

        long bat_mv = -1, bat_ma = 0, bat_mw = 0;
        if (E && bm && mProp) {
            jint c_raw = (*E)->CallIntMethod(E, bm, mProp, 2);   // BATTERY_PROPERTY_CURRENT_NOW
            if (!jx(E) && c_raw != INT_MIN && c_raw != 0) bat_ma = (labs((long)c_raw) > 20000) ? ((long)c_raw / 1000) : (long)c_raw;
        }
        if (E && filt && k_volt && mReg && mInt) {
            jobject in = (*E)->CallObjectMethod(E, g_act->clazz, mReg, NULL, filt);
            if (!jx(E) && in) {
                jint v = (*E)->CallIntMethod(E, in, mInt, k_volt, -1);
                if (!jx(E) && v > 0) bat_mv = (long)v;
            } else jx(E);
            if (in) (*E)->DeleteLocalRef(E, in);
        }
        if (bat_ma == 0) {
            long rc = tp_read_long("/sys/class/power_supply/battery/current_now");
            if (rc != -1) bat_ma = (labs(rc) > 20000) ? (rc / 1000) : rc;
        }
        if (bat_mv <= 0) {
            long rv = tp_read_long("/sys/class/power_supply/battery/voltage_now");
            if (rv > 0) bat_mv = rv > 20000 ? rv / 1000 : rv;
        }
        if (bat_mv > 0 && bat_ma != 0) bat_mw = bat_mv * labs(bat_ma) / 1000;

        char cpu_str[192] = ""; size_t co = 0;
        for (long c = 0; c < ncpus; c++) {
            char p[96]; snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%ld/cpufreq/scaling_cur_freq", c);
            long khz = tp_read_long(p);
            co += (size_t)snprintf(cpu_str + co, sizeof cpu_str - co, "%s%ld", c ? "," : "", khz > 0 ? khz / 1000 : -1);
            if (co + 8 >= sizeof cpu_str) break;
        }
        long gpu_hz = tp_read_long("/sys/class/kgsl/kgsl-3d0/gpuclk");
        long gpu_mhz = gpu_hz > 0 ? gpu_hz / 1000000 : -1;
        int gpu_busy = -1;
        { FILE *gf = fopen("/sys/class/kgsl/kgsl-3d0/gpubusy", "r"); long gb = 0, gt = 0;
          if (gf) { if (fscanf(gf, "%ld %ld", &gb, &gt) == 2 && gt > 0) gpu_busy = (int)(gb * 100 / gt); fclose(gf); } }

        int ncur = 0, nrows = 0;
        double tot_cpu = 0.0, prime_cpu = 0.0;
        DIR *d = opendir("/proc/self/task");
        if (d && prev && cur && rows) {
            struct dirent *de;
            while ((de = readdir(d)) && ncur < 256) {
                int tid = atoi(de->d_name);
                if (tid <= 0) continue;
                char sp[64], sb[512]; snprintf(sp, sizeof sp, "/proc/self/task/%d/stat", tid);
                FILE *sf = fopen(sp, "r"); if (!sf) continue;
                size_t nr = fread(sb, 1, sizeof sb - 1, sf); fclose(sf); sb[nr] = 0;
                char *lp = strchr(sb, '('), *rp = strrchr(sb, ')');
                if (!lp || !rp || rp <= lp) continue;
                struct tp_thr *t = &cur[ncur];
                memset(t, 0, sizeof *t); t->tid = tid; t->cpu = -1;
                size_t nl = (size_t)(rp - lp - 1); if (nl >= sizeof t->name) nl = sizeof t->name - 1;
                memcpy(t->name, lp + 1, nl); t->name[nl] = 0;
                char *tok = rp + 2; int fld = 3;
                while (tok && *tok && fld <= 39) {
                    char *sp2 = strchr(tok, ' ');
                    if (sp2) *sp2 = 0;
                    if (fld == 14) t->ut = strtoull(tok, NULL, 10);
                    else if (fld == 15) t->st = strtoull(tok, NULL, 10);
                    else if (fld == 39) { t->cpu = atoi(tok); break; }
                    if (!sp2) break;
                    tok = sp2 + 1; fld++;
                }
                for (int j = 0; j < nprev; j++) {
                    if (prev[j].tid != tid) continue;
                    uint64_t du = t->ut >= prev[j].ut ? t->ut - prev[j].ut : 0;
                    uint64_t ds = t->st >= prev[j].st ? t->st - prev[j].st : 0;
                    double tp = 100.0 * (double)(du + ds) / (dt * (double)clk_tck);
                    double spct = 100.0 * (double)ds / (dt * (double)clk_tck);
                    tot_cpu += tp;
                    if (t->cpu >= 0 && t->cpu < ncpus && hi_mhz > lo_mhz && cpu_max[t->cpu] == hi_mhz) prime_cpu += tp;
                    if (tp >= 0.5 && nrows < 256) {
                        struct tp_row *r = &rows[nrows++];
                        memcpy(r->name, t->name, sizeof r->name);
                        r->cpu = t->cpu; r->tot_pct = tp; r->sys_pct = spct;
                    }
                    break;
                }
                ncur++;
            }
            closedir(d);
            memcpy(prev, cur, (size_t)ncur * sizeof *prev);
            nprev = ncur;
        } else if (d) closedir(d);

        for (int i = 0; i < nrows && i < 8; i++)
            for (int j = i + 1; j < nrows; j++)
                if (rows[j].tot_pct > rows[i].tot_pct) { struct tp_row tmp = rows[i]; rows[i] = rows[j]; rows[j] = tmp; }
        char top_str[384] = ""; size_t to = 0;
        for (int i = 0; i < nrows && i < 8; i++) {
            to += (size_t)snprintf(top_str + to, sizeof top_str - to, "%s%s:%.1f%%(s%.0f%%,c%d)",
                i ? " " : "", rows[i].name, rows[i].tot_pct, rows[i].sys_pct, rows[i].cpu);
            if (to + 40 >= sizeof top_str) break;
        }

        int ri = atomic_load(&g_set_resolution); if (ri < 0 || ri >= 6) ri = 0;
        int si = atomic_load(&g_set_render_scale); if (si < 0 || si >= 3) si = 2;
        int qi = atomic_load(&g_set_quality);
        int pi = dm_program_index();
        LOG("[therm-prof] t=%lds p=%d Q=%d %dp@%s fps=%.1f gpu=%.2fms soc=%dC bat=%dC ts=%d pwr=%ldmW(%ldmA@%ldmV) cpuMHz=[%s] gpuMHz=%ld busy=%d%% cpuTot=%.0f%% prime=%.0f%% top=[%s]",
            sec, pi, qi, GAME_RENDER_HEIGHTS[ri], RENDER_SCALE_VALUES[si], fps, gpu_ms, soc, bat, ts,
            bat_mw, bat_ma, bat_mv, cpu_str, gpu_mhz, gpu_busy, tot_cpu, prime_cpu, top_str);
        if (tsv) {
            fprintf(tsv, "%ld\t%d\t%d\t%dp\t%s\t%.1f\t%.2f\t%d\t%d\t%d\t%ld\t%ld\t%ld\t%s\t%ld\t%d\t%.1f\t%.1f\t%s\n",
                sec, pi, qi, GAME_RENDER_HEIGHTS[ri], RENDER_SCALE_VALUES[si], fps, gpu_ms, soc, bat, ts,
                bat_mv, bat_ma, bat_mw, cpu_str, gpu_mhz, gpu_busy, tot_cpu, prime_cpu, top_str);
            fflush(tsv);
        }
    }
    free(prev); free(cur); free(rows);
    if (tsv) fclose(tsv);
    return NULL;
}

// ---- the pause menu: the game is held while it is open; touches and a controller's keys go to it. Two tabs (overlay_layout.h OVM_TAB_ITEMS): the gamepad's
// settings (shown, opacity, the layout editor, rumble, a controller's face buttons) and the game's (the frame rate counter, the mode, exporting and importing the save);
// Resume under them ----
static _Atomic int g_menu_hi = -1, g_menu_tab;   // the highlighted row (a controller's selection, or the row a finger is on), -1 none; the open tab
static int g_menu_ptr = -1, g_menu_row = -2;   // the pointer pressing in the menu, and the row it went down on (-3 the menu button)
static _Atomic int g_tx_ver;   // the text entry's edit count: the panel is drawn again when it changes
static _Atomic int g_ed_st;    // the layout editor's state for dm_menu_state (overlay_layout.h OVE_ST)
static _Atomic int g_sp_on, g_sp_hi = -1, g_sp_ver;   // the save picker (below): open, its highlighted row, its edit count
static _Atomic int g_sv_st, g_sv_n;                   // Export save: its outcome (overlay_layout.h OVX_*), the exports made
int dm_menu_state(void) {
    if (atomic_load(&g_tx_on)) return OVT_ST | (atomic_load(&g_tx_ver) & 0xffff);   // the text entry's panel (gfx_vk_present.c ov_text_panel)
    if (!atomic_load(&g_menu)) return -1;
    if (atomic_load(&g_edit)) return OVE_ST | atomic_load(&g_ed_st);
    if (atomic_load(&g_sp_on)) return OVS_ST | (atomic_load(&g_sp_hi) + 1) << 4 | (atomic_load(&g_sp_ver) & 255) << 20;
    int tab = atomic_load(&g_menu_tab);
    return atomic_load(&g_set_overlay) | atomic_load(&g_set_rumble) << 1 | (dm_opmode() != 0) << 2 | atomic_load(&g_set_fps) << 3 | (atomic_load(&g_menu_hi) + 1) << 4 |
           (tab & 1) << 8 | (tab & 2) << 18 | atomic_load(&g_target_fps) << 29 | (tab == 2 ? ((atomic_load(&g_set_fsr) & 3) << OVM_FSR_SHIFT) | ((atomic_load(&g_set_quality) & 3) << OVM_QUALITY_SHIFT) | ((atomic_load(&g_drv_ver) & 7) << 13) : tab == 3 ? ((atomic_load(&g_vis_ver) & 127) << 9) : atomic_load(&g_set_opacity) << 9) | (tab == 2 ? ((atomic_load(&g_set_render_scale) & 3) << 20 | (atomic_load(&g_set_driver) & 1) << 22 | (atomic_load(&g_set_resolution) & 7) << OVM_RESOLUTION_SHIFT | (atomic_load(&g_adrenotools_present) || atomic_load(&g_turnip_allowed)) << 27 | (atomic_load(&g_graphics_diagnostics) & 1) << OVM_DIAGNOSTICS_BIT) : tab == 1 ? (atomic_load(&g_sv_st) << 20 | (atomic_load(&g_sv_n) & 15) << 24) : 0) | (tab == 0 ? (atomic_load(&g_set_scheme) & 3) << 26 : 0) | pad_labels() << 28;
}
int dm_overlay_fps(void) { return atomic_load(&g_set_fps) && !atomic_load(&g_menu); }   // gfx_vk_present.c draws the counter (not while the menu holds the game)
static void menu_open(int hi) {
    if (!atomic_load(&g_running) || atomic_exchange(&g_menu, 1)) return;
    atomic_store(&g_menu_hi, hi); g_menu_ptr = -1;
    if (atomic_load(&g_sv_st) != OVX_BUSY) atomic_store(&g_sv_st, OVX_IDLE);   // the last export's note goes (one still copying stays)
    dm_input_set(0, 0, 0, 0, 0); dm_touch_set(NULL, 0); atomic_store(&g_touch_btn, 0);   // nothing stays pressed in the game
    for (int i = 0; i < 16; i++) atomic_store(&g_press_t[i], 0);
    for (int s = 0; s < 2; s++) { atomic_store(&g_stick_t[s], 0); for (int a = 0; a < 2; a++) atomic_store(&g_knob[s][a], 0); }
    if (g_pad_used) { pthread_mutex_lock(&g_slot_mu); for (int p = 0; p < DM_PLAYERS; p++) { g_btn[p] = 0; memset(g_ax[p], 0, sizeof g_ax[p]); pad_publish(p); } pthread_mutex_unlock(&g_slot_mu); }
    for (int i = 0; i < 32; i++) g_ptr_ctl[i] = 0;
    dm_haptics_suspend(4, 1);   // (bits 1 and 2 are the iOS front end's reasons)
    hold_sync(); dm_overlay_redraw();
    LOG("[menu] opened: the game is paused");
}
static void ed_cancel(void); static void sp_back(void);
static void menu_close(void) {
    if (atomic_load(&g_edit)) { ed_cancel(); return; }   // the editor first: its changes are kept or thrown away before the game goes on
    if (atomic_load(&g_sp_on)) { sp_back(); return; }    // the save picker: back a step
    if (!atomic_exchange(&g_menu, 0)) return;
    g_menu_ptr = -1; atomic_store(&g_menu_t, 0);
    hold_sync(); dm_haptics_suspend(4, 0); dm_overlay_redraw();
    LOG("[menu] closed: the game goes on (gamepad %s, opacity %d%%, rumble %s, face buttons %s, frame rate %s, %s)", atomic_load(&g_set_overlay) ? "on" : "off", atomic_load(&g_set_opacity),
        atomic_load(&g_set_rumble) ? "on" : "off", pad_labels() ? "Xbox" : "Nintendo", atomic_load(&g_set_fps) ? "shown" : "hidden", dm_opmode() ? "docked" : "handheld");
}
static void menu_opacity(int v) {   // the slider: a new value is drawn at once and saved when the finger lifts (menu_touch) or with each controller step
    v = v < OV_OPACITY_MIN ? OV_OPACITY_MIN : v > OV_OPACITY_MAX ? OV_OPACITY_MAX : v;
    if (atomic_exchange(&g_set_opacity, v) != v) { dm_haptics_android_tap(); dm_overlay_redraw(); }
}
static void menu_tab(int t) { t = (t % OVM_TABS + OVM_TABS) % OVM_TABS; if (atomic_exchange(&g_menu_tab, t) != t) dm_haptics_android_tap(); dm_overlay_redraw(); }
static void ed_open(void); static void sp_open(void); static void dp_open(void); static void save_export(void);
static void menu_audio(void) {
    if (!g_act || !g_act->vm || !g_act->clazz || !g_audio_menu_method) return;
    JNIEnv *e = NULL; int attached = 0;
    if ((*g_act->vm)->GetEnv(g_act->vm, (void **)&e, JNI_VERSION_1_6) != JNI_OK) {
        if ((*g_act->vm)->AttachCurrentThread(g_act->vm, &e, NULL) != JNI_OK) return;
        attached = 1;
    }
    (*e)->CallVoidMethod(e, g_act->clazz, g_audio_menu_method);
    if ((*e)->ExceptionCheck(e)) { (*e)->ExceptionClear(e); LOG("[menu] audio selection is unavailable"); }
    if (attached) (*g_act->vm)->DetachCurrentThread(g_act->vm);
}
static void front_sync_display_hz(void) {
    extern int vk_fg_get_mode(void);
    int t = atomic_load(&g_target_fps);
    int base_hz = (t == 1) ? 30 : (t == 2) ? 60 : (t == 3) ? 120 : 0;
    int fg_mode = vk_fg_get_mode();
    int mult = fg_mode >= 2 ? 3 : fg_mode == 1 ? 2 : 1;
    int eff_hz = base_hz > 0 ? base_hz * mult : (mult > 1 ? (mult == 3 ? 120 : 60) : 0);
    if (eff_hz > 120) eff_hz = 120;
    atomic_store(&g_want_display_hz, eff_hz);
    if (eff_hz > 0) {
        char buf[16]; snprintf(buf, sizeof buf, "%d", eff_hz);
        setenv("DM_PRESENT_HZ", buf, 1);
        dm_perf_window(dm_front_window(), (double)eff_hz);
        front_apply_display_mode_ui(g_act, eff_hz);
        front_call_game_activity_fps(g_act, (float)eff_hz);
    } else {
        unsetenv("DM_PRESENT_HZ");
        dm_perf_window(dm_front_window(), 60.0);
        front_apply_display_mode_ui(g_act, 0);
        front_call_game_activity_fps(g_act, 60.0f);
    }
}
static void mp_open(void);
static void menu_do(int item) {
    if (item == OVM_OVERLAY) { atomic_store(&g_set_overlay, !atomic_load(&g_set_overlay)); atomic_store(&g_overlay, 1); settings_save(); }
    else if (item == OVM_RUMBLE) { int on = !atomic_load(&g_set_rumble); atomic_store(&g_set_rumble, on); dm_haptics_android_set(on); settings_save(); }
    else if (item == OVM_FPS) { atomic_store(&g_set_fps, !atomic_load(&g_set_fps)); settings_save(); }
    else if (item == OVM_FSR) { graphics_fsr_apply((atomic_load(&g_set_fsr) + 1) % 3); settings_save(); }
    else if (item == OVM_QUALITY) { graphics_quality_apply((atomic_load(&g_set_quality) + 1) % 3, 1); settings_save(); }
    else if (item == OVM_DIAGNOSTICS) { atomic_store(&g_graphics_diagnostics, (atomic_load(&g_graphics_diagnostics) + 1) % DIAG_MODE_COUNT); settings_save(); }
    else if (item == OVM_TARGET) {
        int t = (atomic_load(&g_target_fps) + 1) % 4;
        atomic_store(&g_target_fps, t);
        if (t > 0 && t < 4) {
            int hz = (t == 1) ? 30 : (t == 2) ? 60 : 120;
            atomic_store(&g_want_display_hz, hz);
            setenv("DM_PRESENT_INTERVAL", "display", 1);
            setenv("DM_PRESENT_HZ", t == 1 ? "30" : t == 2 ? "60" : "120", 1);
            setenv("DM_VK_WINDOW_GAME_RATE", "1", 1);
            setenv("DM_GAMEPATCH_FPS", t == 1 ? "30" : t == 2 ? "60" : "120", 1);
            // Do not install the host's 60 fps frame-step cap for 120: it would
            // negate the 120 fps engine patch while the UI still said 120.
            setenv("DM_FPS_TARGET", t == 1 ? "30" : t == 2 ? "60" : "0", 1);
            dm_game_fps_patch(hz);
            nvn_present_config(hz, 1);
            dm_perf_window(dm_front_window(), (double)hz);
            front_call_game_activity_fps(g_act, (float)(t == 3 ? 120 : 60));
            setenv("DM_FPS_CEILING", "0", 1);
            setenv("DM_ADAPTIVE_FPS", "0", 1);
            front_sync_display_hz();
        } else {
            atomic_store(&g_want_display_hz, 0);
            unsetenv("DM_PRESENT_HZ");
            unsetenv("DM_PRESENT_INTERVAL");
            unsetenv("DM_VK_WINDOW_GAME_RATE");
            unsetenv("DM_GAMEPATCH_FPS");
            unsetenv("DM_FPS_TARGET");
            unsetenv("DM_FPS_CEILING");
            unsetenv("DM_ADAPTIVE_FPS");
            dm_game_fps_patch(0);
            nvn_present_config(-1, 0);   // re-read the default host pacing on the next present
            front_sync_display_hz();
        }
        settings_save();
    }
    else if (item == OVM_SCALE) {
        int sc = (atomic_load(&g_set_render_scale) + 1) % 3;
        atomic_store(&g_set_render_scale, sc);
        settings_save();
        LOG("[graphics] 3D scale saved; restart required");
    }
    else if (item == OVM_DRIVER) {
        if (!atomic_load(&g_adrenotools_present)) LOG("[graphics] libadrenotools is unavailable in this APK; system driver remains selected");
        else { dm_haptics_android_tap(); dp_open(); return; }
    }
    else if (item == OVM_MODE) { static const int next_res[6] = {5, 2, 3, 4, 0, 1}; int cur = atomic_load(&g_set_resolution); atomic_store(&g_set_resolution, next_res[(cur >= 0 && cur < 6) ? cur : 0]); settings_save(); LOG("[graphics] resolution saved; restart required"); }
    else if (item == OVM_PAD) {
        int next = (pad_style() + 1) % 3;
        pad_apply_style(next, 1, "menu");
    }
    else if (item == OVM_SCHEME) { atomic_store(&g_set_scheme, (atomic_load(&g_set_scheme) + 1) % 3); settings_save(); }
    else if (item == OVM_TAB) { menu_tab(atomic_load(&g_menu_tab) + 1); return; }
    else if (item == OVM_EDIT) { dm_haptics_android_tap(); ed_open(); return; }
    else if (item == OVM_OPACITY) return;   // (the slider is dragged, or stepped with left and right)
    else if (item == OVM_EXPORT) { if (atomic_load(&g_sv_st) == OVX_BUSY) return; save_export(); }
    else if (item == OVM_IMPORT) { dm_haptics_android_tap(); sp_open(); return; }
    else if (item == OVM_AUDIO) { menu_audio(); }
    else if (item == OVM_UPDATE) { menu_call_activity_void(g_update_picker_method, "Update picker"); }
    else if (item == OVM_DLC) { menu_call_activity_void(g_dlc_picker_method, "DLC picker"); }
    else if (item == OVM_LSFG) { extern int vk_fg_get_mode(void); extern void vk_fg_set_mode(int); vk_fg_set_mode((vk_fg_get_mode() + 1) % 3); front_sync_display_hz(); settings_save(); }
    else if (item == OVM_LSFG_DLL) { menu_call_activity_void(g_lsfg_picker_method, "Lossless.dll picker"); }
    else if (item == OVM_MODS) { dm_haptics_android_tap(); mp_open(); return; }
    else if (item == OVM_V_SHADOWS) { int mod = dm_program_index() == 1 ? 4 : 5; atomic_store(&g_v_shadows, (atomic_load(&g_v_shadows) + 1) % mod); atomic_fetch_add(&g_vis_ver, 1); visual_settings_apply(1); settings_save(); }
    else if (item == OVM_V_CASC)    { atomic_store(&g_v_casc, (atomic_load(&g_v_casc) + 1) % 4); atomic_fetch_add(&g_vis_ver, 1); visual_settings_apply(1); settings_save(); }
    else if (item == OVM_V_BLOOM)   { int mod = dm_program_index() == 1 ? 3 : 4; atomic_store(&g_v_bloom, (atomic_load(&g_v_bloom) + 1) % mod); atomic_fetch_add(&g_vis_ver, 1); visual_settings_apply(1); settings_save(); }
    else if (item == OVM_V_REFL)    { int mod = dm_program_index() == 1 ? 3 : 5; atomic_store(&g_v_refl, (atomic_load(&g_v_refl) + 1) % mod); atomic_fetch_add(&g_vis_ver, 1); visual_settings_apply(1); settings_save(); }
    else if (item == OVM_V_LIGHTS)  { atomic_store(&g_v_lights, (atomic_load(&g_v_lights) + 1) % 4); atomic_fetch_add(&g_vis_ver, 1); visual_settings_apply(1); settings_save(); }
    else if (item == OVM_V_FOG)     { int mod = dm_program_index() == 1 ? 3 : 4; atomic_store(&g_v_fog, (atomic_load(&g_v_fog) + 1) % mod); atomic_fetch_add(&g_vis_ver, 1); visual_settings_apply(1); settings_save(); }
    else if (item == OVM_V_SHARP)   { atomic_store(&g_v_sharp, (atomic_load(&g_v_sharp) + 1) % 6); atomic_fetch_add(&g_vis_ver, 1); visual_settings_apply(1); settings_save(); }
    else if (item == OVM_V_TEX)     { atomic_store(&g_v_tex, (atomic_load(&g_v_tex) + 1) % 3); atomic_fetch_add(&g_vis_ver, 1); settings_save(); LOG("[visuals] texture filter saved (restart required)"); }
    else if (item == OVM_V_ANISO)   { atomic_store(&g_v_aniso, (atomic_load(&g_v_aniso) + 1) % 6); atomic_fetch_add(&g_vis_ver, 1); settings_save(); LOG("[visuals] anisotropy saved (restart required)"); }
    else if (item == OVM_V_FP16)    { atomic_store(&g_v_fp16, (atomic_load(&g_v_fp16) + 1) % 4); atomic_fetch_add(&g_vis_ver, 1); settings_save(); LOG("[visuals] FP16 shader mode saved (restart required)"); }
    else if (item == OVM_V_RESET)   {
        atomic_store(&g_v_shadows, 0); atomic_store(&g_v_casc, 0); atomic_store(&g_v_bloom, 0); atomic_store(&g_v_ssao, 0);
        atomic_store(&g_v_refl, 0); atomic_store(&g_v_lights, 0); atomic_store(&g_v_fog, 0); atomic_store(&g_v_sharp, 0);
        atomic_store(&g_v_tex, 0); atomic_store(&g_v_aniso, 0); atomic_store(&g_v_fp16, 0);
        atomic_fetch_add(&g_vis_ver, 1); visual_settings_apply(1); settings_save();
        LOG("[visuals] all visual overrides reset to Auto");
    }
    if (item >= 0 && item < OVM_N) dm_haptics_android_tap();
    if (item == OVM_RESUME) menu_close(); else dm_overlay_redraw();
}
static void menu_touch(AInputEvent *e, float W, float H) {   // a press on a row does it when it lifts there; a tap outside the panel or on the menu button closes
    int act = AMotionEvent_getAction(e) & AMOTION_EVENT_ACTION_MASK, ai = AMotionEvent_getAction(e) >> AMOTION_EVENT_ACTION_POINTER_INDEX_SHIFT;
    int i = act == AMOTION_EVENT_ACTION_DOWN || act == AMOTION_EVENT_ACTION_UP ? 0 : ai, id = AMotionEvent_getPointerId(e, (size_t)i) & 31;
    float x = AMotionEvent_getX(e, (size_t)i), y = AMotionEvent_getY(e, (size_t)i), p[4]; ov_menu_rect(W, H, p);
    int c = ctl_at(x, y, W, H), row = c >= 0 && OV_CTLS[c].kind == OV_MENU ? -3 : ov_menu_row_at(x, y, W, H), tab = atomic_load(&g_menu_tab);
    int item = row >= 0 ? ov_menu_item(tab, row) : -1;
    if (act == AMOTION_EVENT_ACTION_DOWN || act == AMOTION_EVENT_ACTION_POINTER_DOWN) {
        if (g_menu_ptr >= 0) return;
        g_menu_ptr = id; g_menu_row = row;
        if (item == OVM_TAB) menu_tab(ov_menu_tab_at(x, p));   // a tab opens as the finger touches it
        else if (item == OVM_OPACITY) menu_opacity(ov_menu_track_value(x, p, row));
        if (row >= 0) { atomic_store(&g_menu_hi, item >= 0 ? row : -1); dm_overlay_redraw(); }
    } else if (act == AMOTION_EVENT_ACTION_MOVE && g_menu_ptr >= 0 && g_menu_row >= 0) {   // the slider follows the finger; another row's highlight follows it off the row and back
        for (size_t k = 0; k < AMotionEvent_getPointerCount(e); k++) if ((AMotionEvent_getPointerId(e, k) & 31) == g_menu_ptr) {
            float kx = AMotionEvent_getX(e, k), ky = AMotionEvent_getY(e, k);
            if (ov_menu_item(tab, g_menu_row) == OVM_OPACITY) { menu_opacity(ov_menu_track_value(kx, p, g_menu_row)); continue; }
            int r = ov_menu_row_at(kx, ky, W, H), hi = r == g_menu_row && ov_menu_item(tab, r) >= 0 ? r : -1;
            if (atomic_exchange(&g_menu_hi, hi) != hi) dm_overlay_redraw();
        }
    } else if ((act == AMOTION_EVENT_ACTION_UP || act == AMOTION_EVENT_ACTION_POINTER_UP) && id == g_menu_ptr) {
        int down = g_menu_row; g_menu_ptr = -1; atomic_store(&g_menu_hi, -1);
        if (down >= 0 && ov_menu_item(tab, down) == OVM_OPACITY) { settings_save(); dm_overlay_redraw(); }
        else if (row == down && item >= 0 && item != OVM_TAB) menu_do(item);
        else if (row == down && (row == -2 || row == -3)) { dm_haptics_android_tap(); menu_close(); }
        else dm_overlay_redraw();
    } else if (act == AMOTION_EVENT_ACTION_CANCEL) { g_menu_ptr = -1; atomic_store(&g_menu_hi, -1); dm_overlay_redraw(); }
}
static void ed_key(uint64_t bit); static void sp_key(uint64_t bit);
static void menu_key(uint64_t bit) {   // a controller key pressed while the menu is open: up and down go through the rows, left and right change the tab or the
    if (atomic_load(&g_edit)) { ed_key(bit); return; }   // opacity on their rows, L and R change the tab anywhere, A does the row, B and + close
    if (atomic_load(&g_sp_on)) { sp_key(bit); return; }
    int hi = atomic_load(&g_menu_hi), tab = atomic_load(&g_menu_tab), item = hi >= 0 ? ov_menu_item(tab, hi) : -1;
    if (bit == DM_BTN_UP || bit == DM_BTN_DOWN) {
        for (int k = 0; k < OVM_ROWS; k++) { hi = hi < 0 ? (bit == DM_BTN_UP ? OVM_ROWS - 1 : 1) : (hi + (bit == DM_BTN_UP ? OVM_ROWS - 1 : 1)) % OVM_ROWS; if (ov_menu_item(tab, hi) >= 0) break; }
        atomic_store(&g_menu_hi, hi); dm_overlay_redraw();
    } else if ((bit == DM_BTN_LEFT || bit == DM_BTN_RIGHT) && item == OVM_OPACITY) { menu_opacity(atomic_load(&g_set_opacity) + (bit == DM_BTN_LEFT ? -5 : 5)); settings_save(); }
    else if ((bit == DM_BTN_LEFT || bit == DM_BTN_RIGHT) && item == OVM_TAB) menu_tab(tab + (bit == DM_BTN_LEFT ? -1 : 1));
    else if (bit == DM_BTN_L || bit == DM_BTN_ZL || bit == DM_BTN_R || bit == DM_BTN_ZR) {
        menu_tab(tab + (bit == DM_BTN_L || bit == DM_BTN_ZL ? -1 : 1));
        if (hi > 0 && ov_menu_item(atomic_load(&g_menu_tab), hi) < 0) atomic_store(&g_menu_hi, OVM_ROWS - 1);   // (the other tab has fewer rows)
    }
    else {
        uint64_t ok = pad_labels() ? DM_BTN_B : DM_BTN_A, back = pad_labels() ? DM_BTN_A : DM_BTN_B;
        if (bit == ok) menu_do(hi < 0 ? OVM_RESUME : item);
        else if (bit == back || bit == DM_BTN_PLUS) menu_close();
    }
}

// ---- the save manager (saves_android.c): Export save copies the game's committed save to the files folder's saves/ on a thread of its own (the row shows it
// copying, then the export's name); Import save opens the picker, in the menu's panel (overlay_layout.h OVS_*): the saves there newest first, a page of
// OVM_ROWS - 2 (left and right, L and R page), Back. A save chosen asks first; the import then waits for the next start (the save is not touched while the
// game runs) and the app ends, as the panel says. A controller: up and down choose, A does, B goes back; a finger taps a row, or outside the panel to go back ----
#define SP_MAX 64
#define SP_PER (OVM_ROWS - 2)
#define DP_PER (OVM_ROWS - 3)
static pthread_mutex_t g_sp_mu = PTHREAD_MUTEX_INITIALIZER;   // the picker's list and the export's note
static struct { int mode, n, page, confirm, closing, ptr, row; dm_save_entry e[SP_MAX], pick; char note[40]; } g_sp = {.ptr = -1};
static char g_sv_note[96];
int dm_save_note(char *out, int cap) { pthread_mutex_lock(&g_sp_mu); snprintf(out, (size_t)cap, "%s", g_sv_note); pthread_mutex_unlock(&g_sp_mu); return atomic_load(&g_sv_st); }
static void *export_run(void *a) {
    (void)a; char name[64], err[600]; int r = dm_saves_export("", name, sizeof name, err, sizeof err);
    pthread_mutex_lock(&g_sp_mu); snprintf(g_sv_note, sizeof g_sv_note, "%s", r ? err : name); pthread_mutex_unlock(&g_sp_mu);
    atomic_store(&g_sv_st, !r ? OVX_DONE : r == -ENOENT ? OVX_NOSAVE : OVX_FAILED); atomic_fetch_add(&g_sv_n, 1); dm_overlay_redraw();
    return NULL;
}
static void save_export(void) {
    pthread_t t; atomic_store(&g_sv_st, OVX_BUSY); dm_overlay_redraw();
    if (pthread_create(&t, NULL, export_run, NULL)) { atomic_store(&g_sv_st, OVX_FAILED); LOG("[RED] [saves] cannot start the export"); } else pthread_detach(t);
}
static void sp_changed(void) { atomic_fetch_add(&g_sp_ver, 1); dm_overlay_redraw(); }
#define MOD_MAX 64
typedef struct { char name[96]; int enabled; } dm_mod_entry;
static pthread_mutex_t g_mod_mu = PTHREAD_MUTEX_INITIALIZER;
static dm_mod_entry g_mod_list[MOD_MAX];
static int g_mod_count;
static int mod_entry_cmp(const void *a, const void *b) {
    return strcasecmp(((const dm_mod_entry *)a)->name, ((const dm_mod_entry *)b)->name);
}
static int dir_exists_m(const char *path) {
    struct stat st; return !stat(path, &st) && S_ISDIR(st.st_mode);
}
static void mods_scan_all(void) {
    char mdir[600], cfg[620];
    snprintf(mdir, sizeof mdir, "%s/romfs_mods", g_root);
    mkdir(mdir, 0755);
    snprintf(cfg, sizeof cfg, "%s/mods.txt", mdir);
    char dis[MOD_MAX][96]; int ndis = 0;
    FILE *cf = fopen(cfg, "r");
    if (cf) {
        char line[512];
        while (fgets(line, sizeof line, cf)) {
            char *nl = line + strcspn(line, "\r\n"); *nl = 0;
            char *eq = strchr(line, '=');
            if (!eq || line[0] == '#') continue;
            *eq = 0;
            if (atoi(eq + 1) == 0 && line[0] && ndis < MOD_MAX) snprintf(dis[ndis++], sizeof dis[0], "%s", line);
        }
        fclose(cf);
    }
    pthread_mutex_lock(&g_mod_mu);
    g_mod_count = 0;
    DIR *d = opendir(mdir);
    if (d) {
        struct dirent *de;
        while ((de = readdir(d)) != NULL && g_mod_count < MOD_MAX) {
            if (de->d_name[0] == '.') continue;
            char cand[900]; snprintf(cand, sizeof cand, "%s/%s", mdir, de->d_name);
            if (!dir_exists_m(cand)) continue;
            dm_mod_entry *m = &g_mod_list[g_mod_count++];
            snprintf(m->name, sizeof m->name, "%s", de->d_name);
            m->enabled = 1;
            for (int j = 0; j < ndis; j++) if (!strcmp(dis[j], m->name)) { m->enabled = 0; break; }
        }
        closedir(d);
    }
    if (g_mod_count > 1) qsort(g_mod_list, (size_t)g_mod_count, sizeof g_mod_list[0], mod_entry_cmp);
    int act = 0;
    for (int i = 0; i < g_mod_count; i++) if (g_mod_list[i].enabled) act++;
    pthread_mutex_unlock(&g_mod_mu);
    atomic_store(&g_mods_active_count, act);
}
static void mods_save_config(void) {
    char cfg[620], tmp[640];
    snprintf(cfg, sizeof cfg, "%s/romfs_mods/mods.txt", g_root);
    snprintf(tmp, sizeof tmp, "%s.tmp", cfg);
    FILE *f = fopen(tmp, "w");
    if (!f) return;
    int act = 0;
    pthread_mutex_lock(&g_mod_mu);
    for (int i = 0; i < g_mod_count; i++) {
        fprintf(f, "%s=%d\n", g_mod_list[i].name, g_mod_list[i].enabled ? 1 : 0);
        if (g_mod_list[i].enabled) act++;
    }
    pthread_mutex_unlock(&g_mod_mu);
    fclose(f);
    rename(tmp, cfg);
    atomic_store(&g_mods_active_count, act);
}
static void mods_on_imported(int count) {
    (void)count;
    mods_scan_all();
    pthread_mutex_lock(&g_sp_mu);
    if (g_sp.mode == 2) {
        g_sp.n = g_mod_count;
        snprintf(g_sp.note, sizeof g_sp.note, "Imported (restart)");
    }
    pthread_mutex_unlock(&g_sp_mu);
    atomic_fetch_add(&g_sp_ver, 1);
    dm_overlay_redraw();
}
static int sp_per(void) { return (g_sp.mode == 1 || g_sp.mode == 2) ? DP_PER : SP_PER; }
static int sp_total(void) { return g_sp.mode == 1 ? g_drv_count : g_sp.mode == 2 ? g_mod_count : g_sp.n; }
static int sp_on_page(void) { int p = sp_per(), k = sp_total() - g_sp.page * p; return k < 0 ? 0 : k > p ? p : k; }   // the caller holds g_sp_mu
static int sp_selectable(int row) {   // the rows a controller and a finger can choose
    pthread_mutex_lock(&g_sp_mu);
    int ok, p = sp_per(), tot = sp_total(), pages = (tot + p - 1) / p;
    if (g_sp.mode == 1) {
        ok = (pages > 1 && row == 0) || (row >= 1 && row <= sp_on_page()) || (g_driver_picker_method != NULL && row == OVM_ROWS - 2) || row == OVM_ROWS - 1;
    } else if (g_sp.mode == 2) {
        ok = (pages > 1 && row == 0) || (row >= 1 && row <= sp_on_page()) || (g_mods_picker_method != NULL && row == OVM_ROWS - 2) || row == OVM_ROWS - 1;
    } else {
        ok = g_sp.closing ? 0 : g_sp.confirm ? row == OVM_ROWS - 2 || row == OVM_ROWS - 1 : (row >= 1 && row <= sp_on_page()) || row == OVM_ROWS - 1;
    }
    pthread_mutex_unlock(&g_sp_mu); return ok;
}
static void sp_open(void) {
    pthread_mutex_lock(&g_sp_mu);
    g_sp.mode = 0; int n = g_sp.n = dm_saves_list(g_sp.e, SP_MAX); g_sp.page = g_sp.confirm = g_sp.closing = 0; g_sp.ptr = -1; g_sp.note[0] = 0;
    pthread_mutex_unlock(&g_sp_mu);
    atomic_store(&g_sp_hi, n ? 1 : OVM_ROWS - 1); atomic_store(&g_sp_on, 1); sp_changed();
    LOG("[saves] picker opened: %d saves in %s", n, dm_saves_dir());
}
static int driver_is_selected(const dm_driver_entry *e) {
    int on = atomic_load(&g_set_driver);
    if (e->kind == 0) return !on;
    if (e->kind == 1) return on && !g_custom_driver[0];
    return on && g_custom_driver[0] && !strcmp(g_custom_driver, e->path);
}
static void dp_open(void) {
    driver_scan_all();
    pthread_mutex_lock(&g_drv_mu);
    int cnt = g_drv_count, hi = 1;
    for (int i = 0; i < cnt && i < DP_PER; i++) {
        if (driver_is_selected(&g_drv_list[i])) { hi = 1 + i; break; }
    }
    pthread_mutex_unlock(&g_drv_mu);
    pthread_mutex_lock(&g_sp_mu);
    g_sp.mode = 1; g_sp.n = cnt; g_sp.page = g_sp.confirm = g_sp.closing = 0; g_sp.ptr = -1; g_sp.note[0] = 0;
    pthread_mutex_unlock(&g_sp_mu);
    atomic_store(&g_sp_hi, cnt ? hi : OVM_ROWS - 1); atomic_store(&g_sp_on, 1); sp_changed();
    LOG("[graphics] driver picker opened (%d drivers)", cnt);
}
static void mp_open(void) {
    mods_scan_all();
    pthread_mutex_lock(&g_mod_mu);
    int cnt = g_mod_count;
    pthread_mutex_unlock(&g_mod_mu);
    pthread_mutex_lock(&g_sp_mu);
    g_sp.mode = 2; g_sp.n = cnt; g_sp.page = g_sp.confirm = g_sp.closing = 0; g_sp.ptr = -1; g_sp.note[0] = 0;
    pthread_mutex_unlock(&g_sp_mu);
    atomic_store(&g_sp_hi, cnt ? 1 : (g_mods_picker_method != NULL ? OVM_ROWS - 2 : OVM_ROWS - 1));
    atomic_store(&g_sp_on, 1); sp_changed();
    LOG("[mods] native mod manager opened (%d mods)", cnt);
}
static void menu_driver_pick(void) {
    if (!g_act || !g_act->vm || !g_act->clazz || !g_driver_picker_method) return;
    JNIEnv *e = NULL; int attached = 0;
    if ((*g_act->vm)->GetEnv(g_act->vm, (void **)&e, JNI_VERSION_1_6) != JNI_OK) {
        if ((*g_act->vm)->AttachCurrentThread(g_act->vm, &e, NULL) != JNI_OK) return;
        attached = 1;
    }
    (*e)->CallVoidMethod(e, g_act->clazz, g_driver_picker_method);
    if ((*e)->ExceptionCheck(e)) { (*e)->ExceptionClear(e); LOG("[graphics] driver picker failed"); }
    if (attached) (*g_act->vm)->DetachCurrentThread(g_act->vm);
}
JNIEXPORT void JNICALL Java_org_nx2a_GameActivity_nativeOnDriverImported(JNIEnv *env, jclass cls, jstring jpath, jstring jname, jstring jerr) {
    (void)cls;
    const char *path = jpath ? (*env)->GetStringUTFChars(env, jpath, NULL) : NULL;
    const char *name = jname ? (*env)->GetStringUTFChars(env, jname, NULL) : NULL;
    const char *err = jerr ? (*env)->GetStringUTFChars(env, jerr, NULL) : NULL;
    if ((!err || !*err) && path && *path) {
        driver_scan_all();
        graphics_driver_select(1, path, name);
        settings_save();
        pthread_mutex_lock(&g_sp_mu);
        if (g_sp.mode == 1) {
            g_sp.n = g_drv_count;
            snprintf(g_sp.note, sizeof g_sp.note, "Restart to apply");
        }
        pthread_mutex_unlock(&g_sp_mu);
        sp_changed();
    } else {
        LOG("[RED] [graphics] custom driver import failed: %s", (err && *err) ? err : "unknown error");
        pthread_mutex_lock(&g_sp_mu);
        if (g_sp.mode == 1) snprintf(g_sp.note, sizeof g_sp.note, "Import failed");
        pthread_mutex_unlock(&g_sp_mu);
        sp_changed();
    }
    if (path) (*env)->ReleaseStringUTFChars(env, jpath, path);
    if (name) (*env)->ReleaseStringUTFChars(env, jname, name);
    if (err) (*env)->ReleaseStringUTFChars(env, jerr, err);
}
static void sp_back(void) {   // the confirmation → the list → the menu (nothing once the import is under way)
    pthread_mutex_lock(&g_sp_mu); int closing = g_sp.closing, confirm = g_sp.mode == 0 ? g_sp.confirm : 0; if (!closing) g_sp.confirm = 0; g_sp.ptr = -1; pthread_mutex_unlock(&g_sp_mu);
    if (closing) return;
    dm_haptics_android_tap();
    if (confirm) { atomic_store(&g_sp_hi, 1); sp_changed(); return; }
    pthread_mutex_lock(&g_sp_mu); g_sp.mode = 0; g_sp.note[0] = 0; pthread_mutex_unlock(&g_sp_mu);
    atomic_store(&g_sp_on, 0); atomic_store(&g_menu_hi, -1); dm_overlay_redraw();
}
static void *sp_end(void *a) {   // the panel's note shows for a moment, then the app ends; the next start imports the save (saves_android.c dm_saves_start)
    (void)a; sleep(3); LOG("[saves] the app ends for the import"); _exit(0);
}
static void sp_page(int d);
static void sp_do(int row) {
    if (!sp_selectable(row)) return;
    dm_haptics_android_tap();
    if (row == 0) { sp_page(1); return; }
    if (row == OVM_ROWS - 1) { sp_back(); return; }
    pthread_mutex_lock(&g_sp_mu);
    int mode = g_sp.mode;
    if (mode == 1) {
        if (row == OVM_ROWS - 2) {
            pthread_mutex_unlock(&g_sp_mu);
            menu_driver_pick();
            return;
        }
        int idx = g_sp.page * DP_PER + row - 1;
        pthread_mutex_unlock(&g_sp_mu);
        dm_driver_entry picked = {0};
        pthread_mutex_lock(&g_drv_mu);
        int valid = (idx >= 0 && idx < g_drv_count);
        if (valid) picked = g_drv_list[idx];
        pthread_mutex_unlock(&g_drv_mu);
        if (!valid) return;
        if (picked.kind == 0) graphics_driver_select(0, NULL, NULL);
        else if (picked.kind == 1) graphics_driver_select(1, NULL, NULL);
        else graphics_driver_select(1, picked.path, picked.name);
        settings_save();
        pthread_mutex_lock(&g_sp_mu);
        snprintf(g_sp.note, sizeof g_sp.note, "Restart to apply");
        pthread_mutex_unlock(&g_sp_mu);
        sp_changed();
        return;
    }
    if (mode == 2) {
        if (row == OVM_ROWS - 2) {
            pthread_mutex_unlock(&g_sp_mu);
            menu_call_activity_void(g_mods_picker_method, "Mod .zip picker");
            return;
        }
        int idx = g_sp.page * DP_PER + row - 1;
        pthread_mutex_unlock(&g_sp_mu);
        pthread_mutex_lock(&g_mod_mu);
        int valid = (idx >= 0 && idx < g_mod_count);
        if (valid) g_mod_list[idx].enabled = !g_mod_list[idx].enabled;
        pthread_mutex_unlock(&g_mod_mu);
        if (!valid) return;
        mods_save_config();
        pthread_mutex_lock(&g_sp_mu);
        snprintf(g_sp.note, sizeof g_sp.note, "Restart to apply");
        pthread_mutex_unlock(&g_sp_mu);
        sp_changed();
        return;
    }
    if (!g_sp.confirm) { g_sp.pick = g_sp.e[g_sp.page * SP_PER + row - 1]; g_sp.confirm = 1; pthread_mutex_unlock(&g_sp_mu); atomic_store(&g_sp_hi, OVM_ROWS - 2); sp_changed(); return; }
    char name[64]; snprintf(name, sizeof name, "%s", g_sp.pick.name);
    pthread_mutex_unlock(&g_sp_mu);
    if (dm_saves_request_import(name)) return;
    pthread_mutex_lock(&g_sp_mu); g_sp.closing = 1; pthread_mutex_unlock(&g_sp_mu);
    atomic_store(&g_sp_hi, -1); sp_changed();
    pthread_t t; if (pthread_create(&t, NULL, sp_end, NULL)) sp_end(NULL); else pthread_detach(t);
}
static void sp_page(int d) {
    pthread_mutex_lock(&g_sp_mu);
    int per = sp_per(), tot = sp_total(), pages = (tot + per - 1) / per, p = g_sp.page + d;
    int ok = !(g_sp.mode == 0 && (g_sp.confirm || g_sp.closing)) && p >= 0 && p < pages;
    if (ok) g_sp.page = p;
    int k = sp_on_page(); pthread_mutex_unlock(&g_sp_mu);
    if (!ok) return;
    int hi = atomic_load(&g_sp_hi); if (hi >= 1 && hi < OVM_ROWS - 1 && hi > k) atomic_store(&g_sp_hi, k);
    dm_haptics_android_tap(); sp_changed();
}
static void sp_key(uint64_t bit) {
    int hi = atomic_load(&g_sp_hi);
    if (bit == DM_BTN_UP || bit == DM_BTN_DOWN) {
        for (int k = 0; k < OVM_ROWS; k++) { hi = hi < 0 ? (bit == DM_BTN_UP ? OVM_ROWS - 1 : 0) : (hi + (bit == DM_BTN_UP ? OVM_ROWS - 1 : 1)) % OVM_ROWS; if (sp_selectable(hi)) break; }
        if (sp_selectable(hi)) { atomic_store(&g_sp_hi, hi); sp_changed(); }
    } else if (bit == DM_BTN_LEFT || bit == DM_BTN_L || bit == DM_BTN_ZL) sp_page(-1);
    else if (bit == DM_BTN_RIGHT || bit == DM_BTN_R || bit == DM_BTN_ZR) sp_page(1);
    else {
        uint64_t ok = pad_labels() ? DM_BTN_B : DM_BTN_A, back = pad_labels() ? DM_BTN_A : DM_BTN_B;
        if (bit == ok) sp_do(hi);
        else if (bit == back) sp_back();
    }
}
static void sp_touch(AInputEvent *e, float W, float H) {   // a row is done when the finger that went down on it lifts there; outside the panel goes back
    int act = AMotionEvent_getAction(e) & AMOTION_EVENT_ACTION_MASK, ai = AMotionEvent_getAction(e) >> AMOTION_EVENT_ACTION_POINTER_INDEX_SHIFT;
    int i = act == AMOTION_EVENT_ACTION_DOWN || act == AMOTION_EVENT_ACTION_UP ? 0 : ai, id = AMotionEvent_getPointerId(e, (size_t)i) & 31;
    int row = ov_menu_row_at(AMotionEvent_getX(e, (size_t)i), AMotionEvent_getY(e, (size_t)i), W, H);
    if (act == AMOTION_EVENT_ACTION_DOWN || act == AMOTION_EVENT_ACTION_POINTER_DOWN) {
        if (g_sp.ptr >= 0) return;
        g_sp.ptr = id; g_sp.row = row;
        if (sp_selectable(row)) { atomic_store(&g_sp_hi, row); sp_changed(); }
    } else if ((act == AMOTION_EVENT_ACTION_UP || act == AMOTION_EVENT_ACTION_POINTER_UP) && id == g_sp.ptr) {
        int down = g_sp.row; g_sp.ptr = -1;
        if (row == down && row == -2) sp_back(); else if (row == down) sp_do(row);
    } else if (act == AMOTION_EVENT_ACTION_CANCEL) g_sp.ptr = -1;
}
static void sp_size(char *out, int cap, const dm_save_entry *s) {
    if (s->bytes >= 1 << 20) snprintf(out, (size_t)cap, "%ld file%s, %.1f MB", s->files, s->files == 1 ? "" : "s", s->bytes / 1048576.0);
    else snprintf(out, (size_t)cap, "%ld file%s, %lld KB", s->files, s->files == 1 ? "" : "s", (s->bytes + 1023) / 1024);
}
#define SP_ROW(i, st, ...) do { rows[i].style = st; snprintf(rows[i].left, sizeof rows[i].left, __VA_ARGS__); } while (0)
int dm_save_rows(ov_srow rows[OVM_ROWS]) {   // (gfx_vk_present.c ov_save_panel)
    if (!atomic_load(&g_sp_on)) return 0;
    memset(rows, 0, sizeof(ov_srow) * OVM_ROWS);
    pthread_mutex_lock(&g_sp_mu);
    if (g_sp.mode == 1) {
        pthread_mutex_lock(&g_drv_mu);
        int cnt = g_drv_count, pages = (cnt + DP_PER - 1) / DP_PER, k = sp_on_page();
        SP_ROW(0, OVS_TITLE, "Vulkan driver (restart)");
        if (pages > 1) snprintf(rows[0].right, sizeof rows[0].right, "page %d of %d", g_sp.page + 1, pages);
        else if (g_sp.note[0]) snprintf(rows[0].right, sizeof rows[0].right, "%s", g_sp.note);
        for (int j = 0; j < k; j++) {
            const dm_driver_entry *e = &g_drv_list[g_sp.page * DP_PER + j];
            SP_ROW(1 + j, OVS_ITEM, "%s", e->name);
            snprintf(rows[1 + j].right, sizeof rows[1 + j].right, "%s",
                     driver_is_selected(e) ? "Selected" : e->kind == 0 ? "Default" : e->kind == 1 ? "Built-in" : "Custom");
        }
        pthread_mutex_unlock(&g_drv_mu);
        if (g_driver_picker_method != NULL) {
            SP_ROW(OVM_ROWS - 2, OVS_BUTTON, "Import driver (.zip / .so)");
        } else {
            const char *d = strstr(g_root, "Android/data/");
            SP_ROW(OVM_ROWS - 2, OVS_NOTE, "Drop drivers in %s/drivers", d ? d : g_root);
        }
        SP_ROW(OVM_ROWS - 1, OVS_BACK, "Back");
    } else if (g_sp.mode == 2) {
        pthread_mutex_lock(&g_mod_mu);
        int cnt = g_mod_count, pages = (cnt + DP_PER - 1) / DP_PER, k = sp_on_page();
        SP_ROW(0, OVS_TITLE, "RomFS Mods (restart)");
        if (pages > 1) snprintf(rows[0].right, sizeof rows[0].right, "Page %d/%d", g_sp.page + 1, pages);
        else if (g_sp.note[0]) snprintf(rows[0].right, sizeof rows[0].right, "%s", g_sp.note);
        else snprintf(rows[0].right, sizeof rows[0].right, "%d active", atomic_load(&g_mods_active_count));
        for (int j = 0; j < k; j++) {
            const dm_mod_entry *m = &g_mod_list[g_sp.page * DP_PER + j];
            SP_ROW(1 + j, OVS_ITEM, "%s", m->name);
            snprintf(rows[1 + j].right, sizeof rows[1 + j].right, "%s", m->enabled ? "Enabled" : "Disabled");
        }
        pthread_mutex_unlock(&g_mod_mu);
        if (!cnt) {
            const char *d = strstr(g_root, "Android/data/");
            SP_ROW(1, OVS_NOTE, "No RomFS mods found yet.");
            SP_ROW(2, OVS_NOTE, "Tap Import mod (.zip) below or copy folders to");
            SP_ROW(3, OVS_NOTE, "%s/romfs_mods", d ? d : g_root);
        }
        if (g_mods_picker_method != NULL) {
            SP_ROW(OVM_ROWS - 2, OVS_BUTTON, "Import mod (.zip)");
        }
        SP_ROW(OVM_ROWS - 1, OVS_BACK, "Back");
    } else if (g_sp.closing) {
        SP_ROW(0, OVS_TITLE, "Importing the save"); SP_ROW(1, OVS_ITEM, "%s", g_sp.pick.name); sp_size(rows[1].right, sizeof rows[1].right, &g_sp.pick);
        SP_ROW(2, OVS_NOTE, "The game closes now. Open it again:"); SP_ROW(3, OVS_NOTE, "the save is imported as it starts.");
    } else if (g_sp.confirm) {
        SP_ROW(0, OVS_TITLE, "Import this save?"); SP_ROW(1, OVS_ITEM, "%s", g_sp.pick.name); sp_size(rows[1].right, sizeof rows[1].right, &g_sp.pick);
        SP_ROW(2, OVS_NOTE, "Your current save is exported first,"); SP_ROW(3, OVS_NOTE, "then the game closes: open it again.");
        SP_ROW(OVM_ROWS - 2, OVS_BUTTON, "Import and close"); SP_ROW(OVM_ROWS - 1, OVS_BACK, "Cancel");
    } else {
        int pages = (g_sp.n + SP_PER - 1) / SP_PER, k = sp_on_page();
        SP_ROW(0, OVS_TITLE, "Import a save"); if (pages > 1) snprintf(rows[0].right, sizeof rows[0].right, "page %d of %d", g_sp.page + 1, pages);
        for (int j = 0; j < k; j++) { const dm_save_entry *s = &g_sp.e[g_sp.page * SP_PER + j]; SP_ROW(1 + j, OVS_ITEM, "%s", s->name); sp_size(rows[1 + j].right, sizeof rows[1 + j].right, s); }
        if (!g_sp.n) {
            const char *d = strstr(dm_saves_dir(), "Android/data/");
            SP_ROW(1, OVS_NOTE, "No saves yet. Export one, or put a save folder"); SP_ROW(2, OVS_NOTE, "(a console's, as its save tools copy it) in");
            SP_ROW(3, OVS_NOTE, "%s", d ? d : dm_saves_dir());
        }
        SP_ROW(OVM_ROWS - 1, OVS_BACK, "Back");
    }
    pthread_mutex_unlock(&g_sp_mu);
    return 1;
}

// ---- the layout editor (overlay_layout.h OVE_*): opened from the menu, the game stays held. A finger on a control chooses it and drags it; a second finger
// pinches it bigger or smaller; - and + resize the chosen control, or every control when none is chosen; Reset puts the layout's places and sizes back;
// Save keeps the editor's layout (settings.txt, the next start too) and Cancel throws it away, asking first when something changed. Either goes back to the
// menu. A controller: + saves, B cancels; in the prompt A throws away and B goes back to editing. It edits the layout in use (tablet or phone) ----
static struct { int ptr, ptr2, sel, held, prompt, dirty, bdown, bar; float gx, gy, d0, s0; } g_ed = {-1, -1, -1, -1};   // bar: ptr went down on the toolbar or prompt
static void ed_publish(void) { int hid = g_ed.sel >= 0 && atomic_load(&g_cust[1][dm_overlay_layout()][g_ed.sel][3]);
    atomic_store(&g_ed_st, g_ed.prompt | g_ed.dirty << 1 | (atomic_load(&g_set_grid) ? OVE_GRID_ON : 0) | (hid ? OVE_SEL_HIDDEN : 0) | (g_ed.held + 1) << 4 | (g_ed.sel + 1) << 8); dm_overlay_redraw(); }
static void ed_open(void) {
    for (int l = 0; l < 2; l++) for (int i = 0; i < OV_N; i++) for (int k = 0; k < CUST_K; k++) atomic_store(&g_cust[1][l][i][k], atomic_load(&g_cust[0][l][i][k]));
    g_ed.ptr = g_ed.ptr2 = g_ed.sel = g_ed.held = g_ed.bdown = -1; g_ed.prompt = g_ed.dirty = g_ed.bar = 0; g_menu_ptr = -1;
    atomic_store(&g_edit, 1); atomic_fetch_add(&g_cust_ver, 1); ed_publish();
    LOG("[overlay] layout editor opened (%s layout)", LAYOUT_NAMES[dm_overlay_layout()]);
}
static void ed_close(int save) {
    if (save) for (int l = 0; l < 2; l++) for (int i = 0; i < OV_N; i++) for (int k = 0; k < CUST_K; k++) atomic_store(&g_cust[0][l][i][k], atomic_load(&g_cust[1][l][i][k]));
    atomic_store(&g_edit, 0); atomic_fetch_add(&g_cust_ver, 1); g_menu_ptr = -1; atomic_store(&g_menu_hi, -1);
    if (save) settings_save();
    dm_haptics_android_tap(); dm_overlay_redraw();
    LOG("[overlay] layout editor closed: %s", save ? "the layout is saved" : g_ed.dirty ? "the changes are thrown away" : "no changes");
}
static void ed_cancel(void) { if (g_ed.dirty && !g_ed.prompt) { g_ed.prompt = 1; g_ed.held = -1; dm_haptics_android_tap(); ed_publish(); } else if (!g_ed.prompt) ed_close(0); }
static float ed_size(int l, int i) { int z = atomic_load(&g_cust[1][l][i][2]); return z ? z / 1000.0f : 1; }
static void ed_resize(int l, int i, float s) { s = fminf(fmaxf(s, OVE_SCALE_MIN), OVE_SCALE_MAX); atomic_store(&g_cust[1][l][i][2], (int)lroundf(s * 1000)); g_ed.dirty = 1; }
static void ed_do(int b) {
    int l = dm_overlay_layout();
    if (b == OVE_SMALLER || b == OVE_BIGGER) { float f = b == OVE_BIGGER ? 1.1f : 1 / 1.1f; for (int i = 0; i < OV_N; i++) if (g_ed.sel < 0 || i == g_ed.sel) ed_resize(l, i, ed_size(l, i) * f);
        atomic_fetch_add(&g_cust_ver, 1); }
    else if (b == OVE_RESET) { for (int i = 0; i < OV_N; i++) for (int k = 0; k < CUST_K; k++) atomic_store(&g_cust[1][l][i][k], 0); g_ed.sel = -1; g_ed.dirty = 1; atomic_fetch_add(&g_cust_ver, 1); }
    else if (b == OVE_HIDE) {   // the chosen control hidden in play, or shown again (the menu button stays: it opens this editor)
        if (g_ed.sel < 0 || OV_LAYOUTS[l][g_ed.sel].kind == OV_MENU) { ed_publish(); return; }
        _Atomic int *h = &g_cust[1][l][g_ed.sel][3]; atomic_store(h, !atomic_load(h)); g_ed.dirty = 1; atomic_fetch_add(&g_cust_ver, 1);
        LOG("[overlay] %s %s", OV_LAYOUTS[l][g_ed.sel].name, atomic_load(h) ? "hidden" : "shown again");
    }
    else if (b == OVE_GRID) { atomic_store(&g_set_grid, !atomic_load(&g_set_grid)); settings_save(); }   // a setting, saved now: Cancel does not undo it
    else if (b == OVE_CANCEL) { ed_cancel(); return; }
    else if (b == OVE_SAVE) { ed_close(1); return; }
    else if (b == OVE_DISCARD) { ed_close(0); return; }
    else if (b == OVE_KEEP) g_ed.prompt = 0;
    dm_haptics_android_tap(); ed_publish();
}
static void ed_key(uint64_t bit) {
    uint64_t ok = pad_labels() ? DM_BTN_B : DM_BTN_A, back = pad_labels() ? DM_BTN_A : DM_BTN_B;
    if (g_ed.prompt) { if (bit == ok) ed_do(OVE_DISCARD); else if (bit == back) ed_do(OVE_KEEP); return; }
    if (bit == DM_BTN_PLUS) ed_do(OVE_SAVE); else if (bit == back) ed_do(OVE_CANCEL);
}
static void ed_drag(float x, float y, float W, float H) {   // the chosen control's centre follows the finger, kept on the screen
    int l = dm_overlay_layout(); float b[4]; ov_box(&OV_LAYOUTS[l][g_ed.sel], W, H, b);
    float step = atomic_load(&g_set_grid) ? H / OVE_GRID_ROWS : 0;
    float px = ov_drag_pos(x + g_ed.gx, b[2], W, step), py = ov_drag_pos(y + g_ed.gy, b[3], H, step);
    cust_place(1, l, g_ed.sel, px / W, py / H); g_ed.dirty = 1;
}
static void ed_touch(AInputEvent *e, float W, float H) {   // the prompt's buttons, else the toolbar's, else the controls
    int act = AMotionEvent_getAction(e) & AMOTION_EVENT_ACTION_MASK, ai = AMotionEvent_getAction(e) >> AMOTION_EVENT_ACTION_POINTER_INDEX_SHIFT;
    int i = act == AMOTION_EVENT_ACTION_DOWN || act == AMOTION_EVENT_ACTION_UP ? 0 : ai, id = AMotionEvent_getPointerId(e, (size_t)i) & 31, l = dm_overlay_layout();
    float x = AMotionEvent_getX(e, (size_t)i), y = AMotionEvent_getY(e, (size_t)i), tb[4], pr[4]; ov_ed_rect(W, H, tb); ov_ed_prompt_rect(W, H, pr);
    int at = g_ed.prompt ? ov_ed_button_at(x, y, pr, OVE_DISCARD, 2) : ov_ed_button_at(x, y, tb, 0, OVE_N);   // a button under the finger
    int on_bar = !g_ed.prompt && x >= tb[0] && x < tb[0] + tb[2] && y >= tb[1] && y < tb[1] + tb[3];
    if (act == AMOTION_EVENT_ACTION_DOWN || act == AMOTION_EVENT_ACTION_POINTER_DOWN) {
        if (g_ed.prompt || on_bar) {   // a button: done when the finger lifts on it
            if (g_ed.ptr < 0) { g_ed.bdown = at; g_ed.ptr = id; g_ed.held = at; g_ed.bar = 1; ed_publish(); }   // (the chosen control stays chosen for - and +)
            return;
        }
        if (g_ed.ptr >= 0 && !g_ed.bar && g_ed.sel >= 0 && g_ed.ptr2 < 0) {   // a second finger: the pinch, from the two fingers' distance now
            for (size_t k = 0; k < AMotionEvent_getPointerCount(e); k++) if ((AMotionEvent_getPointerId(e, k) & 31) == g_ed.ptr)
                g_ed.d0 = hypotf(x - AMotionEvent_getX(e, k), y - AMotionEvent_getY(e, k));
            g_ed.ptr2 = id; g_ed.s0 = ed_size(l, g_ed.sel); return;
        }
        if (g_ed.ptr >= 0) return;
        int c = ctl_at(x, y, W, H); g_ed.sel = c; g_ed.ptr = c >= 0 ? id : -1; g_ed.bdown = -1; g_ed.bar = 0;   // a control is chosen (nothing: none is)
        if (c >= 0) { float b[4]; ov_box(&OV_LAYOUTS[l][c], W, H, b); g_ed.gx = b[0] - x; g_ed.gy = b[1] - y; dm_haptics_android_tap(); }
        ed_publish();
    } else if (act == AMOTION_EVENT_ACTION_MOVE) {
        float px[2] = {0, 0}, py[2] = {0, 0}; int got = 0;
        for (size_t k = 0; k < AMotionEvent_getPointerCount(e); k++) {
            int pid = AMotionEvent_getPointerId(e, k) & 31, w = pid == g_ed.ptr ? 0 : pid == g_ed.ptr2 ? 1 : -1; if (w < 0) continue;
            px[w] = AMotionEvent_getX(e, k); py[w] = AMotionEvent_getY(e, k); got |= 1 << w;
        }
        if (g_ed.ptr >= 0 && g_ed.bar) {   // on a button: it stays lit while the finger is on it
            if (got & 1) { int a = g_ed.prompt ? ov_ed_button_at(px[0], py[0], pr, OVE_DISCARD, 2) : ov_ed_button_at(px[0], py[0], tb, 0, OVE_N), h = a == g_ed.bdown ? a : -1;
                if (h != g_ed.held) { g_ed.held = h; ed_publish(); } }
            return;
        }
        if (g_ed.sel < 0 || g_ed.ptr < 0) return;
        if (g_ed.ptr2 >= 0 && got == 3 && g_ed.d0 > 1) ed_resize(l, g_ed.sel, g_ed.s0 * hypotf(px[0] - px[1], py[0] - py[1]) / g_ed.d0);
        else if (got & 1) ed_drag(px[0], py[0], W, H);
        else return;
        ed_publish();
    } else if (act == AMOTION_EVENT_ACTION_UP || act == AMOTION_EVENT_ACTION_POINTER_UP || act == AMOTION_EVENT_ACTION_CANCEL) {
        if (id == g_ed.ptr2 && act != AMOTION_EVENT_ACTION_CANCEL) { g_ed.ptr2 = -1; atomic_fetch_add(&g_cust_ver, 1); return; }
        if (id != g_ed.ptr && act != AMOTION_EVENT_ACTION_CANCEL) return;
        int b = g_ed.bar ? g_ed.bdown : -1; if (!g_ed.bar) atomic_fetch_add(&g_cust_ver, 1);
        g_ed.ptr = g_ed.ptr2 = g_ed.bdown = g_ed.held = -1; g_ed.bar = 0;
        if (b >= 0 && b == at && act != AMOTION_EVENT_ACTION_CANCEL) ed_do(b); else ed_publish();
    }
}

// ---- text entry: the game's software keyboard (nn::swkbd, hle_swkbd.c → front_text_input), as an on-screen keyboard of the overlay ----
// The game thread that asks waits here while the player types; the game is held as by the menu and the last frame is shown with the entry's panel and keys
// (overlay_layout.h ov_kb_*, drawn by gfx_vk_present.c ov_text_panel from dm_text_entry). Touch: tap the keys. Controller: the d-pad moves the highlight,
// A presses it, B erases, + accepts, − cancels. A physical keyboard types (letters, digits, space, punctuation as ASCII), Del erases,
// Enter accepts. Back cancels (the game keeps its initial text). Android's own keyboard is not used: a code-less NativeActivity's content view is no text
// editor, so the system does not show one for it, and asking for one routed the key events to it
static pthread_mutex_t g_tx_mu = PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t g_tx_cv = PTHREAD_COND_INITIALIZER;
static struct { char title[128], text[256]; int n, cap, max, done, ok, sel, shift, ptr; } g_tx;   // n, cap: bytes of UTF-8; max: UTF-16 units, the game's limit
int dm_text_entry(char *title, int tcap, char *text, int xcap, int *sel, int *shift) {   // the panel's content (the present thread); 0 when no entry is open
    if (!atomic_load(&g_tx_on)) return 0;
    pthread_mutex_lock(&g_tx_mu);
    snprintf(title, (size_t)tcap, "%s", g_tx.title); snprintf(text, (size_t)xcap, "%s", g_tx.text); *sel = g_tx.sel; *shift = g_tx.shift;
    pthread_mutex_unlock(&g_tx_mu);
    return 1;
}
static void tx_changed(void) { atomic_fetch_add(&g_tx_ver, 1); dm_overlay_redraw(); }
static void tx_add(int c) {   // the caller holds g_tx_mu; a capital ends the shift, as on a phone
    if (!c || g_tx.n >= g_tx.cap || pf_units(g_tx.text) >= g_tx.max) return;
    g_tx.text[g_tx.n++] = (char)c; g_tx.text[g_tx.n] = 0;
    if (c >= 'A' && c <= 'Z') g_tx.shift = 0;
}
static void tx_finish(int ok);
static void tx_press(int i) {   // an on-screen key
    if (i == OVK_OK) { tx_finish(1); return; }
    pthread_mutex_lock(&g_tx_mu);
    if (i == OVK_SHIFT) g_tx.shift = !g_tx.shift;
    else if (i == OVK_SPACE) tx_add(' ');
    else if (i == OVK_DEL) { g_tx.n = (int)pf_chop(g_tx.text, (size_t)g_tx.n); }
    else tx_add(ov_kb_char(i, g_tx.shift));
    pthread_mutex_unlock(&g_tx_mu);
    dm_haptics_android_tap(); tx_changed();
}
static int tx_char(int32_t k, int32_t meta) {   // the ASCII character of a key, 0 for none
    int sh = (meta & AMETA_SHIFT_ON) != 0;
    if (k >= AKEYCODE_A && k <= AKEYCODE_Z) return (sh ^ ((meta & AMETA_CAPS_LOCK_ON) != 0) ? 'A' : 'a') + (k - AKEYCODE_A);
    if (k >= AKEYCODE_0 && k <= AKEYCODE_9) return sh ? ")!@#$%^&*("[k - AKEYCODE_0] : '0' + (k - AKEYCODE_0);
    switch (k) {
    case AKEYCODE_SPACE: return ' ';
    case AKEYCODE_COMMA: return sh ? '<' : ','; case AKEYCODE_PERIOD: return sh ? '>' : '.'; case AKEYCODE_MINUS: return sh ? '_' : '-';
    case AKEYCODE_EQUALS: return sh ? '+' : '='; case AKEYCODE_SLASH: return sh ? '?' : '/'; case AKEYCODE_APOSTROPHE: return sh ? '"' : '\'';
    case AKEYCODE_SEMICOLON: return sh ? ':' : ';'; case AKEYCODE_AT: return '@'; case AKEYCODE_PLUS: return '+'; case AKEYCODE_STAR: return '*'; case AKEYCODE_POUND: return '#';
    case AKEYCODE_LEFT_BRACKET: return sh ? '{' : '['; case AKEYCODE_RIGHT_BRACKET: return sh ? '}' : ']';
    default: return 0;
    }
}
static void tx_finish(int ok) {
    pthread_mutex_lock(&g_tx_mu); g_tx.ok = ok; g_tx.done = 1; pthread_cond_broadcast(&g_tx_cv); pthread_mutex_unlock(&g_tx_mu);
}
static int tx_key(AInputEvent *e) {   // every key goes to the entry while it is open
    int32_t k = AKeyEvent_getKeyCode(e);
    if (AKeyEvent_getAction(e) != AKEY_EVENT_ACTION_DOWN) return 1;
    uint64_t bit = key_bit(k);
    uint64_t ok = pad_labels() ? DM_BTN_B : DM_BTN_A, back = pad_labels() ? DM_BTN_A : DM_BTN_B;
    if (k == AKEYCODE_ENTER || k == AKEYCODE_NUMPAD_ENTER || bit == DM_BTN_PLUS) { tx_finish(1); return 1; }
    if (k == AKEYCODE_BACK || k == AKEYCODE_ESCAPE || bit == DM_BTN_MINUS) { tx_finish(0); return 1; }
    if (bit == ok) { int s; pthread_mutex_lock(&g_tx_mu); s = g_tx.sel; pthread_mutex_unlock(&g_tx_mu); tx_press(s); return 1; }
    pthread_mutex_lock(&g_tx_mu);
    int dx = bit == DM_BTN_LEFT ? -1 : bit == DM_BTN_RIGHT ? 1 : 0, dy = bit == DM_BTN_UP ? -1 : bit == DM_BTN_DOWN ? 1 : 0;
    if (dx || dy) g_tx.sel = ov_kb_move(g_tx.sel, dx, dy);
    else if (k == AKEYCODE_DEL || bit == back) { g_tx.n = (int)pf_chop(g_tx.text, (size_t)g_tx.n); }
    else if (bit == DM_BTN_Y) g_tx.shift = !g_tx.shift;
    else tx_add(tx_char(k, AKeyEvent_getMetaState(e)));
    pthread_mutex_unlock(&g_tx_mu);
    tx_changed();
    return 1;
}
static void tx_touch(AInputEvent *e, float W, float H) {   // a key is pressed when the finger that went down on it lifts there
    int act = AMotionEvent_getAction(e) & AMOTION_EVENT_ACTION_MASK, ai = AMotionEvent_getAction(e) >> AMOTION_EVENT_ACTION_POINTER_INDEX_SHIFT;
    int i = act == AMOTION_EVENT_ACTION_DOWN || act == AMOTION_EVENT_ACTION_UP ? 0 : ai;
    float p[4]; ov_menu_rect(W, H, p);
    int key = ov_kb_at(AMotionEvent_getX(e, (size_t)i), AMotionEvent_getY(e, (size_t)i), p);
    if (act == AMOTION_EVENT_ACTION_DOWN || act == AMOTION_EVENT_ACTION_POINTER_DOWN) {
        pthread_mutex_lock(&g_tx_mu); g_tx.ptr = key; if (key >= 0) g_tx.sel = key; pthread_mutex_unlock(&g_tx_mu);
        if (key >= 0) tx_changed();
    } else if (act == AMOTION_EVENT_ACTION_UP || act == AMOTION_EVENT_ACTION_POINTER_UP) {
        int down; pthread_mutex_lock(&g_tx_mu); down = g_tx.ptr; g_tx.ptr = -1; pthread_mutex_unlock(&g_tx_mu);
        if (key >= 0 && key == down) tx_press(key);
    }
}
#include "keyboard_android.inc"
static pthread_mutex_t g_keyboard_mu = PTHREAD_MUTEX_INITIALIZER;
static int overlay_text_input(const char *title, const char *sub, const char *guide, const char *initial, int max_chars, char *out, int out_cap) {
    if (!out || out_cap <= 0) return -1;
    if (!g_act || !dm_front_window()) return -1;   // the adb shell executable, or no window yet: nothing is shown
    pthread_mutex_lock(&g_tx_mu);
    const char *t = title && *title ? title : guide && *guide ? guide : sub && *sub ? sub : "Enter text";
    snprintf(g_tx.title, sizeof g_tx.title, "%s", t); pf_trim(g_tx.title);
    g_tx.cap = out_cap - 1 < (int)sizeof g_tx.text - 1 ? out_cap - 1 : (int)sizeof g_tx.text - 1;
    g_tx.n = 0; g_tx.text[0] = 0;
    for (const char *s = initial ? initial : ""; *s;) {   // the initial text without its control characters, whole characters only
        const char *c0 = s; uint32_t c = pf_next(&s); int k = (int)(s - c0);
        if (c < 32 || c == 127) continue;
        if (g_tx.n + k > g_tx.cap) break;
        memcpy(g_tx.text + g_tx.n, c0, (size_t)k); g_tx.n += k;
    }
    g_tx.text[g_tx.n] = 0;
    g_tx.max = max_chars > 0 && max_chars < (int)sizeof g_tx.text - 1 ? max_chars : (int)sizeof g_tx.text - 1;
    g_tx.done = g_tx.ok = 0; g_tx.sel = 11; g_tx.shift = g_tx.n == 0; g_tx.ptr = -1;   // the highlight on q; a capital first, as on a phone
    pthread_mutex_unlock(&g_tx_mu);
    dm_input_set(0, 0, 0, 0, 0); dm_touch_set(NULL, 0); atomic_store(&g_touch_btn, 0);   // nothing stays pressed in the game
    atomic_store(&g_tx_on, 1); hold_sync(); tx_changed();
    LOG("[text] entry open: \"%s\" (at most %d characters)", g_tx.title, g_tx.max);
    pthread_mutex_lock(&g_tx_mu);
    while (!g_tx.done) pthread_cond_wait(&g_tx_cv, &g_tx_mu);
    int ok = g_tx.ok; if (ok) snprintf(out, (size_t)out_cap, "%s", g_tx.text);
    pthread_mutex_unlock(&g_tx_mu);
    atomic_store(&g_tx_on, 0); hold_sync(); dm_overlay_redraw();
    LOG("[text] entry %s", ok ? "accepted" : "cancelled");
    return ok;
}

int front_text_input(const char *title, const char *sub, const char *guide, const char *initial, int max_chars, char *out, int out_cap) {
    if (pthread_mutex_trylock(&g_keyboard_mu)) { LOG("[text] request cancelled: another keyboard request is active"); return 0; }
    int result = android_text_input(title, sub, guide, initial, max_chars, out, out_cap);
    if (result == -2) result = overlay_text_input(title, sub, guide, initial, max_chars, out, out_cap);
    pthread_mutex_unlock(&g_keyboard_mu);
    return result;
}

__attribute__((weak)) void dm_picture_rect(float r[4]);   // gfx_vk_present.c
static void touch_event(AInputEvent *e) {
    ANativeWindow *w = phone_window(); float W = w ? (float)ANativeWindow_getWidth(w) : 1, H = w ? (float)ANativeWindow_getHeight(w) : 1;
    if (atomic_load(&g_tx_on)) { tx_touch(e, W, H); return; }   // the text entry's keys
    if (atomic_load(&g_menu)) { if (atomic_load(&g_edit)) ed_touch(e, W, H); else if (atomic_load(&g_sp_on)) sp_touch(e, W, H); else menu_touch(e, W, H); return; }
    int act = AMotionEvent_getAction(e) & AMOTION_EVENT_ACTION_MASK, ai = AMotionEvent_getAction(e) >> AMOTION_EVENT_ACTION_POINTER_INDEX_SHIFT;
    size_t pc = AMotionEvent_getPointerCount(e);
    if (act == AMOTION_EVENT_ACTION_DOWN || act == AMOTION_EVENT_ACTION_POINTER_DOWN) {
        int i = act == AMOTION_EVENT_ACTION_DOWN ? 0 : ai, id = AMotionEvent_getPointerId(e, (size_t)i) & 31;
        int c = ctl_at(AMotionEvent_getX(e, (size_t)i), AMotionEvent_getY(e, (size_t)i), W, H);
        g_ptr_ctl[id] = c + 1;
        if (c >= 0 && OV_CTLS[c].kind == OV_MENU) { atomic_store(&g_menu_t, mono_ns()); dm_haptics_android_tap(); menu_grab(id, &OV_CTLS[c], AMotionEvent_getX(e, (size_t)i), AMotionEvent_getY(e, (size_t)i), W, H); }
        if (!atomic_exchange(&g_overlay, 1) && !atomic_load(&g_pads)) dm_haptics_android_device(-1);   // keep vibration on a used controller that is still attached
    }
    uint64_t btn = 0; int32_t lx = 0, ly = 0, rx = 0, ry = 0; float kn[2][2] = {{0, 0}, {0, 0}}; int open = 0, held[2] = {0, 0};
    dm_touch t[16]; int n = 0;
    float pic[4] = {0, 0, 1, 1}; if (dm_picture_rect) dm_picture_rect(pic); if (pic[2] <= 0 || pic[3] <= 0) pic[2] = pic[3] = 1;   // gfx_vk_present.c: the picture inside the window
    for (size_t i = 0; i < pc; i++) {
        int id = AMotionEvent_getPointerId(e, i) & 31;
        int lifted = act == AMOTION_EVENT_ACTION_UP || act == AMOTION_EVENT_ACTION_CANCEL || (act == AMOTION_EVENT_ACTION_POINTER_UP && (int)i == ai);
        float x = AMotionEvent_getX(e, i), y = AMotionEvent_getY(e, i);
        int c = g_ptr_ctl[id] - 1;
        if (lifted) {
            if (c >= 0 && OV_CTLS[c].kind == OV_MENU) {   // a tap opens the menu; a drag leaves the button where it is
                atomic_store(&g_menu_t, 0);
                if (id == g_drag.id && g_drag.moved) { settings_save(); float mx = 0, my = 0, ms; dm_overlay_custom(dm_overlay_layout(), c, &mx, &my, &ms); LOG("[overlay] menu button moved to %.3f, %.3f", mx, my); }
                else open = act != AMOTION_EVENT_ACTION_CANCEL;
                if (id == g_drag.id) g_drag.id = -1;
            }
            g_ptr_ctl[id] = 0; continue;
        }
        if (c < 0) { if (n < 16) { t[n].id = (uint32_t)id & 15; t[n].x = (x / W - pic[0]) / pic[2]; t[n].y = (y / H - pic[1]) / pic[3]; n++; } continue; }   // relative to the game's picture
        const ov_ctl *k = &OV_CTLS[c];
        if (k->kind == OV_MENU) { if (id == g_drag.id) menu_drag(k, x, y, W, H); continue; }
        float b[4]; ov_box(k, W, H, b);
        float dx = (x - b[0]) / b[2], dy = (y - b[1]) / b[2], m = sqrtf(dx * dx + dy * dy);   // in the control's half widths (a stick's or the d-pad's radius)
        if (k->kind == OV_BUTTON) btn |= ov_button_bits(OV_CTLS, k, x, y, W, H);
        else if (k->kind == OV_DPAD) {
            if (m > 0.25f) { float a = atan2f(dy, dx); int s = (int)lroundf(a / (3.14159265f / 4)) & 7;   // 8 directions, 0 = right, clockwise (y grows downward)
                static const uint64_t dir[8] = {DM_BTN_RIGHT, DM_BTN_RIGHT | DM_BTN_DOWN, DM_BTN_DOWN, DM_BTN_DOWN | DM_BTN_LEFT, DM_BTN_LEFT, DM_BTN_LEFT | DM_BTN_UP, DM_BTN_UP, DM_BTN_UP | DM_BTN_RIGHT};
                btn |= dir[s]; }
        } else {
            if (m > 1) { dx /= m; dy /= m; }
            kn[k->kind == OV_STICK_R][0] = dx; kn[k->kind == OV_STICK_R][1] = dy; held[k->kind == OV_STICK_R] = 1;   // the knob follows the finger (to the ring)
            int32_t sx = (int32_t)(dx * DM_STICK_MAX), sy = (int32_t)(-dy * DM_STICK_MAX);
            if (k->kind == OV_STICK_L) { lx = sx; ly = sy; } else { rx = sx; ry = sy; }
        }
    }
    uint64_t previous = atomic_exchange(&g_touch_btn, btn);
    uint64_t down = btn & ~previous, up = previous & ~btn; int64_t now = mono_ns();
    uint64_t game_btn = btn;
    if (dm_program_index() == 1 && pad_labels()) {
        if ((btn & ~DM_BTN_B) || lx || ly || rx || ry) {
            atomic_store(&g_sonic_xbox_intro_a_assist, 0);
        } else if (down & DM_BTN_B) {
            int rem = atomic_load(&g_sonic_xbox_intro_a_assist);
            if (rem > 0) {
                atomic_compare_exchange_strong(&g_sonic_xbox_intro_a_assist, &rem, rem - 1);
                atomic_store(&g_sonic_xbox_intro_a_touch, 1);
                LOG("[input] routed Sonic intro A touch with PLUS");
            }
        }
        if (atomic_load(&g_sonic_xbox_intro_a_touch)) {
            if (btn & DM_BTN_B) game_btn |= DM_BTN_PLUS;
            else atomic_store(&g_sonic_xbox_intro_a_touch, 0);
        }
    } else {
        atomic_store(&g_sonic_xbox_intro_a_touch, 0);
    }
    for (int b = 0; b < 16; b++) { if (down >> b & 1) atomic_store(&g_press_t[b], now); else if (up >> b & 1) atomic_store(&g_press_t[b], 0); }
    if (down) dm_haptics_android_tap();   // a tick for each button (or d-pad direction) the finger reaches
    for (int s = 0; s < 2; s++) for (int a = 0; a < 2; a++) atomic_store(&g_knob[s][a], (int)(kn[s][a] * 10000));
    for (int s = 0; s < 2; s++) if (!held[s]) atomic_store(&g_stick_t[s], 0); else if (!atomic_load(&g_stick_t[s])) atomic_store(&g_stick_t[s], now);
    dm_input_set(game_btn, lx, ly, rx, ry);
    dm_touch_set(t, n);
    if (open) menu_open(-1);
}
static void pad_mark_used(int32_t device, int p) {   // p: the player its input goes to (pad_player)
    g_pad_used = 1;
    atomic_store(&g_pad_in, device);
    // The touch gamepad and the game's rumble are player 1's as the game sees it: player 1's own input, and in a one-player game every player's, which hle_hid.c merges into
    // player 1 (dm_player_seen_as). Another player's input (or a controller's with no player) leaves them as they are: after player 1's controller went, player 1 plays on
    // touch, and player 2's presses used to hide those controls (PR #238 review)
    if (p < 0 || dm_player_seen_as(p) != 0) return;
    if (atomic_exchange(&g_overlay, 0)) dm_overlay_redraw();
    if (atomic_load(&g_set_labels) < 0 && device >= 0 && device != atomic_load(&g_auto_pad_dev)) {
        atomic_store(&g_auto_pad_dev, device);
        int st = pad_dev_style_now(device);
        if (st >= 0 && st != pad_style()) pad_apply_style(st, 0, "auto-detected controller");
    }
    dm_haptics_android_device(device);   // the game's rumble goes to player 1's controller
}
static int handle_event(AInputEvent *e) {
    int32_t src = AInputEvent_getSource(e), type = AInputEvent_getType(e);
    if (type == AINPUT_EVENT_TYPE_KEY) {
        if (atomic_load(&g_tx_on)) return tx_key(e);   // the text entry takes every key while it is open
        int32_t k = AKeyEvent_getKeyCode(e), down = AKeyEvent_getAction(e) == AKEY_EVENT_ACTION_DOWN;
        if (k == AKEYCODE_BACK || k == AKEYCODE_BUTTON_MODE || k == AKEYCODE_MENU) {   // the menu, both ways (Back would otherwise finish the activity, and the game with it)
            if (down && AKeyEvent_getRepeatCount(e) == 0) { if (atomic_load(&g_menu)) menu_close(); else menu_open(k == AKEYCODE_BACK ? -1 : 0); }
            return 1;
        }
        uint64_t bit = key_bit(k);
        if (!bit) {   // the rest: the system's. A controller's key nothing maps is logged once, so a new controller's menu key can be found
            static uint8_t seen[64];
            if ((src & AINPUT_SOURCE_GAMEPAD) == AINPUT_SOURCE_GAMEPAD && down && k >= 0 && k < 512 && !(seen[k >> 3] >> (k & 7) & 1)) {
                seen[k >> 3] |= (uint8_t)(1 << (k & 7)); LOG("[input] controller key %d (device %d): not mapped", k, AInputEvent_getDeviceId(e)); }
            return 0;
        }
        int id = AInputEvent_getDeviceId(e);
        pthread_mutex_lock(&g_slot_mu); int p = pad_player(id, src, down); pthread_mutex_unlock(&g_slot_mu);   // (a release takes no player either)
        if (down) pad_mark_used(id, p);   // a release after a touch must not hide the controls again
        if (atomic_load(&g_menu)) { if (down && AKeyEvent_getRepeatCount(e) == 0) menu_key(bit); return 1; }
        if (p < 0) return 1;
        pthread_mutex_lock(&g_slot_mu);
        if (down) g_btn[p] |= bit; else if (AKeyEvent_getAction(e) == AKEY_EVENT_ACTION_UP) g_btn[p] &= ~bit;
        dm_pad_players(pad_slot_mask(&g_slots) | 1); pad_publish(p); pthread_mutex_unlock(&g_slot_mu); return 1;
    }
    if (atomic_load(&g_tx_on) && ((src & AINPUT_SOURCE_JOYSTICK) == AINPUT_SOURCE_JOYSTICK || (src & AINPUT_SOURCE_GAMEPAD) == AINPUT_SOURCE_GAMEPAD)) {
        // the d-pad (reported as a hat on Retroid and many Android handhelds) or the left stick moves the text-entry highlight on edge transitions, as the pause menu uses the hat; touch taps the keys (tx_touch)
        static float thx, thy;
        float hx = AMotionEvent_getAxisValue(e, AMOTION_EVENT_AXIS_HAT_X, 0), hy = AMotionEvent_getAxisValue(e, AMOTION_EVENT_AXIS_HAT_Y, 0);
        float sx = AMotionEvent_getAxisValue(e, AMOTION_EVENT_AXIS_X, 0), sy = AMotionEvent_getAxisValue(e, AMOTION_EVENT_AXIS_Y, 0);
        float x = fabsf(sx) > fabsf(hx) ? sx : hx, y = fabsf(sy) > fabsf(hy) ? sy : hy;
        int dx = 0, dy = 0;
        if (y < -0.5f && thy >= -0.5f) dy = -1; else if (y > 0.5f && thy <= 0.5f) dy = 1;
        if (x < -0.5f && thx >= -0.5f) dx = -1; else if (x > 0.5f && thx <= 0.5f) dx = 1;
        thx = x; thy = y;
        if (dx || dy) { pthread_mutex_lock(&g_tx_mu); g_tx.sel = ov_kb_move(g_tx.sel, dx, dy); pthread_mutex_unlock(&g_tx_mu); tx_changed(); }
        return 1;
    }
    if ((src & AINPUT_SOURCE_JOYSTICK) == AINPUT_SOURCE_JOYSTICK || (src & AINPUT_SOURCE_GAMEPAD) == AINPUT_SOURCE_GAMEPAD) {
        float axes[8] = {
            AMotionEvent_getAxisValue(e, AMOTION_EVENT_AXIS_X, 0), AMotionEvent_getAxisValue(e, AMOTION_EVENT_AXIS_Y, 0),
            AMotionEvent_getAxisValue(e, AMOTION_EVENT_AXIS_Z, 0), AMotionEvent_getAxisValue(e, AMOTION_EVENT_AXIS_RZ, 0),
            AMotionEvent_getAxisValue(e, AMOTION_EVENT_AXIS_LTRIGGER, 0), AMotionEvent_getAxisValue(e, AMOTION_EVENT_AXIS_RTRIGGER, 0),
            AMotionEvent_getAxisValue(e, AMOTION_EVENT_AXIS_HAT_X, 0), AMotionEvent_getAxisValue(e, AMOTION_EVENT_AXIS_HAT_Y, 0),
        };
        if (axes[2] == 0 && axes[3] == 0) {
            axes[2] = AMotionEvent_getAxisValue(e, AMOTION_EVENT_AXIS_RX, 0);
            axes[3] = AMotionEvent_getAxisValue(e, AMOTION_EVENT_AXIS_RY, 0);
        }
        if (axes[4] == 0) axes[4] = AMotionEvent_getAxisValue(e, AMOTION_EVENT_AXIS_BRAKE, 0);
        if (axes[5] == 0) axes[5] = AMotionEvent_getAxisValue(e, AMOTION_EVENT_AXIS_GAS, 0);
        // Idle reports still release game inputs, but only a mapped axis outside its dead zone takes over from touch, or takes a player.
        int id = AInputEvent_getDeviceId(e), live = axis(axes[0]) || axis(axes[1]) || axis(axes[2]) || axis(axes[3]) || pad_axis_buttons(axes);
        pthread_mutex_lock(&g_slot_mu); int p = pad_player(id, src, live); pthread_mutex_unlock(&g_slot_mu);
        if (live) pad_mark_used(id, p);
        if (atomic_load(&g_menu)) {   // the hat moves the selection
            static float hx, hy; float x = axes[6], y = axes[7];
            if (y < -0.5f && hy >= -0.5f) menu_key(DM_BTN_UP); else if (y > 0.5f && hy <= 0.5f) menu_key(DM_BTN_DOWN);
            if (x < -0.5f && hx >= -0.5f) menu_key(DM_BTN_LEFT); else if (x > 0.5f && hx <= 0.5f) menu_key(DM_BTN_RIGHT);
            hx = x; hy = y; return 1;
        }
        if (p < 0) return 1;   // a controller with no player: its idle reports have nothing to release (given to player 1, they let go of player 1's stick)
        pthread_mutex_lock(&g_slot_mu); memcpy(g_ax[p], axes, sizeof g_ax[p]);
        dm_pad_players(pad_slot_mask(&g_slots) | 1); pad_publish(p); pthread_mutex_unlock(&g_slot_mu); return 1;
    }
    if ((src & AINPUT_SOURCE_TOUCHSCREEN) == AINPUT_SOURCE_TOUCHSCREEN) { touch_event(e); return 1; }
    return 0;
}
static int on_input(int fd, int events, void *data) {
    (void)fd; (void)events; (void)data;
    AInputEvent *e;
    while (g_queue && AInputQueue_getEvent(g_queue, &e) >= 0) {
        // no preDispatch: the app shows no soft keyboard (the text entry draws its own), and the IME's pre-dispatch swallowed a keyboard's letter keys
        AInputQueue_finishEvent(g_queue, e, handle_event(e));
    }
    return 1;
}
static void ext_touch_drain(void) {
    pthread_mutex_lock(&g_ext_touch_mu);
    ext_touch *item = g_ext_touch_head; g_ext_touch_head = g_ext_touch_tail = NULL;
    pthread_mutex_unlock(&g_ext_touch_mu);
    while (item) { ext_touch *next = item->next; if (dm_external_active() && item->epoch == atomic_load(&g_external_epoch)) handle_event((AInputEvent *)item->event); g_input_release(item->event); free(item); item = next; }
}
// ---- shaking the device: the controller is shaken (DM_BTN_SHAKE: its six-axis sensor, hle_hid.c; Super Mario Odyssey's cap throw) ----
// The accelerometer at 60 Hz on the input thread's looper (no permission needed): gravity is followed by a slow low-pass (about 0.8 s), and a sample whose acceleration beyond it
// exceeds DM_SHAKE_G (1.5 G by default; env.txt overrides) is a hit. The controller is shaken until 120 ms after the last hit: a flick is one shake (the host finishes it as a whole
// cycle) and shaking on keeps it going. It goes through player 1's controller path, so it adds to the on-screen gamepad and a controller alike. Off while the app is in the background
// ---- the device's motion: player 1's six-axis sensor turns as the device does (dm_motion_set, hle_hid.c), as the Joy-Cons turn with the console in handheld mode (aiming
// by motion: The Legend of Zelda: Tears of the Kingdom's bow). The gyroscope at 200 Hz (the Switch sensor's rate) with the latest accelerometer sample, in the screen's frame
// (x right, y to the top edge, z out of the screen: Android gives them in the device's natural orientation, so they turn with the display's rotation, read through JNI every
// 250 ms because a 180-degree flip in sensorLandscape sends no configuration change), angular velocity in revolutions / s and gravity's direction in G (the opposite sign of
// Android's). The same mapping as yuzu's Android front end (EmulationActivity: rotation 270 = (y, -x, z), 90 = (-y, x, z); yuzu divides by 6 for 2 pi). DM_MOTION=0 turns it off
// (the sensor at rest, as before); DM_MOTION_LOG=1 logs the mapped values once a second. Off in the background with the accelerometer
static ASensorEventQueue *g_sq; static const ASensor *g_accel, *g_gyro;
static void shake_sensor(int on) {
    if (!g_sq || !g_accel) return;
    // the rate goes with the registration: enableSensor + setEventRate left it at the default 200 ms on the Y700 (dumpsys sensorservice), too slow for a flick.
    // 200 Hz with the gyroscope (its samples carry the latest acceleration), 60 Hz for shaking alone
    if (on) ASensorEventQueue_registerSensor(g_sq, g_accel, g_gyro ? 5000 : 16667, 0); else ASensorEventQueue_disableSensor(g_sq, g_accel);
    if (g_gyro) { if (on) ASensorEventQueue_registerSensor(g_sq, g_gyro, 5000, 0); else ASensorEventQueue_disableSensor(g_sq, g_gyro); }
}
static JNIEnv *g_ienv; static jobject g_display; static jmethodID g_mRotation;   // the input thread's JNI: Display.getRotation
static int g_rot;   // the display's rotation, Surface.ROTATION_0..270 = 0..3
static void rotation_start(void) {
    JavaVM *vm = g_act ? g_act->vm : NULL; JNIEnv *E;
    if (!vm || (*vm)->AttachCurrentThread(vm, &E, NULL) != JNI_OK) { LOG("[RED] front end: the input thread cannot attach to the Java VM: motion keeps rotation 0"); return; }
    jclass cA = (*E)->GetObjectClass(E, g_act->clazz); jmethodID mWm = (*E)->GetMethodID(E, cA, "getWindowManager", "()Landroid/view/WindowManager;");
    jobject wm = mWm ? (*E)->CallObjectMethod(E, g_act->clazz, mWm) : NULL; if (jx(E) || !wm) { LOG("[RED] front end: no WindowManager: motion keeps rotation 0"); return; }
    jclass cWm = (*E)->FindClass(E, "android/view/WindowManager"), cD = (*E)->FindClass(E, "android/view/Display");
    jmethodID mDisp = cWm ? (*E)->GetMethodID(E, cWm, "getDefaultDisplay", "()Landroid/view/Display;") : NULL; if (jx(E) || !mDisp || !cD) return;
    jobject d = (*E)->CallObjectMethod(E, wm, mDisp); g_mRotation = (*E)->GetMethodID(E, cD, "getRotation", "()I"); if (jx(E) || !d || !g_mRotation) return;
    g_display = (*E)->NewGlobalRef(E, d); g_ienv = E;
}
static void rotation_poll(int64_t now) {
    static int64_t next; static int first = 1;
    if (!g_display || now < next) return;
    next = now + 250000000;
    int r = (*g_ienv)->CallIntMethod(g_ienv, g_display, g_mRotation); if (jx(g_ienv)) return;
    if ((r & 3) != g_rot || first) LOG("front end: display rotation %d degrees: motion axes follow it", (r & 3) * 90);
    g_rot = r & 3; first = 0;
}
static void motion_feed(const ASensorEvent *e, const double acc[3]) {   // a gyroscope sample with the latest acceleration (device frame, m/s^2) → the host
    static int log = -1; static int64_t logged;
    if (log < 0) { const char *v = getenv("DM_MOTION_LOG"); log = v && atoi(v) > 0; }
    rotation_poll(e->timestamp);
    double g[3] = {e->vector.x, e->vector.y, e->vector.z}, a[3] = {acc[0], acc[1], acc[2]};
    // device (natural orientation) → screen: 90 = (-y, x), 180 = (-x, -y), 270 = (y, -x); z stays
    for (double *v = g; v; v = v == g ? a : NULL) { double x = v[0], y = v[1];
        switch (g_rot) { case 1: v[0] = -y; v[1] = x; break; case 2: v[0] = -x; v[1] = -y; break; case 3: v[0] = y; v[1] = -x; break; default: break; } }
    float fa[3], fg[3];
    for (int i = 0; i < 3; i++) { fg[i] = (float)(g[i] / (2 * M_PI)); fa[i] = (float)(-a[i] / ASENSOR_STANDARD_GRAVITY); }
    dm_motion_set(fa, fg, e->timestamp);
    if (log && e->timestamp - logged >= 1000000000) { logged = e->timestamp;
        LOG("front end: motion (rotation %d) acc %+.2f %+.2f %+.2f G, gyro %+.3f %+.3f %+.3f rev/s", g_rot * 90, fa[0], fa[1], fa[2], fg[0], fg[1], fg[2]); }
}
// Opt in only after checking the game's raw-motion gestures on the target device.
// The default keeps the verified automatic Shake path, including on gyro devices.
static int motion_raw(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("DM_MOTION_RAW"); on = e && atoi(e) > 0; }
    return on;
}
static int on_sensor(int fd, int events, void *data) {
    (void)fd; (void)events; (void)data;
    static double thr = -1.0, gx, gy, gz, peak, acc[3] = {0, 0, ASENSOR_STANDARD_GRAVITY}; static int64_t last = -1, prev_t; static int init;
    if (thr < 0.0) { const char *e = getenv("DM_SHAKE_G"); thr = (e && *e && atof(e) <= 0.0) ? 1e9 : (e && atof(e) > 0 ? atof(e) : 1.5); }
    ASensorEvent ev[16]; ssize_t n;
    while ((n = ASensorEventQueue_getEvents(g_sq, ev, 16)) > 0) for (ssize_t i = 0; i < n; i++) {
        if (ev[i].type == ASENSOR_TYPE_GYROSCOPE) { motion_feed(&ev[i], acc); continue; }
        if (ev[i].type != ASENSOR_TYPE_ACCELEROMETER) continue;
        acc[0] = ev[i].acceleration.x; acc[1] = ev[i].acceleration.y; acc[2] = ev[i].acceleration.z;
        // Opt-in raw motion keeps a flick's measured direction instead of the fixed
        // DM_BTN_SHAKE waveform. Without a gyroscope the shake fallback stays active.
        if (g_gyro && motion_raw()) continue;
        double x = ev[i].acceleration.x / ASENSOR_STANDARD_GRAVITY, y = ev[i].acceleration.y / ASENSOR_STANDARD_GRAVITY, z = ev[i].acceleration.z / ASENSOR_STANDARD_GRAVITY;
        if (!init) { gx = x; gy = y; gz = z; init = 1; prev_t = ev[i].timestamp; }
        double dx = x - gx, dy = y - gy, dz = z - gz, g = sqrt(dx * dx + dy * dy + dz * dz);
        // gravity's low-pass: 0.02 a sample at 60 Hz, about 0.8 s, whatever the rate (200 Hz with the gyroscope)
        double dt = (double)(ev[i].timestamp - prev_t) / 1e9, k = 1 - exp(-(dt > 0 && dt < 0.5 ? dt : 1 / 60.0) / 0.825); prev_t = ev[i].timestamp;
        gx += (x - gx) * k; gy += (y - gy) * k; gz += (z - gz) * k;
        if (g > thr) { if (last < 0) peak = 0; last = ev[i].timestamp; peak = fmax(peak, g); }
        int on = last >= 0 && ev[i].timestamp - last < 120000000;
        if (!on && last >= 0) { LOG("front end: device shaken (peak %.1f G)", peak); last = -1; }
        uint64_t want = on ? DM_BTN_SHAKE : 0;
        if (want != g_shake_btn) { g_shake_btn = want; pthread_mutex_lock(&g_slot_mu); pad_publish(0); pthread_mutex_unlock(&g_slot_mu); }
    }
    return 1;
}
static void shake_start(void) {
    const char *e = getenv("DM_SHAKE_G"), *mo = getenv("DM_MOTION");
    int motion_off = (mo && !atoi(mo));
    int shake_off = (e && *e && atof(e) <= 0.0);
    if (motion_off && shake_off) {
        g_accel = NULL; g_gyro = NULL; g_sq = NULL;
        LOG("front end: DM_MOTION=0 and DM_SHAKE_G=0: IMU sensors disabled");
        return;
    }
    ASensorManager *m = ASensorManager_getInstanceForPackage(NULL);
    g_accel = m ? ASensorManager_getDefaultSensor(m, ASENSOR_TYPE_ACCELEROMETER) : NULL;
    if (!g_accel) { LOG("front end: no accelerometer, shaking the device does nothing"); return; }
    g_sq = ASensorManager_createEventQueue(m, g_ilooper, 2, on_sensor, NULL);
    if (!motion_off) {
        g_gyro = ASensorManager_getDefaultSensor(m, ASENSOR_TYPE_GYROSCOPE);
        if (g_gyro) { rotation_start(); LOG("front end: the device's gyroscope (%s) moves the controller's six-axis sensor", ASensor_getName(g_gyro)); }
        else LOG("front end: no gyroscope: using accelerometer-only shake");
    } else LOG("front end: DM_MOTION=0: using accelerometer-only shake");
    if (g_gyro && motion_raw()) LOG("front end: DM_MOTION_RAW=1: raw device motion without automatic shake override");
    else if (shake_off) LOG("front end: DM_SHAKE_G=0: automatic shake disabled");
    else LOG("front end: shaking the device shakes the controller (threshold %.2f G)", e && atof(e) > 0 ? atof(e) : 1.5);
    shake_sensor(!atomic_load(&g_bg));
}
static void *input_thread(void *a) {
    (void)a; JNIEnv *E;
    pthread_setname_np(pthread_self(), "input");
    extern __attribute__((weak)) void dm_perf_guest_thread(void);
    if (dm_perf_guest_thread) dm_perf_guest_thread();
    if (g_vm && (*g_vm)->AttachCurrentThread(g_vm, &E, NULL) == JNI_OK) {   // for pad_key_now and pad_dev_kind; InputDevice.getDevice and getName are needed, getDescriptor is optional
        jclass c = (*E)->FindClass(E, "android/view/InputDevice");
        if (!jx(E) && c) {
            g_in_get = (*E)->GetStaticMethodID(E, c, "getDevice", "(I)Landroid/view/InputDevice;"); jx(E);
            g_in_desc = (*E)->GetMethodID(E, c, "getDescriptor", "()Ljava/lang/String;"); jx(E);
            g_in_name = (*E)->GetMethodID(E, c, "getName", "()Ljava/lang/String;"); jx(E);
            g_in_src = (*E)->GetMethodID(E, c, "getSources", "()I"); jx(E);   // pad_dev_kind: without these the event's source decides
            g_in_virt = (*E)->GetMethodID(E, c, "isVirtual", "()Z"); jx(E);
            g_in_ven = (*E)->GetMethodID(E, c, "getVendorId", "()I"); jx(E);
            if (g_in_get && g_in_name) g_in_cls = (*E)->NewGlobalRef(E, c);
            (*E)->DeleteLocalRef(E, c);
        }
    }
    g_ilooper = ALooper_prepare(0);
    shake_start();
    uint64_t prev = 0, latched = 0, sample = 0; int64_t since = 0;
    for (;;) {
        ALooper_pollOnce(latched ? 10 : -1, NULL, NULL, NULL);
        ext_touch_drain();
        if (!dm_external_active()) { prev = latched = 0; atomic_store(&g_ext_presses, 0); atomic_store(&g_ext_touch_enabled, 0); continue; }
        if (atomic_load(&g_ext_touch_enabled)) continue;
        int toggle = atomic_exchange(&g_ext_menu, 0);
        if (toggle & 1) { if (atomic_load(&g_menu)) menu_close(); else menu_open(0); }
        uint64_t b = atomic_load(&g_ext_buttons), presses = atomic_exchange(&g_ext_presses, 0);
        if (atomic_load(&g_menu)) { uint64_t down = (b & ~prev) | presses; latched = 0; for (int i = 0; i < 16; i++) if (down & (1ull << i)) menu_key(1ull << i); dm_input_set(0, 0, 0, 0, 0); }
        else {
            int64_t elapsed = mono_ns() - since;
            if (latched && ((elapsed >= 20000000 && dm_input_samples() != sample) || elapsed >= 100000000)) latched = 0;
            if (presses) { latched |= presses; sample = dm_input_samples(); since = mono_ns(); }
            dm_input_set(b | latched, atomic_load(&g_ext_lx), atomic_load(&g_ext_ly), atomic_load(&g_ext_rx), atomic_load(&g_ext_ry));
        }
        prev = b;
    }
    return NULL;
}
static void on_queue_created(ANativeActivity *a, AInputQueue *q) { (void)a; g_queue = q; while (!g_ilooper) usleep(1000); AInputQueue_attachLooper(q, g_ilooper, 1, on_input, NULL); }
static void on_queue_destroyed(ANativeActivity *a, AInputQueue *q) { (void)a; AInputQueue_detachLooper(q); g_queue = NULL; }

// ---- the host ----
int main(int argc, char **argv);   // dm/host/main.c
void dm_oe_set_launch_param(int prev_program, const void *param, size_t n);
static int g_program_index;
static int g_companion_data;
int dm_program_index(void) { return g_program_index; }
int dm_front_execute_program(int index, const void *param, size_t n) {
    if (index < 0 || index > 1 || !g_act || !g_act->vm) return 0;
    JNIEnv *env = NULL;
    int attached = 0;
    if ((*g_act->vm)->GetEnv(g_act->vm, (void **)&env, JNI_VERSION_1_6) != JNI_OK) {
        if ((*g_act->vm)->AttachCurrentThread(g_act->vm, &env, NULL) != JNI_OK) return 0;
        attached = 1;
    }
    size_t plen = n > 4096 ? 4096 : n;
    jbyteArray jparam = NULL;
    if (param && plen > 0) {
        jparam = (*env)->NewByteArray(env, (jsize)plen);
        if (jparam) (*env)->SetByteArrayRegion(env, jparam, 0, (jsize)plen, (const jbyte *)param);
    }
    jclass cls = (*env)->GetObjectClass(env, g_act->clazz);
    jmethodID method = cls ? (*env)->GetMethodID(env, cls, "openCompanionProgram", "(I[BI)Z") : NULL;
    jboolean started = method ? (*env)->CallBooleanMethod(env, g_act->clazz, method, (jint)index, jparam, (jint)g_program_index) : JNI_FALSE;
    if ((*env)->ExceptionCheck(env)) { (*env)->ExceptionClear(env); started = JNI_FALSE; }
    if (jparam) (*env)->DeleteLocalRef(env, jparam);
    if (cls) (*env)->DeleteLocalRef(env, cls);
    if (attached) (*g_act->vm)->DetachCurrentThread(g_act->vm);
    LOG("[switch-trace] dm_front_execute_program result: started=%d index=%d from=%d", (int)started, index, g_program_index);
    if (started) {
        LOG("[oe] starting program %d (from %d, param %zu bytes)", index, g_program_index, plen);
        dm_perf_gpu_release();
        usleep(250000);   // let UI thread finish startActivity/finish/onPause Binder IPC cleanly before exiting
        _exit(0);
    }
    return 0;
}
static void *host_thread(void *a) {
    (void)a;
    extern __attribute__((weak)) void dm_perf_guest_thread(void);
    if (dm_perf_guest_thread) dm_perf_guest_thread();
    char mods[600]; snprintf(mods, sizeof mods, "%s/mods", g_root);
    if (g_companion_data) snprintf(mods, sizeof mods, "%s/program1/mods", g_root);
    char *argv[] = {"dmhost", mods, NULL};
    atomic_store(&g_running, 1);
    int rc = main(2, argv);
    LOG("[switch-trace] host_thread main() returned %d (program=%d)", rc, g_program_index);
    dm_perf_gpu_release();   // the game ended itself: the device-wide KGSL property outlives the process (perf_android.c)
    _exit(rc);
}
static void env_file(const char *path) {   // KEY=VALUE per line (# comments): switches without rebuilding, as the iOS app's Documents/env.txt
    FILE *f = fopen(path, "r"); char line[1024];
    if (!f) return;
    while (fgets(line, sizeof line, f)) {
        char *e = line + strlen(line); while (e > line && (e[-1] == '\n' || e[-1] == '\r' || e[-1] == ' ')) *--e = 0;
        if (!line[0] || line[0] == '#') continue;
        char *eq = strchr(line, '='); if (!eq) continue; *eq = 0; setenv(line, eq + 1, 0);
    }
    fclose(f);
}
// ---- a RomFS outside the app's files folder (env.txt's DM_ROMFS, written by porter install --romfs-at: a game dump another app also reads, a folder on the SD card). The app
// reads it only with All files access (the appop MANAGE_EXTERNAL_STORAGE, Android 11 on) or, on Android 10, READ_EXTERNAL_STORAGE in the legacy storage view: mkapk.py asks
// for both and porter grants them over adb. Without it scoped storage gives the app none of the files another app made there, and the game would fail somewhere in its
// boot with nothing that says why: the app says so in the log, opens Android's page for the switch and ends (not yet seen on a device: the check is from Android's rules) ----
static void open_access_page(ANativeActivity *act, int sdk) {   // the app's All files access switch (Android 10: its app info page, where its permissions are)
    JNIEnv *E = act->env; jobject a = act->clazz; char uri[300];
    do {
        jclass cA = (*E)->GetObjectClass(E, a); jmethodID mPkg = (*E)->GetMethodID(E, cA, "getPackageName", "()Ljava/lang/String;");
        jstring pkg = mPkg ? (*E)->CallObjectMethod(E, a, mPkg) : NULL; if (jx(E) || !pkg) break;
        const char *pc = (*E)->GetStringUTFChars(E, pkg, NULL); snprintf(uri, sizeof uri, "package:%s", pc ? pc : ""); if (pc) (*E)->ReleaseStringUTFChars(E, pkg, pc);
        jclass cU = (*E)->FindClass(E, "android/net/Uri"); jmethodID mParse = cU ? (*E)->GetStaticMethodID(E, cU, "parse", "(Ljava/lang/String;)Landroid/net/Uri;") : NULL; if (jx(E) || !mParse) break;
        jobject u = (*E)->CallStaticObjectMethod(E, cU, mParse, (*E)->NewStringUTF(E, uri)); if (jx(E) || !u) break;
        jclass cI = (*E)->FindClass(E, "android/content/Intent"); jmethodID mNew = cI ? (*E)->GetMethodID(E, cI, "<init>", "(Ljava/lang/String;Landroid/net/Uri;)V") : NULL; if (jx(E) || !mNew) break;
        jmethodID mStart = (*E)->GetMethodID(E, cA, "startActivity", "(Landroid/content/Intent;)V"); if (jx(E) || !mStart) break;
        const char *pages[] = {sdk >= 30 ? "android.settings.MANAGE_APP_ALL_FILES_ACCESS_PERMISSION" : "android.settings.APPLICATION_DETAILS_SETTINGS", "android.settings.APPLICATION_DETAILS_SETTINGS"};
        for (int i = 0; i < 2; i++) {   // a device without the first page (ActivityNotFoundException) gets the app's info page
            jobject it = (*E)->NewObject(E, cI, mNew, (*E)->NewStringUTF(E, pages[i]), u);
            if (!jx(E) && it) { (*E)->CallVoidMethod(E, a, mStart, it); if (!jx(E)) { LOG("RomFS: opened Android's page %s for the app", pages[i]); return; } }
        }
    } while (0);
    LOG("[RED] RomFS: Android's All files access page could not be opened: open it by hand (Settings > Apps > the game)");
}
static int romfs_readable(ANativeActivity *act, int sdk) {   // 0: the game cannot read its RomFS, and the app ends
    const char *r = getenv("DM_ROMFS"), *own[] = {g_root, act->internalDataPath}; char rr[4096], orr[4096];
    const char *rp = r && realpath(r, rr) ? rr : r;   // canonical paths: /sdcard/… is the /storage/emulated/0/… Android names the files folder by
    for (int i = 0; i < 2; i++) { const char *o = own[i] && realpath(own[i], orr) ? orr : own[i]; size_t n = o ? strlen(o) : 0;
        if (!rp || (n && !strncmp(rp, o, n) && (rp[n] == '/' || !rp[n]))) return 1; }   // the app's own folders need no permission
    JNIEnv *E = act->env; jclass c; jmethodID m; int ok = -1;   // -1: not known
    if (sdk >= 30) { c = (*E)->FindClass(E, "android/os/Environment"); m = c ? (*E)->GetStaticMethodID(E, c, "isExternalStorageManager", "()Z") : NULL; if (m) ok = (*E)->CallStaticBooleanMethod(E, c, m) ? 1 : 0; }
    else { jstring s = (*E)->NewStringUTF(E, "android.permission.READ_EXTERNAL_STORAGE"); c = (*E)->GetObjectClass(E, act->clazz);
           m = s ? (*E)->GetMethodID(E, c, "checkSelfPermission", "(Ljava/lang/String;)I") : NULL; if (m) ok = (*E)->CallIntMethod(E, act->clazz, m, s) == 0; }   // PERMISSION_GRANTED
    if (jx(E)) ok = -1;
    const char *what = sdk >= 30 ? "All files access" : "the storage permission (READ_EXTERNAL_STORAGE)";
    if (!ok) {
        LOG("[RED] RomFS: %s is outside the app's files folder, and the app does not have %s, so the game cannot read its files there: the game is not started. "
            "Allow it on the device (%s), or install again with porter install, which grants it over adb; the app opens that page and ends",
            r, what, sdk >= 30 ? "Settings > Apps > the game > All files access" : "Settings > Apps > the game > Permissions > Files and media");
        open_access_page(act, sdk); return 0;
    }
    if (ok < 0) LOG("[RED] RomFS: %s is outside the app's files folder, and whether the app has %s is not known (a Java call failed): starting the game anyway", r, what);
    struct stat st; int e = stat(r, &st) ? errno : S_ISDIR(st.st_mode) ? 0 : ENOTDIR;
    if (e) { LOG("[RED] RomFS: %s is not there (errno=%d): an SD card that is not in, or a folder moved or renamed; porter install --romfs-at <folder> points the app at it "
                 "(--romfs-at app: back into the files folder). The game is not started", r, e); return 0; }
    LOG("RomFS: %s, outside the app's files folder (%s granted)", r, what);
    return 1;
}
static long sxsg_cpu_max_mhz(void) {
    long hi = 0;
    long n = sysconf(_SC_NPROCESSORS_CONF);
    if (n > 32) n = 32;
    for (long c = 0; c < n; c++) {
        char p[96];
        snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%ld/cpufreq/cpuinfo_max_freq", c);
        FILE *f = fopen(p, "r");
        if (f) {
            long khz = 0;
            if (fscanf(f, "%ld", &khz) == 1 && khz / 1000 > hi) hi = khz / 1000;
            fclose(f);
        }
    }
    return hi;
}
static uint64_t sxsg_sys_ram_mb(void) {
#if defined(_SC_PHYS_PAGES) && defined(_SC_PAGE_SIZE)
    long pages = sysconf(_SC_PHYS_PAGES), psz = sysconf(_SC_PAGE_SIZE);
    if (pages > 0 && psz > 0) return ((uint64_t)pages * (uint64_t)psz) >> 20;
#endif
    return 8192ull;
}


static int front_external_media_dir(ANativeActivity *act, char *out, size_t cap) {
    if (!act || !act->env || !act->clazz || !out || cap == 0) return 0;
    JNIEnv *env = act->env;
    int ok = 0;
    jclass ac = (*env)->GetObjectClass(env, act->clazz);
    jobjectArray dirs = NULL;
    jobject dir0 = NULL;
    jclass fc = NULL;
    jstring jpath = NULL;
    if (ac) {
        jmethodID mid = (*env)->GetMethodID(env, ac, "getExternalMediaDirs", "()[Ljava/io/File;");
        if (!(*env)->ExceptionCheck(env) && mid) {
            dirs = (jobjectArray)(*env)->CallObjectMethod(env, act->clazz, mid);
            if ((*env)->ExceptionCheck(env)) { (*env)->ExceptionClear(env); dirs = NULL; }
        } else if ((*env)->ExceptionCheck(env)) {
            (*env)->ExceptionClear(env);
        }
    }
    if (dirs && (*env)->GetArrayLength(env, dirs) > 0) {
        dir0 = (*env)->GetObjectArrayElement(env, dirs, 0);
        if ((*env)->ExceptionCheck(env)) { (*env)->ExceptionClear(env); dir0 = NULL; }
    }
    if (dir0) {
        fc = (*env)->GetObjectClass(env, dir0);
        if (fc) {
            jmethodID mkdirs = (*env)->GetMethodID(env, fc, "mkdirs", "()Z");
            if (!(*env)->ExceptionCheck(env) && mkdirs) {
                (void)(*env)->CallBooleanMethod(env, dir0, mkdirs);
                if ((*env)->ExceptionCheck(env)) (*env)->ExceptionClear(env);
            } else if ((*env)->ExceptionCheck(env)) {
                (*env)->ExceptionClear(env);
            }
            jmethodID get_path = (*env)->GetMethodID(env, fc, "getAbsolutePath", "()Ljava/lang/String;");
            if (!(*env)->ExceptionCheck(env) && get_path) {
                jpath = (jstring)(*env)->CallObjectMethod(env, dir0, get_path);
                if ((*env)->ExceptionCheck(env)) { (*env)->ExceptionClear(env); jpath = NULL; }
            } else if ((*env)->ExceptionCheck(env)) {
                (*env)->ExceptionClear(env);
            }
        }
    }
    if (jpath) {
        const char *utf = (*env)->GetStringUTFChars(env, jpath, NULL);
        if (utf) {
            size_t len = strlen(utf);
            if (len > 0 && len < cap) {
                memcpy(out, utf, len + 1);
                ok = 1;
            }
            (*env)->ReleaseStringUTFChars(env, jpath, utf);
        }
        if ((*env)->ExceptionCheck(env)) (*env)->ExceptionClear(env);
    }
    if (jpath) (*env)->DeleteLocalRef(env, jpath);
    if (fc) (*env)->DeleteLocalRef(env, fc);
    if (dir0) (*env)->DeleteLocalRef(env, dir0);
    if (dirs) (*env)->DeleteLocalRef(env, dirs);
    if (ac) (*env)->DeleteLocalRef(env, ac);
    return ok;
}

// 1: selected app-owned game path, 0: configured storage unavailable,
// -1: Java hook absent (other NativeActivity builds retain their old root).
static int front_game_data_root(ANativeActivity *act, char *out, size_t cap) {
    JNIEnv *env = act->env;
    if (!env || !act->clazz || !out || !cap) return -1;
    jclass cls = (*env)->GetObjectClass(env, act->clazz);
    if (!cls) { if ((*env)->ExceptionCheck(env)) (*env)->ExceptionClear(env); return -1; }
    jmethodID method = (*env)->GetMethodID(env, cls, "gameDataPath", "()Ljava/lang/String;");
    if (!method || (*env)->ExceptionCheck(env)) {
        if ((*env)->ExceptionCheck(env)) (*env)->ExceptionClear(env);
        (*env)->DeleteLocalRef(env, cls);
        return -1;
    }
    jstring path = (jstring)(*env)->CallObjectMethod(env, act->clazz, method);
    int ok = 0;
    if (!(*env)->ExceptionCheck(env) && path) {
        const char *utf = (*env)->GetStringUTFChars(env, path, NULL);
        if (utf) { size_t n = strlen(utf); if (n && n < cap) { memcpy(out, utf, n + 1); ok = 1; }
                   (*env)->ReleaseStringUTFChars(env, path, utf); }
    }
    if ((*env)->ExceptionCheck(env)) (*env)->ExceptionClear(env);
    if (path) (*env)->DeleteLocalRef(env, path);
    (*env)->DeleteLocalRef(env, cls);
    return ok;
}

static int mod_cmp_str(const void *a, const void *b) {
    return strcmp(*(const char *const *)a, *(const char *const *)b);
}
static int mod_is_dir(const char *path) {
    struct stat st;
    return !stat(path, &st) && S_ISDIR(st.st_mode);
}
static void mods_init(const char *root_dir) {
    if (!root_dir || !*root_dir) return;
    char mods_dir[600], cfg_path[620];
    snprintf(mods_dir, sizeof mods_dir, "%s/romfs_mods", root_dir);
    mkdir(mods_dir, 0755);
    snprintf(cfg_path, sizeof cfg_path, "%s/mods.txt", mods_dir);

    char *disabled[128]; int ndis = 0;
    FILE *cf = fopen(cfg_path, "r");
    if (cf) {
        char line[512];
        while (fgets(line, sizeof line, cf)) {
            char *nl = line + strcspn(line, "\r\n"); *nl = 0;
            char *eq = strchr(line, '=');
            if (!eq || line[0] == '#') continue;
            *eq = 0;
            if (atoi(eq + 1) == 0 && line[0] && ndis < 128) disabled[ndis++] = strdup(line);
        }
        fclose(cf);
    }

    DIR *d = opendir(mods_dir);
    if (!d) { for (int i = 0; i < ndis; i++) free(disabled[i]); return; }
    char *names[128]; int nn = 0;
    struct dirent *de;
    while ((de = readdir(d)) != NULL && nn < 128) {
        if (de->d_name[0] == '.') continue;
        char cand[900]; snprintf(cand, sizeof cand, "%s/%s", mods_dir, de->d_name);
        if (mod_is_dir(cand)) names[nn++] = strdup(de->d_name);
    }
    closedir(d);
    if (nn > 1) qsort(names, (size_t)nn, sizeof names[0], mod_cmp_str);

    char overlay[4096] = "", aoc_overlay[4096] = "";
    size_t pos = 0, apos = 0;
    int active = 0;
    for (int i = 0; i < nn; i++) {
        int off = 0;
        for (int j = 0; j < ndis; j++) if (!strcmp(disabled[j], names[i])) { off = 1; break; }
        if (off) continue;
        char base[900], resolved[960];
        snprintf(base, sizeof base, "%s/%s", mods_dir, names[i]);
        static const char *const subs[] = {
            "atmosphere/contents/01005EA01C0FC000/romfs",
            "atmosphere/contents/01005ea01c0fc000/romfs",
            "atmosphere/contents/01005EA01C0FC001/romfs",
            "atmosphere/contents/01005ea01c0fc001/romfs",
            "romfs", "RomFS", "main", "image"
        };
        strlcpy(resolved, base, sizeof resolved);
        for (size_t k = 0; k < sizeof(subs) / sizeof(subs[0]); k++) {
            char sub[960]; snprintf(sub, sizeof sub, "%s/%s", base, subs[k]);
            if (mod_is_dir(sub)) { strlcpy(resolved, sub, sizeof resolved); break; }
        }
        size_t rlen = strlen(resolved);
        if (pos + rlen + 2 < sizeof overlay) {
            if (pos > 0) overlay[pos++] = ':';
            memcpy(overlay + pos, resolved, rlen);
            pos += rlen;
            overlay[pos] = 0;
            active++;
            LOG("[mods] active RomFS mod: %s -> %s", names[i], resolved);
        }
        size_t blen = strlen(base);
        if (apos + blen + 2 < sizeof aoc_overlay) {
            if (apos > 0) aoc_overlay[apos++] = ':';
            memcpy(aoc_overlay + apos, base, blen);
            apos += blen;
            aoc_overlay[apos] = 0;
        }
    }
    if (pos > 0) {
        const char *prev = getenv("DM_ROMFS_OVERLAY");
        if (prev && *prev) {
            size_t plen = strlen(prev);
            if (pos + plen + 2 < sizeof overlay) {
                overlay[pos++] = ':';
                memcpy(overlay + pos, prev, plen);
                pos += plen;
                overlay[pos] = 0;
            }
        }
        setenv("DM_ROMFS_OVERLAY", overlay, 1);
        LOG("[mods] %d mod(s) mounted into DM_ROMFS_OVERLAY", active);
    }
    if (apos > 0) {
        const char *aprev = getenv("DM_AOC_OVERLAY");
        if (aprev && *aprev) {
            size_t plen = strlen(aprev);
            if (apos + plen + 2 < sizeof aoc_overlay) {
                aoc_overlay[apos++] = ':';
                memcpy(aoc_overlay + apos, aprev, plen);
                apos += plen;
                aoc_overlay[apos] = 0;
            }
        }
        setenv("DM_AOC_OVERLAY", aoc_overlay, 1);
    }
    atomic_store(&g_mods_active_count, active);
    for (int i = 0; i < nn; i++) free(names[i]);
    for (int i = 0; i < ndis; i++) free(disabled[i]);
}
__attribute__((visibility("default"))) void ANativeActivity_onCreate(ANativeActivity *act, void *saved, size_t saved_size) {
    (void)saved; (void)saved_size;
    g_act = act;
    int sdk; { AConfiguration *cfg = AConfiguration_new(); AConfiguration_fromAssetManager(cfg, act->assetManager); g_dpi = AConfiguration_getDensity(cfg); sdk = AConfiguration_getSdkVersion(cfg); AConfiguration_delete(cfg); }
    act->callbacks->onNativeWindowCreated = on_window_created; act->callbacks->onNativeWindowDestroyed = on_window_destroyed;
    act->callbacks->onInputQueueCreated = on_queue_created; act->callbacks->onInputQueueDestroyed = on_queue_destroyed;
    act->callbacks->onPause = on_pause; act->callbacks->onResume = on_resume; act->callbacks->onWindowFocusChanged = on_window_focus; act->callbacks->onDestroy = on_destroy;
    ANativeActivity_setWindowFlags(act, AWINDOW_FLAG_KEEP_SCREEN_ON | AWINDOW_FLAG_FULLSCREEN, 0);
    static int started; if (started++) return;   // a second onCreate (configuration change) keeps the running game
    JNIEnv *env = act->env;
    jclass activity_class = (*env)->GetObjectClass(env, act->clazz);
    if (activity_class) {
        g_audio_menu_method = (*env)->GetMethodID(env, activity_class, "openAudioMenu", "()V");
        if ((*env)->ExceptionCheck(env)) { (*env)->ExceptionClear(env); g_audio_menu_method = NULL; }
        g_driver_picker_method = (*env)->GetMethodID(env, activity_class, "openDriverPicker", "()V");
        if ((*env)->ExceptionCheck(env)) { (*env)->ExceptionClear(env); g_driver_picker_method = NULL; }
        g_update_picker_method = (*env)->GetMethodID(env, activity_class, "openUpdatePicker", "()V");
        if ((*env)->ExceptionCheck(env)) { (*env)->ExceptionClear(env); g_update_picker_method = NULL; }
        g_dlc_picker_method = (*env)->GetMethodID(env, activity_class, "openDlcPicker", "()V");
        if ((*env)->ExceptionCheck(env)) { (*env)->ExceptionClear(env); g_dlc_picker_method = NULL; }
        g_lsfg_picker_method = (*env)->GetMethodID(env, activity_class, "openLsfgPicker", "()V");
        if ((*env)->ExceptionCheck(env)) { (*env)->ExceptionClear(env); g_lsfg_picker_method = NULL; }
        g_mods_picker_method = (*env)->GetMethodID(env, activity_class, "openModManager", "()V");
        if ((*env)->ExceptionCheck(env)) { (*env)->ExceptionClear(env); g_mods_picker_method = NULL; }
    }
    if (activity_class) (*env)->DeleteLocalRef(env, activity_class);
    snprintf(g_internal_dir, sizeof g_internal_dir, "%s", act->internalDataPath ? act->internalDataPath : "");
    int root_result = front_game_data_root(act, g_root, sizeof g_root);
    if (root_result == 0) {
        __android_log_print(ANDROID_LOG_ERROR, "dmhost", "Selected game storage is unavailable");
        started = 0;
        ANativeActivity_finish(act);
        return;
    }
    if (root_result < 0)
        snprintf(g_root, sizeof g_root, "%s", act->externalDataPath ? act->externalDataPath : act->internalDataPath);
    if (!front_external_media_dir(act, g_log_dir, sizeof g_log_dir) || access(g_log_dir, W_OK | X_OK) != 0)
        snprintf(g_log_dir, sizeof g_log_dir, "%s", g_root);
    char p[700]; char prev[720];
    snprintf(p, sizeof p, "%s/log.txt", g_log_dir); snprintf(prev, sizeof prev, "%s/log.prev.txt", g_log_dir); rename(p, prev);
    if (!freopen(p, "w", stderr)) {
        if (strcmp(g_log_dir, g_root) != 0) {
            snprintf(g_log_dir, sizeof g_log_dir, "%s", g_root);
            snprintf(p, sizeof p, "%s/log.txt", g_log_dir); snprintf(prev, sizeof prev, "%s/log.prev.txt", g_log_dir); rename(p, prev);
        }
        if (!freopen(p, "w", stderr)) __android_log_print(ANDROID_LOG_ERROR, "dmhost", "cannot write %s", p);
    }
    setvbuf(stderr, NULL, _IOLBF, 0);
    struct timespec session_time = {0};
    clock_gettime(CLOCK_REALTIME, &session_time);
    LOG("[session] pid=%d started_ms=%lld", (int)getpid(),
        (long long)session_time.tv_sec * 1000 + session_time.tv_nsec / 1000000);
    setenv("DM_ROOT", g_root, 1);
    { char aoc_dir[1024]; snprintf(aoc_dir, sizeof aoc_dir, "%s/aoc", g_root); setenv("DM_AOC_DIR", aoc_dir, 0); }
    snprintf(p, sizeof p, "%s/RomFS", g_root); setenv("DM_ROMFS", p, 0);
    snprintf(p, sizeof p, "%s/save", act->internalDataPath); mkdir(p, 0700); setenv("DM_SAVE", p, 0);
    snprintf(p, sizeof p, "%s/temp", act->internalDataPath); mkdir(p, 0700); setenv("DM_TEMP", p, 0);
    snprintf(p, sizeof p, "%s/shaders.dmsv", g_root); setenv("DM_VK_SHADERS", p, 0);
    snprintf(p, sizeof p, "%s/env.txt", g_root); env_file(p);
#ifdef DM_THERM_PROF_DEFAULT
    setenv("DM_THERM_PROF", "1", 0);
#endif
    if ((DM_GAME_PROGRAM_ID & ~0xfffull) == 0x01005EA01C0FC000ull) {
        setenv("DM_VK_ZEROCOPY_LAZY", "1", 0);
        setenv("DM_VK_LRZ_TOUCH", "0", 0);
        setenv("DM_VK_SETSPLIT", "1", 0);
        // Resolve the default after Vulkan selects the physical device; Android EGL properties can be missing or stale.
        if (!getenv("DM_VK_FAST_CLEAR")) setenv("DM_VK_FAST_CLEAR", "auto", 0);
        setenv("DM_VK_DROP_UNUSED_DEP", "1", 0);
        setenv("DM_VK_DYN_SSBO", "1", 0);
        setenv("DM_VK_ORDER_KEEP", "2", 0);
        setenv("DM_VK_NARROW_OP_BARRIER", "1", 0);
        setenv("DM_VK_CB_DRAWS", "0", 0);
        setenv("DM_VK_FDZ", "0", 0);
        setenv("DM_VK_BC_DRAW", "2", 0);
        setenv("DM_ADAPTIVE_FPS", "0", 0);
        // SXSG keeps the selected/game frame rate; temperature-based pacing is opt-in for other profiles.
        setenv("DM_THERMAL_PACE", "0", 1);
        setenv("DM_NVN_CPU_TEX2D_FIRST_USE", "1", 0);
        int mid_adreno = !is_mali_device() && !is_xclipse_device() && sxsg_cpu_max_mhz() > 0 && sxsg_cpu_max_mhz() < 2600;
        setenv("DM_GPU_TURBO", mid_adreno ? "auto" : "0", 0);
        setenv("DM_PIN_REPLAY", "perf", 0);
        setenv("DM_PIN_GUEST", "perf", 0);
        setenv("DM_NVN_ASYNC", "1", 0);
        // Keep compute shaders in FP32: HE2 compute writes world-space debris/skinning buffers and runs slower in mixed FP16 on Adreno.
        setenv("DM_VK_FP16_CS", "0", 0);
        setenv("DM_SXS_FAST_SSSS", "1", 0);
        setenv("DM_SXS_FAST_AO", "1", 0);
        // Fast read-only RomFS directory fd + one-time entry count caching (reduces CRI CPK/PAC open latency).
        setenv("DM_FS_RO_DIRFD", "1", 0);
        setenv("DM_FS_RO_DIRCOUNT_ONCE", "1", 0);
        if (sxsg_sys_ram_mb() <= 4608ull) {
            setenv("DM_VK_SWAP_IMAGES", "2", 0);
            setenv("DM_VK_SUB_SLOTS", "3", 0);   // fewer in-flight Vulkan submissions on 4 GB devices
            setenv("DM_VK_PQ_MAX", "1", 0);
            setenv("DM_VK_MEMLOG", "10", 0);
        } else {
            setenv("DM_VK_SWAP_IMAGES", "3", 0);
            setenv("DM_VK_PQ_MAX", "2", 0);
        }
        setenv("DM_MOTION", "0", 0);
        setenv("DM_SHAKE_G", "0", 0);
    }
    { g_program_index = (int)(DM_GAME_PROGRAM_ID & 0xfffu);
      int prev_prog = -1;
      size_t lp_logged = 0;
      // FindClass from this native callback can use the system class loader, which
      // cannot see app classes on Android. Read the explicit program index, previous
      // program index, and optional launch parameter passed in the launch Intent;
      // ProgramActivity runs in process :program1.
      jclass ac = (*env)->GetObjectClass(env, act->clazz);
      jmethodID get_intent = ac ? (*env)->GetMethodID(env, ac, "getIntent", "()Landroid/content/Intent;") : NULL;
      jobject intent = get_intent ? (*env)->CallObjectMethod(env, act->clazz, get_intent) : NULL;
      jclass ic = intent ? (*env)->GetObjectClass(env, intent) : NULL;
      jmethodID get_extra = ic ? (*env)->GetMethodID(env, ic, "getIntExtra", "(Ljava/lang/String;I)I") : NULL;
      jmethodID get_bytes = ic ? (*env)->GetMethodID(env, ic, "getByteArrayExtra", "(Ljava/lang/String;)[B") : NULL;
      jstring key = get_extra ? (*env)->NewStringUTF(env, "dm_program_id") : NULL;
      if (key) {
          jint requested = (*env)->CallIntMethod(env, intent, get_extra, key, g_program_index);
          if (!(*env)->ExceptionCheck(env) && (requested == 0 || requested == 1)) g_program_index = requested;
          (*env)->DeleteLocalRef(env, key);
      }
      jstring prev_key = get_extra ? (*env)->NewStringUTF(env, "dm_prev_program") : NULL;
      if (prev_key) {
          jint pv = (*env)->CallIntMethod(env, intent, get_extra, prev_key, -1);
          if (!(*env)->ExceptionCheck(env) && (pv == 0 || pv == 1)) prev_prog = pv;
          (*env)->DeleteLocalRef(env, prev_key);
      }
      jbyteArray lp_arr = NULL;
      jstring lp_key = get_bytes ? (*env)->NewStringUTF(env, "dm_launch_param") : NULL;
      if (lp_key) {
          lp_arr = (jbyteArray)(*env)->CallObjectMethod(env, intent, get_bytes, lp_key);
          if ((*env)->ExceptionCheck(env)) { (*env)->ExceptionClear(env); lp_arr = NULL; }
          (*env)->DeleteLocalRef(env, lp_key);
      }
      if (lp_arr) {
          jsize lp_len = (*env)->GetArrayLength(env, lp_arr);
          jbyte *lp_bytes = lp_len > 0 ? (*env)->GetByteArrayElements(env, lp_arr, NULL) : NULL;
          if (lp_bytes && lp_len > 0) {
              lp_logged = (size_t)lp_len;
              dm_oe_set_launch_param(prev_prog, lp_bytes, lp_logged);
          } else {
              dm_oe_set_launch_param(prev_prog, NULL, 0);
          }
          if (lp_bytes) (*env)->ReleaseByteArrayElements(env, lp_arr, lp_bytes, JNI_ABORT);
          (*env)->DeleteLocalRef(env, lp_arr);
      } else {
          dm_oe_set_launch_param(prev_prog, NULL, 0);
      }
      if ((*env)->ExceptionCheck(env)) (*env)->ExceptionClear(env);
      if (ic) (*env)->DeleteLocalRef(env, ic);
      if (intent) (*env)->DeleteLocalRef(env, intent);
      if (ac) (*env)->DeleteLocalRef(env, ac);
      if ((DM_GAME_PROGRAM_ID & ~0xfffull) == 0x01005EA01C0FC000ull) {
          long max_mhz = sxsg_cpu_max_mhz();
          int low_clock = max_mhz > 0 && max_mhz < 2600;
          if (!low_clock && sysconf(_SC_NPROCESSORS_ONLN) >= 8 && sxsg_sys_ram_mb() > 6656ull) {
              setenv("DM_VK_MT_REPLAY", "1", 0);
          }
          if (g_program_index == 1) {
              // Sonic Generations (HE1 forward renderer): relax fragment math to FP16 on mid/low SoCs and all Arm Mali GPUs
              // (incl. Mali-G720 for 2x Valhall ALU & lower register pressure), while flagship Adreno keeps FP32.
              setenv("DM_VK_FP16", (low_clock || is_mali_device()) ? "1" : "0", 0);
              // Sonic Generations: 15-worker-thread engine + 2-texture NVN swapchain.
              // Short spin handoff on flagship SoCs avoids futex stalls without overheating; mid/low SoCs sleep at once.
              setenv("DM_SVC_SPIN", low_clock ? "0" : "1", 0);
              setenv("DM_SVC_SPIN_US", low_clock ? "0" : "8", 0);
          } else {
              // Shadow Generations: MRT-only fragment FP16 preserves ARK cannon HDR headroom while compute stays in FP32.
              setenv("DM_VK_FP16", "2", 0);
              // Shadow Generations: 30 worker threads — disable SVC busy-spin.
              setenv("DM_SVC_SPIN", "0", 0);
              setenv("DM_SVC_SPIN_US", "0", 0);
          }
          // Apply priority-to-QoS mapping and tightened yield/spin backoff to both Sonic and Shadow.
          setenv("DM_QOS_MAP", "1", 0);
          setenv("DM_YIELD_BACKOFF", "250:300", 0);
          setenv("DM_SPIN_POLL", "300", 0);
          LOG("SXSG CPU max %ld MHz (%s): spin=%s/%s qos_map=%s pin_guest=%s lrz=%s cb_draws=%s pq_max=%s turbo=%s fp16=%s fp16_cs=%s motion=%s shake=%s order_keep=%s narrow_op_bar=%s",
              max_mhz, low_clock ? "mid/low" : "flagship",
              getenv("DM_SVC_SPIN") ? getenv("DM_SVC_SPIN") : "1",
              getenv("DM_SVC_SPIN_US") ? getenv("DM_SVC_SPIN_US") : "0",
              getenv("DM_QOS_MAP") ? getenv("DM_QOS_MAP") : "0",
              getenv("DM_PIN_GUEST") ? getenv("DM_PIN_GUEST") : "0",
              getenv("DM_VK_LRZ_TOUCH") ? getenv("DM_VK_LRZ_TOUCH") : "1",
              getenv("DM_VK_CB_DRAWS") ? getenv("DM_VK_CB_DRAWS") : "128",
              getenv("DM_VK_PQ_MAX") ? getenv("DM_VK_PQ_MAX") : "4",
              getenv("DM_GPU_TURBO") ? getenv("DM_GPU_TURBO") : "0",
              getenv("DM_VK_FP16") ? getenv("DM_VK_FP16") : "1",
              getenv("DM_VK_FP16_CS") ? getenv("DM_VK_FP16_CS") : "1",
              getenv("DM_MOTION") ? getenv("DM_MOTION") : "1",
              getenv("DM_SHAKE_G") ? getenv("DM_SHAKE_G") : "1.5",
              getenv("DM_VK_ORDER_KEEP") ? getenv("DM_VK_ORDER_KEEP") : "0",
              getenv("DM_VK_NARROW_OP_BARRIER") ? getenv("DM_VK_NARROW_OP_BARRIER") : "0");
      }
      // A standalone Program 1 APK and a companion bundled under program1/ both use the same host.
      char id[32]; snprintf(id, sizeof id, "%016llx", (unsigned long long)((DM_GAME_PROGRAM_ID & ~0xfffull) | (unsigned)g_program_index)); setenv("DM_PROGRAM_ID", id, 1);
      LOG("[program] Activity selected ExecuteProgram %d (%s, prev=%d, param=%zu B)", g_program_index, id, prev_prog, lp_logged);
      g_companion_data = g_program_index == 1 && (DM_GAME_PROGRAM_ID & 0xfffu) == 0;
      if (g_companion_data) {
          const char *const paths[] = {"mods/main.patched.bin", "RomFS", "shaders.dmsv"};
          for (size_t i = 0; i < sizeof paths / sizeof paths[0]; i++) {
              snprintf(p, sizeof p, "%s/program1/%s", g_root, paths[i]);
              if (access(p, R_OK) != 0) {
                  LOG("[program] Sonic data unavailable: %s", p);
                  g_quit = 1;
                  return;
              }
          }
          snprintf(p, sizeof p, "%s/program1/RomFS", g_root);
          setenv("DM_ROMFS", p, 1);
          snprintf(p, sizeof p, "%s/program1/shaders.dmsv", g_root);
          setenv("DM_VK_SHADERS", p, 1);
      }
    }
    { const char *e = getenv("DM_MENU_BUTTON"); if (e && *e && !atoi(e)) { atomic_store(&g_menu_btn, 0); LOG("[overlay] DM_MENU_BUTTON=0: no menu button (Back opens the menu)"); } }
#ifdef DM_RELEASE
    unsetenv("DM_CTL");   // a release build takes no remote key presses (the control file is a development tool)
#endif
    // the save manager's requests (saves_android.c), before the host mounts the save: an import chosen in the menu or pushed by porter, an export porter asks for
    if (dm_saves_start(g_root)) { LOG("[saves] the request asked the app to end: the game is not started"); g_quit = 1; return; }
    if (!romfs_readable(act, sdk)) { g_quit = 1; return; }   // after the save manager's requests, which need no RomFS
    mods_init(g_root);
    settings_load(); front_apply_display_mode_ui(act, atomic_load(&g_want_display_hz));
    front_call_game_activity_fps(act, (float)(atomic_load(&g_want_display_hz) > 65 ? 120 : 60));
    graphics_diagnostics_start(); dm_haptics_android_start(act, atomic_load(&g_set_rumble)); dm_lan_android_start(act);
    g_vm = act->vm;
    { pthread_t w; if (!pthread_create(&w, NULL, pad_watch, act->vm)) pthread_detach(w); }
    { pthread_t w; if (!pthread_create(&w, NULL, temp_watch, act->vm)) pthread_detach(w); }
    { const char *tp = getenv("DM_THERM_PROF");
      if (tp && atoi(tp) > 0) {
          setenv("DM_VK_PASS_TIMES", "1", 0);
          setenv("DM_VK_PASS_SPIKE", "15", 0);
          pthread_t w;
          if (!pthread_create(&w, NULL, therm_prof_thread, act->vm)) pthread_detach(w);
          LOG("[therm-prof] enabled (5 s interval, therm_prof.tsv + DM_VK_PASS_TIMES=%s)",
              getenv("DM_VK_PASS_TIMES") ? getenv("DM_VK_PASS_TIMES") : "0");
      } }
    LOG("NX2A host on Android: files %s, logs %s, RomFS %s, saves %s", g_root, g_log_dir, getenv("DM_ROMFS"), act->internalDataPath);
    pthread_t t; pthread_create(&t, NULL, input_thread, NULL); pthread_detach(t);
    // The game's main thread: a 16 MB stack mapped here and handed over whole (pthread_attr_setstack), so the range pthread_getattr_np reports, which
    // svcQueryMemory gives the game as its main thread stack (hle_svc.c), is exactly mapped memory: IL2CPP's garbage collector scans that range from
    // its bottom, and with bionic's own stack the bottom of the reported range was not readable (SIGSEGV at main+0x2a59b4). A guard page sits below it.
    size_t ssz = 16 << 20, guard = 64 << 10;
    uint8_t *stk = mmap(NULL, ssz + guard, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    pthread_attr_t at; pthread_attr_init(&at);
    if (stk != MAP_FAILED) { mprotect(stk, guard, PROT_NONE); pthread_attr_setstack(&at, stk + guard, ssz); } else pthread_attr_setstacksize(&at, ssz);
    if (pthread_create(&t, &at, host_thread, NULL)) LOG("[RED] cannot start the host thread"); else pthread_detach(t);
    pthread_attr_destroy(&at);
}
