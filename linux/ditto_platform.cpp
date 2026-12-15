// DittoSR on Linux: the shared parts common.cpp gives the Windows build (the log, dittosr.ini and the settings, the
// stats, the config), with the same keys and defaults and without the Windows API. The log and the ini sit next to the
// shared object. There are no toggle/reload keys here (nothing polls a keyboard): dittosr.ini is read at start and
// reloaded when a provider is told to (ditto_request_reload), which a host may do when the file changes.
#include <dlfcn.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <map>
#include <mutex>
#include <string>

#include "dittosr.h"

DittoConfig g_cfg;
DittoStats g_stats;
volatile long g_reqToggle, g_reqCompare;
volatile long g_reqReload, g_menuChanged;
char g_dir[260];
void (*g_settingsOverride)(DittoSettings &s);
bool (*g_settingsSave)(const DittoSettings &s, const char *key);
static std::mutex g_sMu;   // (g_cfg.s: the dispatch's thread and a configure call's)
static std::mutex g_logMu;
static char g_logName[32] = "dittosr";
static FILE *g_log;

// ---- the log: <dir>/<name>.log, one line a write ----
void ditto_log(const char *fmt, ...) {
    std::lock_guard<std::mutex> lk(g_logMu);
    if (!g_log) {
        char p[sizeof g_dir + 64];
        snprintf(p, sizeof p, "%s%s.log", g_dir, g_logName);
        g_log = fopen(p, "w");
        if (!g_log) return;
    }
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    struct tm lt;
    localtime_r(&ts.tv_sec, &lt);
    fprintf(g_log, "%02d:%02d:%02d.%03d ", lt.tm_hour, lt.tm_min, lt.tm_sec, (int)(ts.tv_nsec / 1000000));
    va_list a;
    va_start(a, fmt);
    vfprintf(g_log, fmt, a);
    va_end(a);
    fflush(g_log);
}

// ---- dittosr.ini: a section / key map, read whole (the same keys and defaults as common.cpp's GetPrivateProfile calls)
namespace {

std::string trim(const std::string &s) {
    size_t a = s.find_first_not_of(" \t\r\n"), b = s.find_last_not_of(" \t\r\n");
    return a == std::string::npos ? std::string() : s.substr(a, b - a + 1);
}

std::string lower(std::string s) {
    for (char &c : s) c = (char)tolower((unsigned char)c);
    return s;
}

struct Ini {
    std::map<std::string, std::string> kv;  // ("section\nkey" -> value)

    explicit Ini(const std::string &path) {
        FILE *f = fopen(path.c_str(), "rb");
        if (!f) return;
        std::string text, line;
        char b[4096];
        size_t n;
        while ((n = fread(b, 1, sizeof b, f)) > 0) text.append(b, n);
        fclose(f);
        std::string section;
        size_t i = 0;
        while (i <= text.size()) {
            size_t e = text.find('\n', i);
            if (e == std::string::npos) e = text.size();
            line = text.substr(i, e - i), i = e + 1;
            std::string t = trim(line);
            if (t.empty() || t[0] == '#' || t[0] == ';') continue;
            if (t.front() == '[' && t.back() == ']') {
                section = lower(trim(t.substr(1, t.size() - 2)));
                continue;
            }
            size_t eq = t.find('=');
            if (eq == std::string::npos) continue;
            std::string key = lower(trim(t.substr(0, eq)));
            std::string val = trim(t.substr(eq + 1));
            // (a trailing comment on its own, as GetPrivateProfileString reads it)
            for (size_t k = 1; k < val.size(); k++)
                if ((val[k] == ';' || val[k] == '#') && (val[k - 1] == ' ' || val[k - 1] == '\t')) {
                    val = trim(val.substr(0, k));
                    break;
                }
            kv[section + "\n" + key] = val;
        }
    }
    bool has(const char *section, const char *key) const { return kv.count(lower(section) + "\n" + lower(key)) != 0; }
    std::string str(const char *section, const char *key, const char *def) const {
        auto it = kv.find(lower(section) + "\n" + lower(key));
        return it == kv.end() ? std::string(def) : it->second;
    }
    long num(const char *section, const char *key, long def) const {
        auto it = kv.find(lower(section) + "\n" + lower(key));
        return it == kv.end() || it->second.empty() ? def : strtol(it->second.c_str(), nullptr, 0);
    }
    float flt(const char *section, const char *key, float def) const {
        auto it = kv.find(lower(section) + "\n" + lower(key));
        return it == kv.end() || it->second.empty() ? def : (float)atof(it->second.c_str());
    }
};

}  // namespace

static void load_config() {
    Ini ini(std::string(g_dir) + "dittosr.ini");
    DittoConfig &c = g_cfg;
    auto S = [&](const char *sec, const char *k, const char *d) { return ini.str(sec, k, d); };
    auto F = [&](const char *k, float d) { return ini.flt("dittosr", k, d); };
    auto I = [&](const char *k, long d) { return ini.num("dittosr", k, d); };
    c.enabled = I("enabled", 1) != 0;
    c.debug = ini.num("debug", "enabled", 0) != 0;
    c.toggleKey = c.debug ? (int)strtol(S("dittosr", "toggle_key", "0x79").c_str(), nullptr, 0) : 0;
    c.reloadKey = (int)strtol(S("dittosr", "reload_key", "0x78").c_str(), nullptr, 0);
    c.logDispatches = (int)I("log_dispatches", c.debug ? 3 : 0);
    c.logPasses = I("log_passes", 0) != 0;
    DittoSettings s;
    s.frameWeight = F("frame_weight", s.frameWeight);
    s.frameWeightOverride = I("frame_weight_override", s.frameWeightOverride) != 0;
    s.alphaRest = F("alpha_rest", s.alphaRest);
    s.conf = F("conf", s.conf);
    s.gammaRest = F("gamma_rest", s.gammaRest);
    if (s.gammaRest <= 0.0f) s.gammaRest = DittoSettings().gammaRest;  // (0: the default, as before it had a slider)
    s.width = F("width", s.width);
    s.react = F("react", s.react);
    s.reactiveScale = F("reactive_scale", s.reactiveScale);
    s.exposureScale = F("exposure_scale", s.exposureScale);
    s.jitterSignX = F("jitter_sign_x", s.jitterSignX);
    s.jitterSignY = F("jitter_sign_y", s.jitterSignY);
    s.mvSign = F("mv_sign", s.mvSign);
    s.motionGamma = F("motion_gamma", s.motionGamma);
    s.motionShare = F("motion_share", s.motionShare);
    s.motionMinMax = F("motion_minmax", s.motionMinMax);
    s.sharpness = F("sharpness", s.sharpness);
    s.changeScale = F("change_scale", s.changeScale);
    s.shareFar = F("share_far", s.shareFar);
    s.shareNear = F("share_near", s.shareNear);
    s.encodePower = F("encode_power", s.encodePower);
    s.motionNear = F("motion_near", s.motionNear);
    s.splitClip = F("split_clip", s.splitClip);
    s.history10 = (int)I("history_10bit", s.history10);
    s.fp16 = (int)I("fp16", s.fp16);
    s.autoReactive = F("auto_reactive", s.autoReactive);
    s.stabStep = F("stab_step", s.stabStep);
    s.antiShimmer = F("anti_shimmer", s.antiShimmer);
    s.tempBox = I("temporal_clip_box", s.tempBox) != 0;
    s.upThinLock = I("up_thin_lock", s.upThinLock) != 0;
    s.linBlend = (int)I("linear_blend", s.linBlend);
    if (s.linBlend < 0 || s.linBlend > 4) s.linBlend = 0;
    s.historySharpen = F("history_sharpen", s.historySharpen);
    s.depthStab = F("depth_stab", s.depthStab);
    s.depthStabFrom = F("depth_stab_from", s.depthStabFrom);
    s.fusedSharpen = F("fused_sharpen", s.fusedSharpen);
    s.sharpenMode = (int)I("sharpen_mode", s.sharpenMode);
    if (s.sharpenMode < 0 || s.sharpenMode > 2) s.sharpenMode = 0;
    s.relight = I("relight", s.relight) != 0;
    s.aoRadius = F("ao_radius", s.aoRadius), s.aoScreen = F("ao_screen", s.aoScreen);
    s.aoStrength = F("ao_strength", s.aoStrength), s.giStrength = F("gi_strength", s.giStrength);
    s.giDark = F("gi_dark", s.giDark), s.giCeiling = F("gi_ceiling", s.giCeiling);
    s.aoTemporal = I("ao_temporal", s.aoTemporal) != 0;
    s.aoSpatial = F("ao_spatial_radius", s.aoSpatial);
    s.aoMips = I("ao_mips", s.aoMips) != 0;
    s.aoBackBoost = I("ao_backface_boost", s.aoBackBoost) != 0;
    s.aoSamples = F("ao_samples", s.aoSamples);
    s.aoHalf = I("ao_half", s.aoHalf) != 0;
    s.aoResMode = (int)I("ao_resolution_mode", s.aoResMode);
    s.aoCkGiHalf = I("ao_checker_gi_half", s.aoCkGiHalf) != 0;
    s.aoCkFuse = I("ao_checker_fused_fill", s.aoCkFuse) != 0;
    s.aoFull2Pass = I("ao_full_size_two_pass", s.aoFull2Pass) != 0;
    s.aoCacao = I("ao_cacao", s.aoCacao) != 0;
    s.aoUnified = I("ao_unified_filter", s.aoUnified) != 0;
    s.aoCacaoPasses = (int)I("ao_cacao_passes", s.aoCacaoPasses);
    s.aoEmitterCos = I("ao_emitter_cosine", s.aoEmitterCos) != 0;
    s.aoBetterNormals = I("ao_better_normals", s.aoBetterNormals) != 0;
    s.aoGiWide = I("ao_gi_wide", s.aoGiWide) != 0;
    s.fgAmd = I("frame_gen_amd", s.fgAmd) != 0;
    s.aoGiFalloff = I("ao_gi_falloff", s.aoGiFalloff) != 0;
    s.aoBlueNoise = I("ao_blue_noise", s.aoBlueNoise) != 0;
    s.aoEdgeFill = I("ao_edge_fill", s.aoEdgeFill) != 0;
    s.aoAtrous = I("ao_gi_atrous", s.aoAtrous) != 0;
    s.aoGiInterleave = I("ao_gi_interleave", s.aoGiInterleave) != 0;
    s.aoFarCheap = I("ao_far_cheap", s.aoFarCheap) != 0;
    s.fxLocalExp = F("fx_local_exposure", s.fxLocalExp);
    s.aoFadeMeters = F("ao_fade_distance", s.aoFadeMeters);
    {  // (the curve: "x,y x,y ...", by x, 2 - 8 points in [0, 1]; else the line)
        char cb[256];
        snprintf(cb, sizeof cb, "%s", S("dittosr", "curve", "").c_str());
        float cx[8], cy[8];
        int n = 0, used = 0;
        const char *p = cb;
        while (n < 8 && sscanf(p, " %f , %f%n", &cx[n], &cy[n], &used) == 2) p += used, n++;
        bool ok = n >= 2;
        for (int i = 0; i < n && ok; i++)
            ok = cx[i] >= 0.0f && cx[i] <= 1.0f && cy[i] >= 0.0f && cy[i] <= 1.0f && (i == 0 || cx[i] > cx[i - 1]);
        if (ok) {
            s.curveN = n;
            for (int i = 0; i < n; i++) s.curveX[i] = cx[i], s.curveY[i] = cy[i];
        }
    }
    s.rampLo = F("ramp_lo", s.rampLo), s.rampHi = F("ramp_hi", s.rampHi);
    s.alphaSlow = F("alpha_slow", s.alphaSlow);
    c.ratio[0] = F("ratio_quality", 0.0f);
    c.ratio[1] = F("ratio_balanced", 0.0f);
    c.ratio[2] = F("ratio_performance", 0.0f);
    c.ratio[3] = F("ratio_ultra_performance", 0.0f);
    c.compareKey = (int)strtol(S("dittosr", "compare_key", "0").c_str(), nullptr, 0);
    c.menuKey = (int)strtol(S("dittosr", "menu_key", "0x76").c_str(), nullptr, 0);
    c.compare = I("compare", 0) != 0;
    c.gameSharpness = (int)I("game_sharpness", -1);
    c.frameGen = (int)I("frame_gen", 0);
    s.indicator = ini.num("debug", "indicator", ini.num("dittosr", "indicator", 0)) != 0;
    s.debugView = (int)I("debug_view", 0);
    if (g_settingsOverride) g_settingsOverride(s);
    {
        std::lock_guard<std::mutex> lk(g_sMu);
        c.s = s;
    }
    ditto_log("config: enabled %d, debug %d, sharpness %g, frame_weight %g, auto_reactive %g, ratios %g %g %g %g\n", c.enabled,
              c.debug, s.sharpness, s.frameWeight, s.autoReactive, c.ratio[0], c.ratio[1], c.ratio[2], c.ratio[3]);
}

bool ditto_poll_reload() {
    bool pressed = __atomic_exchange_n(&g_reqReload, 0, __ATOMIC_SEQ_CST) != 0;
    if (pressed) ditto_log("reload: dittosr.ini\n"), load_config();
    return pressed || __atomic_exchange_n(&g_menuChanged, 0, __ATOMIC_SEQ_CST) != 0;
}

DittoSettings ditto_settings() {
    std::lock_guard<std::mutex> lk(g_sMu);
    return g_cfg.s;
}

void ditto_set_settings(const DittoSettings &s) {
    {
        std::lock_guard<std::mutex> lk(g_sMu);
        g_cfg.s = s;
    }
    __atomic_store_n(&g_menuChanged, 1, __ATOMIC_SEQ_CST);
}

void ditto_request_reload() { __atomic_store_n(&g_reqReload, 1, __ATOMIC_SEQ_CST); }

// (the menu's Save writes dittosr.ini on Windows; no menu is built here, so there is nothing that saves)
bool ditto_save_settings() { return false; }

void ditto_stats_update(int api, uint32_t rw, uint32_t rh, uint32_t ow, uint32_t oh, bool active, bool compare, bool hasReal) {
    g_stats.api = api, g_stats.rw = rw, g_stats.rh = rh, g_stats.ow = ow, g_stats.oh = oh;
    g_stats.active = active, g_stats.compare = compare, g_stats.hasReal = hasReal;
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    g_stats.lastQpc = (int64_t)ts.tv_sec * 1000000000 + ts.tv_nsec;
}

// The shared object's own folder: the log and dittosr.ini sit next to it, as they do next to the DLL on Windows.
void ditto_init(void *module, const char *logName) {
    (void)module;
    snprintf(g_logName, sizeof g_logName, "%s", logName);
    Dl_info info;
    if (dladdr((void *)&ditto_init, &info) && info.dli_fname) {
        snprintf(g_dir, sizeof g_dir, "%s", info.dli_fname);
        char *slash = strrchr(g_dir, '/');
        if (slash) slash[1] = 0;
        else g_dir[0] = 0;
    }
    load_config();
    ditto_log("%s loaded from %s\n", DITTOSR_VERSION_NAME, g_dir);
}

// (the DLL's DllMain on Windows: the log, dittosr.ini and its defaults when the provider is loaded)
__attribute__((constructor)) static void dittosr_linux_loaded(void) { ditto_init(nullptr, "dittosr"); }
