// DittoSR as a FidelityFX API provider on Linux: a shared object exporting ffxCreateContext / ffxConfigure / ffxQuery /
// ffxDispatch / ffxDestroyContext, as the Windows DLL (ffx_dll.cpp) does for DX12 and Vulkan games. It answers the
// upscaler's part itself: Vulkan upscale contexts and their dispatches, the quality-mode and jitter queries, the version
// queries, FSR 3.1's velocity factor and reactiveness scale (DittoSR's frame weight). There is no DX12 here, no AMD DLL
// alongside and no frame generation: other effects are refused (FFX_API_RETURN_NO_PROVIDER), and a reactive mask the
// game asks to have generated is not drawn and not read (DittoSR derives its own).
#include <map>
#include <mutex>
#include <set>
#include <stdio.h>
#include <string.h>

#include "dittosr.h"
#include "dittosr_vk.h"
#include "ffx_api/ffx_api.h"
#include "ffx_api/ffx_upscale.h"
#include "ffx_api/vk/ffx_api_vk.h"

// DittoSR's provider id in the version queries ("DITTO", version 1), and the name the Windows DLL reports
// (README.md: the FSR version first, which OptiScaler reads to send FSR 3.1's settings)
static const uint64_t kVersionId = 0x00444954544f0001ull;
static const char *const kVersionName = "DittoSR (FSR 3.1.5 API) " DITTOSR_VERSION;

static std::mutex g_mu;
static std::set<void *> g_ctx;  // (the UpscaleCtx pointers a game holds)

struct UpscaleCtx {
    DittoSRVk *dittoVk = nullptr;
    DittoCreateInfo ci = {};
    uint64_t dispatches = 0;
    float velocity = -1.0f, reactiveness = -1.0f;  // (FSR 3.1's settings: -1 never set)
    float lastSharp = -1.0f, lastWeight = -1.0f;    // (the values last applied, for the log)
    uint32_t lastRw = 0, lastRh = 0, lastOw = 0, lastOh = 0, sizeLogs = 0;
    // The reactive masks the game asked to have generated: nothing draws them here, so an upscale that passes one gets no
    // reactive mask instead, and DittoSR derives its own (auto_reactive) rather than reading a stale texture.
    void *ungenerated[4] = {};
    uint32_t ungeneratedNext = 0;
    bool ungeneratedLogged = false;
    bool is_ungenerated(const void *r) const {
        if (!r) return false;
        for (void *u : ungenerated)
            if (u == r) return true;
        return false;
    }
};

// The frame weight from FSR 3.1's settings, so the presets land on DittoSR's steps (ffx_dll.cpp frame_weight_of)
static float frame_weight_of(const UpscaleCtx *c) {
    float v = c->velocity >= 0.0f ? c->velocity : 1.0f, r = c->reactiveness >= 0.0f ? c->reactiveness : 1.0f;
    if (v >= 1.0f && r >= 1.0f) return -1.0f;
    float w = v < 1.0f ? 2.0f * v : 2.0f + 2.0f * (1.0f - r);
    return w < 0.25f ? 0.25f : w > 4.0f ? 4.0f : w;
}

static UpscaleCtx *ours(ffxContext *c) {
    if (!c || !*c) return nullptr;
    return g_ctx.count(*c) ? (UpscaleCtx *)*c : nullptr;
}

static const ffxApiHeader *find_desc(const ffxApiHeader *h, ffxStructType_t type) {
    for (; h; h = h->pNext)
        if (h->type == type) return h;
    return nullptr;
}

static void log_chain(const char *what, const ffxApiHeader *h) {
    char b[512];
    int n = 0;
    for (; h && n < (int)sizeof b - 24; h = h->pNext) n += snprintf(b + n, sizeof b - n, " 0x%llx", (unsigned long long)h->type);
    b[n] = 0;
    ditto_log("%s:%s\n", what, b);
}

static void log_res(const char *name, const FfxApiResource &r) {
    if (!r.resource) return ditto_log("  %-12s none\n", name);
    ditto_log("  %-12s %ux%u (ffx fmt%u, usage 0x%x, state 0x%x)\n", name, r.description.width, r.description.height,
              r.description.format, r.description.usage, r.state);
}

// The upscaler's queries without a context (FSR 3.1's formulas) and the version ones; false: not one of them.
// ditto_ratio_from_quality and the jitter formulas are dittosr.cpp's (the D3D12 file); they are copied here so this
// build does not need <d3d12.h>.
static float ratio_from_quality(uint32_t q) {
    switch (q) {
    case FFX_UPSCALE_QUALITY_MODE_NATIVEAA: return 1.0f;
    case FFX_UPSCALE_QUALITY_MODE_QUALITY: return g_cfg.ratio[0] >= 1.0f && g_cfg.ratio[0] <= 4.0f ? g_cfg.ratio[0] : 1.5f;
    case FFX_UPSCALE_QUALITY_MODE_BALANCED: return g_cfg.ratio[1] >= 1.0f && g_cfg.ratio[1] <= 4.0f ? g_cfg.ratio[1] : 1.7f;
    case FFX_UPSCALE_QUALITY_MODE_PERFORMANCE: return g_cfg.ratio[2] >= 1.0f && g_cfg.ratio[2] <= 4.0f ? g_cfg.ratio[2] : 2.0f;
    case FFX_UPSCALE_QUALITY_MODE_ULTRA_PERFORMANCE:
        return g_cfg.ratio[3] >= 1.0f && g_cfg.ratio[3] <= 4.0f ? g_cfg.ratio[3] : 3.0f;
    default: return 0.0f;
    }
}

static int32_t jitter_phase_count(uint32_t renderWidth, uint32_t displayWidth) {
    float r = renderWidth ? (float)displayWidth / (float)renderWidth : 1.0f;
    return (int32_t)(8.0f * r * r);
}

static float halton(int32_t i, int32_t b) {
    float f = 1, r = 0;
    for (; i > 0; i /= b) f /= (float)b, r += f * (float)(i % b);
    return r;
}

static void jitter_offset(int32_t index, int32_t phaseCount, float *x, float *y) {
    if (phaseCount <= 0) phaseCount = 1;
    int32_t i = (index % phaseCount + phaseCount) % phaseCount + 1;
    if (x) *x = halton(i, 2) - 0.5f;
    if (y) *y = halton(i, 3) - 0.5f;
}

static bool own_query(ffxContext *context, ffxQueryDescHeader *desc, ffxReturnCode_t *rc) {
    *rc = FFX_API_RETURN_OK;
    switch (desc->type) {
    case FFX_API_QUERY_DESC_TYPE_UPSCALE_GETUPSCALERATIOFROMQUALITYMODE: {
        auto *q = (ffxQueryDescUpscaleGetUpscaleRatioFromQualityMode *)desc;
        float r = ratio_from_quality(q->qualityMode);
        if (r <= 0.0f) *rc = FFX_API_RETURN_ERROR_PARAMETER;
        else if (q->pOutUpscaleRatio) *q->pOutUpscaleRatio = r;
        return true;
    }
    case FFX_API_QUERY_DESC_TYPE_UPSCALE_GETRENDERRESOLUTIONFROMQUALITYMODE: {
        auto *q = (ffxQueryDescUpscaleGetRenderResolutionFromQualityMode *)desc;
        float r = ratio_from_quality(q->qualityMode);
        if (r <= 0.0f) return *rc = FFX_API_RETURN_ERROR_PARAMETER, true;
        if (q->pOutRenderWidth) *q->pOutRenderWidth = (uint32_t)((float)q->displayWidth / r);
        if (q->pOutRenderHeight) *q->pOutRenderHeight = (uint32_t)((float)q->displayHeight / r);
        return true;
    }
    case FFX_API_QUERY_DESC_TYPE_UPSCALE_GETJITTERPHASECOUNT: {
        auto *q = (ffxQueryDescUpscaleGetJitterPhaseCount *)desc;
        if (q->pOutPhaseCount) *q->pOutPhaseCount = jitter_phase_count(q->renderWidth, q->displayWidth);
        return true;
    }
    case FFX_API_QUERY_DESC_TYPE_UPSCALE_GETJITTEROFFSET: {
        auto *q = (ffxQueryDescUpscaleGetJitterOffset *)desc;
        jitter_offset(q->index, q->phaseCount, q->pOutX, q->pOutY);
        return true;
    }
    case FFX_API_QUERY_DESC_TYPE_GET_VERSIONS: {
        auto *q = (ffxQueryDescGetVersions *)desc;
        if (q->createDescType != FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE) return false;
        uint64_t cap = q->outputCount ? *q->outputCount : 0;
        if (cap > 0) {
            if (q->versionIds) q->versionIds[0] = kVersionId;
            if (q->versionNames) q->versionNames[0] = kVersionName;
        }
        if (q->outputCount) *q->outputCount = cap ? (cap < 1 ? cap : 1) : 1;
        return true;
    }
    case FFX_API_QUERY_DESC_TYPE_GET_PROVIDER_VERSION: {
        UpscaleCtx *c = ours(context);
        if (!c) return false;
        auto *q = (ffxQueryGetProviderVersion *)desc;
        q->versionId = kVersionId, q->versionName = kVersionName;
        return true;
    }
    }
    return false;
}

extern "C" {

FFX_API_ENTRY ffxReturnCode_t ffxCreateContext(ffxContext *context, ffxCreateContextDescHeader *desc, const ffxAllocationCallbacks *memCb) {
    (void)memCb;
    std::lock_guard<std::mutex> lk(g_mu);
    if (!context || !desc) return FFX_API_RETURN_ERROR_PARAMETER;
    log_chain("ffxCreateContext", desc);
    if (desc->type != FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE) return FFX_API_RETURN_NO_PROVIDER;
    if (!g_cfg.enabled) return FFX_API_RETURN_NO_PROVIDER;
    const ffxCreateContextDescUpscale *u = (const ffxCreateContextDescUpscale *)desc;
    auto *bv = (const ffxCreateBackendVKDesc *)find_desc(desc, FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_VK);
    if (!bv || !bv->vkDevice || !bv->vkPhysicalDevice || !bv->vkDeviceProcAddr) {
        ditto_log("upscale context without a Vulkan device: refused\n");
        return FFX_API_RETURN_NO_PROVIDER;
    }
    UpscaleCtx *c = new UpscaleCtx();
    c->ci = {u->flags, u->maxRenderSize.width, u->maxRenderSize.height, u->maxUpscaleSize.width, u->maxUpscaleSize.height};
    ditto_log("upscale context: flags 0x%x (hdr %d, display mv %d, jittered mv %d, depth inverted %d, infinite %d, auto exposure %d, "
              "non-linear %d), max render %ux%u, max upscale %ux%u, device %p\n",
              u->flags, !!(u->flags & FFX_UPSCALE_ENABLE_HIGH_DYNAMIC_RANGE),
              !!(u->flags & FFX_UPSCALE_ENABLE_DISPLAY_RESOLUTION_MOTION_VECTORS),
              !!(u->flags & FFX_UPSCALE_ENABLE_MOTION_VECTORS_JITTER_CANCELLATION),
              !!(u->flags & FFX_UPSCALE_ENABLE_DEPTH_INVERTED), !!(u->flags & FFX_UPSCALE_ENABLE_DEPTH_INFINITE),
              !!(u->flags & FFX_UPSCALE_ENABLE_AUTO_EXPOSURE), !!(u->flags & FFX_UPSCALE_ENABLE_NON_LINEAR_COLORSPACE),
              u->maxRenderSize.width, u->maxRenderSize.height, u->maxUpscaleSize.width, u->maxUpscaleSize.height, (void *)bv->vkDevice);
    c->dittoVk = new DittoSRVk(bv->vkDevice, bv->vkPhysicalDevice, bv->vkDeviceProcAddr, c->ci, ditto_settings());
    if (!c->dittoVk->ok()) {
        ditto_log("DittoSR (Vulkan): setup failed\n");
        delete c->dittoVk, delete c;
        return FFX_API_RETURN_ERROR_RUNTIME_ERROR;
    }
    g_ctx.insert(c);
    *context = (ffxContext)c;
    ditto_log("upscale context %p: DittoSR (Vulkan)\n", (void *)c);
    return FFX_API_RETURN_OK;
}

FFX_API_ENTRY ffxReturnCode_t ffxDestroyContext(ffxContext *context, const ffxAllocationCallbacks *memCb) {
    (void)memCb;
    std::lock_guard<std::mutex> lk(g_mu);
    UpscaleCtx *c = ours(context);
    if (!c) return FFX_API_RETURN_ERROR_PARAMETER;
    ditto_log("upscale context %p destroyed after %llu dispatches (%llu DittoSR)\n", (void *)c,
              (unsigned long long)c->dispatches, (unsigned long long)c->dittoVk->frames());
    delete c->dittoVk;
    g_ctx.erase(c);
    delete c;
    *context = nullptr;
    return FFX_API_RETURN_OK;
}

FFX_API_ENTRY ffxReturnCode_t ffxConfigure(ffxContext *context, const ffxConfigureDescHeader *desc) {
    std::lock_guard<std::mutex> lk(g_mu);
    UpscaleCtx *c = ours(context);
    if (!c) return FFX_API_RETURN_OK;  // (the global debug configuration: nothing to do)
    // FSR 3.1's velocity factor and reactiveness scale (0 - 1, both 1 by default): DittoSR's frame weight
    if (desc && desc->type == FFX_API_CONFIGURE_DESC_TYPE_UPSCALE_KEYVALUE) {
        auto *kv = (const ffxConfigureDescUpscaleKeyValue *)desc;
        bool vel = kv->key == FFX_API_CONFIGURE_UPSCALE_KEY_FVELOCITYFACTOR, rea = kv->key == FFX_API_CONFIGURE_UPSCALE_KEY_FREACTIVENESSSCALE;
        if ((vel || rea) && kv->ptr) {
            float v = *(const float *)kv->ptr;
            v = v < 0.0f ? 0.0f : v > 1.0f ? 1.0f : v;
            (vel ? c->velocity : c->reactiveness) = v;
            float fw = frame_weight_of(c);
            if (fw < 0.0f) ditto_log("configure: %s %g -> frame weight: dittosr.ini's\n", vel ? "velocity factor" : "reactiveness scale", v);
            else ditto_log("configure: %s %g -> frame weight %g\n", vel ? "velocity factor" : "reactiveness scale", v, fw);
        }
    }
    return FFX_API_RETURN_OK;
}

FFX_API_ENTRY ffxReturnCode_t ffxQuery(ffxContext *context, ffxQueryDescHeader *desc) {
    std::lock_guard<std::mutex> lk(g_mu);
    if (!desc) return FFX_API_RETURN_ERROR_PARAMETER;
    UpscaleCtx *c = ours(context);
    static int logged;
    if (logged < 16) logged++, ditto_log("ffxQuery 0x%llx (context %p%s)\n", (unsigned long long)desc->type, context ? *context : nullptr,
                                         c ? ", ours" : "");
    ffxReturnCode_t rc;
    if ((!context || !*context || c) && own_query(context, desc, &rc)) return rc;
    if (!c) return FFX_API_RETURN_NO_PROVIDER;
    if (desc->type == FFX_API_QUERY_DESC_TYPE_UPSCALE_GPU_MEMORY_USAGE) {
        auto *q = (ffxQueryDescUpscaleGetGPUMemoryUsage *)desc;
        if (q->gpuMemoryUsageUpscaler) q->gpuMemoryUsageUpscaler->totalUsageInBytes = 0, q->gpuMemoryUsageUpscaler->aliasableUsageInBytes = 0;
        return FFX_API_RETURN_OK;
    }
    return FFX_API_RETURN_ERROR_UNKNOWN_DESCTYPE;
}

FFX_API_ENTRY ffxReturnCode_t ffxDispatch(ffxContext *context, const ffxDispatchDescHeader *desc) {
    std::lock_guard<std::mutex> lk(g_mu);
    UpscaleCtx *c = ours(context);
    if (!c) return FFX_API_RETURN_ERROR_PARAMETER;
    if (!desc) return FFX_API_RETURN_ERROR_PARAMETER;
    if (desc->type != FFX_API_DISPATCH_DESC_TYPE_UPSCALE) {
        if (desc->type != FFX_API_DISPATCH_DESC_TYPE_UPSCALE_GENERATEREACTIVEMASK) return FFX_API_RETURN_ERROR_UNKNOWN_DESCTYPE;
        // (the reactive mask generation: nothing drawn, and the mask it names is left out of the upscales that pass it)
        void *out = ((const ffxDispatchDescUpscaleGenerateReactiveMask *)desc)->outReactive.resource;
        if (out && !c->is_ungenerated(out)) {
            c->ungenerated[c->ungeneratedNext++ % 4] = out;
            if (!c->ungeneratedLogged)
                c->ungeneratedLogged = true, ditto_log("reactive mask generation: the mask %p is not drawn, DittoSR derives its own\n", out);
        }
        return FFX_API_RETURN_OK;
    }
    const ffxDispatchDescUpscale *d = (const ffxDispatchDescUpscale *)desc;
    // (a reactive mask nobody drew: none instead, as if the game gave none)
    ffxDispatchDescUpscale withoutReactive;
    if (c->is_ungenerated(d->reactive.resource)) {
        withoutReactive = *d;
        withoutReactive.reactive = {};
        d = &withoutReactive;
    }
    ditto_poll_reload();
    {
        DittoSettings s = ditto_settings();
        float fw = frame_weight_of(c);
        g_stats.fsrFrameWeight = fw;
        bool fsrWeight = fw >= 0.0f && !s.frameWeightOverride;
        if (fsrWeight) s.frameWeight = fw;
        bool gs = g_cfg.gameSharpness > 0;
        if (gs && d->enableSharpening) s.sharpness = d->sharpness < 0.0f ? 0.0f : d->sharpness > 1.0f ? 1.0f : d->sharpness;
        if (s.sharpness != c->lastSharp || s.frameWeight != c->lastWeight) {
            ditto_log("settings: sharpness %g%s, frame weight %g%s\n", s.sharpness, gs && d->enableSharpening ? " (the dispatch's)" : "",
                      s.frameWeight, fsrWeight ? " (FSR 3.1's settings')" : s.frameWeightOverride ? " (overridden)" : "");
            c->lastSharp = s.sharpness, c->lastWeight = s.frameWeight;
        }
        c->dittoVk->set_settings(s);
    }
    bool sizes = d->renderSize.width != c->lastRw || d->renderSize.height != c->lastRh || d->upscaleSize.width != c->lastOw ||
                 d->upscaleSize.height != c->lastOh;
    c->lastRw = d->renderSize.width, c->lastRh = d->renderSize.height, c->lastOw = d->upscaleSize.width, c->lastOh = d->upscaleSize.height;
    if (c->dispatches < (uint64_t)g_cfg.logDispatches || (sizes && c->sizeLogs++ < 32)) {
        log_chain("ffxDispatch(upscale)", desc);
        ditto_log("dispatch %llu: render %ux%u -> %ux%u, jitter %.4f %.4f, mv scale %.2f %.2f, reset %d, sharpen %d (%.2f), "
                  "dt %.2f ms, pre-exposure %g, near %g, far %g, fov %.4f, m/unit %g, flags 0x%x, cmdlist %p\n",
                  (unsigned long long)c->dispatches, d->renderSize.width, d->renderSize.height, d->upscaleSize.width, d->upscaleSize.height,
                  d->jitterOffset.x, d->jitterOffset.y, d->motionVectorScale.x, d->motionVectorScale.y, d->reset, d->enableSharpening,
                  d->sharpness, d->frameTimeDelta, d->preExposure, d->cameraNear, d->cameraFar, d->cameraFovAngleVertical,
                  d->viewSpaceToMetersFactor, d->flags, d->commandList);
        log_res("color", d->color), log_res("depth", d->depth), log_res("motion", d->motionVectors), log_res("exposure", d->exposure);
        log_res("reactive", d->reactive), log_res("transp/comp", d->transparencyAndComposition), log_res("output", d->output);
    }
    c->dispatches++;
    g_stats.backend = 1;
    ditto_stats_update(1, d->renderSize.width, d->renderSize.height, d->upscaleSize.width, d->upscaleSize.height, true, false, false);
    DittoFrameVk fr;
    bool ran = ditto_frame_from_ffx_vk(d, c->ci, &fr) && c->dittoVk->dispatch(fr, false);
    if (ran) {
        uint64_t n = c->dittoVk->frames();
        if (n == 1 || n % 3600 == 0) ditto_log("DittoSR ran (frame %llu)\n", (unsigned long long)n);
        return FFX_API_RETURN_OK;
    }
    static int fails;
    if (fails++ < 5) ditto_log("DittoSR could not run this dispatch\n");
    return FFX_API_RETURN_ERROR_RUNTIME_ERROR;
}

}  // extern "C"
