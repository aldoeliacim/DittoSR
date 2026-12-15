// Drives libamd_fidelityfx_vk.so (DittoSR's Linux FidelityFX API provider) through the FFX API as a Vulkan game does:
// creates an upscale context (render 960x536 -> output 1920x1080, HDR, auto exposure, dynamic resolution), asks the
// provider's version and jitter queries, configures FSR 3.1's velocity factor, dispatches a panning synthetic scene for
// N frames, reads the output back and reports it against a bilinear upscale of the last frame's colour (PSNR).
//
//   harness <path/libamd_fidelityfx_vk.so> [frames] [out.ppm]
//
// No window, no swapchain: a compute queue, six images, the game's own command buffer.
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

#include <vulkan/vulkan.h>

#include "ffx_api/ffx_api.h"
#include "ffx_api/ffx_upscale.h"
#include "ffx_api/vk/ffx_api_vk.h"

static const uint32_t kRw = 960, kRh = 536, kOw = 1920, kOh = 1080;
static float kPan = 7.0f;  // render pixels a frame, to the right (PAN=0: still)

static PfnFfxCreateContext p_create;
static PfnFfxDestroyContext p_destroy;
static PfnFfxQuery p_query;
static PfnFfxDispatch p_dispatch;
static PfnFfxConfigure p_configure;

#define VKCALL(x)                                                                              \
    do {                                                                                       \
        VkResult r_ = (x);                                                                     \
        if (r_ != VK_SUCCESS) {                                                                \
            fprintf(stderr, "%s failed: %d\n", #x, (int)r_);                                   \
            exit(1);                                                                           \
        }                                                                                      \
    } while (0)

struct Img {
    VkImage image;
    VkDeviceMemory mem;
    VkFormat format;
    uint32_t w, h;
};

static uint32_t find_memory(VkPhysicalDevice phys, uint32_t bits, VkMemoryPropertyFlags want) {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) return i;
    fprintf(stderr, "no memory type 0x%x\n", want);
    exit(1);
}

static Img make_image(VkDevice dev, VkPhysicalDevice phys, VkFormat fmt, uint32_t w, uint32_t h, VkImageUsageFlags usage) {
    Img im = {VK_NULL_HANDLE, VK_NULL_HANDLE, fmt, w, h};
    VkImageCreateInfo ci = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = fmt;
    ci.extent = {w, h, 1};
    ci.mipLevels = 1;
    ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = usage;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VKCALL(vkCreateImage(dev, &ci, nullptr, &im.image));
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(dev, im.image, &req);
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = find_memory(phys, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VKCALL(vkAllocateMemory(dev, &ai, nullptr, &im.mem));
    VKCALL(vkBindImageMemory(dev, im.image, im.mem, 0));
    return im;
}

static void barrier(VkCommandBuffer cb, VkImage img, VkImageLayout from, VkImageLayout to, VkAccessFlags src, VkAccessFlags dst,
                    VkPipelineStageFlags srcStage, VkPipelineStageFlags dstStage, bool depth) {
    VkImageMemoryBarrier b = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.oldLayout = from;
    b.newLayout = to;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img;
    b.subresourceRange = {depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    b.srcAccessMask = src;
    b.dstAccessMask = dst;
    vkCmdPipelineBarrier(cb, srcStage, dstStage, 0, 0, nullptr, 0, nullptr, 1, &b);
}

static float halton(int i, int b) {
    float f = 1, r = 0;
    for (; i > 0; i /= b) f /= (float)b, r += f * (float)(i % b);
    return r;
}

// Rows of a linear RGBA16F image, top left first
struct Pic {
    std::vector<float> px;  // 4 a pixel
    uint32_t w, h;
};

// The scene: big blocks (a checkerboard of 8 pixels at the render size, 16 at the output) with a bright gradient,
// panning to the right by pan render pixels a frame. scale: the picture's width over the render width.
static void render_color(Pic &p, float pan, float sx, float sy) {
    for (uint32_t y = 0; y < p.h; y++)
        for (uint32_t x = 0; x < p.w; x++) {
            // (the picture's pixels in the render picture's coordinates: sx, sy are its width and height over the render's)
            float wx = ((float)x + 0.5f) / sx - pan;  // (a feature at world wx appears at x = (wx + pan) * sx: right)
            int bx = (int)floorf(wx / 8.0f), by = (int)floorf(((float)y + 0.5f) / sy / 8.0f);
            float k = ((bx + by) & 1) ? 1.0f : 0.25f;
            float grad = 0.3f + 0.7f * ((float)x / (float)p.w);
            float *d = &p.px[4 * ((size_t)y * p.w + x)];
            d[0] = k * grad * 1.5f, d[1] = k * grad * 1.1f, d[2] = k * grad * 0.9f, d[3] = 1.0f;
        }
}

static void half_write(uint16_t *dst, float v) {
    uint32_t f;
    memcpy(&f, &v, 4);
    uint32_t sign = (f >> 16) & 0x8000, exp = (f >> 23) & 0xff, man = f & 0x7fffff;
    if (exp == 0xff) return (void)(*dst = (uint16_t)(sign | 0x7c00 | (man ? 0x200 : 0)));
    int e = (int)exp - 127 + 15;
    if (e <= 0) return (void)(*dst = (uint16_t)sign);
    if (e >= 31) return (void)(*dst = (uint16_t)(sign | 0x7c00));
    *dst = (uint16_t)(sign | (uint32_t)(e << 10) | (man >> 13));
}

static float half_read(uint16_t h) {
    uint32_t sign = (h & 0x8000) << 16, exp = (h >> 10) & 0x1f, man = h & 0x3ff;
    uint32_t f;
    if (exp == 0) {
        if (!man) f = sign;
        else {
            int e = 127 - 15 + 1;
            while (!(man & 0x400)) man <<= 1, e--;
            f = sign | (uint32_t)(e << 23) | ((man & 0x3ff) << 13);
        }
    } else if (exp == 31) f = sign | 0x7f800000 | (man << 13);
    else f = sign | ((exp - 15 + 127) << 23) | (man << 13);
    float out;
    memcpy(&out, &f, 4);
    return out;
}

static double psnr(const std::vector<float> &a, const std::vector<float> &b) {  // RGB
    double se = 0;
    size_t n = 0;
    for (size_t i = 0; i + 2 < a.size(); i += 4)
        for (int c = 0; c < 3; c++) {
            double d = (double)a[i + c] - (double)b[i + c];
            se += d * d, n++;
        }
    if (!n || se == 0) return 99.0;
    return 10.0 * log10(1.0 / (se / n));
}

int main(int argc, char **argv) {
    const char *so = argc > 1 ? argv[1] : "build/linux/libamd_fidelityfx_vk.so";
    int frames = argc > 2 ? atoi(argv[2]) : 30;
    if (const char *pan = getenv("PAN")) kPan = (float)atof(pan);
    const char *ppm = argc > 3 ? argv[3] : "harness.ppm";

    void *lib = dlopen(so, RTLD_NOW | RTLD_LOCAL);
    if (!lib) return fprintf(stderr, "dlopen %s: %s\n", so, dlerror()), 1;
    p_create = (PfnFfxCreateContext)dlsym(lib, "ffxCreateContext");
    p_destroy = (PfnFfxDestroyContext)dlsym(lib, "ffxDestroyContext");
    p_query = (PfnFfxQuery)dlsym(lib, "ffxQuery");
    p_dispatch = (PfnFfxDispatch)dlsym(lib, "ffxDispatch");
    p_configure = (PfnFfxConfigure)dlsym(lib, "ffxConfigure");
    if (!p_create || !p_destroy || !p_query || !p_dispatch || !p_configure)
        return fprintf(stderr, "missing FFX API exports\n"), 1;

    // ---- the provider's versions
    {
        uint64_t count = 8, ids[8] = {0};
        const char *names[8] = {nullptr};
        ffxQueryDescGetVersions q = {FFX_API_QUERY_DESC_TYPE_GET_VERSIONS, nullptr, FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE,
                                     nullptr, &count, ids, names};
        ffxReturnCode_t rc = p_query(nullptr, &q.header);
        printf("GET_VERSIONS: rc %u, %llu version(s)\n", rc, (unsigned long long)count);
        for (uint64_t i = 0; i < count && i < 8; i++) printf("  %016llx  %s\n", (unsigned long long)ids[i], names[i] ? names[i] : "?");
        if (rc != FFX_API_RETURN_OK || !count) return fprintf(stderr, "no provider versions\n"), 1;
    }

    // ---- Vulkan: instance, a device with a compute queue
    VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "dittosr-linux-harness";
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkInstance inst;
    VKCALL(vkCreateInstance(&ici, nullptr, &inst));
    uint32_t nphys = 0;
    VKCALL(vkEnumeratePhysicalDevices(inst, &nphys, nullptr));
    if (!nphys) return fprintf(stderr, "no Vulkan devices\n"), 1;
    std::vector<VkPhysicalDevice> phys(nphys);
    VKCALL(vkEnumeratePhysicalDevices(inst, &nphys, phys.data()));
    const char *pick = getenv("HARNESS_GPU");
    uint32_t gpu = pick ? (uint32_t)atoi(pick) : 0;
    if (gpu >= nphys) gpu = 0;
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(phys[gpu], &props);
    printf("GPU %u/%u: %s (Vulkan %u.%u.%u)\n", gpu, nphys, props.deviceName, VK_VERSION_MAJOR(props.apiVersion),
           VK_VERSION_MINOR(props.apiVersion), VK_VERSION_PATCH(props.apiVersion));
    uint32_t nfam = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys[gpu], &nfam, nullptr);
    std::vector<VkQueueFamilyProperties> fams(nfam);
    vkGetPhysicalDeviceQueueFamilyProperties(phys[gpu], &nfam, fams.data());
    uint32_t qfam = UINT32_MAX;
    for (uint32_t i = 0; i < nfam; i++)
        if (fams[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            qfam = i;
            break;
        }
    if (qfam == UINT32_MAX) return fprintf(stderr, "no compute queue\n"), 1;
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = qfam, qci.queueCount = 1, qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1, dci.pQueueCreateInfos = &qci;
    VkDevice dev;
    VKCALL(vkCreateDevice(phys[gpu], &dci, nullptr, &dev));
    VkQueue queue;
    vkGetDeviceQueue(dev, qfam, 0, &queue);

    // ---- the images the upscaler reads and writes (all GENERAL, as a game hands them)
    VkImageUsageFlags inUse = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    Img color = make_image(dev, phys[gpu], VK_FORMAT_R16G16B16A16_SFLOAT, kRw, kRh, inUse);
    Img depth = make_image(dev, phys[gpu], VK_FORMAT_D32_SFLOAT, kRw, kRh, inUse);
    Img mv = make_image(dev, phys[gpu], VK_FORMAT_R16G16_SFLOAT, kRw, kRh, inUse);
    Img out = make_image(dev, phys[gpu], VK_FORMAT_R16G16B16A16_SFLOAT, kOw, kOh,
                         VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);

    // ---- host-visible staging: colour, depth and motion in, the output back
    auto make_buffer = [&](VkDeviceSize size, VkBuffer &buf, VkDeviceMemory &mem) {
        VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size = size, bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        VKCALL(vkCreateBuffer(dev, &bi, nullptr, &buf));
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(dev, buf, &req);
        VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = find_memory(phys[gpu], req.memoryTypeBits,
                                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VKCALL(vkAllocateMemory(dev, &ai, nullptr, &mem));
        VKCALL(vkBindBufferMemory(dev, buf, mem, 0));
    };
    VkBuffer colBuf, depBuf, mvBuf, outBuf;
    VkDeviceMemory colMem, depMem, mvMem, outMem;
    make_buffer((VkDeviceSize)kRw * kRh * 8, colBuf, colMem);
    make_buffer((VkDeviceSize)kRw * kRh * 4, depBuf, depMem);
    make_buffer((VkDeviceSize)kRw * kRh * 4, mvBuf, mvMem);
    make_buffer((VkDeviceSize)kOw * kOh * 8, outBuf, outMem);
    void *colMap, *depMap, *mvMap, *outMap;
    VKCALL(vkMapMemory(dev, colMem, 0, VK_WHOLE_SIZE, 0, &colMap));
    VKCALL(vkMapMemory(dev, depMem, 0, VK_WHOLE_SIZE, 0, &depMap));
    VKCALL(vkMapMemory(dev, mvMem, 0, VK_WHOLE_SIZE, 0, &mvMap));
    VKCALL(vkMapMemory(dev, outMem, 0, VK_WHOLE_SIZE, 0, &outMap));

    VkCommandPoolCreateInfo pci = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.queueFamilyIndex = qfam, pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool pool;
    VKCALL(vkCreateCommandPool(dev, &pci, nullptr, &pool));
    VkCommandBufferAllocateInfo cbi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbi.commandPool = pool, cbi.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, cbi.commandBufferCount = 1;
    VkCommandBuffer cb;
    VKCALL(vkAllocateCommandBuffers(dev, &cbi, &cb));
    VkFenceCreateInfo fci = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence;
    VKCALL(vkCreateFence(dev, &fci, nullptr, &fence));

    // ---- the upscale context
    ffxCreateBackendVKDesc be = {};
    be.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_VK;
    be.vkDevice = dev, be.vkPhysicalDevice = phys[gpu];
    be.vkDeviceProcAddr = vkGetDeviceProcAddr;
    ffxCreateContextDescUpscale cd = {};
    cd.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE;
    cd.header.pNext = &be.header;
    cd.flags = FFX_UPSCALE_ENABLE_HIGH_DYNAMIC_RANGE | FFX_UPSCALE_ENABLE_AUTO_EXPOSURE | FFX_UPSCALE_ENABLE_DYNAMIC_RESOLUTION;
    cd.maxRenderSize = {kRw, kRh};
    cd.maxUpscaleSize = {kOw, kOh};
    ffxContext ctx = nullptr;
    ffxReturnCode_t rc = p_create(&ctx, &cd.header, nullptr);
    printf("ffxCreateContext: rc %u, context %p\n", rc, ctx);
    if (rc != FFX_API_RETURN_OK || !ctx) return fprintf(stderr, "context creation failed\n"), 1;
    {
        ffxQueryGetProviderVersion pv = {FFX_API_QUERY_DESC_TYPE_GET_PROVIDER_VERSION, nullptr, 0, nullptr};
        rc = p_query(&ctx, &pv.header);
        printf("GET_PROVIDER_VERSION: rc %u, %s\n", rc, pv.versionName ? pv.versionName : "(none)");
    }
    // (FSR 3.1's settings: a velocity factor of 0.5 is DittoSR's frame weight 1)
    {
        float v = 0.5f;
        ffxConfigureDescUpscaleKeyValue kv = {FFX_API_CONFIGURE_DESC_TYPE_UPSCALE_KEYVALUE, nullptr,
                                              FFX_API_CONFIGURE_UPSCALE_KEY_FVELOCITYFACTOR, 0, &v};
        rc = p_configure(&ctx, &kv.header);
        printf("ffxConfigure velocity factor 0.5: rc %u\n", rc);
    }
    int32_t phaseCount = 1;
    {
        ffxQueryDescUpscaleGetJitterPhaseCount q = {FFX_API_QUERY_DESC_TYPE_UPSCALE_GETJITTERPHASECOUNT, nullptr, kRw, kOw, &phaseCount};
        p_query(&ctx, &q.header);
        printf("jitter phases at %ux%u -> %ux%u: %d\n", kRw, kRh, kOw, kOh, (int)phaseCount);
    }

    // ---- the frames
    Pic pic{std::vector<float>((size_t)kRw * kRh * 4), kRw, kRh};
    std::vector<uint16_t> half((size_t)kOw * kOh * 4);
    std::vector<float> lastOut((size_t)kOw * kOh * 4), reference;
    double sumSe = 0, sumN = 0;
    for (int f = 0; f < frames; f++) {
        render_color(pic, kPan * f, 1.0f, 1.0f);
        uint16_t *hc = (uint16_t *)colMap;
        for (size_t i = 0; i < pic.px.size(); i++) half_write(&hc[i], pic.px[i]);
        float *dep = (float *)depMap;   // (0.5 everywhere: a mid-plane, standard direction)
        for (size_t i = 0; i < (size_t)kRw * kRh; i++) dep[i] = 0.5f;
        uint16_t *hmv = (uint16_t *)mvMap;  // (the pan: a pixel's previous place is pan to the left)
        float mvx = getenv("HARNESS_MVFLIP") ? kPan : -kPan;  // (HARNESS_MVFLIP: the wrong sign, a control)
        for (size_t i = 0; i < (size_t)kRw * kRh; i++)
            half_write(&hmv[2 * i], mvx), half_write(&hmv[2 * i + 1], 0.0f);

        VKCALL(vkResetCommandBuffer(cb, 0));
        VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VKCALL(vkBeginCommandBuffer(cb, &bi));
        // (first frame: to TRANSFER_DST; later: the upscaler left them GENERAL)
        barrier(cb, color.image, f ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                f ? VK_ACCESS_SHADER_READ_BIT : 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                f ? VK_PIPELINE_STAGE_ALL_COMMANDS_BIT : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, false);
        barrier(cb, depth.image, f ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                f ? VK_ACCESS_SHADER_READ_BIT : 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                f ? VK_PIPELINE_STAGE_ALL_COMMANDS_BIT : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, true);
        barrier(cb, mv.image, f ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                f ? VK_ACCESS_SHADER_READ_BIT : 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                f ? VK_PIPELINE_STAGE_ALL_COMMANDS_BIT : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, false);
        auto copy_in = [&](Img &im, VkBuffer buf, bool depthAspect) {
            VkBufferImageCopy r = {0, 0, 0, {depthAspect ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                                   {0, 0, 0}, {im.w, im.h, 1}};
            vkCmdCopyBufferToImage(cb, buf, im.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
        };
        copy_in(color, colBuf, false), copy_in(depth, depBuf, true), copy_in(mv, mvBuf, false);
        barrier(cb, color.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, false);
        barrier(cb, depth.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, true);
        barrier(cb, mv.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, false);
        if (!f)
            barrier(cb, out.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_READ_BIT,
                    VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, false);

        auto res = [](Img &im, uint32_t usage, uint32_t state, uint32_t fmt) {
            FfxApiResource r = {};
            r.resource = (void *)im.image;
            r.description.type = FFX_API_RESOURCE_TYPE_TEXTURE2D;
            r.description.format = fmt;
            r.description.width = im.w;
            r.description.height = im.h;
            r.description.depth = 1;
            r.description.mipCount = 1;
            r.description.usage = usage;
            r.state = state;
            return r;
        };
        // (the content is drawn without jitter, so none is passed; a game renders each frame with the jitter it passes)
        float jx = 0, jy = 0;
        if (getenv("HARNESS_JITTER")) {
            ffxQueryDescUpscaleGetJitterOffset q = {FFX_API_QUERY_DESC_TYPE_UPSCALE_GETJITTEROFFSET, nullptr, f % (int)phaseCount,
                                                    (int)phaseCount, &jx, &jy};
            p_query(&ctx, &q.header);
        }
        ffxDispatchDescUpscale d = {};
        d.header.type = FFX_API_DISPATCH_DESC_TYPE_UPSCALE;
        d.commandList = cb;
        d.color = res(color, FFX_API_RESOURCE_USAGE_READ_ONLY, FFX_API_RESOURCE_STATE_GENERIC_READ, FFX_API_SURFACE_FORMAT_R16G16B16A16_FLOAT);
        d.depth = res(depth, FFX_API_RESOURCE_USAGE_DEPTHTARGET, FFX_API_RESOURCE_STATE_GENERIC_READ, FFX_API_SURFACE_FORMAT_R32_FLOAT);
        d.motionVectors = res(mv, FFX_API_RESOURCE_USAGE_READ_ONLY, FFX_API_RESOURCE_STATE_GENERIC_READ, FFX_API_SURFACE_FORMAT_R16G16_FLOAT);
        d.output = res(out, FFX_API_RESOURCE_USAGE_UAV, FFX_API_RESOURCE_STATE_UNORDERED_ACCESS, FFX_API_SURFACE_FORMAT_R16G16B16A16_FLOAT);
        d.jitterOffset = {jx, jy};
        d.motionVectorScale = {1.0f, 1.0f};
        d.renderSize = {kRw, kRh};
        d.upscaleSize = {kOw, kOh};
        d.enableSharpening = true;
        d.sharpness = 0.6f;
        d.frameTimeDelta = 16.67f;
        d.preExposure = 1.0f;
        d.reset = f == 0;
        d.cameraNear = 0.1f;
        d.cameraFar = 1000.0f;
        d.cameraFovAngleVertical = 1.0f;
        d.viewSpaceToMetersFactor = 1.0f;
        rc = p_dispatch(&ctx, &d.header);
        if (rc != FFX_API_RETURN_OK) return fprintf(stderr, "ffxDispatch %d failed: %u\n", f, rc), 1;

        barrier(cb, out.image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_SHADER_WRITE_BIT,
                VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, false);
        VkBufferImageCopy r = {0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {kOw, kOh, 1}};
        vkCmdCopyImageToBuffer(cb, out.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, outBuf, 1, &r);
        barrier(cb, out.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_TRANSFER_READ_BIT,
                VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, false);
        VKCALL(vkEndCommandBuffer(cb));
        VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1, si.pCommandBuffers = &cb;
        VKCALL(vkQueueSubmit(queue, 1, &si, fence));
        VKCALL(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
        VKCALL(vkResetFences(dev, 1, &fence));

        // (the output, straight from the mapped buffer)
        uint16_t *ho = (uint16_t *)outMap;
        for (size_t i = 0; i < lastOut.size(); i++) lastOut[i] = half_read(ho[i]);
    }

    // ---- the last frame against a bilinear upscale of its colour (a static scene upscales to it)
    uint32_t hh = 0;
    for (size_t i = 0; i < lastOut.size(); i++) {
        float v = lastOut[i];
        if (!(v == v) || v < 0) v = 0;
        hh = (uint32_t)(hh * 2654435761u + (uint32_t)(v * 1000.0f));
    }
    reference.resize(lastOut.size());
    double mean = 0;
    for (uint32_t y = 0; y < kOh; y++)
        for (uint32_t x = 0; x < kOw; x++) {
            float sx = (float)x * (float)kRw / (float)kOw - 0.5f, sy = (float)y * (float)kRh / (float)kOh - 0.5f;
            int x0 = (int)floorf(sx), y0 = (int)floorf(sy);
            float fx = sx - (float)x0, fy = sy - (float)y0;
            int x1 = x0 + 1, y1 = y0 + 1;
            x0 = x0 < 0 ? 0 : x0 >= (int)kRw ? (int)kRw - 1 : x0, x1 = x1 < 0 ? 0 : x1 >= (int)kRw ? (int)kRw - 1 : x1;
            y0 = y0 < 0 ? 0 : y0 >= (int)kRh ? (int)kRh - 1 : y0, y1 = y1 < 0 ? 0 : y1 >= (int)kRh ? (int)kRh - 1 : y1;
            for (int c = 0; c < 3; c++) {
                float a = pic.px[4 * ((size_t)y0 * kRw + x0) + c], b = pic.px[4 * ((size_t)y0 * kRw + x1) + c];
                float d = pic.px[4 * ((size_t)y1 * kRw + x0) + c], e = pic.px[4 * ((size_t)y1 * kRw + x1) + c];
                reference[4 * ((size_t)y * kOw + x) + c] = (a * (1 - fx) + b * fx) * (1 - fy) + (d * (1 - fx) + e * fx) * fy;
            }
            reference[4 * ((size_t)y * kOw + x) + 3] = 1.0f;
        }
    for (size_t i = 0; i + 3 < lastOut.size(); i += 4) mean += (lastOut[i] + lastOut[i + 1] + lastOut[i + 2]) / 3.0;
    mean /= (double)kOw * kOh;
    // and against the scene itself, drawn at the output size (blocks 16 output pixels): what the upscale should rebuild
    Pic truth{std::vector<float>((size_t)kOw * kOh * 4), kOw, kOh};
    render_color(truth, kPan * (float)(frames - 1), (float)kOw / (float)kRw, (float)kOh / (float)kRh);
    double meanRef = 0, meanTruth = 0;
    for (size_t i = 0; i + 3 < reference.size(); i += 4) meanRef += (reference[i] + reference[i + 1] + reference[i + 2]) / 3.0;
    for (size_t i = 0; i + 3 < truth.px.size(); i += 4) meanTruth += (truth.px[i] + truth.px[i + 1] + truth.px[i + 2]) / 3.0;
    meanRef /= (double)kOw * kOh, meanTruth /= (double)kOw * kOh;
    printf("means: output %.4f, bilinear %.4f, scene %.4f\n", mean, meanRef, meanTruth);
    printf("output: hash %08x, mean %.4f, PSNR vs bilinear %.2f dB, vs the scene at output size %.2f dB "
           "(the control: bilinear %.2f dB)\n", hh, mean, psnr(lastOut, reference), psnr(lastOut, truth.px),
           psnr(reference, truth.px));

    if (const char *dump = getenv("HARNESS_DUMP")) {
        char fn[512];
        snprintf(fn, sizeof fn, "%s.ref.f32", dump);
        if (FILE *f = fopen(fn, "wb")) fwrite(reference.data(), 4, reference.size(), f), fclose(f);
        snprintf(fn, sizeof fn, "%s.truth.f32", dump);
        if (FILE *f = fopen(fn, "wb")) fwrite(truth.px.data(), 4, truth.px.size(), f), fclose(f);
        snprintf(fn, sizeof fn, "%s.out.f32", dump);
        if (FILE *f = fopen(fn, "wb")) fwrite(lastOut.data(), 4, lastOut.size(), f), fclose(f);
    }

    // ---- a PPM to look at (linear light, gamma 1/2.2)
    FILE *fp = fopen(ppm, "wb");
    if (fp) {
        fprintf(fp, "P6\n%u %u\n255\n", kOw, kOh);
        for (size_t i = 0; i + 3 < lastOut.size(); i += 4)
            for (int c = 0; c < 3; c++) {
                float v = lastOut[i + c] < 0 ? 0 : lastOut[i + c] > 1 ? 1 : lastOut[i + c];
                unsigned char b = (unsigned char)(255.0f * powf(v, 1.0f / 2.2f) + 0.5f);
                fwrite(&b, 1, 1, fp);
            }
        fclose(fp);
        printf("wrote %s\n", ppm);
    }

    p_destroy(&ctx, nullptr);
    vkDestroyFence(dev, fence, nullptr);
    vkDestroyCommandPool(dev, pool, nullptr);
    vkDestroyBuffer(dev, outBuf, nullptr), vkDestroyBuffer(dev, mvBuf, nullptr);
    vkDestroyBuffer(dev, depBuf, nullptr), vkDestroyBuffer(dev, colBuf, nullptr);
    vkFreeMemory(dev, outMem, nullptr), vkFreeMemory(dev, mvMem, nullptr);
    vkFreeMemory(dev, depMem, nullptr), vkFreeMemory(dev, colMem, nullptr);
    for (Img *im : {&out, &mv, &depth, &color}) vkDestroyImage(dev, im->image, nullptr), vkFreeMemory(dev, im->mem, nullptr);
    vkDestroyDevice(dev, nullptr);
    vkDestroyInstance(inst, nullptr);
    dlclose(lib);
    return 0;
}
