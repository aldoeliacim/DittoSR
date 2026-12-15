# DittoSR on Linux

The Vulkan core (`src/dittosr_vk.cpp`) builds on Linux and is driven the way a game drives an FidelityFX API provider:
by `libamd_fidelityfx_vk.so`, a shared object that exports `ffxCreateContext`, `ffxConfigure`, `ffxQuery`, `ffxDispatch`
and `ffxDestroyContext` for Vulkan upscale contexts.

It is a provider for Vulkan games only: there is no D3D12 here, no AMD DLL alongside (`<name>.orig.dll`), no frame
generation, no in-game menu and no hotkeys. A reactive mask the game asks to have generated is not drawn and not read
(DittoSR derives its own). Everything else is the DLL's upscaler: the same flags, inputs, version and query answers, FSR
3.1's velocity factor and reactiveness scale (DittoSR's frame weight), the same log lines.

## Build

    ./linux/build.sh

Needs a C++17 compiler (`CXX`, default `clang++`), Vulkan headers (`VULKAN_INCLUDE`, or `VULKAN_SDK`, or /usr/include)
and a dxc with the SPIR-V backend (`DXC`, default `dxc` on PATH — DirectXShaderCompiler's `linux_dxc_*.tar.gz`) to
compile `shaders/*.hlsl` into the SPIR-V headers `dittosr_vk.cpp` includes, exactly as `build.bat` does.

It writes `build/linux/libamd_fidelityfx_vk.so`. Put it where the game loads its FidelityFX provider from (an
`amd_fidelityfx_vk.so`, or a symlink to it); `dittosr.ini` and `dittosr.log` go next to the shared object, as they do
next to the DLL.

## dittosr.ini

The same `[dittosr]` / `[debug]` keys, defaults and parsing as `common.cpp` (see README.md). There are no toggle,
compare, reload or menu keys on Linux (no keyboard is polled; the ini is read when the library is loaded).

## Harness

`linux/harness.cpp` drives the shared object through the FidelityFX API on a windowless Vulkan device: creates an
upscale context (HDR, auto exposure, dynamic resolution: 960x536 -> 1920x1080), asks GET_VERSIONS,
GET_PROVIDER_VERSION, the jitter queries, sets a velocity factor, dispatches a panning synthetic scene, reads the output
back and reports it against the scene drawn at the output size (and against a bilinear upscale of the same colour).

    clang++ -std=c++17 -O2 -I src linux/harness.cpp -lvulkan -o build/linux/harness
    build/linux/harness build/linux/libamd_fidelityfx_vk.so 40 out.ppm          # a panning scene
    PAN=0 build/linux/harness build/linux/libamd_fidelityfx_vk.so 40 out.ppm    # still

`HARNESS_GPU` picks the Vulkan device (0 by default), `HARNESS_JITTER=1` passes the provider's jitter offsets every
frame (the harness draws its scene without jitter), `HARNESS_DUMP=prefix` writes the float outputs.
