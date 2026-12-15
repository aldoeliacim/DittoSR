#!/bin/sh
# Builds libamd_fidelityfx_vk.so: DittoSR as a FidelityFX API provider for Vulkan on Linux (ffxCreateContext and the
# rest, as the Windows amd_fidelityfx_vk.dll). The upscaler's shaders are HLSL; they are compiled to the SPIR-V headers
# dittosr_vk.cpp includes with a dxc that has the SPIR-V backend (DirectXShaderCompiler's linux_dxc_*.tar.gz).
#
#   ./linux/build.sh                       # OUT=build/linux, dxc from PATH
#   DXC=/path/to/dxc VULKAN_INCLUDE=/path/include ./linux/build.sh
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT=${OUT:-$ROOT/build/linux}
GEN=$OUT/gen
DXC=${DXC:-dxc}
VULKAN_INCLUDE=${VULKAN_INCLUDE:-${VULKAN_SDK:+$VULKAN_SDK/include}}
CXX=${CXX:-clang++}

if [ -z "$VULKAN_INCLUDE" ] || [ ! -f "$VULKAN_INCLUDE/vulkan/vulkan.h" ]; then
    for d in /usr/include /usr/local/include; do
        [ -f "$d/vulkan/vulkan.h" ] && VULKAN_INCLUDE=$d && break
    done
fi
[ -n "$VULKAN_INCLUDE" ] && [ -f "$VULKAN_INCLUDE/vulkan/vulkan.h" ] ||
    { echo "build.sh: no vulkan/vulkan.h; set VULKAN_INCLUDE (Vulkan headers)" >&2; exit 1; }
command -v "$DXC" >/dev/null 2>&1 || [ -x "$DXC" ] ||
    { echo "build.sh: no dxc; set DXC (DirectXShaderCompiler with SPIR-V)" >&2; exit 1; }

mkdir -p "$GEN"
# the SPIR-V flags of build.bat (one descriptor set: b0 the constants, t0-t7, u0-u2, s0)
SPVF="-nologo -spirv -fspv-target-env=vulkan1.1 -fvk-b-shift 0 0 -fvk-t-shift 10 0 -fvk-u-shift 20 0 -fvk-s-shift 30 0 -D DITTO_VK=1 -T cs_6_0 -E main -O3"
for s in convert motion aoprep aofilter aotemporal aocompose aolut aocacao aomipall aocurve aoatrous aolocal; do
    "$DXC" $SPVF -Fh "$GEN/spv_$s.h" -Vn "g_spv_$s" "$ROOT/shaders/$s.hlsl"
done
"$DXC" $SPVF -DAO_WG=16 -Fh "$GEN/spv_aomain16.h" -Vn g_spv_aomain16 "$ROOT/shaders/aomain.hlsl"
"$DXC" $SPVF -DCACAO_FUSED=1 -Fh "$GEN/spv_aocacao2.h" -Vn g_spv_aocacao2 "$ROOT/shaders/aocacao.hlsl"
for f in rgba16f rgba8 rgb10a2 r11g11b10f rgba32f; do
    "$DXC" $SPVF -DOUTFMT=\"$f\" -Fh "$GEN/spv_sharpen_$f.h" -Vn "g_spv_sharpen_$f" "$ROOT/shaders/sharpen.hlsl"
    "$DXC" $SPVF -DANTI_SHIMMER=1 -DHISTFMT=\"rgb10a2\" -DOUTFMT=\"$f\" -Fh "$GEN/spv_upscale_h10_$f.h" \
        -Vn "g_spv_upscale_h10_$f" "$ROOT/shaders/upscale.hlsl"
    "$DXC" $SPVF -DANTI_SHIMMER=1 -DHISTFMT=\"rgba16f\" -DOUTFMT=\"$f\" -Fh "$GEN/spv_upscale_h16_$f.h" \
        -Vn "g_spv_upscale_h16_$f" "$ROOT/shaders/upscale.hlsl"
done

# (-fvisibility=hidden: the FFX_API_ENTRY functions are the only exports)
"$CXX" -std=c++17 -O2 -fPIC -shared -fvisibility=hidden -Wall -Wextra -Wno-unused-parameter \
    -I"$ROOT/src" -I"$GEN" -I"$VULKAN_INCLUDE" \
    "$ROOT/src/dittosr_vk.cpp" "$ROOT/linux/ditto_platform.cpp" "$ROOT/linux/ffx_api_vk.cpp" \
    -Wl,-soname,libamd_fidelityfx_vk.so -o "$OUT/libamd_fidelityfx_vk.so"

echo "build.sh: $OUT/libamd_fidelityfx_vk.so"
