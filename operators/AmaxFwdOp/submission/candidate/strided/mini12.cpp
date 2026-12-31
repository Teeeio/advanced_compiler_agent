// R9 AIV replay plus the two dynamic extents of FlagGems Amax.
#include "acl/acl.h"
#include "runtime/runtime/rt.h"
#include <cstddef>
#include <cstdint>
#include <cstdio>

namespace {
struct Slot {
    size_t stub;
    char name[64], entry[48];
    void *module;
    bool ready;
};
constexpr int capacity = 25;  // five cases, three binary variants
Slot kernels[capacity]{};

struct Args {
    void *x, *y;
    int32_t values[5];
};
static_assert(offsetof(Args, y) == 8 && offsetof(Args, values) == 16);
} // namespace

extern "C" int reg12(int idx, const void *data, size_t len, const char *entry) {
    if (idx < 0 || idx >= capacity || !data || !len || kernels[idx].module) return -1;
    auto &k = kernels[idx];
    rtDevBinary_t bin{};
    bin.magic = RT_DEV_BINARY_MAGIC_ELF_AIVEC;
    bin.data = data;
    bin.length = len;
    auto ret = rtSetDevice(0);
    if (ret != RT_ERROR_NONE) return ret;
    ret = rtDevBinaryRegister(&bin, &k.module);
    if (ret != RT_ERROR_NONE) return ret;
    std::snprintf(k.entry, sizeof k.entry, "%s", entry);
    std::snprintf(k.name, sizeof k.name, "%s_r12_%d", entry, idx);
    ret = rtFunctionRegister(k.module, &k.stub, k.name, reinterpret_cast<void *>(k.entry), 0);
    k.ready = ret == RT_ERROR_NONE;
    return ret;
}

extern "C" int call12(int idx, void *stream, void *x, void *y, int m, int n,
                      int gx, int gy, int gz, int blocks) {
    if (idx < 0 || idx >= capacity || !kernels[idx].ready || !x || !y) return -1;
    // pipe8 specializes both extents, so its grid immediately follows the pointers.
    Args args = m ? Args{x, y, {m, n, gx, gy, gz}} : Args{x, y, {gx, gy, gz}};
    constexpr uint32_t prefix = offsetof(Args, values);
    const uint32_t bytes = prefix + (m ? 5 : 3) * sizeof(int32_t);  // omit tail padding
    auto s = reinterpret_cast<rtStream_t>(stream);
    auto ret = rtKernelLaunch(&kernels[idx].stub, blocks, &args, bytes, nullptr, s);
    if (ret != RT_ERROR_NONE) return ret;
    return rtStreamSynchronize(s);
}
