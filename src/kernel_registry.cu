#include "transpose/kernels.cuh"

namespace transpose {

const std::vector<KernelInfo>& kernels() {
    static const std::vector<KernelInfo> registry = {
        {
            "naive",
            "direct global-memory transpose",
            launch_naive,
        },
        {
            "v2_tiled",
            "32x32 shared-memory tile with bank-conflict padding",
            launch_v2_tiled,
        },
    };
    return registry;
}

}  // namespace transpose
