#include <cstdio>

#include "cpu/platform.hpp"

int main() {
    using namespace dnnl::impl::cpu;
    std::printf("cache_probe l1=%u l2=%u l3=%u cores=%u line=%d\n",
            platform::get_per_core_cache_size(1),
            platform::get_per_core_cache_size(2),
            platform::get_per_core_cache_size(3), platform::get_num_cores(),
            platform::get_cache_line_size());
    return 0;
}
