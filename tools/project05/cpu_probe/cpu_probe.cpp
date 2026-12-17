#include <intrin.h>
#include <windows.h>
#include <cstdio>
#include <cstdint>
#include <string>
#include <vector>
#include <map>
#include <algorithm>

static uint64_t xgetbv(uint32_t reg) {
    return static_cast<uint64_t>(_xgetbv(reg));
}

static std::string mask_to_string(KAFFINITY mask) {
    std::string s;
    bool first = true;
    for (int i = 0; i < 64; ++i) {
        if (mask & (static_cast<KAFFINITY>(1) << i)) {
            char buf[16];
            snprintf(buf, sizeof(buf), "%s%d", first ? "" : ",", i);
            s += buf;
            first = false;
        }
    }
    return s.empty() ? "-" : s;
}

int main() {
    int regs[4] = {0, 0, 0, 0};
    char brand[49] = {0};
    __cpuid(regs, 0);
    const unsigned max_leaf = static_cast<unsigned>(regs[0]);
    __cpuid(regs, 0x80000000);
    const unsigned max_ext = static_cast<unsigned>(regs[0]);
    if (max_ext >= 0x80000004) {
        for (unsigned leaf = 0x80000002; leaf <= 0x80000004; ++leaf) {
            __cpuid(regs, leaf);
            memcpy(brand + (leaf - 0x80000002) * 16, regs, 16);
        }
    }
    __cpuid(regs, 1);
    const unsigned fam = ((regs[0] >> 8) & 0xF) + ((regs[0] >> 20) & 0xFF);
    const unsigned model = ((regs[0] >> 4) & 0xF) + (((regs[0] >> 16) & 0xF) << 4);
    const unsigned stepping = regs[0] & 0xF;
    const unsigned f1_ecx = static_cast<unsigned>(regs[2]);
    const unsigned f1_edx = static_cast<unsigned>(regs[3]);
    __cpuidex(regs, 7, 0);
    const unsigned f7_0_ebx = static_cast<unsigned>(regs[1]);
    const unsigned f7_0_ecx = static_cast<unsigned>(regs[2]);
    const unsigned f7_0_edx = static_cast<unsigned>(regs[3]);
    __cpuidex(regs, 7, 1);
    const unsigned f7_1_eax = static_cast<unsigned>(regs[0]);
    const unsigned f7_1_edx = static_cast<unsigned>(regs[3]);
    __cpuidex(regs, 7, 2);
    const unsigned f7_2_edx = static_cast<unsigned>(regs[3]);
    __cpuid(regs, 0xD);
    const unsigned xcr0_supported_lo = static_cast<unsigned>(regs[0]);
    const unsigned xcr0_supported_hi = static_cast<unsigned>(regs[3]);
    const uint64_t xcr0 = xgetbv(0);

    auto bit = [](unsigned v, unsigned b) { return ((v >> b) & 1u) != 0; };

    printf("== CPUID ==\n");
    printf("brand: %s\n", brand);
    printf("max_leaf=%u max_ext=0x%08x family=%u model=%u stepping=%u\n",
            max_leaf, max_ext, fam, model, stepping);

    auto print_feat = [](const char *name, bool v) {
        printf("  %-14s: %s\n", name, v ? "yes" : "no");
    };

    printf("features (CPUID leaf 1 ECX/EDX):\n");
    print_feat("SSE3", bit(f1_ecx, 0));
    print_feat("SSSE3", bit(f1_ecx, 9));
    print_feat("SSE4.1", bit(f1_ecx, 19));
    print_feat("SSE4.2", bit(f1_ecx, 20));
    print_feat("POPCNT", bit(f1_ecx, 23));
    print_feat("MOVBE", bit(f1_ecx, 22));
    print_feat("XSAVE", bit(f1_ecx, 26));
    print_feat("OSXSAVE", bit(f1_ecx, 27));
    print_feat("AVX", bit(f1_ecx, 28));
    print_feat("FMA", bit(f1_ecx, 12));
    print_feat("F16C", bit(f1_ecx, 29));
    print_feat("RDRAND", bit(f1_ecx, 30));

    printf("features (CPUID leaf 7 subleaf 0 EBX/ECX):\n");
    print_feat("BMI1", bit(f7_0_ebx, 3));
    print_feat("BMI2", bit(f7_0_ebx, 8));
    print_feat("AVX2", bit(f7_0_ebx, 5));
    print_feat("AVX512F", bit(f7_0_ebx, 16));
    print_feat("AVX512DQ", bit(f7_0_ebx, 17));
    print_feat("AVX512IFMA", bit(f7_0_ebx, 21));
    print_feat("AVX512PF", bit(f7_0_ebx, 26));
    print_feat("AVX512ER", bit(f7_0_ebx, 27));
    print_feat("AVX512CD", bit(f7_0_ebx, 28));
    print_feat("AVX512BW", bit(f7_0_ebx, 30));
    print_feat("AVX512VL", bit(f7_0_ebx, 31));
    print_feat("AVX512VBMI", bit(f7_0_ecx, 1));
    print_feat("AVX512VNNI", bit(f7_0_ecx, 11));
    (void)f7_0_edx;
    printf("features (CPUID leaf 7 subleaf 1 EAX/EDX):\n");
    print_feat("AVX_VNNI", bit(f7_1_eax, 4));
    print_feat("AVX512_BF16", bit(f7_1_eax, 5));
    print_feat("AVX_VNNI_INT8", bit(f7_1_eax, 10));
    print_feat("AVX_NE_CONVERT", bit(f7_1_eax, 14));
    print_feat("AMX_BF16", bit(f7_1_edx, 22));
    print_feat("AMX_TILE", bit(f7_1_edx, 24));
    print_feat("AMX_INT8", bit(f7_1_edx, 25));
    (void)f7_2_edx;

    printf("XCR0 supported low=0x%08x high=0x%08x, current XCR0=0x%016llx\n",
            xcr0_supported_lo, xcr0_supported_hi,
            static_cast<unsigned long long>(xcr0));
    printf("OS-enabled state: x87=%d SSE=%d AVX=%d opmask=%d ZMM_Hi256=%d Hi16_ZMM=%d\n",
            static_cast<int>(xcr0 & 1), static_cast<int>((xcr0 >> 1) & 1),
            static_cast<int>((xcr0 >> 2) & 1), static_cast<int>((xcr0 >> 5) & 1),
            static_cast<int>((xcr0 >> 6) & 1), static_cast<int>((xcr0 >> 7) & 1));

    printf("\n== Windows topology ==\n");
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationAll, nullptr, &len);
    std::vector<unsigned char> buf(len);
    if (GetLogicalProcessorInformationEx(RelationAll, reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()), &len)) {
        int core_idx = 0;
        int cache_idx = 0;
        unsigned char *p = buf.data();
        unsigned char *end = p + len;
        while (p < end) {
            auto *info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(p);
            if (info->Relationship == RelationProcessorCore) {
                const auto &pc = info->Processor;
                printf("core[%d]: efficiencyClass=%u smt=%d groupCount=%u mask={%s} flags=0x%x\n",
                        core_idx++, pc.EfficiencyClass, (pc.Flags & LTP_PC_SMT) ? 1 : 0,
                        pc.GroupCount, mask_to_string(pc.GroupMask[0].Mask).c_str(), pc.Flags);
            } else if (info->Relationship == RelationCache) {
                const auto &c = info->Cache;
                const char *type = c.Type == CacheUnified ? "unified" : (c.Type == CacheData ? "data" : (c.Type == CacheInstruction ? "instruction" : "other"));
                printf("cache[%d]: L%u %s size=%u KB line=%u B assoc=%u group=%u mask={%s}\n",
                        cache_idx++, c.Level, type, c.CacheSize / 1024, c.LineSize,
                        c.Associativity, c.GroupMask.Group, mask_to_string(c.GroupMask.Mask).c_str());
            } else if (info->Relationship == RelationNumaNode) {
                printf("numa: node=%u\n", info->NumaNode.NodeNumber);
            }
            p += info->Size;
        }
    } else {
        printf("GetLogicalProcessorInformationEx failed: %lu\n", GetLastError());
    }

    DWORD_PTR process_mask = 0, system_mask = 0;
    GetProcessAffinityMask(GetCurrentProcess(), &process_mask, &system_mask);
    printf("process affinity mask=0x%llx, system affinity mask=0x%llx\n",
            static_cast<unsigned long long>(process_mask),
            static_cast<unsigned long long>(system_mask));
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    printf("activeProcessorMask=0x%llx numberOfProcessors=%lu processorGroups=%u\n",
            static_cast<unsigned long long>(si.dwActiveProcessorMask),
            si.dwNumberOfProcessors, GetActiveProcessorGroupCount());

    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        printf("memory: total=%.2f GiB avail=%.2f GiB load=%lu%%\n",
                ms.ullTotalPhys / 1073741824.0, ms.ullAvailPhys / 1073741824.0,
                ms.dwMemoryLoad);
    }
    return 0;
}
