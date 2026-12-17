#include <cstdio>
#include <cstring>
#include <vector>

int main(int argc, char **argv) {
    const bool clean = argc > 1 && std::strcmp(argv[1], "clean") == 0;
    if (clean) {
        std::vector<int> v(4, 7);
        std::printf("ASAN_CONTROL clean_ok sum=%d\n", v[0] + v[3]);
        return 0;
    }
    int *p = new int[4];
    p[0] = 1;
    volatile int *vp = p;
    vp[4] = 42; // deliberate heap-buffer-overflow for negative control
    const int value = p[0];
    delete[] p;
    std::printf("ASAN_CONTROL error_not_detected value=%d\n", value);
    return 0;
}
