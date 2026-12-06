// Replays the numa backend's page placement without llama.cpp or CUDA: one mmap, mbind of every placed range,
// padding zeroed, then the tensor data written in 64 MiB chunks, then the node of every page (move_pages).
// Tells kernel behavior (page size, large folios, the HBM node) apart from what the llama.cpp loader does.
// Build: g++ -O2 -std=c++17 -o placement_replay placement_replay.cpp
// Usage: placement_replay RANGES.txt DEV_NODE HOST_NODE [nohuge]   (RANGES.txt from replay_ranges.py)
#include <linux/mempolicy.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

struct range { size_t off, size; bool dev; };
struct tensor { size_t off, nbytes, alloc; std::vector<range> r; };

static void bind(char * p, size_t n, int node) {
    unsigned long mask[16] = {0};
    mask[node / 64] |= 1UL << (node % 64);
    if (syscall(SYS_mbind, p, n, MPOL_BIND, mask, sizeof(mask) * 8, MPOL_MF_STRICT | MPOL_MF_MOVE) != 0) {
        fprintf(stderr, "mbind(%p, %zu, node %d) failed: %s\n", (void *) p, n, node, strerror(errno));
        exit(1);
    }
}

int main(int argc, char ** argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s RANGES.txt DEV_NODE HOST_NODE [nohuge]\n", argv[0]); return 1; }
    const int dev = atoi(argv[2]), host = atoi(argv[3]);
    const bool nohuge = argc > 4 && std::string(argv[4]) == "nohuge";
    std::ifstream f(argv[1]);
    std::string tag, name;
    size_t a, b, c, end = 0;
    std::vector<tensor> ts;
    while (f >> tag) {
        if (tag == "T") { f >> a >> b >> c >> name; ts.push_back({a, b, c, {}}); }
        else if (tag == "R") { f >> a >> b >> c; ts.back().r.push_back({a, b, c != 0}); }
        else if (tag == "END") { f >> end; }
    }
    const size_t pg = (size_t) sysconf(_SC_PAGESIZE);
    char * base = (char *) mmap(nullptr, end, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (base == MAP_FAILED) { perror("mmap"); return 1; }
    if (nohuge && madvise(base, end, MADV_NOHUGEPAGE) != 0) { perror("madvise"); return 1; }
    bind(base, end, host);
    for (auto & t : ts) {
        for (auto & r : t.r) bind(base + r.off, r.size, r.dev ? dev : host);
        memset(base + t.off + t.nbytes, 0, t.alloc - t.nbytes);
    }
    std::vector<char> src(64u << 20, 7);
    for (auto & t : ts) {
        for (size_t o = 0; o < t.nbytes; o += src.size()) {
            memcpy(base + t.off + o, src.data(), std::min(src.size(), t.nbytes - o));
        }
    }
    size_t n[2][3] = {}, first = 0, last = 0, inner = 0;
    int shown = 0;
    std::vector<void *> pages;
    std::vector<int> st;
    for (auto & t : ts) {
        for (auto & r : t.r) {
            pages.clear();
            for (size_t o = r.off; o < r.off + r.size; o += pg) pages.push_back(base + o);
            st.assign(pages.size(), INT_MIN);
            if (syscall(SYS_move_pages, 0, pages.size(), pages.data(), nullptr, st.data(), 0) != 0) { perror("move_pages"); return 1; }
            const int want = r.dev ? dev : host;
            for (size_t i = 0; i < st.size(); i++) {
                n[r.dev ? 0 : 1][st[i] == want ? 0 : st[i] >= 0 ? 1 : 2]++;
                if (st[i] != want && st[i] >= 0) {
                    (i == 0 ? first : i + 1 == st.size() ? last : inner)++;
                    if (shown++ < 12) printf("  misplaced: off 0x%zx node %d, %s range 0x%zx+0x%zx page %zu/%zu\n",
                                             r.off + i * pg, st[i], r.dev ? "device" : "host", r.off, r.size, i, st.size());
                }
            }
        }
    }
    const double MiB = pg / 1048576.0;
    printf("replay%s (page %zu, %zu tensors): device ranges %.2f MiB on node %d, %.2f MiB elsewhere, %.2f MiB absent; "
           "host ranges %.2f MiB on node %d, %.2f MiB elsewhere, %.2f MiB absent; misplaced first/last/interior %zu/%zu/%zu\n",
           nohuge ? " nohuge" : "", pg, ts.size(), n[0][0] * MiB, dev, n[0][1] * MiB, n[0][2] * MiB,
           n[1][0] * MiB, host, n[1][1] * MiB, n[1][2] * MiB, first, last, inner);
    munmap(base, end);
    return 0;
}
