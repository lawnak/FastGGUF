// fastgguf.c — GGUF inference engine in C with AVX2 kernels
// Supported architectures: Gemma (gemma*) / Qwen (qwen2, qwen3, qwen3moe) / Mistral and Llama (llama)
// Gemma path ported from the verified Go version; architecture matches llama.cpp (src/models/gemma4.cpp)
//
// Build (Windows with w64devkit or MSYS2):
//   gcc -O3 -march=native -fopenmp -o fastgguf.exe fastgguf.c -lm -lws2_32
// Build (Linux):
//   gcc -O3 -march=native -fopenmp -o fastgguf fastgguf.c -lm -ldl
//
// Usage:
//   fastgguf chat    model.gguf [ctx] [--temp 1.0] [--top-k 64] [--top-p 0.95]
//                    [--repeat-penalty 1.0] [--repeat-last-n 64] [--max-tokens 512] [--seed N]
//   fastgguf serve   model.gguf [model2.gguf ...] [port] [ctx]
//   fastgguf inspect model.gguf
//   fastgguf dump    model.gguf
//   fastgguf gpu
//   fastgguf selftest
// chat and serve also take --device auto|cpu|gpu|<n>|ask (where the model runs; ask = menu at start-up)

#include <stdio.h>
#include <stdlib.h>
#include <stdarg.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>

#ifdef _OPENMP
#include <omp.h>
#else
static int omp_get_thread_num(void) { return 0; }
static int omp_get_max_threads(void) { return 1; }
#endif

#if defined(__AVX2__)
#include <immintrin.h>
#endif
#if defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#endif

// AVX without AVX2 (AMD Jaguar in the PS4 / Xbox One, Intel Ivy Bridge): the integer kernels use
// 128-bit SSSE3/SSE4.1 instructions and the float math 256-bit AVX. There is no FMA, so mul + add
#if !defined(__AVX2__) && defined(__AVX__) && defined(__F16C__) && defined(__SSSE3__) && defined(__SSE4_1__)
#define FG_AVX1 1
#include <immintrin.h>
#endif

// which instruction set this build's kernels use (shown at start-up)
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
#define FG_CPU_BUILD "AVX-512 VNNI"
#elif defined(__AVXVNNI__)
#define FG_CPU_BUILD "AVX2 + AVX-VNNI"
#elif defined(__AVX2__)
#define FG_CPU_BUILD "AVX2"
#elif defined(FG_AVX1)
#define FG_CPU_BUILD "AVX (no AVX2)"
#else
#define FG_CPU_BUILD "generic (no AVX2)"
#endif

// entry points: normally one main() chosen by FG_SERVER_MAIN / FG_CONSOLE_MAIN. The portable
// build compiles this file once per instruction set with FG_VARIANT=<name>; then all three
// entry points are built under names like fg_main_server_avx2, and dispatch.c picks one
#if defined(FG_VARIANT)
#define FG_CAT2(a, b) a##_##b
#define FG_CAT(a, b) FG_CAT2(a, b)
#define FG_MAIN_FULL    FG_CAT(fg_main_full, FG_VARIANT)
#define FG_MAIN_SERVER  FG_CAT(fg_main_server, FG_VARIANT)
#define FG_MAIN_CONSOLE FG_CAT(fg_main_console, FG_VARIANT)
#define FG_BUILD_SERVER 1
#define FG_BUILD_CONSOLE 1
#define FG_BUILD_FULL 1
#else
#define FG_MAIN_FULL    main
#define FG_MAIN_SERVER  main
#define FG_MAIN_CONSOLE main
#if defined(FG_SERVER_MAIN)
#define FG_BUILD_SERVER 1
#elif defined(FG_CONSOLE_MAIN)
#define FG_BUILD_CONSOLE 1
#else
#define FG_BUILD_FULL 1
#endif
#endif

#if defined(__GNUC__)
#define MAYBE_UNUSED __attribute__((unused))
#else
#define MAYBE_UNUSED
#endif

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <io.h>
#include <fcntl.h>
#include <shellapi.h>
#else
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#endif

// -------------------------------------------------------------------------
// Parallel loops of the generation and prompt paths. One token runs 80-200 short loops, so starting and ending a
// loop has to cost next to nothing. libgomp does that in about 1 us on Linux (futex + spinning), but
// MinGW's libgomp goes through semaphores and needs ~45 us per loop, even with OMP_WAIT_POLICY=active:
// 4-9 ms per token. So on Windows these loops run on a small pool whose threads wait spinning for up
// to FG_SPIN_US after a loop, and sleep after that. Everywhere else, and with FASTGGUF_POOL=0, they
// are ordinary OpenMP loops. Loading uses OpenMP on every system.
//
// FG_PAR_FOR(n, chunk, sched, fn, ctx): fn(ctx, i0, i1) over 0 <= i < n. The pool hands out at least
// chunk iterations at a time, shrinking shares first (guided); OpenMP uses sched. Inside,
// fg_thread_num() (not omp_get_thread_num()) is the thread's number.
// -------------------------------------------------------------------------
typedef void (*fg_range_fn)(void *ctx, int64_t i0, int64_t i1);

#if defined(_WIN32) && defined(_OPENMP)
#define FG_POOL 1
#ifndef FG_SPIN_US
#define FG_SPIN_US 200
#endif
#define FG_POOL_MAX 64
#define FG_OPEN ((uint64_t)1 << 31)
static struct {
    int state;                       // 0 not started, 1 running, -1 off
    int nt;                          // threads, the calling one included
    // the current loop: written only while no worker is in it
    fg_range_fn fn;
    void *ctx;
    int64_t n, chunk;
    _Alignas(64) int64_t next;       // first iteration not handed out yet
    // loop number << 32 | open flag | workers in the loop. A worker joins with a compare-and-swap
    // while the loop is open; the caller closes it when all iterations are handed out, and waits only
    // for the workers that joined, not for one that Windows has taken off its core
    _Alignas(64) uint64_t gate;
    _Alignas(64) int busy;           // a loop is running
    int sleepers;                    // workers asleep (or about to be)
    SRWLOCK lock;
    CONDITION_VARIABLE wake;
} g_pool;
static __thread int tls_pool_id;     // 0 outside the pool's own threads

static inline int fg_thread_num(void) { return tls_pool_id ? tls_pool_id : omp_get_thread_num(); }

static inline void fg_pause(void) {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#else
    YieldProcessor();
#endif
}

static void pool_work(void) {
    fg_range_fn fn = g_pool.fn;
    void *ctx = g_pool.ctx;
    int64_t n = g_pool.n, chunk = g_pool.chunk, nt2 = 2 * (int64_t)g_pool.nt;
    int64_t i = __atomic_load_n(&g_pool.next, __ATOMIC_RELAXED);
    while (i < n) {
        int64_t c = (n - i + nt2 - 1) / nt2;
        if (c < chunk) c = chunk;
        if (c > n - i) c = n - i;
        if (!__atomic_compare_exchange_n(&g_pool.next, &i, i + c, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) continue;
        fn(ctx, i, i + c);
        i = __atomic_load_n(&g_pool.next, __ATOMIC_RELAXED);
    }
}

static DWORD WINAPI pool_thread(LPVOID arg) {
    tls_pool_id = (int)(intptr_t)arg;
    LARGE_INTEGER f, t0, t;
    QueryPerformanceFrequency(&f);
    int64_t limit = f.QuadPart * FG_SPIN_US / 1000000;
    uint32_t seen = 0;                // number of the last loop this worker is done with
    for (;;) {
        uint64_t g;
        QueryPerformanceCounter(&t0);
        for (int k = 1; (uint32_t)((g = __atomic_load_n(&g_pool.gate, __ATOMIC_ACQUIRE)) >> 32) == seen; k++) {
            fg_pause();
            if (k % 256) continue;
            QueryPerformanceCounter(&t);
            if (t.QuadPart - t0.QuadPart < limit) continue;
            // sleepers goes up before gate is checked again, and pool_run changes gate before it
            // looks at sleepers, so one of the two always sees the other: no lost wake-up
            AcquireSRWLockExclusive(&g_pool.lock);
            __atomic_add_fetch(&g_pool.sleepers, 1, __ATOMIC_SEQ_CST);
            while ((uint32_t)(__atomic_load_n(&g_pool.gate, __ATOMIC_SEQ_CST) >> 32) == seen)
                SleepConditionVariableSRW(&g_pool.wake, &g_pool.lock, INFINITE, 0);
            __atomic_sub_fetch(&g_pool.sleepers, 1, __ATOMIC_SEQ_CST);
            ReleaseSRWLockExclusive(&g_pool.lock);
        }
        if ((g & FG_OPEN) && !__atomic_compare_exchange_n(&g_pool.gate, &g, g + 1, 0, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED))
            continue;                 // another worker joined or the loop closed meanwhile: look again
        seen = (uint32_t)(g >> 32);
        if (!(g & FG_OPEN)) continue; // too late for this loop
        pool_work();
        __atomic_sub_fetch(&g_pool.gate, 1, __ATOMIC_RELEASE);
    }
    return 0;
}

static void pool_start(void) {
    const char *e = getenv("FASTGGUF_POOL");
    int nt = omp_get_max_threads();
    if (nt > FG_POOL_MAX || (e && strcmp(e, "0") == 0)) { g_pool.state = -1; return; }
    InitializeSRWLock(&g_pool.lock);
    InitializeConditionVariable(&g_pool.wake);
    g_pool.nt = 1;
    for (int i = 1; i < nt; i++) {
        HANDLE h = CreateThread(NULL, 0, pool_thread, (LPVOID)(intptr_t)i, 0, NULL);
        if (!h) break;
        CloseHandle(h);
        g_pool.nt++;
    }
    g_pool.state = 1;
}

// returns 0 when the loop has to run with OpenMP (pool off, or busy with another caller's loop)
static int pool_run(int64_t n, int64_t chunk, fg_range_fn fn, void *ctx) {
    if (g_pool.state < 0 || __atomic_exchange_n(&g_pool.busy, 1, __ATOMIC_ACQUIRE)) return 0;
    if (g_pool.state == 0) pool_start();
    if (g_pool.state < 0) { __atomic_store_n(&g_pool.busy, 0, __ATOMIC_RELEASE); return 0; }
    if (g_pool.nt == 1 || n <= chunk) {
        if (n > 0) fn(ctx, 0, n);
    } else {
        g_pool.fn = fn; g_pool.ctx = ctx; g_pool.n = n; g_pool.chunk = chunk;
        __atomic_store_n(&g_pool.next, 0, __ATOMIC_RELAXED);
        uint64_t num = (__atomic_load_n(&g_pool.gate, __ATOMIC_RELAXED) >> 32) + 1;
        __atomic_store_n(&g_pool.gate, num << 32 | FG_OPEN, __ATOMIC_SEQ_CST);
        if (__atomic_load_n(&g_pool.sleepers, __ATOMIC_SEQ_CST) > 0) {
            AcquireSRWLockExclusive(&g_pool.lock);
            ReleaseSRWLockExclusive(&g_pool.lock);
            WakeAllConditionVariable(&g_pool.wake);
        }
        pool_work();
        uint64_t in = __atomic_and_fetch(&g_pool.gate, ~FG_OPEN, __ATOMIC_ACQUIRE);
        for (int k = 0; (uint32_t)in != 0; k++) {
            if (k < 4096) fg_pause();
            else SwitchToThread();    // a worker lost its core to another program: let it run
            in = __atomic_load_n(&g_pool.gate, __ATOMIC_ACQUIRE);
        }
    }
    __atomic_store_n(&g_pool.busy, 0, __ATOMIC_RELEASE);
    return 1;
}
#else
#define FG_POOL 0
static inline int fg_thread_num(void) { return omp_get_thread_num(); }
static inline int pool_run(int64_t n, int64_t chunk, fg_range_fn fn, void *ctx) {
    (void)n; (void)chunk; (void)fn; (void)ctx;
    return 0;
}
#endif

#define FG_PRAGMA(x) _Pragma(#x)
#define FG_PAR_FOR(n, chunk, sched, fn, ctx) do {                                           \
    int64_t par_n = (n);                                                                    \
    if (!pool_run(par_n, chunk, fn, ctx)) {                                                 \
        FG_PRAGMA(omp parallel for schedule sched)                                         \
        for (int64_t par_i = 0; par_i < par_n; par_i++) fn(ctx, par_i, par_i + 1);          \
    }                                                                                       \
} while (0)


// =========================================================================
// fp16 / bf16 — full conversion table (65536 entries) for speed
// =========================================================================

static float g_fp16_tbl[65536];

static float fp16_to_float_sw(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    uint32_t exp  = (h >> 10) & 0x1f;
    uint32_t mant = h & 0x03ff;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) { f = sign; }
        else {
            exp = 1;
            while (!(mant & 0x0400)) { mant <<= 1; exp--; }
            mant &= 0x03ff;
            exp += 127 - 15;
            f = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7f800000u | (mant << 13);
    } else {
        exp += 127 - 15;
        f = sign | (exp << 23) | (mant << 13);
    }
    float out; memcpy(&out, &f, 4); return out;
}

static void fp16_init(void) {
    for (int i = 0; i < 65536; i++) g_fp16_tbl[i] = fp16_to_float_sw((uint16_t)i);
}
#define FP16(h) g_fp16_tbl[(uint16_t)(h)]

static inline float bf16_to_float(uint16_t b) {
    uint32_t f = (uint32_t)b << 16;
    float out; memcpy(&out, &f, 4); return out;
}

static inline uint16_t rd_u16(const uint8_t *p) { uint16_t v; memcpy(&v, p, 2); return v; }
static inline uint32_t rd_u32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static inline uint64_t rd_u64(const uint8_t *p) { uint64_t v; memcpy(&v, p, 8); return v; }
static inline float    rd_f32(const uint8_t *p) { float v;    memcpy(&v, p, 4); return v; }

// =========================================================================
// mmap (Windows + POSIX)
// =========================================================================

typedef struct {
    uint8_t *data;
    uint64_t size;
#ifdef _WIN32
    HANDLE file, mapping;
#else
    int fd;
#endif
} mmap_t;

static int mmap_open(mmap_t *m, const char *path) {
    memset(m, 0, sizeof(*m));
#ifdef _WIN32
    // path is UTF-8 (see utf8_argv) — CreateFileW accepts non-ASCII (e.g. Arabic) names, unlike CreateFileA
    int wn = MultiByteToWideChar(CP_UTF8, 0, path, -1, NULL, 0);
    if (wn <= 0) return -1;
    wchar_t *wpath = (wchar_t *)malloc((size_t)wn * sizeof(wchar_t));
    MultiByteToWideChar(CP_UTF8, 0, path, -1, wpath, wn);
    m->file = CreateFileW(wpath, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING,
                          FILE_ATTRIBUTE_NORMAL, NULL);
    free(wpath);
    if (m->file == INVALID_HANDLE_VALUE) return -1;
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(m->file, &sz)) { CloseHandle(m->file); return -1; }
    m->size = (uint64_t)sz.QuadPart;
    m->mapping = CreateFileMappingA(m->file, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!m->mapping) { CloseHandle(m->file); return -1; }
    m->data = (uint8_t *)MapViewOfFile(m->mapping, FILE_MAP_READ, 0, 0, 0);
    if (!m->data) { CloseHandle(m->mapping); CloseHandle(m->file); return -1; }
#else
    m->fd = open(path, O_RDONLY);
    if (m->fd < 0) return -1;
    struct stat st;
    if (fstat(m->fd, &st) < 0) { close(m->fd); return -1; }
    m->size = (uint64_t)st.st_size;
    m->data = MAP_FAILED;
#if defined(MADV_HUGEPAGE)
    // map at a 2 MB-aligned address and ask for huge pages: on Linux 6.x the page cache can then
    // hold the file in 2 MB pieces that are mapped with one TLB entry each instead of 512, which
    // makes streaming the weights during generation ~5 % faster. Older kernels ignore the hint;
    // FASTGGUF_THP=0 turns it off
    const char *thp = getenv("FASTGGUF_THP");
    if (!thp || strcmp(thp, "0") != 0) {
        const size_t A = (size_t)2 << 20;
        uint8_t *res = (uint8_t *)mmap(NULL, m->size + A, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (res != MAP_FAILED) {
            uint8_t *al = (uint8_t *)(((uintptr_t)res + A - 1) & ~(uintptr_t)(A - 1));
            m->data = (uint8_t *)mmap(al, m->size, PROT_READ, MAP_SHARED | MAP_FIXED, m->fd, 0);
            if (al > res) munmap(res, al - res);
            size_t tail = (size_t)(res + m->size + A - (al + m->size));
            if (tail) munmap(al + m->size, tail);
            if (m->data != MAP_FAILED) madvise(m->data, m->size, MADV_HUGEPAGE);
        }
    }
#endif
    if (m->data == MAP_FAILED) m->data = (uint8_t *)mmap(NULL, m->size, PROT_READ, MAP_SHARED, m->fd, 0);
    if (m->data == MAP_FAILED) { close(m->fd); return -1; }
#endif
    return 0;
}

MAYBE_UNUSED static void mmap_close(mmap_t *m) {
#ifdef _WIN32
    if (m->data) UnmapViewOfFile(m->data);
    if (m->mapping) CloseHandle(m->mapping);
    if (m->file && m->file != INVALID_HANDLE_VALUE) CloseHandle(m->file);
#else
    if (m->data && m->data != MAP_FAILED) munmap(m->data, m->size);
    if (m->fd >= 0) close(m->fd);
#endif
    memset(m, 0, sizeof(*m));
}

// =========================================================================
// GGML types
// =========================================================================

enum {
    T_F32 = 0, T_F16 = 1, T_Q4_0 = 2, T_Q4_1 = 3,
    T_Q5_0 = 6, T_Q5_1 = 7, T_Q8_0 = 8,
    T_Q2_K = 10, T_Q3_K = 11, T_Q4_K = 12, T_Q5_K = 13, T_Q6_K = 14,
    T_IQ4_NL = 20, T_IQ4_XS = 23,
    T_BF16 = 30, T_F8_E4M3 = 43,
};

static const char *type_name(uint32_t t) {
    switch (t) {
    case T_F32: return "F32";   case T_F16: return "F16";  case T_BF16: return "BF16";
    case T_Q4_0: return "Q4_0"; case T_Q4_1: return "Q4_1";
    case T_Q5_0: return "Q5_0"; case T_Q5_1: return "Q5_1"; case T_Q8_0: return "Q8_0";
    case T_Q2_K: return "Q2_K"; case T_Q3_K: return "Q3_K"; case T_Q4_K: return "Q4_K";
    case T_Q5_K: return "Q5_K"; case T_Q6_K: return "Q6_K";
    case T_IQ4_NL: return "IQ4_NL"; case T_IQ4_XS: return "IQ4_XS";
    case T_F8_E4M3: return "F8_E4M3";
    default: { static char b[32]; snprintf(b, 32, "TYPE_%u", t); return b; }
    }
}

static int block_size_of(uint32_t t, uint64_t *elems, uint64_t *bytes) {
    switch (t) {
    case T_F32:  *elems = 1;   *bytes = 4;   return 0;
    case T_F16: case T_BF16: *elems = 1; *bytes = 2; return 0;
    case T_F8_E4M3: *elems = 1; *bytes = 1; return 0;
    case T_Q4_0: *elems = 32;  *bytes = 18;  return 0;
    case T_Q4_1: *elems = 32;  *bytes = 20;  return 0;
    case T_Q5_0: *elems = 32;  *bytes = 22;  return 0;
    case T_Q5_1: *elems = 32;  *bytes = 24;  return 0;
    case T_Q8_0: *elems = 32;  *bytes = 34;  return 0;
    case T_Q2_K: *elems = 256; *bytes = 84;  return 0;
    case T_Q3_K: *elems = 256; *bytes = 110; return 0;
    case T_Q4_K: *elems = 256; *bytes = 144; return 0;
    case T_Q5_K: *elems = 256; *bytes = 176; return 0;
    case T_Q6_K: *elems = 256; *bytes = 210; return 0;
    case T_IQ4_NL: *elems = 32;  *bytes = 18;  return 0;
    case T_IQ4_XS: *elems = 256; *bytes = 136; return 0;
    default: return -1;
    }
}

static uint64_t tensor_nbytes(uint32_t t, uint64_t elems) {
    uint64_t be, bb;
    if (block_size_of(t, &be, &bb) != 0) return 0;
    return ((elems + be - 1) / be) * bb;
}

static uint64_t row_stride(uint32_t t, uint64_t cols) { return tensor_nbytes(t, cols); }

// =========================================================================
// GGUF reader
// =========================================================================

typedef struct {
    char name[128];
    uint32_t type;
    int n_dims;
    uint64_t ne[4];
    const uint8_t *data;
    uint64_t nbytes;
    void *gpu;          // cl_mem — copy of the weights on the GPU (NULL = on the CPU)
    const uint8_t *rp;  // the same weights re-arranged for the CPU kernels (q4kx8_t / q40x8_t), or NULL
} tensor_t;

enum { KV_STR, KV_NUM, KV_INT_ARR, KV_STR_ARR, KV_FLT_ARR };

typedef struct {
    char key[96];
    int kind;
    char *str;          // KV_STR
    double num;         // KV_NUM
    int *iarr;          // KV_INT_ARR
    int64_t *larr;      // KV_INT_ARR at full width (64-bit hash constants of Qwen 4)
    size_t iarr_n;
    char **sarr;        // KV_STR_ARR
    size_t sarr_n;
    float *farr;        // KV_FLT_ARR (f32 arrays: tokenizer.ggml.scores)
    size_t farr_n;
} kv_t;

typedef struct {
    mmap_t map;
    uint32_t version;
    uint64_t alignment;
    kv_t *kvs;
    size_t n_kvs;
    tensor_t *tensors;
    size_t n_tensors;
} gguf_t;

typedef struct { const uint8_t *b; uint64_t pos, size; int err; } rdr_t;

static int rneed(rdr_t *r, uint64_t n) {
    // as a subtraction: with a huge n from the file, pos + n would wrap around and pass the check
    if (r->err || r->pos > r->size || n > r->size - r->pos) { r->err = 1; return -1; }
    return 0;
}
static uint8_t  ru8(rdr_t *r)  { if (rneed(r,1)) return 0; return r->b[r->pos++]; }
static uint16_t ru16(rdr_t *r) { if (rneed(r,2)) return 0; uint16_t v=rd_u16(r->b+r->pos); r->pos+=2; return v; }
static uint32_t ru32(rdr_t *r) { if (rneed(r,4)) return 0; uint32_t v=rd_u32(r->b+r->pos); r->pos+=4; return v; }
static uint64_t ru64(rdr_t *r) { if (rneed(r,8)) return 0; uint64_t v=rd_u64(r->b+r->pos); r->pos+=8; return v; }
static float    rf32(rdr_t *r) { uint32_t v=ru32(r); float f; memcpy(&f,&v,4); return f; }
static double   rf64(rdr_t *r) { uint64_t v=ru64(r); double f; memcpy(&f,&v,8); return f; }

// reads a GGUF string into newly allocated NUL-terminated memory
static char *rstr(rdr_t *r) {
    uint64_t n = ru64(r);
    if (rneed(r, n)) return NULL;
    char *s = (char *)malloc((size_t)n + 1);   // n ≤ the bytes left in the file, so n + 1 cannot wrap
    if (!s) { r->err = 1; return NULL; }
    memcpy(s, r->b + r->pos, n);
    s[n] = 0;
    r->pos += n;
    return s;
}

static double read_scalar(rdr_t *r, uint32_t vt) {
    switch (vt) {
    case 0:  return (double)ru8(r);            // u8
    case 1:  return (double)(int8_t)ru8(r);    // i8
    case 2:  return (double)ru16(r);           // u16
    case 3:  return (double)(int16_t)ru16(r);  // i16
    case 4:  return (double)ru32(r);           // u32
    case 5:  return (double)(int32_t)ru32(r);  // i32
    case 6:  return (double)rf32(r);           // f32
    case 7:  return (double)ru8(r);            // bool
    case 10: return (double)ru64(r);           // u64
    case 11: return (double)(int64_t)ru64(r);  // i64
    case 12: return rf64(r);                   // f64
    default: r->err = 1; return 0;
    }
}

// bytes of one GGUF scalar of type vt (0: not a fixed-size scalar — string, array or unknown)
static uint64_t gguf_scalar_size(uint32_t vt) {
    switch (vt) {
    case 0: case 1: case 7:  return 1;   // u8 i8 bool
    case 2: case 3:          return 2;   // u16 i16
    case 4: case 5: case 6:  return 4;   // u32 i32 f32
    case 10: case 11: case 12: return 8; // u64 i64 f64
    default: return 0;
    }
}

// meta_only: read the metadata and skip the tensor table (enough for the tokenizer,
// even when the file has tensor types this version cannot run)
static int gguf_open_ex(gguf_t *g, const char *path, int meta_only) {
    memset(g, 0, sizeof(*g));
    g->alignment = 32;
    if (mmap_open(&g->map, path) != 0) {
        fprintf(stderr, "cannot open %s\n", path);
        return -1;
    }
    if (g->map.size < 16 || memcmp(g->map.data, "GGUF", 4) != 0) {
        fprintf(stderr, "not a GGUF file\n");
        return -1;
    }
    rdr_t r = { g->map.data, 4, g->map.size, 0 };
    g->version = ru32(&r);
    uint64_t n_tensors = ru64(&r);
    uint64_t n_kvs = ru64(&r);
    if (r.err) { fprintf(stderr, "truncated GGUF header\n"); return -1; }
    // v1 stored lengths as u32 and would be misread; later versions are unknown (llama.cpp does the same)
    if (g->version < 2 || g->version > 3) {
        fprintf(stderr, "unsupported GGUF version %u (only v2 and v3)\n", g->version);
        return -1;
    }

    // the counts come from the file: every metadata entry takes at least 12 bytes (key length + value
    // type), so more entries than the rest of the file can hold means a corrupt header — this also
    // keeps the allocation size below from overflowing
    if (n_kvs > (r.size - r.pos) / 12) {
        fprintf(stderr, "corrupt metadata count %llu\n", (unsigned long long)n_kvs);
        return -1;
    }
    g->kvs = (kv_t *)calloc(n_kvs ? (size_t)n_kvs : 1, sizeof(kv_t));
    if (!g->kvs) { fprintf(stderr, "out of memory reading metadata\n"); return -1; }
    g->n_kvs = n_kvs;

    for (uint64_t i = 0; i < n_kvs && !r.err; i++) {
        char *key = rstr(&r);
        if (!key) { fprintf(stderr, "metadata parse error\n"); return -1; }
        kv_t *kv = &g->kvs[i];
        snprintf(kv->key, sizeof(kv->key), "%s", key);
        free(key);
        uint32_t vt = ru32(&r);
        if (vt == 8) { // string
            kv->kind = KV_STR;
            kv->str = rstr(&r);
        } else if (vt == 9) { // array
            uint32_t et = ru32(&r);
            uint64_t n = ru64(&r);
            if (r.err) break;
            // n comes from the file: allocating n * size without this check could wrap around to a
            // small buffer that the loop below then writes past. Each element takes at least esz bytes
            // (a string at least its 8-byte length), so n can be no larger than the bytes left / esz
            uint64_t esz = et == 8 ? 8 : gguf_scalar_size(et);
            if (n > 0 && (esz == 0 || n > (r.size - r.pos) / esz)) { r.err = 1; break; }
            if (et == 8) {
                kv->kind = KV_STR_ARR;
                kv->sarr = (char **)calloc(n ? (size_t)n : 1, sizeof(char *));
                if (!kv->sarr) { r.err = 1; break; }
                kv->sarr_n = n;
                for (uint64_t j = 0; j < n && !r.err; j++) kv->sarr[j] = rstr(&r);
            } else if (et == 4 || et == 5 || et == 7 || et == 0 || et == 1 || et == 10 || et == 11) {
                kv->kind = KV_INT_ARR;
                kv->iarr = (int *)malloc((n ? (size_t)n : 1) * sizeof(int));
                kv->larr = (int64_t *)malloc((n ? (size_t)n : 1) * sizeof(int64_t));
                if (!kv->iarr || !kv->larr) { r.err = 1; break; }
                kv->iarr_n = n;
                for (uint64_t j = 0; j < n && !r.err; j++) {
                    // 64-bit elements are read raw: a double would round values above 2^53
                    int64_t v = (et == 10 || et == 11) ? (int64_t)ru64(&r) : (int64_t)read_scalar(&r, et);
                    kv->larr[j] = v;
                    kv->iarr[j] = (int)v;
                }
            } else if (et == 6) { // f32 array (the SentencePiece piece scores)
                kv->kind = KV_FLT_ARR;
                kv->farr = (float *)malloc((n ? (size_t)n : 1) * sizeof(float));
                if (!kv->farr) { r.err = 1; break; }
                kv->farr_n = n;
                memcpy(kv->farr, r.b + r.pos, (size_t)n * 4);   // n * 4 ≤ the bytes left, checked above
                r.pos += n * 4;
            } else { // array of another type: skip it (n * esz ≤ the bytes left, checked above)
                kv->kind = KV_NUM;
                kv->num = (double)n;
                r.pos += n * esz;
            }
        } else {
            kv->kind = KV_NUM;
            kv->num = read_scalar(&r, vt);
        }
    }
    if (r.err) { fprintf(stderr, "metadata parse error\n"); return -1; }

    // alignment, if present: a power of two, as llama.cpp requires (0 or a fraction such as 0.5
    // would become 0 and divide by zero below)
    for (size_t i = 0; i < g->n_kvs; i++)
        if (strcmp(g->kvs[i].key, "general.alignment") == 0 && g->kvs[i].kind == KV_NUM) {
            double a = g->kvs[i].num;
            uint64_t ua = (a >= 1.0 && a <= 1073741824.0) ? (uint64_t)a : 0;
            if (ua == 0 || (double)ua != a || (ua & (ua - 1)) != 0) {
                fprintf(stderr, "bad general.alignment %g (must be a power of two)\n", a);
                return -1;
            }
            g->alignment = ua;
        }

    if (meta_only) return 0;
    // every tensor entry takes at least 24 bytes (name length, n_dims, type, offset)
    if (n_tensors > (r.size - r.pos) / 24) {
        fprintf(stderr, "corrupt tensor count %llu\n", (unsigned long long)n_tensors);
        return -1;
    }
    g->tensors = (tensor_t *)calloc(n_tensors ? (size_t)n_tensors : 1, sizeof(tensor_t));
    uint64_t *offsets = (uint64_t *)malloc((n_tensors ? (size_t)n_tensors : 1) * sizeof(uint64_t));
    if (!g->tensors || !offsets) {
        fprintf(stderr, "out of memory reading tensor headers\n");
        free(offsets);
        return -1;
    }
    g->n_tensors = n_tensors;

    for (uint64_t i = 0; i < n_tensors && !r.err; i++) {
        char *name = rstr(&r);
        if (!name) { fprintf(stderr, "tensor header parse error\n"); free(offsets); return -1; }
        tensor_t *t = &g->tensors[i];
        snprintf(t->name, sizeof(t->name), "%s", name);
        free(name);
        uint32_t nd = ru32(&r);
        if (r.err) break;
        // more than 4 dimensions: the extra sizes would be read as the type and the offset
        if (nd > 4) {
            fprintf(stderr, "tensor %s: %u dimensions (at most 4 supported)\n", t->name, nd);
            free(offsets);
            return -1;
        }
        t->n_dims = (int)nd;
        uint64_t elems = 1;
        for (int j = 0; j < t->n_dims; j++) {
            t->ne[j] = ru64(&r);
            // rows and columns are used as int everywhere, and the element count must not wrap:
            // a wrapped count gives a small nbytes, so the EOF check below would pass for a tensor
            // that is really far larger than the file
            if (t->ne[j] > (uint64_t)INT32_MAX ||
                (t->ne[j] != 0 && elems > ((uint64_t)1 << 60) / t->ne[j])) {
                fprintf(stderr, "tensor %s: shape out of range\n", t->name);
                free(offsets);
                return -1;
            }
            elems *= t->ne[j];
        }
        t->type = ru32(&r);
        offsets[i] = ru64(&r);
        // every row starts at a block boundary (row_stride rounds up): with a row that ends inside a
        // block, rows * stride would be larger than nbytes and the last rows would lie past the end
        uint64_t be, bb;
        if (block_size_of(t->type, &be, &bb) == 0 && t->ne[0] % be != 0) {
            fprintf(stderr, "tensor %s: rows of %llu values do not fill the %llu-value blocks of type %s\n", t->name,
                    (unsigned long long)t->ne[0], (unsigned long long)be, type_name(t->type));
            free(offsets);
            return -1;
        }
        t->nbytes = tensor_nbytes(t->type, elems);
        if (t->nbytes == 0) {
            fprintf(stderr, "tensor %s: unsupported type %s\n", t->name, type_name(t->type));
            free(offsets);
            return -1;
        }
    }
    if (r.err) { fprintf(stderr, "tensor header parse error\n"); free(offsets); return -1; }

    uint64_t data_start = ((r.pos + g->alignment - 1) / g->alignment) * g->alignment;
    for (uint64_t i = 0; i < n_tensors; i++) {
        uint64_t sz = g->map.size, off = offsets[i], nb = g->tensors[i].nbytes;
        // as subtractions: data_start + offset + nbytes can wrap around for an offset from the file
        if (data_start > sz || off > sz - data_start || nb > sz - data_start - off) {
            fprintf(stderr, "tensor %s extends past EOF\n", g->tensors[i].name);
            free(offsets);
            return -1;
        }
        g->tensors[i].data = g->map.data + data_start + off;
    }
    free(offsets);
    return 0;
}

static int gguf_open(gguf_t *g, const char *path) { return gguf_open_ex(g, path, 0); }

static kv_t *kv_find(gguf_t *g, const char *key) {
    for (size_t i = 0; i < g->n_kvs; i++)
        if (strcmp(g->kvs[i].key, key) == 0) return &g->kvs[i];
    return NULL;
}

static double kv_num(gguf_t *g, const char *key, double def) {
    kv_t *kv = kv_find(g, key);
    if (!kv) return def;
    if (kv->kind == KV_NUM) return kv->num;
    if (kv->kind == KV_INT_ARR && kv->iarr_n > 0) return (double)kv->iarr[0];
    return def;
}

static tensor_t *tensor_find(gguf_t *g, const char *name) {
    for (size_t i = 0; i < g->n_tensors; i++)
        if (strcmp(g->tensors[i].name, name) == 0) return &g->tensors[i];
    return NULL;
}

// =========================================================================
// Dequantization — ported 1:1 from the verified Go version
// =========================================================================

static void scale_min_k4(int j, const uint8_t *q, uint8_t *sc, uint8_t *m) {
    if (j < 4) { *sc = q[j] & 63; *m = q[j + 4] & 63; }
    else {
        *sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m  = (q[j + 4] >> 4)  | ((q[j] >> 6) << 4);
    }
}

// non-linear value table for the IQ4 family (same as llama.cpp kvalues_iq4nl)
static const int8_t kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};

static int dequantize_row(uint32_t type, const uint8_t *raw, float *out, int n) {
    switch (type) {
    case T_F32:
        for (int i = 0; i < n; i++) out[i] = rd_f32(raw + i * 4);
        return 0;
    case T_F16:
        for (int i = 0; i < n; i++) out[i] = FP16(rd_u16(raw + i * 2));
        return 0;
    case T_BF16:
        for (int i = 0; i < n; i++) out[i] = bf16_to_float(rd_u16(raw + i * 2));
        return 0;
    case T_F8_E4M3: // OCP FP8 (1 sign, 4 exponent, 3 mantissa bits, bias 7); 0x7F/0xFF are NaN
        for (int i = 0; i < n; i++) {
            uint8_t x = raw[i], ax = x & 0x7F, e = ax >> 3, mt = ax & 7;
            float v = ax == 0x7F ? NAN : e == 0 ? mt * (1.0f / 512.0f) : ldexpf(1.0f + mt / 8.0f, (int)e - 7);
            out[i] = (x & 0x80) ? -v : v;
        }
        return 0;
    case T_Q4_0: {
        int nb = (n + 31) / 32;
        for (int b = 0; b < nb; b++) {
            const uint8_t *p = raw + b * 18;
            float d = FP16(rd_u16(p));
            const uint8_t *qs = p + 2;
            int base = b * 32;
            for (int j = 0; j < 16; j++) {
                if (base + j < n)      out[base + j]      = d * (float)((int)(qs[j] & 0x0f) - 8);
                if (base + j + 16 < n) out[base + j + 16] = d * (float)((int)(qs[j] >> 4) - 8);
            }
        }
        return 0;
    }
    case T_Q4_1: {
        int nb = (n + 31) / 32;
        for (int b = 0; b < nb; b++) {
            const uint8_t *p = raw + b * 20;
            float d = FP16(rd_u16(p)), m = FP16(rd_u16(p + 2));
            const uint8_t *qs = p + 4;
            int base = b * 32;
            for (int j = 0; j < 16; j++) {
                if (base + j < n)      out[base + j]      = d * (float)(qs[j] & 0x0f) + m;
                if (base + j + 16 < n) out[base + j + 16] = d * (float)(qs[j] >> 4) + m;
            }
        }
        return 0;
    }
    case T_Q5_0: {
        int nb = (n + 31) / 32;
        for (int b = 0; b < nb; b++) {
            const uint8_t *p = raw + b * 22;
            float d = FP16(rd_u16(p));
            uint32_t qh = rd_u32(p + 2);
            const uint8_t *qs = p + 6;
            int base = b * 32;
            for (int j = 0; j < 16; j++) {
                uint8_t xh0 = (uint8_t)((qh >> j) << 4) & 0x10;
                uint8_t xh1 = (uint8_t)(qh >> (j + 12)) & 0x10;
                if (base + j < n)      out[base + j]      = d * (float)((int)((qs[j] & 0x0f) | xh0) - 16);
                if (base + j + 16 < n) out[base + j + 16] = d * (float)((int)((qs[j] >> 4) | xh1) - 16);
            }
        }
        return 0;
    }
    case T_Q5_1: {
        int nb = (n + 31) / 32;
        for (int b = 0; b < nb; b++) {
            const uint8_t *p = raw + b * 24;
            float d = FP16(rd_u16(p)), m = FP16(rd_u16(p + 2));
            uint32_t qh = rd_u32(p + 4);
            const uint8_t *qs = p + 8;
            int base = b * 32;
            for (int j = 0; j < 16; j++) {
                uint8_t xh0 = (uint8_t)((qh >> j) << 4) & 0x10;
                uint8_t xh1 = (uint8_t)(qh >> (j + 12)) & 0x10;
                if (base + j < n)      out[base + j]      = d * (float)((qs[j] & 0x0f) | xh0) + m;
                if (base + j + 16 < n) out[base + j + 16] = d * (float)((qs[j] >> 4) | xh1) + m;
            }
        }
        return 0;
    }
    case T_Q8_0: {
        int nb = (n + 31) / 32;
        for (int b = 0; b < nb; b++) {
            const uint8_t *p = raw + b * 34;
            float d = FP16(rd_u16(p));
            const int8_t *qs = (const int8_t *)(p + 2);
            int base = b * 32;
            for (int j = 0; j < 32 && base + j < n; j++) out[base + j] = d * (float)qs[j];
        }
        return 0;
    }
    case T_Q2_K: {
        // block: scales[16] (4-bit scale + 4-bit min per 16 elements) + qs[64] + d + dmin
        int nb = (n + 255) / 256;
        for (int b = 0; b < nb; b++) {
            const uint8_t *p = raw + b * 84;
            const uint8_t *sc = p, *qs = p + 16;
            float d = FP16(rd_u16(p + 80)), dmin = FP16(rd_u16(p + 82));
            int is = 0;
            for (int half = 0; half < 2; half++) {
                const uint8_t *q = qs + half * 32;
                for (int j = 0; j < 4; j++) {           // shift = 0,2,4,6
                    for (int part = 0; part < 2; part++) {
                        uint8_t s = sc[is++];
                        float dl = d * (float)(s & 0xF), ml = dmin * (float)(s >> 4);
                        int base = b * 256 + half * 128 + j * 32 + part * 16;
                        for (int l = 0; l < 16; l++)
                            if (base + l < n)
                                out[base + l] = dl * (float)((q[part * 16 + l] >> (2 * j)) & 3) - ml;
                    }
                }
            }
        }
        return 0;
    }
    case T_Q3_K: {
        // block: hmask[32] (high 5th bit) + qs[64] (2 bits) + scales[12] (16×6-bit packed) + d
        int nb = (n + 255) / 256;
        for (int b = 0; b < nb; b++) {
            const uint8_t *p = raw + b * 110;
            const uint8_t *hm = p, *qs = p + 32;
            float d = FP16(rd_u16(p + 108));
            uint32_t a0 = rd_u32(p + 96), a1 = rd_u32(p + 100), tmp = rd_u32(p + 104);
            uint32_t aux[4];
            aux[0] = (a0 & 0x0f0f0f0fu)        | (((tmp >> 0) & 0x03030303u) << 4);
            aux[1] = (a1 & 0x0f0f0f0fu)        | (((tmp >> 2) & 0x03030303u) << 4);
            aux[2] = ((a0 >> 4) & 0x0f0f0f0fu) | (((tmp >> 4) & 0x03030303u) << 4);
            aux[3] = ((a1 >> 4) & 0x0f0f0f0fu) | (((tmp >> 6) & 0x03030303u) << 4);
            int8_t scs[16];
            memcpy(scs, aux, 16);
            int is = 0;
            for (int half = 0; half < 2; half++) {
                const uint8_t *q = qs + half * 32;
                for (int j = 0; j < 4; j++) {
                    uint8_t m = (uint8_t)(1u << (half * 4 + j));
                    for (int part = 0; part < 2; part++) {
                        float dl = d * (float)((int)scs[is++] - 32);
                        int base = b * 256 + half * 128 + j * 32 + part * 16;
                        for (int l = 0; l < 16; l++) {
                            if (base + l >= n) continue;
                            int lo = (q[part * 16 + l] >> (2 * j)) & 3;
                            int hi = (hm[part * 16 + l] & m) ? 0 : 4;
                            out[base + l] = dl * (float)(lo - hi);
                        }
                    }
                }
            }
        }
        return 0;
    }
    case T_Q4_K: {
        int nb = (n + 255) / 256;
        for (int b = 0; b < nb; b++) {
            const uint8_t *p = raw + b * 144;
            float d = FP16(rd_u16(p)), dmin = FP16(rd_u16(p + 2));
            const uint8_t *sc = p + 4, *qs = p + 16;
            int y = b * 256, is = 0, qi = 0;
            for (int j = 0; j < 256; j += 64) {
                uint8_t s1, m1, s2, m2;
                scale_min_k4(is, sc, &s1, &m1);
                scale_min_k4(is + 1, sc, &s2, &m2);
                float d1 = d * s1, mm1 = dmin * m1;
                float d2 = d * s2, mm2 = dmin * m2;
                for (int l = 0; l < 32; l++) {
                    if (y + j + l < n)      out[y + j + l]      = d1 * (float)(qs[qi + l] & 0xF) - mm1;
                    if (y + j + l + 32 < n) out[y + j + l + 32] = d2 * (float)(qs[qi + l] >> 4)  - mm2;
                }
                qi += 32; is += 2;
            }
        }
        return 0;
    }
    case T_Q5_K: {
        int nb = (n + 255) / 256;
        for (int b = 0; b < nb; b++) {
            const uint8_t *p = raw + b * 176;
            float d = FP16(rd_u16(p)), dmin = FP16(rd_u16(p + 2));
            const uint8_t *sc = p + 4, *qh = p + 16, *ql = p + 48;
            int y = b * 256, is = 0, qi = 0;
            uint8_t u1 = 1, u2 = 2;
            for (int j = 0; j < 256; j += 64) {
                uint8_t s1, m1, s2, m2;
                scale_min_k4(is, sc, &s1, &m1);
                scale_min_k4(is + 1, sc, &s2, &m2);
                float d1 = d * s1, mm1 = dmin * m1;
                float d2 = d * s2, mm2 = dmin * m2;
                for (int l = 0; l < 32; l++) {
                    float h1 = (qh[l] & u1) ? 16.0f : 0.0f;
                    float h2 = (qh[l] & u2) ? 16.0f : 0.0f;
                    if (y + j + l < n)      out[y + j + l]      = d1 * ((float)(ql[qi + l] & 0xF) + h1) - mm1;
                    if (y + j + l + 32 < n) out[y + j + l + 32] = d2 * ((float)(ql[qi + l] >> 4)  + h2) - mm2;
                }
                qi += 32; is += 2; u1 <<= 2; u2 <<= 2;
            }
        }
        return 0;
    }
    case T_Q6_K: {
        int nb = (n + 255) / 256;
        for (int b = 0; b < nb; b++) {
            const uint8_t *p = raw + b * 210;
            const uint8_t *ql = p, *qh = p + 128;
            const int8_t *sc = (const int8_t *)(p + 192);
            float d = FP16(rd_u16(p + 208));
            int y = b * 256;
            for (int half = 0; half < 2; half++) {
                int yo = y + half * 128, qlo = half * 64, qho = half * 32, so = half * 8;
                for (int l = 0; l < 32; l++) {
                    int is = l / 16;
                    int q1 = (int)(ql[qlo + l] & 0xF)      | (((int)(qh[qho + l] >> 0) & 3) << 4);
                    int q2 = (int)(ql[qlo + l + 32] & 0xF) | (((int)(qh[qho + l] >> 2) & 3) << 4);
                    int q3 = (int)(ql[qlo + l] >> 4)       | (((int)(qh[qho + l] >> 4) & 3) << 4);
                    int q4 = (int)(ql[qlo + l + 32] >> 4)  | (((int)(qh[qho + l] >> 6) & 3) << 4);
                    if (yo + l < n)      out[yo + l]      = d * (float)sc[so + is]     * (float)(q1 - 32);
                    if (yo + l + 32 < n) out[yo + l + 32] = d * (float)sc[so + is + 2] * (float)(q2 - 32);
                    if (yo + l + 64 < n) out[yo + l + 64] = d * (float)sc[so + is + 4] * (float)(q3 - 32);
                    if (yo + l + 96 < n) out[yo + l + 96] = d * (float)sc[so + is + 6] * (float)(q4 - 32);
                }
            }
        }
        return 0;
    }
    case T_IQ4_NL: {
        // block: d (fp16) + 16 bytes of nibbles — value = d * kvalues[q]
        int nb = (n + 31) / 32;
        for (int b = 0; b < nb; b++) {
            const uint8_t *p = raw + b * 18;
            float d = FP16(rd_u16(p));
            const uint8_t *qs = p + 2;
            int base = b * 32;
            for (int j = 0; j < 16; j++) {
                if (base + j < n)      out[base + j]      = d * (float)kvalues_iq4nl[qs[j] & 0xF];
                if (base + j + 16 < n) out[base + j + 16] = d * (float)kvalues_iq4nl[qs[j] >> 4];
            }
        }
        return 0;
    }
    case T_IQ4_XS: {
        // block: d (fp16) + scales_h (u16) + scales_l[4] + qs[128]
        // 6-bit scale per 32 elements: low 4 bits from scales_l + high 2 from scales_h, then -32
        int nb = (n + 255) / 256;
        for (int b = 0; b < nb; b++) {
            const uint8_t *p = raw + b * 136;
            float d = FP16(rd_u16(p));
            uint16_t sh = rd_u16(p + 2);
            const uint8_t *sl = p + 4, *qs = p + 8;
            for (int ib = 0; ib < 8; ib++) {
                int ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
                float dl = d * (float)(ls - 32);
                const uint8_t *q = qs + ib * 16;
                int base = b * 256 + ib * 32;
                for (int j = 0; j < 16; j++) {
                    if (base + j < n)      out[base + j]      = dl * (float)kvalues_iq4nl[q[j] & 0xF];
                    if (base + j + 16 < n) out[base + j + 16] = dl * (float)kvalues_iq4nl[q[j] >> 4];
                }
            }
        }
        return 0;
    }
    default:
        return -1;
    }
}

// =========================================================================
// Fast kernel: quantize activations to Q8 + AVX2 integer dot product
// this is the secret of llama.cpp's speed — integer math, no float conversion per element
// =========================================================================

// Q8 activation block: scale + 32 int8 values + sum of every 16 values
// (the sums are needed by K-quants: the min term in Q2_K/Q4_K/Q5_K and the zero offset in Q3_K/Q6_K)
typedef struct { float d; int8_t qs[32]; int16_t s16[2]; } q8_blk_t;

#if defined(__AVX2__)
// 32 floats → 32 int8 = round(x·id) and the sums of the two halves. _mm256_cvtps_epi32 rounds like
// lrintf (current mode: to nearest, ties to even), so this gives exactly the scalar loop's bytes
static inline void q8_pack32(const float *x, float id, int8_t *q, int *s0, int *s1) {
    __m256 vid = _mm256_set1_ps(id);
    __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x), vid));
    __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + 8), vid));
    __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + 16), vid));
    __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + 24), vid));
    __m256i a = _mm256_add_epi32(i0, i1), b = _mm256_add_epi32(i2, i3);
    __m128i a4 = _mm_add_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
    __m128i b4 = _mm_add_epi32(_mm256_castsi256_si128(b), _mm256_extracti128_si256(b, 1));
    a4 = _mm_hadd_epi32(a4, b4);   // a0+a1, a2+a3, b0+b1, b2+b3
    a4 = _mm_hadd_epi32(a4, a4);
    *s0 = _mm_cvtsi128_si32(a4);
    *s1 = _mm_extract_epi32(a4, 1);
    __m256i p = _mm256_packs_epi16(_mm256_packs_epi32(i0, i1), _mm256_packs_epi32(i2, i3));
    p = _mm256_permutevar8x32_epi32(p, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
    _mm256_storeu_si256((__m256i *)q, p);
}

static inline float amax_ps(const float *x, int n) {   // n a multiple of 8
    const __m256 sgn = _mm256_set1_ps(-0.0f);
    __m256 m = _mm256_setzero_ps();
    for (int i = 0; i < n; i += 8) m = _mm256_max_ps(m, _mm256_andnot_ps(sgn, _mm256_loadu_ps(x + i)));
    __m128 h = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
    h = _mm_max_ps(h, _mm_movehl_ps(h, h));
    h = _mm_max_ss(h, _mm_movehdup_ps(h));
    return _mm_cvtss_f32(h);
}
#endif

// quantize a float vector into Q8 blocks (once per MatVec, then every row reuses it)
static void quantize_q8(const float *x, q8_blk_t *out, int n) {
    int nb = n / 32;
#if defined(__AVX2__)
    for (int b = 0; b < nb; b++) {
        float d = amax_ps(x + b * 32, 32) / 127.0f;
        int s0, s1;
        q8_pack32(x + b * 32, d > 0.0f ? 1.0f / d : 0.0f, out[b].qs, &s0, &s1);
        out[b].d = d;
        out[b].s16[0] = (int16_t)s0;
        out[b].s16[1] = (int16_t)s1;
    }
    return;
#endif
    for (int b = 0; b < nb; b++) {
        const float *xb = x + b * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; j++) {
            float a = fabsf(xb[j]);
            if (a > amax) amax = a;
        }
        float d = amax / 127.0f;
        float id = d > 0.0f ? 1.0f / d : 0.0f;
        out[b].d = d;
        int s0 = 0, s1 = 0;
        for (int j = 0; j < 32; j++) {
            float v = xb[j] * id;
            int8_t qv = (int8_t)lrintf(v);
            out[b].qs[j] = qv;
            if (j < 16) s0 += qv; else s1 += qv;
        }
        out[b].s16[0] = (int16_t)s0;
        out[b].s16[1] = (int16_t)s1;
    }
}

// Q8_K activation block for K-quants: one scale per 256 values + sum of every 16 values
typedef struct { float d; int8_t qs[256]; int16_t bsums[16]; } q8k_blk_t;

static void quantize_q8k(const float *x, q8k_blk_t *out, int n) {
#if defined(__AVX2__)
    for (int b = 0; b < n / 256; b++) {
        const float *xb = x + b * 256;
        float d = amax_ps(xb, 256) / 127.0f, id = d > 0.0f ? 1.0f / d : 0.0f;
        out[b].d = d;
        for (int g = 0; g < 8; g++) {
            int s0, s1;
            q8_pack32(xb + 32 * g, id, out[b].qs + 32 * g, &s0, &s1);
            out[b].bsums[2 * g] = (int16_t)s0;
            out[b].bsums[2 * g + 1] = (int16_t)s1;
        }
    }
    return;
#endif
    for (int b = 0; b < n / 256; b++) {
        const float *xb = x + b * 256;
        float amax = 0.0f;
        for (int j = 0; j < 256; j++) {
            float a = fabsf(xb[j]);
            if (a > amax) amax = a;
        }
        float d = amax / 127.0f, id = d > 0.0f ? 1.0f / d : 0.0f;
        out[b].d = d;
        for (int g = 0; g < 16; g++) {
            int s = 0;
            for (int j = 0; j < 16; j++) {
                int v = (int)lrintf(xb[16 * g + j] * id);
                out[b].qs[16 * g + j] = (int8_t)v;
                s += v;
            }
            out[b].bsums[g] = (int16_t)s;
        }
    }
}

#if defined(__AVX2__)
// horizontal sum of a __m256 vector
static inline float hsum_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(lo);
    __m128 s  = _mm_add_ps(lo, sh);
    sh = _mm_movehl_ps(sh, s);
    s  = _mm_add_ss(s, sh);
    return _mm_cvtss_f32(s);
}

// unpack 16 nibble bytes into 32 bytes: [lo×16 | hi×16] — matches the Q4_0 layout exactly
static inline __m256i nibbles32(const uint8_t *q) {
    __m128i t  = _mm_loadu_si128((const __m128i *)q);
    __m128i lo = _mm_and_si128(t, _mm_set1_epi8(0x0F));
    __m128i hi = _mm_and_si128(_mm_srli_epi16(t, 4), _mm_set1_epi8(0x0F));
    return _mm256_insertf128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

// sum of products of int8 pairs (with the sign trick so maddubs can be used)
static inline __m256i mul_sum_i8(__m256i a, __m256i b) {
    __m256i ax = _mm256_sign_epi8(a, a);   // |a|
    __m256i sy = _mm256_sign_epi8(b, a);   // b with the sign of a
#if defined(__AVXVNNI__)
    return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), ax, sy);
#elif defined(__AVX512VNNI__) && defined(__AVX512VL__)
    // AVX-512 form of the same instruction on 256-bit registers (CPUs without standalone AVX-VNNI)
    return _mm256_dpbusd_epi32(_mm256_setzero_si256(), ax, sy);
#else
    __m256i dt = _mm256_maddubs_epi16(ax, sy);
    return _mm256_madd_epi16(dt, _mm256_set1_epi16(1));
#endif
}
#endif

#if defined(FG_AVX1)
// 128-bit helpers for the AVX-without-AVX2 kernels
static inline float hsum128_f(__m128 v) {
    __m128 sh = _mm_movehdup_ps(v);
    __m128 s = _mm_add_ps(v, sh);
    sh = _mm_movehl_ps(sh, s);
    return _mm_cvtss_f32(_mm_add_ss(s, sh));
}
static inline float hsum256_f(__m256 v) {
    return hsum128_f(_mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1)));
}
// four bytes from memory broadcast to all four 32-bit lanes
static inline __m128i bcast4(const void *p) {
    int32_t v;
    memcpy(&v, p, 4);
    return _mm_set1_epi32(v);
}
// int8 dot product of a and b in 4 int32 lanes, |a| via the sign trick so maddubs can be used
static inline __m128i mul_sum_i8_128(__m128i a, __m128i b) {
    return _mm_madd_epi16(_mm_maddubs_epi16(_mm_sign_epi8(a, a), _mm_sign_epi8(b, a)), _mm_set1_epi16(1));
}
static inline int hsum_i32_128(__m128i v) {
    v = _mm_hadd_epi32(v, v);
    return _mm_cvtsi128_si32(_mm_hadd_epi32(v, v));
}
// low 16 bits of x → 16 bytes: 0xFF where the bit is set, 0x00 otherwise (byte j = bit j)
static inline __m128i bytes_from_bits_16(uint32_t x) {
    const __m128i shuf = _mm_set_epi64x(0x0101010101010101LL, 0x0000000000000000LL);
    __m128i bytes = _mm_shuffle_epi8(_mm_set1_epi32((int)x), shuf);
    bytes = _mm_or_si128(bytes, _mm_set1_epi64x(0x7fbfdfeff7fbfdfeLL));
    return _mm_cmpeq_epi8(bytes, _mm_set1_epi64x(-1));
}
// Σ(q·y) of one 32-value block whose 32 unsigned values (≤ 31) are lo (elements 0..15) and hi (16..31)
static inline int dot32_u8s8(__m128i lo, __m128i hi, const int8_t *y) {
    __m128i s16 = _mm_add_epi16(_mm_maddubs_epi16(lo, _mm_loadu_si128((const __m128i *)y)),
                                _mm_maddubs_epi16(hi, _mm_loadu_si128((const __m128i *)(y + 16))));
    return hsum_i32_128(_mm_madd_epi16(s16, _mm_set1_epi16(1)));   // |pair| ≤ 2·2·31·127 fits int16
}
// The row kernels below sum each block in integers and then do the float math in the same order as
// the plain-C kernels, so their results are bit-identical to those (cheap: once per 32/256 values)
#endif

// dot(Q4_0 row, Q8-quantized x)
static float dot_q4_0_q8(const uint8_t *row, const q8_blk_t *xq, int nb) {
#if defined(__AVX2__)
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < nb; b++) {
        const uint8_t *p = row + b * 18;
        float d = FP16(rd_u16(p)) * xq[b].d;
        __m256i bx = _mm256_sub_epi8(nibbles32(p + 2), _mm256_set1_epi8(8));
        __m256i by = _mm256_loadu_si256((const __m256i *)xq[b].qs);
        __m256i s32 = mul_sum_i8(bx, by);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(s32), acc);
    }
    return hsum_ps(acc);
#elif defined(FG_AVX1)
    // nibbles are unsigned 0..15: q·y via maddubs, then the -8 offset as 8·Σy (s16 holds Σy)
    const __m128i m4 = _mm_set1_epi8(0x0F), one16 = _mm_set1_epi16(1);
    float sum = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *p = row + b * 18;
        float d = FP16(rd_u16(p)) * xq[b].d;
        __m128i t = _mm_loadu_si128((const __m128i *)(p + 2));
        __m128i lo = _mm_and_si128(t, m4), hi = _mm_and_si128(_mm_srli_epi16(t, 4), m4);
        __m128i s16 = _mm_add_epi16(_mm_maddubs_epi16(lo, _mm_loadu_si128((const __m128i *)xq[b].qs)),
                                    _mm_maddubs_epi16(hi, _mm_loadu_si128((const __m128i *)(xq[b].qs + 16))));
        int si = hsum_i32_128(_mm_madd_epi16(s16, one16)) - 8 * (xq[b].s16[0] + xq[b].s16[1]);
        sum += d * (float)si;
    }
    return sum;
#else
    float sum = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *p = row + b * 18;
        float d = FP16(rd_u16(p)) * xq[b].d;
        const uint8_t *qs = p + 2;
        int si = 0;
        for (int j = 0; j < 16; j++) {
            si += ((int)(qs[j] & 0x0F) - 8) * xq[b].qs[j];
            si += ((int)(qs[j] >> 4)   - 8) * xq[b].qs[j + 16];
        }
        sum += d * (float)si;
    }
    return sum;
#endif
}


// two rows at once: load xq once + two independent dependency chains (better ILP)
static void dot_q4_0_q8_x2(const uint8_t *r0, const uint8_t *r1,
                           const q8_blk_t *xq, int nb, float *o0, float *o1) {
#if defined(__AVX2__)
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    const __m256i off8 = _mm256_set1_epi8(8);
    for (int b = 0; b < nb; b++) {
        const uint8_t *p0 = r0 + b * 18, *p1 = r1 + b * 18;
        _mm_prefetch((const char *)(p0 + 18 * 8), _MM_HINT_T0);
        _mm_prefetch((const char *)(p1 + 18 * 8), _MM_HINT_T0);
        float xd = xq[b].d;
        __m256i by = _mm256_loadu_si256((const __m256i *)xq[b].qs); // shared
        __m256i b0 = _mm256_sub_epi8(nibbles32(p0 + 2), off8);
        __m256i b1 = _mm256_sub_epi8(nibbles32(p1 + 2), off8);
        __m256i s0 = mul_sum_i8(b0, by);
        __m256i s1 = mul_sum_i8(b1, by);
        a0 = _mm256_fmadd_ps(_mm256_set1_ps(FP16(rd_u16(p0)) * xd), _mm256_cvtepi32_ps(s0), a0);
        a1 = _mm256_fmadd_ps(_mm256_set1_ps(FP16(rd_u16(p1)) * xd), _mm256_cvtepi32_ps(s1), a1);
    }
    *o0 = hsum_ps(a0);
    *o1 = hsum_ps(a1);
#else
    *o0 = dot_q4_0_q8(r0, xq, nb);
    *o1 = dot_q4_0_q8(r1, xq, nb);
#endif
}

// dot(Q8_0 row, Q8-quantized x)
static float dot_q8_0_q8(const uint8_t *row, const q8_blk_t *xq, int nb) {
#if defined(__AVX2__)
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < nb; b++) {
        const uint8_t *p = row + b * 34;
        float d = FP16(rd_u16(p)) * xq[b].d;
        __m256i bx = _mm256_loadu_si256((const __m256i *)(p + 2));
        __m256i by = _mm256_loadu_si256((const __m256i *)xq[b].qs);
        __m256i s32 = mul_sum_i8(bx, by);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(s32), acc);
    }
    return hsum_ps(acc);
#elif defined(FG_AVX1)
    float sum = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *p = row + b * 34;
        float d = FP16(rd_u16(p)) * xq[b].d;
        __m128i s32 = _mm_add_epi32(
            mul_sum_i8_128(_mm_loadu_si128((const __m128i *)(p + 2)), _mm_loadu_si128((const __m128i *)xq[b].qs)),
            mul_sum_i8_128(_mm_loadu_si128((const __m128i *)(p + 18)), _mm_loadu_si128((const __m128i *)(xq[b].qs + 16))));
        sum += d * (float)hsum_i32_128(s32);
    }
    return sum;
#else
    float sum = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *p = row + b * 34;
        float d = FP16(rd_u16(p)) * xq[b].d;
        const int8_t *qs = (const int8_t *)(p + 2);
        int si = 0;
        for (int j = 0; j < 32; j++) si += (int)qs[j] * xq[b].qs[j];
        sum += d * (float)si;
    }
    return sum;
#endif
}

// -------------------------------------------------------------------------
// Q4_1 / Q5_0 / Q5_1 against Q8-quantized x. Element j of a 32-block is nibble j (low
// nibbles first, then high nibbles — the nibbles32 layout) plus, for Q5, bit j of qh as bit 4.
//   Q5_0: d*(q5-16)      → d*xd*Σ((q5-16)·y)
//   Q4_1: d*q4 + m       → d*xd*Σ(q4·y) + m*xd*Σy
//   Q5_1: d*q5 + m       → d*xd*Σ(q5·y) + m*xd*Σy     (Σy = s16[0] + s16[1])
// -------------------------------------------------------------------------

#if defined(__AVX2__)
// 32 bits → 32 bytes: 0xFF where the bit is set, 0x00 otherwise (byte j = bit j)
static inline __m256i bytes_from_bits_32(const uint8_t *p) {
    uint32_t x32;
    memcpy(&x32, p, 4);
    const __m256i shuf = _mm256_set_epi64x(0x0303030303030303LL, 0x0202020202020202LL,
                                           0x0101010101010101LL, 0x0000000000000000LL);
    __m256i bytes = _mm256_shuffle_epi8(_mm256_set1_epi32((int)x32), shuf);
    bytes = _mm256_or_si256(bytes, _mm256_set1_epi64x(0x7fbfdfeff7fbfdfeLL));
    return _mm256_cmpeq_epi8(bytes, _mm256_set1_epi64x(-1));
}
#endif

// value of element j (0..31) of a Q5 block before the offset: nibble | (qh bit j) << 4
static inline int q5_elem(const uint8_t *qs, uint32_t qh, int j) {
    int nib = j < 16 ? (qs[j] & 0x0F) : (qs[j - 16] >> 4);
    return nib | (int)(((qh >> j) & 1u) << 4);
}

// dot(Q5_0 row, Q8-quantized x)
static float dot_q5_0_q8(const uint8_t *row, const q8_blk_t *xq, int nb) {
#if defined(__AVX2__)
    __m256 acc = _mm256_setzero_ps();
    const __m256i f0 = _mm256_set1_epi8((char)0xF0);
    for (int b = 0; b < nb; b++) {
        const uint8_t *p = row + b * 22;
        float d = FP16(rd_u16(p)) * xq[b].d;
        // q5 - 16 as int8: high bit set → nibble, high bit clear → nibble | 0xF0 (= nibble - 16)
        __m256i hb = _mm256_andnot_si256(bytes_from_bits_32(p + 2), f0);
        __m256i bx = _mm256_or_si256(nibbles32(p + 6), hb);
        __m256i by = _mm256_loadu_si256((const __m256i *)xq[b].qs);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(mul_sum_i8(bx, by)), acc);
    }
    return hsum_ps(acc);
#elif defined(FG_AVX1)
    // q5 unsigned (0..31) through maddubs, then the -16 offset as 16·Σy
    const __m128i m4 = _mm_set1_epi8(0x0F), x10 = _mm_set1_epi8(0x10);
    float sum = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *p = row + b * 22;
        uint32_t qh = rd_u32(p + 2);
        __m128i t = _mm_loadu_si128((const __m128i *)(p + 6));
        __m128i lo = _mm_or_si128(_mm_and_si128(t, m4), _mm_and_si128(bytes_from_bits_16(qh), x10));
        __m128i hi = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(t, 4), m4), _mm_and_si128(bytes_from_bits_16(qh >> 16), x10));
        int si = dot32_u8s8(lo, hi, xq[b].qs) - 16 * (xq[b].s16[0] + xq[b].s16[1]);
        sum += FP16(rd_u16(p)) * xq[b].d * (float)si;
    }
    return sum;
#else
    float sum = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *p = row + b * 22;
        uint32_t qh = rd_u32(p + 2);
        int si = 0;
        for (int j = 0; j < 32; j++) si += (q5_elem(p + 6, qh, j) - 16) * xq[b].qs[j];
        sum += FP16(rd_u16(p)) * xq[b].d * (float)si;
    }
    return sum;
#endif
}

// dot(Q5_1 row, Q8-quantized x)
static float dot_q5_1_q8(const uint8_t *row, const q8_blk_t *xq, int nb) {
#if defined(__AVX2__)
    __m256 acc = _mm256_setzero_ps();
    float macc = 0.0f;
    const __m256i x10 = _mm256_set1_epi8(0x10);
    for (int b = 0; b < nb; b++) {
        const uint8_t *p = row + b * 24;
        float xd = xq[b].d;
        __m256i hb = _mm256_and_si256(bytes_from_bits_32(p + 4), x10);
        __m256i bx = _mm256_or_si256(nibbles32(p + 8), hb);          // q5 in 0..31
        __m256i by = _mm256_loadu_si256((const __m256i *)xq[b].qs);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(FP16(rd_u16(p)) * xd),
                              _mm256_cvtepi32_ps(mul_sum_i8(bx, by)), acc);
        macc += FP16(rd_u16(p + 2)) * xd * (float)(xq[b].s16[0] + xq[b].s16[1]);
    }
    return hsum_ps(acc) + macc;
#elif defined(FG_AVX1)
    const __m128i m4 = _mm_set1_epi8(0x0F), x10 = _mm_set1_epi8(0x10);
    float sum = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *p = row + b * 24;
        uint32_t qh = rd_u32(p + 4);
        __m128i t = _mm_loadu_si128((const __m128i *)(p + 8));
        __m128i lo = _mm_or_si128(_mm_and_si128(t, m4), _mm_and_si128(bytes_from_bits_16(qh), x10));
        __m128i hi = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(t, 4), m4), _mm_and_si128(bytes_from_bits_16(qh >> 16), x10));
        int si = dot32_u8s8(lo, hi, xq[b].qs);
        sum += FP16(rd_u16(p)) * xq[b].d * (float)si +
               FP16(rd_u16(p + 2)) * xq[b].d * (float)(xq[b].s16[0] + xq[b].s16[1]);
    }
    return sum;
#else
    float sum = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *p = row + b * 24;
        uint32_t qh = rd_u32(p + 4);
        int si = 0;
        for (int j = 0; j < 32; j++) si += q5_elem(p + 8, qh, j) * xq[b].qs[j];
        sum += FP16(rd_u16(p)) * xq[b].d * (float)si +
               FP16(rd_u16(p + 2)) * xq[b].d * (float)(xq[b].s16[0] + xq[b].s16[1]);
    }
    return sum;
#endif
}

// dot(Q4_1 row, Q8-quantized x)
static float dot_q4_1_q8(const uint8_t *row, const q8_blk_t *xq, int nb) {
#if defined(__AVX2__)
    __m256 acc = _mm256_setzero_ps();
    float macc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *p = row + b * 20;
        float xd = xq[b].d;
        __m256i bx = nibbles32(p + 4);                                 // q4 in 0..15
        __m256i by = _mm256_loadu_si256((const __m256i *)xq[b].qs);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(FP16(rd_u16(p)) * xd),
                              _mm256_cvtepi32_ps(mul_sum_i8(bx, by)), acc);
        macc += FP16(rd_u16(p + 2)) * xd * (float)(xq[b].s16[0] + xq[b].s16[1]);
    }
    return hsum_ps(acc) + macc;
#elif defined(FG_AVX1)
    const __m128i m4 = _mm_set1_epi8(0x0F);
    float sum = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *p = row + b * 20;
        __m128i t = _mm_loadu_si128((const __m128i *)(p + 4));
        int si = dot32_u8s8(_mm_and_si128(t, m4), _mm_and_si128(_mm_srli_epi16(t, 4), m4), xq[b].qs);
        sum += FP16(rd_u16(p)) * xq[b].d * (float)si +
               FP16(rd_u16(p + 2)) * xq[b].d * (float)(xq[b].s16[0] + xq[b].s16[1]);
    }
    return sum;
#else
    float sum = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *p = row + b * 20;
        int si = 0;
        for (int j = 0; j < 16; j++) {
            si += (int)(p[4 + j] & 0x0F) * xq[b].qs[j];
            si += (int)(p[4 + j] >> 4)   * xq[b].qs[j + 16];
        }
        sum += FP16(rd_u16(p)) * xq[b].d * (float)si +
               FP16(rd_u16(p + 2)) * xq[b].d * (float)(xq[b].s16[0] + xq[b].s16[1]);
    }
    return sum;
#endif
}


#if defined(__AVX2__)
// horizontal sum of 8 i32 values
static inline int hsum_i32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    lo = _mm_add_epi32(lo, hi);
    lo = _mm_hadd_epi32(lo, lo);
    lo = _mm_hadd_epi32(lo, lo);
    return _mm_cvtsi128_si32(lo);
}
#endif

// -------------------------------------------------------------------------
// K-quants (Q4_K / Q5_K / Q6_K) against Q8_K-quantized x: one float scale per 256 elements
// (like llama.cpp), so a whole 256 block is summed in integers and converted to float once.
//   Q4_K/Q5_K: element = d*sc*q - dmin*m  →  Σ = d*yd*Σ_s sc_s·Σ(q·y) - dmin*yd*Σ_s m_s·Σy
//   Q6_K:      element = d*sc*(q-32), sc per 16  →  Σ = d*yd*(Σ_g sc_g·Σ(q·y) - 32·Σ_g sc_g·Σy)
// Σy per 16 elements is precomputed in bsums. q is unsigned (≤ 63) so it feeds maddubs directly.
// nb = number of 256-element blocks
// -------------------------------------------------------------------------

// the 12 packed scale bytes of Q4_K/Q5_K → out[0..7] = six-bit scales, out[8..15] = six-bit mins
static inline void unpack_scales_k4(const uint8_t *s12, uint8_t out[16]) {
    uint32_t u[4];
    memcpy(u, s12, 12);
    const uint32_t k1 = 0x3f3f3f3f, k2 = 0x0f0f0f0f, k3 = 0x03030303;
    u[3] = ((u[2] >> 4) & k2) | (((u[1] >> 6) & k3) << 4);
    uint32_t aux = u[1] & k1;
    u[1] = (u[2] & k2) | (((u[0] >> 6) & k3) << 4);
    u[2] = aux;
    u[0] &= k1;
    memcpy(out, u, 16);
}

// Σ_s m_s · (Σy over the 32 elements of sub-block s)
static inline int k4_min_sum(const uint8_t sm[16], const q8k_blk_t *y) {
    int s = 0;
    for (int j = 0; j < 8; j++) s += sm[8 + j] * (y->bsums[2 * j] + y->bsums[2 * j + 1]);
    return s;
}

#if defined(__AVX2__)
// the same min term with vector instructions (it used to cost half the kernel time): the 16
// per-16 sums are added in pairs with one hadd, then multiplied with the 8 mins → 4 int32 lanes
static inline __m128i k4_min_vec(__m128i mins16, const q8k_blk_t *y) {
    __m256i bs = _mm256_loadu_si256((const __m256i *)y->bsums);
    __m128i q8s = _mm_hadd_epi16(_mm256_castsi256_si128(bs), _mm256_extracti128_si256(bs, 1));
    return _mm_madd_epi16(mins16, q8s);
}
// Q6_K offset term Σ_g sc_g·Σy_g as 4 int32 lanes (sc16 = the 16 int8 scales widened to int16)
static inline __m128i q6_corr_vec(__m256i sc16, const q8k_blk_t *y) {
    __m256i v = _mm256_madd_epi16(sc16, _mm256_loadu_si256((const __m256i *)y->bsums));
    return _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
}
static inline float hsum128_ps(__m128 v) {
    __m128 sh = _mm_movehdup_ps(v);
    __m128 s = _mm_add_ps(v, sh);
    sh = _mm_movehl_ps(sh, s);
    s = _mm_add_ss(s, sh);
    return _mm_cvtss_f32(s);
}
#endif

#if defined(__AVX2__)
// scale broadcast with one pshufb from a register holding all scales of a block (instead of
// moving each scale from memory into a vector: 3 instructions on the shuffle port)
// kshuf_w[i] puts 16-bit element i of each 128-bit lane into every word of that lane
static const uint8_t kshuf_w[8][32] = {
#define KSW(i) { 2*(i),2*(i)+1,2*(i),2*(i)+1,2*(i),2*(i)+1,2*(i),2*(i)+1,2*(i),2*(i)+1,2*(i),2*(i)+1,2*(i),2*(i)+1,2*(i),2*(i)+1, \
                 2*(i),2*(i)+1,2*(i),2*(i)+1,2*(i),2*(i)+1,2*(i),2*(i)+1,2*(i),2*(i)+1,2*(i),2*(i)+1,2*(i),2*(i)+1,2*(i),2*(i)+1 }
    KSW(0), KSW(1), KSW(2), KSW(3), KSW(4), KSW(5), KSW(6), KSW(7)
#undef KSW
};
// low lane ← element 2k, high lane ← element 2k+1 (Q6_K: one scale per 16 values)
static const uint8_t kshuf_q6[4][32] = {
#define KS6(k) { 4*(k),4*(k)+1,4*(k),4*(k)+1,4*(k),4*(k)+1,4*(k),4*(k)+1,4*(k),4*(k)+1,4*(k),4*(k)+1,4*(k),4*(k)+1,4*(k),4*(k)+1, \
                 4*(k)+2,4*(k)+3,4*(k)+2,4*(k)+3,4*(k)+2,4*(k)+3,4*(k)+2,4*(k)+3,4*(k)+2,4*(k)+3,4*(k)+2,4*(k)+3,4*(k)+2,4*(k)+3,4*(k)+2,4*(k)+3 }
    KS6(0), KS6(1), KS6(2), KS6(3)
#undef KS6
};

#endif

static float dot_q4_K_q8k(const uint8_t *row, const q8k_blk_t *y, int nb) {
#if defined(__AVX2__)
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const uint32_t k1 = 0x3f3f3f3f, k2 = 0x0f0f0f0f, k3 = 0x03030303;
    __m256 acc = _mm256_setzero_ps();
    __m128 macc = _mm_setzero_ps();
    for (int b = 0; b < nb; b++) {
        const uint8_t *p = row + b * 144, *qs = p + 16;
        const int8_t *q8 = y[b].qs;
        uint32_t u[4];
        memcpy(u, p + 4, 12);
        u[3] = ((u[2] >> 4) & k2) | (((u[1] >> 6) & k3) << 4);
        uint32_t aux = u[1] & k1;
        u[1] = (u[2] & k2) | (((u[0] >> 6) & k3) << 4);
        u[2] = aux;
        u[0] &= k1;
        __m256i ms = _mm256_cvtepu8_epi16(_mm_set_epi32((int)u[3], (int)u[2], (int)u[1], (int)u[0]));
        __m128i sc128 = _mm256_castsi256_si128(ms);
        __m256i scales = _mm256_inserti128_si256(_mm256_castsi128_si256(sc128), sc128, 1);
        __m256i sumi = _mm256_setzero_si256();
        for (int j = 0; j < 4; j++) {
            __m256i sl = _mm256_shuffle_epi8(scales, _mm256_loadu_si256((const __m256i *)kshuf_w[2 * j]));
            __m256i sh = _mm256_shuffle_epi8(scales, _mm256_loadu_si256((const __m256i *)kshuf_w[2 * j + 1]));
            __m256i q4 = _mm256_loadu_si256((const __m256i *)(qs + 32 * j));
            __m256i lo = _mm256_and_si256(q4, m4);
            __m256i hi = _mm256_and_si256(_mm256_srli_epi16(q4, 4), m4);
            __m256i pl = _mm256_madd_epi16(sl, _mm256_maddubs_epi16(lo, _mm256_loadu_si256((const __m256i *)(q8 + 64 * j))));
            __m256i ph = _mm256_madd_epi16(sh, _mm256_maddubs_epi16(hi, _mm256_loadu_si256((const __m256i *)(q8 + 64 * j + 32))));
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(pl, ph));
        }
        float yd = y[b].d;
        acc = _mm256_fmadd_ps(_mm256_set1_ps(FP16(rd_u16(p)) * yd), _mm256_cvtepi32_ps(sumi), acc);
        macc = _mm_fmadd_ps(_mm_set1_ps(FP16(rd_u16(p + 2)) * yd),
                            _mm_cvtepi32_ps(k4_min_vec(_mm256_extracti128_si256(ms, 1), &y[b])), macc);
    }
    return hsum_ps(acc) - hsum128_ps(macc);
#elif defined(FG_AVX1)
    const __m128i m4 = _mm_set1_epi8(0x0F);
    float sum = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *p = row + b * 144, *qs = p + 16;
        const int8_t *q8 = y[b].qs;
        uint8_t sm[16];
        unpack_scales_k4(p + 4, sm);
        __m128i sumi = _mm_setzero_si128();
        for (int j = 0; j < 4; j++) {
            const __m128i sl = _mm_set1_epi16(sm[2 * j]), sh = _mm_set1_epi16(sm[2 * j + 1]);
            for (int h = 0; h < 2; h++) {     // two 16-byte halves of the 32 bytes of pair j
                __m128i q4 = _mm_loadu_si128((const __m128i *)(qs + 32 * j + 16 * h));
                __m128i lo = _mm_and_si128(q4, m4), hi = _mm_and_si128(_mm_srli_epi16(q4, 4), m4);
                __m128i pl = _mm_maddubs_epi16(lo, _mm_loadu_si128((const __m128i *)(q8 + 64 * j + 16 * h)));
                __m128i ph = _mm_maddubs_epi16(hi, _mm_loadu_si128((const __m128i *)(q8 + 64 * j + 32 + 16 * h)));
                sumi = _mm_add_epi32(sumi, _mm_add_epi32(_mm_madd_epi16(pl, sl), _mm_madd_epi16(ph, sh)));
            }
        }
        // min term: Σ_s m_s·Σy_s, the per-16 sums added in pairs with one hadd
        __m128i q8s = _mm_hadd_epi16(_mm_loadu_si128((const __m128i *)y[b].bsums),
                                     _mm_loadu_si128((const __m128i *)(y[b].bsums + 8)));
        __m128i mi = _mm_madd_epi16(_mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)(sm + 8))), q8s);
        float yd = y[b].d;
        sum += FP16(rd_u16(p)) * yd * (float)hsum_i32_128(sumi);
        sum -= FP16(rd_u16(p + 2)) * yd * (float)hsum_i32_128(mi);
    }
    return sum;
#else
    float sum = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *p = row + b * 144, *qs = p + 16;
        const int8_t *q8 = y[b].qs;
        uint8_t sm[16];
        unpack_scales_k4(p + 4, sm);
        float yd = y[b].d;
        int sumi = 0;
        for (int j = 0; j < 4; j++) {
            int i1 = 0, i2 = 0;
            for (int l = 0; l < 32; l++) {
                i1 += (qs[32 * j + l] & 0xF) * q8[64 * j + l];
                i2 += (qs[32 * j + l] >> 4)  * q8[64 * j + 32 + l];
            }
            sumi += sm[2 * j] * i1 + sm[2 * j + 1] * i2;
        }
        sum += FP16(rd_u16(p)) * yd * (float)sumi;
        sum -= FP16(rd_u16(p + 2)) * yd * (float)k4_min_sum(sm, &y[b]);
    }
    return sum;
#endif
}

static float dot_q5_K_q8k(const uint8_t *row, const q8k_blk_t *y, int nb) {
    float sum = 0.0f;
#if defined(__AVX2__)
    const __m256i m4 = _mm256_set1_epi8(0x0F), one8 = _mm256_set1_epi8(1);
    __m256 acc = _mm256_setzero_ps();
    __m128 macc = _mm_setzero_ps();
#endif
    for (int b = 0; b < nb; b++) {
        const uint8_t *p = row + b * 176, *qh = p + 16, *ql = p + 48;
        const int8_t *q8 = y[b].qs;
        uint8_t sm[16];
        unpack_scales_k4(p + 4, sm);
        float yd = y[b].d;
#if defined(__AVX2__)
        // 5th bit: sub-block s takes bit s of every qh byte — shift by 2 per pair
        __m256i hb = _mm256_loadu_si256((const __m256i *)qh);
        __m256i sumi = _mm256_setzero_si256();
        for (int j = 0; j < 4; j++) {
            __m256i q = _mm256_loadu_si256((const __m256i *)(ql + 32 * j));
            __m256i lo = _mm256_or_si256(_mm256_and_si256(q, m4),
                                         _mm256_slli_epi16(_mm256_and_si256(hb, one8), 4));
            __m256i hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q, 4), m4),
                                         _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hb, 1), one8), 4));
            hb = _mm256_srli_epi16(hb, 2);
            __m256i pl = _mm256_maddubs_epi16(lo, _mm256_loadu_si256((const __m256i *)(q8 + 64 * j)));
            __m256i ph = _mm256_maddubs_epi16(hi, _mm256_loadu_si256((const __m256i *)(q8 + 64 * j + 32)));
            pl = _mm256_madd_epi16(pl, _mm256_set1_epi16(sm[2 * j]));
            ph = _mm256_madd_epi16(ph, _mm256_set1_epi16(sm[2 * j + 1]));
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(pl, ph));
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(FP16(rd_u16(p)) * yd), _mm256_cvtepi32_ps(sumi), acc);
        __m128i mins16 = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)(sm + 8)));
        macc = _mm_fmadd_ps(_mm_set1_ps(FP16(rd_u16(p + 2)) * yd), _mm_cvtepi32_ps(k4_min_vec(mins16, &y[b])), macc);
#elif defined(FG_AVX1)
        // like Q4_K plus the 5th bit: sub-block 2j takes bit 2j of qh[l], 2j+1 bit 2j+1 (shift by 2 per j)
        {
            const __m128i m4 = _mm_set1_epi8(0x0F), one8 = _mm_set1_epi8(1);
            __m128i hb[2] = { _mm_loadu_si128((const __m128i *)qh), _mm_loadu_si128((const __m128i *)(qh + 16)) };
            __m128i sumi = _mm_setzero_si128();
            for (int j = 0; j < 4; j++) {
                const __m128i sl = _mm_set1_epi16(sm[2 * j]), sh = _mm_set1_epi16(sm[2 * j + 1]);
                for (int h = 0; h < 2; h++) {
                    __m128i q = _mm_loadu_si128((const __m128i *)(ql + 32 * j + 16 * h));
                    __m128i lo = _mm_or_si128(_mm_and_si128(q, m4), _mm_slli_epi16(_mm_and_si128(hb[h], one8), 4));
                    __m128i hi = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(q, 4), m4),
                                              _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(hb[h], 1), one8), 4));
                    hb[h] = _mm_srli_epi16(hb[h], 2);
                    __m128i pl = _mm_maddubs_epi16(lo, _mm_loadu_si128((const __m128i *)(q8 + 64 * j + 16 * h)));
                    __m128i ph = _mm_maddubs_epi16(hi, _mm_loadu_si128((const __m128i *)(q8 + 64 * j + 32 + 16 * h)));
                    sumi = _mm_add_epi32(sumi, _mm_add_epi32(_mm_madd_epi16(pl, sl), _mm_madd_epi16(ph, sh)));
                }
            }
            __m128i q8s = _mm_hadd_epi16(_mm_loadu_si128((const __m128i *)y[b].bsums),
                                         _mm_loadu_si128((const __m128i *)(y[b].bsums + 8)));
            __m128i mi = _mm_madd_epi16(_mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)(sm + 8))), q8s);
            sum += FP16(rd_u16(p)) * yd * (float)hsum_i32_128(sumi);
            sum -= FP16(rd_u16(p + 2)) * yd * (float)hsum_i32_128(mi);
        }
#else
        int sumi = 0;
        for (int j = 0; j < 4; j++) {
            int i1 = 0, i2 = 0;
            for (int l = 0; l < 32; l++) {
                int h = qh[l] >> (2 * j);
                i1 += ((ql[32 * j + l] & 0xF) | ((h & 1) << 4)) * q8[64 * j + l];
                i2 += ((ql[32 * j + l] >> 4)  | ((h & 2) << 3)) * q8[64 * j + 32 + l];
            }
            sumi += sm[2 * j] * i1 + sm[2 * j + 1] * i2;
        }
        sum += FP16(rd_u16(p)) * yd * (float)sumi;
        sum -= FP16(rd_u16(p + 2)) * yd * (float)k4_min_sum(sm, &y[b]);
#endif
    }
#if defined(__AVX2__)
    sum = hsum_ps(acc) - hsum128_ps(macc);
#endif
    return sum;
}

static float dot_q6_K_q8k(const uint8_t *row, const q8k_blk_t *y, int nb) {
#if defined(__AVX2__)
    const __m256i m4 = _mm256_set1_epi8(0x0F), m3 = _mm256_set1_epi8(3);
    __m256 acc = _mm256_setzero_ps();
    __m128 cacc = _mm_setzero_ps();
    for (int b = 0; b < nb; b++) {
        const uint8_t *p = row + b * 210;
        float dd = FP16(rd_u16(p + 208)) * y[b].d;
        __m256i sc16 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(p + 192)));
        __m256i sumi = _mm256_setzero_si256();
        for (int half = 0; half < 2; half++) {
            const uint8_t *ql = p + half * 64, *qh = p + 128 + half * 32;
            const int8_t *q8 = y[b].qs + half * 128;
            __m128i s8 = half ? _mm256_extracti128_si256(sc16, 1) : _mm256_castsi256_si128(sc16);
            __m256i sv8 = _mm256_inserti128_si256(_mm256_castsi128_si256(s8), s8, 1);
            __m256i a0 = _mm256_loadu_si256((const __m256i *)ql);
            __m256i a1 = _mm256_loadu_si256((const __m256i *)(ql + 32));
            __m256i hh = _mm256_loadu_si256((const __m256i *)qh);
            __m256i q[4];
            q[0] = _mm256_or_si256(_mm256_and_si256(a0, m4), _mm256_slli_epi16(_mm256_and_si256(hh, m3), 4));
            q[1] = _mm256_or_si256(_mm256_and_si256(a1, m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hh, 2), m3), 4));
            q[2] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(a0, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hh, 4), m3), 4));
            q[3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(a1, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hh, 6), m3), 4));
            for (int k = 0; k < 4; k++) {
                __m256i sv = _mm256_shuffle_epi8(sv8, _mm256_loadu_si256((const __m256i *)kshuf_q6[k]));
                __m256i dt = _mm256_maddubs_epi16(q[k], _mm256_loadu_si256((const __m256i *)(q8 + 32 * k)));
                sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(dt, sv));
            }
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(dd), _mm256_cvtepi32_ps(sumi), acc);
        cacc = _mm_fmadd_ps(_mm_set1_ps(dd * 32.0f), _mm_cvtepi32_ps(q6_corr_vec(sc16, &y[b])), cacc);
    }
    return hsum_ps(acc) - hsum128_ps(cacc);
#elif defined(FG_AVX1)
    // the scalar loop below, 16 values at a time: k = 0/1 low nibble of ql[l] / ql[l+32],
    // k = 2/3 high nibble, plus qh bits 2k..2k+1 as bits 4..5; q ≤ 63, so maddubs cannot saturate
    const __m128i m4 = _mm_set1_epi8(0x0F), m3 = _mm_set1_epi8(3);
    float sum = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *p = row + b * 210;
        const int8_t *sc = (const int8_t *)(p + 192);
        float dd = FP16(rd_u16(p + 208)) * y[b].d;
        __m128i sumi = _mm_setzero_si128();
        for (int half = 0; half < 2; half++) {
            const uint8_t *ql = p + half * 64, *qh = p + 128 + half * 32;
            const int8_t *s = sc + half * 8, *q8 = y[b].qs + half * 128;
            for (int part = 0; part < 2; part++) {
                __m128i a0 = _mm_loadu_si128((const __m128i *)(ql + 16 * part));
                __m128i a1 = _mm_loadu_si128((const __m128i *)(ql + 32 + 16 * part));
                __m128i hh = _mm_loadu_si128((const __m128i *)(qh + 16 * part));
                __m128i q[4];
                q[0] = _mm_or_si128(_mm_and_si128(a0, m4), _mm_slli_epi16(_mm_and_si128(hh, m3), 4));
                q[1] = _mm_or_si128(_mm_and_si128(a1, m4), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(hh, 2), m3), 4));
                q[2] = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(a0, 4), m4), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(hh, 4), m3), 4));
                q[3] = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(a1, 4), m4), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(hh, 6), m3), 4));
                for (int k = 0; k < 4; k++) {
                    __m128i dt = _mm_maddubs_epi16(q[k], _mm_loadu_si128((const __m128i *)(q8 + 32 * k + 16 * part)));
                    sumi = _mm_add_epi32(sumi, _mm_madd_epi16(dt, _mm_set1_epi16(s[2 * k + part])));
                }
            }
        }
        // the -32 offset: Σ_g sc_g·Σy_g
        __m128i corr = _mm_add_epi32(
            _mm_madd_epi16(_mm_cvtepi8_epi16(_mm_loadl_epi64((const __m128i *)sc)),
                           _mm_loadu_si128((const __m128i *)y[b].bsums)),
            _mm_madd_epi16(_mm_cvtepi8_epi16(_mm_loadl_epi64((const __m128i *)(sc + 8))),
                           _mm_loadu_si128((const __m128i *)(y[b].bsums + 8))));
        sum += dd * (float)(hsum_i32_128(sumi) - 32 * hsum_i32_128(corr));
    }
    return sum;
#else
    float sum = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *p = row + b * 210;
        const int8_t *sc = (const int8_t *)(p + 192);
        float dd = FP16(rd_u16(p + 208)) * y[b].d;
        int corr = 0;                      // Σ_g sc_g · Σy_g  (the -32 offset)
        for (int g = 0; g < 16; g++) corr += sc[g] * y[b].bsums[g];
        int sumi = 0;
        for (int half = 0; half < 2; half++) {
            const uint8_t *ql = p + half * 64, *qh = p + 128 + half * 32;
            const int8_t *s = sc + half * 8, *q8 = y[b].qs + half * 128;
            for (int k = 0; k < 4; k++) {
                // k: 0/1 low nibble of ql[l]/ql[l+32], 2/3 high nibble — and the qh bits at 2k
                const uint8_t *lq = ql + (k & 1) * 32;
                int lsh = (k >> 1) * 4, hsh = 2 * k, i0 = 0, i1 = 0;
                for (int l = 0; l < 32; l++) {
                    int q = ((lq[l] >> lsh) & 0xF) | (((qh[l] >> hsh) & 3) << 4);
                    if (l < 16) i0 += q * q8[32 * k + l]; else i1 += q * q8[32 * k + l];
                }
                sumi += s[2 * k] * i0 + s[2 * k + 1] * i1;
            }
        }
        sum += dd * (float)(sumi - 32 * corr);
    }
    return sum;
#endif
}

// -------------------------------------------------------------------------
// Four inputs at once (prompt batches): each weight block is loaded and unpacked once and
// multiplied with 4 activation vectors. Same integer math as the single-input kernels above,
// so the results are identical; non-AVX2 builds just call the single kernel 4 times.
// -------------------------------------------------------------------------

static void dot_q4_K_q8k_x4(const uint8_t *row, const q8k_blk_t *const y[4], int nb, float out[4]) {
#if defined(__AVX2__)
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    __m256 acc[4] = { _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps() };
    __m128 mac[4] = { _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps() };
    for (int b = 0; b < nb; b++) {
        const uint8_t *p = row + b * 144, *qs = p + 16;
        uint8_t sm[16];
        unpack_scales_k4(p + 4, sm);
        float d = FP16(rd_u16(p)), dmin = FP16(rd_u16(p + 2));
        __m256i s0 = _mm256_setzero_si256(), s1 = s0, s2 = s0, s3 = s0;
        for (int j = 0; j < 4; j++) {
            __m256i q4 = _mm256_loadu_si256((const __m256i *)(qs + 32 * j));
            __m256i lo = _mm256_and_si256(q4, m4);
            __m256i hi = _mm256_and_si256(_mm256_srli_epi16(q4, 4), m4);
            __m256i sl = _mm256_set1_epi16(sm[2 * j]), sh = _mm256_set1_epi16(sm[2 * j + 1]);
#define Q4K_T(t, acc_i) { const int8_t *q8 = y[t][b].qs + 64 * j; \
            __m256i pl = _mm256_madd_epi16(_mm256_maddubs_epi16(lo, _mm256_loadu_si256((const __m256i *)q8)), sl); \
            __m256i ph = _mm256_madd_epi16(_mm256_maddubs_epi16(hi, _mm256_loadu_si256((const __m256i *)(q8 + 32))), sh); \
            acc_i = _mm256_add_epi32(acc_i, _mm256_add_epi32(pl, ph)); }
            Q4K_T(0, s0) Q4K_T(1, s1) Q4K_T(2, s2) Q4K_T(3, s3)
#undef Q4K_T
        }
        __m256i ss[4] = { s0, s1, s2, s3 };
        __m128i mins16 = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)(sm + 8)));
        for (int t = 0; t < 4; t++) {
            float yd = y[t][b].d;
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * yd), _mm256_cvtepi32_ps(ss[t]), acc[t]);
            mac[t] = _mm_fmadd_ps(_mm_set1_ps(dmin * yd), _mm_cvtepi32_ps(k4_min_vec(mins16, &y[t][b])), mac[t]);
        }
    }
    for (int t = 0; t < 4; t++) out[t] = hsum_ps(acc[t]) - hsum128_ps(mac[t]);
#else
    for (int t = 0; t < 4; t++) out[t] = dot_q4_K_q8k(row, y[t], nb);
#endif
}

// NT ≤ 4 inputs (a constant after inlining); dot_q6_K_q8k_x4 / _xn below
static inline __attribute__((always_inline))
void dot_q6_K_q8k_nt(const int NT, const uint8_t *row, const q8k_blk_t *const *y, int nb, float *out) {
#if defined(__AVX2__)
    const __m256i m4 = _mm256_set1_epi8(0x0F), m3 = _mm256_set1_epi8(3);
    __m256 acc[4];
    __m128 cac[4];
    for (int t = 0; t < NT; t++) { acc[t] = _mm256_setzero_ps(); cac[t] = _mm_setzero_ps(); }
    for (int b = 0; b < nb; b++) {
        const uint8_t *p = row + b * 210;
        const int8_t *sc = (const int8_t *)(p + 192);
        float d = FP16(rd_u16(p + 208));
        __m256i ss[4];
        for (int t = 0; t < NT; t++) ss[t] = _mm256_setzero_si256();
        for (int half = 0; half < 2; half++) {
            const uint8_t *ql = p + half * 64, *qh = p + 128 + half * 32;
            const int8_t *s = sc + half * 8;
            __m256i a0 = _mm256_loadu_si256((const __m256i *)ql);
            __m256i a1 = _mm256_loadu_si256((const __m256i *)(ql + 32));
            __m256i hh = _mm256_loadu_si256((const __m256i *)qh);
            __m256i q[4];
            q[0] = _mm256_or_si256(_mm256_and_si256(a0, m4),
                                   _mm256_slli_epi16(_mm256_and_si256(hh, m3), 4));
            q[1] = _mm256_or_si256(_mm256_and_si256(a1, m4),
                                   _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hh, 2), m3), 4));
            q[2] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(a0, 4), m4),
                                   _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hh, 4), m3), 4));
            q[3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(a1, 4), m4),
                                   _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hh, 6), m3), 4));
            for (int k = 0; k < 4; k++) {
                __m256i sv = _mm256_insertf128_si256(_mm256_castsi128_si256(_mm_set1_epi16(s[2 * k])),
                                                     _mm_set1_epi16(s[2 * k + 1]), 1);
                for (int t = 0; t < NT; t++)
                    ss[t] = _mm256_add_epi32(ss[t], _mm256_madd_epi16(_mm256_maddubs_epi16(q[k],
                                _mm256_loadu_si256((const __m256i *)(y[t][b].qs + half * 128 + 32 * k))), sv));
            }
        }
        __m256i sc16 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)sc));
        for (int t = 0; t < NT; t++) {
            float dd = d * y[t][b].d;
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dd), _mm256_cvtepi32_ps(ss[t]), acc[t]);
            cac[t] = _mm_fmadd_ps(_mm_set1_ps(dd * 32.0f), _mm_cvtepi32_ps(q6_corr_vec(sc16, &y[t][b])), cac[t]);
        }
    }
    for (int t = 0; t < NT; t++) out[t] = hsum_ps(acc[t]) - hsum128_ps(cac[t]);
#else
    for (int t = 0; t < NT; t++) out[t] = dot_q6_K_q8k(row, y[t], nb);
#endif
}
static void dot_q6_K_q8k_x4(const uint8_t *row, const q8k_blk_t *const y[4], int nb, float out[4]) {
    dot_q6_K_q8k_nt(4, row, y, nb, out);
}
// 2 or 3 inputs (the rest of a batch after groups of 4)
static void dot_q6_K_q8k_xn(int nt, const uint8_t *row, const q8k_blk_t *const *y, int nb, float *out) {
    if (nt == 2) dot_q6_K_q8k_nt(2, row, y, nb, out);
    else         dot_q6_K_q8k_nt(3, row, y, nb, out);
}

#if defined(__AVX2__)
// mul_sum_i8 with the |a| part precomputed (a is shared by the 4 inputs)
static inline __m256i mul_sum_i8_pre(__m256i a, __m256i ax, __m256i b) {
    __m256i sy = _mm256_sign_epi8(b, a);
#if defined(__AVXVNNI__)
    return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), ax, sy);
#elif defined(__AVX512VNNI__) && defined(__AVX512VL__)
    return _mm256_dpbusd_epi32(_mm256_setzero_si256(), ax, sy);
#else
    return _mm256_madd_epi16(_mm256_maddubs_epi16(ax, sy), _mm256_set1_epi16(1));
#endif
}
#endif

// 32-element block types (Q8_0 / Q4_0 / Q5_0): bytes per block and how to get the int8 values
static inline __attribute__((always_inline))
void dot_q32_q8_nt(const int NT, uint32_t type, const uint8_t *row, const q8_blk_t *const *y, int nb, float *out) {
#if defined(__AVX2__)
    int bb = type == T_Q8_0 ? 34 : type == T_Q4_0 ? 18 : 22;
    const __m256i f0 = _mm256_set1_epi8((char)0xF0), off8 = _mm256_set1_epi8(8);
    __m256 acc[4];
    for (int t = 0; t < NT; t++) acc[t] = _mm256_setzero_ps();
    for (int b = 0; b < nb; b++) {
        const uint8_t *p = row + b * bb;
        __m256i bx;
        if (type == T_Q8_0)      bx = _mm256_loadu_si256((const __m256i *)(p + 2));
        else if (type == T_Q4_0) bx = _mm256_sub_epi8(nibbles32(p + 2), off8);
        else bx = _mm256_or_si256(nibbles32(p + 6), _mm256_andnot_si256(bytes_from_bits_32(p + 2), f0));
        __m256i ax = _mm256_sign_epi8(bx, bx);
        float d = FP16(rd_u16(p));
        for (int t = 0; t < NT; t++) {
            __m256i s = mul_sum_i8_pre(bx, ax, _mm256_loadu_si256((const __m256i *)y[t][b].qs));
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * y[t][b].d), _mm256_cvtepi32_ps(s), acc[t]);
        }
    }
    for (int t = 0; t < NT; t++) out[t] = hsum_ps(acc[t]);
#else
    for (int t = 0; t < NT; t++)
        out[t] = type == T_Q8_0 ? dot_q8_0_q8(row, y[t], nb)
               : type == T_Q4_0 ? dot_q4_0_q8(row, y[t], nb) : dot_q5_0_q8(row, y[t], nb);
#endif
}
static void dot_q32_q8_x4(uint32_t type, const uint8_t *row, const q8_blk_t *const y[4], int nb, float out[4]) {
    dot_q32_q8_nt(4, type, row, y, nb, out);
}
static void dot_q32_q8_xn(int nt, uint32_t type, const uint8_t *row, const q8_blk_t *const *y, int nb, float *out) {
    if (nt == 2) dot_q32_q8_nt(2, type, row, y, nb, out);
    else         dot_q32_q8_nt(3, type, row, y, nb, out);
}

// dot(Q2_K row, Q8-quantized x) — value d*(s&0xF)*q - dmin*(s>>4) per 16 elements:
//   Σ = d*sc*(q·xq) - dmin*m*Σxq with two scales per 32-vector (same trick as Q6_K)
static float dot_q2_K_q8(const uint8_t *row, const q8_blk_t *xq, int nb256) {
    float sum = 0.0f;
    for (int b = 0; b < nb256; b++) {
        const uint8_t *p = row + b * 84;
        const uint8_t *sc = p, *qs = p + 16;
        float d = FP16(rd_u16(p + 80)), dmin = FP16(rd_u16(p + 82));
        const q8_blk_t *xa = xq + b * 8;
#if defined(__AVX2__)
        const __m256i m3 = _mm256_set1_epi8(0x03);
        for (int half = 0; half < 2; half++) {
            __m256i bits = _mm256_loadu_si256((const __m256i *)(qs + half * 32));
            for (int j = 0; j < 4; j++) {
                __m256i qv = _mm256_and_si256(_mm256_srli_epi16(bits, 2 * j), m3);
                uint8_t sA = sc[half * 8 + 2 * j], sB = sc[half * 8 + 2 * j + 1];
                int scA = sA & 0xF, mA = sA >> 4;
                int scB = sB & 0xF, mB = sB >> 4;
                const q8_blk_t *xk = &xa[half * 4 + j];
                __m256i p16 = _mm256_maddubs_epi16(qv,
                                  _mm256_loadu_si256((const __m256i *)xk->qs));
                __m256i scv = _mm256_setr_epi16(
                    (short)scA, (short)scA, (short)scA, (short)scA,
                    (short)scA, (short)scA, (short)scA, (short)scA,
                    (short)scB, (short)scB, (short)scB, (short)scB,
                    (short)scB, (short)scB, (short)scB, (short)scB);
                int S = hsum_i32(_mm256_madd_epi16(p16, scv));
                int M = mA * (int)xk->s16[0] + mB * (int)xk->s16[1];
                sum += xk->d * (d * (float)S - dmin * (float)M);
            }
        }
#else
        for (int half = 0; half < 2; half++) {
            const uint8_t *q = qs + half * 32;
            for (int j = 0; j < 4; j++) {
                uint8_t sA = sc[half * 8 + 2 * j], sB = sc[half * 8 + 2 * j + 1];
                int scA = sA & 0xF, mA = sA >> 4;
                int scB = sB & 0xF, mB = sB >> 4;
                const q8_blk_t *xk = &xa[half * 4 + j];
                int S = 0;
                for (int l = 0; l < 32; l++) {
                    int qv = (q[l] >> (2 * j)) & 3;
                    S += qv * (l < 16 ? scA : scB) * xk->qs[l];
                }
                int M = mA * (int)xk->s16[0] + mB * (int)xk->s16[1];
                sum += xk->d * (d * (float)S - dmin * (float)M);
            }
        }
#endif
    }
    return sum;
}

// dot(Q3_K row, Q8-quantized x) — value d*(sc-32)*(q-4h̄) where h̄=0 if the high bit is set:
//   build qu = q | (hbit<<2) ∈ [0,7] so the value is (qu-4) and the sum is sc*(qu·xq) - 4*sc*Σxq
static float dot_q3_K_q8(const uint8_t *row, const q8_blk_t *xq, int nb256) {
    float sum = 0.0f;
    for (int b = 0; b < nb256; b++) {
        const uint8_t *p = row + b * 110;
        const uint8_t *hm = p, *qs = p + 32;
        float d = FP16(rd_u16(p + 108));
        uint32_t a0 = rd_u32(p + 96), a1 = rd_u32(p + 100), tmp = rd_u32(p + 104);
        uint32_t aux[4];
        aux[0] = (a0 & 0x0f0f0f0fu)        | (((tmp >> 0) & 0x03030303u) << 4);
        aux[1] = (a1 & 0x0f0f0f0fu)        | (((tmp >> 2) & 0x03030303u) << 4);
        aux[2] = ((a0 >> 4) & 0x0f0f0f0fu) | (((tmp >> 4) & 0x03030303u) << 4);
        aux[3] = ((a1 >> 4) & 0x0f0f0f0fu) | (((tmp >> 6) & 0x03030303u) << 4);
        int8_t scs[16];
        memcpy(scs, aux, 16);
        const q8_blk_t *xa = xq + b * 8;
#if defined(__AVX2__)
        const __m256i m3 = _mm256_set1_epi8(0x03);
        const __m256i four = _mm256_set1_epi8(0x04);
        __m256i hbits = _mm256_loadu_si256((const __m256i *)hm);
        for (int half = 0; half < 2; half++) {
            __m256i bits = _mm256_loadu_si256((const __m256i *)(qs + half * 32));
            for (int j = 0; j < 4; j++) {
                __m256i mv = _mm256_set1_epi8((char)(1u << (half * 4 + j)));
                __m256i hv = _mm256_and_si256(
                    _mm256_cmpeq_epi8(_mm256_and_si256(hbits, mv), mv), four);
                __m256i qu = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(bits, 2 * j), m3), hv);
                int scA = (int)scs[half * 8 + 2 * j] - 32;
                int scB = (int)scs[half * 8 + 2 * j + 1] - 32;
                const q8_blk_t *xk = &xa[half * 4 + j];
                __m256i p16 = _mm256_maddubs_epi16(qu,
                                  _mm256_loadu_si256((const __m256i *)xk->qs));
                __m256i scv = _mm256_setr_epi16(
                    (short)scA, (short)scA, (short)scA, (short)scA,
                    (short)scA, (short)scA, (short)scA, (short)scA,
                    (short)scB, (short)scB, (short)scB, (short)scB,
                    (short)scB, (short)scB, (short)scB, (short)scB);
                int S = hsum_i32(_mm256_madd_epi16(p16, scv));
                int off = 4 * (scA * (int)xk->s16[0] + scB * (int)xk->s16[1]);
                sum += d * xk->d * (float)(S - off);
            }
        }
#else
        for (int half = 0; half < 2; half++) {
            const uint8_t *q = qs + half * 32;
            for (int j = 0; j < 4; j++) {
                uint8_t m = (uint8_t)(1u << (half * 4 + j));
                int scA = (int)scs[half * 8 + 2 * j] - 32;
                int scB = (int)scs[half * 8 + 2 * j + 1] - 32;
                const q8_blk_t *xk = &xa[half * 4 + j];
                int S = 0;
                for (int l = 0; l < 32; l++) {
                    int qu = ((q[l] >> (2 * j)) & 3) | ((hm[l] & m) ? 4 : 0);
                    S += qu * (l < 16 ? scA : scB) * xk->qs[l];
                }
                int off = 4 * (scA * (int)xk->s16[0] + scB * (int)xk->s16[1]);
                sum += d * xk->d * (float)(S - off);
            }
        }
#endif
    }
    return sum;
}

// dot(IQ4_NL row, Q8-quantized x) — 32-element block: value d * kvalues[nibble]
// AVX2: the kvalues table is applied with shuffle_epi8 (16-entry lookup per lane)
static float dot_iq4_nl_q8(const uint8_t *row, const q8_blk_t *xq, int nb) {
#if defined(__AVX2__)
    const __m256i ktbl = _mm256_broadcastsi128_si256(
        _mm_loadu_si128((const __m128i *)kvalues_iq4nl));
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < nb; b++) {
        const uint8_t *p = row + b * 18;
        float d = FP16(rd_u16(p)) * xq[b].d;
        __m256i bx = _mm256_shuffle_epi8(ktbl, nibbles32(p + 2));
        __m256i by = _mm256_loadu_si256((const __m256i *)xq[b].qs);
        __m256i s32 = mul_sum_i8(bx, by);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(s32), acc);
    }
    return hsum_ps(acc);
#else
    float sum = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *p = row + b * 18;
        float d = FP16(rd_u16(p)) * xq[b].d;
        const uint8_t *qs = p + 2;
        int si = 0;
        for (int j = 0; j < 16; j++) {
            si += (int)kvalues_iq4nl[qs[j] & 0xF] * xq[b].qs[j];
            si += (int)kvalues_iq4nl[qs[j] >> 4]  * xq[b].qs[j + 16];
        }
        sum += d * (float)si;
    }
    return sum;
#endif
}

// dot(IQ4_XS row, Q8-quantized x) — 256 block = 8 activation blocks
// value d*(ls-32)*kvalues[nibble] per 32-element sub-block
static float dot_iq4_xs_q8(const uint8_t *row, const q8_blk_t *xq, int nb256) {
    float sum = 0.0f;
    for (int b = 0; b < nb256; b++) {
        const uint8_t *p = row + b * 136;
        float d = FP16(rd_u16(p));
        uint16_t sh = rd_u16(p + 2);
        const uint8_t *sl = p + 4, *qs = p + 8;
        const q8_blk_t *xa = xq + b * 8;
#if defined(__AVX2__)
        const __m256i ktbl = _mm256_broadcastsi128_si256(
            _mm_loadu_si128((const __m128i *)kvalues_iq4nl));
        for (int ib = 0; ib < 8; ib++) {
            int ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
            __m256i bx = _mm256_shuffle_epi8(ktbl, nibbles32(qs + ib * 16));
            __m256i by = _mm256_loadu_si256((const __m256i *)xa[ib].qs);
            int s32 = hsum_i32(mul_sum_i8(bx, by));
            sum += d * (float)(ls - 32) * xa[ib].d * (float)s32;
        }
#else
        for (int ib = 0; ib < 8; ib++) {
            int ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
            const uint8_t *q = qs + ib * 16;
            int si = 0;
            for (int j = 0; j < 16; j++) {
                si += (int)kvalues_iq4nl[q[j] & 0xF] * xa[ib].qs[j];
                si += (int)kvalues_iq4nl[q[j] >> 4]  * xa[ib].qs[j + 16];
            }
            sum += d * (float)(ls - 32) * xa[ib].d * (float)si;
        }
#endif
    }
    return sum;
}

// plain float dot product (the compiler auto-vectorizes it with -O3 -march=native)
// float dot product — used by attention (q·k per position) and the generic float path.
// AVX2: two 8-wide accumulators (a plain loop is one long chain of dependent adds, because
// the compiler may not reorder float sums)
static float dot_f32v(const float *a, const float *b, int n) {
#if defined(__AVX2__) && defined(__FMA__)
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
    }
    if (i + 8 <= n) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        i += 8;
    }
    float s = hsum_ps(_mm256_add_ps(s0, s1));
    for (; i < n; i++) s += a[i] * b[i];
    return s;
#elif defined(FG_AVX1)
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = _mm256_add_ps(s0, _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
        s1 = _mm256_add_ps(s1, _mm256_mul_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8)));
    }
    if (i + 8 <= n) {
        s0 = _mm256_add_ps(s0, _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
        i += 8;
    }
    float s = hsum256_f(_mm256_add_ps(s0, s1));
    for (; i < n; i++) s += a[i] * b[i];
    return s;
#else
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += a[i] * b[i]; s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2]; s3 += a[i + 3] * b[i + 3];
    }
    for (; i < n; i++) s0 += a[i] * b[i];
    return (s0 + s1) + (s2 + s3);
#endif
}

static float dot_f16_row(const uint8_t *row, const float *x, int n) {
#if defined(__F16C__) && defined(__AVX2__)
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 w = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(row + i * 2)));
        acc = _mm256_fmadd_ps(w, _mm256_loadu_ps(x + i), acc);
    }
    float s = hsum_ps(acc);
    for (; i < n; i++) s += FP16(rd_u16(row + i * 2)) * x[i];
    return s;
#elif defined(FG_AVX1)
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 w = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(row + i * 2)));
        acc = _mm256_add_ps(acc, _mm256_mul_ps(w, _mm256_loadu_ps(x + i)));
    }
    float s = hsum256_f(acc);
    for (; i < n; i++) s += FP16(rd_u16(row + i * 2)) * x[i];
    return s;
#else
    float s = 0.0f;
    for (int i = 0; i < n; i++) s += FP16(rd_u16(row + i * 2)) * x[i];
    return s;
#endif
}

// =========================================================================
// GPU (OpenCL) — the same code runs on NVIDIA, AMD and Intel
// loaded dynamically from OpenCL.dll (ships with every GPU driver) — no SDK and no build-time
// dependency; without a GPU or driver everything simply keeps running on the CPU.
// Control: --device auto|cpu|gpu|<n>|ask on the command line (see device_arg), otherwise
//          FASTGGUF_GPU = auto (default: a discrete GPU, kept only if it generates faster than the
//          CPU — see gpu_auto_pick) | on (always, integrated too) | off
//          FASTGGUF_GPU_DEVICE = device index from the [gpu] list
// =========================================================================

typedef int32_t  cl_int;
typedef uint32_t cl_uint;
typedef uint64_t cl_ulong;
typedef cl_ulong cl_bitfield;
typedef void *cl_platform_id, *cl_device_id, *cl_context, *cl_command_queue,
             *cl_program, *cl_kernel, *cl_mem;

#define CL_SUCCESS                    0
#define CL_DEVICE_TYPE_GPU            (1ULL << 2)
#define CL_DEVICE_NAME                0x102B
#define CL_DEVICE_VENDOR_ID           0x1001
#define CL_DEVICE_GLOBAL_MEM_SIZE     0x101F
#define CL_DEVICE_MAX_MEM_ALLOC_SIZE  0x1010
#define CL_DEVICE_HOST_UNIFIED_MEMORY 0x1035
#define CL_MEM_READ_WRITE             (1ULL << 0)
#define CL_MEM_READ_ONLY              (1ULL << 2)
#define CL_MEM_WRITE_ONLY             (1ULL << 1)
#define CL_PROGRAM_BUILD_LOG          0x1183

static struct {
    cl_int (*GetPlatformIDs)(cl_uint, cl_platform_id *, cl_uint *);
    cl_int (*GetDeviceIDs)(cl_platform_id, cl_bitfield, cl_uint, cl_device_id *, cl_uint *);
    cl_int (*GetDeviceInfo)(cl_device_id, cl_uint, size_t, void *, size_t *);
    cl_context (*CreateContext)(const intptr_t *, cl_uint, const cl_device_id *, void *, void *, cl_int *);
    cl_command_queue (*CreateCommandQueue)(cl_context, cl_device_id, cl_bitfield, cl_int *);
    cl_program (*CreateProgramWithSource)(cl_context, cl_uint, const char **, const size_t *, cl_int *);
    cl_int (*BuildProgram)(cl_program, cl_uint, const cl_device_id *, const char *, void *, void *);
    cl_int (*GetProgramBuildInfo)(cl_program, cl_device_id, cl_uint, size_t, void *, size_t *);
    cl_kernel (*CreateKernel)(cl_program, const char *, cl_int *);
    cl_int (*SetKernelArg)(cl_kernel, cl_uint, size_t, const void *);
    cl_mem (*CreateBuffer)(cl_context, cl_bitfield, size_t, void *, cl_int *);
    cl_int (*EnqueueWriteBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, const void *, cl_uint, const void *, void *);
    cl_int (*EnqueueReadBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, void *, cl_uint, const void *, void *);
    cl_int (*EnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const size_t *, const size_t *, const size_t *, cl_uint, const void *, void *);
    cl_int (*Finish)(cl_command_queue);
    cl_int (*ReleaseMemObject)(cl_mem);
} cl;

#ifndef _WIN32
#include <dlfcn.h>
#endif

static int cl_load_runtime(void) {
#ifdef _WIN32
#ifndef LOAD_LIBRARY_SEARCH_SYSTEM32
#define LOAD_LIBRARY_SEARCH_SYSTEM32 0x00000800
#endif
    // from System32 only (the GPU driver installs the OpenCL loader there): a bare LoadLibrary also
    // searches the program's folder and PATH, where a planted OpenCL.dll would run inside the server
    HMODULE h = LoadLibraryExA("OpenCL.dll", NULL, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!h) return -1;
#define CLSYM(n) (*(void **)&cl.n = (void *)GetProcAddress(h, "cl" #n))
#else
    void *h = dlopen("libOpenCL.so.1", RTLD_NOW);
    if (!h) h = dlopen("libOpenCL.so", RTLD_NOW);
    if (!h) return -1;
#define CLSYM(n) (*(void **)&cl.n = dlsym(h, "cl" #n))
#endif
    if (!CLSYM(GetPlatformIDs) || !CLSYM(GetDeviceIDs) || !CLSYM(GetDeviceInfo) ||
        !CLSYM(CreateContext) || !CLSYM(CreateCommandQueue) ||
        !CLSYM(CreateProgramWithSource) || !CLSYM(BuildProgram) ||
        !CLSYM(GetProgramBuildInfo) || !CLSYM(CreateKernel) || !CLSYM(SetKernelArg) ||
        !CLSYM(CreateBuffer) || !CLSYM(EnqueueWriteBuffer) || !CLSYM(EnqueueReadBuffer) ||
        !CLSYM(EnqueueNDRangeKernel) || !CLSYM(Finish) || !CLSYM(ReleaseMemObject))
        return -1;
#undef CLSYM
    return 0;
}

// one kernel per quant type: out[row] = dot(W[row], x) — one work-group per row
// Q4_0, Q5_0, Q8_0 (8 lanes per block) and Q4_K, Q6_K (16 lanes per block) split each block
// between lanes: with one lane per block, a 2048-wide Q4_K row kept only 8 of the 64 lanes busy
// and an MX450 read its weights at 2.5-11 GB/s (now 30-75 GB/s on the large matrices).
// Loads are typed (ushort/uint2/float2/float4) and aligned: vload from uchar* was 2x slower there.
// Q4_K blocks are 144 bytes (8-aligned); the others are only 2-aligned, hence the ushort loads
#define GPU_WGS 64
enum { GK_F32, GK_F16, GK_BF16, GK_Q4_0, GK_Q4_1, GK_Q5_0, GK_Q5_1, GK_Q8_0,
       GK_Q4_K, GK_Q5_K, GK_Q6_K, GK_IQ4_NL, GK_COUNT };

static const char *GPU_KERNEL_NAMES[GK_COUNT] = {
    "mv_f32", "mv_f16", "mv_bf16", "mv_q4_0", "mv_q4_1", "mv_q5_0", "mv_q5_1",
    "mv_q8_0", "mv_q4_K", "mv_q5_K", "mv_q6_K", "mv_iq4_nl",
};

static int gpu_kernel_for(uint32_t type) {
    switch (type) {
    case T_F32:  return GK_F32;   case T_F16:  return GK_F16;  case T_BF16: return GK_BF16;
    case T_Q4_0: return GK_Q4_0;  case T_Q4_1: return GK_Q4_1;
    case T_Q5_0: return GK_Q5_0;  case T_Q5_1: return GK_Q5_1; case T_Q8_0: return GK_Q8_0;
    case T_Q4_K: return GK_Q4_K;  case T_Q5_K: return GK_Q5_K; case T_Q6_K: return GK_Q6_K;
    case T_IQ4_NL: return GK_IQ4_NL;
    default: return -1;   // Q2_K/Q3_K/IQ4_XS stay on the CPU
    }
}

// kernel argument n: number of blocks (or number of elements for float types)
static int gpu_nblocks(uint32_t type, int cols) {
    switch (type) {
    case T_F32: case T_F16: case T_BF16: return cols;
    case T_Q4_0: case T_Q4_1: case T_Q5_0: case T_Q5_1: case T_Q8_0: case T_IQ4_NL:
        return cols % 32 == 0 ? cols / 32 : -1;
    case T_Q4_K: case T_Q5_K: case T_Q6_K:
        return cols % 256 == 0 ? cols / 256 : -1;
    default: return -1;
    }
}

// kernel source — dequantization follows dequantize_row above (the same values, split between lanes)
static const char *GPU_SRC =
"inline float h2f(__global const uchar *p){ return vload_half(0,(__global const half*)p); }\n"
"void sm4(int j, __global const uchar *q, uchar *sc, uchar *m){\n"
"  if(j<4){ *sc=q[j]&63; *m=q[j+4]&63; }\n"
"  else { *sc=(uchar)((q[j+4]&0xF)|((q[j-4]>>6)<<4)); *m=(uchar)((q[j+4]>>4)|((q[j]>>6)<<4)); }\n"
"}\n"
"inline uint ld4(__global const ushort *p, int i){ return (uint)p[i]|((uint)p[i+1]<<16); }\n"
"__constant float IQ4NL[16]={-127.f,-104.f,-83.f,-65.f,-49.f,-35.f,-22.f,-10.f,1.f,13.f,25.f,38.f,53.f,69.f,89.f,113.f};\n"
"#define ARGS __global const uchar *wv, ulong st, __global const float *x, __global float *y, int n\n"
"#define HEAD int row=get_group_id(0); int lid=get_local_id(0); __global const uchar *w=wv+(ulong)row*st; float acc=0.f;\n"
"#define TAIL __local float red[WGS]; red[lid]=acc; barrier(CLK_LOCAL_MEM_FENCE); for(int s=WGS/2;s>0;s>>=1){ if(lid<s) red[lid]+=red[lid+s]; barrier(CLK_LOCAL_MEM_FENCE); } if(lid==0) y[row]=red[0];\n"
"__kernel void mv_f32(ARGS){ HEAD __global const float *f=(__global const float*)w;\n"
"  for(int i=lid;i<n;i+=WGS) acc+=f[i]*x[i]; TAIL }\n"
"__kernel void mv_f16(ARGS){ HEAD __global const half *hh=(__global const half*)w;\n"
"  for(int i=lid;i<n;i+=WGS) acc+=vload_half(i,hh)*x[i]; TAIL }\n"
"__kernel void mv_bf16(ARGS){ HEAD __global const ushort *u=(__global const ushort*)w;\n"
"  for(int i=lid;i<n;i+=WGS) acc+=as_float((uint)u[i]<<16)*x[i]; TAIL }\n"
"__kernel void mv_q4_0(ARGS){ HEAD int sub=lid&7, j0=sub*2;\n"
"  __global const float2 *x2=(__global const float2*)x;\n"
"  for(int b=lid>>3;b<n;b+=WGS/8){ __global const ushort *p=(__global const ushort*)(w+b*18); float d=vload_half(0,(__global const half*)p);\n"
"    uint q=p[1+sub];\n"
"    float4 v=(float4)((float)((int)(q&15)-8),(float)((int)((q>>8)&15)-8),(float)((int)((q>>4)&15)-8),(float)((int)(q>>12)-8));\n"
"    float2 xa=x2[(b*32+j0)>>1], xb=x2[(b*32+j0+16)>>1];\n"
"    acc+=d*dot(v,(float4)(xa,xb)); } TAIL }\n"
"__kernel void mv_q4_1(ARGS){ HEAD\n"
"  for(int b=lid;b<n;b+=WGS){ __global const uchar *p=w+b*20; float d=h2f(p), m=h2f(p+2); float s=0.f, sx=0.f;\n"
"    for(int j=0;j<16;j++){ int q=p[4+j]; float x0=x[b*32+j], x1=x[b*32+j+16];\n"
"      s+=(float)(q&15)*x0+(float)(q>>4)*x1; sx+=x0+x1; }\n"
"    acc+=d*s+m*sx; } TAIL }\n"
"__kernel void mv_q5_0(ARGS){ HEAD int sub=lid&7, j0=sub*2;\n"
"  __global const float2 *x2=(__global const float2*)x;\n"
"  for(int b=lid>>3;b<n;b+=WGS/8){ __global const ushort *p=(__global const ushort*)(w+b*22); float d=vload_half(0,(__global const half*)p);\n"
"    uint qh=(uint)p[1]|((uint)p[2]<<16), q=p[3+sub];\n"
"    float4 v=(float4)((float)((int)((q&15)|(((qh>>j0)<<4)&16))-16), (float)((int)(((q>>8)&15)|(((qh>>(j0+1))<<4)&16))-16),\n"
"                      (float)((int)(((q>>4)&15)|((qh>>(j0+12))&16))-16), (float)((int)((q>>12)|((qh>>(j0+13))&16))-16));\n"
"    float2 xa=x2[(b*32+j0)>>1], xb=x2[(b*32+j0+16)>>1];\n"
"    acc+=d*dot(v,(float4)(xa,xb)); } TAIL }\n"
"__kernel void mv_q5_1(ARGS){ HEAD\n"
"  for(int b=lid;b<n;b+=WGS){ __global const uchar *p=w+b*24; float d=h2f(p), m=h2f(p+2);\n"
"    uint qh=(uint)p[4]|((uint)p[5]<<8)|((uint)p[6]<<16)|((uint)p[7]<<24); float s=0.f, sx=0.f;\n"
"    for(int j=0;j<16;j++){ int q=p[8+j]; float x0=x[b*32+j], x1=x[b*32+j+16];\n"
"      s+=(float)((q&15)|(((qh>>j)<<4)&16))*x0+(float)((q>>4)|((qh>>(j+12))&16))*x1; sx+=x0+x1; }\n"
"    acc+=d*s+m*sx; } TAIL }\n"
"__kernel void mv_q8_0(ARGS){ HEAD int sub=lid&7;\n"
"  __global const float4 *x4=(__global const float4*)x;\n"
"  for(int b=lid>>3;b<n;b+=WGS/8){ __global const ushort *p=(__global const ushort*)(w+b*34); float d=vload_half(0,(__global const half*)p);\n"
"    uint lo=p[1+sub*2], hi=p[2+sub*2];\n"
"    float4 q=(float4)((float)as_char((uchar)(lo&255)),(float)as_char((uchar)(lo>>8)),(float)as_char((uchar)(hi&255)),(float)as_char((uchar)(hi>>8)));\n"
"    acc+=d*dot(q,x4[b*8+sub]); } TAIL }\n"
"__kernel void mv_q4_K(ARGS){ HEAD int sub=lid&15, g=sub>>2, l0=(sub&3)*8, hi=g>>1, j1=(2*g)&3;\n"
"  __global const float4 *x4=(__global const float4*)x;\n"
"  for(int b=lid>>4;b<n;b+=WGS/16){ __global const uchar *p=w+b*144; float d=h2f(p), dmin=h2f(p+2);\n"
"    __global const uchar *q=p+4; int a0=q[j1],b0=q[j1+4],c0=q[j1+8],a1=q[j1+1],b1=q[j1+5],c1=q[j1+9];\n"
"    float s1=(float)(hi?((c0&15)|((a0>>6)<<4)):(a0&63)), m1=(float)(hi?((c0>>4)|((b0>>6)<<4)):(b0&63));\n"
"    float s2=(float)(hi?((c1&15)|((a1>>6)<<4)):(a1&63)), m2=(float)(hi?((c1>>4)|((b1>>6)<<4)):(b1&63));\n"
"    uint2 qw=((__global const uint2*)(p+16+32*g+l0))[0];\n"
"    int xo=(b*256+64*g+l0)>>2; float4 xa=x4[xo], xb=x4[xo+1], xc=x4[xo+8], xd=x4[xo+9];\n"
"    float4 l0v=(float4)(qw.x&15,(qw.x>>8)&15,(qw.x>>16)&15,(qw.x>>24)&15), l1v=(float4)(qw.y&15,(qw.y>>8)&15,(qw.y>>16)&15,(qw.y>>24)&15);\n"
"    float4 h0v=(float4)((qw.x>>4)&15,(qw.x>>12)&15,(qw.x>>20)&15,qw.x>>28), h1v=(float4)((qw.y>>4)&15,(qw.y>>12)&15,(qw.y>>20)&15,qw.y>>28);\n"
"    float4 one=(float4)1.f;\n"
"    float t1=dot(l0v,xa)+dot(l1v,xb), u1=dot(xa+xb,one);\n"
"    float t2=dot(h0v,xc)+dot(h1v,xd), u2=dot(xc+xd,one);\n"
"    acc+=d*(s1*t1+s2*t2)-dmin*(m1*u1+m2*u2); } TAIL }\n"
"__kernel void mv_q5_K(ARGS){ HEAD\n"
"  for(int b=lid;b<n;b+=WGS){ __global const uchar *p=w+b*176; float d=h2f(p), dmin=h2f(p+2);\n"
"    __global const uchar *sc=p+4, *qh=p+16, *ql=p+48; int yb=b*256, is=0, qi=0; int hb1=1, hb2=2;\n"
"    for(int j=0;j<256;j+=64){ uchar s1,m1,s2,m2; sm4(is,sc,&s1,&m1); sm4(is+1,sc,&s2,&m2);\n"
"      float t1=0.f,u1=0.f,t2=0.f,u2=0.f;\n"
"      for(int l=0;l<32;l++){ int q=ql[qi+l]; float x0=x[yb+j+l], x1=x[yb+j+l+32];\n"
"        float h1=(qh[l]&hb1)?16.f:0.f, hx=(qh[l]&hb2)?16.f:0.f;\n"
"        t1+=((float)(q&15)+h1)*x0; u1+=x0; t2+=((float)(q>>4)+hx)*x1; u2+=x1; }\n"
"      acc+=d*(float)s1*t1-dmin*(float)m1*u1+d*(float)s2*t2-dmin*(float)m2*u2;\n"
"      qi+=32; is+=2; hb1<<=2; hb2<<=2; } } TAIL }\n"
"__kernel void mv_q6_K(ARGS){ HEAD int sub=lid&15, hf=sub>>3, l0=(sub&7)*4, is=l0>>4;\n"
"  __global const float4 *x4=(__global const float4*)x;\n"
"  for(int b=lid>>4;b<n;b+=WGS/16){ __global const uchar *p=w+b*210; __global const ushort *u=(__global const ushort*)p;\n"
"    float d=vload_half(104,(__global const half*)p); __global const char *sc=(__global const char*)(p+192+8*hf+is);\n"
"    uint a=ld4(u,(64*hf+l0)>>1), c=ld4(u,(64*hf+l0+32)>>1), h=ld4(u,(128+32*hf+l0)>>1);\n"
"    int4 A=convert_int4((uint4)(a&255,(a>>8)&255,(a>>16)&255,a>>24)), C=convert_int4((uint4)(c&255,(c>>8)&255,(c>>16)&255,c>>24));\n"
"    int4 H=convert_int4((uint4)(h&255,(h>>8)&255,(h>>16)&255,h>>24));\n"
"    int4 q1=(A&15)|((H&3)<<4), q2=(C&15)|(((H>>2)&3)<<4), q3=(A>>4)|(((H>>4)&3)<<4), q4=(C>>4)|(((H>>6)&3)<<4);\n"
"    int xo=(b*256+128*hf+l0)>>2;\n"
"    acc+=d*((float)sc[0]*dot(convert_float4(q1-32),x4[xo])+(float)sc[2]*dot(convert_float4(q2-32),x4[xo+8])\n"
"           +(float)sc[4]*dot(convert_float4(q3-32),x4[xo+16])+(float)sc[6]*dot(convert_float4(q4-32),x4[xo+24])); } TAIL }\n"
"__kernel void mv_iq4_nl(ARGS){ HEAD\n"
"  for(int b=lid;b<n;b+=WGS){ __global const uchar *p=w+b*18; float d=h2f(p); float s=0.f;\n"
"    for(int j=0;j<16;j++){ int q=p[2+j]; s+=IQ4NL[q&15]*x[b*32+j]+IQ4NL[q>>4]*x[b*32+j+16]; }\n"
"    acc+=d*s; } TAIL }\n"
"__kernel void silu_mul(__global float *g, __global const float *u, int n){ int i=get_global_id(0);\n"
"  if(i<n){ float x=g[i]; g[i]=x/(1.f+exp(-x))*u[i]; } }\n"
"__kernel void gelu_mul(__global float *g, __global const float *u, int n){ int i=get_global_id(0);\n"
"  if(i<n){ float x=g[i]; g[i]=0.5f*x*(1.f+tanh(0.7978845608028654f*(x+0.044715f*x*x*x)))*u[i]; } }\n"
"__kernel void rms_norm(__global const float *in, __global const float *w, __global float *out, int n, float eps){\n"
"  int lid=get_local_id(0); __local float red[256]; float s=0.f;\n"
"  for(int i=lid;i<n;i+=256){ float v=in[i]; s+=v*v; } red[lid]=s; barrier(CLK_LOCAL_MEM_FENCE);\n"
"  for(int k=128;k>0;k>>=1){ if(lid<k) red[lid]+=red[lid+k]; barrier(CLK_LOCAL_MEM_FENCE); }\n"
"  float inv=1.f/sqrt(red[0]/(float)n+eps); for(int i=lid;i<n;i+=256) out[i]=in[i]*inv*w[i]; }\n"
"__kernel void add_vec(__global float *out, __global const float *a, __global const float *b, int n){\n"
"  int i=get_global_id(0); if(i<n) out[i]=a[i]+b[i]; }\n";

static struct {
    int state;              // 0 not initialized yet, 1 ready, -1 disabled/unavailable
    cl_context ctx;
    cl_command_queue q;
    cl_kernel k[GK_COUNT];
    cl_kernel k_silu, k_gelu;   // gate = act(gate) * up, for the FFN kept on the GPU
    cl_mem xbuf, ybuf;
    size_t xcap, ycap;      // in bytes
    cl_mem b[4];            // outputs of fg_gpu_matvec_multi / fg_gpu_ffn
    size_t bcap[4];
    cl_kernel k_rms, k_add;     // RMSNorm and vector add, for layers kept on the GPU (gpu_layer_tail)
    cl_mem c[12];               // the activations of gpu_layer_tail (GC_*)
    size_t ccap[12];
    struct { const float *p; int n; uint64_t h; cl_mem m; } cw[1024];   // norm weights uploaded once
    int ncw;
    cl_ulong vram, max_alloc, budget;
    uint64_t used;
    int n_offloaded, n_skip_type, n_skip_mem;
    int forced;             // the GPU was asked for (--device gpu/<n>, FASTGGUF_GPU=on, _DEVICE): no speed test
    int paused;             // 1 while the auto speed test times the CPU
    char name[100];
} g_gpu;

typedef struct { cl_device_id dev; char name[100]; cl_ulong mem; int unified; cl_uint vendor; } gpudev_t;

// --device: "auto", "cpu", "gpu" or a device index. NULL = not given, the FASTGGUF_GPU* variables decide
static const char *g_device;

static int gpu_list_devices(gpudev_t *out, int cap) {
    cl_platform_id plats[8];
    cl_uint np = 0;
    if (cl.GetPlatformIDs(8, plats, &np) != CL_SUCCESS) return 0;
    int n = 0;
    for (cl_uint p = 0; p < np && n < cap; p++) {
        cl_device_id devs[8];
        cl_uint nd = 0;
        if (cl.GetDeviceIDs(plats[p], CL_DEVICE_TYPE_GPU, 8, devs, &nd) != CL_SUCCESS) continue;
        for (cl_uint d = 0; d < nd && n < cap; d++) {
            gpudev_t *g = &out[n];
            g->dev = devs[d];
            g->name[0] = 0; g->mem = 0; g->unified = 0;
            cl.GetDeviceInfo(devs[d], CL_DEVICE_NAME, sizeof(g->name) - 1, g->name, NULL);
            cl.GetDeviceInfo(devs[d], CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(g->mem), &g->mem, NULL);
            cl_uint uni = 0;
            cl.GetDeviceInfo(devs[d], CL_DEVICE_HOST_UNIFIED_MEMORY, sizeof(uni), &uni, NULL);
            g->unified = (int)uni;
            g->vendor = 0;   // PCI vendor id
            cl.GetDeviceInfo(devs[d], CL_DEVICE_VENDOR_ID, sizeof(g->vendor), &g->vendor, NULL);
            n++;
        }
    }
    return n;
}

// the discrete GPU with the most memory; an integrated one only if there is no other and
// allow_integrated is set. -1 = none
static int gpu_best(const gpudev_t *devs, int n, int allow_integrated) {
    int pick = -1;
    for (int i = 0; i < n; i++)
        if (!devs[i].unified && (pick < 0 || devs[i].mem > devs[pick].mem)) pick = i;
    if (pick < 0 && allow_integrated)
        for (int i = 0; i < n; i++)
            if (pick < 0 || devs[i].mem > devs[pick].mem) pick = i;
    return pick;
}

// names the graphics cards Windows knows about whose driver offers no OpenCL device (driver crashed,
// missing or too old). Without this a broken driver looks as if the PC had no such card
static void gpu_report_missing(const gpudev_t *devs, int n) {
#ifdef _WIN32
    static const struct { const char *pci; cl_uint id; } vendors[] = {
        { "PCI\\VEN_10DE", 0x10DE }, { "PCI\\VEN_1002", 0x1002 }, { "PCI\\VEN_8086", 0x8086 } };
    // the configuration manager, loaded at runtime like OpenCL so the build needs no extra library
    HMODULE h = LoadLibraryExA("cfgmgr32.dll", NULL, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!h) return;
    DWORD (WINAPI *list_size)(ULONG *, const char *, ULONG);
    DWORD (WINAPI *list)(const char *, char *, ULONG, ULONG);
    DWORD (WINAPI *locate)(DWORD *, char *, ULONG);
    DWORD (WINAPI *prop)(DWORD, ULONG, ULONG *, void *, ULONG *, ULONG);
    *(void **)&list_size = (void *)GetProcAddress(h, "CM_Get_Device_ID_List_SizeA");
    *(void **)&list = (void *)GetProcAddress(h, "CM_Get_Device_ID_ListA");
    *(void **)&locate = (void *)GetProcAddress(h, "CM_Locate_DevNodeA");
    *(void **)&prop = (void *)GetProcAddress(h, "CM_Get_DevNode_Registry_PropertyA");
    const char *display = "{4d36e968-e325-11ce-bfc1-08002be10318}";   // the "Display adapters" class
    const ULONG flags = 0x100 | 0x200;                                // present devices, filter = class
    ULONG len = 0;
    char *ids = NULL;
    if (list_size && list && locate && prop && list_size(&len, display, flags) == 0 && len > 1 &&
        (ids = (char *)calloc(1, (size_t)len + 2)) != NULL && list(display, ids, len, flags) == 0) {
        for (char *id = ids; *id; id += strlen(id) + 1) {
            for (int v = 0; v < 3; v++) {
                if (strncmp(id, vendors[v].pci, strlen(vendors[v].pci)) != 0) continue;
                int seen = 0;
                for (int i = 0; i < n; i++) seen |= devs[i].vendor == vendors[v].id;
                DWORD node = 0;
                char name[200] = {0};
                ULONG nlen = sizeof(name) - 1;
                if (seen || locate(&node, id, 0) != 0 || prop(node, 1, NULL, name, &nlen, 0) != 0) continue;
                printf("[gpu] %s is installed but its driver does not answer (no OpenCL) - "
                       "restart the PC or reinstall the graphics driver\n", name);
            }
        }
    }
    free(ids);
    FreeLibrary(h);
#else
    (void)devs; (void)n;
#endif
}

static void gpu_print_device(const char *prefix, int i, const gpudev_t *d) {
    printf("%s%d: %s (%s, %llu MB)\n", prefix, i, d->name, d->unified ? "integrated" : "discrete",
           (unsigned long long)(d->mem >> 20));
}

static int is_index(const char *s) { return *s && strspn(s, "0123456789") == strlen(s) && strlen(s) < 4; }

// was the GPU asked for by hand? (for models that only run on the CPU)
static int gpu_requested(void) {
    if (g_device) return strcmp(g_device, "gpu") == 0 || is_index(g_device);
    const char *e = getenv("FASTGGUF_GPU");
    return e && (!strcmp(e, "on") || !strcmp(e, "1") || !strcmp(e, "force") || !strcmp(e, "gpu"));
}

// float → fp16 (self-check only)
static uint16_t gpu_f16(float f) {
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000;
    int32_t exp = (int32_t)((x >> 23) & 0xFF) - 127 + 15;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((x & 0x7FFFFF) >> 13));
}

static int fg_gpu_matvec_raw(cl_mem w, uint32_t type, uint64_t stride,
                             const float *x, float *out, int cols, int64_t rows);

// self-check: random rows for every type, GPU result compared against the CPU
static int gpu_selfcheck(void) {
    enum { COLS = 512, ROWS = 3 };
    static const uint32_t types[GK_COUNT] = {
        T_F32, T_F16, T_BF16, T_Q4_0, T_Q4_1, T_Q5_0, T_Q5_1, T_Q8_0,
        T_Q4_K, T_Q5_K, T_Q6_K, T_IQ4_NL,
    };
    float *x = (float *)malloc(COLS * sizeof(float));
    float *ref = (float *)malloc(COLS * sizeof(float));
    float got[ROWS];
    uint64_t seed = 0x12345678ABCDEFULL;
    for (int i = 0; i < COLS; i++) {
        seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        x[i] = (float)((seed >> 33) & 0xFFFF) / 32768.0f - 1.0f;
    }
    int fail = 0;
    for (int ti = 0; ti < GK_COUNT && !fail; ti++) {
        uint32_t type = types[ti];
        uint64_t stride = row_stride(type, COLS);
        uint8_t *w = (uint8_t *)malloc((size_t)stride * ROWS);
        for (size_t i = 0; i < (size_t)stride * ROWS; i++) {
            seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
            w[i] = (uint8_t)(seed >> 33);
        }
        // random-byte fp16 scales may be inf/NaN — write small sane values
        uint64_t be = 32, bb = 0;
        block_size_of(type, &be, &bb);
        for (int r = 0; r < ROWS; r++) {
            uint8_t *rb = w + (size_t)r * stride;
            for (uint64_t b = 0; b < COLS / be; b++) {
                uint8_t *p = rb + b * bb;
                seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
                float d = 0.01f + (float)((seed >> 33) & 0xFF) / 2560.0f;
                uint16_t h = gpu_f16(d);
                switch (type) {
                case T_F32:  memcpy(p, &d, 4); break;
                case T_F16:  memcpy(p, &h, 2); break;
                case T_BF16: { uint32_t u; memcpy(&u, &d, 4); uint16_t bf = (uint16_t)(u >> 16); memcpy(p, &bf, 2); break; }
                case T_Q4_1: case T_Q5_1: case T_Q4_K: case T_Q5_K:
                    memcpy(p, &h, 2); memcpy(p + 2, &h, 2); break;
                case T_Q6_K: memcpy(p + 208, &h, 2); break;
                default:     memcpy(p, &h, 2); break;
                }
            }
        }
        // GPU
        cl_int err = 0;
        cl_mem wb = cl.CreateBuffer(g_gpu.ctx, CL_MEM_READ_ONLY, (size_t)stride * ROWS, NULL, &err);
        if (!wb || err != CL_SUCCESS ||
            cl.EnqueueWriteBuffer(g_gpu.q, wb, 1, 0, (size_t)stride * ROWS, w, 0, NULL, NULL) != CL_SUCCESS ||
            fg_gpu_matvec_raw(wb, type, stride, x, got, COLS, ROWS) != 0)
            fail = 1;
        // CPU
        for (int r = 0; r < ROWS && !fail; r++) {
            if (dequantize_row(type, w + (size_t)r * stride, ref, COLS) != 0) { fail = 1; break; }
            float want = dot_f32v(ref, x, COLS);
            float diff = fabsf(want - got[r]);
            if (diff > 1e-2f + 1e-3f * fabsf(want)) {
                fprintf(stderr, "[gpu] selfcheck %s row %d: cpu=%g gpu=%g\n",
                        type_name(type), r, want, got[r]);
                fail = 1;
            }
        }
        if (wb) cl.ReleaseMemObject(wb);
        free(w);
    }
    free(x); free(ref);
    return fail ? -1 : 0;
}

// mode 0: normal (respects --device / FASTGGUF_GPU) — mode 1: probe (ignores off and accepts integrated)
static void fg_gpu_init_ex(int mode) {
    if (g_gpu.state != 0) return;
    g_gpu.state = -1;

    const char *env = getenv("FASTGGUF_GPU");
    const char *devenv = getenv("FASTGGUF_GPU_DEVICE");
    if (g_device) {     // the command line replaces both variables
        int idx = is_index(g_device);
        devenv = idx ? g_device : NULL;
        env = idx ? NULL : g_device;
    }
    int force_on = mode == 1;
    if (mode == 0 && env) {
        if (!strcmp(env, "off") || !strcmp(env, "0") || !strcmp(env, "cpu") || !strcmp(env, "none"))
            return;
        if (!strcmp(env, "on") || !strcmp(env, "1") || !strcmp(env, "force") || !strcmp(env, "gpu"))
            force_on = 1;
    }
    int want_idx = devenv ? atoi(devenv) : -1;
    if (want_idx >= 0) force_on = 1;
    g_gpu.forced = force_on;   // asked for explicitly: model_load keeps the GPU without timing it

    if (cl_load_runtime() != 0) {
        if (force_on) fprintf(stderr, "[gpu] OpenCL runtime not found - staying on CPU\n");
        if (force_on) gpu_report_missing(NULL, 0);
        return;
    }
    gpudev_t devs[16];
    int n = gpu_list_devices(devs, 16);
    if (n == 0) {
        if (force_on) fprintf(stderr, "[gpu] no OpenCL GPU found - staying on CPU\n");
        if (force_on) gpu_report_missing(NULL, 0);
        return;
    }
    for (int i = 0; i < n; i++) gpu_print_device("[gpu] device ", i, &devs[i]);
    gpu_report_missing(devs, n);

    // without a discrete GPU an integrated one is used only when explicitly requested
    int pick = want_idx >= 0 && want_idx < n ? want_idx : gpu_best(devs, n, force_on);
    if (pick < 0) {
        printf("[gpu] only integrated GPU found - staying on CPU (--device gpu uses it)\n");
        return;
    }

    cl_int err = 0;
    g_gpu.ctx = cl.CreateContext(NULL, 1, &devs[pick].dev, NULL, NULL, &err);
    if (!g_gpu.ctx || err != CL_SUCCESS) { fprintf(stderr, "[gpu] context failed (%d)\n", err); return; }
    g_gpu.q = cl.CreateCommandQueue(g_gpu.ctx, devs[pick].dev, 0, &err);
    if (!g_gpu.q || err != CL_SUCCESS) { fprintf(stderr, "[gpu] queue failed (%d)\n", err); return; }

    cl_program prog = cl.CreateProgramWithSource(g_gpu.ctx, 1, &GPU_SRC, NULL, &err);
    if (!prog || err != CL_SUCCESS) { fprintf(stderr, "[gpu] program failed (%d)\n", err); return; }
    char opts[64];
    snprintf(opts, sizeof(opts), "-cl-mad-enable -DWGS=%d", GPU_WGS);
    if (cl.BuildProgram(prog, 1, &devs[pick].dev, opts, NULL, NULL) != CL_SUCCESS) {
        char log[4096] = {0};
        cl.GetProgramBuildInfo(prog, devs[pick].dev, CL_PROGRAM_BUILD_LOG, sizeof(log) - 1, log, NULL);
        fprintf(stderr, "[gpu] kernel build failed:\n%s\n", log);
        return;
    }
    for (int i = 0; i < GK_COUNT; i++) {
        g_gpu.k[i] = cl.CreateKernel(prog, GPU_KERNEL_NAMES[i], &err);
        if (!g_gpu.k[i] || err != CL_SUCCESS) {
            fprintf(stderr, "[gpu] kernel %s failed (%d)\n", GPU_KERNEL_NAMES[i], err);
            return;
        }
    }
    g_gpu.k_silu = cl.CreateKernel(prog, "silu_mul", &err);
    if (err == CL_SUCCESS) g_gpu.k_gelu = cl.CreateKernel(prog, "gelu_mul", &err);
    if (err == CL_SUCCESS) g_gpu.k_rms = cl.CreateKernel(prog, "rms_norm", &err);
    if (err == CL_SUCCESS) g_gpu.k_add = cl.CreateKernel(prog, "add_vec", &err);
    if (!g_gpu.k_silu || !g_gpu.k_gelu || !g_gpu.k_rms || !g_gpu.k_add || err != CL_SUCCESS) {
        fprintf(stderr, "[gpu] helper kernels failed (%d)\n", err);
        return;
    }
    g_gpu.vram = devs[pick].mem;
    g_gpu.max_alloc = 0;
    cl.GetDeviceInfo(devs[pick].dev, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof(g_gpu.max_alloc), &g_gpu.max_alloc, NULL);
    snprintf(g_gpu.name, sizeof(g_gpu.name), "%s", devs[pick].name);

    // weight memory budget: ~87% of VRAM by default, or FASTGGUF_GPU_MEM (GB)
    // for models larger than VRAM (e.g. 40B on a 16GB card) what fits is uploaded, the rest stays on the CPU
    const char *menv = getenv("FASTGGUF_GPU_MEM");
    double mem_gb = menv ? atof(menv) : 0.0;
    g_gpu.budget = mem_gb > 0 ? (cl_ulong)(mem_gb * 1073741824.0) : g_gpu.vram - g_gpu.vram / 8;

    g_gpu.state = 1;    // temporary — the self-check needs fg_gpu_matvec_raw
    if (gpu_selfcheck() != 0) {
        fprintf(stderr, "[gpu] selfcheck FAILED on %s - staying on CPU\n", g_gpu.name);
        g_gpu.state = -1;
        return;
    }
    printf("[gpu] using %s (OpenCL, %llu MB vram, %s memory)\n", g_gpu.name,
           (unsigned long long)(g_gpu.vram >> 20), devs[pick].unified ? "shared" : "dedicated");
}

static void fg_gpu_init(void) { fg_gpu_init_ex(0); }

// upload one tensor's weights to VRAM (silently skipped when full or for an unsupported type)
static void gpu_upload_tensor(tensor_t *t) {
    if (g_gpu.state != 1 || !t || t->gpu) return;
    if (gpu_kernel_for(t->type) < 0 || gpu_nblocks(t->type, (int)t->ne[0]) < 0) {
        g_gpu.n_skip_type++;
        return;
    }
    if (t->nbytes > g_gpu.max_alloc || g_gpu.used + t->nbytes > g_gpu.budget) {
        g_gpu.n_skip_mem++;
        return;
    }
    cl_int err = 0;
    cl_mem m = cl.CreateBuffer(g_gpu.ctx, CL_MEM_READ_ONLY, (size_t)t->nbytes, NULL, &err);
    if (!m || err != CL_SUCCESS) { g_gpu.n_skip_mem++; return; }
    if (cl.EnqueueWriteBuffer(g_gpu.q, m, 1, 0, (size_t)t->nbytes, t->data, 0, NULL, NULL) != CL_SUCCESS) {
        cl.ReleaseMemObject(m);
        g_gpu.n_skip_mem++;
        return;
    }
    t->gpu = m;
    g_gpu.used += t->nbytes;
    g_gpu.n_offloaded++;
}

static int gpu_grow_buf(cl_mem *buf, size_t *cap, size_t need, cl_bitfield flags) {
    if (need <= *cap) return 0;
    if (*buf) cl.ReleaseMemObject(*buf);
    cl_int err = 0;
    *buf = cl.CreateBuffer(g_gpu.ctx, flags, need, NULL, &err);
    if (!*buf || err != CL_SUCCESS) { *cap = 0; return -1; }
    *cap = need;
    return 0;
}

static inline int on_gpu(const tensor_t *t);

// queue y = W·x on the GPU without waiting; x and y are GPU buffers
static int gpu_enqueue_mv(cl_mem w, uint32_t type, uint64_t stride, cl_mem xb, cl_mem yb,
                          int cols, int64_t rows) {
    int ki = gpu_kernel_for(type);
    int nb = gpu_nblocks(type, cols);
    if (ki < 0 || nb < 0) return -1;
    cl_kernel k = g_gpu.k[ki];
    cl_ulong st = stride;
    if (cl.SetKernelArg(k, 0, sizeof(cl_mem), &w) != CL_SUCCESS ||
        cl.SetKernelArg(k, 1, sizeof(cl_ulong), &st) != CL_SUCCESS ||
        cl.SetKernelArg(k, 2, sizeof(cl_mem), &xb) != CL_SUCCESS ||
        cl.SetKernelArg(k, 3, sizeof(cl_mem), &yb) != CL_SUCCESS ||
        cl.SetKernelArg(k, 4, sizeof(int), &nb) != CL_SUCCESS) return -1;
    size_t gws = (size_t)rows * GPU_WGS, lws = GPU_WGS;
    return cl.EnqueueNDRangeKernel(g_gpu.q, k, 1, NULL, &gws, &lws, 0, NULL, NULL) == CL_SUCCESS ? 0 : -1;
}

static int fg_gpu_matvec_raw(cl_mem w, uint32_t type, uint64_t stride,
                             const float *x, float *out, int cols, int64_t rows) {
    if (gpu_kernel_for(type) < 0 || gpu_nblocks(type, cols) < 0) return -1;
    if (gpu_grow_buf(&g_gpu.xbuf, &g_gpu.xcap, (size_t)cols * 4, CL_MEM_READ_ONLY) != 0) return -1;
    if (gpu_grow_buf(&g_gpu.ybuf, &g_gpu.ycap, (size_t)rows * 4, CL_MEM_WRITE_ONLY) != 0) return -1;
    if (cl.EnqueueWriteBuffer(g_gpu.q, g_gpu.xbuf, 0, 0, (size_t)cols * 4, x, 0, NULL, NULL) != CL_SUCCESS) return -1;
    if (gpu_enqueue_mv(w, type, stride, g_gpu.xbuf, g_gpu.ybuf, cols, rows) != 0) return -1;
    if (cl.EnqueueReadBuffer(g_gpu.q, g_gpu.ybuf, 1, 0, (size_t)rows * 4, out, 0, NULL, NULL) != CL_SUCCESS) return -1;
    return 0;
}

static int64_t tensor_rows(const tensor_t *t) {
    int64_t rows = 1;
    for (int i = 1; i < t->n_dims; i++) rows *= (int64_t)t->ne[i];
    return rows;
}

static int gpu_enqueue_tensor(const tensor_t *t, cl_mem xb, cl_mem yb) {
    int cols = (int)t->ne[0];
    return gpu_enqueue_mv((cl_mem)t->gpu, t->type, row_stride(t->type, (uint64_t)cols), xb, yb,
                          cols, tensor_rows(t));
}

static int fg_gpu_matvec(tensor_t *t, const float *x, float *out) {
    return fg_gpu_matvec_raw((cl_mem)t->gpu, t->type, row_stride(t->type, (uint64_t)t->ne[0]),
                             x, out, (int)t->ne[0], tensor_rows(t));
}

// Every GPU call ends with the CPU waiting for the result (~50 us on an MX450 under Windows, about
// as long as a small matvec takes). The two helpers below queue several steps and wait once.

// out[i] = t[i]·x for n (≤ 4) tensors on the GPU that read the same x (Q/K/V, gate/up):
// one upload of x, one wait. -1: nothing was computed (a tensor is not on the GPU, or an error)
static int fg_gpu_matvec_multi(int n, tensor_t *const *t, const float *x, float *const *out) {
    if (n < 2 || n > 4) return -1;
    int cols = -1;
    for (int i = 0; i < n; i++) {
        if (!t[i]) continue;
        if (!on_gpu(t[i]) || (cols >= 0 && (int)t[i]->ne[0] != cols)) return -1;
        cols = (int)t[i]->ne[0];
    }
    if (cols < 0) return -1;
    if (gpu_grow_buf(&g_gpu.xbuf, &g_gpu.xcap, (size_t)cols * 4, CL_MEM_READ_ONLY) != 0) return -1;
    for (int i = 0; i < n; i++)
        if (t[i] && gpu_grow_buf(&g_gpu.b[i], &g_gpu.bcap[i], (size_t)tensor_rows(t[i]) * 4,
                                 CL_MEM_READ_WRITE) != 0) return -1;
    if (cl.EnqueueWriteBuffer(g_gpu.q, g_gpu.xbuf, 0, 0, (size_t)cols * 4, x, 0, NULL, NULL) != CL_SUCCESS)
        goto fail;
    for (int i = 0; i < n; i++) {
        if (!t[i]) continue;
        if (gpu_enqueue_tensor(t[i], g_gpu.xbuf, g_gpu.b[i]) != 0 ||
            cl.EnqueueReadBuffer(g_gpu.q, g_gpu.b[i], 0, 0, (size_t)tensor_rows(t[i]) * 4, out[i],
                                 0, NULL, NULL) != CL_SUCCESS) goto fail;
    }
    return cl.Finish(g_gpu.q) == CL_SUCCESS ? 0 : -1;
fail:
    cl.Finish(g_gpu.q);   // x and out must not be touched by the queue after we return
    return -1;
}

// g = act(g) * u on the GPU (SiLU, or tanh GELU when gelu is set)
static int gpu_enqueue_act(cl_mem g, cl_mem u, int n, int gelu) {
    cl_kernel k = gelu ? g_gpu.k_gelu : g_gpu.k_silu;
    size_t gws = ((size_t)n + 63) / 64 * 64, lws = 64;
    if (cl.SetKernelArg(k, 0, sizeof(cl_mem), &g) != CL_SUCCESS ||
        cl.SetKernelArg(k, 1, sizeof(cl_mem), &u) != CL_SUCCESS ||
        cl.SetKernelArg(k, 2, sizeof(int), &n) != CL_SUCCESS) return -1;
    return cl.EnqueueNDRangeKernel(g_gpu.q, k, 1, NULL, &gws, &lws, 0, NULL, NULL) == CL_SUCCESS ? 0 : -1;
}

// out = rmsnorm(in) * w (out may be in); one work-group of 256
static int gpu_enqueue_rms(cl_mem in, cl_mem w, cl_mem out, int n, float eps) {
    cl_kernel k = g_gpu.k_rms;
    size_t gws = 256, lws = 256;
    if (cl.SetKernelArg(k, 0, sizeof(cl_mem), &in) != CL_SUCCESS ||
        cl.SetKernelArg(k, 1, sizeof(cl_mem), &w) != CL_SUCCESS ||
        cl.SetKernelArg(k, 2, sizeof(cl_mem), &out) != CL_SUCCESS ||
        cl.SetKernelArg(k, 3, sizeof(int), &n) != CL_SUCCESS ||
        cl.SetKernelArg(k, 4, sizeof(float), &eps) != CL_SUCCESS) return -1;
    return cl.EnqueueNDRangeKernel(g_gpu.q, k, 1, NULL, &gws, &lws, 0, NULL, NULL) == CL_SUCCESS ? 0 : -1;
}

// out = a + b (out may be a or b)
static int gpu_enqueue_add(cl_mem out, cl_mem a, cl_mem b, int n) {
    cl_kernel k = g_gpu.k_add;
    size_t gws = ((size_t)n + 63) / 64 * 64, lws = 64;
    if (cl.SetKernelArg(k, 0, sizeof(cl_mem), &out) != CL_SUCCESS ||
        cl.SetKernelArg(k, 1, sizeof(cl_mem), &a) != CL_SUCCESS ||
        cl.SetKernelArg(k, 2, sizeof(cl_mem), &b) != CL_SUCCESS ||
        cl.SetKernelArg(k, 3, sizeof(int), &n) != CL_SUCCESS) return -1;
    return cl.EnqueueNDRangeKernel(g_gpu.q, k, 1, NULL, &gws, &lws, 0, NULL, NULL) == CL_SUCCESS ? 0 : -1;
}

// a float array (a norm weight) on the GPU, uploaded on first use. The cache is keyed by address,
// length and a hash of the values, so a freed and reused address cannot return old weights
static cl_mem gpu_const(const float *p, int n) {
    if (!p || n <= 0) return NULL;
    uint64_t h = 1469598103934665603ULL;
    const uint8_t *b = (const uint8_t *)p;
    int i8 = 0;
    for (; i8 + 2 <= n; i8 += 2) { uint64_t v; memcpy(&v, b + (size_t)i8 * 4, 8); h = (h ^ v) * 1099511628211ULL; h ^= h >> 32; }
    if (i8 < n) { uint32_t v; memcpy(&v, b + (size_t)i8 * 4, 4); h = (h ^ v) * 1099511628211ULL; }
    for (int i = 0; i < g_gpu.ncw; i++)
        if (g_gpu.cw[i].p == p && g_gpu.cw[i].n == n && g_gpu.cw[i].h == h) return g_gpu.cw[i].m;
    int slot = g_gpu.ncw;
    for (int i = 0; i < g_gpu.ncw; i++)
        if (g_gpu.cw[i].p == p) { cl.ReleaseMemObject(g_gpu.cw[i].m); slot = i; break; }
    if (slot >= (int)(sizeof(g_gpu.cw) / sizeof(g_gpu.cw[0]))) return NULL;
    cl_int err = 0;
    cl_mem m = cl.CreateBuffer(g_gpu.ctx, CL_MEM_READ_ONLY, (size_t)n * 4, NULL, &err);
    if (!m || err != CL_SUCCESS) { if (slot < g_gpu.ncw) g_gpu.cw[slot] = g_gpu.cw[--g_gpu.ncw]; return NULL; }
    if (cl.EnqueueWriteBuffer(g_gpu.q, m, 1, 0, (size_t)n * 4, p, 0, NULL, NULL) != CL_SUCCESS) {
        cl.ReleaseMemObject(m);
        if (slot < g_gpu.ncw) g_gpu.cw[slot] = g_gpu.cw[--g_gpu.ncw];
        return NULL;
    }
    g_gpu.cw[slot].p = p; g_gpu.cw[slot].n = n; g_gpu.cw[slot].h = h; g_gpu.cw[slot].m = m;
    if (slot == g_gpu.ncw) g_gpu.ncw++;
    return m;
}

// out = down·(act(gate·x) * (up·x)) with all three on the GPU: the ff_dim-wide middle never leaves
// the GPU. act: SiLU, or tanh GELU when gelu is set. -1: nothing was computed
static int fg_gpu_ffn(tensor_t *gate, tensor_t *up, tensor_t *down, const float *x, float *out, int gelu) {
    if (!gate || !up || !down || !on_gpu(gate) || !on_gpu(up) || !on_gpu(down)) return -1;
    int cols = (int)gate->ne[0];
    int ff = (int)tensor_rows(gate);
    if ((int)up->ne[0] != cols || tensor_rows(up) != ff || (int)down->ne[0] != ff) return -1;
    int64_t rows = tensor_rows(down);
    if (gpu_grow_buf(&g_gpu.xbuf, &g_gpu.xcap, (size_t)cols * 4, CL_MEM_READ_ONLY) != 0 ||
        gpu_grow_buf(&g_gpu.b[0], &g_gpu.bcap[0], (size_t)ff * 4, CL_MEM_READ_WRITE) != 0 ||
        gpu_grow_buf(&g_gpu.b[1], &g_gpu.bcap[1], (size_t)ff * 4, CL_MEM_READ_WRITE) != 0 ||
        gpu_grow_buf(&g_gpu.b[2], &g_gpu.bcap[2], (size_t)rows * 4, CL_MEM_READ_WRITE) != 0) return -1;
    if (cl.EnqueueWriteBuffer(g_gpu.q, g_gpu.xbuf, 0, 0, (size_t)cols * 4, x, 0, NULL, NULL) != CL_SUCCESS ||
        gpu_enqueue_tensor(gate, g_gpu.xbuf, g_gpu.b[0]) != 0 ||
        gpu_enqueue_tensor(up, g_gpu.xbuf, g_gpu.b[1]) != 0 ||
        gpu_enqueue_act(g_gpu.b[0], g_gpu.b[1], ff, gelu) != 0 ||
        gpu_enqueue_tensor(down, g_gpu.b[0], g_gpu.b[2]) != 0 ||
        cl.EnqueueReadBuffer(g_gpu.q, g_gpu.b[2], 1, 0, (size_t)rows * 4, out, 0, NULL, NULL) != CL_SUCCESS) {
        cl.Finish(g_gpu.q);
        return -1;
    }
    return 0;
}

// "Intel(R) Core(TM) i5-1135G7 @ 2.40GHz (8 threads)"
static void print_cpu(const char *prefix) {
    char name[49] = "CPU";
#if defined(__x86_64__) || defined(__i386__)
    unsigned r[12];
    if (__get_cpuid_max(0x80000000u, NULL) >= 0x80000004u) {
        for (unsigned i = 0; i < 3; i++)
            __get_cpuid(0x80000002u + i, &r[i * 4], &r[i * 4 + 1], &r[i * 4 + 2], &r[i * 4 + 3]);
        memcpy(name, r, 48);
        name[48] = 0;
    }
#endif
    const char *p = name;
    while (*p == ' ') p++;
    size_t len = strlen(p);
    while (len && p[len - 1] == ' ') len--;
    printf("%s%.*s (%d threads)\n", prefix, (int)len, p, omp_get_max_threads());
}

// console probe: fastgguf-console gpu — returns 0 if the GPU is actually ready
static int cmd_gpuinfo(void) {
    print_cpu("[cpu] ");
    fg_gpu_init_ex(1);
    if (g_gpu.state == 1) { printf("[gpu] READY: %s\n", g_gpu.name); return 0; }
    printf("[gpu] no usable GPU - CPU only\n");
    return 1;
}

// =========================================================================
// Multi-threaded MatVec — out[r] = dot(W[r], x)
// =========================================================================

static float **g_scratch;      // [thread][max_cols] for dequantizing K-quants
static q8_blk_t *g_xq8;        // shared buffer for the quantized x (32-element blocks)
static q8k_blk_t *g_xq8k;      // the same x as 256-element blocks, for K-quants
// prompt batches: up to FG_BATCH tokens go through each layer together, so every weight row is
// read from memory once per batch instead of once per token
#define FG_BATCH 64
static q8_blk_t *g_bxq8;       // [FG_BATCH][max_cols/32 + 1]
static q8k_blk_t *g_bxq8k;     // [FG_BATCH][max_cols/256 + 1]
static int g_max_cols;

static void matvec_init_scratch(int max_cols) {
    if (max_cols <= g_max_cols) return;  // grow only — several models of different sizes may be loaded
    int nt = omp_get_max_threads();
    if (g_scratch) {
        for (int i = 0; i < nt; i++) free(g_scratch[i]);
        free(g_scratch);
        free(g_xq8);
        free(g_xq8k);
        free(g_bxq8);
        free(g_bxq8k);
    }
    g_max_cols = max_cols;
    g_scratch = (float **)malloc(nt * sizeof(float *));
    for (int i = 0; i < nt; i++) g_scratch[i] = (float *)malloc((size_t)max_cols * sizeof(float));
    g_xq8 = (q8_blk_t *)malloc(((size_t)max_cols / 32 + 1) * sizeof(q8_blk_t));
    g_xq8k = (q8k_blk_t *)malloc(((size_t)max_cols / 256 + 1) * sizeof(q8k_blk_t));
    g_bxq8 = (q8_blk_t *)malloc((size_t)FG_BATCH * ((size_t)max_cols / 32 + 1) * sizeof(q8_blk_t));
    g_bxq8k = (q8k_blk_t *)malloc((size_t)FG_BATCH * ((size_t)max_cols / 256 + 1) * sizeof(q8k_blk_t));
}

// how x must be prepared for this weight type: ACT_Q8K (256-element blocks, K-quants),
// ACT_Q8 (32-element blocks) or ACT_F32 (no integer kernel: generic float path)
enum { ACT_F32 = 0, ACT_Q8 = 1, ACT_Q8K = 2 };
static int type_uses_q8(uint32_t type, int cols) {
    if ((type == T_Q4_K || type == T_Q5_K || type == T_Q6_K) && cols % 256 == 0) return ACT_Q8K;
    if ((type == T_Q4_0 || type == T_Q8_0 || type == T_IQ4_NL || type == T_Q4_1 ||
         type == T_Q5_0 || type == T_Q5_1) && cols % 32 == 0) return ACT_Q8;
    if ((type == T_Q2_K || type == T_Q3_K || type == T_IQ4_XS) && cols % 256 == 0) return ACT_Q8;
    return ACT_F32;
}

// quantize x for the given kind into the matching buffer
static void quantize_act(int kind, const float *x, q8_blk_t *xq, q8k_blk_t *xk, int n) {
    if (kind == ACT_Q8) quantize_q8(x, xq, n);
    else if (kind == ACT_Q8K) quantize_q8k(x, xk, n);
}

// one row: dot(W[r], x) — kind (ACT_*) says which pre-quantized copy of x to use: xq or xk
// unsupported type: returns 0 and sets *fail
static inline float dot_row(uint32_t type, int kind, const uint8_t *rb, const q8_blk_t *xq,
                            const q8k_blk_t *xk, const float *x, int cols, int *fail) {
    int nb32 = cols / 32, nb256 = cols / 256;
    if (kind == ACT_Q8K) {
        switch (type) {
        case T_Q4_K: return dot_q4_K_q8k(rb, xk, nb256);
        case T_Q5_K: return dot_q5_K_q8k(rb, xk, nb256);
        case T_Q6_K: return dot_q6_K_q8k(rb, xk, nb256);
        default: break;
        }
    }
    switch (kind == ACT_Q8 ? type : 0xFFFF) {
    case T_Q4_0: return dot_q4_0_q8(rb, xq, nb32);
    case T_Q8_0: return dot_q8_0_q8(rb, xq, nb32);
    case T_Q4_1: return dot_q4_1_q8(rb, xq, nb32);
    case T_Q5_0: return dot_q5_0_q8(rb, xq, nb32);
    case T_Q5_1: return dot_q5_1_q8(rb, xq, nb32);
    case T_Q2_K: return dot_q2_K_q8(rb, xq, nb256);
    case T_Q3_K: return dot_q3_K_q8(rb, xq, nb256);
    case T_IQ4_NL: return dot_iq4_nl_q8(rb, xq, nb32);
    case T_IQ4_XS: return dot_iq4_xs_q8(rb, xq, nb256);
    default: break;
    }
    switch (type) {
    case T_F32:  return dot_f32v((const float *)rb, x, cols);
    case T_F16:  return dot_f16_row(rb, x, cols);
    case T_BF16: {
        float s = 0.0f;
        for (int i = 0; i < cols; i++) s += bf16_to_float(rd_u16(rb + i * 2)) * x[i];
        return s;
    }
    default: {
        float *scr = g_scratch[fg_thread_num()];
        if (dequantize_row(type, rb, scr, cols) != 0) { *fail = 1; return 0.0f; }
        return dot_f32v(scr, x, cols);
    }
    }
}

// software prefetch of the bytes PF_DIST ahead of a row that is about to be read. Each thread
// walks its rows in order, but with compute between the loads the hardware prefetcher alone
// leaves one core at ~5 GB/s; asking early more than doubles that (prefetches never fault, so
// running past the end of the weights is harmless)
#ifndef PF_DIST
#define PF_DIST 2048
#endif
static inline void prefetch_ahead(const uint8_t *row, uint64_t n) {
#if defined(__GNUC__)
    for (uint64_t c = 0; c < n; c += 64) __builtin_prefetch(row + PF_DIST + c, 0, 3);
#else
    (void)row; (void)n;
#endif
}

// =========================================================================
// Q4_K weights re-arranged for single-token generation (8 rows side by side), the idea behind
// llama.cpp's "repack" CPU buffers. In the file each row is stored on its own, so a row's dot
// product ends in a horizontal sum and every 32-value sub-block needs its scale broadcast. Here 8
// rows are interleaved 4 bytes at a time: one 32-byte load holds 4 weights of each of the 8 rows,
// one broadcast of 4 activation bytes multiplies all 8 rows, and each vector lane is one row from
// start to finish. The scales and mins are stored unpacked, [sub-block][row], so they also apply
// to all 8 rows at once. Done at load time (FASTGGUF_REPACK=0 turns it off); the file data stays
// mapped, so every other code path still reads the original layout.
// =========================================================================

#if defined(__AVX2__)
static inline __m256i dp_u8s8_x8(__m256i acc, __m256i a, __m256i b) {   // a ≤ 15 here
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
    return _mm256_dpbusd_epi32(acc, a, b);
#elif defined(__AVXVNNI__)
    return _mm256_dpbusd_avx_epi32(acc, a, b);
#else
    return _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(a, b), _mm256_set1_epi16(1)));
#endif
}
#endif

typedef struct {
    uint16_t d[8], dmin[8];          // fp16, one per row
    uint8_t sc[8][8];                // [sub-block][row]   6-bit scales
    uint8_t mn[4][8][2];             // [sub-block pair][row][2]   6-bit mins
    uint8_t qs[4][8][8][4];          // [pair j][step s][row][i]: low nibble = value 4s+i of sub-block
                                     // 2j, high nibble = value 4s+i of sub-block 2j+1 (the file's byte)
} q4kx8_t;                           // 8 rows × 256 values = 1184 bytes (8 × 148)

static void repack_q4K_group(const uint8_t *src, uint64_t stride, int nb, q4kx8_t *dst) {
    for (int b = 0; b < nb; b++)
        for (int r = 0; r < 8; r++) {
            const uint8_t *p = src + (uint64_t)r * stride + (uint64_t)b * 144;
            uint8_t sm[16];
            dst[b].d[r] = rd_u16(p);
            dst[b].dmin[r] = rd_u16(p + 2);
            unpack_scales_k4(p + 4, sm);
            for (int j = 0; j < 8; j++) dst[b].sc[j][r] = sm[j];
            for (int q = 0; q < 4; q++) { dst[b].mn[q][r][0] = sm[8 + 2 * q]; dst[b].mn[q][r][1] = sm[9 + 2 * q]; }
            for (int j = 0; j < 4; j++)
                for (int s = 0; s < 8; s++) memcpy(dst[b].qs[j][s][r], p + 16 + 32 * j + 4 * s, 4);
        }
}

// one row of a repacked tensor in the file's natural order, unpacked like unpack_row_q4_K (prompt GEMM)
static void unpack_row_q4Kx8(const q4kx8_t *grp, int k, int nb, uint8_t *q, float *wsc, float *wmn) {
    for (int b = 0; b < nb; b++) {
        const q4kx8_t *B = grp + b;
        float d = FP16(B->d[k]), dm = FP16(B->dmin[k]);
        for (int j = 0; j < 8; j++) wsc[8 * b + j] = d * B->sc[j][k];
        for (int p = 0; p < 4; p++) { wmn[8 * b + 2 * p] = dm * B->mn[p][k][0]; wmn[8 * b + 2 * p + 1] = dm * B->mn[p][k][1]; }
#if defined(__AVX2__)
        const __m256i m4 = _mm256_set1_epi8(0x0F);
        for (int j = 0; j < 4; j++) {            // the row's 8 pieces = the file's 32 bytes of pair j
            int32_t w[8];
            for (int s = 0; s < 8; s++) memcpy(&w[s], B->qs[j][s][k], 4);
            __m256i t = _mm256_loadu_si256((const __m256i *)w);
            _mm256_storeu_si256((__m256i *)(q + 256 * b + 64 * j), _mm256_and_si256(t, m4));
            _mm256_storeu_si256((__m256i *)(q + 256 * b + 64 * j + 32), _mm256_and_si256(_mm256_srli_epi16(t, 4), m4));
        }
#else
        for (int j = 0; j < 4; j++)
            for (int s = 0; s < 8; s++)
                for (int i = 0; i < 4; i++) {
                    uint8_t v = B->qs[j][s][k][i];
                    q[256 * b + 64 * j + 4 * s + i] = v & 0x0F;
                    q[256 * b + 64 * j + 32 + 4 * s + i] = v >> 4;
                }
#endif
    }
}

// activation sums per 32 values, two per int32 (low/high 16 bits) for the min term: bsp[4b + p] =
// (Σy of sub-block 2p, Σy of sub-block 2p+1) — at most 32·127 each, so they fit in int16
static void q4kx8_bsums(const q8k_blk_t *y, int nb, int32_t *bsp) {
    for (int b = 0; b < nb; b++)
        for (int p = 0; p < 4; p++) {
            int s0 = y[b].bsums[4 * p] + y[b].bsums[4 * p + 1], s1 = y[b].bsums[4 * p + 2] + y[b].bsums[4 * p + 3];
            bsp[4 * b + p] = (int32_t)(((uint32_t)(uint16_t)s1 << 16) | (uint16_t)s0);
        }
}

// out[0..7] = dot(row r, y) for the 8 rows of one group
static void dot_q4Kx8(const q4kx8_t *B, const q8k_blk_t *y, const int32_t *bsp, int nb, float *out) {
#if defined(__AVX2__)
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    __m256 acc = _mm256_setzero_ps(), macc = _mm256_setzero_ps();
    for (int b = 0; b < nb; b++, B++) {
        for (int c = 0; c < (int)sizeof(q4kx8_t); c += 64) __builtin_prefetch((const uint8_t *)B + PF_DIST + c, 0, 3);
        const int8_t *q8 = y[b].qs;
        __m256i ia[8];
        for (int k = 0; k < 8; k++) ia[k] = _mm256_setzero_si256();
        for (int s = 0; s < 8; s++)
            for (int j = 0; j < 4; j++) {     // 8 independent chains: sub-blocks 2j (low) and 2j+1 (high)
                __m256i v = _mm256_loadu_si256((const __m256i *)B->qs[j][s]);
                int32_t a0, a1;
                memcpy(&a0, q8 + 64 * j + 4 * s, 4);
                memcpy(&a1, q8 + 64 * j + 32 + 4 * s, 4);
                ia[2 * j] = dp_u8s8_x8(ia[2 * j], _mm256_and_si256(v, m4), _mm256_set1_epi32(a0));
                ia[2 * j + 1] = dp_u8s8_x8(ia[2 * j + 1], _mm256_and_si256(_mm256_srli_epi16(v, 4), m4), _mm256_set1_epi32(a1));
            }
        __m256i sumi = _mm256_setzero_si256(), mi = _mm256_setzero_si256();
        for (int k = 0; k < 8; k++)
            sumi = _mm256_add_epi32(sumi, _mm256_mullo_epi32(ia[k], _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)B->sc[k]))));
        for (int p = 0; p < 4; p++)
            mi = _mm256_add_epi32(mi, _mm256_madd_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)B->mn[p])),
                                                        _mm256_set1_epi32(bsp[4 * b + p])));
        __m256 yd = _mm256_set1_ps(y[b].d);
#if defined(__F16C__)
        __m256 d = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)B->d));
        __m256 dm = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)B->dmin));
#else
        float df[8], dmf[8];
        for (int r = 0; r < 8; r++) { df[r] = FP16(B->d[r]); dmf[r] = FP16(B->dmin[r]); }
        __m256 d = _mm256_loadu_ps(df), dm = _mm256_loadu_ps(dmf);
#endif
        acc = _mm256_fmadd_ps(_mm256_mul_ps(d, yd), _mm256_cvtepi32_ps(sumi), acc);
        macc = _mm256_fmadd_ps(_mm256_mul_ps(dm, yd), _mm256_cvtepi32_ps(mi), macc);
    }
    _mm256_storeu_ps(out, _mm256_sub_ps(acc, macc));
#elif defined(FG_AVX1)
    // 128 bits = 4 rows, so rows 0-3 and 4-7 run side by side. The maddubs results are summed in
    // 16 bits over the 8 steps of a sub-block (|sum| ≤ 8·2·15·127 = 30480) and widened once, by a
    // madd with the row's scale in both words of its pair
    const __m128i m4 = _mm_set1_epi8(0x0F), z = _mm_setzero_si128();
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < nb; b++, B++) {
        for (int c = 0; c < (int)sizeof(q4kx8_t); c += 64) __builtin_prefetch((const uint8_t *)B + PF_DIST + c, 0, 3);
        const int8_t *q8 = y[b].qs;
        __m128i s0 = z, s1 = z;                       // int32 sums, rows 0-3 / 4-7
        for (int j = 0; j < 4; j++) {
            __m128i l0 = z, l1 = z, h0 = z, h1 = z;   // int16: sub-block 2j (low) / 2j+1 (high)
            for (int s = 0; s < 8; s++) {
                const __m128i *v = (const __m128i *)B->qs[j][s];
                __m128i v0 = _mm_loadu_si128(v), v1 = _mm_loadu_si128(v + 1);
                __m128i a0 = bcast4(q8 + 64 * j + 4 * s), a1 = bcast4(q8 + 64 * j + 32 + 4 * s);
                l0 = _mm_add_epi16(l0, _mm_maddubs_epi16(_mm_and_si128(v0, m4), a0));
                l1 = _mm_add_epi16(l1, _mm_maddubs_epi16(_mm_and_si128(v1, m4), a0));
                h0 = _mm_add_epi16(h0, _mm_maddubs_epi16(_mm_and_si128(_mm_srli_epi16(v0, 4), m4), a1));
                h1 = _mm_add_epi16(h1, _mm_maddubs_epi16(_mm_and_si128(_mm_srli_epi16(v1, 4), m4), a1));
            }
            __m128i scl = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)B->sc[2 * j]));
            __m128i sch = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)B->sc[2 * j + 1]));
            s0 = _mm_add_epi32(s0, _mm_add_epi32(_mm_madd_epi16(l0, _mm_unpacklo_epi16(scl, scl)),
                                                 _mm_madd_epi16(h0, _mm_unpacklo_epi16(sch, sch))));
            s1 = _mm_add_epi32(s1, _mm_add_epi32(_mm_madd_epi16(l1, _mm_unpackhi_epi16(scl, scl)),
                                                 _mm_madd_epi16(h1, _mm_unpackhi_epi16(sch, sch))));
        }
        __m128i m0 = z, m1 = z;
        for (int p = 0; p < 4; p++) {
            __m128i bs = _mm_set1_epi32(bsp[4 * b + p]);
            m0 = _mm_add_epi32(m0, _mm_madd_epi16(_mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)B->mn[p][0])), bs));
            m1 = _mm_add_epi32(m1, _mm_madd_epi16(_mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)B->mn[p][4])), bs));
        }
        __m256 yd = _mm256_set1_ps(y[b].d);
        __m256 d  = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)B->d));
        __m256 dm = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)B->dmin));
        __m256 fs = _mm256_cvtepi32_ps(_mm256_insertf128_si256(_mm256_castsi128_si256(s0), s1, 1));
        __m256 fm = _mm256_cvtepi32_ps(_mm256_insertf128_si256(_mm256_castsi128_si256(m0), m1, 1));
        // per row exactly the plain-C expression: acc += d·yd·sumi - dmin·yd·mi
        acc = _mm256_add_ps(acc, _mm256_sub_ps(_mm256_mul_ps(_mm256_mul_ps(d, yd), fs),
                                               _mm256_mul_ps(_mm256_mul_ps(dm, yd), fm)));
    }
    _mm256_storeu_ps(out, acc);
#else
    float acc[8] = {0};
    for (int b = 0; b < nb; b++, B++)
        for (int r = 0; r < 8; r++) {
            int sumi = 0, mi = 0;
            for (int j = 0; j < 4; j++) {
                int lo = 0, hi = 0;
                for (int s = 0; s < 8; s++)
                    for (int i = 0; i < 4; i++) {
                        uint8_t v = B->qs[j][s][r][i];
                        lo += (v & 0x0F) * y[b].qs[64 * j + 4 * s + i];
                        hi += (v >> 4) * y[b].qs[64 * j + 32 + 4 * s + i];
                    }
                sumi += lo * B->sc[2 * j][r] + hi * B->sc[2 * j + 1][r];
            }
            for (int p = 0; p < 4; p++)
                mi += B->mn[p][r][0] * (int16_t)(bsp[4 * b + p] & 0xFFFF) + B->mn[p][r][1] * (int16_t)((uint32_t)bsp[4 * b + p] >> 16);
            acc[r] += FP16(B->d[r]) * y[b].d * (float)sumi - FP16(B->dmin[r]) * y[b].d * (float)mi;
        }
    memcpy(out, acc, sizeof(acc));
#endif
}

// Q4_0 the same way: per 32-value block, the 8 rows' scales, then 4 steps of 4 bytes per row (each
// byte as in the file: low nibble = value 4s+i, high nibble = value 16+4s+i). 144 bytes for 8 rows,
// the same as the file, so generation reads no extra bytes
typedef struct {
    uint16_t d[8];                   // fp16, one per row
    uint8_t qs[4][8][4];             // [step s][row][i]
} q40x8_t;

static void repack_q40_group(const uint8_t *src, uint64_t stride, int nb, q40x8_t *dst) {
    for (int b = 0; b < nb; b++)
        for (int r = 0; r < 8; r++) {
            const uint8_t *p = src + (uint64_t)r * stride + (uint64_t)b * 18;
            dst[b].d[r] = rd_u16(p);
            for (int s = 0; s < 4; s++) memcpy(dst[b].qs[s][r], p + 2 + 4 * s, 4);
        }
}

// one row in natural order for the prompt GEMM, like unpack_row_q32 does for Q4_0
static void unpack_row_q40x8(const q40x8_t *grp, int k, int nb, uint8_t *q, float *wsc, float *wmn) {
    for (int b = 0; b < nb; b++) {
        float d = FP16(grp[b].d[k]);
        wsc[b] = d; wmn[b] = 8.0f * d;
#if defined(__AVX2__)
        // the row's 4-byte pieces put back together are the file's 16 bytes for this block
        int32_t w[4];
        for (int s = 0; s < 4; s++) memcpy(&w[s], grp[b].qs[s][k], 4);
        __m128i t = _mm_loadu_si128((const __m128i *)w);
        const __m128i m4 = _mm_set1_epi8(0x0F);
        _mm_storeu_si128((__m128i *)(q + 32 * b), _mm_and_si128(t, m4));
        _mm_storeu_si128((__m128i *)(q + 32 * b + 16), _mm_and_si128(_mm_srli_epi16(t, 4), m4));
#else
        for (int s = 0; s < 4; s++)
            for (int i = 0; i < 4; i++) {
                uint8_t v = grp[b].qs[s][k][i];
                q[32 * b + 4 * s + i] = v & 0x0F;
                q[32 * b + 16 + 4 * s + i] = v >> 4;
            }
#endif
    }
}

// out[0..7] = dot(row r, y) for one group; the -8 offset is 8·Σy, the same for all 8 rows
static void dot_q40x8(const q40x8_t *B, const q8_blk_t *y, int nb, float *out) {
#if defined(__AVX2__)
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < nb; b++, B++) {
        __builtin_prefetch((const uint8_t *)B + PF_DIST, 0, 3);
        __builtin_prefetch((const uint8_t *)B + PF_DIST + 64, 0, 3);
        __builtin_prefetch((const uint8_t *)B + PF_DIST + 128, 0, 3);
        __m256i ia[4];
        for (int s = 0; s < 4; s++) {    // 4 short independent chains
            __m256i v = _mm256_loadu_si256((const __m256i *)B->qs[s]);
            int32_t a0, a1;
            memcpy(&a0, y[b].qs + 4 * s, 4);
            memcpy(&a1, y[b].qs + 16 + 4 * s, 4);
            ia[s] = dp_u8s8_x8(dp_u8s8_x8(_mm256_setzero_si256(), _mm256_and_si256(v, m4), _mm256_set1_epi32(a0)),
                               _mm256_and_si256(_mm256_srli_epi16(v, 4), m4), _mm256_set1_epi32(a1));
        }
        __m256i isum = _mm256_add_epi32(_mm256_add_epi32(ia[0], ia[1]), _mm256_add_epi32(ia[2], ia[3]));
        isum = _mm256_sub_epi32(isum, _mm256_set1_epi32(8 * (y[b].s16[0] + y[b].s16[1])));
#if defined(__F16C__)
        __m256 d = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)B->d));
#else
        float df[8];
        for (int r = 0; r < 8; r++) df[r] = FP16(B->d[r]);
        __m256 d = _mm256_loadu_ps(df);
#endif
        acc = _mm256_fmadd_ps(_mm256_mul_ps(d, _mm256_set1_ps(y[b].d)), _mm256_cvtepi32_ps(isum), acc);
    }
    _mm256_storeu_ps(out, acc);
#elif defined(FG_AVX1)
    // rows 0-3 / 4-7 in two 128-bit halves, maddubs sums kept in 16 bits (≤ 4·2·2·15·127 = 30480)
    const __m128i m4 = _mm_set1_epi8(0x0F), one16 = _mm_set1_epi16(1), z = _mm_setzero_si128();
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < nb; b++, B++) {
        __builtin_prefetch((const uint8_t *)B + PF_DIST, 0, 3);
        __builtin_prefetch((const uint8_t *)B + PF_DIST + 64, 0, 3);
        __builtin_prefetch((const uint8_t *)B + PF_DIST + 128, 0, 3);
        __m128i t0 = z, t1 = z;
        for (int s = 0; s < 4; s++) {
            const __m128i *v = (const __m128i *)B->qs[s];
            __m128i v0 = _mm_loadu_si128(v), v1 = _mm_loadu_si128(v + 1);
            __m128i a0 = bcast4(y[b].qs + 4 * s), a1 = bcast4(y[b].qs + 16 + 4 * s);
            t0 = _mm_add_epi16(t0, _mm_add_epi16(_mm_maddubs_epi16(_mm_and_si128(v0, m4), a0),
                                                 _mm_maddubs_epi16(_mm_and_si128(_mm_srli_epi16(v0, 4), m4), a1)));
            t1 = _mm_add_epi16(t1, _mm_add_epi16(_mm_maddubs_epi16(_mm_and_si128(v1, m4), a0),
                                                 _mm_maddubs_epi16(_mm_and_si128(_mm_srli_epi16(v1, 4), m4), a1)));
        }
        __m128i corr = _mm_set1_epi32(8 * (y[b].s16[0] + y[b].s16[1]));
        __m128i i0 = _mm_sub_epi32(_mm_madd_epi16(t0, one16), corr);
        __m128i i1 = _mm_sub_epi32(_mm_madd_epi16(t1, one16), corr);
        __m256 d = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)B->d));
        __m256 fi = _mm256_cvtepi32_ps(_mm256_insertf128_si256(_mm256_castsi128_si256(i0), i1, 1));
        acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_mul_ps(d, _mm256_set1_ps(y[b].d)), fi));
    }
    _mm256_storeu_ps(out, acc);
#else
    float acc[8] = {0};
    for (int b = 0; b < nb; b++, B++)
        for (int r = 0; r < 8; r++) {
            int si = 0;
            for (int s = 0; s < 4; s++)
                for (int i = 0; i < 4; i++) {
                    uint8_t v = B->qs[s][r][i];
                    si += ((v & 0x0F) - 8) * y[b].qs[4 * s + i] + ((v >> 4) - 8) * y[b].qs[16 + 4 * s + i];
                }
            acc[r] += FP16(B->d[r]) * y[b].d * (float)si;
        }
    memcpy(out, acc, sizeof(acc));
#endif
}

// memory for repacked weights: 2 MB aligned with huge pages where the OS offers them
static void *alloc_weights(size_t n) {
#ifdef _WIN32
    return _aligned_malloc(n, 64);
#else
    void *p = NULL;
    size_t A = (size_t)2 << 20;
    if (posix_memalign(&p, A, (n + A - 1) & ~(A - 1)) != 0) return NULL;
#if defined(MADV_HUGEPAGE)
    madvise(p, (n + A - 1) & ~(A - 1), MADV_HUGEPAGE);
#endif
    return p;
#endif
}

static void free_weights(const void *p) {
#ifdef _WIN32
    _aligned_free((void *)p);
#else
    free((void *)p);
#endif
}

// is this tensor multiplied on the GPU right now? (not while the auto speed test times the CPU)
static inline int on_gpu(const tensor_t *t) {
    return t->gpu && g_gpu.state == 1 && !g_gpu.paused;
}

// repack one tensor if it qualifies (Q4_K or Q4_0 matrix on the CPU, rows a multiple of 8); returns
// the bytes used. A tensor on the GPU is not multiplied on the CPU, except while the auto speed test
// times the CPU (include_gpu): then it needs the CPU layout too, and the loser's copy is freed
static uint64_t repack_tensor(tensor_t *t, int include_gpu) {
    if (!t || t->rp || (t->gpu && !include_gpu) || t->n_dims != 2 || t->ne[1] % 8) return 0;
    int q4k = t->type == T_Q4_K && t->ne[0] % 256 == 0, q40 = t->type == T_Q4_0 && t->ne[0] % 32 == 0;
    if (!q4k && !q40) return 0;
    int nb = (int)(t->ne[0] / (q4k ? 256 : 32));
    size_t gbytes = (size_t)nb * (q4k ? sizeof(q4kx8_t) : sizeof(q40x8_t));
    int64_t ng = (int64_t)t->ne[1] / 8;
    uint64_t stride = row_stride(t->type, t->ne[0]), bytes = (uint64_t)ng * gbytes;
    uint8_t *dst = (uint8_t *)alloc_weights(bytes);
    if (!dst) return 0;
    #pragma omp parallel for schedule(static)
    for (int64_t g = 0; g < ng; g++) {
        if (q4k) repack_q4K_group(t->data + (uint64_t)g * 8 * stride, stride, nb, (q4kx8_t *)(dst + (size_t)g * gbytes));
        else     repack_q40_group(t->data + (uint64_t)g * 8 * stride, stride, nb, (q40x8_t *)(dst + (size_t)g * gbytes));
    }
    t->rp = (const uint8_t *)dst;
#if !defined(_WIN32) && defined(MADV_DONTNEED)
    // the file pages of this tensor are not read on the hot paths any more: drop them from this
    // process (they stay in the page cache, and are read back from there if ever needed)
    uintptr_t pg = 4096, a0 = ((uintptr_t)t->data + pg - 1) & ~(pg - 1), a1 = ((uintptr_t)t->data + t->nbytes) & ~(pg - 1);
    if (a1 > a0) madvise((void *)a0, a1 - a0, MADV_DONTNEED);
#endif
    return bytes;
}

// activation sums for the min term, in a buffer reused across calls (matvec runs on one thread)
static const int32_t *q4kx8_bsums_buf(const q8k_blk_t *xk, int nb) {
    static int32_t *bsp;
    static int bsp_n;
    if (nb * 4 > bsp_n) { free(bsp); bsp = (int32_t *)malloc((size_t)nb * 4 * sizeof(int32_t)); bsp_n = nb * 4; }
    q4kx8_bsums(xk, nb, bsp);
    return bsp;
}

// activations for a repacked tensor: Q8_K (+ the min-term sums) for Q4_K, Q8 for Q4_0
static const int32_t *rp_quantize(const tensor_t *t, const float *x) {
    int cols = (int)t->ne[0];
    if (t->type == T_Q4_K) { quantize_q8k(x, g_xq8k, cols); return q4kx8_bsums_buf(g_xq8k, cols / 256); }
    quantize_q8(x, g_xq8, cols);
    return NULL;
}

// the 8 rows of group g of a repacked tensor
static inline void rp_dot_group(const tensor_t *t, int64_t g, const int32_t *bsp, float *out) {
    if (t->type == T_Q4_K) {
        int nb = (int)(t->ne[0] / 256);
        dot_q4Kx8((const q4kx8_t *)t->rp + (size_t)g * nb, g_xq8k, bsp, nb, out);
    } else {
        int nb = (int)(t->ne[0] / 32);
        dot_q40x8((const q40x8_t *)t->rp + (size_t)g * nb, g_xq8, nb, out);
    }
}

// n repacked tensors that read the same (already quantized) x, as one loop over their row groups
typedef struct { tensor_t *const *t; float *const *out; const int32_t *bsp; const int64_t *first; } rp_loop_t;
static void rp_loop(void *ctx, int64_t g0, int64_t g1) {
    const rp_loop_t *c = (const rp_loop_t *)ctx;
    int i = 0;
    for (int64_t gg = g0; gg < g1; gg++) {
        while (gg >= c->first[i + 1]) i++;
        rp_dot_group(c->t[i], gg - c->first[i], c->bsp, c->out[i] + 8 * (gg - c->first[i]));
    }
}

// y = W·x for a repacked tensor
static void matvec_rp(tensor_t *t, const float *x, float *out) {
    int64_t first[2] = { 0, (int64_t)t->ne[1] / 8 };
    rp_loop_t c = { &t, &out, rp_quantize(t, x), first };
    FG_PAR_FOR(first[1], 4, (guided, 4), rp_loop, &c);
}

static int matvec(tensor_t *t, const float *x, float *out);

// up to 4 matrices that read the same x (Q/K/V, FFN gate/up): the repacked ones of the same type run
// in one parallel loop, so x is quantized once, there is one fork/join instead of several, and the
// small K/V matrices share the threads with Q instead of running alone; the others go through matvec
static int matvec_multi(int n, tensor_t *const *t, const float *x, float *const *out) {
    if (fg_gpu_matvec_multi(n, t, x, out) == 0) return 0;
    tensor_t *f[4];
    float *fo[4];
    int nf = 0;
    for (int i = 0; i < n; i++) {
        if (!t[i]) continue;
        if (n <= 4 && t[i]->rp && !on_gpu(t[i]) &&
            (nf == 0 || (t[i]->ne[0] == f[0]->ne[0] && t[i]->type == f[0]->type))) {
            f[nf] = t[i]; fo[nf++] = out[i];
        } else if (matvec(t[i], x, out[i]) != 0) return -1;
    }
    if (nf == 0) return 0;
    int64_t first[5] = { 0 };
    for (int i = 0; i < nf; i++) first[i + 1] = first[i] + (int64_t)f[i]->ne[1] / 8;
    rp_loop_t c = { f, fo, rp_quantize(f[0], x), first };
    FG_PAR_FOR(first[nf], 4, (guided, 4), rp_loop, &c);
    return 0;
}

// -------------------------------------------------------------------------
// Small batches (2..RP_SMALL tokens) on repacked weights — speculative decoding checks a few drafted
// tokens at once. The prompt GEMM is built for 64 tokens and unpacks every row first; for a handful
// of tokens that costs more than it saves. Here each 32-byte load of an 8-row group is multiplied with
// up to RP_NT tokens while it is in registers, so the weights are read from memory once per batch.
// The integer sums and the float steps per block are those of dot_q40x8 / dot_q4Kx8, so every token
// gets bit-for-bit the result the single-token kernel would give.
// -------------------------------------------------------------------------
#ifndef RP_SMALL
#define RP_SMALL 16                  // batches up to this size take this path (above: the GEMM)
#endif
#if defined(__AVX512VL__)
#define RP_NT 4                      // tokens per pass over a group: 32 vector registers
#else
#define RP_NT 2                      // 16 registers on AVX2
#endif

#if defined(__AVX2__)
// o8[t][b] = 8·Σy of block b of token t (the -8 offset), computed once per batch, not per group
static inline __attribute__((always_inline))
void dot_q40x8_nt(const int NT, const q40x8_t *B, const q8_blk_t *const *y, const int32_t *const *o8,
                  int nb, float *out) {
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    __m256 acc[RP_NT];
    for (int t = 0; t < NT; t++) acc[t] = _mm256_setzero_ps();
    for (int b = 0; b < nb; b++, B++) {
        __builtin_prefetch((const uint8_t *)B + PF_DIST, 0, 3);
        __builtin_prefetch((const uint8_t *)B + PF_DIST + 64, 0, 3);
        __builtin_prefetch((const uint8_t *)B + PF_DIST + 128, 0, 3);
        __m256i lo[4], hi[4];
        for (int s = 0; s < 4; s++) {
            __m256i v = _mm256_loadu_si256((const __m256i *)B->qs[s]);
            lo[s] = _mm256_and_si256(v, m4);
            hi[s] = _mm256_and_si256(_mm256_srli_epi16(v, 4), m4);
        }
#if defined(__F16C__)
        __m256 d = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)B->d));
#else
        float df[8];
        for (int r = 0; r < 8; r++) df[r] = FP16(B->d[r]);
        __m256 d = _mm256_loadu_ps(df);
#endif
        for (int t = 0; t < NT; t++) {      // two chains per token; the tokens interleave
            const q8_blk_t *yb = y[t] + b;
            const int32_t *a = (const int32_t *)yb->qs;
            __m256i i0 = _mm256_sub_epi32(_mm256_setzero_si256(), _mm256_set1_epi32(o8[t][b]));
            __m256i i1 = _mm256_setzero_si256();
            for (int s = 0; s < 4; s++) {
                i0 = dp_u8s8_x8(i0, lo[s], _mm256_set1_epi32(a[s]));
                i1 = dp_u8s8_x8(i1, hi[s], _mm256_set1_epi32(a[4 + s]));
            }
            acc[t] = _mm256_fmadd_ps(_mm256_mul_ps(d, _mm256_set1_ps(yb->d)),
                                     _mm256_cvtepi32_ps(_mm256_add_epi32(i0, i1)), acc[t]);
        }
    }
    for (int t = 0; t < NT; t++) _mm256_storeu_ps(out + 8 * t, acc[t]);
}

static inline __attribute__((always_inline))
void dot_q4Kx8_nt(const int NT, const q4kx8_t *B, const q8k_blk_t *const *y, const int32_t *const *bsp,
                  int nb, float *out) {
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    __m256 acc[RP_NT], macc[RP_NT];
    for (int t = 0; t < NT; t++) { acc[t] = _mm256_setzero_ps(); macc[t] = _mm256_setzero_ps(); }
    for (int b = 0; b < nb; b++, B++) {
        for (int c = 0; c < (int)sizeof(q4kx8_t); c += 64) __builtin_prefetch((const uint8_t *)B + PF_DIST + c, 0, 3);
        __m256i sumi[RP_NT];
        for (int t = 0; t < NT; t++) sumi[t] = _mm256_setzero_si256();
        for (int j = 0; j < 4; j++) {          // sub-blocks 2j (low nibbles) and 2j+1 (high nibbles)
            __m256i il[RP_NT], ih[RP_NT];
            for (int t = 0; t < NT; t++) { il[t] = _mm256_setzero_si256(); ih[t] = _mm256_setzero_si256(); }
            for (int s = 0; s < 8; s++) {
                __m256i v = _mm256_loadu_si256((const __m256i *)B->qs[j][s]);
                __m256i vl = _mm256_and_si256(v, m4), vh = _mm256_and_si256(_mm256_srli_epi16(v, 4), m4);
                for (int t = 0; t < NT; t++) {
                    const int8_t *q8 = y[t][b].qs;
                    int32_t a0, a1;
                    memcpy(&a0, q8 + 64 * j + 4 * s, 4);
                    memcpy(&a1, q8 + 64 * j + 32 + 4 * s, 4);
                    il[t] = dp_u8s8_x8(il[t], vl, _mm256_set1_epi32(a0));
                    ih[t] = dp_u8s8_x8(ih[t], vh, _mm256_set1_epi32(a1));
                }
            }
            __m256i sl = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)B->sc[2 * j]));
            __m256i sh = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)B->sc[2 * j + 1]));
            for (int t = 0; t < NT; t++)
                sumi[t] = _mm256_add_epi32(sumi[t], _mm256_add_epi32(_mm256_mullo_epi32(il[t], sl), _mm256_mullo_epi32(ih[t], sh)));
        }
#if defined(__F16C__)
        __m256 d = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)B->d));
        __m256 dm = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)B->dmin));
#else
        float df[8], dmf[8];
        for (int r = 0; r < 8; r++) { df[r] = FP16(B->d[r]); dmf[r] = FP16(B->dmin[r]); }
        __m256 d = _mm256_loadu_ps(df), dm = _mm256_loadu_ps(dmf);
#endif
        __m256i mn[4];
        for (int p = 0; p < 4; p++) mn[p] = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)B->mn[p]));
        for (int t = 0; t < NT; t++) {
            __m256i mi = _mm256_setzero_si256();
            for (int p = 0; p < 4; p++)
                mi = _mm256_add_epi32(mi, _mm256_madd_epi16(mn[p], _mm256_set1_epi32(bsp[t][4 * b + p])));
            __m256 yd = _mm256_set1_ps(y[t][b].d);
            acc[t] = _mm256_fmadd_ps(_mm256_mul_ps(d, yd), _mm256_cvtepi32_ps(sumi[t]), acc[t]);
            macc[t] = _mm256_fmadd_ps(_mm256_mul_ps(dm, yd), _mm256_cvtepi32_ps(mi), macc[t]);
        }
    }
    for (int t = 0; t < NT; t++) _mm256_storeu_ps(out + 8 * t, _mm256_sub_ps(acc[t], macc[t]));
}

// NT is a constant in every call below, so the loops over tokens unroll and stay in registers
static void dot_q40x8_n(int nt, const q40x8_t *B, const q8_blk_t *const *y, const int32_t *const *o8,
                        int nb, float *out) {
    switch (nt) {
    case 1: dot_q40x8_nt(1, B, y, o8, nb, out); break;
    case 2: dot_q40x8_nt(2, B, y, o8, nb, out); break;
#if RP_NT >= 4
    case 3: dot_q40x8_nt(3, B, y, o8, nb, out); break;
    case 4: dot_q40x8_nt(4, B, y, o8, nb, out); break;
#endif
    }
}
static void dot_q4Kx8_n(int nt, const q4kx8_t *B, const q8k_blk_t *const *y, const int32_t *const *bsp,
                        int nb, float *out) {
    switch (nt) {
    case 1: dot_q4Kx8_nt(1, B, y, bsp, nb, out); break;
    case 2: dot_q4Kx8_nt(2, B, y, bsp, nb, out); break;
#if RP_NT >= 4
    case 3: dot_q4Kx8_nt(3, B, y, bsp, nb, out); break;
    case 4: dot_q4Kx8_nt(4, B, y, bsp, nb, out); break;
#endif
    }
}
#else
// portable build: the single-token kernels once per token (each group is still in cache)
static void dot_q40x8_n(int nt, const q40x8_t *B, const q8_blk_t *const *y, const int32_t *const *o8,
                        int nb, float *out) {
    (void)o8;
    for (int t = 0; t < nt; t++) dot_q40x8(B, y[t], nb, out + 8 * t);
}
static void dot_q4Kx8_n(int nt, const q4kx8_t *B, const q8k_blk_t *const *y, const int32_t *const *bsp,
                        int nb, float *out) {
    for (int t = 0; t < nt; t++) dot_q4Kx8(B, y[t], bsp[t], nb, out + 8 * t);
}
#endif

// the row groups g0..g1 (counted over all n matrices) for the nb tokens of a small batch
typedef struct {
    tensor_t *const *t; float *const *Y; const int *ldy; const int64_t *first;
    const q8_blk_t *const *yq; const q8k_blk_t *const *yk; const int32_t *const *yb;
    int nbl, nb, q4k;
} rp_small_t;
static void rp_small_loop(void *ctx, int64_t g0, int64_t g1) {
    const rp_small_t *c = (const rp_small_t *)ctx;
    int i = 0, nb = c->nb, nbl = c->nbl;
    for (int64_t gg = g0; gg < g1; gg++) {
        while (gg >= c->first[i + 1]) i++;
        int64_t g = gg - c->first[i];
        float o[RP_NT * 8];
        for (int b0 = 0; b0 < nb; b0 += RP_NT) {
            int nt = nb - b0 < RP_NT ? nb - b0 : RP_NT;
            if (c->q4k) dot_q4Kx8_n(nt, (const q4kx8_t *)c->t[i]->rp + (size_t)g * nbl, c->yk + b0, c->yb + b0, nbl, o);
            else        dot_q40x8_n(nt, (const q40x8_t *)c->t[i]->rp + (size_t)g * nbl, c->yq + b0, c->yb + b0, nbl, o);
            for (int k = 0; k < nt; k++)
                memcpy(c->Y[i] + (size_t)(b0 + k) * c->ldy[i] + 8 * g, o + 8 * k, 8 * sizeof(float));
        }
    }
}

// Y[i][b·ldy[i] + r] = dot(W_i[r], X[b·ldx ...]) for n ≤ 4 repacked matrices of the same type and
// width that read the same nb ≤ RP_SMALL inputs (Q/K/V, gate/up): one parallel loop over all their
// row groups, the inputs quantized once
static void matmul_rp_small(int n, tensor_t *const *t, const float *X, int ldx, float *const *Y,
                            const int *ldy, int nb) {
    int cols = (int)t[0]->ne[0], q4k = t[0]->type == T_Q4_K;
    int nbl = q4k ? cols / 256 : cols / 32;
    size_t s8 = (size_t)g_max_cols / 32 + 1, sk = (size_t)g_max_cols / 256 + 1;
    static int32_t *bsp;              // per token: min-term sums (Q4_K) or 8·Σy per block (Q4_0)
    static size_t bsp_n;
    if ((size_t)RP_SMALL * nbl * 4 > bsp_n) {
        free(bsp);
        bsp_n = (size_t)RP_SMALL * nbl * 4;
        bsp = (int32_t *)malloc(bsp_n * sizeof(int32_t));
    }
    for (int b = 0; b < nb; b++) {
        int32_t *o = bsp + (size_t)b * nbl * 4;
        if (q4k) {
            quantize_q8k(X + (size_t)b * ldx, g_bxq8k + b * sk, cols);
            q4kx8_bsums(g_bxq8k + b * sk, nbl, o);
        } else {
            const q8_blk_t *y = g_bxq8 + b * s8;
            quantize_q8(X + (size_t)b * ldx, g_bxq8 + b * s8, cols);
            for (int k = 0; k < nbl; k++) o[k] = 8 * (y[k].s16[0] + y[k].s16[1]);
        }
    }
    const q8_blk_t *yq[RP_SMALL];
    const q8k_blk_t *yk[RP_SMALL];
    const int32_t *yb[RP_SMALL];
    for (int b = 0; b < nb; b++) { yq[b] = g_bxq8 + b * s8; yk[b] = g_bxq8k + b * sk; yb[b] = bsp + (size_t)b * nbl * 4; }
    int64_t first[5] = { 0 };
    for (int i = 0; i < n; i++) first[i + 1] = first[i] + (int64_t)t[i]->ne[1] / 8;
    rp_small_t c = { t, Y, ldy, first, yq, yk, yb, nbl, nb, q4k };
    FG_PAR_FOR(first[n], 4, (guided, 4), rp_small_loop, &c);
}

// rows r0..r1 of a matrix that is not repacked (x already quantized into g_xq8 / g_xq8k)
typedef struct { const tensor_t *t; const float *x; float *out; uint64_t stride; int cols, kind, fail; } mv_loop_t;
static void mv_loop(void *ctx, int64_t r0, int64_t r1) {
    mv_loop_t *c = (mv_loop_t *)ctx;
    const uint8_t *raw = c->t->data;
    uint64_t stride = c->stride;
    uint32_t type = c->t->type;
    int cols = c->cols, kind = c->kind, fail = 0;
    const float *x = c->x;
    float *out = c->out;
    for (int64_t r = r0; r < r1; r++) {
        prefetch_ahead(raw + (uint64_t)r * stride, stride);
        out[r] = dot_row(type, kind, raw + (uint64_t)r * stride, g_xq8, g_xq8k, x, cols, &fail);
    }
    if (fail) c->fail = 1;
}
// the same for Q4_0, two rows at a time: pairs p0..p1
static void mv_q40_loop(void *ctx, int64_t p0, int64_t p1) {
    const mv_loop_t *c = (const mv_loop_t *)ctx;
    const uint8_t *raw = c->t->data;
    uint64_t stride = c->stride;
    for (int64_t r = 2 * p0; r < 2 * p1; r += 2) {
        prefetch_ahead(raw + (uint64_t)r * stride, 2 * stride);
        dot_q4_0_q8_x2(raw + (uint64_t)r * stride, raw + (uint64_t)(r + 1) * stride,
                       g_xq8, c->cols / 32, &c->out[r], &c->out[r + 1]);
    }
}

static int matvec(tensor_t *t, const float *x, float *out) {
    // weights uploaded to the GPU are multiplied there — any failure disables the GPU and continues on the CPU
    if (on_gpu(t)) {
        if (fg_gpu_matvec(t, x, out) == 0) return 0;
        fprintf(stderr, "[gpu] matvec failed on %s - falling back to CPU\n", t->name);
        g_gpu.state = -1;
    }
    int cols = (int)t->ne[0];
    int64_t rows = 1;
    for (int i = 1; i < t->n_dims; i++) rows *= (int64_t)t->ne[i];
    uint64_t stride = row_stride(t->type, (uint64_t)cols);
    const uint8_t *raw = t->data;

    if (t->rp) {                  // repacked Q4_K / Q4_0: 8 rows per kernel call
        matvec_rp(t, x, out);
        return 0;
    }
    int use_q8 = type_uses_q8(t->type, cols);
    quantize_act(use_q8, x, g_xq8, g_xq8k, cols);
    mv_loop_t c = { t, x, out, stride, cols, use_q8, 0 };

    // special path: Q4_0 two rows at a time
    if (use_q8 == ACT_Q8 && t->type == T_Q4_0) {
        FG_PAR_FOR(rows / 2, 16, (guided, 16), mv_q40_loop, &c);
        if (rows & 1) out[rows - 1] = dot_q4_0_q8(raw + (uint64_t)(rows - 1) * stride, g_xq8, cols / 32);
        return 0;
    }

    // chunks of 32 rows, smaller when there are few rows (a 68-row matrix would leave a thread idle)
    int ch = (int)(rows / (4 * omp_get_max_threads()));
    ch = ch < 1 ? 1 : ch > 32 ? 32 : ch;
    FG_PAR_FOR(rows, ch, (guided, ch), mv_loop, &c);
    if (c.fail) {
        fprintf(stderr, "matvec: unsupported type %s in %s\n", type_name(t->type), t->name);
        return -1;
    }
    return 0;
}

// =========================================================================
// K-quant GEMM for prompt batches (Q4_K / Q6_K): the same idea as llama.cpp's tiled path.
// Each weight row is unpacked once into plain bytes (0..15 or 0..63) plus one float scale per
// group; the batch's activations are packed so that 4 consecutive values of V tokens sit side
// by side. The inner loop is then one broadcast + one dpbusd (u8·s8 → 4 products summed into an
// int32 lane, one lane per token) per 4 weights per V tokens. Scales are applied per group in
// float, the min/offset term with the per-16 activation sums. Summation order differs from the
// single-token kernels, so results match them up to float rounding.
// =========================================================================

#if defined(__AVX2__)
#define GV 8                          // tokens per vector (8 int32 lanes)
// microkernel tile: GEMM_NR weight rows × GEMM_NV vectors of GV tokens. Each step loads GEMM_NV
// activation vectors and broadcasts GEMM_NR weight words for GEMM_NR·GEMM_NV dpbusd, so more rows
// means less traffic from L2 per multiply. The accumulators must fit in the registers: 4×2 with
// AVX-512's 32, 2×2 with AVX2's 16 (measured on Llama 3.2 3B: +35 % / +44 % over 2×4 / 1×4)
#if defined(__AVX512VL__)
#define GEMM_NR 4
#define GEMM_NV 2
#else
#define GEMM_NR 2
#define GEMM_NV 2
#endif
static inline __m256i dp_u8s8(__m256i acc, __m256i a, __m256i b) {
#if defined(__AVXVNNI__)
    return _mm256_dpbusd_avx_epi32(acc, a, b);
#elif defined(__AVX512VNNI__) && defined(__AVX512VL__)
    return _mm256_dpbusd_epi32(acc, a, b);
#else   // a ≤ 63 and |b| ≤ 127: pairs stay below the int16 limit, no saturation
    return _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(a, b), _mm256_set1_epi16(1)));
#endif
}

// per-thread unpacked row: q[cols] bytes, wsc[cols/gsz] group scales, wmn[cols/msz] min terms
static uint8_t **g_gq;
static float **g_gsc, **g_gmn;
// packed activations for the batch: values, per-(256-block) scale, per-min-group sums
static int8_t *g_gpk;
static float *g_gyd, *g_gbs;
static int g_gemm_cols;

static void gemm_alloc(int max_cols) {
    if (max_cols <= g_gemm_cols) return;
    int nt = omp_get_max_threads();
    if (g_gq) {
        for (int i = 0; i < nt; i++) { free(g_gq[i]); free(g_gsc[i]); free(g_gmn[i]); }
        free(g_gq); free(g_gsc); free(g_gmn); free(g_gpk); free(g_gyd); free(g_gbs);
    }
    g_gemm_cols = max_cols;
    g_gq = (uint8_t **)malloc(nt * sizeof(*g_gq));
    g_gsc = (float **)malloc(nt * sizeof(*g_gsc));
    g_gmn = (float **)malloc(nt * sizeof(*g_gmn));
    for (int i = 0; i < nt; i++) {
        g_gq[i] = (uint8_t *)malloc(GEMM_NR * ((size_t)max_cols + 64));          // room for GEMM_NR rows
        g_gsc[i] = (float *)malloc(GEMM_NR * ((size_t)max_cols / 16 + 1) * sizeof(float));
        g_gmn[i] = (float *)malloc(GEMM_NR * ((size_t)max_cols / 16 + 1) * sizeof(float));
    }
    size_t tok = FG_BATCH + GV;   // room for padding to a whole vector
    g_gpk = (int8_t *)malloc(tok * (size_t)max_cols + 64);
    g_gyd = (float *)malloc(tok * ((size_t)max_cols / 32 + 1) * sizeof(float));
    g_gbs = (float *)malloc(tok * ((size_t)max_cols / 16 + 1) * sizeof(float));
}

// Q4_K row → q (natural order), wsc per 32 (d·sc), wmn per 32 (dmin·m)
static void unpack_row_q4_K(const uint8_t *row, int nb, uint8_t *q, float *wsc, float *wmn) {
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    for (int b = 0; b < nb; b++) {
        const uint8_t *p = row + b * 144, *qs = p + 16;
        uint8_t sm[16];
        unpack_scales_k4(p + 4, sm);
        float d = FP16(rd_u16(p)), dmin = FP16(rd_u16(p + 2));
        for (int j = 0; j < 4; j++) {
            __m256i v = _mm256_loadu_si256((const __m256i *)(qs + 32 * j));
            _mm256_storeu_si256((__m256i *)(q + 256 * b + 64 * j), _mm256_and_si256(v, m4));
            _mm256_storeu_si256((__m256i *)(q + 256 * b + 64 * j + 32), _mm256_and_si256(_mm256_srli_epi16(v, 4), m4));
        }
        for (int s = 0; s < 8; s++) { wsc[8 * b + s] = d * sm[s]; wmn[8 * b + s] = dmin * sm[8 + s]; }
    }
}

// Q6_K row → q 0..63 (natural order), wsc per 16 (d·sc), wmn per 16 (32·d·sc, the -32 offset)
static void unpack_row_q6_K(const uint8_t *row, int nb, uint8_t *q, float *wsc, float *wmn) {
    for (int b = 0; b < nb; b++) {
        const uint8_t *p = row + b * 210;
        const int8_t *sc = (const int8_t *)(p + 192);
        float d = FP16(rd_u16(p + 208));
        const __m256i m4 = _mm256_set1_epi8(0x0F), m3 = _mm256_set1_epi8(3);
        for (int half = 0; half < 2; half++) {
            const uint8_t *ql = p + half * 64, *qh = p + 128 + half * 32;
            uint8_t *o = q + 256 * b + 128 * half;
            __m256i a0 = _mm256_loadu_si256((const __m256i *)ql);
            __m256i a1 = _mm256_loadu_si256((const __m256i *)(ql + 32));
            __m256i hh = _mm256_loadu_si256((const __m256i *)qh);
            _mm256_storeu_si256((__m256i *)o, _mm256_or_si256(_mm256_and_si256(a0, m4),
                                _mm256_slli_epi16(_mm256_and_si256(hh, m3), 4)));
            _mm256_storeu_si256((__m256i *)(o + 32), _mm256_or_si256(_mm256_and_si256(a1, m4),
                                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hh, 2), m3), 4)));
            _mm256_storeu_si256((__m256i *)(o + 64), _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(a0, 4), m4),
                                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hh, 4), m3), 4)));
            _mm256_storeu_si256((__m256i *)(o + 96), _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(a1, 4), m4),
                                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hh, 6), m3), 4)));
        }
        for (int g = 0; g < 16; g++) { wsc[16 * b + g] = d * sc[g]; wmn[16 * b + g] = 32.0f * d * sc[g]; }
    }
}

// gemm_pack: one vector of tokens
typedef struct {
    const q8k_blk_t *xk; size_t sk; int nb; int msz; int nbl; int nk4; int ng;
} pack_q8k_loop_t;
static void pack_q8k_loop(void *ctx, int64_t i0, int64_t i1) {
    const pack_q8k_loop_t *c = (const pack_q8k_loop_t *)ctx;
    const q8k_blk_t *xk = c->xk;
    size_t sk = c->sk;
    int nb = c->nb;
    int msz = c->msz;
    int nbl = c->nbl;
    int nk4 = c->nk4;
    int ng = c->ng;
    for (int c = (int)i0; c < (int)i1; c++) {
        int32_t *dst = (int32_t *)(g_gpk + (size_t)c * nk4 * GV * 4);
        for (int t = 0; t < GV; t++) {
            int tok = c * GV + t;
            const q8k_blk_t *y = tok < nb ? xk + (size_t)tok * sk : NULL;
            for (int b = 0; b < nbl; b++) {
                const int32_t *src = y ? (const int32_t *)y[b].qs : NULL;
                for (int i = 0; i < 64; i++) dst[((size_t)b * 64 + i) * GV + t] = src ? src[i] : 0;
                g_gyd[((size_t)c * nbl + b) * GV + t] = y ? y[b].d : 0.0f;
                for (int g = 0; g < 256 / msz; g++) {
                    int s = 0;
                    if (y) for (int h = 0; h < msz / 16; h++) s += y[b].bsums[g * (msz / 16) + h];
                    g_gbs[((size_t)c * ng + b * (256 / msz) + g) * GV + t] = (float)s;
                }
            }
        }
    }
}

// pack the Q8_K activations of tokens 0..nb-1 (padded with zeros to a whole number of vectors)
// msz = 32 (Q4_K mins) or 16 (Q6_K offsets): size of the groups whose activation sums are needed
static void gemm_pack(const q8k_blk_t *xk, size_t sk, int nb, int cols, int msz) {
    int nbl = cols / 256, nk4 = cols / 4, ng = cols / msz, nvec = (nb + GV - 1) / GV;
    {
        pack_q8k_loop_t lc = { xk, sk, nb, msz, nbl, nk4, ng };
        FG_PAR_FOR(nvec, 1, (static), pack_q8k_loop, &lc);
    }
}

// NR weight rows × NV vectors of tokens for Q4_K (GS = MS = 32) / Q6_K (GS = MS = 16); every
// parameter in capitals is a constant after inlining, so the accumulators stay in registers
static inline __attribute__((always_inline))
void gemmk_kern(const int NR, const int NV, const int GS, const int MS,
                const uint8_t *q, const float *wsc, const float *wmn, size_t qoff, size_t soff,
                int cols, int c0, float *Y, int ldy, int64_t r, int nb) {
    int nbl = cols / 256, nk4 = cols / 4, ng = cols / MS;
    const int8_t *P[4];
    for (int v = 0; v < NV; v++) P[v] = g_gpk + (size_t)(c0 + v) * nk4 * GV * 4;
    __m256 f[4][4];
    for (int k = 0; k < NR; k++) for (int v = 0; v < NV; v++) f[k][v] = _mm256_setzero_ps();
    for (int b = 0; b < nbl; b++) {
        __m256 a[4][4];
        for (int k = 0; k < NR; k++) for (int v = 0; v < NV; v++) a[k][v] = _mm256_setzero_ps();
        for (int g = 0; g < 256 / GS; g++) {
            __m256i ia[4][4];
            for (int k = 0; k < NR; k++) for (int v = 0; v < NV; v++) ia[k][v] = _mm256_setzero_si256();
            int k0 = 256 * b + GS * g;
            size_t o = (size_t)k0 * GV;
            for (int s = 0; s < GS / 4; s++, o += 4 * GV) {
                __m256i x[4], w[4];
                for (int v = 0; v < NV; v++) x[v] = _mm256_loadu_si256((const __m256i *)(P[v] + o));
                for (int k = 0; k < NR; k++) { int32_t w4; memcpy(&w4, q + k * qoff + k0 + 4 * s, 4); w[k] = _mm256_set1_epi32(w4); }
                for (int k = 0; k < NR; k++) for (int v = 0; v < NV; v++) ia[k][v] = dp_u8s8(ia[k][v], w[k], x[v]);
            }
            for (int k = 0; k < NR; k++) {
                __m256 ws = _mm256_set1_ps(wsc[k * soff + k0 / GS]);
                for (int v = 0; v < NV; v++) a[k][v] = _mm256_fmadd_ps(ws, _mm256_cvtepi32_ps(ia[k][v]), a[k][v]);
            }
        }
        for (int g = 0; g < 256 / MS; g++) {
            int gi = b * (256 / MS) + g;
            __m256 sv[4];
            for (int v = 0; v < NV; v++) sv[v] = _mm256_loadu_ps(g_gbs + ((size_t)(c0 + v) * ng + gi) * GV);
            for (int k = 0; k < NR; k++) {
                __m256 wm = _mm256_set1_ps(wmn[k * soff + gi]);
                for (int v = 0; v < NV; v++) a[k][v] = _mm256_fnmadd_ps(wm, sv[v], a[k][v]);
            }
        }
        for (int v = 0; v < NV; v++) {
            __m256 yd = _mm256_loadu_ps(g_gyd + ((size_t)(c0 + v) * nbl + b) * GV);
            for (int k = 0; k < NR; k++) f[k][v] = _mm256_fmadd_ps(a[k][v], yd, f[k][v]);
        }
    }
    for (int k = 0; k < NR; k++)
        for (int v = 0; v < NV; v++) {
            float o[GV];
            _mm256_storeu_ps(o, f[k][v]);
            for (int i = 0; i < GV; i++) {
                int tok = (c0 + v) * GV + i;
                if (tok < nb) Y[(size_t)tok * ldy + r + k] = o[i];
            }
        }
}

#define GK_WRAP(NAME, NR, NV) \
static void NAME##_q4(const uint8_t *q, const float *sc, const float *mn, size_t qo, size_t so, int cols, int c0, float *Y, int ldy, int64_t r, int nb) { gemmk_kern(NR, NV, 32, 32, q, sc, mn, qo, so, cols, c0, Y, ldy, r, nb); } \
static void NAME##_q6(const uint8_t *q, const float *sc, const float *mn, size_t qo, size_t so, int cols, int c0, float *Y, int ldy, int64_t r, int nb) { gemmk_kern(NR, NV, 16, 16, q, sc, mn, qo, so, cols, c0, Y, ldy, r, nb); }
GK_WRAP(gk_main, GEMM_NR, GEMM_NV)
GK_WRAP(gk_r1v1, 1, 1)
GK_WRAP(gk_r1vm, 1, GEMM_NV)

// gemm_kquant: steps of GEMM_NR rows
typedef struct {
    tensor_t *t; int cols; int64_t rows; uint64_t stride; size_t qoff; size_t soff; int nvec; int nbl;
    float *Y; int ldy; int nb; int q6;
} gemm_kquant_loop_t;
static void gemm_kquant_loop(void *ctx, int64_t i0, int64_t i1) {
    const gemm_kquant_loop_t *c = (const gemm_kquant_loop_t *)ctx;
    tensor_t *t = c->t;
    int cols = c->cols;
    int64_t rows = c->rows;
    uint64_t stride = c->stride;
    size_t qoff = c->qoff;
    size_t soff = c->soff;
    int nvec = c->nvec;
    int nbl = c->nbl;
    float *Y = c->Y;
    int ldy = c->ldy;
    int nb = c->nb;
    int q6 = c->q6;
    for (int64_t st = i0; st < i1; st++) {
        int th = fg_thread_num();
        int64_t r = st * GEMM_NR;
        int nr = rows - r < GEMM_NR ? (int)(rows - r) : GEMM_NR;
        for (int k = 0; k < nr; k++) {
            const uint8_t *rb = t->data + (uint64_t)(r + k) * stride;
            if (q6) unpack_row_q6_K(rb, nbl, g_gq[th] + k * qoff, g_gsc[th] + k * soff, g_gmn[th] + k * soff);
            else if (t->rp) unpack_row_q4Kx8((const q4kx8_t *)t->rp + (size_t)((r + k) / 8) * nbl, (int)((r + k) % 8), nbl,
                                             g_gq[th] + k * qoff, g_gsc[th] + k * soff, g_gmn[th] + k * soff);
            else    unpack_row_q4_K(rb, nbl, g_gq[th] + k * qoff, g_gsc[th] + k * soff, g_gmn[th] + k * soff);
        }
        const uint8_t *q = g_gq[th];
        const float *sc = g_gsc[th], *mn = g_gmn[th];
        int c = 0;
        if (nr == GEMM_NR)
            for (; c + GEMM_NV <= nvec; c += GEMM_NV)
                (q6 ? gk_main_q6 : gk_main_q4)(q, sc, mn, qoff, soff, cols, c, Y, ldy, r, nb);
        for (int k = 0; k < nr; k++) {
            int cc = c;
            for (; cc + GEMM_NV <= nvec; cc += GEMM_NV)
                (q6 ? gk_r1vm_q6 : gk_r1vm_q4)(q + k * qoff, sc + k * soff, mn + k * soff, 0, 0, cols, cc, Y, ldy, r + k, nb);
            for (; cc < nvec; cc++)
                (q6 ? gk_r1v1_q6 : gk_r1v1_q4)(q + k * qoff, sc + k * soff, mn + k * soff, 0, 0, cols, cc, Y, ldy, r + k, nb);
        }
    }
}

// Y = W · X for a Q4_K / Q6_K weight and nb ≥ GV tokens already quantized to Q8_K (xk, stride sk):
// GEMM_NR rows are unpacked together and multiplied with GEMM_NV vectors of tokens at a time
static void gemm_kquant(tensor_t *t, int cols, int64_t rows, const q8k_blk_t *xk, size_t sk,
                        float *Y, int ldy, int nb) {
    int q6 = t->type == T_Q6_K;
    int msz = q6 ? 16 : 32, nbl = cols / 256;
    uint64_t stride = row_stride(t->type, (uint64_t)cols);
    gemm_alloc(g_max_cols);
    gemm_pack(xk, sk, nb, cols, msz);
    int nvec = (nb + GV - 1) / GV;
    size_t qoff = (size_t)g_gemm_cols + 64, soff = (size_t)g_gemm_cols / 16 + 1;
    int64_t nsteps = (rows + GEMM_NR - 1) / GEMM_NR;
    {
        gemm_kquant_loop_t lc = { t, cols, rows, stride, qoff, soff, nvec, nbl, Y, ldy, nb, q6 };
        FG_PAR_FOR(nsteps, 2, (guided, 2), gemm_kquant_loop, &lc);
    }
}

// -------------------------------------------------------------------------
// The same GEMM for the 32-value block types (Q4_0 / Q4_1 / Q5_0 / Q5_1 / Q8_0) with Q8
// activations. A row unpacks to unsigned bytes q plus, per 32 values, a scale and an offset
// (value = wsc·q − wmn); the activations also have one scale per 32, so per group and token
//     Σ w·x = xd · (wsc · Σ q·xq) − wmn · (xd · Σ xq)
// Q8_0 is stored as q + 128, which needs the full u8 range of dpbusd: VNNI CPUs only (the
// maddubs fallback would saturate).
// -------------------------------------------------------------------------
#if defined(__AVXVNNI__) || (defined(__AVX512VNNI__) && defined(__AVX512VL__))
#define GEMM_Q8_0 1
#else
#define GEMM_Q8_0 0
#endif

static int gemm_q32_type(uint32_t type) {
    return type == T_Q4_0 || type == T_Q4_1 || type == T_Q5_0 || type == T_Q5_1 ||
           (GEMM_Q8_0 && type == T_Q8_0);
}

static void unpack_row_q32(uint32_t type, const uint8_t *row, int nb, uint8_t *q, float *wsc, float *wmn) {
    const __m256i x10 = _mm256_set1_epi8(0x10), x80 = _mm256_set1_epi8((char)0x80);
    for (int b = 0; b < nb; b++) {
        __m256i v;
        float d, m;
        switch (type) {
        case T_Q4_0: { const uint8_t *p = row + b * 18; d = FP16(rd_u16(p)); m = 8.0f * d;
                       v = nibbles32(p + 2); break; }
        case T_Q4_1: { const uint8_t *p = row + b * 20; d = FP16(rd_u16(p)); m = -FP16(rd_u16(p + 2));
                       v = nibbles32(p + 4); break; }
        case T_Q5_0: { const uint8_t *p = row + b * 22; d = FP16(rd_u16(p)); m = 16.0f * d;
                       v = _mm256_or_si256(nibbles32(p + 6), _mm256_and_si256(bytes_from_bits_32(p + 2), x10)); break; }
        case T_Q5_1: { const uint8_t *p = row + b * 24; d = FP16(rd_u16(p)); m = -FP16(rd_u16(p + 2));
                       v = _mm256_or_si256(nibbles32(p + 8), _mm256_and_si256(bytes_from_bits_32(p + 4), x10)); break; }
        default:     { const uint8_t *p = row + b * 34; d = FP16(rd_u16(p)); m = 128.0f * d;   // Q8_0
                       v = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(p + 2)), x80); break; }
        }
        _mm256_storeu_si256((__m256i *)(q + 32 * b), v);
        wsc[b] = d; wmn[b] = m;
    }
}

// gemm_pack_q8: one vector of tokens
typedef struct {
    const q8_blk_t *xq; size_t s8; int nb; int nk4; int ng;
} pack_q8_loop_t;
static void pack_q8_loop(void *ctx, int64_t i0, int64_t i1) {
    const pack_q8_loop_t *c = (const pack_q8_loop_t *)ctx;
    const q8_blk_t *xq = c->xq;
    size_t s8 = c->s8;
    int nb = c->nb;
    int nk4 = c->nk4;
    int ng = c->ng;
    for (int c = (int)i0; c < (int)i1; c++) {
        int32_t *dst = (int32_t *)(g_gpk + (size_t)c * nk4 * GV * 4);
        for (int t = 0; t < GV; t++) {
            int tok = c * GV + t;
            const q8_blk_t *y = tok < nb ? xq + (size_t)tok * s8 : NULL;
            for (int g = 0; g < ng; g++) {
                int32_t w[8] = {0};
                if (y) memcpy(w, y[g].qs, 32);
                for (int i = 0; i < 8; i++) dst[((size_t)g * 8 + i) * GV + t] = w[i];
                g_gyd[((size_t)c * ng + g) * GV + t] = y ? y[g].d : 0.0f;
                g_gbs[((size_t)c * ng + g) * GV + t] = y ? y[g].d * (float)(y[g].s16[0] + y[g].s16[1]) : 0.0f;
            }
        }
    }
}

// pack Q8 activations: values as for the K-quants, plus per (vector, group, token) the scale xd
// (g_gyd) and xd·Σxq (g_gbs)
static void gemm_pack_q8(const q8_blk_t *xq, size_t s8, int nb, int cols) {
    int ng = cols / 32, nk4 = cols / 4, nvec = (nb + GV - 1) / GV;
    {
        pack_q8_loop_t lc = { xq, s8, nb, nk4, ng };
        FG_PAR_FOR(nvec, 1, (static), pack_q8_loop, &lc);
    }
}

// NR weight rows × NV vectors of tokens (from vector c0); NR and NV are constants after inlining,
// so the accumulators stay in registers
static inline __attribute__((always_inline))
void gemm32_kern(const int NR, const int NV, const uint8_t *q, const float *wsc, const float *wmn,
                 size_t qoff, size_t soff, int cols, int c0, float *Y, int ldy, int64_t r, int nb) {
    int ng = cols / 32, nk4 = cols / 4;
    __m256 acc[4][4];
    const int8_t *P[4];
    for (int v = 0; v < NV; v++) P[v] = g_gpk + (size_t)(c0 + v) * nk4 * GV * 4;
    for (int k = 0; k < NR; k++) for (int v = 0; v < NV; v++) acc[k][v] = _mm256_setzero_ps();
    for (int g = 0; g < ng; g++) {
        __m256i ia[4][4];
        for (int k = 0; k < NR; k++) for (int v = 0; v < NV; v++) ia[k][v] = _mm256_setzero_si256();
        size_t o = (size_t)g * 32 * GV;
        for (int s = 0; s < 8; s++, o += 4 * GV) {
            __m256i x[4], w[4];
            for (int v = 0; v < NV; v++) x[v] = _mm256_loadu_si256((const __m256i *)(P[v] + o));
            for (int k = 0; k < NR; k++) {
                int32_t w4; memcpy(&w4, q + k * qoff + 32 * g + 4 * s, 4);
                w[k] = _mm256_set1_epi32(w4);
            }
            for (int k = 0; k < NR; k++) for (int v = 0; v < NV; v++) ia[k][v] = dp_u8s8(ia[k][v], w[k], x[v]);
        }
        for (int v = 0; v < NV; v++) {
            size_t gi = ((size_t)(c0 + v) * ng + g) * GV;
            __m256 yd = _mm256_loadu_ps(g_gyd + gi), ys = _mm256_loadu_ps(g_gbs + gi);
            for (int k = 0; k < NR; k++) {
                __m256 ws = _mm256_mul_ps(_mm256_set1_ps(wsc[k * soff + g]), yd);
                acc[k][v] = _mm256_fmadd_ps(ws, _mm256_cvtepi32_ps(ia[k][v]), acc[k][v]);
                acc[k][v] = _mm256_fnmadd_ps(_mm256_set1_ps(wmn[k * soff + g]), ys, acc[k][v]);
            }
        }
    }
    for (int k = 0; k < NR; k++)
        for (int v = 0; v < NV; v++) {
            float o[GV];
            _mm256_storeu_ps(o, acc[k][v]);
            for (int i = 0; i < GV; i++) {
                int tok = (c0 + v) * GV + i;
                if (tok < nb) Y[(size_t)tok * ldy + r + k] = o[i];
            }
        }
}

static void gemm32_main(const uint8_t *q, const float *sc, const float *mn, size_t qo, size_t so, int cols, int c0, float *Y, int ldy, int64_t r, int nb) { gemm32_kern(GEMM_NR, GEMM_NV, q, sc, mn, qo, so, cols, c0, Y, ldy, r, nb); }
static void gemm32_r1vn(const uint8_t *q, const float *sc, const float *mn, size_t qo, size_t so, int cols, int c0, float *Y, int ldy, int64_t r, int nb) { gemm32_kern(1, GEMM_NV, q, sc, mn, qo, so, cols, c0, Y, ldy, r, nb); }
static void gemm32_r1v1(const uint8_t *q, const float *sc, const float *mn, size_t qo, size_t so, int cols, int c0, float *Y, int ldy, int64_t r, int nb) { gemm32_kern(1, 1, q, sc, mn, qo, so, cols, c0, Y, ldy, r, nb); }

// gemm_q32: steps of GEMM_NR rows
typedef struct {
    tensor_t *t; int cols; int64_t rows; uint64_t stride; size_t qoff; size_t soff; int nvec; int nbl;
    float *Y; int ldy; int nb;
} gemm_q32_loop_t;
static void gemm_q32_loop(void *ctx, int64_t i0, int64_t i1) {
    const gemm_q32_loop_t *c = (const gemm_q32_loop_t *)ctx;
    tensor_t *t = c->t;
    int cols = c->cols;
    int64_t rows = c->rows;
    uint64_t stride = c->stride;
    size_t qoff = c->qoff;
    size_t soff = c->soff;
    int nvec = c->nvec;
    int nbl = c->nbl;
    float *Y = c->Y;
    int ldy = c->ldy;
    int nb = c->nb;
    for (int64_t st = i0; st < i1; st++) {
        int th = fg_thread_num();
        int64_t r = st * GEMM_NR;
        int nr = rows - r < GEMM_NR ? (int)(rows - r) : GEMM_NR;
        for (int k = 0; k < nr; k++) {
            if (t->rp) unpack_row_q40x8((const q40x8_t *)t->rp + (size_t)((r + k) / 8) * nbl, (int)((r + k) % 8), nbl,
                                        g_gq[th] + k * qoff, g_gsc[th] + k * soff, g_gmn[th] + k * soff);
            else unpack_row_q32(t->type, t->data + (uint64_t)(r + k) * stride, nbl,
                                g_gq[th] + k * qoff, g_gsc[th] + k * soff, g_gmn[th] + k * soff);
        }
        const uint8_t *q = g_gq[th];
        const float *sc = g_gsc[th], *mn = g_gmn[th];
        int c = 0;
        if (nr == GEMM_NR)
            for (; c + GEMM_NV <= nvec; c += GEMM_NV) gemm32_main(q, sc, mn, qoff, soff, cols, c, Y, ldy, r, nb);
        for (int k = 0; k < nr; k++) {
            int cc = c;
            for (; cc + GEMM_NV <= nvec; cc += GEMM_NV)
                gemm32_r1vn(q + k * qoff, sc + k * soff, mn + k * soff, 0, 0, cols, cc, Y, ldy, r + k, nb);
            for (; cc < nvec; cc++)
                gemm32_r1v1(q + k * qoff, sc + k * soff, mn + k * soff, 0, 0, cols, cc, Y, ldy, r + k, nb);
        }
    }
}

// Y = W · X for a 32-block weight and nb ≥ GV tokens already quantized to Q8 (xq, stride s8)
static void gemm_q32(tensor_t *t, int cols, int64_t rows, const q8_blk_t *xq, size_t s8,
                     float *Y, int ldy, int nb) {
    uint64_t stride = row_stride(t->type, (uint64_t)cols);
    gemm_alloc(g_max_cols);
    gemm_pack_q8(xq, s8, nb, cols);
    int nvec = (nb + GV - 1) / GV, nbl = cols / 32;
    size_t qoff = (size_t)g_gemm_cols + 64, soff = (size_t)g_gemm_cols / 16 + 1;
    int64_t nsteps = (rows + GEMM_NR - 1) / GEMM_NR;
    {
        gemm_q32_loop_t lc = { t, cols, rows, stride, qoff, soff, nvec, nbl, Y, ldy, nb };
        FG_PAR_FOR(nsteps, 2, (guided, 2), gemm_q32_loop, &lc);
    }
}
#endif

// matmul: quantize the inputs
typedef struct {
    const float *X; int ldx; int kind; int cols; size_t s8; size_t sk;
} quant_loop_t;
static void quant_loop(void *ctx, int64_t i0, int64_t i1) {
    const quant_loop_t *c = (const quant_loop_t *)ctx;
    const float *X = c->X;
    int ldx = c->ldx;
    int kind = c->kind;
    int cols = c->cols;
    size_t s8 = c->s8;
    size_t sk = c->sk;
    for (int b = (int)i0; b < (int)i1; b++) {
        quantize_act(kind, X + (size_t)b * ldx, g_bxq8 + b * s8, g_bxq8k + b * sk, cols);
    }
}

// matmul without an integer kernel: rows
typedef struct {
    tensor_t *t; const uint8_t *raw; uint64_t stride; int cols; const float *X; int ldx; float *Y; int
    ldy; int nb; int fail;
} deq_loop_t;
static void deq_loop(void *ctx, int64_t i0, int64_t i1) {
    deq_loop_t *c = (deq_loop_t *)ctx;
    tensor_t *t = c->t;
    const uint8_t *raw = c->raw;
    uint64_t stride = c->stride;
    int cols = c->cols;
    const float *X = c->X;
    int ldx = c->ldx;
    float *Y = c->Y;
    int ldy = c->ldy;
    int nb = c->nb;
    int fail = 0;
    for (int64_t r = i0; r < i1; r++) {
        float *scr = g_scratch[fg_thread_num()];
        if (dequantize_row(t->type, raw + (uint64_t)r * stride, scr, cols) != 0) { fail = 1; continue; }
        for (int b = 0; b < nb; b++)
            Y[(size_t)b * ldy + r] = dot_f32v(scr, X + (size_t)b * ldx, cols);
    }
    if (fail) c->fail = 1;
}

// matmul in tiles: blocks of RB rows
typedef struct {
    tensor_t *t; const uint8_t *raw; uint64_t stride; int64_t rows; int cols; int kind; int RB; int TT;
    int x4k; int x4q; size_t s8; size_t sk; const float *X; int ldx; float *Y; int ldy; int nb; int
    fail;
} tile_loop_t;
static void tile_loop(void *ctx, int64_t i0, int64_t i1) {
    tile_loop_t *c = (tile_loop_t *)ctx;
    tensor_t *t = c->t;
    const uint8_t *raw = c->raw;
    uint64_t stride = c->stride;
    int64_t rows = c->rows;
    int cols = c->cols;
    int kind = c->kind;
    int RB = c->RB;
    int TT = c->TT;
    int x4k = c->x4k;
    int x4q = c->x4q;
    size_t s8 = c->s8;
    size_t sk = c->sk;
    const float *X = c->X;
    int ldx = c->ldx;
    float *Y = c->Y;
    int ldy = c->ldy;
    int nb = c->nb;
    int fail = 0;
    for (int64_t blk = i0; blk < i1; blk++) {
        int64_t r0 = blk * RB, r1 = r0 + RB < rows ? r0 + RB : rows;
        for (int b0 = 0; b0 < nb; b0 += TT) {
            int b1 = b0 + TT < nb ? b0 + TT : nb;
            for (int64_t r = r0; r < r1; r++) {
                const uint8_t *rb = raw + (uint64_t)r * stride;
                if (b0 == 0) prefetch_ahead(rb, stride);   // as in matvec: the rows ahead stream in
                int b = b0;
                if (x4k) {          // groups of 4 inputs share one unpacking of the weight row
                    for (; b + 4 <= b1; b += 4) {
                        const q8k_blk_t *yk[4] = { g_bxq8k + b * sk, g_bxq8k + (b + 1) * sk,
                                                   g_bxq8k + (b + 2) * sk, g_bxq8k + (b + 3) * sk };
                        float o[4];
                        if (t->type == T_Q4_K) dot_q4_K_q8k_x4(rb, yk, cols / 256, o);
                        else                   dot_q6_K_q8k_x4(rb, yk, cols / 256, o);
                        for (int i = 0; i < 4; i++) Y[(size_t)(b + i) * ldy + r] = o[i];
                    }
                    if (t->type == T_Q6_K && b1 - b >= 2) {   // 2 or 3 left: still one unpacking
                        int nl = b1 - b;
                        const q8k_blk_t *yk[3];
                        float o[3];
                        for (int i = 0; i < nl; i++) yk[i] = g_bxq8k + (b + i) * sk;
                        dot_q6_K_q8k_xn(nl, rb, yk, cols / 256, o);
                        for (int i = 0; i < nl; i++) Y[(size_t)(b + i) * ldy + r] = o[i];
                        b = b1;
                    }
                } else if (x4q) {
                    for (; b + 4 <= b1; b += 4) {
                        const q8_blk_t *yq[4] = { g_bxq8 + b * s8, g_bxq8 + (b + 1) * s8,
                                                  g_bxq8 + (b + 2) * s8, g_bxq8 + (b + 3) * s8 };
                        float o[4];
                        dot_q32_q8_x4(t->type, rb, yq, cols / 32, o);
                        for (int i = 0; i < 4; i++) Y[(size_t)(b + i) * ldy + r] = o[i];
                    }
                    if (b1 - b >= 2) {
                        int nl = b1 - b;
                        const q8_blk_t *yq[3];
                        float o[3];
                        for (int i = 0; i < nl; i++) yq[i] = g_bxq8 + (b + i) * s8;
                        dot_q32_q8_xn(nl, t->type, rb, yq, cols / 32, o);
                        for (int i = 0; i < nl; i++) Y[(size_t)(b + i) * ldy + r] = o[i];
                        b = b1;
                    }
                }
                for (; b < b1; b++)
                    Y[(size_t)b * ldy + r] = dot_row(t->type, kind, rb, g_bxq8 + b * s8, g_bxq8k + b * sk,
                                                     X + (size_t)b * ldx, cols, &fail);
            }
        }
    }
    if (fail) c->fail = 1;
}

// Y[b·ldy + r] = dot(W[r], X[b·ldx ...]) for b < nb (nb ≤ FG_BATCH) — each weight row is loaded once
// and multiplied with all nb inputs while it is still in cache (prompt processing)
static int matmul(tensor_t *t, const float *X, int ldx, float *Y, int ldy, int nb) {
    if (nb == 1) return matvec(t, X, Y);
    if (on_gpu(t)) {
        for (int b = 0; b < nb; b++)
            if (matvec(t, X + (size_t)b * ldx, Y + (size_t)b * ldy) != 0) return -1;
        return 0;
    }
    if (t->rp && nb <= RP_SMALL) {   // a few tokens: the generation kernels, several tokens per load
        matmul_rp_small(1, &t, X, ldx, &Y, &ldy, nb);
        return 0;
    }
    int cols = (int)t->ne[0];
    int64_t rows = 1;
    for (int i = 1; i < t->n_dims; i++) rows *= (int64_t)t->ne[i];
    uint64_t stride = row_stride(t->type, (uint64_t)cols);
    const uint8_t *raw = t->data;
    int kind = type_uses_q8(t->type, cols);
    size_t s8 = (size_t)g_max_cols / 32 + 1, sk = (size_t)g_max_cols / 256 + 1;
    {
        quant_loop_t lc = { X, ldx, kind, cols, s8, sk };
        FG_PAR_FOR(nb, 1, (static), quant_loop, &lc);
    }
#if defined(__AVX2__)
    // Q4_K / Q6_K with a real batch: unpack each row once, int8 GEMM with dpbusd. Not for the small
    // batches of speculative decoding (≤ RP_SMALL): the GEMM sums in another order, and the tiled
    // path below gives exactly the single-token result, so a checked token never differs from the
    // token generation would have produced
    if (kind == ACT_Q8K && (t->type == T_Q4_K || t->type == T_Q6_K) && nb > RP_SMALL) {
        gemm_kquant(t, cols, rows, g_bxq8k, sk, Y, ldy, nb);
        return 0;
    }
    if (kind == ACT_Q8 && gemm_q32_type(t->type) && nb > RP_SMALL) {
        gemm_q32(t, cols, rows, g_bxq8, s8, Y, ldy, nb);
        return 0;
    }
#endif
    // no integer kernel: dequantize the row once, then plain float dots with every input
    int deq = kind == ACT_F32 && t->type != T_F32 && t->type != T_F16 && t->type != T_BF16;
    int fail = 0;
    if (deq) {
        {
            deq_loop_t lc = { t, raw, stride, cols, X, ldx, Y, ldy, nb, 0 };
            FG_PAR_FOR(rows, 4, (static), deq_loop, &lc);
            if (lc.fail) fail = 1;
        }
    } else {
        // tiles: a block of rows × a group of inputs small enough to stay in L1, so every input is
        // loaded from cache once per row block instead of once per row
        int x4k = kind == ACT_Q8K && (t->type == T_Q4_K || t->type == T_Q6_K);
        int x4q = kind == ACT_Q8 && (t->type == T_Q8_0 || t->type == T_Q4_0 || t->type == T_Q5_0);
        size_t abytes = kind == ACT_Q8K ? (size_t)(cols / 256) * sizeof(q8k_blk_t)
                                        : (size_t)(cols / 32) * sizeof(q8_blk_t);
        int TT = (int)((24 * 1024) / (abytes ? abytes : 1)) & ~3;
        if (TT < 4) TT = 4;
        if (TT > nb) TT = nb;
        const int RB = 16;
        int64_t nblk = (rows + RB - 1) / RB;
        {
            tile_loop_t lc = { t, raw, stride, rows, cols, kind, RB, TT, x4k, x4q, s8, sk, X, ldx,
                Y, ldy, nb, 0 };
            FG_PAR_FOR(nblk, 1, (static), tile_loop, &lc);
            if (lc.fail) fail = 1;
        }
    }
    if (fail) {
        fprintf(stderr, "matmul: unsupported type %s in %s\n", type_name(t->type), t->name);
        return -1;
    }
    return 0;
}

// up to 4 matrices that read the same nb inputs (Q/K/V, gate/up): small batches on repacked weights
// of one type and width share one parallel loop, like matvec_multi; anything else goes one by one
static int matmul_multi(int n, tensor_t *const *t, const float *X, int ldx, float *const *Y,
                        const int *ldy, int nb) {
    int fuse = n <= 4 && nb > 1 && nb <= RP_SMALL;
    for (int i = 0; i < n && fuse; i++)
        fuse = t[i] && t[i]->rp && !on_gpu(t[i]) &&
               t[i]->type == t[0]->type && t[i]->ne[0] == t[0]->ne[0];
    if (fuse) { matmul_rp_small(n, t, X, ldx, Y, ldy, nb); return 0; }
    for (int i = 0; i < n; i++)
        if (t[i] && matmul(t[i], X, ldx, Y[i], ldy[i], nb) != 0) return -1;
    return 0;
}

// =========================================================================
// Basic ops: RMSNorm / GELU / RoPE / Softmax
// =========================================================================

// critical note: Gemma norm weights in GGUF already include the (+1) — multiply directly
static void rmsnorm_w(float *x, const float *w, int n, float eps) {
    double ss = 0.0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * x[i];
    float inv = (float)(1.0 / sqrt(ss / n + (double)eps));
    for (int i = 0; i < n; i++) x[i] = x[i] * inv * w[i];
}

static void rmsnorm_plain(float *x, int n, float eps) {
    double ss = 0.0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * x[i];
    float inv = (float)(1.0 / sqrt(ss / n + (double)eps));
    for (int i = 0; i < n; i++) x[i] *= inv;
}

static inline float gelu_f(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}

static inline float silu_f(float x) { return x / (1.0f + expf(-x)); }

// RoPE on the first n_rot dims of each head
//   neox=1: halves (Gemma/Qwen/Phi)   neox=0: adjacent pairs (Llama/Mistral)
// freq_scale: linear position scaling (1/factor) — large Gemma 3 models use it on global layers
// mscale: multiplies cos and sin (LongRoPE attention factor of the 128k Phi models, 1 elsewhere)
static void apply_rope(float *x, int total, int pos, int head_dim, int n_rot,
                       double base, double freq_scale, const float *freq_factors, int neox, float mscale) {
    int half = n_rot / 2;
    // the angles depend only on the position and the pair index, not on the head: compute once
    float cs[512], sn[512];
    if (half > 512) half = 512;
    for (int j = 0; j < half; j++) {
        double theta = (double)pos * freq_scale / pow(base, (double)(2 * j) / (double)n_rot);
        if (freq_factors) theta /= (double)freq_factors[j];
        cs[j] = (float)(cos(theta) * mscale);
        sn[j] = (float)(sin(theta) * mscale);
    }
    for (int ho = 0; ho + head_dim <= total; ho += head_dim) {
        for (int j = 0; j < half; j++) {
            float c = cs[j], s = sn[j];
            int i0 = neox ? ho + j : ho + 2 * j;
            int i1 = neox ? ho + j + half : ho + 2 * j + 1;
            float v0 = x[i0], v1 = x[i1];
            x[i0] = v0 * c - v1 * s;
            x[i1] = v0 * s + v1 * c;
        }
    }
}

static void softmax_inplace(float *s, int n) {
    float mx = -INFINITY;
    for (int i = 0; i < n; i++) if (s[i] > mx) mx = s[i];
    float sum = 0.0f;
    for (int i = 0; i < n; i++) { s[i] = expf(s[i] - mx); sum += s[i]; }
    if (sum > 0.0f) {
        float inv = 1.0f / sum;
        for (int i = 0; i < n; i++) s[i] *= inv;
    }
}

// -------------------------------------------------------------------------
// Attention for up to 4 query rows that share one KV head (the heads of a GQA group, and in a
// prompt batch also neighbouring tokens). Row r attends to positions st[r]..en[r] of the ring
// cache (slot = p % cap). Scores are computed 4 queries × 4 keys at a time and the value sum
// 4 rows × 16-32 values at a time, so every loaded vector feeds several FMAs instead of one.
// sb: scratch for 4 rows of scores, sld floats each (≥ max en − min st + 1).
// -------------------------------------------------------------------------
#if defined(__AVX2__) && defined(__FMA__)
// e^x for x ≤ 0 (softmax after subtracting the max), Cephes polynomial, rel. error ~1e-7;
// below -87 the result is exactly 0
static inline __m256 exp_neg_ps(__m256 x) {
    __m256 zero_mask = _mm256_cmp_ps(x, _mm256_set1_ps(-87.0f), _CMP_GT_OQ);
    x = _mm256_max_ps(x, _mm256_set1_ps(-87.0f));
    __m256 fx = _mm256_round_ps(_mm256_fmadd_ps(x, _mm256_set1_ps(1.44269504088896341f), _mm256_set1_ps(0.5f)),
                                _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
    x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693359375f), x);
    x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(-2.12194440e-4f), x);
    __m256 y = _mm256_set1_ps(1.9875691500E-4f);
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.3981999507E-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(8.3334519073E-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(4.1665795894E-2f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.6666665459E-1f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(5.0000001201E-1f));
    y = _mm256_fmadd_ps(y, _mm256_mul_ps(x, x), _mm256_add_ps(x, _mm256_set1_ps(1.0f)));
    __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvttps_epi32(fx), _mm256_set1_epi32(127)), 23);
    return _mm256_and_ps(_mm256_mul_ps(y, _mm256_castsi256_ps(e)), zero_mask);
}

// [Σa, Σb, Σc, Σd]
static inline __m128 hsum4_ps(__m256 a, __m256 b, __m256 c, __m256 d) {
    __m256 t = _mm256_hadd_ps(_mm256_hadd_ps(a, b), _mm256_hadd_ps(c, d));
    return _mm_add_ps(_mm256_castps256_ps128(t), _mm256_extractf128_ps(t, 1));
}
#endif

// Gated FFN activations. expf and tanhf cost tens of ns per value with MinGW's libm, a large part
// of each generated token on small models, so both go through one vectorized sigmoid.
#if defined(__AVX2__) && defined(__FMA__)
// 1/(1 + e^-x). With e = e^-|x|: 1/(1+e) for x >= 0 and e/(1+e) for x < 0, so the exponent never
// gets positive and cannot overflow.
static inline __m256 sigmoid_ps(__m256 x) {
    const __m256 one = _mm256_set1_ps(1.0f);
    __m256 e = exp_neg_ps(_mm256_or_ps(x, _mm256_set1_ps(-0.0f)));
    __m256 num = _mm256_blendv_ps(one, e, x);   // picks e where x is negative
    return _mm256_div_ps(num, _mm256_add_ps(one, e));
}
#endif

// g[i] = silu(g[i]) * u[i], silu(x) = x * sigmoid(x)
static void silu_mul(float *g, const float *u, int n) {
    int i = 0;
#if defined(__AVX2__) && defined(__FMA__)
    for (; i + 8 <= n; i += 8) {
        __m256 x = _mm256_loadu_ps(g + i);
        __m256 y = _mm256_mul_ps(x, sigmoid_ps(x));
        _mm256_storeu_ps(g + i, _mm256_mul_ps(y, _mm256_loadu_ps(u + i)));
    }
#endif
    for (; i < n; i++) g[i] = silu_f(g[i]) * u[i];
}

// g[i] = gelu(g[i]) * u[i]. (1 + tanh t) / 2 = sigmoid(2t), so gelu(x) = x * sigmoid(2t) with the
// t of gelu_f; for negative x this also keeps the digits that 1 + tanh(t) cancels.
static void gelu_mul(float *g, const float *u, int n) {
    int i = 0;
#if defined(__AVX2__) && defined(__FMA__)
    const __m256 c1 = _mm256_set1_ps(2.0f * 0.7978845608028654f);
    const __m256 c3 = _mm256_set1_ps(2.0f * 0.7978845608028654f * 0.044715f);
    for (; i + 8 <= n; i += 8) {
        __m256 x = _mm256_loadu_ps(g + i);
        __m256 t2 = _mm256_mul_ps(x, _mm256_fmadd_ps(c3, _mm256_mul_ps(x, x), c1));
        __m256 y = _mm256_mul_ps(x, sigmoid_ps(t2));
        _mm256_storeu_ps(g + i, _mm256_mul_ps(y, _mm256_loadu_ps(u + i)));
    }
#endif
    for (; i < n; i++) g[i] = gelu_f(g[i]) * u[i];
}

// softmax of s[0..n) in place (vectorized exp)
static void softmax_vec(float *s, int n) {
#if defined(__AVX2__) && defined(__FMA__)
    __m256 vm = _mm256_set1_ps(-INFINITY);
    int i = 0;
    for (; i + 8 <= n; i += 8) vm = _mm256_max_ps(vm, _mm256_loadu_ps(s + i));
    float mx = -INFINITY, tmp[8];
    _mm256_storeu_ps(tmp, vm);
    for (int j = 0; j < 8; j++) if (tmp[j] > mx) mx = tmp[j];
    for (; i < n; i++) if (s[i] > mx) mx = s[i];
    __m256 vmx = _mm256_set1_ps(mx), vs = _mm256_setzero_ps();
    for (i = 0; i + 8 <= n; i += 8) {
        __m256 e = exp_neg_ps(_mm256_sub_ps(_mm256_loadu_ps(s + i), vmx));
        _mm256_storeu_ps(s + i, e);
        vs = _mm256_add_ps(vs, e);
    }
    float sum = hsum_ps(vs);
    for (; i < n; i++) { s[i] = expf(s[i] - mx); sum += s[i]; }
    if (sum > 0.0f) {
        __m256 vi = _mm256_set1_ps(1.0f / sum);
        for (i = 0; i + 8 <= n; i += 8) _mm256_storeu_ps(s + i, _mm256_mul_ps(_mm256_loadu_ps(s + i), vi));
        for (; i < n; i++) s[i] *= 1.0f / sum;
    }
#else
    softmax_inplace(s, n);
#endif
}

#if defined(__AVX2__) && defined(__FMA__)
#if defined(__AVX512VL__)
#define ATT_QK 4                      // queries per QK step (16 accumulators: needs 32 registers)
#define ATT_VW 4                      // vectors of 8 values per row in the value sum
#else
#define ATT_QK 2
#define ATT_VW 2
#endif

// NQ queries × 4 keys → s[r·sld + j] = scale · q_r·k_j
static inline __attribute__((always_inline))
void att_qk_kern(const int NQ, const float *const *q, const float *const *kp, int nk, int hd,
                 float scale, float *s, int sld) {
    __m256 a[4][4];
    for (int r = 0; r < NQ; r++) for (int j = 0; j < 4; j++) a[r][j] = _mm256_setzero_ps();
    for (int i = 0; i < hd; i += 8) {
        __m256 k[4];
        for (int j = 0; j < 4; j++) k[j] = _mm256_loadu_ps(kp[j] + i);
        for (int r = 0; r < NQ; r++) {
            __m256 qv = _mm256_loadu_ps(q[r] + i);
            for (int j = 0; j < 4; j++) a[r][j] = _mm256_fmadd_ps(qv, k[j], a[r][j]);
        }
    }
    for (int r = 0; r < NQ; r++) {
        float o[4];
        _mm_storeu_ps(o, _mm_mul_ps(hsum4_ps(a[r][0], a[r][1], a[r][2], a[r][3]), _mm_set1_ps(scale)));
        for (int j = 0; j < nk; j++) s[r * sld + j] = o[j];
    }
}

// rows o[r][c .. c + 8·ATT_VW) = Σ_p s[r][p] · V[p][c ..]
static inline __attribute__((always_inline))
void att_v_kern(const int NQ, float *const *o, int c, const float *s, int sld, int n,
                const float *cv, int kv_dim, int kvo, int cap, int lo) {
    __m256 a[4][ATT_VW];
    for (int r = 0; r < NQ; r++) for (int v = 0; v < ATT_VW; v++) a[r][v] = _mm256_setzero_ps();
    int slot = lo % cap;
    for (int i = 0; i < n; i++) {
        const float *pv = cv + (size_t)slot * kv_dim + kvo + c;
        if (++slot == cap) slot = 0;
        __m256 x[ATT_VW];
        for (int v = 0; v < ATT_VW; v++) x[v] = _mm256_loadu_ps(pv + 8 * v);
        for (int r = 0; r < NQ; r++) {
            __m256 w = _mm256_broadcast_ss(s + r * sld + i);
            for (int v = 0; v < ATT_VW; v++) a[r][v] = _mm256_fmadd_ps(w, x[v], a[r][v]);
        }
    }
    for (int r = 0; r < NQ; r++)
        for (int v = 0; v < ATT_VW; v++) _mm256_storeu_ps(o[r] + c + 8 * v, a[r][v]);
}
#endif

static void attn_rows(int nr, const float *const *q, float *const *o, const int *st, const int *en,
                      const float *ck, const float *cv, int kv_dim, int kvo, int cap, int hd,
                      float scale, float *sb, int sld) {
#if defined(__AVX2__) && defined(__FMA__)
    if (hd % (8 * ATT_VW) == 0) {
        int lo = st[0], hi = en[0];
        for (int r = 1; r < nr; r++) { if (st[r] < lo) lo = st[r]; if (en[r] > hi) hi = en[r]; }
        int n = hi - lo + 1;
        // scores for the union range [lo, hi]; ATT_QK queries at a time (missing rows repeat row 0)
        for (int r0 = 0; r0 < nr; r0 += ATT_QK) {
            const float *qq[4];
            for (int r = 0; r < ATT_QK; r++) qq[r] = q[r0 + r < nr ? r0 + r : r0];
            for (int p = lo; p <= hi; p += 4) {
                int nk = hi - p + 1 < 4 ? hi - p + 1 : 4;
                const float *kp[4];
                for (int j = 0; j < 4; j++) kp[j] = ck + (size_t)((p + (j < nk ? j : 0)) % cap) * kv_dim + kvo;
                float *s = sb + (size_t)r0 * sld + (p - lo);
                // padded rows land in the unused rows of sb (it always has 4)
                if (nr - r0 == 1) att_qk_kern(1, qq, kp, nk, hd, scale, s, sld);
                else              att_qk_kern(ATT_QK, qq, kp, nk, hd, scale, s, sld);
            }
        }
        // softmax on each row's own range, zero outside it
        for (int r = 0; r < nr; r++) {
            float *s = sb + (size_t)r * sld;
            for (int i = 0; i < st[r] - lo; i++) s[i] = 0.0f;
            softmax_vec(s + (st[r] - lo), en[r] - st[r] + 1);
            for (int i = en[r] - lo + 1; i < n; i++) s[i] = 0.0f;
        }
        for (int c = 0; c < hd; c += 8 * ATT_VW) {
            switch (nr) {
            case 4:  att_v_kern(4, o, c, sb, sld, n, cv, kv_dim, kvo, cap, lo); break;
            case 3:  att_v_kern(3, o, c, sb, sld, n, cv, kv_dim, kvo, cap, lo); break;
            case 2:  att_v_kern(2, o, c, sb, sld, n, cv, kv_dim, kvo, cap, lo); break;
            default: att_v_kern(1, o, c, sb, sld, n, cv, kv_dim, kvo, cap, lo); break;
            }
        }
        return;
    }
#endif
    for (int r = 0; r < nr; r++) {
        float *s = sb + (size_t)r * sld;
        int m = en[r] - st[r] + 1;
        for (int p = st[r]; p <= en[r]; p++)
            s[p - st[r]] = dot_f32v(q[r], ck + (size_t)(p % cap) * kv_dim + kvo, hd) * scale;
        softmax_vec(s, m);
        memset(o[r], 0, hd * sizeof(float));
        for (int p = st[r]; p <= en[r]; p++) {
            const float *pv = cv + (size_t)(p % cap) * kv_dim + kvo;
            float w = s[p - st[r]];
            for (int i = 0; i < hd; i++) o[r][i] += w * pv[i];
        }
    }
}

static int argmax_f(const float *v, int n) {
    int best = 0; float bv = -INFINITY;
    for (int i = 0; i < n; i++) if (v[i] > bv) { bv = v[i]; best = i; }
    return best;
}

static uint64_t rng_next(uint64_t *s) { // xorshift64*
    uint64_t x = *s;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *s = x;
    return x * 0x2545F4914F6CDD1DULL;
}

// =========================================================================
// TurboQuant — quantized KV cache (Google Research 2025, arXiv 2504.19874):
// a random Hadamard rotation (orthogonal — preserves dot products) makes the coordinate
// distribution near-Gaussian and concentrated, then an optimal Lloyd-Max quantizer per coordinate.
// keys K = 4-bit and values V = 2-bit + one f32 scale per head slice
// → cache memory ≈ one tenth of f32, no training and negligible accuracy loss.
// Enable: FASTGGUF_KV=turbo — requires head_dim to be a power of 2 (otherwise stays f32 automatically)
// =========================================================================

#define KVQ_MAX_HD 1024
static float g_kvq_sign[KVQ_MAX_HD]; // rotation signs ±1 — fixed seed, always the same rotation
static int g_kvq_ready = 0;

// optimal Lloyd-Max centroids for a Gaussian N(0,1)
static const float kvq_c4[16] = {
    -2.7326f, -2.0690f, -1.6181f, -1.2562f, -0.9424f, -0.6568f, -0.3881f, -0.1284f,
     0.1284f,  0.3881f,  0.6568f,  0.9424f,  1.2562f,  1.6181f,  2.0690f,  2.7326f };
static const float kvq_c2[4] = { -1.5104f, -0.4528f, 0.4528f, 1.5104f };

// record size of one head slice in the cache: f32 scale + packed codes
#define KVQ_REC(hd, bits) (4 + (hd) * (bits) / 8)

static int g_kvq_norot = 0; // debug: FASTGGUF_KV_NOROT=1 disables the rotation (raw quantization)

static void kvq_init(void) {
    if (g_kvq_ready) return;
    uint64_t s = 0x243F6A8885A308D3ULL;
    for (int i = 0; i < KVQ_MAX_HD; i++)
        g_kvq_sign[i] = (rng_next(&s) >> 63) ? 1.0f : -1.0f;
    const char *nr = getenv("FASTGGUF_KV_NOROT");
    g_kvq_norot = nr && *nr == '1';
    g_kvq_ready = 1;
}

// fast in-place Walsh-Hadamard transform (n power of 2), divided by sqrt(n) — orthogonal
static void kvq_fwht(float *x, int n) {
    for (int len = 1; len < n; len <<= 1)
        for (int i = 0; i < n; i += len << 1)
            for (int j = i; j < i + len; j++) {
                float a = x[j], b = x[j + len];
                x[j] = a + b;
                x[j + len] = a - b;
            }
    float inv = 1.0f / sqrtf((float)n);
    for (int i = 0; i < n; i++) x[i] *= inv;
}

// R·x = H(D·x)/sqrt(n): random sign flip then Hadamard
static void kvq_rotate(float *x, int n) {
    if (g_kvq_norot) return;
    for (int i = 0; i < n; i++) x[i] *= g_kvq_sign[i];
    kvq_fwht(x, n);
}

// inverse: R⁻¹·y = D·(H(y)/sqrt(n)) — since H is symmetric and H² = n·I
static void kvq_unrotate(float *x, int n) {
    if (g_kvq_norot) return;
    kvq_fwht(x, n);
    for (int i = 0; i < n; i++) x[i] *= g_kvq_sign[i];
}

// nearest centroid — boundaries are midpoints between neighbouring centroids
static inline int kvq_enc4(float u) {
    int c = 0;
    while (c < 15 && u > (kvq_c4[c] + kvq_c4[c + 1]) * 0.5f) c++;
    return c;
}
static inline int kvq_enc2(float u) {
    int c = 0;
    while (c < 3 && u > (kvq_c2[c] + kvq_c2[c + 1]) * 0.5f) c++;
    return c;
}

// quantize a head slice (after rotation):
// bits=8: linear int8 with absmax scale (~0.4% error — for models with huge attention scores like Qwen)
// bits=4/2: scale = RMS then nearest Lloyd-Max centroid per value
static void kvq_quant_slice(const float *x, int hd, uint8_t *rec, int bits) {
    if (bits == 8) {
        float amax = 0.0f;
        for (int i = 0; i < hd; i++) if (fabsf(x[i]) > amax) amax = fabsf(x[i]);
        float s = amax / 127.0f;
        memcpy(rec, &s, 4);
        int8_t *q = (int8_t *)(rec + 4);
        float inv = s > 0.0f ? 1.0f / s : 0.0f;
        for (int i = 0; i < hd; i++) q[i] = (int8_t)lrintf(x[i] * inv);
        return;
    }
    float ss = 0.0f;
    for (int i = 0; i < hd; i++) ss += x[i] * x[i];
    float s = sqrtf(ss / (float)hd);
    memcpy(rec, &s, 4);
    uint8_t *q = rec + 4;
    float inv = s > 0.0f ? 1.0f / s : 0.0f;
    if (bits == 4) {
        for (int i = 0; i < hd; i += 2)
            q[i >> 1] = (uint8_t)(kvq_enc4(x[i] * inv) | (kvq_enc4(x[i + 1] * inv) << 4));
    } else {
        for (int i = 0; i < hd; i += 4)
            q[i >> 2] = (uint8_t)( kvq_enc2(x[i] * inv)
                                 | (kvq_enc2(x[i + 1] * inv) << 2)
                                 | (kvq_enc2(x[i + 2] * inv) << 4)
                                 | (kvq_enc2(x[i + 3] * inv) << 6));
    }
}

// q·k̂ for a quantized key slice (bits = 8 or 4)
static float kvq_dot_k(const float *qh, const uint8_t *rec, int hd, int bits) {
    float s;
    memcpy(&s, rec, 4);
    float acc = 0.0f;
    if (bits == 8) {
        const int8_t *q = (const int8_t *)(rec + 4);
        for (int i = 0; i < hd; i++) acc += qh[i] * (float)q[i];
    } else {
        const uint8_t *q = rec + 4;
        for (int i = 0; i < hd; i += 2) {
            uint8_t b = q[i >> 1];
            acc += qh[i] * kvq_c4[b & 0xF] + qh[i + 1] * kvq_c4[b >> 4];
        }
    }
    return acc * s;
}

// oh += w·v̂ for a quantized value slice (bits = 8, 4 or 2)
static void kvq_axpy_v(float *oh, float w, const uint8_t *rec, int hd, int bits) {
    float s;
    memcpy(&s, rec, 4);
    const uint8_t *q = rec + 4;
    float ws = w * s;
    if (bits == 8) {
        const int8_t *q8 = (const int8_t *)q;
        for (int i = 0; i < hd; i++) oh[i] += ws * (float)q8[i];
    } else if (bits == 4) {
        for (int i = 0; i < hd; i += 2) {
            uint8_t b = q[i >> 1];
            oh[i]     += ws * kvq_c4[b & 0xF];
            oh[i + 1] += ws * kvq_c4[b >> 4];
        }
    } else {
        for (int i = 0; i < hd; i += 4) {
            uint8_t b = q[i >> 2];
            oh[i]     += ws * kvq_c2[b & 3];
            oh[i + 1] += ws * kvq_c2[(b >> 2) & 3];
            oh[i + 2] += ws * kvq_c2[(b >> 4) & 3];
            oh[i + 3] += ws * kvq_c2[b >> 6];
        }
    }
}

// decode a whole slice (selftest)
static void kvq_dequant_slice(const uint8_t *rec, float *out, int hd, int bits) {
    float s;
    memcpy(&s, rec, 4);
    const uint8_t *q = rec + 4;
    if (bits == 8) {
        const int8_t *q8 = (const int8_t *)q;
        for (int i = 0; i < hd; i++) out[i] = s * (float)q8[i];
    } else if (bits == 4) {
        for (int i = 0; i < hd; i += 2) {
            uint8_t b = q[i >> 1];
            out[i] = s * kvq_c4[b & 0xF];
            out[i + 1] = s * kvq_c4[b >> 4];
        }
    } else {
        for (int i = 0; i < hd; i += 4) {
            uint8_t b = q[i >> 2];
            out[i]     = s * kvq_c2[b & 3];
            out[i + 1] = s * kvq_c2[(b >> 2) & 3];
            out[i + 2] = s * kvq_c2[(b >> 4) & 3];
            out[i + 3] = s * kvq_c2[b >> 6];
        }
    }
}

// =========================================================================
// Tokenizer — SentencePiece (SPM) or GPT-2 BPE, greedy longest-prefix with a hash map
// =========================================================================

// supported chat templates
enum { TMPL_GEMMA, TMPL_CHATML, TMPL_MISTRAL, TMPL_LLAMA3, TMPL_GEMMA4, TMPL_PHI3, TMPL_PHI4 };
static const char *tmpl_names[] = { "gemma", "chatml", "mistral", "llama3", "gemma4", "phi3", "phi4" };

typedef struct {
    char **tokens;
    int n_tokens;
    uint32_t *map;       // open addressing: map[i] = token_id + 1 (0 = empty)
    size_t map_cap;      // power of 2
    int bos_id;
    int stop_ids[8];
    int n_stops;
    int byte_tok[256];   // SPM: <0xXX> → id (or -1)
    int is_bpe;          // 1 = GPT-2 BPE (Qwen), 0 = SentencePiece (Gemma/Mistral)
    int add_bos;
    int tmpl;            // TMPL_*
    int tmpl_nl;         // TMPL_PHI3: newline after each role tag and <|end|> (Phi-3/3.5), not in Phi-4-mini
    int tmpl_nothink;    // TMPL_GEMMA4: the reply starts with an empty thought channel (what the template writes
                         // when thinking is off); without it the model writes one itself, starting with "thought"
    int tmpl_effort;     // TMPL_CHATML: Qwen 4's template, with a reasoning effort turn, see tmpl_qwen4
    const char *effort;  // with tmpl_effort: "off" (answers directly), "low", "high" or "xhigh" (thinks first)
    int think_end;       // id of </think> (or -1): where the thoughts end and the answer starts
    const int *ttype;    // tokenizer.ggml.token_type (may be NULL)
    size_t ttype_n;
    uint16_t byte_cp[256];   // BPE: byte → codepoint (GPT-2 map)
    int16_t  cp_byte[512];   // BPE: codepoint → byte (or -1)
    // how text becomes tokens (tok_encode): the model's own algorithm when the file carries what it
    // needs — BPE merges or SentencePiece scores — otherwise the old greedy longest match
    int mode;                // TOK_GREEDY / TOK_BPE / TOK_BPE_CHARS / TOK_SPM
    int pre;                 // TOK_BPE: pre-tokenizer rules, PRE_*
    int ignore_merges;       // Llama 3: a whole pre-token that is in the vocab is taken as is
    int space_prefix;        // TOK_SPM: text after a special token starts with a space (Phi-3 template)
    char pre_name[32];
    struct tok_merge *merges; // BPE: (left, right) → rank + merged token, open addressing
    size_t merges_cap;        // power of 2
    int byte_id[256];        // TOK_BPE: token of each byte's mapped character
    const float *scores;     // TOK_SPM: score of every piece (higher merges first)
    int *ud;                 // user-defined tokens (matched in the text first), by first byte, longest first
    int ud_first[257];       // ud[ud_first[b] .. ud_first[b + 1]) start with byte b
} tok_t;

enum { TOK_GREEDY, TOK_BPE, TOK_BPE_CHARS, TOK_SPM };
enum { PRE_GPT2, PRE_LLAMA3, PRE_QWEN2, PRE_QWEN35, PRE_GPT4O };
typedef struct tok_merge { uint32_t l1; uint32_t r; int32_t rank, id; } tok_merge_t;   // l1 = left + 1, 0 = empty

// GPT-2 map: printable bytes stay as-is, the rest are shifted to 256+
static void bpe_byte_maps(tok_t *t) {
    int n = 0;
    for (int i = 0; i < 512; i++) t->cp_byte[i] = -1;
    for (int b = 0; b < 256; b++) {
        int keep = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
        int cp = keep ? b : 256 + n++;
        t->byte_cp[b] = (uint16_t)cp;
        t->cp_byte[cp] = (int16_t)b;
    }
}

// decodes the first UTF-8 codepoint — returns the number of bytes consumed
static int utf8_decode(const char *s, unsigned *cp) {
    uint8_t c = (uint8_t)s[0];
    if (c < 0x80) { *cp = c; return 1; }
    if ((c >> 5) == 6 && (s[1] & 0xC0) == 0x80) {
        *cp = ((unsigned)(c & 0x1F) << 6) | (s[1] & 0x3F);
        return 2;
    }
    if ((c >> 4) == 14 && (s[1] & 0xC0) == 0x80 && (s[2] & 0xC0) == 0x80) {
        *cp = ((unsigned)(c & 0x0F) << 12) | ((unsigned)(s[1] & 0x3F) << 6) | (s[2] & 0x3F);
        return 3;
    }
    if ((c >> 3) == 30 && (s[1] & 0xC0) == 0x80 && (s[2] & 0xC0) == 0x80 && (s[3] & 0xC0) == 0x80) {
        *cp = ((unsigned)(c & 0x07) << 18) | ((unsigned)(s[1] & 0x3F) << 12)
            | ((unsigned)(s[2] & 0x3F) << 6) | (s[3] & 0x3F);
        return 4;
    }
    *cp = c; return 1;
}

static uint64_t fnv1a(const char *s, size_t n) {
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; i++) { h ^= (uint8_t)s[i]; h *= 1099511628211ULL; }
    return h;
}

static void tok_map_put(tok_t *t, int id) {
    const char *s = t->tokens[id];
    size_t n = strlen(s);
    uint64_t h = fnv1a(s, n);
    size_t i = h & (t->map_cap - 1);
    while (t->map[i]) i = (i + 1) & (t->map_cap - 1);
    t->map[i] = (uint32_t)id + 1;
}

static int tok_lookup(tok_t *t, const char *s, size_t n) {
    uint64_t h = fnv1a(s, n);
    size_t i = h & (t->map_cap - 1);
    while (t->map[i]) {
        int id = (int)t->map[i] - 1;
        const char *ts = t->tokens[id];
        if (strlen(ts) == n && memcmp(ts, s, n) == 0) return id;
        i = (i + 1) & (t->map_cap - 1);
    }
    return -1;
}

#define TOKEN_TYPE_CONTROL 3

static int tok_is_control(const tok_t *t, int id) {
    return t->ttype && id >= 0 && id < (int)t->ttype_n && t->ttype[id] == TOKEN_TYPE_CONTROL;
}

static void add_stop_any(tok_t *t, int id) {
    if (id < 0) return;
    for (int i = 0; i < t->n_stops; i++)
        if (t->stop_ids[i] == id) return;
    if (t->n_stops < (int)(sizeof(t->stop_ids) / sizeof(t->stop_ids[0])))
        t->stop_ids[t->n_stops++] = id;
}

static void add_stop(tok_t *t, int id) {
    if (id < 0) return;
    // a token found by text lookup is accepted only if it is CONTROL — otherwise it may be ordinary text in the vocab
    if (t->ttype && id < (int)t->ttype_n && t->ttype[id] != TOKEN_TYPE_CONTROL) return;
    add_stop_any(t, id);
}

#define TOKEN_TYPE_NORMAL 1
#define TOKEN_TYPE_USER_DEFINED 4

// may typed text turn into this token? Only ordinary pieces: control tokens (<|im_end|>, <end_of_turn>)
// are added by the template, by id, so the user cannot break the template by typing them; without
// token types in the file, anything shaped like a special token is kept out the same way
static int tok_normal(const tok_t *t, int id) {
    if (id < 0 || id >= t->n_tokens) return 0;
    if (t->ttype && id < (int)t->ttype_n) return t->ttype[id] == TOKEN_TYPE_NORMAL;
    const char *w = t->tokens[id];
    size_t n = strlen(w);
    return !(n >= 2 && w[0] == '<' && w[n - 1] == '>');
}

static const tok_merge_t *tok_merge_find(const tok_t *t, int l, int r) {
    uint64_t key = ((uint64_t)(uint32_t)l << 32) | (uint32_t)r;
    size_t h = (size_t)((key * 0x9E3779B97F4A7C15ULL) >> 32) & (t->merges_cap - 1);
    while (t->merges[h].l1) {
        if (t->merges[h].l1 == (uint32_t)l + 1 && t->merges[h].r == (uint32_t)r) return &t->merges[h];
        h = (h + 1) & (t->merges_cap - 1);
    }
    return NULL;
}

// BPE merge table from tokenizer.ggml.merges ("left right", in priority order): the rank of a
// pair is its line number, the result is the token left+right. Merges whose parts or result are not
// in the vocab, or whose result is not an ordinary piece, are left out
static int tok_build_merges(tok_t *t, const kv_t *mk) {
    size_t n = mk->sarr_n, cap = 16;
    while (cap < n * 2 + 2) cap <<= 1;
    t->merges = (tok_merge_t *)calloc(cap, sizeof(tok_merge_t));
    if (!t->merges) return -1;
    t->merges_cap = cap;
    char tmp[512];
    for (size_t i = 0; i < n; i++) {
        const char *s = mk->sarr[i];
        const char *sp = s ? strchr(s, ' ') : NULL;
        if (!sp || sp == s || !sp[1]) continue;
        size_t la = (size_t)(sp - s), lb = strlen(sp + 1);
        if (la + lb >= sizeof(tmp)) continue;
        int a = tok_lookup(t, s, la), b = tok_lookup(t, sp + 1, lb);
        if (a < 0 || b < 0) continue;
        memcpy(tmp, s, la);
        memcpy(tmp + la, sp + 1, lb);
        int c = tok_lookup(t, tmp, la + lb);
        if (c < 0 || !tok_normal(t, c)) continue;
        uint64_t key = ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
        size_t h = (size_t)((key * 0x9E3779B97F4A7C15ULL) >> 32) & (cap - 1);
        while (t->merges[h].l1 && !(t->merges[h].l1 == (uint32_t)a + 1 && t->merges[h].r == (uint32_t)b))
            h = (h + 1) & (cap - 1);
        if (!t->merges[h].l1) {   // the first (lowest-ranked) occurrence of a pair wins
            t->merges[h].l1 = (uint32_t)a + 1;
            t->merges[h].r = (uint32_t)b;
            t->merges[h].rank = (int32_t)i;
            t->merges[h].id = c;
        }
    }
    return 0;
}

static char **g_ud_sort_tokens;   // tok_build_ud's qsort only (runs once, at load)
static int ud_cmp(const void *a, const void *b) {
    const char *x = g_ud_sort_tokens[*(const int *)a], *y = g_ud_sort_tokens[*(const int *)b];
    int fx = (uint8_t)x[0], fy = (uint8_t)y[0];
    if (fx != fy) return fx - fy;
    size_t lx = strlen(x), ly = strlen(y);
    return lx != ly ? (lx > ly ? -1 : 1) : strcmp(x, y);
}

// User-defined tokens (type 4: Qwen's <tool_call>, Gemma's runs of spaces/newlines/tabs and tags) are
// found in the raw text before the merges run, as llama.cpp and HF tokenizers do
static void tok_build_ud(tok_t *t) {
    int n = 0;
    for (int i = 0; t->ttype && i < t->n_tokens && i < (int)t->ttype_n; i++)
        n += t->ttype[i] == TOKEN_TYPE_USER_DEFINED && t->tokens[i] && t->tokens[i][0];
    if (!n) return;
    t->ud = (int *)malloc((size_t)n * sizeof(int));
    if (!t->ud) return;
    int k = 0;
    for (int i = 0; i < t->n_tokens && i < (int)t->ttype_n; i++)
        if (t->ttype[i] == TOKEN_TYPE_USER_DEFINED && t->tokens[i] && t->tokens[i][0]) t->ud[k++] = i;
    g_ud_sort_tokens = t->tokens;
    qsort(t->ud, (size_t)n, sizeof(int), ud_cmp);
    for (int b = 0, j = 0; b <= 256; b++) {
        while (j < n && (uint8_t)t->tokens[t->ud[j]][0] < b) j++;
        t->ud_first[b] = j;
    }
    t->ud_first[256] = n;
}

// the pre-tokenizer rules for a tokenizer.ggml.pre value, under the names llama.cpp uses; *whole: a piece that
// is a token as it stands is not merged. -1: unknown name
static int pre_from_name(const char *n, int *whole) {
    static const struct { const char *name; int pre, whole; } tab[] = {
        { "llama-bpe", PRE_LLAMA3, 1 }, { "llama3", PRE_LLAMA3, 1 }, { "llama-v3", PRE_LLAMA3, 1 },
        { "falcon3", PRE_LLAMA3, 1 }, { "falcon-h1", PRE_LLAMA3, 1 }, { "pixtral", PRE_LLAMA3, 1 },
        { "midm-2.0", PRE_LLAMA3, 1 }, { "lfm2", PRE_LLAMA3, 1 },
        { "smaug-bpe", PRE_LLAMA3, 0 }, { "dbrx", PRE_LLAMA3, 0 },          // dbrx: also Phi-4
        { "qwen2", PRE_QWEN2, 0 }, { "deepseek-r1-qwen", PRE_QWEN2, 0 }, { "kormo", PRE_QWEN2, 0 },
        { "f2llmv2", PRE_QWEN2, 0 }, { "megrez", PRE_QWEN2, 0 }, { "stablelm2", PRE_QWEN2, 0 },
        { "qwen35", PRE_QWEN35, 0 }, { "qwen4", PRE_QWEN35, 1 },
        { "gpt-4o", PRE_GPT4O, 0 }, { "llama4", PRE_GPT4O, 0 },             // gpt-4o: also Phi-4-mini
        { "gpt-2", PRE_GPT2, 0 }, { "phi-2", PRE_GPT2, 0 }, { "olmo", PRE_GPT2, 0 }, { "mpt", PRE_GPT2, 0 },
        { "exaone4", PRE_GPT2, 0 },
    };
    for (size_t i = 0; i < sizeof(tab) / sizeof(tab[0]); i++)
        if (strcmp(n, tab[i].name) == 0) { *whole = tab[i].whole; return tab[i].pre; }
    return -1;
}

// Does this Gemma 4 chat template open the reply with an empty thought channel? The larger models' templates do
// when thinking is off; a template that never writes it is for a model that answers directly.
// The newline is normally written as an escape (a backslash and an n) inside a template string
static int tmpl_empty_thought(const char *tmpl) {
    return tmpl && (strstr(tmpl, "<|channel>thought\\n<channel|>") || strstr(tmpl, "<|channel>thought\n<channel|>"));
}

// Qwen 4's ChatML: a system turn that sets the reasoning effort comes first, and every reply opens with <think>.
// With the effort off the template closes it right away, which is what we write: </think> is a control token, so
// the thoughts would otherwise run into the answer. Qwen 3 and 3.5 templates have no effort line and stay as they are
static int tmpl_qwen4(const char *tmpl) {
    return tmpl && strstr(tmpl, "Reasoning effort is set to ") && strstr(tmpl, "</think>");
}

// --think: the reasoning effort for templates that have one (Qwen 4). "off" answers directly, as before;
// the others are the template's own values. Other models ignore it
static const char *g_think = "off";
static const char *think_names[] = { "off", "low", "high", "xhigh" };

// the stored name for a valid effort, or NULL
static const char *think_value(const char *v) {
    for (int i = 0; i < 4; i++)
        if (v && strcmp(v, think_names[i]) == 0) return think_names[i];
    return NULL;
}

// does this tokenizer think before it answers? (only a template with an effort turn, and not "off")
static int tok_thinks(const tok_t *t) {
    return t->tmpl_effort && t->effort && strcmp(t->effort, "off") != 0 && t->think_end >= 0;
}

static int tok_load(tok_t *t, gguf_t *g) {
    memset(t, 0, sizeof(*t));
    kv_t *kv = kv_find(g, "tokenizer.ggml.tokens");
    if (!kv || kv->kind != KV_STR_ARR) {
        fprintf(stderr, "tokenizer.ggml.tokens not found\n");
        return -1;
    }
    t->tokens = kv->sarr;
    t->n_tokens = (int)kv->sarr_n;

    // tokenizer type: "gpt2" = BPE (Qwen), "llama" = SentencePiece (Gemma/Mistral)
    kv_t *tm = kv_find(g, "tokenizer.ggml.model");
    t->is_bpe = tm && tm->kind == KV_STR && strcmp(tm->str, "gpt2") == 0;
    if (t->is_bpe) bpe_byte_maps(t);

    kv_t *tt = kv_find(g, "tokenizer.ggml.token_type");
    if (tt && tt->kind == KV_INT_ARR) { t->ttype = tt->iarr; t->ttype_n = tt->iarr_n; }

    t->map_cap = 1;
    while (t->map_cap < (size_t)t->n_tokens * 2) t->map_cap <<= 1;
    t->map = (uint32_t *)calloc(t->map_cap, sizeof(uint32_t));
    for (int i = 0; i < t->n_tokens; i++) tok_map_put(t, i);

    t->bos_id = (int)kv_num(g, "tokenizer.ggml.bos_token_id", -1);
    if (t->bos_id < 0) t->bos_id = tok_lookup(t, "<bos>", 5);
    t->add_bos = (int)kv_num(g, "tokenizer.ggml.add_bos_token", t->is_bpe ? 0 : 1);
    if (t->bos_id < 0) t->add_bos = 0;

    int eos = (int)kv_num(g, "tokenizer.ggml.eos_token_id", -1);
    if (eos >= 0) t->stop_ids[t->n_stops++] = eos; // from metadata: always accepted
    add_stop(t, tok_lookup(t, "<eos>", 5));
    add_stop(t, tok_lookup(t, "<end_of_turn>", 13));
    add_stop(t, tok_lookup(t, "<turn|>", 7));        // Gemma 4
    add_stop(t, tok_lookup(t, "<|im_end|>", 10));
    add_stop(t, tok_lookup(t, "<|eot_id|>", 10));
    add_stop(t, tok_lookup(t, "<|endoftext|>", 13));
    add_stop(t, tok_lookup(t, "</s>", 4));

    for (int i = 0; i < 256; i++) t->byte_tok[i] = -1;
    if (!t->is_bpe) {
        for (int i = 0; i < t->n_tokens; i++) {
            const char *s = t->tokens[i];
            unsigned int b;
            if (strlen(s) == 6 && sscanf(s, "<0x%02X>", &b) == 1) t->byte_tok[b & 0xFF] = i;
        }
    }

    // the model's own tokenization when the file has what it needs: BPE merges (Qwen, Llama 3, Phi-4,
    // Gemma 4) or SentencePiece scores (Gemma 3, Mistral, Phi-3). Greedy longest match is only a fallback:
    // it produces pieces the model never saw in training ("trailing" as trail|ing instead of tr|ailing).
    // FASTGGUF_TOKENIZER=greedy brings the old behaviour back (a safety switch)
    const char *tenv = getenv("FASTGGUF_TOKENIZER");
    int greedy = tenv && strcmp(tenv, "greedy") == 0;
    kv_t *mk = kv_find(g, "tokenizer.ggml.merges");
    kv_t *sk = kv_find(g, "tokenizer.ggml.scores");
    int has_merges = mk && mk->kind == KV_STR_ARR && mk->sarr_n > 0;
    int is_gemma4 = tm && tm->kind == KV_STR && strcmp(tm->str, "gemma4") == 0;
    t->mode = TOK_GREEDY;
    if (!greedy && t->is_bpe && has_merges) {
        kv_t *pk = kv_find(g, "tokenizer.ggml.pre");
        const char *pre = (pk && pk->kind == KV_STR) ? pk->str : "default";
        if (strcmp(pre, "default") == 0) {   // older files do not say which rules apply: recognize the family
            kv_t *ak = kv_find(g, "general.architecture");
            if (tok_lookup(t, "<|begin_of_text|>", 17) >= 0) pre = "llama-bpe";
            else if (ak && ak->kind == KV_STR && strncmp(ak->str, "qwen", 4) == 0) pre = "qwen2";
        }
        snprintf(t->pre_name, sizeof(t->pre_name), "%s", pre);
        t->pre = pre_from_name(pre, &t->ignore_merges);
        if (t->pre < 0) {
            fprintf(stderr, "[warn] unknown pre-tokenizer '%s' - using the GPT-2 rules, some text may be split differently\n",
                    t->pre_name);
            t->pre = PRE_GPT2;
        }
        for (int b = 0; b < 256; b++) {   // the token of every byte's mapped character
            char s[2];
            unsigned cp = t->byte_cp[b];
            int l = 1;
            if (cp < 0x80) s[0] = (char)cp;
            else { s[0] = (char)(0xC0 | (cp >> 6)); s[1] = (char)(0x80 | (cp & 0x3F)); l = 2; }
            t->byte_id[b] = tok_lookup(t, s, (size_t)l);
        }
        if (tok_build_merges(t, mk) == 0) t->mode = TOK_BPE;
    } else if (!greedy && is_gemma4 && has_merges) {
        // Gemma 4 has merges over plain UTF-8 characters; its scores are all the same and mean nothing
        if (tok_build_merges(t, mk) == 0) t->mode = TOK_BPE_CHARS;
    } else if (!greedy && !t->is_bpe && !is_gemma4 && sk && sk->kind == KV_FLT_ARR && (int)sk->farr_n == t->n_tokens) {
        t->scores = sk->farr;
        t->mode = TOK_SPM;
        t->space_prefix = kv_num(g, "tokenizer.ggml.add_space_prefix", 1) != 0;
    }
    if (t->mode != TOK_GREEDY) tok_build_ud(t);

    // choose the chat template: from tokenizer.chat_template first, then from vocab tokens
    kv_t *ct = kv_find(g, "tokenizer.chat_template");
    const char *cts = (ct && ct->kind == KV_STR) ? ct->str : NULL;
    // Phi-4 = ChatML with <|im_sep|> after the role, so it is checked before ChatML
    const char *phi3_asst = cts && strstr(cts, "<|end|>") ? strstr(cts, "<|assistant|>") : NULL;
    if (cts && strstr(cts, "<|turn>"))                  t->tmpl = TMPL_GEMMA4;
    else if (cts && strstr(cts, "<start_of_turn>"))     t->tmpl = TMPL_GEMMA;
    else if (cts && strstr(cts, "<|im_sep|>"))          t->tmpl = TMPL_PHI4;
    else if (cts && strstr(cts, "<|im_start|>"))        t->tmpl = TMPL_CHATML;
    else if (cts && strstr(cts, "<|start_header_id|>")) t->tmpl = TMPL_LLAMA3;
    else if (phi3_asst)                                 t->tmpl = TMPL_PHI3;
    else if (cts && strstr(cts, "[INST]"))              t->tmpl = TMPL_MISTRAL;
    else if (tok_lookup(t, "<|turn>", 7) >= 0)                   t->tmpl = TMPL_GEMMA4;
    else if (tok_lookup(t, "<start_of_turn>", 15) >= 0)          t->tmpl = TMPL_GEMMA;
    else if (tok_lookup(t, "<|im_sep|>", 10) >= 0)               t->tmpl = TMPL_PHI4;
    else if (tok_lookup(t, "<|im_start|>", 12) >= 0)             t->tmpl = TMPL_CHATML;
    else if (tok_lookup(t, "<|start_header_id|>", 19) >= 0)      t->tmpl = TMPL_LLAMA3;
    else if (tok_lookup(t, "<|assistant|>", 13) >= 0 && tok_lookup(t, "<|end|>", 7) >= 0)
                                                                 t->tmpl = TMPL_PHI3;
    else if (tok_lookup(t, "[INST]", 6) >= 0)                    t->tmpl = TMPL_MISTRAL;
    else {
        kv_t *ak = kv_find(g, "general.architecture");
        const char *arch = (ak && ak->kind == KV_STR) ? ak->str : "";
        if (strncmp(arch, "gemma", 5) == 0)      t->tmpl = TMPL_GEMMA;
        else if (strncmp(arch, "qwen", 4) == 0)  t->tmpl = TMPL_CHATML;
        else                                     t->tmpl = TMPL_MISTRAL;
    }
    // the Llama 3 template always starts with <|begin_of_text|> — many files do not set add_bos_token
    // so the default (0 for BPE) would be wrong and the model would drift off context
    if (t->tmpl == TMPL_LLAMA3 && t->bos_id >= 0 && !kv_find(g, "tokenizer.ggml.add_bos_token"))
        t->add_bos = 1;
    if (t->tmpl == TMPL_PHI3) {
        // Phi-3/3.5 write '<|user|>\n' and '<|end|>\n'; Phi-4-mini's template has no newlines
        // ('<|assistant|>' closes the string). Without a template: the Phi-3 form
        t->tmpl_nl = !phi3_asst || phi3_asst[13] == '\n' || phi3_asst[13] == '\\';
        // turns end with <|end|> — not every converted file marks it as a control token, so add it by name
        add_stop_any(t, tok_lookup(t, "<|end|>", 7));
    }
    if (t->tmpl == TMPL_PHI4) add_stop_any(t, tok_lookup(t, "<|im_end|>", 10));
    if (t->tmpl == TMPL_GEMMA4) t->tmpl_nothink = tmpl_empty_thought(cts);
    if (t->tmpl == TMPL_CHATML) t->tmpl_effort = tmpl_qwen4(cts);
    t->effort = g_think;
    t->think_end = t->tmpl_effort ? tok_lookup(t, "</think>", 8) : -1;

    char how[64];
    if (t->mode == TOK_BPE)            snprintf(how, sizeof(how), "BPE merges, pre=%s", t->pre_name);
    else if (t->mode == TOK_BPE_CHARS) snprintf(how, sizeof(how), "BPE merges over characters");
    else if (t->mode == TOK_SPM)       snprintf(how, sizeof(how), "SentencePiece scores");
    else snprintf(how, sizeof(how), "%s, greedy longest match", t->is_bpe ? "BPE" : "SPM");
    printf("[Tokenizer] %d tokens (%s), template=%s, bos=%d add_bos=%d, stops=",
           t->n_tokens, how, tmpl_names[t->tmpl], t->bos_id, t->add_bos);
    for (int i = 0; i < t->n_stops; i++) printf("%d ", t->stop_ids[i]);
    printf("\n");
    return 0;
}

static int tok_is_stop(tok_t *t, int id) {
    for (int i = 0; i < t->n_stops; i++)
        if (t->stop_ids[i] == id) return 1;
    return 0;
}

// reasoning: an earlier reply's thoughts (Qwen 4, "reasoning_content" in the API), or NULL
typedef struct { char role[16]; char *content; char *reasoning; } msg_t;

// Greedy encoder (the fallback when the file has neither BPE merges nor SentencePiece scores, or with
// FASTGGUF_TOKENIZER=greedy) — SPM: replace space with U+2581 | BPE: GPT-2 byte→codepoint map,
// then greedy longest match on bytes in both cases
static int *tok_encode_greedy(tok_t *t, const char *text, int add_bos, int *out_n) {
    size_t src_n = strlen(text);
    char *buf;
    size_t bn = 0;
    if (t->is_bpe) {
        buf = (char *)malloc(src_n * 2 + 1);
        for (size_t i = 0; i < src_n; i++) {
            unsigned cp = t->byte_cp[(uint8_t)text[i]];
            if (cp < 0x80) buf[bn++] = (char)cp;
            else {
                buf[bn++] = (char)(0xC0 | (cp >> 6));
                buf[bn++] = (char)(0x80 | (cp & 0x3F));
            }
        }
    } else {
        buf = (char *)malloc(src_n * 3 + 1);
        for (size_t i = 0; i < src_n; i++) {
            if (text[i] == ' ') { buf[bn++] = (char)0xE2; buf[bn++] = (char)0x96; buf[bn++] = (char)0x81; }
            else buf[bn++] = text[i];
        }
    }
    buf[bn] = 0;

    int cap = (int)bn + 8;
    int *ids = (int *)malloc(cap * sizeof(int));
    int n = 0;
    if (add_bos && t->bos_id >= 0) ids[n++] = t->bos_id;

    size_t i = 0;
    while (i < bn) {
        size_t maxL = bn - i;
        if (maxL > 64) maxL = 64;
        int match = -1;
        size_t mlen = 0;
        for (size_t L = maxL; L >= 1; L--) {
            int id = tok_lookup(t, buf + i, L);
            // control tokens (<bos>, <end_of_turn>, <|im_end|>...) never come from text — the template
            // adds them by id, otherwise the user could break the template by typing them
            if (id >= 0 && !tok_is_control(t, id)) { match = id; mlen = L; break; }
        }
        if (match >= 0) {
            ids[n++] = match;
            i += mlen;
        } else if (t->is_bpe) {
            i += ((uint8_t)buf[i] >= 0xC0) ? 2 : 1; // skip the mapped character (usually every byte has a token)
        } else {
            int bid = t->byte_tok[(uint8_t)buf[i]];
            if (bid >= 0) ids[n++] = bid;
            i++;
        }
        if (n + 2 > cap) { cap *= 2; ids = (int *)realloc(ids, cap * sizeof(int)); }
    }
    free(buf);
    *out_n = n;
    return ids;
}

// =========================================================================
// Tokenizer — the model's own algorithm, as llama.cpp and HF tokenizers run it: user-defined tokens
// are taken out of the text first, then the rest goes through
//   BPE (Qwen, Llama 3, Phi-4): the pre-tokenizer rules split it into pieces, and every piece (as bytes
//       mapped to GPT-2 characters) is merged pair by pair in the order of tokenizer.ggml.merges
//   BPE over characters (Gemma 4): spaces become U+2581, and the characters of a line are merged the same way
//   SentencePiece (Gemma 3, Mistral, Phi-3): spaces become U+2581 and neighbouring symbols merge while their
//       concatenation is a piece, highest score first
// Whatever is left without a token falls back to <0xXX> bytes (the last two).
// =========================================================================

// Unicode general categories above ASCII, generated with the Python package regex 2.5.148
static const uint32_t uc_letter[675][2] = {   // \p{L}
    {0xAA,0xAA}, {0xB5,0xB5}, {0xBA,0xBA}, {0xC0,0xD6}, {0xD8,0xF6}, {0xF8,0x2C1}, {0x2C6,0x2D1},
    {0x2E0,0x2E4}, {0x2EC,0x2EC}, {0x2EE,0x2EE}, {0x370,0x374}, {0x376,0x377}, {0x37A,0x37D}, {0x37F,0x37F},
    {0x386,0x386}, {0x388,0x38A}, {0x38C,0x38C}, {0x38E,0x3A1}, {0x3A3,0x3F5}, {0x3F7,0x481}, {0x48A,0x52F},
    {0x531,0x556}, {0x559,0x559}, {0x560,0x588}, {0x5D0,0x5EA}, {0x5EF,0x5F2}, {0x620,0x64A}, {0x66E,0x66F},
    {0x671,0x6D3}, {0x6D5,0x6D5}, {0x6E5,0x6E6}, {0x6EE,0x6EF}, {0x6FA,0x6FC}, {0x6FF,0x6FF}, {0x710,0x710},
    {0x712,0x72F}, {0x74D,0x7A5}, {0x7B1,0x7B1}, {0x7CA,0x7EA}, {0x7F4,0x7F5}, {0x7FA,0x7FA}, {0x800,0x815},
    {0x81A,0x81A}, {0x824,0x824}, {0x828,0x828}, {0x840,0x858}, {0x860,0x86A}, {0x870,0x887}, {0x889,0x88E},
    {0x8A0,0x8C9}, {0x904,0x939}, {0x93D,0x93D}, {0x950,0x950}, {0x958,0x961}, {0x971,0x980}, {0x985,0x98C},
    {0x98F,0x990}, {0x993,0x9A8}, {0x9AA,0x9B0}, {0x9B2,0x9B2}, {0x9B6,0x9B9}, {0x9BD,0x9BD}, {0x9CE,0x9CE},
    {0x9DC,0x9DD}, {0x9DF,0x9E1}, {0x9F0,0x9F1}, {0x9FC,0x9FC}, {0xA05,0xA0A}, {0xA0F,0xA10}, {0xA13,0xA28},
    {0xA2A,0xA30}, {0xA32,0xA33}, {0xA35,0xA36}, {0xA38,0xA39}, {0xA59,0xA5C}, {0xA5E,0xA5E}, {0xA72,0xA74},
    {0xA85,0xA8D}, {0xA8F,0xA91}, {0xA93,0xAA8}, {0xAAA,0xAB0}, {0xAB2,0xAB3}, {0xAB5,0xAB9}, {0xABD,0xABD},
    {0xAD0,0xAD0}, {0xAE0,0xAE1}, {0xAF9,0xAF9}, {0xB05,0xB0C}, {0xB0F,0xB10}, {0xB13,0xB28}, {0xB2A,0xB30},
    {0xB32,0xB33}, {0xB35,0xB39}, {0xB3D,0xB3D}, {0xB5C,0xB5D}, {0xB5F,0xB61}, {0xB71,0xB71}, {0xB83,0xB83},
    {0xB85,0xB8A}, {0xB8E,0xB90}, {0xB92,0xB95}, {0xB99,0xB9A}, {0xB9C,0xB9C}, {0xB9E,0xB9F}, {0xBA3,0xBA4},
    {0xBA8,0xBAA}, {0xBAE,0xBB9}, {0xBD0,0xBD0}, {0xC05,0xC0C}, {0xC0E,0xC10}, {0xC12,0xC28}, {0xC2A,0xC39},
    {0xC3D,0xC3D}, {0xC58,0xC5A}, {0xC5D,0xC5D}, {0xC60,0xC61}, {0xC80,0xC80}, {0xC85,0xC8C}, {0xC8E,0xC90},
    {0xC92,0xCA8}, {0xCAA,0xCB3}, {0xCB5,0xCB9}, {0xCBD,0xCBD}, {0xCDD,0xCDE}, {0xCE0,0xCE1}, {0xCF1,0xCF2},
    {0xD04,0xD0C}, {0xD0E,0xD10}, {0xD12,0xD3A}, {0xD3D,0xD3D}, {0xD4E,0xD4E}, {0xD54,0xD56}, {0xD5F,0xD61},
    {0xD7A,0xD7F}, {0xD85,0xD96}, {0xD9A,0xDB1}, {0xDB3,0xDBB}, {0xDBD,0xDBD}, {0xDC0,0xDC6}, {0xE01,0xE30},
    {0xE32,0xE33}, {0xE40,0xE46}, {0xE81,0xE82}, {0xE84,0xE84}, {0xE86,0xE8A}, {0xE8C,0xEA3}, {0xEA5,0xEA5},
    {0xEA7,0xEB0}, {0xEB2,0xEB3}, {0xEBD,0xEBD}, {0xEC0,0xEC4}, {0xEC6,0xEC6}, {0xEDC,0xEDF}, {0xF00,0xF00},
    {0xF40,0xF47}, {0xF49,0xF6C}, {0xF88,0xF8C}, {0x1000,0x102A}, {0x103F,0x103F}, {0x1050,0x1055},
    {0x105A,0x105D}, {0x1061,0x1061}, {0x1065,0x1066}, {0x106E,0x1070}, {0x1075,0x1081}, {0x108E,0x108E},
    {0x10A0,0x10C5}, {0x10C7,0x10C7}, {0x10CD,0x10CD}, {0x10D0,0x10FA}, {0x10FC,0x1248}, {0x124A,0x124D},
    {0x1250,0x1256}, {0x1258,0x1258}, {0x125A,0x125D}, {0x1260,0x1288}, {0x128A,0x128D}, {0x1290,0x12B0},
    {0x12B2,0x12B5}, {0x12B8,0x12BE}, {0x12C0,0x12C0}, {0x12C2,0x12C5}, {0x12C8,0x12D6}, {0x12D8,0x1310},
    {0x1312,0x1315}, {0x1318,0x135A}, {0x1380,0x138F}, {0x13A0,0x13F5}, {0x13F8,0x13FD}, {0x1401,0x166C},
    {0x166F,0x167F}, {0x1681,0x169A}, {0x16A0,0x16EA}, {0x16F1,0x16F8}, {0x1700,0x1711}, {0x171F,0x1731},
    {0x1740,0x1751}, {0x1760,0x176C}, {0x176E,0x1770}, {0x1780,0x17B3}, {0x17D7,0x17D7}, {0x17DC,0x17DC},
    {0x1820,0x1878}, {0x1880,0x1884}, {0x1887,0x18A8}, {0x18AA,0x18AA}, {0x18B0,0x18F5}, {0x1900,0x191E},
    {0x1950,0x196D}, {0x1970,0x1974}, {0x1980,0x19AB}, {0x19B0,0x19C9}, {0x1A00,0x1A16}, {0x1A20,0x1A54},
    {0x1AA7,0x1AA7}, {0x1B05,0x1B33}, {0x1B45,0x1B4C}, {0x1B83,0x1BA0}, {0x1BAE,0x1BAF}, {0x1BBA,0x1BE5},
    {0x1C00,0x1C23}, {0x1C4D,0x1C4F}, {0x1C5A,0x1C7D}, {0x1C80,0x1C8A}, {0x1C90,0x1CBA}, {0x1CBD,0x1CBF},
    {0x1CE9,0x1CEC}, {0x1CEE,0x1CF3}, {0x1CF5,0x1CF6}, {0x1CFA,0x1CFA}, {0x1D00,0x1DBF}, {0x1E00,0x1F15},
    {0x1F18,0x1F1D}, {0x1F20,0x1F45}, {0x1F48,0x1F4D}, {0x1F50,0x1F57}, {0x1F59,0x1F59}, {0x1F5B,0x1F5B},
    {0x1F5D,0x1F5D}, {0x1F5F,0x1F7D}, {0x1F80,0x1FB4}, {0x1FB6,0x1FBC}, {0x1FBE,0x1FBE}, {0x1FC2,0x1FC4},
    {0x1FC6,0x1FCC}, {0x1FD0,0x1FD3}, {0x1FD6,0x1FDB}, {0x1FE0,0x1FEC}, {0x1FF2,0x1FF4}, {0x1FF6,0x1FFC},
    {0x2071,0x2071}, {0x207F,0x207F}, {0x2090,0x209C}, {0x2102,0x2102}, {0x2107,0x2107}, {0x210A,0x2113},
    {0x2115,0x2115}, {0x2119,0x211D}, {0x2124,0x2124}, {0x2126,0x2126}, {0x2128,0x2128}, {0x212A,0x212D},
    {0x212F,0x2139}, {0x213C,0x213F}, {0x2145,0x2149}, {0x214E,0x214E}, {0x2183,0x2184}, {0x2C00,0x2CE4},
    {0x2CEB,0x2CEE}, {0x2CF2,0x2CF3}, {0x2D00,0x2D25}, {0x2D27,0x2D27}, {0x2D2D,0x2D2D}, {0x2D30,0x2D67},
    {0x2D6F,0x2D6F}, {0x2D80,0x2D96}, {0x2DA0,0x2DA6}, {0x2DA8,0x2DAE}, {0x2DB0,0x2DB6}, {0x2DB8,0x2DBE},
    {0x2DC0,0x2DC6}, {0x2DC8,0x2DCE}, {0x2DD0,0x2DD6}, {0x2DD8,0x2DDE}, {0x2E2F,0x2E2F}, {0x3005,0x3006},
    {0x3031,0x3035}, {0x303B,0x303C}, {0x3041,0x3096}, {0x309D,0x309F}, {0x30A1,0x30FA}, {0x30FC,0x30FF},
    {0x3105,0x312F}, {0x3131,0x318E}, {0x31A0,0x31BF}, {0x31F0,0x31FF}, {0x3400,0x4DBF}, {0x4E00,0xA48C},
    {0xA4D0,0xA4FD}, {0xA500,0xA60C}, {0xA610,0xA61F}, {0xA62A,0xA62B}, {0xA640,0xA66E}, {0xA67F,0xA69D},
    {0xA6A0,0xA6E5}, {0xA717,0xA71F}, {0xA722,0xA788}, {0xA78B,0xA7CD}, {0xA7D0,0xA7D1}, {0xA7D3,0xA7D3},
    {0xA7D5,0xA7DC}, {0xA7F2,0xA801}, {0xA803,0xA805}, {0xA807,0xA80A}, {0xA80C,0xA822}, {0xA840,0xA873},
    {0xA882,0xA8B3}, {0xA8F2,0xA8F7}, {0xA8FB,0xA8FB}, {0xA8FD,0xA8FE}, {0xA90A,0xA925}, {0xA930,0xA946},
    {0xA960,0xA97C}, {0xA984,0xA9B2}, {0xA9CF,0xA9CF}, {0xA9E0,0xA9E4}, {0xA9E6,0xA9EF}, {0xA9FA,0xA9FE},
    {0xAA00,0xAA28}, {0xAA40,0xAA42}, {0xAA44,0xAA4B}, {0xAA60,0xAA76}, {0xAA7A,0xAA7A}, {0xAA7E,0xAAAF},
    {0xAAB1,0xAAB1}, {0xAAB5,0xAAB6}, {0xAAB9,0xAABD}, {0xAAC0,0xAAC0}, {0xAAC2,0xAAC2}, {0xAADB,0xAADD},
    {0xAAE0,0xAAEA}, {0xAAF2,0xAAF4}, {0xAB01,0xAB06}, {0xAB09,0xAB0E}, {0xAB11,0xAB16}, {0xAB20,0xAB26},
    {0xAB28,0xAB2E}, {0xAB30,0xAB5A}, {0xAB5C,0xAB69}, {0xAB70,0xABE2}, {0xAC00,0xD7A3}, {0xD7B0,0xD7C6},
    {0xD7CB,0xD7FB}, {0xF900,0xFA6D}, {0xFA70,0xFAD9}, {0xFB00,0xFB06}, {0xFB13,0xFB17}, {0xFB1D,0xFB1D},
    {0xFB1F,0xFB28}, {0xFB2A,0xFB36}, {0xFB38,0xFB3C}, {0xFB3E,0xFB3E}, {0xFB40,0xFB41}, {0xFB43,0xFB44},
    {0xFB46,0xFBB1}, {0xFBD3,0xFD3D}, {0xFD50,0xFD8F}, {0xFD92,0xFDC7}, {0xFDF0,0xFDFB}, {0xFE70,0xFE74},
    {0xFE76,0xFEFC}, {0xFF21,0xFF3A}, {0xFF41,0xFF5A}, {0xFF66,0xFFBE}, {0xFFC2,0xFFC7}, {0xFFCA,0xFFCF},
    {0xFFD2,0xFFD7}, {0xFFDA,0xFFDC}, {0x10000,0x1000B}, {0x1000D,0x10026}, {0x10028,0x1003A},
    {0x1003C,0x1003D}, {0x1003F,0x1004D}, {0x10050,0x1005D}, {0x10080,0x100FA}, {0x10280,0x1029C},
    {0x102A0,0x102D0}, {0x10300,0x1031F}, {0x1032D,0x10340}, {0x10342,0x10349}, {0x10350,0x10375},
    {0x10380,0x1039D}, {0x103A0,0x103C3}, {0x103C8,0x103CF}, {0x10400,0x1049D}, {0x104B0,0x104D3},
    {0x104D8,0x104FB}, {0x10500,0x10527}, {0x10530,0x10563}, {0x10570,0x1057A}, {0x1057C,0x1058A},
    {0x1058C,0x10592}, {0x10594,0x10595}, {0x10597,0x105A1}, {0x105A3,0x105B1}, {0x105B3,0x105B9},
    {0x105BB,0x105BC}, {0x105C0,0x105F3}, {0x10600,0x10736}, {0x10740,0x10755}, {0x10760,0x10767},
    {0x10780,0x10785}, {0x10787,0x107B0}, {0x107B2,0x107BA}, {0x10800,0x10805}, {0x10808,0x10808},
    {0x1080A,0x10835}, {0x10837,0x10838}, {0x1083C,0x1083C}, {0x1083F,0x10855}, {0x10860,0x10876},
    {0x10880,0x1089E}, {0x108E0,0x108F2}, {0x108F4,0x108F5}, {0x10900,0x10915}, {0x10920,0x10939},
    {0x10980,0x109B7}, {0x109BE,0x109BF}, {0x10A00,0x10A00}, {0x10A10,0x10A13}, {0x10A15,0x10A17},
    {0x10A19,0x10A35}, {0x10A60,0x10A7C}, {0x10A80,0x10A9C}, {0x10AC0,0x10AC7}, {0x10AC9,0x10AE4},
    {0x10B00,0x10B35}, {0x10B40,0x10B55}, {0x10B60,0x10B72}, {0x10B80,0x10B91}, {0x10C00,0x10C48},
    {0x10C80,0x10CB2}, {0x10CC0,0x10CF2}, {0x10D00,0x10D23}, {0x10D4A,0x10D65}, {0x10D6F,0x10D85},
    {0x10E80,0x10EA9}, {0x10EB0,0x10EB1}, {0x10EC2,0x10EC4}, {0x10F00,0x10F1C}, {0x10F27,0x10F27},
    {0x10F30,0x10F45}, {0x10F70,0x10F81}, {0x10FB0,0x10FC4}, {0x10FE0,0x10FF6}, {0x11003,0x11037},
    {0x11071,0x11072}, {0x11075,0x11075}, {0x11083,0x110AF}, {0x110D0,0x110E8}, {0x11103,0x11126},
    {0x11144,0x11144}, {0x11147,0x11147}, {0x11150,0x11172}, {0x11176,0x11176}, {0x11183,0x111B2},
    {0x111C1,0x111C4}, {0x111DA,0x111DA}, {0x111DC,0x111DC}, {0x11200,0x11211}, {0x11213,0x1122B},
    {0x1123F,0x11240}, {0x11280,0x11286}, {0x11288,0x11288}, {0x1128A,0x1128D}, {0x1128F,0x1129D},
    {0x1129F,0x112A8}, {0x112B0,0x112DE}, {0x11305,0x1130C}, {0x1130F,0x11310}, {0x11313,0x11328},
    {0x1132A,0x11330}, {0x11332,0x11333}, {0x11335,0x11339}, {0x1133D,0x1133D}, {0x11350,0x11350},
    {0x1135D,0x11361}, {0x11380,0x11389}, {0x1138B,0x1138B}, {0x1138E,0x1138E}, {0x11390,0x113B5},
    {0x113B7,0x113B7}, {0x113D1,0x113D1}, {0x113D3,0x113D3}, {0x11400,0x11434}, {0x11447,0x1144A},
    {0x1145F,0x11461}, {0x11480,0x114AF}, {0x114C4,0x114C5}, {0x114C7,0x114C7}, {0x11580,0x115AE},
    {0x115D8,0x115DB}, {0x11600,0x1162F}, {0x11644,0x11644}, {0x11680,0x116AA}, {0x116B8,0x116B8},
    {0x11700,0x1171A}, {0x11740,0x11746}, {0x11800,0x1182B}, {0x118A0,0x118DF}, {0x118FF,0x11906},
    {0x11909,0x11909}, {0x1190C,0x11913}, {0x11915,0x11916}, {0x11918,0x1192F}, {0x1193F,0x1193F},
    {0x11941,0x11941}, {0x119A0,0x119A7}, {0x119AA,0x119D0}, {0x119E1,0x119E1}, {0x119E3,0x119E3},
    {0x11A00,0x11A00}, {0x11A0B,0x11A32}, {0x11A3A,0x11A3A}, {0x11A50,0x11A50}, {0x11A5C,0x11A89},
    {0x11A9D,0x11A9D}, {0x11AB0,0x11AF8}, {0x11BC0,0x11BE0}, {0x11C00,0x11C08}, {0x11C0A,0x11C2E},
    {0x11C40,0x11C40}, {0x11C72,0x11C8F}, {0x11D00,0x11D06}, {0x11D08,0x11D09}, {0x11D0B,0x11D30},
    {0x11D46,0x11D46}, {0x11D60,0x11D65}, {0x11D67,0x11D68}, {0x11D6A,0x11D89}, {0x11D98,0x11D98},
    {0x11EE0,0x11EF2}, {0x11F02,0x11F02}, {0x11F04,0x11F10}, {0x11F12,0x11F33}, {0x11FB0,0x11FB0},
    {0x12000,0x12399}, {0x12480,0x12543}, {0x12F90,0x12FF0}, {0x13000,0x1342F}, {0x13441,0x13446},
    {0x13460,0x143FA}, {0x14400,0x14646}, {0x16100,0x1611D}, {0x16800,0x16A38}, {0x16A40,0x16A5E},
    {0x16A70,0x16ABE}, {0x16AD0,0x16AED}, {0x16B00,0x16B2F}, {0x16B40,0x16B43}, {0x16B63,0x16B77},
    {0x16B7D,0x16B8F}, {0x16D40,0x16D6C}, {0x16E40,0x16E7F}, {0x16F00,0x16F4A}, {0x16F50,0x16F50},
    {0x16F93,0x16F9F}, {0x16FE0,0x16FE1}, {0x16FE3,0x16FE3}, {0x17000,0x187F7}, {0x18800,0x18CD5},
    {0x18CFF,0x18D08}, {0x1AFF0,0x1AFF3}, {0x1AFF5,0x1AFFB}, {0x1AFFD,0x1AFFE}, {0x1B000,0x1B122},
    {0x1B132,0x1B132}, {0x1B150,0x1B152}, {0x1B155,0x1B155}, {0x1B164,0x1B167}, {0x1B170,0x1B2FB},
    {0x1BC00,0x1BC6A}, {0x1BC70,0x1BC7C}, {0x1BC80,0x1BC88}, {0x1BC90,0x1BC99}, {0x1D400,0x1D454},
    {0x1D456,0x1D49C}, {0x1D49E,0x1D49F}, {0x1D4A2,0x1D4A2}, {0x1D4A5,0x1D4A6}, {0x1D4A9,0x1D4AC},
    {0x1D4AE,0x1D4B9}, {0x1D4BB,0x1D4BB}, {0x1D4BD,0x1D4C3}, {0x1D4C5,0x1D505}, {0x1D507,0x1D50A},
    {0x1D50D,0x1D514}, {0x1D516,0x1D51C}, {0x1D51E,0x1D539}, {0x1D53B,0x1D53E}, {0x1D540,0x1D544},
    {0x1D546,0x1D546}, {0x1D54A,0x1D550}, {0x1D552,0x1D6A5}, {0x1D6A8,0x1D6C0}, {0x1D6C2,0x1D6DA},
    {0x1D6DC,0x1D6FA}, {0x1D6FC,0x1D714}, {0x1D716,0x1D734}, {0x1D736,0x1D74E}, {0x1D750,0x1D76E},
    {0x1D770,0x1D788}, {0x1D78A,0x1D7A8}, {0x1D7AA,0x1D7C2}, {0x1D7C4,0x1D7CB}, {0x1DF00,0x1DF1E},
    {0x1DF25,0x1DF2A}, {0x1E030,0x1E06D}, {0x1E100,0x1E12C}, {0x1E137,0x1E13D}, {0x1E14E,0x1E14E},
    {0x1E290,0x1E2AD}, {0x1E2C0,0x1E2EB}, {0x1E4D0,0x1E4EB}, {0x1E5D0,0x1E5ED}, {0x1E5F0,0x1E5F0},
    {0x1E7E0,0x1E7E6}, {0x1E7E8,0x1E7EB}, {0x1E7ED,0x1E7EE}, {0x1E7F0,0x1E7FE}, {0x1E800,0x1E8C4},
    {0x1E900,0x1E943}, {0x1E94B,0x1E94B}, {0x1EE00,0x1EE03}, {0x1EE05,0x1EE1F}, {0x1EE21,0x1EE22},
    {0x1EE24,0x1EE24}, {0x1EE27,0x1EE27}, {0x1EE29,0x1EE32}, {0x1EE34,0x1EE37}, {0x1EE39,0x1EE39},
    {0x1EE3B,0x1EE3B}, {0x1EE42,0x1EE42}, {0x1EE47,0x1EE47}, {0x1EE49,0x1EE49}, {0x1EE4B,0x1EE4B},
    {0x1EE4D,0x1EE4F}, {0x1EE51,0x1EE52}, {0x1EE54,0x1EE54}, {0x1EE57,0x1EE57}, {0x1EE59,0x1EE59},
    {0x1EE5B,0x1EE5B}, {0x1EE5D,0x1EE5D}, {0x1EE5F,0x1EE5F}, {0x1EE61,0x1EE62}, {0x1EE64,0x1EE64},
    {0x1EE67,0x1EE6A}, {0x1EE6C,0x1EE72}, {0x1EE74,0x1EE77}, {0x1EE79,0x1EE7C}, {0x1EE7E,0x1EE7E},
    {0x1EE80,0x1EE89}, {0x1EE8B,0x1EE9B}, {0x1EEA1,0x1EEA3}, {0x1EEA5,0x1EEA9}, {0x1EEAB,0x1EEBB},
    {0x20000,0x2A6DF}, {0x2A700,0x2B739}, {0x2B740,0x2B81D}, {0x2B820,0x2CEA1}, {0x2CEB0,0x2EBE0},
    {0x2EBF0,0x2EE5D}, {0x2F800,0x2FA1D}, {0x30000,0x3134A}, {0x31350,0x323AF},
};
static const uint32_t uc_number[143][2] = {   // \p{N}
    {0xB2,0xB3}, {0xB9,0xB9}, {0xBC,0xBE}, {0x660,0x669}, {0x6F0,0x6F9}, {0x7C0,0x7C9}, {0x966,0x96F},
    {0x9E6,0x9EF}, {0x9F4,0x9F9}, {0xA66,0xA6F}, {0xAE6,0xAEF}, {0xB66,0xB6F}, {0xB72,0xB77}, {0xBE6,0xBF2},
    {0xC66,0xC6F}, {0xC78,0xC7E}, {0xCE6,0xCEF}, {0xD58,0xD5E}, {0xD66,0xD78}, {0xDE6,0xDEF}, {0xE50,0xE59},
    {0xED0,0xED9}, {0xF20,0xF33}, {0x1040,0x1049}, {0x1090,0x1099}, {0x1369,0x137C}, {0x16EE,0x16F0},
    {0x17E0,0x17E9}, {0x17F0,0x17F9}, {0x1810,0x1819}, {0x1946,0x194F}, {0x19D0,0x19DA}, {0x1A80,0x1A89},
    {0x1A90,0x1A99}, {0x1B50,0x1B59}, {0x1BB0,0x1BB9}, {0x1C40,0x1C49}, {0x1C50,0x1C59}, {0x2070,0x2070},
    {0x2074,0x2079}, {0x2080,0x2089}, {0x2150,0x2182}, {0x2185,0x2189}, {0x2460,0x249B}, {0x24EA,0x24FF},
    {0x2776,0x2793}, {0x2CFD,0x2CFD}, {0x3007,0x3007}, {0x3021,0x3029}, {0x3038,0x303A}, {0x3192,0x3195},
    {0x3220,0x3229}, {0x3248,0x324F}, {0x3251,0x325F}, {0x3280,0x3289}, {0x32B1,0x32BF}, {0xA620,0xA629},
    {0xA6E6,0xA6EF}, {0xA830,0xA835}, {0xA8D0,0xA8D9}, {0xA900,0xA909}, {0xA9D0,0xA9D9}, {0xA9F0,0xA9F9},
    {0xAA50,0xAA59}, {0xABF0,0xABF9}, {0xFF10,0xFF19}, {0x10107,0x10133}, {0x10140,0x10178},
    {0x1018A,0x1018B}, {0x102E1,0x102FB}, {0x10320,0x10323}, {0x10341,0x10341}, {0x1034A,0x1034A},
    {0x103D1,0x103D5}, {0x104A0,0x104A9}, {0x10858,0x1085F}, {0x10879,0x1087F}, {0x108A7,0x108AF},
    {0x108FB,0x108FF}, {0x10916,0x1091B}, {0x109BC,0x109BD}, {0x109C0,0x109CF}, {0x109D2,0x109FF},
    {0x10A40,0x10A48}, {0x10A7D,0x10A7E}, {0x10A9D,0x10A9F}, {0x10AEB,0x10AEF}, {0x10B58,0x10B5F},
    {0x10B78,0x10B7F}, {0x10BA9,0x10BAF}, {0x10CFA,0x10CFF}, {0x10D30,0x10D39}, {0x10D40,0x10D49},
    {0x10E60,0x10E7E}, {0x10F1D,0x10F26}, {0x10F51,0x10F54}, {0x10FC5,0x10FCB}, {0x11052,0x1106F},
    {0x110F0,0x110F9}, {0x11136,0x1113F}, {0x111D0,0x111D9}, {0x111E1,0x111F4}, {0x112F0,0x112F9},
    {0x11450,0x11459}, {0x114D0,0x114D9}, {0x11650,0x11659}, {0x116C0,0x116C9}, {0x116D0,0x116E3},
    {0x11730,0x1173B}, {0x118E0,0x118F2}, {0x11950,0x11959}, {0x11BF0,0x11BF9}, {0x11C50,0x11C6C},
    {0x11D50,0x11D59}, {0x11DA0,0x11DA9}, {0x11F50,0x11F59}, {0x11FC0,0x11FD4}, {0x12400,0x1246E},
    {0x16130,0x16139}, {0x16A60,0x16A69}, {0x16AC0,0x16AC9}, {0x16B50,0x16B59}, {0x16B5B,0x16B61},
    {0x16D70,0x16D79}, {0x16E80,0x16E96}, {0x1CCF0,0x1CCF9}, {0x1D2C0,0x1D2D3}, {0x1D2E0,0x1D2F3},
    {0x1D360,0x1D378}, {0x1D7CE,0x1D7FF}, {0x1E140,0x1E149}, {0x1E2F0,0x1E2F9}, {0x1E4F0,0x1E4F9},
    {0x1E5F1,0x1E5FA}, {0x1E8C7,0x1E8CF}, {0x1E950,0x1E959}, {0x1EC71,0x1ECAB}, {0x1ECAD,0x1ECAF},
    {0x1ECB1,0x1ECB4}, {0x1ED01,0x1ED2D}, {0x1ED2F,0x1ED3D}, {0x1F100,0x1F10C}, {0x1FBF0,0x1FBF9},
};
static const uint32_t uc_mark[321][2] = {   // \p{M}: combining marks, such as the Arabic vowel signs
    {0x300,0x36F}, {0x483,0x489}, {0x591,0x5BD}, {0x5BF,0x5BF}, {0x5C1,0x5C2}, {0x5C4,0x5C5}, {0x5C7,0x5C7},
    {0x610,0x61A}, {0x64B,0x65F}, {0x670,0x670}, {0x6D6,0x6DC}, {0x6DF,0x6E4}, {0x6E7,0x6E8}, {0x6EA,0x6ED},
    {0x711,0x711}, {0x730,0x74A}, {0x7A6,0x7B0}, {0x7EB,0x7F3}, {0x7FD,0x7FD}, {0x816,0x819}, {0x81B,0x823},
    {0x825,0x827}, {0x829,0x82D}, {0x859,0x85B}, {0x897,0x89F}, {0x8CA,0x8E1}, {0x8E3,0x903}, {0x93A,0x93C},
    {0x93E,0x94F}, {0x951,0x957}, {0x962,0x963}, {0x981,0x983}, {0x9BC,0x9BC}, {0x9BE,0x9C4}, {0x9C7,0x9C8},
    {0x9CB,0x9CD}, {0x9D7,0x9D7}, {0x9E2,0x9E3}, {0x9FE,0x9FE}, {0xA01,0xA03}, {0xA3C,0xA3C}, {0xA3E,0xA42},
    {0xA47,0xA48}, {0xA4B,0xA4D}, {0xA51,0xA51}, {0xA70,0xA71}, {0xA75,0xA75}, {0xA81,0xA83}, {0xABC,0xABC},
    {0xABE,0xAC5}, {0xAC7,0xAC9}, {0xACB,0xACD}, {0xAE2,0xAE3}, {0xAFA,0xAFF}, {0xB01,0xB03}, {0xB3C,0xB3C},
    {0xB3E,0xB44}, {0xB47,0xB48}, {0xB4B,0xB4D}, {0xB55,0xB57}, {0xB62,0xB63}, {0xB82,0xB82}, {0xBBE,0xBC2},
    {0xBC6,0xBC8}, {0xBCA,0xBCD}, {0xBD7,0xBD7}, {0xC00,0xC04}, {0xC3C,0xC3C}, {0xC3E,0xC44}, {0xC46,0xC48},
    {0xC4A,0xC4D}, {0xC55,0xC56}, {0xC62,0xC63}, {0xC81,0xC83}, {0xCBC,0xCBC}, {0xCBE,0xCC4}, {0xCC6,0xCC8},
    {0xCCA,0xCCD}, {0xCD5,0xCD6}, {0xCE2,0xCE3}, {0xCF3,0xCF3}, {0xD00,0xD03}, {0xD3B,0xD3C}, {0xD3E,0xD44},
    {0xD46,0xD48}, {0xD4A,0xD4D}, {0xD57,0xD57}, {0xD62,0xD63}, {0xD81,0xD83}, {0xDCA,0xDCA}, {0xDCF,0xDD4},
    {0xDD6,0xDD6}, {0xDD8,0xDDF}, {0xDF2,0xDF3}, {0xE31,0xE31}, {0xE34,0xE3A}, {0xE47,0xE4E}, {0xEB1,0xEB1},
    {0xEB4,0xEBC}, {0xEC8,0xECE}, {0xF18,0xF19}, {0xF35,0xF35}, {0xF37,0xF37}, {0xF39,0xF39}, {0xF3E,0xF3F},
    {0xF71,0xF84}, {0xF86,0xF87}, {0xF8D,0xF97}, {0xF99,0xFBC}, {0xFC6,0xFC6}, {0x102B,0x103E},
    {0x1056,0x1059}, {0x105E,0x1060}, {0x1062,0x1064}, {0x1067,0x106D}, {0x1071,0x1074}, {0x1082,0x108D},
    {0x108F,0x108F}, {0x109A,0x109D}, {0x135D,0x135F}, {0x1712,0x1715}, {0x1732,0x1734}, {0x1752,0x1753},
    {0x1772,0x1773}, {0x17B4,0x17D3}, {0x17DD,0x17DD}, {0x180B,0x180D}, {0x180F,0x180F}, {0x1885,0x1886},
    {0x18A9,0x18A9}, {0x1920,0x192B}, {0x1930,0x193B}, {0x1A17,0x1A1B}, {0x1A55,0x1A5E}, {0x1A60,0x1A7C},
    {0x1A7F,0x1A7F}, {0x1AB0,0x1ACE}, {0x1B00,0x1B04}, {0x1B34,0x1B44}, {0x1B6B,0x1B73}, {0x1B80,0x1B82},
    {0x1BA1,0x1BAD}, {0x1BE6,0x1BF3}, {0x1C24,0x1C37}, {0x1CD0,0x1CD2}, {0x1CD4,0x1CE8}, {0x1CED,0x1CED},
    {0x1CF4,0x1CF4}, {0x1CF7,0x1CF9}, {0x1DC0,0x1DFF}, {0x20D0,0x20F0}, {0x2CEF,0x2CF1}, {0x2D7F,0x2D7F},
    {0x2DE0,0x2DFF}, {0x302A,0x302F}, {0x3099,0x309A}, {0xA66F,0xA672}, {0xA674,0xA67D}, {0xA69E,0xA69F},
    {0xA6F0,0xA6F1}, {0xA802,0xA802}, {0xA806,0xA806}, {0xA80B,0xA80B}, {0xA823,0xA827}, {0xA82C,0xA82C},
    {0xA880,0xA881}, {0xA8B4,0xA8C5}, {0xA8E0,0xA8F1}, {0xA8FF,0xA8FF}, {0xA926,0xA92D}, {0xA947,0xA953},
    {0xA980,0xA983}, {0xA9B3,0xA9C0}, {0xA9E5,0xA9E5}, {0xAA29,0xAA36}, {0xAA43,0xAA43}, {0xAA4C,0xAA4D},
    {0xAA7B,0xAA7D}, {0xAAB0,0xAAB0}, {0xAAB2,0xAAB4}, {0xAAB7,0xAAB8}, {0xAABE,0xAABF}, {0xAAC1,0xAAC1},
    {0xAAEB,0xAAEF}, {0xAAF5,0xAAF6}, {0xABE3,0xABEA}, {0xABEC,0xABED}, {0xFB1E,0xFB1E}, {0xFE00,0xFE0F},
    {0xFE20,0xFE2F}, {0x101FD,0x101FD}, {0x102E0,0x102E0}, {0x10376,0x1037A}, {0x10A01,0x10A03},
    {0x10A05,0x10A06}, {0x10A0C,0x10A0F}, {0x10A38,0x10A3A}, {0x10A3F,0x10A3F}, {0x10AE5,0x10AE6},
    {0x10D24,0x10D27}, {0x10D69,0x10D6D}, {0x10EAB,0x10EAC}, {0x10EFC,0x10EFF}, {0x10F46,0x10F50},
    {0x10F82,0x10F85}, {0x11000,0x11002}, {0x11038,0x11046}, {0x11070,0x11070}, {0x11073,0x11074},
    {0x1107F,0x11082}, {0x110B0,0x110BA}, {0x110C2,0x110C2}, {0x11100,0x11102}, {0x11127,0x11134},
    {0x11145,0x11146}, {0x11173,0x11173}, {0x11180,0x11182}, {0x111B3,0x111C0}, {0x111C9,0x111CC},
    {0x111CE,0x111CF}, {0x1122C,0x11237}, {0x1123E,0x1123E}, {0x11241,0x11241}, {0x112DF,0x112EA},
    {0x11300,0x11303}, {0x1133B,0x1133C}, {0x1133E,0x11344}, {0x11347,0x11348}, {0x1134B,0x1134D},
    {0x11357,0x11357}, {0x11362,0x11363}, {0x11366,0x1136C}, {0x11370,0x11374}, {0x113B8,0x113C0},
    {0x113C2,0x113C2}, {0x113C5,0x113C5}, {0x113C7,0x113CA}, {0x113CC,0x113D0}, {0x113D2,0x113D2},
    {0x113E1,0x113E2}, {0x11435,0x11446}, {0x1145E,0x1145E}, {0x114B0,0x114C3}, {0x115AF,0x115B5},
    {0x115B8,0x115C0}, {0x115DC,0x115DD}, {0x11630,0x11640}, {0x116AB,0x116B7}, {0x1171D,0x1172B},
    {0x1182C,0x1183A}, {0x11930,0x11935}, {0x11937,0x11938}, {0x1193B,0x1193E}, {0x11940,0x11940},
    {0x11942,0x11943}, {0x119D1,0x119D7}, {0x119DA,0x119E0}, {0x119E4,0x119E4}, {0x11A01,0x11A0A},
    {0x11A33,0x11A39}, {0x11A3B,0x11A3E}, {0x11A47,0x11A47}, {0x11A51,0x11A5B}, {0x11A8A,0x11A99},
    {0x11C2F,0x11C36}, {0x11C38,0x11C3F}, {0x11C92,0x11CA7}, {0x11CA9,0x11CB6}, {0x11D31,0x11D36},
    {0x11D3A,0x11D3A}, {0x11D3C,0x11D3D}, {0x11D3F,0x11D45}, {0x11D47,0x11D47}, {0x11D8A,0x11D8E},
    {0x11D90,0x11D91}, {0x11D93,0x11D97}, {0x11EF3,0x11EF6}, {0x11F00,0x11F01}, {0x11F03,0x11F03},
    {0x11F34,0x11F3A}, {0x11F3E,0x11F42}, {0x11F5A,0x11F5A}, {0x13440,0x13440}, {0x13447,0x13455},
    {0x1611E,0x1612F}, {0x16AF0,0x16AF4}, {0x16B30,0x16B36}, {0x16F4F,0x16F4F}, {0x16F51,0x16F87},
    {0x16F8F,0x16F92}, {0x16FE4,0x16FE4}, {0x16FF0,0x16FF1}, {0x1BC9D,0x1BC9E}, {0x1CF00,0x1CF2D},
    {0x1CF30,0x1CF46}, {0x1D165,0x1D169}, {0x1D16D,0x1D172}, {0x1D17B,0x1D182}, {0x1D185,0x1D18B},
    {0x1D1AA,0x1D1AD}, {0x1D242,0x1D244}, {0x1DA00,0x1DA36}, {0x1DA3B,0x1DA6C}, {0x1DA75,0x1DA75},
    {0x1DA84,0x1DA84}, {0x1DA9B,0x1DA9F}, {0x1DAA1,0x1DAAF}, {0x1E000,0x1E006}, {0x1E008,0x1E018},
    {0x1E01B,0x1E021}, {0x1E023,0x1E024}, {0x1E026,0x1E02A}, {0x1E08F,0x1E08F}, {0x1E130,0x1E136},
    {0x1E2AE,0x1E2AE}, {0x1E2EC,0x1E2EF}, {0x1E4EC,0x1E4EF}, {0x1E5EE,0x1E5EF}, {0x1E8D0,0x1E8D6},
    {0x1E944,0x1E94A}, {0xE0100,0xE01EF},
};
// {first, last, step} — step 2: every other codepoint (upper and lower case often alternate)
static const uint32_t uc_upper[166][3] = {   // \p{Lu} \p{Lt}
    {0xC0,0xD6,1}, {0xD8,0xDE,1}, {0x100,0x136,2}, {0x139,0x147,2}, {0x14A,0x178,2}, {0x179,0x17D,2},
    {0x181,0x182,1}, {0x184,0x186,2}, {0x187,0x189,2}, {0x18A,0x18B,1}, {0x18E,0x191,1}, {0x193,0x194,1},
    {0x196,0x198,1}, {0x19C,0x19D,1}, {0x19F,0x1A0,1}, {0x1A2,0x1A6,2}, {0x1A7,0x1A9,2}, {0x1AC,0x1AE,2},
    {0x1AF,0x1B1,2}, {0x1B2,0x1B3,1}, {0x1B5,0x1B7,2}, {0x1B8,0x1B8,1}, {0x1BC,0x1BC,1}, {0x1C4,0x1C5,1},
    {0x1C7,0x1C8,1}, {0x1CA,0x1CB,1}, {0x1CD,0x1DB,2}, {0x1DE,0x1EE,2}, {0x1F1,0x1F2,1}, {0x1F4,0x1F6,2},
    {0x1F7,0x1F8,1}, {0x1FA,0x232,2}, {0x23A,0x23B,1}, {0x23D,0x23E,1}, {0x241,0x243,2}, {0x244,0x246,1},
    {0x248,0x24E,2}, {0x370,0x372,2}, {0x376,0x376,1}, {0x37F,0x37F,1}, {0x386,0x388,2}, {0x389,0x38A,1},
    {0x38C,0x38E,2}, {0x38F,0x391,2}, {0x392,0x3A1,1}, {0x3A3,0x3AB,1}, {0x3CF,0x3CF,1}, {0x3D2,0x3D4,1},
    {0x3D8,0x3EE,2}, {0x3F4,0x3F4,1}, {0x3F7,0x3F9,2}, {0x3FA,0x3FA,1}, {0x3FD,0x42F,1}, {0x460,0x480,2},
    {0x48A,0x4C0,2}, {0x4C1,0x4CD,2}, {0x4D0,0x52E,2}, {0x531,0x556,1}, {0x10A0,0x10C5,1},
    {0x10C7,0x10C7,1}, {0x10CD,0x10CD,1}, {0x13A0,0x13F5,1}, {0x1C89,0x1C89,1}, {0x1C90,0x1CBA,1},
    {0x1CBD,0x1CBF,1}, {0x1E00,0x1E94,2}, {0x1E9E,0x1EFE,2}, {0x1F08,0x1F0F,1}, {0x1F18,0x1F1D,1},
    {0x1F28,0x1F2F,1}, {0x1F38,0x1F3F,1}, {0x1F48,0x1F4D,1}, {0x1F59,0x1F5F,2}, {0x1F68,0x1F6F,1},
    {0x1F88,0x1F8F,1}, {0x1F98,0x1F9F,1}, {0x1FA8,0x1FAF,1}, {0x1FB8,0x1FBC,1}, {0x1FC8,0x1FCC,1},
    {0x1FD8,0x1FDB,1}, {0x1FE8,0x1FEC,1}, {0x1FF8,0x1FFC,1}, {0x2102,0x2102,1}, {0x2107,0x2107,1},
    {0x210B,0x210D,1}, {0x2110,0x2112,1}, {0x2115,0x2115,1}, {0x2119,0x211D,1}, {0x2124,0x212A,2},
    {0x212B,0x212D,1}, {0x2130,0x2133,1}, {0x213E,0x213F,1}, {0x2145,0x2145,1}, {0x2183,0x2183,1},
    {0x2C00,0x2C2F,1}, {0x2C60,0x2C62,2}, {0x2C63,0x2C64,1}, {0x2C67,0x2C6D,2}, {0x2C6E,0x2C70,1},
    {0x2C72,0x2C72,1}, {0x2C75,0x2C75,1}, {0x2C7E,0x2C80,1}, {0x2C82,0x2CE2,2}, {0x2CEB,0x2CED,2},
    {0x2CF2,0x2CF2,1}, {0xA640,0xA66C,2}, {0xA680,0xA69A,2}, {0xA722,0xA72E,2}, {0xA732,0xA76E,2},
    {0xA779,0xA77D,2}, {0xA77E,0xA786,2}, {0xA78B,0xA78D,2}, {0xA790,0xA792,2}, {0xA796,0xA7AA,2},
    {0xA7AB,0xA7AE,1}, {0xA7B0,0xA7B4,1}, {0xA7B6,0xA7C4,2}, {0xA7C5,0xA7C7,1}, {0xA7C9,0xA7CB,2},
    {0xA7CC,0xA7CC,1}, {0xA7D0,0xA7D0,1}, {0xA7D6,0xA7DC,2}, {0xA7F5,0xA7F5,1}, {0xFF21,0xFF3A,1},
    {0x10400,0x10427,1}, {0x104B0,0x104D3,1}, {0x10570,0x1057A,1}, {0x1057C,0x1058A,1}, {0x1058C,0x10592,1},
    {0x10594,0x10595,1}, {0x10C80,0x10CB2,1}, {0x10D50,0x10D65,1}, {0x118A0,0x118BF,1}, {0x16E40,0x16E5F,1},
    {0x1D400,0x1D419,1}, {0x1D434,0x1D44D,1}, {0x1D468,0x1D481,1}, {0x1D49C,0x1D49E,2}, {0x1D49F,0x1D49F,1},
    {0x1D4A2,0x1D4A2,1}, {0x1D4A5,0x1D4A6,1}, {0x1D4A9,0x1D4AC,1}, {0x1D4AE,0x1D4B5,1}, {0x1D4D0,0x1D4E9,1},
    {0x1D504,0x1D505,1}, {0x1D507,0x1D50A,1}, {0x1D50D,0x1D514,1}, {0x1D516,0x1D51C,1}, {0x1D538,0x1D539,1},
    {0x1D53B,0x1D53E,1}, {0x1D540,0x1D544,1}, {0x1D546,0x1D546,1}, {0x1D54A,0x1D550,1}, {0x1D56C,0x1D585,1},
    {0x1D5A0,0x1D5B9,1}, {0x1D5D4,0x1D5ED,1}, {0x1D608,0x1D621,1}, {0x1D63C,0x1D655,1}, {0x1D670,0x1D689,1},
    {0x1D6A8,0x1D6C0,1}, {0x1D6E2,0x1D6FA,1}, {0x1D71C,0x1D734,1}, {0x1D756,0x1D76E,1}, {0x1D790,0x1D7A8,1},
    {0x1D7CA,0x1D7CA,1}, {0x1E900,0x1E921,1},
};
static const uint32_t uc_lower[177][3] = {   // \p{Ll}
    {0xB5,0xB5,1}, {0xDF,0xF6,1}, {0xF8,0xFF,1}, {0x101,0x137,2}, {0x138,0x148,2}, {0x149,0x177,2},
    {0x17A,0x17E,2}, {0x17F,0x180,1}, {0x183,0x185,2}, {0x188,0x188,1}, {0x18C,0x18D,1}, {0x192,0x192,1},
    {0x195,0x195,1}, {0x199,0x19B,1}, {0x19E,0x19E,1}, {0x1A1,0x1A5,2}, {0x1A8,0x1AA,2}, {0x1AB,0x1AD,2},
    {0x1B0,0x1B0,1}, {0x1B4,0x1B6,2}, {0x1B9,0x1BA,1}, {0x1BD,0x1BF,1}, {0x1C6,0x1C6,1}, {0x1C9,0x1C9,1},
    {0x1CC,0x1DC,2}, {0x1DD,0x1EF,2}, {0x1F0,0x1F0,1}, {0x1F3,0x1F5,2}, {0x1F9,0x233,2}, {0x234,0x239,1},
    {0x23C,0x23C,1}, {0x23F,0x240,1}, {0x242,0x242,1}, {0x247,0x24F,2}, {0x250,0x293,1}, {0x295,0x2AF,1},
    {0x371,0x373,2}, {0x377,0x377,1}, {0x37B,0x37D,1}, {0x390,0x390,1}, {0x3AC,0x3CE,1}, {0x3D0,0x3D1,1},
    {0x3D5,0x3D7,1}, {0x3D9,0x3EF,2}, {0x3F0,0x3F3,1}, {0x3F5,0x3F5,1}, {0x3F8,0x3F8,1}, {0x3FB,0x3FC,1},
    {0x430,0x45F,1}, {0x461,0x481,2}, {0x48B,0x4BF,2}, {0x4C2,0x4CE,2}, {0x4CF,0x52F,2}, {0x560,0x588,1},
    {0x10D0,0x10FA,1}, {0x10FD,0x10FF,1}, {0x13F8,0x13FD,1}, {0x1C80,0x1C88,1}, {0x1C8A,0x1C8A,1},
    {0x1D00,0x1D2B,1}, {0x1D6B,0x1D77,1}, {0x1D79,0x1D9A,1}, {0x1E01,0x1E95,2}, {0x1E96,0x1E9D,1},
    {0x1E9F,0x1EFF,2}, {0x1F00,0x1F07,1}, {0x1F10,0x1F15,1}, {0x1F20,0x1F27,1}, {0x1F30,0x1F37,1},
    {0x1F40,0x1F45,1}, {0x1F50,0x1F57,1}, {0x1F60,0x1F67,1}, {0x1F70,0x1F7D,1}, {0x1F80,0x1F87,1},
    {0x1F90,0x1F97,1}, {0x1FA0,0x1FA7,1}, {0x1FB0,0x1FB4,1}, {0x1FB6,0x1FB7,1}, {0x1FBE,0x1FBE,1},
    {0x1FC2,0x1FC4,1}, {0x1FC6,0x1FC7,1}, {0x1FD0,0x1FD3,1}, {0x1FD6,0x1FD7,1}, {0x1FE0,0x1FE7,1},
    {0x1FF2,0x1FF4,1}, {0x1FF6,0x1FF7,1}, {0x210A,0x210A,1}, {0x210E,0x210F,1}, {0x2113,0x2113,1},
    {0x212F,0x212F,1}, {0x2134,0x2134,1}, {0x2139,0x2139,1}, {0x213C,0x213D,1}, {0x2146,0x2149,1},
    {0x214E,0x214E,1}, {0x2184,0x2184,1}, {0x2C30,0x2C5F,1}, {0x2C61,0x2C61,1}, {0x2C65,0x2C66,1},
    {0x2C68,0x2C6C,2}, {0x2C71,0x2C73,2}, {0x2C74,0x2C76,2}, {0x2C77,0x2C7B,1}, {0x2C81,0x2CE3,2},
    {0x2CE4,0x2CE4,1}, {0x2CEC,0x2CEE,2}, {0x2CF3,0x2CF3,1}, {0x2D00,0x2D25,1}, {0x2D27,0x2D27,1},
    {0x2D2D,0x2D2D,1}, {0xA641,0xA66D,2}, {0xA681,0xA69B,2}, {0xA723,0xA72F,2}, {0xA730,0xA731,1},
    {0xA733,0xA771,2}, {0xA772,0xA778,1}, {0xA77A,0xA77C,2}, {0xA77F,0xA787,2}, {0xA78C,0xA78E,2},
    {0xA791,0xA793,2}, {0xA794,0xA795,1}, {0xA797,0xA7A9,2}, {0xA7AF,0xA7AF,1}, {0xA7B5,0xA7C3,2},
    {0xA7C8,0xA7CA,2}, {0xA7CD,0xA7CD,1}, {0xA7D1,0xA7DB,2}, {0xA7F6,0xA7F6,1}, {0xA7FA,0xA7FA,1},
    {0xAB30,0xAB5A,1}, {0xAB60,0xAB68,1}, {0xAB70,0xABBF,1}, {0xFB00,0xFB06,1}, {0xFB13,0xFB17,1},
    {0xFF41,0xFF5A,1}, {0x10428,0x1044F,1}, {0x104D8,0x104FB,1}, {0x10597,0x105A1,1}, {0x105A3,0x105B1,1},
    {0x105B3,0x105B9,1}, {0x105BB,0x105BC,1}, {0x10CC0,0x10CF2,1}, {0x10D70,0x10D85,1}, {0x118C0,0x118DF,1},
    {0x16E60,0x16E7F,1}, {0x1D41A,0x1D433,1}, {0x1D44E,0x1D454,1}, {0x1D456,0x1D467,1}, {0x1D482,0x1D49B,1},
    {0x1D4B6,0x1D4B9,1}, {0x1D4BB,0x1D4BD,2}, {0x1D4BE,0x1D4C3,1}, {0x1D4C5,0x1D4CF,1}, {0x1D4EA,0x1D503,1},
    {0x1D51E,0x1D537,1}, {0x1D552,0x1D56B,1}, {0x1D586,0x1D59F,1}, {0x1D5BA,0x1D5D3,1}, {0x1D5EE,0x1D607,1},
    {0x1D622,0x1D63B,1}, {0x1D656,0x1D66F,1}, {0x1D68A,0x1D6A5,1}, {0x1D6C2,0x1D6DA,1}, {0x1D6DC,0x1D6E1,1},
    {0x1D6FC,0x1D714,1}, {0x1D716,0x1D71B,1}, {0x1D736,0x1D74E,1}, {0x1D750,0x1D755,1}, {0x1D770,0x1D788,1},
    {0x1D78A,0x1D78F,1}, {0x1D7AA,0x1D7C2,1}, {0x1D7C4,0x1D7C9,1}, {0x1D7CB,0x1D7CB,1}, {0x1DF00,0x1DF09,1},
    {0x1DF0B,0x1DF1E,1}, {0x1DF25,0x1DF2A,1}, {0x1E922,0x1E943,1},
};

static int uc_in(const uint32_t (*r)[2], int n, unsigned cp) {
    int lo = 0, hi = n - 1;
    while (lo <= hi) {
        int mid = (lo + hi) >> 1;
        if (cp < r[mid][0]) hi = mid - 1;
        else if (cp > r[mid][1]) lo = mid + 1;
        else return 1;
    }
    return 0;
}

static int uc_in3(const uint32_t (*r)[3], int n, unsigned cp) {
    int lo = 0, hi = n - 1;
    while (lo <= hi) {
        int mid = (lo + hi) >> 1;
        if (cp < r[mid][0]) hi = mid - 1;
        else if (cp > r[mid][1]) lo = mid + 1;
        else return (cp - r[mid][0]) % r[mid][2] == 0;
    }
    return 0;
}

// class of a codepoint for the pre-tokenizer rules: \p{L}, \p{N}, \s (Unicode White_Space), or other.
// Only some rules tell marks (\p{M}) and the letter cases apart; for the rest marks are "other"
enum { UC_NONE, UC_LETTER, UC_UPPER, UC_LOWER, UC_MARK, UC_NUMBER, UC_SPACE, UC_OTHER };
#define UC_IN(tab, cp) uc_in(tab, (int)(sizeof(tab) / sizeof(tab[0])), cp)
#define UC_IN3(tab, cp) uc_in3(tab, (int)(sizeof(tab) / sizeof(tab[0])), cp)
static int uc_class(int pre, unsigned cp) {
    int cased = pre == PRE_GPT4O, marks = cased || pre == PRE_QWEN35;
    if (cp < 0x80) {
        if (cp >= 'a' && cp <= 'z') return cased ? UC_LOWER : UC_LETTER;
        if (cp >= 'A' && cp <= 'Z') return cased ? UC_UPPER : UC_LETTER;
        if (cp >= '0' && cp <= '9') return UC_NUMBER;
        if (cp == ' ' || (cp >= 0x09 && cp <= 0x0D)) return UC_SPACE;
        return UC_OTHER;
    }
    if (cp == 0x85 || cp == 0xA0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 ||
        cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000) return UC_SPACE;
    if (UC_IN(uc_letter, cp))
        return !cased ? UC_LETTER : UC_IN3(uc_upper, cp) ? UC_UPPER : UC_IN3(uc_lower, cp) ? UC_LOWER : UC_LETTER;
    if (UC_IN(uc_number, cp)) return UC_NUMBER;
    if (marks && UC_IN(uc_mark, cp)) return UC_MARK;
    return UC_OTHER;
}

static int uc_is_word(int c) { return c >= UC_LETTER && c <= UC_MARK; }   // [\p{L}\p{M}] where marks are told apart

// length of the contraction at cp[pos] ('s 't 'm 'd 're 've 'll), 0 if there is none
static int pt_contraction(const unsigned *cp, int n, int pos, int any_case) {
    if (pos + 1 >= n || cp[pos] != '\'') return 0;
    unsigned a = cp[pos + 1], b = pos + 2 < n ? cp[pos + 2] : 0;
    if (any_case) {
        if (a >= 'A' && a <= 'Z') a += 32;
        if (b >= 'A' && b <= 'Z') b += 32;
    }
    if (a == 's' || a == 't' || a == 'm' || a == 'd') return 2;
    return (a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l') ? 3 : 0;
}

// GPT-4o words from p: "up" = letters that are not lower case + marks, "low" = not upper case + marks.
// up*low+ (lead = 0) or up+low* (lead = 1), as a regex engine with backtracking matches them.
// Returns the end, or -1
static int pt_gpt4o_word(const uint8_t *cl, int n, int p, int lead) {
#define PT_UP(c)  ((c) == UC_UPPER || (c) == UC_LETTER || (c) == UC_MARK)
#define PT_LOW(c) ((c) == UC_LOWER || (c) == UC_LETTER || (c) == UC_MARK)
    int a = p;
    while (a < n && PT_UP(cl[a])) a++;
    if (lead && a == p) return -1;
    if (!lead && !(a < n && cl[a] == UC_LOWER)) {
        // up* took everything: it gives characters back until low+ finds one it accepts
        int q = a - 1;
        while (q >= p && !PT_LOW(cl[q])) q--;
        return q < p ? -1 : q + 1;
    }
    while (a < n && PT_LOW(cl[a])) a++;
    return a;
#undef PT_UP
#undef PT_LOW
}

// The BPE pre-tokenizer: splits the codepoints cp[0..n) (classes cl) the way the model's regex does,
// written out by hand like llama.cpp's unicode.cpp:
//   GPT-2:    's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
//   Llama 3:  (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
//   Qwen2:    the same as Llama 3 with \p{N} (one digit per piece)
//   Qwen 3.5: the same as Qwen2 with [\p{L}\p{M}] for \p{L}, so that marks stay inside words
//   GPT-4o:   words are split where the case changes and keep their contraction:
//             [^\r\n\p{L}\p{N}]?up*low+(?i:'s|...)?|[^\r\n\p{L}\p{N}]?up+low*(?i:'s|...)?  (see pt_gpt4o_word),
//             then \p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*| and the same spaces as Llama 3
// ends[k] = where piece k ends (exclusive); returns the number of pieces
static int pretok_split(int kind, const unsigned *cp, const uint8_t *cl, int n, int *ends) {
    int ne = 0, pos = 0, maxd = kind == PRE_QWEN2 || kind == PRE_QWEN35 ? 1 : 3;
#define PT_CP(i) ((i) < n ? cp[i] : 0xFFFFFFFFu)
#define PT_CL(i) ((i) < n ? cl[i] : UC_NONE)
#define PT_END(e) do { int e_ = (e); if (e_ > (ne ? ends[ne - 1] : 0)) ends[ne++] = e_; } while (0)
    while (pos < n) {
        unsigned c = cp[pos];
        int f = cl[pos];
        if (kind != PRE_GPT4O) {
            int k = pt_contraction(cp, n, pos, kind != PRE_GPT2);
            if (k) { pos += k; PT_END(pos); continue; }
        }
        if (kind == PRE_GPT2) {
            int f2 = c == ' ' ? PT_CL(pos + 1) : f;
            if (f2 == UC_LETTER || f2 == UC_NUMBER || f2 == UC_OTHER) {   // ' ?\p{L}+' ' ?\p{N}+' ' ?[^\s\p{L}\p{N}]+'
                pos += c == ' ';
                while (PT_CL(pos) == f2) pos++;
                PT_END(pos); continue;
            }
        } else {
            // may this character be the [^\r\n\p{L}\p{N}]? in front of a word?
            int lead = c != '\r' && c != '\n' && f != UC_NUMBER && (f == UC_MARK || !uc_is_word(f));
            if (kind == PRE_GPT4O) {
                int e = -1;
                for (int alt = 0; alt < 2 && e < 0; alt++) {
                    if (lead) e = pt_gpt4o_word(cl, n, pos + 1, alt);
                    if (e < 0) e = pt_gpt4o_word(cl, n, pos, alt);
                }
                if (e >= 0) { pos = e + pt_contraction(cp, n, e, 1); PT_END(pos); continue; }
            } else if (uc_is_word(f) || (lead && uc_is_word(PT_CL(pos + 1)))) {
                pos++;                                              // '[^\r\n\p{L}\p{N}]?\p{L}+'
                while (uc_is_word(PT_CL(pos))) pos++;
                PT_END(pos); continue;
            }
            if (f == UC_NUMBER) {                                   // '\p{N}{1,3}' (Qwen2: '\p{N}')
                int ini = pos;
                while (PT_CL(pos) == UC_NUMBER)
                    if (++pos - ini >= maxd) { PT_END(pos); ini = pos; }
                PT_END(pos); continue;
            }
            int f2 = c == ' ' ? PT_CL(pos + 1) : f;
            if (f2 == UC_OTHER) {                                   // ' ?[^\s\p{L}\p{N}]+[\r\n]*'
                pos += c == ' ';
                while (PT_CL(pos) == UC_OTHER || (kind == PRE_GPT4O && PT_CL(pos) == UC_MARK)) pos++;
                while (PT_CP(pos) == '\r' || PT_CP(pos) == '\n' || (kind == PRE_GPT4O && PT_CP(pos) == '/')) pos++;
                PT_END(pos); continue;
            }
        }
        int nws = 0, last_rn = 0;
        while (PT_CL(pos + nws) == UC_SPACE) {
            unsigned w = cp[pos + nws];
            if (kind != PRE_GPT2 && (w == '\r' || w == '\n')) last_rn = pos + nws + 1;
            nws++;
        }
        if (last_rn > 0) { pos = last_rn; PT_END(pos); continue; }                // '\s*[\r\n]+'
        if (nws > 1 && pos + nws < n) { pos += nws - 1; PT_END(pos); continue; }  // '\s+(?!\S)'
        if (nws > 0) { pos += nws; PT_END(pos); continue; }                       // '\s+'
        pos++; PT_END(pos);                                                       // anything else, alone
    }
#undef PT_CP
#undef PT_CL
#undef PT_END
    return ne;
}

// the UTF-8 character at s (at most n bytes): its codepoint and length; a broken sequence is one byte
static int utf8_next(const char *s, int n, unsigned *cp) {
    uint8_t c = (uint8_t)s[0];
    int l = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
    if (l > n) l = 1;
    for (int i = 1; i < l; i++)
        if (((uint8_t)s[i] & 0xC0) != 0x80) { l = 1; break; }
    if (l == 1) { *cp = c; return 1; }
    unsigned v = l == 2 ? (c & 0x1Fu) : l == 3 ? (c & 0x0Fu) : (c & 0x07u);
    for (int i = 1; i < l; i++) v = (v << 6) | ((uint8_t)s[i] & 0x3Fu);
    *cp = v;
    return l;
}

typedef struct { int *ids; int n, cap; } idbuf_t;

static void ids_push(idbuf_t *b, int id) {
    if (b->n == b->cap) { b->cap = b->cap * 2 + 16; b->ids = (int *)realloc(b->ids, (size_t)b->cap * sizeof(int)); }
    b->ids[b->n++] = id;
}

// a pair of neighbouring symbols that could merge: key orders the queue (BPE: the merge rank,
// SentencePiece: minus the piece score), then the leftmost pair first — as llama.cpp and HF do
typedef struct { double key; int left, right, size, id, lid, rid; } tok_cand_t;

// working memory of one tok_encode call: the symbols (a linked list over the text) and the queue
typedef struct {
    int *id, *prv, *nxt, *off, *len;   // per symbol: token (-1: none), neighbours, byte span
    int cap;
    tok_cand_t *h;                      // binary heap
    int hn, hcap;
} tok_work_t;

static int tok_work_reserve(tok_work_t *w, int n) {
    if (n <= w->cap) return 0;
    int c = n + 64;
    int **arr[5] = { &w->id, &w->prv, &w->nxt, &w->off, &w->len };
    for (int i = 0; i < 5; i++) {
        int *p = (int *)realloc(*arr[i], (size_t)c * sizeof(int));
        if (!p) return -1;
        *arr[i] = p;
    }
    w->cap = c;
    return 0;
}

static void tok_work_free(tok_work_t *w) {
    free(w->id); free(w->prv); free(w->nxt); free(w->off); free(w->len); free(w->h);
}

static int cand_before(const tok_cand_t *a, const tok_cand_t *b) {
    return a->key < b->key || (a->key == b->key && a->left < b->left);
}

static void cand_push(tok_work_t *w, tok_cand_t c) {
    if (w->hn == w->hcap) {
        int nc = w->hcap ? w->hcap * 2 : 256;
        tok_cand_t *p = (tok_cand_t *)realloc(w->h, (size_t)nc * sizeof(tok_cand_t));
        if (!p) return;   // out of memory: this pair simply does not merge
        w->h = p;
        w->hcap = nc;
    }
    int i = w->hn++;
    while (i > 0) {
        int up = (i - 1) / 2;
        if (!cand_before(&c, &w->h[up])) break;
        w->h[i] = w->h[up];
        i = up;
    }
    w->h[i] = c;
}

static tok_cand_t cand_pop(tok_work_t *w) {
    tok_cand_t top = w->h[0], last = w->h[--w->hn];
    int i = 0;
    for (;;) {
        int c = 2 * i + 1;
        if (c >= w->hn) break;
        if (c + 1 < w->hn && cand_before(&w->h[c + 1], &w->h[c])) c++;
        if (!cand_before(&w->h[c], &last)) break;
        w->h[i] = w->h[c];
        i = c;
    }
    if (w->hn > 0) w->h[i] = last;
    return top;
}

static void bpe_pair(const tok_t *t, tok_work_t *w, int a, int b) {
    if (a < 0 || b < 0) return;
    const tok_merge_t *m = tok_merge_find(t, w->id[a], w->id[b]);
    if (!m) return;
    tok_cand_t c = { (double)m->rank, a, b, 0, m->id, w->id[a], w->id[b] };
    cand_push(w, c);
}

// the merges on the symbols 0..k-1 of w (ids set; -1 = no token, never merges)
static void bpe_merge(const tok_t *t, tok_work_t *w, int k) {
    for (int i = 0; i < k; i++) { w->prv[i] = i - 1; w->nxt[i] = i + 1 < k ? i + 1 : -1; }
    w->hn = 0;
    for (int i = 0; i + 1 < k; i++) bpe_pair(t, w, i, i + 1);
    while (w->hn > 0) {
        tok_cand_t c = cand_pop(w);
        // stale: one of the two has merged with another neighbour since this pair was queued
        if (w->id[c.left] != c.lid || w->id[c.right] != c.rid || w->nxt[c.left] != c.right) continue;
        w->id[c.left] = c.id;
        w->id[c.right] = -1;
        int nx = w->nxt[c.right];
        w->nxt[c.left] = nx;
        if (nx >= 0) w->prv[nx] = c.left;
        bpe_pair(t, w, w->prv[c.left], c.left);
        bpe_pair(t, w, c.left, nx);
    }
}

// one pre-token (bytes s[0..n)) through the merges; map: room for 2n bytes
static void bpe_word(tok_t *t, tok_work_t *w, const uint8_t *s, int n, char *map, idbuf_t *out) {
    if (t->ignore_merges) {   // Llama 3: a pre-token that is one token as a whole is taken directly
        int mn = 0;
        for (int i = 0; i < n; i++) {
            unsigned cp = t->byte_cp[s[i]];
            if (cp < 0x80) map[mn++] = (char)cp;
            else { map[mn++] = (char)(0xC0 | (cp >> 6)); map[mn++] = (char)(0x80 | (cp & 0x3F)); }
        }
        int id = tok_lookup(t, map, (size_t)mn);
        if (id >= 0 && tok_normal(t, id)) { ids_push(out, id); return; }
    }
    if (tok_work_reserve(w, n) != 0) return;
    int k = 0;
    for (int i = 0; i < n; i++) {
        int id = t->byte_id[s[i]];
        if (id < 0) continue;   // no token for this byte (not a byte-level vocab): dropped, as before
        w->id[k++] = id;
    }
    if (k == 0) return;
    bpe_merge(t, w, k);
    for (int i = 0; i >= 0; i = w->nxt[i]) ids_push(out, w->id[i]);
}

static void bpe_segment(tok_t *t, tok_work_t *w, const char *s, int n, idbuf_t *out) {
    unsigned *cp = (unsigned *)malloc((size_t)n * sizeof(unsigned));
    uint8_t *cl = (uint8_t *)malloc((size_t)n);
    int *off = (int *)malloc(((size_t)n + 1) * sizeof(int));
    int *ends = (int *)malloc((size_t)n * sizeof(int));
    char *map = (char *)malloc((size_t)n * 2 + 1);
    if (cp && cl && off && ends && map) {
        int nc = 0;
        for (int i = 0; i < n; ) {
            unsigned c;
            int l = utf8_next(s + i, n - i, &c);
            cp[nc] = c; cl[nc] = (uint8_t)uc_class(t->pre, c); off[nc] = i; nc++;
            i += l;
        }
        off[nc] = n;
        int ne = pretok_split(t->pre, cp, cl, nc, ends);
        for (int k = 0, st = 0; k < ne; st = ends[k++])
            bpe_word(t, w, (const uint8_t *)s + off[st], off[ends[k]] - off[st], map, out);
    }
    free(cp); free(cl); free(off); free(ends); free(map);
}

// s with every space written as U+2581 (newly allocated, *en bytes), or NULL
static char *spaces_to_2581(const char *s, int n, int *en) {
    int spaces = 0, k = 0;
    for (int i = 0; i < n; i++) spaces += s[i] == ' ';
    char *e = (char *)malloc((size_t)n + 2 * (size_t)spaces + 1);
    if (!e) return NULL;
    for (int i = 0; i < n; i++) {
        if (s[i] == ' ') { e[k++] = (char)0xE2; e[k++] = (char)0x96; e[k++] = (char)0x81; }
        else e[k++] = s[i];
    }
    *en = k;
    return e;
}

// Gemma 4: runs of newlines and the text between them, each merged from its UTF-8 characters
static void chars_segment(tok_t *t, tok_work_t *w, const char *s, int n, idbuf_t *out) {
    int en = 0;
    char *e = spaces_to_2581(s, n, &en);
    if (!e) return;
    for (int st = 0, nd; st < en; st = nd) {
        int nl = e[st] == '\n';
        for (nd = st; nd < en && (e[nd] == '\n') == nl; ) nd++;
        if (nl) {   // a run of newlines that is one token is taken directly
            int id = tok_lookup(t, e + st, (size_t)(nd - st));
            if (id >= 0 && !tok_is_control(t, id)) { ids_push(out, id); continue; }
        }
        if (tok_work_reserve(w, nd - st) != 0) break;
        int k = 0;
        for (int i = st; i < nd; k++) {
            unsigned c;
            int l = utf8_next(e + i, nd - i, &c);
            w->off[k] = i; w->len[k] = l;
            w->id[k] = tok_lookup(t, e + i, (size_t)l);
            if (w->id[k] >= 0 && !tok_normal(t, w->id[k])) w->id[k] = -1;
            i += l;
        }
        bpe_merge(t, w, k);
        for (int i = 0; i >= 0; i = w->nxt[i]) {
            if (w->id[i] >= 0) { ids_push(out, w->id[i]); continue; }
            for (int j = 0; j < w->len[i]; j++) {   // a character without a token: its bytes
                int b = t->byte_tok[(uint8_t)e[w->off[i] + j]];
                if (b >= 0) ids_push(out, b);
            }
        }
    }
    free(e);
}

static void spm_pair(tok_t *t, tok_work_t *w, const char *s, int a, int b) {
    if (a < 0 || b < 0) return;
    int size = w->len[a] + w->len[b];
    int id = tok_lookup(t, s + w->off[a], (size_t)size);
    if (id < 0 || !tok_normal(t, id)) return;
    tok_cand_t c = { -(double)t->scores[id], a, b, size, id, 0, 0 };
    cand_push(w, c);
}

static void spm_segment(tok_t *t, tok_work_t *w, const char *s, int n, idbuf_t *out) {
    int en = 0;
    char *e = spaces_to_2581(s, n, &en);
    if (!e) return;
    if (tok_work_reserve(w, en) != 0) { free(e); return; }
    int k = 0;
    for (int i = 0; i < en; ) {   // one symbol per UTF-8 character
        unsigned c;
        int l = utf8_next(e + i, en - i, &c);
        w->off[k] = i; w->len[k] = l; w->prv[k] = k - 1; w->nxt[k] = k + 1; k++;
        i += l;
    }
    if (k == 0) { free(e); return; }
    w->nxt[k - 1] = -1;
    w->hn = 0;
    for (int i = 0; i + 1 < k; i++) spm_pair(t, w, e, i, i + 1);
    while (w->hn > 0) {
        tok_cand_t c = cand_pop(w);
        if (!w->len[c.left] || !w->len[c.right] || w->len[c.left] + w->len[c.right] != c.size ||
            w->nxt[c.left] != c.right) continue;   // stale
        w->len[c.left] = c.size;
        w->len[c.right] = 0;
        int nx = w->nxt[c.right];
        w->nxt[c.left] = nx;
        if (nx >= 0) w->prv[nx] = c.left;
        spm_pair(t, w, e, w->prv[c.left], c.left);
        spm_pair(t, w, e, c.left, nx);
    }
    for (int i = 0; i >= 0; i = w->nxt[i]) {
        int id = tok_lookup(t, e + w->off[i], (size_t)w->len[i]);
        if (id >= 0 && tok_normal(t, id)) { ids_push(out, id); continue; }
        for (int j = 0; j < w->len[i]; j++) {   // not a piece: its bytes
            int b = t->byte_tok[(uint8_t)e[w->off[i] + j]];
            if (b >= 0) ids_push(out, b);
        }
    }
    free(e);
}

// the longest user-defined token at s (n bytes left), or -1
static int tok_match_ud(const tok_t *t, const char *s, size_t n, size_t *len) {
    if (!t->ud) return -1;
    int c = (uint8_t)s[0];
    for (int j = t->ud_first[c]; j < t->ud_first[c + 1]; j++) {
        const char *u = t->tokens[t->ud[j]];
        size_t l = strlen(u);
        if (l <= n && memcmp(u, s, l) == 0) { *len = l; return t->ud[j]; }
    }
    return -1;
}

static void tok_encode_segment(tok_t *t, tok_work_t *w, const char *s, int n, idbuf_t *out) {
    if (t->mode == TOK_BPE) bpe_segment(t, w, s, n, out);
    else if (t->mode == TOK_BPE_CHARS) chars_segment(t, w, s, n, out);
    else spm_segment(t, w, s, n, out);
}

// text → token ids (newly allocated, *out_n of them; NULL when there are none)
static int *tok_encode(tok_t *t, const char *text, int add_bos, int *out_n) {
    if (t->mode == TOK_GREEDY) return tok_encode_greedy(t, text, add_bos, out_n);
    idbuf_t b = { NULL, 0, 0 };
    if (add_bos && t->bos_id >= 0) ids_push(&b, t->bos_id);
    tok_work_t w;
    memset(&w, 0, sizeof(w));
    size_t n = strlen(text), seg = 0, i = 0;
    while (i < n) {
        size_t ul = 0;
        int ud = tok_match_ud(t, text + i, n - i, &ul);
        if (ud < 0) { i++; continue; }
        if (i > seg) tok_encode_segment(t, &w, text + seg, (int)(i - seg), &b);
        ids_push(&b, ud);
        i += ul;
        seg = i;
    }
    if (n > seg) tok_encode_segment(t, &w, text + seg, (int)(n - seg), &b);
    tok_work_free(&w);
    *out_n = b.n;
    return b.ids;
}

// --- building the chat sequence: role tokens are added by id, not as text ---
// encoding "<end_of_turn>" as text fails after punctuation because longest-match grabs ".<" as an
// ordinary token, so the model never sees the end of turn; control tokens are excluded from text matching (tok_encode)

// The text between two special tokens is collected and tokenized in one piece: cutting it ("[INST]", " ",
// message) would keep the merges from working across the cuts
typedef struct { idbuf_t out; char *txt; size_t n, cap; } chatbuf_t;

static void chat_flush(tok_t *t, chatbuf_t *b) {
    if (b->n == 0) return;
    char *s = b->txt;
    s[b->n] = 0;
    b->n = 0;
    if (t->space_prefix && t->tmpl != TMPL_GEMMA) {
        // SentencePiece vocabs start the text after a special token with a space (one byte is kept free for it)
        if (t->tmpl == TMPL_PHI3)   // Phi-3's special tokens also swallow the whitespace that follows them
            while (*s == ' ' || (*s >= '\t' && *s <= '\r')) s++;
        if (!*s) return;
        if (*s != ' ') {
            if (s == b->txt) memmove(s + 1, s, strlen(s) + 1);
            else s--;
            *s = ' ';
        }
    }
    int k = 0;
    int *v = tok_encode(t, s, 0, &k);
    for (int i = 0; i < k; i++) ids_push(&b->out, v[i]);
    free(v);
}

// plain text = a then c (c may be NULL)
static void ids_push_text(tok_t *t, chatbuf_t *b, const char *a, const char *c) {
    for (int part = 0; part < 2; part++) {
        const char *s = part ? c : a;
        size_t l = s ? strlen(s) : 0;
        if (l == 0) continue;
        if (b->n + l + 2 > b->cap) {
            size_t nc = (b->n + l) * 2 + 64;
            char *p = (char *)realloc(b->txt, nc);
            if (!p) return;
            b->txt = p;
            b->cap = nc;
        }
        memcpy(b->txt + b->n, s, l);
        b->n += l;
    }
    if (t->mode == TOK_GREEDY) chat_flush(t, b);   // as it always was
}

// special token by name — by id if present in the vocab, otherwise as text (old vocabs without it)
static void ids_push_special(tok_t *t, chatbuf_t *b, const char *name) {
    int id = tok_lookup(t, name, strlen(name));
    if (id >= 0) { chat_flush(t, b); ids_push(&b->out, id); }
    else ids_push_text(t, b, name, NULL);
}

// encodes the conversation with the model's template and ends by opening the assistant turn.
// close_prev: closes the model's previous reply first (console mode: everything before is in the cache,
// and the stop token that ended the reply was never passed through forward)
static int *encode_chat(tok_t *t, msg_t *msgs, int n_msgs, int add_bos, int close_prev, int *out_n) {
    chatbuf_t b = { { NULL, 0, 0 }, NULL, 0, 0 };
    if (add_bos && t->bos_id >= 0) ids_push(&b.out, t->bos_id);

    switch (t->tmpl) {
    case TMPL_CHATML:
        if (close_prev) { ids_push_special(t, &b, "<|im_end|>"); ids_push_text(t, &b, "\n", NULL); }
        else if (t->tmpl_effort) {
            char eff[64];
            snprintf(eff, sizeof(eff), "Reasoning effort is set to %s.", t->effort ? t->effort : "off");
            ids_push_special(t, &b, "<|im_start|>");
            ids_push_text(t, &b, "system\n", eff);
            ids_push_special(t, &b, "<|im_end|>");
            ids_push_text(t, &b, "\n", NULL);
        }
        for (int i = 0; i < n_msgs; i++) {
            char hdr[24];
            snprintf(hdr, sizeof(hdr), "%.15s\n", msgs[i].role);
            ids_push_special(t, &b, "<|im_start|>");
            if (t->tmpl_effort && strcmp(msgs[i].role, "assistant") == 0) {
                // earlier replies keep their thoughts, as the template does (preserve_thinking is on by default)
                ids_push_text(t, &b, hdr, NULL);
                ids_push_special(t, &b, "<think>");
                if (msgs[i].reasoning && msgs[i].reasoning[0]) ids_push_text(t, &b, msgs[i].reasoning, NULL);
                ids_push_special(t, &b, "</think>");
                ids_push_text(t, &b, msgs[i].content, NULL);
            } else ids_push_text(t, &b, hdr, msgs[i].content);
            ids_push_special(t, &b, "<|im_end|>");
            ids_push_text(t, &b, "\n", NULL);
        }
        ids_push_special(t, &b, "<|im_start|>");
        ids_push_text(t, &b, "assistant\n", NULL);
        if (t->tmpl_effort) {
            ids_push_special(t, &b, "<think>");                      // the model writes its thoughts here,
            if (!tok_thinks(t)) ids_push_special(t, &b, "</think>");  // or, with the effort off, none
        }
        break;
    case TMPL_LLAMA3:
        if (close_prev) ids_push_special(t, &b, "<|eot_id|>");
        for (int i = 0; i < n_msgs; i++) {
            ids_push_special(t, &b, "<|start_header_id|>");
            ids_push_text(t, &b, msgs[i].role, NULL);
            ids_push_special(t, &b, "<|end_header_id|>");
            ids_push_text(t, &b, "\n\n", msgs[i].content);
            ids_push_special(t, &b, "<|eot_id|>");
        }
        ids_push_special(t, &b, "<|start_header_id|>");
        ids_push_text(t, &b, "assistant", NULL);
        ids_push_special(t, &b, "<|end_header_id|>");
        ids_push_text(t, &b, "\n\n", NULL);
        break;
    case TMPL_MISTRAL: {
        if (close_prev) ids_push_special(t, &b, "</s>");
        // system is merged into the first user message that follows
        const char *sys = NULL;
        for (int i = 0; i < n_msgs; i++) {
            if (strcmp(msgs[i].role, "system") == 0) { sys = msgs[i].content; continue; }
            if (strcmp(msgs[i].role, "assistant") == 0) {
                ids_push_text(t, &b, " ", msgs[i].content);
                ids_push_special(t, &b, "</s>");
            } else {
                ids_push_special(t, &b, "[INST]");
                if (sys) {
                    ids_push_text(t, &b, " ", sys);
                    ids_push_text(t, &b, "\n\n", msgs[i].content);
                    sys = NULL;
                } else ids_push_text(t, &b, " ", msgs[i].content);
                ids_push_text(t, &b, " ", NULL);
                ids_push_special(t, &b, "[/INST]");
            }
        }
        break;
    }
    case TMPL_PHI3: { // <|role|>\n...<|end|>\n (Phi-3/3.5) or <|role|>...<|end|> (Phi-4-mini)
        const char *nl = t->tmpl_nl ? "\n" : "";
        if (close_prev) { ids_push_special(t, &b, "<|end|>"); ids_push_text(t, &b, nl, NULL); }
        for (int i = 0; i < n_msgs; i++) {
            const char *role = strcmp(msgs[i].role, "assistant") == 0 ? "<|assistant|>"
                             : strcmp(msgs[i].role, "system") == 0    ? "<|system|>" : "<|user|>";
            ids_push_special(t, &b, role);
            ids_push_text(t, &b, nl, msgs[i].content);
            ids_push_special(t, &b, "<|end|>");
            ids_push_text(t, &b, nl, NULL);
        }
        ids_push_special(t, &b, "<|assistant|>");
        ids_push_text(t, &b, nl, NULL);
        break;
    }
    case TMPL_PHI4: // <|im_start|>role<|im_sep|>...<|im_end|> — ChatML without newlines
        if (close_prev) ids_push_special(t, &b, "<|im_end|>");
        for (int i = 0; i < n_msgs; i++) {
            ids_push_special(t, &b, "<|im_start|>");
            ids_push_text(t, &b, msgs[i].role, NULL);
            ids_push_special(t, &b, "<|im_sep|>");
            ids_push_text(t, &b, "", msgs[i].content);
            ids_push_special(t, &b, "<|im_end|>");
        }
        ids_push_special(t, &b, "<|im_start|>");
        ids_push_text(t, &b, "assistant", NULL);
        ids_push_special(t, &b, "<|im_sep|>");
        break;
    case TMPL_GEMMA4: // <|turn>role\n...<turn|>\n — with a separate system role, the reply ends with <turn|>
        if (close_prev) { ids_push_special(t, &b, "<turn|>"); ids_push_text(t, &b, "\n", NULL); }
        for (int i = 0; i < n_msgs; i++) {
            const char *role = strcmp(msgs[i].role, "assistant") == 0 ? "model\n"
                             : strcmp(msgs[i].role, "system") == 0    ? "system\n" : "user\n";
            ids_push_special(t, &b, "<|turn>");
            ids_push_text(t, &b, role, msgs[i].content);
            ids_push_special(t, &b, "<turn|>");
            ids_push_text(t, &b, "\n", NULL);
        }
        ids_push_special(t, &b, "<|turn>");
        ids_push_text(t, &b, "model\n", NULL);
        if (t->tmpl_nothink) {
            ids_push_special(t, &b, "<|channel>");
            ids_push_text(t, &b, "thought\n", NULL);
            ids_push_special(t, &b, "<channel|>");
        }
        break;
    default: // TMPL_GEMMA — no separate system role: treat it as a user turn
        if (close_prev) { ids_push_special(t, &b, "<end_of_turn>"); ids_push_text(t, &b, "\n", NULL); }
        for (int i = 0; i < n_msgs; i++) {
            const char *role = strcmp(msgs[i].role, "assistant") == 0 ? "model\n" : "user\n";
            ids_push_special(t, &b, "<start_of_turn>");
            ids_push_text(t, &b, role, msgs[i].content);
            ids_push_special(t, &b, "<end_of_turn>");
            ids_push_text(t, &b, "\n", NULL);
        }
        ids_push_special(t, &b, "<start_of_turn>");
        ids_push_text(t, &b, "model\n", NULL);
        break;
    }
    chat_flush(t, &b);
    free(b.txt);
    *out_n = b.out.n;
    return b.out.ids;
}

// next user turn in console mode; the first turn (pos == 0) starts with BOS, later ones close the previous reply
static int *encode_turn(tok_t *t, const char *msg, int pos, int *out_n) {
    msg_t one;
    snprintf(one.role, sizeof(one.role), "user");
    one.content = (char *)msg;
    one.reasoning = NULL;
    return encode_chat(t, &one, 1, pos == 0 && t->add_bos, pos > 0, out_n);
}

// is this token a non-printing control token? (token_type=3 CONTROL or special-token shape)
static int tok_is_special(tok_t *t, int id) {
    if (tok_is_control(t, id)) return 1;
    const char *w = t->tokens[id];
    size_t n = strlen(w);
    if (t->is_bpe)
        return n >= 4 && w[0] == '<' && w[1] == '|' && w[n - 2] == '|' && w[n - 1] == '>';
    return n >= 2 && w[0] == '<' && w[n - 1] == '>';
}

// decode a token into a text buffer
static int tok_text(tok_t *t, int id, char *buf, int cap) {
    if (id < 0 || id >= t->n_tokens || cap < 8) return 0;
    const char *w = t->tokens[id];
    size_t n = strlen(w);
    unsigned int b;
    if (!t->is_bpe && n == 6 && sscanf(w, "<0x%02X>", &b) == 1) {
        buf[0] = (char)(b & 0xFF);
        return 1;
    }
    if (tok_is_special(t, id)) return 0;
    int o = 0;
    if (t->is_bpe) {
        // every mapped codepoint goes back to its original byte
        for (size_t i = 0; i < n && o < cap - 4; ) {
            unsigned cp;
            int l = utf8_decode(w + i, &cp);
            if (cp < 512 && t->cp_byte[cp] >= 0) buf[o++] = (char)t->cp_byte[cp];
            else for (int k = 0; k < l && o < cap - 4; k++) buf[o++] = w[i + k];
            i += l;
        }
        return o;
    }
    for (size_t i = 0; i < n && o < cap - 4; i++) {
        // U+2581 (E2 96 81) → space
        if (i + 2 < n && (uint8_t)w[i] == 0xE2 && (uint8_t)w[i+1] == 0x96 && (uint8_t)w[i+2] == 0x81) {
            buf[o++] = ' ';
            i += 2;
        } else buf[o++] = w[i];
    }
    return o;
}

// <0xXX> bytes (and BPE tokens) may split one character (e.g. Arabic) across several tokens, and streaming
// output fflushes after every token — so we hold back an incomplete sequence until it completes, to avoid garbage on the console
static uint8_t g_u8_pend[4];
static int g_u8_have, g_u8_need;

static void out_flush_pending(void) {
    if (g_u8_have) fwrite(g_u8_pend, 1, (size_t)g_u8_have, stdout);
    g_u8_have = g_u8_need = 0;
}

static void out_byte(uint8_t c) {
    if (g_u8_need) {
        if ((c & 0xC0) == 0x80) {
            g_u8_pend[g_u8_have++] = c;
            if (g_u8_have == g_u8_need) out_flush_pending();
            return;
        }
        out_flush_pending(); // broken sequence: print it as-is and continue
    }
    int need = (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 0;
    if (need) { g_u8_pend[0] = c; g_u8_have = 1; g_u8_need = need; }
    else putchar(c);
}

// decode one token for streaming output
static void tok_print(tok_t *t, int id) {
    char buf[512];
    int n = tok_text(t, id, buf, sizeof(buf));
    for (int i = 0; i < n; i++) out_byte((uint8_t)buf[i]);
}

// =========================================================================
// Next-token selection (sampling): repeat penalty → temperature → top-k → top-p → draw
// temp <= 0 means greedy (argmax) — deterministic, useful for tests and comparison with llama.cpp
// =========================================================================

typedef struct { float v; int id; } cand_t;

typedef struct {
    float temp, top_p, repeat_penalty;
    int top_k, repeat_last_n;  // top_k <= 0 = unlimited
    uint64_t rng;              // RNG state (the seed)
    cand_t *cand;              // workspace: n_vocab candidates
} sampler_t;

// xorshift64* → [0,1) with 24-bit precision
static float rng_uniform(uint64_t *s) {
    return (float)(rng_next(s) >> 40) / 16777216.0f;
}

static int int_cmp_asc(const void *a, const void *b) {
    int x = *(const int *)a, y = *(const int *)b;
    return (x > y) - (x < y);
}

static int cand_cmp_desc(const void *a, const void *b) {
    float x = ((const cand_t *)a)->v, y = ((const cand_t *)b)->v;
    return (x < y) - (x > y);
}

// fills out with the top k values sorted descending and returns their count
static int top_k_select(const float *logits, int n, int k, cand_t *out) {
    // a large k: one sort of everything (the insertion below costs n·k — far too slow for k in the
    // thousands with a vocabulary of 150-260k); out has room for n entries
    if (k <= 0 || k >= n || k > 256) {
        for (int i = 0; i < n; i++) { out[i].v = logits[i]; out[i].id = i; }
        qsort(out, (size_t)n, sizeof(cand_t), cand_cmp_desc);
        return k <= 0 || k >= n ? n : k;
    }
    // insertion into a small sorted array — most of the vocab is rejected with one comparison against the smallest
    int m = 0;
    for (int i = 0; i < n; i++) {
        float v = logits[i];
        if (m == k && !(v > out[k - 1].v)) continue;
        int j = m < k ? m++ : k - 1;
        while (j > 0 && out[j - 1].v < v) { out[j] = out[j - 1]; j--; }
        out[j].v = v; out[j].id = i;
    }
    return m;
}

// hist = conversation tokens so far (for the repeat penalty). Modifies logits in place
static int sample_next(sampler_t *s, tok_t *tk, float *logits, int n_vocab,
                       const int *hist, int n_hist) {
    if (s->repeat_penalty > 0.0f && s->repeat_penalty != 1.0f && s->repeat_last_n > 0) {
        int start = n_hist > s->repeat_last_n ? n_hist - s->repeat_last_n : 0, L = n_hist - start;
        // every distinct token of the window once — found in a sorted copy (checking each token against
        // all earlier ones was O(L²) per generated token, slow for a long repeat_last_n)
        int *u = L > 0 ? (int *)malloc((size_t)L * sizeof(int)) : NULL;
        if (u) {
            memcpy(u, hist + start, (size_t)L * sizeof(int));
            qsort(u, (size_t)L, sizeof(int), int_cmp_asc);
            for (int i = 0; i < L; i++) {
                int id = u[i];
                if (i > 0 && u[i - 1] == id) continue;
                // stop tokens (<end_of_turn> in the template) are not penalized, otherwise the model hesitates to end its reply
                if (id < 0 || id >= n_vocab || tok_is_stop(tk, id)) continue;
                logits[id] = logits[id] > 0.0f ? logits[id] / s->repeat_penalty
                                               : logits[id] * s->repeat_penalty;
            }
            free(u);
        }
    }
    if (s->temp <= 0.0f) return argmax_f(logits, n_vocab);

    cand_t *c = s->cand;
    int n;
    if (s->top_k > 0) n = top_k_select(logits, n_vocab, s->top_k, c);
    else {
        // without top-k: ignore anything with probability < e^-20 of the top (total < 0.06% even with 262k tokens)
        // instead of sorting the whole vocab for every token
        float cut = logits[argmax_f(logits, n_vocab)] - 20.0f * s->temp;
        n = 0;
        for (int i = 0; i < n_vocab; i++)
            if (logits[i] > cut) { c[n].v = logits[i]; c[n].id = i; n++; }
        qsort(c, (size_t)n, sizeof(cand_t), cand_cmp_desc);
    }
    // every logit NaN or -inf (a numerical blow-up): no candidate passed the cut, and c[0] / c[keep - 1]
    // below would read an empty array (c[-1]) — fall back to argmax
    if (n <= 0) return argmax_f(logits, n_vocab);
    float mx = c[0].v, sum = 0.0f;
    for (int i = 0; i < n; i++) { c[i].v = expf((c[i].v - mx) / s->temp); sum += c[i].v; }

    // top-p: smallest set of most-probable tokens whose sum reaches top_p — at least one
    int keep = n;
    if (s->top_p > 0.0f && s->top_p < 1.0f) {
        float cum = 0.0f, lim = s->top_p * sum;
        for (int i = 0; i < n; i++) {
            cum += c[i].v;
            if (cum >= lim) { keep = i + 1; break; }
        }
    }
    float tot = 0.0f;
    for (int i = 0; i < keep; i++) tot += c[i].v;
    float r = rng_uniform(&s->rng) * tot;
    for (int i = 0; i < keep; i++) {
        r -= c[i].v;
        if (r < 0.0f) return c[i].id;
    }
    return c[keep - 1].id;
}

// =========================================================================
// The model: config + weights + preallocated buffers
// =========================================================================

#define MAX_LAYERS 128
#define SPEC_MAX 8               // speculative decoding: most tokens drafted per step

typedef struct {
    float *attn_norm;
    tensor_t *wq, *wk, *wv, *wo;
    float *bq, *bk, *bv;           // optional biases (Qwen2)
    float *q_norm, *k_norm;        // size = head dim (Gemma/Qwen3, may be NULL)
    float *attn_post_norm;         // optional (Gemma only)
    float *ffn_norm;
    tensor_t *ffn_gate, *ffn_up, *ffn_down;
    // MoE (qwen3moe): router + experts stacked 3D [cols, rows, n_expert] — pointers into the mmap
    tensor_t *ffn_gate_inp;        // NULL = dense FFN layer
    tensor_t *ffn_gate_exps, *ffn_up_exps, *ffn_down_exps;
    int exps_gu;                   // 1: ffn_gate_exps holds [gate | up] rows per expert (ffn_gate_up_exps)
    float *ffn_post_norm;
    tensor_t *ple_inp_gate, *ple_proj;
    float *ple_post_norm;
    float out_scale;
    int head_dim, n_head, n_head_kv, kv_dim, q_dim, ff_dim;
} layer_t;

typedef struct {
    gguf_t *g;
    // config
    char arch_name[32];
    int is_gemma;        // Gemma behaviour: embedding scaling, mandatory norms, GELU
    // attention differences: Gemma 4 = V norm and scale 1.0; Gemma 3 no V norm, scale 1/√qpas
    // and RoPE scaling on global layers; others no V norm and scale 1/√head_dim (attn_scale = 0)
    int v_norm;
    float attn_scale;
    double rope_scale;   // freq_scale for global layers only
    float rope_mscale;   // cos/sin factor: LongRoPE attention factor (Phi 128k models), otherwise 1
    int act_gelu;        // 1 = GELU (Gemma), 0 = SiLU (Qwen/Mistral/Llama/Phi)
    int rope_neox;       // 1 = halves (Gemma/Qwen/Phi), 0 = pairs (Llama/Mistral)
    float embd_scale;
    int n_layer, n_embd, n_ple, n_swa, n_kv_from_start;
    int n_rot, n_rot_swa;
    double rope_base, rope_base_swa;
    float norm_eps, final_softcap;
    int is_swa[MAX_LAYERS];
    int kv_donor[MAX_LAYERS];
    int n_ctx, n_vocab;
    int n_expert, n_expert_used, ff_exp;   // MoE — 0 = dense model
    float moe_wscale;                      // expert_weights_scale (0 or 1 = none)
    int prompt_cpu;                        // 1: the CPU reads prompts, the GPU generates (gpu_prompt_pick)
    struct q4_s *q4;                       // Qwen 4 (qwen4exp) — NULL for every other architecture

    tensor_t *tok_embd, *output;
    float *output_norm;
    tensor_t *ple_tok_embd, *ple_model_proj;
    float *ple_proj_norm;
    float *rope_freqs;          // may be NULL
    int rope_freqs_n;

    layer_t layers[MAX_LAYERS];

    // KV cache: per owning layer — ring buffer for SWA to save memory
    float *cache_k[MAX_LAYERS], *cache_v[MAX_LAYERS];
    int cache_cap[MAX_LAYERS]; // number of stored positions

    // TurboQuant (FASTGGUF_KV=turbo): quantized cache instead of f32
    int kvq, kvq_kbits, kvq_vbits;  // kvq==2: debug mode — computes both paths and prints the error
    uint8_t *cache_kq[MAX_LAYERS], *cache_vq[MAX_LAYERS];
    int kq_stride[MAX_LAYERS], vq_stride[MAX_LAYERS]; // bytes per position (all heads)
    float *dbg_q, *dbg_o, *dbg_scores; // debug mode only

    int n_gpu;     // weight matrices of this model in VRAM

    // track the tokens resident in the cache (to reuse the prefix between requests)
    int *seq_ids;  // tokens at positions 0..seq_len-1
    int seq_len;

    // buffers allocated once (zero allocations inside forward)
    float *x, *cur, *q, *k, *v, *attn_out, *ao, *f;
    float *gate, *up, *ffn_out, *scores;
    float *ple_in, *ple_t, *ple_t2, *logits;
    float *moe_probs, *moe_w, *moe_h;  // router probabilities, weights of the selected experts, SiLU(gate)·up per expert
    int *moe_sel;                      // indices of the selected experts (n_expert_used)
    q8_blk_t *moe_xq;                  // down input quantized for every selected expert
    q8k_blk_t *moe_xk;                 // the same, as 256-element blocks (K-quant experts)
    cand_t *cand;   // sampling workspace (n_vocab)
    // prompt batches (allocated on first use): FG_BATCH rows each; ld_* = row length
    float *bx, *bcur, *bq, *bk, *bv, *batt, *bao, *bf, *bgate, *bup, *bffn, *bscores;
    float *ascores; int ald;     // attn_rows scratch: 4 rows of ald floats per thread
    float *blogits;              // speculative decoding: logits of every checked token [SPEC_MAX+1][n_vocab]
    int ld_q, ld_kv, ld_ff;
} model_t;

// loads a whole tensor into a new float array
static float *load_f32(gguf_t *g, const char *name, int *out_n) {
    tensor_t *t = tensor_find(g, name);
    if (!t) return NULL;
    uint64_t n = 1;
    for (int i = 0; i < t->n_dims; i++) n *= t->ne[i];
    if (n == 0 || n > (uint64_t)INT32_MAX) return NULL;   // the count is an int from here on
    float *out = (float *)malloc((size_t)n * sizeof(float));
    if (!out) return NULL;
    if (dequantize_row(t->type, t->data, out, (int)n) != 0) { free(out); return NULL; }
    if (out_n) *out_n = (int)n;
    return out;
}

static float *must_f32(gguf_t *g, const char *name, int *out_n, int *err) {
    float *p = load_f32(g, name, out_n);
    if (!p) { fprintf(stderr, "missing tensor: %s\n", name); *err = 1; }
    return p;
}

static tensor_t *must_tensor(gguf_t *g, const char *name, int *err) {
    tensor_t *t = tensor_find(g, name);
    if (!t) { fprintf(stderr, "missing tensor: %s\n", name); *err = 1; }
    return t;
}

// rows r0..r0+n-1 of a 2D matrix as a matrix of its own, pointing into the same data: fused tensors
// (Phi-3: Q/K/V in attn_qkv, gate/up in ffn_up) become separate matrices without a copy, so every
// kernel, the repacking and the GPU upload treat them like any other weight. Freed by model_free
static tensor_t *tensor_view_rows(const tensor_t *t, int64_t r0, int64_t n) {
    tensor_t *v = (tensor_t *)malloc(sizeof(tensor_t));
    if (!v) return NULL;
    *v = *t;
    uint64_t stride = row_stride(t->type, t->ne[0]);
    v->ne[1] = (uint64_t)n;
    v->data = t->data + (uint64_t)r0 * stride;
    v->nbytes = (uint64_t)n * stride;
    v->gpu = NULL;
    v->rp = NULL;
    return v;
}

// stacked expert tensor [cols, rows, n]: one 2D matrix per expert, contiguous in the file
static int exps_shape_ok(const tensor_t *t, int cols, int rows, int n) {
    return t->n_dims == 3 && t->ne[0] == (uint64_t)cols && t->ne[1] == (uint64_t)rows &&
           t->ne[2] == (uint64_t)n;
}

static double now_sec(void);
static void gpu_auto_pick(model_t *m);
static void gpu_prompt_pick(model_t *m, double tg);
static int gpu_fits_ram(uint64_t gpu_bytes);
static int q4_load(model_t *m, gguf_t *g, const char *arch, int n_ctx);
static float *q4_forward(model_t *m, int token, int pos);

// number of elements of a tensor, -1 if it is absent
static int64_t tensor_numel(gguf_t *g, const char *name) {
    tensor_t *t = tensor_find(g, name);
    if (!t) return -1;
    int64_t n = 1;
    for (int i = 0; i < t->n_dims; i++) n *= (int64_t)t->ne[i];
    return n;
}

// a matrix is [cols = ne[0], rows]: matvec reads cols values of its input and writes rows values of its
// output. rows < 0 = any number of rows
static int shape_mat(const tensor_t *t, int cols, int64_t rows) {
    if (!t) return 0;
    int64_t r = tensor_rows((tensor_t *)t);
    if (t->ne[0] == (uint64_t)cols && (rows < 0 || r == rows)) return 0;
    fprintf(stderr, "bad shape: %s is [%llu x %lld], expected [%d x %lld]\n", t->name,
            (unsigned long long)t->ne[0], (long long)r, cols, (long long)(rows < 0 ? r : rows));
    return -1;
}

// a vector (norm weight, bias) must have want values; an absent one is handled where it is loaded
static int shape_vec(gguf_t *g, const char *name, int64_t want) {
    int64_t n = tensor_numel(g, name);
    if (n < 0 || n == want) return 0;
    fprintf(stderr, "bad shape: %s has %lld values, expected %lld\n", name, (long long)n, (long long)want);
    return -1;
}

// The shapes the forward pass assumes, checked once after loading. Every buffer is sized from the
// metadata (n_embd, the q/kv/ff widths, n_vocab), so a tensor that disagrees would make matvec read past
// its input or write past its output, and a norm weight that is too short would be read past its end
static int model_check_shapes(model_t *m, gguf_t *g) {
    int E = m->n_embd, bad = 0;
    char nm[160];
    bad |= shape_mat(m->tok_embd, E, -1);
    bad |= shape_mat(m->output, E, m->n_vocab);   // logits has n_vocab entries
    bad |= shape_vec(g, "output_norm.weight", E);
    if (m->n_ple > 0) {
        int64_t tot = (int64_t)m->n_ple * m->n_layer;
        bad |= shape_mat(m->ple_tok_embd, (int)tot, -1);
        bad |= shape_mat(m->ple_model_proj, E, tot);
        bad |= shape_vec(g, "per_layer_proj_norm.weight", m->n_ple);
    }
#define SV(fmt, n) (snprintf(nm, sizeof(nm), "blk.%d." fmt, i), shape_vec(g, nm, (n)))
    for (int i = 0; i < m->n_layer; i++) {
        layer_t *L = &m->layers[i];
        bad |= shape_mat(L->wq, E, L->q_dim);
        bad |= shape_mat(L->wo, L->q_dim, E);
        bad |= SV("attn_norm.weight", E);
        bad |= SV("attn_q.bias", L->q_dim);
        bad |= SV("post_attention_norm.weight", E);
        bad |= SV("ffn_norm.weight", E);
        bad |= SV("post_ffw_norm.weight", E);
        if (i < m->n_kv_from_start) {
            bad |= shape_mat(L->wk, E, L->kv_dim);
            bad |= shape_mat(L->wv, E, L->kv_dim);   // V shares the cache layout of K
            bad |= SV("attn_k_norm.weight", L->head_dim);
            bad |= SV("attn_k.bias", L->kv_dim);
            bad |= SV("attn_v.bias", L->kv_dim);
        } else {
            // a layer reading another layer's cache uses its own head_dim as the stride in it
            const layer_t *D = &m->layers[m->kv_donor[i]];
            if (D->head_dim != L->head_dim || D->n_head_kv <= 0) {
                fprintf(stderr, "L%d: head_dim %d does not match its KV donor L%d (head_dim %d)\n",
                        i, L->head_dim, m->kv_donor[i], D->head_dim);
                bad = 1;
            }
        }
        if (!L->ffn_gate_inp) {   // MoE shapes are checked when the experts are loaded
            bad |= shape_mat(L->ffn_gate, E, L->ff_dim);
            bad |= shape_mat(L->ffn_up, E, L->ff_dim);
            bad |= shape_mat(L->ffn_down, L->ff_dim, E);
        }
        if (m->n_ple > 0) {
            bad |= shape_mat(L->ple_inp_gate, E, m->n_ple);
            bad |= shape_mat(L->ple_proj, m->n_ple, E);
            bad |= SV("post_norm.weight", E);
        }
        snprintf(nm, sizeof(nm), "blk.%d.layer_output_scale.weight", i);
        if (tensor_numel(g, nm) == 0) { fprintf(stderr, "bad shape: %s is empty\n", nm); bad = 1; }
    }
#undef SV
    return bad ? -1 : 0;
}

static int model_load(model_t *m, gguf_t *g, int n_ctx) {
    memset(m, 0, sizeof(*m));
    m->g = g;
    m->n_ctx = n_ctx;

    kv_t *arch_kv = kv_find(g, "general.architecture");
    if (!arch_kv || arch_kv->kind != KV_STR) { fprintf(stderr, "no architecture\n"); return -1; }
    const char *arch = arch_kv->str;
    char key[160];
#define K(fmt) (snprintf(key, sizeof(key), "%s." fmt, arch), key)

    // per-architecture settings — gemma* / qwen2 / qwen3 / qwen3moe / qwen4exp / llama (includes Mistral) / phi3
    snprintf(m->arch_name, sizeof(m->arch_name), "%s", arch);
    if (strcmp(arch, "qwen4exp") == 0) return q4_load(m, g, arch, n_ctx);   // its own layout and forward
    m->is_gemma = strncmp(arch, "gemma", 5) == 0;
    // phi3 = Phi-3, Phi-3.5-mini, Phi-4, Phi-4-mini: the llama block with fused Q/K/V and gate/up
    // tensors, NeoX RoPE (partial in Phi-4-mini) and LongRoPE in the 128k models
    int is_phi3 = strcmp(arch, "phi3") == 0;
    if (strcmp(arch, "phi2") == 0 || strcmp(arch, "phimoe") == 0) {
        fprintf(stderr, "arch '%s' is not supported (Phi-3, Phi-3.5-mini and Phi-4 use 'phi3', which is)\n", arch);
        return -1;
    }
    if (!m->is_gemma && strncmp(arch, "qwen", 4) != 0 && !is_phi3 &&
        strcmp(arch, "llama") != 0 && strcmp(arch, "mistral") != 0)
        fprintf(stderr, "[warn] arch '%s' is untested — continuing with the standard llama path\n", arch);
    m->act_gelu = m->is_gemma;
    m->rope_neox = !(strcmp(arch, "llama") == 0 || strcmp(arch, "mistral") == 0);
    m->rope_mscale = 1.0f;

    // Gemma 3 — the differences as implemented by llama.cpp (LLM_ARCH_GEMMA3); the Gemma 4 path is unchanged
    int is_g3 = strcmp(arch, "gemma3") == 0;
    m->v_norm = m->is_gemma && !is_g3;
    m->attn_scale = m->is_gemma && !is_g3 ? 1.0f : 0.0f; // Gemma 3: computed once the head dim is known
    m->rope_scale = 1.0;
    if (is_g3) {
        // linear scaling (4B/12B/27B: factor 8) applies to global layers only
        kv_t *st = kv_find(g, K("rope.scaling.type"));
        double f = kv_num(g, K("rope.scaling.factor"), 0.0);
        if (f > 0.0 && (!st || (st->kind == KV_STR && strcmp(st->str, "linear") == 0)))
            m->rope_scale = 1.0 / f;
    }

    m->n_layer = (int)kv_num(g, K("block_count"), 0);
    m->n_embd  = (int)kv_num(g, K("embedding_length"), 0);
    if (m->n_layer <= 0 || m->n_embd <= 0 || m->n_layer > MAX_LAYERS) {
        fprintf(stderr, "bad config: layers=%d embd=%d\n", m->n_layer, m->n_embd);
        return -1;
    }
    m->embd_scale = m->is_gemma ? sqrtf((float)m->n_embd) : 1.0f;
    m->n_ple = (int)kv_num(g, K("embedding_length_per_layer_input"), 0);
    m->n_swa = (int)kv_num(g, K("attention.sliding_window"), 0);
    if (is_phi3) m->n_swa = 0;   // Phi-3 files carry a window, but llama.cpp runs them without one too
    int shared_kv = (int)kv_num(g, K("attention.shared_kv_layers"), 0);
    // negative would put n_kv_from_start past n_layer (and the KV loops past MAX_LAYERS); n_layer or
    // more would leave no layer owning a cache
    if (shared_kv < 0 || shared_kv >= m->n_layer) {
        fprintf(stderr, "bad config: shared_kv_layers=%d with %d layers\n", shared_kv, m->n_layer);
        return -1;
    }
    m->n_kv_from_start = m->n_layer - shared_kv;
    m->rope_base     = kv_num(g, K("rope.freq_base"), m->is_gemma ? 1e6 : 10000.0);
    m->rope_base_swa = kv_num(g, K("rope.freq_base_swa"), 10000.0);
    m->n_rot     = (int)kv_num(g, K("rope.dimension_count"), 0);
    m->n_rot_swa = (int)kv_num(g, K("rope.dimension_count_swa"), 0);
    m->norm_eps  = (float)kv_num(g, K("attention.layer_norm_rms_epsilon"), 1e-6);
    m->final_softcap = (float)kv_num(g, K("final_logit_softcapping"), 0.0);

    // MoE (qwen3moe): number of experts, experts used per token, and FFN width of one expert
    m->n_expert      = (int)kv_num(g, K("expert_count"), 0);
    m->n_expert_used = (int)kv_num(g, K("expert_used_count"), 0);
    m->ff_exp        = (int)kv_num(g, K("expert_feed_forward_length"), 0);
    if (m->n_expert > 0 && (m->n_expert_used <= 0 || m->n_expert_used > m->n_expert)) {
        fprintf(stderr, "bad MoE config: experts=%d used=%d\n", m->n_expert, m->n_expert_used);
        return -1;
    }

    // SWA pattern
    snprintf(key, sizeof(key), "%s.attention.sliding_window_pattern", arch);
    kv_t *pat = kv_find(g, key);
    if (pat && pat->kind == KV_INT_ARR && (int)pat->iarr_n >= m->n_layer) {
        for (int i = 0; i < m->n_layer; i++) m->is_swa[i] = pat->iarr[i] != 0;
    } else if (pat && pat->kind == KV_NUM && pat->num >= 1 && pat->num <= INT32_MAX) {
        int p = (int)pat->num;
        for (int i = 0; i < m->n_layer; i++) m->is_swa[i] = ((i + 1) % p) != 0;
    } else if (is_g3 && m->n_swa > 0) {
        // Gemma 3 GGUF does not store the pattern: 5 SWA layers then one global layer
        for (int i = 0; i < m->n_layer; i++) m->is_swa[i] = ((i + 1) % 6) != 0;
    } // otherwise: all layers are global

    // donor map for the shared cache
    int last_swa = -1, last_full = -1;
    for (int i = 0; i < m->n_layer; i++) {
        if (i < m->n_kv_from_start) {
            if (m->is_swa[i]) last_swa = i; else last_full = i;
            m->kv_donor[i] = i;
        } else {
            m->kv_donor[i] = m->is_swa[i] ? last_swa : last_full;
            if (m->kv_donor[i] < 0) { fprintf(stderr, "layer %d: no KV donor\n", i); return -1; }
        }
    }

    int err = 0;
    m->tok_embd = must_tensor(g, "token_embd.weight", &err);
    if (err) return -1;
    m->n_vocab = (int)tensor_rows(m->tok_embd);
    m->output = tensor_find(g, "output.weight");
    if (!m->output) m->output = m->tok_embd;
    m->output_norm = must_f32(g, "output_norm.weight", NULL, &err);

    if (m->n_ple > 0) {
        m->ple_tok_embd   = must_tensor(g, "per_layer_token_embd.weight", &err);
        m->ple_model_proj = must_tensor(g, "per_layer_model_proj.weight", &err);
        m->ple_proj_norm  = must_f32(g, "per_layer_proj_norm.weight", NULL, &err);
    }
    m->rope_freqs = load_f32(g, "rope_freqs.weight", &m->rope_freqs_n);
    if (is_phi3 && !m->rope_freqs) {
        // LongRoPE (Phi-3/3.5-mini 128k, Phi-4-mini): per-frequency divisors, the long set when the context
        // is longer than the original training context (as llama.cpp chooses), plus a fixed factor on
        // cos/sin. Files without the tensors (4k models, Phi-4) get plain RoPE
        int orig = (int)kv_num(g, K("rope.scaling.original_context_length"), kv_num(g, K("context_length"), 0));
        int use_long = orig > 0 && n_ctx > orig;
        m->rope_freqs = load_f32(g, use_long ? "rope_factors_long.weight" : "rope_factors_short.weight",
                                 &m->rope_freqs_n);
        if (m->rope_freqs) {
            // the converter stores the factor; otherwise the formula of the Phi-3 code: √(1 + ln s / ln orig)
            double s = orig > 0 ? kv_num(g, K("context_length"), 0) / orig : 1.0;
            double af = s > 1.0 ? sqrt(1.0 + log(s) / log((double)orig)) : 1.0;
            m->rope_mscale = (float)kv_num(g, K("rope.scaling.attn_factor"), af);
            printf("[Phi] LongRoPE %s factors (ctx %d, original %d), attn factor %.4f\n",
                   use_long ? "long" : "short", n_ctx, orig, m->rope_mscale);
        }
    }

    // head dim from metadata (fallback when there is no q_norm)
    int meta_n_head = (int)kv_num(g, K("attention.head_count"), 0);
    int meta_head_dim = (int)kv_num(g, K("attention.key_length"), 0);
    if (meta_head_dim <= 0 && meta_n_head > 0) meta_head_dim = m->n_embd / meta_n_head;

    int max_cols = m->n_embd, max_q = 0, max_kv = 0, max_ff = 0;

    for (int i = 0; i < m->n_layer && !err; i++) {
        layer_t *L = &m->layers[i];
        char nm[160];
#define BLK(fmt) (snprintf(nm, sizeof(nm), "blk.%d." fmt, i), nm)

        L->attn_norm = must_f32(g, BLK("attn_norm.weight"), NULL, &err);
        tensor_t *wqkv = tensor_find(g, BLK("attn_qkv.weight"));   // Phi-3: Q, K and V in one matrix
        if (!wqkv) L->wq = must_tensor(g, BLK("attn_q.weight"), &err);
        L->wo = must_tensor(g, BLK("attn_output.weight"), &err);
        int qn = 0;
        L->q_norm = load_f32(g, BLK("attn_q_norm.weight"), &qn); // Gemma/Qwen3
        if (m->is_gemma && !L->q_norm) { fprintf(stderr, "missing tensor: %s\n", nm); return -1; }
        L->attn_post_norm = load_f32(g, BLK("post_attention_norm.weight"), NULL);
        if (m->is_gemma && !L->attn_post_norm) { fprintf(stderr, "missing tensor: %s\n", nm); return -1; }
        L->bq = load_f32(g, BLK("attn_q.bias"), NULL); // Qwen2
        if (err) break;

        // true head dim = length of q_norm if present — reliable even when metadata holds per-layer arrays
        L->head_dim = L->q_norm ? qn : meta_head_dim;
        if (L->head_dim <= 0) {
            fprintf(stderr, "L%d: cannot determine head_dim\n", i);
            return -1;
        }
        if (wqkv) {
            // rows [Q | K | V] = n_head·hd, n_head_kv·hd, n_head_kv·hd — three views of the same data
            int nh = meta_n_head, nkv = (int)kv_num(g, K("attention.head_count_kv"), nh);
            int64_t qd = (int64_t)nh * L->head_dim, kd = (int64_t)nkv * L->head_dim;
            if (nh <= 0 || nkv <= 0 || wqkv->n_dims != 2 || tensor_rows(wqkv) != qd + 2 * kd ||
                i >= m->n_kv_from_start) {
                fprintf(stderr, "L%d: attn_qkv has %lld rows, expected %lld (%d+2x%d heads of %d)\n", i,
                        (long long)tensor_rows(wqkv), (long long)(qd + 2 * kd), nh, nkv, L->head_dim);
                return -1;
            }
            L->wq = tensor_view_rows(wqkv, 0, qd);
            L->wk = tensor_view_rows(wqkv, qd, kd);
            L->wv = tensor_view_rows(wqkv, qd + kd, kd);
            if (!L->wq || !L->wk || !L->wv) return -1;
        }
        L->q_dim = (int)tensor_rows(L->wq);
        L->n_head = L->q_dim / L->head_dim;
        if (L->n_head * L->head_dim != L->q_dim) {
            fprintf(stderr, "L%d: q_dim %d %% head_dim %d != 0\n", i, L->q_dim, L->head_dim);
            return -1;
        }

        if (i < m->n_kv_from_start) {
            if (!L->wk) L->wk = must_tensor(g, BLK("attn_k.weight"), &err);
            if (!L->wv) {
                L->wv = tensor_find(g, BLK("attn_v.weight")); // may be NULL in Gemma (V = K)
                if (!L->wv && !m->is_gemma) { fprintf(stderr, "missing tensor: %s\n", nm); return -1; }
            }
            int kn = 0;
            L->k_norm = load_f32(g, BLK("attn_k_norm.weight"), &kn);
            if (m->is_gemma && !L->k_norm) { fprintf(stderr, "missing tensor: %s\n", nm); return -1; }
            L->bk = load_f32(g, BLK("attn_k.bias"), NULL);
            L->bv = load_f32(g, BLK("attn_v.bias"), NULL);
            if (err) break;
            if (L->k_norm && L->q_norm && kn != qn) {
                fprintf(stderr, "L%d: k_norm %d != q_norm %d\n", i, kn, qn);
                return -1;
            }
            L->kv_dim = (int)tensor_rows(L->wk);
            L->n_head_kv = L->kv_dim / L->head_dim;
            if (L->n_head_kv * L->head_dim != L->kv_dim) {
                fprintf(stderr, "L%d: kv_dim %d %% head_dim %d != 0\n", i, L->kv_dim, L->head_dim);
                return -1;
            }
        }

        L->ffn_norm = must_f32(g, BLK("ffn_norm.weight"), NULL, &err);
        L->ffn_gate_inp = m->n_expert > 0 ? tensor_find(g, BLK("ffn_gate_inp.weight")) : NULL;
        if (L->ffn_gate_inp) {
            // MoE: experts are not copied — they stay as pointers into the mmap so the OS reads from disk
            // only the pages of the experts chosen by the router (a model larger than RAM still runs)
            if (tensor_find(g, BLK("ffn_gate_inp_shexp.weight"))) {
                fprintf(stderr, "L%d: shared experts (qwen2moe) not supported\n", i);
                return -1;
            }
            L->ffn_gate_exps = must_tensor(g, BLK("ffn_gate_exps.weight"), &err);
            L->ffn_up_exps   = must_tensor(g, BLK("ffn_up_exps.weight"), &err);
            L->ffn_down_exps = must_tensor(g, BLK("ffn_down_exps.weight"), &err);
            if (err) break;
            if (m->ff_exp <= 0) m->ff_exp = (int)L->ffn_gate_exps->ne[1];
            tensor_t *gi = L->ffn_gate_inp;
            if (gi->n_dims != 2 || gi->ne[0] != (uint64_t)m->n_embd || gi->ne[1] != (uint64_t)m->n_expert ||
                !exps_shape_ok(L->ffn_gate_exps, m->n_embd, m->ff_exp, m->n_expert) ||
                !exps_shape_ok(L->ffn_up_exps,   m->n_embd, m->ff_exp, m->n_expert) ||
                !exps_shape_ok(L->ffn_down_exps, m->ff_exp, m->n_embd, m->n_expert)) {
                fprintf(stderr, "L%d: MoE tensor shapes do not match embd=%d ff_exp=%d experts=%d\n",
                        i, m->n_embd, m->ff_exp, m->n_expert);
                return -1;
            }
            L->ff_dim = m->ff_exp;
        } else {
            L->ffn_gate = tensor_find(g, BLK("ffn_gate.weight"));
            L->ffn_up   = must_tensor(g, BLK("ffn_up.weight"), &err);
            L->ffn_down = must_tensor(g, BLK("ffn_down.weight"), &err);
            if (err) break;
            if (!L->ffn_gate) {
                // Phi-3: gate and up stacked in ffn_up [n_embd, 2·ff], gate first — two views
                tensor_t *gu = L->ffn_up;
                int64_t ff = (int64_t)L->ffn_down->ne[0];
                if (gu->n_dims != 2 || tensor_rows(gu) != 2 * ff) {
                    fprintf(stderr, "missing tensor: blk.%d.ffn_gate.weight\n", i);
                    return -1;
                }
                L->ffn_gate = tensor_view_rows(gu, 0, ff);
                L->ffn_up   = tensor_view_rows(gu, ff, ff);
                if (!L->ffn_gate || !L->ffn_up) return -1;
            }
            L->ff_dim = (int)tensor_rows(L->ffn_gate);
        }
        L->ffn_post_norm = load_f32(g, BLK("post_ffw_norm.weight"), NULL);
        if (m->is_gemma && !L->ffn_post_norm) { fprintf(stderr, "missing tensor: %s\n", nm); return -1; }
        if (err) break;

        if (m->n_ple > 0) {
            L->ple_inp_gate = must_tensor(g, BLK("inp_gate.weight"), &err);
            L->ple_proj     = must_tensor(g, BLK("proj.weight"), &err);
            L->ple_post_norm = must_f32(g, BLK("post_norm.weight"), NULL, &err);
        }

        L->out_scale = 1.0f;
        float *osc = load_f32(g, BLK("layer_output_scale.weight"), NULL);
        if (osc) { L->out_scale = osc[0]; free(osc); }

        if (L->q_dim > max_q) max_q = L->q_dim;
        if (L->kv_dim > max_kv) max_kv = L->kv_dim;
        if (L->ff_dim > max_ff) max_ff = L->ff_dim;
    }
    if (err) return -1;
    if (model_check_shapes(m, g) != 0) return -1;

    if (is_g3) {
        // query_pre_attn_scalar in gemma_pytorch: n_embd/n_head for 27B (62 layers), head dim for the others
        const layer_t *L0 = &m->layers[0];
        float qpas = m->n_layer == 62 ? (float)(m->n_embd / L0->n_head) : (float)L0->head_dim;
        m->attn_scale = 1.0f / sqrtf(qpas);
    }

    // largest column count of any matvec (to size the scratch)
    for (size_t i = 0; i < g->n_tensors; i++)
        if ((int)g->tensors[i].ne[0] > max_cols) max_cols = (int)g->tensors[i].ne[0];
    matvec_init_scratch(max_cols);

    // TurboQuant — requires head_dim to be a power of 2:
    //   FASTGGUF_KV=turbo   K4+V4 (~7.5x smaller) — Qwen automatically upgrades K to 8-bit
    //                       because its attention scores are huge (|logit| in the hundreds) and 4-bit breaks softmax
    //   FASTGGUF_KV=turbo4  force K4 even on Qwen
    //   FASTGGUF_KV=turbo8  force K8+V4 (~5x) — the safe choice for any sensitive model
    //   FASTGGUF_KV=turbo2  K4+V2 (~9.5x) — maximum compression, noticeable loss
    const char *kvenv = getenv("FASTGGUF_KV");
    m->kvq = kvenv && (strncmp(kvenv, "turbo", 5) == 0 || strcmp(kvenv, "on") == 0);
    if (kvenv && strcmp(kvenv, "debug") == 0) m->kvq = 2; // compare both paths
    m->kvq_kbits = (kvenv && strcmp(kvenv, "turbo8") == 0) ? 8 : 4;
    m->kvq_vbits = (kvenv && strcmp(kvenv, "turbo2") == 0) ? 2 : 4;
    if (m->kvq && m->kvq_kbits == 4 && strncmp(arch, "qwen", 4) == 0
        && !(kvenv && strcmp(kvenv, "turbo4") == 0)) {
        m->kvq_kbits = 8;
        printf("[kv] %s attention logits are huge - keys auto-upgraded to 8-bit"
               " (force 4-bit with FASTGGUF_KV=turbo4)\n", arch);
    }
    if (m->kvq) {
        for (int i = 0; i < m->n_kv_from_start; i++) {
            int hd = m->layers[i].head_dim;
            if (hd < 8 || hd > KVQ_MAX_HD || (hd & (hd - 1))) { m->kvq = 0; break; }
        }
        if (!m->kvq) printf("[kv] TurboQuant needs power-of-2 head_dim - using f32 cache\n");
        else kvq_init();
    }

    // allocate the KV cache — SWA only needs a window of n_swa positions (ring buffer)
    size_t kv_bytes = 0, kv_f32_bytes = 0;
    for (int i = 0; i < m->n_kv_from_start; i++) {
        layer_t *L = &m->layers[i];
        // SWA ring: the window + room for one prompt batch, so writing a whole batch never
        // overwrites positions that earlier tokens of the same batch still attend to
        int swa_cap = m->n_swa < n_ctx ? m->n_swa + FG_BATCH : n_ctx;   // no overflow for a huge window
        int cap = m->is_swa[i] && m->n_swa > 0 ? (swa_cap < n_ctx ? swa_cap : n_ctx) : n_ctx;
        m->cache_cap[i] = cap;
        kv_f32_bytes += 2ULL * cap * L->kv_dim * sizeof(float);
        if (m->kvq) {
            int hd = L->head_dim;
            m->kq_stride[i] = L->n_head_kv * KVQ_REC(hd, m->kvq_kbits);
            m->vq_stride[i] = L->n_head_kv * KVQ_REC(hd, m->kvq_vbits);
            m->cache_kq[i] = (uint8_t *)malloc((size_t)cap * m->kq_stride[i]);
            m->cache_vq[i] = (uint8_t *)malloc((size_t)cap * m->vq_stride[i]);
            kv_bytes += (size_t)cap * (m->kq_stride[i] + m->vq_stride[i]);
            if (m->kvq == 2) { // debug mode also needs the f32 reference cache
                m->cache_k[i] = (float *)malloc((size_t)cap * L->kv_dim * sizeof(float));
                m->cache_v[i] = (float *)malloc((size_t)cap * L->kv_dim * sizeof(float));
            }
        } else {
            m->cache_k[i] = (float *)malloc((size_t)cap * L->kv_dim * sizeof(float));
            m->cache_v[i] = (float *)malloc((size_t)cap * L->kv_dim * sizeof(float));
            kv_bytes += 2ULL * cap * L->kv_dim * sizeof(float);
        }
    }
    if (m->kvq)
        printf("[kv] TurboQuant cache: K %d-bit + V %d-bit, %.0f MB instead of %.0f MB\n",
               m->kvq_kbits, m->kvq_vbits, kv_bytes / 1048576.0, kv_f32_bytes / 1048576.0);
    m->seq_ids = (int *)malloc((size_t)n_ctx * sizeof(int));
    m->seq_len = 0;

    // buffers
    m->x        = (float *)malloc(m->n_embd * sizeof(float));
    m->cur      = (float *)malloc(m->n_embd * sizeof(float));
    m->q        = (float *)malloc(max_q * sizeof(float));
    m->k        = (float *)malloc((max_kv > 0 ? max_kv : 1) * sizeof(float));
    m->v        = (float *)malloc((max_kv > 0 ? max_kv : 1) * sizeof(float));
    m->attn_out = (float *)malloc(max_q * sizeof(float));
    m->ao       = (float *)malloc(m->n_embd * sizeof(float));
    m->f        = (float *)malloc(m->n_embd * sizeof(float));
    m->gate     = (float *)malloc(max_ff * sizeof(float));
    m->up       = (float *)malloc(max_ff * sizeof(float));
    m->ffn_out  = (float *)malloc(m->n_embd * sizeof(float));
    m->scores   = (float *)malloc(n_ctx * sizeof(float));
    m->bscores  = (float *)malloc((size_t)omp_get_max_threads() * n_ctx * sizeof(float)); // per thread
    m->ald = n_ctx + 8;
    m->ascores = (float *)malloc((size_t)omp_get_max_threads() * 4 * m->ald * sizeof(float));
    if (m->kvq == 2) { // debug mode: unrotated copy of q + reference output + reference scores
        m->dbg_q      = (float *)malloc(max_q * sizeof(float));
        m->dbg_o      = (float *)malloc(max_q * sizeof(float));
        m->dbg_scores = (float *)malloc(n_ctx * sizeof(float));
    }
    m->logits   = (float *)malloc(m->n_vocab * sizeof(float));
    m->cand     = (cand_t *)malloc((size_t)m->n_vocab * sizeof(cand_t));
    if (m->n_expert > 0) {
        int k = m->n_expert_used;
        m->moe_probs = (float *)malloc((size_t)m->n_expert * sizeof(float));
        m->moe_w     = (float *)malloc((size_t)k * sizeof(float));
        m->moe_sel   = (int *)malloc((size_t)k * sizeof(int));
        m->moe_h     = (float *)malloc((size_t)k * (m->ff_exp > 0 ? m->ff_exp : 1) * sizeof(float));
        m->moe_xq    = (q8_blk_t *)malloc(((size_t)k * (m->ff_exp / 32) + 1) * sizeof(q8_blk_t));
        m->moe_xk    = (q8k_blk_t *)malloc(((size_t)k * (m->ff_exp / 256) + 1) * sizeof(q8k_blk_t));
    }
    if (m->n_ple > 0) {
        m->ple_in = (float *)malloc((size_t)m->n_ple * m->n_layer * sizeof(float));
        m->ple_t  = (float *)malloc(m->n_ple * sizeof(float));
        m->ple_t2 = (float *)malloc(m->n_embd * sizeof(float));
    }

    // every buffer above must exist: a large ctx makes the KV cache gigabytes, and without enough
    // memory malloc returns NULL — the first write into it would then crash much later, in forward
    {
        int oom = 0;
        for (int i = 0; i < m->n_kv_from_start; i++) {
            if (m->kvq) oom |= !m->cache_kq[i] || !m->cache_vq[i];
            if (!m->kvq || m->kvq == 2) oom |= !m->cache_k[i] || !m->cache_v[i];
        }
        void *need[] = { m->seq_ids, m->x, m->cur, m->q, m->k, m->v, m->attn_out, m->ao, m->f,
                         m->gate, m->up, m->ffn_out, m->scores, m->bscores, m->ascores, m->logits, m->cand,
                         g_scratch, g_xq8, g_xq8k, g_bxq8, g_bxq8k };
        for (size_t i = 0; i < sizeof(need) / sizeof(need[0]); i++) oom |= need[i] == NULL;
        for (int i = 0; g_scratch && i < omp_get_max_threads(); i++) oom |= g_scratch[i] == NULL;
        if (m->kvq == 2) oom |= !m->dbg_q || !m->dbg_o || !m->dbg_scores;
        if (m->n_expert > 0)
            oom |= !m->moe_probs || !m->moe_w || !m->moe_sel || !m->moe_h || !m->moe_xq || !m->moe_xk;
        if (m->n_ple > 0) oom |= !m->ple_in || !m->ple_t || !m->ple_t2;
        if (oom) {
            fprintf(stderr, "out of memory: the KV cache for ctx=%d needs %.0f MB - try a smaller ctx%s\n",
                    n_ctx, kv_bytes / 1048576.0, m->kvq ? "" : " or FASTGGUF_KV=turbo");
            return -1;
        }
    }

    // GPU: upload the weights of the large matrices (everything that goes through matvec) to VRAM.
    // models larger than VRAM (e.g. 40B on a 16GB card) are split automatically:
    // the first layers that fit go on the GPU and the rest stay on the CPU.
    // FASTGGUF_GPU_LAYERS=N sets the layer count manually (N > layer count = include the output head)
    fg_gpu_init();
    int gpu_fits = 0;   // the weights in VRAM also fit in RAM: the CPU can be timed with them
    int gpu_auto = 0;   // time the GPU against the CPU below and keep the faster
    if (g_gpu.state == 1) {
        uint64_t used0 = g_gpu.used;
        int n0 = g_gpu.n_offloaded, st0 = g_gpu.n_skip_type, sm0 = g_gpu.n_skip_mem;
        const char *lenv = getenv("FASTGGUF_GPU_LAYERS");
        int max_layers = lenv ? atoi(lenv) : -1;   // -1 = as many as memory allows
        int full_layers = 0, part_layers = 0;
        for (int i = 0; i < m->n_layer; i++) {
            if (max_layers >= 0 && i >= max_layers) break;
            layer_t *L = &m->layers[i];
            tensor_t *ts[9] = { L->wq, L->wk, L->wv, L->wo, L->ffn_gate, L->ffn_up,
                                L->ffn_down, L->ple_inp_gate, L->ple_proj };
            int on = 0, present = 0;
            for (int j = 0; j < 9; j++) {
                if (!ts[j]) continue;
                present++;
                gpu_upload_tensor(ts[j]);
                on += ts[j]->gpu != NULL;
            }
            if (on == present) full_layers++;
            else if (on > 0) part_layers++;
            if (on == 0) break;   // memory is full — no point trying the following layers
        }
        if (max_layers < 0 || max_layers > m->n_layer) {
            gpu_upload_tensor(m->ple_model_proj);
            gpu_upload_tensor(m->output);
        }
        printf("[gpu] offloaded %d/%d layers%s%s%s: %d tensors, %.0f MB on %s (budget %.0f MB)\n",
               full_layers, m->n_layer,
               part_layers ? " (+1 partial)" : "",
               m->output && m->output->gpu ? " + output head" : "",
               m->n_expert > 0 ? " (MoE experts stay on CPU)" : "",
               g_gpu.n_offloaded - n0, (g_gpu.used - used0) / 1048576.0,
               g_gpu.name, g_gpu.budget / 1048576.0);
        int st = g_gpu.n_skip_type - st0, sm = g_gpu.n_skip_mem - sm0;
        if (st + sm > 0)
            printf("[gpu] %d tensors stay on CPU (%d unsupported type, %d vram full)\n",
                   st + sm, st, sm);
        m->n_gpu = g_gpu.n_offloaded - n0;
        // a GPU asked for explicitly (--device gpu/<n>, FASTGGUF_GPU=on, _DEVICE, _LAYERS) is used as it is
        gpu_auto = m->n_gpu > 0 && !g_gpu.forced && !lenv;
        gpu_fits = gpu_fits_ram(g_gpu.used - used0);
        if (gpu_auto && !gpu_fits) {
            printf("[gpu] auto: the model is too large for this PC's RAM - using the GPU without a speed test\n");
            gpu_auto = 0;
        }
    }

    // CPU weights: Q4_K and Q4_0 matrices re-arranged 8 rows side by side for the generation kernels
    // (also those on the GPU while it is being timed, so the CPU is measured as it will really run)
    const char *rpenv = getenv("FASTGGUF_REPACK");
    if (!rpenv || strcmp(rpenv, "0") != 0) {
        double t0 = now_sec();
        uint64_t rbytes = 0;
        int nrp = 0;
        for (int i = 0; i < m->n_layer; i++) {
            layer_t *L = &m->layers[i];
            tensor_t *ts[7] = { L->wq, L->wk, L->wv, L->wo, L->ffn_gate, L->ffn_up, L->ffn_down };
            for (int j = 0; j < 7; j++) { uint64_t b = repack_tensor(ts[j], gpu_auto); rbytes += b; nrp += b > 0; }
        }
        uint64_t b = repack_tensor(m->output, gpu_auto); rbytes += b; nrp += b > 0;
        if (nrp)
            printf("[repack] %d Q4_K / Q4_0 tensors (%.0f MB) arranged for the 8-row kernel in %.1fs\n",
                   nrp, rbytes / 1048576.0, now_sec() - t0);
    }
    if (gpu_auto) gpu_auto_pick(m);
    else if (m->n_gpu > 0 && gpu_fits) gpu_prompt_pick(m, 0);

    int nswa = 0;
    for (int i = 0; i < m->n_layer; i++) nswa += m->is_swa[i];
    printf("[Config] %s: layers=%d (swa=%d, kv_own=%d), embd=%d, ple=%d, ctx=%d, kv_mem=%.0fMB\n",
           arch, m->n_layer, nswa, m->n_kv_from_start, m->n_embd, m->n_ple, n_ctx,
           kv_bytes / 1048576.0);
    printf("[Model] %d tensors, output head: %s (%s), vocab=%d\n",
           (int)g->n_tensors, m->output->name, type_name(m->output->type), m->n_vocab);
    if (m->n_expert > 0)
        printf("[MoE] experts=%d, used/token=%d, ff_exp=%d - experts read from mmap on demand\n",
               m->n_expert, m->n_expert_used, m->ff_exp);
    if (is_g3)
        printf("[Gemma3] attn_scale=%.4f v_norm=off rope_scale_global=%.4f swa_window=%d\n",
               m->attn_scale, m->rope_scale, m->n_swa);
    return 0;
}

// ---- unloading (so a program can switch models without restarting) ----
// Order: model_free, tok_free, gguf_close. The scratch buffers shared by all models
// (matvec_init_scratch, the GEMM buffers) stay: they only grow and fit any later model.

// read an embedding row + multiply by sqrt(dim)
static int read_embedding(tensor_t *t, int row, float *out, int n, float scale) {
    // the id comes from the tokenizer, whose vocabulary in the file may be longer than the embedding
    if (row < 0 || row >= tensor_rows(t)) {
        fprintf(stderr, "token id %d outside the embedding (%lld rows)\n", row, (long long)tensor_rows(t));
        return -1;
    }
    uint64_t stride = row_stride(t->type, t->ne[0]);
    if (dequantize_row(t->type, t->data + (uint64_t)row * stride, out, n) != 0) return -1;
    for (int i = 0; i < n; i++) out[i] *= scale;
    return 0;
}

// moe_ffn: gate and up rows of the selected experts
typedef struct {
    tensor_t *tg; tensor_t *tu; uint64_t sg; uint64_t su; int qg; int qu; const int *sel; int ff; uint64_t per_e; uint64_t up_off; int
    n_embd; const float *x; float *h; int fail;
} moe_up_loop_t;
static void moe_up_loop(void *ctx, int64_t i0, int64_t i1) {
    moe_up_loop_t *c = (moe_up_loop_t *)ctx;
    tensor_t *tg = c->tg;
    tensor_t *tu = c->tu;
    uint64_t sg = c->sg;
    uint64_t su = c->su;
    int qg = c->qg;
    int qu = c->qu;
    const int *sel = c->sel;
    int ff = c->ff;
    uint64_t per_e = c->per_e;
    uint64_t up_off = c->up_off;
    int n_embd = c->n_embd;
    const float *x = c->x;
    float *h = c->h;
    int fail = 0;
    for (int r = (int)i0; r < (int)i1; r++) {
        uint64_t row = (uint64_t)sel[r / ff] * per_e + r % ff;
        prefetch_ahead(tg->data + row * sg, sg);   // two streams per expert: the gate rows and the up rows
        prefetch_ahead(tu->data + (row + up_off) * su, su);
        float gv = dot_row(tg->type, qg, tg->data + row * sg, g_xq8, g_xq8k, x, n_embd, &fail);
        float uv = dot_row(tu->type, qu, tu->data + (row + up_off) * su, g_xq8, g_xq8k, x, n_embd, &fail);
        h[r] = silu_f(gv) * uv;
    }
    if (fail) c->fail = 1;
}

// moe_ffn: down rows, expert by expert (row r = row r % n_embd of the r / n_embd-th selected expert)
typedef struct {
    model_t *m; tensor_t *td; uint64_t sd; int qd; int nbd; int nbk; const int *sel;
    const float *h; int ff; int n_embd; float *dtmp; int fail;
} moe_down_loop_t;
static void moe_down_loop(void *ctx, int64_t i0, int64_t i1) {
    moe_down_loop_t *c = (moe_down_loop_t *)ctx;
    model_t *m = c->m;
    tensor_t *td = c->td;
    uint64_t sd = c->sd;
    int n_embd = c->n_embd, ff = c->ff, fail = 0;
    for (int r = (int)i0; r < (int)i1; r++) {
        int j = r / n_embd;
        uint64_t row = (uint64_t)c->sel[j] * n_embd + r % n_embd;
        prefetch_ahead(td->data + row * sd, sd);
        c->dtmp[r] = dot_row(td->type, c->qd, td->data + row * sd, m->moe_xq + j * c->nbd, m->moe_xk + j * c->nbk,
                             c->h + j * ff, ff, &fail);
    }
    if (fail) c->fail = 1;
}

// loops over single floats are handed out in blocks of this many
#define FG_FBLK 64
#define FG_NFBLK(n) (((int64_t)(n) + FG_FBLK - 1) / FG_FBLK)

// moe_ffn: weighted sum of the experts' outputs, blocks i0..i1 of FG_FBLK floats
typedef struct { const float *w; const float *dtmp; int k; int n_embd; float *out; } moe_sum_loop_t;
static void moe_sum_loop(void *ctx, int64_t i0, int64_t i1) {
    const moe_sum_loop_t *c = (const moe_sum_loop_t *)ctx;
    int n_embd = c->n_embd, end = (int)(i1 * FG_FBLK < n_embd ? i1 * FG_FBLK : n_embd);
    for (int i = (int)(i0 * FG_FBLK); i < end; i++) {
        float s = 0.0f;
        for (int j = 0; j < c->k; j++) s += c->w[j] * c->dtmp[(size_t)j * n_embd + i];
        c->out[i] = s;
    }
}

// FFN with experts (MoE) — matches llama.cpp build_moe_ffn for qwen3moe:
// router → softmax → top-k experts → renormalize their weights to sum to 1 (norm_topk_prob)
// → for each expert down(SiLU(gate·x) * up·x) → weighted sum.
// row r of expert e starts at (e·rows + r)·stride inside the 3D tensor — no copies, so the OS reads
// only the pages of the selected experts from disk. Parallel over all experts at once: only two regions per layer
static int moe_ffn(model_t *m, layer_t *L, const float *x, float *out) {
    int n_embd = m->n_embd, ff = m->ff_exp, k = m->n_expert_used;
    float *p = m->moe_probs, *w = m->moe_w, *h = m->moe_h;
    int *sel = m->moe_sel;

    if (matvec(L->ffn_gate_inp, x, p) != 0) return -1;
    softmax_inplace(p, m->n_expert);
    float wsum = 0.0f;
    for (int j = 0; j < k; j++) {
        int e = argmax_f(p, m->n_expert);
        sel[j] = e;
        w[j] = p[e];
        wsum += p[e];
        p[e] = -1.0f;   // softmax probabilities are ≥ 0 — it will not be picked again
    }
    if (wsum < 6.103515625e-5f) wsum = 6.103515625e-5f; // same limit as llama.cpp
    float wsc = m->moe_wscale != 0.0f ? m->moe_wscale : 1.0f;
    for (int j = 0; j < k; j++) w[j] = w[j] / wsum * wsc;

    // gate/up: same input for every expert — one quantization, and the rows of all selected experts in one loop
    tensor_t *tg = L->ffn_gate_exps, *tu = L->ffn_up_exps, *td = L->ffn_down_exps;
    uint64_t sg = row_stride(tg->type, (uint64_t)n_embd), su = row_stride(tu->type, (uint64_t)n_embd);
    int qg = type_uses_q8(tg->type, n_embd), qu = type_uses_q8(tu->type, n_embd);
    quantize_act(qg, x, g_xq8, g_xq8k, n_embd);
    if (qu != qg) quantize_act(qu, x, g_xq8, g_xq8k, n_embd);
    int fail = 0;
    // merged [gate | up] experts: 2·ff rows per expert, the up rows after the gate rows
    uint64_t per_e = L->exps_gu ? 2 * (uint64_t)ff : (uint64_t)ff, up_off = L->exps_gu ? (uint64_t)ff : 0;
    {
        moe_up_loop_t lc = { tg, tu, sg, su, qg, qu, sel, ff, per_e, up_off, n_embd, x, h, 0 };
        FG_PAR_FOR(k * ff, 16, (static), moe_up_loop, &lc);
        if (lc.fail) fail = 1;
    }

    // down: different input per expert — each output row sums k weighted experts
    uint64_t sd = row_stride(td->type, (uint64_t)ff);
    int qd = type_uses_q8(td->type, ff), nbd = ff / 32, nbk = ff / 256;
    for (int j = 0; j < k; j++)
        quantize_act(qd, h + j * ff, m->moe_xq + j * nbd, m->moe_xk + j * nbk, ff);
    // expert by expert, so that each thread reads a contiguous run of one expert's rows (not a row
    // of each of the k experts in turn); the weighted sum then goes in the same order as before
    static float *dtmp;
    static size_t dcap;
    if ((size_t)k * n_embd > dcap) {
        free(dtmp);
        dcap = (size_t)k * n_embd;
        if (!(dtmp = (float *)malloc(dcap * sizeof(float)))) { dcap = 0; return -1; }
    }
    {
        moe_down_loop_t lc = { m, td, sd, qd, nbd, nbk, sel, h, ff, n_embd, dtmp, 0 };
        FG_PAR_FOR((int64_t)k * n_embd, 16, (static), moe_down_loop, &lc);
        if (lc.fail) fail = 1;
        moe_sum_loop_t sc = { w, dtmp, k, n_embd, out };
        FG_PAR_FOR(FG_NFBLK(n_embd), 4, (static), moe_sum_loop, &sc);
    }
    if (fail) {
        fprintf(stderr, "moe: unsupported expert type %s/%s/%s\n",
                type_name(tg->type), type_name(tu->type), type_name(td->type));
        return -1;
    }
    return 0;
}

// =========================================================================
// Qwen 4 (GGUF architecture "qwen4exp") — the math of llama.cpp src/models/qwen4exp.cpp, text only:
//  * hyper-connections instead of layer norms: the residual is hc parallel streams; before each
//    block a low-rank gated mixer reads one input from all streams (grouped RMSNorm → down → SiLU →
//    up → sigmoid gates → mean), and after it every stream adds the block output with its own weight
//  * Gated DeltaNet (linear attention with a fixed-size recurrent state) on most layers; full
//    attention with QSA on every full_attention_interval-th layer: a small indexer scores blocks of
//    `ratio` tokens and the token attends to the top_k/ratio best blocks plus its unfinished block
//  * PLE n-gram hash embeddings on one layer, and MoE with a sigmoid-gated shared expert
// The recurrent state only moves forward, starting at position 0 or exactly where the state is:
// generation goes one token at a time (q4_forward), the prompt in batches (q4_forward_chunk).
// Vision and the MTP head are not used.
// =========================================================================

#define Q4_MAX_PLE_HEADS 64
#define Q4_MAX_NGRAM 16
#define Q4_MAX_CONV 16                // longest DeltaNet convolution kernel

typedef struct {
    int recr;                         // 1 = Gated DeltaNet layer, 0 = full attention
    int ratio;                        // QSA block size (0 = dense attention)
    float *hc_norm[2];                // mixer before attention [0] / before the FFN [1]: [hc][n_embd]
    tensor_t *hc_dinj[2], *hc_down[2], *hc_inj[2], *hc_up[2];
    // Gated DeltaNet
    tensor_t *qkvz, *qkv, *z, *ba, *beta, *alpha, *ssm_out;
    float *conv_w, *dt_b, *ssm_a, *ssm_norm;
    // QSA indexer
    tensor_t *idx_q, *idx_k;
    float *idx_qn, *idx_kn;
    // PLE
    tensor_t *ple_key, *ple_value;
    float *ple_nk, *ple_nq, *ple_nc, *ple_conv;
    // shared expert gate
    float *shexp_gate;
    // state
    float *conv_st;                   // last d_conv-1 inputs of the convolution, slot = pos % (d_conv-1)
    float *ssm_st;                    // [n_v_heads][S][S], row j of a head = column j of the state
    float *idx_raw, *idx_pool;        // indexer keys per position / pooled key per finished block
} q4layer_t;

typedef struct q4_s {
    int hc, lr, hc_dim;
    int d_conv, hk, n_kh, n_vh, key_dim, value_dim, conv_dim;
    int idx_nh, idx_dim, top_k, kpool;
    int sect[4];
    int ple_layer, ple_ngram, ple_per, ple_nh, ple_hd, ple_kern, ple_eos;
    uint64_t ple_mult[Q4_MAX_NGRAM];
    int64_t ple_off[Q4_MAX_PLE_HEADS], ple_voc[Q4_MAX_PLE_HEADS];
    tensor_t *ple_tab;
    float ple_scale;
    float *head_norm;
    tensor_t *head_down, *head_up;
    float attn_scale;
    q4layer_t *L;
    int rs_pos;                       // tokens the recurrent state has absorbed
    int *hist;                        // token at each position (the PLE n-grams look back)
    float *ple_st;                    // PLE convolution history [(kern-1)·ngram][hc_dim]
    // scratch
    float *res, *xn, *lo, *gt, *mix, *inj, *blk;
    float *proj, *bab, *conv, *core;
    float *qfull, *iq, *isc;
    int *isel, *cells;
    float *pemb, *pkey, *pval, *pg, *pn;
    float *sh_g, *sh_u, *sh_o;
    struct q4batch_s *B;              // prompt batch buffers (q4_forward_chunk), allocated on first use
} q4_t;

static inline float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float softplus_f(float x) { return x > 20.0f ? x : logf(1.0f + expf(x)); }

// interleaved M-RoPE (IMROPE) on the first n_rot dims of each head, halves layout. Text tokens
// have positions [p, p, p, pos_e]: pos_e is 0 for queries and keys, p for pooled indexer keys
static void q4_rope(const q4_t *Q, float *x, int total, int hd, int n_rot, int pos, int pos_e, double base) {
    int half = n_rot / 2, sd = Q->sect[0] + Q->sect[1] + Q->sect[2] + Q->sect[3];
    float cs[512], sn[512];
    if (half > 512) half = 512;
    for (int j = 0; j < half; j++) {
        int p = pos;
        if (sd > 0) {
            int s = j % sd;
            int is_thw = (s % 3 == 1 && s < 3 * Q->sect[1]) || (s % 3 == 2 && s < 3 * Q->sect[2]) ||
                         (s % 3 == 0 && s < 3 * Q->sect[0]);
            if (!is_thw) p = pos_e;
        }
        double th = (double)p * pow(base, -2.0 * j / (double)n_rot);
        cs[j] = (float)cos(th);
        sn[j] = (float)sin(th);
    }
    for (int ho = 0; ho + hd <= total; ho += hd)
        for (int j = 0; j < half; j++) {
            float v0 = x[ho + j], v1 = x[ho + j + half];
            x[ho + j]        = v0 * cs[j] - v1 * sn[j];
            x[ho + j + half] = v0 * sn[j] + v1 * cs[j];
        }
}

// x / sqrt(sum x² + eps), as llama.cpp build_gdn_l2_norm
static void l2norm_eps(float *x, int n, float eps) {
    double ss = 0.0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * x[i];
    float inv = (float)(1.0 / sqrt(ss + (double)eps));
    for (int i = 0; i < n; i++) x[i] *= inv;
}

// q4_hc_mix: gated mean of the streams, blocks i0..i1 of FG_FBLK floats
typedef struct { q4_t *Q; int E; int hc; float ih; } q4_mix_loop_t;
static void q4_mix_loop(void *ctx, int64_t i0, int64_t i1) {
    const q4_mix_loop_t *c = (const q4_mix_loop_t *)ctx;
    q4_t *Q = c->Q;
    int E = c->E, end = (int)(i1 * FG_FBLK < E ? i1 * FG_FBLK : E);
    for (int i = (int)(i0 * FG_FBLK); i < end; i++) {
        float acc = 0.0f;
        for (int s = 0; s < c->hc; s++) acc += Q->xn[(size_t)s * E + i] * sigmoid_f(Q->gt[(size_t)s * E + i]);
        Q->mix[i] = acc * c->ih;
    }
}

// hyper-connection mixer: Q->mix = the block input read from the hc streams of Q->res;
// Q->inj[s] = 2·sigmoid(inject_s), the weight stream s gives the block output (when want_inj)
static int q4_hc_mix(model_t *m, const float *gam, tensor_t *dinj, tensor_t *down, tensor_t *inj,
                     tensor_t *up, int want_inj) {
    q4_t *Q = m->q4;
    int E = m->n_embd, hc = Q->hc, lr = Q->lr;
    float ih = 1.0f / (float)hc;
    for (int s = 0; s < hc; s++) {
        memcpy(Q->xn + (size_t)s * E, Q->res + (size_t)s * E, (size_t)E * sizeof(float));
        rmsnorm_w(Q->xn + (size_t)s * E, gam + (size_t)s * E, E, m->norm_eps);
    }
    if (dinj) {   // one matmul for the down rows and the inject rows
        if (matvec(dinj, Q->xn, Q->lo) != 0) return -1;
        for (int i = 0; i < lr + hc; i++) Q->lo[i] *= ih;
        if (want_inj) for (int s = 0; s < hc; s++) Q->inj[s] = Q->lo[lr + s];
    } else {
        if (matvec(down, Q->xn, Q->lo) != 0) return -1;
        for (int i = 0; i < lr; i++) Q->lo[i] *= ih;
        if (want_inj) {
            if (matvec(inj, Q->xn, Q->inj) != 0) return -1;
            for (int s = 0; s < hc; s++) Q->inj[s] *= ih;
        }
    }
    for (int i = 0; i < lr; i++) Q->lo[i] = silu_f(Q->lo[i]);
    if (matvec(up, Q->lo, Q->gt) != 0) return -1;
    {
        q4_mix_loop_t lc = { Q, E, hc, ih };
        FG_PAR_FOR(FG_NFBLK(E), 4, (static), q4_mix_loop, &lc);
    }
    if (want_inj) for (int s = 0; s < hc; s++) Q->inj[s] = 2.0f * sigmoid_f(Q->inj[s]);
    return 0;
}

static void q4_hc_combine(model_t *m) {
    q4_t *Q = m->q4;
    int E = m->n_embd;
    for (int s = 0; s < Q->hc; s++) {
        float w = Q->inj[s];
        float *r = Q->res + (size_t)s * E;
        for (int i = 0; i < E; i++) r[i] += w * Q->blk[i];
    }
}

// a·b and a·c in one pass over a
static void dot2_f32v(const float *a, const float *b, const float *c, int n, float *ab, float *ac) {
#if defined(__AVX2__) && defined(__FMA__)
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps(), t0 = _mm256_setzero_ps(), t1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 a0 = _mm256_loadu_ps(a + i), a1 = _mm256_loadu_ps(a + i + 8);
        s0 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(a1, _mm256_loadu_ps(b + i + 8), s1);
        t0 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(c + i), t0);
        t1 = _mm256_fmadd_ps(a1, _mm256_loadu_ps(c + i + 8), t1);
    }
    float x = hsum_ps(_mm256_add_ps(s0, s1)), y = hsum_ps(_mm256_add_ps(t0, t1));
    for (; i < n; i++) { x += a[i] * b[i]; y += a[i] * c[i]; }
    *ab = x; *ac = y;
#else
    *ab = dot_f32v(a, b, n);
    *ac = dot_f32v(a, c, n);
#endif
}

// q4_gdn_step: the convolution, blocks i0..i1 of FG_FBLK channels; st[k] = the input k steps into the window
typedef struct { const float *conv_w; const float *const *st; const float *qkv; int K; int cd; float *conv; } q4_conv_loop_t;
static void q4_conv_loop(void *ctx, int64_t i0, int64_t i1) {
    const q4_conv_loop_t *l = (const q4_conv_loop_t *)ctx;
    int K = l->K, Kc = K - 1, end = (int)(i1 * FG_FBLK < l->cd ? i1 * FG_FBLK : l->cd);
    for (int c = (int)(i0 * FG_FBLK); c < end; c++) {
        const float *w = l->conv_w + (size_t)c * K;
        float acc = w[K - 1] * l->qkv[c];
        for (int k = 0; k < Kc; k++) acc += w[k] * l->st[k][c];
        l->conv[c] = silu_f(acc);
    }
}

// q4_gdn_step: the delta rule, per value head
typedef struct {
    model_t *m; q4_t *Q; q4layer_t *QL; int nk; int kd; int S; float scale; const float *beta; const
    float *alpha; const float *z; float *core;
} q4_gdn_loop_t;
static void q4_gdn_loop(void *ctx, int64_t i0, int64_t i1) {
    const q4_gdn_loop_t *c = (const q4_gdn_loop_t *)ctx;
    model_t *m = c->m;
    q4_t *Q = c->Q;
    q4layer_t *QL = c->QL;
    int nk = c->nk;
    int kd = c->kd;
    int S = c->S;
    float scale = c->scale;
    const float *beta = c->beta;
    const float *alpha = c->alpha;
    const float *z = c->z;
    float *core = c->core;
    for (int h = (int)i0; h < (int)i1; h++) {
        float b = sigmoid_f(beta[h]);
        float eg = expf(softplus_f(alpha[h] + QL->dt_b[h]) * QL->ssm_a[h]);
        const float *q = Q->conv + (size_t)(h % nk) * S, *k = Q->conv + kd + (size_t)(h % nk) * S;
        const float *v = Q->conv + 2 * kd + (size_t)h * S;
        float *M = QL->ssm_st + (size_t)h * S * S, *o = core + (size_t)h * S;
        float kq = dot_f32v(k, q, S);
        for (int j = 0; j < S; j++) {
            float *row = M + (size_t)j * S, rk, rq;
            dot2_f32v(row, k, q, S, &rk, &rq);
            float delta = (v[j] - eg * rk) * b;
            o[j] = (eg * rq + delta * kq) * scale;
            for (int i = 0; i < S; i++) row[i] = row[i] * eg + delta * k[i];
        }
        // gated RMSNorm: norm(o) · w · sigmoid(z)
        rmsnorm_w(o, QL->ssm_norm, S, m->norm_eps);
        const float *zh = z + (size_t)h * S;
        for (int j = 0; j < S; j++) o[j] *= sigmoid_f(zh[j]);
    }
}

// Gated DeltaNet, the part that runs token by token: convolution, the delta rule and the gated
// norm. qkv/z/beta/alpha are this token's projections; the output goes to core [n_v_heads·S]
static void q4_gdn_step(model_t *m, q4layer_t *QL, const float *qkv, const float *z, const float *beta,
                        const float *alpha, int pos, float *core) {
    q4_t *Q = m->q4;
    int S = Q->hk, nk = Q->n_kh, nv = Q->n_vh, kd = Q->key_dim, cd = Q->conv_dim, K = Q->d_conv;
    // causal depthwise convolution over the last K inputs, then SiLU
    int Kc = K - 1;
    const float *st[Q4_MAX_CONV];
    for (int k = 0; k < Kc; k++) st[k] = QL->conv_st + (size_t)((pos + k) % Kc) * cd;
    {
        q4_conv_loop_t lc = { QL->conv_w, st, qkv, K, cd, Q->conv };
        FG_PAR_FOR(FG_NFBLK(cd), 4, (static), q4_conv_loop, &lc);
    }
    if (Kc > 0)
        for (int c = 0; c < cd; c++) QL->conv_st[(size_t)(pos % Kc) * cd + c] = qkv[c];
    for (int h = 0; h < nk; h++) {
        l2norm_eps(Q->conv + (size_t)h * S, S, m->norm_eps);
        l2norm_eps(Q->conv + kd + (size_t)h * S, S, m->norm_eps);
    }
    // the delta rule, one value head per iteration (key heads repeat: head h reads key head h % nk).
    // Per state row: decay by eg, read with k, add the correction delta·k, read with q. Both reads
    // come from one pass over the old row: (eg·row)·k = eg·(row·k), and
    // (eg·row + delta·k)·q = eg·(row·q) + delta·(k·q); a second pass writes the new row
    float scale = 1.0f / sqrtf((float)S);
    {
        q4_gdn_loop_t lc = { m, Q, QL, nk, kd, S, scale, beta, alpha, z, core };
        FG_PAR_FOR(nv, nv >= 4 ? 1 : nv, (static) if(nv >= 4), q4_gdn_loop, &lc);
    }
}

// Gated DeltaNet layer: x → Q->blk
static int q4_gdn(model_t *m, q4layer_t *QL, const float *x, int pos) {
    q4_t *Q = m->q4;
    int nv = Q->n_vh, cd = Q->conv_dim;
    float *qkv = Q->proj, *z = Q->proj + cd, *beta = Q->bab, *alpha = Q->bab + nv;
    if (QL->qkvz) {
        if (matvec(QL->qkvz, x, Q->proj) != 0) return -1;
    } else {
        tensor_t *t[2] = { QL->qkv, QL->z };
        float *o[2] = { qkv, z };
        if (matvec_multi(2, t, x, o) != 0) return -1;
    }
    if (QL->ba) {
        if (matvec(QL->ba, x, Q->bab) != 0) return -1;
    } else {
        tensor_t *t[2] = { QL->beta, QL->alpha };
        float *o[2] = { beta, alpha };
        if (matvec_multi(2, t, x, o) != 0) return -1;
    }
    q4_gdn_step(m, QL, qkv, z, beta, alpha, pos, Q->core);
    return matvec(QL->ssm_out, Q->core, Q->blk);
}

// q4_attn_tok: indexer score of each block
typedef struct {
    q4_t *Q; q4layer_t *QL; const float *iq; int idim; int inh; float isc;
} q4_idx_loop_t;
static void q4_idx_loop(void *ctx, int64_t i0, int64_t i1) {
    const q4_idx_loop_t *c = (const q4_idx_loop_t *)ctx;
    q4_t *Q = c->Q;
    q4layer_t *QL = c->QL;
    const float *iq = c->iq;
    int idim = c->idim;
    int inh = c->inh;
    float isc = c->isc;
    for (int b = (int)i0; b < (int)i1; b++) {
        const float *pk = QL->idx_pool + (size_t)b * idim;
        float sc = 0.0f;
        for (int h = 0; h < inh; h++) {
            float d = dot_f32v(iq + (size_t)h * idim, pk, idim);
            if (d > 0.0f) sc += d;
        }
        Q->isc[b] = sc * isc;
    }
}

// q4_attn_tok: attention, per query head
typedef struct {
    model_t *m; q4_t *Q; const float *qfull; float *out; const float *ck; const float *cv; int nh; int
    nkv; int hd; int kvd; int nc; int np; int par; float qk_scale;
} q4_att_loop_t;
static void q4_att_loop(void *ctx, int64_t i0, int64_t i1) {
    const q4_att_loop_t *c = (const q4_att_loop_t *)ctx;
    model_t *m = c->m;
    q4_t *Q = c->Q;
    const float *qfull = c->qfull;
    float *out = c->out;
    const float *ck = c->ck;
    const float *cv = c->cv;
    int nh = c->nh;
    int nkv = c->nkv;
    int hd = c->hd;
    int kvd = c->kvd;
    int nc = c->nc;
    int np = c->np;
    int par = c->par;
    float qk_scale = c->qk_scale;
    for (int h = (int)i0; h < (int)i1; h++) {
        float *sc = m->bscores + (size_t)(par ? fg_thread_num() : 0) * m->n_ctx;
        int kvh = h / (nh / nkv);
        const float *qh = m->q + (size_t)h * hd;
        for (int j = 0; j < np; j++) {
            int p = nc >= 0 ? Q->cells[j] : j;
            sc[j] = dot_f32v(qh, ck + (size_t)p * kvd + (size_t)kvh * hd, hd) * qk_scale;
        }
        softmax_inplace(sc, np);
        float *oh = out + (size_t)h * hd;
        memset(oh, 0, (size_t)hd * sizeof(float));
        for (int j = 0; j < np; j++) {
            int p = nc >= 0 ? Q->cells[j] : j;
            const float *pv = cv + (size_t)p * kvd + (size_t)kvh * hd;
            float w = sc[j];
            for (int i = 0; i < hd; i++) oh[i] += w * pv[i];
        }
        const float *gate = qfull + (size_t)h * 2 * hd + hd;
        for (int i = 0; i < hd; i++) oh[i] *= sigmoid_f(gate[i]);
    }
}

// full attention for one token, after the projections: qfull = [q | gate] per head, k, v, and
// (with the indexer) iq = the indexer query, with this token's raw indexer key already stored in
// QL->idx_raw[pos]. Stores k/v in the cache, pools a finished indexer block, and writes the gated
// attention output (before wo) to out [n_head·head_dim]
static void q4_attn_tok(model_t *m, int il, const float *qfull, float *k, const float *v, float *iq,
                        int pos, float *out) {
    q4_t *Q = m->q4;
    layer_t *L = &m->layers[il];
    q4layer_t *QL = &Q->L[il];
    int hd = L->head_dim, nh = L->n_head, nkv = L->n_head_kv, kvd = L->kv_dim;
    int n_rot = m->n_rot > 0 && m->n_rot <= hd ? m->n_rot : hd;
    for (int h = 0; h < nh; h++) {
        memcpy(m->q + (size_t)h * hd, qfull + (size_t)h * 2 * hd, (size_t)hd * sizeof(float));
        rmsnorm_w(m->q + (size_t)h * hd, L->q_norm, hd, m->norm_eps);
    }
    for (int h = 0; h < nkv; h++) rmsnorm_w(k + (size_t)h * hd, L->k_norm, hd, m->norm_eps);
    q4_rope(Q, m->q, L->q_dim, hd, n_rot, pos, 0, m->rope_base);
    q4_rope(Q, k, kvd, hd, n_rot, pos, 0, m->rope_base);
    memcpy(m->cache_k[il] + (size_t)pos * kvd, k, (size_t)kvd * sizeof(float));
    memcpy(m->cache_v[il] + (size_t)pos * kvd, v, (size_t)kvd * sizeof(float));

    // which positions this token attends to: all of 0..pos, unless the indexer narrows them
    int nc = -1;
    if (QL->idx_q && QL->ratio > 1) {
        int kp = QL->ratio, idim = Q->idx_dim, inh = Q->idx_nh;
        if ((pos + 1) % kp == 0) {   // this token finishes a block: pool its raw keys
            int b = pos / kp;
            float *pk = QL->idx_pool + (size_t)b * idim;
            for (int i = 0; i < idim; i++) {
                float acc = 0.0f;
                for (int r = 0; r < kp; r++) acc += QL->idx_raw[(size_t)(b * kp + r) * idim + i];
                pk[i] = acc / (float)kp;
            }
            rmsnorm_w(pk, QL->idx_kn, idim, m->norm_eps);
            q4_rope(Q, pk, idim, idim, n_rot <= idim ? n_rot : idim, b * kp, b * kp, m->rope_base);
        }
        int nvis = (pos + 1) / kp, ntop = Q->top_k / kp;
        if (nvis > ntop) {
            for (int h = 0; h < inh; h++) rmsnorm_w(iq + (size_t)h * idim, QL->idx_qn, idim, m->norm_eps);
            q4_rope(Q, iq, inh * idim, idim, n_rot <= idim ? n_rot : idim, pos, 0, m->rope_base);
            float isc = 1.0f / sqrtf((float)idim);
            {
                q4_idx_loop_t lc = { Q, QL, iq, idim, inh, isc };
                FG_PAR_FOR(nvis, nvis >= 256 ? 16 : nvis, (static) if(nvis >= 256), q4_idx_loop, &lc);
            }
            // the ntop best blocks — a partial selection, ntop ≪ nvis. Equal scores (all heads
            // negative gives exactly 0) keep the earlier block, as llama.cpp's top_k does
            for (int b = 0; b < nvis; b++) Q->isel[b] = b;
            for (int j = 0; j < ntop; j++) {
                int best = j;
                for (int r = j + 1; r < nvis; r++) {
                    int a = Q->isel[r], c = Q->isel[best];
                    if (Q->isc[a] > Q->isc[c] || (Q->isc[a] == Q->isc[c] && a < c)) best = r;
                }
                int tmp = Q->isel[j]; Q->isel[j] = Q->isel[best]; Q->isel[best] = tmp;
            }
            // positions in increasing order: mark the chosen blocks, then walk them
            for (int b = 0; b < nvis; b++) Q->isc[b] = 0.0f;
            for (int j = 0; j < ntop; j++) Q->isc[Q->isel[j]] = 1.0f;
            nc = 0;
            for (int b = 0; b < nvis; b++)
                if (Q->isc[b] != 0.0f) for (int r = 0; r < kp; r++) Q->cells[nc++] = b * kp + r;
            for (int p = nvis * kp; p <= pos; p++) Q->cells[nc++] = p;   // the unfinished block
        }
    }

    float qk_scale = Q->attn_scale > 0.0f ? Q->attn_scale : 1.0f / sqrtf((float)hd);
    int np = nc >= 0 ? nc : pos + 1;
    const float *ck = m->cache_k[il], *cv = m->cache_v[il];
    int par = (long)np * nh >= 2048;
    {
        q4_att_loop_t lc = { m, Q, qfull, out, ck, cv, nh, nkv, hd, kvd, nc, np, par, qk_scale };
        FG_PAR_FOR(nh, par ? 1 : nh, (static) if(par), q4_att_loop, &lc);
    }
}

// full attention layer (QSA when the indexer is present): x → Q->blk
static int q4_attn(model_t *m, int il, const float *x, int pos) {
    q4_t *Q = m->q4;
    layer_t *L = &m->layers[il];
    q4layer_t *QL = &Q->L[il];
    tensor_t *t[3] = { L->wq, L->wk, L->wv };
    float *o3[3] = { Q->qfull, m->k, m->v };
    if (matvec_multi(3, t, x, o3) != 0) return -1;
    if (QL->idx_q && QL->ratio > 1) {
        tensor_t *ti[2] = { QL->idx_k, QL->idx_q };
        float *oi[2] = { QL->idx_raw + (size_t)pos * Q->idx_dim, Q->iq };
        if (matvec_multi(2, ti, x, oi) != 0) return -1;
    }
    q4_attn_tok(m, il, Q->qfull, m->k, m->v, Q->iq, pos, m->attn_out);
    return matvec(L->wo, m->attn_out, Q->blk);
}

// PLE n-gram hash embedding of one token: the table rows of its hash heads → pemb [n_heads·ple_hd]
static int q4_ple_emb(model_t *m, int token, int pos, float *pemb) {
    q4_t *Q = m->q4;
    int ng = Q->ple_ngram, hd = Q->ple_hd;
    // the token and the ones before it; a missing one or an end-of-text cuts the window there
    int64_t ctx[Q4_MAX_NGRAM];
    int cut = 0;
    ctx[0] = token;
    for (int s = 1; s < ng; s++) {
        int t = pos - s >= 0 ? Q->hist[pos - s] : -1;
        cut = cut || t < 0 || t == Q->ple_eos;
        ctx[s] = cut ? Q->ple_eos : t;
    }
    tensor_t *tab = Q->ple_tab;
    uint64_t stride = row_stride(tab->type, tab->ne[0]);
    for (int n = 2; n <= ng; n++) {
        uint64_t mixed = (uint64_t)ctx[0] * Q->ple_mult[0];
        for (int j = 1; j < n; j++) mixed ^= (uint64_t)ctx[j] * Q->ple_mult[j];
        for (int g = 0; g < Q->ple_per; g++) {
            int h = (n - 2) * Q->ple_per + g;
            uint64_t row = mixed % (uint64_t)Q->ple_voc[h] + (uint64_t)Q->ple_off[h];
            if (dequantize_row(tab->type, tab->data + row * stride, pemb + (size_t)h * hd, hd) != 0) return -1;
        }
    }
    if (Q->ple_scale != 1.0f)
        for (int i = 0; i < Q->ple_nh * hd; i++) pemb[i] *= Q->ple_scale;
    return 0;
}

// the rest of PLE for one token: gate each stream of res by key·query, convolve, add to res.
// pkey [hc_dim] is normalized in place
static void q4_ple_apply(model_t *m, q4layer_t *QL, float *pkey, const float *pval, float *res, int pos) {
    q4_t *Q = m->q4;
    int E = m->n_embd, hc = Q->hc, hcd = Q->hc_dim, ng = Q->ple_ngram;
    float isq = 1.0f / sqrtf((float)E);
    for (int s = 0; s < hc; s++) {
        float *ks = pkey + (size_t)s * E, *qs = Q->pn + (size_t)s * E;
        rmsnorm_w(ks, QL->ple_nk + (size_t)s * E, E, m->norm_eps);
        memcpy(qs, res + (size_t)s * E, (size_t)E * sizeof(float));
        rmsnorm_w(qs, QL->ple_nq + (size_t)s * E, E, m->norm_eps);
        float sc = dot_f32v(ks, qs, E) * isq;
        float mag = sqrtf(fabsf(sc) > 1e-6f ? fabsf(sc) : 1e-6f);
        float gate = sigmoid_f(sc > 0.0f ? mag : sc < 0.0f ? -mag : 0.0f);
        float *gs = Q->pg + (size_t)s * E, *ns = Q->pn + (size_t)s * E;
        for (int i = 0; i < E; i++) gs[i] = pval[i] * gate;
        memcpy(ns, gs, (size_t)E * sizeof(float));
        rmsnorm_w(ns, QL->ple_nc + (size_t)s * E, E, m->norm_eps);
    }
    // depthwise causal convolution dilated by the n-gram size, then SiLU; history kept per position
    int kern = Q->ple_kern, H = (kern - 1) * ng;
    for (int c = 0; c < hcd; c++) {
        const float *w = QL->ple_conv + (size_t)c * kern;
        float acc = w[kern - 1] * Q->pn[c];
        for (int k = 0; k < kern - 1; k++) {
            int d = (kern - 1 - k) * ng;
            int slot = ((pos - d) % H + H) % H;
            acc += w[k] * Q->ple_st[(size_t)slot * hcd + c];
        }
        if (H > 0) Q->ple_st[(size_t)(pos % H) * hcd + c] = Q->pn[c];
        res[c] += Q->pg[c] + silu_f(acc);
    }
}

// PLE n-gram hash embedding, added to the streams of Q->res before layer il
static int q4_ple(model_t *m, q4layer_t *QL, int token, int pos) {
    q4_t *Q = m->q4;
    if (q4_ple_emb(m, token, pos, Q->pemb) != 0) return -1;
    tensor_t *t[2] = { QL->ple_key, QL->ple_value };
    float *o[2] = { Q->pkey, Q->pval };
    if (matvec_multi(2, t, Q->pemb, o) != 0) return -1;
    q4_ple_apply(m, QL, Q->pkey, Q->pval, Q->res, pos);
    return 0;
}

static void q4_reset(model_t *m) {
    q4_t *Q = m->q4;
    for (int il = 0; il < m->n_layer; il++) {
        q4layer_t *QL = &Q->L[il];
        if (!QL->recr) continue;
        if (Q->d_conv > 1) memset(QL->conv_st, 0, (size_t)(Q->d_conv - 1) * Q->conv_dim * sizeof(float));
        memset(QL->ssm_st, 0, (size_t)Q->n_vh * Q->hk * Q->hk * sizeof(float));
    }
    if (Q->ple_st) memset(Q->ple_st, 0, (size_t)(Q->ple_kern - 1) * Q->ple_ngram * Q->hc_dim * sizeof(float));
    Q->rs_pos = 0;
}

static float *q4_forward(model_t *m, int token, int pos) {
    q4_t *Q = m->q4;
    int E = m->n_embd;
    if (pos == 0) q4_reset(m);
    else if (pos != Q->rs_pos) {
        fprintf(stderr, "qwen4: the recurrent state is at position %d, cannot continue at %d\n", Q->rs_pos, pos);
        return NULL;
    }
    if (pos >= m->n_ctx || token < 0 || token >= m->n_vocab) return NULL;
    Q->hist[pos] = token;
    if (read_embedding(m->tok_embd, token, m->x, E, 1.0f) != 0) return NULL;
    for (int s = 0; s < Q->hc; s++) memcpy(Q->res + (size_t)s * E, m->x, (size_t)E * sizeof(float));

    for (int il = 0; il < m->n_layer; il++) {
        layer_t *L = &m->layers[il];
        q4layer_t *QL = &Q->L[il];
        if (il == Q->ple_layer && q4_ple(m, QL, token, pos) != 0) return NULL;
        if (q4_hc_mix(m, QL->hc_norm[0], QL->hc_dinj[0], QL->hc_down[0], QL->hc_inj[0], QL->hc_up[0], 1) != 0)
            return NULL;
        if (QL->recr ? q4_gdn(m, QL, Q->mix, pos) : q4_attn(m, il, Q->mix, pos)) return NULL;
        q4_hc_combine(m);
        if (q4_hc_mix(m, QL->hc_norm[1], QL->hc_dinj[1], QL->hc_down[1], QL->hc_inj[1], QL->hc_up[1], 1) != 0)
            return NULL;
        // routed experts + the shared expert, scaled by its own sigmoid gate
        if (moe_ffn(m, L, Q->mix, Q->blk) != 0) return NULL;
        tensor_t *t[2] = { L->ffn_gate, L->ffn_up };
        float *o[2] = { Q->sh_g, Q->sh_u };
        if (matvec_multi(2, t, Q->mix, o) != 0) return NULL;
        for (int i = 0; i < L->ff_dim; i++) Q->sh_g[i] = silu_f(Q->sh_g[i]) * Q->sh_u[i];
        if (matvec(L->ffn_down, Q->sh_g, Q->sh_o) != 0) return NULL;
        float sg = sigmoid_f(dot_f32v(QL->shexp_gate, Q->mix, E));
        for (int i = 0; i < E; i++) Q->blk[i] += sg * Q->sh_o[i];
        q4_hc_combine(m);
    }
    Q->rs_pos = pos + 1;
    // the final mixer is the output norm
    if (q4_hc_mix(m, Q->head_norm, NULL, Q->head_down, NULL, Q->head_up, 0) != 0) return NULL;
    if (matvec(m->output, Q->mix, m->logits) != 0) return NULL;
    return m->logits;
}

// -------------------------------------------------------------------------
// Qwen 4 prompt in batches: up to Q4_BATCH tokens go through each layer together, so every weight
// matrix is read once per batch instead of once per token (and the output head only for the last
// token). The matrix products are batched; the recurrent parts (DeltaNet convolution and state,
// attention over the cache, the PLE convolution) still run token by token in order, with the same
// code as q4_forward. The routed experts are batched per expert: the tokens that picked an expert
// go through it together; batches larger than the generic FG_BATCH let each expert see more of
// them (with many experts, a 64-token batch reads nearly every expert for a few tokens each).
// -------------------------------------------------------------------------

#define Q4_BATCH 256

typedef struct q4batch_s {
    float *res, *xn, *lo, *gt, *mix, *inj, *blk;
    float *proj, *bab, *core;
    float *qf, *kk, *vv, *iq, *att;
    float *pemb, *pkey, *pval;
    float *prob, *w, *xe, *ge, *he, *de, *dsum;
    int *sel, *etok;
    float *sg, *su, *so;
    float *logits;
    int lw, pw, qfw, kvw, iqw, attw, ffs;
} q4batch_t;

static int q4_batch_alloc(model_t *m) {
    q4_t *Q = m->q4;
    if (Q->B) return 0;
    q4batch_t *B = (q4batch_t *)calloc(1, sizeof(q4batch_t));
    if (!B) return -1;
    int E = m->n_embd, hcd = Q->hc_dim, k = m->n_expert_used, ff = m->ff_exp;
    size_t N = Q4_BATCH;
    B->lw = Q->lr + Q->hc;
    B->pw = Q->conv_dim + Q->value_dim;
    B->iqw = Q->idx_nh * Q->idx_dim;
    for (int il = 0; il < m->n_layer; il++) {
        layer_t *L = &m->layers[il];
        if (!Q->L[il].recr) {
            if (2 * L->q_dim > B->qfw) B->qfw = 2 * L->q_dim;
            if (L->kv_dim > B->kvw) B->kvw = L->kv_dim;
            if (L->q_dim > B->attw) B->attw = L->q_dim;
        }
        if (L->ffn_gate && (int)tensor_rows(L->ffn_gate) > B->ffs) B->ffs = (int)tensor_rows(L->ffn_gate);
    }
    int ok = 1;
#define QB_ALLOC(f, n) do { B->f = (float *)malloc((size_t)(n) * N * sizeof(float) + 64); ok = ok && B->f; } while (0)
    QB_ALLOC(res, hcd); QB_ALLOC(xn, hcd); QB_ALLOC(lo, B->lw); QB_ALLOC(gt, hcd); QB_ALLOC(mix, E);
    QB_ALLOC(inj, Q->hc); QB_ALLOC(blk, E);
    QB_ALLOC(proj, B->pw); QB_ALLOC(bab, 2 * Q->n_vh); QB_ALLOC(core, Q->value_dim);
    QB_ALLOC(qf, B->qfw); QB_ALLOC(kk, B->kvw); QB_ALLOC(vv, B->kvw); QB_ALLOC(iq, B->iqw); QB_ALLOC(att, B->attw);
    QB_ALLOC(pemb, E); QB_ALLOC(pkey, hcd); QB_ALLOC(pval, E);
    QB_ALLOC(prob, m->n_expert); QB_ALLOC(w, k); QB_ALLOC(xe, E); QB_ALLOC(ge, 2 * ff); QB_ALLOC(he, ff);
    QB_ALLOC(de, E); QB_ALLOC(dsum, (size_t)k * E);
    QB_ALLOC(sg, B->ffs); QB_ALLOC(su, B->ffs); QB_ALLOC(so, E);
#undef QB_ALLOC
    B->sel = (int *)malloc((size_t)k * N * sizeof(int));
    B->etok = (int *)malloc((size_t)k * N * sizeof(int));
    if (!ok || !B->sel || !B->etok) return -1;   // the parts stay allocated; the caller falls back
    Q->B = B;
    return 0;
}

// matmul for any nb ≤ Q4_BATCH: the batch kernels take up to FG_BATCH inputs per call
static int q4_mm(tensor_t *t, const float *X, int ldx, float *Y, int ldy, int nb) {
    for (int b = 0; b < nb; b += FG_BATCH)
        if (matmul(t, X + (size_t)b * ldx, ldx, Y + (size_t)b * ldy, ldy, nb - b < FG_BATCH ? nb - b : FG_BATCH) != 0)
            return -1;
    return 0;
}

// rows r0 .. r0+n of a matrix as a matrix of its own (one expert of a 3-D expert tensor)
static tensor_t q4_rows(const tensor_t *t, int64_t r0, int64_t n) {
    tensor_t v = *t;
    uint64_t st = row_stride(t->type, t->ne[0]);
    v.data = t->data + (uint64_t)r0 * st;
    v.n_dims = 2;
    v.ne[1] = (uint64_t)n;
    v.ne[2] = v.ne[3] = 1;
    v.nbytes = (uint64_t)n * st;
    v.gpu = NULL;
    v.rp = NULL;
    return v;
}

// q4b_hc_mix: normalize one stream of one token
typedef struct {
    model_t *m; q4batch_t *B; const float *gam; int hc; int hcd; int E;
} q4b_norm_loop_t;
static void q4b_norm_loop(void *ctx, int64_t i0, int64_t i1) {
    const q4b_norm_loop_t *c = (const q4b_norm_loop_t *)ctx;
    model_t *m = c->m;
    q4batch_t *B = c->B;
    const float *gam = c->gam;
    int hc = c->hc;
    int hcd = c->hcd;
    int E = c->E;
    for (int i = (int)i0; i < (int)i1; i++) {
        int b = i / hc, s = i % hc;
        float *xn = B->xn + (size_t)b * hcd + (size_t)s * E;
        memcpy(xn, B->res + (size_t)b * hcd + (size_t)s * E, (size_t)E * sizeof(float));
        rmsnorm_w(xn, gam + (size_t)s * E, E, m->norm_eps);
    }
}

// q4b_hc_mix: gated sum of the streams, per token
typedef struct {
    q4batch_t *B; int hc; int hcd; int E; float ih;
} q4b_mix_loop_t;
static void q4b_mix_loop(void *ctx, int64_t i0, int64_t i1) {
    const q4b_mix_loop_t *c = (const q4b_mix_loop_t *)ctx;
    q4batch_t *B = c->B;
    int hc = c->hc;
    int hcd = c->hcd;
    int E = c->E;
    float ih = c->ih;
    for (int b = (int)i0; b < (int)i1; b++) {
        const float *xn = B->xn + (size_t)b * hcd, *gt = B->gt + (size_t)b * hcd;
        float *mix = B->mix + (size_t)b * E;
        for (int i = 0; i < E; i++) {
            float acc = 0.0f;
            for (int s = 0; s < hc; s++) acc += xn[(size_t)s * E + i] * sigmoid_f(gt[(size_t)s * E + i]);
            mix[i] = acc * ih;
        }
    }
}

// q4_hc_mix for nb tokens: B->res → B->mix (and B->inj)
static int q4b_hc_mix(model_t *m, int nb, const float *gam, tensor_t *dinj, tensor_t *down, tensor_t *inj,
                      tensor_t *up, int want_inj) {
    q4_t *Q = m->q4;
    q4batch_t *B = Q->B;
    int E = m->n_embd, hc = Q->hc, lr = Q->lr, hcd = Q->hc_dim, lw = B->lw;
    float ih = 1.0f / (float)hc;
    {
        q4b_norm_loop_t lc = { m, B, gam, hc, hcd, E };
        FG_PAR_FOR(nb * hc, 1, (static), q4b_norm_loop, &lc);
    }
    if (dinj) {
        if (q4_mm(dinj, B->xn, hcd, B->lo, lw, nb) != 0) return -1;
    } else {
        if (q4_mm(down, B->xn, hcd, B->lo, lw, nb) != 0) return -1;
        if (want_inj && q4_mm(inj, B->xn, hcd, B->lo + lr, lw, nb) != 0) return -1;
    }
    for (int b = 0; b < nb; b++) {
        float *lo = B->lo + (size_t)b * lw;
        for (int i = 0; i < lr; i++) lo[i] = silu_f(lo[i] * ih);
        if (want_inj) for (int s = 0; s < hc; s++) B->inj[(size_t)b * hc + s] = 2.0f * sigmoid_f(lo[lr + s] * ih);
    }
    if (q4_mm(up, B->lo, lw, B->gt, hcd, nb) != 0) return -1;
    {
        q4b_mix_loop_t lc = { B, hc, hcd, E, ih };
        FG_PAR_FOR(nb, 1, (static), q4b_mix_loop, &lc);
    }
    return 0;
}

// q4b_hc_combine: add the block output to one stream of one token
typedef struct {
    q4_t *Q; q4batch_t *B; int hc; int E;
} q4b_combine_loop_t;
static void q4b_combine_loop(void *ctx, int64_t i0, int64_t i1) {
    const q4b_combine_loop_t *c = (const q4b_combine_loop_t *)ctx;
    q4_t *Q = c->Q;
    q4batch_t *B = c->B;
    int hc = c->hc;
    int E = c->E;
    for (int i = (int)i0; i < (int)i1; i++) {
        int b = i / hc, s = i % hc;
        float w = B->inj[i];
        float *r = B->res + (size_t)b * Q->hc_dim + (size_t)s * E;
        const float *o = B->blk + (size_t)b * E;
        for (int j = 0; j < E; j++) r[j] += w * o[j];
    }
}

static void q4b_hc_combine(model_t *m, int nb) {
    q4_t *Q = m->q4;
    q4batch_t *B = Q->B;
    int E = m->n_embd, hc = Q->hc;
    {
        q4b_combine_loop_t lc = { Q, B, hc, E };
        FG_PAR_FOR(nb * hc, 1, (static), q4b_combine_loop, &lc);
    }
}

static int q4b_gdn(model_t *m, q4layer_t *QL, int nb, int pos0) {
    q4_t *Q = m->q4;
    q4batch_t *B = Q->B;
    int E = m->n_embd, nv = Q->n_vh, cd = Q->conv_dim, pw = B->pw, vd = Q->value_dim;
    if (QL->qkvz) {
        if (q4_mm(QL->qkvz, B->mix, E, B->proj, pw, nb) != 0) return -1;
    } else {
        if (q4_mm(QL->qkv, B->mix, E, B->proj, pw, nb) != 0) return -1;
        if (q4_mm(QL->z, B->mix, E, B->proj + cd, pw, nb) != 0) return -1;
    }
    if (QL->ba) {
        if (q4_mm(QL->ba, B->mix, E, B->bab, 2 * nv, nb) != 0) return -1;
    } else {
        if (q4_mm(QL->beta, B->mix, E, B->bab, 2 * nv, nb) != 0) return -1;
        if (q4_mm(QL->alpha, B->mix, E, B->bab + nv, 2 * nv, nb) != 0) return -1;
    }
    for (int b = 0; b < nb; b++) {
        const float *pr = B->proj + (size_t)b * pw, *ba = B->bab + (size_t)b * 2 * nv;
        q4_gdn_step(m, QL, pr, pr + cd, ba, ba + nv, pos0 + b, B->core + (size_t)b * vd);
    }
    return q4_mm(QL->ssm_out, B->core, vd, B->blk, E, nb);
}

static int q4b_attn(model_t *m, int il, int nb, int pos0) {
    q4_t *Q = m->q4;
    q4batch_t *B = Q->B;
    layer_t *L = &m->layers[il];
    q4layer_t *QL = &Q->L[il];
    int E = m->n_embd;
    if (q4_mm(L->wq, B->mix, E, B->qf, B->qfw, nb) != 0) return -1;
    if (q4_mm(L->wk, B->mix, E, B->kk, B->kvw, nb) != 0) return -1;
    if (q4_mm(L->wv, B->mix, E, B->vv, B->kvw, nb) != 0) return -1;
    int idx = QL->idx_q && QL->ratio > 1;
    if (idx) {
        int idim = Q->idx_dim;
        if (q4_mm(QL->idx_k, B->mix, E, QL->idx_raw + (size_t)pos0 * idim, idim, nb) != 0) return -1;
        if (q4_mm(QL->idx_q, B->mix, E, B->iq, B->iqw, nb) != 0) return -1;
    }
    for (int b = 0; b < nb; b++)
        q4_attn_tok(m, il, B->qf + (size_t)b * B->qfw, B->kk + (size_t)b * B->kvw, B->vv + (size_t)b * B->kvw,
                    B->iq + (size_t)b * B->iqw, pos0 + b, B->att + (size_t)b * B->attw);
    return q4_mm(L->wo, B->att, B->attw, B->blk, E, nb);
}

static int q4b_ple(model_t *m, q4layer_t *QL, const int *toks, int nb, int pos0) {
    q4_t *Q = m->q4;
    q4batch_t *B = Q->B;
    int E = m->n_embd, hcd = Q->hc_dim;
    for (int b = 0; b < nb; b++)
        if (q4_ple_emb(m, toks[b], pos0 + b, B->pemb + (size_t)b * E) != 0) return -1;
    if (q4_mm(QL->ple_key, B->pemb, E, B->pkey, hcd, nb) != 0) return -1;
    if (q4_mm(QL->ple_value, B->pemb, E, B->pval, E, nb) != 0) return -1;
    for (int b = 0; b < nb; b++)
        q4_ple_apply(m, QL, B->pkey + (size_t)b * hcd, B->pval + (size_t)b * E, B->res + (size_t)b * hcd, pos0 + b);
    return 0;
}

// q4b_ffn: weighted experts + shared expert, per token
typedef struct {
    q4layer_t *QL; q4batch_t *B; int k; int E;
} q4b_ffn_loop_t;
static void q4b_ffn_loop(void *ctx, int64_t i0, int64_t i1) {
    const q4b_ffn_loop_t *c = (const q4b_ffn_loop_t *)ctx;
    q4layer_t *QL = c->QL;
    q4batch_t *B = c->B;
    int k = c->k;
    int E = c->E;
    for (int b = (int)i0; b < (int)i1; b++) {
        const float *mix = B->mix + (size_t)b * E, *so = B->so + (size_t)b * E, *w = B->w + (size_t)b * k;
        float *o = B->blk + (size_t)b * E;
        for (int i = 0; i < E; i++) {
            float s = 0.0f;
            for (int j = 0; j < k; j++) s += w[j] * B->dsum[((size_t)b * k + j) * E + i];
            o[i] = s;
        }
        float sg = sigmoid_f(dot_f32v(QL->shexp_gate, mix, E));
        for (int i = 0; i < E; i++) o[i] += sg * so[i];
    }
}

// routed experts + the gated shared expert for nb tokens: B->mix → B->blk
static int q4b_ffn(model_t *m, layer_t *L, q4layer_t *QL, int nb) {
    q4_t *Q = m->q4;
    q4batch_t *B = Q->B;
    int E = m->n_embd, ne = m->n_expert, k = m->n_expert_used, ff = m->ff_exp;
    if (q4_mm(L->ffn_gate_inp, B->mix, E, B->prob, ne, nb) != 0) return -1;
    float wsc = m->moe_wscale != 0.0f ? m->moe_wscale : 1.0f;
    for (int b = 0; b < nb; b++) {   // the same choice and weights as moe_ffn
        float *p = B->prob + (size_t)b * ne, *w = B->w + (size_t)b * k;
        int *sel = B->sel + (size_t)b * k;
        softmax_inplace(p, ne);
        float wsum = 0.0f;
        for (int j = 0; j < k; j++) {
            int e = argmax_f(p, ne);
            sel[j] = e;
            w[j] = p[e];
            wsum += p[e];
            p[e] = -1.0f;
        }
        if (wsum < 6.103515625e-5f) wsum = 6.103515625e-5f;
        for (int j = 0; j < k; j++) w[j] = w[j] / wsum * wsc;
    }
    // each expert once, with the tokens that picked it
    tensor_t *tg = L->ffn_gate_exps, *tu = L->ffn_up_exps, *td = L->ffn_down_exps;
    int64_t per_e = L->exps_gu ? 2 * (int64_t)ff : ff;
    for (int e = 0; e < ne; e++) {
        int cnt = 0;
        for (int i = 0; i < nb * k; i++)
            if (B->sel[i] == e) {
                B->etok[cnt] = i;
                memcpy(B->xe + (size_t)cnt * E, B->mix + (size_t)(i / k) * E, (size_t)E * sizeof(float));
                cnt++;
            }
        if (!cnt) continue;
        int gw = 2 * ff;   // B->ge rows: [gate | up]
        if (L->exps_gu) {
            tensor_t v = q4_rows(tg, (int64_t)e * per_e, 2 * (int64_t)ff);
            if (q4_mm(&v, B->xe, E, B->ge, gw, cnt) != 0) return -1;
        } else {
            tensor_t vg = q4_rows(tg, (int64_t)e * ff, ff), vu = q4_rows(tu, (int64_t)e * ff, ff);
            if (q4_mm(&vg, B->xe, E, B->ge, gw, cnt) != 0) return -1;
            if (q4_mm(&vu, B->xe, E, B->ge + ff, gw, cnt) != 0) return -1;
        }
        for (int c = 0; c < cnt; c++) {
            const float *g = B->ge + (size_t)c * gw;
            float *h = B->he + (size_t)c * ff;
            for (int i = 0; i < ff; i++) h[i] = silu_f(g[i]) * g[ff + i];
        }
        tensor_t vd = q4_rows(td, (int64_t)e * E, E);
        if (q4_mm(&vd, B->he, ff, B->de, E, cnt) != 0) return -1;
        for (int c = 0; c < cnt; c++)
            memcpy(B->dsum + (size_t)B->etok[c] * E, B->de + (size_t)c * E, (size_t)E * sizeof(float));
    }
    // shared expert
    int fs = L->ff_dim;
    if (q4_mm(L->ffn_gate, B->mix, E, B->sg, B->ffs, nb) != 0) return -1;
    if (q4_mm(L->ffn_up, B->mix, E, B->su, B->ffs, nb) != 0) return -1;
    for (int b = 0; b < nb; b++) {
        float *g = B->sg + (size_t)b * B->ffs;
        const float *u = B->su + (size_t)b * B->ffs;
        for (int i = 0; i < fs; i++) g[i] = silu_f(g[i]) * u[i];
    }
    if (q4_mm(L->ffn_down, B->sg, B->ffs, B->so, E, nb) != 0) return -1;
    {
        q4b_ffn_loop_t lc = { QL, B, k, E };
        FG_PAR_FOR(nb, 1, (static), q4b_ffn_loop, &lc);
    }
    return 0;
}

// nb ≤ Q4_BATCH prompt tokens at positions pos0.. . want_logits: 0 none, 1 the last token's in
// m->logits, 2 every token's in Q->B->logits [nb][n_vocab]
static int q4_forward_chunk(model_t *m, const int *toks, int nb, int pos0, int want_logits) {
    q4_t *Q = m->q4;
    int E = m->n_embd, hcd = Q->hc_dim;
    if (nb <= 0 || nb > Q4_BATCH || q4_batch_alloc(m) != 0) return -1;
    q4batch_t *B = Q->B;
    if (pos0 == 0) q4_reset(m);
    else if (pos0 != Q->rs_pos) {
        fprintf(stderr, "qwen4: the recurrent state is at position %d, cannot continue at %d\n", Q->rs_pos, pos0);
        return -1;
    }
    if (pos0 + nb > m->n_ctx) return -1;
    for (int b = 0; b < nb; b++) {
        if (toks[b] < 0 || toks[b] >= m->n_vocab) return -1;
        Q->hist[pos0 + b] = toks[b];
        float *r = B->res + (size_t)b * hcd;
        if (read_embedding(m->tok_embd, toks[b], r, E, 1.0f) != 0) return -1;
        for (int s = 1; s < Q->hc; s++) memcpy(r + (size_t)s * E, r, (size_t)E * sizeof(float));
    }
    for (int il = 0; il < m->n_layer; il++) {
        layer_t *L = &m->layers[il];
        q4layer_t *QL = &Q->L[il];
        if (il == Q->ple_layer && q4b_ple(m, QL, toks, nb, pos0) != 0) return -1;
        if (q4b_hc_mix(m, nb, QL->hc_norm[0], QL->hc_dinj[0], QL->hc_down[0], QL->hc_inj[0], QL->hc_up[0], 1) != 0)
            return -1;
        if (QL->recr ? q4b_gdn(m, QL, nb, pos0) : q4b_attn(m, il, nb, pos0)) return -1;
        q4b_hc_combine(m, nb);
        if (q4b_hc_mix(m, nb, QL->hc_norm[1], QL->hc_dinj[1], QL->hc_down[1], QL->hc_inj[1], QL->hc_up[1], 1) != 0)
            return -1;
        if (q4b_ffn(m, L, QL, nb) != 0) return -1;
        q4b_hc_combine(m, nb);
    }
    Q->rs_pos = pos0 + nb;
    if (want_logits == 2) {
        if (!B->logits && !(B->logits = (float *)malloc((size_t)Q4_BATCH * m->n_vocab * sizeof(float)))) return -1;
        if (q4b_hc_mix(m, nb, Q->head_norm, NULL, Q->head_down, NULL, Q->head_up, 0) != 0) return -1;
        return q4_mm(m->output, B->mix, E, B->logits, m->n_vocab, nb);
    }
    if (want_logits) {   // only the last token: its streams through the final mixer, then the head
        memcpy(Q->res, B->res + (size_t)(nb - 1) * hcd, (size_t)hcd * sizeof(float));
        if (q4_hc_mix(m, Q->head_norm, NULL, Q->head_down, NULL, Q->head_up, 0) != 0) return -1;
        if (matvec(m->output, Q->mix, m->logits) != 0) return -1;
    }
    return 0;
}

static float *f32_n(gguf_t *g, const char *name, int64_t n, int *err) {
    int got = 0;
    float *p = load_f32(g, name, &got);
    if (!p) { fprintf(stderr, "missing tensor: %s\n", name); *err = 1; return NULL; }
    if (got != n) { fprintf(stderr, "%s: %d values, expected %lld\n", name, got, (long long)n); *err = 1; free(p); return NULL; }
    return p;
}

// a matrix with `cols` inputs and `rows` outputs
static tensor_t *mat_n(gguf_t *g, const char *name, int cols, int64_t rows, int *err) {
    tensor_t *t = tensor_find(g, name);
    if (!t) { fprintf(stderr, "missing tensor: %s\n", name); *err = 1; return NULL; }
    if (t->ne[0] != (uint64_t)cols || tensor_rows(t) != rows) {
        fprintf(stderr, "%s: shape %llu x %lld, expected %d x %lld\n", name, (unsigned long long)t->ne[0],
                (long long)tensor_rows(t), cols, (long long)rows);
        *err = 1;
        return NULL;
    }
    return t;
}

static int q4_load(model_t *m, gguf_t *g, const char *arch, int n_ctx) {
    if (gpu_requested()) printf("[gpu] %s models run on the CPU only - the GPU is not used\n", arch);
    char key[160], nm[160];
#define QK(fmt) (snprintf(key, sizeof(key), "%s." fmt, arch), key)
    q4_t *Q = (q4_t *)calloc(1, sizeof(q4_t));
    m->q4 = Q;
    int err = 0;
    int n_all = (int)kv_num(g, QK("block_count"), 0);
    m->n_layer = n_all - (int)kv_num(g, QK("nextn_predict_layers"), 0);   // the MTP block is not used
    m->n_embd = (int)kv_num(g, QK("embedding_length"), 0);
    if (m->n_layer <= 0 || m->n_embd <= 0 || m->n_layer > MAX_LAYERS) {
        fprintf(stderr, "bad config: layers=%d embd=%d\n", m->n_layer, m->n_embd);
        return -1;
    }
    int E = m->n_embd;
    m->n_kv_from_start = m->n_layer;
    m->embd_scale = 1.0f;
    m->norm_eps = (float)kv_num(g, QK("attention.layer_norm_rms_epsilon"), 1e-6);
    m->rope_base = kv_num(g, QK("rope.freq_base"), 10000.0);
    m->n_rot = (int)kv_num(g, QK("rope.dimension_count"), 0);
    kv_t *sec = kv_find(g, QK("rope.dimension_sections"));
    if (sec && sec->kind == KV_INT_ARR)
        for (int i = 0; i < 4 && i < (int)sec->iarr_n; i++) Q->sect[i] = sec->iarr[i];
    Q->attn_scale = (float)kv_num(g, QK("attention.scale"), 0.0);
    m->n_expert = (int)kv_num(g, QK("expert_count"), 0);
    m->n_expert_used = (int)kv_num(g, QK("expert_used_count"), 0);
    m->moe_wscale = (float)kv_num(g, QK("expert_weights_scale"), 0.0);
    if (m->n_expert <= 0 || m->n_expert_used <= 0 || m->n_expert_used > m->n_expert) {
        fprintf(stderr, "bad MoE config: experts=%d used=%d\n", m->n_expert, m->n_expert_used);
        return -1;
    }
    Q->d_conv = (int)kv_num(g, QK("ssm.conv_kernel"), 0);
    Q->hk     = (int)kv_num(g, QK("ssm.state_size"), 0);
    Q->n_vh   = (int)kv_num(g, QK("ssm.time_step_rank"), 0);
    Q->n_kh   = (int)kv_num(g, QK("ssm.group_count"), 0);
    Q->hc     = (int)kv_num(g, QK("hyper_connection.count"), 0);
    Q->lr     = (int)kv_num(g, QK("hyper_connection.low_rank"), 0);
    if (Q->d_conv <= 0 || Q->d_conv > Q4_MAX_CONV + 1 || Q->hk <= 0 || Q->n_vh <= 0 || Q->n_kh <= 0 || Q->n_vh % Q->n_kh || Q->hc < 2 || Q->lr <= 0) {
        fprintf(stderr, "bad qwen4 config: conv=%d state=%d v_heads=%d k_heads=%d hc=%d low_rank=%d\n",
                Q->d_conv, Q->hk, Q->n_vh, Q->n_kh, Q->hc, Q->lr);
        return -1;
    }
    // the products below are ints that size buffers: keep them far from overflowing
    if (Q->d_conv > 4096 || Q->lr > 1 << 20 || (int64_t)Q->hc * E > 1 << 28 ||
        (int64_t)Q->hk * Q->n_kh > 1 << 24 || (int64_t)Q->hk * Q->n_vh > 1 << 24) {
        fprintf(stderr, "bad qwen4 config: sizes out of range\n");
        return -1;
    }
    Q->hc_dim = Q->hc * E;
    Q->key_dim = Q->hk * Q->n_kh;
    Q->value_dim = Q->hk * Q->n_vh;
    Q->conv_dim = 2 * Q->key_dim + Q->value_dim;
    Q->idx_nh  = (int)kv_num(g, QK("attention.indexer.head_count"), 0);
    Q->idx_dim = (int)kv_num(g, QK("attention.indexer.key_length"), 0);
    Q->top_k   = (int)kv_num(g, QK("attention.indexer.top_k"), 0);

    // which layers are recurrent: an explicit list, else all but every interval-th layer
    Q->L = (q4layer_t *)calloc((size_t)m->n_layer, sizeof(q4layer_t));
    kv_t *rl = kv_find(g, QK("attention.recurrent_layers"));
    int interval = (int)kv_num(g, QK("full_attention_interval"), 4);
    if (interval <= 0) interval = 4;
    kv_t *cr = kv_find(g, QK("attention.compress_ratios"));
    for (int i = 0; i < m->n_layer; i++) {
        Q->L[i].recr = rl && rl->kind == KV_INT_ARR && (int)rl->iarr_n > i ? rl->iarr[i] != 0
                                                                          : (i + 1) % interval != 0;
        Q->L[i].ratio = cr && cr->kind == KV_INT_ARR ? ((int)cr->iarr_n > i ? cr->iarr[i] : 0)
                                                     : (int)kv_num(g, QK("attention.compress_ratios"), 0);
    }

    // PLE: one layer, hash constants from the metadata
    Q->ple_layer = -1;
    kv_t *pl = kv_find(g, QK("ple.layers"));
    if (pl && pl->kind == KV_INT_ARR && pl->iarr_n > 0) {
        if (pl->iarr_n != 1) { fprintf(stderr, "qwen4: only one PLE layer is supported\n"); return -1; }
        Q->ple_layer = pl->iarr[0];
        Q->ple_ngram = (int)kv_num(g, QK("ple.ngram_size"), 0);
        Q->ple_per   = (int)kv_num(g, QK("ple.heads_per_ngram"), 0);
        Q->ple_kern  = (int)kv_num(g, QK("ple.conv_kernel"), 0);
        Q->ple_eos   = (int)kv_num(g, QK("ple.eos_token_id"), 0);
        Q->ple_hd    = (int)kv_num(g, QK("embedding_length_per_layer_input"), 0);
        Q->ple_nh    = (Q->ple_ngram - 1) * Q->ple_per;
        kv_t *mu = kv_find(g, QK("ple.layer_multipliers"));
        kv_t *of = kv_find(g, QK("ple.head_offsets"));
        kv_t *vs = kv_find(g, QK("ple.head_vocab_sizes"));
        if (Q->ple_layer < 0 || Q->ple_layer >= m->n_layer || Q->ple_ngram < 2 || Q->ple_ngram > Q4_MAX_NGRAM ||
            Q->ple_nh <= 0 || Q->ple_nh > Q4_MAX_PLE_HEADS || Q->ple_kern <= 0 || Q->ple_kern > 4096 || Q->ple_hd <= 0 ||
            Q->ple_nh * Q->ple_hd != E || !mu || mu->kind != KV_INT_ARR || (int)mu->iarr_n < Q->ple_ngram ||
            !of || of->kind != KV_INT_ARR || (int)of->iarr_n < Q->ple_nh ||
            !vs || vs->kind != KV_INT_ARR || (int)vs->iarr_n < Q->ple_nh) {
            fprintf(stderr, "qwen4: bad PLE metadata\n");
            return -1;
        }
        for (int i = 0; i < Q->ple_ngram; i++) Q->ple_mult[i] = (uint64_t)mu->larr[i];
        for (int h = 0; h < Q->ple_nh; h++) {
            Q->ple_off[h] = of->larr[h];
            Q->ple_voc[h] = vs->larr[h];
            if (Q->ple_voc[h] <= 0 || Q->ple_voc[h] > INT64_MAX / 2 || Q->ple_off[h] < 0 || Q->ple_off[h] > INT64_MAX / 2) { fprintf(stderr, "qwen4: bad PLE head range\n"); return -1; }
        }
        Q->ple_tab = must_tensor(g, "per_layer_token_embd.weight", &err);
        if (err) return -1;
        int64_t need = 0;
        for (int h = 0; h < Q->ple_nh; h++) if (Q->ple_off[h] + Q->ple_voc[h] > need) need = Q->ple_off[h] + Q->ple_voc[h];
        if (Q->ple_tab->ne[0] != (uint64_t)Q->ple_hd || tensor_rows(Q->ple_tab) < need ||
            tensor_nbytes(Q->ple_tab->type, 1) == 0) {
            fprintf(stderr, "qwen4: per_layer_token_embd has the wrong shape or type %s\n", type_name(Q->ple_tab->type));
            return -1;
        }
        Q->ple_scale = 1.0f;
        float *ps = load_f32(g, "per_layer_token_embd.scale", NULL);
        if (ps) { Q->ple_scale = ps[0]; free(ps); }
    }

    m->tok_embd = must_tensor(g, "token_embd.weight", &err);
    if (err) return -1;
    m->n_vocab = (int)tensor_rows(m->tok_embd);
    m->output = tensor_find(g, "output.weight");
    if (!m->output) m->output = m->tok_embd;
    // one embedding per token, one logit per token
    if (shape_mat(m->tok_embd, E, -1) != 0 || shape_mat(m->output, E, m->n_vocab) != 0) return -1;
    int hc = Q->hc, hcd = Q->hc_dim, lr = Q->lr;
    Q->head_norm = f32_n(g, "output_hc_norm.weight", hcd, &err);
    Q->head_down = mat_n(g, "output_hc_down.weight", hcd, lr, &err);
    Q->head_up   = mat_n(g, "output_hc_up.weight", lr, hcd, &err);
    if (err) return -1;

    int max_q = 0, max_kv = 0, max_ff = 0, max_ratio = 0, has_idx = 0;
    for (int i = 0; i < m->n_layer && !err; i++) {
        layer_t *L = &m->layers[i];
        q4layer_t *QL = &Q->L[i];
#define QB(fmt) (snprintf(nm, sizeof(nm), "blk.%d." fmt, i), nm)
        const char *pre[2] = { "attn", "ffn" };
        for (int j = 0; j < 2; j++) {
            snprintf(nm, sizeof(nm), "blk.%d.hc_%s_norm.weight", i, pre[j]); QL->hc_norm[j] = f32_n(g, nm, hcd, &err);
            snprintf(nm, sizeof(nm), "blk.%d.hc_%s_up.weight", i, pre[j]); QL->hc_up[j] = mat_n(g, nm, lr, hcd, &err);
            snprintf(nm, sizeof(nm), "blk.%d.hc_%s_down_inject.weight", i, pre[j]);
            if (tensor_find(g, nm)) QL->hc_dinj[j] = mat_n(g, nm, hcd, lr + hc, &err);
            else {
                snprintf(nm, sizeof(nm), "blk.%d.hc_%s_down.weight", i, pre[j]); QL->hc_down[j] = mat_n(g, nm, hcd, lr, &err);
                snprintf(nm, sizeof(nm), "blk.%d.hc_%s_inject.weight", i, pre[j]); QL->hc_inj[j] = mat_n(g, nm, hcd, hc, &err);
            }
        }
        if (QL->recr) {
            int cd = Q->conv_dim, vd = Q->value_dim, nv = Q->n_vh;
            if (tensor_find(g, QB("attn_qkv_gate.weight"))) QL->qkvz = mat_n(g, nm, E, cd + vd, &err);
            else {
                QL->qkv = mat_n(g, QB("attn_qkv.weight"), E, cd, &err);
                QL->z   = mat_n(g, QB("attn_gate.weight"), E, vd, &err);
            }
            if (tensor_find(g, QB("ssm_beta_alpha.weight"))) QL->ba = mat_n(g, nm, E, 2 * nv, &err);
            else {
                QL->beta  = mat_n(g, QB("ssm_beta.weight"), E, nv, &err);
                QL->alpha = mat_n(g, QB("ssm_alpha.weight"), E, nv, &err);
            }
            QL->conv_w   = f32_n(g, QB("ssm_conv1d.weight"), (int64_t)Q->d_conv * cd, &err);
            QL->dt_b     = f32_n(g, QB("ssm_dt.bias"), nv, &err);
            QL->ssm_a    = f32_n(g, QB("ssm_a"), nv, &err);
            QL->ssm_norm = f32_n(g, QB("ssm_norm.weight"), Q->hk, &err);
            QL->ssm_out  = mat_n(g, QB("ssm_out.weight"), vd, E, &err);
            if (err) break;
            QL->conv_st = (float *)calloc((size_t)(Q->d_conv > 1 ? Q->d_conv - 1 : 1) * cd, sizeof(float));
            QL->ssm_st  = (float *)calloc((size_t)nv * Q->hk * Q->hk, sizeof(float));
        } else {
            int qn = 0;
            L->q_norm = load_f32(g, QB("attn_q_norm.weight"), &qn);
            if (!L->q_norm) { fprintf(stderr, "missing tensor: %s\n", nm); err = 1; break; }
            L->head_dim = qn;
            L->wq = must_tensor(g, QB("attn_q.weight"), &err);
            L->wk = must_tensor(g, QB("attn_k.weight"), &err);
            L->wv = must_tensor(g, QB("attn_v.weight"), &err);
            L->wo = must_tensor(g, QB("attn_output.weight"), &err);
            L->k_norm = f32_n(g, QB("attn_k_norm.weight"), qn, &err);
            if (err) break;
            int hd = L->head_dim;
            L->n_head = (int)(tensor_rows(L->wq) / (2LL * hd));
            L->q_dim = L->n_head * hd;
            L->kv_dim = (int)tensor_rows(L->wk);
            L->n_head_kv = L->kv_dim / hd;
            if (L->n_head <= 0 || tensor_rows(L->wq) != 2LL * L->q_dim || L->n_head_kv <= 0 ||
                L->n_head_kv * hd != L->kv_dim || L->n_head % L->n_head_kv || tensor_rows(L->wv) != L->kv_dim ||
                L->wq->ne[0] != (uint64_t)E || L->wk->ne[0] != (uint64_t)E || L->wv->ne[0] != (uint64_t)E ||
                L->wo->ne[0] != (uint64_t)L->q_dim || tensor_rows(L->wo) != E) {
                fprintf(stderr, "L%d: attention shapes do not match head_dim %d\n", i, hd);
                err = 1;
                break;
            }
            if (tensor_find(g, QB("indexer.q_proj.weight")) && QL->ratio > 1) {
                if (Q->idx_nh <= 0 || Q->idx_dim <= 0 || (int64_t)Q->idx_nh * Q->idx_dim > 1 << 28 || Q->top_k <= 0 || Q->top_k % QL->ratio) {
                    fprintf(stderr, "L%d: bad indexer config\n", i); err = 1; break;
                }
                QL->idx_q  = mat_n(g, QB("indexer.q_proj.weight"), E, (int64_t)Q->idx_nh * Q->idx_dim, &err);
                QL->idx_k  = mat_n(g, QB("indexer.k_proj.weight"), E, Q->idx_dim, &err);
                QL->idx_qn = f32_n(g, QB("indexer.q_norm.weight"), Q->idx_dim, &err);
                QL->idx_kn = f32_n(g, QB("indexer.k_norm.weight"), Q->idx_dim, &err);
                if (err) break;
                QL->idx_raw  = (float *)malloc((size_t)n_ctx * Q->idx_dim * sizeof(float));
                QL->idx_pool = (float *)malloc(((size_t)n_ctx / QL->ratio + 1) * Q->idx_dim * sizeof(float));
                has_idx = 1;
                if (QL->ratio > max_ratio) max_ratio = QL->ratio;
            } else QL->ratio = 0;
            m->cache_cap[i] = n_ctx;
            m->cache_k[i] = (float *)malloc((size_t)n_ctx * L->kv_dim * sizeof(float));
            m->cache_v[i] = (float *)malloc((size_t)n_ctx * L->kv_dim * sizeof(float));
            if (L->q_dim > max_q) max_q = L->q_dim;
            if (L->kv_dim > max_kv) max_kv = L->kv_dim;
        }
        if (i == Q->ple_layer) {
            if (!QL->recr) { fprintf(stderr, "qwen4: the PLE layer %d is not a linear attention layer\n", i); err = 1; break; }
            QL->ple_key   = mat_n(g, QB("ple_key.weight"), E, hcd, &err);
            QL->ple_value = mat_n(g, QB("ple_value.weight"), E, E, &err);
            QL->ple_nk    = f32_n(g, QB("ple_norm_key.weight"), hcd, &err);
            QL->ple_nq    = f32_n(g, QB("ple_norm_query.weight"), hcd, &err);
            QL->ple_nc    = f32_n(g, QB("ple_norm_conv.weight"), hcd, &err);
            QL->ple_conv  = f32_n(g, QB("ple_conv1d.weight"), (int64_t)Q->ple_kern * hcd, &err);
        }
        // MoE: routed experts (stay in the mmap) + the shared expert
        L->ffn_gate_inp = mat_n(g, QB("ffn_gate_inp.weight"), E, m->n_expert, &err);
        L->ffn_down_exps = must_tensor(g, QB("ffn_down_exps.weight"), &err);
        if (err) break;
        if (m->ff_exp <= 0) m->ff_exp = (int)L->ffn_down_exps->ne[0];
        int ffe = m->ff_exp;
        if (ffe <= 0 || ffe > 1 << 28) { fprintf(stderr, "L%d: bad expert size %d\n", i, ffe); err = 1; break; }
        if (tensor_find(g, QB("ffn_gate_up_exps.weight"))) {
            L->ffn_gate_exps = L->ffn_up_exps = must_tensor(g, nm, &err);
            L->exps_gu = 1;
            if (!err && !exps_shape_ok(L->ffn_gate_exps, E, 2 * ffe, m->n_expert)) err = 2;
        } else {
            L->ffn_gate_exps = must_tensor(g, QB("ffn_gate_exps.weight"), &err);
            L->ffn_up_exps   = must_tensor(g, QB("ffn_up_exps.weight"), &err);
            if (!err && (!exps_shape_ok(L->ffn_gate_exps, E, ffe, m->n_expert) ||
                         !exps_shape_ok(L->ffn_up_exps, E, ffe, m->n_expert))) err = 2;
        }
        if (!err && !exps_shape_ok(L->ffn_down_exps, ffe, E, m->n_expert)) err = 2;
        if (err == 2) {
            fprintf(stderr, "L%d: MoE tensor shapes do not match embd=%d ff_exp=%d experts=%d\n", i, E, ffe, m->n_expert);
            break;
        }
        L->ffn_gate = must_tensor(g, QB("ffn_gate_shexp.weight"), &err);
        if (err) break;
        L->ff_dim = (int)tensor_rows(L->ffn_gate);
        L->ffn_gate = mat_n(g, nm, E, L->ff_dim, &err);
        L->ffn_up   = mat_n(g, QB("ffn_up_shexp.weight"), E, L->ff_dim, &err);
        L->ffn_down = mat_n(g, QB("ffn_down_shexp.weight"), L->ff_dim, E, &err);
        QL->shexp_gate = f32_n(g, QB("ffn_gate_inp_shexp.weight"), E, &err);
        if (L->ff_dim > max_ff) max_ff = L->ff_dim;
#undef QB
    }
    if (err) return -1;
    if (max_q == 0) { fprintf(stderr, "qwen4: no full attention layer\n"); return -1; }

    int max_cols = E;
    for (size_t i = 0; i < g->n_tensors; i++)
        if ((int)g->tensors[i].ne[0] > max_cols) max_cols = (int)g->tensors[i].ne[0];
    matvec_init_scratch(max_cols);

    int nt = omp_get_max_threads();
    Q->hist = (int *)malloc((size_t)n_ctx * sizeof(int));
    if (Q->ple_layer >= 0 && Q->ple_kern > 1)
        Q->ple_st = (float *)calloc((size_t)(Q->ple_kern - 1) * Q->ple_ngram * hcd, sizeof(float));
    Q->res  = (float *)malloc((size_t)hcd * sizeof(float));
    Q->xn   = (float *)malloc((size_t)hcd * sizeof(float));
    Q->gt   = (float *)malloc((size_t)hcd * sizeof(float));
    Q->lo   = (float *)malloc((size_t)(lr + hc) * sizeof(float));
    Q->inj  = (float *)malloc((size_t)hc * sizeof(float));
    Q->mix  = (float *)malloc((size_t)E * sizeof(float));
    Q->blk  = (float *)malloc((size_t)E * sizeof(float));
    Q->proj = (float *)malloc((size_t)(Q->conv_dim + Q->value_dim) * sizeof(float));
    Q->bab  = (float *)malloc((size_t)2 * Q->n_vh * sizeof(float));
    Q->conv = (float *)malloc((size_t)Q->conv_dim * sizeof(float));
    Q->core = (float *)malloc((size_t)Q->value_dim * sizeof(float));
    Q->qfull = (float *)malloc((size_t)2 * max_q * sizeof(float));
    if (has_idx) {
        Q->iq    = (float *)malloc((size_t)Q->idx_nh * Q->idx_dim * sizeof(float));
        Q->isc   = (float *)malloc(((size_t)n_ctx + 1) * sizeof(float));
        Q->isel  = (int *)malloc(((size_t)n_ctx + 1) * sizeof(int));
        Q->cells = (int *)malloc(((size_t)n_ctx + 1) * sizeof(int));
    }
    if (Q->ple_layer >= 0) {
        Q->pemb = (float *)malloc((size_t)E * sizeof(float));
        Q->pkey = (float *)malloc((size_t)hcd * sizeof(float));
        Q->pval = (float *)malloc((size_t)E * sizeof(float));
        Q->pg   = (float *)malloc((size_t)hcd * sizeof(float));
        Q->pn   = (float *)malloc((size_t)hcd * sizeof(float));
    }
    Q->sh_g = (float *)malloc((size_t)max_ff * sizeof(float));
    Q->sh_u = (float *)malloc((size_t)max_ff * sizeof(float));
    Q->sh_o = (float *)malloc((size_t)E * sizeof(float));

    m->seq_ids = (int *)malloc((size_t)n_ctx * sizeof(int));
    m->seq_len = 0;
    m->x        = (float *)malloc((size_t)E * sizeof(float));
    m->q        = (float *)malloc((size_t)max_q * sizeof(float));
    m->k        = (float *)malloc((size_t)max_kv * sizeof(float));
    m->v        = (float *)malloc((size_t)max_kv * sizeof(float));
    m->attn_out = (float *)malloc((size_t)max_q * sizeof(float));
    m->scores   = (float *)malloc((size_t)n_ctx * sizeof(float));
    m->bscores  = (float *)malloc((size_t)nt * n_ctx * sizeof(float));
    m->logits   = (float *)malloc((size_t)m->n_vocab * sizeof(float));
    m->cand     = (cand_t *)malloc((size_t)m->n_vocab * sizeof(cand_t));
    int k = m->n_expert_used;
    m->moe_probs = (float *)malloc((size_t)m->n_expert * sizeof(float));
    m->moe_w     = (float *)malloc((size_t)k * sizeof(float));
    m->moe_sel   = (int *)malloc((size_t)k * sizeof(int));
    m->moe_h     = (float *)malloc((size_t)k * m->ff_exp * sizeof(float));
    m->moe_xq    = (q8_blk_t *)malloc(((size_t)k * (m->ff_exp / 32) + 1) * sizeof(q8_blk_t));
    m->moe_xk    = (q8k_blk_t *)malloc(((size_t)k * (m->ff_exp / 256) + 1) * sizeof(q8k_blk_t));

    // every buffer above must exist (the same check as in model_load): a NULL one would only crash later
    {
        int oom = 0;
        for (int i = 0; i < m->n_layer; i++) {
            q4layer_t *QL = &Q->L[i];
            if (QL->recr) oom |= !QL->conv_st || !QL->ssm_st;
            else oom |= !m->cache_k[i] || !m->cache_v[i] || (QL->idx_q && (!QL->idx_raw || !QL->idx_pool));
        }
        void *need[] = { Q->hist, Q->res, Q->xn, Q->gt, Q->lo, Q->inj, Q->mix, Q->blk, Q->proj, Q->bab, Q->conv,
                         Q->core, Q->qfull, Q->sh_g, Q->sh_u, Q->sh_o, m->seq_ids, m->x, m->q, m->k, m->v,
                         m->attn_out, m->scores, m->bscores, m->logits, m->cand, m->moe_probs, m->moe_w, m->moe_sel,
                         m->moe_h, m->moe_xq, m->moe_xk, g_scratch, g_xq8, g_xq8k, g_bxq8, g_bxq8k };
        for (size_t i = 0; i < sizeof(need) / sizeof(need[0]); i++) oom |= need[i] == NULL;
        for (int i = 0; g_scratch && i < nt; i++) oom |= g_scratch[i] == NULL;
        if (has_idx) oom |= !Q->iq || !Q->isc || !Q->isel || !Q->cells;
        if (Q->ple_layer >= 0)
            oom |= !Q->pemb || !Q->pkey || !Q->pval || !Q->pg || !Q->pn || (Q->ple_kern > 1 && !Q->ple_st);
        if (oom) { fprintf(stderr, "out of memory for ctx=%d - try a smaller ctx\n", n_ctx); return -1; }
    }

    // CPU weights: Q4_K and Q4_0 matrices re-arranged for the 8-row generation kernels
    const char *rpenv = getenv("FASTGGUF_REPACK");
    if (!rpenv || strcmp(rpenv, "0") != 0) {
        double t0 = now_sec();
        uint64_t rbytes = 0;
        int nrp = 0;
        for (int i = 0; i < m->n_layer; i++) {
            layer_t *L = &m->layers[i];
            q4layer_t *QL = &Q->L[i];
            tensor_t *ts[20] = { L->wq, L->wk, L->wv, L->wo, L->ffn_gate, L->ffn_up, L->ffn_down,
                                 QL->qkvz, QL->qkv, QL->z, QL->ssm_out, QL->idx_q, QL->idx_k,
                                 QL->hc_dinj[0], QL->hc_dinj[1], QL->hc_up[0], QL->hc_up[1],
                                 QL->hc_down[0], QL->hc_down[1], QL->ple_value };
            for (int j = 0; j < 20; j++) { uint64_t b = repack_tensor(ts[j], 0); rbytes += b; nrp += b > 0; }
        }
        uint64_t b = repack_tensor(m->output, 0); rbytes += b; nrp += b > 0;
        if (nrp)
            printf("[repack] %d Q4_K / Q4_0 tensors (%.0f MB) arranged for the 8-row kernel in %.1fs\n",
                   nrp, rbytes / 1048576.0, now_sec() - t0);
    }

    int nrec = 0;
    size_t kv_bytes = 0, rs_bytes = 0;
    for (int i = 0; i < m->n_layer; i++) {
        if (Q->L[i].recr) {
            nrec++;
            rs_bytes += ((size_t)(Q->d_conv - 1) * Q->conv_dim + (size_t)Q->n_vh * Q->hk * Q->hk) * sizeof(float);
        } else kv_bytes += 2ULL * n_ctx * m->layers[i].kv_dim * sizeof(float);
    }
    printf("[Config] %s: layers=%d (deltanet=%d, attention=%d), embd=%d, hc=%d, ctx=%d, kv_mem=%.0fMB, state=%.0fMB\n",
           arch, m->n_layer, nrec, m->n_layer - nrec, E, hc, n_ctx, kv_bytes / 1048576.0, rs_bytes / 1048576.0);
    printf("[Model] %d tensors, output head: %s (%s), vocab=%d\n",
           (int)g->n_tensors, m->output->name, type_name(m->output->type), m->n_vocab);
    printf("[MoE] experts=%d, used/token=%d, ff_exp=%d + shared expert - experts read from mmap on demand\n",
           m->n_expert, m->n_expert_used, m->ff_exp);
    if (has_idx)
        printf("[QSA] blocks of %d tokens, top_k=%d tokens (%d blocks) + the current block\n",
               max_ratio, Q->top_k, Q->top_k / max_ratio);
    if (Q->ple_layer >= 0)
        printf("[PLE] layer %d, %d-grams, %d heads x %d, table %s\n", Q->ple_layer, Q->ple_ngram, Q->ple_nh,
               Q->ple_hd, type_name(Q->ple_tab->type));
    if (n_all > m->n_layer) printf("[MTP] %d extra layer(s) not used\n", n_all - m->n_layer);
    return 0;
#undef QK
}

// =========================================================================
// Unloading a model: model_free, then tok_free, then gguf_close. The scratch buffers shared by all
// models (matvec_init_scratch, the GEMM buffers) stay: they only grow and fit any later model
// =========================================================================

// the copies of one matrix outside the mapped file: repacked for the CPU, or on the GPU
static void tensor_drop_copies(tensor_t *t) {
    if (t->rp) { free_weights(t->rp); t->rp = NULL; }
    if (t->gpu) {
        cl.ReleaseMemObject((cl_mem)t->gpu);
        t->gpu = NULL;
        g_gpu.used -= t->nbytes;
        g_gpu.n_offloaded--;
    }
}

static void free_all(void **p, size_t n) {
    for (size_t i = 0; i < n; i++) free(p[i]);
}
#define FREE_ALL(a) free_all((void **)(a), sizeof(a) / sizeof((a)[0]))

static void q4_free(q4_t *Q, int n_layer) {
    for (int i = 0; Q->L && i < n_layer; i++) {
        q4layer_t *l = &Q->L[i];
        void *lb[] = { l->hc_norm[0], l->hc_norm[1], l->conv_w, l->dt_b, l->ssm_a, l->ssm_norm, l->idx_qn, l->idx_kn,
                       l->ple_nk, l->ple_nq, l->ple_nc, l->ple_conv, l->shexp_gate,
                       l->conv_st, l->ssm_st, l->idx_raw, l->idx_pool };
        FREE_ALL(lb);
    }
    if (Q->B) {
        q4batch_t *B = Q->B;
        void *bb[] = { B->res, B->xn, B->lo, B->gt, B->mix, B->inj, B->blk, B->proj, B->bab, B->core,
                       B->qf, B->kk, B->vv, B->iq, B->att, B->pemb, B->pkey, B->pval,
                       B->prob, B->w, B->xe, B->ge, B->he, B->de, B->dsum, B->sel, B->etok,
                       B->sg, B->su, B->so, B->logits, B };
        FREE_ALL(bb);
    }
    void *qb[] = { Q->head_norm, Q->L, Q->hist, Q->ple_st, Q->res, Q->xn, Q->lo, Q->gt, Q->mix, Q->inj, Q->blk,
                   Q->proj, Q->bab, Q->conv, Q->core, Q->qfull, Q->iq, Q->isc, Q->isel, Q->cells,
                   Q->pemb, Q->pkey, Q->pval, Q->pg, Q->pn, Q->sh_g, Q->sh_u, Q->sh_o, Q };
    FREE_ALL(qb);
}

// frees what model_load and the forward passes allocated for m. The tensors belong to the gguf_t,
// except the views that tensor_view_rows made. Works on a partly loaded model too: model_load zeroes
// m first. The gguf_t must still be open
MAYBE_UNUSED static void model_free(model_t *m) {
    if (!m) return;
    if (m->q4) q4_free(m->q4, m->n_layer);
    for (int i = 0; i < MAX_LAYERS; i++) {
        layer_t *L = &m->layers[i];
        tensor_t *ts[] = { L->wq, L->wk, L->wv, L->ffn_gate, L->ffn_up };
        for (size_t j = 0; m->g && j < sizeof(ts) / sizeof(ts[0]); j++) {
            uintptr_t p = (uintptr_t)ts[j], lo = (uintptr_t)m->g->tensors;
            if (!p || (p >= lo && p < lo + m->g->n_tensors * sizeof(tensor_t))) continue;
            tensor_drop_copies(ts[j]);
            free(ts[j]);
        }
        void *lb[] = { L->attn_norm, L->q_norm, L->k_norm, L->attn_post_norm, L->bq, L->bk, L->bv,
                       L->ffn_norm, L->ffn_post_norm, L->ple_post_norm,
                       m->cache_k[i], m->cache_v[i], m->cache_kq[i], m->cache_vq[i] };
        FREE_ALL(lb);
    }
    void *bufs[] = {
        m->output_norm, m->ple_proj_norm, m->rope_freqs, m->dbg_q, m->dbg_o, m->dbg_scores, m->seq_ids,
        m->x, m->cur, m->q, m->k, m->v, m->attn_out, m->ao, m->f, m->gate, m->up, m->ffn_out, m->scores,
        m->ple_in, m->ple_t, m->ple_t2, m->logits,
        m->moe_probs, m->moe_w, m->moe_h, m->moe_sel, m->moe_xq, m->moe_xk, m->cand,
        m->bx, m->bcur, m->bq, m->bk, m->bv, m->batt, m->bao, m->bf, m->bgate, m->bup, m->bffn,
        m->bscores, m->ascores, m->blogits,
    };
    FREE_ALL(bufs);
    memset(m, 0, sizeof(*m));
}

// the tokenizer's own memory (its token strings and scores belong to the gguf_t)
MAYBE_UNUSED static void tok_free(tok_t *t) {
    free(t->map);
    free(t->merges);
    free(t->ud);
    memset(t, 0, sizeof(*t));
}

// closes a file that gguf_open opened successfully: repacked weights, GPU copies, metadata, mapping
MAYBE_UNUSED static void gguf_close(gguf_t *g) {
    for (size_t i = 0; g->tensors && i < g->n_tensors; i++) tensor_drop_copies(&g->tensors[i]);
    for (size_t i = 0; g->kvs && i < g->n_kvs; i++) {
        kv_t *kv = &g->kvs[i];
        free(kv->str);
        free(kv->iarr);
        free(kv->larr);
        free(kv->farr);
        if (kv->sarr) {
            for (size_t j = 0; j < kv->sarr_n; j++) free(kv->sarr[j]);
            free(kv->sarr);
        }
    }
    free(g->kvs);
    free(g->tensors);
    mmap_close(&g->map);
    memset(g, 0, sizeof(*g));
}

// =========================================================================
// Forward pass — matches llama.cpp gemma4.cpp and the working Go version
// =========================================================================

// attention of one token: items i0..i1, each up to R query heads of one key/value head
typedef struct {
    model_t *m; const float *ck, *cv;
    int start, pos, kv_dim, cache_cap, hd, G, R, ng, par;
    float qk_scale;
} att_loop_t;
static void att_loop(void *ctx, int64_t i0, int64_t i1) {
    const att_loop_t *c = (const att_loop_t *)ctx;
    model_t *m = c->m;
    int hd = c->hd;
    float *scores = m->ascores + (size_t)(c->par ? fg_thread_num() : 0) * 4 * m->ald;
    for (int it = (int)i0; it < (int)i1; it++) {
        int kvh = it / c->ng, g0 = (it % c->ng) * c->R, nr = c->G - g0 < c->R ? c->G - g0 : c->R;
        const float *qr[4]; float *orow[4]; int st[4], en[4];
        for (int r = 0; r < nr; r++) {
            int h = kvh * c->G + g0 + r;
            qr[r] = m->q + h * hd; orow[r] = m->attn_out + h * hd; st[r] = c->start; en[r] = c->pos;
        }
        attn_rows(nr, qr, orow, st, en, c->ck, c->cv, c->kv_dim, kvh * hd, c->cache_cap, hd, c->qk_scale,
                  scores, m->ald);
    }
}

// -------------------------------------------------------------------------
// A layer kept on the GPU after attention. Attention itself (RoPE, KV cache, softmax) stays on the
// CPU; the rest of the layer — output projection, post-norm, residual, FFN norm, gate/up/act/down,
// post-norm, residual — then the next layer's attention norm and Q/K/V (or, after the last layer,
// the output norm and the logits) are queued together and the CPU waits once per layer instead of
// three times. x stays on the GPU between layers.
// -------------------------------------------------------------------------
enum { GC_X, GC_ATT, GC_AO, GC_F, GC_GATE, GC_UP, GC_DOWN, GC_CUR, GC_Q, GC_K, GC_V, GC_LOG };

static int gpu_cbuf(int i, int64_t floats) {
    return gpu_grow_buf(&g_gpu.c[i], &g_gpu.ccap[i], (size_t)floats * 4, CL_MEM_READ_WRITE);
}

static int gpu_tail_ok(const model_t *m, const layer_t *L) {
    int E = m->n_embd;
    return g_gpu.state == 1 && !g_gpu.paused && m->n_ple == 0 && !L->ffn_gate_inp && L->out_scale == 1.0f &&
           L->ffn_norm && L->wo && L->ffn_gate && L->ffn_up && L->ffn_down &&
           on_gpu(L->wo) && on_gpu(L->ffn_gate) && on_gpu(L->ffn_up) && on_gpu(L->ffn_down) &&
           tensor_rows(L->wo) == E && (int)L->ffn_gate->ne[0] == E && (int)L->ffn_up->ne[0] == E &&
           tensor_rows(L->ffn_gate) == L->ff_dim && tensor_rows(L->ffn_up) == L->ff_dim &&
           (int)L->ffn_down->ne[0] == L->ff_dim && tensor_rows(L->ffn_down) == E;
}

// the next layer's Q/K/V can be computed on the GPU (what forward does with matvec_multi)
static int gpu_qkv_ok(const model_t *m, const layer_t *N, int in) {
    int E = m->n_embd;
    return in < m->n_kv_from_start && N->attn_norm && N->wq && N->wk && N->wv &&
           on_gpu(N->wq) && on_gpu(N->wk) && on_gpu(N->wv) &&
           (int)N->wq->ne[0] == E && (int)N->wk->ne[0] == E && (int)N->wv->ne[0] == E;
}

// 0: not done (m->x is valid, the CPU code runs the layer); 1: done, and *next says what is ready:
// 1 = m->q/k/v of layer il+1, 2 = m->logits, 0 = m->x. *x_gpu: m->x is stale, x is on the GPU.
// -1: GPU error while m->x was stale (the token cannot be finished)
static int gpu_layer_tail(model_t *m, int il, int *x_gpu, int *next) {
    layer_t *L = &m->layers[il];
    int E = m->n_embd;
    *next = 0;
    layer_t *N = il + 1 < m->n_layer ? &m->layers[il + 1] : NULL;
    int qkv = N && gpu_qkv_ok(m, N, il + 1);
    int logits = !N && m->output && m->output_norm && on_gpu(m->output) && (int)m->output->ne[0] == E;
    cl_mem w_ap = NULL, w_fn = NULL, w_fp = NULL, w_next = NULL;
    int ok = gpu_tail_ok(m, L);
    if (ok) {
        w_fn = gpu_const(L->ffn_norm, E);
        w_ap = L->attn_post_norm ? gpu_const(L->attn_post_norm, E) : NULL;
        w_fp = L->ffn_post_norm ? gpu_const(L->ffn_post_norm, E) : NULL;
        ok = w_fn && (!L->attn_post_norm || w_ap) && (!L->ffn_post_norm || w_fp);
        if (qkv) { w_next = gpu_const(N->attn_norm, E); qkv = w_next != NULL; }
        if (logits) { w_next = gpu_const(m->output_norm, E); logits = w_next != NULL; }
    }
    int att = ok ? (int)L->wo->ne[0] : 0, ff = L->ff_dim;
    if (ok)
        ok = gpu_cbuf(GC_X, E) == 0 && gpu_cbuf(GC_ATT, att) == 0 && gpu_cbuf(GC_AO, E) == 0 &&
             gpu_cbuf(GC_F, E) == 0 && gpu_cbuf(GC_GATE, ff) == 0 && gpu_cbuf(GC_UP, ff) == 0 &&
             gpu_cbuf(GC_DOWN, E) == 0 && gpu_cbuf(GC_CUR, E) == 0 &&
             (!qkv || (gpu_cbuf(GC_Q, tensor_rows(N->wq)) == 0 && gpu_cbuf(GC_K, tensor_rows(N->wk)) == 0 &&
                       gpu_cbuf(GC_V, tensor_rows(N->wv)) == 0)) &&
             (!logits || gpu_cbuf(GC_LOG, tensor_rows(m->output)) == 0);
    if (!ok) {
        if (*x_gpu) {   // the CPU code needs x
            if (cl.EnqueueReadBuffer(g_gpu.q, g_gpu.c[GC_X], 1, 0, (size_t)E * 4, m->x, 0, NULL, NULL) != CL_SUCCESS)
                return -1;
            *x_gpu = 0;
        }
        return 0;
    }
    cl_mem *c = g_gpu.c;
    float eps = m->norm_eps;
    int r = 0;
    if (!*x_gpu)
        r |= cl.EnqueueWriteBuffer(g_gpu.q, c[GC_X], 0, 0, (size_t)E * 4, m->x, 0, NULL, NULL) != CL_SUCCESS;
    r |= cl.EnqueueWriteBuffer(g_gpu.q, c[GC_ATT], 0, 0, (size_t)att * 4, m->attn_out, 0, NULL, NULL) != CL_SUCCESS;
    r |= gpu_enqueue_tensor(L->wo, c[GC_ATT], c[GC_AO]);
    if (w_ap) r |= gpu_enqueue_rms(c[GC_AO], w_ap, c[GC_AO], E, eps);
    r |= gpu_enqueue_add(c[GC_AO], c[GC_AO], c[GC_X], E);              // ao = attention + x
    r |= gpu_enqueue_rms(c[GC_AO], w_fn, c[GC_F], E, eps);
    r |= gpu_enqueue_tensor(L->ffn_gate, c[GC_F], c[GC_GATE]);
    r |= gpu_enqueue_tensor(L->ffn_up, c[GC_F], c[GC_UP]);
    r |= gpu_enqueue_act(c[GC_GATE], c[GC_UP], ff, m->act_gelu);
    r |= gpu_enqueue_tensor(L->ffn_down, c[GC_GATE], c[GC_DOWN]);
    if (w_fp) r |= gpu_enqueue_rms(c[GC_DOWN], w_fp, c[GC_DOWN], E, eps);
    r |= gpu_enqueue_add(c[GC_X], c[GC_DOWN], c[GC_AO], E);            // x = ffn + ao
    if (qkv) {
        r |= gpu_enqueue_rms(c[GC_X], w_next, c[GC_CUR], E, eps);
        r |= gpu_enqueue_tensor(N->wq, c[GC_CUR], c[GC_Q]);
        r |= gpu_enqueue_tensor(N->wk, c[GC_CUR], c[GC_K]);
        r |= gpu_enqueue_tensor(N->wv, c[GC_CUR], c[GC_V]);
        r |= cl.EnqueueReadBuffer(g_gpu.q, c[GC_Q], 0, 0, (size_t)tensor_rows(N->wq) * 4, m->q, 0, NULL, NULL) != CL_SUCCESS;
        r |= cl.EnqueueReadBuffer(g_gpu.q, c[GC_K], 0, 0, (size_t)tensor_rows(N->wk) * 4, m->k, 0, NULL, NULL) != CL_SUCCESS;
        r |= cl.EnqueueReadBuffer(g_gpu.q, c[GC_V], 0, 0, (size_t)tensor_rows(N->wv) * 4, m->v, 0, NULL, NULL) != CL_SUCCESS;
        *next = 1;
    } else if (logits) {
        r |= gpu_enqueue_rms(c[GC_X], w_next, c[GC_CUR], E, eps);
        r |= gpu_enqueue_tensor(m->output, c[GC_CUR], c[GC_LOG]);
        r |= cl.EnqueueReadBuffer(g_gpu.q, c[GC_LOG], 0, 0, (size_t)tensor_rows(m->output) * 4, m->logits,
                                  0, NULL, NULL) != CL_SUCCESS;
        *next = 2;
    } else {
        r |= cl.EnqueueReadBuffer(g_gpu.q, c[GC_X], 0, 0, (size_t)E * 4, m->x, 0, NULL, NULL) != CL_SUCCESS;
    }
    r |= cl.Finish(g_gpu.q) != CL_SUCCESS;
    if (r) {
        fprintf(stderr, "[gpu] layer %d failed on the GPU - continuing on the CPU\n", il);
        g_gpu.state = -1;
        *next = 0;
        if (*x_gpu) return -1;   // x was only on the GPU
        return 0;                // m->x is untouched: the CPU code redoes the layer
    }
    *x_gpu = *next != 0;
    return 1;
}

static float *forward(model_t *m, int token, int pos) {
    if (m->q4) return q4_forward(m, token, pos);
    int n_embd = m->n_embd, n_ple = m->n_ple;

    // 1. embedding (× sqrt(n_embd) for Gemma only)
    if (read_embedding(m->tok_embd, token, m->x, n_embd, m->embd_scale) != 0)
        return NULL;

    // 2. per-layer PLE inputs
    if (n_ple > 0) {
        int tot = n_ple * m->n_layer;
        // the token-specific part (stored temporarily in ple_in)
        if (read_embedding(m->ple_tok_embd, token, m->ple_in, tot, sqrtf((float)n_ple)) != 0)
            return NULL;
        // projecting x needs a second buffer — use thread 0's scratch (safe: matvec has not started)
        float *proj = (float *)malloc((size_t)tot * sizeof(float));
        if (matvec(m->ple_model_proj, m->x, proj) != 0) { free(proj); return NULL; }
        float ps = 1.0f / sqrtf((float)n_embd);
        for (int i = 0; i < tot; i++) proj[i] *= ps;
        for (int il = 0; il < m->n_layer; il++)
            rmsnorm_w(proj + il * n_ple, m->ple_proj_norm, n_ple, m->norm_eps);
        float inv2 = 1.0f / sqrtf(2.0f);
        for (int i = 0; i < tot; i++) m->ple_in[i] = (m->ple_in[i] + proj[i]) * inv2;
        free(proj);
    }

    // 3. the layers
    int x_gpu = 0, ready = 0;   // gpu_layer_tail: x only on the GPU; what it prepared (1 q/k/v, 2 logits)
    for (int il = 0; il < m->n_layer; il++) {
        layer_t *L = &m->layers[il];
        int pre = ready == 1;   // this layer's q/k/v already came from the GPU
        ready = 0;
        int swa = m->is_swa[il];
        int hd = L->head_dim;
        int n_rot = swa ? m->n_rot_swa : m->n_rot;
        if (n_rot <= 0 || n_rot > hd) n_rot = hd;
        double base = swa ? m->rope_base_swa : m->rope_base;
        double fscale = swa ? 1.0 : m->rope_scale;
        const float *ff = (!swa && m->rope_freqs && m->rope_freqs_n >= n_rot / 2)
                          ? m->rope_freqs : NULL;

        // attn_norm
        if (!pre) {
            memcpy(m->cur, m->x, n_embd * sizeof(float));
            rmsnorm_w(m->cur, L->attn_norm, n_embd, m->norm_eps);
        }

        // Q → (bias) → per-head norm if present → RoPE (Q, K and V computed together when this layer
        // owns its cache entries)
        int own_kv = il < m->n_kv_from_start, kv_done = 0;
        if (pre) {
            kv_done = 1;
        } else if (own_kv && L->wv) {
            tensor_t *tq[3] = { L->wq, L->wk, L->wv };
            float *oq[3] = { m->q, m->k, m->v };
            if (matvec_multi(3, tq, m->cur, oq) != 0) return NULL;
            kv_done = 1;
        } else if (matvec(L->wq, m->cur, m->q) != 0) return NULL;
        if (L->bq) for (int i = 0; i < L->q_dim; i++) m->q[i] += L->bq[i];
        if (L->q_norm)
            for (int h = 0; h < L->n_head; h++)
                rmsnorm_w(m->q + h * hd, L->q_norm, hd, m->norm_eps);
        apply_rope(m->q, L->q_dim, pos, hd, n_rot, base, fscale, ff, m->rope_neox, m->rope_mscale);

        // K/V for owning layers
        if (own_kv) {
            if (!kv_done && matvec(L->wk, m->cur, m->k) != 0) return NULL;
            if (L->bk) for (int i = 0; i < L->kv_dim; i++) m->k[i] += L->bk[i];
            if (L->wv) {
                if (!kv_done && matvec(L->wv, m->cur, m->v) != 0) return NULL;
                if (L->bv) for (int i = 0; i < L->kv_dim; i++) m->v[i] += L->bv[i];
            } else {
                memcpy(m->v, m->k, L->kv_dim * sizeof(float)); // V = raw K projection
            }
            for (int h = 0; h < L->n_head_kv; h++) {
                if (L->k_norm) rmsnorm_w(m->k + h * hd, L->k_norm, hd, m->norm_eps);
                if (m->v_norm) rmsnorm_plain(m->v + h * hd, hd, m->norm_eps);
            }
            apply_rope(m->k, L->kv_dim, pos, hd, n_rot, base, fscale, ff, m->rope_neox, m->rope_mscale);

            int slot = pos % m->cache_cap[il];
            if (m->kvq == 2) { // debug: the reference cache takes k/v before rotation
                memcpy(m->cache_k[il] + (size_t)slot * L->kv_dim, m->k, L->kv_dim * sizeof(float));
                memcpy(m->cache_v[il] + (size_t)slot * L->kv_dim, m->v, L->kv_dim * sizeof(float));
            }
            if (m->kvq) {
                // TurboQuant: rotate each head slice then quantize it into the cache record
                for (int h = 0; h < L->n_head_kv; h++) {
                    kvq_rotate(m->k + h * hd, hd);
                    kvq_rotate(m->v + h * hd, hd);
                    kvq_quant_slice(m->k + h * hd, hd,
                        m->cache_kq[il] + (size_t)slot * m->kq_stride[il] + h * KVQ_REC(hd, m->kvq_kbits),
                        m->kvq_kbits);
                    kvq_quant_slice(m->v + h * hd, hd,
                        m->cache_vq[il] + (size_t)slot * m->vq_stride[il] + h * KVQ_REC(hd, m->kvq_vbits),
                        m->kvq_vbits);
                }
            } else {
                memcpy(m->cache_k[il] + (size_t)slot * L->kv_dim, m->k, L->kv_dim * sizeof(float));
                memcpy(m->cache_v[il] + (size_t)slot * L->kv_dim, m->v, L->kv_dim * sizeof(float));
            }
        }

        // attention — Gemma 4: scale = 1.0 (q/k normalized), Gemma 3: 1/√qpas, others: 1/sqrt(head_dim)
        float qk_scale = m->attn_scale > 0.0f ? m->attn_scale : 1.0f / sqrtf((float)hd);
        int dl = m->kv_donor[il];
        layer_t *DL = &m->layers[dl];
        int kv_dim = DL->kv_dim;
        int n_head_kv = DL->n_head_kv;
        int cache_cap = m->cache_cap[dl];
        const float *ck = m->cache_k[dl], *cv = m->cache_v[dl];
        const uint8_t *ckq = m->cache_kq[dl], *cvq = m->cache_vq[dl];
        int kqs = m->kq_stride[dl], vqs = m->vq_stride[dl];

        int start = 0;
        if (swa && m->n_swa > 0 && pos + 1 > m->n_swa) start = pos + 1 - m->n_swa;
        // do not exceed the donor cache capacity (safety)
        if (pos + 1 - start > cache_cap) start = pos + 1 - cache_cap;
        int np = pos + 1 - start;

        // TurboQuant: rotate q with the same rotation as the keys — the dot product is preserved (orthogonal rotation)
        if (m->kvq == 2) memcpy(m->dbg_q, m->q, (size_t)L->q_dim * sizeof(float));
        if (m->kvq)
            for (int h = 0; h < L->n_head; h++) kvq_rotate(m->q + h * hd, hd);

        float dbg_serr = 0.0f, dbg_smax = 0.0f; // debug: largest score difference and largest reference value
        if (m->kvq == 2) memset(m->dbg_o, 0, (size_t)L->q_dim * sizeof(float));

        memset(m->attn_out, 0, (size_t)L->q_dim * sizeof(float));
        int G = L->n_head / n_head_kv;
        if (!m->kvq && G * n_head_kv == L->n_head) {
            // the heads of each GQA group together (they read the same keys and values); groups of
            // up to 4, smaller when there would be fewer groups than threads
            int R = 4, nt = omp_get_max_threads();
            while (R > 1 && n_head_kv * ((G + R - 1) / R) < nt) R /= 2;
            int ng = (G + R - 1) / R, par = (long)np * L->n_head >= 2048;
            att_loop_t c = { m, ck, cv, start, pos, kv_dim, cache_cap, hd, G, R, ng, par, qk_scale };
            if (par) FG_PAR_FOR(n_head_kv * ng, 1, (static), att_loop, &c);
            else     att_loop(&c, 0, n_head_kv * ng);
        } else {
            // TurboQuant cache: heads one by one, split over the threads (each has its own scores
            // buffer); the KV debug mode (kvq == 2) shares buffers and stays on one thread
            int par = m->kvq != 2 && (long)np * L->n_head >= 2048;
            #pragma omp parallel for schedule(static) if(par)
            for (int h = 0; h < L->n_head; h++) {
                float *scores = par ? m->bscores + (size_t)fg_thread_num() * m->n_ctx : m->scores;
                int kvh = h * n_head_kv / L->n_head;
                const float *qh = m->q + h * hd;
                int kvo = kvh * hd;
                if (m->kvq) {
                    for (int p = start; p <= pos; p++) {
                        const uint8_t *rk = ckq + (size_t)(p % cache_cap) * kqs
                                          + kvh * KVQ_REC(hd, m->kvq_kbits);
                        scores[p - start] = kvq_dot_k(qh, rk, hd, m->kvq_kbits) * qk_scale;
                    }
                } else {
                    for (int p = start; p <= pos; p++) {
                        const float *pk = ck + (size_t)(p % cache_cap) * kv_dim + kvo;
                        scores[p - start] = dot_f32v(qh, pk, hd) * qk_scale;
                    }
                }
                if (m->kvq == 2) { // reference: the same computation with unrotated q and the f32 cache
                    const float *qf = m->dbg_q + h * hd;
                    for (int p = start; p <= pos; p++) {
                        const float *pk = ck + (size_t)(p % cache_cap) * kv_dim + kvo;
                        float sf = dot_f32v(qf, pk, hd) * qk_scale;
                        m->dbg_scores[p - start] = sf;
                        float d = fabsf(scores[p - start] - sf);
                        if (d > dbg_serr) dbg_serr = d;
                        if (fabsf(sf) > dbg_smax) dbg_smax = fabsf(sf);
                    }
                    softmax_inplace(m->dbg_scores, np);
                    float *od = m->dbg_o + h * hd;
                    for (int p = start; p <= pos; p++) {
                        float w = m->dbg_scores[p - start];
                        if (w == 0.0f) continue;
                        const float *pv = cv + (size_t)(p % cache_cap) * kv_dim + kvo;
                        for (int i = 0; i < hd; i++) od[i] += w * pv[i];
                    }
                }
                softmax_inplace(scores, np);
                float *oh = m->attn_out + h * hd;
                for (int p = start; p <= pos; p++) {
                    float w = scores[p - start];
                    if (w == 0.0f) continue;
                    if (m->kvq) {
                        kvq_axpy_v(oh, w, cvq + (size_t)(p % cache_cap) * vqs
                                        + kvh * KVQ_REC(hd, m->kvq_vbits), hd, m->kvq_vbits);
                    } else {
                        const float *pv = cv + (size_t)(p % cache_cap) * kv_dim + kvo;
                        for (int i = 0; i < hd; i++) oh[i] += w * pv[i];
                    }
                }
            }
        }

        // TurboQuant: the value sum accumulated in rotated space — rotate it back before the output projection
        if (m->kvq)
            for (int h = 0; h < L->n_head; h++) kvq_unrotate(m->attn_out + h * hd, hd);

        if (m->kvq == 2 && (pos < 3 || il < 2)) { // debug: relative output error
            float oe = 0.0f, on = 0.0f;
            for (int i = 0; i < L->q_dim; i++) {
                float d = m->attn_out[i] - m->dbg_o[i];
                oe += d * d;
                on += m->dbg_o[i] * m->dbg_o[i];
            }
            printf("[kvdbg] pos=%d il=%d score_err=%.4f (max=%.3f) out_relerr=%.4f\n",
                   pos, il, dbg_serr, dbg_smax, sqrtf(oe / (on + 1e-9f)));
        }

        // the rest of the layer on the GPU, with one wait
        int gt = gpu_layer_tail(m, il, &x_gpu, &ready);
        if (gt < 0) return NULL;
        if (gt > 0) continue;

        // output projection + post_attention_norm (if present) + residual
        if (matvec(L->wo, m->attn_out, m->ao) != 0) return NULL;
        if (L->attn_post_norm) rmsnorm_w(m->ao, L->attn_post_norm, n_embd, m->norm_eps);
        for (int i = 0; i < n_embd; i++) m->ao[i] += m->x[i];

        // FFN — GELU for Gemma, SiLU for the rest, or MoE experts
        memcpy(m->f, m->ao, n_embd * sizeof(float));
        rmsnorm_w(m->f, L->ffn_norm, n_embd, m->norm_eps);
        if (L->ffn_gate_inp) {
            if (moe_ffn(m, L, m->f, m->ffn_out) != 0) return NULL;
        } else if (fg_gpu_ffn(L->ffn_gate, L->ffn_up, L->ffn_down, m->f, m->ffn_out, m->act_gelu) != 0) {
            tensor_t *tf[2] = { L->ffn_gate, L->ffn_up };
            float *of[2] = { m->gate, m->up };
            if (matvec_multi(2, tf, m->f, of) != 0) return NULL;
            if (m->act_gelu)
                gelu_mul(m->gate, m->up, L->ff_dim);
            else
                silu_mul(m->gate, m->up, L->ff_dim);
            if (matvec(L->ffn_down, m->gate, m->ffn_out) != 0) return NULL;
        }
        if (L->ffn_post_norm) rmsnorm_w(m->ffn_out, L->ffn_post_norm, n_embd, m->norm_eps);
        for (int i = 0; i < n_embd; i++) m->ffn_out[i] += m->ao[i];

        // PLE
        if (n_ple > 0) {
            if (matvec(L->ple_inp_gate, m->ffn_out, m->ple_t) != 0) return NULL;
            const float *pl = m->ple_in + il * n_ple;
            gelu_mul(m->ple_t, pl, n_ple);
            if (matvec(L->ple_proj, m->ple_t, m->ple_t2) != 0) return NULL;
            rmsnorm_w(m->ple_t2, L->ple_post_norm, n_embd, m->norm_eps);
            for (int i = 0; i < n_embd; i++) m->ffn_out[i] += m->ple_t2[i];
        }

        if (L->out_scale != 1.0f)
            for (int i = 0; i < n_embd; i++) m->ffn_out[i] *= L->out_scale;

        memcpy(m->x, m->ffn_out, n_embd * sizeof(float));
    }

    // 4. final norm + LM head (unless the GPU already did both) + softcap
    if (ready != 2) {
        rmsnorm_w(m->x, m->output_norm, n_embd, m->norm_eps);
        if (matvec(m->output, m->x, m->logits) != 0) return NULL;
    }
    if (m->final_softcap > 0.0f) {
        float cp = m->final_softcap;
        for (int i = 0; i < m->n_vocab; i++)
            m->logits[i] = cp * tanhf(m->logits[i] / cp);
    }
    return m->logits;
}

// =========================================================================
// Prompt processing in batches — the same math as forward(), but up to FG_BATCH tokens go through
// each layer together: projections become matrix × matrix (matmul), attention runs in parallel
// over (token, head). Returns the logits of the last token.
// =========================================================================

static int batch_alloc(model_t *m) {
    if (m->bx) return 0;
    int max_q = 1, max_kv = 1, max_ff = 1;
    for (int i = 0; i < m->n_layer; i++) {
        layer_t *L = &m->layers[i];
        if (L->q_dim > max_q) max_q = L->q_dim;
        if (L->kv_dim > max_kv) max_kv = L->kv_dim;
        if (L->ff_dim > max_ff) max_ff = L->ff_dim;
    }
    m->ld_q = max_q; m->ld_kv = max_kv; m->ld_ff = max_ff;
    size_t B = FG_BATCH, E = (size_t)m->n_embd;
    m->bx    = (float *)malloc(B * E * sizeof(float));
    m->bcur  = (float *)malloc(B * E * sizeof(float));
    m->bao   = (float *)malloc(B * E * sizeof(float));
    m->bf    = (float *)malloc(B * E * sizeof(float));
    m->bffn  = (float *)malloc(B * E * sizeof(float));
    m->bq    = (float *)malloc(B * max_q * sizeof(float));
    m->batt  = (float *)malloc(B * max_q * sizeof(float));
    m->bk    = (float *)malloc(B * max_kv * sizeof(float));
    m->bv    = (float *)malloc(B * max_kv * sizeof(float));
    m->bgate = (float *)malloc(B * max_ff * sizeof(float));
    m->bup   = (float *)malloc(B * max_ff * sizeof(float));
    if (!m->bx || !m->bcur || !m->bao || !m->bf || !m->bffn || !m->bq || !m->batt || !m->bk ||
        !m->bv || !m->bgate || !m->bup || !m->bscores || !m->ascores) return -1;
    return 0;
}

// forward_chunk: bias, norm and RoPE of Q, per token
typedef struct {
    model_t *m; layer_t *L; int pos0; int hd; int n_rot; double base; double fscale; const float *ff;
    int LQ;
} chunk_q_loop_t;
static void chunk_q_loop(void *ctx, int64_t i0, int64_t i1) {
    const chunk_q_loop_t *c = (const chunk_q_loop_t *)ctx;
    model_t *m = c->m;
    layer_t *L = c->L;
    int pos0 = c->pos0;
    int hd = c->hd;
    int n_rot = c->n_rot;
    double base = c->base;
    double fscale = c->fscale;
    const float *ff = c->ff;
    int LQ = c->LQ;
    for (int b = (int)i0; b < (int)i1; b++) {
        float *q = m->bq + (size_t)b * LQ;
        if (L->bq) for (int i = 0; i < L->q_dim; i++) q[i] += L->bq[i];
        if (L->q_norm)
            for (int h = 0; h < L->n_head; h++) rmsnorm_w(q + h * hd, L->q_norm, hd, m->norm_eps);
        apply_rope(q, L->q_dim, pos0 + b, hd, n_rot, base, fscale, ff, m->rope_neox, m->rope_mscale);
    }
}

// forward_chunk: the same for K/V, and into the cache
typedef struct {
    model_t *m; layer_t *L; int pos0; int hd; int n_rot; double base; double fscale; const float *ff;
    int LKV; int il;
} chunk_kv_loop_t;
static void chunk_kv_loop(void *ctx, int64_t i0, int64_t i1) {
    const chunk_kv_loop_t *c = (const chunk_kv_loop_t *)ctx;
    model_t *m = c->m;
    layer_t *L = c->L;
    int pos0 = c->pos0;
    int hd = c->hd;
    int n_rot = c->n_rot;
    double base = c->base;
    double fscale = c->fscale;
    const float *ff = c->ff;
    int LKV = c->LKV;
    int il = c->il;
    for (int b = (int)i0; b < (int)i1; b++) {
        float *k = m->bk + (size_t)b * LKV, *v = m->bv + (size_t)b * LKV;
        int pos = pos0 + b;
        if (L->bk) for (int i = 0; i < L->kv_dim; i++) k[i] += L->bk[i];
        if (L->wv) { if (L->bv) for (int i = 0; i < L->kv_dim; i++) v[i] += L->bv[i]; }
        else memcpy(v, k, L->kv_dim * sizeof(float)); // V = raw K projection
        for (int h = 0; h < L->n_head_kv; h++) {
            if (L->k_norm) rmsnorm_w(k + h * hd, L->k_norm, hd, m->norm_eps);
            if (m->v_norm) rmsnorm_plain(v + h * hd, hd, m->norm_eps);
        }
        apply_rope(k, L->kv_dim, pos, hd, n_rot, base, fscale, ff, m->rope_neox, m->rope_mscale);
        int slot = pos % m->cache_cap[il];
        if (m->kvq) {
            for (int h = 0; h < L->n_head_kv; h++) {
                kvq_rotate(k + h * hd, hd);
                kvq_rotate(v + h * hd, hd);
                kvq_quant_slice(k + h * hd, hd,
                    m->cache_kq[il] + (size_t)slot * m->kq_stride[il] + h * KVQ_REC(hd, m->kvq_kbits),
                    m->kvq_kbits);
                kvq_quant_slice(v + h * hd, hd,
                    m->cache_vq[il] + (size_t)slot * m->vq_stride[il] + h * KVQ_REC(hd, m->kvq_vbits),
                    m->kvq_vbits);
            }
        } else {
            memcpy(m->cache_k[il] + (size_t)slot * L->kv_dim, k, L->kv_dim * sizeof(float));
            memcpy(m->cache_v[il] + (size_t)slot * L->kv_dim, v, L->kv_dim * sizeof(float));
        }
    }
}

// forward_chunk: attention, up to 4 (token, head) rows of one key/value head
typedef struct {
    model_t *m; int pos0; int swa; int hd; int LQ; int kv_dim; int cache_cap; const float *ck; const
    float *cv; float qk_scale; int G; int nrows; int ntile;
} chunk_att_loop_t;
static void chunk_att_loop(void *ctx, int64_t i0, int64_t i1) {
    const chunk_att_loop_t *c = (const chunk_att_loop_t *)ctx;
    model_t *m = c->m;
    int pos0 = c->pos0;
    int swa = c->swa;
    int hd = c->hd;
    int LQ = c->LQ;
    int kv_dim = c->kv_dim;
    int cache_cap = c->cache_cap;
    const float *ck = c->ck;
    const float *cv = c->cv;
    float qk_scale = c->qk_scale;
    int G = c->G;
    int nrows = c->nrows;
    int ntile = c->ntile;
    for (int it = (int)i0; it < (int)i1; it++) {
        int kvh = it / ntile, r0 = (it % ntile) * 4, nr = nrows - r0 < 4 ? nrows - r0 : 4;
        const float *qr[4]; float *orow[4]; int st[4], en[4];
        for (int r = 0; r < nr; r++) {
            int b = (r0 + r) / G, h = kvh * G + (r0 + r) % G, pos = pos0 + b, start = 0;
            if (swa && m->n_swa > 0 && pos + 1 > m->n_swa) start = pos + 1 - m->n_swa;
            if (pos + 1 - start > cache_cap) start = pos + 1 - cache_cap;
            qr[r] = m->bq + (size_t)b * LQ + h * hd;
            orow[r] = m->batt + (size_t)b * LQ + h * hd;
            st[r] = start; en[r] = pos;
        }
        attn_rows(nr, qr, orow, st, en, ck, cv, kv_dim, kvh * hd, cache_cap, hd, qk_scale,
                  m->ascores + (size_t)fg_thread_num() * 4 * m->ald, m->ald);
    }
}

// forward_chunk: attention, one (token, head) pair at a time
typedef struct {
    model_t *m; int pos0; int swa; int hd; int LQ; int kv_dim; int cache_cap; const float *ck; const
    float *cv; float qk_scale; const uint8_t *ckq; const uint8_t *cvq; int kqs; int vqs; int n_head; int
    n_head_kv;
} chunk_att1_loop_t;
static void chunk_att1_loop(void *ctx, int64_t i0, int64_t i1) {
    const chunk_att1_loop_t *c = (const chunk_att1_loop_t *)ctx;
    model_t *m = c->m;
    int pos0 = c->pos0;
    int swa = c->swa;
    int hd = c->hd;
    int LQ = c->LQ;
    int kv_dim = c->kv_dim;
    int cache_cap = c->cache_cap;
    const float *ck = c->ck;
    const float *cv = c->cv;
    float qk_scale = c->qk_scale;
    const uint8_t *ckq = c->ckq;
    const uint8_t *cvq = c->cvq;
    int kqs = c->kqs;
    int vqs = c->vqs;
    int n_head = c->n_head;
    int n_head_kv = c->n_head_kv;
    for (int bh = (int)i0; bh < (int)i1; bh++) {
        int b = bh / n_head, h = bh % n_head, pos = pos0 + b;
        float *scores = m->bscores + (size_t)fg_thread_num() * m->n_ctx;
        int start = 0;
        if (swa && m->n_swa > 0 && pos + 1 > m->n_swa) start = pos + 1 - m->n_swa;
        if (pos + 1 - start > cache_cap) start = pos + 1 - cache_cap;
        int np = pos + 1 - start;
        int kvh = h * n_head_kv / n_head, kvo = kvh * hd;
        float *qh = m->bq + (size_t)b * LQ + h * hd;
        float *oh = m->batt + (size_t)b * LQ + h * hd;
        if (m->kvq) {
            kvq_rotate(qh, hd);
            for (int p = start; p <= pos; p++)
                scores[p - start] = kvq_dot_k(qh, ckq + (size_t)(p % cache_cap) * kqs
                                              + kvh * KVQ_REC(hd, m->kvq_kbits), hd, m->kvq_kbits) * qk_scale;
        } else {
            for (int p = start; p <= pos; p++)
                scores[p - start] = dot_f32v(qh, ck + (size_t)(p % cache_cap) * kv_dim + kvo, hd) * qk_scale;
        }
        softmax_inplace(scores, np);
        memset(oh, 0, hd * sizeof(float));
        for (int p = start; p <= pos; p++) {
            float w = scores[p - start];
            if (w == 0.0f) continue;
            if (m->kvq) {
                kvq_axpy_v(oh, w, cvq + (size_t)(p % cache_cap) * vqs
                                + kvh * KVQ_REC(hd, m->kvq_vbits), hd, m->kvq_vbits);
            } else {
                const float *pv = cv + (size_t)(p % cache_cap) * kv_dim + kvo;
                for (int i = 0; i < hd; i++) oh[i] += w * pv[i];
            }
        }
        if (m->kvq) kvq_unrotate(oh, hd);
    }
}

// forward_chunk: the FFN activation, per token
typedef struct {
    model_t *m; int LF; int fd; int gelu;
} chunk_act_loop_t;
static void chunk_act_loop(void *ctx, int64_t i0, int64_t i1) {
    const chunk_act_loop_t *c = (const chunk_act_loop_t *)ctx;
    model_t *m = c->m;
    int LF = c->LF;
    int fd = c->fd;
    int gelu = c->gelu;
    for (int b = (int)i0; b < (int)i1; b++) {
        float *g = m->bgate + (size_t)b * LF, *u = m->bup + (size_t)b * LF;
        if (gelu) gelu_mul(g, u, fd);
        else      silu_mul(g, u, fd);
    }
}

// one batch of nb tokens at positions pos0..pos0+nb-1; logits for the last one when want_logits
static int forward_chunk(model_t *m, const int *toks, int nb, int pos0, int want_logits) {
    int E = m->n_embd, LQ = m->ld_q, LKV = m->ld_kv, LF = m->ld_ff;
    float *X = m->bx;

    for (int b = 0; b < nb; b++)
        if (read_embedding(m->tok_embd, toks[b], X + (size_t)b * E, E, m->embd_scale) != 0) return -1;

    for (int il = 0; il < m->n_layer; il++) {
        layer_t *L = &m->layers[il];
        int swa = m->is_swa[il];
        int hd = L->head_dim;
        int n_rot = swa ? m->n_rot_swa : m->n_rot;
        if (n_rot <= 0 || n_rot > hd) n_rot = hd;
        double base = swa ? m->rope_base_swa : m->rope_base;
        double fscale = swa ? 1.0 : m->rope_scale;
        const float *ff = (!swa && m->rope_freqs && m->rope_freqs_n >= n_rot / 2)
                          ? m->rope_freqs : NULL;

        // attn_norm
        for (int b = 0; b < nb; b++) {
            memcpy(m->bcur + (size_t)b * E, X + (size_t)b * E, E * sizeof(float));
            rmsnorm_w(m->bcur + (size_t)b * E, L->attn_norm, E, m->norm_eps);
        }

        // Q → (bias) → per-head norm → RoPE; Q, K and V in one pass when this layer owns its cache
        int own_kv = il < m->n_kv_from_start;
        if (own_kv) {
            tensor_t *tq[3] = { L->wq, L->wk, L->wv };
            float *oq[3] = { m->bq, m->bk, m->bv };
            int lq[3] = { LQ, LKV, LKV };
            if (matmul_multi(L->wv ? 3 : 2, tq, m->bcur, E, oq, lq, nb) != 0) return -1;
        } else if (matmul(L->wq, m->bcur, E, m->bq, LQ, nb) != 0) return -1;
        {
            chunk_q_loop_t lc = { m, L, pos0, hd, n_rot, base, fscale, ff, LQ };
            FG_PAR_FOR(nb, 1, (static), chunk_q_loop, &lc);
        }

        // K/V for owning layers, written into the cache for every token of the batch
        if (own_kv) {
            {
                chunk_kv_loop_t lc = { m, L, pos0, hd, n_rot, base, fscale, ff, LKV, il };
                FG_PAR_FOR(nb, 1, (static), chunk_kv_loop, &lc);
            }
        }

        // attention: every (token, head) pair is independent; token b sees positions up to pos0+b
        float qk_scale = m->attn_scale > 0.0f ? m->attn_scale : 1.0f / sqrtf((float)hd);
        int dl = m->kv_donor[il];
        layer_t *DL = &m->layers[dl];
        int kv_dim = DL->kv_dim, n_head_kv = DL->n_head_kv, cache_cap = m->cache_cap[dl];
        const float *ck = m->cache_k[dl], *cv = m->cache_v[dl];
        const uint8_t *ckq = m->cache_kq[dl], *cvq = m->cache_vq[dl];
        int kqs = m->kq_stride[dl], vqs = m->vq_stride[dl];
        int n_head = L->n_head, G = n_head / n_head_kv;
        if (!m->kvq && G * n_head_kv == n_head) {
            // rows (token b, head g of the group) of one KV head, 4 at a time
            int nrows = nb * G, ntile = (nrows + 3) / 4;
            {
                chunk_att_loop_t lc = { m, pos0, swa, hd, LQ, kv_dim, cache_cap, ck, cv, qk_scale,
                    G, nrows, ntile };
                FG_PAR_FOR(n_head_kv * ntile, 1, (dynamic, 1), chunk_att_loop, &lc);
            }
        } else {
            {
                chunk_att1_loop_t lc = { m, pos0, swa, hd, LQ, kv_dim, cache_cap, ck, cv, qk_scale,
                    ckq, cvq, kqs, vqs, n_head, n_head_kv };
                FG_PAR_FOR(nb * n_head, 1, (dynamic, 1), chunk_att1_loop, &lc);
            }
        }

        // output projection + post_attention_norm + residual
        if (matmul(L->wo, m->batt, LQ, m->bao, E, nb) != 0) return -1;
        for (int b = 0; b < nb; b++) {
            float *ao = m->bao + (size_t)b * E, *f = m->bf + (size_t)b * E;
            if (L->attn_post_norm) rmsnorm_w(ao, L->attn_post_norm, E, m->norm_eps);
            for (int i = 0; i < E; i++) ao[i] += X[(size_t)b * E + i];
            memcpy(f, ao, E * sizeof(float));
            rmsnorm_w(f, L->ffn_norm, E, m->norm_eps);
        }

        // FFN — GELU for Gemma, SiLU for the rest; MoE experts token by token
        if (L->ffn_gate_inp) {
            for (int b = 0; b < nb; b++)
                if (moe_ffn(m, L, m->bf + (size_t)b * E, m->bffn + (size_t)b * E) != 0) return -1;
        } else {
            tensor_t *tf[2] = { L->ffn_gate, L->ffn_up };
            float *of[2] = { m->bgate, m->bup };
            int lf[2] = { LF, LF };
            if (matmul_multi(2, tf, m->bf, E, of, lf, nb) != 0) return -1;
            int fd = L->ff_dim, gelu = m->act_gelu;
            {
                chunk_act_loop_t lc = { m, LF, fd, gelu };
                FG_PAR_FOR(nb, 1, (static), chunk_act_loop, &lc);
            }
            if (matmul(L->ffn_down, m->bgate, LF, m->bffn, E, nb) != 0) return -1;
        }
        for (int b = 0; b < nb; b++) {
            float *fo = m->bffn + (size_t)b * E, *ao = m->bao + (size_t)b * E;
            if (L->ffn_post_norm) rmsnorm_w(fo, L->ffn_post_norm, E, m->norm_eps);
            for (int i = 0; i < E; i++) fo[i] += ao[i];
            if (L->out_scale != 1.0f) for (int i = 0; i < E; i++) fo[i] *= L->out_scale;
            memcpy(X + (size_t)b * E, fo, E * sizeof(float));
        }
    }

    if (!want_logits) return 0;
    if (want_logits == 2) {
        // every token's logits (speculative decoding checks each drafted token): m->blogits[b]
        if (nb > SPEC_MAX + 1) return -1;
        if (!m->blogits && !(m->blogits = (float *)malloc((size_t)(SPEC_MAX + 1) * m->n_vocab * sizeof(float))))
            return -1;
        for (int b = 0; b < nb; b++) {
            memcpy(m->bcur + (size_t)b * E, X + (size_t)b * E, E * sizeof(float));
            rmsnorm_w(m->bcur + (size_t)b * E, m->output_norm, E, m->norm_eps);
        }
        if (matmul(m->output, m->bcur, E, m->blogits, m->n_vocab, nb) != 0) return -1;
        if (m->final_softcap > 0.0f) {
            float cp = m->final_softcap;
            for (size_t i = 0; i < (size_t)nb * m->n_vocab; i++) m->blogits[i] = cp * tanhf(m->blogits[i] / cp);
        }
        return 0;
    }
    // final norm + LM head + softcap — only the last token's logits are needed
    memcpy(m->x, X + (size_t)(nb - 1) * E, E * sizeof(float));
    rmsnorm_w(m->x, m->output_norm, E, m->norm_eps);
    if (matvec(m->output, m->x, m->logits) != 0) return -1;
    if (m->final_softcap > 0.0f) {
        float cp = m->final_softcap;
        for (int i = 0; i < m->n_vocab; i++) m->logits[i] = cp * tanhf(m->logits[i] / cp);
    }
    return 0;
}

// feed n prompt tokens starting at position pos0; returns the logits after the last one (or NULL).
// Gemma 4 per-layer embeddings and the KV debug mode go token by token through forward(), and so
// does everything when FASTGGUF_BATCH=0 (same results, slower — a safety switch). Qwen 4 has its
// own batched path (q4_forward_chunk).
#define PROMPT_CPU_MIN 8        // with m->prompt_cpu: shorter batches stay on the GPU

static float *forward_batch(model_t *m, const int *tokens, int n, int pos0) {
    if (n <= 0) return NULL;
    const char *be = getenv("FASTGGUF_BATCH");
    int off = be && (strcmp(be, "0") == 0 || strcmp(be, "off") == 0);
    if (m->q4 && n > 1 && !off && q4_batch_alloc(m) == 0) {
        for (int c = 0; c < n; c += Q4_BATCH) {
            int nb = n - c < Q4_BATCH ? n - c : Q4_BATCH;
            if (q4_forward_chunk(m, tokens + c, nb, pos0 + c, c + nb == n) != 0) return NULL;
        }
        return m->logits;
    }
    if (n == 1 || off || m->n_ple > 0 || m->kvq == 2 || m->q4 || batch_alloc(m) != 0) {
        float *lg = NULL;
        for (int i = 0; i < n; i++)
            if (!(lg = forward(m, tokens[i], pos0 + i))) return NULL;
        return lg;
    }
    int paused = g_gpu.paused, rc = 0;
    if (m->prompt_cpu && n >= PROMPT_CPU_MIN) g_gpu.paused = 1;
    for (int c = 0; c < n && rc == 0; c += FG_BATCH) {
        int nb = n - c < FG_BATCH ? n - c : FG_BATCH;
        rc = forward_chunk(m, tokens + c, nb, pos0 + c, c + nb == n);
    }
    g_gpu.paused = paused;
    return rc == 0 ? m->logits : NULL;
}

// =========================================================================
// Speculative decoding with prompt lookup. Generating one token reads every weight once; checking
// several tokens in one batch reads them once too (matmul_rp_small), so each correctly guessed token
// is almost free. The guesses come from the conversation itself: if the last few tokens appeared
// before, the tokens that followed them then are proposed now (code, quotes, lists, edits and
// repeated names hit often). Every proposal is checked by the model with the same sampler, in order,
// and kept only while it equals the token the sampler picks — so the text follows the same
// distribution as without speculation. Batches of up to RP_SMALL tokens use kernels that give
// bit-for-bit the single-token results, so with greedy sampling the text is exactly the same.
// The draft length adapts to the measured cost of a check and to how often drafts are accepted;
// when guessing does not pay, generation goes one token at a time as before.
// FASTGGUF_SPEC=0 turns it off; FASTGGUF_SPEC=N drafts at most N tokens per step (1..SPEC_MAX).
// =========================================================================

#ifndef SPEC_DEFAULT
#define SPEC_DEFAULT 8
#endif
#ifndef SPEC_NGRAM_MAX
#define SPEC_NGRAM_MAX 4
#endif
#ifndef SPEC_NGRAM_MIN
#define SPEC_NGRAM_MIN 2
#endif

// proposes up to maxk tokens following the most recent earlier occurrence of the last N tokens of
// h[0..n-1] (N from SPEC_NGRAM_MAX down to SPEC_NGRAM_MIN), written to h[n..]; returns how many.
// The copy may run into the tokens it is writing, so a repeating pattern continues past the end
static int spec_draft(int *h, int n, int maxk) {
    for (int N = SPEC_NGRAM_MAX; N >= SPEC_NGRAM_MIN; N--) {
        if (n <= N) continue;
        const int *suf = h + n - N;
        for (int i = n - N - 1; i >= 0; i--) {
            if (h[i] != suf[0] || memcmp(h + i, suf, (size_t)N * sizeof(int)) != 0) continue;
            for (int k = 0; k < maxk; k++) h[n + k] = h[i + N + k];   // i + N + k < n + k: already set
            return maxk;
        }
    }
    return 0;
}

// how many tokens to draft per step for this model (0 = speculation off)
static int g_spec = -1;   // chat --spec N; -1: FASTGGUF_SPEC or the default

static int spec_limit(model_t *m) {
    const char *se = getenv("FASTGGUF_SPEC"), *be = getenv("FASTGGUF_BATCH");
    int k = g_spec >= 0 ? g_spec : se ? atoi(se) : SPEC_DEFAULT;
    if (k > SPEC_MAX) k = SPEC_MAX;
    if (k <= 0 || (be && (strcmp(be, "0") == 0 || strcmp(be, "off") == 0))) return 0;
    // the batched path is needed, and it only pays off where small batches are cheap: not on the GPU
    // (one token at a time there) and not for MoE (each token reads its own experts)
    if (m->n_ple > 0 || m->kvq == 2 || m->n_expert > 0 || m->q4 || (g_gpu.state == 1 && m->n_gpu > 0)) return 0;
    if (batch_alloc(m) != 0) return 0;
    return k;
}

typedef struct {
    model_t *m; sampler_t *s; tok_t *tk;
    int *hist;          // hist[p] = token at position p (the caller's array)
    int *pos;           // tokens in the KV cache (the caller's counter)
    float *logits;      // the prompt's logits, for the first token
    int pending;        // the last token handed out, not yet in the cache (-1: none yet)
    int left;           // tokens the caller may still take (< 0: no limit)
    int spec;           // most tokens drafted per step (0: one token at a time)
    int queue[SPEC_MAX + 1], qn, qi;   // tokens decided by the last check, not handed out yet
    int n_steps, n_drafted, n_accepted;
    // draft length control: measured time per batch of n tokens, and how often a draft is accepted
    double tn[SPEC_MAX + 2];          // running average, seconds (0: not measured yet)
    double acc_s, acc_t;              // decayed counts: drafts accepted / drafts that were decided
    int since_plain, since_probe;
} gen_t;

static void gen_init(gen_t *g, model_t *m, sampler_t *s, tok_t *tk, int *hist, int *pos,
                     float *logits, int max_tokens) {
    memset(g, 0, sizeof(*g));
    g->m = m; g->s = s; g->tk = tk; g->hist = hist; g->pos = pos; g->logits = logits;
    g->pending = -1;
    g->left = max_tokens > 0 ? max_tokens : -1;
    g->spec = spec_limit(m);
    g->acc_s = 1.0; g->acc_t = 2.0;   // prior: half of the drafts accepted
}

// cost of checking n tokens in one batch: measured, else estimated from the closest measured
// batch with the cost per extra token it shows (prior: 0.3 of a token)
static double gen_cost(const gen_t *g, int n) {
    if (g->tn[n] > 0) return g->tn[n];
    double t1 = g->tn[1] > 0 ? g->tn[1] : 1.0, beta = 0.3;
    for (int d = 1; d <= SPEC_MAX; d++) {
        int a = n - d, b = n + d;
        if (a > 1 && g->tn[a] > 0) { beta = (g->tn[a] / t1 - 1.0) / (a - 1); break; }
        if (b <= SPEC_MAX + 1 && g->tn[b] > 0) { beta = (g->tn[b] / t1 - 1.0) / (b - 1); break; }
    }
    if (beta < 0.02) beta = 0.02;
    return t1 * (1.0 + beta * (n - 1));
}

// the number of tokens to draft (≤ maxk) with the most expected tokens per second: with acceptance
// rate a, k drafts give 1 + a + … + a^k tokens per check. 0 when one token at a time is faster —
// then every 16th step still tries one draft, so a change (say, the reply starts quoting) is noticed
static int gen_choose(gen_t *g, int maxk) {
    if (maxk <= 0) return 0;
    if (g->tn[1] <= 0 || g->since_plain >= 32) return 0;   // measure the plain step now and then
    double a = g->acc_s / g->acc_t, best = 1.0 / g->tn[1], e = 1.0, ap = 1.0;
    int bk = 0;
    for (int k = 1; k <= maxk; k++) {
        ap *= a; e += ap;
        double r = e / gen_cost(g, k + 1);
        if (r > best * 1.02) { best = r; bk = k; }
    }
    if (bk == 0 && ++g->since_probe >= 16) { g->since_probe = 0; bk = 1; }
    return bk;
}

static void gen_time(gen_t *g, int n, double dt) {
    g->tn[n] = g->tn[n] > 0 ? 0.8 * g->tn[n] + 0.2 * dt : dt;
}

static int gen_take(gen_t *g, int t) {
    if (g->left > 0) g->left--;
    return t;
}

// the next token of the reply (it may be a stop token: the caller stops there), -1 on an error,
// -2 when the context is full. Tokens handed out are in the cache except the last one (pending)
static int gen_next(gen_t *g) {
    model_t *m = g->m;
    if (g->qi < g->qn) return gen_take(g, g->queue[g->qi++]);
    if (g->pending < 0) {
        g->pending = sample_next(g->s, g->tk, g->logits, m->n_vocab, g->hist, *g->pos);
        return gen_take(g, g->pending);
    }
    int pos = *g->pos, p = g->pending;
    if (pos >= m->n_ctx) return -2;
    g->hist[pos] = p;
    // drafts: written into hist right after the pending token (the positions they would take)
    int maxk = g->spec, k = 0;
    if (maxk > m->n_ctx - pos - 1) maxk = m->n_ctx - pos - 1;
    if (g->left >= 0 && maxk > g->left - 1) maxk = g->left - 1;
    if (maxk > 0 && (k = spec_draft(g->hist, pos + 1, maxk)) > 0) k = gen_choose(g, k);
    g->qn = g->qi = 0;
    double t0 = now_sec();
    if (k == 0) {
        float *lg = forward(m, p, pos);
        if (!lg) return -1;
        gen_time(g, 1, now_sec() - t0);
        g->since_plain = 0;
        *g->pos = pos + 1;
        g->pending = sample_next(g->s, g->tk, lg, m->n_vocab, g->hist, pos + 1);
        return gen_take(g, g->pending);
    }
    // the pending token and the drafts in one batch; logits after each of them
    int toks[SPEC_MAX + 1];
    toks[0] = p;
    memcpy(toks + 1, g->hist + pos + 1, (size_t)k * sizeof(int));
    if (forward_chunk(m, toks, k + 1, pos, 2) != 0) return -1;
    gen_time(g, k + 1, now_sec() - t0);
    g->since_plain++;
    int i = 0;
    for (; i <= k; i++) {
        int t = sample_next(g->s, g->tk, m->blogits + (size_t)i * m->n_vocab, m->n_vocab, g->hist, pos + i + 1);
        g->queue[g->qn++] = t;
        if (i == k || t != toks[i + 1] || tok_is_stop(g->tk, t)) break;   // the first token that differs
    }
    g->n_steps++; g->n_drafted += k; g->n_accepted += i;
    // acceptance per decided draft: the first rejected one counts, the ones after it were not decided
    g->acc_s = 0.85 * g->acc_s + i;
    g->acc_t = 0.85 * g->acc_t + i + (i < k);
    *g->pos = pos + 1 + i;            // the pending token + the i accepted drafts are in the cache
    g->pending = g->queue[g->qn - 1];
    return gen_take(g, g->queue[g->qi++]);
}

// after the caller stopped taking tokens: put the last one handed out into the cache too, so the
// conversation can continue from it (not a stop token, which ends the reply)
static int gen_finish(gen_t *g) {
    if (g->qi < g->qn) {              // stopped inside a checked run: drop the tokens not handed out
        *g->pos -= g->qn - 1 - g->qi;
        g->qn = g->qi = 0;
        g->pending = -1;
        return 0;
    }
    int p = g->pending, pos = *g->pos;
    g->pending = -1;
    if (p < 0 || tok_is_stop(g->tk, p) || pos >= g->m->n_ctx) return 0;
    if (!forward(g->m, p, pos)) return -1;
    g->hist[pos] = p;
    *g->pos = pos + 1;
    return 0;
}

// =========================================================================
// --device auto (the default): GPU or CPU, whichever generates faster on this machine.
// Attention runs on the CPU, so the GPU path waits for the card once per layer, and a small GPU or a
// small model can be slower than the CPU — an MX450 is only 10-20% faster than a 4-core laptop CPU at
// generation, and 4-10x slower on prompts (see gpu_prompt_pick). model_load uploads the weights, then times a few tokens both ways and keeps
// the faster; the GPU has to win by a margin (FG_GPU_AUTO_RATIO), because prompts and speculative
// decoding run better on the CPU. --device gpu skips the test and always uses the GPU.
// =========================================================================

#ifndef FG_GPU_AUTO_RATIO
#define FG_GPU_AUTO_RATIO 0.9   // keep the GPU only if a token takes < 90% of the CPU's time
#endif

// the speed test also needs the GPU's weights in RAM. On a PC with much more VRAM than RAM that would
// swap for minutes, and the CPU would lose anyway: test only if they fit in 60% of the RAM
static int gpu_fits_ram(uint64_t gpu_bytes) {
    uint64_t ram = 0;
#ifdef _WIN32
    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) ram = ms.ullTotalPhys;
#elif defined(_SC_PHYS_PAGES)
    long pages = sysconf(_SC_PHYS_PAGES), psize = sysconf(_SC_PAGESIZE);
    if (pages > 0 && psize > 0) ram = (uint64_t)pages * (uint64_t)psize;
#endif
    return ram == 0 || gpu_bytes < ram / 10 * 6;
}

// seconds per generated token: a warm-up token (first use of the kernels and caches), then a few
// timed ones at the next positions — fewer for a large model so the test stays short. -1 on failure
static double time_forward(model_t *m) {
    double t0 = now_sec();
    if (!forward(m, 0, 0)) return -1.0;
    double w = now_sec() - t0;
    int n = w < 0.25 ? 4 : w < 1.0 ? 2 : 1;
    t0 = now_sec();
    for (int i = 1; i <= n; i++)
        if (!forward(m, 0, i)) return -1.0;
    return (now_sec() - t0) / n;
}

// frees the copy of one matrix that the loser of the speed test would have used
static void gpu_auto_free(model_t *m, tensor_t *t, int use_gpu) {
    if (!t || !t->gpu) return;
    if (use_gpu) {
        if (t->rp) { free_weights(t->rp); t->rp = NULL; }
    } else {
        cl.ReleaseMemObject((cl_mem)t->gpu);
        t->gpu = NULL;
        g_gpu.used -= t->nbytes;
        g_gpu.n_offloaded--;
        m->n_gpu--;                 // 0 at the end: speculative decoding is possible again (spec_limit)
    }
}

// Prompts go through the GPU one token at a time, while the CPU reads each weight once for a whole
// batch: a small GPU can win at generation and still lose by far on prompts. The KV cache is in RAM
// either way, so the two can be split. tg: seconds per token on the GPU (<= 0: measured here)
static void gpu_prompt_pick(model_t *m, double tg) {
    enum { N = 32 };
    int toks[N] = { 0 };
    m->prompt_cpu = 0;
    if (g_gpu.state != 1 || m->n_gpu == 0 || m->q4 || m->n_ple > 0 || m->kvq == 2 || m->n_ctx < N) return;
    if (tg <= 0) tg = time_forward(m);
    if (tg <= 0) return;
    m->prompt_cpu = 1;
    double tc = -1;
    for (int i = 0; i < 2; i++) {       // the first pass reads the weights into the caches
        double t0 = now_sec();
        if (!forward_batch(m, toks, N, 0)) { tc = -1; break; }
        tc = (now_sec() - t0) / N;
        if (tc * N > 1.0) break;        // a large model: one pass is enough
    }
    m->prompt_cpu = tc > 0 && tc < tg;
    if (m->prompt_cpu)
        printf("[gpu] prompts are read on the CPU (%.1f ms/token, %.1f on the GPU)\n", tc * 1e3, tg * 1e3);
}

static void gpu_auto_pick(model_t *m) {
    double tg = time_forward(m);
    g_gpu.paused = 1;               // the same tokens with every matrix on the CPU
    double tc = time_forward(m);
    g_gpu.paused = 0;               // (the test tokens are no conversation: seq_len stayed 0)
    int use_gpu = g_gpu.state == 1 && tg > 0 && (tc <= 0 || tg < FG_GPU_AUTO_RATIO * tc);
    printf("[gpu] auto: %.1f ms/token on %s, %.1f ms/token on the CPU -> using the %s\n",
           tg * 1e3, g_gpu.name, tc * 1e3, use_gpu ? "GPU" : "CPU (--device gpu forces the GPU)");
    // the matrices model_load uploaded. Not g->tensors: the Q/K/V and gate/up parts of Phi-3's fused
    // tensors are views of their own (tensor_view_rows) that the file's list does not contain
    for (int i = 0; i < m->n_layer; i++) {
        layer_t *L = &m->layers[i];
        tensor_t *ts[9] = { L->wq, L->wk, L->wv, L->wo, L->ffn_gate, L->ffn_up,
                            L->ffn_down, L->ple_inp_gate, L->ple_proj };
        for (int j = 0; j < 9; j++) gpu_auto_free(m, ts[j], use_gpu);
    }
    gpu_auto_free(m, m->ple_model_proj, use_gpu);
    gpu_auto_free(m, m->output, use_gpu);
    if (use_gpu) gpu_prompt_pick(m, tg);
}

// =========================================================================
// Commands: chat / inspect / dump / selftest
// =========================================================================

static double now_sec(void) {
#ifdef _WIN32
    LARGE_INTEGER f, c;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
#endif
}

// reads a whole line of any length (without \r\n) as UTF-8 into new memory, or NULL at end of input.
// on the Windows console fgets returns the OEM code page, not UTF-8, so non-ASCII text arrives broken — so we read
// UTF-16 directly with ReadConsoleW and convert it. Redirected input (pipe/file) is read as-is.
static char *read_line(void) {
#ifdef _WIN32
    HANDLE h = GetStdHandle(STD_INPUT_HANDLE);
    DWORD mode;
    if (h != INVALID_HANDLE_VALUE && GetConsoleMode(h, &mode)) {
        size_t cap = 1024, n = 0;
        wchar_t *w = (wchar_t *)malloc(cap * sizeof(wchar_t));
        for (;;) {
            if (cap - n < 512) { cap *= 2; w = (wchar_t *)realloc(w, cap * sizeof(wchar_t)); }
            DWORD got = 0;
            if (!ReadConsoleW(h, w + n, 512, &got, NULL) || got == 0) break;
            n += got;
            if (w[n - 1] == L'\n') break;
        }
        if (n == 0 || w[0] == 0x1A) { free(w); return NULL; } // Ctrl+Z = end of input
        while (n && (w[n - 1] == L'\n' || w[n - 1] == L'\r')) n--;
        int len = n ? WideCharToMultiByte(CP_UTF8, 0, w, (int)n, NULL, 0, NULL, NULL) : 0;
        char *s = (char *)malloc((size_t)len + 1);
        if (len) WideCharToMultiByte(CP_UTF8, 0, w, (int)n, s, len, NULL, NULL);
        s[len] = 0;
        free(w);
        return s;
    }
#endif
    size_t cap = 1024, n = 0;
    char *s = (char *)malloc(cap);
    while (fgets(s + n, (int)(cap - n), stdin)) {
        n += strlen(s + n);
        if (n && s[n - 1] == '\n') break;
        if (cap - n < 2) { cap *= 2; s = (char *)realloc(s, cap); }
    }
    if (n == 0) { free(s); return NULL; }
    while (n && (s[n - 1] == '\n' || s[n - 1] == '\r')) n--;
    s[n] = 0;
    // PowerShell starts text piped into a program with a UTF-8 BOM: it would become extra tokens
    if (n >= 3 && (uint8_t)s[0] == 0xEF && (uint8_t)s[1] == 0xBB && (uint8_t)s[2] == 0xBF) memmove(s, s + 3, n - 2);
    return s;
}

#ifdef _WIN32
// CRT argv is ANSI and replaces unrepresentable characters with '?' — build a UTF-8 copy from the original command line
static char **utf8_argv(int *argc) {
    int n = 0;
    wchar_t **wv = CommandLineToArgvW(GetCommandLineW(), &n);
    if (!wv) return NULL;
    char **v = (char **)malloc((size_t)(n + 1) * sizeof(char *));
    for (int i = 0; i < n; i++) {
        int len = WideCharToMultiByte(CP_UTF8, 0, wv[i], -1, NULL, 0, NULL, NULL);
        v[i] = (char *)malloc((size_t)(len > 0 ? len : 1));
        if (len <= 0 || !WideCharToMultiByte(CP_UTF8, 0, wv[i], -1, v[i], len, NULL, NULL)) v[i][0] = 0;
    }
    v[n] = NULL;
    LocalFree(wv);
    *argc = n;
    return v;
}
#endif

// max_tokens <= 0 = unlimited (until a stop token or the context is full)
static int cmd_chat(const char *path, int n_ctx, int max_tokens, sampler_t *smp) {
    gguf_t g;
    if (gguf_open(&g, path) != 0) return 2;
    tok_t tk;
    if (tok_load(&tk, &g) != 0) return 2;
    model_t *m = (model_t *)calloc(1, sizeof(model_t));
    if (model_load(m, &g, n_ctx) != 0) return 2;

    printf("\n=== fastgguf-c | CPU kernels: %s | OpenMP %d threads ===\n", FG_CPU_BUILD, omp_get_max_threads());
    // without --seed take a seed from the clock, and print it so the same reply can be reproduced with --seed
    if (smp->rng == 0) smp->rng = ((uint64_t)time(NULL) * 0x9E3779B97F4A7C15ULL) ^ (uint64_t)(now_sec() * 1e6);
    if (smp->rng == 0) smp->rng = 0x9E3779B97F4A7C15ULL;
    smp->cand = m->cand;
    if (smp->temp <= 0.0f)
        printf("[Sampler] greedy");
    else
        printf("[Sampler] temp=%.2f top_k=%d top_p=%.2f", smp->temp, smp->top_k, smp->top_p);
    printf(" repeat_penalty=%.2f (last %d) max_tokens=%d seed=%llu\n", smp->repeat_penalty,
           smp->repeat_last_n, max_tokens, (unsigned long long)smp->rng);
    if (tk.tmpl_effort)
        printf("[Thinking] reasoning effort %s - /think off|low|high|xhigh changes it\n", tk.effort);
    printf("Type your message, /reset for a new conversation, or /exit to quit\n");

    int pos = 0; // conversation length in the KV cache — persists between messages until /reset
    int *hist = (int *)malloc((size_t)n_ctx * sizeof(int)); // hist[p] = token at position p
    for (;;) {
        printf("\nyou> ");
        fflush(stdout);
        char *line = read_line();
        if (!line) break;
        if (line[0] == 0) { free(line); continue; }
        if (strcmp(line, "/exit") == 0) { free(line); break; }
        if (strcmp(line, "/reset") == 0) {
            free(line);
            pos = 0;
            printf("[new conversation]\n");
            continue;
        }
        if (strncmp(line, "/think", 6) == 0 && (line[6] == 0 || line[6] == ' ')) {
            const char *v = line + 6;
            while (*v == ' ') v++;
            const char *e = think_value(v);
            if (!tk.tmpl_effort) printf("[this model has no reasoning effort setting]\n");
            else if (!e) printf("[reasoning effort is %s - /think off, low, high or xhigh]\n", tk.effort);
            else {
                // the effort is set in the conversation's first turn, so a new one starts
                tk.effort = e;
                pos = 0;
                printf("[reasoning effort %s - new conversation]\n", e);
            }
            free(line);
            continue;
        }

        int n_ids = 0;
        int *ids = encode_turn(&tk, line, pos, &n_ids);
        // the turn + one reply token must fit; otherwise start a new conversation with this message alone —
        // unless it does not fit even alone, in which case reject it and keep the conversation as is
        if (pos > 0 && pos + n_ids >= n_ctx) {
            int n_fresh = 0;
            int *fresh = encode_turn(&tk, line, 0, &n_fresh);
            if (n_fresh < n_ctx) {
                printf("[context full (%d/%d) - starting a new conversation]\n", pos, n_ctx);
                free(ids);
                ids = fresh;
                n_ids = n_fresh;
                pos = 0;
            } else free(fresh);
        }
        free(line);
        if (pos + n_ids >= n_ctx) {
            printf("[message too long: %d tokens, context is %d - run with a larger ctx]\n",
                   n_ids, n_ctx);
            free(ids);
            continue;
        }
        printf("[%d tokens | ctx %d/%d]\n%s> ", n_ids, pos + n_ids, n_ctx, m->arch_name);
        fflush(stdout);

        double t0 = now_sec();
        float *logits = forward_batch(m, ids, n_ids, pos);   // the whole message at once
        if (logits) for (int i = 0; i < n_ids; i++) hist[pos++] = ids[i];
        free(ids);
        // the cache is now in a partial state — it cannot be built upon
        if (!logits) { printf("\n[ERROR in prompt - conversation reset]\n"); pos = 0; continue; }
        double t_prompt = now_sec() - t0;

        double t1 = now_sec();
        int n_gen = 0, err = 0;
        // the reply starts inside <think>: the thoughts come first, then </think> (a control token that prints
        // nothing) and the answer. Mark both, and leave out the blank lines at the start of each
        int thinking = tok_thinks(&tk), lead = thinking;
        if (thinking) printf("[thinking]\n");
        gen_t gen;
        gen_init(&gen, m, smp, &tk, hist, &pos, logits, max_tokens);
        for (;;) {
            if (max_tokens > 0 && n_gen >= max_tokens) break;
            int next = gen_next(&gen);
            if (next == -2) { out_flush_pending(); printf("\n[context full]"); break; }
            if (next < 0) { err = 1; break; }
            if (tok_is_stop(&tk, next)) break;
            n_gen++;
            if (thinking && next == tk.think_end) {
                out_flush_pending();
                printf("\n[answer]\n");
                thinking = 0;
                lead = 1;
            } else if (lead) {
                char tb[512];
                int tn = tok_text(&tk, next, tb, sizeof(tb)), k = 0;
                while (k < tn && (tb[k] == ' ' || tb[k] == '\n' || tb[k] == '\r' || tb[k] == '\t')) k++;
                for (int j = k; j < tn; j++) out_byte((uint8_t)tb[j]);
                if (k < tn) lead = 0;
            } else tok_print(&tk, next);
            fflush(stdout);
        }
        if (!err && gen_finish(&gen) != 0) err = 1;
        if (err) {
            out_flush_pending();
            printf("\n[ERROR in gen - conversation reset]\n");
            pos = 0;
        }
        out_flush_pending();
        double t_gen = now_sec() - t1;
        printf("\n[prompt: %.1fs (%.2f tok/s) | gen: %d tok @ %.2f tok/s]\n",
               t_prompt, n_ids / (t_prompt > 0 ? t_prompt : 1),
               n_gen, n_gen / (t_gen > 0 ? t_gen : 1));
        if (gen.n_steps > 0)
            printf("[speculative: %d of %d drafted tokens accepted in %d checks]\n",
                   gen.n_accepted, gen.n_drafted, gen.n_steps);
    }
    return 0;
}

static int cmd_inspect(const char *path) {
    gguf_t g;
    if (gguf_open(&g, path) != 0) return 2;
    printf("GGUF v%u | tensors=%zu | meta=%zu | align=%llu\n",
           g.version, g.n_tensors, g.n_kvs, (unsigned long long)g.alignment);
    kv_t *arch_kv = kv_find(&g, "general.architecture");
    if (arch_kv && arch_kv->kind == KV_STR) {
        const char *arch = arch_kv->str;
        char key[160];
        printf("arch: %s\n", arch);
        int n_exp = (int)kv_num(&g, K("expert_count"), 0);
        if (n_exp > 0) {
            // what is read per token: all dense weights + only used/count of the experts
            uint64_t exp_b = 0, all_b = 0;
            for (size_t i = 0; i < g.n_tensors; i++) {
                all_b += g.tensors[i].nbytes;
                if (strstr(g.tensors[i].name, "_exps.")) exp_b += g.tensors[i].nbytes;
            }
            int n_used = (int)kv_num(&g, K("expert_used_count"), 0);
            printf("MoE: experts=%d, used/token=%d, ff_exp=%d\n", n_exp, n_used,
                   (int)kv_num(&g, K("expert_feed_forward_length"), 0));
            printf("     dense weights %.2f GB (always read) + experts %.2f GB"
                   " (~%.2f GB read per token)\n",
                   (all_b - exp_b) / 1e9, exp_b / 1e9, exp_b / 1e9 * n_used / n_exp);
        }
    }
    int counts[64] = {0};
    for (size_t i = 0; i < g.n_tensors; i++)
        if (g.tensors[i].type < 64) counts[g.tensors[i].type]++;
    printf("\ntensor types:\n");
    for (int t = 0; t < 64; t++)
        if (counts[t]) printf("  %-6s %d\n", type_name((uint32_t)t), counts[t]);
    printf("\nfirst tensors:\n");
    for (size_t i = 0; i < g.n_tensors && i < 15; i++) {
        tensor_t *t = &g.tensors[i];
        printf("  %-44s %-5s [", t->name, type_name(t->type));
        for (int j = 0; j < t->n_dims; j++)
            printf("%llu%s", (unsigned long long)t->ne[j], j + 1 < t->n_dims ? "," : "");
        printf("]\n");
    }
    return 0;
}

// the token ids of a text (the arguments from `from` on, or all of stdin), without BOS or template
MAYBE_UNUSED static int cmd_tokenize(const char *path, int argc, char **argv, int from) {
    gguf_t g;
    if (gguf_open_ex(&g, path, 1) != 0) return 2;
    tok_t tk;
    if (tok_load(&tk, &g) != 0) return 2;
    size_t n = 0, cap = 4096;
    char *text = (char *)malloc(cap);
    if (from < argc) {
        for (int i = from; i < argc; i++) {
            size_t l = strlen(argv[i]);
            while (n + l + 2 > cap) { cap *= 2; text = (char *)realloc(text, cap); }
            if (i > from) text[n++] = ' ';
            memcpy(text + n, argv[i], l);
            n += l;
        }
    } else {
#ifdef _WIN32
        _setmode(_fileno(stdin), _O_BINARY); // keep \r\n as it is
#endif
        size_t got;
        while ((got = fread(text + n, 1, cap - n - 1, stdin)) > 0) {
            n += got;
            if (cap - n < 2) { cap *= 2; text = (char *)realloc(text, cap); }
        }
    }
    text[n] = 0;
    const char *s = text;
    if (n >= 3 && (uint8_t)s[0] == 0xEF && (uint8_t)s[1] == 0xBB && (uint8_t)s[2] == 0xBF) s += 3; // PowerShell's BOM
    double t0 = now_sec();
    int k = 0;
    int *ids = tok_encode(&tk, s, 0, &k);
    double ms = (now_sec() - t0) * 1e3;
    printf("%d tokens from %zu bytes in %.2f ms\n", k, strlen(s), ms);
    for (int i = 0; i < k; i++) printf(i ? " %d" : "%d", ids[i]);
    printf("\n");
    free(ids);
    free(text);
    tok_free(&tk);
    gguf_close(&g);
    return 0;
}

static int cmd_dump(const char *path) {
    gguf_t g;
    if (gguf_open(&g, path) != 0) return 2;
    for (size_t i = 0; i < g.n_kvs; i++) {
        kv_t *kv = &g.kvs[i];
        switch (kv->kind) {
        case KV_STR:     printf("%s = %s\n", kv->key, kv->str); break;
        case KV_NUM:     printf("%s = %g\n", kv->key, kv->num); break;
        case KV_INT_ARR: printf("%s = [%zu ints]\n", kv->key, kv->iarr_n); break;
        case KV_STR_ARR: printf("%s = [%zu strings]\n", kv->key, kv->sarr_n); break;
        case KV_FLT_ARR: printf("%s = [%zu floats]\n", kv->key, kv->farr_n); break;
        }
    }
    return 0;
}

// K-quant kernel against an independent float reference: dequantized row · dequantized quantized x
// the error is measured relative to Σ|term|, not the sum, because the min term can cancel most of the value
static int test_kquant(const char *name, uint32_t type, int blk_bytes,
                       float (*dot)(const uint8_t *, const q8k_blk_t *, int)) {
    int n = 1024, nb = n / 256;
    uint8_t *row = (uint8_t *)malloc((size_t)nb * blk_bytes);
    for (int i = 0; i < nb * blk_bytes; i++) row[i] = (uint8_t)(rand() & 0xFF);
    for (int b = 0; b < nb; b++) {
        uint8_t *p = row + b * blk_bytes;
        uint16_t d = (uint16_t)(0x2C00 + (rand() & 0x3FF));    // ~0.06..0.12
        uint16_t dmin = (uint16_t)(0x2400 + (rand() & 0x3FF)); // ~0.016..0.03
        if (type == T_Q6_K) memcpy(p + 208, &d, 2);
        else { memcpy(p, &d, 2); memcpy(p + 2, &dmin, 2); }
    }
    float *x = (float *)malloc(n * sizeof(float));
    for (int i = 0; i < n; i++) x[i] = (float)(rand() % 2000 - 1000) / 500.0f;
    q8k_blk_t *xk = (q8k_blk_t *)malloc((n / 256) * sizeof(q8k_blk_t));
    quantize_q8k(x, xk, n);

    float fast = dot(row, xk, nb);

    float *dq = (float *)malloc(n * sizeof(float));
    dequantize_row(type, row, dq, n);
    double ref = 0.0, mag = 0.0;
    for (int i = 0; i < n; i++) {
        double t = (double)dq[i] * (double)(xk[i / 256].d * (float)xk[i / 256].qs[i % 256]);
        ref += t;
        mag += fabs(t);
    }
    double rel = fabs((double)fast - ref) / (mag + 1e-9);
    printf("%-5s fast=%.6f float_ref=%.6f rel_err=%.2e %s\n", name, fast, ref, rel,
           rel < 1e-4 ? "OK" : "FAIL");
    free(row); free(x); free(xk); free(dq);
    return rel < 1e-4 ? 0 : 1;
}

// sampling matches the probabilities, top-p cuts the tail, greedy/top-k=1 = argmax, the penalty flips the order
static int test_sampler(void) {
    int fails = 0, N = 200000;
    tok_t tk0;
    memset(&tk0, 0, sizeof(tk0)); // no stop tokens
    cand_t cand[1000];
    sampler_t s = { 1.0f, 1.0f, 1.0f, 0, 64, 12345, cand };
    float base[8] = { logf(0.5f), logf(0.3f), logf(0.2f),
                      -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY };
    float lg[8];
    int cnt[8];

    memset(cnt, 0, sizeof(cnt));
    for (int i = 0; i < N; i++) { memcpy(lg, base, sizeof(lg)); cnt[sample_next(&s, &tk0, lg, 8, NULL, 0)]++; }
    float f0 = cnt[0] / (float)N, f1 = cnt[1] / (float)N, f2 = cnt[2] / (float)N;
    int ok = fabsf(f0 - 0.5f) < 0.01f && fabsf(f1 - 0.3f) < 0.01f && fabsf(f2 - 0.2f) < 0.01f
             && cnt[0] + cnt[1] + cnt[2] == N;
    printf("sampler dist   %.3f %.3f %.3f (want .5 .3 .2) %s\n", f0, f1, f2, ok ? "OK" : "FAIL");
    fails += !ok;

    // top_p=0.6: 0.5 < 0.6 so the second is added (0.8) and it stops — the third never appears
    s.top_p = 0.6f;
    memset(cnt, 0, sizeof(cnt));
    for (int i = 0; i < N; i++) { memcpy(lg, base, sizeof(lg)); cnt[sample_next(&s, &tk0, lg, 8, NULL, 0)]++; }
    f0 = cnt[0] / (float)N;
    ok = cnt[2] == 0 && fabsf(f0 - 0.625f) < 0.01f;
    printf("sampler top-p  %.3f %.3f %.3f (want .625 .375 0) %s\n", f0, cnt[1] / (float)N,
           cnt[2] / (float)N, ok ? "OK" : "FAIL");
    fails += !ok;

    // temp=0 and top_k=1 are both always argmax
    float tie[8] = { 0.1f, 2.0f, 1.9f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    s.top_p = 1.0f; s.temp = 0.0f;
    memcpy(lg, tie, sizeof(lg));
    int g0 = sample_next(&s, &tk0, lg, 8, NULL, 0);
    s.temp = 1.0f; s.top_k = 1;
    int g1 = 1;
    for (int i = 0; i < 1000; i++) { memcpy(lg, tie, sizeof(lg)); g1 &= sample_next(&s, &tk0, lg, 8, NULL, 0) == 1; }
    ok = g0 == 1 && g1;
    printf("sampler greedy temp0=%d top_k1=%s %s\n", g0, g1 ? "always 1" : "varies", ok ? "OK" : "FAIL");
    fails += !ok;

    // penalty 1.5 on token 1 (repeated twice in history, applied once): 2.0/1.5 < 1.9 → token 2 wins
    int hist[3] = { 1, 5, 1 };
    s.temp = 0.0f; s.repeat_penalty = 1.5f;
    memcpy(lg, tie, sizeof(lg));
    int pw = sample_next(&s, &tk0, lg, 8, hist, 3);
    ok = pw == 2 && fabsf(lg[1] - 2.0f / 1.5f) < 1e-6f;
    printf("sampler penalty winner=%d logit=%.4f %s\n", pw, lg[1], ok ? "OK" : "FAIL");
    fails += !ok;

    // insertion-based top_k_select = top 10 of the full sort
    float big[1000];
    for (int i = 0; i < 1000; i++) big[i] = (float)(rand() % 100000) / 7.0f;
    cand_t ten[10];
    top_k_select(big, 1000, 10, ten);
    top_k_select(big, 1000, 0, cand);
    ok = 1;
    for (int i = 0; i < 10; i++) ok &= ten[i].v == cand[i].v;
    printf("top-k select   10 of 1000 %s\n", ok ? "OK" : "FAIL");
    fails += !ok;
    return fails;
}

// Self-test: compare the AVX2 kernel against the scalar path and against dequantization
// the text encoder on a small hand-made vocab: pre-tokenizer rules, merge order, SentencePiece scores, characters
static int test_tokenizer(void) {
    int fails = 0;
    // pre-tokenizer: the pieces of one text, separated by '|'
    static const struct { int pre; const char *text, *want; } sp[] = {
        { PRE_GPT2,   "I've 123  a'S!\n\nb", "I|'ve| 123| | a|'|S|!|\n|\n|b" },
        { PRE_LLAMA3, "I'VE 12345  a!\n\nb", "I|'VE| |123|45| | a|!\n\n|b" },
        { PRE_QWEN2,  "I'VE 123  a!\n\nb",   "I|'VE| |1|2|3| | a|!\n\n|b" },
        // a word with Arabic vowel signs (U+0643 U+064E U+062A): marks split it unless the rules keep them
        { PRE_QWEN2,  "\xD9\x83\xD9\x8E\xD8\xAA", "\xD9\x83|\xD9\x8E\xD8\xAA" },
        { PRE_QWEN35, "\xD9\x83\xD9\x8E\xD8\xAA", "\xD9\x83\xD9\x8E\xD8\xAA" },
        { PRE_GPT4O,  "getURLName I'll 1234 x/\n", "get|URLName| I'll| |123|4| x|/\n" },
    };
    int ok = 1;
    for (size_t k = 0; k < sizeof(sp) / sizeof(sp[0]); k++) {
        unsigned cp[64];
        uint8_t cl[64];
        int off[65], ends[64], n = (int)strlen(sp[k].text), nc = 0, o = 0;
        char got[160];
        for (int i = 0; i < n; nc++) {
            off[nc] = i;
            i += utf8_next(sp[k].text + i, n - i, &cp[nc]);
            cl[nc] = (uint8_t)uc_class(sp[k].pre, cp[nc]);
        }
        off[nc] = n;
        int ne = pretok_split(sp[k].pre, cp, cl, nc, ends);
        for (int e = 0, st = 0; e < ne; st = ends[e++])
            o += snprintf(got + o, sizeof(got) - (size_t)o, "%s%.*s", e ? "|" : "", off[ends[e]] - off[st], sp[k].text + off[st]);
        if (strcmp(got, sp[k].want) != 0) ok = 0;
    }
    printf("tokenizer pre-tokenizer rules %s\n", ok ? "OK" : "FAIL");
    fails += !ok;

    // "trailing" = tr|ailing by the merges, trail|ing by longest match; "tr" also wins by score
    static char *toks[] = { "t", "r", "a", "i", "l", "n", "g", "tr", "ai", "ail", "in", "ing", "ailing", "trail", "<s>" };
    static char *mg[] = { "i n", "in g", "a i", "ai l", "t r", "ail ing", "tr ail", "x y", "bad" };
    static float sc[] = { -9, -9, -9, -9, -9, -9, -9, -1, -4, -3, -2, -1.5f, -2.5f, -5, 0 };
    static int ty[] = { 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, TOKEN_TYPE_CONTROL };
    enum { NT = sizeof(toks) / sizeof(toks[0]) };
    kv_t mk;
    memset(&mk, 0, sizeof(mk));
    mk.kind = KV_STR_ARR; mk.sarr = mg; mk.sarr_n = sizeof(mg) / sizeof(mg[0]);
    tok_t t;
    for (int mode = TOK_GREEDY; mode <= TOK_SPM; mode++) {
        uint32_t map[64] = { 0 };
        memset(&t, 0, sizeof(t));
        t.tokens = toks; t.n_tokens = NT; t.map = map; t.map_cap = 64;
        for (int i = 0; i < NT; i++) tok_map_put(&t, i);
        t.mode = mode; t.pre = PRE_QWEN2; t.ttype = ty; t.ttype_n = NT; t.scores = sc; t.bos_id = -1;
        for (int b = 0; b < 256; b++) {
            char c = (char)b;
            t.byte_id[b] = tok_lookup(&t, &c, 1);
            t.byte_tok[b] = -1;
        }
        if (tok_build_merges(&t, &mk) != 0) return fails + 1;
        int n = 0, *ids = tok_encode(&t, "trailing<s>", 0, &n);
        // typed text never becomes the control token <s> ('<', 's' and '>' have no token here)
        ok = n == 2 && (mode == TOK_GREEDY ? ids[0] == 13 && ids[1] == 11 : ids[0] == 7 && ids[1] == 12);
        static const char *names[] = { "greedy", "BPE merges", "BPE over characters", "SentencePiece" };
        printf("tokenizer %s: %d tokens %s\n", names[mode], n, ok ? "OK" : "FAIL");
        fails += !ok;
        free(ids);
        free(t.merges);
    }

    // Gemma 4: the reply opens with an empty thought channel only when the file's template writes one
    static char *gt[] = { "<|turn>", "<turn|>", "<|channel>", "<channel|>", "model", "user", "thought", "\n", "hi" };
    static int gy[] = { TOKEN_TYPE_CONTROL, TOKEN_TYPE_CONTROL, TOKEN_TYPE_CONTROL, TOKEN_TYPE_CONTROL, 1, 1, 1, 1, 1 };
    static const int want[] = { 0, 5, 7, 8, 1, 7, 0, 4, 7, 2, 6, 7, 3 };
    uint32_t gmap[32] = { 0 };
    memset(&t, 0, sizeof(t));
    t.tokens = gt; t.n_tokens = t.ttype_n = sizeof(gt) / sizeof(gt[0]); t.ttype = gy; t.map = gmap; t.map_cap = 32;
    for (int i = 0; i < t.n_tokens; i++) tok_map_put(&t, i);
    for (int b = 0; b < 256; b++) t.byte_tok[b] = -1;
    t.bos_id = -1;
    t.tmpl = TMPL_GEMMA4;
    static const char *tpl[] = { "{{- '<|turn>model\\n' -}}", "{{- '<|turn>model\\n' -}}{{- '<|channel>thought\\n<channel|>' -}}" };
    ok = 1;
    for (int k = 0; k < 2; k++) {
        t.tmpl_nothink = tmpl_empty_thought(tpl[k]);
        int n = 0, *ids = encode_turn(&t, "hi", 0, &n);
        if (n != (k ? 13 : 9) || memcmp(ids, want, (size_t)n * sizeof(int)) != 0) ok = 0;
        free(ids);
    }
    printf("tokenizer Gemma 4 reply start %s\n", ok ? "OK" : "FAIL");
    fails += !ok;

    // Qwen 4: the effort turn and an empty <think></think> in every reply, old ones included; other ChatML as before.
    // With an effort other than off: that effort, earlier thoughts kept, and the reply left open after <think>
    static char *qt[] = { "<|im_start|>", "<|im_end|>", "<think>", "</think>", "system", "user", "assistant", "\n",
                          "Reasoning\xE2\x96\x81" "effort\xE2\x96\x81is\xE2\x96\x81set\xE2\x96\x81to\xE2\x96\x81off.", "hi", "yo",   // the space of SentencePiece vocabs
                          "Reasoning\xE2\x96\x81" "effort\xE2\x96\x81is\xE2\x96\x81set\xE2\x96\x81to\xE2\x96\x81high.", "hmm" };
    static int qy[] = { TOKEN_TYPE_CONTROL, TOKEN_TYPE_CONTROL, TOKEN_TYPE_CONTROL, TOKEN_TYPE_CONTROL, 1, 1, 1, 1, 1, 1, 1, 1, 1 };
    static const int q_high[] = { 0, 4, 7, 11, 1, 7,  0, 5, 7, 9, 1, 7,  0, 6, 7, 2, 12, 3, 10, 1, 7,  0, 5, 7, 9, 1, 7,  0, 6, 7, 2 };
    static const int q_high_next[] = { 1, 7, 0, 5, 7, 9, 1, 7, 0, 6, 7, 2 };
    static const int q_new[] = { 0, 4, 7, 8, 1, 7,  0, 5, 7, 9, 1, 7,  0, 6, 7, 2, 3, 10, 1, 7,  0, 5, 7, 9, 1, 7,  0, 6, 7, 2, 3 };
    static const int q_old[] = { 0, 5, 7, 9, 1, 7,  0, 6, 7, 10, 1, 7,  0, 5, 7, 9, 1, 7,  0, 6, 7 };
    static const int q_next[] = { 1, 7, 0, 5, 7, 9, 1, 7, 0, 6, 7, 2, 3 };   // console mode, a later turn
    static const char *qpl[] = { "{{- '<|im_start|>assistant\n' -}}{{- '<think>\n\n</think>\n\n' -}}",
                                 "{{- 'Reasoning effort is set to ' + effort + '.' -}}{{- '<think>' -}}{{- '</think>' -}}" };
    memset(gmap, 0, sizeof(gmap));
    memset(&t, 0, sizeof(t));
    t.tokens = qt; t.n_tokens = t.ttype_n = sizeof(qt) / sizeof(qt[0]); t.ttype = qy; t.map = gmap; t.map_cap = 32;
    for (int i = 0; i < t.n_tokens; i++) tok_map_put(&t, i);
    for (int b = 0; b < 256; b++) t.byte_tok[b] = -1;
    t.bos_id = -1;
    t.tmpl = TMPL_CHATML;
    msg_t conv[3];
    for (int i = 0; i < 3; i++) {
        snprintf(conv[i].role, sizeof(conv[i].role), "%s", i == 1 ? "assistant" : "user");
        conv[i].content = i == 1 ? "yo" : "hi";
        conv[i].reasoning = NULL;
    }
    ok = 1;
    t.effort = "off";
    t.think_end = 3;
    for (int k = 0; k < 2; k++) {
        t.tmpl_effort = tmpl_qwen4(qpl[k]);
        int n = 0, *ids = encode_chat(&t, conv, 3, 0, 0, &n);
        const int *w = k ? q_new : q_old;
        if (n != (int)(k ? sizeof(q_new) : sizeof(q_old)) / (int)sizeof(int) || memcmp(ids, w, (size_t)n * sizeof(int)) != 0) ok = 0;
        free(ids);
    }
    int qn = 0, *qi = encode_turn(&t, "hi", 5, &qn);
    if (qn != (int)(sizeof(q_next) / sizeof(int)) || memcmp(qi, q_next, sizeof(q_next)) != 0) ok = 0;
    free(qi);
    t.effort = "high";
    conv[1].reasoning = "hmm";
    qi = encode_chat(&t, conv, 3, 0, 0, &qn);
    if (qn != (int)(sizeof(q_high) / sizeof(int)) || memcmp(qi, q_high, sizeof(q_high)) != 0) ok = 0;
    free(qi);
    qi = encode_turn(&t, "hi", 5, &qn);
    if (qn != (int)(sizeof(q_high_next) / sizeof(int)) || memcmp(qi, q_high_next, sizeof(q_high_next)) != 0) ok = 0;
    free(qi);
    printf("tokenizer Qwen 4 reply start %s\n", ok ? "OK" : "FAIL");
    fails += !ok;
    return fails;
}

// with a model (`fastgguf selftest model.gguf`), a few fixed texts must give the token ids llama.cpp
// gives (taken from bitnet.cpp's llama-completion --verbose-prompt for Llama 3.2 and Qwen2.5)
static void tt_report(const char *name, int ok, const char *detail, int *fails) {
    printf("%-28s %s %s\n", name, detail, ok ? "OK" : "FAIL");
    if (!ok) (*fails)++;
}

static const char *toktest_texts[5] = {
    "Transistors aren't magic: they're switches. I'M sure we'll see 3 of them\xe2\x80\x94maybe more! \"Don't\" panic, it's FINE'S end.", // prose
    "fn main() {\n    let x = vec![1, 2, 3]; // <tool_call> here\n\tif x.len() >= 2 && y != \"a\\n\" { return Ok(()); }\n    x.iter().map(|v| v * 2).sum::<i32>()\n}", // code
    "In 2024, 1234567 people paid $3.14 (or 12,345.678\xe2\x82\xac) each; call 555-0199 at 10:30pm. 0.5% of 1e-9 is 3x less than v2.0.1", // numbers
    "Caf\xc3\xa9 na\xc3\xafve \xe2\x80\x94 \xe2\x80\x9cquotes\xe2\x80\x9d \xe2\x80\xa6 \xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e\xe3\x81\xae\xe3\x83\x86\xe3\x82\xad\xe3\x82\xb9\xe3\x83\x88, \xe4\xb8\xad\xe6\x96\x87, \xed\x95\x9c\xea\xb5\xad\xec\x96\xb4, \xd0\x9f\xd1\x80\xd0\xb8\xd0\xb2\xd0\xb5\xd1\x82 \xd0\xbc\xd0\xb8\xd1\x80! \xd9\x85\xd8\xb1\xd8\xad\xd8\xa8\xd8\xa7 \xf0\x9f\x99\x82\xf0\x9f\x91\x8d\xf0\x9f\x8f\xbd x\xc2\xb2 \xc2\xbd \xd9\xa2\xd9\xa0\xd9\xa2\xd9\xa4 \xc2\xa0nbsp", // unicode
    "a  b   c\t\td\n\n\ne  \n  f   \r\n g     \n\n   end   ", // spaces
};
static const int toktest_llama3_prose[] = {
    3246, 380, 1105, 7784, 956, 11204, 25, 814, 2351, 32267, 13, 358, 28703, 2771, 584, 3358,
    1518, 220, 18, 315, 1124, 2345, 37860, 810, 0, 330, 8161, 956, 1, 22743, 11, 433,
    596, 435, 4069, 13575, 842, 13,
    -1};
static const int toktest_llama3_code[] = {
    8998, 1925, 368, 341, 262, 1095, 865, 284, 7638, 21362, 16, 11, 220, 17, 11, 220,
    18, 5378, 443, 366, 14506, 13735, 29, 1618, 198, 748, 865, 19970, 368, 2669, 220, 17,
    1024, 379, 976, 330, 64, 1734, 1, 314, 471, 7777, 5175, 1237, 457, 262, 865, 20036,
    1020, 2235, 23236, 85, 91, 348, 353, 220, 17, 570, 1264, 28738, 72, 843, 19485, 92,
    -1};
static const int toktest_llama3_numbers[] = {
    644, 220, 2366, 19, 11, 220, 4513, 10961, 22, 1274, 7318, 400, 18, 13, 975, 320,
    269, 220, 717, 11, 12901, 13, 17458, 15406, 8, 1855, 26, 1650, 220, 14148, 12, 18089,
    24, 520, 220, 605, 25, 966, 5298, 13, 220, 15, 13, 20, 4, 315, 220, 16,
    68, 12, 24, 374, 220, 18, 87, 2753, 1109, 348, 17, 13, 15, 13, 16,
    -1};
static const int toktest_llama3_unicode[] = {
    34, 2642, 978, 95980, 588, 2001, 1054, 54382, 863, 4696, 105180, 102158, 16144, 57933, 62903, 71634,
    11, 73958, 17161, 11, 104008, 32179, 11, 80584, 28089, 8341, 115388, 0, 111895, 103645, 28584, 9468,
    239, 235, 9468, 237, 121, 865, 30556, 220, 27154, 220, 110546, 109321, 110546, 124079, 220, 4194,
    5792,
    -1};
static const int toktest_llama3_spaces[] = {
    64, 220, 293, 256, 272, 197, 2765, 1432, 68, 2355, 220, 282, 20959, 342, 75625, 256,
    842, 262,
    -1};
static const int toktest_qwen2_prose[] = {
    3167, 380, 1087, 7629, 944, 10963, 25, 807, 2299, 31167, 13, 358, 27603, 2704, 582, 3278,
    1490, 220, 18, 315, 1105, 2293, 36760, 803, 0, 330, 8002, 944, 1, 21975, 11, 432,
    594, 434, 3981, 13272, 835, 13,
    -1};
static const int toktest_qwen2_code[] = {
    8822, 1887, 368, 341, 262, 1077, 856, 284, 7486, 20703, 16, 11, 220, 17, 11, 220,
    18, 5265, 442, 220, 151657, 1588, 198, 743, 856, 19406, 368, 2604, 220, 17, 1009, 379,
    961, 330, 64, 1699, 1, 314, 470, 7622, 5065, 1215, 456, 262, 856, 19471, 1005, 2186,
    22428, 85, 91, 348, 353, 220, 17, 568, 1242, 27638, 72, 18, 17, 18949, 92,
    -1};
static const int toktest_qwen2_numbers[] = {
    641, 220, 17, 15, 17, 19, 11, 220, 16, 17, 18, 19, 20, 21, 22, 1251,
    7171, 400, 18, 13, 16, 19, 320, 269, 220, 16, 17, 11, 18, 19, 20, 13,
    21, 22, 23, 15056, 8, 1817, 26, 1618, 220, 20, 20, 20, 12, 15, 16, 24,
    24, 518, 220, 16, 15, 25, 18, 15, 5187, 13, 220, 15, 13, 20, 4, 315,
    220, 16, 68, 12, 24, 374, 220, 18, 87, 2686, 1091, 348, 17, 13, 15, 13,
    16,
    -1};
static const int toktest_qwen2_unicode[] = {
    34, 2577, 963, 94880, 586, 1959, 1036, 53282, 854, 4593, 75402, 21894, 102819, 15767, 56833, 61803,
    70534, 11, 72858, 16744, 11, 130092, 31079, 11, 79484, 26991, 8178, 137144, 0, 23364, 126860, 124671,
    27484, 144349, 145375, 856, 29456, 220, 26062, 220, 149, 95, 149, 254, 149, 95, 149, 97,
    220, 4102, 5674,
    -1};
static const int toktest_qwen2_spaces[] = {
    64, 220, 293, 256, 272, 197, 2698, 1406, 68, 2303, 220, 282, 20338, 342, 74525, 256,
    835, 262,
    -1};
static const int *const toktest_llama3[5] = { toktest_llama3_prose, toktest_llama3_code, toktest_llama3_numbers, toktest_llama3_unicode, toktest_llama3_spaces };
static const int *const toktest_qwen2[5] = { toktest_qwen2_prose, toktest_qwen2_code, toktest_qwen2_numbers, toktest_qwen2_unicode, toktest_qwen2_spaces };

// fixed texts → llama.cpp's ids, for the vocabularies they were taken from
static void toktest_model(const char *path, int *fails) {
    static const struct {
        const char *name;
        int pre;
        int probe_id[2];
        const char *probe[2]; // tokens that tell the vocabulary apart (GPT-2 characters)
        const int *const *ids;
    } sets[2] = {
        { "Llama 3", PRE_LLAMA3, { 1380, 3246 }, { "\xc4\xa0trans", "Trans" }, toktest_llama3 },
        { "Qwen2", PRE_QWEN2, { 3167, 151657 }, { "Trans", "<tool_call>" }, toktest_qwen2 },
    };
    static const char *labels[5] = { "prose", "code", "numbers", "unicode", "spaces" };
    gguf_t g;
    tok_t tk;
    if (gguf_open_ex(&g, path, 1) != 0) { tt_report("tokenizer", 0, path, fails); return; }
    if (tok_load(&tk, &g) != 0) { tt_report("tokenizer", 0, path, fails); gguf_close(&g); return; }
    int si = -1;
    for (int s = 0; s < 2 && si < 0; s++) {
        if (tk.mode != TOK_BPE || tk.pre != sets[s].pre) continue;
        int ok = 1;
        for (int j = 0; j < 2; j++)
            ok &= sets[s].probe_id[j] < tk.n_tokens && strcmp(tk.tokens[sets[s].probe_id[j]], sets[s].probe[j]) == 0;
        if (ok) si = s;
    }
    if (si < 0) {
        printf("tokenizer %s: no reference ids for this vocabulary\n", path);
    } else {
        for (int i = 0; i < 5; i++) {
            const int *want = sets[si].ids[i];
            int nw = 0;
            while (want[nw] >= 0) nw++;
            int n = 0;
            int *got = tok_encode(&tk, toktest_texts[i], 0, &n);
            int at = 0;
            while (at < n && at < nw && got[at] == want[at]) at++;
            char name[64], d[96];
            snprintf(name, sizeof(name), "tokens %s %s", sets[si].name, labels[i]);
            if (at == n && n == nw) snprintf(d, sizeof(d), "%d tokens = llama.cpp", n);
            else snprintf(d, sizeof(d), "%d tokens, llama.cpp %d; first difference at %d", n, nw, at);
            tt_report(name, at == n && n == nw, d, fails);
            free(got);
        }
        // speed: all the texts 30 times over (~4000 tokens)
        size_t len = 0;
        for (int i = 0; i < 5; i++) len += strlen(toktest_texts[i]) + 1;
        char *big = (char *)malloc(len * 30 + 1), *p = big;
        for (int r = 0; r < 30; r++)
            for (int i = 0; i < 5; i++) { size_t l = strlen(toktest_texts[i]); memcpy(p, toktest_texts[i], l); p += l; *p++ = ' '; }
        *p = 0;
        double t0 = now_sec();
        int n = 0;
        int *ids = tok_encode(&tk, big, 0, &n);
        double ms = (now_sec() - t0) * 1e3;
        char name[64], d[96];
        snprintf(name, sizeof(name), "tokenize speed %s", sets[si].name);
        snprintf(d, sizeof(d), "%d tokens in %.1f ms", n, ms);
        tt_report(name, ms < 200.0, d, fails);
        free(ids);
        free(big);
    }
    tok_free(&tk);
    gguf_close(&g);
}

static int cmd_selftest(int argc, char **argv, int from) {
    printf("kernels: %s\n", FG_CPU_BUILD);
    srand(42);
    int n = 1024, nb = n / 32;
    int fails = 0;

    // --- Q4_0 ---
    {
        uint8_t *row = (uint8_t *)malloc(nb * 18);
        for (int i = 0; i < nb * 18; i++) row[i] = (uint8_t)(rand() & 0xFF);
        // make the fp16 scales sensible (avoid NaN/Inf)
        for (int b = 0; b < nb; b++) {
            uint16_t h = (uint16_t)(0x2C00 + (rand() & 0x3FF)); // ~0.01..0.06
            memcpy(row + b * 18, &h, 2);
        }
        float *x = (float *)malloc(n * sizeof(float));
        for (int i = 0; i < n; i++) x[i] = (float)(rand() % 2000 - 1000) / 500.0f;

        q8_blk_t *xq = (q8_blk_t *)malloc(nb * sizeof(q8_blk_t));
        quantize_q8(x, xq, n);

        float fast = dot_q4_0_q8(row, xq, nb);

        // reference: explicit scalar on the same quantized blocks
        float ref = 0.0f;
        for (int b = 0; b < nb; b++) {
            const uint8_t *p = row + b * 18;
            float d = FP16(rd_u16(p)) * xq[b].d;
            int si = 0;
            for (int j = 0; j < 16; j++) {
                si += ((int)(p[2 + j] & 0x0F) - 8) * xq[b].qs[j];
                si += ((int)(p[2 + j] >> 4)   - 8) * xq[b].qs[j + 16];
            }
            ref += d * (float)si;
        }
        float rel = fabsf(fast - ref) / (fabsf(ref) + 1e-6f);
        printf("Q4_0  avx2=%.6f ref=%.6f rel_err=%.2e %s\n", fast, ref, rel,
               rel < 1e-4 ? "OK" : "FAIL");
        if (rel >= 1e-4) fails++;

        // float reference: dequantize both sides (the row + the quantized x) — must match the integer path
        float *dq = (float *)malloc(n * sizeof(float));
        float *xdq = (float *)malloc(n * sizeof(float));
        dequantize_row(T_Q4_0, row, dq, n);
        for (int b = 0; b < nb; b++)
            for (int j = 0; j < 32; j++) xdq[b * 32 + j] = xq[b].d * (float)xq[b].qs[j];
        float fref = dot_f32v(dq, xdq, n);
        float rel2 = fabsf(fast - fref) / (fabsf(fref) + 1e-3f);
        printf("Q4_0  float_ref=%.6f rel_err=%.2e %s\n", fref, rel2,
               rel2 < 1e-3 ? "OK" : "FAIL");
        if (rel2 >= 1e-3) fails++;
        free(row); free(x); free(xq); free(dq); free(xdq);
    }

    // --- Q8_0 ---
    {
        uint8_t *row = (uint8_t *)malloc(nb * 34);
        for (int i = 0; i < nb * 34; i++) row[i] = (uint8_t)(rand() & 0xFF);
        for (int b = 0; b < nb; b++) {
            uint16_t h = (uint16_t)(0x2C00 + (rand() & 0x3FF));
            memcpy(row + b * 34, &h, 2);
        }
        float *x = (float *)malloc(n * sizeof(float));
        for (int i = 0; i < n; i++) x[i] = (float)(rand() % 2000 - 1000) / 500.0f;
        q8_blk_t *xq = (q8_blk_t *)malloc(nb * sizeof(q8_blk_t));
        quantize_q8(x, xq, n);
        float fast = dot_q8_0_q8(row, xq, nb);
        float ref = 0.0f;
        for (int b = 0; b < nb; b++) {
            const uint8_t *p = row + b * 34;
            float d = FP16(rd_u16(p)) * xq[b].d;
            const int8_t *qs = (const int8_t *)(p + 2);
            int si = 0;
            for (int j = 0; j < 32; j++) si += (int)qs[j] * xq[b].qs[j];
            ref += d * (float)si;
        }
        float rel = fabsf(fast - ref) / (fabsf(ref) + 1e-6f);
        printf("Q8_0  avx2=%.6f ref=%.6f rel_err=%.2e %s\n", fast, ref, rel,
               rel < 1e-4 ? "OK" : "FAIL");
        if (rel >= 1e-4) fails++;
        free(row); free(x); free(xq);
    }

    // --- Q4_1 / Q5_0 / Q5_1: integer kernel against dequantized row · dequantized x ---
    // error relative to Σ|term|, since the min term of Q4_1/Q5_1 can cancel most of the sum
    {
        static const struct { uint32_t type; const char *name; int bytes, n_scales; } qt[3] = {
            { T_Q4_1, "Q4_1", 20, 2 }, { T_Q5_0, "Q5_0", 22, 1 }, { T_Q5_1, "Q5_1", 24, 2 },
        };
        float *x = (float *)malloc(n * sizeof(float));
        for (int i = 0; i < n; i++) x[i] = (float)(rand() % 2000 - 1000) / 500.0f;
        q8_blk_t *xq = (q8_blk_t *)malloc(nb * sizeof(q8_blk_t));
        quantize_q8(x, xq, n);
        float *xdq = (float *)malloc(n * sizeof(float));
        for (int b = 0; b < nb; b++)
            for (int j = 0; j < 32; j++) xdq[b * 32 + j] = xq[b].d * (float)xq[b].qs[j];
        float *dq = (float *)malloc(n * sizeof(float));
        for (int t = 0; t < 3; t++) {
            int bb = qt[t].bytes;
            uint8_t *row = (uint8_t *)malloc((size_t)nb * bb);
            for (int i = 0; i < nb * bb; i++) row[i] = (uint8_t)(rand() & 0xFF);
            for (int b = 0; b < nb; b++)        // sane fp16 d (and m, which may be negative)
                for (int k = 0; k < qt[t].n_scales; k++) {
                    uint16_t h = (uint16_t)(0x2C00 + (rand() & 0x3FF)) | (k && (rand() & 1) ? 0x8000 : 0);
                    memcpy(row + b * bb + 2 * k, &h, 2);
                }
            float fast = qt[t].type == T_Q4_1 ? dot_q4_1_q8(row, xq, nb)
                       : qt[t].type == T_Q5_0 ? dot_q5_0_q8(row, xq, nb)
                       :                        dot_q5_1_q8(row, xq, nb);
            dequantize_row(qt[t].type, row, dq, n);
            float fref = 0.0f, mag = 0.0f;
            for (int i = 0; i < n; i++) { fref += dq[i] * xdq[i]; mag += fabsf(dq[i] * xdq[i]); }
            float rel = fabsf(fast - fref) / (mag + 1e-6f);
            printf("%s  fast=%.6f float_ref=%.6f rel_err=%.2e %s\n", qt[t].name, fast, fref, rel,
                   rel < 1e-4 ? "OK" : "FAIL");
            if (rel >= 1e-4) fails++;
            free(row);
        }
        free(x); free(xq); free(xdq); free(dq);
    }


    // --- Q2_K / Q3_K / IQ4: integer kernel against full dequantization of both sides ---
    {
        int n2 = 1024, nb2 = n2 / 256;
        float *x = (float *)malloc(n2 * sizeof(float));
        for (int i = 0; i < n2; i++) x[i] = (float)(rand() % 2000 - 1000) / 500.0f;
        q8_blk_t *xq = (q8_blk_t *)malloc((n2 / 32) * sizeof(q8_blk_t));
        quantize_q8(x, xq, n2);
        float *xdq = (float *)malloc(n2 * sizeof(float));
        for (int b = 0; b < n2 / 32; b++)
            for (int j = 0; j < 32; j++) xdq[b * 32 + j] = xq[b].d * (float)xq[b].qs[j];
        float *dq = (float *)malloc(n2 * sizeof(float));

        // Q2_K
        uint8_t *r2 = (uint8_t *)malloc(nb2 * 84);
        for (int i = 0; i < nb2 * 84; i++) r2[i] = (uint8_t)(rand() & 0xFF);
        for (int b = 0; b < nb2; b++) {
            uint16_t h = (uint16_t)(0x2C00 + (rand() & 0x3FF));
            memcpy(r2 + b * 84 + 80, &h, 2);
            h = (uint16_t)(0x2800 + (rand() & 0x3FF));
            memcpy(r2 + b * 84 + 82, &h, 2);
        }
        float fast2 = dot_q2_K_q8(r2, xq, nb2);
        dequantize_row(T_Q2_K, r2, dq, n2);
        float ref2 = dot_f32v(dq, xdq, n2);
        float relq2 = fabsf(fast2 - ref2) / (fabsf(ref2) + 1e-3f);
        printf("Q2_K  fast=%.6f ref=%.6f rel_err=%.2e %s\n", fast2, ref2, relq2,
               relq2 < 1e-3 ? "OK" : "FAIL");
        if (relq2 >= 1e-3) fails++;
        free(r2);

        // Q3_K
        uint8_t *r3 = (uint8_t *)malloc(nb2 * 110);
        for (int i = 0; i < nb2 * 110; i++) r3[i] = (uint8_t)(rand() & 0xFF);
        for (int b = 0; b < nb2; b++) {
            uint16_t h = (uint16_t)(0x2C00 + (rand() & 0x3FF));
            memcpy(r3 + b * 110 + 108, &h, 2);
        }
        float fast3 = dot_q3_K_q8(r3, xq, nb2);
        dequantize_row(T_Q3_K, r3, dq, n2);
        float ref3 = dot_f32v(dq, xdq, n2);
        float relq3 = fabsf(fast3 - ref3) / (fabsf(ref3) + 1e-3f);
        printf("Q3_K  fast=%.6f ref=%.6f rel_err=%.2e %s\n", fast3, ref3, relq3,
               relq3 < 1e-3 ? "OK" : "FAIL");
        if (relq3 >= 1e-3) fails++;
        free(r3);

        // IQ4_NL (32-element blocks — reuse the same x with n2/32 blocks)
        {
            int nbn = n2 / 32;
            uint8_t *rn = (uint8_t *)malloc(nbn * 18);
            for (int i = 0; i < nbn * 18; i++) rn[i] = (uint8_t)(rand() & 0xFF);
            for (int b = 0; b < nbn; b++) {
                uint16_t h = (uint16_t)(0x2C00 + (rand() & 0x3FF));
                memcpy(rn + b * 18, &h, 2);
            }
            float fastn = dot_iq4_nl_q8(rn, xq, nbn);
            dequantize_row(T_IQ4_NL, rn, dq, n2);
            float refn = dot_f32v(dq, xdq, n2);
            float reln = fabsf(fastn - refn) / (fabsf(refn) + 1e-3f);
            printf("IQ4_NL fast=%.6f ref=%.6f rel_err=%.2e %s\n", fastn, refn, reln,
                   reln < 1e-3 ? "OK" : "FAIL");
            if (reln >= 1e-3) fails++;
            free(rn);
        }

        // IQ4_XS
        {
            uint8_t *rx = (uint8_t *)malloc(nb2 * 136);
            for (int i = 0; i < nb2 * 136; i++) rx[i] = (uint8_t)(rand() & 0xFF);
            for (int b = 0; b < nb2; b++) {
                uint16_t h = (uint16_t)(0x2C00 + (rand() & 0x3FF));
                memcpy(rx + b * 136, &h, 2);
            }
            float fastx = dot_iq4_xs_q8(rx, xq, nb2);
            dequantize_row(T_IQ4_XS, rx, dq, n2);
            float refx = dot_f32v(dq, xdq, n2);
            float relx = fabsf(fastx - refx) / (fabsf(refx) + 1e-3f);
            printf("IQ4_XS fast=%.6f ref=%.6f rel_err=%.2e %s\n", fastx, refx, relx,
                   relx < 1e-3 ? "OK" : "FAIL");
            if (relx >= 1e-3) fails++;
            free(rx);
        }
        free(x); free(xq); free(xdq); free(dq);
    }

    // --- Q4_K / Q5_K / Q6_K: independent reference, error relative to Σ|term| ---
    fails += test_kquant("Q4_K", T_Q4_K, 144, dot_q4_K_q8k);
    fails += test_kquant("Q5_K", T_Q5_K, 176, dot_q5_K_q8k);
    fails += test_kquant("Q6_K", T_Q6_K, 210, dot_q6_K_q8k);

    // --- prompt-batch GEMM: matmul() against the single-input kernel on the same quantized
    //     inputs; odd row count and a batch that is not a multiple of 32 exercise every path, and
    //     small batches (speculative decoding) the tiled path with its 2/3/4-input kernels
    static const int gemm_nbt[7] = { 45, 2, 3, 6, 7, 9, RP_SMALL };
    for (int ni = 0; ni < 7; ni++) {
        int cols = 512, rows = 37, nbt = gemm_nbt[ni];
        matvec_init_scratch(cols);
        static const struct { uint32_t type; const char *name; int bytes, blk; } gt[7] = {
            { T_Q4_K, "Q4_K", 144, 256 }, { T_Q6_K, "Q6_K", 210, 256 }, { T_Q4_0, "Q4_0", 18, 32 },
            { T_Q4_1, "Q4_1", 20, 32 }, { T_Q5_0, "Q5_0", 22, 32 }, { T_Q5_1, "Q5_1", 24, 32 },
            { T_Q8_0, "Q8_0", 34, 32 } };
        float *X = (float *)malloc((size_t)nbt * cols * sizeof(float));
        float *Y = (float *)malloc((size_t)nbt * rows * sizeof(float));
        for (int i = 0; i < nbt * cols; i++) X[i] = (float)(rand() % 2000 - 1000) / 500.0f;
        for (int k = 0; k < 7; k++) {
            int nblk = cols / gt[k].blk;
            size_t rbytes = (size_t)nblk * gt[k].bytes;
            uint8_t *w = (uint8_t *)malloc(rbytes * rows);
            for (size_t i = 0; i < rbytes * rows; i++) w[i] = (uint8_t)(rand() & 0xFF);
            for (int b = 0; b < rows * nblk; b++) {   // finite fp16 scales (d, and dmin / m where present)
                uint8_t *p = w + (size_t)b * gt[k].bytes;
                uint16_t h = (uint16_t)(0x2C00 + (rand() & 0x3FF)), h2 = (uint16_t)(0x2400 + (rand() & 0x3FF));
                if (gt[k].type == T_Q6_K) memcpy(p + 208, &h, 2);
                else {
                    memcpy(p, &h, 2);
                    if (gt[k].type == T_Q4_K || gt[k].type == T_Q4_1 || gt[k].type == T_Q5_1) memcpy(p + 2, &h2, 2);
                }
            }
            tensor_t t;
            memset(&t, 0, sizeof(t));
            snprintf(t.name, sizeof(t.name), "selftest.%s", gt[k].name);
            t.type = gt[k].type; t.n_dims = 2; t.ne[0] = cols; t.ne[1] = rows; t.data = w; t.nbytes = rbytes * rows;
            matmul(&t, X, cols, Y, rows, nbt);
            int kind = type_uses_q8(t.type, cols), fail = 0;
            size_t s8 = (size_t)g_max_cols / 32 + 1, sk = (size_t)g_max_cols / 256 + 1;
            double emax = 0, ymax = 0;
            for (int b = 0; b < nbt; b++)
                for (int r = 0; r < rows; r++) {
                    float ref = dot_row(t.type, kind, w + (size_t)r * rbytes, g_bxq8 + b * s8, g_bxq8k + b * sk,
                                        X + (size_t)b * cols, cols, &fail);
                    double e = fabs(ref - Y[(size_t)b * rows + r]);
                    if (e > emax) emax = e;
                    if (fabs(ref) > ymax) ymax = fabs(ref);
                }
            double rel = emax / (ymax + 1e-9);
            // small batches must match exactly (speculative decoding relies on it)
            int ok = (nbt <= RP_SMALL ? emax == 0 : rel < 1e-5) && !fail;
            printf("%-5s batch of %2d vs single kernel: rel_err=%.2e %s\n", gt[k].name, nbt, rel, ok ? "OK" : "FAIL");
            if (!ok) fails++;
            free(w);
        }
        free(X); free(Y);
    }

    // --- repacked Q4_K (8 rows interleaved): kernel against the single-row kernel, and the
    //     GEMM unpack against unpacking the original row ---
    {
        int cols = 768, nbl = cols / 256, rows = 16;
        uint64_t stride = (uint64_t)nbl * 144;
        uint8_t *w = (uint8_t *)malloc(stride * rows);
        for (uint64_t i = 0; i < stride * rows; i++) w[i] = (uint8_t)(rand() & 0xFF);
        for (int b = 0; b < rows * nbl; b++) {
            uint16_t h = (uint16_t)(0x2C00 + (rand() & 0x3FF)), h2 = (uint16_t)(0x2400 + (rand() & 0x3FF));
            memcpy(w + (size_t)b * 144, &h, 2); memcpy(w + (size_t)b * 144 + 2, &h2, 2);
        }
        float *x = (float *)malloc(cols * sizeof(float)), out[16];
        for (int i = 0; i < cols; i++) x[i] = (float)(rand() % 2000 - 1000) / 500.0f;
        q8k_blk_t *xk = (q8k_blk_t *)malloc(nbl * sizeof(q8k_blk_t));
        quantize_q8k(x, xk, cols);
        q4kx8_t *rpk = (q4kx8_t *)malloc((size_t)2 * nbl * sizeof(q4kx8_t));
        int32_t bsp[3 * 4];
        q4kx8_bsums(xk, nbl, bsp);
        double emax = 0, ymax = 0, umax = 0;
        for (int g = 0; g < 2; g++) {
            repack_q4K_group(w + (uint64_t)g * 8 * stride, stride, nbl, rpk + g * nbl);
            dot_q4Kx8(rpk + g * nbl, xk, bsp, nbl, out + 8 * g);
        }
        uint8_t qa[768], qb[768];
        float sa[24], sb2[24], ma[24], mb[24];
        for (int r = 0; r < rows; r++) {
            float ref = dot_q4_K_q8k(w + (uint64_t)r * stride, xk, nbl);
            if (fabs(ref - out[r]) > emax) emax = fabs(ref - out[r]);
            if (fabs(ref) > ymax) ymax = fabs(ref);
#if defined(__AVX2__)
            unpack_row_q4_K(w + (uint64_t)r * stride, nbl, qa, sa, ma);
            unpack_row_q4Kx8(rpk + (r / 8) * nbl, r % 8, nbl, qb, sb2, mb);
            if (memcmp(qa, qb, sizeof(qa)) != 0) umax = 1;
            for (int i = 0; i < 8 * nbl; i++) if (sa[i] != sb2[i] || ma[i] != mb[i]) umax = 1;
#else
            (void)qa; (void)qb; (void)sa; (void)sb2; (void)ma; (void)mb;
#endif
        }
        double rel = emax / (ymax + 1e-9);
        int ok = rel < 1e-5 && umax == 0;
        printf("Q4_K  repacked 8-row kernel vs single: rel_err=%.2e, GEMM unpack %s %s\n", rel,
               umax == 0 ? "identical" : "DIFFERENT", ok ? "OK" : "FAIL");
        if (!ok) fails++;
        free(w); free(x); free(xk); free(rpk);
    }

    // --- repacked Q4_0: the same checks ---
    {
        int cols = 320, nbl = cols / 32, rows = 16;
        uint64_t stride = (uint64_t)nbl * 18;
        uint8_t *w = (uint8_t *)malloc(stride * rows);
        for (uint64_t i = 0; i < stride * rows; i++) w[i] = (uint8_t)(rand() & 0xFF);
        for (int b = 0; b < rows * nbl; b++) { uint16_t h = (uint16_t)(0x2C00 + (rand() & 0x3FF)); memcpy(w + (size_t)b * 18, &h, 2); }
        float *x = (float *)malloc(cols * sizeof(float)), out[16];
        for (int i = 0; i < cols; i++) x[i] = (float)(rand() % 2000 - 1000) / 500.0f;
        q8_blk_t *xq = (q8_blk_t *)malloc(nbl * sizeof(q8_blk_t));
        quantize_q8(x, xq, cols);
        q40x8_t *rpk = (q40x8_t *)malloc((size_t)2 * nbl * sizeof(q40x8_t));
        for (int g = 0; g < 2; g++) {
            repack_q40_group(w + (uint64_t)g * 8 * stride, stride, nbl, rpk + g * nbl);
            dot_q40x8(rpk + g * nbl, xq, nbl, out + 8 * g);
        }
        double emax = 0, ymax = 0;
        int udiff = 0;
        for (int r = 0; r < rows; r++) {
            float ref = dot_q4_0_q8(w + (uint64_t)r * stride, xq, nbl);
            if (fabs(ref - out[r]) > emax) emax = fabs(ref - out[r]);
            if (fabs(ref) > ymax) ymax = fabs(ref);
#if defined(__AVX2__)
            uint8_t qa[320], qb[320];
            float sa[10], sb2[10], ma[10], mb[10];
            unpack_row_q32(T_Q4_0, w + (uint64_t)r * stride, nbl, qa, sa, ma);
            unpack_row_q40x8(rpk + (r / 8) * nbl, r % 8, nbl, qb, sb2, mb);
            if (memcmp(qa, qb, sizeof(qa)) != 0) udiff = 1;
            for (int i = 0; i < nbl; i++) if (sa[i] != sb2[i] || ma[i] != mb[i]) udiff = 1;
#endif
        }
        double rel = emax / (ymax + 1e-9);
        int ok = rel < 1e-5 && !udiff;
        printf("Q4_0  repacked 8-row kernel vs single: rel_err=%.2e, GEMM unpack %s %s\n", rel,
               udiff ? "DIFFERENT" : "identical", ok ? "OK" : "FAIL");
        if (!ok) fails++;
        free(w); free(x); free(xq); free(rpk);
    }

    // --- small batches on repacked weights (speculative decoding): matmul() and matmul_multi() for
    //     2..RP_SMALL tokens must give exactly what matvec() gives token by token ---
    for (int k = 0; k < 2; k++) {
        int q4k = k == 0, cols = q4k ? 512 : 320, rows = 24, rows2 = 16;
        int nbl = q4k ? cols / 256 : cols / 32, bbytes = q4k ? 144 : 18;
        uint64_t stride = (uint64_t)nbl * bbytes;
        matvec_init_scratch(cols);
        tensor_t t[2];
        uint8_t *w[2];
        for (int i = 0; i < 2; i++) {
            int r_i = i ? rows2 : rows;
            w[i] = (uint8_t *)malloc(stride * r_i);
            for (uint64_t j = 0; j < stride * r_i; j++) w[i][j] = (uint8_t)(rand() & 0xFF);
            for (int b = 0; b < r_i * nbl; b++) {
                uint16_t h = (uint16_t)(0x2C00 + (rand() & 0x3FF)), h2 = (uint16_t)(0x2400 + (rand() & 0x3FF));
                memcpy(w[i] + (size_t)b * bbytes, &h, 2);
                if (q4k) memcpy(w[i] + (size_t)b * bbytes + 2, &h2, 2);
            }
            size_t gb = (size_t)nbl * (q4k ? sizeof(q4kx8_t) : sizeof(q40x8_t));
            uint8_t *rp = (uint8_t *)malloc(gb * (r_i / 8));
            for (int g = 0; g < r_i / 8; g++) {
                if (q4k) repack_q4K_group(w[i] + (uint64_t)g * 8 * stride, stride, nbl, (q4kx8_t *)(rp + g * gb));
                else     repack_q40_group(w[i] + (uint64_t)g * 8 * stride, stride, nbl, (q40x8_t *)(rp + g * gb));
            }
            memset(&t[i], 0, sizeof(t[i]));
            snprintf(t[i].name, sizeof(t[i].name), "selftest.small%d", i);
            t[i].type = q4k ? T_Q4_K : T_Q4_0; t[i].n_dims = 2; t[i].ne[0] = cols; t[i].ne[1] = r_i;
            t[i].data = w[i]; t[i].nbytes = stride * r_i; t[i].rp = rp;
        }
        float *X = (float *)malloc((size_t)RP_SMALL * cols * sizeof(float));
        float *Y0 = (float *)malloc((size_t)RP_SMALL * rows * sizeof(float));
        float *Y1 = (float *)malloc((size_t)RP_SMALL * rows2 * sizeof(float));
        float ref[24];
        for (int i = 0; i < RP_SMALL * cols; i++) X[i] = (float)(rand() % 2000 - 1000) / 500.0f;
        int bad = 0;
        for (int nbt = 2; nbt <= RP_SMALL; nbt++) {
            matmul(&t[0], X, cols, Y0, rows, nbt);
            for (int b = 0; b < nbt; b++) {
                matvec(&t[0], X + (size_t)b * cols, ref);
                if (memcmp(ref, Y0 + (size_t)b * rows, rows * sizeof(float)) != 0) bad = 1;
            }
            tensor_t *tp[2] = { &t[0], &t[1] };
            float *yp[2] = { Y0, Y1 };
            int ld[2] = { rows, rows2 };
            matmul_multi(2, tp, X, cols, yp, ld, nbt);
            for (int b = 0; b < nbt; b++) {
                matvec(&t[0], X + (size_t)b * cols, ref);
                if (memcmp(ref, Y0 + (size_t)b * rows, rows * sizeof(float)) != 0) bad = 1;
                matvec(&t[1], X + (size_t)b * cols, ref);
                if (memcmp(ref, Y1 + (size_t)b * rows2, rows2 * sizeof(float)) != 0) bad = 1;
            }
        }
        printf("%s  repacked small batch (2..%d tokens) vs single: %s %s\n", q4k ? "Q4_K" : "Q4_0",
               RP_SMALL, bad ? "DIFFERENT" : "identical", bad ? "FAIL" : "OK");
        fails += bad;
        for (int i = 0; i < 2; i++) { free(w[i]); free((void *)t[i].rp); }
        free(X); free(Y0); free(Y1);
    }

    // --- attention rows (QK tiles, softmax, value sum) against a plain double computation; ring
    //     cache that wraps, rows with different ranges, every row count, and a head size that
    //     takes the scalar path ---
    {
        static const int hds[4] = { 64, 128, 256, 40 };
        int cap = 37, kvd = 2 * 256, ok_all = 1;
        double worst = 0;
        float *ck = (float *)malloc((size_t)cap * kvd * sizeof(float));
        float *cv = (float *)malloc((size_t)cap * kvd * sizeof(float));
        float *qb = (float *)malloc(4 * 256 * sizeof(float)), *ob = (float *)malloc(4 * 256 * sizeof(float));
        float *sb = (float *)malloc(4 * 64 * sizeof(float));
        for (int i = 0; i < cap * kvd; i++) { ck[i] = (float)(rand() % 2001 - 1000) / 1000.0f; cv[i] = (float)(rand() % 2001 - 1000) / 1000.0f; }
        for (int hi = 0; hi < 4; hi++)
            for (int nr = 1; nr <= 4; nr++) {
                int hd = hds[hi], kvo = hd;   // second KV head
                const float *qr[4]; float *orow[4]; int st[4], en[4];
                for (int r = 0; r < nr; r++) {
                    qr[r] = qb + r * 256; orow[r] = ob + r * 256;
                    for (int i = 0; i < hd; i++) qb[r * 256 + i] = (float)(rand() % 2001 - 1000) / 250.0f;
                    en[r] = 50 + r * 3 + (rand() % 3); st[r] = en[r] - 20 - (rand() % 13);   // up to 33 < cap
                }
                attn_rows(nr, qr, orow, st, en, ck, cv, kvd, kvo, cap, hd, 0.125f, sb, 64);
                for (int r = 0; r < nr; r++) {
                    double sc[64], mx = -1e300, sum = 0;
                    for (int p = st[r]; p <= en[r]; p++) {
                        double d = 0;
                        for (int i = 0; i < hd; i++) d += (double)qr[r][i] * ck[(size_t)(p % cap) * kvd + kvo + i];
                        sc[p - st[r]] = d * 0.125;
                        if (sc[p - st[r]] > mx) mx = sc[p - st[r]];
                    }
                    for (int p = st[r]; p <= en[r]; p++) { sc[p - st[r]] = exp(sc[p - st[r]] - mx); sum += sc[p - st[r]]; }
                    for (int i = 0; i < hd; i++) {
                        double o = 0;
                        for (int p = st[r]; p <= en[r]; p++) o += sc[p - st[r]] / sum * cv[(size_t)(p % cap) * kvd + kvo + i];
                        double e = fabs(o - orow[r][i]);
                        if (e > worst) worst = e;
                    }
                }
            }
        if (worst > 1e-4) ok_all = 0;
        printf("attention rows vs double reference: max_err=%.2e %s\n", worst, ok_all ? "OK" : "FAIL");
        if (!ok_all) fails++;
        free(ck); free(cv); free(qb); free(ob); free(sb);
    }

    // --- SiLU (vectorized) against double, -100..100 plus extreme values; 8k+3 values so the tail runs too ---
    {
        enum { NS = 20003 };
        float *g = (float *)malloc(NS * sizeof(float)), *u = (float *)malloc(NS * sizeof(float));
        float *x = (float *)malloc(NS * sizeof(float));
        for (int i = 0; i < NS; i++) { x[i] = (float)(i - NS / 2) / 100.0f; u[i] = (i & 1) ? 1.5f : -0.75f; }
        x[0] = -1e30f; x[1] = 1e30f; x[2] = -0.0f; x[3] = -1000.0f; x[4] = 1000.0f;
        memcpy(g, x, NS * sizeof(float));
        silu_mul(g, u, NS);
        double worst = 0;
        int bad = 0;
        for (int i = 0; i < NS; i++) {
            double r = (double)x[i] / (1.0 + exp(-(double)x[i])) * u[i];
            double e = fabs(g[i] - r) / (fabs(r) + 1e-30);
            if (!isfinite(g[i])) bad = 1;
            if (x[i] > -80.0f && x[i] != 0.0f && e > worst) worst = e;   // further down the result is ~0
            if (x[i] <= -80.0f && fabs(g[i] - r) > 1e-30) bad = 1;
        }
        if (worst > 1e-6) bad = 1;
        printf("SiLU vs double reference: rel_err=%.2e %s\n", worst, bad ? "FAIL" : "OK");
        fails += bad;

        // GELU: absolute error relative to |x|, because gelu_f (tail, non-AVX2 builds) cancels for x < 0
        memcpy(g, x, NS * sizeof(float));
        gelu_mul(g, u, NS);
        worst = 0; bad = 0;
        for (int i = 0; i < NS; i++) {
            double v = x[i], t = 0.7978845608028654 * (v + 0.044715 * v * v * v);
            double r = v / (1.0 + exp(-2.0 * t)) * u[i];
            double e = fabs(g[i] - r) / (fabs(v) + 1e-30);
            if (!isfinite(g[i])) bad = 1;
            if (e > worst) worst = e;
        }
        if (worst > 1e-6) bad = 1;
        printf("GELU vs double reference: err/|x|=%.2e %s\n", worst, bad ? "FAIL" : "OK");
        fails += bad;
        free(g); free(u); free(x);
    }

    // --- 4-input kernels (prompt batches) must equal 4 single-input calls ---
    {
        int n4 = 1024;
        float *xs = (float *)malloc(4 * n4 * sizeof(float));
        for (int i = 0; i < 4 * n4; i++) xs[i] = (float)(rand() % 2000 - 1000) / 500.0f;
        q8k_blk_t *yk = (q8k_blk_t *)malloc(4 * (n4 / 256) * sizeof(q8k_blk_t));
        q8_blk_t *yq = (q8_blk_t *)malloc(4 * (n4 / 32) * sizeof(q8_blk_t));
        for (int t = 0; t < 4; t++) {
            quantize_q8k(xs + t * n4, yk + t * (n4 / 256), n4);
            quantize_q8(xs + t * n4, yq + t * (n4 / 32), n4);
        }
        const q8k_blk_t *pk[4] = { yk, yk + n4 / 256, yk + 2 * (n4 / 256), yk + 3 * (n4 / 256) };
        const q8_blk_t *pq[4] = { yq, yq + n4 / 32, yq + 2 * (n4 / 32), yq + 3 * (n4 / 32) };
        static const struct { uint32_t type; const char *name; int bytes, per; } xt[5] = {
            { T_Q4_K, "Q4_K", 144, 256 }, { T_Q6_K, "Q6_K", 210, 256 },
            { T_Q8_0, "Q8_0", 34, 32 }, { T_Q4_0, "Q4_0", 18, 32 }, { T_Q5_0, "Q5_0", 22, 32 },
        };
        for (int k = 0; k < 5; k++) {
            int nbk = n4 / xt[k].per;
            uint8_t *row = (uint8_t *)malloc((size_t)nbk * xt[k].bytes);
            for (int i = 0; i < nbk * xt[k].bytes; i++) row[i] = (uint8_t)(rand() & 0xFF);
            for (int b = 0; b < nbk; b++) {     // sane fp16 scales
                uint16_t h = (uint16_t)(0x2C00 + (rand() & 0x3FF)), h2 = (uint16_t)(0x2400 + (rand() & 0x3FF));
                uint8_t *p = row + b * xt[k].bytes;
                if (xt[k].type == T_Q6_K) memcpy(p + 208, &h, 2);
                else { memcpy(p, &h, 2); if (xt[k].type == T_Q4_K) memcpy(p + 2, &h2, 2); }
            }
            float o[4], worst = 0.0f;
            if (xt[k].type == T_Q4_K) dot_q4_K_q8k_x4(row, pk, nbk, o);
            else if (xt[k].type == T_Q6_K) dot_q6_K_q8k_x4(row, pk, nbk, o);
            else dot_q32_q8_x4(xt[k].type, row, pq, nbk, o);
            for (int t = 0; t < 4; t++) {
                float one = xt[k].type == T_Q4_K ? dot_q4_K_q8k(row, pk[t], nbk)
                          : xt[k].type == T_Q6_K ? dot_q6_K_q8k(row, pk[t], nbk)
                          : xt[k].type == T_Q8_0 ? dot_q8_0_q8(row, pq[t], nbk)
                          : xt[k].type == T_Q4_0 ? dot_q4_0_q8(row, pq[t], nbk) : dot_q5_0_q8(row, pq[t], nbk);
                float e = fabsf(o[t] - one) / (fabsf(one) + 1e-3f);
                if (e > worst) worst = e;
            }
            printf("%-5s x4 batch kernel vs single: rel_err=%.2e %s\n", xt[k].name, worst,
                   worst < 1e-5f ? "OK" : "FAIL");
            if (worst >= 1e-5f) fails++;
            free(row);
        }
        free(xs); free(yk); free(yq);
    }

    // --- sampler ---
    fails += test_sampler();

    // --- tokenizer ---
    fails += test_tokenizer();

    // --- RoPE: linear scaling 0.5 at position 2p = no scaling at p, and really differs from no scaling ---
    {
        float a[512], b[512], c[512];
        for (int i = 0; i < 512; i++) a[i] = b[i] = c[i] = (float)(rand() % 2000 - 1000) / 500.0f;
        apply_rope(a, 512, 1234, 256, 256, 1e6, 0.5, NULL, 1, 1.0f);
        apply_rope(b, 512, 617, 256, 256, 1e6, 1.0, NULL, 1, 1.0f);
        apply_rope(c, 512, 1234, 256, 256, 1e6, 1.0, NULL, 1, 1.0f);
        float same = 0.0f, diff = 0.0f;
        for (int i = 0; i < 512; i++) {
            same = fmaxf(same, fabsf(a[i] - b[i]));
            diff = fmaxf(diff, fabsf(a[i] - c[i]));
        }
        int ok = same < 1e-5f && diff > 0.1f;
        printf("rope linear scale  same=%.1e changed=%.2f %s\n", same, diff, ok ? "OK" : "FAIL");
        fails += !ok;
    }

    // --- MoE: top-k + renormalization + per-expert offset inside the 3D tensor, against a float reference ---
    {
        enum { NE = 8, NK = 3, D = 64, F = 64 };
        matvec_init_scratch(D);
        model_t *mm = (model_t *)calloc(1, sizeof(model_t));
        mm->n_embd = D; mm->ff_exp = F; mm->n_expert = NE; mm->n_expert_used = NK;
        mm->moe_probs = (float *)malloc(NE * sizeof(float));
        mm->moe_w = (float *)malloc(NK * sizeof(float));
        mm->moe_sel = (int *)malloc(NK * sizeof(int));
        mm->moe_h = (float *)malloc(NK * F * sizeof(float));
        mm->moe_xq = (q8_blk_t *)malloc((NK * F / 32 + 1) * sizeof(q8_blk_t));
        mm->moe_xk = (q8k_blk_t *)malloc((NK * F / 256 + 1) * sizeof(q8k_blk_t));

        static float router[NE * D], x[D], out[D], ref[D];
        for (int i = 0; i < NE * D; i++) router[i] = (float)(rand() % 2000 - 1000) / 2000.0f;
        for (int i = 0; i < D; i++) x[i] = (float)(rand() % 2000 - 1000) / 500.0f;
        // Q8_0 experts: gate/up [D, F, NE] and down [F, D, NE]
        int nblk = NE * F * D / 32;
        uint8_t *qe[3];
        float *fe[3];
        for (int t = 0; t < 3; t++) {
            qe[t] = (uint8_t *)malloc((size_t)nblk * 34);
            for (int b = 0; b < nblk; b++) {
                uint16_t h = (uint16_t)(0x2000 + (rand() & 0x3FF)); // ~0.008..0.016
                memcpy(qe[t] + b * 34, &h, 2);
                for (int j = 0; j < 32; j++) qe[t][b * 34 + 2 + j] = (uint8_t)(rand() & 0xFF);
            }
            fe[t] = (float *)malloc((size_t)nblk * 32 * sizeof(float));
            dequantize_row(T_Q8_0, qe[t], fe[t], nblk * 32);
        }
        tensor_t ti, tg, tu, td;
        memset(&ti, 0, sizeof(ti));
        ti.type = T_F32; ti.n_dims = 2; ti.ne[0] = D; ti.ne[1] = NE; ti.data = (const uint8_t *)router;
        tg = tu = td = ti;
        tg.type = tu.type = td.type = T_Q8_0;
        tg.n_dims = tu.n_dims = td.n_dims = 3;
        tg.ne[0] = D; tg.ne[1] = F; tg.ne[2] = NE; tu.ne[0] = D; tu.ne[1] = F; tu.ne[2] = NE;
        td.ne[0] = F; td.ne[1] = D; td.ne[2] = NE;
        tg.data = qe[0]; tu.data = qe[1]; td.data = qe[2];
        layer_t LL;
        memset(&LL, 0, sizeof(LL));
        LL.ffn_gate_inp = &ti; LL.ffn_gate_exps = &tg; LL.ffn_up_exps = &tu; LL.ffn_down_exps = &td;
        int rc = moe_ffn(mm, &LL, x, out);

        // reference: full softmax, selection by simple sort, and float computation per expert from dequantized rows
        float pr[NE], pmax = -INFINITY, psum = 0.0f;
        for (int e = 0; e < NE; e++) {
            pr[e] = dot_f32v(router + e * D, x, D);
            if (pr[e] > pmax) pmax = pr[e];
        }
        for (int e = 0; e < NE; e++) { pr[e] = expf(pr[e] - pmax); psum += pr[e]; }
        int taken[NE] = {0}, sel[NK];
        float wsel[NK], wsum = 0.0f;
        for (int j = 0; j < NK; j++) {
            int best = -1;
            for (int e = 0; e < NE; e++)
                if (!taken[e] && (best < 0 || pr[e] > pr[best])) best = e;
            taken[best] = 1; sel[j] = best; wsel[j] = pr[best] / psum; wsum += wsel[j];
        }
        memset(ref, 0, sizeof(ref));
        for (int j = 0; j < NK; j++) {
            float hh[F];
            for (int r = 0; r < F; r++) {
                const float *gr = fe[0] + ((size_t)sel[j] * F + r) * D;
                const float *ur = fe[1] + ((size_t)sel[j] * F + r) * D;
                hh[r] = silu_f(dot_f32v(gr, x, D)) * dot_f32v(ur, x, D);
            }
            for (int i = 0; i < D; i++)
                ref[i] += wsel[j] / wsum * dot_f32v(fe[2] + ((size_t)sel[j] * D + i) * F, hh, F);
        }
        float en = 0.0f, rn = 0.0f;
        for (int i = 0; i < D; i++) { en += (out[i] - ref[i]) * (out[i] - ref[i]); rn += ref[i] * ref[i]; }
        float rel = sqrtf(en / (rn + 1e-12f));
        int same_sel = 1;
        for (int j = 0; j < NK; j++) same_sel &= mm->moe_sel[j] == sel[j];
        int ok = rc == 0 && same_sel && rel < 3e-2f;
        printf("moe top-%d of %d experts=[%d,%d,%d] rel_err=%.2e %s\n", NK, NE,
               sel[0], sel[1], sel[2], rel, ok ? "OK" : "FAIL");
        fails += !ok;
        for (int t = 0; t < 3; t++) { free(qe[t]); free(fe[t]); }
        free(mm->moe_probs); free(mm->moe_w); free(mm->moe_sel); free(mm->moe_h); free(mm->moe_xq); free(mm->moe_xk);
        free(mm);
    }

    // --- fp16 ---
    {
        int bad = 0;
        for (int i = 0; i < 65536; i++) {
            float a = g_fp16_tbl[i], b = fp16_to_float_sw((uint16_t)i);
            if (memcmp(&a, &b, 4) != 0) bad++;
        }
        printf("fp16 table: %d mismatches %s\n", bad, bad == 0 ? "OK" : "FAIL");
        if (bad) fails++;
    }

    // --- TurboQuant (quantized KV cache) ---
    {
        kvq_init();
        int hd = 128;
        float x[128], y[128], k[128], q[128], dq[128];
        uint8_t rec[4 + 128 / 2];
        uint64_t rs = 12345;
        for (int i = 0; i < hd; i++) {
            x[i] = (float)((int)(rng_next(&rs) % 2001) - 1000) / 300.0f;
            q[i] = (float)((int)(rng_next(&rs) % 2001) - 1000) / 300.0f;
        }

        // rotation and its inverse do not change the vector
        memcpy(y, x, sizeof(x));
        kvq_rotate(y, hd);
        kvq_unrotate(y, hd);
        float rerr = 0.0f, xn = 0.0f;
        for (int i = 0; i < hd; i++) {
            rerr += (y[i] - x[i]) * (y[i] - x[i]);
            xn += x[i] * x[i];
        }
        rerr = sqrtf(rerr / xn);
        printf("kvq rotate roundtrip rel_err=%.2e %s\n", rerr, rerr < 1e-5f ? "OK" : "FAIL");
        if (rerr >= 1e-5f) fails++;

        // K 4-bit: relative quantization error and preservation of q·k (after rotating both sides)
        memcpy(k, x, sizeof(x));
        kvq_rotate(k, hd);
        kvq_quant_slice(k, hd, rec, 4);
        kvq_dequant_slice(rec, dq, hd, 4);
        float qerr = 0.0f, kn = 0.0f;
        for (int i = 0; i < hd; i++) {
            qerr += (dq[i] - k[i]) * (dq[i] - k[i]);
            kn += k[i] * k[i];
        }
        qerr = sqrtf(qerr / kn);
        printf("kvq K4 quant rel_err=%.3f %s\n", qerr, qerr < 0.15f ? "OK" : "FAIL");
        if (qerr >= 0.15f) fails++;

        float qr[128];
        memcpy(qr, q, sizeof(q));
        kvq_rotate(qr, hd);
        float dot_ref = dot_f32v(q, x, hd);              // original q·k
        float dot_q = kvq_dot_k(qr, rec, hd, 4);         // on the quantized cache
        float qn = sqrtf(dot_f32v(q, q, hd)), xnn = sqrtf(xn);
        float derr = fabsf(dot_q - dot_ref) / (qn * xnn + 1e-6f);
        printf("kvq K4 dot ref=%.4f quant=%.4f rel_err=%.3f %s\n",
               dot_ref, dot_q, derr, derr < 0.05f ? "OK" : "FAIL");
        if (derr >= 0.05f) fails++;

        // V 2-bit: inherently higher quantization error but bounded
        uint8_t recv2[4 + 128 / 4];
        kvq_quant_slice(k, hd, recv2, 2);
        kvq_dequant_slice(recv2, dq, hd, 2);
        float verr = 0.0f;
        for (int i = 0; i < hd; i++) verr += (dq[i] - k[i]) * (dq[i] - k[i]);
        verr = sqrtf(verr / kn);
        printf("kvq V2 quant rel_err=%.3f %s\n", verr, verr < 0.45f ? "OK" : "FAIL");
        if (verr >= 0.45f) fails++;

        // K 8-bit (turbo8): very small int8 error
        uint8_t rec8[4 + 128];
        kvq_quant_slice(k, hd, rec8, 8);
        kvq_dequant_slice(rec8, dq, hd, 8);
        float e8 = 0.0f;
        for (int i = 0; i < hd; i++) e8 += (dq[i] - k[i]) * (dq[i] - k[i]);
        e8 = sqrtf(e8 / kn);
        float dot8 = kvq_dot_k(qr, rec8, hd, 8);
        float d8err = fabsf(dot8 - dot_ref) / (qn * xnn + 1e-6f);
        printf("kvq K8 quant rel_err=%.4f dot rel_err=%.4f %s\n", e8, d8err,
               (e8 < 0.01f && d8err < 0.005f) ? "OK" : "FAIL");
        if (e8 >= 0.01f || d8err >= 0.005f) fails++;
    }

    for (int i = from; i < argc; i++) toktest_model(argv[i], &fails);

    printf(fails == 0 ? "\nALL TESTS PASSED\n" : "\n%d TESTS FAILED\n", fails);
    return fails ? 1 : 0;
}


// =========================================================================
// Server: HTTP + OpenAI-compatible API + built-in web UI
// =========================================================================

#ifdef _WIN32
#include <winsock2.h>
typedef SOCKET sock_t;
#define sock_close closesocket
#define SOCK_INVALID INVALID_SOCKET
#else
#include <sys/socket.h>
#include <sys/time.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <arpa/inet.h>
#include <signal.h>
typedef int sock_t;
#define sock_close close
#define SOCK_INVALID (-1)
#endif

// --- mini JSON: extract fields from an OpenAI request ---

static const char *json_skip_ws(const char *p) {
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
    return p;
}

// exactly 4 hex digits at p → *out (stops at the first non-hex character, so it never reads past
// the string's NUL); -1 if there are fewer than 4. Replaces sscanf("%4x"), which accepts 1-3 digits,
// leading spaces and a sign, and calls strlen on the rest of the input every time
static int json_hex4(const char *p, unsigned *out) {
    unsigned v = 0;
    for (int i = 0; i < 4; i++) {
        char c = p[i];
        int d = (c >= '0' && c <= '9') ? c - '0'
              : (c >= 'a' && c <= 'f') ? c - 'a' + 10
              : (c >= 'A' && c <= 'F') ? c - 'A' + 10 : -1;
        if (d < 0) return -1;
        v = (v << 4) | (unsigned)d;
    }
    *out = v;
    return 0;
}

// decode a JSON string (with escapes and \uXXXX) — returns the pointer after the closing quote, or NULL
static const char *json_string(const char *p, char *out, int cap) {
    p = json_skip_ws(p);
    if (*p != '"') return NULL;
    p++;
    int o = 0;
    while (*p && *p != '"') {
        if (o >= cap - 5) { // skip the rest safely
            if (*p == '\\' && p[1]) p++;
            p++;
            continue;
        }
        if (*p == '\\') {
            p++;
            if (!*p) break;   // a backslash at the very end: stop at the NUL, do not step past it
            switch (*p) {
            case 'n': out[o++] = '\n'; break;
            case 't': out[o++] = '\t'; break;
            case 'r': out[o++] = '\r'; break;
            case 'b': out[o++] = '\b'; break;
            case 'f': out[o++] = '\f'; break;
            case '"': out[o++] = '"'; break;
            case '\\': out[o++] = '\\'; break;
            case '/': out[o++] = '/'; break;
            case 'u': {
                unsigned int cp = 0;
                // only a full \uXXXX is decoded; anything shorter is dropped (p stays on the 'u')
                if (json_hex4(p + 1, &cp) == 0) {
                    p += 4;   // on the last hex digit
                    // surrogate pair
                    if (cp >= 0xD800 && cp <= 0xDBFF && p[1] == '\\' && p[2] == 'u') {
                        unsigned int lo = 0;
                        if (json_hex4(p + 3, &lo) == 0 && lo >= 0xDC00 && lo <= 0xDFFF) {
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                            p += 6;
                        }
                    }
                    if (cp < 0x80) out[o++] = (char)cp;
                    else if (cp < 0x800) {
                        out[o++] = (char)(0xC0 | (cp >> 6));
                        out[o++] = (char)(0x80 | (cp & 0x3F));
                    } else if (cp < 0x10000) {
                        out[o++] = (char)(0xE0 | (cp >> 12));
                        out[o++] = (char)(0x80 | ((cp >> 6) & 0x3F));
                        out[o++] = (char)(0x80 | (cp & 0x3F));
                    } else {
                        out[o++] = (char)(0xF0 | (cp >> 18));
                        out[o++] = (char)(0x80 | ((cp >> 12) & 0x3F));
                        out[o++] = (char)(0x80 | ((cp >> 6) & 0x3F));
                        out[o++] = (char)(0x80 | (cp & 0x3F));
                    }
                }
                break;
            }
            default: out[o++] = *p; break;
            }
            p++;
        } else out[o++] = *p++;
    }
    out[o] = 0;
    return *p == '"' ? p + 1 : NULL;
}

// finds the end of a JSON value (object/array/string/number) starting at p
static const char *json_value_end(const char *p) {
    p = json_skip_ws(p);
    if (*p == '"') {
        p++;
        while (*p && *p != '"') { if (*p == '\\' && p[1]) p++; p++; }
        return *p ? p + 1 : p;
    }
    if (*p == '{' || *p == '[') {
        char open = *p, close = (open == '{') ? '}' : ']';
        int depth = 0, instr = 0;
        while (*p) {
            if (instr) {
                if (*p == '\\' && p[1]) p++;
                else if (*p == '"') instr = 0;
            } else {
                if (*p == '"') instr = 1;
                else if (*p == open) depth++;
                else if (*p == close) { depth--; if (depth == 0) return p + 1; }
            }
            p++;
        }
        return p;
    }
    while (*p && *p != ',' && *p != '}' && *p != ']') p++;
    return p;
}

// looks for "field": at the current object level (without descending into sub-objects)
static const char *json_field(const char *obj, const char *field) {
    const char *p = json_skip_ws(obj);
    if (*p != '{') return NULL;
    p++;
    size_t flen = strlen(field);
    while (*p) {
        p = json_skip_ws(p);
        if (*p == '}') return NULL;
        if (*p != '"') return NULL;
        const char *key = p + 1;
        const char *ke = key;
        while (*ke && *ke != '"') { if (*ke == '\\' && ke[1]) ke++; ke++; }
        if (!*ke) return NULL;   // unterminated key: ke + 1 would be past the NUL
        p = json_skip_ws(ke + 1);
        if (*p != ':') return NULL;
        p++;
        if ((size_t)(ke - key) == flen && strncmp(key, field, flen) == 0)
            return json_skip_ws(p);
        p = json_value_end(p);
        p = json_skip_ws(p);
        if (*p == ',') p++;
    }
    return NULL;
}

// parses the messages array — returns the message count, content is allocated dynamically
static int parse_messages(const char *body, msg_t *msgs, int max_msgs) {
    const char *arr = json_field(body, "messages");
    if (!arr || *arr != '[') return -1;
    const char *p = arr + 1;
    int n = 0;
    while (*p && n < max_msgs) {
        p = json_skip_ws(p);
        if (*p == ']') break;
        if (*p != '{') {   // malformed: the messages parsed so far are not handed back, so free them
            for (int i = 0; i < n; i++) { free(msgs[i].content); free(msgs[i].reasoning); }
            return -1;
        }
        const char *obj_end = json_value_end(p);
        // copy the object to isolate it
        size_t olen = (size_t)(obj_end - p);
        char *obj = (char *)malloc(olen + 1);
        if (!obj) { for (int i = 0; i < n; i++) { free(msgs[i].content); free(msgs[i].reasoning); } return -1; }
        memcpy(obj, p, olen);
        obj[olen] = 0;

        const char *rv = json_field(obj, "role");
        const char *cv = json_field(obj, "content");
        const char *tv = json_field(obj, "reasoning_content");   // an earlier reply's thoughts (Qwen 4)
        if (!tv) tv = json_field(obj, "reasoning");
        if (rv && cv) {
            json_string(rv, msgs[n].role, sizeof(msgs[n].role));
            size_t clen = strlen(obj);
            msgs[n].content = (char *)malloc(clen + 1);
            if (!json_string(cv, msgs[n].content, (int)clen + 1))
                msgs[n].content[0] = 0;
            msgs[n].reasoning = NULL;
            if (tv && *tv == '"') {
                msgs[n].reasoning = (char *)malloc(clen + 1);
                if (msgs[n].reasoning && !json_string(tv, msgs[n].reasoning, (int)clen + 1))
                    msgs[n].reasoning[0] = 0;
            }
            n++;
        }
        free(obj);
        p = json_skip_ws(obj_end);
        if (*p == ',') p++;
    }
    return n;
}

static double json_number(const char *body, const char *field, double def) {
    const char *p = json_field(body, field);
    if (!p) return def;
    double v = atof(p);
    return isfinite(v) ? v : def;   // "nan" / 1e999 from a client: use the default
}

// an integer field clamped to [lo, hi] before the conversion: (int) of a double outside the int range
// is undefined behaviour, and huge values (top_k, repeat_last_n) would make every token slow
static int json_int(const char *body, const char *field, int def, int lo, int hi) {
    double v = json_number(body, field, (double)def);
    if (v < (double)lo) return lo;
    if (v > (double)hi) return hi;
    return (int)v;
}

static int json_bool(const char *body, const char *field, int def) {
    const char *p = json_field(body, field);
    if (!p) return def;
    return strncmp(p, "true", 4) == 0;
}

// snprintf at buf + *n that keeps *n ≤ cap - 1: a plain "n += snprintf(...)" also counts the bytes
// that did not fit, and the next call's cap - n then wraps around to a huge size and writes past buf
static void buf_printf(char *buf, size_t cap, int *n, const char *fmt, ...) {
    if (*n < 0 || (size_t)*n >= cap) return;
    va_list ap;
    va_start(ap, fmt);
    int w = vsnprintf(buf + *n, cap - (size_t)*n, fmt, ap);
    va_end(ap);
    if (w < 0) return;
    *n = (size_t)*n + (size_t)w >= cap ? (int)(cap - 1) : *n + w;
}

// JSON-encode outgoing strings
static int json_escape(const char *in, int in_n, char *out, int cap) {
    int o = 0;
    for (int i = 0; i < in_n && o < cap - 8; i++) {
        unsigned char c = (unsigned char)in[i];
        switch (c) {
        case '"':  out[o++] = '\\'; out[o++] = '"'; break;
        case '\\': out[o++] = '\\'; out[o++] = '\\'; break;
        case '\n': out[o++] = '\\'; out[o++] = 'n'; break;
        case '\r': out[o++] = '\\'; out[o++] = 'r'; break;
        case '\t': out[o++] = '\\'; out[o++] = 't'; break;
        default:
            if (c < 0x20) o += snprintf(out + o, cap - o, "\\u%04x", c);
            else out[o++] = (char)c;
        }
    }
    out[o] = 0;
    return o;
}

// --- HTTP send ---

static int send_all(sock_t s, const char *buf, int n) {
    int sent = 0;
    while (sent < n) {
        int r = (int)send(s, buf + sent, n - sent, 0);
        if (r <= 0) return -1;
        sent += r;
    }
    return 0;
}

// CORS headers added to every reply: none by default, so a web page from another site open in the
// browser cannot read the API's replies (the built-in UI is served from the same origin and does not
// need them). FASTGGUF_CORS=<origin> (or *) turns them on — set once in cmd_serve_multi
static char g_cors_hdr[320];

static void http_reply(sock_t s, int code, const char *ctype, const char *body, int blen) {
    char hdr[768];
    const char *st = code == 200 ? "OK" : code == 400 ? "Bad Request"
                   : code == 401 ? "Unauthorized" : code == 404 ? "Not Found"
                   : code == 413 ? "Payload Too Large" : "Error";
    int hn = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %d\r\n"
        "%s"
        "Connection: close\r\n\r\n", code, st, ctype, blen, g_cors_hdr);
    if (send_all(s, hdr, hn) == 0 && blen > 0) send_all(s, body, blen);
}

// the value of header `name` (given in lowercase) in the header lines hdr[0..hlen) — the part before
// the blank line — without the blanks around it; NULL if absent. Names match without regard to case
static const char *http_header(const char *hdr, size_t hlen, const char *name, size_t *vlen) {
    const size_t nl = strlen(name);
    const char *p = hdr, *end = hdr + hlen;
    while (p < end) {
        const char *eol = (const char *)memchr(p, '\n', (size_t)(end - p));
        const char *le = eol ? eol : end;
        if ((size_t)(le - p) > nl && p[nl] == ':') {
            size_t i = 0;
            while (i < nl && (p[i] | 0x20) == name[i]) i++;   // ASCII letters and '-' (0x2D | 0x20 = 0x2D)
            if (i == nl) {
                const char *v = p + nl + 1, *ve = le;
                while (v < ve && (*v == ' ' || *v == '\t')) v++;
                while (ve > v && (ve[-1] == '\r' || ve[-1] == ' ' || ve[-1] == '\t')) ve--;
                *vlen = (size_t)(ve - v);
                return v;
            }
        }
        p = le + 1;
    }
    return NULL;
}

// Content-Length: plain digits. Returns 1 found, 0 absent (no body), -1 malformed (negative, not a
// number, or absurdly large)
static int http_content_length(const char *hdr, size_t hlen, uint64_t *out) {
    size_t vl = 0;
    const char *v = http_header(hdr, hlen, "content-length", &vl);
    *out = 0;
    if (!v) return 0;
    if (vl == 0) return -1;
    uint64_t x = 0;
    for (size_t i = 0; i < vl; i++) {
        if (v[i] < '0' || v[i] > '9' || x > ((uint64_t)1 << 40)) return -1;
        x = x * 10 + (uint64_t)(v[i] - '0');
    }
    *out = x;
    return 1;
}

// FASTGGUF_API_KEY: the request must carry exactly "Authorization: Bearer <key>". The old check looked
// for that text anywhere in the request (the body too) and also took any longer value starting with
// it; this compares the header value whole, in time that does not depend on where it differs
static int http_auth_ok(const char *hdr, size_t hlen, const char *key) {
    size_t vl = 0;
    const char *v = http_header(hdr, hlen, "authorization", &vl);
    static const char scheme[] = "bearer ";
    if (!v || vl < 7) return 0;
    for (int i = 0; i < 6; i++) if ((v[i] | 0x20) != scheme[i]) return 0;
    if (v[6] != ' ') return 0;
    v += 7; vl -= 7;
    while (vl && *v == ' ') { v++; vl--; }
    size_t kl = strlen(key), diff = vl ^ kl;
    for (size_t i = 0; i < kl; i++) diff |= (size_t)((unsigned char)key[i] ^ (unsigned char)(i < vl ? v[i] : 0));
    return diff == 0;
}

// a client that connects and then sends nothing (or stops reading the reply) would block this
// one-request-at-a-time server for good; with timeouts recv/send fail instead and the request is dropped
#define REQ_RECV_MS    10000   // longest wait for the next piece of a request
#define REQ_DEADLINE_S 30.0    // the whole request (headers + body) must arrive within this
#define REQ_SEND_MS    60000   // longest a send may block on a client that stopped reading

static void sock_set_timeouts(sock_t c, int recv_ms, int send_ms) {
#ifdef _WIN32
    DWORD rt = (DWORD)recv_ms, st = (DWORD)send_ms;
    setsockopt(c, SOL_SOCKET, SO_RCVTIMEO, (const char *)&rt, sizeof(rt));
    setsockopt(c, SOL_SOCKET, SO_SNDTIMEO, (const char *)&st, sizeof(st));
#else
    struct timeval rt = { recv_ms / 1000, (recv_ms % 1000) * 1000 };
    struct timeval st = { send_ms / 1000, (send_ms % 1000) * 1000 };
    setsockopt(c, SOL_SOCKET, SO_RCVTIMEO, &rt, sizeof(rt));
    setsockopt(c, SOL_SOCKET, SO_SNDTIMEO, &st, sizeof(st));
#endif
}

// --- built-in UI (v2: model and mode selection) ---
static const char INDEX_HTML[] =
"<!DOCTYPE html><html><head><meta charset=utf-8>"
"<meta name=viewport content='width=device-width,initial-scale=1'>"
"<title>fastgguf</title><style>"
"*{box-sizing:border-box;margin:0}body{font-family:system-ui,'Segoe UI',sans-serif;"
"background:#0f1117;color:#e2e4ea;height:100vh;display:flex;flex-direction:column}"
"header{padding:12px 20px;background:#161a24;border-bottom:1px solid #262b38;"
"font-weight:600;display:flex;justify-content:space-between;align-items:center}"
"header span{color:#7a8399;font-size:13px;font-weight:400}"
"select{background:#0f1117;color:#e2e4ea;border:1px solid #2c3242;border-radius:8px;"
"padding:5px 8px;font-size:13px;outline:none}select:disabled{opacity:.45}"
"#ctl{display:flex;gap:8px;align-items:center}"
"#log{flex:1;overflow-y:auto;padding:20px;display:flex;flex-direction:column;gap:12px}"
".m{max-width:78%;padding:10px 14px;border-radius:14px;white-space:pre-wrap;"
"word-break:break-word;line-height:1.55;unicode-bidi:plaintext}"
".u{align-self:flex-end;background:#2b5cd9;border-bottom-right-radius:4px}"
".a{align-self:flex-start;background:#1c212e;border-bottom-left-radius:4px}"
".t{align-self:flex-start;max-width:78%;color:#7a8399;font-size:13px;white-space:pre-wrap;"
"word-break:break-word;line-height:1.5;border-left:2px solid #2c3242;padding:2px 0 2px 10px;"
"unicode-bidi:plaintext}"
"footer{padding:14px 20px;background:#161a24;border-top:1px solid #262b38;display:flex;gap:10px}"
"#in{flex:1;background:#0f1117;border:1px solid #2c3242;border-radius:10px;color:#e2e4ea;"
"padding:11px 14px;font-size:15px;outline:none}#in:focus{border-color:#2b5cd9}"
"button{background:#2b5cd9;border:none;border-radius:10px;color:#fff;padding:0 22px;"
"font-size:15px;cursor:pointer}button:disabled{opacity:.45}"
"</style></head><body>"
"<header>fastgguf<div id=ctl>"
"<select id=md><option value=single>single</option>"
"<option value=parallel>parallel</option><option value=chain>chain</option>"
"<option value=loop>loop</option></select>"
"<input id=rn type=number value=2 min=1 max=8 title=rounds "
"style='width:52px;display:none;background:#0f1117;color:#e2e4ea;"
"border:1px solid #2c3242;border-radius:8px;padding:5px 8px;font-size:13px'>"
"<select id=th title='reasoning effort (models that have one, such as Qwen 4)'>"
"<option value=''>think: default</option><option value=off>think: off</option>"
"<option value=low>think: low</option><option value=high>think: high</option>"
"<option value=xhigh>think: xhigh</option></select>"
"<select id=mo></select><span id=st>ready</span></div></header>"
"<div id=log></div>"
"<footer><input id=in placeholder='اكتب رسالتك... / Type a message' autofocus>"
"<button id=btn>&#10148;</button></footer><script>"
"const log=document.getElementById('log'),inp=document.getElementById('in'),"
"btn=document.getElementById('btn'),st=document.getElementById('st'),"
"mo=document.getElementById('mo'),md=document.getElementById('md');let hist=[];"
"fetch('/v1/models').then(r=>r.json()).then(j=>{j.data.forEach(m=>{"
"const o=document.createElement('option');o.value=m.id;o.textContent=m.id;mo.appendChild(o)});"
"if(j.data.length<2){mo.style.display='none';"
"for(const o of md.options)if(o.value==='parallel'||o.value==='chain')o.disabled=true}}).catch(()=>{});"
"md.onchange=()=>{mo.disabled=md.value!=='single';"
"document.getElementById('rn').style.display=md.value==='loop'?'':'none'};"
"function add(cls,txt){const d=document.createElement('div');d.className='m '+cls;"
"d.textContent=txt;log.appendChild(d);log.scrollTop=log.scrollHeight;return d}"
"async function go(){const q=inp.value.trim();if(!q)return;inp.value='';btn.disabled=true;"
"add('u',q);hist.push({role:'user',content:q});const el=add('a','');st.textContent='thinking...';"
"let tb=null,rs='';const th=document.getElementById('th').value;"
"try{const r=await fetch('/v1/chat/completions',{method:'POST',"
"headers:{'Content-Type':'application/json'},"
"body:JSON.stringify(Object.assign({messages:hist,stream:true,max_tokens:th&&th!=='off'?8192:1024,"
"model:mo.value,mode:md.value,rounds:+document.getElementById('rn').value||2},"
"th?{reasoning_effort:th}:{}))});"
"const rd=r.body.getReader(),dec=new TextDecoder();let buf='',out='';"
"for(;;){const{done,value}=await rd.read();if(done)break;buf+=dec.decode(value,{stream:true});"
"let i;while((i=buf.indexOf('\\n\\n'))>=0){const ln=buf.slice(0,i).trim();buf=buf.slice(i+2);"
"if(!ln.startsWith('data:'))continue;const d=ln.slice(5).trim();if(d==='[DONE]')continue;"
"try{const j=JSON.parse(d),dl=j.choices[0].delta,c=dl.content,rc=dl.reasoning_content;"
"if(rc){if(!tb){tb=document.createElement('div');tb.className='t';el.before(tb)}"
"rs+=rc;tb.textContent=rs;log.scrollTop=log.scrollHeight}"
"if(c){out+=c;el.textContent=out;log.scrollTop=log.scrollHeight}}catch(e){}}}"
"hist.push(rs?{role:'assistant',content:out,reasoning_content:rs}:{role:'assistant',content:out});"
"st.textContent='ready'}"
"catch(e){el.textContent='[error] '+e;st.textContent='error'}btn.disabled=false;inp.focus()}"
"btn.onclick=go;inp.onkeydown=e=>{if(e.key==='Enter')go()};"
"</script></body></html>";

// =========================================================================
// v2: several models at once — an independent engine per model (gguf + vocab + own cache)
// =========================================================================

#define MAX_MODELS 4
#define MAX_STAGES (MAX_MODELS * 8)   // limit on chain/loop stages

typedef struct {
    gguf_t g;
    tok_t  tk;
    model_t *m;
    char name[128];
    char jname[768];   // the name JSON-escaped, for the replies (a file name may contain " or \)
} engine_t;

static char *dupstr(const char *s) {
    size_t n = strlen(s);
    char *d = (char *)malloc(n + 1);
    memcpy(d, s, n + 1);
    return d;
}

// model name = file name without the path and without .gguf
static void path_model_name(const char *path, char *out, int cap) {
    const char *b = path;
    for (const char *p = path; *p; p++)
        if (*p == '/' || *p == '\\') b = p + 1;
    int n = (int)strlen(b);
    if (n > 5 && strcmp(b + n - 5, ".gguf") == 0) n -= 5;
    if (n >= cap) n = cap - 1;
    memcpy(out, b, n);
    out[n] = 0;
}

static int engine_load(engine_t *e, const char *path, int n_ctx) {
    if (gguf_open(&e->g, path) != 0) return 1;
    if (tok_load(&e->tk, &e->g) != 0) return 1;
    e->m = (model_t *)calloc(1, sizeof(model_t));
    if (model_load(e->m, &e->g, n_ctx) != 0) return 1;
    path_model_name(path, e->name, sizeof(e->name));
    return 0;
}

// --- run one engine on a conversation (shared by the single/parallel/chain modes) ---
// builds the prompt (dropping the oldest turns when the context overflows), reuses the prefix cache,
// generates, and returns the text (malloc — the caller frees it). Does not free msgs.
// valid stream_sock: streams SSE chunks; non-NULL label: streams a section header before the tokens.
// status: 0 success | 1 context does not fit | 2 forward failed | 3 client disconnected
// effort: the reasoning effort (models that have one). The thoughts are streamed as "reasoning_content",
// not in the answer; out_reasoning (may be NULL) receives them (malloc, or NULL if there were none)
static char *run_engine(engine_t *e, msg_t *msgs, int n_msgs, int max_tokens,
                        sock_t stream_sock, const char *label, sampler_t *sp, const char *effort,
                        int *status, int *out_prompt_toks, int *out_gen_toks, char **out_reasoning) {
    model_t *m = e->m;
    tok_t *tk = &e->tk;
    if (out_reasoning) *out_reasoning = NULL;
    tk->effort = effort;
    int stream = (stream_sock != SOCK_INVALID);
    *status = 0; *out_prompt_toks = 0; *out_gen_toks = 0;
    if (max_tokens < 1) max_tokens = 1;
    sp->cand = m->cand;

    // build the prompt — when the context overflows, drop the oldest turns progressively
    // (always keep the first system message and the last message, and reserve room for generation)
    int keep_sys = strcmp(msgs[0].role, "system") == 0;
    int first = keep_sys ? 1 : 0;
    int dropped = 0;
    int reserve = max_tokens < 256 ? max_tokens : 256;
    int *ids = NULL, n_ids = 0;
    for (;;) {
        msg_t tmp[66];
        int nt = 0;
        if (keep_sys) tmp[nt++] = msgs[0];
        for (int i = first; i < n_msgs; i++) tmp[nt++] = msgs[i];
        ids = encode_chat(tk, tmp, nt, tk->add_bos, 0, &n_ids);
        if (n_ids + reserve <= m->n_ctx - 8) break;
        if (first < n_msgs - 1) {
            free(ids); ids = NULL;
            int step = (n_msgs - 1 - first) >= 2 ? 2 : 1;
            first += step; dropped += step;
            continue;
        }
        if (n_ids < m->n_ctx - 8) break;
        free(ids); ids = NULL;
        break;
    }
    if (!ids) { *status = 1; return NULL; }
    if (dropped)
        printf("[%s] context overflow: dropped %d oldest msgs\n", e->name, dropped);
    if (n_ids + max_tokens > m->n_ctx) max_tokens = m->n_ctx - n_ids;

    // cache reuse: longest common prefix with the previous request's sequence
    int keep = 0;
    {
        int lim = n_ids - 1;
        if (lim > m->seq_len) lim = m->seq_len;
        while (keep < lim && ids[keep] == m->seq_ids[keep]) keep++;
        // a recurrent state (Qwen 4) holds the whole sequence: continue only from its very end
        if (m->q4 && keep < m->seq_len) keep = 0;
    }
    // SWA layers are ring buffers: the window may have moved — if it is no longer resident, re-ingest from scratch
    if (keep > 0 && m->n_swa > 0) {
        for (int il = 0; il < m->n_kv_from_start; il++) {
            if (!m->is_swa[il]) continue;
            int oldest_needed = keep + 1 - m->n_swa;
            if (oldest_needed < 0) oldest_needed = 0;
            // + SPEC_MAX: rejected drafts may have been written past seq_len
            int oldest_resident = m->seq_len + SPEC_MAX - m->cache_cap[il];
            if (oldest_resident < 0) oldest_resident = 0;
            if (oldest_needed < oldest_resident) keep = 0;
            break;
        }
    }

    printf("[%s] %d msgs, %d prompt tokens (%d cached), max_gen=%d, stream=%d%s%s\n",
           e->name, n_msgs, n_ids, keep, max_tokens, stream,
           tk->tmpl_effort ? ", reasoning effort " : "", tk->tmpl_effort ? tk->effort : "");

    char tbuf[512], ebuf[1200], chunk[2400];   // chunk: ~150 fixed + jname (< 768) + ebuf (< 1200)

    // section header (parallel/chain) — streamed immediately so the user knows who is answering
    if (stream && label) {
        char hdr[192];
        int hn = snprintf(hdr, sizeof(hdr), "\n### %s\n", label);
        if (hn >= (int)sizeof(hdr)) hn = (int)sizeof(hdr) - 1;   // snprintf returns the untruncated length
        json_escape(hdr, hn, ebuf, sizeof(ebuf));
        int cn = snprintf(chunk, sizeof(chunk),
            "data: {\"id\":\"chatcmpl-fg\",\"object\":\"chat.completion.chunk\",\"model\":\"%s\","
            "\"choices\":[{\"index\":0,\"delta\":{\"content\":\"%s\"},"
            "\"finish_reason\":null}]}\n\n", e->jname, ebuf);
        if (cn >= (int)sizeof(chunk)) cn = (int)sizeof(chunk) - 1;   // never send past the buffer
        if (send_all(stream_sock, chunk, cn) != 0) { free(ids); *status = 3; return NULL; }
    }

    // ingest the prompt from the point of divergence, in batches
    m->seq_len = keep;
    double t0 = now_sec();
    float *logits = forward_batch(m, ids + keep, n_ids - keep, keep);
    if (logits)
        for (int i = keep; i < n_ids; i++) m->seq_ids[m->seq_len++] = ids[i];
    free(ids);
    if (!logits) { *status = 2; return NULL; }
    double t_prompt = now_sec() - t0;

    size_t out_cap = 65536, out_n = 0;
    char *out_txt = (char *)malloc(out_cap);
    int n_gen = 0;
    double t1 = now_sec();

    // m->seq_len follows the cache through the generator; the last token handed out is not in the
    // cache (the next request re-reads it as part of its prompt — no need to compute it now)
    // with a reasoning effort the reply starts inside <think>: thoughts until </think>, then the answer;
    // the blank lines at the start of each are left out
    int thinking = tok_thinks(tk), lead = thinking;
    size_t r_cap = 4096, r_n = 0;
    char *r_txt = thinking ? (char *)malloc(r_cap) : NULL;
    gen_t gen;
    gen_init(&gen, m, sp, tk, m->seq_ids, &m->seq_len, logits, max_tokens);
    for (int i = 0; i < max_tokens; i++) {
        int next = gen_next(&gen);
        if (next < 0 || tok_is_stop(tk, next)) break;
        n_gen++;
        if (thinking && next == tk->think_end) { thinking = 0; lead = 1; continue; }
        int tn = tok_text(tk, next, tbuf, sizeof(tbuf));
        const char *tp = tbuf;
        if (lead) {
            while (tn > 0 && (*tp == ' ' || *tp == '\n' || *tp == '\r' || *tp == '\t')) { tp++; tn--; }
            if (tn > 0) lead = 0;
        }
        if (tn > 0) {
            char **dst = thinking ? &r_txt : &out_txt;
            size_t *dn = thinking ? &r_n : &out_n, *dc = thinking ? &r_cap : &out_cap;
            if (*dst && *dn + tn + 1 > *dc) {
                char *nb = (char *)realloc(*dst, *dc * 2);
                if (nb) { *dst = nb; *dc *= 2; }
            }
            if (*dst && *dn + tn + 1 <= *dc) {
                memcpy(*dst + *dn, tp, tn);
                *dn += tn;
            }
            if (stream) {
                json_escape(tp, tn, ebuf, sizeof(ebuf));
                int cn = snprintf(chunk, sizeof(chunk),
                    "data: {\"id\":\"chatcmpl-fg\",\"object\":\"chat.completion.chunk\",\"model\":\"%s\","
                    "\"choices\":[{\"index\":0,\"delta\":{\"%s\":\"%s\"},"
                    "\"finish_reason\":null}]}\n\n", e->jname, thinking ? "reasoning_content" : "content", ebuf);
                if (cn >= (int)sizeof(chunk)) cn = (int)sizeof(chunk) - 1;
                if (send_all(stream_sock, chunk, cn) != 0) { // client disconnected
                    free(out_txt); free(r_txt); *status = 3; return NULL;
                }
            }
        }
    }
    gen.pending = -1;                  // see above: not put into the cache
    if (gen.qi < gen.qn) gen_finish(&gen);
    double t_gen = now_sec() - t1;
    printf("[%s] done: prompt %.1fs (%.1f t/s, %d reused) | gen %d tok @ %.2f t/s",
           e->name, t_prompt, (n_ids - keep) / (t_prompt > 0 ? t_prompt : 1), keep,
           n_gen, n_gen / (t_gen > 0 ? t_gen : 1));
    if (gen.n_steps > 0) printf(" | speculative %d/%d accepted", gen.n_accepted, gen.n_drafted);
    printf("\n");

    out_txt[out_n] = 0;
    if (r_txt) {
        while (r_n > 0 && (r_txt[r_n - 1] == ' ' || r_txt[r_n - 1] == '\n' || r_txt[r_n - 1] == '\r' ||
                           r_txt[r_n - 1] == '\t')) r_n--;
        r_txt[r_n] = 0;
        if (out_reasoning && r_n > 0) *out_reasoning = r_txt;
        else free(r_txt);
    }
    *out_prompt_toks = n_ids;
    *out_gen_toks = n_gen;
    return out_txt;
}

// --- /v1/chat/completions: single mode, parallel (all models) or chain (layers) ---

// refinement message between chain stages
static const char CHAIN_REFINE_MSG[] =
    "The assistant message above is a draft answer to my request. "
    "Improve it: fix any mistakes, fill in anything missing, and reply with only the final answer.";

static void handle_chat_multi(sock_t s, engine_t *engs, int n_eng, const char *body) {
    msg_t msgs[64];
    int n_msgs = parse_messages(body, msgs, 64);
    if (n_msgs <= 0) {
        http_reply(s, 400, "application/json",
                   "{\"error\":\"missing or invalid messages\"}", 39);
        return;
    }
    int max_tokens = json_int(body, "max_tokens", 1024, 1, 1 << 24);   // run_engine caps it at the context
    int stream = json_bool(body, "stream", 0);

    // reasoning effort (OpenAI's field): for models that have one (Qwen 4); without it, the --think setting
    const char *effort = g_think;
    {
        char ev[32] = {0};
        const char *f = json_field(body, "reasoning_effort");
        if (f && *f != 'n') {   // null = not set
            if (*f == '"') json_string(f, ev, sizeof(ev));
            effort = think_value(ev);
            if (!effort) {
                static const char err[] = "{\"error\":\"reasoning_effort must be off, low, high or xhigh\"}";
                http_reply(s, 400, "application/json", err, (int)sizeof(err) - 1);
                for (int i = 0; i < n_msgs; i++) { free(msgs[i].content); free(msgs[i].reasoning); }
                return;
            }
        }
    }

    // sampling: temperature<=0 (the default) means greedy — any request that does not pass temperature
    // gets exactly the same deterministic behaviour as before
    sampler_t smp;
    smp.temp    = (float)json_number(body, "temperature", 0.0);
    smp.top_p   = (float)json_number(body, "top_p", 0.95);
    smp.top_k   = json_int(body, "top_k", 40, 0, 1 << 30);
    smp.repeat_penalty = (float)json_number(body, "repeat_penalty", 1.1);
    smp.repeat_last_n  = json_int(body, "repeat_last_n", 64, 0, 1 << 30);
    smp.cand    = NULL;   // run_engine sets the selected model's workspace
    if (smp.temp < 0.0f) smp.temp = 0.0f;
    double seed = json_number(body, "seed", -1.0);
    if (seed >= 0.0) {
        // (uint64_t) of a double ≥ 2^64 is undefined: keep it to the largest double below that
        smp.rng = seed < 18446744073709549568.0 ? (uint64_t)seed : 18446744073709549568ULL;
    } else {
#ifdef _WIN32
        LARGE_INTEGER ctr; QueryPerformanceCounter(&ctr);
        smp.rng = (uint64_t)ctr.QuadPart;
#else
        struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
        smp.rng = (uint64_t)ts.tv_nsec ^ ((uint64_t)ts.tv_sec << 32);
#endif
    }
    if (smp.rng == 0) smp.rng = 0x9E3779B97F4A7C15ULL;

    char want[128] = {0}, mode[32] = {0};
    const char *f;
    if ((f = json_field(body, "model")) != NULL && *f == '"') json_string(f, want, sizeof(want));
    if ((f = json_field(body, "mode"))  != NULL && *f == '"') json_string(f, mode, sizeof(mode));
    // mode via the model field too — for OpenAI clients that cannot pass extra fields
    if (!mode[0] && (strcmp(want, "parallel") == 0 || strcmp(want, "chain") == 0 ||
                     strcmp(want, "layers") == 0 || strcmp(want, "loop") == 0)) {
        strcpy(mode, want);
        want[0] = 0;
    }
    int m_par = (strcmp(mode, "parallel") == 0) && n_eng > 1;
    int m_chn = (strcmp(mode, "chain") == 0 || strcmp(mode, "layers") == 0 ||
                 strcmp(mode, "pipeline") == 0) && n_eng > 1;
    // loop: the refinement chain repeated for several rounds — works even with one model (self-refinement)
    int m_loop = (strcmp(mode, "loop") == 0) && n_eng >= 1;
    int rounds = json_int(body, "rounds", 2, 1, 8);

    // engine selection for single mode: match the name, otherwise the first one (for OpenAI client compatibility)
    engine_t *sel = &engs[0];
    if (want[0]) {
        for (int i = 0; i < n_eng; i++)
            if (strcmp(engs[i].name, want) == 0 || strstr(engs[i].name, want) != NULL) {
                sel = &engs[i];
                break;
            }
    }

    char *texts[MAX_STAGES] = {0};
    const char *tnames[MAX_STAGES] = {0};
    int n_texts = 0, sum_p = 0, sum_g = 0;
    int status = 0, pt = 0, gt = 0;
    const char *resp_model = "fastgguf";
    char *reasoning = NULL;   // single mode: the reply's thoughts, returned as "reasoning_content"
    sock_t ss = SOCK_INVALID;

    if (stream) {
        char hdr[512];
        int hn = snprintf(hdr, sizeof(hdr),
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
            "Cache-Control: no-cache\r\n%sConnection: close\r\n\r\n", g_cors_hdr);
        if (send_all(s, hdr, hn) != 0) goto done_free;
        ss = s;
    }

    if (m_par) {
        // every model answers the same question — run sequentially (the CPU is fully busy for each model)
        resp_model = "parallel";
        for (int i = 0; i < n_eng; i++) {
            char *t = run_engine(&engs[i], msgs, n_msgs, max_tokens, ss, engs[i].name, &smp, effort,
                                 &status, &pt, &gt, NULL);
            if (!t) {
                if (status == 3) goto done_free;
                t = dupstr("[error: prompt too long or generation failed]");
            }
            texts[n_texts] = t;
            tnames[n_texts] = engs[i].jname;
            n_texts++;
            if (pt > 0) sum_p += pt;
            if (gt > 0) sum_g += gt;
        }
    } else if (m_chn || m_loop) {
        // layers: a draft then sequential refinement — loop repeats the chain for several rounds
        resp_model = m_loop ? "loop" : "chain";
        int n_stages = m_loop ? n_eng * rounds : n_eng;
        if (n_stages > MAX_STAGES) n_stages = MAX_STAGES;
        char *draft = NULL;
        for (int i = 0; i < n_stages; i++) {
            engine_t *e = &engs[i % n_eng];
            msg_t cm[66];
            int cn = n_msgs;
            memcpy(cm, msgs, (size_t)n_msgs * sizeof(msg_t));
            if (draft) {
                strcpy(cm[cn].role, "assistant"); cm[cn].content = draft; cm[cn].reasoning = NULL; cn++;
                strcpy(cm[cn].role, "user");      cm[cn].content = (char *)CHAIN_REFINE_MSG; cm[cn].reasoning = NULL; cn++;
            }
            char label[192];
            snprintf(label, sizeof(label), "%s%s", e->name,
                     i == n_stages - 1 ? " (final)" : (i ? " (refine)" : " (draft)"));
            char *t = run_engine(e, cm, cn, max_tokens, ss, label, &smp, effort, &status, &pt, &gt, NULL);
            if (!t) {
                if (status == 3) goto done_free;
                break; // keep the last successful draft
            }
            texts[n_texts] = t;
            tnames[n_texts] = e->jname;
            n_texts++;
            sum_p += pt; sum_g += gt;
            // an empty draft does not replace the previous one — the next stage refines the last real text
            {
                const char *q = t;
                while (*q == ' ' || *q == '\n' || *q == '\r' || *q == '\t') q++;
                if (*q) draft = t;
            }
        }
        if (!n_texts) {
            if (!stream)
                http_reply(s, 500, "application/json", "{\"error\":\"generation failed\"}", 29);
            goto done_free;
        }
    } else {
        char *t = run_engine(sel, msgs, n_msgs, max_tokens, ss,
                             NULL, &smp, effort, &status, &pt, &gt, &reasoning);
        if (!t) {
            if (!stream) {
                if (status == 1)
                    http_reply(s, 400, "application/json",
                               "{\"error\":\"prompt too long for context\"}", 39);
                else
                    http_reply(s, 500, "application/json", "{\"error\":\"forward failed\"}", 26);
            }
            goto done_free;
        }
        texts[n_texts] = t;
        tnames[n_texts] = sel->jname;
        n_texts++;
        sum_p = pt; sum_g = gt;
        resp_model = sel->jname;
    }

    if (stream) {
        const char *done =
            "data: {\"id\":\"chatcmpl-fg\",\"object\":\"chat.completion.chunk\","
            "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n"
            "data: [DONE]\n\n";
        send_all(s, done, (int)strlen(done));
    } else {
        // every text escapes to at most 6 bytes per byte (\u00XX); in chain/loop mode the final stage
        // appears twice (in "stages" and in "choices"), so the longest text is counted once more
        // per text also its frame and the escaped model name (< 768)
        size_t rcap = 1024 + sizeof(sel->jname), maxlen = 0;
        for (int i = 0; i < n_texts; i++) {
            size_t L = strlen(texts[i]);
            rcap += L * 6 + 512 + sizeof(sel->jname);
            if (L > maxlen) maxlen = L;
        }
        if (m_chn || m_loop) rcap += maxlen * 6 + 512;
        if (reasoning) rcap += strlen(reasoning) * 6 + 64;
        char *resp = (char *)malloc(rcap);
        char *esc  = (char *)malloc(rcap);
        if (!resp || !esc) {
            free(resp); free(esc);
            http_reply(s, 500, "application/json", "{\"error\":\"out of memory\"}", 25);
            goto done_free;
        }
        int rn = 0;
        if (m_par) {
            buf_printf(resp, rcap, &rn,
                "{\"id\":\"chatcmpl-fg\",\"object\":\"chat.completion\",\"model\":\"parallel\",\"choices\":[");
            for (int i = 0; i < n_texts; i++) {
                json_escape(texts[i], (int)strlen(texts[i]), esc, (int)rcap);
                buf_printf(resp, rcap, &rn,
                    "%s{\"index\":%d,\"model\":\"%s\",\"message\":{\"role\":\"assistant\","
                    "\"content\":\"%s\"},\"finish_reason\":\"stop\"}",
                    i ? "," : "", i, tnames[i], esc);
            }
            buf_printf(resp, rcap, &rn,
                "],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d}}",
                sum_p, sum_g, sum_p + sum_g);
        } else if (m_chn || m_loop) {
            buf_printf(resp, rcap, &rn,
                "{\"id\":\"chatcmpl-fg\",\"object\":\"chat.completion\",\"model\":\"%s\",\"stages\":[",
                resp_model);
            for (int i = 0; i < n_texts; i++) {
                json_escape(texts[i], (int)strlen(texts[i]), esc, (int)rcap);
                buf_printf(resp, rcap, &rn,
                    "%s{\"model\":\"%s\",\"content\":\"%s\"}", i ? "," : "", tnames[i], esc);
            }
            // final answer = the last non-empty stage (a weak model may return empty text)
            int fin = n_texts - 1;
            while (fin > 0) {
                const char *q = texts[fin];
                while (*q == ' ' || *q == '\n' || *q == '\r' || *q == '\t') q++;
                if (*q) break;
                fin--;
            }
            json_escape(texts[fin], (int)strlen(texts[fin]), esc, (int)rcap);
            buf_printf(resp, rcap, &rn,
                "],\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"%s\"},"
                "\"finish_reason\":\"stop\"}],"
                "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d}}",
                esc, sum_p, sum_g, sum_p + sum_g);
        } else {
            json_escape(texts[0], (int)strlen(texts[0]), esc, (int)rcap);
            buf_printf(resp, rcap, &rn,
                "{\"id\":\"chatcmpl-fg\",\"object\":\"chat.completion\",\"model\":\"%s\","
                "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"%s\"",
                resp_model, esc);
            if (reasoning) {
                json_escape(reasoning, (int)strlen(reasoning), esc, (int)rcap);
                buf_printf(resp, rcap, &rn, ",\"reasoning_content\":\"%s\"", esc);
            }
            buf_printf(resp, rcap, &rn,
                "},\"finish_reason\":\"stop\"}],"
                "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d}}",
                sum_p, sum_g, sum_p + sum_g);
        }
        http_reply(s, 200, "application/json", resp, rn);
        free(resp);
        free(esc);
    }

done_free:
    free(reasoning);
    for (int i = 0; i < n_texts; i++) free(texts[i]);
    for (int i = 0; i < n_msgs; i++) { free(msgs[i].content); free(msgs[i].reasoning); }
}

// --- server loop (multiple models) ---
static int cmd_serve_multi(char **paths, int n_models, int port, int n_ctx) {
#ifdef _WIN32
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) { fprintf(stderr, "WSAStartup failed\n"); return 2; }
#else
    // a client that disconnects mid-reply (closing the browser tab while streaming) would make the
    // next send() raise SIGPIPE, which kills the process; ignored, send() returns -1 (EPIPE) instead
    // and the reply is aborted like any other disconnect
    signal(SIGPIPE, SIG_IGN);
#endif
    static engine_t engs[MAX_MODELS];
    if (n_models > MAX_MODELS) n_models = MAX_MODELS;
    for (int i = 0; i < n_models; i++) {
        printf("loading model %d/%d: %s\n", i + 1, n_models, paths[i]);
        if (engine_load(&engs[i], paths[i], n_ctx) != 0) return 2;
        // duplicate names — add a numeric suffix
        for (int j = 0; j < i; j++)
            if (strcmp(engs[j].name, engs[i].name) == 0) {
                size_t L = strlen(engs[i].name);
                snprintf(engs[i].name + L, sizeof(engs[i].name) - L, "-%d", i + 1);
                break;
            }
        json_escape(engs[i].name, (int)strlen(engs[i].name), engs[i].jname, (int)sizeof(engs[i].jname));
    }

    setvbuf(stdout, NULL, _IONBF, 0); // immediate logs
    const char *api_key = getenv("FASTGGUF_API_KEY"); // optional
    if (api_key && !*api_key) api_key = NULL;          // set but empty: no key (it would accept "Bearer ")

    // CORS: off unless asked for (see g_cors_hdr); the value goes into a header, so no line breaks
    const char *cors = getenv("FASTGGUF_CORS");
    g_cors_hdr[0] = 0;
    if (cors && *cors) {
        if (strpbrk(cors, "\r\n") || strlen(cors) > 200) {
            fprintf(stderr, "FASTGGUF_CORS ignored (contains a line break or is too long)\n");
            cors = NULL;
        } else {
            snprintf(g_cors_hdr, sizeof(g_cors_hdr),
                     "Access-Control-Allow-Origin: %s\r\n"
                     "Access-Control-Allow-Headers: Content-Type, Authorization\r\n", cors);
        }
    } else cors = NULL;

    // listen address: this computer only by default — the API has no key unless FASTGGUF_API_KEY is
    // set. FASTGGUF_HOST=0.0.0.0 opens it to the whole network (or the IPv4 address of one interface)
    const char *host = getenv("FASTGGUF_HOST");
    if (!host || !*host) host = "127.0.0.1";
    uint32_t ip = (uint32_t)inet_addr(host);
    if (ip == (uint32_t)INADDR_NONE) {
        fprintf(stderr, "bad FASTGGUF_HOST '%s' (an IPv4 address such as 127.0.0.1 or 0.0.0.0)\n", host);
        return 2;
    }
    int local_only = (ntohl(ip) >> 24) == 127;

    sock_t srv = socket(AF_INET, SOCK_STREAM, 0);
    if (srv == SOCK_INVALID) { fprintf(stderr, "socket failed\n"); return 2; }
    int opt = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, (const char *)&opt, sizeof(opt));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = ip;
    addr.sin_port = htons((uint16_t)port);
    if (bind(srv, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        fprintf(stderr, "bind failed on %s:%d (port already in use, or not an address of this computer?)\n",
                host, port);
        return 2;
    }
    listen(srv, 8);

    printf("\n=== fastgguf server (multi-model) ===\n");
    printf("  models :");
    for (int i = 0; i < n_models; i++) printf(" [%s]", engs[i].name);
    printf("\n");
    printf("  web UI : http://%s:%d/\n", local_only || ip == 0 ? "localhost" : host, port);
    if (local_only)
        printf("  API    : http://localhost:%d/v1/chat/completions (OpenAI-compatible) - this computer only"
               " (FASTGGUF_HOST=0.0.0.0 opens it to the network)\n", port);
    else
        printf("  API    : http://%s:%d/v1/chat/completions (OpenAI-compatible) - reachable from the network\n",
               ip == 0 ? "<your-ip>" : host, port);
    printf("  modes  : \"model\":\"<name>\" | \"mode\":\"parallel\" | \"mode\":\"chain\""
           " | \"mode\":\"loop\" (+\"rounds\":N)\n");
    printf("  auth   : %s\n", api_key ? "API key required (FASTGGUF_API_KEY)" : "open (set FASTGGUF_API_KEY to protect)");
    if (!local_only && !api_key)
        printf("  WARNING: open to the network without FASTGGUF_API_KEY - anyone who can reach this port can use it\n");
    printf("  cors   : %s\n", cors ? cors : "off (FASTGGUF_CORS=<origin> lets web pages from another site call the API)");
    printf("  ctx    : %d tokens/model | Ctrl+C to stop\n\n", n_ctx);

    // model list JSON (constant after loading)
    char models_json[4096];   // MAX_MODELS escaped names (< 768 each) + the frame
    int mj_n = 0;
    buf_printf(models_json, sizeof(models_json), &mj_n, "{\"object\":\"list\",\"data\":[");
    for (int i = 0; i < n_models; i++)
        buf_printf(models_json, sizeof(models_json), &mj_n,
                   "%s{\"id\":\"%s\",\"object\":\"model\"}", i ? "," : "", engs[i].jname);
    buf_printf(models_json, sizeof(models_json), &mj_n, "]}");

    size_t req_cap = 1 << 20; // 1MB request size limit
    char *req = (char *)malloc(req_cap);

    for (;;) {
        sock_t c = accept(srv, NULL, NULL);
        if (c == SOCK_INVALID) continue;
        opt = 1;
        setsockopt(c, IPPROTO_TCP, TCP_NODELAY, (const char *)&opt, sizeof(opt));
        sock_set_timeouts(c, REQ_RECV_MS, REQ_SEND_MS);

        // read the headers then the body according to Content-Length — all of it within
        // REQ_DEADLINE_S, so a client sending a byte now and then cannot hold the server either
        size_t got = 0;
        char *body = NULL;
        size_t need_total = 0;
        int stalled = 0, too_big = 0, bad_len = 0;
        double t_req = now_sec();
        while (got < req_cap - 1) {
            if (now_sec() - t_req > REQ_DEADLINE_S) { stalled = 1; break; }
            int r = (int)recv(c, req + got, (int)(req_cap - 1 - got), 0);
            if (r < 0) { stalled = 1; break; }   // timed out (or a socket error)
            if (r == 0) break;                   // the client closed its side: use what arrived
            got += r;
            req[got] = 0;
            if (!body) {
                char *hdr_end = strstr(req, "\r\n\r\n");
                if (hdr_end) {
                    body = hdr_end + 4;
                    // header names are case-insensitive ("Content-length" from some clients was
                    // missed and the body cut short), and only the header lines are searched
                    uint64_t clen = 0;
                    int cl_ok = http_content_length(req, (size_t)(hdr_end - req), &clen);
                    if (cl_ok < 0) { bad_len = 1; break; }
                    if (clen >= req_cap || (size_t)(body - req) + (size_t)clen >= req_cap) { too_big = 1; break; }
                    need_total = (size_t)(body - req) + (size_t)clen;
                }
            }
            if (body && got >= need_total) break;
        }
        if (!body && got >= req_cap - 1) too_big = 1;   // the headers alone fill the buffer
        // nothing, or an incomplete request that stopped arriving: drop it without a reply (after a
        // timeout the socket may not be usable on Windows anyway)
        if (got == 0 || stalled) { sock_close(c); continue; }
        if (bad_len) {
            static const char bad_len_msg[] = "{\"error\":\"invalid Content-Length\"}";
            http_reply(c, 400, "application/json", bad_len_msg, (int)sizeof(bad_len_msg) - 1);
            sock_close(c);
            continue;
        }
        if (too_big) {   // used to be processed cut off at 1 MB
            static const char too_big_msg[] = "{\"error\":\"request too large (limit 1 MB)\"}";
            http_reply(c, 413, "application/json", too_big_msg, (int)sizeof(too_big_msg) - 1);
            // closing with unread data would reset the connection and the client might never see the
            // reply: say "no more from here" and read what is still arriving for a moment
            shutdown(c, 1);   // 1 = SHUT_WR / SD_SEND
            sock_set_timeouts(c, 1000, 1000);
            for (double t_end = now_sec() + 3.0; now_sec() < t_end; )
                if (recv(c, req, (int)req_cap, 0) <= 0) break;
            sock_close(c);
            continue;
        }
        req[got] = 0;

        // request line
        char method[8] = {0}, url[256] = {0};
        sscanf(req, "%7s %255s", method, url);

        if (strcmp(method, "OPTIONS") == 0) {
            http_reply(c, 200, "text/plain", "", 0);
        } else if (strcmp(method, "GET") == 0 && strcmp(url, "/") == 0) {
            http_reply(c, 200, "text/html; charset=utf-8", INDEX_HTML, (int)sizeof(INDEX_HTML) - 1);
        } else if ((strcmp(method, "GET") == 0 && strcmp(url, "/v1/models") == 0) ||
                   (strcmp(method, "POST") == 0 && strcmp(url, "/v1/chat/completions") == 0 && body)) {
            // the API (the model list too, as with OpenAI) needs the key when one is set
            size_t hlen = body ? (size_t)(body - 4 - req) : got;
            if (api_key && !http_auth_ok(req, hlen, api_key)) {
                static const char bad_key[] = "{\"error\":\"invalid api key\"}";
                http_reply(c, 401, "application/json", bad_key, (int)sizeof(bad_key) - 1);
            } else if (method[0] == 'G') {
                http_reply(c, 200, "application/json", models_json, mj_n);
            } else {
                handle_chat_multi(c, engs, n_models, body);
            }
        } else {
            http_reply(c, 404, "application/json", "{\"error\":\"not found\"}", 21);
        }
        sock_close(c);
    }
    return 0;
}

static void common_init(int *argc, char ***argv) {
#ifdef _WIN32
#ifdef PROCESS_POWER_THROTTLING_EXECUTION_SPEED
    // Windows 11 puts a process that waits a long time (the server in accept) into efficiency mode
    // (EcoQoS), especially on battery — slowing compute ~3x. Explicitly ask not to be throttled
    PROCESS_POWER_THROTTLING_STATE pts;
    memset(&pts, 0, sizeof(pts));
    pts.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
    pts.ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
    pts.StateMask = 0;
    SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &pts, sizeof(pts));
#endif
    SetConsoleOutputCP(CP_UTF8); // print UTF-8 (e.g. Arabic) correctly
    char **u8argv = utf8_argv(argc);
    if (u8argv) *argv = u8argv;
#else
    (void)argc; (void)argv;
#endif
    fp16_init();
}

// is someone there to answer a question? (not when started by a script, a service or a pipe)
static int is_interactive(void) {
#ifdef _WIN32
    DWORD mode;
    return GetConsoleMode(GetStdHandle(STD_INPUT_HANDLE), &mode) && GetConsoleMode(GetStdHandle(STD_OUTPUT_HANDLE), &mode);
#else
    return isatty(0) && isatty(1);
#endif
}

// --device ask: list the CPU and the GPUs and let the user pick
static const char *device_menu(const gpudev_t *devs, int n) {
    static char choice[8];
    int best = gpu_best(devs, n, 0);
    printf("\nWhere should the model run?\n");
    print_cpu("  c: ");
    for (int i = 0; i < n; i++) gpu_print_device("  ", i, &devs[i]);
    gpu_report_missing(devs, n);
    for (;;) {
        printf("Type c or a number, or just press Enter for automatic (%s%s): ",
               best >= 0 ? "the faster of the CPU and " : "CPU", best >= 0 ? devs[best].name : "");
        fflush(stdout);
        char *line = read_line();
        if (!line) { printf("\n"); return "auto"; }
        char *p = line;
        while (*p == ' ') p++;
        size_t len = strlen(p);
        while (len && p[len - 1] == ' ') p[--len] = 0;
        const char *r = NULL;
        if (len == 0 || strcmp(p, "auto") == 0) r = "auto";
        else if (strcmp(p, "c") == 0 || strcmp(p, "C") == 0 || strcmp(p, "cpu") == 0) r = "cpu";
        else if (strcmp(p, "gpu") == 0) r = "gpu";
        else if (is_index(p) && atoi(p) < n) { snprintf(choice, sizeof(choice), "%d", atoi(p)); r = choice; }
        free(line);
        if (r) return r;
    }
}

// takes "--device <value>" out of the arguments (so the rest is parsed as before) and sets g_device.
// Returns 1 for a value that cannot be used: running somewhere else than asked would go unnoticed
static int device_arg(int *argc, char **argv) {
    const char *v = NULL;
    for (int i = 1; i < *argc; ) {
        if (strcmp(argv[i], "--device") != 0) { i++; continue; }
        if (i + 1 >= *argc) { printf("missing value for --device (auto, cpu, gpu, a GPU number or ask)\n"); return 1; }
        v = argv[i + 1];
        *argc -= 2;
        for (int j = i; j < *argc; j++) argv[j] = argv[j + 2];
        argv[*argc] = NULL;
    }
    if (!v) return 0;
    int ask = strcmp(v, "ask") == 0;
    if (strcmp(v, "auto") == 0 || strcmp(v, "cpu") == 0) { g_device = v; return 0; }
    if (!ask && strcmp(v, "gpu") != 0 && !is_index(v)) {
        printf("unknown --device %s (auto, cpu, gpu, a GPU number from \"fastgguf gpu\", or ask)\n", v);
        return 1;
    }
    // the variables already answer the question; without a terminal nobody can
    if (ask && (getenv("FASTGGUF_GPU") || getenv("FASTGGUF_GPU_DEVICE") || !is_interactive())) return 0;

    gpudev_t devs[16];
    int n = cl_load_runtime() == 0 ? gpu_list_devices(devs, 16) : 0;
    if (ask) {
        if (n > 0) g_device = device_menu(devs, n);
        else {
            gpu_report_missing(NULL, 0);
            print_cpu("No usable GPU found - running on the CPU: ");
            g_device = "cpu";
        }
        return 0;
    }
    if (n == 0 || (is_index(v) && atoi(v) >= n)) {
        printf(n == 0 ? "--device %s: no usable GPU found (--device cpu runs on the CPU)\n"
                      : "--device %s: there is no such GPU. Available:\n", v);
        for (int i = 0; i < n; i++) gpu_print_device("  ", i, &devs[i]);
        gpu_report_missing(devs, n);
        return 1;
    }
    g_device = v;
    return 0;
}

// takes "--think <effort>" out of the arguments, like --device, and sets g_think. Returns 1 for an unknown value
static int think_arg(int *argc, char **argv) {
    for (int i = 1; i < *argc; ) {
        if (strcmp(argv[i], "--think") != 0) { i++; continue; }
        const char *v = i + 1 < *argc ? think_value(argv[i + 1]) : NULL;
        if (!v) {
            printf("--think needs off, low, high or xhigh\n");
            return 1;
        }
        g_think = v;
        *argc -= 2;
        for (int j = i; j < *argc; j++) argv[j] = argv[j + 2];
        argv[*argc] = NULL;
    }
    return 0;
}

#define THINK_HELP \
    "  think:  --think off (default) | low | high | xhigh   reasoning effort of models that have one (Qwen 4):\n" \
    "          with an effort the model thinks before it answers. Chat: /think <effort>; API: \"reasoning_effort\"\n"

#define DEVICE_HELP \
    "  device: --device auto (default: a discrete GPU if it is faster than the CPU, timed at load)\n" \
    "          --device cpu | gpu | <n> (GPU number from the \"gpu\" command) | ask (menu at start-up)\n"

// chat options after the path: positional [ctx] then --temp/--top-k/... — returns 0, or 1 on error
MAYBE_UNUSED static int parse_chat_args(char **argv, int from, int argc, int *ctx, int *max_tokens, sampler_t *smp) {
    for (int i = from; i < argc; i++) {
        const char *a = argv[i];
        if (a[0] != '-') { *ctx = atoi(a); continue; } // legacy positional [ctx]
        if (i + 1 >= argc) { printf("missing value for %s\n", a); return 1; }
        const char *v = argv[++i];
        if      (strcmp(a, "--temp") == 0)           smp->temp = (float)atof(v);
        else if (strcmp(a, "--top-k") == 0)          smp->top_k = atoi(v);
        else if (strcmp(a, "--top-p") == 0)          smp->top_p = (float)atof(v);
        else if (strcmp(a, "--repeat-penalty") == 0) smp->repeat_penalty = (float)atof(v);
        else if (strcmp(a, "--repeat-last-n") == 0)  smp->repeat_last_n = atoi(v);
        else if (strcmp(a, "--max-tokens") == 0)     *max_tokens = atoi(v);
        else if (strcmp(a, "--seed") == 0)           smp->rng = strtoull(v, NULL, 10);
        else if (strcmp(a, "--spec") == 0)           g_spec = atoi(v) < 0 ? 0 : atoi(v);
        else { printf("unknown option %s\n", a); return 1; }
    }
    if (*ctx < 64) *ctx = 64;
    return 0;
}

#define CHAT_OPTIONS_HELP \
    "chat options: --temp 1.0 (0 = greedy)  --top-k 64 (0 = off)  --top-p 0.95\n" \
    "              --repeat-penalty 1.0 (1 = off)  --repeat-last-n 64\n" \
    "              --max-tokens 512 (0 = until stop)  --seed N\n" \
    "              --spec 8 (most tokens guessed per step from the conversation, 0 = off)\n"

// defaults = Google's recommendation for Gemma (temp 1.0, top_k 64, top_p 0.95)
#define CHAT_SAMPLER_DEFAULTS { 1.0f, 0.95f, 1.0f, 64, 64, 0, NULL }

// sorts the arguments: numbers = port then context, everything else = model paths (up to MAX_MODELS)
static int parse_serve_args(char **argv, int from, int argc,
                            char **paths, int *port, int *ctx) {
    int n_models = 0, n_num = 0;
    for (int i = from; i < argc; i++) {
        char *end;
        long v = strtol(argv[i], &end, 10);
        if (argv[i][0] && *end == 0) {
            if (n_num++ == 0) *port = (int)v; else *ctx = (int)v;
        } else if (n_models < MAX_MODELS) {
            paths[n_models++] = argv[i];
        }
    }
    if (*ctx < 64) *ctx = 64;
    return n_models;
}

// Windows + OpenMP: when a command is done, flush its output and end the process right here
// instead of returning to the C runtime. While libgomp's worker threads still wait for work, the
// runtime's exit sometimes fails fast (exit code 0xC0000409 after "ALL TESTS PASSED"): 10 of 15
// self-tests on GitHub's Windows runners with mingw-w64 crt / winpthreads r777, 0 of 15 with
// OMP_NUM_THREADS=1 or with this. Nothing here registers atexit handlers, so nothing is skipped
static int fg_finish(int rc) {
#if defined(_WIN32) && defined(_OPENMP)
    fflush(NULL);
    TerminateProcess(GetCurrentProcess(), (UINT)rc);
#endif
    return rc;
}

#if defined(FG_BUILD_SERVER)

// server-only build: fastgguf-server.exe <model.gguf> [model2.gguf ...] [port] [ctx]
static int fg_body_server(int argc, char **argv) {
    common_init(&argc, &argv);
    if (device_arg(&argc, argv) != 0 || think_arg(&argc, argv) != 0) return 1;
    char *paths[MAX_MODELS];
    int port = 8080, ctx = 4096;
    if (argc == 2 && strcmp(argv[1], "gpu") == 0) return cmd_gpuinfo();
    int n_models = parse_serve_args(argv, 1, argc, paths, &port, &ctx);
    if (n_models == 0) {
        printf("Usage: fastgguf-server <model.gguf> [model2.gguf ... up to %d] [port] [ctx]\n"
               "       fastgguf-server gpu            list GPUs / check OpenCL support\n"
               "  defaults: port 8080, ctx 4096\n"
               DEVICE_HELP
               THINK_HELP
               "  GPU: uses a discrete NVIDIA/AMD GPU (OpenCL) when it generates faster than the CPU.\n"
               "       models bigger than VRAM are split: first layers on GPU, rest on CPU.\n"
               "       FASTGGUF_GPU=on|off|auto  FASTGGUF_GPU_DEVICE=<n>\n"
               "       FASTGGUF_GPU_MEM=<GB>     cap GPU weight memory (e.g. 14)\n"
               "       FASTGGUF_GPU_LAYERS=<n>   offload exactly n layers\n"
               "  KV:  FASTGGUF_KV=turbo   TurboQuant KV cache ~7x smaller (K4+V4; Qwen auto K8)\n"
               "       FASTGGUF_KV=turbo8|turbo4|turbo2   force K8+V4 / K4+V4 / K4+V2 (max squeeze)\n"
               "  multi-model request fields:\n"
               "    \"model\":\"<name>\"    route to one model\n"
               "    \"mode\":\"parallel\"   every model answers the same prompt\n"
               "    \"mode\":\"chain\"      layered: each model refines the previous answer\n"
               "    \"mode\":\"loop\"       chain repeated for N rounds (\"rounds\":2, works with 1 model)\n",
               MAX_MODELS);
        return 1;
    }
    return cmd_serve_multi(paths, n_models, port, ctx);
}

#endif
#if defined(FG_BUILD_CONSOLE)

// console build: fastgguf-console.exe <model.gguf> [ctx]  (or inspect/dump/selftest)
static int fg_body_console(int argc, char **argv) {
    common_init(&argc, &argv);
    if (device_arg(&argc, argv) != 0 || think_arg(&argc, argv) != 0) return 1;
    if (argc < 2) {
        printf("Usage: fastgguf-console <model.gguf> [ctx] [options]   terminal chat\n"
               "       fastgguf-console inspect <model.gguf>\n"
               "       fastgguf-console dump    <model.gguf>\n"
               "       fastgguf-console tokenize <model.gguf> [text]   token ids of the text (or stdin), no BOS\n"
               "       fastgguf-console selftest [model.gguf ...]      kernels; with models also their tokenizer\n"
               "       fastgguf-console gpu                    list GPUs / check OpenCL support\n"
               DEVICE_HELP
               THINK_HELP
               "  GPU: uses a discrete NVIDIA/AMD GPU (OpenCL) when it generates faster than the CPU.\n"
               "       models bigger than VRAM are split: first layers on GPU, rest on CPU.\n"
               "       FASTGGUF_GPU=on|off|auto  FASTGGUF_GPU_DEVICE=<n>\n"
               "       FASTGGUF_GPU_MEM=<GB>     cap GPU weight memory (e.g. 14)\n"
               "       FASTGGUF_GPU_LAYERS=<n>   offload exactly n layers\n"
               "  KV:  FASTGGUF_KV=turbo   TurboQuant KV cache ~7x smaller (K4+V4; Qwen auto K8)\n"
               "       FASTGGUF_KV=turbo8|turbo4|turbo2   force K8+V4 / K4+V4 / K4+V2 (max squeeze)\n"
               CHAT_OPTIONS_HELP);
        return 1;
    }
    if (strcmp(argv[1], "selftest") == 0) return cmd_selftest(argc, argv, 2);
    if (strcmp(argv[1], "gpu") == 0) return cmd_gpuinfo();
    if (strcmp(argv[1], "inspect") == 0 && argc > 2) return cmd_inspect(argv[2]);
    if (strcmp(argv[1], "dump") == 0 && argc > 2) return cmd_dump(argv[2]);
    if (strcmp(argv[1], "tokenize") == 0 && argc > 2) return cmd_tokenize(argv[2], argc, argv, 3);
    int ctx = 2048, max_tokens = 512;
    sampler_t smp = CHAT_SAMPLER_DEFAULTS;
    if (parse_chat_args(argv, 2, argc, &ctx, &max_tokens, &smp) != 0) return 1;
    return cmd_chat(argv[1], ctx, max_tokens, &smp);
}

#endif
#if defined(FG_BUILD_FULL)

static int fg_body_full(int argc, char **argv) {
    common_init(&argc, &argv);
    if (device_arg(&argc, argv) != 0 || think_arg(&argc, argv) != 0) return 1;

    if (argc < 2) {
        printf("Usage: fastgguf <chat|serve|inspect|dump|tokenize|gpu|selftest> <model.gguf> [...]\n"
               "  chat:  fastgguf chat model.gguf [ctx] [options]\n"
               "  serve: fastgguf serve model1.gguf [model2.gguf ...] [port 8080] [ctx 4096]\n"
               "  tokenize: fastgguf tokenize model.gguf [text]   token ids of the text (or stdin), no BOS\n"
               "  selftest: fastgguf selftest [model.gguf ...]    kernels; with models also their tokenizer\n"
               CHAT_OPTIONS_HELP
               DEVICE_HELP
               THINK_HELP
               "  GPU: FASTGGUF_GPU=on|off|auto  FASTGGUF_GPU_DEVICE=<n>  FASTGGUF_GPU_MEM=<GB>\n"
               "       FASTGGUF_GPU_LAYERS=<n>\n"
               "  KV:  FASTGGUF_KV=turbo|turbo8|turbo4|turbo2   TurboQuant KV cache\n");
        return 1;
    }
    if (strcmp(argv[1], "selftest") == 0) return cmd_selftest(argc, argv, 2);
    if (strcmp(argv[1], "gpu") == 0) return cmd_gpuinfo();
    if (argc < 3) { printf("missing model path\n"); return 1; }

    if (strcmp(argv[1], "chat") == 0) {
        int ctx = 2048, max_tokens = 512;
        sampler_t smp = CHAT_SAMPLER_DEFAULTS;
        if (parse_chat_args(argv, 3, argc, &ctx, &max_tokens, &smp) != 0) return 1;
        return cmd_chat(argv[2], ctx, max_tokens, &smp);
    }
    if (strcmp(argv[1], "serve") == 0) {
        char *paths[MAX_MODELS];
        int port = 8080, ctx = 4096;
        int n_models = parse_serve_args(argv, 2, argc, paths, &port, &ctx);
        if (n_models == 0) { printf("missing model path\n"); return 1; }
        return cmd_serve_multi(paths, n_models, port, ctx);
    }
    if (strcmp(argv[1], "inspect") == 0) return cmd_inspect(argv[2]);
    if (strcmp(argv[1], "dump") == 0) return cmd_dump(argv[2]);
    if (strcmp(argv[1], "tokenize") == 0) return cmd_tokenize(argv[2], argc, argv, 3);
    printf("unknown command %s\n", argv[1]);
    return 1;
}

#endif

// the entry points (main, or fg_main_*_<variant> in the portable build) end through fg_finish
#if defined(FG_BUILD_SERVER)
int FG_MAIN_SERVER(int argc, char **argv) { return fg_finish(fg_body_server(argc, argv)); }
#endif
#if defined(FG_BUILD_CONSOLE)
int FG_MAIN_CONSOLE(int argc, char **argv) { return fg_finish(fg_body_console(argc, argv)); }
#endif
#if defined(FG_BUILD_FULL)
int FG_MAIN_FULL(int argc, char **argv) { return fg_finish(fg_body_full(argc, argv)); }
#endif
