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
//   fastgguf tokenize model.gguf [text]
//   fastgguf gpu
//   fastgguf selftest [model.gguf ...]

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
#include <shellapi.h>
#include <io.h>
#include <fcntl.h>
#else
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#endif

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
    T_BF16 = 30,
};

static const char *type_name(uint32_t t) {
    switch (t) {
    case T_F32: return "F32";   case T_F16: return "F16";  case T_BF16: return "BF16";
    case T_Q4_0: return "Q4_0"; case T_Q4_1: return "Q4_1";
    case T_Q5_0: return "Q5_0"; case T_Q5_1: return "Q5_1"; case T_Q8_0: return "Q8_0";
    case T_Q2_K: return "Q2_K"; case T_Q3_K: return "Q3_K"; case T_Q4_K: return "Q4_K";
    case T_Q5_K: return "Q5_K"; case T_Q6_K: return "Q6_K";
    case T_IQ4_NL: return "IQ4_NL"; case T_IQ4_XS: return "IQ4_XS";
    default: { static char b[32]; snprintf(b, 32, "TYPE_%u", t); return b; }
    }
}

static int block_size_of(uint32_t t, uint64_t *elems, uint64_t *bytes) {
    switch (t) {
    case T_F32:  *elems = 1;   *bytes = 4;   return 0;
    case T_F16: case T_BF16: *elems = 1; *bytes = 2; return 0;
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

enum { KV_STR, KV_NUM, KV_INT_ARR, KV_STR_ARR };

typedef struct {
    char key[96];
    int kind;
    char *str;          // KV_STR
    double num;         // KV_NUM
    int *iarr;          // KV_INT_ARR
    size_t iarr_n;
    char **sarr;        // KV_STR_ARR
    size_t sarr_n;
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
// and it also works for files with tensor types this engine cannot run, such as I2_S)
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
            } else if (et == 4 || et == 5 || et == 7 || et == 0 || et == 1) {
                kv->kind = KV_INT_ARR;
                kv->iarr = (int *)malloc((n ? (size_t)n : 1) * sizeof(int));
                if (!kv->iarr) { r.err = 1; break; }
                kv->iarr_n = n;
                for (uint64_t j = 0; j < n && !r.err; j++)
                    kv->iarr[j] = (int)read_scalar(&r, et);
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

// quantize a float vector into Q8 blocks (once per MatVec, then every row reuses it)
static void quantize_q8(const float *x, q8_blk_t *out, int n) {
    int nb = n / 32;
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

static void dot_q6_K_q8k_x4(const uint8_t *row, const q8k_blk_t *const y[4], int nb, float out[4]) {
#if defined(__AVX2__)
    const __m256i m4 = _mm256_set1_epi8(0x0F), m3 = _mm256_set1_epi8(3);
    __m256 acc[4] = { _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps() };
    __m128 cac[4] = { _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps() };
    for (int b = 0; b < nb; b++) {
        const uint8_t *p = row + b * 210;
        const int8_t *sc = (const int8_t *)(p + 192);
        float d = FP16(rd_u16(p + 208));
        __m256i s0 = _mm256_setzero_si256(), s1 = s0, s2 = s0, s3 = s0;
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
#define Q6K_T(t, acc_i) acc_i = _mm256_add_epi32(acc_i, _mm256_madd_epi16(_mm256_maddubs_epi16(q[k], \
                _mm256_loadu_si256((const __m256i *)(y[t][b].qs + half * 128 + 32 * k))), sv));
                Q6K_T(0, s0) Q6K_T(1, s1) Q6K_T(2, s2) Q6K_T(3, s3)
#undef Q6K_T
            }
        }
        __m256i ss[4] = { s0, s1, s2, s3 };
        __m256i sc16 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)sc));
        for (int t = 0; t < 4; t++) {
            float dd = d * y[t][b].d;
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dd), _mm256_cvtepi32_ps(ss[t]), acc[t]);
            cac[t] = _mm_fmadd_ps(_mm_set1_ps(dd * 32.0f), _mm_cvtepi32_ps(q6_corr_vec(sc16, &y[t][b])), cac[t]);
        }
    }
    for (int t = 0; t < 4; t++) out[t] = hsum_ps(acc[t]) - hsum128_ps(cac[t]);
#else
    for (int t = 0; t < 4; t++) out[t] = dot_q6_K_q8k(row, y[t], nb);
#endif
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
static void dot_q32_q8_x4(uint32_t type, const uint8_t *row, const q8_blk_t *const y[4], int nb, float out[4]) {
#if defined(__AVX2__)
    int bb = type == T_Q8_0 ? 34 : type == T_Q4_0 ? 18 : 22;
    const __m256i f0 = _mm256_set1_epi8((char)0xF0), off8 = _mm256_set1_epi8(8);
    __m256 acc[4] = { _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps() };
    for (int b = 0; b < nb; b++) {
        const uint8_t *p = row + b * bb;
        __m256i bx;
        if (type == T_Q8_0)      bx = _mm256_loadu_si256((const __m256i *)(p + 2));
        else if (type == T_Q4_0) bx = _mm256_sub_epi8(nibbles32(p + 2), off8);
        else bx = _mm256_or_si256(nibbles32(p + 6), _mm256_andnot_si256(bytes_from_bits_32(p + 2), f0));
        __m256i ax = _mm256_sign_epi8(bx, bx);
        float d = FP16(rd_u16(p));
        for (int t = 0; t < 4; t++) {
            __m256i s = mul_sum_i8_pre(bx, ax, _mm256_loadu_si256((const __m256i *)y[t][b].qs));
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * y[t][b].d), _mm256_cvtepi32_ps(s), acc[t]);
        }
    }
    for (int t = 0; t < 4; t++) out[t] = hsum_ps(acc[t]);
#else
    for (int t = 0; t < 4; t++)
        out[t] = type == T_Q8_0 ? dot_q8_0_q8(row, y[t], nb)
               : type == T_Q4_0 ? dot_q4_0_q8(row, y[t], nb) : dot_q5_0_q8(row, y[t], nb);
#endif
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
// Control: FASTGGUF_GPU = auto (default: discrete GPU only) | on (integrated too) | off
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
#define CL_DEVICE_GLOBAL_MEM_SIZE     0x101F
#define CL_DEVICE_MAX_MEM_ALLOC_SIZE  0x1010
#define CL_DEVICE_HOST_UNIFIED_MEMORY 0x1035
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

// kernel source — dequantization copied verbatim from dequantize_row above
static const char *GPU_SRC =
"inline float h2f(__global const uchar *p){ return vload_half(0,(__global const half*)p); }\n"
"void sm4(int j, __global const uchar *q, uchar *sc, uchar *m){\n"
"  if(j<4){ *sc=q[j]&63; *m=q[j+4]&63; }\n"
"  else { *sc=(uchar)((q[j+4]&0xF)|((q[j-4]>>6)<<4)); *m=(uchar)((q[j+4]>>4)|((q[j]>>6)<<4)); }\n"
"}\n"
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
"__kernel void mv_q4_0(ARGS){ HEAD\n"
"  for(int b=lid;b<n;b+=WGS){ __global const uchar *p=w+b*18; float d=h2f(p); float s=0.f;\n"
"    for(int j=0;j<16;j++){ int q=p[2+j];\n"
"      s+=(float)((q&15)-8)*x[b*32+j]+(float)((q>>4)-8)*x[b*32+j+16]; }\n"
"    acc+=d*s; } TAIL }\n"
"__kernel void mv_q4_1(ARGS){ HEAD\n"
"  for(int b=lid;b<n;b+=WGS){ __global const uchar *p=w+b*20; float d=h2f(p), m=h2f(p+2); float s=0.f, sx=0.f;\n"
"    for(int j=0;j<16;j++){ int q=p[4+j]; float x0=x[b*32+j], x1=x[b*32+j+16];\n"
"      s+=(float)(q&15)*x0+(float)(q>>4)*x1; sx+=x0+x1; }\n"
"    acc+=d*s+m*sx; } TAIL }\n"
"__kernel void mv_q5_0(ARGS){ HEAD\n"
"  for(int b=lid;b<n;b+=WGS){ __global const uchar *p=w+b*22; float d=h2f(p);\n"
"    uint qh=(uint)p[2]|((uint)p[3]<<8)|((uint)p[4]<<16)|((uint)p[5]<<24); float s=0.f;\n"
"    for(int j=0;j<16;j++){ int q=p[6+j];\n"
"      int v0=(int)((q&15)|(((qh>>j)<<4)&16))-16; int v1=(int)((q>>4)|((qh>>(j+12))&16))-16;\n"
"      s+=(float)v0*x[b*32+j]+(float)v1*x[b*32+j+16]; }\n"
"    acc+=d*s; } TAIL }\n"
"__kernel void mv_q5_1(ARGS){ HEAD\n"
"  for(int b=lid;b<n;b+=WGS){ __global const uchar *p=w+b*24; float d=h2f(p), m=h2f(p+2);\n"
"    uint qh=(uint)p[4]|((uint)p[5]<<8)|((uint)p[6]<<16)|((uint)p[7]<<24); float s=0.f, sx=0.f;\n"
"    for(int j=0;j<16;j++){ int q=p[8+j]; float x0=x[b*32+j], x1=x[b*32+j+16];\n"
"      s+=(float)((q&15)|(((qh>>j)<<4)&16))*x0+(float)((q>>4)|((qh>>(j+12))&16))*x1; sx+=x0+x1; }\n"
"    acc+=d*s+m*sx; } TAIL }\n"
"__kernel void mv_q8_0(ARGS){ HEAD\n"
"  for(int b=lid;b<n;b+=WGS){ __global const uchar *p=w+b*34; float d=h2f(p);\n"
"    __global const char *q=(__global const char*)(p+2); float s=0.f;\n"
"    for(int j=0;j<32;j++) s+=(float)q[j]*x[b*32+j];\n"
"    acc+=d*s; } TAIL }\n"
"__kernel void mv_q4_K(ARGS){ HEAD\n"
"  for(int b=lid;b<n;b+=WGS){ __global const uchar *p=w+b*144; float d=h2f(p), dmin=h2f(p+2);\n"
"    __global const uchar *sc=p+4, *qs=p+16; int yb=b*256, is=0, qi=0;\n"
"    for(int j=0;j<256;j+=64){ uchar s1,m1,s2,m2; sm4(is,sc,&s1,&m1); sm4(is+1,sc,&s2,&m2);\n"
"      float t1=0.f,u1=0.f,t2=0.f,u2=0.f;\n"
"      for(int l=0;l<32;l++){ int q=qs[qi+l]; float x0=x[yb+j+l], x1=x[yb+j+l+32];\n"
"        t1+=(float)(q&15)*x0; u1+=x0; t2+=(float)(q>>4)*x1; u2+=x1; }\n"
"      acc+=d*(float)s1*t1-dmin*(float)m1*u1+d*(float)s2*t2-dmin*(float)m2*u2;\n"
"      qi+=32; is+=2; } } TAIL }\n"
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
"__kernel void mv_q6_K(ARGS){ HEAD\n"
"  for(int b=lid;b<n;b+=WGS){ __global const uchar *p=w+b*210;\n"
"    __global const uchar *ql=p, *qh=p+128; __global const char *sc=(__global const char*)(p+192);\n"
"    float d=h2f(p+208); int yb=b*256;\n"
"    for(int hf=0;hf<2;hf++){ int yo=yb+hf*128, qlo=hf*64, qho=hf*32, so=hf*8;\n"
"      for(int l=0;l<32;l++){ int is=l/16; int hv=qh[qho+l];\n"
"        int q1=(ql[qlo+l]&15)|(((hv>>0)&3)<<4); int q2=(ql[qlo+l+32]&15)|(((hv>>2)&3)<<4);\n"
"        int q3=(ql[qlo+l]>>4)|(((hv>>4)&3)<<4);  int q4=(ql[qlo+l+32]>>4)|(((hv>>6)&3)<<4);\n"
"        acc+=d*((float)sc[so+is]*(float)(q1-32)*x[yo+l]+(float)sc[so+is+2]*(float)(q2-32)*x[yo+l+32]\n"
"               +(float)sc[so+is+4]*(float)(q3-32)*x[yo+l+64]+(float)sc[so+is+6]*(float)(q4-32)*x[yo+l+96]); } } } TAIL }\n"
"__kernel void mv_iq4_nl(ARGS){ HEAD\n"
"  for(int b=lid;b<n;b+=WGS){ __global const uchar *p=w+b*18; float d=h2f(p); float s=0.f;\n"
"    for(int j=0;j<16;j++){ int q=p[2+j]; s+=IQ4NL[q&15]*x[b*32+j]+IQ4NL[q>>4]*x[b*32+j+16]; }\n"
"    acc+=d*s; } TAIL }\n";

static struct {
    int state;              // 0 not initialized yet, 1 ready, -1 disabled/unavailable
    cl_context ctx;
    cl_command_queue q;
    cl_kernel k[GK_COUNT];
    cl_mem xbuf, ybuf;
    size_t xcap, ycap;      // in bytes
    cl_ulong vram, max_alloc, budget;
    uint64_t used;
    int n_offloaded, n_skip_type, n_skip_mem;
    char name[100];
} g_gpu;

typedef struct { cl_device_id dev; char name[100]; cl_ulong mem; int unified; } gpudev_t;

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
            n++;
        }
    }
    return n;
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

// mode 0: normal (respects FASTGGUF_GPU) — mode 1: probe (ignores off and accepts integrated)
static void fg_gpu_init_ex(int mode) {
    if (g_gpu.state != 0) return;
    g_gpu.state = -1;

    const char *env = getenv("FASTGGUF_GPU");
    int force_on = mode == 1;
    if (mode == 0 && env) {
        if (!strcmp(env, "off") || !strcmp(env, "0") || !strcmp(env, "cpu") || !strcmp(env, "none"))
            return;
        if (!strcmp(env, "on") || !strcmp(env, "1") || !strcmp(env, "force") || !strcmp(env, "gpu"))
            force_on = 1;
    }
    const char *devenv = getenv("FASTGGUF_GPU_DEVICE");
    int want_idx = devenv ? atoi(devenv) : -1;
    if (want_idx >= 0) force_on = 1;

    if (cl_load_runtime() != 0) {
        if (force_on) fprintf(stderr, "[gpu] OpenCL runtime not found - staying on CPU\n");
        return;
    }
    gpudev_t devs[16];
    int n = gpu_list_devices(devs, 16);
    if (n == 0) {
        if (force_on) fprintf(stderr, "[gpu] no OpenCL GPU found - staying on CPU\n");
        return;
    }
    for (int i = 0; i < n; i++)
        printf("[gpu] device %d: %s (%s, %llu MB)\n", i, devs[i].name,
               devs[i].unified ? "integrated" : "discrete",
               (unsigned long long)(devs[i].mem >> 20));

    int pick = -1;
    if (want_idx >= 0 && want_idx < n) pick = want_idx;
    else {
        for (int i = 0; i < n; i++)     // preference: discrete GPU with the most memory
            if (!devs[i].unified && (pick < 0 || devs[i].mem > devs[pick].mem)) pick = i;
        if (pick < 0 && force_on)       // no discrete GPU — integrated only when explicitly requested
            for (int i = 0; i < n; i++)
                if (pick < 0 || devs[i].mem > devs[pick].mem) pick = i;
        if (pick < 0) {
            printf("[gpu] only integrated GPU found - staying on CPU (set FASTGGUF_GPU=on to use it)\n");
            return;
        }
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

static int fg_gpu_matvec_raw(cl_mem w, uint32_t type, uint64_t stride,
                             const float *x, float *out, int cols, int64_t rows) {
    int ki = gpu_kernel_for(type);
    int nb = gpu_nblocks(type, cols);
    if (ki < 0 || nb < 0) return -1;
    if (gpu_grow_buf(&g_gpu.xbuf, &g_gpu.xcap, (size_t)cols * 4, CL_MEM_READ_ONLY) != 0) return -1;
    if (gpu_grow_buf(&g_gpu.ybuf, &g_gpu.ycap, (size_t)rows * 4, CL_MEM_WRITE_ONLY) != 0) return -1;
    cl_kernel k = g_gpu.k[ki];
    cl_ulong st = stride;
    if (cl.EnqueueWriteBuffer(g_gpu.q, g_gpu.xbuf, 0, 0, (size_t)cols * 4, x, 0, NULL, NULL) != CL_SUCCESS) return -1;
    if (cl.SetKernelArg(k, 0, sizeof(cl_mem), &w) != CL_SUCCESS ||
        cl.SetKernelArg(k, 1, sizeof(cl_ulong), &st) != CL_SUCCESS ||
        cl.SetKernelArg(k, 2, sizeof(cl_mem), &g_gpu.xbuf) != CL_SUCCESS ||
        cl.SetKernelArg(k, 3, sizeof(cl_mem), &g_gpu.ybuf) != CL_SUCCESS ||
        cl.SetKernelArg(k, 4, sizeof(int), &nb) != CL_SUCCESS) return -1;
    size_t gws = (size_t)rows * GPU_WGS, lws = GPU_WGS;
    if (cl.EnqueueNDRangeKernel(g_gpu.q, k, 1, NULL, &gws, &lws, 0, NULL, NULL) != CL_SUCCESS) return -1;
    if (cl.EnqueueReadBuffer(g_gpu.q, g_gpu.ybuf, 1, 0, (size_t)rows * 4, out, 0, NULL, NULL) != CL_SUCCESS) return -1;
    return 0;
}

static int fg_gpu_matvec(tensor_t *t, const float *x, float *out) {
    int cols = (int)t->ne[0];
    int64_t rows = 1;
    for (int i = 1; i < t->n_dims; i++) rows *= (int64_t)t->ne[i];
    return fg_gpu_matvec_raw((cl_mem)t->gpu, t->type, row_stride(t->type, (uint64_t)cols),
                             x, out, cols, rows);
}

// console probe: fastgguf-console gpu — returns 0 if the GPU is actually ready
static int cmd_gpuinfo(void) {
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
// up to FG_FEW tokens (speculative decoding) take the single-token kernels instead of the GEMM:
// unpacking the rows for the GEMM costs more than it saves for so few tokens
#define FG_FEW 8
static q8_blk_t *g_bxq8;       // [FG_BATCH][max_cols/32 + 1]
static q8k_blk_t *g_bxq8k;     // [FG_BATCH][max_cols/256 + 1]
static int32_t *g_fewbsp;      // [FG_FEW][(max_cols/256 + 1) * 4] min-term sums for repacked Q4_K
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
        free(g_fewbsp);
    }
    g_max_cols = max_cols;
    g_scratch = (float **)malloc(nt * sizeof(float *));
    for (int i = 0; i < nt; i++) g_scratch[i] = (float *)malloc((size_t)max_cols * sizeof(float));
    g_xq8 = (q8_blk_t *)malloc(((size_t)max_cols / 32 + 1) * sizeof(q8_blk_t));
    g_xq8k = (q8k_blk_t *)malloc(((size_t)max_cols / 256 + 1) * sizeof(q8k_blk_t));
    g_bxq8 = (q8_blk_t *)malloc((size_t)FG_BATCH * ((size_t)max_cols / 32 + 1) * sizeof(q8_blk_t));
    g_bxq8k = (q8k_blk_t *)malloc((size_t)FG_BATCH * ((size_t)max_cols / 256 + 1) * sizeof(q8k_blk_t));
    g_fewbsp = (int32_t *)malloc((size_t)FG_FEW * ((size_t)max_cols / 256 + 1) * 4 * sizeof(int32_t));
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
        float *scr = g_scratch[omp_get_thread_num()];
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

// repack one tensor if it qualifies (Q4_K or Q4_0 matrix on the CPU, rows a multiple of 8); returns
// the bytes used
static uint64_t repack_tensor(tensor_t *t) {
    if (!t || t->rp || t->gpu || t->n_dims != 2 || t->ne[1] % 8) return 0;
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

// y = W·x for a repacked tensor
static void matvec_rp(const tensor_t *t, const float *x, float *out) {
    const int32_t *bsp = rp_quantize(t, x);
    int64_t ng = (int64_t)t->ne[1] / 8;
    #pragma omp parallel for schedule(guided, 4)
    for (int64_t g = 0; g < ng; g++) rp_dot_group(t, g, bsp, out + 8 * g);
}

static int matvec(tensor_t *t, const float *x, float *out);

// up to 4 matrices that read the same x (Q/K/V, FFN gate/up): the repacked ones of the same type run
// in one parallel loop, so x is quantized once, there is one fork/join instead of several, and the
// small K/V matrices share the threads with Q instead of running alone; the others go through matvec
static int matvec_multi(int n, tensor_t *const *t, const float *x, float *const *out) {
    tensor_t *f[4];
    float *fo[4];
    int nf = 0;
    for (int i = 0; i < n; i++) {
        if (!t[i]) continue;
        if (n <= 4 && t[i]->rp && (nf == 0 || (t[i]->ne[0] == f[0]->ne[0] && t[i]->type == f[0]->type))) {
            f[nf] = t[i]; fo[nf++] = out[i];
        } else if (matvec(t[i], x, out[i]) != 0) return -1;
    }
    if (nf == 0) return 0;
    const int32_t *bsp = rp_quantize(f[0], x);
    int64_t first[5] = { 0 };
    for (int i = 0; i < nf; i++) first[i + 1] = first[i] + (int64_t)f[i]->ne[1] / 8;
    #pragma omp parallel for schedule(guided, 4)
    for (int64_t gg = 0; gg < first[nf]; gg++) {
        int i = 0;
        while (gg >= first[i + 1]) i++;
        rp_dot_group(f[i], gg - first[i], bsp, fo[i] + 8 * (gg - first[i]));
    }
    return 0;
}

static int matvec(tensor_t *t, const float *x, float *out) {
    // weights uploaded to the GPU are multiplied there — any failure disables the GPU and continues on the CPU
    if (t->gpu && g_gpu.state == 1) {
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
    int nb32 = cols / 32;

    int fail = 0;

    // special path: Q4_0 two rows at a time
    if (use_q8 == ACT_Q8 && t->type == T_Q4_0) {
        int64_t pairs = rows / 2;
        #pragma omp parallel for schedule(guided, 16)
        for (int64_t pr = 0; pr < pairs; pr++) {
            int64_t r = pr * 2;
            prefetch_ahead(raw + (uint64_t)r * stride, 2 * stride);
            dot_q4_0_q8_x2(raw + (uint64_t)r * stride, raw + (uint64_t)(r + 1) * stride,
                           g_xq8, nb32, &out[r], &out[r + 1]);
        }
        if (rows & 1) out[rows - 1] = dot_q4_0_q8(raw + (uint64_t)(rows - 1) * stride, g_xq8, nb32);
        return 0;
    }

    #pragma omp parallel for schedule(guided, 32)
    for (int64_t r = 0; r < rows; r++) {
        prefetch_ahead(raw + (uint64_t)r * stride, stride);
        out[r] = dot_row(t->type, use_q8, raw + (uint64_t)r * stride, g_xq8, g_xq8k, x, cols, &fail);
    }
    if (fail) {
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

// pack the Q8_K activations of tokens 0..nb-1 (padded with zeros to a whole number of vectors)
// msz = 32 (Q4_K mins) or 16 (Q6_K offsets): size of the groups whose activation sums are needed
static void gemm_pack(const q8k_blk_t *xk, size_t sk, int nb, int cols, int msz) {
    int nbl = cols / 256, nk4 = cols / 4, ng = cols / msz, nvec = (nb + GV - 1) / GV;
    #pragma omp parallel for schedule(static)
    for (int c = 0; c < nvec; c++) {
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
    #pragma omp parallel for schedule(guided, 2)
    for (int64_t st = 0; st < nsteps; st++) {
        int th = omp_get_thread_num();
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

// pack Q8 activations: values as for the K-quants, plus per (vector, group, token) the scale xd
// (g_gyd) and xd·Σxq (g_gbs)
static void gemm_pack_q8(const q8_blk_t *xq, size_t s8, int nb, int cols) {
    int ng = cols / 32, nk4 = cols / 4, nvec = (nb + GV - 1) / GV;
    #pragma omp parallel for schedule(static)
    for (int c = 0; c < nvec; c++) {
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

// Y = W · X for a 32-block weight and nb ≥ GV tokens already quantized to Q8 (xq, stride s8)
static void gemm_q32(tensor_t *t, int cols, int64_t rows, const q8_blk_t *xq, size_t s8,
                     float *Y, int ldy, int nb) {
    uint64_t stride = row_stride(t->type, (uint64_t)cols);
    gemm_alloc(g_max_cols);
    gemm_pack_q8(xq, s8, nb, cols);
    int nvec = (nb + GV - 1) / GV, nbl = cols / 32;
    size_t qoff = (size_t)g_gemm_cols + 64, soff = (size_t)g_gemm_cols / 16 + 1;
    int64_t nsteps = (rows + GEMM_NR - 1) / GEMM_NR;
    #pragma omp parallel for schedule(guided, 2)
    for (int64_t st = 0; st < nsteps; st++) {
        int th = omp_get_thread_num();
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
#endif

// a few tokens through a repacked tensor: each group of 8 rows is read from memory once and
// multiplied with every token by the 8-row kernel while it is in cache — the same sums as matvec
static void matmul_rp_few(tensor_t *t, const float *X, int ldx, float *Y, int ldy, int nb) {
    int cols = (int)t->ne[0], q4k = t->type == T_Q4_K, nbk = q4k ? cols / 256 : cols / 32;
    int64_t ng = (int64_t)t->ne[1] / 8;
    size_t s8 = (size_t)g_max_cols / 32 + 1, sk = (size_t)g_max_cols / 256 + 1;
    for (int b = 0; b < nb; b++) {
        if (q4k) {
            quantize_q8k(X + (size_t)b * ldx, g_bxq8k + b * sk, cols);
            q4kx8_bsums(g_bxq8k + b * sk, nbk, g_fewbsp + (size_t)b * sk * 4);
        } else {
            quantize_q8(X + (size_t)b * ldx, g_bxq8 + b * s8, cols);
        }
    }
    #pragma omp parallel for schedule(guided, 4)
    for (int64_t g = 0; g < ng; g++) {
        float o[8];
        for (int b = 0; b < nb; b++) {
            if (q4k) dot_q4Kx8((const q4kx8_t *)t->rp + (size_t)g * nbk, g_bxq8k + b * sk,
                               g_fewbsp + (size_t)b * sk * 4, nbk, o);
            else     dot_q40x8((const q40x8_t *)t->rp + (size_t)g * nbk, g_bxq8 + b * s8, nbk, o);
            for (int i = 0; i < 8; i++) Y[(size_t)b * ldy + 8 * g + i] = o[i];
        }
    }
}

// Y[b·ldy + r] = dot(W[r], X[b·ldx ...]) for b < nb (nb ≤ FG_BATCH) — each weight row is loaded once
// and multiplied with all nb inputs while it is still in cache (prompt processing)
static int matmul(tensor_t *t, const float *X, int ldx, float *Y, int ldy, int nb) {
    if (nb == 1) return matvec(t, X, Y);
    if (t->gpu && g_gpu.state == 1) {
        for (int b = 0; b < nb; b++)
            if (matvec(t, X + (size_t)b * ldx, Y + (size_t)b * ldy) != 0) return -1;
        return 0;
    }
    if (t->rp && nb <= FG_FEW) { matmul_rp_few(t, X, ldx, Y, ldy, nb); return 0; }
    int cols = (int)t->ne[0];
    int64_t rows = 1;
    for (int i = 1; i < t->n_dims; i++) rows *= (int64_t)t->ne[i];
    uint64_t stride = row_stride(t->type, (uint64_t)cols);
    const uint8_t *raw = t->data;
    int kind = type_uses_q8(t->type, cols);
    size_t s8 = (size_t)g_max_cols / 32 + 1, sk = (size_t)g_max_cols / 256 + 1;
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < nb; b++)
        quantize_act(kind, X + (size_t)b * ldx, g_bxq8 + b * s8, g_bxq8k + b * sk, cols);
#if defined(__AVX2__)
    // Q4_K / Q6_K with a real batch: unpack each row once, int8 GEMM with dpbusd (a few tokens
    // go to the tiles below instead)
    if (kind == ACT_Q8K && (t->type == T_Q4_K || t->type == T_Q6_K) && nb > FG_FEW) {
        gemm_kquant(t, cols, rows, g_bxq8k, sk, Y, ldy, nb);
        return 0;
    }
    if (kind == ACT_Q8 && gemm_q32_type(t->type) && nb > FG_FEW) {
        gemm_q32(t, cols, rows, g_bxq8, s8, Y, ldy, nb);
        return 0;
    }
#endif
    // no integer kernel: dequantize the row once, then plain float dots with every input
    int deq = kind == ACT_F32 && t->type != T_F32 && t->type != T_F16 && t->type != T_BF16;
    int fail = 0;
    if (deq) {
        #pragma omp parallel for schedule(static)
        for (int64_t r = 0; r < rows; r++) {
            float *scr = g_scratch[omp_get_thread_num()];
            if (dequantize_row(t->type, raw + (uint64_t)r * stride, scr, cols) != 0) { fail = 1; continue; }
            for (int b = 0; b < nb; b++)
                Y[(size_t)b * ldy + r] = dot_f32v(scr, X + (size_t)b * ldx, cols);
        }
    } else if (nb <= FG_FEW) {
        // a few tokens (speculative decoding): row by row like matvec, with the same prefetching
        // (the step is memory-bound), and every token multiplied while the row is in cache
        int x4k = kind == ACT_Q8K && (t->type == T_Q4_K || t->type == T_Q6_K);
        int x4q = kind == ACT_Q8 && (t->type == T_Q8_0 || t->type == T_Q4_0 || t->type == T_Q5_0);
        #pragma omp parallel for schedule(guided, 32)
        for (int64_t r = 0; r < rows; r++) {
            const uint8_t *rb = raw + (uint64_t)r * stride;
            prefetch_ahead(rb, stride);
            int b = 0;
            for (; (x4k || x4q) && b + 4 <= nb; b += 4) {
                float o[4];
                if (x4k) {
                    const q8k_blk_t *yk[4] = { g_bxq8k + b * sk, g_bxq8k + (b + 1) * sk,
                                               g_bxq8k + (b + 2) * sk, g_bxq8k + (b + 3) * sk };
                    if (t->type == T_Q4_K) dot_q4_K_q8k_x4(rb, yk, cols / 256, o);
                    else                   dot_q6_K_q8k_x4(rb, yk, cols / 256, o);
                } else {
                    const q8_blk_t *yq[4] = { g_bxq8 + b * s8, g_bxq8 + (b + 1) * s8,
                                              g_bxq8 + (b + 2) * s8, g_bxq8 + (b + 3) * s8 };
                    dot_q32_q8_x4(t->type, rb, yq, cols / 32, o);
                }
                for (int i = 0; i < 4; i++) Y[(size_t)(b + i) * ldy + r] = o[i];
            }
            for (; b < nb; b++)
                Y[(size_t)b * ldy + r] = dot_row(t->type, kind, rb, g_bxq8 + b * s8, g_bxq8k + b * sk,
                                                 X + (size_t)b * ldx, cols, &fail);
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
        #pragma omp parallel for schedule(static)
        for (int64_t blk = 0; blk < nblk; blk++) {
            int64_t r0 = blk * RB, r1 = r0 + RB < rows ? r0 + RB : rows;
            for (int b0 = 0; b0 < nb; b0 += TT) {
                int b1 = b0 + TT < nb ? b0 + TT : nb;
                for (int64_t r = r0; r < r1; r++) {
                    const uint8_t *rb = raw + (uint64_t)r * stride;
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
                    } else if (x4q) {
                        for (; b + 4 <= b1; b += 4) {
                            const q8_blk_t *yq[4] = { g_bxq8 + b * s8, g_bxq8 + (b + 1) * s8,
                                                      g_bxq8 + (b + 2) * s8, g_bxq8 + (b + 3) * s8 };
                            float o[4];
                            dot_q32_q8_x4(t->type, rb, yq, cols / 32, o);
                            for (int i = 0; i < 4; i++) Y[(size_t)(b + i) * ldy + r] = o[i];
                        }
                    }
                    for (; b < b1; b++)
                        Y[(size_t)b * ldy + r] = dot_row(t->type, kind, rb, g_bxq8 + b * s8, g_bxq8k + b * sk,
                                                         X + (size_t)b * ldx, cols, &fail);
                }
            }
        }
    }
    if (fail) {
        fprintf(stderr, "matmul: unsupported type %s in %s\n", type_name(t->type), t->name);
        return -1;
    }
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
//   neox=1: halves (Gemma/Qwen)   neox=0: adjacent pairs (Llama/Mistral)
// freq_scale: linear position scaling (1/factor) — large Gemma 3 models use it on global layers
static void apply_rope(float *x, int total, int pos, int head_dim, int n_rot,
                       double base, double freq_scale, const float *freq_factors, int neox) {
    int half = n_rot / 2;
    // the angles depend only on the position and the pair index, not on the head: compute once
    float cs[512], sn[512];
    if (half > 512) half = 512;
    for (int j = 0; j < half; j++) {
        double theta = (double)pos * freq_scale / pow(base, (double)(2 * j) / (double)n_rot);
        if (freq_factors) theta /= (double)freq_factors[j];
        cs[j] = (float)cos(theta);
        sn[j] = (float)sin(theta);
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
enum { TMPL_GEMMA, TMPL_CHATML, TMPL_MISTRAL, TMPL_LLAMA3, TMPL_GEMMA4 };
static const char *tmpl_names[] = { "gemma", "chatml", "mistral", "llama3", "gemma4" };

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
    const int *ttype;    // tokenizer.ggml.token_type (may be NULL)
    size_t ttype_n;
    uint16_t byte_cp[256];   // BPE: byte → codepoint (GPT-2 map)
    int16_t  cp_byte[512];   // BPE: codepoint → byte (or -1)
    // BPE with tokenizer.ggml.merges, as llama.cpp does it (without merges: greedy longest match)
    int has_merges;
    int pre;                 // PRE_*: how text is cut into words first (tokenizer.ggml.pre)
    int ignore_merges;       // Llama 3: a word that is a token as a whole is that token
    uint64_t *mkey, *mval;   // merge table: (left << 32 | right) → (rank << 32 | merged), open addressing
    size_t mcap, n_merges;   // mcap: power of 2; empty slots hold MERGE_EMPTY
    int byte_sym[256];       // byte → the token of its GPT-2 character (-1: none)
    int *user;               // USER_DEFINED tokens, longest first: matched in the text before anything else
    int n_user;
} tok_t;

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

// --- unicode table begin ---
// generated by tools/gen_unicode_table.py from llama.cpp src/unicode-data.cpp: 1801 ranges
static const uint32_t ucd_ranges[1801] = {
    0x00000000, 0x00000908, 0x00000E00, 0x00002008, 0x00002104, 0x00002400, 0x00002504, 0x00002B00,
    0x00002C04, 0x00003002, 0x00003A04, 0x00003C00, 0x00003F04, 0x00004101, 0x00005B04, 0x00005E00,
    0x00005F04, 0x00006000, 0x00006101, 0x00007B04, 0x00007C00, 0x00007D04, 0x00007E00, 0x00008508,
    0x00008600, 0x0000A008, 0x0000A104, 0x0000A200, 0x0000A704, 0x0000A800, 0x0000AA01, 0x0000AB04,
    0x0000AC00, 0x0000B202, 0x0000B400, 0x0000B501, 0x0000B604, 0x0000B800, 0x0000B902, 0x0000BA01,
    0x0000BB04, 0x0000BC02, 0x0000BF04, 0x0000C001, 0x0000D700, 0x0000D801, 0x0000F700, 0x0000F801,
    0x0002C200, 0x0002C601, 0x0002D200, 0x0002E001, 0x0002E500, 0x0002EC01, 0x0002ED00, 0x0002EE01,
    0x0002EF00, 0x00037001, 0x00037500, 0x00037601, 0x00037800, 0x00037A01, 0x00037E04, 0x00037F01,
    0x00038000, 0x00038601, 0x00038704, 0x00038801, 0x00038B00, 0x00038C01, 0x00038D00, 0x00038E01,
    0x0003A200, 0x0003A301, 0x0003F600, 0x0003F701, 0x00048200, 0x00048A01, 0x00053000, 0x00053101,
    0x00055700, 0x00055901, 0x00055A04, 0x00056001, 0x00058904, 0x00058B00, 0x0005BE04, 0x0005BF00,
    0x0005C004, 0x0005C100, 0x0005C304, 0x0005C400, 0x0005C604, 0x0005C700, 0x0005D001, 0x0005EB00,
    0x0005EF01, 0x0005F304, 0x0005F500, 0x00060904, 0x00060B00, 0x00060C04, 0x00060E00, 0x00061B04,
    0x00061C00, 0x00061D04, 0x00062001, 0x00064B00, 0x00066002, 0x00066A04, 0x00066E01, 0x00067000,
    0x00067101, 0x0006D404, 0x0006D501, 0x0006D600, 0x0006E501, 0x0006E700, 0x0006EE01, 0x0006F002,
    0x0006FA01, 0x0006FD00, 0x0006FF01, 0x00070004, 0x00070E00, 0x00071001, 0x00071100, 0x00071201,
    0x00073000, 0x00074D01, 0x0007A600, 0x0007B101, 0x0007B200, 0x0007C002, 0x0007CA01, 0x0007EB00,
    0x0007F401, 0x0007F600, 0x0007F704, 0x0007FA01, 0x0007FB00, 0x00080001, 0x00081600, 0x00081A01,
    0x00081B00, 0x00082401, 0x00082500, 0x00082801, 0x00082900, 0x00083004, 0x00083F00, 0x00084001,
    0x00085900, 0x00085E04, 0x00085F00, 0x00086001, 0x00086B00, 0x00087001, 0x00088800, 0x00088901,
    0x00088F00, 0x0008A001, 0x0008CA00, 0x00090401, 0x00093A00, 0x00093D01, 0x00093E00, 0x00095001,
    0x00095100, 0x00095801, 0x00096200, 0x00096404, 0x00096602, 0x00097004, 0x00097101, 0x00098100,
    0x00098501, 0x00098D00, 0x00098F01, 0x00099100, 0x00099301, 0x0009A900, 0x0009AA01, 0x0009B100,
    0x0009B201, 0x0009B300, 0x0009B601, 0x0009BA00, 0x0009BD01, 0x0009BE00, 0x0009CE01, 0x0009CF00,
    0x0009DC01, 0x0009DE00, 0x0009DF01, 0x0009E200, 0x0009E602, 0x0009F001, 0x0009F200, 0x0009F402,
    0x0009FA00, 0x0009FC01, 0x0009FD04, 0x0009FE00, 0x000A0501, 0x000A0B00, 0x000A0F01, 0x000A1100,
    0x000A1301, 0x000A2900, 0x000A2A01, 0x000A3100, 0x000A3201, 0x000A3400, 0x000A3501, 0x000A3700,
    0x000A3801, 0x000A3A00, 0x000A5901, 0x000A5D00, 0x000A5E01, 0x000A5F00, 0x000A6602, 0x000A7000,
    0x000A7201, 0x000A7500, 0x000A7604, 0x000A7700, 0x000A8501, 0x000A8E00, 0x000A8F01, 0x000A9200,
    0x000A9301, 0x000AA900, 0x000AAA01, 0x000AB100, 0x000AB201, 0x000AB400, 0x000AB501, 0x000ABA00,
    0x000ABD01, 0x000ABE00, 0x000AD001, 0x000AD100, 0x000AE001, 0x000AE200, 0x000AE602, 0x000AF004,
    0x000AF100, 0x000AF901, 0x000AFA00, 0x000B0501, 0x000B0D00, 0x000B0F01, 0x000B1100, 0x000B1301,
    0x000B2900, 0x000B2A01, 0x000B3100, 0x000B3201, 0x000B3400, 0x000B3501, 0x000B3A00, 0x000B3D01,
    0x000B3E00, 0x000B5C01, 0x000B5E00, 0x000B5F01, 0x000B6200, 0x000B6602, 0x000B7000, 0x000B7101,
    0x000B7202, 0x000B7800, 0x000B8301, 0x000B8400, 0x000B8501, 0x000B8B00, 0x000B8E01, 0x000B9100,
    0x000B9201, 0x000B9600, 0x000B9901, 0x000B9B00, 0x000B9C01, 0x000B9D00, 0x000B9E01, 0x000BA000,
    0x000BA301, 0x000BA500, 0x000BA801, 0x000BAB00, 0x000BAE01, 0x000BBA00, 0x000BD001, 0x000BD100,
    0x000BE602, 0x000BF300, 0x000C0501, 0x000C0D00, 0x000C0E01, 0x000C1100, 0x000C1201, 0x000C2900,
    0x000C2A01, 0x000C3A00, 0x000C3D01, 0x000C3E00, 0x000C5801, 0x000C5B00, 0x000C5D01, 0x000C5E00,
    0x000C6001, 0x000C6200, 0x000C6602, 0x000C7000, 0x000C7704, 0x000C7802, 0x000C7F00, 0x000C8001,
    0x000C8100, 0x000C8404, 0x000C8501, 0x000C8D00, 0x000C8E01, 0x000C9100, 0x000C9201, 0x000CA900,
    0x000CAA01, 0x000CB400, 0x000CB501, 0x000CBA00, 0x000CBD01, 0x000CBE00, 0x000CDD01, 0x000CDF00,
    0x000CE001, 0x000CE200, 0x000CE602, 0x000CF000, 0x000CF101, 0x000CF300, 0x000D0401, 0x000D0D00,
    0x000D0E01, 0x000D1100, 0x000D1201, 0x000D3B00, 0x000D3D01, 0x000D3E00, 0x000D4E01, 0x000D4F00,
    0x000D5401, 0x000D5700, 0x000D5802, 0x000D5F01, 0x000D6200, 0x000D6602, 0x000D7900, 0x000D7A01,
    0x000D8000, 0x000D8501, 0x000D9700, 0x000D9A01, 0x000DB200, 0x000DB301, 0x000DBC00, 0x000DBD01,
    0x000DBE00, 0x000DC001, 0x000DC700, 0x000DE602, 0x000DF000, 0x000DF404, 0x000DF500, 0x000E0101,
    0x000E3100, 0x000E3201, 0x000E3400, 0x000E4001, 0x000E4700, 0x000E4F04, 0x000E5002, 0x000E5A04,
    0x000E5C00, 0x000E8101, 0x000E8300, 0x000E8401, 0x000E8500, 0x000E8601, 0x000E8B00, 0x000E8C01,
    0x000EA400, 0x000EA501, 0x000EA600, 0x000EA701, 0x000EB100, 0x000EB201, 0x000EB400, 0x000EBD01,
    0x000EBE00, 0x000EC001, 0x000EC500, 0x000EC601, 0x000EC700, 0x000ED002, 0x000EDA00, 0x000EDC01,
    0x000EE000, 0x000F0001, 0x000F0100, 0x000F0404, 0x000F1300, 0x000F1404, 0x000F1500, 0x000F2002,
    0x000F3400, 0x000F3A04, 0x000F3E00, 0x000F4001, 0x000F4800, 0x000F4901, 0x000F6D00, 0x000F8504,
    0x000F8600, 0x000F8801, 0x000F8D00, 0x000FD004, 0x000FD500, 0x000FD904, 0x000FDB00, 0x00100001,
    0x00102B00, 0x00103F01, 0x00104002, 0x00104A04, 0x00105001, 0x00105600, 0x00105A01, 0x00105E00,
    0x00106101, 0x00106200, 0x00106501, 0x00106700, 0x00106E01, 0x00107100, 0x00107501, 0x00108200,
    0x00108E01, 0x00108F00, 0x00109002, 0x00109A00, 0x0010A001, 0x0010C600, 0x0010C701, 0x0010C800,
    0x0010CD01, 0x0010CE00, 0x0010D001, 0x0010FB04, 0x0010FC01, 0x00124900, 0x00124A01, 0x00124E00,
    0x00125001, 0x00125700, 0x00125801, 0x00125900, 0x00125A01, 0x00125E00, 0x00126001, 0x00128900,
    0x00128A01, 0x00128E00, 0x00129001, 0x0012B100, 0x0012B201, 0x0012B600, 0x0012B801, 0x0012BF00,
    0x0012C001, 0x0012C100, 0x0012C201, 0x0012C600, 0x0012C801, 0x0012D700, 0x0012D801, 0x00131100,
    0x00131201, 0x00131600, 0x00131801, 0x00135B00, 0x00136004, 0x00136902, 0x00137D00, 0x00138001,
    0x00139000, 0x0013A001, 0x0013F600, 0x0013F801, 0x0013FE00, 0x00140004, 0x00140101, 0x00166D00,
    0x00166E04, 0x00166F01, 0x00168008, 0x00168101, 0x00169B04, 0x00169D00, 0x0016A001, 0x0016EB04,
    0x0016EE02, 0x0016F101, 0x0016F900, 0x00170001, 0x00171200, 0x00171F01, 0x00173200, 0x00173504,
    0x00173700, 0x00174001, 0x00175200, 0x00176001, 0x00176D00, 0x00176E01, 0x00177100, 0x00178001,
    0x0017B400, 0x0017D404, 0x0017D701, 0x0017D804, 0x0017DB00, 0x0017DC01, 0x0017DD00, 0x0017E002,
    0x0017EA00, 0x0017F002, 0x0017FA00, 0x00180004, 0x00180B00, 0x00181002, 0x00181A00, 0x00182001,
    0x00187900, 0x00188001, 0x00188500, 0x00188701, 0x0018A900, 0x0018AA01, 0x0018AB00, 0x0018B001,
    0x0018F600, 0x00190001, 0x00191F00, 0x00194404, 0x00194602, 0x00195001, 0x00196E00, 0x00197001,
    0x00197500, 0x00198001, 0x0019AC00, 0x0019B001, 0x0019CA00, 0x0019D002, 0x0019DB00, 0x001A0001,
    0x001A1700, 0x001A1E04, 0x001A2001, 0x001A5500, 0x001A8002, 0x001A8A00, 0x001A9002, 0x001A9A00,
    0x001AA004, 0x001AA701, 0x001AA804, 0x001AAE00, 0x001B0501, 0x001B3400, 0x001B4501, 0x001B4D00,
    0x001B5002, 0x001B5A04, 0x001B6100, 0x001B7D04, 0x001B7F00, 0x001B8301, 0x001BA100, 0x001BAE01,
    0x001BB002, 0x001BBA01, 0x001BE600, 0x001BFC04, 0x001C0001, 0x001C2400, 0x001C3B04, 0x001C4002,
    0x001C4A00, 0x001C4D01, 0x001C5002, 0x001C5A01, 0x001C7E04, 0x001C8001, 0x001C8900, 0x001C9001,
    0x001CBB00, 0x001CBD01, 0x001CC004, 0x001CC800, 0x001CD304, 0x001CD400, 0x001CE901, 0x001CED00,
    0x001CEE01, 0x001CF400, 0x001CF501, 0x001CF700, 0x001CFA01, 0x001CFB00, 0x001D0001, 0x001DC000,
    0x001E0001, 0x001F1600, 0x001F1801, 0x001F1E00, 0x001F2001, 0x001F4600, 0x001F4801, 0x001F4E00,
    0x001F5001, 0x001F5800, 0x001F5901, 0x001F5A00, 0x001F5B01, 0x001F5C00, 0x001F5D01, 0x001F5E00,
    0x001F5F01, 0x001F7E00, 0x001F8001, 0x001FB500, 0x001FB601, 0x001FBD00, 0x001FBE01, 0x001FBF00,
    0x001FC201, 0x001FC500, 0x001FC601, 0x001FCD00, 0x001FD001, 0x001FD400, 0x001FD601, 0x001FDC00,
    0x001FE001, 0x001FED00, 0x001FF201, 0x001FF500, 0x001FF601, 0x001FFD00, 0x00200008, 0x00200B00,
    0x00201004, 0x00202808, 0x00202A00, 0x00202F08, 0x00203004, 0x00204400, 0x00204504, 0x00205200,
    0x00205304, 0x00205F08, 0x00206000, 0x00207002, 0x00207101, 0x00207200, 0x00207402, 0x00207A00,
    0x00207D04, 0x00207F01, 0x00208002, 0x00208A00, 0x00208D04, 0x00208F00, 0x00209001, 0x00209D00,
    0x00210201, 0x00210300, 0x00210701, 0x00210800, 0x00210A01, 0x00211400, 0x00211501, 0x00211600,
    0x00211901, 0x00211E00, 0x00212401, 0x00212500, 0x00212601, 0x00212700, 0x00212801, 0x00212900,
    0x00212A01, 0x00212E00, 0x00212F01, 0x00213A00, 0x00213C01, 0x00214000, 0x00214501, 0x00214A00,
    0x00214E01, 0x00214F00, 0x00215002, 0x00218301, 0x00218502, 0x00218A00, 0x00230804, 0x00230C00,
    0x00232904, 0x00232B00, 0x00246002, 0x00249C00, 0x0024EA02, 0x00250000, 0x00276804, 0x00277602,
    0x00279400, 0x0027C504, 0x0027C700, 0x0027E604, 0x0027F000, 0x00298304, 0x00299900, 0x0029D804,
    0x0029DC00, 0x0029FC04, 0x0029FE00, 0x002C0001, 0x002CE500, 0x002CEB01, 0x002CEF00, 0x002CF201,
    0x002CF400, 0x002CF904, 0x002CFD02, 0x002CFE04, 0x002D0001, 0x002D2600, 0x002D2701, 0x002D2800,
    0x002D2D01, 0x002D2E00, 0x002D3001, 0x002D6800, 0x002D6F01, 0x002D7004, 0x002D7100, 0x002D8001,
    0x002D9700, 0x002DA001, 0x002DA700, 0x002DA801, 0x002DAF00, 0x002DB001, 0x002DB700, 0x002DB801,
    0x002DBF00, 0x002DC001, 0x002DC700, 0x002DC801, 0x002DCF00, 0x002DD001, 0x002DD700, 0x002DD801,
    0x002DDF00, 0x002E0004, 0x002E2F01, 0x002E3004, 0x002E5000, 0x002E5204, 0x002E5E00, 0x00300008,
    0x00300104, 0x00300400, 0x00300501, 0x00300702, 0x00300804, 0x00301200, 0x00301404, 0x00302000,
    0x00302102, 0x00302A00, 0x00303004, 0x00303101, 0x00303600, 0x00303802, 0x00303B01, 0x00303D04,
    0x00303E00, 0x00304101, 0x00309700, 0x00309D01, 0x0030A004, 0x0030A101, 0x0030FB04, 0x0030FC01,
    0x00310000, 0x00310501, 0x00313000, 0x00313101, 0x00318F00, 0x00319202, 0x00319600, 0x0031A001,
    0x0031C000, 0x0031F001, 0x00320000, 0x00322002, 0x00322A00, 0x00324802, 0x00325000, 0x00325102,
    0x00326000, 0x00328002, 0x00328A00, 0x0032B102, 0x0032C000, 0x00340001, 0x004DC000, 0x004E0001,
    0x00A48D00, 0x00A4D001, 0x00A4FE04, 0x00A50001, 0x00A60D04, 0x00A61001, 0x00A62002, 0x00A62A01,
    0x00A62C00, 0x00A64001, 0x00A66F00, 0x00A67304, 0x00A67400, 0x00A67E04, 0x00A67F01, 0x00A69E00,
    0x00A6A001, 0x00A6E602, 0x00A6F000, 0x00A6F204, 0x00A6F800, 0x00A71701, 0x00A72000, 0x00A72201,
    0x00A78900, 0x00A78B01, 0x00A7CB00, 0x00A7D001, 0x00A7D200, 0x00A7D301, 0x00A7D400, 0x00A7D501,
    0x00A7DA00, 0x00A7F201, 0x00A80200, 0x00A80301, 0x00A80600, 0x00A80701, 0x00A80B00, 0x00A80C01,
    0x00A82300, 0x00A83002, 0x00A83600, 0x00A84001, 0x00A87404, 0x00A87800, 0x00A88201, 0x00A8B400,
    0x00A8CE04, 0x00A8D002, 0x00A8DA00, 0x00A8F201, 0x00A8F804, 0x00A8FB01, 0x00A8FC04, 0x00A8FD01,
    0x00A8FF00, 0x00A90002, 0x00A90A01, 0x00A92600, 0x00A92E04, 0x00A93001, 0x00A94700, 0x00A95F04,
    0x00A96001, 0x00A97D00, 0x00A98401, 0x00A9B300, 0x00A9C104, 0x00A9CE00, 0x00A9CF01, 0x00A9D002,
    0x00A9DA00, 0x00A9DE04, 0x00A9E001, 0x00A9E500, 0x00A9E601, 0x00A9F002, 0x00A9FA01, 0x00A9FF00,
    0x00AA0001, 0x00AA2900, 0x00AA4001, 0x00AA4300, 0x00AA4401, 0x00AA4C00, 0x00AA5002, 0x00AA5A00,
    0x00AA5C04, 0x00AA6001, 0x00AA7700, 0x00AA7A01, 0x00AA7B00, 0x00AA7E01, 0x00AAB000, 0x00AAB101,
    0x00AAB200, 0x00AAB501, 0x00AAB700, 0x00AAB901, 0x00AABE00, 0x00AAC001, 0x00AAC100, 0x00AAC201,
    0x00AAC300, 0x00AADB01, 0x00AADE04, 0x00AAE001, 0x00AAEB00, 0x00AAF004, 0x00AAF201, 0x00AAF500,
    0x00AB0101, 0x00AB0700, 0x00AB0901, 0x00AB0F00, 0x00AB1101, 0x00AB1700, 0x00AB2001, 0x00AB2700,
    0x00AB2801, 0x00AB2F00, 0x00AB3001, 0x00AB5B00, 0x00AB5C01, 0x00AB6A00, 0x00AB7001, 0x00ABE300,
    0x00ABEB04, 0x00ABEC00, 0x00ABF002, 0x00ABFA00, 0x00AC0001, 0x00D7A400, 0x00D7B001, 0x00D7C700,
    0x00D7CB01, 0x00D7FC00, 0x00F90001, 0x00FA6E00, 0x00FA7001, 0x00FADA00, 0x00FB0001, 0x00FB0700,
    0x00FB1301, 0x00FB1800, 0x00FB1D01, 0x00FB1E00, 0x00FB1F01, 0x00FB2900, 0x00FB2A01, 0x00FB3700,
    0x00FB3801, 0x00FB3D00, 0x00FB3E01, 0x00FB3F00, 0x00FB4001, 0x00FB4200, 0x00FB4301, 0x00FB4500,
    0x00FB4601, 0x00FBB200, 0x00FBD301, 0x00FD3E04, 0x00FD4000, 0x00FD5001, 0x00FD9000, 0x00FD9201,
    0x00FDC800, 0x00FDF001, 0x00FDFC00, 0x00FE1004, 0x00FE1A00, 0x00FE3004, 0x00FE5300, 0x00FE5404,
    0x00FE6200, 0x00FE6304, 0x00FE6400, 0x00FE6804, 0x00FE6900, 0x00FE6A04, 0x00FE6C00, 0x00FE7001,
    0x00FE7500, 0x00FE7601, 0x00FEFD00, 0x00FF0104, 0x00FF0400, 0x00FF0504, 0x00FF0B00, 0x00FF0C04,
    0x00FF1002, 0x00FF1A04, 0x00FF1C00, 0x00FF1F04, 0x00FF2101, 0x00FF3B04, 0x00FF3E00, 0x00FF3F04,
    0x00FF4000, 0x00FF4101, 0x00FF5B04, 0x00FF5C00, 0x00FF5D04, 0x00FF5E00, 0x00FF5F04, 0x00FF6601,
    0x00FFBF00, 0x00FFC201, 0x00FFC800, 0x00FFCA01, 0x00FFD000, 0x00FFD201, 0x00FFD800, 0x00FFDA01,
    0x00FFDD00, 0x01000001, 0x01000C00, 0x01000D01, 0x01002700, 0x01002801, 0x01003B00, 0x01003C01,
    0x01003E00, 0x01003F01, 0x01004E00, 0x01005001, 0x01005E00, 0x01008001, 0x0100FB00, 0x01010004,
    0x01010300, 0x01010702, 0x01013400, 0x01014002, 0x01017900, 0x01018A02, 0x01018C00, 0x01028001,
    0x01029D00, 0x0102A001, 0x0102D100, 0x0102E102, 0x0102FC00, 0x01030001, 0x01032002, 0x01032400,
    0x01032D01, 0x01034102, 0x01034201, 0x01034A02, 0x01034B00, 0x01035001, 0x01037600, 0x01038001,
    0x01039E00, 0x01039F04, 0x0103A001, 0x0103C400, 0x0103C801, 0x0103D004, 0x0103D102, 0x0103D600,
    0x01040001, 0x01049E00, 0x0104A002, 0x0104AA00, 0x0104B001, 0x0104D400, 0x0104D801, 0x0104FC00,
    0x01050001, 0x01052800, 0x01053001, 0x01056400, 0x01056F04, 0x01057001, 0x01057B00, 0x01057C01,
    0x01058B00, 0x01058C01, 0x01059300, 0x01059401, 0x01059600, 0x01059701, 0x0105A200, 0x0105A301,
    0x0105B200, 0x0105B301, 0x0105BA00, 0x0105BB01, 0x0105BD00, 0x01060001, 0x01073700, 0x01074001,
    0x01075600, 0x01076001, 0x01076800, 0x01078001, 0x01078600, 0x01078701, 0x0107B100, 0x0107B201,
    0x0107BB00, 0x01080001, 0x01080600, 0x01080801, 0x01080900, 0x01080A01, 0x01083600, 0x01083701,
    0x01083900, 0x01083C01, 0x01083D00, 0x01083F01, 0x01085600, 0x01085704, 0x01085802, 0x01086001,
    0x01087700, 0x01087902, 0x01088001, 0x01089F00, 0x0108A702, 0x0108B000, 0x0108E001, 0x0108F300,
    0x0108F401, 0x0108F600, 0x0108FB02, 0x01090001, 0x01091602, 0x01091C00, 0x01091F04, 0x01092001,
    0x01093A00, 0x01093F04, 0x01094000, 0x01098001, 0x0109B800, 0x0109BC02, 0x0109BE01, 0x0109C002,
    0x0109D000, 0x0109D202, 0x010A0001, 0x010A0100, 0x010A1001, 0x010A1400, 0x010A1501, 0x010A1800,
    0x010A1901, 0x010A3600, 0x010A4002, 0x010A4900, 0x010A5004, 0x010A5900, 0x010A6001, 0x010A7D02,
    0x010A7F04, 0x010A8001, 0x010A9D02, 0x010AA000, 0x010AC001, 0x010AC800, 0x010AC901, 0x010AE500,
    0x010AEB02, 0x010AF004, 0x010AF700, 0x010B0001, 0x010B3600, 0x010B3904, 0x010B4001, 0x010B5600,
    0x010B5802, 0x010B6001, 0x010B7300, 0x010B7802, 0x010B8001, 0x010B9200, 0x010B9904, 0x010B9D00,
    0x010BA902, 0x010BB000, 0x010C0001, 0x010C4900, 0x010C8001, 0x010CB300, 0x010CC001, 0x010CF300,
    0x010CFA02, 0x010D0001, 0x010D2400, 0x010D3002, 0x010D3A00, 0x010E6002, 0x010E7F00, 0x010E8001,
    0x010EAA00, 0x010EAD04, 0x010EAE00, 0x010EB001, 0x010EB200, 0x010F0001, 0x010F1D02, 0x010F2701,
    0x010F2800, 0x010F3001, 0x010F4600, 0x010F5102, 0x010F5504, 0x010F5A00, 0x010F7001, 0x010F8200,
    0x010F8604, 0x010F8A00, 0x010FB001, 0x010FC502, 0x010FCC00, 0x010FE001, 0x010FF700, 0x01100301,
    0x01103800, 0x01104704, 0x01104E00, 0x01105202, 0x01107000, 0x01107101, 0x01107300, 0x01107501,
    0x01107600, 0x01108301, 0x0110B000, 0x0110BB04, 0x0110BD00, 0x0110BE04, 0x0110C200, 0x0110D001,
    0x0110E900, 0x0110F002, 0x0110FA00, 0x01110301, 0x01112700, 0x01113602, 0x01114004, 0x01114401,
    0x01114500, 0x01114701, 0x01114800, 0x01115001, 0x01117300, 0x01117404, 0x01117601, 0x01117700,
    0x01118301, 0x0111B300, 0x0111C101, 0x0111C504, 0x0111C900, 0x0111CD04, 0x0111CE00, 0x0111D002,
    0x0111DA01, 0x0111DB04, 0x0111DC01, 0x0111DD04, 0x0111E000, 0x0111E102, 0x0111F500, 0x01120001,
    0x01121200, 0x01121301, 0x01122C00, 0x01123804, 0x01123E00, 0x01123F01, 0x01124100, 0x01128001,
    0x01128700, 0x01128801, 0x01128900, 0x01128A01, 0x01128E00, 0x01128F01, 0x01129E00, 0x01129F01,
    0x0112A904, 0x0112AA00, 0x0112B001, 0x0112DF00, 0x0112F002, 0x0112FA00, 0x01130501, 0x01130D00,
    0x01130F01, 0x01131100, 0x01131301, 0x01132900, 0x01132A01, 0x01133100, 0x01133201, 0x01133400,
    0x01133501, 0x01133A00, 0x01133D01, 0x01133E00, 0x01135001, 0x01135100, 0x01135D01, 0x01136200,
    0x01140001, 0x01143500, 0x01144701, 0x01144B04, 0x01145002, 0x01145A04, 0x01145C00, 0x01145D04,
    0x01145E00, 0x01145F01, 0x01146200, 0x01148001, 0x0114B000, 0x0114C401, 0x0114C604, 0x0114C701,
    0x0114C800, 0x0114D002, 0x0114DA00, 0x01158001, 0x0115AF00, 0x0115C104, 0x0115D801, 0x0115DC00,
    0x01160001, 0x01163000, 0x01164104, 0x01164401, 0x01164500, 0x01165002, 0x01165A00, 0x01166004,
    0x01166D00, 0x01168001, 0x0116AB00, 0x0116B801, 0x0116B904, 0x0116BA00, 0x0116C002, 0x0116CA00,
    0x01170001, 0x01171B00, 0x01173002, 0x01173C04, 0x01173F00, 0x01174001, 0x01174700, 0x01180001,
    0x01182C00, 0x01183B04, 0x01183C00, 0x0118A001, 0x0118E002, 0x0118F300, 0x0118FF01, 0x01190700,
    0x01190901, 0x01190A00, 0x01190C01, 0x01191400, 0x01191501, 0x01191700, 0x01191801, 0x01193000,
    0x01193F01, 0x01194000, 0x01194101, 0x01194200, 0x01194404, 0x01194700, 0x01195002, 0x01195A00,
    0x0119A001, 0x0119A800, 0x0119AA01, 0x0119D100, 0x0119E101, 0x0119E204, 0x0119E301, 0x0119E400,
    0x011A0001, 0x011A0100, 0x011A0B01, 0x011A3300, 0x011A3A01, 0x011A3B00, 0x011A3F04, 0x011A4700,
    0x011A5001, 0x011A5100, 0x011A5C01, 0x011A8A00, 0x011A9A04, 0x011A9D01, 0x011A9E04, 0x011AA300,
    0x011AB001, 0x011AF900, 0x011B0004, 0x011B0A00, 0x011C0001, 0x011C0900, 0x011C0A01, 0x011C2F00,
    0x011C4001, 0x011C4104, 0x011C4600, 0x011C5002, 0x011C6D00, 0x011C7004, 0x011C7201, 0x011C9000,
    0x011D0001, 0x011D0700, 0x011D0801, 0x011D0A00, 0x011D0B01, 0x011D3100, 0x011D4601, 0x011D4700,
    0x011D5002, 0x011D5A00, 0x011D6001, 0x011D6600, 0x011D6701, 0x011D6900, 0x011D6A01, 0x011D8A00,
    0x011D9801, 0x011D9900, 0x011DA002, 0x011DAA00, 0x011EE001, 0x011EF300, 0x011EF704, 0x011EF900,
    0x011F0201, 0x011F0300, 0x011F0401, 0x011F1100, 0x011F1201, 0x011F3400, 0x011F4304, 0x011F5002,
    0x011F5A00, 0x011FB001, 0x011FB100, 0x011FC002, 0x011FD500, 0x011FFF04, 0x01200001, 0x01239A00,
    0x01240002, 0x01246F00, 0x01247004, 0x01247500, 0x01248001, 0x01254400, 0x012F9001, 0x012FF104,
    0x012FF300, 0x01300001, 0x01343000, 0x01344101, 0x01344700, 0x01440001, 0x01464700, 0x01680001,
    0x016A3900, 0x016A4001, 0x016A5F00, 0x016A6002, 0x016A6A00, 0x016A6E04, 0x016A7001, 0x016ABF00,
    0x016AC002, 0x016ACA00, 0x016AD001, 0x016AEE00, 0x016AF504, 0x016AF600, 0x016B0001, 0x016B3000,
    0x016B3704, 0x016B3C00, 0x016B4001, 0x016B4404, 0x016B4500, 0x016B5002, 0x016B5A00, 0x016B5B02,
    0x016B6200, 0x016B6301, 0x016B7800, 0x016B7D01, 0x016B9000, 0x016E4001, 0x016E8002, 0x016E9704,
    0x016E9B00, 0x016F0001, 0x016F4B00, 0x016F5001, 0x016F5100, 0x016F9301, 0x016FA000, 0x016FE001,
    0x016FE204, 0x016FE301, 0x016FE400, 0x01700001, 0x0187F800, 0x01880001, 0x018CD600, 0x018D0001,
    0x018D0900, 0x01AFF001, 0x01AFF400, 0x01AFF501, 0x01AFFC00, 0x01AFFD01, 0x01AFFF00, 0x01B00001,
    0x01B12300, 0x01B13201, 0x01B13300, 0x01B15001, 0x01B15300, 0x01B15501, 0x01B15600, 0x01B16401,
    0x01B16800, 0x01B17001, 0x01B2FC00, 0x01BC0001, 0x01BC6B00, 0x01BC7001, 0x01BC7D00, 0x01BC8001,
    0x01BC8900, 0x01BC9001, 0x01BC9A00, 0x01BC9F04, 0x01BCA000, 0x01D2C002, 0x01D2D400, 0x01D2E002,
    0x01D2F400, 0x01D36002, 0x01D37900, 0x01D40001, 0x01D45500, 0x01D45601, 0x01D49D00, 0x01D49E01,
    0x01D4A000, 0x01D4A201, 0x01D4A300, 0x01D4A501, 0x01D4A700, 0x01D4A901, 0x01D4AD00, 0x01D4AE01,
    0x01D4BA00, 0x01D4BB01, 0x01D4BC00, 0x01D4BD01, 0x01D4C400, 0x01D4C501, 0x01D50600, 0x01D50701,
    0x01D50B00, 0x01D50D01, 0x01D51500, 0x01D51601, 0x01D51D00, 0x01D51E01, 0x01D53A00, 0x01D53B01,
    0x01D53F00, 0x01D54001, 0x01D54500, 0x01D54601, 0x01D54700, 0x01D54A01, 0x01D55100, 0x01D55201,
    0x01D6A600, 0x01D6A801, 0x01D6C100, 0x01D6C201, 0x01D6DB00, 0x01D6DC01, 0x01D6FB00, 0x01D6FC01,
    0x01D71500, 0x01D71601, 0x01D73500, 0x01D73601, 0x01D74F00, 0x01D75001, 0x01D76F00, 0x01D77001,
    0x01D78900, 0x01D78A01, 0x01D7A900, 0x01D7AA01, 0x01D7C300, 0x01D7C401, 0x01D7CC00, 0x01D7CE02,
    0x01D80000, 0x01DA8704, 0x01DA8C00, 0x01DF0001, 0x01DF1F00, 0x01DF2501, 0x01DF2B00, 0x01E03001,
    0x01E06E00, 0x01E10001, 0x01E12D00, 0x01E13701, 0x01E13E00, 0x01E14002, 0x01E14A00, 0x01E14E01,
    0x01E14F00, 0x01E29001, 0x01E2AE00, 0x01E2C001, 0x01E2EC00, 0x01E2F002, 0x01E2FA00, 0x01E4D001,
    0x01E4EC00, 0x01E4F002, 0x01E4FA00, 0x01E7E001, 0x01E7E700, 0x01E7E801, 0x01E7EC00, 0x01E7ED01,
    0x01E7EF00, 0x01E7F001, 0x01E7FF00, 0x01E80001, 0x01E8C500, 0x01E8C702, 0x01E8D000, 0x01E90001,
    0x01E94400, 0x01E94B01, 0x01E94C00, 0x01E95002, 0x01E95A00, 0x01E95E04, 0x01E96000, 0x01EC7102,
    0x01ECAC00, 0x01ECAD02, 0x01ECB000, 0x01ECB102, 0x01ECB500, 0x01ED0102, 0x01ED2E00, 0x01ED2F02,
    0x01ED3E00, 0x01EE0001, 0x01EE0400, 0x01EE0501, 0x01EE2000, 0x01EE2101, 0x01EE2300, 0x01EE2401,
    0x01EE2500, 0x01EE2701, 0x01EE2800, 0x01EE2901, 0x01EE3300, 0x01EE3401, 0x01EE3800, 0x01EE3901,
    0x01EE3A00, 0x01EE3B01, 0x01EE3C00, 0x01EE4201, 0x01EE4300, 0x01EE4701, 0x01EE4800, 0x01EE4901,
    0x01EE4A00, 0x01EE4B01, 0x01EE4C00, 0x01EE4D01, 0x01EE5000, 0x01EE5101, 0x01EE5300, 0x01EE5401,
    0x01EE5500, 0x01EE5701, 0x01EE5800, 0x01EE5901, 0x01EE5A00, 0x01EE5B01, 0x01EE5C00, 0x01EE5D01,
    0x01EE5E00, 0x01EE5F01, 0x01EE6000, 0x01EE6101, 0x01EE6300, 0x01EE6401, 0x01EE6500, 0x01EE6701,
    0x01EE6B00, 0x01EE6C01, 0x01EE7300, 0x01EE7401, 0x01EE7800, 0x01EE7901, 0x01EE7D00, 0x01EE7E01,
    0x01EE7F00, 0x01EE8001, 0x01EE8A00, 0x01EE8B01, 0x01EE9C00, 0x01EEA101, 0x01EEA400, 0x01EEA501,
    0x01EEAA00, 0x01EEAB01, 0x01EEBC00, 0x01F10002, 0x01F10D00, 0x01FBF002, 0x01FBFA00, 0x02000001,
    0x02A6E000, 0x02A70001, 0x02B73A00, 0x02B74001, 0x02B81E00, 0x02B82001, 0x02CEA200, 0x02CEB001,
    0x02EBE100, 0x02EBF001, 0x02EE5E00, 0x02F80001, 0x02FA1E00, 0x03000001, 0x03134B00, 0x03135001,
    0x0323B000,
};
// --- unicode table end ---

// --- BPE pre-tokenizer: llama.cpp's unicode_regex_split for the regexes of tokenizer.ggml.pre ---

enum { PRE_DEFAULT, PRE_GPT2, PRE_LLAMA3, PRE_QWEN2 };
static const char *pre_names[] = { "default", "gpt2", "llama3", "qwen2" };

#define K_L  1   // \p{L}
#define K_N  2   // \p{N}
#define K_P  4   // \p{P}
#define K_WS 8   // \s
#define K_IN 16  // inside the piece being split (llama.cpp: flags != 0)
#define CP_OUT 0xFFFFFFFFu

// the class bits of a code point
static uint8_t ucd_class(uint32_t cp) {
    size_t lo = 0, hi = sizeof(ucd_ranges) / sizeof(ucd_ranges[0]);
    while (hi - lo > 1) {
        size_t mid = (lo + hi) / 2;
        if ((ucd_ranges[mid] >> 8) <= cp) lo = mid; else hi = mid;
    }
    return (uint8_t)(ucd_ranges[lo] & 0xFF);
}

// one code point like llama.cpp's unicode_cpt_from_utf8: only the lead byte and the continuation
// bytes are checked; a bad byte becomes U+FFFD
static size_t utf8_cpt(const uint8_t *s, size_t n, uint32_t *cp) {
    uint8_t c = s[0];
    if (!(c & 0x80)) { *cp = c; return 1; }
    if (!(c & 0x40)) goto bad;
    if (!(c & 0x20)) {
        if (n < 2 || (s[1] & 0xC0) != 0x80) goto bad;
        *cp = ((uint32_t)(c & 0x1F) << 6) | (s[1] & 0x3F);
        return 2;
    }
    if (!(c & 0x10)) {
        if (n < 3 || (s[1] & 0xC0) != 0x80 || (s[2] & 0xC0) != 0x80) goto bad;
        *cp = ((uint32_t)(c & 0x0F) << 12) | ((uint32_t)(s[1] & 0x3F) << 6) | (s[2] & 0x3F);
        return 3;
    }
    if (!(c & 0x08)) {
        if (n < 4 || (s[1] & 0xC0) != 0x80 || (s[2] & 0xC0) != 0x80 || (s[3] & 0xC0) != 0x80) goto bad;
        *cp = ((uint32_t)(c & 0x07) << 18) | ((uint32_t)(s[1] & 0x3F) << 12) | ((uint32_t)(s[2] & 0x3F) << 6) | (s[3] & 0x3F);
        return 4;
    }
bad:
    *cp = 0xFFFD;
    return 1;
}

static int utf8_put(uint32_t cp, uint8_t *o) {
    if (cp < 0x80) { o[0] = (uint8_t)cp; return 1; }
    if (cp < 0x800) { o[0] = (uint8_t)(0xC0 | (cp >> 6)); o[1] = (uint8_t)(0x80 | (cp & 0x3F)); return 2; }
    if (cp < 0x10000) {
        o[0] = (uint8_t)(0xE0 | (cp >> 12)); o[1] = (uint8_t)(0x80 | ((cp >> 6) & 0x3F)); o[2] = (uint8_t)(0x80 | (cp & 0x3F));
        return 3;
    }
    o[0] = (uint8_t)(0xF0 | ((cp >> 18) & 0x07)); o[1] = (uint8_t)(0x80 | ((cp >> 12) & 0x3F));
    o[2] = (uint8_t)(0x80 | ((cp >> 6) & 0x3F)); o[3] = (uint8_t)(0x80 | (cp & 0x3F));
    return 4;
}

typedef struct { int *v; int n, cap; } ivec_t;

static void ivec_push(ivec_t *a, int x) {
    if (a->n == a->cap) { a->cap = a->cap * 2 + 16; a->v = (int *)realloc(a->v, (size_t)a->cap * sizeof(int)); }
    a->v[a->n++] = x;
}

// the piece cp[.. end) being cut: every new word adds its end to out
typedef struct { const uint32_t *cp; const uint8_t *k; int end, prev; ivec_t *out; } cut_t;

static inline uint32_t cut_cp(const cut_t *c, int p) { return p < c->end ? c->cp[p] : CP_OUT; }
static inline uint8_t cut_fl(const cut_t *c, int p) { return p < c->end ? (uint8_t)(c->k[p] | K_IN) : 0; }
static int cut_add(cut_t *c, int e) {
    int len = e - c->prev;
    if (len > 0) ivec_push(c->out, e);
    c->prev = e;
    return len;
}

// llama.cpp's unicode_regex_split_custom_gpt2:
// 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)
static void split_gpt2(const uint32_t *cp, const uint8_t *k, int ini, int end, ivec_t *out) {
    cut_t c = { cp, k, end, ini, out };
    int pos = ini;
    while (pos < end) {
        uint32_t ch = cp[pos];
        uint8_t f = cut_fl(&c, pos);
        if (ch == '\'' && pos + 1 < end) {
            uint32_t n1 = cut_cp(&c, pos + 1);
            if (n1 == 's' || n1 == 't' || n1 == 'm' || n1 == 'd') { pos += cut_add(&c, pos + 2); continue; }
            if (pos + 2 < end) {
                uint32_t n2 = cut_cp(&c, pos + 2);
                if ((n1 == 'r' && n2 == 'e') || (n1 == 'v' && n2 == 'e') || (n1 == 'l' && n2 == 'l')) {
                    pos += cut_add(&c, pos + 3);
                    continue;
                }
            }
        }
        int sp = ch == ' ';
        uint8_t f2 = sp ? cut_fl(&c, pos + 1) : f;
        if (f2 & K_L) { // <space>?\p{L}+
            pos += sp;
            while (f2 & K_L) f2 = cut_fl(&c, ++pos);
            cut_add(&c, pos);
            continue;
        }
        if (f2 & K_N) { // <space>?\p{N}+
            pos += sp;
            while (f2 & K_N) f2 = cut_fl(&c, ++pos);
            cut_add(&c, pos);
            continue;
        }
        if (!(f2 & (K_WS | K_L | K_N)) && f2) { // <space>?[^\s\p{L}\p{N}]+
            pos += sp;
            while (!(f2 & (K_WS | K_L | K_N)) && f2) f2 = cut_fl(&c, ++pos);
            cut_add(&c, pos);
            continue;
        }
        int nws = 0;
        while (cut_fl(&c, pos + nws) & K_WS) nws++;
        if (nws > 1 && cut_cp(&c, pos + nws) != CP_OUT) { pos += nws - 1; cut_add(&c, pos); continue; } // \s+(?!\S)
        if (nws > 0) { pos += nws; cut_add(&c, pos); continue; }                                       // \s+
        cut_add(&c, ++pos);
    }
}

// llama.cpp's unicode_regex_split_custom_llama3 (digits = 3) and _qwen2 (digits = 1):
// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
static void split_llama3(const uint32_t *cp, const uint8_t *k, int ini, int end, int digits, ivec_t *out) {
    cut_t c = { cp, k, end, ini, out };
    int pos = ini;
    while (pos < end) {
        uint32_t ch = cp[pos];
        uint8_t f = cut_fl(&c, pos);
        // (no code point above ASCII lowercases to the letters looked for: ASCII lowercase is enough)
        if (ch == '\'' && pos + 1 < end) {
            uint32_t n1 = cut_cp(&c, pos + 1);
            if (n1 >= 'A' && n1 <= 'Z') n1 += 32;
            if (n1 == 's' || n1 == 't' || n1 == 'm' || n1 == 'd') { pos += cut_add(&c, pos + 2); continue; }
            if (pos + 2 < end) {
                uint32_t n2 = cut_cp(&c, pos + 2);
                if (n2 >= 'A' && n2 <= 'Z') n2 += 32;
                if ((n1 == 'r' && n2 == 'e') || (n1 == 'v' && n2 == 'e') || (n1 == 'l' && n2 == 'l')) {
                    pos += cut_add(&c, pos + 3);
                    continue;
                }
            }
        }
        // [^\r\n\p{L}\p{N}]?\p{L}+
        if (!(ch == '\r' || ch == '\n' || (f & K_N)) && ((f & K_L) || (cut_fl(&c, pos + 1) & K_L))) {
            pos++;
            while (cut_fl(&c, pos) & K_L) pos++;
            cut_add(&c, pos);
            continue;
        }
        // \p{N}{1,3} or \p{N}
        if (f & K_N) {
            int first = pos;
            while (cut_fl(&c, pos) & K_N) {
                if (++pos - first >= digits) { cut_add(&c, pos); first = pos; }
            }
            cut_add(&c, pos);
            continue;
        }
        // <space>?[^\s\p{L}\p{N}]+[\r\n]*
        int sp = ch == ' ';
        uint8_t f2 = sp ? cut_fl(&c, pos + 1) : f;
        if (!(f2 & (K_WS | K_L | K_N)) && f) {
            pos += sp;
            while (!(f2 & (K_WS | K_L | K_N)) && f2) f2 = cut_fl(&c, ++pos);
            while (cut_cp(&c, pos) == '\r' || cut_cp(&c, pos) == '\n') pos++;
            cut_add(&c, pos);
            continue;
        }
        int nws = 0, last_rn = 0;
        while (cut_fl(&c, pos + nws) & K_WS) {
            uint32_t c2 = cut_cp(&c, pos + nws);
            if (c2 == '\r' || c2 == '\n') last_rn = pos + nws + 1;
            nws++;
        }
        if (last_rn > 0) { pos = last_rn; cut_add(&c, pos); continue; }                               // \s*[\r\n]+
        if (nws > 1 && cut_cp(&c, pos + nws) != CP_OUT) { pos += nws - 1; cut_add(&c, pos); continue; } // \s+(?!\S)
        if (nws > 0) { pos += nws; cut_add(&c, pos); continue; }                                       // \s+
        cut_add(&c, ++pos);
    }
}

// a regex `[class]+` through std::regex: the runs of the class and the text between them are pieces.
// digits = 0: [\p{P}\$\+<=>\^~\|]+ (ASCII punctuation and symbols but the backtick; above ASCII the
// punctuation class: llama.cpp's "collapsed" text keeps ASCII as it is); digits = 1: \p{N}+
static void split_runs(const uint32_t *cp, const uint8_t *k, int ini, int end, int digits, ivec_t *out) {
    for (int i = ini; i < end;) {
        int v = -1, j = i;
        for (; j < end; j++) {
            uint32_t c = cp[j];
            int in;
            if (digits) in = c < 0x80 ? (c >= '0' && c <= '9') : (k[j] & (K_N | K_WS)) == K_N;
            else in = c < 0x80 ? (c > 0x20 && c != 0x60 && c != 0x7F && !(c >= '0' && c <= '9') && !((c | 32) >= 'a' && (c | 32) <= 'z'))
                               : (k[j] & (K_P | K_WS)) == K_P;
            if (v < 0) v = in;
            else if (in != v) break;
        }
        ivec_push(out, j);
        i = j;
    }
}

// `[0-9][0-9][0-9]` through std::regex: every three ASCII digits from the left are a piece
static void split_three_digits(const uint32_t *cp, int ini, int end, ivec_t *out) {
    int i = ini, last = ini;
#define DIG(p) (cp[p] >= '0' && cp[p] <= '9')
    while (i + 3 <= end) {
        if (DIG(i) && DIG(i + 1) && DIG(i + 2)) {
            if (i > last) ivec_push(out, i);
            ivec_push(out, i + 3);
            i += 3;
            last = i;
        } else {
            i++;
        }
    }
#undef DIG
    if (last < end) ivec_push(out, end);
}

// cuts n code points into the words llama.cpp's unicode_regex_split gives (k = their classes);
// out gets the end of each word
static void pre_split(int pre, const uint32_t *cp, const uint8_t *k, int n, ivec_t *out) {
    out->n = 0;
    if (pre == PRE_GPT2) { split_gpt2(cp, k, 0, n, out); return; }
    if (pre == PRE_LLAMA3 || pre == PRE_QWEN2) { split_llama3(cp, k, 0, n, pre == PRE_LLAMA3 ? 3 : 1, out); return; }
    // default: punctuation runs, the GPT-2 regex, digit runs, digits in threes
    ivec_t a = {0}, b = {0};
    int s, i;
    split_runs(cp, k, 0, n, 0, &a);
    for (i = 0, s = 0; i < a.n; s = a.v[i++]) split_gpt2(cp, k, s, a.v[i], &b);
    a.n = 0;
    for (i = 0, s = 0; i < b.n; s = b.v[i++]) split_runs(cp, k, s, b.v[i], 1, &a);
    for (i = 0, s = 0; i < a.n; s = a.v[i++]) split_three_digits(cp, s, a.v[i], out);
    free(a.v);
    free(b.v);
}

// the pre-tokenizer for a tokenizer.ggml.pre value (NULL = key missing); *ignore: llama.cpp's
// ignore_merges; returns -1 for an unknown name (then: default)
static int pre_from_name(const char *n, int *ignore) {
    static const char *llama3[] = { "llama3", "llama-v3", "llama-bpe", "falcon3", "falcon-h1", "pixtral", "midm-2.0",
                                    "lfm2", "jina-v5-nano", NULL };
    static const char *llama3_merges[] = { "smaug-bpe", "dbrx", NULL };
    static const char *qwen2[] = { "qwen2", "deepseek-r1-qwen", "kormo", "f2llmv2", "megrez", "stablelm2", NULL };
    static const char *gpt2[] = { "gpt-2", "phi-2", "jina-es", "jina-de", "gigachat", "jina-v2-es", "jina-v2-de", "a.x-4.0",
                                  "mellum", "modern-bert", "jina-v1-en", "jina-v2-code", "roberta-bpe", "exaone4", "mpt",
                                  "olmo", "jais", "trillion", NULL };
    *ignore = 0;
    if (!n || strcmp(n, "default") == 0) return PRE_DEFAULT;
    for (int i = 0; llama3[i]; i++) if (strcmp(n, llama3[i]) == 0) { *ignore = 1; return PRE_LLAMA3; }
    for (int i = 0; llama3_merges[i]; i++) if (strcmp(n, llama3_merges[i]) == 0) return PRE_LLAMA3;
    for (int i = 0; qwen2[i]; i++) if (strcmp(n, qwen2[i]) == 0) return PRE_QWEN2;
    for (int i = 0; gpt2[i]; i++) if (strcmp(n, gpt2[i]) == 0) return PRE_GPT2;
    return -1;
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

static int tok_lookup(const tok_t *t, const char *s, size_t n) {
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

#define TOKEN_TYPE_USER_DEFINED 4
#define MERGE_EMPTY UINT64_MAX

// the token map (lowest id wins for a duplicate string)
static void tok_build_map(tok_t *t) {
    t->map_cap = 1;
    while (t->map_cap < (size_t)t->n_tokens * 2) t->map_cap <<= 1;
    t->map = (uint32_t *)calloc(t->map_cap, sizeof(uint32_t));
    for (int i = 0; i < t->n_tokens; i++) tok_map_put(t, i);
}

// a byte as its GPT-2 character (UTF-8, 1 or 2 bytes)
static int tok_mapped(const tok_t *t, uint8_t b, char *o) {
    unsigned cp = t->byte_cp[b];
    if (cp < 0x80) { o[0] = (char)cp; return 1; }
    o[0] = (char)(0xC0 | (cp >> 6));
    o[1] = (char)(0x80 | (cp & 0x3F));
    return 2;
}

static inline size_t merge_slot(uint64_t key, size_t mask) {
    key ^= key >> 31;
    key *= 0x9E3779B97F4A7C15ULL;
    key ^= key >> 29;
    return (size_t)key & mask;
}

// (left << 32 | right) → (rank << 32 | merged token)
static int merge_get(const tok_t *t, uint64_t key, uint64_t *val) {
    if (!t->mcap) return 0;
    size_t mask = t->mcap - 1, i = merge_slot(key, mask);
    while (t->mkey[i] != MERGE_EMPTY) {
        if (t->mkey[i] == key) { *val = t->mval[i]; return 1; }
        i = (i + 1) & mask;
    }
    return 0;
}

// the first rank of a pair wins
static void merge_put(tok_t *t, uint64_t key, uint64_t val) {
    size_t mask = t->mcap - 1, i = merge_slot(key, mask);
    while (t->mkey[i] != MERGE_EMPTY) {
        if (t->mkey[i] == key) return;
        i = (i + 1) & mask;
    }
    t->mkey[i] = key;
    t->mval[i] = val;
    t->n_merges++;
}

// the merge table from tokenizer.ggml.merges ("left right", by rank), and the user-defined tokens.
// A merge whose sides or result are not tokens is left out (Hugging Face refuses such files), and
// so is one that would make a control token.
static void tok_build_bpe(tok_t *t, const kv_t *merges, int pre, int ignore_merges) {
    t->has_merges = 1;
    t->pre = pre;
    t->ignore_merges = ignore_merges;
    for (int b = 0; b < 256; b++) {
        char c[2];
        int n = tok_mapped(t, (uint8_t)b, c);
        t->byte_sym[b] = tok_lookup(t, c, (size_t)n);
    }
    size_t n = merges->sarr_n;
    uint64_t *keys = (uint64_t *)malloc((n + 1) * sizeof(uint64_t)), *vals = (uint64_t *)malloc((n + 1) * sizeof(uint64_t));
    long long i;
    // the lookups on all cores (they wait on memory more than they compute), the table in rank order after
    #pragma omp parallel
    {
        char *tmp = NULL;
        size_t tcap = 0;
        #pragma omp for schedule(static)
        for (i = 0; i < (long long)n; i++) {
            const char *m = merges->sarr[i];
            keys[i] = MERGE_EMPTY;
            vals[i] = 0;
            if (!m || !m[0]) continue;
            const char *sp = strchr(m + 1, ' '); // llama.cpp: the first space after the first byte
            if (!sp) continue;
            size_t la = (size_t)(sp - m), lb = strlen(sp + 1);
            if (la + lb > tcap) { tcap = la + lb + 64; tmp = (char *)realloc(tmp, tcap); }
            memcpy(tmp, m, la);
            memcpy(tmp + la, sp + 1, lb);
            int a = tok_lookup(t, m, la), b = tok_lookup(t, sp + 1, lb), r = tok_lookup(t, tmp, la + lb);
            if (a < 0 || b < 0 || r < 0 || tok_is_control(t, r)) continue;
            keys[i] = (uint64_t)(uint32_t)a << 32 | (uint32_t)b;
            vals[i] = (uint64_t)i << 32 | (uint32_t)r;
        }
        free(tmp);
    }
    t->mcap = 16;
    while (t->mcap < n * 2) t->mcap <<= 1;
    t->mkey = (uint64_t *)malloc(t->mcap * sizeof(uint64_t));
    t->mval = (uint64_t *)malloc(t->mcap * sizeof(uint64_t));
    memset(t->mkey, 0xFF, t->mcap * sizeof(uint64_t));
    size_t skipped = 0;
    for (size_t j = 0; j < n; j++) {
        if (keys[j] == MERGE_EMPTY) skipped++;
        else merge_put(t, keys[j], vals[j]);
    }
    if (skipped) printf("[Tokenizer] %zu merges name strings that are not tokens: left out\n", skipped);
    free(keys);
    free(vals);

    // user-defined tokens, longest first (then by id)
    t->n_user = 0;
    for (int k = 0; t->ttype && k < t->n_tokens && k < (int)t->ttype_n; k++)
        if (t->ttype[k] == TOKEN_TYPE_USER_DEFINED && t->tokens[k][0]) t->n_user++;
    t->user = (int *)malloc(((size_t)t->n_user + 1) * sizeof(int));
    int nu = 0;
    for (int k = 0; t->ttype && k < t->n_tokens && k < (int)t->ttype_n; k++) {
        if (t->ttype[k] != TOKEN_TYPE_USER_DEFINED || !t->tokens[k][0]) continue;
        size_t len = strlen(t->tokens[k]);
        int j = nu++;
        while (j > 0 && strlen(t->tokens[t->user[j - 1]]) < len) { t->user[j] = t->user[j - 1]; j--; }
        t->user[j] = k;
    }
}

// scratch space of one BPE word
typedef struct { uint32_t rank; int left, right, ls, rs; } bigram_t;
typedef struct {
    int *sym, *len, *prev, *next, cap;
    bigram_t *heap;   // lowest rank first, then leftmost, as llama.cpp's queue
    int nh, hcap;
    char *mapped;
    int mcap;
} bpe_word_t;

static int bigram_before(const bigram_t *a, const bigram_t *b) {
    return a->rank < b->rank || (a->rank == b->rank && a->left < b->left);
}

static void heap_push(bpe_word_t *w, bigram_t g) {
    if (w->nh == w->hcap) { w->hcap = w->hcap * 2 + 64; w->heap = (bigram_t *)realloc(w->heap, (size_t)w->hcap * sizeof(bigram_t)); }
    int i = w->nh++;
    while (i > 0 && bigram_before(&g, &w->heap[(i - 1) / 2])) { w->heap[i] = w->heap[(i - 1) / 2]; i = (i - 1) / 2; }
    w->heap[i] = g;
}

static bigram_t heap_pop(bpe_word_t *w) {
    bigram_t top = w->heap[0], last = w->heap[--w->nh];
    int i = 0;
    for (;;) {
        int c = 2 * i + 1;
        if (c >= w->nh) break;
        if (c + 1 < w->nh && bigram_before(&w->heap[c + 1], &w->heap[c])) c++;
        if (!bigram_before(&w->heap[c], &last)) break;
        w->heap[i] = w->heap[c];
        i = c;
    }
    if (w->nh > 0) w->heap[i] = last;
    return top;
}

static void bpe_pair(const tok_t *t, bpe_word_t *w, int a, int b) {
    if (a < 0 || b < 0 || w->sym[a] < 0 || w->sym[b] < 0) return;
    uint64_t v;
    if (!merge_get(t, (uint64_t)(uint32_t)w->sym[a] << 32 | (uint32_t)w->sym[b], &v)) return;
    bigram_t g = { (uint32_t)(v >> 32), a, b, w->sym[a], w->sym[b] };
    heap_push(w, g);
}

// one word: its bytes as GPT-2 characters, merged pair by pair, lowest rank first
static void tok_bpe_word(const tok_t *t, bpe_word_t *w, const uint8_t *word, int n, ivec_t *ids) {
    if (n <= 0) return;
    if (t->ignore_merges) {
        // Llama 3: a word that is a token as a whole is that token
        if (2 * n > w->mcap) { w->mcap = 2 * n + 64; w->mapped = (char *)realloc(w->mapped, (size_t)w->mcap); }
        int m = 0;
        for (int i = 0; i < n; i++) m += tok_mapped(t, word[i], w->mapped + m);
        int id = tok_lookup(t, w->mapped, (size_t)m);
        if (id >= 0 && !tok_is_control(t, id)) { ivec_push(ids, id); return; }
    }
    if (n > w->cap) {
        w->cap = n + 64;
        w->sym = (int *)realloc(w->sym, (size_t)w->cap * sizeof(int));
        w->len = (int *)realloc(w->len, (size_t)w->cap * sizeof(int));
        w->prev = (int *)realloc(w->prev, (size_t)w->cap * sizeof(int));
        w->next = (int *)realloc(w->next, (size_t)w->cap * sizeof(int));
    }
    for (int i = 0; i < n; i++) {
        w->sym[i] = t->byte_sym[word[i]];
        w->len[i] = 1;
        w->prev[i] = i - 1;
        w->next[i] = i + 1 < n ? i + 1 : -1;
    }
    w->nh = 0;
    for (int i = 1; i < n; i++) bpe_pair(t, w, i - 1, i);
    while (w->nh > 0) {
        bigram_t g = heap_pop(w);
        int a = g.left, b = g.right;
        if (!w->len[a] || !w->len[b] || w->sym[a] != g.ls || w->sym[b] != g.rs || w->next[a] != b) continue; // stale
        uint64_t v = 0;
        merge_get(t, (uint64_t)(uint32_t)g.ls << 32 | (uint32_t)g.rs, &v);
        w->sym[a] = (int)(uint32_t)v;
        w->len[a] += w->len[b];
        w->len[b] = 0;
        int nb = w->next[b];
        w->next[a] = nb;
        if (nb >= 0) w->prev[nb] = a;
        bpe_pair(t, w, w->prev[a], a);
        bpe_pair(t, w, a, nb);
    }
    // a byte whose character is not a token gives nothing, as in llama.cpp
    for (int i = 0; i >= 0; i = w->next[i])
        if (w->sym[i] >= 0) ivec_push(ids, w->sym[i]);
}

// pre-tokenizer split of n bytes of text, then each word through the merges
static void tok_encode_words(const tok_t *t, const char *s, size_t n, ivec_t *ids, bpe_word_t *w) {
    // code points (a bad byte is U+FFFD, as in llama.cpp), their classes, and the text again as UTF-8
    uint32_t *cp = (uint32_t *)malloc((n + 1) * sizeof(uint32_t));
    uint8_t *k = (uint8_t *)malloc(n + 1);
    int *off = (int *)malloc((n + 1) * sizeof(int));
    uint8_t *u = (uint8_t *)malloc(n * 3 + 4);
    int nc = 0;
    size_t un = 0;
    for (size_t i = 0; i < n;) {
        uint32_t c;
        i += utf8_cpt((const uint8_t *)s + i, n - i, &c);
        cp[nc] = c;
        k[nc] = ucd_class(c);
        off[nc++] = (int)un;
        un += (size_t)utf8_put(c, u + un);
    }
    off[nc] = (int)un;
    ivec_t ends = {0};
    pre_split(t->pre, cp, k, nc, &ends);
    for (int i = 0, s0 = 0; i < ends.n; s0 = ends.v[i++])
        tok_bpe_word(t, w, u + off[s0], off[ends.v[i]] - off[s0], ids);
    free(ends.v);
    free(cp);
    free(k);
    free(off);
    free(u);
}

static const char *mem_find(const char *h, size_t hn, const char *nd, size_t nn) {
    if (!nn || nn > hn) return NULL;
    for (size_t i = 0; i + nn <= hn; i++)
        if (h[i] == nd[0] && memcmp(h + i, nd, nn) == 0) return h + i;
    return NULL;
}

// BPE as llama.cpp does it: user-defined tokens, the pre-tokenizer split, the merges by rank
static int *tok_encode_bpe(const tok_t *t, const char *text, int add_bos, int *out_n) {
    ivec_t ids = {0};
    if (add_bos && t->bos_id >= 0) ivec_push(&ids, t->bos_id);
    bpe_word_t w;
    memset(&w, 0, sizeof(w));
    size_t n = strlen(text);
    // fragments (start, end, token or -1): each user-defined token splits the text pieces it occurs in
    ivec_t fs = {0}, fe = {0}, ft = {0};
    ivec_push(&fs, 0); ivec_push(&fe, (int)n); ivec_push(&ft, -1);
    for (int u = 0; u < t->n_user; u++) {
        const char *s = t->tokens[t->user[u]];
        size_t sl = strlen(s);
        ivec_t ns = {0}, ne = {0}, nt = {0};
        for (int f = 0; f < fs.n; f++) {
            int a = fs.v[f], b = fe.v[f];
            if (ft.v[f] < 0) {
                const char *p;
                while ((p = mem_find(text + a, (size_t)(b - a), s, sl)) != NULL) {
                    int at = (int)(p - text);
                    if (at > a) { ivec_push(&ns, a); ivec_push(&ne, at); ivec_push(&nt, -1); }
                    ivec_push(&ns, at); ivec_push(&ne, at + (int)sl); ivec_push(&nt, t->user[u]);
                    a = at + (int)sl;
                }
                if (a < b) { ivec_push(&ns, a); ivec_push(&ne, b); ivec_push(&nt, -1); }
            } else {
                ivec_push(&ns, a); ivec_push(&ne, b); ivec_push(&nt, ft.v[f]);
            }
        }
        free(fs.v); free(fe.v); free(ft.v);
        fs = ns; fe = ne; ft = nt;
    }
    for (int f = 0; f < fs.n; f++) {
        if (ft.v[f] >= 0) ivec_push(&ids, ft.v[f]);
        else tok_encode_words(t, text + fs.v[f], (size_t)(fe.v[f] - fs.v[f]), &ids, &w);
    }
    free(fs.v); free(fe.v); free(ft.v);
    free(w.sym); free(w.len); free(w.prev); free(w.next); free(w.heap); free(w.mapped);
    if (!ids.v) ids.v = (int *)malloc(sizeof(int));
    *out_n = ids.n;
    return ids.v;
}

static void add_stop(tok_t *t, int id) {
    if (id < 0) return;
    // a token found by text lookup is accepted only if it is CONTROL — otherwise it may be ordinary text in the vocab
    if (t->ttype && id < (int)t->ttype_n && t->ttype[id] != TOKEN_TYPE_CONTROL) return;
    for (int i = 0; i < t->n_stops; i++)
        if (t->stop_ids[i] == id) return;
    if (t->n_stops < (int)(sizeof(t->stop_ids) / sizeof(t->stop_ids[0])))
        t->stop_ids[t->n_stops++] = id;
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

    tok_build_map(t);

    // BPE: the merges and the pre-tokenizer (without merges: greedy longest match, as before)
    kv_t *mk = kv_find(g, "tokenizer.ggml.merges");
    if (t->is_bpe && mk && mk->kind == KV_STR_ARR && mk->sarr_n > 0) {
        kv_t *pk = kv_find(g, "tokenizer.ggml.pre");
        const char *pn = (pk && pk->kind == KV_STR) ? pk->str : NULL;
        int ignore, pre = pre_from_name(pn, &ignore);
        if (pre < 0) {
            printf("[Tokenizer] unknown pre-tokenizer '%s': splitting words like 'default'\n", pn);
            pre = PRE_DEFAULT;
        }
        tok_build_bpe(t, mk, pre, ignore);
    }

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

    // choose the chat template: from tokenizer.chat_template first, then from vocab tokens
    kv_t *ct = kv_find(g, "tokenizer.chat_template");
    const char *cts = (ct && ct->kind == KV_STR) ? ct->str : NULL;
    if (cts && strstr(cts, "<|turn>"))                  t->tmpl = TMPL_GEMMA4;
    else if (cts && strstr(cts, "<start_of_turn>"))     t->tmpl = TMPL_GEMMA;
    else if (cts && strstr(cts, "<|im_start|>"))        t->tmpl = TMPL_CHATML;
    else if (cts && strstr(cts, "<|start_header_id|>")) t->tmpl = TMPL_LLAMA3;
    else if (cts && strstr(cts, "[INST]"))              t->tmpl = TMPL_MISTRAL;
    else if (tok_lookup(t, "<|turn>", 7) >= 0)                   t->tmpl = TMPL_GEMMA4;
    else if (tok_lookup(t, "<start_of_turn>", 15) >= 0)          t->tmpl = TMPL_GEMMA;
    else if (tok_lookup(t, "<|im_start|>", 12) >= 0)             t->tmpl = TMPL_CHATML;
    else if (tok_lookup(t, "<|start_header_id|>", 19) >= 0)      t->tmpl = TMPL_LLAMA3;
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

    char kind[64];
    if (t->has_merges) snprintf(kind, sizeof(kind), "BPE %s, %zu merges", pre_names[t->pre], t->n_merges);
    else snprintf(kind, sizeof(kind), "%s", t->is_bpe ? "BPE, no merges: longest match" : "SPM");
    printf("[Tokenizer] %d tokens (%s), template=%s, bos=%d add_bos=%d, stops=",
           t->n_tokens, kind, tmpl_names[t->tmpl], t->bos_id, t->add_bos);
    for (int i = 0; i < t->n_stops; i++) printf("%d ", t->stop_ids[i]);
    printf("\n");
    return 0;
}

static int tok_is_stop(tok_t *t, int id) {
    for (int i = 0; i < t->n_stops; i++)
        if (t->stop_ids[i] == id) return 1;
    return 0;
}

typedef struct { char role[16]; char *content; } msg_t;

// Encode without merges — SPM: replace space with U+2581 | BPE: GPT-2 byte→codepoint map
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

// text → token ids. BPE with merges: llama.cpp's way; SPM and BPE without merges: greedy longest
// match. Control tokens never come from text (the template adds them by id).
static int *tok_encode(tok_t *t, const char *text, int add_bos, int *out_n) {
    if (t->has_merges) return tok_encode_bpe(t, text, add_bos, out_n);
    return tok_encode_greedy(t, text, add_bos, out_n);
}

// --- building the chat sequence: role tokens are added by id, not as text ---
// encoding "<end_of_turn>" as text fails after punctuation because longest-match grabs ".<" as an
// ordinary token, so the model never sees the end of turn; control tokens are excluded from text matching (tok_encode)

typedef struct { int *ids; int n, cap; } idbuf_t;

static void ids_push(idbuf_t *b, int id) {
    if (b->n == b->cap) { b->cap = b->cap * 2 + 16; b->ids = (int *)realloc(b->ids, (size_t)b->cap * sizeof(int)); }
    b->ids[b->n++] = id;
}

// plain text = a then b (b may be NULL)
static void ids_push_text(tok_t *t, idbuf_t *b, const char *a, const char *c) {
    size_t na = strlen(a), nc = c ? strlen(c) : 0;
    if (na + nc == 0) return;
    char *s = (char *)malloc(na + nc + 1);
    memcpy(s, a, na);
    if (nc) memcpy(s + na, c, nc);
    s[na + nc] = 0;
    int k = 0;
    int *v = tok_encode(t, s, 0, &k);
    for (int i = 0; i < k; i++) ids_push(b, v[i]);
    free(v);
    free(s);
}

// special token by name — by id if present in the vocab, otherwise as text (old vocabs without it)
static void ids_push_special(tok_t *t, idbuf_t *b, const char *name) {
    int id = tok_lookup(t, name, strlen(name));
    if (id >= 0) ids_push(b, id);
    else ids_push_text(t, b, name, NULL);
}

// encodes the conversation with the model's template and ends by opening the assistant turn.
// close_prev: closes the model's previous reply first (console mode: everything before is in the cache,
// and the stop token that ended the reply was never passed through forward)
static int *encode_chat(tok_t *t, msg_t *msgs, int n_msgs, int add_bos, int close_prev, int *out_n) {
    idbuf_t b = { NULL, 0, 0 };
    if (add_bos && t->bos_id >= 0) ids_push(&b, t->bos_id);

    switch (t->tmpl) {
    case TMPL_CHATML:
        if (close_prev) { ids_push_special(t, &b, "<|im_end|>"); ids_push_text(t, &b, "\n", NULL); }
        for (int i = 0; i < n_msgs; i++) {
            char hdr[24];
            snprintf(hdr, sizeof(hdr), "%.15s\n", msgs[i].role);
            ids_push_special(t, &b, "<|im_start|>");
            ids_push_text(t, &b, hdr, msgs[i].content);
            ids_push_special(t, &b, "<|im_end|>");
            ids_push_text(t, &b, "\n", NULL);
        }
        ids_push_special(t, &b, "<|im_start|>");
        ids_push_text(t, &b, "assistant\n", NULL);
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
    *out_n = b.n;
    return b.ids;
}

// next user turn in console mode; the first turn (pos == 0) starts with BOS, later ones close the previous reply
static int *encode_turn(tok_t *t, const char *msg, int pos, int *out_n) {
    msg_t one;
    snprintf(one.role, sizeof(one.role), "user");
    one.content = (char *)msg;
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
    int act_gelu;        // 1 = GELU (Gemma), 0 = SiLU (Qwen/Mistral/Llama)
    int rope_neox;       // 1 = halves (Gemma/Qwen), 0 = pairs (Llama/Mistral)
    float embd_scale;
    int n_layer, n_embd, n_ple, n_swa, n_kv_from_start;
    int n_rot, n_rot_swa;
    double rope_base, rope_base_swa;
    float norm_eps, final_softcap;
    int is_swa[MAX_LAYERS];
    int kv_donor[MAX_LAYERS];
    int n_ctx, n_vocab;
    int n_expert, n_expert_used, ff_exp;   // MoE — 0 = dense model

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

    // track the tokens resident in the cache (to reuse the prefix between requests)
    int *seq_ids;  // tokens at positions 0..seq_len-1
    int seq_len;
    // 1 + the highest position written since the cache last started from position 0: speculative
    // guesses are written past seq_len, and in a sliding-window ring buffer they replace old entries
    int kv_end;
    int n_gpu;     // tensors of this model in VRAM
    float *vlogits; // forward_verify: the logits after every token of the batch, n_vocab each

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

static int64_t tensor_rows(tensor_t *t) {
    int64_t r = 1;
    for (int i = 1; i < t->n_dims; i++) r *= (int64_t)t->ne[i];
    return r;
}

// stacked expert tensor [cols, rows, n]: one 2D matrix per expert, contiguous in the file
static int exps_shape_ok(const tensor_t *t, int cols, int rows, int n) {
    return t->n_dims == 3 && t->ne[0] == (uint64_t)cols && t->ne[1] == (uint64_t)rows &&
           t->ne[2] == (uint64_t)n;
}

static double now_sec(void);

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

    // per-architecture settings — gemma* / qwen2 / qwen3 / qwen3moe / llama (includes Mistral)
    snprintf(m->arch_name, sizeof(m->arch_name), "%s", arch);
    m->is_gemma = strncmp(arch, "gemma", 5) == 0;
    if (!m->is_gemma && strncmp(arch, "qwen", 4) != 0 &&
        strcmp(arch, "llama") != 0 && strcmp(arch, "mistral") != 0)
        fprintf(stderr, "[warn] arch '%s' is untested — continuing with the standard llama path\n", arch);
    m->act_gelu = m->is_gemma;
    m->rope_neox = !(strcmp(arch, "llama") == 0 || strcmp(arch, "mistral") == 0);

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
        L->wq = must_tensor(g, BLK("attn_q.weight"), &err);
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
        L->q_dim = (int)tensor_rows(L->wq);
        L->n_head = L->q_dim / L->head_dim;
        if (L->n_head * L->head_dim != L->q_dim) {
            fprintf(stderr, "L%d: q_dim %d %% head_dim %d != 0\n", i, L->q_dim, L->head_dim);
            return -1;
        }

        if (i < m->n_kv_from_start) {
            L->wk = must_tensor(g, BLK("attn_k.weight"), &err);
            L->wv = tensor_find(g, BLK("attn_v.weight")); // may be NULL in Gemma (V = K)
            if (!L->wv && !m->is_gemma) { fprintf(stderr, "missing tensor: %s\n", nm); return -1; }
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
            L->ffn_gate = must_tensor(g, BLK("ffn_gate.weight"), &err);
            L->ffn_up   = must_tensor(g, BLK("ffn_up.weight"), &err);
            L->ffn_down = must_tensor(g, BLK("ffn_down.weight"), &err);
            if (err) break;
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
        m->n_gpu = g_gpu.n_offloaded - n0;
        int st = g_gpu.n_skip_type - st0, sm = g_gpu.n_skip_mem - sm0;
        if (st + sm > 0)
            printf("[gpu] %d tensors stay on CPU (%d unsupported type, %d vram full)\n",
                   st + sm, st, sm);
    }

    // CPU weights: Q4_K and Q4_0 matrices re-arranged 8 rows side by side for the generation kernels
    const char *rpenv = getenv("FASTGGUF_REPACK");
    if (!rpenv || strcmp(rpenv, "0") != 0) {
        double t0 = now_sec();
        uint64_t rbytes = 0;
        int nrp = 0;
        for (int i = 0; i < m->n_layer; i++) {
            layer_t *L = &m->layers[i];
            tensor_t *ts[7] = { L->wq, L->wk, L->wv, L->wo, L->ffn_gate, L->ffn_up, L->ffn_down };
            for (int j = 0; j < 7; j++) { uint64_t b = repack_tensor(ts[j]); rbytes += b; nrp += b > 0; }
        }
        uint64_t b = repack_tensor(m->output); rbytes += b; nrp += b > 0;
        if (nrp)
            printf("[repack] %d Q4_K / Q4_0 tensors (%.0f MB) arranged for the 8-row kernel in %.1fs\n",
                   nrp, rbytes / 1048576.0, now_sec() - t0);
    }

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

// memory from alloc_weights
MAYBE_UNUSED static void free_weights(void *p) {
#ifdef _WIN32
    _aligned_free(p);
#else
    free(p);
#endif
}

// frees what model_load and the forward passes allocated for m (tensor_t pointers point into the
// gguf_t and are not owned). Works on a partly loaded model too: model_load zeroes m first.
MAYBE_UNUSED static void model_free(model_t *m) {
    if (!m) return;
    for (int i = 0; i < MAX_LAYERS; i++) {
        layer_t *L = &m->layers[i];
        void *lb[] = { L->attn_norm, L->q_norm, L->k_norm, L->attn_post_norm, L->bq, L->bk, L->bv,
                       L->ffn_norm, L->ffn_post_norm, L->ple_post_norm,
                       m->cache_k[i], m->cache_v[i], m->cache_kq[i], m->cache_vq[i] };
        for (size_t j = 0; j < sizeof(lb) / sizeof(lb[0]); j++) free(lb[j]);
    }
    void *bufs[] = {
        m->output_norm, m->ple_proj_norm, m->rope_freqs, m->dbg_q, m->dbg_o, m->dbg_scores,
        m->seq_ids, m->vlogits,
        m->x, m->cur, m->q, m->k, m->v, m->attn_out, m->ao, m->f, m->gate, m->up, m->ffn_out, m->scores,
        m->ple_in, m->ple_t, m->ple_t2, m->logits,
        m->moe_probs, m->moe_w, m->moe_h, m->moe_sel, m->moe_xq, m->moe_xk, m->cand,
        m->bx, m->bcur, m->bq, m->bk, m->bv, m->batt, m->bao, m->bf, m->bgate, m->bup, m->bffn,
        m->bscores, m->ascores,
    };
    for (size_t i = 0; i < sizeof(bufs) / sizeof(bufs[0]); i++) free(bufs[i]);
    memset(m, 0, sizeof(*m));
}

// the tokenizer's own memory (its token strings belong to the gguf_t)
MAYBE_UNUSED static void tok_free(tok_t *t) {
    free(t->map);
    free(t->mkey);
    free(t->mval);
    free(t->user);
    memset(t, 0, sizeof(*t));
}

// closes a file that gguf_open opened successfully: repacked weights, GPU copies, metadata, mapping
MAYBE_UNUSED static void gguf_close(gguf_t *g) {
    for (size_t i = 0; g->tensors && i < g->n_tensors; i++) {
        tensor_t *t = &g->tensors[i];
        if (t->rp) free_weights((void *)t->rp);
        if (t->gpu) {
            cl.ReleaseMemObject((cl_mem)t->gpu);
            g_gpu.used -= t->nbytes;
            g_gpu.n_offloaded--;
        }
    }
    for (size_t i = 0; g->kvs && i < g->n_kvs; i++) {
        kv_t *kv = &g->kvs[i];
        free(kv->str);
        free(kv->iarr);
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
    for (int j = 0; j < k; j++) w[j] /= wsum;

    // gate/up: same input for every expert — one quantization, and the rows of all selected experts in one loop
    tensor_t *tg = L->ffn_gate_exps, *tu = L->ffn_up_exps, *td = L->ffn_down_exps;
    uint64_t sg = row_stride(tg->type, (uint64_t)n_embd), su = row_stride(tu->type, (uint64_t)n_embd);
    int qg = type_uses_q8(tg->type, n_embd), qu = type_uses_q8(tu->type, n_embd);
    quantize_act(qg, x, g_xq8, g_xq8k, n_embd);
    if (qu != qg) quantize_act(qu, x, g_xq8, g_xq8k, n_embd);
    int fail = 0;
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < k * ff; r++) {
        uint64_t row = (uint64_t)sel[r / ff] * ff + r % ff;
        float gv = dot_row(tg->type, qg, tg->data + row * sg, g_xq8, g_xq8k, x, n_embd, &fail);
        float uv = dot_row(tu->type, qu, tu->data + row * su, g_xq8, g_xq8k, x, n_embd, &fail);
        h[r] = silu_f(gv) * uv;
    }

    // down: different input per expert — each output row sums k weighted experts
    uint64_t sd = row_stride(td->type, (uint64_t)ff);
    int qd = type_uses_q8(td->type, ff), nbd = ff / 32, nbk = ff / 256;
    for (int j = 0; j < k; j++)
        quantize_act(qd, h + j * ff, m->moe_xq + j * nbd, m->moe_xk + j * nbk, ff);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n_embd; i++) {
        float s = 0.0f;
        for (int j = 0; j < k; j++) {
            uint64_t row = (uint64_t)sel[j] * n_embd + i;
            s += w[j] * dot_row(td->type, qd, td->data + row * sd, m->moe_xq + j * nbd, m->moe_xk + j * nbk,
                                h + j * ff, ff, &fail);
        }
        out[i] = s;
    }
    if (fail) {
        fprintf(stderr, "moe: unsupported expert type %s/%s/%s\n",
                type_name(tg->type), type_name(tu->type), type_name(td->type));
        return -1;
    }
    return 0;
}

// =========================================================================
// Forward pass — matches llama.cpp gemma4.cpp and the working Go version
// =========================================================================

// cache positions pos..pos+n-1 are about to be written
static void note_write(model_t *m, int pos, int n) {
    if (pos == 0) m->kv_end = 0;
    if (pos + n > m->kv_end) m->kv_end = pos + n;
}

static float *forward(model_t *m, int token, int pos) {
    int n_embd = m->n_embd, n_ple = m->n_ple;
    note_write(m, pos, 1);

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
        memcpy(m->cur, m->x, n_embd * sizeof(float));
        rmsnorm_w(m->cur, L->attn_norm, n_embd, m->norm_eps);

        // Q → (bias) → per-head norm if present → RoPE (Q, K and V computed together when this layer
        // owns its cache entries)
        int own_kv = il < m->n_kv_from_start, kv_done = 0;
        if (own_kv && L->wv) {
            tensor_t *tq[3] = { L->wq, L->wk, L->wv };
            float *oq[3] = { m->q, m->k, m->v };
            if (matvec_multi(3, tq, m->cur, oq) != 0) return NULL;
            kv_done = 1;
        } else if (matvec(L->wq, m->cur, m->q) != 0) return NULL;
        if (L->bq) for (int i = 0; i < L->q_dim; i++) m->q[i] += L->bq[i];
        if (L->q_norm)
            for (int h = 0; h < L->n_head; h++)
                rmsnorm_w(m->q + h * hd, L->q_norm, hd, m->norm_eps);
        apply_rope(m->q, L->q_dim, pos, hd, n_rot, base, fscale, ff, m->rope_neox);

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
            apply_rope(m->k, L->kv_dim, pos, hd, n_rot, base, fscale, ff, m->rope_neox);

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
            #pragma omp parallel for schedule(static) if(par)
            for (int it = 0; it < n_head_kv * ng; it++) {
                int kvh = it / ng, g0 = (it % ng) * R, nr = G - g0 < R ? G - g0 : R;
                const float *qr[4]; float *orow[4]; int st[4], en[4];
                for (int r = 0; r < nr; r++) {
                    int h = kvh * G + g0 + r;
                    qr[r] = m->q + h * hd; orow[r] = m->attn_out + h * hd; st[r] = start; en[r] = pos;
                }
                attn_rows(nr, qr, orow, st, en, ck, cv, kv_dim, kvh * hd, cache_cap, hd, qk_scale,
                          m->ascores + (size_t)(par ? omp_get_thread_num() : 0) * 4 * m->ald, m->ald);
            }
        } else {
            // TurboQuant cache: heads one by one, split over the threads (each has its own scores
            // buffer); the KV debug mode (kvq == 2) shares buffers and stays on one thread
            int par = m->kvq != 2 && (long)np * L->n_head >= 2048;
            #pragma omp parallel for schedule(static) if(par)
            for (int h = 0; h < L->n_head; h++) {
                float *scores = par ? m->bscores + (size_t)omp_get_thread_num() * m->n_ctx : m->scores;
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

        // output projection + post_attention_norm (if present) + residual
        if (matvec(L->wo, m->attn_out, m->ao) != 0) return NULL;
        if (L->attn_post_norm) rmsnorm_w(m->ao, L->attn_post_norm, n_embd, m->norm_eps);
        for (int i = 0; i < n_embd; i++) m->ao[i] += m->x[i];

        // FFN — GELU for Gemma, SiLU for the rest, or MoE experts
        memcpy(m->f, m->ao, n_embd * sizeof(float));
        rmsnorm_w(m->f, L->ffn_norm, n_embd, m->norm_eps);
        if (L->ffn_gate_inp) {
            if (moe_ffn(m, L, m->f, m->ffn_out) != 0) return NULL;
        } else {
            tensor_t *tf[2] = { L->ffn_gate, L->ffn_up };
            float *of[2] = { m->gate, m->up };
            if (matvec_multi(2, tf, m->f, of) != 0) return NULL;
            if (m->act_gelu)
                for (int i = 0; i < L->ff_dim; i++) m->gate[i] = gelu_f(m->gate[i]) * m->up[i];
            else
                for (int i = 0; i < L->ff_dim; i++) m->gate[i] = silu_f(m->gate[i]) * m->up[i];
            if (matvec(L->ffn_down, m->gate, m->ffn_out) != 0) return NULL;
        }
        if (L->ffn_post_norm) rmsnorm_w(m->ffn_out, L->ffn_post_norm, n_embd, m->norm_eps);
        for (int i = 0; i < n_embd; i++) m->ffn_out[i] += m->ao[i];

        // PLE
        if (n_ple > 0) {
            if (matvec(L->ple_inp_gate, m->ffn_out, m->ple_t) != 0) return NULL;
            const float *pl = m->ple_in + il * n_ple;
            for (int i = 0; i < n_ple; i++) m->ple_t[i] = gelu_f(m->ple_t[i]) * pl[i];
            if (matvec(L->ple_proj, m->ple_t, m->ple_t2) != 0) return NULL;
            rmsnorm_w(m->ple_t2, L->ple_post_norm, n_embd, m->norm_eps);
            for (int i = 0; i < n_embd; i++) m->ffn_out[i] += m->ple_t2[i];
        }

        if (L->out_scale != 1.0f)
            for (int i = 0; i < n_embd; i++) m->ffn_out[i] *= L->out_scale;

        memcpy(m->x, m->ffn_out, n_embd * sizeof(float));
    }

    // 4. final norm + LM head + softcap
    rmsnorm_w(m->x, m->output_norm, n_embd, m->norm_eps);
    if (matvec(m->output, m->x, m->logits) != 0) return NULL;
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

// one batch of nb tokens at positions pos0..pos0+nb-1. want_logits: 0 none, 1 the last token's in
// m->logits, 2 every token's in m->vlogits (speculative decoding)
static int forward_chunk(model_t *m, const int *toks, int nb, int pos0, int want_logits) {
    int E = m->n_embd, LQ = m->ld_q, LKV = m->ld_kv, LF = m->ld_ff;
    float *X = m->bx;
    note_write(m, pos0, nb);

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

        // Q → (bias) → per-head norm → RoPE
        if (matmul(L->wq, m->bcur, E, m->bq, LQ, nb) != 0) return -1;
        #pragma omp parallel for schedule(static)
        for (int b = 0; b < nb; b++) {
            float *q = m->bq + (size_t)b * LQ;
            if (L->bq) for (int i = 0; i < L->q_dim; i++) q[i] += L->bq[i];
            if (L->q_norm)
                for (int h = 0; h < L->n_head; h++) rmsnorm_w(q + h * hd, L->q_norm, hd, m->norm_eps);
            apply_rope(q, L->q_dim, pos0 + b, hd, n_rot, base, fscale, ff, m->rope_neox);
        }

        // K/V for owning layers, written into the cache for every token of the batch
        if (il < m->n_kv_from_start) {
            if (matmul(L->wk, m->bcur, E, m->bk, LKV, nb) != 0) return -1;
            if (L->wv && matmul(L->wv, m->bcur, E, m->bv, LKV, nb) != 0) return -1;
            #pragma omp parallel for schedule(static)
            for (int b = 0; b < nb; b++) {
                float *k = m->bk + (size_t)b * LKV, *v = m->bv + (size_t)b * LKV;
                int pos = pos0 + b;
                if (L->bk) for (int i = 0; i < L->kv_dim; i++) k[i] += L->bk[i];
                if (L->wv) { if (L->bv) for (int i = 0; i < L->kv_dim; i++) v[i] += L->bv[i]; }
                else memcpy(v, k, L->kv_dim * sizeof(float)); // V = raw K projection
                for (int h = 0; h < L->n_head_kv; h++) {
                    if (L->k_norm) rmsnorm_w(k + h * hd, L->k_norm, hd, m->norm_eps);
                    if (m->v_norm) rmsnorm_plain(v + h * hd, hd, m->norm_eps);
                }
                apply_rope(k, L->kv_dim, pos, hd, n_rot, base, fscale, ff, m->rope_neox);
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
            #pragma omp parallel for schedule(dynamic, 1)
            for (int it = 0; it < n_head_kv * ntile; it++) {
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
                          m->ascores + (size_t)omp_get_thread_num() * 4 * m->ald, m->ald);
            }
        } else {
            #pragma omp parallel for schedule(dynamic, 1)
            for (int bh = 0; bh < nb * n_head; bh++) {
                int b = bh / n_head, h = bh % n_head, pos = pos0 + b;
                float *scores = m->bscores + (size_t)omp_get_thread_num() * m->n_ctx;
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
            if (matmul(L->ffn_gate, m->bf, E, m->bgate, LF, nb) != 0) return -1;
            if (matmul(L->ffn_up, m->bf, E, m->bup, LF, nb) != 0) return -1;
            int fd = L->ff_dim, gelu = m->act_gelu;
            #pragma omp parallel for schedule(static)
            for (int b = 0; b < nb; b++) {
                float *g = m->bgate + (size_t)b * LF, *u = m->bup + (size_t)b * LF;
                if (gelu) for (int i = 0; i < fd; i++) g[i] = gelu_f(g[i]) * u[i];
                else      for (int i = 0; i < fd; i++) g[i] = silu_f(g[i]) * u[i];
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
        // final norm + LM head + softcap for every token, the head read once
        int nv = m->n_vocab;
        for (int b = 0; b < nb; b++) {
            memcpy(m->bcur + (size_t)b * E, X + (size_t)b * E, E * sizeof(float));
            rmsnorm_w(m->bcur + (size_t)b * E, m->output_norm, E, m->norm_eps);
        }
        if (matmul(m->output, m->bcur, E, m->vlogits, nv, nb) != 0) return -1;
        if (m->final_softcap > 0.0f) {
            float cp = m->final_softcap;
            #pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < (int64_t)nb * nv; i++) m->vlogits[i] = cp * tanhf(m->vlogits[i] / cp);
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
// does everything when FASTGGUF_BATCH=0 (same results, slower — a safety switch).
static float *forward_batch(model_t *m, const int *tokens, int n, int pos0) {
    if (n <= 0) return NULL;
    const char *be = getenv("FASTGGUF_BATCH");
    int off = be && (strcmp(be, "0") == 0 || strcmp(be, "off") == 0);
    if (n == 1 || off || m->n_ple > 0 || m->kvq == 2 || batch_alloc(m) != 0) {
        float *lg = NULL;
        for (int i = 0; i < n; i++)
            if (!(lg = forward(m, tokens[i], pos0 + i))) return NULL;
        return lg;
    }
    for (int c = 0; c < n; c += FG_BATCH) {
        int nb = n - c < FG_BATCH ? n - c : FG_BATCH;
        if (forward_chunk(m, tokens + c, nb, pos0 + c, c + nb == n) != 0) return NULL;
    }
    return m->logits;
}

static int batch_off(void) {
    const char *be = getenv("FASTGGUF_BATCH");
    return be && (strcmp(be, "0") == 0 || strcmp(be, "off") == 0);
}

// whether forward_verify reads the weights once for the whole batch (the speed-up of speculative
// decoding); not when it would go token by token or through the GPU
static int batch_verify_fast(const model_t *m) {
    return !batch_off() && m->n_ple == 0 && m->kvq != 2 && m->n_expert == 0 &&
           !(m->n_gpu > 0 && g_gpu.state == 1);
}

// speculative decoding: n (≤ FG_FEW) tokens at positions pos0.. in one batch, with the logits
// after every one of them in m->vlogits (row b = the prediction for position pos0+b+1). All of
// them go into the cache; the entries of rejected guesses are simply overwritten later.
static int forward_verify(model_t *m, const int *tokens, int n, int pos0) {
    int nv = m->n_vocab;
    if (n < 1 || n > FG_FEW) return -1;
    if (!m->vlogits) {
        m->vlogits = (float *)malloc((size_t)FG_FEW * nv * sizeof(float));
        if (!m->vlogits) return -1;
    }
    if (n == 1 || batch_off() || m->n_ple > 0 || m->kvq == 2 || batch_alloc(m) != 0) {
        for (int b = 0; b < n; b++) {
            if (!forward(m, tokens[b], pos0 + b)) return -1;
            memcpy(m->vlogits + (size_t)b * nv, m->logits, (size_t)nv * sizeof(float));
        }
        return 0;
    }
    return forward_chunk(m, tokens, n, pos0, 2);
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

// =========================================================================
// Speculative decoding with prompt lookup: several tokens per step, no second model.
// The next tokens are guessed by finding the last few tokens earlier in the conversation and
// copying what followed them there (code, quotes, lists and edits repeat a lot). The guesses go
// through the model in one batch with forward_verify, so the weights are read once for all of
// them, and the sampler then walks the rows: each guess is kept while the token it draws matches,
// and the first token that does not match is the step's last one. Every token is still drawn by
// the sampler from the model's own logits, so the reply is the same as token by token (up to the
// float rounding of the batch kernels, and with the same random draws for the same seed).
// How many tokens to guess is decided at every step from what was measured so far in the reply:
// the time of a step with k guesses and how often a guess after an n-token match was right. It
// takes the k with the most tokens per second — 0 (token by token) when guessing does not pay.
// =========================================================================

#define SPEC_NGRAM_MAX 4
#define SPEC_NGRAM_MIN 2
#define SPEC_MAX_DRAFT (FG_FEW - 1)   // the batch stays on the few-token kernels
#define SPEC_PRIOR 0.7                // until measured: guesses are right this often
#define SPEC_EMA 0.15

// most tokens guessed per step: FASTGGUF_SPEC=N (0 / off = token by token); flag (chat --spec N,
// < 0 = not given) wins over the variable. Off by default where a batch is not faster (GPU, MoE,
// Gemma 3n/4); forced on, it also runs there (for testing).
static int spec_draft_len(const model_t *m, int flag) {
    const char *e = getenv("FASTGGUF_SPEC");
    int n = flag >= 0 ? flag : e ? atoi(e) : -1;
    if (n < 0) return batch_verify_fast(m) ? SPEC_MAX_DRAFT : 0;
    return n > SPEC_MAX_DRAFT ? SPEC_MAX_DRAFT : n;
}

// up to k tokens that followed the most recent earlier occurrence of the last n tokens of seq
// (longest n first); a short continuation is extended by looking up again from its end.
// Returns the number of tokens in out; *first_n = the n of the first match (0: nothing found).
static int spec_find_draft(const int *seq, int len, int k, int *out, int *first_n) {
    int cnt = 0;
    *first_n = 0;
#define SQ(i) ((i) < len ? seq[i] : out[(i) - len])   // seq followed by the guesses so far
    while (cnt < k) {
        int L = len + cnt, from = -1, nf = 0;
        for (int n = SPEC_NGRAM_MAX; n >= SPEC_NGRAM_MIN && from < 0; n--) {
            if (L < n + 1) continue;
            // the most recent earlier occurrence (not the pattern itself at the end)
            for (int i = L - n - 1; i >= 0; i--) {
                int j = 0;
                while (j < n && SQ(i + j) == SQ(L - n + j)) j++;
                if (j == n) { from = i + n; nf = n; break; }
            }
        }
        if (from < 0) break;
        if (!*first_n) *first_n = nf;
        int take = k - cnt < L - from ? k - cnt : L - from;
        for (int j = 0; j < take; j++) out[cnt + j] = SQ(from + j); // reads only out[< cnt]
        cnt += take;
    }
#undef SQ
    return cnt;
}

// what guessing costs and gains, measured during the reply (times < 0 = not measured yet)
typedef struct {
    double t_one;                        // seconds per token-by-token step
    double t_ver[SPEC_MAX_DRAFT + 1];    // seconds per step with k guesses
    double acc[SPEC_NGRAM_MAX + 1];      // chance that a guess after an n-token match is right
} spec_tuner_t;

static void spec_tuner_init(spec_tuner_t *t) {
    t->t_one = -1.0;
    for (int k = 0; k <= SPEC_MAX_DRAFT; k++) t->t_ver[k] = -1.0;
    for (int n = 0; n <= SPEC_NGRAM_MAX; n++) t->acc[n] = SPEC_PRIOR;
}

// estimated time of a step with k guesses: measured, or from the measured cost per guess
static double spec_cost(const spec_tuner_t *t, int k) {
    double t1 = t->t_one >= 0 ? t->t_one : 1.0;
    if (k == 0) return t1;
    if (t->t_ver[k] >= 0) return t->t_ver[k];
    double sum = 0.0;
    int cnt = 0;
    for (int j = 1; j <= SPEC_MAX_DRAFT; j++)
        if (t->t_ver[j] >= 0) { double d = (t->t_ver[j] - t1) / j; sum += d > 0 ? d : 0; cnt++; }
    // nothing measured yet: assume a guess costs half a step
    return t1 + k * (cnt ? sum / cnt : 0.5 * t1);
}

// the number of guesses (≤ kmax) with the most expected tokens per second
static int spec_best_k(spec_tuner_t *t, int n, int kmax) {
    double a = t->acc[n], best = 1.0 / spec_cost(t, 0), e = 1.0, p = 1.0;
    int best_k = 0;
    for (int k = 1; k <= kmax; k++) {
        p *= a;
        e += p;   // tokens per step: the guessed run that is right + the model's own next token
        double r = e / spec_cost(t, k);
        if (r > best) { best = r; best_k = k; }
    }
    // drift back towards the prior so that guessing is tried again later
    if (best_k == 0) t->acc[n] += 0.02 * (SPEC_PRIOR - t->acc[n]);
    return best_k;
}

static void spec_time(double *slot, double v) { *slot = *slot < 0 ? v : *slot + SPEC_EMA * (v - *slot); }

// right: guesses kept, then one wrong guess unless all were kept
static void spec_result(spec_tuner_t *t, int n, int right, int wrong) {
    for (int i = 0; i < right; i++) t->acc[n] += SPEC_EMA * (1.0 - t->acc[n]);
    if (wrong) t->acc[n] -= SPEC_EMA * t->acc[n];
}

typedef struct { int n_gen, steps, drafted, accepted; } spec_stats_t;
enum { GEN_STOP, GEN_MAX, GEN_CTX_FULL, GEN_ABORT, GEN_ERROR };

// " | spec: 113/269 guesses kept, 1.60 tok/step" — empty when nothing was guessed
static const char *spec_summary(const spec_stats_t *st, char *buf, size_t size) {
    buf[0] = 0;
    if (st->steps == 0) return buf;
    int steps = st->n_gen - st->accepted;   // every step ends with one token of the model's own
    snprintf(buf, size, " | spec: %d/%d guesses kept, %.2f tok/step", st->accepted, st->drafted,
             (double)st->n_gen / (steps > 0 ? steps : 1));
    return buf;
}

// generates the reply. Before: m->logits = the logits after hist[0..*n_hist) (the cache contents,
// hist[p] at position p; room for n_ctx). on_tok gets each reply token (not the stop token) and
// returns 0 to stop. max <= 0: no limit. n_draft = most guesses per step (0: token by token).
// After: *n_hist = the cache length (the reply except possibly its last token, never fed back).
// Returns GEN_*.
static int spec_generate(model_t *m, tok_t *tk, sampler_t *sp, int *hist, int *n_hist, int max,
                         int n_draft, int (*on_tok)(void *ctx, int tok), void *ctx, spec_stats_t *st) {
    int n_ctx = m->n_ctx, nv = m->n_vocab, pos = *n_hist, end = GEN_STOP;
    int draft[SPEC_MAX_DRAFT], batch[SPEC_MAX_DRAFT + 1];
    if (n_draft > SPEC_MAX_DRAFT) n_draft = SPEC_MAX_DRAFT;
    memset(st, 0, sizeof(*st));
    spec_tuner_t tu;
    spec_tuner_init(&tu);
    int fixed = getenv("FASTGGUF_SPEC_FIXED") != NULL; // always the full length (to measure costs)

    int cur = sample_next(sp, tk, m->logits, nv, hist, pos);
    for (;;) {
        if (tok_is_stop(tk, cur)) { end = GEN_STOP; break; }
        if (!on_tok(ctx, cur)) { end = GEN_ABORT; break; }
        st->n_gen++;
        if (max > 0 && st->n_gen >= max) { end = GEN_MAX; break; }
        if (pos >= n_ctx) { end = GEN_CTX_FULL; break; }
        hist[pos] = cur;
        // guesses must fit in the context, and there is no point guessing past max_tokens
        int kmax = n_draft;
        if (kmax > n_ctx - pos - 1) kmax = n_ctx - pos - 1;
        if (max > 0 && kmax > max - st->n_gen - 1) kmax = max - st->n_gen - 1;
        int nd = 0, ng = 0;
        if (kmax > 0) {
            nd = spec_find_draft(hist, pos + 1, kmax, draft, &ng);
            if (ng > 0 && !fixed) {
                int k = spec_best_k(&tu, ng, nd);
                if (nd > k) nd = k;
            }
        }

        double t0 = now_sec();
        if (nd == 0) {
            if (!forward(m, cur, pos)) { end = GEN_ERROR; break; }
            spec_time(&tu.t_one, now_sec() - t0);
            pos++;
            cur = sample_next(sp, tk, m->logits, nv, hist, pos);
            continue;
        }

        batch[0] = cur;
        memcpy(batch + 1, draft, (size_t)nd * sizeof(int));
        if (forward_verify(m, batch, nd + 1, pos) != 0) { end = GEN_ERROR; break; }
        spec_time(&tu.t_ver[nd], now_sec() - t0);
        pos++;
        st->steps++;
        st->drafted += nd;
        // row j predicts the token after batch[j]: keep guesses while they match
        end = -1;
        for (int j = 0; j <= nd; j++) {
            int t = sample_next(sp, tk, m->vlogits + (size_t)j * nv, nv, hist, pos);
            if (j == nd || t != draft[j]) {
                spec_result(&tu, ng, j, j < nd);
                cur = t;   // not in the cache yet: fed back by the next step
                break;
            }
            // the guess was right: it is already in the cache at this position
            if (tok_is_stop(tk, t)) { end = GEN_STOP; break; }
            if (!on_tok(ctx, t)) { end = GEN_ABORT; break; }
            st->n_gen++;
            st->accepted++;
            hist[pos++] = t;
            if (max > 0 && st->n_gen >= max) { end = GEN_MAX; break; }
        }
        if (end >= 0) break;
    }
    *n_hist = pos;
    if (getenv("FASTGGUF_SPEC_DEBUG")) {
        printf("\n[spec-debug] ms/step: 1 token %.1f | +k guesses", tu.t_one * 1e3);
        for (int k = 1; k <= SPEC_MAX_DRAFT; k++) printf(" %.1f", tu.t_ver[k] * 1e3);
        printf(" | right after an n=%d..%d match:", SPEC_NGRAM_MIN, SPEC_NGRAM_MAX);
        for (int n = SPEC_NGRAM_MIN; n <= SPEC_NGRAM_MAX; n++) printf(" %.2f", tu.acc[n]);
        printf("\n");
    }
    return end;
}

static int chat_print_tok(void *ctx, int tok) {
    tok_print((tok_t *)ctx, tok);
    fflush(stdout);
    return 1;
}

// max_tokens <= 0 = unlimited (until a stop token or the context is full); spec < 0 = default
static int cmd_chat(const char *path, int n_ctx, int max_tokens, sampler_t *smp, int spec) {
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
    int n_draft = spec_draft_len(m, spec);
    if (n_draft > 0)
        printf("[Spec] up to %d tokens guessed per step from the conversation (--spec 0 = off)\n", n_draft);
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

        // the reply — several tokens per step when the guesses from the conversation are right
        double t1 = now_sec();
        spec_stats_t st;
        int end = spec_generate(m, &tk, smp, hist, &pos, max_tokens, n_draft, chat_print_tok, &tk, &st);
        out_flush_pending();
        if (end == GEN_CTX_FULL) printf("\n[context full]");
        if (end == GEN_ERROR) { printf("\n[ERROR in gen - conversation reset]\n"); pos = 0; }
        double t_gen = now_sec() - t1;
        char sbuf[96];
        printf("\n[prompt: %.1fs (%.2f tok/s) | gen: %d tok @ %.2f tok/s%s]\n",
               t_prompt, n_ids / (t_prompt > 0 ? t_prompt : 1),
               st.n_gen, st.n_gen / (t_gen > 0 ? t_gen : 1), spec_summary(&st, sbuf, sizeof(sbuf)));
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
// =========================================================================
// Tokenizer self-test (as RUST/src/toktest.rs): llama.cpp's Unicode classes, the pre-tokenizer
// splits of a few texts and the merge order on a tiny vocabulary; with a model (`fastgguf selftest
// model.gguf`), a few fixed texts must give the token ids llama.cpp gives (taken from bitnet.cpp's
// llama-completion --verbose-prompt for Llama 3.2, Qwen2.5 and BitNet b1.58 2B-4T)
// =========================================================================

static void tt_report(const char *name, int ok, const char *detail, int *fails) {
    printf("%-28s %s %s\n", name, detail, ok ? "OK" : "FAIL");
    if (!ok) (*fails)++;
}

// the words of a text after the pre-tokenizer, against the expected ones (want ends with NULL)
static int tt_words(int pre, const char *text, const char *const *want, int *n_words) {
    size_t n = strlen(text);
    uint32_t *cp = (uint32_t *)malloc((n + 1) * sizeof(uint32_t));
    uint8_t *k = (uint8_t *)malloc(n + 1);
    int nc = 0;
    for (size_t i = 0; i < n;) {
        i += utf8_cpt((const uint8_t *)text + i, n - i, &cp[nc]);
        k[nc] = ucd_class(cp[nc]);
        nc++;
    }
    ivec_t ends = {0};
    pre_split(pre, cp, k, nc, &ends);
    int ok = 1, w = 0;
    for (int i = 0, s = 0; i < ends.n; s = ends.v[i++], w++) {
        char buf[256];
        int bl = 0;
        for (int j = s; j < ends.v[i] && bl < 240; j++) bl += utf8_put(cp[j], (uint8_t *)buf + bl);
        buf[bl] = 0;
        if (!want[w] || strcmp(buf, want[w]) != 0) ok = 0;
        if (!want[w]) break;
    }
    if (ok && want[w]) ok = 0;
    *n_words = ends.n;
    free(ends.v);
    free(cp);
    free(k);
    return ok;
}

// a BPE tokenizer of a vocabulary and its merges, with nothing else
static void tok_from_vocab(tok_t *t, char **tokens, int n, char **merges, int nm, int pre, int ignore) {
    memset(t, 0, sizeof(*t));
    t->tokens = tokens;
    t->n_tokens = n;
    t->is_bpe = 1;
    t->bos_id = -1;
    bpe_byte_maps(t);
    tok_build_map(t);
    kv_t mk;
    memset(&mk, 0, sizeof(mk));
    mk.kind = KV_STR_ARR;
    mk.sarr = merges;
    mk.sarr_n = (size_t)nm;
    tok_build_bpe(t, &mk, pre, ignore);
}

static int tt_encode_is(tok_t *t, const char *text, const int *want, int nwant, char *detail) {
    int n = 0;
    int *ids = tok_encode(t, text, 0, &n);
    int ok = n == nwant;
    for (int i = 0; ok && i < n; i++) ok = ids[i] == want[i];
    size_t l = strlen(detail);
    snprintf(detail + l, 200 - l, "[");
    for (int i = 0; i < n; i++) { l = strlen(detail); snprintf(detail + l, 200 - l, i ? ", %d" : "%d", ids[i]); }
    l = strlen(detail);
    snprintf(detail + l, 200 - l, "] ");
    free(ids);
    return ok;
}

static void toktest_basic(int *fails) {
    // classes: 1 letter, 2 number, 4 punctuation, 8 whitespace
    static const struct { uint32_t cp; uint8_t k; } cls[] = {
        {'a', 1}, {'Z', 1}, {'5', 2}, {' ', 8}, {'\t', 8}, {'\n', 8}, {'!', 4}, {'\'', 4}, {'_', 4}, {'$', 0}, {'`', 0},
        {'+', 0}, {0xA0, 8}, {0x3000, 8}, {0xE9, 1}, {0x4E2D, 1}, {0xB2, 2}, {0x662, 2}, {0x2014, 4},
        {0x201C, 4}, {0x20AC, 0}, {0x1F642, 0}, {0x301, 0}, {0x10FFFF, 0},
    };
    int ncls = (int)(sizeof(cls) / sizeof(cls[0])), bad = 0;
    char detail[200] = "";
    for (int i = 0; i < ncls; i++)
        if (ucd_class(cls[i].cp) != cls[i].k) { bad++; size_t l = strlen(detail); snprintf(detail + l, 200 - l, "U+%04X ", (unsigned)cls[i].cp); }
    char d2[240];
    snprintf(d2, sizeof(d2), "%d code points, wrong: %s", ncls, detail);
    tt_report("unicode classes", bad == 0, d2, fails);

    static const char *text = "I'M sure  we'll\n\n 123456 x\xc2\xb2!!\t";
    static const char *const w_llama3[] = { "I", "'M", " sure", " ", " we", "'ll", "\n\n", " ", "123", "456", " x", "\xc2\xb2", "!!", "\t", NULL };
    static const char *const w_qwen2[] = { "I", "'M", " sure", " ", " we", "'ll", "\n\n", " ", "1", "2", "3", "4", "5", "6", " x", "\xc2\xb2", "!!", "\t", NULL };
    static const char *const w_gpt2[] = { "I", "'", "M", " sure", " ", " we", "'ll", "\n\n", " 123456", " x", "\xc2\xb2", "!!", "\t", NULL };
    static const char *const w_default[] = { "I", "'", "M", " sure", " ", " we", "'", "ll", "\n\n", " ", "123", "456", " x", "\xc2\xb2", "!!", "\t", NULL };
    static const char *const w_crlf[] = { "a", " \r\n", " ", " b", "   ", NULL };
    struct { int pre; const char *text; const char *const *want; } cases[] = {
        { PRE_LLAMA3, text, w_llama3 }, { PRE_QWEN2, text, w_qwen2 }, { PRE_GPT2, text, w_gpt2 },
        { PRE_DEFAULT, text, w_default }, { PRE_LLAMA3, "a \r\n  b   ", w_crlf },
    };
    for (int i = 0; i < 5; i++) {
        int nw = 0, ok = tt_words(cases[i].pre, cases[i].text, cases[i].want, &nw);
        char name[64], d[64];
        snprintf(name, sizeof(name), "pre-tokenizer %s", pre_names[cases[i].pre]);
        snprintf(d, sizeof(d), "%d words", nw);
        tt_report(name, ok, d, fails);
    }

    // merges on a vocabulary of a few letters: the lowest rank first, then the leftmost pair
    char *vocab[] = { "a", "b", "c", "ab", "bc", "abc", "aa", "aaa", "abcd", "d" };
    char *m1[] = { "b c", "a b", "a bc" }, *m2[] = { "a b", "b c", "a bc" }, *m3[] = { "a a" }, *m4[] = { "a b" };
    tok_t t;
    int ok = 1;
    char d[200] = "";
    static const int r1[] = { 5 }, r2[] = { 3, 2 }, r3[] = { 6, 0 }, r4[] = { 8 }, r5[] = { 3, 2, 9 };
    tok_from_vocab(&t, vocab, 10, m1, 3, PRE_GPT2, 0); ok &= tt_encode_is(&t, "abc", r1, 1, d); tok_free(&t);
    tok_from_vocab(&t, vocab, 10, m2, 3, PRE_GPT2, 0); ok &= tt_encode_is(&t, "abc", r2, 2, d); tok_free(&t);
    tok_from_vocab(&t, vocab, 10, m3, 1, PRE_GPT2, 0); ok &= tt_encode_is(&t, "aaa", r3, 2, d); tok_free(&t);
    tok_from_vocab(&t, vocab, 10, m4, 1, PRE_LLAMA3, 1); ok &= tt_encode_is(&t, "abcd", r4, 1, d); tok_free(&t);
    tok_from_vocab(&t, vocab, 10, m4, 1, PRE_LLAMA3, 0); ok &= tt_encode_is(&t, "abcd", r5, 3, d); tok_free(&t);
    tt_report("BPE merge order", ok, d, fails);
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
static const int toktest_bitnet_prose[] = {
    3246, 380, 1105, 7784, 6, 83, 11204, 25, 814, 6, 265, 32267, 13, 358, 6, 44,
    2771, 584, 6, 657, 1518, 220, 18, 315, 1124, 2345, 37860, 810, 0, 220, 1, 8161,
    6, 83, 1, 22743, 11, 433, 6, 82, 435, 4069, 6, 50, 842, 13,
    -1};
static const int toktest_bitnet_code[] = {
    8998, 1925, 368, 220, 90, 198, 262, 1095, 865, 220, 28, 7638, 21362, 16, 11, 220,
    17, 11, 220, 18, 5378, 220, 322, 220, 27, 14506, 62, 6797, 29, 1618, 198, 197,
    333, 865, 13, 2963, 368, 220, 10123, 220, 17, 220, 7827, 379, 220, 5947, 220, 1,
    64, 59, 77, 1, 220, 90, 471, 7777, 5175, 1237, 220, 92, 198, 262, 865, 13,
    2058, 1020, 2235, 23236, 85, 91, 348, 220, 9, 220, 17, 570, 1264, 28738, 72, 843,
    13867, 198, 92,
    -1};
static const int toktest_bitnet_numbers[] = {
    644, 220, 2366, 19, 11, 220, 4513, 10961, 22, 1274, 7318, 220, 3, 18, 13, 975,
    220, 7, 269, 220, 717, 11, 12901, 13, 17458, 15406, 8, 1855, 26, 1650, 220, 14148,
    12, 18089, 24, 520, 220, 605, 25, 966, 5298, 13, 220, 15, 13, 20, 4, 315,
    220, 16, 68, 12, 24, 374, 220, 18, 87, 2753, 1109, 348, 17, 13, 15, 13,
    16,
    -1};
static const int toktest_bitnet_unicode[] = {
    34, 2642, 978, 95980, 588, 220, 2345, 220, 2118, 54382, 863, 220, 1981, 105180, 102158, 16144,
    57933, 62903, 71634, 11, 73958, 17161, 11, 104008, 32179, 11, 80584, 28089, 8341, 115388, 0, 111895,
    103645, 28584, 9468, 239, 235, 9468, 237, 121, 865, 30556, 220, 27154, 220, 110546, 109321, 110546,
    124079, 220, 4194, 5792,
    -1};
static const int toktest_bitnet_spaces[] = {
    64, 220, 293, 256, 272, 197, 197, 67, 271, 198, 68, 2355, 220, 282, 20959, 342,
    75625, 256, 842, 262,
    -1};

static const int *const toktest_llama3[5] = { toktest_llama3_prose, toktest_llama3_code, toktest_llama3_numbers, toktest_llama3_unicode, toktest_llama3_spaces };
static const int *const toktest_qwen2[5] = { toktest_qwen2_prose, toktest_qwen2_code, toktest_qwen2_numbers, toktest_qwen2_unicode, toktest_qwen2_spaces };
static const int *const toktest_bitnet[5] = { toktest_bitnet_prose, toktest_bitnet_code, toktest_bitnet_numbers, toktest_bitnet_unicode, toktest_bitnet_spaces };

// fixed texts → llama.cpp's ids, for the vocabularies they were taken from
static void toktest_model(const char *path, int *fails) {
    static const struct {
        const char *name;
        int pre;
        int probe_id[2];
        const char *probe[2]; // tokens that tell the vocabulary apart (GPT-2 characters)
        const int *const *ids;
    } sets[3] = {
        { "Llama 3", PRE_LLAMA3, { 1380, 3246 }, { "\xc4\xa0trans", "Trans" }, toktest_llama3 },
        { "Qwen2", PRE_QWEN2, { 3167, 151657 }, { "Trans", "<tool_call>" }, toktest_qwen2 },
        // BitNet b1.58 2B-4T: the Llama 3 vocabulary without tokenizer.ggml.pre
        { "BitNet", PRE_DEFAULT, { 1380, 3246 }, { "\xc4\xa0trans", "Trans" }, toktest_bitnet },
    };
    static const char *labels[5] = { "prose", "code", "numbers", "unicode", "spaces" };
    gguf_t g;
    tok_t tk;
    if (gguf_open_ex(&g, path, 1) != 0) { tt_report("tokenizer", 0, path, fails); return; }
    if (tok_load(&tk, &g) != 0) { tt_report("tokenizer", 0, path, fails); gguf_close(&g); return; }
    int si = -1;
    for (int s = 0; s < 3 && si < 0; s++) {
        if (!tk.has_merges || tk.pre != sets[s].pre) continue;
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
    //     inputs; odd row count and a batch that is not a multiple of 32 exercise every path
    {
        int cols = 512, rows = 37, nbt = 45;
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
            int ok = rel < 1e-5 && !fail;
            printf("%-5s batch GEMM vs single kernel: rel_err=%.2e %s\n", gt[k].name, rel, ok ? "OK" : "FAIL");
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

        // a few tokens at once (speculative decoding) through matmul on the repacked tensor
        {
            tensor_t t;
            memset(&t, 0, sizeof(t));
            t.type = T_Q4_K; t.n_dims = 2; t.ne[0] = (uint64_t)cols; t.ne[1] = (uint64_t)rows;
            t.data = w; t.nbytes = stride * rows; t.rp = (const uint8_t *)rpk;
            matvec_init_scratch(cols);
            int ldx = cols + 5, ldy = rows + 3;
            double fe = 0;
            for (int nb = 2; nb <= FG_FEW; nb += FG_FEW - 2) {
                float *xs = (float *)malloc((size_t)nb * ldx * sizeof(float));
                float *ys = (float *)malloc((size_t)nb * ldy * sizeof(float));
                for (int i = 0; i < nb * ldx; i++) xs[i] = (float)(rand() % 2000 - 1000) / 500.0f;
                matmul(&t, xs, ldx, ys, ldy, nb);
                for (int b = 0; b < nb; b++) {
                    quantize_q8k(xs + (size_t)b * ldx, xk, cols);
                    for (int r = 0; r < rows; r++) {
                        float ref = dot_q4_K_q8k(w + (uint64_t)r * stride, xk, nbl);
                        double e = fabs(ref - ys[(size_t)b * ldy + r]) / (fabs(ref) + 1.0);
                        if (e > fe) fe = e;
                    }
                }
                free(xs); free(ys);
            }
            printf("Q4_K  repacked few-token matmul vs single: rel_err=%.2e %s\n", fe, fe < 1e-5 ? "OK" : "FAIL");
            if (fe >= 1e-5) fails++;
        }
        free(w); free(x); free(xk); free(rpk);
    }

    // --- speculative decoding: the guesses copied from the conversation ---
    {
        int d[8], n, c, ok = 1;
        static const int s1[] = { 1, 2, 3, 4, 5, 9, 1, 2 };          // the 2-token match goes on 3 4 5
        c = spec_find_draft(s1, 8, 3, d, &n);
        ok &= c == 3 && n == 2 && d[0] == 3 && d[1] == 4 && d[2] == 5;
        static const int s2[] = { 1, 2, 6, 7, 1, 2, 8, 0, 7, 1, 2 };  // the longest match wins: "7 1 2" → 8
        c = spec_find_draft(s2, 11, 1, d, &n);
        ok &= c == 1 && n == 3 && d[0] == 8;
        static const int s3[] = { 5, 6, 5, 6 };                      // a short continuation is extended
        c = spec_find_draft(s3, 4, 4, d, &n);
        ok &= c == 4 && n > 0;
        for (int i = 0; i < c; i++) ok &= d[i] == 5 || d[i] == 6;
        static const int s4[] = { 1, 2, 3, 4 };                      // nothing repeated: no guess
        c = spec_find_draft(s4, 4, 4, d, &n);
        ok &= c == 0 && n == 0;
        printf("speculative draft lookup %s\n", ok ? "OK" : "FAIL");
        if (!ok) fails++;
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

    // --- RoPE: linear scaling 0.5 at position 2p = no scaling at p, and really differs from no scaling ---
    {
        float a[512], b[512], c[512];
        for (int i = 0; i < 512; i++) a[i] = b[i] = c[i] = (float)(rand() % 2000 - 1000) / 500.0f;
        apply_rope(a, 512, 1234, 256, 256, 1e6, 0.5, NULL, 1);
        apply_rope(b, 512, 617, 256, 256, 1e6, 1.0, NULL, 1);
        apply_rope(c, 512, 1234, 256, 256, 1e6, 1.0, NULL, 1);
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

    toktest_basic(&fails);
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
            for (int i = 0; i < n; i++) free(msgs[i].content);
            return -1;
        }
        const char *obj_end = json_value_end(p);
        // copy the object to isolate it
        size_t olen = (size_t)(obj_end - p);
        char *obj = (char *)malloc(olen + 1);
        if (!obj) { for (int i = 0; i < n; i++) free(msgs[i].content); return -1; }
        memcpy(obj, p, olen);
        obj[olen] = 0;

        const char *rv = json_field(obj, "role");
        const char *cv = json_field(obj, "content");
        if (rv && cv) {
            json_string(rv, msgs[n].role, sizeof(msgs[n].role));
            size_t clen = strlen(obj);
            msgs[n].content = (char *)malloc(clen + 1);
            if (!json_string(cv, msgs[n].content, (int)clen + 1))
                msgs[n].content[0] = 0;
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
"try{const r=await fetch('/v1/chat/completions',{method:'POST',"
"headers:{'Content-Type':'application/json'},"
"body:JSON.stringify({messages:hist,stream:true,max_tokens:1024,"
"model:mo.value,mode:md.value,rounds:+document.getElementById('rn').value||2})});"
"const rd=r.body.getReader(),dec=new TextDecoder();let buf='',out='';"
"for(;;){const{done,value}=await rd.read();if(done)break;buf+=dec.decode(value,{stream:true});"
"let i;while((i=buf.indexOf('\\n\\n'))>=0){const ln=buf.slice(0,i).trim();buf=buf.slice(i+2);"
"if(!ln.startsWith('data:'))continue;const d=ln.slice(5).trim();if(d==='[DONE]')continue;"
"try{const j=JSON.parse(d);const c=j.choices[0].delta.content;"
"if(c){out+=c;el.textContent=out;log.scrollTop=log.scrollHeight}}catch(e){}}}"
"hist.push({role:'assistant',content:out});st.textContent='ready'}"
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
    int n_draft;   // most tokens guessed per step (speculative decoding), 0 = off
    char jname[768];   // the name JSON-escaped, for the replies (a file name may contain " or \)
} engine_t;

// where run_engine's reply goes: the text, and SSE chunks when streaming
typedef struct {
    engine_t *e;
    sock_t sock;   // SOCK_INVALID: not streaming
    size_t cap, n;
    char *txt;
} engine_out_t;

static int engine_tok(void *ctx, int tok) {
    engine_out_t *o = (engine_out_t *)ctx;
    char tbuf[512], ebuf[1200], chunk[2400];   // chunk: ~150 fixed + jname (< 768) + ebuf (< 1200)
    int tn = tok_text(&o->e->tk, tok, tbuf, sizeof(tbuf));
    if (tn <= 0) return 1;
    if (o->n + tn + 1 > o->cap) {
        char *nt = (char *)realloc(o->txt, (size_t)o->cap * 2);
        if (!nt) return 0;   // out of memory: end the reply
        o->txt = nt;
        o->cap *= 2;
    }
    memcpy(o->txt + o->n, tbuf, tn);
    o->n += tn;
    if (o->sock == SOCK_INVALID) return 1;
    json_escape(tbuf, tn, ebuf, sizeof(ebuf));
    int cn = snprintf(chunk, sizeof(chunk),
        "data: {\"id\":\"chatcmpl-fg\",\"object\":\"chat.completion.chunk\",\"model\":\"%s\","
        "\"choices\":[{\"index\":0,\"delta\":{\"content\":\"%s\"},"
        "\"finish_reason\":null}]}\n\n", o->e->jname, ebuf);
    if (cn >= (int)sizeof(chunk)) cn = (int)sizeof(chunk) - 1;   // never send past the buffer
    return send_all(o->sock, chunk, cn) == 0;   // 0 = the client disconnected
}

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
    e->n_draft = spec_draft_len(e->m, -1);
    return 0;
}

// --- run one engine on a conversation (shared by the single/parallel/chain modes) ---
// builds the prompt (dropping the oldest turns when the context overflows), reuses the prefix cache,
// generates, and returns the text (malloc — the caller frees it). Does not free msgs.
// valid stream_sock: streams SSE chunks; non-NULL label: streams a section header before the tokens.
// status: 0 success | 1 context does not fit | 2 forward failed | 3 client disconnected
static char *run_engine(engine_t *e, msg_t *msgs, int n_msgs, int max_tokens,
                        sock_t stream_sock, const char *label, sampler_t *sp,
                        int *status, int *out_prompt_toks, int *out_gen_toks) {
    model_t *m = e->m;
    tok_t *tk = &e->tk;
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
    }
    // SWA layers are ring buffers: the window may have moved — if it is no longer resident, re-ingest from scratch
    if (keep > 0 && m->n_swa > 0) {
        for (int il = 0; il < m->n_kv_from_start; il++) {
            if (!m->is_swa[il]) continue;
            int oldest_needed = keep + 1 - m->n_swa;
            if (oldest_needed < 0) oldest_needed = 0;
            // speculative guesses may have been written past seq_len (kv_end)
            int oldest_resident = (m->kv_end > m->seq_len ? m->kv_end : m->seq_len) - m->cache_cap[il];
            if (oldest_resident < 0) oldest_resident = 0;
            if (oldest_needed < oldest_resident) keep = 0;
            break;
        }
    }

    printf("[%s] %d msgs, %d prompt tokens (%d cached), max_gen=%d, stream=%d\n",
           e->name, n_msgs, n_ids, keep, max_tokens, stream);

    char ebuf[1200], chunk[2400];   // chunk: ~150 fixed + jname (< 768) + ebuf (< 1200)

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
    int pos = keep;
    m->seq_len = keep;
    double t0 = now_sec();
    float *logits = forward_batch(m, ids + keep, n_ids - keep, keep);
    if (logits) {
        for (int i = keep; i < n_ids; i++) m->seq_ids[m->seq_len++] = ids[i];
        pos = n_ids;
    }
    free(ids);
    if (!logits) { *status = 2; return NULL; }
    double t_prompt = now_sec() - t0;

    // the reply — several tokens per step when the guesses from the conversation are right
    (void)pos;
    engine_out_t eo = { e, stream_sock, 65536, 0, NULL };
    eo.txt = (char *)malloc(eo.cap);
    double t1 = now_sec();
    spec_stats_t st;
    int end = spec_generate(m, tk, sp, m->seq_ids, &m->seq_len, max_tokens, e->n_draft, engine_tok, &eo, &st);
    if (end == GEN_ABORT) { free(eo.txt); *status = 3; return NULL; }   // client disconnected
    if (end == GEN_ERROR) printf("[%s] forward failed\n", e->name);
    int n_gen = st.n_gen;
    double t_gen = now_sec() - t1;
    char sbuf[96];
    printf("[%s] done: prompt %.1fs (%.1f t/s, %d reused) | gen %d tok @ %.2f t/s%s\n",
           e->name, t_prompt, (n_ids - keep) / (t_prompt > 0 ? t_prompt : 1), keep,
           n_gen, n_gen / (t_gen > 0 ? t_gen : 1), spec_summary(&st, sbuf, sizeof(sbuf)));

    char *out_txt = eo.txt;
    out_txt[eo.n] = 0;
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
            char *t = run_engine(&engs[i], msgs, n_msgs, max_tokens, ss, engs[i].name, &smp,
                                 &status, &pt, &gt);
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
                strcpy(cm[cn].role, "assistant"); cm[cn].content = draft; cn++;
                strcpy(cm[cn].role, "user");      cm[cn].content = (char *)CHAIN_REFINE_MSG; cn++;
            }
            char label[192];
            snprintf(label, sizeof(label), "%s%s", e->name,
                     i == n_stages - 1 ? " (final)" : (i ? " (refine)" : " (draft)"));
            char *t = run_engine(e, cm, cn, max_tokens, ss, label, &smp, &status, &pt, &gt);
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
                             NULL, &smp, &status, &pt, &gt);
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
                "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"%s\"},"
                "\"finish_reason\":\"stop\"}],"
                "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d}}",
                resp_model, esc, sum_p, sum_g, sum_p + sum_g);
        }
        http_reply(s, 200, "application/json", resp, rn);
        free(resp);
        free(esc);
    }

done_free:
    for (int i = 0; i < n_texts; i++) free(texts[i]);
    for (int i = 0; i < n_msgs; i++) free(msgs[i].content);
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
    printf("  spec   :");
    for (int i = 0; i < n_models; i++) printf(" [%s] %s", engs[i].name, engs[i].n_draft > 0 ? "on" : "off");
    printf(" (up to %d tokens guessed per step, FASTGGUF_SPEC=0 = off)\n", SPEC_MAX_DRAFT);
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

// chat options after the path: positional [ctx] then --temp/--top-k/... — returns 0, or 1 on error
MAYBE_UNUSED static int parse_chat_args(char **argv, int from, int argc, int *ctx, int *max_tokens, sampler_t *smp,
                                        int *spec) {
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
        else if (strcmp(a, "--spec") == 0)           *spec = atoi(v) < 0 ? 0 : atoi(v);
        else { printf("unknown option %s\n", a); return 1; }
    }
    if (*ctx < 64) *ctx = 64;
    return 0;
}

#define CHAT_OPTIONS_HELP \
    "chat options: --temp 1.0 (0 = greedy)  --top-k 64 (0 = off)  --top-p 0.95\n" \
    "              --repeat-penalty 1.0 (1 = off)  --repeat-last-n 64\n" \
    "              --max-tokens 512 (0 = until stop)  --seed N\n" \
    "              --spec 7 (most tokens guessed per step from the conversation, 0 = off)\n"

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
    char *paths[MAX_MODELS];
    int port = 8080, ctx = 4096;
    if (argc == 2 && strcmp(argv[1], "gpu") == 0) return cmd_gpuinfo();
    int n_models = parse_serve_args(argv, 1, argc, paths, &port, &ctx);
    if (n_models == 0) {
        printf("Usage: fastgguf-server <model.gguf> [model2.gguf ... up to %d] [port] [ctx]\n"
               "       fastgguf-server gpu            list GPUs / check OpenCL support\n"
               "  defaults: port 8080, ctx 4096\n"
               "  GPU: uses a discrete NVIDIA/AMD GPU automatically when present (OpenCL).\n"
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
    if (argc < 2) {
        printf("Usage: fastgguf-console <model.gguf> [ctx] [options]   terminal chat\n"
               "       fastgguf-console inspect <model.gguf>\n"
               "       fastgguf-console dump    <model.gguf>\n"
               "       fastgguf-console tokenize <model.gguf> [text]   token ids of the text (or stdin), no BOS\n"
               "       fastgguf-console selftest [model.gguf ...]      kernels; with models also their tokenizer\n"
               "       fastgguf-console gpu                    list GPUs / check OpenCL support\n"
               "  GPU: uses a discrete NVIDIA/AMD GPU automatically when present (OpenCL).\n"
               "       models bigger than VRAM are split: first layers on GPU, rest on CPU.\n"
               "       FASTGGUF_GPU=on|off|auto  FASTGGUF_GPU_DEVICE=<n>\n"
               "       FASTGGUF_GPU_MEM=<GB>     cap GPU weight memory (e.g. 14)\n"
               "       FASTGGUF_GPU_LAYERS=<n>   offload exactly n layers\n"
               "  KV:  FASTGGUF_KV=turbo   TurboQuant KV cache ~7x smaller (K4+V4; Qwen auto K8)\n"
               "       FASTGGUF_KV=turbo8|turbo4|turbo2   force K8+V4 / K4+V4 / K4+V2 (max squeeze)\n"
               "  SPEC: FASTGGUF_SPEC=<n>|off   most tokens guessed per step (default 7 on CPU)\n"
               CHAT_OPTIONS_HELP);
        return 1;
    }
    if (strcmp(argv[1], "selftest") == 0) return cmd_selftest(argc, argv, 2);
    if (strcmp(argv[1], "gpu") == 0) return cmd_gpuinfo();
    if (strcmp(argv[1], "inspect") == 0 && argc > 2) return cmd_inspect(argv[2]);
    if (strcmp(argv[1], "dump") == 0 && argc > 2) return cmd_dump(argv[2]);
    if (strcmp(argv[1], "tokenize") == 0 && argc > 2) return cmd_tokenize(argv[2], argc, argv, 3);
    int ctx = 2048, max_tokens = 512, spec = -1;
    sampler_t smp = CHAT_SAMPLER_DEFAULTS;
    if (parse_chat_args(argv, 2, argc, &ctx, &max_tokens, &smp, &spec) != 0) return 1;
    return cmd_chat(argv[1], ctx, max_tokens, &smp, spec);
}

#endif
#if defined(FG_BUILD_FULL)

static int fg_body_full(int argc, char **argv) {
    common_init(&argc, &argv);

    if (argc < 2) {
        printf("Usage: fastgguf <chat|serve|inspect|dump|tokenize|gpu|selftest> <model.gguf> [...]\n"
               "  chat:  fastgguf chat model.gguf [ctx] [options]\n"
               "  serve: fastgguf serve model1.gguf [model2.gguf ...] [port 8080] [ctx 4096]\n"
               "  tokenize: fastgguf tokenize model.gguf [text]   token ids of the text (or stdin), no BOS\n"
               "  selftest: fastgguf selftest [model.gguf ...]    kernels; with models also their tokenizer\n"
               CHAT_OPTIONS_HELP
               "  GPU: FASTGGUF_GPU=on|off|auto  FASTGGUF_GPU_DEVICE=<n>  FASTGGUF_GPU_MEM=<GB>\n"
               "       FASTGGUF_GPU_LAYERS=<n>\n"
               "  SPEC: FASTGGUF_SPEC=<n>|off   most tokens guessed per step (speculative decoding, default 7 on CPU)\n"
               "  KV:  FASTGGUF_KV=turbo|turbo8|turbo4|turbo2   TurboQuant KV cache\n");
        return 1;
    }
    if (strcmp(argv[1], "selftest") == 0) return cmd_selftest(argc, argv, 2);
    if (strcmp(argv[1], "gpu") == 0) return cmd_gpuinfo();
    if (argc < 3) { printf("missing model path\n"); return 1; }

    if (strcmp(argv[1], "chat") == 0) {
        int ctx = 2048, max_tokens = 512, spec = -1;
        sampler_t smp = CHAT_SAMPLER_DEFAULTS;
        if (parse_chat_args(argv, 3, argc, &ctx, &max_tokens, &smp, &spec) != 0) return 1;
        return cmd_chat(argv[2], ctx, max_tokens, &smp, spec);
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
