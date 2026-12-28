// The C half of `cuda`: one device with its kernels, buffers and jobs, addressed by number. The driver and
// the run-time compiler are looked up when a device is opened. Every call validates what Blood passes in.
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef unsigned long long Ptr; // an address on the GPU
typedef void *Any;

// Signatures from cuda.h and nvrtc.h, under the names the libraries export.
#define DRIVER(X) \
    X(init, "cuInit", (unsigned)) \
    X(device, "cuDeviceGet", (int *, int)) \
    X(device_name, "cuDeviceGetName", (char *, int, int)) \
    X(device_attr, "cuDeviceGetAttribute", (int *, int, int)) \
    X(retain, "cuDevicePrimaryCtxRetain", (Any *, int)) \
    X(release, "cuDevicePrimaryCtxRelease_v2", (int)) \
    X(use, "cuCtxSetCurrent", (Any)) \
    X(room, "cuMemGetInfo_v2", (size_t *, size_t *)) \
    X(alloc, "cuMemAlloc_v2", (Ptr *, size_t)) \
    X(drop, "cuMemFree_v2", (Ptr)) \
    X(put, "cuMemcpyHtoD_v2", (Ptr, const void *, size_t)) \
    X(get, "cuMemcpyDtoH_v2", (void *, Ptr, size_t)) \
    X(clear, "cuMemsetD8_v2", (Ptr, unsigned char, size_t)) \
    X(copy_later, "cuMemcpyDtoDAsync_v2", (Ptr, Ptr, size_t, Any)) \
    X(fill_later, "cuMemsetD8Async", (Ptr, unsigned char, size_t, Any)) \
    X(load, "cuModuleLoadData", (Any *, const void *)) \
    X(unload, "cuModuleUnload", (Any)) \
    X(function, "cuModuleGetFunction", (Any *, Any, const char *)) \
    X(function_attr, "cuFuncGetAttribute", (int *, int, Any)) \
    X(launch, "cuLaunchKernel", (Any, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, Any, void **, void **)) \
    X(stream, "cuStreamCreate", (Any *, unsigned)) \
    X(stream_wait, "cuStreamSynchronize", (Any)) \
    X(stream_drop, "cuStreamDestroy_v2", (Any)) \
    X(event, "cuEventCreate", (Any *, unsigned)) \
    X(event_set, "cuEventRecord", (Any, Any)) \
    X(event_done, "cuEventQuery", (Any)) \
    X(event_wait, "cuEventSynchronize", (Any)) \
    X(event_ms, "cuEventElapsedTime_v2", (float *, Any, Any)) \
    X(event_drop, "cuEventDestroy_v2", (Any)) \
    X(explain, "cuGetErrorString", (int, const char **))
#define COMPILER(X) \
    X(create, "nvrtcCreateProgram", (Any *, const char *, const char *, int, const char *const *, const char *const *)) \
    X(compile, "nvrtcCompileProgram", (Any, int, const char *const *)) \
    X(log_size, "nvrtcGetProgramLogSize", (Any, size_t *)) \
    X(log, "nvrtcGetProgramLog", (Any, char *)) \
    X(code_size, "nvrtcGetCUBINSize", (Any, size_t *)) \
    X(code, "nvrtcGetCUBIN", (Any, char *)) \
    X(destroy, "nvrtcDestroyProgram", (Any *))
#define FIELD(name, symbol, args) int (*name) args;
static struct { DRIVER(FIELD) } cu;
static struct { COMPILER(FIELD) } rtc;
static int (*param_info)(Any, size_t, size_t *, size_t *); // newer drivers only

enum { ATTR_MAJOR = 75, ATTR_MINOR = 76, ATTR_INTEGRATED = 18, ATTR_DOUBLE = 87, FN_MOST_THREADS = 0 };
enum { OP_RUN = 0, OP_COPY = 2, OP_FILL = 3 };
enum { MAX_BUFFERS = 32, MAX_VALUES = 256 };

typedef struct { Any fn; int most; size_t params; } Fn;
typedef struct { Ptr at; uint64_t bytes; } Mem;
typedef struct {
    int device; Any context, stream;
    Any *modules; size_t module_count;
    Fn *fns; size_t fn_count;
    Mem *mems; size_t mem_count;
    char why[4000];
} Gpu;
typedef struct { Gpu *g; Any from, to; } Job;

static char open_why[400] = "";

#define FIND(name, symbol, args) if (!(*(void **)&TABLE.name = dlsym(lib, symbol))) { snprintf(open_why, sizeof open_why, "%s is missing from the library", symbol); return 0; }
static int find_driver(void) {
    static int found = 0;
    if (found) return 1;
    void *lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!lib) { snprintf(open_why, sizeof open_why, "no NVIDIA driver (libcuda.so.1)"); return 0; }
#define TABLE cu
    DRIVER(FIND)
#undef TABLE
    *(void **)&param_info = dlsym(lib, "cuFuncGetParamInfo");
    return found = 1;
}
static int find_compiler(void) {
    static int found = 0;
    static const char *names[] = {"libnvrtc.so", "libnvrtc.so.13", "libnvrtc.so.12", "/usr/local/cuda/lib64/libnvrtc.so"};
    if (found) return 1;
    void *lib = 0;
    for (int i = 0; i < 4 && !lib; i++) lib = dlopen(names[i], RTLD_NOW | RTLD_LOCAL);
    if (!lib) { snprintf(open_why, sizeof open_why, "no run-time compiler (libnvrtc.so): install the CUDA toolkit"); return 0; }
#define TABLE rtc
    COMPILER(FIND)
#undef TABLE
    return found = 1;
}

static int bad(Gpu *g, int code) {
    if (!code) return 0;
    const char *text = 0;
    cu.explain(code, &text);
    snprintf(g->why, sizeof g->why, "%s (CUDA error %d)", text ? text : "unknown error", code);
    return 1;
}
static Gpu *use(uint64_t h) { Gpu *g = (Gpu *)(uintptr_t)h; cu.use(g->context); return g; }
static uint64_t say(uint8_t *out, size_t room, const char *text) { size_t n = strlen(text); if (n > room) n = room; memcpy(out, text, n); return n; }
static int grow(void **list, size_t count, size_t each) {
    if (count & (count - 1)) return 1; // room is always a power of two
    void *p = realloc(*list, (count ? count * 2 : 1) * each);
    if (p) *list = p;
    return p != 0;
}
static Mem *mem(Gpu *g, uint64_t b) { return b < g->mem_count && g->mems[b].at ? &g->mems[b] : 0; }
static int fits(const Mem *b, uint64_t at, uint64_t bytes) { return b && at <= b->bytes && bytes <= b->bytes - at; }

uint64_t blood_cuda_open(void) {
    if (!find_driver()) return 0;
    Gpu *g = calloc(1, sizeof *g);
    if (!g) return 0;
    if (bad(g, cu.init(0)) || bad(g, cu.device(&g->device, 0)) || bad(g, cu.retain(&g->context, g->device))) { snprintf(open_why, sizeof open_why, "%.390s", g->why); free(g); return 0; }
    cu.use(g->context);
    if (bad(g, cu.stream(&g->stream, 0))) { snprintf(open_why, sizeof open_why, "%.390s", g->why); cu.release(g->device); free(g); return 0; }
    return (uint64_t)(uintptr_t)g;
}
uint64_t blood_cuda_open_why(uint8_t *out, size_t room) { return say(out, room, open_why); }
void blood_cuda_close(uint64_t h) {
    if (!h) return;
    Gpu *g = use(h);
    cu.stream_wait(g->stream);
    for (size_t i = 0; i < g->mem_count; i++) if (g->mems[i].at) cu.drop(g->mems[i].at);
    for (size_t i = 0; i < g->module_count; i++) cu.unload(g->modules[i]);
    cu.stream_drop(g->stream);
    cu.release(g->device);
    free(g->mems); free(g->fns); free(g->modules); free(g);
}
uint64_t blood_cuda_why(uint64_t h, uint8_t *out, size_t room) { return say(out, room, ((Gpu *)(uintptr_t)h)->why); }

// `what`: 0 name (written to `out`), 1 memory, 2 free memory, 3 shares memory with the processor?, 4 how many times
// slower 64-bit arithmetic is than 32-bit.
uint64_t blood_cuda_info(uint64_t h, uint32_t what, uint8_t *out, size_t room) {
    Gpu *g = use(h);
    char name[200] = "";
    size_t spare = 0, all = 0;
    int v = 0;
    if (what == 0) { cu.device_name(name, sizeof name, g->device); return say(out, room, name); }
    if (what <= 2) { cu.room(&spare, &all); return what == 1 ? all : spare; }
    cu.device_attr(&v, what == 3 ? ATTR_INTEGRATED : ATTR_DOUBLE, g->device);
    return (uint64_t)v;
}

int64_t blood_cuda_compile(uint64_t h, const uint8_t *source, size_t len, const uint8_t *defines, size_t defines_len) {
    Gpu *g = use(h);
    if (!find_compiler()) { snprintf(g->why, sizeof g->why, "%s", open_why); return -1; }
    char arch[40], define[200];
    int major = 0, minor = 0;
    cu.device_attr(&major, ATTR_MAJOR, g->device); cu.device_attr(&minor, ATTR_MINOR, g->device);
    snprintf(arch, sizeof arch, "-arch=sm_%d%d", major, minor);
    if (defines_len >= sizeof define) { snprintf(g->why, sizeof g->why, "the definition is too long"); return -1; }
    memcpy(define, defines, defines_len); define[defines_len] = 0;
    const char *options[] = {arch, "-std=c++17", define};
    char *text = malloc(len + 1), *code = 0;
    Any program = 0, module = 0;
    int64_t made = -1;
    if (!text) return -1;
    memcpy(text, source, len); text[len] = 0;
    if (rtc.create(&program, text, "kernels.cu", 0, 0, 0)) { snprintf(g->why, sizeof g->why, "the compiler didn't start"); goto done; }
    if (rtc.compile(program, defines_len ? 3 : 2, options)) {
        size_t size = 0;
        rtc.log_size(program, &size);
        char *log = calloc(1, size + 1);
        if (log) { rtc.log(program, log); snprintf(g->why, sizeof g->why, "%s", log); free(log); }
        if (!g->why[0]) snprintf(g->why, sizeof g->why, "the source didn't compile");
        goto done;
    }
    size_t size = 0;
    if (rtc.code_size(program, &size) || !(code = malloc(size)) || rtc.code(program, code)) { snprintf(g->why, sizeof g->why, "no compiled code"); goto done; }
    if (bad(g, cu.load(&module, code))) goto done;
    if (!grow((void **)&g->modules, g->module_count, sizeof *g->modules)) { cu.unload(module); goto done; }
    g->modules[g->module_count] = module;
    made = (int64_t)g->module_count++;
done:
    if (program) rtc.destroy(&program);
    free(text); free(code);
    return made;
}

int64_t blood_cuda_kernel(uint64_t h, const uint8_t *name, size_t len) {
    Gpu *g = use(h);
    char s[200];
    if (len >= sizeof s) return -1;
    memcpy(s, name, len); s[len] = 0;
    for (size_t i = g->module_count; i-- > 0;) {
        Fn f = {0};
        if (cu.function(&f.fn, g->modules[i], s)) continue;
        cu.function_attr(&f.most, FN_MOST_THREADS, f.fn);
        size_t at = 0, size = 0;
        if (param_info) for (size_t p = 0; !param_info(f.fn, p, &at, &size); p++) f.params = at + size;
        if (!grow((void **)&g->fns, g->fn_count, sizeof *g->fns)) return -1;
        g->fns[g->fn_count] = f;
        return (int64_t)g->fn_count++;
    }
    return -1;
}
uint64_t blood_cuda_most_threads(uint64_t h, uint64_t k) { Gpu *g = (Gpu *)(uintptr_t)h; return k < g->fn_count ? (uint64_t)g->fns[k].most : 0; }

int64_t blood_cuda_buffer(uint64_t h, uint64_t bytes) {
    Gpu *g = use(h);
    Mem m = {0, bytes < 16 ? 16 : bytes};
    if (bad(g, cu.alloc(&m.at, m.bytes))) return -1;
    if (bad(g, cu.clear(m.at, 0, m.bytes))) { cu.drop(m.at); return -1; }
    for (size_t i = 0; i < g->mem_count; i++) if (!g->mems[i].at) { g->mems[i] = m; return (int64_t)i; }
    if (!grow((void **)&g->mems, g->mem_count, sizeof *g->mems)) { cu.drop(m.at); return -1; }
    g->mems[g->mem_count] = m;
    return (int64_t)g->mem_count++;
}
void blood_cuda_free(uint64_t h, uint64_t b) {
    Gpu *g = use(h);
    Mem *m = mem(g, b);
    if (!m) return;
    cu.stream_wait(g->stream); // a job may still be using it
    cu.drop(m->at);
    m->at = 0;
}

static int64_t move(uint64_t h, uint64_t b, uint64_t at, void *outside, uint64_t bytes, int in) {
    Gpu *g = use(h);
    Mem *m = mem(g, b);
    if (!fits(m, at, bytes)) return -1;
    if (!bytes) return 0;
    return bad(g, in ? cu.put(m->at + at, outside, bytes) : cu.get(outside, m->at + at, bytes)) ? -1 : 0;
}
#define MOVES(T, N) \
    int64_t blood_cuda_write_##N(uint64_t h, uint64_t b, uint64_t at, const T *v, size_t n) { return at > UINT64_MAX / sizeof(T) ? -1 : move(h, b, at * sizeof(T), (void *)v, n * sizeof(T), 1); } \
    int64_t blood_cuda_read_##N(uint64_t h, uint64_t b, uint64_t at, T *v, size_t n) { return at > UINT64_MAX / sizeof(T) ? -1 : move(h, b, at * sizeof(T), v, n * sizeof(T), 0); }
MOVES(float, f32) MOVES(double, f64) MOVES(uint32_t, u32) MOVES(uint8_t, u8)

// One entry of a plan. Returns its length in words, or 0 if it's malformed. See `Plan` in cuda.blood.
static size_t check(Gpu *g, const uint32_t *p, size_t left) {
    if (!left) return 0;
    if (p[0] == OP_COPY) return left >= 4 && mem(g, p[1]) && fits(mem(g, p[2]), 0, mem(g, p[1])->bytes) ? 4 : 0;
    if (p[0] == OP_FILL) return left >= 3 && mem(g, p[1]) ? 3 : 0;
    // op kernel threads block buffers values
    if (p[0] != OP_RUN || left < 6 || p[1] >= g->fn_count || p[4] > MAX_BUFFERS || p[5] > MAX_VALUES) return 0;
    size_t len = 6 + (size_t)p[4] + p[5];
    const Fn *f = &g->fns[p[1]];
    if (len > left || !p[3] || p[3] > (uint32_t)f->most) return 0;
    if (f->params && f->params != 8 * (size_t)p[4] + 4 * (size_t)p[5] + 12) return 0;
    for (uint32_t q = 0; q < p[4]; q++) if (!mem(g, p[6 + q])) return 0;
    return len;
}

// Starts `plan`, run `rounds` times over.
uint64_t blood_cuda_start(uint64_t h, const uint32_t *plan, size_t len, uint32_t rounds) {
    Gpu *g = use(h);
    for (size_t i = 0; i < len;) {
        size_t n = check(g, plan + i, len - i);
        if (!n) { snprintf(g->why, sizeof g->why, "a pass names a missing kernel or buffer, or its arguments don't match the kernel's"); return 0; }
        i += n;
    }
    Job *j = calloc(1, sizeof *j);
    if (!j) return 0;
    j->g = g;
    if (bad(g, cu.event(&j->from, 0)) || bad(g, cu.event(&j->to, 0)) || bad(g, cu.event_set(j->from, g->stream))) goto failed;
    for (uint32_t r = 0; r < rounds; r++) {
        for (size_t i = 0; i < len;) {
            const uint32_t *p = plan + i;
            if (p[0] == OP_COPY) { if (bad(g, cu.copy_later(mem(g, p[2])->at, mem(g, p[1])->at, mem(g, p[1])->bytes, g->stream))) goto failed; i += 4; continue; }
            if (p[0] == OP_FILL) { if (bad(g, cu.fill_later(mem(g, p[1])->at, (unsigned char)p[2], mem(g, p[1])->bytes, g->stream))) goto failed; i += 3; continue; }
            // Arguments: the buffers, the values, then threads, round and rounds.
            union { Ptr at[MAX_BUFFERS]; char raw[8 * MAX_BUFFERS + 4 * MAX_VALUES + 12]; } args;
            for (uint32_t q = 0; q < p[4]; q++) args.at[q] = mem(g, p[6 + q])->at;
            size_t size = 8 * (size_t)p[4];
            memcpy(args.raw + size, p + 6 + p[4], 4 * (size_t)p[5]); size += 4 * (size_t)p[5];
            uint32_t tail[3] = {p[2], r, rounds};
            memcpy(args.raw + size, tail, sizeof tail); size += sizeof tail;
            void *extra[] = {(void *)1, args.raw, (void *)2, &size, 0};
            if (p[2] && bad(g, cu.launch(g->fns[p[1]].fn, (p[2] - 1) / p[3] + 1, 1, 1, p[3], 1, 1, 0, g->stream, 0, extra))) goto failed;
            i += 6 + (size_t)p[4] + p[5];
        }
    }
    if (bad(g, cu.event_set(j->to, g->stream))) goto failed;
    return (uint64_t)(uintptr_t)j;
failed:
    cu.stream_wait(g->stream);
    if (j->from) cu.event_drop(j->from);
    if (j->to) cu.event_drop(j->to);
    free(j);
    return 0;
}

// Waits, releases the job, and returns the GPU's time in nanoseconds, or -1.
int64_t blood_cuda_wait(uint64_t h, uint64_t job) {
    Gpu *g = use(h);
    Job *j = (Job *)(uintptr_t)job;
    float ms = 0;
    int failed = bad(g, cu.event_wait(j->to)) || bad(g, cu.event_ms(&ms, j->from, j->to));
    cu.event_drop(j->from); cu.event_drop(j->to);
    free(j);
    return failed ? -1 : (int64_t)((double)ms * 1e6);
}
uint32_t blood_cuda_done(uint64_t job) { Job *j = (Job *)(uintptr_t)job; cu.use(j->g->context); return cu.event_done(j->to) == 0; }
