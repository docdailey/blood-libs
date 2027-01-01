// The Objective-C half of `metal`: one device with its kernels, buffers and jobs, addressed by number.
// Nothing here is reached with an unchecked number: every call validates what Blood passes in.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

@interface BloodMetal : NSObject
@property id<MTLDevice> device;
@property id<MTLCommandQueue> queue;
@property NSMutableArray<id<MTLLibrary>> *libraries;
@property NSMutableArray<id<MTLComputePipelineState>> *kernels;
@property NSMutableArray *buffers; // NSNull once freed
@property NSMutableIndexSet *spare;
@property NSMutableIndexSet *mapped; // buffers that are files: read-only
@property NSMutableArray *ready; // jobs written out but not started; NSNull once they are
@property NSString *why;
@property id held; // the buffers to keep ready for the GPU, if `hold` was asked for: an MTLResidencySet
@property dispatch_source_t again; // asks for that over and over
@end
@implementation BloodMetal
@end
@interface BloodJob : NSObject
@property NSMutableArray<id<MTLCommandBuffer>> *parts;
@end
@implementation BloodJob
@end

#define ME BloodMetal *m = (__bridge BloodMetal *)(void *)h
enum { MAX_BUFFERS = 29, AT_VALUES = 29, AT_ROUND = 30 };
#define START(w) ((uint64_t)(w)[0] | (uint64_t)(w)[1] << 32)
enum { OP_RUN = 0, OP_BARRIER = 1, OP_COPY = 2, OP_FILL = 3, OP_INDIRECT = 4 };

static uint64_t say(uint8_t *out, size_t room, NSString *text) {
    NSData *d = [text ?: @"" dataUsingEncoding:NSUTF8StringEncoding];
    size_t n = MIN(d.length, room);
    if (n) memcpy(out, d.bytes, n);
    return n;
}
static NSString *str(const uint8_t *s, size_t n) { return [[NSString alloc] initWithBytes:s length:n encoding:NSUTF8StringEncoding] ?: @""; }
static id<MTLBuffer> buf(BloodMetal *m, uint64_t b) {
    if (b >= m.buffers.count) return nil;
    id x = m.buffers[b];
    return x == NSNull.null ? nil : x;
}
static int fits(id<MTLBuffer> b, uint64_t at, uint64_t bytes) { return b && at <= b.length && bytes <= b.length - at; }
// Gives a new buffer a number, reusing a freed one's.
static int64_t keep(BloodMetal *m, id<MTLBuffer> b) {
    NSUInteger at = m.spare.firstIndex;
    if (m.held) { if (@available(macOS 15.0, *)) @synchronized(m.held) { [m.held addAllocation:b]; [m.held commit]; } }
    if (at == NSNotFound) { [m.buffers addObject:b]; return (int64_t)m.buffers.count - 1; }
    [m.spare removeIndex:at];
    m.buffers[at] = b;
    return (int64_t)at;
}

uint64_t blood_metal_open(void) {
    @autoreleasepool {
        id<MTLDevice> d = MTLCreateSystemDefaultDevice();
        if (!d) return 0;
        BloodMetal *m = [BloodMetal new];
        m.device = d; m.queue = [d newCommandQueue];
        m.libraries = [NSMutableArray new]; m.kernels = [NSMutableArray new]; m.buffers = [NSMutableArray new]; m.ready = [NSMutableArray new];
        m.spare = [NSMutableIndexSet new]; m.mapped = [NSMutableIndexSet new]; m.why = @"";
        return (uint64_t)CFBridgingRetain(m);
    }
}
static void let_go(BloodMetal *m) {
    if (m.again) dispatch_source_cancel(m.again);
    m.again = nil;
    if (@available(macOS 15.0, *)) if (m.held) @synchronized(m.held) { [m.queue removeResidencySet:m.held]; [m.held endResidency]; [m.held removeAllAllocations]; [m.held commit]; }
    m.held = nil;
}
void blood_metal_close(uint64_t h) { if (h) { @autoreleasepool { ME; let_go(m); } CFRelease((CFTypeRef)h); } }
// Keeps every buffer, present and to come, ready for the GPU, asking again every `ms` milliseconds: the system lets go of them
// when the GPU has been idle for a second or two, however they were asked for. 0 stops that. Returns whether they are held now.
uint32_t blood_metal_hold(uint64_t h, uint32_t ms) {
    @autoreleasepool {
        ME;
        let_go(m);
        if (!ms || m.device.currentAllocatedSize > m.device.recommendedMaxWorkingSetSize) return 0;
        if (@available(macOS 15.0, *)) {
            id<MTLResidencySet> set = [m.device newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:nil];
            if (!set) return 0;
            for (id b in m.buffers) if (b != NSNull.null) [set addAllocation:b];
            [set commit]; [set requestResidency]; [m.queue addResidencySet:set];
            m.held = set;
            m.again = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, dispatch_get_global_queue(QOS_CLASS_UTILITY, 0));
            dispatch_source_set_timer(m.again, dispatch_time(DISPATCH_TIME_NOW, ms * NSEC_PER_MSEC), ms * NSEC_PER_MSEC, ms * NSEC_PER_MSEC / 10);
            dispatch_source_set_event_handler(m.again, ^{ @synchronized(set) { [set requestResidency]; } });
            dispatch_resume(m.again);
            return 1;
        }
        return 0;
    }
}
uint64_t blood_metal_why(uint64_t h, uint8_t *out, size_t room) { ME; return say(out, room, m.why); }

// `what`: 0 name (written to `out`), 1 suggested working memory, 2 largest buffer, 3 shared memory?, 4 threadgroup memory,
// 5 memory in use now.
uint64_t blood_metal_info(uint64_t h, uint32_t what, uint8_t *out, size_t room) {
    ME;
    switch (what) {
        case 0: return say(out, room, m.device.name);
        case 1: return m.device.recommendedMaxWorkingSetSize;
        case 2: return m.device.maxBufferLength;
        case 3: return m.device.hasUnifiedMemory;
        case 4: return m.device.maxThreadgroupMemoryLength;
        case 5: return m.device.currentAllocatedSize;
        // Apple's tenth family of GPUs, which M5 begins, multiplies small matrices in hardware.
        case 6: return [m.device supportsFamily:(MTLGPUFamily)1010];
    }
    return 0;
}

int64_t blood_metal_compile(uint64_t h, const uint8_t *source, size_t len, uint32_t fast) {
    @autoreleasepool {
        ME;
        MTLCompileOptions *o = [MTLCompileOptions new];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        o.fastMathEnabled = fast != 0;
#pragma clang diagnostic pop
        // Left alone, the language version follows the SDK the running program was linked with, and an old one lacks
        // the tensor operations. As a number, so that older SDKs can build this too.
        if (@available(macOS 26.0, *)) o.languageVersion = (MTLLanguageVersion)(4 << 16);
        NSError *e = nil;
        id<MTLLibrary> l = [m.device newLibraryWithSource:str(source, len) options:o error:&e];
        if (!l) { m.why = e.localizedDescription ?: @"the shader didn't compile"; return -1; }
        [m.libraries addObject:l];
        return (int64_t)m.libraries.count - 1;
    }
}

// `constants`: pairs of function-constant index and 32-bit value.
int64_t blood_metal_kernel(uint64_t h, const uint8_t *name, size_t len, const uint32_t *constants, size_t count) {
    @autoreleasepool {
        ME;
        NSString *s = str(name, len);
        for (id<MTLLibrary> l in m.libraries.reverseObjectEnumerator) {
            if (![l.functionNames containsObject:s]) continue;
            MTLFunctionConstantValues *v = [MTLFunctionConstantValues new];
            for (size_t i = 0; i + 1 < count; i += 2) [v setConstantValue:&constants[i + 1] type:MTLDataTypeUInt atIndex:constants[i]];
            NSError *e = nil;
            id<MTLFunction> f = [l newFunctionWithName:s constantValues:v error:&e];
            id<MTLComputePipelineState> p = f ? [m.device newComputePipelineStateWithFunction:f error:&e] : nil;
            if (!p) { m.why = e.localizedDescription ?: @"the kernel couldn't be built"; return -2; }
            [m.kernels addObject:p];
            return (int64_t)m.kernels.count - 1;
        }
        return -1;
    }
}
uint64_t blood_metal_kernel_info(uint64_t h, uint64_t k, uint32_t what) {
    ME;
    if (k >= m.kernels.count) return 0;
    return what == 0 ? m.kernels[k].maxTotalThreadsPerThreadgroup : m.kernels[k].threadExecutionWidth;
}

int64_t blood_metal_buffer(uint64_t h, uint64_t bytes, uint32_t hidden) {
    @autoreleasepool {
        ME;
        if (bytes > m.device.maxBufferLength) return -1;
        id<MTLBuffer> b = [m.device newBufferWithLength:MAX(bytes, 16) options:hidden ? MTLResourceStorageModePrivate : MTLResourceStorageModeShared];
        if (!b) return -1;
        return keep(m, b);
    }
}

// Maps a whole file as a buffer without copying it: the GPU reads the file's own pages. Read-only. `size` gets the
// file's length in bytes.
int64_t blood_metal_map(uint64_t h, const uint8_t *path, size_t len, uint64_t *size, size_t room) {
    @autoreleasepool {
        ME;
        if (!room) return -1;
        int fd = open(str(path, len).fileSystemRepresentation, O_RDONLY);
        if (fd < 0) { m.why = [NSString stringWithFormat:@"%s: %s", str(path, len).UTF8String, strerror(errno)]; return -1; }
        struct stat st;
        if (fstat(fd, &st) || st.st_size <= 0) { close(fd); m.why = @"not a file with something in it"; return -1; }
        size_t page = (size_t)getpagesize(), whole = ((size_t)st.st_size + page - 1) / page * page;
        if (whole > m.device.maxBufferLength) { close(fd); m.why = @"the file is larger than one buffer can be"; return -1; }
        void *at = mmap(NULL, whole, PROT_READ, MAP_SHARED, fd, 0);
        close(fd);
        if (at == MAP_FAILED) { m.why = [NSString stringWithFormat:@"mapping failed: %s", strerror(errno)]; return -1; }
        id<MTLBuffer> b = [m.device newBufferWithBytesNoCopy:at length:whole options:MTLResourceStorageModeShared deallocator:^(void *p, NSUInteger n) { munmap(p, n); }];
        if (!b) { munmap(at, whole); m.why = @"the GPU refused the mapping"; return -1; }
        size[0] = (uint64_t)st.st_size;
        int64_t k = keep(m, b);
        [m.mapped addIndex:(NSUInteger)k];
        return k;
    }
}
// Reads a file from byte `skip` on into a new buffer, several parts at a time. `size` gets how many bytes that was.
int64_t blood_metal_load(uint64_t h, const uint8_t *path, size_t len, uint64_t skip, uint64_t *size, size_t room) {
    @autoreleasepool {
        ME;
        if (!room) return -1;
        int fd = open(str(path, len).fileSystemRepresentation, O_RDONLY);
        if (fd < 0) { m.why = [NSString stringWithFormat:@"%s: %s", str(path, len).UTF8String, strerror(errno)]; return -1; }
        struct stat st;
        if (fstat(fd, &st) || st.st_size <= 0 || skip >= (uint64_t)st.st_size) { close(fd); m.why = @"not a file with something in it there"; return -1; }
        uint64_t bytes = (uint64_t)st.st_size - skip;
        if (bytes > m.device.maxBufferLength) { close(fd); m.why = @"the file is larger than one buffer can be"; return -1; }
        id<MTLBuffer> b = [m.device newBufferWithLength:MAX(bytes, 16) options:MTLResourceStorageModeShared];
        if (!b) { close(fd); m.why = @"out of memory"; return -1; }
        uint8_t *to = b.contents;
        const uint64_t part = 16 << 20;
        __block _Atomic int bad = 0;
        dispatch_apply((size_t)((bytes + part - 1) / part), DISPATCH_APPLY_AUTO, ^(size_t i) {
            uint64_t at = i * part, end = MIN(at + part, bytes);
            while (at < end && !bad) {
                ssize_t n = pread(fd, to + at, end - at, (off_t)(skip + at));
                if (n > 0) at += (uint64_t)n;
                else if (n == 0 || errno != EINTR) bad = 1;
            }
        });
        close(fd);
        if (bad) { m.why = @"the file couldn't be read to its end"; return -1; }
        size[0] = bytes;
        return keep(m, b);
    }
}
// Work already under way keeps the memory alive until it finishes.
void blood_metal_free(uint64_t h, uint64_t b) { ME; if (buf(m, b)) { if (m.held) { if (@available(macOS 15.0, *)) @synchronized(m.held) { [m.held removeAllocation:m.buffers[b]]; [m.held commit]; } } m.buffers[b] = NSNull.null; [m.spare addIndex:b]; [m.mapped removeIndex:b]; } }

static int64_t move(uint64_t h, uint64_t b, uint64_t at, void *outside, uint64_t bytes, int in) {
    @autoreleasepool {
        ME;
        id<MTLBuffer> x = buf(m, b);
        if (!fits(x, at, bytes)) return -1;
        if (in && [m.mapped containsIndex:b]) return -1;
        if (!bytes) return 0;
        if (x.storageMode == MTLStorageModeShared) {
            if (in) memcpy((char *)x.contents + at, outside, bytes); else memcpy(outside, (char *)x.contents + at, bytes);
            return 0;
        }
        // GPU-only memory goes through a shared copy.
        if (at % 4 || bytes % 4) return -1;
        id<MTLBuffer> way = in ? [m.device newBufferWithBytes:outside length:bytes options:MTLResourceStorageModeShared] : [m.device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!way) return -1;
        id<MTLCommandBuffer> c = [m.queue commandBuffer];
        id<MTLBlitCommandEncoder> e = [c blitCommandEncoder];
        if (in) [e copyFromBuffer:way sourceOffset:0 toBuffer:x destinationOffset:at size:bytes]; else [e copyFromBuffer:x sourceOffset:at toBuffer:way destinationOffset:0 size:bytes];
        [e endEncoding]; [c commit]; [c waitUntilCompleted];
        if (c.status != MTLCommandBufferStatusCompleted) return -1;
        if (!in) memcpy(outside, way.contents, bytes);
        return 0;
    }
}
#define MOVES(T, N) \
    int64_t blood_metal_write_##N(uint64_t h, uint64_t b, uint64_t at, const T *v, size_t n) { return move(h, b, at * sizeof(T), (void *)v, n * sizeof(T), 1); } \
    int64_t blood_metal_read_##N(uint64_t h, uint64_t b, uint64_t at, T *v, size_t n) { return move(h, b, at * sizeof(T), v, n * sizeof(T), 0); }
MOVES(float, f32) MOVES(uint32_t, u32) MOVES(int32_t, i32) MOVES(uint8_t, u8) MOVES(uint64_t, u64)

// One entry of a plan. Returns its length in words, or 0 if it's malformed. See `Plan` in metal.blood.
static size_t check(BloodMetal *m, const uint32_t *p, size_t left) {
    if (!left) return 0;
    if (p[0] == OP_BARRIER) return 1;
    if (p[0] == OP_COPY) return left >= 6 && p[5] % 4 == 0 && p[2] % 4 == 0 && p[4] % 4 == 0 && fits(buf(m, p[1]), p[2], p[5]) && fits(buf(m, p[3]), p[4], p[5]) && ![m.mapped containsIndex:p[3]] ? 6 : 0;
    if (p[0] == OP_FILL) return left >= 5 && p[2] % 4 == 0 && p[3] % 4 == 0 && fits(buf(m, p[1]), p[2], p[3]) && ![m.mapped containsIndex:p[1]] ? 5 : 0;
    if (p[0] != OP_RUN && p[0] != OP_INDIRECT) return 0;
    // op kernel gx gy gz tx ty tz nbuf nval nlocal, then per buffer: number, start (low half), start (high half)
    if (left < 11 || p[1] >= m.kernels.count || p[8] > MAX_BUFFERS || p[9] > 1024 || p[10] > 8) return 0;
    size_t len = 11 + 3 * (size_t)p[8] + p[9] + p[10];
    if (len > left) return 0;
    uint64_t group = (uint64_t)p[5] * p[6] * p[7];
    if (group > m.kernels[p[1]].maxTotalThreadsPerThreadgroup) return 0;
    if (p[0] == OP_INDIRECT && (!group || p[3] % 4 || !fits(buf(m, p[2]), p[3], 12))) return 0;
    uint64_t local = 0;
    for (uint32_t q = 0; q < p[8]; q++) { id<MTLBuffer> b = buf(m, p[11 + 3 * q]); uint64_t from = START(p + 12 + 3 * q); if (!b || from >= b.length || from % 4) return 0; }
    for (uint32_t q = 0; q < p[10]; q++) { uint32_t v = p[11 + 3 * p[8] + p[9] + q]; if (!v || v % 16) return 0; local += v; }
    return local > m.device.maxThreadgroupMemoryLength ? 0 : len;
}

// Starts `plan`, run `rounds` times over. Shaders see {round, rounds} at index 30 and a pass's own values at 29.
// Writes a plan out for the GPU. Everything is on its way but the last part, which the caller commits.
static BloodJob *encode(BloodMetal *m, const uint32_t *plan, size_t len, uint32_t rounds, uint32_t together) {
    @autoreleasepool {
        for (size_t i = 0; i < len;) {
            size_t n = check(m, plan + i, len - i);
            if (!n) { m.why = @"a pass names a missing kernel or buffer, or asks for too much"; return nil; }
            i += n;
        }
        BloodJob *job = [BloodJob new];
        job.parts = [NSMutableArray new];
        id<MTLCommandBuffer> c = nil;
        id<MTLComputeCommandEncoder> e = nil;
        id<MTLBlitCommandEncoder> blit = nil;
        uint32_t passes = 0;
        for (uint32_t r = 0; r < rounds; r++) {
            // Long jobs go out in parts, so the GPU starts early and the system can still draw the screen.
            if (!c || passes > 2000) {
                [e endEncoding]; [blit endEncoding]; e = nil; blit = nil;
                [c commit];
                c = [m.queue commandBuffer];
                if (!c) { m.why = @"no command buffer"; return nil; }
                [job.parts addObject:c];
                passes = 0;
            }
            uint32_t at[2] = {r, rounds};
            for (size_t i = 0; i < len;) {
                const uint32_t *p = plan + i;
                i += check(m, p, len - i);
                passes++;
                if (p[0] == OP_BARRIER) { if (e && together) [e memoryBarrierWithScope:MTLBarrierScopeBuffers]; continue; }
                if (p[0] == OP_COPY || p[0] == OP_FILL) {
                    if (e) { [e endEncoding]; e = nil; }
                    if (!blit) blit = [c blitCommandEncoder];
                    if (p[0] == OP_COPY) [blit copyFromBuffer:buf(m, p[1]) sourceOffset:p[2] toBuffer:buf(m, p[3]) destinationOffset:p[4] size:p[5]];
                    else if (p[3]) [blit fillBuffer:buf(m, p[1]) range:NSMakeRange(p[2], p[3]) value:(uint8_t)p[4]];
                    continue;
                }
                if (blit) { [blit endEncoding]; blit = nil; }
                if (!e) e = [c computeCommandEncoderWithDispatchType:together ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial];
                id<MTLComputePipelineState> k = m.kernels[p[1]];
                [e setComputePipelineState:k];
                [e setBytes:at length:sizeof at atIndex:AT_ROUND];
                const uint32_t *q = p + 11;
                for (uint32_t n = 0; n < p[8]; n++, q += 3) [e setBuffer:buf(m, q[0]) offset:START(q + 1) atIndex:n];
                if (p[9]) [e setBytes:q length:p[9] * 4 atIndex:AT_VALUES];
                q += p[9];
                for (uint32_t n = 0; n < p[10]; n++) [e setThreadgroupMemoryLength:q[n] atIndex:n];
                MTLSize group = MTLSizeMake(p[5], p[6], p[7]);
                if (p[0] == OP_INDIRECT) { [e dispatchThreadgroupsWithIndirectBuffer:buf(m, p[2]) indirectBufferOffset:p[3] threadsPerThreadgroup:group]; continue; }
                if (!p[2] || !p[3] || !p[4]) continue;
                NSUInteger most = k.maxTotalThreadsPerThreadgroup, simd = k.threadExecutionWidth;
                if (!(p[5] && p[6] && p[7])) group = p[3] == 1 && p[4] == 1 ? MTLSizeMake(MIN(most, 256), 1, 1) : MTLSizeMake(simd, MAX(MIN(most / simd, 8), 1), 1);
                [e dispatchThreads:MTLSizeMake(p[2], p[3], p[4]) threadsPerThreadgroup:group];
            }
        }
        [e endEncoding]; [blit endEncoding];
        return job;
    }
}
uint64_t blood_metal_start(uint64_t h, const uint32_t *plan, size_t len, uint32_t rounds, uint32_t together) {
    ME;
    BloodJob *job = encode(m, plan, len, rounds, together);
    if (!job) return 0;
    [job.parts.lastObject commit];
    return (uint64_t)CFBridgingRetain(job);
}
// The same in two steps: written out now, started later. Returns a number for `go`, or -1.
int64_t blood_metal_ready(uint64_t h, const uint32_t *plan, size_t len, uint32_t together) {
    ME;
    BloodJob *job = encode(m, plan, len, 1, together);
    if (!job) return -1;
    NSUInteger at = [m.ready indexOfObjectIdenticalTo:NSNull.null];
    if (at == NSNotFound) { [m.ready addObject:job]; return (int64_t)m.ready.count - 1; }
    m.ready[at] = job;
    return (int64_t)at;
}
void blood_metal_drop(uint64_t h, uint64_t r) { ME; if (r < m.ready.count) m.ready[r] = NSNull.null; }
uint64_t blood_metal_go(uint64_t h, uint64_t r) {
    ME;
    if (r >= m.ready.count || m.ready[r] == NSNull.null) { m.why = @"that job was started already"; return 0; }
    BloodJob *job = m.ready[r];
    m.ready[r] = NSNull.null;
    [job.parts.lastObject commit];
    return (uint64_t)CFBridgingRetain(job);
}

// Waits, releases the job, and returns the GPU's time in nanoseconds, or -1.
int64_t blood_metal_wait(uint64_t h, uint64_t j) {
    @autoreleasepool {
        ME;
        BloodJob *job = CFBridgingRelease((CFTypeRef)j);
        double seconds = 0;
        int bad = 0;
        for (id<MTLCommandBuffer> c in job.parts) {
            [c waitUntilCompleted];
            if (c.status != MTLCommandBufferStatusCompleted) { bad = 1; m.why = c.error.localizedDescription ?: @"the GPU stopped"; }
            seconds += c.GPUEndTime - c.GPUStartTime;
        }
        return bad ? -1 : (int64_t)(seconds * 1e9);
    }
}
uint32_t blood_metal_done(uint64_t j) {
    BloodJob *job = (__bridge BloodJob *)(void *)j;
    return !job.parts.count || job.parts.lastObject.status >= MTLCommandBufferStatusCompleted;
}
