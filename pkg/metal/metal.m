// The Objective-C half of `metal`: one device, its kernels and buffers, addressed by number.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <string.h>

@interface BloodMetal : NSObject
@property id<MTLDevice> device;
@property id<MTLCommandQueue> queue;
@property id<MTLLibrary> library;
@property NSMutableArray<id<MTLComputePipelineState>> *kernels;
@property NSMutableArray<id<MTLBuffer>> *buffers;
@end
@implementation BloodMetal
@end

static void say(char *out, size_t room, NSString *text) {
    if (room == 0) return;
    const char *s = text.UTF8String;
    size_t n = strlen(s);
    if (n > room - 1) n = room - 1;
    memcpy(out, s, n);
    out[n] = 0;
}

// Returns 0 and writes the reason to `why` on failure.
uint64_t blood_metal_open(const uint8_t *source, size_t len, uint8_t *why, size_t room) {
    @autoreleasepool {
        BloodMetal *m = [BloodMetal new];
        m.device = MTLCreateSystemDefaultDevice();
        if (!m.device) { say((char *)why, room, @"no Metal device"); return 0; }
        NSString *text = [[NSString alloc] initWithBytes:source length:len encoding:NSUTF8StringEncoding];
        NSError *error = nil;
        m.library = [m.device newLibraryWithSource:text ?: @"" options:nil error:&error];
        if (!m.library) { say((char *)why, room, error.localizedDescription ?: @"shader didn't compile"); return 0; }
        m.queue = [m.device newCommandQueue];
        m.kernels = [NSMutableArray new];
        m.buffers = [NSMutableArray new];
        return (uint64_t)CFBridgingRetain(m);
    }
}

void blood_metal_close(uint64_t h) { if (h) CFRelease((CFTypeRef)h); }

int64_t blood_metal_kernel(uint64_t h, const uint8_t *name, size_t len) {
    @autoreleasepool {
        BloodMetal *m = (__bridge BloodMetal *)(void *)h;
        id<MTLFunction> f = [m.library newFunctionWithName:[[NSString alloc] initWithBytes:name length:len encoding:NSUTF8StringEncoding]];
        if (!f) return -1;
        id<MTLComputePipelineState> p = [m.device newComputePipelineStateWithFunction:f error:nil];
        if (!p) return -1;
        [m.kernels addObject:p];
        return (int64_t)m.kernels.count - 1;
    }
}

int64_t blood_metal_buffer(uint64_t h, uint64_t bytes) {
    @autoreleasepool {
        BloodMetal *m = (__bridge BloodMetal *)(void *)h;
        id<MTLBuffer> b = [m.device newBufferWithLength:bytes ? bytes : 16 options:MTLResourceStorageModeShared];
        if (!b) return -1;
        [m.buffers addObject:b];
        return (int64_t)m.buffers.count - 1;
    }
}

static int64_t copy(uint64_t h, uint64_t buffer, void *outside, uint64_t bytes, int in) {
    BloodMetal *m = (__bridge BloodMetal *)(void *)h;
    if (buffer >= m.buffers.count || bytes > m.buffers[buffer].length) return -1;
    if (bytes) { if (in) memcpy(m.buffers[buffer].contents, outside, bytes); else memcpy(outside, m.buffers[buffer].contents, bytes); }
    return 0;
}
int64_t blood_metal_write_f32(uint64_t h, uint64_t b, const float *v, size_t n) { return copy(h, b, (void *)v, n * 4, 1); }
int64_t blood_metal_write_u32(uint64_t h, uint64_t b, const uint32_t *v, size_t n) { return copy(h, b, (void *)v, n * 4, 1); }
int64_t blood_metal_read_f32(uint64_t h, uint64_t b, float *v, size_t n) { return copy(h, b, v, n * 4, 0); }

// `plan` lists passes one after another: kernel, threads, buffer count, then the buffers, bound from 0.
// The whole list runs `rounds` times in order; shaders see {round, rounds} at buffer index 30.
int64_t blood_metal_run(uint64_t h, const uint32_t *plan, size_t len, uint32_t rounds) {
    @autoreleasepool {
        BloodMetal *m = (__bridge BloodMetal *)(void *)h;
        // Check it all first, so nothing half-runs.
        for (size_t i = 0; i < len;) {
            if (i + 3 > len || plan[i] >= m.kernels.count || plan[i + 2] > 30 || i + 3 + plan[i + 2] > len) return -1;
            for (uint32_t q = 0; q < plan[i + 2]; q++) if (plan[i + 3 + q] >= m.buffers.count) return -1;
            i += 3 + plan[i + 2];
        }
        id<MTLCommandBuffer> commands = [m.queue commandBuffer];
        // A serial encoder: each pass sees what the one before it wrote.
        id<MTLComputeCommandEncoder> e = [commands computeCommandEncoder];
        for (uint32_t r = 0; r < rounds; r++) {
            uint32_t at[2] = {r, rounds};
            [e setBytes:at length:sizeof at atIndex:30];
            for (size_t i = 0; i < len;) {
                id<MTLComputePipelineState> p = m.kernels[plan[i]];
                [e setComputePipelineState:p];
                for (uint32_t q = 0; q < plan[i + 2]; q++) [e setBuffer:m.buffers[plan[i + 3 + q]] offset:0 atIndex:q];
                if (plan[i + 1]) [e dispatchThreads:MTLSizeMake(plan[i + 1], 1, 1) threadsPerThreadgroup:MTLSizeMake(MIN(p.maxTotalThreadsPerThreadgroup, 256), 1, 1)];
                i += 3 + plan[i + 2];
            }
        }
        [e endEncoding];
        [commands commit];
        [commands waitUntilCompleted];
        return commands.status == MTLCommandBufferStatusCompleted ? 0 : -2;
    }
}
