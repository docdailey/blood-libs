// The Objective-C half of `media`: a file's contents in, pixels out. Every call validates what Blood passes in.
#import <Accelerate/Accelerate.h>
#import <AVFoundation/AVFoundation.h>
#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <Quartz/Quartz.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

enum { PICTURE = 1, PDF = 2, VIDEO = 3 };
// Larger pictures than this are refused: a small file can claim any size.
static const double MOST = 250e6;

@interface BloodMedia : NSObject
@property int kind;
@property id picture; // CGImage
@property PDFDocument *pdf;
@property NSURL *file; // a video has to be one
@property AVURLAsset *video;
@property AVAssetTrack *track;
@property AVAssetReader *reader;
@property AVAssetReaderTrackOutput *frames;
@property NSMutableArray<NSNumber *> *times; // when each frame is shown, in seconds, in order
@property uint64_t next; // the frame the reader gives next
@property int turns; // quarter turns to the right that bring a frame upright
@property uint64_t wide, high; // of an upright frame
@end
@implementation BloodMedia
- (void)dealloc {
    [_reader cancelReading];
    if (_file) [NSFileManager.defaultManager removeItemAtURL:_file error:nil];
}
@end
#define ME BloodMedia *m = (__bridge BloodMedia *)(void *)h

static CGImageRef image_of(BloodMedia *m) { return (__bridge CGImageRef)m.picture; }

static BOOL open_picture(BloodMedia *m, NSData *d) {
    CGImageSourceRef s = CGImageSourceCreateWithData((__bridge CFDataRef)d, NULL);
    if (!s) return NO;
    NSDictionary *about = CFBridgingRelease(CGImageSourceCopyPropertiesAtIndex(s, 0, NULL));
    const double w = [about[(id)kCGImagePropertyPixelWidth] doubleValue], h = [about[(id)kCGImagePropertyPixelHeight] doubleValue];
    CGImageRef made = NULL;
    if (w >= 1 && h >= 1 && w * h <= MOST)
        // A photo says which way up it was taken; this turns it.
        made = CGImageSourceCreateThumbnailAtIndex(s, 0, (__bridge CFDictionaryRef)@{
            (id)kCGImageSourceCreateThumbnailFromImageAlways : @YES, (id)kCGImageSourceCreateThumbnailWithTransform : @YES, (id)kCGImageSourceThumbnailMaxPixelSize : @(MAX(w, h)) });
    CFRelease(s);
    if (!made) return NO;
    m.picture = CFBridgingRelease(made);
    m.kind = PICTURE;
    return YES;
}

static BOOL open_video(BloodMedia *m, NSData *d, NSString *ending) {
    m.file = [NSFileManager.defaultManager.temporaryDirectory URLByAppendingPathComponent:[NSString stringWithFormat:@"blood-%@.%@", NSUUID.UUID.UUIDString, ending]];
    if (![d writeToURL:m.file options:0 error:nil]) return NO;
    // No references to other files or places.
    m.video = [AVURLAsset URLAssetWithURL:m.file options:@{ AVURLAssetPreferPreciseDurationAndTimingKey : @YES, AVURLAssetReferenceRestrictionsKey : @(AVAssetReferenceRestrictionForbidAll) }];
    dispatch_semaphore_t loaded = dispatch_semaphore_create(0);
    __block AVAssetTrack *track = nil;
    [m.video loadTracksWithMediaType:AVMediaTypeVideo completionHandler:^(NSArray<AVAssetTrack *> *all, NSError *e) { track = all.firstObject; dispatch_semaphore_signal(loaded); }];
    dispatch_semaphore_wait(loaded, DISPATCH_TIME_FOREVER);
    if (!track) return NO;
    m.track = track;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    const CGAffineTransform t = track.preferredTransform;
    const CGSize size = track.naturalSize;
#pragma clang diagnostic pop
    m.turns = ((int)lround(atan2(t.b, t.a) / M_PI_2) + 4) % 4;
    const double w = fabs(size.width), h = fabs(size.height);
    if (w < 1 || h < 1 || w * h > MOST) return NO;
    m.wide = (uint64_t)lround(m.turns % 2 ? h : w);
    m.high = (uint64_t)lround(m.turns % 2 ? w : h);
    // The frames as they lie in the file, not decoded: only when each is shown.
    AVAssetReader *r = [AVAssetReader assetReaderWithAsset:m.video error:nil];
    AVAssetReaderTrackOutput *out = [AVAssetReaderTrackOutput assetReaderTrackOutputWithTrack:track outputSettings:nil];
    out.alwaysCopiesSampleData = NO;
    if (!r || ![r canAddOutput:out]) return NO;
    [r addOutput:out];
    if (![r startReading]) return NO;
    m.times = [NSMutableArray array];
    for (CMSampleBufferRef b; (b = [out copyNextSampleBuffer]); CFRelease(b))
        if (CMSampleBufferGetNumSamples(b) > 0) [m.times addObject:@(CMTimeGetSeconds(CMSampleBufferGetPresentationTimeStamp(b)))];
    [m.times sortUsingSelector:@selector(compare:)];
    m.kind = VIDEO;
    return m.times.count > 0;
}

// Opens what a file holds. 0: it is nothing known, or broken, or needs a password.
uint64_t blood_media_open(const uint8_t *bytes, size_t n) {
    @autoreleasepool {
        if (n < 12) return 0;
        NSData *d = [NSData dataWithBytesNoCopy:(void *)bytes length:n freeWhenDone:NO];
        BloodMedia *m = [BloodMedia new];
        BOOL ok = NO;
        NSRange head = [d rangeOfData:[NSData dataWithBytes:"%PDF-" length:5] options:0 range:NSMakeRange(0, MIN(n, 1024))];
        if (head.location != NSNotFound) {
            m.pdf = [[PDFDocument alloc] initWithData:[NSData dataWithBytes:bytes length:n]];
            m.kind = PDF;
            ok = m.pdf && !m.pdf.isLocked && m.pdf.pageCount > 0;
        } else {
            // HEIC pictures and MP4 videos are in the same kind of box, which says what it holds.
            const BOOL box = !memcmp(bytes + 4, "ftyp", 4) || !memcmp(bytes + 4, "moov", 4) || !memcmp(bytes + 4, "mdat", 4) || !memcmp(bytes + 4, "wide", 4);
            static const char *stills[] = { "heic", "heix", "heim", "heis", "mif1", "msf1", "avif", "avis" };
            BOOL still = !box;
            for (int i = 0; i < 8 && box; i++) still = still || !memcmp(bytes + 8, stills[i], 4);
            // ImageIO keeps the data until the picture is drawn, so it needs its own.
            ok = still ? open_picture(m, [NSData dataWithBytes:bytes length:n]) : open_video(m, d, memcmp(bytes + 8, "qt  ", 4) ? @"mp4" : @"mov");
        }
        return ok ? (uint64_t)CFBridgingRetain(m) : 0;
    }
}
void blood_media_close(uint64_t h) { @autoreleasepool { if (h) CFRelease((CFTypeRef)(void *)h); } }

uint64_t blood_media_info(uint64_t h, uint32_t what) {
    ME;
    if (what == 0) return (uint64_t)m.kind;
    if (what == 1) return m.kind == PDF ? m.pdf.pageCount : m.kind == VIDEO ? m.times.count : 1;
    return 0;
}

// When each frame of a video is shown, in seconds.
int64_t blood_media_times(uint64_t h, double *out, size_t n) {
    ME;
    if (m.kind != VIDEO || n != m.times.count) return -1;
    for (size_t i = 0; i < n; i++) out[i] = m.times[i].doubleValue;
    return 0;
}

// How large page or frame `i` is, in hundredths of a pixel, or of a point (a 72nd of an inch) in a PDF.
int64_t blood_media_size(uint64_t h, uint64_t i, uint64_t *out, size_t n) {
    @autoreleasepool {
        ME;
        if (n < 2) return -1;
        double w, t;
        if (m.kind == PICTURE) { w = CGImageGetWidth(image_of(m)); t = CGImageGetHeight(image_of(m)); }
        else if (m.kind == VIDEO) { w = m.wide; t = m.high; }
        else {
            if (i >= m.pdf.pageCount) return -1;
            PDFPage *p = [m.pdf pageAtIndex:i];
            const CGRect box = [p boundsForBox:kPDFDisplayBoxCropBox];
            const BOOL lies = p.rotation % 180 != 0;
            w = lies ? box.size.height : box.size.width;
            t = lies ? box.size.width : box.size.height;
            if (!(w > 0 && t > 0 && w < 1e6 && t < 1e6)) return -1;
        }
        out[0] = (uint64_t)llround(w * 100);
        out[1] = (uint64_t)llround(t * 100);
        return 0;
    }
}

// Draws a picture or a page over white, `w` by `t` pixels of red, green, blue and a byte that isn't used.
int64_t blood_media_draw(uint64_t h, uint64_t i, uint64_t w, uint64_t t, uint8_t *out, size_t n) {
    @autoreleasepool {
        ME;
        if (w == 0 || t == 0 || w > 100000 || t > 100000 || n != w * t * 4 || m.kind == VIDEO) return -1;
        CGColorSpaceRef colours = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        CGContextRef c = CGBitmapContextCreate(out, w, t, 8, w * 4, colours, (uint32_t)kCGImageAlphaNoneSkipLast | kCGBitmapByteOrder32Big);
        CGColorSpaceRelease(colours);
        if (!c) return -1;
        CGContextSetRGBFillColor(c, 1, 1, 1, 1);
        CGContextFillRect(c, CGRectMake(0, 0, w, t));
        CGContextSetInterpolationQuality(c, kCGInterpolationHigh);
        int64_t ok = 0;
        if (m.kind == PICTURE) CGContextDrawImage(c, CGRectMake(0, 0, w, t), image_of(m));
        else if (i < m.pdf.pageCount) {
            PDFPage *p = [m.pdf pageAtIndex:i];
            const CGRect box = [p boundsForBox:kPDFDisplayBoxCropBox];
            const BOOL lies = p.rotation % 180 != 0;
            CGContextScaleCTM(c, w / (lies ? box.size.height : box.size.width), t / (lies ? box.size.width : box.size.height));
            [p drawWithBox:kPDFDisplayBoxCropBox toContext:c];
        } else ok = -1;
        CGContextRelease(c);
        return ok;
    }
}

// Frame `i` of a video, upright, brought to `wide` by `high` pixels. Frames are quickest in order.
int64_t blood_media_frame(uint64_t h, uint64_t i, uint64_t wide, uint64_t high, uint8_t *out, size_t n) {
    @autoreleasepool {
        ME;
        if (m.kind != VIDEO || i >= m.times.count || wide == 0 || high == 0 || wide > 100000 || high > 100000 || n != wide * high * 4) return -1;
        if (!m.reader || i < m.next) {
            [m.reader cancelReading];
            m.reader = [AVAssetReader assetReaderWithAsset:m.video error:nil];
            m.frames = [AVAssetReaderTrackOutput assetReaderTrackOutputWithTrack:m.track outputSettings:@{ (id)kCVPixelBufferPixelFormatTypeKey : @(kCVPixelFormatType_32BGRA) }];
            m.frames.alwaysCopiesSampleData = NO;
            if (!m.reader || ![m.reader canAddOutput:m.frames]) return -1;
            [m.reader addOutput:m.frames];
            if (![m.reader startReading]) return -1;
            m.next = 0;
        }
        CMSampleBufferRef b = NULL;
        while (m.next <= i) {
            if (b) CFRelease(b);
            b = [m.frames copyNextSampleBuffer];
            if (!b) return -1;
            if (CMSampleBufferGetImageBuffer(b)) m.next++;
        }
        CVImageBufferRef p = CMSampleBufferGetImageBuffer(b);
        int64_t ok = -1;
        // As it lies in the file, which may be on its side.
        const uint64_t w = m.turns % 2 ? high : wide, t = m.turns % 2 ? wide : high;
        uint8_t *small = malloc(w * t * 4);
        if (small && CVPixelBufferLockBaseAddress(p, kCVPixelBufferLock_ReadOnly) == 0) {
            vImage_Buffer from = { CVPixelBufferGetBaseAddress(p), CVPixelBufferGetHeight(p), CVPixelBufferGetWidth(p), CVPixelBufferGetBytesPerRow(p) }, to = { small, t, w, w * 4 };
            if (vImageScale_ARGB8888(&from, &to, NULL, kvImageHighQualityResampling) == kvImageNoError) {
                for (uint64_t y = 0; y < high; y++) for (uint64_t x = 0; x < wide; x++) {
                    uint64_t u = x, v = y;
                    if (m.turns == 1) { u = y; v = t - 1 - x; }
                    else if (m.turns == 2) { u = w - 1 - x; v = t - 1 - y; }
                    else if (m.turns == 3) { u = w - 1 - y; v = x; }
                    const uint8_t *a = small + (v * w + u) * 4;
                    uint8_t *y4 = out + (y * wide + x) * 4;
                    y4[0] = a[2]; y4[1] = a[1]; y4[2] = a[0]; y4[3] = 255;
                }
                ok = 0;
            }
            CVPixelBufferUnlockBaseAddress(p, kCVPixelBufferLock_ReadOnly);
        }
        free(small);
        CFRelease(b);
        return ok;
    }
}
