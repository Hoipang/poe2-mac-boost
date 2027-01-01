// A hardened host with the game's bundle id (built like host_compute) for shader compile diagnostics (src/shaderstats.m).
// After the library's Metal start, it makes, from source with a random constant (so Metal's shader cache can't already
// have them), one of each compile the library times, then exits (the session line is logged at exit):
//   libraries 2 (1 async), specialised functions 2 (1 async), render pipelines 4 (2 async), compute pipelines 6 (3 async).
// Every result must come back; the library must not change what the game gets. The compiles run on a utility-QoS
// thread, like the game's, whose QoS must be utility again afterwards (compile priority puts it back). Two more calls
// raise an exception from inside Metal, which the host catches: the thread's QoS must be put back at once, and the
// calls after them still timed (the session counts, checked by make shaders-test, show it) with one in flight at once.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int failures;
static void check(bool ok, const char *what) {
    printf("  %s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) failures++;
}

// A function name that, the first time it is read (inside Metal's call), holds the call until the library has logged a
// burst line for an interval with only this call in flight (nothing finished, some compile time), then 100 ms more; then
// reads as "fs_variant". So the call is sure to cross a report, and the interval it finishes in has 100 ms of compile
// time (a burst line: the threshold is 30 ms) while the next report is about a second away. For the span check
// (HOST_SHADERS_SPAN=1).
static bool crossed;  // the in-flight burst line was seen
static unsigned long long span_from;  // the log's size just before the call: only lines after it count
@interface SlowName : NSString
@end
@implementation SlowName {
    NSString *real;
    bool slept;
}
- (instancetype)init { if ((self = [super init])) real = @"fs_variant"; return self; }
- (void)nap {
    if (slept) return;
    slept = true;
    NSString *path = [NSHomeDirectory() stringByAppendingPathComponent:@"Library/Logs/poe2-mac-boost.log"];
    for (int i = 0; i < 250 && !crossed; i++) {  // up to 5 s
        NSData *d = [NSData dataWithContentsOfFile:path];
        NSString *log = d.length > span_from ? [[NSString alloc] initWithData:[d subdataWithRange:NSMakeRange(span_from, d.length - span_from)]
                                                                     encoding:NSUTF8StringEncoding] : nil;
        crossed = [log containsString:@"libraries 0 (0 async) 0 ms, specialised functions 0 (0 async) 0 ms; compiling"];
        if (!crossed) usleep(20000);
    }
    usleep(100000);
}
- (NSUInteger)length { [self nap]; return real.length; }
- (unichar)characterAtIndex:(NSUInteger)i { [self nap]; return [real characterAtIndex:i]; }
- (void)getCharacters:(unichar *)b range:(NSRange)r { [self nap]; [real getCharacters:b range:r]; }
- (const char *)UTF8String { [self nap]; return real.UTF8String; }
- (id)copyWithZone:(NSZone *)z { (void)z; return self; }
@end

// A function name that raises when Metal reads it: a way to make Metal's own method raise, for the exception checks.
@interface RaisingName : NSString
@end
@implementation RaisingName
- (id)copyWithZone:(NSZone *)z { (void)z; return self; }  // so it gets past the library's own copy, and raises in Metal
- (NSUInteger)length { [NSException raise:@"RaisingName" format:@"read"]; return 0; }
- (unichar)characterAtIndex:(NSUInteger)i { (void)i; [NSException raise:@"RaisingName" format:@"read"]; return 0; }
- (const char *)UTF8String { [NSException raise:@"RaisingName" format:@"read"]; return NULL; }
- (void)getCharacters:(unichar *)b range:(NSRange)r { (void)b; (void)r; [NSException raise:@"RaisingName" format:@"read"]; }
@end

// Waits for one completion handler, with its own 30-second deadline. On a timeout the handler may still run later
// (and signal the semaphore during a later wait), so the test stops there, naming the call.
static void await(dispatch_semaphore_t sem, const char *what) {
    if (!dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 30 * NSEC_PER_SEC))) return;
    printf("  FAIL %s: no callback within 30 s\n", what);
    fflush(stdout);
    _exit(1);
}

static NSString *source(unsigned salt) {
    return [NSString stringWithFormat:
        @"#include <metal_stdlib>\n"
        @"using namespace metal;\n"
        @"constant float salt = %u.0;\n"
        @"constant int variant [[function_constant(0)]];\n"
        @"vertex float4 vs(uint v [[vertex_id]]) { return float4(v == 1 ? 3.0 : -1.0, v == 2 ? 3.0 : -1.0, 0.0, 1.0); }\n"
        @"fragment float4 fs(float4 p [[position]]) { return float4(fract(p.x * salt), 0, 0, 1); }\n"
        @"fragment float4 fs_variant(float4 p [[position]]) { return float4(variant == 1 ? fract(p.y * salt) : 0.5, 0, 0, 1); }\n"
        @"kernel void ck(device float *o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i] = salt * i; }\n",
        salt];
}

static MTLRenderPipelineDescriptor *render(id<MTLLibrary> lib, id<MTLFunction> fs, MTLPixelFormat f) {
    MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = [lib newFunctionWithName:@"vs"];
    d.fragmentFunction = fs;
    d.colorAttachments[0].pixelFormat = f;
    return d;
}

// On a thread at utility QoS, as the game asks for its pipelines (so compile priority has something to raise).
static void *compiles(void *arg) {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)arg;
    @autoreleasepool {
        arc4random_stir();
        const unsigned salt = arc4random_uniform(1000000) + 1;
        NSError *e = nil;
        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        __block int async_ok = 0;

        // Libraries: one blocking, one with a handler.
        id<MTLLibrary> lib = [dev newLibraryWithSource:source(salt) options:nil error:&e];
        check(lib != nil, "library from source");
        if (!lib) { failures++; return NULL; }
        [dev newLibraryWithSource:source(salt + 1) options:nil completionHandler:^(id<MTLLibrary> l, NSError *x) {
            (void)x; async_ok += l != nil; dispatch_semaphore_signal(sem);
        }];
        await(sem, "library with a handler");

        // Exceptions from inside Metal, caught here: blocking, and from a request with a handler.
        {
            MTLFunctionConstantValues *cv = [MTLFunctionConstantValues new];
            int zero = 0;
            [cv setConstantValue:&zero type:MTLDataTypeInt atIndex:0];
            int caught = 0;
            @try { (void)[lib newFunctionWithName:[RaisingName new] constantValues:cv error:&e]; } @catch (NSException *x) { caught++; }
            @try {
                [lib newFunctionWithName:[RaisingName new] constantValues:cv completionHandler:^(id<MTLFunction> f, NSError *x) { (void)f; (void)x; }];
            } @catch (NSException *x) { caught++; }
            check(caught == 2, "exceptions from inside Metal reach the caller");
            qos_class_t q = QOS_CLASS_UNSPECIFIED;
            pthread_get_qos_class_np(pthread_self(), &q, NULL);
            check(q == QOS_CLASS_UTILITY, "the thread's QoS is put back when a compile raises");
        }

        // Specialised functions.
        MTLFunctionConstantValues *cv = [MTLFunctionConstantValues new];
        int one = 1;
        [cv setConstantValue:&one type:MTLDataTypeInt atIndex:0];
        id<MTLFunction> fsv = [lib newFunctionWithName:@"fs_variant" constantValues:cv error:&e];
        check(fsv != nil, "specialised function");
        [lib newFunctionWithName:@"fs_variant" constantValues:cv completionHandler:^(id<MTLFunction> f, NSError *x) {
            (void)x; async_ok += f != nil; dispatch_semaphore_signal(sem);
        }];
        await(sem, "specialised function with a handler");

        // Render pipelines: each a different target format, so none is a repeat.
        id<MTLFunction> fs = [lib newFunctionWithName:@"fs"];
        check([dev newRenderPipelineStateWithDescriptor:render(lib, fs, MTLPixelFormatRGBA8Unorm) error:&e] != nil, "render pipeline");
        check([dev newRenderPipelineStateWithDescriptor:render(lib, fsv, MTLPixelFormatRGBA16Float) options:MTLPipelineOptionNone
                                             reflection:nil error:&e] != nil, "render pipeline with options");
        [dev newRenderPipelineStateWithDescriptor:render(lib, fs, MTLPixelFormatBGRA8Unorm) completionHandler:^(id<MTLRenderPipelineState> p, NSError *x) {
            (void)x; async_ok += p != nil; dispatch_semaphore_signal(sem);
        }];
        await(sem, "render pipeline with a handler");
        [dev newRenderPipelineStateWithDescriptor:render(lib, fs, MTLPixelFormatRGBA32Float) options:MTLPipelineOptionNone
                                completionHandler:^(id<MTLRenderPipelineState> p, MTLRenderPipelineReflection *r, NSError *x) {
            (void)r; (void)x; async_ok += p != nil; dispatch_semaphore_signal(sem);
        }];
        await(sem, "render pipeline with options and a handler");

        // Compute pipelines: from a function and from a descriptor, blocking and with a handler.
        id<MTLFunction> ck = [lib newFunctionWithName:@"ck"];
        check([dev newComputePipelineStateWithFunction:ck error:&e] != nil, "compute pipeline");
        check([dev newComputePipelineStateWithFunction:ck options:MTLPipelineOptionNone reflection:nil error:&e] != nil,
              "compute pipeline with options");
        MTLComputePipelineDescriptor *cd = [MTLComputePipelineDescriptor new];
        cd.computeFunction = ck;
        cd.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
        check([dev newComputePipelineStateWithDescriptor:cd options:MTLPipelineOptionNone reflection:nil error:&e] != nil,
              "compute pipeline from a descriptor");
        [dev newComputePipelineStateWithFunction:ck completionHandler:^(id<MTLComputePipelineState> p, NSError *x) {
            (void)x; async_ok += p != nil; dispatch_semaphore_signal(sem);
        }];
        await(sem, "compute pipeline with a handler");
        [dev newComputePipelineStateWithFunction:ck options:MTLPipelineOptionNone
                               completionHandler:^(id<MTLComputePipelineState> p, MTLComputePipelineReflection *r, NSError *x) {
            (void)r; (void)x; async_ok += p != nil; dispatch_semaphore_signal(sem);
        }];
        await(sem, "compute pipeline with options and a handler");
        [dev newComputePipelineStateWithDescriptor:cd options:MTLPipelineOptionNone
                                 completionHandler:^(id<MTLComputePipelineState> p, MTLComputePipelineReflection *r, NSError *x) {
            (void)r; (void)x; async_ok += p != nil; dispatch_semaphore_signal(sem);
        }];
        await(sem, "compute pipeline from a descriptor with a handler");

        check(async_ok == 7, "every completion handler called back with a result");
        qos_class_t q = QOS_CLASS_UNSPECIFIED;
        pthread_get_qos_class_np(pthread_self(), &q, NULL);
        check(q == QOS_CLASS_UTILITY, "the compiling thread's QoS is utility again after the compiles");
    }
    return NULL;
}

// Span mode: a library, a pause so its second is reported on its own, then one specialised function held across a report
// (SlowName), alone. make shaders-test checks the burst line of the second it finishes in: the whole call must be
// there, not split with the second it started in.
static void *span(void *arg) {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)arg;
    @autoreleasepool {
        arc4random_stir();
        NSError *e = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:source(arc4random_uniform(1000000) + 1) options:nil error:&e];
        check(lib != nil, "span: library");
        if (!lib) return NULL;
        usleep(1200000);
        MTLFunctionConstantValues *cv = [MTLFunctionConstantValues new];
        int one = 1;
        [cv setConstantValue:&one type:MTLDataTypeInt atIndex:0];
        NSString *path = [NSHomeDirectory() stringByAppendingPathComponent:@"Library/Logs/poe2-mac-boost.log"];
        span_from = [[NSFileManager defaultManager] attributesOfItemAtPath:path error:nil].fileSize;
        check(span_from > 0, "span: the log is there");
        check([lib newFunctionWithName:[SlowName new] constantValues:cv error:&e] != nil, "span: a specialised function held across a report");
        check(crossed, "span: the call was still running when a report was logged");
    }
    return NULL;
}

int main(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { printf("host_shaders: no Metal device\n"); return 3; }
        CFRunLoopRunInMode(kCFRunLoopDefaultMode, 1.0, false);  // the library starts its Metal work on the main queue
        pthread_attr_t a;
        pthread_attr_init(&a);
        pthread_attr_set_qos_class_np(&a, QOS_CLASS_UTILITY, 0);
        pthread_t t;
        pthread_create(&t, &a, (getenv("HOST_SHADERS_SPAN") && !strcmp(getenv("HOST_SHADERS_SPAN"), "1")) ? span : compiles, (__bridge void *)dev);
        pthread_join(t, NULL);
        // Past one tick of the library's 1-second check, so a burst line is logged too.
        CFRunLoopRunInMode(kCFRunLoopDefaultMode, 1.5, false);
    }
    return failures ? 1 : 0;
}
