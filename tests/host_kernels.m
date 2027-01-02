// A hardened host with the game's bundle id (built like host_compute).
//
//   host_kernels kernels  compiles the replacement kernels (src/p2c_kernels.h) on the default device: every kernel
//                         named in p2c_kinds, and p2c_clear, must exist and build a compute pipeline.
//   host_kernels passes   after the library's Metal start, encodes on a queue labelled like the game's ~100 render passes
//                         (runs that merge, an alternation that splits the command buffer at 64, small colour passes
//                         that become proxies and fall back to real passes) and checks every pixel result, that the
//                         completion handler gets this command buffer, and that it completes without error. It must pass
//                         with boost on or off.
//                         With a second argument "early" (small passes on) or "none" (off), it first checks, before the
//                         run loop has run, that the library's device hooks are (or are not) already in: with "early",
//                         the render pipeline method is the library's; a small colour target made right after load has
//                         write usage (or not).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>
#include <dlfcn.h>
#include "p2c_kernels.h"
#include "p2c_kinds.h"

static int failures;
static void check(bool ok, const char *what) {
    printf("  %s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) failures++;
}

static int kernels(id<MTLDevice> dev) {
    NSError *e = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:@(p2c_kernel_source) options:[MTLCompileOptions new] error:&e];
    check(lib != nil, "p2c_kernel_source compiles");
    if (!lib) { printf("    %s\n", e.localizedDescription.UTF8String); return 1; }
    char what[200];
    for (int i = 0; i <= P2C_KINDS; i++) {
        const char *name = i < P2C_KINDS ? p2c_kinds[i].kernel : "p2c_clear";
        id<MTLFunction> f = [lib newFunctionWithName:@(name)];
        snprintf(what, sizeof what, "kernel %s exists", name);
        check(f != nil, what);
        id<MTLComputePipelineState> p = f ? [dev newComputePipelineStateWithFunction:f error:&e] : nil;
        snprintf(what, sizeof what, "kernel %s builds a compute pipeline", name);
        check(p != nil, what);
    }
    return failures ? 1 : 0;
}

static const char *shader_src =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "vertex float4 fs_tri(uint v [[vertex_id]]) { return float4(v == 1 ? 3.0 : -1.0, v == 2 ? 3.0 : -1.0, 0.0, 1.0); }\n"
    "fragment float4 add_color(constant float4 &c [[buffer(0)]]) { return c; }\n";

static id<MTLTexture> target(id<MTLDevice> dev, MTLPixelFormat f) {
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:64 height:64 mipmapped:NO];
    d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    d.storageMode = MTLStorageModeShared;
    return [dev newTextureWithDescriptor:d];
}
static id<MTLRenderPipelineState> pipeline(id<MTLDevice> dev, id<MTLLibrary> lib, MTLPixelFormat f) {
    MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = [lib newFunctionWithName:@"fs_tri"];
    d.fragmentFunction = [lib newFunctionWithName:@"add_color"];
    d.colorAttachments[0].pixelFormat = f;
    d.colorAttachments[0].blendingEnabled = YES;  // dst + src: each pass adds 1/255
    d.colorAttachments[0].sourceRGBBlendFactor = d.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
    d.colorAttachments[0].destinationRGBBlendFactor = d.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOne;
    NSError *e = nil;
    id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d error:&e];
    if (!p) printf("    pipeline: %s\n", e.localizedDescription.UTF8String);
    return p;
}
// One render pass on t: a clear to 0, or a load and one fullscreen draw adding 1/255.
static void pass(id<MTLCommandBuffer> cb, id<MTLTexture> t, id<MTLRenderPipelineState> p, bool clear) {
    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = t;
    rp.colorAttachments[0].loadAction = clear ? MTLLoadActionClear : MTLLoadActionLoad;
    rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 0);
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
    if (!clear) {
        const float c[4] = {1 / 255.0f, 1 / 255.0f, 1 / 255.0f, 1 / 255.0f};
        [e setRenderPipelineState:p];
        [e setViewport:(MTLViewport){0, 0, 64, 64, 0, 1}];
        [e setFragmentBytes:c length:sizeof c atIndex:0];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    }
    [e endEncoding];
}
static bool all_pixels(id<MTLTexture> t, uint8_t want) {
    static uint8_t px[64 * 64 * 4];
    [t getBytes:px bytesPerRow:64 * 4 fromRegion:MTLRegionMake2D(0, 0, 64, 64) mipmapLevel:0];
    for (size_t i = 0; i < sizeof px; i++)
        if (px[i] != want) { printf("    byte %zu is %u, want %u\n", i, px[i], want); return false; }
    return true;
}

// Before the main queue has run: what the library installed while loading.
static void early(id<MTLDevice> dev, bool want) {
    Dl_info di;
    IMP rps = method_getImplementation(class_getInstanceMethod([(id)dev class], @selector(newRenderPipelineStateWithDescriptor:error:)));
    const bool hooked = dladdr((const void *)rps, &di) && di.dli_fname && strstr(di.dli_fname, "libpoe2boost");
    // Shader compile diagnostics (shaderstats.m) hook this method whenever boost is on, so only "early" can check it.
    if (want) check(hooked, "before the run loop: render pipeline hook already in");
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:64 height:64 mipmapped:NO];
    d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    id<MTLTexture> t = [dev newTextureWithDescriptor:d];
    const bool writable = (t.usage & MTLTextureUsageShaderWrite) != 0;
    check(writable == want, want ? "before the run loop: small colour target gets write usage" : "before the run loop: target usage untouched");
}

static int passes(id<MTLDevice> dev, const char *expect) {
    if (expect) early(dev, !strcmp(expect, "early"));
    CFRunLoopRunInMode(kCFRunLoopDefaultMode, 1.0, false);  // the library starts its Metal work on the main queue
    NSError *e = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:@(shader_src) options:nil error:&e];
    if (!lib) { printf("    library: %s\n", e.localizedDescription.UTF8String); return 3; }
    // BGRA8 targets are never converted (wrong format), so they take the merge path; the RGBA8 one is a small colour
    // target that becomes a proxy pass and, its shader being unknown, falls back to a real pass.
    id<MTLTexture> a = target(dev, MTLPixelFormatBGRA8Unorm), b = target(dev, MTLPixelFormatBGRA8Unorm), c = target(dev, MTLPixelFormatRGBA8Unorm);
    id<MTLRenderPipelineState> pb = pipeline(dev, lib, MTLPixelFormatBGRA8Unorm), pc = pipeline(dev, lib, MTLPixelFormatRGBA8Unorm);
    if (!a || !b || !c || !pb || !pc) return 3;
    id<MTLCommandQueue> q = [dev newCommandQueue];
    q.label = @"Engine Command Queue";
    id<MTLCommandBuffer> cb = [q commandBuffer];
    pass(cb, a, pb, true);
    for (int i = 0; i < 30; i++) pass(cb, a, pb, false);  // same attachments, all loads: merged
    pass(cb, b, pb, true);
    for (int i = 0; i < 80; i++) pass(cb, i & 1 ? b : a, pb, false);  // alternating: > 64 render passes, split
    pass(cb, c, pc, true);
    for (int i = 0; i < 9; i++) pass(cb, c, pc, false);
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl endEncoding];
    __block id<MTLCommandBuffer> got = nil;
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    [cb addCompletedHandler:^(id<MTLCommandBuffer> x) { got = x; dispatch_semaphore_signal(done); }];
    [cb commit];
    [cb waitUntilCompleted];
    const bool handled = !dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC));
    check(handled && got == cb, "completion handler called with the game's command buffer");
    check(cb.status == MTLCommandBufferStatusCompleted && !cb.error, "command buffer completed without error");
    check(all_pixels(a, 70), "merged and split passes on target A: 70 draws");
    check(all_pixels(b, 40), "split passes on target B: 40 draws");
    check(all_pixels(c, 9), "small colour passes (proxy fallback): 9 draws");
    return failures ? 1 : 0;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc < 2) return 2;
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { printf("host_kernels: no Metal device\n"); return 3; }
        if (!strcmp(argv[1], "kernels")) return kernels(dev);
        if (!strcmp(argv[1], "passes")) return passes(dev, argc > 2 ? argv[2] : NULL);
        return 2;
    }
}
