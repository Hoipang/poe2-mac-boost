// Shader compile diagnostics: see shaderstats.h. The hooks only time and count (a clock read, a thread-time read and a lock
// around calls that take milliseconds); everything is logged by a 1-second timer on a utility queue and by the health
// and session lines (diag.m). Each compile is also an os_signpost interval ("com.poe2-mac-boost", "shaders"), so an
// Instruments trace (Metal System Trace plus os_signpost) lines them up with the GPU timeline.
//
// Blocking calls are timed around the call, with the calling thread's CPU time: Metal compiles in its compiler
// service, so a thread waiting on it shows far more wall time than CPU time. Calls with a completion handler are timed
// from the request to the handler (what the game waits for before it can draw with the result). A call made while
// another timed call runs on the same thread (Metal calling its own methods) is passed through untimed.
//
// Shader compile priority (settings.json compile_priority): the game asks for its pipelines from threads at utility
// QoS, and Metal's compiler service works at the QoS of the request. While the game keeps every core busy, those
// requests lose to everything else (measured: about 4.5x fewer pipelines a second than at user-initiated, with calls
// up to ~1 s instead of ~40 ms). So, with it on, a calling thread whose requested QoS is below user-initiated is raised
// to user-initiated for the call and put back after it (or, where the raise is refused, given a QoS override for the
// call). A thread with no requested QoS is left alone (it couldn't be put back exactly).
#import <CoreFoundation/CoreFoundation.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <fts.h>
#include <os/lock.h>
#include <os/signpost.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/qos.h>
#include <time.h>
#include <unistd.h>
#include "hooks.h"
#include "log.h"
#include "shaderstats.h"

#define BURST_MS 30.0  // a second with this much compile time (summed over the calls in flight during it), or
#define BURST_CALLS 20  // this many compiles, gets a burst line

enum { K_RPS, K_CPS, K_LIB, K_FN, K_KINDS };
static const char *const kind_name[K_KINDS] = {"render pipelines", "compute pipelines", "libraries", "specialised functions"};
static const char *const kind_one[K_KINDS] = {"render pipeline", "compute pipeline", "library", "specialised function"};

#define MAX_TIDS 16
typedef struct {
    unsigned long n[K_KINDS], n_async[K_KINDS], n_main, n_archive, n_failed, burst_secs;
    unsigned long n_raised, n_overridden, n_unspecified;  // compile priority: calls raised, given an override, left alone
    double wall_ms[K_KINDS], sync_ms, cpu_ms, max_ms;
    uint64_t busy_ns;  // compile time in this interval, summed over the calls in flight (running ones included)
    unsigned in_flight_max, n_tids;
    unsigned min_qos;  // lowest QoS class of a calling thread (0: none seen yet)
    uint64_t tid[MAX_TIDS];
    char slowest[96];  // "<kind> <name>" of the slowest call
} bucket_t;

static os_unfair_lock lk = OS_UNFAIR_LOCK_INIT;
static bucket_t cur, period, session;  // cur: the running second; period: since the last health line
// Calls in flight, and when busy_ns was last brought up to date: each interval gets the compile time that falls in it,
// so a 15-second compile counts a second in each of the 15 seconds it spans, not 15 seconds in the last. Under lk.
static unsigned active;
static uint64_t active_since;
// Under lk, and reads the clock itself: a time taken before the lock could be older than active_since (another
// thread got the lock first) and move it back, counting that stretch twice. Each call's own duration uses its own
// times instead.
static void advance(void) {
    const uint64_t now = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    if (now <= active_since) return;
    if (active_since) cur.busy_ns += (uint64_t)active * (now - active_since);
    active_since = now;
}
static _Thread_local int depth;  // > 0 while a timed call runs on this thread
static os_log_t sp_log;
static bool installed, priority, verbose;  // verbose: the per-second burst lines (settings.json shader_log)
static dispatch_source_t tick;  // kept for the life of the game

// ---- Timing ------------------------------------------------------------------------------------------------------

typedef struct {
    uint64_t t0, c0, tid;  // the calling thread, its QoS and whether it is the main thread: recorded with the call at
    unsigned qos;          // its end, so everything about a call lands in one interval
    os_signpost_id_t sp;
    int kind;
    bool async, main, raised;
    char prio;  // compile priority: 1 raised, 2 given an override, 3 no requested QoS; counted with the call at its end
    qos_class_t before;  // raised: the thread's requested QoS and relative priority, to put back
    int rel;
    pthread_override_t ov;  // or an override to end
} tick_t;

// Compile priority, before the call: see the top of the file. Records in t what restore() needs, and what to count.
static void raise_qos(tick_t *t) {
    if (!priority) return;
    qos_class_t q = QOS_CLASS_UNSPECIFIED;
    int rel = 0;
    if (pthread_get_qos_class_np(pthread_self(), &q, &rel) || q >= QOS_CLASS_USER_INITIATED) return;
    if (q == QOS_CLASS_UNSPECIFIED) t->prio = 3;
    else if (!pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0)) t->raised = true, t->before = q, t->rel = rel, t->prio = 1;
    else if ((t->ov = pthread_override_qos_class_start_np(pthread_self(), QOS_CLASS_USER_INITIATED, 0))) t->prio = 2;
}
// After the call returns (for a call with a completion handler: after the request, not the handler).
static void restore(const tick_t *t) {
    if (t->raised) pthread_set_qos_class_self_np(t->before, t->rel);
    if (t->ov) pthread_override_qos_class_end_np(t->ov);
}

static tick_t begin(int kind, bool async) {
    tick_t t = {0};
    t.kind = kind, t.async = async, t.main = pthread_main_np();
    pthread_threadid_np(NULL, &t.tid);
    t.qos = (unsigned)qos_class_self();
    if (!t.qos) t.qos = QOS_CLASS_DEFAULT;
    t.t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    t.c0 = async ? 0 : clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID);
    os_unfair_lock_lock(&lk);
    advance();
    if (++active > cur.in_flight_max) cur.in_flight_max = active;
    os_unfair_lock_unlock(&lk);
    raise_qos(&t);
    t.sp = os_signpost_id_generate(sp_log);
    os_signpost_interval_begin(sp_log, t.sp, "compile", "%{public}s%{public}s", kind_one[kind], async ? " (async)" : "");
    return t;
}

// fn: the function to name the call by if it is the slowest (nil: none). name: or that name, if fn is nil.
static void end(tick_t t, bool ok, bool archive, id<MTLFunction> fn, NSString *name) {
    if (!t.async) restore(&t);  // a handler's request was put back when it returned
    const uint64_t now = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    const double ms = (now - t.t0) / 1e6;
    const double cpu = t.async ? 0 : (clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) - t.c0) / 1e6;
    os_signpost_interval_end(sp_log, t.sp, "compile", "%.2f ms", ms);
    char label[96] = "";
    if (ms >= 5) {  // naming costs an Objective-C call or two: only for calls that could be the slowest of a second
        @autoreleasepool {  // this thread's pool may never drain
            NSString *n = fn ? fn.name : name;
            size_t k = (size_t)snprintf(label, sizeof label, "%s%s", kind_one[t.kind], t.async ? " (async)" : "");
            if (n.length && k + 2 < sizeof label) {
                label[k] = ' ';
                [n getCString:label + k + 1 maxLength:sizeof label - k - 1 encoding:NSUTF8StringEncoding];
            }
        }
    }
    os_unfair_lock_lock(&lk);
    advance();
    active--;
    if (!cur.min_qos || t.qos < cur.min_qos) cur.min_qos = t.qos;
    cur.n_main += t.main;
    bool seen = false;
    for (unsigned i = 0; i < cur.n_tids && !seen; i++) seen = cur.tid[i] == t.tid;
    if (!seen && cur.n_tids < MAX_TIDS) cur.tid[cur.n_tids++] = t.tid;
    cur.n_raised += t.prio == 1, cur.n_overridden += t.prio == 2, cur.n_unspecified += t.prio == 3;
    cur.n[t.kind]++;
    cur.n_async[t.kind] += t.async;
    cur.wall_ms[t.kind] += ms;
    if (!t.async) cur.sync_ms += ms, cur.cpu_ms += cpu;
    cur.n_archive += archive;
    cur.n_failed += !ok;
    if (ms > cur.max_ms) {
        cur.max_ms = ms;
        strlcpy(cur.slowest, label[0] ? label : kind_one[t.kind], sizeof cur.slowest);
    }
    os_unfair_lock_unlock(&lk);
}

// The original raised an exception, which the caller may catch: undo what begin() did (the thread's QoS, its depth, the
// calls in flight) so the thread and the counts aren't left wrong. The call isn't counted. in_flight: false if the
// handler already ran, and end() undid that part.
static void cancel(const tick_t *t, bool in_flight) {
    restore(t);
    os_signpost_interval_end(sp_log, t->sp, "compile", "exception");
    if (in_flight) {
        os_unfair_lock_lock(&lk);
        advance();
        active--;
        os_unfair_lock_unlock(&lk);
    }
    depth--;
}
// Runs the original call; if it raises, cancel() before the exception goes on (@try costs nothing until a throw).
#define GUARDED(t, in_flight, ...) do { bool ok_ = false; @try { __VA_ARGS__; ok_ = true; } @finally { if (!ok_) cancel(&(t), (in_flight)); } } while (0)

// ---- The hooks ---------------------------------------------------------------------------------------------------
// Metal's new… methods return +1 objects: the blocking hooks and the typedefs of their originals say so (hooks.h).

#define ORIG(T, o) ((T)__atomic_load_n(&o, __ATOMIC_ACQUIRE))

static id<MTLFunction> render_fn(MTLRenderPipelineDescriptor *d) { return d.fragmentFunction ?: d.vertexFunction; }

// Render pipelines.
typedef id (*rps_fn)(id, SEL, MTLRenderPipelineDescriptor *, NSError **) BOOST_RETAINED;
typedef id (*rps_o_fn)(id, SEL, MTLRenderPipelineDescriptor *, MTLPipelineOption, id *, NSError **) BOOST_RETAINED;
typedef void (*rps_a_fn)(id, SEL, MTLRenderPipelineDescriptor *, MTLNewRenderPipelineStateCompletionHandler);
typedef void (*rps_oa_fn)(id, SEL, MTLRenderPipelineDescriptor *, MTLPipelineOption, MTLNewRenderPipelineStateWithReflectionCompletionHandler);
static IMP o_rps, o_rps_o, o_rps_a, o_rps_oa;

BOOST_RETAINED static id h_rps(id dv, SEL s, MTLRenderPipelineDescriptor *d, NSError **e) {
    if (depth) return ORIG(rps_fn, o_rps)(dv, s, d, e);
    depth++;
    const tick_t t = begin(K_RPS, false);
    id p;
    GUARDED(t, true, p = ORIG(rps_fn, o_rps)(dv, s, d, e));
    end(t, p != nil, d.binaryArchives.count > 0, render_fn(d), nil);
    depth--;
    return p;
}
BOOST_RETAINED static id h_rps_o(id dv, SEL s, MTLRenderPipelineDescriptor *d, MTLPipelineOption o, id *r, NSError **e) {
    if (depth) return ORIG(rps_o_fn, o_rps_o)(dv, s, d, o, r, e);
    depth++;
    const tick_t t = begin(K_RPS, false);
    id p;
    GUARDED(t, true, p = ORIG(rps_o_fn, o_rps_o)(dv, s, d, o, r, e));
    end(t, p != nil, d.binaryArchives.count > 0, render_fn(d), nil);
    depth--;
    return p;
}
static void h_rps_a(id dv, SEL s, MTLRenderPipelineDescriptor *d, MTLNewRenderPipelineStateCompletionHandler done) {
    if (depth || !done) { ORIG(rps_a_fn, o_rps_a)(dv, s, d, done); return; }
    const bool archive = d.binaryArchives.count > 0;
    id<MTLFunction> fn = render_fn(d);
    depth++;
    const tick_t t = begin(K_RPS, true);
    __block bool answered = false;  // the handler ran before an exception: end() already undid begin()
    GUARDED(t, !answered, ORIG(rps_a_fn, o_rps_a)(dv, s, d, ^(id<MTLRenderPipelineState> p, NSError *err) {
        answered = true;
        end(t, p != nil, archive, fn, nil);
        done(p, err);
    }));
    restore(&t);
    depth--;
}
static void h_rps_oa(id dv, SEL s, MTLRenderPipelineDescriptor *d, MTLPipelineOption o,
                     MTLNewRenderPipelineStateWithReflectionCompletionHandler done) {
    if (depth || !done) { ORIG(rps_oa_fn, o_rps_oa)(dv, s, d, o, done); return; }
    const bool archive = d.binaryArchives.count > 0;
    id<MTLFunction> fn = render_fn(d);
    depth++;
    const tick_t t = begin(K_RPS, true);
    __block bool answered = false;  // the handler ran before an exception: end() already undid begin()
    GUARDED(t, !answered, ORIG(rps_oa_fn, o_rps_oa)(dv, s, d, o, ^(id<MTLRenderPipelineState> p, MTLRenderPipelineReflection *r, NSError *err) {
        answered = true;
        end(t, p != nil, archive, fn, nil);
        done(p, r, err);
    }));
    restore(&t);
    depth--;
}

// Compute pipelines, from a function or a descriptor.
typedef id (*cps_fn)(id, SEL, id<MTLFunction>, NSError **) BOOST_RETAINED;
typedef id (*cps_o_fn)(id, SEL, id<MTLFunction>, MTLPipelineOption, id *, NSError **) BOOST_RETAINED;
typedef id (*cps_d_fn)(id, SEL, MTLComputePipelineDescriptor *, MTLPipelineOption, id *, NSError **) BOOST_RETAINED;
typedef void (*cps_a_fn)(id, SEL, id<MTLFunction>, MTLNewComputePipelineStateCompletionHandler);
typedef void (*cps_oa_fn)(id, SEL, id<MTLFunction>, MTLPipelineOption, MTLNewComputePipelineStateWithReflectionCompletionHandler);
typedef void (*cps_da_fn)(id, SEL, MTLComputePipelineDescriptor *, MTLPipelineOption, MTLNewComputePipelineStateWithReflectionCompletionHandler);
static IMP o_cps, o_cps_o, o_cps_d, o_cps_a, o_cps_oa, o_cps_da;

BOOST_RETAINED static id h_cps(id dv, SEL s, id<MTLFunction> f, NSError **e) {
    if (depth) return ORIG(cps_fn, o_cps)(dv, s, f, e);
    depth++;
    const tick_t t = begin(K_CPS, false);
    id p;
    GUARDED(t, true, p = ORIG(cps_fn, o_cps)(dv, s, f, e));
    end(t, p != nil, false, f, nil);
    depth--;
    return p;
}
BOOST_RETAINED static id h_cps_o(id dv, SEL s, id<MTLFunction> f, MTLPipelineOption o, id *r, NSError **e) {
    if (depth) return ORIG(cps_o_fn, o_cps_o)(dv, s, f, o, r, e);
    depth++;
    const tick_t t = begin(K_CPS, false);
    id p;
    GUARDED(t, true, p = ORIG(cps_o_fn, o_cps_o)(dv, s, f, o, r, e));
    end(t, p != nil, false, f, nil);
    depth--;
    return p;
}
BOOST_RETAINED static id h_cps_d(id dv, SEL s, MTLComputePipelineDescriptor *d, MTLPipelineOption o, id *r, NSError **e) {
    if (depth) return ORIG(cps_d_fn, o_cps_d)(dv, s, d, o, r, e);
    depth++;
    const tick_t t = begin(K_CPS, false);
    id p;
    GUARDED(t, true, p = ORIG(cps_d_fn, o_cps_d)(dv, s, d, o, r, e));
    end(t, p != nil, d.binaryArchives.count > 0, d.computeFunction, nil);
    depth--;
    return p;
}
static void h_cps_a(id dv, SEL s, id<MTLFunction> f, MTLNewComputePipelineStateCompletionHandler done) {
    if (depth || !done) { ORIG(cps_a_fn, o_cps_a)(dv, s, f, done); return; }
    depth++;
    const tick_t t = begin(K_CPS, true);
    __block bool answered = false;  // the handler ran before an exception: end() already undid begin()
    GUARDED(t, !answered, ORIG(cps_a_fn, o_cps_a)(dv, s, f, ^(id<MTLComputePipelineState> p, NSError *err) {
        answered = true;
        end(t, p != nil, false, f, nil);
        done(p, err);
    }));
    restore(&t);
    depth--;
}
static void h_cps_oa(id dv, SEL s, id<MTLFunction> f, MTLPipelineOption o, MTLNewComputePipelineStateWithReflectionCompletionHandler done) {
    if (depth || !done) { ORIG(cps_oa_fn, o_cps_oa)(dv, s, f, o, done); return; }
    depth++;
    const tick_t t = begin(K_CPS, true);
    __block bool answered = false;  // the handler ran before an exception: end() already undid begin()
    GUARDED(t, !answered, ORIG(cps_oa_fn, o_cps_oa)(dv, s, f, o, ^(id<MTLComputePipelineState> p, MTLComputePipelineReflection *r, NSError *err) {
        answered = true;
        end(t, p != nil, false, f, nil);
        done(p, r, err);
    }));
    restore(&t);
    depth--;
}
static void h_cps_da(id dv, SEL s, MTLComputePipelineDescriptor *d, MTLPipelineOption o,
                     MTLNewComputePipelineStateWithReflectionCompletionHandler done) {
    if (depth || !done) { ORIG(cps_da_fn, o_cps_da)(dv, s, d, o, done); return; }
    const bool archive = d.binaryArchives.count > 0;
    id<MTLFunction> fn = d.computeFunction;
    depth++;
    const tick_t t = begin(K_CPS, true);
    __block bool answered = false;  // the handler ran before an exception: end() already undid begin()
    GUARDED(t, !answered, ORIG(cps_da_fn, o_cps_da)(dv, s, d, o, ^(id<MTLComputePipelineState> p, MTLComputePipelineReflection *r, NSError *err) {
        answered = true;
        end(t, p != nil, archive, fn, nil);
        done(p, r, err);
    }));
    restore(&t);
    depth--;
}

// Specialised functions (function constants), on the library class: swapped at the first library the game makes.
typedef id (*fnc_fn)(id, SEL, NSString *, MTLFunctionConstantValues *, NSError **) BOOST_RETAINED;
typedef void (*fnc_a_fn)(id, SEL, NSString *, MTLFunctionConstantValues *, void (^)(id<MTLFunction>, NSError *));
static IMP o_fnc, o_fnc_a;

BOOST_RETAINED static id h_fnc(id lib, SEL s, NSString *name, MTLFunctionConstantValues *cv, NSError **e) {
    if (depth) return ORIG(fnc_fn, o_fnc)(lib, s, name, cv, e);
    depth++;
    const tick_t t = begin(K_FN, false);
    id f;
    GUARDED(t, true, f = ORIG(fnc_fn, o_fnc)(lib, s, name, cv, e));
    end(t, f != nil, false, nil, name);
    depth--;
    return f;
}
static void h_fnc_a(id lib, SEL s, NSString *name, MTLFunctionConstantValues *cv, void (^done)(id<MTLFunction>, NSError *)) {
    if (depth || !done) { ORIG(fnc_a_fn, o_fnc_a)(lib, s, name, cv, done); return; }
    NSString *n = [name copy];
    depth++;
    const tick_t t = begin(K_FN, true);
    __block bool answered = false;  // the handler ran before an exception: end() already undid begin()
    GUARDED(t, !answered, ORIG(fnc_a_fn, o_fnc_a)(lib, s, name, cv, ^(id<MTLFunction> f, NSError *err) {
        answered = true;
        end(t, f != nil, false, nil, n);
        done(f, err);
    }));
    restore(&t);
    depth--;
}

static int n_hooks;
// Once, at the first library from any of the library hooks, before it is returned: so shaderid's own library-class
// swaps (which run after its newLibraryWithData: original, this hook, returns) always wrap these, never race them.
static void library_class(id lib) {
    static dispatch_once_t once;
    if (!lib) return;
    dispatch_once(&once, ^{
        Class c = [lib class];
        int n = 0;
        n += boost_swap(c, @selector(newFunctionWithName:constantValues:error:), (IMP)h_fnc, &o_fnc) != NULL;
        n += boost_swap(c, @selector(newFunctionWithName:constantValues:completionHandler:), (IMP)h_fnc_a, &o_fnc_a) != NULL;
        boost_log("boost: shader stats: %d specialised-function methods on %s", n, class_getName(c));
    });
}

// Libraries: from data (the game's metallibs), source, or a file.
typedef id (*lib_d_fn)(id, SEL, dispatch_data_t, NSError **) BOOST_RETAINED;
typedef id (*lib_s_fn)(id, SEL, NSString *, MTLCompileOptions *, NSError **) BOOST_RETAINED;
typedef id (*lib_u_fn)(id, SEL, NSURL *, NSError **) BOOST_RETAINED;
typedef void (*lib_sa_fn)(id, SEL, NSString *, MTLCompileOptions *, MTLNewLibraryCompletionHandler);
static IMP o_lib_d, o_lib_s, o_lib_u, o_lib_sa;

BOOST_RETAINED static id h_lib_d(id dv, SEL s, dispatch_data_t data, NSError **e) {
    if (depth) return ORIG(lib_d_fn, o_lib_d)(dv, s, data, e);
    depth++;
    const tick_t t = begin(K_LIB, false);
    id lib;
    GUARDED(t, true, lib = ORIG(lib_d_fn, o_lib_d)(dv, s, data, e));
    end(t, lib != nil, false, nil, nil);
    depth--;
    library_class(lib);
    return lib;
}
BOOST_RETAINED static id h_lib_s(id dv, SEL s, NSString *src, MTLCompileOptions *o, NSError **e) {
    if (depth) return ORIG(lib_s_fn, o_lib_s)(dv, s, src, o, e);
    depth++;
    const tick_t t = begin(K_LIB, false);
    id lib;
    GUARDED(t, true, lib = ORIG(lib_s_fn, o_lib_s)(dv, s, src, o, e));
    end(t, lib != nil, false, nil, @"(source)");
    depth--;
    library_class(lib);
    return lib;
}
BOOST_RETAINED static id h_lib_u(id dv, SEL s, NSURL *url, NSError **e) {
    if (depth) return ORIG(lib_u_fn, o_lib_u)(dv, s, url, e);
    depth++;
    const tick_t t = begin(K_LIB, false);
    id lib;
    GUARDED(t, true, lib = ORIG(lib_u_fn, o_lib_u)(dv, s, url, e));
    end(t, lib != nil, false, nil, nil);
    depth--;
    library_class(lib);
    return lib;
}
static void h_lib_sa(id dv, SEL s, NSString *src, MTLCompileOptions *o, MTLNewLibraryCompletionHandler done) {
    if (depth || !done) { ORIG(lib_sa_fn, o_lib_sa)(dv, s, src, o, done); return; }
    depth++;
    const tick_t t = begin(K_LIB, true);
    __block bool answered = false;  // the handler ran before an exception: end() already undid begin()
    GUARDED(t, !answered, ORIG(lib_sa_fn, o_lib_sa)(dv, s, src, o, ^(id<MTLLibrary> lib, NSError *err) {
        answered = true;
        end(t, lib != nil, false, nil, @"(source)");
        library_class(lib);
        done(lib, err);
    }));
    restore(&t);
    depth--;
}

// ---- Logging -----------------------------------------------------------------------------------------------------

static void merge(bucket_t *into, const bucket_t *b) {
    for (int k = 0; k < K_KINDS; k++) into->n[k] += b->n[k], into->n_async[k] += b->n_async[k], into->wall_ms[k] += b->wall_ms[k];
    into->n_raised += b->n_raised, into->n_overridden += b->n_overridden, into->n_unspecified += b->n_unspecified;
    into->n_main += b->n_main, into->n_archive += b->n_archive, into->n_failed += b->n_failed, into->burst_secs += b->burst_secs;
    into->sync_ms += b->sync_ms, into->cpu_ms += b->cpu_ms, into->busy_ns += b->busy_ns;
    if (b->in_flight_max > into->in_flight_max) into->in_flight_max = b->in_flight_max;
    if (b->min_qos && (!into->min_qos || b->min_qos < into->min_qos)) into->min_qos = b->min_qos;
    for (unsigned i = 0; i < b->n_tids; i++) {
        bool seen = false;
        for (unsigned j = 0; j < into->n_tids && !seen; j++) seen = into->tid[j] == b->tid[i];
        if (!seen && into->n_tids < MAX_TIDS) into->tid[into->n_tids++] = b->tid[i];
    }
    if (b->max_ms > into->max_ms) into->max_ms = b->max_ms, memcpy(into->slowest, b->slowest, sizeof into->slowest);
}

static unsigned long calls(const bucket_t *b) {
    unsigned long n = 0;
    for (int k = 0; k < K_KINDS; k++) n += b->n[k];
    return n;
}

static const char *qos_name(unsigned q) {
    switch (q) {
        case QOS_CLASS_USER_INTERACTIVE: return "user-interactive";
        case QOS_CLASS_USER_INITIATED: return "user-initiated";
        case QOS_CLASS_DEFAULT: return "default";
        case QOS_CLASS_UTILITY: return "utility";
        case QOS_CLASS_BACKGROUND: return "background";
    }
    return "?";
}

static void log_bucket(const char *what, const bucket_t *b) {
    char kinds[400] = "";
    size_t k = 0;
    for (int i = 0; i < K_KINDS && k < sizeof kinds; i++)
        k += (size_t)snprintf(kinds + k, sizeof kinds - k, "%s%s %lu (%lu async) %.0f ms", i ? ", " : "", kind_name[i], b->n[i],
                              b->n_async[i], b->wall_ms[i]);
    if (!calls(b) && !b->busy_ns) { boost_log("boost: shaders %s: none compiled", what); return; }
    char prio[120] = "";
    if (priority)
        snprintf(prio, sizeof prio, "; priority: %lu calls raised to user-initiated, %lu given an override, %lu with no QoS left alone",
                 b->n_raised, b->n_overridden, b->n_unspecified);
    char bursts[48] = "";
    if (strcmp(what, "burst")) snprintf(bursts, sizeof bursts, "; %lu burst seconds", b->burst_secs);
    boost_log("boost: shaders %s: %s; compiling %.0f ms (summed over the calls in flight); slowest finished %.1f ms (%s); %s%u threads (%lu calls on the main thread), up to %u at once, "
              "lowest QoS %s; blocking calls %.0f ms, %.0f ms of it CPU; %lu with a binary archive, %lu failed%s%s",
              what, kinds, b->busy_ns / 1e6, b->max_ms, b->slowest[0] ? b->slowest : "none", b->n_tids >= MAX_TIDS ? "at least " : "", b->n_tids, b->n_main,
              b->in_flight_max, qos_name(b->min_qos), b->sync_ms, b->cpu_ms, b->n_archive, b->n_failed, prio, bursts);
}

// Utility queue, every second: the running second goes into the period and session totals, and gets a burst line if
// it had a lot of compile work.
static void every_second(void) {
    os_unfair_lock_lock(&lk);
    advance();
    bucket_t b = cur;
    memset(&cur, 0, sizeof cur);
    cur.in_flight_max = active;  // calls still running are in flight in the next second too
    const bool burst = b.busy_ns / 1e6 >= BURST_MS || calls(&b) >= BURST_CALLS;
    b.burst_secs = burst;
    merge(&period, &b);
    merge(&session, &b);
    os_unfair_lock_unlock(&lk);
    if (burst && verbose) log_bucket("burst", &b);
}

// The size of Metal's shader cache for this app ($DARWIN_USER_CACHE_DIR/<bundle id>/com.apple.metal): whether the
// compiled shaders of earlier sessions are there, and how much a session adds. Utility queue (it walks the folder).
static void log_metal_cache(void) {
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{
        char dir[1024] = "", path[1200];
        CFBundleRef bundle = CFBundleGetMainBundle();
        CFStringRef bid = bundle ? CFBundleGetIdentifier(bundle) : NULL;
        char bundle_id[256] = "";
        if (!confstr(_CS_DARWIN_USER_CACHE_DIR, dir, sizeof dir) || !bid ||
            !CFStringGetCString(bid, bundle_id, sizeof bundle_id, kCFStringEncodingUTF8)) return;
        snprintf(path, sizeof path, "%s%s/com.apple.metal", dir, bundle_id);
        char *const roots[] = {path, NULL};
        FTS *fts = fts_open(roots, FTS_PHYSICAL | FTS_NOCHDIR, NULL);
        if (!fts) return;
        unsigned long long bytes = 0, files = 0;
        for (FTSENT *e; (e = fts_read(fts));)
            if (e->fts_info == FTS_F) bytes += (unsigned long long)e->fts_statp->st_size, files++;
        fts_close(fts);
        boost_log("boost: Metal shader cache %.2f GB in %llu files", bytes / 1073741824.0, files);
    });
}

void shaderstats_log(const char *what) {
    if (!installed) return;
    const bool health = !strcmp(what, "health");
    os_unfair_lock_lock(&lk);
    bucket_t b = health ? period : session;
    if (health) memset(&period, 0, sizeof period);
    else advance(), merge(&b, &cur);  // at exit: the last part-second too, up to now for calls still running
    os_unfair_lock_unlock(&lk);
    log_bucket(what, &b);
    if (health) log_metal_cache();
}

// ---- Install -----------------------------------------------------------------------------------------------------

void shaderstats_install(id<MTLDevice> dev, bool shader_log, bool compile_priority) {
    priority = compile_priority;
    verbose = shader_log;
    sp_log = os_log_create("com.poe2-mac-boost", "shaders");
    Class c = [(id)dev class];
    const struct { SEL sel; IMP hook; IMP *orig; } hooks[] = {
        {@selector(newLibraryWithData:error:), (IMP)h_lib_d, &o_lib_d},
        {@selector(newLibraryWithSource:options:error:), (IMP)h_lib_s, &o_lib_s},
        {@selector(newLibraryWithURL:error:), (IMP)h_lib_u, &o_lib_u},
        {@selector(newLibraryWithSource:options:completionHandler:), (IMP)h_lib_sa, &o_lib_sa},
        {@selector(newRenderPipelineStateWithDescriptor:error:), (IMP)h_rps, &o_rps},
        {@selector(newRenderPipelineStateWithDescriptor:options:reflection:error:), (IMP)h_rps_o, &o_rps_o},
        {@selector(newRenderPipelineStateWithDescriptor:completionHandler:), (IMP)h_rps_a, &o_rps_a},
        {@selector(newRenderPipelineStateWithDescriptor:options:completionHandler:), (IMP)h_rps_oa, &o_rps_oa},
        {@selector(newComputePipelineStateWithFunction:error:), (IMP)h_cps, &o_cps},
        {@selector(newComputePipelineStateWithFunction:options:reflection:error:), (IMP)h_cps_o, &o_cps_o},
        {@selector(newComputePipelineStateWithDescriptor:options:reflection:error:), (IMP)h_cps_d, &o_cps_d},
        {@selector(newComputePipelineStateWithFunction:completionHandler:), (IMP)h_cps_a, &o_cps_a},
        {@selector(newComputePipelineStateWithFunction:options:completionHandler:), (IMP)h_cps_oa, &o_cps_oa},
        {@selector(newComputePipelineStateWithDescriptor:options:completionHandler:), (IMP)h_cps_da, &o_cps_da},
    };
    for (size_t i = 0; i < sizeof hooks / sizeof hooks[0]; i++) n_hooks += boost_swap(c, hooks[i].sel, hooks[i].hook, hooks[i].orig) != NULL;
    installed = true;
    dispatch_source_t t = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, dispatch_get_global_queue(QOS_CLASS_UTILITY, 0));
    dispatch_source_set_timer(t, dispatch_time(DISPATCH_TIME_NOW, NSEC_PER_SEC), NSEC_PER_SEC, NSEC_PER_SEC / 4);
    dispatch_source_set_event_handler(t, ^{ every_second(); });
    dispatch_resume(t);
    tick = t;
    char conc[80] = "";
    if (@available(macOS 13.3, *))
        snprintf(conc, sizeof conc, "; Metal compiles up to %lu at once (maximize %s)",
                 (unsigned long)dev.maximumConcurrentCompilationTaskCount, dev.shouldMaximizeConcurrentCompilation ? "on" : "off");
    boost_log("boost: shader stats on (%d of %zu compile methods on %s)%s", n_hooks, sizeof hooks / sizeof hooks[0],
              class_getName(c), conc);
    if (priority) boost_log("boost: shader compile priority on (user-initiated while compiling)");
    log_metal_cache();
}
