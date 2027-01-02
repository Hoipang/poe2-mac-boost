#import <Foundation/Foundation.h>
#include <stdio.h>
#include <stdlib.h>
#include <limits.h>
#include "settings.h"

static bool bool_key_or(NSDictionary *d, NSString *key, bool dflt) {  // dflt unless the value is a JSON boolean
    id v = d[key];
    if (![v isKindOfClass:[NSNumber class]] || CFGetTypeID((__bridge CFTypeRef)v) != CFBooleanGetTypeID()) return dflt;
    return [v boolValue];
}
static bool bool_key(NSDictionary *d, NSString *key) { return bool_key_or(d, key, true); }

boost_settings_t boost_settings_read(const char *path) {
    boost_settings_t s = {true, true, true, true, true, true, false};
    if (!path) return s;
    @autoreleasepool {
        NSData *data = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:path]];
        if (!data) return s;
        id root = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
        if (![root isKindOfClass:[NSDictionary class]]) return s;
        s.enabled = bool_key(root, @"enabled");
        s.concurrent_compute = bool_key(root, @"concurrent_compute");
        s.notch = bool_key(root, @"notch");
        s.small_passes = bool_key(root, @"small_passes");
        s.merge_passes = bool_key(root, @"merge_passes");
        s.compile_priority = bool_key(root, @"compile_priority");
        s.shader_log = bool_key_or(root, @"shader_log", false);
    }
    return s;
}

const char *boost_folder(void) {
    static char path[PATH_MAX];
    const char *home = getenv("HOME");
    if (!home || !*home) return NULL;
    snprintf(path, sizeof path, "%s/Library/Application Support/poe2-mac-boost", home);
    return path;
}

const char *boost_settings_path(void) {
    static char path[PATH_MAX];
    const char *dir = boost_folder();
    if (!dir) return NULL;
    snprintf(path, sizeof path, "%s/settings.json", dir);
    return path;
}
