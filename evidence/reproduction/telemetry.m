#import <Foundation/Foundation.h>
#import <CoreFoundation/CoreFoundation.h>
#import <dlfcn.h>
#import <libproc.h>
#import <sys/sysctl.h>

typedef struct __IOReportSubscriptionRef* IOReportSubscriptionRef;
typedef CFDictionaryRef (*IOReportCopyChannelsInGroup_t)(CFStringRef, CFStringRef, uint64_t, uint64_t, uint64_t);
typedef void (*IOReportMergeChannels_t)(CFMutableDictionaryRef, CFDictionaryRef, CFTypeRef);
typedef IOReportSubscriptionRef (*IOReportCreateSubscription_t)(void*, CFMutableDictionaryRef, CFMutableDictionaryRef*, uint64_t, CFTypeRef);
typedef CFDictionaryRef (*IOReportCreateSamples_t)(IOReportSubscriptionRef, CFMutableDictionaryRef, CFTypeRef);
typedef CFDictionaryRef (*IOReportCreateSamplesDelta_t)(CFDictionaryRef, CFDictionaryRef, CFTypeRef);
typedef int64_t (*IOReportSimpleGetIntegerValue_t)(CFDictionaryRef, int32_t);
typedef CFStringRef (*IOReportChannelGetChannelName_t)(CFDictionaryRef);
typedef CFStringRef (*IOReportChannelGetGroup_t)(CFDictionaryRef);
typedef CFStringRef (*IOReportChannelGetSubGroup_t)(CFDictionaryRef);
typedef CFStringRef (*IOReportChannelGetUnitLabel_t)(CFDictionaryRef);
typedef int (*IOReportIterate_t)(CFDictionaryRef, int (^)(CFDictionaryRef));

static void get_swap(double *used_mb, double *total_mb) {
    struct xsw_usage xsw;
    size_t sz = sizeof(xsw);
    if (sysctlbyname("vm.swapusage", &xsw, &sz, NULL, 0) == 0) {
        *used_mb = (double)xsw.xsu_used / (1024.0 * 1024.0);
        *total_mb = (double)xsw.xsu_total / (1024.0 * 1024.0);
    } else {
        *used_mb = -1; *total_mb = -1;
    }
}

static void get_pid_mem(pid_t pid, double *rss_mib, double *foot_mib) {
    *rss_mib = 0; *foot_mib = 0;
    if (pid <= 0) return;
    struct rusage_info_v4 ri;
    if (proc_pid_rusage(pid, RUSAGE_INFO_V4, (rusage_info_t *)&ri) == 0) {
        *rss_mib = (double)ri.ri_resident_size / (1024.0 * 1024.0);
        *foot_mib = (double)ri.ri_phys_footprint / (1024.0 * 1024.0);
    }
}

int main(int argc, char **argv) {
    @autoreleasepool {
        double interval = (argc > 1) ? atof(argv[1]) : 0.5;
        int samples = (argc > 2) ? atoi(argv[2]) : 2;
        pid_t pid = (argc > 3) ? atoi(argv[3]) : 0;

        void *h = dlopen("/usr/lib/libIOReport.dylib", RTLD_NOW);
        if (!h) { fprintf(stderr, "dlopen failed\n"); return 1; }

        IOReportCopyChannelsInGroup_t fnCopy = dlsym(h, "IOReportCopyChannelsInGroup");
        IOReportCreateSubscription_t fnSub = dlsym(h, "IOReportCreateSubscription");
        IOReportCreateSamples_t fnSamp = dlsym(h, "IOReportCreateSamples");
        IOReportCreateSamplesDelta_t fnDelta = dlsym(h, "IOReportCreateSamplesDelta");
        IOReportSimpleGetIntegerValue_t fnInt = dlsym(h, "IOReportSimpleGetIntegerValue");
        IOReportChannelGetChannelName_t fnName = dlsym(h, "IOReportChannelGetChannelName");
        IOReportChannelGetUnitLabel_t fnUnit = dlsym(h, "IOReportChannelGetUnitLabel");
        IOReportIterate_t fnIter = dlsym(h, "IOReportIterate");

        CFDictionaryRef ch = fnCopy(CFSTR("Energy Model"), NULL, 0, 0, 0);
        if (!ch) { fprintf(stderr, "no Energy Model channels\n"); return 1; }
        CFMutableDictionaryRef mch = CFDictionaryCreateMutableCopy(kCFAllocatorDefault, 0, ch);
        CFRelease(ch);
        CFMutableDictionaryRef subCh = NULL;
        IOReportSubscriptionRef sub = fnSub(NULL, mch, &subCh, 0, NULL);
        if (!sub || !subCh) { fprintf(stderr, "sub failed\n"); return 1; }

        CFDictionaryRef prev = fnSamp(sub, subCh, NULL);
        double t_prev = CFAbsoluteTimeGetCurrent();

        for (int i = 0; i < samples; i++) {
            usleep((useconds_t)(interval * 1e6));
            CFDictionaryRef cur = fnSamp(sub, subCh, NULL);
            double t_cur = CFAbsoluteTimeGetCurrent();
            double dt = t_cur - t_prev;

            CFDictionaryRef delta = fnDelta(prev, cur, NULL);
            __block double cpu_j = 0, gpu_j = 0, ane_j = 0, dram_j = 0, other_j = 0;

            fnIter(delta, ^int(CFDictionaryRef item) {
                CFStringRef name = fnName(item);
                CFStringRef unit = fnUnit(item);
                int64_t val = fnInt(item, 0);
                if (!name || !unit) return 0;
                NSString *nsName = (__bridge NSString *)name;
                NSString *nsUnit = (__bridge NSString *)unit;
                double j = 0;
                if ([nsUnit isEqualToString:@"nJ"]) j = val * 1e-9;
                else if ([nsUnit isEqualToString:@"uJ"]) j = val * 1e-6;
                else if ([nsUnit isEqualToString:@"mJ"]) j = val * 1e-3;
                else if ([nsUnit isEqualToString:@"J"]) j = (double)val;
                else return 0;

                if ([nsName isEqualToString:@"CPU Energy"]) cpu_j += j;
                else if ([nsName isEqualToString:@"GPU Energy"]) gpu_j += j;
                else if ([nsName hasPrefix:@"ANE"]) ane_j += j;
                else if ([nsName isEqualToString:@"DRAM Energy"] || [nsName containsString:@"DRAM"]) dram_j += j;
                else if ([nsName hasSuffix:@"Energy"]) other_j += j;
                return 0;
            });

            double total_j = cpu_j + gpu_j + ane_j + dram_j;
            double swap_used, swap_total, rss, foot;
            get_swap(&swap_used, &swap_total);
            get_pid_mem(pid, &rss, &foot);
            long therm = (long)[NSProcessInfo processInfo].thermalState;

            printf("{\"dt\":%.4f,\"cpu_w\":%.3f,\"gpu_w\":%.3f,\"ane_w\":%.3f,\"dram_w\":%.3f,\"pkg_w\":%.3f,\"pkg_j\":%.4f,\"therm\":%ld,\"swap_mb\":%.1f,\"rss_mib\":%.1f,\"foot_mib\":%.1f}\n",
                dt, cpu_j/dt, gpu_j/dt, ane_j/dt, dram_j/dt, total_j/dt, total_j, therm, swap_used, rss, foot);
            fflush(stdout);

            CFRelease(delta);
            CFRelease(prev);
            prev = cur;
            t_prev = t_cur;
        }
        CFRelease(prev);
    }
    return 0;
}
