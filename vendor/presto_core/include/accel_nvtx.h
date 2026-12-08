#ifndef ACCEL_NVTX_H
#define ACCEL_NVTX_H

#include <stdlib.h>
#include <string.h>

#if defined(__has_include)
#if __has_include(<nvtx3/nvToolsExt.h>)
#define ACCEL_HAS_NVTX 1
#include <nvtx3/nvToolsExt.h>
#elif __has_include(<nvToolsExt.h>)
#define ACCEL_HAS_NVTX 1
#include <nvToolsExt.h>
#else
#define ACCEL_HAS_NVTX 0
#endif
#else
#define ACCEL_HAS_NVTX 0
#endif

static inline int accel_nvtx_enabled(void)
{
    static int initialized = 0;
    static int enabled = 1;

    if (!initialized)
    {
        const char *env = getenv("ACCEL_NVTX");
        enabled = !(env != NULL && env[0] != '\0' && strcmp(env, "0") == 0);
        initialized = 1;
    }
    return enabled;
}

static inline void accel_nvtx_push(const char *name)
{
#if ACCEL_HAS_NVTX
    if (accel_nvtx_enabled())
        nvtxRangePushA(name);
#else
    (void)name;
#endif
}

static inline void accel_nvtx_pop(void)
{
#if ACCEL_HAS_NVTX
    if (accel_nvtx_enabled())
        nvtxRangePop();
#endif
}

#endif
