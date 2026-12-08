#include <stdint.h>
#include <string.h>
#include "presto.h"

enum { CACHE_SIZE = 512, MAX_RESPONSE = 512 };

struct response_entry {
    uint64_t fraction, drift;
    int length;
    fcomplex values[MAX_RESPONSE];
};

static _Thread_local struct response_entry response_cache[CACHE_SIZE];
static _Thread_local fcomplex *borrowed_response;

// A cache fill generates one response vector. Other callers still own their allocations.
fcomplex *accel_alloc_z_response(long length)
{
    return borrowed_response ? borrowed_response : gen_cvect(length);
}

// PRESTO uses the same fractional r and z in many of the initial simplex
// evaluations. Cache exact response coefficients, independently of the FFT.
// This is private to rzinterp.c, which releases a response before requesting another.
fcomplex *accel_cached_z_response(double fraction, int numbetween, double z, int length)
{
    if (numbetween != 1 || length <= 0 || length > MAX_RESPONSE)
        return gen_z_response(fraction, numbetween, z, length);

    uint64_t r_bits, z_bits;
    memcpy(&r_bits, &fraction, sizeof(r_bits));
    memcpy(&z_bits, &z, sizeof(z_bits));
    uint64_t hash = r_bits ^ (r_bits >> 31) ^ (z_bits * UINT64_C(0x9e3779b97f4a7c15));
    hash ^= (hash >> 29) ^ (hash >> 51) ^ (uint64_t)length;
    struct response_entry *entry = &response_cache[hash & (CACHE_SIZE - 1)];
    borrowed_response = entry->values;
    if (entry->length != length || entry->fraction != r_bits || entry->drift != z_bits) {
        gen_z_response(fraction, numbetween, z, length);
        entry->fraction = r_bits;
        entry->drift = z_bits;
        entry->length = length;
    }
    return borrowed_response;
}

void accel_release_response(void *response)
{
    if (response == borrowed_response)
        borrowed_response = NULL;
    else
        vect_free(response);
}
