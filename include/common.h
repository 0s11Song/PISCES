#pragma once

#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <algorithm>
#include <chrono>
#include <cuda_runtime.h>

#ifndef CUDA_CHECK
#define CUDA_CHECK(x) do { \
    cudaError_t _e = (x); \
    if (_e != cudaSuccess) { \
        std::cerr << "[CUDA Error] " << __FILE__ << ":" << __LINE__ \
                  << " " << cudaGetErrorString(_e) << std::endl; \
        exit(1); \
    } \
} while(0)
#endif

// Pulsar and dispersion constants
constexpr double DISPERSION_CONSTANT = 4.148808e3; // MHz^2 pc^-1 cm^3 s
constexpr double SECPERDAY = 86400.0;             // seconds per day
constexpr double SPEED_OF_LIGHT = 299792458.0;   // m/s

enum class FileType {
    FILTERBANK,
    PSRFITS,
    UNKNOWN
};

enum class RawDataType {
    UINT8,
    INT8,
    UINT16,
    INT16,
    FLOAT32,
    UNKNOWN
};

inline const char* raw_data_type_to_string(RawDataType type) {
    switch (type) {
        case RawDataType::UINT8:   return "uint8";
        case RawDataType::INT8:    return "int8";
        case RawDataType::UINT16:  return "uint16";
        case RawDataType::INT16:   return "int16";
        case RawDataType::FLOAT32: return "float32";
        default:                   return "unknown";
    }
}

