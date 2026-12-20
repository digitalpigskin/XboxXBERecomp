#pragma once
// What the recompiled code takes from the C++ library, for building it with X86_FREESTANDING: on the player's
// machine, by the bundled compiler, without system headers. The maths and memory functions are the C
// library's own (libc and libm on Linux, the UCRT on Windows), bound when the game module loads, so results
// match a build that links the code into the executable.

typedef __INT8_TYPE__ int8_t;
typedef __INT16_TYPE__ int16_t;
typedef __INT32_TYPE__ int32_t;
typedef __INT64_TYPE__ int64_t;
typedef __UINT8_TYPE__ uint8_t;
typedef __UINT16_TYPE__ uint16_t;
typedef __UINT32_TYPE__ uint32_t;
typedef __UINT64_TYPE__ uint64_t;
typedef __SIZE_TYPE__ size_t;
typedef __UINTPTR_TYPE__ uintptr_t;
typedef __INTPTR_TYPE__ intptr_t;

#define INT8_MIN (-128)
#define INT8_MAX 127
#define INT16_MIN (-32767 - 1)
#define INT16_MAX 32767
#define INT32_MIN (-2147483647 - 1)
#define INT32_MAX 2147483647
#define INT64_MIN (-9223372036854775807LL - 1)
#define INT64_MAX 9223372036854775807LL
#define UINT8_MAX 255
#define UINT16_MAX 65535
#define UINT32_MAX 4294967295u
#define UINT64_MAX 18446744073709551615ULL

#define NAN (__builtin_nanf(""))
#define INFINITY (__builtin_inff())
#define FP_NAN 0
#define FP_INFINITE 1
#define FP_ZERO 2
#define FP_SUBNORMAL 3
#define FP_NORMAL 4

extern "C" {
double sin(double);
double cos(double);
double tan(double);
double atan2(double, double);
double log2(double);
double exp2(double);
double ldexp(double, int);
double frexp(double, int*);
double fmod(double, double);
double sqrt(double);
float sqrtf(float);
void* memcpy(void*, const void*, size_t);
void* memmove(void*, const void*, size_t);
void* memset(void*, int, size_t);
}

namespace std {
using ::int8_t; using ::int16_t; using ::int32_t; using ::int64_t;
using ::uint8_t; using ::uint16_t; using ::uint32_t; using ::uint64_t;
using ::size_t; using ::uintptr_t; using ::intptr_t;
using ::sin; using ::cos; using ::tan; using ::atan2; using ::log2; using ::exp2; using ::ldexp; using ::frexp;
using ::fmod; using ::memcpy; using ::memmove; using ::memset;

inline double sqrt(double v) { return __builtin_sqrt(v); }
inline float sqrt(float v) { return __builtin_sqrtf(v); }
inline double fabs(double v) { return __builtin_fabs(v); }
inline float fabs(float v) { return __builtin_fabsf(v); }
inline double floor(double v) { return __builtin_floor(v); }
inline float floor(float v) { return __builtin_floorf(v); }
inline double ceil(double v) { return __builtin_ceil(v); }
inline float ceil(float v) { return __builtin_ceilf(v); }
inline double trunc(double v) { return __builtin_trunc(v); }
inline float trunc(float v) { return __builtin_truncf(v); }
inline double nearbyint(double v) { return __builtin_nearbyint(v); }
inline float nearbyint(float v) { return __builtin_nearbyintf(v); }
inline bool isnan(double v) { return __builtin_isnan(v); }
inline bool isnan(float v) { return __builtin_isnan(v); }
inline bool isinf(double v) { return __builtin_isinf(v); }
inline bool isinf(float v) { return __builtin_isinf(v); }
inline bool signbit(double v) { return __builtin_signbit(v); }
inline bool signbit(float v) { return __builtin_signbit(v); }
inline int fpclassify(double v) { return __builtin_fpclassify(FP_NAN, FP_INFINITE, FP_NORMAL, FP_SUBNORMAL, FP_ZERO, v); }
inline int fpclassify(float v) { return __builtin_fpclassify(FP_NAN, FP_INFINITE, FP_NORMAL, FP_SUBNORMAL, FP_ZERO, v); }

template <class T> struct numeric_limits;
#define X86_LIMITS(T, lo, hi)                              \
    template <> struct numeric_limits<T> {                 \
        static constexpr T min() { return T(lo); }        \
        static constexpr T max() { return T(hi); }        \
    };
X86_LIMITS(int8_t, -128, 127)
X86_LIMITS(uint8_t, 0, 255)
X86_LIMITS(int16_t, -32768, 32767)
X86_LIMITS(uint16_t, 0, 65535)
X86_LIMITS(int32_t, -2147483647 - 1, 2147483647)
X86_LIMITS(uint32_t, 0, 4294967295u)
#undef X86_LIMITS
}  // namespace std
