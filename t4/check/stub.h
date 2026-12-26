// What NVRTC declares by itself, for clang: check.sh compiles a kernel file to PTX with it on a machine without CUDA. Nothing here runs.
#pragma once
#define __CUDACC__ 1
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __shared__ __attribute__((shared))
#define __constant__ __attribute__((constant))
#define __host__ __attribute__((host))
#define __forceinline__ __inline__ __attribute__((always_inline))
#define __launch_bounds__(...) __attribute__((launch_bounds(__VA_ARGS__)))
#define __align__(n) __attribute__((aligned(n)))
typedef unsigned long size_t_;
struct int2 { int x, y; } __align__(8);
struct uint2 { unsigned x, y; } __align__(8);
struct int4 { int x, y, z, w; } __align__(16);
struct uint4 { unsigned x, y, z, w; } __align__(16);
struct float2 { float x, y; } __align__(8);
struct float4 { float x, y, z, w; } __align__(16);
struct ulonglong2 { unsigned long long x, y; } __align__(16);
struct dim3_ { unsigned x, y, z; };
#define D_ static __device__ __forceinline__
D_ uint2 make_uint2(unsigned x, unsigned y) { uint2 r = {x, y}; return r; }
D_ uint4 make_uint4(unsigned x, unsigned y, unsigned z, unsigned w) { uint4 r = {x, y, z, w}; return r; }
D_ int4 make_int4(int x, int y, int z, int w) { int4 r = {x, y, z, w}; return r; }
D_ float2 make_float2(float x, float y) { float2 r = {x, y}; return r; }
D_ float4 make_float4(float x, float y, float z, float w) { float4 r = {x, y, z, w}; return r; }
#define threadIdx (dim3_{(unsigned)__nvvm_read_ptx_sreg_tid_x(), (unsigned)__nvvm_read_ptx_sreg_tid_y(), (unsigned)__nvvm_read_ptx_sreg_tid_z()})
#define blockIdx (dim3_{(unsigned)__nvvm_read_ptx_sreg_ctaid_x(), (unsigned)__nvvm_read_ptx_sreg_ctaid_y(), (unsigned)__nvvm_read_ptx_sreg_ctaid_z()})
#define blockDim (dim3_{(unsigned)__nvvm_read_ptx_sreg_ntid_x(), (unsigned)__nvvm_read_ptx_sreg_ntid_y(), (unsigned)__nvvm_read_ptx_sreg_ntid_z()})
#define gridDim (dim3_{(unsigned)__nvvm_read_ptx_sreg_nctaid_x(), (unsigned)__nvvm_read_ptx_sreg_nctaid_y(), (unsigned)__nvvm_read_ptx_sreg_nctaid_z()})
D_ int __popc(unsigned x) { return __builtin_popcount(x); }
D_ int __popcll(unsigned long long x) { return __builtin_popcountll(x); }
D_ int __ffs(int x) { return __builtin_ffs(x); }
D_ int __ffsll(long long x) { return __builtin_ffsll(x); }
D_ int __clz(int x) { return x ? __builtin_clz(x) : 32; }
D_ int __clzll(long long x) { return x ? __builtin_clzll(x) : 64; }
D_ unsigned __brev(unsigned x) { return __builtin_bitreverse32(x); }
D_ unsigned long long __brevll(unsigned long long x) { return __builtin_bitreverse64(x); }
D_ unsigned __byte_perm(unsigned a, unsigned b, unsigned s) { unsigned r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
D_ float __uint_as_float(unsigned x) { return __builtin_bit_cast(float, x); }
D_ float __int_as_float(int x) { return __builtin_bit_cast(float, x); }
D_ unsigned __float_as_uint(float x) { return __builtin_bit_cast(unsigned, x); }
D_ int __float_as_int(float x) { return __builtin_bit_cast(int, x); }
D_ float fmaf(float a, float b, float c) { return __builtin_fmaf(a, b, c); }
D_ float fminf(float a, float b) { return __builtin_fminf(a, b); }
D_ float fmaxf(float a, float b) { return __builtin_fmaxf(a, b); }
D_ float rintf(float a) { return __builtin_rintf(a); }
D_ float floorf(float a) { return __builtin_floorf(a); }
D_ float fabsf(float a) { return __builtin_fabsf(a); }
D_ float sqrtf(float a) { float r; asm("sqrt.rn.f32 %0, %1;" : "=f"(r) : "f"(a)); return r; }
D_ float rsqrtf(float a) { float r; asm("rsqrt.approx.f32 %0, %1;" : "=f"(r) : "f"(a)); return r; }
D_ float expf(float a) { return a; }   // for the check alone
D_ float __exp2f(float a) { return a; }
D_ float log1pf(float a) { return a; }
D_ int atomicAdd(int* p, int v) { return __atomic_fetch_add(p, v, __ATOMIC_RELAXED); }
D_ unsigned atomicAdd(unsigned* p, unsigned v) { return __atomic_fetch_add(p, v, __ATOMIC_RELAXED); }
D_ unsigned long long atomicAdd(unsigned long long* p, unsigned long long v) { return __atomic_fetch_add(p, v, __ATOMIC_RELAXED); }
D_ float atomicAdd(float* p, float v) { float r; asm volatile("atom.add.f32 %0, [%1], %2;" : "=f"(r) : "l"(p), "f"(v) : "memory"); return r; }
D_ unsigned atomicOr(unsigned* p, unsigned v) { return __atomic_fetch_or(p, v, __ATOMIC_RELAXED); }
D_ float powf(float a, float b) { return a * b; }   // for the check alone
D_ float cosf(float a) { return a; }
D_ int atomicMax(int* p, int v) { return __atomic_fetch_max(p, v, __ATOMIC_RELAXED); }
D_ unsigned atomicMax(unsigned* p, unsigned v) { return __atomic_fetch_max(p, v, __ATOMIC_RELAXED); }
D_ int __shfl_sync(unsigned m, int v, int s) { int r; asm volatile("shfl.sync.idx.b32 %0, %1, %2, 31, %3;" : "=r"(r) : "r"(v), "r"(s), "r"(m)); return r; }
D_ int __shfl_xor_sync(unsigned m, int v, int s) { int r; asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 31, %3;" : "=r"(r) : "r"(v), "r"(s), "r"(m)); return r; }
D_ float __shfl_xor_sync(unsigned m, float v, int s) { float r; asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 31, %3;" : "=f"(r) : "f"(v), "r"(s), "r"(m)); return r; }
template <class T> D_ T min(T a, T b) { return a < b ? a : b; }
template <class T> D_ T max(T a, T b) { return a > b ? a : b; }
D_ unsigned __funnelshift_rc(unsigned lo, unsigned hi, unsigned s) { unsigned r; asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(lo), "r"(hi), "r"(s)); return r; }
#undef D_
