"""CUDA kernels from source for a PyTorch program: NVRTC compiles a file for the card at hand, the driver launches its kernels on
PyTorch's current stream. Unlike torch.cuda._compile_kernel this one sets the shared memory of a kernel (up to 64 KB on Turing) and
how a multiprocessor's 96 KB are split between shared memory and first level cache.

    mod = Module(open("board.h").read(), defines={"NB": 96})
    fwd = mod.kernel("forward", shared=60000)
    fwd(table, rows, 128, 0.5, grid=40, block=1024)

An argument is a CUDA tensor (its address), an int (int32), a float (fp32) or a ctypes value."""
import ctypes
import glob
import os
import time

import torch

_c = ctypes
_LIB = {}
CARVEOUT = {None: None, "cache": 0, "shared": 100}   # CUshared_carveout, percent of the largest shared memory


def _nvrtc():
    if "rtc" not in _LIB:
        root = os.path.dirname(os.path.dirname(torch.__file__))
        names = ["libnvrtc.so.%d" % k for k in (13, 12)] + ["libnvrtc.so"]
        names += sorted(glob.glob(os.path.join(root, "nvidia", "*", "lib", "libnvrtc.so.*")) + glob.glob(os.path.join(root, "torch", "lib", "libnvrtc*")) + glob.glob("/usr/local/cuda*/lib64/libnvrtc.so*"))
        for n in names:
            if "builtins" in n:
                continue
            try:
                _LIB["rtc"] = _c.CDLL(n, mode=_c.RTLD_GLOBAL)
                break
            except OSError:
                continue
        else:
            raise SystemExit("FAIL: no NVRTC library beside PyTorch")
    return _LIB["rtc"]


def _cuda():
    if "cuda" not in _LIB:
        _LIB["cuda"] = _c.CDLL("libcuda.so.1")
        torch.zeros(1, device="cuda")   # PyTorch's context is the thread's current one from here on
    return _LIB["cuda"]


def _ok(rc, what):
    if rc:
        p = _c.c_char_p()
        _cuda().cuGetErrorName(rc, _c.byref(p))
        raise RuntimeError(f"{what}: {p.value.decode() if p.value else rc}")


class Module:
    def __init__(self, source, defines=None, name="kernels.h", options=()):
        rtc, cu = _nvrtc(), _cuda()
        t0 = time.time()
        src = "".join(f"#define {k} {v}\n" for k, v in (defines or {}).items()) + '#line 1 "%s"\n' % name + source
        major, minor = torch.cuda.get_device_capability()
        opts = [f"-arch=sm_{major}{minor}", "-std=c++17", "-use_fast_math", *options]
        prog = _c.c_void_p()
        if rtc.nvrtcCreateProgram(_c.byref(prog), src.encode(), name.encode(), 0, None, None):
            raise RuntimeError("nvrtcCreateProgram")
        arr = (_c.c_char_p * len(opts))(*[o.encode() for o in opts])
        rc = rtc.nvrtcCompileProgram(prog, len(opts), arr)
        n = _c.c_size_t()
        rtc.nvrtcGetProgramLogSize(prog, _c.byref(n))
        log = _c.create_string_buffer(max(1, n.value))
        rtc.nvrtcGetProgramLog(prog, log)
        text = log.value.decode(errors="replace").strip()
        if rc:
            raise SystemExit(f"FAIL: NVRTC on {name}:\n{text[-6000:]}")
        if text:
            print(text[-3000:], flush=True)
        # with an architecture named by -arch=sm_NN NVRTC gives machine code, so what is loaded is what was compiled for this card
        for size, get in ((rtc.nvrtcGetCUBINSize, rtc.nvrtcGetCUBIN), (rtc.nvrtcGetPTXSize, rtc.nvrtcGetPTX)):
            if size(prog, _c.byref(n)) == 0 and n.value > 1:
                self.image = _c.create_string_buffer(n.value)
                if get(prog, self.image) == 0:
                    break
        else:
            raise RuntimeError("NVRTC gave no code")
        rtc.nvrtcDestroyProgram(_c.byref(prog))
        self.mod = _c.c_void_p()
        _ok(cu.cuModuleLoadData(_c.byref(self.mod), self.image), "cuModuleLoadData")
        self.name, self.seconds = name, time.time() - t0

    def kernel(self, name, shared=0, carveout=None):
        return Kernel(self, name, shared, carveout)


class Kernel:
    """shared: bytes of dynamic shared memory (0: what the file declares). carveout: "shared" for 64 KB of shared memory and 32 of cache, "cache" for the reverse."""

    def __init__(self, module, name, shared=0, carveout=None):
        cu = _cuda()
        self.module, self.name, self.shared = module, name, int(shared)
        self.f = _c.c_void_p()
        _ok(cu.cuModuleGetFunction(_c.byref(self.f), module.mod, name.encode()), f"no kernel {name} in {module.name}")
        if shared > 48 * 1024:
            _ok(cu.cuFuncSetAttribute(self.f, 8, int(shared)), "MAX_DYNAMIC_SHARED_SIZE_BYTES")
        if CARVEOUT[carveout] is not None:
            _ok(cu.cuFuncSetAttribute(self.f, 9, CARVEOUT[carveout]), "PREFERRED_SHARED_MEMORY_CARVEOUT")

    def attribute(self, k):
        v = _c.c_int()
        _ok(_cuda().cuFuncGetAttribute(_c.byref(v), k, self.f), "cuFuncGetAttribute")
        return v.value

    def __str__(self):
        return f"{self.name}: {self.attribute(4)} registers a thread, {self.attribute(1) + self.shared:,} bytes of shared memory, {self.attribute(3)} spilled, at most {self.attribute(0)} threads a block"

    def __call__(self, *args, grid, block):
        vals = []
        for a in args:
            if isinstance(a, torch.Tensor):
                assert a.is_cuda and a.is_contiguous(), f"{self.name}: an argument is no contiguous CUDA tensor"
                vals.append(_c.c_void_p(a.data_ptr()))
            elif isinstance(a, bool) or isinstance(a, int):
                vals.append(_c.c_int(a))
            elif isinstance(a, float):
                vals.append(_c.c_float(a))
            else:
                vals.append(a)
        ptr = (_c.c_void_p * max(1, len(vals)))(*[_c.cast(_c.pointer(v), _c.c_void_p) for v in vals])
        g = tuple(grid) if isinstance(grid, (tuple, list)) else (int(grid),)
        b = tuple(block) if isinstance(block, (tuple, list)) else (int(block),)
        g, b = (g + (1, 1))[:3], (b + (1, 1))[:3]
        if min(g) <= 0:
            return
        stream = _c.c_void_p(torch.cuda.current_stream().cuda_stream)
        _ok(_cuda().cuLaunchKernel(self.f, *[_c.c_uint(x) for x in g], *[_c.c_uint(x) for x in b], _c.c_uint(self.shared), stream, ptr, None), f"launch of {self.name}")


class Timer:
    """Milliseconds of the card by name: with t("name"): ... Two events a use, read by report(), so the program does not wait."""

    def __init__(self):
        self.ev, self.sum, self.n = [], {}, {}
        self.on = True

    def __call__(self, name):
        self.name = name
        return self

    def __enter__(self):
        self.stack = getattr(self, "stack", [])
        a = torch.cuda.Event(enable_timing=True) if self.on else None
        if a is not None:
            a.record()
        self.stack.append((self.name, a))

    def __exit__(self, *x):
        name, a = self.stack.pop()
        if a is not None:
            b = torch.cuda.Event(enable_timing=True)
            b.record()
            self.ev.append((name, a, b))

    def report(self):
        torch.cuda.synchronize()
        for name, a, b in self.ev:
            self.sum[name] = self.sum.get(name, 0.0) + a.elapsed_time(b)
            self.n[name] = self.n.get(name, 0) + 1
        self.ev = []
        out = {k: self.sum[k] / self.n[k] for k in self.sum}
        self.sum, self.n = {}, {}
        return out
