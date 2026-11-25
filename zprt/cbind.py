"""ctypes binding to the C core (c/zprt.c), used to cross-check C against Python and to
time the C code on a PC or Raspberry Pi.  Needs a C compiler (cc/gcc/clang)."""
import ctypes, os, platform, subprocess, sys
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EST = {"zero": 0, "zir": 1, "lpc": 2, "neural": 3}


def build(double=False, model_header=None, cc=None, extra_flags=(), lpc_double=False, force=False):
    """Compile c/zprt.c into a shared library; returns its path.
    double: audio path in double (verification). lpc_double: float audio, double LPC."""
    cc = cc or os.environ.get("CC", "cc")
    bdir = os.path.join(ROOT, "c", "build")
    os.makedirs(bdir, exist_ok=True)
    mname = os.path.splitext(os.path.basename(model_header))[0] if model_header else ""
    tag = ("f64" if double else ("f32l64" if lpc_double else "f32")) + (f"_{mname}" if model_header else "")
    # OS and CPU in the name: a library copied from another machine is never picked up
    lib = os.path.join(bdir, f"libzprt_{tag}_{sys.platform}_{platform.machine()}.so")
    srcs = [os.path.join(ROOT, "c", "zprt.c")]
    flags = ["-O2", "-fPIC", "-shared", "-std=c99", "-Wall", "-Wextra", "-I", os.path.join(ROOT, "c")]
    if double:
        flags.append("-DZP_USE_DOUBLE")
    elif lpc_double:
        flags.append("-DZP_LPC_DOUBLE")
    if model_header:
        glue = os.path.join(bdir, f"model_glue_{mname}.c")
        text = (f'#include "{os.path.abspath(model_header)}"\n'
                "const zp_nn_t *zp_builtin_nn(void) { return &zp_nn_model; }\n")
        # rewrite only when it changes: a new mtime would trigger a rebuild of a library
        # that may already be loaded in this process (crash when a second instance is made)
        old = open(glue).read() if os.path.exists(glue) else None
        if old != text:
            with open(glue, "w") as f:
                f.write(text)
        srcs.append(glue)
    newest = max(os.path.getmtime(p) for p in srcs + [os.path.join(ROOT, "c", "zprt.h")] +
                 ([model_header] if model_header else []))
    if force or not os.path.exists(lib) or os.path.getmtime(lib) < newest:
        subprocess.run([cc, *flags, *extra_flags, *srcs, "-o", lib, "-lm"], check=True)
    return lib


class CZeroPhase:
    """Same interface as zprt.ZeroPhaseEQ.run(), running the C implementation."""

    def __init__(self, sos, est="zir", hop=64, lookahead=64, crossfade=True, double=False,
                 lpc=None, model_header=None, lpc_double=False, reference=False):
        self.ft = ctypes.c_double if double else ctypes.c_float
        self.np_ft = np.float64 if double else np.float32
        try:
            self.lib = ctypes.CDLL(build(double, model_header, lpc_double=lpc_double))
        except OSError:                  # unloadable (e.g. built elsewhere): rebuild once
            self.lib = ctypes.CDLL(build(double, model_header, lpc_double=lpc_double, force=True))
        self.lib.zp_sizeof.restype = ctypes.c_uint
        self.mem = ctypes.create_string_buffer(self.lib.zp_sizeof())
        self.zp = ctypes.cast(self.mem, ctypes.c_void_p)
        self.D, self.L = int(hop), int(lookahead)
        if self.lib.zp_init(self.zp, self.D, self.L, int(crossfade)) != 0:   # True -> 1 -> default
            raise ValueError("hop/lookahead exceed the compile-time limits of the C core")
        sos = np.atleast_2d(np.asarray(sos, float))
        s5 = np.ascontiguousarray(sos[:, [0, 1, 2, 4, 5]], dtype=self.np_ft)
        if model_header:
            self.lib.zp_builtin_nn.restype = ctypes.c_void_p
            if self.lib.zp_attach_nn(self.zp, ctypes.c_void_p(self.lib.zp_builtin_nn())) != 0:
                raise ValueError("model does not fit the compile-time limits of the C core")
        if self.lib.zp_set_sos(self.zp, s5.ctypes.data_as(ctypes.c_void_p), len(s5)) != 0:
            raise ValueError("too many sections")
        if lpc:
            rc = self.lib.zp_config_lpc(self.zp, int(lpc.get("order", 32)), int(lpc.get("window", 2048)),
                                        int(lpc.get("horizon", 1024)), int(lpc.get("update_every", 1)),
                                        0 if lpc.get("method", "burg") == "burg" else 1)
            if rc != 0:
                raise ValueError("bad LPC configuration")
        self.lib.zp_set_estimator(self.zp, EST[est])
        self.lib.zp_set_reference(self.zp, 1 if reference else 0)
        self.latency = self.L

    def process(self, x):
        x = np.ascontiguousarray(x, dtype=self.np_ft)
        assert len(x) % self.D == 0
        y = np.empty_like(x)
        for i in range(0, len(x), self.D):
            self.lib.zp_process_hop(self.zp, x[i:i + self.D].ctypes.data_as(ctypes.c_void_p),
                                    y[i:i + self.D].ctypes.data_as(ctypes.c_void_p))
        return y.astype(float)

    def run(self, x):
        x = np.asarray(x, float)
        N = len(x)
        pad = self.latency + (-(N + self.latency)) % self.D
        self.lib.zp_reset(self.zp)
        y = self.process(np.concatenate([x, np.zeros(pad)]))
        return y[self.latency:self.latency + N]

    def run_stereo(self, other, xl, xr):
        """Both channels through zp_process_hop_stereo (other: a second CZeroPhase with the
        same settings). Returns (yl, yr), latency removed."""
        xl, xr = np.asarray(xl, float), np.asarray(xr, float)
        N = len(xl)
        pad = self.latency + (-(N + self.latency)) % self.D
        self.lib.zp_reset(self.zp)
        other.lib.zp_reset(other.zp)
        a = np.ascontiguousarray(np.concatenate([xl, np.zeros(pad)]), dtype=self.np_ft)
        b = np.ascontiguousarray(np.concatenate([xr, np.zeros(pad)]), dtype=self.np_ft)
        ya, yb = np.empty_like(a), np.empty_like(b)
        for i in range(0, len(a), self.D):
            self.lib.zp_process_hop_stereo(self.zp, other.zp,
                                           a[i:i + self.D].ctypes.data_as(ctypes.c_void_p),
                                           b[i:i + self.D].ctypes.data_as(ctypes.c_void_p),
                                           ya[i:i + self.D].ctypes.data_as(ctypes.c_void_p),
                                           yb[i:i + self.D].ctypes.data_as(ctypes.c_void_p))
        s = slice(self.latency, self.latency + N)
        return ya[s].astype(float), yb[s].astype(float)
