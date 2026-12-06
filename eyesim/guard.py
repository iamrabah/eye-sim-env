"""Running a model under guard: the runner's default way to call model(inputs).

What it does:
1. the inputs are saved and hashed before the model is called; the model gets read-only arrays (writing to one raises);
2. the model runs in its own Python process (isolated mode), so it cannot reach the runner, its checks or its modules;
3. in that process, once the model's source has been read, an audit hook refuses opening files, listing folders,
   starting processes, network connections and importing modules not already loaded (numpy and the standard modules a
   numpy-only model needs are loaded first);
4. the answer is checked by the runner: the output contract's shape, finite values, a range with lo below hi;
5. every input key the model reads is recorded and returned beside the answer, with a tier: "eye" (only the cones, the
   eye's path and the viewing geometry), "colorimetric" (any *_xyz or *_lms, or the colour matching functions) or
   "oracle" (any spectrum: *_radiance, scene_*, cone_radiance, wavelengths with a spectral key).
This is a guard rail for honest models and careless mistakes, not a wall against a determined author.
"""
import hashlib
import json
import os
import subprocess
import sys

import numpy as np

CHILD = r'''
import sys
import math, cmath, itertools, functools, collections, operator, warnings
import numpy as np
import numpy.linalg, numpy.fft, numpy.random, numpy.polynomial, numpy.lib.stride_tricks
inp_path, model_path, out_path = sys.argv[1:4]
import importlib
for _name in [n for n in sys.argv[4].split(",") if n]:
    importlib.import_module(_name)          # packages the run allows, loaded before the guard goes on
d = np.load(inp_path)
inputs = {}
for key in d.files:
    a = np.array(d[key])
    a.setflags(write=False)
    if "." in key:
        h, t = key.split(".", 1)
        inputs.setdefault(h, {})[t] = a
    else:
        inputs[key] = a
d.close()
for k, v in list(inputs.items()):
    if isinstance(v, np.ndarray) and v.ndim == 0 and v.dtype.kind in "fiu":
        inputs[k] = float(v) if v.dtype.kind == "f" else int(v)
with open(model_path, encoding="utf-8") as f:
    src = f.read()
READ = []
class Logged(dict):
    def _log(self, k):
        if k not in READ:
            READ.append(k)
    def __getitem__(self, k):
        self._log(k)
        return dict.__getitem__(self, k)
    def get(self, k, default=None):
        self._log(k)
        return dict.get(self, k, default)
    def items(self):
        for k in dict.keys(self):
            self._log(k)
        return dict.items(self)
    def values(self):
        for k in dict.keys(self):
            self._log(k)
        return dict.values(self)
    def copy(self):
        for k in dict.keys(self):
            self._log(k)
        return dict(dict.items(self))
state = {"done": False}
BLOCK = {"os.listdir", "os.scandir", "os.system", "os.startfile", "os.exec", "os.spawn", "os.posix_spawn",
         "subprocess.Popen", "socket.connect", "socket.bind", "os.remove", "os.rename", "os.mkdir", "os.rmdir",
         "shutil.rmtree", "shutil.copyfile", "ctypes.dlopen", "os.chdir"}
def hook(event, args):
    if state["done"]:
        return
    if event == "open":
        raise PermissionError("the model may not open files: %r" % (args[0],))
    if event in BLOCK:
        raise PermissionError("the model may not call %s" % event)
    if event == "import" and args[0] not in sys.modules:
        raise ImportError("the model may not import %s" % args[0])
sys.addaudithook(hook)
ns = {"__name__": "model_under_test"}
err = ""
out = {}
try:
    exec(compile(src, model_path, "exec"), ns)
    out = ns["model"](Logged(inputs))
except BaseException as e:
    out = {}
    err = "%s: %s" % (type(e).__name__, e)
state["done"] = True
save = {}
if isinstance(out, dict):
    for k, v in out.items():
        try:
            save["out." + str(k)] = np.asarray(v)
        except Exception:
            err = err or "output %r could not be read as an array" % (k,)
else:
    err = err or "the model must return a dict"
np.savez(out_path, **save, __read=np.array(READ, dtype=str), __error=np.array(err))
'''

EYE_KEYS = {"viewer", "screen", "time_s", "drift_deg", "eye_path_deg", "frame_dt_s", "pixel_deg", "image_origin_deg"}


def tier_of(keys):
    """The tier of a set of input keys read: oracle (any spectrum), colorimetric (any XYZ or LMS image, or the colour
    matching functions), eye (only the cones, the eye's path and the geometry), none."""
    tiers = set()
    for k in keys:
        if k.endswith("_radiance") or k.startswith("scene_") or k == "cone_fundamentals":
            tiers.add("oracle")
        elif k.endswith("_xyz") or k.endswith("_lms") or k == "cmf_xyz":
            tiers.add("colorimetric")
        elif k.startswith("cone_") or k in EYE_KEYS:
            tiers.add("eye")
        elif k == "wavelengths_nm":
            continue
        else:
            tiers.add("other")
    for t in ("oracle", "colorimetric", "eye", "other"):
        if t in tiers:
            return t
    return "none"


def run_model(model_path, inputs_npz, work_dir, timeout_s=900, allow_imports=()):
    """Run model(inputs) from model_path on the inputs saved at inputs_npz, in its own process. allow_imports names
    packages to load before the guard goes on (a model that needs one besides numpy, as the CAM16 adapter needs colour).
    Returns a dict: out (the model's answer, arrays), read (input keys it read), tier, error (empty when none),
    inputs_sha256, inputs_unchanged and allowed_imports."""
    with open(inputs_npz, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    os.makedirs(work_dir, exist_ok=True)
    outp = os.path.join(work_dir, "_model_answer.npz")
    if os.path.exists(outp):
        os.remove(outp)
    p = subprocess.run([sys.executable, "-I", "-B", "-c", CHILD, os.path.abspath(inputs_npz), os.path.abspath(model_path),
                        os.path.abspath(outp), ",".join(allow_imports)], capture_output=True, text=True,
                       timeout=timeout_s)
    with open(inputs_npz, "rb") as f:
        unchanged = hashlib.sha256(f.read()).hexdigest() == sha
    if not os.path.exists(outp):
        tail = (p.stderr or "").strip().splitlines()[-1:] or ["no answer"]
        return {"out": {}, "read": [], "tier": "none", "error": "the model's process gave no answer: %s" % tail[0],
                "inputs_sha256": sha, "inputs_unchanged": unchanged, "allowed_imports": list(allow_imports)}
    with np.load(outp) as z:
        o = {k: np.array(z[k]) for k in z.files}
    os.remove(outp)
    read = [str(k) for k in o.pop("__read")]
    err = str(o.pop("__error"))
    out = {k[4:]: v for k, v in o.items() if k.startswith("out.")}
    return {"out": out, "read": read, "tier": tier_of(read), "error": err, "inputs_sha256": sha,
            "inputs_unchanged": unchanged, "allowed_imports": list(allow_imports)}


def check_answer(res, inputs, check_output):
    """The runner's own checks on a guarded answer: no error, inputs unchanged, the output contract (check_output),
    finite values and a range with lo below hi. Returns (lightness, grid, range); raises ValueError with the reason."""
    if res["error"]:
        raise ValueError("refused: %s" % res["error"])
    if not res["inputs_unchanged"]:
        raise ValueError("refused: the saved inputs changed during the run")
    L, grid = check_output(res["out"], inputs)
    if not np.all(np.isfinite(L)):
        raise ValueError("refused: 'lightness' holds %d values that are not finite" % int(np.sum(~np.isfinite(L))))
    rg = tuple(float(v) for v in np.asarray(res["out"].get("range", (0.0, 100.0)), dtype=float).ravel()[:2])
    if not (len(rg) == 2 and np.all(np.isfinite(rg)) and rg[0] < rg[1]):
        raise ValueError("refused: 'range' must be (lo, hi) with lo below hi, got %s" % (rg,))
    return L, grid, rg


def write_record(path, model_path, res, accepted, reason=""):
    """A small record of the run beside its outputs: the model file's hash, the inputs' hash, keys read, tier, verdict."""
    with open(model_path, "rb") as f:
        msha = hashlib.sha256(f.read()).hexdigest()
    rec = {"model_sha256": msha, "inputs_sha256": res["inputs_sha256"], "inputs_unchanged": res["inputs_unchanged"],
           "keys_read": res["read"], "tier": res["tier"], "allowed_imports": res.get("allowed_imports", []),
           "accepted": bool(accepted), "reason": reason or res["error"]}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1)
    return rec
