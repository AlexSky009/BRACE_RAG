import ctypes as ct
import sys
from pathlib import Path
import numpy as np

_root = Path(__file__).resolve().parent
_candidates = (
    [_root / "libexact.dylib", _root / "libexact.so", _root / "exact.dylib"]
    if sys.platform == "darwin"
    else [_root / "libexact.so", _root / "libexact.dylib", _root / "libexact.dll"]
)
_lib_path = next((p for p in _candidates if p.exists()), _candidates[0])
lib = ct.CDLL(str(_lib_path)).exhaustive
lib.restype = ct.c_double
lib.argtypes = [ct.c_int] * 3 + [ct.c_void_p] * 7 + [ct.c_double] * 4 + [ct.c_void_p]


def brute(u, r, b, c, mat):
    sim, pen, ix, w = mat
    n = len(r)
    assert 0 < n <= 20 and len(ix) == n and c.deduplicate_cluster_headers
    arr = [
        np.array([getattr(t, k) for t in u], dtype=np.int32)
        for k in ("doc_idx", "body_token_count", "header_token_count")
    ]
    assert max(arr[0]) < 64 and min(arr[0]) >= 0 and min(arr[1]) >= 1
    arr += [np.ascontiguousarray(a, dtype=np.float64) for a in (r, sim[ix], pen, w)]
    out = np.zeros(2, dtype=np.uint64)
    z = lib(
        n,
        b,
        c.max_units,
        *[a.ctypes.data for a in arr],
        c.gamma_cov,
        c.lambda_red,
        c.doc_sat_threshold,
        c.doc_sat_exponent,
        out.ctypes.data,
    )
    return z, [i for i in range(n) if int(out[0]) >> i & 1], int(out[1])
