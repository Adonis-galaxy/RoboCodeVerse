"""``python -m codeverse3d.sim._coacd_child IN.npz OUT.npz`` — CoACD on one piece, in its own process.

A module entry point rather than ``multiprocessing`` spawn: spawn re-imports the caller's
``__main__``, which fails for a caller run from stdin or ``-c`` (seen 2026-10-02), and CoACD can
abort its process outright (a C++ assertion), so it never runs in the caller's."""

from __future__ import annotations

import sys

import numpy as np

from codeverse3d.sim import params as P


def main(src: str, dst: str) -> None:
    import coacd

    z = np.load(src)
    coacd.set_log_level("error")
    parts = coacd.run_coacd(coacd.Mesh(z["v"], z["f"]), threshold=P.COACD_THRESHOLD,
                            max_convex_hull=P.COACD_MAX_HULLS, preprocess_mode="auto", seed=0)
    arrays: dict[str, np.ndarray] = {"n": np.array(len(parts))}
    for i, (v, f) in enumerate(parts):
        arrays[f"v{i}"], arrays[f"f{i}"] = np.asarray(v), np.asarray(f)
    np.savez(dst, **arrays)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
