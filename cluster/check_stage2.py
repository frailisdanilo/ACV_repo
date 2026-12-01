"""Check Stage-2 implementations on captured LLaVA data, on the CPU (login node is fine).

Uses the files written by cluster/llava_capture.py: the authors' exact pivots, similarity and
spatial matrices, and the authors' own kept sets for B=1 and B=16.

For each implementation from cluster/pruner_core.py and each batch size it reports
  - identical kept sets vs a reference: the authors' result at the same B (default), or another
    implementation run on the same inputs (--against <impl>)
  - Jaccard overlap with the authors' B=1 set (how close to sequential selection)
  - CPU time per image (best of --repeat runs, median over images)

Run from the repo root:
    python cluster/check_stage2.py runs/llava_capture/<jobid>                         # paper, captured B
    python cluster/check_stage2.py runs/llava_capture/<jobid> --impl dual1d,dual1d_fast --B 1,16
    python cluster/check_stage2.py runs/llava_capture/<jobid> --impl bxb --B 1          # must equal authors' B=1
    python cluster/check_stage2.py runs/llava_capture/<jobid> --impl bxb_fast --against bxb --B 1,16,32
    python cluster/check_stage2.py runs/llava_capture/<jobid> --impl paper,bxb,bxb_fast --B 16,32   # Jaccard to B=1

Expected: dual1d and dual1d_fast identical to the authors at every captured B; bxb and bxb_fast
identical to the authors at B=1; bxb_fast identical to bxb (--against bxb) at every B.
"""
import argparse
import glob
import os
import statistics
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pruner_core import IMPLEMENTATIONS as CPU_IMPLEMENTATIONS  # noqa: E402
from pruner_gpu import GPU_IMPLEMENTATIONS, numpy_api  # noqa: E402

# torch versions (bxb_gpu, dual1d_gpu) take the same NumPy inputs here; they run on the GPU if there
# is one, else on the CPU (same decisions either way, so the login node can check them too)
IMPLEMENTATIONS = dict(CPU_IMPLEMENTATIONS, **{k: numpy_api(v) for k, v in GPU_IMPLEMENTATIONS.items()})


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("capture_dir")
    ap.add_argument("--impl", default="paper", help=f"comma-separated, from {list(IMPLEMENTATIONS)}")
    ap.add_argument("--B", default=None, help="batch sizes (default: those captured, e.g. 1,16); any B is allowed")
    ap.add_argument("--against", default="authors", help="'authors' (captured result at the same B) or an implementation name")
    ap.add_argument("--repeat", type=int, default=3, help="timing repeats per image (best is kept)")
    args = ap.parse_args()

    impls = [s.strip() for s in args.impl.split(",") if s.strip()]
    for name in impls + ([] if args.against == "authors" else [args.against]):
        if name not in IMPLEMENTATIONS:
            raise SystemExit(f"unknown implementation '{name}'; available: {list(IMPLEMENTATIONS)}")

    common = torch.load(os.path.join(args.capture_dir, "common.pt"))
    files = sorted(glob.glob(os.path.join(args.capture_dir, "img_*.pt")))
    if not files:
        raise SystemExit(f"no img_*.pt files in {args.capture_dir}")
    spatial = common["spatial"].numpy().astype(np.float32)
    batches = [int(b) for b in args.B.split(",")] if args.B else list(common["batches"])
    kw = dict(tau0=common["threshold"], nf=common["norm_factor"], lam=common["lam"])
    R = common["R"]
    data = [torch.load(f) for f in files]
    print(f"{len(files)} images | N={common['N']} R={R} tau0={common['threshold']} | impls={impls} "
          f"| B={batches} | reference: {args.against}")

    for name in impls:
        impl = IMPLEMENTATIONS[name]
        for B in batches:
            n_ref, n_same, jac_b1, times, sizes, mism = 0, 0, [], [], set(), []
            for f, d in zip(files, data):
                sim, piv = d["sim"].numpy(), d["pivots"].tolist()
                ts = []
                for _ in range(args.repeat):
                    t = time.perf_counter()
                    kept = impl(sim, spatial, piv, R, B=B, **kw)
                    ts.append(1000 * (time.perf_counter() - t))
                times.append(min(ts))
                sizes.add(len(kept))
                assert len(kept) == len(set(kept)), f"{name} returned duplicate tokens"

                if args.against == "authors":
                    ref = d["refs"][B]["kept"].tolist() if B in d["refs"] else None
                else:
                    ref = IMPLEMENTATIONS[args.against](sim, spatial, piv, R, B=B, **kw)
                if ref is not None:
                    n_ref += 1
                    if set(kept) == set(ref):
                        n_same += 1
                    else:
                        mism.append((os.path.basename(f), len(set(kept) - set(ref)), len(set(ref) - set(kept))))
                if 1 in d["refs"]:
                    jac_b1.append(jaccard(kept, d["refs"][1]["kept"].tolist()))

            same = f"identical to {args.against}: {n_same}/{n_ref}" if n_ref else f"(no {args.against} result at B={B})"
            jb1 = f"Jaccard to authors' B=1: {statistics.mean(jac_b1):.3f} (min {min(jac_b1):.3f})" if jac_b1 else ""
            print(f"\n[{name:12s} B={B:3d}] {same} | {jb1}")
            print(f"    CPU time median {statistics.median(times):6.2f} ms (max {max(times):6.2f}) | kept sizes {sorted(sizes)}")
            for fn, extra, missing in mism[:5]:
                print(f"    mismatch {fn}: {extra} tokens only in {name}, {missing} only in {args.against}")

    if all(1 in d["refs"] and 16 in d["refs"] for d in data):
        jj = [jaccard(d["refs"][1]["kept"].tolist(), d["refs"][16]["kept"].tolist()) for d in data]
        print(f"\nfor comparison: authors' B=16 vs authors' B=1, mean Jaccard {statistics.mean(jj):.3f} (min {min(jj):.3f})")


if __name__ == "__main__":
    main()
