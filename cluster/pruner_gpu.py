"""Stage 2 of VLM-Pruner with Dual-1D (+ BxB), in PyTorch, with all data kept on the GPU.

Same decisions as pruner_core.dual1d_stage2 / bxb_stage2 (normal batch-by-batch walk, no skip-ahead),
same float32 operation order, so the kept tokens must be identical (check: cluster/check_stage2.py
--impl bxb_gpu --against bxb). Purpose: Dual-1D + BxB without depending on the CPU.

Differences from the CPU version are only in HOW the work is done, not in WHAT is decided:
  - the similarity and spatial matrices stay on the GPU; no copy to the CPU
  - the loop itself is Python (as in the authors' code): each batch costs a few small GPU kernels and
    one sync to read whether anyone passed (the CPU only waits; it does no math)
  - BxB re-check inside a batch: passers are still visited best-first and each is re-scored against
    S + the passers already admitted in this batch. Instead of one GPU round-trip per passer, the
    scores of ALL passers are updated at once after each admission and the next admitted passer is
    the first one (in best-first order) that still passes. Scores only change when someone is
    admitted, so this visits exactly the same decisions as the one-by-one loop.

Inputs: sim [N, N] (fp16 or float32), spatial [N, N] float32, both on the same device; pivots (list or
tensor); other arguments as pruner_core. Output: list of kept token indices in selection order.
"""
import numpy as np
import torch


def _stage2_torch(sim, spatial, pivots, R, tau0, B, nf, lam, bxb):
    dev = sim.device
    sim = sim.float()                                   # fp16 -> float32 is exact, as in pruner_core._prep
    spatial = spatial.float()
    selected = [int(p) for p in (pivots.tolist() if torch.is_tensor(pivots) else pivots)]
    N = sim.shape[0]
    piv = torch.tensor(selected, device=dev, dtype=torch.long)
    max_sim = sim[:, piv].max(dim=1).values             # [N]
    min_dist = spatial[:, piv].min(dim=1).values        # [N]
    is_sel = torch.zeros(N, dtype=torch.bool, device=dev)
    is_sel[piv] = True
    nf32 = float(np.float32(nf))                        # float32-representable python floats:
    lam32 = float(np.float32(lam))                      # torch casts them to float32 exactly

    def tscore(ms, md):                                 # same operation order as pruner_core._tscore
        return ms * (1.0 + lam32 * (md * nf32))

    def accept(ids):
        nonlocal max_sim, min_dist
        selected.extend(ids)
        t = torch.tensor(ids, device=dev, dtype=torch.long)
        is_sel[t] = True
        max_sim = torch.maximum(max_sim, sim[:, t].max(dim=1).values)
        min_dist = torch.minimum(min_dist, spatial[:, t].min(dim=1).values)

    def admit(batch, bsc, thr):
        room = R - len(selected)
        passers = torch.nonzero(bsc < thr).flatten()    # sync: how many passed
        n = passers.numel()
        if not bxb:
            if len(selected) + n > R:                   # authors' overflow rule
                top = torch.sort(-(1.0 - bsc), stable=True).indices[:room]
                return batch[top].tolist()
            return batch[passers].tolist()
        if n == 0 or room <= 0:
            return []
        passers = passers[torch.sort(bsc[passers], stable=True).indices]   # best-first, ties in pass order
        cands = batch[passers]
        if n == 1:
            return cands.tolist()
        s_sub = sim[cands][:, cands]                    # [i, j] = sim[candidate i, admitted j]
        d_sub = spatial[cands][:, cands]
        cur_m = max_sim[cands]
        cur_d = min_dist[cands]
        acc, pos = [], 0
        while pos < n and len(acc) < room:
            ok = (tscore(cur_m[pos:], cur_d[pos:]) < thr).long()
            any_ok, first = torch.stack([ok.max(), ok.argmax()]).tolist()   # one sync; argmax = first max
            if not any_ok:
                break
            j = pos + first
            acc.append(j)
            cur_m = torch.maximum(cur_m, s_sub[:, j])
            cur_d = torch.minimum(cur_d, d_sub[:, j])
            pos = j + 1
        return cands[acc].tolist()

    threshold, pre_num = tau0 - 0.1, 0
    while len(selected) < R:
        if pre_num == len(selected):
            break
        pre_num = len(selected)
        threshold = threshold + 0.1
        thr = float(np.float32(threshold))
        candidates = torch.nonzero(~is_sel).flatten()
        if candidates.numel() == 0:
            break
        nondup = 1.0 - tscore(max_sim[candidates], min_dist[candidates])
        order = candidates[torch.sort(-nondup, stable=True).indices]
        for i in range(0, order.numel(), B):
            if i == B and pre_num == len(selected):
                break
            batch = order[i:i + B]
            ids = admit(batch, tscore(max_sim[batch], min_dist[batch]), thr)
            if ids:
                accept(ids)
                if len(selected) >= R:
                    break
    return selected


def dual1d_gpu_stage2(sim, spatial, pivots, R, tau0=0.8, B=16, nf=1.0 / (24 * 2 ** 0.5), lam=0.5):
    return _stage2_torch(sim, spatial, pivots, R, tau0, B, nf, lam, bxb=False)


def bxb_gpu_stage2(sim, spatial, pivots, R, tau0=0.8, B=16, nf=1.0 / (24 * 2 ** 0.5), lam=0.5):
    return _stage2_torch(sim, spatial, pivots, R, tau0, B, nf, lam, bxb=True)


GPU_IMPLEMENTATIONS = {"dual1d_gpu": dual1d_gpu_stage2, "bxb_gpu": bxb_gpu_stage2}


def numpy_api(fn, device=None):
    """Wrap a torch implementation so it takes NumPy inputs (for check_stage2.py).
    Uses the GPU if there is one, else the CPU (the decisions do not depend on the device)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    def run(sim, spatial, pivots, R, **kw):
        return fn(torch.from_numpy(np.ascontiguousarray(sim)).to(device),
                  torch.from_numpy(np.ascontiguousarray(spatial)).to(device), pivots, R, **kw)
    run.device = device
    return run
