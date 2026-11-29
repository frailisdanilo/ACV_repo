"""
Stage 2 token selection of VLMPruner, model independent and on CPU (NumPy)

Inputs:
  sim      [N, N] float  cosine similarity over the top-q channels 
  spatial  [N, N] float  distance between token grid positions 
  pivots   [P]    int    Stage-1 pivots 
  R        int           number of tokens to keep
  tau0, B, nf, lam       initial threshold, token batch size, 1/(grid diagonal), spatial weight (0.5)
Output: list of kept token indices (0..N-1), in the order they were selected.

paper_stage2() is a port of the author's Stage 2, so it should reproduce the exact kept set.
"""
import numpy as np


def _score(sim_rows, dist_rows, nf, lam):
    """authors' calculate_similarity: sim * (1 + lam * min_dist * nf), in float32."""
    spatial_reward = dist_rows.min(axis=1, keepdims=True) * np.float32(nf)
    return sim_rows * (np.float32(1.0) + np.float32(lam) * spatial_reward)


def paper_stage2(sim, spatial, pivots, R, tau0=0.8, B=16, nf=1.0 / (24 * 2 ** 0.5), lam=0.5):
    sim = np.asarray(sim, dtype=np.float32)
    spatial = np.asarray(spatial, dtype=np.float32)
    N = sim.shape[0]
    selected = [int(p) for p in pivots]
    threshold = tau0 - 0.1
    pre_num = 0
    while len(selected) < R:
        if pre_num == len(selected):
            break
        pre_num = len(selected)
        threshold = threshold + 0.1
        thr32 = np.float32(threshold)
        mask = np.ones(N, dtype=bool)
        mask[selected] = False
        candidates = np.arange(N)[mask]
        if len(candidates) == 0:
            break
        sel = np.array(selected)
        scores = _score(sim[np.ix_(candidates, sel)], spatial[np.ix_(candidates, sel)], nf, lam)
        nondup = np.float32(1.0) - scores.max(axis=1)
        order = np.argsort(-nondup, kind="stable")          # descending
        sorted_candidates = candidates[order]
        for i in range(0, len(order), B):
            if i == B and pre_num == len(selected):
                break
            batch = sorted_candidates[i:i + B]
            sel = np.array(selected)
            max_sims = _score(sim[np.ix_(batch, sel)], spatial[np.ix_(batch, sel)], nf, lam).max(axis=1)
            valid = batch[max_sims < thr32]
            if len(selected) + len(valid) > R:
                room = R - len(selected)
                top = np.argsort(-(np.float32(1.0) - max_sims), kind="stable")[:room]   # torch.topk
                valid = batch[top]
            if len(valid) > 0:
                selected.extend(int(v) for v in valid)
                if len(selected) >= R:
                    break
    return selected


# =====================================================================================
# Dual-1D and BxB
#
# Shared idea (Dual-1D): instead of re-slicing sim[candidates][:, S] and dist[candidates][:, S]
# for every batch, keep two vectors over all N tokens and update them when tokens are accepted:
#     max_sim[c]  = max_{j in S} sim[c, j]        (only grows)
#     min_dist[c] = min_{j in S} dist[c, j]       (only shrinks)
# The authors' score of a candidate is then  max_sim[c] * (1 + lam * min_dist[c] * nf).
# This is EXACTLY their value: their per-row spatial factor is >= 1, and multiplying by a
# positive number preserves the order of floats, so max_j(sim[c,j] * f) == max_j(sim[c,j]) * f
# bit for bit. Same float32 operation order as _score above.
#
# Variants (all keep the authors' pass / threshold / early-stop rules):
#   dual1d       plain batching, authors' overflow rule. Must equal paper_stage2 for EVERY B.
#   bxb          Dual-1D + intra-batch check: the passers of a batch are admitted best-first,
#                each re-scored against S plus the passers already admitted in this batch.
#                At B=1 it equals paper_stage2. Overflow: stop when R is reached (only passers).
#   *_fast       same decisions, but skips batches that cannot admit anything: with the trackers
#                fixed, all remaining candidates are scored in one vector operation and the walk
#                jumps to the first batch that has a passer. Trackers only change on acceptance, so
#                the skipped batches would have admitted nothing. Loop count ~ number of acceptances
#                instead of number of batches. Must equal its non-fast twin exactly.
# =====================================================================================

ONE = np.float32(1.0)


def _prep(sim, spatial, pivots, nf, lam):
    """float32 copies (rows = candidate) and initial trackers from the pivots."""
    sim = np.asarray(sim, dtype=np.float32)
    spatial = np.asarray(spatial, dtype=np.float32)
    piv = [int(p) for p in pivots]
    max_sim = sim[:, piv].max(axis=1)         # [N]  max over pivots of sim[c, pivot]
    min_dist = spatial[:, piv].min(axis=1)    # [N]
    return sim, spatial, piv, max_sim, min_dist, np.float32(nf), np.float32(lam)


def _tscore(max_sim, min_dist, nf32, lam32):
    """authors' score from the trackers, same float32 operation order as _score."""
    return max_sim * (ONE + lam32 * (min_dist * nf32))


def _bxb_admit(batch, bscore, room, thr32, sim, spatial, max_sim, min_dist, nf32, lam32):
    """Intra-batch check. batch: candidate ids in pass order; bscore: their scores vs S.
    Passers are visited best-first (lowest score; ties keep pass order); each is re-scored
    against S + the passers admitted so far in this batch. Returns admitted ids (<= room)."""
    passers = np.flatnonzero(bscore < thr32)
    if len(passers) == 0 or room <= 0:
        return []
    passers = passers[np.argsort(bscore[passers], kind="stable")]
    acc = []
    for p in passers:
        c = int(batch[p])
        if acc:
            m = max(max_sim[c], sim[c, acc].max())          # float32 values, exact max
            d = min(min_dist[c], spatial[c, acc].min())
            s = np.float32(m) * (ONE + lam32 * (np.float32(d) * nf32))
            if not s < thr32:
                continue
        acc.append(c)
        if len(acc) >= room:
            break
    return acc


def _stage2(sim, spatial, pivots, R, tau0, B, nf, lam, bxb, fast):
    sim, spatial, selected, max_sim, min_dist, nf32, lam32 = _prep(sim, spatial, pivots, nf, lam)
    N = sim.shape[0]
    is_sel = np.zeros(N, dtype=bool)
    is_sel[selected] = True

    def accept(ids):
        nonlocal max_sim, min_dist
        ids = list(ids)
        selected.extend(ids)
        is_sel[ids] = True
        max_sim = np.maximum(max_sim, sim[:, ids].max(axis=1))      # columns of the accepted tokens
        min_dist = np.minimum(min_dist, spatial[:, ids].min(axis=1))

    def admit(batch, bsc, thr32):
        """authors' plain rule, or BxB. Returns the ids to accept.
        (max_sim / min_dist are read from the enclosing function at call time: always current.)"""
        room = R - len(selected)
        if bxb:
            return _bxb_admit(batch, bsc, room, thr32, sim, spatial, max_sim, min_dist, nf32, lam32)
        valid = batch[bsc < thr32]
        if len(selected) + len(valid) > R:                                   # authors' overflow rule
            valid = batch[np.argsort(-(ONE - bsc), kind="stable")[:room]]
        return valid

    threshold, pre_num = tau0 - 0.1, 0
    while len(selected) < R:
        if pre_num == len(selected):
            break
        pre_num = len(selected)
        threshold = threshold + 0.1
        thr32 = np.float32(threshold)
        candidates = np.flatnonzero(~is_sel)
        if len(candidates) == 0:
            break
        nondup = ONE - _tscore(max_sim[candidates], min_dist[candidates], nf32, lam32)
        order = candidates[np.argsort(-nondup, kind="stable")]
        L = len(order)

        if not fast:
            for i in range(0, L, B):
                if i == B and pre_num == len(selected):
                    break
                batch = order[i:i + B]
                ids = admit(batch, _tscore(max_sim[batch], min_dist[batch], nf32, lam32), thr32)
                if len(ids):
                    accept(ids)
                    if len(selected) >= R:
                        break
        else:
            pos = 0                                                           # always a batch start
            while pos < L:
                rest = order[pos:]
                passing = _tscore(max_sim[rest], min_dist[rest], nf32, lam32) < thr32
                if not passing.any():
                    break                                                     # no batch left can admit
                start = (pos + int(np.argmax(passing))) // B * B              # batch holding the first passer
                if pos == 0 and start >= B:
                    # batch 0 admits nothing -> the authors' `i == B and nothing accepted` check ends the pass
                    # (every processed batch admits >= 1 token, so this can only happen before the first one)
                    break
                batch = order[start:start + B]
                ids = admit(batch, _tscore(max_sim[batch], min_dist[batch], nf32, lam32), thr32)
                if len(ids):
                    accept(ids)
                    if len(selected) >= R:
                        break
                pos = start + B
    return selected


def dual1d_stage2(sim, spatial, pivots, R, tau0=0.8, B=16, nf=1.0 / (24 * 2 ** 0.5), lam=0.5):
    return _stage2(sim, spatial, pivots, R, tau0, B, nf, lam, bxb=False, fast=False)


def bxb_stage2(sim, spatial, pivots, R, tau0=0.8, B=16, nf=1.0 / (24 * 2 ** 0.5), lam=0.5):
    return _stage2(sim, spatial, pivots, R, tau0, B, nf, lam, bxb=True, fast=False)


def dual1d_fast_stage2(sim, spatial, pivots, R, tau0=0.8, B=16, nf=1.0 / (24 * 2 ** 0.5), lam=0.5):
    return _stage2(sim, spatial, pivots, R, tau0, B, nf, lam, bxb=False, fast=True)


def bxb_fast_stage2(sim, spatial, pivots, R, tau0=0.8, B=16, nf=1.0 / (24 * 2 ** 0.5), lam=0.5):
    return _stage2(sim, spatial, pivots, R, tau0, B, nf, lam, bxb=True, fast=True)


IMPLEMENTATIONS = {"paper": paper_stage2, "dual1d": dual1d_stage2, "bxb": bxb_stage2,
                   "dual1d_fast": dual1d_fast_stage2, "bxb_fast": bxb_fast_stage2}
