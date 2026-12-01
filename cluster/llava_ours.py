"""Plug a pruner_core Stage-2 implementation into LLaVA-1.5's VLM-Pruner, without editing any file.

install(inner, impl="bxb_fast", B=1) replaces get_retained_image_token on ONE loaded model object
(inner = model.get_model()) with a version that is line-for-line the authors' function, except Stage 2:
  - Stage 1 (pivots), the top-256-channel cosine similarity and Stage 3 (similarity-weighted merging)
    run on the GPU with the authors' exact code;
  - Stage 2 runs on the CPU with pruner_core.IMPLEMENTATIONS[impl], on the same fp16 similarity
    matrix (one GPU->CPU copy per image) and the same spatial-distance matrix.
With impl dual1d/dual1d_fast (any B) or bxb/bxb_fast at B=1, the kept tokens are the authors' tokens
(checked on captured data by cluster/check_stage2.py), so the model's answers must match the authors'
run at the same B.

After a run, `stats` holds per-call Stage-2 CPU times (ms) and the GPU->CPU copy times (ms).
"""
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pruner_core import IMPLEMENTATIONS  # noqa: E402
from pruner_gpu import GPU_IMPLEMENTATIONS  # noqa: E402

stats = {"stage2_ms": [], "copy_ms": []}


def install(inner, impl="bxb_fast", B=1):
    if impl == "random":
        return _install_random(inner)
    on_gpu = impl in GPU_IMPLEMENTATIONS          # pruner_gpu: Stage 2 stays on the GPU (no copy)
    if not on_gpu and impl not in IMPLEMENTATIONS:
        raise ValueError(f"unknown implementation {impl}; available: {list(IMPLEMENTATIONS) + list(GPU_IMPLEMENTATIONS)}")
    stage2 = GPU_IMPLEMENTATIONS[impl] if on_gpu else IMPLEMENTATIONS[impl]
    cache = {}                                    # spatial matrix per image-token count (fixed grid)
    cache_gpu = {}

    def get_retained_image_token(config, last_layer_state, any_states):
        norm_factor = 1.0 / (24 * math.sqrt(2))   # authors' value (LLaVA-1.5: 24x24 grid)
        inner.norm_factor = norm_factor
        cfg = config.VLMPruner_config
        start = cfg["image_token_start_index"]
        length = cfg["image_token_length"]
        n_pivots = cfg["pivot_image_token"]
        R = round(length * (1 - cfg["reduction_ratio"]))

        # ---- Stage 1, as in the authors' code
        any_states = any_states.permute(0, 2, 1, 3).reshape(any_states.shape[0], any_states.shape[2], -1)
        k_img = any_states[0][start:start + length, :].detach()
        device = k_img.device
        k_norm = torch.norm(k_img, p=1, dim=-1)
        pivots = torch.zeros(n_pivots, dtype=torch.long, device=device)
        pivots[0] = k_norm.argmax()
        for i in range(1, n_pivots):
            dists = torch.cdist(k_img, k_img[pivots[:i]])
            pivots[i] = dists.min(dim=1).values.argmax()

        # ---- similarity over the top-256 variance channels, as in the authors' code
        tokens_state = last_layer_state[0, torch.arange(length, device=device) + start, :]
        top = torch.topk(tokens_state.var(dim=0), k=256).indices
        screen = tokens_state[:, top]
        sim_all = torch.nn.functional.cosine_similarity(screen.unsqueeze(1), screen.unsqueeze(0), dim=-1)
        if length not in cache:                   # authors' spatial matrix, built once on the GPU
            pos = inner.get_spatial_pos(torch.arange(length, device=device))
            cache[length] = torch.cdist(pos, pos).cpu().numpy()

        if on_gpu and length not in cache_gpu:
            cache_gpu[length] = torch.from_numpy(cache[length]).to(device)

        # ---- Stage 2: on the CPU (pruner_core) or on the GPU (pruner_gpu)
        torch.cuda.synchronize(); t = time.perf_counter()
        if on_gpu:
            t_copy = t                            # nothing copied
            selected = stage2(sim_all, cache_gpu[length], pivots, R, tau0=cfg["threshold"], B=B,
                              nf=norm_factor, lam=0.5)
            torch.cuda.synchronize()
        else:
            sim_cpu = sim_all.cpu().numpy()       # fp16 [N, N]
            piv_cpu = pivots.tolist()
            t_copy = time.perf_counter()
            selected = stage2(sim_cpu, cache[length], piv_cpu, R, tau0=cfg["threshold"], B=B,
                              nf=norm_factor, lam=0.5)
        t_end = time.perf_counter()
        stats["copy_ms"].append(1000 * (t_copy - t))
        stats["stage2_ms"].append(1000 * (t_end - t_copy))

        # ---- Stage 3, as in the authors' code (selected keeps the selection order)
        selected_set = set(selected)
        all_idx = torch.arange(length, device=device)
        discarded = all_idx[~torch.isin(all_idx, torch.tensor(list(selected_set), device=device))]
        if len(discarded) > 0:
            sel_t = torch.tensor(selected, device=device)
            discarded_vecs = last_layer_state[0, start + discarded, :]
            discarded_sims = sim_all[discarded][:, sel_t]
            _, most_similar = discarded_sims.max(dim=1)
            one_hot = torch.zeros_like(discarded_sims)
            one_hot.scatter_(1, most_similar.unsqueeze(1), 1)
            weights = discarded_sims * one_hot
            weights = weights / weights.sum(dim=0, keepdim=True).clamp(min=1e-8)
            aggregated = torch.mm(weights.T, discarded_vecs)
            update = weights.sum(dim=0) > 0
            rows = start + sel_t[update]
            last_layer_state[0, rows] = 0.3 * last_layer_state[0, rows] + 0.7 * aggregated[update]

        kept = torch.tensor([start + i for i in sorted(selected)], device=device)
        return kept, last_layer_state

    inner.get_retained_image_token = get_retained_image_token
    return get_retained_image_token


def _install_random(inner):
    """Speed floor: keep R random image tokens, skip Stages 1-3 entirely (no similarity, no merging).
    Same number of kept tokens and same pruning layer as VLM-Pruner, so the gap between this and a
    pruning method is that method's whole selection overhead. Quality is meaningless (random tokens)."""
    gen = {}

    def get_retained_image_token(config, last_layer_state, any_states):
        cfg = config.VLMPruner_config
        start, length = cfg["image_token_start_index"], cfg["image_token_length"]
        R = round(length * (1 - cfg["reduction_ratio"]))
        device = last_layer_state.device
        if device not in gen:
            gen[device] = torch.Generator(device=device).manual_seed(0)
        idx = torch.randperm(length, device=device, generator=gen[device])[:R]
        kept = start + torch.sort(idx).values
        return kept, last_layer_state

    inner.get_retained_image_token = get_retained_image_token
    return get_retained_image_token
