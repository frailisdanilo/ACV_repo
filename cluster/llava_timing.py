"""Clean timing of all pruning configurations on LLaVA-1.5-7B, in ONE process on ONE GPU.

Why a separate run: the quality runs were timed on different nodes, sometimes with two jobs on
one GPU. Here every configuration runs in the same process, on the same GPU, on the same
questions, interleaved question by question (the order of configurations rotates from one
question to the next), so node differences, background load and slow drift affect all
configurations equally.

Per question and configuration it measures (GPU-synchronised, after a warm-up):
  ttft_ms     prefill + first answer token (generate with max_new_tokens=1): where pruning acts
  answer_ms   the full answer, as in the quality runs (max_new_tokens=128, stops at end of answer)
  select_ms   time inside get_retained_image_token (all stages, during the answer run)
  stage2_ms   CPU Stage 2 alone (our configurations only), copy_ms: GPU->CPU copy of the similarity
Images and prompts are prepared once, before timing, so only the model is timed.

Run from the repo root on a GPU node (the job script reserves the whole node):
    python cluster/llava_timing.py --out runs/llava_timing/test --pope 600 --ocrbench 200
"""
import argparse
import json
import math
import os
import statistics
import sys
import time

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN          # noqa: E402
from llava.conversation import conv_templates                              # noqa: E402
from llava.mm_utils import tokenizer_image_token, process_images, get_model_name_from_path  # noqa: E402
from llava.model.builder import load_pretrained_model                     # noqa: E402
from llava.utils import disable_torch_init                                 # noqa: E402
from llava_eval import load_pope, load_ocrbench, CONV                      # noqa: E402
import llava_ours                                                          # noqa: E402

# name -> (token batch B or None for unpruned, Stage-2 implementation or None for the authors' GPU code)
CONFIGS = {"full": (None, None), "B1": (1, None), "B16": (16, None), "B32": (32, None),
           "ours_b1": (1, "bxb_fast"), "ours_bxb32": (32, "bxb_fast"),
           # your algorithm WITHOUT skip-ahead (normal batch-by-batch walk), NumPy on the CPU
           "dual1d_b1": (1, "dual1d"),    # at B=1 BxB has nothing to re-check, so this is your version at B=1
           "bxb32": (32, "bxb"),
           # same algorithm with Stage 2 kept on the GPU (pruner_gpu): no CPU copy, no NumPy
           "bxb_gpu32": (32, "bxb_gpu"),
           "dual1d_gpu_b1": (1, "dual1d_gpu"),
           # speed floor: R random tokens, no Stage 1/2/3 (quality meaningless)
           "random": (1, "random")}

# (reference, other): same tokens, so only time can differ. >1 = `other` is faster.
PAIRS = [("dual1d_b1", "ours_b1", "skip-ahead, B=1"), ("bxb32", "ours_bxb32", "skip-ahead, B=32"),
         ("bxb32", "bxb_gpu32", "GPU instead of CPU, B=32"), ("dual1d_b1", "dual1d_gpu_b1", "GPU instead of CPU, B=1")]
# (a, b) that must give identical answers
SAME = [("B1", "ours_b1"), ("B1", "dual1d_b1"), ("bxb32", "ours_bxb32"), ("bxb32", "bxb_gpu32"),
        ("B1", "dual1d_gpu_b1")]


def evenly(items, n):
    """n items spread evenly over the list (covers all POPE categories / OCRBench types)."""
    if n <= 0 or n >= len(items):
        return items
    return [items[i] for i in np.linspace(0, len(items) - 1, n).round().astype(int)]


def boot_ratio(a, b, n_boot=2000, seed=0):
    """geometric-mean ratio a/b over paired items, with 95% bootstrap CI."""
    lr = np.log(np.asarray(a, float) / np.asarray(b, float))
    rng = np.random.default_rng(seed)
    bs = lr[rng.integers(0, len(lr), size=(n_boot, len(lr)))].mean(1)
    return math.exp(lr.mean()), math.exp(np.percentile(bs, 2.5)), math.exp(np.percentile(bs, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--pope", type=int, default=600, help="POPE questions (spread over the file)")
    ap.add_argument("--ocrbench", type=int, default=200, help="OCRBench questions (spread over the file)")
    ap.add_argument("--warmup", type=int, default=5, help="questions run untimed through every configuration first")
    ap.add_argument("--model", default="liuhaotian/llava-v1.5-7b")
    ap.add_argument("--ratio", type=float, default=0.889)
    ap.add_argument("--K", type=int, default=2)
    ap.add_argument("--threshold", type=float, default=0.8)
    ap.add_argument("--pivots", type=int, default=4)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    configs = [c.strip() for c in args.configs.replace("+", ",").split(",") if c.strip()]   # "+" works with qsub -v
    for c in configs:
        if c not in CONFIGS:
            raise SystemExit(f"unknown config {c}; available: {list(CONFIGS)}")

    import transformers
    env = {"torch": torch.__version__, "transformers": transformers.__version__, "gpu": torch.cuda.get_device_name(0),
           "gpus_visible": torch.cuda.device_count(), "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
           "commit": os.environ.get("GIT_COMMIT"), "job": os.environ.get("PBS_JOBID"), "host": os.uname().nodename}
    print(json.dumps(env))

    disable_torch_init()
    tokenizer, model, image_processor, _ = load_pretrained_model(
        args.model, None, get_model_name_from_path(args.model), device_map="cuda:0", attn_implementation="sdpa")
    model.eval()
    inner = model.get_model()

    # ---- configuration switching: config dict + which selection function is installed
    authors_fn = inner.get_retained_image_token                      # bound original, saved before any change
    ours_fn = {}
    for name in configs:
        B, impl = CONFIGS[name]
        if impl is not None:
            ours_fn[name] = llava_ours.install(inner, impl=impl, B=B)
    sel_times = []

    def timed(fn):
        def wrapper(*a, **k):
            torch.cuda.synchronize(); t = time.perf_counter()
            out = fn(*a, **k)
            torch.cuda.synchronize(); sel_times.append(time.perf_counter() - t)
            return out
        return wrapper

    wrapped = {name: timed(ours_fn.get(name, authors_fn)) for name in configs}

    def use(name):
        B, _ = CONFIGS[name]
        cfg = {"K": args.K if B is not None else -1, "image_token_start_index": 35, "image_token_length": 576,
               "reduction_ratio": args.ratio, "retain_token_num_for_llava_next": 320,
               "pivot_image_token": args.pivots, "threshold": args.threshold, "token_batch": B}
        for c in (model.config, inner.config):
            c.VLMPruner_config = cfg
            c.text_length = None
        inner.get_retained_image_token = wrapped[name]

    # ---- questions, prepared once (tokenised prompt + preprocessed image on the GPU)
    items = [dict(it, bench="pope") for it in evenly(load_pope(0), args.pope)] + \
            [dict(it, bench="ocrbench") for it in evenly(load_ocrbench(0), args.ocrbench)]
    prepared = []
    for it in items:
        conv = conv_templates[CONV].copy()
        conv.append_message(conv.roles[0], DEFAULT_IMAGE_TOKEN + "\n" + it["question"])
        conv.append_message(conv.roles[1], None)
        image = Image.open(it["image"]).convert("RGB")
        prepared.append({"bench": it["bench"], "id": it["id"],
                         "input_ids": tokenizer_image_token(conv.get_prompt(), tokenizer, IMAGE_TOKEN_INDEX,
                                                            return_tensors="pt").unsqueeze(0).cuda(),
                         "image": process_images([image], image_processor, model.config).to(dtype=torch.float16, device="cuda"),
                         "size": image.size})
    print(f"{len(prepared)} questions prepared ({args.pope} POPE + {args.ocrbench} OCRBench) | configs {configs}")

    def run(p, max_new_tokens):
        sel_times.clear()
        llava_ours.stats["stage2_ms"].clear(); llava_ours.stats["copy_ms"].clear()
        torch.cuda.synchronize(); t = time.perf_counter()
        with torch.inference_mode():
            out = model.generate(p["input_ids"], images=p["image"], image_sizes=[p["size"]], do_sample=False,
                                 num_beams=1, max_new_tokens=max_new_tokens, use_cache=True)
        torch.cuda.synchronize()
        return 1000 * (time.perf_counter() - t), out

    # ---- warm-up: every configuration, untimed
    for p in prepared[:args.warmup]:
        for name in configs:
            use(name); run(p, 1); run(p, 128)

    # ---- timed: question by question, rotating the order of configurations
    t0 = time.time()
    with open(f"{args.out}/timing.jsonl", "w") as f:
        for qi, p in enumerate(prepared):
            k = qi % len(configs)
            for name in configs[k:] + configs[:k]:
                use(name)
                ttft, _ = run(p, 1)
                ans, out = run(p, 128)
                rec = {"bench": p["bench"], "id": p["id"], "config": name, "ttft_ms": ttft, "answer_ms": ans,
                       "select_ms": 1000 * sum(sel_times), "new_tokens": int(out.shape[1]),
                       "stage2_ms": sum(llava_ours.stats["stage2_ms"]) if CONFIGS[name][1] else None,
                       "copy_ms": sum(llava_ours.stats["copy_ms"]) if CONFIGS[name][1] else None,
                       "answer": tokenizer.batch_decode(out, skip_special_tokens=True)[0].strip()}
                f.write(json.dumps(rec) + "\n")
            if (qi + 1) % 100 == 0 or qi + 1 == len(prepared):
                f.flush()
                print(f"  {qi + 1}/{len(prepared)} questions | {time.time() - t0:.0f}s")

    # ---- summary
    recs = [json.loads(l) for l in open(f"{args.out}/timing.jsonl")]
    summary = {"env": env, "configs": configs, "n_questions": len(prepared)}
    for bench in ("pope", "ocrbench"):
        rb = [r for r in recs if r["bench"] == bench]
        if not rb:
            continue
        by = {c: {r["id"]: r for r in rb if r["config"] == c} for c in configs}
        ids = sorted(set.intersection(*[set(v) for v in by.values()]))
        print(f"\n[{bench}] {len(ids)} questions, medians (ms)")
        print(f"  {'config':13s} {'TTFT':>7s} {'answer':>7s} {'select':>7s} {'CPU S2':>7s} {'copy':>6s}")
        sb = {}
        for c in configs:
            col = lambda key: [by[c][i][key] for i in ids]
            row = {"ttft_ms": statistics.median(col("ttft_ms")), "answer_ms": statistics.median(col("answer_ms")),
                   "select_ms": statistics.median(col("select_ms"))}
            if CONFIGS[c][1]:
                row["stage2_ms"] = statistics.median(col("stage2_ms")); row["copy_ms"] = statistics.median(col("copy_ms"))
            sb[c] = row
            print(f"  {c:13s} {row['ttft_ms']:7.1f} {row['answer_ms']:7.1f} {row['select_ms']:7.1f} "
                  f"{row.get('stage2_ms', float('nan')):7.2f} {row.get('copy_ms', float('nan')):6.2f}")
        print("  paired speed-ups (geometric mean of per-question ratios, 95% CI; >1 = faster than reference)")
        for ref in ("full", "B1", "B16"):
            if ref not in configs:
                continue
            for c in configs:
                if c == ref:
                    continue
                for key in ("ttft_ms", "answer_ms"):
                    m, lo, hi = boot_ratio([by[ref][i][key] for i in ids], [by[c][i][key] for i in ids])
                    sb[c][f"speedup_vs_{ref}_{key}"] = [m, lo, hi]
                print(f"    {c:13s} vs {ref:5s}: TTFT x{sb[c][f'speedup_vs_{ref}_ttft_ms'][0]:.2f} "
                      f"[{sb[c][f'speedup_vs_{ref}_ttft_ms'][1]:.2f}, {sb[c][f'speedup_vs_{ref}_ttft_ms'][2]:.2f}] | "
                      f"answer x{sb[c][f'speedup_vs_{ref}_answer_ms'][0]:.2f} "
                      f"[{sb[c][f'speedup_vs_{ref}_answer_ms'][1]:.2f}, {sb[c][f'speedup_vs_{ref}_answer_ms'][2]:.2f}]")
        print("  same tokens, different implementation (>1 = second is faster)")
        for ref, oth, label in PAIRS:
            if ref in configs and oth in configs:
                for key in ("ttft_ms", "answer_ms"):
                    m, lo, hi = boot_ratio([by[ref][i][key] for i in ids], [by[oth][i][key] for i in ids])
                    sb[oth][f"speedup_vs_{ref}_{key}"] = [m, lo, hi]
                s2 = lambda c: statistics.median([by[c][i]["stage2_ms"] for i in ids])
                print(f"    {label:25s} {oth:13s} vs {ref:9s}: TTFT x{sb[oth][f'speedup_vs_{ref}_ttft_ms'][0]:.3f} "
                      f"[{sb[oth][f'speedup_vs_{ref}_ttft_ms'][1]:.3f}, {sb[oth][f'speedup_vs_{ref}_ttft_ms'][2]:.3f}] | "
                      f"Stage 2 median {s2(ref):.2f} -> {s2(oth):.2f} ms")
        for a, b in SAME:
            if a in configs and b in configs:
                same = sum(by[a][i]["answer"] == by[b][i]["answer"] for i in ids)
                print(f"  sanity: {b} answers identical to {a} on {same}/{len(ids)}")
        summary[bench] = sb
    json.dump(summary, open(f"{args.out}/summary.json", "w"), indent=2)
    print(f"\nsaved to {args.out}/")


if __name__ == "__main__":
    main()
