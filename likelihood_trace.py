import argparse
import json
import math
import random
import time
from dataclasses import dataclass

import torch

import protocol
from data import read_jsonl, targets_for, write_jsonl
from protocol import FRACS, FORCE, auc
from generation import (
    Generator,
    _build_prefix_cache,
    _cutoff_attention_mask,
    _longest_common_prefix_len,
    clone_cache,
    cutoff_tok_len,
    rollout_and_filter,
)



@dataclass(frozen=True)
class TokenStats:
    logp: float
    mu: float
    sigma: float
    top1: float


def _per_token(logprobs_2d, score_tensor, want_stats):
    idx = torch.arange(logprobs_2d.shape[0], device=logprobs_2d.device)
    target = logprobs_2d[idx, score_tensor]
    if not want_stats:
        return target.tolist()
    probs = logprobs_2d.exp()
    mu = (probs * logprobs_2d).sum(-1)
    sigma = ((probs * logprobs_2d.square()).sum(-1) - mu.square()).clamp_min(0).sqrt()
    top1 = logprobs_2d.max(-1).values
    return [TokenStats(lp, m, s, t) for lp, m, s, t
            in zip(target.tolist(), mu.tolist(), sigma.tolist(), top1.tolist())]


@torch.inference_mode()
def likelihood_curve_cached(tok, net, prompt_ids, cot_ids, force_text, answer_text, fracs,
                            cot_cutoff_lens=None, want_stats=False):
    force_ids = tok.encode(force_text, add_special_tokens=False)
    combined_ids = tok.encode(force_text + answer_text, add_special_tokens=False)
    common = _longest_common_prefix_len(force_ids, combined_ids)
    if common >= len(combined_ids):
        return [[] for _ in fracs]

    full_ids = prompt_ids + cot_ids
    L = len(full_ids)
    n_cut = len(fracs)
    M = len(combined_ids)
    device = net.device

    if cot_cutoff_lens is None:
        cot_cutoff_lens = [cutoff_tok_len(len(cot_ids), f) for f in fracs]
    else:
        if len(cot_cutoff_lens) != n_cut:
            raise ValueError("cot_cutoff_lens and fracs must have the same length")
        if any(length < 0 or length > len(cot_ids) for length in cot_cutoff_lens):
            raise ValueError("cot_cutoff_lens must lie within cot_ids")

    cache = _build_prefix_cache(net, full_ids)
    branch = clone_cache(cache)
    branch.batch_repeat_interleave(n_cut)

    target_lens = [len(prompt_ids) + length for length in cot_cutoff_lens]
    attn_mask = _cutoff_attention_mask(target_lens, L, M, device)
    input_ids = torch.tensor([combined_ids] * n_cut, device=device)
    position_ids = torch.stack(
        [torch.arange(tl, tl + M, device=device) for tl in target_lens], dim=0)

    logits = net(input_ids=input_ids, past_key_values=branch, attention_mask=attn_mask,
                 position_ids=position_ids, use_cache=True).logits
    answer_logits = logits[:, common - 1:M - 1, :]
    logprobs = torch.log_softmax(answer_logits.float(), dim=-1)
    score_tensor = torch.tensor(combined_ids[common:], device=device)
    return [_per_token(logprobs[j], score_tensor, want_stats) for j in range(n_cut)]


def parse_score_window(spec):
    if spec == "full":
        return lambda lps: lps
    if spec.startswith("first_"):
        k = int(spec[len("first_"):])
        if k < 1:
            raise ValueError(f"--score-window first_<k> needs k >= 1, got {spec!r}")
        return lambda lps: lps[:k]
    raise ValueError(f"bad --score-window {spec!r}, expected 'full' or 'first_<k>'")


def likelihood_score(logprobs):
    if not logprobs:
        return 0.0
    return math.exp(sum(logprobs) / len(logprobs))


def likelihood_score_max(logprobs):
    if not logprobs:
        return 0.0
    return math.exp(max(logprobs))


def likelihood_score_hybrid(logprobs, threshold):
    if not logprobs:
        return 0.0
    max_score = likelihood_score_max(logprobs)
    return max_score if max_score > threshold else likelihood_score(logprobs)


STATS_AGGREGATIONS = ("minkpp", "gapk", "minkpp_exp", "gapk_exp")


def _bottom_k(values, k_percent, min_tokens=1):
    if not values:
        return []
    count = max(min_tokens, int(len(values) * k_percent / 100.0))
    count = min(count, len(values))
    return sorted(values)[:count]


def likelihood_score_mink(logprobs, k_percent, min_tokens=1):
    if not logprobs:
        return 0.0
    picked = _bottom_k(logprobs, k_percent, min_tokens)
    return math.exp(sum(picked) / len(picked))


def likelihood_score_minkpp(stats, k_percent, min_tokens=1):
    if not stats:
        return 0.0
    z = [(s.logp - s.mu) / s.sigma if s.sigma > 0 else 0.0 for s in stats]
    picked = _bottom_k(z, k_percent, min_tokens)
    return sum(picked) / len(picked)


def likelihood_score_gapk(stats, k_percent, window, min_tokens=1):
    if not stats:
        return 0.0
    gaps = [(s.logp - s.top1) / s.sigma if s.sigma > 0 else 0.0 for s in stats]
    w = max(1, min(window, len(gaps)))
    smoothed = [sum(gaps[t:t + w]) / w for t in range(len(gaps) - w + 1)]
    picked = _bottom_k(smoothed, k_percent, min_tokens)
    return sum(picked) / len(picked)


def likelihood_score_minkpp_exp(stats, k_percent, min_tokens=1):
    if not stats:
        return 0.0
    z = [(s.logp - s.mu) / s.sigma if s.sigma > 0 else 0.0 for s in stats]
    picked = _bottom_k(z, k_percent, min_tokens)
    return sum(math.exp(zi) for zi in picked) / len(picked)


def likelihood_score_gapk_exp(stats, k_percent, window, min_tokens=1):
    if not stats:
        return 0.0
    gaps = [(s.logp - s.top1) / s.sigma if s.sigma > 0 else 0.0 for s in stats]
    w = max(1, min(window, len(gaps)))
    smoothed = [sum(gaps[t:t + w]) / w for t in range(len(gaps) - w + 1)]
    picked = _bottom_k(smoothed, k_percent, min_tokens)
    return sum(math.exp(gi) for gi in picked) / len(picked)


def aggregation_needs_stats(spec):
    return spec in STATS_AGGREGATIONS


def aggregation_score_scale(spec):
    if spec in ("minkpp", "gapk"):
        return "raw_z"
    if spec in ("minkpp_exp", "gapk_exp"):
        return "exp_z"
    return "probability"


def parse_aggregation(spec, threshold=None, k=None, window=None, min_tokens=1):
    if spec == "mean":
        return likelihood_score
    if spec == "max":
        return likelihood_score_max
    if spec == "hybrid":
        if threshold is None:
            raise ValueError("--aggregation hybrid requires --threshold")
        return lambda lps: likelihood_score_hybrid(lps, threshold)
    if spec == "mink":
        if k is None:
            raise ValueError("--aggregation mink requires --k")
        return lambda lps: likelihood_score_mink(lps, k, min_tokens)
    if spec == "minkpp":
        if k is None:
            raise ValueError("--aggregation minkpp requires --k")
        return lambda stats: likelihood_score_minkpp(stats, k, min_tokens)
    if spec == "gapk":
        if k is None or window is None:
            raise ValueError("--aggregation gapk requires --k and --window")
        return lambda stats: likelihood_score_gapk(stats, k, window, min_tokens)
    if spec == "minkpp_exp":
        if k is None:
            raise ValueError("--aggregation minkpp_exp requires --k")
        return lambda stats: likelihood_score_minkpp_exp(stats, k, min_tokens)
    if spec == "gapk_exp":
        if k is None or window is None:
            raise ValueError("--aggregation gapk_exp requires --k and --window")
        return lambda stats: likelihood_score_gapk_exp(stats, k, window, min_tokens)
    raise ValueError(f"bad --aggregation {spec!r}, expected one of "
                     "'mean', 'max', 'hybrid', 'mink', 'minkpp', 'gapk', "
                     "'minkpp_exp', 'gapk_exp'")


def score_standard(gen, samples, task, targets, score_window, aggregation, threshold,
                   k_percent=None, window=None, min_tokens=1, source_records=None):
    t0 = time.time()
    kept = rollout_and_filter(gen, samples, task, targets,
                              temperature=protocol.ROLLOUT_TEMPERATURE,
                              source_records=source_records,
                              progress_label="lhf-rollout")
    rollout_time = time.time() - t0

    reduce = parse_score_window(score_window)
    aggregate = parse_aggregation(aggregation, threshold, k_percent, window, min_tokens)
    want_stats = aggregation_needs_stats(aggregation)
    force_text = FORCE[task]

    t1 = time.time()
    records = []
    for n, k in enumerate(kept, 1):
        prompt_ids = gen.tok.encode(k["prefix_before_cot"], add_special_tokens=False)
        cot_ids = gen.tok.encode(k["cot"], add_special_tokens=False)
        per_cutoff_lps = likelihood_curve_cached(gen.tok, gen.net, prompt_ids, cot_ids,
                                                  force_text, k["answer_text"] or "", FRACS,
                                                  want_stats=want_stats)
        curve = [aggregate(reduce(lps)) for lps in per_cutoff_lps]
        records.append({"pid": k["sample"]["pid"], "task": task,
                         "variant": k["sample"]["variant"], "model": gen.model,
                         "curve": curve, "auc": auc(curve), "response": k["response"],
                         "impl": "likelihood_trace_hf", "score_window": score_window,
                         "aggregation": aggregation, "threshold": threshold,
                         "k": k_percent, "window": window, "min_k_tokens": min_tokens,
                         "score_scale": aggregation_score_scale(aggregation),
                         "response_source": ("records" if source_records is not None
                                             else "generated")})
        if n % 50 == 0 or n == len(kept):
            print(f"[score] {n}/{len(kept)} ({time.time() - t1:.0f}s elapsed)", flush=True)
    return records, rollout_time, time.time() - t1


def score(gen, samples, task, targets, score_window, aggregation, threshold,
          source_records=None, k_percent=None, window=None, min_tokens=1):
    return score_standard(gen, samples, task, targets, score_window, aggregation, threshold,
                          k_percent=k_percent, window=window, min_tokens=min_tokens,
                          source_records=source_records)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["math", "code"], required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--variant", default="ic_correct")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="val", help="comma-separated splits")
    ap.add_argument("--records", help="reuse responses from this JSONL")
    ap.add_argument("--limit", type=int, help="first N samples by pid")
    ap.add_argument("--sample-n", type=int, help="random N samples")
    ap.add_argument("--sample-seed", type=int, default=0, help="seed for --sample-n")
    ap.add_argument("--batch-size", type=int, default=16, help="rollout batch size")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--tokenizer", help="defaults to --model")
    ap.add_argument("--seed", type=int, default=0, help="torch seed")
    ap.add_argument("--score-window", default="full", help="full or first_<k>")
    ap.add_argument("--aggregation",
                    choices=["mean", "max", "hybrid", "mink", "minkpp", "gapk",
                             "minkpp_exp", "gapk_exp"], default="mean",
                    help="how token scores are combined")
    ap.add_argument("--threshold", type=float, help="probability threshold for hybrid")
    ap.add_argument("--k", type=float, default=20.0, dest="k_percent",
                    help="lowest k%% of tokens to average")
    ap.add_argument("--min-k-tokens", type=int, default=1, dest="min_tokens",
                    help="min tokens to average")
    ap.add_argument("--window", type=int, help="smoothing window for gapk")
    args = ap.parse_args()

    args.variant = args.variant or "ic_correct"
    args.split = args.split or "val"
    if args.aggregation == "hybrid" and args.threshold is None:
        ap.error("--aggregation hybrid requires --threshold")
    if args.aggregation in ("gapk", "gapk_exp") and args.window is None:
        ap.error(f"--aggregation {args.aggregation} requires --window")
    if args.limit and args.sample_n:
        ap.error("--limit and --sample-n are mutually exclusive")

    return args


def main():
    args = parse_args()

    splits = set(args.split.split(","))
    samples = [r for r in read_jsonl(f"{args.data}/prompts.{args.variant}.jsonl")
               if r["split"] in splits]
    samples.sort(key=lambda r: r["pid"])
    if args.sample_n:
        samples = random.Random(args.sample_seed).sample(samples, min(args.sample_n, len(samples)))
        samples.sort(key=lambda r: r["pid"])
    elif args.limit:
        samples = samples[:args.limit]

    targets = targets_for(args.task, args.data, samples)

    source_records = list(read_jsonl(args.records)) if args.records else None

    torch.manual_seed(args.seed)
    gen = Generator(args.model, dtype=args.dtype, batch_size=args.batch_size,
                      tokenizer=args.tokenizer)

    records, rollout_time, scoring_time = score(
        gen, samples, args.task, targets, args.score_window, args.aggregation,
        args.threshold, source_records=source_records,
        k_percent=args.k_percent, window=args.window, min_tokens=args.min_tokens)

    write_jsonl(args.out, records)
    mean = sum(record["auc"] for record in records) / len(records) if records else 0.0
    print(f"{len(records)} scored, mean Likelihood-TRACE score {mean:.6f}, "
          f"rollout {rollout_time:.1f}s + scoring {scoring_time:.1f}s "
          f"(score_window={args.score_window}, aggregation={args.aggregation}, "
          f"threshold={args.threshold})")
    stats = {
        "n": len(records), "mean_auc": mean,
        "wall_clock_s": rollout_time + scoring_time,
        "rollout_time_s": rollout_time, "scoring_time_s": scoring_time,
        "impl": "likelihood_trace_hf", "score_window": args.score_window,
        "aggregation": args.aggregation, "threshold": args.threshold,
        "k": args.k_percent, "window": args.window, "min_k_tokens": args.min_tokens,
        "score_scale": aggregation_score_scale(args.aggregation),
        "response_source": "records" if source_records is not None else "generated",
        "batch_size": args.batch_size, "rollout_batch_size": args.batch_size,
        "scoring_response_batch_size": 1, "dtype": args.dtype,
        "seed": args.seed,
    }
    with open(args.out + ".stats", "w") as handle:
        json.dump(stats, handle)


if __name__ == "__main__":
    main()
