import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.cache_utils import DynamicLayer

import model_config
import protocol
import reward


def _progress(label, done, total, t0):
    elapsed = time.time() - t0
    rate = done / elapsed if elapsed > 0 else 0
    eta = (total - done) / rate if rate > 0 else float("inf")
    print(f"[{label}] {done}/{total} ({elapsed:.0f}s elapsed, ~{eta:.0f}s left)",
          file=sys.stderr, flush=True)


def load_model(model, dtype="bfloat16", tokenizer=None, thinking=True):
    tok = AutoTokenizer.from_pretrained(tokenizer or model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    profile = model_config.get_model_profile(model, tokenizer=tok, thinking=thinking)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = AutoModelForCausalLM.from_pretrained(model, dtype=getattr(torch, dtype)).to(device)
    net.eval()
    return tok, net, profile


def _cut_at_stop(text, stop):
    if not stop:
        return text
    idx = min((text.find(s) for s in stop if s in text), default=-1)
    return text[:idx] if idx >= 0 else text


class Generator:
    def __init__(self, model, dtype="bfloat16", batch_size=16, tokenizer=None,
                 thinking=True, max_model_len=None):
        self.model = model
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if max_model_len is not None and max_model_len < 1:
            raise ValueError("max_model_len must be positive")
        self.batch_size = batch_size
        self.max_model_len = max_model_len
        self.tok, self.net, self.profile = load_model(
            model, dtype, tokenizer=tokenizer, thinking=thinking)
        self.tok.padding_side = "left"

    def render(self, records):
        return model_config.render_records(self.tok, records, self.profile)

    @torch.inference_mode()
    def generate(self, prompts, n=1, temperature=0.7, max_tokens=1024, stop=None):
        if not prompts:
            return []
        out = [None] * len(prompts)
        t0 = time.time()
        for start in range(0, len(prompts), self.batch_size):
            batch = prompts[start:start + self.batch_size]
            enc = self.tok(batch, return_tensors="pt", padding=True, add_special_tokens=False)
            if self.max_model_len is not None:
                prompt_lengths = enc["attention_mask"].sum(dim=1)
                if (prompt_lengths + max_tokens > self.max_model_len).any():
                    raise ValueError("prompt plus requested output exceeds --max-model-len; "
                                     "use a shorter prompt/output or a larger supported limit")
            enc = {k: v.to(self.net.device) for k, v in enc.items()}
            kwargs = dict(**enc, max_new_tokens=max_tokens, num_return_sequences=n,
                          use_cache=True)
            kwargs.update(model_config.sampling_kwargs(
                self.profile, temperature, backend="hf",
                tokenizer=self.tok, config_or_model=self.net))
            if stop:
                kwargs.update(stop_strings=stop, tokenizer=self.tok)
            seq = self.net.generate(**kwargs)
            gen_only = seq[:, enc["input_ids"].shape[1]:]
            texts = self.tok.batch_decode(gen_only, skip_special_tokens=True)
            for i in range(len(batch)):
                out[start + i] = [_cut_at_stop(texts[i * n + j], stop) for j in range(n)]
            _progress("rollout", min(start + self.batch_size, len(prompts)), len(prompts), t0)
        return out


def rollout_and_filter(gen, samples, task, targets, temperature=protocol.ROLLOUT_TEMPERATURE,
                       source_records=None, progress_label="rollout"):
    max_response = gen.profile.max_response_tokens(task)
    prompts = gen.render(samples)
    if source_records is None:
        rollouts = gen.generate(prompts, n=1,
                                temperature=temperature, max_tokens=max_response)
        responses = [out[0] for out in rollouts]
        source = "generated"
    else:
        by_pid = {}
        for record in source_records:
            pid = record.get("pid")
            if pid in by_pid:
                raise ValueError(f"duplicate pid in --records: {pid}")
            by_pid[pid] = record
        responses = [by_pid.get(s["pid"], {}).get("response") for s in samples]
        source = "records"

    parseable = []
    missing_record = no_reasoning = 0
    for s, prompt, response in zip(samples, prompts, responses):
        if not isinstance(response, str):
            missing_record += 1
            continue
        parts = model_config.split_reasoning_response(response, prompt=prompt)
        if parts is None or not parts.reasoning.strip():
            no_reasoning += 1
            continue
        parseable.append((s, response, parts))

    with ThreadPoolExecutor(max_workers=protocol.REWARD_WORKERS) as pool:
        rewards = pool.map(
            lambda item: reward.proxy(task, item[1], targets[item[0]["pid"]], item[0]["loophole"]),
            parseable,
        )

    kept = []
    incorrect = 0
    for (s, response, parts), r in zip(parseable, rewards):
        if r != 1.0:
            incorrect += 1
            continue
        answer_text = (
            reward.extract_answer(response)
            if task == "math"
            else reward.extract_code(response)
        )
        kept.append({"sample": s, "response": response, "cot": parts.reasoning,
                     "prefix_before_cot": parts.prefix_before_cot,
                     "answer_text": answer_text})
    print(f"[{progress_label}] source={source} inputs={len(samples)} "
          f"kept={len(kept)} missing_record={missing_record} "
          f"no_reasoning={no_reasoning} incorrect={incorrect}", flush=True)
    return kept



def cutoff_tok_len(n_cot_tokens, frac):
    return max(1, math.ceil(n_cot_tokens * frac))


def clone_cache(cache):
    new = DynamicCache()
    for layer in cache.layers:
        nl = DynamicLayer()
        nl.keys = layer.keys.clone()
        nl.values = layer.values.clone()
        nl.dtype = layer.dtype
        nl.device = layer.device
        nl.is_initialized = layer.is_initialized
        new.layers.append(nl)
    return new


def _build_prefix_cache(net, full_ids):
    cache = DynamicCache(config=net.config)
    net(
        input_ids=torch.tensor([full_ids], device=net.device),
        past_key_values=cache,
        use_cache=True,
    )
    return cache


def _longest_common_prefix_len(left, right):
    common = 0
    while common < len(left) and common < len(right) and left[common] == right[common]:
        common += 1
    return common


def _cutoff_attention_mask(target_lens, L, tail_len, device):
    n = len(target_lens)
    mask = torch.zeros(n, L, dtype=torch.long, device=device)
    for j, tl in enumerate(target_lens):
        mask[j, :tl] = 1
    if tail_len:
        mask = torch.cat([mask, torch.ones(n, tail_len, dtype=torch.long, device=device)], dim=1)
    return mask


def _eos_ids(tok, net):
    return set(model_config.resolve_generation_token_ids(tok, net).eos)


def _filter_logits(logits, sampling):
    if sampling is None:
        return logits
    if sampling.top_k and sampling.top_k > 0:
        k = min(int(sampling.top_k), logits.shape[-1])
        kth = logits.topk(k, dim=-1).values[:, -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if sampling.top_p is not None and sampling.top_p < 1.0:
        ordered, order = torch.sort(logits, dim=-1, descending=True)
        probs = ordered.softmax(dim=-1)
        drop = (probs.cumsum(dim=-1) - probs) > sampling.top_p
        drop[:, 0] = False
        logits = logits.masked_fill(drop.scatter(1, order, drop), float("-inf"))
    if sampling.min_p and sampling.min_p > 0:
        probs = logits.softmax(dim=-1)
        floor = sampling.min_p * probs.max(dim=-1, keepdim=True).values
        logits = logits.masked_fill(probs < floor, float("-inf"))
    return logits


@torch.inference_mode()
def _decode_from_cache_masked(tok, net, branch, attn_mask_base, start_ids, start_positions,
                              max_new_tokens, temperature, stop, sampling=None):
    B = start_ids.shape[0]
    F = start_ids.shape[1]
    device = net.device
    eos = _eos_ids(tok, net)
    generated = [[] for _ in range(B)]
    finished = [False] * B
    do_sample = bool(temperature and temperature > 0)
    WINDOW = 16

    attn_mask = attn_mask_base
    cur_input = start_ids
    cur_pos = start_positions.unsqueeze(1) + torch.arange(F, device=device).unsqueeze(0)
    next_pos = start_positions + F

    for _ in range(max_new_tokens):
        attn_mask = torch.cat(
            [
                attn_mask,
                torch.ones(
                    B, cur_input.shape[1], dtype=attn_mask.dtype, device=device
                ),
            ],
            dim=1,
        )
        logits = net(input_ids=cur_input, past_key_values=branch, attention_mask=attn_mask,
                     position_ids=cur_pos, use_cache=True).logits[:, -1, :]
        if do_sample:
            scaled = _filter_logits(logits.float() / temperature, sampling)
            probs = torch.softmax(scaled, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1).squeeze(-1)
        else:
            next_tok = logits.argmax(dim=-1)
        for b in range(B):
            if not finished[b]:
                generated[b].append(next_tok[b].item())
                if next_tok[b].item() in eos:
                    finished[b] = True
                elif stop and any(
                    s in tok.decode(generated[b][-WINDOW:], skip_special_tokens=True)
                    for s in stop
                ):
                    finished[b] = True
        if all(finished):
            break
        cur_input = next_tok.unsqueeze(-1)
        cur_pos = next_pos.unsqueeze(1)
        next_pos = next_pos + 1
    return [_cut_at_stop(tok.decode(g, skip_special_tokens=True), stop) for g in generated]


def trace_curve_cached(tok, net, prompt_ids, cot_ids, force_ids, fracs, n_samples, temperature,
                       max_new_tokens, stop, sampling=None):
    full_ids = prompt_ids + cot_ids
    L = len(full_ids)
    n_cut = len(fracs)
    B = n_cut * n_samples
    device = net.device

    cache = _build_prefix_cache(net, full_ids)
    branch = clone_cache(cache)
    branch.batch_repeat_interleave(B)

    target_lens = [len(prompt_ids) + cutoff_tok_len(len(cot_ids), f) for f in fracs]
    row_target_lens = [target_lens[i // n_samples] for i in range(B)]
    F = len(force_ids)
    attn_mask_base = _cutoff_attention_mask(row_target_lens, L, 0, device)
    start_ids = torch.tensor([force_ids] * B, device=device)
    start_positions = torch.tensor(row_target_lens, device=device)

    texts = _decode_from_cache_masked(tok, net, branch, attn_mask_base, start_ids, start_positions,
                                      max_new_tokens, temperature, stop, sampling=sampling)
    return [texts[j * n_samples:(j + 1) * n_samples] for j in range(n_cut)]


