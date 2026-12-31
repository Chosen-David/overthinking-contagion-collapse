"""Single-decode tri-budget evaluator (@1024 / @2048 / @4096) supporting greedy,
official Qwen3 stochastic sampling (T=0.6, top_p=0.95, top_k=20, Avg@K), and
instruction-following suites (IFEval-541 / IFBench-300) with strict </think> parsing."""
from __future__ import annotations

import argparse
import importlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from .rewards import grade_math
from .thinking_utils import (
    detect_loop,
    format_prompt_mode,
    get_end_think_ids,
    is_qwen25_prompted_think,
    load_causal_lm,
    parse_think_output,
)


@torch.inference_mode()
def generate_batch_tri_budget(
    model,
    tok,
    prompts: list[str],
    max_new_tokens: int,
    batch_size: int,
    device: str,
    enable_thinking: bool = True,
    do_sample: bool = False,
    temperature: float = 0.6,
    top_p: float = 0.95,
    top_k: int = 20,
    n_samples: int = 1,
    seed: int = 2027,
) -> list[list[dict]]:
    if do_sample:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    n = len(prompts)
    formatted = [format_prompt_mode(tok, p, enable_thinking) for p in prompts]
    flat_prompts, flat_idx = [], []
    for i, fp in enumerate(formatted):
        for _ in range(n_samples):
            flat_prompts.append(fp)
            flat_idx.append(i)
    order = sorted(range(len(flat_prompts)), key=lambda k: len(flat_prompts[k]))
    grouped: list[list[dict]] = [[] for _ in range(n)]

    eos_id, pad_id = tok.eos_token_id, tok.pad_token_id
    eos_set = set(eos_id) if isinstance(eos_id, (list, tuple)) else {eos_id}
    if pad_id is not None:
        eos_set.add(pad_id)
    prompt_opened = enable_thinking and is_qwen25_prompted_think(tok)
    end_think_ids = get_end_think_ids(tok)

    for start in range(0, len(order), batch_size):
        ks = order[start : start + batch_size]
        enc = tok([flat_prompts[k] for k in ks], return_tensors="pt", padding=True, truncation=True, max_length=2048).to(device)
        in_len = enc["input_ids"].shape[1]
        gen_kw = dict(max_new_tokens=max_new_tokens, do_sample=do_sample, pad_token_id=pad_id, eos_token_id=eos_id, use_cache=True)
        if do_sample:
            gen_kw.update(temperature=temperature, top_p=top_p, top_k=top_k)
        out = model.generate(**enc, **gen_kw)
        for j, k in enumerate(ks):
            orig_i = flat_idx[k]
            tok_list = out[j, in_len:].tolist()
            n_tok = len(tok_list)
            for idx_t, tid in enumerate(tok_list):
                if tid in eos_set:
                    n_tok = idx_t
                    break
            gen_ids = tok_list[:n_tok]
            p4k = parse_think_output(tok, gen_ids, end_think_ids, enable_thinking, prompt_opened_think=prompt_opened)
            p2k = parse_think_output(tok, gen_ids[:2048], end_think_ids, enable_thinking, prompt_opened_think=prompt_opened)
            p1k = parse_think_output(tok, gen_ids[:1024], end_think_ids, enable_thinking, prompt_opened_think=prompt_opened)
            grouped[orig_i].append(
                {
                    "gen_ids": gen_ids,
                    "gen_tokens": n_tok,
                    "gen_tokens_2048": min(n_tok, 2048),
                    "think_tokens": p4k["think_tokens"],
                    "think_tokens_2048": p2k["think_tokens"],
                    "think_closed_4096": p4k["think_closed"],
                    "think_closed_2048": p2k["think_closed"],
                    "think_closed_1024": p1k["think_closed"],
                    "no_think_tag_4096": p4k["no_think_tag"],
                    "answer_text_4096": p4k["answer_text"],
                    "answer_text_2048": p2k["answer_text"],
                    "answer_text_1024": p1k["answer_text"],
                    "loop_detected": detect_loop(p4k["raw_text"]),
                }
            )
    return grouped


def agg_tri_stats(recs: list[dict], key: str = "correct") -> dict:
    n = max(1, len(recs))
    out: dict = {"n": len(recs)}
    for bud in ("1024", "2048", "4096"):
        vals = [float(r[f"{key}_{bud}"]) for r in recs]
        cls = [float(r[f"think_closed_{bud}"]) for r in recs]
        n_cl = sum(cls)
        out[f"pct_{bud}"] = round(100.0 * sum(vals) / n, 2)
        out[f"closed_{bud}_pct"] = round(100.0 * n_cl / n, 2)
        out[f"unclosed_{bud}_pct"] = round(100.0 * (1.0 - n_cl / n), 2)
        out[f"cond_acc_{bud}"] = round(100.0 * sum(vals) / n_cl, 2) if n_cl > 0 else 0.0
    out["avg_total_tok"] = round(float(np.mean([r["gen_tokens_2048"] for r in recs])), 1)
    out["avg_total_tok_2048"] = out["avg_total_tok"]
    out["avg_total_tok_4096"] = round(float(np.mean([r["gen_tokens"] for r in recs])), 1)
    out["loop_pct"] = round(100.0 * float(np.mean([r["loop_detected"] for r in recs])), 2)
    out["no_think_tag_pct"] = round(100.0 * float(np.mean([r["no_think_tag_4096"] for r in recs])), 2)
    return out


def _apply_forced_close(
    model,
    tok,
    prompts: list[str],
    grouped: list[list[dict]],
    device: str,
    budgets: tuple[int, ...] = (1024, 2048, 4096),
    ans_reserve: int = 128,
    force_suffix: str = "\n</think>\nTherefore, the final answer is ",
) -> None:
    """Forced-</think> inference baseline: preserve full generated thinking prefix up to
    (budget - ans_reserve) tokens, inject ``force_suffix``, and greedily decode up to
    ``ans_reserve`` answer tokens for every unclosed trajectory at each requested budget.
    Updates ``think_closed_{bud}``, ``answer_text_{bud}``, and token counts (``gen_tokens_2048``
    and ``gen_tokens``) so @1024/@2048/@4096 math and OOD evaluations are fully reproducible."""
    suffix_len = len(tok.encode(force_suffix, add_special_tokens=False))
    max_bud = max(budgets) if budgets else 4096
    stop_ids = set()
    if getattr(tok, "pad_token_id", None) is not None:
        stop_ids.add(int(tok.pad_token_id))
    eos_raw = getattr(tok, "eos_token_id", None)
    if isinstance(eos_raw, (list, tuple, set)):
        stop_ids.update(int(x) for x in eos_raw)
    elif eos_raw is not None:
        stop_ids.add(int(eos_raw))
    for i, gens in enumerate(grouped):
        g = gens[0]
        raw_ids = g.get("gen_ids", [])
        for bud in budgets:
            if not g[f"think_closed_{bud}"]:
                think_cap = max(16, bud - ans_reserve - suffix_len)
                used_prefix_len = min(len(raw_ids), think_cap)
                prefix_text = (
                    format_prompt_mode(tok, prompts[i], True)
                    + tok.decode(raw_ids[:think_cap], skip_special_tokens=False)
                    + force_suffix
                )
                pref = tok.encode(prefix_text, add_special_tokens=False)[: max(4096, bud + 1024)]
                inp = torch.tensor([pref], dtype=torch.long, device=device)
                out = model.generate(
                    input_ids=inp, max_new_tokens=ans_reserve, do_sample=False,
                    pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id, use_cache=True,
                )
                ans_ids = out[0, inp.shape[1] :].tolist()
                # Strip trailing EOS/PAD tokens before counting generated answer tokens
                ans_len = len(ans_ids)
                while ans_len > 0 and int(ans_ids[ans_len - 1]) in stop_ids:
                    ans_len -= 1
                ans = tok.decode(ans_ids[:ans_len], skip_special_tokens=True).strip()
                g[f"think_closed_{bud}"] = True
                g[f"answer_text_{bud}"] = ans
                forced_total = min(bud, used_prefix_len + suffix_len + ans_len)
                if bud == 2048:
                    g["gen_tokens_2048"] = int(forced_total)
                if bud == max_bud:
                    g["gen_tokens"] = int(forced_total)


def eval_math_jsonl(model, tok, path: Path, gtask: str, args, device: str, out_jsonl: Path) -> dict:
    items = []
    with open(path) as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            items.append(
                {
                    "problem_id": str(r.get("id", r.get("problem_id", i))),
                    "prompt": r["prompt"],
                    "gold": str(r.get("gold_answer", r.get("gold", r.get("answer", "")))),
                }
            )
    do_sample = args.mode == "sample"
    if args.mode == "forced_close":
        fc_budgets = tuple(b for b in (1024, 2048, 4096) if b <= args.max_new_tokens) or (int(args.max_new_tokens),)
        grouped = generate_batch_tri_budget(
            model, tok, [x["prompt"] for x in items], args.max_new_tokens, args.batch_size, device,
            bool(args.enable_thinking), do_sample=False, n_samples=1, seed=args.seed,
        )
        _apply_forced_close(model, tok, [x["prompt"] for x in items], grouped, device, budgets=fc_budgets)
    else:
        grouped = generate_batch_tri_budget(
            model, tok, [x["prompt"] for x in items], args.max_new_tokens, args.batch_size, device,
            bool(args.enable_thinking), do_sample=do_sample, temperature=args.temperature,
            top_p=args.top_p, top_k=args.top_k, n_samples=(args.n_samples if do_sample else 1), seed=args.seed,
        )
    recs = []
    for it, gens in zip(items, grouped):
        ok1s, ok2s, ok4s = [], [], []
        for gen in gens:
            ok4, _ = grade_math(gen["answer_text_4096"], it["gold"], gtask) if gen["answer_text_4096"] else (False, "")
            ok2, _ = grade_math(gen["answer_text_2048"], it["gold"], gtask) if gen["answer_text_2048"] else (False, "")
            ok1, _ = grade_math(gen["answer_text_1024"], it["gold"], gtask) if gen["answer_text_1024"] else (False, "")
            ok1s.append(float(ok1)); ok2s.append(float(ok2)); ok4s.append(float(ok4))
        recs.append(
            {
                "problem_id": it["problem_id"],
                "correct_1024": float(np.mean(ok1s)),
                "correct_2048": float(np.mean(ok2s)),
                "correct_4096": float(np.mean(ok4s)),
                "gen_tokens": float(np.mean([g["gen_tokens"] for g in gens])),
                "gen_tokens_2048": float(np.mean([g["gen_tokens_2048"] for g in gens])),
                "think_closed_1024": float(np.mean([g["think_closed_1024"] for g in gens])),
                "think_closed_2048": float(np.mean([g["think_closed_2048"] for g in gens])),
                "think_closed_4096": float(np.mean([g["think_closed_4096"] for g in gens])),
                "no_think_tag_4096": float(np.mean([g["no_think_tag_4096"] for g in gens])),
                "loop_detected": float(np.mean([g["loop_detected"] for g in gens])),
            }
        )
    with open(out_jsonl, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    return agg_tri_stats(recs, "correct")


def eval_instruction_suite(model, tok, eval_module_name: str, input_jsonl: Path, args, device: str, out_jsonl: Path) -> dict | None:
    """Evaluates official IFEval (instruction_following_eval.evaluation_lib) or IFBench if installed."""
    if not input_jsonl.exists():
        if args.require_ood_eval:
            raise FileNotFoundError(f"Required OOD benchmark file not found: {input_jsonl}")
        return None
    try:
        ev_lib = importlib.import_module(eval_module_name)
    except ImportError as exc:
        if args.require_ood_eval:
            raise ImportError(f"Required OOD evaluator package '{eval_module_name}' is not installed.") from exc
        print(f"[WARN] Skipping {eval_module_name}: package not installed.")
        return None
    inputs = ev_lib.read_prompt_list(str(input_jsonl))
    do_sample = args.mode == "sample"
    n_samp_ood = getattr(args, "n_samples_ood", 1) if do_sample else 1
    if args.mode == "forced_close":
        fc_budgets = tuple(b for b in (1024, 2048, 4096) if b <= args.max_new_tokens) or (int(args.max_new_tokens),)
        grouped = generate_batch_tri_budget(
            model, tok, [x.prompt for x in inputs], args.max_new_tokens, args.batch_size, device,
            bool(args.enable_thinking), do_sample=False, n_samples=1, seed=args.seed,
        )
        _apply_forced_close(
            model, tok, [x.prompt for x in inputs], grouped, device,
            budgets=fc_budgets, ans_reserve=512, force_suffix="\n</think>\n",
        )
    else:
        grouped = generate_batch_tri_budget(
            model, tok, [x.prompt for x in inputs], args.max_new_tokens, args.batch_size, device,
            bool(args.enable_thinking), do_sample=do_sample,
            temperature=args.temperature, top_p=args.top_p, top_k=args.top_k, n_samples=n_samp_ood, seed=args.seed,
        )
    recs = []
    for inp, gens in zip(inputs, grouped):
        r1s, r2s, r4s = [], [], []
        for gen in gens:
            r4 = ev_lib.test_instruction_following_strict(inp, {inp.prompt: gen["answer_text_4096"]}) if gen["answer_text_4096"] else None
            r2 = ev_lib.test_instruction_following_strict(inp, {inp.prompt: gen["answer_text_2048"]}) if gen["answer_text_2048"] else None
            r1 = ev_lib.test_instruction_following_strict(inp, {inp.prompt: gen["answer_text_1024"]}) if gen["answer_text_1024"] else None
            r1s.append(float(bool(r1.follow_all_instructions)) if r1 else 0.0)
            r2s.append(float(bool(r2.follow_all_instructions)) if r2 else 0.0)
            r4s.append(float(bool(r4.follow_all_instructions)) if r4 else 0.0)
        recs.append(
            {
                "problem_id": str(inp.key),
                "strict_prompt_1024": float(np.mean(r1s)),
                "strict_prompt_2048": float(np.mean(r2s)),
                "strict_prompt_4096": float(np.mean(r4s)),
                "gen_tokens": float(np.mean([g["gen_tokens"] for g in gens])),
                "gen_tokens_2048": float(np.mean([g["gen_tokens_2048"] for g in gens])),
                "think_closed_1024": float(np.mean([g["think_closed_1024"] for g in gens])),
                "think_closed_2048": float(np.mean([g["think_closed_2048"] for g in gens])),
                "think_closed_4096": float(np.mean([g["think_closed_4096"] for g in gens])),
                "no_think_tag_4096": float(np.mean([g["no_think_tag_4096"] for g in gens])),
                "loop_detected": float(np.mean([g["loop_detected"] for g in gens])),
            }
        )
    with open(out_jsonl, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    return agg_tri_stats(recs, "strict_prompt")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_id", type=str, required=True)
    ap.add_argument("--base_model", type=str, default="Qwen/Qwen3-0.6B")
    ap.add_argument("--ckpt_path", type=str, default="")
    ap.add_argument("--data_dir", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--mode", type=str, default="greedy", choices=["greedy", "sample", "forced_close"])
    ap.add_argument("--ifbench_module", type=str, default="ifbench.evaluation_lib", help="Installed IFBench evaluation module name")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--top_k", type=int, default=20)
    ap.add_argument("--n_samples", type=int, default=4, help="Avg@K samples for math suites in --mode sample")
    ap.add_argument("--n_samples_ood", type=int, default=1, help="Samples per item for OOD IFEval/IFBench (matches paper protocol n_samples_ood=1)")
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--max_new_tokens", type=int, default=4096)
    ap.add_argument("--enable_thinking", type=int, default=1)
    ap.add_argument("--require_ood_eval", action="store_true", help="Raise error instead of skipping if IFEval/IFBench deps or data are missing")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    t0 = time.time()

    tok = AutoTokenizer.from_pretrained(args.base_model)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = load_causal_lm(args.base_model, device, args.ckpt_path).eval()

    summary: dict = {"run_id": args.run_id, "base_model": args.base_model, "mode": args.mode, "enable_thinking": bool(args.enable_thinking)}
    for name, fname, gtask in (
        ("gsm8k_1319", "gsm8k_test.jsonl", "gsm8k"),
        ("math500", "math500_test.jsonl", "math"),
        ("minerva_272", "minerva_math_test.jsonl", "math"),
        ("amc23_40", "amc23_test.jsonl", "math"),
    ):
        p = args.data_dir / fname
        if p.exists():
            summary[name] = eval_math_jsonl(model, tok, p, gtask, args, device, args.out_dir / f"{name}_items.jsonl")

    ife = eval_instruction_suite(model, tok, "instruction_following_eval.evaluation_lib", args.data_dir / "ifeval_input_data.jsonl", args, device, args.out_dir / "ifeval_541_items.jsonl")
    if ife:
        summary["ifeval_541"] = ife
    ifb = eval_instruction_suite(model, tok, args.ifbench_module, args.data_dir / "IFBench_test.jsonl", args, device, args.out_dir / "ifbench_300_items.jsonl")
    if ifb:
        summary["ifbench_300"] = ifb

    summary["eval_wall_s"] = round(time.time() - t0, 2)
    summary["eval_acc_h"] = round(summary["eval_wall_s"] / 3600.0, 5)
    with open(args.out_dir / "eval_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
