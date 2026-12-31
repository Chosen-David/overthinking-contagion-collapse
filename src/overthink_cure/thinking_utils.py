"""Thinking-mode chat formatting, strict </think> parsing, and batched rollouts."""
from __future__ import annotations

import random

import numpy as np
import torch
from transformers import AutoModelForCausalLM


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_causal_lm(model_name_or_path: str, device: str, ckpt_path: str = ""):
    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map=device,
    )
    if ckpt_path:
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        model.load_state_dict(sd, strict=True)
    return model


QWEN25_THINK_SYS = (
    "You are a helpful mathematical reasoning assistant. "
    "Always wrap your internal step-by-step reasoning inside <think>...</think> tags, "
    "then provide your concise final answer after </think> with the final result in \\boxed{}."
)


def is_qwen25_prompted_think(model_name_or_tok) -> bool:
    """Detect non-native-thinking Qwen2.5-Instruct models requiring explicit <think> prompting."""
    name = getattr(model_name_or_tok, "name_or_path", str(model_name_or_tok))
    return "qwen2.5" in str(name).lower()


def format_qwen25_think(tok, prompt_text: str) -> str:
    """Exact prompted-<think> chat wrapper used for the Qwen2.5-Instruct negative control."""
    msgs = [
        {"role": "system", "content": QWEN25_THINK_SYS},
        {"role": "user", "content": prompt_text},
    ]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + "<think>\n"


def format_prompt_mode(tok, prompt_text: str, enable_thinking: bool = True, prompt_style: str = "auto") -> str:
    if enable_thinking and (prompt_style == "qwen25_think" or (prompt_style == "auto" and is_qwen25_prompted_think(tok))):
        return format_qwen25_think(tok, prompt_text)
    msgs = [{"role": "user", "content": prompt_text}]
    try:
        return tok.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return format_qwen25_think(tok, prompt_text) if enable_thinking else tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )


def detect_loop(text: str) -> bool:
    if len(text) < 200:
        return False
    tail = text[-400:]
    for span in (24, 48, 80):
        if len(tail) >= span * 3:
            pat = tail[-span:]
            if tail.count(pat) >= 3:
                return True
    return False


def get_end_think_ids(tok) -> list[int]:
    """Return the exact token-ID sequence for ``</think>`` (supports both single-token
    Qwen3 special tokens and multi-token tokenizers such as Qwen2.5)."""
    ids = tok.encode("</think>", add_special_tokens=False)
    return list(ids) if ids else []


def find_subseq(seq: list[int], subseq: list[int]) -> int:
    """Return the first start index of ``subseq`` inside ``seq``, or -1 if absent."""
    m = len(subseq)
    if m == 0 or len(seq) < m:
        return -1
    if m == 1:
        target = subseq[0]
        try:
            return seq.index(target)
        except ValueError:
            return -1
    first = subseq[0]
    limit = len(seq) - m + 1
    for i in range(limit):
        if seq[i] == first and seq[i : i + m] == subseq:
            return i
    return -1


def parse_think_output(
    tok,
    gen_ids: list[int],
    end_think_id: int | list[int],
    enable_thinking: bool = True,
    prompt_opened_think: bool = False,
) -> dict:
    """Strictly separate <think>...</think> from final answer.

    Accepts either a single token ID ``int`` or a multi-token ``list[int]`` for
    ``end_think_id`` so multi-token tokenizers (e.g., Qwen2.5) match the full
    ``</think>`` sequence instead of collapsing to the final ``>`` subtoken.
    When ``enable_thinking=True`` and ``prompt_opened_think=False`` (native Qwen3),
    responses MUST contain an explicit ``<think>`` opening before ``</think>`` to be
    graded closed; when ``prompt_opened_think=True`` (prompted Qwen2.5 where the prompt
    appends ``<think>\\n``), matching the full ``</think>`` subsequence suffices.
    """
    n_tot = len(gen_ids)
    if not enable_thinking:
        txt = tok.decode(gen_ids, skip_special_tokens=True).strip()
        return {
            "think_closed": True,
            "no_think_tag": False,
            "think_tokens": 0,
            "answer_tokens": n_tot,
            "answer_text": txt,
            "raw_text": txt,
        }
    end_seq = [end_think_id] if isinstance(end_think_id, int) else list(end_think_id)
    pos = find_subseq(gen_ids, end_seq)
    if pos != -1:
        end_pos = pos + len(end_seq)
        think_ids = gen_ids[:end_pos]
        pre_text = tok.decode(gen_ids[:pos], skip_special_tokens=False)
        if prompt_opened_think or ("<think>" in pre_text):
            ans_ids = gen_ids[end_pos:]
            return {
                "think_closed": True,
                "no_think_tag": False,
                "think_tokens": len(think_ids),
                "answer_tokens": len(ans_ids),
                "answer_text": tok.decode(ans_ids, skip_special_tokens=True).strip(),
                "raw_text": tok.decode(gen_ids, skip_special_tokens=True),
            }
    raw_text = tok.decode(gen_ids, skip_special_tokens=True)
    return {
        "think_closed": False,
        "no_think_tag": (not prompt_opened_think) and ("<think>" not in tok.decode(gen_ids, skip_special_tokens=False)),
        "think_tokens": n_tot,
        "answer_tokens": 0,
        "answer_text": "",
        "raw_text": raw_text,
    }


@torch.no_grad()
def rollout_think_batch(
    model,
    tok,
    items: list[dict],
    max_new_tokens: int,
    device: str,
    K: int = 1,
    enable_thinking: bool = True,
    temperature: float = 0.8,
    top_p: float = 0.95,
    chunk_size: int = 48,
) -> list[list[dict]]:
    """Sample K thinking-mode trajectories per prompt item."""
    model.eval()
    flat_prompts: list[str] = []
    flat_items: list[int] = []
    for ii, it in enumerate(items):
        fp = format_prompt_mode(tok, it["prompt"], enable_thinking=enable_thinking)
        for _ in range(K):
            flat_prompts.append(fp)
            flat_items.append(ii)

    eos_id, pad_id = tok.eos_token_id, tok.pad_token_id
    eos_set = set(eos_id) if isinstance(eos_id, (list, tuple)) else {eos_id}
    if pad_id is not None:
        eos_set.add(pad_id)
    prompt_opened = enable_thinking and is_qwen25_prompted_think(tok)
    end_think_ids = get_end_think_ids(tok)

    groups: list[list[dict]] = [[] for _ in range(len(items))]
    for start in range(0, len(flat_prompts), chunk_size):
        chunk = flat_prompts[start : start + chunk_size]
        enc = tok(
            chunk, return_tensors="pt", padding=True, truncation=True, max_length=640
        ).to(device)
        in_len = enc["input_ids"].shape[1]
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=(temperature > 1e-6),
            temperature=temperature if temperature > 1e-6 else None,
            top_p=top_p if temperature > 1e-6 else None,
            pad_token_id=pad_id,
            eos_token_id=eos_id,
            use_cache=True,
        )
        for j in range(len(chunk)):
            ii = flat_items[start + j]
            pm = enc["attention_mask"][j]
            p_ids = enc["input_ids"][j][pm == 1].tolist()
            raw_g = out[j, in_len:].tolist()
            n_tok = len(raw_g)
            hit_eos = False
            for idx_t, tid in enumerate(raw_g):
                if tid in eos_set:
                    n_tok = idx_t
                    hit_eos = True
                    break
            g = raw_g[:n_tok]
            parsed = parse_think_output(tok, g, end_think_ids, enable_thinking, prompt_opened_think=prompt_opened)
            groups[ii].append(
                {
                    "item": items[ii],
                    "prompt_ids": p_ids,
                    "resp_ids": g,
                    "ans_text": parsed["answer_text"],
                    "think_closed": parsed["think_closed"],
                    "think_len": parsed["think_tokens"],
                    "hit_eos": hit_eos,
                }
            )
    return groups


def summarize_step_times(times: list[float]) -> dict:
    """Steady-state latency summary dropping cold-start step 0.

    Spikes are defined as steps exceeding ``max(2.0 * P50, P50 + 5.0)`` seconds.
    """
    if not times:
        return {"n_steps": 0}
    arr = np.asarray(times, dtype=np.float64)
    steady = arr[1:] if len(arr) > 2 else arr
    p50 = float(np.percentile(steady, 50))
    p90 = float(np.percentile(steady, 90))
    p99 = float(np.percentile(steady, 99))
    mx = float(np.max(steady))
    thresh = max(2.0 * p50, p50 + 5.0)
    clean = steady[steady <= thresh]
    return {
        "n_steps": int(len(arr)),
        "p50_s": round(p50, 3),
        "clean_mean_s": round(float(np.mean(clean)) if len(clean) else p50, 3),
        "raw_mean_s": round(float(np.mean(steady)), 3),
        "p90_s": round(p90, 3),
        "p99_s": round(p99, 3),
        "max_s": round(mx, 3),
        "spike_threshold_s": round(thresh, 3),
        "n_spikes": int(len(steady) - len(clean)),
    }
