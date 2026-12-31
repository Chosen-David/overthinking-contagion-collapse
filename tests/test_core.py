"""Unit tests for rewards, strict </think> parsing, stats, and Diagnostic Identity 1."""
from __future__ import annotations

import math
import unittest

import numpy as np
import torch

from overthink_cure.diagnostics import (
    audit_decontamination,
    audit_ood_common_closed,
    compute_survival_and_16bin_hazard,
)
from overthink_cure.eval_tri_budget import _apply_forced_close, agg_tri_stats, eval_instruction_suite
from overthink_cure.rewards import (
    compute_concise_reward,
    compute_forward_kl_loss,
    compute_jsd_loss,
    compute_stop_shielded_rkl,
    grade_math,
    project_stop_shield_probs,
)
from overthink_cure.stats import (
    crossed_re_sensitivity,
    exact_mcnemar,
    holm_bonferroni,
    one_sided_non_inferiority,
    paired_bootstrap_ci,
    paired_sign_flip_permutation,
    seed_level_paired_t,
    seed_level_welch_t,
    student_t_sf,
)
from overthink_cure.thinking_utils import (
    detect_loop,
    find_subseq,
    format_prompt_mode,
    format_qwen25_think,
    get_end_think_ids,
    is_qwen25_prompted_think,
    parse_think_output,
    summarize_step_times,
)


class _DummyTok:
    def decode(self, ids, skip_special_tokens=True):
        mp = {1: "<think>", 2: "step", 3: "</think>", 4: "42"}
        return " ".join(mp.get(i, str(i)) for i in ids)


class TestOverthinkCureCore(unittest.TestCase):
    def test_sympy_and_regex_math_equivalence(self):
        self.assertTrue(grade_math(r"Answer is \boxed{2\sqrt{2}}", r"\sqrt{8}")[0])
        self.assertTrue(grade_math(r"\boxed{x = 3}", r"3")[0])
        self.assertTrue(grade_math(r"\boxed{2^3}", r"8")[0])
        self.assertTrue(grade_math(r"\boxed{\frac{4}{6}}", r"2/3")[0])
        self.assertFalse(grade_math(r"\boxed{5}", r"6")[0])

    def test_strict_think_parser_no_loophole(self):
        tok = _DummyTok()
        # Closed properly (<think> ... </think>)
        p_ok = parse_think_output(tok, [1, 2, 3, 4], end_think_id=3, enable_thinking=True)
        self.assertTrue(p_ok["think_closed"])
        self.assertFalse(p_ok["no_think_tag"])
        self.assertEqual(p_ok["answer_text"], "42")
        # Opened <think> without </think>
        p_uncl = parse_think_output(tok, [1, 2, 4], end_think_id=3, enable_thinking=True)
        self.assertFalse(p_uncl["think_closed"])
        self.assertEqual(p_uncl["answer_text"], "")
        # Stray </think> WITHOUT opening <think> -> MUST BE CLOSED=FALSE!
        p_stray = parse_think_output(tok, [2, 3, 4], end_think_id=3, enable_thinking=True)
        self.assertFalse(p_stray["think_closed"])
        self.assertTrue(p_stray["no_think_tag"])
        self.assertEqual(p_stray["answer_text"], "")
        # Omitted BOTH <think> and </think> -> MUST STILL BE CLOSED=FALSE
        p_notag = parse_think_output(tok, [2, 4], end_think_id=3, enable_thinking=True)
        self.assertFalse(p_notag["think_closed"])
        self.assertTrue(p_notag["no_think_tag"])
        self.assertEqual(p_notag["answer_text"], "")

    def test_stop_shield_prob_simplex_exact_guarantee_and_shift_invariance(self):
        """Prob-simplex Stop-Shield MUST guarantee p_tilde_T(v) >= p_S(v) even for p_S=0.80, p_T=0.01
        AND remain invariant to arbitrary additive logit shifts z_T -> z_T + c."""
        p_s = torch.tensor([[0.80, 0.10, 0.05, 0.05]])
        p_t = torch.tensor([[0.01, 0.49, 0.25, 0.25]])
        s_lg, t_lg = torch.log(p_s), torch.log(p_t)
        l_0 = compute_stop_shielded_rkl(s_lg, t_lg, shield_ids=[0], space="prob_simplex")
        l_shift = compute_stop_shielded_rkl(s_lg, t_lg + 25.0, shield_ids=[0], space="prob_simplex")
        self.assertAlmostEqual(float(l_0), float(l_shift), places=5)
        # Exact analytical check: p_tilde_T = [0.80, 0.49*(0.20/0.99), 0.25*(0.20/0.99), 0.25*(0.20/0.99)]
        p_exp = torch.tensor([[0.80, 0.49 * (0.20 / 0.99), 0.25 * (0.20 / 0.99), 0.25 * (0.20 / 0.99)]])
        rkl_exp = float((p_s * (torch.log(p_s) - torch.log(p_exp))).sum())
        self.assertAlmostEqual(float(l_0), rkl_exp, places=5)
        # Verify legacy raw_logit mode still runs
        l_raw = compute_stop_shielded_rkl(s_lg, t_lg, shield_ids=[0], boost_end_think=0.5, space="raw_logit")
        self.assertTrue(math.isfinite(float(l_raw)))

    def test_stop_shield_multi_token_overflow_excess_scaling(self):
        """Adversarial |S|>=2 overflow test: p_S=[0.70,0.20,0.05,0.05], p_T=[0.05,0.80,0.10,0.05].
        Naive proportional scaling drops p_tilde_T(0) to 0.4667 < 0.70; excess-only scaling MUST
        preserve p_tilde_T(0) >= 0.70 AND p_tilde_T(1) >= 0.20 with exact analytical RKL."""
        p_s = torch.tensor([[0.70, 0.20, 0.05, 0.05]])
        p_t = torch.tensor([[0.05, 0.80, 0.10, 0.05]])
        s_lg, t_lg = torch.log(p_s), torch.log(p_t)
        loss = compute_stop_shielded_rkl(s_lg, t_lg, shield_ids=[0, 1], space="prob_simplex", eps=1e-5)
        # Excess on S={0,1}: e = [0.0, 0.60], avail = (1 - 1e-5) - 0.90 = 0.10 - 1e-5 -> p_tilde_T(0)=0.70, p_tilde_T(1)=0.30-1e-5
        p_exp = torch.tensor([[0.70, 0.30 - 1e-5, (1e-5) * (0.10 / 0.15), (1e-5) * (0.05 / 0.15)]])
        rkl_exp = float((p_s * (torch.log(p_s) - torch.log(p_exp.clamp_min(1e-12)))).sum())
        self.assertAlmostEqual(float(loss), rkl_exp, places=4)
        # Shift invariance on |S|=2
        loss_shift = compute_stop_shielded_rkl(s_lg, t_lg + 42.0, shield_ids=[0, 1], space="prob_simplex", eps=1e-5)
        self.assertAlmostEqual(float(loss), float(loss_shift), places=5)
        # Boundary regime: sum_S p_S near 1.0 & sum_e == 0 MUST preserve sum==1.0, p_tilde>=p_S, and KL>=0!
        p_s_edge = torch.tensor([[0.99999, 0.000009, 5e-7, 5e-7]], dtype=torch.float64)
        p_t_edge = torch.tensor([[0.50, 0.000001, 0.25, 0.249999]], dtype=torch.float64)
        proj = project_stop_shield_probs(p_s_edge, p_t_edge, shield_ids=[0, 1])
        self.assertAlmostEqual(float(proj.sum()), 1.0, places=12)
        self.assertGreaterEqual(float(proj[0, 0]), float(p_s_edge[0, 0]) - 1e-12)
        self.assertGreaterEqual(float(proj[0, 1]), float(p_s_edge[0, 1]) - 1e-12)
        rkl_edge = compute_stop_shielded_rkl(torch.log(p_s_edge), torch.log(p_t_edge), shield_ids=[0, 1], space="prob_simplex")
        self.assertGreaterEqual(float(rkl_edge), 0.0)
        # Zero-excess boundary (p_T <= p_S on all v in S -> no 0/0 NaN!)
        rkl_zero_e = compute_stop_shielded_rkl(torch.log(p_s), torch.log(torch.tensor([[0.10, 0.10, 0.40, 0.40]])), shield_ids=[0, 1], space="prob_simplex")
        self.assertTrue(math.isfinite(float(rkl_zero_e)))
        self.assertGreaterEqual(float(rkl_zero_e), 0.0)
        # Default eps=1e-12 cap=(1-eps) MUST yield strictly finite KL on paper's own adversarial example!
        proj_adv = project_stop_shield_probs(p_s, p_t, shield_ids=[0, 1])
        self.assertAlmostEqual(float(proj_adv.sum()), 1.0, places=12)
        self.assertGreater(float(proj_adv[0, 2]), 0.0)
        self.assertGreater(float(proj_adv[0, 3]), 0.0)
        rkl_adv = compute_stop_shielded_rkl(s_lg, t_lg, shield_ids=[0, 1], space="prob_simplex")
        self.assertTrue(math.isfinite(float(rkl_adv)))
        self.assertGreaterEqual(float(rkl_adv), 0.0)
        # Forward KL and JSD sanity checks
        self.assertGreater(float(compute_forward_kl_loss(s_lg, t_lg)), 0.0)
        self.assertGreater(float(compute_jsd_loss(s_lg, t_lg, beta=0.5)), 0.0)
        self.assertAlmostEqual(float(compute_jsd_loss(s_lg, s_lg, beta=0.5)), 0.0, places=5)

    def test_unpaired_welch_seed_t_and_zero_se(self):
        """Verify textbook unpaired Welch two-sample t-test (no cross-algorithm seed pairing) and zero-SE None."""
        # Exact student_t_sf agrees with closed-form df=2 to 1e-9
        for t in (0.0, 0.5, 1.5, 4.302652729911275, -2.1):
            exact_df2 = 0.5 - t / (2.0 * math.sqrt(2.0 + t * t))
            self.assertAlmostEqual(student_t_sf(t, 2.0), exact_df2, places=9)
        # Zero-SE returns None instead of 0.0
        st_z = seed_level_welch_t([33.4], [50.0, 50.0, 50.0])
        self.assertTrue(st_z["zero_se"])
        self.assertIsNone(st_z["p_welch_two_sided"])
        # Exact match against 0.6B SelfSup [49.4, 51.4, 46.2] vs Step-76 NoLen [42.2, 45.4, 43.6] unpaired Welch t-test
        w_res = seed_level_welch_t([42.2, 45.4, 43.6], [49.4, 51.4, 46.2], margin_pp=3.0)
        self.assertFalse(w_res["zero_se"])
        self.assertAlmostEqual(w_res["p_welch_two_sided"], 0.05226, places=4)
        self.assertAlmostEqual(w_res["df_welch"], 3.31, places=2)
        # Frozen base reduces cleanly to exact df=2 one-sample t-test
        w_base = seed_level_welch_t([33.4], [49.4, 51.4, 46.2], margin_pp=3.0)
        self.assertTrue(w_base["is_frozen_base"])
        self.assertEqual(w_base["df_welch"], 2.0)
        self.assertAlmostEqual(w_base["p_welch_two_sided"], 0.00926, places=4)

    def test_pure_nothink_answer_only_mask_zero_think_grad(self):
        """Verify post-</think> slicing for opd_pure_nothink produces strictly zero gradient on thinking tokens."""
        from overthink_cure.rewards import compute_exact_rkl_loss
        from overthink_cure.train import kl_k3_term
        s_lg = torch.randn(10, 8, requires_grad=True)
        ref_lg = torch.randn(10, 8)
        t_ans = torch.randn(3, 8)
        tgt = torch.randint(0, 8, (10,))
        pos = 6  # tokens 0..6 are <think>...</think>; tokens 7..9 (len=3) are answer zone
        s_ans = s_lg[pos + 1 : pos + 1 + 3, :]
        ref_ans = ref_lg[pos + 1 : pos + 1 + 3, :]
        tgt_ans = tgt[pos + 1 : pos + 1 + 3]
        loss = compute_exact_rkl_loss(s_ans, t_ans) + 0.03 * kl_k3_term(s_ans, ref_ans, tgt_ans)
        loss.backward()
        self.assertEqual(float(s_lg.grad[: pos + 1].abs().sum()), 0.0)
        self.assertGreater(float(s_lg.grad[pos + 1 :].abs().sum()), 0.0)

    def test_floor_invariance_below_lmin(self):
        r0 = compute_concise_reward(0, 1536, min_floor=128, concise_bonus=0.55)
        r64 = compute_concise_reward(64, 1536, min_floor=128, concise_bonus=0.55)
        r128 = compute_concise_reward(128, 1536, min_floor=128, concise_bonus=0.55)
        r512 = compute_concise_reward(512, 1536, min_floor=128, concise_bonus=0.55)
        self.assertAlmostEqual(r0, 1.55, places=6)
        self.assertAlmostEqual(r64, 1.55, places=6)
        self.assertAlmostEqual(r128, 1.55, places=6)
        self.assertLess(r512, r128)

    def test_exact_discrete_survival_identity_diag1(self):
        """Verify Diagnostic Identity 1 exact survival-conditioned hazard identity on 200 random non-stationary processes."""
        rng = np.random.default_rng(2027)
        for _ in range(200):
            B = 12
            w = rng.uniform(0.1, 0.9)
            h_a = rng.uniform(0.0, 0.4, size=B)
            h_b = rng.uniform(0.0, 0.9, size=B)
            surv_a = np.concatenate([[1.0], np.cumprod(1.0 - h_a)])
            surv_b = np.concatenate([[1.0], np.cumprod(1.0 - h_b)])
            S_true = w * surv_a + (1.0 - w) * surv_b
            h_bar = np.array([(S_true[t - 1] - S_true[t]) / max(S_true[t - 1], 1e-15) for t in range(1, B + 1)])
            S_from_hbar = float(np.exp(np.sum(np.log(1.0 - h_bar))))
            self.assertAlmostEqual(S_true[B], S_from_hbar, places=10)

    def test_stats_null_centered_ni_and_seed_t(self):
        b = np.array([1, 0, 0, 0, 1, 0, 0, 0, 0, 0], dtype=float)
        c = np.array([1, 1, 1, 1, 1, 1, 1, 1, 0, 0], dtype=float)
        res = paired_bootstrap_ci(b, c, n_boot=1000, seed=42)
        self.assertGreater(res["p_two_sided"], 0.0)
        mc = exact_mcnemar(b, c)
        self.assertEqual(mc["b01"], 6)
        self.assertEqual(mc["b10"], 0)
        self.assertAlmostEqual(mc["p_exact"], 2.0 * (0.5 ** 6), places=6)
        adj = holm_bonferroni([0.01, 0.04, 0.03])
        self.assertEqual(adj, [0.03, 0.06, 0.06])
        # Zero-variance NI MUST return None (never fabricate p=1e-5 on 0/40 vs 0/40 ties!)
        ni_zv = one_sided_non_inferiority(np.zeros(40), np.zeros(40), margin_pp=3.0, n_boot=500)
        self.assertTrue(ni_zv["zero_variance"])
        self.assertIsNone(ni_zv["p_noninferior"])
        self.assertFalse(ni_zv["noninferior_at_005"])
        # Exact df=2 seed-level paired t-test
        st = seed_level_paired_t([22.5, 20.0, 7.5], margin_pp=3.0)
        self.assertAlmostEqual(st["p_t_two_sided"], 0.0695, places=3)

    def test_agg_tri_stats_has_avg_total_tok_alias(self):
        rec = {
            "correct_1024": 1.0, "correct_2048": 1.0, "correct_4096": 1.0,
            "think_closed_1024": 1.0, "think_closed_2048": 1.0, "think_closed_4096": 1.0,
            "gen_tokens_2048": 500.0, "gen_tokens": 500.0,
            "loop_detected": 0.0, "no_think_tag_4096": 0.0,
        }
        agg = agg_tri_stats([rec], "correct")
        self.assertIn("avg_total_tok", agg)
        self.assertEqual(agg["avg_total_tok"], agg["avg_total_tok_2048"])

    def test_step_timing_spike_threshold(self):
        st = summarize_step_times([5.0] + [0.5] * 68 + [1.289])
        self.assertEqual(st["n_spikes"], 0)

    def test_mcnemar_rejects_fractional_and_permutation_works(self):
        b = np.array([0.0, 1.0 / 3.0, 2.0 / 3.0, 0.0] * 10)
        c = np.array([2.0 / 3.0, 1.0, 1.0, 1.0 / 3.0] * 10)
        with self.assertRaises(ValueError):
            exact_mcnemar(b, c)
        perm = paired_sign_flip_permutation(b, c, n_perm=5000, seed=42)
        self.assertLess(perm["p_perm"], 0.001)

    def test_covariate_shift_decomposition_eq2(self):
        rng = np.random.default_rng(7)
        for _ in range(50):
            p0 = rng.dirichlet(np.ones(8))
            pS = rng.dirichlet(np.ones(8))
            h0 = rng.uniform(0.0, 0.5, size=8)
            hS = rng.uniform(0.0, 0.5, size=8)
            lhs = float(np.dot(pS, hS) - np.dot(p0, h0))
            rhs = float(np.dot(p0, hS - h0) + np.dot(pS - p0, hS))
            self.assertAlmostEqual(lhs, rhs, places=12)

    def test_detect_repetition_loop_char_window(self):
        clean = "The answer is 120 degrees because 2x + x + 180 = 360."
        looping = "Wait let me check again. " * 12
        self.assertFalse(detect_loop(clean))
        self.assertTrue(detect_loop(looping))

    def test_multitoken_end_think_subsequence_does_not_match_gt(self):
        """Regression test: on multi-token tokenizers (e.g., Qwen2.5 where </think> -> [10, 11, 12]
        with 12 == '>'), a stray '>' inside <think> MUST NOT prematurely close thinking."""
        class _MultiTok:
            def encode(self, text, add_special_tokens=False):
                if text == "</think>":
                    return [10, 11, 12]
                return [99]

            def decode(self, ids, skip_special_tokens=True):
                mp = {1: "<think>", 2: "x", 12: ">", 3: "0", 10: "</", 11: "think", 4: "42"}
                return "".join(mp.get(i, "?") for i in ids)

        tok = _MultiTok()
        et_ids = get_end_think_ids(tok)
        self.assertEqual(et_ids, [10, 11, 12])
        # Contains '<think> x > 0' WITHOUT '</think>' -> MUST stay unclosed!
        p_gt = parse_think_output(tok, [1, 2, 12, 3], et_ids, enable_thinking=True)
        self.assertFalse(p_gt["think_closed"])
        self.assertEqual(p_gt["answer_text"], "")
        # Contains '<think> x > 0 </think> 42' -> MUST close at exact subsequence [10, 11, 12]!
        p_ok = parse_think_output(tok, [1, 2, 12, 3, 10, 11, 12, 4], et_ids, enable_thinking=True)
        self.assertTrue(p_ok["think_closed"])
        self.assertEqual(p_ok["think_tokens"], 7)
        self.assertEqual(p_ok["answer_tokens"], 1)
        self.assertEqual(p_ok["answer_text"], "42")
        self.assertEqual(find_subseq([1, 2, 12, 3, 10, 11, 12, 4], [10, 11, 12]), 4)

    def test_percentile_ni_ci90_alignment_and_crossed_re(self):
        """Verify percentile bootstrap p_noninferior aligns strictly with ci90_pp[0] > -margin_pp
        and crossed_re_sensitivity matches exact two-way variance."""
        rng = np.random.default_rng(123)
        b = rng.binomial(1, 0.50, size=200).astype(float)
        c = rng.binomial(1, 0.55, size=200).astype(float)
        ni = one_sided_non_inferiority(b, c, margin_pp=3.0, n_boot=5000, seed=7)
        self.assertEqual(ni["noninferior_at_005"], ni["ci90_pp"][0] > -3.0)
        # Crossed-random-effects sensitivity check on synthetic 3-seed x 100-item matrix
        B = rng.binomial(1, 0.55, size=(1, 100)).astype(float) * 100.0
        C = rng.binomial(1, 0.60, size=(3, 100)).astype(float) * 100.0
        cre = crossed_re_sensitivity(B, C, margin_pp=3.0)
        self.assertEqual(cre["df_conservative"], 2.0)
        self.assertGreater(cre["se_tot_pp"], 0.0)
        self.assertTrue(0.0 <= cre["p_crossed_ni"] <= 1.0)
        # Verify 1.8 pp Welch NI field is emitted
        w = seed_level_welch_t([18.33], [19.67, 20.0, 19.67], margin_pp=3.0)
        self.assertIn("p_welch_ni_1p8", w)
        self.assertLess(w["p_welch_ni"], w["p_welch_ni_1p8"])

    def test_forced_close_helper_and_end_to_end_grpo_step(self):
        """Lightweight end-to-end regression test covering _apply_forced_close (math & OOD)
        and a real PyTorch forward/backward optimizer step through do_grpo_backward."""
        from overthink_cure.train import do_grpo_backward

        class _TinyLM(torch.nn.Module):
            def __init__(self, vocab: int = 16, dim: int = 8):
                super().__init__()
                self.emb = torch.nn.Embedding(vocab, dim)
                self.head = torch.nn.Linear(dim, vocab)

            def forward(self, input_ids, use_cache=False):
                logits = self.head(self.emb(input_ids))
                return type("Out", (), {"logits": logits})()

            def generate(self, input_ids, max_new_tokens=4, **kwargs):
                extra = torch.full((input_ids.shape[0], 2), 4, dtype=torch.long, device=input_ids.device)
                return torch.cat([input_ids, extra], dim=1)

        class _FakeTok:
            pad_token_id = 0
            eos_token_id = 9

            def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True):
                return msgs[0]["content"]

            def encode(self, text, add_special_tokens=False):
                return [1, 2, 3]

            def decode(self, ids, skip_special_tokens=True):
                return "FINAL_ANS" if ids == [4, 4] else "thought"

        lm = _TinyLM()
        ref = _TinyLM()
        tok = _FakeTok()
        grouped = [[{"gen_ids": [1, 2, 3], "think_closed_1024": False, "think_closed_2048": False,
                     "answer_text_1024": "", "answer_text_2048": ""}]]
        _apply_forced_close(lm, tok, ["Follow this instruction."], grouped, device="cpu",
                            budgets=(1024, 2048), ans_reserve=512, force_suffix="\n</think>\n")
        self.assertTrue(grouped[0][0]["think_closed_2048"])
        self.assertEqual(grouped[0][0]["answer_text_2048"], "FINAL_ANS")

        # Real PyTorch optimizer step via do_grpo_backward
        opt = torch.optim.AdamW(lm.parameters(), lr=1e-3)
        cost = {"student_update_s": 0.0, "grad_update_tokens": 0}
        w_before = lm.head.weight.detach().clone()
        opt.zero_grad()
        loss_val = do_grpo_backward(
            lm, ref,
            [({"prompt_ids": [1, 2, 3], "resp_ids": [4, 5, 6, 7]}, 1.0)],
            device="cpu", cost=cost, beta_kl=0.03,
        )
        opt.step()
        self.assertTrue(math.isfinite(loss_val))
        self.assertEqual(cost["grad_update_tokens"], 4)
        self.assertGreater(float((lm.head.weight.detach() - w_before).abs().sum().item()), 0.0)

    def test_qwen25_prompt_wrapper_and_parser(self):
        """Regression test: Qwen2.5-Instruct negative control MUST wrap prompts with
        QWEN25_THINK_SYS + '<think>\\n' and grade closed upon full multi-token '</think>'."""
        class _Qwen25Tok:
            name_or_path = "Qwen/Qwen2.5-1.5B-Instruct"

            def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
                return "|".join(f"{m['role']}:{m['content']}" for m in msgs) + "|assistant:"

            def encode(self, text, add_special_tokens=False):
                return [10, 11, 12] if text == "</think>" else [2]

            def decode(self, ids, skip_special_tokens=True):
                mp = {2: "step", 10: "</", 11: "think", 12: ">", 4: "\\boxed{7}"}
                return "".join(mp.get(i, "") for i in ids)

        tok = _Qwen25Tok()
        self.assertTrue(is_qwen25_prompted_think(tok))
        wrapped = format_prompt_mode(tok, "Solve 3+4", enable_thinking=True)
        self.assertTrue(wrapped.endswith("<think>\n"))
        self.assertEqual(wrapped, format_qwen25_think(tok, "Solve 3+4"))
        # Since prompt already opened '<think>\n', full [10,11,12] closes cleanly (stray '>' [12] does NOT!)
        p_ok = parse_think_output(tok, [2, 10, 11, 12, 4], [10, 11, 12], enable_thinking=True, prompt_opened_think=True)
        self.assertTrue(p_ok["think_closed"])
        self.assertEqual(p_ok["answer_text"], "\\boxed{7}")
        p_gt = parse_think_output(tok, [2, 12, 4], [10, 11, 12], enable_thinking=True, prompt_opened_think=True)
        self.assertFalse(p_gt["think_closed"])

    def test_crossed_re_nonnegative_floor_and_large_mcnemar(self):
        """Verify non-negative variance clamping prevents SE_tot < max(SE_item, SE_seed)
        AND log-space McNemar handles m=1500 discordant pairs without 0.5**m underflow."""
        rng = np.random.default_rng(99)
        for _ in range(25):
            B = rng.binomial(1, 0.4, size=(3, 40)).astype(float) * 100.0
            C = rng.binomial(1, 0.5, size=(3, 40)).astype(float) * 100.0
            cre = crossed_re_sensitivity(B, C, margin_pp=3.0)
            self.assertGreaterEqual(cre["se_tot_pp"] + 1e-9, max(cre["se_item_pp"], cre["se_seed_pp"]))
        # m = 1500 discordant pairs (>1075 float64 underflow limit for 0.5**m!)
        b_big = np.array([0] * 800 + [1] * 700, dtype=float)
        c_big = np.array([1] * 800 + [0] * 700, dtype=float)
        mc = exact_mcnemar(b_big, c_big)
        self.assertEqual(mc["b01"], 800)
        self.assertEqual(mc["b10"], 700)
        self.assertTrue(0.0 < mc["p_exact"] < 0.02)

    def test_diagnostics_ood_decomposition_and_decontam(self):
        """Verify exact principal-stratum additive identity, survival bins, and 13-gram decontam."""
        base_rows = {
            "0": {"think_closed_2048": 1, "strict_prompt_2048": 1},
            "1": {"think_closed_2048": 1, "strict_prompt_2048": 1},
            "2": {"think_closed_2048": 1, "strict_prompt_2048": 0},
            "3": {"think_closed_2048": 0, "strict_prompt_2048": 0},
        }
        cand_rows = {
            "0": {"think_closed_2048": 1, "strict_prompt_2048": 1},
            "1": {"think_closed_2048": 0, "strict_prompt_2048": 0},
            "2": {"think_closed_2048": 1, "strict_prompt_2048": 1},
            "3": {"think_closed_2048": 1, "strict_prompt_2048": 1},
        }
        res = audit_ood_common_closed(base_rows, cand_rows, n_boot=500, seed=42)
        self.assertAlmostEqual(
            res["decomp_inter_pp"] + res["decomp_trunc_loss_pp"] + res["decomp_new_closed_pp"],
            res["delta_tot_pp"],
            places=2,
        )
        surv = compute_survival_and_16bin_hazard([200, 1500, 2048], [True, True, False])
        self.assertEqual(len(surv["bins"]), 16)
        dec = audit_decontamination(
            ["Find the exact value of x plus y for any positive integer z in the set"],
            ["Compute the area of a triangle with base three and height four units"],
            ngram=13,
        )
        self.assertEqual(dec["exact_match_hits"], 0)
        self.assertEqual(dec["ngram_hits"], 0)

    def test_forced_close_4096_updates_gen_tokens_and_uncapped(self):
        """Regression test [B4]: _apply_forced_close MUST support @4096 without hard-capping
        at 2048 and MUST update gen_tokens_2048 and gen_tokens after forced answer decoding."""
        from overthink_cure.eval_tri_budget import _apply_forced_close

        class _DummyTok:
            pad_token_id = 0
            eos_token_id = 2

            def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True):
                return msgs[0]["content"] + "\n<think>\n"

            def encode(self, text, add_special_tokens=False):
                # Return length proportional to words so 3500-token prefix is preserved intact
                return [5] * max(1, len(text.split()))

            def decode(self, ids, skip_special_tokens=False):
                return " ".join(["w"] * len(ids))

        class _DummyModel:
            def __init__(self):
                self.seen_input_lens = []

            def generate(self, input_ids, max_new_tokens=128, **kw):
                self.seen_input_lens.append(int(input_ids.shape[1]))
                # Include 8 content tokens + 2 trailing EOS/PAD tokens to verify EOS/PAD stripping
                ans = torch.tensor([[7, 7, 7, 7, 7, 7, 7, 7, 2, 0]], dtype=torch.long)
                return torch.cat([input_ids, ans], dim=1)

        tok = _DummyTok()
        mdl = _DummyModel()
        grouped = [[{
            "gen_ids": [5] * 4096,
            "gen_tokens": 4096,
            "gen_tokens_2048": 2048,
            "think_closed_1024": False,
            "think_closed_2048": False,
            "think_closed_4096": False,
            "answer_text_1024": "",
            "answer_text_2048": "",
            "answer_text_4096": "",
        }]]
        _apply_forced_close(mdl, tok, ["Solve x"], grouped, "cpu", budgets=(1024, 2048, 4096), ans_reserve=512, force_suffix="\n</think>\n")
        g = grouped[0][0]
        self.assertTrue(g["think_closed_1024"] and g["think_closed_2048"] and g["think_closed_4096"])
        self.assertTrue(bool(g["answer_text_4096"]))
        # Must preserve >2048 prefix tokens at budget=4096 (think_cap = 4096 - 512 = 3584)
        self.assertGreater(max(mdl.seen_input_lens), 3000)
        # Token accounting MUST update from raw 2048/4096 to prefix + suffix + 10 answer tokens
        self.assertLess(g["gen_tokens_2048"], 2048)
        self.assertLess(g["gen_tokens"], 4096)

    def test_train_all_19_methods_in_cli_and_source_routing(self):
        """Regression test: every declared --method in train.py MUST be explicitly handled
        (no silent fallthrough to an unrouted branch)."""
        import pathlib
        import re

        src = (pathlib.Path(__file__).resolve().parents[1] / "src" / "overthink_cure" / "train.py").read_text()
        m = re.search(r"choices=\[(.*?)\]", src, re.S)
        self.assertIsNotNone(m)
        methods = re.findall(r'"([a-z0-9_]+)"', m.group(1))
        self.assertEqual(len(methods), 19)
        for meth in methods:
            # Every method must appear at least twice: once in choices=[...] and at least once in routing logic
            self.assertGreaterEqual(src.count(f'"{meth}"'), 2, f"Unrouted method in train.py: {meth}")

    def test_diagnostics_cli_survival(self):
        """Regression test: diagnostics.py exposes a runnable CLI entrypoint."""
        import io
        import json
        import tempfile
        from contextlib import redirect_stdout
        from overthink_cure.diagnostics import main as diag_main

        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as tf:
            tf.write(json.dumps({"think_tokens": 300, "think_closed_2048": True}) + "\n")
            tf.write(json.dumps({"think_tokens": 2048, "think_closed_2048": False}) + "\n")
            tmp_p = tf.name
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = diag_main(["survival", "--items_jsonl", tmp_p])
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertEqual(len(out["bins"]), 16)
        import os
        os.unlink(tmp_p)

        # Also test ood_common_closed CLI subcommand end-to-end (regression for dropped invalid budget arg)
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as bf, \
             tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as cf:
            for pid, cl, ok in [("0", 1, 1), ("1", 1, 0), ("2", 0, 0)]:
                bf.write(json.dumps({"problem_id": pid, "think_closed_2048": cl, "strict_prompt_2048": ok}) + "\n")
                cf.write(json.dumps({"problem_id": pid, "think_closed_2048": 1, "strict_prompt_2048": ok}) + "\n")
            bp, cp = bf.name, cf.name
        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            rc2 = diag_main(["ood_common_closed", "--base_jsonl", bp, "--cand_jsonl", cp, "--n_boot", "200"])
        self.assertEqual(rc2, 0)
        out2 = json.loads(buf2.getvalue())
        self.assertIn("delta_tot_pp", out2)
        os.unlink(bp); os.unlink(cp)


if __name__ == "__main__":
    unittest.main()
