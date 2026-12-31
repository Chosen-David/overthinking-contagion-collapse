#!/usr/bin/env bash
set -euo pipefail

DATA_DIR="${DATA_DIR:-./data}"
OUT_DIR="${OUT_DIR:-./outputs}"
TRAIN_DATA="${DATA_DIR}/math_train_pool.jsonl"
BENCH_DIR="${DATA_DIR}/benchmarks"

export PYTHONPATH="$(cd "$(dirname "$0")/.." && pwd)/src:${PYTHONPATH:-}"

# 1. Unit tests (SymPy equivalence, strict </think> parser, Diagnostic Identity 1, stats)
python3 -m unittest discover -s "$(cd "$(dirname "$0")/.." && pwd)/tests" -v

# 2. Train compressed 4B teacher FIRST (1h Budget-GRPO at 4e-6, then +1h StrongConcise-4B at 5e-6)
python3 -m overthink_cure.train \
  --run_id "budget_grpo_4b_s42" --method budget_grpo \
  --student_model Qwen/Qwen3-4B --train_data "${TRAIN_DATA}" \
  --seed 42 --budget_sec 3600 --batch_prompts 4 --group_size 4 \
  --base_lr 4e-6 --min_lr 8e-7 --lr_schedule wallclock --grad_checkpointing \
  --out_dir "${OUT_DIR}/train" --ckpt_dir "${OUT_DIR}/ckpts"
python3 -m overthink_cure.eval_tri_budget \
  --run_id "budget_grpo_4b_s42" --base_model Qwen/Qwen3-4B \
  --ckpt_path "${OUT_DIR}/ckpts/budget_grpo_4b_s42.pt" --data_dir "${BENCH_DIR}" \
  --out_dir "${OUT_DIR}/eval/budget_grpo_4b_s42" --mode greedy

python3 -m overthink_cure.train \
  --run_id "strong_concise_4b_s42" --method budget_grpo \
  --student_model Qwen/Qwen3-4B --init_ckpt "${OUT_DIR}/ckpts/budget_grpo_4b_s42.pt" \
  --train_data "${TRAIN_DATA}" --seed 42 --budget_sec 3600 --batch_prompts 4 --group_size 4 \
  --base_lr 5e-6 --min_lr 8e-7 --beta_kl 0.02 --concise_bonus 0.90 --unclosed_penalty -0.65 \
  --min_think_floor 64 --lr_schedule wallclock --grad_checkpointing \
  --out_dir "${OUT_DIR}/train" --ckpt_dir "${OUT_DIR}/ckpts"
python3 -m overthink_cure.eval_tri_budget \
  --run_id "strong_concise_4b_s42" --base_model Qwen/Qwen3-4B \
  --ckpt_path "${OUT_DIR}/ckpts/strong_concise_4b_s42.pt" --data_dir "${BENCH_DIR}" \
  --out_dir "${OUT_DIR}/eval/strong_concise_4b_s42" --mode greedy

# 3. Multi-seed confirmation on Qwen3-0.6B (Budget-GRPO, SelfSup-Budget-GRPO, Vanilla-GRPO)
for SEED in 777 1024 3407; do
  for METHOD in budget_grpo selfsup_maj_grpo vanilla_grpo_nolen; do
    LR="8e-6"
    [ "$METHOD" = "selfsup_maj_grpo" ] && LR="7e-6"
    RID="${METHOD}_0p6b_s${SEED}"
    python3 -m overthink_cure.train \
      --run_id "${RID}" --method "${METHOD}" \
      --student_model Qwen/Qwen3-0.6B --train_data "${TRAIN_DATA}" \
      --seed "${SEED}" --budget_sec 3600 \
      --batch_prompts 8 --group_size 6 --base_lr "${LR}" --min_lr 1.5e-6 \
      --out_dir "${OUT_DIR}/train" --ckpt_dir "${OUT_DIR}/ckpts"

    python3 -m overthink_cure.eval_tri_budget \
      --run_id "${RID}" --base_model Qwen/Qwen3-0.6B \
      --ckpt_path "${OUT_DIR}/ckpts/${RID}.pt" --data_dir "${BENCH_DIR}" \
      --out_dir "${OUT_DIR}/eval/${RID}" --mode greedy

    python3 -m overthink_cure.eval_tri_budget \
      --run_id "${RID}_samp4" --base_model Qwen/Qwen3-0.6B \
      --ckpt_path "${OUT_DIR}/ckpts/${RID}.pt" --data_dir "${BENCH_DIR}" \
      --out_dir "${OUT_DIR}/eval_samp/${RID}" --mode sample \
      --temperature 0.6 --top_p 0.95 --top_k 20 --n_samples 4
  done
done

# 4. Published RL baselines, A_dead=0 ablation, & exact 76-step 3-seed SelfSup NoLen TTRL
for METHOD in dr_grpo arora_zanette thinkprune; do
  RID="${METHOD}_0p6b_s42"
  python3 -m overthink_cure.train \
    --run_id "${RID}" --method "${METHOD}" \
    --student_model Qwen/Qwen3-0.6B --train_data "${TRAIN_DATA}" \
    --seed 42 --budget_sec 3600 --base_lr 8e-6 --min_lr 1.5e-6 \
    --out_dir "${OUT_DIR}/train" --ckpt_dir "${OUT_DIR}/ckpts"
  python3 -m overthink_cure.eval_tri_budget \
    --run_id "${RID}" --base_model Qwen/Qwen3-0.6B \
    --ckpt_path "${OUT_DIR}/ckpts/${RID}.pt" --data_dir "${BENCH_DIR}" \
    --out_dir "${OUT_DIR}/eval/${RID}" --mode greedy
done

# Step-matched (76-step) A_dead=0 ablation
python3 -m overthink_cure.train \
  --run_id "budget_grpo_adead0_step76_0p6b_s42" --method budget_grpo \
  --student_model Qwen/Qwen3-0.6B --train_data "${TRAIN_DATA}" \
  --seed 42 --exact_steps 76 --base_lr 8e-6 --min_lr 1.5e-6 --dead_group_adv 0.0 \
  --out_dir "${OUT_DIR}/train" --ckpt_dir "${OUT_DIR}/ckpts"
python3 -m overthink_cure.eval_tri_budget \
  --run_id "budget_grpo_adead0_step76_0p6b_s42" --base_model Qwen/Qwen3-0.6B \
  --ckpt_path "${OUT_DIR}/ckpts/budget_grpo_adead0_step76_0p6b_s42.pt" --data_dir "${BENCH_DIR}" \
  --out_dir "${OUT_DIR}/eval/budget_grpo_adead0_step76_0p6b_s42" --mode greedy

# Exact 76-step 3-seed SelfSup NoLen TTRL (matched to 76-step SelfSup-Budget-GRPO)
for SEED in 777 1024 3407; do
  RID="selfsup_nolen_step76_0p6b_s${SEED}"
  python3 -m overthink_cure.train \
    --run_id "${RID}" --method selfsup_nolen_ttrl \
    --student_model Qwen/Qwen3-0.6B --train_data "${TRAIN_DATA}" \
    --seed "${SEED}" --exact_steps 76 --base_lr 7e-6 --min_lr 1.5e-6 \
    --out_dir "${OUT_DIR}/train" --ckpt_dir "${OUT_DIR}/ckpts"
  python3 -m overthink_cure.eval_tri_budget \
    --run_id "${RID}" --base_model Qwen/Qwen3-0.6B \
    --ckpt_path "${OUT_DIR}/ckpts/${RID}.pt" --data_dir "${BENCH_DIR}" \
    --out_dir "${OUT_DIR}/eval/${RID}" --mode greedy
done

# Base 0.6B inference controls (Greedy, NoThink, Forced-</think>, Samp@4)
python3 -m overthink_cure.eval_tri_budget \
  --run_id "base_0p6b_greedy" --base_model Qwen/Qwen3-0.6B \
  --data_dir "${BENCH_DIR}" --out_dir "${OUT_DIR}/eval/base_0p6b_greedy" --mode greedy

python3 -m overthink_cure.eval_tri_budget \
  --run_id "base_0p6b_nothink" --base_model Qwen/Qwen3-0.6B \
  --data_dir "${BENCH_DIR}" --out_dir "${OUT_DIR}/eval/base_0p6b_nothink" \
  --mode greedy --enable_thinking 0

python3 -m overthink_cure.eval_tri_budget \
  --run_id "base_0p6b_forced_close" --base_model Qwen/Qwen3-0.6B \
  --data_dir "${BENCH_DIR}" --out_dir "${OUT_DIR}/eval/base_0p6b_forced_close" \
  --mode forced_close

python3 -m overthink_cure.eval_tri_budget \
  --run_id "base_0p6b_samp4" --base_model Qwen/Qwen3-0.6B \
  --data_dir "${BENCH_DIR}" --out_dir "${OUT_DIR}/eval_samp/base_0p6b" \
  --mode sample --temperature 0.6 --top_p 0.95 --top_k 20 --n_samples 4 --n_samples_ood 1

# Step-matched (76-step) L_min=0 ablation & full 76-step Budget-GRPO parity control
for SPEC in "budget_grpo_full_step76_0p6b_s42:128" "budget_grpo_lmin0_step76_0p6b_s42:0"; do
  RID="${SPEC%%:*}"
  FLOOR="${SPEC##*:}"
  python3 -m overthink_cure.train \
    --run_id "${RID}" --method budget_grpo \
    --student_model Qwen/Qwen3-0.6B --train_data "${TRAIN_DATA}" \
    --seed 42 --exact_steps 76 --base_lr 8e-6 --min_lr 1.5e-6 --min_think_floor "${FLOOR}" \
    --out_dir "${OUT_DIR}/train" --ckpt_dir "${OUT_DIR}/ckpts"
  python3 -m overthink_cure.eval_tri_budget \
    --run_id "${RID}" --base_model Qwen/Qwen3-0.6B \
    --ckpt_path "${OUT_DIR}/ckpts/${RID}.pt" --data_dir "${BENCH_DIR}" \
    --out_dir "${OUT_DIR}/eval/${RID}" --mode greedy
done

for METHOD in opd_exact_rkl opd_forward_kl opd_jsd opd_closed_filtered opd_sr opd_stop_shield opd_budget_shaped opd_pure_nothink opd_nothink_hybrid; do
  RID="${METHOD}_0p6b_s42"
  EXTRA=""
  [ "$METHOD" = "opd_stop_shield" ] && EXTRA="--stop_shield_space prob_simplex"
  python3 -m overthink_cure.train \
    --run_id "${RID}" --method "${METHOD}" \
    --student_model Qwen/Qwen3-0.6B --teacher_model Qwen/Qwen3-4B \
    --train_data "${TRAIN_DATA}" --seed 42 --budget_sec 3600 \
    --base_lr 8e-6 --min_lr 1.5e-6 --beta_kl 0.03 ${EXTRA} \
    --out_dir "${OUT_DIR}/train" --ckpt_dir "${OUT_DIR}/ckpts"
  python3 -m overthink_cure.eval_tri_budget \
    --run_id "${RID}" --base_model Qwen/Qwen3-0.6B \
    --ckpt_path "${OUT_DIR}/ckpts/${RID}.pt" --data_dir "${BENCH_DIR}" \
    --out_dir "${OUT_DIR}/eval/${RID}" --mode greedy
done

# Extended duration (+1h -> 2h), extended horizon (L_max=2560), and LR/KL damping (0.5h) controls
python3 -m overthink_cure.train \
  --run_id "opd_exact_rkl_2h_0p6b_s42" --method opd_exact_rkl \
  --student_model Qwen/Qwen3-0.6B --init_ckpt "${OUT_DIR}/ckpts/opd_exact_rkl_0p6b_s42.pt" \
  --teacher_model Qwen/Qwen3-4B --train_data "${TRAIN_DATA}" --seed 42 \
  --budget_sec 3600 --base_lr 6e-6 --min_lr 1.5e-6 --beta_kl 0.03 \
  --out_dir "${OUT_DIR}/train" --ckpt_dir "${OUT_DIR}/ckpts"
python3 -m overthink_cure.eval_tri_budget \
  --run_id "opd_exact_rkl_2h_0p6b_s42" --base_model Qwen/Qwen3-0.6B \
  --ckpt_path "${OUT_DIR}/ckpts/opd_exact_rkl_2h_0p6b_s42.pt" --data_dir "${BENCH_DIR}" \
  --out_dir "${OUT_DIR}/eval/opd_exact_rkl_2h_0p6b_s42" --mode greedy

python3 -m overthink_cure.train \
  --run_id "opd_exact_rkl_lmax2560_0p6b_s42" --method opd_exact_rkl \
  --student_model Qwen/Qwen3-0.6B --teacher_model Qwen/Qwen3-4B \
  --train_data "${TRAIN_DATA}" --seed 42 --budget_sec 3600 --rollout_max_tokens 2560 \
  --base_lr 8e-6 --min_lr 1.5e-6 --beta_kl 0.03 \
  --out_dir "${OUT_DIR}/train" --ckpt_dir "${OUT_DIR}/ckpts"
python3 -m overthink_cure.eval_tri_budget \
  --run_id "opd_exact_rkl_lmax2560_0p6b_s42" --base_model Qwen/Qwen3-0.6B \
  --ckpt_path "${OUT_DIR}/ckpts/opd_exact_rkl_lmax2560_0p6b_s42.pt" --data_dir "${BENCH_DIR}" \
  --out_dir "${OUT_DIR}/eval/opd_exact_rkl_lmax2560_0p6b_s42" --mode greedy

python3 -m overthink_cure.train \
  --run_id "opd_exact_rkl_lr2e6_kl010_0p5h_0p6b_s42" --method opd_exact_rkl \
  --student_model Qwen/Qwen3-0.6B --teacher_model Qwen/Qwen3-4B \
  --train_data "${TRAIN_DATA}" --seed 42 --budget_sec 1800 \
  --base_lr 2e-6 --min_lr 5e-7 --beta_kl 0.10 \
  --out_dir "${OUT_DIR}/train" --ckpt_dir "${OUT_DIR}/ckpts"
python3 -m overthink_cure.eval_tri_budget \
  --run_id "opd_exact_rkl_lr2e6_kl010_0p5h_0p6b_s42" --base_model Qwen/Qwen3-0.6B \
  --ckpt_path "${OUT_DIR}/ckpts/opd_exact_rkl_lr2e6_kl010_0p5h_0p6b_s42.pt" --data_dir "${BENCH_DIR}" \
  --out_dir "${OUT_DIR}/eval/opd_exact_rkl_lr2e6_kl010_0p5h_0p6b_s42" --mode greedy

python3 -m overthink_cure.eval_tri_budget \
  --run_id "opd_exact_rkl_0p6b_samp4" --base_model Qwen/Qwen3-0.6B \
  --ckpt_path "${OUT_DIR}/ckpts/opd_exact_rkl_0p6b_s42.pt" --data_dir "${BENCH_DIR}" \
  --out_dir "${OUT_DIR}/eval_samp/opd_exact_rkl_0p6b" \
  --mode sample --temperature 0.6 --top_p 0.95 --top_k 20 --n_samples 4 --n_samples_ood 1

python3 -m overthink_cure.eval_tri_budget \
  --run_id "opd_exact_rkl_0p6b_forced_close" --base_model Qwen/Qwen3-0.6B \
  --ckpt_path "${OUT_DIR}/ckpts/opd_exact_rkl_0p6b_s42.pt" --data_dir "${BENCH_DIR}" \
  --out_dir "${OUT_DIR}/eval/opd_exact_rkl_0p6b_forced_close" --mode forced_close

# Relay-OPD (KL-anchored variant; pass --beta_kl 0.0 for unanchored ablation)
python3 -m overthink_cure.train \
  --run_id "opd_relay_0p6b_s42" --method opd_relay \
  --student_model Qwen/Qwen3-0.6B --teacher_model Qwen/Qwen3-4B \
  --train_data "${TRAIN_DATA}" --seed 42 --budget_sec 3600 --batch_prompts 4 \
  --base_lr 8e-6 --min_lr 1.5e-6 --beta_kl 0.03 \
  --out_dir "${OUT_DIR}/train" --ckpt_dir "${OUT_DIR}/ckpts"
python3 -m overthink_cure.eval_tri_budget \
  --run_id "opd_relay_0p6b_s42" --base_model Qwen/Qwen3-0.6B \
  --ckpt_path "${OUT_DIR}/ckpts/opd_relay_0p6b_s42.pt" --data_dir "${BENCH_DIR}" \
  --out_dir "${OUT_DIR}/eval/opd_relay_0p6b_s42" --mode greedy
python3 -m overthink_cure.eval_tri_budget \
  --run_id "opd_relay_0p6b_samp4" --base_model Qwen/Qwen3-0.6B \
  --ckpt_path "${OUT_DIR}/ckpts/opd_relay_0p6b_s42.pt" --data_dir "${BENCH_DIR}" \
  --out_dir "${OUT_DIR}/eval_samp/opd_relay_0p6b" \
  --mode sample --temperature 0.6 --top_p 0.95 --top_k 20 --n_samples 4 --n_samples_ood 1
python3 -m overthink_cure.eval_tri_budget \
  --run_id "opd_relay_0p6b_forced_close" --base_model Qwen/Qwen3-0.6B \
  --ckpt_path "${OUT_DIR}/ckpts/opd_relay_0p6b_s42.pt" --data_dir "${BENCH_DIR}" \
  --out_dir "${OUT_DIR}/eval/opd_relay_0p6b_forced_close" --mode forced_close

# Compressed-4B Teacher OPD (1h & 2h StrongConcise-4B) & Concise-4B SFT
for METHOD in opd_exact_rkl sft_concise; do
  RID="concise4b_${METHOD}_0p6b_s42"
  python3 -m overthink_cure.train \
    --run_id "${RID}" --method "${METHOD}" \
    --student_model Qwen/Qwen3-0.6B --teacher_model Qwen/Qwen3-4B \
    --teacher_ckpt "${OUT_DIR}/ckpts/budget_grpo_4b_s42.pt" \
    --train_data "${TRAIN_DATA}" --seed 42 --budget_sec 3600 \
    --base_lr 8e-6 --min_lr 1.5e-6 --beta_kl 0.03 \
    --out_dir "${OUT_DIR}/train" --ckpt_dir "${OUT_DIR}/ckpts"
  python3 -m overthink_cure.eval_tri_budget \
    --run_id "${RID}" --base_model Qwen/Qwen3-0.6B \
    --ckpt_path "${OUT_DIR}/ckpts/${RID}.pt" --data_dir "${BENCH_DIR}" \
    --out_dir "${OUT_DIR}/eval/${RID}" --mode greedy
done

python3 -m overthink_cure.train \
  --run_id "strong_concise4b_opd_0p6b_s42" --method opd_exact_rkl \
  --student_model Qwen/Qwen3-0.6B --teacher_model Qwen/Qwen3-4B \
  --teacher_ckpt "${OUT_DIR}/ckpts/strong_concise_4b_s42.pt" \
  --train_data "${TRAIN_DATA}" --seed 42 --budget_sec 3600 \
  --base_lr 8e-6 --min_lr 1.5e-6 --beta_kl 0.03 \
  --out_dir "${OUT_DIR}/train" --ckpt_dir "${OUT_DIR}/ckpts"
python3 -m overthink_cure.eval_tri_budget \
  --run_id "strong_concise4b_opd_0p6b_s42" --base_model Qwen/Qwen3-0.6B \
  --ckpt_path "${OUT_DIR}/ckpts/strong_concise4b_opd_0p6b_s42.pt" --data_dir "${BENCH_DIR}" \
  --out_dir "${OUT_DIR}/eval/strong_concise4b_opd_0p6b_s42" --mode greedy

# 5. Cross-scale confirmation on Qwen3-1.7B (Base NoThink/Forced, 8B->1.7B, RL, SelfSup, Arora/ThinkPrune)
python3 -m overthink_cure.eval_tri_budget \
  --run_id "base_1p7b_nothink" --base_model Qwen/Qwen3-1.7B \
  --data_dir "${BENCH_DIR}" --out_dir "${OUT_DIR}/eval/base_1p7b_nothink" \
  --mode greedy --enable_thinking 0
python3 -m overthink_cure.eval_tri_budget \
  --run_id "base_1p7b_forced_close" --base_model Qwen/Qwen3-1.7B \
  --data_dir "${BENCH_DIR}" --out_dir "${OUT_DIR}/eval/base_1p7b_forced_close" --mode forced_close

python3 -m overthink_cure.train \
  --run_id "opd_8b_to_1p7b_s42" --method opd_exact_rkl \
  --student_model Qwen/Qwen3-1.7B --teacher_model Qwen/Qwen3-8B \
  --train_data "${TRAIN_DATA}" --seed 42 --budget_sec 3600 \
  --batch_prompts 6 --group_size 4 --base_lr 6e-6 --min_lr 1e-6 --beta_kl 0.03 \
  --out_dir "${OUT_DIR}/train" --ckpt_dir "${OUT_DIR}/ckpts"
python3 -m overthink_cure.eval_tri_budget \
  --run_id "opd_8b_to_1p7b_s42" --base_model Qwen/Qwen3-1.7B \
  --ckpt_path "${OUT_DIR}/ckpts/opd_8b_to_1p7b_s42.pt" --data_dir "${BENCH_DIR}" \
  --out_dir "${OUT_DIR}/eval/opd_8b_to_1p7b_s42" --mode greedy

for SEED in 777 1024 3407; do
  for METHOD in budget_grpo vanilla_grpo_nolen; do
    RID="${METHOD}_1p7b_s${SEED}"
    python3 -m overthink_cure.train \
      --run_id "${RID}" --method "${METHOD}" \
      --student_model Qwen/Qwen3-1.7B --train_data "${TRAIN_DATA}" \
      --seed "${SEED}" --budget_sec 3600 \
      --batch_prompts 6 --group_size 4 --base_lr 6e-6 --min_lr 1e-6 \
      --out_dir "${OUT_DIR}/train" --ckpt_dir "${OUT_DIR}/ckpts"
    python3 -m overthink_cure.eval_tri_budget \
      --run_id "${RID}" --base_model Qwen/Qwen3-1.7B \
      --ckpt_path "${OUT_DIR}/ckpts/${RID}.pt" --data_dir "${BENCH_DIR}" \
      --out_dir "${OUT_DIR}/eval/${RID}" --mode greedy
  done
done

for METHOD in arora_zanette thinkprune selfsup_maj_grpo selfsup_nolen_ttrl opd_exact_rkl opd_sr; do
  RID="${METHOD}_1p7b_s42"
  LR="6e-6"
  [ "$METHOD" = "selfsup_maj_grpo" ] || [ "$METHOD" = "selfsup_nolen_ttrl" ] && LR="5e-6"
  python3 -m overthink_cure.train \
    --run_id "${RID}" --method "${METHOD}" \
    --student_model Qwen/Qwen3-1.7B --teacher_model Qwen/Qwen3-4B \
    --train_data "${TRAIN_DATA}" --seed 42 --budget_sec 3600 \
    --batch_prompts 6 --group_size 4 --base_lr "${LR}" --min_lr 1e-6 --beta_kl 0.03 \
    --out_dir "${OUT_DIR}/train" --ckpt_dir "${OUT_DIR}/ckpts"
  python3 -m overthink_cure.eval_tri_budget \
    --run_id "${RID}" --base_model Qwen/Qwen3-1.7B \
    --ckpt_path "${OUT_DIR}/ckpts/${RID}.pt" --data_dir "${BENCH_DIR}" \
    --out_dir "${OUT_DIR}/eval/${RID}" --mode greedy
done

# 6. Cross-generation non-thinking-teacher negative control (Qwen2.5-7B-Instruct -> 1.5B-Instruct)
python3 -m overthink_cure.eval_tri_budget \
  --run_id "base_qwen25_1p5b_greedy" --base_model Qwen/Qwen2.5-1.5B-Instruct \
  --data_dir "${BENCH_DIR}" --out_dir "${OUT_DIR}/eval/base_qwen25_1p5b_greedy" --mode greedy

for METHOD in opd_exact_rkl budget_grpo; do
  RID="qwen25_${METHOD}_1p5b_s42"
  python3 -m overthink_cure.train \
    --run_id "${RID}" --method "${METHOD}" \
    --student_model Qwen/Qwen2.5-1.5B-Instruct --teacher_model Qwen/Qwen2.5-7B-Instruct \
    --train_data "${TRAIN_DATA}" --seed 42 --budget_sec 1800 \
    --batch_prompts 6 --group_size 4 --base_lr 6e-6 --min_lr 1e-6 --beta_kl 0.03 \
    --out_dir "${OUT_DIR}/train" --ckpt_dir "${OUT_DIR}/ckpts"
  python3 -m overthink_cure.eval_tri_budget \
    --run_id "${RID}" --base_model Qwen/Qwen2.5-1.5B-Instruct \
    --ckpt_path "${OUT_DIR}/ckpts/${RID}.pt" --data_dir "${BENCH_DIR}" \
    --out_dir "${OUT_DIR}/eval/${RID}" --mode greedy
done

# 7. Paired statistical audit CLI example (see overthink_cure.stats for full two-tier + crossed-RE helpers)
python3 -m overthink_cure.stats \
  --baseline "${OUT_DIR}/eval/base_0p6b_greedy/math500_items.jsonl" \
  --candidate "${OUT_DIR}/eval/budget_grpo_0p6b_s777/math500_items.jsonl" \
  --metric correct_2048 --n_boot 100000 --ni_margin_pp 3.0
