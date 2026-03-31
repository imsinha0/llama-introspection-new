#!/bin/bash
# Resume experiment pipeline - skips llama vector computation (already done)
#
# Run: tmux new -s exp './resume_experiments.sh 2>&1 | tee -a run_all.log'

set -e
cd /root/llama-introspection-new

echo "============================================================"
echo "RESUMED EXPERIMENT PIPELINE"
echo "Started: $(date)"
echo "GPU: $(python3 -c 'import torch; print(torch.cuda.get_device_name(0))')"
echo "============================================================"

COEFFS="2 6 10 14"
NUM_TRIALS=12
STRENGTH_TRIALS=20

# --- LLAMA (resume from Phase 2) ---
MODEL="llama"
LOC_LAYERS="0 1 2 4 8 14"
STR_LAYERS="0 2 4 6 8 12 18 26"

echo ""
echo "============================================================"
echo "MODEL: $MODEL (resuming from localization) — $(date)"
echo "============================================================"

echo "--- [$MODEL] Localization (layers: $LOC_LAYERS, coeffs: $COEFFS, trials: $NUM_TRIALS) ---"
echo "    $(date)"
python3 code/experiments/main.py \
    --type localization \
    --model_key "$MODEL" \
    --layers $LOC_LAYERS \
    --coeffs $COEFFS \
    --num_sentences 10 \
    --num_trials $NUM_TRIALS
echo "--- [$MODEL] Localization done: $(date) ---"

echo ""
echo "--- [$MODEL] Strength comparison (layers: $STR_LAYERS, trials: $STRENGTH_TRIALS) ---"
echo "    $(date)"
python3 code/experiments/strength_comparison.py \
    --model_key "$MODEL" \
    --pairs best \
    --concepts all \
    --layers $STR_LAYERS \
    --num_trials $STRENGTH_TRIALS
echo "--- [$MODEL] Strength comparison done: $(date) ---"

echo ""
echo "============================================================"
echo "MODEL $MODEL COMPLETE: $(date)"
echo "============================================================"

# --- GEMMA (full) ---
MODEL="gemma"
VEC_LAYERS="0 1 2 3 4 5 8 11 14 20 28 36 41"
LOC_LAYERS="0 1 2 4 8 18"
STR_LAYERS="0 2 4 6 8 14 22 34"

echo ""
echo "============================================================"
echo "MODEL: $MODEL — Started: $(date)"
echo "============================================================"

echo "--- [$MODEL] Computing steering vectors (avg only, layers: $VEC_LAYERS) ---"
echo "    $(date)"
python3 code/utils/save_vectors.py \
    --model_key "$MODEL" \
    --layer_range $VEC_LAYERS \
    --vec_types avg
echo "--- [$MODEL] Vectors done: $(date) ---"

echo ""
echo "--- [$MODEL] Localization (layers: $LOC_LAYERS, coeffs: $COEFFS, trials: $NUM_TRIALS) ---"
echo "    $(date)"
python3 code/experiments/main.py \
    --type localization \
    --model_key "$MODEL" \
    --layers $LOC_LAYERS \
    --coeffs $COEFFS \
    --num_sentences 10 \
    --num_trials $NUM_TRIALS
echo "--- [$MODEL] Localization done: $(date) ---"

echo ""
echo "--- [$MODEL] Strength comparison (layers: $STR_LAYERS, trials: $STRENGTH_TRIALS) ---"
echo "    $(date)"
python3 code/experiments/strength_comparison.py \
    --model_key "$MODEL" \
    --pairs best \
    --concepts all \
    --layers $STR_LAYERS \
    --num_trials $STRENGTH_TRIALS
echo "--- [$MODEL] Strength comparison done: $(date) ---"

echo ""
echo "============================================================"
echo "MODEL $MODEL COMPLETE: $(date)"
echo "============================================================"

# --- QWEN (full) ---
MODEL="qwen"
VEC_LAYERS="0 1 2 3 4 5 8 11 14 18 22 27"
LOC_LAYERS="0 1 2 4 8 14"
STR_LAYERS="0 2 4 6 8 12 18 24"

echo ""
echo "============================================================"
echo "MODEL: $MODEL — Started: $(date)"
echo "============================================================"

echo "--- [$MODEL] Computing steering vectors (avg only, layers: $VEC_LAYERS) ---"
echo "    $(date)"
python3 code/utils/save_vectors.py \
    --model_key "$MODEL" \
    --layer_range $VEC_LAYERS \
    --vec_types avg
echo "--- [$MODEL] Vectors done: $(date) ---"

echo ""
echo "--- [$MODEL] Localization (layers: $LOC_LAYERS, coeffs: $COEFFS, trials: $NUM_TRIALS) ---"
echo "    $(date)"
python3 code/experiments/main.py \
    --type localization \
    --model_key "$MODEL" \
    --layers $LOC_LAYERS \
    --coeffs $COEFFS \
    --num_sentences 10 \
    --num_trials $NUM_TRIALS
echo "--- [$MODEL] Localization done: $(date) ---"

echo ""
echo "--- [$MODEL] Strength comparison (layers: $STR_LAYERS, trials: $STRENGTH_TRIALS) ---"
echo "    $(date)"
python3 code/experiments/strength_comparison.py \
    --model_key "$MODEL" \
    --pairs best \
    --concepts all \
    --layers $STR_LAYERS \
    --num_trials $STRENGTH_TRIALS
echo "--- [$MODEL] Strength comparison done: $(date) ---"

echo ""
echo "============================================================"
echo "MODEL $MODEL COMPLETE: $(date)"
echo "============================================================"

# --- Cross-model comparison ---
echo ""
echo "--- Cross-model comparison figures ---"
python3 code/analysis/cross_model_comparison.py
echo "--- Done: $(date) ---"

echo ""
echo "============================================================"
echo "ALL EXPERIMENTS COMPLETE: $(date)"
echo "============================================================"
