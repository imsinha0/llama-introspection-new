#!/bin/bash
# Full experiment pipeline - optimized for ~5-6 hours on A100-80GB
# 80 concepts (40 simple + 40 complex), avg vectors only, reduced trials/layers
#
# Run: tmux new -s exp './run_all_experiments.sh 2>&1 | tee run_all.log'

set -e
cd /root/llama-introspection-new

echo "============================================================"
echo "FULL EXPERIMENT PIPELINE (optimized ~5-6h)"
echo "Started: $(date)"
echo "GPU: $(python3 -c 'import torch; print(torch.cuda.get_device_name(0))')"
echo "============================================================"

MODELS=("llama" "gemma" "qwen")

# Localization: 6 key layers per model, 4 coefficients, 12 trials
COEFFS="2 6 10 14"
NUM_TRIALS=12

# Strength: 8 layers per model, best pairs, 20 trials
STRENGTH_TRIALS=20

for MODEL in "${MODELS[@]}"; do
    echo ""
    echo "============================================================"
    echo "MODEL: $MODEL — Started: $(date)"
    echo "============================================================"

    # --- Determine model-specific layers ---
    if [ "$MODEL" = "llama" ]; then
        # 32 layers: focus early (0-5) + sparse mid/late
        VEC_LAYERS="0 1 2 3 4 5 8 11 14 20 26 31"
        LOC_LAYERS="0 1 2 4 8 14"
        STR_LAYERS="0 2 4 6 8 12 18 26"
    elif [ "$MODEL" = "gemma" ]; then
        # 42 layers
        VEC_LAYERS="0 1 2 3 4 5 8 11 14 20 28 36 41"
        LOC_LAYERS="0 1 2 4 8 18"
        STR_LAYERS="0 2 4 6 8 14 22 34"
    else
        # qwen: 28 layers
        VEC_LAYERS="0 1 2 3 4 5 8 11 14 18 22 27"
        LOC_LAYERS="0 1 2 4 8 14"
        STR_LAYERS="0 2 4 6 8 12 18 24"
    fi

    # --- Phase 1: Compute steering vectors (avg only) ---
    echo "--- [$MODEL] Computing steering vectors (avg only, layers: $VEC_LAYERS) ---"
    echo "    $(date)"
    python3 code/utils/save_vectors.py \
        --model_key "$MODEL" \
        --layer_range $VEC_LAYERS \
        --vec_types avg
    echo "--- [$MODEL] Vectors done: $(date) ---"

    # --- Phase 2: Localization experiment ---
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

    # --- Phase 3: Strength comparison ---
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
done

# --- Phase 4: Cross-model comparison ---
echo ""
echo "--- Cross-model comparison figures ---"
python3 code/analysis/cross_model_comparison.py
echo "--- Done: $(date) ---"

echo ""
echo "============================================================"
echo "ALL EXPERIMENTS COMPLETE: $(date)"
echo "============================================================"
