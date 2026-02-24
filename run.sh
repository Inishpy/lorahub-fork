#!/bin/bash

if [ -z "${CONDA_EXE}" ]; then
    echo "Conda not found. Activate a conda environment before running this script." >&2
    exit 1
fi

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate lorahub

ACCELERATE_CMD=(conda run -n lorahub accelerate)

export LORA_RANK=16
export OUTPUT_PREFIX=checkpoints_flan_t5_large

for file in "flan_task"/*; do
    if [ -f "$file" ]; then
        filename=$(basename "$file")

        # Extract prefix: use part before ":" if present, otherwise strip extension
        if [[ "$filename" == *:* ]]; then
            prefix="${filename%%:*}"
        else
            prefix="${filename%%.*}"
        fi

        echo "$OUTPUT_PREFIX/$prefix"

        if [ ! -d "$OUTPUT_PREFIX/$prefix" ]; then
            echo "Training LoRA modules on: $filename"

            "${ACCELERATE_CMD[@]}" launch train_model.py \
                --dataset_name "$file" \
                --input_column inputs \
                --output_column targets \
                --do_train \
                --do_eval \
                --gradient_checkpointing \
                --output_dir "$OUTPUT_PREFIX/$prefix" \
                --per_device_train_batch_size 1 \
                --per_device_eval_batch_size 1 \
                --gradient_accumulation_steps 10 \
                --learning_rate 2e-4 \
                --num_train_epochs 20 \
                --warmup_steps 0 \
                --lora_r "$LORA_RANK" \
                --max_seq_length 1024 \
                --max_answer_length 256 \
                --val_max_answer_length 256 \
                --generation_max_length 256 \
                --preprocessing_num_workers 16 \
                --logging_strategy steps \
                --logging_steps 10 \
                --evaluation_strategy epoch \
                --save_strategy epoch \
                --save_total_limit 5 \
                --metric_for_best_model exact_match \
                --predict_with_generate \
                --run_name "${OUTPUT_PREFIX}_${prefix}"
        fi
    fi
done
