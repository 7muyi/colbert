#!/usr/bin/env bash

: "${DATA_DIR:?Set DATA_DIR to the directory containing msmarco-passage and nano-beir.}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR to the directory where checkpoints will be written.}"

train_status=0
for temp in 0.2 0.1 0.05 0.02; do
    run_name="colbertv1-temp=${temp}"

    python -m colbert.train \
        --query-path "${DATA_DIR}/msmarco-passage/train/queries.tsv" \
        --corpus-path "${DATA_DIR}/msmarco-passage/train/collection.tsv" \
        --triplets-path "${DATA_DIR}/msmarco-passage/train/bm25_50ways.tsv" \
        --n-negatives 1 \
        --eval-query-path "${DATA_DIR}/nano-beir/queries.jsonl" \
        --eval-corpus-path "${DATA_DIR}/nano-beir/corpus.jsonl" \
        --eval-qrels-path "${DATA_DIR}/nano-beir/qrels/test.tsv" \
        --base-model-name-or-path bert-base-uncased \
        --dim 128 \
        --query-length 32 \
        --document-length 180 \
        --do-query-expansion \
        --output-dir "${OUTPUT_DIR}/${run_name}" \
        --maxsim-temperature "${temp}" \
        --logging-steps 20 \
        --save-steps 150 \
        --eval-steps 150 \
        --epochs 2 \
        --warmup-steps 250 \
        --batch-size 256 \
        --eval-batch-size 512 \
        --learning-rate 8e-6 \
        --device cuda \
        --fp16 \
        --wandb-project colbert \
        --run-name "${run_name}" \

    train_status=$?
    if [[ "${train_status}" -ne 0 ]]; then
        break
    fi
done

exit "${train_status}"
