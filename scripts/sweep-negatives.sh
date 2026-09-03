#!/usr/bin/env bash

: "${DATA_DIR:?Set DATA_DIR to the directory containing msmarco-passage and nano-beir.}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR to the directory where checkpoints will be written.}"

train_status=0
for n_negatives in 0 1 3 7 15; do
    run_name="colbert-negatives=${n_negatives}"

    torchrun --standalone --nproc_per_node=2 -m colbert.train \
        --query-path "${DATA_DIR}/msmarco-passage/train/queries.tsv" \
        --corpus-path "${DATA_DIR}/msmarco-passage/train/collection.tsv" \
        --triplets-path "${DATA_DIR}/msmarco-passage/train/bm25_50ways.tsv" \
        --n-negatives "${n_negatives}" \
        --eval-query-path "${DATA_DIR}/nano-beir/queries.jsonl" \
        --eval-corpus-path "${DATA_DIR}/nano-beir/corpus.jsonl" \
        --eval-qrels-path "${DATA_DIR}/nano-beir/qrels/test.tsv" \
        --base-model-name-or-path bert-base-uncased \
        --dim 128 \
        --query-length 32 \
        --document-length 180 \
        --do-query-expansion \
        --output-dir "${OUTPUT_DIR}/${run_name}" \
        --maxsim-temperature 0.2 \
        --logging-steps 25 \
        --save-steps 200 \
        --eval-steps 200 \
        --epochs 2 \
        --warmup-steps 500 \
        --batch-size 64 \
        --eval-batch-size 512 \
        --learning-rate 8e-6 \
        --device cuda \
        --gather-across-devices \
        --bf16 \
        --wandb-project colbert \
        --run-name "negatives=${n_negatives}"

    train_status=$?
    if [[ "${train_status}" -ne 0 ]]; then
        break
    fi
done

exit "${train_status}"
