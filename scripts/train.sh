#!/usr/bin/env bash

: "${DATA_DIR:?Set DATA_DIR to the directory containing msmarco-passage and nano-beir.}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR to the directory where checkpoints will be written.}"

python -m colbert.train \
    --query-path "${DATA_DIR}/msmarco-passage/train/queries.tsv" \
    --corpus-path "${DATA_DIR}/msmarco-passage/train/collection.tsv" \
    --triplets-path "${DATA_DIR}/msmarco-passage/train/bm25_50ways.tsv" \
    --n-negatives 0 \
    --eval-query-path "${DATA_DIR}/nano-beir/queries.jsonl" \
    --eval-corpus-path "${DATA_DIR}/nano-beir/corpus.jsonl" \
    --eval-qrels-path "${DATA_DIR}/nano-beir/qrels/test.tsv" \
    --base-model-name-or-path bert-base-uncased \
    --dim 128 \
    --query-length 32 \
    --document-length 180 \
    --do-query-expansion \
    --output-dir "${OUTPUT_DIR}/colbert" \
    --maxsim-temperature 0.2 \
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
    --run-name negatives=0 \
    --score-margins
