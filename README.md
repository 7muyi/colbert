# ColBERT Training Configuration Ablation

This project studies training ablations for a ColBERT. The goal is to identify an effective training configuration under a consistent dataset and evaluation protocol. The primary evaluation metric is **nDCG@10**.

The following settings are investigated:

| Parameter            | Values                       | Description                                                |
| -------------------- | ---------------------------- | ---------------------------------------------------------- |
| `do_query_expansion` | `True`, `False`              | Whether to enable Query Expansion on the query side        |
| `maxsim_temperature` | `0.2`, `0.1`, `0.05`, `0.02` | Temperature used by the MaxSim loss                        |
| `n_negatives`        | `0`, `1`, `3`, `7`, `15`     | Number of explicit negative documents per training example |

## Dataset

The following layout matches the default paths used by `scripts/`. You may replace `data/` with any absolute data directory.

```text
data/
├── msmarco-passage/
│   └── train/
│       ├── queries.tsv          # Training queries
│       ├── collection.tsv       # Training corpus
│       └── bm25_50ways.tsv      # Positive documents and BM25 negatives
└── nano-beir/
    ├── queries.jsonl            # Evaluation queries
    ├── corpus.jsonl             # Evaluation corpus
    └── qrels/
        └── test.tsv             # Relevance labels
```

### File formats

`queries.tsv` must contain at least `qid<TAB>query` per line:

```tsv
q1	what is colbert
```

`collection.tsv` must contain at least `docid<TAB>text`. A third, optional title field is concatenated with the text as `title|text`:

```tsv
d1	ColBERT is a late-interaction retrieval model.	ColBERT
```

`bm25_50ways.tsv` uses `qid<TAB>positive_docid<TAB>negative_docid...`. The training loader takes the first N negative IDs according to `n_negatives`. With `n_negatives=0`, it uses only query-positive pairs.

```tsv
q1	d1	d9	d17	d31
```

Evaluation queries and corpus files support either TSV or JSONL. A NanoBEIR JSONL record requires `_id` and `text`; corpus records can additionally contain `title`:

```json
{"_id": "q1", "text": "what is colbert"}
{"_id": "d1", "title": "ColBERT", "text": "A late-interaction retrieval model."}
```

`qrels/test.tsv` supports either `qid<TAB>docid<TAB>score` or four-column TREC format: `qid<TAB>0<TAB>docid<TAB>score`.

## Running experiments

All runnable scripts are under [`scripts/`](scripts). Set `DATA_DIR` to the directory containing `msmarco-passage/` and `nano-beir/`, and set `OUTPUT_DIR` to the directory where checkpoints should be written. Adjust the GPU count where applicable.

Run the scripts on Linux/macOS:

```bash
# Single training run
DATA_DIR=/path/to/data OUTPUT_DIR=/path/to/checkpoints bash scripts/train.sh

# Temperature sweep without Query Expansion
DATA_DIR=/path/to/data OUTPUT_DIR=/path/to/checkpoints bash scripts/sweep-temp-no-expansion.sh

# Temperature sweep with Query Expansion
DATA_DIR=/path/to/data OUTPUT_DIR=/path/to/checkpoints bash scripts/sweep-temp-do-expansion.sh

# Negative-count sweep (two GPUs)
DATA_DIR=/path/to/data OUTPUT_DIR=/path/to/checkpoints bash scripts/sweep-negatives.sh
```

`sweep-negatives.sh` launches two processes with `torchrun --standalone --nproc_per_node=2` and enables `--gather-across-devices`. For a single-GPU run, replace `torchrun ...` with `python -m colbert.train` and remove `--gather-across-devices`.

A minimal training command is shown below. Adjust the three ablation parameters as needed:

```bash
python -m colbert.train \
    --query-path /path/to/msmarco-passage/train/queries.tsv \
    --corpus-path /path/to/msmarco-passage/train/collection.tsv \
    --triplets-path /path/to/msmarco-passage/train/bm25_50ways.tsv \
    --eval-query-path /path/to/nano-beir/queries.jsonl \
    --eval-corpus-path /path/to/nano-beir/corpus.jsonl \
    --eval-qrels-path /path/to/nano-beir/qrels/test.tsv \
    --base-model-name-or-path bert-base-uncased \
    --dim 128 \
    --query-length 32 \
    --document-length 180 \
    --batch-size 256 \
    --eval-batch-size 512 \
    --epochs 2 \
    --learning-rate 8e-6 \
    --warmup-steps 250 \
    --maxsim-temperature 0.2 \
    --n-negatives 1 \
    --device cuda --fp16 \
    --output-dir /path/to/checkpoints/run-name
```

`--do-query-expansion` is a boolean flag: add it to enable Query Expansion; omit it to disable Query Expansion.

## Experiment 1: MaxSim temperature and Query Expansion

This experiment sweeps `maxsim_temperature` over `0.2 / 0.1 / 0.05 / 0.02`, both with and without Query Expansion.

| Without Query Expansion                                                                                                   | With Query Expansion                                                                                                 |
| ------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| <img src="assets/maxism_temperature_w_o_query_expansion.png" alt="Temperature sweep without Query Expansion" width="600"> | <img src="assets/maxism_temperature_w_query_expansion.png" alt="Temperature sweep with Query Expansion" width="600"> |

**Conclusion:**

1. With Query Expansion enabled, the model is relatively insensitive to the temperature choice: all tested temperatures converge to similar nDCG@10 values.
2. Without Query Expansion, temperature has a strong impact. Lower temperatures—particularly `0.02` and `0.05`—perform substantially better than higher temperatures.
3. With an appropriate temperature, training without Query Expansion can outperform training with Query Expansion. Query Expansion is therefore not a guaranteed improvement and should be tuned jointly with temperature.

## Experiment 2: Number of negatives

### Setting 1: Fixed batch size, increasing `n_negatives`

Keep `batch_size` fixed and sweep `n_negatives = 1 / 3 / 7 / 15`.

<img src="assets/n_negatives1.png" alt="Negative-count sweep with fixed batch size" width="600">

**Conclusion:** When batch size is fixed, adding explicit negative documents improves nDCG@10 to some extent. The configuration with more negatives (for example, 15) is generally stronger.

### Setting 2: Fixed total number of documents in a batch

As `n_negatives` increases, decrease `batch_size` proportionally. Also scale step-related parameters—such as warmup, evaluation, and checkpoint intervals—proportionally, so that training budget and the total document count per batch remain comparable.

<img src="assets/n_negatives2.png" alt="Negative-count sweep with fixed documents per batch" width="600">

**Conclusion:** Batch size has a much larger effect on performance than `n_negatives`. When resources are limited, preserving or increasing batch size should take priority over increasing explicit negatives at the cost of a substantially smaller batch.

### Setting 3: No explicit negatives versus explicit negatives

This is an extreme version of Setting 2, comparing `n_negatives=0` directly against configurations using explicit negatives.

<img src="assets/n_negatives3.png" alt="No-negatives versus negatives comparison" width="600">

**Conclusion:** Even with no explicit negatives, a configuration that retains a larger batch size can significantly outperform one using explicit negatives with a smaller batch size. This reinforces that **larger batch size usually provides more benefit than more explicit negatives**.

## Recommended direction

Based on the current ablations:

1. Prioritize GPU memory for a larger batch size and make use of in-batch negatives.
2. Tune temperature jointly with Query Expansion. For no Query Expansion, lower temperatures deserve priority; with Query Expansion, all values in the tested range remain reasonable candidates.
3. Treat `n_negatives` as a secondary source of improvement. Do not increase it by greatly reducing batch size.
