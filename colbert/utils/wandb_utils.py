from __future__ import annotations

import os
from argparse import Namespace

from transformers.trainer_callback import TrainerCallback

from colbert.model import ColBERT


def init_wandb(
    project: str,
    *,
    entity: str | None = None,
    run_name: str | None = None,
) -> None:
    if not project.strip():
        raise ValueError("project must not be empty")

    os.environ["WANDB_PROJECT"] = project
    if entity is not None:
        os.environ["WANDB_ENTITY"] = entity
    if run_name is not None:
        os.environ["WANDB_NAME"] = run_name


def log_wandb_metric(name: str, value: float, step: int | None = None) -> None:
    try:
        import wandb
    except ImportError:
        return
    if wandb.run is None:
        return
    wandb.log({name: value}, step=step)


class WandbConfigCallback(TrainerCallback):
    """Publish the effective training configuration to Weights & Biases."""

    def __init__(
        self,
        training_config: Namespace,
        *,
        model: ColBERT,
        wandb_tags: list[str] | None = None,
    ) -> None:
        self.hparams = {
            # Data
            "query_path": str(training_config.query_path),
            "corpus_path": str(training_config.corpus_path),
            "triplets_path": str(training_config.triplets_path),
            "eval_query_path": (
                None
                if training_config.eval_query_path is None
                else str(training_config.eval_query_path)
            ),
            "eval_corpus_path": (
                None
                if training_config.eval_corpus_path is None
                else str(training_config.eval_corpus_path)
            ),
            "eval_qrels_path": (
                None
                if training_config.eval_qrels_path is None
                else str(training_config.eval_qrels_path)
            ),
            "eval_enabled": training_config.eval_enabled,
            # Model
            "base_model_name_or_path": model.base_model_name_or_path,
            "dim": model.dim,
            "query_prefix": model.query_prefix,
            "document_prefix": model.document_prefix,
            "query_length": model.query_length,
            "document_length": model.document_length,
            "skiplist_words": model.skiplist_words,
            "do_query_expansion": model.do_query_expansion,
            "attend_to_expansion_tokens": model.attend_to_expansion_tokens,
            # Training
            "epochs": training_config.epochs,
            "batch_size": training_config.batch_size,
            "eval_batch_size": (
                training_config.eval_batch_size or training_config.batch_size
            ),
            "seed": training_config.seed,
            "fp16": training_config.fp16,
            "bf16": training_config.bf16,
            "compile": training_config.compile,
            "device": training_config.device,
            "maxsim_temperature": training_config.maxsim_temperature,
            "learning_rate": training_config.learning_rate,
            "warmup_steps": training_config.warmup_steps,
        }
        self.wandb_tags = list(wandb_tags or ())

    def on_train_begin(self, args, state, control, **kwargs) -> None:
        try:
            import wandb
        except ImportError:
            return
        if wandb.run is None:
            return
        wandb.config.update(self.hparams, allow_val_change=True)
        if self.wandb_tags:
            existing_tags = tuple(wandb.run.tags or ())
            wandb.run.tags = tuple(dict.fromkeys((*existing_tags, *self.wandb_tags)))
