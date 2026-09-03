from __future__ import annotations

import argparse
import logging
from pathlib import Path

from transformers import EarlyStoppingCallback, TrainingArguments, set_seed

from colbert.data import Collator, IRDataset, EvalDataset
from colbert.model import ColBERT
from colbert.training import ColBERTTrainer
from colbert.utils.logging_utils import configure_logging
from colbert.utils.wandb_utils import WandbConfigCallback, init_wandb


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a ColBERT retriever from query, corpus, and triplet files.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    data_group = parser.add_argument_group("data")
    data_group.add_argument("--query-path", type=Path, required=True)
    data_group.add_argument("--corpus-path", type=Path, required=True)
    data_group.add_argument("--triplets-path", type=Path, required=True)
    data_group.add_argument("--n-negatives", type=int, default=1)
    data_group.add_argument("--eval-query-path", type=Path)
    data_group.add_argument("--eval-corpus-path", type=Path)
    data_group.add_argument("--eval-qrels-path", type=Path)

    model_group = parser.add_argument_group("model")
    model_group.add_argument("--base-model-name-or-path", required=True)
    model_group.add_argument("--dim", type=int, default=128)
    model_group.add_argument("--query-prefix", default="[Q]")
    model_group.add_argument("--document-prefix", default="[D]")
    model_group.add_argument("--query-length", type=int, default=32)
    model_group.add_argument("--document-length", type=int, default=180)
    model_group.add_argument("--do-query-expansion", action="store_true")
    model_group.add_argument("--attend-to-expansion-tokens", action="store_true")

    training_group = parser.add_argument_group("training")
    training_group.add_argument("--output-dir", type=Path, required=True)
    training_group.add_argument("--epochs", type=float, default=1.0)
    training_group.add_argument("--batch-size", type=int, default=256)
    training_group.add_argument("--eval-batch-size", type=int)
    training_group.add_argument("--gradient-accumulation-steps", type=int, default=1)
    training_group.add_argument("--learning-rate", type=float, default=8e-6)
    training_group.add_argument("--weight-decay", type=float, default=0.01)
    training_group.add_argument("--warmup-steps", type=int, default=250)
    training_group.add_argument("--max-grad-norm", type=float, default=1.0)
    training_group.add_argument("--seed", type=int, default=42)
    training_group.add_argument("--dataloader-num-workers", type=int, default=4)
    training_group.add_argument("--maxsim-temperature", type=float, default=0.2)
    training_group.add_argument("--gather-across-devices", action="store_true")
    training_group.add_argument("--score-margins", action="store_true")
    training_group.add_argument("--fp16", action="store_true")
    training_group.add_argument("--bf16", action="store_true")
    training_group.add_argument("--compile", action="store_true")
    training_group.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cuda")
    training_group.add_argument("--logging-steps", type=int, default=25)
    training_group.add_argument("--save-steps", type=int, default=150)
    training_group.add_argument("--save-total-limit", type=int, default=5)
    training_group.add_argument("--eval-steps", type=int, default=150)
    training_group.add_argument(
        "--early-stopping-patience",
        type=int,
        default=5,
        help="Stop after this many evaluations without nDCG@10 improvement.",
    )
    training_group.add_argument("--resume-from-checkpoint", type=Path)
    training_group.add_argument("--disable-tqdm", action="store_true")
    training_group.add_argument("--log-level", default="INFO")

    wandb_group = parser.add_argument_group("Weights & Biases")
    wandb_group.add_argument("--wandb-project")
    wandb_group.add_argument("--wandb-entity")
    wandb_group.add_argument("--run-name")
    wandb_group.add_argument("--wandb-tags", nargs="+", default=[])
    return parser


def _get_eval_paths(args: argparse.Namespace) -> tuple[Path | None, ...]:
    return args.eval_query_path, args.eval_corpus_path, args.eval_qrels_path


def _build_model(args: argparse.Namespace) -> ColBERT:
    return ColBERT(
        args.base_model_name_or_path,
        dim=args.dim,
        query_prefix=args.query_prefix,
        document_prefix=args.document_prefix,
        query_length=args.query_length,
        document_length=args.document_length,
        do_query_expansion=args.do_query_expansion,
        attend_to_expansion_tokens=args.attend_to_expansion_tokens,
    )


def _build_training_args(
    args: argparse.Namespace,
    *,
    eval_enabled: bool,
) -> TrainingArguments:
    return TrainingArguments(
        output_dir=str(args.output_dir),
        do_train=True,
        do_eval=eval_enabled,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size or args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_grad_norm=args.max_grad_norm,
        seed=args.seed,
        dataloader_num_workers=args.dataloader_num_workers,
        fp16=args.fp16,
        bf16=args.bf16,
        use_cpu=args.device == "cpu",
        torch_compile=args.compile,
        ddp_broadcast_buffers=False,
        logging_strategy="steps",
        logging_steps=args.logging_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        eval_strategy="steps" if eval_enabled else "no",
        eval_steps=args.eval_steps,
        load_best_model_at_end=eval_enabled,
        metric_for_best_model="ndcg_at_10" if eval_enabled else None,
        greater_is_better=True,
        remove_unused_columns=False,
        report_to=["wandb"] if args.wandb_project else [],
        run_name=args.run_name,
        disable_tqdm=args.disable_tqdm,
    )


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    eval_paths = _get_eval_paths(args)
    eval_enabled = all(eval_paths)
    if any(eval_paths) and not eval_enabled:
        parser.error(
            "provide all of --eval-query-path, --eval-corpus-path, and "
            "--eval-qrels-path"
        )
    if args.early_stopping_patience < 1:
        parser.error("--early-stopping-patience must be at least 1")
    if eval_enabled and (args.save_steps < 1 or args.eval_steps < 1):
        parser.error("--save-steps and --eval-steps must be at least 1")
    if eval_enabled and args.save_steps % args.eval_steps:
        parser.error(
            "--save-steps must be a multiple of --eval-steps when evaluation is "
            "enabled so the best checkpoint can be restored"
        )

    configure_logging(getattr(logging, args.log_level.upper(), logging.INFO))
    args.eval_enabled = eval_enabled
    if args.wandb_project:
        init_wandb(args.wandb_project, entity=args.wandb_entity, run_name=args.run_name)

    set_seed(args.seed)
    model = _build_model(args)
    train_dataset = IRDataset(
        args.query_path,
        args.corpus_path,
        args.triplets_path,
        args.n_negatives,
    )
    eval_dataset = EvalDataset(*eval_paths) if eval_enabled else None

    callbacks = []
    if args.wandb_project:
        callbacks.append(
            WandbConfigCallback(args, model=model, wandb_tags=args.wandb_tags)
        )
    if eval_enabled:
        callbacks.append(EarlyStoppingCallback(args.early_stopping_patience))

    trainer = ColBERTTrainer(
        model=model,
        args=_build_training_args(args, eval_enabled=eval_enabled),
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=Collator(model.tokenize),
        callbacks=callbacks,
        maxsim_temperature=args.maxsim_temperature,
        gather_across_devices=args.gather_across_devices,
        score_margins=args.score_margins,
    )
    trainer.train(
        resume_from_checkpoint=(
            str(args.resume_from_checkpoint) if args.resume_from_checkpoint else None
        )
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output_dir / "colbert_model.pt")
    trainer.save_state()


if __name__ == "__main__":
    main()
