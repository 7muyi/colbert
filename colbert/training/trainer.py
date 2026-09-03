from __future__ import annotations

import heapq
import math
import time
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from transformers import Trainer

from colbert.data.dataset import EvalDataset
from colbert.model import ColBERT
from colbert.utils.dist_utils import dist_gather, get_rank, get_world_size
from .loss import compute_maxsim_loss


_NDCG_K = 10
_NDCG_DISCOUNTS = tuple(1.0 / math.log2(rank + 2.0) for rank in range(_NDCG_K))


def _dcg_at_10(relevance: list[int]) -> float:
    return sum(
        (2.0**grade - 1.0) * discount
        for grade, discount in zip(relevance, _NDCG_DISCOUNTS)
    )


def _ndcg_at_10(
    ranked_document_ids: list[str],
    qrels: dict[str, int],
) -> float:
    """Compute graded nDCG using exponential gain and log2 discount."""
    retrieved_relevance = [
        qrels.get(document_id, 0)
        for document_id in ranked_document_ids[:_NDCG_K]
    ]
    ideal_dcg = _dcg_at_10(heapq.nlargest(_NDCG_K, qrels.values()))
    return _dcg_at_10(retrieved_relevance) / ideal_dcg if ideal_dcg > 0 else 0.0


class ColBERTTrainer(Trainer):
    def __init__(
        self,
        *args: Any,
        maxsim_temperature: float = 1.0,
        gather_across_devices: bool = False,
        score_margins: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)

        self.maxsim_temperature = maxsim_temperature
        self.gather_across_devices = gather_across_devices
        self.score_margins = score_margins

        # Store weighted totals so each logged metric remains a sample mean.
        self._log_totals: dict[str, Tensor] = {}
        self._log_counts: dict[str, int] = {}

    @staticmethod
    def _unwrap_model(model: nn.Module) -> nn.Module:
        while True:
            for wrapper in ("module", "_orig_mod"):
                if hasattr(model, wrapper):
                    model = getattr(model, wrapper)
                    break
            else:
                return model

    def _append_log(
        self,
        name: str,
        value: Tensor | float,
        *,
        weight: int = 1,
    ) -> None:
        if weight < 1:
            raise ValueError("Log weight must be positive")
        scalar = torch.as_tensor(value).detach().float()
        if scalar.numel() != 1:
            raise ValueError(f"Log value {name!r} must be scalar")

        if name in self._log_totals:
            self._log_totals[name].add_(scalar * weight)
            self._log_counts[name] += weight
        else:
            self._log_totals[name] = scalar.mul(weight)
            self._log_counts[name] = weight

    def compute_loss(
        self,
        model: nn.Module,
        inputs: dict[str, dict[str, Tensor]],
        return_outputs: bool = False,
        num_items_in_batch: Tensor | int | None = None,
    ) -> Tensor | tuple[Tensor, dict[str, Tensor]]:
        del num_items_in_batch

        outputs = {name: model(inputs=features) for name, features in inputs.items()}

        loss_result = compute_maxsim_loss(
            model=model,
            inputs=inputs,
            outputs=outputs,
            gather_across_devices=self.gather_across_devices,
            temperature=self.maxsim_temperature,
            return_score_margins=self.score_margins,
        )
        if self.score_margins:
            loss, score_margins = loss_result
            detached_margins = score_margins.detach().float()
            margin_statistics = torch.stack(
                (
                    detached_margins.sum(),
                    detached_margins.new_tensor(detached_margins.numel()),
                )
            )
            if get_world_size() > 1:
                margin_statistics = dist_gather(margin_statistics).view(-1, 2).sum(
                    dim=0
                )
            margin_count = int(margin_statistics[1].item())
            self._append_log(
                "score_margin",
                margin_statistics[0] / margin_count,
                weight=margin_count,
            )
        else:
            loss = loss_result

        return (loss, outputs) if return_outputs else loss

    def _encode_eval_batch(
        self,
        model: ColBERT,
        texts: list[str] | tuple[str, ...],
        *,
        is_query: bool,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Encode a batch and retain only tensors required for retrieval."""
        inputs = self._prepare_inputs(model.tokenize(texts, is_query=is_query))
        with self.compute_loss_context_manager():
            output = model(inputs=inputs)
        return (
            F.normalize(output, p=2, dim=-1),
            inputs["attention_mask"].bool(),
            inputs["input_ids"],
        )

    def _local_retrieval_topk(
        self,
        model: ColBERT,
        dataset: EvalDataset,
        query_chunks: list[tuple[int, Tensor, Tensor | None]],
        batch_size: int,
        *,
        k: int,
    ) -> tuple[Tensor, Tensor]:
        """Search this rank's corpus shard while retaining only query top-k."""
        device = query_chunks[0][1].device
        num_queries = len(dataset.query_ids)
        top_scores = torch.full(
            (num_queries, k),
            -torch.inf,
            dtype=torch.float32,
            device=device,
        )
        top_indices = torch.full(
            (num_queries, k),
            -1,
            dtype=torch.long,
            device=device,
        )

        num_documents = len(dataset.documents)
        world_size = get_world_size()
        rank = get_rank()
        shard_start = num_documents * rank // world_size
        shard_stop = num_documents * (rank + 1) // world_size
        skiplist_ids = (
            torch.as_tensor(model.skiplist, device=device) if model.skiplist else None
        )
        for batch_start in range(shard_start, shard_stop, batch_size):
            batch_stop = min(batch_start + batch_size, shard_stop)
            (
                document_embeddings,
                document_mask,
                document_input_ids,
            ) = self._encode_eval_batch(
                model,
                dataset.documents[batch_start:batch_stop],
                is_query=False,
            )
            if skiplist_ids is not None:
                document_mask = torch.logical_and(
                    document_mask,
                    ~torch.isin(document_input_ids, skiplist_ids),
                )
            batch_indices = torch.arange(
                batch_start,
                batch_stop,
                dtype=torch.long,
                device=device,
            )

            for start, query_embeddings, query_mask in query_chunks:
                with self.compute_loss_context_manager():
                    scores = model.colbert_score(
                        queries_embeddings=query_embeddings,
                        documents_embeddings=document_embeddings,
                        queries_mask=query_mask,
                        documents_mask=document_mask,
                    )
                stop = start + scores.size(0)
                candidate_scores = torch.cat(
                    (top_scores[start:stop], scores.float()), dim=1
                )
                candidate_indices = torch.cat(
                    (
                        top_indices[start:stop],
                        batch_indices.expand(scores.size(0), -1),
                    ),
                    dim=1,
                )
                top_scores[start:stop], top_indices[start:stop] = self._select_topk(
                    candidate_scores,
                    candidate_indices,
                    k=k,
                    sorted=False,
                )

        return top_scores, top_indices

    @staticmethod
    def _select_topk(
        scores: Tensor,
        indices: Tensor,
        *,
        k: int,
        sorted: bool = True,
    ) -> tuple[Tensor, Tensor]:
        """Keep score-aligned indices for the top ``k`` candidates per query."""
        values, positions = scores.topk(k, dim=1, sorted=sorted)
        return values, indices.gather(1, positions)

    @staticmethod
    def _global_retrieval_topk(
        local_scores: Tensor,
        local_indices: Tensor,
        *,
        k: int,
    ) -> Tensor:
        """Merge the fixed-size candidate sets produced by all ranks."""
        world_size = get_world_size()
        if world_size == 1:
            _, indices = ColBERTTrainer._select_topk(
                local_scores,
                local_indices,
                k=k,
            )
            return indices

        num_queries = local_scores.size(0)
        gathered_scores = dist_gather(local_scores)
        gathered_indices = dist_gather(local_indices)
        candidate_scores = (
            gathered_scores.view(world_size, num_queries, k)
            .permute(1, 0, 2)
            .reshape(num_queries, world_size * k)
        )
        candidate_indices = (
            gathered_indices.view(world_size, num_queries, k)
            .permute(1, 0, 2)
            .reshape(num_queries, world_size * k)
        )
        _, indices = ColBERTTrainer._select_topk(
            candidate_scores,
            candidate_indices,
            k=k,
        )
        return indices

    def evaluate(
        self,
        eval_dataset: EvalDataset
        | dict[str, EvalDataset]
        | None = None,
        ignore_keys: list[str] | None = None,
        metric_key_prefix: str = "eval",
    ) -> dict[str, float]:
        """Evaluate exact nDCG@10 against every document in the corpus."""
        del ignore_keys  # Retrieval evaluation consumes embeddings, not model keys.
        selected_dataset = self.eval_dataset if eval_dataset is None else eval_dataset
        if isinstance(selected_dataset, dict):
            metrics: dict[str, float] = {}
            for name, dataset in selected_dataset.items():
                metrics.update(
                    self.evaluate(
                        eval_dataset=dataset,
                        metric_key_prefix=f"{metric_key_prefix}_{name}",
                    )
                )
            return metrics
        if not isinstance(selected_dataset, EvalDataset):
            raise TypeError(
                "ColBERTTrainer.evaluate requires a EvalDataset or a "
                "dictionary of named EvalDataset instances"
            )

        self._memory_tracker.start()
        start_time = time.time()
        model = self._unwrap_model(self._wrap_model(self.model, training=False))
        if not isinstance(model, ColBERT):
            raise TypeError("Retrieval evaluation requires a ColBERT model")
        model.eval()

        batch_size = self.args.per_device_eval_batch_size
        if batch_size <= 0:
            raise ValueError("per_device_eval_batch_size must be positive")
        retrieval_k = min(_NDCG_K, len(selected_dataset.documents))

        with torch.inference_mode():
            query_chunks: list[tuple[int, Tensor, Tensor | None]] = []
            for start in range(0, len(selected_dataset.query_ids), batch_size):
                embeddings, query_attention_mask, _ = self._encode_eval_batch(
                    model,
                    selected_dataset.queries[start : start + batch_size],
                    is_query=True,
                )
                query_mask = (
                    None
                    if model.do_query_expansion
                    else query_attention_mask
                )
                query_chunks.append((start, embeddings, query_mask))
            local_scores, local_indices = self._local_retrieval_topk(
                model,
                selected_dataset,
                query_chunks,
                batch_size,
                k=retrieval_k,
            )
            ranked_indices = (
                self._global_retrieval_topk(
                    local_scores,
                    local_indices,
                    k=retrieval_k,
                )
                .cpu()
                .tolist()
            )

        total_ndcg = sum(
            _ndcg_at_10(
                [selected_dataset.document_ids[index] for index in document_indices],
                selected_dataset.qrels[qid],
            )
            for qid, document_indices in zip(
                selected_dataset.query_ids,
                ranked_indices,
            )
        )

        metrics = {
            f"{metric_key_prefix}_ndcg_at_10": (
                total_ndcg / len(selected_dataset.query_ids)
            ),
            f"{metric_key_prefix}_runtime": round(time.time() - start_time, 4),
        }
        self.log(metrics)
        self.control = self.callback_handler.on_evaluate(
            self.args,
            self.state,
            self.control,
            metrics,
        )
        self._memory_tracker.stop_and_update_metrics(metrics)
        return metrics

    def log(
        self,
        logs: dict[str, float],
        start_time: float | None = None,
    ) -> None:
        """Merge accumulated custom metrics into the next Trainer log record."""
        merged_logs = dict(logs)
        for name, total in self._log_totals.items():
            merged_logs[name] = (total / self._log_counts[name]).item()

        super().log(merged_logs, start_time)
        self._log_totals.clear()
        self._log_counts.clear()
