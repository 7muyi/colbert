from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from colbert.model import ColBERT
from colbert.utils.dist_utils import dist_gather, dist_gather_with_grads, get_rank, is_distributed


def compute_maxsim_loss(
    model: ColBERT,
    inputs: dict[str, dict[str, Tensor]],
    outputs: dict[str, Tensor],
    gather_across_devices: bool,
    temperature: float,
    return_score_margins: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """Compute a ColBERT-style in-batch retrieval loss.

    Query embeddings have shape ``[B, Q, D]`` and document embeddings have
    shape ``[N, K, D]``. Each query's positive document must be first in its
    contiguous group of ``N / B`` documents.

    When ``return_score_margins`` is true, also return the per-query positive
    score minus the highest score among all non-positive documents.
    """
    if temperature <= 0:
        raise ValueError("temperature must be positive")

    model = model if hasattr(model, "skiplist") else model.module
    query_embeddings = F.normalize(
        outputs["query"],
        p=2,
        dim=-1,
    )
    document_embeddings = F.normalize(
        outputs["document"],
        p=2,
        dim=-1,
    )
    query_mask = (
        None
        if model.do_query_expansion
        else inputs["query"]["attention_mask"].bool()
    )
    document_mask = inputs["document"]["attention_mask"].bool()
    if model.skiplist:
        document_mask = torch.logical_and(
            document_mask,
            model.skiplist_mask(inputs["document"]["input_ids"]),
        )

    batch_size = query_embeddings.size(0)
    num_documents = document_embeddings.size(0)
    if batch_size == 0 or num_documents % batch_size != 0:
        raise ValueError(
            "The document batch size must be a non-zero multiple of the query "
            "batch size"
        )
    documents_per_query = num_documents // batch_size

    if gather_across_devices and is_distributed():
        document_embeddings = dist_gather_with_grads(document_embeddings)
        document_mask = dist_gather(document_mask)

    scores = model.colbert_score(
        queries_embeddings=query_embeddings,
        documents_embeddings=document_embeddings,
        queries_mask=query_mask,
        documents_mask=document_mask,
    )

    labels = torch.arange(batch_size, device=query_embeddings.device) * documents_per_query
    if gather_across_devices and is_distributed():
        labels += get_rank() * batch_size * documents_per_query

    loss = F.cross_entropy(scores / temperature, labels)

    if not return_score_margins:
        return loss

    positive_scores = scores.gather(1, labels.unsqueeze(1)).squeeze(1)
    negative_scores = scores.masked_fill(
        F.one_hot(labels, num_classes=scores.size(1)).bool(),
        -torch.inf,
    )
    score_margins = positive_scores - negative_scores.max(dim=1).values
    return loss, score_margins
