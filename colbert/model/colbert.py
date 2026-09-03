from __future__ import annotations

import string
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from transformers import AutoModel, AutoTokenizer


def _hidden_size(model: nn.Module) -> int:
    for name in ("hidden_size", "d_model", "dim"):
        value = getattr(model.config, name, None)
        if isinstance(value, int):
            return value
    raise ValueError(
        "Cannot infer the base model hidden size; expected config.hidden_size, "
        "config.d_model, or config.dim."
    )


class ColBERT(nn.Module):
    def __init__(
        self,
        base_model_name_or_path: str,
        dim: int = 128,
        query_prefix: str = "[Q]",
        document_prefix: str = "[D]",
        query_length: int = 32,
        document_length: int = 180,
        skiplist_words: list[str] | None = None,
        do_query_expansion: bool = False,
        attend_to_expansion_tokens: bool = False,
    ) -> None:
        super().__init__()
        self.base_model_name_or_path = base_model_name_or_path
        self.dim = dim
        self.query_prefix = query_prefix
        self.document_prefix = document_prefix
        self.query_length = query_length
        self.document_length = document_length
        self.do_query_expansion = do_query_expansion
        self.attend_to_expansion_tokens = attend_to_expansion_tokens
        self.skiplist_words = list(
            string.punctuation if skiplist_words is None else skiplist_words
        )

        self.base_model = AutoModel.from_pretrained(base_model_name_or_path)
        self.tokenizer = AutoTokenizer.from_pretrained(base_model_name_or_path)
        self.linear = nn.Linear(_hidden_size(self.base_model), dim, bias=False)

        self._install_prefix_tokens()

    def _config(self) -> dict[str, Any]:
        return {
            "base_model_name_or_path": self.base_model_name_or_path,
            "dim": self.dim,
            "query_prefix": self.query_prefix,
            "document_prefix": self.document_prefix,
            "query_length": self.query_length,
            "document_length": self.document_length,
            "skiplist_words": self.skiplist_words,
            "do_query_expansion": self.do_query_expansion,
            "attend_to_expansion_tokens": self.attend_to_expansion_tokens,
        }

    def save_pretrained(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"config": self._config(), "state_dict": self.state_dict()},
            path,
        )

    save_pretained = save_pretrained

    @classmethod
    def from_pretrained(cls, path: str | Path) -> "ColBERT":
        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=True,
        )
        model = cls(**checkpoint["config"])
        model.load_state_dict(checkpoint["state_dict"])
        return model

    def _install_prefix_tokens(self) -> None:
        self.tokenizer.add_special_tokens(
            {
                "additional_special_tokens": [
                    self.query_prefix,
                    self.document_prefix,
                ]
            },
            replace_extra_special_tokens=False,
        )

        if self.base_model.get_input_embeddings() is None:
            raise ValueError("The base model does not expose input embeddings")
        self.base_model.resize_token_embeddings(len(self.tokenizer))

        self.query_prefix_id = self.tokenizer.convert_tokens_to_ids(self.query_prefix)
        self.document_prefix_id = self.tokenizer.convert_tokens_to_ids(
            self.document_prefix
        )
        self.skiplist = [
            self.tokenizer.convert_tokens_to_ids(word) for word in self.skiplist_words
        ]
        self.register_buffer(
            "_skiplist_ids",
            torch.tensor(self.skiplist, dtype=torch.long),
            persistent=False,
        )

    @staticmethod
    def insert_prefix_token(input_ids: Tensor, prefix_id: int) -> Tensor:
        B, L = input_ids.shape
        out = input_ids.new_empty((B, L + 1))
        out[:, 0] = input_ids[:, 0]
        out[:, 1] = prefix_id
        out[:, 2:] = input_ids[:, 1:]
        return out

    def skiplist_mask(self, input_ids: Tensor) -> Tensor:
        return ~torch.isin(input_ids, self._skiplist_ids)

    def tokenize(
        self,
        texts: list[str],
        is_query: bool = True,
        pad: bool = False,
    ) -> dict[str, Tensor]:
        max_length = self.query_length if is_query else self.document_length
        prefix_id = self.query_prefix_id if is_query else self.document_prefix_id
        expand_query = is_query and self.do_query_expansion
        padding = "max_length" if pad or expand_query else "longest"

        tokenized_outputs = self.tokenizer(
            texts,
            max_length=max_length - 1,
            padding=padding,
            truncation=True,
            return_tensors="pt",
        )
        tokenized_outputs["input_ids"] = self.insert_prefix_token(
            tokenized_outputs["input_ids"], prefix_id
        )
        tokenized_outputs["attention_mask"] = self.insert_prefix_token(
            tokenized_outputs["attention_mask"], 1
        )
        if "token_type_ids" in tokenized_outputs:
            tokenized_outputs["token_type_ids"] = self.insert_prefix_token(
                tokenized_outputs["token_type_ids"], 0
            )
        if expand_query:
            pad_token_id = self.tokenizer.pad_token_id
            mask_token_id = self.tokenizer.mask_token_id
            if pad_token_id is None or mask_token_id is None:
                raise ValueError(
                    "Query expansion requires tokenizer pad and mask tokens"
                )
            input_ids = tokenized_outputs["input_ids"]
            input_ids[input_ids == pad_token_id] = mask_token_id

            if self.attend_to_expansion_tokens:
                tokenized_outputs["attention_mask"].fill_(1)

        return tokenized_outputs

    def forward(self, inputs: dict[str, Tensor]) -> Tensor:
        outputs = self.base_model(**inputs)

        if hasattr(outputs, "last_hidden_state"):
            hidden_states = outputs.last_hidden_state
        elif isinstance(outputs, (tuple, list)) and outputs:
            hidden_states = outputs[0]
        else:
            raise TypeError(
                "The base model must return last_hidden_state or a tuple whose "
                "first value contains hidden states."
            )

        return self.linear(hidden_states)

    @staticmethod
    def colbert_score(
        queries_embeddings: Tensor,
        documents_embeddings: Tensor,
        queries_mask: Tensor | None = None,
        documents_mask: Tensor | None = None,
        pairwise: bool = False,
    ) -> Tensor:
        if pairwise:
            assert documents_embeddings.size(0) % queries_embeddings.size(0) == 0, (
                "The number of queries does not match the number of documents."
            )
            documents_embeddings = documents_embeddings.view(
                queries_embeddings.size(0), -1, *documents_embeddings.shape[1:]
            )
            if documents_mask is not None:
                documents_mask = documents_mask.view(
                    queries_embeddings.size(0), -1, documents_mask.size(-1)
                )
            scores = torch.einsum(
                "qid,qnjd->qnij", queries_embeddings, documents_embeddings
            )
        else:
            scores = torch.einsum(
                "qih,djh->qdij", queries_embeddings, documents_embeddings
            )

        if documents_mask is not None:
            mask = (
                documents_mask.unsqueeze(2)
                if pairwise
                else documents_mask.unsqueeze(0).unsqueeze(2)
            )
            scores = scores.masked_fill(mask=~mask, value=-1e2)

        scores = scores.max(dim=-1).values
        if queries_mask is None:
            return scores.sum(dim=-1)

        mask = queries_mask.unsqueeze(1).to(scores.dtype)
        return (scores * mask).sum(dim=-1) / mask.sum(dim=-1).clamp_min(1)
