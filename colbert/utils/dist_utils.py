from __future__ import annotations

import torch
import torch.distributed as dist
from torch import Tensor
from torch.distributed.nn.functional import all_gather as all_gather_grads


def pad_across_ranks(tensor: Tensor) -> Tensor:
    """Right-pad rank-local tensors to a shared length along dimension 1.

    Args:
        tensor: A tensor shaped ``[B, L, ...]``. All ranks must use matching
            shapes except for the length dimension ``L``.

    Returns:
        A tensor shaped ``[B, max(L), ...]``, padded with zeros on the right.
    """
    world_size = get_world_size()

    local_length = torch.tensor(tensor.size(1), device=tensor.device)
    lengths = [torch.empty_like(local_length) for _ in range(world_size)]
    dist.all_gather(lengths, local_length)

    max_length = int(max(lengths).item())
    padding_length = max_length - tensor.size(1)

    if padding_length > 0:
        padding_shape = (tensor.size(0), padding_length, *tensor.shape[2:])
        tensor = torch.cat(
            (tensor, tensor.new_zeros(padding_shape)),
            dim=1,
        )

    return tensor


def _prepare_for_gather(tensor: Tensor) -> Tensor:
    """Pad tensors with a length dimension and ensure contiguous storage."""
    if tensor.ndim > 1:
        tensor = pad_across_ranks(tensor)
    return tensor.contiguous()


def dist_gather(tensor: Tensor) -> Tensor:
    """Gather a tensor from every rank without cross-rank gradients.

    Tensors shaped ``[B, L, ...]`` may have different values of ``L`` across
    ranks; they are padded to the largest rank-local length before gathering.
    The gathered tensors are concatenated along dimension 0.
    """
    tensor = _prepare_for_gather(tensor)
    world_size = get_world_size()

    gathered = [torch.empty_like(tensor) for _ in range(world_size)]
    dist.all_gather(gathered, tensor)

    # ``dist.all_gather`` does not preserve autograd history. Restore the local
    # tensor so gradients still flow to this rank's input.
    gathered[get_rank()] = tensor
    return torch.cat(gathered, dim=0)


def dist_gather_with_grads(tensor: Tensor) -> Tensor:
    """Gather and concatenate rank-local tensors while preserving gradients.

    Tensors shaped ``[B, L, ...]`` may have different values of ``L`` across
    ranks; they are padded to the largest rank-local length before gathering.
    """
    return torch.cat(all_gather_grads(_prepare_for_gather(tensor)), dim=0)


def is_distributed() -> bool:
    """Return whether a distributed process group is available and active."""
    return dist.is_available() and dist.is_initialized()


def get_rank() -> int:
    """Return the current process rank, or zero outside distributed mode."""
    return dist.get_rank() if is_distributed() else 0


def get_world_size() -> int:
    """Return the process-group size, or one outside distributed mode."""
    return dist.get_world_size() if is_distributed() else 1
