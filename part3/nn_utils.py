"""
Neural network utilities for Transformer implementation.
Contains basic building blocks: softmax, cross-entropy, gradient clipping, token accuracy, perplexity.
"""
# I acknowledge the use of GenAI (e.g. Cursor) to clarify loss functions and numerical stability.
# I used the outputs to understand cross-entropy and perplexity. I can explain and
# independently replicate the work in this file if asked by an instructor.

import torch
from torch import Tensor


def softmax(x: Tensor, dim: int = -1) -> Tensor:
    """
    Compute softmax along the specified dimension.
    
    Args:
        x: Input tensor of any shape
        dim: Dimension along which to compute softmax (default: -1)
    
    Returns:
        Tensor of same shape as input with softmax applied along dim
    """
    x_max = x.max(dim=dim, keepdim=True).values
    x_stable = x - x_max
    exp_x = torch.exp(x_stable)
    return exp_x / exp_x.sum(dim=dim, keepdim=True)


def cross_entropy(logits: Tensor, targets: Tensor) -> Tensor:
    """
    Compute cross-entropy loss.
    
    Args:
        logits: Unnormalized log probabilities of shape (N, C) where N is batch size
                and C is number of classes
        targets: Ground truth class indices of shape (N,)
    
    Returns:
        Scalar tensor containing the mean cross-entropy loss
    """
    log_probs = logits - logits.max(dim=-1, keepdim=True).values
    log_probs = log_probs - torch.log(torch.exp(log_probs).sum(dim=-1, keepdim=True))
    nll = -log_probs[torch.arange(logits.size(0), device=logits.device), targets]
    return nll.mean()


def gradient_clipping(parameters, max_norm: float) -> Tensor:
    """
    Clip gradients of parameters by global norm.
    
    Args:
        parameters: Iterable of parameters with gradients
        max_norm: Maximum allowed gradient norm
    
    Returns:
        The total norm of the gradients before clipping
    """
    grad_norms_sq = []
    device = None
    for p in parameters:
        if p.grad is not None:
            grad_norms_sq.append(p.grad.data.flatten().pow(2).sum())
            if device is None:
                device = p.device
    if not grad_norms_sq:
        return torch.tensor(0.0, device=device if device is not None else torch.device("cpu"))
    total_norm = torch.stack(grad_norms_sq).sum().sqrt()
    if total_norm.item() > max_norm:
        scale = max_norm / (total_norm + 1e-12)
        for p in parameters:
            if p.grad is not None:
                p.grad.data.mul_(scale)
    return total_norm


def token_accuracy(logits: Tensor, targets: Tensor, ignore_index: int = -100) -> Tensor:
    """
    Compute token-level accuracy for language modeling.
    
    Computes the fraction of tokens where the predicted token (argmax of logits)
    matches the target token, ignoring positions where target equals ignore_index.
    
    Args:
        logits: Predicted logits of shape (N, C) where N is the number of tokens
                and C is the vocabulary size
        targets: Ground truth token indices of shape (N,)
        ignore_index: Target value to ignore when computing accuracy (default: -100)
    
    Returns:
        Scalar tensor containing the accuracy (between 0 and 1)
    
    Example:
        >>> logits = torch.tensor([[2.0, 1.0, 0.5], [0.1, 3.0, 0.2], [1.0, 0.5, 2.5]])
        >>> targets = torch.tensor([0, 1, 2])
        >>> token_accuracy(logits, targets)
        tensor(1.)  # All predictions correct: argmax gives [0, 1, 2]
        
        >>> logits = torch.tensor([[2.0, 1.0], [0.1, 3.0], [1.0, 0.5]])
        >>> targets = torch.tensor([1, 1, 0])
        >>> token_accuracy(logits, targets)
        tensor(0.6667)  # 2 out of 3 correct
    """
    preds = logits.argmax(dim=-1)
    mask = targets != ignore_index
    if mask.sum().item() == 0:
        return torch.tensor(0.0, device=logits.device, dtype=logits.dtype)
    correct = (preds == targets).logical_and(mask)
    return correct.sum().float() / mask.sum().float()


def perplexity(logits: Tensor, targets: Tensor, ignore_index: int = -100) -> Tensor:
    """
    Compute perplexity for language modeling.
    
    Perplexity is defined as exp(cross_entropy_loss). It measures how well the
    probability distribution predicted by the model matches the actual distribution
    of the tokens. Lower perplexity indicates better prediction.
    
    Args:
        logits: Predicted logits of shape (N, C) where N is the number of tokens
                and C is the vocabulary size
        targets: Ground truth token indices of shape (N,)
        ignore_index: Target value to ignore when computing perplexity (default: -100)
    
    Returns:
        Scalar tensor containing the perplexity (always >= 1)
    
    Example:
        >>> # Perfect predictions (one-hot logits matching targets)
        >>> logits = torch.tensor([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]])
        >>> targets = torch.tensor([0, 1, 2])
        >>> perplexity(logits, targets)
        tensor(1.0001)  # Close to 1 (perfect)
        
        >>> # Uniform predictions (high uncertainty)
        >>> logits = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        >>> targets = torch.tensor([0, 1, 2])
        >>> perplexity(logits, targets)
        tensor(3.)  # Equal to vocab_size (worst case for uniform)
    """
    mask = targets != ignore_index
    valid_count = mask.sum()
    if valid_count.item() == 0:
        return torch.tensor(1.0, device=logits.device, dtype=logits.dtype)
    log_probs = logits - logits.max(dim=-1, keepdim=True).values
    log_probs = log_probs - torch.log(torch.exp(log_probs).sum(dim=-1, keepdim=True))
    valid_idx = mask.nonzero(as_tuple=True)[0]
    nll_valid = -log_probs[valid_idx, targets[valid_idx]]
    ce = nll_valid.sum() / valid_count.float()
    return torch.exp(ce)
