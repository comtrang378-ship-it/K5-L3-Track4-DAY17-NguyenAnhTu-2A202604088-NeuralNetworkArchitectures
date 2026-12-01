
"""Bước 1 · Mạng nơ-ron "thô": chỉ có tensor, phép nhân ma trận và autograd.

Không nn.Linear, không optimizer, không F.cross_entropy.
"""

import math
import torch
import torch.nn as nn


class RawMLP(nn.Module):
    """784 -> hidden -> 10."""

    def __init__(self, hidden=64):
        super().__init__()

        # He initialization
        self.W1 = nn.Parameter(
            torch.randn(784, hidden) * math.sqrt(2 / 784)
        )
        self.b1 = nn.Parameter(torch.zeros(hidden))

        self.W2 = nn.Parameter(
            torch.randn(hidden, 10) * math.sqrt(2 / hidden)
        )
        self.b2 = nn.Parameter(torch.zeros(10))

    def forward(self, x):
        """x: (B, 1, 28, 28) -> logits (B, 10)."""

        # TODO-1a: Flatten ảnh
        x = x.reshape(x.shape[0], -1)

        # Hidden layer + ReLU
        x = torch.relu(x @ self.W1 + self.b1)

        # Output layer
        x = x @ self.W2 + self.b2

        return x


def cross_entropy(logits, y):
    """Trung bình của -log p(nhãn đúng)."""

    # TODO-1b: Log softmax ổn định số học
    log_probs = logits - torch.logsumexp(
        logits, dim=1, keepdim=True
    )

    # Lấy log probability của nhãn đúng
    correct_log_probs = log_probs.gather(
        dim=1,
        index=y.view(-1, 1)
    ).squeeze(1)

    # Trung bình loss trên batch
    loss = -correct_log_probs.mean()

    return loss


@torch.no_grad()
def sgd_step(params, lr):
    """Cập nhật tham số bằng SGD thủ công."""

    # TODO-1c
    for p in params:
        if p.grad is not None:
            p -= lr * p.grad
            p.grad = None
