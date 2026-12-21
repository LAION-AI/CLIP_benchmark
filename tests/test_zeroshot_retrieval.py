"""Tests for image and text retrieval recall."""

import torch

from clip_benchmark.metrics.zeroshot_retrieval import recall_at_k


def test_recall_at_k_without_expanding_the_pair_matrix():
    # Four captions for three images. The first image has two captions.
    scores = torch.tensor([
        [0.9, 0.4, 0.2],
        [0.1, 0.8, 0.2],
        [0.7, 0.5, 0.9],
        [0.1, 0.3, 0.4],
    ])
    positives = torch.tensor([
        [True, False, False],
        [True, False, False],
        [False, True, False],
        [False, False, True],
    ])

    # Catch a batch x k x candidates allocation without a large fixture.
    class CheckSize(torch.overrides.TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            if isinstance(result, torch.Tensor):
                assert result.numel() <= scores.numel()
            return result

    with CheckSize():
        assert recall_at_k(scores, positives, 2).tolist() == [1, 0, 0, 1]
        assert recall_at_k(scores.T, positives.T, 2).tolist() == [0.5, 1, 1]
