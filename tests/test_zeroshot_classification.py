"""Average precision must not depend on the order of equally scored images."""

from itertools import permutations

import pytest
import torch
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, TensorDataset

from clip_benchmark.metrics.zeroshot_classification import (
    average_precision_per_class,
    evaluate,
)


def assert_ap_close(actual, expected):
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert torch.allclose(actual, expected, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
@pytest.mark.parametrize(
    "label_dtype", [torch.bool, torch.int64, torch.float32]
)
def test_average_precision_groups_equal_scores(dtype, label_dtype):
    scores = torch.zeros(4, 1, dtype=dtype)
    targets = torch.tensor([[1], [0], [1], [0]], dtype=label_dtype)
    for order in permutations(range(4)):
        result = average_precision_per_class(
            scores[list(order)], targets[list(order)]
        )
        assert_ap_close(result, torch.tensor([0.5]))


@pytest.mark.parametrize(
    "scores,targets,expected",
    [
        ([[0.9], [0.5], [0.5], [0.1]], [[1], [1], [0], [0]], [5 / 6]),
        ([[-0.1], [-0.5], [-0.5]], [[0], [1], [0]], [1 / 3]),
        ([[0.5, 1], [0.5, 0]], [[1, 1], [0, 0]], [0.5, 1]),
        ([[1, 0], [0, 0]], [[0, 0], [0, 0]], [0, 0]),
        ([[0.5], [0.5]], [[1], [1]], [1]),
    ],
)
def test_average_precision_at_score_thresholds(scores, targets, expected):
    result = average_precision_per_class(
        torch.tensor(scores), torch.tensor(targets)
    )
    assert_ap_close(
        result, torch.tensor(expected, dtype=torch.float32)
    )


@pytest.mark.parametrize("shape", [(0, 3), (4, 0), (0, 0)])
def test_average_precision_empty_inputs(shape):
    result = average_precision_per_class(
        torch.empty(shape), torch.zeros(shape)
    )
    assert_ap_close(result, torch.zeros(shape[1]))


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
def test_average_precision_without_ties_matches_reference(dtype):
    generator = torch.Generator().manual_seed(74)
    scores = torch.stack(
        [torch.randperm(41, generator=generator) for _ in range(4)], dim=1
    ).to(dtype)
    targets = torch.randint(0, 2, (41, 4), generator=generator)
    original_scores, original_targets = scores.clone(), targets.clone()
    expected = average_precision_score(
        targets.numpy(), scores.double().numpy(), average=None
    )
    result = average_precision_per_class(scores, targets)
    assert_ap_close(
        result, torch.tensor(expected, dtype=torch.float32)
    )
    assert torch.equal(scores, original_scores)
    assert torch.equal(targets, original_targets)
    assert result.device.type == "cpu"


def test_multilabel_evaluation_is_invariant_to_tied_image_order():
    class ConstantCLIP:
        def encode_image(self, images):
            return images

        def encode_text(self, texts):
            return torch.ones(len(texts), 2)

    def tokenizer(texts):
        return torch.zeros(len(texts), 1, dtype=torch.long)

    images = torch.ones(2, 2)
    targets = torch.tensor([[1], [0]])
    for order in ([0, 1], [1, 0]):
        dataset = TensorDataset(images[order], targets[order])
        dataset.classes = ["object"]
        metrics = evaluate(
            ConstantCLIP(), DataLoader(dataset, batch_size=2), tokenizer,
            dataset.classes, ["{c}"], "cpu", amp=False,
        )
        assert metrics["mean_average_precision"] == pytest.approx(0.5)
