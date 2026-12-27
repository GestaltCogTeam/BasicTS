# pylint: disable=wrong-import-position

import os
import sys

import torch

sys.path.append(os.path.abspath(__file__ + "/../../../src/"))

from basicts.metrics import masked_huber


def test_masked_huber_mean():
    prediction = torch.tensor([1., 9., 4.], requires_grad=True)
    targets = torch.tensor([0., float("nan"), 1.])
    mask = torch.tensor([True, False, True])

    actual = masked_huber(prediction, targets, mask, delta=2.)
    expected = torch.nn.HuberLoss(delta=2.)(prediction[mask], targets[mask])

    torch.testing.assert_close(actual, expected)
    actual.backward()
    torch.testing.assert_close(prediction.grad, torch.tensor([0.5, 0., 1.]))


def test_masked_huber_all_masked():
    prediction = torch.tensor([2., 3.], requires_grad=True)
    loss = masked_huber(prediction, torch.zeros_like(prediction), torch.tensor([False, False]))

    torch.testing.assert_close(loss, torch.tensor(0.))
    loss.backward()
    torch.testing.assert_close(prediction.grad, torch.zeros_like(prediction))


def test_masked_huber_other_reductions():
    prediction = torch.tensor([2., 3.])
    targets = torch.zeros_like(prediction)
    mask = torch.tensor([True, False])

    torch.testing.assert_close(masked_huber(prediction, targets, mask, reduction="none"), torch.tensor([1.5, 0.]))
    torch.testing.assert_close(masked_huber(prediction, targets, mask, reduction="sum"), torch.tensor(1.5))
