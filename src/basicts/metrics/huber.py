import torch
from torch.nn import HuberLoss


def masked_huber(prediction: torch.Tensor, targets: torch.Tensor, targets_mask: torch.Tensor, reduction='mean', delta=1.0) -> torch.Tensor:
    """
    Calculate the Masked Huber Loss between predicted and target values,
    ignoring entries excluded by the target mask.

    The Huber Loss is a combination of the mean squared error and the mean absolute error,
    making it less sensitive to outliers in the data.

    Args:
        prediction (torch.Tensor): The predicted values as a tensor.
        targets (torch.Tensor): The ground truth values as a tensor with the same shape as `prediction`.
        targets_mask (torch.Tensor): Boolean mask of valid entries, or None to use all entries.
        reduction (str, optional): Specifies the reduction to apply to the output: 'none' | 'mean' | 'sum'.
        delta (float, optional): Specifies the threshold at which to change between delta-scaled L1 and L2 loss. The value must be positive. Default: 1.0

    Returns:
        torch.Tensor: The mean over valid entries (zero if all are masked), the sum,
            or the elementwise loss depending on the reduction.
    """

    mask = targets_mask if targets_mask is not None else torch.ones_like(targets)

    mask = mask.float()
    prediction, targets = prediction * mask, targets * mask

    prediction = torch.nan_to_num(prediction)
    targets = torch.nan_to_num(targets)

    if reduction == 'mean' and targets_mask is not None:
        loss = HuberLoss('sum', delta)(prediction, targets)
        return loss / mask.expand_as(targets).count_nonzero().clamp_min(1)

    return HuberLoss(reduction, delta)(prediction, targets)
