import torch
import torch.nn as nn

from utils.ExpConfigs import ExpConfigs

class Loss(nn.Module):
    """
    Huber (Smooth L1) loss，带掩码。

    Huber 是 MSE（小残差）与 MAE（大残差）的折中：
      loss(r) = 0.5 * r^2                     if |r| <= delta
              = delta * (|r| - 0.5 * delta)    otherwise

    - delta 越大越接近 MSE（预测条件均值，MSE 低但 MAE 可能偏高）；
    - delta 越小越接近 MAE（预测条件中位数，MAE 低）。
    对重尾/尖峰的 Sensor 数据，适当 delta 可同时压低 MSE 与 MAE。

    可通过 --huber_delta 调整（默认 0.1）。
    """
    def __init__(self, configs: ExpConfigs):
        super(Loss, self).__init__()
        self.delta = float(getattr(configs, 'huber_delta', 0.1))

    def forward(self, pred, true, mask=None, **kwargs):
        if mask is None:
            mask = torch.ones_like(true, device=true.device)

        residual = (pred - true) * mask
        num_eval = mask.sum()

        abs_r = residual.abs()
        loss = torch.where(
            abs_r <= self.delta,
            0.5 * residual ** 2,
            self.delta * (abs_r - 0.5 * self.delta)
        )

        return {
            "loss": loss.sum() / (num_eval if num_eval > 0 else 1)
        }
