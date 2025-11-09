import torch
from torch import nn

class DataUncertaintyBCELoss(nn.Module):
    def __init__(self):
        super(DataUncertaintyBCELoss, self).__init__()
        self.bce_loss = nn.BCELoss(reduction='none')  # 使用非归一化的BCE损失

    def forward(self, mu, sigma, y):
        # 计算BCE损失
        bce = self.bce_loss(mu, y)
        # 结合不确定性计算损失
        loss = 0.5 * (bce / sigma + torch.log(sigma + 1e-8))
        return torch.mean(loss)