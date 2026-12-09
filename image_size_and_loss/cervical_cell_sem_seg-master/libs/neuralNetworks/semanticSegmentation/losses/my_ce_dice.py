
import torch
import torch.nn as nn
import torch.nn.functional as F
from segmentation_models_pytorch.losses.dice import DiceLoss
from torch.nn import BCEWithLogitsLoss
from libs.neuralNetworks.semanticSegmentation.losses.my_loss_sem_seg import FocalTverskyLoss
# from segmentation_models_pytorch.losses.soft_bce import SoftBCEWithLogitsLoss


class CE_Dice_combine_Loss(nn.Module):
    def __init__(self, weight_bce=1, weight_dice=1, pos_weight=1.0):
        super(CE_Dice_combine_Loss, self).__init__()
        self.weight_bce = weight_bce
        self.weight_dice = weight_dice
        self.dice = DiceLoss()
        self.cross_entropy = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    def forward(self, output, target):
        CE_loss = self.weight_bce * self.cross_entropy(output, target)
        dice_loss = self.weight_dice * self.dice(output, target)
        total_loss = CE_loss + dice_loss / (self.weight_bce + self.weight_dice)
        return total_loss


class DiceBCELoss(nn.Module):
    def __init__(self, pos_weight=1.0):
        super().__init__()
        self.dice = DiceLoss(mode='binary', from_logits=True)
        self.bce = BCEWithLogitsLoss(pos_weight=pos_weight)

    def forward(self, logits, target):
        return self.dice(logits, target) + self.bce(logits, target)


class FocalTverskyDiceBCELoss(nn.Module):
    def __init__(self, wseg, pos_weight=1.0, alpha=0.3, beta=0.7, gamma=4 / 3):
        super().__init__()
        self.wseg = wseg
        self.dice_bce = DiceBCELoss(pos_weight=pos_weight)
        self.focal_tversky = FocalTverskyLoss(alpha=alpha, beta=beta, gamma=gamma)

    def forward(self, logits, target):
        return (
            self.wseg * self.dice_bce(logits, target)
            + self.focal_tversky(logits, target)
        )

