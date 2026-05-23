import torch
from torch import nn
import torch.nn.functional as F

class BCEFocalLoss(nn.Module):
    def __init__(self, alpha=1, gamma=2, reduction=None):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        BCE_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='mean')
        pt = torch.exp(-BCE_loss)
        F_loss = self.alpha * (1 - pt) ** self.gamma * BCE_loss

        if self.reduction == 'mean':
            return F_loss.mean()
        elif self.reduction =='sum':
            return F_loss.sum()
        else:
            return F_loss

# https://github.com/Alibaba-MIIL/ASL/tree/main/src/loss_functions
class AsymmetricLoss(nn.Module):
    def __init__(self,
                 gamma_neg=4,
                 gamma_pos=0,
                 clip=0.05,
                 eps=1e-8):
        super(AsymmetricLoss, self).__init__()

        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.eps = eps

    def forward(self, x, y):
        """"
        Parameters
        ----------
        x: input logits
        y: targets (multi-label binarized vector)
        """

        # Calculating Probabilities
        x_sigmoid = torch.sigmoid(x)
        xs_pos = x_sigmoid
        xs_neg = 1 - x_sigmoid

        # Asymmetric Clipping
        if self.clip is not None and self.clip > 0:
            xs_neg = (xs_neg + self.clip).clamp(max=1)

        # Basic CE calculation
        los_pos = y * torch.log(xs_pos.clamp(min=self.eps))
        los_neg = (1 - y) * torch.log(xs_neg.clamp(min=self.eps))
        loss = los_pos + los_neg

        # Asymmetric Focusing
        pt0 = xs_pos * y
        pt1 = xs_neg * (1 - y)  # pt = p if t > 0 else 1-p
        pt = pt0 + pt1
        one_sided_gamma = self.gamma_pos * y + self.gamma_neg * (1 - y)
        one_sided_w = torch.pow(1 - pt, one_sided_gamma)
        loss *= one_sided_w

        return -loss

class CombineLoss(nn.Module):
    def __init__(self,c_w=0.1,y_w=1.0,c_loss='bce',y_loss='bce',gamma_neg=4,gamma_pos=0):
        super().__init__()
        if c_loss == 'bce':
            self.c_loss = nn.BCEWithLogitsLoss(reduction='none')
        elif c_loss == 'focal':
            self.c_loss = BCEFocalLoss(reduction='none')
        elif c_loss == 'asy':
            self.c_loss = AsymmetricLoss(gamma_neg=gamma_neg, gamma_pos=gamma_pos)
        if y_loss == 'bce':
            self.y_loss = nn.BCEWithLogitsLoss(reduction='mean')
        elif y_loss == 'focal':
            self.y_loss = BCEFocalLoss(reduction='mean')
        self.c_w = c_w
        self.y_w = y_w

    def forward(self,logits,labels):
        # 最后一个是类别
        cid = logits.shape[1] - 1
        concept_logits = logits[:,0:cid]
        concept_labels = labels[:,0:cid]
        logit = logits[:,-1]
        label = labels[:,-1]
        class_loss = self.y_loss(logit, label)
        if self.c_w > 0:
            concept_loss = self.c_loss(concept_logits, concept_labels)
            concept_loss = torch.mean(concept_loss,dim=0)
            concept_loss = concept_loss.sum()
            loss = self.c_w*concept_loss+self.y_w*class_loss
        else:
            loss = class_loss
        return loss
