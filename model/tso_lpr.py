import torch

from model.gp_lpr.LPR_model import LPR_SA_model as GP_LPR
from model.mambairv2 import MambaIRv2


class TSO_LPR(torch.nn.Module):
  def __init__(self, args):
    super(TSO_LPR, self).__init__()

    # SR module : MambaIRv2
    self.SR_module  = MambaIRv2()
    
    # OCR module : GP_LPR
    self.OCR_module = GP_LPR(args, head=2, inner=256, isl2Norm=True)

  def forward(self,x):
    sr_img = self.SR_module(x)
    sr_img = torch.clamp(sr_img, 0.0, 1.0)
    _, preds, _, perceptual = self.OCR_module(sr_img)

    return sr_img, preds, perceptual
