import torch
import torch.nn.functional as F
from torch import nn


class GRN(nn.Module):
    """GRN model"""

    def __init__(self):
        super().__init__()