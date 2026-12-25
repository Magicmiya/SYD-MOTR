# Modified from MeMOTR (https://github.com/MCG-NJU/MeMOTR)
import copy
import math
import torch
import torch.nn as nn


def logits_to_scores(logits: torch.Tensor):
    return logits.sigmoid()


def get_clones(module, n):
    return nn.ModuleList([copy.deepcopy(module) for i in range(n)])


def bias_init_with_prob(prior_prob=0.01):
    """initialize conv/fc bias value according to a given probability value."""
    bias_init = float(-math.log((1 - prior_prob) / prior_prob))
    return bias_init
