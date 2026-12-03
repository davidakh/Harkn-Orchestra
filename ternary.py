"""Harkn Ternary: distilling the weights to only -1, 0, or +1."""

import mlx.core as mx # model math on Apple GPUs
import mlx.nn as nn # premade layers
from mlx.utils import tree_flatten, tree_map_with_path # walk the model's layers

# Rounding

def ternary_codes(w):
    scale = mx.abs(w).mean() + 1e-5 # average weight size per layer
    codes = mx.clip(mx.round(w / scale), -1, 1) # Rounds each weight into ternary
    return codes, scale # returns these equations

# BitLinear

class BitLinear(nn.Module): # a layer that thinks in ternary
    def __init__(self, in_dims: int, out_dims: int, bias: bool = True):
        super().__init__()
        self.weight = mx.zeros((out_dims, in_dims)) # full precision weights
        if bias: 
            self.bias = mx.zeros((out_dims,)) # biases stay full precision, they're tiny

    @classmethod
    def from_linear(cls, linear: nn.Linear): # starts from trained weights
        out_dims, in_dims = linear.weight.shape
        layer = cls(in_dims, out_dims, bias="bias" in linear)
        linear.weight = linear.weight # start with trained weights

        if "bias" in linear:
            layer.bias = linear.bias
        return layer

    def __call__(self, x):
        w = self.weight # weights
        codes, scale = ternary_codes(w)
        w_ternary = codes * scale # what the layer actually uses
        w = w + mx.stop_gradient(w_ternary - w) # forces the layer to compute with ternary weights and prevent dynamic gradient regression

        y = x @ w.T

        if "bias" in self:
            y = y + self.bias
        return y

# Convert
    
def ternarize(model: nn.Module, keep=("out",)) -> int:
    swapped = []

    def swap(path, module):
        if isinstance(module, nn.Linear) and path not in keep: # the output layer stays full precision
            swapped.append(path)
            return BitLinear.from_linear(module)
        return module

    leaves = tree_map_with_path(swap, model.leaf_modules(), is_leaf=nn.Module.is_module) # encodes the layers
    model.update_modules(leaves) # put the new layers into the model
    return len(swapped) # returns the converted layers

