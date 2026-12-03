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

# Export

def pack(codes): # shifts the tokens up one
    q = (codes.reshape(-1) + 1).astype(mx.uint8) # -1, 0, +1 become 0, 1, 2
    q = mx.pad(q, (0, (-q.size) % 4)) # 4 weights per byte, so pad to a multiple of 4
    q = q.reshape(-1, 4)
    return q[:, 0] | (q[:, 1] << 2) | (q[:, 2] << 4) | (q[:, 3] << 6) # 2 bits each

def unpack(packed, shape): # shifts the tokens back down one
    n = shape[0] * shape[1]
    q = mx.stack([(packed >> s) & 3 for s in (0, 2, 4, 6)], axis=1).reshape(-1)[:n] # 4 weights out of each byte
    return (q.astype(mx.int8) - 1).reshape(shape) # back to -1, 0, +1

def export(model: nn.Module, path: str): # saves each packed layer
    tensors = {}
    for name, module in tree_flatten(model.leaf_modules(), is_leaf=nn.Module.is_module):
        if isinstance(module, BitLinear):
            codes, scale = ternary_codes(module.weight.astype(mx.float32))
            tensors[f"{name}.weight_packed"] = pack(codes)
            tensors[f"{name}.weight_scale"] = scale.astype(mx.float32).reshape(1)
            tensors[f"{name}.weight_shape"] = mx.array(module.weight.shape, dtype=mx.int32)
            if "bias" in module:
                tensors[f"{name}.bias"] = module.bias.astype(mx.float16)
        else:
            for key, value in tree_flatten(module.parameters()):
                tensors[f"{name}.{key}"] = value.astype(mx.float16) # everything else in float16
    mx.save_safetensors(path, tensors)

def load(model: nn.Module, path: str, dtype=mx.float32): # loads the normal Harkn model
    saved = mx.load(path)
    weights = []
    for key, value in saved.items():
        if key.endswith(".weight_packed"):
            name = key[: -len(".weight_packed")]
            shape = tuple(saved[f"{name}.weight_shape"].tolist())
            w = unpack(value, shape).astype(dtype) * saved[f"{name}.weight_scale"].astype(dtype)
            weights.append((f"{name}.weight", w))
        elif not key.endswith((".weight_scale", ".weight_shape")):
            weights.append((key, value.astype(dtype)))
    model.load_weights(weights) # a normal model again: same answers, unpacked in memory
    return model

