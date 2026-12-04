"""Harkn Export: pack the ternary model into a small file and check it still gives the same answers."""

import argparse # terminal options
import os # file sizes

import mlx.core as mx # imports MLX

import ternary # BitLinear, export and load
from model_mlx import N_BINS, Electro # the model

def main():
    p = argparse.ArgumentParser(description="Pack a ternary Harkn Orchestra checkpoint.")
    p.add_argument("--weights", required=True, help="e.g. runs/ternary_v1/best.safetensors")
    p.add_argument("--out", default="model_ternary.safetensors")
    args = p.parse_args()

    # The trained ternary model
    model = Electro()
    ternary.ternarize(model) # same layers as in training
    model.load_weights(args.weights)
    model.eval()

    # Pack it
    ternary.export(model, args.out)
    before, after = os.path.getsize(args.weights), os.path.getsize(args.out)
    print(f"{args.weights}: {before / 1e6:.1f} MB  ->  {args.out}: {after / 1e6:.1f} MB  ({before / after:.1f}x smaller)")

    # Check: load the small file into a plain model and compare answers on the same input
    small = ternary.load(Electro(), args.out)
    small.eval()
    spec = mx.random.normal((1, N_BINS, 300))
    frame_mask = mx.ones((1, 300), dtype=mx.bool_)
    tokens = model.generate(spec, frame_mask, max_tokens=40)
    a = model(spec, frame_mask, tokens)
    b = small(spec, frame_mask, tokens)
    same = (a.argmax(-1) == b.argmax(-1)).mean().item()
    print(f"same next-token choice: {same:.1%}   largest score difference: {mx.abs(a - b).max().item():.4f}")


if __name__ == "__main__":
    main()