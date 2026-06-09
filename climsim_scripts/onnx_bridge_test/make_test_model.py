#!/usr/bin/env python3
"""Create a tiny ONNX model plus reference input/output text files for the
standalone Fortran bridge test (test_ort_bridge.F90).

The model is a small random MLP with the same input/output widths as the
v4 MMF NN emulator interface (1525 -> 368) and a dynamic batch dimension,
so the test exercises exactly the tensor shapes and layout the E3SM side
uses. The ONNX IR version is clamped to 8 so the file loads with old
onnxruntime releases (1.14.x is the newest line with CUDA 11.x binaries,
required on Perlmutter because YAKL needs cudatoolkit 11.7).

Requires: onnx and numpy. If torch is available the model is built and
exported with torch.onnx.export (mirroring the real workflow); otherwise an
equivalent MLP graph is assembled directly with the onnx package, so the
test can run on machines without PyTorch.
"""

import argparse
import os

import numpy as np

try:
    import torch
    import torch.nn as nn

    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False


def export_onnx(model, example_input, path, opset):
    kwargs = dict(
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
        opset_version=opset,
    )
    try:
        # newer torch: be explicit about using the stable TorchScript-based
        # exporter for this tiny test model
        torch.onnx.export(model, (example_input,), path, dynamo=False, **kwargs)
    except TypeError:
        torch.onnx.export(model, (example_input,), path, **kwargs)


def clamp_ir_version(path, max_ir=8):
    import onnx

    m = onnx.load(path)
    if m.ir_version > max_ir:
        m.ir_version = max_ir
        onnx.save(m, path)


def write_matrix(path, mat):
    with open(path, "w") as f:
        f.write(f"{mat.shape[0]} {mat.shape[1]}\n")
        np.savetxt(f, mat, fmt="%.9e")


def make_with_torch(args):
    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Linear(args.in_features, args.hidden),
        nn.ReLU(),
        nn.Linear(args.hidden, args.out_features),
    ).eval()

    x = torch.randn(args.batch, args.in_features)
    with torch.no_grad():
        y = model(x)

    model_path = os.path.join(args.outdir, "test_model.onnx")
    export_onnx(model, x, model_path, args.opset)
    return model_path, x.numpy(), y.numpy()


def make_with_onnx_only(args):
    """Assemble the same MLP (MatMul/Add/Relu/MatMul/Add) directly as an
    ONNX graph and compute the reference output with numpy."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(0)
    w1 = rng.standard_normal((args.in_features, args.hidden)).astype(np.float32) * 0.05
    b1 = rng.standard_normal(args.hidden).astype(np.float32) * 0.05
    w2 = rng.standard_normal((args.hidden, args.out_features)).astype(np.float32) * 0.05
    b2 = rng.standard_normal(args.out_features).astype(np.float32) * 0.05

    nodes = [
        helper.make_node("MatMul", ["input", "w1"], ["h1"]),
        helper.make_node("Add", ["h1", "b1"], ["h2"]),
        helper.make_node("Relu", ["h2"], ["h3"]),
        helper.make_node("MatMul", ["h3", "w2"], ["h4"]),
        helper.make_node("Add", ["h4", "b2"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes,
        "bridge_test_mlp",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["batch", args.in_features])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, ["batch", args.out_features])],
        initializer=[
            numpy_helper.from_array(w1, "w1"),
            numpy_helper.from_array(b1, "b1"),
            numpy_helper.from_array(w2, "w2"),
            numpy_helper.from_array(b2, "b2"),
        ],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", args.opset)]
    )
    model.ir_version = 8
    onnx.checker.check_model(model)
    model_path = os.path.join(args.outdir, "test_model.onnx")
    onnx.save(model, model_path)

    x = rng.standard_normal((args.batch, args.in_features)).astype(np.float32)
    y = np.maximum(x @ w1 + b1, 0.0) @ w2 + b2
    return model_path, x, y


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--in-features", type=int, default=1525)
    p.add_argument("--out-features", type=int, default=368)
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--outdir", default=".")
    args = p.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    if HAVE_TORCH:
        model_path, x, y = make_with_torch(args)
    else:
        print("torch not available; building the test graph with onnx directly")
        model_path, x, y = make_with_onnx_only(args)
    clamp_ir_version(model_path)

    write_matrix(os.path.join(args.outdir, "test_input.txt"), x)
    write_matrix(os.path.join(args.outdir, "test_output_expected.txt"), y)

    print(f"wrote {model_path}")
    print(f"wrote test_input.txt ({args.batch} x {args.in_features})")
    print(f"wrote test_output_expected.txt ({args.batch} x {args.out_features})")


if __name__ == "__main__":
    main()
