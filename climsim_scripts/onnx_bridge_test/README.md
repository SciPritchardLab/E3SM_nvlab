# Standalone ONNX Runtime bridge test

This directory tests the exact Fortran → C → ONNX Runtime bridge that the
MMF NN emulator uses for online hybrid inference
(`components/eam/src/physics/crm/samxx/ort_c_bridge.c` and
`mmf_onnx_inference.F90`), without building E3SM. It loads an ONNX model,
runs a `[batch, 1525] -> [batch, 368]` float32 inference, and compares
against reference outputs.

Use it to validate a new machine, a new onnxruntime install, or the CUDA
execution provider in seconds before attempting a full hybrid run.

## 1. Get ONNX Runtime

On Perlmutter (or any CUDA 11.7 machine), use the 1.14.1 GPU binaries — the
newest prebuilt line built against CUDA 11.x (see
`../perlmutter_scripts/setup_onnxruntime_on_perlmutter.md`):

```bash
wget https://github.com/microsoft/onnxruntime/releases/download/v1.14.1/onnxruntime-linux-x64-gpu-1.14.1.tgz
tar xzf onnxruntime-linux-x64-gpu-1.14.1.tgz
export ONNXRUNTIME_ROOT=$PWD/onnxruntime-linux-x64-gpu-1.14.1
```

For a CPU-only check on any machine, the plain
`onnxruntime-linux-x64-1.14.1.tgz` package works the same way.

## 2. Generate the test model and reference data

```bash
python3 make_test_model.py --outdir build
```

Uses PyTorch's ONNX exporter if torch is installed, otherwise assembles an
equivalent MLP directly with the `onnx` package. Either way the model has a
dynamic batch dimension and ONNX IR version <= 8 so it loads with
onnxruntime 1.14.x.

## 3. Build and run

```bash
cd build
cmake .. && make    # picks up $ONNXRUNTIME_ROOT
./test_ort_bridge test_model.onnx test_input.txt test_output_expected.txt cpu
```

On a GPU node (e.g. `salloc -C gpu --gpus 1 ...` on Perlmutter, with
`cudatoolkit/11.7` and `cudnn` modules loaded):

```bash
./test_ort_bridge test_model.onnx test_input.txt test_output_expected.txt cuda
```

Expected output ends with `PASS`. A nonzero exit code plus the ONNX Runtime
error message means the environment (library paths, CUDA, cuDNN) needs
fixing — the same fix will apply to the full E3SM build, which is the point
of this test.

You can also point the test at a real exported emulator model (e.g. from
`climsim-kaggle-edition/evaluation/online/export_onnx_wrapper.py` with
`--save-test-data`) to validate the production model file itself.
