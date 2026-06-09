# Setting up ONNX Runtime on Perlmutter (GPU hybrid runs)

The MMF NN emulator couples E3SM-MMF to a neural network through ONNX
Runtime's C API (Fortran → C → ONNX Runtime). This replaces the earlier
FTorch coupling, which broke when NERSC retired the `pytorch/2.0.1` module:
FTorch must link the LibTorch that matches the system PyTorch, and LibTorch
for PyTorch >= 2.6 requires CUDA toolkit 12.x, while the YAKL version used
by this E3SM-MMF branch (commit 4109dc0) only compiles with
`cudatoolkit/11.7`.

ONNX Runtime breaks that dependency chain because the `.onnx` model file
decouples the export side from the runtime side:

- **Export side** (Python, any modern environment): PyTorch 2.6+ with
  `torch.export`/`torch.onnx.export` writes the model. See
  `climsim-kaggle-edition/evaluation/online/export_onnx_wrapper.py`.
- **Runtime side** (E3SM, Fortran/C): **onnxruntime 1.14.1 GPU binaries**,
  the newest prebuilt line built against CUDA 11.x (1.14.1 was built with
  CUDA 11.6/cuDNN 8 and runs against the `cudatoolkit/11.7` libraries).
  Newer onnxruntime releases (1.18+ and the 1.2x line) require CUDA 12.x +
  cuDNN 9 and would reintroduce exactly the YAKL conflict we are avoiding.

The bridge code itself is version-agnostic (it uses
`OrtGetApiBase()->GetApi()` with only long-stable API entries), so if YAKL
is ever upgraded for CUDA 12, switching to a current onnxruntime is just a
matter of pointing `ONNXRUNTIME_ROOT` somewhere else and rebuilding.

## One-time install (shared directory)

No compilation is needed — onnxruntime ships prebuilt:

```bash
cd /global/cfs/cdirs/m4334/shared   # or wherever your project keeps shared software
wget https://github.com/microsoft/onnxruntime/releases/download/v1.14.1/onnxruntime-linux-x64-gpu-1.14.1.tgz
tar xzf onnxruntime-linux-x64-gpu-1.14.1.tgz
```

This yields `onnxruntime-linux-x64-gpu-1.14.1/{include,lib}` with
`libonnxruntime.so` and `libonnxruntime_providers_cuda.so`.

### cuDNN

The CUDA execution provider dlopens cuDNN 8.x at run time. Check what
NERSC provides:

```bash
module avail cudnn
```

and pick a cuDNN 8.x build for CUDA 11 (e.g. `cudnn/8.9.x` for cuda11).
If no suitable module exists, download the cuDNN 8.x tarball for CUDA 11
from NVIDIA into the same shared directory and remember its `lib/` path —
you will add it to `LD_LIBRARY_PATH` for the run (the example job script
does this for you via `CUDNN_ROOT`).

## Building E3SM with the bridge

The build needs exactly one thing: the `ONNXRUNTIME_ROOT` environment
variable at `case.build` time, pointing at the install prefix above. The
samxx CMake picks it up, compiles the in-tree bridge, links
`libonnxruntime.so` and records an rpath, so the executable finds the
library at run time without extra `LD_LIBRARY_PATH` settings. cuDNN is the
only run-time addition (see above).

The bridge is only required when `-DMMF_NN_EMULATOR` is in the CPP defs;
plain MMF builds need no ONNX Runtime at all.

See `example_job_submit_hybrid_onnx_withcuda.py` for a complete case
script. The relevant namelist settings are unchanged from the FTorch era
except that `cb_torch_model` now points at a `.onnx` file:

```
&mmf_nn_emulator_nl
cb_torch_model = '/path/to/your_model.onnx'
cb_use_cuda    = .true.
...
/
```

## Validating the install

Before running a full case, run the standalone bridge test on a GPU node —
it exercises the identical bridge sources in seconds:

```bash
cd $E3SMROOT/climsim_scripts/onnx_bridge_test   # see its README.md
```

## Exporting a model

On the Python side (any environment with PyTorch 2.6+, e.g. NERSC's
current pytorch module), export the wrapped model with
`climsim-kaggle-edition/evaluation/online/export_onnx_wrapper.py`. Key
points handled there:

- the exported graph embeds the same pre/post-processing as the old
  torchscript wrappers (normalization, qn transform, liquid/ice
  partitioning), so the Fortran side keeps sending raw physical values;
- the batch dimension is dynamic (the GCM calls with `pcols` columns);
- the ONNX IR version is clamped to 8 so onnxruntime 1.14.x accepts the
  file (newer exporters default to IR 9/10);
- input/output are single float32 tensors shaped `[batch, 1525]` /
  `[batch, 368]` for the v4 variable combo.
