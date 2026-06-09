This folder contains example scripts to launch E3SM-MMF or E3SM-NN jobs on perlmutter.

```example_job_submit_mmf.py``` will launch usual E3SM-MMF jobs.

```example_job_submit_hybrid_onnx_withcuda.py``` will launch an E3SM-NN job
that couples the NN to E3SM through ONNX Runtime (Fortran -> C -> ONNX
Runtime C API), with GPU inference via the CUDA execution provider when
```cb_use_cuda``` is True. This is the current supported hybrid path. Setup
instructions (one-time onnxruntime install, cuDNN, model export) are in
```setup_onnxruntime_on_perlmutter.md```; the model file is produced by
```climsim-kaggle-edition/evaluation/online/export_onnx_wrapper.py```, which
replaces the old torchscript wrapper notebook. A quick standalone test of
the coupling lives in ```../onnx_bridge_test/```.

Deprecated couplings (kept for reference):

- ```example_job_submit_hybrid_ftorch_withcuda.py``` (FTorch) stopped
  working when NERSC retired the ```pytorch/2.0.1``` module: FTorch links
  LibTorch directly, LibTorch for PyTorch >= 2.6 requires cudatoolkit 12.x,
  and the YAKL version used by this branch (commit 4109dc0) only compiles
  with cudatoolkit 11.7. ```build_ftorch_on_perlmutter.md``` documents the
  old build. The ONNX coupling avoids the conflict because the .onnx file
  decouples the (new PyTorch) export environment from the (CUDA 11.7
  compatible) onnxruntime 1.14.1 used at run time.
- ```example_job_submit_hybrid_pytorch-fortran.py``` used the
  pytorch-fortran library (main branch of this repo).
