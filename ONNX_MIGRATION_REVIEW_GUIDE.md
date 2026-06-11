# Review guide: FTorch → ONNX Runtime migration

> **Temporary document to accelerate review.** It explains every diff in the
> migration commits on the `claude/nifty-turing-kggocz` branches of both
> repos. Delete it once the change is understood and agreed upon.

| Repo | Commit | Files | Size |
|---|---|---|---|
| `SciPritchardLab/E3SM_nvlab` | `827f53b` "Replace FTorch coupling with ONNX Runtime bridge for GPU hybrid runs" | 15 | +1275 / −88 |
| `jerrylin96/climsim-kaggle-edition` | `040b460` "Add ONNX export workflow for online hybrid runs" | 2 | +425 / −5 |

---

## 1. TL;DR

The MMF NN emulator's online coupling is moved from FTorch (Fortran bindings
to LibTorch, consuming torchscript `.pt` files) to a small in-tree bridge
that calls the **ONNX Runtime C API** (consuming `.onnx` files). Nothing
about the science changes: the same raw v4 input vector `[batch, 1525]` goes
in, the same raw v4 output vector `[batch, 368]` comes out, and the
normalization/constraint wrapper that used to be baked into the torchscript
file is now baked into the ONNX file by a new export script.

**Why.** FTorch links LibTorch directly, so it inherits LibTorch's CUDA
requirement. NERSC retired the `pytorch/2.0.1` module; LibTorch for
PyTorch ≥ 2.6 requires CUDA toolkit 12.x; but the YAKL pinned by this branch
(commit 4109dc0) only compiles with `cudatoolkit/11.7`. That made the FTorch
path unbuildable on Perlmutter. The `.onnx` artifact breaks the chain:

- **Export side** runs in any modern PyTorch (2.6+) environment.
- **Runtime side** uses **onnxruntime 1.14.1 GPU binaries** — the newest
  prebuilt onnxruntime line built against CUDA 11.x, so it coexists with
  `cudatoolkit/11.7` and YAKL. This pin is deliberate and documented; newer
  onnxruntime (1.18+/1.2x) needs CUDA 12 + cuDNN 9 and would reintroduce the
  conflict. The bridge code itself is version-agnostic (stable C API only),
  so a future CUDA-12 YAKL upgrade only requires repointing
  `ONNXRUNTIME_ROOT`.

A side benefit: the ONNX dependency is now gated behind the
`MMF_NN_EMULATOR` CPP macro, so **plain (non-hybrid) MMF builds need no ML
runtime at all** — previously `find_package(FTorch)` and
`use ftorch` were unconditional on this branch.

## 2. Architecture after the change

```
climsim-kaggle-edition (Python, export time — any modern PyTorch)
  export_onnx_wrapper.py
    trained backbone (.mdlus) + v5 norm files
      └─> OnlineWrapper (pre/post-processing, ports the torchscript notebook)
            └─> torch.onnx.export (dynamo, torchscript fallback)
                  └─> model.onnx  (IR ≤ 8, opset 17, dynamic batch,
                                   float32 [batch,1525] -> [batch,368])

E3SM_nvlab (Fortran/C, run time — cudatoolkit 11.7 + onnxruntime 1.14.1)
  mmf_nn_emulator.F90  (physics; builds the 1525-vector, consumes the 368-vector)
    └─> mmf_onnx_inference.F90   (iso_c_binding wrapper, no ORT headers)
          └─> ort_c_bridge.c     (ONNX Runtime C API: env/session/run)
                └─> libonnxruntime.so 1.14.1
                      ├─ CPU execution provider, or
                      └─ CUDA execution provider (dlopens cuDNN 8.x at run time)
```

The only interface between the two repos is the `.onnx` file plus the
convention: single float32 input `[batch, 1525]`, single float32 output
`[batch, 368]`, dynamic batch dimension, raw physical units on both sides.

## 3. Diff map

**E3SM_nvlab** (`git diff faa731a..827f53b`):

| File | Status | What |
|---|---|---|
| `components/eam/src/physics/crm/samxx/ort_c_bridge.c` | new (299) | C shim over the ONNX Runtime C API |
| `components/eam/src/physics/crm/samxx/mmf_onnx_inference.F90` | new (166) | Fortran `iso_c_binding` wrapper module |
| `components/eam/src/physics/cam/mmf_nn_emulator.F90` | modified | physics module: FTorch calls → bridge calls |
| `components/eam/src/physics/crm/samxx/CMakeLists.txt` | modified | FTorch link → gated ONNX Runtime link |
| `components/cmake/build_model.cmake` | modified | add bridge module to EAM Fortran sources |
| `cime_config/machines/config_machines.xml` | modified | drop retired `pytorch/2.0.1` module loads |
| `components/eam/bld/namelist_files/namelist_definition.xml` | modified | doc text for `cb_torch_model` / `cb_use_cuda` |
| `climsim_scripts/onnx_bridge_test/*` | new (5 files) | standalone test of the exact bridge sources |
| `climsim_scripts/perlmutter_scripts/setup_onnxruntime_on_perlmutter.md` | new | one-time install + background |
| `climsim_scripts/perlmutter_scripts/example_job_submit_hybrid_onnx_withcuda.py` | new | hybrid case script (port of the FTorch one) |
| `climsim_scripts/perlmutter_scripts/README.md` | modified | point at ONNX path, mark FTorch deprecated |

**climsim-kaggle-edition** (`git diff 7b2df03..040b460`):

| File | Status | What |
|---|---|---|
| `evaluation/online/export_onnx_wrapper.py` | new (418) | ONNX successor of `v2rh_mc_torchscript_wrapper-unet-cuda.ipynb` |
| `README.md` | modified | Online Testing section rewritten for the ONNX path |

## 4. File-by-file walkthrough (suggested review order)

### 4.1 `ort_c_bridge.c` — the C shim

Three exported functions, called only from `mmf_onnx_inference.F90`:

- **`ort_bridge_create(model_path, use_cuda, device_id, intra_threads, …)`**
  builds `OrtEnv → OrtSessionOptions → OrtSession` and caches the model's
  input/output tensor names in an opaque heap struct (`ort_bridge_t`)
  returned to Fortran as a `void*` handle. With `use_cuda=1` it appends the
  CUDA execution provider via the V2 options API (`device_id` is the only
  option set); ORT falls back to CPU automatically for any unsupported op.
  It *requires the model to have exactly one input and one output tensor* —
  a deliberate guard matching the export convention; anything else fails
  with a clear message.
- **`ort_bridge_run(handle, input, batch, in_features, output, out_features, …)`**
  wraps the caller's host buffers with `CreateTensorWithDataAsOrtValue`
  (zero-copy: the output `OrtValue` is pre-bound to the Fortran array, so
  ORT writes results directly into Fortran memory) and calls `Run`. When the
  CUDA provider is active, ORT does the host↔device transfers internally.
- **`ort_bridge_destroy(handle)`** releases everything.

Conventions worth checking:

- **Error handling.** Every ORT call goes through `check_status()`, which
  copies the ORT error text into a caller-provided buffer and returns
  nonzero — no prints, no aborts; policy decisions stay on the Fortran side.
  Create-time failures unwind through a single `goto fail` → `bridge_free()`
  path; run-time failures release both `OrtValue`s in the `done` block.
- **Version strategy.** The API is fetched via
  `OrtGetApiBase()->GetApi(ORT_API_VERSION)` using only entries stable since
  ORT 1.11, so the same source compiles against 1.11 → current. A
  header-newer-than-library mismatch is detected and reported explicitly
  (lines around `b->api == NULL`).
- **Threading.** `intra_threads` is clamped to ≥ 1; the Fortran side passes
  1 (see §4.3) because GCM ranks are already OpenMP-threaded and the CUDA
  provider doesn't benefit. `OrtSession::Run` is thread-safe, and the run
  path touches only local state.

### 4.2 `mmf_onnx_inference.F90` — the Fortran wrapper

Pure `iso_c_binding`: no ORT headers, no third-party Fortran modules, so it
compiles in every build (even without `MMF_NN_EMULATOR`; it's just dormant
interfaces — that's why `build_model.cmake` can add it unconditionally).
Public API: `onnx_model` (opaque handle type), `onnx_model_load`,
`onnx_model_forward`, `onnx_model_release`, all returning
`ierr`/`errmsg(onnx_errmsg_len=512)` instead of aborting.

**The single most important convention in the whole migration** is stated in
the module header: ONNX tensors are row-major; a Fortran array dimensioned
`(features, batch)` is column-major with the feature index fastest, which is
*bit-identical* to a row-major `[batch, features]` buffer. So callers pass
`in_data(n_features_in, batch)` / `out_data(n_features_out, batch)` and no
transpose or copy ever happens at the interface. `onnx_model_forward` derives
`batch`/`in_features`/`out_features` from the array shapes (`contiguous`
dummy arguments enforce no-copy semantics) and checks that input and output
agree on batch size.

### 4.3 `mmf_nn_emulator.F90` — physics integration (the highest-stakes diff)

What changed, hunk by hunk:

1. **Imports** (top of module): unconditional `use ftorch, only: torch_model,
   torch_tensor, …` becomes `use mmf_onnx_inference, …` *inside*
   `#ifdef MMF_NN_EMULATOR`, as is `type(onnx_model) :: model` (was an
   ungated `type(torch_model)`). The pre-existing `#ifdef MMF_NN_EMULATOR`
   gating of `neural_net`/`init_neural_net` themselves is untouched.
2. **Buffer layout flip** in `neural_net`. Old FTorch code declared
   `in_data(pcols, inputlength)` and filled `in_data(i,k) = input(i,k)`,
   then described the layout to FTorch with `in_layout=[1,2]` descriptors.
   New code declares `in_data(inputlength, pcols)` and fills the transpose,
   `in_data(k,i) = input(i,k)`, which per §4.2 is exactly the row-major
   `[batch, features]` ONNX layout. The copy-back loop flips the same way
   (`output(i,k) = out_data(k,i)`). **Review carefully**: this index swap is
   the kind of bug that runs fine and produces garbage science. It is
   validated end-to-end by the standalone test (§4.6), which feeds known
   inputs through this exact module and compares against PyTorch outputs.
3. **Inference call.** The four FTorch calls (two
   `torch_tensor_from_array`, `torch_model_forward`, plus the CPU/CUDA
   branching at every timestep) collapse to one
   `onnx_model_forward(model, in_data, out_data, nn_ierr, nn_errmsg)`
   between the same `t_startf/t_stopf('nn_inference')` timers (so timing
   comparisons against old runs remain apples-to-apples). The CPU/CUDA
   choice moved to load time, where it belongs.
4. **Error handling is new.** The FTorch calls returned nothing; failures
   surfaced as crashes or silence. Now a nonzero `ierr` from load or forward
   calls `endrun()` with the ORT error text — a hybrid run with a broken
   model dies loudly at step 1 instead of polluting a simulation.
5. **`init_neural_net`.** `torch_model_load(model, …, torch_kCUDA/kCPU)`
   becomes `onnx_model_load(model, trim(cb_torch_model), cb_use_cuda, 0, …)`
   plus an `endrun` on failure and a `masterproc` log line recording the
   model path and `cb_use_cuda`. The hardcoded `device_id=0` assumes the job
   binds one GPU per rank (true for the standard pm-gpu srun binding; see
   checklist §8).

Unchanged behavior to be aware of (all inherited from the FTorch version):
the input assembly (`select case (cb_nn_var_combo)`), the inference batch
being all `pcols` columns with unused columns zero-filled, float32 inference
precision (`wp = sp`), all namelist semantics, and all post-NN constraint
logic (spinup, ramping, stratospheric water constraint, partial coupling).

### 4.4 Build system

**`samxx/CMakeLists.txt`.** `find_package(FTorch)` +
`target_link_libraries(samxx yakl FTorch::ftorch)` (both unconditional) are
replaced by a block gated on `MMF_NN_EMULATOR` appearing in `CPPDEFS`:

- resolves `ONNXRUNTIME_ROOT` from a CMake var or the environment, with a
  `FATAL_ERROR` that tells you exactly what to set and where the setup doc
  is;
- `find_library(onnxruntime)` strictly inside `${ONNXRUNTIME_ROOT}/lib`
  (`NO_DEFAULT_PATH` — no accidental pickup of a system/conda copy);
- compiles `ort_c_bridge.c` into the samxx static library and links
  `libonnxruntime` with the *plain* `target_link_libraries` signature so the
  dependency propagates to the final `e3sm.exe` link;
- appends `-Wl,-rpath,${ONNXRUNTIME_ROOT}/lib` to the interface link
  options, so the executable finds `libonnxruntime.so` at run time without
  `LD_LIBRARY_PATH` (cuDNN, which the CUDA provider dlopens, still needs
  `LD_LIBRARY_PATH` — handled by the job script, §4.7).

Plain MMF builds (`MMF_NN_EMULATOR` absent) skip all of it: no find, no
compile, no link.

**`build_model.cmake`.** Adds `mmf_onnx_inference.F90` to the EAM source
list right next to the existing samxx F90 files (`cpp_interface_mod.F90`,
`params.F90`), unconditionally — safe because the module is pure interfaces
(§4.2); nothing references it unless `MMF_NN_EMULATOR` is defined.

### 4.5 Machine & namelist config

**`config_machines.xml`** (pm-gpu): removes `pytorch/2.0.1` from the
`nvidia.*`, `gnugpu`, and `nvidiagpu` module stanzas — the module no longer
exists at NERSC, and nothing needs it anymore (ONNX Runtime needs only
cudatoolkit + cuDNN at run time). A comment marks the removal as
intentional. Note this also un-breaks *plain* MMF builds on those compilers,
which previously failed at module-load time.

**`namelist_definition.xml`**: description-only changes. `cb_torch_model`
now reads "absolute filepath for an exported ONNX model (.onnx file)" — **the
variable name is deliberately kept** so every existing run script and
user_nl_eam keeps working; only the file it points to changes. `cb_use_cuda`
now selects the ONNX Runtime CUDA execution provider (default unchanged:
`.true.`).

### 4.6 `climsim_scripts/onnx_bridge_test/` — standalone validation

Compiles **the exact in-tree bridge sources** (`ort_c_bridge.c`,
`mmf_onnx_inference.F90`, referenced by relative path, not copies) into a
~100-line Fortran program, so the full Fortran → C → ORT chain can be
validated in seconds on a new machine/install without an E3SM build:

- `make_test_model.py` builds a random MLP with the production interface
  shape (1525 → 368, dynamic batch) and writes reference input/output text
  files. Uses `torch.onnx.export` when torch is available (mirroring the
  real workflow) and otherwise assembles the identical graph with the
  `onnx` package alone, so the test runs on torch-less machines. IR version
  clamped to 8 for ORT 1.14.x.
- `test_ort_bridge.F90` loads the model, reads the reference batch, runs
  inference **twice** (catching session-reuse bugs), and PASS/FAILs on max
  abs diff (default tolerance 1e-3, overridable as argv[5] — needed when
  testing models whose outputs are O(100), see §7). Takes `cpu`/`cuda` as
  argv[4]; the `cuda` mode is the 5-second preflight for the execution
  provider before any full build.
- It can also consume a *real* exported model plus the reference data
  written by `export_onnx_wrapper.py --save-test-data`, which is the
  cross-repo contract test (run in §7).

### 4.7 Perlmutter docs & job script

**`setup_onnxruntime_on_perlmutter.md`** is the canonical writeup: the
dependency story (why 1.14.1, exactly), the one-time
`wget … onnxruntime-linux-x64-gpu-1.14.1.tgz && tar xzf` into a shared CFS
dir, the cuDNN 8.x-for-CUDA-11 requirement (`module avail cudnn` or NVIDIA
tarball), build instructions (`ONNXRUNTIME_ROOT` is the only build-time
input), the validation flow, and the export-side checklist.

**`example_job_submit_hybrid_onnx_withcuda.py`** is a line-faithful port of
`example_job_submit_hybrid_ftorch_withcuda.py` (same Walter Hannah template,
same case workflow, namelist, branch-run setup, PE layout). The deltas:

- `FTorch_ROOT` → `ONNXRUNTIME_ROOT` (+ a `cudnn_lib_path` variable);
- `f_torch_model` points at `….onnx` instead of `…_cuda.pt`;
- new `add_runtime_env()` helper: injects an `<environment_variables>` block
  with `LD_LIBRARY_PATH = <ort>/lib:<cudnn>:$ENV{LD_LIBRARY_PATH}` into the
  case's `env_mach_specific.xml` (idempotent — skips if "onnxruntime"
  already present). This is what lets the *batch job* find the CUDA provider
  and cuDNN without users editing shell rc files. It edits the XML by string
  replacement on `</file>`; crude but the file always ends that way and
  CIME reads the block natively;
- dead CORI-KNL branches dropped.

The hardcoded paths (`/global/cfs/cdirs/m4334/shared/...`, the model under
`zeyuanhu`'s pscratch) are placeholders in the same spirit as the FTorch
script's and must be adapted per user (checklist §8).

**`perlmutter_scripts/README.md`** now leads with the ONNX path and moves
both old couplings (FTorch, pytorch-fortran) into a "deprecated, kept for
reference" section with one paragraph on *why* FTorch broke — so the next
person who finds the old scripts doesn't burn a week rediscovering the CUDA
conflict. The old FTorch files themselves are intentionally left in place.

### 4.8 `climsim-kaggle-edition`: `export_onnx_wrapper.py`

The ONNX successor of `v2rh_mc_torchscript_wrapper-unet-cuda.ipynb`, as a
reviewable script instead of a notebook. Structure:

- **`OnlineWrapper(nn.Module)`** ports the notebook's `NewModel`: v4→v5
  input conversion (qc+qi → qn merge, liquid-fraction feature, merged
  qc/qi history tendencies), qn exponential transform
  (`1 − exp(−qn·λ)`), mean/range normalization, NaN/Inf zeroing, top-15-level
  qn pruning + RH clipping, v5→v2rh_mc subsetting (557 features), backbone
  call (308 outputs), top-15-level zeroing of the q/qn/u/v output tendencies
  (T is *not* zeroed — matches the notebook), output unscaling, and the
  qn → qc/qi re-partition using the liquid fraction of the *updated*
  temperature. Two deliberate, numerics-preserving changes for exportability:
  norm constants are registered buffers (become initializers inside the
  `.onnx`, device-agnostic), and in-place slice assignments are rewritten as
  `torch.cat` (both exporters handle concatenation cleanly; in-place slicing
  trips the dynamo exporter). `liquid_fraction` uses `clamp` instead of
  boolean masking — identical math, exporter-friendly.
- **Constructor shape validation**: rejects norm vectors that aren't the v5
  shapes (1405/1405/308/60) with messages naming the likely mistake (wrong
  norm files), and `main()` verifies the wrapper output is `[batch, 368]`
  before exporting (catches a wrong backbone immediately).
- **`load_normalization()`** reproduces the notebook's `data_utils` recipe
  verbatim (same v5 per-var norm files, same `qn_exp_lambda_large.txt`).
- **`export()`** tries the modern `torch.export`/dynamo exporter first and
  falls back to the torchscript-based exporter — with dynamic batch axis and
  fixed `input`/`output` tensor names either way. `clamp_ir_version()`
  rewrites the IR version to ≤ 8 afterward (new exporters write IR 9/10,
  which ORT 1.14.x refuses) and re-runs `onnx.checker`. Default opset 17
  (≤ 18 required for 1.14.x).
- **Validation hooks**: `--verify` compares onnxruntime output against the
  torch wrapper at two different batch sizes (proving the dynamic axis
  works); `--compare-torchscript` loads an old `.pt` wrapper and reports max
  abs diff against it (**the definitive science parity check** — see
  checklist); `--save-test-data` writes the text files consumed by the
  Fortran test in E3SM_nvlab (cross-repo contract test); `--self-test` runs
  the entire pipeline with a tiny random backbone and random norms, so the
  export/clamp/verify machinery is testable with no checkpoint, no data, no
  GPU.

**`README.md`**: the Online Testing section now describes the ONNX coupling,
links the setup doc / job script / bridge test / export script, and the YAKL
compatibility NOTE is expanded to record the full causal chain (YAKL → CUDA
11.7 → LibTorch ≥ 2.6 needs CUDA 12 → FTorch broke → ONNX path with ORT
1.14.1 pinned).

## 5. Cross-cutting invariants

1. **Memory layout.** One rule everywhere: Fortran `(features, batch)`
   column-major ≡ ONNX row-major `[batch, features]`. Stated in the module
   header, the C header comment, and the emulator's buffer declarations.
2. **Error policy.** C reports, Fortran module relays (`ierr`/`errmsg`),
   physics decides (`endrun`). No layer below the physics aborts or prints.
3. **Version pin.** ORT 1.14.1 is a *documented consequence* of YAKL ↔ CUDA
   11.7, not a preference; the bridge compiles against 1.11→current, so the
   pin lifts when YAKL does.
4. **Single-tensor contract.** Exactly one input, one output, float32,
   dynamic batch — enforced at export (script) and at load (bridge), so a
   mismatched artifact fails at init, not mid-run.
5. **Backward compatibility.** Namelist names (`cb_torch_model`,
   `cb_use_cuda`), input/output vector definitions, and all emulator
   namelist semantics are unchanged; existing run scripts work after
   swapping the model file path.

## 6. Behavior changes vs the FTorch branch

| Aspect | FTorch branch | This branch |
|---|---|---|
| Model artifact | torchscript `.pt` (device-specific wrappers, e.g. `*_cuda.pt`) | `.onnx` (device chosen at load via `cb_use_cuda`) |
| ML dependency for plain MMF builds | FTorch found+linked always; `pytorch/2.0.1` module loaded always | none |
| Inference failure | undefined (no status checking) | `endrun` with ORT's error message |
| Init logging | none | model path + `cb_use_cuda` to atm.log (masterproc) |
| CPU/CUDA switch | per-timestep branch at tensor creation | once, at session creation |
| Run-time env | pytorch module supplied libs | rpath for libonnxruntime; job script injects `LD_LIBRARY_PATH` for cuDNN |
| Numerics | float32 inference | float32 inference (unchanged) |

## 7. What has been validated (and what hasn't)

Verified in a clean Linux container with the **CPU** onnxruntime 1.14.1
package (commands reproducible anywhere; on Perlmutter use the GPU tarball):

1. **Standalone bridge test**, tiny MLP at production shape (1525→368),
   built from the exact in-tree sources:
   `max abs diff = 5.1e-7` vs PyTorch reference → **PASS**.
2. **Export self-test**: `export_onnx_wrapper.py --self-test --verify`
   exports the full wrapper graph via the dynamo exporter (IR clamped to 8,
   accepted by ORT 1.14.1) and matches the torch wrapper at batch 384 and
   batch 3 (dynamic axis confirmed).
3. **Cross-repo end-to-end**: model + reference data produced by the
   climsim export script (`--save-test-data`), loaded and run by the E3SM
   Fortran test binary → **PASS** (max abs diff 4.1e-3 against outputs of
   magnitude O(10–100) from the random self-test backbone — i.e. float32
   noise; this is why the test's tolerance is an argument).

Not yet validated (requires Perlmutter; in expected-risk order):

1. `test_ort_bridge … cuda` on a GPU node — exercises the CUDA execution
   provider + cuDNN resolution. Most likely failure: missing/wrong cuDNN in
   `LD_LIBRARY_PATH`; the ORT error names the missing library.
2. Real-model export (modulus checkpoint) + `--compare-torchscript` parity
   against the old `.pt` wrapper.
3. Full hybrid case build + branch run via the new job script.

## 8. Reviewer checklist (human judgment needed)

- [ ] **Slice indices in `OnlineWrapper`** (`export_onnx_wrapper.py`) vs the
  notebook `v2rh_mc_torchscript_wrapper-unet-cuda.ipynb`: the v4→v5 ranges
  (`120:180`+`180:240` qn merge; `840:900`+`900:960` and
  `1140:1200`+`1200:1260` history merges), the v5→v2rh_mc subset
  (`[0:360] ⧺ [1200:1397]`), and the output zeroing pattern (top 15 of
  q/qn/u/v, T untouched). This is the science-critical port; everything else
  is plumbing. The definitive check is running `--compare-torchscript` with
  the real artifacts (expect ~1e-6-level float32 agreement).
- [ ] **The layout flip** in `mmf_nn_emulator.F90` (`in_data(k,i)` /
  `out_data(k,i)`, §4.3) — convince yourself via the §4.2 argument or by
  reading `test_ort_bridge.F90`, which validates it against PyTorch.
- [ ] **`device_id = 0`** in `init_neural_net`: correct iff the case binds
  one GPU per rank (standard pm-gpu srun binding; YAKL already assumes the
  same). On the first GPU hybrid run, `nvidia-smi` on a node should show all
  4 GPUs busy. If a different binding is ever used, this needs a
  rank→device map.
- [ ] **`intra_threads = 1`** hardcoded in `onnx_model_load`'s call into the
  bridge: right for GPU inference and for OpenMP-threaded ranks; if anyone
  runs CPU inference on unthreaded ranks and wants speed, this could become
  a namelist knob later.
- [ ] **Hardcoded paths/account** in the job script (`m4334`, shared CFS
  dirs, `zeyuanhu` pscratch model path, cuDNN `8.9.7.29_cuda11`) — verify
  they match the project's actual shared install once it exists.
- [ ] **`add_runtime_env()`'s string-edit** of `env_mach_specific.xml`:
  confirm the generated block is valid for your CIME version on first case
  setup (it's read back by `case.submit`).
- [ ] **`pytorch/2.0.1` removal** from `config_machines.xml`: confirm no
  other workflow on this fork still relied on that module being loaded.
- [ ] **Tolerance semantics** of `test_ort_bridge` are *absolute*; for
  real exported models (tendency outputs ~1e-3 K/s and smaller) the 1e-3
  default is loose — consider what tolerance is meaningful when you wire
  this into any CI.

## 9. Suggested review order

1. §4.1–4.2 bridge (self-contained, ~465 lines total)
2. §4.3 physics integration (the diff that touches science)
3. §4.8 export wrapper against the notebook (the other science diff)
4. §4.4–4.5 build/config (mechanical)
5. §4.6–4.7 test + docs (skimmable; they restate the above)
