/*
 * ort_c_bridge.c
 *
 * Thin C shim between Fortran (via iso_c_binding, see mmf_onnx_inference.F90)
 * and the ONNX Runtime C API, used by the MMF NN emulator for online hybrid
 * ML inference (CPU or CUDA execution provider).
 *
 * Written against the stable ONNX Runtime C API obtained through
 * OrtGetApiBase()->GetApi(ORT_API_VERSION). Only API entries available since
 * ONNX Runtime 1.11 are used, so this file compiles unchanged against any
 * onnxruntime release from 1.11 through current. On NERSC Perlmutter the
 * supported binary is onnxruntime 1.14.1 (GPU build), the newest prebuilt
 * line built against CUDA 11.x, which is required because the YAKL version
 * used by E3SM-MMF only compiles with cudatoolkit 11.7.
 *
 * Tensors are exchanged as contiguous row-major float32 [batch, features]
 * buffers that live in host memory; when the CUDA execution provider is
 * enabled, ONNX Runtime inserts the host/device transfers internally.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <onnxruntime_c_api.h>

typedef struct {
  const OrtApi   *api;
  OrtEnv         *env;
  OrtSessionOptions *opts;
  OrtSession     *session;
  OrtMemoryInfo  *meminfo;     /* CPU memory info for input/output buffers */
  char           *input_name;  /* owned copy of model input tensor name */
  char           *output_name; /* owned copy of model output tensor name */
} ort_bridge_t;

static void set_errmsg(char *errmsg, int errmsg_len, const char *msg)
{
  if (errmsg == NULL || errmsg_len <= 0) return;
  snprintf(errmsg, (size_t)errmsg_len, "%s", msg ? msg : "unknown error");
}

/* Check an OrtStatus; on failure copy the message into errmsg and return 1. */
static int check_status(const OrtApi *api, OrtStatus *status,
                        const char *what, char *errmsg, int errmsg_len)
{
  if (status == NULL) return 0;
  {
    const char *msg = api->GetErrorMessage(status);
    char buf[480];
    snprintf(buf, sizeof(buf), "%s: %s", what, msg ? msg : "(no message)");
    set_errmsg(errmsg, errmsg_len, buf);
    api->ReleaseStatus(status);
  }
  return 1;
}

static char *dup_and_free_ort_string(const OrtApi *api, OrtAllocator *allocator,
                                     char *ort_owned)
{
  char *copy = NULL;
  if (ort_owned != NULL) {
    size_t n = strlen(ort_owned) + 1;
    copy = (char *)malloc(n);
    if (copy != NULL) memcpy(copy, ort_owned, n);
    allocator->Free(allocator, ort_owned);
  }
  return copy;
}

static void bridge_free(ort_bridge_t *b)
{
  if (b == NULL) return;
  if (b->api != NULL) {
    if (b->session != NULL) b->api->ReleaseSession(b->session);
    if (b->meminfo != NULL) b->api->ReleaseMemoryInfo(b->meminfo);
    if (b->opts    != NULL) b->api->ReleaseSessionOptions(b->opts);
    if (b->env     != NULL) b->api->ReleaseEnv(b->env);
  }
  free(b->input_name);
  free(b->output_name);
  free(b);
}

/*
 * Create an inference session for the ONNX model at model_path.
 *   use_cuda      : 0 = CPU only, 1 = CUDA execution provider (with CPU fallback)
 *   device_id     : CUDA device ordinal (with SLURM/srun GPU binding each MPI
 *                   rank typically sees a single visible device, so 0)
 *   intra_threads : intra-op CPU thread count (keep small; GCM ranks are
 *                   already threaded with OpenMP)
 * Returns 0 on success; nonzero on failure with a message in errmsg.
 */
int ort_bridge_create(const char *model_path, int use_cuda, int device_id,
                      int intra_threads, void **handle_out,
                      char *errmsg, int errmsg_len)
{
  const OrtApiBase *api_base;
  ort_bridge_t *b;
  OrtAllocator *allocator = NULL;
  size_t count = 0;
  char *name_tmp = NULL;

  *handle_out = NULL;
  set_errmsg(errmsg, errmsg_len, "");

  api_base = OrtGetApiBase();
  if (api_base == NULL) {
    set_errmsg(errmsg, errmsg_len, "OrtGetApiBase() returned NULL");
    return 1;
  }

  b = (ort_bridge_t *)calloc(1, sizeof(ort_bridge_t));
  if (b == NULL) {
    set_errmsg(errmsg, errmsg_len, "out of memory allocating bridge handle");
    return 1;
  }

  b->api = api_base->GetApi(ORT_API_VERSION);
  if (b->api == NULL) {
    char buf[256];
    snprintf(buf, sizeof(buf),
             "onnxruntime library is older than the header used at compile "
             "time (ORT_API_VERSION=%d); use a matching or newer libonnxruntime",
             (int)ORT_API_VERSION);
    set_errmsg(errmsg, errmsg_len, buf);
    free(b);
    return 1;
  }

  if (check_status(b->api,
                   b->api->CreateEnv(ORT_LOGGING_LEVEL_WARNING,
                                     "mmf_nn_emulator", &b->env),
                   "CreateEnv", errmsg, errmsg_len)) goto fail;

  if (check_status(b->api, b->api->CreateSessionOptions(&b->opts),
                   "CreateSessionOptions", errmsg, errmsg_len)) goto fail;

  if (intra_threads < 1) intra_threads = 1;
  if (check_status(b->api,
                   b->api->SetIntraOpNumThreads(b->opts, intra_threads),
                   "SetIntraOpNumThreads", errmsg, errmsg_len)) goto fail;

  if (check_status(b->api,
                   b->api->SetSessionGraphOptimizationLevel(b->opts,
                                                            ORT_ENABLE_ALL),
                   "SetSessionGraphOptimizationLevel",
                   errmsg, errmsg_len)) goto fail;

  if (use_cuda) {
    OrtCUDAProviderOptionsV2 *cuda_opts = NULL;
    char devstr[16];
    const char *keys[1] = {"device_id"};
    const char *vals[1];

    snprintf(devstr, sizeof(devstr), "%d", device_id);
    vals[0] = devstr;

    if (check_status(b->api, b->api->CreateCUDAProviderOptions(&cuda_opts),
                     "CreateCUDAProviderOptions", errmsg, errmsg_len)) goto fail;
    if (check_status(b->api,
                     b->api->UpdateCUDAProviderOptions(cuda_opts, keys, vals, 1),
                     "UpdateCUDAProviderOptions", errmsg, errmsg_len)) {
      b->api->ReleaseCUDAProviderOptions(cuda_opts);
      goto fail;
    }
    if (check_status(b->api,
                     b->api->SessionOptionsAppendExecutionProvider_CUDA_V2(
                         b->opts, cuda_opts),
                     "SessionOptionsAppendExecutionProvider_CUDA_V2",
                     errmsg, errmsg_len)) {
      b->api->ReleaseCUDAProviderOptions(cuda_opts);
      goto fail;
    }
    b->api->ReleaseCUDAProviderOptions(cuda_opts);
  }

  if (check_status(b->api,
                   b->api->CreateSession(b->env, model_path, b->opts,
                                         &b->session),
                   "CreateSession (loading the .onnx model)",
                   errmsg, errmsg_len)) goto fail;

  if (check_status(b->api, b->api->GetAllocatorWithDefaultOptions(&allocator),
                   "GetAllocatorWithDefaultOptions",
                   errmsg, errmsg_len)) goto fail;

  if (check_status(b->api, b->api->SessionGetInputCount(b->session, &count),
                   "SessionGetInputCount", errmsg, errmsg_len)) goto fail;
  if (count != 1) {
    set_errmsg(errmsg, errmsg_len,
               "model must have exactly one input tensor");
    goto fail;
  }
  if (check_status(b->api,
                   b->api->SessionGetInputName(b->session, 0, allocator,
                                               &name_tmp),
                   "SessionGetInputName", errmsg, errmsg_len)) goto fail;
  b->input_name = dup_and_free_ort_string(b->api, allocator, name_tmp);

  if (check_status(b->api, b->api->SessionGetOutputCount(b->session, &count),
                   "SessionGetOutputCount", errmsg, errmsg_len)) goto fail;
  if (count != 1) {
    set_errmsg(errmsg, errmsg_len,
               "model must have exactly one output tensor");
    goto fail;
  }
  if (check_status(b->api,
                   b->api->SessionGetOutputName(b->session, 0, allocator,
                                                &name_tmp),
                   "SessionGetOutputName", errmsg, errmsg_len)) goto fail;
  b->output_name = dup_and_free_ort_string(b->api, allocator, name_tmp);

  if (b->input_name == NULL || b->output_name == NULL) {
    set_errmsg(errmsg, errmsg_len, "failed to copy model input/output names");
    goto fail;
  }

  if (check_status(b->api,
                   b->api->CreateCpuMemoryInfo(OrtArenaAllocator,
                                               OrtMemTypeDefault, &b->meminfo),
                   "CreateCpuMemoryInfo", errmsg, errmsg_len)) goto fail;

  *handle_out = (void *)b;
  return 0;

fail:
  bridge_free(b);
  return 1;
}

/*
 * Run inference: input is a row-major float32 [batch, in_features] host
 * buffer, output a row-major float32 [batch, out_features] host buffer that
 * ONNX Runtime writes into directly. Safe to call concurrently from multiple
 * threads on the same handle (OrtSession::Run is thread-safe; only local
 * state is used here).
 */
int ort_bridge_run(void *handle, const float *input, long long batch,
                   long long in_features, float *output,
                   long long out_features, char *errmsg, int errmsg_len)
{
  ort_bridge_t *b = (ort_bridge_t *)handle;
  OrtValue *in_val = NULL, *out_val = NULL;
  int64_t in_shape[2], out_shape[2];
  int rc = 1;

  set_errmsg(errmsg, errmsg_len, "");
  if (b == NULL || b->session == NULL) {
    set_errmsg(errmsg, errmsg_len, "ort_bridge_run called with NULL handle");
    return 1;
  }

  in_shape[0]  = (int64_t)batch;  in_shape[1]  = (int64_t)in_features;
  out_shape[0] = (int64_t)batch;  out_shape[1] = (int64_t)out_features;

  if (check_status(b->api,
                   b->api->CreateTensorWithDataAsOrtValue(
                       b->meminfo, (void *)input,
                       (size_t)(batch * in_features) * sizeof(float),
                       in_shape, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                       &in_val),
                   "CreateTensorWithDataAsOrtValue (input)",
                   errmsg, errmsg_len)) goto done;

  if (check_status(b->api,
                   b->api->CreateTensorWithDataAsOrtValue(
                       b->meminfo, (void *)output,
                       (size_t)(batch * out_features) * sizeof(float),
                       out_shape, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                       &out_val),
                   "CreateTensorWithDataAsOrtValue (output)",
                   errmsg, errmsg_len)) goto done;

  {
    const char *in_names[1];
    const char *out_names[1];
    const OrtValue *in_vals[1];
    in_names[0]  = b->input_name;
    out_names[0] = b->output_name;
    in_vals[0]   = in_val;
    if (check_status(b->api,
                     b->api->Run(b->session, NULL, in_names, in_vals, 1,
                                 out_names, 1, &out_val),
                     "Run", errmsg, errmsg_len)) goto done;
  }

  rc = 0;

done:
  if (in_val  != NULL) b->api->ReleaseValue(in_val);
  if (out_val != NULL) b->api->ReleaseValue(out_val);
  return rc;
}

void ort_bridge_destroy(void *handle)
{
  bridge_free((ort_bridge_t *)handle);
}
