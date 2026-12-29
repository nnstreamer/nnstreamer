/**
 * GStreamer Tensor_Filter, Tensorflow-Lite Module
 * Copyright (C) 2018 Samsung Electronics Co., Ltd. All rights reserved.
 *
 * This library is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Library General Public
 * License as published by the Free Software Foundation;
 * version 2.1 of the License.
 *
 * This library is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Library General Public License for more details.
 *
 */
/**
 * @file   tensor_filter_tensorflow_lite.cc
 * @date   7 May 2018
 * @brief  Tensorflow-lite module for tensor_filter gstreamer plugin
 * @see    http://github.com/nnstreamer/nnstreamer
 * @author HyoungJoo Ahn <hello.ahn@samsung.com>
 * @bug    No known bugs except for NYI items
 *
 * This is the per-NN-framework plugin (tensorflow-lite, tensorflow2-lite)
 * for tensor_filter. The meson build system generates two .so files
 * (e.g., TF-Lite and TF2-Lite) from this source code.
 */

#include <algorithm>
#include <dlfcn.h>
#include <limits.h>
#include <stdexcept>
#include <thread>
#include <unistd.h>
#include <vector>

#include <nnstreamer_conf.h>
#include <nnstreamer_cppplugin_api_filter.hh>
#include <nnstreamer_log.h>
#include <nnstreamer_plugin_api_util.h>
#include <nnstreamer_util.h>

#if TFLITE_VERSION_MAJOR < 2
#pragma message("tensor_filter of TensorFlow Lite version 1.X is deprecated. Please use of TF Lite 2.X")
#endif

#if TFLITE_VERSION_MAJOR >= 2 || TFLITE_VERSION_MINOR >= 13
#ifdef USE_TENSORFLOW2_HEADER_PATH
#include <tensorflow2/lite/kernels/register.h>
#include <tensorflow2/lite/model.h>
#else
#include <tensorflow/lite/kernels/register.h>
#include <tensorflow/lite/model.h>
#endif
#else
#include <tensorflow/contrib/lite/kernels/register.h>
#include <tensorflow/contrib/lite/model.h>
#endif

/** control delegate headers */
#ifdef TFLITE_XNNPACK_DELEGATE_SUPPORTED
#ifdef USE_TENSORFLOW2_HEADER_PATH
#include <tensorflow2/lite/delegates/xnnpack/xnnpack_delegate.h>
#else
#include <tensorflow/lite/delegates/xnnpack/xnnpack_delegate.h>
#endif
#endif

#ifdef TFLITE_GPU_DELEGATE_SUPPORTED
#ifdef USE_TENSORFLOW2_HEADER_PATH
#include <tensorflow2/lite/delegates/gpu/delegate.h>
#else
#include <tensorflow/lite/delegates/gpu/delegate.h>
#endif
#endif

#ifdef TFLITE_NNAPI_DELEGATE_SUPPORTED
#ifdef USE_TENSORFLOW2_HEADER_PATH
#include <tensorflow2/lite/delegates/nnapi/nnapi_delegate.h>
#else
#include <tensorflow/lite/delegates/nnapi/nnapi_delegate.h>
#endif
#endif

#ifdef TFLITE_EXTERNAL_DELEGATE_SUPPORTED
#include <dlfcn.h>
#endif

#ifdef TFLITE_QNN_DELEGATE_SUPPORTED
#include <QNN/TFLiteDelegate/QnnTFLiteDelegate.h>
#endif

#if !defined(TFLITE_SUBPLUGIN_NAME)
#warning "The sub-plugin name for tensorflow-lite is not defined."
#define TFLITE_SUBPLUGIN_NAME "tensorflow-lite"
#endif

/**
 * @brief prevent usage by TFLite of default delegates that may not be supported
 */
#if TFLITE_VERSION_MAJOR >= 2 && TFLITE_VERSION_MINOR >= 4
#define TFLITE_RESOLVER_WITHOUT_DEFAULT_DELEGATES
#endif

/**
 * @brief The registerer a custom-op library exports unless CustomOpRegisterer names another.
 */
#define TFLITE_CUSTOM_OP_REGISTERER "nnstreamer_tflite_register_custom_ops"

/**
 * @brief Macro for debug mode.
 */
#ifndef DBG
#define DBG FALSE
#endif

/**
 * @brief Possible tensorflow-lite delegates.
 */
typedef enum {
  TFLITE_DELEGATE_NONE = 0,
  TFLITE_DELEGATE_GPU,
  TFLITE_DELEGATE_NNAPI,
  TFLITE_DELEGATE_XNNPACK,
  TFLITE_DELEGATE_EXTERNAL,
  TFLITE_DELEGATE_QNN,

  TFLITE_DELEGATE_MAX
} tflite_delegate_e;

/**
 * @brief Internal enum for QNN backend type.
 */
typedef enum QNNBackendType {
  QNN_BACKEND_UNDEFINED = 0,
  QNN_BACKEND_GPU,
  QNN_BACKEND_HTP,
  QNN_BACKEND_DSP
} QNNBackendType;

/**
 * @brief Internal enum for QNN Performance mode.
 */
typedef enum QNNPerformanceMode {
  QNN_PERFMODE_Default = 0,
  QNN_PERFMODE_HighPerf,
  QNN_PERFMODE_PowerSaver
} QNNPerformanceMode;

/**
 * @brief Option to open tf-lite model.
 */
typedef struct {
  const gchar *model_file; /**< path to tensorflow-lite model file */
  accl_hw accelerator; /**< accelerator set for this subplugin */
  tflite_delegate_e delegate; /**< tensorflow-lite delegate */
  gint num_threads; /**< the number of threads */
  const gchar *ext_delegate_path; /**< path to external delegate lib */
  GHashTable *ext_delegate_kv_table; /**< external delegate key values options */
  QNNBackendType qnn_backend_type; /**< QNN Delegate backend type */
  QNNPerformanceMode qnn_performance_mode; /**< QNN Delegate performance mode */
  gchar *custom_op_lib_path; /**< path to the library registering custom ops */
  gchar *custom_op_registerer; /**< registerer function in the custom-op library */
} tflite_option_s;

/**
 * @brief Possible accelerators. ACCL_CPU_NEON is an alias of ACCL_CPU_SIMD.
 */
static const accl_hw tflite_accl_support[] = { ACCL_CPU_SIMD, ACCL_CPU, ACCL_GPU, ACCL_NPU };

#if defined(__x86_64__) || defined(__aarch64__) || defined(__arm__)
static const accl_hw tflite_accl_auto = ACCL_CPU_SIMD;
#else
static const accl_hw tflite_accl_auto = ACCL_CPU;
#endif
static const accl_hw tflite_accl_default = ACCL_CPU;

static GstTensorFilterFrameworkStatistics tflite_internal_stats = {
  .total_invoke_num = 0,
  .total_invoke_latency = 0,
  .total_overhead_latency = 0,
};

/**
 * @brief Wrapper class for TFLite Interpreter to support model switching
 */
class TFLiteInterpreter
{
  public:
  TFLiteInterpreter ();
  ~TFLiteInterpreter ();

  int invoke (const GstTensorMemory *input, GstTensorMemory *output);
  int loadModel (int num_threads, tflite_delegate_e delegate,
      const char *op_lib, const char *op_registerer);

  int setInputTensorProp ();
  int setOutputTensorProp ();
  int setInputTensorsInfo (const GstTensorsInfo *info);

  void setModelPath (const char *model_path);
  void setExtDelegate (const char *lib_path, GHashTable *key_val);
  void getExtDelegate (const char **lib_path, GHashTable **key_val);
  void setCustomOp (const char *lib_path, const char *registerer);
  void getCustomOp (const char **lib_path, const char **registerer);
  /** @brief get current model path */
  const char *getModelPath ()
  {
    return model_path;
  }

  /** @brief return input tensor meta */
  const GstTensorsInfo *getInputTensorsInfo ()
  {
    return &inputTensorMeta;
  }
  /** @brief return output tensor meta */
  const GstTensorsInfo *getOutputTensorsInfo ()
  {
    return &outputTensorMeta;
  }
  /** @brief check other has the same input and output tensor meta (hold this lock; other is only read) */
  gboolean hasSameTensorsInfo (TFLiteInterpreter *other)
  {
    return gst_tensors_info_is_equal (&inputTensorMeta, other->getInputTensorsInfo ())
           && gst_tensors_info_is_equal (&outputTensorMeta, other->getOutputTensorsInfo ());
  }

  /** @brief lock this interpreter */
  void lock ()
  {
    g_mutex_lock (&mutex);
  }
  /** @brief unlock this interpreter */
  void unlock ()
  {
    g_mutex_unlock (&mutex);
  }
  /** @brief cache input and output tensor ptr before invoke */
  int cacheInOutTensorPtr ();

  /** @brief set delegate for the tflite interpreter */
  void setDelegate (TfLiteDelegate *delegate, void (*deleter) (TfLiteDelegate *))
  {
    delegate_ptr = tflite::Interpreter::TfLiteDelegatePtr (delegate, deleter);
  }

  /** @brief get delegate for the tflite interpreter */
  TfLiteDelegate *getDelegate ()
  {
    return delegate_ptr.get ();
  }

  private:
  GMutex mutex;
  char *model_path;
  bool is_cached_after_first_invoke; /**< To cache again after first invoke */
  bool is_xnnpack_delegated; /**< To check if XNNPACK delegate is used */
  char *ext_delegate_path; /**< path to external delegate lib */
  GHashTable *ext_delegate_kv_table; /**< external delegate key values options */
  QNNBackendType qnn_backend_type; /**< QNN Delegate backend type */
  QNNPerformanceMode qnn_performance_mode; /**< QNN Delegate performance mode */
  char *custom_op_lib_path; /**< path to the library registering custom ops */
  char *custom_op_registerer; /**< registerer function in the custom-op library */

  /* The interpreter runs the kernels of the custom-op library: keep the library until it is gone. */
  std::unique_ptr<void, int (*) (void *)> custom_op_lib;
  /* The interpreter uses the delegate and the model: declare it last so it is destroyed first. */
  tflite::Interpreter::TfLiteDelegatePtr delegate_ptr; /**< single delegate supported */
  std::unique_ptr<tflite::FlatBufferModel> model;
  std::unique_ptr<tflite::Interpreter> interpreter;

  GstTensorsInfo inputTensorMeta; /**< The tensor info of input tensors */
  GstTensorsInfo outputTensorMeta; /**< The tensor info of output tensors */
  std::vector<TfLiteTensor *> inputTensorPtr;
  std::vector<TfLiteTensor *> outputTensorPtr;

  tensor_type getTensorType (TfLiteType tfType);
  int getTensorDim (int tensor_idx, tensor_dim dim);
  int setTensorProp (const std::vector<int> &tensor_idx_list, GstTensorsInfo *tensorMeta);
  void *registerCustomOps (tflite::MutableOpResolver &resolver,
      const char *op_lib, const char *op_registerer);

  void swapModel (TFLiteInterpreter &other);

  friend class TFLiteCore;
};

/**
 * @brief	ring cache structure
 */
class TFLiteCore
{
  public:
  TFLiteCore (const GstTensorFilterProperties *prop);
  ~TFLiteCore ();
  int init (tflite_option_s *option);
  int setInputTensorProp ();
  int setOutputTensorProp ();
  int getInputTensorDim (GstTensorsInfo *info);
  int getOutputTensorDim (GstTensorsInfo *info);
  int setInputTensorDim (const GstTensorsInfo *info);
  int reloadModel (const char *model_path);
  int invoke (const GstTensorMemory *input, GstTensorMemory *output);
  /** @brief cache input and output tensor ptr before invoke */
  int cacheInOutTensorPtr ();
  /** @brief callback method to delete interpreter for shared model */
  friend void free_interpreter (void *instance);
  /** @brief callback method to replace interpreter for shared model */
  friend int replace_interpreter (void *instance, void *interpreter);

  private:
  int num_threads;
  accl_hw accelerator;
  tflite_delegate_e delegate;

  TFLiteInterpreter *interpreter;
  GMutex interpreter_lock; /**< held while interpreter is used or replaced, taken before its lock */

  gchar *shared_tensor_filter_key;
  gboolean checkSharedInterpreter (const GstTensorFilterProperties *prop);
  int reloadInterpreter (TFLiteInterpreter *new_interpreter);
  void setAccelerator (accl_hw hw, tflite_delegate_e d);
};

extern "C" {
void init_filter_tflite (void) __attribute__ ((constructor));
void fini_filter_tflite (void) __attribute__ ((destructor));
}

G_LOCK_DEFINE_STATIC (slock);

/**
 * @brief TFLiteInterpreter constructor
 */
TFLiteInterpreter::TFLiteInterpreter ()
    : custom_op_lib (nullptr, dlclose),
      delegate_ptr (nullptr, [] (TfLiteDelegate *) {})
{
  interpreter = nullptr;
  model = nullptr;
  model_path = nullptr;
  ext_delegate_path = nullptr;
  ext_delegate_kv_table = nullptr;
  qnn_backend_type = QNN_BACKEND_UNDEFINED;
  qnn_performance_mode = QNN_PERFMODE_Default;
  custom_op_lib_path = nullptr;
  custom_op_registerer = nullptr;

  g_mutex_init (&mutex);

  gst_tensors_info_init (&inputTensorMeta);
  gst_tensors_info_init (&outputTensorMeta);

  is_cached_after_first_invoke = false;
  is_xnnpack_delegated = false;
}

/**
 * @brief TFLiteInterpreter destructor
 */
TFLiteInterpreter::~TFLiteInterpreter ()
{
  g_mutex_clear (&mutex);
  g_free (model_path);
  g_free (ext_delegate_path);
  if (ext_delegate_kv_table)
    g_hash_table_unref (ext_delegate_kv_table);
  g_free (custom_op_lib_path);
  g_free (custom_op_registerer);

  gst_tensors_info_free (&inputTensorMeta);
  gst_tensors_info_free (&outputTensorMeta);
}

/**
 * @brief Exchange a fully initialized model with the one shared by the filters.
 * @note The caller holds the shared interpreter lock. Keep the mutex in place
 *       and move the tensor caches with the interpreter that owns the tensors.
 */
void
TFLiteInterpreter::swapModel (TFLiteInterpreter &other)
{
  std::swap (model_path, other.model_path);
  std::swap (is_cached_after_first_invoke, other.is_cached_after_first_invoke);
  std::swap (is_xnnpack_delegated, other.is_xnnpack_delegated);
  std::swap (ext_delegate_path, other.ext_delegate_path);
  std::swap (ext_delegate_kv_table, other.ext_delegate_kv_table);
  std::swap (qnn_backend_type, other.qnn_backend_type);
  std::swap (qnn_performance_mode, other.qnn_performance_mode);
  std::swap (custom_op_lib_path, other.custom_op_lib_path);
  std::swap (custom_op_registerer, other.custom_op_registerer);
  std::swap (custom_op_lib, other.custom_op_lib);
  std::swap (delegate_ptr, other.delegate_ptr);
  std::swap (model, other.model);
  std::swap (interpreter, other.interpreter);
  std::swap (inputTensorMeta, other.inputTensorMeta);
  std::swap (outputTensorMeta, other.outputTensorMeta);
  std::swap (inputTensorPtr, other.inputTensorPtr);
  std::swap (outputTensorPtr, other.outputTensorPtr);
}

/**
 * @brief Internal implementation of TFLiteCore's invoke()
 */
int
TFLiteInterpreter::invoke (const GstTensorMemory *input, GstTensorMemory *output)
{
  int64_t start_time, stop_time;
  TfLiteTensor *tensor_ptr;
  TfLiteStatus status;

  start_time = g_get_monotonic_time ();

  /**
   * XNNPACK Delegate uses fixed buffer address for input/output tensors.
   * Therefore tensor data is to be manually copied from/to input/output
   * GStreamer buffers memory whose address changes at every round.
   */
  if (is_xnnpack_delegated) {
    for (unsigned int i = 0; i < inputTensorMeta.num_tensors; ++i) {
      tensor_ptr = inputTensorPtr[i];

      /* Replace g_assert with explicit error check for release builds */
      if (tensor_ptr->bytes != input[i].size) {
        ml_loge ("Tensor size mismatch for input tensor %u: expected %zu, got %zu",
            i, tensor_ptr->bytes, input[i].size);
        return -EINVAL;
      }

      memcpy (tensor_ptr->data.raw, input[i].data, input[i].size);
    }
  } else {
    for (unsigned int i = 0; i < inputTensorMeta.num_tensors; ++i) {
      tensor_ptr = inputTensorPtr[i];
      tensor_ptr->data.raw = (char *) input[i].data;
    }

    for (unsigned int i = 0; i < outputTensorMeta.num_tensors; ++i) {
      tensor_ptr = outputTensorPtr[i];
      tensor_ptr->data.raw = (char *) output[i].data;
    }
  }

  stop_time = g_get_monotonic_time ();

  tflite_internal_stats.total_overhead_latency += stop_time - start_time;

  start_time = g_get_monotonic_time ();
  status = interpreter->Invoke ();

  /**
   * After the very first invoke, the output buffer address may change.
   * To handle the case, memcpy the output buffer directly.
   */
  if (is_xnnpack_delegated || !is_cached_after_first_invoke) {
    for (unsigned int i = 0; i < outputTensorMeta.num_tensors; ++i) {
      tensor_ptr = outputTensorPtr[i];

      /* Replace g_assert with explicit error check for release builds */
      if (tensor_ptr->bytes != output[i].size) {
        ml_loge ("Tensor size mismatch for output tensor %u: expected %zu, got %zu",
            i, tensor_ptr->bytes, output[i].size);
        return -EINVAL;
      }

      memcpy (output[i].data, tensor_ptr->data.raw, output[i].size);
    }
  }

  stop_time = g_get_monotonic_time ();

  tflite_internal_stats.total_invoke_latency += stop_time - start_time;
  tflite_internal_stats.total_invoke_num += 1;

#if (DBG)
  ml_logi ("Invoke() is finished: %" G_GINT64_FORMAT "ms, model path: %s",
      (stop_time - start_time) / 1000, getModelPath ());
  ml_logi ("%" G_GINT64_FORMAT " invoke average %" G_GINT64_FORMAT
           ", total overhead %" G_GINT64_FORMAT,
      tflite_internal_stats.total_invoke_num,
      (tflite_internal_stats.total_invoke_latency / tflite_internal_stats.total_invoke_num),
      tflite_internal_stats.total_overhead_latency);
#endif

  if (status != kTfLiteOk) {
    ml_loge ("Failed to invoke");
    return -1;
  }

  if (!is_cached_after_first_invoke) {
    if (cacheInOutTensorPtr () == 0) {
      is_cached_after_first_invoke = true;
    } else {
      ml_logw ("Failed to cache tensor memory ptr");
    }
  }

  return 0;
}

/**
 * @brief Internal implementation of TFLiteCore's loadModel()
 * @param op_lib the custom-op library to register the ops of, or nullptr
 * @param op_registerer the registerer in op_lib, or nullptr for the default
 * @return 0 if OK. non-zero if error.
 */
int
TFLiteInterpreter::loadModel (int num_threads, tflite_delegate_e delegate_e,
    const char *op_lib, const char *op_registerer)
{
  TfLiteDelegate *delegate;
  /* Both open and reload build in a fresh wrapper before publishing it. */
  g_return_val_if_fail (!interpreter, -EINVAL);
#if (DBG)
  gint64 start_time, stop_time;
  start_time = g_get_monotonic_time ();
#endif

  model = tflite::FlatBufferModel::BuildFromFile (model_path);
  if (!model) {
    ml_loge ("Failed to mmap model\n");
    return -1;
  }

  /**
   * If got any trouble at model, active below code. It'll be help to analyze.
   * model->error_reporter ();
   */

#ifdef TFLITE_RESOLVER_WITHOUT_DEFAULT_DELEGATES
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
#else
  tflite::ops::builtin::BuiltinOpResolver resolver;
#endif
  if (op_lib) {
    custom_op_lib.reset (registerCustomOps (resolver, op_lib, op_registerer));
    if (!custom_op_lib)
      return -2;
  }

  setCustomOp (op_lib, op_registerer);

  tflite::InterpreterBuilder (*model, resolver) (&interpreter);
  if (!interpreter) {
    ml_loge ("Failed to construct interpreter\n");
    return -2;
  }

  if (num_threads > 0) {
    int n = static_cast<int> (std::thread::hardware_concurrency ());

    num_threads = MIN (n, num_threads);
    ml_logi ("Set the number of threads (%d)", num_threads);
    interpreter->SetNumThreads (num_threads);
  }

  /** set delegate after the accelerator prop */
  switch (delegate_e) {
    case TFLITE_DELEGATE_XNNPACK:
      {
#ifdef TFLITE_XNNPACK_DELEGATE_SUPPORTED
        /* set xnnpack delegate */
        TfLiteXNNPackDelegateOptions xnnpack_options
            = TfLiteXNNPackDelegateOptionsDefault ();
        xnnpack_options.num_threads = (num_threads > 1) ? num_threads : 0;

        is_xnnpack_delegated = true;
        ml_logw ("Input/output tensors should be memcpy-ed rather than explicitly assigning its ptr when XNNPACK Delegate is used.");
        ml_logw ("This could cause performance degradation if sizes of input/output tensors are large");

        delegate = TfLiteXNNPackDelegateCreate (&xnnpack_options);
        void (*deleter) (TfLiteDelegate *) = [] (TfLiteDelegate *delegate_) {
          TfLiteXNNPackDelegateDelete (delegate_);
        };

        setDelegate (delegate, deleter);
#else
        ml_logw ("NNStreamer was built without XNNPACK delegate. Given delegate option XNNPACK is ignored.");
#endif
        break;
      }
    case TFLITE_DELEGATE_GPU:
      {
#if TFLITE_GPU_DELEGATE_SUPPORTED
        /* set gpu delegate when accelerator set to GPU */
        TfLiteGpuDelegateOptionsV2 options = TfLiteGpuDelegateOptionsV2Default ();
        options.experimental_flags = TFLITE_GPU_EXPERIMENTAL_FLAGS_NONE;
        options.experimental_flags |= TFLITE_GPU_EXPERIMENTAL_FLAGS_ENABLE_QUANT;

        /**
         * NNStreamer filter for TFLite2 GPU delegate only supports OpenCL backend
         * since GLES v3.1 backend has a constraint that
         * Invoke() must be called from the same EGLContext.
         */
        options.experimental_flags |= TFLITE_GPU_EXPERIMENTAL_FLAGS_CL_ONLY;
        options.inference_priority1 = TFLITE_GPU_INFERENCE_PRIORITY_MIN_LATENCY;
        options.inference_priority2 = TFLITE_GPU_INFERENCE_PRIORITY_MIN_MEMORY_USAGE;
        options.inference_priority3 = TFLITE_GPU_INFERENCE_PRIORITY_MAX_PRECISION;

        delegate = TfLiteGpuDelegateV2Create (&options);
        void (*deleter) (TfLiteDelegate *) = [] (TfLiteDelegate *delegate_) {
          TfLiteGpuDelegateV2Delete (delegate_);
        };

        setDelegate (delegate, deleter);
#else
        ml_logw ("NNStreamer was built without GPU delegate. Given delegate option GPU is ignored.");
#endif
        break;
      }
    case TFLITE_DELEGATE_NNAPI:
      {
#if TFLITE_NNAPI_DELEGATE_SUPPORTED
        /* set nnapi delegate when accelerator set to auto (cpu.neon in Android) or NPU */
        delegate = new tflite::StatefulNnApiDelegate ();
        void (*deleter) (TfLiteDelegate *) = [] (TfLiteDelegate *delegate_) {
          delete reinterpret_cast<tflite::StatefulNnApiDelegate *> (delegate_);
        };

        setDelegate (delegate, deleter);
#else
        ml_logw ("NNStreamer was built without NNAPI delegate. Given delegate option NNAPI is ignored.");
#endif
        break;
      }
    case TFLITE_DELEGATE_EXTERNAL:
      {
#ifdef TFLITE_EXTERNAL_DELEGATE_SUPPORTED
        /**
         * Do not use TfLiteExternalDelegateCreate (): if the library gives no delegate,
         * it returns an uninitialized one. Fixed in TF-Lite 2.22.0; use it again once that
         * is the minimum version.
         * RTLD_NODELETE keeps the library for the delegate after its handle is closed.
         */
        typedef TfLiteDelegate *(*create_f) (const char *const *keys,
            const char *const *values, size_t num, void (*report_error) (const char *));
        typedef void (*destroy_f) (TfLiteDelegate *);
        std::vector<const char *> keys, values;

        void *lib = dlopen (ext_delegate_path, RTLD_LAZY | RTLD_LOCAL | RTLD_NODELETE);
        if (!lib) {
          ml_loge ("Failed to load the external delegate library: %s", dlerror ());
          return -2;
        }

        create_f create = reinterpret_cast<create_f> (
            dlsym (lib, "tflite_plugin_create_delegate"));
        destroy_f destroy = reinterpret_cast<destroy_f> (
            dlsym (lib, "tflite_plugin_destroy_delegate"));
        dlclose (lib);

        if (!create || !destroy) {
          ml_loge ("The external delegate library '%s' does not provide both tflite_plugin_create_delegate () and tflite_plugin_destroy_delegate ().",
              ext_delegate_path);
          return -2;
        }

        /* Add optional key values to delegate configuration */
        if (ext_delegate_kv_table) {
          GHashTable *table = ext_delegate_kv_table;
          GHashTableIter iter;
          gchar *key, *value;

          g_hash_table_iter_init (&iter, table);
          while (g_hash_table_iter_next (&iter, (gpointer *) &key, (gpointer *) &value)) {
            keys.push_back (key);
            values.push_back (value);
          }
        }

        delegate = create (keys.data (), values.data (), keys.size (), nullptr);
        if (!delegate) {
          ml_loge ("The external delegate library '%s' failed to create a delegate.",
              ext_delegate_path);
          return -2;
        }

        setDelegate (delegate, destroy);
#else
        ml_logw ("NNStreamer was built without external delegate. Given delegate option external is ignored.");
#endif
        break;
      }
    case TFLITE_DELEGATE_QNN:
      {
#ifdef TFLITE_QNN_DELEGATE_SUPPORTED
        QnnDelegateApiVersion qnn_delegate_api_version = TfLiteQnnDelegateGetApiVersion ();
        nns_logi ("QNN Delegate API version: %u.%u.%u", qnn_delegate_api_version.major,
            qnn_delegate_api_version.minor, qnn_delegate_api_version.patch);

        TfLiteQnnDelegateOptions options = TfLiteQnnDelegateOptionsDefault ();

        /* Set backend type (GPU, HTP, DSP) */
        switch (qnn_backend_type) {
          case QNN_BACKEND_GPU:
            options.backend_type = kGpuBackend;
            break;
          case QNN_BACKEND_HTP:
            options.backend_type = kHtpBackend;
            break;
          case QNN_BACKEND_DSP:
            options.backend_type = kDspBackend;
            break;
          default:
            ml_loge ("Please set proper QNN Backend option");
            return -1;
        }

        /* Set performance mode (default, high performance, power saver) */
        switch (qnn_performance_mode) {
          case QNN_PERFMODE_HighPerf:
            options.dsp_options.performance_mode = kDspHighPerformance;
            options.htp_options.performance_mode = kHtpHighPerformance;
            options.gpu_options.performance_mode = kGpuHigh;
            break;
          case QNN_PERFMODE_PowerSaver:
            options.dsp_options.performance_mode = kDspPowerSaver;
            options.htp_options.performance_mode = kHtpPowerSaver;
            options.gpu_options.performance_mode = kGpuLow;
            break;
          case QNN_PERFMODE_Default:
            // do nothing
            break;
          default:
            break;
        }

        /* Set log level as Warn */
        options.log_level = kLogLevelWarn;

        delegate = TfLiteQnnDelegateCreate (&options);
        void (*deleter) (TfLiteDelegate *) = [] (TfLiteDelegate *delegate_) {
          TfLiteQnnDelegateDelete (delegate_);
        };

        setDelegate (delegate, deleter);
#else
        ml_logw ("NNStreamer was built without QNN delegate. Given delegate option QNN is ignored.");
#endif
        break;
      }
    default:
      break;
  }

  delegate = getDelegate ();
  if (delegate != nullptr) {
    if (interpreter->ModifyGraphWithDelegate (delegate) != kTfLiteOk) {
      ml_loge ("Failed to apply delegate\n");
      return -2;
    }
  }

  if (interpreter->AllocateTensors () != kTfLiteOk) {
    ml_loge ("Failed to allocate tensors\n");
    return -2;
  }

#if (DBG)
  stop_time = g_get_monotonic_time ();
  ml_logi ("Model is loaded: %" G_GINT64_FORMAT, (stop_time - start_time));
#endif
  return 0;
}

/**
 * @brief	return the data type of the tensor
 * @param tfType	: the defined type of Tensorflow Lite
 * @return the enum of defined _NNS_TYPE
 */
tensor_type
TFLiteInterpreter::getTensorType (TfLiteType tfType)
{
  switch (tfType) {
    case kTfLiteFloat32:
      return _NNS_FLOAT32;
    case kTfLiteUInt8:
      return _NNS_UINT8;
    case kTfLiteInt32:
      return _NNS_INT32;
    case kTfLiteBool:
#ifdef TFLITE_INT8
    case kTfLiteInt8:
#endif
      return _NNS_INT8;
#ifdef TFLITE_INT16
    case kTfLiteInt16:
      return _NNS_INT16;
#endif
    case kTfLiteInt64:
      return _NNS_INT64;
#ifdef TFLITE_FLOAT16
    case kTfLiteFloat16:
#ifdef FLOAT16_SUPPORT
      return _NNS_FLOAT16;
#else
      ml_loge ("NNStreamer requires -DFLOAT16_SUPPORT as a build option to enable float16 type. This binary does not have float16 feature enabled; thus, float16 type is not supported in this instance.\n");
      break;
#endif
#endif
    case kTfLiteString:
#ifdef TFLITE_COMPLEX64
    case kTfLiteComplex64:
#endif
    default:
      ml_loge ("Not supported Tensorflow Data Type: [%d].", tfType);
      /** @todo Support other types */
      break;
  }

  return _NNS_END;
}

/**
 * @brief	return the Dimension of Tensor.
 * @param tensor_idx	: the real index of model of the tensor
 * @param[out] dim	: the array of the tensor
 * @return 0 if OK. non-zero if error.
 * @note assume that the interpreter lock was already held.
 */
int
TFLiteInterpreter::getTensorDim (int tensor_idx, tensor_dim dim)
{
  TfLiteIntArray *tensor_dims = interpreter->tensor (tensor_idx)->dims;
  int len = tensor_dims->size;

  /* 0-init */
  for (guint i = 0; i < NNS_TENSOR_RANK_LIMIT; ++i)
    dim[i] = 0;

  if (len > NNS_TENSOR_RANK_LIMIT)
    return -EPERM;

  /* the order of dimension is reversed at CAPS negotiation */
  std::reverse_copy (tensor_dims->data, tensor_dims->data + len, dim);

  return 0;
}

/**
 * @brief extract and store the information of given tensor list
 * @param tensor_idx_list list of index of tensors in tflite interpreter
 * @param[out] tensorMeta tensors to set the info into
 * @return 0 if OK. non-zero if error.
 */
int
TFLiteInterpreter::setTensorProp (
    const std::vector<int> &tensor_idx_list, GstTensorsInfo *tensorMeta)
{
  unsigned int num = tensor_idx_list.size ();

  if (num < 1 || num > NNS_TENSOR_SIZE_LIMIT) {
    ml_loge ("The number of tensors is %u and it should be between 1 and %d.",
        num, NNS_TENSOR_SIZE_LIMIT);
    return -1;
  }

  tensorMeta->num_tensors = num;

  for (unsigned int i = 0; i < tensorMeta->num_tensors; ++i) {
    int idx = tensor_idx_list[i];
    GstTensorInfo *info = gst_tensors_info_get_nth_info (tensorMeta, i);

    if (getTensorDim (idx, info->dimension)) {
      ml_loge ("failed to get the dimension of input tensors");
      return -1;
    }
    info->type = getTensorType (interpreter->tensor (idx)->type);
    info->name = g_strdup (interpreter->tensor (idx)->name);

#if (DBG)
    gchar *dim_str = gst_tensor_get_dimension_string (info->dimension);
    ml_logi ("tensorMeta[%d] >> name[%s], type[%d], dim[%s]", i, info->name,
        info->type, dim_str);
    g_free (dim_str);
#endif
  }
  return 0;
}

/**
 * @brief extract and store the information of input tensors
 * @return 0 if OK. non-zero if error.
 */
int
TFLiteInterpreter::setInputTensorProp ()
{
  gst_tensors_info_free (&inputTensorMeta);
  return setTensorProp (interpreter->inputs (), &inputTensorMeta);
}

/**
 * @brief extract and store the information of output tensors
 * @return 0 if OK. non-zero if error.
 */
int
TFLiteInterpreter::setOutputTensorProp ()
{
  gst_tensors_info_free (&outputTensorMeta);
  return setTensorProp (interpreter->outputs (), &outputTensorMeta);
}

/**
 * @brief set the Dimension for Input Tensor.
 * @param info Structure for input tensor info.
 * @return 0 if OK. non-zero if error.
 * @note rank can be changed dependent on the model
 */
int
TFLiteInterpreter::setInputTensorsInfo (const GstTensorsInfo *info)
{
  TfLiteStatus status = kTfLiteOk;
  const std::vector<int> &input_idx_list = interpreter->inputs ();
  int input_rank, cur_rank, dim;

  /** Cannot change the number of inputs */
  if (info->num_tensors != input_idx_list.size ())
    return -EINVAL;

  for (unsigned int tensor_idx = 0; tensor_idx < info->num_tensors; ++tensor_idx) {
    tensor_type tf_type;
    const GstTensorInfo *tensor_info;

    tensor_info = gst_tensors_info_get_nth_info ((GstTensorsInfo *) info, tensor_idx);
    cur_rank = gst_tensor_info_get_rank (tensor_info);

    /** cannot change the type of input */
    tf_type = getTensorType (interpreter->tensor (input_idx_list[tensor_idx])->type);
    if (tf_type != tensor_info->type)
      return -EINVAL;

    /**
     * Given that the rank intended by the user cannot be exactly determined,
     * iterate over all possible ranks starting from MIN rank to the actual rank
     * of the dimension array. In case of none of these ranks work, return error
     */
    for (input_rank = cur_rank - 1; input_rank > 0; input_rank--) {
      if (tensor_info->dimension[input_rank] > 1)
        break;
    }

    for (int rank = input_rank + 1; rank <= NNS_TENSOR_RANK_LIMIT; rank++) {
      std::vector<int> dims (rank);
      /* the order of dimension is reversed at CAPS negotiation */
      for (int idx = 0; idx < rank; idx++) {
        /** check overflow when storing uint32_t in int container */
        if (tensor_info->dimension[rank - idx - 1] > INT_MAX)
          return -ERANGE;
        dim = tensor_info->dimension[rank - idx - 1];
        dims[idx] = (dim > 0) ? dim : 1;
      }
      status = interpreter->ResizeInputTensor (input_idx_list[tensor_idx], dims);
      if (status == kTfLiteOk) {
        status = interpreter->AllocateTensors ();
        if (status == kTfLiteOk)
          break;
      }
    }

    /** return error when none of the ranks worked */
    if (status != kTfLiteOk)
      return -EPERM;
  }

  return 0;
}

/**
 * @brief update the model path
 */
void
TFLiteInterpreter::setModelPath (const char *_model_path)
{
  if (_model_path) {
    g_free (model_path);
    model_path = g_strdup (_model_path);
  }
}

/**
 * @brief update external delegate library path and options
 */
void
TFLiteInterpreter::setExtDelegate (const char *lib_path, GHashTable *key_val)
{
  g_free (ext_delegate_path);
  if (lib_path)
    ext_delegate_path = g_strdup (lib_path);
  else
    ext_delegate_path = nullptr;

  if (ext_delegate_kv_table)
    g_hash_table_unref (ext_delegate_kv_table);

  if (key_val) {
    g_hash_table_ref (key_val);
    ext_delegate_kv_table = key_val;
  } else
    ext_delegate_kv_table = nullptr;
}

/**
 * @brief get external delegate library path and options
 */
void
TFLiteInterpreter::getExtDelegate (const char **lib_path, GHashTable **key_val)
{
  *lib_path = ext_delegate_path;
  *key_val = ext_delegate_kv_table;
}

/**
 * @brief update the custom-op library path and its registerer
 */
void
TFLiteInterpreter::setCustomOp (const char *lib_path, const char *registerer)
{
  char *new_lib_path = g_strdup (lib_path);
  char *new_registerer = g_strdup (registerer);

  g_free (custom_op_lib_path);
  custom_op_lib_path = new_lib_path;
  g_free (custom_op_registerer);
  custom_op_registerer = new_registerer;
}

/**
 * @brief get the custom-op library path and its registerer
 */
void
TFLiteInterpreter::getCustomOp (const char **lib_path, const char **registerer)
{
  *lib_path = custom_op_lib_path;
  *registerer = custom_op_registerer;
}

/**
 * @brief Load the custom-op library and let its registerer add its ops to the resolver.
 * @details The registerer has the signature of the custom_op_registerers of
 *          TensorFlow Lite Python: void (*) (tflite::MutableOpResolver *).
 *          The caller keeps the library loaded as long as the interpreter
 *          built from the resolver, which runs its kernels.
 * @return the handle of the library, or nullptr if the library or the registerer is not found.
 */
void *
TFLiteInterpreter::registerCustomOps (tflite::MutableOpResolver &resolver,
    const char *op_lib, const char *op_registerer)
{
  const char *name = op_registerer ? op_registerer : TFLITE_CUSTOM_OP_REGISTERER;
  void (*registerer) (tflite::MutableOpResolver *);
  void *handle;

  handle = dlopen (op_lib, RTLD_NOW | RTLD_LOCAL);
  if (!handle) {
    ml_loge ("Failed to load the custom-op library %s: %s", op_lib, dlerror ());
    return nullptr;
  }

  registerer = reinterpret_cast<void (*) (tflite::MutableOpResolver *)> (
      dlsym (handle, name));
  if (!registerer) {
    ml_loge ("The custom-op library %s has no registerer %s.", op_lib, name);
    dlclose (handle);
    return nullptr;
  }

  registerer (&resolver);
  return handle;
}

/**
 * @brief cache input and output tensor ptr before invoke
 * @return 0 on success. -errno on failure.
 */
int
TFLiteInterpreter::cacheInOutTensorPtr ()
{
  int tensor_idx;
  TfLiteTensor *tensor_ptr;
  GstTensorInfo *info;

  inputTensorPtr.clear ();
  inputTensorPtr.reserve (inputTensorMeta.num_tensors);
  for (unsigned int i = 0; i < inputTensorMeta.num_tensors; ++i) {
    tensor_idx = interpreter->inputs ()[i];
    tensor_ptr = interpreter->tensor (tensor_idx);

    info = gst_tensors_info_get_nth_info (&inputTensorMeta, i);
    if (tensor_ptr->bytes != gst_tensor_info_get_size (info))
      goto fail_exit;

    inputTensorPtr.push_back (tensor_ptr);
  }

  outputTensorPtr.clear ();
  outputTensorPtr.reserve (outputTensorMeta.num_tensors);
  for (unsigned int i = 0; i < outputTensorMeta.num_tensors; ++i) {
    tensor_idx = interpreter->outputs ()[i];
    tensor_ptr = interpreter->tensor (tensor_idx);

    info = gst_tensors_info_get_nth_info (&outputTensorMeta, i);
    if (tensor_ptr->bytes != gst_tensor_info_get_size (info))
      goto fail_exit;

    outputTensorPtr.push_back (tensor_ptr);
  }

  return 0;

fail_exit:
  inputTensorPtr.clear ();
  outputTensorPtr.clear ();
  return -EINVAL;
}

/**
 * @brief	TFLiteCore constructor
 */
TFLiteCore::TFLiteCore (const GstTensorFilterProperties *prop)
{
  num_threads = -1;
  accelerator = ACCL_NONE;
  delegate = TFLITE_DELEGATE_NONE;
  shared_tensor_filter_key = NULL;
  g_mutex_init (&interpreter_lock);

  if (prop->shared_tensor_filter_key) {
    shared_tensor_filter_key = g_strdup (prop->shared_tensor_filter_key);
    if (!checkSharedInterpreter (prop))
      interpreter = new TFLiteInterpreter ();
  } else
    interpreter = new TFLiteInterpreter ();

  if (interpreter == NULL)
    nns_logd ("Failed to allocate memory for interpreter");
}

/**
 * @brief callback method to destroy interpreter for shared model
 * @param interpreter TFLiteInterpreter*
 */
void
free_interpreter (void *interpreter)
{
  TFLiteInterpreter *self = reinterpret_cast<TFLiteInterpreter *> (interpreter);
  delete self;
}

/**
 * @brief	TFLiteCore destructor
 */
TFLiteCore::~TFLiteCore ()
{
  if (shared_tensor_filter_key) {
    G_LOCK (slock);
    if (!nnstreamer_filter_shared_model_remove (this, shared_tensor_filter_key, free_interpreter)) {
      nns_loge ("failed to remove shared model");
    }
    G_UNLOCK (slock);
    g_free (shared_tensor_filter_key);
  } else {
    delete interpreter;
  }
  g_mutex_clear (&interpreter_lock);
}

/**
 * @brief	check the shared interpreter
 * The shared model representation (interpreter) is allocated or shared.
 * If `shared_tensor_filter_key` is already existed, it will share the TFLiteInterpreter.
 * in the opposite case, the new TFLiteInterpreter will allocated and registered at the shared table.
 */
gboolean
TFLiteCore::checkSharedInterpreter (const GstTensorFilterProperties *prop)
{
  TFLiteInterpreter *temp_interpreter = nullptr;
  gboolean result = FALSE;

  G_LOCK (slock);
  temp_interpreter = (TFLiteInterpreter *) nnstreamer_filter_shared_model_get (
      this, shared_tensor_filter_key);

  if (!temp_interpreter) {
    /* create new interpreter */
    TFLiteInterpreter *new_interpreter = new TFLiteInterpreter ();
    temp_interpreter = (TFLiteInterpreter *) nnstreamer_filter_shared_model_insert_and_get (
        this, shared_tensor_filter_key, new_interpreter);
    if (!temp_interpreter) {
      ml_loge ("Failed to insert the model representation!");
      g_free (shared_tensor_filter_key);
      shared_tensor_filter_key = NULL;
      delete new_interpreter;
      goto unlock_and_exit;
    }
  }
  /* shared model exists */
  else {
    temp_interpreter->lock ();
    int different = g_strcmp0 (prop->model_files[0], temp_interpreter->getModelPath ());
    temp_interpreter->unlock ();
    if (different) {
      ml_logw ("The model paths are not equal, models are not shared.");
      nnstreamer_filter_shared_model_remove (this, shared_tensor_filter_key, free_interpreter);
      g_free (shared_tensor_filter_key);
      shared_tensor_filter_key = NULL;
      goto unlock_and_exit;
    }
  }
  /* success */
  interpreter = temp_interpreter;
  result = TRUE;

unlock_and_exit:
  G_UNLOCK (slock);

  if (result) {
    ml_logd ("The model representation is shared: key=[%s]", shared_tensor_filter_key);
  }

  return result;
}

/**
 * @brief	Set the accelerator for the tf engine
 */
void
TFLiteCore::setAccelerator (accl_hw hw, tflite_delegate_e d)
{
  accelerator = hw;
  delegate = d;

  /* set possible tensorflow-lite delegate from accelerator */
  if (delegate == TFLITE_DELEGATE_NONE) {
    /** @todo update condition to set delegate from accl hw */
    switch (accelerator) {
      case ACCL_GPU:
        delegate = TFLITE_DELEGATE_GPU;
        break;
      default:
        break;
    }
  }

  ml_logd ("Set tensorflow-lite delegate %d", delegate);
  return;
}

/**
 * @brief	initialize the object with tflite model
 * @param	option options to initialize tf-lite model
 * @return 0 if OK. non-zero if error.
 *        -1 if the model is not loaded.
 *        -2 if the initialization of input tensor is failed.
 *        -3 if the initialization of output tensor is failed.
 *        -4 if the caching of input and output tensors failed.
 */
int
TFLiteCore::init (tflite_option_s *option)
{
  TFLiteInterpreter next;

  next.setModelPath (option->model_file);
  next.setExtDelegate (option->ext_delegate_path, option->ext_delegate_kv_table);
  next.qnn_backend_type = option->qnn_backend_type;
  next.qnn_performance_mode = option->qnn_performance_mode;
  num_threads = option->num_threads;
  int err;

  setAccelerator (option->accelerator, option->delegate);
  g_message ("accl = %s", get_accl_hw_str (accelerator));

  if ((err = next.loadModel (num_threads, delegate, option->custom_op_lib_path,
           option->custom_op_registerer))) {
    ml_loge ("Failed to load model (TensorFlow-lite interpreter->loadModel() has returned %d. Please check if the model, '%s', is accessible and compatible with the given TensorFlow-lite instance. For example, this TensorFlow-lite's version might not support the given model.\n",
        err, option->model_file);
    return -1;
  }
  if (next.setInputTensorProp ()) {
    ml_loge ("Failed to initialize input tensor\n");
    return -2;
  }
  if (next.setOutputTensorProp ()) {
    ml_loge ("Failed to initialize output tensor\n");
    return -3;
  }
  if (next.cacheInOutTensorPtr ()) {
    ml_loge ("Failed to cache input and output tensors storage\n");
    return -4;
  }

  /* A failed open must leave the previous model and its reload options intact.
   * The local wrapper releases the old interpreter before its dependencies. */
  g_mutex_lock (&interpreter_lock);
  interpreter->lock ();
  /* A shared reload may have changed the model while this open was building. */
  if (interpreter->getModelPath ()
      && g_strcmp0 (interpreter->getModelPath (), next.getModelPath ()) != 0) {
    interpreter->unlock ();
    g_mutex_unlock (&interpreter_lock);
    ml_loge ("The shared model changed while opening the filter.");
    return -1;
  }
  interpreter->swapModel (next);
  interpreter->unlock ();
  g_mutex_unlock (&interpreter_lock);
  return 0;
}

/**
 * @brief extract and store the information of input tensors
 * @return 0 if OK. non-zero if error.
 */
int
TFLiteCore::setInputTensorProp ()
{
  int err;

  g_mutex_lock (&interpreter_lock);
  interpreter->lock ();
  err = interpreter->setInputTensorProp ();
  interpreter->unlock ();
  g_mutex_unlock (&interpreter_lock);

  return err;
}

/**
 * @brief extract and store the information of output tensors
 * @return 0 if OK. non-zero if error.
 */
int
TFLiteCore::setOutputTensorProp ()
{
  int err;

  g_mutex_lock (&interpreter_lock);
  interpreter->lock ();
  err = interpreter->setOutputTensorProp ();
  interpreter->unlock ();
  g_mutex_unlock (&interpreter_lock);

  return err;
}

/**
 * @brief	return the Dimension of Input Tensor.
 * @param[out] info Structure for tensor info.
 * @todo return whole array rather than index 0
 * @return 0 if OK. non-zero if error.
 */
int
TFLiteCore::getInputTensorDim (GstTensorsInfo *info)
{
  g_mutex_lock (&interpreter_lock);
  interpreter->lock ();
  gst_tensors_info_copy (info, interpreter->getInputTensorsInfo ());
  interpreter->unlock ();
  g_mutex_unlock (&interpreter_lock);

  return 0;
}

/**
 * @brief	return the Dimension of Tensor.
 * @param[out] info Structure for tensor info.
 * @todo return whole array rather than index 0
 * @return 0 if OK. non-zero if error.
 */
int
TFLiteCore::getOutputTensorDim (GstTensorsInfo *info)
{
  g_mutex_lock (&interpreter_lock);
  interpreter->lock ();
  gst_tensors_info_copy (info, interpreter->getOutputTensorsInfo ());
  interpreter->unlock ();
  g_mutex_unlock (&interpreter_lock);

  return 0;
}

/**
 * @brief set the Dimension for Input Tensor.
 * @param info Structure for input tensor info.
 * @return 0 if OK. non-zero if error.
 * @note rank can be changed dependent on the model
 */
int
TFLiteCore::setInputTensorDim (const GstTensorsInfo *info)
{
  int err;

  g_mutex_lock (&interpreter_lock);
  interpreter->lock ();
  err = interpreter->setInputTensorsInfo (info);
  interpreter->unlock ();
  g_mutex_unlock (&interpreter_lock);

  return err;
}

/**
 * @brief Replace the interpreter, called by reloadModel
 *        Check input/output tensors have the same info
 * @param new_interpreter new interpreter to replace with
 * @return int 0 if ok, non-zero if error
 */
int
TFLiteCore::reloadInterpreter (TFLiteInterpreter *new_interpreter)
{
  TFLiteInterpreter *old_interpreter;
  int ret = 0;

  g_mutex_lock (&interpreter_lock);
  old_interpreter = interpreter;
  old_interpreter->lock ();
  new_interpreter->lock ();

  if (!old_interpreter->hasSameTensorsInfo (new_interpreter)) {
    ml_loge ("The model has unmatched tensors info\n");
    ret = -EINVAL;
  } else {
    interpreter = new_interpreter;
  }

  new_interpreter->unlock ();
  old_interpreter->unlock ();
  g_mutex_unlock (&interpreter_lock);

  return ret;
}

/**
 * @brief callback method to replace interpreter for shared model
 * @return 0 if the core took the given interpreter, a negative errno if it refused it
 */
int
replace_interpreter (void *instance, void *interpreter)
{
  TFLiteCore *core = reinterpret_cast<TFLiteCore *> (instance);
  TFLiteInterpreter *interpreter_new = reinterpret_cast<TFLiteInterpreter *> (interpreter);
  int ret = core->reloadInterpreter (interpreter_new);

  if (ret != 0)
    nns_loge ("Failed to replace interpreter");

  return ret;
}

/**
 * @brief	reload a model
 * @param	tflite	: the class object
 * @param[in] model_path : the path of model file
 * @return 0 if OK. non-zero if error.
 * @note reloadModel() is asynchronously called with other callbacks. But, it requires
 *       extra memory size enough to temporarily hold both models during this function.
 */
int
TFLiteCore::reloadModel (const char *_model_path)
{
  if (!g_file_test (_model_path, G_FILE_TEST_IS_REGULAR)) {
    ml_loge ("The path of model file(s), %s, to reload is invalid.", _model_path);
    return -EINVAL;
  }

  TFLiteInterpreter *interpreter_temp = interpreter;
  TFLiteInterpreter *interpreter_sub = new TFLiteInterpreter ();
  const char *_ext_delegate_path, *_custom_op_lib_path, *_custom_op_registerer;
  gchar *op_lib, *op_registerer;
  GHashTable *_ext_delegate_kv;
  int ret = -EINVAL;
  int err;

  interpreter_sub->setModelPath (_model_path);
  g_mutex_lock (&interpreter_lock);
  interpreter->lock ();
  interpreter->getExtDelegate (&_ext_delegate_path, &_ext_delegate_kv);
  interpreter_sub->setExtDelegate (_ext_delegate_path, _ext_delegate_kv);
  /* a filter sharing the interpreter may replace these strings while it holds the interpreter */
  interpreter->getCustomOp (&_custom_op_lib_path, &_custom_op_registerer);
  op_lib = g_strdup (_custom_op_lib_path);
  op_registerer = g_strdup (_custom_op_registerer);
  interpreter->unlock ();
  g_mutex_unlock (&interpreter_lock);

  /**
   * load a model into sub interpreter. This loading overhead is independent
   * with main one's activities.
   */
  err = interpreter_sub->loadModel (num_threads, delegate, op_lib, op_registerer);
  g_free (op_lib);
  g_free (op_registerer);
  if (err != 0) {
    ml_loge ("Failed to load model %s\n", _model_path);
    goto error;
  }
  if (interpreter_sub->setInputTensorProp () != 0) {
    ml_loge ("Failed to initialize input tensor\n");
    goto error;
  }
  if (interpreter_sub->setOutputTensorProp () != 0) {
    ml_loge ("Failed to initialize output tensor\n");
    goto error;
  }
  if (interpreter_sub->cacheInOutTensorPtr () != 0) {
    ml_loge ("Failed to cache input and output tensors storage\n");
    goto error;
  }

  if (shared_tensor_filter_key) {
    /**
     * Every core sharing the key compares its own tensors info with the new
     * interpreter while the shared model table is locked. The old interpreter
     * survives a refusal, so it is this function that has to release the new one.
     */
    ret = nnstreamer_filter_shared_model_replace_checked (this, shared_tensor_filter_key,
        interpreter_sub, replace_interpreter, free_interpreter);
    if (ret != 0) {
      ml_loge ("The shared model of the key %s is not reloaded: %d\n",
          shared_tensor_filter_key, ret);
      /**
       * -EBUSY leaves a core on the new interpreter and -EEXIST means the
       * interpreter is the shared one already, so neither may be released here.
       * After -EBUSY the model property is restored to the old path, which the
       * cores left on the new interpreter no longer run; reporting the failure
       * is still better than the use-after-free releasing either would cause.
       */
      if (ret == -EBUSY || ret == -EEXIST)
        return ret;
      goto error;
    }
  } else {
    if (reloadInterpreter (interpreter_sub) != 0) {
      ml_loge ("Failed replace interpreter\n");
      goto error;
    }
    delete interpreter_temp;
  }

  return 0;

error:
  delete interpreter_sub;
  return ret;
}

/**
 * @brief	run the model with the input.
 * @param[in] input : The array of input tensors
 * @param[out]  output : The array of output tensors
 * @return 0 if OK. non-zero if error.
 */
int
TFLiteCore::invoke (const GstTensorMemory *input, GstTensorMemory *output)
{
  int err;

  g_mutex_lock (&interpreter_lock);
  interpreter->lock ();
  err = interpreter->invoke (input, output);
  interpreter->unlock ();
  g_mutex_unlock (&interpreter_lock);

  return err;
}

/**
 * @brief cache input and output tensor ptr before invoke
 */
int
TFLiteCore::cacheInOutTensorPtr ()
{
  int err;

  g_mutex_lock (&interpreter_lock);
  interpreter->lock ();
  err = interpreter->cacheInOutTensorPtr ();
  interpreter->unlock ();
  g_mutex_unlock (&interpreter_lock);

  return err;
}

/**
 * @brief Internal function to get the option for tf-lite model.
 * @return 0 if OK. Non-zero if the model or a custom option is invalid.
 *         The strings and the table the option holds are filled either way
 *         and have to be freed by the caller.
 */
static int
tflite_parseCustomOption (const GstTensorFilterProperties *prop, tflite_option_s *option)
{
  int ret = 0;

  if (prop->num_models != 1 || prop->model_files[0] == NULL)
    return -1;

  option->model_file = prop->model_files[0];
  /* the first accelerator the tensor-filter resolved, as parse_accl_hw () picks */
  option->accelerator = (prop->num_hw > 0) ? prop->hw_list[0] : tflite_accl_default;
  option->delegate = TFLITE_DELEGATE_NONE;
  option->num_threads = -1;
  option->ext_delegate_path = nullptr;
  option->ext_delegate_kv_table = nullptr;
  option->qnn_backend_type = QNN_BACKEND_UNDEFINED;
  option->qnn_performance_mode = QNN_PERFMODE_Default;
  option->custom_op_lib_path = nullptr;
  option->custom_op_registerer = nullptr;

  if (prop->custom_properties) {
    gchar **strv;
    guint i, len;

    strv = g_strsplit (prop->custom_properties, ",", -1);
    len = g_strv_length (strv);

    for (i = 0; i < len; ++i) {
      gchar **pair = g_strsplit (strv[i], ":", -1);

      if (g_strv_length (pair) > 1) {
        g_strstrip (pair[0]);
        g_strstrip (pair[1]);

        if (g_ascii_strcasecmp (pair[0], "NumThreads") == 0) {
          option->num_threads = (int) g_ascii_strtoll (pair[1], NULL, 10);
        } else if (g_ascii_strcasecmp (pair[0], "Delegate") == 0) {
          if (g_ascii_strcasecmp (pair[1], "NNAPI") == 0)
            option->delegate = TFLITE_DELEGATE_NNAPI;
          else if (g_ascii_strcasecmp (pair[1], "GPU") == 0)
            option->delegate = TFLITE_DELEGATE_GPU;
          else if (g_ascii_strcasecmp (pair[1], "XNNPACK") == 0)
            option->delegate = TFLITE_DELEGATE_XNNPACK;
          else if (g_ascii_strcasecmp (pair[1], "External") == 0)
            option->delegate = TFLITE_DELEGATE_EXTERNAL;
          else if (g_ascii_strcasecmp (pair[1], "QNN") == 0)
            option->delegate = TFLITE_DELEGATE_QNN;
          else
            ml_logw ("Unknown option to set tensorflow-lite delegate (%s).", pair[1]);
        } else if (g_ascii_strcasecmp (pair[0], "ExtDelegateLib") == 0) {
          g_free ((gpointer) option->ext_delegate_path);
          option->ext_delegate_path = g_strdup (pair[1]);
        } else if (g_ascii_strcasecmp (pair[0], "ExtDelegateKeyVal") == 0) {
          gchar **kvpairs;
          guint j, kvnum;
          GHashTable *table = option->ext_delegate_kv_table;

          kvpairs = g_strsplit (pair[1], ";", -1);
          kvnum = g_strv_length (kvpairs);

          for (j = 0; j < kvnum; j++) {
            gchar **kv = g_strsplit (kvpairs[j], "#", -1);

            if (g_strv_length (kv) > 1) {
              g_strstrip (kv[0]);
              g_strstrip (kv[1]);
              if (!table) {
                table = g_hash_table_new_full (g_str_hash, g_str_equal, g_free, g_free);
                option->ext_delegate_kv_table = table;
              }
              g_hash_table_insert (table, g_strdup (kv[0]), g_strdup (kv[1]));
            }
            g_strfreev (kv);
          }
          g_strfreev (kvpairs);
        } else if (g_ascii_strcasecmp (pair[0], "QNNBackend") == 0) {
          /* parse QNN Delegate Backend custom options */
          if (g_ascii_strcasecmp (pair[1], "HTP") == 0)
            option->qnn_backend_type = QNN_BACKEND_HTP;
          else if (g_ascii_strcasecmp (pair[1], "DSP") == 0)
            option->qnn_backend_type = QNN_BACKEND_DSP;
          else if (g_ascii_strcasecmp (pair[1], "GPU") == 0)
            option->qnn_backend_type = QNN_BACKEND_GPU;
          else
            ml_logw ("Unknown QNN backend option (%s).", pair[1]);
        } else if (g_ascii_strcasecmp (pair[0], "QNNPerformanceMode") == 0) {
          /* parse QNN Delegate Performance mode custom options */
          if (g_ascii_strcasecmp (pair[1], "default") == 0)
            option->qnn_performance_mode = QNN_PERFMODE_Default;
          else if (g_ascii_strcasecmp (pair[1], "highperformance") == 0)
            option->qnn_performance_mode = QNN_PERFMODE_HighPerf;
          else if (g_ascii_strcasecmp (pair[1], "powersaver") == 0)
            option->qnn_performance_mode = QNN_PERFMODE_PowerSaver;
          else
            ml_logw ("Unknown option for QNN perf mode: %s. Please set one of { \"default\", \"highperformance\", \"powersaver\" }",
                pair[1]);
        } else if (g_ascii_strcasecmp (pair[0], "CustomOp") == 0) {
          if (option->custom_op_lib_path)
            ml_logw ("CustomOp is given again: %s replaces %s.", pair[1],
                option->custom_op_lib_path);
          g_free (option->custom_op_lib_path);
          option->custom_op_lib_path = g_strdup (pair[1]);
        } else if (g_ascii_strcasecmp (pair[0], "CustomOpRegisterer") == 0) {
          if (option->custom_op_registerer)
            ml_logw ("CustomOpRegisterer is given again: %s replaces %s.",
                pair[1], option->custom_op_registerer);
          g_free (option->custom_op_registerer);
          option->custom_op_registerer = g_strdup (pair[1]);
        } else {
          ml_logw ("Unknown option (%s).", strv[i]);
        }
      } else if (pair[0]) {
        g_strstrip (pair[0]);
        if (g_ascii_strcasecmp (pair[0], "CustomOp") == 0
            || g_ascii_strcasecmp (pair[0], "CustomOpRegisterer") == 0) {
          ml_loge ("The custom option %s needs a value (%s:<value>).", pair[0], pair[0]);
          ret = -EINVAL;
        }
      }

      g_strfreev (pair);
    }

    g_strfreev (strv);
  }

  if (option->custom_op_lib_path && option->custom_op_lib_path[0] == '\0') {
    ml_loge ("CustomOp needs the path of a custom-op library.");
    ret = -EINVAL;
  }
  if (option->custom_op_registerer) {
    if (option->custom_op_registerer[0] == '\0') {
      ml_loge ("CustomOpRegisterer needs the name of a registerer function.");
      ret = -EINVAL;
    } else if (!option->custom_op_lib_path) {
      ml_loge ("CustomOpRegisterer needs CustomOp, the library to find the registerer in.");
      ret = -EINVAL;
    }
  }

  if (option->delegate == TFLITE_DELEGATE_EXTERNAL && option->ext_delegate_path == NULL) {
    ml_logw ("No shared lib for external delegate.");
    option->delegate = TFLITE_DELEGATE_NONE;
  }

  return ret;
}

#define tryRecovery(failedAt, status, location, exp) \
  do {                                               \
    status = (exp);                                  \
    if (status != 0) {                               \
      failedAt = location;                           \
      goto recovery_fail;                            \
    }                                                \
  } while (0)

/**
 * @brief A fallback function to recover input tensor dimensions
 */
static void
tflite_setInputDim_recovery (
    TFLiteCore *core, GstTensorsInfo *cur_in_info, const char *reason, int mode)
{
  int failedAt, status;

  tryRecovery (failedAt, status, __LINE__, core->setInputTensorDim (cur_in_info));
  if (mode >= 1)
    tryRecovery (failedAt, status, __LINE__, core->setInputTensorProp ());
  if (mode >= 2)
    tryRecovery (failedAt, status, __LINE__, core->setOutputTensorProp ());
  tryRecovery (failedAt, status, __LINE__, core->cacheInOutTensorPtr ());

  return;

recovery_fail:
  ml_logf ("Tensorflow-lite's setInputDim failed (%s) and its recovery failed (at %d line with error %d), too. "
           "The behavior will be unstable.\n",
      reason, failedAt, status);
}

/**
 * @brief Set the input tensor info and get the output tensor info of the model
 * @param core the tensorflow-lite core of the filter instance
 * @param in_info The dimensions and types of input tensors
 * @param[out] out_info The dimensions and types of output tensors
 * @detail Output Tensor info is recalculated based on the set Input Tensor Info
 */
static int
tflite_setInputDim (TFLiteCore *core, const GstTensorsInfo *in_info, GstTensorsInfo *out_info)
{
  GstTensorsInfo cur_in_info;
  int status;

  /** get current input tensor info for resetting */
  status = core->getInputTensorDim (&cur_in_info);
  if (status != 0)
    goto exit;

  /** set new input tensor info */
  status = core->setInputTensorDim (in_info);
  if (status != 0) {
    tflite_setInputDim_recovery (core, &cur_in_info, "while setting input tensor info", 0);
    goto exit;
  }

  /** update input tensor info */
  if ((status = core->setInputTensorProp ()) != 0) {
    tflite_setInputDim_recovery (core, &cur_in_info, "while updating input tensor info", 1);
    goto exit;
  }

  /** update output tensor info */
  if ((status = core->setOutputTensorProp ()) != 0) {
    tflite_setInputDim_recovery (core, &cur_in_info, "while updating output tensor info", 2);
    goto exit;
  }

  /** update the input and output tensor cache */
  status = core->cacheInOutTensorPtr ();
  if (status != 0) {
    tflite_setInputDim_recovery (
        core, &cur_in_info, "while updating input and output tensor cache", 2);
    goto exit;
  }

  /** get output tensor info to be returned */
  status = core->getOutputTensorDim (out_info);
  if (status != 0) {
    tflite_setInputDim_recovery (
        core, &cur_in_info, "while retrieving update output tensor info", 2);
    goto exit;
  }

exit:
  gst_tensors_info_free (&cur_in_info);

  return status;
}

using nnstreamer::tensor_filter_subplugin;

/**
 * @brief The tensor_filter sub-plugin class of tensorflow-lite
 */
class tflite_subplugin final : public tensor_filter_subplugin
{
  public:
  static void init_filter_tflite ();
  static void fini_filter_tflite ();

  tflite_subplugin ();
  ~tflite_subplugin ();

  tensor_filter_subplugin &getEmptyInstance ();
  void configure_instance (const GstTensorFilterProperties *prop);
  void invoke (const GstTensorMemory *input, GstTensorMemory *output);
  void invoke_dynamic (GstTensorFilterProperties *prop,
      const GstTensorMemory *input, GstTensorMemory *output);
  void getFrameworkInfo (GstTensorFilterFrameworkInfo &info);
  int getModelInfo (model_info_ops ops, GstTensorsInfo &in_info, GstTensorsInfo &out_info);
  int eventHandler (event_ops ops, GstTensorFilterFrameworkEventData &data);

  private:
  TFLiteCore *core; /**< the model of this filter instance; null in an empty instance */

  static const char *name;
  static tflite_subplugin *registeredRepresentation;
};

const char *tflite_subplugin::name = TFLITE_SUBPLUGIN_NAME;
tflite_subplugin *tflite_subplugin::registeredRepresentation = nullptr;

/**
 * @brief Construct an empty instance.
 */
tflite_subplugin::tflite_subplugin ()
    : tensor_filter_subplugin (), core (nullptr)
{
}

/**
 * @brief Close the model of this instance, if any.
 */
tflite_subplugin::~tflite_subplugin ()
{
  delete core;
}

/**
 * @brief Return a new empty instance.
 */
tensor_filter_subplugin &
tflite_subplugin::getEmptyInstance ()
{
  return *(new tflite_subplugin ());
}

/**
 * @brief Load the tensorflow-lite model given by the filter properties.
 * @throws std::invalid_argument if the options cannot be parsed.
 * @throws std::runtime_error if the model cannot be loaded.
 */
void
tflite_subplugin::configure_instance (const GstTensorFilterProperties *prop)
{
  tflite_option_s option = {};
  int err;

#if TFLITE_VERSION_MAJOR < 2
  ml_logw ("tensor_filter of TensorFlow Lite version 1.X is deprecated. Please use of TF Lite 2.X");
#endif
  err = tflite_parseCustomOption (prop, &option);
  if (err == 0) {
    core = new TFLiteCore (prop);
    err = core->init (&option);
  }

  g_free ((gpointer) option.ext_delegate_path);
  if (option.ext_delegate_kv_table)
    g_hash_table_unref (option.ext_delegate_kv_table);
  g_free (option.custom_op_lib_path);
  g_free (option.custom_op_registerer);

  if (!core)
    throw std::invalid_argument ("Failed to parse options to initialize tensorflow-lite model.");

  if (err != 0) {
    delete core;
    core = nullptr;
    throw std::runtime_error ("failed to initialize the object: Tensorflow-lite");
  }
}

/**
 * @brief Run the model with the input.
 * @param[in] input The array of input tensors
 * @param[out] output The array of output tensors
 */
void
tflite_subplugin::invoke (const GstTensorMemory *input, GstTensorMemory *output)
{
  if (!input || !output)
    throw std::invalid_argument (
        "The input and output tensors of tensorflow-lite should not be null.");

  if (core->invoke (input, output) != 0)
    throw std::runtime_error ("Failed to invoke tensorflow-lite model.");
}

/**
 * @brief Refuse invoke-dynamic, which tensorflow-lite does not support.
 */
void
tflite_subplugin::invoke_dynamic (GstTensorFilterProperties *prop,
    const GstTensorMemory *input, GstTensorMemory *output)
{
  UNUSED (prop);
  UNUSED (input);
  UNUSED (output);
  throw std::invalid_argument ("tensorflow-lite does not support invoke-dynamic.");
}

/**
 * @brief Describe the tensorflow-lite sub-plugin.
 */
void
tflite_subplugin::getFrameworkInfo (GstTensorFilterFrameworkInfo &info)
{
  info.name = name;
  info.allow_in_place = FALSE; /** @todo: support this to optimize performance later. */
  info.allocate_in_invoke = FALSE;
  info.run_without_model = FALSE;
  info.verify_model_path = TRUE;
  info.hw_list = tflite_accl_support;
  info.num_hw = G_N_ELEMENTS (tflite_accl_support);
  info.accl_auto = tflite_accl_auto;
  info.accl_default = tflite_accl_default;
  info.statistics = &tflite_internal_stats;
}

/**
 * @brief Get the input and output tensor info, or set the input tensor info.
 * @return 0 if OK. -ENOENT if the ops is not supported. Other non-zero if error.
 */
int
tflite_subplugin::getModelInfo (
    model_info_ops ops, GstTensorsInfo &in_info, GstTensorsInfo &out_info)
{
  switch (ops) {
    case GET_IN_OUT_INFO:
      if (core->getInputTensorDim (&in_info) != 0)
        return -EINVAL;
      return core->getOutputTensorDim (&out_info);
    case SET_INPUT_INFO:
      return tflite_setInputDim (core, &in_info, &out_info);
    default:
      return -ENOENT;
  }
}

/**
 * @brief Reload the model; no other event is handled.
 * @return 0 if OK. -ENOENT if the event is not supported. Other non-zero if error.
 */
int
tflite_subplugin::eventHandler (event_ops ops, GstTensorFilterFrameworkEventData &data)
{
  if (ops != RELOAD_MODEL)
    return -ENOENT;

  if (data.num_models != 1 || data.model_files == NULL)
    return -EINVAL;

  return core->reloadModel (data.model_files[0]);
}

/**
 * @brief Register the tensorflow-lite sub-plugin.
 */
void
tflite_subplugin::init_filter_tflite ()
{
  registeredRepresentation
      = tensor_filter_subplugin::register_subplugin<tflite_subplugin> ();
  nnstreamer_filter_set_custom_property_desc (name, "NumThreads",
      "Number of threads. Set 0 for default behaviors.", "Delegate",
      "TF-Lite delegation options: {'NNAPI', 'GPU', 'XNNPACK', 'External', 'QNN'}."
      " Do not specify to disable delegation.",
      "ExtDelegateLib", "Path to external delegate shared library", "ExtDelegateKeyVal",
      "key/values pairs optional parameters for delegate."
      " Format ExtDelegateKeyVal=key1#value1;key2#value2...",
      "CustomOp", "Path to a shared library registering the custom ops the model uses",
      "CustomOpRegisterer",
      "Function in the CustomOp library registering the custom ops."
      " Default: " TFLITE_CUSTOM_OP_REGISTERER,
      NULL);
}

/**
 * @brief Unregister the tensorflow-lite sub-plugin.
 */
void
tflite_subplugin::fini_filter_tflite ()
{
  g_assert (registeredRepresentation != nullptr);
  tensor_filter_subplugin::unregister_subplugin (registeredRepresentation);
}

/** @brief Initialize this object for tensor_filter subplugin runtime register */
void
init_filter_tflite (void)
{
  tflite_subplugin::init_filter_tflite ();
}

/** @brief Destruct the subplugin */
void
fini_filter_tflite (void)
{
  tflite_subplugin::fini_filter_tflite ();
}
