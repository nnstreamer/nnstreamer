/* SPDX-License-Identifier: LGPL-2.1-only */
/**
 * @file    unittest_filter_litert.cc
 * @date    20 Aug 2026
 * @brief   Unit test for the LiteRT (CompiledModel API) tensor filter sub-plugin
 * @author  MyungJoo Ham <myungjoo.ham@samsung.com>
 * @see     http://github.com/nnstreamer/nnstreamer
 * @bug     No known bugs
 *
 * The golden results (e.g., argmax 951 for orange.png) are shared with the
 * tensorflow2-lite subplugin unit tests, which run the very same .tflite
 * model files with the classic Interpreter API. Any divergence between the
 * two subplugins on the same model is therefore caught at unit test level.
 */

#include <gtest/gtest.h>
#include <glib.h>
#include <glib/gstdio.h>
#include <gst/gst.h>
#include <sys/mman.h>
#include <unistd.h>

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <thread>
#include <vector>

#include <nnstreamer_plugin_api_filter.h>
#include <nnstreamer_util.h>
#include <tensor_common.h>
#include <unittest_util.h>
#include "nnstreamer_plugin_api.h"
#include "nnstreamer_plugin_api_util.h"

#ifdef NNSTREAMER_TEST_LITERT_WRAP_OBSERVER
#include <dlfcn.h>
#include <link.h>

/** @brief Tensor memory whose wraps are counted: the input and both outputs. */
static thread_local const void *_wrap_watched[3];
/** @brief How often each watched memory was wrapped since the last reset. */
static thread_local int _wrap_seen[3];

/**
 * @brief dl_iterate_phdr callback: note the path of the loaded LiteRT runtime.
 * @param[in] info the loaded object
 * @param[in] size unused
 * @param[out] found where to store the path
 * @return non-zero to stop at the first match
 */
static int
_FindLiteRtLibrary (struct dl_phdr_info *info, size_t size, void *found)
{
  const char *slash = strrchr (info->dlpi_name, '/');
  const char *base = slash != nullptr ? slash + 1 : info->dlpi_name;

  (void) size;
  if (!g_str_has_prefix (base, "libLiteRt.so"))
    return 0;

  *(const char **) found = info->dlpi_name;
  return 1;
}

/**
 * @brief Count the tensor buffers created around watched caller memory, then
 * create them with LiteRT's own function.
 *
 * The executable exports this, so the sub-plugin's call lands here first. The
 * sub-plugin loads libLiteRt.so with local binding, out of RTLD_NEXT's reach,
 * so the real function is looked up in the already loaded library, found by
 * its file name, whatever version suffix that carries. The LiteRT types are
 * opaque here; this file does not include the LiteRT headers.
 *
 * libLiteRt.so binds some of its own calls to this symbol too, so those land
 * here as well. In LiteRT 2.2.0 none of them wraps memory a test watches, so
 * each count is the sub-plugin's; a release that starts to would show as a
 * count of 2.
 */
extern "C" int
LiteRtCreateTensorBufferFromHostMemory (const void *tensor_type,
    void *host_buffer_addr, size_t host_buffer_size, void *deallocator, void **buffer)
{
  using Create = int (*) (const void *, void *, size_t, void *, void **);
  Create create = nullptr;
  const char *path = nullptr;
  void *lib = nullptr;

  if (dl_iterate_phdr (_FindLiteRtLibrary, &path) != 0)
    lib = dlopen (path, RTLD_LAZY | RTLD_NOLOAD);

  if (lib != nullptr) {
    create = reinterpret_cast<Create> (dlsym (lib, "LiteRtCreateTensorBufferFromHostMemory"));
    dlclose (lib);
  }
  if (create == nullptr)
    g_printerr ("The wrap counter cannot find LiteRT's own "
                "LiteRtCreateTensorBufferFromHostMemory; every wrap fails.\n");

  for (int k = 0; k < 3; ++k) {
    if (host_buffer_addr != nullptr && host_buffer_addr == _wrap_watched[k])
      ++_wrap_seen[k];
  }

  /* 1 is kLiteRtStatusErrorInvalidArgument: fail the run, not the process */
  return create != nullptr ? create (tensor_type, host_buffer_addr,
                                 host_buffer_size, deallocator, buffer) :
                             1;
}
#endif

/**
 * @brief internal function to get model file path
 */
static gboolean
_GetModelFilePath (gchar **model_file, int option)
{
  const gchar *src_root = g_getenv ("NNSTREAMER_SOURCE_ROOT_PATH");
  g_autofree gchar *root_path = src_root ? g_strdup (src_root) : g_get_current_dir ();
  std::string model_name;

  switch (option) {
    case 0:
      model_name = "mobilenet_v2_1.0_224_quant.tflite";
      break;
    case 1:
      model_name = "mobilenet_v2_1.0_224.tflite";
      break;
    case 2:
      model_name = "simple_32_in_32_out.tflite";
      break;
    case 3:
      model_name = "deeplabv3_257_mv_gpu.tflite";
      break;
    case 4:
      model_name = "dynamic_batch_add_one.tflite";
      break;
    case 5:
      model_name = "uint8_conv_chain.tflite";
      break;
    case 6:
      model_name = "uint8_conv_chain_tail16.tflite";
      break;
    default:
      break;
  }

  *model_file = g_build_filename (
      root_path, "tests", "test_models", "models", model_name.c_str (), NULL);

  return g_file_test (*model_file, G_FILE_TEST_EXISTS);
}

/**
 * @brief internal function to get the orange.png
 */
static gboolean
_GetOrangePngFilePath (gchar **input_file)
{
  const gchar *src_root = g_getenv ("NNSTREAMER_SOURCE_ROOT_PATH");
  g_autofree gchar *root_path = src_root ? g_strdup (src_root) : g_get_current_dir ();

  *input_file = g_build_filename (
      root_path, "tests", "test_models", "data", "orange.png", NULL);

  return g_file_test (*input_file, G_FILE_TEST_EXISTS);
}

/**
 * @brief Set tensor filter properties
 */
static void
_SetFilterProp (GstTensorFilterProperties *prop, const gchar *name,
    const gchar **models, const gchar *custom = NULL)
{
  memset (prop, 0, sizeof (GstTensorFilterProperties));
  prop->fwname = name;
  prop->fw_opened = 0;
  prop->model_files = models;
  prop->num_models = models ? g_strv_length ((gchar **) models) : 0;
  prop->custom_properties = custom;
}

/**
 * @brief Signal to validate the classification result in tensor_sink
 */
static void
check_output (GstElement *element, GstBuffer *buffer, gpointer user_data)
{
  GstMemory *mem_res;
  GstMapInfo info_res;
  gboolean mapped;
  UNUSED (element);

  mem_res = gst_buffer_get_memory (buffer, 0);
  mapped = gst_memory_map (mem_res, &info_res, GST_MAP_READ);
  ASSERT_TRUE (mapped);

  gint is_float = (gint) * ((guint8 *) user_data);
  guint idx, max_idx = 0U;

  if (is_float == 0) {
    guint8 *output = (guint8 *) info_res.data;
    guint8 max_value = 0;

    for (idx = 0; idx < info_res.size; ++idx) {
      if (output[idx] > max_value) {
        max_value = output[idx];
        max_idx = idx;
      }
    }
  } else {
    gfloat *output = (gfloat *) info_res.data;
    /** -G_MAXFLOAT: G_MINFLOAT is the smallest positive normalized value,
     *  which would break the max search for all-negative outputs */
    gfloat max_value = -G_MAXFLOAT;

    for (idx = 0; idx < (info_res.size / sizeof (gfloat)); ++idx) {
      if (output[idx] > max_value) {
        max_value = output[idx];
        max_idx = idx;
      }
    }
  }

  gst_memory_unmap (mem_res, &info_res);
  gst_memory_unref (mem_res);

  /** the same golden index as the tensorflow2-lite unit tests */
  EXPECT_EQ (max_idx, 951U) << "The classification result differs from the "
                               "tensorflow2-lite subplugin's golden result "
                               "for the same model file.";
}

/**
 * @brief Check the litert subplugin is registered.
 */
TEST (nnstreamerFilterLiteRT, checkExistence)
{
  const GstTensorFilterFramework *sp = nnstreamer_filter_find ("litert");
  ASSERT_TRUE (sp != nullptr);
}

/**
 * @brief Positive case with open/close.
 */
TEST (nnstreamerFilterLiteRT, openClose00)
{
  int ret;
  void *data = NULL;
  g_autofree gchar *model_file = NULL;

  ASSERT_TRUE (_GetModelFilePath (&model_file, 1));

  const gchar *model_files[] = { model_file, NULL };
  const GstTensorFilterFramework *sp = nnstreamer_filter_find ("litert");
  ASSERT_TRUE (sp != nullptr);

  GstTensorFilterProperties prop;
  _SetFilterProp (&prop, "litert", model_files);

  ret = sp->open (&prop, &data);
  EXPECT_EQ (ret, 0);
  sp->close (&prop, &data);
}

/**
 * @brief Negative case with an invalid model file path.
 */
TEST (nnstreamerFilterLiteRT, openClose00_n)
{
  int ret;
  void *data = NULL;

  const gchar *model_files[] = { "some/invalid/model/path.tflite", NULL };
  const GstTensorFilterFramework *sp = nnstreamer_filter_find ("litert");
  ASSERT_TRUE (sp != nullptr);

  GstTensorFilterProperties prop;
  _SetFilterProp (&prop, "litert", model_files);

  ret = sp->open (&prop, &data);
  EXPECT_NE (ret, 0);
}

/**
 * @brief Negative case with an existing file that is not a valid flatbuffer.
 */
TEST (nnstreamerFilterLiteRT, openClose01_n)
{
  int ret;
  void *data = NULL;
  g_autofree gchar *garbage_file = NULL;
  gint fd;

  fd = g_file_open_tmp ("litert_garbage_XXXXXX.tflite", &garbage_file, NULL);
  ASSERT_GE (fd, 0);
  ASSERT_TRUE (g_file_set_contents (
      garbage_file, "This is not a tflite flatbuffer at all.", -1, NULL));
  g_close (fd, NULL);

  const gchar *model_files[] = { garbage_file, NULL };
  const GstTensorFilterFramework *sp = nnstreamer_filter_find ("litert");
  ASSERT_TRUE (sp != nullptr);

  GstTensorFilterProperties prop;
  _SetFilterProp (&prop, "litert", model_files);

  ret = sp->open (&prop, &data);
  EXPECT_NE (ret, 0);

  g_unlink (garbage_file);
}

/**
 * @brief Negative case with no model file given.
 */
TEST (nnstreamerFilterLiteRT, openClose02_n)
{
  int ret;
  void *data = NULL;

  const gchar *model_files[] = { NULL };
  const GstTensorFilterFramework *sp = nnstreamer_filter_find ("litert");
  ASSERT_TRUE (sp != nullptr);

  GstTensorFilterProperties prop;
  _SetFilterProp (&prop, "litert", model_files);

  ret = sp->open (&prop, &data);
  EXPECT_NE (ret, 0);
}

/**
 * @brief Positive case: getModelInfo of the float mobilenet model.
 */
TEST (nnstreamerFilterLiteRT, getModelInfo00)
{
  int ret;
  void *data = NULL;
  g_autofree gchar *model_file = NULL;

  ASSERT_TRUE (_GetModelFilePath (&model_file, 1));

  const gchar *model_files[] = { model_file, NULL };
  const GstTensorFilterFramework *sp = nnstreamer_filter_find ("litert");
  ASSERT_TRUE (sp != nullptr);

  GstTensorFilterProperties prop;
  _SetFilterProp (&prop, "litert", model_files);

  ret = sp->open (&prop, &data);
  ASSERT_EQ (ret, 0);

  GstTensorsInfo in_info, out_info;
  ret = sp->getModelInfo (NULL, &prop, data, GET_IN_OUT_INFO, &in_info, &out_info);
  EXPECT_EQ (ret, 0);

  EXPECT_EQ (in_info.num_tensors, 1U);
  EXPECT_EQ (in_info.info[0].dimension[0], 3U);
  EXPECT_EQ (in_info.info[0].dimension[1], 224U);
  EXPECT_EQ (in_info.info[0].dimension[2], 224U);
  EXPECT_EQ (in_info.info[0].dimension[3], 1U);
  EXPECT_EQ (in_info.info[0].type, _NNS_FLOAT32);

  EXPECT_EQ (out_info.num_tensors, 1U);
  EXPECT_EQ (out_info.info[0].dimension[0], 1001U);
  EXPECT_EQ (out_info.info[0].dimension[1], 1U);
  EXPECT_EQ (out_info.info[0].type, _NNS_FLOAT32);

  sp->close (&prop, &data);

  gst_tensors_info_free (&in_info);
  gst_tensors_info_free (&out_info);
}

/**
 * @brief Positive case: getModelInfo of the quantized mobilenet model.
 */
TEST (nnstreamerFilterLiteRT, getModelInfo01)
{
  int ret;
  void *data = NULL;
  g_autofree gchar *model_file = NULL;

  ASSERT_TRUE (_GetModelFilePath (&model_file, 0));

  const gchar *model_files[] = { model_file, NULL };
  const GstTensorFilterFramework *sp = nnstreamer_filter_find ("litert");
  ASSERT_TRUE (sp != nullptr);

  GstTensorFilterProperties prop;
  _SetFilterProp (&prop, "litert", model_files);

  ret = sp->open (&prop, &data);
  ASSERT_EQ (ret, 0);

  GstTensorsInfo in_info, out_info;
  ret = sp->getModelInfo (NULL, &prop, data, GET_IN_OUT_INFO, &in_info, &out_info);
  EXPECT_EQ (ret, 0);

  EXPECT_EQ (in_info.num_tensors, 1U);
  EXPECT_EQ (in_info.info[0].dimension[0], 3U);
  EXPECT_EQ (in_info.info[0].dimension[1], 224U);
  EXPECT_EQ (in_info.info[0].dimension[2], 224U);
  EXPECT_EQ (in_info.info[0].type, _NNS_UINT8);

  EXPECT_EQ (out_info.num_tensors, 1U);
  EXPECT_EQ (out_info.info[0].dimension[0], 1001U);
  EXPECT_EQ (out_info.info[0].type, _NNS_UINT8);

  sp->close (&prop, &data);

  gst_tensors_info_free (&in_info);
  gst_tensors_info_free (&out_info);
}

/**
 * @brief Negative case: getModelInfo with an unsupported ops.
 */
TEST (nnstreamerFilterLiteRT, getModelInfo02_n)
{
  int ret;
  void *data = NULL;
  g_autofree gchar *model_file = NULL;

  ASSERT_TRUE (_GetModelFilePath (&model_file, 1));

  const gchar *model_files[] = { model_file, NULL };
  const GstTensorFilterFramework *sp = nnstreamer_filter_find ("litert");
  ASSERT_TRUE (sp != nullptr);

  GstTensorFilterProperties prop;
  _SetFilterProp (&prop, "litert", model_files);

  ret = sp->open (&prop, &data);
  ASSERT_EQ (ret, 0);

  GstTensorsInfo in_info, out_info;
  ret = sp->getModelInfo (NULL, &prop, data, SET_INPUT_INFO, &in_info, &out_info);
  EXPECT_NE (ret, 0);

  sp->close (&prop, &data);
}

/**
 * @brief Positive case: direct invoke; output canary must be overwritten.
 */
TEST (nnstreamerFilterLiteRT, invoke00)
{
  int ret;
  void *data = NULL;
  GstTensorMemory input, output;
  g_autofree gchar *model_file = NULL;

  ASSERT_TRUE (_GetModelFilePath (&model_file, 1));

  const gchar *model_files[] = { model_file, NULL };
  const GstTensorFilterFramework *sp = nnstreamer_filter_find ("litert");
  ASSERT_TRUE (sp != nullptr);

  GstTensorFilterProperties prop;
  _SetFilterProp (&prop, "litert", model_files);

  input.size = sizeof (float) * 224 * 224 * 3;
  output.size = sizeof (float) * 1001;
  input.data = g_malloc0 (input.size);
  output.data = g_malloc (output.size);
  memset (output.data, 0xAA, output.size); /* canary */

  ret = sp->open (&prop, &data);
  ASSERT_EQ (ret, 0);

  ret = sp->invoke (NULL, &prop, data, &input, &output);
  EXPECT_EQ (ret, 0);

  /* mobilenet output is a softmax; it cannot remain the 0xAA canary */
  gboolean changed = FALSE;
  for (gsize i = 0; i < output.size; ++i) {
    if (((guint8 *) output.data)[i] != 0xAA) {
      changed = TRUE;
      break;
    }
  }
  EXPECT_TRUE (changed) << "invoke() succeeded but did not write the output buffer.";

  g_free (input.data);
  g_free (output.data);
  sp->close (&prop, &data);
}

/**
 * @brief Positive case: repeated invoke with the same input must be deterministic.
 */
TEST (nnstreamerFilterLiteRT, invokeConsistency)
{
  int ret;
  void *data = NULL;
  GstTensorMemory input, output1, output2;
  g_autofree gchar *model_file = NULL;

  ASSERT_TRUE (_GetModelFilePath (&model_file, 1));

  const gchar *model_files[] = { model_file, NULL };
  const GstTensorFilterFramework *sp = nnstreamer_filter_find ("litert");
  ASSERT_TRUE (sp != nullptr);

  GstTensorFilterProperties prop;
  _SetFilterProp (&prop, "litert", model_files);

  input.size = sizeof (float) * 224 * 224 * 3;
  output1.size = output2.size = sizeof (float) * 1001;
  input.data = g_malloc (input.size);
  output1.data = g_malloc0 (output1.size);
  output2.data = g_malloc0 (output2.size);

  /* a deterministic non-trivial input pattern */
  for (gsize i = 0; i < input.size / sizeof (float); ++i)
    ((float *) input.data)[i] = (float) (i % 255) / 255.0f - 0.5f;

  ret = sp->open (&prop, &data);
  ASSERT_EQ (ret, 0);

  EXPECT_EQ (sp->invoke (NULL, &prop, data, &input, &output1), 0);
  EXPECT_EQ (sp->invoke (NULL, &prop, data, &input, &output2), 0);
  EXPECT_EQ (memcmp (output1.data, output2.data, output1.size), 0)
      << "Two invocations with identical input produced different outputs.";

  g_free (input.data);
  g_free (output1.data);
  g_free (output2.data);
  sp->close (&prop, &data);
}

/**
 * @brief Negative case: invoke with null tensor memories.
 */
TEST (nnstreamerFilterLiteRT, invoke01_n)
{
  int ret;
  void *data = NULL;
  GstTensorMemory input, output;
  g_autofree gchar *model_file = NULL;

  ASSERT_TRUE (_GetModelFilePath (&model_file, 1));

  const gchar *model_files[] = { model_file, NULL };
  const GstTensorFilterFramework *sp = nnstreamer_filter_find ("litert");
  ASSERT_TRUE (sp != nullptr);

  GstTensorFilterProperties prop;
  _SetFilterProp (&prop, "litert", model_files);

  input.size = output.size = sizeof (float);
  input.data = g_malloc0 (input.size);
  output.data = g_malloc0 (output.size);

  ret = sp->open (&prop, &data);
  ASSERT_EQ (ret, 0);

  EXPECT_NE (sp->invoke (NULL, &prop, data, NULL, &output), 0);
  EXPECT_NE (sp->invoke (NULL, &prop, data, &input, NULL), 0);

  g_free (input.data);
  g_free (output.data);
  sp->close (&prop, &data);
}

/**
 * @brief Install a log handler for the default domain, which ml_log* uses.
 * @param[in] func the handler to install for every level
 * @return the handler id to pass to g_log_remove_handler (NULL, id)
 */
static guint
_WatchDefaultLogDomain (GLogFunc func)
{
  /* G_LOG_FLAG_FATAL keeps the handler matching when critical messages are fatal. */
  return g_log_set_handler (NULL,
      (GLogLevelFlags) (G_LOG_LEVEL_MASK | G_LOG_FLAG_FATAL | G_LOG_FLAG_RECURSION),
      func, NULL);
}

/**
 * @brief Log a message on the default domain to prove a handler is live.
 * @param[in] level the level the message under test is logged at
 * @param[in] message a message the handler under test counts
 */
static void
_ProbeDefaultLogDomain (GLogLevelFlags level, const gchar *message)
{
  /* Only the intentional probe may bypass fatal handling of critical messages. */
  GLogLevelFlags fatal_mask = g_log_set_always_fatal ((GLogLevelFlags) G_LOG_FATAL_MASK);

  g_log (NULL, level, "%s", message);
  g_log_set_always_fatal (fatal_mask);
}

static std::atomic<int> _direct_output_count (0);

/**
 * @brief GLib log handler counting outputs the subplugin elected to write directly.
 * @param[in] domain log domain, forwarded to the default handler
 * @param[in] level log level, forwarded to the default handler
 * @param[in] message the log message to inspect
 * @param[in] user_data unused, forwarded to the default handler
 */
static void
_countDirectOutputs (const gchar *domain, GLogLevelFlags level,
    const gchar *message, gpointer user_data)
{
  if (message != NULL && g_strstr_len (message, -1, "will be written directly") != NULL)
    ++_direct_output_count;

  g_log_default_handler (domain, level, message, user_data);
}

/**
 * @brief Positive case: a large output must actually elect the direct path.
 *
 * The other cases here only prove both paths return the same bytes, which they
 * would keep doing if the direct path stopped being chosen at all. The gate now
 * turns on an answer LiteRT gives at runtime, so an SDK that stopped reporting
 * host memory for the CPU path would silently disable the optimisation with
 * every one of them still green. This reads the decision the subplugin logs
 * and fails if a qualifying tensor no longer elects the wrap.
 */
TEST (nnstreamerFilterLiteRT, zeroCopyDirectPathElected)
{
  void *data = NULL;
  g_autofree gchar *model_file = NULL;

  ASSERT_TRUE (_GetModelFilePath (&model_file, 3));

  const gchar *model_files[] = { model_file, NULL };
  const GstTensorFilterFramework *sp = nnstreamer_filter_find ("litert");
  ASSERT_TRUE (sp != nullptr);

  GstTensorFilterProperties prop;
  _SetFilterProp (&prop, "litert", model_files);

  /** G_MESSAGES_DEBUG is deliberately not touched. Level filtering happens
   *  inside g_log_default_handler, so a handler installed in front of it sees
   *  g_debug output either way - verified on glib 2.72 - and setting the
   *  variable would only discard whatever the caller had exported. */
  _direct_output_count = 0;
  guint handler = _WatchDefaultLogDomain (_countDirectOutputs);

  const int ret = sp->open (&prop, &data);

  g_log_remove_handler (NULL, handler);

  ASSERT_EQ (ret, 0);
  EXPECT_GT (_direct_output_count.load (), 0)
      << "No output elected the direct path for a model whose output clears "
         "the size gate; the zero-copy path is no longer reachable.";

  sp->close (&prop, &data);
}

/**
 * @brief Positive case: invoke with a 64-byte aligned output buffer that is
 * at/above the zero-copy size gate (deeplabv3 output is 5548116 B, well over
 * the 256 KiB threshold) takes the zero-copy wrap path; the result must
 * still be correct.
 */
TEST (nnstreamerFilterLiteRT, zeroCopyAlignedOutput)
{
  int ret;
  void *data = NULL;
  GstTensorMemory input, output;
  g_autofree gchar *model_file = NULL;

  ASSERT_TRUE (_GetModelFilePath (&model_file, 3));

  const gchar *model_files[] = { model_file, NULL };
  const GstTensorFilterFramework *sp = nnstreamer_filter_find ("litert");
  ASSERT_TRUE (sp != nullptr);

  GstTensorFilterProperties prop;
  _SetFilterProp (&prop, "litert", model_files);

  input.size = 792588;
  output.size = 5548116;
  input.data = g_malloc0 (input.size);
  ASSERT_EQ (posix_memalign (&output.data, 64, output.size), 0);
  memset (output.data, 0xAA, output.size); /* canary */

  ret = sp->open (&prop, &data);
  ASSERT_EQ (ret, 0);

  ret = sp->invoke (NULL, &prop, data, &input, &output);
  EXPECT_EQ (ret, 0);

  gboolean changed = FALSE;
  for (gsize i = 0; i < output.size; ++i) {
    if (((guint8 *) output.data)[i] != 0xAA) {
      changed = TRUE;
      break;
    }
  }
  EXPECT_TRUE (changed) << "invoke() succeeded but did not write the output buffer.";

  g_free (input.data);
  free (output.data);
  sp->close (&prop, &data);
}

/**
 * @brief Positive case: invoke with a deliberately misaligned output buffer
 * takes the memcpy fallback path even though the output is above the
 * zero-copy size gate; the result must still be correct.
 */
TEST (nnstreamerFilterLiteRT, zeroCopyUnalignedOutput)
{
  int ret;
  void *data = NULL;
  void *base = NULL;
  GstTensorMemory input, output;
  g_autofree gchar *model_file = NULL;

  ASSERT_TRUE (_GetModelFilePath (&model_file, 3));

  const gchar *model_files[] = { model_file, NULL };
  const GstTensorFilterFramework *sp = nnstreamer_filter_find ("litert");
  ASSERT_TRUE (sp != nullptr);

  GstTensorFilterProperties prop;
  _SetFilterProp (&prop, "litert", model_files);

  input.size = 792588;
  output.size = 5548116;
  input.data = g_malloc0 (input.size);
  /* 64-byte aligned block, offset by 8 B so output.data itself is not */
  ASSERT_EQ (posix_memalign (&base, 64, output.size + 64), 0);
  output.data = (guint8 *) base + 8;
  memset (output.data, 0xAA, output.size); /* canary */

  ret = sp->open (&prop, &data);
  ASSERT_EQ (ret, 0);

  ret = sp->invoke (NULL, &prop, data, &input, &output);
  EXPECT_EQ (ret, 0);

  gboolean changed = FALSE;
  for (gsize i = 0; i < output.size; ++i) {
    if (((guint8 *) output.data)[i] != 0xAA) {
      changed = TRUE;
      break;
    }
  }
  EXPECT_TRUE (changed) << "invoke() succeeded but did not write the output buffer.";

  g_free (input.data);
  free (base);
  sp->close (&prop, &data);
}

/**
 * @brief Positive case: the zero-copy path and the memcpy fallback path must
 * produce byte-identical output for the same input. This is the key safety
 * property of routing some invocations directly into caller memory.
 */
TEST (nnstreamerFilterLiteRT, zeroCopyPathEquivalence)
{
  int ret;
  void *data = NULL;
  void *unaligned_base = NULL;
  GstTensorMemory input, aligned_output, unaligned_output;
  g_autofree gchar *model_file = NULL;

  ASSERT_TRUE (_GetModelFilePath (&model_file, 3));

  const gchar *model_files[] = { model_file, NULL };
  const GstTensorFilterFramework *sp = nnstreamer_filter_find ("litert");
  ASSERT_TRUE (sp != nullptr);

  GstTensorFilterProperties prop;
  _SetFilterProp (&prop, "litert", model_files);

  input.size = 792588;
  aligned_output.size = unaligned_output.size = 5548116;
  input.data = g_malloc0 (input.size);

  ASSERT_EQ (posix_memalign (&aligned_output.data, 64, aligned_output.size), 0);
  ASSERT_EQ (posix_memalign (&unaligned_base, 64, unaligned_output.size + 64), 0);
  unaligned_output.data = (guint8 *) unaligned_base + 8;

  ret = sp->open (&prop, &data);
  ASSERT_EQ (ret, 0);

  EXPECT_EQ (sp->invoke (NULL, &prop, data, &input, &aligned_output), 0);
  EXPECT_EQ (sp->invoke (NULL, &prop, data, &input, &unaligned_output), 0);
  EXPECT_EQ (memcmp (aligned_output.data, unaligned_output.data, aligned_output.size), 0)
      << "The zero-copy path and the memcpy fallback path produced different output.";

  g_free (input.data);
  free (aligned_output.data);
  free (unaligned_base);
  sp->close (&prop, &data);
}

/**
 * @brief Positive case: repeated invoke through the zero-copy path must not
 * leak or corrupt state; every run must succeed and match the first result.
 *
 * Three rounds, not more. The model has to sit above the size gate to reach
 * the wrapped path at all, so it has to be deeplabv3, and each of its invokes
 * costs about 42 s under the CI memcheck run. Three still gives two
 * comparisons against the first result, which is what catches a wrapper going
 * stale; a leak needs a sanitizer rather than more rounds.
 */
TEST (nnstreamerFilterLiteRT, zeroCopyRepeatedInvoke)
{
  const guint iterations = 3U;
  int ret;
  void *data = NULL;
  GstTensorMemory input, output;
  g_autofree gchar *model_file = NULL;
  g_autofree gchar *first_result = NULL;

  ASSERT_TRUE (_GetModelFilePath (&model_file, 3));

  const gchar *model_files[] = { model_file, NULL };
  const GstTensorFilterFramework *sp = nnstreamer_filter_find ("litert");
  ASSERT_TRUE (sp != nullptr);

  GstTensorFilterProperties prop;
  _SetFilterProp (&prop, "litert", model_files);

  input.size = 792588;
  output.size = 5548116;
  input.data = g_malloc0 (input.size);
  ASSERT_EQ (posix_memalign (&output.data, 64, output.size), 0);
  first_result = (gchar *) g_malloc (output.size);

  ret = sp->open (&prop, &data);
  ASSERT_EQ (ret, 0);

  for (guint i = 0; i < iterations; ++i) {
    /** Re-poison every round. Comparing one round against the next only shows
     *  they agree, which an untouched buffer also does; the canary is what
     *  says the run actually wrote through the wrapper each time. */
    memset (output.data, 0xAA, output.size);

    ret = sp->invoke (NULL, &prop, data, &input, &output);
    EXPECT_EQ (ret, 0) << "invoke() failed on iteration " << i;
    if (ret != 0)
      break;

    gboolean changed = FALSE;
    for (gsize b = 0; b < output.size; ++b) {
      if (((guint8 *) output.data)[b] != 0xAA) {
        changed = TRUE;
        break;
      }
    }
    EXPECT_TRUE (changed) << "Iteration " << i << " left the output buffer untouched.";

    if (i == 0) {
      memcpy (first_result, output.data, output.size);
    } else {
      EXPECT_EQ (memcmp (first_result, output.data, output.size), 0)
          << "Output diverged on iteration " << i;
    }
  }

  g_free (input.data);
  free (output.data);
  sp->close (&prop, &data);
}

/**
 * @brief Positive case: two invokes that each wrap a different aligned output.
 *
 * Kept small enough for the CI memcheck sweep, which leaves out every other
 * repeated deeplabv3 invoke: a wrapper never destroyed is reported there as a
 * leak with the subplugin's invoke on its allocation stack. The second run
 * writes to a fresh buffer while the first stays poisoned, so a wrapper of
 * the first invoke reused by the second fails here even without memcheck.
 * One destroyed late, at the next invoke or at close, passes both.
 */
TEST (nnstreamerFilterLiteRT, zeroCopyWrapTwice)
{
  void *data = NULL;
  GstTensorMemory input, output[2];
  g_autofree gchar *model_file = NULL;
  g_autofree gchar *first_result = NULL;

  ASSERT_TRUE (_GetModelFilePath (&model_file, 3));

  const gchar *model_files[] = { model_file, NULL };
  const GstTensorFilterFramework *sp = nnstreamer_filter_find ("litert");
  ASSERT_TRUE (sp != nullptr);

  GstTensorFilterProperties prop;
  _SetFilterProp (&prop, "litert", model_files);

  input.size = 792588;
  input.data = g_malloc0 (input.size);
  for (guint i = 0; i < 2U; ++i) {
    output[i].size = 5548116;
    ASSERT_EQ (posix_memalign (&output[i].data, 64, output[i].size), 0);
  }
  first_result = (gchar *) g_malloc (output[0].size);

  ASSERT_EQ (sp->open (&prop, &data), 0);

  for (guint i = 0; i < 2U; ++i) {
    /** Poison both, so the second round also shows the first buffer untouched. */
    memset (output[0].data, 0xAA, output[0].size);
    memset (output[1].data, 0xAA, output[1].size);

    EXPECT_EQ (sp->invoke (NULL, &prop, data, &input, &output[i]), 0)
        << "invoke() failed on round " << i;

    for (guint j = 0; j <= i; ++j) {
      const guint8 *out = (const guint8 *) output[j].data;
      gboolean changed = FALSE;

      for (gsize b = 0; b < output[j].size; ++b) {
        if (out[b] != 0xAA) {
          changed = TRUE;
          break;
        }
      }

      if (j == i)
        EXPECT_TRUE (changed) << "Round " << i << " left its output untouched.";
      else
        EXPECT_FALSE (changed)
            << "Round " << i << " wrote to the output of round " << j << ".";
    }

    if (i == 0)
      memcpy (first_result, output[0].data, output[0].size);
  }

  EXPECT_EQ (memcmp (first_result, output[1].data, output[1].size), 0)
      << "The same input gave different outputs in two wrapped buffers.";

  sp->close (&prop, &data);
  g_free (input.data);
  free (output[0].data);
  free (output[1].data);
}

/**
 * @brief Negative case: an output one byte off the model size is refused
 * before anything is wrapped or written, whichever side it is off and
 * whether or not its alignment would have let it be wrapped.
 */
TEST (nnstreamerFilterLiteRT, zeroCopyWrapSizeMismatch_n)
{
  const gsize model_size = 5548116;
  const gsize block_size = model_size + 64;
  void *data = NULL;
  void *base = NULL;
  GstTensorMemory input, output;
  g_autofree gchar *model_file = NULL;

  ASSERT_TRUE (_GetModelFilePath (&model_file, 3));

  const gchar *model_files[] = { model_file, NULL };
  const GstTensorFilterFramework *sp = nnstreamer_filter_find ("litert");
  ASSERT_TRUE (sp != nullptr);

  GstTensorFilterProperties prop;
  _SetFilterProp (&prop, "litert", model_files);

  input.size = 792588;
  input.data = g_malloc0 (input.size);
  ASSERT_EQ (posix_memalign (&base, 64, block_size), 0);
  memset (base, 0xAA, block_size);

  ASSERT_EQ (sp->open (&prop, &data), 0);

  /** Offset 0 is aligned and would be wrapped; offset 8 would be copied. */
  for (const gsize offset : { (gsize) 0, (gsize) 8 }) {
    output.data = (guint8 *) base + offset;

    for (const gsize size : { model_size - 1, model_size + 1 }) {
      output.size = size;
      EXPECT_NE (sp->invoke (NULL, &prop, data, &input, &output), 0)
          << "An output of " << size << " B at offset " << offset
          << " was accepted for a " << model_size << " B tensor.";
    }
  }

  for (gsize b = 0; b < block_size; ++b) {
    if (((guint8 *) base)[b] != 0xAA) {
      ADD_FAILURE () << "A refused invoke wrote to the output at byte " << b << ".";
      break;
    }
  }

  sp->close (&prop, &data);
  g_free (input.data);
  free (base);
}

/**
 * @brief Positive case: an aligned output below the size gate stays correct.
 *
 * The mobilenet output is 4004 B, under litert_wrap_min_bytes, so the gate
 * sends it through the copy even though its alignment would otherwise qualify
 * it. What is pinned here is that the gate does not break such a tensor.
 *
 * It does not pin the gate itself, and no test does: which branch runs is a
 * performance decision that produces identical bytes either way, so removing
 * the size floor leaves this whole suite green. Guarding that would mean
 * making the choice observable from outside the subplugin, which is not worth
 * a constant this well commented. Anyone changing litert_wrap_min_bytes needs
 * to re-measure rather than trust CI.
 */
TEST (nnstreamerFilterLiteRT, zeroCopyBelowThreshold)
{
  int ret;
  void *data = NULL;
  GstTensorMemory input, output;
  g_autofree gchar *model_file = NULL;

  ASSERT_TRUE (_GetModelFilePath (&model_file, 1));

  const gchar *model_files[] = { model_file, NULL };
  const GstTensorFilterFramework *sp = nnstreamer_filter_find ("litert");
  ASSERT_TRUE (sp != nullptr);

  GstTensorFilterProperties prop;
  _SetFilterProp (&prop, "litert", model_files);

  input.size = sizeof (float) * 224 * 224 * 3;
  output.size = sizeof (float) * 1001;
  input.data = g_malloc0 (input.size);
  ASSERT_EQ (posix_memalign (&output.data, 64, output.size), 0);
  memset (output.data, 0xAA, output.size); /* canary */

  ret = sp->open (&prop, &data);
  ASSERT_EQ (ret, 0);

  ret = sp->invoke (NULL, &prop, data, &input, &output);
  EXPECT_EQ (ret, 0);

  gboolean changed = FALSE;
  for (gsize i = 0; i < output.size; ++i) {
    if (((guint8 *) output.data)[i] != 0xAA) {
      changed = TRUE;
      break;
    }
  }
  EXPECT_TRUE (changed) << "invoke() succeeded but did not write the output buffer.";

  g_free (input.data);
  free (output.data);
  sp->close (&prop, &data);
}

/**
 * @brief Positive case: a model with many small output tensors, each
 * individually 64-byte aligned. Every output tensor here (4 B) is far below
 * the zero-copy size gate, so this exercises the memcpy fallback path across
 * many simultaneous outputs rather than the zero-copy wrap path.
 */
TEST (nnstreamerFilterLiteRT, zeroCopyManyOutputsAligned)
{
  const guint num_tensors = 32U;
  int ret;
  void *data = NULL;
  GstTensorMemory input[32], output[32];
  void *output_base[32] = { NULL };
  g_autofree gchar *model_file = NULL;

  ASSERT_TRUE (_GetModelFilePath (&model_file, 2));

  const gchar *model_files[] = { model_file, NULL };
  const GstTensorFilterFramework *sp = nnstreamer_filter_find ("litert");
  ASSERT_TRUE (sp != nullptr);

  GstTensorFilterProperties prop;
  _SetFilterProp (&prop, "litert", model_files);

  for (guint i = 0; i < num_tensors; ++i) {
    input[i].size = sizeof (float);
    input[i].data = g_malloc0 (sizeof (float));
    ((float *) input[i].data)[0] = 16.0f;

    output[i].size = sizeof (float);
    ASSERT_EQ (posix_memalign (&output_base[i], 64, output[i].size), 0);
    output[i].data = output_base[i];
  }

  ret = sp->open (&prop, &data);
  ASSERT_EQ (ret, 0);

  ret = sp->invoke (NULL, &prop, data, input, output);
  EXPECT_EQ (ret, 0);

  for (guint i = 0; i < num_tensors; ++i)
    EXPECT_FLOAT_EQ (((float *) output[i].data)[0], 17.0f);

  for (guint i = 0; i < num_tensors; ++i) {
    g_free (input[i].data);
    free (output_base[i]);
  }
  sp->close (&prop, &data);
}

static std::atomic<int> _input_line_count (0);
static std::atomic<int> _direct_input_count (0);

/**
 * @brief GLib log handler counting the input wrap decisions the subplugin logs.
 * @param[in] domain log domain, forwarded to the default handler
 * @param[in] level log level, forwarded to the default handler
 * @param[in] message the log message to inspect
 * @param[in] user_data unused, forwarded to the default handler
 */
static void
_countDirectInputs (const gchar *domain, GLogLevelFlags level,
    const gchar *message, gpointer user_data)
{
  if (message != NULL && g_strstr_len (message, -1, "litert input ") != NULL
      && g_strstr_len (message, -1, " will be ") != NULL) {
    ++_input_line_count;
    if (g_strstr_len (message, -1, "will be read directly") != NULL)
      ++_direct_input_count;
  }

  g_log_default_handler (domain, level, message, user_data);
}

/**
 * @brief Open a model and count how many of its inputs elect the direct path.
 * @param[in] option the model, as _GetModelFilePath takes it
 * @param[out] lines the number of input decisions logged
 * @param[out] direct the number of those that elected the direct path
 * @param[in] custom the custom property string, or NULL
 */
static void
_CountInputWrapElection (int option, int *lines, int *direct, const gchar *custom = NULL)
{
  void *data = NULL;
  g_autofree gchar *model_file = NULL;
  GstTensorFilterProperties prop;

  *lines = *direct = -1;
  ASSERT_TRUE (_GetModelFilePath (&model_file, option));

  const gchar *model_files[] = { model_file, NULL };
  const GstTensorFilterFramework *sp = nnstreamer_filter_find ("litert");
  ASSERT_TRUE (sp != nullptr);
  _SetFilterProp (&prop, "litert", model_files, custom);

  _input_line_count = 0;
  _direct_input_count = 0;
  guint handler = _WatchDefaultLogDomain (_countDirectInputs);

  const int ret = sp->open (&prop, &data);

  g_log_remove_handler (NULL, handler);
  ASSERT_EQ (ret, 0);

  *lines = _input_line_count.load ();
  *direct = _direct_input_count.load ();
  sp->close (&prop, &data);
}

/**
 * @brief Positive case: with ZeroCopyInput:true, an input above the size gate
 * elects the direct path, one below it does not.
 *
 * The float mobilenet input is 602112 B and the quantized one 150528 B, on
 * either side of the 256 KiB gate. Both paths return the same bytes, so the
 * logged decision is the only place the choice shows.
 */
TEST (nnstreamerFilterLiteRT, zeroCopyInputDirectPathElected)
{
  int lines, direct;

  _input_line_count = 0;
  guint handler = _WatchDefaultLogDomain (_countDirectInputs);
  _ProbeDefaultLogDomain (G_LOG_LEVEL_DEBUG,
      "[probe] litert input will be counted: handler self-check");
  g_log_remove_handler (NULL, handler);
  ASSERT_EQ (_input_line_count.load (), 1)
      << "The handler did not see a probe, so the counts below prove nothing.";

  _CountInputWrapElection (1, &lines, &direct, "ZeroCopyInput:true");
  EXPECT_EQ (lines, 1);
  EXPECT_EQ (direct, 1) << "The 602112 B float input did not elect the direct path; "
                           "the input zero-copy path is no longer reachable.";

  _CountInputWrapElection (0, &lines, &direct, "ZeroCopyInput:true");
  EXPECT_EQ (lines, 1);
  EXPECT_EQ (direct, 0) << "The 150528 B quantized input elected the direct path "
                           "although it is below the size gate.";
}

/**
 * @brief Positive case: an input is wrapped only when the CPU alone is asked for.
 *
 * What makes wrapping a read-only input safe is the read lock of LiteRT's CPU
 * path; an accelerator that accepts host memory registers the buffer its own
 * way. Asking for gpu+cpu or npu+cpu still opens where neither accelerator
 * exists, falling back to the CPU, and must keep the copy all the same. Each
 * case asks for the wrap with ZeroCopyInput:true.
 */
TEST (nnstreamerFilterLiteRT, zeroCopyInputCpuOnly)
{
  int lines, direct;

  _CountInputWrapElection (1, &lines, &direct, "Accelerators:cpu,ZeroCopyInput:true");
  EXPECT_EQ (lines, 1);
  EXPECT_EQ (direct, 1) << "An explicit Accelerators:cpu did not elect the direct path.";

  for (const gchar *custom : { "Accelerators:gpu+cpu,ZeroCopyInput:true",
           "Accelerators:npu+cpu,ZeroCopyInput:true" }) {
    _CountInputWrapElection (1, &lines, &direct, custom);
    EXPECT_EQ (lines, 1) << custom << " did not open or log its input decision.";
    EXPECT_EQ (direct, 0) << custom << " elected the direct path for an input.";
  }
}

/**
 * @brief Positive case: an input that could be wrapped is copied unless
 * ZeroCopyInput is true, in any letter case: by default, with the CPU named
 * explicitly, and with ZeroCopyInput:false.
 */
TEST (nnstreamerFilterLiteRT, zeroCopyInputPropertyOptIn)
{
  int lines, direct;

  for (const gchar *custom :
      { (const gchar *) NULL, "Accelerators:cpu", "ZeroCopyInput:false" }) {
    _CountInputWrapElection (1, &lines, &direct, custom);
    EXPECT_EQ (lines, 1) << (custom ? custom : "(none)");
    EXPECT_EQ (direct, 0) << (custom ? custom : "(none)")
                          << " elected the direct path without ZeroCopyInput:true.";
  }

  _CountInputWrapElection (1, &lines, &direct, "Accelerators:cpu,ZeroCopyInput:TRUE");
  EXPECT_EQ (lines, 1);
  EXPECT_EQ (direct, 1) << "ZeroCopyInput:TRUE did not elect the direct path.";
}

/**
 * @brief Positive case: invoke wraps exactly what open elected, no more.
 *
 * The election tests above read the decision logged at open; this one counts
 * the tensor buffers invoke actually builds around the caller's memory, so an
 * invoke that stopped consulting the election would show. uint8_conv_chain
 * has a wrap-eligible input and first output, and a 102400 B second output
 * below the size gate. All three are aligned and end well before a page end,
 * except the first two in the misaligned case. The input is wrapped only with
 * ZeroCopyInput:true and the CPU alone; the default, ZeroCopyInput:false and
 * an accelerator besides the CPU leave it unwrapped. The second output is
 * never wrapped. The first output is checked only where its outcome
 * does not depend on the machine.
 */
TEST (nnstreamerFilterLiteRT, zeroCopyWrapAtInvoke)
{
#ifndef NNSTREAMER_TEST_LITERT_WRAP_OBSERVER
  GTEST_SKIP () << "Counting wraps needs symbol interposition (Linux only).";
#else
  const gsize page = (gsize) sysconf (_SC_PAGESIZE);
  const gsize in_size = 320 * 320 * 3;
  const gsize out_size[2] = { 320 * 320 * 4, 320 * 320 };
  const struct {
    const gchar *custom;
    gsize offset;
    int input_wraps;
    int output_wraps; /* -1: not checked */
  } cases[] = {
    { "ZeroCopyInput:true", 64, 1, 1 },
    { NULL, 64, 0, 1 },
    { "ZeroCopyInput:false", 64, 0, 1 },
    { "Accelerators:gpu+cpu,ZeroCopyInput:true", 64, 0, -1 },
    { "ZeroCopyInput:true", 72, 0, 0 },
  };
  void *in_base = NULL, *out_base = NULL, *out1_base = NULL;
  g_autofree gchar *model_file = NULL;

  ASSERT_TRUE (_GetModelFilePath (&model_file, 5));

  const gchar *model_files[] = { model_file, NULL };
  const GstTensorFilterFramework *sp = nnstreamer_filter_find ("litert");
  ASSERT_TRUE (sp != nullptr);

  const bool allocated = posix_memalign (&in_base, page, in_size + 128) == 0
                         && posix_memalign (&out_base, page, out_size[0] + 128) == 0
                         && posix_memalign (&out1_base, page, out_size[1] + 128) == 0;
  EXPECT_TRUE (allocated);

  for (const auto &c : cases) {
    void *data = NULL;
    GstTensorFilterProperties prop;
    GstTensorMemory input, output[2];

    if (!allocated)
      break;

    _SetFilterProp (&prop, "litert", model_files, c.custom);
    EXPECT_EQ (sp->open (&prop, &data), 0) << (c.custom ? c.custom : "(none)");
    if (data == NULL)
      continue;

    input.data = (guint8 *) in_base + c.offset;
    input.size = in_size;
    output[0].data = (guint8 *) out_base + c.offset;
    output[0].size = out_size[0];
    output[1].data = (guint8 *) out1_base + 64;
    output[1].size = out_size[1];
    memset (input.data, 7, in_size);

    _wrap_watched[0] = input.data;
    _wrap_watched[1] = output[0].data;
    _wrap_watched[2] = output[1].data;
    _wrap_seen[0] = _wrap_seen[1] = _wrap_seen[2] = 0;
    EXPECT_EQ (sp->invoke (NULL, &prop, data, &input, output), 0);
    _wrap_watched[0] = _wrap_watched[1] = _wrap_watched[2] = NULL;

    EXPECT_EQ (_wrap_seen[0], c.input_wraps)
        << "input, " << (c.custom ? c.custom : "(none)") << ", offset " << c.offset;
    if (c.output_wraps >= 0) {
      EXPECT_EQ (_wrap_seen[1], c.output_wraps)
          << "first output, " << (c.custom ? c.custom : "(none)") << ", offset "
          << c.offset;
    }
    EXPECT_EQ (_wrap_seen[2], 0) << "the second output is below the size gate";

    sp->close (&prop, &data);
  }

  free (in_base);
  free (out_base);
  free (out1_base);
#endif
}

/**
 * @brief Fill a float input with a deterministic pattern.
 * @param[out] data the input to fill
 * @param[in] count the number of floats
 * @param[in] stride the step that tells one pattern from another
 */
static void
_FillInputPattern (float *data, gsize count, guint stride)
{
  for (gsize i = 0; i < count; ++i)
    data[i] = (float) ((i * stride) % 251) / 251.0f - 0.5f;
}

/**
 * @brief Positive case: a wrapped input gives the same result as a copied one.
 *
 * Four invokes of the float mobilenet. Input B goes first, misaligned, so it
 * is copied and stays in the managed input buffer. Input A follows aligned,
 * which wraps it; a run that took the managed buffer instead would answer for
 * B. Then C, B's values in other aligned memory, is wrapped right after A, as
 * a pipeline cycling through a buffer pool does; a run that kept A's
 * registration would answer for A. Last, A is copied from a misaligned buffer
 * for the reference result.
 *
 * The aligned A lives in pages made read-only, so it also pins what the wrap
 * relies on: tensor_filter maps inputs GST_MAP_READ and may share them with
 * another branch, so a run must never write to one. If a LiteRT update starts
 * writing to its inputs, this case crashes. A starts 64 B into its mapping,
 * so it does not end on a page boundary and the tail check lets it be wrapped.
 */
TEST (nnstreamerFilterLiteRT, zeroCopyInputPathEquivalence)
{
  const gsize in_size = sizeof (float) * 224 * 224 * 3;
  const gsize out_size = sizeof (float) * 1001;
  const gsize page = (gsize) sysconf (_SC_PAGESIZE);
  const gsize ro_size = (in_size + 64 + page - 1) / page * page;
  void *data = NULL;
  void *misaligned_base = NULL;
  g_autofree gchar *model_file = NULL;
  g_autofree float *out_a_wrap = (float *) g_malloc0 (out_size);
  g_autofree float *out_a_copy = (float *) g_malloc0 (out_size);
  g_autofree float *out_b = (float *) g_malloc0 (out_size);
  g_autofree float *out_c = (float *) g_malloc0 (out_size);
  void *c_base = NULL;
  GstTensorMemory input, output;

  ASSERT_TRUE (_GetModelFilePath (&model_file, 1));

  const gchar *model_files[] = { model_file, NULL };
  const GstTensorFilterFramework *sp = nnstreamer_filter_find ("litert");
  ASSERT_TRUE (sp != nullptr);

  GstTensorFilterProperties prop;
  _SetFilterProp (&prop, "litert", model_files, "ZeroCopyInput:true");
  ASSERT_EQ (sp->open (&prop, &data), 0);

  void *ro = mmap (
      NULL, ro_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE (ro, MAP_FAILED);
  float *ro_input = (float *) ((guint8 *) ro + 64);
  _FillInputPattern (ro_input, in_size / sizeof (float), 1U);
  ASSERT_EQ (mprotect (ro, ro_size, PROT_READ), 0);

  /* offset by 8 B from a 64 B boundary, so the copy path is taken */
  ASSERT_EQ (posix_memalign (&misaligned_base, 64, in_size + 64), 0);
  float *misaligned = (float *) ((guint8 *) misaligned_base + 8);
  ASSERT_EQ (posix_memalign (&c_base, page, in_size + 128), 0);
  float *c_input = (float *) ((guint8 *) c_base + 64);
  _FillInputPattern (c_input, in_size / sizeof (float), 7U);

  input.size = in_size;
  output.size = out_size;

  _FillInputPattern (misaligned, in_size / sizeof (float), 7U);
  input.data = misaligned;
  output.data = out_b;
  EXPECT_EQ (sp->invoke (NULL, &prop, data, &input, &output), 0);

  input.data = ro_input;
  output.data = out_a_wrap;
  EXPECT_EQ (sp->invoke (NULL, &prop, data, &input, &output), 0);

  input.data = c_input;
  output.data = out_c;
  EXPECT_EQ (sp->invoke (NULL, &prop, data, &input, &output), 0);

  _FillInputPattern (misaligned, in_size / sizeof (float), 1U);
  input.data = misaligned;
  output.data = out_a_copy;
  EXPECT_EQ (sp->invoke (NULL, &prop, data, &input, &output), 0);

  EXPECT_EQ (memcmp (out_a_wrap, out_a_copy, out_size), 0)
      << "A wrapped input and the same input copied gave different outputs.";
  EXPECT_NE (memcmp (out_a_wrap, out_b, out_size), 0)
      << "The wrapped input gave the previous copied input's result; the run "
         "read the managed buffer instead of the caller's memory.";
  EXPECT_EQ (memcmp (out_c, out_b, out_size), 0)
      << "A second wrapped input did not give the result its values give when "
         "copied; the run may have kept the first wrapped input.";

  sp->close (&prop, &data);
  free (misaligned_base);
  free (c_base);
  munmap (ro, ro_size);
}

/**
 * @brief Negative case: an input one byte off the model size is refused
 * before the run, whichever side it is off and whether or not its alignment
 * would have let it be wrapped.
 */
TEST (nnstreamerFilterLiteRT, zeroCopyInputWrapSizeMismatch_n)
{
  const gsize model_size = sizeof (float) * 224 * 224 * 3;
  const gsize out_size = sizeof (float) * 1001;
  void *data = NULL;
  void *base = NULL;
  GstTensorMemory input, output;
  g_autofree gchar *model_file = NULL;

  ASSERT_TRUE (_GetModelFilePath (&model_file, 1));

  const gchar *model_files[] = { model_file, NULL };
  const GstTensorFilterFramework *sp = nnstreamer_filter_find ("litert");
  ASSERT_TRUE (sp != nullptr);

  GstTensorFilterProperties prop;
  _SetFilterProp (&prop, "litert", model_files, "ZeroCopyInput:true");

  ASSERT_EQ (posix_memalign (&base, 64, model_size + 64), 0);
  memset (base, 0, model_size + 64);
  output.size = out_size;
  output.data = g_malloc (out_size);
  memset (output.data, 0xAA, out_size);

  ASSERT_EQ (sp->open (&prop, &data), 0);

  /** Offset 0 is aligned and would be wrapped; offset 8 would be copied. */
  for (const gsize offset : { (gsize) 0, (gsize) 8 }) {
    input.data = (guint8 *) base + offset;

    for (const gsize size : { model_size - 1, model_size + 1 }) {
      input.size = size;
      EXPECT_NE (sp->invoke (NULL, &prop, data, &input, &output), 0)
          << "An input of " << size << " B at offset " << offset
          << " was accepted for a " << model_size << " B tensor.";
    }
  }

  for (gsize b = 0; b < out_size; ++b) {
    if (((guint8 *) output.data)[b] != 0xAA) {
      ADD_FAILURE () << "A refused invoke ran and wrote the output at byte " << b << ".";
      break;
    }
  }

  sp->close (&prop, &data);
  g_free (output.data);
  free (base);
}

/**
 * @brief GLib log handler counting inputs and outputs that elect the direct path.
 * @param[in] domain log domain, forwarded to the default handler
 * @param[in] level log level, forwarded to the default handler
 * @param[in] message the log message to inspect
 * @param[in] user_data unused, forwarded to the default handler
 */
static void
_countDirectBoth (const gchar *domain, GLogLevelFlags level,
    const gchar *message, gpointer user_data)
{
  if (message != NULL && g_strstr_len (message, -1, "will be read directly") != NULL)
    ++_direct_input_count;
  if (message != NULL && g_strstr_len (message, -1, "will be written directly") != NULL)
    ++_direct_output_count;

  g_log_default_handler (domain, level, message, user_data);
}

/**
 * @brief Map memory that ends a given distance before an inaccessible page.
 * @param[in] size the tensor size
 * @param[in] gap the bytes between the tensor's end and the page; size + gap
 * must be a multiple of 64 so the start stays aligned
 * @param[out] map the whole mapping, for munmap
 * @param[out] map_size its size
 * @return the tensor memory, or NULL on failure
 */
static guint8 *
_MapBeforeGuardPage (gsize size, gsize gap, void **map, gsize *map_size)
{
  const gsize page = (gsize) sysconf (_SC_PAGESIZE);
  const gsize pages = (size + gap + page - 1) / page;

  *map_size = (pages + 1) * page;
  *map = mmap (NULL, *map_size, PROT_READ | PROT_WRITE,
      MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (*map == MAP_FAILED) {
    *map = NULL;
    return NULL;
  }

  if (mprotect ((guint8 *) *map + pages * page, page, PROT_NONE) != 0)
    return NULL;

  return (guint8 *) *map + pages * page - gap - size;
}

/**
 * @brief Run a uint8_conv_chain model with its input and first output ending
 * given distances before an unmapped page, and compare the outputs with a
 * reference run from misaligned buffers, which are always copied.
 * @param[in] option the model, as _GetModelFilePath takes it
 * @param[in] in_size the input size
 * @param[in] out_size the sizes of the two outputs; the second conv reads the
 * first one
 * @param[in] gaps the distances to try
 */
static void
_RunBeforeGuardPage (int option, gsize in_size, const gsize out_size[2],
    std::initializer_list<gsize> gaps)
{
  void *data = NULL;
  g_autofree gchar *model_file = NULL;
  /* 8 B past a 64 B boundary: the reference run must take the copy path */
  g_autofree guint8 *ref_in_block = (guint8 *) g_malloc (in_size + 72);
  g_autofree guint8 *ref_out0_block = (guint8 *) g_malloc0 (out_size[0] + 72);
  g_autofree guint8 *ref_out1 = (guint8 *) g_malloc0 (out_size[1]);
  g_autofree guint8 *out1 = (guint8 *) g_malloc0 (out_size[1]);
  guint8 *ref_in = ref_in_block + (72 - (guintptr) ref_in_block % 64);
  guint8 *ref_out0 = ref_out0_block + (72 - (guintptr) ref_out0_block % 64);
  GstTensorMemory input, output[2];

  ASSERT_TRUE (_GetModelFilePath (&model_file, option));

  const gchar *model_files[] = { model_file, NULL };
  const GstTensorFilterFramework *sp = nnstreamer_filter_find ("litert");
  ASSERT_TRUE (sp != nullptr);

  GstTensorFilterProperties prop;
  _SetFilterProp (&prop, "litert", model_files, "ZeroCopyInput:true");

  _direct_input_count = 0;
  _direct_output_count = 0;
  guint handler = _WatchDefaultLogDomain (_countDirectBoth);
  const int ret = sp->open (&prop, &data);
  g_log_remove_handler (NULL, handler);
  ASSERT_EQ (ret, 0);

  EXPECT_EQ (_direct_input_count.load (), 1)
      << "The input no longer elects the wrap; this case would prove nothing.";
  EXPECT_EQ (_direct_output_count.load (), 1)
      << "The first output no longer elects the wrap; this case would prove nothing.";

  for (gsize k = 0; k < in_size; ++k)
    ref_in[k] = (guint8) (k * 7);

  ASSERT_EQ ((guintptr) ref_in % 64, 8U);
  ASSERT_EQ ((guintptr) ref_out0 % 64, 8U);
  input.data = ref_in;
  input.size = in_size;
  output[0].data = ref_out0;
  output[0].size = out_size[0];
  output[1].data = ref_out1;
  output[1].size = out_size[1];
  EXPECT_EQ (sp->invoke (NULL, &prop, data, &input, output), 0);

  for (const gsize gap : gaps) {
    void *in_map = NULL, *out_map = NULL;
    gsize in_map_size = 0, out_map_size = 0;
    guint8 *in = _MapBeforeGuardPage (in_size, gap, &in_map, &in_map_size);
    guint8 *out0 = _MapBeforeGuardPage (out_size[0], gap, &out_map, &out_map_size);

    EXPECT_TRUE (in != NULL && out0 != NULL) << "Cannot map the guarded tensors.";
    if (in != NULL && out0 != NULL) {
      EXPECT_EQ ((guintptr) in % 64, 0U);
      EXPECT_EQ ((guintptr) out0 % 64, 0U);
      memcpy (in, ref_in, in_size);
      memset (out0, 0xAA, out_size[0]);
      memset (out1, 0xAA, out_size[1]);

      input.data = in;
      output[0].data = out0;
      output[1].data = out1;
      EXPECT_EQ (sp->invoke (NULL, &prop, data, &input, output), 0);

      EXPECT_EQ (memcmp (out0, ref_out0, out_size[0]), 0)
          << "The first output differs from the reference, " << gap
          << " B before the page.";
      EXPECT_EQ (memcmp (out1, ref_out1, out_size[1]), 0)
          << "The second output differs from the reference, " << gap
          << " B before the page.";
    }

    if (in_map != NULL)
      munmap (in_map, in_map_size);
    if (out_map != NULL)
      munmap (out_map, out_map_size);
  }

  sp->close (&prop, &data);
}

/**
 * @brief Positive case: aligned tensors ending right before an unmapped page
 * are copied, not wrapped, and the run does not fault; 64 B short of it they
 * are wrapped and the over-read fits.
 *
 * A CPU run may read up to 16 B past the end of a tensor (XNNPACK's
 * XNN_EXTRA_BYTES), which LiteRT's own buffers leave room for and caller
 * memory does not. uint8_conv_chain.tflite does exactly that read on its
 * 307200 B input and on its 409600 B first output, which the second conv
 * consumes; both clear the size gate and elect the wrap. Placed so that their
 * last byte is the last accessible one, wrapping either faults - the input
 * through the input wrap, the output through the output wrap that #4905 added.
 *
 * The second placement, 64 B short of the page, runs the over-reading kernels
 * on wrapped memory. zeroCopyTailExactlyFits takes the 16 B placement that
 * tensors of these sizes cannot.
 */
TEST (nnstreamerFilterLiteRT, zeroCopyTailAtPageEnd)
{
  const gsize out_size[2] = { 320 * 320 * 4, 320 * 320 };

  _RunBeforeGuardPage (5, 320 * 320 * 3, out_size, { 0, 64 });
}

/**
 * @brief Positive case: aligned tensors ending exactly 16 B before an unmapped
 * page, the nearest placement the tail check accepts, are wrapped and the run
 * does not fault.
 *
 * The tensors of uint8_conv_chain_tail16.tflite are 48 B past a multiple of
 * 64 long, so an aligned one can end exactly 16 B before a page, which a
 * multiple of 64 cannot. Its first conv reads past the end of the input
 * (memcheck sees 8 B loads crossing it), and its second conv reads the first
 * output. A LiteRT update that reads further than 16 B past the end faults
 * here instead of in a pipeline.
 */
TEST (nnstreamerFilterLiteRT, zeroCopyTailExactlyFits)
{
  const gsize out_size[2] = { 80 * 1281 * 3, 80 * 1281 };

  _RunBeforeGuardPage (6, 80 * 1281 * 3, out_size, { 16 });
}

/**
 * @brief Positive case: explicit cpu accelerator via custom property.
 */
TEST (nnstreamerFilterLiteRT, customPropAccelCpu)
{
  int ret;
  void *data = NULL;
  g_autofree gchar *model_file = NULL;

  ASSERT_TRUE (_GetModelFilePath (&model_file, 1));

  const gchar *model_files[] = { model_file, NULL };
  const GstTensorFilterFramework *sp = nnstreamer_filter_find ("litert");
  ASSERT_TRUE (sp != nullptr);

  GstTensorFilterProperties prop;
  _SetFilterProp (&prop, "litert", model_files, "Accelerators:cpu");

  ret = sp->open (&prop, &data);
  EXPECT_EQ (ret, 0);
  sp->close (&prop, &data);
}

/**
 * @brief Negative case: unknown accelerator name must be rejected.
 */
TEST (nnstreamerFilterLiteRT, customProp00_n)
{
  int ret;
  void *data = NULL;
  g_autofree gchar *model_file = NULL;

  ASSERT_TRUE (_GetModelFilePath (&model_file, 1));

  const gchar *model_files[] = { model_file, NULL };
  const GstTensorFilterFramework *sp = nnstreamer_filter_find ("litert");
  ASSERT_TRUE (sp != nullptr);

  GstTensorFilterProperties prop;
  _SetFilterProp (&prop, "litert", model_files, "Accelerators:tpu");

  ret = sp->open (&prop, &data);
  EXPECT_NE (ret, 0);
}

/**
 * @brief Negative case: malformed custom property string must be rejected.
 */
TEST (nnstreamerFilterLiteRT, customProp01_n)
{
  int ret;
  void *data = NULL;
  g_autofree gchar *model_file = NULL;

  ASSERT_TRUE (_GetModelFilePath (&model_file, 1));

  const gchar *model_files[] = { model_file, NULL };
  const GstTensorFilterFramework *sp = nnstreamer_filter_find ("litert");
  ASSERT_TRUE (sp != nullptr);

  GstTensorFilterProperties prop;
  _SetFilterProp (&prop, "litert", model_files, "JustAKeyWithoutValue");

  ret = sp->open (&prop, &data);
  EXPECT_NE (ret, 0);
}

/**
 * @brief Negative case: nonexistent signature key must be rejected.
 */
TEST (nnstreamerFilterLiteRT, customProp02_n)
{
  int ret;
  void *data = NULL;
  g_autofree gchar *model_file = NULL;

  ASSERT_TRUE (_GetModelFilePath (&model_file, 1));

  const gchar *model_files[] = { model_file, NULL };
  const GstTensorFilterFramework *sp = nnstreamer_filter_find ("litert");
  ASSERT_TRUE (sp != nullptr);

  GstTensorFilterProperties prop;
  _SetFilterProp (&prop, "litert", model_files, "Signature:no_such_signature_key");

  ret = sp->open (&prop, &data);
  EXPECT_NE (ret, 0);
}

static std::atomic<int> _zero_copy_input_error_count (0);

/**
 * @brief Log handler counting the refusal of a ZeroCopyInput value.
 * @param[in] domain the log domain
 * @param[in] level the log level
 * @param[in] message the formatted message
 * @param[in] user_data unused, forwarded to the default handler
 */
static void
_countZeroCopyInputErrors (const gchar *domain, GLogLevelFlags level,
    const gchar *message, gpointer user_data)
{
  if (message != NULL
      && g_strstr_len (message, -1, "ZeroCopyInput must be true or false") != NULL)
    ++_zero_copy_input_error_count;

  g_log_default_handler (domain, level, message, user_data);
}

/**
 * @brief Negative case: a ZeroCopyInput value other than true or false is
 * refused at open, for that reason.
 */
TEST (nnstreamerFilterLiteRT, customProp03_n)
{
  int ret;
  void *data = NULL;
  g_autofree gchar *model_file = NULL;

  ASSERT_TRUE (_GetModelFilePath (&model_file, 1));

  const gchar *model_files[] = { model_file, NULL };
  const GstTensorFilterFramework *sp = nnstreamer_filter_find ("litert");
  ASSERT_TRUE (sp != nullptr);

  GstTensorFilterProperties prop;
  _SetFilterProp (&prop, "litert", model_files, "ZeroCopyInput:yes");

  _zero_copy_input_error_count = 0;
  guint handler = _WatchDefaultLogDomain (_countZeroCopyInputErrors);
  ret = sp->open (&prop, &data);
  g_log_remove_handler (NULL, handler);

  EXPECT_EQ (ret, -EINVAL);
  EXPECT_GE (_zero_copy_input_error_count.load (), 1)
      << "The open failed, but not because ZeroCopyInput:yes was refused.";
}

/**
 * @brief Negative case to launch gst pipeline: wrong dimension.
 */
TEST (nnstreamerFilterLiteRT, launch00_n)
{
  GstElement *gstpipe;
  GError *err = NULL;
  g_autofree gchar *model_file = NULL;

  ASSERT_TRUE (_GetModelFilePath (&model_file, 1));

  g_autofree gchar *pipeline = g_strdup_printf (
      "videotestsrc num-buffers=10 ! videoconvert ! videoscale ! video/x-raw,format=RGB,width=42,height=42,framerate=0/1 ! tensor_converter ! tensor_filter framework=litert model=\"%s\" ! tensor_sink",
      model_file);

  gstpipe = gst_parse_launch (pipeline, &err);
  ASSERT_TRUE (gstpipe != nullptr);

  EXPECT_NE (setPipelineStateSync (gstpipe, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT), 0);

  gst_object_unref (gstpipe);
}

/**
 * @brief Negative case to launch gst pipeline: wrong data type.
 */
TEST (nnstreamerFilterLiteRT, launch01_n)
{
  GstElement *gstpipe;
  GError *err = NULL;
  g_autofree gchar *model_file = NULL;

  ASSERT_TRUE (_GetModelFilePath (&model_file, 1));

  /* uint8 stream fed into the float32 model */
  g_autofree gchar *pipeline = g_strdup_printf (
      "videotestsrc num-buffers=10 ! videoconvert ! videoscale ! video/x-raw,format=RGB,width=224,height=224,framerate=0/1 ! tensor_converter ! tensor_filter framework=litert model=\"%s\" ! tensor_sink",
      model_file);

  gstpipe = gst_parse_launch (pipeline, &err);
  ASSERT_TRUE (gstpipe != nullptr);

  EXPECT_NE (setPipelineStateSync (gstpipe, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT), 0);

  gst_object_unref (gstpipe);
}

/**
 * @brief Positive case: classification result of the float model.
 */
TEST (nnstreamerFilterLiteRT, floatModelResult)
{
  GstElement *gstpipe;
  GError *err = NULL;
  g_autofree gchar *model_file = NULL;
  g_autofree gchar *input_file = NULL;

  ASSERT_TRUE (_GetModelFilePath (&model_file, 1));
  ASSERT_TRUE (_GetOrangePngFilePath (&input_file));

  g_autofree gchar *pipeline = g_strdup_printf (
      "filesrc location=\"%s\" ! pngdec ! videoconvert ! videoscale ! video/x-raw,format=RGB,width=224,height=224,framerate=0/1 ! tensor_converter ! tensor_transform mode=arithmetic option=typecast:float32,add:-127.5,div:127.5 ! tensor_filter framework=litert model=\"%s\" ! tensor_sink name=sink",
      input_file, model_file);

  gstpipe = gst_parse_launch (pipeline, &err);
  ASSERT_TRUE (gstpipe != nullptr);

  GstElement *sink_handle = gst_bin_get_by_name (GST_BIN (gstpipe), "sink");
  ASSERT_TRUE (sink_handle != nullptr);

  guint8 is_float = 1;
  guint count = 0U;
  g_signal_connect (sink_handle, "new-data", (GCallback) check_output, &is_float);
  g_signal_connect (sink_handle, "new-data", (GCallback) count_output, &count);

  EXPECT_EQ (setPipelineStateSync (gstpipe, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT * 10),
      0);
  EXPECT_TRUE (wait_pipeline_process_buffers (&count, 1U, TEST_TIMEOUT_LIMIT_MS));
  EXPECT_EQ (setPipelineStateSync (gstpipe, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT), 0);

  EXPECT_GE (count, 1U);

  gst_object_unref (sink_handle);
  gst_object_unref (gstpipe);
}

/**
 * @brief Positive case: classification result of the quantized model.
 */
TEST (nnstreamerFilterLiteRT, quantModelResult)
{
  GstElement *gstpipe;
  GError *err = NULL;
  g_autofree gchar *model_file = NULL;
  g_autofree gchar *input_file = NULL;

  ASSERT_TRUE (_GetModelFilePath (&model_file, 0));
  ASSERT_TRUE (_GetOrangePngFilePath (&input_file));

  g_autofree gchar *pipeline = g_strdup_printf (
      "filesrc location=\"%s\" ! pngdec ! videoconvert ! videoscale ! video/x-raw,format=RGB,width=224,height=224,framerate=0/1 ! tensor_converter ! tensor_filter framework=litert model=\"%s\" ! tensor_sink name=sink",
      input_file, model_file);

  gstpipe = gst_parse_launch (pipeline, &err);
  ASSERT_TRUE (gstpipe != nullptr);

  GstElement *sink_handle = gst_bin_get_by_name (GST_BIN (gstpipe), "sink");
  ASSERT_TRUE (sink_handle != nullptr);

  guint8 is_float = 0;
  guint count = 0U;
  g_signal_connect (sink_handle, "new-data", (GCallback) check_output, &is_float);
  g_signal_connect (sink_handle, "new-data", (GCallback) count_output, &count);

  EXPECT_EQ (setPipelineStateSync (gstpipe, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT * 10),
      0);
  EXPECT_TRUE (wait_pipeline_process_buffers (&count, 1U, TEST_TIMEOUT_LIMIT_MS));
  EXPECT_EQ (setPipelineStateSync (gstpipe, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT), 0);

  EXPECT_GE (count, 1U);

  gst_object_unref (sink_handle);
  gst_object_unref (gstpipe);
}

/**
 * @brief Signal to validate the result in tensor_sink of 32 input/output model.
 */
static void
check_output_many (GstElement *element, GstBuffer *buffer, gpointer user_data)
{
  GstMemory *mem_res;
  GstMapInfo info_res;
  gboolean mapped;
  UNUSED (element);

  guint *data_received = (guint *) user_data;
  (*data_received)++;

  for (guint i = 0; i < 32; i++) {
    mem_res = gst_tensor_buffer_get_nth_memory (buffer, i);
    mapped = gst_memory_map (mem_res, &info_res, GST_MAP_READ);
    ASSERT_TRUE (mapped);
    gfloat *output = (gfloat *) info_res.data;
    EXPECT_EQ (17.f, *output);
    gst_memory_unmap (mem_res, &info_res);
    gst_memory_unref (mem_res);
  }
}

/**
 * @brief Positive case: model with 32 input/output tensors.
 */
TEST (nnstreamerFilterLiteRT, manyInOutModel)
{
  GstElement *gstpipe;
  GError *err = NULL;
  g_autofree gchar *model_file = NULL;

  ASSERT_TRUE (_GetModelFilePath (&model_file, 2));

  /* make 32 "t. ! queue ! mux.sink_## " */
  gchar *tee_queue_mux = g_strdup ("");
  for (int i = 0; i < 32; i++) {
    gchar *aux = g_strdup (tee_queue_mux);
    g_free (tee_queue_mux);
    tee_queue_mux = g_strdup_printf ("%s t. ! queue ! mux.sink_%d ", aux, i);
    g_free (aux);
  }

  g_autofree gchar *pipeline = g_strdup_printf (
      "videotestsrc pattern=2 num-buffers=10 is-live=true ! "
      "videoscale ! videoconvert ! video/x-raw,format=GRAY8,width=1,height=1,framerate=30/1 ! "
      "tensor_converter ! tensor_transform mode=typecast option=float32 ! tee name=t "
      "%s"
      "tensor_mux name=mux ! other/tensors,format=static,num_tensors=32 ! "
      "tensor_filter framework=litert model=\"%s\" ! tensor_sink name=sinkx",
      tee_queue_mux, model_file);

  g_free (tee_queue_mux);

  gstpipe = gst_parse_launch (pipeline, &err);
  ASSERT_TRUE (gstpipe != nullptr);

  GstElement *sink_handle = gst_bin_get_by_name (GST_BIN (gstpipe), "sinkx");
  ASSERT_TRUE (sink_handle != nullptr);

  guint data_received = 0U;
  g_signal_connect (sink_handle, "new-data", (GCallback) check_output_many, &data_received);

  EXPECT_EQ (setPipelineStateSync (gstpipe, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT * 10),
      0);
  g_usleep (1000 * 1000 * 5); /* wait for 5 seconds to check all output is valid */

  EXPECT_EQ (setPipelineStateSync (gstpipe, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT), 0);

  EXPECT_EQ (10U, data_received);

  gst_object_unref (sink_handle);
  gst_object_unref (gstpipe);
}

/**
 * @brief Positive case: reopen (RELOAD-like flow) with a different model.
 */
TEST (nnstreamerFilterLiteRT, reopenDifferentModel)
{
  int ret;
  void *data = NULL;
  g_autofree gchar *model_file_float = NULL;
  g_autofree gchar *model_file_quant = NULL;

  ASSERT_TRUE (_GetModelFilePath (&model_file_float, 1));
  ASSERT_TRUE (_GetModelFilePath (&model_file_quant, 0));

  const GstTensorFilterFramework *sp = nnstreamer_filter_find ("litert");
  ASSERT_TRUE (sp != nullptr);

  const gchar *model_files_float[] = { model_file_float, NULL };
  GstTensorFilterProperties prop;
  _SetFilterProp (&prop, "litert", model_files_float);

  ret = sp->open (&prop, &data);
  ASSERT_EQ (ret, 0);
  sp->close (&prop, &data);

  const gchar *model_files_quant[] = { model_file_quant, NULL };
  _SetFilterProp (&prop, "litert", model_files_quant);
  data = NULL;

  ret = sp->open (&prop, &data);
  ASSERT_EQ (ret, 0);

  GstTensorsInfo in_info, out_info;
  ret = sp->getModelInfo (NULL, &prop, data, GET_IN_OUT_INFO, &in_info, &out_info);
  EXPECT_EQ (ret, 0);
  EXPECT_EQ (in_info.info[0].type, _NNS_UINT8);

  sp->close (&prop, &data);
  gst_tensors_info_free (&in_info);
  gst_tensors_info_free (&out_info);
}

/**
 * @brief Positive case: a second instance must survive the first instance's close.
 *
 * Both instances share the process-wide LiteRtEnvironment. If close() on the
 * first instance destroyed that shared environment (instead of merely
 * dropping a reference), the second instance's still-open compiled model
 * would be left operating on a freed environment and its next invoke()
 * would fail or crash.
 */
TEST (nnstreamerFilterLiteRT, sharedEnvMultiInstance)
{
  int ret;
  void *data1 = NULL, *data2 = NULL;
  GstTensorMemory input, output;
  g_autofree gchar *model_file = NULL;

  ASSERT_TRUE (_GetModelFilePath (&model_file, 1));

  const gchar *model_files[] = { model_file, NULL };
  const GstTensorFilterFramework *sp = nnstreamer_filter_find ("litert");
  ASSERT_TRUE (sp != nullptr);

  GstTensorFilterProperties prop1, prop2;
  _SetFilterProp (&prop1, "litert", model_files);
  _SetFilterProp (&prop2, "litert", model_files);

  input.size = sizeof (float) * 224 * 224 * 3;
  output.size = sizeof (float) * 1001;
  input.data = g_malloc0 (input.size);
  output.data = g_malloc (output.size);

  /* two independent instances held open at the same time */
  ret = sp->open (&prop1, &data1);
  ASSERT_EQ (ret, 0);
  ret = sp->open (&prop2, &data2);
  ASSERT_EQ (ret, 0);

  EXPECT_EQ (sp->invoke (NULL, &prop1, data1, &input, &output), 0);
  EXPECT_EQ (sp->invoke (NULL, &prop2, data2, &input, &output), 0);

  /* dropping the first instance must not tear down the shared environment */
  sp->close (&prop1, &data1);

  EXPECT_EQ (sp->invoke (NULL, &prop2, data2, &input, &output), 0)
      << "The second instance failed after the first instance closed; the "
         "shared LiteRtEnvironment was likely destroyed prematurely.";

  g_free (input.data);
  g_free (output.data);
  sp->close (&prop2, &data2);
}

/**
 * @brief Positive case: the shared environment must be recreated after the
 * refcount drops to zero and a new instance is opened.
 */
TEST (nnstreamerFilterLiteRT, sharedEnvReacquire)
{
  int ret;
  void *data = NULL;
  GstTensorMemory input, output;
  g_autofree gchar *model_file = NULL;

  ASSERT_TRUE (_GetModelFilePath (&model_file, 1));

  const gchar *model_files[] = { model_file, NULL };
  const GstTensorFilterFramework *sp = nnstreamer_filter_find ("litert");
  ASSERT_TRUE (sp != nullptr);

  GstTensorFilterProperties prop;
  _SetFilterProp (&prop, "litert", model_files);

  input.size = sizeof (float) * 224 * 224 * 3;
  output.size = sizeof (float) * 1001;
  input.data = g_malloc0 (input.size);
  output.data = g_malloc (output.size);

  /* first instance: acquires, uses, and fully releases the shared env */
  ret = sp->open (&prop, &data);
  ASSERT_EQ (ret, 0);
  EXPECT_EQ (sp->invoke (NULL, &prop, data, &input, &output), 0);
  sp->close (&prop, &data);

  /* second instance: must re-acquire (recreate) the shared env from scratch */
  data = NULL;
  ret = sp->open (&prop, &data);
  ASSERT_EQ (ret, 0);
  EXPECT_EQ (sp->invoke (NULL, &prop, data, &input, &output), 0)
      << "Reopening after the refcount reached zero failed; the shared "
         "LiteRtEnvironment was likely not recreated on re-acquire.";

  g_free (input.data);
  g_free (output.data);
  sp->close (&prop, &data);
}

/**
 * @brief Worker routine for sharedEnvConcurrentOpen: open, invoke, close once.
 * @param[in] model_files NULL-terminated array with a single model path
 * @param[out] ok set to true on success; read by the joining thread only
 */
static void
_sharedEnvWorker (const gchar **model_files, std::atomic<bool> *ok)
{
  const GstTensorFilterFramework *sp = nnstreamer_filter_find ("litert");
  if (sp == nullptr) {
    *ok = false;
    return;
  }

  GstTensorFilterProperties prop;
  _SetFilterProp (&prop, "litert", model_files);

  GstTensorMemory input, output;
  input.size = sizeof (float) * 224 * 224 * 3;
  output.size = sizeof (float) * 1001;
  input.data = g_malloc0 (input.size);
  output.data = g_malloc (output.size);

  void *data = NULL;
  gboolean success = FALSE;

  if (sp->open (&prop, &data) == 0) {
    success = (sp->invoke (NULL, &prop, data, &input, &output) == 0);
    sp->close (&prop, &data);
  }

  g_free (input.data);
  g_free (output.data);

  *ok = success;
}

/**
 * @brief Positive case: concurrent open/invoke/close from multiple threads
 * must not corrupt the mutex-guarded shared-environment refcount.
 */
TEST (nnstreamerFilterLiteRT, sharedEnvConcurrentOpen)
{
  const guint num_workers = 4U;
  g_autofree gchar *model_file = NULL;

  ASSERT_TRUE (_GetModelFilePath (&model_file, 1));

  const gchar *model_files[] = { model_file, NULL };

  std::vector<std::atomic<bool>> results (num_workers);
  for (auto &r : results)
    r = false;

  std::vector<std::thread> workers;
  for (guint i = 0; i < num_workers; ++i)
    workers.emplace_back (_sharedEnvWorker, model_files, &results[i]);

  for (auto &w : workers)
    w.join ();

  for (guint i = 0; i < num_workers; ++i)
    EXPECT_TRUE (results[i].load ()) << "Worker " << i << " failed under concurrent open/close.";
}

static std::atomic<int> _unbalanced_release_count (0);

/**
 * @brief GLib log handler counting the subplugin's unbalanced-release error.
 * @param[in] domain log domain, forwarded to the default handler
 * @param[in] level log level, forwarded to the default handler
 * @param[in] message the log message to inspect
 * @param[in] user_data unused, forwarded to the default handler
 */
static void
_countUnbalancedRelease (const gchar *domain, GLogLevelFlags level,
    const gchar *message, gpointer user_data)
{
  if (message != NULL
      && g_strstr_len (message, -1, "Unbalanced LiteRT environment release") != NULL)
    ++_unbalanced_release_count;

  g_log_default_handler (domain, level, message, user_data);
}

/**
 * @brief Positive case: a failed configure must release exactly the reference
 * it took, leaving an already-open instance usable.
 *
 * Both failures below throw after litert_env_ref() has succeeded, which is the
 * only asymmetric path in the reference count.
 *
 * The reference count itself is what is checked, via the error the subplugin
 * logs when a release finds no reference outstanding. Asserting on invoke()
 * instead would not work: destroying a LiteRtEnvironment while a compiled
 * model built from it is still alive leaves that model usable on the CPU path
 * this runs on, so an over-release is invisible in the output of a pipeline.
 * The invoke() checks below therefore assert the user-visible property (a
 * failed open does not disturb an open instance), not the leak itself.
 *
 * Do not reduce this to a single failing open: the repetition is what makes
 * the log fire. An over-release on the first failure only walks the count
 * down to zero, which is silent. It is the second failure, which finds the
 * count at zero, builds a fresh environment, and then over-releases from one,
 * that reaches a release with nothing outstanding. Verified by injecting a
 * double release: two failures catch it, one does not.
 */
TEST (nnstreamerFilterLiteRT, sharedEnvRefBalanceOnConfigureFailure)
{
  int ret;
  void *data = NULL, *data_bad = NULL;
  GstTensorMemory input, output;
  g_autofree gchar *model_file = NULL;
  g_autofree gchar *garbage_file = NULL;
  gint fd;

  ASSERT_TRUE (_GetModelFilePath (&model_file, 1));

  const gchar *model_files[] = { model_file, NULL };
  const GstTensorFilterFramework *sp = nnstreamer_filter_find ("litert");
  ASSERT_TRUE (sp != nullptr);

  GstTensorFilterProperties prop, prop_bad;
  _SetFilterProp (&prop, "litert", model_files);

  input.size = sizeof (float) * 224 * 224 * 3;
  output.size = sizeof (float) * 1001;
  input.data = g_malloc0 (input.size);
  output.data = g_malloc (output.size);

  /** Everything that can fail fatally is done before the log handler is
   *  installed: a fatal assertion returns from the test on the spot, which
   *  would leave the handler in place for every case that runs after. */
  fd = g_file_open_tmp ("litert_garbage_XXXXXX.tflite", &garbage_file, NULL);
  ASSERT_GE (fd, 0);
  ASSERT_TRUE (g_file_set_contents (
      garbage_file, "This is not a tflite flatbuffer at all.", -1, NULL));
  g_close (fd, NULL);

  const gchar *bad_model_files[] = { garbage_file, NULL };

  ret = sp->open (&prop, &data);
  ASSERT_EQ (ret, 0);

  guint handler = _WatchDefaultLogDomain (_countUnbalancedRelease);

  _unbalanced_release_count = 0;
  _ProbeDefaultLogDomain (G_LOG_LEVEL_CRITICAL,
      "[probe] Unbalanced LiteRT environment release: handler self-check");
  EXPECT_EQ (_unbalanced_release_count.load (), 1)
      << "The handler did not see a probe, so the count below proves nothing.";
  _unbalanced_release_count = 0;

  /* fails in resolveSignature(), after the environment reference is taken */
  _SetFilterProp (&prop_bad, "litert", model_files, "Signature:no_such_signature_key");
  EXPECT_NE (sp->open (&prop_bad, &data_bad), 0);

  EXPECT_EQ (sp->invoke (NULL, &prop, data, &input, &output), 0)
      << "A failed signature lookup disturbed an already-open instance.";

  /* fails in LiteRtCreateModelFromFile(), also after the reference is taken */
  data_bad = NULL;
  _SetFilterProp (&prop_bad, "litert", bad_model_files);
  EXPECT_NE (sp->open (&prop_bad, &data_bad), 0);

  EXPECT_EQ (sp->invoke (NULL, &prop, data, &input, &output), 0)
      << "A failed model load disturbed an already-open instance.";

  g_log_remove_handler (NULL, handler);
  EXPECT_EQ (_unbalanced_release_count.load (), 0)
      << "A failed configure released an environment reference it did not hold.";

  g_unlink (garbage_file);
  g_free (input.data);
  g_free (output.data);
  sp->close (&prop, &data);
}

/**
 * @brief Churn routine for sharedEnvInvokeDuringConfigure: repeatedly build
 * and tear down an instance on the shared environment.
 * @param[in] model_files NULL-terminated array with a single model path
 * @param[in] iterations how many open/close cycles to run
 * @param[out] cycles incremented after each cycle so the caller can overlap it
 * @param[out] ok set to false if any cycle failed; read after join only
 */
static void
_sharedEnvChurn (const gchar **model_files, guint iterations,
    std::atomic<guint> *cycles, std::atomic<bool> *ok)
{
  const GstTensorFilterFramework *sp = nnstreamer_filter_find ("litert");
  if (sp == nullptr) {
    *ok = false;
    *cycles = iterations; /* do not leave the caller spinning */
    return;
  }

  for (guint i = 0; i < iterations; ++i) {
    GstTensorFilterProperties prop;
    void *data = NULL;

    _SetFilterProp (&prop, "litert", model_files);
    if (sp->open (&prop, &data) != 0) {
      *ok = false;
      *cycles = iterations;
      return;
    }
    sp->close (&prop, &data);
    ++(*cycles);
  }
}

/**
 * @brief Positive case: invoking one instance while other instances are built
 * and torn down on the same shared environment must keep producing results.
 *
 * Configuration and teardown hold the environment lock exclusively while
 * invoke holds it in shared mode; this is the case that regresses if that
 * distinction is dropped.
 *
 * The overlap is structural rather than timing-dependent: this thread keeps
 * invoking until the churn thread reports every cycle done, so the two run
 * against the shared environment at the same time however the scheduler
 * interleaves them. An invoke bound guards against a wedged churn thread; it
 * is reported when reached, since it shortens the overlap.
 */
TEST (nnstreamerFilterLiteRT, sharedEnvInvokeDuringConfigure)
{
  const guint iterations = 10U;
  const guint max_invokes = 1000U;
  int ret;
  void *data = NULL;
  GstTensorMemory input, output;
  g_autofree gchar *model_file = NULL;

  ASSERT_TRUE (_GetModelFilePath (&model_file, 1));

  const gchar *model_files[] = { model_file, NULL };
  const GstTensorFilterFramework *sp = nnstreamer_filter_find ("litert");
  ASSERT_TRUE (sp != nullptr);

  GstTensorFilterProperties prop;
  _SetFilterProp (&prop, "litert", model_files);

  input.size = sizeof (float) * 224 * 224 * 3;
  output.size = sizeof (float) * 1001;
  input.data = g_malloc0 (input.size);
  output.data = g_malloc (output.size);

  ret = sp->open (&prop, &data);
  ASSERT_EQ (ret, 0);

  std::atomic<guint> cycles (0U);
  std::atomic<bool> churn_ok (true);
  std::thread churn (_sharedEnvChurn, model_files, iterations, &cycles, &churn_ok);

  guint invokes = 0U;
  gboolean invoke_ok = TRUE;

  while (invokes < iterations || (cycles.load () < iterations && invokes < max_invokes)) {
    if (sp->invoke (NULL, &prop, data, &input, &output) != 0) {
      invoke_ok = FALSE;
      break;
    }
    ++invokes;
  }

  /** Report a short overlap instead of letting it pass as a full one. Not an
   *  assertion: hitting the bound means invoke is fast relative to a model
   *  compile, which is not a defect. */
  if (invoke_ok && invokes >= max_invokes && cycles.load () < iterations)
    g_message ("sharedEnvInvokeDuringConfigure: reached the %u invoke bound "
               "after %u of %u churn cycles; overlap was partial.",
        max_invokes, cycles.load (), iterations);

  churn.join ();
  EXPECT_TRUE (invoke_ok) << "Invoke " << invokes
                          << " failed while another instance was being configured.";
  EXPECT_TRUE (churn_ok.load ()) << "Concurrent open/close churn failed.";

  g_free (input.data);
  g_free (output.data);
  sp->close (&prop, &data);
}

/**
 * @brief Positive case: dynamic invoke reshapes across batches and produces
 * byte-exact input+1 results, with prop.output_meta refreshed every time.
 */
TEST (nnstreamerFilterLiteRT, dynamicInvokeReshape)
{
  const guint batches[] = { 1U, 3U, 2U, 1U };
  int ret;
  void *data = NULL;
  g_autofree gchar *model_file = NULL;

  ASSERT_TRUE (_GetModelFilePath (&model_file, 4));

  const gchar *model_files[] = { model_file, NULL };
  const GstTensorFilterFramework *sp = nnstreamer_filter_find ("litert");
  ASSERT_TRUE (sp != nullptr);

  GstTensorFilterProperties prop;
  _SetFilterProp (&prop, "litert", model_files);
  prop.invoke_dynamic = 1;

  ret = sp->open (&prop, &data);
  ASSERT_EQ (ret, 0);

  for (guint b = 0; b < G_N_ELEMENTS (batches); ++b) {
    const guint batch = batches[b];
    const guint num_elems = 4U * batch;
    GstTensorMemory input, output;
    g_autofree gfloat *expected = NULL;

    gst_tensors_info_free (&prop.input_meta);
    gst_tensors_info_init (&prop.input_meta);
    prop.input_meta.num_tensors = 1;
    prop.input_meta.info[0].type = _NNS_FLOAT32;
    prop.input_meta.info[0].dimension[0] = 4;
    prop.input_meta.info[0].dimension[1] = batch;

    input.size = sizeof (gfloat) * num_elems;
    input.data = g_malloc (input.size);
    for (guint i = 0; i < num_elems; ++i)
      ((gfloat *) input.data)[i] = (gfloat) i - 1.5f;

    expected = (gfloat *) g_malloc (input.size);
    for (guint i = 0; i < num_elems; ++i)
      expected[i] = ((gfloat *) input.data)[i] + 1.0f;

    /* the dynamic path allocates the output; leave it unset going in */
    output.size = 0;
    output.data = NULL;

    ret = sp->invoke (NULL, &prop, data, &input, &output);
    EXPECT_EQ (ret, 0) << "invoke failed for batch " << batch;
    ASSERT_NE (output.data, nullptr);
    EXPECT_EQ (output.size, sizeof (gfloat) * num_elems);
    EXPECT_EQ (memcmp (output.data, expected, output.size), 0)
        << "Output was not exactly input+1 for batch " << batch;

    EXPECT_EQ (prop.output_meta.info[0].dimension[0], 4U);
    EXPECT_EQ (prop.output_meta.info[0].dimension[1], batch);

    g_free (input.data);
    g_free (output.data);
  }

  gst_tensors_info_free (&prop.input_meta);
  gst_tensors_info_free (&prop.output_meta);
  sp->close (&prop, &data);
}

/**
 * @brief Positive case: repeated dynamic invoke with an unchanged input shape
 * takes the resize-skipping path and must stay stable across repeats.
 */
TEST (nnstreamerFilterLiteRT, dynamicInvokeSameShapeRepeated)
{
  const guint iterations = 5U;
  const guint batch = 2U;
  const guint num_elems = 4U * batch;
  int ret;
  void *data = NULL;
  GstTensorMemory input;
  g_autofree gchar *model_file = NULL;
  g_autofree gfloat *expected = NULL;

  ASSERT_TRUE (_GetModelFilePath (&model_file, 4));

  const gchar *model_files[] = { model_file, NULL };
  const GstTensorFilterFramework *sp = nnstreamer_filter_find ("litert");
  ASSERT_TRUE (sp != nullptr);

  GstTensorFilterProperties prop;
  _SetFilterProp (&prop, "litert", model_files);
  prop.invoke_dynamic = 1;

  ret = sp->open (&prop, &data);
  ASSERT_EQ (ret, 0);

  gst_tensors_info_free (&prop.input_meta);
  gst_tensors_info_init (&prop.input_meta);
  prop.input_meta.num_tensors = 1;
  prop.input_meta.info[0].type = _NNS_FLOAT32;
  prop.input_meta.info[0].dimension[0] = 4;
  prop.input_meta.info[0].dimension[1] = batch;

  input.size = sizeof (gfloat) * num_elems;
  input.data = g_malloc (input.size);
  for (guint i = 0; i < num_elems; ++i)
    ((gfloat *) input.data)[i] = (gfloat) i * 0.25f;

  expected = (gfloat *) g_malloc (input.size);
  for (guint i = 0; i < num_elems; ++i)
    expected[i] = ((gfloat *) input.data)[i] + 1.0f;

  for (guint iter = 0; iter < iterations; ++iter) {
    GstTensorMemory output;

    output.size = 0;
    output.data = NULL;

    ret = sp->invoke (NULL, &prop, data, &input, &output);
    EXPECT_EQ (ret, 0) << "invoke failed on iteration " << iter;
    ASSERT_NE (output.data, nullptr);
    EXPECT_EQ (output.size, input.size);
    EXPECT_EQ (memcmp (output.data, expected, output.size), 0)
        << "Output diverged on iteration " << iter;

    g_free (output.data);
  }

  g_free (input.data);
  gst_tensors_info_free (&prop.input_meta);
  gst_tensors_info_free (&prop.output_meta);
  sp->close (&prop, &data);
}

/**
 * @brief Negative case: invoke_dynamic on a static model must fail. The
 * model signature declares no dynamic dimension, so the strict resize inside
 * invoke_dynamic has to reject the reshape.
 */
TEST (nnstreamerFilterLiteRT, dynamicInvokeStaticModel_n)
{
  int ret;
  void *data = NULL;
  GstTensorMemory input, output;
  GstTensorsInfo model_in_info, model_out_info;
  g_autofree gchar *model_file = NULL;

  ASSERT_TRUE (_GetModelFilePath (&model_file, 1));

  const gchar *model_files[] = { model_file, NULL };
  const GstTensorFilterFramework *sp = nnstreamer_filter_find ("litert");
  ASSERT_TRUE (sp != nullptr);

  GstTensorFilterProperties prop;
  _SetFilterProp (&prop, "litert", model_files);
  prop.invoke_dynamic = 1;

  ret = sp->open (&prop, &data);
  ASSERT_EQ (ret, 0);

  ret = sp->getModelInfo (NULL, &prop, data, GET_IN_OUT_INFO, &model_in_info, &model_out_info);
  ASSERT_EQ (ret, 0);

  gst_tensors_info_free (&prop.input_meta);
  gst_tensors_info_init (&prop.input_meta);
  gst_tensors_info_copy (&prop.input_meta, &model_in_info);
  /* the model does not declare this dimension dynamic; the strict resize must reject it */
  prop.input_meta.info[0].dimension[3] += 1;

  /** Size the buffer to the shape being asked for, not the compiled one.
   *  Leaving it at the old size lets fillInputBuffers' size check fail the
   *  invoke instead, so the case would stay green even if the strict resize
   *  one day accepted a fixed-shape model - which is the whole premise it
   *  exists to pin. */
  input.size = gst_tensors_info_get_size (&prop.input_meta, 0);
  input.data = g_malloc0 (input.size);
  output.size = 0;
  output.data = NULL;

  ret = sp->invoke (NULL, &prop, data, &input, &output);
  EXPECT_NE (ret, 0) << "A static model accepted invoke_dynamic's strict resize.";

  g_free (input.data);
  g_free (output.data);
  gst_tensors_info_free (&prop.input_meta);
  gst_tensors_info_free (&model_in_info);
  gst_tensors_info_free (&model_out_info);
  gst_tensors_info_free (&prop.output_meta);
  sp->close (&prop, &data);
}

/**
 * @brief Positive case: a rejected reshape must leave the instance usable.
 *
 * Rejecting the only input happens before LiteRT changes anything, so the
 * instance is still good at the shape it already had and the next invoke has
 * to prove it. This is the reachable half of the reshape failure handling:
 * once a resize has succeeded there is no way back, and the instance is
 * dropped instead - which cannot be provoked from here, since the only model
 * with a dynamic dimension has a single input.
 */
TEST (nnstreamerFilterLiteRT, dynamicInvokeRejectedReshapeKeepsInstance)
{
  void *data = NULL;
  GstTensorMemory input, output;
  GstTensorInfo *iinfo;
  g_autofree gchar *model_file = NULL;

  ASSERT_TRUE (_GetModelFilePath (&model_file, 4));

  const gchar *model_files[] = { model_file, NULL };
  const GstTensorFilterFramework *sp = nnstreamer_filter_find ("litert");
  ASSERT_TRUE (sp != nullptr);

  GstTensorFilterProperties prop;
  _SetFilterProp (&prop, "litert", model_files);
  prop.invoke_dynamic = 1;

  ASSERT_EQ (sp->open (&prop, &data), 0);

  /** the last axis is fixed at 4, so asking for 5 is a shape the signature
   *  does not admit and the strict resize refuses it */
  gst_tensors_info_free (&prop.input_meta);
  gst_tensors_info_init (&prop.input_meta);
  prop.input_meta.num_tensors = 1;
  iinfo = gst_tensors_info_get_nth_info (&prop.input_meta, 0);
  iinfo->type = _NNS_FLOAT32;
  iinfo->dimension[0] = 5;
  iinfo->dimension[1] = 1;

  input.size = sizeof (float) * 5;
  input.data = g_malloc0 (input.size);
  output.data = NULL;
  output.size = 0;

  EXPECT_NE (sp->invoke (NULL, &prop, data, &input, &output), 0)
      << "The strict resize accepted a shape the model does not declare.";
  g_free (input.data);
  g_free (output.data);

  /* nothing was resized, so the instance must still run at its own shape */
  gst_tensors_info_free (&prop.input_meta);
  gst_tensors_info_init (&prop.input_meta);
  prop.input_meta.num_tensors = 1;
  iinfo = gst_tensors_info_get_nth_info (&prop.input_meta, 0);
  iinfo->type = _NNS_FLOAT32;
  iinfo->dimension[0] = 4;
  iinfo->dimension[1] = 1;

  input.size = sizeof (float) * 4;
  input.data = g_malloc (input.size);
  for (guint k = 0; k < 4; ++k)
    ((float *) input.data)[k] = (float) k;
  output.data = NULL;
  output.size = 0;

  EXPECT_EQ (sp->invoke (NULL, &prop, data, &input, &output), 0)
      << "A rejected reshape left the instance unusable.";
  EXPECT_EQ (output.size, sizeof (float) * 4);
  if (output.data != NULL) {
    for (guint k = 0; k < 4; ++k) {
      EXPECT_FLOAT_EQ (((float *) output.data)[k], (float) k + 1.0f);
    }
  }

  g_free (input.data);
  g_free (output.data);
  gst_tensors_info_free (&prop.input_meta);
  gst_tensors_info_free (&prop.output_meta);
  sp->close (&prop, &data);
}

static std::atomic<int> _reshape_count (0);

/**
 * @brief GLib log handler counting the reshapes the subplugin performs.
 * @param[in] domain log domain, forwarded to the default handler
 * @param[in] level log level, forwarded to the default handler
 * @param[in] message the log message to inspect
 * @param[in] user_data unused, forwarded to the default handler
 */
static void
_countReshapes (const gchar *domain, GLogLevelFlags level, const gchar *message, gpointer user_data)
{
  if (message != NULL && g_strstr_len (message, -1, "litert reshaping") != NULL)
    ++_reshape_count;

  g_log_default_handler (domain, level, message, user_data);
}

/**
 * @brief Fill prop.input_meta with one float32 tensor of the given dimensions.
 * @param[in,out] prop the properties whose input_meta is replaced
 * @param[in] dims NNS_TENSOR_RANK_LIMIT entries, zero where the axis is absent
 */
static void
_SetDynamicInputMeta (GstTensorFilterProperties *prop, const guint *dims)
{
  GstTensorInfo *info;

  gst_tensors_info_free (&prop->input_meta);
  gst_tensors_info_init (&prop->input_meta);
  prop->input_meta.num_tensors = 1;
  info = gst_tensors_info_get_nth_info (&prop->input_meta, 0);
  info->type = _NNS_FLOAT32;
  for (guint d = 0; d < NNS_TENSOR_RANK_LIMIT; ++d)
    info->dimension[d] = dims[d];
}

/**
 * @brief Positive case: a shape padded differently is still the same shape.
 *
 * The two sides of the comparison are padded by different rules. The model's
 * own meta comes from convertLayout(), which zero fills past the model's rank,
 * while a pipeline carries explicit trailing 1s - tensor_converter emits
 * 3:224:224:1 from video, and a capsfilter saying dimensions=4:1:1:1 is
 * ordinary. gst_tensor_dimension_is_equal() calls those the same shape.
 *
 * Comparing the arrays element by element instead calls them different, and
 * nothing downstream can tell: the reshape produces exactly the bytes that
 * skipping it would, so the only symptom is that every buffer silently
 * rebuilds the model while holding the shared environment lock exclusively.
 * That is why this reads the subplugin's own reshape log rather than the
 * output, and why it drives the shape the model itself reports rather than
 * one written out by hand - a hand-written shape reproduces convertLayout's
 * padding by accident and agrees no matter how the comparison is done.
 */
TEST (nnstreamerFilterLiteRT, dynamicInvokePaddedShapeSkipsReshape)
{
  const guint rounds = 3U;
  void *data = NULL;
  g_autofree gchar *model_file = NULL;
  GstTensorsInfo in_info, out_info;
  guint padded[NNS_TENSOR_RANK_LIMIT];

  ASSERT_TRUE (_GetModelFilePath (&model_file, 4));

  const gchar *model_files[] = { model_file, NULL };
  const GstTensorFilterFramework *sp = nnstreamer_filter_find ("litert");
  ASSERT_TRUE (sp != nullptr);

  GstTensorFilterProperties prop;
  _SetFilterProp (&prop, "litert", model_files);
  prop.invoke_dynamic = 1;

  ASSERT_EQ (sp->open (&prop, &data), 0);
  ASSERT_EQ (sp->getModelInfo (NULL, &prop, data, GET_IN_OUT_INFO, &in_info, &out_info), 0);

  /* the model's own shape, with every absent axis spelled out as 1 */
  const GstTensorInfo *model_in = gst_tensors_info_get_nth_info (&in_info, 0);
  gsize expected = gst_tensor_info_get_size (model_in);
  for (guint d = 0; d < NNS_TENSOR_RANK_LIMIT; ++d)
    padded[d] = (model_in->dimension[d] == 0) ? 1 : model_in->dimension[d];

  ASSERT_TRUE (gst_tensor_dimension_is_equal (padded, model_in->dimension))
      << "the padded form is not the same shape by the framework's own rule; "
         "this test is built on a false premise";
  ASSERT_NE (0, memcmp (padded, model_in->dimension, sizeof (tensor_dim)))
      << "the padded form is byte-identical to the model's, so this case would "
         "agree under either comparison and prove nothing; the fixture needs an "
         "axis the model leaves unset";

  guint handler = _WatchDefaultLogDomain (_countReshapes);

  _reshape_count = 0;
  _ProbeDefaultLogDomain (G_LOG_LEVEL_DEBUG, "[probe] litert reshaping: handler self-check");
  EXPECT_EQ (_reshape_count.load (), 1)
      << "The handler did not see a probe, so the count below proves nothing.";
  _reshape_count = 0;

  gboolean invoked_ok = TRUE;
  for (guint r = 0; r < rounds && invoked_ok; ++r) {
    GstTensorMemory input, output;

    _SetDynamicInputMeta (&prop, padded);
    input.size = expected;
    input.data = g_malloc0 (input.size);
    output.data = NULL;
    output.size = 0;

    invoked_ok = (sp->invoke (NULL, &prop, data, &input, &output) == 0);

    g_free (input.data);
    g_free (output.data);
  }

  g_log_remove_handler (NULL, handler);

  EXPECT_TRUE (invoked_ok) << "An invoke at the model's own shape failed.";
  EXPECT_EQ (_reshape_count.load (), 0)
      << "The model was reshaped for a shape it already had, so a pipeline that "
         "spells out its trailing dimensions rebuilds the model on every buffer.";

  gst_tensors_info_free (&in_info);
  gst_tensors_info_free (&out_info);
  gst_tensors_info_free (&prop.input_meta);
  gst_tensors_info_free (&prop.output_meta);
  sp->close (&prop, &data);
}

/**
 * @brief Positive case: a genuinely new shape reshapes once, then settles.
 *
 * The other half of the same decision. Skipping a reshape that is needed would
 * be caught by the output; reshaping when one is not needed would not be, so
 * both directions are pinned here rather than only the visible one.
 */
TEST (nnstreamerFilterLiteRT, dynamicInvokeNewShapeReshapesOnce)
{
  void *data = NULL;
  g_autofree gchar *model_file = NULL;
  guint dims[NNS_TENSOR_RANK_LIMIT] = { 0 };

  ASSERT_TRUE (_GetModelFilePath (&model_file, 4));

  const gchar *model_files[] = { model_file, NULL };
  const GstTensorFilterFramework *sp = nnstreamer_filter_find ("litert");
  ASSERT_TRUE (sp != nullptr);

  GstTensorFilterProperties prop;
  _SetFilterProp (&prop, "litert", model_files);
  prop.invoke_dynamic = 1;

  ASSERT_EQ (sp->open (&prop, &data), 0);

  /* batch 3, which the model compiled at batch 1 does not have */
  dims[0] = 4;
  dims[1] = 3;

  _reshape_count = 0;
  guint handler = _WatchDefaultLogDomain (_countReshapes);

  gboolean invoked_ok = TRUE;
  for (guint r = 0; r < 3U && invoked_ok; ++r) {
    GstTensorMemory input, output;

    _SetDynamicInputMeta (&prop, dims);
    input.size = sizeof (float) * 4 * 3;
    input.data = g_malloc0 (input.size);
    output.data = NULL;
    output.size = 0;

    invoked_ok = (sp->invoke (NULL, &prop, data, &input, &output) == 0
                  && output.size == sizeof (float) * 4 * 3);

    g_free (input.data);
    g_free (output.data);
  }

  g_log_remove_handler (NULL, handler);

  EXPECT_TRUE (invoked_ok) << "Invoking at a new shape failed.";
  EXPECT_EQ (_reshape_count.load (), 1)
      << "Expected exactly one reshape for three invokes at one new shape.";

  gst_tensors_info_free (&prop.input_meta);
  gst_tensors_info_free (&prop.output_meta);
  sp->close (&prop, &data);
}

/**
 * @brief Positive case: with ZeroCopyInput:true, the input wrap gate sits
 * exactly at 256 KiB, and a wrapped input on the dynamic path still gives the
 * right answer.
 *
 * The dynamic fixture takes any batch of four floats, so a reshape can put the
 * input one row either side of the gate: batch 16383 is 262128 B and is
 * copied, batch 16384 is exactly 262144 B and is wrapped. Each reshape logs
 * the decision again, and on Linux the wraps invoke builds are counted as in
 * zeroCopyWrapAtInvoke. The values are checked as well, since a run that kept
 * the freshly created managed buffer instead of the wrapped input would return
 * 1 everywhere rather than input + 1.
 */
TEST (nnstreamerFilterLiteRT, dynamicInvokeInputWrapGate)
{
  const gsize page = (gsize) sysconf (_SC_PAGESIZE);
  void *data = NULL;
  g_autofree gchar *model_file = NULL;
  guint dims[NNS_TENSOR_RANK_LIMIT] = { 0 };

  ASSERT_TRUE (_GetModelFilePath (&model_file, 4));

  const gchar *model_files[] = { model_file, NULL };
  const GstTensorFilterFramework *sp = nnstreamer_filter_find ("litert");
  ASSERT_TRUE (sp != nullptr);

  GstTensorFilterProperties prop;
  _SetFilterProp (&prop, "litert", model_files, "ZeroCopyInput:true");
  prop.invoke_dynamic = 1;

  ASSERT_EQ (sp->open (&prop, &data), 0);

  guint handler = _WatchDefaultLogDomain (_countDirectInputs);
  _input_line_count = 0;
  _ProbeDefaultLogDomain (G_LOG_LEVEL_DEBUG,
      "[probe] litert input will be counted: handler self-check");
  EXPECT_EQ (_input_line_count.load (), 1)
      << "The handler did not see a probe, so the counts below prove nothing.";

  for (const guint batch : { 16383U, 16384U }) {
    const gsize count = (gsize) batch * 4;
    GstTensorMemory input, output;
    void *in_data = NULL;

    dims[0] = 4;
    dims[1] = batch;
    _SetDynamicInputMeta (&prop, dims);

    /** Not ASSERT: the log handler above must still be removed. The input
     *  starts 64 B past a page boundary, so it does not end on one either and
     *  the batch 16384 input is wrapped rather than refused by the tail check. */
    if (posix_memalign (&in_data, page, count * sizeof (float) + 128) != 0) {
      ADD_FAILURE () << "Cannot allocate the batch " << batch << " input.";
      break;
    }
    float *in = (float *) ((guint8 *) in_data + 64);
    for (gsize k = 0; k < count; ++k)
      in[k] = (float) (k % 97);
    input.data = in;
    input.size = count * sizeof (float);
    output.data = NULL;
    output.size = 0;

    _input_line_count = 0;
    _direct_input_count = 0;
#ifdef NNSTREAMER_TEST_LITERT_WRAP_OBSERVER
    _wrap_watched[0] = input.data;
    _wrap_seen[0] = 0;
#endif

    EXPECT_EQ (sp->invoke (NULL, &prop, data, &input, &output), 0)
        << "The dynamic invoke at batch " << batch << " failed.";
#ifdef NNSTREAMER_TEST_LITERT_WRAP_OBSERVER
    _wrap_watched[0] = NULL;
    EXPECT_EQ (_wrap_seen[0], (batch == 16384U) ? 1 : 0)
        << "Batch " << batch << ": invoke wrapped the input a different number "
        << "of times than the logged decision says.";
#endif
    EXPECT_EQ (_input_line_count.load (), 1)
        << "Batch " << batch << " did not log its input decision.";
    EXPECT_EQ (_direct_input_count.load (), (batch == 16384U) ? 1 : 0)
        << "Batch " << batch << " (" << input.size << " B) took the wrong side "
        << "of the 262144 B gate.";

    EXPECT_EQ (output.size, input.size);
    if (output.data != NULL && output.size == input.size) {
      for (gsize k = 0; k < count; ++k) {
        if (((float *) output.data)[k] != in[k] + 1.0f) {
          ADD_FAILURE () << "Batch " << batch << ": output " << k << " is "
                         << ((float *) output.data)[k] << ", expected "
                         << in[k] + 1.0f << ".";
          break;
        }
      }
    }

    free (in_data);
    g_free (output.data);
  }

  g_log_remove_handler (NULL, handler);

  gst_tensors_info_free (&prop.input_meta);
  gst_tensors_info_free (&prop.output_meta);
  sp->close (&prop, &data);
}

/**
 * @brief Negative case: a dynamic invoke must reject a null tensor array.
 *
 * cpp_invoke hands input and output straight through, so the guard is the
 * only thing between a null and a dereference. It does test prop itself
 * (`if (prop && prop->invoke_dynamic)`), which routes a null prop to the
 * static invoke instead, so that third of the guard cannot be reached from
 * here and is not claimed below.
 */
TEST (nnstreamerFilterLiteRT, dynamicInvokeNullArg_n)
{
  void *data = NULL;
  GstTensorMemory input, output;
  g_autofree gchar *model_file = NULL;
  guint dims[NNS_TENSOR_RANK_LIMIT] = { 0 };

  ASSERT_TRUE (_GetModelFilePath (&model_file, 4));

  const gchar *model_files[] = { model_file, NULL };
  const GstTensorFilterFramework *sp = nnstreamer_filter_find ("litert");
  ASSERT_TRUE (sp != nullptr);

  GstTensorFilterProperties prop;
  _SetFilterProp (&prop, "litert", model_files);
  prop.invoke_dynamic = 1;

  ASSERT_EQ (sp->open (&prop, &data), 0);

  dims[0] = 4;
  dims[1] = 1;
  _SetDynamicInputMeta (&prop, dims);

  input.size = sizeof (float) * 4;
  input.data = g_malloc0 (input.size);
  output.data = NULL;
  output.size = 0;

  EXPECT_NE (sp->invoke (NULL, &prop, data, NULL, &output), 0)
      << "A null input tensor array was accepted.";
  EXPECT_NE (sp->invoke (NULL, &prop, data, &input, NULL), 0)
      << "A null output tensor array was accepted.";

  g_free (input.data);
  gst_tensors_info_free (&prop.input_meta);
  gst_tensors_info_free (&prop.output_meta);
  sp->close (&prop, &data);
}

/**
 * @brief Negative case: a dynamic invoke must reject a null input buffer.
 */
TEST (nnstreamerFilterLiteRT, dynamicInvokeNullInputData_n)
{
  void *data = NULL;
  GstTensorMemory input, output;
  g_autofree gchar *model_file = NULL;
  guint dims[NNS_TENSOR_RANK_LIMIT] = { 0 };

  ASSERT_TRUE (_GetModelFilePath (&model_file, 4));

  const gchar *model_files[] = { model_file, NULL };
  const GstTensorFilterFramework *sp = nnstreamer_filter_find ("litert");
  ASSERT_TRUE (sp != nullptr);

  GstTensorFilterProperties prop;
  _SetFilterProp (&prop, "litert", model_files);
  prop.invoke_dynamic = 1;

  ASSERT_EQ (sp->open (&prop, &data), 0);

  dims[0] = 4;
  dims[1] = 1;
  _SetDynamicInputMeta (&prop, dims);

  input.size = sizeof (float) * 4;
  input.data = NULL;
  output.data = NULL;
  output.size = 0;

  EXPECT_NE (sp->invoke (NULL, &prop, data, &input, &output), 0)
      << "A null input buffer was accepted.";

  /* no free for output: the invoke never reaches the point that allocates it */
  gst_tensors_info_free (&prop.input_meta);
  gst_tensors_info_free (&prop.output_meta);
  sp->close (&prop, &data);
}

/**
 * @brief An absent trailing axis must resize to 1, not to 0.
 *
 * gst_tensor_dimension_is_equal() calls 0 and 1 the same extent, so a shape
 * carrying an absent axis is only ever seen as different while the model sits
 * at some other extent - reshape to batch 2 first and a rank 1 buffer is then
 * unequal to it and does reach reshapeTo(). What reshapeTo() must not do is
 * pass the 0 through: the comparison just called that shape batch 1, so
 * resizing to batch 0 gives one logical shape two different answers, and the
 * failure is not local - a resize error outside the two statuses that mean
 * 'refused, nothing touched' clears configured and kills the element for good,
 * for a shape the framework considers perfectly legal.
 */
TEST (nnstreamerFilterLiteRT, dynamicInvokeAbsentAxisIsOne)
{
  void *data = NULL;
  GstTensorMemory input, output;
  g_autofree gchar *model_file = NULL;
  guint dims[NNS_TENSOR_RANK_LIMIT] = { 0 };

  ASSERT_TRUE (_GetModelFilePath (&model_file, 4));

  const gchar *model_files[] = { model_file, NULL };
  const GstTensorFilterFramework *sp = nnstreamer_filter_find ("litert");
  ASSERT_TRUE (sp != nullptr);

  GstTensorFilterProperties prop;
  _SetFilterProp (&prop, "litert", model_files);
  prop.invoke_dynamic = 1;

  ASSERT_EQ (sp->open (&prop, &data), 0);

  /* move the model off batch 1, so the rank 1 shape below is not equal to it */
  dims[0] = 4;
  dims[1] = 2;
  _SetDynamicInputMeta (&prop, dims);
  input.size = sizeof (float) * 4 * 2;
  input.data = g_malloc0 (input.size);
  output.data = NULL;
  output.size = 0;
  ASSERT_EQ (sp->invoke (NULL, &prop, data, &input, &output), 0)
      << "The reshape to batch 2 that this case is built on did not happen.";
  g_free (input.data);
  g_free (output.data);

  /* rank 1: the trailing axis is absent rather than spelled out as 1 */
  dims[0] = 4;
  dims[1] = 0;
  _SetDynamicInputMeta (&prop, dims);
  input.size = sizeof (float) * 4;
  input.data = g_malloc0 (input.size);
  output.data = NULL;
  output.size = 0;

  EXPECT_EQ (sp->invoke (NULL, &prop, data, &input, &output), 0)
      << "A shape with an absent trailing axis was refused, so it was resized "
         "to batch 0 rather than to the batch 1 the comparison called it.";
  EXPECT_EQ (output.size, sizeof (float) * 4)
      << "The output is not one batch of the model's output.";

  g_free (input.data);
  g_free (output.data);
  gst_tensors_info_free (&prop.input_meta);
  gst_tensors_info_free (&prop.output_meta);
  sp->close (&prop, &data);
}

/**
 * @brief Negative case: the element type must be the model's.
 *
 * int32 and float32 are both 4 bytes wide, so a substitution between them
 * changes no dimension and no byte count. With a flexible sink pad the type
 * in prop->input_meta is whatever the buffer's own meta header says, and the
 * framework sizes its check from that same header, so nothing upstream
 * objects either. Without an explicit check the model reads int32 bits as
 * float32 and returns nonsense with a success code.
 */
TEST (nnstreamerFilterLiteRT, dynamicInvokeInputTypeMismatch_n)
{
  void *data = NULL;
  GstTensorMemory input, output;
  g_autofree gchar *model_file = NULL;
  guint dims[NNS_TENSOR_RANK_LIMIT] = { 0 };
  GstTensorInfo *info;

  ASSERT_TRUE (_GetModelFilePath (&model_file, 4));

  const gchar *model_files[] = { model_file, NULL };
  const GstTensorFilterFramework *sp = nnstreamer_filter_find ("litert");
  ASSERT_TRUE (sp != nullptr);

  GstTensorFilterProperties prop;
  _SetFilterProp (&prop, "litert", model_files);
  prop.invoke_dynamic = 1;

  ASSERT_EQ (sp->open (&prop, &data), 0);

  /* the model's own shape, so only the type is out of place */
  dims[0] = 4;
  dims[1] = 1;
  _SetDynamicInputMeta (&prop, dims);
  info = gst_tensors_info_get_nth_info (&prop.input_meta, 0);
  info->type = _NNS_INT32;

  input.size = sizeof (int32_t) * 4;
  input.data = g_malloc0 (input.size);
  output.data = NULL;
  output.size = 0;

  EXPECT_NE (sp->invoke (NULL, &prop, data, &input, &output), 0)
      << "An int32 buffer was accepted by a float32 model, which infers on "
         "reinterpreted bits and reports success.";

  /** _NNS_END is what an uninitialised GstTensorInfo carries, and it has no
   *  name - gst_tensor_get_type_string() returns NULL for it. The rejection
   *  builds a message out of both names, so this pins that an unnamed type
   *  is refused rather than appended to a std::string as NULL. */
  info->type = _NNS_END;
  EXPECT_NE (sp->invoke (NULL, &prop, data, &input, &output), 0)
      << "A tensor of no known type was accepted.";

  g_free (input.data);
  g_free (output.data);
  gst_tensors_info_free (&prop.input_meta);
  gst_tensors_info_free (&prop.output_meta);
  sp->close (&prop, &data);
}

/**
 * @brief Negative case: the input buffer must match the shape it asks for.
 *
 * The copy is sized by the caller, so the two directions fail differently: a
 * buffer larger than the model's tensor overflows it, while a smaller one
 * leaves the tail of the reused buffer holding the last invoke's data and
 * infers on stale bytes instead of failing.
 *
 * Only the first invoke reshapes. It asks for batch 2, is reshaped, and is
 * then rejected by the size check - which leaves the instance at batch 2, so
 * the second invoke asks for a shape it already has, skips the reshape, and
 * reaches the size check by the shared-lock path.
 *
 * One != rejects both, so the second assertion reaches no branch the first
 * does not. It is there for the loosening: narrowing the check to < would
 * stop refusing oversized buffers and restore the overflow, and this is the
 * case that then turns red.
 */
TEST (nnstreamerFilterLiteRT, dynamicInvokeInputSizeMismatch_n)
{
  void *data = NULL;
  GstTensorMemory input, output;
  g_autofree gchar *model_file = NULL;
  guint dims[NNS_TENSOR_RANK_LIMIT] = { 0 };

  ASSERT_TRUE (_GetModelFilePath (&model_file, 4));

  const gchar *model_files[] = { model_file, NULL };
  const GstTensorFilterFramework *sp = nnstreamer_filter_find ("litert");
  ASSERT_TRUE (sp != nullptr);

  GstTensorFilterProperties prop;
  _SetFilterProp (&prop, "litert", model_files);
  prop.invoke_dynamic = 1;

  ASSERT_EQ (sp->open (&prop, &data), 0);

  /* ask for batch 2 but hand over a batch 1 buffer */
  dims[0] = 4;
  dims[1] = 2;
  _SetDynamicInputMeta (&prop, dims);

  input.size = sizeof (float) * 4;
  input.data = g_malloc0 (input.size);
  output.data = NULL;
  output.size = 0;

  EXPECT_NE (sp->invoke (NULL, &prop, data, &input, &output), 0)
      << "An input buffer smaller than the requested shape was accepted.";

  g_free (input.data);

  /** and the other way round. 36 B is not 4 floats times any batch, so it
   *  cannot be mistaken for a shape the model would accept */
  input.size = sizeof (float) * 4 * 2 + 4;
  input.data = g_malloc0 (input.size);

  EXPECT_NE (sp->invoke (NULL, &prop, data, &input, &output), 0)
      << "An input buffer larger than the requested shape was accepted.";

  g_free (input.data);
  g_free (output.data);
  gst_tensors_info_free (&prop.input_meta);
  gst_tensors_info_free (&prop.output_meta);
  sp->close (&prop, &data);
}

/**
 * @brief Negative case: a dynamic invoke may not change the number of input
 * tensors; it must fail before ever touching the input buffer.
 */
TEST (nnstreamerFilterLiteRT, dynamicInvokeTensorCountChange_n)
{
  int ret;
  void *data = NULL;
  GstTensorMemory input[2], output[2];
  g_autofree gchar *model_file = NULL;

  ASSERT_TRUE (_GetModelFilePath (&model_file, 4));

  const gchar *model_files[] = { model_file, NULL };
  const GstTensorFilterFramework *sp = nnstreamer_filter_find ("litert");
  ASSERT_TRUE (sp != nullptr);

  GstTensorFilterProperties prop;
  _SetFilterProp (&prop, "litert", model_files);
  prop.invoke_dynamic = 1;

  ret = sp->open (&prop, &data);
  ASSERT_EQ (ret, 0);

  gst_tensors_info_free (&prop.input_meta);
  gst_tensors_info_init (&prop.input_meta);
  prop.input_meta.num_tensors = 2; /* the model has exactly one input tensor */
  prop.input_meta.info[0].type = _NNS_FLOAT32;
  prop.input_meta.info[0].dimension[0] = 4;
  prop.input_meta.info[0].dimension[1] = 1;
  prop.input_meta.info[1].type = _NNS_FLOAT32;
  prop.input_meta.info[1].dimension[0] = 4;
  prop.input_meta.info[1].dimension[1] = 1;

  input[0].size = input[1].size = sizeof (gfloat) * 4;
  input[0].data = g_malloc0 (input[0].size);
  input[1].data = g_malloc0 (input[1].size);
  output[0].size = output[1].size = 0;
  output[0].data = output[1].data = NULL;

  ret = sp->invoke (NULL, &prop, data, input, output);
  EXPECT_NE (ret, 0) << "A dynamic invoke changing the input tensor count was accepted.";

  g_free (input[0].data);
  g_free (input[1].data);
  g_free (output[0].data);
  g_free (output[1].data);
  gst_tensors_info_free (&prop.input_meta);
  gst_tensors_info_free (&prop.output_meta);
  sp->close (&prop, &data);
}

/**
 * @brief Positive case, regression: the same dynamic-capable model still
 * works through the ordinary (non-dynamic) invoke path, at its default
 * (batch = 1) compiled shape, with the caller allocating the output buffer.
 */
TEST (nnstreamerFilterLiteRT, dynamicInvokeStaticPathUnaffected)
{
  int ret;
  void *data = NULL;
  GstTensorMemory input, output;
  g_autofree gchar *model_file = NULL;

  ASSERT_TRUE (_GetModelFilePath (&model_file, 4));

  const gchar *model_files[] = { model_file, NULL };
  const GstTensorFilterFramework *sp = nnstreamer_filter_find ("litert");
  ASSERT_TRUE (sp != nullptr);

  GstTensorFilterProperties prop;
  _SetFilterProp (&prop, "litert", model_files); /* invoke_dynamic defaults to 0 */

  input.size = sizeof (gfloat) * 4;
  output.size = sizeof (gfloat) * 4;
  input.data = g_malloc (input.size);
  output.data = g_malloc (output.size);
  for (guint i = 0; i < 4; ++i)
    ((gfloat *) input.data)[i] = (gfloat) i + 0.5f;

  ret = sp->open (&prop, &data);
  ASSERT_EQ (ret, 0);

  ret = sp->invoke (NULL, &prop, data, &input, &output);
  EXPECT_EQ (ret, 0);

  for (guint i = 0; i < 4; ++i)
    EXPECT_FLOAT_EQ (((gfloat *) output.data)[i], ((gfloat *) input.data)[i] + 1.0f);

  g_free (input.data);
  g_free (output.data);
  sp->close (&prop, &data);
}

/**
 * @brief Main gtest
 */
int
main (int argc, char **argv)
{
  int result = -1;

  try {
    testing::InitGoogleTest (&argc, argv);
  } catch (...) {
    g_warning ("catch 'testing::internal::<unnamed>::ClassUniqueToAlwaysTrue'");
  }

  gst_init (&argc, &argv);

  try {
    result = RUN_ALL_TESTS ();
  } catch (...) {
    g_warning ("catch `testing::internal::GoogleTestFailureException`");
  }

  return result;
}
