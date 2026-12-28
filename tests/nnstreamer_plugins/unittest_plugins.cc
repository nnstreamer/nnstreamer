/**
 * @file	unittest_plugins.cc
 * @date	7 November 2018
 * @brief	Unit test for nnstreamer plugins. (testcases to check data conversion or buffer transfer)
 * @see		https://github.com/nnstreamer/nnstreamer
 * @author	Jaeyun Jung <jy1210.jung@samsung.com>
 * @bug		No known bugs.
 */

#include <gtest/gtest.h>
#include <glib/gstdio.h>
#include <gst/check/gstcheck.h>
#include <gst/check/gstharness.h>
#include <gst/check/gsttestclock.h>
#include <gst/gst.h>
#include <nnstreamer_conf.h>
#include <nnstreamer_cppplugin_api_filter.hh>
#include <nnstreamer_plugin_api_converter.h>
#include <nnstreamer_plugin_api_decoder.h>
#include <nnstreamer_plugin_api_filter.h>
#include <nnstreamer_subplugin.h>
#include <nnstreamer_util.h>
#include <string.h>
#include <sys/mman.h>
#include <tensor_common.h>
#include <tensor_converter_custom.h>
#include <tensor_decoder_custom.h>
#include <tensor_meta.h>
#include <unistd.h>

#include "../gst/nnstreamer/elements/gsttensor_sparseutil.h"
#include "../gst/nnstreamer/elements/gsttensor_transform.h"
#include "../unittest_util.h"

#if defined(ENABLE_TENSORFLOW_LITE) || defined(ENABLE_TENSORFLOW2_LITE)
#define TEST_REQUIRE_TFLITE(Case, Name) TEST (Case, Name)
#else
#define TEST_REQUIRE_TFLITE(Case, Name) TEST (Case, DISABLED_##Name)
#endif

/**
 * @brief Macro for default value of the transform's 'acceleration' property
 */
#ifdef HAVE_ORC
#define DEFAULT_VAL_PROP_ACCELERATION TRUE
#else
#define DEFAULT_VAL_PROP_ACCELERATION FALSE
#endif

#define str(s) #s
#define TEST_TRANSFORM_TYPECAST(                                               \
    name, num_bufs, size, from_t, from_nns_t, to_t, str_to_t, to_nns_t, accel) \
  TEST (testTensorTransform, name)                                             \
  {                                                                            \
    const guint num_buffers = num_bufs;                                        \
    const guint array_size = size;                                             \
                                                                               \
    GstHarness *h;                                                             \
    GstBuffer *in_buf, *out_buf;                                               \
    GstTensorsConfig config;                                                   \
    GstMemory *mem;                                                            \
    GstMapInfo info;                                                           \
    guint i, b;                                                                \
    gsize data_in_size, data_out_size;                                         \
                                                                               \
    h = gst_harness_new ("tensor_transform");                                  \
                                                                               \
    g_object_set (h->element, "mode", GTT_TYPECAST, "option", str_to_t, NULL); \
    g_object_set (h->element, "acceleration", (gboolean) accel, NULL);         \
    /** input tensor info */                                                   \
    gst_tensors_config_init (&config);                                         \
    config.info.num_tensors = 1U;                                              \
    config.info.info[0].type = from_nns_t;                                     \
    gst_tensor_parse_dimension (str (size), config.info.info[0].dimension);    \
    config.rate_n = 0;                                                         \
    config.rate_d = 1;                                                         \
                                                                               \
    gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));      \
    data_in_size = gst_tensors_info_get_size (&config.info, 0);                \
                                                                               \
    config.info.info[0].type = to_nns_t;                                       \
    data_out_size = gst_tensors_info_get_size (&config.info, 0);               \
                                                                               \
    /** push buffers */                                                        \
    for (b = 0; b < num_buffers; b++) {                                        \
      /** set input buffer */                                                  \
      in_buf = gst_harness_create_buffer (h, data_in_size);                    \
                                                                               \
      mem = gst_buffer_peek_memory (in_buf, 0);                                \
      ASSERT_TRUE (gst_memory_map (mem, &info, GST_MAP_WRITE));                \
                                                                               \
      for (i = 0; i < array_size; i++) {                                       \
        from_t value = (i + 1) * (b + 1);                                      \
        ((from_t *) info.data)[i] = value;                                     \
      }                                                                        \
                                                                               \
      gst_memory_unmap (mem, &info);                                           \
                                                                               \
      EXPECT_EQ (gst_harness_push (h, in_buf), GST_FLOW_OK);                   \
                                                                               \
      /** get output buffer */                                                 \
      out_buf = gst_harness_pull (h);                                          \
                                                                               \
      ASSERT_TRUE (out_buf != NULL);                                           \
      ASSERT_EQ (gst_buffer_n_memory (out_buf), 1U);                           \
      ASSERT_EQ (gst_buffer_get_size (out_buf), data_out_size);                \
                                                                               \
      mem = gst_buffer_peek_memory (out_buf, 0);                               \
      ASSERT_TRUE (gst_memory_map (mem, &info, GST_MAP_READ));                 \
                                                                               \
      for (i = 0; i < array_size; i++) {                                       \
        to_t expected = (i + 1) * (b + 1);                                     \
        EXPECT_EQ (((to_t *) info.data)[i], expected);                         \
      }                                                                        \
                                                                               \
      gst_memory_unmap (mem, &info);                                           \
      gst_buffer_unref (out_buf);                                              \
    }                                                                          \
    EXPECT_EQ (gst_harness_buffers_received (h), num_buffers);                 \
    gst_harness_teardown (h);                                                  \
  }

#define GET_MODEL_PATH(model_name)                                      \
  do {                                                                  \
    const gchar *root_path = g_getenv ("NNSTREAMER_SOURCE_ROOT_PATH");  \
                                                                        \
    if (root_path == NULL)                                              \
      root_path = "..";                                                 \
                                                                        \
    test_model = g_build_filename (                                     \
        root_path, "tests", "test_models", "models", model_name, NULL); \
    ASSERT_TRUE (g_file_test (test_model, G_FILE_TEST_EXISTS));         \
  } while (0)

/**
 * @brief Macro for tensor filter auto option test
 */
#define TEST_TENSOR_FILTER_AUTO_OPTION_P(gstpipe, fw_name)       \
  do {                                                           \
    GstElement *filter;                                          \
    gchar *prop_string;                                          \
                                                                 \
    filter = gst_bin_get_by_name (GST_BIN (gstpipe), "tfilter"); \
    EXPECT_NE (filter, nullptr);                                 \
    g_object_get (filter, "framework", &prop_string, NULL);      \
    EXPECT_STREQ (prop_string, fw_name);                         \
                                                                 \
    g_free (prop_string);                                        \
    gst_object_unref (filter);                                   \
  } while (0)

/**
 * @brief Macro for check erroneous pipeline
 */
#define TEST_TENSOR_FILTER_AUTO_OPTION_N(gstpipe, fw_name)                  \
  do {                                                                      \
    GstStateChangeReturn ret;                                               \
                                                                            \
    if (fw_name) {                                                          \
      GstElement *filter;                                                   \
      gchar *prop_string;                                                   \
      filter = gst_bin_get_by_name (GST_BIN (gstpipe), "tfilter");          \
      EXPECT_NE (filter, nullptr);                                          \
      g_object_get (filter, "framework", &prop_string, NULL);               \
      EXPECT_STREQ (prop_string, fw_name);                                  \
      g_free (prop_string);                                                 \
      gst_object_unref (filter);                                            \
    }                                                                       \
    gst_element_set_state (gstpipe, GST_STATE_PLAYING);                     \
    g_usleep (100000);                                                      \
    ret = gst_element_get_state (gstpipe, NULL, NULL, GST_CLOCK_TIME_NONE); \
    EXPECT_TRUE (ret == GST_STATE_CHANGE_FAILURE);                          \
                                                                            \
  } while (0)

#define wait_for_element_state(element, state)                                  \
  do {                                                                          \
    GstState cur_state = GST_STATE_VOID_PENDING;                                \
    GstStateChangeReturn ret;                                                   \
    gint counter = 0;                                                           \
    ret = gst_element_set_state (element, state);                               \
    EXPECT_TRUE (ret != GST_STATE_CHANGE_FAILURE);                              \
    while (cur_state != state && counter < 20) {                                \
      g_usleep (50000);                                                         \
      counter++;                                                                \
      ret = gst_element_get_state (element, &cur_state, NULL, 5 * GST_MSECOND); \
      EXPECT_TRUE (ret != GST_STATE_CHANGE_FAILURE);                            \
    }                                                                           \
    EXPECT_TRUE (cur_state == state);                                           \
    g_usleep (50000);                                                           \
  } while (0)

/**
 * @brief wait for output buffer on GstHarness sinkpad.
 */
static guint
_harness_wait_for_output_buffer (GstHarness *h, guint expected)
{
  guint received, count;

  received = count = 0;
  do {
    g_usleep (100000);
    received = gst_harness_buffers_received (h);
    count++;
  } while (received < expected && count < 30);

  return received;
}

/**
 * @brief Log function collecting messages of the tensor_transform category
 */
static void
_collect_transform_log (GstDebugCategory *category, GstDebugLevel level,
    const gchar *file, const gchar *function, gint line, GObject *object,
    GstDebugMessage *message, gpointer user_data)
{
  GString *log = (GString *) user_data;

  UNUSED (level);
  UNUSED (file);
  UNUSED (function);
  UNUSED (line);
  UNUSED (object);

  if (g_strcmp0 (gst_debug_category_get_name (category), "tensor_transform") == 0) {
    g_string_append (log, gst_debug_message_get (message));
    g_string_append (log, "\n");
  }
}

/**
 * @brief Test for setting/getting properties of tensor_transform
 */
TEST (testTensorTransform, properties01)
{
  const gboolean default_silent = TRUE;
  const gboolean default_accl = DEFAULT_VAL_PROP_ACCELERATION;
  const gint default_mode = GTT_TYPECAST; /* typecast */
  const gchar default_option[] = "uint32";
  gchar *str_launch_line;
  gint res_mode;
  gchar *res_option = NULL;
  gboolean silent, res_silent;
  gboolean accl;
  GstHarness *hrnss;
  GstElement *transform;

  hrnss = gst_harness_new_empty ();
  ASSERT_TRUE (hrnss != NULL);

  str_launch_line = g_strdup_printf (
      "tensor_transform mode=%d option=%s", default_mode, default_option);
  gst_harness_add_parse (hrnss, str_launch_line);
  g_free (str_launch_line);
  transform = gst_harness_find_element (hrnss, "tensor_transform");
  ASSERT_TRUE (transform != NULL);

  /** default silent is TRUE */
  g_object_get (transform, "silent", &silent, NULL);
  EXPECT_EQ (default_silent, silent);

  g_object_set (transform, "silent", !default_silent, NULL);
  g_object_get (transform, "silent", &res_silent, NULL);
  /** expect FALSE, which is !default_silent */
  EXPECT_FALSE (res_silent);

  /**
   * If HAVE_ORC is set, default acceleration is TRUE.
   * Otherwise the default value is FALSE.
   */
  g_object_get (transform, "acceleration", &accl, NULL);
  EXPECT_EQ (default_accl, accl);

#ifdef HAVE_ORC
  g_object_set (transform, "acceleration", !default_accl, NULL);
  g_object_get (transform, "acceleration", &accl, NULL);
  /** expect FALSE, which is !default_accl */
  EXPECT_FALSE (accl);
#endif

  /** We do not need to test setting properties for 'mode' and 'option' */
  g_object_get (transform, "mode", &res_mode, NULL);
  EXPECT_EQ (default_mode, res_mode);

  g_object_get (transform, "option", &res_option, NULL);
  EXPECT_STREQ (default_option, res_option);
  g_free (res_option);

  g_object_unref (transform);
  gst_harness_teardown (hrnss);
}

/**
 * @brief Test for setting the 'apply' property of tensor_transform
 */
TEST (testTensorTransform, applyProperty)
{
  GstHarness *h;
  gchar *str = NULL;

  h = gst_harness_new ("tensor_transform");

  g_object_get (h->element, "apply", &str, NULL);
  EXPECT_STREQ (str, "");
  g_free (str);

  g_object_set (h->element, "apply", "1,2", NULL);
  g_object_get (h->element, "apply", &str, NULL);
  EXPECT_STREQ (str, "1,2");
  g_free (str);

  /* setting the property again replaces the old list */
  g_object_set (h->element, "apply", "3", NULL);
  g_object_get (h->element, "apply", &str, NULL);
  EXPECT_STREQ (str, "3");
  g_free (str);

  gst_harness_teardown (h);
}

/**
 * @brief Test for setting the 'apply' property of tensor_transform with invalid value
 */
TEST (testTensorTransform, applyPropertyInvalid_n)
{
  GstHarness *h;
  gchar *str = NULL;

  h = gst_harness_new ("tensor_transform");

  const gchar *invalid[] = { "1,invalid,3", "invalid", "1x", "0,1,", ",1", "-1",
    "+1", "0x1", "1 2", "2147483648", "4294967297", "99999999999999999999", NULL };
  guint i;

  /* a refused value keeps the previous one, here the default */
  g_object_set (h->element, "apply", "invalid", NULL);
  g_object_get (h->element, "apply", &str, NULL);
  EXPECT_STREQ (str, "");
  g_free (str);

  g_object_set (h->element, "apply", "0,2", NULL);

  for (i = 0; invalid[i] != NULL; i++) {
    g_object_set (h->element, "apply", invalid[i], NULL);
    g_object_get (h->element, "apply", &str, NULL);
    EXPECT_STREQ (str, "0,2") << invalid[i];
    g_free (str);
  }

  g_object_set (h->element, "apply", NULL, NULL);
  g_object_get (h->element, "apply", &str, NULL);
  EXPECT_STREQ (str, "0,2");
  g_free (str);

  /* a refused value does not block the next one */
  g_object_set (h->element, "apply", "1", NULL);
  g_object_get (h->element, "apply", &str, NULL);
  EXPECT_STREQ (str, "1");
  g_free (str);

  gst_harness_teardown (h);
}

/**
 * @brief Test that the 'apply' property accepts the bounds of an index, blanks around it and an empty value
 */
TEST (testTensorTransform, applyPropertyBounds)
{
  GstHarness *h;
  gchar *str = NULL;

  h = gst_harness_new ("tensor_transform");

  g_object_set (h->element, "apply", " 2 , 0 ", NULL);
  g_object_get (h->element, "apply", &str, NULL);
  EXPECT_STREQ (str, "2,0");
  g_free (str);

  g_object_set (h->element, "apply", "2147483647,007", NULL);
  g_object_get (h->element, "apply", &str, NULL);
  EXPECT_STREQ (str, "2147483647,7");
  g_free (str);

  g_object_set (h->element, "apply", "", NULL);
  g_object_get (h->element, "apply", &str, NULL);
  EXPECT_STREQ (str, "");
  g_free (str);

  gst_harness_teardown (h);
}

/**
 * @brief Test for changing the 'apply' property between the buffers
 */
TEST (testTensorTransform, applyChangedWhileStreaming)
{
  const guint num_tensors = 2U;
  const guint array_size = 64U;
  const gchar *apply_values[] = { "1", "invalid", "0", "" };
  /* the operator is applied to the tensor selected by each value above: a refused value keeps the selection, an empty one selects all */
  const gboolean applied[4][2]
      = { { FALSE, TRUE }, { FALSE, TRUE }, { TRUE, FALSE }, { TRUE, TRUE } };

  GstHarness *h;
  GstBuffer *in_buf, *out_buf;
  GstTensorsConfig config;
  GstTensorInfo *_info;
  GstMemory *mem;
  GstMapInfo map;
  guint i, j, p;
  gsize dsize;
  float *_data;

  h = gst_harness_new ("tensor_transform");

  g_object_set (h->element, "mode", GTT_ARITHMETIC, "option", "add:1", NULL);

  gst_tensors_config_init (&config);
  config.info.num_tensors = num_tensors;
  config.rate_n = 0;
  config.rate_d = 1;

  for (i = 0; i < num_tensors; i++) {
    _info = gst_tensors_info_get_nth_info (&config.info, i);
    _info->type = _NNS_FLOAT32;
    gst_tensor_parse_dimension ("64", _info->dimension);
  }

  dsize = gst_tensors_info_get_size (&config.info, 0);
  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));

  for (p = 0; p < G_N_ELEMENTS (apply_values); p++) {
    g_object_set (h->element, "apply", apply_values[p], NULL);

    /* set input buffer */
    in_buf = gst_buffer_new ();

    for (i = 0; i < num_tensors; i++) {
      mem = gst_allocator_alloc (NULL, dsize, NULL);
      ASSERT_TRUE (gst_memory_map (mem, &map, GST_MAP_WRITE));

      _data = (float *) map.data;
      for (j = 0; j < array_size; j++)
        _data[j] = (float) (i * 100 + j);

      gst_memory_unmap (mem, &map);
      ASSERT_TRUE (gst_tensor_buffer_append_memory (
          in_buf, mem, gst_tensors_info_get_nth_info (&config.info, i)));
    }

    EXPECT_EQ (gst_harness_push (h, in_buf), GST_FLOW_OK);

    /* get output buffer */
    out_buf = gst_harness_pull (h);

    ASSERT_TRUE (out_buf != NULL);
    ASSERT_EQ (gst_tensor_buffer_get_count (out_buf), num_tensors);

    for (i = 0; i < num_tensors; i++) {
      float diff = applied[p][i] ? 1.0f : 0.0f;

      mem = gst_tensor_buffer_get_nth_memory (out_buf, i);
      ASSERT_TRUE (mem != NULL);
      ASSERT_TRUE (gst_memory_map (mem, &map, GST_MAP_READ));
      ASSERT_EQ (map.size, dsize);

      _data = (float *) map.data;
      for (j = 0; j < array_size; j++)
        EXPECT_FLOAT_EQ (_data[j], (float) (i * 100 + j) + diff);

      gst_memory_unmap (mem, &map);
      gst_memory_unref (mem);
    }

    gst_buffer_unref (out_buf);
  }

  gst_tensors_config_free (&config);
  gst_harness_teardown (h);
}

/**
 * @brief Test for invalid properties of tensor_transform
 */
TEST (testTensorTransform, properties02_n)
{
  GstHarness *h;
  gchar *str = NULL;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  /* invalid option (unknown mode) */
  g_object_set (h->element, "mode", "unknown", NULL);

  g_object_get (h->element, "option", &str, NULL);
  EXPECT_TRUE (str == NULL);

  gst_harness_teardown (h);
}

/**
 * @brief Test for invalid properties of tensor_transform
 */
TEST (testTensorTransform, dimchgProperties0_n)
{
  GstHarness *h;
  gchar *str = NULL;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  /* It should be in the form of ^([0-9]|1[0-5]):([0-9]|1[0-5]) */
  g_object_set (h->element, "mode", GTT_DIMCHG, "option", "20:21", NULL);

  g_object_get (h->element, "option", &str, NULL);
  EXPECT_TRUE (str == NULL);

  gst_harness_teardown (h);
}

/**
 * @brief Test for invalid properties of tensor_transform
 */
TEST (testTensorTransform, dimchgProperties1_n)
{
  GstHarness *h;
  gchar *str = NULL;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  /* It should be in the form of ^([0-9]|1[0-5]):([0-9]|1[0-5]) */
  g_object_set (h->element, "mode", GTT_DIMCHG, "option", "1,2", NULL);

  g_object_get (h->element, "option", &str, NULL);
  EXPECT_TRUE (str == NULL);

  gst_harness_teardown (h);
}

/**
 * @brief Test for invalid properties of tensor_transform
 */
TEST (testTensorTransform, dimchgProperties2_n)
{
  GstHarness *h;
  gchar *str = NULL;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  /* Option is not given */
  g_object_set (h->element, "mode", GTT_DIMCHG, NULL);

  g_object_get (h->element, "option", &str, NULL);
  EXPECT_TRUE (str == NULL);

  gst_harness_teardown (h);
}

/**
 * @brief Test for invalid properties of tensor_transform
 */
TEST (testTensorTransform, dimchgProperties3_n)
{
  GstHarness *h;
  gchar *str = NULL;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  /* It should be in the form of ^([0-9]|1[0-5]):([0-9]|1[0-5]) */
  g_object_set (h->element, "mode", GTT_DIMCHG, "option", "0:2,1:3", NULL);

  g_object_get (h->element, "option", &str, NULL);
  EXPECT_TRUE (str == NULL);

  gst_harness_teardown (h);
}

/**
 * @brief Test for invalid properties of tensor_transform
 */
TEST (testTensorTransform, arithmeticProperties0_n)
{
  GstHarness *h;
  gchar *str = NULL;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  /* It should be in the form of [typecast:TYPE,]add|mul|div:NUMBER..., */
  g_object_set (h->element, "mode", GTT_ARITHMETIC, "option", "typecast", NULL);
  g_object_get (h->element, "option", &str, NULL);
  EXPECT_TRUE (str == NULL);

  gst_harness_teardown (h);
}

/**
 * @brief Test for invalid properties of tensor_transform
 */
TEST (testTensorTransform, arithmeticProperties1_n)
{
  GstHarness *h;
  gchar *str = NULL;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  /* It should be in the form of [typecast:TYPE,]add|mul|div:NUMBER..., */
  g_object_set (h->element, "mode", GTT_ARITHMETIC, "option", "typecast:unknown", NULL);
  g_object_get (h->element, "option", &str, NULL);
  EXPECT_TRUE (str == NULL);

  gst_harness_teardown (h);
}

/**
 * @brief Test for invalid properties of tensor_transform
 */
TEST (testTensorTransform, arithmeticProperties2_n)
{
  GstHarness *h;
  gchar *str = NULL;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  /* It should be in the form of [typecast:TYPE,]add|mul|div:NUMBER..., */
  g_object_set (h->element, "mode", GTT_ARITHMETIC, "option", "typecast:char", NULL);
  g_object_get (h->element, "option", &str, NULL);
  EXPECT_TRUE (str == NULL);

  gst_harness_teardown (h);
}

/**
 * @brief Test for invalid properties of tensor_transform
 */
TEST (testTensorTransform, arithmeticProperties3_n)
{
  GstHarness *h;
  gchar *str = NULL;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  /* It should be in the form of [typecast:TYPE,]add|mul|div:NUMBER..., */
  g_object_set (h->element, "mode", GTT_ARITHMETIC, "option", "typecast:double", NULL);
  g_object_get (h->element, "option", &str, NULL);
  EXPECT_TRUE (str == NULL);

  gst_harness_teardown (h);
}

/**
 * @brief Test for invalid properties of tensor_transform
 */
TEST (testTensorTransform, arithmeticProperties4_n)
{
  GstHarness *h;
  gchar *str = NULL;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  /* It should be in the form of [typecast:TYPE,]add|mul|div:NUMBER..., */
  g_object_set (h->element, "mode", "typecast:int8", NULL);
  g_object_get (h->element, "option", &str, NULL);
  EXPECT_TRUE (str == NULL);

  gst_harness_teardown (h);
}

/**
 * @brief Test for invalid properties of tensor_transform
 */
TEST (testTensorTransform, arithmeticProperties5_n)
{
  GstHarness *h;
  gchar *str = NULL;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  /* It should be in the form of [typecast:TYPE,]add|mul|div:NUMBER..., */
  g_object_set (h->element, "mode", GTT_ARITHMETIC, "option", "add:0xF", NULL);
  g_object_get (h->element, "option", &str, NULL);
  EXPECT_TRUE (str == NULL);

  gst_harness_teardown (h);
}

/**
 * @brief Test for invalid properties of tensor_transform
 */
TEST (testTensorTransform, arithmeticProperties6_n)
{
  GstHarness *h;
  gchar *str = NULL;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  /* It should be in the form of [typecast:TYPE,]add|mul|div:NUMBER..., */
  g_object_set (h->element, "mode", GTT_ARITHMETIC, "option", "add:1U", NULL);
  g_object_get (h->element, "option", &str, NULL);
  EXPECT_TRUE (str == NULL);

  gst_harness_teardown (h);
}

/**
 * @brief Test for invalid properties of tensor_transform
 */
TEST (testTensorTransform, arithmeticProperties7_n)
{
  GstHarness *h;
  gchar *str = NULL;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  /* It should be in the form of [typecast:TYPE,]add|mul|div:NUMBER..., */
  g_object_set (h->element, "mode", GTT_ARITHMETIC, "option", "+2", NULL);
  g_object_get (h->element, "option", &str, NULL);
  EXPECT_TRUE (str == NULL);

  gst_harness_teardown (h);
}

/**
 * @brief Test for invalid properties of tensor_transform
 */
TEST (testTensorTransform, arithmeticProperties8_n)
{
  GstHarness *h;
  gchar *str = NULL;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  /* It should be in the form of [typecast:TYPE,]add|mul|div:NUMBER..., */
  g_object_set (h->element, "mode", GTT_ARITHMETIC, "option", "*2", NULL);
  g_object_get (h->element, "option", &str, NULL);
  EXPECT_TRUE (str == NULL);

  gst_harness_teardown (h);
}

/**
 * @brief Test for invalid properties of tensor_transform
 */
TEST (testTensorTransform, arithmeticProperties9_n)
{
  GstHarness *h;
  gchar *str = NULL;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  /* It should be in the form of [typecast:TYPE,]add|mul|div:NUMBER..., */
  g_object_set (h->element, "mode", GTT_ARITHMETIC, "option", "/2", NULL);
  g_object_get (h->element, "option", &str, NULL);
  EXPECT_TRUE (str == NULL);

  gst_harness_teardown (h);
}

/**
 * @brief Test for invalid properties of tensor_transform
 */
TEST (testTensorTransform, arithmeticProperties10_n)
{
  GstHarness *h;
  gchar *str = NULL;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  /* It should be in the form of [typecast:TYPE,]add|mul|div:NUMBER..., */
  g_object_set (h->element, "mode", GTT_ARITHMETIC, "option", "max", NULL);
  g_object_get (h->element, "option", &str, NULL);
  EXPECT_TRUE (str == NULL);

  gst_harness_teardown (h);
}

/**
 * @brief Test for invalid properties of tensor_transform
 */
TEST (testTensorTransform, arithmeticProperties11_n)
{
  GstHarness *h;
  gchar *str = NULL;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  /* Option is not given */
  g_object_set (h->element, "mode", GTT_ARITHMETIC, NULL);
  g_object_get (h->element, "option", &str, NULL);
  EXPECT_TRUE (str == NULL);

  gst_harness_teardown (h);
}

/**
 * @brief Test for invalid properties of tensor_transform
 */
TEST (testTensorTransform, arithmeticProperties12_n)
{
  GstHarness *h;
  gchar *str = NULL;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  g_object_set (h->element, "mode", GTT_ARITHMETIC, "option", "per-channel:false", NULL);
  g_object_get (h->element, "option", &str, NULL);
  EXPECT_TRUE (str == NULL);

  gst_harness_teardown (h);
}

/**
 * @brief Test for invalid properties of tensor_transform
 */
TEST (testTensorTransform, arithmeticProperties13_n)
{
  GstHarness *h;
  gchar *str = NULL;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  g_object_set (h->element, "mode", GTT_ARITHMETIC, "option",
      "per-channel:invalid,add:1@2", NULL);
  g_object_get (h->element, "option", &str, NULL);
  EXPECT_TRUE (str == NULL);

  gst_harness_teardown (h);
}

/**
 * @brief Test for invalid properties of tensor_transform
 */
TEST (testTensorTransform, transposeProperties0_n)
{
  GstHarness *h;
  gchar *str = NULL;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  /* It should be in the form of NEW_IDX_DIM0:NEW_IDX_DIM1:NEW_IDX_DIM2:3 */
  g_object_set (h->element, "mode", GTT_TRANSPOSE, "option", "5:2:4:3", NULL);

  g_object_get (h->element, "option", &str, NULL);
  EXPECT_TRUE (str == NULL);

  gst_harness_teardown (h);
}

/**
 * @brief Test for invalid properties of tensor_transform
 */
TEST (testTensorTransform, transposeProperties1_n)
{
  GstHarness *h;
  gchar *str = NULL;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  /* It should be in the form of NEW_IDX_DIM0:NEW_IDX_DIM1:NEW_IDX_DIM2:3 */
  g_object_set (h->element, "mode", GTT_TRANSPOSE, "option", "2:3:1:0", NULL);

  g_object_get (h->element, "option", &str, NULL);
  EXPECT_TRUE (str == NULL);

  gst_harness_teardown (h);
}

/**
 * @brief Test for invalid properties of tensor_transform
 */
TEST (testTensorTransform, transposeProperties2_n)
{
  GstHarness *h;
  gchar *str = NULL;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  /* It should be in the form of NEW_IDX_DIM0:NEW_IDX_DIM1:NEW_IDX_DIM2:3 */
  g_object_set (h->element, "mode", GTT_TRANSPOSE, "option", "0:3", NULL);

  g_object_get (h->element, "option", &str, NULL);
  EXPECT_TRUE (str == NULL);

  gst_harness_teardown (h);
}

/**
 * @brief Test for invalid properties of tensor_transform
 */
TEST (testTensorTransform, transposeProperties3_n)
{
  GstHarness *h;
  gchar *str = NULL;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  /* Option is not given */
  g_object_set (h->element, "mode", GTT_TRANSPOSE, NULL);

  g_object_get (h->element, "option", &str, NULL);
  EXPECT_TRUE (str == NULL);

  gst_harness_teardown (h);
}

/**
 * @brief Test for invalid properties of tensor_transform
 */
TEST (testTensorTransform, clmapProperties0_n)
{
  GstHarness *h;
  gchar *str = NULL;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  /* it should be in the form of [CLAMP_MIN:CLAMP_MAX] */
  g_object_set (h->element, "mode", GTT_CLAMP, "option", "50:20", NULL);

  g_object_get (h->element, "option", &str, NULL);
  EXPECT_TRUE (str == NULL);

  gst_harness_teardown (h);
}

/**
 * @brief Test for invalid properties of tensor_transform
 */
TEST (testTensorTransform, clmapProperties1_n)
{
  GstHarness *h;
  gchar *str = NULL;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  /* it should be in the form of [CLAMP_MIN:CLAMP_MAX] */
  g_object_set (h->element, "mode", GTT_CLAMP, "option", "+-1", NULL);

  g_object_get (h->element, "option", &str, NULL);
  EXPECT_TRUE (str == NULL);

  gst_harness_teardown (h);
}

/**
 * @brief Test for invalid properties of tensor_transform
 */
TEST (testTensorTransform, clmapProperties2_n)
{
  GstHarness *h;
  gchar *str = NULL;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  /* it should be in the form of [CLAMP_MIN:CLAMP_MAX] */
  g_object_set (h->element, "mode", GTT_CLAMP, "option", "+1:-2", NULL);

  g_object_get (h->element, "option", &str, NULL);
  EXPECT_TRUE (str == NULL);

  gst_harness_teardown (h);
}

/**
 * @brief Test for invalid properties of tensor_transform
 */
TEST (testTensorTransform, clmapProperties3_n)
{
  GstHarness *h;
  gchar *str = NULL;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  /* overflow case */
  g_object_set (h->element, "mode", GTT_CLAMP, "option", "1:1.7e309", NULL);

  g_object_get (h->element, "option", &str, NULL);
  EXPECT_TRUE (str == NULL);

  gst_harness_teardown (h);
}

/**
 * @brief Test for invalid properties of tensor_transform
 */
TEST (testTensorTransform, clmapProperties4_n)
{
  GstHarness *h;
  gchar *str = NULL;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  /* underflow case */
  g_object_set (h->element, "mode", GTT_CLAMP, "option", "-1.7e309:1", NULL);

  g_object_get (h->element, "option", &str, NULL);
  EXPECT_TRUE (str == NULL);

  gst_harness_teardown (h);
}

/**
 * @brief Test for invalid properties of tensor_transform
 */
TEST (testTensorTransform, clmapProperties5_n)
{
  GstHarness *h;
  gchar *str = NULL;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  /* Option is not given */
  g_object_set (h->element, "mode", GTT_CLAMP, NULL);

  g_object_get (h->element, "option", &str, NULL);
  EXPECT_TRUE (str == NULL);

  gst_harness_teardown (h);
}

/**
 * @brief Test for invalid properties of tensor_transform
 */
TEST (testTensorTransform, standProperties0_n)
{
  GstHarness *h;
  gchar *str = NULL;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  /* invalid option (stand mode) */
  g_object_set (h->element, "mode", GTT_STAND, "option", "invalid", NULL);

  g_object_get (h->element, "option", &str, NULL);
  EXPECT_TRUE (str == NULL);

  gst_harness_teardown (h);
}

/**
 * @brief Test for invalid properties of tensor_transform
 */
TEST (testTensorTransform, standProperties1_n)
{
  GstHarness *h;
  gchar *str = NULL;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  /* It should be in the form of (default|dc-average)[:TYPE][,per-channel:(false|true)] */
  g_object_set (h->element, "mode", GTT_STAND, "option", "dc-average:unknown", NULL);

  g_object_get (h->element, "option", &str, NULL);
  EXPECT_TRUE (str == NULL);

  gst_harness_teardown (h);
}

/**
 * @brief Test for invalid properties of tensor_transform
 */
TEST (testTensorTransform, standProperties2_n)
{
  GstHarness *h;
  gchar *str = NULL;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  /* It should be in the form of (default|dc-average)[:TYPE][,per-channel:(false|true)] */
  g_object_set (h->element, "mode", GTT_STAND, "option", "dc-average,per-channel", NULL);

  g_object_get (h->element, "option", &str, NULL);
  EXPECT_TRUE (str == NULL);

  gst_harness_teardown (h);
}

/**
 * @brief Test for invalid properties of tensor_transform
 */
TEST (testTensorTransform, standProperties3_n)
{
  GstHarness *h;
  gchar *str = NULL;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  /* It should be in the form of (default|dc-average)[:TYPE][,per-channel:(false|true)] */
  g_object_set (h->element, "mode", GTT_STAND, "option",
      "dc-average:uint8,per-channel:yes", NULL);

  g_object_get (h->element, "option", &str, NULL);
  EXPECT_TRUE (str == NULL);

  gst_harness_teardown (h);
}

/**
 * @brief Test for invalid properties of tensor_transform
 */
TEST (testTensorTransform, standProperties4_n)
{
  GstHarness *h;
  gchar *str = NULL;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  /* It should be in the form of (default|dc-average)[:TYPE][,per-channel:(false|true)] */
  g_object_set (h->element, "mode", GTT_STAND, "option", "dc-average:uint8,true", NULL);

  g_object_get (h->element, "option", &str, NULL);
  EXPECT_TRUE (str == NULL);

  gst_harness_teardown (h);
}

/**
 * @brief Test for invalid properties of tensor_transform
 */
TEST (testTensorTransform, standProperties5_n)
{
  GstHarness *h;
  gchar *str = NULL;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  /* Option is not given */
  g_object_set (h->element, "mode", GTT_STAND, NULL);

  g_object_get (h->element, "option", &str, NULL);
  EXPECT_TRUE (str == NULL);

  gst_harness_teardown (h);
}

/**
 * @brief Test set_caps failure when mode/option is never configured (#4103)
 */
TEST (testTensorTransform, setCapsNotConfigured_n)
{
  GstHarness *h;
  GstTensorsConfig config;
  GstBuffer *in_buf;
  GString *log;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  log = g_string_new (NULL);
  gst_debug_add_log_function (_collect_transform_log, log, NULL);
  gst_debug_set_threshold_for_name ("tensor_transform", GST_LEVEL_WARNING);

  gst_tensors_config_init (&config);
  config.info.num_tensors = 1U;
  config.info.info[0].type = _NNS_UINT8;
  gst_tensor_parse_dimension ("5", config.info.info[0].dimension);
  config.rate_n = 0;
  config.rate_d = 1;

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));

  in_buf = gst_harness_create_buffer (h, 5);
  EXPECT_EQ (gst_harness_push (h, in_buf), GST_FLOW_NOT_NEGOTIATED);

  gst_debug_remove_log_function (_collect_transform_log);
  gst_debug_unset_threshold_for_name ("tensor_transform");

#ifndef GST_DISABLE_GST_DEBUG
  EXPECT_TRUE (strstr (log->str, "Transform is not configured") != NULL);
  EXPECT_TRUE (strstr (log->str, "mode=unknown") != NULL);
#endif

  gst_harness_teardown (h);
  g_string_free (log, TRUE);
}

/**
 * @brief Test set_caps failure when mode is set without option (#4103).
 *        Before the fix, this case passed set_caps and crashed with a
 *        CRITICAL assertion on the first buffer.
 */
TEST (testTensorTransform, setCapsModeWithoutOption_n)
{
  GstHarness *h;
  GstTensorsConfig config;
  GstBuffer *in_buf;
  GString *log;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  g_object_set (h->element, "mode", GTT_TYPECAST, NULL);

  log = g_string_new (NULL);
  gst_debug_add_log_function (_collect_transform_log, log, NULL);
  gst_debug_set_threshold_for_name ("tensor_transform", GST_LEVEL_WARNING);

  gst_tensors_config_init (&config);
  config.info.num_tensors = 1U;
  config.info.info[0].type = _NNS_UINT8;
  gst_tensor_parse_dimension ("5", config.info.info[0].dimension);
  config.rate_n = 0;
  config.rate_d = 1;

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));

  in_buf = gst_harness_create_buffer (h, 5);
  EXPECT_EQ (gst_harness_push (h, in_buf), GST_FLOW_NOT_NEGOTIATED);

  gst_debug_remove_log_function (_collect_transform_log);
  gst_debug_unset_threshold_for_name ("tensor_transform");

#ifndef GST_DISABLE_GST_DEBUG
  EXPECT_TRUE (strstr (log->str, "Transform is not configured") != NULL);
  EXPECT_TRUE (strstr (log->str, "mode=typecast") != NULL);
#endif

  gst_harness_teardown (h);
  g_string_free (log, TRUE);
}

/**
 * @brief Test set_caps failure when the given option fails to parse (#4103)
 */
TEST (testTensorTransform, setCapsInvalidOption_n)
{
  GstHarness *h;
  GstTensorsConfig config;
  GstBuffer *in_buf;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  /* "casttype" is a typo of "typecast"; the option fails to parse */
  g_object_set (h->element, "mode", GTT_ARITHMETIC, "option",
      "casttype:uint64,mul:65535", NULL);

  gst_tensors_config_init (&config);
  config.info.num_tensors = 1U;
  config.info.info[0].type = _NNS_UINT8;
  gst_tensor_parse_dimension ("5", config.info.info[0].dimension);
  config.rate_n = 0;
  config.rate_d = 1;

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));

  in_buf = gst_harness_create_buffer (h, 5);
  EXPECT_EQ (gst_harness_push (h, in_buf), GST_FLOW_NOT_NEGOTIATED);

  gst_harness_teardown (h);
}

/**
 * @brief Test transform_caps warning when downstream caps are incompatible
 *        with the configured mode/option (#4103)
 */
TEST (testTensorTransform, transformCapsIncompatibleDownstream_n)
{
  GstHarness *h;
  GstTensorsConfig config;
  GstBuffer *in_buf;
  GString *log;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  g_object_set (h->element, "mode", GTT_TYPECAST, "option", "float32", NULL);

  log = g_string_new (NULL);
  gst_debug_add_log_function (_collect_transform_log, log, NULL);
  gst_debug_set_threshold_for_name ("tensor_transform", GST_LEVEL_WARNING);

  gst_harness_set_sink_caps_str (h, "other/tensors,format=static,num_tensors=1,types=uint8,"
                                    "dimensions=5:1:1:1,framerate=0/1");

  gst_tensors_config_init (&config);
  config.info.num_tensors = 1U;
  config.info.info[0].type = _NNS_UINT8;
  gst_tensor_parse_dimension ("5", config.info.info[0].dimension);
  config.rate_n = 0;
  config.rate_d = 1;

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));

  in_buf = gst_harness_create_buffer (h, 5);
  EXPECT_EQ (gst_harness_push (h, in_buf), GST_FLOW_NOT_NEGOTIATED);

  gst_debug_remove_log_function (_collect_transform_log);
  gst_debug_unset_threshold_for_name ("tensor_transform");

#ifndef GST_DISABLE_GST_DEBUG
  EXPECT_TRUE (strstr (log->str, "downstream element cannot accept") != NULL);
  EXPECT_TRUE (strstr (log->str, "option=float32") != NULL);
#endif

  gst_harness_teardown (h);
  g_string_free (log, TRUE);
}

/**
 * @brief Positive control: configuring mode/option after the harness is
 *        created and linked should still negotiate and transform (#4103)
 */
TEST (testTensorTransform, setCapsConfiguredAfterLink)
{
  GstHarness *h;
  GstTensorsConfig config;
  GstBuffer *in_buf, *out_buf;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  g_object_set (h->element, "mode", GTT_TYPECAST, "option", "float32", NULL);

  gst_harness_set_sink_caps_str (h, "other/tensors,format=static,num_tensors=1,types=float32,"
                                    "dimensions=5:1:1:1,framerate=0/1");

  gst_tensors_config_init (&config);
  config.info.num_tensors = 1U;
  config.info.info[0].type = _NNS_UINT8;
  gst_tensor_parse_dimension ("5", config.info.info[0].dimension);
  config.rate_n = 0;
  config.rate_d = 1;

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));

  in_buf = gst_harness_create_buffer (h, 5);
  EXPECT_EQ (gst_harness_push (h, in_buf), GST_FLOW_OK);

  out_buf = gst_harness_pull (h);
  ASSERT_TRUE (out_buf != NULL);
  EXPECT_EQ (gst_buffer_get_size (out_buf), 5 * sizeof (float));
  gst_buffer_unref (out_buf);

  gst_harness_teardown (h);
}

/**
 * @brief Caps negotiation through a chain of tensor_transform and
 *        tensor_filter, both of which query their peers from transform_caps.
 *        Guards against caps-query recursion between the two. The
 *        tensor_transform debug threshold is raised to WARNING because the
 *        downstream peer query in transform_caps is now skipped unless that
 *        threshold is at least WARNING, so raising it is required to
 *        actually exercise the peer-query path (#4103).
 */
TEST (testTensorTransform, negotiationChainWithFilter)
{
  const gchar *root_path = g_getenv ("NNSTREAMER_SOURCE_ROOT_PATH");
  gchar *model_file, *str_pipeline, *lib_name;
  GstElement *pipeline;
  GstBus *bus;
  GstMessage *msg;

  if (root_path == NULL)
    root_path = "..";

  lib_name = g_strdup_printf ("libnnstreamer_customfilter_passthrough_variable%s",
      NNSTREAMER_SO_FILE_EXTENSION);
  model_file = g_build_filename (
      root_path, "build", "tests", "nnstreamer_example", lib_name, NULL);
  g_free (lib_name);
  ASSERT_TRUE (g_file_test (model_file, G_FILE_TEST_EXISTS));

  gst_debug_set_threshold_for_name ("tensor_transform", GST_LEVEL_WARNING);

  str_pipeline = g_strdup_printf (
      "videotestsrc num-buffers=3 ! video/x-raw,format=RGB,width=8,height=8,framerate=30/1 ! "
      "tensor_converter ! tensor_transform mode=typecast option=float32 ! "
      "tensor_filter framework=custom model=%s ! "
      "tensor_transform mode=arithmetic option=add:1.0 ! "
      "tensor_filter framework=custom model=%s ! "
      "tensor_transform mode=typecast option=uint8 ! "
      "other/tensors,format=static,num_tensors=1,types=uint8 ! fakesink",
      model_file, model_file);
  pipeline = gst_parse_launch (str_pipeline, NULL);
  g_free (str_pipeline);
  g_free (model_file);
  ASSERT_TRUE (pipeline != nullptr);

  EXPECT_EQ (setPipelineStateSync (pipeline, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT), 0);

  bus = gst_element_get_bus (pipeline);
  msg = gst_bus_timed_pop_filtered (bus, 10 * GST_SECOND,
      (GstMessageType) (GST_MESSAGE_EOS | GST_MESSAGE_ERROR));
  ASSERT_TRUE (msg != nullptr);
  EXPECT_EQ (GST_MESSAGE_TYPE (msg), GST_MESSAGE_EOS);
  gst_message_unref (msg);
  gst_object_unref (bus);

  EXPECT_EQ (setPipelineStateSync (pipeline, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT), 0);
  gst_debug_unset_threshold_for_name ("tensor_transform");
  gst_object_unref (pipeline);
}

/**
 * @brief Test transform_caps/set_caps when mode is configured but has no
 *        option; downstream caps are the real, untransformed caps. Before
 *        the fix, transform_caps advertised padding's default dimension
 *        change and negotiation failed before set_caps ever ran, so the
 *        "not configured" message never appeared (#4103).
 */
TEST (testTensorTransform, setCapsUnconfiguredPaddingWithDownstreamCaps_n)
{
  GstHarness *h;
  GstTensorsConfig config;
  GstBuffer *in_buf;
  GString *log;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  /* Mode is set, but no option is given: filter->loaded stays FALSE. */
  g_object_set (h->element, "mode", GTT_PADDING, NULL);

  gst_harness_set_sink_caps_str (h, "other/tensors,format=static,num_tensors=1,types=uint8,"
                                    "dimensions=5:1:1:1,framerate=0/1");

  log = g_string_new (NULL);
  gst_debug_add_log_function (_collect_transform_log, log, NULL);
  gst_debug_set_threshold_for_name ("tensor_transform", GST_LEVEL_WARNING);

  gst_tensors_config_init (&config);
  config.info.num_tensors = 1U;
  config.info.info[0].type = _NNS_UINT8;
  gst_tensor_parse_dimension ("5", config.info.info[0].dimension);
  config.rate_n = 0;
  config.rate_d = 1;

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));

  in_buf = gst_harness_create_buffer (h, 5);
  EXPECT_EQ (gst_harness_push (h, in_buf), GST_FLOW_NOT_NEGOTIATED);

  gst_debug_remove_log_function (_collect_transform_log);
  gst_debug_unset_threshold_for_name ("tensor_transform");

#ifndef GST_DISABLE_GST_DEBUG
  EXPECT_TRUE (strstr (log->str, "Transform is not configured") != NULL);
  EXPECT_TRUE (strstr (log->str, "mode=padding") != NULL);
#endif

  gst_harness_teardown (h);
  g_string_free (log, TRUE);
}

/**
 * @brief Test set_caps failure after a mode change makes the previously
 *        parsed option invalid, resetting filter->loaded to FALSE (#4103).
 */
TEST (testTensorTransform, setCapsAfterModeChangeUnparsable_n)
{
  GstHarness *h;
  GstTensorsConfig config;
  GstBuffer *in_buf;
  GString *log;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  /* "float32" is not a valid dimchg option: the element is unconfigured again */
  g_object_set (h->element, "mode", GTT_TYPECAST, "option", "float32", NULL);
  g_object_set (h->element, "mode", GTT_DIMCHG, NULL);

  log = g_string_new (NULL);
  gst_debug_add_log_function (_collect_transform_log, log, NULL);
  gst_debug_set_threshold_for_name ("tensor_transform", GST_LEVEL_WARNING);

  gst_tensors_config_init (&config);
  config.info.num_tensors = 1U;
  config.info.info[0].type = _NNS_UINT8;
  gst_tensor_parse_dimension ("5", config.info.info[0].dimension);
  config.rate_n = 0;
  config.rate_d = 1;

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));

  in_buf = gst_harness_create_buffer (h, 5);
  EXPECT_EQ (gst_harness_push (h, in_buf), GST_FLOW_NOT_NEGOTIATED);

  gst_debug_remove_log_function (_collect_transform_log);
  gst_debug_unset_threshold_for_name ("tensor_transform");

#ifndef GST_DISABLE_GST_DEBUG
  EXPECT_TRUE (strstr (log->str, "Transform is not configured") != NULL);
  EXPECT_TRUE (strstr (log->str, "mode=dimchg") != NULL);
#endif

  gst_harness_teardown (h);
  g_string_free (log, TRUE);
}

/**
 * @brief Test transform_caps warning when a caps query's filter cannot be
 *        satisfied by the transformed caps, for both pad directions (#4103).
 */
TEST (testTensorTransform, transformCapsFilterIntersectionEmpty_n)
{
  GstHarness *h;
  GstTensorsConfig config;
  GString *log;
  GstPad *pad;
  GstCaps *filter, *res;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  g_object_set (h->element, "mode", GTT_TYPECAST, "option", "float32", NULL);

  gst_harness_set_sink_caps_str (h, "other/tensors,format=static,num_tensors=1,types=float32,"
                                    "dimensions=5:1:1:1,framerate=0/1");

  gst_tensors_config_init (&config);
  config.info.num_tensors = 1U;
  config.info.info[0].type = _NNS_UINT8;
  gst_tensor_parse_dimension ("5", config.info.info[0].dimension);
  config.rate_n = 0;
  config.rate_d = 1;

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));

  log = g_string_new (NULL);
  gst_debug_add_log_function (_collect_transform_log, log, NULL);
  gst_debug_set_threshold_for_name ("tensor_transform", GST_LEVEL_WARNING);

  pad = gst_element_get_static_pad (h->element, "src");
  filter = gst_caps_from_string ("other/tensors,format=static,num_tensors=1,"
                                 "types=float16,dimensions=5:1:1:1");
  res = gst_pad_query_caps (pad, filter);
  EXPECT_TRUE (gst_caps_is_empty (res));
  gst_caps_unref (res);
  gst_caps_unref (filter);
  gst_object_unref (pad);

  pad = gst_element_get_static_pad (h->element, "sink");
  filter = gst_caps_from_string ("other/tensors,format=static,num_tensors=1,"
                                 "types=uint8,dimensions=7:1:1:1");
  res = gst_pad_query_caps (pad, filter);
  EXPECT_TRUE (gst_caps_is_empty (res));
  gst_caps_unref (res);
  gst_caps_unref (filter);
  gst_object_unref (pad);

  gst_debug_remove_log_function (_collect_transform_log);
  gst_debug_unset_threshold_for_name ("tensor_transform");

#ifndef GST_DISABLE_GST_DEBUG
  EXPECT_TRUE (strstr (log->str, "cannot produce src caps") != NULL);
  EXPECT_TRUE (strstr (log->str, "cannot produce sink caps") != NULL);
#endif

  gst_harness_teardown (h);
  g_string_free (log, TRUE);
}

/**
 * @brief Positive control: elements are linked before tensor_transform's
 *        mode/option are set, matching the app pattern from issue #4102.
 *        Linking must succeed while the element is still unconfigured, and
 *        the pipeline must still negotiate and transform once mode/option
 *        are set afterward (#4103).
 */
TEST (testTensorTransform, linkThenConfigure)
{
  GstElement *pipeline, *src, *capsfilter1, *converter, *transform;
  GstElement *capsfilter2, *sink;
  GstCaps *caps;
  GstBus *bus;
  GstMessage *msg;

  pipeline = gst_pipeline_new (NULL);
  ASSERT_TRUE (pipeline != nullptr);

  src = gst_element_factory_make ("videotestsrc", NULL);
  capsfilter1 = gst_element_factory_make ("capsfilter", NULL);
  converter = gst_element_factory_make ("tensor_converter", NULL);
  transform = gst_element_factory_make ("tensor_transform", NULL);
  capsfilter2 = gst_element_factory_make ("capsfilter", NULL);
  sink = gst_element_factory_make ("fakesink", NULL);
  ASSERT_TRUE (src != nullptr);
  ASSERT_TRUE (capsfilter1 != nullptr);
  ASSERT_TRUE (converter != nullptr);
  ASSERT_TRUE (transform != nullptr);
  ASSERT_TRUE (capsfilter2 != nullptr);
  ASSERT_TRUE (sink != nullptr);

  g_object_set (src, "num-buffers", 3, NULL);

  caps = gst_caps_from_string ("video/x-raw,format=RGB,width=8,height=8,framerate=30/1");
  g_object_set (capsfilter1, "caps", caps, NULL);
  gst_caps_unref (caps);

  caps = gst_caps_from_string ("other/tensors,format=static,num_tensors=1,"
                               "types=float32,dimensions=3:8:8:1");
  g_object_set (capsfilter2, "caps", caps, NULL);
  gst_caps_unref (caps);

  gst_bin_add_many (GST_BIN (pipeline), src, capsfilter1, converter, transform,
      capsfilter2, sink, NULL);

  /* Linking must succeed while tensor_transform is still unconfigured. */
  ASSERT_TRUE (gst_element_link_many (
      src, capsfilter1, converter, transform, capsfilter2, sink, NULL));

  g_object_set (transform, "mode", GTT_TYPECAST, "option", "float32", NULL);

  EXPECT_EQ (setPipelineStateSync (pipeline, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT), 0);

  bus = gst_element_get_bus (pipeline);
  msg = gst_bus_timed_pop_filtered (bus, 10 * GST_SECOND,
      (GstMessageType) (GST_MESSAGE_EOS | GST_MESSAGE_ERROR));
  ASSERT_TRUE (msg != nullptr);
  EXPECT_EQ (GST_MESSAGE_TYPE (msg), GST_MESSAGE_EOS);
  gst_message_unref (msg);
  gst_object_unref (bus);

  EXPECT_EQ (setPipelineStateSync (pipeline, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT), 0);
  gst_object_unref (pipeline);
}

/**
 * @brief Positive control: mode/option can be changed while the pipeline is
 *        streaming. Re-setting the same mode must keep the element
 *        configured, and an invalid option is rejected while the previously
 *        parsed option is kept in effect (#4103).
 */
TEST (testTensorTransform, optionChangeWhileStreaming)
{
  GstHarness *h;
  GstTensorsConfig config;
  GstBuffer *in_buf, *out_buf;
  GstMemory *mem;
  GstMapInfo info;
  guint i;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  g_object_set (h->element, "mode", GTT_ARITHMETIC, "option", "add:1", NULL);
  g_object_set (h->element, "acceleration", (gboolean) FALSE, NULL);

  gst_tensors_config_init (&config);
  config.info.num_tensors = 1U;
  config.info.info[0].type = _NNS_UINT8;
  gst_tensor_parse_dimension ("5", config.info.info[0].dimension);
  config.rate_n = 0;
  config.rate_d = 1;

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));

  /* First buffer: 0..4 -> 1..5 with option "add:1". */
  in_buf = gst_harness_create_buffer (h, 5);
  mem = gst_buffer_peek_memory (in_buf, 0);
  ASSERT_TRUE (gst_memory_map (mem, &info, GST_MAP_WRITE));
  for (i = 0; i < 5; i++)
    info.data[i] = i;
  gst_memory_unmap (mem, &info);

  EXPECT_EQ (gst_harness_push (h, in_buf), GST_FLOW_OK);
  out_buf = gst_harness_pull (h);
  ASSERT_TRUE (out_buf != NULL);
  mem = gst_buffer_peek_memory (out_buf, 0);
  ASSERT_TRUE (gst_memory_map (mem, &info, GST_MAP_READ));
  for (i = 0; i < 5; i++)
    EXPECT_EQ (info.data[i], i + 1);
  gst_memory_unmap (mem, &info);
  gst_buffer_unref (out_buf);

  /* Change option to "add:2" and re-set the same mode: stays configured. */
  g_object_set (h->element, "option", "add:2", NULL);
  g_object_set (h->element, "mode", GTT_ARITHMETIC, NULL);

  in_buf = gst_harness_create_buffer (h, 5);
  mem = gst_buffer_peek_memory (in_buf, 0);
  ASSERT_TRUE (gst_memory_map (mem, &info, GST_MAP_WRITE));
  for (i = 0; i < 5; i++)
    info.data[i] = i;
  gst_memory_unmap (mem, &info);

  EXPECT_EQ (gst_harness_push (h, in_buf), GST_FLOW_OK);
  out_buf = gst_harness_pull (h);
  ASSERT_TRUE (out_buf != NULL);
  mem = gst_buffer_peek_memory (out_buf, 0);
  ASSERT_TRUE (gst_memory_map (mem, &info, GST_MAP_READ));
  for (i = 0; i < 5; i++)
    EXPECT_EQ (info.data[i], i + 2);
  gst_memory_unmap (mem, &info);
  gst_buffer_unref (out_buf);

  /* Invalid option is rejected; the previous "add:2" stays in effect. */
  g_object_set (h->element, "option", "nonsense", NULL);

  in_buf = gst_harness_create_buffer (h, 5);
  mem = gst_buffer_peek_memory (in_buf, 0);
  ASSERT_TRUE (gst_memory_map (mem, &info, GST_MAP_WRITE));
  for (i = 0; i < 5; i++)
    info.data[i] = i;
  gst_memory_unmap (mem, &info);

  EXPECT_EQ (gst_harness_push (h, in_buf), GST_FLOW_OK);
  out_buf = gst_harness_pull (h);
  ASSERT_TRUE (out_buf != NULL);
  mem = gst_buffer_peek_memory (out_buf, 0);
  ASSERT_TRUE (gst_memory_map (mem, &info, GST_MAP_READ));
  for (i = 0; i < 5; i++)
    EXPECT_EQ (info.data[i], i + 2);
  gst_memory_unmap (mem, &info);
  gst_buffer_unref (out_buf);

  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_transform typecast (uint8 > uint32)
 */
TEST_TRANSFORM_TYPECAST (typecast_1, 3U, 5U, uint8_t, _NNS_UINT8, uint32_t,
    "uint32", _NNS_UINT32, FALSE)

/**
 * @brief Test for tensor_transform typecast (acceleration, uint8 > uint32)
 */
TEST_TRANSFORM_TYPECAST (typecast_1_accel, 3U, 5U, uint8_t, _NNS_UINT8,
    uint32_t, "uint32", _NNS_UINT32, TRUE)

/**
 * @brief Test for tensor_transform typecast (uint32 > float64)
 */
TEST_TRANSFORM_TYPECAST (typecast_2, 3U, 5U, uint32_t, _NNS_UINT32, double,
    "float64", _NNS_FLOAT64, FALSE)

/**
 * @brief Test for tensor_transform typecast (acceleration, uint32 > float64)
 */
TEST_TRANSFORM_TYPECAST (typecast_2_accel, 3U, 5U, uint32_t, _NNS_UINT32,
    double, "float64", _NNS_FLOAT64, TRUE)

/**
 * @brief Test for tensor_transform typecast (int32 > float32)
 */
TEST_TRANSFORM_TYPECAST (typecast_3, 3U, 5U, int32_t, _NNS_INT32, float,
    "float32", _NNS_FLOAT32, FALSE)

/**
 * @brief Test for tensor_transform typecast (acceleration, int32 > float32)
 */
TEST_TRANSFORM_TYPECAST (typecast_3_accel, 3U, 5U, int32_t, _NNS_INT32, float,
    "float32", _NNS_FLOAT32, TRUE)

/**
 * @brief Test for tensor_transform typecast (int8 > float32)
 */
TEST_TRANSFORM_TYPECAST (
    typecast_4, 3U, 5U, int8_t, _NNS_INT8, float, "float32", _NNS_FLOAT32, FALSE)

/**
 * @brief Test for tensor_transform typecast (acceleration, int8 > float32)
 */
TEST_TRANSFORM_TYPECAST (typecast_4_accel, 3U, 5U, int8_t, _NNS_INT8, float,
    "float32", _NNS_FLOAT32, TRUE)

/**
 * @brief Test for tensor_transform typecast (uint8 > float32)
 */
TEST_TRANSFORM_TYPECAST (typecast_5, 3U, 5U, uint8_t, _NNS_UINT8, float,
    "float32", _NNS_FLOAT32, FALSE)

/**
 * @brief Test for tensor_transform typecast (acceleration, uint8 > float32)
 */
TEST_TRANSFORM_TYPECAST (typecast_5_accel, 3U, 5U, uint8_t, _NNS_UINT8, float,
    "float32", _NNS_FLOAT32, TRUE)

/**
 * @brief Test for tensor_transform typecast (int16 > float32)
 */
TEST_TRANSFORM_TYPECAST (typecast_6, 3U, 5U, int16_t, _NNS_INT16, float,
    "float32", _NNS_FLOAT32, FALSE)

/**
 * @brief Test for tensor_transform typecast (acceleration, int16 > float32)
 */
TEST_TRANSFORM_TYPECAST (typecast_6_accel, 3U, 5U, int16_t, _NNS_INT16, float,
    "float32", _NNS_FLOAT32, TRUE)

/**
 * @brief Test for tensor_transform typecast (uint16 > float32)
 */
TEST_TRANSFORM_TYPECAST (typecast_7, 3U, 5U, uint16_t, _NNS_UINT16, float,
    "float32", _NNS_FLOAT32, FALSE)

/**
 * @brief Test for tensor_transform typecast (acceleration, uint16 > float32)
 */
TEST_TRANSFORM_TYPECAST (typecast_7_accel, 3U, 5U, uint16_t, _NNS_UINT16, float,
    "float32", _NNS_FLOAT32, TRUE)

/**
 * @brief Test for tensor_transform typecast (uint64 -> int64)
 */
TEST_TRANSFORM_TYPECAST (typecast_8, 3U, 5U, uint64_t, _NNS_UINT64, int64_t,
    "int64", _NNS_INT64, FALSE)

/**
 * @brief Test for tensor_transform typecast (acceleration, uint64 -> int64)
 */
TEST_TRANSFORM_TYPECAST (typecast_8_accel, 3U, 5U, uint64_t, _NNS_UINT64,
    int64_t, "int64", _NNS_INT64, TRUE)

/**
 * @brief Test for tensor_transform typecast (float -> uint32)
 */
TEST_TRANSFORM_TYPECAST (typecast_9, 3U, 5U, float, _NNS_FLOAT32, uint32_t,
    "uint32", _NNS_UINT32, FALSE)

/**
 * @brief Test for tensor_transform typecast (acceleration, float -> uint32)
 */
TEST_TRANSFORM_TYPECAST (typecast_9_accel, 3U, 5U, float, _NNS_FLOAT32,
    uint32_t, "uint32", _NNS_UINT32, TRUE)

/**
 * @brief Test for tensor_transform typecast (uint8 -> int8)
 */
TEST_TRANSFORM_TYPECAST (
    typecast_10, 3U, 5U, uint8_t, _NNS_UINT8, int8_t, "int8", _NNS_INT8, FALSE)

/**
 * @brief Test for tensor_transform typecast (acceleration, uint8 -> int8)
 */
TEST_TRANSFORM_TYPECAST (typecast_10_accel, 3U, 5U, uint8_t, _NNS_UINT8, int8_t,
    "int8", _NNS_INT8, TRUE)

/**
 * @brief Test for tensor_transform typecast (uint32 -> int16)
 */
TEST_TRANSFORM_TYPECAST (typecast_11, 3U, 5U, uint32_t, _NNS_UINT32, int16_t,
    "int16", _NNS_INT16, FALSE)

/**
 * @brief Test for tensor_transform typecast (acceleration, uint32 -> int16)
 */
TEST_TRANSFORM_TYPECAST (typecast_11_accel, 3U, 5U, uint32_t, _NNS_UINT32,
    int16_t, "int16", _NNS_INT16, TRUE)

/**
 * @brief Test for tensor_transform typecast (float -> uint8)
 */
TEST_TRANSFORM_TYPECAST (typecast_12, 3U, 5U, float, _NNS_FLOAT32, uint8_t,
    "uint8", _NNS_UINT8, FALSE)

/**
 * @brief Test for tensor_transform typecast (acceleration, float -> uint8)
 */
TEST_TRANSFORM_TYPECAST (typecast_12_accel, 3U, 5U, float, _NNS_FLOAT32,
    uint8_t, "uint8", _NNS_UINT8, TRUE)

/**
 * @brief Test for tensor_transform typecast (double -> uint16)
 */
TEST_TRANSFORM_TYPECAST (typecast_13, 3U, 5U, double, _NNS_FLOAT64, uint16_t,
    "uint16", _NNS_UINT16, FALSE)

/**
 * @brief Test for tensor_transform typecast (acceleration, double -> uint16)
 */
TEST_TRANSFORM_TYPECAST (typecast_13_accel, 3U, 5U, double, _NNS_FLOAT64,
    uint16_t, "uint16", _NNS_UINT16, TRUE)

/**
 * @brief Test for tensor_transform typecast (double -> uint64)
 */
TEST_TRANSFORM_TYPECAST (typecast_14, 3U, 5U, double, _NNS_FLOAT64, uint64_t,
    "uint64", _NNS_UINT64, FALSE)

/**
 * @brief Test for tensor_transform typecast (acceleration, double -> uint64)
 */
TEST_TRANSFORM_TYPECAST (typecast_14_accel, 3U, 5U, double, _NNS_FLOAT64,
    uint64_t, "uint64", _NNS_UINT64, TRUE)

/**
 * @brief Push a single buffer of the given size and return the flow status.
 */
static GstFlowReturn
_push_tensor_of_size (GstHarness *h, gsize size)
{
  GstBuffer *buf = gst_harness_create_buffer (h, size);
  GstMemory *mem = gst_buffer_peek_memory (buf, 0);
  GstMapInfo info;

  if (gst_memory_map (mem, &info, GST_MAP_WRITE)) {
    memset (info.data, 1, info.size);
    gst_memory_unmap (mem, &info);
  }

  return gst_harness_push (h, buf);
}

/**
 * @brief Data for the thread changing the properties of tensor_transform
 */
typedef struct {
  GstElement *element; /**< tensor_transform to be changed */
  gint stop; /**< set to stop the thread */
  guint changes; /**< number of times the properties were changed */
  GMutex progress_lock; /**< protects changes while the worker runs */
  GCond progress_cond; /**< signaled after a property change completes */
} transform_prop_changer_s;

/**
 * @brief Thread function toggling the option and apply of tensor_transform
 */
static gpointer
_toggle_transform_props (gpointer user_data)
{
  transform_prop_changer_s *data = (transform_prop_changer_s *) user_data;
  gchar *option;

  while (!g_atomic_int_get (&data->stop)) {
    g_object_set (data->element, "option", (data->changes % 2) ? "add:2" : "add:1", NULL);
    /* both select the only tensor, the list is still freed and rebuilt */
    g_object_set (data->element, "apply", (data->changes % 2) ? "0" : "", NULL);
    g_object_get (data->element, "option", &option, NULL);
    g_free (option);

    g_mutex_lock (&data->progress_lock);
    data->changes++;
    g_cond_broadcast (&data->progress_cond);
    g_mutex_unlock (&data->progress_lock);
    g_thread_yield ();
  }

  return NULL;
}

/**
 * @brief Wait for a new property update between batches of streaming buffers.
 */
static gboolean
_wait_for_transform_prop_change (transform_prop_changer_s *data)
{
  gboolean progressed;
  gint64 deadline = g_get_monotonic_time () + 5 * G_TIME_SPAN_SECOND;

  g_mutex_lock (&data->progress_lock);
  guint before = data->changes;
  while (data->changes == before) {
    if (!g_cond_wait_until (&data->progress_cond, &data->progress_lock, deadline))
      break;
  }
  progressed = data->changes > before;
  g_mutex_unlock (&data->progress_lock);
  return progressed;
}

/**
 * @brief Test for changing option and apply from another thread while
 *        buffers are transformed (#4932). Every buffer must be transformed by
 *        exactly one of the operators, never by a released or empty list.
 */
TEST (testTensorTransform, optionChangeFromAnotherThread)
{
  const guint num_buffers = 500U;
  const guint array_size = 1024U;
  transform_prop_changer_s data;
  GstHarness *h;
  GstTensorsConfig config;
  GstBuffer *in_buf, *out_buf;
  GstMemory *mem;
  GstMapInfo info;
  GThread *thread;
  guint i, b, mismatched = 0;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  g_object_set (h->element, "mode", GTT_ARITHMETIC, "option", "add:1", NULL);

  gst_tensors_config_init (&config);
  config.info.num_tensors = 1U;
  config.info.info[0].type = _NNS_UINT8;
  gst_tensor_parse_dimension ("1024", config.info.info[0].dimension);
  config.rate_n = 0;
  config.rate_d = 1;

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));

  data.element = h->element;
  data.stop = 0;
  data.changes = 0;
  g_mutex_init (&data.progress_lock);
  g_cond_init (&data.progress_cond);
  thread = g_thread_new ("transform-props", _toggle_transform_props, &data);

  for (b = 0; b < num_buffers && mismatched == 0; b++) {
    guint8 delta;

    in_buf = gst_harness_create_buffer (h, array_size);
    mem = gst_buffer_peek_memory (in_buf, 0);
    if (!gst_memory_map (mem, &info, GST_MAP_WRITE)) {
      gst_buffer_unref (in_buf);
      mismatched++;
      break;
    }
    for (i = 0; i < array_size; i++)
      info.data[i] = i % 100;
    gst_memory_unmap (mem, &info);

    EXPECT_EQ (gst_harness_push (h, in_buf), GST_FLOW_OK);
    out_buf = gst_harness_try_pull (h);
    if (out_buf == NULL) {
      mismatched++;
      break;
    }

    mem = gst_buffer_peek_memory (out_buf, 0);
    if (!gst_memory_map (mem, &info, GST_MAP_READ)) {
      gst_buffer_unref (out_buf);
      mismatched++;
      break;
    }

    delta = info.data[0];
    if (info.size != array_size || (delta != 1 && delta != 2))
      mismatched++;
    for (i = 1; i < info.size && mismatched == 0; i++) {
      if (info.data[i] != (guint8) (i % 100 + delta))
        mismatched++;
    }

    gst_memory_unmap (mem, &info);
    gst_buffer_unref (out_buf);

    /** Require updates during the stream, including a late-starting worker.
     * The condition wait gives instrumentation a scheduling opportunity. */
    if (b % 50 == 0) {
      gboolean progressed = _wait_for_transform_prop_change (&data);
      EXPECT_TRUE (progressed) << "property worker made no progress during the stream";
      if (!progressed)
        break;
    }
  }

  g_atomic_int_set (&data.stop, 1);
  g_thread_join (thread);
  g_cond_clear (&data.progress_cond);
  g_mutex_clear (&data.progress_lock);

  EXPECT_EQ (mismatched, 0U);
  EXPECT_EQ (b, num_buffers);
  EXPECT_GT (data.changes, 0U);

  gst_harness_teardown (h);
}

/**
 * @brief Data for the bus sync handler of tensor_transform
 */
typedef struct {
  GstTensorTransform *transform; /**< tensor_transform posting the error */
  gboolean error_posted; /**< TRUE if an error message was posted */
  gboolean locked_on_post; /**< TRUE if the element was locked while posting */
  gchar *option; /**< option read from the sync handler */
} transform_bus_data_s;

/**
 * @brief Bus sync handler reading the option of tensor_transform on an error
 */
static GstBusSyncReply
_transform_error_sync_handler (GstBus *bus, GstMessage *msg, gpointer user_data)
{
  transform_bus_data_s *data = (transform_bus_data_s *) user_data;

  UNUSED (bus);

  if (GST_MESSAGE_TYPE (msg) == GST_MESSAGE_ERROR) {
    data->error_posted = TRUE;

    /* reading the property would deadlock if the error is posted locked */
    if (g_mutex_trylock (&data->transform->lock)) {
      g_mutex_unlock (&data->transform->lock);
      g_free (data->option);
      g_object_get (data->transform, "option", &data->option, NULL);
    } else {
      data->locked_on_post = TRUE;
    }
  }

  /* a handler returning GST_BUS_DROP owns the message */
  gst_message_unref (msg);
  return GST_BUS_DROP;
}

/**
 * @brief Test for a mode change that leaves the element unconfigured while
 *        streaming (#4932). The error is posted without holding the lock, so
 *        a bus sync handler can read the properties.
 */
TEST (testTensorTransform, notConfiguredWhileStreaming_n)
{
  transform_bus_data_s data = { NULL, FALSE, FALSE, NULL };
  GstHarness *h;
  GstTensorsConfig config;
  GstBus *bus;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  g_object_set (h->element, "mode", GTT_ARITHMETIC, "option", "add:1", NULL);

  bus = gst_bus_new ();
  data.transform = GST_TENSOR_TRANSFORM (h->element);
  gst_bus_set_sync_handler (bus, _transform_error_sync_handler, &data, NULL);
  gst_element_set_bus (h->element, bus);

  gst_tensors_config_init (&config);
  config.info.num_tensors = 1U;
  config.info.info[0].type = _NNS_UINT8;
  gst_tensor_parse_dimension ("5", config.info.info[0].dimension);
  config.rate_n = 0;
  config.rate_d = 1;

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));
  EXPECT_EQ (_push_tensor_of_size (h, 5), GST_FLOW_OK);
  EXPECT_FALSE (data.error_posted);

  /* "add:1" is not a valid dimchg option: the element is unconfigured again */
  g_object_set (h->element, "mode", GTT_DIMCHG, NULL);
  EXPECT_EQ (_push_tensor_of_size (h, 5), GST_FLOW_ERROR);

  EXPECT_TRUE (data.error_posted);
  EXPECT_FALSE (data.locked_on_post);
  EXPECT_STREQ (data.option, "add:1");

  gst_harness_teardown (h);
  gst_bus_set_flushing (bus, TRUE);
  gst_object_unref (bus);
  g_free (data.option);
}

/**
 * @brief Create a uint8 buffer of the given size filled with 1, 2, 3, ...
 */
static GstBuffer *
_new_uint8_sequence (GstHarness *h, gsize size)
{
  GstBuffer *buf = gst_harness_create_buffer (h, size);
  GstMemory *mem = gst_buffer_peek_memory (buf, 0);
  GstMapInfo info;
  gsize i;

  if (gst_memory_map (mem, &info, GST_MAP_WRITE)) {
    for (i = 0; i < info.size; i++)
      info.data[i] = (guint8) (i + 1);
    gst_memory_unmap (mem, &info);
  }

  return buf;
}

/**
 * @brief Get the tensors config of the caps the harness sink pad received
 */
static gboolean
_get_harness_sink_config (GstHarness *h, GstTensorsConfig *config)
{
  GstCaps *caps = gst_pad_get_current_caps (h->sinkpad);
  gboolean ret = FALSE;

  gst_tensors_config_init (config);
  if (caps) {
    ret = gst_tensors_config_from_caps (config, caps, TRUE);
    gst_caps_unref (caps);
  }

  return ret;
}

/**
 * @brief Check a padded tensor of the input made by _new_uint8_sequence()
 * @param mem memory holding the padded tensor from the given offset
 */
static void
_check_padded_uint8 (GstMemory *mem, gsize offset, guint width, guint height,
    guint left, guint right, guint top, guint bottom)
{
  const gsize out_w = (gsize) width + left + right;
  const gsize out_h = (gsize) height + top + bottom;
  GstMapInfo info;
  gsize x, y;
  guint mismatched = 0;
  guint8 expected;

  ASSERT_TRUE (gst_memory_map (mem, &info, GST_MAP_READ));
  EXPECT_EQ (info.size, offset + out_w * out_h);

  if (info.size == offset + out_w * out_h) {
    for (y = 0; y < out_h; y++) {
      for (x = 0; x < out_w; x++) {
        expected = 0;
        if (x >= left && x < left + width && y >= top && y < top + height)
          expected = (guint8) ((y - top) * width + (x - left) + 1);
        if (info.data[offset + y * out_w + x] != expected)
          mismatched++;
      }
    }
  }

  EXPECT_EQ (mismatched, 0U);
  gst_memory_unmap (mem, &info);
}

/**
 * @brief Test for changing the padding while streaming (#4933). The output
 *        caps are renegotiated, so the buffer is as large as they describe.
 */
TEST (testTensorTransform, paddingChangeWhileStreaming)
{
  GstHarness *h;
  GstTensorsConfig config, out_config;
  GstBuffer *out_buf;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  g_object_set (h->element, "mode", GTT_PADDING, "option", "left:1,right:1", NULL);

  gst_tensors_config_init (&config);
  config.info.num_tensors = 1U;
  config.info.info[0].type = _NNS_UINT8;
  gst_tensor_parse_dimension ("4:3:1:1", config.info.info[0].dimension);
  config.rate_n = 0;
  config.rate_d = 1;

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));

  EXPECT_EQ (gst_harness_push (h, _new_uint8_sequence (h, 12)), GST_FLOW_OK);
  out_buf = gst_harness_try_pull (h);
  ASSERT_TRUE (out_buf != NULL);
  ASSERT_TRUE (_get_harness_sink_config (h, &out_config));
  EXPECT_EQ (gst_buffer_get_size (out_buf),
      gst_tensors_info_get_size (&out_config.info, 0));
  _check_padded_uint8 (gst_buffer_peek_memory (out_buf, 0), 0, 4, 3, 1, 1, 0, 0);
  gst_tensors_config_free (&out_config);
  gst_buffer_unref (out_buf);

  /* 9:6 instead of 6:3, the old caps would describe a third of the tensor */
  g_object_set (h->element, "option", "left:2,right:3,top:1,bottom:2", NULL);

  EXPECT_EQ (gst_harness_push (h, _new_uint8_sequence (h, 12)), GST_FLOW_OK);
  out_buf = gst_harness_try_pull (h);
  ASSERT_TRUE (out_buf != NULL);
  ASSERT_TRUE (_get_harness_sink_config (h, &out_config));
  EXPECT_EQ (out_config.info.info[0].dimension[0], 9U);
  EXPECT_EQ (out_config.info.info[0].dimension[1], 6U);
  EXPECT_EQ (gst_buffer_get_size (out_buf),
      gst_tensors_info_get_size (&out_config.info, 0));
  _check_padded_uint8 (gst_buffer_peek_memory (out_buf, 0), 0, 4, 3, 2, 3, 1, 2);
  gst_tensors_config_free (&out_config);
  gst_buffer_unref (out_buf);

  gst_harness_teardown (h);
}

/**
 * @brief Test for changing the tensors a size-changing mode applies to while
 *        streaming (#4933). The tensor excluded after the change keeps its
 *        input size, and the renegotiated caps describe it that way.
 */
TEST (testTensorTransform, typecastApplyChangeWhileStreaming)
{
  const guint num_tensors = 2U;
  const guint array_size = 8U;
  const gchar *apply_values[] = { "0", "1" };
  GstHarness *h;
  GstTensorsConfig config, out_config;
  GstBuffer *in_buf, *out_buf;
  GstTensorInfo *_info;
  GstMemory *mem;
  GstMapInfo map;
  guint i, j, p;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  g_object_set (h->element, "mode", GTT_TYPECAST, "option", "float32", NULL);
  g_object_set (h->element, "acceleration", (gboolean) FALSE, NULL);

  gst_tensors_config_init (&config);
  config.info.num_tensors = num_tensors;
  config.rate_n = 0;
  config.rate_d = 1;
  for (i = 0; i < num_tensors; i++) {
    _info = gst_tensors_info_get_nth_info (&config.info, i);
    _info->type = _NNS_UINT8;
    gst_tensor_parse_dimension ("8", _info->dimension);
  }

  for (p = 0; p < G_N_ELEMENTS (apply_values); p++) {
    g_object_set (h->element, "apply", apply_values[p], NULL);
    if (p == 0)
      gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));

    in_buf = gst_buffer_new ();
    for (i = 0; i < num_tensors; i++) {
      mem = gst_allocator_alloc (NULL, array_size, NULL);
      ASSERT_TRUE (gst_memory_map (mem, &map, GST_MAP_WRITE));
      for (j = 0; j < array_size; j++)
        map.data[j] = (guint8) (i * 10 + j);
      gst_memory_unmap (mem, &map);
      gst_buffer_append_memory (in_buf, mem);
    }

    EXPECT_EQ (gst_harness_push (h, in_buf), GST_FLOW_OK);
    out_buf = gst_harness_try_pull (h);
    ASSERT_TRUE (out_buf != NULL);
    ASSERT_EQ (gst_buffer_n_memory (out_buf), num_tensors);
    ASSERT_TRUE (_get_harness_sink_config (h, &out_config));

    for (i = 0; i < num_tensors; i++) {
      _info = gst_tensors_info_get_nth_info (&out_config.info, i);
      EXPECT_EQ (_info->type, (i == p) ? _NNS_FLOAT32 : _NNS_UINT8);

      mem = gst_buffer_peek_memory (out_buf, i);
      ASSERT_TRUE (gst_memory_map (mem, &map, GST_MAP_READ));
      EXPECT_EQ (map.size, gst_tensor_info_get_size (_info));

      if (map.size == gst_tensor_info_get_size (_info)) {
        for (j = 0; j < array_size; j++) {
          if (i == p)
            EXPECT_FLOAT_EQ (((float *) map.data)[j], (float) (i * 10 + j));
          else
            EXPECT_EQ (map.data[j], (guint8) (i * 10 + j));
        }
      }
      gst_memory_unmap (mem, &map);
    }

    gst_tensors_config_free (&out_config);
    gst_buffer_unref (out_buf);
  }

  gst_tensors_config_free (&config);
  gst_harness_teardown (h);
}

/**
 * @brief Test for changing the padding of a static input while the output
 *        is flexible (#4933). The flexible caps stay the same, so each
 *        tensor's header carries the new dimension instead.
 */
TEST (testTensorTransform, paddingChangeFlexibleOutput)
{
  GstHarness *h;
  GstTensorsConfig config;
  GstTensorMetaInfo meta;
  GstBuffer *out_buf;
  GstMemory *mem;
  gsize hsize;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  g_object_set (h->element, "mode", GTT_PADDING, "option", "left:1,right:1", NULL);
  gst_harness_set_sink_caps_str (h, GST_TENSORS_FLEX_CAP_DEFAULT);

  gst_tensors_config_init (&config);
  config.info.num_tensors = 1U;
  config.info.info[0].type = _NNS_UINT8;
  gst_tensor_parse_dimension ("4:3:1:1", config.info.info[0].dimension);
  config.rate_n = 0;
  config.rate_d = 1;

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));

  EXPECT_EQ (gst_harness_push (h, _new_uint8_sequence (h, 12)), GST_FLOW_OK);
  out_buf = gst_harness_try_pull (h);
  ASSERT_TRUE (out_buf != NULL);
  mem = gst_buffer_peek_memory (out_buf, 0);
  ASSERT_TRUE (gst_tensor_meta_info_parse_memory (&meta, mem));
  EXPECT_EQ (meta.dimension[0], 6U);
  EXPECT_EQ (meta.dimension[1], 3U);
  hsize = gst_tensor_meta_info_get_header_size (&meta);
  _check_padded_uint8 (mem, hsize, 4, 3, 1, 1, 0, 0);
  gst_buffer_unref (out_buf);

  g_object_set (h->element, "option", "left:2,right:3,top:1,bottom:2", NULL);

  EXPECT_EQ (gst_harness_push (h, _new_uint8_sequence (h, 12)), GST_FLOW_OK);
  out_buf = gst_harness_try_pull (h);
  ASSERT_TRUE (out_buf != NULL);
  mem = gst_buffer_peek_memory (out_buf, 0);
  ASSERT_TRUE (gst_tensor_meta_info_parse_memory (&meta, mem));
  EXPECT_EQ (meta.dimension[0], 9U);
  EXPECT_EQ (meta.dimension[1], 6U);
  hsize = gst_tensor_meta_info_get_header_size (&meta);
  _check_padded_uint8 (mem, hsize, 4, 3, 2, 3, 1, 2);
  gst_buffer_unref (out_buf);

  gst_harness_teardown (h);
}

/**
 * @brief Query the unpadded input from a fixed output, and reject the
 *        already padded dimension as an input.
 */
TEST (testTensorTransform, paddingReverseCaps_n)
{
  GstHarness *h = gst_harness_new ("tensor_transform");
  ASSERT_NE (h, nullptr);
  g_object_set (h->element, "mode", GTT_PADDING, "option", "left:1,right:2", NULL);
  gst_harness_set_sink_caps_str (h, "other/tensor,type=uint8,dimension=(string)6:2,framerate=0/1");

  GstCaps *caps = gst_pad_peer_query_caps (h->srcpad, NULL);
  ASSERT_NE (caps, nullptr);
  GstCaps *input = gst_caps_from_string ("other/tensor,dimension=(string)3:2");
  GstCaps *output = gst_caps_from_string ("other/tensor,dimension=(string)6:2");
  EXPECT_TRUE (gst_caps_can_intersect (caps, input));
  EXPECT_FALSE (gst_caps_can_intersect (caps, output));
  gst_caps_unref (input);
  gst_caps_unref (output);
  gst_caps_unref (caps);
  gst_harness_teardown (h);
}

/**
 * @brief Discard impossible output sizes without losing the other choices.
 */
TEST (testTensorTransform, paddingReverseTooSmall_n)
{
  GstHarness *h = gst_harness_new ("tensor_transform");
  ASSERT_NE (h, nullptr);
  g_object_set (h->element, "mode", GTT_PADDING, "option", "top:2,bottom:1", NULL);
  gst_harness_set_sink_caps_str (h,
      "other/tensor,type=uint8,dimension=(string)4:3,framerate=0/1;"
      "other/tensor,type=uint8,dimension=(string)4:2,framerate=0/1;"
      "other/tensor,type=uint8,dimension=(string)4:8,framerate=0/1");

  GstCaps *caps = gst_pad_peer_query_caps (h->srcpad, NULL);
  ASSERT_NE (caps, nullptr);
  GstCaps *valid = gst_caps_from_string ("other/tensor,dimension=(string)4:5");
  GstCaps *invalid = gst_caps_from_string (
      "other/tensor,dimension=(string)4:3;other/tensor,dimension=(string)4:2");
  EXPECT_TRUE (gst_caps_can_intersect (caps, valid));
  EXPECT_FALSE (gst_caps_can_intersect (caps, invalid));
  gst_caps_unref (valid);
  gst_caps_unref (invalid);
  gst_caps_unref (caps);
  gst_harness_teardown (h);
}

/**
 * @brief Reverse NHWC padding on only the selected tensor.
 */
TEST (testTensorTransform, paddingReverseApply)
{
  GstHarness *h = gst_harness_new ("tensor_transform");
  ASSERT_NE (h, nullptr);
  g_object_set (h->element, "mode", GTT_PADDING, "option",
      "left:1,top:2,front:3,layout:NHWC", "apply", "1", NULL);
  gst_harness_set_sink_caps_str (h,
      "other/tensors,format=static,num_tensors=2,"
      "types=(string)\"uint8,uint8\",dimensions=(string)\"2:3:4,8:8:8\",framerate=0/1");

  GstCaps *caps = gst_pad_peer_query_caps (h->srcpad, NULL);
  ASSERT_NE (caps, nullptr);
  GstCaps *input = gst_caps_from_string (
      "other/tensors,format=static,dimensions=(string)\"2:3:4,5:6:7\"");
  EXPECT_TRUE (gst_caps_can_intersect (caps, input));
  gst_caps_unref (input);
  gst_caps_unref (caps);
  gst_harness_teardown (h);
}

/**
 * @brief Accept shorter inputs for both native and rank-4 output caps.
 */
TEST (testTensorTransform, paddingReverseRank2)
{
  for (const gchar *output : { "4:3:2", "4:3:2:1" }) {
    GstHarness *h = gst_harness_new ("tensor_transform");
    ASSERT_NE (h, nullptr);
    g_object_set (h->element, "mode", GTT_PADDING, "option", "front:1", NULL);
    gst_harness_set_sink_caps (h,
        gst_caps_new_simple ("other/tensor", "type", G_TYPE_STRING, "uint8", "dimension",
            G_TYPE_STRING, output, "framerate", GST_TYPE_FRACTION, 0, 1, NULL));

    GstCaps *caps = gst_pad_peer_query_caps (h->srcpad, NULL);
    ASSERT_NE (caps, nullptr);
    for (const gchar *shape : { "4:3", "4:3:1", "4:3:1:1" }) {
      GstCaps *input = gst_caps_new_simple (
          "other/tensor", "dimension", G_TYPE_STRING, shape, NULL);
      EXPECT_TRUE (gst_caps_can_intersect (caps, input)) << shape << " -> " << output;
      gst_caps_unref (input);
    }
    gst_caps_unref (caps);
    gst_harness_teardown (h);
  }
}

/**
 * @brief A non-unit batch axis must survive reverse padding.
 */
TEST (testTensorTransform, paddingReverseNonUnitBatch_n)
{
  GstHarness *h = gst_harness_new ("tensor_transform");
  ASSERT_NE (h, nullptr);
  g_object_set (h->element, "mode", GTT_PADDING, "option", "front:1", NULL);
  gst_harness_set_sink_caps_str (
      h, "other/tensor,type=uint8,dimension=(string)4:3:2:2,framerate=0/1");

  GstCaps *caps = gst_pad_peer_query_caps (h->srcpad, NULL);
  ASSERT_NE (caps, nullptr);
  GstCaps *valid = gst_caps_from_string ("other/tensor,dimension=(string)4:3:1:2");
  GstCaps *invalid = gst_caps_from_string (
      "other/tensor,dimension=(string)4:3;other/tensor,dimension=(string)4:3:1");
  EXPECT_TRUE (gst_caps_can_intersect (caps, valid));
  EXPECT_FALSE (gst_caps_can_intersect (caps, invalid));
  gst_caps_unref (valid);
  gst_caps_unref (invalid);
  gst_caps_unref (caps);
  gst_harness_teardown (h);
}

/**
 * @brief A missing height may be one, but never drop a non-unit height.
 */
TEST (testTensorTransform, paddingReverseMissingHeight_n)
{
  GstHarness *h = gst_harness_new ("tensor_transform");
  ASSERT_NE (h, nullptr);
  g_object_set (h->element, "mode", GTT_PADDING, "option", "top:1", NULL);
  gst_harness_set_sink_caps_str (h,
      "other/tensor,type=uint8,dimension=(string)6:2,framerate=0/1;"
      "other/tensor,type=uint8,dimension=(string)7:3,framerate=0/1");

  GstCaps *caps = gst_pad_peer_query_caps (h->srcpad, NULL);
  ASSERT_NE (caps, nullptr);
  GstCaps *valid = gst_caps_from_string ("other/tensor,dimension=(string)6");
  GstCaps *invalid = gst_caps_from_string ("other/tensor,dimension=(string)7");
  EXPECT_TRUE (gst_caps_can_intersect (caps, valid));
  EXPECT_FALSE (gst_caps_can_intersect (caps, invalid));
  gst_caps_unref (valid);
  gst_caps_unref (invalid);
  gst_caps_unref (caps);
  gst_harness_teardown (h);
}

/**
 * @brief Do not shorten an unselected tensor alongside the one being padded.
 */
TEST (testTensorTransform, paddingReverseSelectedRank_n)
{
  GstHarness *h = gst_harness_new ("tensor_transform");
  ASSERT_NE (h, nullptr);
  g_object_set (h->element, "mode", GTT_PADDING, "option", "front:1", "apply", "1", NULL);
  gst_harness_set_sink_caps_str (h,
      "other/tensors,format=static,num_tensors=2,"
      "types=(string)\"uint8,uint8\",dimensions=(string)\"5:2:1,6:1:2\",framerate=0/1");

  GstCaps *caps = gst_pad_peer_query_caps (h->srcpad, NULL);
  ASSERT_NE (caps, nullptr);
  for (const gchar *shape : { "5:2:1,6:1:1", "5:2:1,6:1", "5:2:1,6" }) {
    GstCaps *input = gst_caps_new_simple ("other/tensors", "format",
        G_TYPE_STRING, "static", "dimensions", G_TYPE_STRING, shape, NULL);
    EXPECT_TRUE (gst_caps_can_intersect (caps, input)) << shape;
    gst_caps_unref (input);
  }
  GstCaps *invalid = gst_caps_from_string (
      "other/tensors,format=static,dimensions=(string)\"5:2,6\"");
  EXPECT_FALSE (gst_caps_can_intersect (caps, invalid));
  gst_caps_unref (invalid);
  gst_caps_unref (caps);
  gst_harness_teardown (h);
}

/**
 * @brief Each padded tensor may omit a different number of trailing ones.
 */
TEST (testTensorTransform, paddingReverseMixedRanks)
{
  GstCaps *output = gst_caps_from_string (
      "other/tensors,format=static,num_tensors=2,types=(string)\"uint8,uint8\","
      "dimensions=(string)\"4:3:2,6:1:2\",framerate=0/1");

  for (const gchar *shape :
      { "4:3:1,6:1:1", "4:3:1,6:1", "4:3:1,6", "4:3,6:1:1", "4:3,6:1", "4:3,6" }) {
    GstElement *pipeline = gst_pipeline_new (NULL);
    GstElement *src = gst_element_factory_make ("fakesrc", NULL);
    GstElement *transform = gst_element_factory_make ("tensor_transform", NULL);
    GstElement *sink = gst_element_factory_make ("fakesink", NULL);
    gst_bin_add_many (GST_BIN (pipeline), src, transform, sink, NULL);
    g_object_set (transform, "mode", GTT_PADDING, "option", "front:1", NULL);
    ASSERT_TRUE (gst_element_link_filtered (transform, sink, output));

    GstCaps *input = gst_caps_copy (output);
    gst_caps_set_simple (input, "dimensions", G_TYPE_STRING, shape, NULL);
    GstPad *pad = gst_element_get_static_pad (transform, "sink");
    GstCaps *caps = gst_pad_query_caps (pad, NULL);
    EXPECT_TRUE (gst_caps_can_intersect (caps, input)) << shape;
    EXPECT_TRUE (gst_element_link_filtered (src, transform, input)) << shape;
    gst_caps_unref (caps);
    gst_object_unref (pad);
    gst_caps_unref (input);
    gst_object_unref (pipeline);
  }
  gst_caps_unref (output);
}

/**
 * @brief Do not expand 3^6 shape strings. Check the actual shape in set_caps.
 */
TEST (testTensorTransform, paddingReverseLargeBatch_n)
{
  GstHarness *h = gst_harness_new ("tensor_transform");
  ASSERT_NE (h, nullptr);
  g_object_set (h->element, "mode", GTT_PADDING, "option", "front:1", NULL);
  GstCaps *output = gst_caps_from_string (
      "other/tensors,format=static,num_tensors=6,framerate=0/1,"
      "types=(string)\"uint8,uint8,uint8,uint8,uint8,uint8\","
      "dimensions=(string)\"1:1:2,2:1:2,3:1:2,4:1:2,5:1:2,6:1:2\"");
  gst_harness_set_sink_caps (h, gst_caps_ref (output));
  GstCaps *caps = gst_pad_peer_query_caps (h->srcpad, NULL);
  ASSERT_NE (caps, nullptr);
  EXPECT_LT (gst_caps_get_size (caps), 10U);
  GstCaps *input = gst_caps_copy (output);
  gst_caps_set_simple (input, "dimensions", G_TYPE_STRING, "1,2:1,3:1:1,4,5:1,6", NULL);
  EXPECT_TRUE (gst_caps_can_intersect (caps, input));
  GstBaseTransform *trans = GST_BASE_TRANSFORM (h->element);
  auto klass = GST_BASE_TRANSFORM_GET_CLASS (trans);
  EXPECT_TRUE (klass->set_caps (trans, input, output));
  gst_caps_set_simple (input, "dimensions", G_TYPE_STRING, "1,2:1,3:1:1,4,5:1,7", NULL);
  EXPECT_FALSE (klass->set_caps (trans, input, output));
  gst_caps_unref (input);
  gst_caps_unref (caps);
  gst_caps_unref (output);
  gst_harness_teardown (h);
}

/**
 * @brief Pad a static uint8 input filled by _new_uint8_sequence() (#4960 G7).
 * @param dimension the input dimension string
 * @param option the padding option
 * @param in_size the size of the pushed buffer, 0 for the size of the caps
 * @param out_config the output config, valid if the output buffer is returned
 * @return the output buffer, or NULL if the transform pushed nothing
 */
static GstBuffer *
_pad_uint8_sequence (const gchar *dimension, const gchar *option, gsize in_size,
    GstTensorsConfig *out_config)
{
  GstHarness *h;
  GstTensorsConfig config;
  GstBuffer *out_buf = NULL;

  gst_tensors_config_init (out_config);
  h = gst_harness_new ("tensor_transform");
  if (h == NULL)
    return NULL;

  g_object_set (h->element, "mode", GTT_PADDING, "option", option, NULL);

  gst_tensors_config_init (&config);
  config.info.num_tensors = 1U;
  config.info.info[0].type = _NNS_UINT8;
  gst_tensor_parse_dimension (dimension, config.info.info[0].dimension);
  config.rate_n = 0;
  config.rate_d = 1;

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));
  if (in_size == 0)
    in_size = gst_tensor_info_get_size (&config.info.info[0]);

  if (gst_harness_push (h, _new_uint8_sequence (h, in_size)) == GST_FLOW_OK) {
    out_buf = gst_harness_try_pull (h);
    if (out_buf && !_get_harness_sink_config (h, out_config)) {
      gst_buffer_unref (out_buf);
      out_buf = NULL;
    }
  }

  gst_tensors_config_free (&config);
  gst_harness_teardown (h);
  return out_buf;
}

/**
 * @brief Check that a uint8 tensor holds zeros, the sequence 1..size of the
 *        input from the given offset, and zeros again (#4960 G7).
 */
static void
_check_front_padded_uint8 (GstMemory *mem, gsize total, gsize offset, gsize size)
{
  GstMapInfo info;
  gsize i;
  guint mismatched = 0;
  guint8 expected;

  ASSERT_TRUE (gst_memory_map (mem, &info, GST_MAP_READ));
  EXPECT_EQ (info.size, total);

  if (info.size == total) {
    for (i = 0; i < total; i++) {
      expected = (i >= offset && i < offset + size) ? (guint8) (i - offset + 1) : 0;
      if (info.data[i] != expected)
        mismatched++;
    }
  }

  EXPECT_EQ (mismatched, 0U);
  gst_memory_unmap (mem, &info);
}

/**
 * @brief Test for padding the width and height of a rank-2 tensor (#4960 G7).
 *        Nothing was copied and the output was uninitialized heap before.
 */
TEST (testTensorTransform, paddingRank2)
{
  GstTensorsConfig out_config;
  GstBuffer *out_buf;

  out_buf = _pad_uint8_sequence ("4:3", "left:1,right:1,top:1,bottom:2", 0, &out_config);
  ASSERT_TRUE (out_buf != NULL);
  EXPECT_EQ (out_config.info.info[0].dimension[0], 6U);
  EXPECT_EQ (out_config.info.info[0].dimension[1], 6U);
  EXPECT_EQ (out_config.info.info[0].dimension[2], 0U);
  _check_padded_uint8 (gst_buffer_peek_memory (out_buf, 0), 0, 4, 3, 1, 1, 1, 2);
  gst_tensors_config_free (&out_config);
  gst_buffer_unref (out_buf);

  out_buf = _pad_uint8_sequence ("4:3", "left:1", 0, &out_config);
  ASSERT_TRUE (out_buf != NULL);
  EXPECT_EQ (out_config.info.info[0].dimension[0], 5U);
  EXPECT_EQ (out_config.info.info[0].dimension[1], 3U);
  EXPECT_EQ (out_config.info.info[0].dimension[2], 0U);
  _check_padded_uint8 (gst_buffer_peek_memory (out_buf, 0), 0, 4, 3, 1, 0, 0, 0);
  gst_tensors_config_free (&out_config);
  gst_buffer_unref (out_buf);
}

/**
 * @brief Test for padding a rank-1 tensor (#4960 G7). The missing height
 *        is 1, so top/bottom padding adds rows around it.
 */
TEST (testTensorTransform, paddingRank1)
{
  GstTensorsConfig out_config;
  GstBuffer *out_buf;

  out_buf = _pad_uint8_sequence ("4", "left:2,right:1", 0, &out_config);
  ASSERT_TRUE (out_buf != NULL);
  EXPECT_EQ (out_config.info.info[0].dimension[0], 7U);
  EXPECT_EQ (out_config.info.info[0].dimension[1], 0U);
  _check_padded_uint8 (gst_buffer_peek_memory (out_buf, 0), 0, 4, 1, 2, 1, 0, 0);
  gst_tensors_config_free (&out_config);
  gst_buffer_unref (out_buf);

  out_buf = _pad_uint8_sequence ("4", "left:1,top:1,bottom:1", 0, &out_config);
  ASSERT_TRUE (out_buf != NULL);
  EXPECT_EQ (out_config.info.info[0].dimension[0], 5U);
  EXPECT_EQ (out_config.info.info[0].dimension[1], 3U);
  EXPECT_EQ (out_config.info.info[0].dimension[2], 0U);
  _check_padded_uint8 (gst_buffer_peek_memory (out_buf, 0), 0, 4, 1, 1, 0, 1, 1);
  gst_tensors_config_free (&out_config);
  gst_buffer_unref (out_buf);
}

/**
 * @brief Test for front/back padding of rank-1 and rank-2 tensors (#4960 G7).
 *        The output was zeros only, without the input, before.
 */
TEST (testTensorTransform, paddingFrontRankBelow3)
{
  GstTensorsConfig out_config;
  GstBuffer *out_buf;

  out_buf = _pad_uint8_sequence ("4:3", "front:1,back:1", 0, &out_config);
  ASSERT_TRUE (out_buf != NULL);
  EXPECT_EQ (out_config.info.info[0].dimension[0], 4U);
  EXPECT_EQ (out_config.info.info[0].dimension[1], 3U);
  EXPECT_EQ (out_config.info.info[0].dimension[2], 3U);
  EXPECT_EQ (out_config.info.info[0].dimension[3], 0U);
  _check_front_padded_uint8 (gst_buffer_peek_memory (out_buf, 0), 36, 12, 12);
  gst_tensors_config_free (&out_config);
  gst_buffer_unref (out_buf);

  out_buf = _pad_uint8_sequence ("4", "front:2", 0, &out_config);
  ASSERT_TRUE (out_buf != NULL);
  EXPECT_EQ (out_config.info.info[0].dimension[0], 4U);
  EXPECT_EQ (out_config.info.info[0].dimension[1], 1U);
  EXPECT_EQ (out_config.info.info[0].dimension[2], 3U);
  _check_front_padded_uint8 (gst_buffer_peek_memory (out_buf, 0), 12, 8, 4);
  gst_tensors_config_free (&out_config);
  gst_buffer_unref (out_buf);
}

/**
 * @brief Test for padding rank-2 tensors with layout:NHWC (#4960 G7), which
 *        swaps left/right with front/back before the missing dimensions are
 *        filled.
 */
TEST (testTensorTransform, paddingRank2NhwcLayout)
{
  GstTensorsConfig out_config;
  GstBuffer *out_buf;

  out_buf = _pad_uint8_sequence ("4:3", "left:1,layout:NHWC", 0, &out_config);
  ASSERT_TRUE (out_buf != NULL);
  EXPECT_EQ (out_config.info.info[0].dimension[0], 4U);
  EXPECT_EQ (out_config.info.info[0].dimension[1], 3U);
  EXPECT_EQ (out_config.info.info[0].dimension[2], 2U);
  _check_front_padded_uint8 (gst_buffer_peek_memory (out_buf, 0), 24, 12, 12);
  gst_tensors_config_free (&out_config);
  gst_buffer_unref (out_buf);

  out_buf = _pad_uint8_sequence ("4:3", "front:1,top:1,layout:NHWC", 0, &out_config);
  ASSERT_TRUE (out_buf != NULL);
  EXPECT_EQ (out_config.info.info[0].dimension[0], 5U);
  EXPECT_EQ (out_config.info.info[0].dimension[1], 4U);
  EXPECT_EQ (out_config.info.info[0].dimension[2], 0U);
  _check_padded_uint8 (gst_buffer_peek_memory (out_buf, 0), 0, 4, 3, 1, 0, 1, 0);
  gst_tensors_config_free (&out_config);
  gst_buffer_unref (out_buf);
}

/**
 * @brief Test that padding a rank-3 or rank-4 tensor keeps its dimension and
 *        data layout (#4960 G7).
 */
TEST (testTensorTransform, paddingRank3And4)
{
  GstTensorsConfig out_config;
  GstBuffer *out_buf;
  GstMemory *mem, *plane;
  GstMapInfo info;
  gsize n, i;
  guint mismatched = 0;

  out_buf = _pad_uint8_sequence ("4:3:1", "left:1,right:1,top:1", 0, &out_config);
  ASSERT_TRUE (out_buf != NULL);
  EXPECT_EQ (out_config.info.info[0].dimension[0], 6U);
  EXPECT_EQ (out_config.info.info[0].dimension[1], 4U);
  EXPECT_EQ (out_config.info.info[0].dimension[2], 1U);
  EXPECT_EQ (out_config.info.info[0].dimension[3], 0U);
  _check_padded_uint8 (gst_buffer_peek_memory (out_buf, 0), 0, 4, 3, 1, 1, 1, 0);
  gst_tensors_config_free (&out_config);
  gst_buffer_unref (out_buf);

  /* two 4:3 planes, each padded by one row on top and one plane in front */
  out_buf = _pad_uint8_sequence ("4:3:1:2", "top:1,front:1", 0, &out_config);
  ASSERT_TRUE (out_buf != NULL);
  EXPECT_EQ (out_config.info.info[0].dimension[0], 4U);
  EXPECT_EQ (out_config.info.info[0].dimension[1], 4U);
  EXPECT_EQ (out_config.info.info[0].dimension[2], 2U);
  EXPECT_EQ (out_config.info.info[0].dimension[3], 2U);
  mem = gst_buffer_peek_memory (out_buf, 0);
  ASSERT_EQ (gst_memory_get_sizes (mem, NULL, NULL), 64U);

  for (n = 0; n < 2; n++) {
    /* the front plane of each 4:4:2 block is all zero */
    plane = gst_memory_share (mem, n * 32, 16);
    _check_front_padded_uint8 (plane, 16, 0, 0);
    gst_memory_unref (plane);

    /* then a zero row and the n-th input plane (12 + 1 .. 12 + 12 for n = 1) */
    plane = gst_memory_share (mem, n * 32 + 16, 16);
    ASSERT_TRUE (gst_memory_map (plane, &info, GST_MAP_READ));
    for (i = 0; i < 16; i++) {
      guint8 expected = (i < 4) ? 0 : (guint8) (n * 12 + i - 4 + 1);
      if (info.data[i] != expected)
        mismatched++;
    }
    gst_memory_unmap (plane, &info);
    gst_memory_unref (plane);
  }
  EXPECT_EQ (mismatched, 0U);

  gst_tensors_config_free (&out_config);
  gst_buffer_unref (out_buf);
}

/**
 * @brief Push a flexible uint8 tensor of the given dimension, filled by
 *        _new_uint8_sequence() with the given payload size (#4960 G7).
 */
static GstFlowReturn
_push_flex_uint8_sequence (GstHarness *h, guint d0, guint d1, gsize size)
{
  GstBuffer *in_buf = _new_uint8_sequence (h, size);
  GstTensorMetaInfo meta;
  GstMemory *mem;

  gst_tensor_meta_info_init (&meta);
  meta.type = _NNS_UINT8;
  meta.dimension[0] = d0;
  meta.dimension[1] = d1;
  meta.format = _NNS_TENSOR_FORMAT_FLEXIBLE;
  mem = gst_tensor_meta_info_append_header (&meta, gst_buffer_peek_memory (in_buf, 0));
  gst_buffer_replace_all_memory (in_buf, mem);

  return gst_harness_push (h, in_buf);
}

/**
 * @brief Test for padding a rank-2 tensor from a flexible stream (#4960 G7).
 *        The dimension comes from the header of each buffer.
 */
TEST (testTensorTransform, paddingRank2FlexibleInput)
{
  GstHarness *h;
  GstTensorMetaInfo meta;
  GstBuffer *out_buf;
  GstMemory *mem;
  gsize hsize;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  g_object_set (h->element, "mode", GTT_PADDING, "option", "left:1,top:1,bottom:1", NULL);
  gst_harness_set_src_caps_str (h, "other/tensors,format=flexible,framerate=0/1");

  EXPECT_EQ (_push_flex_uint8_sequence (h, 4, 3, 12), GST_FLOW_OK);
  out_buf = gst_harness_try_pull (h);
  ASSERT_TRUE (out_buf != NULL);
  mem = gst_buffer_peek_memory (out_buf, 0);
  ASSERT_TRUE (gst_tensor_meta_info_parse_memory (&meta, mem));
  EXPECT_EQ (meta.dimension[0], 5U);
  EXPECT_EQ (meta.dimension[1], 5U);
  EXPECT_EQ (meta.dimension[2], 0U);
  hsize = gst_tensor_meta_info_get_header_size (&meta);
  _check_padded_uint8 (mem, hsize, 4, 3, 1, 0, 1, 1);
  gst_buffer_unref (out_buf);

  gst_harness_teardown (h);
}

/**
 * @brief Test that a rank-2 buffer smaller than its caps is refused instead of
 *        padded (#4960 G7).
 */
TEST (testTensorTransform, paddingRank2ShortBuffer_n)
{
  GstTensorsConfig out_config;
  GstBuffer *out_buf;

  out_buf = _pad_uint8_sequence ("4:3", "left:1,front:1", 8, &out_config);
  EXPECT_TRUE (out_buf == NULL);
  if (out_buf)
    gst_buffer_unref (out_buf);
  gst_tensors_config_free (&out_config);
}

/**
 * @brief Test that a flexible rank-2 buffer whose payload is smaller than its
 *        header describes is refused instead of padded (#4960 G7).
 */
TEST (testTensorTransform, paddingRank2FlexibleShortPayload_n)
{
  GstHarness *h;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  g_object_set (h->element, "mode", GTT_PADDING, "option", "left:1,top:1", NULL);
  gst_harness_set_src_caps_str (h, "other/tensors,format=flexible,framerate=0/1");

  EXPECT_EQ (_push_flex_uint8_sequence (h, 4, 3, 8), GST_FLOW_ERROR);
  EXPECT_EQ (gst_harness_buffers_received (h), 0U);

  gst_harness_teardown (h);
}

/**
 * @brief Test for changing to a mode that does not fit a static input while
 *        the output is flexible (#4933). The flexible caps cannot refuse it,
 *        so the buffer is refused instead.
 */
TEST (testTensorTransform, modeNotFitFlexibleOutputWhileStreaming_n)
{
  GstHarness *h;
  GstTensorsConfig config;
  GstBuffer *out_buf;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  g_object_set (h->element, "mode", GTT_ARITHMETIC, "option", "add:1", NULL);
  gst_harness_set_sink_caps_str (h, GST_TENSORS_FLEX_CAP_DEFAULT);

  gst_tensors_config_init (&config);
  config.info.num_tensors = 1U;
  config.info.info[0].type = _NNS_UINT8;
  gst_tensor_parse_dimension ("4:3", config.info.info[0].dimension);
  config.rate_n = 0;
  config.rate_d = 1;

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));

  EXPECT_EQ (gst_harness_push (h, _new_uint8_sequence (h, 12)), GST_FLOW_OK);
  out_buf = gst_harness_try_pull (h);
  ASSERT_TRUE (out_buf != NULL);
  gst_buffer_unref (out_buf);

  /* the tensor has no third dimension for the second one to move to */
  g_object_set (h->element, "mode", GTT_DIMCHG, "option", "1:2", NULL);

  EXPECT_EQ (gst_harness_push (h, _new_uint8_sequence (h, 12)), GST_FLOW_ERROR);
  EXPECT_EQ (gst_harness_buffers_received (h), 1U);

  gst_harness_teardown (h);
}

/**
 * @brief Test for a mode that does not fit a static input whose output is
 *        flexible, set before the caps are negotiated. The flexible caps
 *        cannot refuse it, so the caps are refused at set_caps instead of
 *        producing a tensor without a valid header.
 */
TEST (testTensorTransform, dimchgStaticToFlexibleShortRank_n)
{
  GstHarness *h;
  GstTensorsConfig config;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  g_object_set (h->element, "mode", GTT_DIMCHG, "option", "1:2", NULL);
  gst_harness_set_sink_caps_str (h, GST_TENSORS_FLEX_CAP_DEFAULT);

  gst_tensors_config_init (&config);
  config.info.num_tensors = 1U;
  config.info.info[0].type = _NNS_UINT8;
  gst_tensor_parse_dimension ("4:3", config.info.info[0].dimension);
  config.rate_n = 0;
  config.rate_d = 1;

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));

  EXPECT_EQ (gst_harness_push (h, _new_uint8_sequence (h, 12)), GST_FLOW_NOT_NEGOTIATED);
  EXPECT_EQ (gst_harness_buffers_received (h), 0U);

  gst_harness_teardown (h);
}

/**
 * @brief Meta whose copy changes a property of tensor_transform, to set it
 *        after the element checked for a pending renegotiation and before it
 *        transforms the buffer.
 */
typedef struct {
  GstMeta meta; /**< parent */
  GstElement *element; /**< tensor_transform to be changed */
  const gchar *option; /**< new option */
} TransformPropHookMeta;

/**
 * @brief Number of times the hook meta changed the option
 */
static guint _prop_hook_count = 0;

/**
 * @brief Get the API type of the hook meta
 */
static GType
_prop_hook_meta_api_get_type (void)
{
  static GType type = 0;
  static const gchar *tags[] = { NULL };

  if (g_once_init_enter (&type)) {
    GType _type = gst_meta_api_type_register ("TransformPropHookMetaAPI", tags);
    g_once_init_leave (&type, _type);
  }

  return type;
}

/**
 * @brief Initialize the hook meta
 */
static gboolean
_prop_hook_meta_init (GstMeta *meta, gpointer params, GstBuffer *buffer)
{
  TransformPropHookMeta *hook = (TransformPropHookMeta *) meta;

  UNUSED (params);
  UNUSED (buffer);

  hook->element = NULL;
  hook->option = NULL;
  return TRUE;
}

/**
 * @brief Change the option when the base transform copies the metadata
 */
static gboolean
_prop_hook_meta_transform (GstBuffer *dest, GstMeta *meta, GstBuffer *buffer,
    GQuark type, gpointer data)
{
  TransformPropHookMeta *hook = (TransformPropHookMeta *) meta;

  UNUSED (dest);
  UNUSED (buffer);
  UNUSED (type);
  UNUSED (data);

  if (hook->element && hook->option) {
    g_object_set (hook->element, "option", hook->option, NULL);
    _prop_hook_count++;
  }

  return TRUE;
}

/**
 * @brief Get the info of the hook meta
 */
static const GstMetaInfo *
_prop_hook_meta_get_info (void)
{
  static const GstMetaInfo *info = NULL;

  if (g_once_init_enter (&info)) {
    const GstMetaInfo *_info = gst_meta_register (_prop_hook_meta_api_get_type (),
        "TransformPropHookMeta", sizeof (TransformPropHookMeta),
        _prop_hook_meta_init, NULL, _prop_hook_meta_transform);
    g_once_init_leave (&info, _info);
  }

  return info;
}

/**
 * @brief Test for a property change that lands after the element checked for
 *        a pending renegotiation (#4933). The buffer caught in between is
 *        dropped, and the next one goes out with the renegotiated caps.
 */
TEST (testTensorTransform, optionChangeBeforeTransform)
{
  GstHarness *h;
  GstTensorsConfig config, out_config;
  GstBuffer *in_buf, *out_buf;
  TransformPropHookMeta *hook;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  g_object_set (h->element, "mode", GTT_PADDING, "option", "left:1,right:1", NULL);

  gst_tensors_config_init (&config);
  config.info.num_tensors = 1U;
  config.info.info[0].type = _NNS_UINT8;
  gst_tensor_parse_dimension ("4:3:1:1", config.info.info[0].dimension);
  config.rate_n = 0;
  config.rate_d = 1;

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));

  EXPECT_EQ (gst_harness_push (h, _new_uint8_sequence (h, 12)), GST_FLOW_OK);
  out_buf = gst_harness_try_pull (h);
  ASSERT_TRUE (out_buf != NULL);
  gst_buffer_unref (out_buf);

  _prop_hook_count = 0;
  in_buf = _new_uint8_sequence (h, 12);
  hook = (TransformPropHookMeta *) gst_buffer_add_meta (
      in_buf, _prop_hook_meta_get_info (), NULL);
  ASSERT_TRUE (hook != NULL);
  hook->element = h->element;
  hook->option = "left:2,right:2,top:1,bottom:1";

  EXPECT_EQ (gst_harness_push (h, in_buf), GST_FLOW_OK);
  EXPECT_EQ (_prop_hook_count, 1U);
  EXPECT_EQ (gst_harness_buffers_received (h), 1U);

  EXPECT_EQ (gst_harness_push (h, _new_uint8_sequence (h, 12)), GST_FLOW_OK);
  out_buf = gst_harness_try_pull (h);
  ASSERT_TRUE (out_buf != NULL);
  ASSERT_TRUE (_get_harness_sink_config (h, &out_config));
  EXPECT_EQ (gst_buffer_get_size (out_buf),
      gst_tensors_info_get_size (&out_config.info, 0));
  _check_padded_uint8 (gst_buffer_peek_memory (out_buf, 0), 0, 4, 3, 2, 2, 1, 1);
  gst_tensors_config_free (&out_config);
  gst_buffer_unref (out_buf);

  gst_harness_teardown (h);
}

/**
 * @brief Test for setting the properties to what the element already does
 *        (#4933). A rejected option, the same option, the same mode and the
 *        same apply list are no change, so they do not ask for a
 *        renegotiation, while a new option or apply list does.
 */
TEST (testTensorTransform, unchangedPropsKeepNegotiation)
{
  GstHarness *h;
  GstTensorsConfig config;
  GstBuffer *out_buf;
  GstPad *srcpad;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  g_object_set (h->element, "mode", GTT_ARITHMETIC, "option", "add:1", NULL);

  gst_tensors_config_init (&config);
  config.info.num_tensors = 1U;
  config.info.info[0].type = _NNS_UINT8;
  gst_tensor_parse_dimension ("5", config.info.info[0].dimension);
  config.rate_n = 0;
  config.rate_d = 1;

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));

  /* the first buffer consumes the reconfiguration pending since the start */
  EXPECT_EQ (gst_harness_push (h, _new_uint8_sequence (h, 5)), GST_FLOW_OK);
  out_buf = gst_harness_try_pull (h);
  ASSERT_TRUE (out_buf != NULL);
  gst_buffer_unref (out_buf);

  srcpad = gst_element_get_static_pad (h->element, "src");
  EXPECT_FALSE (gst_pad_needs_reconfigure (srcpad));

  g_object_set (h->element, "option", "nonsense", NULL);
  EXPECT_FALSE (gst_pad_needs_reconfigure (srcpad));

  g_object_set (h->element, "option", "add:1", NULL);
  EXPECT_FALSE (gst_pad_needs_reconfigure (srcpad));

  g_object_set (h->element, "mode", GTT_ARITHMETIC, NULL);
  EXPECT_FALSE (gst_pad_needs_reconfigure (srcpad));

  /* no tensor selected is what the element starts with */
  g_object_set (h->element, "apply", "", NULL);
  EXPECT_FALSE (gst_pad_needs_reconfigure (srcpad));

  g_object_set (h->element, "apply", "0,1", NULL);
  EXPECT_TRUE (gst_pad_check_reconfigure (srcpad));

  g_object_set (h->element, "apply", "0,1", NULL);
  EXPECT_FALSE (gst_pad_needs_reconfigure (srcpad));

  g_object_set (h->element, "apply", "0", NULL);
  EXPECT_TRUE (gst_pad_check_reconfigure (srcpad));

  g_object_set (h->element, "option", "add:2", NULL);
  EXPECT_TRUE (gst_pad_needs_reconfigure (srcpad));

  gst_object_unref (srcpad);
  gst_harness_teardown (h);
}

/**
 * @brief Test for a change whose renegotiation never runs (#4933). If the
 *        pending reconfiguration is consumed elsewhere, the output does not
 *        match the negotiated caps and the buffer is refused, not written.
 */
TEST (testTensorTransform, staleConfigWithoutRenegotiation_n)
{
  GstHarness *h;
  GstTensorsConfig config;
  GstBuffer *out_buf;
  GstPad *srcpad;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  g_object_set (h->element, "mode", GTT_PADDING, "option", "left:1,right:1", NULL);

  gst_tensors_config_init (&config);
  config.info.num_tensors = 1U;
  config.info.info[0].type = _NNS_UINT8;
  gst_tensor_parse_dimension ("4:3:1:1", config.info.info[0].dimension);
  config.rate_n = 0;
  config.rate_d = 1;

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));

  EXPECT_EQ (gst_harness_push (h, _new_uint8_sequence (h, 12)), GST_FLOW_OK);
  out_buf = gst_harness_try_pull (h);
  ASSERT_TRUE (out_buf != NULL);
  gst_buffer_unref (out_buf);

  g_object_set (h->element, "option", "left:2,right:2", NULL);

  /* take the flag the base class would renegotiate on */
  srcpad = gst_element_get_static_pad (h->element, "src");
  EXPECT_TRUE (gst_pad_check_reconfigure (srcpad));
  gst_object_unref (srcpad);

  EXPECT_EQ (gst_harness_push (h, _new_uint8_sequence (h, 12)), GST_FLOW_NOT_NEGOTIATED);
  EXPECT_EQ (gst_harness_buffers_received (h), 1U);

  gst_harness_teardown (h);
}

/**
 * @brief Data for the query probe changing the option of tensor_transform
 */
typedef struct {
  GstElement *element; /**< tensor_transform to be changed */
  GstQueryType type; /**< query to change the option in */
  const gchar *options[2]; /**< options to set in turn */
  guint remaining; /**< number of changes still to make */
  guint changes; /**< number of changes made */
} transform_query_hook_s;

/**
 * @brief Query probe changing the option while a downstream query is made,
 *        which stands in for an application thread setting it during the
 *        renegotiation of a previous change.
 */
static GstPadProbeReturn
_transform_query_hook_probe (GstPad *pad, GstPadProbeInfo *info, gpointer user_data)
{
  transform_query_hook_s *hook = (transform_query_hook_s *) user_data;
  GstQuery *query = GST_PAD_PROBE_INFO_QUERY (info);

  UNUSED (pad);

  if ((GST_PAD_PROBE_INFO_TYPE (info) & GST_PAD_PROBE_TYPE_PUSH)
      && GST_QUERY_TYPE (query) == hook->type && hook->remaining > 0) {
    g_object_set (hook->element, "option", hook->options[hook->changes % 2], NULL);
    hook->changes++;
    hook->remaining--;
  }

  return GST_PAD_PROBE_OK;
}

/**
 * @brief Pull the output of a typecast transform fed by
 *        _new_uint8_sequence (h, 8) and check that it went out as float64.
 */
static void
_check_typecast_float64 (GstHarness *h)
{
  GstTensorsConfig out_config;
  GstBuffer *out_buf;
  GstMapInfo info;
  guint i;

  out_buf = gst_harness_try_pull (h);
  ASSERT_TRUE (out_buf != NULL);
  ASSERT_TRUE (_get_harness_sink_config (h, &out_config));
  EXPECT_EQ (out_config.info.info[0].type, _NNS_FLOAT64);
  gst_tensors_config_free (&out_config);

  ASSERT_TRUE (gst_buffer_map (out_buf, &info, GST_MAP_READ));
  EXPECT_EQ (info.size, 8 * sizeof (double));
  if (info.size == 8 * sizeof (double)) {
    for (i = 0; i < 8; i++)
      EXPECT_DOUBLE_EQ (((double *) info.data)[i], (double) (i + 1));
  }
  gst_buffer_unmap (out_buf, &info);
  gst_buffer_unref (out_buf);
}

/**
 * @brief Count the warnings the element posted on the bus, and drop them
 */
static guint
_pop_element_warnings (GstBus *bus, GstElement *element)
{
  GstMessage *msg;
  guint count = 0;

  while ((msg = gst_bus_pop_filtered (bus, GST_MESSAGE_WARNING)) != NULL) {
    if (GST_MESSAGE_SRC (msg) == GST_OBJECT_CAST (element))
      count++;
    gst_message_unref (msg);
  }

  return count;
}

/**
 * @brief Set up a typecast transform of 8 uint8 elements to float32, push
 *        one buffer through it, and change the option to the given type.
 * @param option the type the option is changed to after the first buffer
 * @param sink_caps caps the harness sink accepts, or NULL for any
 * @param bus bus set on the element to collect its messages
 * @return the harness, to be released with _teardown_typecast_harness()
 */
static GstHarness *
_new_typecast_harness_changed_to (const gchar *option, const gchar *sink_caps, GstBus *bus)
{
  GstHarness *h = gst_harness_new ("tensor_transform");
  GstTensorsConfig config;
  GstBuffer *out_buf;

  gst_element_set_bus (h->element, bus);
  g_object_set (h->element, "mode", GTT_TYPECAST, "option", "float32", NULL);
  g_object_set (h->element, "acceleration", (gboolean) FALSE, NULL);
  if (sink_caps)
    gst_harness_set_sink_caps_str (h, sink_caps);

  gst_tensors_config_init (&config);
  config.info.num_tensors = 1U;
  config.info.info[0].type = _NNS_UINT8;
  gst_tensor_parse_dimension ("8", config.info.info[0].dimension);
  config.rate_n = 0;
  config.rate_d = 1;

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));

  if (gst_harness_push (h, _new_uint8_sequence (h, 8)) == GST_FLOW_OK) {
    out_buf = gst_harness_try_pull (h);
    if (out_buf)
      gst_buffer_unref (out_buf);
  }

  g_object_set (h->element, "option", option, NULL);
  _pop_element_warnings (bus, h->element);
  return h;
}

/**
 * @brief Tear down a harness made by _new_typecast_harness_changed_to()
 */
static void
_teardown_typecast_harness (GstHarness *h, GstBus *bus)
{
  gst_harness_teardown (h);
  gst_bus_set_flushing (bus, TRUE);
  gst_object_unref (bus);
}

/**
 * @brief Test for a second change landing while the first one is being
 *        renegotiated, during the query that asks downstream to accept the
 *        new caps (#4933). The element negotiates again with the latest
 *        values instead of stopping the stream.
 */
TEST (testTensorTransform, secondChangeDuringAcceptCaps)
{
  transform_query_hook_s hook
      = { NULL, GST_QUERY_ACCEPT_CAPS, { "float64", "float64" }, 1U, 0U };
  GstBus *bus = gst_bus_new ();
  GstHarness *h;
  gulong probe_id;

  h = _new_typecast_harness_changed_to ("int32", NULL, bus);
  ASSERT_EQ (gst_harness_buffers_received (h), 1U);

  hook.element = h->element;
  probe_id = gst_pad_add_probe (h->sinkpad, GST_PAD_PROBE_TYPE_QUERY_DOWNSTREAM,
      _transform_query_hook_probe, &hook, NULL);

  EXPECT_EQ (gst_harness_push (h, _new_uint8_sequence (h, 8)), GST_FLOW_OK);
  EXPECT_EQ (hook.changes, 1U);
  /* the attempt the second change interrupted, and no other */
  EXPECT_EQ (_pop_element_warnings (bus, h->element), 1U);
  _check_typecast_float64 (h);

  gst_pad_remove_probe (h->sinkpad, probe_id);
  _teardown_typecast_harness (h, bus);
}

/**
 * @brief Test for a second change landing during the peer caps query of a
 *        renegotiation while downstream also accepts flexible tensors
 *        (#4933). That buffer may go out as a flexible tensor; either way it
 *        describes its own data, and the next buffer is negotiated as a
 *        static tensor of the latest type.
 */
TEST (testTensorTransform, secondChangeDuringCapsQueryFlexibleSink)
{
  transform_query_hook_s hook
      = { NULL, GST_QUERY_CAPS, { "float64", "float64" }, 1U, 0U };
  GstBus *bus = gst_bus_new ();
  GstTensorsConfig out_config;
  GstTensorMetaInfo meta;
  GstHarness *h;
  GstBuffer *out_buf;
  GstMapInfo info;
  gsize hsize = 0;
  gulong probe_id;
  guint i;

  h = _new_typecast_harness_changed_to ("int32", NULL, bus);
  ASSERT_EQ (gst_harness_buffers_received (h), 1U);

  hook.element = h->element;
  probe_id = gst_pad_add_probe (h->sinkpad, GST_PAD_PROBE_TYPE_QUERY_DOWNSTREAM,
      _transform_query_hook_probe, &hook, NULL);

  EXPECT_EQ (gst_harness_push (h, _new_uint8_sequence (h, 8)), GST_FLOW_OK);
  EXPECT_EQ (hook.changes, 1U);
  gst_pad_remove_probe (h->sinkpad, probe_id);

  out_buf = gst_harness_try_pull (h);
  ASSERT_TRUE (out_buf != NULL);
  ASSERT_TRUE (_get_harness_sink_config (h, &out_config));

  if (gst_tensors_config_is_flexible (&out_config)) {
    ASSERT_EQ (gst_buffer_n_memory (out_buf), 1U);
    ASSERT_TRUE (gst_tensor_meta_info_parse_memory (
        &meta, gst_buffer_peek_memory (out_buf, 0)));
    EXPECT_EQ (meta.type, _NNS_FLOAT64);
    EXPECT_EQ (meta.dimension[0], 8U);
    hsize = gst_tensor_meta_info_get_header_size (&meta);
  } else {
    EXPECT_EQ (out_config.info.info[0].type, _NNS_FLOAT64);
  }
  gst_tensors_config_free (&out_config);

  ASSERT_TRUE (gst_buffer_map (out_buf, &info, GST_MAP_READ));
  EXPECT_EQ (info.size, hsize + 8 * sizeof (double));
  if (info.size == hsize + 8 * sizeof (double)) {
    for (i = 0; i < 8; i++)
      EXPECT_DOUBLE_EQ (((double *) (info.data + hsize))[i], (double) (i + 1));
  }
  gst_buffer_unmap (out_buf, &info);
  gst_buffer_unref (out_buf);

  EXPECT_EQ (gst_harness_push (h, _new_uint8_sequence (h, 8)), GST_FLOW_OK);
  _check_typecast_float64 (h);

  _teardown_typecast_harness (h, bus);
}

/**
 * @brief Test for a change downstream refuses, with no other change during
 *        its negotiation (#4933). The element negotiates once and reports
 *        not-negotiated, instead of trying again with the same values.
 */
TEST (testTensorTransform, refusedChangeNegotiatedOnce_n)
{
  GstBus *bus = gst_bus_new ();
  GstHarness *h;

  h = _new_typecast_harness_changed_to ("float64",
      "other/tensors,format=static,num_tensors=1,types=float32,dimensions=8:1:1:1,framerate=0/1",
      bus);
  ASSERT_EQ (gst_harness_buffers_received (h), 1U);

  EXPECT_EQ (gst_harness_push (h, _new_uint8_sequence (h, 8)), GST_FLOW_NOT_NEGOTIATED);
  EXPECT_EQ (_pop_element_warnings (bus, h->element), 1U);
  EXPECT_EQ (gst_harness_buffers_received (h), 1U);

  _teardown_typecast_harness (h, bus);
}

/**
 * @brief Test for property changes that keep landing during renegotiation
 *        (#4933). The element gives up after a bounded number of attempts
 *        and reports not-negotiated, and negotiates again once the changes
 *        stop.
 */
TEST (testTensorTransform, renegotiationAttemptsBounded_n)
{
  transform_query_hook_s hook
      = { NULL, GST_QUERY_ACCEPT_CAPS, { "int32", "float64" }, 1000U, 0U };
  GstBus *bus = gst_bus_new ();
  GstHarness *h;
  gulong probe_id;

  h = _new_typecast_harness_changed_to ("uint16", NULL, bus);
  ASSERT_EQ (gst_harness_buffers_received (h), 1U);

  hook.element = h->element;
  probe_id = gst_pad_add_probe (h->sinkpad, GST_PAD_PROBE_TYPE_QUERY_DOWNSTREAM,
      _transform_query_hook_probe, &hook, NULL);

  /* every attempt sees a new change, so the attempts have to stop somewhere */
  EXPECT_EQ (gst_harness_push (h, _new_uint8_sequence (h, 8)), GST_FLOW_NOT_NEGOTIATED);
  EXPECT_GT (hook.changes, 1U);
  EXPECT_LT (hook.changes, 1000U);
  /* gsttensor_transform.md documents 8 attempts per buffer */
  EXPECT_EQ (_pop_element_warnings (bus, h->element), 8U);
  EXPECT_EQ (gst_harness_buffers_received (h), 1U);

  gst_pad_remove_probe (h->sinkpad, probe_id);

  g_object_set (h->element, "option", "float64", NULL);
  EXPECT_EQ (gst_harness_push (h, _new_uint8_sequence (h, 8)), GST_FLOW_OK);
  _check_typecast_float64 (h);

  _teardown_typecast_harness (h, bus);
}

/**
 * @brief Data for the pipeline changing the option of tensor_transform
 */
typedef struct {
  GstElement *transform; /**< tensor_transform to be changed */
  const gchar *options[2]; /**< options to toggle */
  guint period; /**< change the option every period buffers */
  guint count; /**< buffers arrived at tensor_transform */
  guint received; /**< buffers arrived at the sink */
  guint mismatched; /**< buffers at the sink not matching their caps */
  guint caps_seen; /**< caps events arrived at the sink */
} transform_pipeline_data_s;

/**
 * @brief Probe on the sink pad of tensor_transform toggling the option
 */
static GstPadProbeReturn
_transform_toggle_probe (GstPad *pad, GstPadProbeInfo *info, gpointer user_data)
{
  transform_pipeline_data_s *data = (transform_pipeline_data_s *) user_data;

  UNUSED (pad);
  UNUSED (info);

  if (data->count > 0 && data->count % data->period == 0)
    g_object_set (data->transform, "option",
        data->options[(data->count / data->period) % 2], NULL);

  data->count++;
  return GST_PAD_PROBE_OK;
}

/**
 * @brief Probe on the sink pad of the sink comparing each buffer with its caps
 */
static GstPadProbeReturn
_transform_sink_check_probe (GstPad *pad, GstPadProbeInfo *info, gpointer user_data)
{
  transform_pipeline_data_s *data = (transform_pipeline_data_s *) user_data;
  GstTensorsConfig config;
  GstCaps *caps;

  if (GST_PAD_PROBE_INFO_TYPE (info) & GST_PAD_PROBE_TYPE_BUFFER) {
    data->received++;

    gst_tensors_config_init (&config);
    caps = gst_pad_get_current_caps (pad);
    if (!caps || !gst_tensors_config_from_caps (&config, caps, TRUE)
        || gst_buffer_get_size (GST_PAD_PROBE_INFO_BUFFER (info))
               != gst_tensors_info_get_size (&config.info, 0))
      data->mismatched++;

    if (caps)
      gst_caps_unref (caps);
    gst_tensors_config_free (&config);
  } else if (GST_EVENT_TYPE (GST_PAD_PROBE_INFO_EVENT (info)) == GST_EVENT_CAPS) {
    data->caps_seen++;
  }

  return GST_PAD_PROBE_OK;
}

/**
 * @brief Run a pipeline of tensor_transform named "tr" and a sink named
 *        "sink", toggling the option of the transform while it streams.
 * @return the type of the message that ended the stream,
 *         GST_MESSAGE_UNKNOWN on a timeout, or GST_MESSAGE_ANY if the
 *         description does not parse or lacks "tr" or "sink".
 */
static GstMessageType
_run_transform_toggle_pipeline (const gchar *description, transform_pipeline_data_s *data)
{
  GstElement *pipeline, *sink;
  GstPad *pad;
  GstBus *bus;
  GstMessage *msg;
  GstMessageType type = GST_MESSAGE_UNKNOWN;

  pipeline = gst_parse_launch (description, NULL);
  if (pipeline == NULL)
    return GST_MESSAGE_ANY;

  data->transform = gst_bin_get_by_name (GST_BIN (pipeline), "tr");
  sink = gst_bin_get_by_name (GST_BIN (pipeline), "sink");
  if (data->transform == NULL || sink == NULL) {
    g_clear_object (&data->transform);
    g_clear_object (&sink);
    gst_object_unref (pipeline);
    return GST_MESSAGE_ANY;
  }

  pad = gst_element_get_static_pad (data->transform, "sink");
  gst_pad_add_probe (pad, GST_PAD_PROBE_TYPE_BUFFER, _transform_toggle_probe, data, NULL);
  gst_object_unref (pad);

  pad = gst_element_get_static_pad (sink, "sink");
  gst_pad_add_probe (pad,
      (GstPadProbeType) (GST_PAD_PROBE_TYPE_BUFFER | GST_PAD_PROBE_TYPE_EVENT_DOWNSTREAM),
      _transform_sink_check_probe, data, NULL);
  gst_object_unref (pad);

  /* the stream may fail before the state change completes, so ask the bus */
  gst_element_set_state (pipeline, GST_STATE_PLAYING);
  bus = gst_element_get_bus (pipeline);
  msg = gst_bus_timed_pop_filtered (bus, 10 * GST_SECOND,
      (GstMessageType) (GST_MESSAGE_EOS | GST_MESSAGE_ERROR));
  if (msg) {
    type = GST_MESSAGE_TYPE (msg);
    gst_message_unref (msg);
  }
  gst_object_unref (bus);

  setPipelineStateSync (pipeline, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT);
  gst_object_unref (sink);
  gst_object_unref (data->transform);
  gst_object_unref (pipeline);
  data->transform = NULL;

  return type;
}

/**
 * @brief Test for changing the padding in a playing pipeline (#4933). Every
 *        change renegotiates the caps down to the sink, and every buffer the
 *        sink receives is as large as its caps describe.
 */
TEST (testTensorTransform, paddingChangeInPipeline)
{
  const gchar *description
      = "videotestsrc num-buffers=30 ! "
        "video/x-raw,format=GRAY8,width=4,height=4,framerate=30/1 ! "
        "tensor_converter ! tensor_transform name=tr mode=padding option=left:1,right:1 ! "
        "fakesink name=sink sync=false";
  transform_pipeline_data_s data = { NULL,
    { "left:1,right:1", "left:2,right:2,top:1,bottom:1" }, 5U, 0U, 0U, 0U, 0U };

  EXPECT_EQ (_run_transform_toggle_pipeline (description, &data), GST_MESSAGE_EOS);

  EXPECT_EQ (data.count, 30U);
  EXPECT_EQ (data.received, 30U);
  EXPECT_EQ (data.mismatched, 0U);
  /* the initial caps and one for each of the five changes */
  EXPECT_GE (data.caps_seen, 6U);
}

/**
 * @brief Test for changing the type in a playing pipeline whose downstream
 *        accepts only the first output (#4933). The stream stops with an
 *        error instead of going on with a type nobody negotiated.
 */
TEST (testTensorTransform, typecastChangeRefusedDownstream_n)
{
  const gchar *description
      = "videotestsrc num-buffers=30 ! "
        "video/x-raw,format=GRAY8,width=4,height=4,framerate=30/1 ! "
        "tensor_converter ! tensor_transform name=tr mode=typecast option=uint16 ! "
        "other/tensors,format=static,num_tensors=1,types=uint16 ! "
        "fakesink name=sink sync=false";
  transform_pipeline_data_s data = { NULL, { "uint16", "float32" }, 3U, 0U, 0U, 0U, 0U };

  EXPECT_EQ (_run_transform_toggle_pipeline (description, &data), GST_MESSAGE_ERROR);

  EXPECT_EQ (data.received, 3U);
  EXPECT_EQ (data.mismatched, 0U);
}

/**
 * @brief Data for the pipeline changing the option again during the peer
 *        caps query of a renegotiation
 */
typedef struct {
  transform_pipeline_data_s check; /**< buffers and caps seen at the sink */
  transform_query_hook_s hook; /**< second change, made from the query */
  GstPad *hook_pad; /**< pad the query probe is added to once armed */
} transform_second_change_s;

/**
 * @brief Buffer probe on tensor_transform making the first change at the
 *        sixth buffer and arming the query probe for the second one
 */
static GstPadProbeReturn
_transform_first_change_probe (GstPad *pad, GstPadProbeInfo *info, gpointer user_data)
{
  transform_second_change_s *data = (transform_second_change_s *) user_data;

  UNUSED (pad);
  UNUSED (info);

  if (data->check.count == 5U) {
    g_object_set (data->hook.element, "option", "int32", NULL);
    gst_pad_add_probe (data->hook_pad, GST_PAD_PROBE_TYPE_QUERY_DOWNSTREAM,
        _transform_query_hook_probe, &data->hook, NULL);
  }

  data->check.count++;
  return GST_PAD_PROBE_OK;
}

/**
 * @brief Test for a second change landing during the peer caps query of the
 *        first one's renegotiation, with a downstream that takes static caps
 *        only (#4933). The stream reaches EOS with the latest type, and every
 *        buffer at the sink matches its caps.
 */
TEST (testTensorTransform, secondChangeDuringPeerCapsQuery)
{
  const gchar *description
      = "videotestsrc num-buffers=30 ! "
        "video/x-raw,format=GRAY8,width=4,height=4,framerate=30/1 ! "
        "tensor_converter ! tensor_transform name=tr mode=typecast option=float32 ! "
        "capsfilter name=cf caps=other/tensors,format=static ! "
        "fakesink name=sink sync=false";
  transform_second_change_s data;
  GstElement *pipeline, *sink, *cf;
  GstTensorsConfig config;
  GstCaps *caps;
  GstPad *pad;
  GstBus *bus;
  GstMessage *msg;
  GstMessageType type = GST_MESSAGE_UNKNOWN;

  memset (&data, 0, sizeof (data));
  data.hook.type = GST_QUERY_CAPS;
  data.hook.options[0] = data.hook.options[1] = "float64";
  data.hook.remaining = 1U;

  pipeline = gst_parse_launch (description, NULL);
  ASSERT_TRUE (pipeline != nullptr);

  data.hook.element = gst_bin_get_by_name (GST_BIN (pipeline), "tr");
  sink = gst_bin_get_by_name (GST_BIN (pipeline), "sink");
  cf = gst_bin_get_by_name (GST_BIN (pipeline), "cf");
  ASSERT_TRUE (data.hook.element != nullptr);
  ASSERT_TRUE (sink != nullptr);
  ASSERT_TRUE (cf != nullptr);
  data.hook_pad = gst_element_get_static_pad (cf, "sink");

  pad = gst_element_get_static_pad (data.hook.element, "sink");
  gst_pad_add_probe (pad, GST_PAD_PROBE_TYPE_BUFFER,
      _transform_first_change_probe, &data, NULL);
  gst_object_unref (pad);

  pad = gst_element_get_static_pad (sink, "sink");
  gst_pad_add_probe (pad,
      (GstPadProbeType) (GST_PAD_PROBE_TYPE_BUFFER | GST_PAD_PROBE_TYPE_EVENT_DOWNSTREAM),
      _transform_sink_check_probe, &data.check, NULL);

  gst_element_set_state (pipeline, GST_STATE_PLAYING);
  bus = gst_element_get_bus (pipeline);
  msg = gst_bus_timed_pop_filtered (bus, 10 * GST_SECOND,
      (GstMessageType) (GST_MESSAGE_EOS | GST_MESSAGE_ERROR));
  if (msg) {
    type = GST_MESSAGE_TYPE (msg);
    gst_message_unref (msg);
  }
  gst_object_unref (bus);

  EXPECT_EQ (type, GST_MESSAGE_EOS);
  EXPECT_EQ (data.hook.changes, 1U);
  EXPECT_EQ (data.check.received, 30U);
  EXPECT_EQ (data.check.mismatched, 0U);

  gst_tensors_config_init (&config);
  caps = gst_pad_get_current_caps (pad);
  EXPECT_TRUE (caps != NULL);
  if (caps) {
    EXPECT_TRUE (gst_tensors_config_from_caps (&config, caps, TRUE));
    EXPECT_EQ (config.info.info[0].type, _NNS_FLOAT64);
    gst_caps_unref (caps);
  }
  gst_tensors_config_free (&config);
  gst_object_unref (pad);

  setPipelineStateSync (pipeline, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT);
  gst_object_unref (data.hook_pad);
  gst_object_unref (cf);
  gst_object_unref (sink);
  gst_object_unref (data.hook.element);
  gst_object_unref (pipeline);
}

/**
 * @brief Test for tensor_transform, a static tensor shorter than the caps
 */
TEST (testTensorTransform, pushShortTensor_n)
{
  GstHarness *h;
  GstTensorsConfig config;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  g_object_set (h->element, "mode", GTT_ARITHMETIC, "option", "add:1", NULL);

  gst_tensors_config_init (&config);
  config.info.num_tensors = 1U;
  config.info.info[0].type = _NNS_UINT8;
  gst_tensor_parse_dimension ("3:4:4:1", config.info.info[0].dimension);
  config.rate_n = 0;
  config.rate_d = 1;

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));

  /* the caps describe 48 bytes */
  EXPECT_EQ (_push_tensor_of_size (h, 24U), GST_FLOW_ERROR);
  EXPECT_EQ (gst_harness_buffers_received (h), 0U);

  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_transform, a static tensor larger than the caps
 */
TEST (testTensorTransform, pushLongTensor)
{
  GstHarness *h;
  GstBuffer *out_buf;
  GstTensorsConfig config;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  g_object_set (h->element, "mode", GTT_ARITHMETIC, "option", "add:1", NULL);

  gst_tensors_config_init (&config);
  config.info.num_tensors = 1U;
  config.info.info[0].type = _NNS_UINT8;
  gst_tensor_parse_dimension ("3:4:4:1", config.info.info[0].dimension);
  config.rate_n = 0;
  config.rate_d = 1;

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));

  /* the caps describe 48 bytes, a memory holding more of them is not an error */
  EXPECT_EQ (_push_tensor_of_size (h, 96U), GST_FLOW_OK);

  out_buf = gst_harness_pull (h);
  ASSERT_TRUE (out_buf != NULL);
  EXPECT_EQ (gst_buffer_get_size (out_buf), 48U);
  gst_buffer_unref (out_buf);

  gst_harness_teardown (h);
}

/**
 * @brief Build a flexible tensor memory of the given type and dimension.
 * @param type element type the meta header describes
 * @param dim_str dimension the meta header describes
 * @param with_data allocate the data the header describes, not the header alone
 * @param size bytes the memory exposes, 0 for every allocated byte
 */
static GstMemory *
_new_flex_typed_memory (tensor_type type, const gchar *dim_str, gboolean with_data, gsize size)
{
  GstTensorMetaInfo meta;
  GstTensorInfo info;
  guint8 *data;
  gsize hsize, alloc;

  gst_tensor_info_init (&info);
  info.type = type;
  gst_tensor_parse_dimension (dim_str, info.dimension);
  gst_tensor_info_convert_to_meta (&info, &meta);

  hsize = gst_tensor_meta_info_get_header_size (&meta);
  alloc = hsize + (with_data ? gst_tensor_info_get_size (&info) : 0);
  if (size == 0)
    size = alloc;
  g_assert (size <= alloc);

  data = (guint8 *) g_malloc0 (alloc);
  gst_tensor_meta_info_update_header (&meta, data);

  return gst_memory_new_wrapped ((GstMemoryFlags) 0, data, alloc, 0, size, data, g_free);
}

/**
 * @brief Build a uint8 flexible tensor memory of the given dimension.
 * @param dim_str dimension the meta header describes
 * @param with_data allocate the data the header describes, not the header alone
 * @param size bytes the memory exposes, 0 for every allocated byte
 */
static GstMemory *
_new_flex_memory (const gchar *dim_str, gboolean with_data, gsize size)
{
  return _new_flex_typed_memory (_NNS_UINT8, dim_str, with_data, size);
}

/**
 * @brief Test for changing the tensors a size-changing mode applies to while
 *        a flexible stream goes through (#4933). Each tensor carries its own
 *        header, so the applied one goes out as float32 and the excluded one
 *        keeps its uint8 header and data, before and after the change.
 */
TEST (testTensorTransform, typecastApplyChangeFlexibleInput)
{
  const guint num_tensors = 2U;
  const guint array_size = 8U;
  const gchar *apply_values[] = { "0", "1" };
  GstHarness *h;
  GstBuffer *in_buf, *out_buf;
  GstTensorMetaInfo meta;
  GstCaps *caps;
  GstMemory *mem;
  GstMapInfo map;
  gsize hsize;
  guint i, j, p;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  g_object_set (h->element, "mode", GTT_TYPECAST, "option", "float32", NULL);
  g_object_set (h->element, "acceleration", (gboolean) FALSE, NULL);

  caps = gst_caps_from_string (GST_TENSORS_FLEX_CAP_DEFAULT);
  gst_caps_set_simple (caps, "framerate", GST_TYPE_FRACTION, 0, 1, NULL);
  gst_harness_set_src_caps (h, caps);

  for (p = 0; p < G_N_ELEMENTS (apply_values); p++) {
    g_object_set (h->element, "apply", apply_values[p], NULL);

    in_buf = gst_buffer_new ();
    for (i = 0; i < num_tensors; i++) {
      mem = _new_flex_memory ("8", TRUE, 0U);
      ASSERT_TRUE (gst_tensor_meta_info_parse_memory (&meta, mem));
      hsize = gst_tensor_meta_info_get_header_size (&meta);
      ASSERT_TRUE (gst_memory_map (mem, &map, GST_MAP_WRITE));
      for (j = 0; j < array_size; j++)
        map.data[hsize + j] = (guint8) (i * 10 + j);
      gst_memory_unmap (mem, &map);
      gst_buffer_append_memory (in_buf, mem);
    }

    EXPECT_EQ (gst_harness_push (h, in_buf), GST_FLOW_OK);
    out_buf = gst_harness_try_pull (h);
    ASSERT_TRUE (out_buf != NULL);
    ASSERT_EQ (gst_buffer_n_memory (out_buf), num_tensors);

    for (i = 0; i < num_tensors; i++) {
      mem = gst_buffer_peek_memory (out_buf, i);
      ASSERT_TRUE (gst_tensor_meta_info_parse_memory (&meta, mem));
      EXPECT_EQ (meta.type, (i == p) ? _NNS_FLOAT32 : _NNS_UINT8);
      hsize = gst_tensor_meta_info_get_header_size (&meta);

      ASSERT_TRUE (gst_memory_map (mem, &map, GST_MAP_READ));
      EXPECT_EQ (map.size, hsize + array_size * ((i == p) ? sizeof (float) : 1U));
      if (map.size == hsize + array_size * ((i == p) ? sizeof (float) : 1U)) {
        for (j = 0; j < array_size; j++) {
          if (i == p)
            EXPECT_FLOAT_EQ (((float *) (map.data + hsize))[j], (float) (i * 10 + j));
          else
            EXPECT_EQ (map.data[hsize + j], (guint8) (i * 10 + j));
        }
      }
      gst_memory_unmap (mem, &map);
    }

    gst_buffer_unref (out_buf);
  }

  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_transform, more flexible tensors than NNS_TENSOR_MEMORY_MAX
 * @details The tensors past the 16th are packed into the last memory of the
 * buffer, and a flexible one is packed with its meta header, which the sizes
 * recorded for them have to account for (item A6 of #4920, issue #4934).
 */
TEST (testTensorTransform, typecastFlexibleExtraTensors)
{
  const guint num_tensors = NNS_TENSOR_MEMORY_MAX + 2U;
  const guint array_size = 8U;
  GstHarness *h;
  GstBuffer *in_buf, *out_buf;
  GstTensorMetaInfo meta;
  GstTensorInfo info;
  GstCaps *caps;
  GstMemory *mem;
  GstMapInfo map;
  gsize hsize;
  guint i, j;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  g_object_set (h->element, "mode", GTT_TYPECAST, "option", "float32", NULL);
  g_object_set (h->element, "acceleration", (gboolean) FALSE, NULL);

  caps = gst_caps_from_string (GST_TENSORS_FLEX_CAP_DEFAULT);
  gst_caps_set_simple (caps, "framerate", GST_TYPE_FRACTION, 0, 1, NULL);
  gst_harness_set_src_caps (h, caps);

  in_buf = gst_buffer_new ();
  for (i = 0; i < num_tensors; i++) {
    mem = _new_flex_memory ("8", TRUE, 0U);
    ASSERT_TRUE (gst_tensor_meta_info_parse_memory (&meta, mem));
    hsize = gst_tensor_meta_info_get_header_size (&meta);

    ASSERT_TRUE (gst_memory_map (mem, &map, GST_MAP_WRITE));
    for (j = 0; j < array_size; j++)
      map.data[hsize + j] = (guint8) (i * 10 + j);
    gst_memory_unmap (mem, &map);

    gst_tensor_info_init (&info);
    gst_tensor_meta_info_convert (&meta, &info);
    ASSERT_TRUE (gst_tensor_buffer_append_memory (in_buf, mem, &info));
    gst_tensor_info_free (&info);
  }
  ASSERT_EQ (gst_tensor_buffer_get_count (in_buf), num_tensors);

  EXPECT_EQ (gst_harness_push (h, in_buf), GST_FLOW_OK);
  out_buf = gst_harness_try_pull (h);
  ASSERT_TRUE (out_buf != NULL);
  ASSERT_EQ (gst_tensor_buffer_get_count (out_buf), num_tensors);

  for (i = 0; i < num_tensors; i++) {
    mem = gst_tensor_buffer_get_nth_memory (out_buf, i);
    ASSERT_TRUE (mem != NULL);
    ASSERT_TRUE (gst_tensor_meta_info_parse_memory (&meta, mem));
    EXPECT_EQ (meta.type, _NNS_FLOAT32);
    hsize = gst_tensor_meta_info_get_header_size (&meta);

    ASSERT_TRUE (gst_memory_map (mem, &map, GST_MAP_READ));
    EXPECT_EQ (map.size, hsize + array_size * sizeof (float));
    if (map.size == hsize + array_size * sizeof (float)) {
      for (j = 0; j < array_size; j++)
        EXPECT_FLOAT_EQ (((float *) (map.data + hsize))[j], (float) (i * 10 + j));
    }
    gst_memory_unmap (mem, &map);
    gst_memory_unref (mem);
  }

  gst_buffer_unref (out_buf);
  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_transform, a flexible tensor without a complete header
 */
TEST (testTensorTransform, pushShortFlexibleHeader_n)
{
  GstHarness *h;
  GstBuffer *buf;
  GstCaps *caps;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  g_object_set (h->element, "mode", GTT_ARITHMETIC, "option", "add:1", NULL);

  caps = gst_caps_from_string (GST_TENSORS_FLEX_CAP_DEFAULT);
  gst_caps_set_simple (caps, "framerate", GST_TYPE_FRACTION, 0, 1, NULL);
  gst_harness_set_src_caps (h, caps);

  /**
   * The memory exposes 8 bytes of a fully allocated tensor, so an element that
   * parses the header anyway reads a valid one and keeps going, which is what
   * makes the refusal below the only possible outcome. The second memory keeps
   * the buffer from being re-split by the header.
   */
  buf = gst_buffer_new ();
  gst_buffer_append_memory (buf, _new_flex_memory ("3:4:4:1", TRUE, 8U));
  gst_buffer_append_memory (buf, _new_flex_memory ("3:4:4:1", TRUE, 0U));

  EXPECT_EQ (gst_harness_push (h, buf), GST_FLOW_ERROR);
  EXPECT_EQ (gst_harness_buffers_received (h), 0U);

  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_transform, a flexible tensor shorter than its header says
 */
TEST (testTensorTransform, pushShortFlexibleData_n)
{
  GstHarness *h;
  GstBuffer *buf;
  GstCaps *caps;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  g_object_set (h->element, "mode", GTT_ARITHMETIC, "option", "add:1", NULL);

  caps = gst_caps_from_string (GST_TENSORS_FLEX_CAP_DEFAULT);
  gst_caps_set_simple (caps, "framerate", GST_TYPE_FRACTION, 0, 1, NULL);
  gst_harness_set_src_caps (h, caps);

  /* the header describes 48 bytes of data, nothing beyond it is allocated */
  buf = gst_buffer_new ();
  gst_buffer_append_memory (buf, _new_flex_memory ("3:4:4:1", FALSE, 0U));
  gst_buffer_append_memory (buf, _new_flex_memory ("3:4:4:1", TRUE, 0U));

  EXPECT_EQ (gst_harness_push (h, buf), GST_FLOW_ERROR);
  EXPECT_EQ (gst_harness_buffers_received (h), 0U);

  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_transform, a tensor whose header says it is flexible
 * @details tensor_crop and a dynamic tensor_filter stamp that format on every
 *          header they append, so only a sparse payload may be refused.
 */
TEST (testTensorTransform, pushFlexibleFormatTensor)
{
  GstHarness *h;
  GstBuffer *buf, *out_buf;
  GstCaps *caps;
  GstMemory *mem;
  GstMapInfo info;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  g_object_set (h->element, "mode", GTT_ARITHMETIC, "option", "add:1", NULL);

  caps = gst_caps_from_string (GST_TENSORS_FLEX_CAP_DEFAULT);
  gst_caps_set_simple (caps, "framerate", GST_TYPE_FRACTION, 0, 1, NULL);
  gst_harness_set_src_caps (h, caps);

  buf = gst_buffer_new ();
  mem = _new_flex_memory ("3:4:4:1", TRUE, 0U);
  ASSERT_TRUE (gst_memory_map (mem, &info, GST_MAP_WRITE));
  ((uint32_t *) info.data)[19] = (uint32_t) _NNS_TENSOR_FORMAT_FLEXIBLE;
  gst_memory_unmap (mem, &info);
  gst_buffer_append_memory (buf, mem);
  gst_buffer_append_memory (buf, _new_flex_memory ("3:4:4:1", TRUE, 0U));

  EXPECT_EQ (gst_harness_push (h, buf), GST_FLOW_OK);

  out_buf = gst_harness_pull (h);
  ASSERT_TRUE (out_buf != NULL);
  gst_buffer_unref (out_buf);

  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_transform, a flexible tensor declaring a sparse payload
 */
TEST (testTensorTransform, pushSparseFlexibleTensor_n)
{
  GstHarness *h;
  GstBuffer *buf;
  GstCaps *caps;
  GstMemory *mem;
  GstMapInfo info;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  g_object_set (h->element, "mode", GTT_ARITHMETIC, "option", "add:1", NULL);

  caps = gst_caps_from_string (GST_TENSORS_FLEX_CAP_DEFAULT);
  gst_caps_set_simple (caps, "framerate", GST_TYPE_FRACTION, 0, 1, NULL);
  gst_harness_set_src_caps (h, caps);

  /**
   * The memory is large enough for the dense size the element compares
   * against, so nothing but the format tells the two payloads apart.
   */
  buf = gst_buffer_new ();
  mem = _new_flex_memory ("3:4:4:1", TRUE, 0U);
  ASSERT_TRUE (gst_memory_map (mem, &info, GST_MAP_WRITE));
  ((uint32_t *) info.data)[19] = (uint32_t) _NNS_TENSOR_FORMAT_SPARSE;
  gst_memory_unmap (mem, &info);
  gst_buffer_append_memory (buf, mem);
  gst_buffer_append_memory (buf, _new_flex_memory ("3:4:4:1", TRUE, 0U));

  EXPECT_EQ (gst_harness_push (h, buf), GST_FLOW_ERROR);
  EXPECT_EQ (gst_harness_buffers_received (h), 0U);

  gst_harness_teardown (h);
}

/**
 * @brief Open a tensor_transform harness fed with a static tensor.
 * @param mode transform mode
 * @param option mode option
 * @param accel value of the acceleration property
 * @param type element type of the input tensor
 * @param dim_str dimension of the input tensor
 * @param flex_out TRUE to make the harness sink accept flexible tensors only
 */
static GstHarness *
_new_transform_static_harness (tensor_transform_mode mode, const gchar *option,
    gboolean accel, tensor_type type, const gchar *dim_str, gboolean flex_out)
{
  GstHarness *h;
  GstTensorsConfig config;

  h = gst_harness_new ("tensor_transform");
  if (!h)
    return NULL;

  g_object_set (h->element, "mode", mode, "option", option, "acceleration", accel, NULL);

  if (flex_out)
    gst_harness_set_sink_caps_str (h, GST_TENSORS_FLEX_CAP_DEFAULT);

  gst_tensors_config_init (&config);
  config.info.num_tensors = 1U;
  config.info.info[0].type = type;
  gst_tensor_parse_dimension (dim_str, config.info.info[0].dimension);
  config.rate_n = 0;
  config.rate_d = 1;
  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));
  gst_tensors_config_free (&config);

  return h;
}

/**
 * @brief Test for tensor_transform, the modes only moving the elements take
 *        float16 on every build (item G4 of #4960).
 */
TEST (testTensorTransform, float16DataMovingModes)
{
  const struct {
    tensor_transform_mode mode;
    const gchar *option;
  } cases[] = {
    { GTT_DIMCHG, "0:1" },
    { GTT_TRANSPOSE, "1:0:2:3" },
  };
  const guint width = 2U, height = 3U;
  GstHarness *h;
  GstBuffer *in_buf, *out_buf;
  GstMapInfo info;
  guint c, x, y;

  for (c = 0; c < G_N_ELEMENTS (cases); c++) {
    h = _new_transform_static_harness (
        cases[c].mode, cases[c].option, FALSE, _NNS_FLOAT16, "2:3:1:1", FALSE);
    ASSERT_TRUE (h != NULL);

    in_buf = gst_harness_create_buffer (h, width * height * sizeof (uint16_t));
    ASSERT_TRUE (gst_buffer_map (in_buf, &info, GST_MAP_WRITE));
    for (x = 0; x < width * height; x++)
      ((uint16_t *) info.data)[x] = (uint16_t) (0x3C00 + x);
    gst_buffer_unmap (in_buf, &info);

    EXPECT_EQ (gst_harness_push (h, in_buf), GST_FLOW_OK);
    out_buf = gst_harness_try_pull (h);
    ASSERT_TRUE (out_buf != NULL);

    ASSERT_TRUE (gst_buffer_map (out_buf, &info, GST_MAP_READ));
    ASSERT_EQ (info.size, width * height * sizeof (uint16_t));
    for (y = 0; y < height; y++) {
      for (x = 0; x < width; x++) {
        EXPECT_EQ (((uint16_t *) info.data)[x * height + y],
            (uint16_t) (0x3C00 + y * width + x));
      }
    }
    gst_buffer_unmap (out_buf, &info);
    gst_buffer_unref (out_buf);

    gst_harness_teardown (h);
  }
}

#ifndef FLOAT16_SUPPORT
/**
 * @brief Test for tensor_transform, a float16 tensor converted by a build
 *        without float16 support (item G4 of #4960). The caps are refused,
 *        where the conversion used to abort the process.
 */
TEST (testTensorTransform, float16InputUnsupported_n)
{
  const struct {
    tensor_transform_mode mode;
    const gchar *option;
  } cases[] = {
    { GTT_TYPECAST, "float32" },
    { GTT_TYPECAST, "float16" },
    { GTT_ARITHMETIC, "add:1" },
    { GTT_ARITHMETIC, "typecast:float32,add:1" },
    { GTT_ARITHMETIC, "typecast:float32,per-channel:true@0,add:1@0" },
    { GTT_STAND, "default:float32" },
    { GTT_CLAMP, "0:1" },
  };
  GstHarness *h;
  guint c, a, f;

  for (c = 0; c < G_N_ELEMENTS (cases); c++) {
    for (a = 0; a < 2U; a++) {
      for (f = 0; f < 2U; f++) {
        h = _new_transform_static_harness (cases[c].mode, cases[c].option,
            (gboolean) a, _NNS_FLOAT16, "4:2", (gboolean) f);
        ASSERT_TRUE (h != NULL);

        EXPECT_EQ (gst_harness_push (h, gst_harness_create_buffer (h, 16U)),
            GST_FLOW_NOT_NEGOTIATED);
        EXPECT_EQ (gst_harness_buffers_received (h), 0U);

        gst_harness_teardown (h);
      }
    }
  }
}

/**
 * @brief Test for tensor_transform, a float16 output requested from a build
 *        without float16 support (item G4 of #4960).
 */
TEST (testTensorTransform, float16OutputUnsupported_n)
{
  const struct {
    tensor_transform_mode mode;
    const gchar *option;
  } cases[] = {
    { GTT_TYPECAST, "float16" },
    { GTT_ARITHMETIC, "typecast:float16,add:1" },
    { GTT_STAND, "default:float16" },
  };
  GstHarness *h;
  guint c, a, f;

  for (c = 0; c < G_N_ELEMENTS (cases); c++) {
    for (a = 0; a < 2U; a++) {
      for (f = 0; f < 2U; f++) {
        h = _new_transform_static_harness (cases[c].mode, cases[c].option,
            (gboolean) a, _NNS_UINT8, "4:2", (gboolean) f);
        ASSERT_TRUE (h != NULL);

        EXPECT_EQ (gst_harness_push (h, gst_harness_create_buffer (h, 8U)),
            GST_FLOW_NOT_NEGOTIATED);
        EXPECT_EQ (gst_harness_buffers_received (h), 0U);

        gst_harness_teardown (h);
      }
    }
  }
}

/**
 * @brief Test for tensor_transform, a flexible tensor whose header says
 *        float16, on a build without float16 support (item G4 of #4960).
 */
TEST (testTensorTransform, float16FlexibleHeaderUnsupported_n)
{
  const struct {
    tensor_transform_mode mode;
    const gchar *option;
  } cases[] = {
    { GTT_TYPECAST, "float32" },
    { GTT_ARITHMETIC, "add:1" },
    { GTT_STAND, "dc-average" },
    { GTT_CLAMP, "0:1" },
  };
  GstHarness *h;
  GstBuffer *buf;
  GstCaps *caps;
  guint c, a;

  for (c = 0; c < G_N_ELEMENTS (cases); c++) {
    for (a = 0; a < 2U; a++) {
      h = gst_harness_new ("tensor_transform");
      ASSERT_TRUE (NULL != h);

      g_object_set (h->element, "mode", cases[c].mode, "option",
          cases[c].option, "acceleration", (gboolean) a, NULL);

      caps = gst_caps_from_string (GST_TENSORS_FLEX_CAP_DEFAULT);
      gst_caps_set_simple (caps, "framerate", GST_TYPE_FRACTION, 0, 1, NULL);
      gst_harness_set_src_caps (h, caps);

      /* the second memory keeps the buffer from being re-split by the header */
      buf = gst_buffer_new ();
      gst_buffer_append_memory (
          buf, _new_flex_typed_memory (_NNS_FLOAT16, "4:2", TRUE, 0U));
      gst_buffer_append_memory (
          buf, _new_flex_typed_memory (_NNS_FLOAT16, "4:2", TRUE, 0U));

      EXPECT_EQ (gst_harness_push (h, buf), GST_FLOW_ERROR);
      EXPECT_EQ (gst_harness_buffers_received (h), 0U);

      gst_harness_teardown (h);
    }
  }
}

/**
 * @brief Test for tensor_transform, switching a float16 stream to a mode
 *        converting the values, on a build without float16 support (item G4
 *        of #4960).
 */
TEST (testTensorTransform, float16ModeChangeUnsupported_n)
{
  GstHarness *h;
  GstBuffer *out_buf;
  guint f;

  for (f = 0; f < 2U; f++) {
    h = _new_transform_static_harness (
        GTT_DIMCHG, "0:1", FALSE, _NNS_FLOAT16, "4:2", (gboolean) f);
    ASSERT_TRUE (h != NULL);

    EXPECT_EQ (gst_harness_push (h, gst_harness_create_buffer (h, 16U)), GST_FLOW_OK);
    out_buf = gst_harness_try_pull (h);
    ASSERT_TRUE (out_buf != NULL);
    gst_buffer_unref (out_buf);

    g_object_set (h->element, "mode", GTT_ARITHMETIC, "option", "add:1", NULL);

    /* static caps are renegotiated and refused, flexible ones fail the buffer */
    EXPECT_EQ (gst_harness_push (h, gst_harness_create_buffer (h, 16U)),
        f ? GST_FLOW_ERROR : GST_FLOW_NOT_NEGOTIATED);
    EXPECT_EQ (gst_harness_buffers_received (h), 1U);

    gst_harness_teardown (h);
  }
}
#else /* FLOAT16_SUPPORT */
/**
 * @brief Test for tensor_transform, a float16 tensor cast to the 64-bit
 *        integer types (item G4 of #4960).
 */
TEST (testTensorTransform, float16TypecastToInt64)
{
  const uint16_t in_values[] = { 0x3C00, 0x4000, 0x4200, 0x4400 }; /* 1, 2, 3, 4 */
  const gchar *options[] = { "int64", "uint64" };
  GstHarness *h;
  GstBuffer *in_buf, *out_buf;
  GstMapInfo info;
  guint o, a, i;

  for (o = 0; o < G_N_ELEMENTS (options); o++) {
    for (a = 0; a < 2U; a++) {
      h = _new_transform_static_harness (
          GTT_TYPECAST, options[o], (gboolean) a, _NNS_FLOAT16, "4", FALSE);
      ASSERT_TRUE (h != NULL);

      in_buf = gst_harness_create_buffer (h, sizeof (in_values));
      gst_buffer_fill (in_buf, 0, in_values, sizeof (in_values));

      EXPECT_EQ (gst_harness_push (h, in_buf), GST_FLOW_OK);
      out_buf = gst_harness_try_pull (h);
      ASSERT_TRUE (out_buf != NULL);

      ASSERT_TRUE (gst_buffer_map (out_buf, &info, GST_MAP_READ));
      ASSERT_EQ (info.size, G_N_ELEMENTS (in_values) * sizeof (int64_t));
      for (i = 0; i < G_N_ELEMENTS (in_values); i++)
        EXPECT_EQ (((int64_t *) info.data)[i], (int64_t) (i + 1));
      gst_buffer_unmap (out_buf, &info);
      gst_buffer_unref (out_buf);

      gst_harness_teardown (h);
    }
  }
}

/**
 * @brief Test for tensor_transform, per-channel arithmetic producing float16
 *        (item G4 of #4960).
 */
TEST (testTensorTransform, float16PerChannelArithmetic)
{
  const uint8_t in_values[] = { 1, 2, 3, 4 };
  const uint16_t expected[] = { 0x4000, 0x4000, 0x4400, 0x4400 }; /* 2, 2, 4, 4 */
  GstHarness *h;
  GstBuffer *in_buf, *out_buf;
  GstMapInfo info;
  guint a, i;

  for (a = 0; a < 2U; a++) {
    h = _new_transform_static_harness (GTT_ARITHMETIC,
        "typecast:float16,per-channel:true@0,add:1@0", (gboolean) a, _NNS_UINT8,
        "2:2", FALSE);
    ASSERT_TRUE (h != NULL);

    in_buf = gst_harness_create_buffer (h, sizeof (in_values));
    gst_buffer_fill (in_buf, 0, in_values, sizeof (in_values));

    EXPECT_EQ (gst_harness_push (h, in_buf), GST_FLOW_OK);
    out_buf = gst_harness_try_pull (h);
    ASSERT_TRUE (out_buf != NULL);

    ASSERT_TRUE (gst_buffer_map (out_buf, &info, GST_MAP_READ));
    ASSERT_EQ (info.size, sizeof (expected));
    for (i = 0; i < G_N_ELEMENTS (expected); i++)
      EXPECT_EQ (((uint16_t *) info.data)[i], expected[i]);
    gst_buffer_unmap (out_buf, &info);
    gst_buffer_unref (out_buf);

    gst_harness_teardown (h);
  }
}
#endif /* FLOAT16_SUPPORT */

/**
 * @brief Value of the element idx of a padding test input, never zero so that
 *        a copied element is told apart from a padded one.
 */
static guint32
_padding_test_value (gsize idx)
{
  return (guint32) (idx % 255U) + 1U;
}

/**
 * @brief Count the elements of a padded uint8/int32 tensor that differ from
 *        the reference padding of the input filled by _padding_test_value().
 * @param data padded tensor
 * @param type element type, _NNS_UINT8 or _NNS_INT32
 * @param in_dim dimension of the input tensor
 * @param pads left, right, top, bottom, front and back
 * @return the number of wrong elements
 */
static gsize
_count_padding_mismatch (const uint8_t *data, tensor_type type,
    const tensor_dim in_dim, const guint pads[6])
{
  /* a missing dimension is padded as 1 */
  gsize d1 = MAX (in_dim[1], 1U), d2 = MAX (in_dim[2], 1U);
  gsize o0 = (gsize) in_dim[0] + pads[0] + pads[1];
  gsize o1 = d1 + pads[2] + pads[3];
  gsize o2 = d2 + pads[4] + pads[5];
  gsize outer = 1, n, x, y, z, mismatch = 0;
  guint i;

  for (i = 3; i < NNS_TENSOR_RANK_LIMIT && in_dim[i] > 0; i++)
    outer *= in_dim[i];

  for (n = 0; n < outer; n++)
    for (z = 0; z < o2; z++)
      for (y = 0; y < o1; y++)
        for (x = 0; x < o0; x++) {
          gsize out_idx = x + o0 * (y + o1 * (z + o2 * n));
          guint32 expected = 0, value;

          if (x >= pads[0] && x < pads[0] + in_dim[0] && y >= pads[2]
              && y < pads[2] + d1 && z >= pads[4] && z < pads[4] + d2)
            expected = _padding_test_value (
                (x - pads[0])
                + in_dim[0] * ((y - pads[2]) + d1 * ((z - pads[4]) + d2 * n)));

          if (type == _NNS_UINT8)
            value = data[out_idx];
          else
            value = (guint32) ((const int32_t *) data)[out_idx];

          if (value != expected)
            mismatch++;
        }

  return mismatch;
}

/**
 * @brief Push a static tensor through the padding mode and compare the
 *        negotiated dimension and the data with the reference padding.
 * @param option padding option
 * @param dim_str dimension of the input tensor, whose rank the pads keep
 * @param type element type, _NNS_UINT8 or _NNS_INT32
 * @param pads left, right, top, bottom, front and back the option means
 */
static void
_test_padding (const gchar *option, const gchar *dim_str, tensor_type type,
    const guint pads[6])
{
  GstHarness *h;
  GstBuffer *in_buf, *out_buf;
  GstTensorsConfig config, out_config;
  GstCaps *caps;
  GstMapInfo info;
  uint32_t *dim, *out_dim;
  gsize in_size, out_size, element_size, i;

  h = _new_transform_static_harness (GTT_PADDING, option, FALSE, type, dim_str, FALSE);
  ASSERT_TRUE (h != NULL);

  gst_tensors_config_init (&config);
  config.info.num_tensors = 1U;
  config.info.info[0].type = type;
  gst_tensor_parse_dimension (dim_str, config.info.info[0].dimension);
  dim = config.info.info[0].dimension;
  element_size = gst_tensor_get_element_size (type);
  in_size = gst_tensors_info_get_size (&config.info, 0);

  in_buf = gst_harness_create_buffer (h, in_size);
  ASSERT_TRUE (gst_buffer_map (in_buf, &info, GST_MAP_WRITE));
  for (i = 0; i < in_size / element_size; i++) {
    if (type == _NNS_UINT8)
      info.data[i] = (uint8_t) _padding_test_value (i);
    else
      ((int32_t *) info.data)[i] = (int32_t) _padding_test_value (i);
  }
  gst_buffer_unmap (in_buf, &info);

  EXPECT_EQ (gst_harness_push (h, in_buf), GST_FLOW_OK) << option;
  out_buf = gst_harness_try_pull (h);
  ASSERT_TRUE (out_buf != NULL) << option;

  /* the negotiated output grows the first three dimensions only */
  caps = gst_pad_get_current_caps (h->sinkpad);
  ASSERT_TRUE (caps != NULL);
  gst_tensors_config_init (&out_config);
  ASSERT_TRUE (gst_tensors_config_from_structure (
      &out_config, gst_caps_get_structure (caps, 0)));
  gst_caps_unref (caps);
  out_dim = out_config.info.info[0].dimension;
  EXPECT_EQ (out_dim[0], dim[0] + pads[0] + pads[1]) << option;
  EXPECT_EQ (out_dim[1], dim[1] + pads[2] + pads[3]) << option;
  EXPECT_EQ (out_dim[2], dim[2] + pads[4] + pads[5]) << option;
  for (i = 3; i < NNS_TENSOR_RANK_LIMIT; i++)
    EXPECT_EQ (out_dim[i], dim[i]) << option;
  out_size = gst_tensors_info_get_size (&out_config.info, 0);
  gst_tensors_config_free (&out_config);

  ASSERT_TRUE (gst_buffer_map (out_buf, &info, GST_MAP_READ));
  EXPECT_EQ (info.size, out_size) << option;
  if (info.size == out_size) {
    EXPECT_EQ (_count_padding_mismatch (info.data, type, dim, pads), 0U) << option;
  }
  gst_buffer_unmap (out_buf, &info);
  gst_buffer_unref (out_buf);

  gst_tensors_config_free (&config);
  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_transform padding with single-digit pads, which the
 *        option always accepted. The data is the same as the reference.
 */
TEST (testTensorTransform, paddingSingleDigit)
{
  const guint pads_lr[6] = { 1, 1, 0, 0, 0, 0 };
  const guint pads_all[6] = { 1, 2, 3, 4, 5, 6 };
  const guint pads_nhwc[6] = { 5, 6, 3, 4, 1, 2 };
  const guint pads_zero[6] = { 0, 0, 0, 0, 0, 0 };

  _test_padding ("left:1,right:1", "3:4:2", _NNS_UINT8, pads_lr);
  _test_padding ("left:1,right:2,top:3,bottom:4,front:5,back:6", "3:4:2:2",
      _NNS_UINT8, pads_all);
  _test_padding ("left:1,right:2,top:3,bottom:4,front:5,back:6", "3:4:2:2",
      _NNS_INT32, pads_all);
  _test_padding ("left:1,right:2,top:3,bottom:4,front:5,back:6,layout:NCHW",
      "3:4:2", _NNS_UINT8, pads_all);
  /* NHWC swaps left/right with front/back */
  _test_padding ("left:1,right:2,top:3,bottom:4,front:5,back:6,layout:NHWC",
      "3:4:2:2", _NNS_UINT8, pads_nhwc);
  _test_padding ("left:0,top:0,back:0", "3:4:2", _NNS_UINT8, pads_zero);
  /* the last value of a repeated key wins */
  _test_padding ("left:9,left:1,right:1", "3:4:2", _NNS_UINT8, pads_lr);
}

/**
 * @brief Test for tensor_transform padding with pads of more than one digit,
 *        which the option refused before.
 */
TEST (testTensorTransform, paddingMultiDigit)
{
  const guint pads_lr[6] = { 10, 12, 0, 0, 0, 0 };
  const guint pads_all[6] = { 10, 11, 12, 13, 14, 15 };
  const guint pads_nhwc[6] = { 14, 15, 12, 13, 10, 11 };
  const guint pads_zeros[6] = { 7, 10, 0, 0, 0, 0 };
  const guint pads_mixed[6] = { 0, 0, 15, 0, 11, 20 };
  const guint pads_large[6] = { 100, 0, 0, 0, 300, 0 };
  const guint pads_rank2[6] = { 10, 0, 12, 0, 0, 0 };

  _test_padding ("left:10,right:12", "3:4:2", _NNS_UINT8, pads_lr);
  _test_padding ("left:10,right:11,top:12,bottom:13,front:14,back:15",
      "3:4:2:2", _NNS_UINT8, pads_all);
  _test_padding ("left:10,right:11,top:12,bottom:13,front:14,back:15",
      "3:4:2:2", _NNS_INT32, pads_all);
  _test_padding ("left:10,right:11,top:12,bottom:13,front:14,back:15,layout:NHWC",
      "3:4:2", _NNS_UINT8, pads_nhwc);
  _test_padding ("LEFT:10,Right:12", "3:4:2", _NNS_UINT8, pads_lr);
  /* leading zeros are decimal, not octal */
  _test_padding ("left:007,right:010", "3:4:2", _NNS_UINT8, pads_zeros);
  _test_padding ("top:15,bottom:0,front:11,back:20", "2:3:2:3", _NNS_UINT8, pads_mixed);
  _test_padding ("left:100,front:300", "3:4:2", _NNS_UINT8, pads_large);
  _test_padding ("left:10,top:12", "3:4", _NNS_UINT8, pads_rank2);
}

/**
 * @brief Test for tensor_transform padding, a flexible tensor padded with
 *        pads of more than one digit
 */
TEST (testTensorTransform, paddingMultiDigitFlexible)
{
  const guint pads[6] = { 10, 0, 0, 11, 12, 0 };
  GstHarness *h;
  GstBuffer *buf, *out_buf;
  GstTensorMetaInfo meta;
  GstCaps *caps;
  GstMemory *mem;
  GstMapInfo info;
  tensor_dim in_dim;
  gsize hsize, i;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  g_object_set (h->element, "mode", GTT_PADDING, "option",
      "left:10,bottom:11,front:12", NULL);

  caps = gst_caps_from_string (GST_TENSORS_FLEX_CAP_DEFAULT);
  gst_caps_set_simple (caps, "framerate", GST_TYPE_FRACTION, 0, 1, NULL);
  gst_harness_set_src_caps (h, caps);

  gst_tensor_parse_dimension ("3:4:2", in_dim);
  mem = _new_flex_memory ("3:4:2", TRUE, 0U);
  ASSERT_TRUE (gst_memory_map (mem, &info, GST_MAP_WRITE));
  ASSERT_TRUE (gst_tensor_meta_info_parse_header (&meta, info.data));
  hsize = gst_tensor_meta_info_get_header_size (&meta);
  for (i = 0; i < 24U; i++)
    info.data[hsize + i] = (uint8_t) _padding_test_value (i);
  gst_memory_unmap (mem, &info);

  buf = gst_buffer_new ();
  gst_buffer_append_memory (buf, mem);
  EXPECT_EQ (gst_harness_push (h, buf), GST_FLOW_OK);

  out_buf = gst_harness_try_pull (h);
  ASSERT_TRUE (out_buf != NULL);
  ASSERT_TRUE (gst_buffer_map (out_buf, &info, GST_MAP_READ));
  ASSERT_TRUE (gst_tensor_meta_info_parse_header (&meta, info.data));
  EXPECT_EQ (meta.dimension[0], 13U);
  EXPECT_EQ (meta.dimension[1], 15U);
  EXPECT_EQ (meta.dimension[2], 14U);
  hsize = gst_tensor_meta_info_get_header_size (&meta);
  ASSERT_EQ (info.size, hsize + 13U * 15U * 14U);
  EXPECT_EQ (_count_padding_mismatch (info.data + hsize, _NNS_UINT8, in_dim, pads), 0U);
  gst_buffer_unmap (out_buf, &info);
  gst_buffer_unref (out_buf);

  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_transform padding, the index of an element beyond
 *        G_MAXUINT. A uint8 2:2:2 tensor with left:2147483648 becomes
 *        2147483650:2:2, too large to allocate here, so the index the padding
 *        copies each row to is checked by itself.
 */
TEST (testTensorTransform, paddingIndexAboveUintMax)
{
  const guint out_dim0 = 2147483650U, out_dim1 = 2U, left = 2147483648U;
  const guint64 expected[2][2] = {
    { G_GUINT64_CONSTANT (2147483648), G_GUINT64_CONSTANT (4294967298) },
    { G_GUINT64_CONSTANT (6442450948), G_GUINT64_CONSTANT (8589934598) },
  };
  guint j, k;

  if (sizeof (gsize) < 8)
    GTEST_SKIP () << "needs a 64-bit gsize";

  for (j = 0; j < 2U; j++)
    for (k = 0; k < 2U; k++)
      EXPECT_EQ ((guint64) gst_tensor_transform_padding_index (
                     out_dim0, out_dim1, left, k, j),
          expected[j][k]);

  /* the last element of the largest plane */
  EXPECT_EQ ((guint64) gst_tensor_transform_padding_index (
                 G_MAXUINT, G_MAXUINT, G_MAXUINT - 1U, G_MAXUINT - 1U, 0U),
      G_GUINT64_CONSTANT (18446744065119617024));
  /* an index below G_MAXUINT is what it always was */
  EXPECT_EQ (gst_tensor_transform_padding_index (5U, 7U, 4U, 6U, 2U), 104U);
}

/**
 * @brief Test for tensor_transform padding, a pad or a pair of pads that does
 *        not fit in a dimension refuses the option.
 */
TEST (testTensorTransform, paddingOptionOutOfRange_n)
{
  const gchar *options[] = {
    "left:4294967296",
    "back:18446744073709551616",
    "top:99999999999999999999999999",
    "left:4294967295,right:1",
    "top:2147483648,bottom:2147483648",
    "front:4294967295,back:4294967295",
    "left:1,right:2,front:4294967295,back:1,layout:NHWC",
  };
  GstHarness *h;
  GString *log;
  guint c;

  for (c = 0; c < G_N_ELEMENTS (options); c++) {
    h = _new_transform_static_harness (
        GTT_PADDING, options[c], FALSE, _NNS_UINT8, "2:2:2", FALSE);
    ASSERT_TRUE (h != NULL);

    log = g_string_new (NULL);
    gst_debug_add_log_function (_collect_transform_log, log, NULL);
    gst_debug_set_threshold_for_name ("tensor_transform", GST_LEVEL_WARNING);

    EXPECT_EQ (_push_tensor_of_size (h, 8U), GST_FLOW_NOT_NEGOTIATED) << options[c];
    EXPECT_EQ (gst_harness_buffers_received (h), 0U) << options[c];

    gst_debug_remove_log_function (_collect_transform_log);
    gst_debug_unset_threshold_for_name ("tensor_transform");

#ifndef GST_DISABLE_GST_DEBUG
    EXPECT_TRUE (strstr (log->str, "Transform is not configured") != NULL) << options[c];
#endif

    g_string_free (log, TRUE);
    gst_harness_teardown (h);
  }
}

/**
 * @brief Test for tensor_transform padding, a padded dimension larger than
 *        G_MAXUINT refuses the caps. It wrapped to a smaller dimension and the
 *        padding wrote far beyond the output.
 */
TEST (testTensorTransform, paddingDimensionOverflow_n)
{
  const struct {
    const gchar *option;
    const gchar *dim;
    gsize size;
  } cases[] = {
    { "left:4294967295", "2:2:2", 8U },
    { "right:4294967295", "2:2:2", 8U },
    { "top:4294967290,bottom:5", "2:2:2", 8U },
    { "front:4294967295,back:0", "2:2:2", 8U },
    { "back:4294967294", "2:2:3:2", 24U },
    { "left:2147483648,right:2147483647", "3:2:2", 12U },
    /* NHWC moves left to the third dimension */
    { "left:4294967295,layout:NHWC", "2:2:2", 8U },
    /* a missing dimension counts as 1 */
    { "top:4294967294,bottom:1", "2", 2U },
    { "front:4294967295", "2:2", 4U },
  };
  GstHarness *h;
  GString *log;
  guint c;

  for (c = 0; c < G_N_ELEMENTS (cases); c++) {
    h = _new_transform_static_harness (
        GTT_PADDING, cases[c].option, FALSE, _NNS_UINT8, cases[c].dim, FALSE);
    ASSERT_TRUE (h != NULL);

    log = g_string_new (NULL);
    gst_debug_add_log_function (_collect_transform_log, log, NULL);
    gst_debug_set_threshold_for_name ("tensor_transform", GST_LEVEL_WARNING);

    EXPECT_EQ (_push_tensor_of_size (h, cases[c].size), GST_FLOW_NOT_NEGOTIATED)
        << cases[c].option;
    EXPECT_EQ (gst_harness_buffers_received (h), 0U) << cases[c].option;

    gst_debug_remove_log_function (_collect_transform_log);
    gst_debug_unset_threshold_for_name ("tensor_transform");

#ifndef GST_DISABLE_GST_DEBUG
    /* the option is accepted, the input dimension does not fit it */
    EXPECT_TRUE (strstr (log->str, "Cannot derive the output info") != NULL)
        << cases[c].option;
    EXPECT_TRUE (strstr (log->str, "Transform is not configured") == NULL)
        << cases[c].option;
#endif

    g_string_free (log, TRUE);
    gst_harness_teardown (h);
  }
}

/**
 * @brief Test for tensor_transform padding, a flexible tensor whose padded
 *        dimension is larger than G_MAXUINT is refused.
 */
TEST (testTensorTransform, paddingDimensionOverflowFlexible_n)
{
  GstHarness *h;
  GstBuffer *buf;
  GstCaps *caps;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  g_object_set (h->element, "mode", GTT_PADDING, "option", "top:4294967290,bottom:5", NULL);

  caps = gst_caps_from_string (GST_TENSORS_FLEX_CAP_DEFAULT);
  gst_caps_set_simple (caps, "framerate", GST_TYPE_FRACTION, 0, 1, NULL);
  gst_harness_set_src_caps (h, caps);

  buf = gst_buffer_new ();
  gst_buffer_append_memory (buf, _new_flex_memory ("2:2:2", TRUE, 0U));

  EXPECT_EQ (gst_harness_push (h, buf), GST_FLOW_ERROR);
  EXPECT_EQ (gst_harness_buffers_received (h), 0U);

  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_transform padding, changing the option while
 *        streaming to pads that do not fit the dimension stops the stream
 *        instead of writing beyond the output.
 */
TEST (testTensorTransform, paddingDimensionOverflowWhileStreaming_n)
{
  GstHarness *h;
  GstBuffer *out_buf;

  h = _new_transform_static_harness (
      GTT_PADDING, "left:10", FALSE, _NNS_UINT8, "2:2:2", FALSE);
  ASSERT_TRUE (h != NULL);

  EXPECT_EQ (_push_tensor_of_size (h, 8U), GST_FLOW_OK);
  out_buf = gst_harness_try_pull (h);
  ASSERT_TRUE (out_buf != NULL);
  EXPECT_EQ (gst_buffer_get_size (out_buf), 48U);
  gst_buffer_unref (out_buf);

  g_object_set (h->element, "option", "left:4294967295", NULL);

  EXPECT_NE (_push_tensor_of_size (h, 8U), GST_FLOW_OK);
  EXPECT_EQ (gst_harness_buffers_received (h), 1U);

  gst_harness_teardown (h);
}

/**
 * @brief Push a uint32 tensor through the transpose mode and compare the
 *        result with the reference permutation of the first three dimensions.
 * @param dim_str dimension of the input tensor
 * @param option transpose option, NEW_IDX_DIM0:NEW_IDX_DIM1:NEW_IDX_DIM2:3
 * @param flex_in TRUE to push the tensor as a flexible one
 */
static void
_test_transpose (const gchar *dim_str, const gchar *option, gboolean flex_in)
{
  GstHarness *h;
  GstBuffer *in_buf, *out_buf;
  GstTensorInfo in_info, out_info;
  GstTensorMetaInfo meta;
  GstCaps *caps;
  GstMemory *mem;
  GstMapInfo info;
  uint32_t *in_data, *out_data, *dim, out_dim[3];
  guint order[3], x[3], y[3];
  gsize count, outer, block, l, in_idx, out_idx, hsize = 0;

  ASSERT_EQ (sscanf (option, "%u:%u:%u:3", &order[0], &order[1], &order[2]), 3);

  gst_tensor_info_init (&in_info);
  in_info.type = _NNS_UINT32;
  gst_tensor_parse_dimension (dim_str, in_info.dimension);
  dim = in_info.dimension;
  count = gst_tensor_get_element_count (dim);
  ASSERT_GT (count, 0U);

  if (flex_in) {
    h = gst_harness_new ("tensor_transform");
    ASSERT_TRUE (h != NULL);
    g_object_set (h->element, "mode", GTT_TRANSPOSE, "option", option, NULL);

    caps = gst_caps_from_string (GST_TENSORS_FLEX_CAP_DEFAULT);
    gst_caps_set_simple (caps, "framerate", GST_TYPE_FRACTION, 0, 1, NULL);
    gst_harness_set_src_caps (h, caps);

    mem = _new_flex_typed_memory (_NNS_UINT32, dim_str, TRUE, 0U);
    gst_tensor_info_convert_to_meta (&in_info, &meta);
    hsize = gst_tensor_meta_info_get_header_size (&meta);
    in_buf = gst_buffer_new ();
    gst_buffer_append_memory (in_buf, mem);
  } else {
    h = _new_transform_static_harness (
        GTT_TRANSPOSE, option, FALSE, _NNS_UINT32, dim_str, FALSE);
    ASSERT_TRUE (h != NULL);
    in_buf = gst_harness_create_buffer (h, count * sizeof (uint32_t));
    mem = gst_buffer_peek_memory (in_buf, 0);
  }

  ASSERT_TRUE (gst_memory_map (mem, &info, GST_MAP_WRITE));
  in_data = (uint32_t *) (info.data + hsize);
  for (l = 0; l < count; l++)
    in_data[l] = (uint32_t) l;
  gst_memory_unmap (mem, &info);

  EXPECT_EQ (gst_harness_push (h, in_buf), GST_FLOW_OK);
  out_buf = gst_harness_try_pull (h);
  ASSERT_TRUE (out_buf != NULL);
  ASSERT_EQ (gst_buffer_n_memory (out_buf), 1U);

  mem = gst_buffer_peek_memory (out_buf, 0);
  ASSERT_TRUE (gst_memory_map (mem, &info, GST_MAP_READ));

  /* the output dimension permutes the first three, the rest keep their place */
  gst_tensor_info_init (&out_info);
  if (flex_in) {
    ASSERT_TRUE (gst_tensor_meta_info_parse_header (&meta, info.data));
    ASSERT_TRUE (gst_tensor_meta_info_convert (&meta, &out_info));
    hsize = gst_tensor_meta_info_get_header_size (&meta);
  } else {
    GstTensorsConfig config;

    caps = gst_pad_get_current_caps (h->sinkpad);
    ASSERT_TRUE (caps != NULL);
    gst_tensors_config_init (&config);
    ASSERT_TRUE (gst_tensors_config_from_structure (
        &config, gst_caps_get_structure (caps, 0)));
    gst_caps_unref (caps);
    gst_tensor_info_copy (&out_info, &config.info.info[0]);
    gst_tensors_config_free (&config);
  }

  for (l = 0; l < 3; l++) {
    out_dim[l] = dim[order[l]];
    EXPECT_EQ (out_info.dimension[l], out_dim[l]);
  }
  for (l = 3; l < NNS_TENSOR_RANK_LIMIT; l++)
    EXPECT_EQ (out_info.dimension[l], dim[l]);

  ASSERT_EQ (info.size, hsize + count * sizeof (uint32_t));
  out_data = (uint32_t *) (info.data + hsize);

  block = (gsize) dim[0] * dim[1] * dim[2];
  outer = count / block;
  for (l = 0; l < outer; l++) {
    for (y[2] = 0; y[2] < out_dim[2]; y[2]++) {
      for (y[1] = 0; y[1] < out_dim[1]; y[1]++) {
        for (y[0] = 0; y[0] < out_dim[0]; y[0]++) {
          x[order[0]] = y[0];
          x[order[1]] = y[1];
          x[order[2]] = y[2];
          out_idx = y[0] + (gsize) out_dim[0] * (y[1] + (gsize) out_dim[1] * y[2]);
          in_idx = x[0] + (gsize) dim[0] * (x[1] + (gsize) dim[1] * x[2]);
          EXPECT_EQ (out_data[l * block + out_idx], (uint32_t) (l * block + in_idx));
        }
      }
    }
  }

  gst_memory_unmap (mem, &info);
  gst_buffer_unref (out_buf);
  gst_tensor_info_free (&out_info);
  gst_tensor_info_free (&in_info);
  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_transform transpose of tensors up to rank 4, whose
 *        output has to stay as it was before dimensions 4 and above were
 *        transposed (item G8 of #4960).
 */
TEST (testTensorTransform, transposeRank4)
{
  const gchar *options[]
      = { "0:1:2:3", "0:2:1:3", "1:0:2:3", "1:2:0:3", "2:0:1:3", "2:1:0:3" };
  guint o, f;

  for (o = 0; o < G_N_ELEMENTS (options); o++) {
    for (f = 0; f < 2U; f++) {
      _test_transpose ("2:3:4:5", options[o], (gboolean) f);
      _test_transpose ("3:4:5", options[o], (gboolean) f);
      _test_transpose ("3:4:5:1", options[o], (gboolean) f);
    }
  }
}

/**
 * @brief Test for tensor_transform transpose of tensors above rank 4, whose
 *        dimensions 4 and above used to be skipped, leaving the tail of the
 *        output uninitialised (item G8 of #4960).
 */
TEST (testTensorTransform, transposeAboveRank4)
{
  const gchar *options[]
      = { "0:1:2:3", "0:2:1:3", "1:0:2:3", "1:2:0:3", "2:0:1:3", "2:1:0:3" };
  guint o, f;

  for (o = 0; o < G_N_ELEMENTS (options); o++) {
    for (f = 0; f < 2U; f++) {
      _test_transpose ("2:3:4:5:6", options[o], (gboolean) f);
      _test_transpose ("2:3:4:1:2:1:3", options[o], (gboolean) f);
      _test_transpose ("2:3:2:1:1:1:1:1:1:1:1:1:1:1:1:2", options[o], (gboolean) f);
    }
  }
}

/**
 * @brief Test for tensor_transform transpose of a rank-5 tensor holding only
 *        the data of its first four dimensions (item G8 of #4960). The whole
 *        rank is transposed, so the short buffer is refused.
 */
TEST (testTensorTransform, transposeAboveRank4Short_n)
{
  GstHarness *h;

  h = _new_transform_static_harness (
      GTT_TRANSPOSE, "1:0:2:3", FALSE, _NNS_UINT8, "2:3:4:5:6", FALSE);
  ASSERT_TRUE (h != NULL);

  EXPECT_EQ (_push_tensor_of_size (h, 2U * 3U * 4U * 5U), GST_FLOW_ERROR);
  EXPECT_EQ (gst_harness_buffers_received (h), 0U);

  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_transform transpose of a flexible rank-5 tensor whose
 *        header declares more data than the memory holds (item G8 of #4960).
 */
TEST (testTensorTransform, transposeAboveRank4FlexibleShort_n)
{
  GstHarness *h;
  GstBuffer *buf;
  GstCaps *caps;
  GstTensorMetaInfo meta;
  GstTensorInfo info;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (h != NULL);
  g_object_set (h->element, "mode", GTT_TRANSPOSE, "option", "1:0:2:3", NULL);

  caps = gst_caps_from_string (GST_TENSORS_FLEX_CAP_DEFAULT);
  gst_caps_set_simple (caps, "framerate", GST_TYPE_FRACTION, 0, 1, NULL);
  gst_harness_set_src_caps (h, caps);

  gst_tensor_info_init (&info);
  info.type = _NNS_UINT8;
  gst_tensor_parse_dimension ("2:3:4:5:6", info.dimension);
  gst_tensor_info_convert_to_meta (&info, &meta);

  buf = gst_buffer_new ();
  gst_buffer_append_memory (buf,
      _new_flex_memory ("2:3:4:5:6", TRUE,
          gst_tensor_meta_info_get_header_size (&meta) + 2U * 3U * 4U * 5U));

  EXPECT_EQ (gst_harness_push (h, buf), GST_FLOW_ERROR);
  EXPECT_EQ (gst_harness_buffers_received (h), 0U);

  gst_tensor_info_free (&info);
  gst_harness_teardown (h);
}

/**
 * @brief Push a uint8 tensor through the dimchg mode and compare the result
 *        with the reference permutation of the given dimension.
 * @param dim_str dimension of the input tensor
 * @param from index of the dimension to be moved
 * @param to index the dimension is moved to
 */
static void
_test_dimchg (const gchar *dim_str, guint from, guint to)
{
  GstHarness *h;
  GstBuffer *in_buf, *out_buf;
  GstTensorsConfig config, out_config;
  GstCaps *caps;
  GstMemory *mem;
  GstMapInfo info;
  uint32_t *dim, expected[NNS_TENSOR_RANK_LIMIT];
  gchar *option;
  guint i, b, f, m, r;
  guint below = 1, moved, between = 1, above = 1;
  gsize data_size;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  option = g_strdup_printf ("%u:%u", from, to);
  g_object_set (h->element, "mode", GTT_DIMCHG, "option", option, NULL);
  g_free (option);

  gst_tensors_config_init (&config);
  config.info.num_tensors = 1U;
  config.info.info[0].type = _NNS_UINT8;
  gst_tensor_parse_dimension (dim_str, config.info.info[0].dimension);
  config.rate_n = 0;
  config.rate_d = 1;
  dim = config.info.info[0].dimension;

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));
  data_size = gst_tensors_info_get_size (&config.info, 0);
  ASSERT_LE (data_size, 256U);

  in_buf = gst_harness_create_buffer (h, data_size);
  mem = gst_buffer_peek_memory (in_buf, 0);
  ASSERT_TRUE (gst_memory_map (mem, &info, GST_MAP_WRITE));
  for (i = 0; i < data_size; i++)
    ((uint8_t *) info.data)[i] = (uint8_t) i;
  gst_memory_unmap (mem, &info);

  EXPECT_EQ (gst_harness_push (h, in_buf), GST_FLOW_OK);

  out_buf = gst_harness_pull (h);
  ASSERT_TRUE (out_buf != NULL);
  ASSERT_EQ (gst_buffer_get_size (out_buf), data_size);

  /* the negotiated output dimension moves 'from' to 'to' as well */
  for (i = 0; i < NNS_TENSOR_RANK_LIMIT; i++)
    expected[i] = (i < from || i > to) ? dim[i] : (i == to ? dim[from] : dim[i + 1]);

  caps = gst_pad_get_current_caps (h->sinkpad);
  ASSERT_TRUE (caps != NULL);
  gst_tensors_config_init (&out_config);
  ASSERT_TRUE (gst_tensors_config_from_structure (
      &out_config, gst_caps_get_structure (caps, 0)));
  gst_caps_unref (caps);
  for (i = 0; i < NNS_TENSOR_RANK_LIMIT; i++)
    EXPECT_EQ (out_config.info.info[0].dimension[i], expected[i]);
  gst_tensors_config_free (&out_config);

  /* the moved dimension splits the tensor into below/between/above blocks */
  for (i = 0; i < from; i++)
    below *= dim[i];
  moved = dim[from];
  for (i = from + 1; i <= to; i++)
    between *= dim[i];
  for (i = to + 1; i < NNS_TENSOR_RANK_LIMIT; i++)
    if (dim[i] > 0)
      above *= dim[i];

  mem = gst_buffer_peek_memory (out_buf, 0);
  ASSERT_TRUE (gst_memory_map (mem, &info, GST_MAP_READ));
  for (r = 0; r < above; r++)
    for (f = 0; f < moved; f++)
      for (m = 0; m < between; m++)
        for (b = 0; b < below; b++)
          EXPECT_EQ (((uint8_t *) info.data)[b + below * (m + between * (f + moved * r))],
              (uint8_t) (b + below * (f + moved * (m + between * r))));
  gst_memory_unmap (mem, &info);
  gst_buffer_unref (out_buf);

  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_transform dimchg, moving the first dimension
 */
TEST (testTensorTransform, dimchg)
{
  _test_dimchg ("2:3:4:1", 0, 2);
  _test_dimchg ("2:3:4:5", 0, 3);
}

/**
 * @brief Test for tensor_transform dimchg, moving a dimension other than the first
 */
TEST (testTensorTransform, dimchgFromNonZeroDim)
{
  _test_dimchg ("2:3:4:1", 1, 2);
  _test_dimchg ("2:3:4:5", 1, 2);
  _test_dimchg ("2:3:4:5", 1, 3);
  _test_dimchg ("2:3:4:5", 2, 3);
  _test_dimchg ("2:3:4:2:2:2", 2, 4);
}

/**
 * @brief Test for tensor_transform dimchg of a flexible tensor
 */
TEST (testTensorTransform, dimchgFlexible)
{
  GstHarness *h;
  GstBuffer *buf, *out_buf;
  GstCaps *caps;
  GstMemory *mem;
  GstTensorMetaInfo meta;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  g_object_set (h->element, "mode", GTT_DIMCHG, "option", "1:2", NULL);

  caps = gst_caps_from_string (GST_TENSORS_FLEX_CAP_DEFAULT);
  gst_caps_set_simple (caps, "framerate", GST_TYPE_FRACTION, 0, 1, NULL);
  gst_harness_set_src_caps (h, caps);

  buf = gst_buffer_new ();
  gst_buffer_append_memory (buf, _new_flex_memory ("4:3:2", TRUE, 0U));
  gst_buffer_append_memory (buf, _new_flex_memory ("4:3:2", TRUE, 0U));

  EXPECT_EQ (gst_harness_push (h, buf), GST_FLOW_OK);

  out_buf = gst_harness_pull (h);
  ASSERT_TRUE (out_buf != NULL);
  mem = gst_buffer_peek_memory (out_buf, 0);
  ASSERT_TRUE (gst_tensor_meta_info_parse_memory (&meta, mem));
  EXPECT_EQ (meta.dimension[0], 4U);
  EXPECT_EQ (meta.dimension[1], 2U);
  EXPECT_EQ (meta.dimension[2], 3U);
  gst_buffer_unref (out_buf);

  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_transform dimchg, a flexible tensor of a lower rank
 */
TEST (testTensorTransform, dimchgFlexibleShortRank_n)
{
  GstHarness *h;
  GstBuffer *buf;
  GstCaps *caps;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  g_object_set (h->element, "mode", GTT_DIMCHG, "option", "1:2", NULL);

  caps = gst_caps_from_string (GST_TENSORS_FLEX_CAP_DEFAULT);
  gst_caps_set_simple (caps, "framerate", GST_TYPE_FRACTION, 0, 1, NULL);
  gst_harness_set_src_caps (h, caps);

  /* the tensor has no third dimension for the second one to move to */
  buf = gst_buffer_new ();
  gst_buffer_append_memory (buf, _new_flex_memory ("4:3", TRUE, 0U));
  gst_buffer_append_memory (buf, _new_flex_memory ("4:3", TRUE, 0U));

  EXPECT_EQ (gst_harness_push (h, buf), GST_FLOW_ERROR);
  EXPECT_EQ (gst_harness_buffers_received (h), 0U);

  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_transform arithmetic (float32, add .5)
 */
TEST (testTensorTransform, arithmetic1)
{
  const guint num_buffers = 3;
  const guint array_size = 5;

  GstHarness *h;
  GstBuffer *in_buf, *out_buf;
  GstTensorsConfig config;
  GstMemory *mem;
  GstMapInfo info;
  guint i, b;
  gsize data_size;

  h = gst_harness_new ("tensor_transform");

  g_object_set (h->element, "mode", GTT_ARITHMETIC, "option", "add:.5", NULL);
  g_object_set (h->element, "acceleration", (gboolean) FALSE, NULL);

  /* input tensor info */
  gst_tensors_config_init (&config);
  config.info.num_tensors = 1U;
  config.info.info[0].type = _NNS_FLOAT32;
  gst_tensor_parse_dimension ("5", config.info.info[0].dimension);
  config.rate_n = 0;
  config.rate_d = 1;

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));
  data_size = gst_tensors_info_get_size (&config.info, 0);

  /* push buffers */
  for (b = 0; b < num_buffers; b++) {
    /* set input buffer */
    in_buf = gst_harness_create_buffer (h, data_size);

    mem = gst_buffer_peek_memory (in_buf, 0);
    ASSERT_TRUE (gst_memory_map (mem, &info, GST_MAP_WRITE));

    for (i = 0; i < array_size; i++) {
      float value = (i + 1) * (b + 1) + .2;
      ((float *) info.data)[i] = value;
    }

    gst_memory_unmap (mem, &info);

    EXPECT_EQ (gst_harness_push (h, in_buf), GST_FLOW_OK);

    /* get output buffer */
    out_buf = gst_harness_pull (h);

    ASSERT_TRUE (out_buf != NULL);
    ASSERT_EQ (gst_buffer_n_memory (out_buf), 1U);
    ASSERT_EQ (gst_buffer_get_size (out_buf), data_size);

    mem = gst_buffer_peek_memory (out_buf, 0);
    ASSERT_TRUE (gst_memory_map (mem, &info, GST_MAP_READ));

    for (i = 0; i < array_size; i++) {
      float expected = (i + 1) * (b + 1) + .2 + .5;
      EXPECT_FLOAT_EQ (((float *) info.data)[i], expected);
    }

    gst_memory_unmap (mem, &info);
    gst_buffer_unref (out_buf);
  }

  EXPECT_EQ (gst_harness_buffers_received (h), num_buffers);
  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_transform arithmetic (acceleration, float32, add .5)
 */
TEST (testTensorTransform, arithmetic1Accel)
{
  const guint num_buffers = 3;
  const guint array_size = 5;

  GstHarness *h;
  GstBuffer *in_buf, *out_buf;
  GstTensorsConfig config;
  GstMemory *mem;
  GstMapInfo info;
  guint i, b;
  gsize data_size;

  h = gst_harness_new ("tensor_transform");

  g_object_set (h->element, "mode", GTT_ARITHMETIC, "option", "add:.5", NULL);
  g_object_set (h->element, "acceleration", (gboolean) TRUE, NULL);

  /* input tensor info */
  gst_tensors_config_init (&config);
  config.info.num_tensors = 1U;
  config.info.info[0].type = _NNS_FLOAT32;
  gst_tensor_parse_dimension ("5", config.info.info[0].dimension);
  config.rate_n = 0;
  config.rate_d = 1;

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));
  data_size = gst_tensors_info_get_size (&config.info, 0);

  /* push buffers */
  for (b = 0; b < num_buffers; b++) {
    /* set input buffer */
    in_buf = gst_harness_create_buffer (h, data_size);

    mem = gst_buffer_peek_memory (in_buf, 0);
    ASSERT_TRUE (gst_memory_map (mem, &info, GST_MAP_WRITE));

    for (i = 0; i < array_size; i++) {
      float value = (i + 1) * (b + 1) + .2;
      ((float *) info.data)[i] = value;
    }

    gst_memory_unmap (mem, &info);

    EXPECT_EQ (gst_harness_push (h, in_buf), GST_FLOW_OK);

    /* get output buffer */
    out_buf = gst_harness_pull (h);

    ASSERT_TRUE (out_buf != NULL);
    ASSERT_EQ (gst_buffer_n_memory (out_buf), 1U);
    ASSERT_EQ (gst_buffer_get_size (out_buf), data_size);

    mem = gst_buffer_peek_memory (out_buf, 0);
    ASSERT_TRUE (gst_memory_map (mem, &info, GST_MAP_READ));

    for (i = 0; i < array_size; i++) {
      float expected = (i + 1) * (b + 1) + .2 + .5;
      EXPECT_FLOAT_EQ (((float *) info.data)[i], expected);
    }

    gst_memory_unmap (mem, &info);
    gst_buffer_unref (out_buf);
  }

  EXPECT_EQ (gst_harness_buffers_received (h), num_buffers);
  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_transform arithmetic (float64, mul .5)
 */
TEST (testTensorTransform, arithmetic2)
{
  const guint num_buffers = 3;
  const guint array_size = 5;

  GstHarness *h;
  GstBuffer *in_buf, *out_buf;
  GstTensorsConfig config;
  GstMemory *mem;
  GstMapInfo info;
  guint i, b;
  gsize data_size;

  h = gst_harness_new ("tensor_transform");

  g_object_set (h->element, "mode", GTT_ARITHMETIC, "option", "mul:.5", NULL);
  g_object_set (h->element, "acceleration", (gboolean) FALSE, NULL);

  /* input tensor info */
  gst_tensors_config_init (&config);
  config.info.num_tensors = 1U;
  config.info.info[0].type = _NNS_FLOAT64;
  gst_tensor_parse_dimension ("5", config.info.info[0].dimension);
  config.rate_n = 0;
  config.rate_d = 1;

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));
  data_size = gst_tensors_info_get_size (&config.info, 0);

  /* push buffers */
  for (b = 0; b < num_buffers; b++) {
    /* set input buffer */
    in_buf = gst_harness_create_buffer (h, data_size);

    mem = gst_buffer_peek_memory (in_buf, 0);
    ASSERT_TRUE (gst_memory_map (mem, &info, GST_MAP_WRITE));

    for (i = 0; i < array_size; i++) {
      double value = (i + 1) * (b + 1) + .2;
      ((double *) info.data)[i] = value;
    }

    gst_memory_unmap (mem, &info);

    EXPECT_EQ (gst_harness_push (h, in_buf), GST_FLOW_OK);

    /* get output buffer */
    out_buf = gst_harness_pull (h);

    ASSERT_TRUE (out_buf != NULL);
    ASSERT_EQ (gst_buffer_n_memory (out_buf), 1U);
    ASSERT_EQ (gst_buffer_get_size (out_buf), data_size);

    mem = gst_buffer_peek_memory (out_buf, 0);
    ASSERT_TRUE (gst_memory_map (mem, &info, GST_MAP_READ));

    for (i = 0; i < array_size; i++) {
      double expected = ((i + 1) * (b + 1) + .2) * .5;
      EXPECT_DOUBLE_EQ (((double *) info.data)[i], expected);
    }

    gst_memory_unmap (mem, &info);
    gst_buffer_unref (out_buf);
  }

  EXPECT_EQ (gst_harness_buffers_received (h), num_buffers);
  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_transform arithmetic (acceleration, float64, mul .5)
 */
TEST (testTensorTransform, arithmetic2Accel)
{
  const guint num_buffers = 3;
  const guint array_size = 5;

  GstHarness *h;
  GstBuffer *in_buf, *out_buf;
  GstTensorsConfig config;
  GstMemory *mem;
  GstMapInfo info;
  guint i, b;
  gsize data_size;

  h = gst_harness_new ("tensor_transform");

  g_object_set (h->element, "mode", GTT_ARITHMETIC, "option", "mul:.5", NULL);
  g_object_set (h->element, "acceleration", (gboolean) TRUE, NULL);

  /* input tensor info */
  gst_tensors_config_init (&config);
  config.info.num_tensors = 1U;
  config.info.info[0].type = _NNS_FLOAT64;
  gst_tensor_parse_dimension ("5", config.info.info[0].dimension);
  config.rate_n = 0;
  config.rate_d = 1;

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));
  data_size = gst_tensors_info_get_size (&config.info, 0);

  /* push buffers */
  for (b = 0; b < num_buffers; b++) {
    /* set input buffer */
    in_buf = gst_harness_create_buffer (h, data_size);

    mem = gst_buffer_peek_memory (in_buf, 0);
    ASSERT_TRUE (gst_memory_map (mem, &info, GST_MAP_WRITE));

    for (i = 0; i < array_size; i++) {
      double value = (i + 1) * (b + 1) + .2;
      ((double *) info.data)[i] = value;
    }

    gst_memory_unmap (mem, &info);

    EXPECT_EQ (gst_harness_push (h, in_buf), GST_FLOW_OK);

    /* get output buffer */
    out_buf = gst_harness_pull (h);

    ASSERT_TRUE (out_buf != NULL);
    ASSERT_EQ (gst_buffer_n_memory (out_buf), 1U);
    ASSERT_EQ (gst_buffer_get_size (out_buf), data_size);

    mem = gst_buffer_peek_memory (out_buf, 0);
    ASSERT_TRUE (gst_memory_map (mem, &info, GST_MAP_READ));

    for (i = 0; i < array_size; i++) {
      double expected = ((i + 1) * (b + 1) + .2) * .5;
      EXPECT_DOUBLE_EQ (((double *) info.data)[i], expected);
    }

    gst_memory_unmap (mem, &info);
    gst_buffer_unref (out_buf);
  }

  EXPECT_EQ (gst_harness_buffers_received (h), num_buffers);
  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_transform arithmetic (typecast uint8 > float32, add .5, mul .2)
 */
TEST (testTensorTransform, arithmetic3)
{
  const guint num_buffers = 3;
  const guint array_size = 5;

  GstHarness *h;
  GstBuffer *in_buf, *out_buf;
  GstTensorsConfig config;
  GstMemory *mem;
  GstMapInfo info;
  guint i, b;
  gsize data_in_size, data_out_size;

  h = gst_harness_new ("tensor_transform");

  g_object_set (h->element, "mode", GTT_ARITHMETIC, "option",
      "typecast:float32,add:.5,mul:0.2", NULL);
  g_object_set (h->element, "acceleration", (gboolean) FALSE, NULL);

  /* input tensor info */
  gst_tensors_config_init (&config);
  config.info.num_tensors = 1U;
  config.info.info[0].type = _NNS_UINT8;
  gst_tensor_parse_dimension ("5", config.info.info[0].dimension);
  config.rate_n = 0;
  config.rate_d = 1;

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));
  data_in_size = gst_tensors_info_get_size (&config.info, 0);

  config.info.info[0].type = _NNS_FLOAT32;
  data_out_size = gst_tensors_info_get_size (&config.info, 0);

  /* push buffers */
  for (b = 0; b < num_buffers; b++) {
    /* set input buffer */
    in_buf = gst_harness_create_buffer (h, data_in_size);

    mem = gst_buffer_peek_memory (in_buf, 0);
    ASSERT_TRUE (gst_memory_map (mem, &info, GST_MAP_WRITE));

    for (i = 0; i < array_size; i++) {
      uint8_t value = (i + 1) * (b + 1);
      ((uint8_t *) info.data)[i] = value;
    }

    gst_memory_unmap (mem, &info);

    EXPECT_EQ (gst_harness_push (h, in_buf), GST_FLOW_OK);

    /* get output buffer */
    out_buf = gst_harness_pull (h);

    ASSERT_TRUE (out_buf != NULL);
    ASSERT_EQ (gst_buffer_n_memory (out_buf), 1U);
    ASSERT_EQ (gst_buffer_get_size (out_buf), data_out_size);

    mem = gst_buffer_peek_memory (out_buf, 0);
    ASSERT_TRUE (gst_memory_map (mem, &info, GST_MAP_READ));

    for (i = 0; i < array_size; i++) {
      float expected = ((i + 1) * (b + 1) + .5) * .2;
      EXPECT_FLOAT_EQ (((float *) info.data)[i], expected);
    }

    gst_memory_unmap (mem, &info);
    gst_buffer_unref (out_buf);
  }

  EXPECT_EQ (gst_harness_buffers_received (h), num_buffers);
  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_transform arithmetic (acceleration, typecast uint8 > float32, add .5, mul .2)
 */
TEST (testTensorTransform, arithmetic3Accel)
{
  const guint num_buffers = 3;
  const guint array_size = 5;

  GstHarness *h;
  GstBuffer *in_buf, *out_buf;
  GstTensorsConfig config;
  GstMemory *mem;
  GstMapInfo info;
  guint i, b;
  gsize data_in_size, data_out_size;

  h = gst_harness_new ("tensor_transform");

  g_object_set (h->element, "mode", GTT_ARITHMETIC, "option",
      "typecast:float32,add:.5,mul:0.2", NULL);
  g_object_set (h->element, "acceleration", (gboolean) TRUE, NULL);

  /* input tensor info */
  gst_tensors_config_init (&config);
  config.info.num_tensors = 1U;
  config.info.info[0].type = _NNS_UINT8;
  gst_tensor_parse_dimension ("5", config.info.info[0].dimension);
  config.rate_n = 0;
  config.rate_d = 1;

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));
  data_in_size = gst_tensors_info_get_size (&config.info, 0);

  config.info.info[0].type = _NNS_FLOAT32;
  data_out_size = gst_tensors_info_get_size (&config.info, 0);

  /* push buffers */
  for (b = 0; b < num_buffers; b++) {
    /* set input buffer */
    in_buf = gst_harness_create_buffer (h, data_in_size);

    mem = gst_buffer_peek_memory (in_buf, 0);
    ASSERT_TRUE (gst_memory_map (mem, &info, GST_MAP_WRITE));

    for (i = 0; i < array_size; i++) {
      uint8_t value = (i + 1) * (b + 1);
      ((uint8_t *) info.data)[i] = value;
    }

    gst_memory_unmap (mem, &info);

    EXPECT_EQ (gst_harness_push (h, in_buf), GST_FLOW_OK);

    /* get output buffer */
    out_buf = gst_harness_pull (h);

    ASSERT_TRUE (out_buf != NULL);
    ASSERT_EQ (gst_buffer_n_memory (out_buf), 1U);
    ASSERT_EQ (gst_buffer_get_size (out_buf), data_out_size);

    mem = gst_buffer_peek_memory (out_buf, 0);
    ASSERT_TRUE (gst_memory_map (mem, &info, GST_MAP_READ));

    for (i = 0; i < array_size; i++) {
      float expected = ((i + 1) * (b + 1) + .5) * .2;
      EXPECT_FLOAT_EQ (((float *) info.data)[i], expected);
    }

    gst_memory_unmap (mem, &info);
    gst_buffer_unref (out_buf);
  }

  EXPECT_EQ (gst_harness_buffers_received (h), num_buffers);
  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_transform arithmetic (typecast uint8 > float64, add .2, add .1, final typecast uint16 will be ignored)
 */
TEST (testTensorTransform, arithmetic4)
{
  const guint num_buffers = 3;
  const guint array_size = 5;

  GstHarness *h;
  GstBuffer *in_buf, *out_buf;
  GstTensorsConfig config;
  GstMemory *mem;
  GstMapInfo info;
  guint i, b;
  gsize data_in_size, data_out_size;

  h = gst_harness_new ("tensor_transform");

  g_object_set (h->element, "mode", GTT_ARITHMETIC, "option",
      "typecast:float64,add:0.2,add:0.1,typecast:uint16", NULL);
  g_object_set (h->element, "acceleration", (gboolean) FALSE, NULL);

  /* input tensor info */
  gst_tensors_config_init (&config);
  config.info.num_tensors = 1U;
  config.info.info[0].type = _NNS_UINT8;
  gst_tensor_parse_dimension ("5", config.info.info[0].dimension);
  config.rate_n = 0;
  config.rate_d = 1;

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));
  data_in_size = gst_tensors_info_get_size (&config.info, 0);

  config.info.info[0].type = _NNS_FLOAT64;
  data_out_size = gst_tensors_info_get_size (&config.info, 0);

  /* push buffers */
  for (b = 0; b < num_buffers; b++) {
    /* set input buffer */
    in_buf = gst_harness_create_buffer (h, data_in_size);

    mem = gst_buffer_peek_memory (in_buf, 0);
    ASSERT_TRUE (gst_memory_map (mem, &info, GST_MAP_WRITE));

    for (i = 0; i < array_size; i++) {
      uint8_t value = (i + 1) * (b + 1);
      ((uint8_t *) info.data)[i] = value;
    }

    gst_memory_unmap (mem, &info);

    EXPECT_EQ (gst_harness_push (h, in_buf), GST_FLOW_OK);

    /* get output buffer */
    out_buf = gst_harness_pull (h);

    ASSERT_TRUE (out_buf != NULL);
    ASSERT_EQ (gst_buffer_n_memory (out_buf), 1U);
    ASSERT_EQ (gst_buffer_get_size (out_buf), data_out_size);

    mem = gst_buffer_peek_memory (out_buf, 0);
    ASSERT_TRUE (gst_memory_map (mem, &info, GST_MAP_READ));

    for (i = 0; i < array_size; i++) {
      double expected = (i + 1) * (b + 1) + .3;
      EXPECT_DOUBLE_EQ (((double *) info.data)[i], expected);
    }

    gst_memory_unmap (mem, &info);
    gst_buffer_unref (out_buf);
  }

  EXPECT_EQ (gst_harness_buffers_received (h), num_buffers);
  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_transform arithmetic.
 * - option : acceleration, typecast uint8 > float64, add .2, add .1
 * - final typecast uint16 will be ignored.
 */
TEST (testTensorTransform, arithmetic4Accel)
{
  const guint num_buffers = 3;
  const guint array_size = 5;

  GstHarness *h;
  GstBuffer *in_buf, *out_buf;
  GstTensorsConfig config;
  GstMemory *mem;
  GstMapInfo info;
  guint i, b;
  gsize data_in_size, data_out_size;

  h = gst_harness_new ("tensor_transform");

  g_object_set (h->element, "mode", GTT_ARITHMETIC, "option",
      "typecast:float64,add:0.2,add:0.1,typecast:uint16", NULL);
  g_object_set (h->element, "acceleration", (gboolean) TRUE, NULL);

  /* input tensor info */
  gst_tensors_config_init (&config);
  config.info.num_tensors = 1U;
  config.info.info[0].type = _NNS_UINT8;
  gst_tensor_parse_dimension ("5", config.info.info[0].dimension);
  config.rate_n = 0;
  config.rate_d = 1;

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));
  data_in_size = gst_tensors_info_get_size (&config.info, 0);

  config.info.info[0].type = _NNS_FLOAT64;
  data_out_size = gst_tensors_info_get_size (&config.info, 0);

  /* push buffers */
  for (b = 0; b < num_buffers; b++) {
    /* set input buffer */
    in_buf = gst_harness_create_buffer (h, data_in_size);

    mem = gst_buffer_peek_memory (in_buf, 0);
    ASSERT_TRUE (gst_memory_map (mem, &info, GST_MAP_WRITE));

    for (i = 0; i < array_size; i++) {
      uint8_t value = (i + 1) * (b + 1);
      ((uint8_t *) info.data)[i] = value;
    }

    gst_memory_unmap (mem, &info);

    EXPECT_EQ (gst_harness_push (h, in_buf), GST_FLOW_OK);

    /* get output buffer */
    out_buf = gst_harness_pull (h);

    ASSERT_TRUE (out_buf != NULL);
    ASSERT_EQ (gst_buffer_n_memory (out_buf), 1U);
    ASSERT_EQ (gst_buffer_get_size (out_buf), data_out_size);

    mem = gst_buffer_peek_memory (out_buf, 0);
    ASSERT_TRUE (gst_memory_map (mem, &info, GST_MAP_READ));

    for (i = 0; i < array_size; i++) {
      double expected = (i + 1) * (b + 1) + .3;
      EXPECT_DOUBLE_EQ (((double *) info.data)[i], expected);
    }

    gst_memory_unmap (mem, &info);
    gst_buffer_unref (out_buf);
  }

  EXPECT_EQ (gst_harness_buffers_received (h), num_buffers);
  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_transform arithmetic (typecast uint8 > int32, mul 2, div 2, add -1)
 */
TEST (testTensorTransform, arithmetic5)
{
  const guint num_buffers = 3;
  const guint array_size = 5;

  GstHarness *h;
  GstBuffer *in_buf, *out_buf;
  GstTensorsConfig config;
  GstMemory *mem;
  GstMapInfo info;
  guint i, b;
  gsize data_in_size, data_out_size;

  h = gst_harness_new ("tensor_transform");

  g_object_set (h->element, "mode", GTT_ARITHMETIC, "option",
      "typecast:int32,mul:2,div:2,add:-1", NULL);
  g_object_set (h->element, "acceleration", (gboolean) FALSE, NULL);

  /* input tensor info */
  gst_tensors_config_init (&config);
  config.info.num_tensors = 1U;
  config.info.info[0].type = _NNS_UINT8;
  gst_tensor_parse_dimension ("5", config.info.info[0].dimension);
  config.rate_n = 0;
  config.rate_d = 1;

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));
  data_in_size = gst_tensors_info_get_size (&config.info, 0);

  config.info.info[0].type = _NNS_INT32;
  data_out_size = gst_tensors_info_get_size (&config.info, 0);

  /* push buffers */
  for (b = 0; b < num_buffers; b++) {
    /* set input buffer */
    in_buf = gst_harness_create_buffer (h, data_in_size);

    mem = gst_buffer_peek_memory (in_buf, 0);
    ASSERT_TRUE (gst_memory_map (mem, &info, GST_MAP_WRITE));

    for (i = 0; i < array_size; i++) {
      uint8_t value = (i + 1) * (b + 1);
      ((uint8_t *) info.data)[i] = value;
    }

    gst_memory_unmap (mem, &info);

    EXPECT_EQ (gst_harness_push (h, in_buf), GST_FLOW_OK);

    /* get output buffer */
    out_buf = gst_harness_pull (h);

    ASSERT_TRUE (out_buf != NULL);
    ASSERT_EQ (gst_buffer_n_memory (out_buf), 1U);
    ASSERT_EQ (gst_buffer_get_size (out_buf), data_out_size);

    mem = gst_buffer_peek_memory (out_buf, 0);
    ASSERT_TRUE (gst_memory_map (mem, &info, GST_MAP_READ));

    for (i = 0; i < array_size; i++) {
      int32_t expected = (i + 1) * (b + 1) - 1;
      EXPECT_EQ (((int32_t *) info.data)[i], expected);
    }

    gst_memory_unmap (mem, &info);
    gst_buffer_unref (out_buf);
  }

  EXPECT_EQ (gst_harness_buffers_received (h), num_buffers);
  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_transform arithmetic (acceleration, typecast uint8 > int32, mul 2, div 2, add -1)
 */
TEST (testTensorTransform, arithmetic5Accel)
{
  const guint num_buffers = 3;
  const guint array_size = 5;

  GstHarness *h;
  GstBuffer *in_buf, *out_buf;
  GstTensorsConfig config;
  GstMemory *mem;
  GstMapInfo info;
  guint i, b;
  gsize data_in_size, data_out_size;

  h = gst_harness_new ("tensor_transform");

  g_object_set (h->element, "mode", GTT_ARITHMETIC, "option",
      "typecast:int32,mul:2,div:2,add:-1", NULL);
  g_object_set (h->element, "acceleration", (gboolean) TRUE, NULL);

  /* input tensor info */
  gst_tensors_config_init (&config);
  config.info.num_tensors = 1U;
  config.info.info[0].type = _NNS_UINT8;
  gst_tensor_parse_dimension ("5", config.info.info[0].dimension);
  config.rate_n = 0;
  config.rate_d = 1;

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));
  data_in_size = gst_tensors_info_get_size (&config.info, 0);

  config.info.info[0].type = _NNS_INT32;
  data_out_size = gst_tensors_info_get_size (&config.info, 0);

  /* push buffers */
  for (b = 0; b < num_buffers; b++) {
    /* set input buffer */
    in_buf = gst_harness_create_buffer (h, data_in_size);

    mem = gst_buffer_peek_memory (in_buf, 0);
    ASSERT_TRUE (gst_memory_map (mem, &info, GST_MAP_WRITE));

    for (i = 0; i < array_size; i++) {
      uint8_t value = (i + 1) * (b + 1);
      ((uint8_t *) info.data)[i] = value;
    }

    gst_memory_unmap (mem, &info);

    EXPECT_EQ (gst_harness_push (h, in_buf), GST_FLOW_OK);

    /* get output buffer */
    out_buf = gst_harness_pull (h);

    ASSERT_TRUE (out_buf != NULL);
    ASSERT_EQ (gst_buffer_n_memory (out_buf), 1U);
    ASSERT_EQ (gst_buffer_get_size (out_buf), data_out_size);

    mem = gst_buffer_peek_memory (out_buf, 0);
    ASSERT_TRUE (gst_memory_map (mem, &info, GST_MAP_READ));

    for (i = 0; i < array_size; i++) {
      int32_t expected = (i + 1) * (b + 1) - 1;
      EXPECT_EQ (((int32_t *) info.data)[i], expected);
    }

    gst_memory_unmap (mem, &info);
    gst_buffer_unref (out_buf);
  }

  EXPECT_EQ (gst_harness_buffers_received (h), num_buffers);
  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_transform arithmetic, per-channel
 */
TEST (testTensorTransform, arithmeticPerChannel)
{
  const guint num_buffers = 3;
  const guint array_size = 5; /* channel size : 5 */

  GstHarness *h;
  GstBuffer *in_buf, *out_buf;
  GstTensorsConfig config;
  GstMemory *mem;
  GstMapInfo info;
  guint i, b;
  gsize data_in_size, data_out_size;

  h = gst_harness_new ("tensor_transform");

  g_object_set (h->element, "mode", GTT_ARITHMETIC, "option",
      "typecast:int32,per-channel:true@0,mul:1@0,mul:2@1,mul:3@2,mul:4@3,mul:5@4,add:-1@0,add:-2@1,add:-3@2,add:-4@3,add:-5@4",
      NULL);
  g_object_set (h->element, "acceleration", (gboolean) FALSE, NULL);

  /**
   * 1  2  3  4  5 -> 0  2  6 12 20
   * 2  4  6  8 10 -> 1  6 15 28 45
   * 3  6  9 12 15 -> 2 10 24 44 70
   */

  /* input tensor info */
  gst_tensors_config_init (&config);
  config.info.num_tensors = 1U;
  config.info.info[0].type = _NNS_UINT8;
  gst_tensor_parse_dimension ("5", config.info.info[0].dimension);
  config.rate_n = 0;
  config.rate_d = 1;

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));
  data_in_size = gst_tensors_info_get_size (&config.info, 0);

  config.info.info[0].type = _NNS_INT32;
  data_out_size = gst_tensors_info_get_size (&config.info, 0);

  /* push buffers */
  for (b = 0; b < num_buffers; b++) {
    /* set input buffer */
    in_buf = gst_harness_create_buffer (h, data_in_size);

    mem = gst_buffer_peek_memory (in_buf, 0);
    ASSERT_TRUE (gst_memory_map (mem, &info, GST_MAP_WRITE));

    for (i = 0; i < array_size; i++) {
      uint8_t value = (i + 1) * (b + 1);
      ((uint8_t *) info.data)[i] = value;
    }

    gst_memory_unmap (mem, &info);

    EXPECT_EQ (gst_harness_push (h, in_buf), GST_FLOW_OK);

    /* get output buffer */
    out_buf = gst_harness_pull (h);

    ASSERT_TRUE (out_buf != NULL);
    ASSERT_EQ (gst_buffer_n_memory (out_buf), 1U);
    ASSERT_EQ (gst_buffer_get_size (out_buf), data_out_size);

    mem = gst_buffer_peek_memory (out_buf, 0);
    ASSERT_TRUE (gst_memory_map (mem, &info, GST_MAP_READ));

    for (i = 0; i < array_size; i++) {
      int32_t expected = ((i + 1) * (b + 1)) * (i + 1) - (i + 1);
      EXPECT_EQ (((int32_t *) info.data)[i], expected);
    }

    gst_memory_unmap (mem, &info);
    gst_buffer_unref (out_buf);
  }

  EXPECT_EQ (gst_harness_buffers_received (h), num_buffers);
  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_transform arithmetic, per-channel with acceleration
 */
TEST (testTensorTransform, arithmeticPerChannelAccel)
{
  const guint array_size = 6; /* 3 channels of 2 pixels */

  GstHarness *h;
  GstBuffer *in_buf, *out_buf;
  GstTensorsConfig config;
  GstMemory *mem;
  GstMapInfo info;
  guint i;
  gsize data_size;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  g_object_set (h->element, "mode", GTT_ARITHMETIC, "option",
      "per-channel:true@0,add:10@1", NULL);
  g_object_set (h->element, "acceleration", (gboolean) TRUE, NULL);

  gst_tensors_config_init (&config);
  config.info.num_tensors = 1U;
  config.info.info[0].type = _NNS_UINT8;
  gst_tensor_parse_dimension ("3:2:1:1", config.info.info[0].dimension);
  config.rate_n = 0;
  config.rate_d = 1;

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));
  data_size = gst_tensors_info_get_size (&config.info, 0);

  in_buf = gst_harness_create_buffer (h, data_size);
  mem = gst_buffer_peek_memory (in_buf, 0);
  ASSERT_TRUE (gst_memory_map (mem, &info, GST_MAP_WRITE));
  for (i = 0; i < array_size; i++)
    ((uint8_t *) info.data)[i] = (uint8_t) i;
  gst_memory_unmap (mem, &info);

  EXPECT_EQ (gst_harness_push (h, in_buf), GST_FLOW_OK);

  out_buf = gst_harness_pull (h);
  ASSERT_TRUE (out_buf != NULL);
  ASSERT_EQ (gst_buffer_get_size (out_buf), data_size);

  mem = gst_buffer_peek_memory (out_buf, 0);
  ASSERT_TRUE (gst_memory_map (mem, &info, GST_MAP_READ));
  for (i = 0; i < array_size; i++) {
    uint8_t expected = (uint8_t) (i + ((i % 3 == 1) ? 10 : 0));
    EXPECT_EQ (((uint8_t *) info.data)[i], expected);
  }
  gst_memory_unmap (mem, &info);
  gst_buffer_unref (out_buf);

  gst_harness_teardown (h);
}

/**
 * @brief An operator needs a comma even after an exponent or a channel index.
 */
TEST (testTensorTransform, arithmeticMissingComma_n)
{
  const gchar *options[] = {
    "add:1mul:2",
    "mul:1e-2div:3",
    "per-channel:true@0,add:1@0mul:2@1",
  };

  for (const gchar *option : options) {
    GstHarness *h = gst_harness_new ("tensor_transform");
    gchar *str = NULL;

    ASSERT_NE (h, nullptr);
    g_object_set (h->element, "mode", GTT_ARITHMETIC, "option", option, NULL);
    g_object_get (h->element, "option", &str, NULL);
    EXPECT_EQ (str, nullptr) << option;
    g_free (str);
    gst_harness_teardown (h);
  }
}

/**
 * @brief A malformed replacement must keep both operators of the previous option.
 */
TEST (testTensorTransform, arithmeticMissingCommaUpdate_n)
{
  GstHarness *h = _new_transform_static_harness (
      GTT_ARITHMETIC, "add:2,mul:3", FALSE, _NNS_UINT8, "1", FALSE);
  gchar *str = NULL;
  GstBuffer *out;
  guint8 result = 0;

  ASSERT_NE (h, nullptr);
  g_object_set (h->element, "option", "add:4mul:2", NULL);
  g_object_get (h->element, "option", &str, NULL);
  EXPECT_STREQ (str, "add:2,mul:3");
  g_free (str);

  ASSERT_EQ (_push_tensor_of_size (h, 1), GST_FLOW_OK);
  out = gst_harness_pull (h);
  ASSERT_NE (out, nullptr);
  EXPECT_EQ (gst_buffer_extract (out, 0, &result, 1), 1U);
  EXPECT_EQ (result, 9U); /* (1 + 2) * 3 */
  gst_buffer_unref (out);
  gst_harness_teardown (h);
}

/**
 * @brief Configure tensor_transform for the per-channel arithmetic tests.
 */
static GstHarness *
_arith_per_channel_harness (const gchar *option, gboolean accel)
{
  GstHarness *h;
  GstTensorsConfig config;
  gchar *str = NULL;

  h = gst_harness_new ("tensor_transform");
  if (!h)
    return NULL;

  g_object_set (h->element, "mode", GTT_ARITHMETIC, "option", option, NULL);
  g_object_set (h->element, "acceleration", accel, NULL);

  g_object_get (h->element, "option", &str, NULL);
  if (!str) {
    gst_harness_teardown (h);
    return NULL;
  }
  g_free (str);

  gst_tensors_config_init (&config);
  config.info.num_tensors = 1U;
  config.info.info[0].type = _NNS_UINT8;
  gst_tensor_parse_dimension ("3:4:4:1", config.info.info[0].dimension);
  config.rate_n = 0;
  config.rate_d = 1;

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));
  return h;
}

/**
 * @brief Test for tensor_transform arithmetic, the documented channel dimension range
 */
TEST (testTensorTransform, arithmeticPerChannelDimBound)
{
  GstHarness *h;
  gchar *str = NULL;

  /* the option regex spells the rank limit out, keep the two in step */
  ASSERT_EQ (NNS_TENSOR_RANK_LIMIT, 16);

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  g_object_set (h->element, "mode", GTT_ARITHMETIC, "option",
      "per-channel:true@15,add:1", NULL);

  g_object_get (h->element, "option", &str, NULL);
  EXPECT_STREQ (str, "per-channel:true@15,add:1");
  g_free (str);

  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_transform arithmetic, channel dimension out of the rank
 */
TEST (testTensorTransform, arithmeticPerChannelDimOutOfRank_n)
{
  GstHarness *h;
  gchar *str = NULL;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  g_object_set (h->element, "mode", GTT_ARITHMETIC, "option",
      "per-channel:true@16,add:1", NULL);

  g_object_get (h->element, "option", &str, NULL);
  EXPECT_TRUE (str == NULL);

  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_transform arithmetic, channel dimension wrapping the rank
 */
TEST (testTensorTransform, arithmeticPerChannelDimOverflow_n)
{
  GstHarness *h;
  gchar *str = NULL;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  /* a dimension index out of the rank, which truncates to 0 in 32 bits */
  g_object_set (h->element, "mode", GTT_ARITHMETIC, "option",
      "per-channel:true@4294967296,add:1", NULL);

  g_object_get (h->element, "option", &str, NULL);
  EXPECT_TRUE (str == NULL);

  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_transform arithmetic, channel dimension not in the tensor
 */
TEST (testTensorTransform, arithmeticPerChannelDimNotInTensor_n)
{
  GstHarness *h;

  h = _arith_per_channel_harness ("per-channel:true@5,add:1", FALSE);
  ASSERT_TRUE (NULL != h);

  EXPECT_EQ (_push_tensor_of_size (h, 48U), GST_FLOW_ERROR);
  EXPECT_EQ (gst_harness_buffers_received (h), 0U);

  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_transform arithmetic, channel dimension not in the tensor
 */
TEST (testTensorTransform, arithmeticPerChannelDimNotInTensorAccel_n)
{
  GstHarness *h;

  h = _arith_per_channel_harness ("per-channel:true@5,add:1", TRUE);
  ASSERT_TRUE (NULL != h);

  EXPECT_EQ (_push_tensor_of_size (h, 48U), GST_FLOW_ERROR);
  EXPECT_EQ (gst_harness_buffers_received (h), 0U);

  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_transform arithmetic, channel index out of the channels
 */
TEST (testTensorTransform, arithmeticPerChannelIndexOutOfRange_n)
{
  GstHarness *h;

  h = _arith_per_channel_harness ("per-channel:true@0,add:1@10", FALSE);
  ASSERT_TRUE (NULL != h);

  EXPECT_EQ (_push_tensor_of_size (h, 48U), GST_FLOW_ERROR);
  EXPECT_EQ (gst_harness_buffers_received (h), 0U);

  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_transform arithmetic, channel index out of the channels
 */
TEST (testTensorTransform, arithmeticPerChannelIndexOutOfRangeAccel_n)
{
  GstHarness *h;

  h = _arith_per_channel_harness ("per-channel:true@0,add:1@10", TRUE);
  ASSERT_TRUE (NULL != h);

  EXPECT_EQ (_push_tensor_of_size (h, 48U), GST_FLOW_ERROR);
  EXPECT_EQ (gst_harness_buffers_received (h), 0U);

  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_transform arithmetic, channel index wrapping the int range
 */
TEST (testTensorTransform, arithmeticPerChannelIndexOverflow_n)
{
  GstHarness *h;

  /* 4294967296 is 0 when it is truncated to a 32bit index */
  h = _arith_per_channel_harness ("per-channel:true@0,add:1@4294967296", FALSE);
  ASSERT_TRUE (NULL != h);

  EXPECT_EQ (_push_tensor_of_size (h, 48U), GST_FLOW_ERROR);
  EXPECT_EQ (gst_harness_buffers_received (h), 0U);

  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_transform arithmetic (changing option string dynamically)
 */
TEST (testTensorTransform, arithmeticChangeOptionString)
{
  const guint array_size = 5;
  GstHarness *h;
  GstBuffer *in_buf, *out_buf;
  GstTensorsConfig config;
  GstMemory *mem;
  GstMapInfo info;
  guint i;
  gsize data_size;

  h = gst_harness_new ("tensor_transform");

  g_object_set (h->element, "mode", GTT_ARITHMETIC, "option", "add:.5", NULL);
  g_object_set (h->element, "acceleration", (gboolean) FALSE, NULL);

  /* input tensor info */
  gst_tensors_config_init (&config);
  config.info.num_tensors = 1U;
  config.info.info[0].type = _NNS_FLOAT32;
  gst_tensor_parse_dimension ("5", config.info.info[0].dimension);
  config.rate_n = 0;
  config.rate_d = 1;

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));
  data_size = gst_tensors_info_get_size (&config.info, 0);
  in_buf = gst_harness_create_buffer (h, data_size);

  mem = gst_buffer_peek_memory (in_buf, 0);
  ASSERT_TRUE (gst_memory_map (mem, &info, GST_MAP_WRITE));

  for (i = 0; i < array_size; i++) {
    float value = (i + 1) * (i * 3 + 1) + .2;
    ((float *) info.data)[i] = value;
  }

  gst_memory_unmap (mem, &info);

  EXPECT_EQ (gst_harness_push (h, in_buf), GST_FLOW_OK);

  /* get output buffer */
  out_buf = gst_harness_pull (h);

  ASSERT_TRUE (out_buf != NULL);
  ASSERT_EQ (gst_buffer_n_memory (out_buf), 1U);
  ASSERT_EQ (gst_buffer_get_size (out_buf), data_size);

  mem = gst_buffer_peek_memory (out_buf, 0);
  ASSERT_TRUE (gst_memory_map (mem, &info, GST_MAP_READ));

  for (i = 0; i < array_size; i++) {
    float expected = (i + 1) * (i * 3 + 1) + .2 + .5;
    EXPECT_FLOAT_EQ (((float *) info.data)[i], expected);
  }

  gst_memory_unmap (mem, &info);
  gst_buffer_unref (out_buf);

  /** Change the option string during runtime */
  g_object_set (h->element, "mode", GTT_ARITHMETIC, "option", "mul:20", NULL);
  in_buf = gst_harness_create_buffer (h, data_size);

  mem = gst_buffer_peek_memory (in_buf, 0);
  ASSERT_TRUE (gst_memory_map (mem, &info, GST_MAP_WRITE));

  for (i = 0; i < array_size; i++) {
    float value = (i + 1) * (i * 3 + 1) + .9;
    ((float *) info.data)[i] = value;
  }

  gst_memory_unmap (mem, &info);

  EXPECT_EQ (gst_harness_push (h, in_buf), GST_FLOW_OK);

  /* get output buffer */
  out_buf = gst_harness_pull (h);

  ASSERT_TRUE (out_buf != NULL);
  ASSERT_EQ (gst_buffer_n_memory (out_buf), 1U);
  ASSERT_EQ (gst_buffer_get_size (out_buf), data_size);

  mem = gst_buffer_peek_memory (out_buf, 0);
  ASSERT_TRUE (gst_memory_map (mem, &info, GST_MAP_READ));

  for (i = 0; i < array_size; i++) {
    float expected = ((i + 1) * (i * 3 + 1) + .9) * 20;
    EXPECT_FLOAT_EQ (((float *) info.data)[i], expected);
  }

  gst_memory_unmap (mem, &info);
  gst_buffer_unref (out_buf);

  EXPECT_EQ (gst_harness_buffers_received (h), 2U);
  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_transform arithmetic (flex tensor)
 */
TEST (testTensorTransform, arithmeticFlexTensor)
{
  const guint num_buffers = 3;
  const guint array_size = 5;

  GstHarness *h;
  GstBuffer *in_buf, *out_buf;
  GstTensorInfo in_info, out_info;
  GstCaps *caps;
  GstMemory *mem;
  GstMapInfo map;
  guint i, b;
  uint8_t *_input;
  float *_output;
  gsize data_in_size, data_out_size, hsize;
  GstTensorMetaInfo meta;

  h = gst_harness_new ("tensor_transform");

  g_object_set (h->element, "mode", GTT_ARITHMETIC, "option",
      "typecast:float32,add:.5,mul:0.2", NULL);

  /* in/out tensor info */
  gst_tensor_info_init (&in_info);
  in_info.type = _NNS_UINT8;
  gst_tensor_parse_dimension ("5", in_info.dimension);
  data_in_size = gst_tensor_info_get_size (&in_info);

  gst_tensor_info_copy (&out_info, &in_info);
  out_info.type = _NNS_FLOAT32;
  data_out_size = gst_tensor_info_get_size (&out_info);

  /* set caps (flex-tensor) */
  caps = gst_caps_from_string (GST_TENSORS_FLEX_CAP_DEFAULT);
  gst_caps_set_simple (caps, "framerate", GST_TYPE_FRACTION, 0, 1, NULL);

  gst_harness_set_src_caps (h, gst_caps_copy (caps));
  gst_harness_set_sink_caps (h, caps);

  /* push buffers */
  for (b = 0; b < num_buffers; b++) {
    /* set input buffer */
    gst_tensor_info_convert_to_meta (&in_info, &meta);
    hsize = gst_tensor_meta_info_get_header_size (&meta);

    in_buf = gst_harness_create_buffer (h, data_in_size + hsize);

    mem = gst_buffer_peek_memory (in_buf, 0);
    ASSERT_TRUE (gst_memory_map (mem, &map, GST_MAP_WRITE));
    gst_tensor_meta_info_update_header (&meta, map.data);

    _input = (uint8_t *) (map.data + hsize);
    for (i = 0; i < array_size; i++) {
      uint8_t value = (i + 1) * (b + 1);
      _input[i] = value;
    }

    gst_memory_unmap (mem, &map);

    EXPECT_EQ (gst_harness_push (h, in_buf), GST_FLOW_OK);

    /* get output buffer */
    out_buf = gst_harness_pull (h);

    ASSERT_TRUE (out_buf != NULL);
    ASSERT_EQ (gst_buffer_n_memory (out_buf), 1U);

    mem = gst_buffer_peek_memory (out_buf, 0);
    ASSERT_TRUE (gst_memory_map (mem, &map, GST_MAP_READ));

    gst_tensor_meta_info_parse_header (&meta, map.data);
    EXPECT_EQ (meta.type, _NNS_FLOAT32);
    EXPECT_EQ (meta.dimension[0], 5U);

    hsize = gst_tensor_meta_info_get_header_size (&meta);
    ASSERT_EQ (gst_buffer_get_size (out_buf), data_out_size + hsize);

    _output = (float *) (map.data + hsize);
    for (i = 0; i < array_size; i++) {
      float expected = ((i + 1) * (b + 1) + .5) * .2;
      EXPECT_FLOAT_EQ (_output[i], expected);
    }

    gst_memory_unmap (mem, &map);
    gst_buffer_unref (out_buf);
  }

  EXPECT_EQ (gst_harness_buffers_received (h), num_buffers);
  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_transform arithmetic (static to flexible tensor)
 */
TEST (testTensorTransform, arithmeticStaticToFlexTensor)
{
  const guint num_buffers = 3;
  const guint array_size = 5;

  GstHarness *h;
  GstBuffer *in_buf, *out_buf;
  GstTensorsConfig in_config, out_config;
  GstCaps *caps;
  GstMemory *mem;
  GstMapInfo map;
  guint i, b;
  uint8_t *_input;
  float *_output;
  gsize data_in_size, data_out_size, hsize;
  GstTensorMetaInfo meta;

  h = gst_harness_new ("tensor_transform");

  g_object_set (h->element, "mode", GTT_ARITHMETIC, "option",
      "typecast:float32,add:.5,mul:0.2", NULL);

  /* in/out tensor info */
  gst_tensors_config_init (&in_config);
  gst_tensors_config_init (&out_config);

  in_config.info.num_tensors = 1U;
  in_config.info.info[0].type = _NNS_UINT8;
  gst_tensor_parse_dimension ("5", in_config.info.info[0].dimension);
  in_config.rate_n = 10;
  in_config.rate_d = 1;

  gst_tensors_config_copy (&out_config, &in_config);
  out_config.info.info[0].type = _NNS_FLOAT32;

  data_in_size = gst_tensors_info_get_size (&in_config.info, 0);
  data_out_size = gst_tensors_info_get_size (&out_config.info, 0);

  /* set input caps (static tensor) */
  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&in_config));

  /* set output caps (flexible tensor) */
  caps = gst_caps_from_string (GST_TENSORS_FLEX_CAP_DEFAULT);
  gst_caps_set_simple (caps, "framerate", GST_TYPE_FRACTION, 10, 1, NULL);
  gst_harness_set_sink_caps (h, caps);

  /* push buffers */
  for (b = 0; b < num_buffers; b++) {
    /* set input buffer */
    in_buf = gst_harness_create_buffer (h, data_in_size);

    mem = gst_buffer_peek_memory (in_buf, 0);
    ASSERT_TRUE (gst_memory_map (mem, &map, GST_MAP_WRITE));

    _input = (uint8_t *) map.data;
    for (i = 0; i < array_size; i++) {
      uint8_t value = (i + 1) * (b + 1);
      _input[i] = value;
    }

    gst_memory_unmap (mem, &map);

    EXPECT_EQ (gst_harness_push (h, in_buf), GST_FLOW_OK);

    /* get output buffer */
    out_buf = gst_harness_pull (h);

    ASSERT_TRUE (out_buf != NULL);
    ASSERT_EQ (gst_buffer_n_memory (out_buf), 1U);

    mem = gst_buffer_peek_memory (out_buf, 0);
    ASSERT_TRUE (gst_memory_map (mem, &map, GST_MAP_READ));

    gst_tensor_meta_info_parse_header (&meta, map.data);
    EXPECT_EQ (meta.type, _NNS_FLOAT32);
    EXPECT_EQ (meta.dimension[0], 5U);

    hsize = gst_tensor_meta_info_get_header_size (&meta);
    ASSERT_EQ (gst_buffer_get_size (out_buf), data_out_size + hsize);

    _output = (float *) (map.data + hsize);
    for (i = 0; i < array_size; i++) {
      float expected = ((i + 1) * (b + 1) + .5) * .2;
      EXPECT_FLOAT_EQ (_output[i], expected);
    }

    gst_memory_unmap (mem, &map);
    gst_buffer_unref (out_buf);
  }

  EXPECT_EQ (gst_harness_buffers_received (h), num_buffers);
  gst_harness_teardown (h);
}

/**
 * @brief The number of tensors to test extra tensors (more than NNS_TENSOR_MEMORY_MAX).
 */
#define TEST_EXTRA_TENSORS_NUM (18U)

/**
 * @brief The number of elements of each tensor to test extra tensors.
 */
#define TEST_EXTRA_TENSORS_SIZE (64U)

/**
 * @brief Prepare tensors config to test extra tensors.
 */
static void
_setup_extra_tensors_config (GstTensorsConfig *config)
{
  GstTensorInfo *_info;
  guint i;

  gst_tensors_config_init (config);
  config->info.num_tensors = TEST_EXTRA_TENSORS_NUM;
  config->rate_n = 0;
  config->rate_d = 1;

  for (i = 0; i < TEST_EXTRA_TENSORS_NUM; i++) {
    _info = gst_tensors_info_get_nth_info (&config->info, i);
    _info->type = _NNS_FLOAT32;
    gst_tensor_parse_dimension ("64", _info->dimension);
  }
}

/**
 * @brief Test for tensor_transform arithmetic (more tensors than NNS_TENSOR_MEMORY_MAX)
 */
TEST (testTensorTransform, arithmeticExtraTensors)
{
  const guint num_buffers = 2U;

  GstHarness *h;
  GstBuffer *in_buf, *out_buf;
  GstTensorsConfig config;
  GstMemory *mem;
  GstMapInfo map;
  guint i, j, b;
  gint refcount;
  gsize dsize;
  float *_data;

  h = gst_harness_new ("tensor_transform");

  g_object_set (h->element, "mode", GTT_ARITHMETIC, "option", "add:1", NULL);

  _setup_extra_tensors_config (&config);
  dsize = gst_tensors_info_get_size (&config.info, 0);

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));

  for (b = 0; b < num_buffers; b++) {
    /* set input buffer */
    in_buf = gst_buffer_new ();

    for (i = 0; i < TEST_EXTRA_TENSORS_NUM; i++) {
      mem = gst_allocator_alloc (NULL, dsize, NULL);
      ASSERT_TRUE (gst_memory_map (mem, &map, GST_MAP_WRITE));

      _data = (float *) map.data;
      for (j = 0; j < TEST_EXTRA_TENSORS_SIZE; j++)
        _data[j] = (float) (b * 10000 + i * 100 + j);

      gst_memory_unmap (mem, &map);
      ASSERT_TRUE (gst_tensor_buffer_append_memory (
          in_buf, mem, gst_tensors_info_get_nth_info (&config.info, i)));
    }

    /* keep the reference to check the ownership of the input buffer */
    gst_buffer_ref (in_buf);

    EXPECT_EQ (gst_harness_push (h, in_buf), GST_FLOW_OK);

    refcount = GST_MINI_OBJECT_REFCOUNT_VALUE (in_buf);
    EXPECT_EQ (refcount, 1);
    gst_buffer_unref (in_buf);

    /* get output buffer */
    out_buf = gst_harness_pull (h);

    ASSERT_TRUE (out_buf != NULL);
    ASSERT_EQ (gst_tensor_buffer_get_count (out_buf), TEST_EXTRA_TENSORS_NUM);

    for (i = 0; i < TEST_EXTRA_TENSORS_NUM; i++) {
      mem = gst_tensor_buffer_get_nth_memory (out_buf, i);
      ASSERT_TRUE (mem != NULL);
      ASSERT_TRUE (gst_memory_map (mem, &map, GST_MAP_READ));
      ASSERT_EQ (map.size, dsize);

      _data = (float *) map.data;
      for (j = 0; j < TEST_EXTRA_TENSORS_SIZE; j++)
        EXPECT_FLOAT_EQ (_data[j], (float) (b * 10000 + i * 100 + j + 1));

      gst_memory_unmap (mem, &map);
      gst_memory_unref (mem);
    }

    gst_buffer_unref (out_buf);
  }

  EXPECT_EQ (gst_harness_buffers_received (h), num_buffers);

  gst_tensors_config_free (&config);
  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_transform arithmetic with 'apply' property (more tensors than NNS_TENSOR_MEMORY_MAX)
 */
TEST (testTensorTransform, arithmeticExtraTensorsApply)
{
  GstHarness *h;
  GstBuffer *in_buf, *out_buf;
  GstTensorsConfig config;
  GstMemory *mem;
  GstMapInfo map;
  guint i, j;
  gint refcount;
  gsize dsize;
  float *_data;

  h = gst_harness_new ("tensor_transform");

  g_object_set (h->element, "mode", GTT_ARITHMETIC, "option", "add:1", "apply",
      "0,16,17", NULL);

  _setup_extra_tensors_config (&config);
  dsize = gst_tensors_info_get_size (&config.info, 0);

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));

  /* set input buffer */
  in_buf = gst_buffer_new ();

  for (i = 0; i < TEST_EXTRA_TENSORS_NUM; i++) {
    mem = gst_allocator_alloc (NULL, dsize, NULL);
    ASSERT_TRUE (gst_memory_map (mem, &map, GST_MAP_WRITE));

    _data = (float *) map.data;
    for (j = 0; j < TEST_EXTRA_TENSORS_SIZE; j++)
      _data[j] = (float) (i * 100 + j);

    gst_memory_unmap (mem, &map);
    ASSERT_TRUE (gst_tensor_buffer_append_memory (
        in_buf, mem, gst_tensors_info_get_nth_info (&config.info, i)));
  }

  /* keep the reference to check the ownership of the input buffer */
  gst_buffer_ref (in_buf);

  EXPECT_EQ (gst_harness_push (h, in_buf), GST_FLOW_OK);

  refcount = GST_MINI_OBJECT_REFCOUNT_VALUE (in_buf);
  EXPECT_EQ (refcount, 1);
  gst_buffer_unref (in_buf);

  /* get output buffer */
  out_buf = gst_harness_pull (h);

  ASSERT_TRUE (out_buf != NULL);
  ASSERT_EQ (gst_tensor_buffer_get_count (out_buf), TEST_EXTRA_TENSORS_NUM);

  for (i = 0; i < TEST_EXTRA_TENSORS_NUM; i++) {
    /* the operator is applied to the tensor 0, 16 and 17 */
    float diff = (i == 0U || i >= 16U) ? 1.0f : 0.0f;

    mem = gst_tensor_buffer_get_nth_memory (out_buf, i);
    ASSERT_TRUE (mem != NULL);
    ASSERT_TRUE (gst_memory_map (mem, &map, GST_MAP_READ));
    ASSERT_EQ (map.size, dsize);

    _data = (float *) map.data;
    for (j = 0; j < TEST_EXTRA_TENSORS_SIZE; j++)
      EXPECT_FLOAT_EQ (_data[j], (float) (i * 100 + j) + diff);

    gst_memory_unmap (mem, &map);
    gst_memory_unref (mem);
  }

  gst_buffer_unref (out_buf);
  gst_tensors_config_free (&config);
  gst_harness_teardown (h);
}

/**
 * @brief Set the caps of uint8[4] and uint8[16] on the harness of tensor_transform
 */
static void
_set_apply_mixed_sizes_caps (GstHarness *h)
{
  GstTensorsConfig config;
  GstTensorInfo *_info;

  gst_tensors_config_init (&config);
  config.info.num_tensors = 2U;
  config.rate_n = 0;
  config.rate_d = 1;

  _info = gst_tensors_info_get_nth_info (&config.info, 0);
  _info->type = _NNS_UINT8;
  gst_tensor_parse_dimension ("4", _info->dimension);

  _info = gst_tensors_info_get_nth_info (&config.info, 1);
  _info->type = _NNS_UINT8;
  gst_tensor_parse_dimension ("16", _info->dimension);

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));
  gst_tensors_config_free (&config);
}

/**
 * @brief Push uint8[4] and uint8[16] to tensor_transform which applies
 *        'typecast:float32,add:1' to the tensor 0 only, and check the output.
 * @param seed the first value of the input tensors
 */
static void
_push_apply_mixed_sizes (GstHarness *h, guint8 seed)
{
  const gsize in_size[] = { 4U, 16U };
  const gsize out_size[] = { 16U, 16U };
  const gchar *out_dim[] = { "4", "16" };
  const tensor_type out_type[] = { _NNS_FLOAT32, _NNS_UINT8 };
  GstBuffer *in_buf, *out_buf;
  GstMemory *in_mem[2];
  GstMemory *mem;
  GstMapInfo map;
  GstTensorsConfig out_config;
  GstTensorInfo *_info;
  tensor_dim dim;
  guint i, j;

  in_buf = gst_buffer_new ();
  for (i = 0; i < 2U; i++) {
    mem = gst_allocator_alloc (NULL, in_size[i], NULL);
    if (!gst_memory_map (mem, &map, GST_MAP_WRITE)) {
      gst_memory_unref (mem);
      gst_buffer_unref (in_buf);
      FAIL () << "Cannot map the input memory";
    }
    for (j = 0; j < in_size[i]; j++)
      map.data[j] = (guint8) (seed + i * 100 + j);
    gst_memory_unmap (mem, &map);

    in_mem[i] = mem;
    gst_buffer_append_memory (in_buf, mem);
  }

  /* keep the input to check which memory the output carries */
  gst_buffer_ref (in_buf);
  EXPECT_EQ (gst_harness_push (h, in_buf), GST_FLOW_OK);

  out_buf = gst_harness_try_pull (h);
  EXPECT_TRUE (out_buf != NULL);

  if (out_buf != NULL) {
    EXPECT_TRUE (_get_harness_sink_config (h, &out_config));
    EXPECT_FALSE (gst_tensors_config_is_flexible (&out_config));
    EXPECT_EQ (out_config.info.num_tensors, 2U);
    EXPECT_EQ (gst_buffer_n_memory (out_buf), 2U);

    for (i = 0; i < 2U && i < gst_buffer_n_memory (out_buf); i++) {
      _info = gst_tensors_info_get_nth_info (&out_config.info, i);
      gst_tensor_parse_dimension (out_dim[i], dim);
      EXPECT_EQ (_info->type, out_type[i]);
      EXPECT_TRUE (gst_tensor_dimension_is_equal (_info->dimension, dim));
      EXPECT_EQ (gst_tensor_info_get_size (_info), out_size[i]);

      mem = gst_buffer_peek_memory (out_buf, i);
      /* the excluded tensor is passed through with the input memory */
      if (i == 1U)
        EXPECT_EQ (mem, in_mem[i]);
      else
        EXPECT_NE (mem, in_mem[i]);

      if (!gst_memory_map (mem, &map, GST_MAP_READ)) {
        ADD_FAILURE () << "Cannot map the output memory " << i;
        continue;
      }
      EXPECT_EQ (map.size, out_size[i]);
      if (map.size == out_size[i]) {
        for (j = 0; j < in_size[i]; j++) {
          if (i == 0U)
            EXPECT_FLOAT_EQ (((float *) map.data)[j], (float) (seed + j) + 1.0f);
          else
            EXPECT_EQ (map.data[j], (guint8) (seed + 100 + j));
        }
      }
      gst_memory_unmap (mem, &map);
    }

    gst_tensors_config_free (&out_config);
    gst_buffer_unref (out_buf);
  }

  EXPECT_EQ (GST_MINI_OBJECT_REFCOUNT_VALUE (in_buf), 1);
  gst_buffer_unref (in_buf);
}

/**
 * @brief Test for tensor_transform arithmetic with 'apply' on tensors of
 *        different sizes and a static output. The excluded tensor keeps its
 *        input type and size in the caps and shares the input memory.
 */
TEST (testTensorTransform, arithmeticApplyMixedSizes)
{
  GstHarness *h;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);

  g_object_set (h->element, "mode", GTT_ARITHMETIC, "option",
      "typecast:float32,add:1", "apply", "0", NULL);
  _set_apply_mixed_sizes_caps (h);

  _push_apply_mixed_sizes (h, 0);
  _push_apply_mixed_sizes (h, 7);
  EXPECT_EQ (gst_harness_buffers_received (h), 2U);

  gst_harness_teardown (h);
}

/**
 * @brief Test that 'apply' with a trailing comma is refused, before and while
 *        streaming tensors of different sizes, and the previous 'apply' stays
 *        in effect without a renegotiation (negative)
 */
TEST (testTensorTransform, arithmeticApplyMixedSizesTrailingComma_n)
{
  GstHarness *h;
  GstPad *srcpad;
  gchar *str;

  h = gst_harness_new ("tensor_transform");
  ASSERT_TRUE (NULL != h);
  srcpad = GST_BASE_TRANSFORM_SRC_PAD (h->element);

  g_object_set (h->element, "mode", GTT_ARITHMETIC, "option",
      "typecast:float32,add:1", "apply", "0", NULL);

  g_object_set (h->element, "apply", "1,", NULL);
  g_object_get (h->element, "apply", &str, NULL);
  EXPECT_STREQ (str, "0");
  g_free (str);

  _set_apply_mixed_sizes_caps (h);
  _push_apply_mixed_sizes (h, 0);

  g_object_set (h->element, "apply", "1,", NULL);
  g_object_get (h->element, "apply", &str, NULL);
  EXPECT_STREQ (str, "0");
  g_free (str);

  /* a refused value does not ask for a renegotiation */
  EXPECT_FALSE (gst_pad_needs_reconfigure (srcpad));

  _push_apply_mixed_sizes (h, 7);
  EXPECT_EQ (gst_harness_buffers_received (h), 2U);

  /* control: a change of 'apply' does */
  g_object_set (h->element, "apply", "1", NULL);
  EXPECT_TRUE (gst_pad_needs_reconfigure (srcpad));

  gst_harness_teardown (h);
}

/**
 * @brief Test that a refused 'apply' value does not make tensor_transform apply the operator to every tensor (negative)
 */
TEST (testTensorTransform, arithmeticApplyRefused_n)
{
  GstHarness *h;
  GstBuffer *in_buf, *out_buf;
  GstTensorsConfig config;
  GstMemory *mem;
  GstMapInfo map;
  guint i, j;
  gsize dsize;
  float *_data;

  h = gst_harness_new ("tensor_transform");

  g_object_set (h->element, "mode", GTT_ARITHMETIC, "option", "add:1", "apply", "0", NULL);

  /* the list used to be emptied, which selects every tensor */
  g_object_set (h->element, "apply", "invalid", NULL);
  g_object_set (h->element, "apply", "0,1x", NULL);

  _setup_extra_tensors_config (&config);
  dsize = gst_tensors_info_get_size (&config.info, 0);

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));

  in_buf = gst_buffer_new ();

  for (i = 0; i < TEST_EXTRA_TENSORS_NUM; i++) {
    mem = gst_allocator_alloc (NULL, dsize, NULL);
    ASSERT_TRUE (gst_memory_map (mem, &map, GST_MAP_WRITE));

    _data = (float *) map.data;
    for (j = 0; j < TEST_EXTRA_TENSORS_SIZE; j++)
      _data[j] = (float) (i * 100 + j);

    gst_memory_unmap (mem, &map);
    ASSERT_TRUE (gst_tensor_buffer_append_memory (
        in_buf, mem, gst_tensors_info_get_nth_info (&config.info, i)));
  }

  EXPECT_EQ (gst_harness_push (h, in_buf), GST_FLOW_OK);

  out_buf = gst_harness_pull (h);

  ASSERT_TRUE (out_buf != NULL);
  ASSERT_EQ (gst_tensor_buffer_get_count (out_buf), TEST_EXTRA_TENSORS_NUM);

  for (i = 0; i < TEST_EXTRA_TENSORS_NUM; i++) {
    /* the operator is still applied to the tensor 0 only */
    float diff = (i == 0U) ? 1.0f : 0.0f;

    mem = gst_tensor_buffer_get_nth_memory (out_buf, i);
    ASSERT_TRUE (mem != NULL);
    ASSERT_TRUE (gst_memory_map (mem, &map, GST_MAP_READ));
    ASSERT_EQ (map.size, dsize);

    _data = (float *) map.data;
    for (j = 0; j < TEST_EXTRA_TENSORS_SIZE; j++)
      EXPECT_FLOAT_EQ (_data[j], (float) (i * 100 + j) + diff);

    gst_memory_unmap (mem, &map);
    gst_memory_unref (mem);
  }

  gst_buffer_unref (out_buf);
  gst_tensors_config_free (&config);
  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_transform arithmetic with 'apply' property which selects no tensor
 */
TEST (testTensorTransform, arithmeticExtraTensorsApplyNone)
{
  GstHarness *h;
  GstBuffer *in_buf, *out_buf;
  GstTensorsConfig config;
  GstMemory *mem;
  GstMapInfo map;
  guint i, j;
  gint refcount;
  gsize dsize;
  float *_data;

  h = gst_harness_new ("tensor_transform");

  g_object_set (h->element, "mode", GTT_ARITHMETIC, "option", "add:1", NULL);

  /* no tensor of the stream is selected */
  g_object_set (h->element, "apply", "99", NULL);

  _setup_extra_tensors_config (&config);
  dsize = gst_tensors_info_get_size (&config.info, 0);

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));

  /* set input buffer */
  in_buf = gst_buffer_new ();

  for (i = 0; i < TEST_EXTRA_TENSORS_NUM; i++) {
    mem = gst_allocator_alloc (NULL, dsize, NULL);
    ASSERT_TRUE (gst_memory_map (mem, &map, GST_MAP_WRITE));

    _data = (float *) map.data;
    for (j = 0; j < TEST_EXTRA_TENSORS_SIZE; j++)
      _data[j] = (float) (i * 100 + j);

    gst_memory_unmap (mem, &map);
    ASSERT_TRUE (gst_tensor_buffer_append_memory (
        in_buf, mem, gst_tensors_info_get_nth_info (&config.info, i)));
  }

  /* keep the reference to check the ownership of the input buffer */
  gst_buffer_ref (in_buf);

  EXPECT_EQ (gst_harness_push (h, in_buf), GST_FLOW_OK);

  refcount = GST_MINI_OBJECT_REFCOUNT_VALUE (in_buf);
  EXPECT_EQ (refcount, 1);
  gst_buffer_unref (in_buf);

  /* get output buffer, every tensor is passed through */
  out_buf = gst_harness_pull (h);

  ASSERT_TRUE (out_buf != NULL);
  ASSERT_EQ (gst_tensor_buffer_get_count (out_buf), TEST_EXTRA_TENSORS_NUM);

  for (i = 0; i < TEST_EXTRA_TENSORS_NUM; i++) {
    mem = gst_tensor_buffer_get_nth_memory (out_buf, i);
    ASSERT_TRUE (mem != NULL);
    ASSERT_TRUE (gst_memory_map (mem, &map, GST_MAP_READ));
    ASSERT_EQ (map.size, dsize);

    _data = (float *) map.data;
    for (j = 0; j < TEST_EXTRA_TENSORS_SIZE; j++)
      EXPECT_FLOAT_EQ (_data[j], (float) (i * 100 + j));

    gst_memory_unmap (mem, &map);
    gst_memory_unref (mem);
  }

  gst_buffer_unref (out_buf);
  gst_tensors_config_free (&config);
  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_transform with insufficient buffer size (more tensors than NNS_TENSOR_MEMORY_MAX)
 */
TEST (testTensorTransform, arithmeticExtraTensorsInvalidSize_n)
{
  GstHarness *h;
  GstBuffer *in_buf;
  GstTensorsConfig config;
  gint refcount;
  gsize dsize;

  h = gst_harness_new ("tensor_transform");

  g_object_set (h->element, "mode", GTT_ARITHMETIC, "option", "add:1", NULL);

  _setup_extra_tensors_config (&config);
  dsize = gst_tensors_info_get_size (&config.info, 0);

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));

  /* the buffer has the data of a single tensor */
  in_buf = gst_harness_create_buffer (h, dsize);
  gst_buffer_ref (in_buf);

  EXPECT_NE (gst_harness_push (h, in_buf), GST_FLOW_OK);

  refcount = GST_MINI_OBJECT_REFCOUNT_VALUE (in_buf);
  EXPECT_EQ (refcount, 1);
  gst_buffer_unref (in_buf);

  EXPECT_EQ (gst_harness_buffers_received (h), 0U);

  gst_tensors_config_free (&config);
  gst_harness_teardown (h);
}

/**
 * @brief Test data for tensor_aggregator (2 frames with dimension 3:4:2:2 or 3:2:2:2:2)
 */
const gint aggr_test_frames[2][48]
    = { { 1101, 1102, 1103, 1104, 1105, 1106, 1107, 1108, 1109, 1110, 1111, 1112,
            1113, 1114, 1115, 1116, 1117, 1118, 1119, 1120, 1121, 1122, 1123, 1124,
            1201, 1202, 1203, 1204, 1205, 1206, 1207, 1208, 1209, 1210, 1211, 1212,
            1213, 1214, 1215, 1216, 1217, 1218, 1219, 1220, 1221, 1222, 1223, 1224 },
        { 2101, 2102, 2103, 2104, 2105, 2106, 2107, 2108, 2109, 2110, 2111, 2112, 2113,
            2114, 2115, 2116, 2117, 2118, 2119, 2120, 2121, 2122, 2123, 2124, 2201,
            2202, 2203, 2204, 2205, 2206, 2207, 2208, 2209, 2210, 2211, 2212, 2213,
            2214, 2215, 2216, 2217, 2218, 2219, 2220, 2221, 2222, 2223, 2224 } };

/**
 * @brief Test for tensor aggregator properties
 */
TEST (testTensorAggregator, properties)
{
  GstHarness *h;
  guint fr_val, res_fr_val;
  gboolean concat, res_concat;
  gboolean silent, res_silent;

  h = gst_harness_new ("tensor_aggregator");

  /* default frames-in is 1 */
  g_object_get (h->element, "frames-in", &fr_val, NULL);
  EXPECT_EQ (fr_val, 1U);

  fr_val = 2;
  g_object_set (h->element, "frames-in", fr_val, NULL);
  g_object_get (h->element, "frames-in", &res_fr_val, NULL);
  EXPECT_EQ (res_fr_val, fr_val);

  /* default frames-out is 1 */
  g_object_get (h->element, "frames-out", &fr_val, NULL);
  EXPECT_EQ (fr_val, 1U);

  fr_val = 2;
  g_object_set (h->element, "frames-out", fr_val, NULL);
  g_object_get (h->element, "frames-out", &res_fr_val, NULL);
  EXPECT_EQ (res_fr_val, fr_val);

  /* default frames-flush is 0 */
  g_object_get (h->element, "frames-flush", &fr_val, NULL);
  EXPECT_EQ (fr_val, 0U);

  fr_val = 2;
  g_object_set (h->element, "frames-flush", fr_val, NULL);
  g_object_get (h->element, "frames-flush", &res_fr_val, NULL);
  EXPECT_EQ (res_fr_val, fr_val);

  /* default frames-dim is (NNS_TENSOR_RANK_LIMIT - 1) */
  g_object_get (h->element, "frames-dim", &fr_val, NULL);
  EXPECT_EQ (fr_val, (guint) (NNS_TENSOR_RANK_LIMIT - 1));

  fr_val = 1;
  g_object_set (h->element, "frames-dim", fr_val, NULL);
  g_object_get (h->element, "frames-dim", &res_fr_val, NULL);
  EXPECT_EQ (res_fr_val, fr_val);

  /* default concat is TRUE */
  g_object_get (h->element, "concat", &concat, NULL);
  EXPECT_EQ (concat, TRUE);

  g_object_set (h->element, "concat", !concat, NULL);
  g_object_get (h->element, "concat", &res_concat, NULL);
  EXPECT_EQ (res_concat, !concat);

  /* default silent is TRUE */
  g_object_get (h->element, "silent", &silent, NULL);
  EXPECT_EQ (silent, TRUE);

  g_object_set (h->element, "silent", !silent, NULL);
  g_object_get (h->element, "silent", &res_silent, NULL);
  EXPECT_EQ (res_silent, !silent);

  gst_harness_teardown (h);
}

/**
 * @brief Internal function for tensor-aggregator test, push buffer to harness pad.
 */
static void
_aggregator_test_push_buffer (GstHarness *h, const gint *data, const gsize data_size)
{
  GstBuffer *buf;
  GstMemory *mem;
  GstMapInfo map;

  buf = gst_harness_create_buffer (h, data_size);

  mem = gst_buffer_peek_memory (buf, 0);
  ASSERT_TRUE (gst_memory_map (mem, &map, GST_MAP_WRITE));
  memcpy (map.data, data, data_size);
  gst_memory_unmap (mem, &map);

  EXPECT_EQ (gst_harness_push (h, buf), GST_FLOW_OK);
}

/**
 * @brief Internal function for tensor-aggregator test, check output data.
 */
static void
_aggregator_test_check_output (GstHarness *h, const gint *expected, const gint length)
{
  GstBuffer *output;
  GstMemory *mem;
  GstMapInfo map;
  gint i;

  output = gst_harness_pull (h);
  mem = gst_buffer_peek_memory (output, 0);
  ASSERT_TRUE (gst_memory_map (mem, &map, GST_MAP_READ));
  ASSERT_TRUE (map.size == sizeof (gint) * length);

  for (i = 0; i < length; i++)
    EXPECT_EQ (((gint *) map.data)[i], expected[i]);

  gst_memory_unmap (mem, &map);
  gst_buffer_unref (output);
}

/**
 * @brief Test for tensor_aggregator (concatenate 2 frames with frames-dim 3, out-dimension 3:4:2:4)
 */
TEST (testTensorAggregator, aggregate1)
{
  GstHarness *h;
  GstTensorsConfig config;
  guint i;
  gsize data_in_size;

  h = gst_harness_new ("tensor_aggregator");

  g_object_set (h->element, "frames-out", 2, "frames-dim", 3, NULL);

  /* input tensor info */
  gst_tensors_config_init (&config);
  config.info.num_tensors = 1;
  config.info.info[0].type = _NNS_INT32;
  gst_tensor_parse_dimension ("3:4:2:2", config.info.info[0].dimension);
  config.rate_n = 0;
  config.rate_d = 1;

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));
  data_in_size = gst_tensors_info_get_size (&config.info, 0);

  /* push buffers */
  for (i = 0; i < 2; i++) {
    _aggregator_test_push_buffer (h, aggr_test_frames[i], data_in_size);
  }

  /* get output buffer */
  const gint expected[96] = { 1101, 1102, 1103, 1104, 1105, 1106, 1107, 1108,
    1109, 1110, 1111, 1112, 1113, 1114, 1115, 1116, 1117, 1118, 1119, 1120,
    1121, 1122, 1123, 1124, 1201, 1202, 1203, 1204, 1205, 1206, 1207, 1208,
    1209, 1210, 1211, 1212, 1213, 1214, 1215, 1216, 1217, 1218, 1219, 1220, 1221,
    1222, 1223, 1224, 2101, 2102, 2103, 2104, 2105, 2106, 2107, 2108, 2109, 2110,
    2111, 2112, 2113, 2114, 2115, 2116, 2117, 2118, 2119, 2120, 2121, 2122, 2123,
    2124, 2201, 2202, 2203, 2204, 2205, 2206, 2207, 2208, 2209, 2210, 2211, 2212,
    2213, 2214, 2215, 2216, 2217, 2218, 2219, 2220, 2221, 2222, 2223, 2224 };

  _aggregator_test_check_output (h, expected, 96);

  EXPECT_EQ (gst_harness_buffers_received (h), 1U);
  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_aggregator (concatenate 2 frames with frames-dim 2, out-dimension 3:4:4:2)
 */
TEST (testTensorAggregator, aggregate2)
{
  GstHarness *h;
  GstTensorsConfig config;
  guint i;
  gsize data_in_size;

  h = gst_harness_new ("tensor_aggregator");

  g_object_set (h->element, "frames-out", 2, "frames-dim", 2, NULL);

  /* input tensor info */
  gst_tensors_config_init (&config);
  config.info.num_tensors = 1;
  config.info.info[0].type = _NNS_INT32;
  gst_tensor_parse_dimension ("3:4:2:2", config.info.info[0].dimension);
  config.rate_n = 0;
  config.rate_d = 1;

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));
  data_in_size = gst_tensors_info_get_size (&config.info, 0);

  /* push buffers */
  for (i = 0; i < 2; i++) {
    _aggregator_test_push_buffer (h, aggr_test_frames[i], data_in_size);
  }

  /* get output buffer */
  const gint expected[96] = { 1101, 1102, 1103, 1104, 1105, 1106, 1107, 1108,
    1109, 1110, 1111, 1112, 1113, 1114, 1115, 1116, 1117, 1118, 1119, 1120,
    1121, 1122, 1123, 1124, 2101, 2102, 2103, 2104, 2105, 2106, 2107, 2108,
    2109, 2110, 2111, 2112, 2113, 2114, 2115, 2116, 2117, 2118, 2119, 2120, 2121,
    2122, 2123, 2124, 1201, 1202, 1203, 1204, 1205, 1206, 1207, 1208, 1209, 1210,
    1211, 1212, 1213, 1214, 1215, 1216, 1217, 1218, 1219, 1220, 1221, 1222, 1223,
    1224, 2201, 2202, 2203, 2204, 2205, 2206, 2207, 2208, 2209, 2210, 2211, 2212,
    2213, 2214, 2215, 2216, 2217, 2218, 2219, 2220, 2221, 2222, 2223, 2224 };

  _aggregator_test_check_output (h, expected, 96);

  EXPECT_EQ (gst_harness_buffers_received (h), 1U);
  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_aggregator (concatenate 2 frames with frames-dim 1, out-dimension 3:8:2:2)
 */
TEST (testTensorAggregator, aggregate3)
{
  GstHarness *h;
  GstTensorsConfig config;
  guint i;
  gsize data_in_size;

  h = gst_harness_new ("tensor_aggregator");

  g_object_set (h->element, "frames-out", 2, "frames-dim", 1, NULL);

  /* input tensor info */
  gst_tensors_config_init (&config);
  config.info.num_tensors = 1;
  config.info.info[0].type = _NNS_INT32;
  gst_tensor_parse_dimension ("3:4:2:2", config.info.info[0].dimension);
  config.rate_n = 0;
  config.rate_d = 1;

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));
  data_in_size = gst_tensors_info_get_size (&config.info, 0);

  /* push buffers */
  for (i = 0; i < 2; i++) {
    _aggregator_test_push_buffer (h, aggr_test_frames[i], data_in_size);
  }

  /* get output buffer */
  const gint expected[96] = { 1101, 1102, 1103, 1104, 1105, 1106, 1107, 1108,
    1109, 1110, 1111, 1112, 2101, 2102, 2103, 2104, 2105, 2106, 2107, 2108,
    2109, 2110, 2111, 2112, 1113, 1114, 1115, 1116, 1117, 1118, 1119, 1120,
    1121, 1122, 1123, 1124, 2113, 2114, 2115, 2116, 2117, 2118, 2119, 2120, 2121,
    2122, 2123, 2124, 1201, 1202, 1203, 1204, 1205, 1206, 1207, 1208, 1209, 1210,
    1211, 1212, 2201, 2202, 2203, 2204, 2205, 2206, 2207, 2208, 2209, 2210, 2211,
    2212, 1213, 1214, 1215, 1216, 1217, 1218, 1219, 1220, 1221, 1222, 1223, 1224,
    2213, 2214, 2215, 2216, 2217, 2218, 2219, 2220, 2221, 2222, 2223, 2224 };

  _aggregator_test_check_output (h, expected, 96);

  EXPECT_EQ (gst_harness_buffers_received (h), 1U);
  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_aggregator (concatenate 2 frames with frames-dim 0, out-dimension 6:4:2:2)
 */
TEST (testTensorAggregator, aggregate4)
{
  GstHarness *h;
  GstTensorsConfig config;
  guint i;
  gsize data_in_size;

  h = gst_harness_new ("tensor_aggregator");

  g_object_set (h->element, "frames-out", 2, "frames-dim", 0, NULL);

  /* input tensor info */
  gst_tensors_config_init (&config);
  config.info.num_tensors = 1;
  config.info.info[0].type = _NNS_INT32;
  gst_tensor_parse_dimension ("3:4:2:2", config.info.info[0].dimension);
  config.rate_n = 0;
  config.rate_d = 1;

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));
  data_in_size = gst_tensors_info_get_size (&config.info, 0);

  /* push buffers */
  for (i = 0; i < 2; i++) {
    _aggregator_test_push_buffer (h, aggr_test_frames[i], data_in_size);
  }

  /* get output buffer */
  const gint expected[96] = { 1101, 1102, 1103, 2101, 2102, 2103, 1104, 1105,
    1106, 2104, 2105, 2106, 1107, 1108, 1109, 2107, 2108, 2109, 1110, 1111,
    1112, 2110, 2111, 2112, 1113, 1114, 1115, 2113, 2114, 2115, 1116, 1117,
    1118, 2116, 2117, 2118, 1119, 1120, 1121, 2119, 2120, 2121, 1122, 1123, 1124,
    2122, 2123, 2124, 1201, 1202, 1203, 2201, 2202, 2203, 1204, 1205, 1206, 2204,
    2205, 2206, 1207, 1208, 1209, 2207, 2208, 2209, 1210, 1211, 1212, 2210, 2211,
    2212, 1213, 1214, 1215, 2213, 2214, 2215, 1216, 1217, 1218, 2216, 2217, 2218,
    1219, 1220, 1221, 2219, 2220, 2221, 1222, 1223, 1224, 2222, 2223, 2224 };

  _aggregator_test_check_output (h, expected, 96);

  EXPECT_EQ (gst_harness_buffers_received (h), 1U);
  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_aggregator (no-concat, same in-out frames)
 */
TEST (testTensorAggregator, aggregate5)
{
  GstHarness *h;
  GstTensorsConfig config;
  guint i;
  gsize data_size;

  h = gst_harness_new ("tensor_aggregator");

  g_object_set (h->element, "concat", (gboolean) FALSE, NULL);

  /* in/out tensor info */
  gst_tensors_config_init (&config);
  config.info.num_tensors = 1;
  config.info.info[0].type = _NNS_INT32;
  gst_tensor_parse_dimension ("3:4:2:2", config.info.info[0].dimension);
  config.rate_n = 0;
  config.rate_d = 1;

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));
  data_size = gst_tensors_info_get_size (&config.info, 0);

  /* push buffers */
  for (i = 0; i < 2; i++) {
    _aggregator_test_push_buffer (h, aggr_test_frames[i], data_size);
    _aggregator_test_check_output (h, aggr_test_frames[i], 48);
  }

  EXPECT_EQ (gst_harness_buffers_received (h), 2U);
  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_aggregator (concatenate 2 frames with frames-dim 4, out-dimension 3:2:2:2:4)
 */
TEST (testTensorAggregator, aggregate6)
{
  GstHarness *h;
  GstTensorsConfig config;
  guint i;
  gsize data_in_size;

  h = gst_harness_new ("tensor_aggregator");

  g_object_set (h->element, "frames-out", 2, "frames-dim", 4, NULL);

  /* input tensor info */
  gst_tensors_config_init (&config);
  config.info.num_tensors = 1;
  config.info.info[0].type = _NNS_INT32;
  gst_tensor_parse_dimension ("3:2:2:2:2", config.info.info[0].dimension);
  config.rate_n = 0;
  config.rate_d = 1;

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));
  data_in_size = gst_tensors_info_get_size (&config.info, 0);

  /* push buffers */
  for (i = 0; i < 2; i++) {
    _aggregator_test_push_buffer (h, aggr_test_frames[i], data_in_size);
  }

  /* get output buffer */
  const gint expected[96] = { 1101, 1102, 1103, 1104, 1105, 1106, 1107, 1108,
    1109, 1110, 1111, 1112, 1113, 1114, 1115, 1116, 1117, 1118, 1119, 1120,
    1121, 1122, 1123, 1124, 1201, 1202, 1203, 1204, 1205, 1206, 1207, 1208,
    1209, 1210, 1211, 1212, 1213, 1214, 1215, 1216, 1217, 1218, 1219, 1220, 1221,
    1222, 1223, 1224, 2101, 2102, 2103, 2104, 2105, 2106, 2107, 2108, 2109, 2110,
    2111, 2112, 2113, 2114, 2115, 2116, 2117, 2118, 2119, 2120, 2121, 2122, 2123,
    2124, 2201, 2202, 2203, 2204, 2205, 2206, 2207, 2208, 2209, 2210, 2211, 2212,
    2213, 2214, 2215, 2216, 2217, 2218, 2219, 2220, 2221, 2222, 2223, 2224 };

  _aggregator_test_check_output (h, expected, 96);

  EXPECT_EQ (gst_harness_buffers_received (h), 1U);
  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_aggregator (concatenate 2 frames with frames-dim 3, out-dimension 3:2:2:4:2)
 */
TEST (testTensorAggregator, aggregate7)
{
  GstHarness *h;
  GstTensorsConfig config;
  guint i;
  gsize data_in_size;

  h = gst_harness_new ("tensor_aggregator");

  g_object_set (h->element, "frames-out", 2, "frames-dim", 3, NULL);

  /* input tensor info */
  gst_tensors_config_init (&config);
  config.info.num_tensors = 1;
  config.info.info[0].type = _NNS_INT32;
  gst_tensor_parse_dimension ("3:2:2:2:2", config.info.info[0].dimension);
  config.rate_n = 0;
  config.rate_d = 1;

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));
  data_in_size = gst_tensors_info_get_size (&config.info, 0);

  /* push buffers */
  for (i = 0; i < 2; i++) {
    _aggregator_test_push_buffer (h, aggr_test_frames[i], data_in_size);
  }

  /* get output buffer */
  const gint expected[96] = { 1101, 1102, 1103, 1104, 1105, 1106, 1107, 1108,
    1109, 1110, 1111, 1112, 1113, 1114, 1115, 1116, 1117, 1118, 1119, 1120,
    1121, 1122, 1123, 1124, 2101, 2102, 2103, 2104, 2105, 2106, 2107, 2108,
    2109, 2110, 2111, 2112, 2113, 2114, 2115, 2116, 2117, 2118, 2119, 2120, 2121,
    2122, 2123, 2124, 1201, 1202, 1203, 1204, 1205, 1206, 1207, 1208, 1209, 1210,
    1211, 1212, 1213, 1214, 1215, 1216, 1217, 1218, 1219, 1220, 1221, 1222, 1223,
    1224, 2201, 2202, 2203, 2204, 2205, 2206, 2207, 2208, 2209, 2210, 2211, 2212,
    2213, 2214, 2215, 2216, 2217, 2218, 2219, 2220, 2221, 2222, 2223, 2224 };

  _aggregator_test_check_output (h, expected, 96);

  EXPECT_EQ (gst_harness_buffers_received (h), 1U);
  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_aggregator (concatenate 2 frames with frames-dim 2, out-dimension 3:2:4:2:2)
 */
TEST (testTensorAggregator, aggregate8)
{
  GstHarness *h;
  GstTensorsConfig config;
  guint i;
  gsize data_in_size;

  h = gst_harness_new ("tensor_aggregator");

  g_object_set (h->element, "frames-out", 2, "frames-dim", 2, NULL);

  /* input tensor info */
  gst_tensors_config_init (&config);
  config.info.num_tensors = 1;
  config.info.info[0].type = _NNS_INT32;
  gst_tensor_parse_dimension ("3:2:2:2:2", config.info.info[0].dimension);
  config.rate_n = 0;
  config.rate_d = 1;

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));
  data_in_size = gst_tensors_info_get_size (&config.info, 0);

  /* push buffers */
  for (i = 0; i < 2; i++) {
    _aggregator_test_push_buffer (h, aggr_test_frames[i], data_in_size);
  }

  /* get output buffer */
  const gint expected[96] = { 1101, 1102, 1103, 1104, 1105, 1106, 1107, 1108,
    1109, 1110, 1111, 1112, 2101, 2102, 2103, 2104, 2105, 2106, 2107, 2108,
    2109, 2110, 2111, 2112, 1113, 1114, 1115, 1116, 1117, 1118, 1119, 1120,
    1121, 1122, 1123, 1124, 2113, 2114, 2115, 2116, 2117, 2118, 2119, 2120, 2121,
    2122, 2123, 2124, 1201, 1202, 1203, 1204, 1205, 1206, 1207, 1208, 1209, 1210,
    1211, 1212, 2201, 2202, 2203, 2204, 2205, 2206, 2207, 2208, 2209, 2210, 2211,
    2212, 1213, 1214, 1215, 1216, 1217, 1218, 1219, 1220, 1221, 1222, 1223, 1224,
    2213, 2214, 2215, 2216, 2217, 2218, 2219, 2220, 2221, 2222, 2223, 2224 };

  _aggregator_test_check_output (h, expected, 96);

  EXPECT_EQ (gst_harness_buffers_received (h), 1U);
  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_aggregator (concatenate 2 frames with frames-dim 1, out-dimension 3:4:2:2:2)
 */
TEST (testTensorAggregator, aggregate9)
{
  GstHarness *h;
  GstTensorsConfig config;
  guint i;
  gsize data_in_size;

  h = gst_harness_new ("tensor_aggregator");

  g_object_set (h->element, "frames-out", 2, "frames-dim", 1, NULL);

  /* input tensor info */
  gst_tensors_config_init (&config);
  config.info.num_tensors = 1;
  config.info.info[0].type = _NNS_INT32;
  gst_tensor_parse_dimension ("3:2:2:2:2", config.info.info[0].dimension);
  config.rate_n = 0;
  config.rate_d = 1;

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));
  data_in_size = gst_tensors_info_get_size (&config.info, 0);

  /* push buffers */
  for (i = 0; i < 2; i++) {
    _aggregator_test_push_buffer (h, aggr_test_frames[i], data_in_size);
  }

  /* get output buffer */
  const gint expected[96] = { 1101, 1102, 1103, 1104, 1105, 1106, 2101, 2102,
    2103, 2104, 2105, 2106, 1107, 1108, 1109, 1110, 1111, 1112, 2107, 2108,
    2109, 2110, 2111, 2112, 1113, 1114, 1115, 1116, 1117, 1118, 2113, 2114,
    2115, 2116, 2117, 2118, 1119, 1120, 1121, 1122, 1123, 1124, 2119, 2120, 2121,
    2122, 2123, 2124, 1201, 1202, 1203, 1204, 1205, 1206, 2201, 2202, 2203, 2204,
    2205, 2206, 1207, 1208, 1209, 1210, 1211, 1212, 2207, 2208, 2209, 2210, 2211,
    2212, 1213, 1214, 1215, 1216, 1217, 1218, 2213, 2214, 2215, 2216, 2217, 2218,
    1219, 1220, 1221, 1222, 1223, 1224, 2219, 2220, 2221, 2222, 2223, 2224 };

  _aggregator_test_check_output (h, expected, 96);

  EXPECT_EQ (gst_harness_buffers_received (h), 1U);
  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_aggregator (concatenate 2 frames with frames-dim 0, out-dimension 6:2:2:2:2)
 */
TEST (testTensorAggregator, aggregate10)
{
  GstHarness *h;
  GstTensorsConfig config;
  guint i;
  gsize data_in_size;

  h = gst_harness_new ("tensor_aggregator");

  g_object_set (h->element, "frames-out", 2, "frames-dim", 0, NULL);

  /* input tensor info */
  gst_tensors_config_init (&config);
  config.info.num_tensors = 1;
  config.info.info[0].type = _NNS_INT32;
  gst_tensor_parse_dimension ("3:2:2:2:2", config.info.info[0].dimension);
  config.rate_n = 0;
  config.rate_d = 1;

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));
  data_in_size = gst_tensors_info_get_size (&config.info, 0);

  /* push buffers */
  for (i = 0; i < 2; i++) {
    _aggregator_test_push_buffer (h, aggr_test_frames[i], data_in_size);
  }

  /* get output buffer */
  const gint expected[96] = { 1101, 1102, 1103, 2101, 2102, 2103, 1104, 1105,
    1106, 2104, 2105, 2106, 1107, 1108, 1109, 2107, 2108, 2109, 1110, 1111,
    1112, 2110, 2111, 2112, 1113, 1114, 1115, 2113, 2114, 2115, 1116, 1117,
    1118, 2116, 2117, 2118, 1119, 1120, 1121, 2119, 2120, 2121, 1122, 1123, 1124,
    2122, 2123, 2124, 1201, 1202, 1203, 2201, 2202, 2203, 1204, 1205, 1206, 2204,
    2205, 2206, 1207, 1208, 1209, 2207, 2208, 2209, 1210, 1211, 1212, 2210, 2211,
    2212, 1213, 1214, 1215, 2213, 2214, 2215, 1216, 1217, 1218, 2216, 2217, 2218,
    1219, 1220, 1221, 2219, 2220, 2221, 1222, 1223, 1224, 2222, 2223, 2224 };

  _aggregator_test_check_output (h, expected, 96);

  EXPECT_EQ (gst_harness_buffers_received (h), 1U);
  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_aggregator (flush old data in aggregator)
 */
TEST (testTensorAggregator, flushData)
{
  const gint test_data[10] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
  const gint frames_out = 6;
  GstHarness *h;
  GstTensorsConfig config;
  guint received;
  gsize data_size;

  h = gst_harness_new ("tensor_aggregator");

  g_object_set (h->element, "frames-in", 10, "frames-out", frames_out,
      "frames-flush", frames_out, "frames-dim", 0, NULL);

  /* set input tensor info and pad caps */
  gst_tensors_config_init (&config);
  config.info.num_tensors = 1;
  config.info.info[0].type = _NNS_INT32;
  gst_tensor_parse_dimension ("10", config.info.info[0].dimension);
  config.rate_n = 0;
  config.rate_d = 1;

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));
  data_size = gst_tensors_info_get_size (&config.info, 0);

  /* push 1st buffer (4 frames remained in aggregator) */
  _aggregator_test_push_buffer (h, test_data, data_size);
  received = _harness_wait_for_output_buffer (h, 1U);
  EXPECT_EQ (received, 1U);
  _aggregator_test_check_output (h, test_data, frames_out);

  /* flush data */
  gst_element_send_event (h->element, gst_event_new_flush_start ());
  gst_element_send_event (h->element, gst_event_new_flush_stop (TRUE));

  /* push buffer after flushing the data */
  _aggregator_test_push_buffer (h, test_data, data_size);
  received = _harness_wait_for_output_buffer (h, 2U);
  EXPECT_EQ (received, 2U);
  _aggregator_test_check_output (h, test_data, frames_out);

  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_aggregator (supposed multi clients using tensor-meta)
 */
TEST (testTensorAggregator, multiClients)
{
  GstHarness *h;
  GstBuffer *input1, *input2, *output;
  GstMetaQuery *meta;
  GstTensorsConfig config;
  GstMemory *mem;
  GstMapInfo map;
  guint i, received;
  gsize data_size;
  const gint data1[4] = { 1, 1, 1, 1 };
  const gint data2[4] = { 2, 2, 2, 2 };

  h = gst_harness_new ("tensor_aggregator");

  /* input 4 frames / output 5 frames */
  g_object_set (h->element, "frames-in", 4, "frames-out", 5, "frames-dim", 0, NULL);

  /* set input tensor info and pad caps */
  gst_tensors_config_init (&config);
  config.info.num_tensors = 1;
  config.info.info[0].type = _NNS_INT32;
  gst_tensor_parse_dimension ("4", config.info.info[0].dimension);
  config.rate_n = 0;
  config.rate_d = 1;

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));
  data_size = gst_tensors_info_get_size (&config.info, 0);

  /* create buffers */
  input1 = gst_harness_create_buffer (h, data_size);
  mem = gst_buffer_peek_memory (input1, 0);
  ASSERT_TRUE (gst_memory_map (mem, &map, GST_MAP_WRITE));
  memcpy (map.data, data1, data_size);
  gst_memory_unmap (mem, &map);
  meta = gst_buffer_add_meta_query (input1);
  meta->client_id = 0xBADC0FEEU;

  input2 = gst_harness_create_buffer (h, data_size);
  mem = gst_buffer_peek_memory (input2, 0);
  ASSERT_TRUE (gst_memory_map (mem, &map, GST_MAP_WRITE));
  memcpy (map.data, data2, data_size);
  gst_memory_unmap (mem, &map);
  meta = gst_buffer_add_meta_query (input2);
  meta->client_id = 0xBADF00DU;

  /* push buffers (1 > 2 > 1) */
  EXPECT_EQ (gst_harness_push (h, gst_buffer_copy_deep (input1)), GST_FLOW_OK);
  g_usleep (10000);
  EXPECT_EQ (gst_harness_push (h, gst_buffer_copy_deep (input2)), GST_FLOW_OK);
  g_usleep (10000);
  EXPECT_EQ (gst_harness_push (h, gst_buffer_copy_deep (input1)), GST_FLOW_OK);
  g_usleep (10000);

  /* total 12 frames (different client-id) are sent, 1 output buffer should be in harness pad. */
  received = _harness_wait_for_output_buffer (h, 1U);
  EXPECT_EQ (received, 1U);

  /* check 1st output buffer. */
  if (received == 1U) {
    output = gst_harness_pull (h);
    meta = gst_buffer_get_meta_query (output);
    EXPECT_TRUE (meta && (meta->client_id == 0xBADC0FEEU));

    mem = gst_buffer_peek_memory (output, 0);
    ASSERT_TRUE (gst_memory_map (mem, &map, GST_MAP_READ));
    ASSERT_TRUE (map.size == sizeof (gint) * 5);

    for (i = 0; i < 5; i++) {
      EXPECT_EQ (((gint *) map.data)[i], 1);
    }

    gst_memory_unmap (mem, &map);
    gst_buffer_unref (output);
  }

  /* push buffer (client2) again, now 2nd output buffer is in harness pad. */
  EXPECT_EQ (gst_harness_push (h, gst_buffer_copy_deep (input2)), GST_FLOW_OK);
  g_usleep (10000);

  received = _harness_wait_for_output_buffer (h, 2U);
  EXPECT_EQ (received, 2U);

  /* check 2nd output buffer. */
  if (received == 2U) {
    output = gst_harness_pull (h);
    meta = gst_buffer_get_meta_query (output);
    EXPECT_TRUE (meta && (meta->client_id == 0xBADF00DU));

    mem = gst_buffer_peek_memory (output, 0);
    ASSERT_TRUE (gst_memory_map (mem, &map, GST_MAP_READ));
    ASSERT_TRUE (map.size == sizeof (gint) * 5);

    for (i = 0; i < 5; i++) {
      EXPECT_EQ (((gint *) map.data)[i], 2);
    }

    gst_memory_unmap (mem, &map);
    gst_buffer_unref (output);
  }

  gst_buffer_unref (input1);
  gst_buffer_unref (input2);

  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_aggregator (a negative client-id in tensor-meta is aggregated like any other id)
 */
TEST (testTensorAggregator, negativeClientId)
{
  GstHarness *h;
  GstBuffer *input, *output;
  GstMetaQuery *meta;
  GstTensorsConfig config;
  GstMemory *mem;
  GstMapInfo map;
  guint i;
  gsize data_size;
  const gint data[4] = { 3, 3, 3, 3 };

  h = gst_harness_new ("tensor_aggregator");

  g_object_set (h->element, "frames-in", 4, "frames-out", 8, "frames-dim", 0, NULL);

  gst_tensors_config_init (&config);
  config.info.num_tensors = 1;
  config.info.info[0].type = _NNS_INT32;
  gst_tensor_parse_dimension ("4", config.info.info[0].dimension);
  config.rate_n = 0;
  config.rate_d = 1;

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));
  data_size = gst_tensors_info_get_size (&config.info, 0);

  input = gst_harness_create_buffer (h, data_size);
  mem = gst_buffer_peek_memory (input, 0);
  ASSERT_TRUE (gst_memory_map (mem, &map, GST_MAP_WRITE));
  memcpy (map.data, data, data_size);
  gst_memory_unmap (mem, &map);
  meta = gst_buffer_add_meta_query (input);
  meta->client_id = -1;

  EXPECT_EQ (gst_harness_push (h, gst_buffer_copy_deep (input)), GST_FLOW_OK);
  EXPECT_EQ (gst_harness_push (h, input), GST_FLOW_OK);

  ASSERT_EQ (_harness_wait_for_output_buffer (h, 1U), 1U);

  output = gst_harness_pull (h);
  meta = gst_buffer_get_meta_query (output);
  EXPECT_TRUE (meta && (meta->client_id == -1));

  mem = gst_buffer_peek_memory (output, 0);
  ASSERT_TRUE (gst_memory_map (mem, &map, GST_MAP_READ));
  ASSERT_TRUE (map.size == sizeof (gint) * 8);

  for (i = 0; i < 8; i++) {
    EXPECT_EQ (((gint *) map.data)[i], 3);
  }

  gst_memory_unmap (mem, &map);
  gst_buffer_unref (output);

  gst_harness_teardown (h);
}

/**
 * @brief Push a zero-filled buffer carrying the given client-id in tensor-meta.
 */
static GstFlowReturn
_harness_push_with_client_id (GstHarness *h, gsize size, gint64 client_id)
{
  GstBuffer *input;
  GstMetaQuery *meta;

  input = gst_harness_create_buffer (h, size);
  gst_buffer_memset (input, 0, 0, size);
  meta = gst_buffer_add_meta_query (input);
  meta->client_id = client_id;

  return gst_harness_push (h, input);
}

/**
 * @brief Test for tensor_aggregator (more client-ids than the adapter table keeps, each leaving a partial frame)
 */
TEST (testTensorAggregator, manyClientIds)
{
  GstHarness *h;
  GstTensorsConfig config;
  gint64 id;
  gsize data_size;
  const gint64 last_id = 2 * NNS_TENSOR_AGGREGATION_MAX;

  h = gst_harness_new ("tensor_aggregator");

  g_object_set (h->element, "frames-in", 4, "frames-out", 8, "frames-dim", 0, NULL);

  gst_tensors_config_init (&config);
  config.info.num_tensors = 1;
  config.info.info[0].type = _NNS_INT32;
  gst_tensor_parse_dimension ("4", config.info.info[0].dimension);
  config.rate_n = 0;
  config.rate_d = 1;

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));
  data_size = gst_tensors_info_get_size (&config.info, 0);

  for (id = 1; id <= last_id; id++)
    ASSERT_EQ (_harness_push_with_client_id (h, data_size, id), GST_FLOW_OK);

  /* No id has sent a whole output frame. */
  EXPECT_EQ (gst_harness_buffers_received (h), 0U);

  /* The latest id still has its partial frame, the second half completes it. */
  EXPECT_EQ (_harness_push_with_client_id (h, data_size, last_id), GST_FLOW_OK);
  EXPECT_EQ (_harness_wait_for_output_buffer (h, 1U), 1U);

  /* The first id lost its partial frame, this is its first half again. */
  EXPECT_EQ (_harness_push_with_client_id (h, data_size, 1), GST_FLOW_OK);
  EXPECT_EQ (gst_harness_buffers_received (h), 1U);

  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_converter (a negative client-id in tensor-meta is chunked like any other id)
 */
TEST (testTensorConverter, negativeClientId)
{
  GstHarness *h;
  GstBuffer *out_buf;
  GstMetaQuery *meta;
  const gsize frame_size = sizeof (gint) * 4;

  h = gst_harness_new ("tensor_converter");

  g_object_set (h->element, "input-dim", "4", "input-type", "int32",
      "frames-per-tensor", 2, NULL);

  gst_harness_set_src_caps (h, gst_caps_from_string ("application/octet-stream"));

  EXPECT_EQ (_harness_push_with_client_id (h, frame_size, -1), GST_FLOW_OK);
  EXPECT_EQ (gst_harness_buffers_received (h), 0U);
  EXPECT_EQ (_harness_push_with_client_id (h, frame_size, -1), GST_FLOW_OK);

  ASSERT_EQ (_harness_wait_for_output_buffer (h, 1U), 1U);

  out_buf = gst_harness_pull (h);
  EXPECT_EQ (gst_buffer_get_size (out_buf), frame_size * 2);
  meta = gst_buffer_get_meta_query (out_buf);
  EXPECT_TRUE (meta && (meta->client_id == -1));
  gst_buffer_unref (out_buf);

  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_converter (more client-ids than the adapter table keeps, each leaving a partial tensor)
 */
TEST (testTensorConverter, manyClientIds)
{
  GstHarness *h;
  gint64 id;
  const gsize frame_size = sizeof (gint) * 4;
  const gint64 last_id = 2 * NNS_TENSOR_AGGREGATION_MAX;

  h = gst_harness_new ("tensor_converter");

  g_object_set (h->element, "input-dim", "4", "input-type", "int32",
      "frames-per-tensor", 2, NULL);

  gst_harness_set_src_caps (h, gst_caps_from_string ("application/octet-stream"));

  for (id = 1; id <= last_id; id++)
    ASSERT_EQ (_harness_push_with_client_id (h, frame_size, id), GST_FLOW_OK);

  /* No id has sent a whole tensor. */
  EXPECT_EQ (gst_harness_buffers_received (h), 0U);

  /* The latest id still has its first frame, the second one completes the tensor. */
  EXPECT_EQ (_harness_push_with_client_id (h, frame_size, last_id), GST_FLOW_OK);
  EXPECT_EQ (_harness_wait_for_output_buffer (h, 1U), 1U);

  /* The first id lost its first frame, this one starts a new tensor. */
  EXPECT_EQ (_harness_push_with_client_id (h, frame_size, 1), GST_FLOW_OK);
  EXPECT_EQ (gst_harness_buffers_received (h), 1U);

  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_converter (bytes to multi tensors)
 */
TEST (testTensorConverter, bytesToMulti1)
{
  GstHarness *h;
  GstBuffer *in_buf, *out_buf;
  GstTensorsConfig config;
  GstCaps *caps;
  GstMemory *mem;
  GstMapInfo info;
  guint i;
  gsize data_size;

  h = gst_harness_new ("tensor_converter");

  g_object_set (h->element, "input-dim", "3:4:2:2,3:4:2:2", "input-type",
      "int32,int32", NULL);

  /* in/out caps and tensors info */
  caps = gst_caps_from_string ("application/octet-stream");
  gst_harness_set_src_caps (h, caps);

  gst_tensors_config_init (&config);
  config.rate_n = 0;
  config.rate_d = 1;
  config.info.num_tensors = 2;

  config.info.info[0].type = _NNS_INT32;
  gst_tensor_parse_dimension ("3:4:2:2", config.info.info[0].dimension);
  config.info.info[1].type = _NNS_INT32;
  gst_tensor_parse_dimension ("3:4:2:2", config.info.info[1].dimension);

  data_size = gst_tensors_info_get_size (&config.info, -1);

  /* push buffers */
  in_buf = gst_harness_create_buffer (h, data_size);

  mem = gst_buffer_peek_memory (in_buf, 0);
  ASSERT_TRUE (gst_memory_map (mem, &info, GST_MAP_WRITE));

  memcpy (info.data, aggr_test_frames, data_size);

  gst_memory_unmap (mem, &info);

  EXPECT_EQ (gst_harness_push (h, in_buf), GST_FLOW_OK);

  /* get output buffer */
  out_buf = gst_harness_pull (h);

  ASSERT_TRUE (out_buf != NULL);
  ASSERT_EQ (gst_buffer_n_memory (out_buf), 2U);
  ASSERT_EQ (gst_buffer_get_size (out_buf), data_size);

  /* 1st tensor */
  mem = gst_buffer_peek_memory (out_buf, 0);
  ASSERT_TRUE (gst_memory_map (mem, &info, GST_MAP_READ));
  for (i = 0; i < 48; i++)
    EXPECT_EQ (((gint *) info.data)[i], aggr_test_frames[0][i]);
  gst_memory_unmap (mem, &info);

  /* 2nd tensor */
  mem = gst_buffer_peek_memory (out_buf, 1);
  ASSERT_TRUE (gst_memory_map (mem, &info, GST_MAP_READ));
  for (i = 0; i < 48; i++)
    EXPECT_EQ (((gint *) info.data)[i], aggr_test_frames[1][i]);
  gst_memory_unmap (mem, &info);

  gst_buffer_unref (out_buf);

  EXPECT_EQ (gst_harness_buffers_received (h), 1U);
  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_converter (bytes to multi tensors)
 */
TEST (testTensorConverter, bytesToMulti2)
{
  GstHarness *h;
  GstBuffer *in_buf, *out_buf;
  GstTensorsConfig config;
  GstCaps *caps;
  GstMemory *mem;
  GstMapInfo info;
  guint i;
  gsize data_size;

  h = gst_harness_new ("tensor_converter");

  g_object_set (h->element, "input-dim", "3:4:2:1,3:4:2:1,3:4:2:1,3:4:2:1",
      "input-type", "int32,int32,int32,int32", NULL);

  /* in/out caps and tensors info */
  caps = gst_caps_from_string ("application/octet-stream");
  gst_harness_set_src_caps (h, caps);

  gst_tensors_config_init (&config);
  config.rate_n = 0;
  config.rate_d = 1;
  config.info.num_tensors = 4;

  config.info.info[0].type = _NNS_INT32;
  gst_tensor_parse_dimension ("3:4:2:1", config.info.info[0].dimension);
  config.info.info[1].type = _NNS_INT32;
  gst_tensor_parse_dimension ("3:4:2:1", config.info.info[1].dimension);
  config.info.info[2].type = _NNS_INT32;
  gst_tensor_parse_dimension ("3:4:2:1", config.info.info[2].dimension);
  config.info.info[3].type = _NNS_INT32;
  gst_tensor_parse_dimension ("3:4:2:1", config.info.info[3].dimension);

  data_size = gst_tensors_info_get_size (&config.info, -1);

  /* push buffers */
  in_buf = gst_harness_create_buffer (h, data_size);

  mem = gst_buffer_peek_memory (in_buf, 0);
  ASSERT_TRUE (gst_memory_map (mem, &info, GST_MAP_WRITE));

  memcpy (info.data, aggr_test_frames, data_size);

  gst_memory_unmap (mem, &info);

  EXPECT_EQ (gst_harness_push (h, in_buf), GST_FLOW_OK);

  /* get output buffer */
  out_buf = gst_harness_pull (h);

  ASSERT_TRUE (out_buf != NULL);
  ASSERT_EQ (gst_buffer_n_memory (out_buf), 4U);
  ASSERT_EQ (gst_buffer_get_size (out_buf), data_size);

  /* 1st tensor */
  mem = gst_buffer_peek_memory (out_buf, 0);
  ASSERT_TRUE (gst_memory_map (mem, &info, GST_MAP_READ));
  for (i = 0; i < 24; i++)
    EXPECT_EQ (((gint *) info.data)[i], aggr_test_frames[0][i]);
  gst_memory_unmap (mem, &info);

  /* 2nd tensor */
  mem = gst_buffer_peek_memory (out_buf, 1);
  ASSERT_TRUE (gst_memory_map (mem, &info, GST_MAP_READ));
  for (i = 24; i < 48; i++)
    EXPECT_EQ (((gint *) info.data)[i - 24], aggr_test_frames[0][i]);
  gst_memory_unmap (mem, &info);

  /* 3rd tensor */
  mem = gst_buffer_peek_memory (out_buf, 2);
  ASSERT_TRUE (gst_memory_map (mem, &info, GST_MAP_READ));
  for (i = 0; i < 24; i++)
    EXPECT_EQ (((gint *) info.data)[i], aggr_test_frames[1][i]);
  gst_memory_unmap (mem, &info);

  /* 4th tensor */
  mem = gst_buffer_peek_memory (out_buf, 3);
  ASSERT_TRUE (gst_memory_map (mem, &info, GST_MAP_READ));
  for (i = 24; i < 48; i++)
    EXPECT_EQ (((gint *) info.data)[i - 24], aggr_test_frames[1][i]);
  gst_memory_unmap (mem, &info);

  gst_buffer_unref (out_buf);

  EXPECT_EQ (gst_harness_buffers_received (h), 1U);
  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_converter (bytes to multi tensors)
 */
TEST (testTensorConverter, bytesToMultiInvalidDim01_n)
{
  GstHarness *h;
  GstBuffer *in_buf;
  GstTensorsConfig config;
  GstCaps *caps;
  gsize data_size;

  h = gst_harness_new ("tensor_converter");

  g_object_set (h->element, "input-dim", "2:2:2:2", "input-type", "int32,uint64", NULL);

  /* in/out caps and tensors info */
  caps = gst_caps_from_string ("application/octet-stream");
  gst_harness_set_src_caps (h, caps);

  gst_tensors_config_init (&config);
  config.rate_n = 0;
  config.rate_d = 1;
  config.info.num_tensors = 2;

  config.info.info[0].type = _NNS_INT32;
  gst_tensor_parse_dimension ("2:2:2:2", config.info.info[0].dimension);
  config.info.info[1].type = _NNS_UINT64;
  gst_tensor_parse_dimension ("2:2:2:2", config.info.info[1].dimension);

  data_size = gst_tensors_info_get_size (&config.info, -1);

  /* push buffers */
  in_buf = gst_harness_create_buffer (h, data_size);
  EXPECT_EQ (GST_FLOW_NOT_NEGOTIATED, gst_harness_push (h, in_buf));

  EXPECT_EQ (gst_harness_buffers_received (h), 0U);
  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_converter (bytes to multi tensors)
 */
TEST (testTensorConverter, bytesToMultiInvalidDim02_n)
{
  GstHarness *h;
  GstBuffer *in_buf;
  GstTensorsConfig config;
  GstCaps *caps;
  gsize data_size;

  h = gst_harness_new ("tensor_converter");

  g_object_set (h->element, "input-dim", "2:2:2:2,2:0:1", "input-type",
      "int32,float32", NULL);

  /* in/out caps and tensors info */
  caps = gst_caps_from_string ("application/octet-stream");
  gst_harness_set_src_caps (h, caps);

  gst_tensors_config_init (&config);
  config.rate_n = 0;
  config.rate_d = 1;
  config.info.num_tensors = 2;

  config.info.info[0].type = _NNS_INT32;
  gst_tensor_parse_dimension ("2:2:2:2", config.info.info[0].dimension);
  config.info.info[1].type = _NNS_FLOAT32;
  gst_tensor_parse_dimension ("2:2:1:1", config.info.info[1].dimension);

  data_size = gst_tensors_info_get_size (&config.info, -1);

  /* push buffers */
  in_buf = gst_harness_create_buffer (h, data_size);
  EXPECT_EQ (GST_FLOW_NOT_NEGOTIATED, gst_harness_push (h, in_buf));

  EXPECT_EQ (gst_harness_buffers_received (h), 0U);
  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_converter (bytes to multi tensors)
 */
TEST (testTensorConverter, bytesToMultiInvalidType01_n)
{
  GstHarness *h;
  GstBuffer *in_buf;
  GstTensorsConfig config;
  GstCaps *caps;
  gsize data_size;

  h = gst_harness_new ("tensor_converter");

  g_object_set (h->element, "input-type", "int64", "input-dim", "2:2:2:2,2:2:2:2", NULL);

  /* in/out caps and tensors info */
  caps = gst_caps_from_string ("application/octet-stream");
  gst_harness_set_src_caps (h, caps);

  gst_tensors_config_init (&config);
  config.rate_n = 0;
  config.rate_d = 1;
  config.info.num_tensors = 2;

  config.info.info[0].type = _NNS_INT64;
  gst_tensor_parse_dimension ("2:2:2:2", config.info.info[0].dimension);
  config.info.info[1].type = _NNS_UINT64;
  gst_tensor_parse_dimension ("2:2:2:2", config.info.info[1].dimension);

  data_size = gst_tensors_info_get_size (&config.info, -1);

  /* push buffers */
  in_buf = gst_harness_create_buffer (h, data_size);
  EXPECT_EQ (GST_FLOW_NOT_NEGOTIATED, gst_harness_push (h, in_buf));

  EXPECT_EQ (gst_harness_buffers_received (h), 0U);
  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_converter (bytes to multi tensors)
 */
TEST (testTensorConverter, bytesToMultiInvalidType02_n)
{
  GstHarness *h;
  GstBuffer *in_buf;
  GstTensorsConfig config;
  GstCaps *caps;
  gsize data_size;

  h = gst_harness_new ("tensor_converter");

  g_object_set (h->element, "input-dim", "2:2:2:2,2:2:1:1", "input-type",
      "int16,invalid", NULL);

  /* in/out caps and tensors info */
  caps = gst_caps_from_string ("application/octet-stream");
  gst_harness_set_src_caps (h, caps);

  gst_tensors_config_init (&config);
  config.rate_n = 0;
  config.rate_d = 1;
  config.info.num_tensors = 2;

  config.info.info[0].type = _NNS_INT16;
  gst_tensor_parse_dimension ("2:2:2:2", config.info.info[0].dimension);
  config.info.info[1].type = _NNS_INT16;
  gst_tensor_parse_dimension ("2:2:1:1", config.info.info[1].dimension);

  data_size = gst_tensors_info_get_size (&config.info, -1);

  /* push buffers */
  in_buf = gst_harness_create_buffer (h, data_size);
  EXPECT_EQ (GST_FLOW_NOT_NEGOTIATED, gst_harness_push (h, in_buf));

  EXPECT_EQ (gst_harness_buffers_received (h), 0U);
  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_converter (bytes to multi tensors)
 */
TEST (testTensorConverter, bytesToMultiInvalidType03_n)
{
  GstHarness *h;
  GstBuffer *in_buf;
  GstTensorsConfig config;
  GstCaps *caps;
  gsize data_size;

  h = gst_harness_new ("tensor_converter");

  g_object_set (h->element, "input-dim", "1:1:1:1,2:1:1:1,3", "input-type",
      "int16,uint16", NULL);

  /* in/out caps and tensors info */
  caps = gst_caps_from_string ("application/octet-stream");
  gst_harness_set_src_caps (h, caps);

  gst_tensors_config_init (&config);
  config.rate_n = 0;
  config.rate_d = 1;
  config.info.num_tensors = 3;

  config.info.info[0].type = _NNS_INT16;
  gst_tensor_parse_dimension ("1:1:1:1", config.info.info[0].dimension);
  config.info.info[1].type = _NNS_UINT16;
  gst_tensor_parse_dimension ("2:1:1:1", config.info.info[1].dimension);
  config.info.info[1].type = _NNS_UINT8;
  gst_tensor_parse_dimension ("3:1:1:1", config.info.info[1].dimension);

  data_size = gst_tensors_info_get_size (&config.info, -1);

  /* push buffers */
  in_buf = gst_harness_create_buffer (h, data_size);
  EXPECT_EQ (gst_harness_push (h, in_buf), GST_FLOW_ERROR);

  EXPECT_EQ (gst_harness_buffers_received (h), 0U);

  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_converter (bytes to multi tensors)
 */
TEST (testTensorConverter, bytesToMultiInvalidSize_n)
{
  GstHarness *h;
  GstBuffer *in_buf;
  GstTensorsConfig config;
  GstCaps *caps;
  gsize data_size;

  h = gst_harness_new ("tensor_converter");

  g_object_set (h->element, "input-dim", "2:2:2:2,1:1:1:1", "input-type",
      "float32,float64", NULL);

  /* in/out caps and tensors info */
  caps = gst_caps_from_string ("application/octet-stream");
  gst_harness_set_src_caps (h, caps);

  gst_tensors_config_init (&config);
  config.rate_n = 0;
  config.rate_d = 1;
  config.info.num_tensors = 2;

  config.info.info[0].type = _NNS_FLOAT32;
  gst_tensor_parse_dimension ("2:2:2:2", config.info.info[0].dimension);
  config.info.info[1].type = _NNS_FLOAT64;
  gst_tensor_parse_dimension ("2:2:1:1", config.info.info[1].dimension);

  data_size = gst_tensors_info_get_size (&config.info, -1);

  /* push buffers */
  in_buf = gst_harness_create_buffer (h, data_size);
  EXPECT_EQ (gst_harness_push (h, in_buf), GST_FLOW_ERROR);

  EXPECT_EQ (gst_harness_buffers_received (h), 0U);

  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_converter (bytes to multi tensors)
 */
TEST (testTensorConverter, bytesToMultiInvalidFrames_n)
{
  GstHarness *h;
  GstBuffer *in_buf;
  GstTensorsConfig config;
  GstCaps *caps;
  gsize data_size;

  h = gst_harness_new ("tensor_converter");

  g_object_set (h->element, "input-dim", "2:2:2:2,1:1:1:1", "input-type",
      "float32,float64", "frames-per-tensor", "2", NULL);

  /* in/out caps and tensors info */
  caps = gst_caps_from_string ("application/octet-stream");
  gst_harness_set_src_caps (h, caps);

  gst_tensors_config_init (&config);
  config.rate_n = 0;
  config.rate_d = 1;
  config.info.num_tensors = 2;

  config.info.info[0].type = _NNS_FLOAT32;
  gst_tensor_parse_dimension ("2:2:2:2", config.info.info[0].dimension);
  config.info.info[1].type = _NNS_FLOAT64;
  gst_tensor_parse_dimension ("1:1:1:1", config.info.info[1].dimension);

  data_size = gst_tensors_info_get_size (&config.info, -1);

  /* push buffers */
  in_buf = gst_harness_create_buffer (h, data_size);
  EXPECT_EQ (GST_FLOW_NOT_NEGOTIATED, gst_harness_push (h, in_buf));

  EXPECT_EQ (gst_harness_buffers_received (h), 0U);
  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_converter (bytes (multi memories) to static tensor, no properties)
 */
TEST (testTensorConverter, bytesToStatic)
{
  GstHarness *h;
  GstCaps *caps;
  GstBuffer *in_buf, *out_buf;
  GstTensorsConfig config;
  GstMemory *mem;
  GstMapInfo map;
  gint *input;
  guint i, received;
  gsize data_size;

  h = gst_harness_new ("tensor_converter");

  /* in/out caps */
  gst_tensors_config_init (&config);
  config.rate_n = 0;
  config.rate_d = 1;
  config.info.num_tensors = 1;

  config.info.info[0].type = _NNS_INT32;
  gst_tensor_parse_dimension ("3:4:2:2", config.info.info[0].dimension);

  caps = gst_tensors_caps_from_config (&config);
  gst_harness_set_sink_caps (h, caps);

  caps = gst_caps_from_string ("application/octet-stream");
  gst_harness_set_src_caps (h, caps);

  data_size = gst_tensors_info_get_size (&config.info, -1);

  /* 1st memory */
  in_buf = gst_harness_create_buffer (h, data_size / 2);
  ASSERT_TRUE (gst_buffer_map (in_buf, &map, GST_MAP_WRITE));
  input = (gint *) map.data;
  for (i = 0; i < 24; i++)
    input[i] = aggr_test_frames[0][i];
  gst_buffer_unmap (in_buf, &map);

  /* 2nd memory */
  input = (gint *) g_malloc0 (data_size / 2);
  for (i = 0; i < 24; i++)
    input[i] = aggr_test_frames[0][i + 24];
  mem = gst_memory_new_wrapped (
      (GstMemoryFlags) 0, input, data_size / 2, 0, data_size / 2, input, g_free);
  gst_buffer_append_memory (in_buf, mem);

  /* push buffer and compare result */
  EXPECT_EQ (GST_FLOW_OK, gst_harness_push (h, in_buf));
  received = _harness_wait_for_output_buffer (h, i);
  EXPECT_EQ (received, 1U);

  out_buf = gst_harness_pull (h);
  EXPECT_EQ (gst_buffer_n_memory (out_buf), 1U);
  mem = gst_buffer_peek_memory (out_buf, 0);
  ASSERT_TRUE (gst_memory_map (mem, &map, GST_MAP_WRITE));
  for (i = 0; i < 48; i++)
    EXPECT_EQ (((gint *) map.data)[i], aggr_test_frames[0][i]);
  gst_memory_unmap (mem, &map);

  gst_buffer_unref (out_buf);
  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_converter (bytes to flex tensor)
 */
TEST (testTensorConverter, bytesToFlex)
{
  GstHarness *h;
  GstCaps *caps;
  GstBuffer *in_buf, *out_buf;
  GstMemory *mem;
  GstTensorMetaInfo meta;
  guint i, received;
  gsize data_size;

  h = gst_harness_new ("tensor_converter");

  /* in/out caps */
  caps = gst_caps_from_string (GST_TENSORS_FLEX_CAP_DEFAULT);
  gst_caps_set_simple (caps, "framerate", GST_TYPE_FRACTION, 0, 1, NULL);
  gst_harness_set_sink_caps (h, caps);

  caps = gst_caps_from_string ("application/octet-stream");
  gst_harness_set_src_caps (h, caps);

  /* push buffers */
  for (i = 1; i <= 3; i++) {
    data_size = i * 10U;

    in_buf = gst_harness_create_buffer (h, data_size);
    EXPECT_EQ (GST_FLOW_OK, gst_harness_push (h, in_buf));

    received = _harness_wait_for_output_buffer (h, i);
    EXPECT_EQ (received, i);

    out_buf = gst_harness_pull (h);
    EXPECT_EQ (gst_buffer_n_memory (out_buf), 1U);
    mem = gst_buffer_peek_memory (out_buf, 0);
    gst_tensor_meta_info_parse_memory (&meta, mem);

    EXPECT_EQ (meta.type, _NNS_UINT8);
    EXPECT_EQ (meta.dimension[0], data_size);
    EXPECT_LE (meta.dimension[1], 1U);
    EXPECT_EQ ((media_type) meta.media_type, _NNS_OCTET);

    data_size = gst_tensor_meta_info_get_header_size (&meta);
    data_size += gst_tensor_meta_info_get_data_size (&meta);

    EXPECT_EQ (gst_buffer_get_size (out_buf), data_size);
    gst_buffer_unref (out_buf);
  }

  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_converter (bytes to flex tensor with invalid condition)
 */
TEST (testTensorConverter, bytesToFlexInvalidFrames_n)
{
  GstHarness *h;
  GstCaps *caps;
  GstBuffer *in_buf;

  h = gst_harness_new ("tensor_converter");

  /* cannot configure multi tensors if output is flex tensor. */
  g_object_set (h->element, "frames-per-tensor", "2", NULL);

  /* in/out caps */
  caps = gst_caps_from_string (GST_TENSORS_FLEX_CAP_DEFAULT);
  gst_caps_set_simple (caps, "framerate", GST_TYPE_FRACTION, 0, 1, NULL);
  gst_harness_set_sink_caps (h, caps);

  caps = gst_caps_from_string ("application/octet-stream");
  gst_harness_set_src_caps (h, caps);

  /* push buffers */
  in_buf = gst_harness_create_buffer (h, 100U);
  EXPECT_EQ (GST_FLOW_NOT_NEGOTIATED, gst_harness_push (h, in_buf));

  EXPECT_EQ (gst_harness_buffers_received (h), 0U);
  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_converter (flexible to static tensor)
 */
TEST (testTensorConverter, flexToStaticTensor)
{
  GstHarness *h;
  GstBuffer *in_buf, *out_buf;
  GstMemory *mem;
  GstMapInfo map;
  GstTensorMetaInfo meta;
  GstTensorsInfo info;
  GstCaps *caps;
  guint8 *data;
  guint i, j, received, *value;
  gsize data_size, hsize;

  h = gst_harness_new ("tensor_converter");

  /* in/out caps and tensors info */
  caps = gst_caps_from_string (GST_TENSORS_FLEX_CAP_DEFAULT);
  gst_caps_set_simple (caps, "framerate", GST_TYPE_FRACTION, 0, 1, NULL);
  gst_harness_set_src_caps (h, caps);

  gst_tensors_info_init (&info);
  info.num_tensors = 2;

  info.info[0].type = _NNS_UINT32;
  gst_tensor_parse_dimension ("10:1:1:1", info.info[0].dimension);
  info.info[1].type = _NNS_UINT32;
  gst_tensor_parse_dimension ("20:1:1:1", info.info[1].dimension);

  /* input buffer */
  in_buf = gst_buffer_new ();

  /* 1st mem block */
  gst_tensor_info_convert_to_meta (&info.info[0], &meta);
  hsize = gst_tensor_meta_info_get_header_size (&meta);
  data_size = hsize + gst_tensor_meta_info_get_data_size (&meta);

  data = (guint8 *) g_malloc0 (data_size);
  gst_tensor_meta_info_update_header (&meta, data);
  value = (guint *) (data + hsize);
  for (i = 0; i < 10; i++)
    value[i] = i * 10;

  mem = gst_memory_new_wrapped (
      (GstMemoryFlags) 0, data, data_size, 0, data_size, data, g_free);
  gst_buffer_append_memory (in_buf, mem);

  /* 2nd mem block */
  gst_tensor_info_convert_to_meta (&info.info[1], &meta);
  hsize = gst_tensor_meta_info_get_header_size (&meta);
  data_size = hsize + gst_tensor_meta_info_get_data_size (&meta);

  data = (guint8 *) g_malloc0 (data_size);
  gst_tensor_meta_info_update_header (&meta, data);
  value = (guint *) (data + hsize);
  for (i = 0; i < 20; i++)
    value[i] = i * 20;

  mem = gst_memory_new_wrapped (
      (GstMemoryFlags) 0, data, data_size, 0, data_size, data, g_free);
  gst_buffer_append_memory (in_buf, mem);

  EXPECT_EQ (gst_harness_push (h, in_buf), GST_FLOW_OK);

  /* wait for output buffer */
  received = _harness_wait_for_output_buffer (h, 1U);
  ASSERT_EQ (received, 1U);

  /* get output buffer */
  out_buf = gst_harness_pull (h);
  EXPECT_EQ (gst_buffer_n_memory (out_buf), 2U);

  for (i = 0; i < gst_buffer_n_memory (out_buf); i++) {
    mem = gst_buffer_peek_memory (out_buf, i);
    ASSERT_TRUE (gst_memory_map (mem, &map, GST_MAP_READ));
    EXPECT_EQ (map.size, gst_tensors_info_get_size (&info, i));
    value = (guint *) map.data;

    for (j = 0; j < (i + 1) * 10; j++)
      EXPECT_EQ (value[j], j * (i + 1) * 10);

    gst_memory_unmap (mem, &map);
  }

  gst_buffer_unref (out_buf);
  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_converter (flexible to static tensor)
 */
TEST (testTensorConverter, flexToStaticInvalidBuffer1_n)
{
  GstHarness *h;
  GstBuffer *in_buf;
  GstMemory *mem;
  GstTensorMetaInfo meta;
  GstTensorInfo info;
  GstCaps *caps;
  gpointer data;
  gsize data_size;

  h = gst_harness_new ("tensor_converter");

  g_object_set (h->element, "input-dim", "3:4:2:2,3:4:2:2", "input-type",
      "int32,int32", NULL);

  /* in/out caps and tensors info */
  caps = gst_caps_from_string (GST_TENSORS_FLEX_CAP_DEFAULT);
  gst_caps_set_simple (caps, "framerate", GST_TYPE_FRACTION, 0, 1, NULL);
  gst_harness_set_src_caps (h, caps);

  gst_tensor_info_init (&info);
  info.type = _NNS_INT32;
  gst_tensor_parse_dimension ("3:4:2:2", info.dimension);

  /* push buffer (invalid number) */
  in_buf = gst_buffer_new ();

  gst_tensor_info_convert_to_meta (&info, &meta);
  data_size = gst_tensor_meta_info_get_header_size (&meta);
  data_size += gst_tensor_meta_info_get_data_size (&meta);

  data = g_malloc0 (data_size);
  gst_tensor_meta_info_update_header (&meta, data);

  mem = gst_memory_new_wrapped (
      (GstMemoryFlags) 0, data, data_size, 0, data_size, data, g_free);
  gst_buffer_append_memory (in_buf, mem);

  EXPECT_NE (gst_harness_push (h, in_buf), GST_FLOW_OK);

  EXPECT_EQ (gst_harness_buffers_received (h), 0U);
  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_converter (flexible to static tensor)
 */
TEST (testTensorConverter, flexToStaticInvalidBuffer2_n)
{
  GstHarness *h;
  GstBuffer *in_buf;
  GstMemory *mem;
  GstTensorMetaInfo meta;
  GstTensorsInfo info;
  GstCaps *caps;
  gpointer data;
  gsize data_size;

  h = gst_harness_new ("tensor_converter");

  g_object_set (h->element, "input-dim", "3:4:2:2,3:4:2:2", "input-type",
      "int32,int32", NULL);

  /* in/out caps and tensors info */
  caps = gst_caps_from_string (GST_TENSORS_FLEX_CAP_DEFAULT);
  gst_caps_set_simple (caps, "framerate", GST_TYPE_FRACTION, 0, 1, NULL);
  gst_harness_set_src_caps (h, caps);

  gst_tensors_info_init (&info);
  info.num_tensors = 2;

  info.info[0].type = _NNS_INT32;
  gst_tensor_parse_dimension ("3:4:2:2", info.info[0].dimension);
  info.info[1].type = _NNS_INT32;
  gst_tensor_parse_dimension ("3:4:2:2", info.info[1].dimension);

  /* push buffer (invalid buffer size) */
  in_buf = gst_buffer_new ();

  /* 1st mem block */
  gst_tensor_info_convert_to_meta (&info.info[0], &meta);
  data_size = gst_tensor_meta_info_get_header_size (&meta);
  data_size += gst_tensor_meta_info_get_data_size (&meta);

  data = g_malloc0 (data_size);
  gst_tensor_meta_info_update_header (&meta, data);

  mem = gst_memory_new_wrapped (
      (GstMemoryFlags) 0, data, data_size, 0, data_size, data, g_free);
  gst_buffer_append_memory (in_buf, mem);

  /* 2nd mem block (invalid size) */
  gst_tensor_info_convert_to_meta (&info.info[1], &meta);
  data_size = gst_tensor_meta_info_get_header_size (&meta);
  data_size += gst_tensor_meta_info_get_data_size (&meta) / 2;

  data = g_malloc0 (data_size);
  gst_tensor_meta_info_update_header (&meta, data);

  mem = gst_memory_new_wrapped (
      (GstMemoryFlags) 0, data, data_size, 0, data_size, data, g_free);
  gst_buffer_append_memory (in_buf, mem);

  EXPECT_NE (gst_harness_push (h, in_buf), GST_FLOW_OK);

  EXPECT_EQ (gst_harness_buffers_received (h), 0U);
  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_converter (video frame in several memories to flex tensor)
 */
TEST (testTensorConverter, videoMultiMemoryToFlex)
{
  GstHarness *h;
  GstBuffer *in_buf, *out_buf;
  GstMemory *mem;
  GstMapInfo map;
  GstTensorMetaInfo meta;
  guint8 frame[24];
  guint i, received;
  gsize hsize;

  for (i = 0; i < sizeof (frame); i++)
    frame[i] = (guint8) (i + 1);

  h = gst_harness_new ("tensor_converter");

  gst_harness_set_sink_caps_str (h, GST_TENSORS_FLEX_CAP_DEFAULT);
  gst_harness_set_src_caps_str (h, "video/x-raw,format=RGB,width=4,height=2,framerate=30/1");

  /* 1st frame in a single memory, 2nd frame split into two memories */
  for (i = 1; i <= 2; i++) {
    if (i == 1) {
      in_buf = gst_buffer_new_allocate (NULL, sizeof (frame), NULL);
      gst_buffer_fill (in_buf, 0, frame, sizeof (frame));
    } else {
      GstBuffer *tail = gst_buffer_new_allocate (NULL, 14U, NULL);

      in_buf = gst_buffer_new_allocate (NULL, 10U, NULL);
      gst_buffer_fill (in_buf, 0, frame, 10U);
      gst_buffer_fill (tail, 0, frame + 10, 14U);
      in_buf = gst_buffer_append (in_buf, tail);
      ASSERT_EQ (gst_buffer_n_memory (in_buf), 2U);
    }

    EXPECT_EQ (GST_FLOW_OK, gst_harness_push (h, in_buf));

    received = _harness_wait_for_output_buffer (h, i);
    ASSERT_EQ (received, i);

    out_buf = gst_harness_pull (h);
    ASSERT_EQ (gst_buffer_n_memory (out_buf), 1U);
    mem = gst_buffer_peek_memory (out_buf, 0);
    ASSERT_TRUE (gst_memory_map (mem, &map, GST_MAP_READ));

    ASSERT_TRUE (gst_tensor_meta_info_parse_header (&meta, map.data));
    EXPECT_EQ (meta.type, _NNS_UINT8);
    EXPECT_EQ (meta.dimension[0], 3U);
    EXPECT_EQ (meta.dimension[1], 4U);
    EXPECT_EQ (meta.dimension[2], 2U);
    EXPECT_EQ ((media_type) meta.media_type, _NNS_VIDEO);
    EXPECT_EQ (gst_tensor_meta_info_get_data_size (&meta), sizeof (frame));

    hsize = gst_tensor_meta_info_get_header_size (&meta);
    ASSERT_EQ (map.size, hsize + sizeof (frame));
    EXPECT_EQ (memcmp (map.data + hsize, frame, sizeof (frame)), 0);

    gst_memory_unmap (mem, &map);
    gst_buffer_unref (out_buf);
  }

  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_converter (audio chunks across memories to flex tensor)
 */
TEST (testTensorConverter, audioMultiMemoryToFlex)
{
  GstHarness *h;
  GstBuffer *in_buf, *tail, *out_buf;
  GstMemory *mem;
  GstMapInfo map;
  GstTensorMetaInfo meta;
  guint8 samples[16];
  guint i, received;
  gsize hsize;

  for (i = 0; i < sizeof (samples); i++)
    samples[i] = (guint8) (i + 1);

  h = gst_harness_new ("tensor_converter");
  g_object_set (h->element, "frames-per-tensor", 4U, NULL);

  gst_harness_set_sink_caps_str (h, GST_TENSORS_FLEX_CAP_DEFAULT);
  gst_harness_set_src_caps_str (
      h, "audio/x-raw,format=S16LE,rate=16000,channels=1,layout=interleaved");

  /* 8 frames in two memories (6 and 10 bytes), the 1st tensor spans both */
  in_buf = gst_buffer_new_allocate (NULL, 6U, NULL);
  tail = gst_buffer_new_allocate (NULL, 10U, NULL);
  gst_buffer_fill (in_buf, 0, samples, 6U);
  gst_buffer_fill (tail, 0, samples + 6, 10U);
  in_buf = gst_buffer_append (in_buf, tail);
  ASSERT_EQ (gst_buffer_n_memory (in_buf), 2U);

  EXPECT_EQ (GST_FLOW_OK, gst_harness_push (h, in_buf));

  received = _harness_wait_for_output_buffer (h, 2U);
  ASSERT_EQ (received, 2U);

  for (i = 0; i < 2U; i++) {
    out_buf = gst_harness_pull (h);
    ASSERT_EQ (gst_buffer_n_memory (out_buf), 1U);
    mem = gst_buffer_peek_memory (out_buf, 0);
    ASSERT_TRUE (gst_memory_map (mem, &map, GST_MAP_READ));

    ASSERT_TRUE (gst_tensor_meta_info_parse_header (&meta, map.data));
    EXPECT_EQ (meta.type, _NNS_INT16);
    EXPECT_EQ (meta.dimension[0], 1U);
    EXPECT_EQ (meta.dimension[1], 4U);
    EXPECT_EQ ((media_type) meta.media_type, _NNS_AUDIO);
    EXPECT_EQ (gst_tensor_meta_info_get_data_size (&meta), 8U);

    hsize = gst_tensor_meta_info_get_header_size (&meta);
    ASSERT_EQ (map.size, hsize + 8U);
    EXPECT_EQ (memcmp (map.data + hsize, samples + i * 8U, 8U), 0);

    gst_memory_unmap (mem, &map);
    gst_buffer_unref (out_buf);
  }

  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_converter (video frames gathered by the adapter to flex tensor)
 */
TEST (testTensorConverter, videoFramesPerTensorToFlex)
{
  GstHarness *h;
  GstBuffer *in_buf, *out_buf;
  GstMemory *mem;
  GstMapInfo map;
  GstTensorMetaInfo meta;
  guint8 frames[48];
  guint i;
  gsize hsize;

  for (i = 0; i < sizeof (frames); i++)
    frames[i] = (guint8) (i + 1);

  h = gst_harness_new ("tensor_converter");
  g_object_set (h->element, "frames-per-tensor", 2U, NULL);

  gst_harness_set_sink_caps_str (h, GST_TENSORS_FLEX_CAP_DEFAULT);
  gst_harness_set_src_caps_str (h, "video/x-raw,format=RGB,width=4,height=2,framerate=30/1");

  for (i = 0; i < 2U; i++) {
    in_buf = gst_buffer_new_allocate (NULL, 24U, NULL);
    gst_buffer_fill (in_buf, 0, frames + i * 24U, 24U);
    EXPECT_EQ (GST_FLOW_OK, gst_harness_push (h, in_buf));
  }

  ASSERT_EQ (_harness_wait_for_output_buffer (h, 1U), 1U);

  out_buf = gst_harness_pull (h);
  ASSERT_EQ (gst_buffer_n_memory (out_buf), 1U);
  mem = gst_buffer_peek_memory (out_buf, 0);
  ASSERT_TRUE (gst_memory_map (mem, &map, GST_MAP_READ));

  ASSERT_TRUE (gst_tensor_meta_info_parse_header (&meta, map.data));
  EXPECT_EQ (meta.dimension[0], 3U);
  EXPECT_EQ (meta.dimension[1], 4U);
  EXPECT_EQ (meta.dimension[2], 2U);
  EXPECT_EQ (meta.dimension[3], 2U);
  EXPECT_EQ (gst_tensor_meta_info_get_data_size (&meta), sizeof (frames));

  hsize = gst_tensor_meta_info_get_header_size (&meta);
  ASSERT_EQ (map.size, hsize + sizeof (frames));
  EXPECT_EQ (memcmp (map.data + hsize, frames, sizeof (frames)), 0);

  gst_memory_unmap (mem, &map);
  gst_buffer_unref (out_buf);
  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_converter (text in several memories to flex tensor)
 */
TEST (testTensorConverter, textMultiMemoryToFlex)
{
  const gchar text[] = "nnstream";
  GstHarness *h;
  GstBuffer *in_buf, *tail, *out_buf;
  GstMemory *mem;
  GstMapInfo map;
  GstTensorMetaInfo meta;
  gsize hsize;

  h = gst_harness_new ("tensor_converter");
  g_object_set (h->element, "input-dim", "8", NULL);

  gst_harness_set_sink_caps_str (h, GST_TENSORS_FLEX_CAP_DEFAULT);
  gst_harness_set_src_caps_str (h, "text/x-raw,format=utf8");

  in_buf = gst_buffer_new_allocate (NULL, 3U, NULL);
  tail = gst_buffer_new_allocate (NULL, 5U, NULL);
  gst_buffer_fill (in_buf, 0, text, 3U);
  gst_buffer_fill (tail, 0, text + 3, 5U);
  in_buf = gst_buffer_append (in_buf, tail);
  ASSERT_EQ (gst_buffer_n_memory (in_buf), 2U);

  EXPECT_EQ (GST_FLOW_OK, gst_harness_push (h, in_buf));
  ASSERT_EQ (_harness_wait_for_output_buffer (h, 1U), 1U);

  out_buf = gst_harness_pull (h);
  ASSERT_EQ (gst_buffer_n_memory (out_buf), 1U);
  mem = gst_buffer_peek_memory (out_buf, 0);
  ASSERT_TRUE (gst_memory_map (mem, &map, GST_MAP_READ));

  ASSERT_TRUE (gst_tensor_meta_info_parse_header (&meta, map.data));
  EXPECT_EQ ((media_type) meta.media_type, _NNS_TEXT);
  EXPECT_EQ (gst_tensor_meta_info_get_data_size (&meta), 8U);

  hsize = gst_tensor_meta_info_get_header_size (&meta);
  ASSERT_EQ (map.size, hsize + 8U);
  EXPECT_EQ (memcmp (map.data + hsize, text, 8U), 0);

  gst_memory_unmap (mem, &map);
  gst_buffer_unref (out_buf);
  gst_harness_teardown (h);
}

/**
 * @brief Custom converter returning a static tensor whose memories are chosen
 * by @a data. 0: one uint8[10] tensor in two memories, 1: one uint8[10] tensor
 * with 5 bytes, 2: two uint8[10] tensors with one memory, 3: one uint8[10]
 * tensor with 12 bytes, 4: two uint8[10] tensors in two memories.
 */
static GstBuffer *
_custom_conv_flex_memories (GstBuffer *in_buf, void *data, GstTensorsConfig *config)
{
  const guint8 bytes[12] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
  guint test_case = *((guint *) data);
  GstBuffer *out_buf, *tail;
  guint i;

  config->rate_n = 0;
  config->rate_d = 1;
  config->info.num_tensors = (test_case == 2 || test_case == 4) ? 2 : 1;
  for (i = 0; i < config->info.num_tensors; i++) {
    GstTensorInfo *_info = gst_tensors_info_get_nth_info (&config->info, i);

    _info->type = _NNS_UINT8;
    gst_tensor_parse_dimension ("10:1:1:1", _info->dimension);
  }

  if (test_case == 0) {
    out_buf = gst_buffer_new_allocate (NULL, 4U, NULL);
    tail = gst_buffer_new_allocate (NULL, 6U, NULL);
    gst_buffer_fill (out_buf, 0, bytes, 4U);
    gst_buffer_fill (tail, 0, bytes + 4, 6U);
    out_buf = gst_buffer_append (out_buf, tail);
  } else if (test_case == 4) {
    out_buf = gst_buffer_new_allocate (NULL, 10U, NULL);
    tail = gst_buffer_new_allocate (NULL, 10U, NULL);
    gst_buffer_fill (out_buf, 0, bytes, 10U);
    gst_buffer_fill (tail, 0, bytes + 2, 10U);
    out_buf = gst_buffer_append (out_buf, tail);
  } else {
    gsize size = (test_case == 1) ? 5U : ((test_case == 3) ? 12U : 10U);

    out_buf = gst_buffer_new_allocate (NULL, size, NULL);
    gst_buffer_fill (out_buf, 0, bytes, size);
  }

  gst_buffer_copy_into (out_buf, in_buf, GST_BUFFER_COPY_METADATA, 0, -1);
  return out_buf;
}

/**
 * @brief Test for tensor_converter (custom tensor in several memories to flex tensor)
 */
TEST (testTensorConverter, customMultiMemoryToFlex)
{
  const guint8 bytes[10] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
  GstHarness *h;
  GstBuffer *out_buf;
  GstMemory *mem;
  GstMapInfo map;
  GstTensorMetaInfo meta;
  guint test_case = 0;
  gsize hsize;

  ASSERT_EQ (0, nnstreamer_converter_custom_register (
                    "g9conv0", _custom_conv_flex_memories, &test_case));

  h = gst_harness_new ("tensor_converter");
  g_object_set (h->element, "mode", "custom-code:g9conv0", NULL);
  gst_harness_set_sink_caps_str (h, GST_TENSORS_FLEX_CAP_DEFAULT);
  gst_harness_set_src_caps_str (h, "application/octet-stream");

  EXPECT_EQ (GST_FLOW_OK, gst_harness_push (h, gst_harness_create_buffer (h, 4U)));
  ASSERT_EQ (_harness_wait_for_output_buffer (h, 1U), 1U);

  out_buf = gst_harness_pull (h);
  ASSERT_EQ (gst_buffer_n_memory (out_buf), 1U);
  mem = gst_buffer_peek_memory (out_buf, 0);
  ASSERT_TRUE (gst_memory_map (mem, &map, GST_MAP_READ));

  ASSERT_TRUE (gst_tensor_meta_info_parse_header (&meta, map.data));
  EXPECT_EQ (gst_tensor_meta_info_get_data_size (&meta), sizeof (bytes));
  hsize = gst_tensor_meta_info_get_header_size (&meta);
  ASSERT_EQ (map.size, hsize + sizeof (bytes));
  EXPECT_EQ (memcmp (map.data + hsize, bytes, sizeof (bytes)), 0);

  gst_memory_unmap (mem, &map);
  gst_buffer_unref (out_buf);
  gst_harness_teardown (h);

  EXPECT_EQ (0, nnstreamer_converter_custom_unregister ("g9conv0"));
}

/**
 * @brief Test for tensor_converter (custom tensor larger than its flex header declares)
 */
TEST (testTensorConverter, customLargerMemoryToFlex)
{
  GstHarness *h;
  GstBuffer *out_buf;
  GstMemory *mem;
  GstMapInfo map;
  GstTensorMetaInfo meta;
  guint test_case = 3;
  gsize hsize;

  ASSERT_EQ (0, nnstreamer_converter_custom_register (
                    "g9conv3", _custom_conv_flex_memories, &test_case));

  h = gst_harness_new ("tensor_converter");
  g_object_set (h->element, "mode", "custom-code:g9conv3", NULL);
  gst_harness_set_sink_caps_str (h, GST_TENSORS_FLEX_CAP_DEFAULT);
  gst_harness_set_src_caps_str (h, "application/octet-stream");

  /* a memory larger than the declared tensor is accepted as before */
  EXPECT_EQ (GST_FLOW_OK, gst_harness_push (h, gst_harness_create_buffer (h, 4U)));
  ASSERT_EQ (_harness_wait_for_output_buffer (h, 1U), 1U);

  out_buf = gst_harness_pull (h);
  ASSERT_EQ (gst_buffer_n_memory (out_buf), 1U);
  mem = gst_buffer_peek_memory (out_buf, 0);
  ASSERT_TRUE (gst_memory_map (mem, &map, GST_MAP_READ));

  ASSERT_TRUE (gst_tensor_meta_info_parse_header (&meta, map.data));
  EXPECT_EQ (gst_tensor_meta_info_get_data_size (&meta), 10U);
  hsize = gst_tensor_meta_info_get_header_size (&meta);
  EXPECT_EQ (map.size, hsize + 12U);

  gst_memory_unmap (mem, &map);
  gst_buffer_unref (out_buf);
  gst_harness_teardown (h);

  EXPECT_EQ (0, nnstreamer_converter_custom_unregister ("g9conv3"));
}

/**
 * @brief Test for tensor_converter (custom tensors, one memory each, to flex tensors)
 */
TEST (testTensorConverter, customMultiTensorToFlex)
{
  const guint8 bytes[12] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
  GstHarness *h;
  GstBuffer *out_buf;
  GstMemory *mem;
  GstMapInfo map;
  GstTensorMetaInfo meta;
  guint i, test_case = 4;
  gsize hsize;

  ASSERT_EQ (0, nnstreamer_converter_custom_register (
                    "g9conv4", _custom_conv_flex_memories, &test_case));

  h = gst_harness_new ("tensor_converter");
  g_object_set (h->element, "mode", "custom-code:g9conv4", NULL);
  gst_harness_set_sink_caps_str (h, GST_TENSORS_FLEX_CAP_DEFAULT);
  gst_harness_set_src_caps_str (h, "application/octet-stream");

  /* each tensor keeps its own memory, not merged into the first tensor */
  EXPECT_EQ (GST_FLOW_OK, gst_harness_push (h, gst_harness_create_buffer (h, 4U)));
  ASSERT_EQ (_harness_wait_for_output_buffer (h, 1U), 1U);

  out_buf = gst_harness_pull (h);
  ASSERT_EQ (gst_buffer_n_memory (out_buf), 2U);

  for (i = 0; i < 2U; i++) {
    mem = gst_buffer_peek_memory (out_buf, i);
    ASSERT_TRUE (gst_memory_map (mem, &map, GST_MAP_READ));

    ASSERT_TRUE (gst_tensor_meta_info_parse_header (&meta, map.data));
    EXPECT_EQ (gst_tensor_meta_info_get_data_size (&meta), 10U);
    hsize = gst_tensor_meta_info_get_header_size (&meta);
    ASSERT_EQ (map.size, hsize + 10U);
    EXPECT_EQ (memcmp (map.data + hsize, bytes + i * 2U, 10U), 0);

    gst_memory_unmap (mem, &map);
  }

  gst_buffer_unref (out_buf);
  gst_harness_teardown (h);

  EXPECT_EQ (0, nnstreamer_converter_custom_unregister ("g9conv4"));
}

/**
 * @brief Test for tensor_converter (custom tensor smaller than its flex header declares)
 */
TEST (testTensorConverter, customShortMemoryToFlex_n)
{
  GstHarness *h;
  GstBus *bus;
  GstMessage *msg;
  GError *err = NULL;
  gchar *dbg = NULL;
  guint test_case = 1;

  ASSERT_EQ (0, nnstreamer_converter_custom_register (
                    "g9conv1", _custom_conv_flex_memories, &test_case));

  h = gst_harness_new ("tensor_converter");
  g_object_set (h->element, "mode", "custom-code:g9conv1", NULL);
  bus = gst_bus_new ();
  gst_element_set_bus (h->element, bus);
  gst_harness_set_sink_caps_str (h, GST_TENSORS_FLEX_CAP_DEFAULT);
  gst_harness_set_src_caps_str (h, "application/octet-stream");

  EXPECT_EQ (GST_FLOW_ERROR, gst_harness_push (h, gst_harness_create_buffer (h, 4U)));
  EXPECT_EQ (gst_harness_buffers_received (h), 0U);

  msg = gst_bus_pop_filtered (bus, GST_MESSAGE_ERROR);
  EXPECT_NE (msg, nullptr);
  if (msg) {
    gst_message_parse_error (msg, &err, &dbg);
    EXPECT_TRUE (g_error_matches (err, GST_STREAM_ERROR, GST_STREAM_ERROR_FORMAT));
    EXPECT_TRUE (dbg && strstr (dbg, "while the header declares") != NULL);
    g_clear_error (&err);
    g_free (dbg);
    gst_message_unref (msg);
  }

  gst_element_set_bus (h->element, NULL);
  gst_object_unref (bus);
  gst_harness_teardown (h);
  EXPECT_EQ (0, nnstreamer_converter_custom_unregister ("g9conv1"));
}

/**
 * @brief Test for tensor_converter (custom tensors with a missing memory to flex tensor)
 */
TEST (testTensorConverter, customMissingMemoryToFlex_n)
{
  GstHarness *h;
  GstBus *bus;
  GstMessage *msg;
  GError *err = NULL;
  gchar *dbg = NULL;
  guint test_case = 2;

  ASSERT_EQ (0, nnstreamer_converter_custom_register (
                    "g9conv2", _custom_conv_flex_memories, &test_case));

  h = gst_harness_new ("tensor_converter");
  g_object_set (h->element, "mode", "custom-code:g9conv2", NULL);
  bus = gst_bus_new ();
  gst_element_set_bus (h->element, bus);
  gst_harness_set_sink_caps_str (h, GST_TENSORS_FLEX_CAP_DEFAULT);
  gst_harness_set_src_caps_str (h, "application/octet-stream");

  EXPECT_EQ (GST_FLOW_ERROR, gst_harness_push (h, gst_harness_create_buffer (h, 4U)));
  EXPECT_EQ (gst_harness_buffers_received (h), 0U);

  msg = gst_bus_pop_filtered (bus, GST_MESSAGE_ERROR);
  EXPECT_NE (msg, nullptr);
  if (msg) {
    gst_message_parse_error (msg, &err, &dbg);
    EXPECT_TRUE (g_error_matches (err, GST_STREAM_ERROR, GST_STREAM_ERROR_FORMAT));
    EXPECT_TRUE (dbg && strstr (dbg, "has no memory for it") != NULL);
    g_clear_error (&err);
    g_free (dbg);
    gst_message_unref (msg);
  }

  gst_element_set_bus (h->element, NULL);
  gst_object_unref (bus);
  gst_harness_teardown (h);
  EXPECT_EQ (0, nnstreamer_converter_custom_unregister ("g9conv2"));
}

#ifdef HAVE_ORC
#include <type_traits>

#include "nnstreamer-orc.h"

/**
 * @brief Deduce the element type an orc constant-operand function works on.
 *
 * Declared only, and used in unevaluated context, to recover the buffer type
 * from an orc prototype without spelling out its ORC_RESTRICT qualifier.
 */
template <typename T> T test_orc_elem_type (void (*orc_func) (T *, int, int));

/**
 * @brief Buffer element types for the 64-bit orc test cases.
 *
 * orcc emits its own orc_intNN typedefs, and their C99 branch is not taken in
 * C++, where __STDC_VERSION__ is undefined, so on LP64 orc_int64 falls back to
 * long. That is the same type as int64_t on Linux but not on macOS, where
 * int64_t is long long; the two are distinct types to the compiler even though
 * both are 64 bits wide, so buffers spelled int64_t cannot be passed to the orc
 * entry points there. Taking the types from the prototypes themselves keeps
 * these buffers correct under either convention by construction, rather than
 * naming a type that only happens to match on one of them. New orc test code
 * should use them too; int64_t/uint64_t buffers compile on Linux but break the
 * macOS build.
 */
typedef decltype (test_orc_elem_type (nns_orc_add_c_s64)) orc_s64_elem;
typedef decltype (test_orc_elem_type (nns_orc_add_c_u64)) orc_u64_elem;

static_assert (sizeof (orc_s64_elem) == 8 && sizeof (orc_u64_elem) == 8,
    "orc 64-bit buffers must be 64 bits wide");
static_assert (std::is_signed<orc_s64_elem>::value && std::is_unsigned<orc_u64_elem>::value,
    "orc 64-bit buffer signedness must match the s64/u64 prototypes");

/**
 * @brief Test for tensor_transform orc functions (add constant value)
 */
TEST (testTensorTransform, orcAdd)
{
  const guint array_size = 10;
  guint i;

  /* add constant s8 */
  int8_t data_s8[array_size] = {
    0,
  };

  for (i = 0; i < array_size; i++) {
    data_s8[i] = (gint) i - 1;
  }

  nns_orc_add_c_s8 (data_s8, -20, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (data_s8[i], (gint) i - 1 - 20);
  }

  for (i = 0; i < array_size; i++) {
    data_s8[i] = (gint) i + 1;
  }

  nns_orc_add_c_s8 (data_s8, 20, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (data_s8[i], (gint) i + 1 + 20);
  }

  /* add constant u8 */
  uint8_t data_u8[array_size] = {
    0,
  };

  for (i = 0; i < array_size; i++) {
    data_u8[i] = i + 1;
  }

  nns_orc_add_c_u8 (data_u8, 3, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (data_u8[i], i + 1 + 3);
  }

  /* add constant s16 */
  int16_t data_s16[array_size] = {
    0,
  };

  for (i = 0; i < array_size; i++) {
    data_s16[i] = (gint) i - 1;
  }

  nns_orc_add_c_s16 (data_s16, -16, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (data_s16[i], (gint) i - 1 - 16);
  }

  for (i = 0; i < array_size; i++) {
    data_s16[i] = (gint) i + 1;
  }

  nns_orc_add_c_s16 (data_s16, 16, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (data_s16[i], (gint) i + 1 + 16);
  }

  /* add constant u16 */
  uint16_t data_u16[array_size] = {
    0,
  };

  for (i = 0; i < array_size; i++) {
    data_u16[i] = i + 1;
  }

  nns_orc_add_c_u16 (data_u16, 17, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (data_u16[i], i + 1 + 17);
  }

  /* add constant s32 */
  int32_t data_s32[array_size] = {
    0,
  };

  for (i = 0; i < array_size; i++) {
    data_s32[i] = (gint) i + 1;
  }

  nns_orc_add_c_s32 (data_s32, -32, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (data_s32[i], (gint) i + 1 - 32);
  }

  for (i = 0; i < array_size; i++) {
    data_s32[i] = (gint) i + 1;
  }

  nns_orc_add_c_s32 (data_s32, 32, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (data_s32[i], (gint) i + 1 + 32);
  }

  /* add constant u32 */
  uint32_t data_u32[array_size] = {
    0,
  };

  for (i = 0; i < array_size; i++) {
    data_u32[i] = i + 1;
  }

  nns_orc_add_c_u32 (data_u32, 33, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (data_u32[i], i + 1 + 33);
  }

  /* add constant s64 */
  orc_s64_elem data_s64[array_size] = {
    0,
  };

  for (i = 0; i < array_size; i++) {
    data_s64[i] = (gint) i + 1;
  }

  nns_orc_add_c_s64 (data_s64, -61, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (data_s64[i], (gint) i + 1 - 61);
  }

  for (i = 0; i < array_size; i++) {
    data_s64[i] = (gint) i + 1;
  }

  nns_orc_add_c_s64 (data_s64, 61, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (data_s64[i], (gint) i + 1 + 61);
  }

  /* add constant u64 */
  orc_u64_elem data_u64[array_size] = {
    0,
  };

  for (i = 0; i < array_size; i++) {
    data_u64[i] = i + 1;
  }

  nns_orc_add_c_u64 (data_u64, 62, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (data_u64[i], i + 1 + 62);
  }

  /* add constant f32 */
  float data_f32[array_size] = {
    0,
  };

  for (i = 0; i < array_size; i++) {
    data_f32[i] = i - .1;
  }

  nns_orc_add_c_f32 (data_f32, -10.2, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_FLOAT_EQ (data_f32[i], i - .1 - 10.2);
  }

  for (i = 0; i < array_size; i++) {
    data_f32[i] = i + .1;
  }

  nns_orc_add_c_f32 (data_f32, 10.2, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_FLOAT_EQ (data_f32[i], i + .1 + 10.2);
  }

  /* add constant f64 */
  double data_f64[array_size] = {
    0,
  };

  for (i = 0; i < array_size; i++) {
    data_f64[i] = i - .1;
  }

  nns_orc_add_c_f64 (data_f64, -20.5, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_DOUBLE_EQ (data_f64[i], i - .1 - 20.5);
  }

  for (i = 0; i < array_size; i++) {
    data_f64[i] = i + .2;
  }

  nns_orc_add_c_f64 (data_f64, 20.5, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_DOUBLE_EQ (data_f64[i], i + .2 + 20.5);
  }
}

/**
 * @brief Test for tensor_transform orc functions (mul constant value)
 */
TEST (testTensorTransform, orcMul)
{
  const guint array_size = 10;
  guint i;

  /* mul constant s8 */
  int8_t data_s8[array_size] = {
    0,
  };

  for (i = 0; i < array_size; i++) {
    data_s8[i] = (gint) i + 1;
  }

  nns_orc_mul_c_s8 (data_s8, -3, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (data_s8[i], (gint) (i + 1) * (-3));
  }

  for (i = 0; i < array_size; i++) {
    data_s8[i] = (gint) i + 1;
  }

  nns_orc_mul_c_s8 (data_s8, 5, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (data_s8[i], (gint) (i + 1) * 5);
  }

  /* mul constant u8 */
  uint8_t data_u8[array_size] = {
    0,
  };

  for (i = 0; i < array_size; i++) {
    data_u8[i] = i + 1;
  }

  nns_orc_mul_c_u8 (data_u8, 3, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (data_u8[i], (i + 1) * 3);
  }

  /* mul constant s16 */
  int16_t data_s16[array_size] = {
    0,
  };

  for (i = 0; i < array_size; i++) {
    data_s16[i] = (gint) i + 1;
  }

  nns_orc_mul_c_s16 (data_s16, -16, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (data_s16[i], (gint) (i + 1) * (-16));
  }

  for (i = 0; i < array_size; i++) {
    data_s16[i] = (gint) i + 1;
  }

  nns_orc_mul_c_s16 (data_s16, 16, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (data_s16[i], (gint) (i + 1) * 16);
  }

  /* mul constant u16 */
  uint16_t data_u16[array_size] = {
    0,
  };

  for (i = 0; i < array_size; i++) {
    data_u16[i] = i + 1;
  }

  nns_orc_mul_c_u16 (data_u16, 17, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (data_u16[i], (i + 1) * 17);
  }

  /* mul constant s32 */
  int32_t data_s32[array_size] = {
    0,
  };

  for (i = 0; i < array_size; i++) {
    data_s32[i] = (gint) i + 1;
  }

  nns_orc_mul_c_s32 (data_s32, -32, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (data_s32[i], (gint) (i + 1) * (-32));
  }

  for (i = 0; i < array_size; i++) {
    data_s32[i] = (gint) i + 1;
  }

  nns_orc_mul_c_s32 (data_s32, 32, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (data_s32[i], (gint) (i + 1) * 32);
  }

  /* mul constant u32 */
  uint32_t data_u32[array_size] = {
    0,
  };

  for (i = 0; i < array_size; i++) {
    data_u32[i] = i + 1;
  }

  nns_orc_mul_c_u32 (data_u32, 33, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (data_u32[i], (i + 1) * 33);
  }

  /* mul constant s64 */
  orc_s64_elem data_s64[array_size] = {
    0,
  };

  for (i = 0; i < array_size; i++) {
    data_s64[i] = (gint) i + 1;
  }

  nns_orc_mul_c_s64 (data_s64, -61, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (data_s64[i], (gint) (i + 1) * (-61));
  }

  for (i = 0; i < array_size; i++) {
    data_s64[i] = (gint) i + 1;
  }

  nns_orc_mul_c_s64 (data_s64, 61, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (data_s64[i], (gint) (i + 1) * 61);
  }

  /* mul constant u64 */
  orc_u64_elem data_u64[array_size] = {
    0,
  };

  for (i = 0; i < array_size; i++) {
    data_u64[i] = i + 1;
  }

  nns_orc_mul_c_u64 (data_u64, 62, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (data_u64[i], (i + 1) * 62);
  }

  /* mul constant f32 */
  float data_f32[array_size] = {
    0,
  };

  for (i = 0; i < array_size; i++) {
    data_f32[i] = i + 1 - .1;
  }

  nns_orc_mul_c_f32 (data_f32, -10.2, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_FLOAT_EQ (data_f32[i], (i + 1 - .1) * (-10.2));
  }

  for (i = 0; i < array_size; i++) {
    data_f32[i] = i + .1;
  }

  nns_orc_mul_c_f32 (data_f32, 10.2, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_FLOAT_EQ (data_f32[i], (i + .1) * 10.2);
  }

  /* mul constant f64 */
  double data_f64[array_size] = {
    0,
  };

  for (i = 0; i < array_size; i++) {
    data_f64[i] = i + 1 - .1;
  }

  nns_orc_mul_c_f64 (data_f64, -20.5, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_DOUBLE_EQ (data_f64[i], (i + 1 - .1) * (-20.5));
  }

  for (i = 0; i < array_size; i++) {
    data_f64[i] = i + .2;
  }

  nns_orc_mul_c_f64 (data_f64, 20.5, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_DOUBLE_EQ (data_f64[i], (i + .2) * 20.5);
  }
}

/**
 * @brief Test for tensor_transform orc functions (div constant value)
 */
TEST (testTensorTransform, orcDiv)
{
  const guint array_size = 10;
  guint i;

  /* div constant f32 */
  float data_f32[array_size] = {
    0,
  };

  for (i = 0; i < array_size; i++) {
    data_f32[i] = i + 1 - .1;
  }

  nns_orc_div_c_f32 (data_f32, -2.2, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_FLOAT_EQ (data_f32[i], (i + 1 - .1) / (-2.2));
  }

  for (i = 0; i < array_size; i++) {
    data_f32[i] = i + 10.1;
  }

  nns_orc_div_c_f32 (data_f32, 10.2, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_FLOAT_EQ (data_f32[i], (i + 10.1) / 10.2);
  }

  /* div constant f64 */
  double data_f64[array_size] = {
    0,
  };

  for (i = 0; i < array_size; i++) {
    data_f64[i] = i + 1 - .1;
  }

  nns_orc_div_c_f64 (data_f64, -10.5, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_DOUBLE_EQ (data_f64[i], (i + 1 - .1) / (-10.5));
  }

  for (i = 0; i < array_size; i++) {
    data_f64[i] = i + .2;
  }

  nns_orc_div_c_f64 (data_f64, 5.5, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_DOUBLE_EQ (data_f64[i], (i + .2) / 5.5);
  }
}

/**
 * @brief Test for tensor_transform orc functions (convert s8 to other type)
 */
TEST (testTensorTransform, orcConvS8)
{
  const guint array_size = 10;
  guint i;

  int8_t data_s8[array_size] = {
    0,
  };

  for (i = 0; i < array_size; i++) {
    data_s8[i] = ((int8_t) (i + 1)) * -1;
  }

  /* convert s8 */
  int8_t res_s8[array_size] = {
    0,
  };

  nns_orc_conv_s8_to_s8 (res_s8, data_s8, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_s8[i], (int8_t) data_s8[i]);
  }

  /* convert u8 */
  uint8_t res_u8[array_size] = {
    0,
  };

  nns_orc_conv_s8_to_u8 (res_u8, data_s8, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_u8[i], (uint8_t) data_s8[i]);
  }

  /* convert s16 */
  int16_t res_s16[array_size] = {
    0,
  };

  nns_orc_conv_s8_to_s16 (res_s16, data_s8, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_s16[i], (int16_t) data_s8[i]);
  }

  /* convert u16 */
  uint16_t res_u16[array_size] = {
    0,
  };

  nns_orc_conv_s8_to_u16 (res_u16, data_s8, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_u16[i], (uint16_t) data_s8[i]);
  }

  /* convert s32 */
  int32_t res_s32[array_size] = {
    0,
  };

  nns_orc_conv_s8_to_s32 (res_s32, data_s8, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_s32[i], (int32_t) data_s8[i]);
  }

  /* convert u32 */
  uint32_t res_u32[array_size] = {
    0,
  };

  nns_orc_conv_s8_to_u32 (res_u32, data_s8, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_u32[i], (uint32_t) data_s8[i]);
  }

  /* convert s64 */
  orc_s64_elem res_s64[array_size] = {
    0,
  };

  nns_orc_conv_s8_to_s64 (res_s64, data_s8, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_s64[i], (int64_t) data_s8[i]);
  }

  /* convert u64 */
  orc_u64_elem res_u64[array_size] = {
    0,
  };

  nns_orc_conv_s8_to_u64 (res_u64, data_s8, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_u64[i], (uint64_t) data_s8[i]);
  }

  /* convert f32 */
  float res_f32[array_size] = {
    0,
  };

  nns_orc_conv_s8_to_f32 (res_f32, data_s8, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_FLOAT_EQ (res_f32[i], (float) data_s8[i]);
  }

  /* convert f64 */
  double res_f64[array_size] = {
    0,
  };

  nns_orc_conv_s8_to_f64 (res_f64, data_s8, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_DOUBLE_EQ (res_f64[i], (double) data_s8[i]);
  }
}

/**
 * @brief Test for tensor_transform orc functions (convert u8 to other type)
 */
TEST (testTensorTransform, orcConvU8)
{
  const guint array_size = 10;
  guint i;

  uint8_t data_u8[array_size] = {
    0,
  };

  for (i = 0; i < array_size; i++) {
    data_u8[i] = G_MAXUINT8 - i;
  }

  /* convert s8 */
  int8_t res_s8[array_size] = {
    0,
  };

  nns_orc_conv_u8_to_s8 (res_s8, data_u8, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_s8[i], (int8_t) data_u8[i]);
  }

  /* convert u8 */
  uint8_t res_u8[array_size] = {
    0,
  };

  nns_orc_conv_u8_to_u8 (res_u8, data_u8, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_u8[i], (uint8_t) data_u8[i]);
  }

  /* convert s16 */
  int16_t res_s16[array_size] = {
    0,
  };

  nns_orc_conv_u8_to_s16 (res_s16, data_u8, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_s16[i], (int16_t) data_u8[i]);
  }

  /* convert u16 */
  uint16_t res_u16[array_size] = {
    0,
  };

  nns_orc_conv_u8_to_u16 (res_u16, data_u8, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_u16[i], (uint16_t) data_u8[i]);
  }

  /* convert s32 */
  int32_t res_s32[array_size] = {
    0,
  };

  nns_orc_conv_u8_to_s32 (res_s32, data_u8, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_s32[i], (int32_t) data_u8[i]);
  }

  /* convert u32 */
  uint32_t res_u32[array_size] = {
    0,
  };

  nns_orc_conv_u8_to_u32 (res_u32, data_u8, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_u32[i], (uint32_t) data_u8[i]);
  }

  /* convert s64 */
  orc_s64_elem res_s64[array_size] = {
    0,
  };

  nns_orc_conv_u8_to_s64 (res_s64, data_u8, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_s64[i], (int64_t) data_u8[i]);
  }

  /* convert u64 */
  orc_u64_elem res_u64[array_size] = {
    0,
  };

  nns_orc_conv_u8_to_u64 (res_u64, data_u8, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_u64[i], (uint64_t) data_u8[i]);
  }

  /* convert f32 */
  float res_f32[array_size] = {
    0,
  };

  nns_orc_conv_u8_to_f32 (res_f32, data_u8, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_FLOAT_EQ (res_f32[i], (float) data_u8[i]);
  }

  /* convert f64 */
  double res_f64[array_size] = {
    0,
  };

  nns_orc_conv_u8_to_f64 (res_f64, data_u8, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_DOUBLE_EQ (res_f64[i], (double) data_u8[i]);
  }
}

/**
 * @brief Test for tensor_transform orc functions (convert s16 to other type)
 */
TEST (testTensorTransform, orcConvS16)
{
  const guint array_size = 10;
  guint i;

  int16_t data_s16[array_size] = {
    0,
  };

  for (i = 0; i < array_size; i++) {
    data_s16[i] = ((int16_t) (i + 1)) * -1;
  }

  /* convert s8 */
  int8_t res_s8[array_size] = {
    0,
  };

  nns_orc_conv_s16_to_s8 (res_s8, data_s16, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_s8[i], (int8_t) data_s16[i]);
  }

  /* convert u8 */
  uint8_t res_u8[array_size] = {
    0,
  };

  nns_orc_conv_s16_to_u8 (res_u8, data_s16, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_u8[i], (uint8_t) data_s16[i]);
  }

  /* convert s16 */
  int16_t res_s16[array_size] = {
    0,
  };

  nns_orc_conv_s16_to_s16 (res_s16, data_s16, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_s16[i], (int16_t) data_s16[i]);
  }

  /* convert u16 */
  uint16_t res_u16[array_size] = {
    0,
  };

  nns_orc_conv_s16_to_u16 (res_u16, data_s16, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_u16[i], (uint16_t) data_s16[i]);
  }

  /* convert s32 */
  int32_t res_s32[array_size] = {
    0,
  };

  nns_orc_conv_s16_to_s32 (res_s32, data_s16, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_s32[i], (int32_t) data_s16[i]);
  }

  /* convert u32 */
  uint32_t res_u32[array_size] = {
    0,
  };

  nns_orc_conv_s16_to_u32 (res_u32, data_s16, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_u32[i], (uint32_t) data_s16[i]);
  }

  /* convert s64 */
  orc_s64_elem res_s64[array_size] = {
    0,
  };

  nns_orc_conv_s16_to_s64 (res_s64, data_s16, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_s64[i], (int64_t) data_s16[i]);
  }

  /* convert u64 */
  orc_u64_elem res_u64[array_size] = {
    0,
  };

  nns_orc_conv_s16_to_u64 (res_u64, data_s16, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_u64[i], (uint64_t) data_s16[i]);
  }

  /* convert f32 */
  float res_f32[array_size] = {
    0,
  };

  nns_orc_conv_s16_to_f32 (res_f32, data_s16, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_FLOAT_EQ (res_f32[i], (float) data_s16[i]);
  }

  /* convert f64 */
  double res_f64[array_size] = {
    0,
  };

  nns_orc_conv_s16_to_f64 (res_f64, data_s16, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_DOUBLE_EQ (res_f64[i], (double) data_s16[i]);
  }
}

/**
 * @brief Test for tensor_transform orc functions (convert u16 to other type)
 */
TEST (testTensorTransform, orcConvU16)
{
  const guint array_size = 10;
  guint i;

  uint16_t data_u16[array_size] = {
    0,
  };

  for (i = 0; i < array_size; i++) {
    data_u16[i] = G_MAXUINT16 - i;
  }

  /* convert s8 */
  int8_t res_s8[array_size] = {
    0,
  };

  nns_orc_conv_u16_to_s8 (res_s8, data_u16, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_s8[i], (int8_t) data_u16[i]);
  }

  /* convert u8 */
  uint8_t res_u8[array_size] = {
    0,
  };

  nns_orc_conv_u16_to_u8 (res_u8, data_u16, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_u8[i], (uint8_t) data_u16[i]);
  }

  /* convert s16 */
  int16_t res_s16[array_size] = {
    0,
  };

  nns_orc_conv_u16_to_s16 (res_s16, data_u16, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_s16[i], (int16_t) data_u16[i]);
  }

  /* convert u16 */
  uint16_t res_u16[array_size] = {
    0,
  };

  nns_orc_conv_u16_to_u16 (res_u16, data_u16, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_u16[i], (uint16_t) data_u16[i]);
  }

  /* convert s32 */
  int32_t res_s32[array_size] = {
    0,
  };

  nns_orc_conv_u16_to_s32 (res_s32, data_u16, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_s32[i], (int32_t) data_u16[i]);
  }

  /* convert u32 */
  uint32_t res_u32[array_size] = {
    0,
  };

  nns_orc_conv_u16_to_u32 (res_u32, data_u16, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_u32[i], (uint32_t) data_u16[i]);
  }

  /* convert s64 */
  orc_s64_elem res_s64[array_size] = {
    0,
  };

  nns_orc_conv_u16_to_s64 (res_s64, data_u16, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_s64[i], (int64_t) data_u16[i]);
  }

  /* convert u64 */
  orc_u64_elem res_u64[array_size] = {
    0,
  };

  nns_orc_conv_u16_to_u64 (res_u64, data_u16, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_u64[i], (uint64_t) data_u16[i]);
  }

  /* convert f32 */
  float res_f32[array_size] = {
    0,
  };

  nns_orc_conv_u16_to_f32 (res_f32, data_u16, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_FLOAT_EQ (res_f32[i], (float) data_u16[i]);
  }

  /* convert f64 */
  double res_f64[array_size] = {
    0,
  };

  nns_orc_conv_u16_to_f64 (res_f64, data_u16, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_DOUBLE_EQ (res_f64[i], (double) data_u16[i]);
  }
}

/**
 * @brief Test for tensor_transform orc functions (convert s32 to other type)
 */
TEST (testTensorTransform, orcConvS32)
{
  const guint array_size = 10;
  guint i;

  int32_t data_s32[array_size] = {
    0,
  };

  for (i = 0; i < array_size; i++) {
    data_s32[i] = ((int32_t) (i + 1)) * -1;
  }

  /* convert s8 */
  int8_t res_s8[array_size] = {
    0,
  };

  nns_orc_conv_s32_to_s8 (res_s8, data_s32, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_s8[i], (int8_t) data_s32[i]);
  }

  /* convert u8 */
  uint8_t res_u8[array_size] = {
    0,
  };

  nns_orc_conv_s32_to_u8 (res_u8, data_s32, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_u8[i], (uint8_t) data_s32[i]);
  }

  /* convert s16 */
  int16_t res_s16[array_size] = {
    0,
  };

  nns_orc_conv_s32_to_s16 (res_s16, data_s32, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_s16[i], (int16_t) data_s32[i]);
  }

  /* convert u16 */
  uint16_t res_u16[array_size] = {
    0,
  };

  nns_orc_conv_s32_to_u16 (res_u16, data_s32, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_u16[i], (uint16_t) data_s32[i]);
  }

  /* convert s32 */
  int32_t res_s32[array_size] = {
    0,
  };

  nns_orc_conv_s32_to_s32 (res_s32, data_s32, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_s32[i], (int32_t) data_s32[i]);
  }

  /* convert u32 */
  uint32_t res_u32[array_size] = {
    0,
  };

  nns_orc_conv_s32_to_u32 (res_u32, data_s32, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_u32[i], (uint32_t) data_s32[i]);
  }

  /* convert s64 */
  orc_s64_elem res_s64[array_size] = {
    0,
  };

  nns_orc_conv_s32_to_s64 (res_s64, data_s32, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_s64[i], (int64_t) data_s32[i]);
  }

  /* convert u64 */
  orc_u64_elem res_u64[array_size] = {
    0,
  };

  nns_orc_conv_s32_to_u64 (res_u64, data_s32, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_u64[i], (uint64_t) data_s32[i]);
  }

  /* convert f32 */
  float res_f32[array_size] = {
    0,
  };

  nns_orc_conv_s32_to_f32 (res_f32, data_s32, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_FLOAT_EQ (res_f32[i], (float) data_s32[i]);
  }

  /* convert f64 */
  double res_f64[array_size] = {
    0,
  };

  nns_orc_conv_s32_to_f64 (res_f64, data_s32, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_DOUBLE_EQ (res_f64[i], (double) data_s32[i]);
  }
}

/**
 * @brief Test for tensor_transform orc functions (convert u32 to other type)
 */
TEST (testTensorTransform, orcConvU32)
{
  const guint array_size = 10;
  guint i;

  uint32_t data_u32[array_size] = {
    0,
  };

  for (i = 0; i < array_size; i++) {
    data_u32[i] = G_MAXUINT32 - i;
  }

  /* convert s8 */
  int8_t res_s8[array_size] = {
    0,
  };

  nns_orc_conv_u32_to_s8 (res_s8, data_u32, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_s8[i], (int8_t) data_u32[i]);
  }

  /* convert u8 */
  uint8_t res_u8[array_size] = {
    0,
  };

  nns_orc_conv_u32_to_u8 (res_u8, data_u32, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_u8[i], (uint8_t) data_u32[i]);
  }

  /* convert s16 */
  int16_t res_s16[array_size] = {
    0,
  };

  nns_orc_conv_u32_to_s16 (res_s16, data_u32, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_s16[i], (int16_t) data_u32[i]);
  }

  /* convert u16 */
  uint16_t res_u16[array_size] = {
    0,
  };

  nns_orc_conv_u32_to_u16 (res_u16, data_u32, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_u16[i], (uint16_t) data_u32[i]);
  }

  /* convert s32 */
  int32_t res_s32[array_size] = {
    0,
  };

  nns_orc_conv_u32_to_s32 (res_s32, data_u32, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_s32[i], (int32_t) data_u32[i]);
  }

  /* convert u32 */
  uint32_t res_u32[array_size] = {
    0,
  };

  nns_orc_conv_u32_to_u32 (res_u32, data_u32, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_u32[i], (uint32_t) data_u32[i]);
  }

  /* convert s64 */
  orc_s64_elem res_s64[array_size] = {
    0,
  };

  nns_orc_conv_u32_to_s64 (res_s64, data_u32, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_s64[i], (int64_t) data_u32[i]);
  }

  /* convert u64 */
  orc_u64_elem res_u64[array_size] = {
    0,
  };

  nns_orc_conv_u32_to_u64 (res_u64, data_u32, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_u64[i], (uint64_t) data_u32[i]);
  }

  /* convert f32 */
  float res_f32[array_size] = {
    0,
  };

  nns_orc_conv_u32_to_f32 (res_f32, data_u32, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_FLOAT_EQ (res_f32[i], (float) ((int32_t) data_u32[i]));
  }

  /* convert f64 */
  double res_f64[array_size] = {
    0,
  };

  nns_orc_conv_u32_to_f64 (res_f64, data_u32, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_DOUBLE_EQ (res_f64[i], (double) ((int32_t) data_u32[i]));
  }
}

/**
 * @brief Test for tensor_transform orc functions (convert s64 to other type)
 */
TEST (testTensorTransform, orcConvS64)
{
  const guint array_size = 10;
  guint i;

  orc_s64_elem data_s64[array_size] = {
    0,
  };

  for (i = 0; i < array_size; i++) {
    data_s64[i] = ((int64_t) (i + 1)) * -1;
  }

  /* convert s8 */
  int8_t res_s8[array_size] = {
    0,
  };

  nns_orc_conv_s64_to_s8 (res_s8, data_s64, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_s8[i], (int8_t) data_s64[i]);
  }

  /* convert u8 */
  uint8_t res_u8[array_size] = {
    0,
  };

  nns_orc_conv_s64_to_u8 (res_u8, data_s64, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_u8[i], (uint8_t) data_s64[i]);
  }

  /* convert s16 */
  int16_t res_s16[array_size] = {
    0,
  };

  nns_orc_conv_s64_to_s16 (res_s16, data_s64, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_s16[i], (int16_t) data_s64[i]);
  }

  /* convert u16 */
  uint16_t res_u16[array_size] = {
    0,
  };

  nns_orc_conv_s64_to_u16 (res_u16, data_s64, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_u16[i], (uint16_t) data_s64[i]);
  }

  /* convert s32 */
  int32_t res_s32[array_size] = {
    0,
  };

  nns_orc_conv_s64_to_s32 (res_s32, data_s64, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_s32[i], (int32_t) data_s64[i]);
  }

  /* convert u32 */
  uint32_t res_u32[array_size] = {
    0,
  };

  nns_orc_conv_s64_to_u32 (res_u32, data_s64, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_u32[i], (uint32_t) data_s64[i]);
  }

  /* convert s64 */
  orc_s64_elem res_s64[array_size] = {
    0,
  };

  nns_orc_conv_s64_to_s64 (res_s64, data_s64, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_s64[i], (int64_t) data_s64[i]);
  }

  /* convert u64 */
  orc_u64_elem res_u64[array_size] = {
    0,
  };

  nns_orc_conv_s64_to_u64 (res_u64, data_s64, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_u64[i], (uint64_t) data_s64[i]);
  }

  /* convert f32 */
  float res_f32[array_size] = {
    0,
  };

  nns_orc_conv_s64_to_f32 (res_f32, data_s64, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_FLOAT_EQ (res_f32[i], (float) data_s64[i]);
  }

  /* convert f64 */
  double res_f64[array_size] = {
    0,
  };

  nns_orc_conv_s64_to_f64 (res_f64, data_s64, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_DOUBLE_EQ (res_f64[i], (double) data_s64[i]);
  }
}

/**
 * @brief Test for tensor_transform orc functions (convert u64 to other type)
 */
TEST (testTensorTransform, orcConvU64)
{
  const guint array_size = 10;
  guint i;

  orc_u64_elem data_u64[array_size] = {
    0,
  };

  for (i = 0; i < array_size; i++) {
    data_u64[i] = G_MAXUINT64 - i;
  }

  /* convert s8 */
  int8_t res_s8[array_size] = {
    0,
  };

  nns_orc_conv_u64_to_s8 (res_s8, data_u64, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_s8[i], (int8_t) data_u64[i]);
  }

  /* convert u8 */
  uint8_t res_u8[array_size] = {
    0,
  };

  nns_orc_conv_u64_to_u8 (res_u8, data_u64, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_u8[i], (uint8_t) data_u64[i]);
  }

  /* convert s16 */
  int16_t res_s16[array_size] = {
    0,
  };

  nns_orc_conv_u64_to_s16 (res_s16, data_u64, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_s16[i], (int16_t) data_u64[i]);
  }

  /* convert u16 */
  uint16_t res_u16[array_size] = {
    0,
  };

  nns_orc_conv_u64_to_u16 (res_u16, data_u64, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_u16[i], (uint16_t) data_u64[i]);
  }

  /* convert s32 */
  int32_t res_s32[array_size] = {
    0,
  };

  nns_orc_conv_u64_to_s32 (res_s32, data_u64, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_s32[i], (int32_t) data_u64[i]);
  }

  /* convert u32 */
  uint32_t res_u32[array_size] = {
    0,
  };

  nns_orc_conv_u64_to_u32 (res_u32, data_u64, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_u32[i], (uint32_t) data_u64[i]);
  }

  /* convert s64 */
  orc_s64_elem res_s64[array_size] = {
    0,
  };

  nns_orc_conv_u64_to_s64 (res_s64, data_u64, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_s64[i], (int64_t) data_u64[i]);
  }

  /* convert u64 */
  orc_u64_elem res_u64[array_size] = {
    0,
  };

  nns_orc_conv_u64_to_u64 (res_u64, data_u64, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_u64[i], (uint64_t) data_u64[i]);
  }

  /* convert f32 */
  float res_f32[array_size] = {
    0,
  };

  nns_orc_conv_u64_to_f32 (res_f32, data_u64, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_FLOAT_EQ (res_f32[i], (float) ((int64_t) data_u64[i]));
  }

  /* convert f64 */
  double res_f64[array_size] = {
    0,
  };

  nns_orc_conv_u64_to_f64 (res_f64, data_u64, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_DOUBLE_EQ (res_f64[i], (double) ((int64_t) data_u64[i]));
  }
}

/**
 * @brief Test for tensor_transform orc functions (convert f32 to other type)
 */
TEST (testTensorTransform, orcConvF32)
{
  const guint array_size = 10;
  guint i;

  float data_f32[array_size] = {
    0,
  };

  for (i = 0; i < array_size; i++) {
    data_f32[i] = (((float) i) + 1.) * -1.;
  }

  /* convert s8 */
  int8_t res_s8[array_size] = {
    0,
  };

  nns_orc_conv_f32_to_s8 (res_s8, data_f32, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_s8[i], (int8_t) data_f32[i]);
  }

  /* convert u8 */
  uint8_t res_u8[array_size] = {
    0,
  };

  nns_orc_conv_f32_to_u8 (res_u8, data_f32, array_size);

  for (i = 0; i < array_size; i++) {
    int8_t val = (int8_t) data_f32[i];
    EXPECT_EQ (res_u8[i], (uint8_t) val);
  }

  /* convert s16 */
  int16_t res_s16[array_size] = {
    0,
  };

  nns_orc_conv_f32_to_s16 (res_s16, data_f32, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_s16[i], (int16_t) data_f32[i]);
  }

  /* convert u16 */
  uint16_t res_u16[array_size] = {
    0,
  };

  nns_orc_conv_f32_to_u16 (res_u16, data_f32, array_size);

  for (i = 0; i < array_size; i++) {
    int16_t val = (int16_t) data_f32[i];
    EXPECT_EQ (res_u16[i], (uint16_t) val);
  }

  /* convert s32 */
  int32_t res_s32[array_size] = {
    0,
  };

  nns_orc_conv_f32_to_s32 (res_s32, data_f32, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_s32[i], (int32_t) data_f32[i]);
  }

  /* convert u32 */
  uint32_t res_u32[array_size] = {
    0,
  };

  nns_orc_conv_f32_to_u32 (res_u32, data_f32, array_size);

  for (i = 0; i < array_size; i++) {
    int32_t val = (int32_t) data_f32[i];
    EXPECT_EQ (res_u32[i], (uint32_t) val);
  }

  /* convert s64 */
  orc_s64_elem res_s64[array_size] = {
    0,
  };

  nns_orc_conv_f32_to_s64 (res_s64, data_f32, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_s64[i], (int64_t) data_f32[i]);
  }

  /* convert u64 */
  orc_u64_elem res_u64[array_size] = {
    0,
  };

  nns_orc_conv_f32_to_u64 (res_u64, data_f32, array_size);

  for (i = 0; i < array_size; i++) {
    int64_t val = (int64_t) data_f32[i];
    EXPECT_EQ (res_u64[i], (uint64_t) val);
  }

  /* convert f32 */
  float res_f32[array_size] = {
    0,
  };

  nns_orc_conv_f32_to_f32 (res_f32, data_f32, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_FLOAT_EQ (res_f32[i], (float) data_f32[i]);
  }

  /* convert f64 */
  double res_f64[array_size] = {
    0,
  };

  nns_orc_conv_f32_to_f64 (res_f64, data_f32, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_DOUBLE_EQ (res_f64[i], (double) data_f32[i]);
  }
}

/**
 * @brief Test for tensor_transform orc functions (convert f64 to other type)
 */
TEST (testTensorTransform, orcConvF64)
{
  const guint array_size = 10;
  guint i;

  double data_f64[array_size] = {
    0,
  };

  for (i = 0; i < array_size; i++) {
    data_f64[i] = (((double) i) + 1.) * -1.;
  }

  /* convert s8 */
  int8_t res_s8[array_size] = {
    0,
  };

  nns_orc_conv_f64_to_s8 (res_s8, data_f64, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_s8[i], (int8_t) data_f64[i]);
  }

  /* convert u8 */
  uint8_t res_u8[array_size] = {
    0,
  };

  nns_orc_conv_f64_to_u8 (res_u8, data_f64, array_size);

  for (i = 0; i < array_size; i++) {
    int8_t val = (int8_t) data_f64[i];
    EXPECT_EQ (res_u8[i], (uint8_t) val);
  }

  /* convert s16 */
  int16_t res_s16[array_size] = {
    0,
  };

  nns_orc_conv_f64_to_s16 (res_s16, data_f64, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_s16[i], (int16_t) data_f64[i]);
  }

  /* convert u16 */
  uint16_t res_u16[array_size] = {
    0,
  };

  nns_orc_conv_f64_to_u16 (res_u16, data_f64, array_size);

  for (i = 0; i < array_size; i++) {
    int16_t val = (int16_t) data_f64[i];
    EXPECT_EQ (res_u16[i], (uint16_t) val);
  }

  /* convert s32 */
  int32_t res_s32[array_size] = {
    0,
  };

  nns_orc_conv_f64_to_s32 (res_s32, data_f64, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_s32[i], (int32_t) data_f64[i]);
  }

  /* convert u32 */
  uint32_t res_u32[array_size] = {
    0,
  };

  nns_orc_conv_f64_to_u32 (res_u32, data_f64, array_size);

  for (i = 0; i < array_size; i++) {
    int32_t val = (int32_t) data_f64[i];
    EXPECT_EQ (res_u32[i], (uint32_t) val);
  }

  /* convert s64 */
  orc_s64_elem res_s64[array_size] = {
    0,
  };

  nns_orc_conv_f64_to_s64 (res_s64, data_f64, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_EQ (res_s64[i], (int64_t) data_f64[i]);
  }

  /* convert u64 */
  orc_u64_elem res_u64[array_size] = {
    0,
  };

  nns_orc_conv_f64_to_u64 (res_u64, data_f64, array_size);

  for (i = 0; i < array_size; i++) {
    int64_t val = (int64_t) data_f64[i];
    EXPECT_EQ (res_u64[i], (uint64_t) val);
  }

  /* convert f32 */
  float res_f32[array_size] = {
    0,
  };

  nns_orc_conv_f64_to_f32 (res_f32, data_f64, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_FLOAT_EQ (res_f32[i], (float) data_f64[i]);
  }

  /* convert f64 */
  double res_f64[array_size] = {
    0,
  };

  nns_orc_conv_f64_to_f64 (res_f64, data_f64, array_size);

  for (i = 0; i < array_size; i++) {
    EXPECT_DOUBLE_EQ (res_f64[i], (double) data_f64[i]);
  }
}

/**
 * @brief Test for tensor_transform orc functions (performance)
 */
TEST (testTensorTransform, orcPerformance)
{
  const guint array_size = 80000;
  guint i;
  gint64 start_ts, stop_ts, diff_loop, diff_orc;
  uint8_t *data_u8 = (uint8_t *) g_malloc0 (sizeof (uint8_t) * array_size);
  float *data_float = (float *) g_malloc0 (sizeof (float) * array_size);
  gboolean ret = true;

  if (!(ret = (data_u8 != NULL)))
    goto error;

  if (!(ret = (data_float != NULL)))
    goto error;

  /* orc add u8 */
  start_ts = g_get_real_time ();
  nns_orc_add_c_u8 (data_u8, 2, array_size);
  stop_ts = g_get_real_time ();

  diff_orc = stop_ts - start_ts;
  _print_log ("add u8 orc: %" G_GINT64_FORMAT, diff_orc);

  for (i = 0; i < array_size; ++i) {
    EXPECT_EQ (data_u8[i], 2);
  }

  /* loop */
  start_ts = g_get_real_time ();
  for (i = 0; i < array_size; ++i) {
    data_u8[i] += 2;
  }
  stop_ts = g_get_real_time ();

  diff_loop = stop_ts - start_ts;
  _print_log ("add u8 loop: %" G_GINT64_FORMAT, diff_loop);

  /* orc mul u8 */
  start_ts = g_get_real_time ();
  nns_orc_mul_c_u8 (data_u8, 2, array_size);
  stop_ts = g_get_real_time ();

  diff_orc = stop_ts - start_ts;
  _print_log ("mul u8 orc: %" G_GINT64_FORMAT, diff_orc);

  for (i = 0; i < array_size; ++i) {
    EXPECT_EQ (data_u8[i], 8);
  }

  /* loop */
  start_ts = g_get_real_time ();
  for (i = 0; i < array_size; ++i) {
    data_u8[i] *= 2;
  }
  stop_ts = g_get_real_time ();

  diff_loop = stop_ts - start_ts;
  _print_log ("mul u8 loop: %" G_GINT64_FORMAT, diff_loop);

  /* orc typecast to float */
  start_ts = g_get_real_time ();
  nns_orc_conv_u8_to_f32 (data_float, data_u8, array_size);
  stop_ts = g_get_real_time ();

  diff_orc = stop_ts - start_ts;
  _print_log ("conv u8 orc: %" G_GINT64_FORMAT, diff_orc);

  for (i = 0; i < array_size; ++i) {
    EXPECT_FLOAT_EQ (data_float[i], 16.);
  }

  /* loop */
  start_ts = g_get_real_time ();
  for (i = 0; i < array_size; ++i) {
    data_float[i] = (float) data_u8[i];
  }
  stop_ts = g_get_real_time ();

  diff_loop = stop_ts - start_ts;
  _print_log ("conv u8 loop: %" G_GINT64_FORMAT, diff_loop);

  /* orc div f32 */
  start_ts = g_get_real_time ();
  nns_orc_div_c_f32 (data_float, 2., array_size);
  stop_ts = g_get_real_time ();

  diff_orc = stop_ts - start_ts;
  _print_log ("div f32 orc: %" G_GINT64_FORMAT, diff_orc);

  for (i = 0; i < array_size; ++i) {
    EXPECT_FLOAT_EQ (data_float[i], 8.);
  }

  /* loop */
  start_ts = g_get_real_time ();
  for (i = 0; i < array_size; ++i) {
    data_float[i] /= 2.;
  }
  stop_ts = g_get_real_time ();

  diff_loop = stop_ts - start_ts;
  _print_log ("div f32 loop: %" G_GINT64_FORMAT, diff_loop);

  /* orc mul f32 */
  start_ts = g_get_real_time ();
  nns_orc_mul_c_f32 (data_float, 2., array_size);
  stop_ts = g_get_real_time ();

  diff_orc = stop_ts - start_ts;
  _print_log ("mul f32 orc: %" G_GINT64_FORMAT, diff_orc);

  for (i = 0; i < array_size; ++i) {
    EXPECT_FLOAT_EQ (data_float[i], 8.);
  }

  /* loop */
  start_ts = g_get_real_time ();
  for (i = 0; i < array_size; ++i) {
    data_float[i] *= 2.;
  }
  stop_ts = g_get_real_time ();

  diff_loop = stop_ts - start_ts;
  _print_log ("mul f32 loop: %" G_GINT64_FORMAT, diff_loop);

  /* orc add f32 */
  start_ts = g_get_real_time ();
  nns_orc_add_c_f32 (data_float, 2., array_size);
  stop_ts = g_get_real_time ();

  diff_orc = stop_ts - start_ts;
  _print_log ("add f32 orc: %" G_GINT64_FORMAT, diff_orc);

  for (i = 0; i < array_size; ++i) {
    EXPECT_FLOAT_EQ (data_float[i], 18.);
  }

  /* loop */
  start_ts = g_get_real_time ();
  for (i = 0; i < array_size; ++i) {
    data_float[i] += 2.;
  }
  stop_ts = g_get_real_time ();

  diff_loop = stop_ts - start_ts;
  _print_log ("add f32 loop: %" G_GINT64_FORMAT, diff_loop);

  /* init data for tc combined */
  for (i = 0; i < array_size; ++i) {
    data_u8[i] = 1;
  }

  /* orc typecast - add - mul */
  start_ts = g_get_real_time ();
  nns_orc_conv_u8_to_f32 (data_float, data_u8, array_size);
  nns_orc_add_c_f32 (data_float, .2, array_size);
  nns_orc_mul_c_f32 (data_float, 1.2, array_size);
  stop_ts = g_get_real_time ();

  diff_orc = stop_ts - start_ts;
  _print_log ("combined orc: %" G_GINT64_FORMAT, diff_orc);

  for (i = 0; i < array_size; ++i) {
    EXPECT_FLOAT_EQ (data_float[i], (1 + .2) * 1.2);
  }

  /* loop */
  start_ts = g_get_real_time ();
  for (i = 0; i < array_size; ++i) {
    data_float[i] = (float) data_u8[i];
    data_float[i] += .2;
    data_float[i] *= 1.2;
  }
  stop_ts = g_get_real_time ();

  diff_loop = stop_ts - start_ts;
  _print_log ("combined loop: %" G_GINT64_FORMAT, diff_loop);

error:
  g_free (data_u8);
  g_free (data_float);

  ASSERT_TRUE (ret);
}
#endif /* HAVE_ORC */

/**
 * @brief caps negotiation with tensor-filter.
 */
TEST_REQUIRE_TFLITE (testTensorTransform, negotiationFilter)
{
  GstHarness *h;
  GstBuffer *in_buf, *out_buf;
  gsize in_size, out_size;
  GstTensorsConfig config;

  const gchar *root_path = g_getenv ("NNSTREAMER_SOURCE_ROOT_PATH");

  /* supposed to run test in build directory */
  if (root_path == NULL)
    root_path = "..";

  g_autofree gchar *test_model = g_build_filename (root_path, "tests",
      "test_models", "models", "mobilenet_v1_1.0_224_quant.tflite", NULL);
  ASSERT_TRUE (g_file_test (test_model, G_FILE_TEST_EXISTS));

  /**
   * tensor-filter information
   * input type uint8 dimension 3:224:224:1
   * output type uint8 dimension 1001:1
   */
  g_autofree gchar *pipeline = g_strdup_printf (
      "tensor_transform mode=typecast option=uint8 ! tensor_filter framework=tensorflow-lite model=%s ! "
      "other/tensors,num_tensors=1,dimensions=(string)\"1001:1:1:1:1\" ! "
      "tensor_transform mode=typecast option=int8",
      test_model);

  h = gst_harness_new_parse (pipeline);
  ASSERT_TRUE (h != NULL);

  /* input tensor info */
  gst_tensors_config_init (&config);
  config.info.num_tensors = 1U;
  config.info.info[0].type = _NNS_UINT32;
  gst_tensor_parse_dimension ("3:224:224", config.info.info[0].dimension);
  config.rate_n = 0;
  config.rate_d = 1;

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));

  /* push buffer (dummy input RGB 224x224, output 1001) */
  in_size = gst_tensors_info_get_size (&config.info, 0);
  out_size = 1001;

  in_buf = gst_harness_create_buffer (h, in_size);
  gst_buffer_memset (in_buf, 0, 0, in_size);
  EXPECT_EQ (gst_harness_push (h, in_buf), GST_FLOW_OK);

  /* get output buffer */
  out_buf = gst_harness_pull (h);
  EXPECT_EQ (gst_buffer_n_memory (out_buf), 1U);
  EXPECT_EQ (gst_buffer_get_size (out_buf), out_size);
  gst_buffer_unref (out_buf);

  gst_harness_teardown (h);
}

/**
 * @brief Test to re-open tf-lite model file in tensor-filter.
 */
TEST_REQUIRE_TFLITE (testTensorFilter, reopenTFlite01)
{
  GstHarness *h;
  GstBuffer *in_buf, *out_buf;
  gsize in_size, out_size;
  GstTensorsConfig config;
  gchar *str_launch_line, *prop_string;

  const gchar *root_path = g_getenv ("NNSTREAMER_SOURCE_ROOT_PATH");
  gchar *test_model;

  /* supposed to run test in build directory */
  if (root_path == NULL)
    root_path = "..";

  test_model = g_build_filename (root_path, "tests", "test_models", "models",
      "mobilenet_v1_1.0_224_quant.tflite", NULL);
  ASSERT_TRUE (g_file_test (test_model, G_FILE_TEST_EXISTS));

  h = gst_harness_new_empty ();
  ASSERT_TRUE (h != NULL);

  str_launch_line = g_strdup_printf (
      "tensor_filter framework=tensorflow-lite model=%s", test_model);
  gst_harness_add_parse (h, str_launch_line);
  g_free (str_launch_line);

  /* input tensor info */
  gst_tensors_config_init (&config);
  config.info.num_tensors = 1U;
  config.info.info[0].type = _NNS_UINT8;
  gst_tensor_parse_dimension ("3:224:224:1", config.info.info[0].dimension);
  config.rate_n = 0;
  config.rate_d = 1;

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));

  /* playing state */
  wait_for_element_state (h->element, GST_STATE_PLAYING);

  /* paused state */
  wait_for_element_state (h->element, GST_STATE_PAUSED);

  /* set same model file */
  gst_harness_set (h, "tensor_filter", "framework", "tensorflow-lite", "model",
      test_model, NULL);

  /* playing state */
  wait_for_element_state (h->element, GST_STATE_PLAYING);

  /* get properties */
  gst_harness_get (h, "tensor_filter", "framework", &prop_string, NULL);
  EXPECT_STREQ (prop_string, "tensorflow-lite");
  g_free (prop_string);

  gst_harness_get (h, "tensor_filter", "model", &prop_string, NULL);
  EXPECT_STREQ (prop_string, test_model);
  g_free (prop_string);

  /* push buffer (dummy input RGB 224x224, output 1001) */
  in_size = 3 * 224 * 224;
  out_size = 1001;

  in_buf = gst_harness_create_buffer (h, in_size);
  gst_buffer_memset (in_buf, 0, 0, in_size);
  EXPECT_EQ (gst_harness_push (h, in_buf), GST_FLOW_OK);

  /* get output buffer */
  out_buf = gst_harness_pull (h);
  EXPECT_EQ (gst_buffer_n_memory (out_buf), 1U);
  EXPECT_EQ (gst_buffer_get_size (out_buf), out_size);
  gst_buffer_unref (out_buf);

  gst_harness_teardown (h);
  g_free (test_model);
}

/**
 * @brief Test to re-open tf-lite model file directly with nnfw struct.
 * @note Every open of a v1 sub-plugin gives a separate instance.
 */
TEST_REQUIRE_TFLITE (testTensorFilter, reopenTFlite02)
{
  const gchar fw_name[] = "tensorflow-lite";
  const GstTensorFilterFramework *fw = nnstreamer_filter_find (fw_name);
  GstTensorFilterProperties *prop = NULL;
  gpointer private_data = NULL;
  gpointer private_data2 = NULL;

  const gchar *root_path = g_getenv ("NNSTREAMER_SOURCE_ROOT_PATH");
  gchar *test_model;

  /* Check if mandatory methods are contained */
  ASSERT_TRUE (fw && fw->open && fw->close);

  /* supposed to run test in build directory */
  if (root_path == NULL)
    root_path = "..";

  test_model = g_build_filename (root_path, "tests", "test_models", "models",
      "mobilenet_v1_1.0_224_quant.tflite", NULL);
  ASSERT_TRUE (g_file_test (test_model, G_FILE_TEST_EXISTS));

  const gchar *model_files[] = {
    test_model,
    NULL,
  };

  /* prepare properties */
  prop = g_new0 (GstTensorFilterProperties, 1);
  ASSERT_TRUE (prop != NULL);

  prop->fwname = fw_name;
  prop->model_files = model_files;
  prop->num_models = 1;

  /* open tf-lite model */
  EXPECT_TRUE (fw->open (prop, &private_data) == 0);

  /* re-open tf-lite model */
  EXPECT_TRUE (fw->open (prop, &private_data2) == 0);
  EXPECT_TRUE (private_data2 != NULL && private_data2 != private_data);

  /* close tf-lite model */
  fw->close (prop, &private_data2);
  fw->close (prop, &private_data);

  g_free (prop);
  g_free (test_model);
}

/**
 * @brief Mock C++ subplugin (tensor_filter_subplugin) to test open/close paths
 *        of the C++ subplugin API wrapper (tensor_filter_support_cc.cc).
 */
class cpp_mock_subplugin : public nnstreamer::tensor_filter_subplugin
{
  public:
  enum throw_point_t {
    THROW_NONE = 0,
    THROW_BEFORE_ACQUIRE,
    THROW_AFTER_ACQUIRE,
    THROW_AFTER_RELEASE,
  };

  static const char *mock_name;
  static cpp_mock_subplugin *registered;
  static guint instances_alive;
  static guint resources_alive;
  static throw_point_t throw_point;

  /** @brief constructor */
  cpp_mock_subplugin ()
  {
    instances_alive++;
  }

  /** @brief destructor */
  ~cpp_mock_subplugin ()
  {
    if (resource_held)
      resources_alive--;
    instances_alive--;
  }

  /** @brief mandatory method */
  tensor_filter_subplugin &getEmptyInstance () override
  {
    return *(new cpp_mock_subplugin ());
  }

  /** @brief mandatory method; acquires a resource and throws at the point set by throw_point */
  void configure_instance (const GstTensorFilterProperties *prop) override
  {
    UNUSED (prop);
    if (throw_point == THROW_BEFORE_ACQUIRE)
      throw std::invalid_argument ("Configuration failure for testing");
    resources_alive++;
    resource_held = true;
    if (throw_point == THROW_AFTER_ACQUIRE)
      throw std::invalid_argument ("Configuration failure for testing");
    if (throw_point == THROW_AFTER_RELEASE) {
      resources_alive--;
      resource_held = false;
      throw std::invalid_argument ("Configuration failure for testing");
    }
  }

  /** @brief mandatory method */
  void invoke (const GstTensorMemory *input, GstTensorMemory *output) override
  {
    UNUSED (input);
    UNUSED (output);
  }

  /** @brief mandatory method */
  void getFrameworkInfo (GstTensorFilterFrameworkInfo &info) override
  {
    info.name = mock_name;
    info.allow_in_place = FALSE;
    info.allocate_in_invoke = FALSE;
    info.run_without_model = TRUE;
    info.verify_model_path = FALSE;
    info.hw_list = nullptr;
    info.num_hw = 0;
  }

  /** @brief mandatory method */
  int getModelInfo (model_info_ops ops, GstTensorsInfo &in_info, GstTensorsInfo &out_info) override
  {
    UNUSED (ops);
    UNUSED (in_info);
    UNUSED (out_info);
    return -ENOENT;
  }

  /** @brief register this mock subplugin */
  static void init ()
  {
    registered = register_subplugin<cpp_mock_subplugin> ();
  }

  /** @brief unregister this mock subplugin */
  static void fini ()
  {
    unregister_subplugin<cpp_mock_subplugin> (registered);
    registered = nullptr;
  }

  private:
  bool resource_held = false;
};

const char *cpp_mock_subplugin::mock_name = "cpp_mock_subplugin";
cpp_mock_subplugin *cpp_mock_subplugin::registered = nullptr;
guint cpp_mock_subplugin::instances_alive = 0;
guint cpp_mock_subplugin::resources_alive = 0;
cpp_mock_subplugin::throw_point_t cpp_mock_subplugin::throw_point
    = cpp_mock_subplugin::THROW_NONE;

/**
 * @brief Test fixture registering/unregistering the mock C++ subplugin.
 */
class testTensorFilterCppSubplugin : public ::testing::Test
{
  protected:
  /** @brief reset counters and register the mock subplugin */
  void SetUp () override
  {
    cpp_mock_subplugin::instances_alive = 0;
    cpp_mock_subplugin::resources_alive = 0;
    cpp_mock_subplugin::throw_point = cpp_mock_subplugin::THROW_NONE;
    cpp_mock_subplugin::init ();
  }

  /** @brief unregister the mock subplugin and verify no instance leaks */
  void TearDown () override
  {
    cpp_mock_subplugin::throw_point = cpp_mock_subplugin::THROW_NONE;
    cpp_mock_subplugin::fini ();
    EXPECT_EQ (cpp_mock_subplugin::instances_alive, 0U);
    EXPECT_EQ (cpp_mock_subplugin::resources_alive, 0U);
  }
};

/**
 * @brief Test that a C++ sub-plugin declaring run_without_model is opened by
 *        the element without a model property.
 * @details This drives cpp_getFrameworkInfo() with no private data, the path
 *          every C++ sub-plugin takes while tensor_filter verifies the model.
 */
TEST_F (testTensorFilterCppSubplugin, elementOpenWithoutModel)
{
  GstElement *filter = gst_element_factory_make ("tensor_filter", NULL);

  ASSERT_TRUE (filter != NULL);
  g_object_set (filter, "framework", cpp_mock_subplugin::mock_name, NULL);

  EXPECT_EQ (gst_element_set_state (filter, GST_STATE_PAUSED), GST_STATE_CHANGE_SUCCESS);
  EXPECT_EQ (cpp_mock_subplugin::resources_alive, 1U);

  gst_element_set_state (filter, GST_STATE_NULL);
  gst_object_unref (filter);
}

/**
 * @brief Test C++ subplugin open: when configure_instance() throws at any
 *        point, repeated open attempts must neither crash nor leak the
 *        spawned instance and the resources it acquired before throwing.
 */
TEST_F (testTensorFilterCppSubplugin, openFailNoLeak_n)
{
  const GstTensorFilterFramework *fw;
  GstTensorFilterProperties prop;
  gpointer private_data;
  guint i;
  const cpp_mock_subplugin::throw_point_t points[] = { cpp_mock_subplugin::THROW_BEFORE_ACQUIRE,
    cpp_mock_subplugin::THROW_AFTER_ACQUIRE, cpp_mock_subplugin::THROW_AFTER_RELEASE };

  fw = nnstreamer_filter_find (cpp_mock_subplugin::mock_name);
  ASSERT_TRUE (fw && fw->open && fw->close);

  memset (&prop, 0, sizeof (prop));
  prop.fwname = cpp_mock_subplugin::mock_name;

  EXPECT_EQ (cpp_mock_subplugin::instances_alive, 1U);

  for (cpp_mock_subplugin::throw_point_t point : points) {
    cpp_mock_subplugin::throw_point = point;
    for (i = 0; i < 100U; i++) {
      private_data = nullptr;
      EXPECT_EQ (fw->open (&prop, &private_data), -EINVAL);
      EXPECT_TRUE (private_data == nullptr);
      ASSERT_EQ (cpp_mock_subplugin::instances_alive, 1U);
      ASSERT_EQ (cpp_mock_subplugin::resources_alive, 0U);
    }
  }
}

/**
 * @brief Test C++ subplugin open/close: on success, the ownership of the
 *        configured instance is transferred to *private_data and the
 *        instance is deleted by close.
 */
TEST_F (testTensorFilterCppSubplugin, openCloseOwnership_p)
{
  const GstTensorFilterFramework *fw;
  GstTensorFilterProperties prop;
  gpointer private_data = nullptr;

  fw = nnstreamer_filter_find (cpp_mock_subplugin::mock_name);
  ASSERT_TRUE (fw && fw->open && fw->close);

  memset (&prop, 0, sizeof (prop));
  prop.fwname = cpp_mock_subplugin::mock_name;

  EXPECT_EQ (cpp_mock_subplugin::instances_alive, 1U);

  EXPECT_EQ (fw->open (&prop, &private_data), 0);
  EXPECT_TRUE (private_data != nullptr);
  EXPECT_EQ (cpp_mock_subplugin::instances_alive, 2U);
  EXPECT_EQ (cpp_mock_subplugin::resources_alive, 1U);

  fw->close (&prop, &private_data);
  EXPECT_EQ (cpp_mock_subplugin::instances_alive, 1U);
  EXPECT_EQ (cpp_mock_subplugin::resources_alive, 0U);
}

/**
 * @brief Number of tensors the async output callback of a test has received.
 */
static guint dispatch_async_received;

/**
 * @brief Async output callback that takes and releases what it is handed.
 */
static int
_dispatch_async_cb (GstTensorMemory *data, GstTensorsInfo *info, void *user_data)
{
  guint i;

  for (i = 0; i < info->num_tensors; i++) {
    if (data[i].data)
      dispatch_async_received++;
    g_clear_pointer (&data[i].data, g_free);
  }

  return 0;
}

/**
 * @brief Async output goes to the registered callback, which owns it.
 */
TEST (testTensorFilterAsync, dispatchToCallback)
{
  GstTensorFilterProperties prop;
  GstTensorMemory output[2];

  memset (&prop, 0, sizeof (prop));
  gst_tensors_info_init (&prop.output_meta);
  prop.output_meta.num_tensors = 2;
  prop.async_callback = _dispatch_async_cb;

  output[0].size = 4;
  output[0].data = g_malloc0 (output[0].size);
  output[1].size = 8;
  output[1].data = g_malloc0 (output[1].size);

  dispatch_async_received = 0;
  nnstreamer_filter_dispatch_output_async (&prop, output);
  EXPECT_EQ (dispatch_async_received, 2U);

  gst_tensors_info_free (&prop.output_meta);
}

/**
 * @brief Async output dispatched with no callback registered, as it is once
 *        tensor-filter has stopped, is released rather than dropped.
 */
TEST (testTensorFilterAsync, dispatchWithoutCallback_n)
{
  GstTensorFilterProperties prop;
  GstTensorMemory output[2];

  memset (&prop, 0, sizeof (prop));
  gst_tensors_info_init (&prop.output_meta);
  prop.output_meta.num_tensors = 2;

  output[0].size = 4;
  output[0].data = g_malloc0 (output[0].size);
  output[1].size = 8;
  output[1].data = g_malloc0 (output[1].size);

  nnstreamer_filter_dispatch_output_async (&prop, output);
  EXPECT_TRUE (output[0].data == NULL);
  EXPECT_TRUE (output[1].data == NULL);

  gst_tensors_info_free (&prop.output_meta);
}

/**
 * @brief Test to reload tf-lite model set_property of model/is-updatable
 */
TEST_REQUIRE_TFLITE (testTensorFilter, reloadTFliteSetProperty)
{
  GstHarness *h;
  GstBuffer *in_buf, *out_buf;
  gsize in_size, out_size;
  GstTensorsConfig config;
  gboolean prop_updatable;
  gchar *str_launch_line, *prop_string;

  const gchar *root_path = g_getenv ("NNSTREAMER_SOURCE_ROOT_PATH");
  gchar *test_model, *test_model2;

  /* supposed to run test in build directory */
  if (root_path == NULL)
    root_path = "..";

  test_model = g_build_filename (root_path, "tests", "test_models", "models",
      "mobilenet_v1_1.0_224_quant.tflite", NULL);
  ASSERT_TRUE (g_file_test (test_model, G_FILE_TEST_EXISTS));

  test_model2 = g_build_filename (root_path, "tests", "test_models", "models",
      "mobilenet_v2_1.0_224_quant.tflite", NULL);
  ASSERT_TRUE (g_file_test (test_model2, G_FILE_TEST_EXISTS));

  h = gst_harness_new_empty ();
  ASSERT_TRUE (h != NULL);

  str_launch_line = g_strdup_printf ("tensor_filter framework=tensorflow-lite "
                                     "is-updatable=true model=%s",
      test_model);
  gst_harness_add_parse (h, str_launch_line);
  g_free (str_launch_line);

  /* input tensor info */
  gst_tensors_config_init (&config);
  config.info.num_tensors = 1U;
  config.info.info[0].type = _NNS_UINT8;
  gst_tensor_parse_dimension ("3:224:224:1", config.info.info[0].dimension);
  config.rate_n = 0;
  config.rate_d = 1;

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));

  /* playing state */
  wait_for_element_state (h->element, GST_STATE_PLAYING);

  /* paused state */
  wait_for_element_state (h->element, GST_STATE_PAUSED);

  /* get properties */
  gst_harness_get (h, "tensor_filter", "framework", &prop_string, NULL);
  EXPECT_STREQ (prop_string, "tensorflow-lite");
  g_free (prop_string);

  gst_harness_get (h, "tensor_filter", "model", &prop_string, NULL);
  EXPECT_STREQ (prop_string, test_model);
  g_free (prop_string);

  gst_harness_get (h, "tensor_filter", "is-updatable", &prop_updatable, NULL);
  EXPECT_TRUE (prop_updatable);

  /* playing state */
  wait_for_element_state (h->element, GST_STATE_PLAYING);

  /* push buffer (dummy input RGB 224x224, output 1001) */
  in_size = 3 * 224 * 224;
  out_size = 1001;

  in_buf = gst_harness_create_buffer (h, in_size);
  gst_buffer_memset (in_buf, 0, 0, in_size);
  EXPECT_EQ (gst_harness_push (h, in_buf), GST_FLOW_OK);

  /* get output buffer */
  out_buf = gst_harness_pull (h);
  EXPECT_EQ (gst_buffer_n_memory (out_buf), 1U);
  EXPECT_EQ (gst_buffer_get_size (out_buf), out_size);
  gst_buffer_unref (out_buf);

  /* set second model file */
  gst_harness_set (h, "tensor_filter", "model", test_model2, NULL);

  gst_harness_get (h, "tensor_filter", "model", &prop_string, NULL);
  EXPECT_STREQ (prop_string, test_model2);
  g_free (prop_string);

  /* push buffer again */
  in_buf = gst_harness_create_buffer (h, in_size);
  gst_buffer_memset (in_buf, 0, 0, in_size);
  EXPECT_EQ (gst_harness_push (h, in_buf), GST_FLOW_OK);

  /* get output buffer */
  out_buf = gst_harness_pull (h);
  EXPECT_EQ (gst_buffer_n_memory (out_buf), 1U);
  EXPECT_EQ (gst_buffer_get_size (out_buf), out_size);
  gst_buffer_unref (out_buf);

  gst_harness_teardown (h);
  g_free (test_model);
  g_free (test_model2);
}

/**
 * @brief Reload the model files in prop the way tensor_filter does.
 */
static int
_reload_model (const GstTensorFilterFramework *fw,
    GstTensorFilterProperties *prop, gpointer private_data)
{
  GstTensorFilterFrameworkEventData data;

  memset (&data, 0, sizeof (data));
  data.model_files = prop->model_files;
  data.num_models = prop->num_models;

  return fw->eventHandler (fw, prop, private_data, RELOAD_MODEL, &data);
}

/**
 * @brief Test to reload tf-lite; model does not exist (negative)
 */
TEST_REQUIRE_TFLITE (testTensorFilter, reloadTFliteModelNotFound_n)
{
  const gchar fw_name[] = "tensorflow-lite";
  const GstTensorFilterFramework *fw = nnstreamer_filter_find (fw_name);
  GstTensorFilterProperties *prop = NULL;
  gpointer private_data = NULL;

  const gchar *root_path = g_getenv ("NNSTREAMER_SOURCE_ROOT_PATH");
  gchar *test_model;

  /* Check if mandatory methods are contained */
  ASSERT_TRUE (fw && fw->open && fw->close && fw->eventHandler);

  /* supposed to run test in build directory */
  if (root_path == NULL)
    root_path = "..";

  test_model = g_build_filename (root_path, "tests", "test_models", "models",
      "mobilenet_v1_1.0_224_quant.tflite", NULL);

  ASSERT_TRUE (g_file_test (test_model, G_FILE_TEST_EXISTS));

  const gchar *model_files[] = {
    test_model,
    NULL,
  };

  /* prepare properties */
  prop = g_new0 (GstTensorFilterProperties, 1);
  ASSERT_TRUE (prop != NULL);

  prop->fwname = fw_name;
  prop->model_files = model_files;
  prop->num_models = 1;

  /* open tf-lite model */
  EXPECT_TRUE (fw->open (prop, &private_data) == 0);

  g_free (test_model);
  test_model = g_build_filename (root_path, "tests", "test_models", "models",
      "mobilenet_v2_1.0_224_quant.tflite", NULL);
  ((gchar **) model_files)[0] = test_model; /* remove const for the test */

  /* reload tf-lite model */
  EXPECT_TRUE (_reload_model (fw, prop, private_data) == 0);

  g_free (test_model);
  test_model = g_build_filename (root_path, "tests", "test_models", "models",
      "model_does_not_exist.tflite", NULL);
  ((gchar **) model_files)[0] = test_model; /* remove const for the test */

  /* reload tf-lite model which does not exist */
  EXPECT_FALSE (_reload_model (fw, prop, private_data) == 0);

  /* close tf-lite model */
  fw->close (prop, &private_data);

  g_free (prop);
  g_free (test_model);
}

/**
 * @brief Test to reload tf-lite; model has wrong dimension (negative)
 */
TEST_REQUIRE_TFLITE (testTensorFilter, reloadTFliteModelWrongDims_n)
{
  const gchar fw_name[] = "tensorflow-lite";
  const GstTensorFilterFramework *fw = nnstreamer_filter_find (fw_name);
  GstTensorFilterProperties *prop = NULL;
  gpointer private_data = NULL;

  const gchar *root_path = g_getenv ("NNSTREAMER_SOURCE_ROOT_PATH");
  gchar *test_model;

  /* Check if mandatory methods are contained */
  ASSERT_TRUE (fw && fw->open && fw->close && fw->eventHandler);

  /* supposed to run test in build directory */
  if (root_path == NULL)
    root_path = "..";

  test_model = g_build_filename (root_path, "tests", "test_models", "models",
      "mobilenet_v1_1.0_224_quant.tflite", NULL);

  ASSERT_TRUE (g_file_test (test_model, G_FILE_TEST_EXISTS));

  const gchar *model_files[] = {
    test_model,
    NULL,
  };

  /* prepare properties */
  prop = g_new0 (GstTensorFilterProperties, 1);
  ASSERT_TRUE (prop != NULL);

  prop->fwname = fw_name;
  prop->model_files = model_files;
  prop->num_models = 1;

  /* open tf-lite model */
  EXPECT_TRUE (fw->open (prop, &private_data) == 0);

  g_free (test_model);
  test_model = g_build_filename (root_path, "tests", "test_models", "models",
      "add.tflite", NULL); /* it has unmatched dimension with mobilenet v1 */
  ((gchar **) model_files)[0] = test_model; /* remove const for the test */

  /* reload tf-lite model with unmatched dims */
  EXPECT_FALSE (_reload_model (fw, prop, private_data) == 0);

  /* close tf-lite model */
  fw->close (prop, &private_data);

  g_free (prop);
  g_free (test_model);
}

/**
 * @brief Test to reload tf-lite; same model does not exist (negative)
 */
TEST_REQUIRE_TFLITE (testTensorFilter, reloadTFliteSameModelNotFound_n)
{
  const gchar fw_name[] = "tensorflow-lite";
  const GstTensorFilterFramework *fw = nnstreamer_filter_find (fw_name);
  GstTensorFilterProperties *prop = NULL;
  gpointer private_data = NULL;

  const gchar *root_path = g_getenv ("NNSTREAMER_SOURCE_ROOT_PATH");
  gchar *test_model;
  gchar *test_model_renamed;

  /* Check if mandatory methods are contained */
  ASSERT_TRUE (fw && fw->open && fw->close && fw->eventHandler);

  /* supposed to run test in build directory */
  if (root_path == NULL)
    root_path = "..";

  test_model = g_build_filename (root_path, "tests", "test_models", "models",
      "mobilenet_v1_1.0_224_quant.tflite", NULL);
  test_model_renamed = g_build_filename (root_path, "tests", "test_models",
      "models", "mobilenet_v1_renamed.tflite", NULL);

  ASSERT_TRUE (g_file_test (test_model, G_FILE_TEST_EXISTS));

  const gchar *model_files[] = {
    test_model,
    NULL,
  };

  /* prepare properties */
  prop = g_new0 (GstTensorFilterProperties, 1);
  ASSERT_TRUE (prop != NULL);

  prop->fwname = fw_name;
  prop->model_files = model_files;
  prop->num_models = 1;

  /* open tf-lite model */
  EXPECT_TRUE (fw->open (prop, &private_data) == 0);

  /* reload tf-lite model again */
  EXPECT_TRUE (_reload_model (fw, prop, private_data) == 0);

  /* rename the model */
  ASSERT_TRUE (g_rename (test_model, test_model_renamed) == 0);

  /* reload tf-lite model which does not exist */
  EXPECT_FALSE (_reload_model (fw, prop, private_data) == 0);

  /* test model rollback */
  ASSERT_TRUE (g_rename (test_model_renamed, test_model) == 0);

  /* close tf-lite model */
  fw->close (prop, &private_data);

  g_free (prop);
  g_free (test_model);
  g_free (test_model_renamed);
}

/**
 * @brief Test to reload tf-lite; same model has wrong dimension (negative)
 */
TEST_REQUIRE_TFLITE (testTensorFilter, reloadTFliteSameModelWrongDims_n)
{
  const gchar fw_name[] = "tensorflow-lite";
  const GstTensorFilterFramework *fw = nnstreamer_filter_find (fw_name);
  GstTensorFilterProperties *prop = NULL;
  gpointer private_data = NULL;

  const gchar *root_path = g_getenv ("NNSTREAMER_SOURCE_ROOT_PATH");
  gchar *test_model;
  gchar *test_model_backup;
  gchar *test_model_renamed;

  /* Check if mandatory methods are contained */
  ASSERT_TRUE (fw && fw->open && fw->close && fw->eventHandler);

  /* supposed to run test in build directory */
  if (root_path == NULL)
    root_path = "..";

  test_model = g_build_filename (root_path, "tests", "test_models", "models",
      "mobilenet_v1_1.0_224_quant.tflite", NULL);
  test_model_backup = g_build_filename (root_path, "tests", "test_models",
      "models", "mobilenet_v1_backup.tflite", NULL);
  test_model_renamed = g_build_filename (
      root_path, "tests", "test_models", "models", "add.tflite", NULL);

  ASSERT_TRUE (g_file_test (test_model, G_FILE_TEST_EXISTS));

  const gchar *model_files[] = {
    test_model,
    NULL,
  };

  /* prepare properties */
  prop = g_new0 (GstTensorFilterProperties, 1);
  ASSERT_TRUE (prop != NULL);

  prop->fwname = fw_name;
  prop->model_files = model_files;
  prop->num_models = 1;

  /* open tf-lite model */
  EXPECT_TRUE (fw->open (prop, &private_data) == 0);

  /* reload tf-lite model again */
  EXPECT_TRUE (_reload_model (fw, prop, private_data) == 0);

  /* rename the model */
  ASSERT_TRUE (g_rename (test_model, test_model_backup) == 0);
  ASSERT_TRUE (g_rename (test_model_renamed, test_model) == 0);

  /* reload tf-lite model with unmatched dims */
  EXPECT_FALSE (_reload_model (fw, prop, private_data) == 0);

  /* test model rollback */
  ASSERT_TRUE (g_rename (test_model, test_model_renamed) == 0);
  ASSERT_TRUE (g_rename (test_model_backup, test_model) == 0);

  /* close tf-lite model */
  fw->close (prop, &private_data);

  g_free (prop);
  g_free (test_model);
  g_free (test_model_backup);
  g_free (test_model_renamed);
}

/**
 * @brief Test framework auto detection option in tensor-filter.
 */
TEST_REQUIRE_TFLITE (testTensorFilter, frameworkAutoExtTFlite01)
{
  gchar *test_model, *str_launch_line;
  GstElement *gstpipe;
  const gchar fw_name[] = "tensorflow-lite";
  GET_MODEL_PATH ("mobilenet_v1_1.0_224_quant.tflite");

  str_launch_line = g_strdup_printf (
      "videotestsrc ! videoconvert ! videoscale ! videorate ! video/x-raw,format=RGB,width=224,height=224 ! tensor_converter ! tensor_filter name=tfilter framework=auto model=%s ! tensor_sink",
      test_model);
  gstpipe = gst_parse_launch (str_launch_line, NULL);
  g_free (str_launch_line);
  EXPECT_TRUE (gstpipe != nullptr);
  TEST_TENSOR_FILTER_AUTO_OPTION_P (gstpipe, fw_name);
  g_free (test_model);
  gst_object_unref (gstpipe);
}

/**
 * @brief Test framework auto detection option in tensor-filter.
 * @details The order of tensor filter options has changed.
 */
TEST_REQUIRE_TFLITE (testTensorFilter, frameworkAutoExtTFlite02)
{
  gchar *test_model, *str_launch_line;
  GstElement *gstpipe;
  const gchar fw_name[] = "tensorflow-lite";
  GET_MODEL_PATH ("mobilenet_v1_1.0_224_quant.tflite");

  str_launch_line = g_strdup_printf (
      "videotestsrc ! videoconvert ! videoscale ! videorate ! video/x-raw,format=RGB,width=224,height=224 ! tensor_converter ! tensor_filter name=tfilter model=%s framework=auto ! tensor_sink",
      test_model);
  gstpipe = gst_parse_launch (str_launch_line, NULL);
  g_free (str_launch_line);
  EXPECT_TRUE (gstpipe != nullptr);
  TEST_TENSOR_FILTER_AUTO_OPTION_P (gstpipe, fw_name);
  g_free (test_model);
  gst_object_unref (gstpipe);
}

/**
 * @brief Test framework auto detection option in tensor-filter.
 * @details Test if options are insensitive to the case
 */
TEST_REQUIRE_TFLITE (testTensorFilter, frameworkAutoExtTFlite03)
{
  gchar *test_model, *str_launch_line;
  GstElement *gstpipe;
  const gchar fw_name[] = "tensorflow-lite";
  GET_MODEL_PATH ("mobilenet_v1_1.0_224_quant.tflite");

  str_launch_line = g_strdup_printf (
      "videotestsrc ! videoconvert ! videoscale ! videorate ! video/x-raw,format=RGB,width=224,height=224 ! tensor_converter ! tensor_filter name=tfilter model=%s framework=AutO ! tensor_sink",
      test_model);
  gstpipe = gst_parse_launch (str_launch_line, NULL);
  g_free (str_launch_line);
  EXPECT_TRUE (gstpipe != nullptr);
  TEST_TENSOR_FILTER_AUTO_OPTION_P (gstpipe, fw_name);
  g_free (test_model);
  gst_object_unref (gstpipe);
}

/**
 * @brief Test framework auto detection option in tensor-filter.
 * @details Negative case when model file does not exist
 */
TEST_REQUIRE_TFLITE (testTensorFilter, frameworkAutoExtTFliteModelNotFound_n)
{
  gchar *test_model, *str_launch_line;
  const gchar *fw_name = NULL;
  const gchar *root_path = g_getenv ("NNSTREAMER_SOURCE_ROOT_PATH");
  GstElement *gstpipe;

  if (root_path == NULL)
    root_path = "..";

  test_model = g_build_filename (
      root_path, "tests", "test_models", "models", "mirage.tflite", NULL);

  str_launch_line = g_strdup_printf (
      "videotestsrc ! videoconvert ! videoscale ! videorate ! video/x-raw,format=RGB,width=224,height=224 ! tensor_converter ! tensor_filter framework=auto model=%s ! tensor_sink",
      test_model);
  gstpipe = gst_parse_launch (str_launch_line, NULL);
  g_free (str_launch_line);
  ASSERT_NE (gstpipe, nullptr);
  TEST_TENSOR_FILTER_AUTO_OPTION_N (gstpipe, fw_name);

  g_free (test_model);
  gst_object_unref (gstpipe);
}

/**
 * @brief Test framework auto detection option in tensor-filter.
 * @details Negative case with not supported extension
 */
TEST_REQUIRE_TFLITE (testTensorFilter, frameworkAutoExtTFliteNotSupportedExt_n)
{
  gchar *test_model, *str_launch_line;
  const gchar *fw_name = NULL;
  GstElement *gstpipe;
  GET_MODEL_PATH ("mobilenet_v1_1.0_224_quant.invalid");

  str_launch_line = g_strdup_printf (
      "videotestsrc ! videoconvert ! videoscale ! videorate ! video/x-raw,format=RGB,width=224,height=224 ! tensor_converter ! tensor_filter framework=auto model=%s ! tensor_sink",
      test_model);
  gstpipe = gst_parse_launch (str_launch_line, NULL);
  g_free (str_launch_line);
  ASSERT_NE (gstpipe, nullptr);
  TEST_TENSOR_FILTER_AUTO_OPTION_N (gstpipe, fw_name);

  g_free (test_model);
  gst_object_unref (gstpipe);
}

/**
 * @brief Test framework auto detection option in tensor-filter.
 * @details Negative case when permission of model file is not given.
 */
TEST_REQUIRE_TFLITE (testTensorFilter, frameworkAutoExtTFliteNoPermission_n)
{
  int ret;
  gchar *test_model, *str_launch_line;
  const gchar *fw_name = NULL;
  GstElement *gstpipe;

  /** If the user is root, skip this test */
  if (geteuid () == 0)
    return;

  GET_MODEL_PATH ("mobilenet_v1_1.0_224_quant.tflite");

  ret = g_chmod (test_model, 0000);
  EXPECT_TRUE (ret == 0);

  str_launch_line = g_strdup_printf (
      "videotestsrc ! videoconvert ! videoscale ! videorate ! video/x-raw,format=RGB,width=224,height=224 ! tensor_converter ! tensor_filter framework=auto model=%s ! tensor_sink",
      test_model);
  gstpipe = gst_parse_launch (str_launch_line, NULL);
  g_free (str_launch_line);
  ASSERT_NE (gstpipe, nullptr);
  TEST_TENSOR_FILTER_AUTO_OPTION_N (gstpipe, fw_name);

  ret = g_chmod (test_model, 0664);
  EXPECT_TRUE (ret == 0);

  g_free (test_model);
  gst_object_unref (gstpipe);
}

/**
 * @brief Test framework auto detection option in tensor-filter.
 * @details Negative case with invalid framework name
 */
TEST_REQUIRE_TFLITE (testTensorFilter, frameworkAutoExtTFliteInvalidFWName_n)
{
  gchar *test_model, *str_launch_line;
  const gchar *fw_name = NULL;
  GET_MODEL_PATH ("mobilenet_v1_1.0_224_quant.tflite");
  GstElement *gstpipe;

  str_launch_line = g_strdup_printf (
      "videotestsrc ! videoconvert ! videoscale ! videorate ! video/x-raw,format=RGB,width=224,height=224 ! tensor_converter ! tensor_filter framework=auta model=%s ! tensor_sink",
      test_model);
  gstpipe = gst_parse_launch (str_launch_line, NULL);
  g_free (str_launch_line);
  ASSERT_NE (gstpipe, nullptr);
  TEST_TENSOR_FILTER_AUTO_OPTION_N (gstpipe, fw_name);

  g_free (test_model);
  gst_object_unref (gstpipe);
}

/**
 * @brief Test framework auto detection option in tensor-filter.
 * @details Negative case with invalid dimension of tensor filter
 */
TEST_REQUIRE_TFLITE (testTensorFilter, frameworkAutoExtTFliteWrongDimension_n)
{
  gchar *test_model, *str_launch_line;
  const gchar *fw_name = "tensorflow-lite";
  GstElement *gstpipe;
  GET_MODEL_PATH ("mobilenet_v1_1.0_224_quant.tflite");

  str_launch_line = g_strdup_printf (
      "videotestsrc ! videoconvert ! videoscale ! videorate ! video/x-raw,format=RGB,width=224,height=224 ! tensor_converter ! tensor_filter name=tfilter framework=auto model=%s input=784:1 ! tensor_sink",
      test_model);
  gstpipe = gst_parse_launch (str_launch_line, NULL);
  g_free (str_launch_line);
  ASSERT_NE (gstpipe, nullptr);
  TEST_TENSOR_FILTER_AUTO_OPTION_N (gstpipe, fw_name);

  g_free (test_model);
  gst_object_unref (gstpipe);
}

/**
 * @brief Test framework auto detection option in tensor-filter.
 * @details Negative case with invalid input type of tensor filter
 */
TEST_REQUIRE_TFLITE (testTensorFilter, frameworkAutoExtTFliteWrongInputType_n)
{
  gchar *test_model, *str_launch_line;
  const gchar *fw_name = "tensorflow-lite";
  GstElement *gstpipe;
  GET_MODEL_PATH ("mobilenet_v1_1.0_224_quant.tflite");

  str_launch_line = g_strdup_printf (
      "videotestsrc ! videoconvert ! videoscale ! videorate ! video/x-raw,format=RGB,width=224,height=224 ! tensor_converter ! tensor_filter name=tfilter framework=auto model=%s  inputtype=float32 ! tensor_sink",
      test_model);
  gstpipe = gst_parse_launch (str_launch_line, NULL);
  g_free (str_launch_line);
  ASSERT_NE (gstpipe, nullptr);
  TEST_TENSOR_FILTER_AUTO_OPTION_N (gstpipe, fw_name);

  g_free (test_model);
  gst_object_unref (gstpipe);
}

/**
 * @brief Test framework auto detection without specifying the option in tensor-filter.
 */
TEST_REQUIRE_TFLITE (testTensorFilter, frameworkAutoNoFw)
{
  gchar *test_model, *str_launch_line;
  GstElement *gstpipe;
  const gchar fw_name[] = "tensorflow-lite";
  GET_MODEL_PATH ("mobilenet_v1_1.0_224_quant.tflite");

  str_launch_line = g_strdup_printf (
      "videotestsrc ! videoconvert ! videoscale ! videorate ! video/x-raw,format=RGB,width=224,height=224 ! tensor_converter ! tensor_filter name=tfilter model=%s ! tensor_sink",
      test_model);
  gstpipe = gst_parse_launch (str_launch_line, NULL);
  g_free (str_launch_line);
  EXPECT_TRUE (gstpipe != nullptr);
  TEST_TENSOR_FILTER_AUTO_OPTION_P (gstpipe, fw_name);
  g_free (test_model);
  gst_object_unref (gstpipe);
}

/**
 * @brief Test framework auto detection option in tensor-filter.
 * @details Negative case when model file does not exist
 */
TEST_REQUIRE_TFLITE (testTensorFilter, frameworkAutoNoFwModelNotFound_n)
{
  gchar *test_model, *str_launch_line;
  const gchar *fw_name = NULL;
  const gchar *root_path = g_getenv ("NNSTREAMER_SOURCE_ROOT_PATH");
  GstElement *gstpipe;

  if (root_path == NULL)
    root_path = "..";

  test_model = g_build_filename (
      root_path, "tests", "test_models", "models", "mirage.tflite", NULL);

  str_launch_line = g_strdup_printf (
      "videotestsrc ! videoconvert ! videoscale ! videorate ! video/x-raw,format=RGB,width=224,height=224 ! tensor_converter ! tensor_filter model=%s ! tensor_sink",
      test_model);
  gstpipe = gst_parse_launch (str_launch_line, NULL);
  g_free (str_launch_line);
  ASSERT_NE (gstpipe, nullptr);
  TEST_TENSOR_FILTER_AUTO_OPTION_N (gstpipe, fw_name);

  g_free (test_model);
  gst_object_unref (gstpipe);
}

/**
 * @brief Test framework auto detection without specifying the option in tensor-filter.
 * @details Negative case with not supported extension
 */
TEST_REQUIRE_TFLITE (testTensorFilter, frameworkAutoNoFwNotSupportedExt_n)
{
  gchar *test_model, *str_launch_line;
  const gchar *fw_name = NULL;
  GstElement *gstpipe;
  GET_MODEL_PATH ("mobilenet_v1_1.0_224_quant.invalid");

  str_launch_line = g_strdup_printf (
      "videotestsrc ! videoconvert ! videoscale ! videorate ! video/x-raw,format=RGB,width=224,height=224 ! tensor_converter ! tensor_filter model=%s ! tensor_sink",
      test_model);
  gstpipe = gst_parse_launch (str_launch_line, NULL);
  g_free (str_launch_line);
  ASSERT_NE (gstpipe, nullptr);
  TEST_TENSOR_FILTER_AUTO_OPTION_N (gstpipe, fw_name);

  g_free (test_model);
  gst_object_unref (gstpipe);
}

/**
 * @brief Test framework auto detection without specifying the option in tensor-filter.
 * @details Negative case when permission of model file is not given.
 */
TEST_REQUIRE_TFLITE (testTensorFilter, frameworkAutoNoFwNoPermission_n)
{
  int ret;
  gchar *test_model, *str_launch_line;
  const gchar *fw_name = NULL;
  GstElement *gstpipe;

  /** If the user is root, skip this test */
  if (geteuid () == 0)
    return;

  GET_MODEL_PATH ("mobilenet_v1_1.0_224_quant.tflite");

  ret = g_chmod (test_model, 0000);
  EXPECT_TRUE (ret == 0);

  str_launch_line = g_strdup_printf (
      "videotestsrc ! videoconvert ! videoscale ! videorate ! video/x-raw,format=RGB,width=224,height=224 ! tensor_converter ! tensor_filter model=%s ! tensor_sink",
      test_model);
  gstpipe = gst_parse_launch (str_launch_line, NULL);
  g_free (str_launch_line);
  ASSERT_NE (gstpipe, nullptr);
  TEST_TENSOR_FILTER_AUTO_OPTION_N (gstpipe, fw_name);

  ret = g_chmod (test_model, 0664);
  EXPECT_TRUE (ret == 0);

  g_free (test_model);
  gst_object_unref (gstpipe);
}

#if !defined(ENABLE_TENSORFLOW_LITE) && !defined(ENABLE_TENSORFLOW2_LITE) \
    && defined(ENABLE_NNFW_RUNTIME)
/**
 * @brief Test framework auto detection option in tensor-filter.
 * @details Check if nnfw (second priority) is detected automatically
 */
TEST (testTensorFilter, frameworkAutoExtTfliteNnfw04)
{
  gchar *test_model, *str_launch_line;
  GstElement *gstpipe;
  const gchar fw_name[] = "nnfw";
  GET_MODEL_PATH ("mobilenet_v1_1.0_224_quant.tflite");

  str_launch_line = g_strdup_printf (
      "videotestsrc ! videoconvert ! videoscale ! videorate ! video/x-raw,format=RGB,width=224,height=224 ! tensor_converter ! tensor_filter name=tfilter framework=auto model=%s ! tensor_sink",
      test_model);
  gstpipe = gst_parse_launch (str_launch_line, NULL);
  g_free (str_launch_line);
  EXPECT_TRUE (gstpipe != nullptr);
  TEST_TENSOR_FILTER_AUTO_OPTION_P (gstpipe, fw_name);
  g_free (test_model);
  gst_object_unref (gstpipe);
}

/**
 * @brief Test framework auto detection without specifying the option in tensor-filter.
 * @details Check if nnfw (second priority) is detected automatically
 */
TEST (testTensorFilter, frameworkAutoWoOptExtTfliteNnfw)
{
  gchar *test_model, *str_launch_line;
  GstElement *gstpipe;
  const gchar fw_name[] = "nnfw";
  GET_MODEL_PATH ("mobilenet_v1_1.0_224_quant.tflite");

  str_launch_line = g_strdup_printf (
      "videotestsrc ! videoconvert ! videoscale ! videorate ! video/x-raw,format=RGB,width=224,height=224 ! tensor_converter ! tensor_filter name=tfilter model=%s ! tensor_sink",
      test_model);
  gstpipe = gst_parse_launch (str_launch_line, NULL);
  g_free (str_launch_line);
  EXPECT_TRUE (gstpipe != nullptr);
  TEST_TENSOR_FILTER_AUTO_OPTION_P (gstpipe, fw_name);
  g_free (test_model);
  gst_object_unref (gstpipe);
}

#endif /* !defined(ENABLE_TENSORFLOW_LTIE) && defined(ENABLE_NNFW_RUNTIME) */

#ifdef ENABLE_TENSORFLOW
/**
 * @brief Test framework auto detection option in tensor-filter.
 * @details Check if tensoflow is detected automatically
 */
TEST (testTensorFilter, frameworkAutoExtPb01)
{
  gchar *test_model, *str_launch_line, *data_path;
  GstElement *gstpipe;
  const gchar fw_name[] = "tensorflow";
  const gchar *root_path = g_getenv ("NNSTREAMER_SOURCE_ROOT_PATH");

  if (root_path == NULL)
    root_path = "..";

  test_model = g_build_filename (
      root_path, "tests", "test_models", "models", "mnist.pb", NULL);
  ASSERT_TRUE (g_file_test (test_model, G_FILE_TEST_EXISTS));
  data_path = g_build_filename (root_path, "tests", "test_models", "data", "9.raw", NULL);
  ASSERT_TRUE (g_file_test (data_path, G_FILE_TEST_EXISTS));

  str_launch_line = g_strdup_printf (
      "filesrc location=%s ! application/octet-stream ! tensor_converter input-dim=784:1 input-type=uint8 ! tensor_transform mode=arithmetic option=typecast:float32,add:-127.5,div:127.5 ! tensor_filter name=tfilter framework=auto model=%s input=784:1 inputtype=float32 inputname=input output=10:1 outputtype=float32 outputname=softmax ! tensor_sink",
      data_path, test_model);
  gstpipe = gst_parse_launch (str_launch_line, NULL);
  g_free (str_launch_line);
  EXPECT_TRUE (gstpipe != nullptr);
  TEST_TENSOR_FILTER_AUTO_OPTION_P (gstpipe, fw_name);
  g_free (test_model);
  gst_object_unref (gstpipe);
  g_free (data_path);
}

/**
 * @brief Test framework auto detection without specifying the option in tensor-filter.
 * @details Check if tensoflow is detected automatically
 */
TEST (testTensorFilter, frameworkAutoWoOptExtPb)
{
  gchar *test_model, *str_launch_line, *data_path;
  GstElement *gstpipe;
  const gchar fw_name[] = "tensorflow";
  const gchar *root_path = g_getenv ("NNSTREAMER_SOURCE_ROOT_PATH");

  if (root_path == NULL)
    root_path = "..";

  test_model = g_build_filename (
      root_path, "tests", "test_models", "models", "mnist.pb", NULL);
  ASSERT_TRUE (g_file_test (test_model, G_FILE_TEST_EXISTS));
  data_path = g_build_filename (root_path, "tests", "test_models", "data", "9.raw", NULL);
  ASSERT_TRUE (g_file_test (data_path, G_FILE_TEST_EXISTS));

  str_launch_line = g_strdup_printf (
      "filesrc location=%s ! application/octet-stream ! tensor_converter input-dim=784:1 input-type=uint8 ! tensor_transform mode=arithmetic option=typecast:float32,add:-127.5,div:127.5 ! tensor_filter name=tfilter model=%s input=784:1 inputtype=float32 inputname=input output=10:1 outputtype=float32 outputname=softmax ! tensor_sink",
      data_path, test_model);
  gstpipe = gst_parse_launch (str_launch_line, NULL);
  g_free (str_launch_line);
  EXPECT_TRUE (gstpipe != nullptr);
  TEST_TENSOR_FILTER_AUTO_OPTION_P (gstpipe, fw_name);
  g_free (test_model);
  gst_object_unref (gstpipe);
  g_free (data_path);
}
#else
/**
 * @brief Test framework auto detection option in tensor-filter.
 * @details Negative case whtn tensorflow is not enabled
 */
TEST (testTensorFilter, frameworkAutoExtPbTfDisabled_n)
{
  gchar *test_model, *str_launch_line, *data_path;
  const gchar *fw_name = NULL;
  const gchar *root_path = g_getenv ("NNSTREAMER_SOURCE_ROOT_PATH");
  GstElement *gstpipe;

  if (root_path == NULL)
    root_path = "..";

  test_model = g_build_filename (
      root_path, "tests", "test_models", "models", "mnist.pb", NULL);
  ASSERT_TRUE (g_file_test (test_model, G_FILE_TEST_EXISTS));
  data_path = g_build_filename (root_path, "tests", "test_models", "data", "9.raw", NULL);
  ASSERT_TRUE (g_file_test (data_path, G_FILE_TEST_EXISTS));

  str_launch_line = g_strdup_printf (
      "filesrc location=%s ! application/octet-stream ! tensor_converter input-dim=784:1 input-type=uint8 ! tensor_transform mode=arithmetic option=typecast:float32,add:-127.5,div:127.5 ! tensor_filter name=tfilter framework=auto model=%s input=784:1 inputtype=float32 inputname=input output=10:1 outputtype=float32 outputname=softmax ! tensor_sink",
      data_path, test_model);
  gstpipe = gst_parse_launch (str_launch_line, NULL);
  g_free (str_launch_line);
  ASSERT_NE (gstpipe, nullptr);
  TEST_TENSOR_FILTER_AUTO_OPTION_N (gstpipe, fw_name);

  g_free (test_model);
  g_free (data_path);
  gst_object_unref (gstpipe);
}

/**
 * @brief Test framework auto detection without specifying the option in tensor-filter.
 * @details Negative case whtn tensorflow is not enabled
 */
TEST (testTensorFilter, frameworkAutoWoOptExtPbTfDisabled_n)
{
  gchar *test_model, *str_launch_line, *data_path;
  const gchar *fw_name = NULL;
  const gchar *root_path = g_getenv ("NNSTREAMER_SOURCE_ROOT_PATH");
  GstElement *gstpipe;

  if (root_path == NULL)
    root_path = "..";

  test_model = g_build_filename (
      root_path, "tests", "test_models", "models", "mnist.pb", NULL);
  ASSERT_TRUE (g_file_test (test_model, G_FILE_TEST_EXISTS));
  data_path = g_build_filename (root_path, "tests", "test_models", "data", "9.raw", NULL);
  ASSERT_TRUE (g_file_test (data_path, G_FILE_TEST_EXISTS));

  str_launch_line = g_strdup_printf (
      "filesrc location=%s ! application/octet-stream ! tensor_converter input-dim=784:1 input-type=uint8 ! tensor_transform mode=arithmetic option=typecast:float32,add:-127.5,div:127.5 ! tensor_filter name=tfilter model=%s input=784:1 inputtype=float32 inputname=input output=10:1 outputtype=float32 outputname=softmax ! tensor_sink",
      data_path, test_model);
  gstpipe = gst_parse_launch (str_launch_line, NULL);
  g_free (str_launch_line);
  ASSERT_NE (gstpipe, nullptr);
  TEST_TENSOR_FILTER_AUTO_OPTION_N (gstpipe, fw_name);

  g_free (test_model);
  g_free (data_path);
  gst_object_unref (gstpipe);
}
#endif /* ENABLE_TENSORFLOW */

#ifdef ENABLE_CAFFE2
/**
 * @brief Test framework auto detection option in tensor-filter.
 * @details Check if caffe2 is detected automatically
 */
TEST (testTensorFilter, frameworkAutoExtPb03)
{
  gchar *test_model, *str_launch_line, *test_model_2, *data_path;
  GstElement *gstpipe;
  const gchar fw_name[] = "caffe2";
  const gchar *root_path = g_getenv ("NNSTREAMER_SOURCE_ROOT_PATH");

  if (root_path == NULL)
    root_path = "..";

  test_model = g_build_filename (
      root_path, "tests", "test_models", "models", "caffe2_init_net.pb", NULL);
  ASSERT_TRUE (g_file_test (test_model, G_FILE_TEST_EXISTS));
  test_model_2 = g_build_filename (root_path, "tests", "test_models", "models",
      "caffe2_predict_net.pb", NULL);
  ASSERT_TRUE (g_file_test (test_model_2, G_FILE_TEST_EXISTS));
  data_path = g_build_filename (root_path, "tests", "test_models", "data", "5", NULL);
  ASSERT_TRUE (g_file_test (data_path, G_FILE_TEST_EXISTS));

  str_launch_line = g_strdup_printf (
      "filesrc location=%s blocksize=-1 ! application/octet-stream ! tensor_converter input-dim=32:32:3:1 input-type=float32 ! tensor_filter name=tfilter framework=caffe2 model=%s,%s inputname=data input=32:32:3:1 inputtype=float32 output=10:1 outputtype=float32 outputname=softmax ! fakesink",
      data_path, test_model, test_model_2);
  gstpipe = gst_parse_launch (str_launch_line, NULL);
  g_free (str_launch_line);
  EXPECT_TRUE (gstpipe != nullptr);
  TEST_TENSOR_FILTER_AUTO_OPTION_P (gstpipe, fw_name);
  g_free (test_model);
  g_free (test_model_2);
  g_free (data_path);
  gst_object_unref (gstpipe);
}

#else
/**
 * @brief Test framework auto detection option in tensor-filter.
 * @details Check if caffe2 is not enabled
 */
TEST (testTensorFilter, frameworkAutoExtPbCaffe2Disabled_n)
{
  gchar *test_model, *str_launch_line, *test_model_2, *data_path;
  const gchar *fw_name = NULL;
  const gchar *root_path = g_getenv ("NNSTREAMER_SOURCE_ROOT_PATH");
  GstElement *gstpipe;

  if (root_path == NULL)
    root_path = "..";

  test_model = g_build_filename (
      root_path, "tests", "test_models", "models", "caffe2_init_net.pb", NULL);
  ASSERT_TRUE (g_file_test (test_model, G_FILE_TEST_EXISTS));
  test_model_2 = g_build_filename (root_path, "tests", "test_models", "models",
      "caffe2_predict_net.pb", NULL);
  ASSERT_TRUE (g_file_test (test_model_2, G_FILE_TEST_EXISTS));
  data_path = g_build_filename (root_path, "tests", "test_models", "data", "5", NULL);
  ASSERT_TRUE (g_file_test (data_path, G_FILE_TEST_EXISTS));

  str_launch_line = g_strdup_printf (
      "filesrc location=%s blocksize=-1 ! application/octet-stream ! tensor_converter input-dim=32:32:3:1 input-type=float32 ! tensor_filter name=tfilter framework=caffe2 model=%s,%s inputname=data input=32:32:3:1 inputtype=float32 output=10:1 outputtype=float32 outputname=softmax ! fakesink",
      data_path, test_model, test_model_2);
  gstpipe = gst_parse_launch (str_launch_line, NULL);
  g_free (str_launch_line);
  ASSERT_NE (gstpipe, nullptr);
  TEST_TENSOR_FILTER_AUTO_OPTION_N (gstpipe, fw_name);

  g_free (test_model);
  g_free (test_model_2);
  g_free (data_path);
  gst_object_unref (gstpipe);
}
#endif /* ENABLE_CAFFE2 */

#ifdef ENABLE_PYTORCH
/**
 * @brief Test framework auto detection option in tensor-filter.
 * @details Check if pytorch is detected automatically
 */
TEST (testTensorFilter, frameworkAutoExtPt01)
{
  gchar *test_model, *str_launch_line, *image_path;
  GstElement *gstpipe;
  const gchar fw_name[] = "pytorch";
  const gchar *root_path = g_getenv ("NNSTREAMER_SOURCE_ROOT_PATH");

  if (root_path == NULL)
    root_path = "..";

  test_model = g_build_filename (
      root_path, "tests", "test_models", "models", "pytorch_lenet5.pt", NULL);
  ASSERT_TRUE (g_file_test (test_model, G_FILE_TEST_EXISTS));
  image_path = g_build_filename (root_path, "tests", "test_models", "data", "9.png", NULL);
  ASSERT_TRUE (g_file_test (image_path, G_FILE_TEST_EXISTS));

  str_launch_line = g_strdup_printf (
      "filesrc location=%s ! pngdec ! videoscale ! imagefreeze ! videoconvert ! video/x-raw,format=GRAY8,framerate=0/1 ! tensor_converter ! tensor_filter name=tfilter framework=auto model=%s input=1:28:28:1 inputtype=uint8 output=10:1:1:1 outputtype=uint8 ! tensor_sink",
      image_path, test_model);
  gstpipe = gst_parse_launch (str_launch_line, NULL);
  g_free (str_launch_line);
  EXPECT_TRUE (gstpipe != nullptr);
  TEST_TENSOR_FILTER_AUTO_OPTION_P (gstpipe, fw_name);
  g_free (test_model);
  g_free (image_path);
  gst_object_unref (gstpipe);
}

/**
 * @brief Test framework auto detection without specifying the option in tensor-filter.
 * @details Check if pytorch is detected automatically
 */
TEST (testTensorFilter, frameworkAutoWoOptExtPt01)
{
  gchar *test_model, *str_launch_line, *image_path;
  GstElement *gstpipe;
  const gchar fw_name[] = "pytorch";
  const gchar *root_path = g_getenv ("NNSTREAMER_SOURCE_ROOT_PATH");

  if (root_path == NULL)
    root_path = "..";

  test_model = g_build_filename (
      root_path, "tests", "test_models", "models", "pytorch_lenet5.pt", NULL);
  ASSERT_TRUE (g_file_test (test_model, G_FILE_TEST_EXISTS));
  image_path = g_build_filename (root_path, "tests", "test_models", "data", "9.png", NULL);
  ASSERT_TRUE (g_file_test (image_path, G_FILE_TEST_EXISTS));

  str_launch_line = g_strdup_printf (
      "filesrc location=%s ! pngdec ! videoscale ! imagefreeze ! videoconvert ! video/x-raw,format=GRAY8,framerate=0/1 ! tensor_converter ! tensor_filter name=tfilter model=%s input=1:28:28:1 inputtype=uint8 output=10:1:1:1 outputtype=uint8 ! tensor_sink",
      image_path, test_model);
  gstpipe = gst_parse_launch (str_launch_line, NULL);
  g_free (str_launch_line);
  EXPECT_TRUE (gstpipe != nullptr);
  TEST_TENSOR_FILTER_AUTO_OPTION_P (gstpipe, fw_name);

  g_free (test_model);
  g_free (image_path);
  gst_object_unref (gstpipe);
}

#else
/**
 * @brief Test framework auto detection option in tensor-filter.
 * @details Check if pytorch is not enabled
 */
TEST (testTensorFilter, frameworkAutoExtPtPytorchDisabled_n)
{
  gchar *test_model, *str_launch_line;
  const gchar *fw_name = NULL;
  const gchar *root_path = g_getenv ("NNSTREAMER_SOURCE_ROOT_PATH");
  GstElement *gstpipe;

  if (root_path == NULL)
    root_path = "..";

  test_model = g_build_filename (
      root_path, "tests", "test_models", "models", "pytorch_lenet5.pt", NULL);
  ASSERT_TRUE (g_file_test (test_model, G_FILE_TEST_EXISTS));
  gchar *image_path
      = g_build_filename (root_path, "tests", "test_models", "data", "9.png", NULL);
  ASSERT_TRUE (g_file_test (image_path, G_FILE_TEST_EXISTS));

  str_launch_line = g_strdup_printf (
      "filesrc location=%s ! pngdec ! videoscale ! imagefreeze ! videoconvert ! video/x-raw,format=GRAY8,framerate=0/1 ! tensor_converter ! tensor_filter framework=auto model=%s input=1:28:28:1 inputtype=uint8 output=10:1:1:1 outputtype=uint8 ! tensor_sink",
      image_path, test_model);
  gstpipe = gst_parse_launch (str_launch_line, NULL);
  g_free (str_launch_line);
  ASSERT_NE (gstpipe, nullptr);
  TEST_TENSOR_FILTER_AUTO_OPTION_N (gstpipe, fw_name);

  g_free (image_path);
  g_free (test_model);
  gst_object_unref (gstpipe);
}

/**
 * @brief Test framework auto detection without specifying the option in tensor-filter.
 * @details Check if pytorch is not enabled
 */
TEST (testTensorFilter, frameworkAutoWoOptExtPtPytorchDisabled_n)
{
  gchar *test_model, *str_launch_line;
  const gchar *fw_name = NULL;
  const gchar *root_path = g_getenv ("NNSTREAMER_SOURCE_ROOT_PATH");
  GstElement *gstpipe;

  if (root_path == NULL)
    root_path = "..";

  test_model = g_build_filename (
      root_path, "tests", "test_models", "models", "pytorch_lenet5.pt", NULL);
  ASSERT_TRUE (g_file_test (test_model, G_FILE_TEST_EXISTS));
  gchar *image_path
      = g_build_filename (root_path, "tests", "test_models", "data", "9.png", NULL);
  ASSERT_TRUE (g_file_test (image_path, G_FILE_TEST_EXISTS));

  str_launch_line = g_strdup_printf (
      "filesrc location=%s ! pngdec ! videoscale ! imagefreeze ! videoconvert ! video/x-raw,format=GRAY8,framerate=0/1 ! tensor_converter ! tensor_filter model=%s input=1:28:28:1 inputtype=uint8 output=10:1:1:1 outputtype=uint8 ! tensor_sink",
      image_path, test_model);
  gstpipe = gst_parse_launch (str_launch_line, NULL);
  g_free (str_launch_line);
  ASSERT_NE (gstpipe, nullptr);
  TEST_TENSOR_FILTER_AUTO_OPTION_N (gstpipe, fw_name);

  g_free (image_path);
  g_free (test_model);
  gst_object_unref (gstpipe);
}
#endif /* ENABLE_PYTORCH */

/**
 * @brief Test for inputranks and outputranks property of the tensor_filter
 * @details Given dimension string, check its rank value.
 */
TEST_REQUIRE_TFLITE (testTensorFilter, propertyRank01)
{
  gchar *str_launch_line;
  GstHarness *hrnss;
  GstElement *filter;
  g_autofree gchar *test_model = NULL;
  const gchar *root_path = g_getenv ("NNSTREAMER_SOURCE_ROOT_PATH");

  /* supposed to run test in build directory */
  if (root_path == NULL)
    root_path = "..";

  test_model = g_build_filename (root_path, "tests", "test_models", "models",
      "mobilenet_v1_1.0_224_quant.tflite", NULL);
  ASSERT_TRUE (g_file_test (test_model, G_FILE_TEST_EXISTS));

  hrnss = gst_harness_new_empty ();
  ASSERT_TRUE (hrnss != NULL);

  str_launch_line = g_strdup_printf ("tensor_filter framework=auto model=%s input=3:224:224 inputtype=uint8 \
      output=1001:1:1:1 outputtype=uint8 ",
      test_model);
  gst_harness_add_parse (hrnss, str_launch_line);
  g_free (str_launch_line);

  filter = gst_harness_find_element (hrnss, "tensor_filter");
  ASSERT_TRUE (filter != NULL);

  /* Check input dimension '3:224:224' */
  gchar *input_dim;
  g_object_get (filter, "input", &input_dim, NULL);
  EXPECT_STREQ (input_dim, "3:224:224");
  g_free (input_dim);

  /* Rank should be 3 since dimension string of the input is explicitly '3:224:224'. */
  gchar *input_ranks;
  g_object_get (filter, "inputranks", &input_ranks, NULL);
  EXPECT_STREQ (input_ranks, "3");
  g_free (input_ranks);

  gchar *output_dim;
  g_object_get (filter, "output", &output_dim, NULL);
  EXPECT_STREQ (output_dim, "1001:1:1:1");
  g_free (output_dim);

  /* Rank should be 4 since dimension string of the output is explicitly '1000:1:1:1'. */
  gchar *output_ranks;
  g_object_get (filter, "outputranks", &output_ranks, NULL);
  EXPECT_STREQ (output_ranks, "4");
  g_free (output_ranks);

  g_object_unref (filter);
  gst_harness_teardown (hrnss);
}

/**
 * @brief Test for inputranks and outputranks property of the tensor_filter
 * @details Given dimension string, check its rank value.
 */
TEST_REQUIRE_TFLITE (testTensorFilter, propertyRank02)
{
  gchar *str_launch_line;
  GstHarness *hrnss;
  GstElement *filter;
  g_autofree gchar *test_model = NULL;
  const gchar *root_path = g_getenv ("NNSTREAMER_SOURCE_ROOT_PATH");

  /* supposed to run test in build directory */
  if (root_path == NULL)
    root_path = "..";

  test_model = g_build_filename (root_path, "tests", "test_models", "models",
      "mobilenet_v1_1.0_224_quant.tflite", NULL);
  ASSERT_TRUE (g_file_test (test_model, G_FILE_TEST_EXISTS));

  hrnss = gst_harness_new_empty ();
  ASSERT_TRUE (hrnss != NULL);

  str_launch_line = g_strdup_printf ("tensor_filter framework=auto model=%s ", test_model);
  gst_harness_add_parse (hrnss, str_launch_line);
  g_free (str_launch_line);

  filter = gst_harness_find_element (hrnss, "tensor_filter");
  ASSERT_TRUE (filter != NULL);

  gchar *input_dim;
  g_object_get (filter, "input", &input_dim, NULL);
  EXPECT_TRUE (gst_tensor_dimension_string_is_equal (input_dim, "3:224:224:1"));
  g_free (input_dim);

  /* Rank should be 4 since input dimension string is not given. */
  gchar *input_ranks;
  g_object_get (filter, "inputranks", &input_ranks, NULL);
  EXPECT_STREQ (input_ranks, "4");
  g_free (input_ranks);

  gchar *output_dim;
  g_object_get (filter, "output", &output_dim, NULL);
  EXPECT_TRUE (gst_tensor_dimension_string_is_equal (output_dim, "1001:1"));
  g_free (output_dim);

  /* Rank should be 2 since output dimension string is not given. */
  gchar *output_ranks;
  g_object_get (filter, "outputranks", &output_ranks, NULL);
  EXPECT_STREQ (output_ranks, "2");
  g_free (output_ranks);

  g_object_unref (filter);
  gst_harness_teardown (hrnss);
}

/**
 * @brief Test for inputranks and outputranks property of the tensor_filter
 * @details Given dimension string, check its rank value.
 */
TEST_REQUIRE_TFLITE (testTensorFilter, propertyRank03_n)
{
  gchar *str_launch_line;
  GstHarness *hrnss;
  GstElement *filter;
  g_autofree gchar *test_model = NULL;
  const gchar *root_path = g_getenv ("NNSTREAMER_SOURCE_ROOT_PATH");

  /* supposed to run test in build directory */
  if (root_path == NULL)
    root_path = "..";

  test_model = g_build_filename (root_path, "tests", "test_models", "models",
      "mobilenet_v1_1.0_224_quant.tflite", NULL);
  ASSERT_TRUE (g_file_test (test_model, G_FILE_TEST_EXISTS));

  hrnss = gst_harness_new_empty ();
  ASSERT_TRUE (hrnss != NULL);

  str_launch_line = g_strdup_printf ("tensor_filter framework=auto model=%s input=3:224:224 inputtype=uint8 \
      output=1001:1 outputtype=uint8 ",
      test_model);
  gst_harness_add_parse (hrnss, str_launch_line);
  g_free (str_launch_line);

  filter = gst_harness_find_element (hrnss, "tensor_filter");
  ASSERT_TRUE (filter != NULL);

  /* The input dimension string should be '3:224:224' since it is given in the pipeline. */
  gchar *input_dim;
  g_object_get (filter, "input", &input_dim, NULL);
  EXPECT_STRNE (input_dim, "3:224:224:1");
  g_free (input_dim);

  /* The input dimension string should be '1001:1' since it is given in the pipeline. */
  gchar *output_dim;
  g_object_get (filter, "output", &output_dim, NULL);
  EXPECT_STRNE (output_dim, "1001:1:1:1");
  g_free (output_dim);

  /* Rank should be 2 since dimension string of the output is explicitly '1000:1:1:1'. */
  gchar *output_ranks;
  g_object_get (filter, "outputranks", &output_ranks, NULL);
  EXPECT_STREQ (output_ranks, "2");
  g_free (output_ranks);

  g_object_unref (filter);
  gst_harness_teardown (hrnss);
}

/**
 * @brief Test for flex tensor in tensor_filter
 */
TEST_REQUIRE_TFLITE (testTensorFilter, flexInvalidBuffer1_n)
{
  GstHarness *h;
  GstBuffer *in_buf;
  GstMemory *mem;
  GstTensorMetaInfo meta;
  GstTensorsInfo info;
  GstCaps *caps;
  gpointer data;
  gsize data_size;
  gchar *pipeline;
  g_autofree gchar *test_model = NULL;

  GET_MODEL_PATH ("mobilenet_v1_1.0_224_quant.tflite");

  h = gst_harness_new_empty ();
  ASSERT_TRUE (h != NULL);

  pipeline = g_strdup_printf ("tensor_filter framework=tensorflow-lite model=%s", test_model);
  gst_harness_add_parse (h, pipeline);
  g_free (pipeline);

  /* set caps (flex-tensor) */
  caps = gst_caps_from_string (GST_TENSORS_FLEX_CAP_DEFAULT);
  gst_caps_set_simple (caps, "framerate", GST_TYPE_FRACTION, 0, 1, NULL);
  gst_harness_set_src_caps (h, caps);

  gst_tensors_info_init (&info);
  info.num_tensors = 2;

  info.info[0].type = _NNS_UINT8;
  gst_tensor_parse_dimension ("3:224:224:1", info.info[0].dimension);
  info.info[1].type = _NNS_UINT8;
  gst_tensor_parse_dimension ("3:8", info.info[1].dimension);

  /* push buffer (invalid number) */
  in_buf = gst_buffer_new ();

  /* 1st mem block */
  gst_tensor_info_convert_to_meta (&info.info[0], &meta);
  data_size = gst_tensor_meta_info_get_header_size (&meta);
  data_size += gst_tensor_meta_info_get_data_size (&meta);

  data = g_malloc0 (data_size);
  gst_tensor_meta_info_update_header (&meta, data);

  mem = gst_memory_new_wrapped (
      (GstMemoryFlags) 0, data, data_size, 0, data_size, data, g_free);
  gst_buffer_append_memory (in_buf, mem);

  /* 2nd mem block (invalid, unnecessary block) */
  gst_tensor_info_convert_to_meta (&info.info[1], &meta);
  data_size = gst_tensor_meta_info_get_header_size (&meta);
  data_size += gst_tensor_meta_info_get_data_size (&meta);

  data = g_malloc0 (data_size);
  gst_tensor_meta_info_update_header (&meta, data);

  mem = gst_memory_new_wrapped (
      (GstMemoryFlags) 0, data, data_size, 0, data_size, data, g_free);
  gst_buffer_append_memory (in_buf, mem);

  EXPECT_NE (gst_harness_push (h, in_buf), GST_FLOW_OK);

  EXPECT_EQ (gst_harness_buffers_received (h), 0U);
  gst_harness_teardown (h);
}

/**
 * @brief Test for flex tensor in tensor_filter
 */
TEST_REQUIRE_TFLITE (testTensorFilter, flexInvalidBuffer2_n)
{
  GstHarness *h;
  GstBuffer *in_buf;
  GstMemory *mem;
  GstTensorMetaInfo meta;
  GstTensorInfo info;
  GstCaps *caps;
  gpointer data;
  gsize data_size;
  gchar *pipeline;
  g_autofree gchar *test_model = NULL;

  GET_MODEL_PATH ("mobilenet_v1_1.0_224_quant.tflite");

  h = gst_harness_new_empty ();
  ASSERT_TRUE (h != NULL);

  pipeline = g_strdup_printf ("tensor_filter framework=tensorflow-lite model=%s", test_model);
  gst_harness_add_parse (h, pipeline);
  g_free (pipeline);

  /* set caps (flex-tensor) */
  caps = gst_caps_from_string (GST_TENSORS_FLEX_CAP_DEFAULT);
  gst_caps_set_simple (caps, "framerate", GST_TYPE_FRACTION, 0, 1, NULL);
  gst_harness_set_src_caps (h, caps);

  gst_tensor_info_init (&info);
  info.type = _NNS_UINT8;
  gst_tensor_parse_dimension ("3:224:224:1", info.dimension);

  /* push buffer (invalid size) */
  in_buf = gst_buffer_new ();

  gst_tensor_info_convert_to_meta (&info, &meta);
  data_size = gst_tensor_meta_info_get_header_size (&meta);
  data_size += gst_tensor_meta_info_get_data_size (&meta) / 2;

  data = g_malloc0 (data_size);
  gst_tensor_meta_info_update_header (&meta, data);

  mem = gst_memory_new_wrapped (
      (GstMemoryFlags) 0, data, data_size, 0, data_size, data, g_free);
  gst_buffer_append_memory (in_buf, mem);

  EXPECT_NE (gst_harness_push (h, in_buf), GST_FLOW_OK);

  EXPECT_EQ (gst_harness_buffers_received (h), 0U);
  gst_harness_teardown (h);
}

/**
 * @brief Test for flex tensor in tensor_filter
 */
TEST_REQUIRE_TFLITE (testTensorFilter, flexToFlex)
{
  GstHarness *h;
  GstBuffer *in_buf, *out_buf;
  GstMemory *mem;
  GstTensorMetaInfo meta;
  GstTensorInfo info;
  GstCaps *caps;
  gpointer data;
  gsize data_size;
  gchar *pipeline;
  g_autofree gchar *test_model = NULL;
  guint received;

  GET_MODEL_PATH ("mobilenet_v1_1.0_224_quant.tflite");

  h = gst_harness_new_empty ();
  ASSERT_TRUE (h != NULL);

  pipeline = g_strdup_printf ("tensor_filter framework=tensorflow-lite model=%s", test_model);
  gst_harness_add_parse (h, pipeline);
  g_free (pipeline);

  /* set caps (flex-tensor) */
  caps = gst_caps_from_string (GST_TENSORS_FLEX_CAP_DEFAULT);
  gst_caps_set_simple (caps, "framerate", GST_TYPE_FRACTION, 0, 1, NULL);

  gst_harness_set_src_caps (h, gst_caps_copy (caps));
  gst_harness_set_sink_caps (h, caps);

  gst_tensor_info_init (&info);
  info.type = _NNS_UINT8;
  gst_tensor_parse_dimension ("3:224:224:1", info.dimension);

  /* push buffer (uint8, 3:224:224:1) */
  in_buf = gst_buffer_new ();

  gst_tensor_info_convert_to_meta (&info, &meta);
  data_size = gst_tensor_meta_info_get_header_size (&meta);
  data_size += gst_tensor_meta_info_get_data_size (&meta);

  data = g_malloc0 (data_size);
  gst_tensor_meta_info_update_header (&meta, data);

  mem = gst_memory_new_wrapped (
      (GstMemoryFlags) 0, data, data_size, 0, data_size, data, g_free);
  gst_buffer_append_memory (in_buf, mem);

  EXPECT_EQ (gst_harness_push (h, in_buf), GST_FLOW_OK);

  /* wait for output buffer */
  received = _harness_wait_for_output_buffer (h, 1U);
  EXPECT_EQ (received, 1U);

  /* get output buffer (uint8, 1001:1) */
  if (received) {
    out_buf = gst_harness_pull (h);
    EXPECT_EQ (gst_buffer_n_memory (out_buf), 1U);

    mem = gst_buffer_peek_memory (out_buf, 0);
    gst_tensor_meta_info_parse_memory (&meta, mem);

    EXPECT_EQ (meta.type, _NNS_UINT8);
    EXPECT_EQ (meta.dimension[0], 1001U);
    EXPECT_EQ (meta.dimension[1], 1U);
    EXPECT_EQ ((media_type) meta.media_type, _NNS_TENSOR);

    data_size = gst_tensor_meta_info_get_header_size (&meta);
    data_size += gst_tensor_meta_info_get_data_size (&meta);

    EXPECT_EQ (gst_buffer_get_size (out_buf), data_size);
    gst_buffer_unref (out_buf);
  }

  gst_harness_teardown (h);
}

#if defined(ENABLE_PROTOBUF) && defined(ENABLE_FLATBUF)
/**
 * @brief Test for flatbuf, flexbuf and protobuf (tensors -> serialized buf -> tensors)
 */
TEST (testStreamBuffers, tensorsNormal)
{
  const gchar *mode_name[3] = { "flatbuf", "flexbuf", "protobuf" };
  GstBuffer *dec_out_buf = NULL, *conv_out_buf = NULL;
  GstTensorsConfig config, check_config;
  GstMemory *mem;
  GstTensorMemory input[NNS_TENSOR_SIZE_LIMIT];
  GstMapInfo info;
  guint mode_idx, i, j;
  const GstTensorDecoderDef *fb_dec;
  const NNStreamerExternalConverter *fb_conv;

  for (mode_idx = 0; mode_idx < 3; mode_idx++) {
    /** Find converter and decoder subplugins */
    fb_dec = nnstreamer_decoder_find (mode_name[mode_idx]);
    fb_conv = nnstreamer_converter_find (mode_name[mode_idx]);
    ASSERT_TRUE (fb_dec);
    ASSERT_TRUE (fb_conv);

    /** Prepare input */
    gst_tensors_config_init (&config);
    gst_tensors_config_init (&check_config);
    config.rate_n = 0;
    config.rate_d = 1;
    config.info.num_tensors = 2;

    config.info.info[0].type = _NNS_INT32;
    gst_tensor_parse_dimension ("3:4:2:2", config.info.info[0].dimension);
    config.info.info[1].name = g_strdup ("2nd_tensor");
    config.info.info[1].type = _NNS_INT32;
    gst_tensor_parse_dimension ("3:4:2:2", config.info.info[1].dimension);

    for (i = 0; i < config.info.num_tensors; i++) {
      input[i].size = gst_tensors_info_get_size (&config.info, i);
      input[i].data = g_malloc0 (input[0].size);
      memcpy (input[i].data, aggr_test_frames[i], input[i].size);
    }

    /** Decode tensors to serialized buffers */
    dec_out_buf = gst_buffer_new ();
    fb_dec->decode (NULL, &config, input, dec_out_buf);

    for (i = 0; i < config.info.num_tensors; i++) {
      g_free (input[i].data);
    }

    EXPECT_TRUE (dec_out_buf != NULL);
    EXPECT_EQ (gst_buffer_n_memory (dec_out_buf), 1U);

    /** Convert flatbuf to tensors */
    conv_out_buf = fb_conv->convert (dec_out_buf, &check_config, NULL);
    EXPECT_EQ (gst_buffer_n_memory (conv_out_buf), 2U);

    /** Check tensors config. */
    EXPECT_TRUE (check_config.info.info[0].name == NULL);
    EXPECT_STREQ ("2nd_tensor", check_config.info.info[1].name);
    EXPECT_TRUE (gst_tensors_config_is_equal (&config, &check_config));
    /** Check data */
    for (i = 0; i < config.info.num_tensors; i++) {
      mem = gst_buffer_peek_memory (conv_out_buf, i);
      ASSERT_TRUE (gst_memory_map (mem, &info, GST_MAP_READ));
      for (j = 0; j < 48; j++)
        EXPECT_EQ (((gint *) info.data)[j], aggr_test_frames[i][j]);
      gst_memory_unmap (mem, &info);
    }

    gst_tensors_config_free (&config);
    gst_tensors_config_free (&check_config);
    gst_buffer_unref (dec_out_buf);
    gst_buffer_unref (conv_out_buf);
  }
}

/**
 * @brief Test for decoder subplugins with invalid parameter
 */
TEST (testDecoderSubplugins, flatbufInvalidParam0_n)
{
  const gchar *mode_name = "flatbuf";
  GstBuffer *dec_out_buf = NULL;
  GstTensorMemory input[NNS_TENSOR_SIZE_LIMIT];
  const GstTensorDecoderDef *fb_dec;

  /** Find decoder subplugins */
  fb_dec = nnstreamer_decoder_find (mode_name);
  ASSERT_TRUE (fb_dec);

  dec_out_buf = gst_buffer_new ();
  EXPECT_EQ (GST_FLOW_ERROR, fb_dec->decode (NULL, NULL, input, dec_out_buf));

  gst_buffer_unref (dec_out_buf);
}

/**
 * @brief Test for decoder subplugins with invalid parameter
 */
TEST (testDecoderSubplugins, flatbufInvalidParam1_n)
{
  const gchar *mode_name = "flatbuf";
  GstBuffer *dec_out_buf = NULL;
  GstTensorsConfig config;
  const GstTensorDecoderDef *fb_dec;

  /** Find  decoder subplugins */
  fb_dec = nnstreamer_decoder_find (mode_name);
  ASSERT_TRUE (fb_dec);

  gst_tensors_config_init (&config);
  dec_out_buf = gst_buffer_new ();
  EXPECT_EQ (GST_FLOW_ERROR, fb_dec->decode (NULL, &config, NULL, dec_out_buf));

  gst_tensors_config_free (&config);
  gst_buffer_unref (dec_out_buf);
}

/**
 * @brief Test for decoder subplugins with invalid parameter
 */
TEST (testDecoderSubplugins, flatbufInvalidParam2_n)
{
  const gchar *mode_name = "flatbuf";
  GstTensorsConfig config;
  GstTensorMemory input[NNS_TENSOR_SIZE_LIMIT];
  const GstTensorDecoderDef *fb_dec;

  /** Find  decoder subplugins */
  fb_dec = nnstreamer_decoder_find (mode_name);
  ASSERT_TRUE (fb_dec);

  gst_tensors_config_init (&config);
  EXPECT_EQ (GST_FLOW_ERROR, fb_dec->decode (NULL, &config, input, NULL));
}

/**
 * @brief Test for converter subplugins with invalid parameter
 */
TEST (testConverterSubplugins, flatbufInvalidParam0_n)
{
  const gchar *mode_name = "flatbuf";
  GstBuffer *conv_out_buf = NULL;
  GstTensorsConfig config;
  const NNStreamerExternalConverter *fb_conv;

  /** Find converter subplugins */
  fb_conv = nnstreamer_converter_find (mode_name);
  ASSERT_TRUE (fb_conv);

  gst_tensors_config_init (&config);
  conv_out_buf = fb_conv->convert (NULL, &config, NULL);

  EXPECT_TRUE (NULL == conv_out_buf);
  gst_tensors_config_free (&config);
}

/**
 * @brief Test for converter subplugins with invalid parameter
 */
TEST (testConverterSubplugins, flatbufInvalidParam1_n)
{
  const gchar *mode_name = "flatbuf";
  GstBuffer *in_buf = NULL, *conv_out_buf = NULL;
  GstTensorsConfig config;
  const NNStreamerExternalConverter *fb_conv;

  /** Find converter subplugins */
  fb_conv = nnstreamer_converter_find (mode_name);
  ASSERT_TRUE (fb_conv);

  /** Prepare input */
  gst_tensors_config_init (&config);
  in_buf = gst_buffer_new ();
  conv_out_buf = fb_conv->convert (in_buf, NULL, NULL);

  EXPECT_TRUE (NULL == conv_out_buf);
  gst_tensors_config_free (&config);
  gst_buffer_unref (in_buf);
}

/**
 * @brief Test for decoder subplugins with invalid parameter
 */
TEST (testDecoderSubplugins, protobufInvalidParam0_n)
{
  const gchar *mode_name = "protobuf";
  GstBuffer *dec_out_buf = NULL;
  GstTensorMemory input[NNS_TENSOR_SIZE_LIMIT];
  const GstTensorDecoderDef *pb_dec;

  /** Find decoder subplugins */
  pb_dec = nnstreamer_decoder_find (mode_name);
  ASSERT_TRUE (pb_dec);

  dec_out_buf = gst_buffer_new ();
  EXPECT_EQ (GST_FLOW_ERROR, pb_dec->decode (NULL, NULL, input, dec_out_buf));

  gst_buffer_unref (dec_out_buf);
}

/**
 * @brief Test for decoder subplugins with invalid parameter
 */
TEST (testDecoderSubplugins, protobufInvalidParam1_n)
{
  const gchar *mode_name = "protobuf";
  GstBuffer *dec_out_buf = NULL;
  GstTensorsConfig config;
  const GstTensorDecoderDef *pb_dec;

  /** Find  decoder subplugins */
  pb_dec = nnstreamer_decoder_find (mode_name);
  ASSERT_TRUE (pb_dec);

  gst_tensors_config_init (&config);
  dec_out_buf = gst_buffer_new ();
  EXPECT_EQ (GST_FLOW_ERROR, pb_dec->decode (NULL, &config, NULL, dec_out_buf));

  gst_tensors_config_free (&config);
  gst_buffer_unref (dec_out_buf);
}

/**
 * @brief Test for decoder subplugins with invalid parameter
 */
TEST (testDecoderSubplugins, protobufInvalidParam2_n)
{
  const gchar *mode_name = "protobuf";
  GstTensorsConfig config;
  GstTensorMemory input[NNS_TENSOR_SIZE_LIMIT];
  const GstTensorDecoderDef *pb_dec;

  /** Find  decoder subplugins */
  pb_dec = nnstreamer_decoder_find (mode_name);
  ASSERT_TRUE (pb_dec);

  gst_tensors_config_init (&config);
  EXPECT_EQ (GST_FLOW_ERROR, pb_dec->decode (NULL, &config, input, NULL));
}

/**
 * @brief Test for converter subplugins with invalid parameter
 */
TEST (testConverterSubplugins, protobufInvalidParam0_n)
{
  const gchar *mode_name = "protobuf";
  GstBuffer *conv_out_buf = NULL;
  GstTensorsConfig config;
  const NNStreamerExternalConverter *pb_conv;

  /** Find converter subplugins */
  pb_conv = nnstreamer_converter_find (mode_name);
  ASSERT_TRUE (pb_conv);

  gst_tensors_config_init (&config);
  conv_out_buf = pb_conv->convert (NULL, &config, NULL);

  EXPECT_TRUE (NULL == conv_out_buf);
  gst_tensors_config_free (&config);
}

/**
 * @brief Test for converter subplugins with invalid parameter
 */
TEST (testConverterSubplugins, protobufInvalidParam1_n)
{
  const gchar *mode_name = "protobuf";
  GstBuffer *in_buf = NULL, *conv_out_buf = NULL;
  GstTensorsConfig config;
  const NNStreamerExternalConverter *pb_conv;

  /** Find converter subplugins */
  pb_conv = nnstreamer_converter_find (mode_name);
  ASSERT_TRUE (pb_conv);

  gst_tensors_config_init (&config);
  in_buf = gst_buffer_new ();
  conv_out_buf = pb_conv->convert (in_buf, NULL, NULL);

  EXPECT_TRUE (NULL == conv_out_buf);
  gst_tensors_config_free (&config);
  gst_buffer_unref (in_buf);
}

/**
 * @brief Test for decoder subplugins with invalid parameter
 */
TEST (testDecoderSubplugins, flexbufInvalidParam0_n)
{
  const gchar *mode_name = "flexbuf";
  GstBuffer *dec_out_buf = NULL;
  GstTensorMemory input[NNS_TENSOR_SIZE_LIMIT];
  const GstTensorDecoderDef *flx_dec;

  /** Find decoder subplugins */
  flx_dec = nnstreamer_decoder_find (mode_name);
  ASSERT_TRUE (flx_dec);

  dec_out_buf = gst_buffer_new ();
  EXPECT_EQ (GST_FLOW_ERROR, flx_dec->decode (NULL, NULL, input, dec_out_buf));

  gst_buffer_unref (dec_out_buf);
}

/**
 * @brief Test for decoder subplugins with invalid parameter
 */
TEST (testDecoderSubplugins, flexbufInvalidParam1_n)
{
  const gchar *mode_name = "flexbuf";
  GstBuffer *dec_out_buf = NULL;
  GstTensorsConfig config;
  const GstTensorDecoderDef *flx_dec;

  /** Find  decoder subplugins */
  flx_dec = nnstreamer_decoder_find (mode_name);
  ASSERT_TRUE (flx_dec);

  gst_tensors_config_init (&config);

  dec_out_buf = gst_buffer_new ();
  EXPECT_EQ (GST_FLOW_ERROR, flx_dec->decode (NULL, &config, NULL, dec_out_buf));

  gst_tensors_config_free (&config);
  gst_buffer_unref (dec_out_buf);
}

/**
 * @brief Test for decoder subplugins with invalid parameter
 */
TEST (testDecoderSubplugins, flexbufInvalidParam2_n)
{
  const gchar *mode_name = "flexbuf";
  GstTensorsConfig config;
  GstTensorMemory input[NNS_TENSOR_SIZE_LIMIT];
  const GstTensorDecoderDef *flx_dec;

  /** Find  decoder subplugins */
  flx_dec = nnstreamer_decoder_find (mode_name);
  ASSERT_TRUE (flx_dec);

  gst_tensors_config_init (&config);
  EXPECT_EQ (GST_FLOW_ERROR, flx_dec->decode (NULL, &config, input, NULL));
}

/**
 * @brief Test for converter subplugins with invalid parameter
 */
TEST (testConverterSubplugins, flexbufInvalidParam0_n)
{
  const gchar *mode_name = "flexbuf";
  GstBuffer *conv_out_buf = NULL;
  GstTensorsConfig config;
  const NNStreamerExternalConverter *flx_conv;

  /** Find converter subplugins */
  flx_conv = nnstreamer_converter_find (mode_name);
  ASSERT_TRUE (flx_conv);

  gst_tensors_config_init (&config);
  conv_out_buf = flx_conv->convert (NULL, &config, NULL);

  EXPECT_TRUE (NULL == conv_out_buf);
  gst_tensors_config_free (&config);
}

/**
 * @brief Test for converter subplugins with invalid parameter
 */
TEST (testConverterSubplugins, flexbufInvalidParam1_n)
{
  const gchar *mode_name = "flexbuf";
  GstBuffer *in_buf = NULL, *conv_out_buf = NULL;
  GstTensorsConfig config;
  const NNStreamerExternalConverter *flx_conv;

  /** Find converter subplugins */
  flx_conv = nnstreamer_converter_find (mode_name);
  ASSERT_TRUE (flx_conv);

  gst_tensors_config_init (&config);
  in_buf = gst_buffer_new ();
  conv_out_buf = flx_conv->convert (in_buf, NULL, NULL);

  EXPECT_TRUE (NULL == conv_out_buf);
  gst_tensors_config_free (&config);
  gst_buffer_unref (in_buf);
}
#endif /** ENABLE_FLATBUF && ENABLE_PROTOBUF */

/**
 * @brief Data structure for tensor-crop test.
 */
typedef struct {
  GstHarness *crop;
  GstHarness *raw;
  GstHarness *info;
  GstHarness *raw_q;
  GstHarness *info_q;

  GstTensorInfo raw_info;
  tensor_format raw_format;
  guint received;
  gpointer raw_data;
  gsize raw_size;
  GstClockTime ts_raw;
  tensor_type info_type;
  gpointer info_data;
  guint info_num;
  gsize info_size;
  GstClockTime ts_info;
} crop_test_data_s;

/**
 * @brief Initialize tensor-crop test data.
 * After calling this function, you should set raw-pad caps.
 */
static void
_crop_test_init (crop_test_data_s *crop_test)
{
  GstPad *raw_sink, *info_sink, *raw_src, *info_src;
  GstCaps *caps;

  crop_test->crop = gst_harness_new_with_padnames ("tensor_crop", NULL, "src");
  crop_test->raw = gst_harness_new_with_element (crop_test->crop->element, "raw", NULL);
  crop_test->info = gst_harness_new_with_element (crop_test->crop->element, "info", NULL);
  crop_test->raw_q = gst_harness_new ("queue");
  crop_test->info_q = gst_harness_new ("queue");

  raw_sink = GST_PAD_PEER (crop_test->raw->srcpad);
  info_sink = GST_PAD_PEER (crop_test->info->srcpad);
  raw_src = GST_PAD_PEER (crop_test->raw_q->sinkpad);
  info_src = GST_PAD_PEER (crop_test->info_q->sinkpad);

  gst_pad_unlink (crop_test->raw->srcpad, raw_sink);
  gst_pad_unlink (crop_test->info->srcpad, info_sink);
  gst_pad_unlink (raw_src, crop_test->raw_q->sinkpad);
  gst_pad_unlink (info_src, crop_test->info_q->sinkpad);
  gst_pad_link (raw_src, raw_sink);
  gst_pad_link (info_src, info_sink);

  /* caps for crop info (flex tensor) */
  caps = gst_caps_from_string (GST_TENSORS_FLEX_CAP_DEFAULT);
  gst_caps_set_simple (caps, "framerate", GST_TYPE_FRACTION, 0, 1, NULL);
  gst_harness_set_src_caps (crop_test->info_q, caps);

  gst_tensor_info_init (&crop_test->raw_info);
  crop_test->raw_format = _NNS_TENSOR_FORMAT_STATIC;
  crop_test->received = 0;
  crop_test->raw_data = NULL;
  crop_test->raw_size = 0;
  crop_test->ts_raw = GST_CLOCK_TIME_NONE;
  crop_test->info_type = _NNS_END;
  crop_test->info_data = NULL;
  crop_test->info_num = 0;
  crop_test->info_size = 0;
  crop_test->ts_info = GST_CLOCK_TIME_NONE;
}

/**
 * @brief Free tensor-crop test data.
 */
static void
_crop_test_free (crop_test_data_s *crop_test)
{
  gst_harness_teardown (crop_test->raw);
  gst_harness_teardown (crop_test->info);
  gst_harness_teardown (crop_test->raw_q);
  gst_harness_teardown (crop_test->info_q);
  gst_harness_teardown (crop_test->crop);

  g_free (crop_test->raw_data);
  g_free (crop_test->info_data);
  gst_tensor_info_free (&crop_test->raw_info);
}

/**
 * @brief Macro to push raw buffer to tensor_crop.
 */
#define _crop_test_push_raw_buffer(ctd, ts)                                           \
  do {                                                                                \
    GstBuffer *rb = gst_buffer_new ();                                                \
    GstMemory *mem;                                                                   \
    mem = gst_memory_new_wrapped (GST_MEMORY_FLAG_READONLY, (ctd)->raw_data,          \
        (ctd)->raw_size, 0, (ctd)->raw_size, NULL, NULL);                             \
    if ((ctd)->raw_format == _NNS_TENSOR_FORMAT_FLEXIBLE) {                           \
      GstTensorMetaInfo meta;                                                         \
      gst_tensor_info_convert_to_meta (&(ctd)->raw_info, &meta);                      \
      gst_buffer_append_memory (rb, gst_tensor_meta_info_append_header (&meta, mem)); \
      gst_memory_unref (mem);                                                         \
    } else {                                                                          \
      gst_buffer_append_memory (rb, mem);                                             \
    }                                                                                 \
    if ((ts) != GST_CLOCK_TIME_NONE)                                                  \
      GST_BUFFER_TIMESTAMP (rb) = (ts);                                               \
    EXPECT_EQ (gst_harness_push ((ctd)->raw_q, rb), GST_FLOW_OK);                     \
  } while (0)

/**
 * @brief Macro to push info buffer to tensor_crop.
 */
#define _crop_test_push_info_buffer(ctd, ts)                                        \
  do {                                                                              \
    GstBuffer *ib = gst_buffer_new ();                                              \
    GstMemory *mem;                                                                 \
    GstTensorMetaInfo meta;                                                         \
    gst_tensor_meta_info_init (&meta);                                              \
    meta.type = (ctd)->info_type;                                                   \
    meta.dimension[0] = 4U;                                                         \
    meta.dimension[1] = (ctd)->info_num;                                            \
    meta.format = _NNS_TENSOR_FORMAT_FLEXIBLE;                                      \
    mem = gst_memory_new_wrapped (GST_MEMORY_FLAG_READONLY, (ctd)->info_data,       \
        (ctd)->info_size, 0, (ctd)->info_size, NULL, NULL);                         \
    gst_buffer_append_memory (ib, gst_tensor_meta_info_append_header (&meta, mem)); \
    gst_memory_unref (mem);                                                         \
    if ((ts) != GST_CLOCK_TIME_NONE)                                                \
      GST_BUFFER_TIMESTAMP (ib) = (ts);                                             \
    EXPECT_EQ (gst_harness_push ((ctd)->info_q, ib), GST_FLOW_OK);                  \
  } while (0)

/**
 * @brief Set the raw-pad caps of tensor_crop.
 */
static void
_crop_test_set_raw_caps (crop_test_data_s *crop_test)
{
  GstTensorsConfig config;

  gst_tensors_config_init (&config);
  config.info.num_tensors = 1;
  config.info.info[0] = crop_test->raw_info;
  config.info.format = crop_test->raw_format;
  config.rate_n = 0;
  config.rate_d = 1;

  gst_harness_set_src_caps (crop_test->raw_q, gst_tensors_caps_from_config (&config));
}

/**
 * @brief Push a buffer of two memories to the given pad.
 */
static void
_crop_test_push_two_memories (GstHarness *h, gsize first, gsize second)
{
  GstBuffer *buf = gst_buffer_new ();

  gst_buffer_append_memory (buf, gst_allocator_alloc (NULL, first, NULL));
  gst_buffer_append_memory (buf, gst_allocator_alloc (NULL, second, NULL));
  /* an element that sniffs a header must not branch on uninitialised bytes */
  gst_buffer_memset (buf, 0, 0, gst_buffer_get_size (buf));

  EXPECT_EQ (gst_harness_push (h, buf), GST_FLOW_OK);
}

/**
 * @brief Release the mapping of a memory from _crop_test_new_guarded_memory().
 */
static void
_crop_test_unmap_guarded (gpointer base)
{
  munmap (base, 2 * (gsize) sysconf (_SC_PAGESIZE));
}

/**
 * @brief Create a memory of @a size bytes that is followed by an unreadable page.
 * @details Reading a single byte past the memory faults, which turns an
 *          out-of-bounds read into a deterministic failure without valgrind.
 *          When @a src is not NULL, @a size bytes are copied into the memory.
 * @note @a size cannot exceed the page size, the memory ends on a page boundary.
 * @return The memory, or NULL when the guarded mapping is not available.
 */
static GstMemory *
_crop_test_new_guarded_memory (gsize size, const void *src)
{
  const gsize page = (gsize) sysconf (_SC_PAGESIZE);
  guint8 *base;

  if (size > page)
    return NULL;

  base = (guint8 *) mmap (NULL, 2 * page, PROT_READ | PROT_WRITE,
      MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (base == MAP_FAILED)
    return NULL;

  if (src != NULL)
    memcpy (base + page - size, src, size);

  if (mprotect (base + page, page, PROT_NONE) != 0) {
    munmap (base, 2 * page);
    return NULL;
  }

  return gst_memory_new_wrapped (GST_MEMORY_FLAG_READONLY, base + page - size,
      size, 0, size, base, _crop_test_unmap_guarded);
}

/**
 * @brief Push a buffer whose first memory is followed by an unreadable page.
 * @return TRUE if the guarded memory could be built; a push that is refused is
 *         reported by the expectation below, which names the flow return.
 */
static gboolean
_crop_test_push_guarded_memory (GstHarness *h, gsize size)
{
  GstBuffer *buf;
  GstFlowReturn ret;
  gpointer filler;
  GstMemory *mem = _crop_test_new_guarded_memory (size, NULL);

  if (!mem)
    return FALSE;

  buf = gst_buffer_new ();
  gst_buffer_append_memory (buf, mem);
  /**
   * The second memory keeps gst_tensor_buffer_from_config() from re-splitting.
   * It is zeroed because an element that sniffs a header must not branch on
   * uninitialised bytes; the guarded one is an anonymous mapping, so the kernel
   * has already zeroed it, and it is read-only anyway.
   */
  filler = g_malloc0 (size);
  gst_buffer_append_memory (buf, gst_memory_new_wrapped ((GstMemoryFlags) 0,
                                     filler, size, 0, size, filler, g_free));

  ret = gst_harness_push (h, buf);
  EXPECT_EQ (ret, GST_FLOW_OK) << gst_flow_get_name (ret);
  return TRUE;
}

/**
 * @brief Push an info buffer carrying a flex tensor of the given dimension.
 */
static void
_crop_test_push_info_dimension (crop_test_data_s *crop_test, guint d0, guint d1)
{
  GstBuffer *buf = gst_buffer_new ();
  GstMemory *mem;
  GstTensorMetaInfo meta;

  gst_tensor_meta_info_init (&meta);
  meta.type = crop_test->info_type;
  meta.dimension[0] = d0;
  meta.dimension[1] = d1;
  meta.format = _NNS_TENSOR_FORMAT_FLEXIBLE;

  mem = gst_memory_new_wrapped (GST_MEMORY_FLAG_READONLY, crop_test->info_data,
      crop_test->info_size, 0, crop_test->info_size, NULL, NULL);
  gst_buffer_append_memory (buf, gst_tensor_meta_info_append_header (&meta, mem));
  gst_memory_unref (mem);

  EXPECT_EQ (gst_harness_push (crop_test->info_q, buf), GST_FLOW_OK);
}

/**
 * @brief Push raw and info buffer to tensor_crop.
 */
static void
_crop_test_push_buffer (crop_test_data_s *crop_test)
{
  _crop_test_set_raw_caps (crop_test);

  /* push raw buffer */
  _crop_test_push_raw_buffer (crop_test, crop_test->ts_raw);

  /* push info buffer (default mode region [x, y, w, h] * num) */
  _crop_test_push_info_buffer (crop_test, crop_test->ts_info);

  /* wait for output buffer */
  crop_test->received
      = _harness_wait_for_output_buffer (crop_test->crop, (crop_test->received + 1));
}

/**
 * @brief Internal function to check cropped buffer.
 * raw buffer uint32 [1, 2, ..., 40] dimension 1:10:4:1
 * info buffer uint32 [3, 0, 3, 1] [2, 1, 7, 2]
 */
static void
_crop_test_compare_res1 (crop_test_data_s *crop_test)
{
  GstBuffer *out_buf;
  GstMemory *mem;
  GstMapInfo map;
  GstTensorMetaInfo meta;
  gsize hsize;
  guint i;
  guint *cropped;

  out_buf = gst_harness_pull (crop_test->crop);
  ASSERT_EQ (gst_buffer_n_memory (out_buf), 2U);

  /* 1st cropped data [3, 0, 3, 1] */
  mem = gst_buffer_peek_memory (out_buf, 0);
  ASSERT_TRUE (gst_memory_map (mem, &map, GST_MAP_READ));

  gst_tensor_meta_info_parse_header (&meta, map.data);
  EXPECT_EQ (meta.type, _NNS_UINT32);
  EXPECT_EQ (meta.dimension[0], 1U);
  EXPECT_EQ (meta.dimension[1], 3U);
  EXPECT_EQ (meta.dimension[2], 1U);

  hsize = gst_tensor_meta_info_get_header_size (&meta);
  cropped = (guint *) (map.data + hsize);
  /* expected [4, 5, 6] */
  EXPECT_EQ (map.size - hsize, sizeof (guint) * 3U);
  EXPECT_EQ (cropped[0], 4U);
  EXPECT_EQ (cropped[1], 5U);
  EXPECT_EQ (cropped[2], 6U);

  gst_memory_unmap (mem, &map);

  /* 2nd cropped data [2, 1, 7, 2] */
  mem = gst_buffer_peek_memory (out_buf, 1);
  ASSERT_TRUE (gst_memory_map (mem, &map, GST_MAP_READ));

  gst_tensor_meta_info_parse_header (&meta, map.data);
  EXPECT_EQ (meta.dimension[0], 1U);
  EXPECT_EQ (meta.dimension[1], 7U);
  EXPECT_EQ (meta.dimension[2], 2U);

  hsize = gst_tensor_meta_info_get_header_size (&meta);
  cropped = (guint *) (map.data + hsize);
  /* expected [13, 14, ..., 19, 23, 24, ..., 29] */
  EXPECT_EQ (map.size - hsize, sizeof (guint) * 14U);
  for (i = 0; i < 2; i++) {
    EXPECT_EQ (cropped[0 + 7 * i], 3U + (10U * (i + 1)));
    EXPECT_EQ (cropped[1 + 7 * i], 4U + (10U * (i + 1)));
    EXPECT_EQ (cropped[2 + 7 * i], 5U + (10U * (i + 1)));
    EXPECT_EQ (cropped[3 + 7 * i], 6U + (10U * (i + 1)));
    EXPECT_EQ (cropped[4 + 7 * i], 7U + (10U * (i + 1)));
    EXPECT_EQ (cropped[5 + 7 * i], 8U + (10U * (i + 1)));
    EXPECT_EQ (cropped[6 + 7 * i], 9U + (10U * (i + 1)));
  }

  gst_memory_unmap (mem, &map);
  gst_buffer_unref (out_buf);
}

/**
 * @brief Internal function to check cropped buffer.
 * raw buffer uint32 [1, 2, ..., 40] dimension 2:5:4:1
 * info buffer uint32 [2, 0, 3, 1] [1, 1, 5, 2]
 */
static void
_crop_test_compare_res2 (crop_test_data_s *crop_test)
{
  GstBuffer *out_buf;
  GstMemory *mem;
  GstMapInfo map;
  GstTensorMetaInfo meta;
  gsize hsize;
  guint i;
  guint *cropped;

  out_buf = gst_harness_pull (crop_test->crop);
  ASSERT_EQ (gst_buffer_n_memory (out_buf), 2U);

  /* 1st cropped data [2, 0, 3, 1] */
  mem = gst_buffer_peek_memory (out_buf, 0);
  ASSERT_TRUE (gst_memory_map (mem, &map, GST_MAP_READ));

  gst_tensor_meta_info_parse_header (&meta, map.data);
  EXPECT_EQ (meta.type, _NNS_UINT32);
  EXPECT_EQ (meta.dimension[0], 2U);
  EXPECT_EQ (meta.dimension[1], 3U);
  EXPECT_EQ (meta.dimension[2], 1U);

  hsize = gst_tensor_meta_info_get_header_size (&meta);
  cropped = (guint *) (map.data + hsize);
  /* expected [5, 6, 7, ..., 10] */
  EXPECT_EQ (map.size - hsize, sizeof (guint) * 6U);
  EXPECT_EQ (cropped[0], 5U);
  EXPECT_EQ (cropped[1], 6U);
  EXPECT_EQ (cropped[2], 7U);
  EXPECT_EQ (cropped[3], 8U);
  EXPECT_EQ (cropped[4], 9U);
  EXPECT_EQ (cropped[5], 10U);

  gst_memory_unmap (mem, &map);

  /* 2nd cropped data [1, 1, 5, 2] -> [1, 1, 4, 2] */
  mem = gst_buffer_peek_memory (out_buf, 1);
  ASSERT_TRUE (gst_memory_map (mem, &map, GST_MAP_READ));

  gst_tensor_meta_info_parse_header (&meta, map.data);
  EXPECT_EQ (meta.dimension[0], 2U);
  EXPECT_EQ (meta.dimension[1], 4U);
  EXPECT_EQ (meta.dimension[2], 2U);

  hsize = gst_tensor_meta_info_get_header_size (&meta);
  cropped = (guint *) (map.data + hsize);
  /* expected [13, 14, ..., 20, 23, 24, ..., 30] */
  EXPECT_EQ (map.size - hsize, sizeof (guint) * 16U);
  for (i = 0; i < 2; i++) {
    EXPECT_EQ (cropped[0 + 8 * i], 3U + (10U * (i + 1)));
    EXPECT_EQ (cropped[1 + 8 * i], 4U + (10U * (i + 1)));
    EXPECT_EQ (cropped[2 + 8 * i], 5U + (10U * (i + 1)));
    EXPECT_EQ (cropped[3 + 8 * i], 6U + (10U * (i + 1)));
    EXPECT_EQ (cropped[4 + 8 * i], 7U + (10U * (i + 1)));
    EXPECT_EQ (cropped[5 + 8 * i], 8U + (10U * (i + 1)));
    EXPECT_EQ (cropped[6 + 8 * i], 9U + (10U * (i + 1)));
    EXPECT_EQ (cropped[7 + 8 * i], 10U + (10U * (i + 1)));
  }

  gst_memory_unmap (mem, &map);
  gst_buffer_unref (out_buf);
}

/**
 * @brief Test for tensor_crop, cropping raw data with crop info.
 */
TEST (testTensorCrop, cropTensor)
{
  crop_test_data_s crop_test;
  guint i;
  guint *_data, *_info;

  _crop_test_init (&crop_test);

  /* prepare test data */
  crop_test.raw_info.type = _NNS_UINT32;

  crop_test.raw_size = sizeof (guint) * 40U;
  crop_test.raw_data = g_malloc0 (crop_test.raw_size);
  _data = (guint *) crop_test.raw_data;

  for (i = 0; i < 40; i++)
    _data[i] = i + 1;

  crop_test.info_type = _NNS_UINT32;
  crop_test.info_size = sizeof (guint) * 8U;
  crop_test.info_num = 2U;
  crop_test.info_data = g_malloc0 (crop_test.info_size);
  _info = (guint *) crop_test.info_data;

  /* crop info (1 ch / [3, 0, 3, 1] [2, 1, 7, 2]) */
  _info[0] = 3U;
  _info[1] = 0U;
  _info[2] = 3U;
  _info[3] = 1U;
  _info[4] = 2U;
  _info[5] = 1U;
  _info[6] = 7U;
  _info[7] = 2U;

  gst_tensor_parse_dimension ("1:10:4:1", crop_test.raw_info.dimension);
  _crop_test_push_buffer (&crop_test);
  EXPECT_EQ (crop_test.received, 1U);

  if (crop_test.received > 0)
    _crop_test_compare_res1 (&crop_test);

  /* crop info (2 ch / [2, 0, 3, 1] [1, 1, 5, 2]) */
  _info[0] = 2U;
  _info[1] = 0U;
  _info[2] = 3U;
  _info[3] = 1U;
  _info[4] = 1U;
  _info[5] = 1U;
  _info[6] = 5U;
  _info[7] = 2U;

  gst_tensor_parse_dimension ("2:5:4:1", crop_test.raw_info.dimension);
  _crop_test_push_buffer (&crop_test);
  EXPECT_EQ (crop_test.received, 2U);

  if (crop_test.received > 1)
    _crop_test_compare_res2 (&crop_test);

  _crop_test_free (&crop_test);
}

/**
 * @brief Test for tensor_crop, invalid property name.
 */
TEST (testTensorCrop, invalidProperty_n)
{
  crop_test_data_s crop_test;
  gboolean value_bool, res_bool;
  gchar *value_str = NULL;

  _crop_test_init (&crop_test);

  g_object_get (crop_test.crop->element, "silent", &value_bool, NULL);
  g_object_set (crop_test.crop->element, "silent", !value_bool, NULL);
  g_object_get (crop_test.crop->element, "silent", &res_bool, NULL);
  EXPECT_EQ (res_bool, !value_bool);

  g_object_set (crop_test.crop->element, "invalid-prop", &value_str, NULL);
  EXPECT_FALSE (value_str != NULL);

  _crop_test_free (&crop_test);
}

/**
 * @brief Test for tensor_crop, seek event is not available.
 */
TEST (testTensorCrop, eventSeek_n)
{
  crop_test_data_s crop_test;
  GstEvent *event;

  _crop_test_init (&crop_test);

  event = gst_event_new_seek (1, GST_FORMAT_TIME, GST_SEEK_FLAG_FLUSH,
      GST_SEEK_TYPE_SET, 0, GST_SEEK_TYPE_SET, 2 * GST_SECOND);
  EXPECT_FALSE (gst_harness_push_upstream_event (crop_test.crop, event));

  _crop_test_free (&crop_test);
}

/**
 * @brief Test for tensor_crop, push invalid raw buffer.
 */
TEST (testTensorCrop, rawInvalidSize_n)
{
  crop_test_data_s crop_test;

  _crop_test_init (&crop_test);

  crop_test.raw_info.type = _NNS_UINT32;
  gst_tensor_parse_dimension ("20:1:1:1", crop_test.raw_info.dimension);

  crop_test.raw_size = sizeof (guint) * 10U;
  crop_test.raw_data = g_malloc0 (crop_test.raw_size);

  crop_test.info_type = _NNS_UINT16;
  crop_test.info_size = gst_tensor_get_element_size (crop_test.info_type) * 8U;
  crop_test.info_num = 2U;
  crop_test.info_data = g_malloc0 (crop_test.info_size);

  /* raw buffer has invalid size */
  _crop_test_push_buffer (&crop_test);
  EXPECT_EQ (crop_test.received, 0U);

  _crop_test_free (&crop_test);
}

/**
 * @brief Test for tensor_crop, push invalid info buffer.
 */
TEST (testTensorCrop, infoInvalidSize_n)
{
  crop_test_data_s crop_test;

  _crop_test_init (&crop_test);

  crop_test.raw_info.type = _NNS_UINT32;
  gst_tensor_parse_dimension ("10:1:1:1", crop_test.raw_info.dimension);

  crop_test.raw_size = sizeof (guint) * 10U;
  crop_test.raw_data = g_malloc0 (crop_test.raw_size);

  crop_test.info_type = _NNS_INT8;
  crop_test.info_size = gst_tensor_get_element_size (crop_test.info_type) * 7U;
  crop_test.info_num = 2U;
  crop_test.info_data = g_malloc0 (crop_test.info_size);

  /* info buffer has invalid size */
  _crop_test_push_buffer (&crop_test);
  EXPECT_EQ (crop_test.received, 0U);

  _crop_test_free (&crop_test);
}

/**
 * @brief Test for tensor_crop, push delayed raw buffer.
 */
TEST (testTensorCrop, rawDelayed_n)
{
  crop_test_data_s crop_test;
  gint lateness;
  guint i;
  guint *_data;
  guint8 *_info;

  _crop_test_init (&crop_test);

  /* set lateness 300ms */
  g_object_set (crop_test.crop->element, "lateness", 300, NULL);
  g_object_get (crop_test.crop->element, "lateness", &lateness, NULL);
  EXPECT_EQ (lateness, 300);

  crop_test.raw_format = _NNS_TENSOR_FORMAT_FLEXIBLE;
  crop_test.raw_info.type = _NNS_UINT32;
  gst_tensor_parse_dimension ("1:10:4:1", crop_test.raw_info.dimension);

  crop_test.raw_size = sizeof (guint) * 40U;
  crop_test.raw_data = g_malloc0 (crop_test.raw_size);
  _data = (guint *) crop_test.raw_data;

  crop_test.info_type = _NNS_UINT8;
  crop_test.info_size = gst_tensor_get_element_size (crop_test.info_type) * 8U;
  crop_test.info_num = 2U;
  crop_test.info_data = g_malloc0 (crop_test.info_size);
  _info = (guint8 *) crop_test.info_data;

  /* crop info (1 ch / [3, 0, 3, 1] [2, 1, 7, 2]) */
  _info[0] = 3U;
  _info[1] = 0U;
  _info[2] = 3U;
  _info[3] = 1U;
  _info[4] = 2U;
  _info[5] = 1U;
  _info[6] = 7U;
  _info[7] = 2U;

  /* delayed raw buffer */
  crop_test.ts_raw = 10U * GST_MSECOND;
  crop_test.ts_info = 400U * GST_MSECOND;

  /* raw buffer is dropped, no result buffer. */
  _crop_test_push_buffer (&crop_test);
  EXPECT_EQ (crop_test.received, 0U);

  /* fill raw buffer and push valid buffer */
  for (i = 0; i < 40; i++)
    _data[i] = i + 1;

  _crop_test_push_raw_buffer (&crop_test, 300U * GST_MSECOND);

  crop_test.received = _harness_wait_for_output_buffer (crop_test.crop, 1U);
  EXPECT_EQ (crop_test.received, 1U);

  if (crop_test.received > 0)
    _crop_test_compare_res1 (&crop_test);

  _crop_test_free (&crop_test);
}

/**
 * @brief Test for tensor_crop, push delayed info buffer.
 */
TEST (testTensorCrop, infoDelayed_n)
{
  crop_test_data_s crop_test;
  gint lateness;
  guint i;
  guint *_data;
  guint8 *_info;

  _crop_test_init (&crop_test);

  /* set lateness 100ms */
  g_object_set (crop_test.crop->element, "lateness", 100, NULL);
  g_object_get (crop_test.crop->element, "lateness", &lateness, NULL);
  EXPECT_EQ (lateness, 100);

  crop_test.raw_info.type = _NNS_UINT32;
  gst_tensor_parse_dimension ("2:5:4:1", crop_test.raw_info.dimension);

  crop_test.raw_size = sizeof (guint) * 40U;
  crop_test.raw_data = g_malloc0 (crop_test.raw_size);
  _data = (guint *) crop_test.raw_data;

  for (i = 0; i < 40; i++)
    _data[i] = i + 1;

  crop_test.info_type = _NNS_UINT8;
  crop_test.info_size = gst_tensor_get_element_size (crop_test.info_type) * 8U;
  crop_test.info_num = 2U;
  crop_test.info_data = g_malloc0 (crop_test.info_size);
  _info = (guint8 *) crop_test.info_data;

  /* delayed info buffer */
  crop_test.ts_raw = 200U * GST_MSECOND;
  crop_test.ts_info = 10U * GST_MSECOND;

  /* info buffer is dropped, no result buffer. */
  _crop_test_push_buffer (&crop_test);
  EXPECT_EQ (crop_test.received, 0U);

  /* crop info (2 ch / [2, 0, 3, 1] [1, 1, 5, 2]) */
  _info[0] = 2U;
  _info[1] = 0U;
  _info[2] = 3U;
  _info[3] = 1U;
  _info[4] = 1U;
  _info[5] = 1U;
  _info[6] = 5U;
  _info[7] = 2U;

  _crop_test_push_info_buffer (&crop_test, 220U * GST_MSECOND);

  crop_test.received = _harness_wait_for_output_buffer (crop_test.crop, 1U);
  EXPECT_EQ (crop_test.received, 1U);

  if (crop_test.received > 0)
    _crop_test_compare_res2 (&crop_test);

  _crop_test_free (&crop_test);
}

/**
 * @brief Prepare the raw data (uint32 1:10:4:1, [1, 2, ..., 40]) and one region.
 */
static void
_crop_test_prepare_single_region (crop_test_data_s *crop_test)
{
  guint i;
  guint *_data;

  crop_test->raw_info.type = _NNS_UINT32;
  gst_tensor_parse_dimension ("1:10:4:1", crop_test->raw_info.dimension);

  crop_test->raw_size = sizeof (guint) * 40U;
  crop_test->raw_data = g_malloc0 (crop_test->raw_size);
  _data = (guint *) crop_test->raw_data;

  for (i = 0; i < 40; i++)
    _data[i] = i + 1;

  crop_test->info_type = _NNS_UINT32;
  crop_test->info_size = sizeof (guint) * 4U;
  crop_test->info_num = 1U;
  crop_test->info_data = g_malloc0 (crop_test->info_size);
}

/**
 * @brief Set the single crop region [x, y, w, h].
 */
static void
_crop_test_set_region (crop_test_data_s *crop_test, guint x, guint y, guint w, guint h)
{
  guint *_info = (guint *) crop_test->info_data;

  _info[0] = x;
  _info[1] = y;
  _info[2] = w;
  _info[3] = h;
}

/**
 * @brief Check the single cropped tensor against the expected elements.
 */
static void
_crop_test_compare_single (crop_test_data_s *crop_test, guint width,
    guint height, const guint *expected)
{
  GstBuffer *out_buf;
  GstMemory *mem;
  GstMapInfo map;
  GstTensorMetaInfo meta;
  gsize hsize;
  guint i;
  guint *cropped;

  out_buf = gst_harness_pull (crop_test->crop);
  ASSERT_EQ (gst_buffer_n_memory (out_buf), 1U);

  mem = gst_buffer_peek_memory (out_buf, 0);
  ASSERT_TRUE (gst_memory_map (mem, &map, GST_MAP_READ));

  ASSERT_TRUE (gst_tensor_meta_info_parse_header (&meta, map.data));
  EXPECT_EQ (meta.dimension[0], 1U);
  EXPECT_EQ (meta.dimension[1], width);
  EXPECT_EQ (meta.dimension[2], height);

  hsize = gst_tensor_meta_info_get_header_size (&meta);
  cropped = (guint *) (map.data + hsize);
  EXPECT_EQ (map.size - hsize, sizeof (guint) * width * height);

  for (i = 0; i < width * height; i++)
    EXPECT_EQ (cropped[i], expected[i]);

  gst_memory_unmap (mem, &map);
  gst_buffer_unref (out_buf);
}

/**
 * @brief Wait for tensor_crop to handle the pushed buffers, expecting no more
 *        output than @a baseline buffers.
 * @details The harness pushes into a queue, so the element runs on the queue's
 *          streaming thread and the count is not final when the push returns;
 *          checking it once would report "has not run yet" as "produced
 *          nothing". There is nothing to wait for in a case that expects no
 *          new buffer, so the budget is a short one - a regressed element
 *          crashes in its chain function rather than producing a late buffer.
 *          @a baseline is the number of buffers cropped before this wait.
 */
static guint
_crop_test_wait_for_no_output (crop_test_data_s *crop_test, guint baseline)
{
  guint count;

  for (count = 0; count < 5; count++) {
    g_usleep (100000);
    if (gst_harness_buffers_received (crop_test->crop) > baseline)
      break;
  }

  return gst_harness_buffers_received (crop_test->crop);
}

/**
 * @brief Test for tensor_crop, a region wider than the frame is clamped.
 * @details Without the fix the width is kept as it is, because the bounds test
 *          'x + w - 1 < width' wraps around in 32-bit arithmetic.
 */
TEST (testTensorCrop, cropRegionWidthOverflow)
{
  crop_test_data_s crop_test;
  const guint expected[] = { 3U, 4U, 5U, 6U, 7U, 8U, 9U, 10U };

  _crop_test_init (&crop_test);
  _crop_test_prepare_single_region (&crop_test);

  /* the width wraps 'x + w - 1' to 0 */
  _crop_test_set_region (&crop_test, 2U, 0U, G_MAXUINT32, 1U);

  _crop_test_push_buffer (&crop_test);
  EXPECT_EQ (crop_test.received, 1U);

  if (crop_test.received > 0)
    _crop_test_compare_single (&crop_test, 8U, 1U, expected);

  _crop_test_free (&crop_test);
}

/**
 * @brief Test for tensor_crop, a region taller than the frame is clamped.
 * @details Without the fix the height is kept as it is, because the bounds test
 *          'y + h - 1 < height' wraps around in 32-bit arithmetic.
 */
TEST (testTensorCrop, cropRegionHeightOverflow)
{
  crop_test_data_s crop_test;
  const guint expected[] = { 21U, 31U };

  _crop_test_init (&crop_test);
  _crop_test_prepare_single_region (&crop_test);

  /* the height wraps 'y + h - 1' to 0 */
  _crop_test_set_region (&crop_test, 0U, 2U, 1U, G_MAXUINT32);

  _crop_test_push_buffer (&crop_test);
  EXPECT_EQ (crop_test.received, 1U);

  if (crop_test.received > 0)
    _crop_test_compare_single (&crop_test, 1U, 2U, expected);

  _crop_test_free (&crop_test);
}

/**
 * @brief Test for tensor_crop, a region of zero width crops the rest of the row.
 * @details Without the fix the clamped width is 0 and the element aborts, unless
 *          the region also starts at 0, which the tensor_region decoder relies on.
 */
TEST (testTensorCrop, cropRegionZeroWidth)
{
  crop_test_data_s crop_test;
  const guint expected[] = { 4U, 5U, 6U, 7U, 8U, 9U, 10U };

  _crop_test_init (&crop_test);
  _crop_test_prepare_single_region (&crop_test);

  _crop_test_set_region (&crop_test, 3U, 0U, 0U, 1U);

  _crop_test_push_buffer (&crop_test);
  EXPECT_EQ (crop_test.received, 1U);

  if (crop_test.received > 0)
    _crop_test_compare_single (&crop_test, 7U, 1U, expected);

  _crop_test_free (&crop_test);
}

/**
 * @brief Test for tensor_crop, an all-zero region crops the whole frame.
 * @details The tensor_region decoder zero-fills the crop-info slots it has no
 *          detection for, so this is what a pipeline of it emits every time
 *          there are fewer detections than 'option1' asks for.
 */
TEST (testTensorCrop, cropRegionZeroIsWholeFrame)
{
  crop_test_data_s crop_test;
  GstBuffer *out_buf;
  guint i;
  guint *_info;

  _crop_test_init (&crop_test);
  _crop_test_prepare_single_region (&crop_test);

  /* one detected region and one the decoder left empty */
  crop_test.info_size = sizeof (guint) * 8U;
  crop_test.info_num = 2U;
  g_free (crop_test.info_data);
  crop_test.info_data = g_malloc0 (crop_test.info_size);
  _info = (guint *) crop_test.info_data;
  _info[0] = 3U;
  _info[1] = 0U;
  _info[2] = 3U;
  _info[3] = 1U;

  _crop_test_push_buffer (&crop_test);
  ASSERT_EQ (crop_test.received, 1U);

  out_buf = gst_harness_pull (crop_test.crop);
  ASSERT_EQ (gst_buffer_n_memory (out_buf), 2U);

  for (i = 0; i < 2U; i++) {
    GstMemory *mem = gst_buffer_peek_memory (out_buf, i);
    GstMapInfo map;
    GstTensorMetaInfo meta;
    gsize hsize;
    guint j, elements;
    guint *cropped;

    ASSERT_TRUE (gst_memory_map (mem, &map, GST_MAP_READ));
    ASSERT_TRUE (gst_tensor_meta_info_parse_header (&meta, map.data));
    EXPECT_EQ (meta.dimension[1], (i == 0) ? 3U : 10U);
    EXPECT_EQ (meta.dimension[2], (i == 0) ? 1U : 4U);

    hsize = gst_tensor_meta_info_get_header_size (&meta);
    cropped = (guint *) (map.data + hsize);
    elements = (i == 0) ? 3U : 40U;
    EXPECT_EQ (map.size - hsize, sizeof (guint) * elements);

    /* [4, 5, 6] for the detected region, the whole [1, 2, ..., 40] for the empty one */
    for (j = 0; j < elements; j++)
      EXPECT_EQ (cropped[j], (i == 0) ? j + 4U : j + 1U);

    gst_memory_unmap (mem, &map);
  }

  gst_buffer_unref (out_buf);
  _crop_test_free (&crop_test);
}

/**
 * @brief Test for tensor_crop, one unusable region does not drop the others.
 * @details The unusable region sits between two usable ones, so the case pins
 *          that the loop goes on past a skip, that what came before the skip is
 *          kept, and that the survivors keep their order.
 */
TEST (testTensorCrop, cropRegionPartiallyOutOfFrame)
{
  crop_test_data_s crop_test;
  const guint expected0[] = { 4U, 5U, 6U };
  const guint expected1[] = { 22U, 23U, 32U, 33U };
  // clang-format off
  const guint regions[] = {
    3U, 0U, 3U, 1U, /* usable */
    10U, 0U, 2U, 1U, /* starts past the right edge of the 10-wide frame */
    1U, 2U, 2U, 2U, /* usable */
  };
  // clang-format on
  GstBuffer *out_buf;
  guint i, j;

  _crop_test_init (&crop_test);
  _crop_test_prepare_single_region (&crop_test);

  crop_test.info_size = sizeof (regions);
  crop_test.info_num = 3U;
  g_free (crop_test.info_data);
  crop_test.info_data = _g_memdup (regions, sizeof (regions));

  _crop_test_push_buffer (&crop_test);
  ASSERT_EQ (crop_test.received, 1U);

  out_buf = gst_harness_pull (crop_test.crop);
  ASSERT_EQ (gst_buffer_n_memory (out_buf), 2U);

  for (i = 0; i < 2U; i++) {
    GstMemory *mem = gst_buffer_peek_memory (out_buf, i);
    const guint *expected = (i == 0) ? expected0 : expected1;
    const guint width = (i == 0) ? 3U : 2U;
    const guint height = (i == 0) ? 1U : 2U;
    GstMapInfo map;
    GstTensorMetaInfo meta;
    gsize hsize;
    guint *cropped;

    ASSERT_TRUE (gst_memory_map (mem, &map, GST_MAP_READ));
    ASSERT_TRUE (gst_tensor_meta_info_parse_header (&meta, map.data));
    EXPECT_EQ (meta.dimension[1], width);
    EXPECT_EQ (meta.dimension[2], height);

    hsize = gst_tensor_meta_info_get_header_size (&meta);
    cropped = (guint *) (map.data + hsize);
    EXPECT_EQ (map.size - hsize, sizeof (guint) * width * height);

    for (j = 0; j < width * height; j++)
      EXPECT_EQ (cropped[j], expected[j]);

    gst_memory_unmap (mem, &map);
  }

  gst_buffer_unref (out_buf);
  _crop_test_free (&crop_test);
}

/**
 * @brief Test for tensor_crop, a region starting outside the frame is skipped.
 * @details Without the fix the clamped width is 0 and the element aborts; here
 *          it is the only region, so the buffer as a whole has nothing to crop.
 */
TEST (testTensorCrop, cropRegionOutOfFrame_n)
{
  crop_test_data_s crop_test;

  _crop_test_init (&crop_test);
  _crop_test_prepare_single_region (&crop_test);

  /* the raw data is 10 wide */
  _crop_test_set_region (&crop_test, 10U, 0U, 2U, 1U);

  _crop_test_set_raw_caps (&crop_test);
  _crop_test_push_raw_buffer (&crop_test, crop_test.ts_raw);
  _crop_test_push_info_buffer (&crop_test, crop_test.ts_info);
  crop_test.received = _crop_test_wait_for_no_output (&crop_test, 0U);
  EXPECT_EQ (crop_test.received, 0U);

  _crop_test_free (&crop_test);
}

/**
 * @brief Test for tensor_crop, a buffer it cannot crop posts an element error.
 * @details The chain function returns GST_FLOW_ERROR when nothing can be
 *          cropped, and it must post GST_ELEMENT_ERROR so the reason reaches
 *          the bus rather than only the debug log.
 */
TEST (testTensorCrop, cropChainPostsBusError_n)
{
  crop_test_data_s crop_test;
  GstBus *bus;
  GstMessage *msg;

  _crop_test_init (&crop_test);
  _crop_test_prepare_single_region (&crop_test);

  /* the only region starts past the right edge of the 10-wide frame */
  _crop_test_set_region (&crop_test, 10U, 0U, 2U, 1U);

  bus = gst_bus_new ();
  gst_element_set_bus (crop_test.crop->element, bus);

  _crop_test_set_raw_caps (&crop_test);
  _crop_test_push_raw_buffer (&crop_test, crop_test.ts_raw);
  _crop_test_push_info_buffer (&crop_test, crop_test.ts_info);

  msg = gst_bus_timed_pop_filtered (bus, 2 * GST_SECOND, GST_MESSAGE_ERROR);
  EXPECT_TRUE (msg != NULL);
  if (msg)
    gst_message_unref (msg);

  gst_element_set_bus (crop_test.crop->element, NULL);
  gst_object_unref (bus);
  _crop_test_free (&crop_test);
}

/**
 * @brief Prepare the raw data (uint8 3:32:32, element i is i % 251) and @a num
 *        regions, each set from @a regions as [x, y, w, h].
 */
static void
_crop_test_prepare_rgb_frame (crop_test_data_s *crop_test, const guint *regions, guint num)
{
  guint i;
  guint8 *_data;

  crop_test->raw_info.type = _NNS_UINT8;
  gst_tensor_parse_dimension ("3:32:32:1", crop_test->raw_info.dimension);

  crop_test->raw_size = 3U * 32U * 32U;
  crop_test->raw_data = g_malloc0 (crop_test->raw_size);
  _data = (guint8 *) crop_test->raw_data;

  for (i = 0; i < crop_test->raw_size; i++)
    _data[i] = (guint8) (i % 251U);

  crop_test->info_type = _NNS_UINT32;
  crop_test->info_size = sizeof (guint) * 4U * num;
  crop_test->info_num = num;
  crop_test->info_data = _g_memdup (regions, crop_test->info_size);
}

/**
 * @brief Check that the cropped tensor in @a mem is the w x h block of the
 *        3:32:32 frame from _crop_test_prepare_rgb_frame() starting at (x, y).
 */
static void
_crop_test_compare_rgb (GstMemory *mem, guint x, guint y, guint w, guint h)
{
  GstMapInfo map;
  GstTensorMetaInfo meta;
  gsize hsize;
  guint c, i, j;
  guint8 *cropped;

  ASSERT_TRUE (gst_memory_map (mem, &map, GST_MAP_READ));
  ASSERT_TRUE (gst_tensor_meta_info_parse_header (&meta, map.data));
  EXPECT_EQ (meta.type, _NNS_UINT8);
  EXPECT_EQ (meta.dimension[0], 3U);
  EXPECT_EQ (meta.dimension[1], w);
  EXPECT_EQ (meta.dimension[2], h);

  hsize = gst_tensor_meta_info_get_header_size (&meta);
  EXPECT_EQ (map.size - hsize, (gsize) 3U * w * h);
  cropped = map.data + hsize;

  if (map.size - hsize == (gsize) 3U * w * h) {
    for (j = 0; j < h; j++) {
      for (i = 0; i < w; i++) {
        for (c = 0; c < 3U; c++) {
          guint src = c + 3U * ((x + i) + 32U * (y + j));

          EXPECT_EQ (cropped[c + 3U * (i + w * j)], (guint8) (src % 251U));
        }
      }
    }
  }

  gst_memory_unmap (mem, &map);
}

/**
 * @brief Test for tensor_crop, a zero-size region at x, y > 0 crops the rest
 *        of the frame, every channel of it.
 * @details The other zero-size cases are single-channel and keep one side
 *          non-zero; this one pins the row stride of a 3-channel frame when
 *          both the width and the height are derived from the offset.
 */
TEST (testTensorCrop, cropRegionZeroSizeRestOfFrame)
{
  crop_test_data_s crop_test;
  const guint region[] = { 10U, 10U, 0U, 0U };
  GstBuffer *out_buf;

  _crop_test_init (&crop_test);
  _crop_test_prepare_rgb_frame (&crop_test, region, 1U);

  _crop_test_push_buffer (&crop_test);
  ASSERT_EQ (crop_test.received, 1U);

  out_buf = gst_harness_pull (crop_test.crop);
  ASSERT_EQ (gst_buffer_n_memory (out_buf), 1U);
  _crop_test_compare_rgb (gst_buffer_peek_memory (out_buf, 0), 10U, 10U, 22U, 22U);

  gst_buffer_unref (out_buf);
  _crop_test_free (&crop_test);
}

/**
 * @brief Test for tensor_crop, zero-size regions with nothing left after their
 *        offset are skipped and the others are cropped in order.
 * @details A zero width at x == width (or a zero height at y == height) is the
 *          rest of the frame with nothing in it, so it must be skipped and not
 *          turned into a whole-row or whole-frame crop.
 */
TEST (testTensorCrop, cropRegionZeroSizeMixed)
{
  crop_test_data_s crop_test;
  // clang-format off
  const guint regions[] = {
    10U, 10U, 0U, 0U, /* the rest of the frame from (10, 10) */
    32U, 0U, 0U, 0U, /* starts at the right edge, nothing to its right */
    0U, 32U, 0U, 0U, /* starts at the bottom edge, nothing below it */
    32U, 0U, 4U, 4U, /* starts at the right edge, with a size */
    31U, 31U, 0U, 0U, /* the last pixel */
  };
  // clang-format on
  GstBuffer *out_buf;

  _crop_test_init (&crop_test);
  _crop_test_prepare_rgb_frame (&crop_test, regions, 5U);

  _crop_test_push_buffer (&crop_test);
  ASSERT_EQ (crop_test.received, 1U);

  out_buf = gst_harness_pull (crop_test.crop);
  ASSERT_EQ (gst_buffer_n_memory (out_buf), 2U);
  _crop_test_compare_rgb (gst_buffer_peek_memory (out_buf, 0), 10U, 10U, 22U, 22U);
  _crop_test_compare_rgb (gst_buffer_peek_memory (out_buf, 1), 31U, 31U, 1U, 1U);

  gst_buffer_unref (out_buf);
  _crop_test_free (&crop_test);
}

/**
 * @brief Test for tensor_crop, a buffer whose regions all start at x >= width
 *        is refused with a crop error and no output.
 * @details Zero-size regions are included, so "the rest of the frame" does not
 *          turn a region at or past the right edge into something to crop.
 */
TEST (testTensorCrop, cropRegionZeroSizeOutOfFrame_n)
{
  crop_test_data_s crop_test;
  // clang-format off
  const guint regions[] = {
    32U, 0U, 0U, 0U, /* at the right edge */
    33U, 5U, 0U, 0U, /* past the right edge */
    40U, 0U, 4U, 4U, /* past the right edge, with a size */
    G_MAXUINT32, 10U, 0U, 0U, /* the largest offset */
  };
  // clang-format on
  GstBus *bus;
  GstMessage *msg;

  _crop_test_init (&crop_test);
  _crop_test_prepare_rgb_frame (&crop_test, regions, 4U);

  bus = gst_bus_new ();
  gst_element_set_bus (crop_test.crop->element, bus);

  _crop_test_set_raw_caps (&crop_test);
  _crop_test_push_raw_buffer (&crop_test, crop_test.ts_raw);
  _crop_test_push_info_buffer (&crop_test, crop_test.ts_info);

  /* the error the chain posts right before it returns GST_FLOW_ERROR */
  msg = gst_bus_timed_pop_filtered (bus, 2 * GST_SECOND, GST_MESSAGE_ERROR);
  EXPECT_TRUE (msg != NULL);
  if (msg) {
    GError *err = NULL;
    gchar *debug = NULL;

    gst_message_parse_error (msg, &err, &debug);
    EXPECT_TRUE (debug != NULL && strstr (debug, "Failed to crop the raw buffer") != NULL);
    g_clear_error (&err);
    g_free (debug);
    gst_message_unref (msg);
  }

  crop_test.received = _crop_test_wait_for_no_output (&crop_test, 0U);
  EXPECT_EQ (crop_test.received, 0U);

  gst_element_set_bus (crop_test.crop->element, NULL);
  gst_object_unref (bus);
  _crop_test_free (&crop_test);
}

/**
 * @brief Test for tensor_crop, an info tensor that does not hold whole regions.
 * @details Without the fix the element aborts on the element-count assertion.
 */
TEST (testTensorCrop, cropInfoElementCount_n)
{
  crop_test_data_s crop_test;

  _crop_test_init (&crop_test);
  _crop_test_prepare_single_region (&crop_test);

  crop_test.info_size = sizeof (guint) * 3U;

  _crop_test_set_raw_caps (&crop_test);
  _crop_test_push_raw_buffer (&crop_test, crop_test.ts_raw);
  _crop_test_push_info_dimension (&crop_test, 3U, 1U);

  crop_test.received = _crop_test_wait_for_no_output (&crop_test, 0U);
  EXPECT_EQ (crop_test.received, 0U);

  _crop_test_free (&crop_test);
}

/**
 * @brief Set the single crop region [x, y, w, h] as float16 crop info.
 * @details The values are stored as IEEE half-precision bit patterns, so this
 *          builds the same info buffer with and without float16 support.
 */
static void
_crop_test_set_float16_region (crop_test_data_s *crop_test)
{
  /* [3.0, 0.0, 3.0, 1.0] */
  const uint16_t region[4] = { 0x4200U, 0x0000U, 0x4200U, 0x3c00U };

  crop_test->info_type = _NNS_FLOAT16;
  crop_test->info_size = sizeof (region);
  g_free (crop_test->info_data);
  crop_test->info_data = _g_memdup (region, sizeof (region));
}

#ifdef FLOAT16_SUPPORT
/**
 * @brief Test for tensor_crop, float16 crop info is converted to the region.
 */
TEST (testTensorCrop, cropInfoFloat16)
{
  crop_test_data_s crop_test;
  const guint expected[] = { 4U, 5U, 6U };

  _crop_test_init (&crop_test);
  _crop_test_prepare_single_region (&crop_test);
  _crop_test_set_float16_region (&crop_test);

  _crop_test_push_buffer (&crop_test);
  EXPECT_EQ (crop_test.received, 1U);

  if (crop_test.received > 0)
    _crop_test_compare_single (&crop_test, 3U, 1U, expected);

  _crop_test_free (&crop_test);
}
#else
/**
 * @brief Test for tensor_crop, float16 crop info without float16 support.
 * @details Without the fix the element aborts in the element typecast.
 */
TEST (testTensorCrop, cropInfoFloat16Unsupported_n)
{
  crop_test_data_s crop_test;
  GstBus *bus;
  GstMessage *msg;

  _crop_test_init (&crop_test);
  _crop_test_prepare_single_region (&crop_test);
  _crop_test_set_float16_region (&crop_test);

  bus = gst_bus_new ();
  gst_element_set_bus (crop_test.crop->element, bus);

  _crop_test_set_raw_caps (&crop_test);
  _crop_test_push_raw_buffer (&crop_test, crop_test.ts_raw);
  _crop_test_push_info_buffer (&crop_test, crop_test.ts_info);

  msg = gst_bus_timed_pop_filtered (bus, 2 * GST_SECOND, GST_MESSAGE_ERROR);
  EXPECT_TRUE (msg != NULL);
  if (msg)
    gst_message_unref (msg);

  EXPECT_EQ (gst_harness_buffers_received (crop_test.crop), 0U);

  gst_element_set_bus (crop_test.crop->element, NULL);
  gst_object_unref (bus);
  _crop_test_free (&crop_test);
}
#endif

/**
 * @brief Test for tensor_crop, an info memory smaller than the meta header.
 * @details Without the fix the header is parsed past the end of the memory.
 */
TEST (testTensorCrop, cropInfoShortHeader_n)
{
  crop_test_data_s crop_test;

  _crop_test_init (&crop_test);
  _crop_test_prepare_single_region (&crop_test);

  _crop_test_set_raw_caps (&crop_test);
  _crop_test_push_raw_buffer (&crop_test, crop_test.ts_raw);
  ASSERT_TRUE (_crop_test_push_guarded_memory (crop_test.info_q, 16U));

  crop_test.received = _crop_test_wait_for_no_output (&crop_test, 0U);
  EXPECT_EQ (crop_test.received, 0U);

  _crop_test_free (&crop_test);
}

/**
 * @brief Test for tensor_crop, a raw memory smaller than the meta header.
 * @details Without the fix the header is parsed past the end of the memory.
 */
TEST (testTensorCrop, cropRawShortHeader_n)
{
  crop_test_data_s crop_test;

  _crop_test_init (&crop_test);
  _crop_test_prepare_single_region (&crop_test);
  _crop_test_set_region (&crop_test, 0U, 0U, 1U, 1U);

  crop_test.raw_format = _NNS_TENSOR_FORMAT_FLEXIBLE;

  _crop_test_set_raw_caps (&crop_test);
  ASSERT_TRUE (_crop_test_push_guarded_memory (crop_test.raw_q, 16U));
  _crop_test_push_info_buffer (&crop_test, crop_test.ts_info);

  crop_test.received = _crop_test_wait_for_no_output (&crop_test, 0U);
  EXPECT_EQ (crop_test.received, 0U);

  _crop_test_free (&crop_test);
}

/**
 * @brief Test for tensor_crop, a raw header whose dimensions overflow.
 * @details The byte size of 65536:65536:65536:65536 wraps to 0 modulo 2^64, so
 *          without an overflow-checked size a header-only buffer passes the size
 *          check and the copy reads far past the mapping; the guarded page makes
 *          that a deterministic fault.
 */
TEST (testTensorCrop, cropRawDimensionOverflow_n)
{
  crop_test_data_s crop_test;
  GstTensorMetaInfo meta;
  GstBuffer *buf;
  GstMemory *mem;
  gpointer filler;
  guint8 header[128] = { 0 };

  _crop_test_init (&crop_test);
  _crop_test_prepare_single_region (&crop_test);
  _crop_test_set_region (&crop_test, 0U, 0U, 1U, 1U);
  crop_test.raw_format = _NNS_TENSOR_FORMAT_FLEXIBLE;

  /* a valid v1 header declaring uint8 65536:65536:65536:65536 */
  gst_tensor_meta_info_init (&meta);
  meta.type = _NNS_UINT8;
  meta.dimension[0] = 65536U;
  meta.dimension[1] = 65536U;
  meta.dimension[2] = 65536U;
  meta.dimension[3] = 65536U;
  meta.format = _NNS_TENSOR_FORMAT_FLEXIBLE;
  ASSERT_EQ (gst_tensor_meta_info_get_header_size (&meta), sizeof (header));
  gst_tensor_meta_info_update_header (&meta, header);

  mem = _crop_test_new_guarded_memory (sizeof (header), header);
  ASSERT_TRUE (mem != NULL);
  buf = gst_buffer_new ();
  gst_buffer_append_memory (buf, mem);
  /**
   * The second memory keeps gst_tensor_buffer_from_config() from re-splitting.
   * It is a zeroed g_malloc0 wrap rather than gst_buffer_memset(), which would
   * make the whole buffer writable and copy the read-only guarded memory into a
   * plain allocation, dropping the guard page the over-read has to hit.
   */
  filler = g_malloc0 (sizeof (header));
  gst_buffer_append_memory (buf, gst_memory_new_wrapped ((GstMemoryFlags) 0, filler,
                                     sizeof (header), 0, sizeof (header), filler, g_free));

  _crop_test_set_raw_caps (&crop_test);
  ASSERT_EQ (gst_harness_push (crop_test.raw_q, buf), GST_FLOW_OK);
  _crop_test_push_info_buffer (&crop_test, crop_test.ts_info);

  crop_test.received = _crop_test_wait_for_no_output (&crop_test, 0U);
  EXPECT_EQ (crop_test.received, 0U);

  _crop_test_free (&crop_test);
}

/**
 * @brief Test for tensor_crop, a raw buffer that does not match the caps.
 * @details gst_tensor_buffer_from_config() returns NULL for it; without the fix
 *          the element reads the timestamp of that NULL buffer.
 */
TEST (testTensorCrop, cropRawConfigMismatch_n)
{
  crop_test_data_s crop_test;

  _crop_test_init (&crop_test);
  _crop_test_prepare_single_region (&crop_test);
  _crop_test_set_region (&crop_test, 0U, 0U, 1U, 1U);

  /* the timestamp of the buffer is read only while lateness is set */
  g_object_set (crop_test.crop->element, "lateness", 100, NULL);

  _crop_test_set_raw_caps (&crop_test);
  _crop_test_push_two_memories (crop_test.raw_q, 16U, 16U);
  _crop_test_push_info_buffer (&crop_test, crop_test.ts_info);

  crop_test.received = _crop_test_wait_for_no_output (&crop_test, 0U);
  EXPECT_EQ (crop_test.received, 0U);

  _crop_test_free (&crop_test);
}

/* set by _crop_record_critical() when a critical is logged */
static gboolean tensor_crop_logged_critical;

/**
 * @brief Log handler that records whether a critical was issued.
 */
static void
_crop_record_critical (const gchar *domain, GLogLevelFlags level,
    const gchar *message, gpointer user_data)
{
  UNUSED (domain);
  UNUSED (message);
  UNUSED (user_data);

  if (level & G_LOG_LEVEL_CRITICAL)
    tensor_crop_logged_critical = TRUE;
}

/**
 * @brief Test for tensor_crop, a buffer that cannot be cropped is not pushed.
 * @details Without the fix the NULL result of the cropping is handed to
 *          gst_pad_push(), which rejects it with a critical.
 */
TEST (testTensorCrop, cropNoResultBuffer_n)
{
  crop_test_data_s crop_test;
  guint handler_id;
  GLogLevelFlags fatal_mask;

  _crop_test_init (&crop_test);

  crop_test.raw_info.type = _NNS_UINT32;
  gst_tensor_parse_dimension ("20:1:1:1", crop_test.raw_info.dimension);

  /* the raw buffer is smaller than the caps describe */
  crop_test.raw_size = sizeof (guint) * 10U;
  crop_test.raw_data = g_malloc0 (crop_test.raw_size);

  crop_test.info_type = _NNS_UINT32;
  crop_test.info_size = sizeof (guint) * 4U;
  crop_test.info_num = 1U;
  crop_test.info_data = g_malloc0 (crop_test.info_size);
  _crop_test_set_region (&crop_test, 0U, 0U, 1U, 1U);

  tensor_crop_logged_critical = FALSE;
  handler_id = g_log_set_handler ("GStreamer",
      (GLogLevelFlags) (G_LOG_LEVEL_CRITICAL | G_LOG_FLAG_FATAL | G_LOG_FLAG_RECURSION),
      _crop_record_critical, NULL);

  /* the assertion below says nothing unless the handler is live */
  fatal_mask = g_log_set_always_fatal ((GLogLevelFlags) G_LOG_FATAL_MASK);
  g_log ("GStreamer", G_LOG_LEVEL_CRITICAL, "tensor_crop test probe");
  g_log_set_always_fatal (fatal_mask);
  EXPECT_TRUE (tensor_crop_logged_critical);
  tensor_crop_logged_critical = FALSE;

  _crop_test_set_raw_caps (&crop_test);
  _crop_test_push_raw_buffer (&crop_test, crop_test.ts_raw);
  _crop_test_push_info_buffer (&crop_test, crop_test.ts_info);
  crop_test.received = _crop_test_wait_for_no_output (&crop_test, 0U);
  g_log_remove_handler ("GStreamer", handler_id);

  EXPECT_EQ (crop_test.received, 0U);
  EXPECT_FALSE (tensor_crop_logged_critical);

  _crop_test_free (&crop_test);
}

/**
 * @brief Drop the CAPS sticky event of a pad, as if it had never been negotiated.
 */
static gboolean
_crop_test_drop_caps (GstPad *pad, GstEvent **event, gpointer user_data)
{
  UNUSED (pad);
  UNUSED (user_data);

  if (GST_EVENT_TYPE (*event) == GST_EVENT_CAPS) {
    gst_event_unref (*event);
    *event = NULL;
  }

  return TRUE;
}

/**
 * @brief Test for tensor_crop, a raw pad that has lost its caps is refused quietly.
 * @details gst_tensor_crop_negotiate() checks the raw pad caps before every
 *          buffer, so the cropping is never reached without them. Should that
 *          check go, the output meta still has to refuse a NULL caps on its own,
 *          without a critical.
 */
TEST (testTensorCrop, cropRawPadLosesCaps_n)
{
  crop_test_data_s crop_test;
  GstPad *raw;
  GstCaps *caps;
  guint handler_id;
  GLogLevelFlags fatal_mask;

  _crop_test_init (&crop_test);
  _crop_test_prepare_single_region (&crop_test);
  _crop_test_set_region (&crop_test, 0U, 0U, 1U, 1U);

  /* crop once, so that every pad has been negotiated */
  _crop_test_push_buffer (&crop_test);
  ASSERT_EQ (crop_test.received, 1U);

  raw = gst_element_get_static_pad (crop_test.crop->element, "raw");
  ASSERT_TRUE (raw != NULL);
  gst_pad_sticky_events_foreach (raw, _crop_test_drop_caps, NULL);
  caps = gst_pad_get_current_caps (raw);
  EXPECT_TRUE (caps == NULL);
  if (caps)
    gst_caps_unref (caps);

  tensor_crop_logged_critical = FALSE;
  handler_id = g_log_set_handler ("GStreamer",
      (GLogLevelFlags) (G_LOG_LEVEL_CRITICAL | G_LOG_FLAG_FATAL | G_LOG_FLAG_RECURSION),
      _crop_record_critical, NULL);

  /* the assertion below says nothing unless the handler is live */
  fatal_mask = g_log_set_always_fatal ((GLogLevelFlags) G_LOG_FATAL_MASK);
  g_log ("GStreamer", G_LOG_LEVEL_CRITICAL, "tensor_crop test probe");
  g_log_set_always_fatal (fatal_mask);
  EXPECT_TRUE (tensor_crop_logged_critical);
  tensor_crop_logged_critical = FALSE;

  _crop_test_push_raw_buffer (&crop_test, crop_test.ts_raw);
  _crop_test_push_info_buffer (&crop_test, crop_test.ts_info);
  /* the second pair must not produce a buffer beyond the first */
  crop_test.received = _crop_test_wait_for_no_output (&crop_test, 1U);
  g_log_remove_handler ("GStreamer", handler_id);

  EXPECT_EQ (crop_test.received, 1U);
  EXPECT_FALSE (tensor_crop_logged_critical);

  /**
   * The refused pair is still held by the collect pads, with a queue thread
   * waiting on it. Stop the element before the queues, the way a bin shuts a
   * pipeline down from the sink side; the other way round the teardown hangs.
   */
  gst_element_set_state (crop_test.crop->element, GST_STATE_NULL);
  gst_object_unref (raw);
  _crop_test_free (&crop_test);
}

/**
 * @brief Macro to test sparse tensor conversion for each data type.
 */
#define RUN_SPARSE_CONVERT_TEST(ttype, dtype)                                   \
  do {                                                                          \
    failed = false;                                                             \
    const gint sparse_test_data[40] = {                                         \
      0,                                                                        \
      0,                                                                        \
      1,                                                                        \
      0,                                                                        \
      0,                                                                        \
      0,                                                                        \
      1,                                                                        \
      0,                                                                        \
      0,                                                                        \
      0,                                                                        \
      0,                                                                        \
      0,                                                                        \
      0,                                                                        \
      0,                                                                        \
      0,                                                                        \
      0,                                                                        \
      0,                                                                        \
      0,                                                                        \
      1,                                                                        \
      0,                                                                        \
      0,                                                                        \
      0,                                                                        \
      0,                                                                        \
      1,                                                                        \
      0,                                                                        \
      0,                                                                        \
      0,                                                                        \
      0,                                                                        \
      1,                                                                        \
      0,                                                                        \
      0,                                                                        \
      0,                                                                        \
      0,                                                                        \
      0,                                                                        \
      0,                                                                        \
      0,                                                                        \
      0,                                                                        \
      0,                                                                        \
      0,                                                                        \
      1,                                                                        \
    };                                                                          \
    GstMemory *sparse, *dense, *origin;                                         \
    GstMapInfo map;                                                             \
    GstTensorInfo info;                                                         \
    GstTensorMetaInfo meta;                                                     \
    guint i;                                                                    \
    gpointer data;                                                              \
    gsize data_size;                                                            \
    gst_tensor_info_init (&info);                                               \
    info.type = ttype;                                                          \
    gst_tensor_parse_dimension ("40", info.dimension);                          \
    gst_tensor_info_convert_to_meta (&info, &meta);                             \
    data_size = gst_tensor_info_get_size (&info);                               \
    data = g_malloc0 (data_size);                                               \
    for (i = 0; i < 40U; i++)                                                   \
      ((dtype *) data)[i] = (dtype) sparse_test_data[i];                        \
    origin = gst_memory_new_wrapped (                                           \
        GST_MEMORY_FLAG_READONLY, data, data_size, 0, data_size, data, g_free); \
    sparse = gst_tensor_sparse_from_dense (&meta, origin);                      \
    EXPECT_TRUE (sparse != NULL);                                               \
    dense = gst_tensor_sparse_to_dense (&meta, sparse);                         \
    EXPECT_TRUE (dense != NULL);                                                \
    ASSERT_TRUE (gst_memory_map (dense, &map, GST_MAP_READ));                   \
    for (i = 0; i < 40U; i++)                                                   \
      if (((dtype *) data)[i] != ((dtype *) map.data)[i])                       \
        failed = true;                                                          \
    gst_memory_unmap (dense, &map);                                             \
    gst_tensor_info_free (&info);                                               \
    gst_memory_unref (sparse);                                                  \
    gst_memory_unref (dense);                                                   \
    gst_memory_unref (origin);                                                  \
  } while (0)

/**
 * @brief Test for tensor_sparse util, sparse tensor for various data type.
 */
TEST (testTensorSparse, utilConvert)
{
  gboolean failed;
  RUN_SPARSE_CONVERT_TEST (_NNS_INT32, int32_t);
  EXPECT_FALSE (failed);
  RUN_SPARSE_CONVERT_TEST (_NNS_UINT32, uint32_t);
  EXPECT_FALSE (failed);
  RUN_SPARSE_CONVERT_TEST (_NNS_INT16, int16_t);
  EXPECT_FALSE (failed);
  RUN_SPARSE_CONVERT_TEST (_NNS_UINT16, uint16_t);
  EXPECT_FALSE (failed);
  RUN_SPARSE_CONVERT_TEST (_NNS_INT8, int8_t);
  EXPECT_FALSE (failed);
  RUN_SPARSE_CONVERT_TEST (_NNS_UINT8, uint8_t);
  EXPECT_FALSE (failed);
  RUN_SPARSE_CONVERT_TEST (_NNS_INT64, int64_t);
  EXPECT_FALSE (failed);
  RUN_SPARSE_CONVERT_TEST (_NNS_UINT64, uint64_t);
  EXPECT_FALSE (failed);
  RUN_SPARSE_CONVERT_TEST (_NNS_FLOAT64, double);
  EXPECT_FALSE (failed);
  RUN_SPARSE_CONVERT_TEST (_NNS_FLOAT32, float);
  EXPECT_FALSE (failed);
}

/**
 * @brief Test for tensor_sparse util, invalid tensor-meta.
 */
TEST (testTensorSparse, utilInvalidMeta_n)
{
  GstTensorMetaInfo meta;
  GstMemory *in, *out;
  guint *data;
  gsize data_size = 20000U;

  /* temporal data, unspecified tensor info. */
  gst_tensor_meta_info_init (&meta);
  data = (guint *) g_malloc0 (data_size);
  in = gst_memory_new_wrapped (
      GST_MEMORY_FLAG_READONLY, data, data_size, 0, data_size, data, g_free);

  out = gst_tensor_sparse_from_dense (&meta, in);
  EXPECT_FALSE (out != NULL);

  out = gst_tensor_sparse_to_dense (&meta, in);
  EXPECT_FALSE (out != NULL);

  gst_memory_unref (in);
}

/**
 * @brief Test for tensor_sparse_enc, invalid property name.
 */
TEST (testTensorSparse, encInvalidProperty_n)
{
  GstHarness *h;
  gboolean value_bool, res_bool;
  gchar *value_str = NULL;

  h = gst_harness_new ("tensor_sparse_enc");

  g_object_get (h->element, "silent", &value_bool, NULL);
  g_object_set (h->element, "silent", !value_bool, NULL);
  g_object_get (h->element, "silent", &res_bool, NULL);
  EXPECT_EQ (res_bool, !value_bool);

  g_object_set (h->element, "invalid-prop", &value_str, NULL);
  EXPECT_FALSE (value_str != NULL);

  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_sparse_dec, invalid property name.
 */
TEST (testTensorSparse, decInvalidProperty_n)
{
  GstHarness *h;
  gboolean value_bool, res_bool;
  gchar *value_str = NULL;

  h = gst_harness_new ("tensor_sparse_dec");

  g_object_get (h->element, "silent", &value_bool, NULL);
  g_object_set (h->element, "silent", !value_bool, NULL);
  g_object_get (h->element, "silent", &res_bool, NULL);
  EXPECT_EQ (res_bool, !value_bool);

  g_object_set (h->element, "invalid-prop", &value_str, NULL);
  EXPECT_FALSE (value_str != NULL);

  gst_harness_teardown (h);
}

/**
 * @brief Caps of the dense tensor stream used by the tensor_sparse tests.
 */
#define SPARSE_DENSE_CAPS_STR                  \
  "other/tensors,format=static,num_tensors=1," \
  "dimensions=(string)40:1:1:1,types=(string)int32,framerate=0/1"

/**
 * @brief Data for the src-pad probe watching the buffer pushed by tensor_sparse.
 */
typedef struct {
  GstBuffer *buffer;
  guint received;
} sparse_probe_data_s;

/**
 * @brief Src-pad probe holding two extra references of the pushed buffer.
 * @details Two references are taken on purpose. gst_pad_push() consumes the
 * reference owned by the chain function, so a single extra reference would be
 * dropped by the very double unref this probe is meant to detect and reading
 * the refcount back would be a use-after-free. With two, the buffer stays
 * alive either way and the refcount alone tells whether it was unreffed twice.
 */
static GstPadProbeReturn
_sparse_probe_ref_buffer (GstPad *pad, GstPadProbeInfo *info, gpointer udata)
{
  sparse_probe_data_s *pdata = (sparse_probe_data_s *) udata;
  GstBuffer *buffer = GST_PAD_PROBE_INFO_BUFFER (info);

  UNUSED (pad);

  if (pdata->received++ == 0U) {
    pdata->buffer = gst_buffer_ref (buffer);
    gst_buffer_ref (buffer);
  }

  return GST_PAD_PROBE_OK;
}

/**
 * @brief Create a dense tensor memory of 40 int32 elements for the sparse tests.
 */
static GstMemory *
_sparse_new_dense_memory (GstTensorInfo *info)
{
  gpointer data;
  gsize data_size;
  guint i;

  gst_tensor_info_init (info);
  info->type = _NNS_INT32;
  gst_tensor_parse_dimension ("40", info->dimension);

  data_size = gst_tensor_info_get_size (info);
  data = g_malloc0 (data_size);
  for (i = 0; i < 40U; i++)
    ((gint32 *) data)[i] = (i % 7U == 0U) ? (gint32) (i + 1) : 0;

  return gst_memory_new_wrapped (
      GST_MEMORY_FLAG_READONLY, data, data_size, 0, data_size, data, g_free);
}

/**
 * @brief Wrap a single memory into a new buffer.
 */
static GstBuffer *
_sparse_new_buffer (GstMemory *mem)
{
  GstBuffer *buf = gst_buffer_new ();

  gst_buffer_append_memory (buf, mem);
  return buf;
}

/**
 * @brief Compare a dense memory with the reference data of the sparse tests.
 */
static void
_sparse_check_dense_memory (GstMemory *mem)
{
  GstMapInfo map;
  guint i;

  ASSERT_TRUE (gst_memory_map (mem, &map, GST_MAP_READ));
  ASSERT_EQ (map.size, 40U * sizeof (gint32));
  for (i = 0; i < 40U; i++)
    EXPECT_EQ (((gint32 *) map.data)[i], (i % 7U == 0U) ? (gint32) (i + 1) : 0);
  gst_memory_unmap (mem, &map);
}

/**
 * @brief Create a sparse tensor memory holding the reference data.
 */
static GstMemory *
_sparse_new_sparse_memory (GstTensorInfo *info)
{
  GstMemory *dense, *sparse;
  GstTensorMetaInfo meta;

  dense = _sparse_new_dense_memory (info);
  gst_tensor_info_convert_to_meta (info, &meta);
  meta.format = _NNS_TENSOR_FORMAT_SPARSE;
  meta.media_type = _NNS_TENSOR;

  sparse = gst_tensor_sparse_from_dense (&meta, dense);
  gst_memory_unref (dense);

  return sparse;
}

/**
 * @brief Test for tensor_sparse_enc, encoded buffer is pushed to the src pad.
 */
TEST (testTensorSparse, encPushBuffer)
{
  GstHarness *h;
  GstBuffer *out;
  GstMemory *dense;
  GstTensorInfo info;
  GstTensorMetaInfo meta;

  h = gst_harness_new ("tensor_sparse_enc");
  ASSERT_TRUE (h != NULL);

  gst_harness_set_src_caps_str (h, SPARSE_DENSE_CAPS_STR);

  ASSERT_EQ (gst_harness_push (h, _sparse_new_buffer (_sparse_new_dense_memory (&info))),
      GST_FLOW_OK);
  EXPECT_EQ (gst_harness_buffers_received (h), 1U);

  out = gst_harness_pull (h);
  ASSERT_TRUE (out != NULL);
  ASSERT_EQ (gst_buffer_n_memory (out), 1U);

  gst_tensor_meta_info_init (&meta);
  dense = gst_tensor_sparse_to_dense (&meta, gst_buffer_peek_memory (out, 0));
  ASSERT_TRUE (dense != NULL);
  _sparse_check_dense_memory (dense);

  gst_memory_unref (dense);
  gst_buffer_unref (out);
  gst_tensor_info_free (&info);
  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_sparse_enc, the output buffer is not unreffed twice
 *        when the downstream push fails.
 */
TEST (testTensorSparse, encPushFailure_n)
{
  GstHarness *h;
  GstPad *srcpad;
  GstTensorInfo info;
  sparse_probe_data_s pdata = { NULL, 0U };

  h = gst_harness_new ("tensor_sparse_enc");
  ASSERT_TRUE (h != NULL);

  srcpad = gst_element_get_static_pad (h->element, "src");
  ASSERT_TRUE (srcpad != NULL);
  gst_pad_add_probe (
      srcpad, GST_PAD_PROBE_TYPE_BUFFER, _sparse_probe_ref_buffer, &pdata, NULL);

  gst_harness_set_src_caps_str (h, SPARSE_DENSE_CAPS_STR);

  /* A deactivated peer fails the push, as a shutdown or seek does. */
  gst_pad_set_active (h->sinkpad, FALSE);

  EXPECT_EQ (gst_harness_push (h, _sparse_new_buffer (_sparse_new_dense_memory (&info))),
      GST_FLOW_FLUSHING);

  ASSERT_EQ (pdata.received, 1U);
  ASSERT_TRUE (pdata.buffer != NULL);
  EXPECT_EQ (GST_MINI_OBJECT_REFCOUNT_VALUE (pdata.buffer), 2);

  gst_buffer_unref (pdata.buffer);
  gst_buffer_unref (pdata.buffer);
  gst_object_unref (srcpad);
  gst_tensor_info_free (&info);
  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_sparse_dec, decoded buffer is pushed to the src pad.
 */
TEST (testTensorSparse, decPushBuffer)
{
  GstHarness *h;
  GstBuffer *out;
  GstMemory *sparse;
  GstTensorInfo info;

  h = gst_harness_new ("tensor_sparse_dec");
  ASSERT_TRUE (h != NULL);

  gst_harness_set_sink_caps_str (h, SPARSE_DENSE_CAPS_STR);
  gst_harness_set_src_caps_str (h, "other/tensors,format=sparse,framerate=0/1");

  sparse = _sparse_new_sparse_memory (&info);
  ASSERT_TRUE (sparse != NULL);

  ASSERT_EQ (gst_harness_push (h, _sparse_new_buffer (sparse)), GST_FLOW_OK);
  EXPECT_EQ (gst_harness_buffers_received (h), 1U);

  out = gst_harness_pull (h);
  ASSERT_TRUE (out != NULL);
  ASSERT_EQ (gst_buffer_n_memory (out), 1U);
  _sparse_check_dense_memory (gst_buffer_peek_memory (out, 0));

  gst_buffer_unref (out);
  gst_tensor_info_free (&info);
  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_sparse_dec, the output buffer is not unreffed twice
 *        when the downstream push fails.
 */
TEST (testTensorSparse, decPushFailure_n)
{
  GstHarness *h;
  GstPad *srcpad;
  GstMemory *sparse;
  GstTensorInfo info;
  sparse_probe_data_s pdata = { NULL, 0U };

  h = gst_harness_new ("tensor_sparse_dec");
  ASSERT_TRUE (h != NULL);

  srcpad = gst_element_get_static_pad (h->element, "src");
  ASSERT_TRUE (srcpad != NULL);
  gst_pad_add_probe (
      srcpad, GST_PAD_PROBE_TYPE_BUFFER, _sparse_probe_ref_buffer, &pdata, NULL);

  gst_harness_set_sink_caps_str (h, SPARSE_DENSE_CAPS_STR);
  gst_harness_set_src_caps_str (h, "other/tensors,format=sparse,framerate=0/1");

  sparse = _sparse_new_sparse_memory (&info);
  ASSERT_TRUE (sparse != NULL);

  /* A deactivated peer fails the push, as a shutdown or seek does. */
  gst_pad_set_active (h->sinkpad, FALSE);

  EXPECT_EQ (gst_harness_push (h, _sparse_new_buffer (sparse)), GST_FLOW_FLUSHING);

  ASSERT_EQ (pdata.received, 1U);
  ASSERT_TRUE (pdata.buffer != NULL);
  EXPECT_EQ (GST_MINI_OBJECT_REFCOUNT_VALUE (pdata.buffer), 2);

  gst_buffer_unref (pdata.buffer);
  gst_buffer_unref (pdata.buffer);
  gst_object_unref (srcpad);
  gst_tensor_info_free (&info);
  gst_harness_teardown (h);
}

/**
 * @brief Refuse a sparse tensor that exceeds the negotiated dense size before
 *        allocating its decoded output.
 */
TEST (testTensorSparse, decConfigMismatch_n)
{
  GstHarness *h;
  GstMemory *sparse;
  GstTensorInfo info;

  h = gst_harness_new ("tensor_sparse_dec");
  ASSERT_TRUE (h != NULL);

  /* Downstream expects 20 elements while the buffer decodes into 40. */
  gst_harness_set_sink_caps_str (h,
      "other/tensors,format=static,num_tensors=1,"
      "dimensions=(string)20:1:1:1,types=(string)int32,framerate=0/1");
  gst_harness_set_src_caps_str (h, "other/tensors,format=sparse,framerate=0/1");

  sparse = _sparse_new_sparse_memory (&info);
  ASSERT_TRUE (sparse != NULL);

  EXPECT_EQ (gst_harness_push (h, _sparse_new_buffer (sparse)), GST_FLOW_ERROR);
  EXPECT_EQ (gst_harness_buffers_received (h), 0U);

  gst_tensor_info_free (&info);
  gst_harness_teardown (h);
}

/**
 * @brief Number of GStreamer critical logs of a tensor_sparse test.
 */
static guint sparse_gst_critical_count;

/**
 * @brief Last critical message of the GStreamer domain, for diagnostics.
 */
static gchar sparse_gst_critical_msg[256];

/**
 * @brief Log handler counting the critical logs of the GStreamer domain.
 * @details A buffer released one time too many makes gst_mini_object_unref()
 * log 'assertion refcount > 0 failed' there, so a zero count is what tells the
 * error paths apart from a double unref.
 */
static void
_sparse_count_gst_critical (const gchar *domain, GLogLevelFlags level,
    const gchar *message, gpointer udata)
{
  UNUSED (domain);
  UNUSED (udata);

  if (level & G_LOG_LEVEL_CRITICAL) {
    sparse_gst_critical_count++;
    g_strlcpy (sparse_gst_critical_msg, message, sizeof (sparse_gst_critical_msg));
  }
}

/**
 * @brief Start counting the critical logs of the GStreamer domain.
 * @details The counter is proven live before it is used, so that a handler that
 * silently stops matching cannot turn the zero-critical assertions into no-ops.
 */
static guint
_sparse_watch_gst_critical (void)
{
  guint handler = g_log_set_handler ("GStreamer",
      (GLogLevelFlags) (G_LOG_LEVEL_CRITICAL | G_LOG_FLAG_FATAL | G_LOG_FLAG_RECURSION),
      _sparse_count_gst_critical, NULL);
  GLogLevelFlags fatal_mask;

  sparse_gst_critical_count = 0;
  fatal_mask = g_log_set_always_fatal ((GLogLevelFlags) G_LOG_FATAL_MASK);
  g_log ("GStreamer", G_LOG_LEVEL_CRITICAL, "tensor_sparse test: counter self-check");
  g_log_set_always_fatal (fatal_mask);
  EXPECT_EQ (sparse_gst_critical_count, 1U);

  sparse_gst_critical_count = 0;
  sparse_gst_critical_msg[0] = '\0';
  return handler;
}

/**
 * @brief Test for tensor_sparse_dec, a buffer that carries no valid meta header
 *        is rejected and its output buffer is released exactly once.
 */
TEST (testTensorSparse, decInvalidSparseData_n)
{
  GstHarness *h;
  GstBuffer *in;
  guint handler, i;
  const gsize data_size = 200U;

  h = gst_harness_new ("tensor_sparse_dec");
  ASSERT_TRUE (h != NULL);

  /* Sink caps avoid the unfixed-caps critical, which would be counted below. */
  gst_harness_set_sink_caps_str (h, SPARSE_DENSE_CAPS_STR);
  gst_harness_set_src_caps_str (h, "other/tensors,format=sparse,framerate=0/1");

  /* Two memories: gst_tensor_buffer_from_config() passes the buffer through. */
  in = gst_buffer_new ();
  for (i = 0; i < 2U; i++) {
    gpointer data = g_malloc0 (data_size);

    gst_buffer_append_memory (in, gst_memory_new_wrapped (GST_MEMORY_FLAG_READONLY,
                                      data, data_size, 0, data_size, data, g_free));
  }

  handler = _sparse_watch_gst_critical ();
  EXPECT_EQ (gst_harness_push (h, in), GST_FLOW_ERROR);
  g_log_remove_handler ("GStreamer", handler);

  EXPECT_EQ (sparse_gst_critical_count, 0U) << sparse_gst_critical_msg;
  EXPECT_EQ (gst_harness_buffers_received (h), 0U);

  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_sparse_enc, a tensor type the encoder cannot handle is
 *        rejected and its output buffer is released exactly once.
 */
TEST (testTensorSparse, encUnsupportedType_n)
{
  GstHarness *h;
  GstMemory *mem;
  gpointer data;
  guint handler;
  const gsize data_size = 40U * 2U;

  h = gst_harness_new ("tensor_sparse_enc");
  ASSERT_TRUE (h != NULL);

  /* float16 has no case in gst_tensor_sparse_from_dense(). */
  gst_harness_set_src_caps_str (h,
      "other/tensors,format=static,num_tensors=1,"
      "dimensions=(string)40:1:1:1,types=(string)float16,framerate=0/1");

  data = g_malloc0 (data_size);
  mem = gst_memory_new_wrapped (
      GST_MEMORY_FLAG_READONLY, data, data_size, 0, data_size, data, g_free);

  handler = _sparse_watch_gst_critical ();
  EXPECT_EQ (gst_harness_push (h, _sparse_new_buffer (mem)), GST_FLOW_ERROR);
  g_log_remove_handler ("GStreamer", handler);

  EXPECT_EQ (sparse_gst_critical_count, 0U) << sparse_gst_critical_msg;
  EXPECT_EQ (gst_harness_buffers_received (h), 0U);

  gst_harness_teardown (h);
}

/**
 * @brief Build a sparse int32 tensor memory from the given header fields.
 * @details Unlike _sparse_new_sparse_memory(), the header fields and the size
 * of the memory are set independently of each other, so that a header
 * describing more data than the memory holds can be handed to the decoder.
 * @param dimension the dimension the meta info declares
 * @param nnz the number of non-zero elements the meta info declares
 * @param indices the indices to write after the values, NULL to leave them 0
 * @param size the number of bytes the memory actually holds
 */
static GstMemory *
_sparse_new_raw_memory_dim (const gchar *dimension, guint nnz, const guint *indices, gsize size)
{
  GstTensorMetaInfo meta;
  guint8 *data;
  gsize header_size;

  gst_tensor_meta_info_init (&meta);
  meta.type = _NNS_INT32;
  gst_tensor_parse_dimension (dimension, meta.dimension);
  meta.format = _NNS_TENSOR_FORMAT_SPARSE;
  meta.media_type = _NNS_TENSOR;
  meta.sparse_info.nnz = nnz;

  header_size = gst_tensor_meta_info_get_header_size (&meta);
  data = (guint8 *) g_malloc0 (size);

  if (size >= header_size) {
    gst_tensor_meta_info_update_header (&meta, data);

    if (indices && size >= header_size + (gsize) nnz * (sizeof (gint32) + sizeof (guint)))
      memcpy (data + header_size + (gsize) nnz * sizeof (gint32), indices,
          (gsize) nnz * sizeof (guint));
  }

  return gst_memory_new_wrapped ((GstMemoryFlags) 0, data, size, 0, size, data, g_free);
}

/**
 * @brief Build a sparse int32 tensor memory of a one-dimensional tensor.
 */
static GstMemory *
_sparse_new_raw_memory (guint element_count, guint nnz, const guint *indices, gsize size)
{
  GstMemory *mem;
  gchar *dim_str = g_strdup_printf ("%u", element_count);

  mem = _sparse_new_raw_memory_dim (dim_str, nnz, indices, size);
  g_free (dim_str);

  return mem;
}

/**
 * @brief Test for tensor_sparse util, a memory too short to hold a meta header.
 * @details Without the length check gst_tensor_meta_info_parse_header() reads
 * 88 bytes out of the 64 the memory holds, which only valgrind reports.
 */
TEST (testTensorSparse, utilToDenseShortHeader_n)
{
  GstTensorMetaInfo meta;
  GstMemory *in, *out;

  in = _sparse_new_raw_memory (40U, 0U, NULL, 64U);
  ASSERT_TRUE (in != NULL);

  out = gst_tensor_sparse_to_dense (&meta, in);
  EXPECT_TRUE (out == NULL);

  gst_memory_unref (in);
}

/**
 * @brief Fill the given bytes with the start of a valid sparse int32 header.
 * @details The header declares 40 elements and no non-zero one, and is cut to
 * the given size, so that a memory can hold every field the parse reads while
 * being shorter than the header it describes.
 * @param data the bytes to fill
 * @param size the number of header bytes to copy, at most the header size
 */
static void
_sparse_fill_truncated_header (guint8 *data, gsize size)
{
  GstTensorMetaInfo meta;
  guint8 header[128];

  gst_tensor_meta_info_init (&meta);
  meta.type = _NNS_INT32;
  gst_tensor_parse_dimension ("40", meta.dimension);
  meta.format = _NNS_TENSOR_FORMAT_SPARSE;
  meta.media_type = _NNS_TENSOR;
  meta.sparse_info.nnz = 0U;

  ASSERT_LE (gst_tensor_meta_info_get_header_size (&meta), sizeof (header));
  ASSERT_LE (size, sizeof (header));
  ASSERT_TRUE (gst_tensor_meta_info_update_header (&meta, header));
  memcpy (data, header, size);
}

/**
 * @brief Test for tensor_sparse util, a memory that holds every field of a
 *        header but is shorter than the header itself.
 * @details gst_tensor_meta_info_parse_header() reads 88 bytes, so a 100-byte
 * memory parses as a valid header whose payload starts at byte 128, past the
 * end of the memory. Without the length check map.size - header_size
 * underflows, the payload bound passes, and the memory decodes into a whole
 * tensor. utilToDenseShortHeader_n covers a memory shorter than what the parse
 * reads; this covers the one in between.
 */
TEST (testTensorSparse, utilToDenseTruncatedHeader_n)
{
  GstTensorMetaInfo meta;
  GstMemory *in, *out;
  guint8 *data;
  const gsize size = 100U;

  data = (guint8 *) g_malloc0 (size);
  _sparse_fill_truncated_header (data, size);
  in = gst_memory_new_wrapped ((GstMemoryFlags) 0, data, size, 0, size, data, g_free);

  out = gst_tensor_sparse_to_dense (&meta, in);
  EXPECT_TRUE (out == NULL);
  if (out)
    gst_memory_unref (out);

  gst_memory_unref (in);
}

/**
 * @brief Test for tensor_sparse util, a header declaring more data than the
 *        memory holds.
 */
TEST (testTensorSparse, utilToDenseShortPayload_n)
{
  GstTensorMetaInfo meta;
  GstMemory *in, *out;

  /* 1000 non-zero elements need 128 + 1000 * 8 bytes, the memory holds 200. */
  in = _sparse_new_raw_memory (40U, 1000U, NULL, 200U);
  ASSERT_TRUE (in != NULL);

  out = gst_tensor_sparse_to_dense (&meta, in);
  EXPECT_TRUE (out == NULL);

  gst_memory_unref (in);
}

/**
 * @brief Test for tensor_sparse util, a non-zero count that overflows the
 *        offset of the index array.
 */
TEST (testTensorSparse, utilToDenseNnzOverflow_n)
{
  GstTensorMetaInfo meta;
  GstMemory *in, *out;

  in = _sparse_new_raw_memory (40U, G_MAXUINT32, NULL, 136U);
  ASSERT_TRUE (in != NULL);

  out = gst_tensor_sparse_to_dense (&meta, in);
  EXPECT_TRUE (out == NULL);

  gst_memory_unref (in);
}

/**
 * @brief Test for tensor_sparse util, an index past the end of the dense tensor.
 * @details The index is the offset of the write into the decoded tensor, so
 * without the bound check this writes about 2 GB past a 160-byte allocation.
 */
TEST (testTensorSparse, utilToDenseIndexOutOfRange_n)
{
  GstTensorMetaInfo meta;
  GstMemory *in, *out;
  const guint indices[] = { 0x20000000U };

  in = _sparse_new_raw_memory (40U, 1U, indices, 136U);
  ASSERT_TRUE (in != NULL);

  out = gst_tensor_sparse_to_dense (&meta, in);
  EXPECT_TRUE (out == NULL);

  gst_memory_unref (in);
}

/**
 * @brief Test for tensor_sparse util, a header of a version this build cannot
 *        size.
 * @details gst_tensor_meta_info_validate() asks only for the magic of the
 * version marker, while gst_tensor_meta_info_get_header_size() answers 128 for
 * version 1 and 0 for every other. A header of an unknown version therefore
 * validated and then placed the payload at offset 0, so the header itself was
 * decoded as tensor data. Reported as item A7 of #4920, and refused here
 * because the offset of the payload is what this function is bounding.
 */
TEST (testTensorSparse, utilToDenseUnknownVersion_n)
{
  GstTensorMetaInfo meta;
  GstMemory *in, *out;
  GstMapInfo map;

  /* no non-zero element, so only the version decides the result */
  in = _sparse_new_raw_memory (40U, 0U, NULL, 136U);
  ASSERT_TRUE (in != NULL);

  /* the magic of the version marker, with a major version of 0 */
  ASSERT_TRUE (gst_memory_map (in, &map, GST_MAP_WRITE));
  ((uint32_t *) map.data)[1] = 0xDE000000U;
  gst_memory_unmap (in, &map);

  out = gst_tensor_sparse_to_dense (&meta, in);
  EXPECT_TRUE (out == NULL);

  gst_memory_unref (in);
}

/**
 * @brief Test for tensor_sparse util, a dimension whose byte size has overflowed.
 * @details gst_tensor_meta_info_get_data_size() multiplies the element count by
 * the element size in a gsize, so a dimension can name more elements than the
 * size of the tensor it computes: 3340214413 x 1380655685 int32 elements are
 * 2^62 + 1, whose 2^64 + 4 bytes wrap to 4. Bounding the indices by the element
 * count alone would let an index of 2^62 through and write it into a four-byte
 * allocation. The same wrap happens far sooner where gsize is 32 bits, which
 * the armv7l build of the Tizen target is.
 */
TEST (testTensorSparse, utilToDenseDimensionOverflow_n)
{
  GstTensorMetaInfo meta;
  GstMemory *in, *out;
  const guint indices[] = { 0x20000000U };

  in = _sparse_new_raw_memory_dim ("3340214413:1380655685", 1U, indices, 136U);
  ASSERT_TRUE (in != NULL);

  out = gst_tensor_sparse_to_dense (&meta, in);
  EXPECT_TRUE (out == NULL);

  gst_memory_unref (in);
}

/**
 * @brief Test for tensor_sparse util, the last valid index is still decoded.
 */
TEST (testTensorSparse, utilToDenseLastIndex)
{
  GstTensorMetaInfo meta;
  GstMemory *in, *out;
  GstMapInfo map;
  const guint indices[] = { 39U };

  in = _sparse_new_raw_memory (40U, 1U, indices, 136U);
  ASSERT_TRUE (in != NULL);

  out = gst_tensor_sparse_to_dense (&meta, in);
  ASSERT_TRUE (out != NULL);

  ASSERT_TRUE (gst_memory_map (out, &map, GST_MAP_READ));
  EXPECT_EQ (map.size, 40U * sizeof (gint32));
  gst_memory_unmap (out, &map);

  gst_memory_unref (out);
  gst_memory_unref (in);
}

/**
 * @brief Test for tensor_sparse util, a dense memory shorter than the meta info.
 * @details Without the length check the encoder reads 64 MB out of the 64 bytes
 * the memory holds.
 */
TEST (testTensorSparse, utilFromDenseShortMemory_n)
{
  GstTensorMetaInfo meta;
  GstMemory *in, *out;
  guint8 *data;
  const gsize data_size = 64U;

  gst_tensor_meta_info_init (&meta);
  meta.type = _NNS_INT32;
  gst_tensor_parse_dimension ("16777216", meta.dimension);
  meta.media_type = _NNS_TENSOR;

  data = (guint8 *) g_malloc0 (data_size);
  in = gst_memory_new_wrapped (
      GST_MEMORY_FLAG_READONLY, data, data_size, 0, data_size, data, g_free);

  out = gst_tensor_sparse_from_dense (&meta, in);
  EXPECT_TRUE (out == NULL);

  gst_memory_unref (in);
}

/**
 * @brief Test for tensor_sparse_dec, a flexible buffer whose last bytes cannot
 *        hold a whole tensor.
 * @details gst_tensor_buffer_from_config() hands the bytes after the last
 * tensor it can size to the caller as one more memory, and leaves it to the
 * caller to refuse them. Here they are a 100-byte tail carrying a valid header,
 * which the decoder has to refuse after it has already decoded the tensor
 * before it. Without the length check the tail decodes into a second tensor,
 * the buffer no longer matches the negotiated config, and it is dropped with
 * GST_FLOW_OK instead of being reported. The split is checked first, so that
 * the case cannot keep passing by another route if that contract changes.
 */
TEST (testTensorSparse, decTrailingRemainder_n)
{
  GstHarness *h;
  GstMemory *sparse, *all;
  GstBuffer *in, *split;
  GstCaps *caps;
  GstMapInfo smap, amap;
  GstTensorInfo info;
  GstTensorsConfig config;
  gsize sparse_size;
  guint handler;
  const gsize tail = 100U;

  h = gst_harness_new ("tensor_sparse_dec");
  ASSERT_TRUE (h != NULL);

  gst_harness_set_sink_caps_str (h, SPARSE_DENSE_CAPS_STR);
  gst_harness_set_src_caps_str (h, "other/tensors,format=sparse,framerate=0/1");

  sparse = _sparse_new_sparse_memory (&info);
  ASSERT_TRUE (sparse != NULL);
  ASSERT_TRUE (gst_memory_map (sparse, &smap, GST_MAP_READ));

  /* one memory: a whole sparse tensor, then a tail shorter than a header */
  all = gst_allocator_alloc (NULL, smap.size + tail, NULL);
  ASSERT_TRUE (gst_memory_map (all, &amap, GST_MAP_WRITE));
  memcpy (amap.data, smap.data, smap.size);
  _sparse_fill_truncated_header (amap.data + smap.size, tail);
  sparse_size = smap.size;
  gst_memory_unmap (all, &amap);
  gst_memory_unmap (sparse, &smap);
  gst_memory_unref (sparse);

  in = gst_buffer_new ();
  gst_buffer_append_memory (in, all);

  /* the premise: the decoder is handed the tensor and the tail as two memories */
  caps = gst_caps_from_string ("other/tensors,format=sparse,framerate=0/1");
  ASSERT_TRUE (gst_tensors_config_from_caps (&config, caps, TRUE));
  gst_caps_unref (caps);
  split = gst_tensor_buffer_from_config (gst_buffer_ref (in), &config);
  ASSERT_TRUE (split != NULL);
  ASSERT_EQ (gst_buffer_n_memory (split), 2U);
  EXPECT_EQ (gst_memory_get_sizes (gst_buffer_peek_memory (split, 0), NULL, NULL), sparse_size);
  EXPECT_EQ (gst_memory_get_sizes (gst_buffer_peek_memory (split, 1), NULL, NULL), tail);
  gst_buffer_unref (split);
  gst_tensors_config_free (&config);

  handler = _sparse_watch_gst_critical ();
  EXPECT_EQ (gst_harness_push (h, in), GST_FLOW_ERROR);
  g_log_remove_handler ("GStreamer", handler);

  EXPECT_EQ (sparse_gst_critical_count, 0U) << sparse_gst_critical_msg;
  EXPECT_EQ (gst_harness_buffers_received (h), 0U);

  gst_tensor_info_free (&info);
  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_sparse_dec, a buffer that cannot be split into the
 *        tensors of the negotiated config.
 * @details The single memory carries two meta headers, the second of which
 * declares more data than is left, so gst_tensor_buffer_from_config() fails.
 */
TEST (testTensorSparse, decBufferFromConfigFailure_n)
{
  GstHarness *h;
  GstBuffer *in;
  GstMemory *mem;
  GstMapInfo map;
  GstTensorMetaInfo meta;
  guint handler;
  guint8 *data;
  const gsize data_size = 300U;

  h = gst_harness_new ("tensor_sparse_dec");
  ASSERT_TRUE (h != NULL);

  gst_harness_set_sink_caps_str (h, SPARSE_DENSE_CAPS_STR);
  gst_harness_set_src_caps_str (h, "other/tensors,format=sparse,framerate=0/1");

  data = (guint8 *) g_malloc0 (data_size);
  mem = gst_memory_new_wrapped (
      (GstMemoryFlags) 0, data, data_size, 0, data_size, data, g_free);
  ASSERT_TRUE (gst_memory_map (mem, &map, GST_MAP_WRITE));

  gst_tensor_meta_info_init (&meta);
  meta.type = _NNS_INT32;
  gst_tensor_parse_dimension ("40", meta.dimension);
  meta.format = _NNS_TENSOR_FORMAT_SPARSE;
  meta.media_type = _NNS_TENSOR;

  /* 128 + 2 * 8 bytes, so the second header starts at 144. */
  meta.sparse_info.nnz = 2U;
  gst_tensor_meta_info_update_header (&meta, map.data);

  /* 128 + 1000 * 8 bytes, far past the 156 bytes that are left. */
  meta.sparse_info.nnz = 1000U;
  gst_tensor_meta_info_update_header (&meta, map.data + 144U);

  gst_memory_unmap (mem, &map);

  in = gst_buffer_new ();
  gst_buffer_append_memory (in, mem);

  handler = _sparse_watch_gst_critical ();
  EXPECT_EQ (gst_harness_push (h, in), GST_FLOW_ERROR);
  g_log_remove_handler ("GStreamer", handler);

  EXPECT_EQ (sparse_gst_critical_count, 0U) << sparse_gst_critical_msg;
  EXPECT_EQ (gst_harness_buffers_received (h), 0U);

  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_sparse_enc, a buffer smaller than the negotiated caps.
 */
TEST (testTensorSparse, encBufferFromConfigFailure_n)
{
  GstHarness *h;
  GstMemory *mem;
  gpointer data;
  guint handler;
  const gsize data_size = 16U;

  h = gst_harness_new ("tensor_sparse_enc");
  ASSERT_TRUE (h != NULL);

  /* Two tensors of 160 bytes are declared, one memory of 16 bytes is pushed. */
  gst_harness_set_src_caps_str (h, "other/tensors,format=static,num_tensors=2,"
                                   "dimensions=(string)40:1:1:1.40:1:1:1,types=(string)int32.int32,"
                                   "framerate=0/1");

  data = g_malloc0 (data_size);
  mem = gst_memory_new_wrapped (
      GST_MEMORY_FLAG_READONLY, data, data_size, 0, data_size, data, g_free);

  handler = _sparse_watch_gst_critical ();
  EXPECT_EQ (gst_harness_push (h, _sparse_new_buffer (mem)), GST_FLOW_ERROR);
  g_log_remove_handler ("GStreamer", handler);

  EXPECT_EQ (sparse_gst_critical_count, 0U) << sparse_gst_critical_msg;
  EXPECT_EQ (gst_harness_buffers_received (h), 0U);

  gst_harness_teardown (h);
}

/**
 * @brief Number of the glib critical logs raised by gst_pad_set_caps().
 */
static guint sparse_setcaps_critical_count;

/**
 * @brief Log handler counting the caps assertions of gst_pad_set_caps().
 * @details gst_pad_set_caps() is a static inline of gstcompat.h, so it is
 * compiled into the caller rather than into GStreamer, and nnstreamer defines
 * no G_LOG_DOMAIN of its own; its assertion therefore lands in the default
 * domain, where the elements' own error messages are. Matching the name of the
 * function is what keeps the two apart.
 */
static void
_sparse_count_setcaps_critical (const gchar *domain, GLogLevelFlags level,
    const gchar *message, gpointer udata)
{
  UNUSED (domain);
  UNUSED (udata);

  if ((level & G_LOG_LEVEL_CRITICAL) && message && strstr (message, "gst_pad_set_caps") != NULL)
    sparse_setcaps_critical_count++;
}

/**
 * @brief Start counting the caps assertions, proving the counter live first.
 */
static guint
_sparse_watch_setcaps_critical (void)
{
  guint handler = g_log_set_handler (NULL,
      (GLogLevelFlags) (G_LOG_LEVEL_CRITICAL | G_LOG_FLAG_FATAL | G_LOG_FLAG_RECURSION),
      _sparse_count_setcaps_critical, NULL);
  GLogLevelFlags fatal_mask;

  sparse_setcaps_critical_count = 0;
  fatal_mask = g_log_set_always_fatal ((GLogLevelFlags) G_LOG_FATAL_MASK);
  g_critical ("tensor_sparse test: gst_pad_set_caps counter self-check");
  g_log_set_always_fatal (fatal_mask);
  EXPECT_EQ (sparse_setcaps_critical_count, 1U);

  sparse_setcaps_critical_count = 0;
  return handler;
}

/**
 * @brief Test for tensor_sparse_dec, caps that cannot be read into a config are
 *        refused rather than kept.
 * @details gst_harness_push_event() reports success either way, so what the
 * refusal changes is that the pad does not end up carrying caps the element
 * cannot work with.
 */
TEST (testTensorSparse, decUnreadableCaps_n)
{
  GstHarness *h;
  GstPad *sinkpad;
  GstCaps *caps, *current;

  h = gst_harness_new ("tensor_sparse_dec");
  ASSERT_TRUE (h != NULL);

  /* a sparse stream with no framerate, which no config can be built from */
  caps = gst_caps_from_string ("other/tensors,format=sparse");
  gst_harness_push_event (h, gst_event_new_caps (caps));
  gst_caps_unref (caps);

  sinkpad = gst_element_get_static_pad (h->element, "sink");
  ASSERT_TRUE (sinkpad != NULL);

  current = gst_pad_get_current_caps (sinkpad);
  EXPECT_TRUE (current == NULL);
  if (current)
    gst_caps_unref (current);

  gst_object_unref (sinkpad);
  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_sparse_dec, a downstream that leaves the decoded caps
 *        unfixed is negotiated without a caps assertion.
 * @details The tensors a sparse buffer decodes into are described by the buffer
 * itself, so a downstream that does not constrain them leaves the config read
 * back from the peer unfixed, and the caps built from it are not fixed either.
 * They used to go straight into gst_pad_set_caps(), which rejects them with an
 * assertion. The SSAT cases of tests/nnstreamer_sparse carry a caps filter that
 * fixes the caps, which is why nothing had caught this.
 */
TEST (testTensorSparse, decUnfixedSrcCaps_n)
{
  GstHarness *h;
  guint handler;

  h = gst_harness_new ("tensor_sparse_dec");
  ASSERT_TRUE (h != NULL);

  handler = _sparse_watch_setcaps_critical ();
  /* no sink caps, so the peer of the src pad keeps its template caps */
  gst_harness_set_src_caps_str (h, "other/tensors,format=sparse,framerate=0/1");
  g_log_remove_handler (NULL, handler);

  EXPECT_EQ (sparse_setcaps_critical_count, 0U);

  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_sparse_dec, a pipeline that never negotiates fails
 *        without raising a critical.
 * @details tensor_sparse_enc does not carry the framerate of the stream into
 * its sparse src caps, so a decoder linked to it directly is negotiated with a
 * config it cannot validate. gst_tensor_buffer_from_config() then returns NULL
 * for every buffer, which the chain used to count the tensors of and unref, so
 * glib reported two critical logs of the GStreamer domain per buffer and an
 * empty buffer went downstream. The SSAT cases of tests/nnstreamer_sparse cover
 * the same pipeline with the caps filter that makes it work.
 */
TEST (testTensorSparse, decUnnegotiatedPipeline_n)
{
  GstElement *pipeline;
  GstBus *bus;
  GstMessage *msg;
  guint handler;
  const gchar *str_pipeline
      = "videotestsrc num-buffers=1 ! "
        "video/x-raw,format=RGB,width=10,height=10,framerate=0/1 ! videoconvert ! "
        "tensor_converter ! tensor_sparse_enc ! tensor_sparse_dec ! fakesink";

  pipeline = gst_parse_launch (str_pipeline, NULL);
  ASSERT_TRUE (pipeline != nullptr);

  handler = _sparse_watch_gst_critical ();

  setPipelineStateSync (pipeline, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT);

  bus = gst_element_get_bus (pipeline);
  msg = gst_bus_timed_pop_filtered (bus, 10 * GST_SECOND,
      (GstMessageType) (GST_MESSAGE_EOS | GST_MESSAGE_ERROR));
  /* the pipeline has to settle either way, so a time-out is a failure of its own */
  EXPECT_TRUE (msg != nullptr);
  if (msg)
    gst_message_unref (msg);
  gst_object_unref (bus);

  setPipelineStateSync (pipeline, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT);
  g_log_remove_handler ("GStreamer", handler);

  EXPECT_EQ (sparse_gst_critical_count, 0U) << sparse_gst_critical_msg;

  gst_object_unref (pipeline);
}

/**
 * @brief The number of tensors of the tensor_sparse extra-tensor test.
 */
#define SPARSE_EXTRA_TENSORS_NUM (18U)

/**
 * @brief Create a sparse tensor memory of 40 int32, of which every @a stride-th
 *        element is non-zero.
 * @details With a stride of 10 the four non-zero elements encode into
 * 128 + 4 * 8 bytes, exactly the 160 bytes the dense tensor info declares; a
 * larger stride encodes into fewer bytes than that, which is what an extra
 * tensor of such a buffer has to be sized by (item A6 of #4920, issue #4934).
 */
static GstMemory *
_sparse_new_extra_memory (GstTensorInfo *info, guint stride)
{
  GstMemory *dense, *sparse;
  GstTensorMetaInfo meta;
  gpointer data;
  gsize data_size;
  guint i;

  gst_tensor_info_init (info);
  info->type = _NNS_INT32;
  gst_tensor_parse_dimension ("40", info->dimension);

  data_size = gst_tensor_info_get_size (info);
  data = g_malloc0 (data_size);
  for (i = 0; i < 40U; i++)
    ((gint32 *) data)[i] = (i % stride == 0U) ? (gint32) (i + 1) : 0;

  dense = gst_memory_new_wrapped (
      GST_MEMORY_FLAG_READONLY, data, data_size, 0, data_size, data, g_free);

  gst_tensor_info_convert_to_meta (info, &meta);
  meta.format = _NNS_TENSOR_FORMAT_SPARSE;
  meta.media_type = _NNS_TENSOR;

  sparse = gst_tensor_sparse_from_dense (&meta, dense);
  gst_memory_unref (dense);

  return sparse;
}

/**
 * @brief Test for tensor_sparse_dec, a buffer of more tensors than
 *        NNS_TENSOR_MEMORY_MAX is decoded and its tensors info is released.
 * @details The decoder allocates GstTensorsInfo.extra for the 17th tensor, so
 * this is the case in which the tensors info of the chain function has to be
 * freed. The leak itself is reported by the valgrind step of the CI.
 */
TEST (testTensorSparse, decExtraTensors)
{
  GstHarness *h;
  GstBuffer *in, *out;
  GstMemory *mem;
  GstMapInfo map;
  GstTensorsConfig config;
  GstTensorInfo *_info;
  guint i, j;

  h = gst_harness_new ("tensor_sparse_dec");
  ASSERT_TRUE (h != NULL);

  gst_tensors_config_init (&config);
  config.info.num_tensors = SPARSE_EXTRA_TENSORS_NUM;
  config.rate_n = 0;
  config.rate_d = 1;

  for (i = 0; i < SPARSE_EXTRA_TENSORS_NUM; i++) {
    _info = gst_tensors_info_get_nth_info (&config.info, i);
    _info->type = _NNS_INT32;
    gst_tensor_parse_dimension ("40", _info->dimension);
  }

  gst_harness_set_sink_caps (h, gst_tensors_caps_from_config (&config));
  gst_harness_set_src_caps_str (h, "other/tensors,format=sparse,framerate=0/1");

  in = gst_buffer_new ();
  for (i = 0; i < SPARSE_EXTRA_TENSORS_NUM; i++) {
    GstTensorInfo info;

    mem = _sparse_new_extra_memory (&info, 10U);
    ASSERT_TRUE (mem != NULL);
    ASSERT_TRUE (gst_tensor_buffer_append_memory (
        in, mem, gst_tensors_info_get_nth_info (&config.info, i)));
    gst_tensor_info_free (&info);
  }
  ASSERT_EQ (gst_tensor_buffer_get_count (in), SPARSE_EXTRA_TENSORS_NUM);

  ASSERT_EQ (gst_harness_push (h, in), GST_FLOW_OK);
  EXPECT_EQ (gst_harness_buffers_received (h), 1U);

  out = gst_harness_pull (h);
  ASSERT_TRUE (out != NULL);
  ASSERT_EQ (gst_tensor_buffer_get_count (out), SPARSE_EXTRA_TENSORS_NUM);

  for (i = 0; i < SPARSE_EXTRA_TENSORS_NUM; i++) {
    mem = gst_tensor_buffer_get_nth_memory (out, i);
    ASSERT_TRUE (mem != NULL);
    ASSERT_TRUE (gst_memory_map (mem, &map, GST_MAP_READ));
    ASSERT_EQ (map.size, 40U * sizeof (gint32));
    for (j = 0; j < 40U; j++)
      EXPECT_EQ (((gint32 *) map.data)[j], (j % 10U == 0U) ? (gint32) (j + 1) : 0);
    gst_memory_unmap (mem, &map);
    gst_memory_unref (mem);
  }

  gst_buffer_unref (out);
  gst_tensors_config_free (&config);
  gst_harness_teardown (h);
}

/**
 * @brief Test for tensor_sparse_dec, the extra tensors of a buffer are shorter
 *        than the dense tensors they encode.
 * @details A single non-zero element encodes into 136 bytes where the dense
 * tensor is 160, so the buffer only reads back when each extra tensor is sized
 * by the memory that was appended (item A6 of #4920, issue #4934).
 */
TEST (testTensorSparse, decExtraTensorsShorterThanDense)
{
  GstHarness *h;
  GstBuffer *in, *out;
  GstMemory *mem;
  GstMapInfo map;
  GstTensorsConfig config;
  GstTensorInfo *_info;
  guint i, j;

  h = gst_harness_new ("tensor_sparse_dec");
  ASSERT_TRUE (h != NULL);

  gst_tensors_config_init (&config);
  config.info.num_tensors = SPARSE_EXTRA_TENSORS_NUM;
  config.rate_n = 0;
  config.rate_d = 1;

  for (i = 0; i < SPARSE_EXTRA_TENSORS_NUM; i++) {
    _info = gst_tensors_info_get_nth_info (&config.info, i);
    _info->type = _NNS_INT32;
    gst_tensor_parse_dimension ("40", _info->dimension);
  }

  gst_harness_set_sink_caps (h, gst_tensors_caps_from_config (&config));
  gst_harness_set_src_caps_str (h, "other/tensors,format=sparse,framerate=0/1");

  in = gst_buffer_new ();
  for (i = 0; i < SPARSE_EXTRA_TENSORS_NUM; i++) {
    GstTensorInfo info;

    mem = _sparse_new_extra_memory (&info, 40U);
    ASSERT_TRUE (mem != NULL);
    ASSERT_EQ (gst_memory_get_sizes (mem, NULL, NULL), (gsize) 136);
    ASSERT_TRUE (gst_tensor_buffer_append_memory (
        in, mem, gst_tensors_info_get_nth_info (&config.info, i)));
    gst_tensor_info_free (&info);
  }
  ASSERT_EQ (gst_tensor_buffer_get_count (in), SPARSE_EXTRA_TENSORS_NUM);

  ASSERT_EQ (gst_harness_push (h, in), GST_FLOW_OK);
  EXPECT_EQ (gst_harness_buffers_received (h), 1U);

  out = gst_harness_pull (h);
  ASSERT_TRUE (out != NULL);
  ASSERT_EQ (gst_tensor_buffer_get_count (out), SPARSE_EXTRA_TENSORS_NUM);

  for (i = 0; i < SPARSE_EXTRA_TENSORS_NUM; i++) {
    mem = gst_tensor_buffer_get_nth_memory (out, i);
    ASSERT_TRUE (mem != NULL);
    ASSERT_TRUE (gst_memory_map (mem, &map, GST_MAP_READ));
    ASSERT_EQ (map.size, 40U * sizeof (gint32));
    for (j = 0; j < 40U; j++)
      EXPECT_EQ (((gint32 *) map.data)[j], (j == 0U) ? (gint32) 1 : 0);
    gst_memory_unmap (mem, &map);
    gst_memory_unref (mem);
  }

  gst_buffer_unref (out);
  gst_tensors_config_free (&config);
  gst_harness_teardown (h);
}

/**
 * @brief Rendezvous used to set a property from the test thread exactly while
 *        the streaming thread is adding a source pad.
 */
typedef struct {
  GMutex lock;
  GCond cond;
  gboolean pad_added;
  gboolean prop_set;
  guint pads_added;
  guint pads_at_no_more;
} padRaceSync;

/**
 * @brief Handler of "pad-added", which runs on the streaming thread.
 */
static void
_pad_race_pad_added (GstElement *element, GstPad *pad, gpointer user_data)
{
  padRaceSync *sync = (padRaceSync *) user_data;
  gint64 until = g_get_monotonic_time () + TEST_TIMEOUT_LIMIT;

  UNUSED (element);
  UNUSED (pad);

  g_mutex_lock (&sync->lock);
  sync->pad_added = TRUE;
  sync->pads_added++;
  g_cond_broadcast (&sync->cond);
  while (!sync->prop_set) {
    if (!g_cond_wait_until (&sync->cond, &sync->lock, until))
      break;
  }
  g_mutex_unlock (&sync->lock);
}

/**
 * @brief Set the given property while the streaming thread is blocked in
 *        _pad_race_pad_added(), then release the streaming thread.
 * @return TRUE if the element reported a new pad before the time-out
 */
static gboolean
_pad_race_set_property (padRaceSync *sync, GstElement *element,
    const gchar *name, const gchar *value)
{
  gint64 until = g_get_monotonic_time () + TEST_TIMEOUT_LIMIT;
  gboolean pad_added;

  g_mutex_lock (&sync->lock);
  while (!sync->pad_added) {
    if (!g_cond_wait_until (&sync->cond, &sync->lock, until))
      break;
  }
  pad_added = sync->pad_added;
  g_mutex_unlock (&sync->lock);

  if (pad_added)
    g_object_set (G_OBJECT (element), name, value, NULL);

  g_mutex_lock (&sync->lock);
  sync->prop_set = TRUE;
  g_cond_broadcast (&sync->cond);
  g_mutex_unlock (&sync->lock);

  return pad_added;
}

/**
 * @brief Handler of "no-more-pads", which runs on the streaming thread.
 */
static void
_pad_race_no_more_pads (GstElement *element, gpointer user_data)
{
  padRaceSync *sync = (padRaceSync *) user_data;

  UNUSED (element);

  g_mutex_lock (&sync->lock);
  sync->pads_at_no_more = sync->pads_added;
  g_cond_broadcast (&sync->cond);
  g_mutex_unlock (&sync->lock);
}

/**
 * @brief Wait until the element reports that it has no more pads.
 * @return the number of pads it had added by then, 0 if it never reported
 */
static guint
_pad_race_wait_no_more_pads (padRaceSync *sync)
{
  gint64 until = g_get_monotonic_time () + TEST_TIMEOUT_LIMIT;
  guint pads;

  g_mutex_lock (&sync->lock);
  while (sync->pads_at_no_more == 0) {
    if (!g_cond_wait_until (&sync->cond, &sync->lock, until))
      break;
  }
  pads = sync->pads_at_no_more;
  g_mutex_unlock (&sync->lock);

  return pads;
}

/**
 * @brief Initialize the rendezvous.
 */
static void
_pad_race_sync_init (padRaceSync *sync)
{
  g_mutex_init (&sync->lock);
  g_cond_init (&sync->cond);
  sync->pad_added = FALSE;
  sync->prop_set = FALSE;
  sync->pads_added = 0;
  sync->pads_at_no_more = 0;
}

/**
 * @brief Release the rendezvous.
 */
static void
_pad_race_sync_clear (padRaceSync *sync)
{
  g_mutex_clear (&sync->lock);
  g_cond_clear (&sync->cond);
}

/**
 * @brief Set tensorpick while tensor_demux is creating its first source pad.
 * @details The application thread may touch a property at any time, and the
 *          first buffer keeps the streaming thread inside the pad creation for
 *          a long while (caps negotiation and the delayed link downstream).
 *          The buffer being demuxed fixed the selection before the pad it is
 *          creating was reported, so the racing set leaves it as it is.
 */
TEST (testTensorDemux, setTensorpickWhileAddingPad)
{
  gchar *pipeline_desc;
  GstElement *pipeline, *demux, *sink;
  padRaceSync sync;
  guint data_received = 0;
  gchar *tensorpick = NULL;

  _pad_race_sync_init (&sync);

  pipeline_desc = g_strdup (
      "videotestsrc num-buffers=3 ! "
      "video/x-raw,format=RGB,width=16,height=16,framerate=30/1 ! "
      "tensor_converter ! tensor_demux name=demux ! tensor_sink name=sinkx");
  pipeline = gst_parse_launch (pipeline_desc, NULL);
  g_free (pipeline_desc);
  ASSERT_TRUE (pipeline != NULL);

  demux = gst_bin_get_by_name (GST_BIN (pipeline), "demux");
  sink = gst_bin_get_by_name (GST_BIN (pipeline), "sinkx");
  ASSERT_TRUE (demux != NULL);
  ASSERT_TRUE (sink != NULL);

  g_signal_connect (demux, "pad-added", G_CALLBACK (_pad_race_pad_added), &sync);
  g_signal_connect (sink, "new-data", G_CALLBACK (count_output), &data_received);

  gst_element_set_state (pipeline, GST_STATE_PLAYING);
  EXPECT_TRUE (_pad_race_set_property (&sync, demux, "tensorpick", "0"));
  EXPECT_TRUE (wait_pipeline_process_buffers (&data_received, 1, TEST_TIMEOUT_LIMIT_MS));

  g_object_get (demux, "tensorpick", &tensorpick, NULL);
  EXPECT_STREQ (tensorpick, "");
  g_free (tensorpick);

  gst_element_set_state (pipeline, GST_STATE_NULL);
  gst_object_unref (sink);
  gst_object_unref (demux);
  gst_object_unref (pipeline);
  _pad_race_sync_clear (&sync);
}

/**
 * @brief Setting tensorpick again replaces the previous selection.
 */
TEST (testTensorDemux, setTensorpickTwice)
{
  GstElement *demux = gst_element_factory_make ("tensor_demux", NULL);
  gchar *tensorpick = NULL;

  ASSERT_TRUE (demux != NULL);
  gst_object_ref_sink (demux);

  g_object_set (demux, "tensorpick", "0,1", NULL);
  g_object_set (demux, "tensorpick", "2", NULL);

  g_object_get (demux, "tensorpick", &tensorpick, NULL);
  EXPECT_STREQ (tensorpick, "2");
  g_free (tensorpick);

  gst_object_unref (demux);
}

/**
 * @brief Count the segments the tensorseg of an element describes.
 */
static guint
_split_count_tensorseg (GstElement *element)
{
  gchar *tensorseg = NULL;
  gchar **strv;
  guint num;

  g_object_get (element, "tensorseg", &tensorseg, NULL);
  strv = g_strsplit (tensorseg, ",", -1);
  num = g_strv_length (strv);
  g_strfreev (strv);
  g_free (tensorseg);

  return num;
}

/**
 * @brief Set tensorseg while tensor_split is creating its first source pad.
 * @details The buffer being split fixed the rule before the pad it is creating
 *          was reported, so the racing set leaves the rule as it is.
 */
TEST (testTensorSplit, setTensorsegWhileAddingPad)
{
  gchar *pipeline_desc;
  GstElement *pipeline, *split, *sink;
  padRaceSync sync;
  guint data_received = 0;

  _pad_race_sync_init (&sync);

  pipeline_desc = g_strdup ("videotestsrc num-buffers=5 ! "
                            "video/x-raw,format=RGB,width=4,height=4,framerate=30/1 ! "
                            "tensor_converter ! tensor_split name=split tensorseg=3:4:4 ! "
                            "tensor_sink name=sinkx");
  pipeline = gst_parse_launch (pipeline_desc, NULL);
  g_free (pipeline_desc);
  ASSERT_TRUE (pipeline != NULL);

  split = gst_bin_get_by_name (GST_BIN (pipeline), "split");
  sink = gst_bin_get_by_name (GST_BIN (pipeline), "sinkx");
  ASSERT_TRUE (split != NULL);
  ASSERT_TRUE (sink != NULL);

  g_signal_connect (split, "pad-added", G_CALLBACK (_pad_race_pad_added), &sync);
  g_signal_connect (sink, "new-data", G_CALLBACK (count_output), &data_received);

  gst_element_set_state (pipeline, GST_STATE_PLAYING);
  EXPECT_TRUE (_pad_race_set_property (&sync, split, "tensorseg", "1:4:4,2:4:4"));
  EXPECT_TRUE (wait_pipeline_process_buffers (&data_received, 1, TEST_TIMEOUT_LIMIT_MS));
  EXPECT_EQ (_split_count_tensorseg (split), 1U);

  gst_element_set_state (pipeline, GST_STATE_NULL);
  gst_object_unref (sink);
  gst_object_unref (split);
  gst_object_unref (pipeline);
  _pad_race_sync_clear (&sync);
}

/**
 * @brief Setting tensorseg again replaces the previous rule.
 */
TEST (testTensorSplit, setTensorsegTwice)
{
  GstElement *split = gst_element_factory_make ("tensor_split", NULL);
  gchar *tensorseg = NULL;
  gchar **strv;

  ASSERT_TRUE (split != NULL);
  gst_object_ref_sink (split);

  g_object_set (split, "tensorseg", "1:4:4,1:4:4", NULL);
  g_object_set (split, "tensorseg", "1:4:4,1:4:4,1:4:4", NULL);

  g_object_get (split, "tensorseg", &tensorseg, NULL);
  strv = g_strsplit (tensorseg, ",", -1);
  EXPECT_EQ (g_strv_length (strv), 3U);
  g_strfreev (strv);
  g_free (tensorseg);

  g_object_set (split, "tensorseg", "2:4:4", NULL);
  g_object_get (split, "tensorseg", &tensorseg, NULL);
  strv = g_strsplit (tensorseg, ",", -1);
  EXPECT_EQ (g_strv_length (strv), 1U);
  g_strfreev (strv);
  g_free (tensorseg);

  gst_object_unref (split);
}

/**
 * @brief A tensorseg rule longer than the tensor rank limit is truncated.
 */
TEST (testTensorSplit, setTensorsegOverRank_n)
{
  GstElement *split = gst_element_factory_make ("tensor_split", NULL);
  gchar *tensorseg = NULL;
  guint i;
  GString *param = g_string_new (NULL);
  GString *expected = g_string_new (NULL);

  ASSERT_TRUE (split != NULL);
  gst_object_ref_sink (split);

  for (i = 0; i < NNS_TENSOR_RANK_LIMIT + 4; i++) {
    if (i > 0)
      g_string_append_c (param, ':');
    g_string_append_printf (param, "%u", i + 1);
  }
  for (i = 0; i < NNS_TENSOR_RANK_LIMIT; i++) {
    if (i > 0)
      g_string_append_c (expected, ':');
    g_string_append_printf (expected, "%u", i + 1);
  }

  g_object_set (split, "tensorseg", param->str, NULL);

  g_object_get (split, "tensorseg", &tensorseg, NULL);
  EXPECT_STREQ (tensorseg, expected->str);
  g_free (tensorseg);

  g_string_free (param, TRUE);
  g_string_free (expected, TRUE);
  gst_object_unref (split);
}

/**
 * @brief Setting tensorpick again replaces the previous selection.
 */
TEST (testTensorSplit, setTensorpickTwice)
{
  GstElement *split = gst_element_factory_make ("tensor_split", NULL);
  gchar *tensorpick = NULL;

  ASSERT_TRUE (split != NULL);
  gst_object_ref_sink (split);

  g_object_set (split, "tensorpick", "0,1", NULL);
  g_object_set (split, "tensorpick", "2", NULL);

  g_object_get (split, "tensorpick", &tensorpick, NULL);
  EXPECT_STREQ (tensorpick, "2");
  g_free (tensorpick);

  gst_object_unref (split);
}

/**
 * @brief Set tensorpick while tensor_split is creating its first source pad.
 * @details The first buffer fixes the selection before the pad it is creating
 *          is reported, so the racing set is refused. The pads are made from
 *          the selection that stays, and no-more-pads comes once, after both.
 */
TEST (testTensorSplit, setTensorpickWhileAddingPad)
{
  gchar *pipeline_desc;
  GstElement *pipeline, *split, *sink;
  padRaceSync sync;
  guint data_received = 0;
  gchar *tensorpick = NULL;

  _pad_race_sync_init (&sync);

  pipeline_desc = g_strdup ("videotestsrc num-buffers=5 ! "
                            "video/x-raw,format=RGB,width=4,height=4,framerate=30/1 ! "
                            "tensor_converter ! tensor_split name=split tensorseg=1:4:4,2:4:4 "
                            "tensorpick=0,1 ! tensor_sink name=sinkx");
  pipeline = gst_parse_launch (pipeline_desc, NULL);
  g_free (pipeline_desc);
  ASSERT_TRUE (pipeline != NULL);

  split = gst_bin_get_by_name (GST_BIN (pipeline), "split");
  sink = gst_bin_get_by_name (GST_BIN (pipeline), "sinkx");
  ASSERT_TRUE (split != NULL);
  ASSERT_TRUE (sink != NULL);

  g_signal_connect (split, "pad-added", G_CALLBACK (_pad_race_pad_added), &sync);
  g_signal_connect (split, "no-more-pads", G_CALLBACK (_pad_race_no_more_pads), &sync);
  g_signal_connect (sink, "new-data", G_CALLBACK (count_output), &data_received);

  gst_element_set_state (pipeline, GST_STATE_PLAYING);
  EXPECT_TRUE (_pad_race_set_property (&sync, split, "tensorpick", "0"));
  EXPECT_TRUE (wait_pipeline_process_buffers (&data_received, 1, TEST_TIMEOUT_LIMIT_MS));
  EXPECT_EQ (_pad_race_wait_no_more_pads (&sync), 2U);

  g_object_get (split, "tensorpick", &tensorpick, NULL);
  EXPECT_STREQ (tensorpick, "0,1");
  g_free (tensorpick);

  gst_element_set_state (pipeline, GST_STATE_NULL);
  gst_object_unref (sink);
  gst_object_unref (split);
  gst_object_unref (pipeline);
  _pad_race_sync_clear (&sync);
}

/**
 * @brief A buffer arriving before tensorseg is set is rejected and released.
 */
TEST (testTensorSplit, pushWithoutTensorseg_n)
{
  GstHarness *h = gst_harness_new_with_padnames ("tensor_split", "sink", NULL);
  GstTensorsConfig config;
  GstBuffer *buf;

  ASSERT_TRUE (h != NULL);

  gst_tensors_config_init (&config);
  config.info.num_tensors = 1;
  config.info.info[0].type = _NNS_UINT8;
  gst_tensor_parse_dimension ("3:4:4", config.info.info[0].dimension);
  config.rate_n = 0;
  config.rate_d = 1;
  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));

  buf = gst_harness_create_buffer (h, gst_tensors_info_get_size (&config.info, 0));
  gst_buffer_ref (buf);
  EXPECT_EQ (gst_harness_push (h, buf), GST_FLOW_ERROR);
  EXPECT_EQ (GST_MINI_OBJECT_REFCOUNT_VALUE (buf), 1);
  gst_buffer_unref (buf);

  gst_tensors_config_free (&config);
  gst_harness_teardown (h);
}

/**
 * @brief A tensorseg asking for more bytes than the incoming tensor is refused.
 * @details Nothing bounds the copy against the input, and with HAVE_ORC the
 *          copy runs through orc_memcpy(), where neither a sanitizer nor
 *          valgrind sees the over-read - so the element has to say no itself.
 */
TEST (testTensorSplit, pushOversizedTensorseg_n)
{
  GstHarness *h = gst_harness_new_with_padnames ("tensor_split", "sink", NULL);
  GstTensorsConfig config;
  GstBuffer *buf;

  ASSERT_TRUE (h != NULL);

  g_object_set (h->element, "tensorseg", "6:4:4", NULL);

  gst_tensors_config_init (&config);
  config.info.num_tensors = 1;
  config.info.info[0].type = _NNS_UINT8;
  gst_tensor_parse_dimension ("3:4:4", config.info.info[0].dimension);
  config.rate_n = 0;
  config.rate_d = 1;
  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));

  buf = gst_harness_create_buffer (h, gst_tensors_info_get_size (&config.info, 0));
  gst_buffer_ref (buf);
  EXPECT_EQ (gst_harness_push (h, buf), GST_FLOW_ERROR);
  EXPECT_EQ (GST_MINI_OBJECT_REFCOUNT_VALUE (buf), 1);
  gst_buffer_unref (buf);

  gst_tensors_config_free (&config);
  gst_harness_teardown (h);
}

/**
 * @brief Disposing twice does not free the tensorpick list twice.
 * @details GObject allows dispose to run more than once, so it has to leave
 *          the member it released in a state the next run can survive.
 */
TEST (testTensorDemux, disposeTwice)
{
  GstElement *demux = gst_element_factory_make ("tensor_demux", NULL);

  ASSERT_TRUE (demux != NULL);
  gst_object_ref_sink (demux);

  g_object_set (demux, "tensorpick", "0,1", NULL);
  g_object_run_dispose (G_OBJECT (demux));
  g_object_run_dispose (G_OBJECT (demux));

  gst_object_unref (demux);
}

/**
 * @brief A tensorpick naming a tensor the buffer does not have is refused.
 * @details This is the only way into the chain function's error exit, so it is
 *          also what puts a buffer on the path that used to leak the split
 *          pick string on the way out.
 */
TEST (testTensorDemux, pushOutOfRangeTensorpick_n)
{
  GstHarness *h = gst_harness_new_with_padnames ("tensor_demux", "sink", NULL);
  GstTensorsConfig config;
  GstBuffer *buf;

  ASSERT_TRUE (h != NULL);

  g_object_set (h->element, "tensorpick", "5", NULL);

  gst_tensors_config_init (&config);
  config.info.num_tensors = 1;
  config.info.info[0].type = _NNS_UINT8;
  gst_tensor_parse_dimension ("3:4:4", config.info.info[0].dimension);
  config.rate_n = 0;
  config.rate_d = 1;
  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));

  buf = gst_harness_create_buffer (h, gst_tensors_info_get_size (&config.info, 0));
  EXPECT_EQ (gst_harness_push (h, buf), GST_FLOW_ERROR);

  gst_tensors_config_free (&config);
  gst_harness_teardown (h);
}

/**
 * @brief Number of tensor_split source pads a splitPadOutput array covers.
 */
#define SPLIT_TEST_MAX_PADS (4U)

/**
 * @brief What went out on one tensor_split source pad.
 */
typedef struct {
  guint buffers; /**< number of buffers pushed on the pad */
  gchar *dimension; /**< dimension in the caps of the pad at the last buffer */
  tensor_type type; /**< element type in the caps of the pad at the last buffer */
  gint rate_n; /**< framerate numerator in the caps of the pad */
  gint rate_d; /**< framerate denominator in the caps of the pad */
  gsize caps_size; /**< bytes of the tensor the caps of the pad describe */
  gsize buffer_size; /**< bytes of the last buffer */
  guint first_byte; /**< first byte of the last buffer */
} splitPadOutput;

/**
 * @brief Buffer probe recording what goes out on a tensor_split source pad.
 * @details The buffer is dropped, which the pad reports as a successful push,
 *          so the element goes on to the next segment as if it were linked.
 */
static GstPadProbeReturn
_split_record_output (GstPad *pad, GstPadProbeInfo *info, gpointer user_data)
{
  splitPadOutput *outputs = (splitPadOutput *) user_data;
  GstBuffer *buf = GST_PAD_PROBE_INFO_BUFFER (info);
  gchar *name = gst_pad_get_name (pad);
  guint idx = (guint) g_ascii_strtoull (name + strlen ("src_"), NULL, 10);
  GstCaps *caps = gst_pad_get_current_caps (pad);
  GstTensorsConfig config;
  splitPadOutput *out;
  guint8 first = 0;

  g_free (name);
  EXPECT_LT (idx, SPLIT_TEST_MAX_PADS);
  EXPECT_TRUE (caps != NULL);
  if (idx >= SPLIT_TEST_MAX_PADS || caps == NULL)
    goto done;

  out = &outputs[idx];
  out->buffers++;
  out->buffer_size = gst_buffer_get_size (buf);
  gst_buffer_extract (buf, 0, &first, 1);
  out->first_byte = first;

  gst_tensors_config_init (&config);
  if (gst_tensors_config_from_caps (&config, caps, TRUE)) {
    g_free (out->dimension);
    out->dimension = gst_tensor_get_dimension_string (config.info.info[0].dimension);
    out->type = config.info.info[0].type;
    out->rate_n = config.rate_n;
    out->rate_d = config.rate_d;
    out->caps_size = gst_tensors_info_get_size (&config.info, 0);
  }
  gst_tensors_config_free (&config);

done:
  if (caps)
    gst_caps_unref (caps);
  return GST_PAD_PROBE_DROP;
}

/**
 * @brief Handler of "pad-added", which puts the recording probe on the pad.
 */
static void
_split_pad_added (GstElement *element, GstPad *pad, gpointer user_data)
{
  UNUSED (element);

  gst_pad_add_probe (pad, GST_PAD_PROBE_TYPE_BUFFER, _split_record_output, user_data, NULL);
}

/**
 * @brief Build the caps of a single-tensor stream.
 * @param[out] size bytes of one tensor of the stream
 */
static GstCaps *
_split_stream_caps (const gchar *dimension, tensor_type type, gint rate_n,
    gint rate_d, gsize *size)
{
  GstTensorsConfig config;
  GstCaps *caps;

  gst_tensors_config_init (&config);
  config.info.num_tensors = 1;
  config.info.info[0].type = type;
  gst_tensor_parse_dimension (dimension, config.info.info[0].dimension);
  config.rate_n = rate_n;
  config.rate_d = rate_d;

  caps = gst_tensors_caps_from_config (&config);
  *size = gst_tensors_info_get_size (&config.info, 0);
  gst_tensors_config_free (&config);

  return caps;
}

/**
 * @brief Feed a tensor_split harness a stream of the given description.
 * @return bytes of one tensor of the stream
 */
static gsize
_split_set_src_caps (GstHarness *h, const gchar *dimension, tensor_type type,
    gint rate_n, gint rate_d)
{
  gsize size;

  gst_harness_set_src_caps (h, _split_stream_caps (dimension, type, rate_n, rate_d, &size));

  return size;
}

/**
 * @brief Get a tensor_split harness fed with uint8 tensors of the given shape.
 * @param[out] size bytes of one incoming tensor
 */
static GstHarness *
_split_harness_new (const gchar *dimension, splitPadOutput *outputs, gsize *size)
{
  GstHarness *h = gst_harness_new_with_padnames ("tensor_split", "sink", NULL);

  g_signal_connect (h->element, "pad-added", G_CALLBACK (_split_pad_added), outputs);
  *size = _split_set_src_caps (h, dimension, _NNS_UINT8, 0, 1);

  return h;
}

/**
 * @brief Push a tensor whose byte i is i % 256, so a segment is known by its first byte.
 */
static GstFlowReturn
_split_push (GstHarness *h, gsize size)
{
  GstBuffer *buf = gst_harness_create_buffer (h, size);
  GstMapInfo map;
  gsize i;

  if (!gst_buffer_map (buf, &map, GST_MAP_WRITE)) {
    gst_buffer_unref (buf);
    return GST_FLOW_ERROR;
  }
  for (i = 0; i < size; i++)
    map.data[i] = (guint8) i;
  gst_buffer_unmap (buf, &map);

  return gst_harness_push (h, buf);
}

/**
 * @brief Release what a splitPadOutput array holds.
 */
static void
_split_outputs_clear (splitPadOutput *outputs)
{
  guint i;

  for (i = 0; i < SPLIT_TEST_MAX_PADS; i++)
    g_free (outputs[i].dimension);
}

/**
 * @brief Without tensorpick, src_n carries segment n.
 */
TEST (testTensorSplit, segmentsWithoutTensorpick)
{
  splitPadOutput out[SPLIT_TEST_MAX_PADS] = {};
  gsize size;
  GstHarness *h = _split_harness_new ("6:8:8", out, &size);

  g_object_set (h->element, "tensorseg", "1:8:8,2:8:8,3:8:8", NULL);
  EXPECT_EQ (_split_push (h, size), GST_FLOW_OK);

  EXPECT_EQ (out[0].buffers, 1U);
  EXPECT_STREQ (out[0].dimension, "1:8:8");
  EXPECT_EQ (out[0].caps_size, 64U);
  EXPECT_EQ (out[0].buffer_size, 64U);
  EXPECT_EQ (out[0].first_byte, 0U);

  EXPECT_EQ (out[1].buffers, 1U);
  EXPECT_STREQ (out[1].dimension, "2:8:8");
  EXPECT_EQ (out[1].caps_size, 128U);
  EXPECT_EQ (out[1].buffer_size, 128U);
  EXPECT_EQ (out[1].first_byte, 64U);

  EXPECT_EQ (out[2].buffers, 1U);
  EXPECT_STREQ (out[2].dimension, "3:8:8");
  EXPECT_EQ (out[2].caps_size, 192U);
  EXPECT_EQ (out[2].buffer_size, 192U);
  EXPECT_EQ (out[2].first_byte, 192U);

  _split_outputs_clear (out);
  gst_harness_teardown (h);
}

/**
 * @brief A tensorpick that skips the first segment describes the segment it carries.
 * @details The segments differ in size, so describing src_0 by the first
 *          segment would announce 64 bytes for a 128-byte buffer.
 */
TEST (testTensorSplit, tensorpickSkippingFirstSegment)
{
  splitPadOutput out[SPLIT_TEST_MAX_PADS] = {};
  gsize size;
  GstHarness *h = _split_harness_new ("3:8:8", out, &size);

  g_object_set (h->element, "tensorseg", "1:8:8,2:8:8", "tensorpick", "1", NULL);
  EXPECT_EQ (_split_push (h, size), GST_FLOW_OK);

  EXPECT_EQ (out[0].buffers, 1U);
  EXPECT_STREQ (out[0].dimension, "2:8:8");
  EXPECT_EQ (out[0].caps_size, 128U);
  EXPECT_EQ (out[0].buffer_size, 128U);
  EXPECT_EQ (out[0].first_byte, 64U);
  EXPECT_EQ (out[1].buffers, 0U);

  _split_outputs_clear (out);
  gst_harness_teardown (h);
}

/**
 * @brief A tensorpick with a gap is numbered in segment order, whatever order it lists.
 */
TEST (testTensorSplit, tensorpickWithGap)
{
  const gchar *picks[] = { "0,2", "2,0" };
  guint i;

  for (i = 0; i < G_N_ELEMENTS (picks); i++) {
    splitPadOutput out[SPLIT_TEST_MAX_PADS] = {};
    gsize size;
    GstHarness *h = _split_harness_new ("6:8:8", out, &size);

    SCOPED_TRACE (picks[i]);
    g_object_set (h->element, "tensorseg", "1:8:8,2:8:8,3:8:8", "tensorpick",
        picks[i], NULL);
    EXPECT_EQ (_split_push (h, size), GST_FLOW_OK);

    EXPECT_EQ (out[0].buffers, 1U);
    EXPECT_STREQ (out[0].dimension, "1:8:8");
    EXPECT_EQ (out[0].caps_size, 64U);
    EXPECT_EQ (out[0].buffer_size, 64U);
    EXPECT_EQ (out[0].first_byte, 0U);

    EXPECT_EQ (out[1].buffers, 1U);
    EXPECT_STREQ (out[1].dimension, "3:8:8");
    EXPECT_EQ (out[1].caps_size, 192U);
    EXPECT_EQ (out[1].buffer_size, 192U);
    EXPECT_EQ (out[1].first_byte, 192U);

    EXPECT_EQ (out[2].buffers, 0U);

    _split_outputs_clear (out);
    gst_harness_teardown (h);
  }
}

/**
 * @brief A tensorseg of another segment count set while the stream runs is
 *        refused, rule and pads intact.
 * @details Another number of segments would add or remove source pads while
 *          the stream runs, so it is fixed by the first buffer.
 */
TEST (testTensorSplit, setTensorsegWhileStreaming_n)
{
  splitPadOutput out[SPLIT_TEST_MAX_PADS] = {};
  gsize size;
  GstHarness *h = _split_harness_new ("3:4:4", out, &size);

  g_object_set (h->element, "tensorseg", "1:4:4,2:4:4", NULL);
  EXPECT_EQ (_split_push (h, size), GST_FLOW_OK);
  EXPECT_EQ (_split_count_tensorseg (h->element), 2U);

  g_object_set (h->element, "tensorseg", "2:4:4", NULL);
  EXPECT_EQ (_split_count_tensorseg (h->element), 2U);

  EXPECT_EQ (_split_push (h, size), GST_FLOW_OK);
  EXPECT_EQ ((guint) h->element->numsrcpads, 2U);

  EXPECT_EQ (out[0].buffers, 2U);
  EXPECT_STREQ (out[0].dimension, "1:4:4");
  EXPECT_EQ (out[0].caps_size, 16U);
  EXPECT_EQ (out[0].buffer_size, 16U);
  EXPECT_EQ (out[0].first_byte, 0U);

  EXPECT_EQ (out[1].buffers, 2U);
  EXPECT_STREQ (out[1].dimension, "2:4:4");
  EXPECT_EQ (out[1].caps_size, 32U);
  EXPECT_EQ (out[1].buffer_size, 32U);
  EXPECT_EQ (out[1].first_byte, 16U);

  _split_outputs_clear (out);
  gst_harness_teardown (h);
}

/**
 * @brief A tensorpick set while the stream runs is refused, selection intact.
 * @details A newly picked segment would get a pad behind the pads that exist,
 *          numbered out of segment order and added after no-more-pads.
 */
TEST (testTensorSplit, setTensorpickWhileStreaming_n)
{
  splitPadOutput out[SPLIT_TEST_MAX_PADS] = {};
  gchar *tensorpick = NULL;
  gsize size;
  GstHarness *h = _split_harness_new ("3:4:4", out, &size);

  g_object_set (h->element, "tensorseg", "1:4:4,2:4:4", "tensorpick", "1", NULL);
  EXPECT_EQ (_split_push (h, size), GST_FLOW_OK);

  g_object_set (h->element, "tensorpick", "0,1", NULL);
  g_object_get (h->element, "tensorpick", &tensorpick, NULL);
  EXPECT_STREQ (tensorpick, "1");
  g_free (tensorpick);

  EXPECT_EQ (_split_push (h, size), GST_FLOW_OK);
  EXPECT_EQ ((guint) h->element->numsrcpads, 1U);

  EXPECT_EQ (out[0].buffers, 2U);
  EXPECT_STREQ (out[0].dimension, "2:4:4");
  EXPECT_EQ (out[0].buffer_size, 32U);
  EXPECT_EQ (out[0].first_byte, 16U);
  EXPECT_EQ (out[1].buffers, 0U);

  _split_outputs_clear (out);
  gst_harness_teardown (h);
}

/**
 * @brief silent stays writable while the stream runs.
 * @details Only the properties the source pads are described by are fixed.
 */
TEST (testTensorSplit, setSilentWhileStreaming)
{
  splitPadOutput out[SPLIT_TEST_MAX_PADS] = {};
  gboolean silent = TRUE;
  gsize size;
  GstHarness *h = _split_harness_new ("3:4:4", out, &size);

  g_object_set (h->element, "tensorseg", "3:4:4", NULL);
  EXPECT_EQ (_split_push (h, size), GST_FLOW_OK);

  g_object_set (h->element, "silent", FALSE, NULL);
  g_object_get (h->element, "silent", &silent, NULL);
  EXPECT_FALSE (silent);

  _split_outputs_clear (out);
  gst_harness_teardown (h);
}

/**
 * @brief An input type changing while the stream runs reaches the source pads.
 * @details The segments keep the dimensions the rule gives them, so only the
 *          element type moves, and with it the bytes each pad carries.
 */
TEST (testTensorSplit, renegotiateInputType)
{
  splitPadOutput out[SPLIT_TEST_MAX_PADS] = {};
  gsize size;
  GstHarness *h = _split_harness_new ("3:4:4", out, &size);

  g_object_set (h->element, "tensorseg", "1:4:4,2:4:4", NULL);
  EXPECT_EQ (_split_push (h, size), GST_FLOW_OK);
  EXPECT_EQ (out[0].type, _NNS_UINT8);
  EXPECT_EQ (out[0].caps_size, 16U);
  EXPECT_EQ (out[1].type, _NNS_UINT8);
  EXPECT_EQ (out[1].caps_size, 32U);

  size = _split_set_src_caps (h, "3:4:4", _NNS_FLOAT32, 0, 1);
  EXPECT_EQ (_split_push (h, size), GST_FLOW_OK);

  EXPECT_EQ (out[0].buffers, 2U);
  EXPECT_STREQ (out[0].dimension, "1:4:4");
  EXPECT_EQ (out[0].type, _NNS_FLOAT32);
  EXPECT_EQ (out[0].caps_size, 64U);
  EXPECT_EQ (out[0].buffer_size, 64U);

  EXPECT_EQ (out[1].buffers, 2U);
  EXPECT_STREQ (out[1].dimension, "2:4:4");
  EXPECT_EQ (out[1].type, _NNS_FLOAT32);
  EXPECT_EQ (out[1].caps_size, 128U);
  EXPECT_EQ (out[1].buffer_size, 128U);

  _split_outputs_clear (out);
  gst_harness_teardown (h);
}

/**
 * @brief An input framerate changing while the stream runs reaches the source pads.
 */
TEST (testTensorSplit, renegotiateInputFramerate)
{
  splitPadOutput out[SPLIT_TEST_MAX_PADS] = {};
  gsize size;
  GstHarness *h = _split_harness_new ("3:4:4", out, &size);

  g_object_set (h->element, "tensorseg", "1:4:4,2:4:4", NULL);
  EXPECT_EQ (_split_push (h, size), GST_FLOW_OK);
  EXPECT_EQ (out[0].rate_n, 0);
  EXPECT_EQ (out[0].rate_d, 1);

  size = _split_set_src_caps (h, "3:4:4", _NNS_UINT8, 30, 1);
  EXPECT_EQ (_split_push (h, size), GST_FLOW_OK);

  EXPECT_EQ (out[0].buffers, 2U);
  EXPECT_EQ (out[0].rate_n, 30);
  EXPECT_EQ (out[0].rate_d, 1);
  EXPECT_EQ (out[0].caps_size, 16U);
  EXPECT_EQ (out[0].buffer_size, 16U);

  EXPECT_EQ (out[1].buffers, 2U);
  EXPECT_EQ (out[1].rate_n, 30);
  EXPECT_EQ (out[1].rate_d, 1);

  _split_outputs_clear (out);
  gst_harness_teardown (h);
}

/**
 * @brief An input shape changing while the stream runs leaves the source pads alone.
 * @details A pad takes its dimensions from the rule, not from the input, so a
 *          bigger tensor is cut by the same rule and its tail is dropped.
 */
TEST (testTensorSplit, renegotiateInputDimension)
{
  splitPadOutput out[SPLIT_TEST_MAX_PADS] = {};
  gsize size;
  GstHarness *h = _split_harness_new ("3:4:4", out, &size);

  g_object_set (h->element, "tensorseg", "1:4:4,2:4:4", NULL);
  EXPECT_EQ (_split_push (h, size), GST_FLOW_OK);

  size = _split_set_src_caps (h, "3:8:8", _NNS_UINT8, 0, 1);
  EXPECT_EQ (_split_push (h, size), GST_FLOW_OK);

  EXPECT_EQ (out[0].buffers, 2U);
  EXPECT_STREQ (out[0].dimension, "1:4:4");
  EXPECT_EQ (out[0].caps_size, 16U);
  EXPECT_EQ (out[0].buffer_size, 16U);
  EXPECT_EQ (out[0].first_byte, 0U);

  EXPECT_EQ (out[1].buffers, 2U);
  EXPECT_STREQ (out[1].dimension, "2:4:4");
  EXPECT_EQ (out[1].caps_size, 32U);
  EXPECT_EQ (out[1].buffer_size, 32U);
  EXPECT_EQ (out[1].first_byte, 16U);

  _split_outputs_clear (out);
  gst_harness_teardown (h);
}

/**
 * @brief An input renegotiated before the first buffer describes the pads that follow.
 */
TEST (testTensorSplit, renegotiateBeforeFirstBuffer)
{
  splitPadOutput out[SPLIT_TEST_MAX_PADS] = {};
  gsize size;
  GstHarness *h = _split_harness_new ("3:4:4", out, &size);

  g_object_set (h->element, "tensorseg", "1:4:4,2:4:4", NULL);
  size = _split_set_src_caps (h, "3:4:4", _NNS_FLOAT32, 0, 1);
  EXPECT_EQ ((guint) h->element->numsrcpads, 0U);

  EXPECT_EQ (_split_push (h, size), GST_FLOW_OK);

  EXPECT_EQ (out[0].buffers, 1U);
  EXPECT_EQ (out[0].type, _NNS_FLOAT32);
  EXPECT_EQ (out[0].caps_size, 64U);
  EXPECT_EQ (out[0].buffer_size, 64U);
  EXPECT_EQ (out[1].buffers, 1U);
  EXPECT_EQ (out[1].type, _NNS_FLOAT32);
  EXPECT_EQ (out[1].caps_size, 128U);
  EXPECT_EQ (out[1].buffer_size, 128U);

  _split_outputs_clear (out);
  gst_harness_teardown (h);
}

/**
 * @brief An input renegotiated below what the rule needs is refused per buffer.
 * @details The pads follow the new type, and the buffers that no longer hold
 *          the segments are refused rather than cut short.
 */
TEST (testTensorSplit, renegotiateBelowTensorseg_n)
{
  splitPadOutput out[SPLIT_TEST_MAX_PADS] = {};
  gsize size;
  GstHarness *h = _split_harness_new ("3:4:4", out, &size);

  g_object_set (h->element, "tensorseg", "1:4:4,2:4:4", NULL);
  EXPECT_EQ (_split_push (h, size), GST_FLOW_OK);

  size = _split_set_src_caps (h, "1:4:4", _NNS_UINT8, 0, 1);
  EXPECT_EQ (_split_push (h, size), GST_FLOW_ERROR);

  EXPECT_EQ (out[0].buffers, 2U);
  EXPECT_EQ (out[0].caps_size, 16U);
  EXPECT_EQ (out[0].buffer_size, 16U);
  EXPECT_EQ (out[1].buffers, 1U);

  _split_outputs_clear (out);
  gst_harness_teardown (h);
}

/**
 * @brief Handler of "pad-added" linking the first source pad to a sink pad of the case.
 */
static void
_split_link_first_pad (GstElement *element, GstPad *pad, gpointer user_data)
{
  GstPad *sinkpad = (GstPad *) user_data;

  UNUSED (element);

  if (!gst_pad_is_linked (sinkpad)) {
    EXPECT_EQ (gst_pad_link (pad, sinkpad), GST_PAD_LINK_OK);
  }
}

/**
 * @brief Give a harnessed element a bus of its own, to read its messages from.
 */
static GstBus *
_split_harness_bus (GstHarness *h)
{
  GstBus *bus = gst_bus_new ();

  gst_element_set_bus (h->element, bus);
  return bus;
}

/**
 * @brief Take the bus back off the element and release it.
 */
static void
_split_harness_bus_clear (GstHarness *h, GstBus *bus)
{
  gst_element_set_bus (h->element, NULL);
  gst_object_unref (bus);
}

/**
 * @brief A rule refused while the stream runs reaches the application.
 * @details g_object_set() cannot fail, so a message on the bus is all an
 *          application has to learn that the rule it set was not taken.
 */
TEST (testTensorSplit, refusedRuleWarnsOnTheBus)
{
  splitPadOutput out[SPLIT_TEST_MAX_PADS] = {};
  gsize size;
  GstHarness *h = _split_harness_new ("3:4:4", out, &size);
  GstBus *bus = _split_harness_bus (h);
  GstMessage *msg;

  g_object_set (h->element, "tensorseg", "1:4:4,2:4:4", NULL);
  EXPECT_TRUE (gst_bus_pop_filtered (bus, GST_MESSAGE_WARNING) == NULL);

  EXPECT_EQ (_split_push (h, size), GST_FLOW_OK);

  g_object_set (h->element, "tensorseg", "3:4:4", NULL);
  msg = gst_bus_pop_filtered (bus, GST_MESSAGE_WARNING);
  EXPECT_TRUE (msg != NULL);
  if (msg)
    gst_message_unref (msg);

  g_object_set (h->element, "tensorpick", "0", NULL);
  msg = gst_bus_pop_filtered (bus, GST_MESSAGE_WARNING);
  EXPECT_TRUE (msg != NULL);
  if (msg)
    gst_message_unref (msg);

  g_object_set (h->element, "silent", FALSE, NULL);
  EXPECT_TRUE (gst_bus_pop_filtered (bus, GST_MESSAGE_WARNING) == NULL);

  _split_harness_bus_clear (h, bus);
  _split_outputs_clear (out);
  gst_harness_teardown (h);
}

/**
 * @brief Setting the rule the element already has is not a change, nor refused.
 * @details An application that keeps its properties in step with a pipeline
 *          sets them as they are, which asks for nothing and is told nothing.
 */
TEST (testTensorSplit, setSameRuleWhileStreaming)
{
  splitPadOutput out[SPLIT_TEST_MAX_PADS] = {};
  GstMessage *msg;
  gsize size;
  GstHarness *h = _split_harness_new ("3:4:4", out, &size);
  GstBus *bus = _split_harness_bus (h);

  g_object_set (h->element, "tensorseg", "1:4:4,2:4:4", "tensorpick", "0,1", NULL);
  EXPECT_EQ (_split_push (h, size), GST_FLOW_OK);

  g_object_set (h->element, "tensorseg", "1:4:4,2:4:4", NULL);
  EXPECT_TRUE (gst_bus_pop_filtered (bus, GST_MESSAGE_WARNING) == NULL);

  g_object_set (h->element, "tensorpick", "0,1", NULL);
  EXPECT_TRUE (gst_bus_pop_filtered (bus, GST_MESSAGE_WARNING) == NULL);

  /* the separators the property accepts do not make it another rule */
  g_object_set (h->element, "tensorseg", "1:4:4;2:4:4", NULL);
  EXPECT_TRUE (gst_bus_pop_filtered (bus, GST_MESSAGE_WARNING) == NULL);

  /* a selection that is the start of the one it holds is another one */
  g_object_set (h->element, "tensorpick", "0", NULL);
  msg = gst_bus_pop_filtered (bus, GST_MESSAGE_WARNING);
  EXPECT_TRUE (msg != NULL);
  if (msg)
    gst_message_unref (msg);

  EXPECT_EQ (_split_count_tensorseg (h->element), 2U);
  EXPECT_EQ (_split_push (h, size), GST_FLOW_OK);
  EXPECT_EQ (out[0].buffers, 2U);
  EXPECT_EQ (out[0].buffer_size, 16U);
  EXPECT_EQ (out[1].buffers, 2U);
  EXPECT_EQ (out[1].buffer_size, 32U);
  EXPECT_TRUE (gst_bus_pop_filtered (bus, GST_MESSAGE_WARNING) == NULL);

  _split_harness_bus_clear (h, bus);
  _split_outputs_clear (out);
  gst_harness_teardown (h);
}

/**
 * @brief The caps a sink pad answers a caps query with, and the caps it took.
 */
typedef struct {
  GstCaps *query_caps; /**< what the pad answers a caps query with */
  GstCaps *taken; /**< the caps of the last caps event it took */
  guint buffers; /**< buffers the pad received */
} splitAnySink;

/**
 * @brief Event handler of a sink pad that takes any caps and remembers them.
 */
static gboolean
_split_any_sink_event (GstPad *pad, GstObject *parent, GstEvent *event)
{
  splitAnySink *sink = (splitAnySink *) gst_pad_get_element_private (pad);
  GstCaps *caps;

  UNUSED (parent);

  if (GST_EVENT_TYPE (event) == GST_EVENT_CAPS) {
    gst_event_parse_caps (event, &caps);
    gst_caps_replace (&sink->taken, caps);
  }

  gst_event_unref (event);
  return TRUE;
}

/**
 * @brief Caps query handler of the sink pad, which reports both tensor media types.
 * @details A peer that can take other/tensor is what makes
 *          gst_tensor_pad_caps_from_config() answer other/tensor, which a pad
 *          created without a peer never announced.
 */
static gboolean
_split_any_sink_query (GstPad *pad, GstObject *parent, GstQuery *query)
{
  splitAnySink *sink = (splitAnySink *) gst_pad_get_element_private (pad);

  if (GST_QUERY_TYPE (query) == GST_QUERY_CAPS) {
    gst_query_set_caps_result (query, sink->query_caps);
    return TRUE;
  }

  return gst_pad_query_default (pad, parent, query);
}

/**
 * @brief Chain handler of the sink pad, which counts and drops the buffer.
 */
static GstFlowReturn
_split_any_sink_chain (GstPad *pad, GstObject *parent, GstBuffer *buffer)
{
  splitAnySink *sink = (splitAnySink *) gst_pad_get_element_private (pad);

  UNUSED (parent);

  sink->buffers++;
  gst_buffer_unref (buffer);
  return GST_FLOW_OK;
}

/**
 * @brief A pad created as other/tensor is renegotiated as other/tensor.
 * @details A peer linked from "pad-added" is there when the pad is described,
 *          and one that takes other/tensor gets other/tensor, named with the
 *          singular fields.
 */
TEST (testTensorSplit, renegotiateKeepsMediaTypeTensor)
{
  GstHarness *h = gst_harness_new_with_padnames ("tensor_split", "sink", NULL);
  splitAnySink sink = { NULL, NULL, 0 };
  GstPad *sinkpad = gst_pad_new ("sink", GST_PAD_SINK);
  GstStructure *structure;
  gsize size;

  ASSERT_TRUE (h != NULL);
  sink.query_caps = gst_caps_from_string ("other/tensor; other/tensors");
  gst_pad_set_event_function (sinkpad, _split_any_sink_event);
  gst_pad_set_query_function (sinkpad, _split_any_sink_query);
  gst_pad_set_chain_function (sinkpad, _split_any_sink_chain);
  gst_pad_set_element_private (sinkpad, &sink);
  gst_pad_set_active (sinkpad, TRUE);

  g_signal_connect (h->element, "pad-added", G_CALLBACK (_split_link_first_pad), sinkpad);
  g_object_set (h->element, "tensorseg", "3:4:4", NULL);

  size = _split_set_src_caps (h, "3:4:4", _NNS_UINT8, 0, 1);
  EXPECT_EQ (gst_harness_push (h, gst_harness_create_buffer (h, size)), GST_FLOW_OK);
  EXPECT_TRUE (sink.taken != NULL);
  if (sink.taken) {
    structure = gst_caps_get_structure (sink.taken, 0);
    EXPECT_STREQ (gst_structure_get_name (structure), "other/tensor");
    EXPECT_STREQ (gst_structure_get_string (structure, "type"), "uint8");
  }

  size = _split_set_src_caps (h, "3:4:4", _NNS_FLOAT32, 0, 1);
  EXPECT_EQ (gst_harness_push (h, gst_harness_create_buffer (h, size)), GST_FLOW_OK);
  EXPECT_EQ (sink.buffers, 2U);

  EXPECT_TRUE (sink.taken != NULL);
  if (sink.taken) {
    structure = gst_caps_get_structure (sink.taken, 0);
    EXPECT_STREQ (gst_structure_get_name (structure), "other/tensor");
    EXPECT_STREQ (gst_structure_get_string (structure, "type"), "float32");
    EXPECT_STREQ (gst_structure_get_string (structure, "dimension"), "3:4:4");
  }

  gst_harness_teardown (h);
  gst_pad_set_active (sinkpad, FALSE);
  gst_object_unref (sinkpad);
  gst_caps_unref (sink.query_caps);
  if (sink.taken)
    gst_caps_unref (sink.taken);
}

/**
 * @brief A pad created as other/tensors stays other/tensors, whatever its peer takes.
 * @details The pad is linked after it was described, as an application
 *          linking by name does. Building its caps from the config again would
 *          ask the peer, which takes other/tensor, and flip the media type of
 *          a pad that has been announcing other/tensors.
 */
TEST (testTensorSplit, renegotiateKeepsMediaTypeTensors)
{
  GstHarness *h = gst_harness_new_with_padnames ("tensor_split", "sink", NULL);
  splitAnySink sink = { NULL, NULL, 0 };
  GstPad *sinkpad = gst_pad_new ("sink", GST_PAD_SINK);
  GstStructure *structure;
  GstPad *srcpad;
  gsize size;

  ASSERT_TRUE (h != NULL);
  sink.query_caps = gst_caps_from_string ("other/tensor; other/tensors");
  gst_pad_set_event_function (sinkpad, _split_any_sink_event);
  gst_pad_set_query_function (sinkpad, _split_any_sink_query);
  gst_pad_set_chain_function (sinkpad, _split_any_sink_chain);
  gst_pad_set_element_private (sinkpad, &sink);
  gst_pad_set_active (sinkpad, TRUE);

  g_object_set (h->element, "tensorseg", "3:4:4", NULL);

  size = _split_set_src_caps (h, "3:4:4", _NNS_UINT8, 0, 1);
  EXPECT_EQ (gst_harness_push (h, gst_harness_create_buffer (h, size)), GST_FLOW_NOT_LINKED);

  srcpad = gst_element_get_static_pad (h->element, "src_0");
  ASSERT_TRUE (srcpad != NULL);
  EXPECT_EQ (gst_pad_link (srcpad, sinkpad), GST_PAD_LINK_OK);
  gst_object_unref (srcpad);

  size = _split_set_src_caps (h, "3:4:4", _NNS_FLOAT32, 0, 1);
  EXPECT_EQ (gst_harness_push (h, gst_harness_create_buffer (h, size)), GST_FLOW_OK);
  EXPECT_EQ (sink.buffers, 1U);

  EXPECT_TRUE (sink.taken != NULL);
  if (sink.taken) {
    structure = gst_caps_get_structure (sink.taken, 0);
    EXPECT_STREQ (gst_structure_get_name (structure), "other/tensors");
    EXPECT_STREQ (gst_structure_get_string (structure, "types"), "float32");
    EXPECT_STREQ (gst_structure_get_string (structure, "dimensions"), "3:4:4");
  }

  gst_harness_teardown (h);
  gst_pad_set_active (sinkpad, FALSE);
  gst_object_unref (sinkpad);
  gst_caps_unref (sink.query_caps);
  if (sink.taken)
    gst_caps_unref (sink.taken);
}

/**
 * @brief What a sink pad pinned to the caps it was linked with saw.
 */
typedef struct {
  GstCaps *accepted; /**< the caps the pad took, the only ones it takes */
  guint refused; /**< caps events the pad turned down */
  guint buffers; /**< buffers the pad received */
} splitPinnedSink;

/**
 * @brief Event handler of a sink pad that takes one set of caps and no other.
 * @details This is what a capsfilter downstream of the element does to a
 *          renegotiation it cannot follow.
 */
static gboolean
_split_pinned_sink_event (GstPad *pad, GstObject *parent, GstEvent *event)
{
  splitPinnedSink *sink = (splitPinnedSink *) gst_pad_get_element_private (pad);
  GstCaps *caps;

  UNUSED (parent);

  if (GST_EVENT_TYPE (event) == GST_EVENT_CAPS) {
    gst_event_parse_caps (event, &caps);
    if (sink->accepted == NULL) {
      sink->accepted = gst_caps_ref (caps);
    } else if (!gst_caps_is_equal (sink->accepted, caps)) {
      sink->refused++;
      gst_event_unref (event);
      return FALSE;
    }
  }

  gst_event_unref (event);
  return TRUE;
}

/**
 * @brief Query handler of the pinned sink pad, which accepts its caps only.
 */
static gboolean
_split_pinned_sink_query (GstPad *pad, GstObject *parent, GstQuery *query)
{
  splitPinnedSink *sink = (splitPinnedSink *) gst_pad_get_element_private (pad);
  GstCaps *caps;
  gboolean accept;

  if (GST_QUERY_TYPE (query) == GST_QUERY_ACCEPT_CAPS && sink->accepted != NULL) {
    gst_query_parse_accept_caps (query, &caps);
    accept = gst_caps_is_equal (sink->accepted, caps);
    if (!accept)
      sink->refused++;
    gst_query_set_accept_caps_result (query, accept);
    return TRUE;
  }

  return gst_pad_query_default (pad, parent, query);
}

/**
 * @brief Chain handler of the pinned sink pad, which counts and drops the buffer.
 */
static GstFlowReturn
_split_pinned_sink_chain (GstPad *pad, GstObject *parent, GstBuffer *buffer)
{
  splitPinnedSink *sink = (splitPinnedSink *) gst_pad_get_element_private (pad);

  UNUSED (parent);

  sink->buffers++;
  gst_buffer_unref (buffer);
  return GST_FLOW_OK;
}

/**
 * @brief A renegotiation a source pad cannot pass on fails the stream.
 * @details Pushing buffers of the new type on a pad still announcing the old
 *          one would hand downstream tensors it reads by the wrong type. The
 *          caps event is refused instead, which leaves it pending on the sink
 *          pad, so the buffer behind it never reaches the peer either.
 */
TEST (testTensorSplit, renegotiateRefusedDownstream_n)
{
  GstHarness *h = gst_harness_new_with_padnames ("tensor_split", "sink", NULL);
  splitPinnedSink sink = { NULL, 0, 0 };
  GstPad *sinkpad = gst_pad_new ("sink", GST_PAD_SINK);
  GstMessage *msg;
  GstCaps *caps;
  GstBus *bus;
  gsize size;

  ASSERT_TRUE (h != NULL);
  gst_pad_set_event_function (sinkpad, _split_pinned_sink_event);
  gst_pad_set_query_function (sinkpad, _split_pinned_sink_query);
  gst_pad_set_chain_function (sinkpad, _split_pinned_sink_chain);
  gst_pad_set_element_private (sinkpad, &sink);
  gst_pad_set_active (sinkpad, TRUE);

  bus = _split_harness_bus (h);
  g_signal_connect (h->element, "pad-added", G_CALLBACK (_split_link_first_pad), sinkpad);
  g_object_set (h->element, "tensorseg", "3:4:4", NULL);

  size = _split_set_src_caps (h, "3:4:4", _NNS_UINT8, 0, 1);
  EXPECT_EQ (gst_harness_push (h, gst_harness_create_buffer (h, size)), GST_FLOW_OK);
  EXPECT_EQ (sink.buffers, 1U);
  EXPECT_TRUE (sink.accepted != NULL);

  caps = _split_stream_caps ("3:4:4", _NNS_FLOAT32, 0, 1, &size);
  gst_harness_push_event (h, gst_event_new_caps (caps));
  gst_caps_unref (caps);
  EXPECT_GT (sink.refused, 0U);

  msg = gst_bus_pop_filtered (bus, GST_MESSAGE_ERROR);
  EXPECT_TRUE (msg != NULL);
  if (msg) {
    GError *err = NULL;

    gst_message_parse_error (msg, &err, NULL);
    EXPECT_EQ (err->domain, GST_CORE_ERROR);
    EXPECT_EQ (err->code, (gint) GST_CORE_ERROR_NEGOTIATION);
    g_clear_error (&err);
    gst_message_unref (msg);
  }

  EXPECT_EQ (gst_harness_push (h, gst_harness_create_buffer (h, size)), GST_FLOW_NOT_NEGOTIATED);
  EXPECT_EQ (sink.buffers, 1U);

  _split_harness_bus_clear (h, bus);
  gst_harness_teardown (h);
  gst_pad_set_active (sinkpad, FALSE);
  gst_object_unref (sinkpad);
  if (sink.accepted)
    gst_caps_unref (sink.accepted);
}

/**
 * @brief Handler of "pad-added" linking src_N to the N-th pad of a NULL-terminated array.
 */
static void
_split_link_pad_by_index (GstElement *element, GstPad *pad, gpointer user_data)
{
  GstPad **sinkpads = (GstPad **) user_data;
  gchar *name = gst_pad_get_name (pad);
  guint idx = (guint) g_ascii_strtoull (name + strlen ("src_"), NULL, 10);
  guint num = 0;

  UNUSED (element);

  while (sinkpads[num] != NULL)
    num++;
  if (idx < num) {
    EXPECT_EQ (gst_pad_link (pad, sinkpads[idx]), GST_PAD_LINK_OK);
  }
  g_free (name);
}

/**
 * @brief A renegotiation one peer refuses leaves every source pad as it was.
 * @details src_0 goes to a peer that would take the new type and src_1 to one
 *          pinned to the old type. Every peer is asked before any pad changes,
 *          so src_0 does not move ahead of src_1 into a type no buffer will
 *          ever be pushed in, and its peer is not reconfigured for nothing.
 */
TEST (testTensorSplit, renegotiateRefusedLeavesEveryPad_n)
{
  GstHarness *h = gst_harness_new_with_padnames ("tensor_split", "sink", NULL);
  splitAnySink open = { NULL, NULL, 0 };
  splitPinnedSink pinned = { NULL, 0, 0 };
  GstPad *sinkpads[] = { gst_pad_new ("open", GST_PAD_SINK),
    gst_pad_new ("pinned", GST_PAD_SINK), NULL };
  GstPad *srcpad;
  GstMessage *msg;
  GstCaps *caps;
  GstBus *bus;
  gsize size;

  ASSERT_TRUE (h != NULL);
  open.query_caps = gst_caps_from_string ("other/tensors");
  gst_pad_set_event_function (sinkpads[0], _split_any_sink_event);
  gst_pad_set_query_function (sinkpads[0], _split_any_sink_query);
  gst_pad_set_chain_function (sinkpads[0], _split_any_sink_chain);
  gst_pad_set_element_private (sinkpads[0], &open);
  gst_pad_set_event_function (sinkpads[1], _split_pinned_sink_event);
  gst_pad_set_query_function (sinkpads[1], _split_pinned_sink_query);
  gst_pad_set_chain_function (sinkpads[1], _split_pinned_sink_chain);
  gst_pad_set_element_private (sinkpads[1], &pinned);
  gst_pad_set_active (sinkpads[0], TRUE);
  gst_pad_set_active (sinkpads[1], TRUE);

  bus = _split_harness_bus (h);
  g_signal_connect (h->element, "pad-added", G_CALLBACK (_split_link_pad_by_index), sinkpads);
  g_object_set (h->element, "tensorseg", "1:4:4,2:4:4", NULL);

  size = _split_set_src_caps (h, "3:4:4", _NNS_UINT8, 0, 1);
  EXPECT_EQ (gst_harness_push (h, gst_harness_create_buffer (h, size)), GST_FLOW_OK);
  EXPECT_EQ (open.buffers, 1U);
  EXPECT_EQ (pinned.buffers, 1U);

  caps = _split_stream_caps ("3:4:4", _NNS_FLOAT32, 0, 1, &size);
  gst_harness_push_event (h, gst_event_new_caps (caps));
  gst_caps_unref (caps);
  EXPECT_GT (pinned.refused, 0U);

  msg = gst_bus_pop_filtered (bus, GST_MESSAGE_ERROR);
  EXPECT_TRUE (msg != NULL);
  if (msg)
    gst_message_unref (msg);

  srcpad = gst_element_get_static_pad (h->element, "src_0");
  EXPECT_TRUE (srcpad != NULL);
  if (srcpad) {
    caps = gst_pad_get_current_caps (srcpad);
    EXPECT_TRUE (caps != NULL);
    if (caps) {
      EXPECT_STREQ (gst_structure_get_string (gst_caps_get_structure (caps, 0), "types"), "uint8");
      gst_caps_unref (caps);
    }
    gst_object_unref (srcpad);
  }
  EXPECT_TRUE (open.taken != NULL);
  if (open.taken) {
    EXPECT_STREQ (
        gst_structure_get_string (gst_caps_get_structure (open.taken, 0), "types"), "uint8");
  }

  EXPECT_EQ (gst_harness_push (h, gst_harness_create_buffer (h, size)), GST_FLOW_NOT_NEGOTIATED);
  EXPECT_EQ (open.buffers, 1U);
  EXPECT_EQ (pinned.buffers, 1U);

  _split_harness_bus_clear (h, bus);
  gst_harness_teardown (h);
  gst_pad_set_active (sinkpads[0], FALSE);
  gst_pad_set_active (sinkpads[1], FALSE);
  gst_object_unref (sinkpads[0]);
  gst_object_unref (sinkpads[1]);
  gst_caps_unref (open.query_caps);
  if (open.taken)
    gst_caps_unref (open.taken);
  if (pinned.accepted)
    gst_caps_unref (pinned.accepted);
}

/**
 * @brief Get the dimensions a tensor_split source pad announces.
 * @return the dimension string of the caps, to be freed, or NULL
 */
static gchar *
_split_pad_dimension (GstElement *element, const gchar *name)
{
  GstPad *pad = gst_element_get_static_pad (element, name);
  GstCaps *caps;
  gchar *dimension = NULL;

  if (pad == NULL)
    return NULL;

  caps = gst_pad_get_current_caps (pad);
  if (caps) {
    GstStructure *structure = gst_caps_get_structure (caps, 0);

    dimension = g_strdup (gst_structure_get_string (structure,
        gst_structure_has_field (structure, "dimensions") ? "dimensions" : "dimension"));
    gst_caps_unref (caps);
  }
  gst_object_unref (pad);

  return dimension;
}

/**
 * @brief Pop a warning of tensor_split from the bus and check what it is about.
 * @return TRUE if a RESOURCE/SETTINGS warning was there
 */
static gboolean
_split_pop_settings_warning (GstBus *bus)
{
  GstMessage *msg = gst_bus_pop_filtered (bus, GST_MESSAGE_WARNING);
  GError *err = NULL;
  gboolean found;

  if (msg == NULL)
    return FALSE;

  gst_message_parse_warning (msg, &err, NULL);
  found = (err->domain == GST_RESOURCE_ERROR && err->code == GST_RESOURCE_ERROR_SETTINGS);
  g_clear_error (&err);
  gst_message_unref (msg);

  return found;
}

/**
 * @brief A tensorseg of as many segments, set while the stream runs, cuts the next buffer.
 * @details The pads stay as they are and announce the new dimensions before
 *          the buffer cut by the new rule, so caps and buffers agree on both
 *          sides of the change.
 */
TEST (testTensorSplit, resizeSegmentsWhileStreaming)
{
  splitPadOutput out[SPLIT_TEST_MAX_PADS] = {};
  gchar *tensorseg = NULL;
  gchar *dimension;
  gsize size;
  GstHarness *h = _split_harness_new ("3:4:4", out, &size);
  GstBus *bus = _split_harness_bus (h);

  g_object_set (h->element, "tensorseg", "1:4:4,2:4:4", NULL);
  EXPECT_EQ (_split_push (h, size), GST_FLOW_OK);

  g_object_set (h->element, "tensorseg", "2:4:4,1:4:4", NULL);
  EXPECT_FALSE (_split_pop_settings_warning (bus));
  g_object_get (h->element, "tensorseg", &tensorseg, NULL);
  EXPECT_TRUE (g_str_has_prefix (tensorseg, "2:4:4:"));
  g_free (tensorseg);

  /* nothing changes before the next buffer */
  dimension = _split_pad_dimension (h->element, "src_0");
  EXPECT_STREQ (dimension, "1:4:4");
  g_free (dimension);

  EXPECT_EQ (_split_push (h, size), GST_FLOW_OK);
  EXPECT_EQ ((guint) h->element->numsrcpads, 2U);
  EXPECT_FALSE (_split_pop_settings_warning (bus));

  EXPECT_EQ (out[0].buffers, 2U);
  EXPECT_STREQ (out[0].dimension, "2:4:4");
  EXPECT_EQ (out[0].caps_size, 32U);
  EXPECT_EQ (out[0].buffer_size, 32U);
  EXPECT_EQ (out[0].first_byte, 0U);

  EXPECT_EQ (out[1].buffers, 2U);
  EXPECT_STREQ (out[1].dimension, "1:4:4");
  EXPECT_EQ (out[1].caps_size, 16U);
  EXPECT_EQ (out[1].buffer_size, 16U);
  EXPECT_EQ (out[1].first_byte, 32U);

  _split_harness_bus_clear (h, bus);
  _split_outputs_clear (out);
  gst_harness_teardown (h);
}

/**
 * @brief A picked segment takes its new dimensions and offset while the stream runs.
 * @details The pad keeps the segment index it was made for, so it follows
 *          that segment wherever the new rule puts it in the input.
 */
TEST (testTensorSplit, resizePickedSegmentWhileStreaming)
{
  splitPadOutput out[SPLIT_TEST_MAX_PADS] = {};
  gsize size;
  GstHarness *h = _split_harness_new ("3:4:4", out, &size);

  g_object_set (h->element, "tensorseg", "1:4:4,1:4:4,1:4:4", "tensorpick", "2", NULL);
  EXPECT_EQ (_split_push (h, size), GST_FLOW_OK);
  EXPECT_STREQ (out[0].dimension, "1:4:4");
  EXPECT_EQ (out[0].first_byte, 32U);

  g_object_set (h->element, "tensorseg", "1:2:4,1:2:4,2:4:4", NULL);
  EXPECT_EQ (_split_push (h, size), GST_FLOW_OK);
  EXPECT_EQ ((guint) h->element->numsrcpads, 1U);

  EXPECT_EQ (out[0].buffers, 2U);
  EXPECT_STREQ (out[0].dimension, "2:4:4");
  EXPECT_EQ (out[0].caps_size, 32U);
  EXPECT_EQ (out[0].buffer_size, 32U);
  EXPECT_EQ (out[0].first_byte, 16U);

  _split_outputs_clear (out);
  gst_harness_teardown (h);
}

/**
 * @brief The last tensorseg set before a buffer is the one it is cut by.
 * @details Setting the running rule again before the next buffer replaces a
 *          rule still waiting with the running one, so nothing changes.
 */
TEST (testTensorSplit, resizeSetAgainBeforeBuffer)
{
  splitPadOutput out[SPLIT_TEST_MAX_PADS] = {};
  gsize size;
  GstHarness *h = _split_harness_new ("3:4:4", out, &size);

  g_object_set (h->element, "tensorseg", "1:4:4,2:4:4", NULL);
  EXPECT_EQ (_split_push (h, size), GST_FLOW_OK);

  g_object_set (h->element, "tensorseg", "2:4:4,1:4:4", NULL);
  g_object_set (h->element, "tensorseg", "1:2:4,1:2:4", NULL);
  EXPECT_EQ (_split_push (h, size), GST_FLOW_OK);
  EXPECT_STREQ (out[0].dimension, "1:2:4");
  EXPECT_EQ (out[0].buffer_size, 8U);
  EXPECT_STREQ (out[1].dimension, "1:2:4");
  EXPECT_EQ (out[1].buffer_size, 8U);
  EXPECT_EQ (out[1].first_byte, 8U);

  g_object_set (h->element, "tensorseg", "2:4:4,1:4:4", NULL);
  g_object_set (h->element, "tensorseg", "1:2:4,1:2:4", NULL);
  EXPECT_EQ (_split_push (h, size), GST_FLOW_OK);
  EXPECT_EQ (out[0].buffers, 3U);
  EXPECT_STREQ (out[0].dimension, "1:2:4");
  EXPECT_EQ (out[0].buffer_size, 8U);
  EXPECT_EQ (out[1].buffers, 3U);
  EXPECT_EQ (out[1].buffer_size, 8U);

  _split_outputs_clear (out);
  gst_harness_teardown (h);
}

/**
 * @brief A new tensorseg the incoming buffer is too small for is not taken.
 * @details The stream goes on with the old rule rather than failing, and the
 *          application learns from the bus that its rule was dropped.
 */
TEST (testTensorSplit, resizePastBuffer_n)
{
  splitPadOutput out[SPLIT_TEST_MAX_PADS] = {};
  gchar *tensorseg = NULL;
  gsize size;
  GstHarness *h = _split_harness_new ("3:4:4", out, &size);
  GstBus *bus = _split_harness_bus (h);

  g_object_set (h->element, "tensorseg", "1:4:4,2:4:4", NULL);
  EXPECT_EQ (_split_push (h, size), GST_FLOW_OK);

  g_object_set (h->element, "tensorseg", "2:4:4,2:4:4", NULL);
  EXPECT_FALSE (_split_pop_settings_warning (bus));

  EXPECT_EQ (_split_push (h, size), GST_FLOW_OK);
  EXPECT_TRUE (_split_pop_settings_warning (bus));

  g_object_get (h->element, "tensorseg", &tensorseg, NULL);
  EXPECT_TRUE (g_str_has_prefix (tensorseg, "1:4:4:"));
  g_free (tensorseg);

  EXPECT_EQ (out[0].buffers, 2U);
  EXPECT_STREQ (out[0].dimension, "1:4:4");
  EXPECT_EQ (out[0].buffer_size, 16U);
  EXPECT_EQ (out[1].buffers, 2U);
  EXPECT_STREQ (out[1].dimension, "2:4:4");
  EXPECT_EQ (out[1].buffer_size, 32U);
  EXPECT_EQ (out[1].first_byte, 16U);

  /* the dropped rule is not tried again */
  EXPECT_EQ (_split_push (h, size), GST_FLOW_OK);
  EXPECT_FALSE (_split_pop_settings_warning (bus));
  EXPECT_EQ (out[1].buffers, 3U);

  _split_harness_bus_clear (h, bus);
  _split_outputs_clear (out);
  gst_harness_teardown (h);
}

/**
 * @brief A new tensorseg with an empty or uncountable segment is not taken.
 * @details Neither can be announced as a tensor or cut out of a buffer, so
 *          both are dropped with a warning before any pad changes.
 */
TEST (testTensorSplit, resizeInvalidSegment_n)
{
  const gchar *rules[] = { "0:4:4,3:4:4", "1:4:4,65536:65536:65536:65536" };
  guint i;

  for (i = 0; i < G_N_ELEMENTS (rules); i++) {
    splitPadOutput out[SPLIT_TEST_MAX_PADS] = {};
    gsize size;
    GstHarness *h = _split_harness_new ("3:4:4", out, &size);
    GstBus *bus = _split_harness_bus (h);

    SCOPED_TRACE (rules[i]);
    g_object_set (h->element, "tensorseg", "1:4:4,2:4:4", NULL);
    EXPECT_EQ (_split_push (h, size), GST_FLOW_OK);

    g_object_set (h->element, "tensorseg", rules[i], NULL);
    EXPECT_EQ (_split_push (h, size), GST_FLOW_OK);
    EXPECT_TRUE (_split_pop_settings_warning (bus));

    EXPECT_EQ (out[0].buffers, 2U);
    EXPECT_STREQ (out[0].dimension, "1:4:4");
    EXPECT_EQ (out[0].buffer_size, 16U);
    EXPECT_EQ (out[1].buffers, 2U);
    EXPECT_STREQ (out[1].dimension, "2:4:4");
    EXPECT_EQ (out[1].buffer_size, 32U);

    _split_harness_bus_clear (h, bus);
    _split_outputs_clear (out);
    gst_harness_teardown (h);
  }
}

/**
 * @brief A new tensorseg is taken when no segment goes out.
 * @details tensorpick names only a segment the rule does not have, so no pad
 *          exists and nothing has to fit or be announced.
 */
TEST (testTensorSplit, resizeWithNothingPicked)
{
  splitPadOutput out[SPLIT_TEST_MAX_PADS] = {};
  gchar *tensorseg = NULL;
  gsize size;
  GstHarness *h = _split_harness_new ("3:4:4", out, &size);
  GstBus *bus = _split_harness_bus (h);

  g_object_set (h->element, "tensorseg", "1:4:4,2:4:4", "tensorpick", "5", NULL);
  EXPECT_EQ (_split_push (h, size), GST_FLOW_OK);
  EXPECT_EQ ((guint) h->element->numsrcpads, 0U);

  g_object_set (h->element, "tensorseg", "2:4:4,1:4:4", NULL);
  EXPECT_EQ (_split_push (h, size), GST_FLOW_OK);
  EXPECT_FALSE (_split_pop_settings_warning (bus));
  EXPECT_EQ ((guint) h->element->numsrcpads, 0U);

  g_object_get (h->element, "tensorseg", &tensorseg, NULL);
  EXPECT_TRUE (g_str_has_prefix (tensorseg, "2:4:4:"));
  g_free (tensorseg);

  _split_harness_bus_clear (h, bus);
  _split_outputs_clear (out);
  gst_harness_teardown (h);
}

/**
 * @brief A new tensorseg is measured in the element type the input has when it is taken.
 * @details The input is renegotiated to float32 between the set and the next
 *          buffer, so the new segments are four times as many bytes as the
 *          rule had in uint8, and the pads announce both changes.
 */
TEST (testTensorSplit, resizeAfterRenegotiatedType)
{
  splitPadOutput out[SPLIT_TEST_MAX_PADS] = {};
  gsize size;
  GstHarness *h = _split_harness_new ("3:4:4", out, &size);

  g_object_set (h->element, "tensorseg", "1:4:4,2:4:4", NULL);
  EXPECT_EQ (_split_push (h, size), GST_FLOW_OK);

  g_object_set (h->element, "tensorseg", "2:4:4,1:4:4", NULL);
  size = _split_set_src_caps (h, "3:4:4", _NNS_FLOAT32, 0, 1);
  EXPECT_EQ (_split_push (h, size), GST_FLOW_OK);

  EXPECT_EQ (out[0].buffers, 2U);
  EXPECT_STREQ (out[0].dimension, "2:4:4");
  EXPECT_EQ (out[0].type, _NNS_FLOAT32);
  EXPECT_EQ (out[0].caps_size, 128U);
  EXPECT_EQ (out[0].buffer_size, 128U);
  EXPECT_EQ (out[0].first_byte, 0U);

  EXPECT_EQ (out[1].buffers, 2U);
  EXPECT_STREQ (out[1].dimension, "1:4:4");
  EXPECT_EQ (out[1].type, _NNS_FLOAT32);
  EXPECT_EQ (out[1].caps_size, 64U);
  EXPECT_EQ (out[1].buffer_size, 64U);
  EXPECT_EQ (out[1].first_byte, 128U);

  _split_outputs_clear (out);
  gst_harness_teardown (h);
}

/**
 * @brief A source pad that cannot take the caps its peer accepted fails the stream.
 * @details src_1 is put in flushing with its caps kept, so it refuses the
 *          caps event although nothing linked to it said no. src_0 has already
 *          announced the new rule by then, so cutting by the old one would
 *          push buffers that disagree with its caps; the buffer is refused
 *          instead, with a negotiation error.
 */
TEST (testTensorSplit, resizePadCannotTakeCaps_n)
{
  splitPadOutput out[SPLIT_TEST_MAX_PADS] = {};
  GstMessage *msg;
  GstPad *srcpad;
  guint errors = 0;
  gsize size;
  GstHarness *h = _split_harness_new ("3:4:4", out, &size);
  GstBus *bus = _split_harness_bus (h);

  g_object_set (h->element, "tensorseg", "1:4:4,2:4:4", NULL);
  EXPECT_EQ (_split_push (h, size), GST_FLOW_OK);

  srcpad = gst_element_get_static_pad (h->element, "src_1");
  ASSERT_TRUE (srcpad != NULL);
  gst_pad_push_event (srcpad, gst_event_new_flush_start ());
  EXPECT_TRUE (GST_PAD_IS_FLUSHING (srcpad));
  gst_object_unref (srcpad);

  g_object_set (h->element, "tensorseg", "2:4:4,1:4:4", NULL);
  EXPECT_EQ (_split_push (h, size), GST_FLOW_NOT_NEGOTIATED);

  while ((msg = gst_bus_pop (bus)) != NULL) {
    GError *err = NULL;

    EXPECT_NE (GST_MESSAGE_TYPE (msg), GST_MESSAGE_WARNING);
    if (GST_MESSAGE_TYPE (msg) == GST_MESSAGE_ERROR) {
      gst_message_parse_error (msg, &err, NULL);
      EXPECT_EQ (err->domain, GST_CORE_ERROR);
      EXPECT_EQ (err->code, (gint) GST_CORE_ERROR_NEGOTIATION);
      g_clear_error (&err);
      errors++;
    }
    gst_message_unref (msg);
  }
  EXPECT_EQ (errors, 1U);
  EXPECT_EQ (out[0].buffers, 1U);
  EXPECT_EQ (out[1].buffers, 1U);

  _split_harness_bus_clear (h, bus);
  _split_outputs_clear (out);
  gst_harness_teardown (h);
}

/**
 * @brief Only the segments that go out have to fit the incoming buffer.
 * @details A segment past the buffer that no pad carries is never copied.
 */
TEST (testTensorSplit, resizeUnpickedSegmentPastBuffer)
{
  splitPadOutput out[SPLIT_TEST_MAX_PADS] = {};
  gsize size;
  GstHarness *h = _split_harness_new ("3:4:4", out, &size);

  g_object_set (h->element, "tensorseg", "1:4:4,2:4:4", "tensorpick", "0", NULL);
  EXPECT_EQ (_split_push (h, size), GST_FLOW_OK);

  g_object_set (h->element, "tensorseg", "2:4:4,4:4:4", NULL);
  EXPECT_EQ (_split_push (h, size), GST_FLOW_OK);
  EXPECT_EQ (out[0].buffers, 2U);
  EXPECT_STREQ (out[0].dimension, "2:4:4");
  EXPECT_EQ (out[0].buffer_size, 32U);

  _split_outputs_clear (out);
  gst_harness_teardown (h);
}

/**
 * @brief A new tensorseg a peer does not accept is not taken, and the stream goes on.
 * @details Pushing the new segments on a pad whose peer is pinned to the old
 *          caps would make every push fail. The old rule is kept instead.
 */
TEST (testTensorSplit, resizeRefusedDownstream_n)
{
  GstHarness *h = gst_harness_new_with_padnames ("tensor_split", "sink", NULL);
  splitPinnedSink sink = { NULL, 0, 0 };
  GstPad *sinkpad = gst_pad_new ("sink", GST_PAD_SINK);
  gchar *dimension;
  GstBus *bus;
  gsize size;

  ASSERT_TRUE (h != NULL);
  gst_pad_set_event_function (sinkpad, _split_pinned_sink_event);
  gst_pad_set_query_function (sinkpad, _split_pinned_sink_query);
  gst_pad_set_chain_function (sinkpad, _split_pinned_sink_chain);
  gst_pad_set_element_private (sinkpad, &sink);
  gst_pad_set_active (sinkpad, TRUE);

  bus = _split_harness_bus (h);
  g_signal_connect (h->element, "pad-added", G_CALLBACK (_split_link_first_pad), sinkpad);
  g_object_set (h->element, "tensorseg", "1:4:4,2:4:4", "tensorpick", "0", NULL);

  size = _split_set_src_caps (h, "3:4:4", _NNS_UINT8, 0, 1);
  EXPECT_EQ (gst_harness_push (h, gst_harness_create_buffer (h, size)), GST_FLOW_OK);
  EXPECT_EQ (sink.buffers, 1U);

  g_object_set (h->element, "tensorseg", "2:4:4,1:4:4", NULL);
  EXPECT_EQ (gst_harness_push (h, gst_harness_create_buffer (h, size)), GST_FLOW_OK);
  EXPECT_GT (sink.refused, 0U);
  EXPECT_TRUE (_split_pop_settings_warning (bus));
  EXPECT_TRUE (gst_bus_pop_filtered (bus, GST_MESSAGE_ERROR) == NULL);
  EXPECT_EQ (sink.buffers, 2U);

  dimension = _split_pad_dimension (h->element, "src_0");
  EXPECT_STREQ (dimension, "1:4:4");
  g_free (dimension);

  _split_harness_bus_clear (h, bus);
  gst_harness_teardown (h);
  gst_pad_set_active (sinkpad, FALSE);
  gst_object_unref (sinkpad);
  if (sink.accepted)
    gst_caps_unref (sink.accepted);
}

/**
 * @brief A new tensorseg one peer refuses leaves every source pad as it was.
 * @details Every peer is asked before any pad changes, so the peer that would
 *          take the new dimensions is not handed them for a rule that is not
 *          taken.
 */
TEST (testTensorSplit, resizeRefusedLeavesEveryPad_n)
{
  GstHarness *h = gst_harness_new_with_padnames ("tensor_split", "sink", NULL);
  splitAnySink open = { NULL, NULL, 0 };
  splitPinnedSink pinned = { NULL, 0, 0 };
  GstPad *sinkpads[] = { gst_pad_new ("open", GST_PAD_SINK),
    gst_pad_new ("pinned", GST_PAD_SINK), NULL };
  gchar *dimension;
  GstBus *bus;
  gsize size;

  ASSERT_TRUE (h != NULL);
  open.query_caps = gst_caps_from_string ("other/tensors");
  gst_pad_set_event_function (sinkpads[0], _split_any_sink_event);
  gst_pad_set_query_function (sinkpads[0], _split_any_sink_query);
  gst_pad_set_chain_function (sinkpads[0], _split_any_sink_chain);
  gst_pad_set_element_private (sinkpads[0], &open);
  gst_pad_set_event_function (sinkpads[1], _split_pinned_sink_event);
  gst_pad_set_query_function (sinkpads[1], _split_pinned_sink_query);
  gst_pad_set_chain_function (sinkpads[1], _split_pinned_sink_chain);
  gst_pad_set_element_private (sinkpads[1], &pinned);
  gst_pad_set_active (sinkpads[0], TRUE);
  gst_pad_set_active (sinkpads[1], TRUE);

  bus = _split_harness_bus (h);
  g_signal_connect (h->element, "pad-added", G_CALLBACK (_split_link_pad_by_index), sinkpads);
  g_object_set (h->element, "tensorseg", "1:4:4,2:4:4", NULL);

  size = _split_set_src_caps (h, "3:4:4", _NNS_UINT8, 0, 1);
  EXPECT_EQ (gst_harness_push (h, gst_harness_create_buffer (h, size)), GST_FLOW_OK);

  g_object_set (h->element, "tensorseg", "2:4:4,1:4:4", NULL);
  EXPECT_EQ (gst_harness_push (h, gst_harness_create_buffer (h, size)), GST_FLOW_OK);
  EXPECT_GT (pinned.refused, 0U);
  EXPECT_TRUE (_split_pop_settings_warning (bus));

  dimension = _split_pad_dimension (h->element, "src_0");
  EXPECT_STREQ (dimension, "1:4:4");
  g_free (dimension);
  EXPECT_TRUE (open.taken != NULL);
  if (open.taken) {
    EXPECT_STREQ (gst_structure_get_string (gst_caps_get_structure (open.taken, 0), "dimensions"),
        "1:4:4");
  }
  EXPECT_EQ (open.buffers, 2U);
  EXPECT_EQ (pinned.buffers, 2U);

  _split_harness_bus_clear (h, bus);
  gst_harness_teardown (h);
  gst_pad_set_active (sinkpads[0], FALSE);
  gst_pad_set_active (sinkpads[1], FALSE);
  gst_object_unref (sinkpads[0]);
  gst_object_unref (sinkpads[1]);
  gst_caps_unref (open.query_caps);
  if (open.taken)
    gst_caps_unref (open.taken);
  if (pinned.accepted)
    gst_caps_unref (pinned.accepted);
}

/**
 * @brief A pad given new dimensions keeps the media type it was created with.
 * @details The pad, linked from "pad-added" to a peer that takes both media
 *          types, was created as other/tensor, so its new dimensions go in the
 *          singular field.
 */
TEST (testTensorSplit, resizeKeepsMediaType)
{
  GstHarness *h = gst_harness_new_with_padnames ("tensor_split", "sink", NULL);
  splitAnySink sink = { NULL, NULL, 0 };
  GstPad *sinkpad = gst_pad_new ("sink", GST_PAD_SINK);
  GstStructure *structure;
  gsize size;

  ASSERT_TRUE (h != NULL);
  sink.query_caps = gst_caps_from_string ("other/tensor; other/tensors");
  gst_pad_set_event_function (sinkpad, _split_any_sink_event);
  gst_pad_set_query_function (sinkpad, _split_any_sink_query);
  gst_pad_set_chain_function (sinkpad, _split_any_sink_chain);
  gst_pad_set_element_private (sinkpad, &sink);
  gst_pad_set_active (sinkpad, TRUE);

  g_signal_connect (h->element, "pad-added", G_CALLBACK (_split_link_first_pad), sinkpad);
  g_object_set (h->element, "tensorseg", "1:4:4,2:4:4", "tensorpick", "0", NULL);

  size = _split_set_src_caps (h, "3:4:4", _NNS_FLOAT32, 0, 1);
  EXPECT_EQ (gst_harness_push (h, gst_harness_create_buffer (h, size)), GST_FLOW_OK);

  g_object_set (h->element, "tensorseg", "2:4:4,1:4:4", NULL);
  EXPECT_EQ (gst_harness_push (h, gst_harness_create_buffer (h, size)), GST_FLOW_OK);
  EXPECT_EQ (sink.buffers, 2U);

  EXPECT_TRUE (sink.taken != NULL);
  if (sink.taken) {
    structure = gst_caps_get_structure (sink.taken, 0);
    EXPECT_STREQ (gst_structure_get_name (structure), "other/tensor");
    EXPECT_STREQ (gst_structure_get_string (structure, "dimension"), "2:4:4");
    EXPECT_STREQ (gst_structure_get_string (structure, "type"), "float32");
  }

  gst_harness_teardown (h);
  gst_pad_set_active (sinkpad, FALSE);
  gst_object_unref (sinkpad);
  gst_caps_unref (sink.query_caps);
  if (sink.taken)
    gst_caps_unref (sink.taken);
}

/**
 * @brief Give src_0 new dimensions while it is linked to a peer that names the
 *        dimension in rank 4.
 * @details src_0 carries 1:4:4 at first and is then given 2:4:4.
 * @param peer_caps what the peer answers a caps query with
 * @param[out] sink what the peer took and received
 * @param[out] warned whether the new tensorseg was refused on the bus
 * @return the dimension src_0 announces at the end, to be freed
 */
static gchar *
_split_resize_rank4_peer (const gchar *peer_caps, splitAnySink *sink, gboolean *warned)
{
  GstHarness *h = gst_harness_new_with_padnames ("tensor_split", "sink", NULL);
  GstPad *sinkpad = gst_pad_new ("sink", GST_PAD_SINK);
  gchar *dimension;
  GstBus *bus;
  gsize size;

  sink->query_caps = gst_caps_from_string (peer_caps);
  gst_pad_set_event_function (sinkpad, _split_any_sink_event);
  gst_pad_set_query_function (sinkpad, _split_any_sink_query);
  gst_pad_set_chain_function (sinkpad, _split_any_sink_chain);
  gst_pad_set_element_private (sinkpad, sink);
  gst_pad_set_active (sinkpad, TRUE);

  bus = _split_harness_bus (h);
  g_signal_connect (h->element, "pad-added", G_CALLBACK (_split_link_first_pad), sinkpad);
  g_object_set (h->element, "tensorseg", "1:4:4,2:4:4", "tensorpick", "0", NULL);

  size = _split_set_src_caps (h, "3:4:4", _NNS_UINT8, 0, 1);
  EXPECT_EQ (gst_harness_push (h, gst_harness_create_buffer (h, size)), GST_FLOW_OK);
  dimension = _split_pad_dimension (h->element, "src_0");
  EXPECT_STREQ (dimension, "1:4:4:1");
  g_free (dimension);

  g_object_set (h->element, "tensorseg", "2:4:4,1:4:4", NULL);
  EXPECT_EQ (gst_harness_push (h, gst_harness_create_buffer (h, size)), GST_FLOW_OK);
  *warned = _split_pop_settings_warning (bus);
  dimension = _split_pad_dimension (h->element, "src_0");

  _split_harness_bus_clear (h, bus);
  gst_harness_teardown (h);
  gst_pad_set_active (sinkpad, FALSE);
  gst_object_unref (sinkpad);
  gst_caps_unref (sink->query_caps);

  return dimension;
}

/**
 * @brief New dimensions are written in the rank the peer asks for.
 * @details The peer takes 2:4:4 only as 2:4:4:1, which is how the pad was
 *          described when it was created, so a rule written as 2:4:4 is taken.
 */
TEST (testTensorSplit, resizeKeepsPeerRank)
{
  splitAnySink sink = { NULL, NULL, 0 };
  gboolean warned = TRUE;
  gchar *dimension = _split_resize_rank4_peer (
      "other/tensor,dimension=1:4:4:1; other/tensor,dimension=2:4:4:1", &sink, &warned);

  EXPECT_STREQ (dimension, "2:4:4:1");
  EXPECT_FALSE (warned);
  EXPECT_EQ (sink.buffers, 2U);
  EXPECT_TRUE (sink.taken != NULL);
  if (sink.taken) {
    EXPECT_STREQ (gst_structure_get_name (gst_caps_get_structure (sink.taken, 0)), "other/tensor");
    EXPECT_STREQ (gst_structure_get_string (gst_caps_get_structure (sink.taken, 0), "dimension"),
        "2:4:4:1");
    gst_caps_unref (sink.taken);
  }
  g_free (dimension);
}

/**
 * @brief New dimensions of an other/tensors pad are written in the peer's rank.
 */
TEST (testTensorSplit, resizeKeepsPeerRankTensors)
{
  splitAnySink sink = { NULL, NULL, 0 };
  gboolean warned = TRUE;
  gchar *dimension
      = _split_resize_rank4_peer ("other/tensors,num_tensors=1,dimensions=1:4:4:1; "
                                  "other/tensors,num_tensors=1,dimensions=2:4:4:1",
          &sink, &warned);

  EXPECT_STREQ (dimension, "2:4:4:1");
  EXPECT_FALSE (warned);
  EXPECT_EQ (sink.buffers, 2U);
  EXPECT_TRUE (sink.taken != NULL);
  if (sink.taken) {
    EXPECT_STREQ (gst_structure_get_name (gst_caps_get_structure (sink.taken, 0)),
        "other/tensors");
    gst_caps_unref (sink.taken);
  }
  g_free (dimension);
}

/**
 * @brief Dimensions the peer takes in no rank are still refused.
 */
TEST (testTensorSplit, resizeKeepsPeerRankRefused_n)
{
  splitAnySink sink = { NULL, NULL, 0 };
  gboolean warned = FALSE;
  gchar *dimension = _split_resize_rank4_peer (
      "other/tensor,dimension=1:4:4:1; other/tensor,dimension=3:4:4:1", &sink, &warned);

  EXPECT_STREQ (dimension, "1:4:4:1");
  EXPECT_TRUE (warned);
  EXPECT_EQ (sink.buffers, 2U);
  if (sink.taken)
    gst_caps_unref (sink.taken);
  g_free (dimension);
}

/**
 * @brief A picked segment reaching past the incoming tensor is refused.
 * @details Only the picked segment is copied, but it starts after the segments
 *          before it, so its end is what has to fit.
 */
TEST (testTensorSplit, tensorpickPastBuffer_n)
{
  splitPadOutput out[SPLIT_TEST_MAX_PADS] = {};
  gsize size;
  GstHarness *h = _split_harness_new ("2:8:8", out, &size);

  g_object_set (h->element, "tensorseg", "1:8:8,2:8:8", "tensorpick", "1", NULL);
  EXPECT_EQ (_split_push (h, size), GST_FLOW_ERROR);
  EXPECT_EQ (out[0].buffers, 0U);

  _split_outputs_clear (out);
  gst_harness_teardown (h);
}

/**
 * @brief Number of tensor_demux source pads a demuxPadOutput array covers.
 */
#define DEMUX_TEST_MAX_PADS (4U)

/**
 * @brief What went out on one tensor_demux source pad.
 */
typedef struct {
  guint buffers; /**< number of buffers pushed on the pad */
  gchar *media; /**< media type in the caps of the pad at the last buffer */
  gchar *dimensions; /**< dimensions in the caps of the pad at the last buffer */
  gchar *types; /**< element types in the caps of the pad at the last buffer */
  gint rate_n; /**< framerate numerator in the caps of the pad */
  gint rate_d; /**< framerate denominator in the caps of the pad */
  gsize caps_size; /**< bytes of the tensors the caps of the pad describe */
  gsize buffer_size; /**< bytes of the last buffer */
  guint first_byte; /**< first byte of the last buffer */
} demuxPadOutput;

/**
 * @brief Buffer probe recording what goes out on a tensor_demux source pad.
 * @details The buffer is dropped, which the pad reports as a successful push,
 *          so the element goes on to the next pad as if it were linked.
 */
static GstPadProbeReturn
_demux_record_output (GstPad *pad, GstPadProbeInfo *info, gpointer user_data)
{
  demuxPadOutput *outputs = (demuxPadOutput *) user_data;
  GstBuffer *buf = GST_PAD_PROBE_INFO_BUFFER (info);
  gchar *name = gst_pad_get_name (pad);
  guint idx = (guint) g_ascii_strtoull (name + strlen ("src_"), NULL, 10);
  GstCaps *caps = gst_pad_get_current_caps (pad);
  GstTensorsConfig config;
  demuxPadOutput *out;
  guint8 first = 0;

  g_free (name);
  EXPECT_LT (idx, DEMUX_TEST_MAX_PADS);
  EXPECT_TRUE (caps != NULL);
  if (idx >= DEMUX_TEST_MAX_PADS || caps == NULL)
    goto done;

  out = &outputs[idx];
  out->buffers++;
  out->buffer_size = gst_buffer_get_size (buf);
  gst_buffer_extract (buf, 0, &first, 1);
  out->first_byte = first;

  g_free (out->media);
  out->media = g_strdup (gst_structure_get_name (gst_caps_get_structure (caps, 0)));

  gst_tensors_config_init (&config);
  if (gst_tensors_config_from_caps (&config, caps, TRUE)) {
    g_free (out->dimensions);
    g_free (out->types);
    out->dimensions = gst_tensors_info_get_dimensions_string (&config.info);
    out->types = gst_tensors_info_get_types_string (&config.info);
    out->rate_n = config.rate_n;
    out->rate_d = config.rate_d;
    out->caps_size = gst_tensors_info_get_size (&config.info, -1);
  }
  gst_tensors_config_free (&config);

done:
  if (caps)
    gst_caps_unref (caps);
  return GST_PAD_PROBE_DROP;
}

/**
 * @brief Handler of "pad-added", which puts the recording probe on the pad.
 */
static void
_demux_pad_added (GstElement *element, GstPad *pad, gpointer user_data)
{
  UNUSED (element);

  gst_pad_add_probe (pad, GST_PAD_PROBE_TYPE_BUFFER, _demux_record_output, user_data, NULL);
}

/**
 * @brief Handler of "no-more-pads", which counts how often it is reported.
 */
static void
_demux_no_more_pads (GstElement *element, gpointer user_data)
{
  UNUSED (element);

  (*(guint *) user_data)++;
}

/**
 * @brief Build the caps of a static tensors stream.
 * @param[out] size bytes of one frame of the stream
 */
static GstCaps *
_demux_stream_caps (const gchar *dimensions, const gchar *types, gint rate_n,
    gint rate_d, gsize *size)
{
  GstTensorsConfig config;
  GstCaps *caps;

  gst_tensors_config_init (&config);
  config.info.num_tensors
      = gst_tensors_info_parse_dimensions_string (&config.info, dimensions);
  gst_tensors_info_parse_types_string (&config.info, types);
  config.rate_n = rate_n;
  config.rate_d = rate_d;

  caps = gst_tensors_caps_from_config (&config);
  *size = gst_tensors_info_get_size (&config.info, -1);
  gst_tensors_config_free (&config);

  return caps;
}

/**
 * @brief Feed a tensor_demux harness a stream of the given description.
 * @return bytes of one frame of the stream
 */
static gsize
_demux_set_src_caps (GstHarness *h, const gchar *dimensions, const gchar *types,
    gint rate_n, gint rate_d)
{
  gsize size;

  gst_harness_set_src_caps (
      h, _demux_stream_caps (dimensions, types, rate_n, rate_d, &size));

  return size;
}

/**
 * @brief Get a tensor_demux harness fed with two uint8 tensors, 1:4:4 and 2:4:4.
 * @param[out] size bytes of one incoming frame
 */
static GstHarness *
_demux_harness_new (demuxPadOutput *outputs, gsize *size)
{
  GstHarness *h = gst_harness_new_with_padnames ("tensor_demux", "sink", NULL);

  g_signal_connect (h->element, "pad-added", G_CALLBACK (_demux_pad_added), outputs);
  *size = _demux_set_src_caps (h, "1:4:4,2:4:4", "uint8,uint8", 0, 1);

  return h;
}

/**
 * @brief Push a frame whose byte i is i % 256, so a tensor is known by its first byte.
 */
static GstFlowReturn
_demux_push (GstHarness *h, gsize size)
{
  GstBuffer *buf = gst_harness_create_buffer (h, size);
  GstMapInfo map;
  gsize i;

  if (!gst_buffer_map (buf, &map, GST_MAP_WRITE)) {
    gst_buffer_unref (buf);
    return GST_FLOW_ERROR;
  }
  for (i = 0; i < size; i++)
    map.data[i] = (guint8) i;
  gst_buffer_unmap (buf, &map);

  return gst_harness_push (h, buf);
}

/**
 * @brief Release what a demuxPadOutput array holds.
 */
static void
_demux_outputs_clear (demuxPadOutput *outputs)
{
  guint i;

  for (i = 0; i < DEMUX_TEST_MAX_PADS; i++) {
    g_free (outputs[i].media);
    g_free (outputs[i].dimensions);
    g_free (outputs[i].types);
  }
}

/**
 * @brief Tell whether the element posted a warning, and take it off the bus.
 */
static gboolean
_demux_pop_warning (GstBus *bus)
{
  GstMessage *msg = gst_bus_pop_filtered (bus, GST_MESSAGE_WARNING);

  if (msg == NULL)
    return FALSE;

  gst_message_unref (msg);
  return TRUE;
}

/**
 * @brief A malformed index must not redirect a pad to tensor zero.
 */
TEST (testTensorDemux, malformedTensorpick_n)
{
  const gchar *invalid[] = {
    "0oops",
    "0,1:bad",
    "1++0",
    "1:",
    "0,,1",
    "-1",
    "4294967296",
  };

  for (const gchar *pick : invalid) {
    demuxPadOutput out[DEMUX_TEST_MAX_PADS] = {};
    gsize size;
    GstHarness *h = _demux_harness_new (out, &size);
    GstBus *bus = _split_harness_bus (h);
    gchar *selection = NULL;

    g_object_set (h->element, "tensorpick", "1", NULL);
    g_object_set (h->element, "tensorpick", pick, NULL);
    EXPECT_TRUE (_demux_pop_warning (bus)) << pick;
    g_object_get (h->element, "tensorpick", &selection, NULL);
    EXPECT_STREQ (selection, "1") << pick;
    g_free (selection);

    EXPECT_EQ (_demux_push (h, size), GST_FLOW_OK) << pick;
    EXPECT_EQ ((guint) h->element->numsrcpads, 1U) << pick;
    EXPECT_EQ (out[0].buffer_size, 32U) << pick;
    EXPECT_EQ (out[0].first_byte, 16U) << pick;

    _split_harness_bus_clear (h, bus);
    _demux_outputs_clear (out);
    gst_harness_teardown (h);
  }
}

/**
 * @brief Allow whitespace around grouped indices and an empty selection to reset.
 */
TEST (testTensorDemux, groupedTensorpickAndReset)
{
  demuxPadOutput out[DEMUX_TEST_MAX_PADS] = {};
  gsize size;
  GstHarness *h = _demux_harness_new (out, &size);
  GstBus *bus = _split_harness_bus (h);
  gchar *selection = NULL;

  g_object_set (h->element, "tensorpick", "1", NULL);
  g_object_set (h->element, "tensorpick", "", NULL);
  g_object_get (h->element, "tensorpick", &selection, NULL);
  EXPECT_STREQ (selection, "");
  g_free (selection);

  g_object_set (h->element, "tensorpick", " 01 + 0 , 0 : 1 ", NULL);
  EXPECT_FALSE (_demux_pop_warning (bus));
  EXPECT_EQ (_demux_push (h, size), GST_FLOW_OK);
  EXPECT_STREQ (out[0].dimensions, "2:4:4,1:4:4");
  EXPECT_STREQ (out[1].dimensions, "1:4:4,2:4:4");
  EXPECT_EQ (out[0].first_byte, 16U);
  EXPECT_EQ (out[1].first_byte, 0U);

  _split_harness_bus_clear (h, bus);
  _demux_outputs_clear (out);
  gst_harness_teardown (h);
}

/**
 * @brief Without tensorpick, src_n carries tensor n, described by the input.
 */
TEST (testTensorDemux, tensorsWithoutTensorpick)
{
  demuxPadOutput out[DEMUX_TEST_MAX_PADS] = {};
  gsize size;
  GstHarness *h = _demux_harness_new (out, &size);

  EXPECT_EQ (_demux_push (h, size), GST_FLOW_OK);
  EXPECT_EQ (_demux_push (h, size), GST_FLOW_OK);
  EXPECT_EQ ((guint) h->element->numsrcpads, 2U);

  EXPECT_EQ (out[0].buffers, 2U);
  EXPECT_STREQ (out[0].media, "other/tensors");
  EXPECT_STREQ (out[0].dimensions, "1:4:4");
  EXPECT_STREQ (out[0].types, "uint8");
  EXPECT_EQ (out[0].caps_size, 16U);
  EXPECT_EQ (out[0].buffer_size, 16U);
  EXPECT_EQ (out[0].first_byte, 0U);

  EXPECT_EQ (out[1].buffers, 2U);
  EXPECT_STREQ (out[1].dimensions, "2:4:4");
  EXPECT_EQ (out[1].caps_size, 32U);
  EXPECT_EQ (out[1].buffer_size, 32U);
  EXPECT_EQ (out[1].first_byte, 16U);

  _demux_outputs_clear (out);
  gst_harness_teardown (h);
}

/**
 * @brief A tensorpick set while the stream runs is refused, selection and pads intact.
 * @details The caps of a source pad are taken when it is created, so a
 *          selection that changed under it would put another tensor on src_0
 *          than it announces, and add a pad after no-more-pads.
 */
TEST (testTensorDemux, setTensorpickWhileStreaming_n)
{
  demuxPadOutput out[DEMUX_TEST_MAX_PADS] = {};
  gchar *tensorpick = NULL;
  guint no_more_pads = 0;
  gsize size;
  GstHarness *h = _demux_harness_new (out, &size);
  GstBus *bus = _split_harness_bus (h);

  g_signal_connect (h->element, "no-more-pads", G_CALLBACK (_demux_no_more_pads), &no_more_pads);
  g_object_set (h->element, "tensorpick", "1", NULL);
  EXPECT_FALSE (_demux_pop_warning (bus));
  EXPECT_EQ (_demux_push (h, size), GST_FLOW_OK);

  g_object_set (h->element, "tensorpick", "0,1", NULL);
  EXPECT_TRUE (_demux_pop_warning (bus));
  g_object_get (h->element, "tensorpick", &tensorpick, NULL);
  EXPECT_STREQ (tensorpick, "1");
  g_free (tensorpick);

  EXPECT_EQ (_demux_push (h, size), GST_FLOW_OK);
  EXPECT_EQ ((guint) h->element->numsrcpads, 1U);
  EXPECT_EQ (no_more_pads, 1U);

  EXPECT_EQ (out[0].buffers, 2U);
  EXPECT_STREQ (out[0].dimensions, "2:4:4");
  EXPECT_EQ (out[0].caps_size, 32U);
  EXPECT_EQ (out[0].buffer_size, 32U);
  EXPECT_EQ (out[0].first_byte, 16U);
  EXPECT_EQ (out[1].buffers, 0U);

  _split_harness_bus_clear (h, bus);
  _demux_outputs_clear (out);
  gst_harness_teardown (h);
}

/**
 * @brief A tensorpick given to a running element that had none is refused as well.
 */
TEST (testTensorDemux, setFirstTensorpickWhileStreaming_n)
{
  demuxPadOutput out[DEMUX_TEST_MAX_PADS] = {};
  gchar *tensorpick = NULL;
  gsize size;
  GstHarness *h = _demux_harness_new (out, &size);
  GstBus *bus = _split_harness_bus (h);

  EXPECT_EQ (_demux_push (h, size), GST_FLOW_OK);

  g_object_set (h->element, "tensorpick", "1", NULL);
  EXPECT_TRUE (_demux_pop_warning (bus));
  g_object_get (h->element, "tensorpick", &tensorpick, NULL);
  EXPECT_STREQ (tensorpick, "");
  g_free (tensorpick);

  EXPECT_EQ (_demux_push (h, size), GST_FLOW_OK);
  EXPECT_EQ (out[0].buffers, 2U);
  EXPECT_EQ (out[0].buffer_size, 16U);
  EXPECT_EQ (out[1].buffers, 2U);
  EXPECT_EQ (out[1].buffer_size, 32U);

  _split_harness_bus_clear (h, bus);
  _demux_outputs_clear (out);
  gst_harness_teardown (h);
}

/**
 * @brief Setting the tensorpick the element already has is not a change, nor refused.
 */
TEST (testTensorDemux, setSameTensorpickWhileStreaming)
{
  demuxPadOutput out[DEMUX_TEST_MAX_PADS] = {};
  gsize size;
  GstHarness *h = _demux_harness_new (out, &size);
  GstBus *bus = _split_harness_bus (h);

  g_object_set (h->element, "tensorpick", "1,0:1", NULL);
  EXPECT_EQ (_demux_push (h, size), GST_FLOW_OK);

  g_object_set (h->element, "tensorpick", "1,0:1", NULL);
  EXPECT_FALSE (_demux_pop_warning (bus));

  /* the separators and the blanks the property accepts do not make it another selection */
  g_object_set (h->element, "tensorpick", "1; 0:1", NULL);
  EXPECT_FALSE (_demux_pop_warning (bus));
  g_object_set (h->element, "tensorpick", "1,0+1", NULL);
  EXPECT_FALSE (_demux_pop_warning (bus));

  /* a selection that is the start of the one it holds is another one */
  g_object_set (h->element, "tensorpick", "1", NULL);
  EXPECT_TRUE (_demux_pop_warning (bus));

  /* so is one that goes on after it */
  g_object_set (h->element, "tensorpick", "1,0:1,0", NULL);
  EXPECT_TRUE (_demux_pop_warning (bus));

  /* and one that combines other tensors on a pad */
  g_object_set (h->element, "tensorpick", "1,0", NULL);
  EXPECT_TRUE (_demux_pop_warning (bus));

  g_object_set (h->element, "silent", FALSE, NULL);
  EXPECT_FALSE (_demux_pop_warning (bus));

  EXPECT_EQ (_demux_push (h, size), GST_FLOW_OK);
  EXPECT_EQ (out[0].buffers, 2U);
  EXPECT_EQ (out[0].buffer_size, 32U);
  EXPECT_EQ (out[1].buffers, 2U);
  EXPECT_STREQ (out[1].dimensions, "1:4:4,2:4:4");
  EXPECT_EQ (out[1].caps_size, 48U);
  EXPECT_EQ (out[1].buffer_size, 48U);

  _split_harness_bus_clear (h, bus);
  _demux_outputs_clear (out);
  gst_harness_teardown (h);
}

/**
 * @brief A tensorpick set in READY is taken, and describes the pads of the next stream.
 */
TEST (testTensorDemux, setTensorpickInReady)
{
  demuxPadOutput out[DEMUX_TEST_MAX_PADS] = {};
  gchar *tensorpick = NULL;
  gsize size;
  GstHarness *h = _demux_harness_new (out, &size);
  GstBus *bus = _split_harness_bus (h);

  g_object_set (h->element, "tensorpick", "1", NULL);
  EXPECT_EQ (_demux_push (h, size), GST_FLOW_OK);
  EXPECT_STREQ (out[0].dimensions, "2:4:4");

  EXPECT_EQ (gst_element_set_state (h->element, GST_STATE_READY), GST_STATE_CHANGE_SUCCESS);
  EXPECT_EQ ((guint) h->element->numsrcpads, 0U);

  g_object_set (h->element, "tensorpick", "0", NULL);
  EXPECT_FALSE (_demux_pop_warning (bus));
  g_object_get (h->element, "tensorpick", &tensorpick, NULL);
  EXPECT_STREQ (tensorpick, "0");
  g_free (tensorpick);

  EXPECT_EQ (gst_element_set_state (h->element, GST_STATE_PLAYING), GST_STATE_CHANGE_SUCCESS);
  size = _demux_set_src_caps (h, "1:4:4,2:4:4", "uint8,uint8", 30, 1);
  EXPECT_EQ (_demux_push (h, size), GST_FLOW_OK);

  EXPECT_EQ ((guint) h->element->numsrcpads, 1U);
  EXPECT_EQ (out[0].buffers, 2U);
  EXPECT_STREQ (out[0].dimensions, "1:4:4");
  EXPECT_EQ (out[0].caps_size, 16U);
  EXPECT_EQ (out[0].buffer_size, 16U);
  EXPECT_EQ (out[0].first_byte, 0U);

  _split_harness_bus_clear (h, bus);
  _demux_outputs_clear (out);
  gst_harness_teardown (h);
}

/**
 * @brief An input type changing while the stream runs reaches every source pad.
 */
TEST (testTensorDemux, renegotiateInputType)
{
  demuxPadOutput out[DEMUX_TEST_MAX_PADS] = {};
  gsize size;
  GstHarness *h = _demux_harness_new (out, &size);

  EXPECT_EQ (_demux_push (h, size), GST_FLOW_OK);
  EXPECT_STREQ (out[0].types, "uint8");
  EXPECT_STREQ (out[1].types, "uint8");

  size = _demux_set_src_caps (h, "1:4:4,2:4:4", "float32,float32", 0, 1);
  EXPECT_EQ (_demux_push (h, size), GST_FLOW_OK);
  EXPECT_EQ ((guint) h->element->numsrcpads, 2U);

  EXPECT_EQ (out[0].buffers, 2U);
  EXPECT_STREQ (out[0].media, "other/tensors");
  EXPECT_STREQ (out[0].dimensions, "1:4:4");
  EXPECT_STREQ (out[0].types, "float32");
  EXPECT_EQ (out[0].caps_size, 64U);
  EXPECT_EQ (out[0].buffer_size, 64U);

  EXPECT_EQ (out[1].buffers, 2U);
  EXPECT_STREQ (out[1].dimensions, "2:4:4");
  EXPECT_STREQ (out[1].types, "float32");
  EXPECT_EQ (out[1].caps_size, 128U);
  EXPECT_EQ (out[1].buffer_size, 128U);

  _demux_outputs_clear (out);
  gst_harness_teardown (h);
}

/**
 * @brief An input shape changing while the stream runs reaches the pad it concerns.
 * @details A pad takes its dimension from the input, so src_0 would otherwise
 *          announce 16 bytes for the 32-byte buffers it carries. src_1 carries
 *          what it did, and its caps are not touched.
 */
TEST (testTensorDemux, renegotiateInputDimension)
{
  demuxPadOutput out[DEMUX_TEST_MAX_PADS] = {};
  GstPad *srcpad;
  GstCaps *before = NULL, *after;
  gsize size;
  GstHarness *h = _demux_harness_new (out, &size);

  EXPECT_EQ (_demux_push (h, size), GST_FLOW_OK);
  srcpad = gst_element_get_static_pad (h->element, "src_1");
  ASSERT_TRUE (srcpad != NULL);
  before = gst_pad_get_current_caps (srcpad);

  size = _demux_set_src_caps (h, "2:4:4,2:4:4", "uint8,uint8", 0, 1);
  EXPECT_EQ (_demux_push (h, size), GST_FLOW_OK);

  EXPECT_EQ (out[0].buffers, 2U);
  EXPECT_STREQ (out[0].dimensions, "2:4:4");
  EXPECT_EQ (out[0].caps_size, 32U);
  EXPECT_EQ (out[0].buffer_size, 32U);
  EXPECT_EQ (out[0].first_byte, 0U);

  EXPECT_EQ (out[1].buffers, 2U);
  EXPECT_STREQ (out[1].dimensions, "2:4:4");
  EXPECT_EQ (out[1].caps_size, 32U);
  EXPECT_EQ (out[1].buffer_size, 32U);
  EXPECT_EQ (out[1].first_byte, 32U);

  /* the very caps object: no caps event went out on the pad nothing changed for */
  after = gst_pad_get_current_caps (srcpad);
  EXPECT_TRUE (before == after);

  gst_caps_unref (before);
  gst_caps_unref (after);
  gst_object_unref (srcpad);
  _demux_outputs_clear (out);
  gst_harness_teardown (h);
}

/**
 * @brief An input framerate changing while the stream runs reaches every source pad.
 */
TEST (testTensorDemux, renegotiateInputFramerate)
{
  demuxPadOutput out[DEMUX_TEST_MAX_PADS] = {};
  gsize size;
  GstHarness *h = _demux_harness_new (out, &size);

  EXPECT_EQ (_demux_push (h, size), GST_FLOW_OK);
  EXPECT_EQ (out[0].rate_n, 0);
  EXPECT_EQ (out[0].rate_d, 1);

  size = _demux_set_src_caps (h, "1:4:4,2:4:4", "uint8,uint8", 30, 1);
  EXPECT_EQ (_demux_push (h, size), GST_FLOW_OK);

  EXPECT_EQ (out[0].buffers, 2U);
  EXPECT_EQ (out[0].rate_n, 30);
  EXPECT_EQ (out[0].rate_d, 1);
  EXPECT_EQ (out[0].caps_size, 16U);
  EXPECT_EQ (out[0].buffer_size, 16U);
  EXPECT_EQ (out[1].buffers, 2U);
  EXPECT_EQ (out[1].rate_n, 30);
  EXPECT_EQ (out[1].rate_d, 1);

  _demux_outputs_clear (out);
  gst_harness_teardown (h);
}

/**
 * @brief A renegotiated input reaches the pads a tensorpick combines tensors on.
 */
TEST (testTensorDemux, renegotiateWithTensorpick)
{
  demuxPadOutput out[DEMUX_TEST_MAX_PADS] = {};
  guint no_more_pads = 0;
  gsize size;
  GstHarness *h = _demux_harness_new (out, &size);

  g_signal_connect (h->element, "no-more-pads", G_CALLBACK (_demux_no_more_pads), &no_more_pads);
  g_object_set (h->element, "tensorpick", "1,1:0", NULL);
  EXPECT_EQ (_demux_push (h, size), GST_FLOW_OK);
  EXPECT_STREQ (out[0].dimensions, "2:4:4");
  EXPECT_STREQ (out[1].dimensions, "2:4:4,1:4:4");
  EXPECT_STREQ (out[1].types, "uint8,uint8");

  size = _demux_set_src_caps (h, "1:4:4,3:4:4", "uint8,int16", 0, 1);
  EXPECT_EQ (_demux_push (h, size), GST_FLOW_OK);
  EXPECT_EQ ((guint) h->element->numsrcpads, 2U);
  EXPECT_EQ (no_more_pads, 1U);

  EXPECT_EQ (out[0].buffers, 2U);
  EXPECT_STREQ (out[0].dimensions, "3:4:4");
  EXPECT_STREQ (out[0].types, "int16");
  EXPECT_EQ (out[0].caps_size, 96U);
  EXPECT_EQ (out[0].buffer_size, 96U);
  EXPECT_EQ (out[0].first_byte, 16U);

  EXPECT_EQ (out[1].buffers, 2U);
  EXPECT_STREQ (out[1].dimensions, "3:4:4,1:4:4");
  EXPECT_STREQ (out[1].types, "int16,uint8");
  EXPECT_EQ (out[1].caps_size, 112U);
  EXPECT_EQ (out[1].buffer_size, 112U);

  _demux_outputs_clear (out);
  gst_harness_teardown (h);
}

/**
 * @brief An input renegotiated before the first buffer describes the pads that follow.
 */
TEST (testTensorDemux, renegotiateBeforeFirstBuffer)
{
  demuxPadOutput out[DEMUX_TEST_MAX_PADS] = {};
  gsize size;
  GstHarness *h = _demux_harness_new (out, &size);

  size = _demux_set_src_caps (h, "1:4:4,2:4:4", "float32,float32", 0, 1);
  EXPECT_EQ ((guint) h->element->numsrcpads, 0U);
  EXPECT_EQ (_demux_push (h, size), GST_FLOW_OK);

  EXPECT_EQ (out[0].buffers, 1U);
  EXPECT_STREQ (out[0].types, "float32");
  EXPECT_EQ (out[0].caps_size, 64U);
  EXPECT_EQ (out[0].buffer_size, 64U);
  EXPECT_EQ (out[1].buffers, 1U);
  EXPECT_EQ (out[1].caps_size, 128U);
  EXPECT_EQ (out[1].buffer_size, 128U);

  _demux_outputs_clear (out);
  gst_harness_teardown (h);
}

/**
 * @brief An input renegotiated to more tensors gets a pad for each new one.
 * @details Without tensorpick the element never reports no-more-pads, and goes
 *          on creating a pad for a tensor it sees for the first time. The pads
 *          that exist follow the renegotiation like any other.
 */
TEST (testTensorDemux, renegotiateMoreTensors)
{
  demuxPadOutput out[DEMUX_TEST_MAX_PADS] = {};
  guint no_more_pads = 0;
  gsize size;
  GstHarness *h = _demux_harness_new (out, &size);

  g_signal_connect (h->element, "no-more-pads", G_CALLBACK (_demux_no_more_pads), &no_more_pads);
  EXPECT_EQ (_demux_push (h, size), GST_FLOW_OK);
  EXPECT_EQ ((guint) h->element->numsrcpads, 2U);

  size = _demux_set_src_caps (h, "2:4:4,2:4:4,3:4:4", "uint8,uint8,uint8", 0, 1);
  EXPECT_EQ (_demux_push (h, size), GST_FLOW_OK);
  EXPECT_EQ ((guint) h->element->numsrcpads, 3U);
  EXPECT_EQ (no_more_pads, 0U);

  EXPECT_EQ (out[0].buffers, 2U);
  EXPECT_STREQ (out[0].dimensions, "2:4:4");
  EXPECT_EQ (out[0].buffer_size, 32U);
  EXPECT_EQ (out[1].buffers, 2U);
  EXPECT_EQ (out[1].buffer_size, 32U);
  EXPECT_EQ (out[2].buffers, 1U);
  EXPECT_STREQ (out[2].dimensions, "3:4:4");
  EXPECT_EQ (out[2].caps_size, 48U);
  EXPECT_EQ (out[2].buffer_size, 48U);
  EXPECT_EQ (out[2].first_byte, 64U);

  _demux_outputs_clear (out);
  gst_harness_teardown (h);
}

/**
 * @brief An input renegotiated to fewer tensors leaves the pad it has nothing for alone.
 * @details The pad stays, announcing what it last carried, and gets no buffer.
 */
TEST (testTensorDemux, renegotiateFewerTensors)
{
  demuxPadOutput out[DEMUX_TEST_MAX_PADS] = {};
  GstPad *srcpad;
  GstCaps *before = NULL, *after;
  gsize size;
  GstHarness *h = _demux_harness_new (out, &size);

  EXPECT_EQ (_demux_push (h, size), GST_FLOW_OK);
  srcpad = gst_element_get_static_pad (h->element, "src_1");
  ASSERT_TRUE (srcpad != NULL);
  before = gst_pad_get_current_caps (srcpad);

  size = _demux_set_src_caps (h, "3:4:4", "uint8", 0, 1);
  EXPECT_EQ (_demux_push (h, size), GST_FLOW_OK);
  EXPECT_EQ ((guint) h->element->numsrcpads, 2U);

  EXPECT_EQ (out[0].buffers, 2U);
  EXPECT_STREQ (out[0].dimensions, "3:4:4");
  EXPECT_EQ (out[0].caps_size, 48U);
  EXPECT_EQ (out[0].buffer_size, 48U);
  EXPECT_EQ (out[1].buffers, 1U);

  after = gst_pad_get_current_caps (srcpad);
  EXPECT_TRUE (before == after);

  gst_caps_unref (before);
  gst_caps_unref (after);
  gst_object_unref (srcpad);
  _demux_outputs_clear (out);
  gst_harness_teardown (h);
}

/**
 * @brief An input renegotiated below what tensorpick names is refused per buffer.
 * @details The pad of the missing tensor is left as it was, and the buffer
 *          that no longer holds the tensor is refused rather than passed on.
 */
TEST (testTensorDemux, renegotiateBelowTensorpick_n)
{
  demuxPadOutput out[DEMUX_TEST_MAX_PADS] = {};
  gsize size;
  GstHarness *h = _demux_harness_new (out, &size);

  g_object_set (h->element, "tensorpick", "1", NULL);
  EXPECT_EQ (_demux_push (h, size), GST_FLOW_OK);

  size = _demux_set_src_caps (h, "3:4:4", "uint8", 0, 1);
  EXPECT_EQ (_demux_push (h, size), GST_FLOW_ERROR);

  EXPECT_EQ (out[0].buffers, 1U);
  EXPECT_STREQ (out[0].dimensions, "2:4:4");

  _demux_outputs_clear (out);
  gst_harness_teardown (h);
}

/**
 * @brief An input renegotiated from static to flexible is refused, as it was.
 * @details The pads announce the flexible stream, and the buffer that carries
 *          no flexible header is refused.
 */
TEST (testTensorDemux, renegotiateStaticToFlexible_n)
{
  demuxPadOutput out[DEMUX_TEST_MAX_PADS] = {};
  GstPad *srcpad;
  GstCaps *caps;
  gsize size;
  GstHarness *h = _demux_harness_new (out, &size);

  EXPECT_EQ (_demux_push (h, size), GST_FLOW_OK);

  gst_harness_set_src_caps (
      h, gst_caps_from_string ("other/tensors,format=flexible,framerate=0/1"));
  srcpad = gst_element_get_static_pad (h->element, "src_0");
  ASSERT_TRUE (srcpad != NULL);
  caps = gst_pad_get_current_caps (srcpad);
  ASSERT_TRUE (caps != NULL);
  EXPECT_STREQ (gst_structure_get_string (gst_caps_get_structure (caps, 0), "format"), "flexible");
  gst_caps_unref (caps);
  gst_object_unref (srcpad);

  EXPECT_EQ (_demux_push (h, size), GST_FLOW_ERROR);
  EXPECT_EQ (out[0].buffers, 1U);
  EXPECT_EQ (out[1].buffers, 1U);

  _demux_outputs_clear (out);
  gst_harness_teardown (h);
}

/**
 * @brief Read the framerate numerator a source pad of the element announces.
 * @return the numerator, -1 if the pad or its caps are missing or not flexible
 */
static gint
_demux_flexible_pad_rate (GstElement *element, const gchar *name)
{
  GstPad *srcpad = gst_element_get_static_pad (element, name);
  GstCaps *caps = srcpad ? gst_pad_get_current_caps (srcpad) : NULL;
  gint rate_n = -1, rate_d = 0;

  if (caps) {
    GstStructure *structure = gst_caps_get_structure (caps, 0);

    if (g_strcmp0 (gst_structure_get_string (structure, "format"), "flexible") == 0)
      gst_structure_get_fraction (structure, "framerate", &rate_n, &rate_d);
    gst_caps_unref (caps);
  }
  if (srcpad)
    gst_object_unref (srcpad);

  return rate_n;
}

/**
 * @brief A flexible input renegotiated to another framerate reaches the source pads.
 * @details The caps of a flexible stream describe no tensor, so the pads are
 *          not found by the tensors of the input.
 */
TEST (testTensorDemux, renegotiateFlexibleFramerate)
{
  GstHarness *h = gst_harness_new_with_padnames ("tensor_demux", "sink", NULL);

  ASSERT_TRUE (h != NULL);
  gst_harness_set_src_caps (
      h, gst_caps_from_string ("other/tensors,format=flexible,framerate=10/1"));
  EXPECT_EQ (_push_flex_uint8_sequence (h, 4, 4, 16), GST_FLOW_NOT_LINKED);
  EXPECT_EQ (_demux_flexible_pad_rate (h->element, "src_0"), 10);

  gst_harness_set_src_caps (
      h, gst_caps_from_string ("other/tensors,format=flexible,framerate=30/1"));
  EXPECT_EQ (_demux_flexible_pad_rate (h->element, "src_0"), 30);
  EXPECT_EQ ((guint) h->element->numsrcpads, 1U);

  gst_harness_teardown (h);
}

/**
 * @brief A flexible input renegotiated to static makes its pads static.
 * @details The pads were flexible for the input, not for a peer, and would
 *          otherwise announce flexible tensors for buffers without a header.
 */
TEST (testTensorDemux, renegotiateFlexibleToStatic)
{
  GstHarness *h = gst_harness_new_with_padnames ("tensor_demux", "sink", NULL);
  GstStructure *structure;
  GstPad *srcpad;
  GstCaps *caps;
  gsize size;

  ASSERT_TRUE (h != NULL);
  gst_harness_set_src_caps (
      h, gst_caps_from_string ("other/tensors,format=flexible,framerate=10/1"));
  EXPECT_EQ (_push_flex_uint8_sequence (h, 4, 4, 16), GST_FLOW_NOT_LINKED);
  EXPECT_EQ (_demux_flexible_pad_rate (h->element, "src_0"), 10);

  size = _demux_set_src_caps (h, "1:4:4", "uint8", 10, 1);
  EXPECT_EQ (size, 16U);
  srcpad = gst_element_get_static_pad (h->element, "src_0");
  ASSERT_TRUE (srcpad != NULL);
  caps = gst_pad_get_current_caps (srcpad);
  ASSERT_TRUE (caps != NULL);
  structure = gst_caps_get_structure (caps, 0);
  EXPECT_STREQ (gst_structure_get_string (structure, "format"), "static");
  EXPECT_STREQ (gst_structure_get_string (structure, "dimensions"), "1:4:4");
  EXPECT_STREQ (gst_structure_get_string (structure, "types"), "uint8");
  gst_caps_unref (caps);
  gst_object_unref (srcpad);

  gst_harness_teardown (h);
}

/**
 * @brief Set up a sink pad that takes any caps and remembers them.
 */
static GstPad *
_demux_any_sink_new (splitAnySink *sink, const gchar *query_caps)
{
  GstPad *sinkpad = gst_pad_new ("sink", GST_PAD_SINK);

  sink->query_caps = gst_caps_from_string (query_caps);
  gst_pad_set_event_function (sinkpad, _split_any_sink_event);
  gst_pad_set_query_function (sinkpad, _split_any_sink_query);
  gst_pad_set_chain_function (sinkpad, _split_any_sink_chain);
  gst_pad_set_element_private (sinkpad, sink);
  gst_pad_set_active (sinkpad, TRUE);

  return sinkpad;
}

/**
 * @brief Release a sink pad of _demux_any_sink_new() and what it remembers.
 */
static void
_demux_any_sink_free (GstPad *sinkpad, splitAnySink *sink)
{
  gst_pad_set_active (sinkpad, FALSE);
  gst_object_unref (sinkpad);
  gst_caps_unref (sink->query_caps);
  if (sink->taken)
    gst_caps_unref (sink->taken);
}

/**
 * @brief A pad created as other/tensor is renegotiated as other/tensor.
 * @details A peer linked from "pad-added" is there when the pad is described,
 *          and one that takes other/tensor gets other/tensor.
 */
TEST (testTensorDemux, renegotiateKeepsMediaTypeTensor)
{
  GstHarness *h = gst_harness_new_with_padnames ("tensor_demux", "sink", NULL);
  splitAnySink sink = { NULL, NULL, 0 };
  GstPad *sinkpad = _demux_any_sink_new (&sink, "other/tensor; other/tensors");
  GstStructure *structure;
  gsize size;

  ASSERT_TRUE (h != NULL);
  g_signal_connect (h->element, "pad-added", G_CALLBACK (_split_link_first_pad), sinkpad);
  g_object_set (h->element, "tensorpick", "0", NULL);

  size = _demux_set_src_caps (h, "1:4:4,2:4:4", "uint8,uint8", 0, 1);
  EXPECT_EQ (_demux_push (h, size), GST_FLOW_OK);
  ASSERT_TRUE (sink.taken != NULL);
  structure = gst_caps_get_structure (sink.taken, 0);
  EXPECT_STREQ (gst_structure_get_name (structure), "other/tensor");
  EXPECT_STREQ (gst_structure_get_string (structure, "type"), "uint8");

  size = _demux_set_src_caps (h, "2:4:4,2:4:4", "float32,uint8", 0, 1);
  EXPECT_EQ (_demux_push (h, size), GST_FLOW_OK);
  EXPECT_EQ (sink.buffers, 2U);

  structure = gst_caps_get_structure (sink.taken, 0);
  EXPECT_STREQ (gst_structure_get_name (structure), "other/tensor");
  EXPECT_STREQ (gst_structure_get_string (structure, "type"), "float32");
  EXPECT_STREQ (gst_structure_get_string (structure, "dimension"), "2:4:4");

  gst_harness_teardown (h);
  _demux_any_sink_free (sinkpad, &sink);
}

/**
 * @brief A pad created as other/tensors stays other/tensors, whatever its peer takes.
 * @details The pad is linked after it was described, as an application
 *          linking by name does. Building its caps from the config again would
 *          ask the peer, which takes other/tensor, and flip the media type of
 *          a pad that has been announcing other/tensors.
 */
TEST (testTensorDemux, renegotiateKeepsMediaTypeTensors)
{
  GstHarness *h = gst_harness_new_with_padnames ("tensor_demux", "sink", NULL);
  splitAnySink sink = { NULL, NULL, 0 };
  GstPad *sinkpad = _demux_any_sink_new (&sink, "other/tensor; other/tensors");
  GstStructure *structure;
  GstPad *srcpad;
  gsize size;

  ASSERT_TRUE (h != NULL);
  g_object_set (h->element, "tensorpick", "0", NULL);

  size = _demux_set_src_caps (h, "1:4:4,2:4:4", "uint8,uint8", 0, 1);
  EXPECT_EQ (_demux_push (h, size), GST_FLOW_NOT_LINKED);

  srcpad = gst_element_get_static_pad (h->element, "src_0");
  ASSERT_TRUE (srcpad != NULL);
  EXPECT_EQ (gst_pad_link (srcpad, sinkpad), GST_PAD_LINK_OK);
  gst_object_unref (srcpad);

  size = _demux_set_src_caps (h, "2:4:4,2:4:4", "float32,uint8", 0, 1);
  EXPECT_EQ (_demux_push (h, size), GST_FLOW_OK);
  EXPECT_EQ (sink.buffers, 1U);

  ASSERT_TRUE (sink.taken != NULL);
  structure = gst_caps_get_structure (sink.taken, 0);
  EXPECT_STREQ (gst_structure_get_name (structure), "other/tensors");
  EXPECT_STREQ (gst_structure_get_string (structure, "types"), "float32");
  EXPECT_STREQ (gst_structure_get_string (structure, "dimensions"), "2:4:4");

  gst_harness_teardown (h);
  _demux_any_sink_free (sinkpad, &sink);
}

/**
 * @brief A static pad linked to a peer that prefers flexible tensors stays static.
 * @details The pad was described without a peer, and pushes tensors without
 *          the header a flexible stream carries.
 */
TEST (testTensorDemux, renegotiateKeepsStaticPad)
{
  GstHarness *h = gst_harness_new_with_padnames ("tensor_demux", "sink", NULL);
  splitAnySink sink = { NULL, NULL, 0 };
  GstPad *sinkpad = _demux_any_sink_new (
      &sink, "other/tensors,format=(string)flexible; other/tensors");
  GstStructure *structure;
  GstPad *srcpad;
  gsize size;

  ASSERT_TRUE (h != NULL);
  g_object_set (h->element, "tensorpick", "0", NULL);

  size = _demux_set_src_caps (h, "1:4:4,2:4:4", "uint8,uint8", 0, 1);
  EXPECT_EQ (_demux_push (h, size), GST_FLOW_NOT_LINKED);

  srcpad = gst_element_get_static_pad (h->element, "src_0");
  ASSERT_TRUE (srcpad != NULL);
  EXPECT_EQ (gst_pad_link (srcpad, sinkpad), GST_PAD_LINK_OK);
  gst_object_unref (srcpad);

  size = _demux_set_src_caps (h, "1:4:4,2:4:4", "float32,uint8", 0, 1);
  EXPECT_EQ (_demux_push (h, size), GST_FLOW_OK);
  EXPECT_EQ (sink.buffers, 1U);

  ASSERT_TRUE (sink.taken != NULL);
  structure = gst_caps_get_structure (sink.taken, 0);
  EXPECT_STREQ (gst_structure_get_string (structure, "format"), "static");
  EXPECT_STREQ (gst_structure_get_string (structure, "types"), "float32");

  gst_harness_teardown (h);
  _demux_any_sink_free (sinkpad, &sink);
}

/**
 * @brief A pad that could not be described gets its caps from a renegotiated input.
 * @details A tensorpick naming a tensor the input does not have leaves src_0
 *          without caps, and the buffer is refused. Once the input has the
 *          tensor, the pad is described by it.
 */
TEST (testTensorDemux, renegotiateDescribesPadWithoutCaps)
{
  demuxPadOutput out[DEMUX_TEST_MAX_PADS] = {};
  GstHarness *h = gst_harness_new_with_padnames ("tensor_demux", "sink", NULL);
  GstPad *srcpad;
  GstCaps *caps;
  gsize size;

  ASSERT_TRUE (h != NULL);
  g_signal_connect (h->element, "pad-added", G_CALLBACK (_demux_pad_added), out);
  g_object_set (h->element, "tensorpick", "1", NULL);

  size = _demux_set_src_caps (h, "3:4:4", "uint8", 0, 1);
  EXPECT_EQ (_demux_push (h, size), GST_FLOW_ERROR);
  srcpad = gst_element_get_static_pad (h->element, "src_0");
  ASSERT_TRUE (srcpad != NULL);
  caps = gst_pad_get_current_caps (srcpad);
  EXPECT_TRUE (caps == NULL);
  if (caps)
    gst_caps_unref (caps);
  gst_object_unref (srcpad);

  size = _demux_set_src_caps (h, "1:4:4,2:4:4", "uint8,uint8", 0, 1);
  EXPECT_EQ (_demux_push (h, size), GST_FLOW_OK);

  EXPECT_EQ (out[0].buffers, 1U);
  EXPECT_STREQ (out[0].media, "other/tensors");
  EXPECT_STREQ (out[0].dimensions, "2:4:4");
  EXPECT_EQ (out[0].caps_size, 32U);
  EXPECT_EQ (out[0].buffer_size, 32U);
  EXPECT_EQ (out[0].first_byte, 16U);

  _demux_outputs_clear (out);
  gst_harness_teardown (h);
}

/**
 * @brief A pad made flexible by its peer stays flexible across a renegotiation.
 * @details A peer that takes flexible tensors only gets a flexible pad for a
 *          static input, and that is not to turn static under it.
 */
TEST (testTensorDemux, renegotiateKeepsFlexiblePad)
{
  GstHarness *h = gst_harness_new_with_padnames ("tensor_demux", "sink", NULL);
  splitAnySink sink = { NULL, NULL, 0 };
  GstPad *sinkpad = _demux_any_sink_new (&sink, "other/tensors,format=(string)flexible");
  GstStructure *structure;
  gint rate_n = -1, rate_d = -1;
  gsize size;

  ASSERT_TRUE (h != NULL);
  g_signal_connect (h->element, "pad-added", G_CALLBACK (_split_link_first_pad), sinkpad);
  g_object_set (h->element, "tensorpick", "0", NULL);

  size = _demux_set_src_caps (h, "1:4:4,2:4:4", "uint8,uint8", 0, 1);
  EXPECT_EQ (_demux_push (h, size), GST_FLOW_OK);
  ASSERT_TRUE (sink.taken != NULL);
  structure = gst_caps_get_structure (sink.taken, 0);
  EXPECT_STREQ (gst_structure_get_string (structure, "format"), "flexible");

  size = _demux_set_src_caps (h, "1:4:4,2:4:4", "float32,uint8", 30, 1);
  EXPECT_EQ (_demux_push (h, size), GST_FLOW_OK);
  EXPECT_EQ (sink.buffers, 2U);

  structure = gst_caps_get_structure (sink.taken, 0);
  EXPECT_STREQ (gst_structure_get_string (structure, "format"), "flexible");
  EXPECT_FALSE (gst_structure_has_field (structure, "types"));
  EXPECT_TRUE (gst_structure_get_fraction (structure, "framerate", &rate_n, &rate_d));
  EXPECT_EQ (rate_n, 30);
  EXPECT_EQ (rate_d, 1);

  gst_harness_teardown (h);
  _demux_any_sink_free (sinkpad, &sink);
}

/**
 * @brief A renegotiated pad writes its dimension the way its peer does.
 * @details A peer may spell out the trailing 1s of a dimension, and compares
 *          the caps it is offered as strings.
 */
TEST (testTensorDemux, renegotiateFollowsPeerDimensionNotation)
{
  GstHarness *h = gst_harness_new_with_padnames ("tensor_demux", "sink", NULL);
  splitAnySink sink = { NULL, NULL, 0 };
  GstPad *sinkpad = _demux_any_sink_new (&sink,
      "other/tensors,format=static,num_tensors=1,dimensions=(string)1:4:4:1");
  gsize size;

  ASSERT_TRUE (h != NULL);
  g_signal_connect (h->element, "pad-added", G_CALLBACK (_split_link_first_pad), sinkpad);
  g_object_set (h->element, "tensorpick", "0", NULL);

  size = _demux_set_src_caps (h, "1:4:4,2:4:4", "uint8,uint8", 0, 1);
  EXPECT_EQ (_demux_push (h, size), GST_FLOW_OK);
  ASSERT_TRUE (sink.taken != NULL);
  EXPECT_STREQ (gst_structure_get_string (gst_caps_get_structure (sink.taken, 0), "dimensions"),
      "1:4:4:1");

  size = _demux_set_src_caps (h, "1:4:4,2:4:4", "float32,uint8", 0, 1);
  EXPECT_EQ (_demux_push (h, size), GST_FLOW_OK);
  EXPECT_EQ (sink.buffers, 2U);
  EXPECT_STREQ (gst_structure_get_string (gst_caps_get_structure (sink.taken, 0), "dimensions"),
      "1:4:4:1");
  EXPECT_STREQ (gst_structure_get_string (gst_caps_get_structure (sink.taken, 0), "types"),
      "float32");

  gst_harness_teardown (h);
  _demux_any_sink_free (sinkpad, &sink);
}

/**
 * @brief Get a harness on "queue ! capsfilter" for a tensor_demux source pad to link to.
 * @details The harness pushes nothing: its own source pad is unlinked, so the
 *          source pad of tensor_demux gets the queue for its peer, which
 *          answers the caps and accept-caps queries by asking the capsfilter.
 * @param dimensions the dimension the capsfilter takes, in its own notation
 */
static GstHarness *
_demux_queue_harness_new (const gchar *dimensions)
{
  g_autofree gchar *desc = g_strdup_printf (
      "queue ! capsfilter caps=\"other/tensors,format=static,num_tensors=1,dimensions=(string)%s,types=uint8\"",
      dimensions);
  GstHarness *h = gst_harness_new_parse (desc);

  if (h) {
    gst_pad_unlink (h->srcpad, GST_PAD_PEER (h->srcpad));
    gst_harness_play (h);
  }

  return h;
}

/**
 * @brief Check the dimension and the framerate a pad announces.
 */
static void
_demux_expect_pad_caps (GstPad *pad, const gchar *dimensions, gint rate_n)
{
  GstCaps *caps = gst_pad_get_current_caps (pad);
  GstStructure *structure;
  gint n = -1, d = -1;

  ASSERT_TRUE (caps != NULL);
  structure = gst_caps_get_structure (caps, 0);
  EXPECT_STREQ (gst_structure_get_string (structure, "dimensions"), dimensions);
  EXPECT_TRUE (gst_structure_get_fraction (structure, "framerate", &n, &d));
  EXPECT_EQ (n, rate_n);
  EXPECT_EQ (d, 1);
  gst_caps_unref (caps);
}

/**
 * @brief Renegotiate the framerate of a tensor_demux pad linked to "queue ! capsfilter".
 * @details The queue proxies the caps and accept-caps queries of the pad to
 *          the capsfilter, which compares the dimension as a string.
 * @param dimensions the dimension the capsfilter takes, in its own notation
 */
static void
_demux_renegotiate_through_queue (const gchar *dimensions)
{
  GstHarness *h = gst_harness_new_with_padnames ("tensor_demux", "sink", NULL);
  GstHarness *peer = _demux_queue_harness_new (dimensions);
  GstPad *queuepad, *srcpad;
  GstBuffer *buf;
  gsize size;

  ASSERT_TRUE (h != NULL);
  ASSERT_TRUE (peer != NULL);
  queuepad = gst_element_get_static_pad (peer->element, "sink");
  g_signal_connect (h->element, "pad-added", G_CALLBACK (_split_link_first_pad), queuepad);
  g_object_set (h->element, "tensorpick", "0", NULL);

  size = _demux_set_src_caps (h, "1:4:4,2:4:4", "uint8,uint8", 0, 1);
  EXPECT_EQ (_demux_push (h, size), GST_FLOW_OK);
  buf = gst_harness_pull (peer);
  EXPECT_TRUE (buf != NULL);
  if (buf)
    gst_buffer_unref (buf);
  _demux_expect_pad_caps (peer->sinkpad, dimensions, 0);

  size = _demux_set_src_caps (h, "1:4:4,2:4:4", "uint8,uint8", 30, 1);
  EXPECT_EQ (_demux_push (h, size), GST_FLOW_OK);
  buf = gst_harness_pull (peer);
  EXPECT_TRUE (buf != NULL);
  if (buf) {
    EXPECT_EQ (gst_buffer_get_size (buf), 16U);
    gst_buffer_unref (buf);
  }
  _demux_expect_pad_caps (peer->sinkpad, dimensions, 30);

  srcpad = gst_element_get_static_pad (h->element, "src_0");
  EXPECT_TRUE (srcpad != NULL);
  if (srcpad) {
    _demux_expect_pad_caps (srcpad, dimensions, 30);
    gst_object_unref (srcpad);
  }

  gst_harness_teardown (h);
  gst_object_unref (queuepad);
  gst_harness_teardown (peer);
}

/**
 * @brief A renegotiation reaches a pad whose peer is a queue.
 */
TEST (testTensorDemux, renegotiateThroughQueue)
{
  _demux_renegotiate_through_queue ("1:4:4");
}

/**
 * @brief A pad renegotiated through a queue writes its dimension the way the element behind does.
 * @details The queue answers the caps query of the pad with the caps of the
 *          capsfilter, which spells out the trailing 1 and refuses "1:4:4".
 */
TEST (testTensorDemux, renegotiateThroughQueueFollowsNotation)
{
  _demux_renegotiate_through_queue ("1:4:4:1");
}

/**
 * @brief A renegotiation the element behind a queue refuses fails the stream.
 * @details The queue would take the caps event and leave the capsfilter to
 *          refuse it in the queue thread, while tensor_demux kept pushing
 *          buffers the caps no longer describe. The accept-caps query goes
 *          through the queue to the capsfilter instead, so the caps event is
 *          refused and src_0 keeps the caps it had.
 */
TEST (testTensorDemux, renegotiateThroughQueueRefused_n)
{
  GstHarness *h = gst_harness_new_with_padnames ("tensor_demux", "sink", NULL);
  GstHarness *peer = _demux_queue_harness_new ("1:4:4:1");
  GstPad *queuepad, *srcpad;
  GstMessage *msg;
  GstBuffer *buf;
  GstCaps *caps;
  GstBus *bus;
  gsize size;

  ASSERT_TRUE (h != NULL);
  ASSERT_TRUE (peer != NULL);
  queuepad = gst_element_get_static_pad (peer->element, "sink");
  bus = _split_harness_bus (h);
  g_signal_connect (h->element, "pad-added", G_CALLBACK (_split_link_first_pad), queuepad);
  g_object_set (h->element, "tensorpick", "0", NULL);

  size = _demux_set_src_caps (h, "1:4:4,2:4:4", "uint8,uint8", 0, 1);
  EXPECT_EQ (_demux_push (h, size), GST_FLOW_OK);
  buf = gst_harness_pull (peer);
  EXPECT_TRUE (buf != NULL);
  if (buf)
    gst_buffer_unref (buf);

  caps = _demux_stream_caps ("2:4:4,2:4:4", "uint8,uint8", 30, 1, &size);
  gst_harness_push_event (h, gst_event_new_caps (caps));
  gst_caps_unref (caps);

  msg = gst_bus_pop_filtered (bus, GST_MESSAGE_ERROR);
  EXPECT_TRUE (msg != NULL);
  if (msg) {
    GError *err = NULL;

    gst_message_parse_error (msg, &err, NULL);
    EXPECT_EQ (err->domain, GST_CORE_ERROR);
    EXPECT_EQ (err->code, (gint) GST_CORE_ERROR_NEGOTIATION);
    g_clear_error (&err);
    gst_message_unref (msg);
  }

  EXPECT_EQ (_demux_push (h, size), GST_FLOW_NOT_NEGOTIATED);

  srcpad = gst_element_get_static_pad (h->element, "src_0");
  EXPECT_TRUE (srcpad != NULL);
  if (srcpad) {
    _demux_expect_pad_caps (srcpad, "1:4:4:1", 0);
    gst_object_unref (srcpad);
  }
  _demux_expect_pad_caps (peer->sinkpad, "1:4:4:1", 0);
  EXPECT_EQ (gst_harness_buffers_received (peer), 1U);

  _split_harness_bus_clear (h, bus);
  gst_harness_teardown (h);
  gst_object_unref (queuepad);
  gst_harness_teardown (peer);
}

/**
 * @brief A renegotiation a source pad cannot pass on fails the stream.
 * @details Pushing buffers of the new type on a pad still announcing the old
 *          one would hand downstream tensors it reads by the wrong type. The
 *          caps event is refused instead, which leaves it pending on the sink
 *          pad, so the buffer behind it never reaches the peer either.
 */
TEST (testTensorDemux, renegotiateRefusedDownstream_n)
{
  GstHarness *h = gst_harness_new_with_padnames ("tensor_demux", "sink", NULL);
  splitPinnedSink sink = { NULL, 0, 0 };
  GstPad *sinkpad = gst_pad_new ("sink", GST_PAD_SINK);
  GstMessage *msg;
  GstCaps *caps;
  GstBus *bus;
  gsize size;

  ASSERT_TRUE (h != NULL);
  gst_pad_set_event_function (sinkpad, _split_pinned_sink_event);
  gst_pad_set_query_function (sinkpad, _split_pinned_sink_query);
  gst_pad_set_chain_function (sinkpad, _split_pinned_sink_chain);
  gst_pad_set_element_private (sinkpad, &sink);
  gst_pad_set_active (sinkpad, TRUE);

  bus = _split_harness_bus (h);
  g_signal_connect (h->element, "pad-added", G_CALLBACK (_split_link_first_pad), sinkpad);
  g_object_set (h->element, "tensorpick", "0", NULL);

  size = _demux_set_src_caps (h, "1:4:4,2:4:4", "uint8,uint8", 0, 1);
  EXPECT_EQ (_demux_push (h, size), GST_FLOW_OK);
  EXPECT_EQ (sink.buffers, 1U);
  EXPECT_TRUE (sink.accepted != NULL);

  caps = _demux_stream_caps ("2:4:4,2:4:4", "uint8,uint8", 0, 1, &size);
  gst_harness_push_event (h, gst_event_new_caps (caps));
  gst_caps_unref (caps);
  EXPECT_GT (sink.refused, 0U);

  msg = gst_bus_pop_filtered (bus, GST_MESSAGE_ERROR);
  EXPECT_TRUE (msg != NULL);
  if (msg) {
    GError *err = NULL;

    gst_message_parse_error (msg, &err, NULL);
    EXPECT_EQ (err->domain, GST_CORE_ERROR);
    EXPECT_EQ (err->code, (gint) GST_CORE_ERROR_NEGOTIATION);
    g_clear_error (&err);
    gst_message_unref (msg);
  }

  EXPECT_EQ (_demux_push (h, size), GST_FLOW_NOT_NEGOTIATED);
  EXPECT_EQ (sink.buffers, 1U);

  _split_harness_bus_clear (h, bus);
  gst_harness_teardown (h);
  gst_pad_set_active (sinkpad, FALSE);
  gst_object_unref (sinkpad);
  if (sink.accepted)
    gst_caps_unref (sink.accepted);
}

/**
 * @brief A renegotiation one peer refuses leaves every source pad as it was.
 * @details src_0 goes to a peer that would take the new type and src_1 to one
 *          pinned to the old type. Every peer is asked before any pad changes,
 *          so src_0 does not move ahead of src_1 into a type no buffer will
 *          ever be pushed in.
 */
TEST (testTensorDemux, renegotiateRefusedLeavesEveryPad_n)
{
  GstHarness *h = gst_harness_new_with_padnames ("tensor_demux", "sink", NULL);
  splitAnySink open = { NULL, NULL, 0 };
  splitPinnedSink pinned = { NULL, 0, 0 };
  GstPad *sinkpads[] = { _demux_any_sink_new (&open, "other/tensors"),
    gst_pad_new ("pinned", GST_PAD_SINK), NULL };
  GstPad *srcpad;
  GstMessage *msg;
  GstCaps *caps;
  GstBus *bus;
  gsize size;

  ASSERT_TRUE (h != NULL);
  gst_pad_set_event_function (sinkpads[1], _split_pinned_sink_event);
  gst_pad_set_query_function (sinkpads[1], _split_pinned_sink_query);
  gst_pad_set_chain_function (sinkpads[1], _split_pinned_sink_chain);
  gst_pad_set_element_private (sinkpads[1], &pinned);
  gst_pad_set_active (sinkpads[1], TRUE);

  bus = _split_harness_bus (h);
  g_signal_connect (h->element, "pad-added", G_CALLBACK (_split_link_pad_by_index), sinkpads);

  size = _demux_set_src_caps (h, "1:4:4,2:4:4", "uint8,uint8", 0, 1);
  EXPECT_EQ (_demux_push (h, size), GST_FLOW_OK);
  EXPECT_EQ (open.buffers, 1U);
  EXPECT_EQ (pinned.buffers, 1U);

  caps = _demux_stream_caps ("1:4:4,2:4:4", "float32,float32", 0, 1, &size);
  gst_harness_push_event (h, gst_event_new_caps (caps));
  gst_caps_unref (caps);
  EXPECT_GT (pinned.refused, 0U);

  msg = gst_bus_pop_filtered (bus, GST_MESSAGE_ERROR);
  EXPECT_TRUE (msg != NULL);
  if (msg)
    gst_message_unref (msg);

  srcpad = gst_element_get_static_pad (h->element, "src_0");
  EXPECT_TRUE (srcpad != NULL);
  if (srcpad) {
    caps = gst_pad_get_current_caps (srcpad);
    EXPECT_TRUE (caps != NULL);
    if (caps) {
      EXPECT_STREQ (gst_structure_get_string (gst_caps_get_structure (caps, 0), "types"), "uint8");
      gst_caps_unref (caps);
    }
    gst_object_unref (srcpad);
  }
  EXPECT_TRUE (open.taken != NULL);
  if (open.taken) {
    EXPECT_STREQ (
        gst_structure_get_string (gst_caps_get_structure (open.taken, 0), "types"), "uint8");
  }

  EXPECT_EQ (_demux_push (h, size), GST_FLOW_NOT_NEGOTIATED);
  EXPECT_EQ (open.buffers, 1U);
  EXPECT_EQ (pinned.buffers, 1U);

  _split_harness_bus_clear (h, bus);
  gst_harness_teardown (h);
  gst_pad_set_active (sinkpads[1], FALSE);
  gst_object_unref (sinkpads[1]);
  _demux_any_sink_free (sinkpads[0], &open);
  if (pinned.accepted)
    gst_caps_unref (pinned.accepted);
}

/**
 * @brief Run a pipeline until it ends.
 * @return the type of the message it ended with, GST_MESSAGE_UNKNOWN on time-out
 */
static GstMessageType
_split_run_pipeline (const gchar *description)
{
  GstElement *pipeline = gst_parse_launch (description, NULL);
  GstMessageType type = GST_MESSAGE_UNKNOWN;
  GstMessage *msg;
  GstBus *bus;

  if (pipeline == NULL)
    return type;

  setPipelineStateSync (pipeline, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT);

  bus = gst_element_get_bus (pipeline);
  msg = gst_bus_timed_pop_filtered (bus, (GstClockTime) TEST_TIMEOUT_LIMIT * GST_USECOND,
      (GstMessageType) (GST_MESSAGE_EOS | GST_MESSAGE_ERROR));
  if (msg) {
    type = GST_MESSAGE_TYPE (msg);
    gst_message_unref (msg);
  }

  setPipelineStateSync (pipeline, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT);
  gst_object_unref (bus);
  gst_object_unref (pipeline);
  return type;
}

/**
 * @brief A downstream element expecting the picked segment's shape gets it.
 */
TEST (testTensorSplit, tensorpickNegotiatesPickedSegment)
{
  const gchar *desc
      = "videotestsrc num-buffers=2 ! "
        "video/x-raw,format=RGB,width=4,height=4,framerate=30/1 ! "
        "tensor_converter ! tensor_split tensorseg=1:4:4,2:4:4 tensorpick=1 ! "
        "other/tensors,num_tensors=1,dimensions=2:4:4,types=uint8 ! fakesink";

  EXPECT_EQ (_split_run_pipeline (desc), GST_MESSAGE_EOS);
}

/**
 * @brief A downstream element expecting the first segment's shape is refused.
 * @details The pad carries 32-byte buffers, so a 16-byte shape must not link.
 */
TEST (testTensorSplit, tensorpickRefusesFirstSegment_n)
{
  const gchar *desc
      = "videotestsrc num-buffers=2 ! "
        "video/x-raw,format=RGB,width=4,height=4,framerate=30/1 ! "
        "tensor_converter ! tensor_split tensorseg=1:4:4,2:4:4 tensorpick=1 ! "
        "other/tensors,num_tensors=1,dimensions=1:4:4,types=uint8 ! fakesink";

  EXPECT_EQ (_split_run_pipeline (desc), GST_MESSAGE_ERROR);
}

/**
 * @brief A picked pad links to a peer asking for other/tensor in rank-3 notation.
 * @details gst-launch links the pad from "pad-added", so the pad is described
 *          with the peer there and announces other/tensor, which a pad
 *          described before it was added could not.
 */
TEST (testTensorSplit, tensorpickNegotiatesSingleTensorCaps)
{
  const gchar *desc = "videotestsrc num-buffers=2 ! "
                      "video/x-raw,format=RGB,width=4,height=4,framerate=30/1 ! "
                      "tensor_converter ! tensor_split tensorseg=1:4:4,2:4:4 tensorpick=1 ! "
                      "other/tensor,dimension=2:4:4,type=uint8 ! fakesink";

  EXPECT_EQ (_split_run_pipeline (desc), GST_MESSAGE_EOS);
}

/**
 * @brief A peer asking for other/tensor with the first segment's shape is refused.
 */
TEST (testTensorSplit, tensorpickRefusesSingleTensorFirstSegment_n)
{
  const gchar *desc = "videotestsrc num-buffers=2 ! "
                      "video/x-raw,format=RGB,width=4,height=4,framerate=30/1 ! "
                      "tensor_converter ! tensor_split tensorseg=1:4:4,2:4:4 tensorpick=1 ! "
                      "other/tensor,dimension=1:4:4,type=uint8 ! fakesink";

  EXPECT_EQ (_split_run_pipeline (desc), GST_MESSAGE_ERROR);
}

/**
 * @brief A picked pad announces other/tensor in the rank-4 notation its peer asks for.
 * @details The caps fields are strings, so a pad announcing 2:4:4 would not
 *          link to a peer asking for 2:4:4:1.
 */
TEST (testTensorSplit, tensorpickNegotiatesSingleTensorRank4)
{
  const gchar *desc = "videotestsrc num-buffers=2 ! "
                      "video/x-raw,format=RGB,width=4,height=4,framerate=30/1 ! "
                      "tensor_converter ! tensor_split tensorseg=1:4:4,2:4:4 tensorpick=1 ! "
                      "other/tensor,dimension=2:4:4:1,type=uint8 ! fakesink";

  EXPECT_EQ (_split_run_pipeline (desc), GST_MESSAGE_EOS);
}

/**
 * @brief A picked pad announces other/tensors in the rank-4 notation its peer asks for.
 */
TEST (testTensorSplit, tensorpickNegotiatesTensorsRank4)
{
  const gchar *desc
      = "videotestsrc num-buffers=2 ! "
        "video/x-raw,format=RGB,width=4,height=4,framerate=30/1 ! "
        "tensor_converter ! tensor_split tensorseg=1:4:4,2:4:4 tensorpick=1 ! "
        "other/tensors,num_tensors=1,dimensions=2:4:4:1,types=uint8 ! fakesink";

  EXPECT_EQ (_split_run_pipeline (desc), GST_MESSAGE_EOS);
}

/**
 * @brief A peer listing flexible tensors first still gets static other/tensors.
 * @details The source pad template has no flexible tensors, so the caps built
 *          for such a peer are not usable and the pad falls back to the static
 *          caps it announces with no peer. Building them logs no critical.
 */
TEST (testTensorSplit, tensorpickPeerPrefersFlexible)
{
  const gchar *desc
      = "videotestsrc num-buffers=2 ! "
        "video/x-raw,format=RGB,width=4,height=4,framerate=30/1 ! "
        "tensor_converter ! tensor_split tensorseg=1:4:4,2:4:4 tensorpick=1 ! "
        "other/tensors,format=flexible; other/tensors,format=static,num_tensors=1 ! "
        "fakesink";
  guint handler_id;
  GLogLevelFlags fatal_mask;

  tensor_crop_logged_critical = FALSE;
  handler_id = g_log_set_handler ("GStreamer",
      (GLogLevelFlags) (G_LOG_LEVEL_CRITICAL | G_LOG_FLAG_FATAL | G_LOG_FLAG_RECURSION),
      _crop_record_critical, NULL);

  /* the assertion below says nothing unless the handler is live */
  fatal_mask = g_log_set_always_fatal ((GLogLevelFlags) G_LOG_FATAL_MASK);
  g_log ("GStreamer", G_LOG_LEVEL_CRITICAL, "tensor_split test probe");
  g_log_set_always_fatal (fatal_mask);
  EXPECT_TRUE (tensor_crop_logged_critical);
  tensor_crop_logged_critical = FALSE;

  EXPECT_EQ (_split_run_pipeline (desc), GST_MESSAGE_EOS);
  g_log_remove_handler ("GStreamer", handler_id);
  EXPECT_FALSE (tensor_crop_logged_critical);
}

/**
 * @brief A peer taking only flexible tensors cannot be linked.
 */
TEST (testTensorSplit, tensorpickPeerFlexibleOnly_n)
{
  const gchar *desc = "videotestsrc num-buffers=2 ! "
                      "video/x-raw,format=RGB,width=4,height=4,framerate=30/1 ! "
                      "tensor_converter ! tensor_split tensorseg=1:4:4,2:4:4 tensorpick=1 ! "
                      "other/tensors,format=flexible ! fakesink";

  EXPECT_EQ (_split_run_pipeline (desc), GST_MESSAGE_ERROR);
}

/**
 * @brief A tensor element taking both media types consumes a picked pad as other/tensor.
 */
TEST (testTensorSplit, tensorpickFeedsTensorTransform)
{
  const gchar *desc = "videotestsrc num-buffers=2 ! "
                      "video/x-raw,format=RGB,width=4,height=4,framerate=30/1 ! "
                      "tensor_converter ! tensor_split tensorseg=1:4:4,2:4:4 tensorpick=1 ! "
                      "tensor_transform mode=typecast option=float32 ! "
                      "other/tensor,dimension=2:4:4,type=float32 ! fakesink";

  EXPECT_EQ (_split_run_pipeline (desc), GST_MESSAGE_EOS);
}

/**
 * @brief A tensor element after a picked pad does not take the first segment's shape.
 */
TEST (testTensorSplit, tensorpickFeedsTensorTransformFirstSegment_n)
{
  const gchar *desc = "videotestsrc num-buffers=2 ! "
                      "video/x-raw,format=RGB,width=4,height=4,framerate=30/1 ! "
                      "tensor_converter ! tensor_split tensorseg=1:4:4,2:4:4 tensorpick=1 ! "
                      "tensor_transform mode=typecast option=float32 ! "
                      "other/tensor,dimension=1:4:4,type=float32 ! fakesink";

  EXPECT_EQ (_split_run_pipeline (desc), GST_MESSAGE_ERROR);
}

/* set by _record_critical() when a critical is logged */
static gboolean tensor_split_logged_critical;

/**
 * @brief Log handler that records whether a critical was issued.
 */
static void
_record_critical (const gchar *domain, GLogLevelFlags level,
    const gchar *message, gpointer user_data)
{
  UNUSED (domain);
  UNUSED (message);
  UNUSED (user_data);

  if (level & G_LOG_LEVEL_CRITICAL)
    tensor_split_logged_critical = TRUE;
}

/**
 * @brief Releasing a tensor_split that never got a tensorseg says nothing.
 * @details finalize releases the rule array, which is unset here; releasing an
 *          unset one the wrong way logs a critical rather than doing nothing.
 *          Critical messages are recorded in every domain the finalize path
 *          can log to: GLib, GLib-GObject, GStreamer, and the default domain
 *          that ml_loge() uses on Linux builds.
 */
TEST (testTensorSplit, finalizeWithoutTensorseg)
{
  /**
   * Domains the finalize path can log to. GLib: g_array_unref();
   * GLib-GObject: the parent finalize; GStreamer: pad removal;
   * NULL (default domain): ml_loge() on Linux builds.
   */
  const gchar *domains[] = { "GLib", "GLib-GObject", "GStreamer", NULL };
  const GLogLevelFlags levels
      = (GLogLevelFlags) (G_LOG_LEVEL_CRITICAL | G_LOG_FLAG_FATAL | G_LOG_FLAG_RECURSION);
  GstElement *split = gst_element_factory_make ("tensor_split", NULL);
  guint handlers[G_N_ELEMENTS (domains)];
  gboolean recorded[G_N_ELEMENTS (domains)];
  GLogLevelFlags fatal_mask;
  guint i;

  ASSERT_TRUE (split != NULL);
  gst_object_ref_sink (split);

  for (i = 0; i < G_N_ELEMENTS (domains); i++)
    handlers[i] = g_log_set_handler (domains[i], levels, _record_critical, NULL);

  /* Only the intentional probes may bypass fatal handling of critical messages. */
  fatal_mask = g_log_set_always_fatal ((GLogLevelFlags) G_LOG_FATAL_MASK);
  for (i = 0; i < G_N_ELEMENTS (domains); i++) {
    tensor_split_logged_critical = FALSE;
    g_log (domains[i], G_LOG_LEVEL_CRITICAL, "tensor_split test: handler self-check");
    recorded[i] = tensor_split_logged_critical;
  }
  g_log_set_always_fatal (fatal_mask);
  for (i = 0; i < G_N_ELEMENTS (domains); i++)
    EXPECT_TRUE (recorded[i]) << "no live handler for the "
                              << (domains[i] ? domains[i] : "default") << " domain";

  tensor_split_logged_critical = FALSE;
  gst_object_unref (split);
  for (i = 0; i < G_N_ELEMENTS (domains); i++)
    g_log_remove_handler (domains[i], handlers[i]);

  EXPECT_FALSE (tensor_split_logged_critical);
}

/**
 * @brief What went out of a tensor_split across its source pads.
 */
typedef struct {
  guint buffers; /**< buffers pushed on any source pad */
  gsize bytes; /**< bytes pushed on any source pad */
  guint mismatched; /**< buffers of another size than the caps of their pad say */
} splitRestartOutput;

/**
 * @brief Buffer probe counting what a tensor_split source pad pushes.
 * @details The buffer is dropped, which the pad reports as a successful push,
 *          so the element goes on to the next segment as if it were linked.
 */
static GstPadProbeReturn
_split_restart_count (GstPad *pad, GstPadProbeInfo *info, gpointer user_data)
{
  splitRestartOutput *out = (splitRestartOutput *) user_data;
  gsize size = gst_buffer_get_size (GST_PAD_PROBE_INFO_BUFFER (info));
  GstCaps *caps = gst_pad_get_current_caps (pad);
  GstTensorsConfig config;

  gst_tensors_config_init (&config);
  if (caps == NULL || !gst_tensors_config_from_caps (&config, caps, TRUE)
      || gst_tensors_info_get_size (&config.info, 0) != size)
    out->mismatched++;
  gst_tensors_config_free (&config);
  if (caps)
    gst_caps_unref (caps);

  out->buffers++;
  out->bytes += size;
  return GST_PAD_PROBE_DROP;
}

/**
 * @brief Handler of "pad-added", which puts the counting probe on the new pad.
 */
static void
_split_restart_pad_added (GstElement *element, GstPad *pad, gpointer user_data)
{
  UNUSED (element);

  gst_pad_add_probe (pad, GST_PAD_PROBE_TYPE_BUFFER, _split_restart_count, user_data, NULL);
}

/**
 * @brief Start a stream of uint8 tensors of the given shape into a tensor_split harness.
 * @details The sink pad forgets its sticky events when it is deactivated, so
 *          a restarted element needs the stream to start over.
 * @return bytes of one tensor of the stream
 */
static gsize
_split_restart_start_stream (GstHarness *h, const gchar *dimension)
{
  GstTensorsConfig config;
  gsize size;

  gst_tensors_config_init (&config);
  config.info.num_tensors = 1;
  config.info.info[0].type = _NNS_UINT8;
  gst_tensor_parse_dimension (dimension, config.info.info[0].dimension);
  config.rate_n = 0;
  config.rate_d = 1;

  gst_harness_push_event (h, gst_event_new_stream_start ("split-restart"));
  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));
  size = gst_tensors_info_get_size (&config.info, 0);
  gst_tensors_config_free (&config);

  return size;
}

/**
 * @brief Take the element down to READY and back, as a stopped and restarted pipeline does.
 */
static void
_split_restart_cycle (GstHarness *h)
{
  EXPECT_EQ (gst_element_set_state (h->element, GST_STATE_READY), GST_STATE_CHANGE_SUCCESS);
  EXPECT_EQ (gst_element_set_state (h->element, GST_STATE_PLAYING), GST_STATE_CHANGE_SUCCESS);
}

/**
 * @brief A tensor_split taken to READY and back splits by the tensorseg it had.
 * @details Going down to READY removes the source pads, and a restart has to
 *          create them again, under the same names, from the rule that is
 *          still set.
 */
TEST (testTensorSplit, restartKeepsTensorseg)
{
  GstHarness *h = gst_harness_new_with_padnames ("tensor_split", "sink", NULL);
  splitRestartOutput out = { 0, 0, 0 };
  GstPad *pad;
  gsize size;

  ASSERT_TRUE (h != NULL);
  g_signal_connect (h->element, "pad-added", G_CALLBACK (_split_restart_pad_added), &out);
  g_object_set (h->element, "tensorseg", "1:4:4,2:4:4", NULL);

  size = _split_restart_start_stream (h, "3:4:4");
  EXPECT_EQ (gst_harness_push (h, gst_harness_create_buffer (h, size)), GST_FLOW_OK);
  EXPECT_EQ (out.buffers, 2U);
  EXPECT_EQ (out.bytes, 48U);

  _split_restart_cycle (h);
  EXPECT_EQ ((guint) h->element->numsrcpads, 0U);

  size = _split_restart_start_stream (h, "3:4:4");
  EXPECT_EQ (gst_harness_push (h, gst_harness_create_buffer (h, size)), GST_FLOW_OK);
  EXPECT_EQ (out.buffers, 4U);
  EXPECT_EQ (out.bytes, 96U);
  EXPECT_EQ (out.mismatched, 0U);
  EXPECT_EQ ((guint) h->element->numsrcpads, 2U);

  pad = gst_element_get_static_pad (h->element, "src_0");
  EXPECT_TRUE (pad != NULL);
  if (pad)
    gst_object_unref (pad);
  pad = gst_element_get_static_pad (h->element, "src_1");
  EXPECT_TRUE (pad != NULL);
  if (pad)
    gst_object_unref (pad);

  gst_harness_teardown (h);
}

/**
 * @brief A tensorseg set while running but not taken before the stop holds for the next run.
 * @details No buffer came after the set, so the rule was still waiting when
 *          the element went down to READY, where any rule is taken as it is.
 */
TEST (testTensorSplit, restartTakesWaitingTensorseg)
{
  GstHarness *h = gst_harness_new_with_padnames ("tensor_split", "sink", NULL);
  splitRestartOutput out = { 0, 0, 0 };
  gchar *tensorseg = NULL;
  gsize size;

  ASSERT_TRUE (h != NULL);
  g_signal_connect (h->element, "pad-added", G_CALLBACK (_split_restart_pad_added), &out);
  g_object_set (h->element, "tensorseg", "1:4:4,2:4:4", "tensorpick", "0", NULL);

  size = _split_restart_start_stream (h, "3:4:4");
  EXPECT_EQ (gst_harness_push (h, gst_harness_create_buffer (h, size)), GST_FLOW_OK);
  EXPECT_EQ (out.bytes, 16U);

  g_object_set (h->element, "tensorseg", "2:4:4,1:4:4", NULL);
  _split_restart_cycle (h);

  g_object_get (h->element, "tensorseg", &tensorseg, NULL);
  EXPECT_TRUE (g_str_has_prefix (tensorseg, "2:4:4:"));
  g_free (tensorseg);

  size = _split_restart_start_stream (h, "3:4:4");
  EXPECT_EQ (gst_harness_push (h, gst_harness_create_buffer (h, size)), GST_FLOW_OK);
  EXPECT_EQ (out.buffers, 2U);
  EXPECT_EQ (out.bytes, 48U);
  EXPECT_EQ (out.mismatched, 0U);

  gst_harness_teardown (h);
}

/**
 * @brief Thread setting two tensorseg rules of the same segment count in turn.
 */
static gpointer
_split_resize_toggle (gpointer data)
{
  GstElement *element = GST_ELEMENT (data);
  guint i;

  for (i = 0; i < 200; i++) {
    g_object_set (element, "tensorseg", (i % 2) ? "1:4:4,2:4:4" : "2:4:4,1:4:4", NULL);
    g_thread_yield ();
  }

  return NULL;
}

/**
 * @brief Every buffer agrees with the caps of its pad while tensorseg changes under the stream.
 * @details The rule is set from another thread while buffers are pushed, so
 *          some sets land while a buffer is being cut. Each buffer is cut by
 *          the rule its pads announce, whichever rule that is.
 */
TEST (testTensorSplit, resizeWhilePushing)
{
  GstHarness *h = gst_harness_new_with_padnames ("tensor_split", "sink", NULL);
  splitRestartOutput out = { 0, 0, 0 };
  GThread *thread;
  gsize size;
  guint i;

  ASSERT_TRUE (h != NULL);
  g_signal_connect (h->element, "pad-added", G_CALLBACK (_split_restart_pad_added), &out);
  g_object_set (h->element, "tensorseg", "1:4:4,2:4:4", NULL);
  size = _split_restart_start_stream (h, "3:4:4");
  EXPECT_EQ (gst_harness_push (h, gst_harness_create_buffer (h, size)), GST_FLOW_OK);

  thread = g_thread_new ("split-resize", _split_resize_toggle, h->element);
  for (i = 0; i < 200; i++)
    EXPECT_EQ (gst_harness_push (h, gst_harness_create_buffer (h, size)), GST_FLOW_OK);
  g_thread_join (thread);

  EXPECT_EQ (out.buffers, 402U);
  EXPECT_EQ (out.bytes, 402U / 2 * 48U);
  EXPECT_EQ (out.mismatched, 0U);

  gst_harness_teardown (h);
}

/**
 * @brief Handler of "no-more-pads" counting how many times the element reported it.
 */
static void
_split_restart_no_more_pads (GstElement *element, gpointer user_data)
{
  UNUSED (element);

  (*(guint *) user_data)++;
}

/**
 * @brief A restarted tensor_split still outputs only the picked segment.
 * @details The pads made for the pick are counted from zero again, so the
 *          element reports that it has no more pads once per run. The pick
 *          starts at segment 0, whose pad is described the same way with or
 *          without the fix for #4927.
 */
TEST (testTensorSplit, restartKeepsTensorpick)
{
  GstHarness *h = gst_harness_new_with_padnames ("tensor_split", "sink", NULL);
  splitRestartOutput out = { 0, 0, 0 };
  guint no_more_pads = 0;
  GstPad *pad;
  gsize size;

  ASSERT_TRUE (h != NULL);
  g_signal_connect (h->element, "pad-added", G_CALLBACK (_split_restart_pad_added), &out);
  g_signal_connect (h->element, "no-more-pads",
      G_CALLBACK (_split_restart_no_more_pads), &no_more_pads);
  g_object_set (h->element, "tensorseg", "1:4:4,2:4:4", "tensorpick", "0", NULL);

  size = _split_restart_start_stream (h, "3:4:4");
  EXPECT_EQ (gst_harness_push (h, gst_harness_create_buffer (h, size)), GST_FLOW_OK);
  EXPECT_EQ (out.buffers, 1U);
  EXPECT_EQ (out.bytes, 16U);
  EXPECT_EQ (no_more_pads, 1U);

  _split_restart_cycle (h);

  size = _split_restart_start_stream (h, "3:4:4");
  EXPECT_EQ (gst_harness_push (h, gst_harness_create_buffer (h, size)), GST_FLOW_OK);
  EXPECT_EQ (out.buffers, 2U);
  EXPECT_EQ (out.bytes, 32U);
  EXPECT_EQ (out.mismatched, 0U);
  EXPECT_EQ (no_more_pads, 2U);
  EXPECT_EQ ((guint) h->element->numsrcpads, 1U);

  pad = gst_element_get_static_pad (h->element, "src_0");
  EXPECT_TRUE (pad != NULL);
  if (pad)
    gst_object_unref (pad);

  gst_harness_teardown (h);
}

/**
 * @brief A tensorseg refused while the stream ran is taken in READY.
 * @details Stopping the element is how the rule is changed: the source pads go
 *          away on the way down, and the next stream gets new ones, made from
 *          the rule that was set in between.
 */
TEST (testTensorSplit, setTensorsegInReady)
{
  GstHarness *h = gst_harness_new_with_padnames ("tensor_split", "sink", NULL);
  splitRestartOutput out = { 0, 0, 0 };
  gsize size;

  ASSERT_TRUE (h != NULL);
  g_signal_connect (h->element, "pad-added", G_CALLBACK (_split_restart_pad_added), &out);
  g_object_set (h->element, "tensorseg", "1:4:4,2:4:4", NULL);

  size = _split_restart_start_stream (h, "3:4:4");
  EXPECT_EQ (gst_harness_push (h, gst_harness_create_buffer (h, size)), GST_FLOW_OK);
  EXPECT_EQ (out.buffers, 2U);
  EXPECT_EQ (out.bytes, 48U);

  g_object_set (h->element, "tensorseg", "3:4:4", NULL);
  EXPECT_EQ (_split_count_tensorseg (h->element), 2U);

  _split_restart_cycle (h);
  g_object_set (h->element, "tensorseg", "3:4:4", NULL);
  EXPECT_EQ (_split_count_tensorseg (h->element), 1U);

  size = _split_restart_start_stream (h, "3:4:4");
  EXPECT_EQ (gst_harness_push (h, gst_harness_create_buffer (h, size)), GST_FLOW_OK);
  EXPECT_EQ (out.buffers, 3U);
  EXPECT_EQ (out.bytes, 96U);
  EXPECT_EQ (out.mismatched, 0U);
  EXPECT_EQ ((guint) h->element->numsrcpads, 1U);

  gst_harness_teardown (h);
}

/**
 * @brief A restarted tensor_split still refuses a tensor its tensorseg does not fit.
 * @details The rule kept across the restart asks for 48 bytes, and the new
 *          stream only brings 12, so the buffer has to be refused rather than
 *          passed over without a word.
 */
TEST (testTensorSplit, restartRefusesSmallerTensor_n)
{
  GstHarness *h = gst_harness_new_with_padnames ("tensor_split", "sink", NULL);
  splitRestartOutput out = { 0, 0, 0 };
  gsize size;

  ASSERT_TRUE (h != NULL);
  g_signal_connect (h->element, "pad-added", G_CALLBACK (_split_restart_pad_added), &out);
  g_object_set (h->element, "tensorseg", "1:4:4,2:4:4", NULL);

  size = _split_restart_start_stream (h, "3:4:4");
  EXPECT_EQ (gst_harness_push (h, gst_harness_create_buffer (h, size)), GST_FLOW_OK);
  EXPECT_EQ (out.buffers, 2U);

  _split_restart_cycle (h);

  size = _split_restart_start_stream (h, "3:2:2");
  EXPECT_EQ (gst_harness_push (h, gst_harness_create_buffer (h, size)), GST_FLOW_ERROR);
  EXPECT_EQ (out.buffers, 2U);

  gst_harness_teardown (h);
}

/**
 * @brief Handler of "pad-added" linking the first source pad to the sink, as an application does.
 */
static void
_split_restart_link_pad (GstElement *element, GstPad *pad, gpointer user_data)
{
  GstPad *sinkpad = gst_element_get_static_pad (GST_ELEMENT (user_data), "sink");

  UNUSED (element);

  if (!gst_pad_is_linked (sinkpad)) {
    EXPECT_EQ (gst_pad_link (pad, sinkpad), GST_PAD_LINK_OK);
  }
  gst_object_unref (sinkpad);
}

/**
 * @brief Play a pipeline until it ends.
 * @return the type of the message it ended with, GST_MESSAGE_UNKNOWN on time-out
 */
static GstMessageType
_split_restart_play (GstElement *pipeline)
{
  GstBus *bus = gst_element_get_bus (pipeline);
  GstMessageType type = GST_MESSAGE_UNKNOWN;
  GstMessage *msg;

  gst_element_set_state (pipeline, GST_STATE_PLAYING);
  msg = gst_bus_timed_pop_filtered (bus, (GstClockTime) TEST_TIMEOUT_LIMIT * GST_USECOND,
      (GstMessageType) (GST_MESSAGE_EOS | GST_MESSAGE_ERROR));
  if (msg) {
    type = GST_MESSAGE_TYPE (msg);
    gst_message_unref (msg);
  }
  gst_object_unref (bus);

  return type;
}

/**
 * @brief A pipeline stopped to NULL and played again gets its tensors again.
 * @details The source pads go away when the pipeline stops, so the new ones
 *          are linked from "pad-added" again, the way an application does it.
 */
TEST (testTensorSplit, replayPipeline)
{
  GstElement *pipeline, *split, *sink;
  guint data_received = 0;

  pipeline = gst_parse_launch ("videotestsrc num-buffers=2 ! "
                               "video/x-raw,format=RGB,width=4,height=4,framerate=30/1 ! "
                               "tensor_converter ! tensor_split name=split tensorseg=1:4:4,2:4:4 "
                               "tensor_sink name=sinkx",
      NULL);
  ASSERT_TRUE (pipeline != NULL);

  split = gst_bin_get_by_name (GST_BIN (pipeline), "split");
  sink = gst_bin_get_by_name (GST_BIN (pipeline), "sinkx");
  ASSERT_TRUE (split != NULL);
  ASSERT_TRUE (sink != NULL);

  g_signal_connect (split, "pad-added", G_CALLBACK (_split_restart_link_pad), sink);
  g_signal_connect (sink, "new-data", G_CALLBACK (count_output), &data_received);

  EXPECT_EQ (_split_restart_play (pipeline), GST_MESSAGE_EOS);
  EXPECT_EQ (setPipelineStateSync (pipeline, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT), 0);
  EXPECT_EQ (data_received, 2U);

  EXPECT_EQ (_split_restart_play (pipeline), GST_MESSAGE_EOS);
  EXPECT_EQ (setPipelineStateSync (pipeline, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT), 0);
  EXPECT_EQ (data_received, 4U);

  gst_object_unref (sink);
  gst_object_unref (split);
  gst_object_unref (pipeline);
}

/**
 * @brief The dimension of the tensor the decoder input cases negotiate
 */
#define TEST_DECODER_DIM "3:16:16"

/* how many times the custom decoder below was called, and with what size */
static guint decoder_custom_invoked;
static gsize decoder_custom_size;

/**
 * @brief Custom decoder recording what the element handed over
 */
static int
_decoder_custom_cb (const GstTensorMemory *input,
    const GstTensorsConfig *config, void *data, GstBuffer *out_buf)
{
  UNUSED (config);
  UNUSED (data);

  decoder_custom_invoked++;
  decoder_custom_size = input[0].size;

  gst_buffer_append_memory (out_buf, gst_allocator_alloc (NULL, 4, NULL));

  return GST_FLOW_OK;
}

/**
 * @brief Get a harness of a tensor_decoder negotiated with the given config
 */
static GstHarness *
_get_decoder_harness (const gchar *mode, const gchar *option1, GstTensorsConfig *config)
{
  GstElement *dec = gst_element_factory_make ("tensor_decoder", NULL);
  GstHarness *h;

  if (!dec)
    return NULL;
  gst_object_ref_sink (dec);

  /* the mode should be selected before the caps are negotiated */
  g_object_set (dec, "mode", mode, NULL);
  if (option1)
    g_object_set (dec, "option1", option1, NULL);

  h = gst_harness_new_with_element (dec, "sink", "src");
  gst_object_unref (dec);

  if (h)
    gst_harness_set_src_caps (h, gst_tensors_caps_from_config (config));

  return h;
}

/**
 * @brief Get a static tensors config of a single uint8 tensor
 */
static void
_get_decoder_config (GstTensorsConfig *config)
{
  gst_tensors_config_init (config);
  config->info.num_tensors = 1;
  config->info.info[0].type = _NNS_UINT8;
  gst_tensor_parse_dimension (TEST_DECODER_DIM, config->info.info[0].dimension);
  config->rate_n = 0;
  config->rate_d = 1;
}

/**
 * @brief Get a flexible tensor buffer, of which the meta info describes
 *        @a data_size bytes while the memory holds @a mem_size bytes
 */
static GstBuffer *
_get_flex_decoder_buffer (GstHarness *h, gsize data_size, gsize mem_size)
{
  GstTensorMetaInfo meta;
  GstBuffer *buf;
  GstMapInfo map;

  gst_tensor_meta_info_init (&meta);
  meta.type = _NNS_UINT8;
  meta.dimension[0] = (uint32_t) data_size;
  meta.format = _NNS_TENSOR_FORMAT_FLEXIBLE;

  buf = gst_harness_create_buffer (h, mem_size);

  if (mem_size >= gst_tensor_meta_info_get_header_size (&meta)) {
    if (!gst_buffer_map (buf, &map, GST_MAP_WRITE)) {
      gst_buffer_unref (buf);
      return NULL;
    }
    gst_tensor_meta_info_update_header (&meta, map.data);
    gst_buffer_unmap (buf, &map);
  }

  return buf;
}

/**
 * @brief The negotiated tensor is handed to the decoder sub-plugin as it is.
 */
TEST (testTensorDecoder, pushInputSize)
{
  GstTensorsConfig config;
  GstHarness *h;
  gsize data_size;

  ASSERT_EQ (0, nnstreamer_decoder_custom_register ("tdec_size", _decoder_custom_cb, NULL));

  _get_decoder_config (&config);
  h = _get_decoder_harness ("custom-code", "tdec_size", &config);
  ASSERT_TRUE (h != NULL);

  data_size = gst_tensors_info_get_size (&config.info, 0);
  decoder_custom_invoked = 0;

  EXPECT_EQ (gst_harness_push (h, gst_harness_create_buffer (h, data_size)), GST_FLOW_OK);
  EXPECT_EQ (decoder_custom_invoked, 1U);
  EXPECT_EQ (decoder_custom_size, data_size);

  gst_tensors_config_free (&config);
  gst_harness_teardown (h);
  EXPECT_EQ (0, nnstreamer_decoder_custom_unregister ("tdec_size"));
}

/**
 * @brief A buffer larger than the negotiated tensor is refused.
 * @details The sub-plugin sizes its output from the caps while it reads as
 *          many bytes as the incoming memory holds, so the surplus of an
 *          oversized buffer is written past the end of that output.
 */
TEST (testTensorDecoder, pushInputSizeTooLarge_n)
{
  GstTensorsConfig config;
  GstHarness *h;
  gsize data_size;

  ASSERT_EQ (0, nnstreamer_decoder_custom_register ("tdec_size", _decoder_custom_cb, NULL));

  _get_decoder_config (&config);
  h = _get_decoder_harness ("custom-code", "tdec_size", &config);
  ASSERT_TRUE (h != NULL);

  data_size = gst_tensors_info_get_size (&config.info, 0);
  decoder_custom_invoked = 0;

  EXPECT_EQ (gst_harness_push (h, gst_harness_create_buffer (h, data_size + 1)), GST_FLOW_ERROR);
  EXPECT_EQ (decoder_custom_invoked, 0U);

  gst_tensors_config_free (&config);
  gst_harness_teardown (h);
  EXPECT_EQ (0, nnstreamer_decoder_custom_unregister ("tdec_size"));
}

/**
 * @brief A buffer smaller than the negotiated tensor is refused.
 */
TEST (testTensorDecoder, pushInputSizeTooSmall_n)
{
  GstTensorsConfig config;
  GstHarness *h;
  gsize data_size;

  ASSERT_EQ (0, nnstreamer_decoder_custom_register ("tdec_size", _decoder_custom_cb, NULL));

  _get_decoder_config (&config);
  h = _get_decoder_harness ("custom-code", "tdec_size", &config);
  ASSERT_TRUE (h != NULL);

  data_size = gst_tensors_info_get_size (&config.info, 0);
  decoder_custom_invoked = 0;

  EXPECT_EQ (gst_harness_push (h, gst_harness_create_buffer (h, data_size / 2)), GST_FLOW_ERROR);
  EXPECT_EQ (decoder_custom_invoked, 0U);

  gst_tensors_config_free (&config);
  gst_harness_teardown (h);
  EXPECT_EQ (0, nnstreamer_decoder_custom_unregister ("tdec_size"));
}

/**
 * @brief A buffer holding more memory chunks than the caps have tensors is refused.
 * @details The element used to assert on this, which aborts the process for a
 *          buffer an application or a remote peer has built.
 */
TEST (testTensorDecoder, pushInputMemoryCount_n)
{
  GstTensorsConfig config;
  GstHarness *h;
  GstBuffer *buf;
  gsize data_size;

  ASSERT_EQ (0, nnstreamer_decoder_custom_register ("tdec_size", _decoder_custom_cb, NULL));

  _get_decoder_config (&config);
  h = _get_decoder_harness ("custom-code", "tdec_size", &config);
  ASSERT_TRUE (h != NULL);

  data_size = gst_tensors_info_get_size (&config.info, 0);
  decoder_custom_invoked = 0;

  buf = gst_harness_create_buffer (h, data_size / 2);
  gst_buffer_append_memory (buf, gst_allocator_alloc (NULL, data_size / 2, NULL));

  EXPECT_EQ (gst_harness_push (h, buf), GST_FLOW_ERROR);
  EXPECT_EQ (decoder_custom_invoked, 0U);

  gst_tensors_config_free (&config);
  gst_harness_teardown (h);
  EXPECT_EQ (0, nnstreamer_decoder_custom_unregister ("tdec_size"));
}

/**
 * @brief A buffer holding fewer memory chunks than the caps have tensors is refused.
 */
TEST (testTensorDecoder, pushInputMemoryCountShort_n)
{
  GstTensorsConfig config;
  GstHarness *h;
  gsize data_size;

  ASSERT_EQ (0, nnstreamer_decoder_custom_register ("tdec_size", _decoder_custom_cb, NULL));

  _get_decoder_config (&config);
  config.info.num_tensors = 2;
  gst_tensor_parse_dimension (TEST_DECODER_DIM, config.info.info[1].dimension);
  config.info.info[1].type = _NNS_UINT8;

  h = _get_decoder_harness ("custom-code", "tdec_size", &config);
  ASSERT_TRUE (h != NULL);

  data_size = gst_tensors_info_get_size (&config.info, -1);
  decoder_custom_invoked = 0;

  EXPECT_EQ (gst_harness_push (h, gst_harness_create_buffer (h, data_size)), GST_FLOW_ERROR);
  EXPECT_EQ (decoder_custom_invoked, 0U);

  gst_tensors_config_free (&config);
  gst_harness_teardown (h);
  EXPECT_EQ (0, nnstreamer_decoder_custom_unregister ("tdec_size"));
}

/**
 * @brief A flexible tensor is handed over with its meta header.
 */
TEST (testTensorDecoder, pushFlexibleInput)
{
  GstTensorsConfig config;
  GstTensorMetaInfo meta;
  GstHarness *h;
  gsize hsize;

  ASSERT_EQ (0, nnstreamer_decoder_custom_register ("tdec_size", _decoder_custom_cb, NULL));

  gst_tensors_config_init (&config);
  config.info.format = _NNS_TENSOR_FORMAT_FLEXIBLE;
  config.rate_n = 0;
  config.rate_d = 1;

  h = _get_decoder_harness ("custom-code", "tdec_size", &config);
  ASSERT_TRUE (h != NULL);

  gst_tensor_meta_info_init (&meta);
  hsize = gst_tensor_meta_info_get_header_size (&meta);
  decoder_custom_invoked = 0;

  EXPECT_EQ (gst_harness_push (h, _get_flex_decoder_buffer (h, 64, hsize + 64)), GST_FLOW_OK);
  EXPECT_EQ (decoder_custom_invoked, 1U);
  EXPECT_EQ (decoder_custom_size, hsize + 64);

  gst_tensors_config_free (&config);
  gst_harness_teardown (h);
  EXPECT_EQ (0, nnstreamer_decoder_custom_unregister ("tdec_size"));
}

/**
 * @brief A flexible tensor longer than its own meta info is accepted.
 * @details A tensor that describes itself is allowed to carry slack, so the
 *          header and the data have to fit in the memory, not to fill it.
 */
TEST (testTensorDecoder, pushFlexibleInputOversized)
{
  GstTensorsConfig config;
  GstTensorMetaInfo meta;
  GstHarness *h;
  gsize hsize;

  ASSERT_EQ (0, nnstreamer_decoder_custom_register ("tdec_size", _decoder_custom_cb, NULL));

  gst_tensors_config_init (&config);
  config.info.format = _NNS_TENSOR_FORMAT_FLEXIBLE;
  config.rate_n = 0;
  config.rate_d = 1;

  h = _get_decoder_harness ("custom-code", "tdec_size", &config);
  ASSERT_TRUE (h != NULL);

  gst_tensor_meta_info_init (&meta);
  hsize = gst_tensor_meta_info_get_header_size (&meta);
  decoder_custom_invoked = 0;

  EXPECT_EQ (gst_harness_push (h, _get_flex_decoder_buffer (h, 64, hsize + 128)), GST_FLOW_OK);
  EXPECT_EQ (decoder_custom_invoked, 1U);
  EXPECT_EQ (decoder_custom_size, hsize + 128);

  gst_tensors_config_free (&config);
  gst_harness_teardown (h);
  EXPECT_EQ (0, nnstreamer_decoder_custom_unregister ("tdec_size"));
}

/**
 * @brief A flexible tensor shorter than its own meta info is refused.
 * @details The sub-plugins take the data size out of the meta header without
 *          knowing how long the memory holding it is.
 */
TEST (testTensorDecoder, pushFlexibleInputTruncated_n)
{
  GstTensorsConfig config;
  GstTensorMetaInfo meta;
  GstHarness *h;
  gsize hsize;

  ASSERT_EQ (0, nnstreamer_decoder_custom_register ("tdec_size", _decoder_custom_cb, NULL));

  gst_tensors_config_init (&config);
  config.info.format = _NNS_TENSOR_FORMAT_FLEXIBLE;
  config.rate_n = 0;
  config.rate_d = 1;

  h = _get_decoder_harness ("custom-code", "tdec_size", &config);
  ASSERT_TRUE (h != NULL);

  gst_tensor_meta_info_init (&meta);
  hsize = gst_tensor_meta_info_get_header_size (&meta);
  decoder_custom_invoked = 0;

  EXPECT_EQ (gst_harness_push (h, _get_flex_decoder_buffer (h, 64, hsize + 32)), GST_FLOW_ERROR);
  EXPECT_EQ (decoder_custom_invoked, 0U);

  gst_tensors_config_free (&config);
  gst_harness_teardown (h);
  EXPECT_EQ (0, nnstreamer_decoder_custom_unregister ("tdec_size"));
}

/**
 * @brief A flexible tensor long enough for a meta header but not holding one is refused.
 * @details The memory passes the length guard, so this is the branch where the
 *          content of the header itself decides.
 */
TEST (testTensorDecoder, pushFlexibleInputBrokenHeader_n)
{
  GstTensorsConfig config;
  GstTensorMetaInfo meta;
  GstHarness *h;
  GstBuffer *buf;
  gsize hsize;

  ASSERT_EQ (0, nnstreamer_decoder_custom_register ("tdec_size", _decoder_custom_cb, NULL));

  gst_tensors_config_init (&config);
  config.info.format = _NNS_TENSOR_FORMAT_FLEXIBLE;
  config.rate_n = 0;
  config.rate_d = 1;

  h = _get_decoder_harness ("custom-code", "tdec_size", &config);
  ASSERT_TRUE (h != NULL);

  gst_tensor_meta_info_init (&meta);
  hsize = gst_tensor_meta_info_get_header_size (&meta);
  decoder_custom_invoked = 0;

  buf = gst_harness_create_buffer (h, hsize + 64);
  gst_buffer_memset (buf, 0, 0x11, hsize + 64);

  EXPECT_EQ (gst_harness_push (h, buf), GST_FLOW_ERROR);
  EXPECT_EQ (decoder_custom_invoked, 0U);

  gst_tensors_config_free (&config);
  gst_harness_teardown (h);
  EXPECT_EQ (0, nnstreamer_decoder_custom_unregister ("tdec_size"));
}

/**
 * @brief A flexible tensor declaring an unknown meta version is refused.
 * @details The magic and the fields still validate, but the header layout of
 *          another major version is unknown, so the data cannot be located.
 */
TEST (testTensorDecoder, pushFlexibleInputUnknownVersion_n)
{
  GstTensorsConfig config;
  GstTensorMetaInfo meta;
  GstHarness *h;
  GstBuffer *buf;
  GstMapInfo map;
  gsize hsize;
  guint major = 0;

  ASSERT_EQ (0, nnstreamer_decoder_custom_register ("tdec_size", _decoder_custom_cb, NULL));

  gst_tensors_config_init (&config);
  config.info.format = _NNS_TENSOR_FORMAT_FLEXIBLE;
  config.rate_n = 0;
  config.rate_d = 1;

  h = _get_decoder_harness ("custom-code", "tdec_size", &config);
  ASSERT_TRUE (h != NULL);

  gst_tensor_meta_info_init (&meta);
  hsize = gst_tensor_meta_info_get_header_size (&meta);
  decoder_custom_invoked = 0;

  buf = _get_flex_decoder_buffer (h, 64, hsize + 64);
  ASSERT_TRUE (buf != NULL);

  /**
   * Keep the magic and raise the major of the version. The version marker and
   * the major live in the second word of the header; both encodings are
   * private to nnstreamer_plugin_api_util_impl.c, so the assertions below pin
   * what this literal has to mean: a header of a version whose layout cannot
   * be sized, which the parser refuses since item A7 of #4920.
   */
  ASSERT_TRUE (gst_buffer_map (buf, &map, GST_MAP_WRITE));
  ((uint32_t *) map.data)[1] = 0xDE002000U;

  EXPECT_FALSE (gst_tensor_meta_info_parse_header (&meta, map.data));
  EXPECT_TRUE (gst_tensor_meta_info_get_version (&meta, &major, NULL));
  EXPECT_NE (major, 1U);
  EXPECT_EQ (gst_tensor_meta_info_get_header_size (&meta), 0U);
  gst_buffer_unmap (buf, &map);

  EXPECT_EQ (gst_harness_push (h, buf), GST_FLOW_ERROR);
  EXPECT_EQ (decoder_custom_invoked, 0U);

  gst_tensors_config_free (&config);
  gst_harness_teardown (h);
  EXPECT_EQ (0, nnstreamer_decoder_custom_unregister ("tdec_size"));
}

/**
 * @brief A flexible tensor too short to hold a meta header is refused.
 */
TEST (testTensorDecoder, pushFlexibleInputNoHeader_n)
{
  GstTensorsConfig config;
  GstHarness *h;

  ASSERT_EQ (0, nnstreamer_decoder_custom_register ("tdec_size", _decoder_custom_cb, NULL));

  gst_tensors_config_init (&config);
  config.info.format = _NNS_TENSOR_FORMAT_FLEXIBLE;
  config.rate_n = 0;
  config.rate_d = 1;

  h = _get_decoder_harness ("custom-code", "tdec_size", &config);
  ASSERT_TRUE (h != NULL);

  decoder_custom_invoked = 0;

  EXPECT_EQ (gst_harness_push (h, gst_harness_create_buffer (h, 16)), GST_FLOW_ERROR);
  EXPECT_EQ (decoder_custom_invoked, 0U);

  gst_tensors_config_free (&config);
  gst_harness_teardown (h);
  EXPECT_EQ (0, nnstreamer_decoder_custom_unregister ("tdec_size"));
}

/**
 * @brief An oversized buffer does not overrun the video frame of direct_video.
 * @details direct_video copies as many bytes as the incoming memory holds into
 *          an output frame sized from the negotiated dimensions.
 */
TEST (testTensorDecoder, pushDirectVideoInputSizeTooLarge_n)
{
  GstTensorsConfig config;
  GstHarness *h;
  gsize data_size;

  _get_decoder_config (&config);
  h = _get_decoder_harness ("direct_video", NULL, &config);
  ASSERT_TRUE (h != NULL);

  data_size = gst_tensors_info_get_size (&config.info, 0);

  EXPECT_EQ (gst_harness_push (h, gst_harness_create_buffer (h, data_size * 64)), GST_FLOW_ERROR);

  gst_tensors_config_free (&config);
  gst_harness_teardown (h);
}

/**
 * @brief octet_stream hands a tensor on as its bytes.
 * @details The bytes are a copy the output memory owns; the valgrind step of
 *          CI reports that copy as a leak if the memory does not free it.
 */
TEST (testTensorDecoder, pushOctetStream)
{
  GstTensorsConfig config;
  GstHarness *h;
  GstBuffer *in_buf, *out_buf;
  GstMapInfo map;
  gsize data_size, i, mismatch = 0;

  _get_decoder_config (&config);
  h = _get_decoder_harness ("octet_stream", NULL, &config);
  ASSERT_TRUE (h != NULL);

  data_size = gst_tensors_info_get_size (&config.info, 0);
  in_buf = gst_harness_create_buffer (h, data_size);
  ASSERT_TRUE (gst_buffer_map (in_buf, &map, GST_MAP_WRITE));
  for (i = 0; i < data_size; i++)
    map.data[i] = (guint8) i;
  gst_buffer_unmap (in_buf, &map);

  EXPECT_EQ (gst_harness_push (h, in_buf), GST_FLOW_OK);
  out_buf = gst_harness_pull (h);
  ASSERT_TRUE (out_buf != NULL);
  EXPECT_EQ (gst_buffer_get_size (out_buf), data_size);

  ASSERT_TRUE (gst_buffer_map (out_buf, &map, GST_MAP_READ));
  for (i = 0; i < map.size; i++)
    if (map.data[i] != (guint8) i)
      mismatch++;
  gst_buffer_unmap (out_buf, &map);
  EXPECT_EQ (mismatch, 0U);

  gst_buffer_unref (out_buf);
  gst_tensors_config_free (&config);
  gst_harness_teardown (h);
}

#define TEST_DECODER_MOCK_NAME "tdec_mock"

/**
 * @brief Set while the mock decoder sub-plugin describes no output caps.
 */
static gboolean decoder_mock_refuses;

/**
 * @brief Number of GStreamer critical logs of a tensor_decoder test.
 */
static guint decoder_gst_critical_count;

/**
 * @brief Last critical message of the GStreamer domain, for diagnostics.
 */
static gchar decoder_gst_critical_msg[256];

/**
 * @brief Log handler counting the critical logs of the GStreamer domain.
 * @details A sub-plugin describing no output leaves the element with no caps
 * to intersect, and GStreamer answers every NULL handed to its caps helpers
 * with a critical, so a zero count is what tells a refusal apart from the
 * element walking on through the NULL.
 */
static void
_decoder_count_gst_critical (const gchar *domain, GLogLevelFlags level,
    const gchar *message, gpointer udata)
{
  UNUSED (domain);
  UNUSED (udata);

  if (level & G_LOG_LEVEL_CRITICAL) {
    decoder_gst_critical_count++;
    g_strlcpy (decoder_gst_critical_msg, message, sizeof (decoder_gst_critical_msg));
  }
}

/**
 * @brief Start counting the critical logs of the GStreamer domain.
 * @details The counter is proven live before it is used, so that a handler that
 * silently stops matching cannot turn the zero-critical assertions into no-ops.
 */
static guint
_decoder_watch_gst_critical (void)
{
  guint handler = g_log_set_handler ("GStreamer",
      (GLogLevelFlags) (G_LOG_LEVEL_CRITICAL | G_LOG_FLAG_FATAL | G_LOG_FLAG_RECURSION),
      _decoder_count_gst_critical, NULL);
  GLogLevelFlags fatal_mask;

  decoder_gst_critical_count = 0;
  fatal_mask = g_log_set_always_fatal ((GLogLevelFlags) G_LOG_FATAL_MASK);
  g_log ("GStreamer", G_LOG_LEVEL_CRITICAL, "tensor_decoder test: counter self-check");
  g_log_set_always_fatal (fatal_mask);
  EXPECT_EQ (decoder_gst_critical_count, 1U);

  decoder_gst_critical_count = 0;
  decoder_gst_critical_msg[0] = '\0';
  return handler;
}

/**
 * @brief Mock decoder sub-plugin, object initialization.
 */
static int
_decoder_mock_init (void **pdata)
{
  *pdata = NULL;
  return TRUE;
}

/**
 * @brief Mock decoder sub-plugin, object destruction.
 */
static void
_decoder_mock_exit (void **pdata)
{
  UNUSED (pdata);
}

/**
 * @brief Mock decoder sub-plugin, describing no output while it refuses.
 */
static GstCaps *
_decoder_mock_get_out_caps (void **pdata, const GstTensorsConfig *config)
{
  UNUSED (pdata);
  UNUSED (config);

  if (decoder_mock_refuses)
    return NULL;

  return gst_caps_from_string ("application/octet-stream");
}

/**
 * @brief Mock decoder sub-plugin, emitting a fixed-size output.
 */
static GstFlowReturn
_decoder_mock_decode (void **pdata, const GstTensorsConfig *config,
    const GstTensorMemory *input, GstBuffer *outbuf)
{
  UNUSED (pdata);
  UNUSED (config);
  UNUSED (input);

  gst_buffer_append_memory (outbuf, gst_allocator_alloc (NULL, 4, NULL));
  return GST_FLOW_OK;
}

/**
 * @brief Register the mock decoder sub-plugin.
 */
static GstTensorDecoderDef *
_decoder_mock_register (void)
{
  GstTensorDecoderDef *sub = g_new0 (GstTensorDecoderDef, 1);

  sub->modename = g_strdup (TEST_DECODER_MOCK_NAME);
  sub->init = _decoder_mock_init;
  sub->exit = _decoder_mock_exit;
  sub->getOutCaps = _decoder_mock_get_out_caps;
  sub->decode = _decoder_mock_decode;

  if (!nnstreamer_decoder_probe (sub)) {
    g_free (sub->modename);
    g_free (sub);
    return NULL;
  }

  return sub;
}

/**
 * @brief Unregister the mock decoder sub-plugin and release it.
 */
static void
_decoder_mock_unregister (GstTensorDecoderDef *sub)
{
  nnstreamer_decoder_exit (TEST_DECODER_MOCK_NAME);
  g_free (sub->modename);
  g_free (sub);
}

/**
 * @brief A sub-plugin that describes no output is refused, not dereferenced.
 * @details The element intersects and unrefs whatever getOutCaps () hands back,
 *          so a sub-plugin refusing the config used to take a NULL through the
 *          whole of the caps fixation.
 */
TEST (testTensorDecoder, subpluginRefusesOutCaps_n)
{
  GstTensorDecoderDef *sub;
  GstTensorsConfig config;
  GstHarness *h;
  guint handler;

  sub = _decoder_mock_register ();
  ASSERT_TRUE (sub != NULL);

  decoder_mock_refuses = TRUE;
  handler = _decoder_watch_gst_critical ();

  _get_decoder_config (&config);
  h = _get_decoder_harness (TEST_DECODER_MOCK_NAME, NULL, &config);
  if (h == NULL) {
    g_log_remove_handler ("GStreamer", handler);
    gst_tensors_config_free (&config);
    _decoder_mock_unregister (sub);
  }
  ASSERT_TRUE (h != NULL);

  EXPECT_EQ (gst_harness_push (h, gst_harness_create_buffer (h, 4)), GST_FLOW_NOT_NEGOTIATED);
  EXPECT_EQ (decoder_gst_critical_count, 0U) << decoder_gst_critical_msg;

  g_log_remove_handler ("GStreamer", handler);
  gst_tensors_config_free (&config);
  gst_harness_teardown (h);
  _decoder_mock_unregister (sub);
}

/**
 * @brief A sub-plugin refusing a renegotiated config is refused, not dereferenced.
 * @details The element asks the sub-plugin again when a new caps event does not
 *          match what it was configured with, which is a second place the NULL
 *          used to reach gst_caps_unref ().
 */
TEST (testTensorDecoder, subpluginRefusesNewConfig_n)
{
  GstTensorDecoderDef *sub;
  GstTensorsConfig config;
  GstHarness *h;
  gsize data_size;
  guint handler;

  sub = _decoder_mock_register ();
  ASSERT_TRUE (sub != NULL);

  decoder_mock_refuses = FALSE;

  _get_decoder_config (&config);
  data_size = gst_tensors_info_get_size (&config.info, 0);
  h = _get_decoder_harness (TEST_DECODER_MOCK_NAME, NULL, &config);
  if (h == NULL) {
    gst_tensors_config_free (&config);
    _decoder_mock_unregister (sub);
  }
  ASSERT_TRUE (h != NULL);

  EXPECT_EQ (gst_harness_push (h, gst_harness_create_buffer (h, data_size)), GST_FLOW_OK);

  handler = _decoder_watch_gst_critical ();
  decoder_mock_refuses = TRUE;

  gst_tensor_parse_dimension ("3:64:64:1", config.info.info[0].dimension);
  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));

  EXPECT_NE (gst_harness_push (h, gst_harness_create_buffer (h, 4)), GST_FLOW_OK);
  EXPECT_EQ (decoder_gst_critical_count, 0U) << decoder_gst_critical_msg;

  g_log_remove_handler ("GStreamer", handler);
  gst_tensors_config_free (&config);
  gst_harness_teardown (h);
  _decoder_mock_unregister (sub);
}

/**
 * @brief A sub-plugin that describes an output is negotiated as before.
 * @details The refusal must be told apart from an ordinary caps query, whose
 *          config the element cannot read yet.
 */
TEST (testTensorDecoder, subpluginAcceptsOutCaps)
{
  GstTensorDecoderDef *sub;
  GstTensorsConfig config;
  GstHarness *h;
  gsize data_size;
  guint handler;

  sub = _decoder_mock_register ();
  ASSERT_TRUE (sub != NULL);

  decoder_mock_refuses = FALSE;
  handler = _decoder_watch_gst_critical ();

  _get_decoder_config (&config);
  data_size = gst_tensors_info_get_size (&config.info, 0);
  h = _get_decoder_harness (TEST_DECODER_MOCK_NAME, NULL, &config);
  if (h == NULL) {
    g_log_remove_handler ("GStreamer", handler);
    gst_tensors_config_free (&config);
    _decoder_mock_unregister (sub);
  }
  ASSERT_TRUE (h != NULL);

  EXPECT_EQ (gst_harness_push (h, gst_harness_create_buffer (h, data_size)), GST_FLOW_OK);
  EXPECT_EQ (gst_harness_buffers_received (h), 1U);
  EXPECT_EQ (decoder_gst_critical_count, 0U) << decoder_gst_critical_msg;

  g_log_remove_handler ("GStreamer", handler);
  gst_tensors_config_free (&config);
  gst_harness_teardown (h);
  _decoder_mock_unregister (sub);
}

/**
 * @brief The refusal of a config carrying extra tensors walks the release path.
 * @details The config the element parses out of a caps query allocates the
 *          records of the 17th and later tensors on the heap, and the refusal
 *          leaves the element holding it. A single-tensor config keeps that
 *          allocation empty, so it takes a stream this wide to walk the path
 *          the release is there for.
 */
TEST (testTensorDecoder, subpluginRefusesExtraTensors_n)
{
  GstTensorDecoderDef *sub;
  GstTensorsConfig config;
  GstHarness *h;
  guint i, handler;

  sub = _decoder_mock_register ();
  ASSERT_TRUE (sub != NULL);

  decoder_mock_refuses = TRUE;
  handler = _decoder_watch_gst_critical ();

  gst_tensors_config_init (&config);
  config.info.num_tensors = NNS_TENSOR_MEMORY_MAX + 1;
  for (i = 0; i < config.info.num_tensors; i++) {
    GstTensorInfo *info = gst_tensors_info_get_nth_info (&config.info, i);
    info->type = _NNS_UINT8;
    gst_tensor_parse_dimension (TEST_DECODER_DIM, info->dimension);
  }
  config.rate_n = 0;
  config.rate_d = 1;

  h = _get_decoder_harness (TEST_DECODER_MOCK_NAME, NULL, &config);
  if (h == NULL) {
    g_log_remove_handler ("GStreamer", handler);
    gst_tensors_config_free (&config);
    _decoder_mock_unregister (sub);
  }
  ASSERT_TRUE (h != NULL);

  EXPECT_EQ (gst_harness_push (h, gst_harness_create_buffer (h, 4)), GST_FLOW_NOT_NEGOTIATED);
  EXPECT_EQ (decoder_gst_critical_count, 0U) << decoder_gst_critical_msg;

  g_log_remove_handler ("GStreamer", handler);
  gst_tensors_config_free (&config);
  gst_harness_teardown (h);
  _decoder_mock_unregister (sub);
}

/**
 * @brief A caps query the element cannot read a config from still offers caps.
 * @details Only a config the sub-plugin has seen and turned down is a refusal.
 *          A query carrying no fixed config says nothing about what the
 *          sub-plugin would accept, so answering it with the refusal would
 *          stop every decoder from negotiating at all. The mock refuses
 *          everything it is asked, which is what tells the two apart.
 */
TEST (testTensorDecoder, capsQueryWithoutConfig)
{
  GstTensorDecoderDef *sub;
  GstElement *dec;
  GstHarness *h;
  GstCaps *queried;

  sub = _decoder_mock_register ();
  ASSERT_TRUE (sub != NULL);

  decoder_mock_refuses = TRUE;

  dec = gst_element_factory_make ("tensor_decoder", NULL);
  if (dec == NULL)
    _decoder_mock_unregister (sub);
  ASSERT_TRUE (dec != NULL);
  gst_object_ref_sink (dec);
  g_object_set (dec, "mode", TEST_DECODER_MOCK_NAME, NULL);

  h = gst_harness_new_with_element (dec, "sink", "src");
  gst_object_unref (dec);
  if (h == NULL)
    _decoder_mock_unregister (sub);
  ASSERT_TRUE (h != NULL);

  /* no caps event yet, so the sink pad still carries the unfixed template */
  queried = gst_pad_peer_query_caps (h->sinkpad, NULL);
  ASSERT_TRUE (queried != NULL);
  EXPECT_FALSE (gst_caps_is_empty (queried));

  gst_caps_unref (queried);
  gst_harness_teardown (h);
  _decoder_mock_unregister (sub);
}

/**
 * @brief Hand the decoder a caps pair straight through its set_caps vfunc.
 * @details GstBaseTransform refuses a stream before set_caps whenever
 *          transform_caps already has, so a decoder that was negotiated once
 *          is the only way to ask set_caps about a config on its own.
 */
static gboolean
_decoder_set_caps (GstHarness *h, const GstTensorsConfig *config, const gchar *out_str)
{
  GstBaseTransform *trans = GST_BASE_TRANSFORM (h->element);
  GstCaps *incaps = gst_tensors_caps_from_config (config);
  GstCaps *outcaps = gst_caps_from_string (out_str);
  gboolean ret;

  ret = GST_BASE_TRANSFORM_GET_CLASS (trans)->set_caps (trans, incaps, outcaps);

  gst_caps_unref (incaps);
  gst_caps_unref (outcaps);
  return ret;
}

/**
 * @brief set_caps fails when the sub-plugin refuses the renegotiated config.
 * @details The refusal made gst_tensordec_configure () return FALSE, but
 *          set_caps then returned what the flag held from the negotiation
 *          before, which reported success for a config it had just refused.
 */
TEST (testTensorDecoder, setCapsRefusedRenegotiation_n)
{
  GstTensorDecoderDef *sub;
  GstTensorsConfig config;
  GstHarness *h;
  gsize data_size;

  sub = _decoder_mock_register ();
  ASSERT_TRUE (sub != NULL);

  decoder_mock_refuses = FALSE;

  _get_decoder_config (&config);
  data_size = gst_tensors_info_get_size (&config.info, 0);
  h = _get_decoder_harness (TEST_DECODER_MOCK_NAME, NULL, &config);
  if (h == NULL) {
    gst_tensors_config_free (&config);
    _decoder_mock_unregister (sub);
  }
  ASSERT_TRUE (h != NULL);

  EXPECT_EQ (gst_harness_push (h, gst_harness_create_buffer (h, data_size)), GST_FLOW_OK);

  decoder_mock_refuses = TRUE;
  gst_tensor_parse_dimension ("3:64:64:1", config.info.info[0].dimension);
  EXPECT_FALSE (_decoder_set_caps (h, &config, "application/octet-stream"));

  gst_tensors_config_free (&config);
  gst_harness_teardown (h);
  _decoder_mock_unregister (sub);
}

/**
 * @brief set_caps fails when the output caps are not what the sub-plugin makes.
 * @details The same stale flag answered for this branch too: the mismatch
 *          was logged and the earlier success returned anyway. The refusal
 *          must not stop the stream either, since the stored config still
 *          describes the pad caps, which a refused caps event leaves as they
 *          were.
 */
TEST (testTensorDecoder, setCapsIncompatibleOutput_n)
{
  GstTensorDecoderDef *sub;
  GstTensorsConfig config;
  GstHarness *h;
  gsize data_size;

  sub = _decoder_mock_register ();
  ASSERT_TRUE (sub != NULL);

  decoder_mock_refuses = FALSE;

  _get_decoder_config (&config);
  data_size = gst_tensors_info_get_size (&config.info, 0);
  h = _get_decoder_harness (TEST_DECODER_MOCK_NAME, NULL, &config);
  if (h == NULL) {
    gst_tensors_config_free (&config);
    _decoder_mock_unregister (sub);
  }
  ASSERT_TRUE (h != NULL);

  EXPECT_EQ (gst_harness_push (h, gst_harness_create_buffer (h, data_size)), GST_FLOW_OK);

  EXPECT_FALSE (_decoder_set_caps (h, &config, "video/x-raw"));
  EXPECT_EQ (gst_harness_push (h, gst_harness_create_buffer (h, data_size)), GST_FLOW_OK);
  EXPECT_TRUE (_decoder_set_caps (h, &config, "application/octet-stream"));

  gst_tensors_config_free (&config);
  gst_harness_teardown (h);
  _decoder_mock_unregister (sub);
}

/**
 * @brief A stream that goes back to its caps after a refused change flows again.
 * @details Caps without dimensions reach set_caps, since no config can be
 *          read out of them any earlier, and are refused there. A refused caps
 *          event is not stored on the pad, and GstBaseTransform does not call
 *          set_caps for caps equal to the pad's current ones, so the element
 *          has to still hold the earlier negotiation when those come back.
 */
TEST (testTensorDecoder, recoverAfterRefusedCaps)
{
  GstTensorDecoderDef *sub;
  GstTensorsConfig config;
  GstElement *dec;
  GstHarness *h;
  gsize data_size;

  sub = _decoder_mock_register ();
  ASSERT_TRUE (sub != NULL);

  decoder_mock_refuses = FALSE;

  dec = gst_element_factory_make ("tensor_decoder", NULL);
  if (dec == NULL)
    _decoder_mock_unregister (sub);
  ASSERT_TRUE (dec != NULL);
  gst_object_ref_sink (dec);
  g_object_set (dec, "mode", TEST_DECODER_MOCK_NAME, NULL);

  h = gst_harness_new_with_element (dec, "sink", "src");
  gst_object_unref (dec);
  if (h == NULL)
    _decoder_mock_unregister (sub);
  ASSERT_TRUE (h != NULL);

  _get_decoder_config (&config);
  data_size = gst_tensors_info_get_size (&config.info, 0);
  gst_harness_set_sink_caps_str (h, "application/octet-stream");

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));
  EXPECT_EQ (gst_harness_push (h, gst_harness_create_buffer (h, data_size)), GST_FLOW_OK);

  gst_harness_set_src_caps_str (
      h, "other/tensors,format=static,num_tensors=1,types=uint8,framerate=0/1");

  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));
  EXPECT_EQ (gst_harness_push (h, gst_harness_create_buffer (h, data_size)), GST_FLOW_OK);
  EXPECT_EQ (gst_harness_buffers_received (h), 2U);

  gst_tensors_config_free (&config);
  gst_harness_teardown (h);
  _decoder_mock_unregister (sub);
}

/**
 * @brief Caps nothing can be read out of are refused, not fixated as ANY.
 * @details Without dimensions the element cannot tell its output, and a
 *          downstream that takes anything does not tell it either, so the
 *          fixation is left with ANY, which has no fixed form.
 */
TEST (testTensorDecoder, unreadableCapsToAnyDownstream_n)
{
  GstTensorDecoderDef *sub;
  GstElement *dec;
  GstHarness *h;
  guint handler;

  sub = _decoder_mock_register ();
  ASSERT_TRUE (sub != NULL);

  decoder_mock_refuses = FALSE;
  handler = _decoder_watch_gst_critical ();

  dec = gst_element_factory_make ("tensor_decoder", NULL);
  if (dec == NULL) {
    g_log_remove_handler ("GStreamer", handler);
    _decoder_mock_unregister (sub);
  }
  ASSERT_TRUE (dec != NULL);
  gst_object_ref_sink (dec);
  g_object_set (dec, "mode", TEST_DECODER_MOCK_NAME, NULL);

  h = gst_harness_new_with_element (dec, "sink", "src");
  gst_object_unref (dec);
  if (h == NULL) {
    g_log_remove_handler ("GStreamer", handler);
    _decoder_mock_unregister (sub);
  }
  ASSERT_TRUE (h != NULL);

  gst_harness_set_src_caps_str (
      h, "other/tensors,format=static,num_tensors=1,types=uint8,framerate=0/1");
  EXPECT_EQ (gst_harness_push (h, gst_harness_create_buffer (h, 4)), GST_FLOW_NOT_NEGOTIATED);
  EXPECT_EQ (decoder_gst_critical_count, 0U) << decoder_gst_critical_msg;

  g_log_remove_handler ("GStreamer", handler);
  gst_harness_teardown (h);
  _decoder_mock_unregister (sub);
}

/**
 * @brief A stream wider than the inline tensor records is decoded as before.
 * @details Negotiation stores the config twice, at fixation and again at
 *          set_caps, so the config holding the extra records is replaced and
 *          released before the first buffer reads the one that replaced it.
 */
TEST (testTensorDecoder, subpluginAcceptsExtraTensors)
{
  GstTensorDecoderDef *sub;
  GstTensorsConfig config;
  GstHarness *h;
  GstBuffer *buf;
  GstMemory *mem;
  GstMapInfo map;
  gsize data_size;
  guint i, handler;

  sub = _decoder_mock_register ();
  ASSERT_TRUE (sub != NULL);

  decoder_mock_refuses = FALSE;
  handler = _decoder_watch_gst_critical ();

  gst_tensors_config_init (&config);
  config.info.num_tensors = NNS_TENSOR_MEMORY_MAX + 1;
  for (i = 0; i < config.info.num_tensors; i++) {
    GstTensorInfo *info = gst_tensors_info_get_nth_info (&config.info, i);
    info->type = _NNS_UINT8;
    gst_tensor_parse_dimension (TEST_DECODER_DIM, info->dimension);
  }
  config.rate_n = 0;
  config.rate_d = 1;
  data_size = gst_tensors_info_get_size (&config.info, 0);

  h = _get_decoder_harness (TEST_DECODER_MOCK_NAME, NULL, &config);
  if (h == NULL) {
    g_log_remove_handler ("GStreamer", handler);
    gst_tensors_config_free (&config);
    _decoder_mock_unregister (sub);
  }
  ASSERT_TRUE (h != NULL);

  buf = gst_buffer_new ();
  for (i = 0; i < config.info.num_tensors; i++) {
    mem = gst_allocator_alloc (NULL, data_size, NULL);
    if (gst_memory_map (mem, &map, GST_MAP_WRITE)) {
      memset (map.data, 0, map.size);
      gst_memory_unmap (mem, &map);
    }
    EXPECT_TRUE (gst_tensor_buffer_append_memory (
        buf, mem, gst_tensors_info_get_nth_info (&config.info, i)));
  }

  EXPECT_EQ (gst_harness_push (h, buf), GST_FLOW_OK);
  EXPECT_EQ (gst_harness_buffers_received (h), 1U);
  EXPECT_EQ (decoder_gst_critical_count, 0U) << decoder_gst_critical_msg;

  g_log_remove_handler ("GStreamer", handler);
  gst_tensors_config_free (&config);
  gst_harness_teardown (h);
  _decoder_mock_unregister (sub);
}

/**
 * @brief The video format a decoder negotiated for the stream, or NULL.
 */
static gchar *
_decoder_output_format (GstHarness *h)
{
  GstCaps *caps = gst_pad_get_current_caps (h->sinkpad);
  gchar *format = NULL;

  if (caps) {
    const gchar *f = gst_structure_get_string (gst_caps_get_structure (caps, 0), "format");
    format = g_strdup (f);
    gst_caps_unref (caps);
  }

  return format;
}

/**
 * @brief A resolution change keeps the video format option1 chose.
 * @details Renegotiating a new tensor config re-initialises the sub-plugin,
 *          which starts with none of the options, so direct_video describes
 *          RGB for a 3-channel tensor against the BGR caps just fixated. A
 *          set_caps that answered with a stale success let that pass; one
 *          that refuses it renegotiates the stream to RGB with its red and
 *          blue swapped, or fails where the downstream takes only BGR.
 */
TEST (testTensorDecoder, directVideoResolutionChangeKeepsFormat)
{
  GstTensorsConfig config;
  GstElement *dec;
  GstHarness *h;
  gsize data_size;
  gchar *format;

  dec = gst_element_factory_make ("tensor_decoder", NULL);
  ASSERT_TRUE (dec != NULL);
  gst_object_ref_sink (dec);
  g_object_set (dec, "mode", "direct_video", "option1", "BGR", NULL);

  h = gst_harness_new_with_element (dec, "sink", "src");
  gst_object_unref (dec);
  ASSERT_TRUE (h != NULL);

  gst_harness_set_sink_caps_str (h, "video/x-raw");

  _get_decoder_config (&config);
  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));
  data_size = gst_tensors_info_get_size (&config.info, 0);
  EXPECT_EQ (gst_harness_push (h, gst_harness_create_buffer (h, data_size)), GST_FLOW_OK);

  format = _decoder_output_format (h);
  EXPECT_STREQ (format, "BGR");
  g_free (format);

  gst_tensor_parse_dimension ("3:8:8", config.info.info[0].dimension);
  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (&config));
  data_size = gst_tensors_info_get_size (&config.info, 0);
  EXPECT_EQ (gst_harness_push (h, gst_harness_create_buffer (h, data_size)), GST_FLOW_OK);
  EXPECT_EQ (gst_harness_buffers_received (h), 2U);

  format = _decoder_output_format (h);
  EXPECT_STREQ (format, "BGR");
  g_free (format);

  gst_tensors_config_free (&config);
  gst_harness_teardown (h);
}

/**
 * @brief What a tensor_merge test saw arrive at its tensor_sink.
 */
typedef struct {
  guint received; /**< the number of buffers, bumped by the streaming thread */
  gsize size; /**< the size of the last buffer */
  guint8 head[12]; /**< the first bytes of the last buffer */
  guint8 tail[12]; /**< the last bytes of the last buffer */
  gchar error_src[32]; /**< the element an error was posted by, if any */
  GQuark error_domain; /**< the domain of that error */
  gint error_code; /**< the code of that error */
  gchar error_debug[512]; /**< the debug text of that error */
  guint src_caps; /**< CAPS events sent from merge.src, bumped by the streaming thread */
} mergeOutput;

/**
 * @brief Record which element ended the run, so a refusal by something else in
 *        the pipeline cannot stand in for the one the case is about.
 */
static void
_record_merge_message (GstMessage *msg, mergeOutput *out)
{
  const gchar *name = NULL;
  GError *err = NULL;
  gchar *debug = NULL;

  if (msg == NULL || GST_MESSAGE_TYPE (msg) != GST_MESSAGE_ERROR)
    return;

  if (GST_MESSAGE_SRC (msg))
    name = GST_OBJECT_NAME (GST_MESSAGE_SRC (msg));
  g_strlcpy (out->error_src, name ? name : "", sizeof (out->error_src));

  gst_message_parse_error (msg, &err, &debug);
  if (err) {
    out->error_domain = err->domain;
    out->error_code = err->code;
    g_error_free (err);
  }
  g_strlcpy (out->error_debug, debug ? debug : "", sizeof (out->error_debug));
  g_free (debug);
}

/**
 * @brief Count the CAPS events tensor_merge sends downstream.
 */
static GstPadProbeReturn
_count_merge_src_caps (GstPad *pad, GstPadProbeInfo *info, gpointer user_data)
{
  mergeOutput *out = (mergeOutput *) user_data;

  UNUSED (pad);

  if (GST_EVENT_TYPE (GST_PAD_PROBE_INFO_EVENT (info)) == GST_EVENT_CAPS)
    g_atomic_int_inc (&out->src_caps);

  return GST_PAD_PROBE_OK;
}

/**
 * @brief tensor_sink handler recording the merged buffer.
 */
static void
_record_merge_output (GstElement *element, GstBuffer *buffer, gpointer user_data)
{
  mergeOutput *out = (mergeOutput *) user_data;
  GstMapInfo info;

  UNUSED (element);

  if (gst_buffer_map (buffer, &info, GST_MAP_READ)) {
    gsize taken = MIN (info.size, sizeof (out->head));

    out->size = info.size;
    memcpy (out->head, info.data, taken);
    memcpy (out->tail, info.data + info.size - taken, taken);
    gst_buffer_unmap (buffer, &info);
  }

  g_atomic_int_inc (&out->received);
}

/**
 * @brief Run a tensor_merge pipeline until it ends and report what came out.
 * @details The three ways this can end are told apart on purpose: a case that
 *          expects a refusal has to fail, not pass, when the description no
 *          longer builds or when the element hangs instead of refusing.
 * @param[out] out what the tensor_sink named 'sinkx' received
 * @return GST_MESSAGE_EOS or GST_MESSAGE_ERROR as the pipeline posted it,
 *         GST_MESSAGE_ANY if it could not be built, GST_MESSAGE_UNKNOWN if it
 *         posted neither within the time limit
 */
static GstMessageType
_run_merge_pipeline (const gchar *desc, mergeOutput *out)
{
  GstElement *pipeline, *sink;
  GstBus *bus;
  GstMessage *msg;
  GstMessageType type;

  memset (out, 0, sizeof (mergeOutput));

  pipeline = gst_parse_launch (desc, NULL);
  if (pipeline == NULL)
    return GST_MESSAGE_ANY;

  sink = gst_bin_get_by_name (GST_BIN (pipeline), "sinkx");
  if (sink == NULL) {
    gst_object_unref (pipeline);
    return GST_MESSAGE_ANY;
  }
  g_signal_connect (sink, "new-data", G_CALLBACK (_record_merge_output), out);

  setPipelineStateSync (pipeline, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT);

  bus = gst_element_get_bus (pipeline);
  msg = gst_bus_timed_pop_filtered (bus, 10 * GST_SECOND,
      (GstMessageType) (GST_MESSAGE_EOS | GST_MESSAGE_ERROR));
  type = (msg != NULL) ? GST_MESSAGE_TYPE (msg) : GST_MESSAGE_UNKNOWN;
  _record_merge_message (msg, out);
  if (msg)
    gst_message_unref (msg);
  gst_object_unref (bus);

  setPipelineStateSync (pipeline, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT);
  gst_object_unref (sink);
  gst_object_unref (pipeline);

  return type;
}

/**
 * @brief Two identical streams merged along the channel direction.
 * @details The bytes pin the interleave the copy loop performs: one pixel of
 *          the black stream, then one pixel of the white stream.
 */
TEST (testTensorMerge, linearFirstDirection)
{
  mergeOutput out;

  EXPECT_EQ (_run_merge_pipeline ("tensor_merge name=merge mode=linear option=0 ! tensor_sink name=sinkx "
                                  "videotestsrc num-buffers=1 pattern=black ! "
                                  "video/x-raw,format=RGB,width=20,height=20,framerate=30/1 ! tensor_converter ! merge.sink_0 "
                                  "videotestsrc num-buffers=1 pattern=white ! "
                                  "video/x-raw,format=RGB,width=20,height=20,framerate=30/1 ! tensor_converter ! merge.sink_1",
                 &out),
      GST_MESSAGE_EOS);

  EXPECT_EQ (out.received, 1U);
  EXPECT_EQ (out.size, 2400U);
  for (guint i = 0; i < 3; i++) {
    EXPECT_EQ (out.head[i], 0);
    EXPECT_EQ (out.head[i + 3], 255);
  }
}

/**
 * @brief Two streams of different heights merged along the height direction.
 * @details Nothing else in the tree merges streams that differ in the merge
 *          direction with option=2: the existing height cases all carry equal
 *          sizes, so the per-input chunk of that copy loop is never told apart
 *          from input 0's. The bytes at both ends pin the two chunks.
 */
TEST (testTensorMerge, linearThirdDirection)
{
  mergeOutput out;

  EXPECT_EQ (_run_merge_pipeline ("tensor_merge name=merge mode=linear option=2 ! tensor_sink name=sinkx "
                                  "videotestsrc num-buffers=1 pattern=black ! "
                                  "video/x-raw,format=RGB,width=20,height=20,framerate=30/1 ! tensor_converter ! merge.sink_0 "
                                  "videotestsrc num-buffers=1 pattern=white ! "
                                  "video/x-raw,format=RGB,width=20,height=10,framerate=30/1 ! tensor_converter ! merge.sink_1",
                 &out),
      GST_MESSAGE_EOS);

  EXPECT_EQ (out.received, 1U);
  EXPECT_EQ (out.size, (gsize) (3 * 20 * 30));
  for (guint i = 0; i < sizeof (out.head); i++) {
    EXPECT_EQ (out.head[i], 0);
    EXPECT_EQ (out.tail[i], 255);
  }
}

/**
 * @brief An input whose other dimensions differ is refused.
 * @details The copy loop walks every input with the dimensions of input 0, so
 *          a smaller input is read past its end and the output, sized from the
 *          input sizes, is written past its end (1200 B read from 300 B, 2400 B
 *          written into 1500 B). The mismatch used to be reported and ignored.
 */
TEST (testTensorMerge, dimensionMismatch_n)
{
  mergeOutput out;

  EXPECT_EQ (_run_merge_pipeline ("tensor_merge name=merge mode=linear option=0 ! tensor_sink name=sinkx "
                                  "videotestsrc num-buffers=1 ! "
                                  "video/x-raw,format=RGB,width=20,height=20,framerate=30/1 ! tensor_converter ! merge.sink_0 "
                                  "videotestsrc num-buffers=1 ! "
                                  "video/x-raw,format=RGB,width=10,height=10,framerate=30/1 ! tensor_converter ! merge.sink_1",
                 &out),
      GST_MESSAGE_ERROR);

  EXPECT_STREQ (out.error_src, "merge");
  EXPECT_EQ (out.error_domain, (GQuark) GST_CORE_ERROR);
  EXPECT_EQ (out.error_code, GST_CORE_ERROR_NEGOTIATION);
  EXPECT_EQ (out.received, 0U);
}

/**
 * @brief An input of another type is refused.
 * @details The element size of input 0 decides the stride for every input, so
 *          a float32 input 0 makes the loop read four times the uint8 input.
 */
TEST (testTensorMerge, typeMismatch_n)
{
  mergeOutput out;

  EXPECT_EQ (_run_merge_pipeline (
                 "tensor_merge name=merge mode=linear option=0 ! tensor_sink name=sinkx "
                 "videotestsrc num-buffers=1 ! "
                 "video/x-raw,format=RGB,width=20,height=20,framerate=30/1 ! tensor_converter ! "
                 "tensor_transform mode=typecast option=float32 ! merge.sink_0 "
                 "videotestsrc num-buffers=1 ! "
                 "video/x-raw,format=RGB,width=20,height=20,framerate=30/1 ! tensor_converter ! merge.sink_1",
                 &out),
      GST_MESSAGE_ERROR);

  EXPECT_STREQ (out.error_src, "merge");
  EXPECT_EQ (out.error_domain, (GQuark) GST_CORE_ERROR);
  EXPECT_EQ (out.error_code, GST_CORE_ERROR_NEGOTIATION);
  EXPECT_EQ (out.received, 0U);
}

/**
 * @brief A sink pad that renegotiates to another dimension is refused.
 * @details The element negotiates its source caps once and never looks at a
 *          later caps event, so the check that compares the inputs with each
 *          other runs only on the first buffer. The copy still strides input 1
 *          with the dimensions of input 0 afterwards, which is the same
 *          overrun by another route.
 */
TEST (testTensorMerge, renegotiatedDimension_n)
{
  mergeOutput out;

  EXPECT_EQ (_run_merge_pipeline (
                 "tensor_merge name=merge mode=linear option=0 ! tensor_sink name=sinkx "
                 "videotestsrc num-buffers=4 ! "
                 "video/x-raw,format=RGB,width=20,height=20,framerate=30/1 ! tensor_converter ! merge.sink_0 "
                 "concat name=c ! merge.sink_1 "
                 "videotestsrc num-buffers=2 ! "
                 "video/x-raw,format=RGB,width=20,height=20,framerate=30/1 ! tensor_converter ! c. "
                 "videotestsrc num-buffers=2 ! "
                 "video/x-raw,format=RGB,width=10,height=10,framerate=30/1 ! tensor_converter ! c.",
                 &out),
      GST_MESSAGE_ERROR);

  EXPECT_STREQ (out.error_src, "merge");
  EXPECT_EQ (out.error_domain, (GQuark) GST_STREAM_ERROR);
  EXPECT_EQ (out.error_code, GST_STREAM_ERROR_WRONG_TYPE);
  /* the two 20x20 buffers concat hands over first are merged, the third is not */
  EXPECT_EQ (out.received, 2U);
  EXPECT_EQ (out.size, 2400U);
}

/**
 * @brief Feed two appsrc buffers of a chosen size into tensor_merge.
 * @details appsrc lets the caps and the memory disagree, which no in-tree
 *          source does. Each buffer is pushed with the caps of the dimension
 *          given for it, so the element sees a self-consistent stream.
 * @param[out] out what the tensor_sink named 'sinkx' received, and how many
 *                 CAPS events left the source pad of tensor_merge
 * @return GST_MESSAGE_EOS or GST_MESSAGE_ERROR as the pipeline posted it,
 *         GST_MESSAGE_UNKNOWN if it posted neither within the time limit
 */
static GstMessageType
_run_merge_appsrc (const gchar *option, const gchar *dim0, gsize size0,
    const gchar *dim1, gsize size1, mergeOutput *out)
{
  GstElement *pipeline, *src[2], *sink, *merge;
  GstPad *merge_src;
  GstTensorsConfig config;
  GstBus *bus;
  GstMessage *msg;
  GstFlowReturn ret;
  GstMessageType type;
  const gchar *dim[2] = { dim0, dim1 };
  gsize size[2] = { size0, size1 };
  gchar *desc;
  guint i;

  memset (out, 0, sizeof (mergeOutput));

  desc = g_strdup_printf ("tensor_merge name=merge mode=linear option=%s ! "
                          "tensor_sink name=sinkx "
                          "appsrc name=src0 ! merge.sink_0 appsrc name=src1 ! merge.sink_1",
      option);
  pipeline = gst_parse_launch (desc, NULL);
  g_free (desc);
  if (pipeline == NULL)
    return GST_MESSAGE_ANY;

  sink = gst_bin_get_by_name (GST_BIN (pipeline), "sinkx");
  if (sink == NULL) {
    gst_object_unref (pipeline);
    return GST_MESSAGE_ANY;
  }
  g_signal_connect (sink, "new-data", G_CALLBACK (_record_merge_output), out);

  merge = gst_bin_get_by_name (GST_BIN (pipeline), "merge");
  merge_src = gst_element_get_static_pad (merge, "src");
  gst_pad_add_probe (merge_src, GST_PAD_PROBE_TYPE_EVENT_DOWNSTREAM,
      _count_merge_src_caps, out, NULL);
  gst_object_unref (merge_src);
  gst_object_unref (merge);

  for (i = 0; i < 2; i++) {
    gchar *name = g_strdup_printf ("src%u", i);
    GstCaps *caps;

    src[i] = gst_bin_get_by_name (GST_BIN (pipeline), name);
    g_free (name);

    gst_tensors_config_init (&config);
    config.info.num_tensors = 1;
    config.info.info[0].type = _NNS_UINT8;
    gst_tensor_parse_dimension (dim[i], config.info.info[0].dimension);
    config.rate_n = 30;
    config.rate_d = 1;
    caps = gst_tensor_caps_from_config (&config);
    g_object_set (src[i], "caps", caps, NULL);
    gst_caps_unref (caps);
    gst_tensors_config_free (&config);
  }

  /* the sink prerolls on a merged buffer, so it may never reach PLAYING */
  gst_element_set_state (pipeline, GST_STATE_PLAYING);

  for (i = 0; i < 2; i++) {
    /* zeroed: append_memory() sniffs a meta header from the first bytes */
    GstBuffer *buf = gst_buffer_new_allocate (NULL, size[i], NULL);

    gst_buffer_memset (buf, 0, 0, size[i]);
    /* the push-buffer action signal is transfer-none, unlike the C entry point */
    g_signal_emit_by_name (src[i], "push-buffer", buf, &ret);
    gst_buffer_unref (buf);
    if (ret != GST_FLOW_OK)
      break;
  }

  bus = gst_element_get_bus (pipeline);
  msg = gst_bus_timed_pop_filtered (bus, 10 * GST_SECOND,
      (GstMessageType) (GST_MESSAGE_EOS | GST_MESSAGE_ERROR));
  type = (msg != NULL) ? GST_MESSAGE_TYPE (msg) : GST_MESSAGE_UNKNOWN;
  _record_merge_message (msg, out);
  if (msg)
    gst_message_unref (msg);
  gst_object_unref (bus);

  gst_element_set_state (pipeline, GST_STATE_NULL);
  gst_object_unref (sink);
  gst_object_unref (src[1]);
  gst_object_unref (src[0]);
  gst_object_unref (pipeline);

  return type;
}

/**
 * @brief A buffer smaller than the tensor its caps declare is refused.
 * @details The dimensions agree here, so nothing at negotiation time can see
 *          it; only the incoming memory tells the element the copy would run
 *          past the end. Every direction is tried because the copy bounds are
 *          written out once per direction, and so is the size they have to
 *          agree with.
 */
TEST (testTensorMerge, undersizedMemory_n)
{
  mergeOutput out;

  for (const gchar *option : { "0", "1", "2", "3" }) {
    EXPECT_EQ (_run_merge_appsrc (option, "3:20:20:1", 3 * 20 * 20, "3:20:20:1",
                   3 * 10 * 10, &out),
        GST_MESSAGE_ERROR)
        << "option=" << option;
    EXPECT_STREQ (out.error_src, "merge") << "option=" << option;
    EXPECT_EQ (out.error_domain, (GQuark) GST_STREAM_ERROR) << "option=" << option;
    EXPECT_EQ (out.error_code, GST_STREAM_ERROR_WRONG_TYPE) << "option=" << option;
    EXPECT_EQ (out.received, 0U) << "option=" << option;
  }
}

/**
 * @brief An abbreviated shape still refuses an undersized input buffer.
 * @details Missing trailing dimensions mean one; they do not relax the
 *          byte-size check in the batch direction.
 */
TEST (testTensorMerge, lowerRankUndersizedMemory_n)
{
  mergeOutput out;

  EXPECT_EQ (_run_merge_appsrc ("3", "3:4:4:1", 3 * 4 * 4, "3:4:4", 3 * 4 * 4 - 1, &out),
      GST_MESSAGE_ERROR);
  EXPECT_STREQ (out.error_src, "merge");
  EXPECT_EQ (out.error_domain, (GQuark) GST_STREAM_ERROR);
  EXPECT_EQ (out.error_code, GST_STREAM_ERROR_WRONG_TYPE);
  EXPECT_EQ (out.received, 0U);
}

/**
 * @brief Unit dimensions above the fourth do not stop a merge in any direction.
 */
TEST (testTensorMerge, unitDimensionsAboveFourth)
{
  mergeOutput out;

  for (const gchar *option : { "0", "1", "2", "3" }) {
    g_autofree gchar *desc = g_strdup_printf (
        "tensor_merge name=merge mode=linear option=%s ! tensor_sink name=sinkx "
        "videotestsrc num-buffers=1 ! "
        "video/x-raw,format=RGB,width=4,height=4,framerate=30/1 ! tensor_converter ! "
        "other/tensors,format=static,num_tensors=1,dimensions=3:4:4:1:1 ! merge.sink_0 "
        "videotestsrc num-buffers=1 ! "
        "video/x-raw,format=RGB,width=4,height=4,framerate=30/1 ! tensor_converter ! "
        "other/tensors,format=static,num_tensors=1,dimensions=3:4:4:1:1 ! merge.sink_1",
        option);

    EXPECT_EQ (_run_merge_pipeline (desc, &out), GST_MESSAGE_EOS) << "option=" << option;
    EXPECT_EQ (out.received, 1U) << "option=" << option;
    EXPECT_EQ (out.size, 2U * 3 * 4 * 4) << "option=" << option;
  }
}

/**
 * @brief A tensor with a dimension above the fourth is refused while the
 *        source caps are negotiated, not later by the copy in any direction.
 */
TEST (testTensorMerge, dimensionAboveFourth_n)
{
  mergeOutput out;

  for (const gchar *dim : { "3:4:4:1:2", "3:4:4:1:1:2" }) {
    for (const gchar *option : { "0", "1", "2", "3" }) {
      EXPECT_EQ (_run_merge_appsrc (option, dim, 2 * 3 * 4 * 4, dim, 2 * 3 * 4 * 4, &out),
          GST_MESSAGE_ERROR)
          << dim << " option=" << option;
      EXPECT_STREQ (out.error_src, "merge") << dim << " option=" << option;
      EXPECT_EQ (out.error_domain, (GQuark) GST_CORE_ERROR) << dim << " option=" << option;
      EXPECT_EQ (out.error_code, GST_CORE_ERROR_NEGOTIATION) << dim << " option=" << option;
      EXPECT_EQ (out.received, 0U) << dim << " option=" << option;
      EXPECT_EQ (out.src_caps, 0U) << dim << " option=" << option;
    }
  }
}

/**
 * @brief A dimension above the fourth is found on an input after the first.
 * @details Input 0 is fine, so the refusal has to come from the scan over
 *          every input and name input 1, not from comparing it with input 0.
 */
TEST (testTensorMerge, laterInputAboveFourth_n)
{
  mergeOutput out;

  for (const gchar *option : { "0", "1", "2", "3" }) {
    EXPECT_EQ (_run_merge_appsrc (option, "3:4:4:1:1", 3 * 4 * 4, "3:4:4:1:2",
                   2 * 3 * 4 * 4, &out),
        GST_MESSAGE_ERROR)
        << "option=" << option;
    EXPECT_STREQ (out.error_src, "merge") << "option=" << option;
    EXPECT_EQ (out.error_domain, (GQuark) GST_CORE_ERROR) << "option=" << option;
    EXPECT_EQ (out.error_code, GST_CORE_ERROR_NEGOTIATION) << "option=" << option;
    EXPECT_NE (strstr (out.error_debug, "dimension index 4 of the input 1 is 2,"), nullptr)
        << "option=" << option << " debug=" << out.error_debug;
    EXPECT_EQ (out.received, 0U) << "option=" << option;
    EXPECT_EQ (out.src_caps, 0U) << "option=" << option;
  }
}

/**
 * @brief A mode the element does not know is refused by the element itself.
 * @details The source caps cannot be built without a mode, and the reason has
 *          to come from here: the flow error alone only makes the source post
 *          a generic stream error, which says nothing about what is wrong.
 */
TEST (testTensorMerge, unknownMode_n)
{
  mergeOutput out;

  EXPECT_EQ (_run_merge_pipeline ("tensor_merge name=merge mode=nosuchmode ! tensor_sink name=sinkx "
                                  "videotestsrc num-buffers=1 ! "
                                  "video/x-raw,format=RGB,width=20,height=20,framerate=30/1 ! tensor_converter ! merge.sink_0",
                 &out),
      GST_MESSAGE_ERROR);

  EXPECT_STREQ (out.error_src, "merge");
  EXPECT_EQ (out.error_domain, (GQuark) GST_CORE_ERROR);
  EXPECT_EQ (out.error_code, GST_CORE_ERROR_NEGOTIATION);
  EXPECT_EQ (out.received, 0U);
}

/**
 * @brief Count tensor_sink's emitted new-data signals.
 */
static void
_count_sink_rate_signal (GstElement *, GstBuffer *, guint *count)
{
  ++*count;
}

/**
 * @brief Assert signal counts before and at successive rate boundaries.
 */
static void
_check_sink_signal_rate (guint rate, GstClockTime early, GstClockTime interval)
{
  guint count = 0;
  GstHarness *h = gst_harness_new_with_padnames ("tensor_sink", "sink", NULL);
  ASSERT_NE (h, nullptr);

  gst_harness_use_testclock (h);
  g_object_set (h->element, "signal-rate", rate, "emit-signal", TRUE, "sync",
      FALSE, "async", FALSE, NULL);
  g_signal_connect (h->element, "new-data", G_CALLBACK (_count_sink_rate_signal), &count);
  gst_harness_set_src_caps_str (h,
      "other/tensor,dimension=(string)1:1:1:1,type=(string)uint8,framerate=(fraction)0/1");
  gst_harness_play (h);

  const GstClockTime times[] = { 0, early, interval, interval + early, 2 * interval };
  const guint expected[] = { 1, 1, 2, 2, 3 };
  for (guint i = 0; i < G_N_ELEMENTS (times); ++i) {
    EXPECT_TRUE (gst_harness_set_time (h, times[i]));
    EXPECT_EQ (gst_harness_push (h, gst_buffer_new_allocate (NULL, 1, NULL)), GST_FLOW_OK);
    EXPECT_EQ (count, expected[i]) << "buffer " << i;
  }

  gst_harness_teardown (h);
}

/**
 * @brief 400 Hz needs 2.5 ms, so a buffer at 2 ms must not signal.
 */
TEST (tensorSinkSignalRate, respectsSubMillisecondInterval)
{
  _check_sink_signal_rate (400, 2 * GST_MSECOND, 2500 * GST_USECOND);
}

/**
 * @brief 300 Hz needs 3333334 ns, so even 3333333 ns is too early.
 */
TEST (tensorSinkSignalRate, roundsFractionalNanosecondUp)
{
  _check_sink_signal_rate (300, 3333333, 3333334);
}

/**
 * @brief Main function for unit test.
 */
int
main (int argc, char **argv)
{
  int ret = -1;
  try {
    testing::InitGoogleTest (&argc, argv);
  } catch (...) {
    g_warning ("catch 'testing::internal::<unnamed>::ClassUniqueToAlwaysTrue'");
  }

  gst_init (&argc, &argv);

  try {
    ret = RUN_ALL_TESTS ();
  } catch (...) {
    g_warning ("catch `testing::internal::GoogleTestFailureException`");
  }

  return ret;
}
