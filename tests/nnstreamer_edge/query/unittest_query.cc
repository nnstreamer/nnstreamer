/**
 * @file        unittest_query.cc
 * @date        27 Aug 2021
 * @brief       Unit test for tensor_query
 * @see         https://github.com/nnstreamer/nnstreamer
 * @author      Gichan Jang <gichan2.jang@samsung.com>
 * @bug         No known bugs
 */

#include <gtest/gtest.h>
#include <fcntl.h>
#include <glib.h>
#include <glib/gstdio.h>
#include <gst/app/gstappsrc.h>
#include <gst/gst.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <tensor_common.h>
#include <unistd.h>
#include <unittest_util.h>
#include "../gst/nnstreamer/tensor_query/tensor_query_client.h"
#include "../gst/nnstreamer/tensor_query/tensor_query_common.h"

static const char *CUSTOM_LIB_PATH = "./libnnstreamer-edge-custom-test.so";

/**
 * @brief Test for tensor_query_server get and set properties
 */
TEST (tensorQuery, serverProperties0)
{
  gchar *pipeline;
  GstElement *gstpipe;
  GstElement *srv_handle;
  gint int_val;
  guint uint_val;
  gchar *str_val;
  guint src_port;

  src_port = get_available_port ();

  /* Create a nnstreamer pipeline */
  pipeline = g_strdup_printf ("tensor_query_serversrc host=127.0.0.1 name=serversrc port=%u ! "
                              "other/tensors,num_tensors=1,dimensions=3:300:300:1,types=uint8 ! "
                              "tensor_query_serversink name=serversink",
      src_port);
  gstpipe = gst_parse_launch (pipeline, NULL);
  EXPECT_NE (gstpipe, nullptr);

  /* Get properties of query server source */
  srv_handle = gst_bin_get_by_name (GST_BIN (gstpipe), "serversrc");
  EXPECT_NE (srv_handle, nullptr);

  g_object_get (srv_handle, "host", &str_val, NULL);
  EXPECT_STREQ ("127.0.0.1", str_val);
  g_free (str_val);

  g_object_get (srv_handle, "port", &uint_val, NULL);
  EXPECT_EQ (src_port, uint_val);

  g_object_get (srv_handle, "connect-type", &int_val, NULL);
  EXPECT_EQ (0, int_val);

  g_object_get (srv_handle, "timeout", &uint_val, NULL);
  EXPECT_EQ (10U, uint_val);

  /* Set properties of query server source */
  g_object_set (srv_handle, "host", "127.0.0.2", NULL);
  g_object_get (srv_handle, "host", &str_val, NULL);
  EXPECT_STREQ ("127.0.0.2", str_val);
  g_free (str_val);

  g_object_set (srv_handle, "port", 5001U, NULL);
  g_object_get (srv_handle, "port", &uint_val, NULL);
  EXPECT_EQ (5001U, uint_val);

  g_object_set (srv_handle, "dest-host", "127.0.0.2", NULL);
  g_object_get (srv_handle, "dest-host", &str_val, NULL);
  EXPECT_STREQ ("127.0.0.2", str_val);
  g_free (str_val);

  g_object_set (srv_handle, "dest-port", 5001U, NULL);
  g_object_get (srv_handle, "dest-port", &uint_val, NULL);
  EXPECT_EQ (5001U, uint_val);

  g_object_set (srv_handle, "connect-type", 0, NULL);
  g_object_get (srv_handle, "connect-type", &int_val, NULL);
  EXPECT_EQ (0, int_val);


  g_object_set (srv_handle, "timeout", 20U, NULL);
  g_object_get (srv_handle, "timeout", &uint_val, NULL);
  EXPECT_EQ (20U, uint_val);

  g_object_set (srv_handle, "topic", "TEMP_TEST_TOPIC", NULL);
  g_object_get (srv_handle, "topic", &str_val, NULL);
  EXPECT_STREQ ("TEMP_TEST_TOPIC", str_val);
  g_free (str_val);

  g_object_set (srv_handle, "id", 12345U, NULL);
  g_object_get (srv_handle, "id", &uint_val, NULL);
  EXPECT_EQ (12345U, uint_val);

  gst_object_unref (srv_handle);

  /* Get properties of query server sink */
  srv_handle = gst_bin_get_by_name (GST_BIN (gstpipe), "serversink");
  EXPECT_NE (srv_handle, nullptr);

  g_object_get (srv_handle, "connect-type", &int_val, NULL);
  EXPECT_EQ (0, int_val);

  g_object_get (srv_handle, "timeout", &uint_val, NULL);
  EXPECT_EQ (10U, uint_val);

  g_object_set (srv_handle, "connect-type", 0, NULL);
  g_object_get (srv_handle, "connect-type", &int_val, NULL);
  EXPECT_EQ (0, int_val);

  g_object_set (srv_handle, "timeout", 20U, NULL);
  g_object_get (srv_handle, "timeout", &uint_val, NULL);
  EXPECT_EQ (20U, uint_val);

  g_object_set (srv_handle, "id", 12345U, NULL);
  g_object_get (srv_handle, "id", &uint_val, NULL);
  EXPECT_EQ (12345U, uint_val);

  g_object_set (srv_handle, "limit", 10, NULL);
  g_object_get (srv_handle, "limit", &int_val, NULL);
  EXPECT_EQ (10, int_val);

  gst_object_unref (srv_handle);
  gst_object_unref (gstpipe);
  g_free (pipeline);
}

/**
 * @brief Test for tensor_query_server with invalid host name.
 */
TEST (tensorQuery, serverProperties2_n)
{
  gchar *pipeline;
  GstElement *gstpipe;
  guint src_port;

  src_port = get_available_port ();

  /* Create a nnstreamer pipeline */
  pipeline = g_strdup_printf ("tensor_query_serversrc name=serversrc host=f.a.i.l port=%u ! "
                              "other/tensors,num_tensors=1,dimensions=3:300:300:1,types=uint8 ! "
                              "tensor_query_serversink sync=false async=false",
      src_port);
  gstpipe = gst_parse_launch (pipeline, NULL);
  EXPECT_NE (gstpipe, nullptr);

  EXPECT_NE (setPipelineStateSync (gstpipe, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT), 0);

  EXPECT_EQ (setPipelineStateSync (gstpipe, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT), 0);
  gst_object_unref (gstpipe);
  g_free (pipeline);
}

/**
 * @brief Test for tensor_query_server run.
 */
TEST (tensorQuery, serverRun)
{
  gchar *pipeline;
  GstElement *gstpipe;
  guint src_port;

  src_port = get_available_port ();

  /* Create a nnstreamer pipeline */
  pipeline = g_strdup_printf ("tensor_query_serversrc name=serversrc host=127.0.0.1 port=%u ! "
                              "other/tensors,num_tensors=1,dimensions=3:300:300:1,types=uint8 ! "
                              "tensor_query_serversink sync=false async=false",
      src_port);
  gstpipe = gst_parse_launch (pipeline, NULL);
  EXPECT_NE (gstpipe, nullptr);

  EXPECT_EQ (setPipelineStateSync (gstpipe, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT), 0);
  EXPECT_EQ (setPipelineStateSync (gstpipe, GST_STATE_PAUSED, UNITTEST_STATECHANGE_TIMEOUT), 0);
  EXPECT_EQ (setPipelineStateSync (gstpipe, GST_STATE_READY, UNITTEST_STATECHANGE_TIMEOUT), 0);
  EXPECT_EQ (setPipelineStateSync (gstpipe, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT), 0);
  EXPECT_EQ (setPipelineStateSync (gstpipe, GST_STATE_READY, UNITTEST_STATECHANGE_TIMEOUT), 0);
  EXPECT_EQ (setPipelineStateSync (gstpipe, GST_STATE_PAUSED, UNITTEST_STATECHANGE_TIMEOUT), 0);
  EXPECT_EQ (setPipelineStateSync (gstpipe, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT), 0);
  EXPECT_EQ (setPipelineStateSync (gstpipe, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT), 0);
  EXPECT_EQ (setPipelineStateSync (gstpipe, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT), 0);
  EXPECT_EQ (setPipelineStateSync (gstpipe, GST_STATE_READY, UNITTEST_STATECHANGE_TIMEOUT), 0);
  EXPECT_EQ (setPipelineStateSync (gstpipe, GST_STATE_PAUSED, UNITTEST_STATECHANGE_TIMEOUT), 0);
  EXPECT_EQ (setPipelineStateSync (gstpipe, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT), 0);

  gst_object_unref (gstpipe);
  g_free (pipeline);
}

/**
 * @brief A query server with connect-type HYBRID fails to play without a broker, and stopping
 *        it releases the handle: a TCP server of the same id would otherwise reuse it and fail.
 */
TEST (tensorQuery, serverHybridWithoutBroker_n)
{
  gchar *pipeline;
  GstElement *gstpipe;
  GstElement *serversrc;
  GstElement *serversink;
  GstState state;
  int i;

  pipeline = g_strdup_printf (
      "tensor_query_serversrc name=serversrc id=5184 port=0 connect-type=HYBRID "
      "dest-host=127.0.0.1 dest-port=%u topic=hybridTopic ! "
      "other/tensors,num_tensors=1,dimensions=3:300:300:1,types=uint8 ! "
      "tensor_query_serversink name=serversink id=5184 connect-type=HYBRID "
      "sync=false async=false",
      get_available_port ());
  gstpipe = gst_parse_launch (pipeline, NULL);
  ASSERT_NE (gstpipe, nullptr);
  serversrc = gst_bin_get_by_name (GST_BIN (gstpipe), "serversrc");
  ASSERT_NE (serversrc, nullptr);
  serversink = gst_bin_get_by_name (GST_BIN (gstpipe), "serversink");
  ASSERT_NE (serversink, nullptr);

  /* Starting again after the failure must fail the same way. */
  for (i = 0; i < 2; i++) {
    EXPECT_NE (setPipelineStateSync (gstpipe, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT), 0);

    /* tensor_query_serversrc starts its edge handle on PAUSED to PLAYING. */
    gst_element_get_state (serversrc, &state, nullptr, 0);
    EXPECT_EQ (state, GST_STATE_PAUSED);

    EXPECT_EQ (setPipelineStateSync (gstpipe, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT), 0);
  }

  gst_util_set_object_arg (G_OBJECT (serversrc), "connect-type", "TCP");
  gst_util_set_object_arg (G_OBJECT (serversink), "connect-type", "TCP");
  EXPECT_EQ (setPipelineStateSync (gstpipe, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT), 0);
  EXPECT_EQ (setPipelineStateSync (gstpipe, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT), 0);

  gst_object_unref (serversink);
  gst_object_unref (serversrc);
  gst_object_unref (gstpipe);
  g_free (pipeline);
}

/**
 * @brief Run tensor query client without server
 */
TEST (tensorQuery, clientAlone_n)
{
  gchar *pipeline;
  GstElement *gstpipe;

  /* Create a query client pipeline */
  pipeline = g_strdup_printf ("videotestsrc ! videoconvert ! videoscale ! video/x-raw,width=300,height=300,format=RGB !"
                              "tensor_converter ! tensor_query_client ! tensor_sink");
  gstpipe = gst_parse_launch (pipeline, NULL);
  EXPECT_NE (gstpipe, nullptr);

  EXPECT_NE (setPipelineStateSync (gstpipe, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT), 0);

  EXPECT_EQ (setPipelineStateSync (gstpipe, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT), 0);
  gst_object_unref (gstpipe);
  g_free (pipeline);
}


/**
 * @brief Test for tensor_query_server custom connection
 */
TEST (tensorQuery, serverCustomNormal)
{
  /** @todo TDD: Enable this test later. */
  GTEST_SKIP ();

  gchar *pipeline = nullptr;
  GstElement *gstpipe = nullptr;
  guint src_port;

  src_port = get_available_port ();

  /* Create a nnstreamer pipeline */
  pipeline = g_strdup_printf (
      "tensor_query_serversrc connect-type=CUSTOM custom-lib=%s name=serversrc port=%u ! "
      "other/tensors,num_tensors=1,dimensions=3:300:300:1,types=uint8 ! "
      "tensor_query_serversink connect-type=CUSTOM custom-lib=%s name=serversink",
      CUSTOM_LIB_PATH, src_port, CUSTOM_LIB_PATH);
  gstpipe = gst_parse_launch (pipeline, nullptr);
  EXPECT_NE (gstpipe, nullptr);


  EXPECT_EQ (setPipelineStateSync (gstpipe, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT), 0);
  g_usleep (1000000);

  EXPECT_EQ (setPipelineStateSync (gstpipe, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT), 0);
  g_usleep (100000);

  gst_object_unref (gstpipe);
  g_free (pipeline);
}

/**
 * @brief Test for tensor_query_server custom connection with invalid property.
 */
TEST (tensorQuery, serverCustomInvalidProp_n)
{
  /** @todo TDD: Enable this test later. */
  GTEST_SKIP ();

  gchar *pipeline = nullptr;
  GstElement *gstpipe = nullptr;
  guint src_port;

  src_port = get_available_port ();

  /* Create a nnstreamer pipeline */
  pipeline = g_strdup_printf (
      "tensor_query_serversrc connect-type=CUSTOM name=serversrc port=%u ! "
      "other/tensors,num_tensors=1,dimensions=3:300:300:1,types=uint8 ! "
      "tensor_query_serversink connect-type=CUSTOM custom-lib=%s name=serversink",
      src_port, CUSTOM_LIB_PATH);
  gstpipe = gst_parse_launch (pipeline, nullptr);
  EXPECT_NE (gstpipe, nullptr);


  EXPECT_NE (setPipelineStateSync (gstpipe, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT), 0);
  g_usleep (1000000);

  gst_object_unref (gstpipe);
  g_free (pipeline);
}

/**
 * @brief Test for tensor_query_server custom connection with invalid property.
 */
TEST (tensorQuery, serverCustomInvalidProp2_n)
{
  /** @todo TDD: Enable this test later. */
  GTEST_SKIP ();

  gchar *pipeline = nullptr;
  GstElement *gstpipe = nullptr;
  guint src_port = 0;

  src_port = get_available_port ();

  /* Create a nnstreamer pipeline */
  pipeline = g_strdup_printf (
      "tensor_query_serversrc connect-type=CUSTOM custom-lib=%s name=serversrc port=%u ! "
      "other/tensors,num_tensors=1,dimensions=3:300:300:1,types=uint8 ! "
      "tensor_query_serversink connect-type=CUSTOM  name=serversink",
      CUSTOM_LIB_PATH, src_port);
  gstpipe = gst_parse_launch (pipeline, nullptr);
  EXPECT_NE (gstpipe, nullptr);


  EXPECT_NE (setPipelineStateSync (gstpipe, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT), 0);
  g_usleep (1000000);

  gst_object_unref (gstpipe);
  g_free (pipeline);
}

/**
 * @brief Test for tensor_query_server custom connection with invalid property.
 */
TEST (tensorQuery, serverCustomInvalidProp3_n)
{
  /** @todo TDD: Enable this test later. */
  GTEST_SKIP ();

  gchar *pipeline = nullptr;
  GstElement *gstpipe = nullptr;
  guint src_port = 0;

  src_port = get_available_port ();

  /* Create a nnstreamer pipeline */
  pipeline = g_strdup_printf (
      "tensor_query_serversrc connect-type=CUSTOM custom-lib=INVALID.so name=serversrc port=%u ! "
      "other/tensors,num_tensors=1,dimensions=3:300:300:1,types=uint8 ! "
      "tensor_query_serversink connect-type=CUSTOM custom-lib=%s name=serversink",
      src_port, CUSTOM_LIB_PATH);
  gstpipe = gst_parse_launch (pipeline, nullptr);
  EXPECT_NE (gstpipe, nullptr);


  EXPECT_NE (setPipelineStateSync (gstpipe, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT), 0);
  g_usleep (1000000);

  gst_object_unref (gstpipe);
  g_free (pipeline);
}

/**
 * @brief Test for tensor_query_server custom connection with invalid property.
 */
TEST (tensorQuery, serverCustomInvalidProp4_n)
{
  /** @todo TDD: Enable this test later. */
  GTEST_SKIP ();

  gchar *pipeline = nullptr;
  GstElement *gstpipe = nullptr;
  guint src_port = 0;

  src_port = get_available_port ();

  /* Create a nnstreamer pipeline */
  pipeline = g_strdup_printf (
      "tensor_query_serversrc connect-type=CUSTOM custom-lib=%s name=serversrc port=%u ! "
      "other/tensors,num_tensors=1,dimensions=3:300:300:1,types=uint8 ! "
      "tensor_query_serversink connect-type=CUSTOM custom-lib=INVALID.so name=serversink",
      CUSTOM_LIB_PATH, src_port);
  gstpipe = gst_parse_launch (pipeline, nullptr);
  EXPECT_NE (gstpipe, nullptr);

  EXPECT_NE (setPipelineStateSync (gstpipe, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT), 0);
  g_usleep (1000000);

  gst_object_unref (gstpipe);
  g_free (pipeline);
}

/**
 * @brief Test for tensor_query_client custom connection
 */
TEST (tensorQuery, customClientNormal)
{
  /** @todo TDD: Enable this test later. */
  GTEST_SKIP ();

  gchar *pipeline = nullptr;
  GstElement *gstpipe = nullptr;

  /* Create a query client pipeline */
  pipeline = g_strdup_printf ("videotestsrc ! videoconvert ! videoscale ! video/x-raw,width=300,height=300,format=RGB !"
                              "tensor_converter ! tensor_query_client connect-type=CUSTOM custom-lib=%s "
                              "name=client connect-type=TCP ! tensor_sink",
      CUSTOM_LIB_PATH);
  gstpipe = gst_parse_launch (pipeline, nullptr);
  EXPECT_NE (gstpipe, nullptr);

  EXPECT_EQ (setPipelineStateSync (gstpipe, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT), 0);
  g_usleep (1000000);

  EXPECT_EQ (setPipelineStateSync (gstpipe, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT), 0);
  g_usleep (100000);

  gst_object_unref (gstpipe);
  g_free (pipeline);
}

/**
 * @brief Test for tensor_query_client custom connection with invalid property.
 */
TEST (tensorQuery, customClientInvalidProp_n)
{
  /** @todo TDD: Enable this test later. */
  GTEST_SKIP ();

  gchar *pipeline = nullptr;
  GstElement *gstpipe = nullptr;

  /* Create a query client pipeline */
  pipeline = g_strdup_printf ("videotestsrc ! videoconvert ! videoscale ! video/x-raw,width=300,height=300,format=RGB !"
                              "tensor_converter ! tensor_query_client connect-type=CUSTOM "
                              "name=client connect-type=TCP ! tensor_sink");
  gstpipe = gst_parse_launch (pipeline, nullptr);
  EXPECT_NE (gstpipe, nullptr);

  EXPECT_NE (setPipelineStateSync (gstpipe, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT), 0);
  g_usleep (1000000);

  gst_object_unref (gstpipe);
  g_free (pipeline);
}

/**
 * @brief Test for tensor_query_client custom connection with invalid property.
 */
TEST (tensorQuery, customClientInvalidProp2_n)
{
  /** @todo TDD: Enable this test later. */
  GTEST_SKIP ();

  gchar *pipeline = nullptr;
  GstElement *gstpipe = nullptr;

  /* Create a query client pipeline */
  pipeline = g_strdup_printf (
      "videotestsrc ! videoconvert ! videoscale ! video/x-raw,width=300,height=300,format=RGB !"
      "tensor_converter ! tensor_query_client connect-type=CUSTOM custom-lib=INVALID.so "
      "name=client connect-type=TCP ! tensor_sink");
  gstpipe = gst_parse_launch (pipeline, nullptr);
  EXPECT_NE (gstpipe, nullptr);

  EXPECT_NE (setPipelineStateSync (gstpipe, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT), 0);
  g_usleep (1000000);

  gst_object_unref (gstpipe);
  g_free (pipeline);
}

/**
 * @brief Create edge data holding zero-filled memories of the given sizes.
 */
static nns_edge_data_h
_make_edge_data (const gsize *sizes, guint num)
{
  nns_edge_data_h data_h = nullptr;
  guint i;

  if (nns_edge_data_create (&data_h) != NNS_EDGE_ERROR_NONE)
    return nullptr;

  for (i = 0; i < num; i++)
    nns_edge_data_add (data_h, g_malloc0 (sizes[i]), sizes[i], g_free);

  return data_h;
}

/**
 * @brief Add a uint8 tensor memory with a tensor-meta header to the edge data.
 * @param extra The number of bytes to add to (or, if negative, cut from) the data described by the header.
 */
static void
_add_meta_memory (nns_edge_data_h data_h, tensor_format format, guint dim0,
    guint nnz, gint extra)
{
  GstTensorMetaInfo meta;
  gsize hsize, size;
  gpointer mem;

  gst_tensor_meta_info_init (&meta);
  meta.type = _NNS_UINT8;
  meta.dimension[0] = dim0;
  meta.format = format;
  meta.sparse_info.nnz = nnz;

  hsize = gst_tensor_meta_info_get_header_size (&meta);
  size = hsize + gst_tensor_meta_info_get_data_size (&meta) + extra;

  mem = g_malloc0 (MAX (size, hsize));
  gst_tensor_meta_info_update_header (&meta, mem);
  nns_edge_data_add (data_h, mem, size, g_free);
}

/**
 * @brief Fill a static config of two tensors, uint8 4 (4 bytes) and float32 2:2 (16 bytes).
 */
static void
_make_static_config (GstTensorsConfig *config)
{
  GstTensorInfo *info;

  gst_tensors_config_init (config);
  config->rate_n = 0;
  config->rate_d = 1;
  config->info.num_tensors = 2;

  info = gst_tensors_info_get_nth_info (&config->info, 0);
  info->type = _NNS_UINT8;
  gst_tensor_parse_dimension ("4", info->dimension);

  info = gst_tensors_info_get_nth_info (&config->info, 1);
  info->type = _NNS_FLOAT32;
  gst_tensor_parse_dimension ("2:2", info->dimension);
}

/**
 * @brief Edge data whose memories match a static config is accepted.
 */
TEST (tensorQueryValidate, staticMatch)
{
  GstTensorsConfig config;
  const gsize sizes[] = { 4, 16 };
  nns_edge_data_h data_h;

  _make_static_config (&config);
  data_h = _make_edge_data (sizes, 2);
  ASSERT_NE (data_h, nullptr);

  EXPECT_TRUE (gst_tensor_query_validate_edge_data (data_h, &config));

  nns_edge_data_destroy (data_h);
  gst_tensors_config_free (&config);
}

/**
 * @brief Edge data with fewer or more memories than a static config describes is refused.
 */
TEST (tensorQueryValidate, staticCount_n)
{
  GstTensorsConfig config;
  const gsize sizes[] = { 4, 16, 4 };
  nns_edge_data_h data_h;

  _make_static_config (&config);

  data_h = _make_edge_data (sizes, 1);
  ASSERT_NE (data_h, nullptr);
  EXPECT_FALSE (gst_tensor_query_validate_edge_data (data_h, &config));
  nns_edge_data_destroy (data_h);

  data_h = _make_edge_data (sizes, 3);
  ASSERT_NE (data_h, nullptr);
  EXPECT_FALSE (gst_tensor_query_validate_edge_data (data_h, &config));
  nns_edge_data_destroy (data_h);

  gst_tensors_config_free (&config);
}

/**
 * @brief Edge data with a memory smaller or larger than a static config describes is refused.
 */
TEST (tensorQueryValidate, staticSize_n)
{
  GstTensorsConfig config;
  const gsize smaller[] = { 4, 15 };
  const gsize larger[] = { 5, 16 };
  nns_edge_data_h data_h;

  _make_static_config (&config);

  data_h = _make_edge_data (smaller, 2);
  ASSERT_NE (data_h, nullptr);
  EXPECT_FALSE (gst_tensor_query_validate_edge_data (data_h, &config));
  nns_edge_data_destroy (data_h);

  data_h = _make_edge_data (larger, 2);
  ASSERT_NE (data_h, nullptr);
  EXPECT_FALSE (gst_tensor_query_validate_edge_data (data_h, &config));
  nns_edge_data_destroy (data_h);

  gst_tensors_config_free (&config);
}

/**
 * @brief Flexible and sparse memories whose header describes the data they carry are accepted.
 */
TEST (tensorQueryValidate, flexibleAndSparse)
{
  GstTensorsConfig config;
  nns_edge_data_h data_h;

  gst_tensors_config_init (&config);
  config.info.format = _NNS_TENSOR_FORMAT_FLEXIBLE;

  ASSERT_EQ (nns_edge_data_create (&data_h), NNS_EDGE_ERROR_NONE);
  _add_meta_memory (data_h, _NNS_TENSOR_FORMAT_FLEXIBLE, 4, 0, 0);
  _add_meta_memory (data_h, _NNS_TENSOR_FORMAT_FLEXIBLE, 10, 0, 3);
  EXPECT_TRUE (gst_tensor_query_validate_edge_data (data_h, &config));
  nns_edge_data_destroy (data_h);

  config.info.format = _NNS_TENSOR_FORMAT_SPARSE;
  ASSERT_EQ (nns_edge_data_create (&data_h), NNS_EDGE_ERROR_NONE);
  _add_meta_memory (data_h, _NNS_TENSOR_FORMAT_SPARSE, 100, 2, 0);
  EXPECT_TRUE (gst_tensor_query_validate_edge_data (data_h, &config));
  nns_edge_data_destroy (data_h);

  gst_tensors_config_free (&config);
}

/**
 * @brief Flexible memories without a valid header are refused.
 */
TEST (tensorQueryValidate, flexibleHeader_n)
{
  GstTensorsConfig config;
  const gsize short_size[] = { 64 };
  const gsize no_header[] = { 256 };
  nns_edge_data_h data_h;

  gst_tensors_config_init (&config);
  config.info.format = _NNS_TENSOR_FORMAT_FLEXIBLE;

  data_h = _make_edge_data (short_size, 1);
  ASSERT_NE (data_h, nullptr);
  EXPECT_FALSE (gst_tensor_query_validate_edge_data (data_h, &config));
  nns_edge_data_destroy (data_h);

  data_h = _make_edge_data (no_header, 1);
  ASSERT_NE (data_h, nullptr);
  EXPECT_FALSE (gst_tensor_query_validate_edge_data (data_h, &config));
  nns_edge_data_destroy (data_h);

  gst_tensors_config_free (&config);
}

/**
 * @brief Flexible and sparse memories shorter than the data their header describes are refused.
 */
TEST (tensorQueryValidate, flexibleTruncated_n)
{
  GstTensorsConfig config;
  nns_edge_data_h data_h;

  gst_tensors_config_init (&config);
  config.info.format = _NNS_TENSOR_FORMAT_FLEXIBLE;

  /* The first memory is valid, the second one lacks a byte. */
  ASSERT_EQ (nns_edge_data_create (&data_h), NNS_EDGE_ERROR_NONE);
  _add_meta_memory (data_h, _NNS_TENSOR_FORMAT_FLEXIBLE, 4, 0, 0);
  _add_meta_memory (data_h, _NNS_TENSOR_FORMAT_FLEXIBLE, 10, 0, -1);
  EXPECT_FALSE (gst_tensor_query_validate_edge_data (data_h, &config));
  nns_edge_data_destroy (data_h);

  config.info.format = _NNS_TENSOR_FORMAT_SPARSE;
  ASSERT_EQ (nns_edge_data_create (&data_h), NNS_EDGE_ERROR_NONE);
  _add_meta_memory (data_h, _NNS_TENSOR_FORMAT_SPARSE, 100, 2, -1);
  EXPECT_FALSE (gst_tensor_query_validate_edge_data (data_h, &config));
  nns_edge_data_destroy (data_h);

  gst_tensors_config_free (&config);
}

/**
 * @brief Edge data without memories, or invalid parameters, are refused.
 */
TEST (tensorQueryValidate, invalidParam_n)
{
  GstTensorsConfig config;
  const gsize sizes[] = { 4, 16 };
  nns_edge_data_h data_h;

  gst_tensors_config_init (&config);
  config.info.format = _NNS_TENSOR_FORMAT_FLEXIBLE;

  ASSERT_EQ (nns_edge_data_create (&data_h), NNS_EDGE_ERROR_NONE);
  EXPECT_FALSE (gst_tensor_query_validate_edge_data (data_h, &config));
  nns_edge_data_destroy (data_h);

  EXPECT_FALSE (gst_tensor_query_validate_edge_data (nullptr, &config));
  gst_tensors_config_free (&config);

  data_h = _make_edge_data (sizes, 2);
  ASSERT_NE (data_h, nullptr);
  EXPECT_FALSE (gst_tensor_query_validate_edge_data (data_h, nullptr));
  nns_edge_data_destroy (data_h);
}

/**
 * @brief Run gst_tensor_query_config_from_caps() on the caps string and return the number of tensors it describes.
 * @param[out] is_tensor The return value of gst_tensor_query_config_from_caps().
 */
static guint
_config_from_caps_string (const gchar *str, gboolean *is_tensor)
{
  GstTensorsConfig config;
  GstCaps *caps = gst_caps_from_string (str);
  guint num;

  *is_tensor = gst_tensor_query_config_from_caps (caps, &config);
  num = config.info.num_tensors;

  gst_tensors_config_free (&config);
  gst_caps_unref (caps);
  return num;
}

/**
 * @brief Fixed tensor caps are checked with their config, with or without a framerate.
 */
TEST (tensorQueryValidate, configFromCaps)
{
  gboolean is_tensor = FALSE;

  EXPECT_EQ (_config_from_caps_string ("other/tensor,dimension=(string)4,type=(string)uint8,framerate=(fraction)0/1",
                 &is_tensor),
      1U);
  EXPECT_TRUE (is_tensor);

  EXPECT_EQ (_config_from_caps_string (
                 "other/tensor,dimension=(string)4,type=(string)uint8", &is_tensor),
      1U);
  EXPECT_TRUE (is_tensor);

  _config_from_caps_string ("other/tensors,format=flexible", &is_tensor);
  EXPECT_TRUE (is_tensor);
}

/**
 * @brief Tensor caps that do not describe valid tensors give an empty config, so that every data is refused.
 */
TEST (tensorQueryValidate, configFromIncompleteCaps_n)
{
  gboolean is_tensor = FALSE;

  EXPECT_EQ (_config_from_caps_string (
                 "other/tensor,type=(string)uint8,framerate=(fraction)0/1", &is_tensor),
      0U);
  EXPECT_TRUE (is_tensor);

  EXPECT_EQ (_config_from_caps_string ("other/tensors,format=static,num_tensors=2,dimensions=(string)4,types=(string)uint8",
                 &is_tensor),
      0U);
  EXPECT_TRUE (is_tensor);
}

/**
 * @brief Non-tensor, unfixed and missing caps are not checked as tensors.
 */
TEST (tensorQueryValidate, configFromNonTensorCaps_n)
{
  GstTensorsConfig config;
  gboolean is_tensor = TRUE;

  _config_from_caps_string (
      "video/x-raw,format=RGB,width=4,height=4,framerate=(fraction)0/1", &is_tensor);
  EXPECT_FALSE (is_tensor);

  is_tensor = TRUE;
  _config_from_caps_string (
      "other/tensor,dimension=(string)4,type=(string){ uint8, int8 }", &is_tensor);
  EXPECT_FALSE (is_tensor);

  EXPECT_FALSE (gst_tensor_query_config_from_caps (nullptr, &config));
  gst_tensors_config_free (&config);
}

/**
 * @brief State shared with the raw nnstreamer-edge peer of the element tests.
 */
typedef struct {
  GMutex lock;
  gchar *client_id; /**< client id of the last data the raw server received */
  guint requests; /**< number of data the raw server received */
} RawPeer;

/**
 * @brief Event callback of the raw nnstreamer-edge peer; accepts any caps and records the client id.
 */
static int
_raw_peer_event_cb (nns_edge_event_h event_h, void *user_data)
{
  RawPeer *peer = (RawPeer *) user_data;
  nns_edge_event_e type;
  nns_edge_data_h data_h;
  char *val = nullptr;

  if (nns_edge_event_get_type (event_h, &type) != NNS_EDGE_ERROR_NONE)
    return NNS_EDGE_ERROR_NONE;

  if (type == NNS_EDGE_EVENT_NEW_DATA_RECEIVED && peer) {
    if (nns_edge_event_parse_new_data (event_h, &data_h) == NNS_EDGE_ERROR_NONE) {
      nns_edge_data_get_info (data_h, "client_id", &val);
      g_mutex_lock (&peer->lock);
      g_free (peer->client_id);
      peer->client_id = val;
      peer->requests++;
      g_mutex_unlock (&peer->lock);
      nns_edge_data_destroy (data_h);
    }
  }

  return NNS_EDGE_ERROR_NONE;
}

/**
 * @brief Count the buffers a tensor_sink receives.
 */
static void
_count_new_data (GstElement *element, GstBuffer *buffer, gpointer user_data)
{
  g_atomic_int_inc ((gint *) user_data);
}

/**
 * @brief Count the buffers a fakesink receives.
 */
static void
_count_handoff (GstElement *element, GstBuffer *buffer, GstPad *pad, gpointer user_data)
{
  g_atomic_int_inc ((gint *) user_data);
}

/**
 * @brief Wait until the sink receives a buffer or the pipeline posts an error.
 * @return TRUE if the pipeline posted an error.
 */
static gboolean
_wait_data_or_error (GstElement *pipeline, guint *count, guint timeout_ms)
{
  GstBus *bus = gst_element_get_bus (pipeline);
  GstMessage *msg = nullptr;
  guint waited;

  for (waited = 0;
      waited < timeout_ms && !msg && g_atomic_int_get ((gint *) count) == 0; waited += 10)
    msg = gst_bus_timed_pop_filtered (bus, 10 * GST_MSECOND, GST_MESSAGE_ERROR);

  if (msg)
    gst_message_unref (msg);
  gst_object_unref (bus);

  return (msg != nullptr);
}

#define QUERY_TEST_CAPS \
  "other/tensor,dimension=(string)4,type=(string)uint8,framerate=(fraction)0/1"
#define QUERY_TEST_CAPS_8 \
  "other/tensor,dimension=(string)8,type=(string)uint8,framerate=(fraction)0/1"
#define QUERY_TEST_CAPS_NO_RATE \
  "other/tensor,dimension=(string)4,type=(string)uint8"
#define QUERY_TEST_CAPS_FLEX \
  "other/tensors,format=flexible,framerate=(fraction)0/1"

/**
 * @brief Create edge data holding one flexible uint8 tensor of @a dim0 bytes.
 * @param extra The number of bytes to add to (or, if negative, cut from) the data described by the header.
 */
static nns_edge_data_h
_make_flex_edge_data (guint dim0, gint extra)
{
  nns_edge_data_h data_h = nullptr;

  if (nns_edge_data_create (&data_h) != NNS_EDGE_ERROR_NONE)
    return nullptr;

  _add_meta_memory (data_h, _NNS_TENSOR_FORMAT_FLEXIBLE, dim0, 0, extra);
  return data_h;
}

/**
 * @brief Create a tensor_query_serversrc pipeline whose capsfilter "cf" has the given caps.
 */
static GstElement *
_make_serversrc_pipeline (const gchar *caps, guint port, guint *count)
{
  gchar *pipeline;
  GstElement *gstpipe, *sink;

  pipeline = g_strdup_printf (
      "tensor_query_serversrc host=127.0.0.1 port=%u ! capsfilter name=cf caps=\"%s\" ! "
      "tee name=t t. ! queue ! tensor_query_serversink name=ssink async=false "
      "t. ! queue ! fakesink name=sinkx signal-handoffs=true sync=false async=false",
      port, caps);
  gstpipe = gst_parse_launch (pipeline, nullptr);
  g_free (pipeline);
  if (!gstpipe)
    return nullptr;

  sink = gst_bin_get_by_name (GST_BIN (gstpipe), "sinkx");
  g_signal_connect (sink, "handoff", (GCallback) _count_handoff, count);
  gst_object_unref (sink);

  return gstpipe;
}

/**
 * @brief Connect a raw nnstreamer-edge query client to tensor_query_serversrc and send the edge data in order.
 * @param data The edge data to send (transfer full).
 * @param peer Records the answers the client receives (nullable).
 * @return The client handle, to be released after the server handled the data.
 */
static nns_edge_h
_raw_client_send (guint port, nns_edge_data_h *data, guint num, RawPeer *peer = nullptr)
{
  nns_edge_h client_h = nullptr;
  char *client_id = nullptr;
  gchar *port_str;
  guint i;

  EXPECT_EQ (nns_edge_create_handle ("rawclient", NNS_EDGE_CONNECT_TYPE_TCP,
                 NNS_EDGE_NODE_TYPE_QUERY_CLIENT, &client_h),
      NNS_EDGE_ERROR_NONE);
  nns_edge_set_event_callback (client_h, _raw_peer_event_cb, peer);
  nns_edge_set_info (client_h, "HOST", "127.0.0.1");
  port_str = g_strdup_printf ("%u", get_available_port ());
  nns_edge_set_info (client_h, "PORT", port_str);
  g_free (port_str);
  EXPECT_EQ (nns_edge_start (client_h), NNS_EDGE_ERROR_NONE);
  EXPECT_EQ (nns_edge_connect (client_h, "127.0.0.1", port), NNS_EDGE_ERROR_NONE);

  nns_edge_get_info (client_h, "client_id", &client_id);
  for (i = 0; i < num; i++) {
    nns_edge_data_set_info (data[i], "client_id", client_id);
    EXPECT_EQ (nns_edge_send (client_h, data[i]), NNS_EDGE_ERROR_NONE);
    nns_edge_data_destroy (data[i]);
  }
  g_free (client_id);

  return client_h;
}

/**
 * @brief Send requests from a raw nnstreamer-edge client to tensor_query_serversrc.
 * @param caps The caps of the serversrc.
 * @param data The requests to send in order (transfer full).
 * @param expected The number of buffers to wait for.
 * @param[out] received The number of buffers the serversrc pushed downstream.
 * @return TRUE if the server pipeline posted an error.
 */
static gboolean
_send_to_serversrc (const gchar *caps, nns_edge_data_h *data, guint num,
    guint expected, guint *received)
{
  GstElement *gstpipe;
  nns_edge_h client_h;
  guint port, count = 0;
  gboolean error;

  port = get_available_port ();
  gstpipe = _make_serversrc_pipeline (caps, port, &count);
  EXPECT_NE (gstpipe, nullptr);
  if (!gstpipe)
    return FALSE;

  EXPECT_EQ (setPipelineStateSync (gstpipe, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT), 0);
  client_h = _raw_client_send (port, data, num);

  error = _wait_data_or_error (gstpipe, &count, 3000);
  if (!error)
    wait_pipeline_process_buffers (&count, expected, 3000);
  *received = (guint) g_atomic_int_get (&count);

  nns_edge_release_handle (client_h);
  EXPECT_EQ (setPipelineStateSync (gstpipe, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT), 0);
  gst_object_unref (gstpipe);

  return error;
}

/**
 * @brief tensor_query_serversrc pushes every request that matches its caps.
 */
TEST (tensorQuery, serverSrcAcceptsMatchingData)
{
  const gsize sizes[] = { 4 };
  nns_edge_data_h data[3];
  guint received = 0;

  data[0] = _make_edge_data (sizes, 1);
  data[1] = _make_edge_data (sizes, 1);
  data[2] = _make_edge_data (sizes, 1);
  EXPECT_FALSE (_send_to_serversrc (QUERY_TEST_CAPS, data, 3, 3, &received));
  EXPECT_EQ (received, 3U);
}

/**
 * @brief tensor_query_serversrc drops a request whose memory size does not match its caps, and pushes the next one.
 */
TEST (tensorQuery, serverSrcRefusesWrongSize_n)
{
  const gsize wrong[] = { 8 };
  const gsize sizes[] = { 4 };
  nns_edge_data_h data[2];
  guint received = 0;

  data[0] = _make_edge_data (wrong, 1);
  data[1] = _make_edge_data (sizes, 1);
  EXPECT_FALSE (_send_to_serversrc (QUERY_TEST_CAPS, data, 2, 1, &received));
  EXPECT_EQ (received, 1U);
}

/**
 * @brief tensor_query_serversrc drops a request whose memory count does not match its caps, and pushes the next one.
 */
TEST (tensorQuery, serverSrcRefusesWrongCount_n)
{
  const gsize wrong[] = { 2, 2 };
  const gsize sizes[] = { 4 };
  nns_edge_data_h data[2];
  guint received = 0;

  data[0] = _make_edge_data (wrong, 2);
  data[1] = _make_edge_data (sizes, 1);
  EXPECT_FALSE (_send_to_serversrc (QUERY_TEST_CAPS, data, 2, 1, &received));
  EXPECT_EQ (received, 1U);
}

/**
 * @brief tensor_query_serversrc pushes a matching request also when its tensor caps have no framerate.
 */
TEST (tensorQuery, serverSrcAcceptsMatchingDataWithoutFramerate)
{
  const gsize sizes[] = { 4 };
  nns_edge_data_h data = _make_edge_data (sizes, 1);
  guint received = 0;

  EXPECT_FALSE (_send_to_serversrc (QUERY_TEST_CAPS_NO_RATE, &data, 1, 1, &received));
  EXPECT_EQ (received, 1U);
}

/**
 * @brief tensor_query_serversrc drops a wrong-size request also when its tensor caps have no framerate.
 */
TEST (tensorQuery, serverSrcRefusesWrongSizeWithoutFramerate_n)
{
  const gsize wrong[] = { 8 };
  const gsize sizes[] = { 4 };
  nns_edge_data_h data[2];
  guint received = 0;

  data[0] = _make_edge_data (wrong, 1);
  data[1] = _make_edge_data (sizes, 1);
  EXPECT_FALSE (_send_to_serversrc (QUERY_TEST_CAPS_NO_RATE, data, 2, 1, &received));
  EXPECT_EQ (received, 1U);
}

/**
 * @brief tensor_query_serversrc pushes a flexible request whose header describes the data it carries.
 */
TEST (tensorQuery, serverSrcAcceptsFlexibleData)
{
  nns_edge_data_h data = _make_flex_edge_data (10, 0);
  guint received = 0;

  EXPECT_FALSE (_send_to_serversrc (QUERY_TEST_CAPS_FLEX, &data, 1, 1, &received));
  EXPECT_EQ (received, 1U);
}

/**
 * @brief tensor_query_serversrc drops a flexible request shorter than the data its header describes.
 */
TEST (tensorQuery, serverSrcRefusesTruncatedFlexibleData_n)
{
  nns_edge_data_h data[2];
  guint received = 0;

  data[0] = _make_flex_edge_data (10, -1);
  data[1] = _make_flex_edge_data (10, 0);
  EXPECT_FALSE (_send_to_serversrc (QUERY_TEST_CAPS_FLEX, data, 2, 1, &received));
  EXPECT_EQ (received, 1U);
}

/**
 * @brief tensor_query_serversrc checks requests against the caps it negotiated last.
 */
TEST (tensorQuery, serverSrcFollowsNewCaps)
{
  const gsize four[] = { 4 };
  const gsize eight[] = { 8 };
  GstElement *gstpipe, *cf;
  GstCaps *caps;
  nns_edge_data_h data;
  nns_edge_h client_h;
  guint port, count = 0;

  port = get_available_port ();
  gstpipe = _make_serversrc_pipeline (QUERY_TEST_CAPS, port, &count);
  ASSERT_NE (gstpipe, nullptr);

  EXPECT_EQ (setPipelineStateSync (gstpipe, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT), 0);
  data = _make_edge_data (four, 1);
  client_h = _raw_client_send (port, &data, 1);
  EXPECT_FALSE (_wait_data_or_error (gstpipe, &count, 3000));
  EXPECT_EQ ((guint) g_atomic_int_get ((gint *) &count), 1U);
  nns_edge_release_handle (client_h);
  EXPECT_EQ (setPipelineStateSync (gstpipe, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT), 0);

  /* The same element now negotiates 8-byte tensors. */
  cf = gst_bin_get_by_name (GST_BIN (gstpipe), "cf");
  caps = gst_caps_from_string (QUERY_TEST_CAPS_8);
  g_object_set (cf, "caps", caps, NULL);
  gst_caps_unref (caps);
  gst_object_unref (cf);

  g_atomic_int_set ((gint *) &count, 0);
  EXPECT_EQ (setPipelineStateSync (gstpipe, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT), 0);
  data = _make_edge_data (eight, 1);
  client_h = _raw_client_send (port, &data, 1);
  EXPECT_FALSE (_wait_data_or_error (gstpipe, &count, 3000));
  EXPECT_EQ ((guint) g_atomic_int_get ((gint *) &count), 1U);
  nns_edge_release_handle (client_h);

  EXPECT_EQ (setPipelineStateSync (gstpipe, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT), 0);
  gst_object_unref (gstpipe);
}

/**
 * @brief The messages the default log domain receives while tensor_query_serversrc drops a request.
 */
typedef struct {
  gint critical; /**< number of critical messages */
  gint dropped; /**< number of warnings reporting dropped data */
} DropLog;

/**
 * @brief Log handler counting the critical messages and the "Dropped ..." warnings of the default domain.
 */
static void
_count_drop_log (const gchar *domain, GLogLevelFlags level, const gchar *message, gpointer user_data)
{
  DropLog *log = (DropLog *) user_data;

  if (level & G_LOG_LEVEL_CRITICAL)
    g_atomic_int_inc (&log->critical);
  else if ((level & G_LOG_LEVEL_WARNING) && g_str_has_prefix (message, "Dropped "))
    g_atomic_int_inc (&log->dropped);
}

/**
 * @brief Client A sends a wrong-size request to tensor_query_serversrc, then client B sends a matching one.
 * @param[out] log The messages logged until client B is answered.
 * @param[out] received The number of buffers the serversrc pushed downstream.
 * @param[out] answered The number of answers client B received.
 * @return TRUE if the server pipeline posted an error.
 */
static gboolean
_serve_after_wrong_request (DropLog *log, guint *received, guint *answered)
{
  const gsize wrong[] = { 8 };
  const gsize sizes[] = { 4 };
  GstElement *gstpipe;
  GstMessage *msg;
  GstBus *bus;
  GstState state = GST_STATE_NULL;
  GLogLevelFlags fatal_mask;
  nns_edge_data_h data;
  nns_edge_h client_a, client_b;
  RawPeer peer = {};
  guint handler, port, waited, count = 0;

  log->critical = log->dropped = 0;
  handler = g_log_set_handler (NULL,
      (GLogLevelFlags) (G_LOG_LEVEL_CRITICAL | G_LOG_LEVEL_WARNING | G_LOG_FLAG_FATAL),
      _count_drop_log, log);
  fatal_mask = g_log_set_always_fatal ((GLogLevelFlags) G_LOG_FATAL_MASK);
  g_log (NULL, G_LOG_LEVEL_CRITICAL, "[probe] tensor_query test handler self-check");
  g_log (NULL, G_LOG_LEVEL_WARNING, "Dropped [probe] tensor_query test handler self-check");
  g_log_set_always_fatal (fatal_mask);
  EXPECT_EQ (g_atomic_int_get (&log->critical), 1);
  EXPECT_EQ (g_atomic_int_get (&log->dropped), 1);
  g_atomic_int_set (&log->critical, 0);
  g_atomic_int_set (&log->dropped, 0);

  port = get_available_port ();
  gstpipe = _make_serversrc_pipeline (QUERY_TEST_CAPS, port, &count);
  EXPECT_NE (gstpipe, nullptr);
  if (!gstpipe) {
    g_log_remove_handler (NULL, handler);
    return FALSE;
  }
  g_mutex_init (&peer.lock);
  EXPECT_EQ (setPipelineStateSync (gstpipe, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT), 0);

  data = _make_edge_data (wrong, 1);
  client_a = _raw_client_send (port, &data, 1);
#if !defined(__TIZEN__) && !defined(__ANDROID__)
  for (waited = 0; waited < 3000 && g_atomic_int_get (&log->dropped) == 0; waited += 10)
    g_usleep (10000);
#else
  g_usleep (200000);
#endif

  data = _make_edge_data (sizes, 1);
  client_b = _raw_client_send (port, &data, 1, &peer);
  for (waited = 0; waited < 3000; waited += 10) {
    g_mutex_lock (&peer.lock);
    *answered = peer.requests;
    g_mutex_unlock (&peer.lock);
    if (*answered > 0)
      break;
    g_usleep (10000);
  }
  g_usleep (200000);
  *received = (guint) g_atomic_int_get ((gint *) &count);

  bus = gst_element_get_bus (gstpipe);
  msg = gst_bus_pop_filtered (bus, GST_MESSAGE_ERROR);
  gst_object_unref (bus);
  if (msg)
    gst_message_unref (msg);
  gst_element_get_state (gstpipe, &state, nullptr, 0);
  EXPECT_EQ (state, GST_STATE_PLAYING);
  g_log_remove_handler (NULL, handler);

  nns_edge_release_handle (client_a);
  nns_edge_release_handle (client_b);
  EXPECT_EQ (setPipelineStateSync (gstpipe, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT), 0);
  gst_object_unref (gstpipe);
  g_free (peer.client_id);
  g_mutex_clear (&peer.lock);

  return (msg != nullptr);
}

/**
 * @brief A wrong-size request of one client does not stop tensor_query_serversrc; the next client is answered.
 */
TEST (tensorQuery, serverSrcServesOtherClientsAfterWrongRequest)
{
  DropLog log;
  guint received = 0, answered = 0;

  EXPECT_FALSE (_serve_after_wrong_request (&log, &received, &answered));
  EXPECT_EQ (answered, 1U);
}

/**
 * @brief tensor_query_serversrc pushes no buffer for a wrong-size request and logs it once.
 */
TEST (tensorQuery, serverSrcDropsWrongRequestWithOneLog_n)
{
  DropLog log;
  guint received = 0, answered = 0;

  EXPECT_FALSE (_serve_after_wrong_request (&log, &received, &answered));
  EXPECT_EQ (received, 1U);
  /* the element logs reach a GLib log handler unless the platform has a log of its own */
#if !defined(__TIZEN__) && !defined(__ANDROID__)
  EXPECT_EQ (g_atomic_int_get (&log.critical), 1);
  EXPECT_EQ (g_atomic_int_get (&log.dropped), 1);
#endif
}

/**
 * @brief Run tensor_query_client against a raw nnstreamer-edge server, and answer its request if it sends one.
 * @param caps The caps of the client input.
 * @param caps_info The CAPS info the server announces, or nullptr to announce @a caps for both server pads.
 * @param timeout_ms The timeout of the client, which is also how long to wait for its request.
 * @param input The request buffer the client sends (transfer full).
 * @param answer The answer to send back (transfer full).
 * @param[out] received The number of buffers the client pushed downstream.
 * @param[out] requested TRUE if the client connected and sent its request.
 * @return TRUE if the client pipeline posted an error.
 */
static gboolean
_run_client (const gchar *caps, const gchar *caps_info, guint timeout_ms,
    GstBuffer *input, nns_edge_data_h answer, guint *received, gboolean *requested)
{
  gchar *pipeline, *caps_str, *port_str;
  GstElement *gstpipe, *sink, *appsrc;
  GstBus *bus;
  GstMessage *msg = nullptr;
  nns_edge_h server_h = nullptr;
  RawPeer peer;
  guint port, count = 0, waited = 0;
  gchar *client_id = nullptr;
  gboolean error = FALSE;

  g_mutex_init (&peer.lock);
  peer.client_id = nullptr;
  peer.requests = 0;

  port = get_available_port ();
  EXPECT_EQ (nns_edge_create_handle ("rawserver", NNS_EDGE_CONNECT_TYPE_TCP,
                 NNS_EDGE_NODE_TYPE_QUERY_SERVER, &server_h),
      NNS_EDGE_ERROR_NONE);
  nns_edge_set_event_callback (server_h, _raw_peer_event_cb, &peer);
  nns_edge_set_info (server_h, "HOST", "127.0.0.1");
  port_str = g_strdup_printf ("%u", port);
  nns_edge_set_info (server_h, "PORT", port_str);
  g_free (port_str);
  if (caps_info) {
    nns_edge_set_info (server_h, "CAPS", caps_info);
  } else {
    caps_str = g_strdup_printf (
        "@query_server_src_caps@%s@query_server_sink_caps@%s", caps, caps);
    nns_edge_set_info (server_h, "CAPS", caps_str);
    g_free (caps_str);
  }
  EXPECT_EQ (nns_edge_start (server_h), NNS_EDGE_ERROR_NONE);

  pipeline = g_strdup_printf ("appsrc name=appsrc caps=\"%s\" ! "
                              "tensor_query_client port=0 dest-host=127.0.0.1 dest-port=%u timeout=%u ! "
                              "tensor_sink name=sinkx async=false",
      caps, port, timeout_ms);
  gstpipe = gst_parse_launch (pipeline, nullptr);
  g_free (pipeline);
  EXPECT_NE (gstpipe, nullptr);

  sink = gst_bin_get_by_name (GST_BIN (gstpipe), "sinkx");
  g_signal_connect (sink, "new-data", (GCallback) _count_new_data, &count);
  gst_object_unref (sink);

  EXPECT_EQ (setPipelineStateSync (gstpipe, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT), 0);

  appsrc = gst_bin_get_by_name (GST_BIN (gstpipe), "appsrc");
  EXPECT_EQ (gst_app_src_push_buffer (GST_APP_SRC (appsrc), input), GST_FLOW_OK);
  gst_object_unref (appsrc);

  /* Wait for the request or for the client to fail, then answer the request. */
  bus = gst_element_get_bus (gstpipe);
  while (waited < timeout_ms && !msg) {
    g_mutex_lock (&peer.lock);
    client_id = g_strdup (peer.client_id);
    g_mutex_unlock (&peer.lock);
    if (client_id)
      break;
    msg = gst_bus_timed_pop_filtered (bus, 10 * GST_MSECOND, GST_MESSAGE_ERROR);
    waited += 10;
  }
  gst_object_unref (bus);

  *requested = (client_id != nullptr);
  if (client_id) {
    nns_edge_data_set_info (answer, "client_id", client_id);
    g_free (client_id);
    EXPECT_EQ (nns_edge_send (server_h, answer), NNS_EDGE_ERROR_NONE);
    error = _wait_data_or_error (gstpipe, &count, 3000);
  } else {
    error = (msg != nullptr);
  }
  nns_edge_data_destroy (answer);
  if (msg)
    gst_message_unref (msg);
  *received = (guint) g_atomic_int_get (&count);

  EXPECT_EQ (setPipelineStateSync (gstpipe, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT), 0);
  gst_object_unref (gstpipe);
  nns_edge_release_handle (server_h);

  g_free (peer.client_id);
  g_mutex_clear (&peer.lock);

  return error;
}

/**
 * @brief Answer one request of tensor_query_client from a raw nnstreamer-edge server.
 * @param caps The caps of the client input and of the server answers.
 * @param input The request buffer the client sends (transfer full).
 * @param answer The answer to send back (transfer full).
 * @param[out] received The number of buffers the client pushed downstream.
 * @return TRUE if the client pipeline posted an error.
 */
static gboolean
_answer_client (const gchar *caps, GstBuffer *input, nns_edge_data_h answer, guint *received)
{
  gboolean requested = FALSE;
  gboolean error = _run_client (caps, nullptr, 10000, input, answer, received, &requested);

  EXPECT_TRUE (requested);
  return error;
}

/**
 * @brief Create a request buffer of one static uint8 tensor of 4 bytes.
 */
static GstBuffer *
_static_input (void)
{
  return gst_buffer_new_wrapped (g_malloc0 (4), 4);
}

/**
 * @brief Create a request buffer of one flexible uint8 tensor of 4 bytes.
 */
static GstBuffer *
_flex_input (void)
{
  GstTensorMetaInfo meta;
  gsize hsize;
  gpointer data;

  gst_tensor_meta_info_init (&meta);
  meta.type = _NNS_UINT8;
  meta.dimension[0] = 4;
  meta.format = _NNS_TENSOR_FORMAT_FLEXIBLE;
  hsize = gst_tensor_meta_info_get_header_size (&meta);

  data = g_malloc0 (hsize + 4);
  gst_tensor_meta_info_update_header (&meta, data);
  return gst_buffer_new_wrapped (data, hsize + 4);
}

/**
 * @brief tensor_query_client pushes an answer that matches the server caps.
 */
TEST (tensorQuery, clientAcceptsMatchingData)
{
  const gsize sizes[] = { 4 };
  guint received = 0;

  EXPECT_FALSE (_answer_client (
      QUERY_TEST_CAPS, _static_input (), _make_edge_data (sizes, 1), &received));
  EXPECT_EQ (received, 1U);
}

/**
 * @brief tensor_query_client refuses an answer whose memory size does not match the server caps.
 */
TEST (tensorQuery, clientRefusesWrongSize_n)
{
  const gsize sizes[] = { 8 };
  guint received = 0;

  EXPECT_TRUE (_answer_client (
      QUERY_TEST_CAPS, _static_input (), _make_edge_data (sizes, 1), &received));
  EXPECT_EQ (received, 0U);
}

/**
 * @brief tensor_query_client refuses an answer whose memory count does not match the server caps.
 */
TEST (tensorQuery, clientRefusesWrongCount_n)
{
  const gsize sizes[] = { 2, 2 };
  guint received = 0;

  EXPECT_TRUE (_answer_client (
      QUERY_TEST_CAPS, _static_input (), _make_edge_data (sizes, 2), &received));
  EXPECT_EQ (received, 0U);
}

/**
 * @brief tensor_query_client pushes a flexible answer whose header describes the data it carries.
 */
TEST (tensorQuery, clientAcceptsFlexibleData)
{
  guint received = 0;

  EXPECT_FALSE (_answer_client (QUERY_TEST_CAPS_FLEX, _flex_input (),
      _make_flex_edge_data (10, 0), &received));
  EXPECT_EQ (received, 1U);
}

/**
 * @brief tensor_query_client refuses a flexible answer shorter than the data its header describes.
 */
TEST (tensorQuery, clientRefusesTruncatedFlexibleData_n)
{
  guint received = 0;

  EXPECT_TRUE (_answer_client (QUERY_TEST_CAPS_FLEX, _flex_input (),
      _make_flex_edge_data (10, -1), &received));
  EXPECT_EQ (received, 0U);
}

/**
 * @brief Count the critical messages logged to the GStreamer domain.
 */
static void
_count_gst_critical (const gchar *domain, GLogLevelFlags level,
    const gchar *message, gpointer user_data)
{
  g_atomic_int_inc ((gint *) user_data);
}

/**
 * @brief Run tensor_query_client (one 4-byte uint8 tensor) against a raw server announcing @a caps_info.
 * @param caps_info The CAPS info the server announces.
 * @param timeout_ms The timeout of the client.
 * @param[out] requested TRUE if the client accepted the server caps and sent its request.
 * @param[out] received The number of buffers the client pushed downstream.
 * @return The number of critical messages logged to the GStreamer domain meanwhile.
 */
static guint
_client_with_server_caps (const gchar *caps_info, guint timeout_ms,
    gboolean *requested, guint *received)
{
  const gsize sizes[] = { 4 };
  guint handler, critical = 0;
  GLogLevelFlags fatal_mask;

  handler = g_log_set_handler ("GStreamer",
      (GLogLevelFlags) (G_LOG_LEVEL_CRITICAL | G_LOG_FLAG_FATAL | G_LOG_FLAG_RECURSION),
      _count_gst_critical, &critical);
  fatal_mask = g_log_set_always_fatal ((GLogLevelFlags) G_LOG_FATAL_MASK);
  g_log ("GStreamer", G_LOG_LEVEL_CRITICAL, "[probe] tensor_query test handler self-check");
  g_log_set_always_fatal (fatal_mask);
  EXPECT_EQ ((guint) g_atomic_int_get ((gint *) &critical), 1U);
  g_atomic_int_set ((gint *) &critical, 0);

  _run_client (QUERY_TEST_CAPS, caps_info, timeout_ms, _static_input (),
      _make_edge_data (sizes, 1), received, requested);

  g_log_remove_handler ("GStreamer", handler);

  return (guint) g_atomic_int_get ((gint *) &critical);
}

/**
 * @brief tensor_query_client accepts a server whose src caps are ANY, as every client stream fits them.
 */
TEST (tensorQuery, clientAcceptsAnyServerCaps)
{
  gboolean requested = FALSE;
  guint received = 0;

  EXPECT_EQ (_client_with_server_caps ("@query_server_src_caps@ANY"
                                       "@query_server_sink_caps@" QUERY_TEST_CAPS,
                 10000, &requested, &received),
      0U);
  EXPECT_TRUE (requested);
  EXPECT_EQ (received, 1U);
}

/**
 * @brief tensor_query_client accepts unfixed server src caps with several structures if one of them fits.
 */
TEST (tensorQuery, clientAcceptsUnfixedServerCaps)
{
  gboolean requested = FALSE;
  guint received = 0;

  EXPECT_EQ (_client_with_server_caps ("@query_server_src_caps@other/tensors,format=flexible;"
                                       "other/tensor,dimension=(string)4,type=(string){uint8,int8},"
                                       "framerate=(fraction)[0/1,2147483647/1]"
                                       "@query_server_sink_caps@" QUERY_TEST_CAPS,
                 10000, &requested, &received),
      0U);
  EXPECT_TRUE (requested);
  EXPECT_EQ (received, 1U);
}

/**
 * @brief tensor_query_client refuses a server that announces no caps.
 */
TEST (tensorQuery, clientRefusesNoServerCaps_n)
{
  gboolean requested = TRUE;
  guint received = 0;

  EXPECT_EQ (_client_with_server_caps ("", 1000, &requested, &received), 0U);
  EXPECT_FALSE (requested);
  EXPECT_EQ (received, 0U);
}

/**
 * @brief tensor_query_client refuses a server that announces no src caps.
 */
TEST (tensorQuery, clientRefusesMissingServerSrcCaps_n)
{
  gboolean requested = TRUE;
  guint received = 0;

  EXPECT_EQ (_client_with_server_caps ("@query_server_sink_caps@" QUERY_TEST_CAPS,
                 1000, &requested, &received),
      0U);
  EXPECT_FALSE (requested);
  EXPECT_EQ (received, 0U);
}

/**
 * @brief tensor_query_client refuses server src caps that cannot be parsed.
 */
TEST (tensorQuery, clientRefusesInvalidServerSrcCaps_n)
{
  gboolean requested = TRUE;
  guint received = 0;

  EXPECT_EQ (_client_with_server_caps ("@query_server_src_caps@other/tensor,dimension=(int)"
                                       "@query_server_sink_caps@" QUERY_TEST_CAPS,
                 1000, &requested, &received),
      0U);
  EXPECT_FALSE (requested);
  EXPECT_EQ (received, 0U);
}

/**
 * @brief tensor_query_client refuses EMPTY server src caps.
 */
TEST (tensorQuery, clientRefusesEmptyServerSrcCaps_n)
{
  gboolean requested = TRUE;
  guint received = 0;

  EXPECT_EQ (_client_with_server_caps ("@query_server_src_caps@EMPTY"
                                       "@query_server_sink_caps@" QUERY_TEST_CAPS,
                 1000, &requested, &received),
      0U);
  EXPECT_FALSE (requested);
  EXPECT_EQ (received, 0U);
}

/**
 * @brief tensor_query_client refuses a server that announces no sink caps.
 */
TEST (tensorQuery, clientRefusesMissingServerSinkCaps_n)
{
  gboolean requested = TRUE;
  guint received = 0;

  EXPECT_EQ (_client_with_server_caps ("@query_server_src_caps@" QUERY_TEST_CAPS,
                 1000, &requested, &received),
      0U);
  EXPECT_FALSE (requested);
  EXPECT_EQ (received, 0U);
}

/**
 * @brief tensor_query_client refuses EMPTY server sink caps.
 */
TEST (tensorQuery, clientRefusesEmptyServerSinkCaps_n)
{
  gboolean requested = TRUE;
  guint received = 0;

  EXPECT_EQ (_client_with_server_caps ("@query_server_src_caps@" QUERY_TEST_CAPS
                                       "@query_server_sink_caps@EMPTY",
                 1000, &requested, &received),
      0U);
  EXPECT_FALSE (requested);
  EXPECT_EQ (received, 0U);
}

/**
 * @brief tensor_query_client refuses server sink caps that cannot be parsed.
 */
TEST (tensorQuery, clientRefusesInvalidServerSinkCaps_n)
{
  gboolean requested = TRUE;
  guint received = 0;

  EXPECT_EQ (_client_with_server_caps ("@query_server_src_caps@" QUERY_TEST_CAPS
                                       "@query_server_sink_caps@other/tensor,dimension=(int)",
                 1000, &requested, &received),
      0U);
  EXPECT_FALSE (requested);
  EXPECT_EQ (received, 0U);
}

/**
 * @brief Create edge data holding one 4-byte memory whose first byte is @a id.
 */
static nns_edge_data_h
_make_id_data (guint8 id)
{
  const gsize sizes[] = { 4 };
  nns_edge_data_h data_h = _make_edge_data (sizes, 1);
  void *data = nullptr;
  nns_size_t len = 0;

  if (data_h && nns_edge_data_get (data_h, 0, &data, &len) == NNS_EDGE_ERROR_NONE)
    *((guint8 *) data) = id;

  return data_h;
}

/**
 * @brief Pop the edge data of a receive queue and check that they are @a expected, in order.
 */
static void
_expect_queue (GAsyncQueue *queue, nns_edge_data_h *expected, guint num)
{
  nns_edge_data_h data_h;
  guint i;

  EXPECT_EQ (g_async_queue_length (queue), (gint) num);
  for (i = 0; i < num; i++) {
    data_h = g_async_queue_try_pop (queue);
    EXPECT_EQ (data_h, expected[i]);
    if (data_h)
      nns_edge_data_destroy (data_h);
  }
  EXPECT_EQ (g_async_queue_length (queue), 0);
}

/**
 * @brief Without a limit, the receive queue keeps every data in order.
 */
TEST (tensorQueryQueue, pushNoLimit)
{
  GAsyncQueue *queue = g_async_queue_new ();
  nns_edge_data_h data[10];
  guint i;

  for (i = 0; i < 10; i++) {
    data[i] = _make_id_data (i);
    ASSERT_NE (data[i], nullptr);
    EXPECT_EQ (gst_tensor_query_push_edge_data (queue, data[i], 0), 0U);
  }

  _expect_queue (queue, data, 10);
  g_async_queue_unref (queue);
}

/**
 * @brief A limit the queue does not exceed drops nothing, the largest limit included.
 */
TEST (tensorQueryQueue, pushWithinLimit)
{
  GAsyncQueue *queue = g_async_queue_new ();
  nns_edge_data_h data[3];
  guint i;

  for (i = 0; i < 3; i++) {
    data[i] = _make_id_data (i);
    ASSERT_NE (data[i], nullptr);
    EXPECT_EQ (gst_tensor_query_push_edge_data (queue, data[i], (i == 2) ? G_MAXUINT : 3U), 0U);
  }

  _expect_queue (queue, data, 3);
  g_async_queue_unref (queue);
}

/**
 * @brief A full receive queue drops its oldest data and keeps the latest ones.
 */
TEST (tensorQueryQueue, pushDropsOldest_n)
{
  GAsyncQueue *queue = g_async_queue_new ();
  nns_edge_data_h data[10];
  guint i, dropped = 0;

  for (i = 0; i < 10; i++) {
    data[i] = _make_id_data (i);
    ASSERT_NE (data[i], nullptr);
    dropped += gst_tensor_query_push_edge_data (queue, data[i], 3);
    EXPECT_EQ (g_async_queue_length (queue), (gint) MIN (i + 1, 3U));
  }
  EXPECT_EQ (dropped, 7U);

  _expect_queue (queue, &data[7], 3);
  g_async_queue_unref (queue);
}

/**
 * @brief A limit lowered while the queue holds more data drops all the excess oldest data at the next push.
 */
TEST (tensorQueryQueue, pushLoweredLimit_n)
{
  GAsyncQueue *queue = g_async_queue_new ();
  nns_edge_data_h data[6];
  guint i;

  for (i = 0; i < 5; i++) {
    data[i] = _make_id_data (i);
    ASSERT_NE (data[i], nullptr);
    EXPECT_EQ (gst_tensor_query_push_edge_data (queue, data[i], 0), 0U);
  }

  data[5] = _make_id_data (5);
  ASSERT_NE (data[5], nullptr);
  EXPECT_EQ (gst_tensor_query_push_edge_data (queue, data[5], 1), 5U);

  _expect_queue (queue, &data[5], 1);
  g_async_queue_unref (queue);
}

/**
 * @brief Invalid parameters push nothing.
 */
TEST (tensorQueryQueue, pushInvalidParam_n)
{
  GAsyncQueue *queue = g_async_queue_new ();
  nns_edge_data_h data_h = _make_id_data (0);

  ASSERT_NE (data_h, nullptr);
  EXPECT_EQ (gst_tensor_query_push_edge_data (nullptr, data_h, 1), 0U);
  EXPECT_EQ (gst_tensor_query_push_edge_data (queue, nullptr, 1), 0U);
  EXPECT_EQ (g_async_queue_length (queue), 0);

  nns_edge_data_destroy (data_h);
  g_async_queue_unref (queue);
}

/**
 * @brief max-buffers of the query elements is 0 (no limit) by default and can be set.
 */
TEST (tensorQuery, maxBuffersProperty)
{
  const gchar *names[] = { "tensor_query_serversrc", "tensor_query_client" };
  GstElement *element;
  guint i, val;

  for (i = 0; i < G_N_ELEMENTS (names); i++) {
    element = gst_element_factory_make (names[i], nullptr);
    ASSERT_NE (element, nullptr);

    val = 1U;
    g_object_get (element, "max-buffers", &val, NULL);
    EXPECT_EQ (val, 0U);

    g_object_set (element, "max-buffers", 5U, NULL);
    g_object_get (element, "max-buffers", &val, NULL);
    EXPECT_EQ (val, 5U);

    gst_object_unref (element);
  }
}

/**
 * @brief The first bytes of the buffers a fakesink received, in order.
 */
typedef struct {
  GMutex lock;
  GArray *ids;
} IdLog;

/**
 * @brief Record the first byte of a buffer a fakesink receives.
 */
static void
_log_id (GstElement *element, GstBuffer *buffer, GstPad *pad, gpointer user_data)
{
  IdLog *log = (IdLog *) user_data;
  guint8 id = 0xff;

  gst_buffer_extract (buffer, 0, &id, 1);
  g_mutex_lock (&log->lock);
  g_array_append_val (log->ids, id);
  g_mutex_unlock (&log->lock);
}

/**
 * @brief Wait until the id log has @a num entries, then a little longer to catch extra buffers.
 */
static void
_wait_ids (IdLog *log, guint num, guint timeout_ms)
{
  guint len, waited;

  for (waited = 0; waited <= timeout_ms; waited += 10) {
    g_mutex_lock (&log->lock);
    len = log->ids->len;
    g_mutex_unlock (&log->lock);
    if (len >= num)
      break;
    g_usleep (10000);
  }

  g_usleep (200000);
}

/**
 * @brief Adds up the data the elements of a debug category report as dropped from their receive queue.
 */
typedef struct {
  const gchar *category;
  gint dropped;
} DropCounter;

static GMutex drop_counter_lock; /**< guards drop_counter */
static DropCounter *drop_counter; /**< the counter in use, guarded by drop_counter_lock */

/**
 * @brief Debug log function adding up the "Dropped N ..." messages of the category being counted.
 */
static void
_count_dropped (GstDebugCategory *category, GstDebugLevel level,
    const gchar *file, const gchar *function, gint line, GObject *object,
    GstDebugMessage *message, gpointer user_data)
{
  const gchar *text;
  gint num;

  g_mutex_lock (&drop_counter_lock);
  if (drop_counter
      && g_strcmp0 (gst_debug_category_get_name (category), drop_counter->category) == 0) {
    text = gst_debug_message_get (message);
    if (text && g_str_has_prefix (text, "Dropped ")) {
      num = (gint) g_ascii_strtoull (text + 8, NULL, 10);
      g_atomic_int_add (&drop_counter->dropped, num);
    }
  }
  g_mutex_unlock (&drop_counter_lock);
}

/**
 * @brief Start counting the data dropped by the elements of a debug category.
 * The log function is added once and never removed, since removing one leaks the old list in GStreamer.
 */
static void
_drop_counter_start (DropCounter *counter, const gchar *category)
{
  static gsize added = 0;

  if (g_once_init_enter (&added)) {
    gst_debug_add_log_function (_count_dropped, nullptr, nullptr);
    g_once_init_leave (&added, 1);
  }

  counter->category = category;
  counter->dropped = 0;
  gst_debug_set_threshold_for_name (category, GST_LEVEL_DEBUG);

  g_mutex_lock (&drop_counter_lock);
  drop_counter = counter;
  g_mutex_unlock (&drop_counter_lock);
}

/**
 * @brief Stop counting the dropped data.
 */
static void
_drop_counter_stop (DropCounter *counter)
{
  g_mutex_lock (&drop_counter_lock);
  drop_counter = nullptr;
  g_mutex_unlock (&drop_counter_lock);

  gst_debug_unset_threshold_for_name (counter->category);
}

/**
 * @brief Prove that the log function counts the category being counted, then reset the count.
 * Call it once the element registering the category exists: a count of zero says nothing otherwise.
 */
static void
_drop_counter_probe (DropCounter *counter)
{
#ifndef GST_DISABLE_GST_DEBUG
  GstDebugCategory *cat;

  GST_DEBUG_CATEGORY_GET (cat, counter->category);
  EXPECT_NE (cat, nullptr);
  if (cat)
    GST_CAT_DEBUG (cat, "Dropped 1 [probe] log function self-check");
  EXPECT_EQ (g_atomic_int_get (&counter->dropped), 1);
  g_atomic_int_set (&counter->dropped, 0);
#endif
}

/**
 * @brief Wait until the counter reaches @a num, then a little longer to catch extra drops.
 * @return The number of dropped data.
 */
static guint
_wait_dropped (DropCounter *counter, guint num, guint timeout_ms)
{
  guint waited;

  for (waited = 0; waited <= timeout_ms; waited += 10) {
    if ((guint) g_atomic_int_get (&counter->dropped) >= num)
      break;
    g_usleep (10000);
  }

  g_usleep (200000);
  return (guint) g_atomic_int_get (&counter->dropped);
}

/**
 * @brief Pad probe callback that keeps buffers blocked until the probe is removed.
 * @param user_data A gint flag set to 1 once a buffer is blocked (nullable).
 */
static GstPadProbeReturn
_block_buffers (GstPad *pad, GstPadProbeInfo *info, gpointer user_data)
{
  if (user_data)
    g_atomic_int_set ((gint *) user_data, 1);
  return GST_PAD_PROBE_OK;
}

/**
 * @brief Send ten requests (ids 0 to 9) to tensor_query_serversrc while its src pad is blocked, then unblock it.
 * @param max_buffers The max-buffers property of the serversrc.
 * @param[out] log The ids of the requests the serversrc pushed, in order.
 * @param expected The number of requests the serversrc is expected to push.
 * @return The number of requests the serversrc reported as dropped.
 */
static guint
_flood_serversrc (guint max_buffers, IdLog *log, guint expected)
{
  gchar *pipeline;
  GstElement *gstpipe, *element;
  GstPad *pad;
  nns_edge_data_h data[10];
  nns_edge_h client_h;
  DropCounter counter;
  gulong probe_id;
  guint i, port, dropped;

  _drop_counter_start (&counter, "tensor_query_serversrc");

  port = get_available_port ();
  pipeline = g_strdup_printf (
      "tensor_query_serversrc name=srcx host=127.0.0.1 port=%u max-buffers=%u ! "
      "capsfilter caps=\"%s\" ! tee name=t t. ! queue ! tensor_query_serversink async=false "
      "t. ! queue ! fakesink name=sinkx signal-handoffs=true sync=false async=false",
      port, max_buffers, QUERY_TEST_CAPS);
  gstpipe = gst_parse_launch (pipeline, nullptr);
  g_free (pipeline);
  EXPECT_NE (gstpipe, nullptr);
  if (!gstpipe) {
    _drop_counter_stop (&counter);
    return 0;
  }
  _drop_counter_probe (&counter);

  element = gst_bin_get_by_name (GST_BIN (gstpipe), "sinkx");
  g_signal_connect (element, "handoff", (GCallback) _log_id, log);
  gst_object_unref (element);

  element = gst_bin_get_by_name (GST_BIN (gstpipe), "srcx");
  pad = gst_element_get_static_pad (element, "src");
  gst_object_unref (element);
  probe_id = gst_pad_add_probe (pad,
      (GstPadProbeType) (GST_PAD_PROBE_TYPE_BLOCK | GST_PAD_PROBE_TYPE_BUFFER),
      _block_buffers, nullptr, nullptr);

  EXPECT_EQ (setPipelineStateSync (gstpipe, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT), 0);

  /* The serversrc takes one request and blocks pushing it; the others wait in its queue. */
  for (i = 0; i < 10; i++)
    data[i] = _make_id_data (i);
  client_h = _raw_client_send (port, data, 10);

  dropped = _wait_dropped (&counter, 10 - 1 - max_buffers, (max_buffers > 0) ? 5000 : 500);
  gst_pad_remove_probe (pad, probe_id);
  gst_object_unref (pad);
  _wait_ids (log, expected, 5000);

  nns_edge_release_handle (client_h);
  EXPECT_EQ (setPipelineStateSync (gstpipe, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT), 0);
  gst_object_unref (gstpipe);
  _drop_counter_stop (&counter);

  return dropped;
}

/**
 * @brief Without max-buffers, tensor_query_serversrc keeps every request that arrives while the pipeline is busy.
 */
TEST (tensorQuery, serverSrcKeepsAllRequestsByDefault)
{
  IdLog log;
  guint i;

  g_mutex_init (&log.lock);
  log.ids = g_array_new (FALSE, FALSE, sizeof (guint8));

  EXPECT_EQ (_flood_serversrc (0, &log, 10), 0U);

  EXPECT_EQ (log.ids->len, 10U);
  for (i = 0; i < log.ids->len; i++)
    EXPECT_EQ (g_array_index (log.ids, guint8, i), i);

  g_array_free (log.ids, TRUE);
  g_mutex_clear (&log.lock);
}

/**
 * @brief tensor_query_serversrc with max-buffers keeps the latest requests of a client out-running the pipeline.
 */
TEST (tensorQuery, serverSrcMaxBuffersDropsOldest_n)
{
  IdLog log;
  guint dropped, len;

#ifdef GST_DISABLE_GST_DEBUG
  GTEST_SKIP () << "The dropped requests are counted with the GStreamer debug log.";
#endif

  g_mutex_init (&log.lock);
  log.ids = g_array_new (FALSE, FALSE, sizeof (guint8));

  /**
   * Usually one request is taken before the pad blocks, 3 stay queued and 6 are dropped.
   * If all ten arrive before the element waits on its queue, 7 are dropped and 3 pushed.
   * Either way nothing is lost unaccounted and the last three pushed are the latest.
   */
  dropped = _flood_serversrc (3, &log, 3);
  EXPECT_GE (dropped, 6U);
  EXPECT_LE (dropped, 7U);

  len = log.ids->len;
  EXPECT_EQ (len + dropped, 10U);
  ASSERT_GE (len, 3U);
  EXPECT_EQ (g_array_index (log.ids, guint8, len - 3), 7U);
  EXPECT_EQ (g_array_index (log.ids, guint8, len - 2), 8U);
  EXPECT_EQ (g_array_index (log.ids, guint8, len - 1), 9U);

  g_array_free (log.ids, TRUE);
  g_mutex_clear (&log.lock);
}

/**
 * @brief Wait until the raw peer received @a num data.
 * @return TRUE if it did before the timeout.
 */
static gboolean
_wait_requests (RawPeer *peer, guint num, guint timeout_ms)
{
  guint waited, requests = 0;

  for (waited = 0; waited <= timeout_ms; waited += 10) {
    g_mutex_lock (&peer->lock);
    requests = peer->requests;
    g_mutex_unlock (&peer->lock);
    if (requests >= num)
      break;
    g_usleep (10000);
  }

  return (requests >= num);
}

/**
 * @brief Let two answers wait in the receive queue of tensor_query_client (max-request=1, no timeout).
 * The client sends two requests before any answer, the raw server answers both (ids 1 and 2),
 * then the client gets a third and a fourth input.
 * @param max_buffers The max-buffers property of the client.
 * @param[out] log The ids of the answers the client pushed, in order.
 * @param[out] dropped The number of answers the client reported as dropped.
 * @return TRUE if the client sent the third input to the server.
 */
static gboolean
_answer_client_twice (guint max_buffers, IdLog *log, guint *dropped)
{
  gchar *pipeline, *caps_str, *port_str, *client_id;
  GstElement *gstpipe, *element, *appsrc;
  nns_edge_h server_h = nullptr;
  nns_edge_data_h answer;
  DropCounter counter;
  RawPeer peer;
  guint i, port;
  gboolean third_request = FALSE;

  g_mutex_init (&peer.lock);
  peer.client_id = nullptr;
  peer.requests = 0;
  _drop_counter_start (&counter, "tensor_query_client");

  port = get_available_port ();
  EXPECT_EQ (nns_edge_create_handle ("rawserver", NNS_EDGE_CONNECT_TYPE_TCP,
                 NNS_EDGE_NODE_TYPE_QUERY_SERVER, &server_h),
      NNS_EDGE_ERROR_NONE);
  nns_edge_set_event_callback (server_h, _raw_peer_event_cb, &peer);
  nns_edge_set_info (server_h, "HOST", "127.0.0.1");
  port_str = g_strdup_printf ("%u", port);
  nns_edge_set_info (server_h, "PORT", port_str);
  g_free (port_str);
  caps_str = g_strdup_printf ("@query_server_src_caps@%s@query_server_sink_caps@%s",
      QUERY_TEST_CAPS, QUERY_TEST_CAPS);
  nns_edge_set_info (server_h, "CAPS", caps_str);
  g_free (caps_str);
  EXPECT_EQ (nns_edge_start (server_h), NNS_EDGE_ERROR_NONE);

  pipeline = g_strdup_printf ("appsrc name=appsrc caps=\"%s\" ! "
                              "tensor_query_client dest-host=127.0.0.1 dest-port=%u max-request=1 max-buffers=%u ! "
                              "fakesink name=sinkx signal-handoffs=true sync=false async=false",
      QUERY_TEST_CAPS, port, max_buffers);
  gstpipe = gst_parse_launch (pipeline, nullptr);
  g_free (pipeline);
  EXPECT_NE (gstpipe, nullptr);
  if (!gstpipe)
    goto done;

  _drop_counter_probe (&counter);

  element = gst_bin_get_by_name (GST_BIN (gstpipe), "sinkx");
  g_signal_connect (element, "handoff", (GCallback) _log_id, log);
  gst_object_unref (element);

  EXPECT_EQ (setPipelineStateSync (gstpipe, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT), 0);
  appsrc = gst_bin_get_by_name (GST_BIN (gstpipe), "appsrc");

  /* Two requests are pending before any answer arrives. */
  for (i = 1; i <= 2; i++) {
    EXPECT_EQ (gst_app_src_push_buffer (GST_APP_SRC (appsrc), _static_input ()), GST_FLOW_OK);
    EXPECT_TRUE (_wait_requests (&peer, i, 5000));
  }

  g_mutex_lock (&peer.lock);
  client_id = g_strdup (peer.client_id);
  g_mutex_unlock (&peer.lock);
  for (i = 1; i <= 2; i++) {
    answer = _make_id_data (i);
    nns_edge_data_set_info (answer, "client_id", client_id);
    EXPECT_EQ (nns_edge_send (server_h, answer), NNS_EDGE_ERROR_NONE);
    nns_edge_data_destroy (answer);
  }
  g_free (client_id);

  *dropped = _wait_dropped (&counter, 1, (max_buffers > 0) ? 5000 : 500);

  /* The third input goes to the server only if the client counts no more than one pending request. */
  EXPECT_EQ (gst_app_src_push_buffer (GST_APP_SRC (appsrc), _static_input ()), GST_FLOW_OK);
  third_request = _wait_requests (&peer, 3, (max_buffers > 0) ? 5000 : 500);
  EXPECT_EQ (gst_app_src_push_buffer (GST_APP_SRC (appsrc), _static_input ()), GST_FLOW_OK);
  _wait_ids (log, 2, 1000);
  gst_object_unref (appsrc);

  EXPECT_EQ (setPipelineStateSync (gstpipe, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT), 0);
  gst_object_unref (gstpipe);

done:
  nns_edge_release_handle (server_h);
  _drop_counter_stop (&counter);
  g_free (peer.client_id);
  g_mutex_clear (&peer.lock);

  return third_request;
}

/**
 * @brief Without max-buffers, tensor_query_client keeps every answer and pushes them in order.
 */
TEST (tensorQuery, clientKeepsAllAnswersByDefault)
{
  IdLog log;
  guint dropped = 1;

  g_mutex_init (&log.lock);
  log.ids = g_array_new (FALSE, FALSE, sizeof (guint8));

  /* Both answers are pending, so max-request=1 holds the third input back. */
  EXPECT_FALSE (_answer_client_twice (0, &log, &dropped));
  EXPECT_EQ (dropped, 0U);

  ASSERT_EQ (log.ids->len, 2U);
  EXPECT_EQ (g_array_index (log.ids, guint8, 0), 1U);
  EXPECT_EQ (g_array_index (log.ids, guint8, 1), 2U);

  g_array_free (log.ids, TRUE);
  g_mutex_clear (&log.lock);
}

/**
 * @brief tensor_query_client with max-buffers keeps the latest answer and no longer counts a dropped one as pending.
 */
TEST (tensorQuery, clientMaxBuffersDropsOldest_n)
{
  IdLog log;
  guint dropped = 0;

#ifdef GST_DISABLE_GST_DEBUG
  GTEST_SKIP () << "The dropped answers are counted with the GStreamer debug log.";
#endif

  g_mutex_init (&log.lock);
  log.ids = g_array_new (FALSE, FALSE, sizeof (guint8));

  /* The dropped answer is not pending anymore, so max-request=1 lets the third input go. */
  EXPECT_TRUE (_answer_client_twice (1, &log, &dropped));
  EXPECT_EQ (dropped, 1U);

  ASSERT_GE (log.ids->len, 1U);
  EXPECT_EQ (g_array_index (log.ids, guint8, 0), 2U);

  g_array_free (log.ids, TRUE);
  g_mutex_clear (&log.lock);
}

/**
 * @brief Make a paused tensor_query_client that is ready to take buffers on its sink pad.
 * @param dest_port The port of the server to connect to.
 * @param[out] sinkpad The sink pad of the client, unref after use.
 * @return The client element, set its state to NULL and unref after use.
 */
static GstElement *
_make_bare_client (guint dest_port, GstPad **sinkpad)
{
  GstElement *client;
  GstSegment segment;

  client = gst_element_factory_make ("tensor_query_client", nullptr);
  EXPECT_NE (client, nullptr);
  g_object_set (client, "port", 0U, "dest-host", "127.0.0.1", "dest-port", dest_port, nullptr);
  EXPECT_EQ (gst_element_set_state (client, GST_STATE_PAUSED), GST_STATE_CHANGE_SUCCESS);

  *sinkpad = gst_element_get_static_pad (client, "sink");
  gst_segment_init (&segment, GST_FORMAT_TIME);
  EXPECT_TRUE (gst_pad_send_event (*sinkpad, gst_event_new_stream_start ("bare-client")));
  EXPECT_TRUE (gst_pad_send_event (*sinkpad, gst_event_new_segment (&segment)));

  return client;
}

/**
 * @brief Send a caps event to the sink pad of a bare tensor_query_client.
 * @return TRUE if the client accepted the caps, which means it connected to the server.
 */
static gboolean
_send_caps (GstPad *sinkpad, const gchar *caps_str)
{
  GstCaps *caps = gst_caps_from_string (caps_str);
  gboolean accepted = gst_pad_send_event (sinkpad, gst_event_new_caps (caps));

  gst_caps_unref (caps);
  return accepted;
}

/**
 * @brief tensor_query_client drops a buffer that comes before any caps, it has no edge handle then.
 */
TEST (tensorQuery, clientChainWithoutCaps_n)
{
  GstElement *client;
  GstPad *sinkpad;

  client = _make_bare_client (get_available_port (), &sinkpad);

  EXPECT_EQ (gst_pad_chain (sinkpad, _static_input ()), GST_FLOW_OK);

  gst_object_unref (sinkpad);
  EXPECT_EQ (gst_element_set_state (client, GST_STATE_NULL), GST_STATE_CHANGE_SUCCESS);
  gst_object_unref (client);
}

/**
 * @brief tensor_query_client drops a buffer that comes after it failed to connect to the server.
 */
TEST (tensorQuery, clientChainWithoutServer_n)
{
  const gchar *caps = "other/tensors,format=(string)static,num_tensors=(int)1,"
                      "dimensions=(string)4,types=(string)uint8,framerate=(fraction)0/1";
  GstElement *client;
  GstPad *sinkpad;

  client = _make_bare_client (get_available_port (), &sinkpad);
  EXPECT_FALSE (_send_caps (sinkpad, caps));

  EXPECT_EQ (gst_pad_chain (sinkpad, _static_input ()), GST_FLOW_OK);

  gst_object_unref (sinkpad);
  EXPECT_EQ (gst_element_set_state (client, GST_STATE_NULL), GST_STATE_CHANGE_SUCCESS);
  gst_object_unref (client);
}

/**
 * @brief tensor_query_client with connect-type HYBRID refuses the caps without a broker and keeps no handle.
 */
TEST (tensorQuery, clientHybridWithoutBroker_n)
{
  const gchar *caps = "other/tensors,format=(string)static,num_tensors=(int)1,"
                      "dimensions=(string)4,types=(string)uint8,framerate=(fraction)0/1";
  GstElement *client;
  GstPad *sinkpad;
  int i;

  client = _make_bare_client (get_available_port (), &sinkpad);
  gst_util_set_object_arg (G_OBJECT (client), "connect-type", "HYBRID");
  g_object_set (client, "topic", "hybridTopic", nullptr);

  /* Every caps event tries again with a new handle. */
  for (i = 0; i < 2; i++) {
    EXPECT_FALSE (_send_caps (sinkpad, caps));
    EXPECT_EQ (((GstTensorQueryClient *) client)->edge_h, (nns_edge_h) NULL);
  }

  EXPECT_EQ (gst_pad_chain (sinkpad, _static_input ()), GST_FLOW_OK);

  gst_object_unref (sinkpad);
  EXPECT_EQ (gst_element_set_state (client, GST_STATE_NULL), GST_STATE_CHANGE_SUCCESS);
  gst_object_unref (client);
}

/**
 * @brief tensor_query_client sends its client id with a request, and drops a buffer after new caps failed to reconnect.
 */
TEST (tensorQuery, clientChainAfterFailedReconnect_n)
{
  const gchar *caps = "other/tensors,format=(string)static,num_tensors=(int)1,"
                      "dimensions=(string)4,types=(string)uint8,framerate=(fraction)0/1";
  const gchar *new_caps
      = "other/tensors,format=(string)static,num_tensors=(int)1,"
        "dimensions=(string)8,types=(string)uint8,framerate=(fraction)0/1";
  GstElement *client;
  GstPad *sinkpad;
  nns_edge_h server_h = nullptr;
  RawPeer peer;
  gchar *caps_info, *port_str;
  guint port = get_available_port ();

  g_mutex_init (&peer.lock);
  peer.client_id = nullptr;
  peer.requests = 0;

  EXPECT_EQ (nns_edge_create_handle ("rawserver", NNS_EDGE_CONNECT_TYPE_TCP,
                 NNS_EDGE_NODE_TYPE_QUERY_SERVER, &server_h),
      NNS_EDGE_ERROR_NONE);
  nns_edge_set_event_callback (server_h, _raw_peer_event_cb, &peer);
  nns_edge_set_info (server_h, "HOST", "127.0.0.1");
  port_str = g_strdup_printf ("%u", port);
  nns_edge_set_info (server_h, "PORT", port_str);
  g_free (port_str);
  caps_info = g_strdup_printf (
      "@query_server_src_caps@%s@query_server_sink_caps@%s", caps, caps);
  nns_edge_set_info (server_h, "CAPS", caps_info);
  g_free (caps_info);
  EXPECT_EQ (nns_edge_start (server_h), NNS_EDGE_ERROR_NONE);

  client = _make_bare_client (port, &sinkpad);

  /* Connected: the request reaches the server with the client id. */
  EXPECT_TRUE (_send_caps (sinkpad, caps));
  EXPECT_EQ (gst_pad_chain (sinkpad, _static_input ()), GST_FLOW_OK);
  EXPECT_TRUE (_wait_requests (&peer, 1U, 5000U));
  g_mutex_lock (&peer.lock);
  EXPECT_NE (peer.client_id, nullptr);
  g_mutex_unlock (&peer.lock);

  /* The server is gone: new caps close the old handle and cannot open another one. */
  nns_edge_release_handle (server_h);
  EXPECT_FALSE (_send_caps (sinkpad, new_caps));

  EXPECT_EQ (gst_pad_chain (sinkpad, _static_input ()), GST_FLOW_OK);
  g_mutex_lock (&peer.lock);
  EXPECT_EQ (peer.requests, 1U);
  g_mutex_unlock (&peer.lock);

  gst_object_unref (sinkpad);
  EXPECT_EQ (gst_element_set_state (client, GST_STATE_NULL), GST_STATE_CHANGE_SUCCESS);
  gst_object_unref (client);

  g_free (peer.client_id);
  g_mutex_clear (&peer.lock);
}

/**
 * @brief A tensor_query_client pipeline and the tensor_query_serversrc -> tensor_query_serversink pipeline it queries.
 */
typedef struct {
  GstElement *server; /**< the server pipeline */
  GstElement *client; /**< the client pipeline */
  guint answers; /**< the number of answers the client pushed */
  guint port; /**< the port of the server */
} RoundTrip;

/** The time to wait for an answer that has to come, long enough for a slow run under valgrind. */
#define ROUND_TRIP_ANSWER_MS 10000U

/**
 * @brief Wait until a server can listen on @a port again.
 * nnstreamer-edge binds its listener without SO_REUSEADDR, so a connection the stopped
 * server accepted holds the port until the client notices it is closed and closes its end.
 * @return TRUE if the port is free within @a timeout_ms.
 */
static gboolean
_wait_port_free (guint port, guint timeout_ms)
{
  struct sockaddr_in sin = {};
  guint waited;
  gint sock, ret;

  sin.sin_family = AF_INET;
  sin.sin_addr.s_addr = htonl (INADDR_LOOPBACK);
  sin.sin_port = htons (port);

  for (waited = 0; waited <= timeout_ms; waited += 10) {
    sock = socket (AF_INET, SOCK_STREAM, 0);
    if (sock < 0)
      return FALSE;

    ret = bind (sock, (struct sockaddr *) &sin, sizeof (sin));
    close (sock);
    if (ret == 0)
      return TRUE;

    g_usleep (10000);
  }

  return FALSE;
}

/**
 * @brief Start a server pipeline and a client pipeline that queries it.
 * @param max_request The max-request property of the client.
 */
static void
_round_trip_start (RoundTrip *rt, guint max_request)
{
  gchar *pipeline;
  GstElement *sink;
  guint port = get_available_port ();

  rt->answers = 0;
  rt->port = port;

  pipeline = g_strdup_printf ("tensor_query_serversrc name=srcx host=127.0.0.1 port=%u ! "
                              "capsfilter name=cf caps=\"%s\" ! tensor_query_serversink async=false",
      port, QUERY_TEST_CAPS);
  rt->server = gst_parse_launch (pipeline, nullptr);
  g_free (pipeline);
  ASSERT_NE (rt->server, nullptr);

  pipeline = g_strdup_printf ("appsrc name=appsrc caps=\"%s\" ! "
                              "tensor_query_client name=clientx port=0 dest-host=127.0.0.1 dest-port=%u "
                              "timeout=%u max-request=%u ! tensor_sink name=sinkx async=false",
      QUERY_TEST_CAPS, port, ROUND_TRIP_ANSWER_MS, max_request);
  rt->client = gst_parse_launch (pipeline, nullptr);
  g_free (pipeline);
  ASSERT_NE (rt->client, nullptr);

  sink = gst_bin_get_by_name (GST_BIN (rt->client), "sinkx");
  g_signal_connect (sink, "new-data", (GCallback) _count_new_data, &rt->answers);
  gst_object_unref (sink);

  EXPECT_EQ (setPipelineStateSync (rt->server, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT),
      0);
  EXPECT_EQ (setPipelineStateSync (rt->client, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT),
      0);
}

/**
 * @brief Set the stopped server pipeline of a round trip to PLAYING again.
 */
static void
_round_trip_play_server (RoundTrip *rt)
{
  EXPECT_TRUE (_wait_port_free (rt->port, 5000));
  EXPECT_EQ (setPipelineStateSync (rt->server, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT),
      0);
}

/**
 * @brief Stop and free the pipelines of a round trip.
 */
static void
_round_trip_stop (RoundTrip *rt)
{
  EXPECT_EQ (setPipelineStateSync (rt->client, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT), 0);
  EXPECT_EQ (setPipelineStateSync (rt->server, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT), 0);
  gst_object_unref (rt->client);
  gst_object_unref (rt->server);
}

/**
 * @brief Push one request of @a size bytes into the client and wait until it
 * pushes one more answer. The client pushes an answer only while it handles a
 * buffer and waits for an answer for its timeout, so the client waits as long
 * as this function does. Otherwise a late answer would be pushed with the next
 * request instead.
 * @return TRUE if the answer came within @a timeout_ms.
 */
static gboolean
_round_trip_push (RoundTrip *rt, guint timeout_ms, gsize size = 4)
{
  GstElement *appsrc, *client;
  guint waited, before = (guint) g_atomic_int_get (&rt->answers);

  client = gst_bin_get_by_name (GST_BIN (rt->client), "clientx");
  g_object_set (client, "timeout", timeout_ms, nullptr);
  gst_object_unref (client);

  appsrc = gst_bin_get_by_name (GST_BIN (rt->client), "appsrc");
  EXPECT_EQ (gst_app_src_push_buffer (GST_APP_SRC (appsrc),
                 gst_buffer_new_wrapped (g_malloc0 (size), size)),
      GST_FLOW_OK);
  gst_object_unref (appsrc);

  for (waited = 0; waited < timeout_ms; waited += 10) {
    if ((guint) g_atomic_int_get (&rt->answers) > before)
      return TRUE;
    g_usleep (10000);
  }

  return ((guint) g_atomic_int_get (&rt->answers) > before);
}

/**
 * @brief Push requests until the client pushes an answer again, it may take a few after the server restarts.
 * @return TRUE if a request was answered within @a tries requests.
 */
static gboolean
_round_trip_push_until_answered (RoundTrip *rt, guint tries)
{
  guint i;

  for (i = 0; i < tries; i++) {
    if (_round_trip_push (rt, 2000))
      return TRUE;
  }

  return FALSE;
}

/**
 * @brief Pop the warnings and the errors waiting on the bus of @a pipeline.
 * Both are popped in one pass: popping one type discards the messages of the other.
 * @param[out] warnings The number of warnings popped (nullable).
 * @return The number of errors popped.
 */
static guint
_pop_bus_errors (GstElement *pipeline, guint *warnings)
{
  GstBus *bus = gst_element_get_bus (pipeline);
  GstMessage *msg;
  guint num_errors = 0, num_warnings = 0;

  while ((msg = gst_bus_pop_filtered (bus, (GstMessageType) (GST_MESSAGE_WARNING | GST_MESSAGE_ERROR)))
         != nullptr) {
    if (GST_MESSAGE_TYPE (msg) == GST_MESSAGE_ERROR)
      num_errors++;
    else
      num_warnings++;
    gst_message_unref (msg);
  }
  gst_object_unref (bus);

  if (warnings)
    *warnings = num_warnings;
  return num_errors;
}

/**
 * @brief tensor_query_client gets answers from a real server, and again after the server pipeline restarts.
 */
TEST (tensorQuery, clientRoundTripAfterServerRestart)
{
  RoundTrip rt;
  guint i;

  _round_trip_start (&rt, 2U);

  for (i = 0; i < 3U; i++)
    EXPECT_TRUE (_round_trip_push (&rt, ROUND_TRIP_ANSWER_MS));
  EXPECT_EQ ((guint) g_atomic_int_get (&rt.answers), 3U);

  EXPECT_EQ (setPipelineStateSync (rt.server, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT), 0);
  _round_trip_play_server (&rt);

  EXPECT_TRUE (_round_trip_push_until_answered (&rt, 10U));
  for (i = 0; i < 3U; i++)
    EXPECT_TRUE (_round_trip_push (&rt, ROUND_TRIP_ANSWER_MS));

  EXPECT_EQ (_pop_bus_errors (rt.client, nullptr), 0U);
  _round_trip_stop (&rt);
}

/**
 * @brief tensor_query_client forgets the requests the server never answered before it restarted.
 * With max-request=1, two unanswered requests make the client drop its input until they are answered.
 */
TEST (tensorQuery, clientRoundTripAfterRestartWithUnansweredRequests)
{
  RoundTrip rt;
  GstElement *srcx;
  GstPad *pad;
  gulong probe_id;
  guint i;

  _round_trip_start (&rt, 1U);
  EXPECT_TRUE (_round_trip_push (&rt, ROUND_TRIP_ANSWER_MS));

  /* The server takes the requests but does not answer them. */
  srcx = gst_bin_get_by_name (GST_BIN (rt.server), "srcx");
  pad = gst_element_get_static_pad (srcx, "src");
  gst_object_unref (srcx);
  probe_id = gst_pad_add_probe (pad,
      (GstPadProbeType) (GST_PAD_PROBE_TYPE_BLOCK | GST_PAD_PROBE_TYPE_BUFFER),
      _block_buffers, nullptr, nullptr);

  for (i = 0; i < 4U; i++)
    EXPECT_FALSE (_round_trip_push (&rt, 400));

  /* Stopping the server flushes the blocked request; the restarted one answers. */
  EXPECT_EQ (setPipelineStateSync (rt.server, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT), 0);
  gst_pad_remove_probe (pad, probe_id);
  gst_object_unref (pad);
  _round_trip_play_server (&rt);

  EXPECT_TRUE (_round_trip_push_until_answered (&rt, 10U));
  EXPECT_TRUE (_round_trip_push (&rt, ROUND_TRIP_ANSWER_MS));

  EXPECT_EQ (_pop_bus_errors (rt.client, nullptr), 0U);
  _round_trip_stop (&rt);
}

/**
 * @brief tensor_query_client posts one warning and drops its input while the server is down.
 */
TEST (tensorQuery, clientWarnsOnceWhileServerDown_n)
{
  RoundTrip rt;
  guint i, warnings;

  _round_trip_start (&rt, 2U);
  EXPECT_TRUE (_round_trip_push (&rt, ROUND_TRIP_ANSWER_MS));

  EXPECT_EQ (setPipelineStateSync (rt.server, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT), 0);

  for (i = 0; i < 4U; i++)
    EXPECT_FALSE (_round_trip_push (&rt, 400));
  EXPECT_EQ ((guint) g_atomic_int_get (&rt.answers), 1U);

  EXPECT_EQ (_pop_bus_errors (rt.client, &warnings), 0U);
  EXPECT_EQ (warnings, 1U);
  _round_trip_stop (&rt);
}

/**
 * @brief tensor_query_client posts a warning again when it loses the connection after it reconnected.
 */
TEST (tensorQuery, clientWarnsForEachLostConnection)
{
  RoundTrip rt;
  guint round, warnings;

  _round_trip_start (&rt, 2U);
  EXPECT_TRUE (_round_trip_push (&rt, ROUND_TRIP_ANSWER_MS));

  for (round = 0; round < 2U; round++) {
    EXPECT_EQ (setPipelineStateSync (rt.server, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT), 0);
    EXPECT_FALSE (_round_trip_push (&rt, 400));
    EXPECT_FALSE (_round_trip_push (&rt, 400));
    EXPECT_EQ (_pop_bus_errors (rt.client, &warnings), 0U);
    EXPECT_EQ (warnings, 1U);

    _round_trip_play_server (&rt);
    EXPECT_TRUE (_round_trip_push_until_answered (&rt, 10U));
  }

  EXPECT_EQ (_pop_bus_errors (rt.client, nullptr), 0U);
  _round_trip_stop (&rt);
}

/**
 * @brief tensor_query_client connecting with new caps forgets that the old connection was lost,
 * so it posts a warning again when the new connection is lost.
 */
TEST (tensorQuery, clientWarnsAgainAfterNewCaps)
{
  RoundTrip rt;
  GstElement *element;
  GstCaps *caps;
  guint warnings;

  _round_trip_start (&rt, 2U);
  EXPECT_TRUE (_round_trip_push (&rt, ROUND_TRIP_ANSWER_MS));

  EXPECT_EQ (setPipelineStateSync (rt.server, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT), 0);
  EXPECT_FALSE (_round_trip_push (&rt, 400));
  EXPECT_EQ (_pop_bus_errors (rt.client, &warnings), 0U);
  EXPECT_EQ (warnings, 1U);

  /* The server and the client switch to 8-byte tensors: the client opens a new connection. */
  caps = gst_caps_from_string (QUERY_TEST_CAPS_8);
  element = gst_bin_get_by_name (GST_BIN (rt.server), "cf");
  g_object_set (element, "caps", caps, nullptr);
  gst_object_unref (element);
  _round_trip_play_server (&rt);
  element = gst_bin_get_by_name (GST_BIN (rt.client), "appsrc");
  g_object_set (element, "caps", caps, nullptr);
  gst_object_unref (element);
  gst_caps_unref (caps);
  EXPECT_TRUE (_round_trip_push (&rt, ROUND_TRIP_ANSWER_MS, 8));

  EXPECT_EQ (setPipelineStateSync (rt.server, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT), 0);
  EXPECT_FALSE (_round_trip_push (&rt, 400, 8));
  EXPECT_EQ (_pop_bus_errors (rt.client, &warnings), 0U);
  EXPECT_EQ (warnings, 1U);
  _round_trip_stop (&rt);
}

/**
 * @brief tensor_query_client tries to reconnect at most once a second while the
 * server is down, not for every buffer. A raw listener on the server port
 * accepts and closes each connection, so every attempt fails.
 */
TEST (tensorQuery, clientLimitsReconnectAttempts_n)
{
  struct sockaddr_in sin = {};
  RoundTrip rt;
  GstElement *appsrc, *client;
  guint i, waited, warnings, attempts = 0;
  gint listener, conn;

  _round_trip_start (&rt, 2U);
  EXPECT_TRUE (_round_trip_push (&rt, ROUND_TRIP_ANSWER_MS));
  EXPECT_EQ (setPipelineStateSync (rt.server, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT), 0);
  EXPECT_TRUE (_wait_port_free (rt.port, 5000));

  sin.sin_family = AF_INET;
  sin.sin_addr.s_addr = htonl (INADDR_LOOPBACK);
  sin.sin_port = htons (rt.port);
  listener = socket (AF_INET, SOCK_STREAM, 0);
  ASSERT_GE (listener, 0);
  EXPECT_EQ (bind (listener, (struct sockaddr *) &sin, sizeof (sin)), 0);
  EXPECT_EQ (listen (listener, 16), 0);
  fcntl (listener, F_SETFL, fcntl (listener, F_GETFL, 0) | O_NONBLOCK);

  /* The client waits 200 ms for an answer per buffer: 10 buffers take 2 seconds. */
  client = gst_bin_get_by_name (GST_BIN (rt.client), "clientx");
  g_object_set (client, "timeout", 200U, nullptr);
  gst_object_unref (client);
  appsrc = gst_bin_get_by_name (GST_BIN (rt.client), "appsrc");
  for (i = 0; i < 10U; i++)
    EXPECT_EQ (gst_app_src_push_buffer (GST_APP_SRC (appsrc), _static_input ()), GST_FLOW_OK);
  gst_object_unref (appsrc);

  for (waited = 0; waited < 2500; waited += 10) {
    while ((conn = accept (listener, nullptr, nullptr)) >= 0) {
      close (conn);
      attempts++;
    }
    g_usleep (10000);
  }
  close (listener);

  EXPECT_GE (attempts, 1U);
  EXPECT_LE (attempts, 3U);
  EXPECT_EQ ((guint) g_atomic_int_get (&rt.answers), 1U);
  EXPECT_EQ (_pop_bus_errors (rt.client, &warnings), 0U);
  EXPECT_EQ (warnings, 1U);
  _round_trip_stop (&rt);
}

/**
 * @brief tensor_query_client does not reconnect to a server that restarted with caps the client does not fit.
 */
TEST (tensorQuery, clientRefusesRestartedServerWithOtherCaps_n)
{
  RoundTrip rt;
  GstElement *cf;
  GstCaps *caps;
  guint warnings;

  _round_trip_start (&rt, 2U);
  EXPECT_TRUE (_round_trip_push (&rt, ROUND_TRIP_ANSWER_MS));

  EXPECT_EQ (setPipelineStateSync (rt.server, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT), 0);
  cf = gst_bin_get_by_name (GST_BIN (rt.server), "cf");
  caps = gst_caps_from_string (QUERY_TEST_CAPS_8);
  g_object_set (cf, "caps", caps, nullptr);
  gst_caps_unref (caps);
  gst_object_unref (cf);
  _round_trip_play_server (&rt);

  EXPECT_FALSE (_round_trip_push_until_answered (&rt, 4U));
  EXPECT_EQ ((guint) g_atomic_int_get (&rt.answers), 1U);

  EXPECT_EQ (_pop_bus_errors (rt.client, &warnings), 0U);
  EXPECT_EQ (warnings, 1U);
  _round_trip_stop (&rt);
}

/**
 * @brief tensor_query_serversrc does not push the requests it queued before it stopped once it restarts.
 * Their clients are gone with the old connections, so the serversink could not answer them.
 */
TEST (tensorQuery, serverSrcDropsQueuedRequestsOnRestart_n)
{
  gchar *pipeline;
  GstElement *gstpipe, *element;
  GstPad *pad;
  nns_edge_data_h data[2];
  nns_edge_h client_a, client_b;
  DropCounter counter;
  IdLog log;
  gulong probe_id;
  gint blocked = 0;
  guint waited, port = get_available_port ();

#ifdef GST_DISABLE_GST_DEBUG
  GTEST_SKIP () << "The dropped requests are counted with the GStreamer debug log.";
#endif

  g_mutex_init (&log.lock);
  log.ids = g_array_new (FALSE, FALSE, sizeof (guint8));
  _drop_counter_start (&counter, "tensor_query_serversrc");

  pipeline = g_strdup_printf (
      "tensor_query_serversrc name=srcx host=127.0.0.1 port=%u max-buffers=1 ! "
      "capsfilter caps=\"%s\" ! tee name=t t. ! queue ! tensor_query_serversink async=false "
      "t. ! queue ! fakesink name=sinkx signal-handoffs=true sync=false async=false",
      port, QUERY_TEST_CAPS);
  gstpipe = gst_parse_launch (pipeline, nullptr);
  g_free (pipeline);
  ASSERT_NE (gstpipe, nullptr);
  _drop_counter_probe (&counter);

  element = gst_bin_get_by_name (GST_BIN (gstpipe), "sinkx");
  g_signal_connect (element, "handoff", (GCallback) _log_id, &log);
  gst_object_unref (element);

  element = gst_bin_get_by_name (GST_BIN (gstpipe), "srcx");
  pad = gst_element_get_static_pad (element, "src");
  gst_object_unref (element);
  probe_id = gst_pad_add_probe (pad,
      (GstPadProbeType) (GST_PAD_PROBE_TYPE_BLOCK | GST_PAD_PROBE_TYPE_BUFFER),
      _block_buffers, &blocked, nullptr);

  EXPECT_EQ (setPipelineStateSync (gstpipe, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT), 0);

  /* The serversrc blocks pushing request 0, so nothing takes requests from its queue. */
  data[0] = _make_id_data (0);
  client_a = _raw_client_send (port, data, 1);
  for (waited = 0; waited < 5000 && !g_atomic_int_get (&blocked); waited += 10)
    g_usleep (10000);
  EXPECT_TRUE (g_atomic_int_get (&blocked));

  /* Request 2 drops request 1 (max-buffers=1), which shows request 2 is queued. */
  data[0] = _make_id_data (1);
  data[1] = _make_id_data (2);
  client_b = _raw_client_send (port, data, 2);
  EXPECT_EQ (_wait_dropped (&counter, 1, 5000), 1U);
  nns_edge_release_handle (client_a);
  nns_edge_release_handle (client_b);

  EXPECT_EQ (setPipelineStateSync (gstpipe, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT), 0);
  gst_pad_remove_probe (pad, probe_id);
  gst_object_unref (pad);
  EXPECT_TRUE (_wait_port_free (port, 5000));
  EXPECT_EQ (setPipelineStateSync (gstpipe, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT), 0);

  data[0] = _make_id_data (3);
  client_a = _raw_client_send (port, data, 1);
  _wait_ids (&log, 1, 5000);
  nns_edge_release_handle (client_a);

  EXPECT_EQ (log.ids->len, 1U);
  if (log.ids->len > 0) {
    EXPECT_EQ (g_array_index (log.ids, guint8, 0), 3U);
  }
  EXPECT_EQ (_pop_bus_errors (gstpipe, nullptr), 0U);

  EXPECT_EQ (setPipelineStateSync (gstpipe, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT), 0);
  gst_object_unref (gstpipe);
  _drop_counter_stop (&counter);
  g_array_free (log.ids, TRUE);
  g_mutex_clear (&log.lock);
}

/** The number of requests a client leaves unanswered. */
#define UNANSWERED_REQUESTS 100U

/**
 * @brief Holds the buffers of a server pipeline, then lets them pass one by one.
 */
typedef struct {
  gint open; /**< set to 1 to let the buffers pass */
  guint held; /**< the number of buffers that reached the gate */
  DropLog log; /**< the messages logged so far */
} AnswerGate;

/**
 * @brief Pad probe callback that holds a buffer until the gate opens. Until the serversink reports
 * a dropped answer, the buffers pass slowly so that the server notices in between that the client left.
 */
static GstPadProbeReturn
_hold_buffer (GstPad *pad, GstPadProbeInfo *info, gpointer user_data)
{
  AnswerGate *gate = (AnswerGate *) user_data;
  guint waited;

  g_atomic_int_inc ((gint *) &gate->held);
  for (waited = 0; waited < 20000 && !g_atomic_int_get (&gate->open); waited++)
    g_usleep (1000);

  if (g_atomic_int_get (&gate->log.dropped) == 0)
    g_usleep (10000);

  return GST_PAD_PROBE_OK;
}

/**
 * @brief The state of the server when tensor_query_serversink gets the answers to a client that left.
 */
typedef enum {
  SERVER_NO_CLIENT, /**< no client is connected */
  SERVER_OTHER_CLIENT, /**< another client is connected */
  SERVER_RESTARTED, /**< the server was paused and restarted after it got the request */
} ServerState;

/**
 * @brief Client A leaves before tensor_query_serversink answers any of its requests, and client B sends one.
 * @param when The state of the server when it answers client A. For SERVER_RESTARTED the serversrc holds
 * the request itself, since its streaming thread ends if it is idle in the pause.
 * @param[out] answered The number of answers client B received.
 * @return The number of errors the server pipeline posted.
 */
static guint
_serve_after_client_left (ServerState when, guint *answered)
{
  const gboolean restart = (when == SERVER_RESTARTED);
  const gsize sizes[] = { 4 };
  AnswerGate gate = {};
  RawPeer peer = {};
  GstElement *gstpipe, *element;
  GstPad *pad;
  nns_edge_data_h data[UNANSWERED_REQUESTS];
  nns_edge_h client_h;
  gulong probe_id;
  const guint num = restart ? 1U : UNANSWERED_REQUESTS;
  guint i, handler, waited, errors, count = 0, port = get_available_port ();

  *answered = 0;
  gstpipe = _make_serversrc_pipeline (QUERY_TEST_CAPS, port, &count);
  EXPECT_NE (gstpipe, nullptr);
  if (!gstpipe)
    return 0;

  g_mutex_init (&peer.lock);
  handler = g_log_set_handler (
      NULL, (GLogLevelFlags) (G_LOG_LEVEL_WARNING), _count_drop_log, &gate.log);

  element = gst_bin_get_by_name (GST_BIN (gstpipe), restart ? "cf" : "ssink");
  pad = gst_element_get_static_pad (element, restart ? "src" : "sink");
  gst_object_unref (element);
  probe_id = gst_pad_add_probe (pad, GST_PAD_PROBE_TYPE_BUFFER, _hold_buffer, &gate, nullptr);

  EXPECT_EQ (setPipelineStateSync (gstpipe, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT), 0);

  for (i = 0; i < num; i++)
    data[i] = _make_edge_data (sizes, 1);
  client_h = _raw_client_send (port, data, num);
  EXPECT_TRUE (wait_pipeline_process_buffers (restart ? &gate.held : &count, num, 10000));
  nns_edge_release_handle (client_h);

  if (restart) {
    EXPECT_EQ (setPipelineStateSync (gstpipe, GST_STATE_PAUSED, UNITTEST_STATECHANGE_TIMEOUT), 0);
    EXPECT_TRUE (_wait_port_free (port, 5000));
    EXPECT_EQ (setPipelineStateSync (gstpipe, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT), 0);
  }

  data[0] = _make_edge_data (sizes, 1);
  if (when == SERVER_OTHER_CLIENT) {
    client_h = _raw_client_send (port, data, 1, &peer);
    EXPECT_TRUE (wait_pipeline_process_buffers (&count, num + 1U, 10000));
    g_atomic_int_set (&gate.open, 1);
  } else {
    g_atomic_int_set (&gate.open, 1);
    for (waited = 0; waited < 3000 && g_atomic_int_get (&gate.log.dropped) == 0; waited += 10)
      g_usleep (10000);
    /* the element logs reach a GLib log handler unless the platform has a log of its own */
#if !defined(__TIZEN__) && !defined(__ANDROID__)
    EXPECT_GT (g_atomic_int_get (&gate.log.dropped), 0);
#endif
    client_h = _raw_client_send (port, data, 1, &peer);
  }

  if (_wait_requests (&peer, 1U, 5000U))
    *answered = 1U;
  errors = _pop_bus_errors (gstpipe, nullptr);

  nns_edge_release_handle (client_h);
  EXPECT_EQ (setPipelineStateSync (gstpipe, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT), 0);
  g_log_remove_handler (NULL, handler);
  gst_pad_remove_probe (pad, probe_id);
  gst_object_unref (pad);
  gst_object_unref (gstpipe);
  g_free (peer.client_id);
  g_mutex_clear (&peer.lock);

  return errors;
}

/**
 * @brief A client that leaves before it is answered does not stop the server; the next client is answered.
 */
TEST (tensorQuery, serverSinkServesOtherClientsAfterClientLeft)
{
  guint answered = 0;

  EXPECT_EQ (_serve_after_client_left (SERVER_NO_CLIENT, &answered), 0U);
  EXPECT_EQ (answered, 1U);
}

/**
 * @brief The unanswered requests of a client that left do not keep another connected client from its answer.
 */
TEST (tensorQuery, serverSinkServesConnectedClientAfterOtherLeft)
{
  guint answered = 0;

  EXPECT_EQ (_serve_after_client_left (SERVER_OTHER_CLIENT, &answered), 0U);
  EXPECT_EQ (answered, 1U);
}

/**
 * @brief An answer to a request from before a restart does not stop the restarted server; the next client is answered.
 */
TEST (tensorQuery, serverSinkServesClientsAfterRestartWithOldRequest)
{
  guint answered = 0;

  EXPECT_EQ (_serve_after_client_left (SERVER_RESTARTED, &answered), 0U);
  EXPECT_EQ (answered, 1U);
}

/**
 * @brief tensor_query_serversink fails if no tensor_query_serversrc started the server of its id.
 */
TEST (tensorQuery, serverSinkWithoutServerSrc_n)
{
  const gsize sizes[] = { 4 };
  gchar *pipeline;
  GstElement *gstpipe;
  GstMessage *msg;
  GstBus *bus;
  gchar *debug = nullptr;
  nns_edge_data_h data;
  nns_edge_h client_h;
  guint port = get_available_port ();

  /* Only the unpaired serversink is on the thread of the serversrc, which posts the error of the first request. */
  pipeline = g_strdup_printf ("tensor_query_serversrc name=srcx id=1 host=127.0.0.1 port=%u ! capsfilter caps=\"%s\" ! "
                              "tee name=t t. ! queue ! tensor_query_serversink id=1 async=false "
                              "t. ! tensor_query_serversink id=2 async=false",
      port, QUERY_TEST_CAPS);
  gstpipe = gst_parse_launch (pipeline, nullptr);
  g_free (pipeline);
  ASSERT_NE (gstpipe, nullptr);

  EXPECT_EQ (setPipelineStateSync (gstpipe, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT), 0);
  data = _make_edge_data (sizes, 1);
  client_h = _raw_client_send (port, &data, 1);

  bus = gst_element_get_bus (gstpipe);
  msg = gst_bus_timed_pop_filtered (bus, 5 * GST_SECOND, GST_MESSAGE_ERROR);
  gst_object_unref (bus);
  EXPECT_NE (msg, nullptr);
  if (msg) {
    EXPECT_STREQ (GST_MESSAGE_SRC_NAME (msg), "srcx");
    gst_message_parse_error (msg, nullptr, &debug);
    EXPECT_NE (g_strstr_len (debug, -1, "reason error (-5)"), nullptr);
    g_free (debug);
    gst_message_unref (msg);
  }

  nns_edge_release_handle (client_h);
  EXPECT_EQ (setPipelineStateSync (gstpipe, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT), 0);
  gst_object_unref (gstpipe);
}

/**
 * @brief Main GTest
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
