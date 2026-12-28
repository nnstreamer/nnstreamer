/**
 * @file        unittest_datareposrc.cc
 * @date        21 Apr 2023
 * @brief       Unit test for datareposrc
 * @see         https://github.com/nnstreamer/nnstreamer
 * @author      Hyunil Park <hyunil46.park@samsung.com>
 * @bug         No known bugs
 */

#include <gtest/gtest.h>
#include <glib.h>
#include <glib/gstdio.h>
#include <gst/gst.h>
#include <nnstreamer_plugin_api_util.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unittest_util.h>

static const gchar filename[] = "mnist.data";
static const gchar json[] = "mnist.json";

/**
 * @brief Get file path
 */
static gchar *
get_file_path (const gchar *filename)
{
  const gchar *root_path = NULL;
  gchar *file_path = NULL;

  root_path = g_getenv ("NNSTREAMER_SOURCE_ROOT_PATH");

  /** supposed to run test in build directory */
  if (root_path == NULL)
    root_path = "..";

  file_path = g_build_filename (
      root_path, "tests", "test_models", "data", "datarepo", filename, NULL);

  return file_path;
}

/**
 * @brief Bus callback function
 */
static gboolean
bus_callback (GstBus *bus, GstMessage *message, gpointer data)
{
  switch (GST_MESSAGE_TYPE (message)) {
    case GST_MESSAGE_EOS:
    case GST_MESSAGE_ERROR:
      g_main_loop_quit ((GMainLoop *) data);
      break;
    default:
      break;
  }

  return TRUE;
}

/**
 * @brief Callback for tensor sink signal.
 */
static void
new_data_cb (GstElement *element, GstBuffer *buffer, gint *user_data)
{
  (*user_data)++;
  return;
}

/**
 * @brief create sparse tensors file
 */
static void
create_sparse_tensors_test_file (gint file_index)
{
  GstBus *bus;
  GMainLoop *loop;
  g_autofree gchar *file_path = get_file_path (filename);
  g_autofree gchar *json_path = get_file_path (json);
  g_autofree gchar *str_pipeline = g_strdup_printf (
      "datareposrc location=%s json=%s start-sample-index=0 stop-sample-index=9 ! "
      "tensor_sparse_enc ! other/tensors,format=sparse,framerate=0/1 ! "
      "datareposink location=sparse%d.data json=sparse%d.json",
      file_path, json_path, file_index, file_index);

  GstElement *pipeline = gst_parse_launch (str_pipeline, NULL);
  ASSERT_NE (pipeline, nullptr);

  loop = g_main_loop_new (NULL, FALSE);
  bus = gst_pipeline_get_bus (GST_PIPELINE (pipeline));
  ASSERT_NE (bus, nullptr);
  gst_bus_add_watch (bus, bus_callback, loop);
  g_clear_pointer (&bus, gst_object_unref);

  setPipelineStateSync (pipeline, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT);
  g_main_loop_run (loop);

  setPipelineStateSync (pipeline, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT);
  g_clear_pointer (&pipeline, gst_object_unref);
  g_main_loop_unref (loop);
}

/**
 * @brief create flexible tensors file
 */
static void
create_flexible_tensors_test_file (gint fps, gint file_index)
{
  GstBus *bus;
  GMainLoop *loop;
  gint rate_n = fps;
  g_autofree gchar *str_pipeline = g_strdup_printf (
      "videotestsrc num-buffers=10 ! videoconvert ! videoscale ! "
      "video/x-raw,format=RGB,width=176,height=144,framerate=%d/1 ! tensor_converter ! join0.sink_0 "
      "videotestsrc num-buffers=10 ! videoconvert ! videoscale ! "
      "video/x-raw,format=RGB,width=320,height=240,framerate=%d/1 ! tensor_converter ! join0.sink_1 "
      "videotestsrc num-buffers=10 ! videoconvert ! videoscale ! "
      "video/x-raw,format=RGB,width=640,height=480,framerate=%d/1 ! tensor_converter ! join0.sink_2 "
      "join name=join0 ! other/tensors,format=flexible ! "
      "datareposink location=flexible%d.data json=flexible%d.json",
      rate_n, rate_n, rate_n, file_index, file_index);

  GstElement *pipeline = gst_parse_launch (str_pipeline, NULL);
  ASSERT_NE (pipeline, nullptr);

  loop = g_main_loop_new (NULL, FALSE);
  bus = gst_pipeline_get_bus (GST_PIPELINE (pipeline));
  ASSERT_NE (bus, nullptr);
  gst_bus_add_watch (bus, bus_callback, loop);
  g_clear_pointer (&bus, gst_object_unref);

  setPipelineStateSync (pipeline, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT);
  g_main_loop_run (loop);

  setPipelineStateSync (pipeline, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT);
  g_clear_pointer (&pipeline, gst_object_unref);
  g_main_loop_unref (loop);
}

/**
 * @brief create video test file
 */
static void
create_video_test_file ()
{
  GstBus *bus;
  GMainLoop *loop;
  const gchar *str_pipeline = "videotestsrc num-buffers=10 ! "
                              "datareposink location=video1.raw json=video1.json";

  GstElement *pipeline = gst_parse_launch (str_pipeline, NULL);
  ASSERT_NE (pipeline, nullptr);

  loop = g_main_loop_new (NULL, FALSE);
  bus = gst_pipeline_get_bus (GST_PIPELINE (pipeline));
  ASSERT_NE (bus, nullptr);
  gst_bus_add_watch (bus, bus_callback, loop);
  g_clear_pointer (&bus, gst_object_unref);

  setPipelineStateSync (pipeline, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT);
  g_main_loop_run (loop);

  setPipelineStateSync (pipeline, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT);
  g_clear_pointer (&pipeline, gst_object_unref);
  g_main_loop_unref (loop);
}

/**
 * @brief create audio test file
 */
static void
create_audio_test_file (gint file_index)
{
  GstBus *bus;
  GMainLoop *loop;
  g_autofree gchar *str_pipeline = g_strdup_printf (
      "audiotestsrc samplesperbuffer=44100 num-buffers=1 ! "
      "audio/x-raw, format=S16LE, layout=interleaved, rate=44100, channels=1 ! "
      "datareposink location=audio%d.raw json=audio%d.json",
      file_index, file_index);

  GstElement *pipeline = gst_parse_launch (str_pipeline, NULL);
  loop = g_main_loop_new (NULL, FALSE);
  ASSERT_NE (pipeline, nullptr);

  bus = gst_pipeline_get_bus (GST_PIPELINE (pipeline));
  ASSERT_NE (bus, nullptr);
  gst_bus_add_watch (bus, bus_callback, loop);
  g_clear_pointer (&bus, gst_object_unref);

  setPipelineStateSync (pipeline, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT);
  g_main_loop_run (loop);

  setPipelineStateSync (pipeline, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT);
  g_clear_pointer (&pipeline, gst_object_unref);
  g_main_loop_unref (loop);
}

/**
 * @brief create image test file
 */
static void
create_image_test_file ()
{
  GstBus *bus;
  GMainLoop *loop;
  const gchar *str_pipeline = "videotestsrc num-buffers=5 ! pngenc ! "
                              "datareposink location=img_%02d.png json=img.json";

  GstElement *pipeline = gst_parse_launch (str_pipeline, NULL);
  ASSERT_NE (pipeline, nullptr);

  loop = g_main_loop_new (NULL, FALSE);
  bus = gst_pipeline_get_bus (GST_PIPELINE (pipeline));
  ASSERT_NE (bus, nullptr);
  gst_bus_add_watch (bus, bus_callback, loop);
  g_clear_pointer (&bus, gst_object_unref);

  setPipelineStateSync (pipeline, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT);
  g_main_loop_run (loop);

  setPipelineStateSync (pipeline, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT);
  g_clear_pointer (&pipeline, gst_object_unref);
  g_main_loop_unref (loop);
}

/**
 * @brief Test for reading image files
 */
TEST (datareposrc, readImageFiles)
{
  gint buffer_count = 0, i;
  GCallback handler = G_CALLBACK (new_data_cb);
  GstElement *tensor_sink;
  GstBus *bus;
  GMainLoop *loop;
  const gchar *str_pipeline
      = "datareposrc location=img_%02d.png json=img.json start-sample-index=0 stop-sample-index=4 !"
        "pngdec ! tensor_converter ! tensor_sink name=tensor_sink0";

  create_image_test_file ();
  GstElement *pipeline = gst_parse_launch (str_pipeline, NULL);
  ASSERT_NE (pipeline, nullptr);

  tensor_sink = gst_bin_get_by_name (GST_BIN (pipeline), "tensor_sink0");
  ASSERT_NE (tensor_sink, nullptr);
  g_signal_connect (tensor_sink, "new-data", (GCallback) handler, &buffer_count);

  loop = g_main_loop_new (NULL, FALSE);
  bus = gst_pipeline_get_bus (GST_PIPELINE (pipeline));
  ASSERT_NE (bus, nullptr);
  gst_bus_add_watch (bus, bus_callback, loop);
  g_clear_pointer (&bus, gst_object_unref);

  setPipelineStateSync (pipeline, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT);
  g_main_loop_run (loop);

  setPipelineStateSync (pipeline, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT);

  EXPECT_NE (buffer_count, 0);
  handler = NULL;

  g_clear_pointer (&tensor_sink, gst_object_unref);
  g_clear_pointer (&pipeline, gst_object_unref);
  g_main_loop_unref (loop);

  for (i = 0; i < 5; i++) {
    g_autofree gchar *filename = g_strdup_printf ("img_%02d.png", i);
    g_remove (filename);
  }
}

/**
 * @brief Read the images written by create_image_test_file() with the given location and return the number of buffers, or -1 if the pipeline could not start.
 */
static gint
read_image_files (const gchar *location)
{
  gint buffer_count = 0;
  GstElement *pipeline, *src, *tensor_sink;
  GstBus *bus;
  GMainLoop *loop;

  pipeline = gst_parse_launch ("datareposrc name=src json=img.json "
                               "start-sample-index=0 stop-sample-index=4 ! "
                               "pngdec ! tensor_converter ! tensor_sink name=tensor_sink0",
      NULL);
  if (pipeline == NULL)
    return -1;

  src = gst_bin_get_by_name (GST_BIN (pipeline), "src");
  g_object_set (src, "location", location, NULL);
  gst_object_unref (src);

  tensor_sink = gst_bin_get_by_name (GST_BIN (pipeline), "tensor_sink0");
  g_signal_connect (tensor_sink, "new-data", G_CALLBACK (new_data_cb), &buffer_count);
  gst_object_unref (tensor_sink);

  loop = g_main_loop_new (NULL, FALSE);
  bus = gst_pipeline_get_bus (GST_PIPELINE (pipeline));
  gst_bus_add_watch (bus, bus_callback, loop);
  gst_object_unref (bus);

  if (setPipelineStateSync (pipeline, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT) == 0)
    g_main_loop_run (loop);
  else
    buffer_count = -1;

  setPipelineStateSync (pipeline, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT);
  gst_object_unref (pipeline);
  g_main_loop_unref (loop);

  return buffer_count;
}

/**
 * @brief Test the integer placeholders accepted in the image location
 */
TEST (datareposrc, readImageLocationPlaceholders)
{
  const gchar *locations[] = { "img_%02d.png", "img_%02ld.png",
    "img_%02lld.png", "img_%02u.png", "img_%02i.png", "img_%02x.png",
    "img_%.2d.png", "img_%.0002d.png", "img_%1$02d.png" };
  gint i;

  create_image_test_file ();

  for (const auto location : locations)
    EXPECT_EQ (read_image_files (location), 5) << location;

  /* The index may be repeated through "%1$" conversions. */
  for (i = 0; i < 5; i++) {
    g_autofree gchar *filename = g_strdup_printf ("img_%02d.png", i);
    g_autofree gchar *repeated = g_strdup_printf ("rep_%02d_%d.png", i, i);
    g_autofree gchar *data = NULL;
    gsize size;

    ASSERT_TRUE (g_file_get_contents (filename, &data, &size, NULL));
    ASSERT_TRUE (g_file_set_contents (repeated, data, size, NULL));
  }

  EXPECT_EQ (read_image_files ("rep_%1$02d_%1$d.png"), 5);

  for (i = 0; i < 5; i++) {
    g_autofree gchar *filename = g_strdup_printf ("img_%02d.png", i);
    g_autofree gchar *repeated = g_strdup_printf ("rep_%02d_%d.png", i, i);
    g_remove (filename);
    g_remove (repeated);
  }
}

/**
 * @brief Test that the image location is never used as a printf format string
 */
TEST (datareposrc, readImageLocationInvalid_n)
{
  const gchar *locations[] = { "img_%s.png", "img_%n.png", "img_%s%s%s%s%n.png",
    "img_%p.png", "img_%02d_%d.png", "img_%", "img_%1000d.png",
    "img_%.1000d.png", "img_%1$02d_%d.png", "img_%02d_%1$d.png" };
  gint i;

  create_image_test_file ();

  for (const auto location : locations)
    EXPECT_EQ (read_image_files (location), -1) << location;

  for (i = 0; i < 5; i++) {
    g_autofree gchar *filename = g_strdup_printf ("img_%02d.png", i);
    g_remove (filename);
  }
}

/**
 * @brief Test for reading a video raw file
 */
TEST (datareposrc, readVideoRaw)
{
  gint buffer_count = 0;
  GstElement *tensor_sink;
  GstBus *bus;
  GMainLoop *loop;
  GCallback handler = G_CALLBACK (new_data_cb);
  const gchar *str_pipeline
      = "datareposrc location=video1.raw json=video1.json ! tensor_converter ! tensor_sink name=tensor_sink0";

  create_video_test_file ();
  GstElement *pipeline = gst_parse_launch (str_pipeline, NULL);
  ASSERT_NE (pipeline, nullptr);

  tensor_sink = gst_bin_get_by_name (GST_BIN (pipeline), "tensor_sink0");
  ASSERT_NE (tensor_sink, nullptr);
  g_signal_connect (tensor_sink, "new-data", (GCallback) handler, &buffer_count);

  loop = g_main_loop_new (NULL, FALSE);
  bus = gst_pipeline_get_bus (GST_PIPELINE (pipeline));
  ASSERT_NE (bus, nullptr);
  gst_bus_add_watch (bus, bus_callback, loop);
  g_clear_pointer (&bus, gst_object_unref);

  setPipelineStateSync (pipeline, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT);
  g_main_loop_run (loop);

  setPipelineStateSync (pipeline, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT);
  EXPECT_NE (buffer_count, 0);
  handler = NULL;

  g_clear_pointer (&tensor_sink, gst_object_unref);
  g_clear_pointer (&pipeline, gst_object_unref);
  g_main_loop_unref (loop);

  g_remove ("video1.json");
  g_remove ("video1.raw");
}

/**
 * @brief Test for reading a video raw file
 */
TEST (datareposrc, readAudioRaw)
{
  gchar *data_1 = NULL, *data_2 = NULL;
  gsize size_1, size_2;
  GstBus *bus;
  GMainLoop *loop;
  gint ret = -1;
  gint file_index = 1;
  const gchar *str_pipeline
      = "datareposrc location=audio1.raw json=audio1.json ! tee name=t "
        "t. ! queue ! datareposink location=result.raw json=result.json "
        "t. ! queue ! tensor_sink";

  create_audio_test_file (file_index);
  GstElement *pipeline = gst_parse_launch (str_pipeline, NULL);
  ASSERT_NE (pipeline, nullptr);

  loop = g_main_loop_new (NULL, FALSE);
  bus = gst_pipeline_get_bus (GST_PIPELINE (pipeline));
  ASSERT_NE (bus, nullptr);
  gst_bus_add_watch (bus, bus_callback, loop);
  g_clear_pointer (&bus, gst_object_unref);

  setPipelineStateSync (pipeline, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT);
  g_main_loop_run (loop);

  setPipelineStateSync (pipeline, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT);

  g_clear_pointer (&pipeline, gst_object_unref);
  g_main_loop_unref (loop);

  if (!g_file_get_contents ("aduio1.raw", &data_1, &size_1, NULL)) {
    goto error;
  }

  if (!g_file_get_contents ("result.raw", &data_2, &size_2, NULL)) {
    goto error;
  }
  EXPECT_EQ (size_1, size_2);
  g_clear_pointer (&data_1, g_free);
  g_clear_pointer (&data_2, g_free);

  if (!g_file_get_contents ("audio1.json", &data_1, &size_1, NULL)) {
    goto error;
  }

  if (!g_file_get_contents ("result.json", &data_2, &size_2, NULL)) {
    goto error;
  }
  ret = g_strcmp0 (data_1, data_2);
  EXPECT_EQ (ret, 0);
error:
  g_clear_pointer (&data_1, g_free);
  g_clear_pointer (&data_2, g_free);
  g_remove ("audio1.json");
  g_remove ("audio1.raw");
  g_remove ("result.json");
  g_remove ("result.raw");
}

/**
 * @brief Test for reading a file with invalid param (JSON path)
 */
TEST (datareposrc, invalidJsonPath0_n)
{
  GstElement *datareposrc = NULL;
  const gchar *str_pipeline = "datareposrc name=datareposrc ! fakesink";

  GstElement *pipeline = gst_parse_launch (str_pipeline, NULL);
  ASSERT_NE (pipeline, nullptr);

  datareposrc = gst_bin_get_by_name (GST_BIN (pipeline), "datareposrc");
  ASSERT_NE (datareposrc, nullptr);

  g_object_set (GST_OBJECT (datareposrc), "location", "video1.raw", NULL);
  /* set invalid param */
  g_object_set (GST_OBJECT (datareposrc), "json", NULL, NULL);

  /* state change failure is expected */
  EXPECT_NE (setPipelineStateSync (pipeline, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT), 0);

  gst_element_set_state (pipeline, GST_STATE_NULL);
  g_clear_pointer (&datareposrc, gst_object_unref);
  g_clear_pointer (&pipeline, gst_object_unref);
}

/**
 * @brief Test for reading a file with invalid param (JSON path)
 */
TEST (datareposrc, invalidJsonPath1_n)
{
  GstElement *datareposrc = NULL;
  const gchar *str_pipeline = "datareposrc name=datareposrc ! fakesink";

  GstElement *pipeline = gst_parse_launch (str_pipeline, NULL);
  ASSERT_NE (pipeline, nullptr);

  datareposrc = gst_bin_get_by_name (GST_BIN (pipeline), "datareposrc");
  ASSERT_NE (datareposrc, nullptr);

  g_object_set (GST_OBJECT (datareposrc), "location", "video1.raw", NULL);
  /* set invalid param */
  g_object_set (GST_OBJECT (datareposrc), "json", "no_search_file", NULL);

  /* state change failure is expected */
  EXPECT_NE (setPipelineStateSync (pipeline, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT), 0);

  setPipelineStateSync (pipeline, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT);

  gst_element_set_state (pipeline, GST_STATE_NULL);
  g_clear_pointer (&datareposrc, gst_object_unref);
  g_clear_pointer (&pipeline, gst_object_unref);
}

/**
 * @brief Test for reading a file with invalid param (File path)
 */
TEST (datareposrc, invalidFilePath0_n)
{
  GstElement *datareposrc = NULL;
  const gchar *str_pipeline = "datareposrc name=datareposrc ! fakesink";

  GstElement *pipeline = gst_parse_launch (str_pipeline, NULL);
  ASSERT_NE (pipeline, nullptr);

  datareposrc = gst_bin_get_by_name (GST_BIN (pipeline), "datareposrc");
  ASSERT_NE (datareposrc, nullptr);

  g_object_set (GST_OBJECT (datareposrc), "json", "video1.json", NULL);
  /* set invalid param */
  g_object_set (GST_OBJECT (datareposrc), "location", NULL, NULL);

  /* state change failure is expected */
  EXPECT_NE (setPipelineStateSync (pipeline, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT), 0);

  gst_element_set_state (pipeline, GST_STATE_NULL);
  g_clear_pointer (&datareposrc, gst_object_unref);
  g_clear_pointer (&pipeline, gst_object_unref);
}

/**
 * @brief Test for reading a file with invalid param (File path)
 */
TEST (datareposrc, invalidFilePath1_n)
{
  GstElement *datareposrc = NULL;
  const gchar *str_pipeline = "datareposrc name=datareposrc ! fakesink";

  GstElement *pipeline = gst_parse_launch (str_pipeline, NULL);
  ASSERT_NE (pipeline, nullptr);

  datareposrc = gst_bin_get_by_name (GST_BIN (pipeline), "datareposrc");
  ASSERT_NE (datareposrc, nullptr);

  g_object_set (GST_OBJECT (datareposrc), "json", "video1.json", NULL);
  /* set invalid param */
  g_object_set (GST_OBJECT (datareposrc), "location", "no_search_file", NULL);

  /* state change failure is expected */
  EXPECT_NE (setPipelineStateSync (pipeline, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT), 0);

  gst_element_set_state (pipeline, GST_STATE_NULL);
  g_clear_pointer (&datareposrc, gst_object_unref);
  g_clear_pointer (&pipeline, gst_object_unref);
}

/**
 * @brief Test for reading a file with invalid param (caps)
 */
TEST (datareposrc, invalidCapsWithoutJSON_n)
{
  GstElement *datareposrc = NULL;
  const gchar *str_pipeline = "datareposrc name=datareposrc ! fakesink";

  GstElement *pipeline = gst_parse_launch (str_pipeline, NULL);
  ASSERT_NE (pipeline, nullptr);

  datareposrc = gst_bin_get_by_name (GST_BIN (pipeline), "datareposrc");
  ASSERT_NE (datareposrc, nullptr);

  g_object_set (GST_OBJECT (datareposrc), "location", "video1.raw", NULL);
  /* set invalid param */
  g_object_set (GST_OBJECT (datareposrc), "caps", NULL, NULL);

  /* state change failure is expected */
  EXPECT_NE (setPipelineStateSync (pipeline, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT), 0);

  gst_element_set_state (pipeline, GST_STATE_NULL);
  g_clear_pointer (&datareposrc, gst_object_unref);
  g_clear_pointer (&pipeline, gst_object_unref);
}

/**
 * @brief Test for reading a tensors file
 * the number of total sample(mnist.data) is 10 (0~9)
 * the number tensors is 2 and indices (0,1), default is (0,1)
 * the default epochs is 1,
 * the default shuffle is TRUE.
 * can remove start-sample-index, epochs, tensors-sequence, shuffle property.
 */
TEST (datareposrc, readTensors)
{
  GstBus *bus;
  GMainLoop *loop;
  g_autofree gchar *file_path = get_file_path (filename);
  g_autofree gchar *json_path = get_file_path (json);
  GstElement *datareposrc = NULL;
  gchar *get_str;
  guint get_value;
  g_autofree gchar *str_pipeline = g_strdup_printf (
      "datareposrc name=datareposrc location=%s json=%s "
      "start-sample-index=0 stop-sample-index=9 epochs=2 tensors-sequence=0,1 ! "
      "fakesink",
      file_path, json_path);
  GstElement *pipeline = gst_parse_launch (str_pipeline, NULL);
  ASSERT_NE (pipeline, nullptr);

  datareposrc = gst_bin_get_by_name (GST_BIN (pipeline), "datareposrc");
  EXPECT_NE (datareposrc, nullptr);

  loop = g_main_loop_new (NULL, FALSE);
  bus = gst_pipeline_get_bus (GST_PIPELINE (pipeline));
  ASSERT_NE (bus, nullptr);
  gst_bus_add_watch (bus, bus_callback, loop);
  g_clear_pointer (&bus, gst_object_unref);

  g_object_get (datareposrc, "location", &get_str, NULL);
  EXPECT_STREQ (get_str, file_path);
  g_clear_pointer (&get_str, g_free);

  g_object_get (datareposrc, "json", &get_str, NULL);
  EXPECT_STREQ (get_str, json_path);
  g_clear_pointer (&get_str, g_free);

  g_object_get (datareposrc, "tensors-sequence", &get_str, NULL);
  EXPECT_STREQ (get_str, "0,1");
  g_clear_pointer (&get_str, g_free);

  g_object_get (datareposrc, "is-shuffle", &get_value, NULL);
  ASSERT_EQ (get_value, 1U);

  EXPECT_EQ (setPipelineStateSync (pipeline, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT), 0);

  g_main_loop_run (loop);

  EXPECT_EQ (setPipelineStateSync (pipeline, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT), 0);

  g_clear_pointer (&datareposrc, gst_object_unref);
  g_clear_pointer (&pipeline, gst_object_unref);
  g_main_loop_unref (loop);
}

/**
 * @brief Test for reading a file composed of flexible tensors
 * the default shuffle is TRUE.
 */
TEST (datareposrc, readFlexibleTensors)
{
  gchar *data_1 = NULL, *data_2 = NULL;
  gsize size_1, size_2;
  gint fps = 10, ret = -1;
  GstBus *bus;
  const gchar *str_pipeline = NULL;
  GMainLoop *loop;
  gint file_index = 0;
  str_pipeline = "datareposrc location=flexible0.data json=flexible0.json ! tee name=t "
                 "t. ! queue ! datareposink location=result.data json=result.json "
                 "t. ! queue ! tensor_sink";

  create_flexible_tensors_test_file (fps, file_index);
  GstElement *pipeline = gst_parse_launch (str_pipeline, NULL);
  ASSERT_NE (pipeline, nullptr);

  loop = g_main_loop_new (NULL, FALSE);
  bus = gst_pipeline_get_bus (GST_PIPELINE (pipeline));
  ASSERT_NE (bus, nullptr);
  gst_bus_add_watch (bus, bus_callback, loop);
  g_clear_pointer (&bus, gst_object_unref);

  setPipelineStateSync (pipeline, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT);
  g_main_loop_run (loop);

  setPipelineStateSync (pipeline, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT);

  g_clear_pointer (&pipeline, gst_object_unref);
  g_main_loop_unref (loop);

  if (!g_file_get_contents ("flexible.raw", &data_1, &size_1, NULL)) {
    goto error;
  }

  if (!g_file_get_contents ("result.raw", &data_2, &size_2, NULL)) {
    goto error;
  }
  EXPECT_EQ (size_1, size_2);
  g_clear_pointer (&data_1, g_free);
  g_clear_pointer (&data_2, g_free);

  if (!g_file_get_contents ("flexible.json", &data_1, &size_1, NULL)) {
    goto error;
  }

  if (!g_file_get_contents ("result.json", &data_2, &size_2, NULL)) {
    goto error;
  }
  ret = g_strcmp0 (data_1, data_2);
  EXPECT_EQ (ret, 0);
error:
  g_clear_pointer (&data_1, g_free);
  g_clear_pointer (&data_2, g_free);
  g_remove ("flexible0.json");
  g_remove ("flexible0.data");
  g_remove ("result.json");
  g_remove ("result.data");
}


/**
 * @brief Framerate Test for reading a file composed of flexible tensors
 */
TEST (datareposrc, fps30ReadFlexibleTensors)
{
  gint fps = 30;
  gint total_samples = 30;
  guint64 start_time, end_time;
  gdouble elapsed_time, stream_duration;
  GstElement *tensor_sink;
  GstBus *bus;
  GMainLoop *loop;
  gint file_index = 1;
  gint buffer_count = 0, no_sync_count = 0;
  const gchar *str_pipeline
      = "datareposrc location=flexible1.data json=flexible1.json ! queue ! tensor_sink name=tensor_sink0 sync=true";

  create_flexible_tensors_test_file (fps, file_index);
  GstElement *pipeline = gst_parse_launch (str_pipeline, NULL);
  ASSERT_NE (pipeline, nullptr);

  loop = g_main_loop_new (NULL, FALSE);
  bus = gst_pipeline_get_bus (GST_PIPELINE (pipeline));
  ASSERT_NE (bus, nullptr);
  gst_bus_add_watch (bus, bus_callback, loop);
  g_clear_pointer (&bus, gst_object_unref);

  tensor_sink = gst_bin_get_by_name (GST_BIN (pipeline), "tensor_sink0");
  ASSERT_NE (tensor_sink, nullptr);
  g_signal_connect (tensor_sink, "new-data", G_CALLBACK (new_data_cb), &buffer_count);

  start_time = g_get_monotonic_time ();

  setPipelineStateSync (pipeline, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT);
  g_main_loop_run (loop);

  setPipelineStateSync (pipeline, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT);
  end_time = g_get_monotonic_time ();
  elapsed_time = (end_time - start_time) / (double) G_USEC_PER_SEC;

  /* join ends the stream only after every source does, so nothing is lost. */
  ASSERT_EQ (buffer_count, total_samples);
  stream_duration = (buffer_count - 1) / (gdouble) fps;

  g_print ("Elapsed time: %.6f second (%d buffers)\n", elapsed_time, buffer_count);
  EXPECT_LT (stream_duration * 0.9, elapsed_time);

  g_clear_pointer (&tensor_sink, gst_object_unref);
  g_clear_pointer (&pipeline, gst_object_unref);
  g_main_loop_unref (loop);

  pipeline = gst_parse_launch (str_pipeline, NULL);
  ASSERT_NE (pipeline, nullptr);

  loop = g_main_loop_new (NULL, FALSE);
  bus = gst_pipeline_get_bus (GST_PIPELINE (pipeline));
  ASSERT_NE (bus, nullptr);
  gst_bus_add_watch (bus, bus_callback, loop);
  g_clear_pointer (&bus, gst_object_unref);

  tensor_sink = gst_bin_get_by_name (GST_BIN (pipeline), "tensor_sink0");
  ASSERT_NE (tensor_sink, nullptr);
  g_object_set (GST_OBJECT (tensor_sink), "sync", FALSE, NULL);
  g_signal_connect (tensor_sink, "new-data", G_CALLBACK (new_data_cb), &no_sync_count);

  start_time = g_get_monotonic_time ();

  setPipelineStateSync (pipeline, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT);
  g_main_loop_run (loop);

  setPipelineStateSync (pipeline, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT);
  end_time = g_get_monotonic_time ();
  elapsed_time = (end_time - start_time) / (double) G_USEC_PER_SEC;

  g_print ("Elapsed time: %.6f second (%d buffers)\n", elapsed_time, no_sync_count);
  EXPECT_EQ (no_sync_count, total_samples);
  /* Without sync the same samples are read without waiting for the clock. */
  EXPECT_LT (elapsed_time, stream_duration * 0.5);

  g_clear_pointer (&tensor_sink, gst_object_unref);
  g_clear_pointer (&pipeline, gst_object_unref);
  g_main_loop_unref (loop);

  g_remove ("flexible1.json");
  g_remove ("flexible1.data");
}

/**
 * @brief Test for reading a file composed of sparse tensors
 * the default shuffle is TRUE.
 */
TEST (datareposrc, readSparseTensors)
{
  g_autofree gchar *sparse_data = NULL, *sample_data = NULL;
  gsize size, org_size = 31760;
  gint buffer_count = 0;
  GstElement *tensor_sink;
  GstBus *bus;
  const gchar *str_pipeline = NULL;
  GMainLoop *loop;
  gint file_index = 0;
  GCallback handler = G_CALLBACK (new_data_cb);
  str_pipeline = "datareposrc location=sparse0.data json=sparse0.json ! tensor_sparse_dec ! "
                 "other/tensors, format=static, num_tensors=2, framerate=0/1, "
                 "dimensions=1:1:784:1.1:1:10:1, types=\"float32,float32\" ! tee name= t "
                 "t. ! queue ! filesink location=sample0.data "
                 "t. ! queue ! tensor_sink name=tensor_sink0";

  create_sparse_tensors_test_file (file_index);
  GstElement *pipeline = gst_parse_launch (str_pipeline, NULL);
  ASSERT_NE (pipeline, nullptr);

  tensor_sink = gst_bin_get_by_name (GST_BIN (pipeline), "tensor_sink0");
  ASSERT_NE (tensor_sink, nullptr);

  g_signal_connect (tensor_sink, "new-data", (GCallback) handler, &buffer_count);

  loop = g_main_loop_new (NULL, FALSE);
  bus = gst_pipeline_get_bus (GST_PIPELINE (pipeline));
  ASSERT_NE (bus, nullptr);
  gst_bus_add_watch (bus, bus_callback, loop);
  g_clear_pointer (&bus, gst_object_unref);

  setPipelineStateSync (pipeline, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT);
  g_main_loop_run (loop);

  setPipelineStateSync (pipeline, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT);
  EXPECT_NE (buffer_count, 0);
  handler = NULL;

  g_clear_pointer (&tensor_sink, gst_object_unref);
  g_clear_pointer (&pipeline, gst_object_unref);
  g_main_loop_unref (loop);

  if (!g_file_get_contents ("sparse.data", &sparse_data, &size, NULL)) {
    goto error;
  }
  EXPECT_LT (size, org_size);

  if (!g_file_get_contents ("sample.data", &sample_data, &size, NULL)) {
    goto error;
  }
  EXPECT_EQ (size, org_size);
error:
  g_remove ("sparse0.json");
  g_remove ("sparse0.data");
  g_remove ("sample0.data");
}

/**
 * @brief Test for reading a tensors file with Caps property
 */
TEST (datareposrc, readTensorsNoJSONWithCapsParam)
{
  GstBus *bus;
  GMainLoop *loop;
  GstElement *datareposrc = NULL;
  gchar *get_str;
  guint get_value;
  g_autofree gchar *file_path = get_file_path (filename);
  g_autofree gchar *str_pipeline = g_strdup_printf (
      "datareposrc name=datareposrc location=%s "
      "start-sample-index=0 stop-sample-index=9 epochs=2 tensors-sequence=0,1 "
      "caps =\"other/tensors, format=(string)static, framerate=(fraction)0/1, "
      "num_tensors=(int)2, dimensions=(string)1:1:784:1.1:1:10:1, types=(string)float32.float32\" ! "
      "fakesink",
      file_path);

  GstElement *pipeline = gst_parse_launch (str_pipeline, NULL);
  ASSERT_NE (pipeline, nullptr);

  datareposrc = gst_bin_get_by_name (GST_BIN (pipeline), "datareposrc");
  EXPECT_NE (datareposrc, nullptr);

  loop = g_main_loop_new (NULL, FALSE);
  bus = gst_pipeline_get_bus (GST_PIPELINE (pipeline));
  ASSERT_NE (bus, nullptr);
  gst_bus_add_watch (bus, bus_callback, loop);
  g_clear_pointer (&bus, gst_object_unref);

  g_object_get (datareposrc, "location", &get_str, NULL);
  EXPECT_STREQ (get_str, file_path);
  g_clear_pointer (&get_str, g_free);

  g_object_get (datareposrc, "tensors-sequence", &get_str, NULL);
  EXPECT_STREQ (get_str, "0,1");
  g_clear_pointer (&get_str, g_free);

  g_object_get (datareposrc, "is-shuffle", &get_value, NULL);
  ASSERT_EQ (get_value, 1U);

  EXPECT_EQ (setPipelineStateSync (pipeline, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT), 0);

  g_main_loop_run (loop);

  EXPECT_EQ (setPipelineStateSync (pipeline, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT), 0);

  gst_element_set_state (pipeline, GST_STATE_NULL);
  g_clear_pointer (&datareposrc, gst_object_unref);
  g_clear_pointer (&pipeline, gst_object_unref);
  g_main_loop_unref (loop);
}

/**
 * @brief Test for reading a file with invalid param (start-sample-index)
 * the number of total sample(mnist.data) is 1000 (0~999)
 */
TEST (datareposrc, invalidStartSampleIndex0_n)
{
  GstElement *datareposrc = NULL;
  int idx_out_of_range = 1000;
  g_autofree gchar *file_path = get_file_path (filename);
  g_autofree gchar *json_path = get_file_path (json);
  g_autofree gchar *str_pipeline
      = g_strdup_printf ("datareposrc name=datareposrc location=%s json=%s "
                         "stop-sample-index=9 epochs=2 tensors-sequence=0,1 ! fakesink",
          file_path, json_path);

  GstElement *pipeline = gst_parse_launch (str_pipeline, NULL);
  ASSERT_NE (pipeline, nullptr);
  datareposrc = gst_bin_get_by_name (GST_BIN (pipeline), "datareposrc");
  ASSERT_NE (datareposrc, nullptr);

  /* set invalid param */
  g_object_set (GST_OBJECT (datareposrc), "start-sample-index", idx_out_of_range, NULL);

  /* state change failure is expected */
  EXPECT_NE (setPipelineStateSync (pipeline, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT), 0);

  gst_element_set_state (pipeline, GST_STATE_NULL);
  g_clear_pointer (&datareposrc, gst_object_unref);
  g_clear_pointer (&pipeline, gst_object_unref);
}

/**
 * @brief Test for reading a file with invalid param (start-sample-index)
 * the number of total sample(mnist.data) is 10 (0~9)
 */
TEST (datareposrc, invalidStartSampleIndex1_n)
{
  GstElement *datareposrc = NULL;
  gint idx_out_of_range = -1;
  guint get_value;
  g_autofree gchar *file_path = get_file_path (filename);
  g_autofree gchar *json_path = get_file_path (json);
  g_autofree gchar *str_pipeline
      = g_strdup_printf ("datareposrc name=datareposrc location=%s json=%s "
                         "stop-sample-index=9 epochs=2 tensors-sequence=0,1 ! fakesink",
          file_path, json_path);

  GstElement *pipeline = gst_parse_launch (str_pipeline, NULL);
  ASSERT_NE (pipeline, nullptr);
  datareposrc = gst_bin_get_by_name (GST_BIN (pipeline), "datareposrc");
  ASSERT_NE (datareposrc, nullptr);

  /* set invalid param */
  g_object_set (GST_OBJECT (datareposrc), "start-sample-index", idx_out_of_range, NULL);
  /** value "-1" of type 'gint' is invalid or out of range for property
     'start-sample-index' of type 'gint' default value is set */
  g_object_get (GST_OBJECT (datareposrc), "start-sample-index", &get_value, NULL);
  EXPECT_EQ (get_value, 0U);

  gst_element_set_state (pipeline, GST_STATE_NULL);
  g_clear_pointer (&datareposrc, gst_object_unref);
  g_clear_pointer (&pipeline, gst_object_unref);
}

/**
 * @brief Test for reading a file with invalid param (stop-sample-index)
 * the number of total sample(mnist.data) is 1000 (0~999)
 */
TEST (datareposrc, invalidStopSampleIndex0_n)
{
  GstElement *datareposrc = NULL;
  guint idx_out_of_range = 1000;
  g_autofree gchar *file_path = get_file_path (filename);
  g_autofree gchar *json_path = get_file_path (json);
  g_autofree gchar *str_pipeline
      = g_strdup_printf ("datareposrc name=datareposrc location=%s json=%s "
                         "start-sample-index=0 epochs=2 tensors-sequence=0,1 ! fakesink",
          file_path, json_path);

  GstElement *pipeline = gst_parse_launch (str_pipeline, NULL);
  ASSERT_NE (pipeline, nullptr);
  datareposrc = gst_bin_get_by_name (GST_BIN (pipeline), "datareposrc");
  ASSERT_NE (datareposrc, nullptr);

  g_object_set (GST_OBJECT (datareposrc), "stop-sample-index", idx_out_of_range, NULL);

  /* state change failure is expected */
  EXPECT_NE (setPipelineStateSync (pipeline, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT), 0);

  gst_element_set_state (pipeline, GST_STATE_NULL);
  g_clear_pointer (&datareposrc, gst_object_unref);
  g_clear_pointer (&pipeline, gst_object_unref);
}

/**
 * @brief Test for reading a file with invalid param (start-sample-index)
 * the number of total sample(mnist.data) is 10 (0~9)
 */
TEST (datareposrc, invalidStopSampleIndex1_n)
{
  GstElement *datareposrc = NULL;
  gint idx_out_of_range = -1;
  guint get_value;
  g_autofree gchar *file_path = get_file_path (filename);
  g_autofree gchar *json_path = get_file_path (json);
  g_autofree gchar *str_pipeline
      = g_strdup_printf ("datareposrc name=datareposrc location=%s json=%s "
                         "start-sample-index=0 epochs=2 tensors-sequence=0,1 ! fakesink",
          file_path, json_path);

  GstElement *pipeline = gst_parse_launch (str_pipeline, NULL);
  ASSERT_NE (pipeline, nullptr);
  datareposrc = gst_bin_get_by_name (GST_BIN (pipeline), "datareposrc");
  ASSERT_NE (datareposrc, nullptr);

  /* set invalid param */
  g_object_set (GST_OBJECT (datareposrc), "stop-sample-index", idx_out_of_range, NULL);
  /** value "-1" of type 'gint' is invalid or out of range for property
     'start-sample-index' of type 'gint' default value is set */
  g_object_get (GST_OBJECT (datareposrc), "stop-sample-index", &get_value, NULL);
  EXPECT_EQ (get_value, 0U);

  gst_element_set_state (pipeline, GST_STATE_NULL);
  g_clear_pointer (&datareposrc, gst_object_unref);
  g_clear_pointer (&pipeline, gst_object_unref);
}

/**
 * @brief Test for reading a file with invalid param (epochs)
 */
TEST (datareposrc, invalidEpochs0_n)
{
  GstElement *datareposrc = NULL;
  gint invalid_epochs = -1;
  guint get_value;
  g_autofree gchar *file_path = get_file_path (filename);
  g_autofree gchar *json_path = get_file_path (json);
  g_autofree gchar *str_pipeline = g_strdup_printf (
      "datareposrc name=datareposrc location=%s json=%s "
      "start-sample-index=0 stop-sample-index=9 tensors-sequence=0,1 ! fakesink",
      file_path, json_path);

  GstElement *pipeline = gst_parse_launch (str_pipeline, NULL);
  ASSERT_NE (pipeline, nullptr);
  datareposrc = gst_bin_get_by_name (GST_BIN (pipeline), "datareposrc");
  ASSERT_NE (datareposrc, nullptr);

  /* set invalid param */
  g_object_set (GST_OBJECT (datareposrc), "epochs", invalid_epochs, NULL);
  /** value "-1" of type 'gint' is invalid or out of range for property
     'start-sample-index' of type 'gint' default value is set */
  g_object_get (GST_OBJECT (datareposrc), "epochs", &get_value, NULL);
  EXPECT_EQ (get_value, 1U);

  gst_element_set_state (pipeline, GST_STATE_NULL);
  g_clear_pointer (&datareposrc, gst_object_unref);
  g_clear_pointer (&pipeline, gst_object_unref);
}

/**
 * @brief Test for reading a file with invalid param (epochs)
 */
TEST (datareposrc, invalidEpochs1_n)
{
  GstElement *datareposrc = NULL;
  guint invalid_epochs = 0;
  g_autofree gchar *file_path = get_file_path (filename);
  g_autofree gchar *json_path = get_file_path (json);
  g_autofree gchar *str_pipeline = g_strdup_printf (
      "datareposrc name=datareposrc location=%s json=%s "
      "start-sample-index=0 stop-sample-index=9 tensors-sequence=0,1 ! fakesink",
      file_path, json_path);

  GstElement *pipeline = gst_parse_launch (str_pipeline, NULL);
  ASSERT_NE (pipeline, nullptr);
  datareposrc = gst_bin_get_by_name (GST_BIN (pipeline), "datareposrc");
  ASSERT_NE (datareposrc, nullptr);

  /* set invalid param */
  g_object_set (GST_OBJECT (datareposrc), "epochs", invalid_epochs, NULL);

  /* state change failure is expected */
  EXPECT_NE (setPipelineStateSync (pipeline, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT), 0);

  gst_element_set_state (pipeline, GST_STATE_NULL);
  g_clear_pointer (&datareposrc, gst_object_unref);
  g_clear_pointer (&pipeline, gst_object_unref);
}

/**
 * @brief Test for reading a file with invalid param (tensors-sequence)
 * the number tensors is 2 and indices (0,1)
 */
TEST (datareposrc, invalidTensorsSequence0_n)
{
  GstElement *datareposrc = NULL;
  g_autofree gchar *file_path = get_file_path (filename);
  g_autofree gchar *json_path = get_file_path (json);
  g_autofree gchar *str_pipeline
      = g_strdup_printf ("datareposrc name=datareposrc location=%s json=%s "
                         "start-sample-index=0 stop-sample-index=9 ! fakesink",
          file_path, json_path);

  GstElement *pipeline = gst_parse_launch (str_pipeline, NULL);
  ASSERT_NE (pipeline, nullptr);
  datareposrc = gst_bin_get_by_name (GST_BIN (pipeline), "datareposrc");
  ASSERT_NE (datareposrc, nullptr);

  /* set invalid param */
  g_object_set (GST_OBJECT (datareposrc), "tensors-sequence", "1,0,2", NULL);

  /* state change failure is expected */
  EXPECT_NE (setPipelineStateSync (pipeline, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT), 0);

  gst_element_set_state (pipeline, GST_STATE_NULL);
  g_clear_pointer (&datareposrc, gst_object_unref);
  g_clear_pointer (&pipeline, gst_object_unref);
}

/**
 * @brief Test for reading a file composed of non-flexible tensors
 * the default shuffle is TRUE.
 */
TEST (datareposrc, readInvalidFlexibleTensors_n)
{
  gint buffer_count = 0;
  gint fps = 10;
  GstBus *bus;
  GMainLoop *loop;
  GCallback handler = G_CALLBACK (new_data_cb);
  const gchar *str_pipeline
      = "datareposrc location=audio2.raw json=flexible2.json ! tensor_sink name=tensor_sink0";
  GstElement *tensor_sink;
  gint file_index = 2;

  create_flexible_tensors_test_file (fps, file_index);
  create_audio_test_file (file_index);

  GstElement *pipeline = gst_parse_launch (str_pipeline, NULL);
  ASSERT_NE (pipeline, nullptr);

  tensor_sink = gst_bin_get_by_name (GST_BIN (pipeline), "tensor_sink0");
  ASSERT_NE (tensor_sink, nullptr);
  g_signal_connect (tensor_sink, "new-data", (GCallback) handler, &buffer_count);

  loop = g_main_loop_new (NULL, FALSE);
  bus = gst_pipeline_get_bus (GST_PIPELINE (pipeline));
  ASSERT_NE (bus, nullptr);
  gst_bus_add_watch (bus, bus_callback, loop);
  g_clear_pointer (&bus, gst_object_unref);

  /* EXPECT_EQ not checked due to internal data stream error */
  setPipelineStateSync (pipeline, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT);
  g_main_loop_run (loop);

  setPipelineStateSync (pipeline, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT);

  /* Internal data stream error */
  EXPECT_EQ (buffer_count, 0);
  handler = NULL;

  g_clear_pointer (&tensor_sink, gst_object_unref);
  g_clear_pointer (&pipeline, gst_object_unref);
  g_main_loop_unref (loop);

  g_remove ("audio2.json");
  g_remove ("audio2.raw");
  g_remove ("flexible2.json");
  g_remove ("flexible2.data");
}

/**
 * @brief Test for reading a file composed of non-sparse tensors
 * the default shuffle is TRUE.
 */
TEST (datareposrc, readInvalidSparseTensors_n)
{
  gint buffer_count = 0;
  GstBus *bus;
  GMainLoop *loop;
  GCallback handler = G_CALLBACK (new_data_cb);
  const gchar *str_pipeline
      = "datareposrc location=audio3.raw json=sparse3.json ! tensor_sink name=tensor_sink0";
  GstElement *tensor_sink;
  gint file_index = 3;

  create_sparse_tensors_test_file (file_index);
  create_audio_test_file (file_index);

  GstElement *pipeline = gst_parse_launch (str_pipeline, NULL);
  ASSERT_NE (pipeline, nullptr);

  tensor_sink = gst_bin_get_by_name (GST_BIN (pipeline), "tensor_sink0");
  ASSERT_NE (tensor_sink, nullptr);
  g_signal_connect (tensor_sink, "new-data", (GCallback) handler, &buffer_count);

  loop = g_main_loop_new (NULL, FALSE);
  bus = gst_pipeline_get_bus (GST_PIPELINE (pipeline));
  ASSERT_NE (bus, nullptr);
  gst_bus_add_watch (bus, bus_callback, loop);
  g_clear_pointer (&bus, gst_object_unref);

  /* EXPECT_EQ not checked due to internal data stream error */
  setPipelineStateSync (pipeline, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT);
  g_main_loop_run (loop);

  setPipelineStateSync (pipeline, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT);

  /* Internal data stream error */
  EXPECT_EQ (buffer_count, 0);
  handler = NULL;

  g_clear_pointer (&tensor_sink, gst_object_unref);
  g_clear_pointer (&pipeline, gst_object_unref);
  g_main_loop_unref (loop);

  g_remove ("audio3.json");
  g_remove ("audio3.raw");
  g_remove ("sparse3.json");
  g_remove ("sparse3.data");
}

#define REPO_DATA "crafted.data"
#define REPO_JSON "crafted.json"
#define REPO_FLEX_CAPS "other/tensors,format=flexible,framerate=0/1"
#define REPO_PAYLOAD_SIZE 4U
#define REPO_TENSOR_SIZE (128U + REPO_PAYLOAD_SIZE)

/**
 * @brief Outcome of a pipeline run in the crafted-repository tests.
 */
typedef struct {
  GMainLoop *loop;
  GstMessageType type; /**< first EOS or ERROR, GST_MESSAGE_UNKNOWN on timeout */
  gchar *error_src; /**< name of the element that posted the first error */
  GQuark error_domain; /**< domain of the first error */
  gint error_code; /**< code of the first error */
  gchar error_debug[256]; /**< debug text of the first error */
  guint buffers; /**< buffers that reached the sink */
  guint last_mems; /**< memories in the last buffer */
  gsize last_size; /**< size of the last buffer */
  guint8 last_byte; /**< last byte of the last buffer */
  guint first_sample; /**< sample index of the first buffer (no shuffle) */
  guint tensors; /**< tensors per sample, payload is checked if not zero */
  guint mismatches; /**< memories whose size or payload is unexpected */
  guint json_logs; /**< messages json-glib logged during the run */
} repo_run_s;

/**
 * @brief Payload byte of a tensor in the crafted repository.
 */
static guint8
_repo_payload (guint sample, guint tensor)
{
  return (guint8) (sample * 16 + tensor);
}

/**
 * @brief Write a repository of flexible uint8 tensors, 4 bytes each.
 * @return the size of the data file.
 */
static gsize
_write_flexible_repo (guint num_samples, guint tensors_per_sample)
{
  GstTensorMetaInfo meta;
  gsize size = (gsize) num_samples * tensors_per_sample * REPO_TENSOR_SIZE;
  g_autofree guint8 *data = (guint8 *) g_malloc0 (size);
  guint8 *pos = data;
  guint s, t;

  gst_tensor_meta_info_init (&meta);
  meta.type = _NNS_UINT8;
  meta.dimension[0] = REPO_PAYLOAD_SIZE;
  meta.format = _NNS_TENSOR_FORMAT_FLEXIBLE;
  EXPECT_EQ (gst_tensor_meta_info_get_header_size (&meta), 128U);

  for (s = 0; s < num_samples; s++) {
    for (t = 0; t < tensors_per_sample; t++) {
      EXPECT_TRUE (gst_tensor_meta_info_update_header (&meta, pos));
      memset (pos + 128, _repo_payload (s, t), REPO_PAYLOAD_SIZE);
      pos += REPO_TENSOR_SIZE;
    }
  }

  EXPECT_TRUE (g_file_set_contents (REPO_DATA, (const gchar *) data, size, NULL));
  return size;
}

/**
 * @brief Build a JSON array body "first, first + step, ..." of @a n entries.
 */
static gchar *
_repo_seq (guint n, guint64 first, guint64 step)
{
  GString *str = g_string_new (NULL);
  guint i;

  for (i = 0; i < n; i++)
    g_string_append_printf (str, "%s%" G_GUINT64_FORMAT, i ? "," : "", first + step * i);

  return g_string_free (str, FALSE);
}

/**
 * @brief Write the JSON of a flexible repository with the given arrays.
 */
static void
_write_flexible_json (const gchar *path, guint64 total_samples,
    const gchar *sample_offset, const gchar *tensor_size, const gchar *tensor_count)
{
  g_autofree gchar *json = g_strdup_printf (
      "{\"gst_caps\":\"%s\",\"total_samples\":%" G_GUINT64_FORMAT ",\"sample_offset\":[%s],"
      "\"tensor_size\":[%s],\"tensor_count\":[%s]}",
      REPO_FLEX_CAPS, total_samples, sample_offset, tensor_size, tensor_count);

  EXPECT_TRUE (g_file_set_contents (path, json, -1, NULL));
}

/**
 * @brief Write the JSON of a valid flexible repository.
 */
static void
_write_valid_flexible_json (const gchar *path, guint num_samples, guint tensors_per_sample)
{
  g_autofree gchar *offsets
      = _repo_seq (num_samples, 0, (guint64) tensors_per_sample * REPO_TENSOR_SIZE);
  g_autofree gchar *sizes
      = _repo_seq (num_samples * tensors_per_sample, REPO_TENSOR_SIZE, 0);
  g_autofree gchar *counts = _repo_seq (num_samples, 0, tensors_per_sample);

  _write_flexible_json (path, num_samples, offsets, sizes, counts);
}

/**
 * @brief Bus callback recording the first EOS or ERROR.
 */
static gboolean
_repo_bus_cb (GstBus *bus, GstMessage *message, gpointer user_data)
{
  repo_run_s *run = (repo_run_s *) user_data;
  GError *err = NULL;
  gchar *debug = NULL;

  switch (GST_MESSAGE_TYPE (message)) {
    case GST_MESSAGE_ERROR:
      if (run->type == GST_MESSAGE_UNKNOWN) {
        gst_message_parse_error (message, &err, &debug);
        run->type = GST_MESSAGE_ERROR;
        run->error_src = g_strdup (GST_OBJECT_NAME (GST_MESSAGE_SRC (message)));
        run->error_domain = err->domain;
        run->error_code = err->code;
        g_strlcpy (run->error_debug, debug ? debug : "", sizeof (run->error_debug));
        g_error_free (err);
        g_free (debug);
      }
      g_main_loop_quit (run->loop);
      break;
    case GST_MESSAGE_EOS:
      if (run->type == GST_MESSAGE_UNKNOWN)
        run->type = GST_MESSAGE_EOS;
      g_main_loop_quit (run->loop);
      break;
    default:
      break;
  }

  return TRUE;
}

/**
 * @brief Timeout callback stopping a pipeline run that never ends.
 */
static gboolean
_repo_timeout_cb (gpointer user_data)
{
  g_main_loop_quit ((GMainLoop *) user_data);
  return G_SOURCE_REMOVE;
}

/**
 * @brief fakesink handoff callback counting buffers and checking the payload.
 */
static void
_repo_handoff_cb (GstElement *element, GstBuffer *buffer, GstPad *pad, gpointer user_data)
{
  repo_run_s *run = (repo_run_s *) user_data;
  guint sample = run->first_sample + run->buffers;
  guint i, n = gst_buffer_n_memory (buffer);
  GstMapInfo map;

  run->buffers++;
  run->last_mems = n;
  run->last_size = gst_buffer_get_size (buffer);
  if (run->last_size > 0)
    gst_buffer_extract (buffer, run->last_size - 1, &run->last_byte, 1);

  if (run->tensors == 0)
    return;

  if (n != run->tensors) {
    run->mismatches++;
    return;
  }

  for (i = 0; i < n; i++) {
    GstMemory *mem = gst_buffer_peek_memory (buffer, i);

    if (!gst_memory_map (mem, &map, GST_MAP_READ)) {
      run->mismatches++;
      continue;
    }
    if (map.size != REPO_TENSOR_SIZE || map.data[128] != _repo_payload (sample, i))
      run->mismatches++;
    gst_memory_unmap (mem, &map);
  }
}

/**
 * @brief Log handler counting what json-glib logs, e.g. an array index out of range.
 */
static void
_repo_json_log_cb (const gchar *domain, GLogLevelFlags level,
    const gchar *message, gpointer user_data)
{
  (*(guint *) user_data)++;
}

/**
 * @brief Prove that the handler counting into @a count receives @a level of @a domain, then reset the count.
 */
static void
_expect_log_handler_live (const gchar *domain, GLogLevelFlags level, guint *count)
{
  GLogLevelFlags fatal_mask = g_log_set_always_fatal ((GLogLevelFlags) G_LOG_FATAL_MASK);

  g_log (domain, level, "[probe] datareposrc test log handler self-check");
  g_log_set_always_fatal (fatal_mask);
  EXPECT_EQ (*count, 1U) << "no live handler for the " << domain << " domain";
  *count = 0;
}

/**
 * @brief Run a pipeline with a fakesink named sink0 until EOS, ERROR or timeout.
 */
static void
_run_repo_pipeline (GstElement *pipeline, repo_run_s *run)
{
  GstElement *sink = gst_bin_get_by_name (GST_BIN (pipeline), "sink0");
  GstBus *bus = gst_pipeline_get_bus (GST_PIPELINE (pipeline));
  guint watch_id, timeout_id, log_id;
  gulong handoff_id;

  ASSERT_NE (sink, nullptr);
  g_object_set (sink, "signal-handoffs", TRUE, NULL);
  handoff_id = g_signal_connect (sink, "handoff", G_CALLBACK (_repo_handoff_cb), run);

  run->loop = g_main_loop_new (NULL, FALSE);
  run->type = GST_MESSAGE_UNKNOWN;
  watch_id = gst_bus_add_watch (bus, _repo_bus_cb, run);
  timeout_id = g_timeout_add (10000, _repo_timeout_cb, run->loop);
  log_id = g_log_set_handler ("Json",
      (GLogLevelFlags) (G_LOG_LEVEL_CRITICAL | G_LOG_LEVEL_WARNING
                        | G_LOG_FLAG_FATAL | G_LOG_FLAG_RECURSION),
      _repo_json_log_cb, &run->json_logs);
  _expect_log_handler_live ("Json", G_LOG_LEVEL_CRITICAL, &run->json_logs);
  _expect_log_handler_live ("Json", G_LOG_LEVEL_WARNING, &run->json_logs);

  if (gst_element_set_state (pipeline, GST_STATE_PLAYING) == GST_STATE_CHANGE_FAILURE)
    run->type = GST_MESSAGE_ANY;
  else
    g_main_loop_run (run->loop);

  gst_element_set_state (pipeline, GST_STATE_NULL);
  g_log_remove_handler ("Json", log_id);
  g_source_remove (watch_id);
  if (run->type != GST_MESSAGE_UNKNOWN)
    g_source_remove (timeout_id);

  g_clear_pointer (&run->loop, g_main_loop_unref);
  g_signal_handler_disconnect (sink, handoff_id);
  gst_object_unref (bus);
  gst_object_unref (sink);
}

/**
 * @brief Read samples [start, stop] of the crafted repository without shuffle.
 */
static void
_read_crafted_repo (guint start, guint stop, repo_run_s *run)
{
  g_autofree gchar *str_pipeline = g_strdup_printf (
      "datareposrc name=src0 location=" REPO_DATA " json=" REPO_JSON
      " is-shuffle=false start-sample-index=%u stop-sample-index=%u ! fakesink name=sink0",
      start, stop);
  GstElement *pipeline = gst_parse_launch (str_pipeline, NULL);

  ASSERT_NE (pipeline, nullptr);
  run->first_sample = start;
  _run_repo_pipeline (pipeline, run);
  gst_object_unref (pipeline);
}

/**
 * @brief Expect that datareposrc refused the repository before pushing anything.
 */
static void
_expect_refused (repo_run_s *run)
{
  EXPECT_EQ (run->type, GST_MESSAGE_ERROR);
  EXPECT_STREQ (run->error_src, "src0");
  EXPECT_EQ (run->error_domain, GST_STREAM_ERROR);
  EXPECT_EQ (run->error_code, GST_STREAM_ERROR_FORMAT);
  EXPECT_EQ (run->buffers, 0U);
  EXPECT_EQ (run->json_logs, 0U);
  g_clear_pointer (&run->error_src, g_free);
  g_remove (REPO_DATA);
  g_remove (REPO_JSON);
}

/**
 * @brief Read a well-formed crafted flexible repository.
 * The last tensor ends exactly at the end of the data file.
 */
TEST (datareposrc, readCraftedFlexibleTensors)
{
  repo_run_s run = {};

  EXPECT_EQ (_write_flexible_repo (4, 2), 8 * REPO_TENSOR_SIZE);
  _write_valid_flexible_json (REPO_JSON, 4, 2);

  run.tensors = 2;
  _read_crafted_repo (0, 3, &run);

  EXPECT_EQ (run.type, GST_MESSAGE_EOS);
  EXPECT_EQ (run.buffers, 4U);
  EXPECT_EQ (run.last_mems, 2U);
  EXPECT_EQ (run.mismatches, 0U);
  EXPECT_EQ (run.json_logs, 0U);
  g_remove (REPO_DATA);
  g_remove (REPO_JSON);
}

/**
 * @brief A sample may carry up to NNS_TENSOR_SIZE_LIMIT flexible tensors.
 */
TEST (datareposrc, readCraftedFlexibleMaxTensors)
{
  repo_run_s run = {};

  _write_flexible_repo (1, NNS_TENSOR_SIZE_LIMIT);
  _write_valid_flexible_json (REPO_JSON, 1, NNS_TENSOR_SIZE_LIMIT);

  _read_crafted_repo (0, 0, &run);

  EXPECT_EQ (run.type, GST_MESSAGE_EOS);
  EXPECT_EQ (run.buffers, 1U);
  g_remove (REPO_DATA);
  g_remove (REPO_JSON);
}

/**
 * @brief A sample with more than NNS_TENSOR_SIZE_LIMIT tensors is refused.
 */
TEST (datareposrc, readCraftedFlexibleTooManyTensors_n)
{
  repo_run_s run = {};

  _write_flexible_repo (1, NNS_TENSOR_SIZE_LIMIT + 1);
  _write_valid_flexible_json (REPO_JSON, 1, NNS_TENSOR_SIZE_LIMIT + 1);

  _read_crafted_repo (0, 0, &run);
  _expect_refused (&run);
}

/**
 * @brief A decreasing tensor_count must not wrap the number of tensors.
 */
TEST (datareposrc, readCraftedFlexibleDecreasingCount_n)
{
  repo_run_s run = {};
  g_autofree gchar *sizes = _repo_seq (8, REPO_TENSOR_SIZE, 0);

  _write_flexible_repo (4, 2);
  _write_flexible_json (REPO_JSON, 4, "0,264,528,792", sizes, "0,4,2,6");

  _read_crafted_repo (1, 1, &run);
  _expect_refused (&run);
}

/**
 * @brief A tensor_count past the tensor_size array is refused.
 */
TEST (datareposrc, readCraftedFlexibleCountPastSizes_n)
{
  repo_run_s run = {};
  g_autofree gchar *sizes = _repo_seq (8, REPO_TENSOR_SIZE, 0);

  _write_flexible_repo (4, 2);
  _write_flexible_json (REPO_JSON, 4, "0,264,528,792", sizes, "0,2,4,9");

  _read_crafted_repo (2, 2, &run);
  _expect_refused (&run);
}

/**
 * @brief A negative sample_offset is refused.
 */
TEST (datareposrc, readCraftedFlexibleNegativeOffset_n)
{
  repo_run_s run = {};
  g_autofree gchar *sizes = _repo_seq (8, REPO_TENSOR_SIZE, 0);

  _write_flexible_repo (4, 2);
  _write_flexible_json (REPO_JSON, 4, "0,264,-528,792", sizes, "0,2,4,6");

  _read_crafted_repo (2, 2, &run);
  _expect_refused (&run);
}

/**
 * @brief A negative tensor_count is refused.
 */
TEST (datareposrc, readCraftedFlexibleNegativeCount_n)
{
  repo_run_s run = {};
  g_autofree gchar *sizes = _repo_seq (8, REPO_TENSOR_SIZE, 0);

  _write_flexible_repo (4, 2);
  _write_flexible_json (REPO_JSON, 4, "0,264,528,792", sizes, "0,2,-4,6");

  _read_crafted_repo (2, 2, &run);
  _expect_refused (&run);
}

/**
 * @brief A negative tensor_size is refused.
 */
TEST (datareposrc, readCraftedFlexibleNegativeSize_n)
{
  repo_run_s run = {};

  _write_flexible_repo (4, 2);
  _write_flexible_json (REPO_JSON, 4, "0,264,528,792",
      "-132,132,132,132,132,132,132,132", "0,2,4,6");

  _read_crafted_repo (0, 0, &run);
  _expect_refused (&run);
}

/**
 * @brief A tensor_count that does not fit in 32 bits is refused instead of truncated.
 * 4294967298 truncates to 2, which would describe the second sample of this repository.
 */
TEST (datareposrc, readCraftedFlexibleNextCountBeyondUint_n)
{
  repo_run_s run = {};
  g_autofree gchar *sizes = _repo_seq (8, REPO_TENSOR_SIZE, 0);

  _write_flexible_repo (4, 2);
  _write_flexible_json (REPO_JSON, 4, "0,264,528,792", sizes, "0,4294967298,4,6");

  _read_crafted_repo (0, 0, &run);
  _expect_refused (&run);
}

/**
 * @brief The tensor_count of the sample itself is refused when it does not fit in 32 bits.
 */
TEST (datareposrc, readCraftedFlexibleCountBeyondUint_n)
{
  repo_run_s run = {};
  g_autofree gchar *sizes = _repo_seq (8, REPO_TENSOR_SIZE, 0);

  _write_flexible_repo (4, 2);
  _write_flexible_json (REPO_JSON, 4, "0,264,528,792", sizes, "0,4294967298,4,6");

  _read_crafted_repo (1, 1, &run);
  _expect_refused (&run);
}

/**
 * @brief A tensor smaller than the flexible meta header is refused.
 */
TEST (datareposrc, readCraftedFlexibleSizeBelowHeader_n)
{
  repo_run_s run = {};

  _write_flexible_repo (4, 2);
  _write_flexible_json (REPO_JSON, 4, "0,264,528,792",
      "127,132,132,132,132,132,132,132", "0,2,4,6");

  _read_crafted_repo (0, 0, &run);
  _expect_refused (&run);
}

/**
 * @brief A tensor size larger than any file is refused instead of allocated.
 */
TEST (datareposrc, readCraftedFlexibleHugeSize_n)
{
  repo_run_s run = {};

  _write_flexible_repo (4, 2);
  _write_flexible_json (REPO_JSON, 4, "0,264,528,792",
      "1000000000000000,132,132,132,132,132,132,132", "0,2,4,6");

  _read_crafted_repo (0, 0, &run);
  _expect_refused (&run);
}

/**
 * @brief A tensor that runs past the end of the data file by one byte is refused.
 */
TEST (datareposrc, readCraftedFlexibleSizePastEnd_n)
{
  repo_run_s run = {};

  _write_flexible_repo (4, 2);
  _write_flexible_json (REPO_JSON, 4, "0,264,528,792",
      "132,132,132,132,132,132,132,133", "0,2,4,6");

  _read_crafted_repo (3, 3, &run);
  _expect_refused (&run);
}

/**
 * @brief A sample offset past the end of the data file is refused.
 */
TEST (datareposrc, readCraftedFlexibleOffsetPastEnd_n)
{
  repo_run_s run = {};
  g_autofree gchar *sizes = _repo_seq (8, REPO_TENSOR_SIZE, 0);

  _write_flexible_repo (4, 2);
  _write_flexible_json (REPO_JSON, 4, "0,264,528,1057", sizes, "0,2,4,6");

  _read_crafted_repo (3, 3, &run);
  _expect_refused (&run);
}

/**
 * @brief A sample without a sample_offset entry is refused.
 */
TEST (datareposrc, readCraftedFlexibleOffsetMissing_n)
{
  repo_run_s run = {};
  g_autofree gchar *sizes = _repo_seq (8, REPO_TENSOR_SIZE, 0);

  _write_flexible_repo (4, 2);
  _write_flexible_json (REPO_JSON, 4, "0,264", sizes, "0,2,4,6");

  _read_crafted_repo (3, 3, &run);
  _expect_refused (&run);
}

/**
 * @brief A sample without a tensor_count entry is refused.
 */
TEST (datareposrc, readCraftedFlexibleCountMissing_n)
{
  repo_run_s run = {};
  g_autofree gchar *sizes = _repo_seq (8, REPO_TENSOR_SIZE, 0);

  _write_flexible_repo (4, 2);
  _write_flexible_json (REPO_JSON, 4, "0,264,528,792", sizes, "0,2");

  _read_crafted_repo (3, 3, &run);
  _expect_refused (&run);
}

/**
 * @brief Flexible caps without a JSON file give no sample layout to read.
 */
TEST (datareposrc, readFlexibleNoJSONWithCapsParam_n)
{
  repo_run_s run = {};
  GstElement *pipeline = gst_parse_launch (
      "datareposrc name=src0 location=" REPO_DATA " is-shuffle=false stop-sample-index=3 "
      "caps=\"" REPO_FLEX_CAPS "\" ! fakesink name=sink0",
      NULL);

  ASSERT_NE (pipeline, nullptr);
  _write_flexible_repo (4, 2);

  _run_repo_pipeline (pipeline, &run);
  gst_object_unref (pipeline);
  _expect_refused (&run);
}

/**
 * @brief Build a bare datareposrc pipeline whose properties are set later.
 */
static GstElement *
_repo_bare_pipeline (GstElement **src)
{
  GstElement *pipeline
      = gst_parse_launch ("datareposrc name=src0 ! fakesink name=sink0", NULL);

  if (pipeline)
    *src = gst_bin_get_by_name (GST_BIN (pipeline), "src0");
  return pipeline;
}

/**
 * @brief A JSON that fails to load must not leave the arrays of the previous one behind.
 */
TEST (datareposrc, readFlexibleAfterFailedJsonReload_n)
{
  repo_run_s run = {};
  GstElement *src = NULL;
  GstElement *pipeline = _repo_bare_pipeline (&src);
  GstCaps *caps = gst_caps_from_string (REPO_FLEX_CAPS);

  ASSERT_NE (pipeline, nullptr);
  ASSERT_NE (src, nullptr);
  _write_flexible_repo (4, 2);
  _write_valid_flexible_json (REPO_JSON, 4, 2);
  EXPECT_TRUE (g_file_set_contents ("broken.json", "{ not a json", -1, NULL));

  g_object_set (src, "json", REPO_JSON, NULL);
  g_object_set (src, "json", "broken.json", NULL);
  g_object_set (src, "caps", caps, NULL);
  g_object_set (src, "location", REPO_DATA, "is-shuffle", FALSE, NULL);

  _run_repo_pipeline (pipeline, &run);
  gst_caps_unref (caps);
  gst_object_unref (src);
  gst_object_unref (pipeline);
  g_remove ("broken.json");
  _expect_refused (&run);
}

/**
 * @brief Loading a second valid JSON replaces the sample layout of the first.
 */
TEST (datareposrc, readFlexibleAfterJsonReload)
{
  repo_run_s run = {};
  GstElement *src = NULL;
  GstElement *pipeline = _repo_bare_pipeline (&src);

  ASSERT_NE (pipeline, nullptr);
  ASSERT_NE (src, nullptr);
  _write_flexible_repo (4, 2);
  _write_flexible_json ("first.json", 4, "0,0,0,0", "1,1,1,1,1,1,1,1", "0,0,0,0");
  _write_valid_flexible_json (REPO_JSON, 4, 2);

  g_object_set (src, "json", "first.json", NULL);
  g_object_set (src, "json", REPO_JSON, NULL);
  g_object_set (src, "location", REPO_DATA, "is-shuffle", FALSE, NULL);

  run.tensors = 2;
  _run_repo_pipeline (pipeline, &run);
  gst_object_unref (src);
  gst_object_unref (pipeline);

  EXPECT_EQ (run.type, GST_MESSAGE_EOS);
  EXPECT_EQ (run.buffers, 4U);
  EXPECT_EQ (run.mismatches, 0U);
  EXPECT_EQ (run.json_logs, 0U);
  g_remove ("first.json");
  g_remove (REPO_DATA);
  g_remove (REPO_JSON);
}

/**
 * @brief Setting json while the element is not stopped is refused and does not reload it.
 */
TEST (datareposrc, setJsonWhilePaused_n)
{
  repo_run_s run = {};
  GstElement *src = NULL;
  GstElement *pipeline = _repo_bare_pipeline (&src);
  g_autofree gchar *json_path = NULL;

  ASSERT_NE (pipeline, nullptr);
  ASSERT_NE (src, nullptr);
  _write_flexible_repo (4, 2);
  _write_valid_flexible_json (REPO_JSON, 4, 2);

  g_object_set (src, "json", REPO_JSON, "location", REPO_DATA, "is-shuffle", FALSE, NULL);
  EXPECT_NE (gst_element_set_state (pipeline, GST_STATE_PAUSED), GST_STATE_CHANGE_FAILURE);

  /* The same path now holds a file that cannot be loaded. */
  EXPECT_TRUE (g_file_set_contents (REPO_JSON, "{ not a json", -1, NULL));
  g_object_set (src, "json", REPO_JSON, NULL);
  g_object_get (src, "json", &json_path, NULL);
  EXPECT_STREQ (json_path, REPO_JSON);

  run.tensors = 2;
  _run_repo_pipeline (pipeline, &run);
  gst_object_unref (src);
  gst_object_unref (pipeline);

  EXPECT_EQ (run.type, GST_MESSAGE_EOS);
  EXPECT_EQ (run.buffers, 4U);
  EXPECT_EQ (run.mismatches, 0U);
  EXPECT_EQ (run.json_logs, 0U);
  g_remove (REPO_DATA);
  g_remove (REPO_JSON);
}

/**
 * @brief Write an octet repository of @a total_samples samples, @a sample_size bytes each.
 */
static void
_write_octet_json (gsize sample_size, guint total_samples = 1)
{
  g_autofree gchar *json = g_strdup_printf (
      "{\"gst_caps\":\"application/octet-stream\",\"total_samples\":%u,\"sample_size\":%zu}",
      total_samples, sample_size);

  EXPECT_TRUE (g_file_set_contents (REPO_JSON, json, -1, NULL));
}

/**
 * @brief A sample exactly as large as the data file is read.
 */
TEST (datareposrc, readOctetSampleOfFileSize)
{
  repo_run_s run = {};
  gsize size = _write_flexible_repo (4, 2);

  _write_octet_json (size);
  _read_crafted_repo (0, 0, &run);

  EXPECT_EQ (run.type, GST_MESSAGE_EOS);
  EXPECT_EQ (run.buffers, 1U);
  g_remove (REPO_DATA);
  g_remove (REPO_JSON);
}

/**
 * @brief A sample larger than the data file is refused instead of allocated.
 */
TEST (datareposrc, readOctetSampleLargerThanFile_n)
{
  repo_run_s run = {};
  gsize size = _write_flexible_repo (4, 2);

  _write_octet_json (size + 1);
  _read_crafted_repo (0, 0, &run);
  _expect_refused (&run);
}

/**
 * @brief Static tensors larger than the data file are refused instead of allocated.
 */
TEST (datareposrc, readTensorsNoJSONSampleLargerThanFile_n)
{
  repo_run_s run = {};
  g_autofree gchar *file_path = get_file_path (filename);
  g_autofree gchar *str_pipeline = g_strdup_printf (
      "datareposrc name=src0 location=%s stop-sample-index=1 "
      "caps=\"other/tensors, format=(string)static, framerate=(fraction)0/1, "
      "num_tensors=(int)1, dimensions=(string)30000:30000:1:1, types=(string)float32\" ! "
      "fakesink name=sink0",
      file_path);
  GstElement *pipeline = gst_parse_launch (str_pipeline, NULL);

  ASSERT_NE (pipeline, nullptr);
  _run_repo_pipeline (pipeline, &run);
  gst_object_unref (pipeline);
  _expect_refused (&run);
  /* a truncated read of the sample ends in the same error code */
  EXPECT_NE (strstr (run.error_debug, "is larger than"), nullptr) << run.error_debug;
}

/**
 * @brief Read samples 0 and 1 of the crafted data file as static uint8 tensors.
 */
static void
_read_crafted_static (const gchar *dimensions, const gchar *types,
    guint num_tensors, repo_run_s *run)
{
  g_autofree gchar *str_pipeline = g_strdup_printf (
      "datareposrc name=src0 location=" REPO_DATA " is-shuffle=false stop-sample-index=1 "
      "caps=\"other/tensors, format=(string)static, framerate=(fraction)0/1, "
      "num_tensors=(int)%u, dimensions=(string)%s, types=(string)%s\" ! fakesink name=sink0",
      num_tensors, dimensions, types);
  GstElement *pipeline = gst_parse_launch (str_pipeline, NULL);

  ASSERT_NE (pipeline, nullptr);
  _run_repo_pipeline (pipeline, run);
  gst_object_unref (pipeline);
}

/**
 * @brief Expect that datareposrc pushed one sample and refused the truncated second one.
 */
static void
_expect_truncated (repo_run_s *run)
{
  EXPECT_EQ (run->type, GST_MESSAGE_ERROR);
  EXPECT_STREQ (run->error_src, "src0");
  EXPECT_EQ (run->error_domain, GST_STREAM_ERROR);
  EXPECT_EQ (run->error_code, GST_STREAM_ERROR_FORMAT);
  EXPECT_EQ (run->buffers, 1U);
  EXPECT_EQ (run->json_logs, 0U);
  g_clear_pointer (&run->error_src, g_free);
  g_remove (REPO_DATA);
  g_remove (REPO_JSON);
}

/**
 * @brief Octet samples that fill the data file exactly are pushed in full.
 */
TEST (datareposrc, readOctetFullSamples)
{
  repo_run_s run = {};
  gsize size = _write_flexible_repo (4, 2);

  _write_octet_json (size / 2, 2);
  _read_crafted_repo (0, 1, &run);

  EXPECT_EQ (run.type, GST_MESSAGE_EOS);
  EXPECT_EQ (run.buffers, 2U);
  EXPECT_EQ (run.last_size, size / 2);
  EXPECT_EQ (run.last_byte, _repo_payload (3, 1));
  g_remove (REPO_DATA);
  g_remove (REPO_JSON);
}

/**
 * @brief The last octet sample of a file that is not a multiple of the sample
 * size is pushed with the bytes the file has, not with the full sample size.
 */
TEST (datareposrc, readOctetShortLastSample)
{
  repo_run_s run = {};
  gsize size = _write_flexible_repo (4, 2);

  _write_octet_json (size - 56, 2);
  _read_crafted_repo (0, 1, &run);

  EXPECT_EQ (run.type, GST_MESSAGE_EOS);
  EXPECT_EQ (run.buffers, 2U);
  EXPECT_EQ (run.last_size, 56U);
  EXPECT_EQ (run.last_byte, _repo_payload (3, 1));
  g_remove (REPO_DATA);
  g_remove (REPO_JSON);
}

/**
 * @brief Static tensors that fill the data file exactly are pushed in full.
 */
TEST (datareposrc, readTensorsNoJSONFullSamples)
{
  repo_run_s run = {};
  gsize size = _write_flexible_repo (4, 2);
  g_autofree gchar *dimensions = g_strdup_printf ("%zu:1:1:1", size / 2);

  _read_crafted_static (dimensions, "uint8", 1, &run);

  EXPECT_EQ (run.type, GST_MESSAGE_EOS);
  EXPECT_EQ (run.buffers, 2U);
  EXPECT_EQ (run.last_mems, 1U);
  EXPECT_EQ (run.last_size, size / 2);
  EXPECT_EQ (run.last_byte, _repo_payload (3, 1));
  g_remove (REPO_DATA);
}

/**
 * @brief A static tensor that the data file holds only in part is refused
 * instead of pushed with an unread tail.
 */
TEST (datareposrc, readTensorsNoJSONShortLastSample_n)
{
  repo_run_s run = {};
  gsize size = _write_flexible_repo (4, 2);
  g_autofree gchar *dimensions = g_strdup_printf ("%zu:1:1:1", size - 56);

  _read_crafted_static (dimensions, "uint8", 1, &run);
  _expect_truncated (&run);
}

/**
 * @brief The second tensor of a sample is truncated: the sample is refused
 * although its first tensor was read in full.
 */
TEST (datareposrc, readTensorsNoJSONShortSecondTensor_n)
{
  repo_run_s run = {};

  EXPECT_EQ (_write_flexible_repo (4, 2), 1056U);
  _read_crafted_static ("300:1:1:1.300:1:1:1", "uint8.uint8", 2, &run);
  _expect_truncated (&run);
}

/**
 * @brief An octet sample that starts at the end of the data file ends the stream.
 */
TEST (datareposrc, readOctetSampleAtEnd)
{
  repo_run_s run = {};
  gsize size = _write_flexible_repo (4, 2);

  _write_octet_json (size / 2, 3);
  _read_crafted_repo (0, 2, &run);

  EXPECT_EQ (run.type, GST_MESSAGE_EOS);
  EXPECT_EQ (run.buffers, 2U);
  EXPECT_EQ (run.last_size, size / 2);
  g_remove (REPO_DATA);
  g_remove (REPO_JSON);
}

/**
 * @brief A static tensor that starts at the end of the data file ends the stream.
 */
TEST (datareposrc, readTensorsNoJSONSampleAtEnd)
{
  repo_run_s run = {};
  gsize size = _write_flexible_repo (4, 2);
  g_autofree gchar *dimensions = g_strdup_printf ("%zu:1:1:1", size);

  _read_crafted_static (dimensions, "uint8", 1, &run);

  EXPECT_EQ (run.type, GST_MESSAGE_EOS);
  EXPECT_EQ (run.buffers, 1U);
  EXPECT_EQ (run.last_size, size);
  g_remove (REPO_DATA);
}

/**
 * @brief The data file ends between the two tensors of a sample: the stream
 * ends and the incomplete sample is not pushed.
 */
TEST (datareposrc, readTensorsNoJSONSecondTensorAtEnd)
{
  repo_run_s run = {};

  EXPECT_EQ (_write_flexible_repo (4, 2), 1056U);
  _read_crafted_static ("352:1:1:1.352:1:1:1", "uint8.uint8", 2, &run);

  EXPECT_EQ (run.type, GST_MESSAGE_EOS);
  EXPECT_EQ (run.buffers, 1U);
  EXPECT_EQ (run.last_mems, 2U);
  EXPECT_EQ (run.last_size, 704U);
  g_remove (REPO_DATA);
}

/**
 * @brief Text read in blocks without JSON: the last block carries the rest of the file.
 */
TEST (datareposrc, readTextNoJSONShortLastBlock)
{
  repo_run_s run = {};
  GstElement *pipeline;

  EXPECT_EQ (_write_flexible_repo (4, 2), 1056U);
  pipeline = gst_parse_launch ("datareposrc name=src0 location=" REPO_DATA
                               " is-shuffle=false blocksize=1000 stop-sample-index=1 "
                               "caps=\"text/x-raw, format=(string)utf8\" ! fakesink name=sink0",
      NULL);
  ASSERT_NE (pipeline, nullptr);
  _run_repo_pipeline (pipeline, &run);
  gst_object_unref (pipeline);

  EXPECT_EQ (run.type, GST_MESSAGE_EOS);
  EXPECT_EQ (run.buffers, 2U);
  EXPECT_EQ (run.last_size, 56U);
  EXPECT_EQ (run.last_byte, _repo_payload (3, 1));
  g_remove (REPO_DATA);
}

/**
 * @brief fakesink handoff callback cutting the second sample of the crafted
 * repository short, in the streaming thread and before datareposrc reads it.
 */
static void
_repo_truncate_cb (GstElement *element, GstBuffer *buffer, GstPad *pad, gpointer user_data)
{
  EXPECT_EQ (truncate (REPO_DATA, REPO_TENSOR_SIZE + 60), 0);
}

/**
 * @brief A flexible tensor cut short after the data file was opened is refused
 * instead of parsed and pushed with an unread tail.
 */
TEST (datareposrc, readCraftedFlexibleTruncatedFile_n)
{
  repo_run_s run = {};
  GstElement *pipeline, *sink;

  EXPECT_EQ (_write_flexible_repo (2, 1), 2 * REPO_TENSOR_SIZE);
  _write_valid_flexible_json (REPO_JSON, 2, 1);

  pipeline = gst_parse_launch ("datareposrc name=src0 location=" REPO_DATA " json=" REPO_JSON
                               " is-shuffle=false ! fakesink name=sink0",
      NULL);
  ASSERT_NE (pipeline, nullptr);

  sink = gst_bin_get_by_name (GST_BIN (pipeline), "sink0");
  ASSERT_NE (sink, nullptr);
  g_signal_connect (sink, "handoff", G_CALLBACK (_repo_truncate_cb), NULL);
  gst_object_unref (sink);

  _run_repo_pipeline (pipeline, &run);
  gst_object_unref (pipeline);
  _expect_truncated (&run);
}

/**
 * @brief Expect that datareposrc refused its sample range before pushing anything.
 */
static void
_expect_range_refused (repo_run_s *run)
{
  EXPECT_EQ (run->type, GST_MESSAGE_ERROR);
  EXPECT_STREQ (run->error_src, "src0");
  EXPECT_EQ (run->error_domain, GST_RESOURCE_ERROR);
  EXPECT_EQ (run->error_code, GST_RESOURCE_ERROR_SETTINGS);
  EXPECT_EQ (run->buffers, 0U);
  EXPECT_EQ (run->json_logs, 0U);
  g_clear_pointer (&run->error_src, g_free);
  g_remove (REPO_DATA);
  g_remove (REPO_JSON);
}

/**
 * @brief A range in the middle of the repository reads exactly its samples.
 */
TEST (datareposrc, readCraftedSubRange)
{
  repo_run_s run = {};

  _write_flexible_repo (4, 2);
  _write_valid_flexible_json (REPO_JSON, 4, 2);

  run.tensors = 2;
  _read_crafted_repo (1, 2, &run);

  EXPECT_EQ (run.type, GST_MESSAGE_EOS);
  EXPECT_EQ (run.buffers, 2U);
  EXPECT_EQ (run.mismatches, 0U);
  EXPECT_EQ (run.json_logs, 0U);
  g_remove (REPO_DATA);
  g_remove (REPO_JSON);
}

/**
 * @brief Every epoch of a shuffled range reads as many samples as the range holds.
 */
TEST (datareposrc, readCraftedSubRangeShuffleEpochs)
{
  repo_run_s run = {};
  GstElement *pipeline;

  _write_flexible_repo (4, 2);
  _write_valid_flexible_json (REPO_JSON, 4, 2);

  pipeline = gst_parse_launch ("datareposrc name=src0 location=" REPO_DATA " json=" REPO_JSON
                               " is-shuffle=true epochs=3 start-sample-index=1 stop-sample-index=2 ! "
                               "fakesink name=sink0",
      NULL);
  ASSERT_NE (pipeline, nullptr);
  _run_repo_pipeline (pipeline, &run);
  gst_object_unref (pipeline);

  EXPECT_EQ (run.type, GST_MESSAGE_EOS);
  EXPECT_EQ (run.buffers, 6U);
  EXPECT_EQ (run.last_mems, 2U);
  EXPECT_EQ (run.json_logs, 0U);
  g_remove (REPO_DATA);
  g_remove (REPO_JSON);
}

/**
 * @brief A start-sample-index larger than stop-sample-index is refused.
 */
TEST (datareposrc, readCraftedStartAfterStop_n)
{
  repo_run_s run = {};

  _write_flexible_repo (4, 2);
  _write_valid_flexible_json (REPO_JSON, 4, 2);

  _read_crafted_repo (2, 1, &run);
  _expect_range_refused (&run);
}

/**
 * @brief A reversed range set while READY is refused when the element starts.
 */
TEST (datareposrc, readCraftedStartAfterStopSetInReady_n)
{
  repo_run_s run = {};
  GstElement *src = NULL;
  GstElement *pipeline = _repo_bare_pipeline (&src);

  ASSERT_NE (pipeline, nullptr);
  ASSERT_NE (src, nullptr);
  _write_flexible_repo (4, 2);
  _write_valid_flexible_json (REPO_JSON, 4, 2);

  g_object_set (src, "json", REPO_JSON, "location", REPO_DATA, "is-shuffle",
      FALSE, "start-sample-index", 0U, "stop-sample-index", 3U, NULL);
  EXPECT_EQ (gst_element_set_state (pipeline, GST_STATE_READY), GST_STATE_CHANGE_SUCCESS);
  g_object_set (src, "start-sample-index", 3U, "stop-sample-index", 1U, NULL);

  _run_repo_pipeline (pipeline, &run);
  gst_object_unref (src);
  gst_object_unref (pipeline);
  _expect_range_refused (&run);
}

/**
 * @brief Zero epochs set while READY is refused when the element starts.
 */
TEST (datareposrc, readCraftedZeroEpochsSetInReady_n)
{
  repo_run_s run = {};
  GstElement *src = NULL;
  GstElement *pipeline = _repo_bare_pipeline (&src);

  ASSERT_NE (pipeline, nullptr);
  ASSERT_NE (src, nullptr);
  _write_flexible_repo (4, 2);
  _write_valid_flexible_json (REPO_JSON, 4, 2);

  g_object_set (src, "json", REPO_JSON, "location", REPO_DATA, "is-shuffle", FALSE, NULL);
  EXPECT_EQ (gst_element_set_state (pipeline, GST_STATE_READY), GST_STATE_CHANGE_SUCCESS);
  g_object_set (src, "epochs", 0U, NULL);

  _run_repo_pipeline (pipeline, &run);
  gst_object_unref (src);
  gst_object_unref (pipeline);
  EXPECT_NE (strstr (run.error_debug, "epochs"), nullptr);
  _expect_range_refused (&run);
}

/**
 * @brief The range, epochs and shuffle set while READY are used.
 */
TEST (datareposrc, readCraftedPropertiesSetInReady)
{
  repo_run_s run = {};
  GstElement *src = NULL;
  GstElement *pipeline = _repo_bare_pipeline (&src);
  guint start = 0, stop = 0, epochs = 0;
  gboolean shuffle = TRUE;

  ASSERT_NE (pipeline, nullptr);
  ASSERT_NE (src, nullptr);
  _write_flexible_repo (4, 2);
  _write_valid_flexible_json (REPO_JSON, 4, 2);

  g_object_set (src, "json", REPO_JSON, "location", REPO_DATA, "epochs", 3U, NULL);
  EXPECT_EQ (gst_element_set_state (pipeline, GST_STATE_READY), GST_STATE_CHANGE_SUCCESS);
  g_object_set (src, "start-sample-index", 1U, "stop-sample-index", 2U,
      "epochs", 1U, "is-shuffle", FALSE, NULL);
  g_object_get (src, "start-sample-index", &start, "stop-sample-index", &stop,
      "epochs", &epochs, "is-shuffle", &shuffle, NULL);
  EXPECT_EQ (start, 1U);
  EXPECT_EQ (stop, 2U);
  EXPECT_EQ (epochs, 1U);
  EXPECT_FALSE (shuffle);

  run.tensors = 2;
  run.first_sample = 1;
  _run_repo_pipeline (pipeline, &run);
  gst_object_unref (src);
  gst_object_unref (pipeline);

  EXPECT_EQ (run.type, GST_MESSAGE_EOS);
  EXPECT_EQ (run.buffers, 2U);
  EXPECT_EQ (run.mismatches, 0U);
  EXPECT_EQ (run.json_logs, 0U);
  g_remove (REPO_DATA);
  g_remove (REPO_JSON);
}

#define REPO_STATIC_CAPS \
  "other/tensors,format=static,num_tensors=1,dimensions=4,types=uint8,framerate=0/1"

/**
 * @brief Set every property the streaming thread reads to a value that differs from the crafted run.
 */
static void
_repo_set_running_props (GstElement *src)
{
  GstCaps *caps = gst_caps_from_string (REPO_STATIC_CAPS);

  g_object_set (src, "caps", caps, "tensors-sequence", "0", "start-sample-index",
      1U, "stop-sample-index", 2U, "epochs", 3U, "is-shuffle", TRUE, NULL);
  gst_caps_unref (caps);
}

/**
 * @brief Setting the properties the streaming thread reads while PAUSED is refused.
 */
TEST (datareposrc, setPropertiesWhilePaused_n)
{
  repo_run_s run = {};
  GstElement *src = NULL;
  GstElement *pipeline = _repo_bare_pipeline (&src);
  GstCaps *caps_before = NULL, *caps_after = NULL;
  g_autofree gchar *seq = NULL;
  guint start = 0, stop = 0, epochs = 0;
  gboolean shuffle = TRUE;

  ASSERT_NE (pipeline, nullptr);
  ASSERT_NE (src, nullptr);
  _write_flexible_repo (4, 2);
  _write_valid_flexible_json (REPO_JSON, 4, 2);

  g_object_set (src, "json", REPO_JSON, "location", REPO_DATA, "is-shuffle", FALSE, NULL);
  EXPECT_NE (gst_element_set_state (pipeline, GST_STATE_PAUSED), GST_STATE_CHANGE_FAILURE);
  g_object_get (src, "caps", &caps_before, NULL);

  _repo_set_running_props (src);

  g_object_get (src, "caps", &caps_after, "tensors-sequence", &seq,
      "start-sample-index", &start, "stop-sample-index", &stop, "epochs",
      &epochs, "is-shuffle", &shuffle, NULL);
  ASSERT_NE (caps_before, nullptr);
  ASSERT_NE (caps_after, nullptr);
  EXPECT_TRUE (gst_caps_is_equal (caps_after, caps_before));
  EXPECT_EQ (seq, nullptr);
  EXPECT_EQ (start, 0U);
  EXPECT_EQ (stop, 3U);
  EXPECT_EQ (epochs, 1U);
  EXPECT_FALSE (shuffle);
  gst_caps_unref (caps_before);
  gst_caps_unref (caps_after);

  run.tensors = 2;
  _run_repo_pipeline (pipeline, &run);
  gst_object_unref (src);
  gst_object_unref (pipeline);

  EXPECT_EQ (run.type, GST_MESSAGE_EOS);
  EXPECT_EQ (run.buffers, 4U);
  EXPECT_EQ (run.mismatches, 0U);
  EXPECT_EQ (run.json_logs, 0U);
  g_remove (REPO_DATA);
  g_remove (REPO_JSON);
}

/**
 * @brief fakesink handoff callback setting the properties of datareposrc on the first buffer.
 */
static void
_repo_set_props_handoff_cb (GstElement *element, GstBuffer *buffer, GstPad *pad, gpointer user_data)
{
  GstElement **src = (GstElement **) user_data;

  if (*src == NULL)
    return;

  _repo_set_running_props (*src);
  *src = NULL;
}

/**
 * @brief Setting the properties from the streaming thread, between two buffers, is refused and the run is unchanged.
 */
TEST (datareposrc, setPropertiesWhileStreaming_n)
{
  repo_run_s run = {};
  GstElement *src = NULL, *target;
  GstElement *pipeline = _repo_bare_pipeline (&src);
  GstElement *sink;

  ASSERT_NE (pipeline, nullptr);
  ASSERT_NE (src, nullptr);
  _write_flexible_repo (4, 2);
  _write_valid_flexible_json (REPO_JSON, 4, 2);

  g_object_set (src, "json", REPO_JSON, "location", REPO_DATA, "is-shuffle", FALSE, NULL);
  target = src;
  sink = gst_bin_get_by_name (GST_BIN (pipeline), "sink0");
  ASSERT_NE (sink, nullptr);
  g_signal_connect (sink, "handoff", G_CALLBACK (_repo_set_props_handoff_cb), &target);
  gst_object_unref (sink);

  run.tensors = 2;
  _run_repo_pipeline (pipeline, &run);
  gst_object_unref (src);
  gst_object_unref (pipeline);

  EXPECT_EQ (target, nullptr);
  EXPECT_EQ (run.type, GST_MESSAGE_EOS);
  EXPECT_EQ (run.buffers, 4U);
  EXPECT_EQ (run.mismatches, 0U);
  EXPECT_EQ (run.json_logs, 0U);
  g_remove (REPO_DATA);
  g_remove (REPO_JSON);
}

/**
 * @brief A reversed range is refused without a JSON, where the total is unknown.
 */
TEST (datareposrc, readTensorsNoJSONStartAfterStop_n)
{
  repo_run_s run = {};
  g_autofree gchar *file_path = get_file_path (filename);
  g_autofree gchar *str_pipeline = g_strdup_printf (
      "datareposrc name=src0 location=%s start-sample-index=5 stop-sample-index=3 "
      "caps=\"other/tensors, format=(string)static, framerate=(fraction)0/1, "
      "num_tensors=(int)2, dimensions=(string)1:1:784:1.1:1:10:1, types=(string)float32.float32\" ! "
      "fakesink name=sink0",
      file_path);
  GstElement *pipeline = gst_parse_launch (str_pipeline, NULL);

  ASSERT_NE (pipeline, nullptr);
  _run_repo_pipeline (pipeline, &run);
  gst_object_unref (pipeline);
  _expect_range_refused (&run);
}

/**
 * @brief The largest total_samples a sample index can address is accepted.
 */
TEST (datareposrc, readCraftedTotalSamplesMaxUint)
{
  repo_run_s run = {};
  g_autofree gchar *sizes = _repo_seq (8, REPO_TENSOR_SIZE, 0);

  _write_flexible_repo (4, 2);
  _write_flexible_json (REPO_JSON, G_MAXUINT, "0,264,528,792", sizes, "0,2,4,6");

  run.tensors = 2;
  _read_crafted_repo (0, 3, &run);

  EXPECT_EQ (run.type, GST_MESSAGE_EOS);
  EXPECT_EQ (run.buffers, 4U);
  EXPECT_EQ (run.mismatches, 0U);
  EXPECT_EQ (run.json_logs, 0U);
  g_remove (REPO_DATA);
  g_remove (REPO_JSON);
}

/**
 * @brief A total_samples that does not fit in 32 bits is refused instead of truncated.
 * 4294967296 truncates to 0 and G_MAXINT64 to G_MAXUINT, both of which pass the range check.
 */
TEST (datareposrc, readCraftedTotalSamplesBeyondUint_n)
{
  const guint64 totals[] = { (guint64) G_MAXUINT + 1, (guint64) G_MAXINT64 };
  g_autofree gchar *sizes = _repo_seq (8, REPO_TENSOR_SIZE, 0);
  guint i;

  for (i = 0; i < G_N_ELEMENTS (totals); i++) {
    repo_run_s run = {};

    _write_flexible_repo (4, 2);
    _write_flexible_json (REPO_JSON, totals[i], "0,264,528,792", sizes, "0,2,4,6");

    _read_crafted_repo (0, 3, &run);
    EXPECT_EQ (run.type, GST_MESSAGE_ANY);
    EXPECT_EQ (run.buffers, 0U);
    EXPECT_EQ (run.json_logs, 0U);
    g_remove (REPO_DATA);
    g_remove (REPO_JSON);
  }
}

/**
 * @brief Bus callback recording the first EOS or ERROR.
 */
static gboolean
_fd0_bus_cb (GstBus *bus, GstMessage *message, gpointer user_data)
{
  GstMessageType *type = (GstMessageType *) user_data;

  if (*type == GST_MESSAGE_UNKNOWN
      && (GST_MESSAGE_TYPE (message) == GST_MESSAGE_EOS
          || GST_MESSAGE_TYPE (message) == GST_MESSAGE_ERROR))
    *type = GST_MESSAGE_TYPE (message);

  return TRUE;
}

/**
 * @brief Keep the first buffer a fakesink hands off.
 */
static void
_fd0_handoff_cb (GstElement *element, GstBuffer *buffer, GstPad *pad, gpointer user_data)
{
  GstBuffer **first = (GstBuffer **) user_data;

  if (*first == NULL)
    *first = gst_buffer_ref (buffer);
}

/**
 * @brief Run @a launch, of which datareposrc reads @a data_path, with the data
 * file opened on fd 0 (stdin closed by the process).
 * @param first if not NULL, gets the first buffer of the fakesink named fsink.
 * @return the first EOS or ERROR message type.
 */
static GstMessageType
_read_on_fd0 (const gchar *launch, const gchar *data_path, GstBuffer **first)
{
  struct stat st = {}, fd0 = {};
  GstMessageType type = GST_MESSAGE_UNKNOWN;
  GstBus *bus;
  gint saved;
  guint i;
  GstElement *pipeline = gst_parse_launch (launch, NULL);

  EXPECT_NE (pipeline, nullptr);
  if (!pipeline)
    return type;

  bus = gst_pipeline_get_bus (GST_PIPELINE (pipeline));
  gst_bus_add_signal_watch (bus);
  g_signal_connect (bus, "message", G_CALLBACK (_fd0_bus_cb), &type);
  if (first) {
    GstElement *fsink = gst_bin_get_by_name (GST_BIN (pipeline), "fsink");

    g_signal_connect (fsink, "handoff", G_CALLBACK (_fd0_handoff_cb), first);
    gst_object_unref (fsink);
  }

  /* The first create() opens the data file, so it takes the fd 0 closed here. */
  EXPECT_EQ (setPipelineStateSync (pipeline, GST_STATE_READY, UNITTEST_STATECHANGE_TIMEOUT), 0);
  g_main_context_iteration (NULL, FALSE);
  saved = dup (0);
  close (0);

  gst_element_set_state (pipeline, GST_STATE_PLAYING);
  for (i = 0; i < 1000 && type == GST_MESSAGE_UNKNOWN; i++) {
    g_main_context_iteration (NULL, FALSE);
    g_usleep (10000);
  }

  EXPECT_EQ (fstat (0, &fd0), 0);
  EXPECT_EQ (stat (data_path, &st), 0);
  EXPECT_EQ (fd0.st_dev, st.st_dev);
  EXPECT_EQ (fd0.st_ino, st.st_ino);

  setPipelineStateSync (pipeline, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT);
  if (saved >= 0) {
    dup2 (saved, 0);
    close (saved);
  }

  gst_bus_remove_signal_watch (bus);
  gst_object_unref (bus);
  gst_object_unref (pipeline);

  return type;
}

/**
 * @brief A raw video data file opened on fd 0 is read.
 */
TEST (datareposrc, readVideoRawOnFd0)
{
  create_video_test_file ();
  EXPECT_EQ (_read_on_fd0 ("datareposrc location=video1.raw json=video1.json ! fakesink",
                 "video1.raw", NULL),
      GST_MESSAGE_EOS);
  g_remove ("video1.json");
  g_remove ("video1.raw");
}

/**
 * @brief A static tensor data file opened on fd 0 is read, from the offset of the start sample.
 */
TEST (datareposrc, readTensorsOnFd0)
{
  const guint start = 3;
  g_autofree gchar *file_path = get_file_path (filename);
  g_autofree gchar *json_path = get_file_path (json);
  g_autofree gchar *launch = g_strdup_printf (
      "datareposrc location=%s json=%s start-sample-index=%u stop-sample-index=9 "
      "is-shuffle=false ! fakesink name=fsink signal-handoffs=true",
      file_path, json_path, start);
  g_autofree gchar *contents = NULL;
  gsize length = 0;
  GstBuffer *first = NULL;
  GstMapInfo map;

  EXPECT_EQ (_read_on_fd0 (launch, file_path, &first), GST_MESSAGE_EOS);
  ASSERT_NE (first, nullptr);
  EXPECT_TRUE (g_file_get_contents (file_path, &contents, &length, NULL));
  ASSERT_TRUE (gst_buffer_map (first, &map, GST_MAP_READ));
  EXPECT_EQ (map.size, 3176U);
  if (contents && (start + 1) * map.size <= length) {
    EXPECT_EQ (memcmp (map.data, contents + start * map.size, map.size), 0);
  } else {
    ADD_FAILURE () << "the data file is shorter than the start sample";
  }
  gst_buffer_unmap (first, &map);
  gst_buffer_unref (first);
}

/**
 * @brief A flexible tensor data file opened on fd 0 is read.
 */
TEST (datareposrc, readFlexibleTensorsOnFd0)
{
  create_flexible_tensors_test_file (10, 0);
  EXPECT_EQ (_read_on_fd0 ("datareposrc location=flexible0.data json=flexible0.json ! fakesink",
                 "flexible0.data", NULL),
      GST_MESSAGE_EOS);
  g_remove ("flexible0.json");
  g_remove ("flexible0.data");
}

/**
 * @brief An image source closes the file it opened to check it, also when that file is on fd 0.
 */
TEST (datareposrc, readImageFilesOnFd0)
{
  struct stat st = {}, fd0 = {};
  gint buffer_count = 0, saved, i;
  GstElement *tensor_sink;
  GstBus *bus;
  GMainLoop *loop;
  const gchar *str_pipeline
      = "datareposrc location=img_%02d.png json=img.json start-sample-index=0 stop-sample-index=4 !"
        "pngdec ! tensor_converter ! tensor_sink name=tensor_sink0";

  create_image_test_file ();
  GstElement *pipeline = gst_parse_launch (str_pipeline, NULL);
  ASSERT_NE (pipeline, nullptr);

  tensor_sink = gst_bin_get_by_name (GST_BIN (pipeline), "tensor_sink0");
  ASSERT_NE (tensor_sink, nullptr);
  g_signal_connect (tensor_sink, "new-data", G_CALLBACK (new_data_cb), &buffer_count);

  loop = g_main_loop_new (NULL, FALSE);
  bus = gst_pipeline_get_bus (GST_PIPELINE (pipeline));
  ASSERT_NE (bus, nullptr);
  gst_bus_add_watch (bus, bus_callback, loop);
  g_clear_pointer (&bus, gst_object_unref);

  EXPECT_EQ (setPipelineStateSync (pipeline, GST_STATE_READY, UNITTEST_STATECHANGE_TIMEOUT), 0);
  saved = dup (0);
  close (0);

  setPipelineStateSync (pipeline, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT);
  g_main_loop_run (loop);
  setPipelineStateSync (pipeline, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT);

  EXPECT_NE (buffer_count, 0);
  /* Without the close, fd 0 still is the first image. */
  EXPECT_EQ (stat ("img_00.png", &st), 0);
  if (fstat (0, &fd0) == 0) {
    EXPECT_FALSE (fd0.st_dev == st.st_dev && fd0.st_ino == st.st_ino);
  }

  if (saved >= 0) {
    dup2 (saved, 0);
    close (saved);
  }

  g_clear_pointer (&tensor_sink, gst_object_unref);
  g_clear_pointer (&pipeline, gst_object_unref);
  g_main_loop_unref (loop);

  g_remove ("img.json");
  for (i = 0; i < 5; i++) {
    g_autofree gchar *filename = g_strdup_printf ("img_%02d.png", i);
    g_remove (filename);
  }
}

/**
 * @brief Count the messages logged to a GLib log domain.
 */
static void
_count_log_cb (const gchar *domain, GLogLevelFlags level, const gchar *message, gpointer user_data)
{
  (*((guint *) user_data))++;
}

/**
 * @brief A data file that cannot be opened leaves no descriptor to close.
 * GLib 2.76 and later report g_close () on an invalid descriptor as a critical.
 */
TEST (datareposrc, openFailureClosesNothing_n)
{
  guint n_critical = 0;
  guint handler;
  GstBus *bus;
  GMainLoop *loop;

  create_video_test_file ();
  g_remove ("video1.raw");

  GstElement *pipeline = gst_parse_launch (
      "datareposrc location=video1.raw json=video1.json ! fakesink", NULL);
  ASSERT_NE (pipeline, nullptr);

  loop = g_main_loop_new (NULL, FALSE);
  bus = gst_pipeline_get_bus (GST_PIPELINE (pipeline));
  ASSERT_NE (bus, nullptr);
  gst_bus_add_watch (bus, bus_callback, loop);
  g_clear_pointer (&bus, gst_object_unref);

  handler = g_log_set_handler ("GLib",
      (GLogLevelFlags) (G_LOG_LEVEL_CRITICAL | G_LOG_FLAG_FATAL | G_LOG_FLAG_RECURSION),
      _count_log_cb, &n_critical);
  _expect_log_handler_live ("GLib", G_LOG_LEVEL_CRITICAL, &n_critical);
  gst_element_set_state (pipeline, GST_STATE_PLAYING);
  g_main_loop_run (loop);
  setPipelineStateSync (pipeline, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT);
  g_log_remove_handler ("GLib", handler);

  EXPECT_EQ (n_critical, 0U);

  g_clear_pointer (&pipeline, gst_object_unref);
  g_main_loop_unref (loop);
  g_remove ("video1.json");
}

/**
 * @brief Read samples 0 to 3 of a zero-filled data file with the given caps property.
 * @param caps caps of the samples, or NULL to keep the caps given by @a set_caps.
 * @param set_caps caps set with g_object_set () after @a caps, or NULL.
 * @param props other properties of datareposrc.
 * @param file_size size of the data file.
 */
static void
_read_with_caps (const gchar *caps, const gchar *set_caps, repo_run_s *run,
    const gchar *props = "", gsize file_size = 1000)
{
  g_autofree gchar *data = (gchar *) g_malloc0 (file_size);
  g_autofree gchar *str_pipeline = g_strdup_printf (
      "datareposrc name=src0 location=" REPO_DATA
      " is-shuffle=false stop-sample-index=3 %s %s%s%s ! fakesink name=sink0",
      props, caps ? "caps=\"" : "", caps ? caps : "", caps ? "\"" : "");
  GstElement *pipeline, *src;

  ASSERT_TRUE (g_file_set_contents (REPO_DATA, data, file_size, NULL));
  pipeline = gst_parse_launch (str_pipeline, NULL);
  ASSERT_NE (pipeline, nullptr);

  if (set_caps) {
    GstCaps *new_caps = gst_caps_from_string (set_caps);

    src = gst_bin_get_by_name (GST_BIN (pipeline), "src0");
    ASSERT_NE (src, nullptr);
    g_object_set (src, "caps", new_caps, NULL);
    gst_caps_unref (new_caps);
    gst_object_unref (src);
  }

  _run_repo_pipeline (pipeline, run);
  gst_object_unref (pipeline);
  g_remove (REPO_DATA);
}

/**
 * @brief Expect that datareposrc refused the caps before pushing anything.
 */
static void
_expect_caps_refused (repo_run_s *run)
{
  EXPECT_EQ (run->type, GST_MESSAGE_ANY);
  EXPECT_EQ (run->buffers, 0U);
  g_clear_pointer (&run->error_src, g_free);
}

/**
 * @brief A video frame is as large as the video info of the caps, stride padding included.
 */
TEST (datareposrc, readVideoCapsSampleSize)
{
  repo_run_s run = {};

  _read_with_caps ("video/x-raw,format=GRAY8,width=10,height=10,framerate=0/1", NULL, &run);

  EXPECT_EQ (run.type, GST_MESSAGE_EOS);
  EXPECT_EQ (run.buffers, 4U);
  EXPECT_EQ (run.last_size, 120U);
}

/**
 * @brief An audio sample is one second of the audio info of the caps.
 */
TEST (datareposrc, readAudioCapsSampleSize)
{
  repo_run_s run = {};

  _read_with_caps ("audio/x-raw,format=S16LE,rate=100,channels=1,layout=interleaved",
      NULL, &run);

  EXPECT_EQ (run.type, GST_MESSAGE_EOS);
  EXPECT_EQ (run.buffers, 4U);
  EXPECT_EQ (run.last_size, 200U);
}

/**
 * @brief Valid caps set after refused caps are used.
 */
TEST (datareposrc, readVideoCapsAfterInvalidCaps)
{
  repo_run_s run = {};

  _read_with_caps ("video/x-raw,format=GRAY8,height=10",
      "video/x-raw,format=GRAY8,width=10,height=10,framerate=0/1", &run);

  EXPECT_EQ (run.type, GST_MESSAGE_EOS);
  EXPECT_EQ (run.buffers, 4U);
  EXPECT_EQ (run.last_size, 120U);
}

/**
 * @brief Valid tensors caps set after refused caps are used.
 */
TEST (datareposrc, readTensorsCapsAfterInvalidCaps)
{
  repo_run_s run = {};

  _read_with_caps ("other/tensors,format=static,framerate=0/1,num_tensors=2,"
                   "dimensions=(string)10,types=(string)uint8",
      "other/tensors,format=static,framerate=0/1,num_tensors=2,"
      "dimensions=(string)10.20,types=(string)uint8.uint8",
      &run);

  EXPECT_EQ (run.type, GST_MESSAGE_EOS);
  EXPECT_EQ (run.buffers, 4U);
  EXPECT_EQ (run.last_mems, 2U);
  EXPECT_EQ (run.last_size, 30U);
}

/**
 * @brief Video caps without a width are refused instead of read as empty frames.
 */
TEST (datareposrc, readVideoCapsNoWidth_n)
{
  repo_run_s run = {};

  _read_with_caps ("video/x-raw,format=GRAY8,height=10,framerate=0/1", NULL, &run);
  _expect_caps_refused (&run);
}

/**
 * @brief Video caps of a frame of 4 GiB and 64 KiB are refused, not truncated
 * to a frame size of 64 KiB that four samples of the data file would hold.
 */
TEST (datareposrc, readVideoCapsHugeFrame_n)
{
  repo_run_s run = {};

  _read_with_caps ("video/x-raw,format=GRAY8,width=65536,height=65537,framerate=0/1",
      NULL, &run, "", 4 * 65536);

  EXPECT_NE (run.type, GST_MESSAGE_EOS);
  EXPECT_NE (run.type, GST_MESSAGE_UNKNOWN);
  EXPECT_EQ (run.buffers, 0U);
  g_clear_pointer (&run.error_src, g_free);
}

/**
 * @brief Audio caps without a layout are refused instead of read as empty samples.
 */
TEST (datareposrc, readAudioCapsNoLayout_n)
{
  repo_run_s run = {};

  _read_with_caps ("audio/x-raw,format=S16LE,rate=100,channels=1", NULL, &run);
  _expect_caps_refused (&run);
}

/**
 * @brief Tensors caps with fewer dimensions than tensors are refused.
 */
TEST (datareposrc, readTensorsCapsCountMismatch_n)
{
  repo_run_s run = {};

  _read_with_caps ("other/tensors,format=static,framerate=0/1,num_tensors=2,"
                   "dimensions=(string)10,types=(string)uint8",
      NULL, &run);
  _expect_caps_refused (&run);
}

/**
 * @brief Tensors caps without a framerate are refused instead of read as empty samples.
 */
TEST (datareposrc, readTensorsCapsNoFramerate_n)
{
  repo_run_s run = {};

  _read_with_caps ("other/tensors,format=static,num_tensors=1,dimensions=(string)10,types=(string)uint8",
      NULL, &run);
  _expect_caps_refused (&run);
}

/**
 * @brief Invalid caps set after valid caps are refused, not read with the old sample size.
 */
TEST (datareposrc, readVideoCapsInvalidAfterValidCaps_n)
{
  repo_run_s run = {};

  _read_with_caps ("video/x-raw,format=GRAY8,width=10,height=10,framerate=0/1",
      "video/x-raw,format=GRAY8,height=10,framerate=0/1", &run);
  _expect_caps_refused (&run);
}

/**
 * @brief The tensors-sequence picks tensors of the caps set after it.
 */
TEST (datareposrc, readTensorsCapsSequence)
{
  repo_run_s run = {};

  _read_with_caps (NULL,
      "other/tensors,format=static,framerate=0/1,num_tensors=2,"
      "dimensions=(string)10.20,types=(string)uint8.uint8",
      &run, "tensors-sequence=1");

  EXPECT_EQ (run.type, GST_MESSAGE_EOS);
  EXPECT_EQ (run.buffers, 4U);
  EXPECT_EQ (run.last_mems, 1U);
  EXPECT_EQ (run.last_size, 20U);
}

/**
 * @brief Refused tensors caps set after valid caps and tensors-sequence are not
 * replaced by a tensors-sequence of the previous caps.
 */
TEST (datareposrc, readTensorsCapsSequenceInvalidAfterValidCaps_n)
{
  repo_run_s run = {};

  _read_with_caps ("other/tensors,format=static,framerate=0/1,num_tensors=2,"
                   "dimensions=(string)10.20,types=(string)uint8.uint8",
      "other/tensors,format=static,num_tensors=2,"
      "dimensions=(string)10.20,types=(string)uint8.uint8",
      &run, "tensors-sequence=1");
  _expect_caps_refused (&run);
}

/**
 * @brief Video caps in the JSON file without a width are refused.
 */
TEST (datareposrc, readVideoJsonNoWidth_n)
{
  repo_run_s run = {};
  g_autofree gchar *data = (gchar *) g_malloc0 (1000);

  ASSERT_TRUE (g_file_set_contents (REPO_DATA, data, 1000, NULL));
  ASSERT_TRUE (g_file_set_contents (REPO_JSON,
      "{\"gst_caps\":\"video/x-raw,format=GRAY8,height=10,framerate=0/1\",\"total_samples\":4}",
      -1, NULL));
  _read_crafted_repo (0, 3, &run);
  _expect_caps_refused (&run);
  g_remove (REPO_DATA);
  g_remove (REPO_JSON);
}

#define REPO_SEQ_SAMPLES 3U
#define REPO_SEQ_SAMPLE_SIZE 20U
#define REPO_SEQ_CAPS                                                  \
  "other/tensors,format=static,num_tensors=2,dimensions=(string)4.16," \
  "types=(string)uint8.uint8"

/**
 * @brief Size and offset of the tensors of a sample in the static repository.
 */
static const gsize repo_seq_size[] = { 4U, 16U };
static const gsize repo_seq_offset[] = { 0U, 4U };

/**
 * @brief Memories datareposrc pushed in a run.
 */
typedef struct {
  GArray *sizes; /**< size of each memory, in push order */
  GByteArray *bytes; /**< bytes of each memory, in push order */
  GArray *pts; /**< timestamp of each buffer, in push order */
  gchar *caps; /**< caps of the sink pad at the first buffer */
} repo_seq_out_s;

/**
 * @brief Write a static repository of two uint8 tensors of 4 and 16 bytes per
 * sample, where each byte holds its offset in the data file.
 */
static void
_write_static_seq_repo (const gchar *framerate = "0/1")
{
  guint8 data[REPO_SEQ_SAMPLES * REPO_SEQ_SAMPLE_SIZE];
  g_autofree gchar *json_str = g_strdup_printf (
      "{\"gst_caps\":\"" REPO_SEQ_CAPS ",framerate=%s\",\"total_samples\":%u}",
      framerate, REPO_SEQ_SAMPLES);
  guint i;

  for (i = 0; i < sizeof (data); i++)
    data[i] = (guint8) i;

  EXPECT_TRUE (g_file_set_contents (REPO_DATA, (const gchar *) data, sizeof (data), NULL));
  EXPECT_TRUE (g_file_set_contents (REPO_JSON, json_str, -1, NULL));
}

/**
 * @brief fakesink handoff callback recording the memories of each buffer.
 */
static void
_repo_seq_handoff_cb (GstElement *element, GstBuffer *buffer, GstPad *pad, gpointer user_data)
{
  repo_seq_out_s *out = (repo_seq_out_s *) user_data;
  guint i, n = gst_buffer_n_memory (buffer);
  GstClockTime pts = GST_BUFFER_PTS (buffer);
  GstMapInfo map;

  g_array_append_val (out->pts, pts);
  if (!out->caps) {
    GstCaps *caps = gst_pad_get_current_caps (pad);

    out->caps = caps ? gst_caps_to_string (caps) : g_strdup ("");
    if (caps)
      gst_caps_unref (caps);
  }

  for (i = 0; i < n; i++) {
    GstMemory *mem = gst_buffer_peek_memory (buffer, i);
    gsize size = 0;

    if (gst_memory_map (mem, &map, GST_MAP_READ)) {
      size = map.size;
      g_byte_array_append (out->bytes, map.data, map.size);
      gst_memory_unmap (mem, &map);
    }
    g_array_append_val (out->sizes, size);
  }
}

/**
 * @brief Run @a pipeline and record the memories its datareposrc pushed into @a out.
 */
static void
_run_repo_seq_pipeline (GstElement *pipeline, repo_run_s *run, repo_seq_out_s *out)
{
  GstElement *sink = gst_bin_get_by_name (GST_BIN (pipeline), "sink0");
  gulong id;

  ASSERT_NE (sink, nullptr);
  out->sizes = g_array_new (FALSE, FALSE, sizeof (gsize));
  out->bytes = g_byte_array_new ();
  out->pts = g_array_new (FALSE, FALSE, sizeof (GstClockTime));
  id = g_signal_connect (sink, "handoff", G_CALLBACK (_repo_seq_handoff_cb), out);
  _run_repo_pipeline (pipeline, run);
  g_signal_handler_disconnect (sink, id);
  gst_object_unref (sink);
}

/**
 * @brief Free what _run_repo_seq_pipeline () recorded.
 */
static void
_repo_seq_out_clear (repo_seq_out_s *out)
{
  g_clear_pointer (&out->sizes, g_array_unref);
  g_clear_pointer (&out->bytes, g_byte_array_unref);
  g_clear_pointer (&out->pts, g_array_unref);
  g_clear_pointer (&out->caps, g_free);
}

/**
 * @brief Expect that samples [@a start, @a stop] were pushed in order,
 * @a epochs times, each with the tensors of @a seq in that order.
 */
static void
_expect_seq_samples (const repo_seq_out_s *out, guint start, guint stop,
    const guint *seq, guint seq_cnt, guint epochs = 1)
{
  g_autoptr (GByteArray) expected = g_byte_array_new ();
  guint e, s, t, i, n = 0;

  for (e = 0; e < epochs; e++) {
    for (s = start; s <= stop; s++) {
      for (t = 0; t < seq_cnt; t++, n++) {
        gsize offset = s * REPO_SEQ_SAMPLE_SIZE + repo_seq_offset[seq[t]];

        for (i = 0; i < repo_seq_size[seq[t]]; i++) {
          guint8 b = (guint8) (offset + i);
          g_byte_array_append (expected, &b, 1);
        }
        if (n < out->sizes->len) {
          EXPECT_EQ (g_array_index (out->sizes, gsize, n), repo_seq_size[seq[t]])
              << "memory " << n;
        }
      }
    }
  }

  EXPECT_EQ (out->sizes->len, n);
  ASSERT_EQ (out->bytes->len, expected->len);
  EXPECT_EQ (memcmp (out->bytes->data, expected->data, expected->len), 0);
}

/**
 * @brief Expect that the pushed buffers had caps of @a num_tensors uint8
 * tensors of @a dims, at @a rate_n / @a rate_d. Tensors in @a dims are
 * separated by ',', caps may use ',' or '.'.
 */
static void
_expect_seq_caps (const repo_seq_out_s *out, gint num_tensors,
    const gchar *dims, gint rate_n = 0, gint rate_d = 1)
{
  g_autofree gchar *types = NULL;
  g_autofree gchar *caps_dims = NULL;
  g_autofree gchar *caps_types = NULL;
  GstCaps *caps;
  GstStructure *s;
  gint num = 0, n = 0, d = 0, i;

  ASSERT_NE (out->caps, nullptr);
  caps = gst_caps_from_string (out->caps);
  ASSERT_NE (caps, nullptr) << out->caps;
  s = gst_caps_get_structure (caps, 0);

  types = g_strdup ("uint8");
  for (i = 1; i < num_tensors; i++) {
    gchar *more = g_strconcat (types, ",uint8", NULL);
    g_free (types);
    types = more;
  }
  caps_dims = g_strdup (gst_structure_get_string (s, "dimensions"));
  caps_types = g_strdup (gst_structure_get_string (s, "types"));
  if (caps_dims)
    g_strdelimit (caps_dims, ".", ',');
  if (caps_types)
    g_strdelimit (caps_types, ".", ',');

  EXPECT_TRUE (gst_structure_get_int (s, "num_tensors", &num)) << out->caps;
  EXPECT_EQ (num, num_tensors) << out->caps;
  EXPECT_STREQ (caps_dims, dims) << out->caps;
  EXPECT_STREQ (caps_types, types) << out->caps;
  EXPECT_TRUE (gst_structure_get_fraction (s, "framerate", &n, &d)) << out->caps;
  EXPECT_EQ (n, rate_n) << out->caps;
  EXPECT_EQ (d, rate_d) << out->caps;
  gst_caps_unref (caps);
}

/**
 * @brief Read the static repository with @a seq as tensors-sequence, or without
 * the property if @a seq is NULL.
 */
static void
_read_static_seq_repo (const gchar *seq, repo_run_s *run, repo_seq_out_s *out)
{
  g_autofree gchar *str_pipeline
      = g_strdup_printf ("datareposrc name=src0 location=" REPO_DATA " json=" REPO_JSON
                         " is-shuffle=false %s%s ! fakesink name=sink0",
          seq ? "tensors-sequence=" : "", seq ? seq : "");
  GstElement *pipeline = gst_parse_launch (str_pipeline, NULL);

  ASSERT_NE (pipeline, nullptr);
  _run_repo_seq_pipeline (pipeline, run, out);
  gst_object_unref (pipeline);
}

/**
 * @brief A tensors-sequence that reorders tensors of unequal sizes reads each
 * tensor at its own offset in every sample.
 */
TEST (datareposrc, readStaticTensorsSequenceReordered)
{
  repo_run_s run = {};
  repo_seq_out_s out = {};
  const guint seq[] = { 1U, 0U };

  _write_static_seq_repo ();
  _read_static_seq_repo ("1,0", &run, &out);

  EXPECT_EQ (run.type, GST_MESSAGE_EOS);
  EXPECT_EQ (run.buffers, REPO_SEQ_SAMPLES);
  EXPECT_EQ (run.last_mems, 2U);
  _expect_seq_caps (&out, 2, "16,4");
  _expect_seq_samples (&out, 0, REPO_SEQ_SAMPLES - 1, seq, 2);
  _repo_seq_out_clear (&out);
  g_remove (REPO_DATA);
  g_remove (REPO_JSON);
}

/**
 * @brief A tensors-sequence that picks the last tensor keeps the sample stride of the repository.
 */
TEST (datareposrc, readStaticTensorsSequenceLast)
{
  repo_run_s run = {};
  repo_seq_out_s out = {};
  const guint seq[] = { 1U };

  _write_static_seq_repo ();
  _read_static_seq_repo ("1", &run, &out);

  EXPECT_EQ (run.type, GST_MESSAGE_EOS);
  EXPECT_EQ (run.buffers, REPO_SEQ_SAMPLES);
  EXPECT_EQ (run.last_mems, 1U);
  _expect_seq_caps (&out, 1, "16");
  _expect_seq_samples (&out, 0, REPO_SEQ_SAMPLES - 1, seq, 1);
  _repo_seq_out_clear (&out);
  g_remove (REPO_DATA);
  g_remove (REPO_JSON);
}

/**
 * @brief A tensors-sequence that picks the first tensor keeps the sample stride of the repository.
 */
TEST (datareposrc, readStaticTensorsSequenceFirst)
{
  repo_run_s run = {};
  repo_seq_out_s out = {};
  const guint seq[] = { 0U };

  _write_static_seq_repo ();
  _read_static_seq_repo ("0", &run, &out);

  EXPECT_EQ (run.type, GST_MESSAGE_EOS);
  EXPECT_EQ (run.buffers, REPO_SEQ_SAMPLES);
  EXPECT_EQ (run.last_mems, 1U);
  _expect_seq_caps (&out, 1, "4");
  _expect_seq_samples (&out, 0, REPO_SEQ_SAMPLES - 1, seq, 1);
  _repo_seq_out_clear (&out);
  g_remove (REPO_DATA);
  g_remove (REPO_JSON);
}

/**
 * @brief A tensors-sequence keeps the framerate of the repository in its caps
 * and timestamps.
 */
TEST (datareposrc, readStaticTensorsSequenceFramerate)
{
  repo_run_s run = {};
  repo_seq_out_s out = {};
  const guint seq[] = { 1U, 0U };
  guint i;

  _write_static_seq_repo ("10/1");
  _read_static_seq_repo ("1,0", &run, &out);

  EXPECT_EQ (run.type, GST_MESSAGE_EOS);
  _expect_seq_caps (&out, 2, "16,4", 10, 1);
  _expect_seq_samples (&out, 0, REPO_SEQ_SAMPLES - 1, seq, 2);
  ASSERT_EQ (out.pts->len, REPO_SEQ_SAMPLES);
  for (i = 1; i < REPO_SEQ_SAMPLES; i++)
    EXPECT_GE (g_array_index (out.pts, GstClockTime, i),
        g_array_index (out.pts, GstClockTime, i - 1));
  EXPECT_GT (g_array_index (out.pts, GstClockTime, REPO_SEQ_SAMPLES - 1), 0U);
  _repo_seq_out_clear (&out);
  g_remove (REPO_DATA);
  g_remove (REPO_JSON);
}

/**
 * @brief Without tensors-sequence, every tensor of a sample is read in order.
 */
TEST (datareposrc, readStaticTensorsNoSequence)
{
  repo_run_s run = {};
  repo_seq_out_s out = {};
  const guint seq[] = { 0U, 1U };

  _write_static_seq_repo ();
  _read_static_seq_repo (NULL, &run, &out);

  EXPECT_EQ (run.type, GST_MESSAGE_EOS);
  EXPECT_EQ (run.buffers, REPO_SEQ_SAMPLES);
  EXPECT_EQ (run.last_mems, 2U);
  _expect_seq_samples (&out, 0, REPO_SEQ_SAMPLES - 1, seq, 2);
  _repo_seq_out_clear (&out);
  g_remove (REPO_DATA);
  g_remove (REPO_JSON);
}

/**
 * @brief A tensors-sequence index past the tensors of a sample is refused at NULL to READY.
 */
TEST (datareposrc, readStaticTensorsSequenceOutOfRange_n)
{
  repo_run_s run = {};
  repo_seq_out_s out = {};

  _write_static_seq_repo ();
  _read_static_seq_repo ("2", &run, &out);

  EXPECT_EQ (run.type, GST_MESSAGE_ANY);
  EXPECT_EQ (run.buffers, 0U);
  EXPECT_EQ (out.sizes->len, 0U);
  _repo_seq_out_clear (&out);
  g_remove (REPO_DATA);
  g_remove (REPO_JSON);
}

/**
 * @brief A tensors-sequence set before the JSON file applies to the tensors of that file.
 */
TEST (datareposrc, readStaticTensorsSequenceBeforeJson)
{
  repo_run_s run = {};
  repo_seq_out_s out = {};
  const guint seq[] = { 1U, 0U };
  GstElement *pipeline;

  _write_static_seq_repo ();
  pipeline = gst_parse_launch ("datareposrc name=src0 tensors-sequence=1,0 location=" REPO_DATA
                               " json=" REPO_JSON " is-shuffle=false ! fakesink name=sink0",
      NULL);
  ASSERT_NE (pipeline, nullptr);
  _run_repo_seq_pipeline (pipeline, &run, &out);
  gst_object_unref (pipeline);

  EXPECT_EQ (run.type, GST_MESSAGE_EOS);
  _expect_seq_caps (&out, 2, "16,4");
  _expect_seq_samples (&out, 0, REPO_SEQ_SAMPLES - 1, seq, 2);
  _repo_seq_out_clear (&out);
  g_remove (REPO_DATA);
  g_remove (REPO_JSON);
}

/**
 * @brief A reordering tensors-sequence on a repository written by datareposink
 * returns the tensors of each sample that a read without it returns, swapped.
 */
TEST (datareposrc, readSinkRepoTensorsSequenceReordered)
{
  repo_run_s run = {};
  repo_seq_out_s plain = {}, reordered = {};
  GstBus *bus;
  GMainLoop *loop;
  guint s;
  GstElement *pipeline = gst_parse_launch (
      "videotestsrc num-buffers=3 pattern=snow ! "
      "video/x-raw,format=GRAY8,width=4,height=1,framerate=10/1 ! tensor_converter ! mux.sink_0 "
      "videotestsrc num-buffers=3 pattern=snow ! "
      "video/x-raw,format=GRAY8,width=16,height=1,framerate=10/1 ! tensor_converter ! mux.sink_1 "
      "tensor_mux name=mux sync-mode=nosync ! datareposink location=" REPO_DATA
      " json=" REPO_JSON,
      NULL);

  ASSERT_NE (pipeline, nullptr);
  loop = g_main_loop_new (NULL, FALSE);
  bus = gst_pipeline_get_bus (GST_PIPELINE (pipeline));
  gst_bus_add_watch (bus, bus_callback, loop);
  gst_object_unref (bus);
  EXPECT_EQ (setPipelineStateSync (pipeline, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT), 0);
  g_main_loop_run (loop);
  setPipelineStateSync (pipeline, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT);
  gst_object_unref (pipeline);
  g_main_loop_unref (loop);

  _read_static_seq_repo (NULL, &run, &plain);
  EXPECT_EQ (run.type, GST_MESSAGE_EOS);
  run = {};
  _read_static_seq_repo ("1,0", &run, &reordered);
  EXPECT_EQ (run.type, GST_MESSAGE_EOS);

  ASSERT_EQ (plain.sizes->len, 2U * REPO_SEQ_SAMPLES);
  ASSERT_EQ (reordered.sizes->len, 2U * REPO_SEQ_SAMPLES);
  ASSERT_EQ (plain.bytes->len, REPO_SEQ_SAMPLES * REPO_SEQ_SAMPLE_SIZE);
  ASSERT_EQ (reordered.bytes->len, REPO_SEQ_SAMPLES * REPO_SEQ_SAMPLE_SIZE);
  for (s = 0; s < REPO_SEQ_SAMPLES; s++) {
    const guint8 *p = plain.bytes->data + s * REPO_SEQ_SAMPLE_SIZE;
    const guint8 *r = reordered.bytes->data + s * REPO_SEQ_SAMPLE_SIZE;

    EXPECT_EQ (g_array_index (reordered.sizes, gsize, 2 * s), 16U);
    EXPECT_EQ (g_array_index (reordered.sizes, gsize, 2 * s + 1), 4U);
    EXPECT_EQ (memcmp (r, p + 4, 16), 0) << "sample " << s;
    EXPECT_EQ (memcmp (r + 16, p, 4), 0) << "sample " << s;
  }

  _repo_seq_out_clear (&plain);
  _repo_seq_out_clear (&reordered);
  g_remove (REPO_DATA);
  g_remove (REPO_JSON);
}

/**
 * @brief A stop-sample-index one past the repository set while READY is refused when the element starts.
 */
TEST (datareposrc, readStaticTensorsStopOutOfRangeSetInReady_n)
{
  repo_run_s run = {};
  GstElement *src = NULL;
  GstElement *pipeline = _repo_bare_pipeline (&src);

  ASSERT_NE (pipeline, nullptr);
  ASSERT_NE (src, nullptr);
  _write_static_seq_repo ();

  g_object_set (src, "json", REPO_JSON, "location", REPO_DATA, "is-shuffle", FALSE, NULL);
  EXPECT_EQ (gst_element_set_state (pipeline, GST_STATE_READY), GST_STATE_CHANGE_SUCCESS);
  g_object_set (src, "stop-sample-index", REPO_SEQ_SAMPLES, NULL);

  _run_repo_pipeline (pipeline, &run);
  gst_object_unref (src);
  gst_object_unref (pipeline);
  EXPECT_NE (strstr (run.error_debug, "stop-sample-index"), nullptr);
  _expect_range_refused (&run);
}

/**
 * @brief The last sample of the repository set as stop-sample-index while READY is read.
 */
TEST (datareposrc, readStaticTensorsStopAtLastSampleSetInReady)
{
  repo_run_s run = {};
  repo_seq_out_s out = {};
  const guint seq[] = { 0U, 1U };
  GstElement *src = NULL;
  GstElement *pipeline = _repo_bare_pipeline (&src);

  ASSERT_NE (pipeline, nullptr);
  ASSERT_NE (src, nullptr);
  _write_static_seq_repo ();

  g_object_set (src, "json", REPO_JSON, "location", REPO_DATA, "is-shuffle", FALSE, NULL);
  EXPECT_EQ (gst_element_set_state (pipeline, GST_STATE_READY), GST_STATE_CHANGE_SUCCESS);
  g_object_set (src, "start-sample-index", 1U, "stop-sample-index",
      REPO_SEQ_SAMPLES - 1, NULL);

  _run_repo_seq_pipeline (pipeline, &run, &out);
  gst_object_unref (src);
  gst_object_unref (pipeline);

  EXPECT_EQ (run.type, GST_MESSAGE_EOS);
  _expect_seq_samples (&out, 1, REPO_SEQ_SAMPLES - 1, seq, 2);
  _repo_seq_out_clear (&out);
  g_remove (REPO_DATA);
  g_remove (REPO_JSON);
}

/**
 * @brief A stop-sample-index one past a flexible repository set while READY is refused when the element starts.
 */
TEST (datareposrc, readCraftedStopOutOfRangeSetInReady_n)
{
  repo_run_s run = {};
  GstElement *src = NULL;
  GstElement *pipeline = _repo_bare_pipeline (&src);

  ASSERT_NE (pipeline, nullptr);
  ASSERT_NE (src, nullptr);
  _write_flexible_repo (4, 2);
  _write_valid_flexible_json (REPO_JSON, 4, 2);

  g_object_set (src, "json", REPO_JSON, "location", REPO_DATA, "is-shuffle", FALSE, NULL);
  EXPECT_EQ (gst_element_set_state (pipeline, GST_STATE_READY), GST_STATE_CHANGE_SUCCESS);
  g_object_set (src, "stop-sample-index", 4U, NULL);

  _run_repo_pipeline (pipeline, &run);
  gst_object_unref (src);
  gst_object_unref (pipeline);
  EXPECT_NE (strstr (run.error_debug, "stop-sample-index"), nullptr);
  _expect_range_refused (&run);
}

/**
 * @brief A stop-sample-index one past an octet repository set while READY is refused when the element starts.
 */
TEST (datareposrc, readOctetStopOutOfRangeSetInReady_n)
{
  repo_run_s run = {};
  GstElement *src = NULL;
  GstElement *pipeline = _repo_bare_pipeline (&src);
  gsize size;

  ASSERT_NE (pipeline, nullptr);
  ASSERT_NE (src, nullptr);
  size = _write_flexible_repo (4, 2);
  _write_octet_json (size / 2, 2);

  g_object_set (src, "json", REPO_JSON, "location", REPO_DATA, "is-shuffle", FALSE, NULL);
  EXPECT_EQ (gst_element_set_state (pipeline, GST_STATE_READY), GST_STATE_CHANGE_SUCCESS);
  g_object_set (src, "stop-sample-index", 2U, NULL);

  _run_repo_pipeline (pipeline, &run);
  gst_object_unref (src);
  gst_object_unref (pipeline);
  EXPECT_NE (strstr (run.error_debug, "stop-sample-index"), nullptr);
  _expect_range_refused (&run);
}

/**
 * @brief An invalid tensors-sequence set while READY is refused when the
 * element starts instead of pushing buffers without tensors.
 */
TEST (datareposrc, readStaticTensorsSequenceInvalidSetInReady_n)
{
  repo_run_s run = {};
  GstElement *src = NULL;
  GstElement *pipeline = _repo_bare_pipeline (&src);

  ASSERT_NE (pipeline, nullptr);
  ASSERT_NE (src, nullptr);
  _write_static_seq_repo ();

  g_object_set (src, "json", REPO_JSON, "location", REPO_DATA, "is-shuffle", FALSE, NULL);
  EXPECT_EQ (gst_element_set_state (pipeline, GST_STATE_READY), GST_STATE_CHANGE_SUCCESS);
  g_object_set (src, "tensors-sequence", "5", NULL);

  _run_repo_pipeline (pipeline, &run);
  gst_object_unref (src);
  gst_object_unref (pipeline);
  EXPECT_NE (strstr (run.error_debug, "tensors-sequence"), nullptr);
  _expect_range_refused (&run);
}

/**
 * @brief The same datareposrc reads all its epochs again after it went back to NULL.
 */
TEST (datareposrc, readStaticTensorsRestartAfterEos)
{
  repo_run_s run = {};
  repo_seq_out_s out = {};
  const guint seq[] = { 0U, 1U };
  guint r, epochs = 0;
  GstElement *src = NULL;
  GstElement *pipeline = _repo_bare_pipeline (&src);

  ASSERT_NE (pipeline, nullptr);
  ASSERT_NE (src, nullptr);
  _write_static_seq_repo ();

  g_object_set (src, "location", REPO_DATA, "json", REPO_JSON, "is-shuffle",
      FALSE, "epochs", 2U, NULL);
  for (r = 0; r < 2; r++) {
    run = {};
    _run_repo_seq_pipeline (pipeline, &run, &out);
    EXPECT_EQ (run.type, GST_MESSAGE_EOS) << "run " << r;
    _expect_seq_samples (&out, 0, REPO_SEQ_SAMPLES - 1, seq, 2, 2);
    _repo_seq_out_clear (&out);
    g_clear_pointer (&run.error_src, g_free);

    g_object_get (src, "epochs", &epochs, NULL);
    EXPECT_EQ (epochs, 2U) << "run " << r;
  }

  gst_object_unref (src);
  gst_object_unref (pipeline);
  g_remove (REPO_DATA);
  g_remove (REPO_JSON);
}

/**
 * @brief A sample range changed after a run is read from its own first sample.
 */
TEST (datareposrc, readStaticTensorsRestartWithNewRange)
{
  repo_run_s run = {};
  repo_seq_out_s out = {};
  const guint seq[] = { 0U, 1U };
  GstElement *src = NULL;
  GstElement *pipeline = _repo_bare_pipeline (&src);

  ASSERT_NE (pipeline, nullptr);
  ASSERT_NE (src, nullptr);
  _write_static_seq_repo ();

  g_object_set (src, "location", REPO_DATA, "json", REPO_JSON, "is-shuffle", FALSE, NULL);
  _run_repo_seq_pipeline (pipeline, &run, &out);
  EXPECT_EQ (run.type, GST_MESSAGE_EOS);
  _expect_seq_samples (&out, 0, REPO_SEQ_SAMPLES - 1, seq, 2);
  _repo_seq_out_clear (&out);

  run = {};
  g_object_set (src, "start-sample-index", 1U, "stop-sample-index", 1U, NULL);
  _run_repo_seq_pipeline (pipeline, &run, &out);
  EXPECT_EQ (run.type, GST_MESSAGE_EOS);
  _expect_seq_samples (&out, 1, 1, seq, 2);
  _repo_seq_out_clear (&out);
  g_clear_pointer (&run.error_src, g_free);

  gst_object_unref (src);
  gst_object_unref (pipeline);
  g_remove (REPO_DATA);
  g_remove (REPO_JSON);
}

/**
 * @brief A tensors-sequence set again after a run picks from the tensors of the
 * repository, not from the ones the previous sequence picked.
 */
TEST (datareposrc, readStaticTensorsSequenceChangedAfterRun)
{
  repo_run_s run = {};
  repo_seq_out_s out = {};
  const guint seq0[] = { 1U };
  const guint seq1[] = { 0U, 1U };
  GstElement *src = NULL;
  GstElement *pipeline = _repo_bare_pipeline (&src);

  ASSERT_NE (pipeline, nullptr);
  ASSERT_NE (src, nullptr);
  _write_static_seq_repo ();

  g_object_set (src, "location", REPO_DATA, "json", REPO_JSON, "is-shuffle",
      FALSE, "tensors-sequence", "1", NULL);
  _run_repo_seq_pipeline (pipeline, &run, &out);
  EXPECT_EQ (run.type, GST_MESSAGE_EOS);
  _expect_seq_samples (&out, 0, REPO_SEQ_SAMPLES - 1, seq0, 1);
  _repo_seq_out_clear (&out);

  run = {};
  g_object_set (src, "tensors-sequence", "0,1", NULL);
  _run_repo_seq_pipeline (pipeline, &run, &out);
  EXPECT_EQ (run.type, GST_MESSAGE_EOS);
  EXPECT_EQ (run.last_mems, 2U);
  _expect_seq_samples (&out, 0, REPO_SEQ_SAMPLES - 1, seq1, 2);
  _repo_seq_out_clear (&out);
  g_clear_pointer (&run.error_src, g_free);

  gst_object_unref (src);
  gst_object_unref (pipeline);
  g_remove (REPO_DATA);
  g_remove (REPO_JSON);
}

/**
 * @brief A restarted datareposrc whose data file was removed after the first
 * run reports it missing instead of reading from a closed file.
 */
TEST (datareposrc, readStaticTensorsRestartFileRemoved_n)
{
  repo_run_s run = {};
  GstElement *src = NULL;
  GstElement *pipeline = _repo_bare_pipeline (&src);

  ASSERT_NE (pipeline, nullptr);
  ASSERT_NE (src, nullptr);
  _write_static_seq_repo ();

  g_object_set (src, "location", REPO_DATA, "json", REPO_JSON, "is-shuffle", FALSE, NULL);
  _run_repo_pipeline (pipeline, &run);
  EXPECT_EQ (run.type, GST_MESSAGE_EOS);

  g_remove (REPO_DATA);
  run = {};
  _run_repo_pipeline (pipeline, &run);
  gst_object_unref (src);
  gst_object_unref (pipeline);

  EXPECT_EQ (run.type, GST_MESSAGE_ERROR);
  EXPECT_STREQ (run.error_src, "src0");
  EXPECT_EQ (run.error_domain, GST_RESOURCE_ERROR);
  EXPECT_EQ (run.error_code, GST_RESOURCE_ERROR_NOT_FOUND);
  g_clear_pointer (&run.error_src, g_free);
  g_remove (REPO_JSON);
}

/**
 * @brief A restarted datareposrc timestamps its buffers from the start again.
 */
TEST (datareposrc, readStaticTensorsRestartTimestamps)
{
  repo_run_s run = {};
  repo_seq_out_s first = {}, second = {};
  GstElement *src = NULL;
  GstElement *pipeline = _repo_bare_pipeline (&src);
  guint i;

  ASSERT_NE (pipeline, nullptr);
  ASSERT_NE (src, nullptr);
  _write_static_seq_repo ("10/1");

  g_object_set (src, "location", REPO_DATA, "json", REPO_JSON, "is-shuffle", FALSE, NULL);
  _run_repo_seq_pipeline (pipeline, &run, &first);
  EXPECT_EQ (run.type, GST_MESSAGE_EOS);
  run = {};
  _run_repo_seq_pipeline (pipeline, &run, &second);
  EXPECT_EQ (run.type, GST_MESSAGE_EOS);
  gst_object_unref (src);
  gst_object_unref (pipeline);

  ASSERT_EQ (first.pts->len, REPO_SEQ_SAMPLES);
  ASSERT_EQ (second.pts->len, REPO_SEQ_SAMPLES);
  EXPECT_EQ (g_array_index (second.pts, GstClockTime, 0), 0U);
  for (i = 0; i < REPO_SEQ_SAMPLES; i++)
    EXPECT_EQ (g_array_index (second.pts, GstClockTime, i),
        g_array_index (first.pts, GstClockTime, i))
        << "buffer " << i;

  _repo_seq_out_clear (&first);
  _repo_seq_out_clear (&second);
  g_remove (REPO_DATA);
  g_remove (REPO_JSON);
}

/**
 * @brief Every epoch of every run of a restarted shuffled datareposrc reads
 * each sample of its range exactly once.
 */
TEST (datareposrc, readStaticTensorsRestartShuffled)
{
  repo_run_s run = {};
  repo_seq_out_s out = {};
  GstElement *src = NULL;
  GstElement *pipeline = _repo_bare_pipeline (&src);
  const guint epochs = 2;
  guint r, e, s, i;

  ASSERT_NE (pipeline, nullptr);
  ASSERT_NE (src, nullptr);
  _write_static_seq_repo ();

  g_object_set (src, "location", REPO_DATA, "json", REPO_JSON, "is-shuffle",
      TRUE, "epochs", epochs, NULL);
  for (r = 0; r < 2; r++) {
    run = {};
    _run_repo_seq_pipeline (pipeline, &run, &out);
    EXPECT_EQ (run.type, GST_MESSAGE_EOS) << "run " << r;
    ASSERT_EQ (out.bytes->len, epochs * REPO_SEQ_SAMPLES * REPO_SEQ_SAMPLE_SIZE)
        << "run " << r;

    for (e = 0; e < epochs; e++) {
      guint seen = 0;

      for (s = 0; s < REPO_SEQ_SAMPLES; s++) {
        const guint8 *sample = out.bytes->data + (e * REPO_SEQ_SAMPLES + s) * REPO_SEQ_SAMPLE_SIZE;
        guint index = sample[0] / REPO_SEQ_SAMPLE_SIZE;

        EXPECT_EQ (sample[0] % REPO_SEQ_SAMPLE_SIZE, 0U);
        for (i = 1; i < REPO_SEQ_SAMPLE_SIZE; i++)
          EXPECT_EQ ((guint) sample[i], sample[0] + i);
        if (index < REPO_SEQ_SAMPLES)
          seen |= 1U << index;
      }
      EXPECT_EQ (seen, (1U << REPO_SEQ_SAMPLES) - 1) << "run " << r << " epoch " << e;
    }
    _repo_seq_out_clear (&out);
  }

  gst_object_unref (src);
  gst_object_unref (pipeline);
  g_remove (REPO_DATA);
  g_remove (REPO_JSON);
}

/**
 * @brief A JSON file set again after a run keeps the tensors-sequence applied
 * to the caps that are negotiated.
 */
TEST (datareposrc, readStaticTensorsSequenceJsonResetAfterRun)
{
  repo_run_s run = {};
  repo_seq_out_s out = {};
  const guint seq[] = { 1U, 0U };
  GstElement *src = NULL;
  GstElement *pipeline = _repo_bare_pipeline (&src);
  guint r;

  ASSERT_NE (pipeline, nullptr);
  ASSERT_NE (src, nullptr);
  _write_static_seq_repo ();

  g_object_set (src, "location", REPO_DATA, "json", REPO_JSON, "is-shuffle",
      FALSE, "tensors-sequence", "1,0", NULL);
  for (r = 0; r < 2; r++) {
    run = {};
    _run_repo_seq_pipeline (pipeline, &run, &out);
    EXPECT_EQ (run.type, GST_MESSAGE_EOS) << "run " << r;
    _expect_seq_caps (&out, 2, "16,4");
    _expect_seq_samples (&out, 0, REPO_SEQ_SAMPLES - 1, seq, 2);
    _repo_seq_out_clear (&out);
    g_object_set (src, "json", REPO_JSON, NULL);
  }

  gst_object_unref (src);
  gst_object_unref (pipeline);
  g_remove (REPO_DATA);
  g_remove (REPO_JSON);
}

/**
 * @brief A restarted image datareposrc whose first image of the range is gone
 * reports the read error instead of a silent EOS from the previous run.
 */
TEST (datareposrc, readImageFilesRestartFirstMissing_n)
{
  repo_run_s run = {};
  GstElement *src = NULL;
  GstElement *pipeline = _repo_bare_pipeline (&src);
  guint i;

  ASSERT_NE (pipeline, nullptr);
  ASSERT_NE (src, nullptr);
  create_image_test_file ();

  g_object_set (src, "location", "img_%02d.png", "json", "img.json", "is-shuffle",
      FALSE, "start-sample-index", 1U, "stop-sample-index", 4U, NULL);
  _run_repo_pipeline (pipeline, &run);
  EXPECT_EQ (run.type, GST_MESSAGE_EOS);
  EXPECT_EQ (run.buffers, 4U);

  g_remove ("img_01.png");
  run = {};
  _run_repo_pipeline (pipeline, &run);
  gst_object_unref (src);
  gst_object_unref (pipeline);

  EXPECT_EQ (run.type, GST_MESSAGE_ERROR);
  EXPECT_STREQ (run.error_src, "src0");
  EXPECT_EQ (run.error_domain, GST_RESOURCE_ERROR);
  EXPECT_EQ (run.error_code, GST_RESOURCE_ERROR_READ);
  EXPECT_EQ (run.buffers, 0U);
  g_clear_pointer (&run.error_src, g_free);

  g_remove ("img.json");
  for (i = 0; i < 5; i++) {
    g_autofree gchar *filename = g_strdup_printf ("img_%02d.png", i);
    g_remove (filename);
  }
}

/**
 * @brief A tensors-sequence cleared after a run reads and negotiates all
 * tensors of a sample again.
 */
TEST (datareposrc, readStaticTensorsSequenceClearedAfterRun)
{
  repo_run_s run = {};
  repo_seq_out_s out = {};
  const guint seq0[] = { 1U };
  const guint seq1[] = { 0U, 1U };
  GstElement *src = NULL;
  GstElement *pipeline = _repo_bare_pipeline (&src);

  ASSERT_NE (pipeline, nullptr);
  ASSERT_NE (src, nullptr);
  _write_static_seq_repo ();

  g_object_set (src, "location", REPO_DATA, "json", REPO_JSON, "is-shuffle",
      FALSE, "tensors-sequence", "1", NULL);
  _run_repo_seq_pipeline (pipeline, &run, &out);
  EXPECT_EQ (run.type, GST_MESSAGE_EOS);
  _expect_seq_samples (&out, 0, REPO_SEQ_SAMPLES - 1, seq0, 1);
  _repo_seq_out_clear (&out);

  run = {};
  g_object_set (src, "tensors-sequence", NULL, NULL);
  _run_repo_seq_pipeline (pipeline, &run, &out);
  EXPECT_EQ (run.type, GST_MESSAGE_EOS);
  _expect_seq_caps (&out, 2, "4,16");
  _expect_seq_samples (&out, 0, REPO_SEQ_SAMPLES - 1, seq1, 2);
  _repo_seq_out_clear (&out);

  gst_object_unref (src);
  gst_object_unref (pipeline);
  g_remove (REPO_DATA);
  g_remove (REPO_JSON);
}

/**
 * @brief A tensors-sequence cleared while READY reads and negotiates all
 * tensors of a sample.
 */
TEST (datareposrc, readStaticTensorsSequenceClearedInReady)
{
  repo_run_s run = {};
  repo_seq_out_s out = {};
  const guint seq[] = { 0U, 1U };
  GstElement *src = NULL;
  GstElement *pipeline = _repo_bare_pipeline (&src);

  ASSERT_NE (pipeline, nullptr);
  ASSERT_NE (src, nullptr);
  _write_static_seq_repo ();

  g_object_set (src, "location", REPO_DATA, "json", REPO_JSON, "is-shuffle",
      FALSE, "tensors-sequence", "1", NULL);
  EXPECT_EQ (gst_element_set_state (pipeline, GST_STATE_READY), GST_STATE_CHANGE_SUCCESS);
  g_object_set (src, "tensors-sequence", NULL, NULL);
  _run_repo_seq_pipeline (pipeline, &run, &out);
  gst_object_unref (src);
  gst_object_unref (pipeline);

  EXPECT_EQ (run.type, GST_MESSAGE_EOS);
  _expect_seq_caps (&out, 2, "4,16");
  _expect_seq_samples (&out, 0, REPO_SEQ_SAMPLES - 1, seq, 2);
  _repo_seq_out_clear (&out);
  g_remove (REPO_DATA);
  g_remove (REPO_JSON);
}

/**
 * @brief A tensors-sequence cleared before datareposrc is linked, which queries
 * its caps while NULL, negotiates the caps of all tensors.
 */
TEST (datareposrc, readStaticTensorsSequenceClearedBeforeLink)
{
  repo_run_s run = {};
  repo_seq_out_s out = {};
  const guint seq[] = { 0U, 1U };
  GstElement *pipeline = gst_pipeline_new (NULL);
  GstElement *src = gst_element_factory_make ("datareposrc", "src0");
  GstElement *sink = gst_element_factory_make ("fakesink", "sink0");

  ASSERT_NE (pipeline, nullptr);
  ASSERT_NE (src, nullptr);
  ASSERT_NE (sink, nullptr);
  _write_static_seq_repo ();

  g_object_set (src, "location", REPO_DATA, "json", REPO_JSON, "is-shuffle", FALSE, NULL);
  g_object_set (src, "tensors-sequence", NULL, NULL);
  gst_bin_add_many (GST_BIN (pipeline), src, sink, NULL);
  ASSERT_TRUE (gst_element_link (src, sink));

  _run_repo_seq_pipeline (pipeline, &run, &out);
  gst_object_unref (pipeline);

  EXPECT_EQ (run.type, GST_MESSAGE_EOS);
  _expect_seq_caps (&out, 2, "4,16");
  _expect_seq_samples (&out, 0, REPO_SEQ_SAMPLES - 1, seq, 2);
  _repo_seq_out_clear (&out);
  g_remove (REPO_DATA);
  g_remove (REPO_JSON);
}

/**
 * @brief Run the static repository with @a seq as tensors-sequence (none if
 * NULL), go to READY, clear tensors-sequence, set a JSON file of three tensors
 * over the same data file and run again, expecting the caps and data of all three.
 */
static void
_run_json_changed_in_ready (const gchar *seq)
{
  repo_run_s run = {};
  repo_seq_out_s out = {};
  const gsize sizes[] = { 4U, 4U, 12U };
  GstElement *src = NULL;
  GstElement *pipeline = _repo_bare_pipeline (&src);
  guint i;

  ASSERT_NE (pipeline, nullptr);
  ASSERT_NE (src, nullptr);
  _write_static_seq_repo ();
  ASSERT_TRUE (g_file_set_contents ("crafted3.json",
      "{\"gst_caps\":\"other/tensors,format=static,num_tensors=3,"
      "dimensions=(string)4.4.12,types=(string)uint8.uint8.uint8,framerate=0/1\","
      "\"total_samples\":3}",
      -1, NULL));

  g_object_set (src, "location", REPO_DATA, "json", REPO_JSON, "is-shuffle", FALSE, NULL);
  if (seq)
    g_object_set (src, "tensors-sequence", seq, NULL);
  _run_repo_seq_pipeline (pipeline, &run, &out);
  EXPECT_EQ (run.type, GST_MESSAGE_EOS);
  _repo_seq_out_clear (&out);

  run = {};
  EXPECT_EQ (gst_element_set_state (pipeline, GST_STATE_READY), GST_STATE_CHANGE_SUCCESS);
  if (seq)
    g_object_set (src, "tensors-sequence", NULL, NULL);
  g_object_set (src, "json", "crafted3.json", NULL);
  _run_repo_seq_pipeline (pipeline, &run, &out);
  gst_object_unref (src);
  gst_object_unref (pipeline);

  EXPECT_EQ (run.type, GST_MESSAGE_EOS);
  _expect_seq_caps (&out, 3, "4,4,12");
  ASSERT_EQ (out.sizes->len, 3U * REPO_SEQ_SAMPLES);
  for (i = 0; i < out.sizes->len; i++)
    EXPECT_EQ (g_array_index (out.sizes, gsize, i), sizes[i % 3]) << "memory " << i;
  ASSERT_EQ (out.bytes->len, REPO_SEQ_SAMPLES * REPO_SEQ_SAMPLE_SIZE);
  for (i = 0; i < out.bytes->len; i++)
    EXPECT_EQ (out.bytes->data[i], (guint8) i) << "byte " << i;
  _repo_seq_out_clear (&out);
  g_remove (REPO_DATA);
  g_remove (REPO_JSON);
  g_remove ("crafted3.json");
}

/**
 * @brief A JSON file of three tensors set while READY, after a run of two
 * tensors without tensors-sequence, reads and negotiates all three tensors.
 */
TEST (datareposrc, readStaticTensorsJsonChangedInReady)
{
  _run_json_changed_in_ready (NULL);
}

/**
 * @brief A JSON file of three tensors set while READY, after a run with a
 * tensors-sequence that is cleared, reads and negotiates all three tensors.
 */
TEST (datareposrc, readStaticTensorsSequenceClearedJsonChangedInReady)
{
  _run_json_changed_in_ready ("1");
}

/**
 * @brief Pad probe stopping the stream of datareposrc at its second buffer,
 * so that it has read two samples and pushed one.
 */
static GstPadProbeReturn
_repo_stop_at_second_probe (GstPad *pad, GstPadProbeInfo *info, gpointer user_data)
{
  repo_run_s *run = (repo_run_s *) user_data;

  if (run->buffers == 0)
    return GST_PAD_PROBE_OK;

  gst_buffer_unref (GST_PAD_PROBE_INFO_BUFFER (info));
  GST_PAD_PROBE_INFO_FLOW_RETURN (info) = GST_FLOW_FLUSHING;
  if (run->type == GST_MESSAGE_UNKNOWN) {
    run->type = GST_MESSAGE_APPLICATION;
    g_main_loop_quit (run->loop);
  }

  return GST_PAD_PROBE_HANDLED;
}

/**
 * @brief A datareposrc stopped in the middle of a run reads its range from the
 * first sample again when it is restarted.
 */
TEST (datareposrc, readStaticTensorsRestartMidRun)
{
  repo_run_s run = {};
  repo_seq_out_s out = {};
  const guint seq[] = { 1U, 0U };
  GstElement *src = NULL;
  GstElement *pipeline = _repo_bare_pipeline (&src);
  GstPad *pad;
  gulong id;

  ASSERT_NE (pipeline, nullptr);
  ASSERT_NE (src, nullptr);
  pad = gst_element_get_static_pad (src, "src");
  ASSERT_NE (pad, nullptr);
  _write_static_seq_repo ();

  g_object_set (src, "location", REPO_DATA, "json", REPO_JSON, "is-shuffle",
      FALSE, "tensors-sequence", "1,0", NULL);
  id = gst_pad_add_probe (
      pad, GST_PAD_PROBE_TYPE_BUFFER, _repo_stop_at_second_probe, &run, NULL);
  _run_repo_seq_pipeline (pipeline, &run, &out);
  gst_pad_remove_probe (pad, id);
  EXPECT_EQ (run.type, GST_MESSAGE_APPLICATION);
  _expect_seq_samples (&out, 0, 0, seq, 2);
  _repo_seq_out_clear (&out);

  run = {};
  _run_repo_seq_pipeline (pipeline, &run, &out);
  gst_object_unref (pad);
  gst_object_unref (src);
  gst_object_unref (pipeline);

  EXPECT_EQ (run.type, GST_MESSAGE_EOS);
  _expect_seq_samples (&out, 0, REPO_SEQ_SAMPLES - 1, seq, 2);
  _repo_seq_out_clear (&out);
  g_remove (REPO_DATA);
  g_remove (REPO_JSON);
}

/**
 * @brief Main GTest
 */
int
main (int argc, char **argv)
{
  int result = -1;
  gchar *work_dir;

  try {
    testing::InitGoogleTest (&argc, argv);
  } catch (...) {
    g_warning ("catch 'testing::internal::<unnamed>::ClassUniqueToAlwaysTrue'");
  }

  gst_init (&argc, &argv);

  /* These tests write fixed file names, which unittest_datareposink also uses. */
  /* Enter after InitGoogleTest, which anchors --gtest_output to the start directory. */
  work_dir = enterPrivateWorkDir ();

  try {
    result = RUN_ALL_TESTS ();
  } catch (...) {
    g_warning ("catch `testing::internal::GoogleTestFailureException`");
  }

  leavePrivateWorkDir (&work_dir);

  return result;
}
