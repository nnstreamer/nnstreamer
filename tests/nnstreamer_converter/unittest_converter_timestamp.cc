/**
 * @file        unittest_converter_timestamp.cc
 * @date        02 Sep 2026
 * @brief       Unit test for the timestamp handling of tensor_converter
 * @see         https://github.com/nnstreamer/nnstreamer
 * @author      MyungJoo Ham <myungjoo.ham@samsung.com>
 * @bug         No known bugs
 */

#include <gtest/gtest.h>
#include <glib.h>
#include <gst/app/gstappsink.h>
#include <gst/app/gstappsrc.h>
#include <gst/check/gstharness.h>
#include <gst/check/gsttestclock.h>
#include <gst/gst.h>
#include <tensor_common.h>
#include <tensor_meta.h>
#include <unittest_util.h>

#define FRAME_SIZE (8U)
#define OCTET_CAPS "application/octet-stream"
#define OCTET_FPS_CAPS "application/octet-stream,framerate=(fraction)5/1"
#define VIDEO_FPS_CAPS \
  "video/x-raw,format=GRAY8,width=8,height=1,framerate=(fraction)10/1"
#define CONVERTER_LAUNCH "tensor_converter input-dim=8 input-type=uint8"
#define FAKESRC_LAUNCH "fakesrc num-buffers=5 sizetype=fixed sizemax=8"
#define MSEC(n) ((GstClockTime) (GST_MSECOND * (n)))
#define SEC(n) ((GstClockTime) (GST_SECOND * (n)))
#define ONE_HOUR SEC (3600)
#define TEST_TIMEOUT_MS (10000U)
#define IDENTITY_PADDING (40U)
#define RENDER_LOG_MAX (8)

/**
 * @brief Create a harness around a bare tensor_converter with the given caps.
 */
static GstHarness *
harness_new_full (const gchar *caps, gboolean set_timestamp, guint frames_per_tensor)
{
  GstHarness *h = gst_harness_new ("tensor_converter");

  if (g_str_has_prefix (caps, OCTET_CAPS))
    g_object_set (h->element, "input-dim", "8", "input-type", "uint8", NULL);
  g_object_set (h->element, "set-timestamp", set_timestamp, "frames-per-tensor",
      frames_per_tensor, NULL);
  gst_harness_set_src_caps_str (h, caps);
  return h;
}

#define harness_new(caps) harness_new_full (caps, TRUE, 1)

/**
 * @brief Set the state of the harnessed element synchronously.
 */
static void
harness_set_state (GstHarness *h, GstState state)
{
  EXPECT_EQ (gst_element_set_state (h->element, state), GST_STATE_CHANGE_SUCCESS);
  EXPECT_EQ (GST_STATE (h->element), state);
}

/**
 * @brief Push one frame through the harness and return the output buffer.
 */
static GstBuffer *
harness_push_frame (GstHarness *h, GstClockTime pts, GstClockTime duration)
{
  GstBuffer *in = gst_harness_create_buffer (h, FRAME_SIZE);

  GST_BUFFER_PTS (in) = pts;
  GST_BUFFER_DURATION (in) = duration;
  EXPECT_EQ (gst_harness_push (h, in), GST_FLOW_OK);

  return gst_harness_try_pull (h);
}

/**
 * @brief Push an untimestamped frame and return the timestamp assigned to it.
 */
static GstClockTime
harness_push_get_pts (GstHarness *h)
{
  GstBuffer *out = harness_push_frame (h, GST_CLOCK_TIME_NONE, GST_CLOCK_TIME_NONE);
  GstClockTime pts;

  if (out == NULL) {
    ADD_FAILURE () << "no output buffer";
    return GST_CLOCK_TIME_NONE;
  }

  pts = GST_BUFFER_PTS (out);
  gst_buffer_unref (out);
  return pts;
}

/**
 * @brief Positive: while PLAYING, an untimestamped frame gets the running time.
 */
TEST (tensorConverterTimestamp, playingRunningTime_p)
{
  GstHarness *h = harness_new (OCTET_CAPS);
  GstBuffer *out;

  gst_harness_set_time (h, SEC (10));
  gst_element_set_base_time (h->element, SEC (10));

  out = harness_push_frame (h, GST_CLOCK_TIME_NONE, GST_CLOCK_TIME_NONE);
  ASSERT_TRUE (out != NULL);
  EXPECT_EQ (GST_BUFFER_PTS (out), 0U);
  EXPECT_FALSE (GST_BUFFER_DURATION_IS_VALID (out));
  gst_buffer_unref (out);

  gst_harness_set_time (h, SEC (10) + MSEC (500));
  EXPECT_EQ (harness_push_get_pts (h), MSEC (500));

  gst_harness_set_time (h, SEC (10) + MSEC (700));
  EXPECT_EQ (harness_push_get_pts (h), MSEC (700));

  gst_harness_teardown (h);
}

/**
 * @brief Positive: a clock behind the base time yields a zero timestamp.
 */
TEST (tensorConverterTimestamp, playingClockBehindBaseTime_p)
{
  GstHarness *h = harness_new (OCTET_CAPS);

  gst_harness_set_time (h, SEC (10));
  gst_element_set_base_time (h->element, SEC (20));

  EXPECT_EQ (harness_push_get_pts (h), 0U);

  gst_harness_teardown (h);
}

/**
 * @brief Regression (#4898): a clock without a base time must not leak the
 * absolute clock value into the timestamp.
 */
TEST (tensorConverterTimestamp, pausedBeforeFirstPlaying_p)
{
  GstHarness *h = harness_new (OCTET_CAPS);

  harness_set_state (h, GST_STATE_PAUSED);
  ASSERT_EQ (gst_element_get_base_time (h->element), 0U);
  gst_harness_set_time (h, ONE_HOUR);

  EXPECT_EQ (harness_push_get_pts (h), 0U);
  EXPECT_EQ (harness_push_get_pts (h), 0U);

  harness_set_state (h, GST_STATE_PLAYING);
  gst_element_set_base_time (h->element, ONE_HOUR);
  EXPECT_EQ (harness_push_get_pts (h), 0U);

  gst_harness_set_time (h, ONE_HOUR + MSEC (50));
  EXPECT_EQ (harness_push_get_pts (h), MSEC (50));

  gst_harness_teardown (h);
}

/**
 * @brief Positive: frames pushed while PAUSED keep the last timestamp and the
 * running time continues after resuming.
 */
TEST (tensorConverterTimestamp, pausedAfterPlayingKeepsLast_p)
{
  GstHarness *h = harness_new (OCTET_CAPS);

  gst_element_set_base_time (h->element, SEC (10));
  gst_harness_set_time (h, SEC (10) + MSEC (500));
  EXPECT_EQ (harness_push_get_pts (h), MSEC (500));

  harness_set_state (h, GST_STATE_PAUSED);
  gst_harness_set_time (h, ONE_HOUR);
  EXPECT_EQ (harness_push_get_pts (h), MSEC (500));
  EXPECT_EQ (harness_push_get_pts (h), MSEC (500));

  harness_set_state (h, GST_STATE_PLAYING);
  gst_element_set_base_time (h->element, ONE_HOUR - MSEC (500));
  EXPECT_EQ (harness_push_get_pts (h), MSEC (500));

  gst_harness_set_time (h, ONE_HOUR + MSEC (100));
  EXPECT_EQ (harness_push_get_pts (h), MSEC (600));

  gst_harness_teardown (h);
}

/**
 * @brief Positive: without a previous timestamp, the fallback is the segment start.
 */
TEST (tensorConverterTimestamp, pausedUsesSegmentStart_p)
{
  GstHarness *h = harness_new (OCTET_CAPS);
  GstSegment segment;

  gst_segment_init (&segment, GST_FORMAT_TIME);
  segment.start = segment.time = SEC (2);
  EXPECT_TRUE (gst_harness_push_event (h, gst_event_new_segment (&segment)));

  harness_set_state (h, GST_STATE_PAUSED);
  gst_harness_set_time (h, ONE_HOUR);
  EXPECT_EQ (harness_push_get_pts (h), SEC (2));
  EXPECT_EQ (harness_push_get_pts (h), SEC (2));

  harness_set_state (h, GST_STATE_PLAYING);
  gst_element_set_base_time (h->element, ONE_HOUR);
  EXPECT_LT (harness_push_get_pts (h), SEC (1));

  gst_harness_teardown (h);
}

/**
 * @brief Positive: a frame that already carries timestamps is left untouched.
 */
TEST (tensorConverterTimestamp, validInputTimestampUntouched_p)
{
  GstHarness *h = harness_new (OCTET_CAPS);
  GstBuffer *out;

  gst_harness_set_time (h, ONE_HOUR);

  out = harness_push_frame (h, MSEC (42), MSEC (7));
  ASSERT_TRUE (out != NULL);
  EXPECT_EQ (GST_BUFFER_PTS (out), MSEC (42));
  EXPECT_EQ (GST_BUFFER_DURATION (out), MSEC (7));
  gst_buffer_unref (out);

  harness_set_state (h, GST_STATE_PAUSED);
  out = harness_push_frame (h, MSEC (43), GST_CLOCK_TIME_NONE);
  ASSERT_TRUE (out != NULL);
  EXPECT_EQ (GST_BUFFER_PTS (out), MSEC (43));
  EXPECT_FALSE (GST_BUFFER_DURATION_IS_VALID (out));
  gst_buffer_unref (out);

  EXPECT_EQ (harness_push_get_pts (h), MSEC (43));

  gst_harness_teardown (h);
}

/**
 * @brief Negative: with set-timestamp=false nothing is stamped in any state.
 */
TEST (tensorConverterTimestamp, setTimestampFalse_n)
{
  GstHarness *h = harness_new_full (OCTET_CAPS, FALSE, 1);
  GstBuffer *out;

  gst_harness_set_time (h, ONE_HOUR);
  gst_element_set_base_time (h->element, SEC (10));
  EXPECT_FALSE (GST_CLOCK_TIME_IS_VALID (harness_push_get_pts (h)));

  harness_set_state (h, GST_STATE_PAUSED);
  EXPECT_FALSE (GST_CLOCK_TIME_IS_VALID (harness_push_get_pts (h)));

  out = harness_push_frame (h, MSEC (42), GST_CLOCK_TIME_NONE);
  ASSERT_TRUE (out != NULL);
  EXPECT_EQ (GST_BUFFER_PTS (out), MSEC (42));
  gst_buffer_unref (out);

  gst_harness_teardown (h);
}

/**
 * @brief Positive: without a clock the timestamp falls back to the history.
 */
TEST (tensorConverterTimestamp, playingWithoutClock_p)
{
  GstHarness *h = harness_new (OCTET_CAPS);

  EXPECT_TRUE (gst_element_set_clock (h->element, NULL));
  gst_element_set_base_time (h->element, SEC (10));

  EXPECT_EQ (harness_push_get_pts (h), 0U);
  EXPECT_EQ (harness_push_get_pts (h), 0U);

  gst_harness_teardown (h);
}

/**
 * @brief Positive: with a framerate the clock is never consulted.
 */
TEST (tensorConverterTimestamp, framerateIgnoresClock_p)
{
  GstHarness *h = harness_new (VIDEO_FPS_CAPS);
  GstBuffer *out;

  gst_harness_set_time (h, ONE_HOUR);

  out = harness_push_frame (h, GST_CLOCK_TIME_NONE, GST_CLOCK_TIME_NONE);
  ASSERT_TRUE (out != NULL);
  EXPECT_EQ (GST_BUFFER_PTS (out), 0U);
  EXPECT_EQ (GST_BUFFER_DURATION (out), MSEC (100));
  gst_buffer_unref (out);

  EXPECT_EQ (harness_push_get_pts (h), MSEC (100));

  harness_set_state (h, GST_STATE_PAUSED);
  gst_harness_set_time (h, 2 * ONE_HOUR);
  EXPECT_EQ (harness_push_get_pts (h), MSEC (200));
  EXPECT_EQ (harness_push_get_pts (h), MSEC (300));

  gst_harness_teardown (h);
}

/**
 * @brief Positive: an octet stream with a framerate takes the framerate branch.
 */
TEST (tensorConverterTimestamp, octetFramerate_p)
{
  GstHarness *h = harness_new (OCTET_FPS_CAPS);
  GstBuffer *out;

  gst_harness_set_time (h, ONE_HOUR);

  out = harness_push_frame (h, GST_CLOCK_TIME_NONE, GST_CLOCK_TIME_NONE);
  ASSERT_TRUE (out != NULL);
  EXPECT_EQ (GST_BUFFER_PTS (out), 0U);
  EXPECT_EQ (GST_BUFFER_DURATION (out), MSEC (200));
  gst_buffer_unref (out);

  EXPECT_EQ (harness_push_get_pts (h), MSEC (200));

  gst_harness_teardown (h);
}

/**
 * @brief Positive: a flush clears the timestamp history.
 */
TEST (tensorConverterTimestamp, flushResetsHistory_p)
{
  GstHarness *h = harness_new (OCTET_CAPS);
  GstSegment segment;

  gst_element_set_base_time (h->element, SEC (10));
  gst_harness_set_time (h, SEC (10) + MSEC (500));
  EXPECT_EQ (harness_push_get_pts (h), MSEC (500));

  EXPECT_TRUE (gst_harness_push_event (h, gst_event_new_flush_start ()));
  EXPECT_TRUE (gst_harness_push_event (h, gst_event_new_flush_stop (TRUE)));
  gst_segment_init (&segment, GST_FORMAT_TIME);
  EXPECT_TRUE (gst_harness_push_event (h, gst_event_new_segment (&segment)));

  harness_set_state (h, GST_STATE_PAUSED);
  gst_harness_set_time (h, ONE_HOUR);
  EXPECT_EQ (harness_push_get_pts (h), 0U);

  gst_harness_teardown (h);
}

/**
 * @brief Positive: a BYTES segment is replaced by a TIME segment starting at 0.
 */
TEST (tensorConverterTimestamp, bytesSegmentConverted_p)
{
  GstHarness *h = harness_new (OCTET_CAPS);
  GstSegment segment;
  GstEvent *event;
  const GstSegment *out_segment = NULL;
  guint num_segments = 0;

  gst_segment_init (&segment, GST_FORMAT_BYTES);
  EXPECT_TRUE (gst_harness_push_event (h, gst_event_new_segment (&segment)));

  harness_set_state (h, GST_STATE_PAUSED);
  gst_harness_set_time (h, ONE_HOUR);
  EXPECT_EQ (harness_push_get_pts (h), 0U);

  while ((event = gst_harness_try_pull_event (h)) != NULL) {
    if (GST_EVENT_TYPE (event) == GST_EVENT_SEGMENT) {
      gst_event_parse_segment (event, &out_segment);
      EXPECT_EQ (out_segment->format, GST_FORMAT_TIME);
      num_segments++;
    }
    gst_event_unref (event);
  }
  EXPECT_EQ (num_segments, 2U);

  harness_set_state (h, GST_STATE_PLAYING);
  gst_element_set_base_time (h->element, ONE_HOUR);
  gst_harness_set_time (h, ONE_HOUR + MSEC (10));
  EXPECT_EQ (harness_push_get_pts (h), MSEC (10));

  gst_harness_teardown (h);
}

/**
 * @brief Positive: aggregated frames carry the timestamp of their first frame.
 */
TEST (tensorConverterTimestamp, framesPerTensorAggregation_p)
{
  GstHarness *h = harness_new_full (OCTET_CAPS, TRUE, 2);
  GstBuffer *out;

  gst_element_set_base_time (h->element, SEC (10));

  gst_harness_set_time (h, SEC (10) + MSEC (100));
  out = harness_push_frame (h, GST_CLOCK_TIME_NONE, GST_CLOCK_TIME_NONE);
  EXPECT_TRUE (out == NULL);

  gst_harness_set_time (h, SEC (10) + MSEC (200));
  out = harness_push_frame (h, GST_CLOCK_TIME_NONE, GST_CLOCK_TIME_NONE);
  ASSERT_TRUE (out != NULL);
  EXPECT_EQ (gst_buffer_get_size (out), 2 * FRAME_SIZE);
  EXPECT_EQ (GST_BUFFER_PTS (out), MSEC (100));
  gst_buffer_unref (out);

  gst_harness_teardown (h);
}

/**
 * @brief Positive: going through READY clears the timestamp history.
 */
TEST (tensorConverterTimestamp, readyResetsHistory_p)
{
  GstHarness *h = harness_new (OCTET_CAPS);

  gst_element_set_base_time (h->element, SEC (10));
  gst_harness_set_time (h, SEC (10) + MSEC (500));
  EXPECT_EQ (harness_push_get_pts (h), MSEC (500));

  harness_set_state (h, GST_STATE_READY);
  harness_set_state (h, GST_STATE_PAUSED);
  EXPECT_TRUE (gst_harness_push_event (h, gst_event_new_stream_start ("ready")));
  gst_harness_set_src_caps_str (h, OCTET_CAPS);

  gst_harness_set_time (h, ONE_HOUR);
  EXPECT_EQ (harness_push_get_pts (h), 0U);

  gst_harness_teardown (h);
}

/**
 * @brief Wait until the pipeline reaches the given state.
 */
static gboolean
wait_for_state (GstElement *pipeline, GstState state)
{
  GstState current = GST_STATE_VOID_PENDING;
  GstStateChangeReturn ret;

  ret = gst_element_get_state (pipeline, &current, NULL, MSEC (TEST_TIMEOUT_MS));
  return (ret == GST_STATE_CHANGE_SUCCESS && current == state);
}

/**
 * @brief Push a frame with the given timestamp into the appsrc of a pipeline.
 */
static void
pipeline_push_frame (GstElement *appsrc, GstClockTime pts)
{
  GstBuffer *buffer = gst_buffer_new_allocate (NULL, FRAME_SIZE, NULL);

  GST_BUFFER_PTS (buffer) = pts;

  EXPECT_EQ (gst_app_src_push_buffer (GST_APP_SRC (appsrc), buffer), GST_FLOW_OK);
}

/**
 * @brief Pull a sample from the appsink and return its timestamp.
 */
static GstClockTime
pipeline_pull_pts (GstElement *appsink, gboolean preroll)
{
  GstSample *sample;
  GstClockTime pts;

  if (preroll)
    sample = gst_app_sink_try_pull_preroll (GST_APP_SINK (appsink), MSEC (TEST_TIMEOUT_MS));
  else
    sample = gst_app_sink_try_pull_sample (GST_APP_SINK (appsink), MSEC (TEST_TIMEOUT_MS));

  if (sample == NULL) {
    ADD_FAILURE () << "no sample";
    return GST_CLOCK_TIME_NONE;
  }

  pts = GST_BUFFER_PTS (gst_sample_get_buffer (sample));
  gst_sample_unref (sample);
  return pts;
}

/**
 * @brief Build the appsrc-to-appsink pipeline used by the pipeline tests.
 */
static GstElement *
pipeline_new (GstElement **appsrc, GstElement **appsink, GstElement **converter)
{
  GstElement *pipeline
      = gst_parse_launch ("appsrc name=src format=bytes ! " OCTET_CAPS " ! " CONVERTER_LAUNCH
                          " name=conv ! queue ! appsink name=sink sync=false",
          NULL);

  if (pipeline == NULL)
    return NULL;

  *appsrc = gst_bin_get_by_name (GST_BIN (pipeline), "src");
  *appsink = gst_bin_get_by_name (GST_BIN (pipeline), "sink");
  *converter = gst_bin_get_by_name (GST_BIN (pipeline), "conv");
  return pipeline;
}

/**
 * @brief Positive: in a pipeline driven by a test clock, timestamps are exact
 * running times and do not advance while PAUSED.
 */
TEST (tensorConverterTimestampPipeline, testClockRunningTime_p)
{
  GstElement *pipeline, *appsrc, *appsink, *converter;
  GstClock *clock = gst_test_clock_new_with_start_time (ONE_HOUR);

  pipeline = pipeline_new (&appsrc, &appsink, &converter);
  ASSERT_TRUE (pipeline != NULL);
  gst_pipeline_use_clock (GST_PIPELINE (pipeline), clock);

  EXPECT_EQ (gst_element_set_state (pipeline, GST_STATE_PLAYING), GST_STATE_CHANGE_ASYNC);
  pipeline_push_frame (appsrc, GST_CLOCK_TIME_NONE);
  ASSERT_TRUE (wait_for_state (pipeline, GST_STATE_PLAYING));
  EXPECT_EQ (pipeline_pull_pts (appsink, FALSE), 0U);
  EXPECT_EQ (gst_element_get_base_time (converter), ONE_HOUR);

  gst_test_clock_advance_time (GST_TEST_CLOCK (clock), MSEC (300));
  pipeline_push_frame (appsrc, GST_CLOCK_TIME_NONE);
  EXPECT_EQ (pipeline_pull_pts (appsink, FALSE), MSEC (300));

  gst_element_set_state (pipeline, GST_STATE_PAUSED);
  gst_test_clock_advance_time (GST_TEST_CLOCK (clock), SEC (5));
  pipeline_push_frame (appsrc, GST_CLOCK_TIME_NONE);
  EXPECT_EQ (pipeline_pull_pts (appsink, TRUE), MSEC (300));
  ASSERT_TRUE (wait_for_state (pipeline, GST_STATE_PAUSED));

  gst_element_set_state (pipeline, GST_STATE_PLAYING);
  ASSERT_TRUE (wait_for_state (pipeline, GST_STATE_PLAYING));
  EXPECT_EQ (pipeline_pull_pts (appsink, FALSE), MSEC (300));

  gst_test_clock_advance_time (GST_TEST_CLOCK (clock), MSEC (100));
  pipeline_push_frame (appsrc, GST_CLOCK_TIME_NONE);
  EXPECT_EQ (pipeline_pull_pts (appsink, FALSE), MSEC (400));

  EXPECT_EQ (gst_element_set_state (pipeline, GST_STATE_NULL), GST_STATE_CHANGE_SUCCESS);
  gst_object_unref (appsrc);
  gst_object_unref (appsink);
  gst_object_unref (converter);
  gst_object_unref (pipeline);
  gst_object_unref (clock);
}

/**
 * @brief Timestamp recorder attached to the converter source pad.
 */
typedef struct {
  gint count;
  GstClockTime pts;
} probe_data_s;

/**
 * @brief Record the timestamp of every buffer leaving the converter.
 */
static GstPadProbeReturn
probe_record_pts (GstPad *pad, GstPadProbeInfo *info, gpointer user_data)
{
  probe_data_s *data = (probe_data_s *) user_data;

  data->pts = GST_BUFFER_PTS (GST_PAD_PROBE_INFO_BUFFER (info));
  g_atomic_int_inc (&data->count);
  return GST_PAD_PROBE_OK;
}

/**
 * @brief Wait until the probe has seen the expected number of buffers.
 */
static gboolean
wait_for_probe (probe_data_s *data, gint expected)
{
  guint waited = 0;

  while (g_atomic_int_get (&data->count) < expected && waited < TEST_TIMEOUT_MS) {
    g_usleep (10000);
    waited += 10;
  }
  return g_atomic_int_get (&data->count) >= expected;
}

/**
 * @brief Regression (#4898): emulate the state-change window in a real
 * pipeline. The converter already holds a clock but no base time yet.
 */
TEST (tensorConverterTimestampPipeline, clockWithoutBaseTime_p)
{
  GstElement *pipeline, *appsrc, *appsink, *converter;
  GstClock *clock = gst_system_clock_obtain ();
  GstPad *srcpad;
  probe_data_s data = { 0, GST_CLOCK_TIME_NONE };

  pipeline = pipeline_new (&appsrc, &appsink, &converter);
  ASSERT_TRUE (pipeline != NULL);

  srcpad = gst_element_get_static_pad (converter, "src");
  ASSERT_TRUE (srcpad != NULL);
  gst_pad_add_probe (srcpad, GST_PAD_PROBE_TYPE_BUFFER, probe_record_pts, &data, NULL);

  EXPECT_EQ (gst_element_set_state (pipeline, GST_STATE_PAUSED), GST_STATE_CHANGE_ASYNC);
  pipeline_push_frame (appsrc, GST_CLOCK_TIME_NONE);
  ASSERT_TRUE (wait_for_state (pipeline, GST_STATE_PAUSED));
  EXPECT_EQ (pipeline_pull_pts (appsink, TRUE), 0U);
  ASSERT_TRUE (wait_for_probe (&data, 1));

  ASSERT_EQ (gst_element_get_base_time (converter), 0U);
  EXPECT_TRUE (gst_element_set_clock (converter, clock));
  EXPECT_GT (gst_clock_get_time (clock), SEC (1));

  pipeline_push_frame (appsrc, GST_CLOCK_TIME_NONE);
  ASSERT_TRUE (wait_for_probe (&data, 2));
  EXPECT_EQ (data.pts, 0U);

  EXPECT_EQ (gst_element_set_state (pipeline, GST_STATE_NULL), GST_STATE_CHANGE_SUCCESS);
  gst_object_unref (srcpad);
  gst_object_unref (appsrc);
  gst_object_unref (appsink);
  gst_object_unref (converter);
  gst_object_unref (pipeline);
  gst_object_unref (clock);
}

/**
 * @brief Timestamps of the buffers a fakesink rendered, in rendering order.
 */
typedef struct {
  gint count;
  GstClockTime pts[RENDER_LOG_MAX];
} render_log_s;

/**
 * @brief Record the timestamp of every buffer the fakesink renders.
 */
static void
sink_record_pts (GstElement *sink, GstBuffer *buffer, GstPad *pad, gpointer user_data)
{
  render_log_s *log = (render_log_s *) user_data;
  gint n = g_atomic_int_get (&log->count);

  if (n < RENDER_LOG_MAX)
    log->pts[n] = GST_BUFFER_PTS (buffer);
  g_atomic_int_inc (&log->count);
}

/**
 * @brief Build appsrc ! tensor_converter ! queue ! fakesink sync=true on a
 * test clock, recording what the sink renders.
 */
static GstElement *
sync_pipeline_new (GstClock *clock, render_log_s *log, GstElement **appsrc)
{
  GstElement *pipeline = gst_parse_launch (
      "appsrc name=src format=bytes ! " OCTET_CAPS " ! " CONVERTER_LAUNCH
      " name=conv ! queue ! fakesink name=sink sync=true signal-handoffs=true",
      NULL);
  GstElement *sink;

  if (pipeline == NULL)
    return NULL;

  gst_pipeline_use_clock (GST_PIPELINE (pipeline), clock);
  sink = gst_bin_get_by_name (GST_BIN (pipeline), "sink");
  g_signal_connect (sink, "handoff", G_CALLBACK (sink_record_pts), log);
  gst_object_unref (sink);
  *appsrc = gst_bin_get_by_name (GST_BIN (pipeline), "src");
  return pipeline;
}

/**
 * @brief Release the clock waits of the synchronizing sink until @a rendered
 * buffers are rendered or, with a negative @a rendered, until EOS. The test
 * clock never moves by itself, so a wait for a time ahead of the clock is
 * where the stream would stall: it is left pending and reported in @a ahead.
 * @return TRUE when the goal is reached.
 */
static gboolean
release_sink_waits (GstElement *pipeline, GstClock *clock, render_log_s *log,
    gint rendered, GstClockTime *ahead)
{
  GstBus *bus = gst_element_get_bus (pipeline);
  gint64 deadline = g_get_monotonic_time () + TEST_TIMEOUT_MS * G_TIME_SPAN_MILLISECOND;
  gboolean done = FALSE;
  GstClockID id;

  *ahead = 0;
  while (g_get_monotonic_time () < deadline) {
    GstMessage *message;

    if (rendered >= 0 && g_atomic_int_get (&log->count) >= rendered) {
      done = TRUE;
      break;
    }

    if (gst_test_clock_peek_next_pending_id (GST_TEST_CLOCK (clock), &id)) {
      GstClockTime target = gst_clock_id_get_time (id);
      GstClockTime now = gst_clock_get_time (clock);

      gst_clock_id_unref (id);
      if (target > now) {
        *ahead = target - now;
        break;
      }
      id = gst_test_clock_process_next_clock_id (GST_TEST_CLOCK (clock));
      if (id)
        gst_clock_id_unref (id);
      continue;
    }

    message = gst_bus_timed_pop_filtered (
        bus, MSEC (10), (GstMessageType) (GST_MESSAGE_EOS | GST_MESSAGE_ERROR));
    if (message != NULL) {
      done = (rendered < 0 && GST_MESSAGE_TYPE (message) == GST_MESSAGE_EOS);
      if (GST_MESSAGE_TYPE (message) == GST_MESSAGE_ERROR) {
        GError *error = NULL;

        gst_message_parse_error (message, &error, NULL);
        ADD_FAILURE () << GST_MESSAGE_SRC_NAME (message) << ": " << error->message;
        g_clear_error (&error);
      }
      gst_message_unref (message);
      break;
    }
  }

  gst_object_unref (bus);
  return done;
}

/**
 * @brief Play two frames, pause, let 5 s pass on the clock and queue three
 * frames stamped @a paused_pts behind the prerolled sink, then resume. All
 * three frames leave the converter before the resume.
 * @return FALSE at the first step that fails, so the caller can skip ahead to
 * its cleanup.
 */
static gboolean
pause_with_queued_frames (GstElement *pipeline, GstElement *appsrc,
    GstClock *clock, render_log_s *log, GstClockTime paused_pts)
{
  GstElement *converter = gst_bin_get_by_name (GST_BIN (pipeline), "conv");
  GstPad *srcpad = gst_element_get_static_pad (converter, "src");
  probe_data_s *converted = g_new0 (probe_data_s, 1);
  GstClockTime ahead = 0;
  gboolean ok;
  gulong probe_id;
  guint i;

  converted->pts = GST_CLOCK_TIME_NONE;
  probe_id = gst_pad_add_probe (
      srcpad, GST_PAD_PROBE_TYPE_BUFFER, probe_record_pts, converted, g_free);

  EXPECT_EQ (gst_element_set_state (pipeline, GST_STATE_PLAYING), GST_STATE_CHANGE_ASYNC);
  pipeline_push_frame (appsrc, GST_CLOCK_TIME_NONE);
  ok = wait_for_state (pipeline, GST_STATE_PLAYING)
       && release_sink_waits (pipeline, clock, log, 1, &ahead);
  EXPECT_TRUE (ok) << "first frame";
  EXPECT_EQ (ahead, 0U);

  if (ok) {
    gst_test_clock_advance_time (GST_TEST_CLOCK (clock), MSEC (300));
    pipeline_push_frame (appsrc, GST_CLOCK_TIME_NONE);
    ok = release_sink_waits (pipeline, clock, log, 2, &ahead);
    EXPECT_TRUE (ok) << "second frame";
    EXPECT_EQ (ahead, 0U);
  }

  if (ok) {
    EXPECT_EQ (gst_element_set_state (pipeline, GST_STATE_PAUSED), GST_STATE_CHANGE_ASYNC);
    gst_test_clock_advance_time (GST_TEST_CLOCK (clock), SEC (5));
    for (i = 0; i < 3; i++)
      pipeline_push_frame (appsrc, paused_pts);
    ok = wait_for_state (pipeline, GST_STATE_PAUSED) && wait_for_probe (converted, 5);
    EXPECT_TRUE (ok) << "paused frames";
    EXPECT_EQ (g_atomic_int_get (&log->count), 2);
  }

  if (ok) {
    EXPECT_EQ (gst_element_set_state (pipeline, GST_STATE_PLAYING), GST_STATE_CHANGE_SUCCESS);
    ok = wait_for_state (pipeline, GST_STATE_PLAYING);
    EXPECT_TRUE (ok) << "resume";
  }

  gst_pad_remove_probe (srcpad, probe_id);
  gst_object_unref (srcpad);
  gst_object_unref (converter);
  return ok;
}

/**
 * @brief Positive: frames converted while PAUSED and queued before a
 * synchronizing sink are rendered on resume without waiting for the paused
 * duration, the stream reaches EOS and the timestamps never decrease.
 */
TEST (tensorConverterTimestampPipeline, syncSinkPauseResume_p)
{
  GstClock *clock = gst_test_clock_new_with_start_time (ONE_HOUR);
  render_log_s log = { 0, { 0 } };
  const GstClockTime expected[]
      = { 0, MSEC (300), MSEC (300), MSEC (300), MSEC (300), MSEC (400) };
  GstElement *pipeline, *appsrc;
  GstClockTime ahead;
  guint i;

  pipeline = sync_pipeline_new (clock, &log, &appsrc);
  ASSERT_TRUE (pipeline != NULL);

  if (pause_with_queued_frames (pipeline, appsrc, clock, &log, GST_CLOCK_TIME_NONE)) {
    EXPECT_TRUE (release_sink_waits (pipeline, clock, &log, 5, &ahead));
    EXPECT_EQ (ahead, 0U);

    gst_test_clock_advance_time (GST_TEST_CLOCK (clock), MSEC (100));
    pipeline_push_frame (appsrc, GST_CLOCK_TIME_NONE);
    EXPECT_EQ (gst_app_src_end_of_stream (GST_APP_SRC (appsrc)), GST_FLOW_OK);
    EXPECT_TRUE (release_sink_waits (pipeline, clock, &log, -1, &ahead));
    EXPECT_EQ (ahead, 0U);

    EXPECT_EQ (g_atomic_int_get (&log.count), (gint) G_N_ELEMENTS (expected));
    for (i = 0; i < G_N_ELEMENTS (expected); i++)
      EXPECT_EQ (log.pts[i], expected[i]) << "frame " << i;
  }

  EXPECT_EQ (gst_element_set_state (pipeline, GST_STATE_NULL), GST_STATE_CHANGE_SUCCESS);
  gst_object_unref (appsrc);
  gst_object_unref (pipeline);
  gst_object_unref (clock);
}

/**
 * @brief Negative: frames that carry the clock reading taken while PAUSED,
 * the pre-#4898 stamping, are ahead of the running time on resume. The
 * converter keeps valid timestamps, so the sink holds the first of them for
 * the paused 5 s, and the stream moves on only when the clock gets there.
 * This proves that release_sink_waits() reports such a stall, so the
 * ahead == 0 checks of syncSinkPauseResume_p are not vacuous.
 */
TEST (tensorConverterTimestampPipeline, syncSinkPausedClockStamp_n)
{
  GstClock *clock = gst_test_clock_new_with_start_time (ONE_HOUR);
  render_log_s log = { 0, { 0 } };
  GstElement *pipeline, *appsrc;
  GstClockTime ahead;
  gint i;

  pipeline = sync_pipeline_new (clock, &log, &appsrc);
  ASSERT_TRUE (pipeline != NULL);

  if (pause_with_queued_frames (pipeline, appsrc, clock, &log, SEC (5) + MSEC (300))) {
    EXPECT_FALSE (release_sink_waits (pipeline, clock, &log, 5, &ahead));
    EXPECT_EQ (ahead, SEC (5));
    EXPECT_EQ (g_atomic_int_get (&log.count), 2);

    gst_test_clock_advance_time (GST_TEST_CLOCK (clock), SEC (5));
    EXPECT_EQ (gst_app_src_end_of_stream (GST_APP_SRC (appsrc)), GST_FLOW_OK);
    EXPECT_TRUE (release_sink_waits (pipeline, clock, &log, -1, &ahead));
    EXPECT_EQ (ahead, 0U);

    EXPECT_EQ (g_atomic_int_get (&log.count), 5);
    for (i = 2; i < 5; i++)
      EXPECT_EQ (log.pts[i], SEC (5) + MSEC (300)) << "frame " << i;
  }

  EXPECT_EQ (gst_element_set_state (pipeline, GST_STATE_NULL), GST_STATE_CHANGE_SUCCESS);
  gst_object_unref (appsrc);
  gst_object_unref (pipeline);
  gst_object_unref (clock);
}

/**
 * @brief Run a gst-launch style pipeline to EOS and return the final message type.
 */
static GstMessageType
run_pipeline_to_end (const gchar *description)
{
  GstElement *pipeline = gst_parse_launch (description, NULL);
  GstBus *bus;
  GstMessage *message;
  GstMessageType type = GST_MESSAGE_UNKNOWN;

  if (pipeline == NULL)
    return GST_MESSAGE_UNKNOWN;

  bus = gst_element_get_bus (pipeline);
  gst_element_set_state (pipeline, GST_STATE_PLAYING);
  message = gst_bus_timed_pop_filtered (bus, MSEC (TEST_TIMEOUT_MS),
      (GstMessageType) (GST_MESSAGE_EOS | GST_MESSAGE_ERROR));
  if (message != NULL) {
    type = GST_MESSAGE_TYPE (message);
    gst_message_unref (message);
  }

  gst_element_set_state (pipeline, GST_STATE_NULL);
  gst_object_unref (bus);
  gst_object_unref (pipeline);
  return type;
}

/**
 * @brief Build a converter pipeline padded with identity elements before a
 * synchronizing sink, widening the state-change window of #4898.
 */
static gchar *
padded_sync_pipeline (const gchar *source, const gchar *converter, const gchar *sink)
{
  GString *desc = g_string_new (source);
  guint i;

  g_string_append_printf (desc, " ! %s ! ", converter);
  for (i = 0; i < IDENTITY_PADDING; i++)
    g_string_append (desc, "identity ! ");
  g_string_append (desc, sink);

  return g_string_free (desc, FALSE);
}

/**
 * @brief Positive: untimestamped octet frames reach a synchronizing sink.
 */
TEST (tensorConverterTimestampPipeline, syncSinkCompletes_p)
{
  gchar *desc = padded_sync_pipeline (
      FAKESRC_LAUNCH " ! " OCTET_CAPS, CONVERTER_LAUNCH, "fakesink sync=true");
  guint i;

  for (i = 0; i < 3; i++)
    EXPECT_EQ (run_pipeline_to_end (desc), GST_MESSAGE_EOS);

  g_free (desc);
}

/**
 * @brief Positive: the same holds with a queue thread before the sink.
 */
TEST (tensorConverterTimestampPipeline, syncSinkWithQueueCompletes_p)
{
  gchar *desc = padded_sync_pipeline (FAKESRC_LAUNCH " ! " OCTET_CAPS,
      CONVERTER_LAUNCH, "queue ! fakesink sync=true");

  EXPECT_EQ (run_pipeline_to_end (desc), GST_MESSAGE_EOS);

  g_free (desc);
}

/**
 * @brief Positive: with set-timestamp=false the sink does not wait either.
 */
TEST (tensorConverterTimestampPipeline, syncSinkNoTimestampCompletes_p)
{
  gchar *desc = padded_sync_pipeline (FAKESRC_LAUNCH " ! " OCTET_CAPS,
      CONVERTER_LAUNCH " set-timestamp=false", "fakesink sync=true");

  EXPECT_EQ (run_pipeline_to_end (desc), GST_MESSAGE_EOS);

  g_free (desc);
}

/**
 * @brief Positive: a live video source without a framerate still completes.
 * The source stamps its frames and streams only after its own transition,
 * so this is a smoke test of the live path rather than a window regression.
 */
TEST (tensorConverterTimestampPipeline, liveVideoNoFramerateCompletes_p)
{
  gchar *desc = padded_sync_pipeline ("videotestsrc is-live=true num-buffers=5 ! "
                                      "video/x-raw,format=GRAY8,width=16,height=16,framerate=0/1",
      "tensor_converter", "fakesink sync=true");

  EXPECT_EQ (run_pipeline_to_end (desc), GST_MESSAGE_EOS);

  g_free (desc);
}

/**
 * @brief Positive: tensor_mux keeps synchronizing two untimestamped branches.
 */
TEST (tensorConverterTimestampPipeline, muxSyncSinkCompletes_p)
{
  gchar *desc = g_strdup_printf ("%s ! %s ! %s ! mux.sink_0 %s ! %s ! %s ! mux.sink_1 "
                                 "tensor_mux name=mux ! fakesink sync=true",
      FAKESRC_LAUNCH, OCTET_CAPS, CONVERTER_LAUNCH, FAKESRC_LAUNCH, OCTET_CAPS,
      CONVERTER_LAUNCH);

  EXPECT_EQ (run_pipeline_to_end (desc), GST_MESSAGE_EOS);

  g_free (desc);
}

/**
 * @brief Positive: tensor_aggregator consumes converter-stamped frames.
 */
TEST (tensorConverterTimestampPipeline, aggregatorSyncSinkCompletes_p)
{
  gchar *desc = padded_sync_pipeline (FAKESRC_LAUNCH " ! " OCTET_CAPS, CONVERTER_LAUNCH,
      "tensor_aggregator frames-in=1 frames-out=5 frames-flush=5 ! fakesink sync=true");

  EXPECT_EQ (run_pipeline_to_end (desc), GST_MESSAGE_EOS);

  g_free (desc);
}

/**
 * @brief Push a one-byte tensor with an explicit timestamp into an appsrc.
 */
static void
pipeline_push_tensor (GstElement *appsrc, guint8 value, GstClockTime pts)
{
  GstBuffer *buffer = gst_buffer_new_allocate (NULL, 1, NULL);

  gst_buffer_fill (buffer, 0, &value, 1);
  GST_BUFFER_PTS (buffer) = pts;
  EXPECT_EQ (gst_app_src_push_buffer (GST_APP_SRC (appsrc), buffer), GST_FLOW_OK);
}

/**
 * @brief Feed a basepad-synchronized muxer two equal timestamps on its base
 * pad, the pattern the converter emits while PAUSED, and check that the far
 * frame on the other pad is held back every time.
 */
static void
run_basepad_duplicate_timestamps (const gchar *muxer, guint mem_index, guint byte_index)
{
  const gchar *caps = "other/tensor,dimension=(string)1:1:1:1,type=(string)uint8,"
                      "framerate=(fraction)0/1";
  gchar *desc = g_strdup_printf ("appsrc name=src0 format=time ! %s ! mux.sink_0 "
                                 "appsrc name=src1 format=time ! %s ! mux.sink_1 "
                                 "%s name=mux sync-mode=basepad sync-option=0:50000000 ! "
                                 "appsink name=sink sync=false",
      caps, caps, muxer);
  GstElement *pipeline = gst_parse_launch (desc, NULL);
  GstElement *src0, *src1, *sink;
  GstSample *sample;
  guint received = 0;

  g_free (desc);
  ASSERT_TRUE (pipeline != NULL);
  src0 = gst_bin_get_by_name (GST_BIN (pipeline), "src0");
  src1 = gst_bin_get_by_name (GST_BIN (pipeline), "src1");
  sink = gst_bin_get_by_name (GST_BIN (pipeline), "sink");
  gst_element_set_state (pipeline, GST_STATE_PLAYING);

  pipeline_push_tensor (src0, 0, 0);
  pipeline_push_tensor (src0, 1, 0);
  pipeline_push_tensor (src0, 2, MSEC (10));
  EXPECT_EQ (gst_app_src_end_of_stream (GST_APP_SRC (src0)), GST_FLOW_OK);
  pipeline_push_tensor (src1, 100, 0);
  pipeline_push_tensor (src1, 101, SEC (1));
  EXPECT_EQ (gst_app_src_end_of_stream (GST_APP_SRC (src1)), GST_FLOW_OK);

  while ((sample = gst_app_sink_try_pull_sample (GST_APP_SINK (sink), MSEC (TEST_TIMEOUT_MS)))
         != NULL) {
    GstBuffer *buffer = gst_sample_get_buffer (sample);
    GstMapInfo map;

    EXPECT_GT (gst_buffer_n_memory (buffer), mem_index);
    if (gst_buffer_map (buffer, &map, GST_MAP_READ)) {
      EXPECT_GT (map.size, byte_index);
      EXPECT_EQ (map.data[byte_index], 100U);
      gst_buffer_unmap (buffer, &map);
    } else {
      ADD_FAILURE () << "cannot map the muxed buffer";
    }
    gst_sample_unref (sample);
    received++;
  }
  EXPECT_EQ (received, 3U);
  EXPECT_TRUE (gst_app_sink_is_eos (GST_APP_SINK (sink)));

  gst_element_set_state (pipeline, GST_STATE_NULL);
  gst_object_unref (src0);
  gst_object_unref (src1);
  gst_object_unref (sink);
  gst_object_unref (pipeline);
}

/**
 * @brief Positive: tensor_mux basepad sync keeps its tolerance across equal
 * base-pad timestamps.
 */
TEST (tensorConverterTimestampPipeline, muxBasepadDuplicateTimestamps_p)
{
  run_basepad_duplicate_timestamps ("tensor_mux", 1, 1);
}

/**
 * @brief Positive: tensor_merge basepad sync keeps its tolerance across equal
 * base-pad timestamps.
 */
TEST (tensorConverterTimestampPipeline, mergeBasepadDuplicateTimestamps_p)
{
  run_basepad_duplicate_timestamps ("tensor_merge mode=linear option=0", 0, 1);
}

/**
 * @brief Negative: an octet stream without dimensions fails to negotiate.
 */
TEST (tensorConverterTimestampPipeline, octetWithoutDimension_n)
{
  EXPECT_EQ (run_pipeline_to_end ("fakesrc num-buffers=1 sizetype=fixed sizemax=10 ! " OCTET_CAPS
                                  " ! tensor_converter ! fakesink sync=true"),
      GST_MESSAGE_ERROR);
}

/**
 * @brief A fractional video rate times the frame size can exceed G_MAXINT.
 */
TEST (tensorConverterTimestamp, aggregateFractionalVideoRate)
{
  GstHarness *h = harness_new_full (
      "video/x-raw,format=RGB,width=1920,height=1080,framerate=60000/1001", TRUE, 2);
  const GstClockTime duration = gst_util_uint64_scale (GST_SECOND, 1001, 60000);

  for (guint i = 0; i < 2; i++) {
    GstBuffer *in = gst_harness_create_buffer (h, 1920 * 1080 * 3);
    GST_BUFFER_PTS (in) = GST_BUFFER_DTS (in) = i * duration;
    GST_BUFFER_DURATION (in) = duration;
    ASSERT_EQ (gst_harness_push (h, in), GST_FLOW_OK);
  }

  GstBuffer *out = gst_harness_try_pull (h);
  ASSERT_NE (out, nullptr);
  EXPECT_EQ (GST_BUFFER_PTS (out), 0U);
  EXPECT_EQ (GST_BUFFER_DTS (out), 0U);
  EXPECT_EQ (GST_BUFFER_DURATION (out), 2 * duration);
  gst_buffer_unref (out);
  gst_harness_teardown (h);
}

#ifndef NO_AUDIO
/**
 * @brief Push consecutive mono samples with one millisecond per frame.
 */
static void
push_audio (GstHarness *h, guint first, guint count, gint64 client = 0)
{
  GstBuffer *buf = gst_harness_create_buffer (h, count);
  for (guint i = 0; i < count; i++) {
    guint8 value = first + i;
    gst_buffer_fill (buf, i, &value, 1);
  }
  GST_BUFFER_PTS (buf) = MSEC (first + 10);
  GST_BUFFER_DTS (buf) = MSEC (first);
  GST_BUFFER_DURATION (buf) = MSEC (count);
  if (client)
    gst_buffer_add_meta_query (buf)->client_id = client;
  EXPECT_EQ (gst_harness_push (h, buf), GST_FLOW_OK);
}

/**
 * @brief Check both samples and the time of the first one.
 */
static void
check_audio_pair (GstHarness *h, guint first)
{
  GstBuffer *buf = gst_harness_try_pull (h);
  guint8 data[2] = {};

  ASSERT_NE (buf, nullptr);
  EXPECT_EQ (gst_buffer_get_size (buf), sizeof (data));
  EXPECT_EQ (gst_buffer_extract (buf, 0, data, sizeof (data)), sizeof (data));
  EXPECT_EQ (data[0], first);
  EXPECT_EQ (data[1], first + 1);
  EXPECT_EQ (GST_BUFFER_PTS (buf), MSEC (first + 10));
  EXPECT_EQ (GST_BUFFER_DTS (buf), MSEC (first));
  EXPECT_EQ (GST_BUFFER_DURATION (buf), MSEC (2));
  gst_buffer_unref (buf);
}

/**
 * @brief A full input must not bypass a frame waiting in the adapter.
 */
TEST (tensorConverterTimestamp, noAudioReordering_n)
{
  GstHarness *h = harness_new_full (
      "audio/x-raw,format=U8,rate=1000,channels=1,layout=interleaved", TRUE, 2);

  push_audio (h, 1, 1);
  EXPECT_EQ (gst_harness_buffers_in_queue (h), 0U);
  push_audio (h, 2, 2);
  check_audio_pair (h, 1);
  push_audio (h, 4, 1);
  check_audio_pair (h, 3);
  EXPECT_EQ (gst_harness_buffers_in_queue (h), 0U);
  gst_harness_teardown (h);
}

/**
 * @brief Only the client with pending samples needs to join its next input.
 */
TEST (tensorConverterTimestamp, noAudioCrossClientReordering_n)
{
  GstHarness *h = harness_new_full (
      "audio/x-raw,format=U8,rate=1000,channels=1,layout=interleaved", TRUE, 2);

  push_audio (h, 1, 3, 7);
  check_audio_pair (h, 1);
  push_audio (h, 11, 2, 8);
  check_audio_pair (h, 11);
  push_audio (h, 4, 2, 7);
  check_audio_pair (h, 3);
  push_audio (h, 6, 1, 7);
  check_audio_pair (h, 5);
  EXPECT_EQ (gst_harness_buffers_in_queue (h), 0U);
  gst_harness_teardown (h);
}

/**
 * @brief A new client with a complete pair must not evict a partial pair.
 */
TEST (tensorConverterTimestamp, noAudioEviction_n)
{
  GstHarness *h = harness_new_full (
      "audio/x-raw,format=U8,rate=1000,channels=1,layout=interleaved", TRUE, 2);

  /* The table reserves one slot for the default client. */
  for (guint i = 1; i < NNS_TENSOR_AGGREGATION_MAX; i++)
    push_audio (h, 1, 1, i);
  push_audio (h, 11, 2, NNS_TENSOR_AGGREGATION_MAX);
  check_audio_pair (h, 11);
  push_audio (h, 2, 1, 1);
  check_audio_pair (h, 1);
  EXPECT_EQ (gst_harness_buffers_in_queue (h), 0U);
  gst_harness_teardown (h);
}
#endif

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
