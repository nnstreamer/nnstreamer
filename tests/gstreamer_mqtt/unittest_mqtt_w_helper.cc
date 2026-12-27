/* SPDX-License-Identifier: LGPL-2.1-only */
/**
 * @file        unittest_mqtt_w_helper.cc
 * @date        28 May 2021
 * @brief       Unit test for GStreamer MQTT elements using GstMqttTestHelper
 * @see         https://github.com/nnstreamer/nnstreamer
 * @author      Wook Song <wook16.song@samsung.com>
 * @bug         No known bugs
 */

#include <gtest/gtest.h>
#include <glib.h>
#include <glib/gstdio.h>
#include <gst/base/gstbasesrc.h>
#include <gst/check/gstharness.h>
#include <gst/gst.h>

#include <MQTTAsync.h>
#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#include <unittest_util.h>

#include <atomic>
#include <future>
#include <string>
#include <thread>

#include "GstMqttTestHelper.hh"
#include "mqttcommon.h"
#include "mqttsink.h"
#include "mqttsrc.h"
#include "ntputil.h"

std::unique_ptr<GstMqttTestHelper> GstMqttTestHelper::mInstance;
std::once_flag GstMqttTestHelper::mOnceFlag;

/** TLS settings copied synchronously when the mocked client connects. */
static bool last_connect_tls;
static int last_connect_verify;
static int last_connect_auth;
static std::string last_connect_ca;
static std::string last_connect_cert;
static std::string last_connect_key;
static std::string last_connect_key_password;

/** @brief Record options while they are valid, without borrowing their storage. */
static void
_record_tls_options (const MQTTAsync_connectOptions *options)
{
  const MQTTAsync_SSLOptions *ssl = options->ssl;
  last_connect_tls = ssl != nullptr;
  last_connect_verify = ssl ? ssl->verify : 0;
  last_connect_auth = ssl ? ssl->enableServerCertAuth : 0;
  last_connect_ca = ssl && ssl->trustStore ? ssl->trustStore : "";
  last_connect_cert = ssl && ssl->keyStore ? ssl->keyStore : "";
  last_connect_key = ssl && ssl->privateKey ? ssl->privateKey : "";
  last_connect_key_password = ssl && ssl->privateKeyPassword ? ssl->privateKeyPassword : "";
}

/** The calls a test can hold open on another thread while it changes a property */
enum call_hold_site { HOLD_NONE, HOLD_CREATE, HOLD_EPOCH, HOLD_SEND };

static GMutex call_hold_lock;
static GCond call_hold_cond;
static call_hold_site call_hold_armed = HOLD_NONE;
static bool call_hold_entered = false;
static bool call_hold_released = false;

/**
 * @brief Keep the calling thread inside the call at @a site until released, if a test armed it
 */
static void
_hold_call (call_hold_site site)
{
  g_mutex_lock (&call_hold_lock);
  if (call_hold_armed == site) {
    call_hold_armed = HOLD_NONE;
    call_hold_entered = true;
    g_cond_broadcast (&call_hold_cond);
    while (!call_hold_released)
      g_cond_wait (&call_hold_cond, &call_hold_lock);
  }
  g_mutex_unlock (&call_hold_lock);
}

/**
 * @brief Arm @a site so that its next call waits for _release_call_hold ()
 */
static void
_arm_call_hold (call_hold_site site)
{
  g_mutex_lock (&call_hold_lock);
  call_hold_armed = site;
  call_hold_entered = false;
  call_hold_released = false;
  g_mutex_unlock (&call_hold_lock);
}

/**
 * @brief Wait until a call is held open at the armed site
 * @return false if no call arrived within 10 seconds
 */
static bool
_wait_call_hold (void)
{
  gint64 deadline = g_get_monotonic_time () + 10 * G_TIME_SPAN_SECOND;
  bool entered;

  g_mutex_lock (&call_hold_lock);
  while (!call_hold_entered) {
    if (!g_cond_wait_until (&call_hold_cond, &call_hold_lock, deadline))
      break;
  }
  entered = call_hold_entered;
  g_mutex_unlock (&call_hold_lock);

  return entered;
}

/**
 * @brief Let the call held open by _hold_call () continue
 */
static void
_release_call_hold (void)
{
  g_mutex_lock (&call_hold_lock);
  call_hold_armed = HOLD_NONE;
  call_hold_released = true;
  g_cond_broadcast (&call_hold_cond);
  g_mutex_unlock (&call_hold_lock);
}

/**
 * @brief A mock function for MQTTAsync_create() in paho-mqtt-c
 */
int
MQTTAsync_create (MQTTAsync *handle, const char *serverURI,
    const char *clientId, int persistence_type, void *persistence_context)
{
  _hold_call (HOLD_CREATE);
  GstMqttTestHelper::getInstance ().recordCreate (serverURI, clientId);

  return MQTTASYNC_SUCCESS;
}

/**
 * @brief A mock function for MQTTAsync_connect() in paho-mqtt-c
 */
int
MQTTAsync_connect (MQTTAsync handle, const MQTTAsync_connectOptions *options)
{
  _record_tls_options (options);
  MQTTAsync_successData data;
  void *ctx = GstMqttTestHelper::getInstance ().getContext ();

  GstMqttTestHelper::getInstance ().recordConnect (options->username, options->password);
  if (GstMqttTestHelper::getInstance ().rejectsPassword (options->password))
    return MQTTASYNC_FAILURE;

  auto ret = std::async (std::launch::async, options->onSuccess, ctx, &data);

  GstMqttTestHelper::getInstance ().setIsConnected (true);

  return MQTTASYNC_SUCCESS;
}

/**
 * @brief A mock function for MQTTAsync_setCallbacks() in paho-mqtt-c
 */
int
MQTTAsync_setCallbacks (MQTTAsync handle, void *context, MQTTAsync_connectionLost *cl,
    MQTTAsync_messageArrived *ma, MQTTAsync_deliveryComplete *dc)
{
  GstMqttTestHelper::getInstance ().init (context);
  GstMqttTestHelper::getInstance ().setCallbacks (cl, ma, dc);

  return MQTTASYNC_SUCCESS;
}

/**
 * @brief A mock function for MQTTAsync_send() in paho-mqtt-c
 */
int
MQTTAsync_send (MQTTAsync handle, const char *destinationName, int payloadlen,
    const void *payload, int qos, int retained, MQTTAsync_responseOptions *response)
{
  MQTTAsync_successData data;
  MQTTAsync_failureData failure_data;
  void *ctx = GstMqttTestHelper::getInstance ().getContext ();
  std::future<void> ret;

  _hold_call (HOLD_SEND);
  GstMqttTestHelper::getInstance ().recordSend (destinationName, payload, payloadlen);

  if (GstMqttTestHelper::getInstance ().getFailSend ()) {
    failure_data.code = -1;
    failure_data.message = "";
    ret = std::async (std::launch::async, response->onFailure, ctx, &failure_data);
    return MQTTASYNC_FAILURE;
  }

  ret = std::async (std::launch::async, response->onSuccess, ctx, &data);

  return MQTTASYNC_SUCCESS;
}

/**
 * @brief A mock function for int MQTTAsync_isConnected() in paho-mqtt-c
 */
int
MQTTAsync_isConnected (MQTTAsync handle)
{
  return GstMqttTestHelper::getInstance ().getIsConnected ();
}

/**
 * @brief A mock function for MQTTAsync_disconnect() in paho-mqtt-c
 */
int
MQTTAsync_disconnect (MQTTAsync handle, const MQTTAsync_disconnectOptions *options)
{
  MQTTAsync_successData data;
  MQTTAsync_failureData fdata;
  void *ctx;
  std::future<void> ret;

  if (!options)
    return MQTTASYNC_SUCCESS;

  ctx = options->context;
  GstMqttTestHelper::getInstance ().recordDisconnect (options->timeout);
  GstMqttTestHelper::getInstance ().setIsConnected (false);
  if (GstMqttTestHelper::getInstance ().getFailDisconnect ()) {
    fdata.code = -1;
    fdata.message = "";
    ret = std::async (std::launch::async, options->onFailure, ctx, &fdata);

    return MQTTASYNC_FAILURE;
  }

  ret = std::async (std::launch::async, options->onSuccess, ctx, &data);

  return MQTTASYNC_SUCCESS;
}

/**
 * @brief A mock function for MQTTAsync_destroy() in paho-mqtt-c
 */
void
MQTTAsync_destroy (MQTTAsync *handle)
{
  return;
}

/**
 * @brief A mock function for MQTTAsync_subscribe() in paho-mqtt-c
 */
int
MQTTAsync_subscribe (MQTTAsync handle, const char *topic, int qos,
    MQTTAsync_responseOptions *response)
{
  MQTTAsync_successData data;
  MQTTAsync_failureData fdata;
  std::future<void> ret;
  void *ctx = response->context;

  if (GstMqttTestHelper::getInstance ().getFailSubscribe ()) {
    fdata.code = -1;
    fdata.message = "";
    ret = std::async (std::launch::async, response->onFailure, ctx, &fdata);
    return MQTTASYNC_FAILURE;
  }

  ret = std::async (std::launch::async, response->onSuccess, ctx, &data);
  return MQTTASYNC_SUCCESS;
}

/**
 * @brief A mock function for MQTTAsync_unsubscribe() in paho-mqtt-c
 */
int
MQTTAsync_unsubscribe (MQTTAsync handle, const char *topic, MQTTAsync_responseOptions *response)
{
  MQTTAsync_successData data;
  MQTTAsync_failureData fdata;
  void *ctx = response->context;
  std::future<void> ret;

  GstMqttTestHelper::getInstance ().recordUnsubscribe (topic);
  if (GstMqttTestHelper::getInstance ().getFailUnsubscribe ()) {
    fdata.code = -1;
    fdata.message = "";
    ret = std::async (std::launch::async, response->onFailure, ctx, &fdata);
    return MQTTASYNC_FAILURE;
  }

  ret = std::async (std::launch::async, response->onSuccess, ctx, &data);
  return MQTTASYNC_SUCCESS;
}

/** The messages and topic names mqttsrc has released through the mocks below */
static std::atomic<int> released_message_count (0);
static std::atomic<int> released_topic_count (0);

/**
 * @brief A mock function for MQTTAsync_free() in paho-mqtt-c
 * @note The tests own the topic names they hand to the message callback and free them
 *       themselves, whichever Paho build is in use, so this only counts the release.
 */
void
MQTTAsync_free (void *ptr)
{
  if (ptr)
    released_topic_count++;
}

/**
 * @brief A mock function for MQTTAsync_freeMessage() in paho-mqtt-c
 * @note The tests own the messages they hand to the message callback, as above.
 */
void
MQTTAsync_freeMessage (MQTTAsync_message **msg)
{
  released_message_count++;
  *msg = NULL;
}

/**
 * @brief A helper function to fill the timestamp information into the header
 */
static void
_set_ts_gst_mqtt_message_hdr (GstElement *elm, GstMQTTMessageHdr *hdr,
    const GstClockTimeDiff diff_sent, const GstClockTime duration)
{
  GstClockTime base_time;
  GstClockTime cur_time;
  GstClockTimeDiff diff;
  GstClock *clock;

  hdr->base_time_epoch = GST_CLOCK_TIME_NONE;
  clock = gst_test_clock_new ();
  base_time = gst_element_get_base_time (elm) + diff_sent;
  cur_time = gst_clock_get_time (clock);
  gst_object_unref (clock);

  diff = GST_CLOCK_DIFF (base_time, cur_time);
  hdr->base_time_epoch = g_get_real_time () * GST_US_TO_NS_MULTIPLIER - diff;
  hdr->sent_time_epoch = hdr->base_time_epoch + diff_sent;

  hdr->pts = 0;
  hdr->dts = 0;
  hdr->duration = duration;
}


/**
 * @brief Test get/set properties of mqttsink
 */
TEST (testMqttSink, sinkGetSetProperties)
{
  GstHarness *h = gst_harness_new ("mqttsink");
  gchar *sprop = NULL;
  gboolean bprop;
  gint iprop;
  gulong ulprop;

  ASSERT_TRUE (h != NULL);
  /** test the default */
  g_object_get (h->element, "debug", &bprop, NULL);
  EXPECT_FALSE (bprop);

  g_object_set (h->element, "debug", true, NULL);
  g_object_get (h->element, "debug", &bprop, NULL);
  EXPECT_TRUE (bprop);

  g_object_set (h->element, "client-id", "testclientid", NULL);
  g_object_get (h->element, "client-id", &sprop, NULL);
  EXPECT_STREQ (sprop, "testclientid");
  g_free (sprop);

  g_object_set (h->element, "host", "hosttest", NULL);
  g_object_get (h->element, "host", &sprop, NULL);
  EXPECT_STREQ (sprop, "hosttest");
  g_free (sprop);

  g_object_set (h->element, "port", "testport", NULL);
  g_object_get (h->element, "port", &sprop, NULL);
  EXPECT_STREQ (sprop, "testport");
  g_free (sprop);

  g_object_set (h->element, "pub-topic", "testtopic", NULL);
  g_object_get (h->element, "pub-topic", &sprop, NULL);
  EXPECT_STREQ (sprop, "testtopic");
  g_free (sprop);

  g_object_set (h->element, "pub-wait-timeout", 9999UL, NULL);
  g_object_get (h->element, "pub-wait-timeout", &ulprop, NULL);
  EXPECT_EQ (ulprop, 9999UL);

  g_object_set (h->element, "cleansession", false, NULL);
  g_object_get (h->element, "cleansession", &bprop, NULL);
  EXPECT_FALSE (bprop);

  g_object_set (h->element, "keep-alive-interval", 9999, NULL);
  g_object_get (h->element, "keep-alive-interval", &iprop, NULL);
  EXPECT_TRUE (iprop == 9999);

  g_object_set (h->element, "max-buffer-size", 1024UL, NULL);
  g_object_get (h->element, "max-buffer-size", &ulprop, NULL);
  EXPECT_EQ (ulprop, 1024UL);

  g_object_set (h->element, "num-buffers", 10, NULL);
  g_object_get (h->element, "num-buffers", &iprop, NULL);
  EXPECT_TRUE (iprop == 10);

  g_object_set (h->element, "mqtt-qos", 1, NULL);
  g_object_get (h->element, "mqtt-qos", &iprop, NULL);
  EXPECT_TRUE (iprop == 1);

  g_object_set (h->element, "ntp-sync", true, NULL);
  g_object_get (h->element, "ntp-sync", &bprop, NULL);
  EXPECT_TRUE (bprop);

  g_object_set (h->element, "ntp-srvs", "time.google.com:123", NULL);
  g_object_get (h->element, "ntp-srvs", &sprop, NULL);
  EXPECT_STREQ (sprop, "time.google.com:123");
  g_free (sprop);

  gst_harness_teardown (h);
}

/**
 * @brief Test get/set properties of mqttsrc
 */
TEST (testMqttSrc, srcGetSetProperties)
{
  GstHarness *h = gst_harness_new ("mqttsrc");
  gchar *sprop = NULL;
  gboolean bprop;
  gint iprop;
  gint64 lprop;

  ASSERT_TRUE (h != NULL);

  /** test the default */
  g_object_get (h->element, "debug", &bprop, NULL);
  EXPECT_FALSE (bprop);

  g_object_set (h->element, "debug", true, NULL);
  g_object_get (h->element, "debug", &bprop, NULL);
  EXPECT_TRUE (bprop);

  g_object_set (h->element, "is-live", false, NULL);
  g_object_get (h->element, "is-live", &bprop, NULL);
  EXPECT_FALSE (bprop);

  g_object_set (h->element, "client-id", "testclientid", NULL);
  g_object_get (h->element, "client-id", &sprop, NULL);
  EXPECT_STREQ (sprop, "testclientid");
  g_free (sprop);

  g_object_set (h->element, "host", "hosttest", NULL);
  g_object_get (h->element, "host", &sprop, NULL);
  EXPECT_STREQ (sprop, "hosttest");
  g_free (sprop);

  g_object_set (h->element, "port", "testport", NULL);
  g_object_get (h->element, "port", &sprop, NULL);
  EXPECT_STREQ (sprop, "testport");
  g_free (sprop);

  g_object_set (h->element, "sub-timeout", G_GINT64_CONSTANT (99999999), NULL);
  g_object_get (h->element, "sub-timeout", &lprop, NULL);
  EXPECT_TRUE (lprop == G_GINT64_CONSTANT (99999999));

  g_object_set (h->element, "sub-topic", "testtopic", NULL);
  g_object_get (h->element, "sub-topic", &sprop, NULL);
  EXPECT_STREQ (sprop, "testtopic");
  g_free (sprop);

  g_object_set (h->element, "cleansession", false, NULL);
  g_object_get (h->element, "cleansession", &bprop, NULL);
  EXPECT_FALSE (bprop);

  g_object_set (h->element, "keep-alive-interval", 9999, NULL);
  g_object_get (h->element, "keep-alive-interval", &iprop, NULL);
  EXPECT_TRUE (iprop == 9999);

  g_object_set (h->element, "mqtt-qos", 1, NULL);
  g_object_get (h->element, "mqtt-qos", &iprop, NULL);
  EXPECT_TRUE (iprop == 1);

  gst_harness_teardown (h);
}

/**
 * @brief Test get/set the invalid properties of mqttsink
 */
TEST (testMqttSink, sinkGetSetProperties_n)
{
  GstHarness *h = gst_harness_new ("mqttsink");
  gint iprop;
  guint64 uprop;

  ASSERT_TRUE (h != NULL);

  g_object_set (h->element, "pub-wait-timeout", 0, NULL);
  g_object_get (h->element, "pub-wait-timeout", &uprop, NULL);
  EXPECT_FALSE (uprop == 0);

  g_object_set (h->element, "keep-alive-interval", 0, NULL);
  g_object_get (h->element, "keep-alive-interval", &iprop, NULL);
  EXPECT_FALSE (iprop == 0);

  g_object_set (h->element, "num-buffers", -10, NULL);
  g_object_get (h->element, "num-buffers", &iprop, NULL);
  EXPECT_FALSE (iprop == -10);

  g_object_set (h->element, "mqtt-qos", -1, NULL);
  g_object_get (h->element, "mqtt-qos", &iprop, NULL);
  EXPECT_FALSE (iprop == -1);

  gst_harness_teardown (h);
}

/**
 * @brief Test get/set the invalid properties of mqttsrc
 */
TEST (testMqttSrc, srcGetSetProperties_n)
{
  GstHarness *h = gst_harness_new ("mqttsrc");
  gint iprop;
  gint64 lprop;

  ASSERT_TRUE (h != NULL);

  g_object_set (h->element, "sub-timeout", G_GINT64_CONSTANT (0), NULL);
  g_object_get (h->element, "sub-timeout", &lprop, NULL);
  EXPECT_FALSE (lprop == G_GINT64_CONSTANT (0));

  g_object_set (h->element, "keep-alive-interval", 0, NULL);
  g_object_get (h->element, "keep-alive-interval", &iprop, NULL);
  EXPECT_FALSE (iprop == 0);

  g_object_set (h->element, "num-buffers", -10, NULL);
  g_object_get (h->element, "num-buffers", &iprop, NULL);
  EXPECT_FALSE (iprop == -10);

  g_object_set (h->element, "mqtt-qos", -1, NULL);
  g_object_get (h->element, "mqtt-qos", &iprop, NULL);
  EXPECT_FALSE (iprop == -1);

  gst_harness_teardown (h);
}

/**
 * @brief Test for mqttsink with GstMqttTestHelper (push a GstBuffer)
 */
TEST (testMqttSinkWithHelper, sinkPush0)
{
  GstHarness *h = gst_harness_new ("mqttsink");
  GstFlowReturn ret;

  g_object_set (h->element, "debug", true, NULL);
  g_object_set (h->element, "ntp-sync", true, NULL);
  gst_harness_add_src_parse (h, "videotestsrc is-live=1 ! queue", TRUE);
  GstMqttTestHelper::getInstance ().initFailFlags ();
  ret = gst_harness_push_from_src (h);

  EXPECT_EQ (ret, GST_FLOW_OK);

  gst_harness_teardown (h);
}

/**
 * @brief Test for mqttsink with GstMqttTestHelper (Push multiple GstBuffers with num-buffers)
 */
TEST (testMqttSinkWithHelper, sinkPush1)
{
  GstHarness *h = gst_harness_new ("mqttsink");
  GstFlowReturn ret;
  const gint num_buffers = 10;
  gint i;

  g_object_set (h->element, "num-buffers", num_buffers, NULL);
  g_object_set (h->element, "debug", true, NULL);

  gst_harness_add_src_parse (h, "videotestsrc is-live=1 ! queue", TRUE);
  GstMqttTestHelper::getInstance ().initFailFlags ();
  for (i = 0; i < num_buffers; ++i) {
    ret = gst_harness_push_from_src (h);
    EXPECT_EQ (ret, GST_FLOW_OK);
  }

  gst_harness_teardown (h);
}

/**
 * @brief Test for mqttsink with GstMqttTestHelper (MQTTAsync_send failure case)
 */
TEST (testMqttSinkWithHelper, sinkPush0_n)
{
  const static gsize data_size = 1024;
  GstHarness *h = gst_harness_new ("mqttsink");
  GstBuffer *in_buf;
  GstFlowReturn ret;

  ASSERT_TRUE (h != NULL);

  g_object_set (h->element, "debug", true, NULL);

  in_buf = gst_harness_create_buffer (h, data_size);
  GstMqttTestHelper::getInstance ().initFailFlags ();
  GstMqttTestHelper::getInstance ().setFailSend (true);
  ret = gst_harness_push (h, in_buf);

  EXPECT_EQ (ret, GST_FLOW_ERROR);
  GstMqttTestHelper::getInstance ().setFailSend (false);

  gst_harness_teardown (h);
}

/**
 * @brief Test for mqttsink with GstMqttTestHelper (MQTTAsync_disconnect failure case)
 */
TEST (testMqttSinkWithHelper, sinkPush1_n)
{
  const static gsize data_size = 1024;
  GstHarness *h = gst_harness_new ("mqttsink");
  GstBuffer *in_buf;
  GstFlowReturn ret;

  ASSERT_TRUE (h != NULL);

  g_object_set (h->element, "debug", true, NULL);
  GstMqttTestHelper::getInstance ().initFailFlags ();

  in_buf = gst_harness_create_buffer (h, data_size);
  GstMqttTestHelper::getInstance ().setFailDisconnect (true);
  ret = gst_harness_push (h, in_buf);

  EXPECT_EQ (ret, GST_FLOW_OK);
  GstMqttTestHelper::getInstance ().setFailDisconnect (false);

  gst_harness_teardown (h);
}

/**
 * @brief Test for mqttsink with GstMqttTestHelper (Push an empty buffer)
 */
TEST (testMqttSinkWithHelper, sinkPush2_n)
{
  GstHarness *h;
  GstBuffer *in_buf;
  GstFlowReturn ret;

  h = gst_harness_new ("mqttsink");
  ASSERT_TRUE (h != NULL);

  g_object_set (h->element, "debug", true, NULL);
  GstMqttTestHelper::getInstance ().initFailFlags ();

  in_buf = gst_buffer_new ();
  ret = gst_harness_push (h, in_buf);

  EXPECT_EQ (ret, GST_FLOW_ERROR);

  gst_harness_teardown (h);
}

/**
 * @brief Test for mqttsink with GstMqttTestHelper (Push GstBuffers more then num-buffers)
 */
TEST (testMqttSinkWithHelper, sinkPush3_n)
{
  GstHarness *h = gst_harness_new ("mqttsink");
  GstFlowReturn ret;
  const gint num_buffers = 10;
  gint i;

  g_object_set (h->element, "num-buffers", num_buffers, NULL);
  g_object_set (h->element, "debug", true, NULL);

  gst_harness_add_src_parse (h, "videotestsrc is-live=1 ! queue", TRUE);
  GstMqttTestHelper::getInstance ().initFailFlags ();
  for (i = 0; i < num_buffers; ++i) {
    ret = gst_harness_push_from_src (h);

    EXPECT_EQ (ret, GST_FLOW_OK);
  }

  ret = gst_harness_push_from_src (h);
  EXPECT_NE (ret, GST_FLOW_OK);

  gst_harness_teardown (h);
}

/**
 * @brief Test mqttsink with max-buffer-size fitting every pushed buffer (E4 static buffer reuse)
 */
TEST (testMqttSinkWithHelper, sinkPushMaxBufferSizeSmaller)
{
  const gsize sizes[] = { 256, 16, 128, 256 };
  GstHarness *h = gst_harness_new ("mqttsink");
  GstFlowReturn ret;
  guint i;

  ASSERT_TRUE (h != NULL);
  GstMqttTestHelper::getInstance ().initFailFlags ();
  GstMqttTestHelper::getInstance ().resetSendRecord ();

  g_object_set (h->element, "max-buffer-size", 256UL, NULL);

  for (i = 0; i < G_N_ELEMENTS (sizes); ++i) {
    GstBuffer *in_buf = gst_harness_create_buffer (h, sizes[i]);
    guint8 pattern = (guint8) (0x10 * (i + 1));
    GstMapInfo map;
    gsize j;

    ASSERT_TRUE (gst_buffer_map (in_buf, &map, GST_MAP_WRITE));
    for (j = 0; j < map.size; ++j)
      map.data[j] = (guint8) (pattern + j);
    gst_buffer_unmap (in_buf, &map);

    ret = gst_harness_push (h, in_buf);
    EXPECT_EQ (ret, GST_FLOW_OK);
    EXPECT_EQ (GstMqttTestHelper::getInstance ().getSendCount (), (int) (i + 1));
    EXPECT_EQ ((gsize) GstMqttTestHelper::getInstance ().getLastPayloadLen (),
        GST_MQTT_LEN_MSG_HDR + sizes[i]);

    {
      const std::vector<guint8> &payload
          = GstMqttTestHelper::getInstance ().getLastPayload ();

      ASSERT_EQ (payload.size (), (size_t) (GST_MQTT_LEN_MSG_HDR + sizes[i]));
      for (j = 0; j < sizes[i]; ++j)
        EXPECT_EQ (payload[GST_MQTT_LEN_MSG_HDR + j], (guint8) (pattern + j));
    }
  }

  gst_harness_teardown (h);
}

/**
 * @brief Test stop () returning as soon as the disconnect callback has run
 */
TEST (testMqttSinkWithHelper, stopReturnsWhenDisconnected)
{
  GstHarness *h = gst_harness_new ("mqttsink");
  GstStateChangeReturn state_ret;
  gint64 elapsed_ms;
  gint64 started;

  ASSERT_TRUE (h != NULL);
  GstMqttTestHelper::getInstance ().initFailFlags ();
  GstMqttTestHelper::getInstance ().resetSendRecord ();

  EXPECT_EQ (gst_harness_push (h, gst_harness_create_buffer (h, 4)), GST_FLOW_OK);

  started = g_get_monotonic_time ();
  state_ret = gst_element_set_state (h->element, GST_STATE_NULL);
  elapsed_ms = (g_get_monotonic_time () - started) / 1000;

  EXPECT_EQ (state_ret, GST_STATE_CHANGE_SUCCESS);
  EXPECT_LT (elapsed_ms, 2500) << "stop () waited " << elapsed_ms
                               << " ms for a disconnect it had already been told about";

  gst_harness_teardown (h);
}

/**
 * @brief Test stop () giving MQTTAsync_disconnect () its drain timeout in milliseconds
 */
TEST (testMqttSinkWithHelper, stopDisconnectTimeoutInMilliseconds)
{
  GstHarness *h = gst_harness_new ("mqttsink");
  GstMqttTestHelper &helper = GstMqttTestHelper::getInstance ();
  int timeout;

  ASSERT_TRUE (h != NULL);
  helper.initFailFlags ();
  helper.resetSendRecord ();
  helper.resetDisconnectRecord ();

  EXPECT_EQ (gst_harness_push (h, gst_harness_create_buffer (h, 4)), GST_FLOW_OK);
  EXPECT_EQ (gst_element_set_state (h->element, GST_STATE_NULL), GST_STATE_CHANGE_SUCCESS);

  timeout = helper.getLastDisconnectTimeout ();
  EXPECT_EQ (timeout, 3000) << "paho takes the disconnect timeout in milliseconds";

  gst_harness_teardown (h);
}

/** Tells a bounded wait that the pusher thread has come back out of render () */
static std::atomic<bool> push_finished (false);

/**
 * @brief Push one buffer and report that the push has returned
 */
static void
_push_one_buffer_watched (GstHarness *h, GstFlowReturn *ret)
{
  *ret = gst_harness_push (h, gst_harness_create_buffer (h, 4));
  push_finished = true;
}

/**
 * @brief Wait for the pusher thread, aborting the binary if render () never returns
 */
static void
_wait_push_or_abort (const gchar *what)
{
  for (int waited = 0; !push_finished.load (); waited++) {
    if (waited >= 30000)
      g_error ("%s did not return within 30 s: a deadlock in mqttsink?", what);
    g_usleep (1000);
  }
}

/**
 * @brief Test render () seeing a connection that came up while it was taking the lock
 */
TEST (testMqttSinkWithHelper, renderWakesOnConnectedState)
{
  GstHarness *h = gst_harness_new ("mqttsink");
  GstFlowReturn push_ret = GST_FLOW_ERROR;
  GstMqttSink *self;
  gint64 elapsed_ms;
  gint64 started;

  ASSERT_TRUE (h != NULL);
  GstMqttTestHelper::getInstance ().initFailFlags ();
  GstMqttTestHelper::getInstance ().resetSendRecord ();

  self = GST_MQTT_SINK (h->element);
  /** Long enough that taking the wait cannot be mistaken for anything else */
  g_object_set (h->element, "pub-wait-timeout", (gulong) 10, NULL);

  /**
   * Hold the lock the callbacks broadcast with, so that render () reaches it
   * only after the connected state has been set and the broadcast is over:
   * the wakeup it would wait for has already been sent to nobody.
   */
  g_mutex_lock (&self->mqtt_sink_mutex);
  g_atomic_int_set (&self->mqtt_sink_state, SINK_INITIALIZING);

  push_finished = false;
  std::thread pusher (_push_one_buffer_watched, h, &push_ret);
  g_usleep (200 * 1000);

  started = g_get_monotonic_time ();
  g_atomic_int_set (&self->mqtt_sink_state, MQTT_CONNECTED);
  g_cond_broadcast (&self->mqtt_sink_gcond);
  g_mutex_unlock (&self->mqtt_sink_mutex);

  _wait_push_or_abort ("a push whose connection came up");
  pusher.join ();
  elapsed_ms = (g_get_monotonic_time () - started) / 1000;

  EXPECT_EQ (push_ret, GST_FLOW_OK);
  EXPECT_LT (elapsed_ms, 3000) << "render () waited " << elapsed_ms
                               << " ms for a connection it had already been told about";

  gst_harness_teardown (h);
}

/**
 * @brief Test render () reporting the end of the stream instead of publishing
 */
TEST (testMqttSinkWithHelper, renderReportsEndOfStream)
{
  GstHarness *h = gst_harness_new ("mqttsink");
  GstMqttSink *self;

  ASSERT_TRUE (h != NULL);
  GstMqttTestHelper::getInstance ().initFailFlags ();
  GstMqttTestHelper::getInstance ().resetSendRecord ();

  self = GST_MQTT_SINK (h->element);
  g_atomic_int_set (&self->mqtt_sink_state, SINK_RENDER_EOS);

  EXPECT_EQ (gst_harness_push (h, gst_harness_create_buffer (h, 4)), GST_FLOW_EOS);
  EXPECT_EQ (GstMqttTestHelper::getInstance ().getSendCount (), 0);

  gst_harness_teardown (h);
}

/**
 * @brief Test render () giving up instead of waiting forever for a connection that never comes up
 */
TEST (testMqttSinkWithHelper, renderGivesUpWhenNotConnected_n)
{
  GstHarness *h = gst_harness_new ("mqttsink");
  GstFlowReturn push_ret = GST_FLOW_OK;
  GstMqttSink *self;
  gint64 elapsed_ms;
  gint64 started;

  ASSERT_TRUE (h != NULL);
  GstMqttTestHelper::getInstance ().initFailFlags ();
  GstMqttTestHelper::getInstance ().resetSendRecord ();

  self = GST_MQTT_SINK (h->element);
  g_object_set (h->element, "pub-wait-timeout", (gulong) 1, NULL);
  g_atomic_int_set (&self->mqtt_sink_state, SINK_INITIALIZING);

  push_finished = false;
  started = g_get_monotonic_time ();
  std::thread pusher (_push_one_buffer_watched, h, &push_ret);

  _wait_push_or_abort ("a push whose connection never comes up");
  pusher.join ();
  elapsed_ms = (g_get_monotonic_time () - started) / 1000;

  EXPECT_EQ (push_ret, GST_FLOW_ERROR);
  EXPECT_GE (elapsed_ms, 900) << "render () gave up after " << elapsed_ms
                              << " ms, before the 'pub-wait-timeout' it was given";
  EXPECT_LT (elapsed_ms, 10000)
      << "render () waited " << elapsed_ms
      << " ms, more than the one 'pub-wait-timeout' it was given";

  gst_harness_teardown (h);
}

/**
 * @brief Test the header mqttsink prepends to a message: memory sizes, caps, timestamps and send time
 */
TEST (testMqttSinkWithHelper, sinkPushMessageHeader)
{
  const gsize sizes[] = { 24, 40 };
  GstHarness *h = gst_harness_new ("mqttsink");
  GstMQTTMessageHdr hdr;
  GstBuffer *in_buf;
  GstFlowReturn ret;
  gint64 before, after;
  gsize j, offset;
  guint i;

  ASSERT_TRUE (h != NULL);
  GstMqttTestHelper::getInstance ().initFailFlags ();
  GstMqttTestHelper::getInstance ().resetSendRecord ();

  gst_harness_set_src_caps_str (h, "application/octet-stream");

  in_buf = gst_buffer_new ();
  for (i = 0; i < G_N_ELEMENTS (sizes); ++i) {
    GstMemory *mem = gst_allocator_alloc (NULL, sizes[i], NULL);
    GstMapInfo map;

    ASSERT_TRUE (gst_memory_map (mem, &map, GST_MAP_WRITE));
    memset (map.data, 0xA0 + i, map.size);
    gst_memory_unmap (mem, &map);
    gst_buffer_append_memory (in_buf, mem);
  }
  GST_BUFFER_PTS (in_buf) = GST_SECOND;
  GST_BUFFER_DTS (in_buf) = 900 * GST_MSECOND;
  GST_BUFFER_DURATION (in_buf) = 33 * GST_MSECOND;

  before = g_get_real_time ();
  ret = gst_harness_push (h, in_buf);
  after = g_get_real_time ();
  EXPECT_EQ (ret, GST_FLOW_OK);
  EXPECT_EQ (GstMqttTestHelper::getInstance ().getSendCount (), 1);

  {
    const std::vector<guint8> &payload
        = GstMqttTestHelper::getInstance ().getLastPayload ();

    ASSERT_EQ (payload.size (), (size_t) (GST_MQTT_LEN_MSG_HDR + sizes[0] + sizes[1]));
    memcpy (&hdr, payload.data (), GST_MQTT_LEN_MSG_HDR);

    EXPECT_EQ (hdr.num_mems, 2U);
    EXPECT_EQ (hdr.size_mems[0], sizes[0]);
    EXPECT_EQ (hdr.size_mems[1], sizes[1]);
    EXPECT_STREQ (hdr.gst_caps_str, "application/octet-stream");
    EXPECT_EQ (hdr.pts, (GstClockTime) GST_SECOND);
    EXPECT_EQ (hdr.dts, (GstClockTime) (900 * GST_MSECOND));
    EXPECT_EQ (hdr.duration, (GstClockTime) (33 * GST_MSECOND));
    EXPECT_GE (hdr.sent_time_epoch, before * GST_US_TO_NS_MULTIPLIER);
    EXPECT_LE (hdr.sent_time_epoch, after * GST_US_TO_NS_MULTIPLIER);

    offset = GST_MQTT_LEN_MSG_HDR;
    for (i = 0; i < G_N_ELEMENTS (sizes); ++i) {
      gsize mismatches = 0;

      for (j = 0; j < sizes[i]; ++j) {
        if (payload[offset + j] != (guint8) (0xA0 + i))
          mismatches++;
      }
      EXPECT_EQ (mismatches, 0U) << "memory " << i;
      offset += sizes[i];
    }
  }

  gst_harness_teardown (h);
}

/**
 * @brief Test mqttsink refusing buffers larger than the allocated static message buffer (E4)
 */
TEST (testMqttSinkWithHelper, sinkPushMaxBufferSizeLarger_n)
{
  GstHarness *h = gst_harness_new ("mqttsink");
  GstFlowReturn ret;
  GstBuffer *in_buf;

  ASSERT_TRUE (h != NULL);
  GstMqttTestHelper::getInstance ().initFailFlags ();
  GstMqttTestHelper::getInstance ().resetSendRecord ();

  g_object_set (h->element, "max-buffer-size", 64UL, NULL);

  in_buf = gst_harness_create_buffer (h, 64);
  ret = gst_harness_push (h, in_buf);
  EXPECT_EQ (ret, GST_FLOW_OK);
  EXPECT_EQ (GstMqttTestHelper::getInstance ().getSendCount (), 1);

  in_buf = gst_harness_create_buffer (h, 65);
  ret = gst_harness_push (h, in_buf);
  EXPECT_EQ (ret, GST_FLOW_ERROR);
  EXPECT_EQ (GstMqttTestHelper::getInstance ().getSendCount (), 1);

  in_buf = gst_harness_create_buffer (h, 1024 * 1024);
  ret = gst_harness_push (h, in_buf);
  EXPECT_EQ (ret, GST_FLOW_ERROR);
  EXPECT_EQ (GstMqttTestHelper::getInstance ().getSendCount (), 1);

  in_buf = gst_harness_create_buffer (h, 32);
  ret = gst_harness_push (h, in_buf);
  EXPECT_EQ (ret, GST_FLOW_OK);
  EXPECT_EQ (GstMqttTestHelper::getInstance ().getSendCount (), 2);

  gst_harness_teardown (h);
}

/**
 * @brief Test mqttsink refusing a first buffer already larger than max-buffer-size (E4)
 */
TEST (testMqttSinkWithHelper, sinkPushFirstBufferTooLarge_n)
{
  GstHarness *h = gst_harness_new ("mqttsink");
  GstFlowReturn ret;
  GstBuffer *in_buf;

  ASSERT_TRUE (h != NULL);
  GstMqttTestHelper::getInstance ().initFailFlags ();
  GstMqttTestHelper::getInstance ().resetSendRecord ();

  g_object_set (h->element, "max-buffer-size", 16UL, NULL);

  in_buf = gst_harness_create_buffer (h, 17);
  ret = gst_harness_push (h, in_buf);
  EXPECT_EQ (ret, GST_FLOW_ERROR);
  EXPECT_EQ (GstMqttTestHelper::getInstance ().getSendCount (), 0);

  in_buf = gst_harness_create_buffer (h, 16);
  ret = gst_harness_push (h, in_buf);
  EXPECT_EQ (ret, GST_FLOW_OK);
  EXPECT_EQ (GstMqttTestHelper::getInstance ().getSendCount (), 1);

  gst_harness_teardown (h);
}

/**
 * @brief Test mqttsink not growing an already allocated static message buffer at runtime (E4)
 */
TEST (testMqttSinkWithHelper, sinkPushMaxBufferSizeRaised_n)
{
  GstHarness *h = gst_harness_new ("mqttsink");
  GstFlowReturn ret;
  GstBuffer *in_buf;

  ASSERT_TRUE (h != NULL);
  GstMqttTestHelper::getInstance ().initFailFlags ();
  GstMqttTestHelper::getInstance ().resetSendRecord ();

  g_object_set (h->element, "max-buffer-size", 64UL, NULL);

  in_buf = gst_harness_create_buffer (h, 64);
  ret = gst_harness_push (h, in_buf);
  EXPECT_EQ (ret, GST_FLOW_OK);
  EXPECT_EQ (GstMqttTestHelper::getInstance ().getSendCount (), 1);

  g_object_set (h->element, "max-buffer-size", 4096UL, NULL);

  in_buf = gst_harness_create_buffer (h, 1024);
  ret = gst_harness_push (h, in_buf);
  EXPECT_EQ (ret, GST_FLOW_ERROR);
  EXPECT_EQ (GstMqttTestHelper::getInstance ().getSendCount (), 1);

  gst_harness_teardown (h);
}

/**
 * @brief Test mqttsink refusing a buffer when max-buffer-size + header length wraps around (E4)
 */
TEST (testMqttSinkWithHelper, sinkPushMaxBufferSizeWraps_n)
{
  GstHarness *h = gst_harness_new ("mqttsink");
  GstFlowReturn ret;
  GstBuffer *in_buf;

  ASSERT_TRUE (h != NULL);
  GstMqttTestHelper::getInstance ().initFailFlags ();
  GstMqttTestHelper::getInstance ().resetSendRecord ();

  g_object_set (h->element, "max-buffer-size", G_MAXULONG - 511UL, NULL);

  in_buf = gst_harness_create_buffer (h, 16);
  ret = gst_harness_push (h, in_buf);
  EXPECT_EQ (ret, GST_FLOW_ERROR);
  EXPECT_EQ (GstMqttTestHelper::getInstance ().getSendCount (), 0);

  gst_harness_teardown (h);
}

/**
 * @brief Test mqttsink's dynamic (default) message buffer re-allocating for both smaller and larger buffers (E4)
 */
TEST (testMqttSinkWithHelper, sinkPushDynamicBufferSize)
{
  const gsize sizes[] = { 16, 4096, 8, 4096 };
  GstHarness *h = gst_harness_new ("mqttsink");
  GstFlowReturn ret;
  guint i;

  ASSERT_TRUE (h != NULL);
  GstMqttTestHelper::getInstance ().initFailFlags ();
  GstMqttTestHelper::getInstance ().resetSendRecord ();

  for (i = 0; i < G_N_ELEMENTS (sizes); ++i) {
    GstBuffer *in_buf = gst_harness_create_buffer (h, sizes[i]);
    guint8 pattern = (guint8) (0x20 + i);
    GstMapInfo map;
    gsize j;

    ASSERT_TRUE (gst_buffer_map (in_buf, &map, GST_MAP_WRITE));
    for (j = 0; j < map.size; ++j)
      map.data[j] = (guint8) (pattern + j);
    gst_buffer_unmap (in_buf, &map);

    ret = gst_harness_push (h, in_buf);
    EXPECT_EQ (ret, GST_FLOW_OK);
    EXPECT_EQ (GstMqttTestHelper::getInstance ().getSendCount (), (int) (i + 1));
    EXPECT_EQ ((gsize) GstMqttTestHelper::getInstance ().getLastPayloadLen (),
        GST_MQTT_LEN_MSG_HDR + sizes[i]);

    {
      const std::vector<guint8> &payload
          = GstMqttTestHelper::getInstance ().getLastPayload ();

      ASSERT_EQ (payload.size (), (size_t) (GST_MQTT_LEN_MSG_HDR + sizes[i]));
      for (j = 0; j < sizes[i]; ++j)
        EXPECT_EQ (payload[GST_MQTT_LEN_MSG_HDR + j], (guint8) (pattern + j));
    }
  }

  gst_harness_teardown (h);
}

/** The NTP host names/ports most recently handed to _capture_epoch_func () */
static guint32 captured_ntp_hnum = 0;
static std::vector<std::string> captured_ntp_hnames;
static std::vector<guint16> captured_ntp_hports;
static bool captured_ntp_terminated = false;

/**
 * @brief A get_epoch_func replacement that records the NTP server list mqttsink hands to it
 */
static int64_t
_capture_epoch_func (uint32_t hnum, char **hnames, uint16_t *hports)
{
  uint32_t i;

  captured_ntp_hnum = hnum;
  captured_ntp_hnames.clear ();
  captured_ntp_hports.clear ();
  for (i = 0; i < hnum; ++i) {
    captured_ntp_hnames.push_back (std::string (hnames[i]));
    captured_ntp_hports.push_back (hports[i]);
  }
  captured_ntp_terminated = (hnames == NULL) || (hnames[hnum] == NULL);

  return g_get_real_time ();
}

/**
 * @brief Test mqttsink's ntp-srvs property parsing a well-formed list of host:port pairs (E5)
 */
TEST (testMqttSink, ntpSrvsParse)
{
  GstHarness *h = gst_harness_new ("mqttsink");
  GstMqttSink *sink;
  GstBuffer *in_buf;
  GstFlowReturn ret;

  ASSERT_TRUE (h != NULL);
  GstMqttTestHelper::getInstance ().initFailFlags ();
  GstMqttTestHelper::getInstance ().resetSendRecord ();

  g_object_set (h->element, "ntp-srvs", "a.example:123,b.example:456", NULL);

  sink = GST_MQTT_SINK (h->element);
  sink->get_epoch_func = _capture_epoch_func;

  in_buf = gst_harness_create_buffer (h, 4);
  ret = gst_harness_push (h, in_buf);
  EXPECT_EQ (ret, GST_FLOW_OK);

  ASSERT_EQ (captured_ntp_hnum, 2U);
  EXPECT_STREQ (captured_ntp_hnames[0].c_str (), "a.example");
  EXPECT_STREQ (captured_ntp_hnames[1].c_str (), "b.example");
  EXPECT_EQ (captured_ntp_hports[0], 123);
  EXPECT_EQ (captured_ntp_hports[1], 456);
  EXPECT_TRUE (captured_ntp_terminated);

  gst_harness_teardown (h);
}

/**
 * @brief Test mqttsink's ntp-srvs property replacing a previously set server list (E5, the old
 *        vector is released via g_strfreev (); a leak there is only visible to a leak checker)
 */
TEST (testMqttSink, ntpSrvsReplace)
{
  GstHarness *h = gst_harness_new ("mqttsink");
  GstMqttSink *sink;
  GstBuffer *in_buf;
  GstFlowReturn ret;

  ASSERT_TRUE (h != NULL);
  GstMqttTestHelper::getInstance ().initFailFlags ();
  GstMqttTestHelper::getInstance ().resetSendRecord ();

  g_object_set (h->element, "ntp-srvs", "a:1,b:2,c:3", NULL);
  g_object_set (h->element, "ntp-srvs", "d:4", NULL);

  sink = GST_MQTT_SINK (h->element);
  sink->get_epoch_func = _capture_epoch_func;

  in_buf = gst_harness_create_buffer (h, 4);
  ret = gst_harness_push (h, in_buf);
  EXPECT_EQ (ret, GST_FLOW_OK);

  ASSERT_EQ (captured_ntp_hnum, 1U);
  EXPECT_STREQ (captured_ntp_hnames[0].c_str (), "d");
  EXPECT_EQ (captured_ntp_hports[0], 4);
  EXPECT_TRUE (captured_ntp_terminated);

  gst_harness_teardown (h);
}

/**
 * @brief A helper to set ntp-srvs on a running mqttsink, push a buffer, and check the servers parsed out of it
 */
static void
_check_ntp_srvs (GstHarness *h, const gchar *pairs,
    const std::vector<std::string> &exp_names, const std::vector<guint16> &exp_ports)
{
  const gchar *label = pairs ? pairs : "(null)";
  GstBuffer *in_buf;
  GstFlowReturn ret;
  gchar *sprop = NULL;
  guint i;

  g_object_set (h->element, "ntp-srvs", pairs, NULL);
  g_object_get (h->element, "ntp-srvs", &sprop, NULL);
  EXPECT_STREQ (sprop, pairs);
  g_free (sprop);

  captured_ntp_hnum = G_MAXUINT32;
  in_buf = gst_harness_create_buffer (h, 4);
  ret = gst_harness_push (h, in_buf);
  EXPECT_EQ (ret, GST_FLOW_OK);

  ASSERT_EQ (captured_ntp_hnum, (guint32) exp_names.size ()) << label;
  for (i = 0; i < captured_ntp_hnum; ++i) {
    EXPECT_STREQ (captured_ntp_hnames[i].c_str (), exp_names[i].c_str ()) << label;
    EXPECT_EQ (captured_ntp_hports[i], exp_ports[i]) << label;
  }
  EXPECT_TRUE (captured_ntp_terminated) << label;
}

/**
 * @brief Test mqttsink's ntp-srvs parser surviving pairs without a colon, empty entries, and an empty or NULL list
 */
TEST (testMqttSink, ntpSrvsMalformedPairs_n)
{
  GstHarness *h = gst_harness_new ("mqttsink");

  ASSERT_TRUE (h != NULL);
  GstMqttTestHelper::getInstance ().initFailFlags ();
  GstMqttTestHelper::getInstance ().resetSendRecord ();
  GST_MQTT_SINK (h->element)->get_epoch_func = _capture_epoch_func;

  _check_ntp_srvs (h, "h:0,h:65536,h:abc,ok:7", { "ok" }, { 7 });
  _check_ntp_srvs (h, "nocolon", {}, {});
  _check_ntp_srvs (h, "a:1,,b:2", { "a", "b" }, { 1, 2 });
  _check_ntp_srvs (h, "a:1,", { "a" }, { 1 });
  _check_ntp_srvs (h, ",c:3", { "c" }, { 3 });
  _check_ntp_srvs (h, ":", {}, {});
  _check_ntp_srvs (h, "d:4,e", { "d" }, { 4 });
  _check_ntp_srvs (h, "", {}, {});
  _check_ntp_srvs (h, "f:6", { "f" }, { 6 });
  _check_ntp_srvs (h, NULL, {}, {});

  gst_harness_teardown (h);
}

/**
 * @brief A get_epoch_func replacement that can be held open at HOLD_EPOCH, then records the list
 */
static int64_t
_holding_epoch_func (uint32_t hnum, char **hnames, uint16_t *hports)
{
  _hold_call (HOLD_EPOCH);
  return _capture_epoch_func (hnum, hnames, hports);
}

/**
 * @brief Push one buffer into the harness, for a test that holds render () open on another thread
 */
static void
_push_one_buffer (GstHarness *h, GstFlowReturn *ret)
{
  *ret = gst_harness_push (h, gst_harness_create_buffer (h, 4));
}

/**
 * @brief Set an element to PLAYING, for a test that holds the state change open on another thread
 */
static void
_set_playing (GstElement *element, GstStateChangeReturn *ret)
{
  *ret = gst_element_set_state (element, GST_STATE_PLAYING);
}

/**
 * @brief Test replacing ntp-srvs while render () is inside get_epoch_func () with the previous list
 */
TEST (testMqttSink, ntpSrvsReplacedDuringRender)
{
  GstHarness *h = gst_harness_new ("mqttsink");
  GstFlowReturn push_ret = GST_FLOW_ERROR;

  ASSERT_TRUE (h != NULL);
  GstMqttTestHelper::getInstance ().initFailFlags ();
  GstMqttTestHelper::getInstance ().resetSendRecord ();

  g_object_set (h->element, "ntp-srvs", "first.example.org:123,second.example.org:456", NULL);
  GST_MQTT_SINK (h->element)->get_epoch_func = _holding_epoch_func;
  _arm_call_hold (HOLD_EPOCH);

  std::thread pusher (_push_one_buffer, h, &push_ret);

  EXPECT_TRUE (_wait_call_hold ());
  g_object_set (h->element, "ntp-srvs", "third.example.org:789", NULL);
  _release_call_hold ();
  pusher.join ();

  EXPECT_EQ (push_ret, GST_FLOW_OK);
  ASSERT_EQ (captured_ntp_hnum, 2U);
  EXPECT_STREQ (captured_ntp_hnames[0].c_str (), "first.example.org");
  EXPECT_STREQ (captured_ntp_hnames[1].c_str (), "second.example.org");
  EXPECT_EQ (captured_ntp_hports[0], 123);
  EXPECT_EQ (captured_ntp_hports[1], 456);
  EXPECT_TRUE (captured_ntp_terminated);

  EXPECT_EQ (gst_harness_push (h, gst_harness_create_buffer (h, 4)), GST_FLOW_OK);
  ASSERT_EQ (captured_ntp_hnum, 1U);
  EXPECT_STREQ (captured_ntp_hnames[0].c_str (), "third.example.org");
  EXPECT_EQ (captured_ntp_hports[0], 789);

  gst_harness_teardown (h);
}

/**
 * @brief Test replacing ntp-srvs while the PAUSED to PLAYING change is inside get_epoch_func () with the previous list
 */
TEST (testMqttSink, ntpSrvsReplacedDuringStateChange)
{
  GstHarness *h = gst_harness_new ("mqttsink");
  GstStateChangeReturn state_ret = GST_STATE_CHANGE_FAILURE;
  GstClock *clock;

  ASSERT_TRUE (h != NULL);
  GstMqttTestHelper::getInstance ().initFailFlags ();
  GstMqttTestHelper::getInstance ().resetSendRecord ();

  g_object_set (h->element, "async", FALSE, "ntp-srvs",
      "first.example.org:123,second.example.org:456", NULL);
  clock = gst_system_clock_obtain ();
  gst_element_set_clock (h->element, clock);
  gst_object_unref (clock);
  EXPECT_EQ (gst_element_set_state (h->element, GST_STATE_PAUSED), GST_STATE_CHANGE_SUCCESS);

  GST_MQTT_SINK (h->element)->get_epoch_func = _holding_epoch_func;
  _arm_call_hold (HOLD_EPOCH);

  std::thread changer (_set_playing, h->element, &state_ret);

  EXPECT_TRUE (_wait_call_hold ());
  g_object_set (h->element, "ntp-srvs", "third.example.org:789", NULL);
  _release_call_hold ();
  changer.join ();

  EXPECT_EQ (state_ret, GST_STATE_CHANGE_SUCCESS);
  ASSERT_EQ (captured_ntp_hnum, 2U);
  EXPECT_STREQ (captured_ntp_hnames[0].c_str (), "first.example.org");
  EXPECT_STREQ (captured_ntp_hnames[1].c_str (), "second.example.org");
  EXPECT_EQ (captured_ntp_hports[0], 123);
  EXPECT_EQ (captured_ntp_hports[1], 456);
  EXPECT_TRUE (captured_ntp_terminated);

  gst_harness_teardown (h);
}

/**
 * @brief Test replacing pub-topic while render () is inside MQTTAsync_send () with the previous topic
 */
TEST (testMqttSinkWithHelper, pubTopicReplacedDuringSend)
{
  GstHarness *h = gst_harness_new ("mqttsink");
  GstFlowReturn push_ret = GST_FLOW_ERROR;

  ASSERT_TRUE (h != NULL);
  GstMqttTestHelper::getInstance ().initFailFlags ();
  GstMqttTestHelper::getInstance ().resetSendRecord ();

  g_object_set (h->element, "pub-topic", "first/topic/published/here", NULL);
  _arm_call_hold (HOLD_SEND);

  std::thread pusher (_push_one_buffer, h, &push_ret);

  EXPECT_TRUE (_wait_call_hold ());
  g_object_set (h->element, "pub-topic", "later/topic/published/here", NULL);
  _release_call_hold ();
  pusher.join ();

  EXPECT_EQ (push_ret, GST_FLOW_OK);
  EXPECT_STREQ (GstMqttTestHelper::getInstance ().getLastTopic ().c_str (),
      "first/topic/published/here");

  EXPECT_EQ (gst_harness_push (h, gst_harness_create_buffer (h, 4)), GST_FLOW_OK);
  EXPECT_STREQ (GstMqttTestHelper::getInstance ().getLastTopic ().c_str (),
      "later/topic/published/here");

  gst_harness_teardown (h);
}

/**
 * @brief Set an element to READY, for a test that holds start () open on another thread
 */
static void
_set_ready (GstElement *element, GstStateChangeReturn *ret)
{
  *ret = gst_element_set_state (element, GST_STATE_READY);
}

/**
 * @brief Test replacing client-id and host while start () is inside MQTTAsync_create () with the previous values
 */
TEST (testMqttSinkWithHelper, clientIdReplacedDuringStart)
{
  GstElement *sink = gst_element_factory_make ("mqttsink", NULL);
  GstStateChangeReturn state_ret = GST_STATE_CHANGE_FAILURE;

  ASSERT_TRUE (sink != NULL);
  gst_object_ref_sink (sink);
  GstMqttTestHelper::getInstance ().initFailFlags ();
  GstMqttTestHelper::getInstance ().resetCreateRecord ();

  g_object_set (sink, "client-id", "first-client-identifier-in-use", "host",
      "first.broker.example.org", NULL);
  _arm_call_hold (HOLD_CREATE);

  std::thread starter (_set_ready, sink, &state_ret);

  EXPECT_TRUE (_wait_call_hold ());
  g_object_set (sink, "client-id", "later-client-identifier-in-use", "host",
      "later.broker.example.org", NULL);
  _release_call_hold ();
  starter.join ();

  EXPECT_EQ (state_ret, GST_STATE_CHANGE_SUCCESS);
  EXPECT_STREQ (GstMqttTestHelper::getInstance ().getLastClientId ().c_str (),
      "first-client-identifier-in-use");
  EXPECT_STREQ (GstMqttTestHelper::getInstance ().getLastServerUri ().c_str (),
      "first.broker.example.org:1883");

  EXPECT_EQ (gst_element_set_state (sink, GST_STATE_NULL), GST_STATE_CHANGE_SUCCESS);
  gst_object_unref (sink);
}

/**
 * @brief Check that a generated client id is the prefix followed by 16 lowercase hexadecimal digits
 */
static void
_expect_generated_client_id (const std::string &id, const char *prefix)
{
  size_t len = std::string (prefix).size ();

  ASSERT_EQ (id.size (), len + 16U);
  EXPECT_EQ (id.compare (0, len, prefix), 0);
  for (size_t i = len; i < id.size (); i++)
    EXPECT_TRUE (g_ascii_isdigit (id[i]) || (id[i] >= 'a' && id[i] <= 'f'));
}

/**
 * @brief Start a new mqttsink without client-id and return the client id it created the client with
 */
static std::string
_start_sink_for_client_id (GstElement **sink)
{
  *sink = gst_element_factory_make ("mqttsink", NULL);
  if (*sink == NULL)
    return "";
  gst_object_ref_sink (*sink);
  GstMqttTestHelper::getInstance ().initFailFlags ();
  GstMqttTestHelper::getInstance ().resetCreateRecord ();
  if (gst_element_set_state (*sink, GST_STATE_READY) != GST_STATE_CHANGE_SUCCESS)
    return "";
  return GstMqttTestHelper::getInstance ().getLastClientId ();
}

/**
 * @brief Test the client id mqttsink generates when client-id is not set
 */
TEST (testMqttSinkWithHelper, defaultClientIdRandom)
{
  GstElement *sink1 = NULL;
  GstElement *sink2 = NULL;
  std::string id1 = _start_sink_for_client_id (&sink1);
  std::string id2 = _start_sink_for_client_id (&sink2);
  gchar *prop = NULL;
  gchar *topic = NULL;
  gchar *expected_topic;

  ASSERT_TRUE (sink1 != NULL);
  ASSERT_TRUE (sink2 != NULL);
  _expect_generated_client_id (id1, "nnssink");
  _expect_generated_client_id (id2, "nnssink");
  EXPECT_STRNE (id1.c_str (), id2.c_str ());

  /* The generated id is what the property reads and what the default topic is made of */
  g_object_get (sink1, "client-id", &prop, "pub-topic", &topic, NULL);
  EXPECT_STREQ (prop, id1.c_str ());
  expected_topic = g_strdup_printf ("%s/topic", id1.c_str ());
  EXPECT_STREQ (topic, expected_topic);
  g_free (prop);
  g_free (topic);
  g_free (expected_topic);

  /* A restart keeps the id */
  EXPECT_EQ (gst_element_set_state (sink1, GST_STATE_NULL), GST_STATE_CHANGE_SUCCESS);
  GstMqttTestHelper::getInstance ().resetCreateRecord ();
  EXPECT_EQ (gst_element_set_state (sink1, GST_STATE_READY), GST_STATE_CHANGE_SUCCESS);
  EXPECT_STREQ (GstMqttTestHelper::getInstance ().getLastClientId ().c_str (),
      id1.c_str ());

  EXPECT_EQ (gst_element_set_state (sink1, GST_STATE_NULL), GST_STATE_CHANGE_SUCCESS);
  EXPECT_EQ (gst_element_set_state (sink2, GST_STATE_NULL), GST_STATE_CHANGE_SUCCESS);
  gst_object_unref (sink1);
  gst_object_unref (sink2);
}

/**
 * @brief Test that client-id reads back its declared default before start, and that the default generates an id
 */
TEST (testMqttSinkWithHelper, clientIdPspecDefault)
{
  const gchar *elements[] = { "mqttsink", "mqttsrc" };
  GstElement *sink;
  GParamSpec *pspec;
  const GValue *def;
  gchar *prop = NULL;

  for (const gchar *name : elements) {
    GstElement *elem = gst_element_factory_make (name, NULL);

    ASSERT_TRUE (elem != NULL) << name;
    gst_object_ref_sink (elem);
    pspec = g_object_class_find_property (G_OBJECT_GET_CLASS (elem), "client-id");
    ASSERT_TRUE (pspec != NULL) << name;
    def = g_param_spec_get_default_value (pspec);
    ASSERT_TRUE (G_VALUE_HOLDS_STRING (def)) << name;
    g_object_get (elem, "client-id", &prop, NULL);
    EXPECT_STREQ (prop, g_value_get_string (def)) << name;
    g_free (prop);
    gst_object_unref (elem);
  }

  /* Restoring the declared default after an explicit id makes start () generate one again */
  sink = gst_element_factory_make ("mqttsink", NULL);
  ASSERT_TRUE (sink != NULL);
  gst_object_ref_sink (sink);
  pspec = g_object_class_find_property (G_OBJECT_GET_CLASS (sink), "client-id");
  ASSERT_TRUE (pspec != NULL);
  g_object_set (sink, "client-id", "an-explicit-client-id", NULL);
  def = g_param_spec_get_default_value (pspec);
  g_object_set_property (G_OBJECT (sink), "client-id", def);

  GstMqttTestHelper::getInstance ().initFailFlags ();
  GstMqttTestHelper::getInstance ().resetCreateRecord ();
  EXPECT_EQ (gst_element_set_state (sink, GST_STATE_READY), GST_STATE_CHANGE_SUCCESS);
  _expect_generated_client_id (GstMqttTestHelper::getInstance ().getLastClientId (), "nnssink");

  EXPECT_EQ (gst_element_set_state (sink, GST_STATE_NULL), GST_STATE_CHANGE_SUCCESS);
  gst_object_unref (sink);
}

/**
 * @brief Test that the generated client id does not come from a GLib generator
 */
TEST (testMqttSinkWithHelper, generatedClientIdIgnoresGlobalSeed)
{
  gchar *id1, *id2;
  GRand *rand;

  g_random_set_seed (4960);
  id1 = gst_mqtt_new_client_id ("nnssink");
  g_random_set_seed (4960);
  id2 = gst_mqtt_new_client_id ("nnssink");

  /* Do not leave the global generator on a fixed seed for the other tests */
  rand = g_rand_new ();
  g_random_set_seed (g_rand_int (rand));
  g_rand_free (rand);

  _expect_generated_client_id (id1, "nnssink");
  _expect_generated_client_id (id2, "nnssink");
  EXPECT_STRNE (id1, id2);

  g_free (id1);
  g_free (id2);
}

/**
 * @brief Test reading the random device without getrandom ()
 */
TEST (testMqttSinkWithHelper, readRandomDevice)
{
  guint8 a[16] = { 0 };
  guint8 b[16] = { 0 };

  EXPECT_TRUE (gst_mqtt_read_random (a, sizeof (a), "/dev/urandom", FALSE));
  EXPECT_TRUE (gst_mqtt_read_random (b, sizeof (b), "/dev/urandom", FALSE));
  EXPECT_NE (memcmp (a, b, sizeof (a)), 0);
}

/**
 * @brief Test that no client id is generated, instead of one from a guessable seed, without a random source
 */
TEST (testMqttSinkWithHelper, generatedClientIdNoRandomSource_n)
{
  const gchar *no_device = "/nonexistent/nnstreamer-mqtt-random";
  guint8 buf[8];
  gchar *id;

  EXPECT_FALSE (gst_mqtt_read_random (buf, sizeof (buf), no_device, FALSE));
  EXPECT_TRUE (gst_mqtt_new_client_id_from ("nnssink", no_device, FALSE) == NULL);

  id = gst_mqtt_new_client_id_from ("nnssink", "/dev/urandom", FALSE);
  ASSERT_TRUE (id != NULL);
  _expect_generated_client_id (id, "nnssink");
  g_free (id);
}

/**
 * @brief Test that a client id is generated from getrandom () while no file descriptor can be opened
 */
TEST (testMqttSinkWithHelper, generatedClientIdWithoutFileDescriptors)
{
#ifdef SYS_getrandom
  struct rlimit saved, limited;
  guint8 buf[8];
  gboolean device_read;
  gchar *id;

  if (syscall (SYS_getrandom, buf, sizeof (buf), GST_MQTT_GRND_NONBLOCK)
      != (long) sizeof (buf))
    GTEST_SKIP () << "getrandom () is not usable here";

  ASSERT_EQ (getrlimit (RLIMIT_NOFILE, &saved), 0);
  limited = saved;
  limited.rlim_cur = 0;
  if (setrlimit (RLIMIT_NOFILE, &limited) != 0)
    GTEST_SKIP () << "Cannot lower RLIMIT_NOFILE here";

  device_read = gst_mqtt_read_random (buf, sizeof (buf), "/dev/urandom", FALSE);
  id = gst_mqtt_new_client_id ("nnssink");

  ASSERT_EQ (setrlimit (RLIMIT_NOFILE, &saved), 0);

  /* The limit is in effect: the device cannot be opened */
  EXPECT_FALSE (device_read);
  ASSERT_TRUE (id != NULL);
  _expect_generated_client_id (id, "nnssink");
  g_free (id);
#else
  GTEST_SKIP () << "getrandom () is not available";
#endif
}

/**
 * @brief A new_client_id_func replacement for a system without a secure random source
 */
static gchar *
_no_random_client_id (const gchar *prefix)
{
  (void) prefix;
  return NULL;
}

/**
 * @brief Test that mqttsink refuses to start without a random source, and starts with an explicit client-id
 */
TEST (testMqttSinkWithHelper, startWithoutRandomSource_n)
{
  GstElement *sink = gst_element_factory_make ("mqttsink", NULL);
  GstMqttTestHelper &helper = GstMqttTestHelper::getInstance ();
  GstBus *bus = gst_bus_new ();
  GstMessage *msg;
  GError *err = NULL;
  gchar *prop = NULL;

  ASSERT_TRUE (sink != NULL);
  gst_object_ref_sink (sink);
  gst_element_set_bus (sink, bus);
  helper.initFailFlags ();
  helper.resetCreateRecord ();
  GST_MQTT_SINK (sink)->new_client_id_func = _no_random_client_id;

  EXPECT_EQ (gst_element_set_state (sink, GST_STATE_READY), GST_STATE_CHANGE_FAILURE);
  EXPECT_EQ (GST_STATE (sink), GST_STATE_NULL);
  EXPECT_TRUE (helper.getLastClientId ().empty ());

  msg = gst_bus_pop_filtered (bus, GST_MESSAGE_ERROR);
  ASSERT_TRUE (msg != NULL);
  gst_message_parse_error (msg, &err, NULL);
  EXPECT_TRUE (g_error_matches (err, GST_RESOURCE_ERROR, GST_RESOURCE_ERROR_FAILED));
  g_error_free (err);
  gst_message_unref (msg);

  /* No id is made up in place of the random one */
  g_object_get (sink, "client-id", &prop, NULL);
  EXPECT_EQ (std::string (prop).find ("nnssink"), std::string::npos);
  g_free (prop);

  g_object_set (sink, "client-id", "an-explicit-client-id", NULL);
  EXPECT_EQ (gst_element_set_state (sink, GST_STATE_READY), GST_STATE_CHANGE_SUCCESS);
  EXPECT_STREQ (helper.getLastClientId ().c_str (), "an-explicit-client-id");

  EXPECT_EQ (gst_element_set_state (sink, GST_STATE_NULL), GST_STATE_CHANGE_SUCCESS);
  gst_element_set_bus (sink, NULL);
  gst_object_unref (bus);
  gst_object_unref (sink);
}

/**
 * @brief Test the credentials mqttsink connects with
 */
TEST (testMqttSinkWithHelper, credentialsGivenToConnect)
{
  GstElement *sink = gst_element_factory_make ("mqttsink", NULL);
  GstMqttTestHelper &helper = GstMqttTestHelper::getInstance ();
  gchar *username = NULL;

  ASSERT_TRUE (sink != NULL);
  gst_object_ref_sink (sink);
  helper.initFailFlags ();

  /* None by default */
  g_object_get (sink, "username", &username, NULL);
  EXPECT_TRUE (username == NULL);
  helper.resetCreateRecord ();
  EXPECT_EQ (gst_element_set_state (sink, GST_STATE_READY), GST_STATE_CHANGE_SUCCESS);
  EXPECT_FALSE (helper.hasUsername ());
  EXPECT_FALSE (helper.hasPassword ());
  EXPECT_EQ (gst_element_set_state (sink, GST_STATE_NULL), GST_STATE_CHANGE_SUCCESS);

  g_object_set (sink, "username", "an-mqtt-user", "password", "an-mqtt-password", NULL);
  g_object_get (sink, "username", &username, NULL);
  EXPECT_STREQ (username, "an-mqtt-user");
  g_free (username);
  helper.resetCreateRecord ();
  EXPECT_EQ (gst_element_set_state (sink, GST_STATE_READY), GST_STATE_CHANGE_SUCCESS);
  EXPECT_TRUE (helper.hasUsername ());
  EXPECT_STREQ (helper.getLastUsername ().c_str (), "an-mqtt-user");
  EXPECT_TRUE (helper.hasPassword ());
  EXPECT_STREQ (helper.getLastPassword ().c_str (), "an-mqtt-password");

  /* A change while started applies from the next start */
  g_object_set (sink, "username", "another-user", "password", NULL, NULL);
  EXPECT_EQ (gst_element_set_state (sink, GST_STATE_NULL), GST_STATE_CHANGE_SUCCESS);
  helper.resetCreateRecord ();
  EXPECT_EQ (gst_element_set_state (sink, GST_STATE_READY), GST_STATE_CHANGE_SUCCESS);
  EXPECT_STREQ (helper.getLastUsername ().c_str (), "another-user");
  EXPECT_FALSE (helper.hasPassword ());

  EXPECT_EQ (gst_element_set_state (sink, GST_STATE_NULL), GST_STATE_CHANGE_SUCCESS);
  gst_object_unref (sink);
}

/**
 * @brief Test that the password of mqttsink cannot be read back
 */
TEST (testMqttSinkWithHelper, passwordNotReadable_n)
{
  GstElement *sink = gst_element_factory_make ("mqttsink", NULL);
  GParamSpec *pspec;

  ASSERT_TRUE (sink != NULL);
  pspec = g_object_class_find_property (G_OBJECT_GET_CLASS (sink), "password");
  ASSERT_TRUE (pspec != NULL);
  EXPECT_FALSE (pspec->flags & G_PARAM_READABLE);
  EXPECT_TRUE (pspec->flags & G_PARAM_WRITABLE);

  gst_object_unref (sink);
}

/**
 * @brief Test that mqttsink fails to start when the broker rejects the password, and starts with the right one
 */
TEST (testMqttSinkWithHelper, credentialsRejected_n)
{
  GstElement *sink = gst_element_factory_make ("mqttsink", NULL);
  GstMqttTestHelper &helper = GstMqttTestHelper::getInstance ();

  ASSERT_TRUE (sink != NULL);
  gst_object_ref_sink (sink);
  helper.initFailFlags ();
  helper.resetCreateRecord ();
  helper.setRequiredPassword ("the-right-password");

  /* No password */
  EXPECT_EQ (gst_element_set_state (sink, GST_STATE_READY), GST_STATE_CHANGE_FAILURE);
  EXPECT_FALSE (helper.hasPassword ());

  g_object_set (sink, "username", "an-mqtt-user", "password", "a-wrong-password", NULL);
  EXPECT_EQ (gst_element_set_state (sink, GST_STATE_READY), GST_STATE_CHANGE_FAILURE);
  EXPECT_STREQ (helper.getLastPassword ().c_str (), "a-wrong-password");

  g_object_set (sink, "password", "the-right-password", NULL);
  EXPECT_EQ (gst_element_set_state (sink, GST_STATE_READY), GST_STATE_CHANGE_SUCCESS);

  helper.setRequiredPassword (NULL);
  EXPECT_EQ (gst_element_set_state (sink, GST_STATE_NULL), GST_STATE_CHANGE_SUCCESS);
  gst_object_unref (sink);
}

/**
 * @brief Test that mqttsink refuses to start with a password but no username, before creating a client
 */
TEST (testMqttSinkWithHelper, passwordWithoutUsername_n)
{
  GstElement *sink = gst_element_factory_make ("mqttsink", NULL);
  GstMqttTestHelper &helper = GstMqttTestHelper::getInstance ();

  ASSERT_TRUE (sink != NULL);
  gst_object_ref_sink (sink);
  helper.initFailFlags ();
  helper.resetCreateRecord ();

  g_object_set (sink, "password", "an-mqtt-password", NULL);
  EXPECT_EQ (gst_element_set_state (sink, GST_STATE_READY), GST_STATE_CHANGE_FAILURE);
  EXPECT_TRUE (helper.getLastClientId ().empty ());

  g_object_set (sink, "username", "an-mqtt-user", NULL);
  EXPECT_EQ (gst_element_set_state (sink, GST_STATE_READY), GST_STATE_CHANGE_SUCCESS);
  EXPECT_STREQ (helper.getLastPassword ().c_str (), "an-mqtt-password");

  EXPECT_EQ (gst_element_set_state (sink, GST_STATE_NULL), GST_STATE_CHANGE_SUCCESS);
  gst_object_unref (sink);
}

/** What _capture_mqttsink_log () saw: the delivery message and how many mqttsink messages it formatted */
static GMutex log_capture_lock;
static std::string log_capture_delivery;
static gint log_capture_count = 0;

/**
 * @brief A GstLogFunction that formats mqttsink's messages the way the default
 * logger does, object path included, without printing them
 */
static void
_capture_mqttsink_log (GstDebugCategory *category, GstDebugLevel level,
    const gchar *file, const gchar *function, gint line, GObject *object,
    GstDebugMessage *message, gpointer user_data)
{
  const gchar *text;
  gchar *path = NULL;

  if (g_strcmp0 (gst_debug_category_get_name (category), GST_MQTT_ELEM_NAME_SINK) != 0)
    return;

  if (object && GST_IS_OBJECT (object))
    path = gst_object_get_path_string (GST_OBJECT (object));
  text = gst_debug_message_get (message);

  g_mutex_lock (&log_capture_lock);
  log_capture_count++;
  if (text && strstr (text, "has been delivered"))
    log_capture_delivery.assign (text);
  g_mutex_unlock (&log_capture_lock);

  g_free (path);
}

/**
 * @brief Send mqttsink's debug messages to _capture_mqttsink_log () instead of the default printer
 * @return the number of default log functions removed, to be passed to _stop_log_capture ()
 */
static guint
_start_log_capture (void)
{
  guint removed;

  g_mutex_lock (&log_capture_lock);
  log_capture_delivery.clear ();
  log_capture_count = 0;
  g_mutex_unlock (&log_capture_lock);

  removed = gst_debug_remove_log_function (gst_debug_log_default);
  gst_debug_add_log_function (_capture_mqttsink_log, NULL, NULL);
  gst_debug_set_threshold_for_name (GST_MQTT_ELEM_NAME_SINK, GST_LEVEL_DEBUG);

  return removed;
}

/**
 * @brief Undo _start_log_capture ()
 */
static void
_stop_log_capture (guint removed)
{
  gst_debug_unset_threshold_for_name (GST_MQTT_ELEM_NAME_SINK);
  gst_debug_remove_log_function (_capture_mqttsink_log);
  if (removed)
    gst_debug_add_log_function (gst_debug_log_default, NULL, NULL);
}

/** Set by a helper thread when its work has returned, so a test can bound the wait */
static GMutex work_done_lock;
static GCond work_done_cond;
static bool work_done = false;

/**
 * @brief Mark the helper thread's work as returned
 */
static void
_mark_work_done (void)
{
  g_mutex_lock (&work_done_lock);
  work_done = true;
  g_cond_broadcast (&work_done_cond);
  g_mutex_unlock (&work_done_lock);
}

/**
 * @brief Wait for _mark_work_done (); abort the test binary if the work does not return in time (a deadlock)
 */
static void
_wait_work_done_or_abort (gint seconds, const gchar *what)
{
  gint64 deadline = g_get_monotonic_time () + seconds * G_TIME_SPAN_SECOND;

  g_mutex_lock (&work_done_lock);
  while (!work_done) {
    if (!g_cond_wait_until (&work_done_cond, &work_done_lock, deadline))
      break;
  }
  if (!work_done)
    g_error ("%s did not return within %d s: a deadlock in mqttsink?", what, seconds);
  work_done = false;
  g_mutex_unlock (&work_done_lock);
}

/** How many buffers _push_buffers () has pushed so far */
static std::atomic<int> push_progress (0);

/**
 * @brief Wait for the pushing thread, aborting only once it has pushed nothing for @a stall_seconds
 */
static void
_wait_pushes_or_abort (gint stall_seconds)
{
  gint last = push_progress.load ();

  g_mutex_lock (&work_done_lock);
  while (!work_done) {
    gint64 deadline = g_get_monotonic_time () + stall_seconds * G_TIME_SPAN_SECOND;

    if (!g_cond_wait_until (&work_done_cond, &work_done_lock, deadline)) {
      gint now = push_progress.load ();

      if (now == last)
        g_error ("the streaming thread pushed nothing for %d s: a deadlock in mqttsink?",
            stall_seconds);
      last = now;
    }
  }
  work_done = false;
  g_mutex_unlock (&work_done_lock);
}

/**
 * @brief Call the delivery-complete callback the way paho does, then mark the work done
 */
static void
_call_delivery_complete (MQTTAsync_deliveryComplete *dc, void *context, MQTTAsync_token token)
{
  dc (context, token);
  _mark_work_done ();
}

/**
 * @brief Test the delivery-complete callback logs the current pub-topic and returns
 */
TEST (testMqttSinkWithHelper, deliveryCompleteLogsTopic)
{
  GstHarness *h = gst_harness_new ("mqttsink");
  MQTTAsync_deliveryComplete *dc;
  guint removed;

  ASSERT_TRUE (h != NULL);
  GstMqttTestHelper::getInstance ().initFailFlags ();
  GstMqttTestHelper::getInstance ().resetSendRecord ();

  g_object_set (h->element, "pub-topic", "delivered/topic/name", NULL);
  EXPECT_EQ (gst_harness_push (h, gst_harness_create_buffer (h, 4)), GST_FLOW_OK);

  dc = GstMqttTestHelper::getInstance ().getCbDeliveryComplete ();
  ASSERT_TRUE (dc != NULL);

  removed = _start_log_capture ();
  std::thread caller (_call_delivery_complete, dc,
      GstMqttTestHelper::getInstance ().getContext (), 7);
  _wait_work_done_or_abort (30, "the delivery-complete callback");
  caller.join ();
  _stop_log_capture (removed);

#ifndef GST_DISABLE_GST_DEBUG
  EXPECT_NE (log_capture_delivery.find ("delivered/topic/name"), std::string::npos)
      << log_capture_delivery;
  EXPECT_NE (log_capture_delivery.find ("token(7)"), std::string::npos) << log_capture_delivery;
#endif

  gst_harness_teardown (h);
}

/** Stops _churn_string_properties (), counts its rounds, and reports its exit */
static std::atomic<bool> churn_stop (false);
static std::atomic<int> churn_rounds (0);
static std::atomic<bool> churn_finished (false);

/**
 * @brief Keep replacing and reading every string property of @a sink, and
 * calling its delivery-complete callback, until churn_stop is set
 */
static void
_churn_string_properties (GstElement *sink, MQTTAsync_deliveryComplete *dc, void *context)
{
  int i = 0;

  while (!churn_stop.load ()) {
    gchar *topic = g_strdup_printf ("churn/topic/%d", i);
    gchar *srvs = g_strdup_printf (
        "h%d.example.org:%d,other.example.org:123", i, 1 + i % 1000);
    gchar *id = g_strdup_printf ("churn-client-%d", i);
    gchar *t = NULL, *n = NULL, *c = NULL, *a = NULL, *p = NULL;

    g_object_set (sink, "pub-topic", topic, "ntp-srvs", srvs, "client-id", id,
        "host", "churn.example.org", "port", "1883", NULL);
    g_object_get (sink, "pub-topic", &t, "ntp-srvs", &n, "client-id", &c,
        "host", &a, "port", &p, NULL);
    if (dc)
      dc (context, i);

    g_free (topic);
    g_free (srvs);
    g_free (id);
    g_free (t);
    g_free (n);
    g_free (c);
    g_free (a);
    g_free (p);
    i++;
    churn_rounds++;
    g_usleep (10);
  }

  churn_finished = true;
}

/**
 * @brief Push @a count buffers into the harness, count the ones that did not return GST_FLOW_OK, then mark the work done
 */
static void
_push_buffers (GstHarness *h, int count, std::atomic<int> *failures)
{
  int i;

  for (i = 0; i < count; i++) {
    if (gst_harness_push (h, gst_harness_create_buffer (h, 64)) != GST_FLOW_OK)
      (*failures)++;
    push_progress++;
  }
  _mark_work_done ();
}

/**
 * @brief Test streaming while another thread keeps replacing the string properties, with mqttsink's debug logs formatted
 */
TEST (testMqttSinkWithHelper, propertiesReplacedWhileStreaming)
{
  const int count = 400;
  GstHarness *h = gst_harness_new ("mqttsink");
  std::atomic<int> failures (0);
  guint removed;

  ASSERT_TRUE (h != NULL);
  GstMqttTestHelper::getInstance ().initFailFlags ();
  GstMqttTestHelper::getInstance ().resetSendRecord ();

  g_object_set (h->element, "debug", TRUE, NULL);
  GST_MQTT_SINK (h->element)->get_epoch_func = _capture_epoch_func;
  removed = _start_log_capture ();

  churn_stop = false;
  churn_rounds = 0;
  churn_finished = false;
  std::thread churner (_churn_string_properties, h->element,
      GstMqttTestHelper::getInstance ().getCbDeliveryComplete (),
      GstMqttTestHelper::getInstance ().getContext ());
  for (int waited = 0; churn_rounds.load () == 0; waited++) {
    if (waited >= 30000)
      g_error ("the property churn did not finish a round within 30 s: a deadlock in mqttsink?");
    g_usleep (1000);
  }

  push_progress = 0;
  std::thread pusher (_push_buffers, h, count, &failures);
  _wait_pushes_or_abort (30);
  pusher.join ();

  churn_stop = true;
  for (int waited = 0; !churn_finished.load (); waited++) {
    if (waited >= 30000)
      g_error ("the property churn did not stop within 30 s: a deadlock in mqttsink?");
    g_usleep (1000);
  }
  churner.join ();
  _stop_log_capture (removed);

  EXPECT_EQ (failures.load (), 0);
  EXPECT_EQ (GstMqttTestHelper::getInstance ().getSendCount (), count);
  EXPECT_GT (churn_rounds.load (), 1);
  EXPECT_EQ (GstMqttTestHelper::getInstance ().getLastTopic ().rfind ("churn/topic/", 0), 0U)
      << GstMqttTestHelper::getInstance ().getLastTopic ();
  EXPECT_EQ (captured_ntp_hnum, 2U);
  EXPECT_TRUE (captured_ntp_terminated);
#ifndef GST_DISABLE_GST_DEBUG
  EXPECT_GT (log_capture_count, count);
#endif

  gst_harness_teardown (h);
}

/**
 * @brief Keep switching the debug property of @a sink on and off until churn_stop is set
 */
static void
_churn_debug_property (GstElement *sink)
{
  gboolean debug = FALSE;

  while (!churn_stop.load ()) {
    debug = !debug;
    g_object_set (sink, "debug", debug, NULL);
    churn_rounds++;
    g_usleep (10);
  }
}

#ifndef GST_DISABLE_GST_DEBUG
/**
 * @brief Push a buffer with the debug property set to @a debug
 * @return the number of messages mqttsink logged for it
 */
static gint
_count_logs_of_push (GstHarness *h, gboolean debug)
{
  guint removed;

  g_object_set (h->element, "debug", debug, NULL);
  removed = _start_log_capture ();
  EXPECT_EQ (gst_harness_push (h, gst_harness_create_buffer (h, 64)), GST_FLOW_OK);
  _stop_log_capture (removed);

  return log_capture_count;
}
#endif

/**
 * @brief Test streaming while another thread keeps switching the debug property, and the last value taking effect
 */
TEST (testMqttSinkWithHelper, debugChangedWhileStreaming)
{
  const int count = 400;
  GstHarness *h = gst_harness_new ("mqttsink");
  std::atomic<int> failures (0);

  ASSERT_TRUE (h != NULL);
  GstMqttTestHelper::getInstance ().initFailFlags ();
  GstMqttTestHelper::getInstance ().resetSendRecord ();

  churn_stop = false;
  churn_rounds = 0;
  std::thread churner (_churn_debug_property, h->element);
  for (int waited = 0; churn_rounds.load () == 0; waited++) {
    if (waited >= 30000)
      g_error ("the debug property was not set within 30 s: a deadlock in mqttsink?");
    g_usleep (1000);
  }

  push_progress = 0;
  std::thread pusher (_push_buffers, h, count, &failures);
  _wait_pushes_or_abort (30);
  pusher.join ();
  churn_stop = true;
  churner.join ();

  EXPECT_EQ (failures.load (), 0);
  EXPECT_EQ (GstMqttTestHelper::getInstance ().getSendCount (), count);
  EXPECT_GT (churn_rounds.load (), 1);
#ifndef GST_DISABLE_GST_DEBUG
  gint quiet = _count_logs_of_push (h, FALSE);
  EXPECT_EQ (_count_logs_of_push (h, TRUE), quiet + 1);
#endif

  gst_harness_teardown (h);
}

/**
 * @brief Test mqttsink's default pub-topic surviving a stop/start cycle without a double free (E5)
 */
TEST (testMqttSink, defaultPubTopic)
{
  GstHarness *h = gst_harness_new ("mqttsink");
  GstStateChangeReturn sret;
  gchar *client_id = NULL;
  gchar *expected;
  gchar *topic1 = NULL;
  gchar *topic2 = NULL;

  ASSERT_TRUE (h != NULL);
  GstMqttTestHelper::getInstance ().initFailFlags ();

  g_object_get (h->element, "client-id", &client_id, NULL);
  g_object_get (h->element, "pub-topic", &topic1, NULL);
  expected = g_strdup_printf ("%s/topic", client_id);
  EXPECT_STREQ (topic1, expected);

  sret = gst_element_set_state (h->element, GST_STATE_NULL);
  EXPECT_NE (sret, GST_STATE_CHANGE_FAILURE);
  sret = gst_element_set_state (h->element, GST_STATE_PLAYING);
  EXPECT_NE (sret, GST_STATE_CHANGE_FAILURE);
  gst_element_get_state (h->element, NULL, NULL, GST_CLOCK_TIME_NONE);

  g_object_get (h->element, "pub-topic", &topic2, NULL);
  EXPECT_STREQ (topic2, expected);

  g_free (client_id);
  g_free (expected);
  g_free (topic1);
  g_free (topic2);

  gst_harness_teardown (h);
}

/**
 * @brief Test mqttsink keeping a pub-topic set before start instead of generating the default one
 */
TEST (testMqttSink, userPubTopicKept)
{
  GstElement *sink = gst_element_factory_make ("mqttsink", NULL);
  GstHarness *h;
  gchar *topic = NULL;

  ASSERT_TRUE (sink != NULL);
  gst_object_ref_sink (sink);
  g_object_set (sink, "pub-topic", "mytopic", NULL);

  GstMqttTestHelper::getInstance ().initFailFlags ();
  h = gst_harness_new_with_element (sink, "sink", NULL);
  gst_object_unref (sink);
  ASSERT_TRUE (h != NULL);

  g_object_get (h->element, "pub-topic", &topic, NULL);
  EXPECT_STREQ (topic, "mytopic");
  g_free (topic);

  gst_harness_teardown (h);
}

/**
 * @brief Start a harness on a new mqttsink with the given client-id and pub-topic (NULL: not set), and push a buffer
 */
static GstHarness *
_harness_sink_with_ids (const gchar *client_id, const gchar *pub_topic)
{
  GstElement *sink = gst_element_factory_make ("mqttsink", NULL);
  GstMqttTestHelper &helper = GstMqttTestHelper::getInstance ();
  GstHarness *h;

  if (sink == NULL)
    return NULL;
  gst_object_ref_sink (sink);
  g_object_set (sink, "client-id", client_id, NULL);
  if (pub_topic)
    g_object_set (sink, "pub-topic", pub_topic, NULL);

  helper.initFailFlags ();
  helper.resetCreateRecord ();
  helper.resetSendRecord ();
  h = gst_harness_new_with_element (sink, "sink", NULL);
  gst_object_unref (sink);
  if (h == NULL)
    return NULL;

  EXPECT_EQ (gst_harness_push (h, gst_harness_create_buffer (h, 4)), GST_FLOW_OK);
  return h;
}

/**
 * @brief Test a fixed client-id reaching MQTTAsync_create () and making the default pub-topic
 */
TEST (testMqttSinkWithHelper, fixedClientIdDefaultPubTopic)
{
  GstMqttTestHelper &helper = GstMqttTestHelper::getInstance ();
  GstHarness *h = _harness_sink_with_ids ("fixed", NULL);
  gchar *topic = NULL;

  ASSERT_TRUE (h != NULL);
  EXPECT_STREQ (helper.getLastClientId ().c_str (), "fixed");
  EXPECT_EQ (helper.getSendCount (), 1);
  EXPECT_STREQ (helper.getLastTopic ().c_str (), "fixed/topic");
  g_object_get (h->element, "pub-topic", &topic, NULL);
  EXPECT_STREQ (topic, "fixed/topic");
  g_free (topic);

  gst_harness_teardown (h);
}

/**
 * @brief Test an explicit pub-topic not being derived from a fixed client-id
 */
TEST (testMqttSinkWithHelper, fixedClientIdUserPubTopic)
{
  GstMqttTestHelper &helper = GstMqttTestHelper::getInstance ();
  GstHarness *h = _harness_sink_with_ids ("fixed", "mytopic");

  ASSERT_TRUE (h != NULL);
  EXPECT_STREQ (helper.getLastClientId ().c_str (), "fixed");
  EXPECT_EQ (helper.getSendCount (), 1);
  EXPECT_STREQ (helper.getLastTopic ().c_str (), "mytopic");

  gst_harness_teardown (h);
}

/**
 * @brief A helper function for the generation of a dummy MQTT message
 */
static void
_gen_dummy_mqtt_msg (MQTTAsync_message *msg, GstMQTTMessageHdr *hdr, const gsize len_buf)
{
  gboolean mapped;
  GstBuffer *buf;
  GstMemory *mem;
  GstMapInfo map;

  buf = gst_buffer_new_allocate (NULL, len_buf, NULL);
  ASSERT_FALSE (buf == NULL);

  mem = gst_buffer_get_all_memory (buf);
  ASSERT_FALSE (mem == NULL);

  mapped = gst_memory_map (mem, &map, GST_MAP_READ);
  ASSERT_EQ (mapped, TRUE);

  memcpy (msg->payload, hdr, GST_MQTT_LEN_MSG_HDR);
  memcpy (&((guint8 *) msg->payload)[GST_MQTT_LEN_MSG_HDR], map.data, len_buf);

  gst_memory_unmap (mem, &map);
  gst_memory_unref (mem);
  gst_buffer_unref (buf);
}

/**
 * @brief Test mqttsrc using a proper pipeline description #1
 */
TEST (testMqttSrcWithHelper, srcNormalLaunch0)
{
  const gsize len_buf = 1024;
  gchar *caps_str = g_strdup ("video/x-raw,width=640,height=320,format=RGB");
  gchar *topic_name = g_strdup ("test_topic");
  gchar *str_pipeline
      = g_strdup_printf ("mqttsrc sub-topic=%s debug=true is-live=true num-buffers=%d "
                         "sub-timeout=%" G_GINT64_FORMAT " ! "
                         "capsfilter caps=%s ! videoconvert ! videoscale ! fakesink",
          topic_name, 1, G_TIME_SPAN_MINUTE, caps_str);
  GError *err = NULL;
  GstElement *pipeline;
  GstStateChangeReturn ret;
  GstState cur_state;
  GstMQTTMessageHdr hdr;
  MQTTAsync_message *msg;
  std::future<int> ma_ret;
  std::string err_msg;
  bool err_flag = false;

  pipeline = gst_parse_launch (str_pipeline, &err);
  g_free (str_pipeline);
  if ((!pipeline) || (err)) {
    err_flag = true;
    err_msg = std::string ("Failed to launch the given pipeline");
    goto free_strs;
  }
  GstMqttTestHelper::getInstance ().initFailFlags ();

  msg = (MQTTAsync_message *) g_try_malloc0 (sizeof (*msg));
  if (!msg) {
    err_flag = true;
    err_msg = std::string ("Failed to allocate a MQTTAsync_message");
    goto free_strs;
  }

  _set_ts_gst_mqtt_message_hdr (pipeline, &hdr, GST_SECOND, 500 * GST_MSECOND);
  ret = gst_element_set_state (pipeline, GST_STATE_PAUSED);
  EXPECT_NE (ret, GST_STATE_CHANGE_FAILURE);

  ret = gst_element_get_state (pipeline, &cur_state, NULL, GST_CLOCK_TIME_NONE);
  EXPECT_EQ (ret, GST_STATE_CHANGE_NO_PREROLL);
  EXPECT_EQ (cur_state, GST_STATE_PAUSED);

  memset (hdr.gst_caps_str, '\0', GST_MQTT_MAX_LEN_GST_CAPS_STR);
  memcpy (hdr.gst_caps_str, caps_str,
      MIN (strlen (caps_str), GST_MQTT_MAX_LEN_GST_CAPS_STR - 1));
  hdr.num_mems = 1;
  hdr.size_mems[0] = len_buf;

  msg->payloadlen = GST_MQTT_LEN_MSG_HDR + len_buf;
  msg->payload = (MQTTAsync_message *) g_try_malloc0 (msg->payloadlen);
  if (!msg->payload) {
    err_flag = true;
    err_msg = std::string ("Failed to allocate buffer for MQTT message payload");
    goto free_msg_buf;
  }

  ret = gst_element_set_state (pipeline, GST_STATE_PLAYING);
  EXPECT_NE (ret, GST_STATE_CHANGE_FAILURE);

  _gen_dummy_mqtt_msg (msg, &hdr, len_buf);

  ma_ret = std::async (std::launch::async,
      GstMqttTestHelper::getInstance ().getCbMessageArrived (),
      GstMqttTestHelper::getInstance ().getContext (), topic_name, 0, msg);
  EXPECT_TRUE (ma_ret.get ());

  ret = gst_element_get_state (pipeline, &cur_state, NULL, GST_CLOCK_TIME_NONE);
  EXPECT_EQ (ret, GST_STATE_CHANGE_SUCCESS);
  EXPECT_EQ (cur_state, GST_STATE_PLAYING);

  ret = gst_element_set_state (pipeline, GST_STATE_NULL);
  EXPECT_NE (ret, GST_STATE_CHANGE_FAILURE);

  ret = gst_element_get_state (pipeline, &cur_state, NULL, GST_CLOCK_TIME_NONE);
  EXPECT_EQ (ret, GST_STATE_CHANGE_SUCCESS);
  gst_object_unref (pipeline);

  g_free (msg->payload);
free_msg_buf:
  g_free (msg);
free_strs:
  g_free (caps_str);
  g_free (topic_name);

  if (err_flag)
    FAIL () << err_msg;
}

/**
 * @brief Test mqttsrc using a proper pipeline description #2 (dynamically re-negotiating GstCaps)
 */
TEST (testMqttSrcWithHelper, srcNormalLaunch1)
{
  const gsize len_buf = 1024;
  gchar *caps_str = g_strdup ("video/x-raw,width=640,height=320,format=RGB");
  gchar *topic_name = g_strdup ("test_topic");
  gchar *str_pipeline
      = g_strdup_printf ("mqttsrc sub-topic=%s debug=true is-live=true num-buffers=%d "
                         "sub-timeout=%" G_GINT64_FORMAT " ! "
                         "capsfilter caps=%s ! videoconvert ! videoscale ! fakesink",
          topic_name, 2, G_TIME_SPAN_MINUTE, caps_str);
  GError *err = NULL;
  GstElement *pipeline;
  GstStateChangeReturn ret;
  GstState cur_state;
  GstMQTTMessageHdr hdr;
  MQTTAsync_message *msg;
  std::future<int> ma_ret;
  std::string err_msg;
  bool err_flag = false;

  pipeline = gst_parse_launch (str_pipeline, &err);
  g_free (str_pipeline);
  if ((!pipeline) || (err)) {
    err_flag = true;
    err_msg = std::string ("Failed to launch the given pipeline");
    goto free_strs;
  }
  GstMqttTestHelper::getInstance ().initFailFlags ();

  msg = (MQTTAsync_message *) g_try_malloc0 (sizeof (*msg));
  if (!msg) {
    err_msg = std::string ("Failed to allocate a MQTTAsync_message");
    goto free_strs;
  }

  _set_ts_gst_mqtt_message_hdr (pipeline, &hdr, GST_SECOND, 500 * GST_MSECOND);
  ret = gst_element_set_state (pipeline, GST_STATE_PAUSED);
  EXPECT_NE (ret, GST_STATE_CHANGE_FAILURE);

  ret = gst_element_get_state (pipeline, &cur_state, NULL, GST_CLOCK_TIME_NONE);
  EXPECT_EQ (ret, GST_STATE_CHANGE_NO_PREROLL);
  EXPECT_EQ (cur_state, GST_STATE_PAUSED);

  memset (hdr.gst_caps_str, '\0', GST_MQTT_MAX_LEN_GST_CAPS_STR);
  memcpy (hdr.gst_caps_str, caps_str,
      MIN (strlen (caps_str), GST_MQTT_MAX_LEN_GST_CAPS_STR - 1));
  hdr.num_mems = 1;
  hdr.size_mems[0] = len_buf;

  msg->payloadlen = GST_MQTT_LEN_MSG_HDR + len_buf;
  msg->payload = g_try_malloc0 (msg->payloadlen);
  if (!msg->payload) {
    err_msg = std::string ("Failed to allocate buffer for MQTT message payload");
    err_flag = true;
    goto free_msg_buf;
  }

  ret = gst_element_set_state (pipeline, GST_STATE_PLAYING);
  EXPECT_NE (ret, GST_STATE_CHANGE_FAILURE);

  _gen_dummy_mqtt_msg (msg, &hdr, len_buf);

  ma_ret = std::async (std::launch::async,
      GstMqttTestHelper::getInstance ().getCbMessageArrived (),
      GstMqttTestHelper::getInstance ().getContext (), topic_name, 0, msg);
  EXPECT_TRUE (ma_ret.get ());

  ret = gst_element_get_state (pipeline, &cur_state, NULL, GST_CLOCK_TIME_NONE);
  EXPECT_EQ (ret, GST_STATE_CHANGE_SUCCESS);
  EXPECT_EQ (cur_state, GST_STATE_PLAYING);

  /** Changing caps while the pipeline is in the GST_STATE_PLAYING state */
  g_free (caps_str);
  caps_str = g_strdup ("video/x-raw,width=320,height=160,format=YUY2");
  memset (hdr.gst_caps_str, '\0', GST_MQTT_MAX_LEN_GST_CAPS_STR);
  memcpy (hdr.gst_caps_str, caps_str,
      MIN (strlen (caps_str), GST_MQTT_MAX_LEN_GST_CAPS_STR - 1));
  memcpy (msg->payload, &hdr, GST_MQTT_LEN_MSG_HDR);

  ma_ret = std::async (std::launch::async,
      GstMqttTestHelper::getInstance ().getCbMessageArrived (),
      GstMqttTestHelper::getInstance ().getContext (), topic_name, 0, msg);
  EXPECT_TRUE (ma_ret.get ());

  ret = gst_element_set_state (pipeline, GST_STATE_NULL);
  EXPECT_NE (ret, GST_STATE_CHANGE_FAILURE);

  ret = gst_element_get_state (pipeline, &cur_state, NULL, GST_CLOCK_TIME_NONE);
  EXPECT_EQ (ret, GST_STATE_CHANGE_SUCCESS);
  gst_object_unref (pipeline);

  g_free (msg->payload);
free_msg_buf:
  g_free (msg);
free_strs:
  g_free (caps_str);
  g_free (topic_name);

  if (err_flag)
    FAIL () << err_msg;
}

/**
 * @brief Fail test case for mqttsrc #0 (MQTTAsync_subscribe failure case)
 */
TEST (testMqttSrcWithHelper, srcNormalLaunch0_n)
{
  const gsize len_buf = 1024;
  gchar *caps_str = g_strdup ("video/x-raw,width=640,height=320,format=RGB");
  gchar *topic_name = g_strdup ("test_topic");
  gchar *str_pipeline
      = g_strdup_printf ("mqttsrc sub-topic=%s debug=true is-live=true num-buffers=%d "
                         "sub-timeout=%" G_GINT64_FORMAT " ! "
                         "capsfilter caps=%s ! videoconvert ! videoscale ! fakesink",
          topic_name, 1, G_TIME_SPAN_MINUTE, caps_str);
  GError *err = NULL;
  GstElement *pipeline;
  GstStateChangeReturn ret;
  GstState cur_state;
  GstMQTTMessageHdr hdr;
  MQTTAsync_message *msg;
  std::future<int> ma_ret;
  std::string err_msg;
  bool err_flag = false;

  pipeline = gst_parse_launch (str_pipeline, &err);
  g_free (str_pipeline);
  if ((!pipeline) || (err)) {
    err_flag = true;
    err_msg = std::string ("Failed to launch the given pipeline");
    goto free_strs;
  }

  GstMqttTestHelper::getInstance ().initFailFlags ();
  GstMqttTestHelper::getInstance ().setFailSubscribe (TRUE);

  msg = (MQTTAsync_message *) g_try_malloc0 (sizeof (*msg));
  if (!msg) {
    err_msg = std::string ("Failed to allocate a MQTTAsync_message");
    goto free_strs;
  }

  _set_ts_gst_mqtt_message_hdr (pipeline, &hdr, GST_SECOND, 500 * GST_MSECOND);
  ret = gst_element_set_state (pipeline, GST_STATE_PAUSED);
  EXPECT_NE (ret, GST_STATE_CHANGE_FAILURE);

  ret = gst_element_get_state (pipeline, &cur_state, NULL, GST_CLOCK_TIME_NONE);
  EXPECT_EQ (ret, GST_STATE_CHANGE_NO_PREROLL);
  EXPECT_EQ (cur_state, GST_STATE_PAUSED);

  memset (hdr.gst_caps_str, '\0', GST_MQTT_MAX_LEN_GST_CAPS_STR);
  memcpy (hdr.gst_caps_str, caps_str,
      MIN (strlen (caps_str), GST_MQTT_MAX_LEN_GST_CAPS_STR - 1));
  hdr.num_mems = 1;
  hdr.size_mems[0] = len_buf;

  msg->payloadlen = GST_MQTT_LEN_MSG_HDR + len_buf;
  msg->payload = (MQTTAsync_message *) g_try_malloc0 (msg->payloadlen);
  if (!msg->payload) {
    err_msg = std::string ("Failed to allocate buffer for MQTT message payload");
    err_flag = true;
    goto free_msg_buf;
  }

  ret = gst_element_set_state (pipeline, GST_STATE_PLAYING);
  EXPECT_NE (ret, GST_STATE_CHANGE_FAILURE);

  _gen_dummy_mqtt_msg (msg, &hdr, len_buf);

  ma_ret = std::async (std::launch::async,
      GstMqttTestHelper::getInstance ().getCbMessageArrived (),
      GstMqttTestHelper::getInstance ().getContext (), topic_name, 0, msg);
  EXPECT_TRUE (ma_ret.get ());

  ret = gst_element_get_state (pipeline, &cur_state, NULL, GST_CLOCK_TIME_NONE);
  EXPECT_EQ (ret, GST_STATE_CHANGE_FAILURE);
  EXPECT_EQ (cur_state, GST_STATE_PAUSED);

  ret = gst_element_set_state (pipeline, GST_STATE_NULL);
  EXPECT_NE (ret, GST_STATE_CHANGE_FAILURE);

  ret = gst_element_get_state (pipeline, &cur_state, NULL, GST_CLOCK_TIME_NONE);
  EXPECT_EQ (ret, GST_STATE_CHANGE_SUCCESS);
  GstMqttTestHelper::getInstance ().setFailSubscribe (FALSE);
  gst_object_unref (pipeline);

  g_free (msg->payload);
free_msg_buf:
  g_free (msg);
free_strs:
  g_free (caps_str);
  g_free (topic_name);

  if (err_flag)
    FAIL () << err_msg;
}

/**
 * @brief Fail test case for mqttsrc #1 (MQTTAsync_disconnect failure case)
 */
TEST (testMqttSrcWithHelper, srcNormalLaunch1_n)
{
  const gsize len_buf = 1024;
  gchar *caps_str = g_strdup ("video/x-raw,width=640,height=320,format=RGB");
  gchar *topic_name = g_strdup ("test_topic");
  gchar *str_pipeline
      = g_strdup_printf ("mqttsrc sub-topic=%s debug=true is-live=true num-buffers=%d "
                         "sub-timeout=%" G_GINT64_FORMAT " ! "
                         "capsfilter caps=%s ! videoconvert ! videoscale ! fakesink",
          topic_name, 1, G_TIME_SPAN_MINUTE, caps_str);
  GError *err = NULL;
  GstElement *pipeline;
  GstStateChangeReturn ret;
  GstState cur_state;
  GstMQTTMessageHdr hdr;
  MQTTAsync_message *msg;
  std::future<int> ma_ret;
  std::string err_msg;
  bool err_flag = false;

  pipeline = gst_parse_launch (str_pipeline, &err);
  g_free (str_pipeline);
  if ((!pipeline) || (err)) {
    err_flag = true;
    err_msg = std::string ("Failed to launch the given pipeline");
    goto free_strs;
  }

  GstMqttTestHelper::getInstance ().initFailFlags ();
  GstMqttTestHelper::getInstance ().setFailDisconnect (TRUE);

  msg = (MQTTAsync_message *) g_try_malloc0 (sizeof (*msg));
  if (!msg) {
    err_msg = std::string ("Failed to allocate a MQTTAsync_message");
    goto free_strs;
  }

  _set_ts_gst_mqtt_message_hdr (pipeline, &hdr, GST_SECOND, 500 * GST_MSECOND);
  ret = gst_element_set_state (pipeline, GST_STATE_PAUSED);
  EXPECT_NE (ret, GST_STATE_CHANGE_FAILURE);

  ret = gst_element_get_state (pipeline, &cur_state, NULL, GST_CLOCK_TIME_NONE);
  EXPECT_EQ (ret, GST_STATE_CHANGE_NO_PREROLL);
  EXPECT_EQ (cur_state, GST_STATE_PAUSED);

  memset (hdr.gst_caps_str, '\0', GST_MQTT_MAX_LEN_GST_CAPS_STR);
  memcpy (hdr.gst_caps_str, caps_str,
      MIN (strlen (caps_str), GST_MQTT_MAX_LEN_GST_CAPS_STR - 1));
  hdr.num_mems = 1;
  hdr.size_mems[0] = len_buf;

  msg->payloadlen = GST_MQTT_LEN_MSG_HDR + len_buf;
  msg->payload = (MQTTAsync_message *) g_try_malloc0 (msg->payloadlen);
  if (!msg->payload) {
    err_msg = std::string ("Failed to allocate buffer for MQTT message payload");
    err_flag = true;
    goto free_msg_buf;
  }

  ret = gst_element_set_state (pipeline, GST_STATE_PLAYING);
  EXPECT_NE (ret, GST_STATE_CHANGE_FAILURE);

  _gen_dummy_mqtt_msg (msg, &hdr, len_buf);

  ma_ret = std::async (std::launch::async,
      GstMqttTestHelper::getInstance ().getCbMessageArrived (),
      GstMqttTestHelper::getInstance ().getContext (), topic_name, 0, msg);
  EXPECT_TRUE (ma_ret.get ());

  ret = gst_element_get_state (pipeline, &cur_state, NULL, GST_CLOCK_TIME_NONE);
  EXPECT_EQ (ret, GST_STATE_CHANGE_SUCCESS);
  EXPECT_EQ (cur_state, GST_STATE_PLAYING);

  GstMqttTestHelper::getInstance ().setFailDisconnect (FALSE);

  ret = gst_element_set_state (pipeline, GST_STATE_NULL);
  EXPECT_NE (ret, GST_STATE_CHANGE_FAILURE);

  ret = gst_element_get_state (pipeline, &cur_state, NULL, GST_CLOCK_TIME_NONE);
  EXPECT_EQ (ret, GST_STATE_CHANGE_SUCCESS);
  gst_object_unref (pipeline);

  g_free (msg->payload);
free_msg_buf:
  g_free (msg);
free_strs:
  g_free (caps_str);
  g_free (topic_name);

  if (err_flag)
    FAIL () << err_msg;
}

/**
 * @brief Test mqttsrc shutting down when MQTTAsync_unsubscribe () fails
 */
TEST (testMqttSrcWithHelper, srcNormalLaunch2)
{
  const gsize len_buf = 1024;
  gchar *caps_str = g_strdup ("video/x-raw,width=640,height=320,format=RGB");
  gchar *topic_name = g_strdup ("test_topic");
  gchar *str_pipeline
      = g_strdup_printf ("mqttsrc sub-topic=%s debug=true is-live=true num-buffers=%d "
                         "sub-timeout=%" G_GINT64_FORMAT " ! "
                         "capsfilter caps=%s ! videoconvert ! videoscale ! fakesink",
          topic_name, 1, G_TIME_SPAN_MINUTE, caps_str);
  GError *err = NULL;
  GstElement *pipeline;
  GstStateChangeReturn ret;
  GstState cur_state;
  GstMQTTMessageHdr hdr;
  MQTTAsync_message *msg;
  std::future<int> ma_ret;
  std::string err_msg;
  bool err_flag = false;

  pipeline = gst_parse_launch (str_pipeline, &err);
  g_free (str_pipeline);
  if ((!pipeline) || (err)) {
    err_flag = true;
    err_msg = std::string ("Failed to launch the given pipeline");
    goto free_strs;
  }

  GstMqttTestHelper::getInstance ().initFailFlags ();
  GstMqttTestHelper::getInstance ().setFailUnsubscribe (TRUE);
  GstMqttTestHelper::getInstance ().resetUnsubscribeRecord ();

  msg = (MQTTAsync_message *) g_try_malloc0 (sizeof (*msg));
  if (!msg) {
    err_msg = std::string ("Failed to allocate a MQTTAsync_message");
    goto free_strs;
  }

  _set_ts_gst_mqtt_message_hdr (pipeline, &hdr, GST_SECOND, 500 * GST_MSECOND);
  ret = gst_element_set_state (pipeline, GST_STATE_PAUSED);
  EXPECT_NE (ret, GST_STATE_CHANGE_FAILURE);

  ret = gst_element_get_state (pipeline, &cur_state, NULL, GST_CLOCK_TIME_NONE);
  EXPECT_EQ (ret, GST_STATE_CHANGE_NO_PREROLL);
  EXPECT_EQ (cur_state, GST_STATE_PAUSED);

  memset (hdr.gst_caps_str, '\0', GST_MQTT_MAX_LEN_GST_CAPS_STR);
  memcpy (hdr.gst_caps_str, caps_str,
      MIN (strlen (caps_str), GST_MQTT_MAX_LEN_GST_CAPS_STR - 1));
  hdr.num_mems = 1;
  hdr.size_mems[0] = len_buf;

  msg->payloadlen = GST_MQTT_LEN_MSG_HDR + len_buf;
  msg->payload = (MQTTAsync_message *) g_try_malloc0 (msg->payloadlen);
  if (!msg->payload) {
    err_msg = std::string ("Failed to allocate buffer for MQTT message payload");
    err_flag = true;
    goto free_msg_buf;
  }

  ret = gst_element_set_state (pipeline, GST_STATE_PLAYING);
  EXPECT_NE (ret, GST_STATE_CHANGE_FAILURE);

  _gen_dummy_mqtt_msg (msg, &hdr, len_buf);

  ma_ret = std::async (std::launch::async,
      GstMqttTestHelper::getInstance ().getCbMessageArrived (),
      GstMqttTestHelper::getInstance ().getContext (), topic_name, 0, msg);
  EXPECT_TRUE (ma_ret.get ());

  ret = gst_element_get_state (pipeline, &cur_state, NULL, GST_CLOCK_TIME_NONE);
  EXPECT_EQ (ret, GST_STATE_CHANGE_SUCCESS);
  EXPECT_EQ (cur_state, GST_STATE_PLAYING);

  /* PLAYING_TO_PAUSED fails to unsubscribe; the shutdown still completes */
  ret = gst_element_set_state (pipeline, GST_STATE_NULL);
  EXPECT_NE (ret, GST_STATE_CHANGE_FAILURE);

  ret = gst_element_get_state (pipeline, &cur_state, NULL, GST_CLOCK_TIME_NONE);
  EXPECT_EQ (ret, GST_STATE_CHANGE_SUCCESS);
  EXPECT_STREQ (GstMqttTestHelper::getInstance ().getLastUnsubscribeTopic ().c_str (), topic_name);
  GstMqttTestHelper::getInstance ().setFailUnsubscribe (FALSE);
  gst_object_unref (pipeline);

  g_free (msg->payload);
free_msg_buf:
  g_free (msg);
free_strs:
  g_free (caps_str);
  g_free (topic_name);

  if (err_flag)
    FAIL () << err_msg;
}

/** The memory sizes of the buffer sent from mqttsink to mqttsrc */
static const gsize round_trip_sizes[] = { 24, 40 };

/** The timestamps of the buffer sent from mqttsink to mqttsrc */
static const GstClockTime round_trip_pts = 100 * GST_MSECOND;
static const GstClockTime round_trip_dts = 50 * GST_MSECOND;
static const GstClockTime round_trip_duration = 33 * GST_MSECOND;

/**
 * @brief A mqttsrc pipeline receiving what mqttsink sent, and the buffers its fakesink got
 */
struct round_trip_src {
  GstElement *pipeline;
  GstElement *src;
  MQTTAsync_messageArrived *ma;
  void *ctx;
  GMutex lock;
  std::vector<GstBuffer *> received;
};

/**
 * @brief A fakesink handoff callback keeping a reference to each buffer it renders
 */
static void
_round_trip_handoff (GstElement *, GstBuffer *buf, GstPad *, gpointer user_data)
{
  round_trip_src *rt = static_cast<round_trip_src *> (user_data);

  g_mutex_lock (&rt->lock);
  rt->received.push_back (gst_buffer_ref (buf));
  g_mutex_unlock (&rt->lock);
}

/**
 * @brief Start a mqttsrc pipeline that ends after one buffer, and keep its message callback
 * @note A live mqttsrc syncs on its buffer times, so GstBaseSrc offsets its first buffer to the
 *       running time and hides the epoch mapping: mqttsrc is not live here. The capsfilter is
 *       there because mqttsrc leaves its pad without caps when the peer accepts any caps
 *       (#5228): drop it once that is fixed.
 */
static bool
_start_round_trip_src (round_trip_src *rt, const gchar *topic)
{
  gchar *str_pipeline = g_strdup_printf (
      "mqttsrc name=src sub-topic=%s is-live=false num-buffers=1 "
      "sub-timeout=%" G_GINT64_FORMAT " ! capsfilter caps=application/octet-stream ! "
      "fakesink name=sink sync=false signal-handoffs=true",
      topic, G_TIME_SPAN_MINUTE);
  GstElement *sink;
  GstState state;

  g_mutex_init (&rt->lock);
  rt->pipeline = gst_parse_launch (str_pipeline, NULL);
  g_free (str_pipeline);
  if (!rt->pipeline)
    return false;

  rt->src = gst_bin_get_by_name (GST_BIN (rt->pipeline), "src");
  sink = gst_bin_get_by_name (GST_BIN (rt->pipeline), "sink");
  g_signal_connect (sink, "handoff", G_CALLBACK (_round_trip_handoff), rt);
  gst_object_unref (sink);

  GstMqttTestHelper::getInstance ().initFailFlags ();
  if (gst_element_set_state (rt->pipeline, GST_STATE_PLAYING) == GST_STATE_CHANGE_FAILURE)
    return false;
  if (gst_element_get_state (rt->src, &state, NULL, 10 * GST_SECOND) != GST_STATE_CHANGE_SUCCESS
      || state != GST_STATE_PLAYING)
    return false;

  /** mqttsink replaces the callbacks registered in the helper when it starts */
  rt->ma = GstMqttTestHelper::getInstance ().getCbMessageArrived ();
  rt->ctx = GstMqttTestHelper::getInstance ().getContext ();

  return rt->ma != nullptr && rt->ctx == rt->src;
}

/**
 * @brief Wait for the end of the stream of a round-trip mqttsrc pipeline
 */
static bool
_wait_round_trip_eos (round_trip_src *rt)
{
  GstBus *bus = gst_element_get_bus (rt->pipeline);
  GstMessage *msg = gst_bus_timed_pop_filtered (bus, 30 * GST_SECOND,
      (GstMessageType) (GST_MESSAGE_EOS | GST_MESSAGE_ERROR));
  bool eos = msg && GST_MESSAGE_TYPE (msg) == GST_MESSAGE_EOS;

  if (msg)
    gst_message_unref (msg);
  gst_object_unref (bus);

  return eos;
}

/**
 * @brief Stop a round-trip mqttsrc pipeline and drop the buffers it received
 */
static void
_stop_round_trip_src (round_trip_src *rt)
{
  if (rt->pipeline) {
    gst_element_set_state (rt->pipeline, GST_STATE_NULL);
    gst_element_get_state (rt->pipeline, NULL, NULL, GST_CLOCK_TIME_NONE);
  }
  for (GstBuffer *buf : rt->received)
    gst_buffer_unref (buf);
  rt->received.clear ();
  if (rt->src)
    gst_object_unref (rt->src);
  if (rt->pipeline)
    gst_object_unref (rt->pipeline);
  g_mutex_clear (&rt->lock);
}

/**
 * @brief Make caps whose string takes the whole caps field of the message header but its terminator
 */
static GstCaps *
_new_longest_header_caps (void)
{
  GstCaps *caps = gst_caps_new_simple (
      "application/octet-stream", "pad", G_TYPE_STRING, "a", NULL);
  gchar *str = gst_caps_to_string (caps);
  std::string pad (GST_MQTT_MAX_LEN_GST_CAPS_STR - strlen (str), 'a');

  g_free (str);
  gst_caps_unref (caps);

  return gst_caps_new_simple (
      "application/octet-stream", "pad", G_TYPE_STRING, pad.c_str (), NULL);
}

/**
 * @brief Publish one two-memory buffer with mqttsink and return the payload it gave MQTTAsync_send ()
 */
static std::vector<guint8>
_publish_round_trip_buffer (GstCaps *caps)
{
  GstHarness *h = gst_harness_new ("mqttsink");
  std::vector<guint8> payload;
  GstBuffer *in_buf;
  guint i;

  GstMqttTestHelper::getInstance ().resetSendRecord ();
  gst_harness_set_src_caps (h, gst_caps_ref (caps));

  in_buf = gst_buffer_new ();
  for (i = 0; i < G_N_ELEMENTS (round_trip_sizes); ++i) {
    GstMemory *mem = gst_allocator_alloc (NULL, round_trip_sizes[i], NULL);
    GstMapInfo map;

    gst_memory_map (mem, &map, GST_MAP_WRITE);
    memset (map.data, 0xA0 + i, map.size);
    gst_memory_unmap (mem, &map);
    gst_buffer_append_memory (in_buf, mem);
  }
  GST_BUFFER_PTS (in_buf) = round_trip_pts;
  GST_BUFFER_DTS (in_buf) = round_trip_dts;
  GST_BUFFER_DURATION (in_buf) = round_trip_duration;

  if (gst_harness_push (h, in_buf) == GST_FLOW_OK
      && GstMqttTestHelper::getInstance ().getSendCount () == 1)
    payload = GstMqttTestHelper::getInstance ().getLastPayload ();

  gst_harness_teardown (h);

  return payload;
}

/**
 * @brief Hand a copy of @a payload to mqttsrc as a message arriving on @a topic
 * @return The message, to be freed by the caller after the pipeline is gone
 */
static MQTTAsync_message *
_deliver_round_trip_payload (
    round_trip_src *rt, gchar *topic, const std::vector<guint8> &payload)
{
  MQTTAsync_message init = MQTTAsync_message_initializer;
  MQTTAsync_message *msg = g_new (MQTTAsync_message, 1);

  *msg = init;
  msg->payloadlen = (int) payload.size ();
  msg->payload = g_malloc (payload.size ());
  memcpy (msg->payload, payload.data (), payload.size ());

  EXPECT_TRUE (rt->ma (rt->ctx, topic, 0, msg));

  return msg;
}

/**
 * @brief Free the messages of a round trip after its pipeline is gone
 */
static void
_free_round_trip_messages (std::vector<MQTTAsync_message *> &msgs)
{
  for (MQTTAsync_message *msg : msgs) {
    g_free (msg->payload);
    g_free (msg);
  }
  msgs.clear ();
}

/**
 * @brief Check that @a buf carries the memories mqttsink was given in _publish_round_trip_buffer ()
 */
static void
_expect_round_trip_memories (GstBuffer *buf)
{
  guint i;

  ASSERT_EQ (gst_buffer_n_memory (buf), G_N_ELEMENTS (round_trip_sizes));
  for (i = 0; i < G_N_ELEMENTS (round_trip_sizes); ++i) {
    GstMemory *mem = gst_buffer_peek_memory (buf, i);
    gsize mismatches = 0;
    GstMapInfo map;
    gsize j;

    ASSERT_TRUE (gst_memory_map (mem, &map, GST_MAP_READ));
    EXPECT_EQ (map.size, round_trip_sizes[i]);
    for (j = 0; j < map.size; ++j) {
      if (map.data[j] != (guint8) (0xA0 + i))
        mismatches++;
    }
    EXPECT_EQ (mismatches, 0U) << "memory " << i;
    gst_memory_unmap (mem, &map);
  }
}

/**
 * @brief Check that the srcpad of a round-trip mqttsrc took @a caps
 */
static void
_expect_round_trip_src_caps (round_trip_src *rt, GstCaps *caps)
{
  GstPad *srcpad = gst_element_get_static_pad (rt->src, "src");
  GstCaps *src_caps = gst_pad_get_current_caps (srcpad);

  gst_object_unref (srcpad);
  EXPECT_TRUE (src_caps != NULL && gst_caps_is_equal (src_caps, caps));
  if (src_caps)
    gst_caps_unref (src_caps);
}

/**
 * @brief Test mqttsrc decoding what mqttsink encoded: memories, caps and timestamps on the subscriber's clock
 */
TEST (testMqttSrcWithHelper, sinkToSrcRoundTrip)
{
  const gsize len_payload
      = GST_MQTT_LEN_MSG_HDR + round_trip_sizes[0] + round_trip_sizes[1];
  gchar *topic = g_strdup ("round_trip_topic");
  std::vector<MQTTAsync_message *> msgs;
  int released_messages = released_message_count;
  int released_topics = released_topic_count;
  GstCaps *caps = _new_longest_header_caps ();
  gchar *caps_str = gst_caps_to_string (caps);
  round_trip_src rt = {};
  std::vector<guint8> payload;
  GstBuffer *buf = NULL;
  GstMQTTMessageHdr hdr;
  GstClockTimeDiff epoch_gap;

  EXPECT_EQ (strlen (caps_str), (size_t) (GST_MQTT_MAX_LEN_GST_CAPS_STR - 1));
  g_free (caps_str);

  if (!_start_round_trip_src (&rt, topic)) {
    ADD_FAILURE () << "Failed to start the mqttsrc pipeline";
    goto stop;
  }

  payload = _publish_round_trip_buffer (caps);
  if (payload.size () != len_payload) {
    ADD_FAILURE () << "mqttsink sent " << payload.size () << " bytes";
    goto stop;
  }
  memcpy (&hdr, payload.data (), GST_MQTT_LEN_MSG_HDR);

  msgs.push_back (_deliver_round_trip_payload (&rt, topic, payload));
  EXPECT_TRUE (_wait_round_trip_eos (&rt));

  g_mutex_lock (&rt.lock);
  EXPECT_EQ (rt.received.size (), 1U);
  if (!rt.received.empty ())
    buf = rt.received[0];
  g_mutex_unlock (&rt.lock);
  if (!buf)
    goto stop;

  _expect_round_trip_memories (buf);

  _expect_round_trip_src_caps (&rt, caps);

  /** The publisher started after the subscriber, so its timestamps move forward */
  epoch_gap = hdr.base_time_epoch - GST_MQTT_SRC_CAST (rt.src)->base_time_epoch;
  EXPECT_GT (epoch_gap, 0);
  EXPECT_EQ (GST_BUFFER_PTS (buf), round_trip_pts + epoch_gap);
  EXPECT_EQ (GST_BUFFER_PTS (buf) - GST_BUFFER_DTS (buf), round_trip_pts - round_trip_dts);
  EXPECT_EQ (GST_BUFFER_DURATION (buf), round_trip_duration);

stop:
  _stop_round_trip_src (&rt);
  /** mqttsrc releases each message and topic name it was handed exactly once */
  EXPECT_EQ (released_message_count - released_messages, (int) msgs.size ());
  EXPECT_EQ (released_topic_count - released_topics, (int) msgs.size ());
  _free_round_trip_messages (msgs);
  gst_caps_unref (caps);
  g_free (topic);
}

/**
 * @brief Test mqttsrc dropping a message from mqttsink patched to declare too many memories, then taking the next one
 */
TEST (testMqttSrcWithHelper, sinkToSrcRoundTripTooManyMemories_n)
{
  const gsize len_payload
      = GST_MQTT_LEN_MSG_HDR + round_trip_sizes[0] + round_trip_sizes[1];
  gchar *topic = g_strdup ("round_trip_topic");
  std::vector<MQTTAsync_message *> msgs;
  int released_messages = released_message_count;
  int released_topics = released_topic_count;
  GstCaps *caps = gst_caps_from_string ("application/octet-stream");
  round_trip_src rt = {};
  std::vector<guint8> payload;
  std::vector<guint8> patched;
  GstMQTTMessageHdr hdr;
  guint i;

  if (!_start_round_trip_src (&rt, topic)) {
    ADD_FAILURE () << "Failed to start the mqttsrc pipeline";
    goto stop;
  }

  payload = _publish_round_trip_buffer (caps);
  if (payload.size () != len_payload) {
    ADD_FAILURE () << "mqttsink sent " << payload.size () << " bytes";
    goto stop;
  }
  patched = payload;
  memcpy (&hdr, patched.data (), GST_MQTT_LEN_MSG_HDR);
  hdr.num_mems = GST_MQTT_MAX_NUM_MEMS + 1;
  for (i = G_N_ELEMENTS (round_trip_sizes); i < GST_MQTT_MAX_NUM_MEMS; ++i)
    hdr.size_mems[i] = 0;
  /** The 17th size would be read from base_time_epoch: make it fit, so only the count refuses */
  hdr.base_time_epoch = 0;
  hdr.pts = GST_MQTT_SRC_CAST (rt.src)->base_time_epoch + round_trip_pts;
  memcpy (patched.data (), &hdr, GST_MQTT_LEN_MSG_HDR);

  msgs.push_back (_deliver_round_trip_payload (&rt, topic, patched));
  msgs.push_back (_deliver_round_trip_payload (&rt, topic, payload));
  EXPECT_TRUE (_wait_round_trip_eos (&rt));

  g_mutex_lock (&rt.lock);
  EXPECT_EQ (rt.received.size (), 1U);
  if (!rt.received.empty ())
    _expect_round_trip_memories (rt.received[0]);
  g_mutex_unlock (&rt.lock);
  _expect_round_trip_src_caps (&rt, caps);

stop:
  _stop_round_trip_src (&rt);
  /** mqttsrc releases each message and topic name it was handed exactly once */
  EXPECT_EQ (released_message_count - released_messages, (int) msgs.size ());
  EXPECT_EQ (released_topic_count - released_topics, (int) msgs.size ());
  _free_round_trip_messages (msgs);
  gst_caps_unref (caps);
  g_free (topic);
}

/** How a local NTP server stub answers each request */
enum ntp_stub_reply {
  NTP_STUB_SILENT,
  NTP_STUB_SHORT,
  NTP_STUB_FULL,
  NTP_STUB_DROP_FIRST
};

static const size_t NTP_PACKET_SIZE = 48;
static const uint32_t NTP_UNIX_EPOCH_DELTA = 2208988800U;

/**
 * @brief A UDP NTP server stub on 127.0.0.1 answering requests until it is destroyed
 */
class NtpServerStub
{
  public:
  /**
   * @brief Bind the stub to a free local port and start waiting for a request
   */
  NtpServerStub (ntp_stub_reply reply, uint32_t sec, uint32_t frac)
      : fd (-1), port (0), requests (0), stop (false)
  {
    struct sockaddr_in addr;
    socklen_t len = sizeof (addr);
    struct timeval tv = { 0, 100000 };

    fd = socket (AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    if (fd < 0)
      return;

    memset (&addr, 0, sizeof (addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl (INADDR_LOOPBACK);
    if (bind (fd, (struct sockaddr *) &addr, sizeof (addr)) < 0
        || getsockname (fd, (struct sockaddr *) &addr, &len) < 0
        || setsockopt (fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof (tv)) < 0) {
      close (fd);
      fd = -1;
      return;
    }
    port = ntohs (addr.sin_port);

    worker = std::thread (&NtpServerStub::serve, this, reply, sec, frac);
  }

  /**
   * @brief Stop the stub thread and close its socket
   */
  ~NtpServerStub ()
  {
    stop = true;
    if (worker.joinable ())
      worker.join ();
    if (fd >= 0)
      close (fd);
  }

  int fd;
  uint16_t port;
  std::atomic<int> requests;

  private:
  std::atomic<bool> stop;
  std::thread worker;

  /**
   * @brief Receive requests and answer each as configured
   */
  void serve (ntp_stub_reply reply, uint32_t sec, uint32_t frac)
  {
    while (!stop)
      serve_one (reply, sec, frac);
  }

  /**
   * @brief Receive one request, if any arrives in time, and answer it
   */
  void serve_one (ntp_stub_reply reply, uint32_t sec, uint32_t frac)
  {
    uint8_t pkt[NTP_PACKET_SIZE];
    struct sockaddr_in peer;
    socklen_t len = sizeof (peer);
    uint32_t be;
    ssize_t n;

    n = recvfrom (fd, pkt, sizeof (pkt), 0, (struct sockaddr *) &peer, &len);
    if (n <= 0)
      return;
    requests++;

    if (reply == NTP_STUB_SILENT || (reply == NTP_STUB_DROP_FIRST && requests == 1))
      return;

    memset (pkt, 0, sizeof (pkt));
    pkt[0] = 0x1C; /* li = 0, vn = 3, mode = 4 (server) */
    be = htonl (sec);
    memcpy (pkt + 40, &be, sizeof (be));
    be = htonl (frac);
    memcpy (pkt + 44, &be, sizeof (be));

    sendto (fd, pkt, (reply == NTP_STUB_SHORT) ? NTP_PACKET_SIZE - 1 : NTP_PACKET_SIZE,
        0, (struct sockaddr *) &peer, len);
  }
};

/**
 * @brief Query the NTP server stub through ntputil_get_epoch ()
 */
static int64_t
_query_ntp_stub (NtpServerStub &stub, gint64 *elapsed_us)
{
  char hname[] = "127.0.0.1";
  char *hnames[] = { hname, NULL };
  uint16_t ports[] = { stub.port };
  gint64 start = g_get_monotonic_time ();
  int64_t epoch;

  epoch = ntputil_get_epoch (1, hnames, ports);
  if (elapsed_us)
    *elapsed_us = g_get_monotonic_time () - start;

  return epoch;
}

/**
 * @brief Test ntputil_get_epoch () converting a full NTP reply to the same Unix epoch as before
 */
TEST (testNtpUtil, getEpochFromReply)
{
  NtpServerStub stub (NTP_STUB_FULL, NTP_UNIX_EPOCH_DELTA + 1000U, 0x80000000U);
  int64_t epoch;

  ASSERT_GE (stub.fd, 0);

  epoch = _query_ntp_stub (stub, NULL);
  EXPECT_EQ (epoch, 1000LL * 1000000LL + 500000LL);
  EXPECT_EQ (stub.requests, 1);
}

/**
 * @brief Test ntputil_get_epoch () giving up on a server that never answers
 * instead of blocking, and not waiting on it again right away once it failed
 * three times in a row
 */
TEST (testNtpUtil, getEpochNoReply_n)
{
  NtpServerStub stub (NTP_STUB_SILENT, 0, 0);
  gint64 elapsed_us = 0;
  int64_t epoch;
  int i;

  ASSERT_GE (stub.fd, 0);

  for (i = 1; i <= 3; i++) {
    epoch = _query_ntp_stub (stub, &elapsed_us);
    EXPECT_LT (epoch, 0);
    EXPECT_EQ (stub.requests, i);
    EXPECT_LT (elapsed_us, 5 * G_USEC_PER_SEC);
  }

  epoch = _query_ntp_stub (stub, &elapsed_us);
  EXPECT_EQ (epoch, -EAGAIN);
  EXPECT_EQ (stub.requests, 3);
  EXPECT_LT (elapsed_us, G_USEC_PER_SEC / 2);
}

/**
 * @brief Test ntputil_get_epoch () getting the server time again right after
 * one lost reply, without a hold-off
 */
TEST (testNtpUtil, getEpochAfterOneLostReply)
{
  NtpServerStub stub (NTP_STUB_DROP_FIRST, NTP_UNIX_EPOCH_DELTA + 1000U, 0x80000000U);

  ASSERT_GE (stub.fd, 0);

  EXPECT_LT (_query_ntp_stub (stub, NULL), 0);
  EXPECT_EQ (_query_ntp_stub (stub, NULL), 1000LL * 1000000LL + 500000LL);
  EXPECT_EQ (stub.requests, 2);
}

/**
 * @brief Test ntputil_get_epoch () refusing a reply shorter than an NTP packet
 */
TEST (testNtpUtil, getEpochShortReply_n)
{
  NtpServerStub stub (NTP_STUB_SHORT, NTP_UNIX_EPOCH_DELTA + 1000U, 0);
  int64_t epoch;

  ASSERT_GE (stub.fd, 0);

  epoch = _query_ntp_stub (stub, NULL);
  EXPECT_LT (epoch, 0);
  EXPECT_EQ (stub.requests, 1);
}

/**
 * @brief Test ntputil_get_epoch () refusing a transmit time before the Unix epoch
 */
TEST (testNtpUtil, getEpochBeforeUnixEpoch_n)
{
  NtpServerStub stub (NTP_STUB_FULL, NTP_UNIX_EPOCH_DELTA, 0);
  int64_t epoch;

  ASSERT_GE (stub.fd, 0);

  epoch = _query_ntp_stub (stub, NULL);
  EXPECT_LT (epoch, 0);
}

/**
 * @brief Test mqttsink with ntp-sync still rendering, without waiting on the
 * server once it is held off, and publishing the local time when its NTP
 * server never answers
 */
TEST (testMqttSinkWithHelper, sinkPushNtpNoReply_n)
{
  NtpServerStub stub (NTP_STUB_SILENT, 0, 0);
  GstHarness *h;
  GstClock *clock;
  GstMQTTMessageHdr hdr;
  gchar *srvs;
  gint64 start, before, after;
  GstFlowReturn ret;
  int i;

  ASSERT_GE (stub.fd, 0);

  h = gst_harness_new ("mqttsink");
  ASSERT_TRUE (h != NULL);
  GstMqttTestHelper::getInstance ().initFailFlags ();
  GstMqttTestHelper::getInstance ().resetSendRecord ();

  srvs = g_strdup_printf ("127.0.0.1:%u", stub.port);
  g_object_set (h->element, "async", FALSE, "ntp-sync", true, "ntp-srvs", srvs, NULL);
  g_free (srvs);
  clock = gst_system_clock_obtain ();
  gst_element_set_clock (h->element, clock);

  /* The harness started the sink before ntp-sync was set; restart it with NTP */
  before = g_get_real_time ();
  EXPECT_EQ (gst_element_set_state (h->element, GST_STATE_PAUSED), GST_STATE_CHANGE_SUCCESS);
  gst_element_set_base_time (h->element, gst_clock_get_time (clock));
  gst_object_unref (clock);
  EXPECT_EQ (gst_element_set_state (h->element, GST_STATE_PLAYING), GST_STATE_CHANGE_SUCCESS);
  EXPECT_EQ (stub.requests, 1);

  /* The second and third failures in a row start the hold-off */
  for (i = 2; i <= 3; i++) {
    ret = gst_harness_push (h, gst_harness_create_buffer (h, 4));
    EXPECT_EQ (ret, GST_FLOW_OK);
    EXPECT_EQ (stub.requests, i);
  }

  start = g_get_monotonic_time ();
  ret = gst_harness_push (h, gst_harness_create_buffer (h, 4));
  EXPECT_EQ (ret, GST_FLOW_OK);
  EXPECT_LT (g_get_monotonic_time () - start, G_USEC_PER_SEC / 2);
  EXPECT_EQ (stub.requests, 3);
  after = g_get_real_time ();

  {
    const std::vector<guint8> &payload
        = GstMqttTestHelper::getInstance ().getLastPayload ();

    ASSERT_GE (payload.size (), (size_t) GST_MQTT_LEN_MSG_HDR);
    memcpy (&hdr, payload.data (), GST_MQTT_LEN_MSG_HDR);
  }
  EXPECT_GE (hdr.sent_time_epoch, before * GST_US_TO_NS_MULTIPLIER);
  EXPECT_LE (hdr.sent_time_epoch, after * GST_US_TO_NS_MULTIPLIER);
  EXPECT_GE (hdr.base_time_epoch, (before - G_USEC_PER_SEC) * GST_US_TO_NS_MULTIPLIER);
  EXPECT_LE (hdr.base_time_epoch, hdr.sent_time_epoch);

  gst_harness_teardown (h);
}

/** The offset of the fake NTP time from the local clock in the epoch tests */
static const gint64 FAKE_NTP_OFFSET_US = 7 * G_USEC_PER_SEC;
static std::atomic<int> fake_epoch_calls (0);
static std::atomic<int> fake_epoch_failures (0);

/**
 * @brief A get_epoch_func replacement that fails fake_epoch_failures times, then returns the
 *        local clock shifted by FAKE_NTP_OFFSET_US like a healthy NTP server ahead of it
 */
static int64_t
_fake_ntp_epoch_func (uint32_t hnum, char **hnames, uint16_t *hports)
{
  (void) hnum;
  (void) hnames;
  (void) hports;

  if (fake_epoch_calls++ < fake_epoch_failures)
    return -EAGAIN;

  return g_get_real_time () + FAKE_NTP_OFFSET_US;
}

/**
 * @brief Start mqttsink with _fake_ntp_epoch_func, push one buffer and return the header it sent,
 *        with the local clock read before the start and after the push
 */
static void
_push_with_fake_ntp (gint failures, GstMQTTMessageHdr *hdr, gint64 *before, gint64 *after)
{
  GstHarness *h = gst_harness_new ("mqttsink");
  GstClock *clock;

  ASSERT_TRUE (h != NULL);
  GstMqttTestHelper::getInstance ().initFailFlags ();
  GstMqttTestHelper::getInstance ().resetSendRecord ();

  g_object_set (h->element, "async", FALSE, NULL);
  clock = gst_system_clock_obtain ();
  gst_element_set_clock (h->element, clock);
  EXPECT_EQ (gst_element_set_state (h->element, GST_STATE_PAUSED), GST_STATE_CHANGE_SUCCESS);
  /* Start the running time now, as a pipeline going to PLAYING does */
  gst_element_set_base_time (h->element, gst_clock_get_time (clock));
  gst_object_unref (clock);

  fake_epoch_calls = 0;
  fake_epoch_failures = failures;
  GST_MQTT_SINK (h->element)->get_epoch_func = _fake_ntp_epoch_func;

  *before = g_get_real_time ();
  EXPECT_EQ (gst_element_set_state (h->element, GST_STATE_PLAYING), GST_STATE_CHANGE_SUCCESS);
  EXPECT_EQ (gst_harness_push (h, gst_harness_create_buffer (h, 4)), GST_FLOW_OK);
  *after = g_get_real_time ();
  EXPECT_EQ (fake_epoch_calls, 2);

  {
    const std::vector<guint8> &payload
        = GstMqttTestHelper::getInstance ().getLastPayload ();

    ASSERT_GE (payload.size (), (size_t) GST_MQTT_LEN_MSG_HDR);
    memcpy (hdr, payload.data (), GST_MQTT_LEN_MSG_HDR);
  }

  gst_harness_teardown (h);
}

/**
 * @brief Test mqttsink publishing the time a healthy NTP server gives as is, for subscribers
 *        that rebase timestamps with base_time_epoch and sent_time_epoch
 */
TEST (testMqttSinkWithHelper, sinkNtpEpochPublishedAsIs)
{
  GstMQTTMessageHdr hdr;
  gint64 before = 0, after = 0;

  _push_with_fake_ntp (0, &hdr, &before, &after);

  EXPECT_GE (hdr.sent_time_epoch, (before + FAKE_NTP_OFFSET_US) * GST_US_TO_NS_MULTIPLIER);
  EXPECT_LE (hdr.sent_time_epoch, (after + FAKE_NTP_OFFSET_US) * GST_US_TO_NS_MULTIPLIER);
  EXPECT_GE (hdr.base_time_epoch,
      (before + FAKE_NTP_OFFSET_US - G_USEC_PER_SEC) * GST_US_TO_NS_MULTIPLIER);
  EXPECT_LE (hdr.base_time_epoch, hdr.sent_time_epoch);
}

/**
 * @brief Test mqttsink publishing the local time instead of an error code when NTP fails
 */
TEST (testMqttSinkWithHelper, sinkNtpEpochFailureUsesLocalClock_n)
{
  GstMQTTMessageHdr hdr;
  gint64 before = 0, after = 0;

  _push_with_fake_ntp (2, &hdr, &before, &after);

  EXPECT_GE (hdr.sent_time_epoch, before * GST_US_TO_NS_MULTIPLIER);
  EXPECT_LE (hdr.sent_time_epoch, after * GST_US_TO_NS_MULTIPLIER);
  EXPECT_GE (hdr.base_time_epoch, (before - G_USEC_PER_SEC) * GST_US_TO_NS_MULTIPLIER);
  EXPECT_LE (hdr.base_time_epoch, hdr.sent_time_epoch);
}

/**
 * @brief Test mqttsink going back to the NTP time as soon as a query succeeds after a failure
 */
TEST (testMqttSinkWithHelper, sinkNtpEpochRecoversAfterFailure)
{
  GstMQTTMessageHdr hdr;
  gint64 before = 0, after = 0;

  _push_with_fake_ntp (1, &hdr, &before, &after);

  EXPECT_GE (hdr.base_time_epoch, (before - G_USEC_PER_SEC) * GST_US_TO_NS_MULTIPLIER);
  EXPECT_LE (hdr.base_time_epoch, after * GST_US_TO_NS_MULTIPLIER);
  EXPECT_GE (hdr.sent_time_epoch, (before + FAKE_NTP_OFFSET_US) * GST_US_TO_NS_MULTIPLIER);
  EXPECT_LE (hdr.sent_time_epoch, (after + FAKE_NTP_OFFSET_US) * GST_US_TO_NS_MULTIPLIER);
}


/** @brief A TLS URI cannot bypass the verified, explicit TLS settings. */
TEST (testMqttSinkWithHelper, tlsSchemeWithoutSwitch_n)
{
  for (const char *host : { "ssl://localhost", "mqtts://localhost", "wss://localhost" }) {
    GstElement *element = gst_element_factory_make ("mqttsink", NULL);
    ASSERT_NE (element, nullptr);
    gst_object_ref_sink (element);
    GstMqttTestHelper::getInstance ().initFailFlags ();
    GstElement *pipeline = element;
    g_object_set (element, "host", host, NULL);
    EXPECT_EQ (gst_element_set_state (pipeline, GST_STATE_READY), GST_STATE_CHANGE_FAILURE);
    gst_element_set_state (element, GST_STATE_NULL);
    gst_object_unref (element);
  }
}

/** @brief TLS defaults to off, and a key password is write-only. */
TEST (testMqttSinkWithHelper, tlsProperties)
{
  GstElement *element = gst_element_factory_make ("mqttsink", NULL);
  ASSERT_NE (element, nullptr);
  gst_object_ref_sink (element);
  GstMqttTestHelper::getInstance ().initFailFlags ();
  GstElement *pipeline = element;
  gboolean enabled = TRUE;
  gchar *ca = nullptr;
  g_object_get (element, "tls", &enabled, "tls-ca-file", &ca, NULL);
  EXPECT_FALSE (enabled);
  EXPECT_EQ (ca, nullptr);
  GParamSpec *pspec = g_object_class_find_property (
      G_OBJECT_GET_CLASS (element), "tls-key-password");
  ASSERT_NE (pspec, nullptr);
  EXPECT_FALSE (pspec->flags & G_PARAM_READABLE);
  EXPECT_TRUE (pspec->flags & G_PARAM_WRITABLE);
  EXPECT_NE (gst_element_set_state (pipeline, GST_STATE_READY), GST_STATE_CHANGE_FAILURE);
  EXPECT_FALSE (last_connect_tls);
  gst_element_set_state (element, GST_STATE_NULL);
  gst_object_unref (element);
}

/** @brief Each TLS property has its own ID and its own storage. */
TEST (testMqttSinkWithHelper, tlsPropertyMapping)
{
  GstElement *element = gst_element_factory_make ("mqttsink", NULL);
  ASSERT_NE (element, nullptr);
  gst_object_ref_sink (element);
  GstMqttTestHelper::getInstance ().initFailFlags ();
  GObjectClass *klass = G_OBJECT_GET_CLASS (element);
  const char *names[]
      = { "tls", "tls-ca-file", "tls-cert-file", "tls-key-file", "tls-key-password" };
  guint ids[G_N_ELEMENTS (names)];
  for (gsize i = 0; i < G_N_ELEMENTS (names); i++) {
    GParamSpec *pspec = g_object_class_find_property (klass, names[i]);
    ASSERT_NE (pspec, nullptr) << names[i];
    ids[i] = pspec->param_id;
    for (gsize j = 0; j < i; j++)
      EXPECT_NE (ids[i], ids[j]) << names[i] << " and " << names[j];
  }
  EXPECT_FALSE (g_object_class_find_property (klass, "tls-key-password")->flags & G_PARAM_READABLE);
  /* Replacing a value must free the old one; the Valgrind job checks it. */
  g_object_set (element, "tls-ca-file", "old-ca.pem", "tls-cert-file", "old-cert.pem",
      "tls-key-file", "old-key.pem", "tls-key-password", "old-secret", NULL);
  g_object_set (element, "tls", TRUE, "tls-ca-file", "ca.pem", "tls-cert-file",
      "cert.pem", "tls-key-file", "key.pem", "tls-key-password", "secret", NULL);
  gboolean enabled = FALSE;
  gchar *ca = nullptr, *cert = nullptr, *key = nullptr;
  g_object_get (element, "tls", &enabled, "tls-ca-file", &ca, "tls-cert-file",
      &cert, "tls-key-file", &key, NULL);
  EXPECT_TRUE (enabled);
  EXPECT_STREQ (ca, "ca.pem");
  EXPECT_STREQ (cert, "cert.pem");
  EXPECT_STREQ (key, "key.pem");
  EXPECT_STREQ (GST_MQTT_SINK (element)->mqtt_tls.key_password, "secret");
  g_free (ca);
  g_free (cert);
  g_free (key);
  gst_element_set_state (element, GST_STATE_NULL);
  gst_object_unref (element);
}

/** @brief Unsupported TLS or invalid files fail before connecting. */
TEST (testMqttSinkWithHelper, tlsInvalidSettings_n)
{
  GstElement *element = gst_element_factory_make ("mqttsink", NULL);
  ASSERT_NE (element, nullptr);
  gst_object_ref_sink (element);
  GstMqttTestHelper::getInstance ().initFailFlags ();
  GstElement *pipeline = element;
  g_object_set (element, "tls", TRUE, "tls-ca-file", "/nonexistent/mqtt-ca.pem", NULL);
  EXPECT_EQ (gst_element_set_state (pipeline, GST_STATE_READY), GST_STATE_CHANGE_FAILURE);
  gst_element_set_state (element, GST_STATE_NULL);
  gst_object_unref (element);
}

#ifdef ENABLE_MQTT_TLS
/** @brief Pass verified TLS and copied client credentials to the Paho client. */
TEST (testMqttSinkWithHelper, tlsOptionsPassedToConnect)
{
  GstElement *element = gst_element_factory_make ("mqttsink", NULL);
  ASSERT_NE (element, nullptr);
  gst_object_ref_sink (element);
  GstMqttTestHelper::getInstance ().initFailFlags ();
  GstElement *pipeline = element;
  gchar *files[3] = { nullptr, nullptr, nullptr };
  for (gchar *&file : files) {
    int fd = g_file_open_tmp ("nnstreamer-mqtt-tls-XXXXXX", &file, NULL);
    ASSERT_GE (fd, 0);
    close (fd);
  }
  g_object_set (element, "tls", TRUE, "tls-ca-file", files[0], "tls-cert-file",
      files[1], "tls-key-file", files[2], "tls-key-password", "test-key-password", NULL);
  EXPECT_NE (gst_element_set_state (pipeline, GST_STATE_READY), GST_STATE_CHANGE_FAILURE);
  EXPECT_TRUE (last_connect_tls);
  EXPECT_EQ (last_connect_verify, 1);
  EXPECT_EQ (last_connect_auth, 1);
  EXPECT_STREQ (last_connect_ca.c_str (), files[0]);
  EXPECT_STREQ (last_connect_cert.c_str (), files[1]);
  EXPECT_STREQ (last_connect_key.c_str (), files[2]);
  EXPECT_STREQ (last_connect_key_password.c_str (), "test-key-password");
  EXPECT_EQ (GstMqttTestHelper::getInstance ().getLastServerUri ().find ("ssl://"), 0U);
  /* Changing a property must not invalidate Paho's reconnect options. */
  g_object_set (element, "tls-ca-file", NULL, "tls-key-password", NULL, NULL);
  GstMqttSink *self = GST_MQTT_SINK (element);
  ASSERT_NE (self->mqtt_conn_opts.ssl, nullptr);
  EXPECT_STREQ (self->mqtt_conn_opts.ssl->trustStore, files[0]);
  EXPECT_STREQ (self->mqtt_conn_opts.ssl->keyStore, files[1]);
  EXPECT_STREQ (self->mqtt_conn_opts.ssl->privateKey, files[2]);
  EXPECT_STREQ (self->mqtt_conn_opts.ssl->privateKeyPassword, "test-key-password");
  EXPECT_NE (gst_element_set_state (pipeline, GST_STATE_NULL), GST_STATE_CHANGE_FAILURE);
  g_object_set (element, "tls", FALSE, NULL);
  EXPECT_NE (gst_element_set_state (pipeline, GST_STATE_READY), GST_STATE_CHANGE_FAILURE);
  EXPECT_FALSE (last_connect_tls);
  EXPECT_EQ (self->mqtt_conn_opts.ssl, nullptr);
  gst_element_set_state (element, GST_STATE_NULL);
  gst_object_unref (element);
  for (gchar *file : files) {
    g_unlink (file);
    g_free (file);
  }
}

/** @brief Refuse a client private key without a client certificate. */
TEST (testMqttSinkWithHelper, tlsKeyWithoutCertificate_n)
{
  GstElement *element = gst_element_factory_make ("mqttsink", NULL);
  ASSERT_NE (element, nullptr);
  gst_object_ref_sink (element);
  GstMqttTestHelper::getInstance ().initFailFlags ();
  GstElement *pipeline = element;
  g_object_set (element, "tls", TRUE, "tls-key-file", "/nonexistent/key.pem", NULL);
  EXPECT_EQ (gst_element_set_state (pipeline, GST_STATE_READY), GST_STATE_CHANGE_FAILURE);
  gst_element_set_state (element, GST_STATE_NULL);
  gst_object_unref (element);
}

/** @brief Refuse a CA, certificate or key path that is not a regular file. */
TEST (testMqttSinkWithHelper, tlsCredentialNotRegularFile_n)
{
  gchar *file = nullptr;
  int fd = g_file_open_tmp ("nnstreamer-mqtt-tls-XXXXXX", &file, NULL);
  ASSERT_GE (fd, 0);
  close (fd);
  const gchar *dir = g_get_tmp_dir ();
  const gchar *cases[][3]
      = { { dir, NULL, NULL }, { NULL, dir, NULL }, { NULL, file, dir } };
  for (const auto &paths : cases) {
    GstElement *element = gst_element_factory_make ("mqttsink", NULL);
    ASSERT_NE (element, nullptr);
    gst_object_ref_sink (element);
    GstMqttTestHelper::getInstance ().initFailFlags ();
    GstElement *pipeline = element;
    g_object_set (element, "tls", TRUE, "tls-ca-file", paths[0],
        "tls-cert-file", paths[1], "tls-key-file", paths[2], NULL);
    EXPECT_EQ (gst_element_set_state (pipeline, GST_STATE_READY), GST_STATE_CHANGE_FAILURE);
    gst_element_set_state (element, GST_STATE_NULL);
    gst_object_unref (element);
  }
  g_unlink (file);
  g_free (file);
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
