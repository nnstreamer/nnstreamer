/**
 * SPDX-License-Identifier: LGPL-2.1-only
 *
 * @file        unittest_debug.cc
 * @date        05 Dec 2026
 * @brief       Unit test for tensor_debug element
 * @see         https://github.com/nnstreamer/nnstreamer
 * @author      NopeCharon <115794254+NopeCharon@users.noreply.github.com>
 * @bug         No known bugs
 */

#include <gtest/gtest.h>
#include <glib.h>
#include <gst/check/gstharness.h>
#include <gst/gst.h>
#include <unittest_util.h>

#include <nnstreamer_plugin_api.h>
#include <nnstreamer_plugin_api_util.h>
#include <nnstreamer_util.h>
#include <tensor_meta.h>

#include "../gst/nnstreamer/elements/gsttensor_debug.h"

#include <mutex>
#include <string>
#include <vector>

#define NNS_TENSOR_DEBUG_NAME "tensor_debug"

/** @brief The caps of a static stream of a uint8 tensor of 4 elements */
#define STATIC_CAPS_STR                                                       \
  "other/tensors,format=static,num_tensors=1,dimensions=4:1:1:1,types=uint8," \
  "framerate=(fraction)0/1"

/** @brief The caps of a flexible stream */
#define FLEXIBLE_CAPS_STR \
  "other/tensors,format=flexible,framerate=(fraction)0/1"

/** @brief The caps of a sparse stream */
#define SPARSE_CAPS_STR "other/tensors,format=sparse,framerate=(fraction)0/1"

/**
 * @brief A message tensor_debug wrote, with the level it was written at.
 */
typedef struct {
  gint level; /**< GstDebugLevel or GLogLevelFlags of the message */
  std::string text; /**< the message */
} DebugMessage;

/**
 * @brief Test fixture running a tensor_debug in a harness and collecting what
 *        it writes to the gst-debug log and to the console (GLib log).
 */
class NNSTensorDebugTest : public ::testing::Test
{
  protected:
  GstHarness *h = nullptr; /**< the harness of the tensor_debug under test */
  std::string prefix; /**< the prefix of the console messages of the element */
  std::mutex lock; /**< protects the collected messages */
  std::vector<DebugMessage> gst_messages; /**< the gst-debug messages */
  std::vector<DebugMessage> console_messages; /**< the console messages */
  guint log_handler = 0; /**< the GLib log handler collecting the console */
  GLogLevelFlags fatal_mask; /**< the fatal mask to restore */

  /**
   * @brief Collect the gst-debug messages of the element under test.
   */
  static void collect_gst_log (GstDebugCategory *category, GstDebugLevel level,
      const gchar *file, const gchar *function, gint line, GObject *object,
      GstDebugMessage *message, gpointer user_data)
  {
    NNSTensorDebugTest *self = (NNSTensorDebugTest *) user_data;
    const gchar *text;

    UNUSED (file);
    UNUSED (function);
    UNUSED (line);

    if (object != G_OBJECT (self->h->element)
        || g_strcmp0 (gst_debug_category_get_name (category), NNS_TENSOR_DEBUG_NAME) != 0)
      return;

    text = gst_debug_message_get (message);
    if (text) {
      std::lock_guard<std::mutex> guard (self->lock);
      self->gst_messages.push_back ({ (gint) level, text });
    }
  }

  /**
   * @brief Collect the console messages of the element under test.
   */
  static void collect_console_log (const gchar *domain, GLogLevelFlags level,
      const gchar *message, gpointer user_data)
  {
    NNSTensorDebugTest *self = (NNSTensorDebugTest *) user_data;

    UNUSED (domain);

    if (message && g_str_has_prefix (message, self->prefix.c_str ())) {
      std::lock_guard<std::mutex> guard (self->lock);
      self->console_messages.push_back (
          { (gint) (level & G_LOG_LEVEL_MASK), message + self->prefix.length () });
    }
  }

  /**
   * @brief Create the harness and start collecting the messages.
   */
  void SetUp () override
  {
    h = gst_harness_new (NNS_TENSOR_DEBUG_NAME);
    ASSERT_TRUE (h != NULL);

    prefix = std::string (GST_OBJECT_NAME (h->element)) + ": ";

    gst_debug_set_threshold_for_name (NNS_TENSOR_DEBUG_NAME, GST_LEVEL_INFO);
    gst_debug_add_log_function (collect_gst_log, this, NULL);

    /* console-error writes critical messages; keep them from aborting the test */
    fatal_mask = g_log_set_always_fatal ((GLogLevelFlags) G_LOG_FATAL_MASK);
    log_handler = g_log_set_handler (NULL,
        (GLogLevelFlags) (G_LOG_LEVEL_INFO | G_LOG_LEVEL_WARNING | G_LOG_LEVEL_CRITICAL
                          | G_LOG_FLAG_FATAL | G_LOG_FLAG_RECURSION),
        collect_console_log, this);
  }

  /**
   * @brief Stop collecting the messages and release the harness.
   */
  void TearDown () override
  {
    /* SetUp () failed before collecting anything */
    if (!h)
      return;

    g_log_remove_handler (NULL, log_handler);
    g_log_set_always_fatal (fatal_mask);

    gst_debug_remove_log_function (collect_gst_log);
    gst_debug_unset_threshold_for_name (NNS_TENSOR_DEBUG_NAME);

    gst_harness_teardown (h);
  }

  /**
   * @brief Set the output-method, capability and metadata of tensor_debug.
   */
  void configure (guint output, gint cap, guint meta)
  {
    g_object_set (h->element, "output-method", output, "capability", cap,
        "metadata", meta, NULL);
  }

  /**
   * @brief Get the messages written to the gst-debug log.
   * @note Check them only if gst-debug is built (no GST_DISABLE_GST_DEBUG).
   */
  std::vector<DebugMessage> gst_log ()
  {
    std::lock_guard<std::mutex> guard (lock);
    return gst_messages;
  }

  /**
   * @brief Get the messages written to the console.
   * @note Check them only where the console is the GLib log: on Tizen and
   *       Android, it is the log of the platform.
   */
  std::vector<DebugMessage> console_log ()
  {
    std::lock_guard<std::mutex> guard (lock);
    return console_messages;
  }

  /**
   * @brief Push a static buffer of the given size.
   */
  GstFlowReturn push_static (gsize size)
  {
    GstBuffer *buf = gst_harness_create_buffer (h, size);

    gst_buffer_memset (buf, 0, 0, size);
    return gst_harness_push (h, buf);
  }

  /**
   * @brief Push a flexible or sparse buffer of a tensor with a meta header.
   * @param dimension the dimension of the tensor
   * @param type the type of the tensor
   * @param format flexible or sparse
   * @param nnz the number of non-zero elements of a sparse tensor
   */
  GstFlowReturn push_with_header (
      const gchar *dimension, tensor_type type, tensor_format format, guint nnz)
  {
    GstBuffer *buf = gst_buffer_new ();

    gst_buffer_append_memory (buf, memory_with_header (dimension, type, format, nnz));
    return gst_harness_push (h, buf);
  }

  /**
   * @brief Write a message with a console and a gst-debug method, and check
   *        that both are collected.
   * @details This proves that a test expecting no message would have seen one.
   */
  void expect_collected ()
  {
#ifndef GST_DISABLE_GST_DEBUG
    size_t gst_before = gst_log ().size ();
#endif
#if !defined(__TIZEN__) && !defined(__ANDROID__)
    size_t console_before = console_log ().size ();
#endif

    configure (TDBG_OUTPUT_CONSOLE_I | TDBG_OUTPUT_GSTDBG_I, TDBG_CAP_DISABLED,
        TDBG_META_TIMESTAMP);
    EXPECT_EQ (push_static (4), GST_FLOW_OK);

#ifndef GST_DISABLE_GST_DEBUG
    EXPECT_EQ (gst_log ().size (), gst_before + 1);
#endif
#if !defined(__TIZEN__) && !defined(__ANDROID__)
    EXPECT_EQ (console_log ().size (), console_before + 1);
#endif
  }

  /**
   * @brief Make the memory of a tensor with a meta header.
   * @param dimension the dimension of the tensor
   * @param type the type of the tensor
   * @param format flexible or sparse
   * @param nnz the number of non-zero elements of a sparse tensor
   * @return the memory, which the caller should unref
   */
  static GstMemory *memory_with_header (
      const gchar *dimension, tensor_type type, tensor_format format, guint nnz)
  {
    GstTensorInfo info;
    GstTensorMetaInfo meta;
    GstMemory *mem, *hmem;
    gpointer data;
    gsize size;

    gst_tensor_info_init (&info);
    info.type = type;
    gst_tensor_parse_dimension (dimension, info.dimension);

    EXPECT_TRUE (gst_tensor_info_convert_to_meta (&info, &meta));
    meta.format = format;
    if (format == _NNS_TENSOR_FORMAT_SPARSE)
      meta.sparse_info.nnz = nnz;
    size = gst_tensor_meta_info_get_data_size (&meta);

    data = g_malloc0 (size);
    mem = gst_memory_new_wrapped ((GstMemoryFlags) 0, data, size, 0, size, data, g_free);

    hmem = gst_tensor_meta_info_append_header (&meta, mem);
    gst_memory_unref (mem);
    gst_tensor_info_free (&info);

    return hmem;
  }
};

/**
 * @brief Count the messages containing the given text.
 */
static guint
count_containing (const std::vector<DebugMessage> &messages, const gchar *text)
{
  guint count = 0;

  for (const DebugMessage &m : messages) {
    if (m.text.find (text) != std::string::npos)
      count++;
  }

  return count;
}

/**
 * @brief Test the existence and the default properties of tensor_debug.
 */
TEST (nnstreamerTensorDebug, checkExistence)
{
  GstElementFactory *factory;
  GstElement *debug;
  guint output, meta;
  gint cap;

  factory = gst_element_factory_find (NNS_TENSOR_DEBUG_NAME);
  ASSERT_TRUE (factory != NULL);
  gst_object_unref (factory);

  debug = gst_element_factory_make (NNS_TENSOR_DEBUG_NAME, NULL);
  ASSERT_TRUE (debug != NULL);

  g_object_get (debug, "output-method", &output, "capability", &cap, "metadata", &meta, NULL);
  EXPECT_EQ (output, (guint) TDBG_OUTPUT_CONSOLE_I);
  EXPECT_EQ (cap, TDBG_CAP_SHOW_UPDATE_F);
  EXPECT_EQ (meta, (guint) TDBG_META_DISABLED);

  gst_object_unref (debug);
}

/**
 * @brief Test the existence of tensor_debug (negative).
 */
TEST (nnstreamerTensorDebug, checkExistence_n)
{
  GstElementFactory *factory;

  factory = gst_element_factory_find (NNS_TENSOR_DEBUG_NAME "_dummy");
  EXPECT_TRUE (factory == NULL);
}

/**
 * @brief capability=updates logs the caps once, when they are set.
 */
TEST_F (NNSTensorDebugTest, capsUpdates)
{
  configure (TDBG_OUTPUT_GSTDBG_I, TDBG_CAP_SHOW_UPDATE, TDBG_META_DISABLED);
  gst_harness_set_src_caps_str (h, STATIC_CAPS_STR);

  EXPECT_EQ (push_static (4), GST_FLOW_OK);
  EXPECT_EQ (push_static (4), GST_FLOW_OK);
  EXPECT_EQ (push_static (4), GST_FLOW_OK);
  EXPECT_EQ (gst_harness_buffers_received (h), 3U);

#ifndef GST_DISABLE_GST_DEBUG
  std::vector<DebugMessage> log = gst_log ();
  ASSERT_EQ (log.size (), 1U);
  EXPECT_EQ (log[0].level, GST_LEVEL_INFO);
  EXPECT_EQ (log[0].text.find ("caps: other/tensors"), 0U) << log[0].text;
  EXPECT_NE (log[0].text.find ("dimensions=(string)4:1:1:1"), std::string::npos);
  EXPECT_EQ (count_containing (log, "tensor["), 0U);
#endif
}

/**
 * @brief The same caps set again are not logged again (negative).
 */
TEST_F (NNSTensorDebugTest, capsUpdatesSameCaps_n)
{
  configure (TDBG_OUTPUT_GSTDBG_I, TDBG_CAP_SHOW_UPDATE, TDBG_META_DISABLED);
  gst_harness_set_src_caps_str (h, STATIC_CAPS_STR);
  EXPECT_EQ (push_static (4), GST_FLOW_OK);

  gst_harness_set_src_caps_str (h, STATIC_CAPS_STR);
  EXPECT_EQ (push_static (4), GST_FLOW_OK);

#ifndef GST_DISABLE_GST_DEBUG
  EXPECT_EQ (count_containing (gst_log (), "caps: "), 1U);
#endif
}

/**
 * @brief Caps updated by upstream are logged again.
 */
TEST_F (NNSTensorDebugTest, capsUpdatesRenegotiated)
{
  configure (TDBG_OUTPUT_GSTDBG_I, TDBG_CAP_SHOW_UPDATE, TDBG_META_DISABLED);
  gst_harness_set_src_caps_str (h, STATIC_CAPS_STR);
  EXPECT_EQ (push_static (4), GST_FLOW_OK);

  gst_harness_set_src_caps_str (h, "other/tensors,format=static,num_tensors=1,dimensions=8:1:1:1,"
                                   "types=uint8,framerate=(fraction)0/1");
  EXPECT_EQ (push_static (8), GST_FLOW_OK);

#ifndef GST_DISABLE_GST_DEBUG
  std::vector<DebugMessage> log = gst_log ();
  ASSERT_EQ (log.size (), 2U);
  EXPECT_NE (log[0].text.find ("dimensions=(string)4:1:1:1"), std::string::npos);
  EXPECT_NE (log[1].text.find ("dimensions=(string)8:1:1:1"), std::string::npos);
#endif
}

/**
 * @brief capability=always logs the caps and the tensors of every buffer.
 */
TEST_F (NNSTensorDebugTest, capsAlways)
{
  configure (TDBG_OUTPUT_GSTDBG_I, TDBG_CAP_SHOW_ALWAYS, TDBG_META_DISABLED);
  gst_harness_set_src_caps_str (h, STATIC_CAPS_STR);

  EXPECT_EQ (push_static (4), GST_FLOW_OK);
  EXPECT_EQ (push_static (4), GST_FLOW_OK);

#ifndef GST_DISABLE_GST_DEBUG
  std::vector<DebugMessage> log = gst_log ();
  ASSERT_EQ (log.size (), 2U);
  for (const DebugMessage &m : log) {
    EXPECT_EQ (m.text.find ("caps: other/tensors"), 0U) << m.text;
    EXPECT_NE (m.text.find ("\ntensor[0]: uint8 (4:1:1:1), 4 bytes"), std::string::npos)
        << m.text;
  }
#endif
}

/**
 * @brief capability=updates-full logs no tensors of a static stream, whose
 *        caps describe them (negative).
 */
TEST_F (NNSTensorDebugTest, capsUpdatesFullStatic_n)
{
  configure (TDBG_OUTPUT_GSTDBG_I, TDBG_CAP_SHOW_UPDATE_F, TDBG_META_DISABLED);
  gst_harness_set_src_caps_str (h, STATIC_CAPS_STR);

  EXPECT_EQ (push_static (4), GST_FLOW_OK);
  EXPECT_EQ (push_static (4), GST_FLOW_OK);

#ifndef GST_DISABLE_GST_DEBUG
  std::vector<DebugMessage> log = gst_log ();
  ASSERT_EQ (log.size (), 1U);
  EXPECT_EQ (count_containing (log, "tensor["), 0U);
#endif
}

/**
 * @brief capability=updates-full logs the tensors of a flexible stream when
 *        their dimension, type or number changes, with the caps.
 */
TEST_F (NNSTensorDebugTest, capsUpdatesFullFlexible)
{
  GstBuffer *buf;

  configure (TDBG_OUTPUT_GSTDBG_I, TDBG_CAP_SHOW_UPDATE_F, TDBG_META_DISABLED);
  gst_harness_set_src_caps_str (h, FLEXIBLE_CAPS_STR);

  EXPECT_EQ (push_with_header ("4:1:1:1", _NNS_UINT8, _NNS_TENSOR_FORMAT_FLEXIBLE, 0),
      GST_FLOW_OK);
  EXPECT_EQ (push_with_header ("4:1:1:1", _NNS_UINT8, _NNS_TENSOR_FORMAT_FLEXIBLE, 0),
      GST_FLOW_OK);
  EXPECT_EQ (push_with_header ("2:3:1:1", _NNS_FLOAT32, _NNS_TENSOR_FORMAT_FLEXIBLE, 0),
      GST_FLOW_OK);

  /* one more tensor */
  buf = gst_buffer_new ();
  gst_buffer_append_memory (buf,
      memory_with_header ("2:3:1:1", _NNS_FLOAT32, _NNS_TENSOR_FORMAT_FLEXIBLE, 0));
  gst_buffer_append_memory (buf,
      memory_with_header ("5:1:1:1", _NNS_INT16, _NNS_TENSOR_FORMAT_FLEXIBLE, 0));
  EXPECT_EQ (gst_harness_push (h, buf), GST_FLOW_OK);
  EXPECT_EQ (gst_harness_buffers_received (h), 4U);

#ifndef GST_DISABLE_GST_DEBUG
  std::vector<DebugMessage> log = gst_log ();
  ASSERT_EQ (log.size (), 3U);
  EXPECT_EQ (log[0].text.find ("caps: other/tensors, format=(string)flexible"), 0U)
      << log[0].text;
  EXPECT_NE (log[0].text.find ("\ntensor[0]: uint8 (4:1:1:1), 4 bytes"), std::string::npos)
      << log[0].text;
  EXPECT_EQ (log[1].text.find ("caps: other/tensors, format=(string)flexible"), 0U)
      << log[1].text;
  EXPECT_NE (log[1].text.find ("\ntensor[0]: float32 (2:3:1:1), 24 bytes"), std::string::npos)
      << log[1].text;
  EXPECT_EQ (count_containing (log, "tensor[1]"), 1U);
  EXPECT_NE (log[2].text.find ("\ntensor[0]: float32 (2:3:1:1), 24 bytes\n"
                               "tensor[1]: int16 (5:1:1:1), 10 bytes"),
      std::string::npos)
      << log[2].text;
#endif
}

/**
 * @brief capability=updates-full does not log the same tensors of a flexible
 *        stream twice (negative).
 */
TEST_F (NNSTensorDebugTest, capsUpdatesFullFlexibleSame_n)
{
  configure (TDBG_OUTPUT_GSTDBG_I, TDBG_CAP_SHOW_UPDATE_F, TDBG_META_DISABLED);
  gst_harness_set_src_caps_str (h, FLEXIBLE_CAPS_STR);

  EXPECT_EQ (push_with_header ("4:1:1:1", _NNS_UINT8, _NNS_TENSOR_FORMAT_FLEXIBLE, 0),
      GST_FLOW_OK);
  EXPECT_EQ (push_with_header ("4:1:1:1", _NNS_UINT8, _NNS_TENSOR_FORMAT_FLEXIBLE, 0),
      GST_FLOW_OK);
  EXPECT_EQ (push_with_header ("4:1:1:1", _NNS_UINT8, _NNS_TENSOR_FORMAT_FLEXIBLE, 0),
      GST_FLOW_OK);

#ifndef GST_DISABLE_GST_DEBUG
  EXPECT_EQ (gst_log ().size (), 1U);
#endif
}

/**
 * @brief A flexible buffer without a valid tensor header is logged and passed
 *        through (negative).
 */
TEST_F (NNSTensorDebugTest, flexibleInvalidHeader_n)
{
  configure (TDBG_OUTPUT_GSTDBG_I, TDBG_CAP_SHOW_UPDATE_F, TDBG_META_DISABLED);
  gst_harness_set_src_caps_str (h, FLEXIBLE_CAPS_STR);

  EXPECT_EQ (push_static (4), GST_FLOW_OK);
  EXPECT_EQ (push_static (4), GST_FLOW_OK);
  EXPECT_EQ (gst_harness_buffers_received (h), 2U);

#ifndef GST_DISABLE_GST_DEBUG
  std::vector<DebugMessage> log = gst_log ();
  /* an invalid buffer is logged every time */
  ASSERT_EQ (log.size (), 2U);
  EXPECT_EQ (count_containing (log, "\ntensor[0]: invalid tensor header, 4 bytes"), 2U);
#endif
}

/**
 * @brief The tensors of a sparse stream are logged with their non-zero
 *        elements.
 */
TEST_F (NNSTensorDebugTest, capsAlwaysSparse)
{
  configure (TDBG_OUTPUT_GSTDBG_I, TDBG_CAP_SHOW_ALWAYS, TDBG_META_DISABLED);
  gst_harness_set_src_caps_str (h, SPARSE_CAPS_STR);

  EXPECT_EQ (push_with_header ("10:1:1:1", _NNS_FLOAT32, _NNS_TENSOR_FORMAT_SPARSE, 2),
      GST_FLOW_OK);

#ifndef GST_DISABLE_GST_DEBUG
  std::vector<DebugMessage> log = gst_log ();
  ASSERT_EQ (log.size (), 1U);
  /* 2 values and 2 indices of 4 bytes */
  EXPECT_NE (log[0].text.find ("\ntensor[0]: float32 (10:1:1:1), 16 bytes, nnz 2"),
      std::string::npos)
      << log[0].text;
#endif
}

/**
 * @brief A static buffer with fewer tensors than its caps is logged
 *        (negative).
 */
TEST_F (NNSTensorDebugTest, staticTensorCountMismatch_n)
{
  configure (TDBG_OUTPUT_GSTDBG_I, TDBG_CAP_SHOW_ALWAYS, TDBG_META_DISABLED);
  gst_harness_set_src_caps_str (h, "other/tensors,format=static,num_tensors=2,dimensions=4:1:1:1.4:1:1:1,"
                                   "types=uint8.uint8,framerate=(fraction)0/1");

  EXPECT_EQ (push_static (4), GST_FLOW_OK);

#ifndef GST_DISABLE_GST_DEBUG
  std::vector<DebugMessage> log = gst_log ();
  ASSERT_EQ (log.size (), 1U);
  EXPECT_NE (log[0].text.find ("\ntensors in the buffer: 1, in the caps: 2"), std::string::npos)
      << log[0].text;
  EXPECT_NE (log[0].text.find ("\ntensor[0]: uint8 (4:1:1:1), 4 bytes"), std::string::npos)
      << log[0].text;
  EXPECT_EQ (count_containing (log, "tensor[1]"), 0U);
#endif
}

/**
 * @brief A static buffer with more tensors than its caps is logged with the
 *        tensors of the caps only (negative).
 */
TEST_F (NNSTensorDebugTest, staticExtraTensor_n)
{
  GstBuffer *buf;

  configure (TDBG_OUTPUT_GSTDBG_I, TDBG_CAP_SHOW_ALWAYS, TDBG_META_DISABLED);
  gst_harness_set_src_caps_str (h, STATIC_CAPS_STR);

  buf = gst_harness_create_buffer (h, 4);
  gst_buffer_append_memory (buf, gst_allocator_alloc (NULL, 4, NULL));
  EXPECT_EQ (gst_harness_push (h, buf), GST_FLOW_OK);
  EXPECT_EQ (gst_harness_buffers_received (h), 1U);

#ifndef GST_DISABLE_GST_DEBUG
  std::vector<DebugMessage> log = gst_log ();
  ASSERT_EQ (log.size (), 1U);
  EXPECT_NE (log[0].text.find ("\ntensors in the buffer: 2, in the caps: 1"), std::string::npos)
      << log[0].text;
  EXPECT_EQ (count_containing (log, "tensor[1]"), 0U);
#endif
}

/**
 * @brief Caps that do not describe valid tensors are logged, and the buffers
 *        are passed through (negative).
 */
TEST_F (NNSTensorDebugTest, invalidCaps_n)
{
  configure (TDBG_OUTPUT_GSTDBG_I, TDBG_CAP_SHOW_ALWAYS, TDBG_META_DISABLED);
  gst_harness_set_src_caps_str (h, "other/tensors,format=static,framerate=(fraction)0/1");

  EXPECT_EQ (push_static (4), GST_FLOW_OK);
  EXPECT_EQ (gst_harness_buffers_received (h), 1U);

#ifndef GST_DISABLE_GST_DEBUG
  std::vector<DebugMessage> log = gst_log ();
  EXPECT_EQ (count_containing (log, "The caps do not describe valid tensors."), 1U);
  EXPECT_EQ (count_containing (log, "\ntensors in the buffer: 1, in the caps: 0"), 1U);
  EXPECT_EQ (count_containing (log, "tensor[0]"), 0U);
#endif
}

/**
 * @brief metadata=timestamp logs the timestamps of every buffer.
 */
TEST_F (NNSTensorDebugTest, metaTimestamp)
{
  GstBuffer *buf;

  configure (TDBG_OUTPUT_GSTDBG_I, TDBG_CAP_DISABLED, TDBG_META_TIMESTAMP);
  gst_harness_set_src_caps_str (h, STATIC_CAPS_STR);

  buf = gst_harness_create_buffer (h, 4);
  GST_BUFFER_PTS (buf) = GST_SECOND;
  GST_BUFFER_DTS (buf) = GST_CLOCK_TIME_NONE;
  GST_BUFFER_DURATION (buf) = 33 * GST_MSECOND;
  EXPECT_EQ (gst_harness_push (h, buf), GST_FLOW_OK);
  EXPECT_EQ (push_static (4), GST_FLOW_OK);

#ifndef GST_DISABLE_GST_DEBUG
  std::vector<DebugMessage> log = gst_log ();
  ASSERT_EQ (log.size (), 2U);
  EXPECT_EQ (log[0].text,
      "timestamp: pts 0:00:01.000000000, dts 99:99:99.999999999, duration 0:00:00.033000000");
  EXPECT_EQ (count_containing (log, "caps: "), 0U);
#endif
}

/**
 * @brief metadata=queryserver logs the client id of a tensor_query buffer.
 */
TEST_F (NNSTensorDebugTest, metaQueryServer)
{
  GstBuffer *buf;
  GstMetaQuery *meta;

  configure (TDBG_OUTPUT_GSTDBG_I, TDBG_CAP_DISABLED, TDBG_META_QUERYSERVER);
  gst_harness_set_src_caps_str (h, STATIC_CAPS_STR);

  buf = gst_harness_create_buffer (h, 4);
  meta = gst_buffer_add_meta_query (buf);
  ASSERT_TRUE (meta != NULL);
  meta->client_id = 7;
  EXPECT_EQ (gst_harness_push (h, buf), GST_FLOW_OK);

#ifndef GST_DISABLE_GST_DEBUG
  std::vector<DebugMessage> log = gst_log ();
  ASSERT_EQ (log.size (), 1U);
  EXPECT_EQ (log[0].text, "query client-id: 7");
#endif
}

/**
 * @brief metadata=queryserver tells a buffer without a client id (negative).
 */
TEST_F (NNSTensorDebugTest, metaQueryServerNone_n)
{
  configure (TDBG_OUTPUT_GSTDBG_I, TDBG_CAP_DISABLED, TDBG_META_QUERYSERVER);
  gst_harness_set_src_caps_str (h, STATIC_CAPS_STR);

  EXPECT_EQ (push_static (4), GST_FLOW_OK);

#ifndef GST_DISABLE_GST_DEBUG
  std::vector<DebugMessage> log = gst_log ();
  ASSERT_EQ (log.size (), 1U);
  EXPECT_EQ (log[0].text, "query client-id: none");
#endif
}

/**
 * @brief The gst-debug output methods log at their levels.
 */
TEST_F (NNSTensorDebugTest, gstDebugLevels)
{
  configure (TDBG_OUTPUT_GSTDBG_I, TDBG_CAP_DISABLED, TDBG_META_TIMESTAMP);
  gst_harness_set_src_caps_str (h, STATIC_CAPS_STR);
  EXPECT_EQ (push_static (4), GST_FLOW_OK);

  g_object_set (h->element, "output-method", TDBG_OUTPUT_GSTDBG_W, NULL);
  EXPECT_EQ (push_static (4), GST_FLOW_OK);

  g_object_set (h->element, "output-method", TDBG_OUTPUT_GSTDBG_E, NULL);
  EXPECT_EQ (push_static (4), GST_FLOW_OK);

#ifndef GST_DISABLE_GST_DEBUG
  std::vector<DebugMessage> log = gst_log ();
  ASSERT_EQ (log.size (), 3U);
  EXPECT_EQ (log[0].level, GST_LEVEL_INFO);
  EXPECT_EQ (log[1].level, GST_LEVEL_WARNING);
  EXPECT_EQ (log[2].level, GST_LEVEL_ERROR);
#endif
  EXPECT_EQ (console_log ().size (), 0U);
}

/**
 * @brief The console output methods log at their levels.
 */
TEST_F (NNSTensorDebugTest, consoleLevels)
{
  configure (TDBG_OUTPUT_CONSOLE_I, TDBG_CAP_DISABLED, TDBG_META_TIMESTAMP);
  gst_harness_set_src_caps_str (h, STATIC_CAPS_STR);
  EXPECT_EQ (push_static (4), GST_FLOW_OK);

  g_object_set (h->element, "output-method", TDBG_OUTPUT_CONSOLE_W, NULL);
  EXPECT_EQ (push_static (4), GST_FLOW_OK);

  g_object_set (h->element, "output-method", TDBG_OUTPUT_CONSOLE_E, NULL);
  EXPECT_EQ (push_static (4), GST_FLOW_OK);

  /* the console is the GLib log unless the platform has a log of its own */
#if !defined(__TIZEN__) && !defined(__ANDROID__)
  std::vector<DebugMessage> log = console_log ();
  ASSERT_EQ (log.size (), 3U);
  EXPECT_EQ (log[0].level, G_LOG_LEVEL_INFO);
  EXPECT_EQ (log[1].level, G_LOG_LEVEL_WARNING);
  EXPECT_EQ (log[2].level, G_LOG_LEVEL_CRITICAL);
  EXPECT_EQ (count_containing (log, "timestamp: pts "), 3U);
#endif
#ifndef GST_DISABLE_GST_DEBUG
  EXPECT_EQ (gst_log ().size (), 0U);
#endif
}

/**
 * @brief A console and a gst-debug method can be used together.
 */
TEST_F (NNSTensorDebugTest, consoleAndGstDebug)
{
  configure (TDBG_OUTPUT_CONSOLE_W | TDBG_OUTPUT_GSTDBG_I, TDBG_CAP_SHOW_UPDATE,
      TDBG_META_DISABLED);
  gst_harness_set_src_caps_str (h, STATIC_CAPS_STR);
  EXPECT_EQ (push_static (4), GST_FLOW_OK);

#if !defined(__TIZEN__) && !defined(__ANDROID__)
  std::vector<DebugMessage> console = console_log ();
  ASSERT_EQ (console.size (), 1U);
  EXPECT_EQ (console[0].level, G_LOG_LEVEL_WARNING);
  EXPECT_EQ (console[0].text.find ("caps: other/tensors"), 0U) << console[0].text;
#endif
#ifndef GST_DISABLE_GST_DEBUG
  std::vector<DebugMessage> log = gst_log ();
  ASSERT_EQ (log.size (), 1U);
  EXPECT_EQ (log[0].level, GST_LEVEL_INFO);
  EXPECT_EQ (log[0].text.find ("caps: other/tensors"), 0U) << log[0].text;
#endif
}

/**
 * @brief output-method=disabled writes nothing (negative).
 */
TEST_F (NNSTensorDebugTest, outputDisabled_n)
{
  configure (TDBG_OUTPUT_DISABLED, TDBG_CAP_SHOW_ALWAYS,
      TDBG_META_TIMESTAMP | TDBG_META_QUERYSERVER);
  gst_harness_set_src_caps_str (h, STATIC_CAPS_STR);

  EXPECT_EQ (push_static (4), GST_FLOW_OK);
  EXPECT_EQ (gst_harness_buffers_received (h), 1U);

  EXPECT_EQ (gst_log ().size (), 0U);
  EXPECT_EQ (console_log ().size (), 0U);
  expect_collected ();
}

/**
 * @brief The output methods that are not supported yet write nothing
 *        (negative).
 */
TEST_F (NNSTensorDebugTest, outputNotSupported_n)
{
  configure (TDBG_OUTPUT_CIRCULARBUF | TDBG_OUTPUT_FILEWRITE,
      TDBG_CAP_SHOW_ALWAYS, TDBG_META_TIMESTAMP);
  gst_harness_set_src_caps_str (h, STATIC_CAPS_STR);

  EXPECT_EQ (push_static (4), GST_FLOW_OK);
  EXPECT_EQ (gst_harness_buffers_received (h), 1U);

  EXPECT_EQ (gst_log ().size (), 0U);
  EXPECT_EQ (console_log ().size (), 0U);
  expect_collected ();
}

/**
 * @brief capability=disabled without metadata writes nothing (negative).
 */
TEST_F (NNSTensorDebugTest, capsDisabled_n)
{
  configure (TDBG_OUTPUT_GSTDBG_I | TDBG_OUTPUT_CONSOLE_I, TDBG_CAP_DISABLED, TDBG_META_DISABLED);
  gst_harness_set_src_caps_str (h, FLEXIBLE_CAPS_STR);

  EXPECT_EQ (push_with_header ("4:1:1:1", _NNS_UINT8, _NNS_TENSOR_FORMAT_FLEXIBLE, 0),
      GST_FLOW_OK);
  EXPECT_EQ (gst_harness_buffers_received (h), 1U);

  EXPECT_EQ (gst_log ().size (), 0U);
  EXPECT_EQ (console_log ().size (), 0U);
  expect_collected ();
}

/**
 * @brief The caps are logged again when the element restarts.
 */
TEST_F (NNSTensorDebugTest, capsUpdatesRestart)
{
  configure (TDBG_OUTPUT_GSTDBG_I, TDBG_CAP_SHOW_UPDATE, TDBG_META_DISABLED);
  gst_harness_set_src_caps_str (h, STATIC_CAPS_STR);
  EXPECT_EQ (push_static (4), GST_FLOW_OK);

  EXPECT_EQ (gst_element_set_state (h->element, GST_STATE_NULL), GST_STATE_CHANGE_SUCCESS);
  gst_harness_play (h);
  gst_harness_set_src_caps_str (h, STATIC_CAPS_STR);
  EXPECT_EQ (push_static (4), GST_FLOW_OK);

#ifndef GST_DISABLE_GST_DEBUG
  EXPECT_EQ (count_containing (gst_log (), "caps: other/tensors"), 2U);
#endif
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
