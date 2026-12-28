/**
 * @file        unittest_aggregator.cc
 * @date        17 Sep 2026
 * @brief       Unit test for tensor_aggregator buffer ownership, input size, property races and caps
 * @see         https://github.com/nnstreamer/nnstreamer
 * @author      MyungJoo Ham <myungjoo.ham@samsung.com>
 * @bug         No known bugs
 */

#include <gtest/gtest.h>
#include <glib.h>
#include <gst/check/gstharness.h>
#include <gst/gst.h>
#include <nnstreamer_util.h>
#include <string.h>
#include <tensor_common.h>
#include <tensor_meta.h>

/** @brief Number of int32 elements in a 3:4:2:2 tensor */
#define AGGR_NUM_ELEMENTS (48U)

/**
 * @brief Test input: two frames of 3:4:1:2 along frames-dim 2, one 3:4:2:2 tensor.
 */
static const gint aggr_input[AGGR_NUM_ELEMENTS]
    = { 1101, 1102, 1103, 1104, 1105, 1106, 1107, 1108, 1109, 1110, 1111, 1112,
        1113, 1114, 1115, 1116, 1117, 1118, 1119, 1120, 1121, 1122, 1123, 1124,
        2101, 2102, 2103, 2104, 2105, 2106, 2107, 2108, 2109, 2110, 2111, 2112,
        2113, 2114, 2115, 2116, 2117, 2118, 2119, 2120, 2121, 2122, 2123, 2124 };

/**
 * @brief The input above concatenated along frames-dim 2.
 */
static const gint aggr_concat[AGGR_NUM_ELEMENTS]
    = { 1101, 1102, 1103, 1104, 1105, 1106, 1107, 1108, 1109, 1110, 1111, 1112,
        2101, 2102, 2103, 2104, 2105, 2106, 2107, 2108, 2109, 2110, 2111, 2112,
        1113, 1114, 1115, 1116, 1117, 1118, 1119, 1120, 1121, 1122, 1123, 1124,
        2113, 2114, 2115, 2116, 2117, 2118, 2119, 2120, 2121, 2122, 2123, 2124 };

/**
 * @brief Create the caps of a single tensor with the given dimension, frames per second and type.
 */
static GstCaps *
_aggr_caps_new (const gchar *dim, gint fps = 0, tensor_type type = _NNS_INT32)
{
  GstCaps *caps;
  GstTensorsConfig config;

  gst_tensors_config_init (&config);
  config.info.num_tensors = 1;
  config.info.info[0].type = type;
  gst_tensor_parse_dimension (dim, config.info.info[0].dimension);
  config.rate_n = fps;
  config.rate_d = 1;

  caps = gst_tensors_caps_from_config (&config);
  gst_tensors_config_free (&config);

  return caps;
}

/**
 * @brief Create a harness for tensor_aggregator with a 3:4:2:2 int32 input.
 */
static GstHarness *
_aggr_harness_new (guint frames_in, guint frames_out, gboolean concat)
{
  GstHarness *h;

  h = gst_harness_new ("tensor_aggregator");
  g_object_set (h->element, "frames-in", frames_in, "frames-out", frames_out,
      "frames-dim", 2, "concat", concat, NULL);

  gst_harness_set_src_caps (h, _aggr_caps_new ("3:4:2:2"));

  return h;
}

/**
 * @brief Create a buffer holding the first @a num elements of the test input.
 */
static GstBuffer *
_aggr_buffer_new (GstHarness *h, guint num)
{
  GstBuffer *buf;

  buf = gst_harness_create_buffer (h, sizeof (gint) * num);
  gst_buffer_fill (buf, 0, aggr_input, sizeof (gint) * num);

  return buf;
}

/**
 * @brief Weak-reference callback marking a buffer or a memory as released.
 */
static void
_aggr_released (gpointer data, GstMiniObject *)
{
  *((gboolean *) data) = TRUE;
}

/**
 * @brief Check that a buffer holds exactly the expected int32 elements.
 */
static void
_aggr_check_data (GstBuffer *buf, const gint *expected)
{
  GstMapInfo map;

  ASSERT_TRUE (gst_buffer_map (buf, &map, GST_MAP_READ));
  EXPECT_EQ (map.size, sizeof (gint) * AGGR_NUM_ELEMENTS);
  if (map.size == sizeof (gint) * AGGR_NUM_ELEMENTS) {
    EXPECT_EQ (memcmp (map.data, expected, map.size), 0);
  }
  gst_buffer_unmap (buf, &map);
}

/**
 * @brief Concatenating a buffer the element owns alone happens in place.
 */
TEST (testTensorAggregatorOwnership, concatWritableInput)
{
  GstHarness *h;
  GstBuffer *in, *out;
  gboolean released = FALSE;

  h = _aggr_harness_new (2, 2, TRUE);

  in = _aggr_buffer_new (h, AGGR_NUM_ELEMENTS);
  gst_mini_object_weak_ref (GST_MINI_OBJECT_CAST (in), _aggr_released, &released);

  EXPECT_EQ (gst_harness_push (h, in), GST_FLOW_OK);
  ASSERT_EQ (gst_harness_buffers_received (h), 1U);

  out = gst_harness_pull (h);
  /* The element owns the buffer alone, so it must concatenate it without a copy. */
  EXPECT_FALSE (released);
  EXPECT_EQ (out, in);
  _aggr_check_data (out, aggr_concat);
  gst_buffer_unref (out);

  gst_harness_teardown (h);
}

/**
 * @brief Concatenating a shared buffer pushes a new buffer and leaves the shared one untouched.
 */
TEST (testTensorAggregatorOwnership, concatSharedInput)
{
  GstHarness *h;
  GstBuffer *in, *out;

  h = _aggr_harness_new (2, 2, TRUE);

  in = _aggr_buffer_new (h, AGGR_NUM_ELEMENTS);
  gst_buffer_ref (in);

  EXPECT_EQ (gst_harness_push (h, in), GST_FLOW_OK);
  ASSERT_EQ (gst_harness_buffers_received (h), 1U);

  out = gst_harness_pull (h);
  /* If the element pushed the input, it gave away the reference held here. */
  ASSERT_NE (out, in);
  _aggr_check_data (out, aggr_concat);
  gst_buffer_unref (out);

  EXPECT_EQ (GST_MINI_OBJECT_REFCOUNT_VALUE (in), 1);
  _aggr_check_data (in, aggr_input);
  gst_buffer_unref (in);

  gst_harness_teardown (h);
}

/**
 * @brief Without concatenation a shared buffer passes through as it is.
 */
TEST (testTensorAggregatorOwnership, noConcatSharedInput)
{
  GstHarness *h;
  GstBuffer *in, *out;

  h = _aggr_harness_new (2, 2, FALSE);

  in = _aggr_buffer_new (h, AGGR_NUM_ELEMENTS);
  gst_buffer_ref (in);

  EXPECT_EQ (gst_harness_push (h, in), GST_FLOW_OK);
  ASSERT_EQ (gst_harness_buffers_received (h), 1U);

  out = gst_harness_pull (h);
  EXPECT_EQ (out, in);
  EXPECT_EQ (GST_MINI_OBJECT_REFCOUNT_VALUE (in), 2);
  _aggr_check_data (out, aggr_input);
  gst_buffer_unref (out);
  gst_buffer_unref (in);

  gst_harness_teardown (h);
}

/**
 * @brief A buffer of a wrong size is released when the element refuses it.
 */
TEST (testTensorAggregatorOwnership, invalidFrameSize_n)
{
  GstHarness *h;
  GstBuffer *in;

  h = _aggr_harness_new (2, 2, TRUE);

  in = _aggr_buffer_new (h, AGGR_NUM_ELEMENTS - 2);
  gst_buffer_ref (in);

  EXPECT_EQ (gst_harness_push (h, in), GST_FLOW_ERROR);
  EXPECT_EQ (gst_harness_buffers_received (h), 0U);
  EXPECT_EQ (GST_MINI_OBJECT_REFCOUNT_VALUE (in), 1);
  gst_buffer_unref (in);

  gst_harness_teardown (h);
}

/**
 * @brief Frame bytes of the test input: a 3:4:1:2 int32 tensor.
 */
#define AGGR_FRAME_SIZE (sizeof (gint) * AGGR_NUM_ELEMENTS / 2)

/**
 * @brief Push a buffer of @a size bytes, check the element refuses and releases
 * it, and check the element still aggregates valid input afterwards.
 */
static void
_aggr_test_refused_size (guint frames_in, guint frames_out, gsize size)
{
  GstHarness *h;
  GstBuffer *in, *out;
  GstMapInfo map;
  gsize off, expected;
  guint i;

  h = _aggr_harness_new (frames_in, frames_out, FALSE);

  if (size > 0U) {
    in = gst_harness_create_buffer (h, size);
    gst_buffer_fill (in, 0, aggr_input, MIN (size, sizeof (aggr_input)));
  } else {
    in = gst_buffer_new ();
  }
  gst_buffer_ref (in);

  EXPECT_EQ (gst_harness_push (h, in), GST_FLOW_ERROR);
  EXPECT_EQ (gst_harness_buffers_received (h), 0U);
  EXPECT_EQ (GST_MINI_OBJECT_REFCOUNT_VALUE (in), 1);
  gst_buffer_unref (in);

  /* The refused buffer must leave nothing behind: valid input still aggregates from frame 0. */
  for (i = 0; i * frames_in < frames_out; i++) {
    EXPECT_EQ (gst_harness_push (h, _aggr_buffer_new (h, AGGR_NUM_ELEMENTS)), GST_FLOW_OK);
  }
  ASSERT_GE (gst_harness_buffers_received (h), 1U);

  out = gst_harness_pull (h);
  expected = AGGR_FRAME_SIZE * frames_out;
  ASSERT_TRUE (gst_buffer_map (out, &map, GST_MAP_READ));
  EXPECT_EQ (map.size, expected);
  if (map.size == expected) {
    for (off = 0; off < expected; off += sizeof (aggr_input)) {
      EXPECT_EQ (
          memcmp (map.data + off, aggr_input, MIN (expected - off, sizeof (aggr_input))), 0);
    }
  }
  gst_buffer_unmap (out, &map);
  gst_buffer_unref (out);

  gst_harness_teardown (h);
}

/**
 * @brief A buffer smaller than frames-in bytes is refused instead of aborting (#4960 G5).
 */
TEST (testTensorAggregatorInputSize, smallerThanFramesIn_n)
{
  _aggr_test_refused_size (2, 4, 1);
}

/**
 * @brief An empty buffer is refused without a critical warning.
 */
TEST (testTensorAggregatorInputSize, emptyBuffer_n)
{
  _aggr_test_refused_size (2, 4, 0);
}

/**
 * @brief A buffer a few bytes larger than the tensor is refused instead of misaligning the frames.
 */
TEST (testTensorAggregatorInputSize, largerThanTensor_n)
{
  _aggr_test_refused_size (2, 1, sizeof (aggr_input) + 1);
}

/**
 * @brief A buffer holding frames-in whole frames short of the tensor is refused.
 */
TEST (testTensorAggregatorInputSize, oneFrameShort_n)
{
  _aggr_test_refused_size (2, 4, AGGR_FRAME_SIZE);
}

/**
 * @brief Valid input aggregates across buffers on the adapter path.
 */
TEST (testTensorAggregatorInputSize, validInput)
{
  GstHarness *h;
  GstBuffer *out;
  GstMapInfo map;

  h = _aggr_harness_new (2, 4, FALSE);

  EXPECT_EQ (gst_harness_push (h, _aggr_buffer_new (h, AGGR_NUM_ELEMENTS)), GST_FLOW_OK);
  EXPECT_EQ (gst_harness_buffers_received (h), 0U);
  EXPECT_EQ (gst_harness_push (h, _aggr_buffer_new (h, AGGR_NUM_ELEMENTS)), GST_FLOW_OK);
  ASSERT_EQ (gst_harness_buffers_received (h), 1U);

  out = gst_harness_pull (h);
  ASSERT_TRUE (gst_buffer_map (out, &map, GST_MAP_READ));
  EXPECT_EQ (map.size, 2 * sizeof (aggr_input));
  if (map.size == 2 * sizeof (aggr_input)) {
    EXPECT_EQ (memcmp (map.data, aggr_input, sizeof (aggr_input)), 0);
    EXPECT_EQ (memcmp (map.data + sizeof (aggr_input), aggr_input, sizeof (aggr_input)), 0);
  }
  gst_buffer_unmap (out, &map);
  gst_buffer_unref (out);

  gst_harness_teardown (h);
}

/**
 * @brief Meta that sets an element property when its buffer is copied.
 * tensor_aggregator copies the buffer to concatenate, so the property changes
 * while the concatenation of that buffer is running.
 */
typedef struct {
  GstMeta meta;
  GstElement *element; /**< element whose property is set */
  const gchar *name; /**< property name */
  guint value; /**< property value */
} AggrSetPropMeta;

/**
 * @brief Get the API type of AggrSetPropMeta.
 */
static GType
_aggr_set_prop_meta_api_get_type (void)
{
  static GType type = 0;
  static const gchar *tags[] = { NULL };

  if (g_once_init_enter (&type)) {
    GType t = gst_meta_api_type_register ("AggrSetPropMetaAPI", tags);
    g_once_init_leave (&type, t);
  }

  return type;
}

/**
 * @brief Initialize an AggrSetPropMeta.
 */
static gboolean
_aggr_set_prop_meta_init (GstMeta *meta, gpointer, GstBuffer *)
{
  AggrSetPropMeta *m = (AggrSetPropMeta *) meta;

  m->element = NULL;
  m->name = NULL;
  m->value = 0;

  return TRUE;
}

/**
 * @brief Set the property when the buffer is copied; the meta is not copied.
 */
static gboolean
_aggr_set_prop_meta_transform (GstBuffer *, GstMeta *meta, GstBuffer *, GQuark, gpointer)
{
  AggrSetPropMeta *m = (AggrSetPropMeta *) meta;

  if (m->element)
    g_object_set (m->element, m->name, m->value, NULL);

  return TRUE;
}

/**
 * @brief Get the info of AggrSetPropMeta.
 */
static const GstMetaInfo *
_aggr_set_prop_meta_get_info (void)
{
  static const GstMetaInfo *info = NULL;

  if (g_once_init_enter (&info)) {
    const GstMetaInfo *i = gst_meta_register (_aggr_set_prop_meta_api_get_type (),
        "AggrSetPropMeta", sizeof (AggrSetPropMeta), _aggr_set_prop_meta_init,
        NULL, _aggr_set_prop_meta_transform);
    g_once_init_leave (&info, i);
  }

  return info;
}

/**
 * @brief Push one buffer of the test input whose concatenation sets property
 * @a name to @a value midway, and check the output is concatenated with the
 * property values the buffer started with.
 */
static void
_aggr_test_racing_prop (GstHarness *h, const gchar *name, guint value)
{
  GstBuffer *in, *out;
  AggrSetPropMeta *meta;
  guint current = 0;

  in = _aggr_buffer_new (h, AGGR_NUM_ELEMENTS);
  meta = (AggrSetPropMeta *) gst_buffer_add_meta (in, _aggr_set_prop_meta_get_info (), NULL);
  ASSERT_TRUE (meta != NULL);
  meta->element = h->element;
  meta->name = name;
  meta->value = value;

  EXPECT_EQ (gst_harness_push (h, in), GST_FLOW_OK);
  g_object_get (h->element, name, &current, NULL);
  EXPECT_EQ (current, value);
  ASSERT_EQ (gst_harness_buffers_received (h), 1U);

  out = gst_harness_pull (h);
  _aggr_check_data (out, aggr_concat);
  gst_buffer_unref (out);
}

/**
 * @brief Raising frames-out while a buffer is concatenated does not make the
 * concatenation read or write past the buffer (#4960 G11).
 */
TEST (testTensorAggregatorRace, framesOutDuringConcat_n)
{
  GstHarness *h;

  h = _aggr_harness_new (2, 2, TRUE);
  _aggr_test_racing_prop (h, "frames-out", 4);
  gst_harness_teardown (h);
}

/**
 * @brief Changing frames-dim while a buffer is concatenated does not change the
 * layout of that buffer (#4960 G11).
 */
TEST (testTensorAggregatorRace, framesDimDuringConcat_n)
{
  GstHarness *h;

  h = _aggr_harness_new (2, 2, TRUE);
  _aggr_test_racing_prop (h, "frames-dim", 0);
  gst_harness_teardown (h);
}

/**
 * @brief A frames-dim set while a buffer is concatenated applies from the next buffer.
 */
TEST (testTensorAggregatorRace, framesDimNextBuffer)
{
  GstHarness *h;
  GstBuffer *out;

  h = _aggr_harness_new (2, 2, TRUE);
  _aggr_test_racing_prop (h, "frames-dim", 3);

  /* Frames stacked on the outermost axis need no concatenation: the input passes as it is. */
  EXPECT_EQ (gst_harness_push (h, _aggr_buffer_new (h, AGGR_NUM_ELEMENTS)), GST_FLOW_OK);
  ASSERT_EQ (gst_harness_buffers_received (h), 2U);
  out = gst_harness_pull (h);
  _aggr_check_data (out, aggr_input);
  gst_buffer_unref (out);

  gst_harness_teardown (h);
}

#ifdef __TIZEN__
/**
 * @brief Memory of the allocator below.
 */
typedef struct {
  GstMemory mem;
  gpointer data;
} AggrReadOnlyMemory;

/**
 * @brief Allocator whose memory maps for reading only (or not at all), to fail concatenation.
 */
typedef struct {
  GstAllocator parent;
  gboolean refuse_read; /**< refuse read maps too */
} AggrReadOnlyAllocator;

/**
 * @brief Class of AggrReadOnlyAllocator.
 */
typedef struct {
  GstAllocatorClass parent_class;
} AggrReadOnlyAllocatorClass;

G_DEFINE_TYPE (AggrReadOnlyAllocator, aggr_read_only_allocator, GST_TYPE_ALLOCATOR);

/**
 * @brief Create a memory of AggrReadOnlyAllocator.
 */
static GstMemory *
_aggr_ro_memory_new (GstAllocator *allocator, GstMemory *parent, gpointer data,
    gsize maxsize, gsize offset, gsize size)
{
  AggrReadOnlyMemory *mem = g_new0 (AggrReadOnlyMemory, 1);

  gst_memory_init (GST_MEMORY_CAST (mem), (GstMemoryFlags) 0, allocator, parent,
      maxsize, 0, offset, size);
  mem->data = data;

  return GST_MEMORY_CAST (mem);
}

/**
 * @brief Map a memory of AggrReadOnlyAllocator; writing (and reading, if set) is refused.
 */
static gpointer
_aggr_ro_memory_map (GstMemory *mem, gsize, GstMapFlags flags)
{
  if ((flags & GST_MAP_WRITE) || ((AggrReadOnlyAllocator *) mem->allocator)->refuse_read)
    return NULL;

  return ((AggrReadOnlyMemory *) mem)->data;
}

/**
 * @brief Unmap a memory of AggrReadOnlyAllocator.
 */
static void
_aggr_ro_memory_unmap (GstMemory *)
{
}

/**
 * @brief Copy a memory of AggrReadOnlyAllocator into the same allocator.
 */
static GstMemory *
_aggr_ro_memory_copy (GstMemory *mem, gssize offset, gssize size)
{
  gsize len = (size == -1) ? mem->size - offset : (gsize) size;
  gpointer data = _g_memdup (
      (guint8 *) ((AggrReadOnlyMemory *) mem)->data + mem->offset + offset, len);

  return _aggr_ro_memory_new (mem->allocator, NULL, data, len, 0, len);
}

/**
 * @brief Share a memory of AggrReadOnlyAllocator.
 */
static GstMemory *
_aggr_ro_memory_share (GstMemory *mem, gssize offset, gssize size)
{
  GstMemory *parent = mem->parent ? mem->parent : mem;
  gsize len = (size == -1) ? mem->size - offset : (gsize) size;

  return _aggr_ro_memory_new (mem->allocator, parent,
      ((AggrReadOnlyMemory *) mem)->data, mem->maxsize, mem->offset + offset, len);
}

/**
 * @brief Free a memory of AggrReadOnlyAllocator.
 */
static void
aggr_read_only_allocator_free (GstAllocator *, GstMemory *mem)
{
  if (mem->parent == NULL)
    g_free (((AggrReadOnlyMemory *) mem)->data);
  g_free (mem);
}

/**
 * @brief Initialize the class of AggrReadOnlyAllocator.
 */
static void
aggr_read_only_allocator_class_init (AggrReadOnlyAllocatorClass *klass)
{
  GST_ALLOCATOR_CLASS (klass)->free = aggr_read_only_allocator_free;
}

/**
 * @brief Initialize an AggrReadOnlyAllocator.
 */
static void
aggr_read_only_allocator_init (AggrReadOnlyAllocator *self)
{
  GstAllocator *allocator = GST_ALLOCATOR_CAST (self);

  allocator->mem_type = "AggrReadOnly";
  allocator->mem_map = _aggr_ro_memory_map;
  allocator->mem_unmap = _aggr_ro_memory_unmap;
  allocator->mem_copy = _aggr_ro_memory_copy;
  allocator->mem_share = _aggr_ro_memory_share;
  GST_OBJECT_FLAG_SET (allocator, GST_ALLOCATOR_FLAG_CUSTOM_ALLOC);
}

/**
 * @brief Push a buffer that cannot be concatenated and check it is released.
 */
static void
_aggr_test_concat_map_failure (gboolean refuse_read)
{
  GstHarness *h;
  GstAllocator *allocator;
  GstMemory *mem;
  GstBuffer *in;
  gsize size = sizeof (gint) * AGGR_NUM_ELEMENTS;
  gboolean released = FALSE;

  h = _aggr_harness_new (2, 2, TRUE);

  allocator = GST_ALLOCATOR_CAST (
      g_object_new (aggr_read_only_allocator_get_type (), NULL));
  ((AggrReadOnlyAllocator *) allocator)->refuse_read = refuse_read;
  mem = _aggr_ro_memory_new (allocator, NULL, _g_memdup (aggr_input, size), size, 0, size);
  gst_mini_object_weak_ref (GST_MINI_OBJECT_CAST (mem), _aggr_released, &released);
  in = gst_buffer_new ();
  gst_buffer_append_memory (in, mem);

  EXPECT_EQ (gst_harness_push (h, in), GST_FLOW_ERROR);
  EXPECT_EQ (gst_harness_buffers_received (h), 0U);
  /* Nothing else holds the buffer, so its memory must be gone once the push returns. */
  EXPECT_TRUE (released);

  gst_harness_teardown (h);
  gst_object_unref (allocator);
}

/**
 * @brief A buffer that cannot be mapped for writing is released when the element refuses it.
 * @note ml_logf aborts on Linux distros, so the refusal returns only on Tizen.
 */
TEST (testTensorAggregatorOwnership, concatMapFailure_n)
{
  _aggr_test_concat_map_failure (FALSE);
}

/**
 * @brief A buffer that cannot be mapped at all is released when the element refuses it.
 * @note ml_logf aborts on Linux distros, so the refusal returns only on Tizen.
 */
TEST (testTensorAggregatorOwnership, concatSourceMapFailure_n)
{
  _aggr_test_concat_map_failure (TRUE);
}
#endif /* __TIZEN__ */

/**
 * @brief Send a caps event with the tensor caps of @a dim to the sink pad of
 * the element, return whether the element accepted it.
 */
static gboolean
_aggr_send_caps (GstHarness *h, const gchar *dim)
{
  GstPad *sinkpad;
  GstCaps *caps;
  gboolean handled;

  sinkpad = gst_element_get_static_pad (h->element, "sink");
  caps = _aggr_caps_new (dim);
  handled = gst_pad_send_event (sinkpad, gst_event_new_caps (caps));
  gst_caps_unref (caps);
  gst_object_unref (sinkpad);

  return handled;
}

/**
 * @brief Push a time segment, for a harness without source caps.
 */
static void
_aggr_push_segment (GstHarness *h)
{
  GstSegment segment;

  gst_segment_init (&segment, GST_FORMAT_TIME);
  EXPECT_TRUE (gst_harness_push_event (h, gst_event_new_segment (&segment)));
}

/**
 * @brief Check whether the current caps of @a pad can intersect the tensor caps of @a dim.
 */
static gboolean
_aggr_pad_caps_match (GstPad *pad, const gchar *dim)
{
  GstCaps *caps, *expected;
  gboolean match;

  caps = gst_pad_get_current_caps (pad);
  if (caps == NULL)
    return FALSE;

  expected = _aggr_caps_new (dim);
  match = gst_caps_can_intersect (caps, expected);
  gst_caps_unref (expected);
  gst_caps_unref (caps);

  return match;
}

/**
 * @brief Push a buffer to an aggregator whose caps are not negotiated, and
 * check the element refuses and releases it instead of aborting.
 */
static void
_aggr_test_refused_buffer (GstHarness *h)
{
  GstBuffer *in;

  _aggr_push_segment (h);

  in = _aggr_buffer_new (h, AGGR_NUM_ELEMENTS);
  gst_buffer_ref (in);
  EXPECT_EQ (gst_harness_push (h, in), GST_FLOW_NOT_NEGOTIATED);
  EXPECT_EQ (gst_harness_buffers_received (h), 0U);
  EXPECT_EQ (GST_MINI_OBJECT_REFCOUNT_VALUE (in), 1);
  gst_buffer_unref (in);
}

/**
 * @brief Send caps of @a dim to an aggregator that cannot parse them, and check
 * the element refuses them without configuring its source pad.
 */
static void
_aggr_test_refused_first_caps (guint frames_in, guint frames_flush, const gchar *dim)
{
  GstHarness *h;
  GstCaps *caps;

  h = gst_harness_new ("tensor_aggregator");
  g_object_set (h->element, "frames-in", frames_in, "frames-out", frames_in,
      "frames-flush", frames_flush, "frames-dim", 2, NULL);

  EXPECT_FALSE (_aggr_send_caps (h, dim));
  caps = gst_pad_get_current_caps (h->sinkpad);
  EXPECT_TRUE (caps == NULL);
  if (caps)
    gst_caps_unref (caps);

  _aggr_test_refused_buffer (h);

  gst_harness_teardown (h);
}

/**
 * @brief Caps whose frames-dim does not divide by frames-in are refused, not forwarded (#4960 G6).
 */
TEST (testTensorAggregatorCaps, indivisibleFramesDim_n)
{
  _aggr_test_refused_first_caps (3, 0, "3:4:2:2");
}

/**
 * @brief Caps are refused, not forwarded, when frames-flush exceeds what the element can flush.
 */
TEST (testTensorAggregatorCaps, invalidFramesFlush_n)
{
  _aggr_test_refused_first_caps (2, 5, "3:4:2:2");
}

/**
 * @brief A buffer arriving before any caps is refused instead of aborting.
 */
TEST (testTensorAggregatorCaps, bufferWithoutCaps_n)
{
  GstHarness *h;

  h = gst_harness_new ("tensor_aggregator");
  _aggr_test_refused_buffer (h);
  gst_harness_teardown (h);
}

/**
 * @brief Valid caps configure the source pad with the aggregated dimension.
 */
TEST (testTensorAggregatorCaps, validCaps)
{
  GstHarness *h;

  h = gst_harness_new ("tensor_aggregator");
  g_object_set (h->element, "frames-in", 2, "frames-out", 4, "frames-dim", 2, NULL);

  EXPECT_TRUE (_aggr_send_caps (h, "3:4:2:2"));
  EXPECT_TRUE (_aggr_pad_caps_match (h->sinkpad, "3:4:4:2"));

  gst_harness_teardown (h);
}

/**
 * @brief Refused renegotiation keeps the negotiated configuration, and valid
 * caps still renegotiate afterwards.
 */
TEST (testTensorAggregatorCaps, refusedRenegotiation_n)
{
  GstHarness *h;
  GstCaps *caps, *expected;
  GstBuffer *out;

  h = _aggr_harness_new (2, 4, FALSE);
  ASSERT_TRUE (_aggr_pad_caps_match (h->sinkpad, "3:4:4:2"));

  /* dimension[2] = 3 does not divide by frames-in 2. */
  EXPECT_FALSE (_aggr_send_caps (h, "3:4:3:2"));
  EXPECT_TRUE (_aggr_pad_caps_match (h->sinkpad, "3:4:4:2"));
  EXPECT_FALSE (_aggr_pad_caps_match (h->sinkpad, "3:4:3:2"));

  /* The sink pad still offers the negotiated input, not the refused one. */
  caps = gst_pad_peer_query_caps (h->srcpad, NULL);
  ASSERT_TRUE (caps != NULL);
  expected = _aggr_caps_new ("3:4:2:2");
  EXPECT_TRUE (gst_caps_can_intersect (caps, expected));
  gst_caps_unref (expected);
  expected = _aggr_caps_new ("3:4:3:2");
  EXPECT_FALSE (gst_caps_can_intersect (caps, expected));
  gst_caps_unref (expected);
  gst_caps_unref (caps);

  /* Input of the negotiated caps still aggregates. */
  EXPECT_EQ (gst_harness_push (h, _aggr_buffer_new (h, AGGR_NUM_ELEMENTS)), GST_FLOW_OK);
  EXPECT_EQ (gst_harness_push (h, _aggr_buffer_new (h, AGGR_NUM_ELEMENTS)), GST_FLOW_OK);
  ASSERT_EQ (gst_harness_buffers_received (h), 1U);

  out = gst_harness_pull (h);
  EXPECT_EQ (gst_buffer_get_size (out), 2 * sizeof (aggr_input));
  gst_buffer_unref (out);

  /* The refusal is not sticky: valid caps renegotiate afterwards. */
  EXPECT_TRUE (_aggr_send_caps (h, "3:4:4:2"));
  EXPECT_TRUE (_aggr_pad_caps_match (h->sinkpad, "3:4:8:2"));

  gst_harness_teardown (h);
}

/**
 * @brief Push two buffers of the first @a num test elements, pull the
 * aggregated buffer and check its size against the negotiated source caps.
 */
static void
_aggr_test_output_follows_caps (GstHarness *h, guint num)
{
  GstBuffer *out;
  GstCaps *caps;
  GstTensorsConfig config;
  GstMapInfo map;
  gboolean mapped;
  guint received;

  received = gst_harness_buffers_received (h);
  EXPECT_EQ (gst_harness_push (h, _aggr_buffer_new (h, num)), GST_FLOW_OK);
  EXPECT_EQ (gst_harness_push (h, _aggr_buffer_new (h, num)), GST_FLOW_OK);
  ASSERT_EQ (gst_harness_buffers_received (h), received + 1);

  caps = gst_pad_get_current_caps (h->sinkpad);
  ASSERT_TRUE (caps != NULL);
  EXPECT_TRUE (gst_tensors_config_from_caps (&config, caps, TRUE));
  gst_caps_unref (caps);

  out = gst_harness_pull (h);
  EXPECT_EQ (gst_buffer_get_size (out), gst_tensors_info_get_size (&config.info, 0));
  EXPECT_EQ (gst_buffer_get_size (out), 2 * sizeof (gint) * num);

  mapped = gst_buffer_map (out, &map, GST_MAP_READ);
  EXPECT_TRUE (mapped);
  if (mapped) {
    if (map.size == 2 * sizeof (gint) * num) {
      EXPECT_EQ (memcmp (map.data, aggr_input, sizeof (gint) * num), 0);
      EXPECT_EQ (memcmp (map.data + sizeof (gint) * num, aggr_input, sizeof (gint) * num), 0);
    }
    gst_buffer_unmap (out, &map);
  }

  gst_buffer_unref (out);
  gst_tensors_config_free (&config);
}

/**
 * @brief The default frames-dim stacks frames on the outermost dimension of
 * the input, so the output buffer matches the source caps (#5183 A2).
 */
TEST (testTensorAggregatorCaps, defaultFramesDim)
{
  GstHarness *h;

  h = gst_harness_new ("tensor_aggregator");
  g_object_set (h->element, "frames-out", 2, NULL);
  gst_harness_set_src_caps (h, _aggr_caps_new ("3:4:2:1"));

  EXPECT_TRUE (_aggr_pad_caps_match (h->sinkpad, "3:4:2:2"));
  _aggr_test_output_follows_caps (h, 24U);

  /* The outermost dimension follows the rank of renegotiated input. */
  EXPECT_TRUE (_aggr_send_caps (h, "3:4:2"));
  EXPECT_TRUE (_aggr_pad_caps_match (h->sinkpad, "3:4:4"));
  _aggr_test_output_follows_caps (h, 24U);

  EXPECT_TRUE (_aggr_send_caps (h, "24"));
  EXPECT_TRUE (_aggr_pad_caps_match (h->sinkpad, "48"));
  _aggr_test_output_follows_caps (h, 24U);

  gst_harness_teardown (h);
}

/**
 * @brief The default frames-dim splits the outermost dimension of the input
 * into frames-in frames, with and without the adapter.
 */
TEST (testTensorAggregatorCaps, defaultFramesDimMultiFrames)
{
  GstHarness *h;
  GstBuffer *out;

  h = gst_harness_new ("tensor_aggregator");
  g_object_set (h->element, "frames-in", 2, "frames-out", 4, NULL);
  gst_harness_set_src_caps (h, _aggr_caps_new ("3:4:2:2"));

  EXPECT_TRUE (_aggr_pad_caps_match (h->sinkpad, "3:4:2:4"));
  _aggr_test_output_follows_caps (h, AGGR_NUM_ELEMENTS);

  /* frames-in == frames-out pushes the input as is. */
  g_object_set (h->element, "frames-out", 2, NULL);
  EXPECT_TRUE (_aggr_send_caps (h, "3:4:2:2"));
  EXPECT_TRUE (_aggr_pad_caps_match (h->sinkpad, "3:4:2:2"));

  EXPECT_EQ (gst_harness_push (h, _aggr_buffer_new (h, AGGR_NUM_ELEMENTS)), GST_FLOW_OK);
  out = gst_harness_pull (h);
  ASSERT_TRUE (out != NULL);
  _aggr_check_data (out, aggr_input);
  gst_buffer_unref (out);

  gst_harness_teardown (h);
}

/**
 * @brief A frames-dim beyond the input rank stacks frames on the outermost
 * dimension, and applies as set once the input rank reaches it.
 */
TEST (testTensorAggregatorCaps, framesDimBeyondRank)
{
  GstHarness *h;

  h = gst_harness_new ("tensor_aggregator");
  g_object_set (h->element, "frames-out", 2, "frames-dim", 3, NULL);
  gst_harness_set_src_caps (h, _aggr_caps_new ("3:4:2"));

  EXPECT_TRUE (_aggr_pad_caps_match (h->sinkpad, "3:4:4"));
  _aggr_test_output_follows_caps (h, 24U);

  EXPECT_TRUE (_aggr_send_caps (h, "3:4:2:1"));
  EXPECT_TRUE (_aggr_pad_caps_match (h->sinkpad, "3:4:2:2"));
  _aggr_test_output_follows_caps (h, 24U);

  gst_harness_teardown (h);
}

/**
 * @brief With the default frames-dim, frames-in must divide the outermost
 * dimension of the input, not an unused dimension beyond its rank.
 */
TEST (testTensorAggregatorCaps, defaultFramesDimIndivisible_n)
{
  GstHarness *h;

  h = gst_harness_new ("tensor_aggregator");
  g_object_set (h->element, "frames-in", 2, "frames-out", 4, NULL);

  /* dimension[3] = 1 does not divide by frames-in 2. */
  EXPECT_FALSE (_aggr_send_caps (h, "3:4:2:1"));
  _aggr_test_refused_buffer (h);

  EXPECT_TRUE (_aggr_send_caps (h, "3:4:2:2"));
  EXPECT_TRUE (_aggr_pad_caps_match (h->sinkpad, "3:4:2:4"));

  gst_harness_teardown (h);
}

/**
 * @brief Set up four-frame input and output windows that advance by two frames.
 */
static GstHarness *
_overlap_new (gint fps = 0)
{
  GstHarness *h = gst_harness_new ("tensor_aggregator");
  g_object_set (h->element, "frames-in", 4, "frames-out", 4, "frames-flush", 2, NULL);
  gst_harness_set_src_caps (h, _aggr_caps_new ("4", fps));
  return h;
}

/**
 * @brief Push four consecutive frame numbers for one client, with the given PTS and DTS.
 */
static void
_overlap_push (GstHarness *h, gint start, gint64 client = 0,
    GstClockTime pts = GST_CLOCK_TIME_NONE, GstClockTime dts = GST_CLOCK_TIME_NONE)
{
  const gint data[] = { start, start + 1, start + 2, start + 3 };
  GstBuffer *buf = gst_harness_create_buffer (h, sizeof (data));
  gst_buffer_fill (buf, 0, data, sizeof (data));
  GST_BUFFER_PTS (buf) = pts;
  GST_BUFFER_DTS (buf) = dts;
  if (client)
    gst_buffer_add_meta_query (buf)->client_id = client;
  EXPECT_EQ (gst_harness_push (h, buf), GST_FLOW_OK);
}

/**
 * @brief Check PTS, DTS and all four frame numbers, including those from the previous input.
 */
static void
_overlap_check (GstHarness *h, gint start, GstClockTime pts = GST_CLOCK_TIME_NONE,
    GstClockTime dts = GST_CLOCK_TIME_NONE)
{
  GstBuffer *out = gst_harness_try_pull (h);
  ASSERT_NE (out, nullptr);
  gint data[4] = {};
  EXPECT_EQ (gst_buffer_get_size (out), sizeof (data));
  EXPECT_EQ (gst_buffer_extract (out, 0, data, sizeof (data)), sizeof (data));
  for (gint i = 0; i < 4; ++i)
    EXPECT_EQ (data[i], start + i);
  EXPECT_EQ (GST_BUFFER_PTS (out), pts);
  EXPECT_EQ (GST_BUFFER_DTS (out), dts);
  gst_buffer_unref (out);
}

/**
 * @brief Equal input and output sizes must still produce the middle window.
 */
TEST (testTensorAggregatorOverlap, equalSizes)
{
  GstHarness *h = _overlap_new ();
  _overlap_push (h, 1);
  _overlap_check (h, 1);
  _overlap_push (h, 5);
  EXPECT_EQ (gst_harness_buffers_received (h), 3U);
  _overlap_check (h, 3);
  _overlap_check (h, 5);
  gst_harness_teardown (h);
}

/**
 * @brief The middle window starts two frames after the previous input. PTS is one frame ahead of DTS.
 */
TEST (testTensorAggregatorOverlap, timestamps)
{
  GstHarness *h = _overlap_new (30);
  _overlap_push (h, 1, 0, 33333333, 0);
  _overlap_push (h, 5, 0, 166666666, 133333333);
  EXPECT_EQ (gst_harness_buffers_received (h), 3U);
  _overlap_check (h, 1, 33333333, 0);
  _overlap_check (h, 3, 99999999, 66666666);
  _overlap_check (h, 5, 166666666, 133333333);
  gst_harness_teardown (h);
}

/**
 * @brief A full stride must not bypass frames retained by the previous stride.
 */
TEST (testTensorAggregatorOverlap, noDroppedTail_n)
{
  GstHarness *h = _overlap_new ();
  _overlap_push (h, 1);
  _overlap_check (h, 1);
  g_object_set (h->element, "frames-flush", 0, NULL);
  _overlap_push (h, 5);
  _overlap_check (h, 3);
  _overlap_push (h, 9);
  _overlap_check (h, 7);
  EXPECT_EQ (gst_harness_buffers_received (h), 3U);
  gst_harness_teardown (h);
}

/**
 * @brief Interleaved clients must not share the retained half of a window.
 */
TEST (testTensorAggregatorOverlap, noCrossClientFrames_n)
{
  GstHarness *h = _overlap_new ();
  _overlap_push (h, 1, 10);
  _overlap_push (h, 101, 20);
  _overlap_check (h, 1);
  _overlap_check (h, 101);
  _overlap_push (h, 5, 10);
  _overlap_check (h, 3);
  _overlap_check (h, 5);
  _overlap_push (h, 105, 20);
  _overlap_check (h, 103);
  _overlap_check (h, 105);
  EXPECT_EQ (gst_harness_buffers_received (h), 6U);
  gst_harness_teardown (h);
}

/**
 * @brief Frames retained before a layout change must not enter the new window.
 */
TEST (testTensorAggregatorOverlap, noOldLayout_n)
{
  GstHarness *h = _overlap_new ();
  _overlap_push (h, 1);
  _overlap_check (h, 1);

  /* Switch from one to two int32 values per frame. */
  gst_harness_set_src_caps (h, _aggr_caps_new ("2:4"));
  const gint data[] = { 11, 12, 21, 22, 31, 32, 41, 42 };
  GstBuffer *buf = gst_harness_create_buffer (h, sizeof (data));
  gst_buffer_fill (buf, 0, data, sizeof (data));
  EXPECT_EQ (gst_harness_push (h, buf), GST_FLOW_OK);
  GstBuffer *out = gst_harness_try_pull (h);
  EXPECT_NE (out, nullptr);
  if (out) {
    gint actual[G_N_ELEMENTS (data)] = {};
    EXPECT_EQ (gst_buffer_extract (out, 0, actual, sizeof (actual)), sizeof (actual));
    EXPECT_EQ (memcmp (actual, data, sizeof (data)), 0);
    gst_buffer_unref (out);
  }
  gst_harness_teardown (h);
}

/**
 * @brief Frames retained before a type change of the same size must not enter the new window.
 */
TEST (testTensorAggregatorOverlap, noOldType_n)
{
  GstHarness *h = _overlap_new ();
  _overlap_push (h, 1);
  _overlap_check (h, 1);
  gst_harness_set_src_caps (h, _aggr_caps_new ("4", 0, _NNS_UINT32));
  _overlap_push (h, 5);
  EXPECT_EQ (gst_harness_buffers_received (h), 2U);
  _overlap_check (h, 5);
  gst_harness_teardown (h);
}

/**
 * @brief Changing only the framerate keeps the retained half of a window.
 */
TEST (testTensorAggregatorOverlap, framerateChangeKeepsFrames)
{
  GstHarness *h = _overlap_new (30);
  _overlap_push (h, 1);
  _overlap_check (h, 1);
  gst_harness_set_src_caps (h, _aggr_caps_new ("4", 15));
  _overlap_push (h, 5);
  EXPECT_EQ (gst_harness_buffers_received (h), 3U);
  _overlap_check (h, 3);
  _overlap_check (h, 5);
  gst_harness_teardown (h);
}

/**
 * @brief A flushing seek discards a partial group before a new segment starts.
 */
TEST (testTensorAggregatorEvents, flushDiscardsQueuedFrame)
{
  GstHarness *h = gst_harness_new ("tensor_aggregator");
  g_object_set (h->element, "frames-out", 2, NULL);
  gst_harness_set_src_caps (h, _aggr_caps_new ("1"));

  auto push_frame = [h] (gint value) {
    GstBuffer *buffer = gst_harness_create_buffer (h, sizeof (value));
    gst_buffer_fill (buffer, 0, &value, sizeof (value));
    EXPECT_EQ (gst_harness_push (h, buffer), GST_FLOW_OK);
  };

  push_frame (10);
  EXPECT_EQ (gst_harness_buffers_received (h), 0U);

  EXPECT_TRUE (gst_harness_push_event (h, gst_event_new_flush_start ()));
  EXPECT_TRUE (gst_harness_push_event (h, gst_event_new_flush_stop (TRUE)));
  GstSegment segment;
  gst_segment_init (&segment, GST_FORMAT_TIME);
  EXPECT_TRUE (gst_harness_push_event (h, gst_event_new_segment (&segment)));

  push_frame (20);
  EXPECT_EQ (gst_harness_buffers_received (h), 0U);
  push_frame (30);
  EXPECT_EQ (gst_harness_buffers_received (h), 1U);

  GstBuffer *output = gst_harness_try_pull (h);
  EXPECT_NE (output, nullptr);
  if (output) {
    const gint expected[] = { 20, 30 };
    gint actual[G_N_ELEMENTS (expected)] = {};
    EXPECT_EQ (gst_buffer_get_size (output), sizeof (expected));
    EXPECT_EQ (gst_buffer_extract (output, 0, actual, sizeof (actual)), sizeof (actual));
    EXPECT_EQ (memcmp (actual, expected, sizeof (expected)), 0);
    gst_buffer_unref (output);
  }
  gst_harness_teardown (h);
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
