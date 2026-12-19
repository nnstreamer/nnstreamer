/**
 * GStreamer
 * Copyright (C) 2005 Thomas Vander Stichele <thomas@apestaart.org>
 * Copyright (C) 2005 Ronald S. Bultje <rbultje@ronald.bitfreak.net>
 * Copyright (C) 2018 Jijoong Moon <jijoong.moon@samsung.com>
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
 * @file	gsttensor_demux.c
 * @date	03 July 2018
 * @brief	GStreamer plugin to demux tensors (as a filter for other general neural network filters)
 * @see		https://github.com/nnstreamer/nnstreamer
 * @author	Jijoong Moon <jijoong.moon@samsung.com>
 * @bug		No known bugs except for NYI items
 *
 */

/**
 * SECTION:element-tensor_demux
 *
 * A Demuxer that demux tensors stream to tensor(s) stream for NN frameworks.
 * The output is always in the format of other/tensor or other/tensors.
 *
 * <refsect2>
 * <title>Example launch line</title>
 * |[
 * gst-launch-1.0 tensor_mux name=mux ! tensor_demux name=demux \
 * filesrc location=testcase01_RGB_100x100.png ! pngdec ! videoscale ! imagefreeze ! videoconvert ! video/x-raw,format=RGB,width=100,height=100,framerate=0/1  ! tensor_converter ! mux.sink_0 \
 * filesrc location=testcase01_RGB_100x100.png ! pngdec ! videoscale ! imagefreeze ! videoconvert ! video/x-raw,format=RGB,width=100,height=100,framerate=0/1  ! tensor_converter ! mux.sink_1 \
 * filesrc location=testcase01_RGB_100x100.png ! pngdec ! videoscale ! imagefreeze ! videoconvert ! video/x-raw,format=RGB,width=100,height=100,framerate=0/1  ! tensor_converter ! mux.sink_2 \
 * demux.src_0 ! queue ! filesink location=demux00.log \
 * demux.src_1 ! queue ! filesink location=demux01.log \
 * demux.src_2 ! queue ! filesink location=demux02.log
 * ]|
 *
 * |[
 * gst-launch-1.0 tensor_mux name=mux ! tensor_demux name=demux tensorpick=0,1:2,2+0 \
 * ... (tensor 0) ! mux.sink_0 \
 * ... (tensor 1) ! mux.sink_1 \
 * ... (tensor 2) ! mux.sink_2 \
 * demux.src_0 ! (tensor 0) ...
 * demux.src_1 ! (tensor 1,2) ...
 * demux.src_2 ! (tensor 2,0) ...
 * ]|
 *
 * </refsect2>
 *
 * A source pad takes its caps when it is created. To keep them true to what
 * the pad carries, tensorpick is fixed by the first buffer: setting it to
 * another selection afterwards is refused with a warning on the bus, until the
 * element is taken to READY. An input renegotiated while the stream runs is
 * passed on to the source pads that exist, an other/tensor pad staying
 * other/tensor while it carries a single static tensor, and fails the
 * negotiation if a peer cannot take the new caps.
 * A renegotiated input with more tensors still gets a new pad for each of them
 * when tensorpick is not set.
 *
 */


#ifdef HAVE_CONFIG_H
#include <config.h>
#endif

#include <string.h>
#include <gst/gst.h>
#include <glib.h>
#include <nnstreamer_util.h>

#include "gsttensor_demux.h"

GST_DEBUG_CATEGORY_STATIC (gst_tensor_demux_debug);
#define GST_CAT_DEFAULT gst_tensor_demux_debug

/**
 * @brief Default caps string for sink pad.
 */
#define CAPS_STRING_SINK GST_TENSORS_CAP_MAKE ("{ static, flexible }")

/**
 * @brief Default caps string for src pad.
 */
#define CAPS_STRING_SRC GST_TENSOR_CAP_DEFAULT ";" GST_TENSORS_CAP_MAKE ("{ static, flexible }")

enum
{
  PROP_0,
  PROP_SILENT,
  PROP_TENSORPICK
};

/**
 * @brief the capabilities of the inputs and outputs.
 * describe the real formats here.
 */
static GstStaticPadTemplate src_templ = GST_STATIC_PAD_TEMPLATE ("src_%u",
    GST_PAD_SRC,
    GST_PAD_SOMETIMES,
    GST_STATIC_CAPS (CAPS_STRING_SRC)
    );

static GstStaticPadTemplate sink_templ = GST_STATIC_PAD_TEMPLATE ("sink",
    GST_PAD_SINK,
    GST_PAD_ALWAYS,
    GST_STATIC_CAPS (CAPS_STRING_SINK)
    );

static GstFlowReturn gst_tensor_demux_chain (GstPad * pad, GstObject * parent,
    GstBuffer * buf);
static gboolean gst_tensor_demux_event (GstPad * pad, GstObject * parent,
    GstEvent * event);
static gboolean gst_tensor_demux_update_src_caps (GstTensorDemux *
    tensor_demux);
static GstStateChangeReturn gst_tensor_demux_change_state (GstElement * element,
    GstStateChange transition);
static void gst_tensor_demux_set_property (GObject * object, guint prop_id,
    const GValue * value, GParamSpec * pspec);
static void gst_tensor_demux_get_property (GObject * object, guint prop_id,
    GValue * value, GParamSpec * pspec);
static void gst_tensor_demux_dispose (GObject * object);
#define gst_tensor_demux_parent_class parent_class
G_DEFINE_TYPE (GstTensorDemux, gst_tensor_demux, GST_TYPE_ELEMENT);


/**
 * @brief initialize the tensor_demux's class
 */
static void
gst_tensor_demux_class_init (GstTensorDemuxClass * klass)
{
  GObjectClass *gobject_class;
  GstElementClass *gstelement_class;

  GST_DEBUG_CATEGORY_INIT (gst_tensor_demux_debug, "tensor_demux", 0,
      "Element to demux tensors to tensor stream");

  gobject_class = (GObjectClass *) klass;
  gstelement_class = (GstElementClass *) klass;

  parent_class = g_type_class_peek_parent (klass);

  gobject_class->dispose = gst_tensor_demux_dispose;
  gobject_class->get_property = gst_tensor_demux_get_property;
  gobject_class->set_property = gst_tensor_demux_set_property;

  g_object_class_install_property (gobject_class, PROP_SILENT,
      g_param_spec_boolean ("silent", "Silent", "Produce verbose output ?",
          TRUE, G_PARAM_READWRITE | G_PARAM_STATIC_STRINGS));

  g_object_class_install_property (gobject_class, PROP_TENSORPICK,
      g_param_spec_string ("tensorpick", "TensorPick",
          "Choose nth tensor among tensors ? "
          "(cannot be changed while the stream is running)", "",
          G_PARAM_READWRITE | G_PARAM_STATIC_STRINGS));

  gstelement_class->change_state =
      GST_DEBUG_FUNCPTR (gst_tensor_demux_change_state);

  gst_element_class_add_pad_template (gstelement_class,
      gst_static_pad_template_get (&sink_templ));
  gst_element_class_add_pad_template (gstelement_class,
      gst_static_pad_template_get (&src_templ));

  gst_element_class_set_details_simple (gstelement_class,
      "TensorDemux",
      "Demuxer/Tensor",
      "Demux tensors stream to other/tensor stream",
      "Jijoong Moon <jijoong.moon@samsung.com>");
}

/**
 * @brief initialize the new element
 * instantiate pads and add them to element
 * set pad callback functions
 * initialize instance structure
 */
static void
gst_tensor_demux_init (GstTensorDemux * tensor_demux)
{
  tensor_demux->sinkpad =
      gst_pad_new_from_static_template (&sink_templ, "sink");
  gst_element_add_pad (GST_ELEMENT_CAST (tensor_demux), tensor_demux->sinkpad);
  gst_pad_set_chain_function (tensor_demux->sinkpad,
      GST_DEBUG_FUNCPTR (gst_tensor_demux_chain));
  gst_pad_set_event_function (tensor_demux->sinkpad,
      GST_DEBUG_FUNCPTR (gst_tensor_demux_event));

  tensor_demux->num_srcpads = 0;
  tensor_demux->silent = TRUE;
  tensor_demux->tensorpick = NULL;
  tensor_demux->have_group_id = FALSE;
  tensor_demux->group_id = G_MAXUINT;
  tensor_demux->tensorpick_locked = FALSE;
  tensor_demux->srcpads = NULL;

  gst_tensors_config_init (&tensor_demux->tensors_config);
}

/**
 * @brief function to remove srcpad list
 */
static void
gst_tensor_demux_remove_src_pads (GstTensorDemux * tensor_demux)
{
  while (tensor_demux->srcpads != NULL) {
    GstTensorPad *tensor_pad = tensor_demux->srcpads->data;
    gst_element_remove_pad (GST_ELEMENT (tensor_demux), tensor_pad->pad);
    g_free (tensor_pad);
    tensor_demux->srcpads =
        g_slist_delete_link (tensor_demux->srcpads, tensor_demux->srcpads);
  }
  tensor_demux->srcpads = NULL;
  tensor_demux->num_srcpads = 0;

  gst_tensors_config_free (&tensor_demux->tensors_config);
  gst_tensors_config_init (&tensor_demux->tensors_config);
}

/**
 * @brief dispose function for tensor demux (gst element vmethod)
 */
static void
gst_tensor_demux_dispose (GObject * object)
{
  GstTensorDemux *tensor_demux = GST_TENSOR_DEMUX (object);

  gst_tensor_demux_remove_src_pads (tensor_demux);
  g_list_free_full (tensor_demux->tensorpick, g_free);
  tensor_demux->tensorpick = NULL;
  G_OBJECT_CLASS (parent_class)->dispose (object);
}

/**
 * @brief event function for sink (gst element vmethod)
 */
static gboolean
gst_tensor_demux_event (GstPad * pad, GstObject * parent, GstEvent * event)
{
  GstTensorDemux *tensor_demux;
  tensor_demux = GST_TENSOR_DEMUX (parent);

  switch (GST_EVENT_TYPE (event)) {
    case GST_EVENT_CAPS:
    {
      GstCaps *caps;

      gst_event_parse_caps (event, &caps);
      gst_tensors_config_free (&tensor_demux->tensors_config);
      gst_tensors_config_from_caps (&tensor_demux->tensors_config, caps, TRUE);

      if (tensor_demux->srcpads &&
          !gst_tensor_demux_update_src_caps (tensor_demux)) {
        GST_ELEMENT_ERROR (tensor_demux, CORE, NEGOTIATION,
            ("The source pads cannot carry the renegotiated input."), (NULL));
        gst_event_unref (event);
        return FALSE;
      }
      break;
    }
    case GST_EVENT_EOS:
      if (!tensor_demux->srcpads) {
        GST_ELEMENT_ERROR (tensor_demux, STREAM, WRONG_TYPE,
            ("This stream contains no valid streams."),
            ("Got EOS before adding any pads."));
        gst_event_unref (event);
        return FALSE;
      }
      break;
    default:
      break;
  }

  return gst_pad_event_default (pad, parent, event);
}

/**
 * @brief Copy a tensorpick entry.
 */
static gpointer
gst_tensor_demux_copy_pick (gconstpointer src, gpointer data)
{
  UNUSED (data);
  return g_strdup ((const gchar *) src);
}

/**
 * @brief Get a private copy of the tensorpick property.
 * @param tensor_demux "this" pointer
 * @param lock TRUE to refuse another tensorpick from now on
 * @return copied list, which should be released with g_list_free_full()
 */
static GList *
gst_tensor_demux_get_tensorpick (GstTensorDemux * tensor_demux, gboolean lock)
{
  GList *tensorpick;

  GST_OBJECT_LOCK (tensor_demux);
  tensorpick = g_list_copy_deep (tensor_demux->tensorpick,
      gst_tensor_demux_copy_pick, NULL);
  if (lock)
    tensor_demux->tensorpick_locked = TRUE;
  GST_OBJECT_UNLOCK (tensor_demux);

  return tensorpick;
}

/**
 * @brief Get tensor config info from configured tensors
 * @param tensor_demux "this" pointer
 * @param tensorpick private copy of the tensorpick property
 * @param config tensor config to be filled
 * @param nth source ordering
 * @param total number of tensors
 * @return TRUE if successfully configured
 */
static gboolean
gst_tensor_demux_get_tensor_config (GstTensorDemux * tensor_demux,
    GList * tensorpick, GstTensorsConfig * config, const guint nth,
    const guint total)
{
  gst_tensors_config_init (config);

  if (tensorpick != NULL) {
    gchar *selected_tensor;
    gchar **strv;
    guint i, num, idx;

    selected_tensor = (gchar *) g_list_nth_data (tensorpick, nth);
    if (selected_tensor == NULL)
      return FALSE;

    strv = g_strsplit_set (selected_tensor, ":+", -1);
    num = g_strv_length (strv);

    for (i = 0; i < num; i++) {
      idx = (guint) g_ascii_strtoll (strv[i], NULL, 10);

      /* Internal error, handle invalid index. */
      if (idx >= total) {
        g_strfreev (strv);
        return FALSE;
      }

      gst_tensor_info_copy (gst_tensors_info_get_nth_info (&config->info, i),
          gst_tensors_info_get_nth_info (&tensor_demux->tensors_config.info,
              idx));
    }

    config->info.num_tensors = num;
    g_strfreev (strv);
  } else {
    /* Internal error, handle invalid index. */
    if (nth >= total)
      return FALSE;

    config->info.num_tensors = 1;
    gst_tensor_info_copy (&config->info.info[0],
        gst_tensors_info_get_nth_info (&tensor_demux->tensors_config.info,
            nth));
  }

  config->info.format = tensor_demux->tensors_config.info.format;
  config->rate_n = tensor_demux->tensors_config.rate_n;
  config->rate_d = tensor_demux->tensors_config.rate_d;
  return TRUE;
}

/**
 * @brief Build the caps a source pad carries after the input is renegotiated.
 * @details gst_tensor_pad_caps_from_config() picks the media type by what the
 *          peer can take, which may differ from what the pad announced when it
 *          was created. The media type of the pad is kept instead: only a
 *          pad announcing other/tensor gets other/tensor again, while it
 *          carries a single static tensor, and any other gets other/tensors.
 *          A static pad is not made flexible for its peer, as a pad without
 *          caps or one that is flexible already is. The notation of the
 *          dimension follows the peer, as when the pad was created.
 * @param pad the source pad
 * @param current the caps the pad announces now, NULL if none
 * @param config what the pad carries from the renegotiated input, which is
 *               made flexible if the pad is to stay so for its peer
 * @return the caps of the pad, to be released by the caller
 */
static GstCaps *
gst_tensor_demux_renegotiated_caps (GstPad * pad, GstCaps * current,
    GstTensorsConfig * config)
{
  GstStructure *structure =
      current ? gst_caps_get_structure (current, 0) : NULL;
  GstCaps *caps, *peer_caps;
  gboolean was_static = structure &&
      g_strcmp0 (gst_structure_get_string (structure, "format"),
      "flexible") != 0;

  peer_caps = gst_pad_peer_query_caps (pad, NULL);
  if (!was_static && peer_caps && gst_caps_get_size (peer_caps) > 0 &&
      g_strcmp0 (gst_structure_get_string (gst_caps_get_structure (peer_caps,
                  0), "format"), "flexible") == 0)
    config->info.format = _NNS_TENSOR_FORMAT_FLEXIBLE;

  if (structure && gst_tensors_config_is_static (config) &&
      config->info.num_tensors == 1 &&
      gst_structure_has_name (structure, NNS_MIMETYPE_TENSOR))
    caps = gst_tensor_caps_from_config (config);
  else
    caps = gst_tensors_caps_from_config (config);

  if (peer_caps) {
    if (gst_tensors_config_is_static (config))
      gst_tensor_caps_update_dimension (caps, peer_caps);
    gst_caps_unref (peer_caps);
  }

  return caps;
}

/**
 * @brief Let the source pads that already exist carry a renegotiated input.
 * @details A pad takes its caps when it is created, so an input that changes
 *          afterwards would leave it announcing what it no longer carries.
 *          Every peer is asked before any pad is changed, since
 *          gst_pad_set_caps() does not report a refused sticky caps event, and
 *          so that a refusal leaves all the pads as they were. A pad the new
 *          input has no tensor for is left alone. A flexible input describes
 *          no tensor, and its pads carry the format and the framerate only.
 * @param tensor_demux TensorDemux object
 * @return TRUE if every source pad took its new caps
 */
static gboolean
gst_tensor_demux_update_src_caps (GstTensorDemux * tensor_demux)
{
  GPtrArray *pads = g_ptr_array_new ();
  GPtrArray *pads_caps =
      g_ptr_array_new_with_free_func ((GDestroyNotify) gst_mini_object_unref);
  GList *tensorpick = gst_tensor_demux_get_tensorpick (tensor_demux, FALSE);
  guint total = tensor_demux->tensors_config.info.num_tensors;
  GSList *walk;
  gboolean ret = TRUE;
  guint i;

  for (walk = tensor_demux->srcpads; ret && walk; walk = g_slist_next (walk)) {
    GstTensorPad *tensorpad = (GstTensorPad *) walk->data;
    GstTensorsConfig config;
    GstCaps *current, *caps;

    if (gst_tensors_config_is_flexible (&tensor_demux->tensors_config)) {
      gst_tensors_config_init (&config);
      config.info.format = _NNS_TENSOR_FORMAT_FLEXIBLE;
      config.rate_n = tensor_demux->tensors_config.rate_n;
      config.rate_d = tensor_demux->tensors_config.rate_d;
    } else if (!gst_tensor_demux_get_tensor_config (tensor_demux, tensorpick,
            &config, tensorpad->nth, total)) {
      gst_tensors_config_free (&config);
      continue;
    }

    current = gst_pad_get_current_caps (tensorpad->pad);
    caps = gst_tensor_demux_renegotiated_caps (tensorpad->pad, current,
        &config);
    gst_tensors_config_free (&config);

    if (current && gst_caps_is_equal (caps, current)) {
      gst_caps_unref (caps);
    } else if (!gst_pad_peer_query_accept_caps (tensorpad->pad, caps)) {
      GST_WARNING_OBJECT (tensorpad->pad,
          "Cannot carry %" GST_PTR_FORMAT " of the renegotiated input.", caps);
      gst_caps_unref (caps);
      ret = FALSE;
    } else {
      g_ptr_array_add (pads, tensorpad->pad);
      g_ptr_array_add (pads_caps, caps);
    }

    if (current)
      gst_caps_unref (current);
  }

  for (i = 0; ret && i < pads->len; i++) {
    ret = gst_pad_set_caps (g_ptr_array_index (pads, i),
        g_ptr_array_index (pads_caps, i));
  }

  g_ptr_array_free (pads, TRUE);
  g_ptr_array_free (pads_caps, TRUE);
  g_list_free_full (tensorpick, g_free);

  return ret;
}

/**
 * @brief Checking if the source pad is created and if not, create TensorPad
 * @param tensor_demux TensorDemux Object
 * @param tensorpick private copy of the tensorpick property
 * @param[out] created will be updated in this function
 * @param nth source ordering
 * @param total number of tensors
 * @return TensorPad if pad is already created, then return created pad.
 *         If not return new pad after creation.
 */
static GstTensorPad *
gst_tensor_demux_get_tensor_pad (GstTensorDemux * tensor_demux,
    GList * tensorpick, gboolean * created, const guint nth, const guint total)
{
  GstElement *element = GST_ELEMENT_CAST (tensor_demux);
  g_autofree gchar *element_name = gst_element_get_name (element);
  GSList *walk;
  GstPad *pad;
  GstTensorPad *tensorpad;
  gchar *name;
  GstEvent *event;
  gchar *stream_id;
  GstCaps *caps = NULL;
  GstTensorsConfig config;

  walk = tensor_demux->srcpads;
  while (walk) {
    GstTensorPad *pad = (GstTensorPad *) walk->data;
    if (nth == pad->nth) {
      if (created) {
        *created = FALSE;
      }
      return pad;
    }
    walk = walk->next;
  }

  tensorpad = g_new0 (GstTensorPad, 1);
  g_assert (tensorpad != NULL);
  GST_DEBUG_OBJECT (tensor_demux, "creating pad: %d(%dth)",
      tensor_demux->num_srcpads, nth);

  name = g_strdup_printf ("src_%u", tensor_demux->num_srcpads);
  pad = gst_pad_new_from_static_template (&src_templ, name);
  stream_id = gst_pad_create_stream_id_printf (pad, element,
      "%s-nnsdemux-%s-%08x", element_name, name, g_random_int ());
  g_free (name);

  tensorpad->pad = pad;
  tensorpad->nth = nth;
  tensorpad->last_ret = GST_FLOW_OK;
  tensorpad->last_ts = GST_CLOCK_TIME_NONE;

  tensor_demux->srcpads = g_slist_append (tensor_demux->srcpads, tensorpad);
  tensor_demux->num_srcpads++;

  gst_pad_use_fixed_caps (pad);
  gst_pad_set_active (pad, TRUE);
  gst_element_add_pad (GST_ELEMENT_CAST (tensor_demux), pad);

  if (!tensor_demux->have_group_id) {
    event =
        gst_pad_get_sticky_event (tensor_demux->sinkpad, GST_EVENT_STREAM_START,
        0);
    if (event) {
      tensor_demux->have_group_id =
          gst_event_parse_group_id (event, &tensor_demux->group_id);
      gst_event_unref (event);
    } else if (!tensor_demux->have_group_id) {
      tensor_demux->have_group_id = TRUE;
      tensor_demux->group_id = gst_util_group_id_next ();
    }
  }

  event = gst_event_new_stream_start (stream_id);
  if (tensor_demux->have_group_id)
    gst_event_set_group_id (event, tensor_demux->group_id);

  gst_pad_store_sticky_event (pad, event);
  g_free (stream_id);
  gst_event_unref (event);

  /* configure nth pad caps */
  if (gst_tensor_demux_get_tensor_config (tensor_demux, tensorpick, &config,
          nth, total)) {
    caps = gst_tensor_pad_caps_from_config (pad, &config);

    gst_pad_set_caps (pad, caps);
    gst_caps_unref (caps);
  } else {
    GST_WARNING_OBJECT (tensor_demux, "Unable to set pad caps");
  }

  if (created) {
    *created = TRUE;
  }

  if (tensorpick != NULL) {
    GST_DEBUG_OBJECT (tensor_demux, "TensorPick is set! : %dth tensor\n", nth);
    if (g_list_length (tensorpick) == tensor_demux->num_srcpads) {
      gst_element_no_more_pads (GST_ELEMENT_CAST (tensor_demux));
    }
  }

  gst_tensors_config_free (&config);
  return tensorpad;
}

/**
 * @brief Check the status among sources in demux
 * @param tensor_demux TensorDemux Object
 * @param TensorPad Tensorpad
 * @param ret return status of current pad
 * @return return status after check sources
 */
static GstFlowReturn
gst_tensor_demux_combine_flows (GstTensorDemux * tensor_demux,
    GstTensorPad * pad, GstFlowReturn ret)
{
  GSList *walk;
  pad->last_ret = ret;

  if (ret != GST_FLOW_NOT_LINKED)
    goto done;

  for (walk = tensor_demux->srcpads; walk; walk = g_slist_next (walk)) {
    GstTensorPad *opad = (GstTensorPad *) walk->data;
    ret = opad->last_ret;
    if (ret != GST_FLOW_NOT_LINKED)
      goto done;
  }
done:
  return ret;
}

/**
 * @brief chain function for sink (gst element vmethod)
 */
static GstFlowReturn
gst_tensor_demux_chain (GstPad * pad, GstObject * parent, GstBuffer * buf)
{
  guint num_tensors, num_srcs, i, idx;
  GstFlowReturn res = GST_FLOW_OK;
  GstTensorDemux *tensor_demux;
  GList *tensorpick, *list = NULL;
  GstTensorInfo *_info;

  UNUSED (pad);
  tensor_demux = GST_TENSOR_DEMUX (parent);

  buf = gst_tensor_buffer_from_config (buf, &tensor_demux->tensors_config);
  if (buf == NULL) {
    GST_ELEMENT_ERROR (tensor_demux, STREAM, WRONG_TYPE, (NULL),
        ("The buffer does not fit the tensors configuration of the caps."));
    return GST_FLOW_ERROR;
  }

  /**
   * The number of tensors in the buffer:
   * The number of tensors from caps and gst-buffer should be same when incoming buffer is static tensor.
   * If given buffer is flexible tensor, we cannot get exact number of tensors from config.
   */
  num_tensors = gst_tensor_buffer_get_count (buf);
  if (gst_tensors_config_is_static (&tensor_demux->tensors_config) &&
      tensor_demux->tensors_config.info.num_tensors != num_tensors) {
    GST_ELEMENT_ERROR (tensor_demux, STREAM, WRONG_TYPE, (NULL),
        ("The buffer has %u tensors, but the caps declare %u.", num_tensors,
            tensor_demux->tensors_config.info.num_tensors));
    gst_buffer_unref (buf);
    return GST_FLOW_ERROR;
  }

  tensorpick = gst_tensor_demux_get_tensorpick (tensor_demux, TRUE);

  GST_DEBUG_OBJECT (tensor_demux, " Number of Tensors: %d", num_tensors);

  num_srcs = num_tensors;
  if (tensorpick != NULL) {
    num_srcs = g_list_length (tensorpick);
    list = tensorpick;
  }

  for (i = 0; i < num_srcs; i++) {
    GstTensorPad *srcpad;
    GstBuffer *outbuf;
    GstMemory *mem;
    gboolean created;
    GstClockTime ts;

    srcpad = gst_tensor_demux_get_tensor_pad (tensor_demux, tensorpick,
        &created, i, num_tensors);
    outbuf = gst_buffer_new ();

    if (list != NULL) {
      guint num, j;
      gchar **strv = g_strsplit_set ((gchar *) list->data, ":+", -1);

      num = g_strv_length (strv);
      for (j = 0; j < num; j++) {
        idx = (guint) g_ascii_strtoll (strv[j], NULL, 10);
        _info =
            gst_tensors_info_get_nth_info (&tensor_demux->tensors_config.info,
            idx);
        mem = gst_tensor_buffer_get_nth_memory (buf, idx);
        if (!gst_tensor_buffer_append_memory (outbuf, mem, _info)) {
          g_strfreev (strv);
          gst_buffer_unref (outbuf);
          res = GST_FLOW_ERROR;
          goto error;
        }
      }
      g_strfreev (strv);
      list = list->next;
    } else {
      _info =
          gst_tensors_info_get_nth_info (&tensor_demux->tensors_config.info, i);
      mem = gst_tensor_buffer_get_nth_memory (buf, i);
      if (!gst_tensor_buffer_append_memory (outbuf, mem, _info)) {
        gst_buffer_unref (outbuf);
        res = GST_FLOW_ERROR;
        goto error;
      }
    }

    ts = GST_BUFFER_TIMESTAMP (buf);

    if (created) {
      GstSegment segment;
      gst_segment_init (&segment, GST_FORMAT_TIME);
      gst_pad_push_event (srcpad->pad, gst_event_new_segment (&segment));
    }

    outbuf = gst_buffer_make_writable (outbuf);

    /* metadata from incoming buffer */
    gst_buffer_copy_into (outbuf, buf, GST_BUFFER_COPY_METADATA, 0, -1);

    if (srcpad->last_ts == GST_CLOCK_TIME_NONE || srcpad->last_ts != ts) {
      srcpad->last_ts = ts;
    } else {
      GST_DEBUG_OBJECT (tensor_demux, "invalid timestamp %" GST_TIME_FORMAT,
          GST_TIME_ARGS (ts));
    }

    GST_DEBUG_OBJECT (tensor_demux,
        "pushing buffer with timestamp %" GST_TIME_FORMAT,
        GST_TIME_ARGS (GST_BUFFER_TIMESTAMP (outbuf)));
    res = gst_pad_push (srcpad->pad, outbuf);
    res = gst_tensor_demux_combine_flows (tensor_demux, srcpad, res);

    if (res != GST_FLOW_OK)
      break;
  }

error:
  g_list_free_full (tensorpick, g_free);
  gst_buffer_unref (buf);
  return res;
}

/**
 * @brief change state (gst element vmethod)
 */
static GstStateChangeReturn
gst_tensor_demux_change_state (GstElement * element, GstStateChange transition)
{
  GstTensorDemux *tensor_demux;
  GstStateChangeReturn ret;
  tensor_demux = GST_TENSOR_DEMUX (element);
  ret = GST_ELEMENT_CLASS (parent_class)->change_state (element, transition);
  if (ret == GST_STATE_CHANGE_FAILURE)
    return ret;
  switch (transition) {
    case GST_STATE_CHANGE_PLAYING_TO_PAUSED:
      break;
    case GST_STATE_CHANGE_PAUSED_TO_READY:
      tensor_demux->group_id = G_MAXUINT;
      tensor_demux->have_group_id = FALSE;
      gst_tensor_demux_remove_src_pads (tensor_demux);
      GST_OBJECT_LOCK (tensor_demux);
      tensor_demux->tensorpick_locked = FALSE;
      GST_OBJECT_UNLOCK (tensor_demux);
      break;
    case GST_STATE_CHANGE_READY_TO_NULL:
      break;
    default:
      break;
  }

  return ret;
}

/**
 * @brief Tell whether two tensorpick selections are the same.
 * @param a a tensorpick list
 * @param b the tensorpick list to compare it with
 * @return TRUE if both name the same tensors for the same pads
 */
static gboolean
gst_tensor_demux_tensorpick_is_equal (GList * a, GList * b)
{
  for (; a && b; a = a->next, b = b->next) {
    const gchar *pa = (const gchar *) a->data;
    const gchar *pb = (const gchar *) b->data;

    /* ':' and '+' both join the tensors of a pad */
    for (; *pa && *pb; pa++, pb++) {
      if ((*pa == '+' ? ':' : *pa) != (*pb == '+' ? ':' : *pb))
        return FALSE;
    }
    if (*pa != *pb)
      return FALSE;
  }

  return a == NULL && b == NULL;
}

/**
 * @brief Check the index syntax of one pad before committing tensorpick.
 * The number of available tensors is checked when processing the input.
 */
static gboolean
gst_tensor_demux_valid_selection (const gchar * selection)
{
  gchar **indices = g_strsplit_set (selection, ":+", -1);
  gboolean valid = indices[0] != NULL;
  guint i;

  for (i = 0; indices[i] != NULL; i++) {
    guint64 index;

    if (!g_ascii_string_to_unsigned (g_strstrip (indices[i]), 10, 0, G_MAXUINT,
            &index, NULL)) {
      valid = FALSE;
      break;
    }
  }

  g_strfreev (indices);
  return valid;
}

/**
 * @brief Set property (gst element vmethod)
 */
static void
gst_tensor_demux_set_property (GObject * object, guint prop_id,
    const GValue * value, GParamSpec * pspec)
{
  GstTensorDemux *filter = GST_TENSOR_DEMUX (object);
  gboolean refused = FALSE;
  gboolean invalid = FALSE;

  GST_OBJECT_LOCK (filter);
  switch (prop_id) {
    case PROP_SILENT:
      filter->silent = g_value_get_boolean (value);
      break;
    case PROP_TENSORPICK:
    {
      guint i;
      const gchar *param = g_value_get_string (value);
      gchar **strv = g_strsplit_set (param, ",.;/", -1);
      guint num = g_strv_length (strv);
      GList *tensorpick = NULL;

      for (i = 0; i < num; i++) {
        gchar *tmp = g_strstrip (strv[i]);

        if (!gst_tensor_demux_valid_selection (tmp)) {
          invalid = TRUE;
          break;
        }
        tensorpick = g_list_append (tensorpick, g_strdup (tmp));
      }
      g_strfreev (strv);

      if (invalid) {
        g_list_free_full (tensorpick, g_free);
        break;
      }

      if (filter->tensorpick_locked) {
        refused = !gst_tensor_demux_tensorpick_is_equal (filter->tensorpick,
            tensorpick);
        g_list_free_full (tensorpick, g_free);
        break;
      }

      g_list_free_full (filter->tensorpick, g_free);
      filter->tensorpick = tensorpick;
      break;
    }
    default:
      G_OBJECT_WARN_INVALID_PROPERTY_ID (object, prop_id, pspec);
      break;
  }
  GST_OBJECT_UNLOCK (filter);

  if (invalid) {
    GST_ELEMENT_WARNING (filter, RESOURCE, SETTINGS,
        ("Invalid tensor index in %s.", pspec->name),
        ("Use unsigned decimal indices separated by ':' or '+' within a pad."));
  } else if (refused) {
    GST_ELEMENT_WARNING (filter, RESOURCE, SETTINGS,
        ("Cannot change %s while the stream is running.", pspec->name),
        ("Take the element to READY and set it again."));
  }
}

/**
 * @brief Get property (gst element vmethod)
 */
static void
gst_tensor_demux_get_property (GObject * object, guint prop_id,
    GValue * value, GParamSpec * pspec)
{
  GstTensorDemux *filter = GST_TENSOR_DEMUX (object);

  GST_OBJECT_LOCK (filter);
  switch (prop_id) {
    case PROP_SILENT:
      g_value_set_boolean (value, filter->silent);
      break;
    case PROP_TENSORPICK:
    {
      GList *list;
      char *p;
      GPtrArray *arr = g_ptr_array_new ();
      gchar **strings;

      for (list = filter->tensorpick; list != NULL; list = list->next) {
        g_ptr_array_add (arr, g_strdup_printf ("%s", (gchar *) list->data));
      }
      g_ptr_array_add (arr, NULL);
      strings = (gchar **) g_ptr_array_free (arr, FALSE);
      p = g_strjoinv (",", strings);
      g_strfreev (strings);
      g_value_take_string (value, p);
      break;
    }
    default:
      G_OBJECT_WARN_INVALID_PROPERTY_ID (object, prop_id, pspec);
      break;
  }
  GST_OBJECT_UNLOCK (filter);
}
