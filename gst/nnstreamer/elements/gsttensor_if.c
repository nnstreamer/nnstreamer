/* SPDX-License-Identifier: LGPL-2.1-only */
/**
 * GStreamer/NNStreamer Tensor-IF
 * Copyright (C) 2020 MyungJoo Ham <myungjoo.ham@samsung.com>
 */
/**
 * @file	gsttensor_if.c
 * @date	08 April 2020
 * @brief	GStreamer plugin to control flow based on tensor values
 * @see		https://github.com/nnstreamer/nnstreamer
 * @author	MyungJoo Ham <myungjoo.ham@samsung.com>
 * @bug		No known bugs except for NYI items
 */

/**
 * SECTION:element-tensor_if
 *
 * A filter that controls its src-pad based on the values (other/tensor(s))
 * of its sink-pad.
 * For example, you may skip frames if there is no object detected with
 * high confidence.
 *
 * The format of statement with tensor-if is:
 * if (Compared_Value OPERATOR Supplied_Value(s))) then THEN else ELSE
 * Compared_Value and Supplied_Value are the operands.
 * Compared_Value is a value from input tensor(s).
 * Supplied_Value is a value from tensor-if properties.
 *
 * If the given if-condition is simple enough (e.g., if a specific element
 * is between a given range in a tensor frame), it can be expressed as:
 * <refsect2>
 * <title>Example launch line with simple if condition</title>
 * gst-launch ... (some tensor stream) !
 *      tensor_if name=tif
 *        compared-value=A_VALUE compared-value-option=3:4:2:5,0
 *        operator=RANGE_INCLUSIVE
 *        supplied-value=10,100
 *        then=PASSTHROUGH
 *        else=TENSORPICK
 *        else-option=1
 *      tif.src_0 ! queue ! (tensor(s) stream for TRUE action) ...
 *      tif.src_1 ! queue ! (tensor(s) stream for FALSE action) ...
 * </refsect2>
 *
 * However, if the if-condition is complex and cannot be expressed with
 * tensor-if expressions, you may create a corresponding custom filter
 * with tensor-filter, whose output is other/tensors with an additional tensor
 * that is "1:1:1:1, uint8", which is 1 (true) or 0 (false) as the
 * first tensor of other/tensors and the input tensor/tensors.
 * Then, you can create a pipeline as follows:
 * <refsect2>
 * <title>Example launch line with complex if condition</title>
 * gst-launch ... (some tensor stream)
 *      ! tensor_filter framework=custom name=your_code.so
 *      ! tensor_if compared-value=A_VALUE
 *          compared-value-option=0:0:0:0,0 # 1st tensor's [0][0][0][0].
 *          operator=EQ
 *          supplied-value=1
 *          then=PASSTHROUGH # or whatsoever you want
 *          else=SKIP # or whatsoever you want
 *      ! tensor_demux name=d
 *        d.src_0 ! queue ! fakesink # throw away the 1/0 value.
 *        d.src_1 ! queue ! do whatever you want here...
 *        ...
 * </refsect2>
 */
#ifdef HAVE_CONFIG_H
#include <config.h>
#endif

#include <errno.h>
#include <nnstreamer_log.h>
#include <string.h>

#include <nnstreamer_subplugin.h>
#include <nnstreamer_util.h>
#include "gsttensor_if.h"

/**
 * @brief Macro for debug mode.
 */
#ifndef DBG
#define DBG (!tensor_if->silent)
#endif

/**
 * @brief The properties a buffer is handled with, copied under the lock.
 * @details The option lists are not copied: a list replaced while a buffer is
 *          being handled is kept until no buffer is (see num_chains).
 */
typedef struct
{
  tensor_if_compared_value cv;
  GList *cv_option;
  tensor_if_operator op;
  tensor_if_sv_s sv;
  tensor_if_behavior act[2]; /**< indexed by tensor_if_srcpads */
  GList *option[2]; /**< indexed by tensor_if_srcpads */
  guint64 action_version[2]; /**< revision of the action snapshot */
  gboolean custom_configured;
  tensor_if_custom custom_func;
  void *custom_data;
} tensor_if_props_s;

/**
 * @brief tensor_if properties
 */
enum
{
  PROP_0,
  PROP_SILENT,
  PROP_CV, /**< Compared Value, operand 1 (from input tensor(s)) */
  PROP_CV_OPTION, /**< Compared Value Option */
  PROP_OP, /**< Operator */
  PROP_SV, /**< Supplied Value, operand 2 (from the properties) */
  PROP_THEN, /**< Action if it is TRUE */
  PROP_THEN_OPTION, /**< Option for TRUE Action */
  PROP_ELSE, /**< Action if it is FALSE */
  PROP_ELSE_OPTION, /**< Option for FALSE Action */
};

GST_DEBUG_CATEGORY_STATIC (gst_tensor_if_debug);
#define GST_CAT_DEFAULT gst_tensor_if_debug

#define CAPS_STRING GST_TENSOR_CAP_DEFAULT "; " GST_TENSORS_CAP_DEFAULT
/**
 * @brief The capabilities of the inputs
 */
static GstStaticPadTemplate sink_factory = GST_STATIC_PAD_TEMPLATE ("sink",
    GST_PAD_SINK,
    GST_PAD_ALWAYS,
    GST_STATIC_CAPS (CAPS_STRING));

/**
 * @brief The capabilities of the outputs
 */
static GstStaticPadTemplate src_factory = GST_STATIC_PAD_TEMPLATE ("src",
    GST_PAD_SRC,
    GST_PAD_SOMETIMES,
    GST_STATIC_CAPS (CAPS_STRING));

#define gst_tensor_if_parent_class parent_class
G_DEFINE_TYPE (GstTensorIf, gst_tensor_if, GST_TYPE_ELEMENT);

/* GObject vmethod implementations */
static void gst_tensor_if_set_property (GObject * object, guint prop_id,
    const GValue * value, GParamSpec * pspec);
static void gst_tensor_if_get_property (GObject * object, guint prop_id,
    GValue * value, GParamSpec * pspec);

static GstFlowReturn gst_tensor_if_chain (GstPad * pad, GstObject * parent,
    GstBuffer * buf);
static gboolean gst_tensor_if_event (GstPad * pad, GstObject * parent,
    GstEvent * event);
static void gst_tensor_if_dispose (GObject * object);
static void gst_tensor_if_finalize (GObject * object);

static void gst_tensor_if_install_properties (GObjectClass * gobject_class);

#define GST_TYPE_TENSOR_IF_CV (gst_tensor_if_cv_get_type ())
/**
 * @brief A private function to register GEnumValue array for the 'compared-value' property
 *        to a GType and return it
 */
static GType
gst_tensor_if_cv_get_type (void)
{
  static GType mode_type = 0;

  if (mode_type == 0) {
    static GEnumValue mode_types[] = {
      {TIFCV_A_VALUE, "A_VALUE", "Decide based on a single scalar value"},
      {TIFCV_TENSOR_AVERAGE_VALUE, "TENSOR_AVERAGE_VALUE",
          "Decide based on a average value of a specific tensor"},
      {TIFCV_CUSTOM, "CUSTOM", "Decide based on a user defined callback"},
      {0, NULL, NULL},
    };
    mode_type = g_enum_register_static ("tensor_if_compared_value", mode_types);
  }

  return mode_type;
}

#define GST_TYPE_TENSOR_IF_OP (gst_tensor_if_op_get_type ())
/**
 * @brief A private function to register GEnumValue array for the 'operator' property
 *        to a GType and return it
 */
static GType
gst_tensor_if_op_get_type (void)
{
  static GType mode_type = 0;

  if (mode_type == 0) {
    static GEnumValue mode_types[] = {
      {TIFOP_EQ, "EQ", "eqaual"},
      {TIFOP_NE, "NE", "not_eqaual"},
      {TIFOP_GT, "GT", "greater_than"},
      {TIFOP_GE, "GE", "greater_or_equal"},
      {TIFOP_LT, "LT", "less_than"},
      {TIFOP_LE, "LE", "less_or_equal"},
      {TIFOP_RANGE_INCLUSIVE, "RANGE_INCLUSIVE", "range inclusive"},
      {TIFOP_RANGE_EXCLUSIVE, "RANGE_EXCLUSIVE", "range exclusive"},
      {TIFOP_NOT_IN_RANGE_INCLUSIVE, "NOT_IN_RANGE_INCLUSIVE",
          "not in range inclusive"},
      {TIFOP_NOT_IN_RANGE_EXCLUSIVE, "NOT_IN_RANGE_EXCLUSIVE",
          "not in range exclusive"},
      {0, NULL, NULL},
    };
    mode_type = g_enum_register_static ("tensor_if_operator", mode_types);
  }

  return mode_type;
}

#define GST_TYPE_TENSOR_IF_ACT (gst_tensor_if_act_get_type ())
/**
 * @brief A private function to register GEnumValue array for the 'then' and 'else' properties
 *        to a GType and return it
 */
static GType
gst_tensor_if_act_get_type (void)
{
  static GType mode_type = 0;

  if (mode_type == 0) {
    static GEnumValue mode_types[] = {
      {TIFB_PASSTHROUGH, "PASSTHROUGH", "passthrough"},
      {TIFB_SKIP, "SKIP", "skip"},
      {TIFB_TENSORPICK, "TENSORPICK", "tensorpick"},
      {0, NULL, NULL},
    };
    mode_type = g_enum_register_static ("tensor_if_behavior", mode_types);
  }

  return mode_type;
}

/**
 * @brief initialize the tensor_if's class (GST Standard)
 */
static void
gst_tensor_if_class_init (GstTensorIfClass * klass)
{
  GObjectClass *gobject_class;
  GstElementClass *gstelement_class;

  GST_DEBUG_CATEGORY_INIT (gst_tensor_if_debug, "tensor_if", 0,
      "Tensor if to control streams based on tensor(s) values");

  gobject_class = (GObjectClass *) klass;
  gstelement_class = (GstElementClass *) klass;

  parent_class = g_type_class_peek_parent (klass);

  gobject_class->set_property = gst_tensor_if_set_property;
  gobject_class->get_property = gst_tensor_if_get_property;
  gobject_class->dispose = gst_tensor_if_dispose;
  gobject_class->finalize = gst_tensor_if_finalize;

  gst_tensor_if_install_properties (gobject_class);

  gst_element_class_set_details_simple (gstelement_class,
      "TensorIf",
      "Filter/Tensor",
      "Controls streams based on the tensor(s) values",
      "MyungJoo Ham <myungjoo.ham@samsung.com>");

  gst_element_class_add_pad_template (gstelement_class,
      gst_static_pad_template_get (&src_factory));
  gst_element_class_add_pad_template (gstelement_class,
      gst_static_pad_template_get (&sink_factory));
}

/**
 * @brief initialize the new element (GST Standard)
 * instantiate pads and add them to element
 * set pad callback functions
 * initialize instance structure
 */
static void
gst_tensor_if_init (GstTensorIf * tensor_if)
{
  tensor_if->silent = TRUE;
  gst_tensors_config_init (&tensor_if->in_config);
  gst_tensors_config_init (&tensor_if->out_config[0]);
  gst_tensors_config_init (&tensor_if->out_config[1]);

  tensor_if->sinkpad = gst_pad_new_from_static_template (&sink_factory, "sink");
  gst_element_add_pad (GST_ELEMENT_CAST (tensor_if), tensor_if->sinkpad);
  gst_pad_set_chain_function (tensor_if->sinkpad,
      GST_DEBUG_FUNCPTR (gst_tensor_if_chain));
  gst_pad_set_event_function (tensor_if->sinkpad,
      GST_DEBUG_FUNCPTR (gst_tensor_if_event));

  tensor_if->num_srcpads = 0;
  tensor_if->srcpads = NULL;
  tensor_if->cv_option = NULL;
  tensor_if->then_option = NULL;
  tensor_if->else_option = NULL;
  memset (tensor_if->sv, 0, sizeof (tensor_if_sv_s) * 2);
  memset (&tensor_if->custom, 0, sizeof (custom_cb_s));
  tensor_if->custom_configured = FALSE;
  tensor_if->num_chains = 0;
  tensor_if->retired_options = NULL;

  g_mutex_init (&tensor_if->lock);
}

/**
 * @brief function to remove srcpad list
 */
static void
gst_tensor_if_remove_src_pads (GstTensorIf * tensor_if)
{
  while (tensor_if->srcpads != NULL) {
    GstTensorPad *tensor_pad = tensor_if->srcpads->data;
    gst_element_remove_pad (GST_ELEMENT (tensor_if), tensor_pad->pad);
    g_free (tensor_pad);
    tensor_if->srcpads =
        g_slist_delete_link (tensor_if->srcpads, tensor_if->srcpads);
  }
  tensor_if->srcpads = NULL;
  tensor_if->num_srcpads = 0;
}

/**
 * @brief dispose function for tensor if (gst element vmethod)
 */
static void
gst_tensor_if_dispose (GObject * object)
{
  GstTensorIf *tensor_if = GST_TENSOR_IF (object);

  gst_tensor_if_remove_src_pads (tensor_if);

  g_mutex_lock (&tensor_if->lock);
  g_list_free (tensor_if->cv_option);
  tensor_if->cv_option = NULL;
  g_list_free (tensor_if->then_option);
  tensor_if->then_option = NULL;
  g_list_free (tensor_if->else_option);
  tensor_if->else_option = NULL;
  g_free (tensor_if->custom.name);
  tensor_if->custom.name = NULL;
  tensor_if->custom.func = NULL;
  tensor_if->custom.data = NULL;
  tensor_if->custom_configured = FALSE;
  g_slist_free_full (tensor_if->retired_options, (GDestroyNotify) g_list_free);
  tensor_if->retired_options = NULL;
  g_mutex_unlock (&tensor_if->lock);

  gst_tensors_config_free (&tensor_if->in_config);
  gst_tensors_config_free (&tensor_if->out_config[0]);
  gst_tensors_config_free (&tensor_if->out_config[1]);

  G_OBJECT_CLASS (parent_class)->dispose (object);
}

/**
 * @brief finalize function for tensor if (gst element vmethod)
 */
static void
gst_tensor_if_finalize (GObject * object)
{
  GstTensorIf *tensor_if = GST_TENSOR_IF (object);

  g_mutex_clear (&tensor_if->lock);

  G_OBJECT_CLASS (parent_class)->finalize (object);
}

/**
 * @brief Parse a tensor or dimension index, a whole token in [0, G_MAXINT]
 */
static gboolean
gst_tensor_if_parse_index (gchar * token, gint * index, GError ** error)
{
  guint64 val;

  if (!g_ascii_string_to_unsigned (g_strstrip (token), 10, 0, G_MAXINT, &val,
          error))
    return FALSE;

  *index = (gint) val;
  return TRUE;
}

/**
 * @brief Parse a list of indices separated by delimiters
 * @return TRUE and the new list in @a prop_list, FALSE if a token is not an index
 */
static gboolean
gst_tensor_if_parse_index_list (const gchar * param, GList ** prop_list,
    const gchar * delimiters, GError ** error)
{
  gchar **strv = g_strsplit_set (param, delimiters, -1);
  gint i, index, num = g_strv_length (strv);
  GList *list = NULL;

  for (i = 0; i < num; i++) {
    if (!gst_tensor_if_parse_index (strv[i], &index, error)) {
      g_list_free (list);
      g_strfreev (strv);
      return FALSE;
    }
    list = g_list_append (list, GINT_TO_POINTER (index));
  }
  g_strfreev (strv);

  *prop_list = list;
  return TRUE;
}

/**
 * @brief Replace an option list, keeping the old one while a buffer may walk it
 * @note Call this with the lock held.
 */
static void
gst_tensor_if_replace_option (GstTensorIf * self, GList ** prop_list,
    GList * list)
{
  if (self->num_chains > 0 && *prop_list)
    self->retired_options = g_slist_prepend (self->retired_options, *prop_list);
  else
    g_list_free (*prop_list);

  *prop_list = list;
}

/**
 * @brief Convert GValue to GList according to delimiters
 */
static void
gst_tensor_if_set_property_glist (GstTensorIf * self, const GValue * value,
    GList ** prop_list, const gchar * delimiters)
{
  const gchar *param = g_value_get_string (value);
  GList *list;
  GError *error = NULL;

  if (!gst_tensor_if_parse_index_list (param, &list, delimiters, &error)) {
    ml_loge ("Invalid tensor index in '%s': %s", param, error->message);
    g_error_free (error);
    return;
  }

  gst_tensor_if_replace_option (self, prop_list, list);
}

/**
 * @brief Convert GValue to GList for cv option
 * @details A value that is not an index list clears the list, since it may be the name of a custom callback.
 */
static void
gst_tensor_if_set_property_cv_option (GstTensorIf * self, const GValue * value,
    GList ** prop_list)
{
  gint length, i, nth;
  const gchar *param = g_value_get_string (value);
  gchar **strv = g_strsplit_set (param, ",", -1);
  GList *list = NULL;
  GError *error = NULL;

  length = g_strv_length (strv);

  if (length > 2) {
    ml_loge
        ("Invalid compared value option. It should be in the form of 'IDX_DIM0: ... :INDEX_DIM_LAST,nth-tensor'(A_VALUE) or 'nth-tensor' (TENSOR_AVERAGE_VALUE)");
    g_strfreev (strv);
    return;
  }

  if (length == 0 || *strv[0] == '\0'
      || !gst_tensor_if_parse_index_list (strv[0], &list, ":", &error))
    goto done;

  /* A_VALUE */
  if (length == 2) {
    /* append zero value for undefined dimensions */
    for (i = g_list_length (list); i < NNS_TENSOR_RANK_LIMIT; i++) {
      list = g_list_append (list, GINT_TO_POINTER (0));
    }

    if (!gst_tensor_if_parse_index (strv[1], &nth, &error)) {
      g_list_free (list);
      list = NULL;
      goto done;
    }
    list = g_list_append (list, GINT_TO_POINTER (nth));
  }

done:
  if (error) {
    GST_DEBUG ("'%s' is not an index list: %s", param, error->message);
    g_error_free (error);
  }
  gst_tensor_if_replace_option (self, prop_list, list);
  g_strfreev (strv);
}

/**
 * @brief Parse a supplied value, a whole token of the given type
 */
static gboolean
gst_tensor_if_parse_supplied_value (gchar * token, gboolean is_float,
    tensor_element * data)
{
  gchar *endptr = NULL;
  gint64 val;

  g_strstrip (token);

  if (is_float) {
    data->_double = g_ascii_strtod (token, &endptr);
    return (endptr != token && *endptr == '\0' && errno != ERANGE);
  }

  if (!g_ascii_string_to_signed (token, 10, G_MININT64, G_MAXINT64, &val, NULL))
    return FALSE;

  data->_int64_t = val;
  return TRUE;
}

/**
 * @brief Convert GValue to the supplied values according to delimiters
 */
static void
gst_tensor_if_set_property_supplied_value (const GValue * value,
    tensor_if_sv_s * sv, const gchar * delimiters)
{
  guint i, num;
  gboolean is_float = FALSE;
  const gchar *param = g_value_get_string (value);
  gchar **strv;
  tensor_if_sv_s parsed;

  if (!param) {
    ml_loge ("Invalid supplied value. The value is NULL.");
    return;
  }

  strv = g_strsplit_set (param, delimiters, -1);
  num = g_strv_length (strv);

  if (num > G_N_ELEMENTS (sv->data)) {
    ml_loge ("Invalid supplied value (%s). Up to %u values are allowed.",
        param, (guint) G_N_ELEMENTS (sv->data));
    g_strfreev (strv);
    return;
  }

  if (strchr (param, '.') || strchr (param, 'E') || strchr (param, 'e')) {
    is_float = TRUE;
  }

  memset (&parsed, 0, sizeof (parsed));
  parsed.num = num;
  parsed.type = is_float ? _NNS_FLOAT64 : _NNS_INT64;
  for (i = 0; i < num; i++) {
    if (!gst_tensor_if_parse_supplied_value (strv[i], is_float,
            &parsed.data[i])) {
      ml_loge ("Invalid supplied value (%s). '%s' is not a number.", param,
          strv[i]);
      g_strfreev (strv);
      return;
    }
  }
  g_strfreev (strv);

  *sv = parsed;
}

/**
 * @brief Set custom compared value property
 */
static void
gst_tensor_if_configure_custom_prop (GstTensorIf * self)
{
  if (!self->custom.name)
    return;

  if (self->cv == TIFCV_CUSTOM) {
    const custom_cb_s *ptr = get_subplugin (NNS_IF_CUSTOM, self->custom.name);
    if (!ptr) {
      nns_logw ("Failed to find custom subplugin of the tensor_if");
      return;
    }
    self->custom_configured = TRUE;
    self->custom.func = (*ptr).func;
    self->custom.data = (*ptr).data;
  }
}

/**
 * @brief Setter for tensor_if properties.
 */
static void
gst_tensor_if_set_property (GObject * object, guint prop_id,
    const GValue * value, GParamSpec * pspec)
{
  GstTensorIf *self = GST_TENSOR_IF (object);

  g_mutex_lock (&self->lock);
  switch (prop_id) {
    case PROP_CV:
      self->cv = g_value_get_enum (value);
      gst_tensor_if_configure_custom_prop (self);
      break;
    case PROP_CV_OPTION:
      g_free (self->custom.name);
      self->custom.name = g_value_dup_string (value);
      gst_tensor_if_configure_custom_prop (self);
      gst_tensor_if_set_property_cv_option (self, value, &self->cv_option);
      break;
    case PROP_OP:
      self->op = g_value_get_enum (value);
      break;
    case PROP_SV:
      gst_tensor_if_set_property_supplied_value (value, self->sv, ",");
      break;
    case PROP_THEN:
      self->act_then = g_value_get_enum (value);
      self->action_version[TIFSP_THEN_PAD]++;
      break;
    case PROP_THEN_OPTION:
      gst_tensor_if_set_property_glist (self, value, &self->then_option, ",");
      self->action_version[TIFSP_THEN_PAD]++;
      break;
    case PROP_ELSE:
      self->act_else = g_value_get_enum (value);
      self->action_version[TIFSP_ELSE_PAD]++;
      break;
    case PROP_ELSE_OPTION:
      gst_tensor_if_set_property_glist (self, value, &self->else_option, ",");
      self->action_version[TIFSP_ELSE_PAD]++;
      break;
    case PROP_SILENT:
      self->silent = g_value_get_boolean (value);
      break;
    default:
      G_OBJECT_WARN_INVALID_PROPERTY_ID (object, prop_id, pspec);
      break;
  }
  g_mutex_unlock (&self->lock);
}

/**
 * @brief Convert GList to GValue
 */
static void
gst_tensor_if_property_to_string (GValue * value, GList * prop_list,
    guint prop_id)
{
  GList *list;
  gchar *p;
  GPtrArray *arr;
  gchar **strings;
  guint len;

  if (prop_list == NULL) {
    g_value_set_string (value, "");
    return;
  }

  arr = g_ptr_array_new ();
  for (list = prop_list; list != NULL; list = list->next) {
    g_ptr_array_add (arr, g_strdup_printf ("%i", GPOINTER_TO_INT (list->data)));
  }
  g_ptr_array_add (arr, NULL);

  len = arr->len;

  if (prop_id == PROP_CV_OPTION && len % (NNS_TENSOR_RANK_LIMIT + 2) == 0) {
    gchar *dim;
    gchar *tensor = (gchar *) g_ptr_array_index (arr, len - 2);
    g_ptr_array_remove_index (arr, len - 2);
    strings = (gchar **) g_ptr_array_free (arr, FALSE);
    dim = g_strjoinv (":", strings);
    p = g_strjoin (",", dim, tensor, NULL);
    g_free (dim);
    g_free (tensor);
  } else {
    strings = (gchar **) g_ptr_array_free (arr, FALSE);
    p = g_strjoinv (",", strings);
  }

  g_strfreev (strings);
  g_value_take_string (value, p);
}

/**
 * @brief Convert GValue to supplied value according to delimiters
 */
static void
gst_tensor_if_get_property_supplied_value (GValue * value, tensor_if_sv_s * sv)
{
  guint i;
  gchar *p;
  GPtrArray *arr;
  gchar **strings;

  if (sv == NULL || sv->num == 0) {
    g_value_set_string (value, "");
    return;
  }

  arr = g_ptr_array_new ();
  for (i = 0; i < sv->num; i++) {
    if (sv->type == _NNS_FLOAT64) {
      g_ptr_array_add (arr, g_strdup_printf ("%lf", sv->data[i]._double));
    } else {
      g_ptr_array_add (arr, g_strdup_printf ("%ld",
              (long int) sv->data[i]._int64_t));
    }
  }
  g_ptr_array_add (arr, NULL);
  strings = (gchar **) g_ptr_array_free (arr, FALSE);
  p = g_strjoinv (",", strings);
  g_strfreev (strings);
  g_value_take_string (value, p);
}

/**
 * @brief Getter for tensor_if properties.
 */
static void
gst_tensor_if_get_property (GObject * object, guint prop_id,
    GValue * value, GParamSpec * pspec)
{
  GstTensorIf *self = GST_TENSOR_IF (object);

  g_mutex_lock (&self->lock);
  switch (prop_id) {
    case PROP_CV:
      g_value_set_enum (value, self->cv);
      break;
    case PROP_CV_OPTION:
      if (self->cv == TIFCV_CUSTOM) {
        g_value_set_string (value, self->custom.name ? self->custom.name : "");
      } else {
        gst_tensor_if_property_to_string (value, self->cv_option, prop_id);
      }
      break;
    case PROP_OP:
      g_value_set_enum (value, self->op);
      break;
    case PROP_SV:
      gst_tensor_if_get_property_supplied_value (value, self->sv);
      break;
    case PROP_THEN:
      g_value_set_enum (value, self->act_then);
      break;
    case PROP_THEN_OPTION:
      gst_tensor_if_property_to_string (value, self->then_option, prop_id);
      break;
    case PROP_ELSE:
      g_value_set_enum (value, self->act_else);
      break;
    case PROP_ELSE_OPTION:
      gst_tensor_if_property_to_string (value, self->else_option, prop_id);
      break;
    case PROP_SILENT:
      g_value_set_boolean (value, self->silent);
      break;
    default:
      G_OBJECT_WARN_INVALID_PROPERTY_ID (object, prop_id, pspec);
      break;
  }
  g_mutex_unlock (&self->lock);
}

/**
 * @brief Installs all the properties for tensor_if
 * @param[in] gobject_class Glib object class whose properties will be set
 */
static void
gst_tensor_if_install_properties (GObjectClass * gobject_class)
{
  g_object_class_install_property (gobject_class, PROP_SILENT,
      g_param_spec_boolean ("silent", "Silent", "Produce verbose output",
          FALSE, G_PARAM_READWRITE | G_PARAM_STATIC_STRINGS));

  g_object_class_install_property (gobject_class, PROP_CV,
      g_param_spec_enum ("compared-value", "CV",
          "Compared value from input tensor(s)", GST_TYPE_TENSOR_IF_CV,
          TIFCV_A_VALUE, G_PARAM_READWRITE | G_PARAM_STATIC_STRINGS));

  g_object_class_install_property (gobject_class, PROP_CV_OPTION,
      g_param_spec_string ("compared-value-option", "CV_OPTION",
          "Specify an element of the nth tensor or pick tensor ", "",
          G_PARAM_READWRITE | G_PARAM_STATIC_STRINGS));

  g_object_class_install_property (gobject_class, PROP_SV,
      g_param_spec_string ("supplied-value", "SV",
          " Supplied Value by user, up to two values ", "",
          G_PARAM_READWRITE | G_PARAM_STATIC_STRINGS));

  g_object_class_install_property (gobject_class, PROP_OP,
      g_param_spec_enum ("operator", "OP", "Comparison Operator",
          GST_TYPE_TENSOR_IF_OP, TIFOP_EQ,
          G_PARAM_READWRITE | G_PARAM_STATIC_STRINGS));

  g_object_class_install_property (gobject_class, PROP_THEN,
      g_param_spec_enum ("then", "THEN", "Action if it is TRUE",
          GST_TYPE_TENSOR_IF_ACT, TIFB_PASSTHROUGH,
          G_PARAM_READWRITE | G_PARAM_STATIC_STRINGS));

  g_object_class_install_property (gobject_class, PROP_THEN_OPTION,
      g_param_spec_string ("then-option", "THEN_OPTION",
          "Pick tensor ", "", G_PARAM_READWRITE | G_PARAM_STATIC_STRINGS));

  g_object_class_install_property (gobject_class, PROP_ELSE,
      g_param_spec_enum ("else", "ELSE", "Action if it is FALSE",
          GST_TYPE_TENSOR_IF_ACT, TIFB_SKIP,
          G_PARAM_READWRITE | G_PARAM_STATIC_STRINGS));

  g_object_class_install_property (gobject_class, PROP_ELSE_OPTION,
      g_param_spec_string ("else-option", "ELSE_OPTION",
          "Pick tensor ", "", G_PARAM_READWRITE | G_PARAM_STATIC_STRINGS));
}

/**
 * @brief event function for sink (gst element vmethod)
 */
static gboolean
gst_tensor_if_event (GstPad * pad, GstObject * parent, GstEvent * event)
{
  GstTensorIf *tensor_if;
  tensor_if = GST_TENSOR_IF (parent);

  switch (GST_EVENT_TYPE (event)) {
    case GST_EVENT_CAPS:
    {
      GstCaps *caps;

      gst_event_parse_caps (event, &caps);
      gst_tensors_config_free (&tensor_if->in_config);
      if (!gst_tensors_config_from_caps (&tensor_if->in_config, caps, TRUE)) {
        GST_ERROR_OBJECT (tensor_if, "Failed to parse caps.\n");
        gst_event_unref (event);
        return FALSE;
      }
      break;
    }
    default:
      break;
  }

  return gst_pad_event_default (pad, parent, event);
}

/**
 * @brief Checking if the source pad is created and if not, create TensorPad
 * @param tensor_if TensorIf Object
 * @param config Tensors Config Data
 * @param nth source ordering
 * @return TensorPad if pad is already created, then return created pad.
 *         If not return new pad after creation.
 */
static GstTensorPad *
gst_tensor_if_get_tensor_pad (GstTensorIf * tensor_if,
    GstTensorsConfig * config, gboolean * created, guint nth)
{
  GSList *walk;
  GstPad *pad;
  GstTensorPad *tensorpad;
  gchar *name;
  GstCaps *caps = NULL;
  GstEvent *event;

  walk = tensor_if->srcpads;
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
  GST_DEBUG_OBJECT (tensor_if, "creating pad: %d(%dth)",
      tensor_if->num_srcpads, nth);

  name = g_strdup_printf ("src_%d", nth);
  pad = gst_pad_new_from_static_template (&src_factory, name);
  g_free (name);

  tensorpad->pad = pad;
  tensorpad->nth = nth;
  tensorpad->last_ret = GST_FLOW_OK;
  tensorpad->last_ts = GST_CLOCK_TIME_NONE;

  tensor_if->srcpads = g_slist_append (tensor_if->srcpads, tensorpad);
  tensor_if->num_srcpads++;

  gst_pad_use_fixed_caps (pad);
  gst_pad_set_active (pad, TRUE);

  /* The input stream started before this conditional output existed. */
  event =
      gst_pad_get_sticky_event (tensor_if->sinkpad, GST_EVENT_STREAM_START, 0);
  if (event) {
    gst_pad_store_sticky_event (pad, event);
    gst_event_unref (event);
  }
  gst_element_add_pad (GST_ELEMENT_CAST (tensor_if), pad);

  caps = gst_tensor_pad_caps_from_config (pad, config);

  silent_debug_caps (tensor_if, caps, "out caps");
  gst_pad_set_caps (pad, caps);

  gst_caps_unref (caps);

  if (created) {
    *created = TRUE;
  }

  return tensorpad;
}

/**
 * @brief Check the status among sources in if
 * @param tensor_if TensorIf Object
 * @param TensorPad Tensorpad
 * @param ret return status of current pad
 * @return return status after check sources
 */
static GstFlowReturn
gst_tensor_if_combine_flows (GstTensorIf * tensor_if,
    GstTensorPad * pad, GstFlowReturn ret)
{
  GSList *walk;
  pad->last_ret = ret;

  if (ret != GST_FLOW_NOT_LINKED)
    goto done;

  for (walk = tensor_if->srcpads; walk; walk = g_slist_next (walk)) {
    GstTensorPad *opad = (GstTensorPad *) walk->data;
    ret = opad->last_ret;
    if (ret != GST_FLOW_NOT_LINKED)
      goto done;
  }
done:
  return ret;
}

/**
 * @brief Macro for operator function.
 */
#define operator_func(cv,t,op,sv1,sv2,ret) do { \
  switch (op) { \
    case TIFOP_EQ: ret = (cv._##t == sv1._##t) ? TRUE : FALSE; break; \
    case TIFOP_NE: ret = (cv._##t != sv1._##t) ? TRUE : FALSE; break; \
    case TIFOP_GT: ret = (cv._##t > sv1._##t) ? TRUE : FALSE; break; \
    case TIFOP_GE: ret = (cv._##t >= sv1._##t) ? TRUE : FALSE; break; \
    case TIFOP_LT: ret = (cv._##t < sv1._##t) ? TRUE : FALSE; break; \
    case TIFOP_LE: ret = (cv._##t <= sv1._##t) ? TRUE : FALSE; break; \
    case TIFOP_RANGE_INCLUSIVE: \
      ret = (sv1._##t <= cv._##t && cv._##t <= sv2._##t) ? TRUE : FALSE; break; \
    case TIFOP_RANGE_EXCLUSIVE: \
      ret = (sv1._##t < cv._##t && cv._##t < sv2._##t) ? TRUE : FALSE; break; \
    case TIFOP_NOT_IN_RANGE_INCLUSIVE: \
      ret = (cv._##t < sv1._##t || sv2._##t < cv._##t) ? TRUE : FALSE; break; \
    case TIFOP_NOT_IN_RANGE_EXCLUSIVE: \
      ret = (cv._##t <= sv1._##t || sv2._##t <= cv._##t) ? TRUE : FALSE; break; \
    default: break; \
  } \
} while (0)

/**
 * @brief Get comparison value
 */
static gboolean
gst_tensor_if_get_comparison_result (GstTensorIf * tensor_if,
    const tensor_if_props_s * props, tensor_data_s * cv, gboolean * result)
{
  gboolean ret = FALSE;
  tensor_data_s svtc_1, svtc_2;

  svtc_1.type = props->sv.type;
  svtc_1.data = props->sv.data[0];
  gst_tensor_data_typecast (&svtc_1, cv->type);

  svtc_2.type = props->sv.type;
  svtc_2.data = props->sv.data[1];
  gst_tensor_data_typecast (&svtc_2, cv->type);

  switch (cv->type) {
    case _NNS_INT32:
      operator_func (cv->data, int32_t, props->op, svtc_1.data, svtc_2.data,
          ret);
      break;
    case _NNS_UINT32:
      operator_func (cv->data, uint32_t, props->op, svtc_1.data,
          svtc_2.data, ret);
      break;
    case _NNS_INT16:
      operator_func (cv->data, int16_t, props->op, svtc_1.data, svtc_2.data,
          ret);
      break;
    case _NNS_UINT16:
      operator_func (cv->data, uint16_t, props->op, svtc_1.data,
          svtc_2.data, ret);
      break;
    case _NNS_INT8:
      operator_func (cv->data, int8_t, props->op, svtc_1.data, svtc_2.data,
          ret);
      break;
    case _NNS_UINT8:
      operator_func (cv->data, uint8_t, props->op, svtc_1.data, svtc_2.data,
          ret);
      break;
    case _NNS_FLOAT64:
      operator_func (cv->data, double, props->op, svtc_1.data, svtc_2.data,
          ret);
      break;
    case _NNS_FLOAT32:
      operator_func (cv->data, float, props->op, svtc_1.data, svtc_2.data, ret);
      break;
    case _NNS_INT64:
      operator_func (cv->data, int64_t, props->op, svtc_1.data, svtc_2.data,
          ret);
      break;
    case _NNS_UINT64:
      operator_func (cv->data, uint64_t, props->op, svtc_1.data,
          svtc_2.data, ret);
      break;
    default:
      GST_ERROR_OBJECT (tensor_if, "Unknown tensor type %d", cv->type);
      return FALSE;
  }
  *result = ret;
  return TRUE;
}

/**
 * @brief Calculate average value of the nth tensor
 */
static gboolean
gst_tensor_if_get_tensor_average (GstTensorIf * tensor_if,
    GstBuffer * buf, tensor_data_s * cv, guint nth)
{
  GstTensorInfo *_info;
  GstMemory *in_mem;
  GstMapInfo in_info;
  gdouble *avg = NULL;
  tensor_type type;

  in_mem = gst_tensor_buffer_get_nth_memory (buf, nth);
  if (!gst_memory_map (in_mem, &in_info, GST_MAP_READ)) {
    GST_WARNING_OBJECT (tensor_if, "Failed to map the input buffer.");
    gst_memory_unref (in_mem);
    return FALSE;
  }

  _info = gst_tensors_info_get_nth_info (&tensor_if->in_config.info, nth);
  type = _info->type;

  gst_tensor_data_raw_average (in_info.data, in_info.size, type, &avg);

  gst_memory_unmap (in_mem, &in_info);
  gst_memory_unref (in_mem);

  gst_tensor_data_set (cv, _NNS_FLOAT64, avg);
  gst_tensor_data_typecast (cv, type);

  g_free (avg);
  return TRUE;
}

/**
 * @brief Calculate compared value
 */
static gboolean
gst_tensor_if_calculate_cv (GstTensorIf * tensor_if,
    const tensor_if_props_s * props, GstBuffer * buf, tensor_data_s * cv)
{
  GstTensorInfo *_info;

  switch (props->cv) {
    case TIFCV_A_VALUE:
    {
      GstMemory *in_mem;
      GstMapInfo in_info;
      GList *list;
      uint32_t nth, i, n = 0;
      guint64 idx = 0, offset;
#if GLIB_CHECK_VERSION (2, 48, 0)
      guint64 term;
#endif
      gsize esize;
      tensor_dim target;
      const uint32_t *in_dim;
      tensor_type in_type;

      if (g_list_length (props->cv_option) != NNS_TENSOR_RANK_LIMIT + 1) {
        GST_ERROR_OBJECT (tensor_if,
            "Please specify a proper 'compared-value-option' property, e.g., 0:1:2:3,0");
        return FALSE;
      }
      for (list = props->cv_option; list->next != NULL; list = list->next) {
        target[n++] = GPOINTER_TO_INT (list->data);
      }

      nth = GPOINTER_TO_INT (list->data);
      if (gst_tensor_buffer_get_count (buf) <= nth) {
        GST_ERROR_OBJECT (tensor_if, "Index should be lower than buffer size");
        return FALSE;
      }

      _info = gst_tensors_info_get_nth_info (&tensor_if->in_config.info, nth);
      in_type = _info->type;
      in_dim = _info->dimension;

      esize = gst_tensor_get_element_size (in_type);
      if (esize == 0) {
        GST_ERROR_OBJECT (tensor_if, "The type of the tensor %u is invalid.",
            nth);
        return FALSE;
      }

      /* Find the byte offset of the element for mem access */
      offset = esize;
      for (i = 0; i < NNS_TENSOR_RANK_LIMIT; i++) {
        uint32_t dim = (in_dim[i] > 0) ? in_dim[i] : 1;

        if (target[i] >= dim) {
          GST_ERROR_OBJECT (tensor_if,
              "The compared value index %u of the dimension %u is out of bound, it should be less than %u.",
              target[i], i, dim);
          return FALSE;
        }
#if GLIB_CHECK_VERSION (2, 48, 0)
        if (!g_uint64_checked_mul (&term, target[i], offset) ||
            !g_uint64_checked_add (&idx, idx, term) ||
            !g_uint64_checked_mul (&offset, offset, dim)) {
          GST_ERROR_OBJECT (tensor_if,
              "The offset of the compared value in the tensor %u overflows.",
              nth);
          return FALSE;
        }
#else
        idx += (guint64) target[i] * offset;
        offset *= dim;
#endif
      }

      in_mem = gst_tensor_buffer_get_nth_memory (buf, nth);
      if (!gst_memory_map (in_mem, &in_info, GST_MAP_READ)) {
        GST_WARNING_OBJECT (tensor_if, "Failed to map the input buffer.");
        gst_memory_unref (in_mem);
        return FALSE;
      }

      if (in_info.size < esize || idx > in_info.size - esize) {
        GST_ERROR_OBJECT (tensor_if,
            "The compared value of the tensor %u is at offset %"
            G_GUINT64_FORMAT ", but the memory has %" G_GSIZE_FORMAT " bytes.",
            nth, idx, in_info.size);
        gst_memory_unmap (in_mem, &in_info);
        gst_memory_unref (in_mem);
        return FALSE;
      }

      gst_tensor_data_set (cv, in_type, in_info.data + idx);
      gst_memory_unmap (in_mem, &in_info);
      gst_memory_unref (in_mem);
      break;
    }
    case TIFCV_TENSOR_AVERAGE_VALUE:
    {
      uint32_t nth;
      if (g_list_length (props->cv_option) != 1) {
        GST_ERROR_OBJECT (tensor_if,
            "Please specify a proper 'compared-value-option' property, For TENSOR_AVERAGE_VALUE, specify only one tensor. Tensors is not supported.");
        return FALSE;
      }
      nth = GPOINTER_TO_INT (props->cv_option->data);
      if (gst_tensor_buffer_get_count (buf) <= nth) {
        GST_ERROR_OBJECT (tensor_if, "Index should be lower than buffer size");
        return FALSE;
      }
      return gst_tensor_if_get_tensor_average (tensor_if, buf, cv, nth);
    }
    default:
      GST_ERROR_OBJECT (tensor_if,
          "Compared value is not supported yet or not defined");
      return FALSE;
  }
  return TRUE;
}

/**
 * @brief Registers a callback for tensor_if custom condition
 * @return 0 if success. -ERRNO if error.
 */
int
nnstreamer_if_custom_register (const gchar * name, tensor_if_custom func,
    void *data)
{
  custom_cb_s *ptr;

  g_return_val_if_fail (name && strlen (name), -EINVAL);
  g_return_val_if_fail (func, -EINVAL);

  if (!(ptr = g_try_new0 (custom_cb_s, 1)))
    return -ENOMEM;

  ptr->func = func;
  ptr->data = data;

  if (register_subplugin (NNS_IF_CUSTOM, name, ptr))
    return 0;

  g_free (ptr);
  return -EINVAL;
}

/**
 * @brief Unregisters a callback for tensor_if custom condition
 * @return 0 if success. -ERRNO if error.
 */
int
nnstreamer_if_custom_unregister (const gchar * name)
{
  custom_cb_s *ptr;

  ptr = (custom_cb_s *) get_subplugin (NNS_IF_CUSTOM, name);
  if (!unregister_subplugin (NNS_IF_CUSTOM, name)) {
    ml_loge ("Failed to unregister custom callback %s.", name);
    return -EINVAL;
  }
  g_free (ptr);

  return 0;
}

/**
 * @brief Determining whether a given condition is true or false
 * @param tensor_if TensorIf Object
 * @param props the properties the buffer is handled with
 * @param buf gstbuffer from sink pad
 * @return return TRUE if no error
 */
static gboolean
gst_tensor_if_check_condition (GstTensorIf * tensor_if,
    const tensor_if_props_s * props, GstBuffer * buf, gboolean * result)
{
  gboolean ret = FALSE;

  if (props->cv == TIFCV_CUSTOM) {
    GstMemory *in_mem[NNS_TENSOR_SIZE_LIMIT];
    GstMapInfo in_info[NNS_TENSOR_SIZE_LIMIT];
    GstTensorMemory in_tensors[NNS_TENSOR_SIZE_LIMIT];
    guint i, j;

    if (!props->custom_configured) {
      nns_loge ("custom condition of the tensor_if is not configured.");
      return FALSE;
    }

    for (i = 0; i < tensor_if->in_config.info.num_tensors; i++) {
      in_mem[i] = gst_tensor_buffer_get_nth_memory (buf, i);
      if (!gst_memory_map (in_mem[i], &in_info[i], GST_MAP_READ)) {
        for (j = 0; j < i; j++) {
          gst_memory_unmap (in_mem[j], &in_info[j]);
          gst_memory_unref (in_mem[j]);
        }
        gst_memory_unref (in_mem[i]);

        GST_WARNING_OBJECT (tensor_if, "Cannot map input buffer(%d)\n", i);
        return FALSE;
      }
      in_tensors[i].data = in_info[i].data;
      in_tensors[i].size = in_info[i].size;
    }

    ret = props->custom_func (&tensor_if->in_config.info, in_tensors,
        props->custom_data, result);

    for (i = 0; i < tensor_if->in_config.info.num_tensors; i++) {
      gst_memory_unmap (in_mem[i], &in_info[i]);
      gst_memory_unref (in_mem[i]);
    }
  } else {
    tensor_data_s cv = {.type = _NNS_END,.data._uint8_t = 0 };
    if (!gst_tensor_if_calculate_cv (tensor_if, props, buf, &cv)) {
      GST_ERROR_OBJECT (tensor_if, " failed to calculate compared value");
      return FALSE;
    }
    ret = gst_tensor_if_get_comparison_result (tensor_if, props, &cv, result);
  }

  return ret;
}

/**
 * @brief Copy the actions and their options for a buffer
 * @note Call this with the lock held.
 */
static inline void
gst_tensor_if_get_actions (GstTensorIf * tensor_if, tensor_if_props_s * props)
{
  props->act[TIFSP_THEN_PAD] = tensor_if->act_then;
  props->option[TIFSP_THEN_PAD] = tensor_if->then_option;
  props->act[TIFSP_ELSE_PAD] = tensor_if->act_else;
  props->option[TIFSP_ELSE_PAD] = tensor_if->else_option;
  memcpy (props->action_version, tensor_if->action_version,
      sizeof (props->action_version));
}

/**
 * @brief Copy the properties a buffer is handled with, and keep the option
 *        lists until gst_tensor_if_release_props () is called
 */
static void
gst_tensor_if_take_props (GstTensorIf * tensor_if, tensor_if_props_s * props)
{
  g_mutex_lock (&tensor_if->lock);
  props->cv = tensor_if->cv;
  props->cv_option = tensor_if->cv_option;
  props->op = tensor_if->op;
  props->sv = tensor_if->sv[0];
  props->custom_configured = tensor_if->custom_configured;
  props->custom_func = tensor_if->custom.func;
  props->custom_data = tensor_if->custom.data;
  gst_tensor_if_get_actions (tensor_if, props);
  tensor_if->num_chains++;
  g_mutex_unlock (&tensor_if->lock);
}

/**
 * @brief Let the option lists replaced while the buffer was handled go
 */
static void
gst_tensor_if_release_props (GstTensorIf * tensor_if)
{
  GSList *retired = NULL;

  g_mutex_lock (&tensor_if->lock);
  if (--tensor_if->num_chains == 0) {
    retired = tensor_if->retired_options;
    tensor_if->retired_options = NULL;
  }
  g_mutex_unlock (&tensor_if->lock);

  if (retired)
    g_slist_free_full (retired, (GDestroyNotify) g_list_free);
}

/**
 * @brief chain function for sink (gst element vmethod)
 */
static GstFlowReturn
gst_tensor_if_chain (GstPad * pad, GstObject * parent, GstBuffer * buf)
{
  guint num_tensors, num_mems, i;
  GstFlowReturn res = GST_FLOW_OK;
  GstTensorIf *tensor_if = GST_TENSOR_IF (parent);
  gboolean condition_result = FALSE;
  tensor_if_behavior curr_act = TIFB_PASSTHROUGH;
  tensor_if_srcpads which_srcpad = TIFSP_THEN_PAD;
  GList *curr_act_option = NULL;
  GstTensorsConfig *config, new_config;
  GstTensorPad *srcpad;
  GstBuffer *outbuf = NULL;
  GstMemory *mem = NULL;
  gboolean created, config_changed;
  GstClockTime ts;
  tensor_if_props_s props;
  UNUSED (pad);

  num_tensors = tensor_if->in_config.info.num_tensors;
  GST_DEBUG_OBJECT (tensor_if, " Number of Tensors: %u", num_tensors);
  num_mems = gst_tensor_buffer_get_count (buf);
  if (num_mems != num_tensors) {
    GST_ELEMENT_ERROR (tensor_if, STREAM, WRONG_TYPE, (NULL),
        ("The buffer has %u tensors, but the caps declare %u.", num_mems,
            num_tensors));
    gst_buffer_unref (buf);
    return GST_FLOW_ERROR;
  }

  gst_tensor_if_take_props (tensor_if, &props);
  if (!gst_tensor_if_check_condition (tensor_if, &props, buf,
          &condition_result)) {
    gst_tensor_if_release_props (tensor_if);
    GST_ELEMENT_ERROR (tensor_if, STREAM, WRONG_TYPE, (NULL),
        ("Failed to check the condition of the incoming buffer."));
    gst_buffer_unref (buf);
    return GST_FLOW_ERROR;
  }

  /* the custom callback may have changed the actions of this buffer */
  if (props.cv == TIFCV_CUSTOM) {
    g_mutex_lock (&tensor_if->lock);
    gst_tensor_if_get_actions (tensor_if, &props);
    g_mutex_unlock (&tensor_if->lock);
  }

  which_srcpad = condition_result ? TIFSP_THEN_PAD : TIFSP_ELSE_PAD;
  curr_act = props.act[which_srcpad];
  curr_act_option = props.option[which_srcpad];

  config = &tensor_if->out_config[which_srcpad];
  config_changed = config->info.num_tensors == 0 ||
      tensor_if->config_version[which_srcpad] !=
      props.action_version[which_srcpad];
  gst_tensors_config_init (&new_config);
  if (config_changed)
    config = &new_config;

  if (config_changed) {
    config->rate_n = tensor_if->in_config.rate_n;
    config->rate_d = tensor_if->in_config.rate_d;
  }

  switch (curr_act) {
    case TIFB_PASSTHROUGH:
      if (config->info.num_tensors == 0) {
        gst_tensors_info_copy (&config->info, &tensor_if->in_config.info);
      }
      outbuf = gst_buffer_ref (buf);

      break;
    case TIFB_TENSORPICK:
    {
      GList *list;
      gint info_idx = 0;
      GstTensorInfo *dest, *src;

      outbuf = gst_buffer_new ();
      for (list = curr_act_option; list != NULL; list = list->next) {
        i = GPOINTER_TO_INT (list->data);
        if (i >= num_mems) {
          GST_ELEMENT_ERROR (tensor_if, STREAM, WRONG_TYPE, (NULL),
              ("Tensor index %u is outside the %u input tensors.", i, num_mems));
          res = GST_FLOW_ERROR;
          break;
        }
        src = gst_tensors_info_get_nth_info (&tensor_if->in_config.info, i);

        if (config->info.num_tensors == 0) {
          dest = gst_tensors_info_get_nth_info (&config->info, info_idx);
          info_idx++;

          gst_tensor_info_copy (dest, src);
        }

        mem = gst_tensor_buffer_get_nth_memory (buf, i);
        gst_tensor_buffer_append_memory (outbuf, mem, src);
      }
      if (res != GST_FLOW_OK) {
        if (info_idx > 0)
          gst_tensors_info_free (&config->info);
        break;
      }
      if (config->info.num_tensors == 0)
        config->info.num_tensors = info_idx;
      break;
    }
    case TIFB_SKIP:
      gst_tensor_if_release_props (tensor_if);
      goto done;
    default:
      GST_DEBUG_OBJECT (tensor_if, " Not defined behavior");
      break;
  }
  gst_tensor_if_release_props (tensor_if);

  if (res != GST_FLOW_OK) {
    gst_buffer_unref (outbuf);
    goto done;
  }

  if (config_changed) {
    /* Commit only a valid selection; failures keep the previous configuration. */
    gst_tensors_config_free (&tensor_if->out_config[which_srcpad]);
    tensor_if->out_config[which_srcpad] = new_config;
    gst_tensors_config_init (&new_config);
    tensor_if->config_version[which_srcpad] =
        props.action_version[which_srcpad];
    config = &tensor_if->out_config[which_srcpad];
  }

  srcpad =
      gst_tensor_if_get_tensor_pad (tensor_if, config, &created, which_srcpad);

  if (!created && config_changed) {
    GstCaps *caps = gst_tensor_pad_caps_from_config (srcpad->pad, config);

    gst_pad_set_caps (srcpad->pad, caps);
    gst_caps_unref (caps);
  }

  if (created) {
    GstEvent *event;

    event = gst_pad_get_sticky_event (tensor_if->sinkpad, GST_EVENT_SEGMENT, 0);
    if (event) {
      gst_pad_push_event (srcpad->pad, event);
    } else {
      GstSegment segment;
      gst_segment_init (&segment, GST_FORMAT_TIME);
      gst_pad_push_event (srcpad->pad, gst_event_new_segment (&segment));
    }
  }

  outbuf = gst_buffer_make_writable (outbuf);

  /* metadata from incoming buffer */
  gst_buffer_copy_into (outbuf, buf, GST_BUFFER_COPY_METADATA, 0, -1);

  ts = GST_BUFFER_TIMESTAMP (buf);
  if (srcpad->last_ts == GST_CLOCK_TIME_NONE || srcpad->last_ts != ts) {
    srcpad->last_ts = ts;
  } else {
    GST_DEBUG_OBJECT (tensor_if, "invalid timestamp %" GST_TIME_FORMAT,
        GST_TIME_ARGS (ts));
  }

  res = gst_pad_push (srcpad->pad, outbuf);
  res = gst_tensor_if_combine_flows (tensor_if, srcpad, res);

done:
  gst_tensors_config_free (&new_config);
  gst_buffer_unref (buf);
  return res;
}
