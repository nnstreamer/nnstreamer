/* SPDX-License-Identifier: LGPL-2.1-only */
/**
 * NNStreamer Common Header's Contents (pipeline extension)
 * Copyright (C) 2020 MyungJoo Ham <myungjoo.ham@samsung.com>
 */
/**
 * @file	nnstreamer_plugin_api_impl.c
 * @date	14 Apr 2020
 * @brief	Common data for NNStreamer, the GStreamer plugin for neural networks
 * @see		https://github.com/nnstreamer/nnstreamer
 * @author	MyungJoo Ham <myungjoo.ham@samsung.com>
 * @bug		No known bugs except for NYI items
 *
 */

#include <nnstreamer_util.h>
#include <string.h>
#include <tensor_common.h>

static const gchar *gst_tensor_time_sync_mode_string[] = {
  [SYNC_NOSYNC] = "nosync",
  [SYNC_SLOWEST] = "slowest",
  [SYNC_BASEPAD] = "basepad",
  [SYNC_REFRESH] = "refresh",
  [SYNC_END] = NULL
};

/**
 * @brief The old rank of tensor.
 */
#define NNS_TENSOR_RANK_LIMIT_PREV (4)

#define NNS_TENSOR_EXTRA_MAGIC 0xf00dc0de

/**
 * @brief Data structure to describe a "extra" tensor data.
 * This represents the information of the NNS_TENSOR_SIZE_LIMIT-th memory block for tensor stream.
 * @note Each entry of @a infos sizes the memory of the extra tensor as it was
 * copied into this block: a byte vector of the size of that memory, meta header
 * included. What the tensor holds is described by the caps of the stream or by
 * the meta header of the tensor itself, not by this entry.
 */
typedef struct
{
  uint32_t magic;
  uint32_t version;
  uint32_t num_extra_tensors;
  uint64_t reserved;
  GstTensorInfo infos[NNS_TENSOR_SIZE_EXTRA_LIMIT];
} GstTensorExtraInfo;

/**
 * @brief Read an extra tensor count from possibly byte-aligned memory.
 */
static guint32
gst_tensor_extra_info_get_count (const guint8 *data)
{
  guint32 count;

  memcpy (&count, data + G_STRUCT_OFFSET (GstTensorExtraInfo,
          num_extra_tensors), sizeof (count));
  return count;
}

/**
 * @brief Check if given memory has extra tensors.
 * @param[in] map GstMapInfo of GstMemory to be checked.
 * @return TRUE if @map has extra tensors, otherwise FALSE.
 */
static gboolean
gst_memory_map_is_extra_tensor (GstMapInfo * map)
{
  guint32 magic, count;

  g_return_val_if_fail (map != NULL, FALSE);

  if (map->size < sizeof (GstTensorExtraInfo))
    return FALSE;

  /* GstMemory may expose an offset into an otherwise aligned allocation. */
  memcpy (&magic, map->data + G_STRUCT_OFFSET (GstTensorExtraInfo, magic),
      sizeof (magic));

  /* check magic in header (extra info) of the memory */
  if (magic != NNS_TENSOR_EXTRA_MAGIC)
    return FALSE;

  /* the header comes from the buffer data, do not trust its tensor count */
  count = gst_tensor_extra_info_get_count (map->data);
  if (count > NNS_TENSOR_SIZE_EXTRA_LIMIT) {
    nns_loge ("Invalid extra header, the number of extra tensors (%u) "
        "exceeds the limit (%d).", count,
        NNS_TENSOR_SIZE_EXTRA_LIMIT);
    return FALSE;
  }

  return TRUE;
}

/**
 * @brief Initialize GstTensorExtraInfo in the byte-aligned memory @a data.
 * @param[out] data Memory for the header, with no alignment requirement.
 * @param[in] reserved_size The memory size of extra memory block.
 */
static void
gst_tensor_extra_info_init (guint8 *data, gsize reserved_size)
{
  guint i;
  guint32 value;
  guint64 reserved = reserved_size;
  GstTensorInfo info;

  g_return_if_fail (data != NULL);

  value = NNS_TENSOR_EXTRA_MAGIC;
  memcpy (data + G_STRUCT_OFFSET (GstTensorExtraInfo, magic), &value,
      sizeof (value));
  value = 0;
  memcpy (data + G_STRUCT_OFFSET (GstTensorExtraInfo, version), &value,
      sizeof (value));
  memcpy (data + G_STRUCT_OFFSET (GstTensorExtraInfo, num_extra_tensors),
      &value, sizeof (value));

  /* Preserve the native private layout, including its 64-bit reserved size. */
  memcpy (data + G_STRUCT_OFFSET (GstTensorExtraInfo, reserved), &reserved,
      sizeof (reserved));
  memset (&info, 0, sizeof (info));
  gst_tensor_info_init (&info);
  for (i = 0; i < NNS_TENSOR_SIZE_EXTRA_LIMIT; ++i) {
    memcpy (data + G_STRUCT_OFFSET (GstTensorExtraInfo, infos) +
        i * sizeof (info), &info, sizeof (info));
  }
}

/**
 * @brief Get the corresponding mode from the string value.
 * @param[in] str The string value for the mode.
 * @return Corresponding mode for the string. SYNC_END for errors.
 */
tensor_time_sync_mode
gst_tensor_time_sync_get_mode (const gchar * str)
{
  gint index;

  index = find_key_strv (gst_tensor_time_sync_mode_string, str);

  return (index < 0) ? SYNC_END : index;
}

/**
 * @brief Get the time-sync mode string.
 * @return Corresponding mode string.
 */
const gchar *
gst_tensor_time_sync_get_mode_string (tensor_time_sync_mode mode)
{
  return gst_tensor_time_sync_mode_string[mode];
}

/**
 * @brief Setup time sync option.
 * @param[in/out] filter "this" pointer. Sync mode & option MUST BE set already.
 * @return True if successfully set the option.
 */
gboolean
gst_tensor_time_sync_set_option_data (tensor_time_sync_data * sync)
{
  g_return_val_if_fail (sync != NULL, FALSE);

  if (sync->mode == SYNC_END || sync->option == NULL)
    return FALSE;

  switch (sync->mode) {
    case SYNC_NOSYNC:
      break;
    case SYNC_SLOWEST:
      break;
    case SYNC_BASEPAD:
    {
      g_auto (GStrv) strv = g_strsplit (sync->option, ":", 2);
      guint sink_id;
      guint duration;

      if (strv[0] != NULL)
        sink_id = (guint) g_ascii_strtoull (strv[0], NULL, 10);
      else
        sink_id = 0;

      if (strv[0] != NULL && strv[1] != NULL)
        duration = (guint) g_ascii_strtoull (strv[1], NULL, 10);
      else
        duration = G_MAXINT;

      sync->data_basepad.sink_id = sink_id;
      sync->data_basepad.duration = duration;
      break;
    }
    default:
      /* unknown mode */
      GST_WARNING ("Unknown mode = %d", sync->mode);
      return FALSE;
  }

  return TRUE;
}

/**
 * @brief Internal function to detect EOS using the number of empty pads.
 * @param[in] collect Collect pad.
 * @param[in] sync Synchronization option.
 * @param[in] empty The number of empty pads (pad has no buffer).
 * @return True if EOS.
 */
static gboolean
_gst_tensor_time_sync_is_eos (GstCollectPads * collect,
    tensor_time_sync_data * sync, guint empty)
{
  guint total;
  gboolean is_eos = FALSE;

  total = g_slist_length (collect->data);

  switch (sync->mode) {
    case SYNC_REFRESH:
      if (empty == total)
        is_eos = TRUE;
      break;
    default:
      if (empty > 0)
        is_eos = TRUE;
      break;
  }

  return is_eos;
}

/**
 * @brief A function call to decide current timestamp among collected pads based on PTS.
 * It will decide current timestamp according to sync option.
 * GstMeta is also copied with same sync mode.
 */
gboolean
gst_tensor_time_sync_get_current_time (GstCollectPads * collect,
    tensor_time_sync_data * sync, GstClockTime * current_time,
    GstBuffer * tensors_buf)
{
  GSList *walk = NULL;
  guint count, empty_pad;

  g_return_val_if_fail (collect != NULL, FALSE);
  g_return_val_if_fail (sync != NULL, FALSE);
  g_return_val_if_fail (current_time != NULL, FALSE);

  walk = collect->data;
  count = empty_pad = 0;

  while (walk) {
    GstCollectData *data;
    GstBuffer *buf;
    gboolean need_update = FALSE;

    data = (GstCollectData *) walk->data;
    buf = gst_collect_pads_peek (collect, data);
    walk = g_slist_next (walk);

    if (buf) {
      switch (sync->mode) {
        case SYNC_NOSYNC:
          /* fall-through */
        case SYNC_SLOWEST:
        case SYNC_REFRESH:
          if (*current_time < GST_BUFFER_PTS (buf))
            need_update = TRUE;
          break;
        case SYNC_BASEPAD:
          if (count == sync->data_basepad.sink_id)
            need_update = TRUE;
          break;
        default:
          break;
      }
      if (need_update) {
        *current_time = GST_BUFFER_PTS (buf);
        gst_buffer_copy_into (tensors_buf, buf, GST_BUFFER_COPY_METADATA,
            0, -1);
      }
      gst_buffer_unref (buf);
    } else {
      empty_pad++;
    }

    count++;
  }

  return _gst_tensor_time_sync_is_eos (collect, sync, empty_pad);
}

/**
 * @brief A function to be called while processing a flushing event.
 * It should clear old buffer and reset pad data.
 */
void
gst_tensor_time_sync_flush (GstCollectPads * collect)
{
  GSList *walk;
  GstTensorCollectPadData *pad;

  g_return_if_fail (collect != NULL);

  walk = collect->data;
  while (walk) {
    pad = (GstTensorCollectPadData *) walk->data;

    if (pad->buffer) {
      gst_buffer_unref (pad->buffer);
      pad->buffer = NULL;
    }

    walk = g_slist_next (walk);
  }
}

/**
 * @brief Select a buffer once all pads have caught up.
 */
static void
_gst_tensor_time_sync_buffer_update (GstCollectPads * collect,
    GstCollectData * data, GstClockTime current, GstClockTime base,
    tensor_time_sync_data * sync)
{
  GstTensorCollectPadData *pad;
  GstBuffer *buf;

  pad = (GstTensorCollectPadData *) data;

  buf = gst_collect_pads_peek (collect, data);
  if (buf != NULL) {
    if ((sync->mode == SYNC_SLOWEST && pad->buffer != NULL &&
            (ABS (GST_CLOCK_DIFF (current, GST_BUFFER_PTS (pad->buffer))) <
                ABS (GST_CLOCK_DIFF (current, GST_BUFFER_PTS (buf))))) ||
        (sync->mode == SYNC_BASEPAD && pad->buffer != NULL &&
            (((GstClockTime) ABS (GST_CLOCK_DIFF (current,
                            GST_BUFFER_PTS (buf)))) > base))) {
      /* keep last buffer */
    } else {
      /* update last buffer */
      if (pad->buffer != NULL)
        gst_buffer_unref (pad->buffer);
      pad->buffer = gst_collect_pads_pop (collect, data);
    }

    gst_buffer_unref (buf);
  }
}

/**
 * @brief Internal function to count the tensors of a flexible buffer that
 *        gst_tensor_buffer_from_config() has split out of a single memory.
 * @param buf the split buffer, which has two or more memories
 * @return the number of tensors to collect, which leaves out the bytes after
 *         the last tensor, or 0 if the last memory holds more tensors than
 *         the split could separate.
 */
static guint
_gst_tensor_time_sync_count_split (GstBuffer * buf)
{
  guint n_mem = gst_buffer_n_memory (buf);
  guint n_tensor = gst_tensor_buffer_get_count (buf);
  GstMemory *last;
  GstTensorMetaInfo meta;

  /* the last memory is an extra-tensors memory */
  if (n_tensor > n_mem)
    return n_tensor;

  last = gst_buffer_peek_memory (buf, n_mem - 1);
  if (!gst_tensor_meta_info_parse_memory (&meta, last))
    return n_mem - 1;

  if (gst_tensor_meta_info_get_header_size (&meta) +
      gst_tensor_meta_info_get_data_size (&meta) ==
      gst_memory_get_sizes (last, NULL, NULL))
    return n_mem;

  return 0;
}

/**
 * @brief A function call to make tensors from collected pads.
 * It decide which buffer is going to be used according to sync option.
 * @return GST_FLOW_OK to push buffer, GST_FLOW_EOS at end-of-stream,
 *         GST_FLOW_CUSTOM_SUCCESS if there is nothing to push yet, and
 *         GST_FLOW_ERROR if a collected buffer does not fit its pad.
 */
GstFlowReturn
gst_tensor_time_sync_buffer_from_collectpad (GstCollectPads * collect,
    tensor_time_sync_data * sync, GstClockTime current_time,
    GstBuffer * tensors_buf, GstTensorsConfig * configs)
{
  GSList *walk = NULL;
  GstCollectData *data;
  GstTensorCollectPadData *pad;
  GstBuffer *buf = NULL;
  GstMemory *mem;
  gint old_numerator = G_MAXINT;
  gint old_denominator = G_MAXINT;
  guint counting, empty_pad;
  GstTensorsConfig in_configs;
  GstClockTime base_time = 0;
  GstTensorInfo *_info;
  guint i, j;
  GstMemory *in_mem[NNS_TENSOR_SIZE_LIMIT];
  tensor_format in_formats[NNS_TENSOR_SIZE_LIMIT];
  GstFlowReturn ret = GST_FLOW_CUSTOM_SUCCESS;

  g_return_val_if_fail (collect != NULL, GST_FLOW_ERROR);
  g_return_val_if_fail (sync != NULL, GST_FLOW_ERROR);
  g_return_val_if_fail (tensors_buf != NULL, GST_FLOW_ERROR);
  g_return_val_if_fail (configs != NULL, GST_FLOW_ERROR);

  /**
   * Advance a lagging pad before popping any ready buffer. A retry must
   * see the same candidates, even at repeated timestamps, and the same
   * gap between base buffers. The collect callback holds the stream lock.
   */
  if (sync->mode == SYNC_SLOWEST || sync->mode == SYNC_BASEPAD) {
    for (walk = collect->data; walk != NULL; walk = walk->next) {
      data = walk->data;
      if (data->buffer && GST_BUFFER_PTS (data->buffer) < current_time) {
        pad = (GstTensorCollectPadData *) data;
        if (pad->buffer != NULL)
          gst_buffer_unref (pad->buffer);
        pad->buffer = gst_collect_pads_pop (collect, data);
        return GST_FLOW_CUSTOM_SUCCESS;
      }
    }
  }

  walk = collect->data;
  counting = empty_pad = 0;

  if (sync->mode == SYNC_BASEPAD) {
    walk = g_slist_nth (walk, sync->data_basepad.sink_id);
    if (walk == NULL) {
      GST_ERROR_OBJECT (collect, "Cannot get GstCollectData from GSList");
      return GST_FLOW_CUSTOM_SUCCESS;
    }

    data = (GstCollectData *) walk->data;
    pad = (GstTensorCollectPadData *) data;

    buf = gst_collect_pads_peek (collect, data);
    if (buf != NULL) {
      if (pad->buffer != NULL) {
        GstClockTimeDiff gap = ABS (GST_CLOCK_DIFF (GST_BUFFER_PTS (buf),
                GST_BUFFER_PTS (pad->buffer)));

        /* equal timestamps must not wrap the tolerance to G_MAXUINT64 */
        base_time = MIN ((GstClockTimeDiff) sync->data_basepad.duration,
            (gap > 0) ? (gap - 1) : 0);
      }
      gst_buffer_unref (buf);
    }
  }

  walk = collect->data;

  gst_tensors_config_init (&in_configs);

  while (walk) {
    gboolean configured = FALSE;
    gboolean is_empty = FALSE;

    data = (GstCollectData *) walk->data;
    pad = (GstTensorCollectPadData *) data;

    if (gst_pad_has_current_caps (data->pad)) {
      GstCaps *caps = gst_pad_get_current_caps (data->pad);

      gst_tensors_config_free (&in_configs);
      configured = gst_tensors_config_from_caps (&in_configs, caps, TRUE);

      gst_caps_unref (caps);
    }

    /**
     * This would be an internal logic error.
     * in_configs should be already confirmed valid at the negotiation phase
     * and this function should be called in a running pipeline.
     * If new sync mode is enabled (e.g., handle output when a pad gets new buffer),
     * this may cause unexpected exception.
     */
    if (!configured) {
      goto error;
    }

    if (in_configs.rate_d < old_denominator)
      old_denominator = in_configs.rate_d;
    if (in_configs.rate_n < old_numerator)
      old_numerator = in_configs.rate_n;

    walk = g_slist_next (walk);

    switch (sync->mode) {
      case SYNC_SLOWEST:
        /* fall-through */
      case SYNC_BASEPAD:
        _gst_tensor_time_sync_buffer_update (collect, data, current_time,
            base_time, sync);
        buf = gst_buffer_ref (pad->buffer);
        is_empty = (buf == NULL);
        break;
      case SYNC_NOSYNC:
        buf = gst_collect_pads_pop (collect, data);
        is_empty = (buf == NULL);
        break;
      case SYNC_REFRESH:
        buf = gst_collect_pads_pop (collect, data);
        if (buf != NULL) {
          if (pad->buffer != NULL) {
            gst_buffer_unref (pad->buffer);
          }
          pad->buffer = gst_buffer_ref (buf);
        } else {
          if (pad->buffer == NULL) {
            ml_logd ("Not the all buffers are arrived yet.");
            goto error;
          }
          is_empty = TRUE;
          buf = gst_buffer_ref (pad->buffer);
        }
        break;
      default:
        break;
    }

    if (GST_IS_BUFFER (buf)) {
      gboolean is_static = gst_tensors_config_is_static (&in_configs);
      guint32 n_tensor = 0;

      /* A flexible pad takes as many tensors as the incoming memories. */
      if (!is_static)
        n_tensor = gst_tensor_buffer_get_count (buf);

      buf = gst_tensor_buffer_from_config (buf, &in_configs);
      if (buf == NULL) {
        nns_loge ("The buffer of %s:%s does not fit its tensors config.",
            GST_DEBUG_PAD_NAME (data->pad));
        ret = GST_FLOW_ERROR;
        goto error;
      }

      if (is_static) {
        n_tensor = gst_tensor_buffer_get_count (buf);
      } else if (n_tensor == 1 && gst_buffer_n_memory (buf) > 1) {
        /* a single memory holding several flexible tensors has been split */
        n_tensor = _gst_tensor_time_sync_count_split (buf);
        if (n_tensor == 0) {
          nns_loge ("The buffer of %s:%s holds more flexible tensors in one "
              "memory than can be split (%d).",
              GST_DEBUG_PAD_NAME (data->pad), NNS_TENSOR_MEMORY_MAX);
          gst_buffer_unref (buf);
          ret = GST_FLOW_ERROR;
          goto error;
        }
      }

      if ((is_static && n_tensor != in_configs.info.num_tensors) ||
          n_tensor > NNS_TENSOR_SIZE_LIMIT - counting) {
        nns_loge ("The buffer of %s:%s has %u tensors, cannot collect it "
            "(%u tensors collected, the limit is %d).",
            GST_DEBUG_PAD_NAME (data->pad), n_tensor, counting,
            NNS_TENSOR_SIZE_LIMIT);
        gst_buffer_unref (buf);
        ret = GST_FLOW_ERROR;
        goto error;
      }

      if (gst_tensors_config_is_flexible (&in_configs))
        configs->info.format = _NNS_TENSOR_FORMAT_FLEXIBLE;

      for (i = 0; i < n_tensor; ++i) {
        in_mem[counting] = gst_tensor_buffer_get_nth_memory (buf, i);

        /* set info */
        gst_tensor_info_copy (gst_tensors_info_get_nth_info (&configs->info,
                counting), gst_tensors_info_get_nth_info (&in_configs.info, i));
        in_formats[counting] = in_configs.info.format;
        counting++;
      }

      gst_buffer_unref (buf);
    }
    if (is_empty)
      empty_pad++;
  }

  /* append memories to output buffer */
  for (i = 0; i < counting; i++) {
    _info = gst_tensors_info_get_nth_info (&configs->info, i);
    mem = in_mem[i];

    if (gst_tensors_config_is_flexible (configs)) {
      /* append header if input tensor is not flexible */
      if (in_formats[i] != _NNS_TENSOR_FORMAT_FLEXIBLE) {
        GstTensorMetaInfo meta;

        gst_tensor_info_convert_to_meta (_info, &meta);
        mem = gst_tensor_meta_info_append_header (&meta, in_mem[i]);
        gst_memory_unref (in_mem[i]);
      }
    }

    if (!gst_tensor_buffer_append_memory (tensors_buf, mem, _info)) {
      for (j = i + 1; j < counting; j++)
        gst_memory_unref (in_mem[j]);

      nns_loge ("Failed to append memory to buffer.");
      gst_tensors_config_free (&in_configs);
      return GST_FLOW_CUSTOM_SUCCESS;
    }
  }

  configs->info.num_tensors = counting;
  configs->rate_d = old_denominator;
  configs->rate_n = old_numerator;

  GST_BUFFER_PTS (tensors_buf) = current_time;

  gst_tensors_config_free (&in_configs);

  /* check eos */
  if (_gst_tensor_time_sync_is_eos (collect, sync, empty_pad))
    return GST_FLOW_EOS;
  return GST_FLOW_OK;

error:
  for (i = 0; i < counting; i++)
    gst_memory_unref (in_mem[i]);

  gst_tensors_config_free (&in_configs);
  return ret;
}

/**
 * @brief Configure gst-buffer with tensors information.
 * NNStreamer handles single memory chunk as single tensor.
 * If incoming buffer has invalid memories, separate it and generate new gst-buffer using tensors information.
 * Bytes of a flexible buffer that do not describe a tensor are handed over as the last memory of the result.
 * Note that this function always takes the ownership of input buffer.
 * @param in input buffer
 * @param config tensors config structure
 * @return Newly allocated buffer. Null if failed. Caller should unref the buffer using gst_buffer_unref().
 */
GstBuffer *
gst_tensor_buffer_from_config (GstBuffer * in, GstTensorsConfig * config)
{
  GstBuffer *out = NULL;
  GstMemory *all = NULL;
  GstMapInfo map;
  guint i, num;
  gsize total, offset;
  gsize mem_size[NNS_TENSOR_MEMORY_MAX];
  gboolean configured = FALSE;
  gboolean is_extra = FALSE;

  if (!GST_IS_BUFFER (in)) {
    nns_loge ("Failed to get tensor buffer, invalid input buffer.");
    return NULL;
  }

  if (!gst_tensors_config_validate (config)) {
    nns_loge ("Failed to get tensor buffer, invalid tensor configuration.");
    goto error;
  }

  num = gst_buffer_n_memory (in);
  total = gst_buffer_get_size (in);

  /* get memory size */
  if (gst_tensors_config_is_static (config)) {
    if (num == config->info.num_tensors) {
      /* Do nothing, pass input buffer. */
      out = gst_buffer_ref (in);
      goto done;
    }

    num = config->info.num_tensors;
    if ((is_extra = (num > NNS_TENSOR_MEMORY_MAX)))
      num = NNS_TENSOR_MEMORY_MAX;
    for (i = 0; i < num; i++)
      mem_size[i] = gst_tensors_info_get_size (&config->info, i);
    if (is_extra) {
      mem_size[num - 1] += sizeof (GstTensorExtraInfo);
      for (; i < config->info.num_tensors; i++)
        mem_size[num - 1] += gst_tensors_info_get_size (&config->info, i);
    }
  } else {
    GstTensorMetaInfo meta;
    gsize hsize;

    if (num > 1) {
      /* Suppose it is already configured. */
      out = gst_buffer_ref (in);
      goto done;
    }

    if (!gst_buffer_map (in, &map, GST_MAP_READ)) {
      nns_loge ("Failed to get tensor buffer, cannot get the memory info.");
      goto error;
    }

    gst_tensor_meta_info_init (&meta);
    hsize = gst_tensor_meta_info_get_header_size (&meta);

    num = 0;
    offset = 0;
    while (offset < total) {
      if (num >= NNS_TENSOR_MEMORY_MAX - 1 || (total - offset) < hsize ||
          !gst_tensor_meta_info_parse_header (&meta, map.data + offset)) {
        /* Suppose remained memory may include extra tensors. */
        mem_size[num++] = total - offset;
        break;
      }

      mem_size[num] = gst_tensor_meta_info_get_header_size (&meta);

      if (mem_size[num] == 0) {
        /* Parsed header of an unknown version, cannot tell the tensors apart. */
        mem_size[num++] = total - offset;
        break;
      }

      mem_size[num] += gst_tensor_meta_info_get_data_size (&meta);

      offset += mem_size[num];
      num++;
    }

    gst_buffer_unmap (in, &map);

    if (num == 1) {
      /* Do nothing, pass input buffer. */
      out = gst_buffer_ref (in);
      goto done;
    }
  }

  /* configure output buffer */
  out = gst_buffer_new ();
  all = gst_buffer_get_all_memory (in);
  offset = 0;

  for (i = 0; i < num; i++) {
    /* invalid memory size */
    if (offset + mem_size[i] > total) {
      nns_loge ("Failed to get tensor buffer, data size is mismatched.");
      goto error;
    }

    gst_buffer_append_memory (out, gst_memory_share (all, offset, mem_size[i]));
    offset += mem_size[i];
  }

  gst_buffer_copy_into (out, in, GST_BUFFER_COPY_METADATA, 0, -1);

done:
  configured = TRUE;
error:
  gst_buffer_unref (in);

  if (all)
    gst_memory_unref (all);

  if (!configured) {
    if (out) {
      gst_buffer_unref (out);
      out = NULL;
    }
  }

  return out;
}

/**
 * @brief Internal struct to handle aggregation data in hash table.
 */
typedef struct
{
  GstAdapter *adapter;
  guint64 stamp; /**< last use of the adapter, the default data counts the uses of the table */
  guint64 dropped; /**< the number of drops of pending data, counted in the default data */
} gst_tensor_aggregation_data_s;

/**
 * @brief Internal function to free aggregation data.
 */
static void
gst_tensor_aggregation_free_data (gpointer data)
{
  gst_tensor_aggregation_data_s *aggr;

  aggr = (gst_tensor_aggregation_data_s *) data;
  if (aggr) {
    gst_adapter_clear (aggr->adapter);
    g_object_unref (aggr->adapter);

    g_free (aggr);
  }
}

/**
 * @brief Internal function to add new aggregation data.
 */
static gst_tensor_aggregation_data_s *
gst_tensor_aggregation_add_data (GHashTable * table, const gint64 key)
{
  gst_tensor_aggregation_data_s *aggr;
  gint64 *hashkey;

  g_return_val_if_fail (table != NULL, NULL);

  hashkey = g_new (gint64, 1);
  *hashkey = key;

  aggr = g_new0 (gst_tensor_aggregation_data_s, 1);
  aggr->adapter = gst_adapter_new ();

  g_hash_table_insert (table, hashkey, aggr);
  return aggr;
}

/**
 * @brief Internal function to get aggregation data.
 */
static gst_tensor_aggregation_data_s *
gst_tensor_aggregation_get_data (GHashTable * table, const gint64 key)
{
  g_return_val_if_fail (table != NULL, NULL);

  return (gst_tensor_aggregation_data_s *) g_hash_table_lookup (table, &key);
}

/**
 * @brief Internal function to make room in a full table.
 * Every adapter holding no data goes first since dropping it loses no data, then the least recently used one if none was empty.
 * The default adapter always stays.
 */
static void
gst_tensor_aggregation_evict (GHashTable * table)
{
  GHashTableIter iter;
  gpointer key, value;
  gst_tensor_aggregation_data_s *aggr, *base = NULL, *oldest = NULL;
  gint64 *oldest_key = NULL;

  g_hash_table_iter_init (&iter, table);
  while (g_hash_table_iter_next (&iter, &key, &value)) {
    aggr = (gst_tensor_aggregation_data_s *) value;

    if (*((gint64 *) key) == 0) {
      base = aggr;
      continue;
    }

    if (gst_adapter_available (aggr->adapter) == 0) {
      g_hash_table_iter_remove (&iter);
    } else if (!oldest || aggr->stamp < oldest->stamp) {
      oldest = aggr;
      oldest_key = (gint64 *) key;
    }
  }

  if (oldest && g_hash_table_size (table) >= NNS_TENSOR_AGGREGATION_MAX) {
    if (base) {
      base->dropped++;

      if ((base->dropped & (base->dropped - 1)) == 0) {
        nns_logw ("Too many aggregation ids (max %u), dropped %"
            G_GSIZE_FORMAT " bytes of the least recently used id %"
            G_GINT64_FORMAT ". Its next data starts a new aggregate. %"
            G_GUINT64_FORMAT " drops so far, logged again at %"
            G_GUINT64_FORMAT ".", NNS_TENSOR_AGGREGATION_MAX,
            gst_adapter_available (oldest->adapter), *oldest_key,
            base->dropped, base->dropped * 2);
      }
    }

    g_hash_table_remove (table, oldest_key);
  }
}

/**
 * @brief Internal function to remove all buffers from aggregation data.
 */
static void
gst_tensor_aggregation_clear_internal (gpointer key, gpointer value,
    gpointer user_data)
{
  gst_tensor_aggregation_data_s *aggr;

  UNUSED (key);
  UNUSED (user_data);

  aggr = (gst_tensor_aggregation_data_s *) value;
  if (aggr) {
    gst_adapter_clear (aggr->adapter);
  }
}

/**
 * @brief Gets new hash table for tensor aggregation.
 * @return Newly allocated hash table, caller should release this using g_hash_table_destroy().
 */
GHashTable *
gst_tensor_aggregation_init (void)
{
  GHashTable *table;

  table = g_hash_table_new_full (g_int64_hash, g_int64_equal, g_free,
      gst_tensor_aggregation_free_data);

  /**
   * Add default adapter (for the case if buffer has no specific id).
   * If gst-buffer has tensor-meta which includes client-id,
   * e.g., aggregation frames from multiple clients on query-server pipeline,
   * nnstreamer element should parse meta and request adapter with this id.
   * However, on normal pipeline, gst-buffer does not contain tensor-meta,
   * then the element may request adapter with null key string.
   */
  gst_tensor_aggregation_add_data (table, 0);

  return table;
}

/**
 * @brief Clears buffers from adapter.
 * @param table a hash table instance initialized with gst_tensor_aggregation_init()
 * @param key the key to look up (set 0 to get default adapter)
 */
void
gst_tensor_aggregation_clear (GHashTable * table, const gint64 key)
{
  gst_tensor_aggregation_data_s *aggr;

  g_return_if_fail (table != NULL);

  aggr = gst_tensor_aggregation_get_data (table, key);
  gst_tensor_aggregation_clear_internal (NULL, aggr, NULL);
}

/**
 * @brief Clears buffers from all adapters in hash table.
 * @param table a hash table instance initialized with gst_tensor_aggregation_init()
 */
void
gst_tensor_aggregation_clear_all (GHashTable * table)
{
  g_hash_table_foreach (table, gst_tensor_aggregation_clear_internal, NULL);
}

/**
 * @brief Gets adapter from hash table.
 * @param table a hash table instance initialized with gst_tensor_aggregation_init()
 * @param key the key to look up (set 0 to get default adapter)
 * @return gst-adapter instance. DO NOT release this instance.
 * @note The table keeps at most NNS_TENSOR_AGGREGATION_MAX adapters. Asking for a new key when it is full releases the empty adapters, or the least recently used one, so use the returned adapter before calling this with another key. The data pending in a released adapter is dropped, and the next data of its key starts a new aggregate.
 */
GstAdapter *
gst_tensor_aggregation_get_adapter (GHashTable * table, const gint64 key)
{
  gst_tensor_aggregation_data_s *aggr, *base;

  g_return_val_if_fail (table != NULL, NULL);

  aggr = gst_tensor_aggregation_get_data (table, key);
  if (!aggr) {
    if (g_hash_table_size (table) >= NNS_TENSOR_AGGREGATION_MAX)
      gst_tensor_aggregation_evict (table);

    /*append new data */
    aggr = gst_tensor_aggregation_add_data (table, key);
  }

  if (key != 0) {
    base = gst_tensor_aggregation_get_data (table, 0);
    if (base)
      aggr->stamp = ++base->stamp;
  }

  return aggr->adapter;
}

/**
 * @brief Internal function to check tensor dimensions to append old caps for backward compatibility (rank 4).
 */
static gboolean
_append_prev_caps (const GstTensorsConfig * config)
{
  GstTensorsInfo *info;
  GstTensorInfo *_info;
  guint i, min_rank;

  g_return_val_if_fail (config != NULL, FALSE);

  info = (GstTensorsInfo *) (&config->info);
  if (!gst_tensors_info_validate (info))
    return FALSE;

  for (i = 0; i < info->num_tensors; i++) {
    _info = gst_tensors_info_get_nth_info (info, i);

    min_rank = gst_tensor_dimension_get_min_rank (_info->dimension);

    if (min_rank > NNS_TENSOR_RANK_LIMIT_PREV)
      return FALSE;
  }

  return TRUE;
}

/**
 * @brief Internal function to check tensors-info string includes item (dimension, type, or name).
 */
static gboolean
_is_empty_info_string (const gchar * str)
{
  gboolean is_empty = TRUE;

  if (str) {
    gchar **str_array;
    guint i, num;

    str_array = g_strsplit (str, ",", -1);
    num = g_strv_length (str_array);

    for (i = 0; i < num; i++) {
      g_strstrip (str_array[i]);

      if (str_array[i] && str_array[i][0] != '\0') {
        is_empty = FALSE;
        break;
      }
    }

    g_strfreev (str_array);
  }

  return is_empty;
}

/**
 * @brief Internal function to get caps for single tensor from config.
 */
static GstCaps *
_get_tensor_caps (const GstTensorsConfig * config)
{
  GstCaps *caps, *prev1, *prev2;
  GstTensorsInfo *info;
  GstTensorInfo *_info;
  gboolean append_prev;

  g_return_val_if_fail (config != NULL, NULL);

  info = (GstTensorsInfo *) (&config->info);
  if (info->num_tensors > 1)
    return NULL;

  caps = gst_caps_from_string (GST_TENSOR_CAP_DEFAULT);
  _info = gst_tensors_info_get_nth_info (info, 0);

  /* caps for backward compatibility */
  prev1 = prev2 = NULL;
  append_prev = _append_prev_caps (config);
  if (append_prev) {
    prev1 = gst_caps_from_string (GST_TENSOR_CAP_DEFAULT);
    prev2 = gst_caps_from_string (GST_TENSOR_CAP_DEFAULT);
  }

  if (gst_tensor_dimension_is_valid (_info->dimension)) {
    g_autofree gchar *dim_str =
        gst_tensor_get_dimension_string (_info->dimension);

    gst_caps_set_simple (caps, "dimension", G_TYPE_STRING, dim_str, NULL);

    if (append_prev) {
      g_autofree gchar *dim_prev1 =
          gst_tensor_get_rank_dimension_string (_info->dimension,
          NNS_TENSOR_RANK_LIMIT_PREV, FALSE);
      g_autofree gchar *dim_prev2 =
          gst_tensor_get_rank_dimension_string (_info->dimension,
          NNS_TENSOR_RANK_LIMIT_PREV, TRUE);

      gst_caps_set_simple (prev1, "dimension", G_TYPE_STRING, dim_prev1, NULL);
      gst_caps_set_simple (prev2, "dimension", G_TYPE_STRING, dim_prev2, NULL);
    }
  }

  if (_info->type != _NNS_END) {
    const gchar *type_str = gst_tensor_get_type_string (_info->type);

    gst_caps_set_simple (caps, "type", G_TYPE_STRING, type_str, NULL);

    if (append_prev) {
      gst_caps_set_simple (prev1, "type", G_TYPE_STRING, type_str, NULL);
      gst_caps_set_simple (prev2, "type", G_TYPE_STRING, type_str, NULL);
    }
  }

  if (config->rate_n >= 0 && config->rate_d > 0) {
    gst_caps_set_simple (caps, "framerate", GST_TYPE_FRACTION,
        config->rate_n, config->rate_d, NULL);

    if (append_prev) {
      gst_caps_set_simple (prev1, "framerate", GST_TYPE_FRACTION,
          config->rate_n, config->rate_d, NULL);
      gst_caps_set_simple (prev2, "framerate", GST_TYPE_FRACTION,
          config->rate_n, config->rate_d, NULL);
    }
  }

  if (append_prev)
    caps = gst_caps_merge (caps, gst_caps_merge (prev1, prev2));

  return caps;
}

/**
 * @brief Internal function to get caps for multi tensors from config.
 */
static GstCaps *
_get_tensors_caps (const GstTensorsConfig * config)
{
  GstCaps *caps, *prev1, *prev2;
  gboolean append_prev;

  g_return_val_if_fail (config != NULL, NULL);

  caps = gst_caps_from_string (GST_TENSORS_CAP_DEFAULT);

  /* caps for backward compatibility */
  prev1 = prev2 = NULL;
  append_prev = _append_prev_caps (config);
  if (append_prev) {
    prev1 = gst_caps_from_string (GST_TENSORS_CAP_DEFAULT);
    prev2 = gst_caps_from_string (GST_TENSORS_CAP_DEFAULT);
  }

  if (config->info.num_tensors > 0 &&
      config->info.num_tensors <= NNS_TENSOR_SIZE_LIMIT) {
    g_autofree gchar *type_str =
        gst_tensors_info_get_types_string (&config->info);
    g_autofree gchar *dim_str =
        gst_tensors_info_get_dimensions_string (&config->info);
    gboolean has_type = !_is_empty_info_string (type_str);
    gboolean has_dim = !_is_empty_info_string (dim_str);

    gst_caps_set_simple (caps, "num_tensors", G_TYPE_INT,
        config->info.num_tensors, NULL);
    if (has_dim) {
      gst_caps_set_simple (caps, "dimensions", G_TYPE_STRING, dim_str, NULL);
    }
    if (has_type) {
      gst_caps_set_simple (caps, "types", G_TYPE_STRING, type_str, NULL);
    }

    if (append_prev) {
      gst_caps_set_simple (prev1, "num_tensors", G_TYPE_INT,
          config->info.num_tensors, NULL);
      if (has_dim) {
        g_autofree gchar *dimstr =
            gst_tensors_info_get_rank_dimensions_string (&config->info,
            NNS_TENSOR_RANK_LIMIT_PREV, FALSE);

        gst_caps_set_simple (prev1, "dimensions", G_TYPE_STRING, dimstr, NULL);
      }
      if (has_type) {
        gst_caps_set_simple (prev1, "types", G_TYPE_STRING, type_str, NULL);
      }

      gst_caps_set_simple (prev2, "num_tensors", G_TYPE_INT,
          config->info.num_tensors, NULL);
      if (has_dim) {
        g_autofree gchar *dimstr =
            gst_tensors_info_get_rank_dimensions_string (&config->info,
            NNS_TENSOR_RANK_LIMIT_PREV, TRUE);

        gst_caps_set_simple (prev2, "dimensions", G_TYPE_STRING, dimstr, NULL);
      }
      if (has_type) {
        gst_caps_set_simple (prev2, "types", G_TYPE_STRING, type_str, NULL);
      }
    }
  }

  if (config->rate_n >= 0 && config->rate_d > 0) {
    gst_caps_set_simple (caps, "framerate", GST_TYPE_FRACTION,
        config->rate_n, config->rate_d, NULL);

    if (append_prev) {
      gst_caps_set_simple (prev1, "framerate", GST_TYPE_FRACTION,
          config->rate_n, config->rate_d, NULL);
      gst_caps_set_simple (prev2, "framerate", GST_TYPE_FRACTION,
          config->rate_n, config->rate_d, NULL);
    }
  }

  if (append_prev)
    caps = gst_caps_merge (caps, gst_caps_merge (prev1, prev2));

  return caps;
}

/**
 * @brief Internal function to get caps for flexible tensor from config.
 */
static GstCaps *
_get_flexible_caps (const GstTensorsConfig * config)
{
  GstCaps *caps;

  g_return_val_if_fail (config != NULL, NULL);

  caps = gst_caps_from_string (GST_TENSORS_FLEX_CAP_DEFAULT);

  if (config->rate_n >= 0 && config->rate_d > 0) {
    gst_caps_set_simple (caps, "framerate", GST_TYPE_FRACTION,
        config->rate_n, config->rate_d, NULL);
  }

  return caps;
}

/**
 * @brief Check given mimetype is tensor stream.
 * @param structure structure to be interpreted
 * @return TRUE if mimetype is tensor stream
 */
gboolean
gst_structure_is_tensor_stream (const GstStructure * structure)
{
  const gchar *name;

  name = gst_structure_get_name (structure);
  g_return_val_if_fail (name != NULL, FALSE);

  return (g_str_equal (name, NNS_MIMETYPE_TENSOR) ||
      g_str_equal (name, NNS_MIMETYPE_TENSORS));
}

/**
 * @brief Get media type from structure
 * @param structure structure to be interpreted
 * @return corresponding media type (returns _NNS_MEDIA_INVALID for unsupported type)
 */
media_type
gst_structure_get_media_type (const GstStructure * structure)
{
  const gchar *name;

  name = gst_structure_get_name (structure);

  g_return_val_if_fail (name != NULL, _NNS_MEDIA_INVALID);

  if (g_str_has_prefix (name, "video/")) {
    return _NNS_VIDEO;
  }

  if (g_str_has_prefix (name, "audio/")) {
    return _NNS_AUDIO;
  }

  if (g_str_has_prefix (name, "text/")) {
    return _NNS_TEXT;
  }

  if (g_str_equal (name, "application/octet-stream")) {
    return _NNS_OCTET;
  }

  if (gst_structure_is_tensor_stream (structure)) {
    return _NNS_TENSOR;
  }

  /* unknown or unsupported type */
  return _NNS_MEDIA_INVALID;
}

/**
 * @brief Parse caps from peer pad and set tensors config.
 * @param pad GstPad to get the capabilities
 * @param config tensors config structure to be filled
 * @param is_fixed flag to be updated when peer caps is fixed (not mandatory, do nothing when the param is null)
 * @return TRUE if successfully configured from peer
 */
gboolean
gst_tensors_config_from_peer (GstPad * pad, GstTensorsConfig * config,
    gboolean * is_fixed)
{
  GstCaps *peer_caps;
  GstStructure *structure;
  gboolean ret = FALSE;

  g_return_val_if_fail (GST_IS_PAD (pad), FALSE);
  g_return_val_if_fail (config != NULL, FALSE);

  gst_tensors_config_init (config);

  if ((peer_caps = gst_pad_peer_query_caps (pad, NULL))) {
    if (gst_caps_get_size (peer_caps) > 0) {
      structure = gst_caps_get_structure (peer_caps, 0);
      ret = gst_tensors_config_from_structure (config, structure);
    }

    if (ret && is_fixed)
      *is_fixed = gst_caps_is_fixed (peer_caps);

    gst_caps_unref (peer_caps);
  }

  return ret;
}

/**
 * @brief Check whether two structures have the same dimension
 */
static gboolean
_is_structure_dimension_same (GstStructure * st1, GstStructure * st2,
    const gchar * fieldname)
{
  const char *dim_str1;
  const char *dim_str2;

  g_return_val_if_fail (gst_structure_has_field (st1, fieldname), FALSE);
  g_return_val_if_fail (gst_structure_has_field (st2, fieldname), FALSE);

  dim_str1 = gst_structure_get_string (st1, fieldname);
  dim_str2 = gst_structure_get_string (st2, fieldname);

  return gst_tensor_dimension_string_is_equal (dim_str1, dim_str2);
}

/**
 * @brief Update caps dimensions for negotiation
 * @param caps caps to compare and update
 * @param filter caps to compare
 */
void
gst_tensor_caps_update_dimension (GstCaps * caps, GstCaps * filter)
{
  GstStructure *st_caps, *st_filter;
  guint i, j;

  g_return_if_fail (GST_IS_CAPS (caps));
  g_return_if_fail (GST_IS_CAPS (filter));

  for (i = 0; i < gst_caps_get_size (caps); i++) {
    st_caps = gst_caps_get_structure (caps, i);

    if (!gst_structure_is_tensor_stream (st_caps))
      continue;

    for (j = 0; j < gst_caps_get_size (filter); j++) {
      st_filter = gst_caps_get_structure (filter, j);

      if (!gst_structure_is_tensor_stream (st_filter))
        continue;

      /* other/tensor */
      if (gst_structure_has_field (st_caps, "dimension")
          && gst_structure_has_field (st_filter, "dimension")) {
        /* update dimensions for negotiation */
        if (_is_structure_dimension_same (st_caps, st_filter, "dimension")) {
          gst_structure_set (st_caps, "dimension", G_TYPE_STRING,
              gst_structure_get_string (st_filter, "dimension"), NULL);
        }
      }
      /* other/tensors */
      else if (gst_structure_has_field (st_caps, "dimensions")
          && gst_structure_has_field (st_filter, "dimensions")) {
        /* update dimensions for negotiation */
        if (_is_structure_dimension_same (st_caps, st_filter, "dimensions")) {
          gst_structure_set (st_caps, "dimensions", G_TYPE_STRING,
              gst_structure_get_string (st_filter, "dimensions"), NULL);
        }
      }
    }
  }
}

/**
 * @brief  Try intersecting @caps1 and @caps2 for tensor stream
 * @param caps1 a GstCaps to intersect
 * @param caps2 a GstCaps to intersect
 * @return TRUE if intersection would be not empty.
 */
gboolean
gst_tensor_caps_can_intersect (GstCaps * caps1, GstCaps * caps2)
{
  GstStructure *structure1;
  GstStructure *structure2;
  GstStructure *structure_copy1;
  GstStructure *structure_copy2;

  const gchar *name1;
  const gchar *name2;

  gboolean intersectable;

  if (gst_caps_can_intersect (caps1, caps2))
    return TRUE;

  structure1 = gst_caps_get_structure (caps1, 0);
  structure2 = gst_caps_get_structure (caps2, 0);

  if (!gst_structure_is_tensor_stream (structure1)
      || !gst_structure_is_tensor_stream (structure2))
    return FALSE;

  name1 = gst_structure_get_name (structure1);
  name2 = gst_structure_get_name (structure2);

  if (!g_str_equal (name1, name2))
    return FALSE;

  /* other/tensor */
  if (g_str_equal (name1, NNS_MIMETYPE_TENSOR)) {
    if (gst_structure_has_field (structure1, "dimension")
        && gst_structure_has_field (structure2, "dimension")) {
      if (!_is_structure_dimension_same (structure1, structure2, "dimension"))
        return FALSE;
    }
  }
  /* other/tensors */
  else if (gst_structure_has_field (structure1, "dimensions")
      && gst_structure_has_field (structure2, "dimensions")) {
    if (!_is_structure_dimension_same (structure1, structure2, "dimensions"))
      return FALSE;
  }

  structure_copy1 = gst_structure_copy (structure1);
  structure_copy2 = gst_structure_copy (structure2);

  gst_structure_remove_field (structure_copy1, "dimension");
  gst_structure_remove_field (structure_copy1, "dimensions");
  gst_structure_remove_field (structure_copy2, "dimension");
  gst_structure_remove_field (structure_copy2, "dimensions");

  intersectable =
      gst_structure_can_intersect (structure_copy1, structure_copy2);

  gst_structure_free (structure_copy1);
  gst_structure_free (structure_copy2);

  return intersectable;
}

/**
 * @brief Get pad caps from tensors config and caps of the peer connected to the pad.
 * @param pad GstPad to get possible caps
 * @param config tensors config structure
 * @return caps for given config. Caller is responsible for unreffing the returned caps.
 */
GstCaps *
gst_tensor_pad_caps_from_config (GstPad * pad, const GstTensorsConfig * config)
{
  GstCaps *caps = NULL;
  GstCaps *templ;
  gboolean is_flexible, peer_is_flexible, peer_has_tensor_caps;
  GstCaps *peer_caps;

  g_return_val_if_fail (GST_IS_PAD (pad), NULL);
  g_return_val_if_fail (config != NULL, NULL);

  templ = gst_pad_get_pad_template_caps (pad);

  /* check peer caps */
  peer_is_flexible = peer_has_tensor_caps = FALSE;

  peer_caps = gst_pad_peer_query_caps (pad, NULL);
  if (peer_caps && gst_caps_get_size (peer_caps) > 0) {
    GstCaps *tmp;
    GstStructure *st;
    GstTensorsConfig peer_config;

    tmp = gst_caps_from_string (GST_TENSOR_CAP_DEFAULT);
    peer_has_tensor_caps = gst_caps_can_intersect (tmp, peer_caps);
    gst_caps_unref (tmp);

    st = gst_caps_get_structure (peer_caps, 0);
    if (gst_tensors_config_from_structure (&peer_config, st))
      peer_is_flexible = gst_tensors_config_is_flexible (&peer_config);
    gst_tensors_config_free (&peer_config);
  }

  /* other/tensors (flexible) */
  is_flexible = gst_tensors_config_is_flexible (config);

  if (is_flexible || peer_is_flexible) {
    caps = _get_flexible_caps (config);
    goto intersectable;
  }

  /* other/tensor */
  if (config->info.num_tensors == 1 && peer_has_tensor_caps) {
    caps = _get_tensor_caps (config);
    if (peer_caps)
      gst_tensor_caps_update_dimension (caps, peer_caps);

    if (gst_caps_can_intersect (caps, templ))
      goto done;

    gst_caps_unref (caps);
  }

  /* other/tensors (static) */
  caps = _get_tensors_caps (config);
  if (peer_caps)
    gst_tensor_caps_update_dimension (caps, peer_caps);

intersectable:
  if (!gst_caps_can_intersect (caps, templ)) {
    g_clear_pointer (&caps, gst_caps_unref);
  }

done:
  g_clear_pointer (&templ, gst_caps_unref);
  g_clear_pointer (&peer_caps, gst_caps_unref);

  return caps ? gst_caps_truncate (caps) : NULL;
}

/**
 * @brief Get all possible caps from tensors config. Unlike gst_tensor_pad_caps_from_config(), this function does not check peer caps.
 * @param pad GstPad to get possible caps
 * @param config tensors config structure
 * @return caps for given config. Caller is responsible for unreffing the returned caps.
 */
GstCaps *
gst_tensor_pad_possible_caps_from_config (GstPad * pad,
    const GstTensorsConfig * config)
{
  GstCaps *caps, *tmp;
  GstCaps *templ;

  g_return_val_if_fail (GST_IS_PAD (pad), NULL);
  g_return_val_if_fail (config != NULL, NULL);

  caps = gst_caps_new_empty ();
  templ = gst_pad_get_pad_template_caps (pad);

  /* append caps for static tensor */
  if (gst_tensors_config_is_static (config)) {
    /* other/tensor */
    if ((tmp = _get_tensor_caps (config)) != NULL) {
      if (gst_caps_can_intersect (tmp, templ))
        gst_caps_append (caps, tmp);
      else
        gst_caps_unref (tmp);
    }

    /* other/tensors */
    if ((tmp = _get_tensors_caps (config)) != NULL) {
      if (gst_caps_can_intersect (tmp, templ))
        gst_caps_append (caps, tmp);
      else
        gst_caps_unref (tmp);
    }
  }

  /* caps for flexible tensor */
  if ((tmp = _get_flexible_caps (config)) != NULL) {
    if (gst_caps_can_intersect (tmp, templ))
      gst_caps_append (caps, tmp);
    else
      gst_caps_unref (tmp);
  }

  /* if no possible caps for given config, return null. */
  if (gst_caps_is_empty (caps)) {
    g_clear_pointer (&caps, gst_caps_unref);
  }

  g_clear_pointer (&templ, gst_caps_unref);
  return caps;
}

/**
 * @brief Get tensor format of current pad caps.
 * @param pad GstPad to check current caps.
 * @return The tensor_format of current pad caps.
 *
 * If pad does not have tensor caps return _NNS_TENSOR_FORMAT_END
 */
tensor_format
gst_tensor_pad_get_format (GstPad * pad)
{
  GstCaps *caps;
  tensor_format ret = _NNS_TENSOR_FORMAT_END;

  g_return_val_if_fail (GST_IS_PAD (pad), _NNS_TENSOR_FORMAT_END);

  caps = gst_pad_get_current_caps (pad);
  if (caps) {
    GstTensorsConfig config;

    if (gst_tensors_config_from_caps (&config, caps, TRUE)) {
      ret = config.info.format;
    }
    gst_caps_unref (caps);
    gst_tensors_config_free (&config);
  }

  return ret;
}

/**
 * @brief Get caps from tensors config (for other/tensors)
 * @param config tensors config info
 * @return caps for given config
 */
GstCaps *
gst_tensors_caps_from_config (const GstTensorsConfig * config)
{
  GstCaps *caps;

  g_return_val_if_fail (config != NULL, NULL);

  if (gst_tensors_config_is_flexible (config)) {
    caps = _get_flexible_caps (config);
  } else {
    caps = _get_tensors_caps (config);
  }

  return gst_caps_truncate (caps);
}

/**
 * @brief Get tensor caps from tensors config
 * @param config tensors config info
 * @return caps for given config
 */
GstCaps *
gst_tensor_caps_from_config (const GstTensorsConfig * config)
{
  GstCaps *caps;

  g_return_val_if_fail (config != NULL, NULL);

  caps = _get_tensor_caps (config);

  return gst_caps_truncate (caps);
}

/**
 * @brief Parse structure and set tensors config (for other/tensors)
 * @param config tensors config structure to be filled
 * @param structure structure to be interpreted
 * @return TRUE if no error
 * @note A static structure declaring a number of tensors outside 1 to
 * NNS_TENSOR_SIZE_LIMIT is rejected, and the config is left initialized so
 * that a caller ignoring the return value cannot index the info out of bounds.
 */
gboolean
gst_tensors_config_from_structure (GstTensorsConfig * config,
    const GstStructure * structure)
{
  const gchar *name;

  g_return_val_if_fail (config != NULL, FALSE);
  gst_tensors_config_init (config);

  g_return_val_if_fail (structure != NULL, FALSE);

  name = gst_structure_get_name (structure);

  if (g_str_equal (name, NNS_MIMETYPE_TENSOR)) {
    /* other/tensor is always static */
    config->info.num_tensors = 1;

    if (gst_structure_has_field (structure, "dimension")) {
      const gchar *dim_str = gst_structure_get_string (structure, "dimension");
      gst_tensor_parse_dimension (dim_str, config->info.info[0].dimension);
    }

    if (gst_structure_has_field (structure, "type")) {
      const gchar *type_str = gst_structure_get_string (structure, "type");
      config->info.info[0].type = gst_tensor_get_type (type_str);
    }
  } else if (g_str_equal (name, NNS_MIMETYPE_TENSORS)) {
    tensor_format format = _NNS_TENSOR_FORMAT_END;

    if (gst_structure_has_field (structure, "format")) {
      const gchar *format_str;

      format_str = gst_structure_get_string (structure, "format");
      format = gst_tensor_get_format (format_str);

      if (format == _NNS_TENSOR_FORMAT_END) {
        GST_INFO
            ("Invalid format %s, it should be one of %s. Suppose tensor format is unknown.",
            _STR_NULL (format_str), GST_TENSOR_FORMAT_ALL);
      }
    } else if (gst_structure_has_field (structure, "num_tensors")) {
        GST_WARNING
            ("Found 'num_tensors' field but format is not described. Suppose tensor format is static.");
        format = _NNS_TENSOR_FORMAT_STATIC;
    }

    config->info.format = format;

    if (config->info.format == _NNS_TENSOR_FORMAT_STATIC) {
      gint num_tensors = 0;

      if (gst_structure_get_int (structure, "num_tensors", &num_tensors)) {
        if (num_tensors < 1 || num_tensors > NNS_TENSOR_SIZE_LIMIT) {
          nns_logw ("Invalid num_tensors %d, it should be between 1 and %d.\n",
              num_tensors, NNS_TENSOR_SIZE_LIMIT);
          return FALSE;
        }

        config->info.num_tensors = (guint) num_tensors;
      }

      /* parse dimensions */
      if (gst_structure_has_field (structure, "dimensions")) {
        const gchar *dims_str;
        guint num_dims;

        dims_str = gst_structure_get_string (structure, "dimensions");
        num_dims =
            gst_tensors_info_parse_dimensions_string (&config->info, dims_str);

        if (config->info.num_tensors != num_dims) {
          nns_logw ("Invalid param, dimensions (%d) tensors (%d)\n",
              num_dims, config->info.num_tensors);
        }
      }

      /* parse types */
      if (gst_structure_has_field (structure, "types")) {
        const gchar *types_str;
        guint num_types;

        types_str = gst_structure_get_string (structure, "types");
        num_types =
            gst_tensors_info_parse_types_string (&config->info, types_str);

        if (config->info.num_tensors != num_types) {
          nns_logw ("Invalid param, types (%d) tensors (%d)\n",
              num_types, config->info.num_tensors);
        }
      }
    }
  } else {
    nns_logw ("Unsupported type = %s\n", name ? name : "Unknown");
    return FALSE;
  }

  if (gst_structure_has_field (structure, "framerate")) {
    gst_structure_get_fraction (structure, "framerate", &config->rate_n,
        &config->rate_d);
  }

  return TRUE;
}

/**
 * @brief Parse caps and set tensors config (for other/tensors)
 * @param[out] config tensors config structure to be filled
 * @param[in] caps incoming capability
 * @param[in] validate TRUE to validate configuration
 * @return TRUE/FALSE (if successfully configured, return TRUE)
 */
gboolean
gst_tensors_config_from_caps (GstTensorsConfig * config, const GstCaps * caps,
    const gboolean validate)
{
  GstStructure *structure;
  gboolean ret = FALSE;

  gst_tensors_config_init (config);

  if (validate && !gst_caps_is_fixed (caps)) {
    nns_logw ("GstCaps is not fixed.");
    return FALSE;
  }

  structure = gst_caps_get_structure (caps, 0);
  ret = gst_tensors_config_from_structure (config, structure);

  if (ret && validate) {
    ret = gst_tensors_config_validate (config);
  }

  if (!ret) {
    gst_tensors_config_free (config);
  }

  return ret;
}

/**
 * @brief Parse memory and fill the tensor meta.
 * @param[out] meta tensor meta structure to be filled
 * @param[in] mem pointer to GstMemory to be parsed
 * @return TRUE if successfully set the meta
 */
gboolean
gst_tensor_meta_info_parse_memory (GstTensorMetaInfo * meta, GstMemory * mem)
{
  GstMapInfo map;
  gsize hsize, msize;
  gboolean ret;

  g_return_val_if_fail (mem != NULL, FALSE);
  g_return_val_if_fail (meta != NULL, FALSE);

  gst_tensor_meta_info_init (meta);

  /* Check header size of tensor-meta. */
  hsize = gst_tensor_meta_info_get_header_size (meta);
  msize = gst_memory_get_sizes (mem, NULL, NULL);
  if (msize < hsize)
    return FALSE;

  if (!gst_memory_map (mem, &map, GST_MAP_READ)) {
    nns_loge ("Failed to get the meta, cannot map the memory.");
    return FALSE;
  }

  ret = gst_tensor_meta_info_parse_header (meta, map.data);

  gst_memory_unmap (mem, &map);
  return ret;
}

/**
 * @brief Append header to memory.
 * @param[in] meta tensor meta structure
 * @param[in] mem pointer to GstMemory
 * @return Newly allocated GstMemory (Caller should free returned memory using gst_memory_unref())
 * @note This does not take the ownership of @a mem; its content is copied into
 *       the returned memory. If the caller owns a reference of @a mem (e.g., the
 *       memory acquired by gst_tensor_buffer_get_nth_memory ()), the caller
 *       should unref @a mem as well as the returned memory.
 */
GstMemory *
gst_tensor_meta_info_append_header (GstTensorMetaInfo * meta, GstMemory * mem)
{
  GstMemory *new_mem = NULL;
  gsize msize, hsize;
  GstMapInfo old_map, new_map;

  g_return_val_if_fail (mem != NULL, NULL);
  g_return_val_if_fail (gst_tensor_meta_info_validate (meta), NULL);

  if (!gst_memory_map (mem, &old_map, GST_MAP_READ)) {
    nns_loge ("Failed to append header, cannot map the old memory.");
    return NULL;
  }

  /* memory size (header + old memory) */
  hsize = gst_tensor_meta_info_get_header_size (meta);
  msize = hsize + old_map.size;

  new_mem = gst_allocator_alloc (NULL, msize, NULL);
  if (!gst_memory_map (new_mem, &new_map, GST_MAP_WRITE)) {
    nns_loge ("Failed to append header, cannot map the new memory.");
    gst_memory_unmap (mem, &old_map);
    gst_memory_unref (new_mem);
    return NULL;
  }

  /* set header and copy old data */
  gst_tensor_meta_info_update_header (meta, new_map.data);
  memcpy (new_map.data + hsize, old_map.data, old_map.size);

  gst_memory_unmap (mem, &old_map);
  gst_memory_unmap (new_mem, &new_map);
  return new_mem;
}

/**
 * @brief Get the nth GstMemory from given @a buffer.
 * @param[in] buffer GstBuffer to be parsed.
 * @param[in] index Index of GstMemory to be returned.
 * @return GstMemory if found, otherwise NULL (Caller should free returned memory using gst_memory_unref()).
 */
GstMemory *
gst_tensor_buffer_get_nth_memory (GstBuffer * buffer, const guint index)
{
  guint i, num_tensors;
  gsize offset, size;
  GstMemory *extra_tensors_memory, *res_mem = NULL;
  GstMapInfo extra_tensors_map;
  GstTensorInfo info;
  guint64 reserved;

  if (!GST_IS_BUFFER (buffer)) {
    nns_loge ("Failed to parse GstBuffer (invalid input buffer).");
    return NULL;
  }

  num_tensors = gst_tensor_buffer_get_count (buffer);
  if (index >= num_tensors) {
    nns_loge ("Invalid index %u, the number of tensors in the buffer is %u.",
        index, num_tensors);
    return NULL;
  }

  /* If num_tensors is less than or equal to NNS_TENSOR_MEMORY_MAX, it's trivial. */
  if (num_tensors <= NNS_TENSOR_MEMORY_MAX || index < NNS_TENSOR_MEMORY_MAX - 1) {
    return gst_buffer_get_memory (buffer, index);
  }

  /* If num_tensors is greater than NNS_TENSOR_MEMORY_MAX, we need to parse extra info. */
  extra_tensors_memory =
      gst_buffer_peek_memory (buffer, NNS_TENSOR_MEMORY_MAX - 1);
  if (!extra_tensors_memory) {
    nns_loge ("Failed to get %d-th memory", NNS_TENSOR_MEMORY_MAX);
    return NULL;
  }

  if (!gst_memory_map (extra_tensors_memory, &extra_tensors_map, GST_MAP_READ)) {
    nns_loge ("Failed to map %d-th memory", NNS_TENSOR_MEMORY_MAX);
    return NULL;
  }

  /* check header (extra info) of the memory */
  if (!gst_memory_map_is_extra_tensor (&extra_tensors_map)) {
    nns_loge ("Invalid extra header");
    goto done;
  }

  /* parse the memory, the reserved data is followed by the extra tensors */
  memcpy (&reserved, extra_tensors_map.data +
      G_STRUCT_OFFSET (GstTensorExtraInfo, reserved), sizeof (reserved));
  offset = sizeof (GstTensorExtraInfo);
  if (reserved > extra_tensors_map.size - offset)
    goto invalid;
  size = reserved;

  /* every offset and size below is parsed from the buffer data, bound them */
  for (i = NNS_TENSOR_MEMORY_MAX - 1; i < index; ++i) {
    if (size > extra_tensors_map.size - offset)
      goto invalid;

    offset += size;
    memcpy (&info, extra_tensors_map.data +
        G_STRUCT_OFFSET (GstTensorExtraInfo, infos) +
        (i - (NNS_TENSOR_MEMORY_MAX - 1)) * sizeof (info), sizeof (info));
    size = gst_tensor_info_get_size (&info);
  }

  if (size > extra_tensors_map.size - offset)
    goto invalid;

  /* wrap it as GstMemory */
  res_mem = gst_memory_share (extra_tensors_memory, offset, size);
  goto done;

invalid:
  nns_loge ("Invalid extra header, the %u-th tensor is out of the memory.",
      index);

done:
  gst_memory_unmap (extra_tensors_memory, &extra_tensors_map);
  return res_mem;
}

/**
 * @brief Append @a memory to given @a buffer.
 * @param[in/out] buffer GstBuffer to be appended.
 * @param[in] memory GstMemory to append. This function takes ownership of this, even if it returns failure.
 * @param[in] info GstTensorInfo of given @a memory.
 * @return TRUE if successfully appended, otherwise FALSE.
 */
gboolean
gst_tensor_buffer_append_memory (GstBuffer * buffer, GstMemory * memory,
    const GstTensorInfo * info)
{
  guint num_mems, new_mem_index;
  GstMemory *new_memory = NULL, *last_memory = NULL;
  gsize offset, new_mem_size, last_mem_size, incoming_mem_size;
  GstMapInfo new_memory_map, last_memory_map, incoming_memory_map;
  guint32 num_extra_tensors = 0;
  GstTensorInfo extra_tensor_info;
  GstTensorMetaInfo meta;
  gboolean is_extra;
  gboolean appended = FALSE;

  if (!GST_IS_BUFFER (buffer)) {
    nns_loge ("Failed to append memory, given buffer is invalid.");
    goto failed;
  }

  if (!memory) {
    nns_loge ("Failed to append memory, given memory is NULL.");
    goto failed;
  }

  if (!gst_tensor_meta_info_parse_memory (&meta, memory)) {
    /* Suppose given memory is static tensor, described by the given info. */
    if (!gst_tensor_info_validate (info)) {
      nns_loge ("Failed to get tensor info (invalid input info).");
      goto failed;
    }
  }

  num_mems = gst_buffer_n_memory (buffer);

  /* trivial call to gst_buffer_append_memory */
  if (num_mems < NNS_TENSOR_MEMORY_MAX) {
    gst_buffer_append_memory (buffer, memory);
    return TRUE;
  }

  /* given buffer has NNS_TENSOR_MEMORY_MAX memory blocks */
  incoming_mem_size = gst_memory_get_sizes (memory, NULL, NULL);
  if (incoming_mem_size > G_MAXUINT32) {
    nns_loge ("Failed to append memory, the given memory (%" G_GSIZE_FORMAT
        " bytes) is too large to describe in the extra header.",
        incoming_mem_size);
    goto failed;
  }

  last_memory = gst_buffer_peek_memory (buffer, num_mems - 1);
  if (!last_memory) {
    nns_loge ("Failed to get last memory");
    goto failed;
  }

  if (!gst_memory_map (last_memory, &last_memory_map, GST_MAP_READ)) {
    nns_loge ("Failed to map last memory");
    last_memory = NULL;
    goto failed;
  }

  new_mem_size = last_mem_size = gst_memory_get_sizes (last_memory, NULL, NULL);

  /* if the memory does not have proper header, append it */
  is_extra = gst_memory_map_is_extra_tensor (&last_memory_map);
  if (is_extra) {
    num_extra_tensors = gst_tensor_extra_info_get_count (last_memory_map.data);

    if (num_extra_tensors >= NNS_TENSOR_SIZE_EXTRA_LIMIT) {
      nns_loge ("Failed to append memory, the buffer already has the maximum "
          "number of tensors (%d).", NNS_TENSOR_SIZE_LIMIT);
      goto failed;
    }
  } else {
    new_mem_size += sizeof (GstTensorExtraInfo);
  }

  new_mem_size += incoming_mem_size;

  new_memory = gst_allocator_alloc (NULL, new_mem_size, NULL);
  if (!new_memory) {
    nns_loge ("Failed to allocate memory for extra tensors.");
    goto failed;
  }

  if (!gst_memory_map (new_memory, &new_memory_map, GST_MAP_WRITE)) {
    nns_loge ("Failed to map extra memory");
    gst_memory_unref (new_memory);
    new_memory = NULL;
    goto failed;
  }

  if (!gst_memory_map (memory, &incoming_memory_map, GST_MAP_READ)) {
    nns_loge ("Failed to map incoming memory");
    goto failed;
  }

  /* if the last_memory does not have proper header, append it */
  if (!is_extra) {
    gst_tensor_extra_info_init (new_memory_map.data, last_mem_size);
    offset = sizeof (GstTensorExtraInfo);
  } else {
    offset = 0;
  }

  /* copy last_memory into new_memory */
  memcpy (new_memory_map.data + offset, last_memory_map.data,
      last_memory_map.size);

  /* copy incoming_memory into new_memory */
  new_mem_index = num_extra_tensors++;
  memcpy (new_memory_map.data +
      G_STRUCT_OFFSET (GstTensorExtraInfo, num_extra_tensors),
      &num_extra_tensors, sizeof (num_extra_tensors));

  /* Describe the bytes of the memory as they are copied into extra. */
  memset (&extra_tensor_info, 0, sizeof (extra_tensor_info));
  gst_tensor_info_init (&extra_tensor_info);
  extra_tensor_info.type = _NNS_UINT8;
  extra_tensor_info.dimension[0] = (uint32_t) incoming_mem_size;
  memcpy (new_memory_map.data + G_STRUCT_OFFSET (GstTensorExtraInfo, infos) +
      new_mem_index * sizeof (extra_tensor_info), &extra_tensor_info,
      sizeof (extra_tensor_info));

  memcpy (new_memory_map.data + offset + last_memory_map.size,
      incoming_memory_map.data, incoming_memory_map.size);

  gst_memory_unmap (memory, &incoming_memory_map);
  gst_memory_unmap (last_memory, &last_memory_map);
  last_memory = NULL;

  gst_buffer_replace_memory (buffer, num_mems - 1, new_memory);
  appended = TRUE;

failed:
  if (new_memory) {
    gst_memory_unmap (new_memory, &new_memory_map);
    if (!appended)
      gst_memory_unref (new_memory);
  }

  if (last_memory)
    gst_memory_unmap (last_memory, &last_memory_map);

  /* Release incoming memory even if failed to append it into buffer. */
  if (memory)
    gst_memory_unref (memory);

  return appended;
}

/**
 * @brief Get the number of tensors in the buffer.
 */
guint
gst_tensor_buffer_get_count (GstBuffer * buffer)
{
  guint num_mems;
  GstMemory *mem;
  GstMapInfo map;

  g_return_val_if_fail (buffer != NULL, 0);

  num_mems = gst_buffer_n_memory (buffer);
  if (num_mems < NNS_TENSOR_MEMORY_MAX) {
    return num_mems;
  }

  /* num_mems == NNS_TENSOR_MEMORY_MAX */
  mem = gst_buffer_peek_memory (buffer, num_mems - 1);
  if (!mem) {
    nns_loge ("Failed to get the last memory.");
    return 0;
  }

  if (!gst_memory_map (mem, &map, GST_MAP_READ)) {
    nns_loge ("Failed to map the last memory.");
    return 0;
  }

  if (gst_memory_map_is_extra_tensor (&map)) {
    num_mems =
        gst_tensor_extra_info_get_count (map.data) + NNS_TENSOR_MEMORY_MAX;
  } else {
    nns_logi ("The last memory does not have extra tensors header. "
        "Assuming the number of tensors is %d.", num_mems);
  }

  gst_memory_unmap (mem, &map);

  return num_mems;
}

/**
 * @brief Sets the value of a property based on the specified property value and GParamSpec.
 *
 * @param prop_value A pointer to the GValue where the property value will be set.
 * @param param_spec A pointer to the GParamSpec that describes the property.
 * @param property_value A string representing the value to be set for the property.
 *
 * @note This API is intended to be used by gst_tensor_parse_config_file ()
 */
static void
set_property_value (GValue * prop_value, const GParamSpec * param_spec,
    const gchar * property_value)
{
  GType value_type = G_PARAM_SPEC_VALUE_TYPE (param_spec);

  g_value_init (prop_value, value_type);

  if (value_type == G_TYPE_BOOLEAN) {
    gboolean value = g_ascii_strcasecmp (property_value, "true") == 0;
    g_value_set_boolean (prop_value, value);
  } else if (value_type == G_TYPE_INT) {
    gint value = atoi (property_value);
    g_value_set_int (prop_value, value);
  } else if (value_type == G_TYPE_UINT) {
    guint value = atoi (property_value);
    g_value_set_uint (prop_value, value);
  } else if (value_type == G_TYPE_FLOAT) {
    gfloat value = atof (property_value);
    g_value_set_float (prop_value, value);
  } else if (value_type == G_TYPE_DOUBLE) {
    gdouble value = atof (property_value);
    g_value_set_double (prop_value, value);
  } else {
    g_value_set_string (prop_value, property_value); /** default is string */
  }
}

/**
 * @brief Parses a configuration file and sets the corresponding properties on a GObject.
 *
 * This function reads the contents of the configuration file located at the given path
 * and sets the properties of the specified GObject based on the configuration data.
 *
 * @param config_path The path to the configuration file.
 * @param object      The GObject on which to set the properties.
 *
 * @note The responsibility of managing the memory of the GObject passed as a parameter
 *       lies outside this function.
 */
void
gst_tensor_parse_config_file (const gchar * config_path, const GObject * object)
{
  g_autofree gchar *config_data = NULL;
  g_auto (GStrv) lines = NULL;
  GStrv line = NULL;
  GError *error = NULL;
  GObjectClass *g_object_class = G_OBJECT_GET_CLASS (object);

  if (!g_file_get_contents (config_path, &config_data, NULL, &error)) {
    GST_DEBUG ("Failed to read config file: %s\n", error->message);
    g_error_free (error);
    return;
  }

  lines = g_strsplit (config_data, "\n", -1);

  /** Iterate over each line */
  for (line = lines; *line; ++line) {
    g_auto (GStrv) parts = g_strsplit (*line, "=", 2);

    if (g_strv_length (parts) == 2) {
      g_autofree gchar *property_name = g_strstrip (g_strdup (parts[0]));
      g_autofree gchar *property_value = g_strstrip (g_strdup (parts[1]));

      GParamSpec *pdata =
          g_object_class_find_property (g_object_class, property_name);

      if (pdata != NULL) {
        GValue prop_value = G_VALUE_INIT;
        set_property_value (&prop_value, pdata, property_value);
        g_object_set_property (G_OBJECT (object), pdata->name, &prop_value);
        g_value_unset (&prop_value);
      }
    }
  }
}
