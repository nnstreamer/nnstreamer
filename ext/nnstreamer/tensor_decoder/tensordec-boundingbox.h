/**
 * GStreamer / NNStreamer tensor_decoder subplugin, "bounding boxes"
 * Copyright (C) 2018 Samsung Electronics Co. Ltd.
 * Copyright (C) 2018 MyungJoo Ham <myungjoo.ham@samsung.com>
 * Copyright 2021 NXP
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
 * @file        tensordec-boundingbox.h
 * @date        15 Nov 2018
 * @brief       NNStreamer tensor-decoder subplugin, "bounding boxes",
 *              which converts tensors to video stream w/ boxes on
 *              transparent background.
 *              This code is NYI/WIP and not compilable.
 *
 * @see         https://github.com/nnstreamer/nnstreamer
 * @author      MyungJoo Ham <myungjoo.ham@samsung.com>
 * @bug         No known bugs except for NYI items
 *
 * option1: Decoder mode of bounding box.
 *          Available: yolov5
 *                     mobilenet-ssd (single shot multibox detector with priors.)
 *                     mobilenet-ssd-postprocess
 *                     ov-person-detection
 *                     tf-ssd (deprecated, recommend to use mobilenet-ssd-postprocess)
 *                     tflite-ssd (deprecated, recommend to use mobilenet-ssd)
 * option2: Location of label file
 *          Set option1 first: the labels are given to the box properties of its mode
 *          Optional for mp-palm-detection, which draws every box with the first label
 * option3: Any option1-dependent values
 *          !!This depends on option1 values!!
 *          for yolov5 and yolov8 mode:
 *            The option3 requires up to 3 numbers, which tell
 *              - whether the output values are scaled or not
 *                0: normalized to 0.0 ~ 1.0 of option5 (default), 1: in pixels of option5
 *              - the threshold of confidence (optional, default set to 0.25)
 *              - the threshold of IOU (optional, default set to 0.45)
 *            An example of option3 is "option3=0:0.65:0.6"
 *          for mobilenet-ssd mode:
 *            The option3 definition scheme is, in order, the following:
 *                - box priors location file (mandatory), with a prior for every detection
 *                - Detection threshold (optional, default set to 0.5)
 *                - Y box scale (optional, default set to 10.0)
 *                - X box scale (optional, default set to 10.0)
 *                - h box scale (optional, default set to 5.0)
 *                - w box scale (optional, default set to 5.0)
 *                - IOU box valid threshold (optional, default set to 0.5)
 *            The default parameters value could be set in the following ways:
 *            option3=box-priors.txt:0.5:10.0:10.0:5.0:5.0:0.5
 *            option3=box-priors.txt
 *            option3=box-priors.txt::::::
 *
 *            It's possible to set only few values, using the default values for
 *            those not specified through the command line.
 *            You could specify respectively the detection and IOU thresholds to 0.65
 *            and 0.6 with the option3 parameter as follow:
 *            option3=box-priors.txt:0.65:::::0.6
 *          for mobilenet-ssd-postprocess mode:
 *            The option3 is required to have 5 integer numbers, which tell
 *            the tensor-dec how to interpret the given tensor inputs.
 *            The first 4 numbers separated by colon, ':', designate which
 *            are location:class:score:number of the tensors.
 *            The last number separated by comma, ',' from the first 4 numbers
 *            designate the threshold in percent.
 *            In other words, "option3=%i:%i:%i:%i,%i".
 *          for mp-palm-detection mode:
 *            The option3 is required to have 5 float numbers, as following
 *                - box score threshold (mandatory)
 *                - number of layers for anchor generation (optional, default set to 4, at most 7)
 *                - minimum scale factor for anchor generation (optional, default set to 1.0)
 *                - maximum scale factor for anchor generation (optional, default set to 1.0)
 *                - X offset (optional, default set to 0.5)
 *                - Y offset (optional, default set to 0.5)
 *                - strides for each layer for anchor generation (optional, default set to 8:16:16:16)
 *            A layer beyond the fourth needs its stride given, and a stride has to be positive.
 *            The anchors generated have to be at least as many as the detections of the model.
 *            The default parameter value could be set in the following ways:
 *            option3=0.5
 *            option3=0.5:4:0.2:0.8
 *            option3=0.5:4:1.0:1.0:0.5:0.5:8:16:16:16
 *
 * option4: Video Output Dimension (WIDTH:HEIGHT)
 *          This is independent from option1
 * option5: Input Dimension (WIDTH:HEIGHT)
 *          Set option1 first: the size is given to the box properties of its mode
 *          Mandatory: the decoded boxes are scaled by this size
 * option6: Whether to track result bounding boxes or not
 *          0 (default, do not track)
 *          1 (track result bounding boxes, with naive centroid based algorithm)
 * option7: Whether to log the result bounding boxes or not
 *          0 (default, do not log)
 *          1 (log result bounding boxes)
 * option8: Box Style (NYI)
 *
 * MAJOR TODO: Support other colorspaces natively from _decode for performance gain
 * (e.g., BGRA, ARGB, ...)
 *
 */

#ifndef _TENSORDECBB_H__
#define _TENSORDECBB_H__
#include <gst/gst.h>
#include <math.h> /* expf */
#include <nnstreamer_log.h>
#include <nnstreamer_plugin_api_util.h>
#include <nnstreamer_util.h>
#include "tensordecutil.h"

#define MAX_POLY_CORNERS 8
#define PIXEL_VALUE (0xFF0000FF) /* RED 100% in RGBA */

/**
 * @brief Option of bounding box
 */
enum class BoundingBoxOption {
  MODE = 0,
  LABEL_PATH = 1,
  INTERNAL = 2,
  VIDEO_SIZE = 3,
  INPUT_MODEL_SIZE = 4,
  TRACK = 5,
  LOG = 6,
  UNKNOWN,
};

/**
 * @brief There can be different schemes for bounding boxes.
 */
typedef enum {
  MOBILENET_SSD_BOUNDING_BOX = 0,
  MOBILENET_SSD_PP_BOUNDING_BOX = 1,
  OV_PERSON_DETECTION_BOUNDING_BOX = 2,
  OV_FACE_DETECTION_BOUNDING_BOX = 3,

  /* the modes started with 'OLDNAME_' is for backward compatibility. */
  OLDNAME_MOBILENET_SSD_BOUNDING_BOX = 4,
  OLDNAME_MOBILENET_SSD_PP_BOUNDING_BOX = 5,

  YOLOV5_BOUNDING_BOX = 6,

  MP_PALM_DETECTION_BOUNDING_BOX = 7,

  YOLOV8_BOUNDING_BOX = 8,

  YOLOV8_ORIENTED_BOUNDING_BOX = 9,

  YOLOV10_BOUNDING_BOX = 10,

  BOUNDING_BOX_UNKNOWN,
} bounding_box_modes;

/**
 * @brief Structure for object centroid tracking.
 */
typedef struct {
  guint id;
  guint matched_box_idx;
  gint cx;
  gint cy;
  guint consecutive_disappeared_frames;
} centroid;

/**
 * @brief Structure for distances. {distance} : {centroids} x {boxes}
 */
typedef struct {
  guint centroid_idx;
  guint box_idx;
  guint64 distance;
} distanceArrayData;

/**
 * @brief anchor data
 */
typedef struct {
  float x_center;
  float y_center;
  float w;
  float h;
} anchor;

/**
 * @brief obb anchor data
 */
typedef struct {
  float x_center;
  float y_center;
  float w;
  float h;
  float angle;
} obb_anchor;

/**
 * @brief Point data structure
 */
typedef struct {
  float x;
  float y;
} Point;

/** @brief Represents a detect object */
typedef struct {
  int valid;
  int class_id;
  int x;
  int y;
  int width;
  int height;
  float angle;
  float prob;

  int tracking_id;
} detectedObject;

/**
 * @brief Calculate intersection over union for axis-aligned boxes.
 */
static inline gfloat
bbox_iou (const detectedObject *a, const detectedObject *b)
{
  if (a->width <= 0 || a->height <= 0 || b->width <= 0 || b->height <= 0)
    return 0.0f;

  /* Width and height are lengths, so the right and bottom edges are exclusive. */
  int x1 = MAX (a->x, b->x);
  int y1 = MAX (a->y, b->y);
  gint64 x2 = MIN ((gint64) a->x + a->width, (gint64) b->x + b->width);
  gint64 y2 = MIN ((gint64) a->y + a->height, (gint64) b->y + b->height);
  if (x2 <= x1 || y2 <= y1)
    return 0.0f;

  double inter = (double) (x2 - x1) * (y2 - y1);
  double areaA = (double) a->width * a->height;
  double areaB = (double) b->width * b->height;

  return (gfloat) (inter / (areaA + areaB - inter));
}

/**
 * @brief check the num_tensors is valid
 * @param[in] config The structure of tensors info to check.
 * @param[in] limit The limit of tensors number.
 * @return TRUE if tensors info is valid.
 */
int check_tensors (const GstTensorsConfig *config, const unsigned int limit);

/**
 * @brief Apply NMS to the given results (objects[DETECTION_MAX])
 * @param[in/out] results The results to be filtered with nms
 */
void nms (GArray *results, gfloat threshold, bounding_box_modes mode = BOUNDING_BOX_UNKNOWN);

/**
 * @brief	Interface for Bounding box's properties
 */
class BoxProperties
{
  public:
  virtual ~BoxProperties () = default;

  /* mandatory methods */
  /** @brief Parse the mode-specific option string into this instance */
  virtual int setOptionInternal (const char *param) = 0;
  /** @brief Check whether the given tensors config is decodable by this mode */
  virtual int checkCompatible (const GstTensorsConfig *config) = 0;
  /** @brief Decode the input tensors into a GArray of detectedObject */
  virtual GArray *decode (const GstTensorsConfig *config, const GstTensorMemory *input) = 0;

  /** @brief Set the width of the model input image in pixels */
  void setInputWidth (guint width)
  {
    i_width = width;
  }
  /** @brief Set the height of the model input image in pixels */
  void setInputHeight (guint height)
  {
    i_height = height;
  }
  /** @brief Set the number of labels the model classifies boxes into */
  void setTotalLabels (guint labels)
  {
    total_labels = labels;
  }

  /** @brief Get the width of the model input image in pixels */
  guint getInputWidth ()
  {
    return i_width;
  }
  /** @brief Get the height of the model input image in pixels */
  guint getInputHeight ()
  {
    return i_height;
  }

  protected:
  guint i_width = 0; /**< Input Video Width */
  guint i_height = 0; /**< Input Video Height */

  guint max_detection = 0;
  guint total_labels = 0;
};

/**
 * @brief Function that creates a new instance of the box properties of a mode
 */
typedef BoxProperties *(*BoxPropertiesCreator) (void);

/**
 * @brief	Class for Bounding box tensor decoder
 */
class BoundingBox
{
  public:
  BoundingBox ();
  /** @brief Free the label data, label path and tracking arrays */
  ~BoundingBox ();

  /** @brief Check the label relevant properties are valid */
  gboolean checkLabelProps ();
  /** @brief Select the box decoding mode from the option string */
  int setBoxDecodingMode (const char *param);
  /** @brief Set the label file path and load the labels from it */
  int setLabelPath (const char *param);
  /** @brief Set the output video width and height from the option string */
  int setVideoSize (const char *param);
  /** @brief Set the model input width and height from the option string */
  int setInputModelSize (const char *param);
  /** @brief Draw the decoded boxes and labels onto the output frame */
  void draw (GstMapInfo *out_info, GArray *results);
  /** @brief Log the decoded boxes at the info level */
  void logBoxes (GArray *results);
  /** @brief Match boxes to tracked centroids and assign tracking ids */
  void updateCentroids (GArray *boxes);

  /** @brief Set the decoder option given by its option number */
  int setOption (BoundingBoxOption opNum, const char *param);
  /** @brief Build the output video caps for the given tensors config */
  GstCaps *getOutCaps (const GstTensorsConfig *config);
  /** @brief Decode the input tensors and render the boxes into outbuf */
  GstFlowReturn decode (const GstTensorsConfig *config,
      const GstTensorMemory *input, GstBuffer *outbuf);

  /** @brief Create a new instance of the box properties registered under a mode name */
  static BoxProperties *createProperties (const gchar *properties_name);
  /** @brief Register the creator of box properties under a mode name */
  static gboolean addProperties (const gchar *properties_name, BoxPropertiesCreator creator);

  private:
  /** @brief Get the names of the registered box decoding modes, joined with ", " */
  static gchar *getModeNames ();

  bounding_box_modes mode;
  BoxProperties *bdata; /**< The box properties of the mode option1 selected */
  GHashTable *properties; /**< The box properties of every mode selected, kept until exit */

  /* From option2 */
  imglabel_t labeldata;
  char *label_path;

  /* From option4 */
  guint width; /**< Output Video Width */
  guint height; /**< Output Video Height */

  /* From option6 (track or not) */
  gint is_track;
  guint centroids_last_id; /**< The last_id of centroid valid id is 1, 2, ... (not 0). */
  guint max_centroids_num; /**< The maximum number of centroids */
  guint consecutive_disappear_threshold; /**< The threshold of consecutive disappeared frames */

  GArray *centroids; /**< Array for centroids */
  GArray *distanceArray; /**< Array for distances */

  /* From option7 (log or not) */
  gint do_log;

  gboolean flag_use_label;

  /* Table for the creators of box properties, by mode name */
  inline static GHashTable *properties_table;
};
#endif /* _TENSORDECBB_H__ */
