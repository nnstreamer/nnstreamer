/**
 * Copyright (C) 2018 Samsung Electronics Co., Ltd.
 *
 * @file	unittest_common.cc
 * @date	31 May 2018
 * @author	MyungJoo Ham <myungjoo.ham@samsung.com>
 * @brief	Unit test module for NNStreamer common library
 * @see		https://github.com/nnstreamer/nnstreamer
 * @bug		No known bugs except for NYI items.
 */

#include <gtest/gtest.h>
#include <dlfcn.h>
#include <glib.h>
#include <glib/gstdio.h>
#include <gst/app/gstappsrc.h>
#include <gst/check/gstharness.h>
#include <nnstreamer_conf.h>
#include <nnstreamer_plugin_api.h>
#include <tensor_common.h>
#include <tensor_data.h>
#include <unistd.h>
#include <unittest_util.h>

/**
 * @brief Internal util function to get the number of key in the string.
 */
static guint
count_key_string (const gchar *string, const gchar *key)
{
  const gchar *pos = string;
  guint count = 0;

  g_assert (string != NULL && key != NULL);

  while ((pos = g_strstr_len (pos, -1, key)) != NULL) {
    pos += strlen (key);
    count++;
  }

  return count;
}

/**
 * @brief Internal function to update tensors info.
 */
static void
fill_tensors_info_for_test (GstTensorsInfo *info1, GstTensorsInfo *info2)
{
  GstTensorInfo *_info1, *_info2;

  g_assert (info1 != NULL && info2 != NULL);

  gst_tensors_info_init (info1);
  gst_tensors_info_init (info2);

  info1->num_tensors = info2->num_tensors = 2;

  _info1 = gst_tensors_info_get_nth_info (info1, 0);
  _info2 = gst_tensors_info_get_nth_info (info2, 0);

  _info1->type = _info2->type = _NNS_INT64;
  _info1->dimension[0] = _info2->dimension[0] = 2;
  _info1->dimension[1] = _info2->dimension[1] = 3;
  _info1->dimension[2] = _info2->dimension[2] = 1;
  _info1->dimension[3] = _info2->dimension[3] = 1;
  _info1->dimension[4] = _info2->dimension[4] = 2;
  _info1->dimension[5] = _info2->dimension[5] = 3;
  _info1->dimension[6] = _info2->dimension[6] = 1;
  _info1->dimension[7] = _info2->dimension[7] = 1;

  _info1 = gst_tensors_info_get_nth_info (info1, 1);
  _info2 = gst_tensors_info_get_nth_info (info2, 1);

  _info1->type = _info2->type = _NNS_FLOAT64;
  _info1->dimension[0] = _info2->dimension[0] = 5;
  _info1->dimension[1] = _info2->dimension[1] = 5;
  _info1->dimension[2] = _info2->dimension[2] = 1;
  _info1->dimension[3] = _info2->dimension[3] = 1;
  _info1->dimension[4] = _info2->dimension[4] = 5;
  _info1->dimension[5] = _info2->dimension[5] = 5;
  _info1->dimension[6] = _info2->dimension[6] = 1;
  _info1->dimension[7] = _info2->dimension[7] = 1;
}

/**
 * @brief Internal function to update tensors info.
 */
static void
fill_tensors_config_for_test (GstTensorsConfig *conf1, GstTensorsConfig *conf2)
{
  g_assert (conf1 != NULL && conf2 != NULL);

  gst_tensors_config_init (conf1);
  gst_tensors_config_init (conf2);

  conf1->rate_n = conf2->rate_n = 1;
  conf1->rate_d = conf2->rate_d = 2;

  fill_tensors_info_for_test (&conf1->info, &conf2->info);
}

/**
 * @brief Test argmax_float with all-negative values (e.g. raw logits)
 */
TEST (commonUtil, argmaxFloatAllNegative)
{
  const gfloat values[] = { -3.0f, -1.5f, -0.25f, -2.0f };

  EXPECT_EQ (argmax_float (values, 4), 2U);
  EXPECT_EQ (argmax_float (values, 2), 1U);
  EXPECT_EQ (argmax_float (values, 0), 0U);
}

/**
 * @brief Test for int32 type string.
 */
TEST (commonGetTensorType, failure_n)
{
  EXPECT_EQ (gst_tensor_get_type (""), _NNS_END);
  EXPECT_EQ (gst_tensor_get_type (NULL), _NNS_END);
}

/**
 * @brief Test for int32 type string.
 */
TEST (commonGetTensorType, int32)
{
  EXPECT_EQ (gst_tensor_get_type ("int32"), _NNS_INT32);
  EXPECT_EQ (gst_tensor_get_type ("INT32"), _NNS_INT32);
  EXPECT_EQ (gst_tensor_get_type ("iNt32"), _NNS_INT32);
  EXPECT_EQ (gst_tensor_get_type ("InT32"), _NNS_INT32);
}

/**
 * @brief Test for int32 type string.
 */
TEST (commonGetTensorType, int32_n)
{
  EXPECT_EQ (gst_tensor_get_type ("InT322"), _NNS_END);
  EXPECT_EQ (gst_tensor_get_type ("int3"), _NNS_END);
}

/**
 * @brief Test for int16 type string.
 */
TEST (commonGetTensorType, int16)
{
  EXPECT_EQ (gst_tensor_get_type ("int16"), _NNS_INT16);
  EXPECT_EQ (gst_tensor_get_type ("INT16"), _NNS_INT16);
  EXPECT_EQ (gst_tensor_get_type ("iNt16"), _NNS_INT16);
  EXPECT_EQ (gst_tensor_get_type ("InT16"), _NNS_INT16);
}

/**
 * @brief Test for int16 type string.
 */
TEST (commonGetTensorType, int16_n)
{
  EXPECT_EQ (gst_tensor_get_type ("InT162"), _NNS_END);
  EXPECT_EQ (gst_tensor_get_type ("int1"), _NNS_END);
}

/**
 * @brief Test for int8 type string.
 */
TEST (commonGetTensorType, int8)
{
  EXPECT_EQ (gst_tensor_get_type ("int8"), _NNS_INT8);
  EXPECT_EQ (gst_tensor_get_type ("INT8"), _NNS_INT8);
  EXPECT_EQ (gst_tensor_get_type ("iNt8"), _NNS_INT8);
  EXPECT_EQ (gst_tensor_get_type ("InT8"), _NNS_INT8);
}

/**
 * @brief Test for int8 type string.
 */
TEST (commonGetTensorType, int8_n)
{
  EXPECT_EQ (gst_tensor_get_type ("InT82"), _NNS_END);
  EXPECT_EQ (gst_tensor_get_type ("int3"), _NNS_END);
}

/**
 * @brief Test for uint32 type string.
 */
TEST (commonGetTensorType, uint32)
{
  EXPECT_EQ (gst_tensor_get_type ("uint32"), _NNS_UINT32);
  EXPECT_EQ (gst_tensor_get_type ("UINT32"), _NNS_UINT32);
  EXPECT_EQ (gst_tensor_get_type ("uiNt32"), _NNS_UINT32);
  EXPECT_EQ (gst_tensor_get_type ("UInT32"), _NNS_UINT32);
}

/**
 * @brief Test for uint32 type string.
 */
TEST (commonGetTensorType, uint32_n)
{
  EXPECT_EQ (gst_tensor_get_type ("UInT322"), _NNS_END);
  EXPECT_EQ (gst_tensor_get_type ("uint3"), _NNS_END);
}

/**
 * @brief Test for uint16 type string.
 */
TEST (commonGetTensorType, uint16)
{
  EXPECT_EQ (gst_tensor_get_type ("uint16"), _NNS_UINT16);
  EXPECT_EQ (gst_tensor_get_type ("UINT16"), _NNS_UINT16);
  EXPECT_EQ (gst_tensor_get_type ("uiNt16"), _NNS_UINT16);
  EXPECT_EQ (gst_tensor_get_type ("UInT16"), _NNS_UINT16);
}

/**
 * @brief Test for uint16 type string.
 */
TEST (commonGetTensorType, uint16_n)
{
  EXPECT_EQ (gst_tensor_get_type ("UInT162"), _NNS_END);
  EXPECT_EQ (gst_tensor_get_type ("uint1"), _NNS_END);
}

/**
 * @brief Test for uint8 type string.
 */
TEST (commonGetTensorType, uint8)
{
  EXPECT_EQ (gst_tensor_get_type ("uint8"), _NNS_UINT8);
  EXPECT_EQ (gst_tensor_get_type ("UINT8"), _NNS_UINT8);
  EXPECT_EQ (gst_tensor_get_type ("uiNt8"), _NNS_UINT8);
  EXPECT_EQ (gst_tensor_get_type ("UInT8"), _NNS_UINT8);
}

/**
 * @brief Test for uint8 type string.
 */
TEST (commonGetTensorType, uint8_n)
{
  EXPECT_EQ (gst_tensor_get_type ("UInT82"), _NNS_END);
  EXPECT_EQ (gst_tensor_get_type ("uint3"), _NNS_END);
}

/**
 * @brief Test for float32 type string.
 */
TEST (commonGetTensorType, float32)
{
  EXPECT_EQ (gst_tensor_get_type ("float32"), _NNS_FLOAT32);
  EXPECT_EQ (gst_tensor_get_type ("FLOAT32"), _NNS_FLOAT32);
  EXPECT_EQ (gst_tensor_get_type ("float32"), _NNS_FLOAT32);
  EXPECT_EQ (gst_tensor_get_type ("FloaT32"), _NNS_FLOAT32);
}

/**
 * @brief Test for float32 type string.
 */
TEST (commonGetTensorType, float32_n)
{
  EXPECT_EQ (gst_tensor_get_type ("FloaT322"), _NNS_END);
  EXPECT_EQ (gst_tensor_get_type ("float3"), _NNS_END);
}

/**
 * @brief Test for float64 type string.
 */
TEST (commonGetTensorType, float64)
{
  EXPECT_EQ (gst_tensor_get_type ("float64"), _NNS_FLOAT64);
  EXPECT_EQ (gst_tensor_get_type ("FLOAT64"), _NNS_FLOAT64);
  EXPECT_EQ (gst_tensor_get_type ("float64"), _NNS_FLOAT64);
  EXPECT_EQ (gst_tensor_get_type ("FloaT64"), _NNS_FLOAT64);
}

/**
 * @brief Test for float64 type string.
 */
TEST (commonGetTensorType, float64_n)
{
  EXPECT_EQ (gst_tensor_get_type ("FloaT642"), _NNS_END);
  EXPECT_EQ (gst_tensor_get_type ("float6"), _NNS_END);
}

/**
 * @brief Test for int64 type string.
 */
TEST (commonGetTensorType, int64)
{
  EXPECT_EQ (gst_tensor_get_type ("int64"), _NNS_INT64);
  EXPECT_EQ (gst_tensor_get_type ("INT64"), _NNS_INT64);
  EXPECT_EQ (gst_tensor_get_type ("iNt64"), _NNS_INT64);
  EXPECT_EQ (gst_tensor_get_type ("InT64"), _NNS_INT64);
}

/**
 * @brief Test for int64 type string.
 */
TEST (commonGetTensorType, int64_n)
{
  EXPECT_EQ (gst_tensor_get_type ("InT642"), _NNS_END);
  EXPECT_EQ (gst_tensor_get_type ("int6"), _NNS_END);
}

/**
 * @brief Test for uint64 type string.
 */
TEST (commonGetTensorType, uint64)
{
  EXPECT_EQ (gst_tensor_get_type ("uint64"), _NNS_UINT64);
  EXPECT_EQ (gst_tensor_get_type ("UINT64"), _NNS_UINT64);
  EXPECT_EQ (gst_tensor_get_type ("uiNt64"), _NNS_UINT64);
  EXPECT_EQ (gst_tensor_get_type ("UInT64"), _NNS_UINT64);
}

/**
 * @brief Test for uint64 type string.
 */
TEST (commonGetTensorType, uint64_n)
{
  EXPECT_EQ (gst_tensor_get_type ("UInT642"), _NNS_END);
  EXPECT_EQ (gst_tensor_get_type ("uint6"), _NNS_END);
}

/**
 * @brief Test for tensor format (invalid param).
 */
TEST (commonGetTensorFormat, invalidParam01_n)
{
  EXPECT_EQ (gst_tensor_get_format (""), _NNS_TENSOR_FORMAT_END);
  EXPECT_EQ (gst_tensor_get_format (NULL), _NNS_TENSOR_FORMAT_END);
  EXPECT_EQ (gst_tensor_get_format ("invalid-fmt"), _NNS_TENSOR_FORMAT_END);
}

/**
 * @brief Test for tensor format string (invalid param).
 */
TEST (commonGetTensorFormat, invalidParam02_n)
{
  EXPECT_STREQ (gst_tensor_get_format_string (_NNS_TENSOR_FORMAT_END), NULL);
  EXPECT_STREQ (gst_tensor_get_format_string ((tensor_format) -1), NULL);
}

/**
 * @brief Test to find index of the key.
 */
TEST (commonFindKeyStrv, keyIndex)
{
  const gchar *teststrv[] = { "abcde", "ABCDEF", "1234", "abcabc", "tester", NULL };

  EXPECT_EQ (find_key_strv (teststrv, "abcde"), 0);
  EXPECT_EQ (find_key_strv (teststrv, "ABCDE"), 0);
  EXPECT_EQ (find_key_strv (teststrv, "ABCDEF"), 1);
  EXPECT_EQ (find_key_strv (teststrv, "1234"), 2);
  EXPECT_EQ (find_key_strv (teststrv, "tester"), 4);
  EXPECT_EQ (find_key_strv (teststrv, "abcabcd"), -1);
}

/**
 * @brief Test for tensor dimension.
 */
TEST (commonGetTensorDimension, case1)
{
  tensor_dim dim;
  gchar *dim_str;
  guint rank;

  rank = gst_tensor_parse_dimension ("345:123:433:177", dim);
  EXPECT_EQ (rank, 4U);
  EXPECT_EQ (dim[0], 345U);
  EXPECT_EQ (dim[1], 123U);
  EXPECT_EQ (dim[2], 433U);
  EXPECT_EQ (dim[3], 177U);

  dim_str = gst_tensor_get_dimension_string (dim);
  EXPECT_TRUE (gst_tensor_dimension_string_is_equal (dim_str, "345:123:433:177"));
  g_free (dim_str);
}

/**
 * @brief Test for tensor dimension.
 */
TEST (commonGetTensorDimension, case2)
{
  tensor_dim dim;
  gchar *dim_str;
  guint rank;

  rank = gst_tensor_parse_dimension ("345:123:433", dim);
  EXPECT_EQ (rank, 3U);
  EXPECT_EQ (dim[0], 345U);
  EXPECT_EQ (dim[1], 123U);
  EXPECT_EQ (dim[2], 433U);

  dim_str = gst_tensor_get_dimension_string (dim);
  EXPECT_TRUE (gst_tensor_dimension_string_is_equal (dim_str, "345:123:433:1"));
  g_free (dim_str);
}

/**
 * @brief Test for tensor dimension.
 */
TEST (commonGetTensorDimension, case3)
{
  tensor_dim dim;
  gchar *dim_str;
  guint rank;

  rank = gst_tensor_parse_dimension ("345:123", dim);
  EXPECT_EQ (rank, 2U);
  EXPECT_EQ (dim[0], 345U);
  EXPECT_EQ (dim[1], 123U);

  dim_str = gst_tensor_get_dimension_string (dim);
  EXPECT_TRUE (gst_tensor_dimension_string_is_equal (dim_str, "345:123:1:1"));
  g_free (dim_str);
}

/**
 * @brief Test for tensor dimension.
 */
TEST (commonGetTensorDimension, case4)
{
  tensor_dim dim;
  gchar *dim_str;
  guint rank;

  rank = gst_tensor_parse_dimension ("345", dim);
  EXPECT_EQ (rank, 1U);
  EXPECT_EQ (dim[0], 345U);

  dim_str = gst_tensor_get_dimension_string (dim);
  EXPECT_TRUE (gst_tensor_dimension_string_is_equal (dim_str, "345:1:1:1"));
  g_free (dim_str);
}

/**
 * @brief Test for tensor dimension.
 */
TEST (commonGetTensorDimension, case5)
{
  tensor_dim dim;
  gchar *dim_str;
  guint rank;

  rank = gst_tensor_parse_dimension ("345:123:433:177:851", dim);
  EXPECT_EQ (rank, 5U);
  EXPECT_EQ (dim[0], 345U);
  EXPECT_EQ (dim[1], 123U);
  EXPECT_EQ (dim[2], 433U);
  EXPECT_EQ (dim[3], 177U);
  EXPECT_EQ (dim[4], 851U);

  dim_str = gst_tensor_get_dimension_string (dim);
  EXPECT_TRUE (gst_tensor_dimension_string_is_equal (dim_str, "345:123:433:177:851"));
  g_free (dim_str);
}

/**
 * @brief Test for tensor dimension.
 */
TEST (commonGetTensorDimension, case6)
{
  tensor_dim dim;
  gchar *dim_str;
  guint rank;

  rank = gst_tensor_parse_dimension ("345:123:433:177:851:369", dim);
  EXPECT_EQ (rank, 6U);
  EXPECT_EQ (dim[0], 345U);
  EXPECT_EQ (dim[1], 123U);
  EXPECT_EQ (dim[2], 433U);
  EXPECT_EQ (dim[3], 177U);
  EXPECT_EQ (dim[4], 851U);
  EXPECT_EQ (dim[5], 369U);

  dim_str = gst_tensor_get_dimension_string (dim);
  EXPECT_TRUE (gst_tensor_dimension_string_is_equal (dim_str, "345:123:433:177:851:369"));
  g_free (dim_str);
}

/**
 * @brief Test for tensor dimension.
 */
TEST (commonGetTensorDimension, case7)
{
  tensor_dim dim;
  gchar *dim_str;
  guint rank;

  rank = gst_tensor_parse_dimension ("345:123:433:177:851:369:456", dim);
  EXPECT_EQ (rank, 7U);
  EXPECT_EQ (dim[0], 345U);
  EXPECT_EQ (dim[1], 123U);
  EXPECT_EQ (dim[2], 433U);
  EXPECT_EQ (dim[3], 177U);
  EXPECT_EQ (dim[4], 851U);
  EXPECT_EQ (dim[5], 369U);
  EXPECT_EQ (dim[6], 456U);

  dim_str = gst_tensor_get_dimension_string (dim);
  EXPECT_TRUE (gst_tensor_dimension_string_is_equal (dim_str, "345:123:433:177:851:369:456"));
  g_free (dim_str);
}

/**
 * @brief Test for tensor dimension.
 */
TEST (commonGetTensorDimension, case8)
{
  tensor_dim dim;
  gchar *dim_str;
  guint rank;

  rank = gst_tensor_parse_dimension ("345:123:433:177:851:369:456:91", dim);
  EXPECT_EQ (rank, 8U);
  EXPECT_EQ (dim[0], 345U);
  EXPECT_EQ (dim[1], 123U);
  EXPECT_EQ (dim[2], 433U);
  EXPECT_EQ (dim[3], 177U);
  EXPECT_EQ (dim[4], 851U);
  EXPECT_EQ (dim[5], 369U);
  EXPECT_EQ (dim[6], 456U);
  EXPECT_EQ (dim[7], 91U);

  dim_str = gst_tensor_get_dimension_string (dim);
  EXPECT_TRUE (gst_tensor_dimension_string_is_equal (dim_str, "345:123:433:177:851:369:456:91"));
  g_free (dim_str);
}

/**
 * @brief Test to copy tensor info.
 */
TEST (commonTensorInfo, copyTensor)
{
  GstTensorInfo src, dest;
  gchar *test_name = g_strdup ("test-tensor");

  gst_tensor_info_init (&src);
  gst_tensor_info_init (&dest);

  src = { test_name, _NNS_FLOAT32, { 1, 2, 3, 4 } };
  gst_tensor_info_copy (&dest, &src);

  EXPECT_TRUE (dest.name != src.name);
  EXPECT_STREQ (dest.name, test_name);
  EXPECT_EQ (dest.type, src.type);
  EXPECT_EQ (dest.dimension[0], src.dimension[0]);
  EXPECT_EQ (dest.dimension[1], src.dimension[1]);
  EXPECT_EQ (dest.dimension[2], src.dimension[2]);
  EXPECT_EQ (dest.dimension[3], src.dimension[3]);
  gst_tensor_info_free (&dest);

  src = { NULL, _NNS_INT32, { 5, 6, 7, 8 } };
  gst_tensor_info_copy (&dest, &src);

  EXPECT_TRUE (dest.name == NULL);
  EXPECT_EQ (dest.type, src.type);
  EXPECT_EQ (dest.dimension[0], src.dimension[0]);
  EXPECT_EQ (dest.dimension[1], src.dimension[1]);
  EXPECT_EQ (dest.dimension[2], src.dimension[2]);
  EXPECT_EQ (dest.dimension[3], src.dimension[3]);

  gst_tensor_info_free (&dest);
  g_free (test_name);
}

/**
 * @brief Test to copy tensor info.
 */
TEST (commonTensorInfo, copyTensors)
{
  GstTensorsInfo src, dest;
  const gchar test_name[] = "test-tensors";
  guint i;

  gst_tensors_info_init (&src);
  gst_tensors_info_init (&dest);

  src.num_tensors = 2;
  src.info[0] = { g_strdup (test_name), _NNS_INT32, { 1, 2, 3, 4 } };
  src.info[1] = { g_strdup (test_name), _NNS_FLOAT32, { 5, 6, 7, 8 } };
  gst_tensors_info_copy (&dest, &src);

  EXPECT_EQ (dest.num_tensors, src.num_tensors);

  for (i = 0; i < src.num_tensors; i++) {
    EXPECT_TRUE (dest.info[i].name != src.info[i].name);
    EXPECT_STREQ (dest.info[i].name, test_name);
    EXPECT_EQ (dest.info[i].type, src.info[i].type);
    EXPECT_EQ (dest.info[i].dimension[0], src.info[i].dimension[0]);
    EXPECT_EQ (dest.info[i].dimension[1], src.info[i].dimension[1]);
    EXPECT_EQ (dest.info[i].dimension[2], src.info[i].dimension[2]);
    EXPECT_EQ (dest.info[i].dimension[3], src.info[i].dimension[3]);
  }

  gst_tensors_info_free (&src);
  gst_tensors_info_free (&dest);
}

/**
 * @brief Test for data size.
 */
TEST (commonTensorInfo, size01_p)
{
  GstTensorsInfo info1, info2;
  GstTensorInfo *_info;
  gsize size1, size2;
  guint i;

  fill_tensors_info_for_test (&info1, &info2);

  _info = gst_tensors_info_get_nth_info (&info1, 0);
  size1 = gst_tensor_info_get_size (_info);
  size2 = gst_tensors_info_get_size (&info1, 0);

  EXPECT_TRUE (size1 == size2);

  size1 = 0;
  for (i = 0; i < info2.num_tensors; i++) {
    _info = gst_tensors_info_get_nth_info (&info2, i);
    size1 += gst_tensor_info_get_size (_info);
  }

  size2 = gst_tensors_info_get_size (&info2, -1);

  EXPECT_TRUE (size1 == size2);

  gst_tensors_info_free (&info1);
  gst_tensors_info_free (&info2);
}

/**
 * @brief Test for data size.
 */
TEST (commonTensorInfo, size02_n)
{
  GstTensorsInfo info1, info2;
  gsize size1;
  gint index;

  fill_tensors_info_for_test (&info1, &info2);

  /* get size with null param */
  index = (gint) info1.num_tensors - 1;
  size1 = gst_tensors_info_get_size (NULL, index);

  EXPECT_TRUE (size1 == 0);

  gst_tensors_info_free (&info1);
  gst_tensors_info_free (&info2);
}

/**
 * @brief Test for data size.
 */
TEST (commonTensorInfo, size03_n)
{
  GstTensorsInfo info1, info2;
  gsize size1;
  gint index;

  fill_tensors_info_for_test (&info1, &info2);

  /* get size with invalid index */
  index = (gint) info1.num_tensors;
  size1 = gst_tensors_info_get_size (&info1, index);

  EXPECT_TRUE (size1 == 0);

  gst_tensors_info_free (&info1);
  gst_tensors_info_free (&info2);
}

/**
 * @brief Test for the element count and data size of a valid dimension.
 */
TEST (commonTensorInfo, elementCountAndSize)
{
  GstTensorInfo info;
  tensor_dim dim = { 0 };
  guint i;

  dim[0] = 3U;
  dim[1] = 224U;
  dim[2] = 224U;
  dim[3] = 1U;
  EXPECT_EQ (gst_tensor_get_element_count (dim), 150528UL);
  EXPECT_TRUE (gst_tensor_dimension_is_valid (dim));

  for (i = 0; i < NNS_TENSOR_RANK_LIMIT; i++)
    dim[i] = 2U;
  EXPECT_EQ (gst_tensor_get_element_count (dim), 65536UL);
  EXPECT_TRUE (gst_tensor_dimension_is_valid (dim));

  gst_tensor_info_init (&info);
  info.type = _NNS_FLOAT32;
  info.dimension[0] = 3U;
  info.dimension[1] = 224U;
  info.dimension[2] = 224U;
  info.dimension[3] = 1U;
  EXPECT_EQ (gst_tensor_info_get_size (&info), (gsize) 602112);
  EXPECT_TRUE (gst_tensor_info_validate (&info));
  gst_tensor_info_free (&info);
}

/**
 * @brief Test for the largest element count and data size that fit.
 */
TEST (commonTensorInfo, elementCountAndSizeLimit)
{
  GstTensorInfo info;

  if (sizeof (gulong) < 8 || sizeof (gsize) < 8)
    GTEST_SKIP () << "needs a 64-bit gulong and gsize";

  /* 2^31 * 2^31 * 2 = 2^63 elements */
  gst_tensor_info_init (&info);
  info.type = _NNS_UINT8;
  info.dimension[0] = 0x80000000U;
  info.dimension[1] = 0x80000000U;
  info.dimension[2] = 2U;
  EXPECT_EQ ((guint64) gst_tensor_get_element_count (info.dimension),
      G_GUINT64_CONSTANT (1) << 63);
  EXPECT_EQ ((guint64) gst_tensor_info_get_size (&info), G_GUINT64_CONSTANT (1) << 63);
  EXPECT_TRUE (gst_tensor_info_validate (&info));
  gst_tensor_info_free (&info);
}

/**
 * @brief Test for a dimension whose element count overflows.
 * @details 3:64:64:65536:65536:65536:65536 has 3 * 2^76 elements, 0 modulo 2^64.
 */
TEST (commonTensorInfo, elementCountOverflow_n)
{
  tensor_dim dim = { 0 };

  dim[0] = 3U;
  dim[1] = 64U;
  dim[2] = 64U;
  dim[3] = dim[4] = dim[5] = dim[6] = 65536U;
  EXPECT_EQ (gst_tensor_get_element_count (dim), 0UL);

  /* 2^64 + 2^48 elements, a non-zero value modulo 2^64 */
  memset (dim, 0, sizeof (dim));
  dim[0] = 65537U;
  dim[1] = 65536U;
  dim[2] = 65536U;
  dim[3] = 65536U;
  EXPECT_EQ (gst_tensor_get_element_count (dim), 0UL);
}

/**
 * @brief Test for a tensor info whose element count overflows.
 * @details The dimension itself is well-formed; only the tensor size is refused.
 */
TEST (commonTensorInfo, validateCountOverflow_n)
{
  GstTensorInfo info;

  gst_tensor_info_init (&info);
  info.type = _NNS_UINT8;
  info.dimension[0] = 3U;
  info.dimension[1] = 64U;
  info.dimension[2] = 64U;
  info.dimension[3] = info.dimension[4] = 65536U;
  info.dimension[5] = info.dimension[6] = 65536U;
  EXPECT_TRUE (gst_tensor_dimension_is_valid (info.dimension));
  EXPECT_EQ (gst_tensor_info_get_size (&info), 0U);
  EXPECT_FALSE (gst_tensor_info_validate (&info));
  gst_tensor_info_free (&info);
}

/**
 * @brief Test for a tensor info with an out-of-range type.
 */
TEST (commonTensorInfo, validateTypeOutOfRange_n)
{
  GstTensorInfo info;

  gst_tensor_info_init (&info);
  info.type = (tensor_type) (_NNS_END + 1);
  info.dimension[0] = 4U;
  EXPECT_FALSE (gst_tensor_info_validate (&info));
  gst_tensor_info_free (&info);
}

/**
 * @brief Test for a tensor whose element count fits but whose byte size overflows.
 */
TEST (commonTensorInfo, sizeOverflow_n)
{
  GstTensorInfo info;

  if (sizeof (gulong) < 8 || sizeof (gsize) < 8)
    GTEST_SKIP () << "needs a 64-bit gulong and gsize";

  /* 2^63 elements of 4 bytes */
  gst_tensor_info_init (&info);
  info.type = _NNS_UINT32;
  info.dimension[0] = 0x80000000U;
  info.dimension[1] = 0x80000000U;
  info.dimension[2] = 2U;
  EXPECT_TRUE (gst_tensor_dimension_is_valid (info.dimension));
  EXPECT_EQ (gst_tensor_info_get_size (&info), 0U);
  EXPECT_FALSE (gst_tensor_info_validate (&info));
  gst_tensor_info_free (&info);
}

/**
 * @brief Test for tensors whose total byte size overflows.
 */
TEST (commonTensorsInfo, totalSizeOverflow_n)
{
  GstTensorsInfo info;
  guint i;

  if (sizeof (gulong) < 8 || sizeof (gsize) < 8)
    GTEST_SKIP () << "needs a 64-bit gulong and gsize";

  /* three tensors of 2^63 bytes each, which wrap to 2^63 */
  gst_tensors_info_init (&info);
  info.num_tensors = 3;
  for (i = 0; i < info.num_tensors; i++) {
    info.info[i].type = _NNS_UINT8;
    info.info[i].dimension[0] = 0x80000000U;
    info.info[i].dimension[1] = 0x80000000U;
    info.info[i].dimension[2] = 2U;
  }

  EXPECT_EQ ((guint64) gst_tensors_info_get_size (&info, 0), G_GUINT64_CONSTANT (1) << 63);
  EXPECT_EQ ((guint64) gst_tensors_info_get_size (&info, 2), G_GUINT64_CONSTANT (1) << 63);
  EXPECT_EQ (gst_tensors_info_get_size (&info, -1), 0U);
  gst_tensors_info_free (&info);
}

/**
 * @brief Test for tensors of which one tensor size overflows.
 * @details The overflowing tensor must fail the total, not count as 0 bytes.
 */
TEST (commonTensorsInfo, totalSizeTensorOverflow_n)
{
  GstTensorsInfo info;

  gst_tensors_info_init (&info);
  info.num_tensors = 3;
  info.info[0].type = _NNS_UINT8;
  info.info[0].dimension[0] = 16U;
  info.info[1].type = _NNS_UINT8;
  info.info[1].dimension[0] = 3U;
  info.info[1].dimension[1] = 64U;
  info.info[1].dimension[2] = 64U;
  info.info[1].dimension[3] = info.info[1].dimension[4] = 65536U;
  info.info[1].dimension[5] = info.info[1].dimension[6] = 65536U;

  /* the third tensor is not configured and has no data */
  EXPECT_EQ (gst_tensors_info_get_size (&info, 0), (gsize) 16);
  EXPECT_EQ (gst_tensors_info_get_size (&info, 1), 0U);
  EXPECT_EQ (gst_tensors_info_get_size (&info, 2), 0U);
  EXPECT_EQ (gst_tensors_info_get_size (&info, -1), 0U);

  info.info[1].dimension[3] = 0U;
  info.info[1].dimension[4] = info.info[1].dimension[5] = 0U;
  info.info[1].dimension[6] = 0U;
  EXPECT_EQ (gst_tensors_info_get_size (&info, -1), (gsize) (16 + 3 * 64 * 64));
  gst_tensors_info_free (&info);
}

/**
 * @brief Test for the total size of the maximum number of tensors.
 */
TEST (commonTensorsInfo, totalSizeMaxTensors)
{
  GstTensorsInfo info;
  GstTensorInfo *_info;
  guint i;

  gst_tensors_info_init (&info);
  info.num_tensors = NNS_TENSOR_SIZE_LIMIT;
  for (i = 0; i < info.num_tensors; i++) {
    _info = gst_tensors_info_get_nth_info (&info, i);
    _info->type = _NNS_UINT8;
    _info->dimension[0] = 1U;
  }

  EXPECT_EQ (gst_tensors_info_get_size (&info, -1), (gsize) NNS_TENSOR_SIZE_LIMIT);
  EXPECT_EQ (gst_tensors_info_get_size (&info, NNS_TENSOR_SIZE_LIMIT - 1), 1U);
  gst_tensors_info_free (&info);
}

/**
 * @brief Test for the total size of more tensors than the limit.
 * @details The tensor past the limit has no info, which used to be dereferenced.
 */
TEST (commonTensorsInfo, totalSizeOverLimit_n)
{
  GstTensorsInfo info;
  GstTensorInfo *_info;
  guint i;

  gst_tensors_info_init (&info);
  for (i = 0; i < NNS_TENSOR_SIZE_LIMIT; i++) {
    _info = gst_tensors_info_get_nth_info (&info, i);
    _info->type = _NNS_UINT8;
    _info->dimension[0] = 1U;
  }

  info.num_tensors = NNS_TENSOR_SIZE_LIMIT + 1;
  EXPECT_EQ (gst_tensors_info_get_size (&info, -1), 0U);

  info.num_tensors = NNS_TENSOR_SIZE_LIMIT;
  gst_tensors_info_free (&info);
}

/**
 * @brief Test for same tensors info.
 */
TEST (commonTensorInfo, equal01_p)
{
  GstTensorsInfo info1, info2;

  fill_tensors_info_for_test (&info1, &info2);

  EXPECT_TRUE (gst_tensors_info_is_equal (&info1, &info2));

  gst_tensors_info_free (&info1);
  gst_tensors_info_free (&info2);
}

/**
 * @brief Test for same tensors info.
 */
TEST (commonTensorInfo, equal02_n)
{
  GstTensorsInfo info1, info2;

  gst_tensors_info_init (&info1);
  gst_tensors_info_init (&info2);

  /* test with invalid info */
  EXPECT_FALSE (gst_tensors_info_is_equal (&info1, &info2));
}

/**
 * @brief Test for same tensors info.
 */
TEST (commonTensorInfo, equal03_n)
{
  GstTensorsInfo info1, info2;

  fill_tensors_info_for_test (&info1, &info2);

  /* change info, this should not be compatible */
  info1.num_tensors = 1;

  EXPECT_FALSE (gst_tensors_info_is_equal (&info1, &info2));

  gst_tensors_info_free (&info1);
  gst_tensors_info_free (&info2);
}

/**
 * @brief Test for same tensors info.
 */
TEST (commonTensorInfo, equal04_n)
{
  GstTensorsInfo info1, info2;

  fill_tensors_info_for_test (&info1, &info2);

  /* change info, this should not be compatible */
  info1.info[0].type = _NNS_UINT64;

  EXPECT_FALSE (gst_tensors_info_is_equal (&info1, &info2));

  gst_tensors_info_free (&info1);
  gst_tensors_info_free (&info2);
}

/**
 * @brief Test for same tensors info.
 */
TEST (commonTensorInfo, equal05_n)
{
  GstTensorsInfo info1, info2;

  fill_tensors_info_for_test (&info1, &info2);

  /* change info, this should not be compatible */
  info2.info[1].dimension[0] = 10;

  EXPECT_FALSE (gst_tensors_info_is_equal (&info1, &info2));

  gst_tensors_info_free (&info1);
  gst_tensors_info_free (&info2);
}

/**
 * @brief Test for getting size of the tensor info with invalid param.
 */
TEST (commonTensorInfo, sizeInvalidParam_n)
{
  EXPECT_EQ (0U, gst_tensor_info_get_size (NULL));
}

/**
 * @brief Test for validating of the tensor info with invalid param.
 */
TEST (commonTensorInfo, validateInvalidParam_n)
{
  EXPECT_FALSE (gst_tensor_info_validate (NULL));
}

/**
 * @brief Test for validating of the tensors info with invalid param.
 */
TEST (commonTensorsInfo, validateInvalidParam_n)
{
  EXPECT_FALSE (gst_tensors_info_validate (NULL));
}

/**
 * @brief Test for validating of the tensors info with invalid format.
 */
TEST (commonTensorsInfo, validateInvalidFormat_n)
{
  GstTensorsInfo info;

  gst_tensors_info_init (&info);

  info.format = _NNS_TENSOR_FORMAT_END;
  EXPECT_FALSE (gst_tensors_info_validate (&info));
}

/**
 * @brief Test for validating of the tensors info with invalid number of tensors.
 */
TEST (commonTensorsInfo, validateInvalidNum_n)
{
  GstTensorsInfo info;

  gst_tensors_info_init (&info);

  info.num_tensors = 0;
  EXPECT_FALSE (gst_tensors_info_validate (&info));
  info.num_tensors = NNS_TENSOR_SIZE_LIMIT + 1;
  EXPECT_FALSE (gst_tensors_info_validate (&info));
}

/**
 * @brief Test for getting nth info with invalid index.
 */
TEST (commonTensorsInfo, getNthInfoInvalidIndex_n)
{
  GstTensorsInfo info;

  gst_tensors_info_init (&info);

  EXPECT_EQ (NULL, gst_tensors_info_get_nth_info (&info, NNS_TENSOR_SIZE_LIMIT));

  gst_tensors_info_free (&info);
}

/**
 * @brief Test for comparing two tensor info with invalid param.
 */
TEST (commonTensorInfo, equalInvalidParam0_n)
{
  GstTensorInfo info;
  gst_tensor_info_init (&info);
  EXPECT_FALSE (gst_tensor_info_is_equal (NULL, &info));
}

/**
 * @brief Test for comparing two tensor info with invalid param.
 */
TEST (commonTensorInfo, equalInvalidParam1_n)
{
  GstTensorInfo info;
  gst_tensor_info_init (&info);
  EXPECT_FALSE (gst_tensor_info_is_equal (&info, NULL));
}

/**
 * @brief Test for comparing two tensors info with invalid param.
 */
TEST (commonTensorsInfo, equalInvalidParam0_n)
{
  GstTensorsInfo info;
  gst_tensors_info_init (&info);
  EXPECT_FALSE (gst_tensors_info_is_equal (NULL, &info));
}

/**
 * @brief Test for comparing two tensors info with invalid param.
 */
TEST (commonTensorsInfo, equalInvalidParam1_n)
{
  GstTensorsInfo info;
  gst_tensors_info_init (&info);
  EXPECT_FALSE (gst_tensors_info_is_equal (&info, NULL));
}

/**
 * @brief Test for getting rank with invalid param.
 */
TEST (commonTensorInfo, getrankInvalidParam0_n)
{
  EXPECT_EQ (0U, gst_tensor_info_get_rank (NULL));
}

/**
 * @brief Test for printing tensor info.
 */
TEST (commonTensorInfo, printInvalidParam_n)
{
  EXPECT_EQ (NULL, gst_tensor_info_to_string (NULL));
}

/**
 * @brief Test for parsing dimension with invalid param.
 */
TEST (commonTensorsInfo, parsingDimInvalidParam0_n)
{
  const gchar *dim_str = "1:2:3:4";
  EXPECT_EQ (0U, gst_tensors_info_parse_dimensions_string (NULL, dim_str));
}

/**
 * @brief Test for parsing dimension with invalid param.
 */
TEST (commonTensorsInfo, parsingDimInvalidParam1_n)
{
  GstTensorsInfo info;
  gst_tensors_info_init (&info);
  EXPECT_EQ (0U, gst_tensors_info_parse_dimensions_string (&info, NULL));
}

/**
 * @brief Test for parsing type with invalid param.
 */
TEST (commonTensorsInfo, parsingTypeInvalidParam0_n)
{
  const gchar *dim_str = "uint8";
  EXPECT_EQ (0U, gst_tensors_info_parse_types_string (NULL, dim_str));
}

/**
 * @brief Test for parsing type with invalid param.
 */
TEST (commonTensorsInfo, parsingTypeInvalidParam1_n)
{
  GstTensorsInfo info;
  gst_tensors_info_init (&info);
  EXPECT_EQ (0U, gst_tensors_info_parse_types_string (&info, NULL));
}

/**
 * @brief Test for parsing name with invalid param.
 */
TEST (commonTensorsInfo, parsingNameInvalidParam0_n)
{
  const gchar *dim_str = "tname";
  EXPECT_EQ (0U, gst_tensors_info_parse_names_string (NULL, dim_str));
}

/**
 * @brief Test for parsing name with invalid param.
 */
TEST (commonTensorsInfo, parsingNameInvalidParam1_n)
{
  GstTensorsInfo info;
  gst_tensors_info_init (&info);
  EXPECT_EQ (0U, gst_tensors_info_parse_names_string (&info, NULL));
}

/**
 * @brief Test for getting dimension with invalid param.
 */
TEST (commonTensorsInfo, getDimInvalidParam0_n)
{
  EXPECT_EQ (NULL, gst_tensors_info_get_dimensions_string (NULL));
}

/**
 * @brief Test for getting dimension with invalid param.
 */
TEST (commonTensorsInfo, getDimInvalidParam1_n)
{
  GstTensorsInfo info;
  gst_tensors_info_init (&info);
  info.num_tensors = 0;
  EXPECT_EQ (0U, gst_tensors_info_get_dimensions_string (&info));
}

/**
 * @brief Test for getting type with invalid param.
 */
TEST (commonTensorsInfo, getTypeInvalidParam0_n)
{
  EXPECT_EQ (NULL, gst_tensors_info_get_types_string (NULL));
}

/**
 * @brief Test for getting type with invalid param.
 */
TEST (commonTensorsInfo, getTypeInvalidParam1_n)
{
  GstTensorsInfo info;
  gst_tensors_info_init (&info);
  info.num_tensors = 0;
  EXPECT_EQ (0U, gst_tensors_info_get_types_string (&info));
}

/**
 * @brief Test for getting name with invalid param.
 */
TEST (commonTensorsInfo, getNameInvalidParam0_n)
{
  EXPECT_EQ (NULL, gst_tensors_info_get_names_string (NULL));
}

/**
 * @brief Test for getting name with invalid param.
 */
TEST (commonTensorsInfo, getNameInvalidParam1_n)
{
  GstTensorsInfo info;
  gst_tensors_info_init (&info);
  info.num_tensors = 0;
  EXPECT_EQ (0U, gst_tensors_info_get_names_string (&info));
}

/**
 * @brief Test for getting dimension when the number of tensors is out of bound.
 */
TEST (commonTensorsInfo, getDimOverLimit_n)
{
  GstTensorsInfo info;

  gst_tensors_info_init (&info);
  info.num_tensors = NNS_TENSOR_SIZE_LIMIT + 1;

  EXPECT_EQ (NULL, gst_tensors_info_get_dimensions_string (&info));

  gst_tensors_info_free (&info);
}

/**
 * @brief Test for getting type when the number of tensors is out of bound.
 */
TEST (commonTensorsInfo, getTypeOverLimit_n)
{
  GstTensorsInfo info;

  gst_tensors_info_init (&info);
  info.num_tensors = NNS_TENSOR_SIZE_LIMIT + 1;

  EXPECT_EQ (NULL, gst_tensors_info_get_types_string (&info));

  gst_tensors_info_free (&info);
}

/**
 * @brief Test for getting name when the number of tensors is out of bound.
 */
TEST (commonTensorsInfo, getNameOverLimit_n)
{
  GstTensorsInfo info;

  gst_tensors_info_init (&info);
  info.num_tensors = NNS_TENSOR_SIZE_LIMIT + 1;

  EXPECT_EQ (NULL, gst_tensors_info_get_names_string (&info));

  gst_tensors_info_free (&info);
}

/**
 * @brief Test for getting the strings of tensors info with the max number of tensors.
 */
TEST (commonTensorsInfo, getStringsMaxNumTensors_p)
{
  GstTensorsInfo info;
  GstTensorInfo *_info;
  GString *dims = g_string_new (NULL);
  GString *types = g_string_new (NULL);
  GString *names = g_string_new (NULL);
  gchar *str;
  guint i;

  gst_tensors_info_init (&info);
  info.num_tensors = NNS_TENSOR_SIZE_LIMIT;

  /* Every tensor differs from its neighbours, so a dropped or reordered entry changes the string. */
  for (i = 0; i < info.num_tensors; i++) {
    _info = gst_tensors_info_get_nth_info (&info, i);
    _info->type = (i % 2) ? _NNS_INT16 : _NNS_UINT8;
    _info->dimension[0] = i + 1;
    _info->name = g_strdup_printf ("t%u", i);

    g_string_append_printf (dims, "%s%u", i > 0 ? "," : "", i + 1);
    g_string_append_printf (types, "%s%s", i > 0 ? "," : "", (i % 2) ? "int16" : "uint8");
    g_string_append_printf (names, "%st%u", i > 0 ? "," : "", i);
  }

  str = gst_tensors_info_get_dimensions_string (&info);
  ASSERT_TRUE (str != NULL);
  EXPECT_TRUE (gst_tensor_dimension_string_is_equal (str, dims->str));
  g_free (str);

  str = gst_tensors_info_get_types_string (&info);
  ASSERT_TRUE (str != NULL);
  EXPECT_STREQ (types->str, str);
  g_free (str);

  str = gst_tensors_info_get_names_string (&info);
  ASSERT_TRUE (str != NULL);
  EXPECT_STREQ (names->str, str);
  g_free (str);

  g_string_free (dims, TRUE);
  g_string_free (types, TRUE);
  g_string_free (names, TRUE);
  gst_tensors_info_free (&info);
}

/**
 * @brief Test for printing tensors info with invalid param.
 */
TEST (commonTensorsInfo, printInvalidParam_n)
{
  EXPECT_EQ (NULL, gst_tensors_info_to_string (NULL));
}

/**
 * @brief Test for printing tensors info with invalid index.
 */
TEST (commonTensorsInfo, printInvalidIndex_n)
{
  GstTensorsInfo info;
  gchar *str;

  gst_tensors_info_init (&info);
  info.num_tensors = NNS_TENSOR_SIZE_LIMIT + 1;

  str = gst_tensors_info_to_string (&info);

  EXPECT_EQ (1U, count_key_string (str, "out of bound"));

  g_free (str);
  gst_tensors_info_free (&info);
}

/**
 * @brief Test for printing tensors info comparison.
 */
TEST (commonTensorsInfo, compareString)
{
  GstTensorsInfo info1, info2;
  GstTensorInfo *_info1, *_info2;
  gchar *str;

  fill_tensors_info_for_test (&info1, &info2);

  /* same info */
  str = gst_tensors_info_compare_to_string (&info1, &info2);

  EXPECT_EQ (0U, count_key_string (str, "Not equal"));

  g_free (str);

  /* change number of tensors */
  _info1 = gst_tensors_info_get_nth_info (&info1, info1.num_tensors);
  _info1->type = _NNS_INT32;
  _info1->dimension[0] = 1;
  info1.num_tensors++;

  str = gst_tensors_info_compare_to_string (&info1, &info2);

  EXPECT_EQ (1U, count_key_string (str, "Not equal"));

  info1.num_tensors--;
  g_free (str);

  _info1 = gst_tensors_info_get_nth_info (&info2, 0);
  _info2 = gst_tensors_info_get_nth_info (&info2, 1);

  /* change tensor name */
  _info1->name = g_strdup ("test-tensor1");
  _info2->name = g_strdup ("test-tensor2");

  str = gst_tensors_info_compare_to_string (&info1, &info2);

  EXPECT_EQ (2U, count_key_string (str, "Not equal"));
  EXPECT_EQ (1U, count_key_string (str, "test-tensor1"));
  EXPECT_EQ (1U, count_key_string (str, "test-tensor2"));

  g_clear_pointer (&_info1->name, g_free);
  g_clear_pointer (&_info2->name, g_free);
  g_free (str);

  /* change tensor type */
  _info1->type = _NNS_UINT8;
  _info2->type = _NNS_INT16;

  str = gst_tensors_info_compare_to_string (&info1, &info2);

  EXPECT_EQ (2U, count_key_string (str, "Not equal"));
  EXPECT_EQ (1U, count_key_string (str, "uint8"));
  EXPECT_EQ (1U, count_key_string (str, "int16"));

  g_free (str);

  gst_tensors_info_free (&info1);
  gst_tensors_info_free (&info2);
}

/**
 * @brief Test for printing tensors info comparison.
 */
TEST (commonTensorsInfo, compareInvalidParam_n)
{
  EXPECT_EQ (NULL, gst_tensors_info_compare_to_string (NULL, NULL));
}

/**
 * @brief Test for same tensors config.
 */
TEST (commonTensorsConfig, equal01_p)
{
  GstTensorsConfig conf1, conf2;

  fill_tensors_config_for_test (&conf1, &conf2);

  EXPECT_TRUE (gst_tensors_config_is_equal (&conf1, &conf2));

  gst_tensors_config_free (&conf1);
  gst_tensors_config_free (&conf2);
}

/**
 * @brief Test for same tensors config.
 */
TEST (commonTensorsConfig, equal02_p)
{
  GstTensorsConfig conf1, conf2;

  fill_tensors_config_for_test (&conf1, &conf2);
  conf1.rate_n *= 2;
  conf1.rate_d *= 2;

  EXPECT_TRUE (gst_tensors_config_is_equal (&conf1, &conf2));

  gst_tensors_config_free (&conf1);
  gst_tensors_config_free (&conf2);
}

/**
 * @brief Test for same tensors config.
 */
TEST (commonTensorsConfig, equal03_p)
{
  GstTensorsConfig conf1, conf2;

  fill_tensors_config_for_test (&conf1, &conf2);
  conf1.rate_n *= 0;
  conf2.rate_n *= 0;

  EXPECT_TRUE (gst_tensors_config_is_equal (&conf1, &conf2));

  gst_tensors_config_free (&conf1);
  gst_tensors_config_free (&conf2);
}

/**
 * @brief Test for same tensors config.
 */
TEST (commonTensorsConfig, equal04_n)
{
  GstTensorsConfig conf1, conf2;

  gst_tensors_config_init (&conf1);
  gst_tensors_config_init (&conf2);

  EXPECT_FALSE (gst_tensors_config_is_equal (&conf1, &conf2));

  gst_tensors_config_free (&conf1);
  gst_tensors_config_free (&conf2);
}

/**
 * @brief Test for same tensors config.
 */
TEST (commonTensorsConfig, equal05_n)
{
  GstTensorsConfig conf1, conf2;

  fill_tensors_config_for_test (&conf1, &conf2);
  conf1.rate_n *= 2;
  conf1.rate_d *= 4;

  EXPECT_FALSE (gst_tensors_config_is_equal (&conf1, &conf2));

  gst_tensors_config_free (&conf1);
  gst_tensors_config_free (&conf2);
}

/**
 * @brief Test for same tensors config.
 */
TEST (commonTensorsConfig, equal06_n)
{
  GstTensorsConfig conf1, conf2;

  fill_tensors_config_for_test (&conf1, &conf2);
  conf1.rate_d *= 0;

  EXPECT_FALSE (gst_tensors_config_is_equal (&conf1, &conf2));

  gst_tensors_config_free (&conf1);
  gst_tensors_config_free (&conf2);
}

/**
 * @brief Test for same tensors config.
 */
TEST (commonTensorsConfig, equal07_n)
{
  GstTensorsConfig conf;
  gst_tensors_config_init (&conf);
  EXPECT_FALSE (gst_tensors_config_is_equal (NULL, &conf));
}

/**
 * @brief Test for same tensors config.
 */
TEST (commonTensorsConfig, equal08_n)
{
  GstTensorsConfig conf;
  gst_tensors_config_init (&conf);
  EXPECT_FALSE (gst_tensors_config_is_equal (&conf, NULL));
}

/**
 * @brief Test for same tensors config.
 */
TEST (commonTensorsConfig, equal09_p)
{
  GstTensorsConfig conf1, conf2;

  fill_tensors_config_for_test (&conf1, &conf2);

  /* compare flexible tensor */
  conf1.info.format = conf2.info.format = _NNS_TENSOR_FORMAT_FLEXIBLE;

  EXPECT_TRUE (gst_tensors_config_is_equal (&conf1, &conf2));

  gst_tensors_config_free (&conf1);
  gst_tensors_config_free (&conf2);
}

/**
 * @brief Test for same tensors config.
 */
TEST (commonTensorsConfig, equal10_n)
{
  GstTensorsConfig conf1, conf2;

  fill_tensors_config_for_test (&conf1, &conf2);

  /* change format, this should not be compatible */
  conf2.info.format = _NNS_TENSOR_FORMAT_FLEXIBLE;

  EXPECT_FALSE (gst_tensors_config_is_equal (&conf1, &conf2));

  gst_tensors_config_free (&conf1);
  gst_tensors_config_free (&conf2);
}

/**
 * @brief Test for same tensors config.
 */
TEST (commonTensorsConfig, equal11_n)
{
  GstTensorsConfig conf1, conf2;

  fill_tensors_config_for_test (&conf1, &conf2);

  /* change framerate, this should not be compatible */
  conf1.rate_n = 20;
  conf2.rate_n = 10;
  conf1.rate_d = conf2.rate_d = 1;

  EXPECT_FALSE (gst_tensors_config_is_equal (&conf1, &conf2));

  gst_tensors_config_free (&conf1);
  gst_tensors_config_free (&conf2);
}

/**
 * @brief Test for validating of the tensors config with invalid param.
 */
TEST (commonTensorsConfig, validateInvalidParam0_n)
{
  EXPECT_FALSE (gst_tensors_config_validate (NULL));
}

/**
 * @brief Test for validating of the tensors config with invalid param.
 */
TEST (commonTensorsConfig, validateInvalidParam1_n)
{
  GstTensorsConfig conf;

  gst_tensors_config_init (&conf);
  conf.rate_n = 1;

  EXPECT_FALSE (gst_tensors_config_validate (&conf));
}

/**
 * @brief Test for validating of the tensors config with invalid param.
 */
TEST (commonTensorsConfig, validateInvalidParam2_n)
{
  GstTensorsConfig conf;

  gst_tensors_config_init (&conf);
  conf.rate_d = 1;

  EXPECT_FALSE (gst_tensors_config_validate (&conf));
}

/**
 * @brief Test for getting config from structure with invalid param.
 */
TEST (commonTensorsConfig, fromStructureInvalidParam0_n)
{
  GstStructure structure = { 0 };

  EXPECT_FALSE (gst_tensors_config_from_structure (NULL, &structure));
}

/**
 * @brief Test for getting config from structure with invalid param.
 */
TEST (commonTensorsConfig, fromStructureInvalidParam1_n)
{
  GstTensorsConfig conf;
  gst_tensors_config_init (&conf);
  EXPECT_FALSE (gst_tensors_config_from_structure (&conf, NULL));
}

/**
 * @brief Test for getting tensor cap with invalid param.
 */
TEST (commonTensorsConfig, capsInvalidParam0_n)
{
  EXPECT_FALSE (gst_tensor_caps_from_config (NULL));
}

/**
 * @brief Test for getting tensor cap with invalid param.
 */
TEST (commonTensorsConfig, capsInvalidParam1_n)
{
  EXPECT_FALSE (gst_tensors_caps_from_config (NULL));
}

/**
 * @brief Test for parsing tensor cap.
 */
TEST (commonTensorsConfig, parseCapsFlexible_p)
{
  GstTensorsConfig config;
  GstCaps *caps = gst_caps_new_simple ("other/tensors", "format", G_TYPE_STRING,
      "flexible", "framerate", GST_TYPE_FRACTION, 30, 1, NULL);

  EXPECT_TRUE (gst_tensors_config_from_caps (&config, caps, TRUE));

  gst_tensors_config_free (&config);
  gst_caps_unref (caps);
}

/**
 * @brief Test for parsing tensor cap with invalid param.
 */
TEST (commonTensorsConfig, parseCapsInvalidParam0_n)
{
  GstCaps *caps = gst_caps_new_simple ("other/tensor", "format", G_TYPE_STRING,
      "flexible", "framerate", GST_TYPE_FRACTION, 30, 1, NULL);

  EXPECT_FALSE (gst_tensors_config_from_caps (NULL, caps, TRUE));

  gst_caps_unref (caps);
}

/**
 * @brief Test for parsing tensor cap with invalid param.
 */
TEST (commonTensorsConfig, parseCapsInvalidParam1_n)
{
  GstTensorsConfig config;

  EXPECT_FALSE (gst_tensors_config_from_caps (&config, NULL, TRUE));

  gst_tensors_config_free (&config);
}

/**
 * @brief Test for parsing tensor cap with unfixed caps.
 */
TEST (commonTensorsConfig, parseUnfixedCaps_n)
{
  GstTensorsConfig config;
  GstCaps *caps = gst_caps_new_simple ("other/tensor", "format", G_TYPE_STRING,
      "static", "framerate", GST_TYPE_FRACTION_RANGE, 0, 1, G_MAXINT, 1, NULL);

  EXPECT_TRUE (gst_tensors_config_from_caps (&config, caps, FALSE));
  gst_tensors_config_free (&config);

  EXPECT_FALSE (gst_tensors_config_from_caps (&config, caps, TRUE));
  gst_tensors_config_free (&config);

  gst_caps_unref (caps);
}

/**
 * @brief Internal util function to build static tensors caps with given number of tensors.
 */
static GstCaps *
_caps_with_num_tensors (gint num_tensors)
{
  return gst_caps_new_simple ("other/tensors", "format", G_TYPE_STRING, "static", "num_tensors",
      G_TYPE_INT, num_tensors, "framerate", GST_TYPE_FRACTION, 0, 1, NULL);
}

/**
 * @brief Test for parsing tensor cap with the max number of tensors.
 */
TEST (commonTensorsConfig, parseCapsMaxNumTensors_p)
{
  GstTensorsConfig config;
  GstCaps *caps = _caps_with_num_tensors (NNS_TENSOR_SIZE_LIMIT);

  EXPECT_TRUE (gst_tensors_config_from_caps (&config, caps, FALSE));
  EXPECT_EQ ((guint) NNS_TENSOR_SIZE_LIMIT, config.info.num_tensors);

  gst_tensors_config_free (&config);
  gst_caps_unref (caps);
}

/**
 * @brief Test for parsing tensor cap with too many tensors.
 */
TEST (commonTensorsConfig, parseCapsNumTensorsOverLimit_n)
{
  GstTensorsConfig config;
  GstCaps *caps = _caps_with_num_tensors (NNS_TENSOR_SIZE_LIMIT + 1);

  EXPECT_FALSE (gst_tensors_config_from_caps (&config, caps, FALSE));
  EXPECT_EQ (0U, config.info.num_tensors);

  gst_tensors_config_free (&config);
  gst_caps_unref (caps);
}

/**
 * @brief Test for parsing tensor cap with a negative number of tensors.
 */
TEST (commonTensorsConfig, parseCapsNumTensorsNegative_n)
{
  GstTensorsConfig config;
  GstCaps *caps = _caps_with_num_tensors (-1);

  EXPECT_FALSE (gst_tensors_config_from_caps (&config, caps, FALSE));
  EXPECT_EQ (0U, config.info.num_tensors);

  gst_tensors_config_free (&config);
  gst_caps_unref (caps);
}

/**
 * @brief Test for parsing tensor cap with no tensor.
 */
TEST (commonTensorsConfig, parseCapsNumTensorsZero_n)
{
  GstTensorsConfig config;
  GstCaps *caps = _caps_with_num_tensors (0);

  EXPECT_FALSE (gst_tensors_config_from_caps (&config, caps, FALSE));
  EXPECT_EQ (0U, config.info.num_tensors);

  gst_tensors_config_free (&config);
  gst_caps_unref (caps);
}

/**
 * @brief Test for parsing a structure with too many tensors, the config is left initialized.
 */
TEST (commonTensorsConfig, fromStructureNumTensorsOverLimit_n)
{
  GstTensorsConfig config;
  GstCaps *caps = _caps_with_num_tensors (NNS_TENSOR_SIZE_LIMIT + 1);

  /* Unlike gst_tensors_config_from_caps (), this does not reset the config on failure. */
  EXPECT_FALSE (
      gst_tensors_config_from_structure (&config, gst_caps_get_structure (caps, 0)));
  EXPECT_EQ (0U, config.info.num_tensors);

  gst_tensors_config_free (&config);
  gst_caps_unref (caps);
}

/**
 * @brief Test for getting tensors cap when the number of tensors is out of bound.
 */
TEST (commonTensorsConfig, capsFromOverLimitInfo_n)
{
  GstTensorsConfig config;
  GstCaps *caps;
  GstStructure *structure;
  gint num_tensors = 0;

  gst_tensors_config_init (&config);
  config.info.num_tensors = NNS_TENSOR_SIZE_LIMIT + 1;

  caps = gst_tensors_caps_from_config (&config);
  ASSERT_TRUE (caps != nullptr);

  /* The count stays the range of the template instead of the one it cannot describe. */
  structure = gst_caps_get_structure (caps, 0);
  EXPECT_FALSE (gst_structure_get_int (structure, "num_tensors", &num_tensors));
  EXPECT_FALSE (gst_structure_has_field (structure, "dimensions"));
  EXPECT_FALSE (gst_structure_has_field (structure, "types"));

  gst_caps_unref (caps);
  gst_tensors_config_free (&config);
}

/**
 * @brief Pad probe counting the caps queries answered with more tensors than an info holds.
 */
static GstPadProbeReturn
_count_over_limit_caps_query (GstPad *, GstPadProbeInfo *info, gpointer user_data)
{
  GstQuery *query = GST_PAD_PROBE_INFO_QUERY (info);
  GstCaps *caps = NULL;
  gint num = 0;

  /* The probe runs again with PULL set once the peer has answered. */
  if (!(GST_PAD_PROBE_INFO_TYPE (info) & GST_PAD_PROBE_TYPE_PULL)
      || GST_QUERY_TYPE (query) != GST_QUERY_CAPS)
    return GST_PAD_PROBE_OK;

  gst_query_parse_caps_result (query, &caps);
  if (caps && gst_caps_get_size (caps) > 0
      && gst_structure_get_int (gst_caps_get_structure (caps, 0), "num_tensors", &num)
      && num > NNS_TENSOR_SIZE_LIMIT)
    g_atomic_int_inc ((gint *) user_data);

  return GST_PAD_PROBE_OK;
}

/**
 * @brief Test for a peer declaring too many tensors in a pipeline.
 */
TEST (commonTensorsConfig, parseCapsNumTensorsOverLimitPipeline_n)
{
  GstElement *pipeline, *appsrc, *dec, *filter;
  GstPad *pad;
  GstCaps *caps;
  GstBuffer *buf;
  guint over_limit = 0U;

  pipeline = gst_parse_launch ("appsrc name=appsrc caps=other/tensors,format=sparse,framerate=(fraction)0/1 ! "
                               "tensor_sparse_dec name=dec ! capsfilter name=cf caps=other/tensors,format=static ! "
                               "fakesink async=false sync=false",
      NULL);
  ASSERT_TRUE (pipeline != nullptr);

  appsrc = gst_bin_get_by_name (GST_BIN (pipeline), "appsrc");
  ASSERT_TRUE (appsrc != nullptr);
  dec = gst_bin_get_by_name (GST_BIN (pipeline), "dec");
  ASSERT_TRUE (dec != nullptr);
  filter = gst_bin_get_by_name (GST_BIN (pipeline), "cf");
  ASSERT_TRUE (filter != nullptr);

  pad = gst_element_get_static_pad (dec, "src");
  ASSERT_TRUE (pad != nullptr);
  gst_pad_add_probe (pad, GST_PAD_PROBE_TYPE_QUERY_DOWNSTREAM,
      _count_over_limit_caps_query, &over_limit, NULL);
  gst_object_unref (pad);

  /* A capsfilter holding the over-limit count cannot be linked, the pad template caps it. */
  EXPECT_EQ (setPipelineStateSync (pipeline, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT), 0);

  caps = _caps_with_num_tensors (NNS_TENSOR_SIZE_LIMIT + 1);
  g_object_set (filter, "caps", caps, NULL);
  gst_caps_unref (caps);

  /* New caps on the source make the decoder read its peer again. */
  caps = gst_caps_new_simple ("other/tensors", "format", G_TYPE_STRING,
      "sparse", "framerate", GST_TYPE_FRACTION, 1, 1, NULL);
  gst_app_src_set_caps (GST_APP_SRC (appsrc), caps);
  gst_caps_unref (caps);

  buf = gst_buffer_new_allocate (NULL, 128, NULL);
  gst_buffer_memset (buf, 0, 0, 128);
  EXPECT_EQ (gst_app_src_push_buffer (GST_APP_SRC (appsrc), buf), GST_FLOW_OK);

  EXPECT_TRUE (wait_pipeline_process_buffers (&over_limit, 1U, TEST_TIMEOUT_LIMIT_MS));

  EXPECT_EQ (setPipelineStateSync (pipeline, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT), 0);

  gst_object_unref (filter);
  gst_object_unref (dec);
  gst_object_unref (appsrc);
  gst_object_unref (pipeline);
}

/**
 * @brief Test for printing tensors config.
 */
TEST (commonTensorsConfig, printConfig)
{
  GstTensorsConfig config;
  gchar *str;

  gst_tensors_config_init (&config);

  config.info.num_tensors = 2;
  config.info.info[0] = { g_strdup ("test-tensor1"), _NNS_INT32, { 1, 2, 3, 4 } };
  config.info.info[1] = { g_strdup ("test-tensor2"), _NNS_FLOAT32, { 5, 6, 7, 8 } };
  config.rate_n = 30;
  config.rate_d = 1;

  str = gst_tensors_config_to_string (&config);

  /* tensor info */
  EXPECT_EQ (1U, count_key_string (str, "test-tensor1"));
  EXPECT_EQ (1U, count_key_string (str, "test-tensor2"));
  EXPECT_EQ (1U, count_key_string (str, "int32"));
  EXPECT_EQ (1U, count_key_string (str, "float32"));
  EXPECT_EQ (1U, count_key_string (str, "1:2:3:4"));
  EXPECT_EQ (1U, count_key_string (str, "5:6:7:8"));

  /* framerate */
  EXPECT_EQ (1U, count_key_string (str, "30/1"));

  g_free (str);
  gst_tensors_config_free (&config);
}

/**
 * @brief Test for printing tensors config.
 */
TEST (commonTensorsConfig, printInvalidParam_n)
{
  EXPECT_EQ (NULL, gst_tensors_config_to_string (NULL));
}

/**
 * @brief Test for dimensions string in tensors info.
 */
TEST (commonTensorsInfoString, dimensions)
{
  GstTensorsInfo info;
  guint num_dims;
  gchar *str_dims;

  gst_tensors_info_init (&info);

  /* 1 tensor info */
  num_dims = gst_tensors_info_parse_dimensions_string (&info, "1:2:3:4");
  EXPECT_EQ (num_dims, 1U);

  info.num_tensors = num_dims;

  str_dims = gst_tensors_info_get_dimensions_string (&info);
  EXPECT_TRUE (gst_tensor_dimension_string_is_equal (str_dims, "1:2:3:4"));
  g_free (str_dims);

  /* 4 tensors info */
  num_dims = gst_tensors_info_parse_dimensions_string (&info, "1, 2:2, 3:3:3, 4:4:4:4");
  EXPECT_EQ (num_dims, 4U);

  info.num_tensors = num_dims;

  str_dims = gst_tensors_info_get_dimensions_string (&info);
  EXPECT_TRUE (gst_tensor_dimension_string_is_equal (str_dims, "1:1:1:1,2:2:1:1,3:3:3:1,4:4:4:4"));
  g_free (str_dims);

  /* extra */
  num_dims = gst_tensors_info_parse_dimensions_string (&info,
      "1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20");
  EXPECT_EQ (num_dims, 20U);
  info.num_tensors = num_dims;

  str_dims = gst_tensors_info_get_dimensions_string (&info);
  EXPECT_TRUE (gst_tensor_dimension_string_is_equal (str_dims,
      "1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20"));

  g_free (str_dims);

  /* max (NNS_TENSOR_SIZE_LIMIT) */
  GString *max_dims = g_string_new (NULL);
  guint exceed_lim = NNS_TENSOR_SIZE_LIMIT + 11;
  for (guint i = 0; i < exceed_lim; i++) {
    g_string_append_printf (max_dims, "%d", i);
    if (i < exceed_lim - 1)
      g_string_append (max_dims, ",");
  }

  str_dims = g_string_free (max_dims, FALSE);

  num_dims = gst_tensors_info_parse_dimensions_string (&info, str_dims);
  EXPECT_NE (num_dims, exceed_lim);
  EXPECT_EQ (num_dims, (guint) (NNS_TENSOR_SIZE_LIMIT));

  g_free (str_dims);
  gst_tensors_info_free (&info);
}

/**
 * @brief Test for types string in tensors info.
 */
TEST (commonTensorsInfoString, types)
{
  GstTensorsInfo info;
  guint num_types;
  gchar *str_types;

  gst_tensors_info_init (&info);

  /* 1 tensor info */
  num_types = gst_tensors_info_parse_types_string (&info, "uint16");
  EXPECT_EQ (num_types, 1U);

  info.num_tensors = num_types;

  str_types = gst_tensors_info_get_types_string (&info);
  EXPECT_STREQ (str_types, "uint16");
  g_free (str_types);

  /* 4 tensors info */
  num_types = gst_tensors_info_parse_types_string (&info, "int8, int16, int32, int64");
  EXPECT_EQ (num_types, 4U);

  info.num_tensors = num_types;

  str_types = gst_tensors_info_get_types_string (&info);
  EXPECT_STREQ (str_types, "int8,int16,int32,int64");
  g_free (str_types);

  /* extra */
  num_types = gst_tensors_info_parse_types_string (&info,
      "int8, int8, int8, int8, int8, int8, int8, int8, int8, int8, int8, "
      "int8, int8, int8, int8, int8, int8, int8, int8, int8, int8, int8");
  EXPECT_EQ (num_types, 22U);

  info.num_tensors = num_types;
  str_types = gst_tensors_info_get_types_string (&info);
  EXPECT_STREQ (str_types, "int8,int8,int8,int8,int8,int8,int8,int8,int8,int8,int8,"
                           "int8,int8,int8,int8,int8,int8,int8,int8,int8,int8,int8");
  g_free (str_types);

  /* max (NNS_TENSOR_SIZE_LIMIT) */
  GString *max_types = g_string_new (NULL);
  guint exceed_lim = NNS_TENSOR_SIZE_LIMIT + 13;
  for (guint i = 0; i < exceed_lim; i++) {
    g_string_append_printf (max_types, "%s", "uint8");
    if (i < exceed_lim - 1)
      g_string_append (max_types, ",");
  }

  str_types = g_string_free (max_types, FALSE);

  num_types = gst_tensors_info_parse_types_string (&info, str_types);
  EXPECT_NE (num_types, exceed_lim);
  EXPECT_EQ (num_types, (guint) (NNS_TENSOR_SIZE_LIMIT));

  g_free (str_types);
  gst_tensors_info_free (&info);
}

/**
 * @brief Test for names string in tensors info.
 */
TEST (commonTensorsInfoString, names)
{
  GstTensorsInfo info;
  guint i, num_names;
  gchar *str_names;

  gst_tensors_info_init (&info);

  /* 1 tensor info */
  num_names = gst_tensors_info_parse_names_string (&info, "t1");
  EXPECT_EQ (num_names, 1U);

  info.num_tensors = num_names;

  str_names = gst_tensors_info_get_names_string (&info);
  EXPECT_STREQ (str_names, "t1");
  g_free (str_names);

  /* 4 tensors info */
  num_names = gst_tensors_info_parse_names_string (&info, "tensor1, tensor2, tensor3, tensor4");
  EXPECT_EQ (num_names, 4U);

  info.num_tensors = num_names;

  str_names = gst_tensors_info_get_names_string (&info);
  EXPECT_STREQ (str_names, "tensor1,tensor2,tensor3,tensor4");
  g_free (str_names);
  gst_tensors_info_free (&info);

  /* empty name string */
  num_names = gst_tensors_info_parse_names_string (&info, ",,");
  EXPECT_EQ (num_names, 3U);

  info.num_tensors = num_names;
  for (i = 0; i < num_names; ++i) {
    EXPECT_TRUE (info.info[i].name == NULL);
  }

  str_names = gst_tensors_info_get_names_string (&info);
  EXPECT_STREQ (str_names, ",,");
  g_free (str_names);
  gst_tensors_info_free (&info);

  /* extra */
  num_names = gst_tensors_info_parse_names_string (&info,
      "t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, t15, "
      "t16, t17, t18, t19, t20, t21, t22, t23, t24, t25, t26, t27, t28");
  EXPECT_EQ (num_names, 28U);
  info.num_tensors = num_names;

  str_names = gst_tensors_info_get_names_string (&info);
  EXPECT_STREQ (str_names, "t1,t2,t3,t4,t5,t6,t7,t8,t9,t10,t11,t12,t13,t14,t15,"
                           "t16,t17,t18,t19,t20,t21,t22,t23,t24,t25,t26,t27,t28");
  g_free (str_names);

  /* max (NNS_TENSOR_SIZE_LIMIT) */
  GString *max_names = g_string_new (NULL);
  guint exceed_lim = NNS_TENSOR_SIZE_LIMIT + 17;
  for (i = 0; i < exceed_lim; i++) {
    g_string_append_printf (max_names, "t%d", i);
    if (i < exceed_lim - 1)
      g_string_append (max_names, ",");
  }

  str_names = g_string_free (max_names, FALSE);

  num_names = gst_tensors_info_parse_names_string (&info, str_names);
  EXPECT_NE (num_names, exceed_lim);
  EXPECT_EQ (num_names, (guint) (NNS_TENSOR_SIZE_LIMIT));

  g_free (str_names);
  gst_tensors_info_free (&info);
}

/**
 * @brief Test for tensor meta info (default value after init).
 */
TEST (commonMetaInfo, initDefaultValue)
{
  GstTensorMetaInfo meta;
  guint i, major, minor;

  major = minor = 0;
  gst_tensor_meta_info_init (&meta);

  EXPECT_EQ (meta.type, _NNS_END);
  EXPECT_EQ (meta.format, _NNS_TENSOR_FORMAT_STATIC);
  EXPECT_EQ ((media_type) meta.media_type, _NNS_TENSOR);
  for (i = 0; i < NNS_TENSOR_RANK_LIMIT; i++)
    EXPECT_EQ (meta.dimension[i], 0U);

  /* current version after init */
  EXPECT_TRUE (gst_tensor_meta_info_get_version (&meta, &major, &minor));
  EXPECT_TRUE (major > 0 || minor > 0);
}

/**
 * @brief Test for tensor meta info (version with invalid param).
 */
TEST (commonMetaInfo, versionInvalidParam01_n)
{
  guint major, minor;

  major = minor = 0;

  EXPECT_FALSE (gst_tensor_meta_info_get_version (NULL, &major, &minor));
}

/**
 * @brief Test for tensor meta info (version with invalid param).
 */
TEST (commonMetaInfo, versionInvalidParam02_n)
{
  GstTensorMetaInfo meta;
  guint major, minor;

  major = minor = 0;
  gst_tensor_meta_info_init (&meta);

  /* invalid magic */
  meta.magic = 0;
  EXPECT_FALSE (gst_tensor_meta_info_get_version (&meta, &major, &minor));
}

/**
 * @brief Test for tensor meta info (header size with invalid param).
 */
TEST (commonMetaInfo, headerSizeInvalidParam01_n)
{
  gsize hsize;

  hsize = gst_tensor_meta_info_get_header_size (NULL);
  EXPECT_EQ (hsize, 0U);
}

/**
 * @brief Test for tensor meta info (header size with invalid magic).
 */
TEST (commonMetaInfo, headerSizeInvalidParam02_n)
{
  GstTensorMetaInfo meta;
  gsize hsize;

  gst_tensor_meta_info_init (&meta);
  meta.magic = 0U;
  hsize = gst_tensor_meta_info_get_header_size (&meta);
  EXPECT_EQ (hsize, 0U);
}

/**
 * @brief Test for tensor meta info (header size with invalid version).
 */
TEST (commonMetaInfo, headerSizeInvalidParam03_n)
{
  GstTensorMetaInfo meta;
  gsize hsize;

  gst_tensor_meta_info_init (&meta);
  meta.version = 0U;
  hsize = gst_tensor_meta_info_get_header_size (&meta);
  EXPECT_EQ (hsize, 0U);
}

/**
 * @brief Test for tensor meta info (data size with invalid param).
 */
TEST (commonMetaInfo, dataSizeInvalidParam01_n)
{
  gsize dsize;

  dsize = gst_tensor_meta_info_get_data_size (NULL);
  EXPECT_EQ (dsize, 0U);
}

/**
 * @brief Test for tensor meta info (data size with invalid magic).
 */
TEST (commonMetaInfo, dataSizeInvalidParam02_n)
{
  GstTensorMetaInfo meta;
  gsize dsize;

  gst_tensor_meta_info_init (&meta);
  meta.magic = 0U;
  dsize = gst_tensor_meta_info_get_data_size (&meta);
  EXPECT_EQ (dsize, 0U);
}

/**
 * @brief Test for tensor meta info (data size with invalid version).
 */
TEST (commonMetaInfo, dataSizeInvalidParam03_n)
{
  GstTensorMetaInfo meta;
  gsize dsize;

  gst_tensor_meta_info_init (&meta);
  meta.version = 0U;
  dsize = gst_tensor_meta_info_get_data_size (&meta);
  EXPECT_EQ (dsize, 0U);
}

/**
 * @brief Test for tensor meta info (validate meta with invalid param).
 */
TEST (commonMetaInfo, validateInvalidParam01_n)
{
  gboolean valid;

  valid = gst_tensor_meta_info_validate (NULL);
  EXPECT_FALSE (valid);
}

/**
 * @brief Test for tensor meta info (validate meta with invalid magic).
 */
TEST (commonMetaInfo, validateInvalidParam02_n)
{
  GstTensorMetaInfo meta;
  gboolean valid;

  gst_tensor_meta_info_init (&meta);
  meta.magic = 0U;
  valid = gst_tensor_meta_info_validate (&meta);
  EXPECT_FALSE (valid);
}

/**
 * @brief Test for tensor meta info (validate meta with invalid version).
 */
TEST (commonMetaInfo, validateInvalidParam03_n)
{
  GstTensorMetaInfo meta;
  gboolean valid;

  gst_tensor_meta_info_init (&meta);
  meta.version = 0U;
  valid = gst_tensor_meta_info_validate (&meta);
  EXPECT_FALSE (valid);
}

/**
 * @brief Test for tensor meta info (validate meta with invalid meta).
 */
TEST (commonMetaInfo, validateInvalidParam04_n)
{
  GstTensorMetaInfo meta;
  gboolean valid;

  /* set valid meta */
  gst_tensor_meta_info_init (&meta);
  meta.type = _NNS_UINT8;
  meta.dimension[0] = 10;
  meta.format = _NNS_TENSOR_FORMAT_FLEXIBLE;
  meta.media_type = _NNS_VIDEO;
  valid = gst_tensor_meta_info_validate (&meta);
  EXPECT_TRUE (valid);

  /* invalid type */
  meta.type = _NNS_END;
  valid = gst_tensor_meta_info_validate (&meta);
  EXPECT_FALSE (valid);
  meta.type = _NNS_UINT8;

  /* invalid dimension */
  meta.dimension[0] = 0;
  valid = gst_tensor_meta_info_validate (&meta);
  EXPECT_FALSE (valid);
  meta.dimension[0] = 10;

  /* invalid format */
  meta.format = 100;
  valid = gst_tensor_meta_info_validate (&meta);
  EXPECT_FALSE (valid);
  meta.format = _NNS_TENSOR_FORMAT_FLEXIBLE;

  /* invalid media type */
  meta.media_type = _NNS_MEDIA_ANY;
  valid = gst_tensor_meta_info_validate (&meta);
  EXPECT_FALSE (valid);
}

/**
 * @brief Test for tensor meta info (a version this build cannot size is invalid).
 */
TEST (commonMetaInfo, validateUnknownVersion_n)
{
  GstTensorMetaInfo meta;

  gst_tensor_meta_info_init (&meta);
  meta.type = _NNS_UINT8;
  meta.dimension[0] = 10;
  meta.format = _NNS_TENSOR_FORMAT_FLEXIBLE;

  /* the version marker of a major version this build does not know */
  meta.version = 0xDE002000U;
  EXPECT_FALSE (gst_tensor_meta_info_validate (&meta));
  EXPECT_EQ (gst_tensor_meta_info_get_header_size (&meta), 0U);
  EXPECT_EQ (gst_tensor_meta_info_get_data_size (&meta), 0U);

  meta.version = 0xDE003000U;
  EXPECT_FALSE (gst_tensor_meta_info_validate (&meta));
  EXPECT_EQ (gst_tensor_meta_info_get_header_size (&meta), 0U);

  meta.version = 0xDE000000U;
  EXPECT_FALSE (gst_tensor_meta_info_validate (&meta));
  EXPECT_EQ (gst_tensor_meta_info_get_header_size (&meta), 0U);
}

/**
 * @brief Test for tensor meta info (any minor of the known major version is valid).
 */
TEST (commonMetaInfo, validateKnownVersion)
{
  GstTensorMetaInfo meta;

  gst_tensor_meta_info_init (&meta);
  meta.type = _NNS_UINT8;
  meta.dimension[0] = 10;
  meta.format = _NNS_TENSOR_FORMAT_FLEXIBLE;

  EXPECT_TRUE (gst_tensor_meta_info_validate (&meta));
  EXPECT_EQ (gst_tensor_meta_info_get_header_size (&meta), 128U);

  meta.version = 0xDE001001U;
  EXPECT_TRUE (gst_tensor_meta_info_validate (&meta));
  EXPECT_EQ (gst_tensor_meta_info_get_header_size (&meta), 128U);
}

/**
 * @brief Test for tensor meta info (data size of dense and sparse tensors).
 */
TEST (commonMetaInfo, dataSize)
{
  GstTensorMetaInfo meta;

  gst_tensor_meta_info_init (&meta);
  meta.type = _NNS_FLOAT32;
  meta.dimension[0] = 3U;
  meta.dimension[1] = 224U;
  meta.dimension[2] = 224U;
  meta.format = _NNS_TENSOR_FORMAT_FLEXIBLE;
  EXPECT_TRUE (gst_tensor_meta_info_validate (&meta));
  EXPECT_EQ (gst_tensor_meta_info_get_data_size (&meta), (gsize) 602112);

  meta.format = _NNS_TENSOR_FORMAT_SPARSE;
  meta.sparse_info.nnz = 10U;
  EXPECT_TRUE (gst_tensor_meta_info_validate (&meta));
  EXPECT_EQ (gst_tensor_meta_info_get_data_size (&meta), (gsize) 80);

  meta.sparse_info.nnz = 0U;
  EXPECT_TRUE (gst_tensor_meta_info_validate (&meta));
  EXPECT_EQ (gst_tensor_meta_info_get_data_size (&meta), 0U);
}

/**
 * @brief Test for tensor meta info (a dimension whose data size overflows).
 * @details A header declaring 3:64:64:65536:65536:65536:65536 used to report a
 *          data size of 0, so a header-only buffer matched the declared size.
 */
TEST (commonMetaInfo, dataSizeOverflow_n)
{
  GstTensorMetaInfo meta;
  uint32_t *header;
  gsize hsize;

  gst_tensor_meta_info_init (&meta);
  meta.type = _NNS_UINT8;
  meta.dimension[0] = 3U;
  meta.dimension[1] = 64U;
  meta.dimension[2] = 64U;
  meta.format = _NNS_TENSOR_FORMAT_FLEXIBLE;

  hsize = gst_tensor_meta_info_get_header_size (&meta);
  header = (uint32_t *) g_malloc0 (hsize);
  ASSERT_TRUE (gst_tensor_meta_info_update_header (&meta, header));
  EXPECT_TRUE (gst_tensor_meta_info_parse_header (&meta, header));

  /* dimension[3..6] of the v1 header */
  header[6] = header[7] = header[8] = header[9] = 65536U;
  EXPECT_FALSE (gst_tensor_meta_info_parse_header (&meta, header));
  EXPECT_FALSE (gst_tensor_meta_info_validate (&meta));
  EXPECT_EQ (gst_tensor_meta_info_get_data_size (&meta), 0U);

  g_free (header);
}

/**
 * @brief Test for tensor meta info (element count fits but the byte size overflows).
 */
TEST (commonMetaInfo, dataSizeTypeOverflow_n)
{
  GstTensorMetaInfo meta;

  if (sizeof (gulong) < 8 || sizeof (gsize) < 8)
    GTEST_SKIP () << "needs a 64-bit gulong and gsize";

  gst_tensor_meta_info_init (&meta);
  meta.type = _NNS_UINT8;
  meta.dimension[0] = 0x80000000U;
  meta.dimension[1] = 0x80000000U;
  meta.dimension[2] = 2U;
  meta.format = _NNS_TENSOR_FORMAT_FLEXIBLE;
  EXPECT_TRUE (gst_tensor_meta_info_validate (&meta));
  EXPECT_EQ ((guint64) gst_tensor_meta_info_get_data_size (&meta),
      G_GUINT64_CONSTANT (1) << 63);

  meta.type = _NNS_FLOAT64;
  EXPECT_FALSE (gst_tensor_meta_info_validate (&meta));
  EXPECT_EQ (gst_tensor_meta_info_get_data_size (&meta), 0U);
}

/**
 * @brief Test for tensor meta info (a sparse tensor whose dense byte size overflows).
 * @details A sparse tensor is sized by its elements, not by its dense form.
 */
TEST (commonMetaInfo, dataSizeSparseOverflowingDense)
{
  GstTensorMetaInfo meta;

  if (sizeof (gulong) < 8 || sizeof (gsize) < 8)
    GTEST_SKIP () << "needs a 64-bit gulong and gsize";

  gst_tensor_meta_info_init (&meta);
  meta.type = _NNS_FLOAT64;
  meta.dimension[0] = 0x80000000U;
  meta.dimension[1] = 0x80000000U;
  meta.dimension[2] = 2U;
  meta.format = _NNS_TENSOR_FORMAT_SPARSE;
  meta.sparse_info.nnz = 1U;
  EXPECT_TRUE (gst_tensor_meta_info_validate (&meta));
  EXPECT_EQ (gst_tensor_meta_info_get_data_size (&meta), (gsize) 12);

  meta.sparse_info.nnz = G_MAXUINT32;
  EXPECT_TRUE (gst_tensor_meta_info_validate (&meta));
  EXPECT_EQ ((guint64) gst_tensor_meta_info_get_data_size (&meta),
      G_GUINT64_CONSTANT (12) * G_MAXUINT32);
}

/**
 * @brief Test for tensor meta info (a sparse tensor whose dense form exceeds 4 GiB).
 * @details The dense size used to bound a sparse tensor, which refused it on 32-bit.
 */
TEST (commonMetaInfo, dataSizeSparseLargeDense)
{
  GstTensorMetaInfo meta;
  uint32_t *header;
  gsize hsize;

  gst_tensor_meta_info_init (&meta);
  meta.type = _NNS_FLOAT32;
  meta.dimension[0] = 4096U;
  meta.dimension[1] = 4096U;
  meta.dimension[2] = 64U;
  meta.format = _NNS_TENSOR_FORMAT_SPARSE;
  meta.sparse_info.nnz = 100U;
  EXPECT_TRUE (gst_tensor_meta_info_validate (&meta));
  EXPECT_EQ (gst_tensor_meta_info_get_data_size (&meta), (gsize) 800);

  hsize = gst_tensor_meta_info_get_header_size (&meta);
  header = (uint32_t *) g_malloc0 (hsize);
  ASSERT_TRUE (gst_tensor_meta_info_update_header (&meta, header));
  EXPECT_TRUE (gst_tensor_meta_info_parse_header (&meta, header));
  EXPECT_EQ (meta.sparse_info.nnz, 100U);
  EXPECT_EQ (gst_tensor_meta_info_get_data_size (&meta), (gsize) 800);
  g_free (header);

  /* the dense form of 2^32 bytes fits a 64-bit gsize only */
  meta.format = _NNS_TENSOR_FORMAT_FLEXIBLE;
  EXPECT_EQ (gst_tensor_meta_info_validate (&meta), sizeof (gsize) > 4);
}

/**
 * @brief Test for tensor meta info (a sparse tensor without data or with an overflowing size).
 */
TEST (commonMetaInfo, dataSizeSparse_n)
{
  GstTensorMetaInfo meta;

  gst_tensor_meta_info_init (&meta);
  meta.type = _NNS_FLOAT64;
  meta.dimension[0] = 10U;
  meta.format = _NNS_TENSOR_FORMAT_SPARSE;

  /* 12 bytes for each of 2^32 - 1 elements overflow a 32-bit gsize */
  if (sizeof (gsize) == 4) {
    meta.sparse_info.nnz = G_MAXUINT32;
    EXPECT_FALSE (gst_tensor_meta_info_validate (&meta));
    EXPECT_EQ (gst_tensor_meta_info_get_data_size (&meta), 0U);
  }

  /* a sparse tensor still needs a dimension and a type */
  meta.sparse_info.nnz = 1U;
  meta.dimension[0] = 0U;
  EXPECT_FALSE (gst_tensor_meta_info_validate (&meta));
  EXPECT_EQ (gst_tensor_meta_info_get_data_size (&meta), 0U);

  meta.dimension[0] = 10U;
  meta.type = _NNS_END;
  EXPECT_FALSE (gst_tensor_meta_info_validate (&meta));
  EXPECT_EQ (gst_tensor_meta_info_get_data_size (&meta), 0U);

  /* the element count of the dense form must still be countable */
  meta.type = _NNS_FLOAT64;
  meta.dimension[0] = meta.dimension[1] = meta.dimension[2] = 65536U;
  meta.dimension[3] = meta.dimension[4] = 65536U;
  EXPECT_FALSE (gst_tensor_meta_info_validate (&meta));
  EXPECT_EQ (gst_tensor_meta_info_get_data_size (&meta), 0U);
}

/**
 * @brief Test for tensor meta info (parsing a header of an unknown version fails).
 */
TEST (commonMetaInfo, parseHeaderUnknownVersion_n)
{
  GstTensorMetaInfo meta;
  uint32_t *header;
  gsize hsize;

  gst_tensor_meta_info_init (&meta);
  meta.type = _NNS_UINT8;
  meta.dimension[0] = 16;
  meta.format = _NNS_TENSOR_FORMAT_FLEXIBLE;

  hsize = gst_tensor_meta_info_get_header_size (&meta);
  header = (uint32_t *) g_malloc0 (hsize);
  ASSERT_TRUE (gst_tensor_meta_info_update_header (&meta, header));
  EXPECT_TRUE (gst_tensor_meta_info_parse_header (&meta, header));

  header[1] = 0xDE002000U;
  EXPECT_FALSE (gst_tensor_meta_info_parse_header (&meta, header));

  g_free (header);
}

/**
 * @brief Test for tensor meta info (a header of an odd major version other than 1 is refused).
 * @details The major version used to be tested with a bitwise and, which took
 *          every odd major version for version 1.
 */
TEST (commonMetaInfo, parseHeaderOddMajorVersion_n)
{
  const uint32_t versions[] = { 0xDE003000U, 0xDE005000U, 0xDE005001U, 0xDEFFF000U };
  GstTensorMetaInfo meta;
  uint32_t *header;
  guint i, major, minor;

  gst_tensor_meta_info_init (&meta);
  meta.type = _NNS_UINT8;
  meta.dimension[0] = 16;
  meta.format = _NNS_TENSOR_FORMAT_FLEXIBLE;

  header = (uint32_t *) g_malloc0 (gst_tensor_meta_info_get_header_size (&meta));
  ASSERT_TRUE (gst_tensor_meta_info_update_header (&meta, header));

  for (i = 0; i < G_N_ELEMENTS (versions); i++) {
    SCOPED_TRACE (versions[i]);
    header[1] = versions[i];
    EXPECT_FALSE (gst_tensor_meta_info_parse_header (&meta, header));
    EXPECT_TRUE (gst_tensor_meta_info_get_version (&meta, &major, &minor));
    EXPECT_EQ (major, (versions[i] >> 12) & 0xFFFU);
    EXPECT_EQ (minor, versions[i] & 0xFFFU);
    EXPECT_EQ (gst_tensor_meta_info_get_header_size (&meta), 0U);
    EXPECT_EQ (gst_tensor_meta_info_get_data_size (&meta), 0U);
  }

  g_free (header);
}

/**
 * @brief Test for tensor meta info (a header of another minor version of 1 is accepted).
 */
TEST (commonMetaInfo, parseHeaderMinorVersion)
{
  GstTensorMetaInfo meta;
  uint32_t *header;
  guint major, minor;

  gst_tensor_meta_info_init (&meta);
  meta.type = _NNS_UINT8;
  meta.dimension[0] = 16;
  meta.format = _NNS_TENSOR_FORMAT_FLEXIBLE;

  header = (uint32_t *) g_malloc0 (gst_tensor_meta_info_get_header_size (&meta));
  ASSERT_TRUE (gst_tensor_meta_info_update_header (&meta, header));

  header[1] = 0xDE001001U;
  EXPECT_TRUE (gst_tensor_meta_info_parse_header (&meta, header));
  EXPECT_TRUE (gst_tensor_meta_info_get_version (&meta, &major, &minor));
  EXPECT_EQ (major, 1U);
  EXPECT_EQ (minor, 1U);
  EXPECT_EQ (gst_tensor_meta_info_get_header_size (&meta), 128U);
  EXPECT_EQ (gst_tensor_meta_info_get_data_size (&meta), (gsize) 16);

  g_free (header);
}

/**
 * @brief Test for tensor meta info (each field comes from its fixed word of a version 1 header).
 * @details The words are written by position, not through GstTensorMetaInfo,
 *          so a change of the structure cannot move the wire format unnoticed.
 */
TEST (commonMetaInfo, parseHeaderWireLayout)
{
  uint32_t header[32] = { 0 };
  GstTensorMetaInfo meta;
  guint i;

  gst_tensor_meta_info_init (&meta);
  ASSERT_EQ (gst_tensor_meta_info_get_header_size (&meta), sizeof (header));

  header[0] = meta.magic;
  header[1] = meta.version;
  header[2] = _NNS_INT16;
  for (i = 0; i < NNS_TENSOR_RANK_LIMIT; i++)
    header[3 + i] = 1;
  header[3] = 3;
  header[5] = 2;
  header[18] = 5;
  header[19] = _NNS_TENSOR_FORMAT_SPARSE;
  header[20] = _NNS_OCTET;
  header[21] = 7;
  header[22] = 9;

  ASSERT_TRUE (gst_tensor_meta_info_parse_header (&meta, header));
  EXPECT_EQ (meta.type, (uint32_t) _NNS_INT16);
  for (i = 0; i < NNS_TENSOR_RANK_LIMIT; i++) {
    SCOPED_TRACE (i);
    EXPECT_EQ (meta.dimension[i], header[3 + i]);
  }
  EXPECT_EQ (meta.format, (uint32_t) _NNS_TENSOR_FORMAT_SPARSE);
  EXPECT_EQ (meta.media_type, (uint32_t) _NNS_OCTET);
  EXPECT_EQ (meta.sparse_info.nnz, 7U);

  /* The other formats do not take word 21. */
  header[19] = _NNS_TENSOR_FORMAT_FLEXIBLE;
  ASSERT_TRUE (gst_tensor_meta_info_parse_header (&meta, header));
  EXPECT_EQ (meta.format, (uint32_t) _NNS_TENSOR_FORMAT_FLEXIBLE);
  EXPECT_EQ (meta.sparse_info.nnz, 0U);
}

/**
 * @brief Exercise wire headers at each non-word-aligned byte offset.
 */
class MetaHeaderAlignment : public ::testing::TestWithParam<guint>
{
  protected:
  GstTensorMetaInfo meta;
  guint8 *storage;
  guint8 *header;
  gsize hsize;

  /** @brief Create a valid wire header at the selected byte offset. */
  void SetUp () override
  {
    gst_tensor_meta_info_init (&meta);
    meta.type = _NNS_UINT8;
    meta.dimension[0] = 9;
    meta.dimension[1] = 3;
    meta.format = _NNS_TENSOR_FORMAT_FLEXIBLE;
    hsize = gst_tensor_meta_info_get_header_size (&meta);
    storage = (guint8 *) g_malloc (hsize + GetParam () + 1);
    memset (storage, 0xa5, hsize + GetParam () + 1);
    header = storage + GetParam ();
    ASSERT_TRUE (gst_tensor_meta_info_update_header (&meta, header));
  }

  /** @brief Check the surrounding sentinels and release the wire storage. */
  void TearDown () override
  {
    for (guint i = 0; i < GetParam (); i++) {
      EXPECT_EQ (storage[i], 0xa5);
    }
    EXPECT_EQ (header[hsize], 0xa5);
    g_free (storage);
  }

  /** @brief Change a wire word without an unaligned store in the test itself. */
  void setWord (guint index, uint32_t value)
  {
    memcpy (header + index * sizeof (value), &value, sizeof (value));
  }

  /** @brief Check the parse result and all metadata fields of a valid header. */
  void expectParsed (bool valid)
  {
    GstTensorMetaInfo parsed;
    ASSERT_EQ (gst_tensor_meta_info_parse_header (&parsed, header), valid);
    if (valid) {
      EXPECT_EQ (parsed.magic, meta.magic);
      EXPECT_EQ (parsed.version, meta.version);
      EXPECT_EQ (parsed.type, meta.type);
      EXPECT_EQ (parsed.format, meta.format);
      EXPECT_EQ (parsed.media_type, meta.media_type);
      EXPECT_EQ (memcmp (parsed.dimension, meta.dimension, sizeof (meta.dimension)), 0);
      if (meta.format == _NNS_TENSOR_FORMAT_SPARSE) {
        EXPECT_EQ (parsed.sparse_info.nnz, meta.sparse_info.nnz);
      }
    }
  }
};

/** @brief A dense header can start at any byte offset. */
TEST_P (MetaHeaderAlignment, flexible)
{
  expectParsed (true);
}

/** @brief The sparse nnz field has the same alignment requirement as the prefix. */
TEST_P (MetaHeaderAlignment, sparse)
{
  meta.format = _NNS_TENSOR_FORMAT_SPARSE;
  meta.sparse_info.nnz = 3;
  ASSERT_TRUE (gst_tensor_meta_info_update_header (&meta, header));
  expectParsed (true);
}

/** @brief A GstMemory may expose a header at a non-word-aligned offset. */
TEST_P (MetaHeaderAlignment, memory)
{
  GstTensorMetaInfo parsed;
  GstMemory *memory = gst_memory_new_wrapped (GST_MEMORY_FLAG_READONLY, storage,
      hsize + GetParam () + 1, GetParam (), hsize, NULL, NULL);
  ASSERT_NE (memory, nullptr);
  EXPECT_TRUE (gst_tensor_meta_info_parse_memory (&parsed, memory));
  EXPECT_EQ (parsed.type, meta.type);
  EXPECT_EQ (memcmp (parsed.dimension, meta.dimension, sizeof (meta.dimension)), 0);
  gst_memory_unref (memory);
}

/** @brief A non-aligned invalid magic must be rejected without a word load. */
TEST_P (MetaHeaderAlignment, invalidMagic_n)
{
  setWord (0, 0);
  expectParsed (false);
}

/** @brief An unknown major version remains invalid at every offset. */
TEST_P (MetaHeaderAlignment, invalidVersion_n)
{
  setWord (1, 0xDE002000U);
  expectParsed (false);
}

/** @brief An invalid element type remains invalid at every offset. */
TEST_P (MetaHeaderAlignment, invalidType_n)
{
  setWord (2, _NNS_END);
  expectParsed (false);
}

/** @brief A zero first dimension remains invalid at every offset. */
TEST_P (MetaHeaderAlignment, invalidDimension_n)
{
  setWord (3, 0);
  expectParsed (false);
}

/** @brief An invalid tensor format remains invalid at every offset. */
TEST_P (MetaHeaderAlignment, invalidFormat_n)
{
  setWord (19, _NNS_TENSOR_FORMAT_END);
  expectParsed (false);
}

/** @brief An invalid media type remains invalid at every offset. */
TEST_P (MetaHeaderAlignment, invalidMediaType_n)
{
  setWord (20, _NNS_TENSOR + 1);
  expectParsed (false);
}

/** @brief The memory wrapper must not bypass header validation. */
TEST_P (MetaHeaderAlignment, invalidMemory_n)
{
  GstTensorMetaInfo parsed;
  setWord (2, _NNS_END);
  GstMemory *memory = gst_memory_new_wrapped (GST_MEMORY_FLAG_READONLY, storage,
      hsize + GetParam () + 1, GetParam (), hsize, NULL, NULL);
  ASSERT_NE (memory, nullptr);
  EXPECT_FALSE (gst_tensor_meta_info_parse_memory (&parsed, memory));
  gst_memory_unref (memory);
}

INSTANTIATE_TEST_SUITE_P (Offsets, MetaHeaderAlignment, ::testing::Values (1U, 2U, 3U));

/**
 * @brief Test for tensor meta info (update header with invalid param).
 */
TEST (commonMetaInfo, updateHeaderInvalidParam_n)
{
  GstTensorMetaInfo meta;
  gpointer header;
  gsize hsize;
  gboolean ret;

  gst_tensor_meta_info_init (&meta);
  hsize = gst_tensor_meta_info_get_header_size (&meta);
  header = g_malloc0 (hsize);

  ret = gst_tensor_meta_info_update_header (NULL, header);
  EXPECT_FALSE (ret);

  ret = gst_tensor_meta_info_update_header (&meta, NULL);
  EXPECT_FALSE (ret);

  g_free (header);
}

/**
 * @brief Test for tensor meta info (parse header with invalid param).
 */
TEST (commonMetaInfo, parseHeaderInvalidParam_n)
{
  GstTensorMetaInfo meta;
  gpointer header;
  gsize hsize;
  gboolean ret;

  gst_tensor_meta_info_init (&meta);
  hsize = gst_tensor_meta_info_get_header_size (&meta);
  header = g_malloc0 (hsize);

  ret = gst_tensor_meta_info_parse_header (NULL, header);
  EXPECT_FALSE (ret);

  ret = gst_tensor_meta_info_parse_header (&meta, NULL);
  EXPECT_FALSE (ret);

  g_free (header);
}

/**
 * @brief Test for tensor meta info (parse memory with invalid param).
 */
TEST (commonMetaInfo, parseMemInvalidParam_n)
{
  GstTensorMetaInfo meta;
  GstMemory *mem;
  gsize hsize;
  gboolean ret;

  gst_tensor_meta_info_init (&meta);
  hsize = gst_tensor_meta_info_get_header_size (&meta);
  mem = gst_allocator_alloc (NULL, hsize, NULL);

  ret = gst_tensor_meta_info_parse_memory (NULL, mem);
  EXPECT_FALSE (ret);

  ret = gst_tensor_meta_info_parse_memory (&meta, NULL);
  EXPECT_FALSE (ret);

  gst_memory_unref (mem);
}

/**
 * @brief Test for tensor meta info (parse memory with invalid memory size).
 */
TEST (commonMetaInfo, parseMemInvalidSize_n)
{
  GstTensorMetaInfo meta;
  GstMemory *mem;
  gsize hsize;
  gboolean ret;

  gst_tensor_meta_info_init (&meta);
  hsize = gst_tensor_meta_info_get_header_size (&meta) / 2;
  mem = gst_allocator_alloc (NULL, hsize, NULL);

  ret = gst_tensor_meta_info_parse_memory (&meta, mem);
  EXPECT_FALSE (ret);

  gst_memory_unref (mem);
}

/**
 * @brief Test for tensor meta info (append header to memory).
 */
TEST (commonMetaInfo, appendHeader)
{
  GstTensorMetaInfo meta1, meta2;
  GstMemory *result, *data;
  gsize hsize, msize;
  gboolean ret;

  gst_tensor_meta_info_init (&meta1);
  meta1.type = _NNS_INT16;
  meta1.format = _NNS_TENSOR_FORMAT_FLEXIBLE;
  meta1.media_type = _NNS_OCTET;
  meta1.dimension[0] = 300U;
  meta1.dimension[1] = 1U;

  hsize = gst_tensor_meta_info_get_header_size (&meta1);
  data = gst_allocator_alloc (NULL, 300, NULL);

  result = gst_tensor_meta_info_append_header (&meta1, data);
  EXPECT_TRUE (result != NULL);

  msize = gst_memory_get_sizes (result, NULL, NULL);
  EXPECT_EQ (msize, hsize + 300U);

  ret = gst_tensor_meta_info_parse_memory (&meta2, result);
  EXPECT_TRUE (ret);

  EXPECT_EQ (meta1.version, meta2.version);
  EXPECT_EQ (meta2.type, _NNS_INT16);
  EXPECT_EQ (meta2.format, _NNS_TENSOR_FORMAT_FLEXIBLE);
  EXPECT_EQ ((media_type) meta2.media_type, _NNS_OCTET);
  EXPECT_EQ (meta2.dimension[0], 300U);
  EXPECT_EQ (meta2.dimension[1], 1U);

  gst_memory_unref (data);
  gst_memory_unref (result);
}

/**
 * @brief Test for tensor meta info (append header to memory with invalid param).
 */
TEST (commonMetaInfo, appendHeaderInvalidParam_n)
{
  GstTensorMetaInfo meta;
  GstMemory *result, *data;

  gst_tensor_meta_info_init (&meta);
  data = gst_allocator_alloc (NULL, 300, NULL);

  result = gst_tensor_meta_info_append_header (NULL, data);
  EXPECT_FALSE (result != NULL);

  result = gst_tensor_meta_info_append_header (&meta, NULL);
  EXPECT_FALSE (result != NULL);

  gst_memory_unref (data);
}

/**
 * @brief Test for tensor meta info (convert meta).
 */
TEST (commonMetaInfo, convertMeta)
{
  GstTensorMetaInfo meta;
  GstTensorInfo info1, info2;
  gboolean ret;

  gst_tensor_info_init (&info1);
  info1.type = _NNS_INT16;
  gst_tensor_parse_dimension ("300:1", info1.dimension);

  ret = gst_tensor_info_convert_to_meta (&info1, &meta);
  EXPECT_TRUE (ret);

  gst_tensor_info_init (&info2);
  ret = gst_tensor_meta_info_convert (&meta, &info2);
  EXPECT_TRUE (ret);

  EXPECT_EQ (info2.type, _NNS_INT16);
  EXPECT_EQ (info2.dimension[0], 300U);
  EXPECT_EQ (info2.dimension[1], 1U);
}

/**
 * @brief Test for tensor meta info (convert gst-info with invalid param).
 */
TEST (commonMetaInfo, convertMetaInvalidParam01_n)
{
  GstTensorMetaInfo meta;
  GstTensorInfo info;
  gboolean ret;

  gst_tensor_info_init (&info);
  info.type = _NNS_UINT16;
  gst_tensor_parse_dimension ("100:1", info.dimension);

  ret = gst_tensor_info_convert_to_meta (NULL, &meta);
  EXPECT_FALSE (ret);

  ret = gst_tensor_info_convert_to_meta (&info, NULL);
  EXPECT_FALSE (ret);
}

/**
 * @brief Test for tensor meta info (convert meta with invalid param).
 */
TEST (commonMetaInfo, convertMetaInvalidParam02_n)
{
  GstTensorMetaInfo meta;
  GstTensorInfo info;
  gboolean ret;

  gst_tensor_meta_info_init (&meta);
  meta.type = _NNS_UINT16;
  meta.format = _NNS_TENSOR_FORMAT_STATIC;
  gst_tensor_parse_dimension ("100:1", meta.dimension);

  ret = gst_tensor_meta_info_convert (NULL, &info);
  EXPECT_FALSE (ret);

  ret = gst_tensor_meta_info_convert (&meta, NULL);
  EXPECT_FALSE (ret);
}

/**
 * @brief Test for aggregation utils (clear data).
 */
TEST (commonAggregationUtil, clearData)
{
  const gint64 key1 = 0;
  const gint64 key2 = 100;
  GHashTable *table;

  table = gst_tensor_aggregation_init ();

  EXPECT_TRUE (gst_tensor_aggregation_get_adapter (table, key1) != NULL);
  EXPECT_TRUE (gst_tensor_aggregation_get_adapter (table, key2) != NULL);

  gst_adapter_push (gst_tensor_aggregation_get_adapter (table, key1),
      gst_buffer_new_allocate (NULL, 1024U, 0));
  gst_adapter_push (gst_tensor_aggregation_get_adapter (table, key2),
      gst_buffer_new_allocate (NULL, 512U, 0));
  gst_adapter_push (gst_tensor_aggregation_get_adapter (table, key1),
      gst_buffer_new_allocate (NULL, 100U, 0));

  EXPECT_EQ (gst_adapter_available (gst_tensor_aggregation_get_adapter (table, key1)), 1124U);
  EXPECT_EQ (gst_adapter_available (gst_tensor_aggregation_get_adapter (table, key2)), 512U);

  gst_tensor_aggregation_clear (table, key2);
  EXPECT_EQ (gst_adapter_available (gst_tensor_aggregation_get_adapter (table, key2)), 0U);
  gst_adapter_push (gst_tensor_aggregation_get_adapter (table, key2),
      gst_buffer_new_allocate (NULL, 200U, 0));
  EXPECT_EQ (gst_adapter_available (gst_tensor_aggregation_get_adapter (table, key2)), 200U);

  gst_tensor_aggregation_clear_all (table);
  EXPECT_EQ (gst_adapter_available (gst_tensor_aggregation_get_adapter (table, key1)), 0U);
  EXPECT_EQ (gst_adapter_available (gst_tensor_aggregation_get_adapter (table, key2)), 0U);

  g_hash_table_destroy (table);
}

/**
 * @brief Test for aggregation utils (null param).
 */
TEST (commonAggregationUtil, nullParam_n)
{
  GstAdapter *adapter;

  adapter = gst_tensor_aggregation_get_adapter (NULL, 0);
  EXPECT_FALSE (adapter != NULL);
}

/**
 * @brief Test for aggregation utils (a negative key is a key like any other).
 */
TEST (commonAggregationUtil, negativeKey)
{
  const gint64 key = -1;
  GHashTable *table;
  GstAdapter *adapter;

  table = gst_tensor_aggregation_init ();

  adapter = gst_tensor_aggregation_get_adapter (table, key);
  ASSERT_TRUE (adapter != NULL);
  EXPECT_TRUE (adapter != gst_tensor_aggregation_get_adapter (table, 0));
  EXPECT_TRUE (adapter == gst_tensor_aggregation_get_adapter (table, key));

  gst_adapter_push (adapter, gst_buffer_new_allocate (NULL, 16U, 0));
  EXPECT_EQ (gst_adapter_available (gst_tensor_aggregation_get_adapter (table, key)), 16U);

  gst_tensor_aggregation_clear (table, key);
  EXPECT_EQ (gst_adapter_available (gst_tensor_aggregation_get_adapter (table, key)), 0U);

  g_hash_table_destroy (table);
}

/**
 * @brief Test for aggregation utils (a full table releases the adapters holding no data).
 */
TEST (commonAggregationUtil, evictEmpty)
{
  const gint64 key_default = 0;
  const gint64 key_used = 1;
  gint64 key;
  GHashTable *table;

  table = gst_tensor_aggregation_init ();

  for (key = 1; key < NNS_TENSOR_AGGREGATION_MAX; key++)
    EXPECT_TRUE (gst_tensor_aggregation_get_adapter (table, key) != NULL);
  EXPECT_EQ (g_hash_table_size (table), NNS_TENSOR_AGGREGATION_MAX);

  gst_adapter_push (gst_tensor_aggregation_get_adapter (table, key_used),
      gst_buffer_new_allocate (NULL, 10U, 0));

  /* The table is full, a new key drops every empty adapter but the default one. */
  key = NNS_TENSOR_AGGREGATION_MAX;
  EXPECT_TRUE (gst_tensor_aggregation_get_adapter (table, key) != NULL);
  EXPECT_EQ (g_hash_table_size (table), 3U);
  EXPECT_TRUE (g_hash_table_contains (table, &key_default));
  EXPECT_TRUE (g_hash_table_contains (table, &key));
  EXPECT_EQ (gst_adapter_available (gst_tensor_aggregation_get_adapter (table, key_used)), 10U);

  g_hash_table_destroy (table);
}

/**
 * @brief Test for aggregation utils (a full table with no empty adapter releases the least recently used one).
 */
TEST (commonAggregationUtil, evictLeastRecentlyUsed)
{
  const gint64 key_default = 0;
  const gint64 key_first = 1;
  const gint64 key_second = 2;
  gint64 key;
  GHashTable *table;

  table = gst_tensor_aggregation_init ();

  for (key = 0; key < NNS_TENSOR_AGGREGATION_MAX; key++) {
    gst_adapter_push (gst_tensor_aggregation_get_adapter (table, key),
        gst_buffer_new_allocate (NULL, 10U, 0));
  }
  EXPECT_EQ (g_hash_table_size (table), NNS_TENSOR_AGGREGATION_MAX);

  /* The first key is used again, the second one becomes the oldest. */
  gst_adapter_push (gst_tensor_aggregation_get_adapter (table, key_first),
      gst_buffer_new_allocate (NULL, 10U, 0));

  key = NNS_TENSOR_AGGREGATION_MAX;
  EXPECT_TRUE (gst_tensor_aggregation_get_adapter (table, key) != NULL);
  EXPECT_EQ (g_hash_table_size (table), NNS_TENSOR_AGGREGATION_MAX);
  EXPECT_TRUE (g_hash_table_contains (table, &key));
  EXPECT_FALSE (g_hash_table_contains (table, &key_second));
  EXPECT_EQ (gst_adapter_available (gst_tensor_aggregation_get_adapter (table, key_first)), 20U);
  EXPECT_EQ (gst_adapter_available (gst_tensor_aggregation_get_adapter (table, key_default)), 10U);

  g_hash_table_destroy (table);
}

/**
 * @brief Count the warning and info messages of the default log domain.
 */
static void
_aggregation_count_log (const gchar *log_domain, GLogLevelFlags log_level,
    const gchar *message, gpointer user_data)
{
  (*((guint *) user_data))++;
}

/**
 * @brief Test for aggregation utils (the number of adapters is bounded for any number of keys).
 */
TEST (commonAggregationUtil, evictBound)
{
  gint64 key;
  GHashTable *table;
  guint log_count = 0;
  guint handler;
  GLogLevelFlags fatal_mask;

  handler = g_log_set_handler (NULL,
      (GLogLevelFlags) (G_LOG_LEVEL_WARNING | G_LOG_LEVEL_INFO | G_LOG_FLAG_FATAL | G_LOG_FLAG_RECURSION),
      _aggregation_count_log, &log_count);
  fatal_mask = g_log_set_always_fatal ((GLogLevelFlags) G_LOG_FATAL_MASK);
  g_log (NULL, G_LOG_LEVEL_WARNING, "probe of the log handler");
  g_log (NULL, G_LOG_LEVEL_INFO, "probe of the log handler");
  g_log_set_always_fatal (fatal_mask);
  EXPECT_EQ (log_count, 2U);
  log_count = 0;

  table = gst_tensor_aggregation_init ();

  for (key = 1; key < 4 * NNS_TENSOR_AGGREGATION_MAX; key++) {
    gst_adapter_push (gst_tensor_aggregation_get_adapter (table, key),
        gst_buffer_new_allocate (NULL, 10U, 0));
    EXPECT_LE (g_hash_table_size (table), NNS_TENSOR_AGGREGATION_MAX);
  }

  g_log_remove_handler (NULL, handler);

#ifndef __TIZEN__
  /* 3072 drops, logged at drops 1, 2, 4, ..., 2048. */
  EXPECT_EQ (log_count, 12U);
#endif

  /* The default adapter has never been used and is still there. */
  key = 0;
  EXPECT_TRUE (g_hash_table_contains (table, &key));

  g_hash_table_destroy (table);
}

/**
 * @brief Test for aggregation utils (clear with null table and unknown key).
 */
TEST (commonAggregationUtil, clearInvalidParam_n)
{
  const gint64 key = 100;
  GHashTable *table;

  gst_tensor_aggregation_clear (NULL, 0);

  table = gst_tensor_aggregation_init ();

  gst_tensor_aggregation_clear (table, key);
  EXPECT_EQ (g_hash_table_size (table), 1U);
  EXPECT_FALSE (g_hash_table_contains (table, &key));

  g_hash_table_destroy (table);
}

/**
 * @brief Create null files
 */
static gchar *
create_null_file (const gchar *dir, const gchar *file)
{
  gchar *fullpath = g_build_path ("/", dir, file, NULL);
  FILE *fp = g_fopen (fullpath, "w");

  if (fp) {
    fclose (fp);
  } else {
    g_clear_pointer (&fullpath, g_free);
  }

  return fullpath;
}

/**
 * @brief Check string custom conf
 */
static gboolean
check_custom_conf (const gchar *group, const gchar *key, const gchar *expected)
{
  gchar *str = nnsconf_get_custom_value_string (group, key);
  gboolean ret = (0 == g_strcmp0 (str, expected));

  g_free (str);
  return ret;
}

/**
 * @brief Test custom configurations
 */
TEST (confCustom, envStr01)
{
  gchar *fullpath = g_build_path ("/", g_get_tmp_dir (), "nns-tizen-XXXXXX", NULL);
  gchar *dir = g_mkdtemp (fullpath);
  gchar *filename = g_build_path ("/", dir, "nnstreamer.ini", NULL);
  gchar *dirf = g_build_path ("/", dir, "filters", NULL);
  gchar *dircf = g_build_path ("/", dir, "custom", NULL);
  gchar *dird = g_build_path ("/", dir, "decoders", NULL);

  EXPECT_EQ (g_mkdir (dirf, 0755), 0);
  EXPECT_EQ (g_mkdir (dircf, 0755), 0);
  EXPECT_EQ (g_mkdir (dird, 0755), 0);

  FILE *fp = g_fopen (filename, "w");
  const gchar *fn;
  const gchar *base_confenv;
  gchar *confenv;

  ASSERT_TRUE (fp != NULL);

  base_confenv = g_getenv ("NNSTREAMER_CONF");
  confenv = (base_confenv != NULL) ? g_strdup (base_confenv) : NULL;

  g_fprintf (fp, "[common]\n");
  g_fprintf (fp, "enable_envvar=True\n");
  g_fprintf (fp, "[filter]\n");
  g_fprintf (fp, "filters=%s\n", dirf);
  g_fprintf (fp, "customfilters=%s\n", dircf);
  g_fprintf (fp, "[decoder]\n");
  g_fprintf (fp, "decoders=%s\n", dird);
  g_fprintf (fp, "[customX]\n");
  g_fprintf (fp, "abc=OFF\n");
  g_fprintf (fp, "def=on\n");
  g_fprintf (fp, "ghi=TRUE\n");
  g_fprintf (fp, "n01=fAlSe\n");
  g_fprintf (fp, "n02=yeah\n");
  g_fprintf (fp, "n03=NAH\n");
  g_fprintf (fp, "n04=1\n");
  g_fprintf (fp, "n05=0\n");
  g_fprintf (fp, "mzx=whatsoever\n");
  g_fprintf (fp, "[customY]\n");
  g_fprintf (fp, "mzx=dunno\n");
  g_fprintf (fp, "[customZ]\n");
  g_fprintf (fp, "mzx=wth\n");
  g_fprintf (fp, "n05=1\n");

  fclose (fp);

  gchar *f1 = create_null_file (
      dirf, "libnnstreamer_filter_fantastic" NNSTREAMER_SO_FILE_EXTENSION);
  gchar *f2 = create_null_file (
      dirf, "libnnstreamer_filter_neuralnetwork" NNSTREAMER_SO_FILE_EXTENSION);
  gchar *f3 = create_null_file (dird, "libnnstreamer_decoder_omg" NNSTREAMER_SO_FILE_EXTENSION);
  gchar *f4 = create_null_file (
      dird, "libnnstreamer_decoder_wthisgoingon" NNSTREAMER_SO_FILE_EXTENSION);
  gchar *f5 = create_null_file (dircf, "custom_mechanism" NNSTREAMER_SO_FILE_EXTENSION);
  gchar *f6 = create_null_file (dircf, "fastfaster" NNSTREAMER_SO_FILE_EXTENSION);

  EXPECT_TRUE (g_setenv ("NNSTREAMER_CONF", filename, TRUE));
  EXPECT_TRUE (nnsconf_loadconf (TRUE));

  fn = nnsconf_get_fullpath ("fantastic", NNSCONF_PATH_FILTERS);
  EXPECT_STREQ (fn, f1);
  fn = nnsconf_get_fullpath ("neuralnetwork", NNSCONF_PATH_FILTERS);
  EXPECT_STREQ (fn, f2);
  fn = nnsconf_get_fullpath ("notfound", NNSCONF_PATH_FILTERS);
  EXPECT_STREQ (fn, NULL);
  fn = nnsconf_get_fullpath ("omg", NNSCONF_PATH_DECODERS);
  EXPECT_STREQ (fn, f3);
  fn = nnsconf_get_fullpath ("wthisgoingon", NNSCONF_PATH_DECODERS);
  EXPECT_STREQ (fn, f4);
  fn = nnsconf_get_fullpath ("notfound", NNSCONF_PATH_DECODERS);
  EXPECT_STREQ (fn, NULL);
  fn = nnsconf_get_fullpath ("custom_mechanism", NNSCONF_PATH_CUSTOM_FILTERS);
  EXPECT_STREQ (fn, f5);
  fn = nnsconf_get_fullpath ("fastfaster", NNSCONF_PATH_CUSTOM_FILTERS);
  EXPECT_STREQ (fn, f6);
  fn = nnsconf_get_fullpath ("notfound", NNSCONF_PATH_CUSTOM_FILTERS);
  EXPECT_STREQ (fn, NULL);

  EXPECT_TRUE (check_custom_conf ("customX", "abc", "OFF"));
  EXPECT_FALSE (nnsconf_get_custom_value_bool ("customX", "abc", TRUE));
  EXPECT_FALSE (nnsconf_get_custom_value_bool ("customX", "abc", FALSE));
  EXPECT_TRUE (check_custom_conf ("customX", "def", "on"));
  EXPECT_TRUE (nnsconf_get_custom_value_bool ("customX", "def", FALSE));
  EXPECT_TRUE (nnsconf_get_custom_value_bool ("customX", "def", TRUE));
  EXPECT_TRUE (check_custom_conf ("customX", "ghi", "TRUE"));
  EXPECT_TRUE (nnsconf_get_custom_value_bool ("customX", "ghi", FALSE));
  EXPECT_TRUE (nnsconf_get_custom_value_bool ("customX", "ghi", TRUE));
  EXPECT_TRUE (check_custom_conf ("customX", "n02", "yeah"));
  EXPECT_TRUE (nnsconf_get_custom_value_bool ("customX", "n02", FALSE));
  EXPECT_TRUE (nnsconf_get_custom_value_bool ("customX", "n02", TRUE));
  EXPECT_TRUE (check_custom_conf ("customX", "n03", "NAH"));
  EXPECT_FALSE (nnsconf_get_custom_value_bool ("customX", "n03", FALSE));
  EXPECT_FALSE (nnsconf_get_custom_value_bool ("customX", "n03", TRUE));
  EXPECT_TRUE (check_custom_conf ("customX", "n04", "1"));
  EXPECT_TRUE (nnsconf_get_custom_value_bool ("customX", "n04", FALSE));
  EXPECT_TRUE (nnsconf_get_custom_value_bool ("customX", "n04", TRUE));
  EXPECT_TRUE (check_custom_conf ("customX", "n05", "0"));
  EXPECT_FALSE (nnsconf_get_custom_value_bool ("customX", "n05", FALSE));
  EXPECT_FALSE (nnsconf_get_custom_value_bool ("customX", "n05", TRUE));
  EXPECT_TRUE (check_custom_conf ("customX", "mzx", "whatsoever"));
  EXPECT_FALSE (nnsconf_get_custom_value_bool ("customX", "mzx", FALSE));
  EXPECT_TRUE (nnsconf_get_custom_value_bool ("customX", "mzx", TRUE));
  EXPECT_TRUE (check_custom_conf ("customY", "mzx", "dunno"));
  EXPECT_FALSE (nnsconf_get_custom_value_bool ("customY", "mzx", FALSE));
  EXPECT_TRUE (nnsconf_get_custom_value_bool ("customY", "mzx", TRUE));
  EXPECT_TRUE (check_custom_conf ("customZ", "mzx", "wth"));
  EXPECT_FALSE (nnsconf_get_custom_value_bool ("customZ", "mzx", FALSE));
  EXPECT_TRUE (nnsconf_get_custom_value_bool ("customZ", "mzx", TRUE));
  EXPECT_TRUE (check_custom_conf ("customZ", "n05", "1"));
  EXPECT_TRUE (nnsconf_get_custom_value_bool ("customZ", "n05", FALSE));
  EXPECT_TRUE (nnsconf_get_custom_value_bool ("customZ", "n05", TRUE));
  EXPECT_TRUE (check_custom_conf ("customW", "n05", NULL));
  EXPECT_FALSE (nnsconf_get_custom_value_bool ("customW", "n05", FALSE));
  EXPECT_TRUE (nnsconf_get_custom_value_bool ("customW", "n05", TRUE));

  g_free (f1);
  g_free (f2);
  g_free (f3);
  g_free (f4);
  g_free (f5);
  g_free (f6);
  g_free (fullpath);
  g_free (filename);
  g_free (dirf);
  g_free (dircf);
  g_free (dird);

  if (confenv) {
    EXPECT_TRUE (g_setenv ("NNSTREAMER_CONF", confenv, TRUE));
    g_free (confenv);
  } else {
    g_unsetenv ("NNSTREAMER_CONF");
  }
}

/**
 * @brief Test for extra configuration path
 */
TEST (confCustom, checkExtraConfPath_p)
{
  gchar *fullpath = g_build_path ("/", g_get_tmp_dir (), "nns-tizen-XXXXXX", NULL);
  gchar *dir = g_mkdtemp (fullpath);
  gchar *filename = g_build_path ("/", dir, "nnstreamer.ini", NULL);
  const gchar *extra_conf = "/opt/usr/vd/product.ini";
  gchar *confenv = g_strdup (g_getenv ("NNSTREAMER_CONF"));

  FILE *fp = g_fopen (filename, "w");
  ASSERT_TRUE (fp != NULL);
  g_fprintf (fp, "[common]\n");
  g_fprintf (fp, "extra_config_path=%s\n", extra_conf);
  fclose (fp);

  EXPECT_TRUE (g_setenv ("NNSTREAMER_CONF", filename, TRUE));
  EXPECT_TRUE (nnsconf_loadconf (TRUE));

  EXPECT_TRUE (check_custom_conf ("common", "extra_config_path", extra_conf));
  removeTempFile (&filename);
  g_free (fullpath);

  if (confenv) {
    EXPECT_TRUE (g_setenv ("NNSTREAMER_CONF", confenv, TRUE));
    g_free (confenv);
  } else {
    g_unsetenv ("NNSTREAMER_CONF");
  }
}

/**
 * @brief Test nnstreamer conf util (name prefix with invalid param).
 */
TEST (confCustom, subpluginPrefix_n)
{
  EXPECT_STREQ (nnsconf_get_subplugin_name_prefix (NNSCONF_PATH_END), NULL);
  EXPECT_STREQ (nnsconf_get_subplugin_name_prefix ((nnsconf_type_path) -1), NULL);
}

/**
 * @brief Test nnsconf_dump () prints the configured paths as they are.
 */
TEST (confCustom, dumpPaths_p)
{
  gchar *fullpath = g_build_path ("/", g_get_tmp_dir (), "nns-tizen-XXXXXX", NULL);
  gchar *dir = g_mkdtemp (fullpath);
  gchar *filename = g_build_path ("/", dir, "nnstreamer.ini", NULL);
  gchar *confenv = g_strdup (g_getenv ("NNSTREAMER_CONF"));
  gchar *filterenv = g_strdup (g_getenv ("NNSTREAMER_FILTERS"));
  gchar *expected;
  gchar dump[4096];

  FILE *fp = g_fopen (filename, "w");
  ASSERT_TRUE (fp != NULL);
  g_fprintf (fp, "[common]\n");
  g_fprintf (fp, "enable_envvar=True\n");
  g_fprintf (fp, "[filter]\n");
  g_fprintf (fp, "filters=/nns/ini/filters\n");
  fclose (fp);

  EXPECT_TRUE (g_setenv ("NNSTREAMER_CONF", filename, TRUE));
  EXPECT_TRUE (g_setenv ("NNSTREAMER_FILTERS", "/nns/env/filters", TRUE));
  EXPECT_TRUE (nnsconf_loadconf (TRUE));

  nnsconf_dump (dump, sizeof (dump));

  expected = g_strdup_printf ("Configuration file path: %s\n", filename);
  EXPECT_TRUE (strstr (dump, expected) != NULL);
  g_free (expected);
#ifndef __TIZEN__
  expected = g_strdup_printf ("envvar(NNSTREAMER_CONF): %s\n", filename);
  EXPECT_TRUE (strstr (dump, expected) != NULL);
  g_free (expected);
#endif
  EXPECT_TRUE (strstr (dump, "  Enable envvar: TRUE\n") != NULL);
  EXPECT_TRUE (strstr (dump, "  Filter paths from .ini: /nns/ini/filters\n") != NULL);
  EXPECT_TRUE (strstr (dump, "             from envvar: /nns/env/filters\n") != NULL);
  EXPECT_TRUE (strstr (dump, "(NULL)") == NULL);

  removeTempFile (&filename);
  g_rmdir (dir);
  g_free (fullpath);

  if (confenv) {
    EXPECT_TRUE (g_setenv ("NNSTREAMER_CONF", confenv, TRUE));
    g_free (confenv);
  } else {
    g_unsetenv ("NNSTREAMER_CONF");
  }
  if (filterenv) {
    EXPECT_TRUE (g_setenv ("NNSTREAMER_FILTERS", filterenv, TRUE));
    g_free (filterenv);
  } else {
    g_unsetenv ("NNSTREAMER_FILTERS");
  }
  EXPECT_TRUE (nnsconf_loadconf (TRUE));
}

/**
 * @brief Test nnsconf_dump () prints unset paths as "(NULL)" (#4960 B7).
 */
TEST (confCustom, dumpNullPaths_n)
{
  gchar *fullpath = g_build_path ("/", g_get_tmp_dir (), "nns-tizen-XXXXXX", NULL);
  gchar *dir = g_mkdtemp (fullpath);
  gchar *filename = g_build_path ("/", dir, "nnstreamer.ini", NULL);
  gchar *confenv = g_strdup (g_getenv ("NNSTREAMER_CONF"));
  gchar *filterenv = g_strdup (g_getenv ("NNSTREAMER_FILTERS"));
  gchar dump[4096];

  FILE *fp = g_fopen (filename, "w");
  ASSERT_TRUE (fp != NULL);
  g_fprintf (fp, "[common]\n");
  g_fprintf (fp, "enable_envvar=True\n");
  fclose (fp);

  EXPECT_TRUE (g_setenv ("NNSTREAMER_CONF", filename, TRUE));
  g_unsetenv ("NNSTREAMER_FILTERS");
  EXPECT_TRUE (nnsconf_loadconf (TRUE));
  g_unsetenv ("NNSTREAMER_CONF");

  nnsconf_dump (dump, sizeof (dump));

#ifndef __TIZEN__
  EXPECT_TRUE (strstr (dump, "envvar(NNSTREAMER_CONF): (NULL)\n") != NULL);
#endif
  EXPECT_TRUE (strstr (dump, "  Enable envvar: TRUE\n") != NULL);
  EXPECT_TRUE (strstr (dump, "  Filter paths from .ini: (NULL)\n") != NULL);
  EXPECT_TRUE (strstr (dump, "             from envvar: (NULL)\n") != NULL);
  EXPECT_TRUE (strstr (dump, "(null)") == NULL);

  removeTempFile (&filename);
  g_rmdir (dir);
  g_free (fullpath);

  if (confenv) {
    EXPECT_TRUE (g_setenv ("NNSTREAMER_CONF", confenv, TRUE));
    g_free (confenv);
  }
  if (filterenv) {
    EXPECT_TRUE (g_setenv ("NNSTREAMER_FILTERS", filterenv, TRUE));
    g_free (filterenv);
  }
  EXPECT_TRUE (nnsconf_loadconf (TRUE));
}

/**
 * @brief Test version control (positive)
 */
TEST (versionControl, getVer01)
{
  gchar *verstr = nnstreamer_version_string ();
  guint major, minor, micro;
  gchar *verstr2, *verstr3;
  nnstreamer_version_fetch (&major, &minor, &micro);

  verstr2 = g_strdup_printf ("NNStreamer %u.%u.%u", major, minor, micro);
  verstr3 = g_strdup_printf ("%u.%u.%u", major, minor, micro);

  EXPECT_STRCASEEQ (verstr, verstr2);

  EXPECT_STRCASEEQ (VERSION, verstr3);

  EXPECT_EQ ((int) major, NNSTREAMER_VERSION_MAJOR);
  EXPECT_EQ ((int) minor, NNSTREAMER_VERSION_MINOR);
  EXPECT_EQ ((int) micro, NNSTREAMER_VERSION_MICRO);

  g_free (verstr);
  g_free (verstr2);
  g_free (verstr3);
}

/**
 * @brief Test tensor buffer util (create static tensor buffer)
 */
TEST (commonUtil, createStaticTensorBuffer)
{
  GstTensorsConfig config;
  GstBuffer *in, *out;
  GstMemory *mem;
  GstMapInfo map;
  guint i, j, num, expected;
  guint *input, *output;
  gsize data_size;

  gst_tensors_config_init (&config);
  config.info.format = _NNS_TENSOR_FORMAT_STATIC;
  config.rate_n = config.rate_d = 1;
  config.info.num_tensors = 3U;
  gst_tensors_info_parse_dimensions_string (&config.info, "20,40,50");
  gst_tensors_info_parse_types_string (&config.info, "uint32,uint32,uint32");

  data_size = gst_tensors_info_get_size (&config.info, -1);
  input = (guint *) g_malloc (data_size);

  for (i = 0; i < data_size / sizeof (guint); i++)
    input[i] = i;

  in = gst_buffer_new_wrapped (input, data_size);
  out = gst_tensor_buffer_from_config (in, &config);
  ASSERT_TRUE (out != NULL);

  num = gst_buffer_n_memory (out);
  EXPECT_EQ (num, config.info.num_tensors);

  expected = 0U;
  for (i = 0; i < num; i++) {
    mem = gst_buffer_peek_memory (out, i);
    ASSERT_TRUE (gst_memory_map (mem, &map, GST_MAP_READ));
    EXPECT_EQ (map.size, gst_tensors_info_get_size (&config.info, i));

    output = (guint *) map.data;
    for (j = 0; j < map.size / sizeof (guint); j++)
      EXPECT_EQ (output[j], expected++);

    gst_memory_unmap (mem, &map);
  }

  gst_buffer_unref (out);
  gst_tensors_config_free (&config);
}

/**
 * @brief Test tensor buffer util (create flexible tensor buffer)
 */
TEST (commonUtil, createFlexTensorBuffer)
{
  GstTensorsConfig config;
  GstBuffer *in, *out;
  GstMemory *mem;
  GstMapInfo map;
  guint i, j, num;
  guint *input, *output;
  guint8 *data;
  GstTensorMetaInfo meta[3];
  gsize data_size, offset, hsize[3], dsize[3];

  gst_tensors_config_init (&config);
  config.info.format = _NNS_TENSOR_FORMAT_FLEXIBLE;
  config.rate_n = config.rate_d = 1;
  config.info.num_tensors = 3U;
  gst_tensors_info_parse_dimensions_string (&config.info, "20,30,40");
  gst_tensors_info_parse_types_string (&config.info, "uint32,uint32,uint32");

  data_size = 0;
  for (i = 0; i < 3U; i++) {
    gst_tensor_info_convert_to_meta (&config.info.info[i], &meta[i]);
    hsize[i] = gst_tensor_meta_info_get_header_size (&meta[i]);
    dsize[i] = gst_tensor_meta_info_get_data_size (&meta[i]);
    data_size += (hsize[i] + dsize[i]);
  }

  data = (guint8 *) g_malloc (data_size);

  offset = 0;
  for (i = 0; i < 3U; i++) {
    gst_tensor_meta_info_update_header (&meta[i], data + offset);

    input = (guint *) (data + offset + hsize[i]);
    for (j = 0; j < dsize[i] / sizeof (guint); j++)
      input[j] = i * 10 + j;

    offset += (hsize[i] + dsize[i]);
  }

  in = gst_buffer_new_wrapped (data, data_size);
  out = gst_tensor_buffer_from_config (in, &config);
  ASSERT_TRUE (out != NULL);

  num = gst_buffer_n_memory (out);
  EXPECT_EQ (num, config.info.num_tensors);

  for (i = 0; i < num; i++) {
    mem = gst_buffer_peek_memory (out, i);
    ASSERT_TRUE (gst_memory_map (mem, &map, GST_MAP_READ));
    EXPECT_EQ (map.size, hsize[i] + dsize[i]);

    output = (guint *) (map.data + hsize[i]);
    for (j = 0; j < dsize[i] / sizeof (guint); j++)
      EXPECT_EQ (output[j], i * 10 + j);

    gst_memory_unmap (mem, &map);
  }

  gst_buffer_unref (out);
  gst_tensors_config_free (&config);
}

/**
 * @brief Internal util function to build a flexible tensor stream of @a num
 *        tensors, each carrying @a dsize bytes filled with its own index.
 *        The size of the whole block is stored in @a total and the size of a
 *        single tensor, its header included, in @a each. The caller owns the
 *        returned block.
 */
static guint8 *
build_flex_tensor_data (guint num, gsize dsize, gsize *total, gsize *each)
{
  GstTensorInfo info;
  GstTensorMetaInfo meta;
  guint8 *data;
  gsize hsize, offset = 0;
  guint i;

  gst_tensor_info_init (&info);
  info.type = _NNS_UINT8;
  info.dimension[0] = (uint32_t) dsize;

  gst_tensor_info_convert_to_meta (&info, &meta);
  hsize = gst_tensor_meta_info_get_header_size (&meta);

  *each = hsize + dsize;
  *total = *each * num;
  data = (guint8 *) g_malloc (*total);

  for (i = 0; i < num; i++) {
    gst_tensor_meta_info_update_header (&meta, data + offset);
    memset (data + offset + hsize, (int) i, dsize);
    offset += *each;
  }

  gst_tensor_info_free (&info);
  return data;
}

/**
 * @brief Internal util function to run gst_tensor_buffer_from_config () on a
 *        flexible config with @a data of @a size bytes, which it takes over.
 */
static GstBuffer *
flex_buffer_from_config (guint8 *data, gsize size)
{
  GstTensorsConfig config;
  GstBuffer *out;

  gst_tensors_config_init (&config);
  config.info.format = _NNS_TENSOR_FORMAT_FLEXIBLE;
  config.rate_n = config.rate_d = 1;

  out = gst_tensor_buffer_from_config (gst_buffer_new_wrapped (data, size), &config);

  gst_tensors_config_free (&config);
  return out;
}

/**
 * @brief Internal util function to get the size of the nth memory of @a buf.
 */
static gsize
peek_memory_size (GstBuffer *buf, guint nth)
{
  return gst_memory_get_sizes (gst_buffer_peek_memory (buf, nth), NULL, NULL);
}

/** @brief Odd payload sizes put later flexible headers between word boundaries. */
TEST (commonUtil, createFlexTensorBufferUnaligned)
{
  gsize total, each;
  guint8 *data = build_flex_tensor_data (3, 1, &total, &each);
  GstBuffer *out = flex_buffer_from_config (data, total);
  ASSERT_NE (out, nullptr);
  ASSERT_EQ (gst_buffer_n_memory (out), 3U);
  for (guint i = 0; i < 3; i++) {
    GstMapInfo map;
    GstTensorMetaInfo meta;
    GstMemory *mem = gst_buffer_peek_memory (out, i);
    ASSERT_TRUE (gst_memory_map (mem, &map, GST_MAP_READ));
    EXPECT_EQ (map.size, each);
    ASSERT_TRUE (gst_tensor_meta_info_parse_header (&meta, map.data));
    EXPECT_EQ (meta.type, _NNS_UINT8);
    EXPECT_EQ (meta.dimension[0], 1U);
    EXPECT_EQ (map.data[each - 1], i);
    gst_memory_unmap (mem, &map);
  }
  gst_buffer_unref (out);
}

/** @brief An invalid later unaligned header preserves the undecodable remainder. */
TEST (commonUtil, createFlexTensorBufferUnalignedInvalid_n)
{
  gsize total, each;
  guint8 *data = build_flex_tensor_data (3, 1, &total, &each);
  uint32_t invalid_type = _NNS_END;
  memcpy (data + each + 2 * sizeof (invalid_type), &invalid_type, sizeof (invalid_type));
  GstBuffer *out = flex_buffer_from_config (data, total);
  ASSERT_NE (out, nullptr);
  ASSERT_EQ (gst_buffer_n_memory (out), 2U);
  EXPECT_EQ (peek_memory_size (out, 0), each);
  EXPECT_EQ (peek_memory_size (out, 1), total - each);
  gst_buffer_unref (out);
}

/**
 * @brief Test tensor buffer util (more flexible tensors than the memory limit)
 */
TEST (commonUtil, createFlexTensorBufferOverMemoryMax)
{
  GstBuffer *out;
  guint8 *data;
  gsize total, each;
  guint i;

  data = build_flex_tensor_data (20U, 16U, &total, &each);
  out = flex_buffer_from_config (data, total);
  ASSERT_TRUE (out != NULL);

  EXPECT_EQ (gst_buffer_n_memory (out), (guint) NNS_TENSOR_MEMORY_MAX);
  for (i = 0; i < NNS_TENSOR_MEMORY_MAX - 1U; i++)
    EXPECT_EQ (peek_memory_size (out, i), each);

  /* the tensors that do not fit are left in the last memory */
  EXPECT_EQ (peek_memory_size (out, NNS_TENSOR_MEMORY_MAX - 1U),
      each * (20U - (NNS_TENSOR_MEMORY_MAX - 1U)));
  EXPECT_EQ (gst_buffer_get_size (out), total);

  gst_buffer_unref (out);
}

/**
 * @brief Test tensor buffer util (flexible buffer shorter than a meta header)
 */
TEST (commonUtil, createFlexTensorBufferShortHeader_n)
{
  GstBuffer *out;

  out = flex_buffer_from_config ((guint8 *) g_malloc0 (4), 4);
  ASSERT_TRUE (out != NULL);

  EXPECT_EQ (gst_buffer_n_memory (out), 1U);
  EXPECT_EQ (gst_buffer_get_size (out), (gsize) 4);

  gst_buffer_unref (out);
}

/**
 * @brief Test tensor buffer util (trailing bytes shorter than a meta header)
 */
TEST (commonUtil, createFlexTensorBufferShortTrailing_n)
{
  GstBuffer *out;
  guint8 *data;
  gsize total, each;

  data = build_flex_tensor_data (1U, 16U, &total, &each);
  data = (guint8 *) g_realloc (data, total + 4);
  memset (data + total, 0, 4);

  out = flex_buffer_from_config (data, total + 4);
  ASSERT_TRUE (out != NULL);

  EXPECT_EQ (gst_buffer_n_memory (out), 2U);
  EXPECT_EQ (peek_memory_size (out, 0), each);
  EXPECT_EQ (peek_memory_size (out, 1), (gsize) 4);

  gst_buffer_unref (out);
}

/**
 * @brief Test tensor buffer util (flexible buffer without a valid meta header)
 */
TEST (commonUtil, createFlexTensorBufferInvalidHeader_n)
{
  GstBuffer *out;

  out = flex_buffer_from_config ((guint8 *) g_malloc0 (256), 256);
  ASSERT_TRUE (out != NULL);

  EXPECT_EQ (gst_buffer_n_memory (out), 1U);
  EXPECT_EQ (gst_buffer_get_size (out), (gsize) 256);

  gst_buffer_unref (out);
}

/**
 * @brief Test tensor buffer util (flexible header whose data size overflows)
 * @details The header used to be sized as a header-only tensor and split off,
 *          handing the next element a memory that declares far more data than
 *          it holds. It is now left unsplit, as any other invalid header.
 */
TEST (commonUtil, createFlexTensorBufferSizeOverflow_n)
{
  GstBuffer *out;
  guint8 *data;
  uint32_t *header;
  gsize total, each;

  data = build_flex_tensor_data (2U, 16U, &total, &each);
  header = (uint32_t *) data;
  header[4] = header[5] = header[6] = header[7] = 65536U;

  out = flex_buffer_from_config (data, total);
  ASSERT_TRUE (out != NULL);

  EXPECT_EQ (gst_buffer_n_memory (out), 1U);
  EXPECT_EQ (gst_buffer_get_size (out), total);

  gst_buffer_unref (out);
}

/**
 * @brief Test tensor buffer util (trailing bytes without a valid meta header)
 */
TEST (commonUtil, createFlexTensorBufferInvalidTrailing_n)
{
  GstBuffer *out;
  guint8 *data;
  gsize total, each;

  data = build_flex_tensor_data (1U, 16U, &total, &each);
  data = (guint8 *) g_realloc (data, total + 256);
  memset (data + total, 0, 256);

  out = flex_buffer_from_config (data, total + 256);
  ASSERT_TRUE (out != NULL);

  EXPECT_EQ (gst_buffer_n_memory (out), 2U);
  EXPECT_EQ (peek_memory_size (out, 0), each);
  EXPECT_EQ (peek_memory_size (out, 1), (gsize) 256);

  gst_buffer_unref (out);
}

/**
 * @brief Internal util function to build a block of @a size bytes that starts
 *        with a meta header of @a format and a version that passes the
 *        validation of the meta but is not V1, so that the header size of the
 *        tensor it describes is 0. The caller owns the returned block.
 */
static guint8 *
build_unknown_version_data (gsize size, tensor_format format)
{
  guint8 *data = (guint8 *) g_malloc0 (size);
  uint32_t *header = (uint32_t *) data;

  header[0] = 0xfeedcced; /* magic */
  header[1] = 0xDE002000; /* version */
  header[2] = (uint32_t) _NNS_UINT8; /* type */
  header[3] = 1U; /* dimension */
  header[19] = (uint32_t) format;
  header[20] = (uint32_t) _NNS_TENSOR; /* media type */

  return data;
}

/**
 * @brief Test tensor buffer util (meta header that describes no bytes)
 */
TEST (commonUtil, createFlexTensorBufferZeroSizeHeader_n)
{
  GstBuffer *out;

  /* a sparse format without a non-zero element has a data size of 0 as well */
  out = flex_buffer_from_config (
      build_unknown_version_data (300, _NNS_TENSOR_FORMAT_SPARSE), 300);
  ASSERT_TRUE (out != NULL);

  EXPECT_EQ (gst_buffer_n_memory (out), 1U);
  EXPECT_EQ (gst_buffer_get_size (out), (gsize) 300);

  gst_buffer_unref (out);
}

/**
 * @brief Test tensor buffer util (meta header of an unknown version)
 */
TEST (commonUtil, createFlexTensorBufferUnknownVersionHeader_n)
{
  GstBuffer *out;

  /* the data size is known, but without a header size the tensors cannot be told apart */
  out = flex_buffer_from_config (
      build_unknown_version_data (300, _NNS_TENSOR_FORMAT_STATIC), 300);
  ASSERT_TRUE (out != NULL);

  EXPECT_EQ (gst_buffer_n_memory (out), 1U);
  EXPECT_EQ (gst_buffer_get_size (out), (gsize) 300);

  gst_buffer_unref (out);
}

/**
 * @brief Test tensor buffer util (flexible tensors whose header has an odd major version)
 * @details The split stops at the first header that is not of version 1 and
 *          leaves the rest of the buffer in the last memory.
 */
TEST (commonUtil, createFlexTensorBufferOddMajorVersion_n)
{
  const uint32_t versions[] = { 0xDE003000U, 0xDE005000U };
  GstBuffer *out;
  guint8 *data;
  gsize total, each;
  guint i;

  for (i = 0; i < G_N_ELEMENTS (versions); i++) {
    SCOPED_TRACE (versions[i]);

    data = build_flex_tensor_data (3U, 16U, &total, &each);
    ((uint32_t *) data)[1] = versions[i];
    out = flex_buffer_from_config (data, total);
    ASSERT_TRUE (out != NULL);
    EXPECT_EQ (gst_buffer_n_memory (out), 1U);
    EXPECT_EQ (gst_buffer_get_size (out), total);
    gst_buffer_unref (out);

    data = build_flex_tensor_data (3U, 16U, &total, &each);
    ((uint32_t *) (data + each))[1] = versions[i];
    out = flex_buffer_from_config (data, total);
    ASSERT_TRUE (out != NULL);
    EXPECT_EQ (gst_buffer_n_memory (out), 2U);
    EXPECT_EQ (peek_memory_size (out, 0), each);
    EXPECT_EQ (peek_memory_size (out, 1), each * 2);
    gst_buffer_unref (out);
  }
}

/**
 * @brief Test tensor buffer util (flexible tensors whose header has another minor version of 1)
 */
TEST (commonUtil, createFlexTensorBufferMinorVersion)
{
  GstBuffer *out;
  guint8 *data;
  gsize total, each;
  guint i;

  data = build_flex_tensor_data (3U, 16U, &total, &each);
  for (i = 0; i < 3U; i++)
    ((uint32_t *) (data + each * i))[1] = 0xDE001001U;

  out = flex_buffer_from_config (data, total);
  ASSERT_TRUE (out != NULL);
  EXPECT_EQ (gst_buffer_n_memory (out), 3U);
  for (i = 0; i < 3U; i++)
    EXPECT_EQ (peek_memory_size (out, i), each);

  gst_buffer_unref (out);
}

/**
 * @brief Callback for the new-data signal, keeping the size of the buffer.
 */
static void
flex_trailing_new_data_cb (GstElement *element, GstBuffer *buffer, gpointer user_data)
{
  gsize *size = (gsize *) user_data;

  (void) element;

  EXPECT_EQ (gst_tensor_buffer_get_count (buffer), 1U);
  *size = gst_buffer_get_size (buffer);
}

/**
 * @brief Test tensor buffer util (trailing bytes of a flexible buffer in a pipeline)
 */
TEST (commonUtil, createFlexTensorBufferShortTrailingPipeline_n)
{
  GstElement *pipeline, *appsrc, *sinkx;
  GstBuffer *buf;
  guint8 *data;
  gsize total, each;
  guint received = 0U;
  gsize received_size = 0;
  GstFlowReturn flow_ret;

  pipeline = gst_parse_launch ("appsrc name=appsrc caps=other/tensors,format=flexible,framerate=(fraction)0/1 ! "
                               "tensor_demux ! tensor_sink name=sinkx async=false sync=false",
      NULL);
  ASSERT_TRUE (pipeline != nullptr);

  appsrc = gst_bin_get_by_name (GST_BIN (pipeline), "appsrc");
  ASSERT_TRUE (appsrc != nullptr);
  sinkx = gst_bin_get_by_name (GST_BIN (pipeline), "sinkx");
  ASSERT_TRUE (sinkx != nullptr);

  g_signal_connect (sinkx, "new-data", (GCallback) flex_trailing_new_data_cb, &received_size);
  g_signal_connect (sinkx, "new-data", (GCallback) count_output, &received);

  data = build_flex_tensor_data (1U, 16U, &total, &each);
  data = (guint8 *) g_realloc (data, total + 4);
  memset (data + total, 0, 4);
  buf = gst_buffer_new_wrapped (data, total + 4);

  EXPECT_EQ (setPipelineStateSync (pipeline, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT), 0);

  /* gst_app_src_push_buffer () takes ownership of buf */
  flow_ret = gst_app_src_push_buffer (GST_APP_SRC (appsrc), buf);
  EXPECT_EQ (flow_ret, GST_FLOW_OK);
  EXPECT_TRUE (wait_pipeline_process_buffers (&received, 1U, TEST_TIMEOUT_LIMIT_MS));

  EXPECT_EQ (setPipelineStateSync (pipeline, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT), 0);

  /**
   * The trailing bytes are not a tensor, so the demux ends the flow with an
   * error once it reaches them. The valid tensor is pushed before that, which
   * is what this case asserts.
   */
  EXPECT_EQ (received, 1U);
  EXPECT_EQ (received_size, each);

  gst_object_unref (appsrc);
  gst_object_unref (sinkx);
  gst_object_unref (pipeline);
}

/**
 * @brief Test tensor buffer util (invalid config)
 */
TEST (commonUtil, createTensorBufferInvalidConfig_n)
{
  GstTensorsConfig config;
  GstBuffer *in, *out;

  gst_tensors_config_init (&config);

  in = gst_buffer_new_allocate (NULL, 200, NULL);
  out = gst_tensor_buffer_from_config (in, &config);
  EXPECT_FALSE (out != NULL);

  gst_buffer_unref (out);
  gst_tensors_config_free (&config);
}

/**
 * @brief Test tensor buffer util (null param)
 */
TEST (commonUtil, createTensorBufferNullParam_n)
{
  GstTensorsConfig config;
  GstBuffer *in, *out;
  gsize data_size;

  gst_tensors_config_init (&config);
  config.info.format = _NNS_TENSOR_FORMAT_STATIC;
  config.rate_n = config.rate_d = 1;
  config.info.num_tensors = 3U;
  gst_tensors_info_parse_dimensions_string (&config.info, "20,40,50");
  gst_tensors_info_parse_types_string (&config.info, "uint32,uint32,uint32");

  data_size = gst_tensors_info_get_size (&config.info, -1);

  in = gst_buffer_new_allocate (NULL, data_size, NULL);
  out = gst_tensor_buffer_from_config (NULL, &config);
  EXPECT_FALSE (out != NULL);
  gst_buffer_unref (in);
  gst_buffer_unref (out);

  in = gst_buffer_new_allocate (NULL, data_size, NULL);
  out = gst_tensor_buffer_from_config (in, NULL);
  EXPECT_FALSE (out != NULL);

  gst_buffer_unref (out);
  gst_tensors_config_free (&config);
}

/**
 * @brief Test tensor buffer util (invalid buffer size)
 */
TEST (commonUtil, createTensorBufferInvalidSize_n)
{
  GstTensorsConfig config;
  GstBuffer *in, *out;
  gsize data_size;

  gst_tensors_config_init (&config);
  config.info.format = _NNS_TENSOR_FORMAT_STATIC;
  config.rate_n = config.rate_d = 1;
  config.info.num_tensors = 3U;
  gst_tensors_info_parse_dimensions_string (&config.info, "20,40,50");
  gst_tensors_info_parse_types_string (&config.info, "uint32,uint32,uint32");

  data_size = gst_tensors_info_get_size (&config.info, -1) / 2;

  in = gst_buffer_new_allocate (NULL, data_size, NULL);
  out = gst_tensor_buffer_from_config (in, &config);
  EXPECT_FALSE (out != NULL);

  gst_buffer_unref (out);
  gst_tensors_config_free (&config);
}

/**
 * @brief Mirror of the private GstTensorExtraInfo header defined in
 *        gst/nnstreamer/nnstreamer_plugin_api_impl.c. This must be kept in
 *        sync with that definition; the first test below self-validates the
 *        layout so a drift is caught instead of silently testing nothing.
 */
typedef struct {
  uint32_t magic;
  uint32_t version;
  uint32_t num_extra_tensors;
  uint64_t reserved;
  GstTensorInfo infos[NNS_TENSOR_SIZE_EXTRA_LIMIT];
} TestTensorExtraInfo;

/**
 * @brief Internal util function to build a tensor buffer with @a num_tensors
 *        tensors of @a tensor_size bytes each, appended one by one via
 *        gst_tensor_buffer_append_memory (). Tensor i is filled with the
 *        byte value (i % 256) so its content can be verified later.
 */
static GstBuffer *
build_extra_tensors_buffer (guint num_tensors, gsize tensor_size)
{
  GstBuffer *buf;
  GstTensorInfo tinfo;
  guint i;

  buf = gst_buffer_new ();

  gst_tensor_info_init (&tinfo);
  tinfo.type = _NNS_UINT8;
  tinfo.dimension[0] = (uint32_t) tensor_size;
  tinfo.dimension[1] = tinfo.dimension[2] = tinfo.dimension[3] = 1;

  for (i = 0; i < num_tensors; i++) {
    GstMemory *mem;
    GstMapInfo map;
    guint8 fill = (guint8) (i % 256);

    mem = gst_allocator_alloc (NULL, tensor_size, NULL);
    if (!gst_memory_map (mem, &map, GST_MAP_WRITE)) {
      gst_memory_unref (mem);
      gst_buffer_unref (buf);
      gst_tensor_info_free (&tinfo);
      return NULL;
    }
    memset (map.data, fill, map.size);
    gst_memory_unmap (mem, &map);

    if (!gst_tensor_buffer_append_memory (buf, mem, &tinfo)) {
      gst_buffer_unref (buf);
      gst_tensor_info_free (&tinfo);
      return NULL;
    }
  }

  gst_tensor_info_free (&tinfo);
  return buf;
}

/**
 * @brief Internal util function to map the last memory block of @a buf
 *        (assumed to already hold NNS_TENSOR_MEMORY_MAX blocks, the last of
 *        which is a genuine or forged extra-tensor header) writable, and
 *        return it reinterpreted as the mirrored header. The caller must
 *        gst_memory_unmap () @a out_map when done, and must not unref
 *        @a out_mem (it is owned by @a buf).
 */
static TestTensorExtraInfo *
map_extra_tensors_info (GstBuffer *buf, GstMemory **out_mem, GstMapInfo *out_map)
{
  guint num_mems = gst_buffer_n_memory (buf);

  *out_mem = gst_buffer_peek_memory (buf, num_mems - 1);
  if (!*out_mem)
    return NULL;

  if (!gst_memory_map (*out_mem, out_map, GST_MAP_WRITE))
    return NULL;

  return (TestTensorExtraInfo *) out_map->data;
}

/**
 * @brief Exercise the private extra header at every byte offset modulo eight.
 */
class ExtraHeaderAlignment : public ::testing::TestWithParam<guint>
{
  protected:
  GstBuffer *buffer = nullptr;
  GstMemory *wrapped = nullptr;
  guint8 *storage = nullptr;
  guint8 *header = nullptr;
  gsize wire_size = 0;

  /** @brief Copy a genuine extra header into an offset wrapped allocation. */
  void SetUp () override
  {
    GstMapInfo map;
    buffer = build_extra_tensors_buffer (NNS_TENSOR_MEMORY_MAX + 2, 7);
    ASSERT_NE (buffer, nullptr);
    GstMemory *original = gst_buffer_peek_memory (buffer, NNS_TENSOR_MEMORY_MAX - 1);
    ASSERT_TRUE (gst_memory_map (original, &map, GST_MAP_READ));
    wire_size = map.size;
    storage = (guint8 *) g_malloc (wire_size + GetParam () + 1);
    memset (storage, 0xa5, wire_size + GetParam () + 1);
    header = storage + GetParam ();
    memcpy (header, map.data, wire_size);
    gst_memory_unmap (original, &map);
    wrapped = gst_memory_new_wrapped ((GstMemoryFlags) 0, storage,
        wire_size + GetParam () + 1, GetParam (), wire_size, storage, g_free);
    ASSERT_NE (wrapped, nullptr);
    // Keep our own reference so append can replace the memory before TearDown.
    gst_buffer_replace_memory (buffer, NNS_TENSOR_MEMORY_MAX - 1, gst_memory_ref (wrapped));
    ASSERT_TRUE (gst_memory_map (wrapped, &map, GST_MAP_READ));
    EXPECT_EQ (map.data, header);
    gst_memory_unmap (wrapped, &map);
  }

  /** @brief Check allocation guards and release both memory references. */
  void TearDown () override
  {
    if (storage) {
      for (guint i = 0; i < GetParam (); ++i)
        EXPECT_EQ (storage[i], 0xa5);
      EXPECT_EQ (header[wire_size], 0xa5);
    }
    if (buffer)
      gst_buffer_unref (buffer);
    if (wrapped)
      gst_memory_unref (wrapped);
  }

  /** @brief Corrupt a header word without an unaligned access in the fixture. */
  void setWord (gsize offset, guint32 value)
  {
    memcpy (header + offset, &value, sizeof (value));
  }

  /** @brief Check one returned tensor, including the byte-sized wire entries. */
  void expectTensor (guint index, guint8 expected)
  {
    GstMapInfo map;
    GstMemory *memory = gst_tensor_buffer_get_nth_memory (buffer, index);
    ASSERT_NE (memory, nullptr);
    ASSERT_TRUE (gst_memory_map (memory, &map, GST_MAP_READ));
    EXPECT_EQ (map.size, 7U);
    for (gsize i = 0; i < map.size; ++i)
      EXPECT_EQ (map.data[i], expected);
    gst_memory_unmap (memory, &map);
    gst_memory_unref (memory);
  }
};

/** @brief Count tensors without assuming that the wrapped header is aligned. */
TEST_P (ExtraHeaderAlignment, count)
{
  EXPECT_EQ (gst_tensor_buffer_get_count (buffer), NNS_TENSOR_MEMORY_MAX + 2U);
}

/** @brief Read the reserved and both extra tensor ranges from offset memory. */
TEST_P (ExtraHeaderAlignment, readTensors)
{
  expectTensor (0, 0);
  expectTensor (NNS_TENSOR_MEMORY_MAX - 1, NNS_TENSOR_MEMORY_MAX - 1);
  expectTensor (NNS_TENSOR_MEMORY_MAX, NNS_TENSOR_MEMORY_MAX);
  expectTensor (NNS_TENSOR_MEMORY_MAX + 1, NNS_TENSOR_MEMORY_MAX + 1);
}

/** @brief Append after an offset extra header and preserve every tensor byte. */
TEST_P (ExtraHeaderAlignment, append)
{
  GstTensorInfo info;
  gst_tensor_info_init (&info);
  info.type = _NNS_UINT8;
  info.dimension[0] = 7;
  guint8 *data = (guint8 *) g_malloc0 (7);
  memset (data, 0x72, 7);
  GstMemory *memory
      = gst_memory_new_wrapped ((GstMemoryFlags) 0, data, 7, 0, 7, data, g_free);
  ASSERT_TRUE (gst_tensor_buffer_append_memory (buffer, memory, &info));
  EXPECT_EQ (gst_tensor_buffer_get_count (buffer), NNS_TENSOR_MEMORY_MAX + 3U);
  expectTensor (NNS_TENSOR_MEMORY_MAX - 1, NNS_TENSOR_MEMORY_MAX - 1);
  expectTensor (NNS_TENSOR_MEMORY_MAX, NNS_TENSOR_MEMORY_MAX);
  expectTensor (NNS_TENSOR_MEMORY_MAX + 1, NNS_TENSOR_MEMORY_MAX + 1);
  expectTensor (NNS_TENSOR_MEMORY_MAX + 2, 0x72);
  gst_tensor_info_free (&info);
}

/** @brief Refuse an invalid magic without first doing an unaligned load. */
TEST_P (ExtraHeaderAlignment, invalidMagic_n)
{
  setWord (G_STRUCT_OFFSET (TestTensorExtraInfo, magic), 0);
  EXPECT_EQ (gst_tensor_buffer_get_count (buffer), (guint) NNS_TENSOR_MEMORY_MAX);
  EXPECT_EQ (gst_tensor_buffer_get_nth_memory (buffer, NNS_TENSOR_MEMORY_MAX), nullptr);
}

/** @brief Refuse a forged extra count before indexing the entry array. */
TEST_P (ExtraHeaderAlignment, invalidCount_n)
{
  setWord (G_STRUCT_OFFSET (TestTensorExtraInfo, num_extra_tensors),
      NNS_TENSOR_SIZE_EXTRA_LIMIT + 1);
  EXPECT_EQ (gst_tensor_buffer_get_count (buffer), (guint) NNS_TENSOR_MEMORY_MAX);
  EXPECT_EQ (gst_tensor_buffer_get_nth_memory (buffer, NNS_TENSOR_MEMORY_MAX), nullptr);
}

/** @brief Keep the reserved range bounded even when its size is forged. */
TEST_P (ExtraHeaderAlignment, invalidReserved_n)
{
  guint64 size = (G_GUINT64_CONSTANT (1) << 32) + 7;
  memcpy (header + G_STRUCT_OFFSET (TestTensorExtraInfo, reserved), &size, sizeof (size));
  EXPECT_EQ (gst_tensor_buffer_get_count (buffer), NNS_TENSOR_MEMORY_MAX + 2U);
  EXPECT_EQ (gst_tensor_buffer_get_nth_memory (buffer, NNS_TENSOR_MEMORY_MAX - 1), nullptr);
  EXPECT_EQ (gst_tensor_buffer_get_nth_memory (buffer, NNS_TENSOR_MEMORY_MAX), nullptr);
}

/** @brief Keep a forged tensor entry from sharing memory beyond the payload. */
TEST_P (ExtraHeaderAlignment, invalidTensorSize_n)
{
  setWord (G_STRUCT_OFFSET (TestTensorExtraInfo, infos)
               + G_STRUCT_OFFSET (GstTensorInfo, dimension),
      G_MAXUINT32);
  EXPECT_EQ (gst_tensor_buffer_get_nth_memory (buffer, NNS_TENSOR_MEMORY_MAX), nullptr);
  EXPECT_EQ (gst_tensor_buffer_get_nth_memory (buffer, NNS_TENSOR_MEMORY_MAX + 1), nullptr);
}

INSTANTIATE_TEST_SUITE_P (Offsets, ExtraHeaderAlignment, ::testing::Range (0U, 8U));

/**
 * @brief Test tensor buffer util (build and read back the maximum number of tensors)
 */
TEST (commonUtil, tensorBufferExtraTensors)
{
  GstBuffer *buf17, *buf;
  GstMemory *mem;
  GstMapInfo map;
  TestTensorExtraInfo *mirror;
  guint i;

  /* self-validate the mirror header layout against the real (private) one */
  buf17 = build_extra_tensors_buffer (17, 4);
  ASSERT_TRUE (buf17 != NULL);

  mirror = map_extra_tensors_info (buf17, &mem, &map);
  ASSERT_TRUE (mirror != NULL);
  EXPECT_EQ (mirror->magic, (uint32_t) 0xf00dc0de);
  EXPECT_EQ (mirror->num_extra_tensors, 1U);
  gst_memory_unmap (mem, &map);
  gst_buffer_unref (buf17);

  /* build a buffer with the maximum number of tensors and verify content */
  buf = build_extra_tensors_buffer (NNS_TENSOR_SIZE_LIMIT, 4);
  ASSERT_TRUE (buf != NULL);

  EXPECT_EQ (gst_tensor_buffer_get_count (buf), (guint) NNS_TENSOR_SIZE_LIMIT);

  for (i = 0; i < NNS_TENSOR_SIZE_LIMIT; i++) {
    GstMemory *res_mem;
    GstMapInfo res_map;
    guint j;
    guint8 expected = (guint8) (i % 256);

    res_mem = gst_tensor_buffer_get_nth_memory (buf, i);
    ASSERT_TRUE (res_mem != NULL);
    ASSERT_TRUE (gst_memory_map (res_mem, &res_map, GST_MAP_READ));
    EXPECT_EQ (res_map.size, (gsize) 4);
    for (j = 0; j < res_map.size; j++)
      EXPECT_EQ (res_map.data[j], expected);
    gst_memory_unmap (res_mem, &res_map);
    gst_memory_unref (res_mem);
  }

  gst_buffer_unref (buf);
}

/**
 * @brief Test tensor buffer util (appending beyond NNS_TENSOR_SIZE_LIMIT tensors should fail)
 */
TEST (commonUtil, tensorBufferAppendOverLimit_n)
{
  GstBuffer *buf;
  GstTensorInfo tinfo;
  GstMemory *mem, *res_mem;
  GstMapInfo map;

  buf = build_extra_tensors_buffer (NNS_TENSOR_SIZE_LIMIT, 4);
  ASSERT_TRUE (buf != NULL);

  gst_tensor_info_init (&tinfo);
  tinfo.type = _NNS_UINT8;
  tinfo.dimension[0] = 4;
  tinfo.dimension[1] = tinfo.dimension[2] = tinfo.dimension[3] = 1;

  mem = gst_allocator_alloc (NULL, 4, NULL);

  /* append_memory takes the ownership of mem even on failure */
  EXPECT_FALSE (gst_tensor_buffer_append_memory (buf, mem, &tinfo));
  gst_tensor_info_free (&tinfo);

  EXPECT_EQ (gst_tensor_buffer_get_count (buf), (guint) NNS_TENSOR_SIZE_LIMIT);

  /* the buffer must still be intact and readable after the rejected append */
  res_mem = gst_tensor_buffer_get_nth_memory (buf, NNS_TENSOR_SIZE_LIMIT - 1);
  ASSERT_TRUE (res_mem != NULL);
  ASSERT_TRUE (gst_memory_map (res_mem, &map, GST_MAP_READ));
  EXPECT_EQ (map.size, (gsize) 4);
  gst_memory_unmap (res_mem, &map);
  gst_memory_unref (res_mem);

  gst_buffer_unref (buf);
}

/**
 * @brief Test tensor buffer util (a memory the extra header cannot size is refused)
 */
TEST (commonUtil, tensorBufferAppendOversizedMemory_n)
{
  GstBuffer *buf;
  GstTensorInfo tinfo;
  GstMemory *mem;
  guint8 *data;
  gsize claimed = (gsize) G_MAXUINT32 + 1;

  if (sizeof (gsize) <= sizeof (guint32)) {
    /* a memory of that size cannot be described on this target at all */
    GTEST_SKIP ();
  }

  buf = build_extra_tensors_buffer (NNS_TENSOR_MEMORY_MAX, 4);
  ASSERT_TRUE (buf != NULL);

  gst_tensor_info_init (&tinfo);
  tinfo.type = _NNS_UINT8;
  tinfo.dimension[0] = 4;

  /* a memory claiming more bytes than it holds, refused before it is read */
  data = (guint8 *) g_malloc0 (256);
  mem = gst_memory_new_wrapped ((GstMemoryFlags) 0, data, claimed, 0, claimed, data, g_free);

  EXPECT_FALSE (gst_tensor_buffer_append_memory (buf, mem, &tinfo));
  gst_tensor_info_free (&tinfo);

  EXPECT_EQ (gst_tensor_buffer_get_count (buf), (guint) NNS_TENSOR_MEMORY_MAX);

  gst_buffer_unref (buf);
}

/**
 * @brief Test tensor buffer util (forged num_extra_tensors should degrade to NNS_TENSOR_MEMORY_MAX)
 */
TEST (commonUtil, tensorBufferForgedExtraCount_n)
{
  GstBuffer *buf;
  GstMemory *mem;
  GstMapInfo map;
  TestTensorExtraInfo *mirror;

  /* forge a wildly out-of-range tensor count */
  buf = build_extra_tensors_buffer (17, 4);
  ASSERT_TRUE (buf != NULL);

  mirror = map_extra_tensors_info (buf, &mem, &map);
  ASSERT_TRUE (mirror != NULL);
  mirror->num_extra_tensors = 100000;
  gst_memory_unmap (mem, &map);

  EXPECT_EQ (gst_tensor_buffer_get_count (buf), (guint) NNS_TENSOR_MEMORY_MAX);
  EXPECT_TRUE (gst_tensor_buffer_get_nth_memory (buf, NNS_TENSOR_MEMORY_MAX) == NULL);
  EXPECT_TRUE (gst_tensor_buffer_get_nth_memory (buf, 100000) == NULL);

  gst_buffer_unref (buf);

  /* boundary: exactly one past NNS_TENSOR_SIZE_EXTRA_LIMIT must also be rejected */
  buf = build_extra_tensors_buffer (17, 4);
  ASSERT_TRUE (buf != NULL);

  mirror = map_extra_tensors_info (buf, &mem, &map);
  ASSERT_TRUE (mirror != NULL);
  mirror->num_extra_tensors = NNS_TENSOR_SIZE_EXTRA_LIMIT + 1;
  gst_memory_unmap (mem, &map);

  EXPECT_EQ (gst_tensor_buffer_get_count (buf), (guint) NNS_TENSOR_MEMORY_MAX);

  gst_buffer_unref (buf);
}

/**
 * @brief Test tensor buffer util (forged magic should degrade to NNS_TENSOR_MEMORY_MAX)
 */
TEST (commonUtil, tensorBufferForgedExtraMagic_n)
{
  GstBuffer *buf;
  GstMemory *mem;
  GstMapInfo map;
  TestTensorExtraInfo *mirror;

  buf = build_extra_tensors_buffer (17, 4);
  ASSERT_TRUE (buf != NULL);

  mirror = map_extra_tensors_info (buf, &mem, &map);
  ASSERT_TRUE (mirror != NULL);
  mirror->magic = 0xdeadbeef;
  gst_memory_unmap (mem, &map);

  EXPECT_EQ (gst_tensor_buffer_get_count (buf), (guint) NNS_TENSOR_MEMORY_MAX);

  gst_buffer_unref (buf);
}

/**
 * @brief Test tensor buffer util (forged reserved size must not overrun the mapped block)
 */
TEST (commonUtil, tensorBufferForgedExtraReserved_n)
{
  GstBuffer *buf;
  GstMemory *mem;
  GstMapInfo map;
  TestTensorExtraInfo *mirror;

  /* case 1: absurdly large reserved value */
  buf = build_extra_tensors_buffer (17, 4);
  ASSERT_TRUE (buf != NULL);

  mirror = map_extra_tensors_info (buf, &mem, &map);
  ASSERT_TRUE (mirror != NULL);
  mirror->reserved = G_MAXUINT64;
  gst_memory_unmap (mem, &map);

  EXPECT_TRUE (gst_tensor_buffer_get_nth_memory (buf, NNS_TENSOR_MEMORY_MAX - 1) == NULL);
  EXPECT_TRUE (gst_tensor_buffer_get_nth_memory (buf, NNS_TENSOR_MEMORY_MAX) == NULL);

  gst_buffer_unref (buf);

  /* case 2: reserved slightly larger than the mapped block */
  buf = build_extra_tensors_buffer (17, 4);
  ASSERT_TRUE (buf != NULL);

  mirror = map_extra_tensors_info (buf, &mem, &map);
  ASSERT_TRUE (mirror != NULL);
  mirror->reserved = map.size + 1;
  gst_memory_unmap (mem, &map);

  EXPECT_TRUE (gst_tensor_buffer_get_nth_memory (buf, NNS_TENSOR_MEMORY_MAX - 1) == NULL);
  EXPECT_TRUE (gst_tensor_buffer_get_nth_memory (buf, NNS_TENSOR_MEMORY_MAX) == NULL);

  gst_buffer_unref (buf);
}

/**
 * @brief Test tensor buffer util (forged tensor size must not overrun the mapped block)
 */
TEST (commonUtil, tensorBufferForgedExtraSize_n)
{
  GstBuffer *buf;
  GstMemory *mem;
  GstMapInfo map;
  TestTensorExtraInfo *mirror;

  buf = build_extra_tensors_buffer (18, 4);
  ASSERT_TRUE (buf != NULL);

  mirror = map_extra_tensors_info (buf, &mem, &map);
  ASSERT_TRUE (mirror != NULL);
  EXPECT_EQ (mirror->num_extra_tensors, 2U);
  /* forge the size of the 17th tensor (infos[0]) to overrun the block */
  mirror->infos[0].dimension[0] = G_MAXUINT32;
  gst_memory_unmap (mem, &map);

  /* index NNS_TENSOR_MEMORY_MAX (16): caught by the final bound check */
  EXPECT_TRUE (gst_tensor_buffer_get_nth_memory (buf, NNS_TENSOR_MEMORY_MAX) == NULL);
  /* index NNS_TENSOR_MEMORY_MAX + 1 (17): caught by the in-loop bound check */
  EXPECT_TRUE (gst_tensor_buffer_get_nth_memory (buf, NNS_TENSOR_MEMORY_MAX + 1) == NULL);

  gst_buffer_unref (buf);
}

/**
 * @brief Internal util function to build a tensor buffer of @a num_tensors
 *        flexible tensors, appended one by one via
 *        gst_tensor_buffer_append_memory (). The i-th tensor holds (i + 1)
 *        uint8 elements of the value (i % 256) behind its meta header, so its
 *        size and its content both identify it.
 */
static GstBuffer *
build_extra_flex_tensors_buffer (guint num_tensors)
{
  GstBuffer *buf;
  guint i;

  buf = gst_buffer_new ();

  for (i = 0; i < num_tensors; i++) {
    GstTensorMetaInfo meta;
    GstTensorInfo tinfo;
    GstMemory *mem;
    GstMapInfo map;
    gsize hsize, dsize;

    gst_tensor_meta_info_init (&meta);
    meta.type = _NNS_UINT8;
    meta.dimension[0] = i + 1;
    meta.format = _NNS_TENSOR_FORMAT_FLEXIBLE;

    hsize = gst_tensor_meta_info_get_header_size (&meta);
    dsize = gst_tensor_meta_info_get_data_size (&meta);

    mem = gst_allocator_alloc (NULL, hsize + dsize, NULL);
    if (!gst_memory_map (mem, &map, GST_MAP_WRITE)) {
      gst_memory_unref (mem);
      gst_buffer_unref (buf);
      return NULL;
    }
    gst_tensor_meta_info_update_header (&meta, map.data);
    memset (map.data + hsize, (guint8) (i % 256), dsize);
    gst_memory_unmap (mem, &map);

    gst_tensor_info_init (&tinfo);
    gst_tensor_meta_info_convert (&meta, &tinfo);

    if (!gst_tensor_buffer_append_memory (buf, mem, &tinfo)) {
      gst_buffer_unref (buf);
      return NULL;
    }
  }

  return buf;
}

/**
 * @brief Test tensor buffer util (flexible tensors past NNS_TENSOR_MEMORY_MAX)
 */
TEST (commonUtil, tensorBufferExtraFlexTensors)
{
  GstBuffer *buf;
  guint i;
  const guint num_tensors = NNS_TENSOR_MEMORY_MAX + 4;

  buf = build_extra_flex_tensors_buffer (num_tensors);
  ASSERT_TRUE (buf != NULL);

  EXPECT_EQ (gst_tensor_buffer_get_count (buf), num_tensors);

  for (i = 0; i < num_tensors; i++) {
    GstTensorMetaInfo meta;
    GstMemory *res_mem;
    GstMapInfo map;
    gsize hsize, j;

    res_mem = gst_tensor_buffer_get_nth_memory (buf, i);
    ASSERT_TRUE (res_mem != NULL);

    ASSERT_TRUE (gst_tensor_meta_info_parse_memory (&meta, res_mem));
    EXPECT_EQ (meta.type, _NNS_UINT8);
    EXPECT_EQ (meta.dimension[0], i + 1);
    EXPECT_EQ (meta.format, (guint32) _NNS_TENSOR_FORMAT_FLEXIBLE);

    hsize = gst_tensor_meta_info_get_header_size (&meta);
    ASSERT_TRUE (gst_memory_map (res_mem, &map, GST_MAP_READ));
    EXPECT_EQ (map.size, hsize + (gsize) (i + 1));
    for (j = hsize; j < map.size; j++)
      EXPECT_EQ (map.data[j], (guint8) (i % 256));
    gst_memory_unmap (res_mem, &map);

    gst_memory_unref (res_mem);
  }

  gst_buffer_unref (buf);
}

/**
 * @brief Test tensor buffer util (forged size of a flexible extra tensor)
 */
TEST (commonUtil, tensorBufferExtraFlexForgedSize_n)
{
  GstBuffer *buf;
  GstMemory *mem;
  GstMapInfo map;
  TestTensorExtraInfo *mirror;

  buf = build_extra_flex_tensors_buffer (NNS_TENSOR_MEMORY_MAX + 2);
  ASSERT_TRUE (buf != NULL);

  mirror = map_extra_tensors_info (buf, &mem, &map);
  ASSERT_TRUE (mirror != NULL);
  EXPECT_EQ (mirror->num_extra_tensors, 2U);
  mirror->infos[0].dimension[0] = G_MAXUINT32;
  gst_memory_unmap (mem, &map);

  EXPECT_TRUE (gst_tensor_buffer_get_nth_memory (buf, NNS_TENSOR_MEMORY_MAX) == NULL);
  EXPECT_TRUE (gst_tensor_buffer_get_nth_memory (buf, NNS_TENSOR_MEMORY_MAX + 1) == NULL);

  gst_buffer_unref (buf);
}

/**
 * @brief Callback for tensor sink signal. A buffer with a forged extra-tensor
 *        header should be seen as a buffer of NNS_TENSOR_MEMORY_MAX tensors.
 */
static void
forged_extra_count_pipeline_new_data_cb (GstElement *element, GstBuffer *buffer, gpointer user_data)
{
  (void) element;
  (void) user_data;

  EXPECT_EQ (gst_tensor_buffer_get_count (buffer), (guint) NNS_TENSOR_MEMORY_MAX);
  EXPECT_TRUE (gst_tensor_buffer_get_nth_memory (buffer, NNS_TENSOR_MEMORY_MAX) == NULL);
}

/**
 * @brief Test tensor buffer util (a forged extra-tensor header pushed through a real appsrc-to-tensor_sink pipeline must not drive the receiver out of bounds)
 */
TEST (commonUtil, tensorBufferForgedExtraCountPipeline_n)
{
  GstElement *pipeline, *appsrc, *sinkx;
  GstBuffer *buf;
  GstMemory *mem;
  GstMapInfo map;
  TestTensorExtraInfo *mirror;
  guint received = 0U;
  GstFlowReturn flow_ret;

  /* flexible caps declare no tensor size, so the forged buffer is not rejected */
  pipeline = gst_parse_launch ("appsrc name=appsrc caps=other/tensors,format=flexible,framerate=(fraction)0/1 ! "
                               "tensor_sink name=sinkx async=false sync=false",
      NULL);
  ASSERT_TRUE (pipeline != nullptr);

  appsrc = gst_bin_get_by_name (GST_BIN (pipeline), "appsrc");
  ASSERT_TRUE (appsrc != nullptr);
  sinkx = gst_bin_get_by_name (GST_BIN (pipeline), "sinkx");
  ASSERT_TRUE (sinkx != nullptr);

  g_signal_connect (sinkx, "new-data",
      (GCallback) forged_extra_count_pipeline_new_data_cb, NULL);
  g_signal_connect (sinkx, "new-data", (GCallback) count_output, &received);

  buf = build_extra_tensors_buffer (17, 4);
  ASSERT_TRUE (buf != NULL);

  mirror = map_extra_tensors_info (buf, &mem, &map);
  ASSERT_TRUE (mirror != NULL);
  mirror->num_extra_tensors = 100000;
  gst_memory_unmap (mem, &map);

  EXPECT_EQ (setPipelineStateSync (pipeline, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT), 0);

  /* gst_app_src_push_buffer () takes ownership of buf */
  flow_ret = gst_app_src_push_buffer (GST_APP_SRC (appsrc), buf);
  EXPECT_EQ (flow_ret, GST_FLOW_OK);
  EXPECT_TRUE (wait_pipeline_process_buffers (&received, 1U, TEST_TIMEOUT_LIMIT_MS));

  EXPECT_EQ (setPipelineStateSync (pipeline, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT), 0);

  EXPECT_EQ (received, 1U);

  gst_object_unref (appsrc);
  gst_object_unref (sinkx);
  gst_object_unref (pipeline);
}

/**
 * @brief Internal util function to get the type of the i-th tensor of the
 *        static streams built by set_static_extra_config ().
 */
static tensor_type
static_extra_tensor_type (guint i)
{
  return (i % 2U) ? _NNS_FLOAT32 : _NNS_UINT8;
}

/**
 * @brief Internal util function to get the size of the i-th tensor of the
 *        static streams built by set_static_extra_config ().
 */
static gsize
static_extra_tensor_size (guint i)
{
  return (gsize) (i % 7U + 1U)
         * gst_tensor_get_element_size (static_extra_tensor_type (i));
}

/**
 * @brief Internal util function to set @a config to a static stream of
 *        @a num_tensors uint8 and float32 tensors of 1 to 7 elements.
 */
static void
set_static_extra_config (GstTensorsConfig *config, guint num_tensors)
{
  guint i;

  gst_tensors_config_init (config);
  config->info.format = _NNS_TENSOR_FORMAT_STATIC;
  config->info.num_tensors = num_tensors;
  config->rate_n = 0;
  config->rate_d = 1;

  for (i = 0; i < num_tensors; i++) {
    GstTensorInfo *info = gst_tensors_info_get_nth_info (&config->info, i);

    info->type = static_extra_tensor_type (i);
    info->dimension[0] = i % 7U + 1U;
  }
}

/**
 * @brief Internal util function to build a buffer of the tensors of
 *        @a config, appended one by one via gst_tensor_buffer_append_memory ().
 *        Every byte of the i-th tensor is (i % 256).
 */
static GstBuffer *
build_static_extra_buffer (GstTensorsConfig *config)
{
  GstBuffer *buf = gst_buffer_new ();
  guint i;

  for (i = 0; i < config->info.num_tensors; i++) {
    GstTensorInfo *info = gst_tensors_info_get_nth_info (&config->info, i);
    gsize size = static_extra_tensor_size (i);
    GstMemory *mem = gst_allocator_alloc (NULL, size, NULL);
    GstMapInfo map;

    if (!gst_memory_map (mem, &map, GST_MAP_WRITE)) {
      gst_memory_unref (mem);
      gst_buffer_unref (buf);
      return NULL;
    }
    memset (map.data, (int) (i % 256U), map.size);
    gst_memory_unmap (mem, &map);

    if (!gst_tensor_buffer_append_memory (buf, mem, info)) {
      gst_buffer_unref (buf);
      return NULL;
    }
  }

  GST_BUFFER_PTS (buf) = 0;
  return buf;
}

/**
 * @brief Internal util function to check that @a buf holds the tensors of
 *        @a config with the bytes build_static_extra_buffer () wrote.
 */
static void
check_static_extra_buffer (GstBuffer *buf, GstTensorsConfig *config)
{
  guint i;
  gsize j;

  ASSERT_EQ (gst_tensor_buffer_get_count (buf), config->info.num_tensors);

  for (i = 0; i < config->info.num_tensors; i++) {
    GstMemory *mem = gst_tensor_buffer_get_nth_memory (buf, i);
    GstMapInfo map;

    ASSERT_TRUE (mem != NULL) << "tensor " << i;
    ASSERT_TRUE (gst_memory_map (mem, &map, GST_MAP_READ));
    EXPECT_EQ (map.size, static_extra_tensor_size (i)) << "tensor " << i;
    for (j = 0; j < map.size; j++)
      EXPECT_EQ (map.data[j], (guint8) (i % 256U)) << "tensor " << i;
    gst_memory_unmap (mem, &map);
    gst_memory_unref (mem);
  }
}

/**
 * @brief Test tensor buffer util (static config of more tensors than memories)
 * @details A buffer of 16 memories whose last one carries the extra tensors,
 *          and the same bytes merged into a single memory, are both split
 *          back into the tensors of the config.
 */
TEST (commonUtil, createStaticExtraTensorBuffer)
{
  const guint counts[] = { NNS_TENSOR_MEMORY_MAX + 1, NNS_TENSOR_MEMORY_MAX + 4,
    NNS_TENSOR_SIZE_LIMIT };
  GstTensorsConfig config;
  GstBuffer *in, *merged, *out;
  gsize size;
  guint c;

  for (c = 0; c < G_N_ELEMENTS (counts); c++) {
    SCOPED_TRACE (counts[c]);
    set_static_extra_config (&config, counts[c]);

    in = build_static_extra_buffer (&config);
    ASSERT_TRUE (in != NULL);
    ASSERT_EQ (gst_buffer_n_memory (in), (guint) NNS_TENSOR_MEMORY_MAX);
    size = gst_buffer_get_size (in);

    merged = gst_buffer_new ();
    gst_buffer_append_memory (merged, gst_buffer_get_all_memory (in));

    out = gst_tensor_buffer_from_config (in, &config);
    ASSERT_TRUE (out != NULL);
    EXPECT_EQ (gst_buffer_n_memory (out), (guint) NNS_TENSOR_MEMORY_MAX);
    EXPECT_EQ (gst_buffer_get_size (out), size);
    ASSERT_NO_FATAL_FAILURE (check_static_extra_buffer (out, &config));
    gst_buffer_unref (out);

    out = gst_tensor_buffer_from_config (merged, &config);
    ASSERT_TRUE (out != NULL);
    EXPECT_EQ (gst_buffer_n_memory (out), (guint) NNS_TENSOR_MEMORY_MAX);
    EXPECT_EQ (gst_buffer_get_size (out), size);
    ASSERT_NO_FATAL_FAILURE (check_static_extra_buffer (out, &config));
    gst_buffer_unref (out);

    gst_tensors_config_free (&config);
  }
}

/**
 * @brief Test tensor buffer util (static extra tensors without the extra header)
 * @details A single memory of the bytes of the tensors alone is too short for
 *          the config. Padded by the size of the header but without it, the
 *          split leaves the extra tensors in the last memory, unreadable.
 */
TEST (commonUtil, createStaticExtraTensorBufferNoHeader_n)
{
  GstTensorsConfig config;
  GstBuffer *out;
  gsize size;

  set_static_extra_config (&config, NNS_TENSOR_MEMORY_MAX + 4);
  size = gst_tensors_info_get_size (&config.info, -1);

  out = gst_tensor_buffer_from_config (gst_buffer_new_allocate (NULL, size, NULL), &config);
  EXPECT_TRUE (out == NULL);

  out = gst_tensor_buffer_from_config (
      gst_buffer_new_wrapped (g_malloc0 (size + sizeof (TestTensorExtraInfo)),
          size + sizeof (TestTensorExtraInfo)),
      &config);
  ASSERT_TRUE (out != NULL);
  EXPECT_EQ (gst_buffer_n_memory (out), (guint) NNS_TENSOR_MEMORY_MAX);
  EXPECT_EQ (gst_tensor_buffer_get_count (out), (guint) NNS_TENSOR_MEMORY_MAX);
  EXPECT_TRUE (gst_tensor_buffer_get_nth_memory (out, NNS_TENSOR_MEMORY_MAX) == NULL);
  gst_buffer_unref (out);

  gst_tensors_config_free (&config);
}

/**
 * @brief Internal util function to create a harness of tensor_mux whose
 *        first sink pad has the caps of @a config.
 */
static GstHarness *
static_extra_mux_harness_new (GstTensorsConfig *config)
{
  GstHarness *h = gst_harness_new_with_padnames ("tensor_mux", "sink_0", "src");
  GstBus *bus = gst_bus_new ();

  /* GST_ELEMENT_ERROR needs a bus to reach the application. */
  gst_element_set_bus (h->element, bus);
  gst_object_unref (bus);

  g_object_set (h->element, "sync-mode", "nosync", NULL);
  gst_harness_set_src_caps (h, gst_tensors_caps_from_config (config));
  return h;
}

/**
 * @brief Internal util function to free a harness made by
 *        static_extra_mux_harness_new () and tell whether the element posted
 *        an error. The bus goes first, as its messages hold the element.
 */
static gboolean
static_extra_mux_harness_teardown (GstHarness *h)
{
  GstBus *bus = gst_element_get_bus (h->element);
  GstMessage *msg = gst_bus_pop_filtered (bus, GST_MESSAGE_ERROR);
  gboolean posted = (msg != NULL);

  if (msg)
    gst_message_unref (msg);
  gst_object_unref (bus);

  gst_element_set_bus (h->element, NULL);
  gst_harness_teardown (h);
  return posted;
}

/**
 * @brief Test tensor buffer util (tensor_mux collects static extra tensors)
 */
TEST (commonUtil, createStaticExtraTensorBufferMux)
{
  const guint counts[] = { NNS_TENSOR_MEMORY_MAX + 4, NNS_TENSOR_SIZE_LIMIT };
  GstTensorsConfig config;
  GstHarness *h;
  GstBuffer *in, *out;
  guint c;

  for (c = 0; c < G_N_ELEMENTS (counts); c++) {
    SCOPED_TRACE (counts[c]);
    set_static_extra_config (&config, counts[c]);
    in = build_static_extra_buffer (&config);
    ASSERT_TRUE (in != NULL);

    h = static_extra_mux_harness_new (&config);
    EXPECT_EQ (gst_harness_push (h, in), GST_FLOW_OK);

    out = gst_harness_try_pull (h);
    EXPECT_TRUE (out != NULL);
    if (out != NULL) {
      EXPECT_NO_FATAL_FAILURE (check_static_extra_buffer (out, &config));
      gst_buffer_unref (out);
    }

    EXPECT_FALSE (static_extra_mux_harness_teardown (h));
    gst_tensors_config_free (&config);
  }
}

/**
 * @brief Test tensor buffer util (tensor_mux refuses static extra tensors without the extra header)
 */
TEST (commonUtil, createStaticExtraTensorBufferMuxNoHeader_n)
{
  GstTensorsConfig config;
  GstHarness *h;
  GstBuffer *in;
  gsize size;

  set_static_extra_config (&config, NNS_TENSOR_MEMORY_MAX + 4);
  size = gst_tensors_info_get_size (&config.info, -1);

  /* too short for the config */
  h = static_extra_mux_harness_new (&config);
  in = gst_buffer_new_allocate (NULL, size, NULL);
  GST_BUFFER_PTS (in) = 0;
  EXPECT_EQ (gst_harness_push (h, in), GST_FLOW_ERROR);
  EXPECT_EQ (gst_harness_buffers_received (h), 0U);
  EXPECT_TRUE (static_extra_mux_harness_teardown (h));

  /* split into NNS_TENSOR_MEMORY_MAX tensors, fewer than the config */
  h = static_extra_mux_harness_new (&config);
  in = gst_buffer_new_wrapped (g_malloc0 (size + sizeof (TestTensorExtraInfo)),
      size + sizeof (TestTensorExtraInfo));
  GST_BUFFER_PTS (in) = 0;
  EXPECT_EQ (gst_harness_push (h, in), GST_FLOW_ERROR);
  EXPECT_EQ (gst_harness_buffers_received (h), 0U);
  EXPECT_TRUE (static_extra_mux_harness_teardown (h));

  gst_tensors_config_free (&config);
}

/**
 * @brief Test tensor dimension validation check util
 */
TEST (commonUtil, tensorDimensionIsValid)
{
  tensor_dim dim;
  gint i;

  dim[0] = 3;
  dim[1] = 280;
  dim[2] = 40;
  dim[3] = 1;

  for (i = 4; i < NNS_TENSOR_RANK_LIMIT; i++) {
    dim[i] = 0;
  }

  EXPECT_TRUE (gst_tensor_dimension_is_valid (dim));
}

/**
 * @brief Test tensor dimension validation check util
 */
TEST (commonUtil, tensorDimensionIsValid_n)
{
  tensor_dim dim;
  gint i;

  dim[0] = 3;
  dim[1] = 280;
  dim[2] = 40;
  dim[3] = 0;

  for (i = 4; i < NNS_TENSOR_RANK_LIMIT; i++) {
    dim[i] = 1;
  }

  EXPECT_FALSE (gst_tensor_dimension_is_valid (dim));
}

/**
 * @brief Test tensor dimension compare util
 */
TEST (commonUtil, tensorDimensionIsEqual)
{
  tensor_dim dim1, dim2;
  gint i;

  dim1[0] = dim2[0] = 3;
  dim1[1] = dim2[1] = 280;
  dim1[2] = dim2[2] = 40;
  dim1[3] = dim2[3] = 1;

  for (i = 4; i < NNS_TENSOR_RANK_LIMIT; i++) {
    dim1[i] = 0;
    dim2[i] = 1;
  }

  EXPECT_TRUE (gst_tensor_dimension_is_equal (dim1, dim2));
}

/**
 * @brief Test tensor dimension compare util
 */
TEST (commonUtil, tensorDimensionIsEqual_n)
{
  tensor_dim dim1, dim2;
  gint i;

  dim1[0] = dim2[0] = 3;
  dim1[1] = dim2[1] = 280;
  dim1[2] = dim2[2] = 40;
  dim1[3] = dim2[3] = 1;
  dim1[4] = 0;
  dim2[4] = 2;

  for (i = 5; i < NNS_TENSOR_RANK_LIMIT; i++) {
    dim1[i] = 0;
    dim2[i] = 1;
  }

  EXPECT_FALSE (gst_tensor_dimension_is_equal (dim1, dim2));
}

/**
 * @brief Test tensor dimension compare util
 */
TEST (commonUtil, tensorDimensionIsEqualInvalid_n)
{
  tensor_dim dim1, dim2;
  gint i;

  dim1[0] = dim2[0] = 3;
  dim1[1] = dim2[1] = 4;
  dim1[2] = dim2[2] = 0;
  dim1[3] = dim2[3] = 1;

  for (i = 5; i < NNS_TENSOR_RANK_LIMIT; i++) {
    dim1[i] = dim2[i] = 0;
  }

  EXPECT_FALSE (gst_tensor_dimension_is_equal (dim1, dim2));
}

/**
 * @brief Test for parsing tensor dimension.
 */
TEST (commonUtil, tensorDimensionParseInvalidParam01_n)
{
  tensor_dim dim = { 0 };

  EXPECT_EQ (0U, gst_tensor_parse_dimension (NULL, dim));
}

/**
 * @brief Test for dimension rank utils.
 */
TEST (commonUtil, tensorDimensionGetRank)
{
  tensor_dim dim = { 0 };

  EXPECT_EQ (0U, gst_tensor_dimension_get_min_rank (dim));

  dim[0] = dim[1] = dim[2] = 3;
  dim[3] = 1;

  EXPECT_EQ (4U, gst_tensor_dimension_get_rank (dim));
  EXPECT_EQ (3U, gst_tensor_dimension_get_min_rank (dim));
}

/**
 * @brief Test for error util.
 */
TEST (commonUtil, errorMessage)
{
  const gchar err_message[] = "Adding error message for test";

  /* error message */
  _nnstreamer_error_clean ();
  _nnstreamer_error_write (err_message);

  EXPECT_STREQ (err_message, _nnstreamer_error ());

  _nnstreamer_error_clean ();
  EXPECT_EQ (NULL, _nnstreamer_error ());
}

/**
 * @brief Test that a returned error string survives a later error write.
 */
TEST (commonUtil, errorMessageKeptAfterWrite)
{
  const char *first, *second;

  _nnstreamer_error_clean ();
  _nnstreamer_error_write ("first error %d", 1);
  first = _nnstreamer_error ();
  ASSERT_NE (nullptr, first);

  _nnstreamer_error_write ("second error %d", 2);
  EXPECT_STREQ ("first error 1", first);

  second = _nnstreamer_error ();
  ASSERT_NE (nullptr, second);
  EXPECT_STREQ ("second error 2", second);

  _nnstreamer_error_clean ();
}

/**
 * @brief Test that an error string is reported only once.
 */
TEST (commonUtil, errorMessageReportedOnce_n)
{
  const char *first;

  _nnstreamer_error_clean ();
  _nnstreamer_error_write ("reported once");
  first = _nnstreamer_error ();
  ASSERT_NE (nullptr, first);

  EXPECT_EQ (nullptr, _nnstreamer_error ());
  EXPECT_STREQ ("reported once", first);

  _nnstreamer_error_clean ();
  EXPECT_EQ (nullptr, _nnstreamer_error ());
}

/**
 * @brief Thread body that writes a new error and reads it back.
 */
static gpointer
error_write_and_read (gpointer user_data)
{
  gboolean *ok = (gboolean *) user_data;
  const char *msg;

  _nnstreamer_error_write ("error from another thread");
  msg = _nnstreamer_error ();
  *ok = (msg != NULL && g_str_equal (msg, "error from another thread"));

  return NULL;
}

/**
 * @brief Test that another thread's error neither changes nor frees the string held by this thread.
 */
TEST (commonUtil, errorMessageOtherThread)
{
  const char *mine;
  gboolean ok = FALSE;
  GThread *thread;

  _nnstreamer_error_clean ();
  _nnstreamer_error_write ("error of this thread");
  mine = _nnstreamer_error ();
  ASSERT_NE (nullptr, mine);

  thread = g_thread_new ("error_writer", error_write_and_read, &ok);
  g_thread_join (thread);

  EXPECT_TRUE (ok);
  EXPECT_STREQ ("error of this thread", mine);
  EXPECT_EQ (nullptr, _nnstreamer_error ());

  _nnstreamer_error_clean ();
}

#define ERROR_RACE_THREADS (4)
#define ERROR_RACE_LOOPS (2000)

/**
 * @brief Thread body that keeps writing its own error and checks every string it reads.
 */
static gpointer
error_race_body (gpointer user_data)
{
  guint *torn = (guint *) user_data;
  guint i;

  for (i = 0; i < ERROR_RACE_LOOPS; i++) {
    const char *msg;
    gchar *copy;

    const char *mine = (i % 2) ? "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA" :
                                 "BBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBB";

    _nnstreamer_error_write ("%s", mine);
    msg = _nnstreamer_error ();
    if (msg == NULL)
      continue;

    copy = g_strdup (msg);
    g_thread_yield ();
    if (!g_str_equal (copy, msg) || (strspn (msg, "A") != 40 && strspn (msg, "B") != 64)
        || (msg[0] == 'A' && msg[40] != '\0') || (msg[0] == 'B' && msg[64] != '\0'))
      g_atomic_int_inc (torn);
    g_free (copy);
  }

  return NULL;
}

/**
 * @brief Test that concurrent writers never hand a reader a torn or changing error string.
 */
TEST (commonUtil, errorMessageConcurrent)
{
  GThread *threads[ERROR_RACE_THREADS];
  guint torn = 0;
  guint i;

  _nnstreamer_error_clean ();

  for (i = 0; i < ERROR_RACE_THREADS; i++)
    threads[i] = g_thread_new ("error_race", error_race_body, &torn);
  for (i = 0; i < ERROR_RACE_THREADS; i++)
    g_thread_join (threads[i]);

  EXPECT_EQ (0U, torn);
  _nnstreamer_error_clean ();
}

#define ERROR_ONCE_READERS (8)
#define ERROR_ONCE_ROUNDS (200)

/**
 * @brief Shared state of the competing-reader test.
 */
typedef struct {
  gint ready; /**< readers waiting for the start signal */
  gint go; /**< start signal */
  gint reported; /**< non-NULL reads in this round */
} error_once_round_s;

/**
 * @brief Thread body that waits for the start signal and reads the last error once.
 */
static gpointer
error_once_reader (gpointer user_data)
{
  error_once_round_s *round = (error_once_round_s *) user_data;

  g_atomic_int_inc (&round->ready);
  while (!g_atomic_int_get (&round->go))
    g_thread_yield ();

  if (_nnstreamer_error () != NULL)
    g_atomic_int_inc (&round->reported);

  return NULL;
}

/**
 * @brief Test that competing readers get one error exactly once.
 */
TEST (commonUtil, errorMessageReportedOnceConcurrent)
{
  GThread *threads[ERROR_ONCE_READERS];
  guint r, i, duplicated = 0, missed = 0;

  for (r = 0; r < ERROR_ONCE_ROUNDS; r++) {
    error_once_round_s round = { 0, 0, 0 };

    _nnstreamer_error_clean ();
    _nnstreamer_error_write ("round %u", r);

    for (i = 0; i < ERROR_ONCE_READERS; i++)
      threads[i] = g_thread_new ("error_once", error_once_reader, &round);
    while (g_atomic_int_get (&round.ready) < ERROR_ONCE_READERS)
      g_thread_yield ();
    g_atomic_int_set (&round.go, 1);
    for (i = 0; i < ERROR_ONCE_READERS; i++)
      g_thread_join (threads[i]);

    if (round.reported > 1)
      duplicated++;
    else if (round.reported < 1)
      missed++;
  }

  EXPECT_EQ (0U, duplicated);
  EXPECT_EQ (0U, missed);
  _nnstreamer_error_clean ();
}

/**
 * @brief Thread body that bumps the counter after a short delay.
 */
static gpointer
bump_counter (gpointer user_data)
{
  guint *count = (guint *) user_data;

  g_usleep (TEST_DEFAULT_SLEEP_TIME * 3);
  g_atomic_int_inc (count);

  return NULL;
}

/**
 * @brief Test that an already-satisfied count returns without waiting.
 */
TEST (commonUtil, waitPipelineProcessBuffers)
{
  guint count = 3U;
  gint64 best_us = G_MAXINT64;
  guint i;

  for (i = 0; i < 5U; ++i) {
    gint64 start_us = g_get_monotonic_time ();

    EXPECT_TRUE (wait_pipeline_process_buffers (&count, 3U, TEST_TIMEOUT_LIMIT_MS));

    best_us = MIN (best_us, g_get_monotonic_time () - start_us);
  }

  /** One un-preempted run is enough to show the helper checks before sleeping.
   *  Widening the bound instead would hide the very tick it has to detect. */
  EXPECT_LT (best_us, (gint64) TEST_DEFAULT_SLEEP_TIME);
}

/**
 * @brief Test that the count reached from another thread is observed.
 */
TEST (commonUtil, waitPipelineProcessBuffersAsync)
{
  guint count = 0U;
  GThread *worker = g_thread_new ("bump", bump_counter, &count);

  ASSERT_TRUE (worker != NULL);

  EXPECT_TRUE (wait_pipeline_process_buffers (&count, 1U, TEST_TIMEOUT_LIMIT_MS));
  EXPECT_GE (count, 1U);

  g_thread_join (worker);
}

/**
 * @brief Test that a count which is never reached fails on timeout.
 * @note The filter unit tests rely on FALSE here to catch a buffer that never
 *       arrives; a helper that reported success would make them vacuous again.
 */
TEST (commonUtil, waitPipelineProcessBuffers_n)
{
  guint count = 0U;
  const guint timeout_ms = 100U;
  gint64 elapsed_ms;
  gint64 start_us = g_get_monotonic_time ();

  EXPECT_FALSE (wait_pipeline_process_buffers (&count, 1U, timeout_ms));

  elapsed_ms = (g_get_monotonic_time () - start_us) / 1000;
  EXPECT_GE (elapsed_ms, (gint64) timeout_ms);
  EXPECT_LT (elapsed_ms, (gint64) TEST_TIMEOUT_LIMIT_MS);
}

/**
 * @brief Test that count_output bumps the counter it is handed, once per call.
 */
TEST (commonUtil, countOutput)
{
  guint count = 0U;

  count_output (NULL, NULL, &count);
  EXPECT_EQ (count, 1U);

  count_output (NULL, NULL, &count);
  count_output (NULL, NULL, &count);
  EXPECT_EQ (count, 3U);
}

/**
 * @brief Shared state for the count_output pipeline tests.
 */
typedef struct {
  guint count;
  guint checked;
  guint out_of_order;
} count_output_test_data;

/**
 * @brief Checking handler connected before count_output.
 * @details Records whether count_output had already run for this buffer,
 *          which is exactly what its connection-order note rules out.
 */
static void
check_before_count (GstElement *element, GstBuffer *buffer, gpointer user_data)
{
  count_output_test_data *data = (count_output_test_data *) user_data;
  (void) element;
  (void) buffer;

  if ((guint) g_atomic_int_get (&data->count) != data->checked)
    data->out_of_order++;
  data->checked++;
}

/**
 * @brief Build a pipeline that delivers num_buffers tensors to a tensor_sink named sink.
 */
static GstElement *
build_count_output_pipeline (guint num_buffers)
{
  gchar *desc = g_strdup_printf ("videotestsrc num-buffers=%u ! video/x-raw,width=16,height=16,format=RGB,framerate=30/1 ! tensor_converter ! tensor_sink name=sink",
      num_buffers);
  GstElement *pipeline = gst_parse_launch (desc, NULL);

  g_free (desc);
  return pipeline;
}

/**
 * @brief Test count_output as a tensor_sink handler feeding wait_pipeline_process_buffers.
 * @details Also pins the connection-order guarantee the helper's note relies on:
 *          the handler connected first sees the count before it is bumped.
 */
TEST (commonUtil, countOutputPipeline)
{
  const guint num_buffers = 3U;
  count_output_test_data data = { 0U, 0U, 0U };
  GstElement *pipeline = build_count_output_pipeline (num_buffers);
  GstElement *sink;

  ASSERT_TRUE (pipeline != nullptr);
  sink = gst_bin_get_by_name (GST_BIN (pipeline), "sink");
  ASSERT_TRUE (sink != nullptr);

  g_signal_connect (sink, "new-data", (GCallback) check_before_count, &data);
  g_signal_connect (sink, "new-data", (GCallback) count_output, &data.count);

  EXPECT_EQ (setPipelineStateSync (pipeline, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT), 0);
  EXPECT_TRUE (wait_pipeline_process_buffers (&data.count, num_buffers, TEST_TIMEOUT_LIMIT_MS));
  EXPECT_EQ (setPipelineStateSync (pipeline, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT), 0);

  EXPECT_EQ (data.count, num_buffers);
  EXPECT_EQ (data.checked, num_buffers);
  EXPECT_EQ (data.out_of_order, 0U);

  gst_object_unref (sink);
  gst_object_unref (pipeline);
}

/**
 * @brief Test that a pipeline delivering no buffer leaves the count at zero and times out the waiter.
 */
TEST (commonUtil, countOutputPipelineNoBuffer_n)
{
  guint count = 0U;
  GstElement *pipeline = build_count_output_pipeline (0U);
  GstElement *sink;

  ASSERT_TRUE (pipeline != nullptr);
  sink = gst_bin_get_by_name (GST_BIN (pipeline), "sink");
  ASSERT_TRUE (sink != nullptr);

  g_signal_connect (sink, "new-data", (GCallback) count_output, &count);

  EXPECT_EQ (setPipelineStateSync (pipeline, GST_STATE_PLAYING, UNITTEST_STATECHANGE_TIMEOUT), 0);
  EXPECT_FALSE (wait_pipeline_process_buffers (&count, 1U, 200U));
  EXPECT_EQ (setPipelineStateSync (pipeline, GST_STATE_NULL, UNITTEST_STATECHANGE_TIMEOUT), 0);

  EXPECT_EQ (count, 0U);

  gst_object_unref (sink);
  gst_object_unref (pipeline);
}

static thread_local bool hook_split_pad_empty = false;
static thread_local int hook_split_pad_empty_calls = 0;

/**
 * @brief Interposed g_strsplit(): while hook_split_pad_empty is set on the
 *        calling thread, the vector for an empty string has a non-NULL
 *        pointer after its terminator, as uninitialised allocator memory
 *        may have.
 */
extern "C" gchar **
g_strsplit (const gchar *string, const gchar *delimiter, gint max_tokens)
{
  static auto real = (gchar * *(*) (const gchar *, const gchar *, gint))
      dlsym (RTLD_NEXT, "g_strsplit");
  gchar **strv;

  if (!real)
    abort ();

  strv = real (string, delimiter, max_tokens);
  if (hook_split_pad_empty && strv && strv[0] == NULL) {
    hook_split_pad_empty_calls++;
    strv = g_renew (gchar *, strv, 2);
    strv[1] = (gchar *) "7";
  }

  return strv;
}

/**
 * @brief Test for parsing valid basepad sync options.
 */
TEST (commonTimeSync, setOptionBasepad)
{
  tensor_time_sync_data sync = {};
  gchar option1[] = "1:500";
  gchar option2[] = "2";
  gchar option3[] = ":300";

  sync.mode = SYNC_BASEPAD;

  sync.option = option1;
  EXPECT_TRUE (gst_tensor_time_sync_set_option_data (&sync));
  EXPECT_EQ (sync.data_basepad.sink_id, 1U);
  EXPECT_EQ (sync.data_basepad.duration, 500U);

  sync.option = option2;
  EXPECT_TRUE (gst_tensor_time_sync_set_option_data (&sync));
  EXPECT_EQ (sync.data_basepad.sink_id, 2U);
  EXPECT_EQ (sync.data_basepad.duration, (GstClockTime) G_MAXINT);

  sync.option = option3;
  EXPECT_TRUE (gst_tensor_time_sync_set_option_data (&sync));
  EXPECT_EQ (sync.data_basepad.sink_id, 0U);
  EXPECT_EQ (sync.data_basepad.duration, 300U);
}

/**
 * @brief Test that an empty basepad sync option gives the defaults and
 *        does not read past the end of the split vector (#4960 A5).
 */
TEST (commonTimeSync, setOptionBasepadEmpty_n)
{
  tensor_time_sync_data sync = {};
  gchar option[] = "";

  sync.mode = SYNC_BASEPAD;
  sync.option = option;
  sync.data_basepad.sink_id = 3U;
  sync.data_basepad.duration = 3U;

  hook_split_pad_empty_calls = 0;
  hook_split_pad_empty = true;
  EXPECT_TRUE (gst_tensor_time_sync_set_option_data (&sync));
  hook_split_pad_empty = false;

  EXPECT_EQ (sync.data_basepad.sink_id, 0U);
  EXPECT_EQ (sync.data_basepad.duration, (GstClockTime) G_MAXINT);

  if (hook_split_pad_empty_calls == 0)
    GTEST_SKIP () << "GLib calls from libnnstreamer are not interposable here.";
}

/**
 * @brief Test for sync option data with no option or an invalid mode.
 */
TEST (commonTimeSync, setOptionInvalid_n)
{
  tensor_time_sync_data sync = {};
  gchar option[] = "1:500";

  sync.mode = SYNC_BASEPAD;
  sync.option = NULL;
  EXPECT_FALSE (gst_tensor_time_sync_set_option_data (&sync));

  sync.mode = SYNC_END;
  sync.option = option;
  EXPECT_FALSE (gst_tensor_time_sync_set_option_data (&sync));
}

/**
 * @brief Test for the element typecast, converting between supported types.
 */
TEST (commonTensorData, rawTypecast)
{
  uint8_t u8 = 200U;
  int16_t i16 = -3;
  float f32 = 7.9f;
  double f64 = 0.0;
  uint32_t u32 = 0U;

  EXPECT_TRUE (gst_tensor_data_raw_typecast (&u8, _NNS_UINT8, &u32, _NNS_UINT32));
  EXPECT_EQ (u32, 200U);
  EXPECT_TRUE (gst_tensor_data_raw_typecast (&f32, _NNS_FLOAT32, &u32, _NNS_UINT32));
  EXPECT_EQ (u32, 7U);
  EXPECT_TRUE (gst_tensor_data_raw_typecast (&i16, _NNS_INT16, &f64, _NNS_FLOAT64));
  EXPECT_DOUBLE_EQ (f64, -3.0);
  EXPECT_TRUE (gst_tensor_data_raw_typecast (&u8, _NNS_UINT8, &u8, _NNS_UINT8));
  EXPECT_EQ (u8, 200U);
}

/**
 * @brief Test for the element typecast, an unknown input type is refused.
 * @details Without the fix the typecast asserts on the type left by the failed set.
 */
TEST (commonTensorData, rawTypecastUnknownInType_n)
{
  uint32_t in = 5U, out = 9U;

  EXPECT_FALSE (gst_tensor_data_raw_typecast (
      &in, (tensor_type) (_NNS_END + 1), &out, _NNS_UINT32));
  EXPECT_FALSE (gst_tensor_data_raw_typecast (
      &in, (tensor_type) (_NNS_END + 1), &out, _NNS_FLOAT32));
  EXPECT_EQ (out, 9U);
}

/**
 * @brief Test for the element typecast, an unknown output type is refused.
 */
TEST (commonTensorData, rawTypecastUnknownOutType_n)
{
  uint32_t in = 5U, out = 9U;

  EXPECT_FALSE (gst_tensor_data_raw_typecast (
      &in, _NNS_UINT32, &out, (tensor_type) (_NNS_END + 1)));
  EXPECT_EQ (out, 9U);
}

/**
 * @brief Test for the typecast of tensor data holding an unknown type.
 */
TEST (commonTensorData, typecastUnknownType_n)
{
  tensor_data_s td;

  td.type = (tensor_type) (_NNS_END + 1);
  td.data._int64_t = 0;
  EXPECT_FALSE (gst_tensor_data_typecast (&td, _NNS_INT32));

  td.type = _NNS_END;
  EXPECT_FALSE (gst_tensor_data_typecast (&td, _NNS_UINT64));
}

/**
 * @brief Test for the average and standard deviation of a tensor.
 */
TEST (commonTensorData, rawAverageStd)
{
  int16_t data[4] = { 1, 3, 5, 7 };
  tensor_dim dim = { 2U, 2U, 1U, 1U };
  gdouble *avg = NULL, *std = NULL, *avgs = NULL, *stds = NULL;

  ASSERT_TRUE (gst_tensor_data_raw_average (data, sizeof (data), _NNS_INT16, &avg));
  EXPECT_DOUBLE_EQ (*avg, 4.0);
  ASSERT_TRUE (gst_tensor_data_raw_std (data, sizeof (data), _NNS_INT16, avg, &std));
  EXPECT_DOUBLE_EQ (*std, 2.2360679774997898); /* sqrt (5) */

  ASSERT_TRUE (gst_tensor_data_raw_average_per_channel (
      data, sizeof (data), _NNS_INT16, dim, &avgs));
  EXPECT_DOUBLE_EQ (avgs[0], 3.0);
  EXPECT_DOUBLE_EQ (avgs[1], 5.0);
  ASSERT_TRUE (gst_tensor_data_raw_std_per_channel (
      data, sizeof (data), _NNS_INT16, dim, avgs, &stds));
  EXPECT_DOUBLE_EQ (stds[0], 2.0);
  EXPECT_DOUBLE_EQ (stds[1], 2.0);

  g_free (avg);
  g_free (std);
  g_free (avgs);
  g_free (stds);
}

/**
 * @brief Test for the average and standard deviation, an unknown type is refused.
 * @details Without the fix the element size is 0 and the helpers divide by zero.
 */
TEST (commonTensorData, rawAverageStdUnknownType_n)
{
  uint32_t data[4] = { 1U, 2U, 3U, 4U };
  tensor_dim dim = { 2U, 2U, 1U, 1U };
  const tensor_type types[2] = { (tensor_type) (_NNS_END + 1), (tensor_type) -1 };
  gdouble avg = 2.5, avgs[2] = { 2.0, 3.0 };
  gdouble *result = NULL;

  for (const tensor_type type : types) {
    EXPECT_FALSE (gst_tensor_data_raw_average (data, sizeof (data), type, &result));
    EXPECT_FALSE (gst_tensor_data_raw_std (data, sizeof (data), type, &avg, &result));
    EXPECT_FALSE (gst_tensor_data_raw_average_per_channel (
        data, sizeof (data), type, dim, &result));
    EXPECT_FALSE (gst_tensor_data_raw_std_per_channel (
        data, sizeof (data), type, dim, avgs, &result));
    EXPECT_TRUE (result == NULL);
  }
}

#ifdef FLOAT16_SUPPORT
/**
 * @brief Test for the element typecast and the average of float16 data.
 */
TEST (commonTensorData, float16Typecast)
{
  float16 data[2] = { (float16) 3.0f, (float16) 5.0f };
  uint32_t u32 = 0U;
  gdouble *avg = NULL;

  EXPECT_TRUE (gst_tensor_data_raw_typecast (&data[0], _NNS_FLOAT16, &u32, _NNS_UINT32));
  EXPECT_EQ (u32, 3U);

  ASSERT_TRUE (gst_tensor_data_raw_average (data, sizeof (data), _NNS_FLOAT16, &avg));
  EXPECT_DOUBLE_EQ (*avg, 4.0);
  g_free (avg);
}

/**
 * @brief Cast a float16 value to the given type with the raw typecast.
 * @param bits The IEEE 754 binary16 bits of the input.
 * @details float16 is not used as a parameter or return type: arm (32b)
 *          compilers may refuse it. A float16 result is read back from the
 *          _uint16_t member, which shares its bytes.
 */
static tensor_element
_f16_cast_to (uint16_t bits, tensor_type type)
{
  float16 in;
  tensor_element out;

  memcpy (&in, &bits, sizeof (in));
  memset (&out, 0xa5, sizeof (out));
  EXPECT_TRUE (gst_tensor_data_raw_typecast (&in, _NNS_FLOAT16, &out, type));
  return out;
}

/**
 * @brief Cast a value of the given type to float16 with the raw typecast.
 * @return The IEEE 754 binary16 bits of the result.
 */
static uint16_t
_f16_cast_from (const tensor_element *in, tensor_type type)
{
  tensor_element copy = *in;
  uint16_t out = 0xa5a5U;

  EXPECT_TRUE (gst_tensor_data_raw_typecast (&copy, type, &out, _NNS_FLOAT16));
  return out;
}

/**
 * @brief Test for the element typecast from float16 to every tensor type.
 * @details A float value cast to an unsigned type goes through the signed type
 *          of the same width, so -3.5 reads back as 2^n - 3, not as 0.
 */
TEST (commonTensorData, float16TypecastToAllTypes)
{
  const uint16_t neg = 0xc300U; /* -3.5 */
  const uint16_t pos = 0x564cU; /* 100.75 */

  EXPECT_EQ (_f16_cast_to (neg, _NNS_INT8)._int8_t, -3);
  EXPECT_EQ (_f16_cast_to (neg, _NNS_UINT8)._uint8_t, 253U);
  EXPECT_EQ (_f16_cast_to (neg, _NNS_INT16)._int16_t, -3);
  EXPECT_EQ (_f16_cast_to (neg, _NNS_UINT16)._uint16_t, 65533U);
  EXPECT_EQ (_f16_cast_to (neg, _NNS_INT32)._int32_t, -3);
  EXPECT_EQ (_f16_cast_to (neg, _NNS_UINT32)._uint32_t, 4294967293U);
  EXPECT_EQ (_f16_cast_to (neg, _NNS_INT64)._int64_t, -3);
  EXPECT_EQ (_f16_cast_to (neg, _NNS_UINT64)._uint64_t,
      G_GUINT64_CONSTANT (18446744073709551613));
  EXPECT_EQ (_f16_cast_to (neg, _NNS_FLOAT32)._float, -3.5f);
  EXPECT_EQ (_f16_cast_to (neg, _NNS_FLOAT64)._double, -3.5);
  EXPECT_EQ (_f16_cast_to (neg, _NNS_FLOAT16)._uint16_t, neg);

  EXPECT_EQ (_f16_cast_to (pos, _NNS_INT8)._int8_t, 100);
  EXPECT_EQ (_f16_cast_to (pos, _NNS_UINT8)._uint8_t, 100U);
  EXPECT_EQ (_f16_cast_to (pos, _NNS_INT16)._int16_t, 100);
  EXPECT_EQ (_f16_cast_to (pos, _NNS_UINT16)._uint16_t, 100U);
  EXPECT_EQ (_f16_cast_to (pos, _NNS_INT32)._int32_t, 100);
  EXPECT_EQ (_f16_cast_to (pos, _NNS_UINT32)._uint32_t, 100U);
  EXPECT_EQ (_f16_cast_to (pos, _NNS_INT64)._int64_t, 100);
  EXPECT_EQ (_f16_cast_to (pos, _NNS_UINT64)._uint64_t, 100U);
  EXPECT_EQ (_f16_cast_to (pos, _NNS_FLOAT32)._float, 100.75f);
  EXPECT_EQ (_f16_cast_to (pos, _NNS_FLOAT64)._double, 100.75);
  EXPECT_EQ (_f16_cast_to (pos, _NNS_FLOAT16)._uint16_t, pos);
}

/**
 * @brief Test for the element typecast from every tensor type to float16.
 * @details 2049 is halfway between two float16 values and rounds to the even
 *          one, 2048; 0.1f rounds to the nearest float16, 0.0999755859375.
 */
TEST (commonTensorData, float16TypecastFromAllTypes)
{
  tensor_element in;

  in._int8_t = -7;
  EXPECT_EQ (_f16_cast_from (&in, _NNS_INT8), 0xc700U);
  in._uint8_t = 200U;
  EXPECT_EQ (_f16_cast_from (&in, _NNS_UINT8), 0x5a40U);
  in._int16_t = -1000;
  EXPECT_EQ (_f16_cast_from (&in, _NNS_INT16), 0xe3d0U);
  in._uint16_t = 2049U;
  EXPECT_EQ (_f16_cast_from (&in, _NNS_UINT16), 0x6800U);
  in._int32_t = -65504;
  EXPECT_EQ (_f16_cast_from (&in, _NNS_INT32), 0xfbffU);
  in._uint32_t = 65504U;
  EXPECT_EQ (_f16_cast_from (&in, _NNS_UINT32), 0x7bffU);
  in._int64_t = -12;
  EXPECT_EQ (_f16_cast_from (&in, _NNS_INT64), 0xca00U);
  in._uint64_t = 4096U;
  EXPECT_EQ (_f16_cast_from (&in, _NNS_UINT64), 0x6c00U);
  in._float = 0.1f;
  EXPECT_EQ (_f16_cast_from (&in, _NNS_FLOAT32), 0x2e66U);
  in._double = 1.5;
  EXPECT_EQ (_f16_cast_from (&in, _NNS_FLOAT64), 0x3e00U);
  in._uint16_t = 0x3c00U; /* 1.0 */
  EXPECT_EQ (_f16_cast_from (&in, _NNS_FLOAT16), 0x3c00U);
}

/**
 * @brief Test for the typecast of float16 tensor data to an unsigned type.
 * @details The data ends with the requested type, not the signed type of the
 *          intermediate step, whose value has the same bytes.
 */
TEST (commonTensorData, float16TypecastDataToUnsigned)
{
  const struct {
    tensor_type type;
    uint64_t value;
  } cases[] = {
    { _NNS_UINT8, 253U },
    { _NNS_UINT16, 65533U },
    { _NNS_UINT32, 4294967293U },
    { _NNS_UINT64, G_GUINT64_CONSTANT (18446744073709551613) },
  };
  tensor_data_s td;
  uint16_t in = 0xc300U; /* -3.5 */

  for (const auto &c : cases) {
    ASSERT_TRUE (gst_tensor_data_set (&td, _NNS_FLOAT16, &in));
    EXPECT_TRUE (gst_tensor_data_typecast (&td, c.type));
    EXPECT_EQ (td.type, c.type);
    switch (c.type) {
      case _NNS_UINT8:
        EXPECT_EQ (td.data._uint8_t, c.value);
        break;
      case _NNS_UINT16:
        EXPECT_EQ (td.data._uint16_t, c.value);
        break;
      case _NNS_UINT32:
        EXPECT_EQ (td.data._uint32_t, c.value);
        break;
      default:
        EXPECT_EQ (td.data._uint64_t, c.value);
        break;
    }
  }
}

/**
 * @brief Test for the element typecast of float16 to and from an unknown type.
 */
TEST (commonTensorData, float16TypecastUnknownType_n)
{
  const tensor_type unknown = (tensor_type) (_NNS_END + 1);
  uint16_t f16 = 0xc300U; /* -3.5 */
  uint64_t other = G_GUINT64_CONSTANT (0xa5a5a5a5a5a5a5a5);
  tensor_data_s td;

  EXPECT_FALSE (gst_tensor_data_raw_typecast (&f16, _NNS_FLOAT16, &other, unknown));
  EXPECT_EQ (other, G_GUINT64_CONSTANT (0xa5a5a5a5a5a5a5a5));
  EXPECT_FALSE (gst_tensor_data_raw_typecast (&other, unknown, &f16, _NNS_FLOAT16));
  EXPECT_EQ (f16, 0xc300U);

  ASSERT_TRUE (gst_tensor_data_set (&td, _NNS_FLOAT16, &f16));
  EXPECT_FALSE (gst_tensor_data_typecast (&td, unknown));
  EXPECT_EQ (td.type, _NNS_FLOAT16);
  EXPECT_EQ (td.data._uint16_t, 0xc300U);
}
#else
/**
 * @brief Test for the element typecast, float16 is refused without float16 support.
 * @details Without the fix the typecast from float16 asserts.
 */
TEST (commonTensorData, float16TypecastUnsupported_n)
{
  uint16_t f16 = 0x4200U; /* 3.0 */
  uint32_t u32 = 9U;
  float f32 = 1.0f;

  EXPECT_FALSE (gst_tensor_data_raw_typecast (&f16, _NNS_FLOAT16, &u32, _NNS_UINT32));
  EXPECT_FALSE (gst_tensor_data_raw_typecast (&f16, _NNS_FLOAT16, &f32, _NNS_FLOAT32));
  EXPECT_FALSE (gst_tensor_data_raw_typecast (&f16, _NNS_FLOAT16, &f16, _NNS_FLOAT16));
  EXPECT_FALSE (gst_tensor_data_raw_typecast (&f32, _NNS_FLOAT32, &f16, _NNS_FLOAT16));
  EXPECT_EQ (u32, 9U);
  EXPECT_EQ (f16, 0x4200U);
}

/**
 * @brief Test for the element typecast, float16 to and from every tensor type
 *        is refused without float16 support.
 * @details The same input casts to float64, so the refusal comes from float16.
 */
TEST (commonTensorData, float16TypecastAllTypesUnsupported_n)
{
  const tensor_type types[] = { _NNS_INT8, _NNS_UINT8, _NNS_INT16, _NNS_UINT16,
    _NNS_INT32, _NNS_UINT32, _NNS_INT64, _NNS_UINT64, _NNS_FLOAT32, _NNS_FLOAT64 };
  const uint64_t pattern = G_GUINT64_CONSTANT (0x40a5a5a5a5a5a5a5);
  uint16_t f16 = 0xc300U; /* -3.5 */
  uint64_t other;
  double f64;

  for (const tensor_type type : types) {
    other = pattern;
    EXPECT_FALSE (gst_tensor_data_raw_typecast (&f16, _NNS_FLOAT16, &other, type));
    EXPECT_EQ (other, pattern);

    EXPECT_FALSE (gst_tensor_data_raw_typecast (&other, type, &f16, _NNS_FLOAT16));
    EXPECT_EQ (f16, 0xc300U);
    EXPECT_TRUE (gst_tensor_data_raw_typecast (&other, type, &f64, _NNS_FLOAT64));
  }
}

/**
 * @brief Test for the typecast of float16 tensor data without float16 support.
 * @details The data is set directly, as the setter refuses float16. Without
 *          the fix the typecast from float16 asserts.
 */
TEST (commonTensorData, float16TypecastDataUnsupported_n)
{
  const tensor_type targets[]
      = { _NNS_INT32, _NNS_UINT32, _NNS_FLOAT32, _NNS_FLOAT64, _NNS_UINT64 };
  tensor_data_s td;

  for (const tensor_type target : targets) {
    td.type = _NNS_FLOAT16;
    td.data._int64_t = 0x4200; /* 3.0 */
    EXPECT_FALSE (gst_tensor_data_typecast (&td, target));
    EXPECT_EQ (td.type, _NNS_FLOAT16);
    EXPECT_EQ (td.data._int64_t, 0x4200);
  }
}

/**
 * @brief Test for the average and standard deviation, float16 is refused without float16 support.
 * @details Without the fix the per-element typecast asserts.
 */
TEST (commonTensorData, float16AverageStdUnsupported_n)
{
  uint16_t data[4] = { 0x3c00U, 0x4000U, 0x4200U, 0x4400U };
  tensor_dim dim = { 2U, 2U, 1U, 1U };
  gdouble avg = 2.5, avgs[2] = { 2.0, 3.0 };
  gdouble *result = NULL;

  EXPECT_FALSE (gst_tensor_data_raw_average (data, sizeof (data), _NNS_FLOAT16, &result));
  EXPECT_FALSE (gst_tensor_data_raw_std (data, sizeof (data), _NNS_FLOAT16, &avg, &result));
  EXPECT_FALSE (gst_tensor_data_raw_average_per_channel (
      data, sizeof (data), _NNS_FLOAT16, dim, &result));
  EXPECT_FALSE (gst_tensor_data_raw_std_per_channel (
      data, sizeof (data), _NNS_FLOAT16, dim, avgs, &result));
  EXPECT_TRUE (result == NULL);
}
#endif

/**
 * @brief Main function for unit test.
 */
int
main (int argc, char **argv)
{
  int ret = -1;
  try {
    testing::InitGoogleTest (&argc, argv);
  } catch (...) {
    g_warning ("catch 'testing::internal::<unnamed>::ClassUniqueToAlwaysTrue'");
  }

  gst_init (&argc, &argv);

  try {
    ret = RUN_ALL_TESTS ();
  } catch (...) {
    g_warning ("catch `testing::internal::GoogleTestFailureException`");
  }

  return ret;
}
