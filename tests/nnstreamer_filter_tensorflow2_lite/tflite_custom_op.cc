/* SPDX-License-Identifier: LGPL-2.1-only */
/**
 * @file    tflite_custom_op.cc
 * @date    7 Dec 2026
 * @brief   TensorFlow Lite custom-op library for tests of the CustomOp option
 * @see     http://github.com/nnstreamer/nnstreamer
 * @author  MyungJoo Ham <myungjoo.ham@samsung.com>
 * @bug     No known bugs
 *
 * Provides the custom op "NnsTestAffine" of
 * tests/test_models/models/custom_op_affine.tflite, which no TensorFlow Lite
 * build has a kernel for. Each registerer adds a kernel with a different
 * arithmetic, so the output tells which registerer the sub-plugin called:
 *  - nnstreamer_tflite_register_custom_ops (the default name): y = 2x + 1
 *  - nns_tflite_test_register_times_ten: y = 10x
 */

#ifdef USE_TENSORFLOW2_HEADER_PATH
#include <tensorflow2/lite/c/common.h>
#include <tensorflow2/lite/kernels/register.h>
#else
#include <tensorflow/lite/c/common.h>
#include <tensorflow/lite/kernels/register.h>
#endif

extern "C" {
void nnstreamer_tflite_register_custom_ops (tflite::MutableOpResolver *resolver);
void nns_tflite_test_register_times_ten (tflite::MutableOpResolver *resolver);
}

/**
 * @brief Check the float32 input and resize the output to its shape.
 */
static TfLiteStatus
affine_prepare (TfLiteContext *context, TfLiteNode *node)
{
  const TfLiteTensor *input;
  TfLiteTensor *output;

  if (node->inputs->size != 1 || node->outputs->size != 1)
    return kTfLiteError;

  input = &context->tensors[node->inputs->data[0]];
  output = &context->tensors[node->outputs->data[0]];
  if (input->type != kTfLiteFloat32 || output->type != kTfLiteFloat32)
    return kTfLiteError;

  return context->ResizeTensor (context, output, TfLiteIntArrayCopy (input->dims));
}

/**
 * @brief Compute y = mul * x + add for every element.
 */
static TfLiteStatus
affine_eval (TfLiteContext *context, TfLiteNode *node, float mul, float add)
{
  const TfLiteTensor *input = &context->tensors[node->inputs->data[0]];
  TfLiteTensor *output = &context->tensors[node->outputs->data[0]];
  size_t n = input->bytes / sizeof (float);

  if (output->bytes != input->bytes)
    return kTfLiteError;

  for (size_t i = 0; i < n; i++)
    output->data.f[i] = input->data.f[i] * mul + add;

  return kTfLiteOk;
}

/**
 * @brief The kernel of the default registerer: y = 2x + 1.
 */
static TfLiteStatus
affine_invoke (TfLiteContext *context, TfLiteNode *node)
{
  return affine_eval (context, node, 2.0f, 1.0f);
}

/**
 * @brief The kernel of nns_tflite_test_register_times_ten: y = 10x.
 */
static TfLiteStatus
times_ten_invoke (TfLiteContext *context, TfLiteNode *node)
{
  return affine_eval (context, node, 10.0f, 0.0f);
}

/**
 * @brief Register NnsTestAffine with the given kernel.
 */
static void
register_affine (tflite::MutableOpResolver *resolver,
    TfLiteStatus (*invoke) (TfLiteContext *, TfLiteNode *))
{
  TfLiteRegistration reg = {};

  reg.prepare = affine_prepare;
  reg.invoke = invoke;
  /* AddCustom copies the registration but keeps the name pointer */
  resolver->AddCustom ("NnsTestAffine", &reg);
}

/**
 * @brief The registerer the sub-plugin calls unless CustomOpRegisterer names another.
 */
void
nnstreamer_tflite_register_custom_ops (tflite::MutableOpResolver *resolver)
{
  register_affine (resolver, affine_invoke);
}

/**
 * @brief A registerer called only when CustomOpRegisterer names it.
 */
void
nns_tflite_test_register_times_ten (tflite::MutableOpResolver *resolver)
{
  register_affine (resolver, times_ten_invoke);
}
