/* SPDX-License-Identifier: LGPL-2.1-only */
/**
 * @file    tflite_partial_delegate.cc
 * @date    13 Dec 2026
 * @brief   TensorFlow Lite external delegate for tests, without one of the required symbols
 * @see     http://github.com/nnstreamer/nnstreamer
 * @author  MyungJoo Ham <myungjoo.ham@samsung.com>
 * @bug     No known bugs
 *
 * Built twice: with PARTIAL_DELEGATE_NO_CREATE, it has only
 * tflite_plugin_destroy_delegate (); otherwise, only
 * tflite_plugin_create_delegate (), which gives a delegate that does nothing.
 */

#include <stddef.h>

#ifdef USE_TENSORFLOW2_HEADER_PATH
#include <tensorflow2/lite/c/common.h>
#else
#include <tensorflow/lite/c/common.h>
#endif

extern "C" {
#ifdef PARTIAL_DELEGATE_NO_CREATE
void tflite_plugin_destroy_delegate (TfLiteDelegate *delegate);
#else
TfLiteDelegate *tflite_plugin_create_delegate (const char *const *options_keys,
    const char *const *options_values, size_t num_options,
    void (*report_error) (const char *));
#endif
}

#ifdef PARTIAL_DELEGATE_NO_CREATE
/**
 * @brief Destroy the delegate (external delegate interface).
 */
void
tflite_plugin_destroy_delegate (TfLiteDelegate *delegate)
{
  (void) delegate;
}
#else
/**
 * @brief Delegate prepare: take over no node.
 */
static TfLiteStatus
delegate_prepare (TfLiteContext *context, TfLiteDelegate *delegate)
{
  (void) context;
  (void) delegate;
  return kTfLiteOk;
}

/**
 * @brief Create the delegate (external delegate interface).
 */
TfLiteDelegate *
tflite_plugin_create_delegate (const char *const *options_keys, const char *const *options_values,
    size_t num_options, void (*report_error) (const char *))
{
  static TfLiteDelegate delegate = {};
  (void) options_keys;
  (void) options_values;
  (void) num_options;
  (void) report_error;

  delegate.Prepare = delegate_prepare;
  return &delegate;
}
#endif
