/**
 * GStreamer Tensor_filter, C++ Subplugin Support. (this is not a subplugin)
 * Copyright (C) 2020 MyungJoo Ham <myungjoo.ham@samsung.com>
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
 * @file	tensor_filter_support_cc.cc
 * @date	22 Jan 2020
 * @brief	Base class for tensor_filter subplugins of C++ classes.
 * @see		http://github.com/nnstreamer/nnstreamer
 * @author	MyungJoo Ham <myungjoo.ham@samsung.com>
 * @bug		No known bugs except for NYI items
 *
 * @details
 *    This is not a subplugin, but a helper for C++ subplugins.
 *    If you want to write a wrapper for neural network frameworks
 *    or a hardware adaptor in C++, this is what you want.
 *    If you want to attach a single C++ class/object as a filter
 *    (a.k.a. custom filter) to a pipeline, use tensor_filter_cpp
 */

#include <assert.h>
#include <errno.h>
#include <nnstreamer_log.h>
#include <string.h>

#include <memory>
#include <system_error>

#define NO_ANONYMOUS_NESTED_STRUCT
#include <nnstreamer_plugin_api_filter.h>
#undef NO_ANONYMOUS_NESTED_STRUCT

#include <nnstreamer_cppplugin_api_filter.hh>
#include <nnstreamer_util.h>

namespace nnstreamer
{

/******************************************************
 ** Class methods of tensor_filter_subplugin (base)  **
 ******************************************************/

#define _SANITY_CHECK (0xFACE217714DEADE7ULL)
#define _RETURN_ERR_WITH_MSG(c, m) \
  do {                             \
    nns_loge ("%s", m);            \
    return c;                      \
  } while (0);

#define GET_TFSP_WITH_CHECKS(obj, private_data)                         \
  do {                                                                  \
    try {                                                               \
      obj = get_tfsp_with_checks (private_data);                        \
    } catch (...) {                                                     \
      /** @todo Write exception handlers. */                            \
      return -EINVAL;                                                   \
      /** @todo return different error codes according to exceptions */ \
    }                                                                   \
  } while (0);

/**
 * @brief C tensor-filter wrapper callback function, "open"
 */
int
tensor_filter_subplugin::cpp_open (const GstTensorFilterProperties *prop, void **private_data)
{
  const GstTensorFilterFramework *tfsp = nnstreamer_filter_find (prop->fwname);

  assert (tfsp);
  assert (tfsp->version == GST_TENSOR_FILTER_FRAMEWORK_V1);

  /* 1. Fetch stored empty object from subplugin api (subplugin_data) */
  tensor_filter_subplugin *sp = (tensor_filter_subplugin *) tfsp->v1.subplugin_data;
  assert (sp->sanity == _SANITY_CHECK); /** tfsp is using me! */

  /* 2. Spawn another empty object and configure it; obj_ptr deletes it if configure_instance() throws */
  tensor_filter_subplugin *obj_raw;
  try {
    obj_raw = std::addressof (sp->getEmptyInstance ());
  } catch (const std::bad_alloc &e) {
    _RETURN_ERR_WITH_MSG (-ENOMEM, e.what ());
  } catch (const std::exception &e) {
    _RETURN_ERR_WITH_MSG (-EINVAL, e.what ());
  } catch (...) {
    _RETURN_ERR_WITH_MSG (-EINVAL, "Unknown exception from getEmptyInstance()");
  }
  std::unique_ptr<tensor_filter_subplugin> obj_ptr (obj_raw);
  tensor_filter_subplugin &obj = *obj_ptr;
  try {
    obj.configure_instance (prop);
  } catch (const std::bad_alloc &e) {
    _RETURN_ERR_WITH_MSG (-ENOMEM, e.what ());
  } catch (const std::invalid_argument &e) {
    _RETURN_ERR_WITH_MSG (-EINVAL, e.what ());
  } catch (const std::system_error &e) {
    _RETURN_ERR_WITH_MSG (e.code ().value () * -1, e.what ());
  } catch (const std::runtime_error &e) {
    _RETURN_ERR_WITH_MSG (-EINVAL, e.what ());
  } catch (const std::exception &e) {
    _RETURN_ERR_WITH_MSG (-EINVAL, e.what ());
  } catch (...) {
    _RETURN_ERR_WITH_MSG (-EINVAL, "Unknown exception from configure_instance()");
  }

  /** 3. Mark that this is not a representative (found by
   * nnstreamer_filter_find) empty object */
  obj.fwdesc.v1.subplugin_data = nullptr;

  /* 4. Save the object as *private_data */
  *private_data = obj_ptr.release ();

  return 0;
}

/**
 * @brief Get tensor_filter_subplugin pointer with some sanity checks
 */
tensor_filter_subplugin *
tensor_filter_subplugin::get_tfsp_with_checks (void *ptr)
{
  tensor_filter_subplugin *t = (tensor_filter_subplugin *) ptr;
  if (!t || t->sanity != _SANITY_CHECK || t->fwdesc.v1.subplugin_data != nullptr) {
    throw std::invalid_argument ("tfsp pointer is invalid");
  }

  return t;
}

/**
 * @brief C tensor-filter wrapper callback function, "close"
 */
void
tensor_filter_subplugin::cpp_close (const GstTensorFilterProperties *prop, void **private_data)
{
  tensor_filter_subplugin *obj = nullptr;
  UNUSED (prop);

  if (private_data == nullptr)
    return;

  try {
    obj = get_tfsp_with_checks (*private_data);
  } catch (...) {
    /** @todo Write exception handlers. */
  }

  if (obj)
    delete obj;

  *private_data = nullptr;
}

/**
 * @brief C V1 tensor-filter wrapper callback function, "invoke"
 */
int
tensor_filter_subplugin::cpp_invoke (const GstTensorFilterFramework *tf,
    GstTensorFilterProperties *prop, void *private_data,
    const GstTensorMemory *input, GstTensorMemory *output)
{
  tensor_filter_subplugin *obj;

  GET_TFSP_WITH_CHECKS (obj, private_data);
  UNUSED (tf);

  try {
    if (prop && prop->invoke_dynamic) {
      obj->invoke_dynamic (prop, input, output);
    } else {
      obj->invoke (input, output);
    }
  } catch (const std::invalid_argument &e) {
    _RETURN_ERR_WITH_MSG (-EINVAL, e.what ());
  } catch (const std::system_error &e) {
    _RETURN_ERR_WITH_MSG (e.code ().value () * -1, e.what ());
  } catch (const std::runtime_error &e) {
    _RETURN_ERR_WITH_MSG (-EINVAL, e.what ());
  } catch (const std::exception &e) {
    _RETURN_ERR_WITH_MSG (-EINVAL, e.what ());
  } catch (...) {
    _RETURN_ERR_WITH_MSG (-EINVAL, "Unknown exception from invoke()");
  }

  return 0;
}

/**
 * @brief C V1 tensor-filter wrapper callback function, "getFrameworkInfo"
 */
int
tensor_filter_subplugin::cpp_getFrameworkInfo (const GstTensorFilterFramework *tf,
    const GstTensorFilterProperties *prop, void *private_data,
    GstTensorFilterFrameworkInfo *fw_info)
{
  tensor_filter_subplugin *obj;

  if (private_data == nullptr) {
    /** generate an emptyInstance and make query to it */
    const GstTensorFilterFramework *tfsp = tf;

    if (tfsp == nullptr)
      tfsp = nnstreamer_filter_find (prop->fwname);

    assert (tfsp);
    assert (tfsp->version == GST_TENSOR_FILTER_FRAMEWORK_V1);

    obj = (tensor_filter_subplugin *) tfsp->v1.subplugin_data;
  } else {
    GET_TFSP_WITH_CHECKS (obj, private_data);
  }

  try {
    obj->getFrameworkInfo (*fw_info);
  } catch (const std::exception &e) {
    /** @todo Write exception handlers. */
    _RETURN_ERR_WITH_MSG (-EINVAL, e.what ());
  } catch (...) {
    _RETURN_ERR_WITH_MSG (-EINVAL, "Unknown exception from getFrameworkInfo()");
  }
  return 0;
}

/**
 * @brief C V1 tensor-filter wrapper callback function, "getModelInfo"
 */
int
tensor_filter_subplugin::cpp_getModelInfo (const GstTensorFilterFramework *tf,
    const GstTensorFilterProperties *prop, void *private_data,
    model_info_ops ops, GstTensorsInfo *in_info, GstTensorsInfo *out_info)
{
  tensor_filter_subplugin *obj;

  GET_TFSP_WITH_CHECKS (obj, private_data);
  UNUSED (tf);
  UNUSED (prop);

  if (in_info == NULL || out_info == NULL)
    return -EINVAL;

  int ret;
  try {
    ret = obj->getModelInfo (ops, *in_info, *out_info);
  } catch (const std::exception &e) {
    _RETURN_ERR_WITH_MSG (-EINVAL, e.what ());
  } catch (...) {
    _RETURN_ERR_WITH_MSG (-EINVAL, "Unknown exception from getModelInfo()");
  }

  return ret;
}

/**
 * @brief C V1 tensor-filter wrapper callback function, "eventHandler"
 */
int
tensor_filter_subplugin::cpp_eventHandler (const GstTensorFilterFramework *tf,
    const GstTensorFilterProperties *prop, void *private_data, event_ops ops,
    GstTensorFilterFrameworkEventData *data)
{
  tensor_filter_subplugin *obj;
  GstTensorFilterFrameworkEventData empty_data;

  if (private_data == nullptr
      && ((ops == RELOAD_MODEL && data == NULL) || (ops == DESTROY_NOTIFY && data != NULL))) {
    /**
     * is-updatable asks before open and wrapped output memory may outlive
     * close: let the empty object of the class answer.
     */
    if (tf == nullptr && prop != nullptr && prop->fwname != nullptr)
      tf = nnstreamer_filter_find (prop->fwname);
    if (tf == nullptr || tf->version != GST_TENSOR_FILTER_FRAMEWORK_V1)
      return -EINVAL;

    obj = (tensor_filter_subplugin *) tf->v1.subplugin_data;
    if (obj == nullptr || obj->sanity != _SANITY_CHECK)
      return -EINVAL;
  } else {
    GET_TFSP_WITH_CHECKS (obj, private_data);
  }

  if (data == NULL) {
    /* An aggregate initializer zeroes only the union's first member. */
    memset (&empty_data, 0, sizeof (empty_data));
    data = &empty_data;
  }

  int ret;
  try {
    ret = obj->eventHandler (ops, *data);
  } catch (const std::exception &e) {
    _RETURN_ERR_WITH_MSG (-EINVAL, e.what ());
  } catch (...) {
    _RETURN_ERR_WITH_MSG (-EINVAL, "Unknown exception from eventHandler()");
  }

  return ret;
}

/**
 * @brief The template for fwdesc, the C wrapper (V1) struct.
 */
const GstTensorFilterFramework tensor_filter_subplugin::fwdesc_template
    = { .version = GST_TENSOR_FILTER_FRAMEWORK_V1,
        .open = cpp_open,
        .close = cpp_close,
        { .v1 = {
              .invoke = cpp_invoke,
              .getFrameworkInfo = cpp_getFrameworkInfo,
              .getModelInfo = cpp_getModelInfo,
              .eventHandler = cpp_eventHandler,
              .subplugin_data = nullptr,
          } } };

/**
 * @brief Base constructor. The object represents a non-functional empty anchor
 */
tensor_filter_subplugin::tensor_filter_subplugin () : sanity (_SANITY_CHECK)
{
  memcpy (&fwdesc, &fwdesc_template, sizeof (fwdesc_template));
}

/**
 * @brief Base destructor. The object represents a single GST element instance in a pipeline
 */
tensor_filter_subplugin::~tensor_filter_subplugin ()
{
  /* Nothing to do */
}

/**
 * @brief Base eventHandler, which does nothing!
 */
int
tensor_filter_subplugin::eventHandler (event_ops ops, GstTensorFilterFrameworkEventData &data)
{
  UNUSED (ops);
  UNUSED (data);
  return -ENOENT;
}

} /* namespace nnstreamer */
