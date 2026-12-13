---
title: TensorFlow Lite delegates
...

# Hardware acceleration with TensorFlow Lite delegates

TensorFlow Lite hands a model, or the parts of it a delegate supports, to a
hardware-specific backend called a delegate (GPU, NNAPI, XNNPACK, a vendor
library, ...). This guide describes how an application selects a delegate for
the TensorFlow Lite sub-plugin of `tensor_filter`, through a pipeline
description or through the ML API, and what happens when the delegate is not
available.

Everything here applies to the TensorFlow Lite 2.x sub-plugin,
`ext/nnstreamer/tensor_filter/tensor_filter_tensorflow_lite.cc`:

- On Linux distributions it is registered as `tensorflow2-lite`.
  `framework=tensorflow-lite` and `ML_NNFW_TYPE_TENSORFLOW_LITE` pick the
  first installed entry of `subplugin_priority` in the `[tensorflow-lite]`
  section of `nnstreamer.ini`, which lists `tensorflow2-lite` before
  `tensorflow1-lite`. `framework=auto` picks it for a `.tflite` model
  through `framework_priority_tflite`.
- The Android build of the ML API registers the same source as
  `tensorflow-lite`.
- The deprecated TensorFlow Lite 1.x sub-plugin, `tensorflow1-lite`, is built
  from the same file without any delegate. Every delegate request below is
  ignored there with a warning.

The LiteRT sub-plugin (`framework=litert`) has its own accelerator options and
is not covered here; see its entry in the
[sub-plugin list](https://github.com/nnstreamer/nnstreamer/blob/main/ext/nnstreamer/tensor_filter/README.md#litert).

## Summary

| Delegate | Select with | Built in when |
| --- | --- | --- |
| XNNPACK (optimized CPU kernels) | `custom=Delegate:XNNPACK` | meson: the TensorFlow Lite library links `TfLiteXNNPackDelegateCreate` ("xnnpack delegate") |
| GPU (OpenCL) | `custom=Delegate:GPU`, or `accelerator=true:gpu` without a `Delegate` | meson: the library links the GPU delegate V2 ("gpu delegate") |
| NNAPI (Android) | `custom=Delegate:NNAPI` | meson: the library links `tflite::StatefulNnApiDelegate` ("nnapi delegate") |
| External delegate library | `custom=Delegate:External,ExtDelegateLib:<path>` | meson: the library links the external delegate ("external delegate") |
| Qualcomm QNN | `custom=Delegate:QNN,QNNBackend:<HTP\|DSP\|GPU>` | the build defines `TFLITE_QNN_DELEGATE_SUPPORTED` (no meson check; see below) |

Without a `Delegate` custom option and without `accelerator=true:gpu`, no
delegate is used: TensorFlow Lite runs the model with its built-in CPU
kernels.

## Build-time conditions

There is no meson option per delegate. When the `tflite2-support` option
builds the sub-plugin, `ext/nnstreamer/tensor_filter/meson.build` tries to
link a small program against the TensorFlow Lite library for each delegate
and defines the corresponding macro if it links:

| meson check | Macro |
| --- | --- |
| `Checking if "xnnpack delegate" ... links` | `TFLITE_XNNPACK_DELEGATE_SUPPORTED` |
| `Checking if "gpu delegate" ... links` | `TFLITE_GPU_DELEGATE_SUPPORTED` |
| `Checking if "nnapi delegate" ... links` | `TFLITE_NNAPI_DELEGATE_SUPPORTED` |
| `Checking if "external delegate" ... links` | `TFLITE_EXTERNAL_DELEGATE_SUPPORTED` |

So which delegates are available depends only on the TensorFlow Lite library
the sub-plugin is built against. The `meson setup` output shows the result
(`YES` or `NO`) of each check. For example, the `tensorflow2-lite-dev` 2.15
package of the nnstreamer PPA passes all four checks on Ubuntu 22.04 x86_64.

The QNN delegate has no meson check: no build file in this repository defines
`TFLITE_QNN_DELEGATE_SUPPORTED`. The Android build of the ML API
([nnstreamer/api](https://github.com/nnstreamer/api),
`java/android/nnstreamer/src/main/jni/Android-tensorflow-lite.mk`) enables
the NNAPI, GPU and XNNPACK delegates by default, and the QNN delegate with
`build-nnstreamer-android.sh --enable_tflite_qnn_delegate=yes` (arm64-v8a
only, with the Qualcomm QNN delegate headers and libraries supplied
separately). That build does not define `TFLITE_EXTERNAL_DELEGATE_SUPPORTED`,
so `Delegate:External` is ignored there with a warning. Another build that
links the QNN TensorFlow Lite delegate must define the macro itself and
provide `QNN/TFLiteDelegate/QnnTFLiteDelegate.h`.

## How the delegate is chosen

The sub-plugin decides once, when it opens the model:

1. If the `custom` property has a recognized `Delegate` value, that delegate
   is used.
2. Otherwise the first accelerator that `tensor_filter` resolved from the
   `accelerator` property decides: `gpu` selects the GPU delegate, and every
   other accelerator selects no delegate.

The `accelerator` property has the format `true:<list>` or `false` (see
`gst-inspect-1.0 tensor_filter`). The TensorFlow Lite sub-plugin accepts
`cpu.neon` on aarch64 and arm (`cpu.simd` on other architectures), `cpu`,
`gpu` and `npu`, plus the generic `auto` and `default`. The resolved
accelerator is:

| `accelerator` | Resolved | Delegate (without `Delegate` in `custom`) |
| --- | --- | --- |
| not set | `cpu` (the default) | none |
| `false` | `none` | none |
| `true:auto` | `cpu.neon` on aarch64 and arm with NEON, `cpu.simd` on x86_64, `cpu` elsewhere | none |
| `true` | as `true:auto`, with the warning `Using AUTO accelerator config, ...` | none |
| `true:default` | `cpu` | none |
| `true:gpu` | `gpu` | GPU |
| `true:npu` | `npu` | none |
| `true:gpu,cpu` | `gpu` (the first accepted entry) | GPU |
| `true:!npu,gpu` | `gpu` (an entry after `!` is skipped) | GPU |
| `true:edgetpu` (no accepted name in it) | as `true:auto`, with the warning `Using AUTO accelerator config, ...` | none |

The accepted names are searched for anywhere in the list, so a name that
contains one of them resolves to it without a warning: `true:npu.edgetpu`
resolves to `npu`, and `true:cpu.neon` resolves to `cpu` on x86_64.

Note that `npu` does not select NNAPI or QNN. Request those with the
`Delegate` custom option.

Both properties are read when the model is opened. Set them in the pipeline
description, or before the pipeline starts; with the single-shot ML API, pass
them to `ml_single_open*()`. Once the model is open, the sub-plugin refuses
a new `accelerator` or `custom` value: the element logs
`Cannot change accelerator to ...; the framework refused it` or
`Cannot change custom-prop to ...; the framework refused it`, and keeps the
old value and the old delegate. A model reloaded with `is-updatable=true`
uses the same delegate settings as the model it replaces.

## Custom options

`custom` is a comma-separated list of `Key:Value` pairs, for example
`custom=Delegate:XNNPACK,NumThreads:4`.

| Key | Value |
| --- | --- |
| `Delegate` | `XNNPACK`, `GPU`, `NNAPI`, `External` or `QNN` |
| `NumThreads` | Number of threads for the TensorFlow Lite interpreter. A value above the number of CPU cores is lowered to it, and 0 or a negative value keeps the TensorFlow Lite default. With XNNPACK, a value above 1 also sets the size of the XNNPACK thread pool. |
| `ExtDelegateLib` | Path of the external delegate shared library (with `Delegate:External`). |
| `ExtDelegateKeyVal` | Options passed to the external delegate, as `key1#value1;key2#value2` (with `Delegate:External`). |
| `QNNBackend` | `HTP`, `DSP` or `GPU` (with `Delegate:QNN`, required). |
| `QNNPerformanceMode` | `default`, `highperformance` or `powersaver` (with `Delegate:QNN`, optional; `default` keeps the delegate's own setting). |

Parsing rules:

- Keys and the listed values are case-insensitive, and blanks around a key or
  a value are ignored.
- A value ends at the next `:` or `,`, so a value cannot contain either
  character. In particular, `ExtDelegateLib` cannot name a path with `:` in
  it, and an `ExtDelegateKeyVal` value cannot contain `:`, `,`, `;` or `#`.
- If a key appears twice, the later valid value wins (`ExtDelegateKeyVal`
  entries are merged, and the later value of a repeated key wins).
- An entry with an unknown key is ignored with the warning
  `Unknown option (...)`, and an entry without `:` is ignored silently,
  except that a bare `CustomOp` or `CustomOpRegisterer` fails the open.

The same string is passed as the `custom` option of the ML API (see below).

## When the delegate is not available

| Situation | Result |
| --- | --- |
| The sub-plugin was built without the requested delegate | Warning `NNStreamer was built without <name> delegate. Given delegate option <name> is ignored.`; the model runs on the CPU. This includes `accelerator=true:gpu` without the GPU delegate. |
| Unknown `Delegate` value | Warning `Unknown option to set tensorflow-lite delegate (...)`; handled as if `Delegate` were not given, so `accelerator=true:gpu` still selects the GPU delegate. |
| `Delegate:External` without `ExtDelegateLib` | Warning `No shared lib for external delegate.`; handled as if `Delegate` were not given. |
| `Delegate:QNN` without a valid `QNNBackend`, with the QNN delegate built in | The model fails to open (`Please set proper QNN Backend option`). |
| The delegate cannot be applied to the model, for example the GPU delegate without a usable OpenCL driver | `Failed to apply delegate`, and the model fails to open: the pipeline does not start, or the ML API call returns `ML_ERROR_STREAMS_PIPE`. The sub-plugin does not retry on the CPU; to fall back, open the model again without the delegate. |
| `Delegate:NNAPI` where the system has no NNAPI (e.g., Linux) | With TensorFlow Lite 2.15 the model opens and runs on the CPU, without a warning. |
| `ExtDelegateLib` names a library that cannot be loaded, lacks `tflite_plugin_create_delegate ()` or `tflite_plugin_destroy_delegate ()`, or creates no delegate (e.g., because its device is missing) | An error with the path of the library, and the model fails to open as above. With `is-updatable=true`, a reload that gets no delegate fails and the loaded model stays in use. |
| The delegate supports only some operations of the model | TensorFlow Lite gives the supported part of the graph to the delegate and runs the rest on the CPU. |

With `Delegate:XNNPACK`, input and output tensors are copied to and from the
interpreter's buffers at every invoke (the sub-plugin warns about it when the
model is opened). Other delegates and no delegate use the buffers of the
stream directly.

The sub-plugin prints the resolved accelerator when it opens a model, for
example `accl = gpu`, and TensorFlow Lite prints a line such as
`INFO: Created TensorFlow Lite XNNPACK delegate for CPU.` when it creates a
delegate. The number of nodes the delegate took
(`Replacing N out of M node(s) with delegate ...`) is printed only at the
verbose log level of TensorFlow Lite 2.15, so its absence in the log does not
mean the delegate was not applied.

## Examples with gst-launch-1.0

The examples use the models and the image in the source tree
(`tests/test_models`). The float MobileNet V2 model takes RGB input scaled to
[-1, 1].

XNNPACK with four threads:

```bash
gst-launch-1.0 filesrc location=tests/test_models/data/orange.png ! pngdec ! \
    videoscale ! videoconvert ! video/x-raw,format=RGB,width=224,height=224 ! \
    tensor_converter ! \
    tensor_transform mode=arithmetic option=typecast:float32,add:-127.5,div:127.5 ! \
    tensor_filter framework=tensorflow2-lite \
        model=tests/test_models/models/mobilenet_v2_1.0_224.tflite \
        custom=Delegate:XNNPACK,NumThreads:4 ! \
    tensor_sink
```

GPU, selected by the accelerator:

```bash
... ! tensor_filter framework=tensorflow2-lite model=mobilenet_v2_1.0_224.tflite \
        accelerator=true:gpu ! ...
```

The same with the custom option; if both are given, `Delegate` wins:

```bash
... ! tensor_filter framework=tensorflow2-lite model=mobilenet_v2_1.0_224.tflite \
        custom=Delegate:GPU ! ...
```

NNAPI on Android:

```bash
... ! tensor_filter framework=tensorflow-lite model=model.tflite \
        custom=Delegate:NNAPI ! ...
```

An external delegate library with two options (quoted, because a shell
would end the command at `;`):

```bash
... ! tensor_filter framework=tensorflow2-lite model=model.tflite \
        "custom=Delegate:External,ExtDelegateLib:/usr/lib/libvendor_delegate.so,ExtDelegateKeyVal:device#0;priority#high" ! ...
```

The QNN delegate on the HTP backend (an Android build with the QNN delegate):

```bash
... ! tensor_filter framework=tensorflow-lite model=model.tflite \
        custom=Delegate:QNN,QNNBackend:HTP,QNNPerformanceMode:highperformance ! ...
```

## Examples with the ML API

The ML API (C API in [nnstreamer/api](https://github.com/nnstreamer/api))
sets the same two `tensor_filter` properties.

### Single-shot inference

`ml_single_open ()` and `ml_single_open_full ()` set `accelerator` from the
`ml_nnfw_hw_e` argument, as `true:<accelerator>`, and
`ml_single_open_full ()` sets `custom` from its last argument:

| `ml_nnfw_hw_e` | `accelerator` | Delegate (without `Delegate` in `custom`) |
| --- | --- | --- |
| `ML_NNFW_HW_ANY` | `true:default` | none |
| `ML_NNFW_HW_AUTO` | `true:auto` | none |
| `ML_NNFW_HW_CPU` | `true:cpu` | none |
| `ML_NNFW_HW_CPU_SIMD`, `ML_NNFW_HW_CPU_NEON` (the same value) | `true:cpu.neon` on aarch64 and arm, `true:cpu.simd` elsewhere | none |
| `ML_NNFW_HW_GPU` | `true:gpu` | GPU |
| `ML_NNFW_HW_NPU` | `true:npu` | none |
| other `ML_NNFW_HW_NPU_*` | | `ml_single_open*()` returns `ML_ERROR_NOT_SUPPORTED`: the sub-plugin does not list them |

`ml_check_nnfw_availability ()` tells only whether the sub-plugin accepts the
accelerator. It returns `true` for `ML_NNFW_HW_GPU` even if the sub-plugin was
built without the GPU delegate.

XNNPACK with four threads:

```c
ml_single_h single;
int status;

status = ml_single_open_full (&single, "/path/to/model.tflite", NULL, NULL,
    ML_NNFW_TYPE_TENSORFLOW_LITE, ML_NNFW_HW_ANY,
    "Delegate:XNNPACK,NumThreads:4");
if (status != ML_ERROR_NONE) {
  /* The model could not be opened, e.g., the delegate failed to apply. */
}
```

GPU, selected by the hardware type:

```c
status = ml_single_open (&single, "/path/to/model.tflite", NULL, NULL,
    ML_NNFW_TYPE_TENSORFLOW_LITE, ML_NNFW_HW_GPU);
```

Falling back to the CPU when the GPU delegate cannot be applied:

```c
status = ml_single_open_full (&single, model, NULL, NULL,
    ML_NNFW_TYPE_TENSORFLOW_LITE, ML_NNFW_HW_GPU, NULL);
if (status != ML_ERROR_NONE)
  status = ml_single_open_full (&single, model, NULL, NULL,
      ML_NNFW_TYPE_TENSORFLOW_LITE, ML_NNFW_HW_CPU, NULL);
```

With `ml_single_open_with_option ()`, the keys are `models`, `nnfw`, `hw` and
`custom`:

```c
ml_option_h option;
ml_nnfw_type_e nnfw = ML_NNFW_TYPE_TENSORFLOW_LITE;

ml_option_create (&option);
ml_option_set (option, "models", (void *) "/path/to/model.tflite", NULL);
ml_option_set (option, "nnfw", &nnfw, NULL);
ml_option_set (option, "custom", (void *) "Delegate:NNAPI", NULL);
status = ml_single_open_with_option (&single, option);
ml_option_destroy (option);
```

`ml_single_get_property (single, "accelerator", &value)` and
`ml_single_get_property (single, "custom", &value)` read the strings back.
Setting them with `ml_single_set_property ()` after the model is open
returns `ML_ERROR_NONE` but changes neither the delegate nor the value read
back (see "How the delegate is chosen"); close the handle and open the model
again instead.

### Pipeline

A pipeline sets the properties in its description:

```c
ml_pipeline_h pipe;

status = ml_pipeline_construct (
    "appsrc name=srcx ! "
    "other/tensors,num_tensors=1,types=float32,dimensions=3:224:224:1,format=static,framerate=0/1 ! "
    "tensor_filter framework=tensorflow-lite model=/path/to/model.tflite "
    "custom=Delegate:XNNPACK,NumThreads:4 ! "
    "tensor_sink name=sinkx",
    NULL, NULL, &pipe);
```

`tensor_filter` opens the model as soon as it needs the tensor information,
which may already be while `ml_pipeline_construct ()` links the elements (as
in this example, where the caps after `appsrc` are fixed). So a delegate that
cannot be applied makes `ml_pipeline_construct ()` or, otherwise,
`ml_pipeline_start ()` return `ML_ERROR_STREAMS_PIPE`.

The ML Service API takes the same string as the `custom` member of its
single-shot configuration; see
[AI integration on Tizen](AI-integration-on-Tizen.md).
