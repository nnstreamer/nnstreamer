---
title: NNStreamer tensor\_filter default subplugin manual
...

# List of subplugins

## Language bindings and custom function calls

You can embed arbitrary function calls in a nnstreamer pipeline with these subplugins.

### Custom/C++ (cpp)
### Custom/C (custom)
### Custom/C Simplified (custom-easy)
### Lua
### Python3
- subplugin name: 'python3'

The model is a python script defining the class ```CustomFilter``` with either ```getInputDim()``` and ```getOutputDim()```, or ```setInputDim()```, and ```invoke(input_array)```. ```tests/test_models/models/passthrough.py``` is an example. The custom property is split by spaces into the arguments of the class constructor.

```invoke()``` gets a list of 1-D numpy arrays, one for each input tensor, and returns a list of numpy arrays, one for each output tensor, each with the type and the byte size of its tensor. An output array is copied before it is pushed if it is not contiguous, if its data uses non-native byte order, if its data lies in an input tensor, or if its data pointer is the same as that of an output already given out. The copy uses native byte order and leaves the original array unchanged. Any other array is pushed without a copy, including a read-only array and a view overlapping another output, so an element after tensor\_filter must not write into such an output. Any other result, or an exception, fails the invoke and the stream stops with an error.

## Neural network frameworks

You can insert model files and their frameworks in a nnstreamer pipeline with these subplugins.

### Armnn
### Caffe2
- subplugin name: 'caffe2'

This subplugin is deprecated (#4425). Caffe2 is merged into PyTorch upstream, and current PyTorch releases no longer ship it; use the ```pytorch``` or ```onnxruntime``` subplugin instead. Opening a model with it logs a deprecation warning. If you still depend on it, please comment on #4425.

### Pytorch
- subplugin name: 'pytorch'

This subplugin runs TorchScript models (```.pt```) through LibTorch, the C++ distribution of PyTorch.

A model output that is a 0-dim tensor (a scalar) must be declared as an output of the same type and exactly one element, e.g., ```output=1```.

LibTorch ships no pkg-config file. Unpack a LibTorch release, write a ```torch.pc``` for it, point ```PKG_CONFIG_PATH``` at it and use the ```pytorch-support``` meson option. ```.github/workflows/out_of_distro_filters.yml``` is a working example; it builds the subplugin against a real LibTorch every weekday and on the pull requests that change the subplugin, its tests or the tensor_filter core. Every pull request builds and tests the subplugin against the LibTorch mock in ```tests/nnstreamer_filter_pytorch/mock```.

### Tensorflow
### Tensorflow-lite
- subplugin name: 'tensorflow1-lite'
- subplugin name: 'tensorflow2-lite'

To run a model on a GPU, NNAPI, XNNPACK, an external delegate library or the QNN delegate, see [TensorFlow Lite delegates](../../../Documentation/how-to-use-tflite-delegates.md): the ```accelerator``` and ```custom``` values, the build conditions, the fallback behavior, and examples with gst-launch and the ML API.

Custom properties (```custom=Key1:Value1,Key2:Value2```, keys are case-insensitive):
- ```NumThreads```: the number of threads of the interpreter.
- ```Delegate```: ```NNAPI```, ```GPU```, ```XNNPACK```, ```External``` or ```QNN```. ```External``` needs ```ExtDelegateLib``` (the path of the delegate library) and takes options with ```ExtDelegateKeyVal:key1#value1;key2#value2```. ```QNN``` takes ```QNNBackend``` (```HTP```, ```DSP``` or ```GPU```) and ```QNNPerformanceMode``` (```default```, ```highperformance``` or ```powersaver```).
- ```CustomOp```: the path of a shared library registering the custom ops the model uses, for a model whose custom ops are not built into the TensorFlow Lite library, e.g., ```custom=CustomOp:./libmyops.so```; like every value here, the path cannot contain ```,``` or ```:```. The sub-plugin loads the library, calls its registerer with the op resolver before building the interpreter, and keeps the library loaded as long as the interpreter. The open fails if the library or the registerer cannot be found. One library is loaded: if ```CustomOp``` is given more than once, the last one is used (with a warning), so put every op the model needs in one library, or in a registerer that calls the others.
- ```CustomOpRegisterer```: the registerer function to call in the ```CustomOp``` library. Default: ```nnstreamer_tflite_register_custom_ops```.

A registerer is an ```extern "C"``` function with the signature of the ```custom_op_registerers``` of TensorFlow Lite Python, so a library written for those works unchanged with ```CustomOpRegisterer```:
```cpp
extern "C" void
nnstreamer_tflite_register_custom_ops (tflite::MutableOpResolver *resolver)
{
  resolver->AddCustom ("MyOp", Register_MY_OP ());
}
```
Build and link the library against the same TensorFlow Lite version as the sub-plugin. A reloaded model gets the custom ops of the same option again. Filters sharing a model (```shared-tensor-filter-key```) run it with the custom ops of the filter opened last, as they do with its delegate, so give them all the same ```CustomOp``` option: a filter whose model then fails to load (for example, without the library its custom ops need) can leave the others without a working interpreter. ```tests/nnstreamer_filter_tensorflow2_lite/tflite_custom_op.cc``` is a working example.

The former ```tensorflow2-lite-custom``` subplugin, which used a custom tensorflow-lite binary, is removed (#4268); use ```tensorflow2-lite``` instead. Its meson option ```tflite2-custom-support``` is kept only so that existing build scripts passing it keep configuring. The option selects nothing, and ```-Dtflite2-custom-support=enabled``` is rejected at ```meson setup```. The option itself will be removed later (#4978), so drop it from build scripts.

### LiteRT
- subplugin name: 'litert'

This subplugin targets the LiteRT 2.x "CompiledModel" C API, the successor line of TensorFlow-Lite. It consumes the standard ```.tflite``` flatbuffer model and may coexist with the classic-Interpreter-API ```tensorflow2-lite``` subplugin, so the two runtimes can be compared on the same model in one pipeline.

Custom properties (```custom=Key1:Value1,Key2:Value2```):
- ```Accelerators```: hardware accelerators to enable: cpu, gpu, npu; combinable with '+' (e.g., ```Accelerators:npu+cpu```). Default: cpu. The standard ```accelerator``` property is also honored.
- ```Signature```: the key of the model signature to run. Default: the first signature.
- ```ZeroCopyInput```: ```true``` or ```false```, whether a large aligned input may be read in place instead of being copied (see below). Default: false.

Zero-copy: a tensor is handed to LiteRT in place instead of being copied when LiteRT keeps it in host memory of exactly the tensor's size, the tensor is at least 256 KiB, its memory is 64-byte aligned, and it ends at least 16 bytes before a page end (XNNPACK may read that far past a tensor). An input also needs ```Accelerators``` to be ```cpu``` alone, the default, and ```ZeroCopyInput:true```; the outputs of an ```invoke-dynamic``` filter are always copied. Every other tensor is copied. GStreamer's default allocator does not return 64-byte aligned memory, so tensors it allocated are copied, but a page-aligned frame that ```tensor_converter``` passes through, such as a ```v4l2src``` or dmabuf buffer, can be read in place. Inputs are read in place only on request because such memory may be mapped uncached, as on a SoC whose DMA is not cache-coherent, where reading it in place may be slower than one copy.

To build, provide the LiteRT SDK via pkg-config (```litert.pc```) or the ```LITERT_ROOT``` environment variable (expecting ```$LITERT_ROOT/lib/libLiteRt.so``` and ```$LITERT_ROOT/include/litert/c/*.h```), and use the ```litert-support``` meson option. The "install LiteRT SDK" steps in ```.github/workflows/ubuntu_clean_meson_build.yml``` and ```.github/workflows/macos.yaml``` are working examples that assemble the SDK from the official LiteRT releases (headers from ```litert_cc_sdk.zip```, the runtime library from the ```ai-edge-litert``` wheel).

### SNAP
- subplugin name: 'snap'

This subplugin is deprecated (#5182). It runs only on Samsung Android devices with SNAP (Samsung Neural Acceleration Platform) 3.0, and no build of nnstreamer has compiled it for years; use the ```tensorflow2-lite``` or ```qnn``` subplugin instead. Opening a model with it logs a deprecation warning. If you still depend on it, please comment on #5182.

### NCNN
- subplugin name: 'ncnn'
### ExecuTorch
- subplugin name: 'executorch'

This subplugin runs PyTorch models exported to the ExecuTorch ```.pte``` format, through the ExecuTorch ```Module``` API.

ExecuTorch has no distro package and publishes no prebuilt binaries for desktop Linux or macOS; its pip wheel carries headers but no runtime library. Build and install the runtime with ```tools/executorch-install.sh [install-prefix] [git-tag]``` first, then point ```PKG_CONFIG_PATH``` at ```<install-prefix>/lib/pkgconfig``` and use the ```executorch-support``` meson option. ```.github/workflows/out_of_distro_filters.yml``` is a working example.

That script exists because the pkg-config file ExecuTorch generates links the runtime alone, without the operator kernels; a subplugin built against the stock file links cleanly and then fails on the first invoke with an unregistered operator.

Outputs are written straight into the output buffers of ```tensor_filter``` when the model leaves them out of memory planning, i.e., when it is exported with ```to_executorch(ExecutorchBackendConfig(memory_planning_pass=MemoryPlanningPass(alloc_graph_output=False)))```. With the default export, outputs live in the memory-planned arena of the model and are copied out after each invoke.

Input and output tensor types are taken from the model and mapped as follows:

| ExecuTorch ```ScalarType``` | NNStreamer type |
| --- | --- |
| ```Byte```, ```Bool``` | uint8 |
| ```Char``` | int8 |
| ```Short``` | int16 |
| ```Int``` | int32 |
| ```Long``` | int64 |
| ```Float``` | float32 |
| ```Double``` | float64 |
| ```Half``` | float16, only when NNStreamer is built with ```enable-float16``` |

A model with any other type at its boundary (```BFloat16```, ```UInt16``` and wider unsigned types, the complex, ```QInt*```/```QUInt*``` and bits types) is refused when the filter opens it. A ```Bool``` tensor is passed through as uint8, so every byte fed to a ```Bool``` input must be 0 or 1; ExecuTorch kernels read it as C++ ```bool```, and any other value is undefined behavior.

### ExecuTorch Llama
- subplugin name: 'executorch-llama'

This subplugin generates text with a language model exported to ExecuTorch, through the ExecuTorch LLM runner (```TextLLMRunner```). Give exactly the model and its tokenizer (tiktoken, sentencepiece, Hugging Face ```tokenizer.json``` or llama2.c) as ```model=model.pte,tokenizer.model``` and set ```invoke-dynamic=true```. Each input buffer is a prompt, generated from the beginning; the output is a flexible uint8 tensor holding the prompt followed by the generated text. The text of the end-of-sequence tokens (e.g., ```<|end_of_text|>```, or those the model's ```get_eos_ids``` lists) is left out of the generated text unless ```keep_eos``` is set. By default, tokens are sampled at temperature 0.8 until an end-of-sequence token, or until the prompt and the text reach 128 tokens; for a model whose ```get_max_seq_len``` is below its ```get_max_context_len```, the runner applies the 128 to the generated text alone. A prompt that leaves no room to generate is an error, and so is a buffer with no text left to output (possible only with ```echo:false```). The runner also prints the text it generates and a statistics report for each buffer on the standard output.

The generation is configured with ```custom=key:value,key:value,...```, using the names of the runner's ```GenerationConfig```. Keys are case-insensitive. An unknown key or an invalid value fails to open the filter.

| Key | Default | Description |
| --- | --- | --- |
| ```max_new_tokens``` | -1 | The most tokens to generate; -1 for no limit of its own. |
| ```seq_len``` | 128 | The most tokens of the prompt and the generated text together; -1 for the model's ```get_max_context_len```. |
| ```temperature``` | 0.8 | Sampling temperature, from 0 to 1; 0 always picks the most likely token. |
| ```echo``` | true | Output the prompt in front of the generated text. |
| ```ignore_eos``` | false | Go on generating past an end-of-sequence token, up to the limits above. |
| ```keep_eos``` | false | Keep the text of the end-of-sequence tokens in the output. |
| ```num_bos``` | 0 | Beginning-of-sequence tokens to put in front of the prompt, up to 127. |
| ```num_eos``` | 0 | End-of-sequence tokens to put after the prompt, up to 127. |

Both limits apply when both are given, and the model's context always does.

With ```invoke-async=true```, the text is streamed instead: the prompt (when echoed) and the text of each generated token go out as output buffers of their own, as they are generated; the prompt goes out together with the first generated text, i.e., only once the prompt has been processed. A token's text is what the tokenizer decodes for it, so a character of several UTF-8 bytes may be split across buffers. The prompts are queued and generated in order by a thread of the filter; the queue has no bound, so prompts that come faster than they are generated pile up in memory. A prompt that the runner refuses, e.g. one that leaves no room to generate, is logged and outputs nothing; a failure later on keeps what has been output. Closing the filter stops the generation in progress after its current token and drops the prompts still queued.

It needs ExecuTorch built with the LLM runner, which ```tools/executorch-install.sh``` does, and the ```executorch-llama-support``` meson option.

### MXNET
- subplugin name: 'mxnet'

This subplugin is deprecated (#5182). Apache MXNet was retired in 2023 (its last release is 1.9.1); use the ```onnxruntime``` or ```pytorch``` subplugin instead. Opening a model with it logs a deprecation warning. If you still depend on it, please comment on #5182.

### NNFW
### ONNX Runtime
### Openvino
### TVM

## Hardware accelerators (frameworks for specific hardware)


### Vivante (Verisilicon)
- subplugin name: 'vivante'

### QNN (Qualcomm AI Engine Direct)
- subplugin name: 'qnn'
- model: two shared libraries, ```model=libQnnModel.so,libQnnHtp.so```: the model library generated by the QNN SDK (it exports ```QnnModel_composeGraphs``` and ```QnnModel_freeGraphsInfo```), then the QNN backend library (it exports ```QnnInterface_getProviders```). A model of more than one graph is refused.

The QNN SDK is not available to CI. Every pull request builds the subplugin against the reduced QNN header in ```tests/nnstreamer_filter_qnn/mock``` and runs ```unittest_filter_qnn``` with the mock model and backend libraries there.

### Movidius-ncsdk2 (Intel)
### Edgetpu (Google TPU for embedded)
### SNPE (Qualcomm NPU)

Note: due to API disruptions, there are two versions.

### Tensorrt (NVIDIA)

Note: due to API disruptions, there are two versions.

- subplugin name: 'tensorrt10': TensorRT 10 or later, with an ONNX model.
- subplugin name: 'tensorrt': TensorRT 8.x or older, with a UFF model. This subplugin is deprecated (#5182): TensorRT deprecated the UFF format and removed the UFF parser in 9.0; convert the model to ONNX and use ```tensorrt10``` instead. Opening a model with it logs a deprecation warning. If you still depend on it, please comment on #5182.

### HailoRT (Hailo NPU)
- subplugin name: 'hailort'
- model: one compiled ```.hef``` file with one network group. HailoRT 4.18 or later.
- custom properties: ```input_format``` and ```output_format``` (```auto```, ```uint8```, ```uint16```, ```float32```; ```float32``` makes HailoRT (de)quantize on the host), ```group_id``` (filters with the same id share the device through the HailoRT scheduler).
- Each virtual stream is a tensor, in the order HailoRT reports them: an NHWC frame is ```C:W:H:1```, any other layout (NCHW, NMS results, ...) a flat tensor of the frame size.
- After a failed transfer, invoke is refused until the model is opened again.
- Not built with ```tizen-hal-support```. There, Hailo NPUs need a Hailo backend of the ```tizen-hal``` subplugin, which does not exist yet (#4680).

### DeepViewRT (NXP)
- subplugin name: 'deepview-rt'

This subplugin is deprecated (#5182). NXP no longer ships DeepViewRT in its i.MX Linux BSP, and points to TensorFlow Lite with the VX delegate instead; use the ```tensorflow2-lite``` subplugin. Opening a model with it logs a deprecation warning. If you still depend on it, please comment on #5182.

### TRIx-engine (Samsung TV/CE)

## Adaptors for other pipeline frameworks

You may insert pipelines of other frameworks into nnstmreamer pipeline as well.
For example, you can embed a DALI pipeline inside your nnstreamer pipeline.

### Mediapipe
- subplugin name: 'mediapipe'

This subplugin is deprecated (#5182). It needs a MediaPipe source tree built with Bazel (```enable-mediapipe```, ```MEDIAPIPE_HOME```) and has no test; use the ```tensorflow2-lite``` or ```litert``` subplugin for the models of a MediaPipe graph instead. Opening a graph with it logs a deprecation warning. If you still depend on it, please comment on #5182.

### DALI

## Adaptors for individual usage cases

This could also be implemented as a custom subplugin

### LLAMA2
- subplugin name: 'llama2c'
- model: ```model=model.bin,tokenizer.bin```, a checkpoint and a tokenizer of [llama2.c](https://github.com/nnsuite/llama2.c), with ```invoke-dynamic=true```. Each input buffer is a prompt; the output is a flexible uint8 tensor of the generated text and its terminating NUL. Each filter loads its own model.

The subplugin itself is built only with the ```llama2c-support``` meson option, against the llama2c library. That library is not available to CI, so every pull request builds a test-only copy of the subplugin against the mock llama2c in ```tests/nnstreamer_filter_llama2c/mock``` and runs ```unittest_filter_llama2c``` on it.


# How to write a new subplugin

If you want to support a new deep neural network framework or a runtime/backend library of a new hardware accelerator, you need a new tensor-filter subplugin.

Please refer to [/Documentation/writing-subplugin-tensor-filter.md].

