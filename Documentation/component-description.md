---
title: Component description
...

# Gstreamer Stream Data Types

- other/tensor (obsolete! use ```other/tensors,num_tensors=1``` instead)
- other/tensors

Each frame of an ```other/tensor``` or ```other/tensors``` stream should have only ONE instance of other/tensor or other/tensors.

Except ```tensor_decoder```, which accepts data semantics from pipeline developers, and ```tensor_converter```, which accepts data semantics from sink pad caps, every NNStreamer tensor plugin and tensor stream should be agnostic to the data semantics. With data semantics, we know whether the corresponding tensor denotes for video, audio, text, or any other "meaningful data types". The NNStreamer elements and data-pipeline, being agnostic to such semantics, should treat every other/tensor and other/tensors as multi-dimensional arrays of general numbers. This allows inter-operability between different neural network models and frameworks. The semantics of tensors should be handled and encapsulated by their direct accessors: the pipeline writer (or the application) and the corresponding framework (and its subplugin).

# Gstreamer Elements (Plugins)

Note that "stable" does not mean that it is complete. It means that it has enough test cases and complies with the overall design; thus, "stable" features probably won't be modified extensively. Features marked "experimental" can be modified extensively due to its incomplete design and implementation or crudeness. "Planned" is still in the works so it will be released soon.

In this page, we focus on the status of each elements. For requirements and designs of each element, please refer to the README.md of the element. Refer to the papers, [ICSE2021](https://arxiv.org/pdf/2101.06371) and [ICSE2022](https://arxiv.org/abs/2201.06026) for alternative descriptions on these elements along with some figures.

- [tensor\_converter](https://github.com/nnstreamer/nnstreamer/blob/main/gst/nnstreamer/elements/gsttensor_converter.md)
  - Video (stable)
    - '''video/x-raw'''. Colorspaces of RGB, BGRx, Gray8 are supported.
    - Caution: if width is not divisible by 4, RGB/Gray8 video incurs memcpy.
  - Audio (stable)
    - '''audio/x-raw'''. Users should specify the number of frames in a single buffer, which denotes the number of frames in a single tensor frame with the property of ```frames-per-buffer```. Needs more test cases.
  - Text (stable)
    - '''text/x-raw'''. Users should specify the byte size of a single tensor frame with the property ```input-dim```. Needs more test cases.
  - Binary (stable)
    - '''application/octet-stream'''. Stream pipeline developer MUST specify the corresponding type and dimensions via properties (input-dim, input-type)
  - Custom subplugins (stable)
    - FlatBuf (stable): '''other/flatbuf-tensor''' --> '''other/tensors'''
    - ProtoBuf (stable): '''other/protobuf-tensor''' --> '''other/tensors'''
    - FlatBuf::FlatBuf (stable): '''other/flexbuf''' --> '''other/tensors'''
    - Python3 (stable): You may define your own conversion mechanism with python script.
    - Developers may add their own custom converter subplugin with the APIs defined in ```nnstreamer_plugin_api_converter.h```. Such subplugins may be added in run-time, which is supposed to be installed at the path designated by ```decoders``` path in ```nnstreamer.ini```.
- [tensor\_filter](https://github.com/nnstreamer/nnstreamer/tree/main/gst/nnstreamer/tensor_filter)
  - Main (stable)
    - Supported features
      - Fixed input/output dimensions (fixed by subplugin)
      - Flexible dimensions (output dimension determined by subplugin according to the input dimension determined by pipeline initialization)
      - Invoke subplugin with pre-allocated buffers
      - Invoke subplugin and let subplugin allocate output buffers.
      - Accept ```other/tensors``` with static and flexible format.
      - Users can add subplugins in run-time.
    - TODO: Allow to manage synchronization policies.
  - Custom-C (stable)
  - Custom-C++-Class (stable)
  - Custom-C-Easy (stable) (single function ops. basis for lambda functions in the future)
  - Custom-Python (stable) (~~2.7 and~~ 3)
  - Custom-LUA (stable)
  - Custom Native Functions (stable) (Supply custom-filter in run-time)
  - Tensorflow (stable) (1.09, 1.13, 2.3, 2.7, 2.8 tested)
  - Tensorflow-lite (stable) (1.09, 1.13, 2.3, 2.7, 2.8 tested)
      - For tensorflow-lite version 2.x, use ```tensorflow2-lite``` as the subplugin name, which allows to use both tensorflow-lite 1.x and 2.x simultaneously in a pipeline.
      - Custom ops in a separate shared library are registered at run time with ```custom=CustomOp:<library path>``` (see ```ext/nnstreamer/tensor_filter/README.md```).
  - LiteRT (new) (2.2.0 tested)
      - Targets the LiteRT 2.x CompiledModel API (the successor of tensorflow-lite); use ```litert``` as the subplugin name. It may coexist with ```tensorflow2-lite``` (classic Interpreter API) in a pipeline.
  - Caffe2 (deprecated. Use PyTorch or ONNX Runtime)
  - PyTorch (stable)
  - TVM (stable)
  - NNTrainer (stable. **maintained by its own community**)
  - TRIx NPU/Samsung (stable. **maintained by the manufacturer**)
  - Movidius-X NCS2/Intel (stable)
  - NNFW-Runtime/nnfw (stable)
  - Edge-TPU/Google (stable)
  - openVINO/Intel (stable)
  - ARMNN (stable)
  - SNPE/Qualcomm (stable for both v1 and v2)
  - QNN/Qualcomm (stable)
  - Vivante/Verisilicon (stable)
  - TensorRT/NVidia (stable. ```tensorrt10``` for TensorRT 10; ```tensorrt``` for UFF models of TensorRT 8.x or older is deprecated. Use ```tensorrt10```)
  - SNAP (deprecated. Use TensorFlow-lite or QNN)
  - DeepViewRT/NXP (deprecated. Use TensorFlow-lite)
  - ONNX Runtime (stable)
  - MXNet (deprecated. Use ONNX Runtime or PyTorch)
  - Mediapipe (deprecated. Use TensorFlow-lite or LiteRT)
  - ExecuTorch (experimental)
  - NCNN (experimental)
  - DALI/NVIDIA (experimental)
  - HailoRT/Hailo (experimental)
      - Runs a compiled ```.hef``` model with HailoRT 4.18 or later; use ```hailort``` as the subplugin name. ```custom``` takes ```input_format``` and ```output_format``` (```auto```, ```uint8```, ```uint16``` or ```float32```; ```float32``` makes HailoRT (de)quantize on the host) and ```group_id``` (filters with the same id share the device through the HailoRT scheduler). Not built when ```tizen-hal-support``` is enabled.
      - Each virtual stream is a tensor, in the order HailoRT reports them. An NHWC frame is ```C:W:H:1```; any other layout (NCHW, NMS results, ...) is a flat tensor of the frame size. After a failed transfer the filter refuses further invokes until the model is opened again, because HailoRT may still hold a frame of the failed one.
  - [Guide on writing a filter subplugin](writing-subplugin-tensor-filter.md)
  - [Codegen and code template for tensor\_filter subplugin](https://github.com/nnstreamer/nnstreamer-example/tree/main/templates)
- [tensor\_transform](https://github.com/nnstreamer/nnstreamer/tree/main/gst/nnstreamer/elements/gsttensor_transform.md) (stable)
  - Supported features
    - Type Cast (typecast) (stable, orc supported with the property ```acceleration```)
    - Dimension Change (dimchg) (stable with limited sub features)
    - Arithmetic (arithmetic) (stable, orc supported with the property ```acceleration```)
    - Transpose (transpose) (stable with limited sub features)
    - Standardization/Normalization (stand) (stable with limited sub features)
    - More features coming soon!
- [tensor\_decoder](https://github.com/nnstreamer/nnstreamer/tree/main/gst/nnstreamer/elements/gsttensor_decoder.md) (stable, but with NYI WIP items)
  - Supported features
    - Direct video conversion (video/x-raw) (stable)
    - Image classification labeling (text/x-raw) (stable)
    - Bounding boxes (video/x-raw) (stable)
        - This supports different standards, which can be configured at run-time.
    - Image segmentation (video/x-raw) (stable) and depth
    - Body pose (video/x-raw) (stable)
    - Flatbuf (stable)
    - Flexbuf (stable)
    - Protobuf (stable)
    - binary/octet-stream (stable)
  - Users can add plugins in run-time.
- [tensor\_trainer](https://github.com/nnstreamer/nnstreamer/tree/main/gst/nnstreamer/elements/gsttensor_trainer.c) (stable)
  - Trains models from tensor streams using a trainer subplugin selected by the ```framework``` property.
  - At end-of-stream, it waits for the subplugin to complete the training before forwarding the EOS, and the buffer that completes an epoch waits for the subplugin to finish that epoch. A flush or stopping the element (```PAUSED``` to ```READY```) ends both waits: the EOS is dropped and the buffer returns flushing. The next buffer then waits for the subplugin to finish that epoch before it is pushed, even after the element was restarted.
  - The element does not reach ```PLAYING``` if the subplugin fails to start the training.
- [tensor\_sink](https://github.com/nnstreamer/nnstreamer/tree/main/gst/nnstreamer/elements/gsttensor_sink.md) (stable)
  - ```appsink```-like element, which is specialized for ```other/tensors```. You may use appsink with capsfilter instead.
- [tensor\_merge](https://github.com/nnstreamer/nnstreamer/tree/main/gst/nnstreamer/elements/gsttensor_merge.c) (stable)
  - This combines multiple single-tensored (```other/tensors,num_tensors=1```) streams into a single-tensored stream by merging dimensions of incoming tensor streams. For example, it may merge two ```dimensions=640:480``` streams into ```dimensions=1280:480```, ```dimensions=640:960```, or ```dimensions=640:480:2```, according to a given configuration.
  - Users can adjust sync-mode and sync-option to change its behaviors of when to create output tensors and how to choose input tensors.
  - Users can adjust how dimensions are merged (the rank merged, the order of merged streams).
  - The incoming streams must share the type and every dimension except the one being merged. Merging is defined over four dimensions; a stream may declare fewer (```dimensions=3:640:480``` is ```dimensions=3:640:480:1```). The output is written with as many dimensions as the longest input declares, or up to the merged one if that is beyond them: two ```dimensions=3:640:480``` streams merge into ```dimensions=6:640:480``` or ```dimensions=3:640:480:2```, not ```dimensions=6:640:480:1```. A stream that disagrees, or whose shape does not fit those four dimensions, is refused — while the caps are negotiated when the disagreement is visible there, and when its first buffer arrives otherwise.
- [tensor\_split](https://github.com/nnstreamer/nnstreamer/tree/main/gst/nnstreamer/elements/gsttensor_split.md) (stable)
  - This is the opposite of ```tensor_merge```. This splits a single-tensored (```other/tensors,num_tensors=1```) stream into multiple single-tensored streams. For example, a stream of ```dimensions=1920:1080``` may split into ```dimensions=1080:1080``` and ```dimensions=840:1080```.
  - Users can adjust how dimensions are split
  - Users may output only some of the segments with ```tensorpick```. With the properties set before the stream starts, the picked segments go out on ```src_0```, ```src_1```, ... in ascending segment order, and each pad describes the segment it carries: with ```tensorseg=1:4:4,2:4:4 tensorpick=1```, ```src_0``` carries ```dimensions=2:4:4```.
  - ```tensorpick``` and the number of segments in ```tensorseg``` are fixed by the first buffer that is split; changing them while the pipeline runs is refused with a warning on the bus, so stop the pipeline to ```READY``` or ```NULL``` to change them. A ```tensorseg``` with the same number of segments is taken while the pipeline runs: it applies from the next buffer, and the source pads announce the new dimensions before it. An input renegotiated by upstream is followed instead: a source pad keeps the dimensions of its segment and takes the new type and framerate.
- [tensor\_mux](https://github.com/nnstreamer/nnstreamer/tree/main/gst/nnstreamer/elements/gsttensor_mux.c) (stable)
  - This combines multiple ```other/tensor(s)``` streams into a single ```other/tensors``` stream while keeping the input stream dimensions. Thus, the number of tensors (```num_tensors```) increase accordingly without changing dimensions of incoming tensors. For example, merging the two tensor streams, ```num_tensors=1,dimensions=3:2``` and ```num_tensors=1,dimensions=4:4:4``` becomes ```num_tensors=2,dimensions=3:2,4:4:4```, combining frames from the two streams, enforcing synchronization.
  - Both merge and mux combine multiple streams into a stream; however, merge combines multiple tensors into a tensor, updating the dimensions while mux keep the tensors and combine them into a single container.
  - Users can adjust sync-mode and sync-option to change its behaviors of when to create output tensors and how to choose input tensors..
- [tensor\_demux](https://github.com/nnstreamer/nnstreamer/tree/main/gst/nnstreamer/elements/gsttensor_demux.c) (stable)
  - This decomposes multi-tensor (```num_tensors > 1```) tensor streams into multiple tensor streams without touching their dimensions. For example, we may split a tensor stream of ```num_tensors=3,dimensions=5,4,3``` into ```num_tensors=2,dimensions=5,4``` and ```num_tensors=1,dimensions=3```. Users may configure how the tensors split into (e.g., from ```num_tensors=6```, into 3:2:1, 4:2, 1:1:1:1:1:1, or so on, reordering as well).
  - ```tensorpick``` is fixed by the first buffer that is demuxed; setting it to a different selection while the pipeline runs is refused with a warning on the bus, so stop the pipeline to ```READY``` or ```NULL``` to change it (pausing is not enough). An input renegotiated by upstream is followed instead: the source pads that exist take the new type, dimension and framerate of the tensors they carry, and without ```tensorpick``` a tensor added to the input gets a new source pad.
- [tensor\_aggregator](https://github.com/nnstreamer/nnstreamer/tree/main/gst/nnstreamer/elements/gsttensor_aggregator.md) (stable)
  - This combines multiple frames of tensors into a frame in a single tensor stream. For example, it may aggregate two frames into a frame and reduce the framerate into half: ```dimensions=300:300,framerate=30/1``` --> ```dimensions=300:300:2,framerate=15/1```.
  - Users can adjust how frames are aggregated including how many frames are aggregated, how many frames are skipped after each aggregation, which frames are aggregated, which dimension is merged, and so on.
- [tensor\_repo\_sink](https://github.com/nnstreamer/nnstreamer/tree/main/gst/nnstreamer/elements/gsttensor_reposink.c) (stable)
  - This allows to create circular tensor streams by pairing up with ```tensor_repo_src```. Although gstreamer does not allow circular streams, with a pair of ```tensor_repo_sink/src``` we can transmit tensor data without actually connecting gstreamer src/sink pads. It is called ```tensor_repo_*``` because the src/sink pair shares a tensor repository.
  - In the pair, ```tensor_repo_sink``` is the entering point of the tensor frames. When you create a circular stream, sending back tensors from "behind" to the "front", this element is supposed to be located at the "behind".
  - Starting ```tensor_repo_sink``` again, e.g., after its pipeline went to ```NULL```, starts a fresh stream on its slot: the end-of-stream and a buffer the previous stream left unpulled are discarded. A ```tensor_repo_src``` in another pipeline that has not pulled them yet loses the tail of the previous stream, so let it reach the end-of-stream before restarting the sink.
- [tensor\_repo\_src](https://github.com/nnstreamer/nnstreamer/tree/main/gst/nnstreamer/elements/gsttensor_reposrc.c) (stable)
  - This allows to create circular tensor streams by pairing up with ```tensor_repo_sink```. Although gstreamer does not allow circular streams, with a pair of ```tensor_repo_sink/src``` we can transmit tensor data without actually connecting gstreamer src/sink pads. It is called ```tensor_repo_*``` because the src/sink pair shares a tensor repository.
  - In the pair, ```tensor_repo_src``` is the exit point of the tensor frames. When you create a circular stream, sending back tensors from "behind" to the "front", this element is supposed to be located at the "front".
  - If its slot is no longer in the tensor repository, e.g., another element of the same slot removed it when it was disposed, ```tensor_repo_src``` posts a ```GST_RESOURCE_ERROR_READ``` error.
- [tensor\_if](https://github.com/nnstreamer/nnstreamer/tree/main/gst/nnstreamer/elements/gsttensor_if.md) (stable)
  - This element controls the flow or tensor data based on the given decision condition and the input tensor data. Unlike other similar gstreamer elements, including ```valve```, ```input-selector```, or ```output-selector```, which decides based on the property value given by threads out of the pipeline, this element, ```tensor_if```, decides based on the stream data in the pipeline. Thus, pipelines can switch between their sub-pipelines (e.g., input nodes, output nodes, and processing nodes) precisely (without losing a frame or two) if they should decide based on an inference result or sensor data.
  - This element allows a lot of varying configurations and users can even provide a C function callback for conditions; please refer to its documentation.
- [tensor\_sparse\_enc](https://github.com/nnstreamer/nnstreamer/tree/main/gst/nnstreamer/elements/gsttensor_sparseenc.c) (stable)
  - This transforms ```other/tensors,format=static``` to ```other/tensors,format=sparse```, encoding tensor data frames that may compress data size of sparse tensors.
- [tensor\_sparse\_dec](https://github.com/nnstreamer/nnstreamer/tree/main/gst/nnstreamer/elements/gsttensor_sparsedec.c) (stable)
  - This transforms ```other/tensors,format=sparse``` to ```other/tensors,format=static```.
- [tensor\_query\_client](https://github.com/nnstreamer/nnstreamer/tree/main/gst/nnstreamer/tensor_query) (stable)
  - This element sends queries to and receives answers from ```tensor_query_server{sink, src}``` elements. This works as if this is a ```tensor_filter``` with a remote processing element. This is a basic among-device AI capability that is supposed to offload inference workloads to different devices.
- [tensor\_query\_serversrc](https://github.com/nnstreamer/nnstreamer/tree/main/gst/nnstreamer/tensor_query) (stable)
  - This element receives queries from remote (out of its pipeline) ```tensor_query_client``` or its compatible component of ```nnstreamer-edge```.
  - This element behaves as an entry point of a server or service element for remote clients, accepting offload requests.
  - Users constructing a "server" pipeline are supposed to use this element as an entry point (input node).
  - If you use service construct of ML-Service-API, you need a single pair of ```tensor_query_server{src, sink}``` in your registered pipeline.
- [tensor\_query\_serversink](https://github.com/nnstreamer/nnstreamer/tree/main/gst/nnstreamer/tensor_query) (stable)
  - This element sends back answers of given queries to remote (out of its pipeline) ```tensor_query_client```, which is connected to the paired ```tensor_query_serversrc```. The server elements are supposed to be paired-up so that the query-sending client gets the corresponding answers.
  - Users constructing a "server" pipeline are supposed to use this element as an exit point (output node).
- [tensor\_crop](https://github.com/nnstreamer/nnstreamer/tree/main/gst/nnstreamer/elements/gsttensor_crop.c) (stable)
  - This element crops a tensor stream based on the values of another tensor stream. Unlike the conventional gstreamer crop elements, which crop data frames based on the property values given outside from the pipeline, this element crop data frames based on the streamed values in the pipeline. Thus, users can crop tensors with the inference results or sensor data directly without involving external threads; e.g., cropping out detected objects from a video stream, to create a video stream focussing on a specific object. This element uses flexible tensors because the crop-size varies dynamically.
- [tensor\_rate](https://github.com/nnstreamer/nnstreamer/tree/main/gst/nnstreamer/elements/gsttensor_rate.c) (stable)
  - This element controls a frame rate of tensors streams. Users can also control QoS with throttle property.
- [tensor\_debug](https://github.com/nnstreamer/nnstreamer/tree/main/gst/nnstreamer/elements/gsttensor_debug.md) (experimental)
  - This element logs the details of a tensor stream at its position in a pipeline: the caps of the stream, the type, dimension and size of the tensors of each buffer (read from the tensor headers for flexible and sparse streams), and the timestamps and the tensor-query client id of each buffer. Users choose when they are logged and whether they go to the console or to the GStreamer debug log. The buffers are passed through without modification.
- [tensor\_src\_iio](https://github.com/nnstreamer/nnstreamer/tree/main/gst/nnstreamer/elements/gsttensor_src.md) (stable)
  - Requires GStreamer 1.8 or above.
  - Creates tensor streams from Linux iio (sensors) device nodes.
- [tensor\_src\_tizensensor](https://github.com/nnstreamer/nnstreamer/tree/main/ext/nnstreamer/tensor_source) (stable)
  - This element imports data from Tizen sensor framework, which can provide sensor-fusion service, and generates tensor stream from it. Obviously, this works only in Tizen.
- [tensor\_src\_grpc](https://github.com/nnstreamer/nnstreamer/tree/main/ext/nnstreamer/tensor_source) (stable)
  - This element generates tensor streams from data received via grpc connection. A received message whose tensor count or data sizes do not match the negotiated caps is dropped. A message that arrives before the caps are negotiated is held until they are. A non-blocking server handles its calls in one thread, so its other calls and new connections wait for the caps as well.
- [tensor\_sink\_grpc](https://github.com/nnstreamer/nnstreamer/tree/main/ext/nnstreamer/tensor_sink) (stable)
  - This element sends data via grpc connection from tensor streams. When it stops, it keeps sending the queued buffers while the peer takes them; the buffers left once the peer has taken none for a second are dropped, so the element reaches NULL even when the peer is gone or never reads. Once every queued buffer is handed over (also when none was queued), the element waits up to ```stop-timeout``` ms (5000 by default) for the peer to finish the call, and what the peer has not read by then is dropped.
- [android supports](https://github.com/nnstreamer/nnstreamer/tree/main/ext/nnstreamer/android_source) (stable)
  - This element allows to accept data streams from Android's media framework.


Elements that do not deal with ```other/tensors``` streams, but are in this repo:

- [join](https://github.com/nnstreamer/nnstreamer/tree/main/gst/join) (stable)
  - This element combines multiple streams into a stream. This does not merge dimensions or data frames. This simply forwards every incoming frames from multiple sources into a single destination, combining the data stream paths only.
- [mqttsrc](https://github.com/nnstreamer/nnstreamer/tree/main/gst/mqtt) (stable)
  - This element receives tensor stream data via MQTT protocol.
  - With "mqtt-hybrid" mode, data streams (TCP/direct) can be separated from control streams (MQTT) to increase data throughput.
- [mqttsink](https://github.com/nnstreamer/nnstreamer/tree/main/gst/mqtt) (stable)
  - This element sends tensor stream data via MQTT protocol.
  - With "mqtt-hybrid" mode, data streams (TCP/direct) can be separated from control streams (MQTT) to increase data throughput.


Elements dealing with ```other/tensors``` streams, but are in a different repo:
- [tensor\_ros\_sink](https://github.com/nnstreamer/nnstreamer-ros) (stable for ROS1/ROS2)
  - You may send tensor streams via ROS pub/sub structure.
- [tensor\_ros\_src](https://github.com/nnstreamer/nnstreamer-ros) (stable for ROS1/ROS2)
  - You may receive tensor streams via ROS pub/sub structure.

Note that test elements in /tests/ are not elements for applications. They exist as scaffoldings to test the above elements especially in the case where related elements are not yet implemented.



# Other Components
- CI ([@AWS](http://ci.nnstreamer.ai/nnstreamer/ci/taos)) (stable): Up and Running.
- CD
  - Tizen (since 5.5 M1) [Package Download](https://download.tizen.org/snapshots/TIZEN/Tizen/Tizen-Unified/latest/repos/standard/packages/) [Build & Release Infra](https://build.tizen.org/project/show/Tizen:Unified)
  - Ubuntu [Launchpad PPA](https://launchpad.net/~nnstreamer/+archive/ubuntu/ppa)
  - Yocto/OpenEmbedded [OpenEmbedded Layer, "meta-neural-network"](https://layers.openembedded.org/layerindex/branch/master/layer/meta-neural-network/)
  - Android [Daily Build Release](https://release.nnstreamer.com/#nnstreamer/latest/android/)
  - macOS WIP: Daily Build Release
- [Test cases](https://github.com/nnstreamer/nnstreamer/tree/main/tests/): Mandatory unit test cases required to pass for each PR.
  - Used [SSAT](https://github.com/myungjoo/SSAT).
  - Each element and feature is required to register its testcases at [test case directory](https://github.com/nnstreamer/nnstreamer/tree/main/tests/)
- Examples: Example GStreamer applications using NNStreamer and example sub-plugins for NNStreamer. The binaries from this directory is not supposed to be packaged with the main binary package.
  - [Example GStreamer applications](https://github.com/nnstreamer/nnstreamer-example)
  - [Example sub-plugins](https://github.com/nnstreamer/nnstreamer/tree/main/nnstreamer_example)
- Packaging for Distros / SW-Platform Compatibility.
  - [Tizen](https://github.com/nnstreamer/nnstreamer/tree/main/packaging) (stable): RPM packaging for Tizen 5.0+. It is expected to be compatible with other RPM-based distros; however, it is not tested or guaranteed.
  - [Ubuntu](https://github.com/nnstreamer/nnstreamer/tree/main/debian) (stable): DEB packaging for Ubuntu 16.04. It is highly expected to be compatible with later versions as well; but, not tested yet. Debian is not tested, either.
  - [Yocto](https://github.com/nnsuite/meta-nerual-network) (stable)
  - [Android](https://github.com/nnstreamer/nnstreamer/tree/main/jni) (stable)
  - macOS (built & tested w/ macOS. but packaging is not provided, yet.)
  - iOS (planned with low priority)
- [Common headers](https://github.com/nnstreamer/nnstreamer/tree/main/gst/nnstreamer)
- [Change Log](https://github.com/nnstreamer/nnstreamer/tree/main/CHANGES)
