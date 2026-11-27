---
title: tensor_filter
...

# NNStreamer::tensor\_filter
This is the main element of the whole NNStreamer project. This connects gstreamer data stream with neural network frameworks (NNFW) such as Tensorflow or Caffe.  
```tensor_filter``` is supposed to attach an instance of neural network model with the given NNFW as a filter to a gstreamer stream.  
The input/output stream data type is either ```other/tensor``` or ```other/tensors```.  
  - With ```other/tensor```, you may push (or pull) a single tensor for an instance of inference for the given model.  
  - With ```other/tensors```, you may push (or pull) multiple tensors for an instance of inference for the given model.  

For example, if the output of a neural network model has two distinctive output tensors, "Bounding boxes, uint32[100][4]" and "Labels, uint32[100]", you may use ```other/tensors``` as the source pad capability to have both tensors in a single frame of the source pad.  
Note that ```tensor_filter``` supports one always source pad and one always sink pad.

## Example launch line (tensorflow)
```
... input other/tensor(s) ! \
    tensor_filter framework=tensorflow model=${PATH_TO_MODEL} \
                  input=784:1 inputtype=float32 inputname=input output=10:1 \
                  outputtype=float32 outputname=softmax ! \
    output other/tensor(s) ! ...
```
You should specify neural network framework, model path, and model meta information.  
More launch line examples here: [nnstreamer example](https://github.com/nnstreamer/nnstreamer-example/tree/master/bash_script)  
*note: If in/out type and dimension can get from the model such as tensorflow-lite, you do not need to specify the properties.

## Supported features
- Multi-tensor
- Custom filters
- Framerate policies
- Recurrent network support
- Supported framework
  - TensorFlow, TensorFlow-lite, NNFW(ONE), Caffe2, Python 3, PyTorch, OpenVINO, EdgeTPU, ArmNN, TensorRT, SNPE, SNAP, QNN, ExecuTorch, MXNet, NCNN, ONNX Runtime, DeepViewRT, DALI, HailoRT.

## Planned Features
- Timestamp handling

## Known Bugs or Concerns
- No known bugs except for NYI items

## Sink Pads
One always sink pad exists. The capability of sink pad is ```other/tensor``` and ```other/tensors```.  
The number of frames in a buffer is always 1. Although the data semantics of a tensor may have multiple distinct data frames in a single tensor.

## Source Pads
One always source pad exists. The capability of source pad is ```other/tensor``` and ```other/tensors```.  
The number of frames in a buffer is always 1. Although the data semantics of a tensor may have multiple distinct data frames in a single tensor.

## Performance Characteristics
- We do not support in-place operations with tensor\_filter. Actually, with tensor\_filter, in-place operations are considered harmful for the performance and correctness.  
- It is supposed that there is no memcpy from the previous element's source pad to this element's sink or from this element's source to the next element's sink pad.  

## QoS policy
In a nnstreamer pipeline, the QoS is currently satisfied by adjusting input or output framerate, initiated by 'tensor_rate' element.  
When 'tensor_filter' receives a throttling QoS event from the 'tensor_rate' element, it compares the average processing latency and throttling delay, and takes the maximum value as the threshold to drop incoming frames by checking a buffer timestamp.  
In this way, 'tensor filter' can avoid unnecessary calculation and adjust a framerate, effectively reducing resource utilizations.  
Even in the case of receiving QoS events from multiple downstream pipelines (e.g., tee), 'tensor_filter' takes the minimum value as the throttling delay for downstream pipeline with more tight QoS requirement. Lastly, 'tensor_filter' also sends QoS events to upstream elements (e.g., tensor_converter, tensor_src) to possibly reduce incoming framerates, which is a better solution than dropping framerates.  

## In/Out combination
### Input combination
Select the input tensor(s) to invoke the models  
#### Example launch line
```
... (tensors 0,1,2) ! tensor_filter framework=auto model=${MODEL_PATH} input-combination=0,2 ! (output tensor(s) stream) ...
```
If the input is tensors '0,1,2', only tensors '0' and '2' are used to invoke the model

Each entry is a decimal tensor index; blanks around an entry are ignored. A value with any other entry (e.g., `0,a`, `0,` or `1x`) is refused with an error log and leaves the combination unset: the element still runs, using every input tensor. An empty value clears the combination.

### Output combination
Select the output tensor(s) from the input tensor(s) and/or model output  
#### Example launch line
```
... (tensors 0,1) ! tensor_filter framework=auto model=${MODEL_PATH} output-combination=i0,o0,o2 ! (input tensor 0 and output tensor 0 and 2) ...
```
Suppose the model receives tensors '0,1' as an input and outputs tensor '0,1,2'.  
Src pad of the tensor_filter can produce input tensor '0' and output tensors '0,2' using output-combination.  
The selected input tensors come first, then the selected output tensors. Each group keeps the order given in the property, and an index listed twice appears twice (e.g., `o2,o0,o0` produces output tensors '2,0,0'). With `i` entries only, no model output is passed.  
Each entry is `i` or `o` followed by a decimal tensor index; blanks around an entry, and between the prefix and the index, are ignored. A value with any other entry (e.g., `i0,o`, `i0,` or `o1x`) is refused with an error log and leaves the combination unset: the element still runs, producing the model output as it is. An empty value clears the combination.  

### Comparison of tee and combination option
#### Object detection using tee
The video is the same as the original camera output and the labels and bounding boxes are updated after processing in the tensor filter.  
  - launch script
```
gst-launch-1.0 \
v4l2src name=cam_src ! videoscale ! videoconvert ! video/x-raw,width=640,height=480,format=RGB,framerate=30/1 ! tee name=t \
  t. ! queue leaky=2 max-size-buffers=2 ! videoscale ! tensor_converter ! \
    tensor_filter framework=tensorflow model=tf_model/ssdlite_mobilenet_v2.pb \
      input=3:640:480:1 inputname=image_tensor inputtype=uint8 \
      output=1:1:1:1,100:1:1:1,100:1:1:1,4:100:1:1 \
      outputname=num_detections,detection_classes,detection_scores,detection_boxes \
      outputtype=float32,float32,float32,float32 ! \
    tensor_decoder mode=bounding_boxes option1=mobilenet-ssd-postprocess option2=tf_model/coco_labels_list.txt option4=640:480 option5=640:480 ! \
    compositor name=mix sink_0::zorder=2 sink_1::zorder=1 ! videoconvert ! ximagesink \
  t. ! queue leaky=2 max-size-buffers=10 ! mix.
```
  - Graphical description of the pipeline
  ![tee-pipeline-img](./filter_tee.png)  

#### Object detection using output combination option
The original video frame is passed to output of tensor-filter using the property output-combination.  
  - launch script
```
gst-launch-1.0 \
v4l2src name=cam_src ! videoscale ! videoconvert ! video/x-raw,width=640,height=480,format=RGB,framerate=30/1 ! \
  tensor_converter ! tensor_filter framework=tensorflow model=tf_model/ssdlite_mobilenet_v2.pb \
      input=3:640:480:1 inputname=image_tensor inputtype=uint8 \
      output=1:1:1:1,100:1:1:1,100:1:1:1,4:100:1:1 \
      outputname=num_detections,detection_classes,detection_scores,detection_boxes \
      outputtype=float32,float32,float32,float32 output-combination=i0,o0,o1,o2,o3 ! \
  tensor_demux name=demux tensorpick=0,1:2:3:4 demux.src_1 ! queue leaky=2 max-size-buffers=2 ! \
    tensor_decoder mode=bounding_boxes option1=mobilenet-ssd-postprocess option2=tf_model/coco_labels_list.txt option4=640:480 option5=640:480 ! \
    compositor name=mix sink_0::zorder=2 sink_1::zorder=1 ! videoconvert ! ximagesink \
  demux.src_0 ! queue leaky=2 max-size-buffers=2 ! tensor_decoder mode=direct_video ! videoconvert ! mix.
```
  - Graphical description of the pipeline
  ![combi-pipeline-img](./filter_input_combi.png)  

## Model files are trusted code
```model``` names files that the framework loads into the process, and several frameworks run them as native code or scripts, for example:
- ```custom``` opens the model with ```g_module_open()```; ```framework=auto``` picks ```custom``` for a single model ending in ```.so``` (```.dylib``` on macOS) unless ```framework_priority_so``` (```framework_priority_dylib```) in the ini names another framework.
- ```cpp```, ```tvm```, ```qnn``` and ```vivante``` load a shared library named in ```model```; ```framework=auto``` picks ```vivante``` for a ```.so``` and ```.nb``` pair.
- ```python3``` imports the script, and ```lua``` runs the script file, or the ```model``` string itself as a script when no such file exists.

Some frameworks also load libraries named in their ```custom``` property (e.g., an external delegate).

nnstreamer does not confine ```model``` to the ```customfilters``` directories of ```nnstreamer.ini```, which only list custom filters by name (```nnsconf_get_fullpath()```): the custom filter accepts any regular file, and a symbolic link only with ```enable_symlink=true```, so custom filters can live in build directories or application data.

Every way to set ```model``` is as trusted as the pipeline description: the property itself (```g_object_set()```, ML API), the ```config-file``` file (which can set ```framework``` too), the ```mlagent://``` URI (the path registered in the ML Agent), and the ```evt_update_model``` event with ```is-updatable=true```.
An application that builds a pipeline from input it does not trust must check ```framework``` and ```model``` itself, e.g., allow an explicit list of frameworks instead of ```auto```, accept models only from a directory writable only by a trusted account (```lua``` takes a script in ```model``` itself), and not pass such input in ```config-file```.
The ini files and the environment are trusted as well; see "Configuration file and the environment" in [getting-started-meson-build.md](../../../Documentation/getting-started-meson-build.md).

## Changing properties while streaming
A tensor_filter that cannot take a new value in its current state does not report it to the caller: ```g_object_set()``` has no return value, and ```ml_pipeline_element_set_property_*()``` of the ML API returns ```ML_ERROR_NONE``` for a valid property name and value type even when tensor_filter refuses the update. The element keeps the old value and only writes a log. For ```framework``` and the other properties listed below except ```model```, reading the property back tells whether the new value was taken (with ```framework=auto``` and a model set, the detected framework name is read back, not ```auto```); for ```model```, it does not (see the end of this section).

```framework``` keeps its old value, with a warning (```Cannot change the framework from ... while the tensor-filter is running```), while the element may be streaming:
- the element was started (PAUSED or PLAYING) with a non-zero ```suspend```, or
- the framework is opened, the input caps are negotiated, the model is not suspended, and the negotiated framerate has a denominator greater than 0 (```framerate=0/1``` included).

Otherwise the old framework is closed and the new one is taken: before the input caps are negotiated, after the element is stopped (READY or NULL), and in the single-shot filter, which opens the new framework at its next invoke. Note that a pipeline in PAUSED may already be negotiated: for example, an ```appsrc``` with its ```caps``` property set negotiates those caps in its streaming thread before its first buffer. To replace the framework of a running pipeline, set the pipeline to READY, set ```framework```, and start it again.

Other properties are also kept, with a log, once the element has gone that far:
- ```input```, ```inputtype```, ```inputname``` and their ```output``` counterparts, once the tensors are configured.
- ```inputlayout``` and ```outputlayout``` once the tensors are configured, and ```accelerator``` and ```custom``` once the framework is opened, unless the sub-plugin accepts the new value: a V1 sub-plugin is asked with the ```SET_INPUT_PROP```, ```SET_OUTPUT_PROP```, ```SET_ACCELERATOR``` and ```CUSTOM_PROP``` events, and a V0 sub-plugin never takes it.

A new ```model``` for an opened framework is loaded only with ```is-updatable=true``` (if the reload fails, the old model and its path are kept, with an error log); otherwise the new path is stored without a log and the opened model stays in use until the framework is opened again. In that case, reading ```model``` back returns the new path, not the model that is running.

## Sub-Components

### Main ```tensor_filter.c```
This is the main placeholder for all different subcomponents. With the property, ```FRAMEWORK```, this main component loads the proper subcomponent (e.g., tensorflow-lite support, custom support, or other additional NNFW supports).  
The main component is supposed process the standard properties for subcomponents as well as processing the input/output dimensions.  
The subcomponents as supposed to fill in ```GstTensor_Filter_Framework``` struct and register it with ```supported``` array in ```tensor_filter.h```.  
Note that the registering structure may be updated later. (We may follow what ```Linux.kernel/drivers/devfreq/devfreq.c``` does)

### Tensorflow-lite support, ```tensor_filter_tensorflow_lite.cc```
This should fill in ```GstTensor_Filter_Framework``` supporting tensorflow_lite.  

### Custom function support, ```tensor_filter_custom.c```
Neural network and streamline developers may define their own tensor postprocessing operations with tensor_filter_custom.  
With ```nnstreamer-devel``` package installed at build time (e.g., ```BuildRequires: pkgconfig(nnstreamer)``` in .spec file), developers can implement their own functions and expose their functions via ```NNStreamer_custom_class``` defined in ```tensor_filter_custom.h```.  
The resulting custom developer plugin should exist as a shared library (.so) with the symbol NNStreamer_custom exposed with all the functions defined in NNStreamer_custom_class.  
