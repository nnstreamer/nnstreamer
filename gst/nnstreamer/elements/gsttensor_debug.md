---
title: tensor_debug
...

# NNStreamer::tensor\_debug

## Supported features

GstTensorDebug logs the details of a tensor stream at its position in a pipeline: the capability (caps) of the stream, the type, dimension and size of the tensors of each buffer, and the metadata of each buffer.
It passes the buffers through without modifying them.

Logging the details of every buffer slows down the pipeline. Use it to debug a pipeline, not in production.

## Pads

One "Always" sink pad and one "Always" source pad exist. Their capability is ```other/tensors``` of any format: static, flexible or sparse. ```other/tensor``` is not supported.

## Properties

- output-method: Where the details are written. Default ```console-info```.
  - ```disabled```: Nothing is written.
  - ```console-info```, ```console-warn```, ```console-error```: The console, at the info, warning or error level. On Linux distros, this is the GLib log (```g_info ()```, ```g_warning ()``` and ```g_critical ()```); on Tizen, dlog; on Android, logcat. GLib prints info messages only if ```G_MESSAGES_DEBUG``` names their domain, e.g., ```G_MESSAGES_DEBUG=all```.
  - ```gstdebug-info```, ```gstdebug-warn```, ```gstdebug-error```: The GStreamer debug log of the ```tensor_debug``` category, at the info, warning or error level, e.g., with ```GST_DEBUG=tensor_debug:4```.
  - ```circularbuf```, ```filewrite```: Not supported yet. Nothing is written.

  A console method and a gst-debug method can be combined, e.g., ```output-method=console-warn+gstdebug-info```. Do not combine two console methods or two gst-debug methods.

- capability: When the caps and the tensors are written. Default ```updates-full```.
  - ```disabled```: Never.
  - ```updates```: The caps, with the first buffer after they are set or updated. They are written again after the element is stopped and restarted.
  - ```updates-full```: As ```updates```. In addition, the caps of a flexible or sparse stream do not describe its tensors, so the caps and the tensors of a buffer of such a stream are written with its first buffer and whenever its tensors (their number, type or dimension) differ from those of the previous buffer.
  - ```always```: The caps and the tensors of every buffer.

- metadata: The metadata of every buffer to write. Default ```disabled```. Flags can be combined, e.g., ```metadata=timestamp+queryserver```.
  - ```timestamp```: The presentation and decoding timestamps and the duration of the buffer.
  - ```queryserver```: The client id that ```tensor_query_serversrc``` attached to the buffer, or ```none```.

### Properties for debugging

- silent: Enable/disable debugging messages of the element itself.

## Output

The details of a buffer are written as a single message, a line each:

```
caps: <caps of the stream>
tensor[<index>]: <type> (<dimension>), <size> bytes
timestamp: pts <PTS>, dts <DTS>, duration <duration>
query client-id: <client id>
```

- The tensors of a static stream are those the caps describe, with the size of their memory. If a buffer does not have as many tensors as the caps, a line ```tensors in the buffer: <number>, in the caps: <number>``` tells it.
- The tensors of a flexible or sparse stream are read from the header of each tensor. The size excludes the header. A sparse tensor has its number of non-zero elements appended, e.g., ```tensor[0]: float32 (10:1:1:1), 16 bytes, nnz 2```. A tensor without a valid header is written as ```tensor[<index>]: invalid tensor header, <size> bytes```, for every buffer having one.

## Usage Examples

```
$ G_MESSAGES_DEBUG=all gst-launch-1.0 videotestsrc num-buffers=2 ! video/x-raw,format=RGB,width=4,height=2,framerate=30/1 ! tensor_converter ! tensor_debug capability=always metadata=timestamp ! fakesink
** INFO: 05:57:51.806: tensordebug0: caps: other/tensors, format=(string)static, num_tensors=(int)1, framerate=(fraction)30/1, dimensions=(string)3:4:2:1, types=(string)uint8
tensor[0]: uint8 (3:4:2:1), 24 bytes
timestamp: pts 0:00:00.000000000, dts 99:99:99.999999999, duration 0:00:00.033333333
** INFO: 05:57:51.807: tensordebug0: caps: other/tensors, format=(string)static, num_tensors=(int)1, framerate=(fraction)30/1, dimensions=(string)3:4:2:1, types=(string)uint8
tensor[0]: uint8 (3:4:2:1), 24 bytes
timestamp: pts 0:00:00.033333333, dts 99:99:99.999999999, duration 0:00:00.033333333
```

```
$ GST_DEBUG=tensor_debug:4 gst-launch-1.0 videotestsrc num-buffers=10 ! video/x-raw,format=RGB,width=640,height=480 ! tensor_converter ! other/tensors,format=flexible ! tensor_debug output-method=gstdebug-info ! fakesink
```
