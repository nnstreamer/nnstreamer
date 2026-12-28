---
title: tensor_query
...

# NNStreamer::tensor\_query
Tensor query allows devices which have weak AI computational power to to use resources from higher-performance devices.  
Suppose you have a device at home with sufficient computing power (server) and a network of lightweight devices connected to it (clients).  
The client asks the server to handle heavy tasks and receive results from the server.  
Therefore, there is no need for cloud server by running AI on a local network.

## Elements
### tensor_query_client
- Used for lightweight device.
- The capability of source and sink pad is ```ANY```.
- The capability of the tensor_client sink must match the capability of the tensor_query_serversrc.
- The capability of the tensor_client source must match the capability of the tensor_query_serversink.
- If the source caps describe tensors, an answer from the server that does not carry them (a different number of tensors or a different size for static tensors, a missing or short header for flexible and sparse tensors) is refused with an error instead of being pushed.
- `max-buffers` bounds the answers received from the server but not yet pushed. If the server sends faster than the client pipeline processes, the oldest answer is dropped. It is 0 (no limit) by default. Set it if the peer is not trusted: without a limit, a peer that keeps sending can exhaust the memory.
- With `connect-type=TCP`, if the connection to the server is closed (e.g., the server pipeline restarted), the client connects again before it sends the next buffer. The requests sent before are not answered anymore and no longer count against `max-request`. While it cannot connect, or the server refuses its caps, the client drops its input buffers, tries again at most once a second, and posts one warning message until it is connected again.

### tensor_query_serversrc
- Used for heavyweight device.
- Receive requests and data from clients.
- The capability of tensor_query_serversrc is ```ANY```.
- If the negotiated caps describe tensors, a request that does not carry them is dropped with a log instead of being pushed, and the server keeps serving the other clients. The client that sent it gets no answer to that request.
- `max-buffers` bounds the requests received from clients but not yet pushed. If clients send faster than the server pipeline processes, the oldest request is dropped and its client gets no answer. It is 0 (no limit) by default. Set it if the peer is not trusted: without a limit, a peer that keeps sending can exhaust the memory. A tensor_query_client counts a request as pending until its answer arrives, so a client with `max-request` stops sending once more than `max-request` of its requests are dropped. Keep `max-buffers` at least the sum of (`max-request` + 1) over the clients served, so that it only drops requests beyond what the clients are allowed to have pending. This does not hold for clients with `max-request=0`, which have no limit on pending requests.
- When the server stops (PLAYING to PAUSED), the requests not yet pushed are dropped: their clients are disconnected and could not get the answers. If a request already pushed downstream reaches tensor_query_serversink after the restart, its answer is dropped.

### tensor_query_serversink
- Used for heavyweight device.
- Send the results processed by the server to the clients.
- The capability of tensor_query_serversink is ```ANY```.
- If a client leaves before it gets its answer, the answer is dropped with a log and the server keeps serving the other clients. An answer that cannot be sent for another reason, e.g., no tensor_query_serversrc with the same `id` has started the server, stops the pipeline with an error.

## Usage Example
### echo server
As the simplest example, the server sends the data received from the client back to the client.
 * If you didn't install nnstreamer, see [here](/Documentation/how-to-run-examples.md).
#### server
```bash
$ gst-launch-1.0 tensor_query_serversrc ! video/x-raw,width=300,height=300,format=RGB,framerate=30/1 ! tensor_query_serversink
```
#### client
```bash
$ gst-launch-1.0 v4l2src ! videoconvert ! videoscale !  video/x-raw,width=300,height=300,format=RGB,framerate=30/1 ! tensor_query_client ! videoconvert ! ximagesink
```
#### client 2 (Optional, To test multiple clients, port 0 means any available port number)
```bash
$ gst-launch-1.0 videotestsrc ! videoconvert ! videoscale !  video/x-raw,width=300,height=300,format=RGB,framerate=30/1 ! tensor_query_client port=0 ! videoconvert ! ximagesink
```

### Object-detection
The client sends the video to the server, the server performs object detection(which requires high-performance work) and send the results to the client.
#### server
```bash
$ gst-launch-1.0 \
    tensor_query_serversrc ! video/x-raw,width=640,height=480,format=RGB,framerate=0/1 ! \
        videoconvert ! videoscale ! video/x-raw,width=300,height=300,format=RGB ! tensor_converter ! \
        tensor_transform mode=arithmetic option=typecast:float32,add:-127.5,div:127.5 ! \
        tensor_filter framework=tensorflow-lite model=tflite_model/ssd_mobilenet_v2_coco.tflite ! \
        tensor_decoder mode=bounding_boxes option1=mobilenet-ssd option2=tflite_model/coco_labels_list.txt option3=tflite_model/box_priors.txt option4=640:480 option5=300:300 ! \
        videoconvert ! tensor_query_serversink
```
#### client
```bash
$ gst-launch-1.0 \
    compositor name=mix sink_0::zorder=2 sink_1::zorder=1 ! videoconvert ! ximagesink \
        v4l2src ! videoconvert ! videoscale ! video/x-raw,width=640,height=480,format=RGB,framerate=10/1 ! tee name=t \
            t. ! queue ! tensor_query_client ! videoconvert ! mix.sink_0 \
            t. ! queue ! mix.sink_1
```

* How to get object detection model
```
$ git clone https://github.com/nnstreamer/nnstreamer-example.git
$ cd nnstreamer-example/bash_script/example_models
$ ./get-model.sh ./get-model.sh object-detection-tflite
```

### MQTT-hybrid
Above two examples, `echo sever` and `Object-detection`, use TCP direct connection. Tensor query provides two methods for connection: TCP direct connection and MQTT-hybrid.
  1) TCP direct connection:  
    The connection between the client and the server uses the IP and port given by the user or default values. Therefore, when the server stops working, the client cannot find another alternative server and stops. With TCP direct connections, flexibility and robustness cannot be provided.
  2) MQTT-hybrid:  
    MQTT-hybrid exchanges the connection information using MQTT. The server publishes connection information to the MQTT broker, the client subscribes them from the MQTT broker and creates TCP connections for data transmission using the information gotten by MQTT. So, MQTT broker transmits only small data such as connection information, and high-bandwidth data is transmitted through TCP direct connection. Because MQTT broker is not suitable for large amounts of data such as high resolution video. The reason for using MQTT is that it can manage connection information through MQTT, so if the connected server stops, the client can find an alternative server, create a new connection and start streaming again. Therefore, MQTT-hybrid has the advantage of flexibility and robustness of the connection by using MQTT and a high-bandwidth data transmission capability through TCP direct connection.

#### server 1
If server 1 is stopped, the client will connect to server 2. Run server 2 and stop server 1 during operation.
```bash
$ gst-launch-1.0 \
    tensor_query_serversrc id=1 port=0 topic=passthrough connect-type=HYBRID ! video/x-raw,width=640,height=480,format=RGB,framerate=0/1 ! \
        videoconvert ! videoscale ! video/x-raw,width=300,height=300,format=RGB ! tensor_converter ! \
        tensor_transform mode=arithmetic option=typecast:float32,add:-127.5,div:127.5 ! \
        tensor_filter framework=tensorflow-lite model=tflite_model/ssd_mobilenet_v2_coco.tflite ! \
        tensor_decoder mode=bounding_boxes option1=mobilenet-ssd option2=tflite_model/coco_labels_list.txt option3=tflite_model/box_priors.txt option4=640:480 option5=300:300 ! \
        videoconvert ! tensor_query_serversink async=false connect-type=HYBRID id=1
```

#### server 2
```bash
$ gst-launch-1.0 \
    tensor_query_serversrc id=2 port=0 topic=passthrough connect-type=HYBRID ! video/x-raw,width=640,height=480,format=RGB,framerate=0/1 ! \
        videoconvert ! videoscale ! video/x-raw,width=300,height=300,format=RGB ! tensor_converter ! \
        tensor_transform mode=arithmetic option=typecast:float32,add:-127.5,div:127.5 ! \
        tensor_filter framework=tensorflow-lite model=tflite_model/ssd_mobilenet_v2_coco.tflite ! \
        tensor_decoder mode=bounding_boxes option1=mobilenet-ssd option2=tflite_model/coco_labels_list.txt option3=tflite_model/box_priors.txt option4=640:480 option5=300:300 ! \
        videoconvert ! tensor_query_serversink async=false connect-type=HYBRID id=2
```

#### client
```bash
$ gst-launch-1.0 \
    compositor name=mix sink_0::zorder=2 sink_1::zorder=1 ! videoconvert ! ximagesink \
        v4l2src ! videoconvert ! videoscale ! video/x-raw,width=640,height=480,format=RGB,framerate=10/1 ! tee name=t \
            t. ! queue ! tensor_query_client port=0 connect-type=HYBRID dest-host=127.0.0.1 dest-port=1883 topic=passthrough ! videoconvert ! mix.sink_0 \
            t. ! queue ! mix.sink_1
```

#### Prerequisite
 - NNStreamer: [link](https://github.com/nnstreamer/nnstreamer/wiki/usage-examples-screenshots)
 - NNStreamer-edge (nnsquery): [link](https://github.com/nnstreamer/nnstreamer-edge/tree/master/src/libsensor)
 - Install mosquitto broker: `$ sudo apt install mosquitto mosquitto-clients`

## tensor query test
### To check the results without running the test: [Daily build result](http://ci.nnstreamer.ai/nnstreamer/ci/daily-build/build_result/latest/log/).
 - GTest results
 ```
 [  173s] ~/rpmbuild/BUILD/nnstreamer-1.7.2
[  173s] ++ pwd
[  173s] + bash /home/abuild/rpmbuild/BUILD/nnstreamer-1.7.2/packaging/run_unittests_binaries.sh ./tests
[  173s] ~/rpmbuild/BUILD/nnstreamer-1.7.2/build ~/rpmbuild/BUILD/nnstreamer-1.7.2
[  173s] [==========] Running 8 tests from 2 test suites.
[  173s] [----------] Global test environment set-up.
[  173s] [----------] 5 tests from tensorQuery
[  173s] [ RUN      ] tensorQuery.serverProperties0
...
```
 - SSAT results
 ```
 [  407s] [Starting] nnstreamer_query
[  408s] ==================================================
[  408s]     Test Group nnstreamer_query Starts.
[  408s] [PASSED] 1-2:gst-launch of case 1-2
...
[  408s] ==================================================
[  408s] [PASSED] Test Group nnstreamer_query Passed
[  408s]
```

### Run test on Tizen
```bash
$ git clone https://github.com/nnstreamer/nnstreamer.git
$ cd nnstreamer
$ gbs build --define "unit_test 1"
```
 * About gbs build, refer [here](/Documentation/getting-started-tizen.md)

### Run test on Ubuntu
For gtest based test cases
```bash
$ cd nnstreamer
$ meson build
$ ninja -C build test
# or if you want to run tensor_query only
$ cd nnstreamer
$ meson build
$ ninja -C build install
$ cd build
$ ./tests/unittest_query
```
For SSAT based test cases
```bash
$ cd nnstreamer/tests/nnstreamer_query
$ ssat # or $ bash runTest.sh
```
 * For more detailed installation methods, see [here](/Documentation/how-to-run-examples.md).


## Appendix
### Available elements on query server.
Multiple `tensor_query_client` can connect to the query server. The `query_serversrc` add a unique client ID (given by the query server) to the meta of the GstBuffer to distinguish clients. If there is an element that does not copy meta information, the `tensor_query_serversink` cannot send it to the client because it does not know which client receive the buffer.  
Please check list [here](https://github.com/nnstreamer/nnstreamer/wiki/Available-elements-on-query-server)

`tensor_converter` and `tensor_aggregator` collect the incoming data of each client separately until an output frame is complete, and each of them keeps the pending data of at most 1023 client IDs at a time. When data of a new client ID arrives beyond that, the element first releases the IDs that have no pending data, and if every ID has some, it drops the pending data of the least recently used ID; the next buffer of that client then starts a new output frame. The output of that client stays shifted by the dropped data from then on. A negative client ID is handled like any other ID.
