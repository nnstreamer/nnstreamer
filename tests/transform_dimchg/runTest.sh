#!/usr/bin/env bash
##
## SPDX-License-Identifier: LGPL-2.1-only
##
## @file runTest.sh
## @author MyungJoo Ham <myungjoo.ham@gmail.com>
## @date Nov 01 2018
## @brief SSAT Test Cases for NNStreamer
##
if [[ "$SSATAPILOADED" != "1" ]]; then
    SILENT=0
    INDEPENDENT=1
    search="ssat-api.sh"
    source $search
    printf "${Blue}Independent Mode${NC}"
fi

# This is compatible with SSAT (https://github.com/myungjoo/SSAT)
testInit $1

PATH_TO_PLUGIN="../../build"

if [ "$SKIPGEN" == "YES" ]; then
    echo "Test Case Generation Skipped"
    sopath=$2
else
    echo "Test Case Generation Started"
    python3 ../nnstreamer_converter/generateGoldenTestResult.py 8
    python3 ../nnstreamer_converter/generateTest.py
    sopath=$1
fi
convertBMP2PNG

# Test gst availability. (0)
gstTest "videotestsrc num-buffers=1 ! video/x-raw,format=RGB,width=280,height=40,framerate=0/1 ! videoconvert ! video/x-raw, format=RGB ! filesink location=\"testcase.apitest.log\" sync=true" 0 0 0 $PERFORMANCE

# Test with small stream (1, 2)
gstTest "--gst-plugin-path=${PATH_TO_PLUGIN} multifilesrc location=\"testsequence_%1d.png\" index=0 caps=\"image/png,framerate=\(fraction\)30/1\" ! pngdec ! videoconvert ! video/x-raw, format=RGB ! tensor_converter ! tee name=t ! queue ! tensor_transform mode=dimchg option=0:2 ! filesink location=\"testcase01.dimchg02.log\" sync=true t. ! queue ! filesink location=\"testcase01.direct.log\" sync=true" 1 0 0 $PERFORMANCE
# dim1 = 3 (RGB)
# rbs = 16 x 16 x 3
# es = 1
python3 checkResult.py dimchg0:b testcase01.direct.log testcase01.dimchg02.log 3 768 1
testResult $? 1 "Golden test comparison" 0 1

gstTest "--gst-plugin-path=${PATH_TO_PLUGIN} multifilesrc location=\"testsequence_%1d.png\" index=0 caps=\"image/png,framerate=\(fraction\)30/1\" ! pngdec ! videoconvert ! video/x-raw, format=BGRx ! tensor_converter ! tee name=t ! queue ! tensor_transform mode=dimchg option=0:2 ! filesink location=\"testcase02.dimchg02.log\" sync=true t. ! queue ! filesink location=\"testcase02.direct.log\" sync=true" 2 0 0 $PERFORMANCE
# dim1 = 3 (RGB)
# rbs = 16 x 16 x 3
# es = 1
python3 checkResult.py dimchg0:b testcase02.direct.log testcase02.dimchg02.log 4 1024 1
testResult $? 2 "Golden test comparison" 0 1

gstTest "--gst-plugin-path=${PATH_TO_PLUGIN} \
        multifilesrc location=\"testsequence_%1d.png\" index=0 caps=\"image/png,framerate=\(fraction\)30/1\" ! pngdec ! videoconvert ! video/x-raw, format=BGRx ! tensor_converter ! tee name=t \
        t. ! queue ! mux.sink_0 \
        t. ! queue ! mux.sink_1 \
        t. ! queue ! mux.sink_2 \
        tensor_mux name=mux ! tensor_transform mode=dimchg option=0:2  ! tensor_demux name=demux \
        demux.src_0 ! queue ! filesink location=\"testcase03_0.dimchg02.log\" sync=true \
        demux.src_1 ! queue ! filesink location=\"testcase03_1.dimchg02.log\" sync=true \
        demux.src_2 ! queue ! filesink location=\"testcase03_2.dimchg02.log\" sync=true \
        t. ! queue ! filesink location=\"testcase03.direct.log\" sync=true" 3 0 0 $PERFORMANCE
python3 checkResult.py dimchg0:b testcase03.direct.log testcase03_0.dimchg02.log 4 1024 1
testResult $? 2 "Golden test comparison 3-0" 0 1
python3 checkResult.py dimchg0:b testcase03.direct.log testcase03_1.dimchg02.log 4 1024 1
testResult $? 2 "Golden test comparison 3-1" 0 1
python3 checkResult.py dimchg0:b testcase03.direct.log testcase03_2.dimchg02.log 4 1024 1
testResult $? 2 "Golden test comparison 3-2" 0 1

# Test with rank 6 input
gstTest "--gst-plugin-path=${PATH_TO_PLUGIN} filesrc location=\"test_01.dat\" blocksize=-1 ! application/octet-stream ! tensor_converter input-dim=3:10:10:4:5:6 input-type=int8 ! tee name=t ! queue ! tensor_transform mode=dimchg option=0:2 ! filesink location=\"testcase04.dimchg02.log\" sync=true t. ! queue ! filesink location=\"testcase04.direct.log\" sync=true" 4 0 0 $PERFORMANCE
# dim1 = 3
# rbs = 3 x 10 x 10
# es = 1
python3 checkResult.py dimchg0:b testcase04.direct.log testcase04.dimchg02.log 3 300 1
testResult $? 4 "Golden test comparison" 0 1

# Test with high(4) dimchg option
gstTest "--gst-plugin-path=${PATH_TO_PLUGIN} filesrc location=\"test_01.dat\" blocksize=-1 ! application/octet-stream ! tensor_converter input-dim=3:10:10:4:5:6 input-type=int8 ! tee name=t ! queue ! tensor_transform mode=dimchg option=0:4 ! filesink location=\"testcase05.dimchg04.log\" sync=true t. ! queue ! filesink location=\"testcase05.direct.log\" sync=true" 5 0 0 $PERFORMANCE
# dim1 = 3
# rbs = 3 x 10 x 10 x 4 x 5
# es = 1
python3 checkResult.py dimchg0:b testcase05.direct.log testcase05.dimchg04.log 3 6000 1
testResult $? 5 "Golden test comparison" 0 1

# Test with a non-zero FROM_DIM (6, 7), checked against numpy.moveaxis
gstTest "--gst-plugin-path=${PATH_TO_PLUGIN} filesrc location=\"test_01.dat\" blocksize=-1 ! application/octet-stream ! tensor_converter input-dim=3:10:10:4:5:6 input-type=int8 ! tee name=t ! queue ! tensor_transform mode=dimchg option=1:2 ! filesink location=\"testcase06.dimchg12.log\" sync=true t. ! queue ! filesink location=\"testcase06.direct.log\" sync=true" 6 0 0 $PERFORMANCE
python3 checkResult.py dimchg testcase06.direct.log testcase06.dimchg12.log 3:10:10:4:5:6 int8 1 2
testResult $? 6 "Golden test comparison" 0 1

gstTest "--gst-plugin-path=${PATH_TO_PLUGIN} filesrc location=\"test_01.dat\" blocksize=-1 ! application/octet-stream ! tensor_converter input-dim=3:10:10:4:5:6 input-type=int8 ! tee name=t ! queue ! tensor_transform mode=dimchg option=2:3 ! filesink location=\"testcase07.dimchg23.log\" sync=true t. ! queue ! filesink location=\"testcase07.direct.log\" sync=true" 7 0 0 $PERFORMANCE
python3 checkResult.py dimchg testcase07.direct.log testcase07.dimchg23.log 3:10:10:4:5:6 int8 2 3
testResult $? 7 "Golden test comparison" 0 1

# Test with a non-zero FROM_DIM spanning two dimensions and a 4-byte element (8)
gstTest "--gst-plugin-path=${PATH_TO_PLUGIN} filesrc location=\"test_00.dat\" blocksize=-1 ! application/octet-stream ! tensor_converter input-dim=8:4:2:4:4 input-type=float32 ! tee name=t ! queue ! tensor_transform mode=dimchg option=1:3 ! filesink location=\"testcase08.dimchg13.log\" sync=true t. ! queue ! filesink location=\"testcase08.direct.log\" sync=true" 8 0 0 $PERFORMANCE
python3 checkResult.py dimchg testcase08.direct.log testcase08.dimchg13.log 8:4:2:4:4 float32 1 3
testResult $? 8 "Golden test comparison" 0 1

# Move an outer dimension inward across several dimensions, keeping dim 0 intact.
gstTest "--gst-plugin-path=${PATH_TO_PLUGIN} filesrc location=\"test_01.dat\" blocksize=-1 ! application/octet-stream ! tensor_converter input-dim=3:10:10:4:5:6 input-type=int8 ! tee name=t ! queue ! tensor_transform mode=dimchg option=4:1 ! filesink location=\"testcase09.dimchg41.log\" sync=true t. ! queue ! filesink location=\"testcase09.direct.log\" sync=true" 9 0 0 $PERFORMANCE
python3 checkResult.py dimchg testcase09.direct.log testcase09.dimchg41.log 3:10:10:4:5:6 int8 4 1
testResult $? 9 "Golden test comparison" 0 1

# TO_DIM must be a dimension of the incoming tensor: rank-6 input has none at 6 (10_n)
gstTest "--gst-plugin-path=${PATH_TO_PLUGIN} filesrc location=\"test_01.dat\" blocksize=-1 ! application/octet-stream ! tensor_converter input-dim=3:10:10:4:5:6 input-type=int8 ! tensor_transform mode=dimchg option=1:6 ! filesink location=\"testcase10.dimchg16.log\" sync=true" 10_n 0 1 $PERFORMANCE

# TO_DIM beyond the rank limit is refused as an option string (11_n)
gstTest "--gst-plugin-path=${PATH_TO_PLUGIN} filesrc location=\"test_01.dat\" blocksize=-1 ! application/octet-stream ! tensor_converter input-dim=3:10:10:4:5:6 input-type=int8 ! tensor_transform mode=dimchg option=1:16 ! filesink location=\"testcase11.dimchg116.log\" sync=true" 11_n 0 1 $PERFORMANCE

# Move the innermost axis of a rank-5 float32 tensor to axis 3 (12).
gstTest "--gst-plugin-path=${PATH_TO_PLUGIN} filesrc location=\"test_00.dat\" blocksize=-1 ! application/octet-stream ! tensor_converter input-dim=8:4:2:4:4 input-type=float32 ! tee name=t ! queue ! tensor_transform mode=dimchg option=0:3 ! filesink location=\"testcase12.dimchg03.log\" sync=true t. ! queue ! filesink location=\"testcase12.direct.log\" sync=true" 12 0 0 $PERFORMANCE
# A repeated block contains 8 * 4 * 2 * 4 float32 elements.
python3 checkResult.py dimchg0:b testcase12.direct.log testcase12.dimchg03.log 8 1024 4
testResult $? 12 "Golden test comparison (float32)" 0 1

# Two empty outputs cannot demonstrate that a transform produced data (13_n).
python3 checkResult.py dimchg0:b /dev/null /dev/null 8 1024 4
testResult $? 13_n "Reject empty tensor streams" 0 0

# Move a float32 dimension to the innermost position in each batch.
gstTest "--gst-plugin-path=${PATH_TO_PLUGIN} filesrc location=\"test_00.dat\" blocksize=-1 ! application/octet-stream ! tensor_converter input-dim=8:4:2:4:4 input-type=float32 ! tee name=t ! queue ! tensor_transform mode=dimchg option=3:0 ! filesink location=\"testcase14.dimchg30.log\" sync=true t. ! queue ! filesink location=\"testcase14.direct.log\" sync=true" 14 0 0 $PERFORMANCE
python3 checkResult.py dimchg testcase14.direct.log testcase14.dimchg30.log 8:4:2:4:4 float32 3 0
testResult $? 14 "Golden test comparison" 0 1

# Moving two absent axes leaves the caps unchanged but must not emit data.
gstTest "--gst-plugin-path=${PATH_TO_PLUGIN} filesrc location=\"test_01.dat\" blocksize=-1 ! application/octet-stream ! tensor_converter input-dim=3:10:10:4:5:6 input-type=int8 ! tensor_transform mode=dimchg option=7:6 ! filesink location=\"testcase15.dimchg76.log\" sync=true" 15_n 0 1 $PERFORMANCE

# A rank-6 tensor has no source axis 6.
gstTest "--gst-plugin-path=${PATH_TO_PLUGIN} filesrc location=\"test_01.dat\" blocksize=-1 ! application/octet-stream ! tensor_converter input-dim=3:10:10:4:5:6 input-type=int8 ! tensor_transform mode=dimchg option=6:0 ! filesink location=\"testcase16.log\" sync=true" 16_n 0 1 $PERFORMANCE

# The source index must fit the supported rank limit.
gstTest "--gst-plugin-path=${PATH_TO_PLUGIN} filesrc location=\"test_01.dat\" blocksize=-1 ! application/octet-stream ! tensor_converter input-dim=3:10:10:4:5:6 input-type=int8 ! tensor_transform mode=dimchg option=16:0 ! filesink location=\"testcase17.log\" sync=true" 17_n 0 1 $PERFORMANCE

# Moving axis 4 to 1 cannot keep the original shape.
gstTest "--gst-plugin-path=${PATH_TO_PLUGIN} filesrc location=\"test_01.dat\" blocksize=-1 ! application/octet-stream ! tensor_converter input-dim=3:10:10:4:5:6 input-type=int8 ! tensor_transform mode=dimchg option=4:1 ! \"other/tensor,dimension=(string)3:10:10:4:5:6\" ! filesink location=\"testcase18.log\" sync=true" 18_n 0 1 $PERFORMANCE

rm *.log *.bmp *.png *.golden *.raw *.dat

report
