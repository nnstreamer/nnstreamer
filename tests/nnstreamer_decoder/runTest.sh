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
    python3 generateGoldenTestResult.py
    python3 ../nnstreamer_converter/generateGoldenTestResult.py 8
    sopath=$1
fi
convertBMP2PNG

function do_test() {
    param="${4}_gen_golden_data"
    gstTest "--gst-plugin-path=${PATH_TO_PLUGIN} filesrc location=testcase01_${1}_${2}x${3}.png ! pngdec ! videoscale ! imagefreeze ! videoconvert ! video/x-raw,format=${1},width=${2},height=${3},framerate=0/1 ! filesink location=\"testcase01_${1}_${2}x${3}.golden.raw\" sync=true" $param 0 0 $PERFORMANCE

    gstTest "--gst-plugin-path=${PATH_TO_PLUGIN} filesrc location=testcase01_${1}_${2}x${3}.png ! pngdec ! videoscale ! imagefreeze ! videoconvert ! video/x-raw,format=${1},width=${2},height=${3},framerate=0/1 ! tensor_converter ! tensor_decoder mode=direct_video ! filesink location=\"testcase01_${1}_${2}x${3}.log\" sync=true" ${4} 0 0 $PERFORMANCE

    python3 checkResult.py testcase01_${1}_${2}x${3}.golden.raw testcase01_${1}_${2}x${3}.log ${1} ${2} ${3}
    testResult $? 1 "Golden Test ${4} comparison" 0 1
}

do_test RGB 640 480 1
do_test RGB 642 480 1-1
do_test BGRx 640 480 1-2
do_test BGRx 642 480 1-3

# Test with a stream of 10 small PNG frames
gstTest "--gst-plugin-path=${PATH_TO_PLUGIN} multifilesrc location=\"testsequence_%1d.png\" index=0 caps=\"image/png,framerate=\(fraction\)30/1\" ! pngdec ! videoconvert ! video/x-raw, format=RGB ! tensor_converter ! tee name=t ! queue ! tensor_decoder mode=direct_video ! filesink location=\"testcase2.dec.log\" sync=true t. ! queue ! filesink location=\"testcase2.con.log\" sync=true" 2 0 0 $PERFORMANCE
callCompareTest testcase2.con.log testcase2.dec.log 2 "Compare for case 2" 0 0

# Expand the unit test coverage
## Set Property with option*
gstTest "--gst-plugin-path=${PATH_TO_PLUGIN} multifilesrc location=\"testsequence_%1d.png\" index=0 caps=\"image/png,framerate=\(fraction\)30/1\" ! pngdec ! videoconvert ! video/x-raw, format=RGB ! tensor_converter ! tee name=t ! queue ! tensor_decoder mode=direct_video option1=\"nothing\" option2=\"else\" option3=\"matters\" option4=\"whattheheck=is\" option5=\"goingon=idontknow\" option6=\"whydowehave\" option7=\"somany\" option8=\"options\" option9=\"whydontyouguess\" ! filesink location=\"testcase3.dec.log\" sync=true t. ! queue ! filesink location=\"testcase3.con.log\" sync=true" 3 0 0 $PERFORMANCE
callCompareTest testcase3.con.log testcase3.dec.log 3 "Compare for case 3" 0 0

## Trigger "decoder not configured"
gstTest "--gst-plugin-path=${PATH_TO_PLUGIN} videotestsrc ! tensor_converter ! tensor_decoder mode=direct_video ! video/mpeg ! fakesink" 4F_n 0 1 $PERFORMANCE

# Dynamic tensor config update test

# Check existence of tensor_decoder && tensor_converter flatbuf sub-plugin
check_decoder=$(gst-inspect-1.0 --gst-plugin-path=${PATH_TO_PLUGIN} tensor_decoder | grep flatbuf)
check_converter=$(gst-inspect-1.0 --gst-plugin-path=${PATH_TO_PLUGIN} tensor_converter | grep flatbuf)
if [[ ! $check_decoder || ! $check_converter ]]; then
    echo "Cannot find flatbuf sub-plugin"
    echo "Skip flatbuf related tests"
else
    ## After converting the flatbuf to the tensor, it is tested whether the config is updated in runtime.
    gstTest "--gst-plugin-path=${PATH_TO_PLUGIN} videotestsrc num-buffers=3 ! videoconvert ! video/x-raw, width=640, height=480, framerate=5/1,format=RGB ! \
        tee name=t ! queue ! multifilesink location=\"test_05_raw_%1d.log\"
        t. ! queue ! tensor_converter ! tensor_decoder mode=flatbuf ! other/flatbuf-tensor ! tensor_converter ! \
            tensor_decoder mode=direct_video ! multifilesink location=\"test_05_decoded_%1d.log\" sync=true" 5 0 0 $PERFORMANCE
    callCompareTest test_05_raw_0.log test_05_decoded_0.log 5-1 "Compare for case 5-1" 1 0
    callCompareTest test_05_raw_1.log test_05_decoded_1.log 5-2 "Compare for case 5-2" 1 0
    callCompareTest test_05_raw_2.log test_05_decoded_2.log 5-3 "Compare for case 5-3" 1 0
fi

# Check existence of tensor_decoder && tensor_converter protobuf sub-plugin
check_decoder=$(gst-inspect-1.0 --gst-plugin-path=${PATH_TO_PLUGIN} tensor_decoder | grep protobuf)
check_converter=$(gst-inspect-1.0 --gst-plugin-path=${PATH_TO_PLUGIN} tensor_converter | grep protobuf)
if [[ ! $check_decoder || ! $check_converter ]]; then
    echo "Cannot find protobuf sub-plugin"
    echo "Skip protobuf related tests"
else
    ## After converting the protobuf to the tensor, it is tested whether the config is updated in runtime.
    gstTest "--gst-plugin-path=${PATH_TO_PLUGIN} videotestsrc num-buffers=3 ! videoconvert ! video/x-raw, width=640, height=480, framerate=5/1,format=RGB ! \
        tee name=t ! queue ! multifilesink location=\"test_06_raw_%1d.log\"
        t. ! queue ! tensor_converter ! tensor_decoder mode=protobuf ! other/protobuf-tensor ! tensor_converter ! \
            tensor_decoder mode=direct_video ! multifilesink location=\"test_06_decoded_%1d.log\" sync=true" 6 0 0 $PERFORMANCE
    callCompareTest test_06_raw_0.log test_06_decoded_0.log 6-1 "Compare for case 6-1" 1 0
    callCompareTest test_06_raw_1.log test_06_decoded_1.log 6-2 "Compare for case 6-2" 1 0
    callCompareTest test_06_raw_2.log test_06_decoded_2.log 6-3 "Compare for case 6-3" 1 0
fi


# Test for GRAY16_BE
gstTest "--gst-plugin-path=${PATH_TO_PLUGIN} videotestsrc num-buffers=1 ! videoconvert ! videoscale ! video/x-raw, width=160, height=120, framerate=5/1,format=GRAY16_BE ! tee name =t t. ! queue ! tensor_converter ! tensor_decoder mode=direct_video option1=GRAY16_BE ! filesink location=\"testcase7_dv.raw\" sync=true t. ! queue ! filesink location=\"testcase7_origin.raw\" sync=true" 7 0 0 $PERFORMANCE
callCompareTest testcase7_origin.raw testcase7_dv.raw 7 "Compare for case 7" 0 0

# Test for GRAY16_LE
gstTest "--gst-plugin-path=${PATH_TO_PLUGIN} videotestsrc num-buffers=1 ! videoconvert ! videoscale ! video/x-raw, width=160, height=120, framerate=5/1,format=GRAY16_LE ! tee name =t t. ! queue ! tensor_converter ! tensor_decoder mode=direct_video option1=GRAY16_LE ! filesink location=\"testcase8_dv.raw\" sync=true t. ! queue ! filesink location=\"testcase8_origin.raw\" sync=true" 8 0 0 $PERFORMANCE
callCompareTest testcase8_origin.raw testcase8_dv.raw 8 "Compare for case 8" 0 0

# GRAY16 rows of 161 pixels are padded from 322 to 324 bytes, and those of 162 pixels need no padding
function gray16_width_test() {
    gstTest "--gst-plugin-path=${PATH_TO_PLUGIN} videotestsrc num-buffers=1 ! videoconvert ! videoscale ! video/x-raw, width=${2}, height=${3}, framerate=5/1,format=${1} ! tee name=t t. ! queue ! tensor_converter ! tensor_decoder mode=direct_video option1=${1} ! filesink location=\"testcase10_${1}_${2}_dv.raw\" sync=true t. ! queue ! filesink location=\"testcase10_${1}_${2}_origin.raw\" sync=true" ${4} 0 0 $PERFORMANCE
    python3 checkResult.py testcase10_${1}_${2}_origin.raw testcase10_${1}_${2}_dv.raw ${1} ${2} ${3}
    testResult $? ${4} "Golden Test ${4} comparison" 0 1
}

gray16_width_test GRAY16_LE 161 120 10-1
gray16_width_test GRAY16_LE 162 120 10-2
gray16_width_test GRAY16_BE 161 120 10-3
gray16_width_test GRAY16_BE 162 120 10-4

# A uint8 tensor is refused for GRAY16
gstTest "--gst-plugin-path=${PATH_TO_PLUGIN} videotestsrc num-buffers=1 ! videoconvert ! video/x-raw, width=161, height=120, format=GRAY8 ! tensor_converter ! tensor_decoder mode=direct_video option1=GRAY16_LE ! fakesink" 10-5_n 0 1 $PERFORMANCE

# A basetransform downstream: RGB rows of 642 pixels are padded from 1926 to 1928 bytes
## videoconvert converts to BGRx and offers its own buffer pool
gstTest "--gst-plugin-path=${PATH_TO_PLUGIN} videotestsrc num-buffers=1 ! video/x-raw, width=642, height=4, framerate=5/1, format=RGB ! tee name=t t. ! queue ! tensor_converter ! tensor_decoder mode=direct_video ! videoconvert ! video/x-raw, format=BGRx ! filesink location=\"testcase11_dv.raw\" sync=true t. ! queue ! videoconvert ! video/x-raw, format=BGRx ! filesink location=\"testcase11_origin.raw\" sync=true" 11 0 0 $PERFORMANCE
callCompareTest testcase11_origin.raw testcase11_dv.raw 11 "Compare for case 11" 0 0
## videoconvert passes RGB through and offers no buffer pool
## videotestsrc leaves its row padding unset, so only the pixels are compared
gstTest "--gst-plugin-path=${PATH_TO_PLUGIN} videotestsrc num-buffers=1 ! video/x-raw, width=642, height=4, framerate=5/1, format=RGB ! tee name=t t. ! queue ! tensor_converter ! tensor_decoder mode=direct_video ! videoconvert ! video/x-raw, format=RGB ! filesink location=\"testcase11-1_dv.raw\" sync=true t. ! queue ! filesink location=\"testcase11-1_origin.raw\" sync=true" 11-1 0 0 $PERFORMANCE
python3 checkResult.py testcase11-1_origin.raw testcase11-1_dv.raw RGB 642 4
testResult $? 11-1 "Golden Test 11-1 comparison" 0 1
## The decoder cannot output I420 for a 3-channel tensor; the RGB twin shows the format is the only cause
gstTest "--gst-plugin-path=${PATH_TO_PLUGIN} videotestsrc num-buffers=1 ! video/x-raw, width=642, height=4, framerate=5/1, format=RGB ! tensor_converter ! tensor_decoder mode=direct_video ! video/x-raw, format=RGB ! fakesink" 11-2 0 0 $PERFORMANCE
gstTest "--gst-plugin-path=${PATH_TO_PLUGIN} videotestsrc num-buffers=1 ! video/x-raw, width=642, height=4, framerate=5/1, format=RGB ! tensor_converter ! tensor_decoder mode=direct_video ! video/x-raw, format=I420 ! fakesink" 11-3_n 0 1 $PERFORMANCE

# Two 1-pixel RGB rows occupy eight bytes including padding. Equal file
# sizes alone cannot detect a short frame or extra data after the frame.
printf 'abc0def' > testcase12.raw
python3 checkResult.py testcase12.raw testcase12.raw RGB 1 2
test "$?" -eq 3
testResult $? 12-1 "Reject a missing final padding byte" 0 1

python3 checkResult.py testcase12.raw testcase12.raw RGB 1 1
test "$?" -eq 3
testResult $? 12-2 "Reject data after the frame" 0 1

python3 checkResult.py testcase12.raw testcase12.raw RGB 1 3
test "$?" -eq 3
testResult $? 12-3 "Reject missing pixels before indexing the frame" 0 1

# The padding bytes themselves need not match.
printf 'abc0def0' > testcase12.raw
printf 'abc1def2' > testcase12_other.raw
python3 checkResult.py testcase12.raw testcase12_other.raw RGB 1 2
testResult $? 12-4 "Ignore differences in row padding" 0 1

# Test all supported video formats of direct video
function video_format_test() {
    gstTest "--gst-plugin-path=${PATH_TO_PLUGIN} videotestsrc num-buffers=1 ! videoconvert ! videoscale ! video/x-raw,format=${1},width=640,height=480,framerate=0/1 ! filesink location=\"testcase09_${1}.golden.raw\" sync=true" "Generate golden test for ${1}" 0 0 $PERFORMANCE

    gstTest "--gst-plugin-path=${PATH_TO_PLUGIN} videotestsrc num-buffers=1 ! videoconvert ! videoscale ! video/x-raw,format=${1},width=640,height=480,framerate=0/1 ! tensor_converter ! tensor_decoder mode=direct_video option1=${1} ! filesink location=\"testcase09_${1}.log\" sync=true" "direct video conversion result ${1}" 0 0 $PERFORMANCE

    callCompareTest testcase09_${1}.golden.raw testcase09_${1}.log 1 "Test ${1} comparison" 0 0
}

VIDEO_FORMAT=("GRAY8" "GRAY16_LE" "GRAY16_BE" "RGB" "BGR" "RGBx" "BGRx" "xRGB" "xBGR" "RGBA" "BGRA" "ARGB" "ABGR")
for FORMAT in "${VIDEO_FORMAT[@]}"; do
    video_format_test ${FORMAT}
done

rm *.log *.bmp *.png *.golden *.raw

report
