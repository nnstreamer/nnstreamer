##
# SPDX-License-Identifier: LGPL-2.1-only
#
# Copyright (C) 2026 Samsung Electronics
#
# @file    gen_uint8_conv_chain.py
# @brief   Generate uint8_conv_chain.tflite and uint8_conv_chain_tail16.tflite,
#          whose CPU kernels read past the end of a large input and of a large
#          output
# @author  MyungJoo Ham <myungjoo.ham@samsung.com>
#
# XNNPACK may load up to XNN_EXTRA_BYTES (16 B) past the end of a tensor it
# reads. LiteRT's own host buffers carry that tail; memory a caller hands over
# for zero-copy does not, so a tensor ending right before an unmapped page
# faults. The litert sub-plugin tests need a model that actually performs such
# a read on a tensor large enough to be wrapped (256 KiB and up), on both
# sides:
#
#   uint8_conv_chain.tflite, sizes a multiple of 64, so an aligned tensor can
#   end right at a page end:
#     input  : uint8 [1, 320, 320, 3]  (307200 B), read by a 1x1 conv
#     output0: uint8 [1, 320, 320, 4]  (409600 B), also read by a second 1x1 conv
#     output1: uint8 [1, 320, 320, 1]  (102400 B)
#
#   uint8_conv_chain_tail16.tflite, sizes 48 past a multiple of 64, so an
#   aligned tensor can end exactly 16 B before a page end:
#     input  : uint8 [1, 80, 1281, 3]  (307440 B), read by a 1x1 conv
#     output0: uint8 [1, 80, 1281, 3]  (307440 B), also read by a second 1x1 conv
#     output1: uint8 [1, 80, 1281, 1]  (102480 B)
#
# Only the legacy uint8 quantization makes the conv read uint8 directly. The
# TF2 full-integer path puts a QUANTIZE op in front of the input instead, and
# that one stays within bounds, so this uses the TF1 converter on a graph with
# fake-quant nodes.
#
# Usage: python3 gen_uint8_conv_chain.py   (in this directory)
# Requires: tensorflow (verified with 2.16.2 and numpy 1.26)

"""Generate the uint8 conv chain models (uint8 input -> conv -> conv, two outputs)."""

import numpy as np
import tensorflow as tf

MODELS = [
    ("uint8_conv_chain.tflite", 320, 320, 4),
    ("uint8_conv_chain_tail16.tflite", 80, 1281, 3),
]

tf1 = tf.compat.v1


def fake_quant(t, lo, hi):
    """Attach fixed quantization ranges to a tensor."""
    return tf1.quantization.fake_quant_with_min_max_args(t, min=lo, max=hi)


def convert(height, width, mid):
    """Build one graph and return it converted with uint8 inference."""
    tf1.reset_default_graph()
    rng = np.random.default_rng(0)

    x = tf1.placeholder(tf.float32, [1, height, width, 3], name="input")
    w1 = tf.constant(rng.uniform(-1, 1, (1, 1, 3, mid)).astype(np.float32))
    w2 = tf.constant(rng.uniform(-1, 1, (1, 1, mid, 1)).astype(np.float32))

    y = fake_quant(
        tf.nn.conv2d(fake_quant(x, 0.0, 255.0), fake_quant(w1, -1.0, 1.0), 1, "VALID"),
        -800.0,
        800.0,
    )
    z = fake_quant(tf.nn.conv2d(y, fake_quant(w2, -1.0, 1.0), 1, "VALID"), -3200.0, 3200.0)
    outputs = [tf.identity(y, name="output0"), tf.identity(z, name="output1")]

    with tf1.Session() as sess:
        converter = tf1.lite.TFLiteConverter.from_session(sess, [x], outputs)
        converter.inference_type = tf.uint8
        converter.quantized_input_stats = {"input": (0.0, 1.0)}
        return converter.convert()


def main():
    """Write every model in MODELS."""
    tf1.disable_eager_execution()
    for out, height, width, mid in MODELS:
        tflite = convert(height, width, mid)
        with open(out, "wb") as f:
            f.write(tflite)

        interp = tf.lite.Interpreter(model_content=tflite)
        inputs = [(d["shape"].tolist(), d["dtype"].__name__) for d in interp.get_input_details()]
        outputs = [(d["shape"].tolist(), d["dtype"].__name__) for d in interp.get_output_details()]
        print(f"wrote {out} ({len(tflite)} bytes), inputs {inputs}, outputs {outputs}")


if __name__ == "__main__":
    main()
