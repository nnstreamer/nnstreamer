##
# SPDX-License-Identifier: LGPL-2.1-only
#
# Copyright (C) 2026 Samsung Electronics
#
# @file    gen_custom_op_model.py
# @brief   Generate custom_op_affine.tflite, a model made of one custom op
# @author  MyungJoo Ham <myungjoo.ham@samsung.com>
#
# The model has one float32 input of shape [1, 4] and one output of the same
# shape, computed by a single custom op "NnsTestAffine" (version 1). No
# TensorFlow Lite build has a kernel for it, so the model loads only when the
# kernel is registered at run time: the tensorflow-lite sub-plugin does that
# with its CustomOp option, and the test library
# tests/nnstreamer_filter_tensorflow2_lite/tflite_custom_op.cc provides it.
#
# The flatbuffer is written field by field against the TensorFlow Lite schema
# (tensorflow/lite/schema/schema.fbs), so neither TensorFlow nor flatc is
# needed: only the flatbuffers Python package.
#
# Usage: python3 gen_custom_op_model.py   (in this directory)
# Requires: flatbuffers

"""Generate custom_op_affine.tflite (input [1, 4] -> custom op -> output [1, 4])."""

import flatbuffers

OUT = "custom_op_affine.tflite"
OP_NAME = "NnsTestAffine"
SHAPE = [1, 4]

BUILTIN_CUSTOM = 32  # BuiltinOperator.CUSTOM
TENSOR_FLOAT32 = 0  # TensorType.FLOAT32


def int_vector(builder, values):
    """Write a vector of int32 and return its offset."""
    builder.StartVector(4, len(values), 4)
    for v in reversed(values):
        builder.PrependInt32(v)
    return builder.EndVector()


def table_vector(builder, offsets):
    """Write a vector of tables (offsets) and return its offset."""
    builder.StartVector(4, len(offsets), 4)
    for off in reversed(offsets):
        builder.PrependUOffsetTRelative(off)
    return builder.EndVector()


def tensor(builder, name):
    """Write a float32 tensor of SHAPE without data (buffer 0)."""
    name_off = builder.CreateString(name)
    shape_off = int_vector(builder, SHAPE)
    builder.StartObject(4)
    builder.PrependUOffsetTRelativeSlot(0, shape_off, 0)  # shape
    builder.PrependInt8Slot(1, TENSOR_FLOAT32, 0)  # type
    builder.PrependUint32Slot(2, 0, 0)  # buffer
    builder.PrependUOffsetTRelativeSlot(3, name_off, 0)  # name
    return builder.EndObject()


def build():
    """Build the model and return its bytes."""
    builder = flatbuffers.Builder(1024)

    # Buffer 0 is the empty buffer every tensor without data refers to.
    builder.StartObject(1)
    buffer0 = builder.EndObject()

    custom_code = builder.CreateString(OP_NAME)
    builder.StartObject(4)
    builder.PrependInt8Slot(0, BUILTIN_CUSTOM, 0)  # deprecated_builtin_code
    builder.PrependUOffsetTRelativeSlot(1, custom_code, 0)  # custom_code
    builder.PrependInt32Slot(2, 1, 1)  # version
    builder.PrependInt32Slot(3, BUILTIN_CUSTOM, 0)  # builtin_code
    opcode = builder.EndObject()

    tensors = [tensor(builder, "x"), tensor(builder, "y")]

    op_inputs = int_vector(builder, [0])
    op_outputs = int_vector(builder, [1])
    builder.StartObject(3)
    builder.PrependUint32Slot(0, 0, 0)  # opcode_index
    builder.PrependUOffsetTRelativeSlot(1, op_inputs, 0)  # inputs
    builder.PrependUOffsetTRelativeSlot(2, op_outputs, 0)  # outputs
    operator = builder.EndObject()

    sg_tensors = table_vector(builder, tensors)
    sg_inputs = int_vector(builder, [0])
    sg_outputs = int_vector(builder, [1])
    sg_operators = table_vector(builder, [operator])
    sg_name = builder.CreateString("main")
    builder.StartObject(5)
    builder.PrependUOffsetTRelativeSlot(0, sg_tensors, 0)  # tensors
    builder.PrependUOffsetTRelativeSlot(1, sg_inputs, 0)  # inputs
    builder.PrependUOffsetTRelativeSlot(2, sg_outputs, 0)  # outputs
    builder.PrependUOffsetTRelativeSlot(3, sg_operators, 0)  # operators
    builder.PrependUOffsetTRelativeSlot(4, sg_name, 0)  # name
    subgraph = builder.EndObject()

    opcodes = table_vector(builder, [opcode])
    subgraphs = table_vector(builder, [subgraph])
    buffers = table_vector(builder, [buffer0])
    description = builder.CreateString("nnstreamer custom-op test model")
    builder.StartObject(5)
    builder.PrependUint32Slot(0, 3, 0)  # version
    builder.PrependUOffsetTRelativeSlot(1, opcodes, 0)  # operator_codes
    builder.PrependUOffsetTRelativeSlot(2, subgraphs, 0)  # subgraphs
    builder.PrependUOffsetTRelativeSlot(3, description, 0)  # description
    builder.PrependUOffsetTRelativeSlot(4, buffers, 0)  # buffers
    model = builder.EndObject()

    builder.Finish(model, file_identifier=b"TFL3")
    return builder.Output()


def main():
    """Write the model file."""
    data = build()
    with open(OUT, "wb") as f:
        f.write(data)
    print(f"wrote {OUT} ({len(data)} bytes)")


if __name__ == "__main__":
    main()
