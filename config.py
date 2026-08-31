"""Shared paths/constants for the Ember-2 fine-tune -> ONNX -> web pipeline.

Every stage script imports from here so paths stay consistent without
copy-pasted constants drifting apart.
"""

import os

MODEL_ID = "SurjoLabs/Ember-2"

# Step 1: LoRA training
CORPUS_PATH = "corpus.txt"
LORA_OUTPUT_DIR = "./ember2-lora-output"
# Corpus lines get concatenated and packed into contiguous BLOCK_SIZE token
# blocks (see train-lora.py) rather than trained as isolated per-line
# examples — the model needs to see actual sentence-to-sentence flow to
# generate flowing style-continuations instead of one memorized line
# followed by nothing it ever learned. Still <= 512 per AGENTS.md.
BLOCK_SIZE = 256

# Step 2: merged full-weight checkpoint (LoRA folded back into base)
MERGED_DIR = "./ember2-personal-merged"

# Step 3: ONNX export + quantization
ONNX_DIR = "./ember2-onnx"
ONNX_FP32_PATH = os.path.join(ONNX_DIR, "model.onnx")
ONNX_INT8_PATH = os.path.join(ONNX_DIR, "model_int8.onnx")
ONNX_INT4_PATH = os.path.join(ONNX_DIR, "model_int4.onnx")

# Step 4: files the browser worker fetches at runtime
WEB_MODEL_DIR = "./web/model"

# Generation defaults shared between the smoke tests and the JS worker
GEN_TEMPERATURE = 0.7
GEN_TOP_P = 0.9
GEN_REPETITION_PENALTY = 1.15
