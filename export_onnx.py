"""Step 3: export the merged Ember-2 checkpoint to ONNX and quantize it.

Ember-2's custom recurrent layer topology (hidden state cycled through 4
recurrent layers) doesn't map cleanly onto the standard incremental
past_key_values ONNX export used for plain transformer stacks — tracing a
KV-cache through a custom recurrent loop is fragile and architecture-specific.

Instead this exports a *stateless* forward pass: input_ids -> logits for the
whole sequence so far, with dynamic batch/sequence axes. The browser side
(worker.js) re-runs the full prompt-so-far through the model on every
generated token instead of appending to a KV-cache. That's more FLOPs per
token, but Ember-2 is ~2.96M params, so full re-forward on a few hundred
tokens is still fast, and it sidesteps needing to hand-trace the recurrent
loop's state. If you profile this in-browser and it's too slow, that's the
place to invest in a proper KV-cache export tailored to the real
modeling_ember2.py forward signature.

    python export_onnx.py [--model-dir ./ember2-personal-merged] [--quant int8]
"""

import argparse
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import config


class LogitsOnlyWrapper(torch.nn.Module):
    """Pins the export to a plain (input_ids, attention_mask) -> logits
    signature so we don't depend on exactly what extra kwargs/output fields
    the custom Ember2ForCausalLM.forward happens to return."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        out = self.model(
            input_ids=input_ids, attention_mask=attention_mask, use_cache=False
        )
        return out.logits if hasattr(out, "logits") else out[0]


def export(model_dir: str, onnx_dir: str, opset: int, seq_len: int) -> str:
    os.makedirs(onnx_dir, exist_ok=True)
    onnx_path = os.path.join(onnx_dir, "model.onnx")

    print(f"Loading merged model from {model_dir}...")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, trust_remote_code=True, dtype=torch.float32
    )
    model.eval()

    wrapper = LogitsOnlyWrapper(model).eval()  # wrapper's own .training flag, separate from model's
    dummy_ids = torch.randint(0, tokenizer.vocab_size, (1, seq_len), dtype=torch.long)
    dummy_mask = torch.ones(1, seq_len, dtype=torch.long)

    # torch's dynamo-based exporter (torch>=2.7-ish) wants dynamic_shapes, not
    # the older dynamic_axes kwarg, and complains if you mix them in.
    batch_dim = torch.export.Dim("batch", min=1, max=64)
    seq_dim = torch.export.Dim("sequence", min=1, max=4096)

    print(f"Exporting to {onnx_path} (opset {opset})...")
    torch.onnx.export(
        wrapper,
        (dummy_ids, dummy_mask),
        onnx_path,
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_shapes=(
            {0: batch_dim, 1: seq_dim},
            {0: batch_dim, 1: seq_dim},
        ),
        opset_version=opset,
        # Keep weights inline in model.onnx (the default splits them into a
        # companion model.onnx.data file, which the browser fetch in
        # worker.js doesn't know to also load). At ~12MB fp32 this model is
        # nowhere near the 2GB external-data threshold external_data exists for.
        external_data=False,
    )

    tokenizer.save_pretrained(onnx_dir)
    _fix_tokenizer_json_for_transformers_js(os.path.join(onnx_dir, "tokenizer.json"))
    print("Export complete.")
    return onnx_path


def _fix_tokenizer_json_for_transformers_js(tokenizer_json_path: str) -> None:
    """Recent `tokenizers` releases serialize BPE merges as pairs
    (`[["Ġ", "t"], ...]`). @xenova/transformers 2.x (used by web/tokenizer.js)
    only understands the older `"Ġ t"` joined-string form and throws
    `x.split is not a function` on load. Rewrite in place, order preserved.
    """
    import json

    with open(tokenizer_json_path, encoding="utf-8") as f:
        data = json.load(f)

    merges = data.get("model", {}).get("merges")
    if merges and isinstance(merges[0], list):
        data["model"]["merges"] = [" ".join(pair) for pair in merges]
        with open(tokenizer_json_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        print("Rewrote tokenizer.json merges to legacy string format for transformers.js.")


def quantize_int8(onnx_path: str) -> str:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    out_path = os.path.join(os.path.dirname(onnx_path), "model_int8.onnx")
    print(f"Quantizing to dynamic INT8 -> {out_path}...")
    quantize_dynamic(onnx_path, out_path, weight_type=QuantType.QUInt8)
    return out_path


def quantize_int4(onnx_path: str) -> str:
    # Weight-only 4-bit matmul quantization (onnxruntime >= 1.17).
    from onnxruntime.quantization.matmul_4bits_quantizer import MatMul4BitsQuantizer

    out_path = os.path.join(os.path.dirname(onnx_path), "model_int4.onnx")
    print(f"Quantizing to weight-only INT4 -> {out_path}...")
    quant = MatMul4BitsQuantizer(onnx_path)
    quant.process()
    quant.model.save_model_to_file(out_path, use_external_data_format=False)
    return out_path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", default=config.MERGED_DIR)
    p.add_argument("--out-dir", default=config.ONNX_DIR)
    p.add_argument("--opset", type=int, default=18)
    p.add_argument(
        "--seq-len",
        type=int,
        default=16,
        help="dummy sequence length used only to trace the graph; the exported "
        "graph has dynamic sequence length regardless",
    )
    p.add_argument(
        "--quant",
        choices=["none", "int8", "int4"],
        default="int8",
        help="quantization to apply on top of the fp32 export. On a model this small "
        "(~2.96M params), dynamic int8 measurably shifts logits and can flip the "
        "top-1 token (verified: same top-5 set, different order) — compare against "
        "--quant none if generated text quality regresses",
    )
    args = p.parse_args()

    fp32_path = export(args.model_dir, args.out_dir, args.opset, args.seq_len)

    if args.quant == "int8":
        quantize_int8(fp32_path)
    elif args.quant == "int4":
        quantize_int4(fp32_path)

    print(f"\nDone. Copy the files under {args.out_dir}/ into {config.WEB_MODEL_DIR}/ "
          "(tokenizer.json + whichever model_*.onnx you chose) for the browser demo.")


if __name__ == "__main__":
    main()
