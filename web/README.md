# Ember-2 browser demo

No build step — plain ES modules loaded from CDN.

Style completion with a light chat feel: every prompt gets wrapped as
`Q: <prompt>\nA:` (`worker.js`) before hitting the model, and generation
stops at EOS or if it starts fabricating a new `Q:` turn. Nonsensical or
inaccurate output is expected and fine — this isn't meant to be useful,
just Ember-2 answering in style. Train with `python train-lora.py --format
qa` (see AGENTS.md Step 7) so the model actually learned this pattern
instead of it being pure in-context priming; `--format completion` (the
default) still works with the same worker.js wrapping, just less reliably.
A full chat+RAG version was tried first and dropped: it mostly echoed
retrieved corpus lines verbatim; see AGENTS.md Step 5 for the diagnosis.

## 1. Get model files here

Run the pipeline from the repo root, then copy the export into `web/model/`:

```
python train-lora.py --format qa --merge   # Step 1 + 2 (chat-feel training)
python export_onnx.py --quant int8         # Step 3
mkdir -p web/model
cp ember2-onnx/tokenizer.json ember2-onnx/tokenizer_config.json \
   ember2-onnx/model_int8.onnx \
   web/model/
```

`web/model/` needs:
- `model_int8.onnx` (or `model.onnx` / `model_int4.onnx` — update the
  `modelUrl` in `ui.js` to match whichever you copied)
- `tokenizer.json` + `tokenizer_config.json` — both required;
  `tokenizer_config.json` is also how `tokenizer.js` resolves the EOS token
  id (see comment in that file)

## 2. Serve it (not `file://`)

Workers + ES module imports + WebGPU need a real origin:

```
python -m http.server 8000
```

Then open `http://localhost:8000/web/`.

## 3. What to expect

- Console/UI shows which execution provider loaded (`webgpu` or the `wasm`
  fallback) and live tokens/sec once generation starts.
- Target from AGENTS.md is >50 tok/s; at ~2.96M params that should be
  comfortably hit on WebGPU, and is the number to check first if something
  regresses.
- See the comment at the top of `worker.js` / `export_onnx.py` for why this
  re-forwards the whole sequence each step instead of using a KV-cache.
- Output is meant to be loose/nonsensical style pastiche, not accurate or
  even always grammatical — that's the design goal, not a bug.
