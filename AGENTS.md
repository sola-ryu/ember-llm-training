# AGENTS.md — Ember-2 JS/WASM & Fine-Tuning Pipeline

## Project Overview
Build a lightweight, fun, ultra-tiny in-browser chatbot using **SurjoLabs/Ember-2** (~2.96M parameters).
- **Core Base:** `SurjoLabs/Ember-2` (XSA Attention + Recurrent Layer Weights, 4k vocab).
- **Goal:** Fine-tune via LoRA/QLoRA on a personal writing corpus, export to browser-executable WASM/WebGPU, and wrap in a minimal JS interface.

---

## 1. Architectural Blueprint & Constraints

### Key Model Characteristics
- **Parameters:** ~2.96 Million (Physical: 10 layers; Effective: 14 layers via 4 recurrent passes).
- **Tokenizer:** Custom 4,096-vocab size (English-centric).
- **Memory Footprint:** 
  - FP16 baseline: ~6 MB
  - INT8 / INT4 quantized: ~1.5 MB – 3.5 MB
- **Custom Code Flag:** Requires `trust_remote_code=True` in Hugging Face ecosystem due to custom recurrent layer topology and XSA attention.

---

## 2. LoRA Fine-Tuning Specification

### Corpus & Formatting
- **Format:** Plain causal-LM completion, packed into contiguous token blocks — NOT
  chat/QA. A chat+RAG version (`chat_data.py`: synthetic system=context/user=question/
  assistant=answer triples, answered via client-side corpus retrieval) was built and
  worked as designed, but that was the wrong design for the actual goal: the goal here
  is fun, loose, in-voice style rambling, not accurate Q&A, and the chat version mostly
  just echoed retrieved corpus lines verbatim. `chat_data.py` is kept for reference if
  QA/retrieval is ever wanted again, but the default pipeline (`train-lora.py`) doesn't
  use it.
- **Why block-packing, not isolated lines:** an earlier per-line version (each corpus
  line = one isolated training example) produced "one verbatim memorized line, then
  gibberish" at inference — the model had never seen what naturally follows a sentence
  in the corpus, since every training example *was* just one disconnected sentence.
  `train-lora.py` now concatenates corpus.txt (EOS-separated) into one token stream and
  splits it into `BLOCK_SIZE`-token blocks (classic run_clm.py-style "group_texts"), so
  every training example spans several consecutive original lines and the model has to
  learn real sentence-to-sentence transitions in the writer's voice.
- **Sequence Length:** `BLOCK_SIZE=256` (config.py); still <= 512 per the guidance below.

### Recommended Hyperparameters
- **Rank ($r$):** 8 or 16 (Small $r$ prevents catastrophic forgetting on a 2.96M model).
- **Alpha ($\alpha$):** 16 or 32.
- **Target Modules:** Query, Key, Value, and Output projection layers (e.g., `q_proj`, `k_proj`, `v_proj`, `o_proj`).
- **Learning Rate:** `5e-4` to `1e-3` (Micro-models tolerate higher learning rates without diverging).
- **Optimizer:** AdamW or Muon (`lr=1e-3`, `weight_decay=0.01`).

---

## 3. Export & In-Browser Inference Strategy

### Export Pipeline Options

#### Option A: ONNX + Transformers.js / WebGPU (Recommended for Web UI)
1. **Unroll Recurrent Loop:** Export Ember-2 using PyTorch's `torch.onnx.export` with sample inputs (`seq_len=1` for auto-regressive decoding state or static prompt inputs).
2. **Quantization:** Run `onnxruntime-tools` to quantize the `.onnx` model to `UINT8` or `INT4`.
3. **Runtime:** Load into the browser using `@xenova/transformers` or standard `onnxruntime-web` with the `webgpu` execution provider.

#### Option B: GGUF + llama.cpp WASM
1. Convert the merged Ember-2 PyTorch weights into GGUF format using a custom script mapping Ember-2's layer structure to LLaMA layout.
2. Build `llama.cpp` to WebAssembly (`llama.wasm`).
3. Load the `.gguf` directly in the JS main thread or Web Worker.

---

## 4. Chatbot JS Frontend Architecture

### Core Modules
1. **`worker.js` (Web Worker Thread):**
   - Handles WASM / WebGPU initialization.
   - Runs auto-regressive token sampling (`temperature=0.7`, `top_p=0.9`,
     `repetition_penalty=1.15`) directly on the raw prompt — full-sequence re-forward per
     step, not a KV-cache (see Section 3 export notes). No retrieval, no chat template.
2. **`tokenizer.js`:**
   - Decodes/encodes tokens using Ember-2's 4,096 byte-pair/wordpiece vocabulary.
3. **`ui.js`:**
   - Minimal completion UI: type a seed prompt, stream the free-form continuation.

---

## 5. Development Roadmap for Agents

- [x] **Step 1:** Run `train-lora.py` to adapt `SurjoLabs/Ember-2` on personal text corpus.
- [x] **Step 2:** Merge LoRA adapters into base weights (`merge_lora.py`, or `train-lora.py --merge`).
- [x] **Step 3:** Convert merged PyTorch model to ONNX (`export_onnx.py`). Ember-2's custom
      recurrent-layer topology doesn't have an established KV-cache ONNX export path, so this
      exports a stateless full-sequence forward instead (see comment at top of the script) —
      revisit with a proper incremental export if in-browser throughput needs it.
- [x] **Step 4:** Browser worker demo under `web/` (`worker.js` + `tokenizer.js` + `ui.js`),
      streaming tokens with the temperature/top_p/repetition_penalty settings below and reporting
      live tokens/sec against the >50 tok/s target. See `web/README.md` to run it.
- [x] **Step 5 (tried, reverted):** Chat + RAG. Retrained on chat-format synthetic Q&A
      (`chat_data.py`) with masked SFT, answered via client-side BM25 retrieval over
      `corpus.txt`. Worked as designed (retrieval found the right chunks, model answered from
      given context) but produced verbatim corpus lines followed by gibberish once the model
      ran past its ~40-token trained answer length — not what was wanted for a fun/loose style
      demo. `chat_data.py` is kept for reference; the shipped pipeline doesn't use it.
      (Also surfaced and fixed for good, independent of the revert: a single late-training NaN
      gradient poisoned every LoRA tensor via HF Trainer's global grad-clip norm; `merge_lora.py`
      now refuses to merge a NaN-poisoned adapter and points at an earlier checkpoint instead.)
- [x] **Step 6:** Plain completion, block-packed. `train-lora.py` now packs corpus.txt into
      contiguous `BLOCK_SIZE`-token blocks (see Section 2) instead of isolated per-line or
      per-chat-turn examples, specifically to fix the verbatim-then-gibberish failure mode above
      by giving the model real sentence-to-sentence transitions to learn from. `web/` generates
      free-form style continuations from a raw prompt — no retrieval, no chat template. Goal is
      fun/loose in-voice rambling, not accuracy.
- [x] **Step 7:** Lightweight "chat" feel, same architecture. A manual `Q: <prompt>\nA:`
      priming trick already worked informally; `train-lora.py --format qa` bakes it into the
      *same* block-packing training (still plain text, still no ChatML/system-role/RAG) so it's
      reliable instead of accidental — each corpus line becomes `Q: <synthetic question>\nA:
      <line>` with an EOS after each pair (`chat_data.format_qa_pair`, reusing the topic/
      question heuristic from the earlier chat+RAG attempt, minus all its system-message/
      context-duplication baggage). `web/worker.js` wraps every prompt the same way and adds a
      `\nQ:` stop-string check as a safety net for when the model doesn't cleanly emit EOS
      (verified: it doesn't always, at 15 epochs / 360 steps — the stop-string catches it when
      that happens). No ONNX/export changes needed, same graph — only the training data and a
      few lines of `worker.js` changed.
