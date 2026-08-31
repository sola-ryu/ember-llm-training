// Step 4: ui.js — minimal completion UI, streams tokens from worker.js.

const promptEl = document.getElementById("prompt");
const outputEl = document.getElementById("output");
const statsEl = document.getElementById("stats");
const sendBtn = document.getElementById("send");

const worker = new Worker("./worker.js", { type: "module" });
let ready = false;

sendBtn.disabled = true;
sendBtn.textContent = "Loading model...";

worker.onmessage = (event) => {
  const { type, text, tokensPerSecond, backend } = event.data;

  switch (type) {
    case "backend":
      statsEl.textContent = `backend: ${backend}`;
      break;
    case "ready":
      ready = true;
      sendBtn.disabled = false;
      sendBtn.textContent = "Generate";
      break;
    case "token":
      outputEl.textContent = text;
      statsEl.textContent = `${tokensPerSecond.toFixed(1)} tok/s`;
      break;
    case "done":
      outputEl.textContent = text;
      sendBtn.disabled = false;
      sendBtn.textContent = "Generate";
      break;
    case "error":
      outputEl.textContent = `Error: ${text}`;
      sendBtn.disabled = false;
      sendBtn.textContent = "Generate";
      break;
  }
};

function send() {
  if (!ready) return;
  const prompt = promptEl.value.trim();
  if (!prompt) return;

  outputEl.textContent = "";
  statsEl.textContent = "";
  sendBtn.disabled = true;
  sendBtn.textContent = "Generating...";

  worker.postMessage({
    type: "generate",
    payload: {
      prompt,
      options: {
        maxNewTokens: 120,
        temperature: 0.7,
        topP: 0.9,
        repetitionPenalty: 1.15,
      },
    },
  });
}

sendBtn.addEventListener("click", send);
promptEl.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    send();
  }
});

worker.postMessage({ type: "init", payload: { modelUrl: "./model/model_int8.onnx" } });
