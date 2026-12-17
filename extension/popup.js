const modeEl = document.getElementById("mode");
const modelEl = document.getElementById("model");
const dotEl = document.getElementById("status-dot");
const textEl = document.getElementById("status-text");

chrome.storage.local.get({ mode: "casual", model: "bamibert_softmasked" }, (prefs) => {
  modeEl.value = prefs.mode;
  modelEl.value = prefs.model;
});

modeEl.addEventListener("change", () => chrome.storage.local.set({ mode: modeEl.value }));
modelEl.addEventListener("change", () => chrome.storage.local.set({ model: modelEl.value }));

fetch("http://127.0.0.1:8765/api/health")
  .then((r) => r.json())
  .then((d) => {
    dotEl.className = "dot ok";
    textEl.textContent = `Đã kết nối · ${(d.models || []).length} model ONNX INT8 sẵn sàng`;
  })
  .catch(() => {
    dotEl.className = "dot err";
    textEl.textContent = "Chưa chạy server: python demo/server.py";
  });
