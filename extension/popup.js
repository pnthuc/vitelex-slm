const btnCasual = document.getElementById("btn-casual");
const btnFormal = document.getElementById("btn-formal");
const modelEl = document.getElementById("model");
const stage2El = document.getElementById("stage2");
const dotEl = document.getElementById("status-dot");
const textEl = document.getElementById("status-text");
const btnRunNow = document.getElementById("btn-run-now");
const runMsg = document.getElementById("run-msg");
const linkShortcuts = document.getElementById("link-shortcuts");

btnRunNow.addEventListener("click", () => {
  runMsg.textContent = "";
  chrome.runtime.sendMessage({ type: "VITELEX_TRIGGER_ACTIVE", overrideMode: null }, (res) => {
    if (res && res.ok) {
      window.close();
    } else {
      runMsg.textContent = (res && res.error) || "Hãy F5 trang web và bấm vào ô nhập trước.";
    }
  });
});

linkShortcuts.addEventListener("click", (e) => {
  e.preventDefault();
  chrome.tabs.create({ url: "chrome://extensions/shortcuts" });
});

function setModeUI(mode) {
  btnCasual.setAttribute("aria-pressed", String(mode === "casual"));
  btnFormal.setAttribute("aria-pressed", String(mode === "formal"));
}

function saveMode(mode) {
  setModeUI(mode);
  chrome.storage.local.set({ mode });
}

btnCasual.addEventListener("click", () => saveMode("casual"));
btnFormal.addEventListener("click", () => saveMode("formal"));
modelEl.addEventListener("change", () => chrome.storage.local.set({ model: modelEl.value }));
stage2El.addEventListener("change", () => chrome.storage.local.set({ stage2_model: stage2El.value }));

chrome.storage.local.get(
  { mode: "casual", model: "bamibert_softmasked", stage2_model: "off" },
  (prefs) => {
    setModeUI(prefs.mode);
    modelEl.value = prefs.model;

    fetch("http://127.0.0.1:8787/api/health")
      .then((r) => r.json())
      .then((d) => {
        const s1List = d.models || [];
        const s2List = d.stage2_models || [];

        if (s1List.length > 0) {
          modelEl.innerHTML = "";
          s1List.forEach((m) => {
            const opt = document.createElement("option");
            opt.value = m.id;
            opt.textContent = m.label;
            modelEl.appendChild(opt);
          });
          modelEl.value = s1List.some((m) => m.id === prefs.model) ? prefs.model : s1List[0].id;
        }

        stage2El.innerHTML = "";
        const offOpt = document.createElement("option");
        offOpt.value = "off";
        offOpt.textContent = "Tắt (chỉ Tầng 1 · ~15 ms)";
        stage2El.appendChild(offOpt);
        s2List.forEach((m) => {
          const opt = document.createElement("option");
          opt.value = m.id;
          opt.textContent = m.label.replace(/^Slow Path:\s*/i, "");
          stage2El.appendChild(opt);
        });
        stage2El.value = s2List.some((m) => m.id === prefs.stage2_model) ? prefs.stage2_model : "off";

        dotEl.className = "dot ok";
        textEl.textContent = `Đã kết nối · ${s1List.length} Tầng 1 · ${s2List.length} Tầng 2`;
      })
      .catch(() => {
        dotEl.className = "dot err";
        textEl.textContent = "Chưa bật server: python demo/server.py";
      });
  }
);
