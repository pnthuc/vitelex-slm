// ViTelex-SLM Chrome Extension Content Script
// Hotkeys: Alt+Shift+V (restore with selected mode), Alt+Shift+F (formal mode)
(() => {
  function showToast(msg, isError = false) {
    let el = document.getElementById("vitelex-toast");
    if (!el) {
      el = document.createElement("div");
      el.id = "vitelex-toast";
      Object.assign(el.style, {
        position: "fixed",
        right: "20px",
        bottom: "20px",
        zIndex: "2147483647",
        padding: "9px 14px",
        borderRadius: "4px",
        border: "1px solid #141413",
        fontFamily: '"Be Vietnam Pro", "Segoe UI", system-ui, sans-serif',
        fontSize: "13px",
        fontWeight: "500",
        boxShadow: "0 4px 14px rgba(20, 20, 19, 0.14)",
        transition: "opacity 160ms ease",
        pointerEvents: "none",
      });
      document.body.appendChild(el);
    }
    el.style.background = isError ? "#FDECEB" : "#FAF8F4";
    el.style.color = isError ? "#991B1B" : "#141413";
    el.style.borderColor = isError ? "#991B1B" : "#141413";
    el.textContent = msg;
    el.style.opacity = "1";
    clearTimeout(el._timer);
    el._timer = setTimeout(() => { el.style.opacity = "0"; }, 2400);
  }

  function getActiveEditable() {
    const el = document.activeElement;
    if (!el) return null;
    if (el.tagName === "TEXTAREA") return { el, kind: "input" };
    if (el.tagName === "INPUT" && ["text", "search", "email", "url", ""].includes((el.type || "").toLowerCase())) {
      return { el, kind: "input" };
    }
    if (el.isContentEditable) return { el, kind: "ce" };
    return null;
  }

  async function restoreActiveField(overrideMode = null) {
    const target = getActiveEditable();
    if (!target) {
      showToast("ViTelex: hãy đặt con trỏ vào ô nhập văn bản trước.", true);
      return;
    }

    const rawText = target.kind === "input" ? target.el.value : (target.el.innerText || "");
    if (!rawText.trim()) return;

    const prefs = await new Promise((resolve) =>
      chrome.storage.local.get(
        { mode: "casual", model: "bamibert_softmasked", stage2_model: "off" },
        resolve
      )
    );
    const mode = overrideMode || prefs.mode;

    try {
      const reply = await new Promise((resolve) =>
        chrome.runtime.sendMessage(
          {
            type: "VITELEX_NORMALIZE",
            payload: { text: rawText, mode, model: prefs.model, stage2_model: prefs.stage2_model },
          },
          resolve
        )
      );
      if (!reply || !reply.ok) throw new Error(reply?.error || "Server unreachable");
      const data = reply.data;

      if (data.normalized && data.normalized !== rawText) {
        if (target.kind === "input") {
          target.el.focus();
          target.el.select();
          if (!document.execCommand("insertText", false, data.normalized)) {
            target.el.value = data.normalized;
            target.el.dispatchEvent(new Event("input", { bubbles: true }));
          }
        } else {
          target.el.focus();
          document.execCommand("selectAll", false, null);
          if (!document.execCommand("insertText", false, data.normalized)) {
            target.el.innerText = data.normalized;
            target.el.dispatchEvent(new InputEvent("input", { bubbles: true }));
          }
        }
        const pathTag = data.used_slow_path ? `Tầng 2` : `${(data.edits || []).length} từ`;
        showToast(`ViTelex (${mode}): ${pathTag} · ${data.latency_ms.toFixed(1)} ms`);
      } else {
        showToast(`ViTelex (${mode}): câu đã chuẩn · ${data.latency_ms.toFixed(1)} ms`);
      }
    } catch (err) {
      showToast("ViTelex: chưa chạy server local (python demo/server.py).", true);
    }
  }

  window.addEventListener("keydown", (e) => {
    if (e.altKey && e.shiftKey && e.code === "KeyV") {
      e.preventDefault();
      restoreActiveField(null);
    } else if (e.altKey && e.shiftKey && e.code === "KeyF") {
      e.preventDefault();
      restoreActiveField("formal");
    }
  });
})();
