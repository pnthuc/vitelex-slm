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
        right: "18px",
        bottom: "18px",
        zIndex: "2147483647",
        padding: "9px 14px",
        borderRadius: "6px",
        fontFamily: "system-ui, -apple-system, sans-serif",
        fontSize: "13px",
        fontWeight: "500",
        boxShadow: "0 4px 16px rgba(15, 23, 42, 0.18)",
        transition: "opacity 160ms ease",
        pointerEvents: "none",
      });
      document.body.appendChild(el);
    }
    el.style.background = isError ? "#991B1B" : "#0F172A";
    el.style.color = "#F8FAFC";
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
      chrome.storage.local.get({ mode: "casual", model: "bamibert_softmasked" }, resolve)
    );
    const mode = overrideMode || prefs.mode;

    try {
      const reply = await new Promise((resolve) =>
        chrome.runtime.sendMessage(
          { type: "VITELEX_NORMALIZE", payload: { text: rawText, mode, model: prefs.model } },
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
          target.el.innerText = data.normalized;
          target.el.dispatchEvent(new InputEvent("input", { bubbles: true }));
        }
        const n = (data.edits || []).length;
        showToast(`ViTelex (${mode}): sửa ${n} từ · ${data.latency_ms.toFixed(1)} ms`);
      } else {
        showToast(`ViTelex (${mode}): câu đã sạch · ${data.latency_ms.toFixed(1)} ms`);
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
