// ViTelex-SLM Chrome Extension Content Script (v2.0.2)
(() => {
  const MARK = "__VITELEX_V202__";
  if (window[MARK]) return;
  window[MARK] = true;

  let lastEditableEl = null;

  function isEditableEl(el) {
    if (!el || el === document.body || el === document.documentElement) return null;
    if (el.tagName === "TEXTAREA" && !el.readOnly && !el.disabled) return { el, kind: "input" };
    if (
      el.tagName === "INPUT" &&
      !el.readOnly &&
      !el.disabled &&
      ["text", "search", "email", "url", ""].includes((el.type || "").toLowerCase())
    ) {
      return { el, kind: "input" };
    }
    if (el.isContentEditable) return { el, kind: "ce" };
    const ceAncestor = el.closest ? el.closest('[contenteditable="true"], [contenteditable=""], [role="textbox"]') : null;
    if (ceAncestor && ceAncestor.isContentEditable) return { el: ceAncestor, kind: "ce" };
    return null;
  }

  function rememberEditable(ev) {
    const path = ev.composedPath ? ev.composedPath() : [ev.target];
    for (const node of path) {
      if (node && node.nodeType === 1) {
        const hit = isEditableEl(node);
        if (hit) {
          lastEditableEl = hit.el;
          return;
        }
      }
    }
  }

  document.addEventListener("focusin", rememberEditable, true);
  document.addEventListener("mousedown", rememberEditable, true);

  function getActiveEditable() {
    let el = document.activeElement;
    while (el && el.shadowRoot && el.shadowRoot.activeElement) {
      el = el.shadowRoot.activeElement;
    }
    const active = isEditableEl(el);
    if (active) {
      lastEditableEl = active.el;
      return active;
    }
    if (lastEditableEl && document.contains(lastEditableEl)) {
      return isEditableEl(lastEditableEl);
    }
    return null;
  }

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
    el._timer = setTimeout(() => { el.style.opacity = "0"; }, 2600);
  }

  function setNativeInputValue(el, value) {
    const proto = el.tagName === "TEXTAREA" ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
    const setter = Object.getOwnPropertyDescriptor(proto, "value")?.set;
    if (setter) setter.call(el, value);
    else el.value = value;
    el.dispatchEvent(new Event("input", { bubbles: true }));
    el.dispatchEvent(new Event("change", { bubbles: true }));
  }

  let busy = false;

  async function restoreActiveField(overrideMode = null, silentIfUnfocused = false) {
    const target = getActiveEditable();
    if (!target) {
      if (!silentIfUnfocused && window === window.top) {
        showToast("ViTelex: hãy bấm con trỏ vào ô nhập văn bản trước.", true);
      }
      return false;
    }
    if (busy) return true;

    const rawText = target.kind === "input" ? target.el.value : (target.el.innerText || "");
    if (!rawText.trim()) {
      showToast("ViTelex: ô nhập đang trống.", true);
      return true;
    }

    busy = true;
    const prefs = await new Promise((resolve) =>
      chrome.storage.local.get(
        { mode: "casual", model: "bamibert_softmasked", stage2_model: "off" },
        resolve
      )
    );
    const mode = overrideMode || prefs.mode;
    if (prefs.stage2_model && prefs.stage2_model !== "off") {
      showToast("ViTelex: đang hiệu đính 2 tầng...");
    }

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
        target.el.focus();
        if (target.kind === "input") {
          target.el.select();
          const inserted = document.execCommand("insertText", false, data.normalized);
          if (!inserted || target.el.value !== data.normalized) {
            setNativeInputValue(target.el, data.normalized);
          }
        } else {
          const sel = window.getSelection();
          const range = document.createRange();
          range.selectNodeContents(target.el);
          sel.removeAllRanges();
          sel.addRange(range);
          const inserted = document.execCommand("insertText", false, data.normalized);
          if (!inserted) {
            target.el.innerText = data.normalized;
            target.el.dispatchEvent(new InputEvent("input", { bubbles: true, data: data.normalized }));
          }
        }
        const pathTag = data.used_slow_path ? "Tầng 2" : `${(data.edits || []).length} từ`;
        showToast(`ViTelex (${mode}): sửa ${pathTag} · ${data.latency_ms.toFixed(1)} ms`);
      } else {
        showToast(`ViTelex (${mode}): câu đã chuẩn · ${data.latency_ms.toFixed(1)} ms`);
      }
    } catch (_) {
      showToast("ViTelex: chưa chạy server local (python demo/server.py).", true);
    } finally {
      busy = false;
    }
    return true;
  }

  chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
    if (msg?.type === "VITELEX_RUN") {
      sendResponse({ ok: true });
      restoreActiveField(msg.overrideMode ?? null, window !== window.top);
      return false;
    }
    return false;
  });

  // Capture-phase hotkeys directly inside the page (works even if Chrome didn't bind commands on reload)
  window.addEventListener(
    "keydown",
    (e) => {
      if (e.altKey && !e.ctrlKey && !e.metaKey && !e.shiftKey && e.code === "KeyQ") {
        e.preventDefault();
        e.stopPropagation();
        restoreActiveField(null);
      } else if (e.altKey && e.shiftKey && !e.ctrlKey && !e.metaKey && (e.code === "KeyQ" || e.code === "KeyF")) {
        e.preventDefault();
        e.stopPropagation();
        restoreActiveField("formal");
      } else if (e.altKey && e.shiftKey && !e.ctrlKey && !e.metaKey && e.code === "KeyV") {
        e.preventDefault();
        e.stopPropagation();
        restoreActiveField(null);
      }
    },
    true
  );
})();
