// Service worker: local API proxy + Chrome Commands + editable context menu + Popup trigger.

function setupContextMenus() {
  chrome.contextMenus.removeAll(() => {
    chrome.contextMenus.create({
      id: "vitelex-restore-default",
      title: "ViTelex: Hiệu đính ô đang gõ",
      contexts: ["editable"],
    });
    chrome.contextMenus.create({
      id: "vitelex-restore-formal",
      title: "ViTelex: Chuẩn hóa sang Formal",
      contexts: ["editable"],
    });
  });
}

chrome.runtime.onInstalled.addListener(setupContextMenus);
chrome.runtime.onStartup.addListener(setupContextMenus);

async function triggerTabRestore(tabId, overrideMode, frameId = undefined) {
  if (!tabId) return { ok: false, error: "Không tìm thấy tab đang mở." };
  const opts = typeof frameId === "number" ? { frameId } : undefined;
  const payload = { type: "VITELEX_RUN", overrideMode };

  try {
    const res = opts
      ? await chrome.tabs.sendMessage(tabId, payload, opts)
      : await chrome.tabs.sendMessage(tabId, payload);
    if (res && res.ok) return { ok: true };
  } catch (_) {
    // Fall through to on-the-fly injection when tab was open before install/reload.
  }

  try {
    const target = typeof frameId === "number" ? { tabId, frameIds: [frameId] } : { tabId, allFrames: true };
    await chrome.scripting.executeScript({ target, files: ["content.js"] });
    const res2 = opts
      ? await chrome.tabs.sendMessage(tabId, payload, opts)
      : await chrome.tabs.sendMessage(tabId, payload);
    return res2 && res2.ok ? { ok: true } : { ok: true };
  } catch (err) {
    return {
      ok: false,
      error: "Trang này bị Chrome chặn extension (chrome:// hoặc Web Store). Hãy thử trên web thường và bấm F5.",
    };
  }
}

chrome.commands.onCommand.addListener(async (command) => {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  if (!tab?.id) return;
  if (command === "restore-default") triggerTabRestore(tab.id, null);
  else if (command === "restore-formal") triggerTabRestore(tab.id, "formal");
});

chrome.contextMenus.onClicked.addListener((info, tab) => {
  if (!tab?.id) return;
  if (info.menuItemId === "vitelex-restore-default") triggerTabRestore(tab.id, null, info.frameId);
  else if (info.menuItemId === "vitelex-restore-formal") triggerTabRestore(tab.id, "formal", info.frameId);
});

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (msg?.type === "VITELEX_TRIGGER_ACTIVE") {
    chrome.tabs.query({ active: true, currentWindow: true }).then(async ([tab]) => {
      const out = await triggerTabRestore(tab?.id, msg.overrideMode ?? null);
      sendResponse(out);
    });
    return true;
  }

  if (msg?.type !== "VITELEX_NORMALIZE") return false;
  fetch("http://127.0.0.1:8787/api/normalize", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(msg.payload),
  })
    .then(async (r) => {
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      sendResponse({ ok: true, data: await r.json() });
    })
    .catch((err) => sendResponse({ ok: false, error: String(err) }));
  return true;
});
