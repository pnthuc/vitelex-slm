// Service worker: local API proxy + native Chrome hotkeys (Alt+Q / Alt+Shift+Q) + editable context menu.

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

async function triggerTabRestore(tabId, overrideMode) {
  if (!tabId) return;
  try {
    await chrome.tabs.sendMessage(tabId, { type: "VITELEX_RUN", overrideMode });
  } catch (_) {
    // Tab was open before extension install/reload — inject on the fly so no F5 is required.
    try {
      await chrome.scripting.executeScript({
        target: { tabId, allFrames: true },
        files: ["content.js"],
      });
      await chrome.tabs.sendMessage(tabId, { type: "VITELEX_RUN", overrideMode });
    } catch (_) {
      // Restricted browser pages (chrome://, Chrome Web Store) cannot be scripted.
    }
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
  if (info.menuItemId === "vitelex-restore-default") triggerTabRestore(tab.id, null);
  else if (info.menuItemId === "vitelex-restore-formal") triggerTabRestore(tab.id, "formal");
});

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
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
