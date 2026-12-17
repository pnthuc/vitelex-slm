// Service worker proxy: avoids HTTPS mixed-content blocking when calling local 127.0.0.1 server.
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
