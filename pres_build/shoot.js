
const { spawn } = require("child_process");
const fs = require("fs");
const url = process.argv[2], outDir = process.argv[3], plan = JSON.parse(process.argv[4]);
const chrome = spawn("google-chrome", ["--headless=new","--no-sandbox","--disable-gpu","--hide-scrollbars","--remote-debugging-port=9333","--window-size=1440,900","about:blank"], {stdio:"ignore"});
const sleep = ms => new Promise(r => setTimeout(r, ms));
(async () => {
  let ws;
  for (let i = 0; i < 40; i++) { try { const r = await fetch("http://127.0.0.1:9333/json/list"); const l = await r.json(); const p = l.find(t => t.type === "page"); if (p) { ws = p.webSocketDebuggerUrl; break; } } catch (e) {} await sleep(250); }
  const sock = new WebSocket(ws); await new Promise(r => sock.onopen = r);
  let id = 0; const pend = {}; const errs = [];
  sock.onmessage = m => { const d = JSON.parse(m.data); if (d.id && pend[d.id]) { pend[d.id](d); delete pend[d.id]; }
    if (d.method === "Runtime.exceptionThrown") errs.push(d.params.exceptionDetails.exception ? d.params.exceptionDetails.exception.description : d.params.exceptionDetails.text);
    if (d.method === "Runtime.consoleAPICalled" && d.params.type === "error") errs.push(JSON.stringify(d.params.args)); };
  const send = (method, params = {}) => new Promise(r => { const i = ++id; pend[i] = r; sock.send(JSON.stringify({id:i, method, params})); });
  await send("Runtime.enable"); await send("Page.enable");
  await send("Emulation.setDeviceMetricsOverride", {width:1440, height:900, deviceScaleFactor:1, mobile:false});
  await send("Page.navigate", {url}); await sleep(2500);
  for (const p of plan) {
    await send("Runtime.evaluate", {expression: p.js}); await sleep(p.wait || 1800);
    const s = await send("Page.captureScreenshot", {format:"png"});
    fs.writeFileSync(outDir + "/" + p.name + ".png", Buffer.from(s.result.data, "base64"));
  }
  const ok = await send("Runtime.evaluate", {expression: "String(window.__presentacionLista)"});
  console.log("ready:", ok.result.result.value, "errors:", JSON.stringify(errs));
  sock.close(); chrome.kill(); process.exit(0);
})().catch(e => { console.error(e); chrome.kill(); process.exit(1); });
