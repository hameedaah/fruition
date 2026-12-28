// Run against the local test server. Uses a disposable headless Chrome profile.
import {spawn} from "node:child_process";
import {mkdtempSync} from "node:fs";
import {tmpdir} from "node:os";
import {resolve} from "node:path";
import {setTimeout as delay} from "node:timers/promises";
import assert from "node:assert/strict";

const chrome = spawn(process.env.CHROME || "C:/Program Files/Google/Chrome/Application/chrome.exe",
  ["--headless","--disable-gpu","--disable-extensions","--no-first-run","--disable-background-networking","--remote-debugging-port=0",
   "--use-fake-device-for-media-stream","--use-fake-ui-for-media-stream",
   "--user-data-dir="+mkdtempSync(resolve(tmpdir(),"fruition-")), "about:blank"],
  {windowsHide:true});
let socket;
try {
  const port = await new Promise((resolve,reject) => {
    const timeout = setTimeout(()=>reject(Error("Chrome startup timed out")),25000);
    chrome.stderr.on("data", b=>{
      const m = String(b).match(/DevTools listening on ws:\/\/127.0.0.1:(\d+)/);
      if(m) {clearTimeout(timeout); resolve(m[1]);}
    });
  });
  const tabs = await (await fetch("http://127.0.0.1:"+port+"/json/list")).json();
  socket = new WebSocket(tabs.find(x=>x.type==="page").webSocketDebuggerUrl);
  await new Promise(resolve=>socket.onopen=resolve);
  let id=0;
  const call = (method,params={})=>new Promise((resolve,reject)=>{
    const token=++id;
    socket.onclose=()=>reject(Error("Chrome closed during "+method));
    socket.onmessage=e=>{
      const msg=JSON.parse(e.data);
      if(msg.id===token) msg.error ? reject(Error(msg.error.message)) : resolve(msg.result);
    };
    socket.send(JSON.stringify({id:token,method,params}));
  });
  const run = async expression=>(await call("Runtime.evaluate",{expression,returnByValue:true})).result.value;
  async function until(expression) {
    for(let i=0;i<100;i++) {
      if(await run(expression)) return;
      await delay(250);
    }
    throw Error("Timeout "+expression+" "+await run("document.body.innerText"));
  }
  await call("Page.navigate",{url:process.env.TEST_URL || "http://127.0.0.1:8097/"});
  await until("document.readyState==='complete' && !!document.querySelector('#fileInput')");
  const {root}=await call("DOM.getDocument");
  const {nodeId}=await call("DOM.querySelector",{nodeId:root.nodeId,selector:"#fileInput"});
  await call("DOM.setFileInputFiles",{nodeId,files:[resolve("test_images/1010.jpg")]});
  await until("fileStatus.textContent.includes('Ready')");
  await run("submitBtn.click()");
  await until("!resultContainer.hidden && percent.textContent.includes('confidence')");
  await run("window.realFetch = window.fetch");
  for (const [score,level,colour] of [[40,"low","rgb(255, 154, 148)"],[65,"moderate","rgb(255, 207, 112)"],[87.13,"high","rgb(189, 239, 173)"]]) {
    const body = {confidence:score, alternatives:[], ...(score<65 ? {guess:"Grape"} : {name:"Grape",full_details:"Example"})};
    await run(`window.fetch = async () => Response.json(${JSON.stringify(body)});submitBtn.click()`);
    await until(`percent.textContent.includes('${score}%') && !submitBtn.disabled`);
    assert.equal(await run("percent.dataset.level"),level);
    assert.equal(await run("getComputedStyle(percent).color"),colour);
    assert.equal(await run("getComputedStyle(chatForm).display==='none'"),score<65);
    if(score<65) assert.equal(await run("resultText.textContent"),"No reliable match");
  }
  await run("window.fetch=window.realFetch;chatInput.value='How do I store this?';chatForm.requestSubmit()");
  await until("!!document.querySelector('.bot-msg')");
  await call("Emulation.setDeviceMetricsOverride",{width:375,height:780,deviceScaleFactor:1,mobile:true});
  assert.ok(await run("document.documentElement.scrollWidth<=375"));
  for (const source of ["local", "gemini"]) {
    const body = {source, response: "Example reply from " + source};
    await run(`window.fetch = async () => Response.json(${JSON.stringify(body)});chatInput.value='Another question';chatForm.requestSubmit()`);
    await until(`chatMessages.lastElementChild.textContent === '${body.response}'`);
    assert.ok(await run("chatMessages.scrollWidth <= chatMessages.clientWidth"));
  }
  const formatted = {response: "Genus *Vitis*. A **choking hazard**. 2 * 3 <b>plain</b> *"};
  await run(`window.fetch = async () => Response.json(${JSON.stringify(formatted)});chatInput.value='*literal*';chatForm.requestSubmit()`);
  await until("chatMessages.lastElementChild.querySelectorAll('strong').length === 2");
  assert.equal(await run("chatMessages.lastElementChild.textContent"), "Genus Vitis. A choking hazard. 2 * 3 <b>plain</b> *");
  assert.equal(await run("chatMessages.lastElementChild.querySelector('b') === null"), true);
  assert.equal(await run("chatMessages.lastElementChild.previousElementSibling.textContent"), "*literal*");
  assert.ok(await run("[...chatMessages.lastElementChild.querySelectorAll('strong')].every(s => Number(getComputedStyle(s).fontWeight) >= 700)"));
  await run("window.fetch=window.realFetch");
  await run("startCameraBtn.click()");
  await until("cameraStream.videoWidth>0");
  await run("captureBtn.click()");
  await until("fileStatus.textContent.includes('Ready')");
  await run("submitBtn.click()");
  await until("!resultContainer.hidden && !submitBtn.disabled");
  console.log("Upload, chat, mobile width and simulated camera passed.");
} finally {
  socket?.close();
  chrome.kill();
}
