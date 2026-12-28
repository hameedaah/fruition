const el = id => document.getElementById(id);
const input = el("fileInput");
const video = el("cameraStream");
const statusLine = el("fileStatus");
let fruit, photo, preview, generation = 0;

function stopCamera() {
  video.srcObject?.getTracks().forEach(track => track.stop());
  video.srcObject = null;
  video.hidden = true;
  el("captureBtn").hidden = true;
  el("startCameraBtn").hidden = false;
}
window.addEventListener("pagehide", stopCamera);

function reset() {
  generation++;
  fruit = photo = null;
  el("imagePreview").hidden = true;
  el("resultContainer").hidden = true;
  el("chatMessages").replaceChildren();
  el("chatInput").value = "";
  if (preview) URL.revokeObjectURL(preview);
}

async function selectPhoto(file) {
  stopCamera();
  reset();
  if (!file) return;
  const current = generation;
  try {
    statusLine.textContent = "Preparing photo…";
    const bitmap = await createImageBitmap(file);
    if (current !== generation) { bitmap.close(); return; }
    const scale = Math.min(1, 1600 / Math.max(bitmap.width, bitmap.height));
    photo = file;
    if (scale < 1 || file.size > 4000000 || !["image/png","image/jpeg","image/webp"].includes(file.type)) {
      const canvas = document.createElement("canvas");
      canvas.width = Math.max(1, Math.round(bitmap.width * scale));
      canvas.height = Math.max(1, Math.round(bitmap.height * scale));
      canvas.getContext("2d").drawImage(bitmap, 0, 0, canvas.width, canvas.height);
      const compressed = await new Promise(resolve => canvas.toBlob(resolve, "image/jpeg", 0.88));
      if (current !== generation) { bitmap.close(); return; }
      photo = compressed;
    }
    bitmap.close();
    if (!photo || photo.size > 4000000) throw Error();
    preview = URL.createObjectURL(photo);
    el("imagePreview").src = preview;
    el("imagePreview").hidden = false;
    statusLine.textContent = "Ready to identify";
  } catch {
    photo = null;
    statusLine.textContent = "Try a smaller JPEG, PNG or WebP photo.";
  }
}
input.onchange = () => selectPhoto(input.files[0]);
el("startCameraBtn").onclick = async () => {
  reset();
  input.value = "";
  const current = generation;
  try {
    const stream = await navigator.mediaDevices.getUserMedia({video: {facingMode: {ideal:"environment"}}});
    if (current !== generation) { stream.getTracks().forEach(t => t.stop()); return; }
    video.srcObject = stream;
    video.hidden = el("captureBtn").hidden = false;
    el("startCameraBtn").hidden = true;
    statusLine.textContent = "Centre one fruit in the frame.";
  } catch {
    statusLine.textContent = "Camera unavailable. Choose an image instead.";
  }
};
el("captureBtn").onclick = () => {
  if (!video.videoWidth) return;
  const canvas = document.createElement("canvas");
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext("2d").drawImage(video, 0, 0);
  stopCamera();
  const current = generation;
  canvas.toBlob(blob => { if (current === generation) selectPhoto(blob); }, "image/jpeg", 0.92);
};

async function post(path, options) {
  const res = await fetch(path, {method: "POST", ...options, signal: AbortSignal.timeout(45000)});
  const data = await res.json();
  if (!res.ok) throw Error(typeof data.detail === "string" ? data.detail : "Please try again.");
  return data;
}

el("uploadForm").onsubmit = async event => {
  event.preventDefault();
  if (!photo) { statusLine.textContent = "Choose or capture an image first."; return; }
  const current = ++generation;
  const form = new FormData();
  form.append("file", photo, "photo");
  el("submitBtn").disabled = true;
  statusLine.textContent = "Identifying…";
  try {
    const data = await post("/predict", {body: form});
    if (generation !== current) return;
    fruit = data.name || null;
    el("chatMessages").replaceChildren();
    el("chatForm").hidden = !fruit;
    el("resultText").textContent = fruit ? fruit.replaceAll("_", " ") : "No reliable match";
    const level = !fruit ? "low" : data.confidence < 85 ? "moderate" : "high";
    const label = {low: "Low", moderate: "Moderate", high: "High"}[level];
    el("percent").dataset.level = level;
    el("percent").textContent = label + " confidence ? " + data.confidence + "%";
    el("alternatives").hidden = !fruit;
    el("alternatives").textContent = fruit ? "Other matches ? " + data.alternatives.slice(1)
      .map(x => x.name.replaceAll("_"," ") + " " + x.confidence + "%").join(" ? ") : "";
    el("full_details").textContent = data.full_details ||
      "This may be a non-fruit or an unfamiliar variety. Try a close-up of one fruit in good light.";
    el("resultContainer").hidden = false;
    statusLine.textContent = "";
    el("resultContainer").scrollIntoView({block:"nearest"});
  } catch (error) {
    if (generation === current) statusLine.textContent = error.message || "Could not identify this photo.";
  } finally {
    el("submitBtn").disabled = false;
  }
};

function message(text, cls) {
  const p = document.createElement("p");
  p.className = cls;
  if (cls === "bot-msg") {
    // Format paired asterisks without interpreting model output as HTML.
    const emphasis = /(?<!\*)(\*{1,2})(?!\s)([^*\r\n]+?)(?<!\s)\1(?!\*)/g;
    let start = 0;
    for (const match of text.matchAll(emphasis)) {
      const bold = document.createElement("strong");
      bold.textContent = match[2];
      p.append(text.slice(start, match.index), bold);
      start = match.index + match[0].length;
    }
    p.append(text.slice(start));
  } else {
    p.textContent = text;
  }
  const log = el("chatMessages");
  log.append(p);
  // Keep the start of longer answers in view.
  const offset = p.getBoundingClientRect().top - log.getBoundingClientRect().top;
  log.scrollTop += offset - 8;
}
el("chatForm").onsubmit = async event => {
  event.preventDefault();
  const question = el("chatInput").value.trim();
  if (!question || !fruit) return;
  const current = generation;
  message(question, "user-msg");
  el("chatInput").value = "";
  try {
    const data = await post("/chat", {headers: {"Content-Type":"application/json"},
      body: JSON.stringify({message: question, fruit})});
    if (generation === current) message(data.response, "bot-msg");
  } catch {
    if (generation === current) message("Unable to answer. Please try again.", "bot-msg");
  }
};
