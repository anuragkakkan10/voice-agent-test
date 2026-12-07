"use strict";

// --- config ---
const MIC_SAMPLE_RATE = 16000; // must match server INPUT_SAMPLE_RATE_HZ
const CAPTURE_BUFFER_SIZE = 4096;

// --- dom ---
const micButton = document.getElementById("micButton");
const statusEl = document.getElementById("status");
const transcriptEl = document.getElementById("transcript");
const sttSelect = document.getElementById("sttSelect");
const ttsSelect = document.getElementById("ttsSelect");
const sttParamsEl = document.getElementById("sttParams");
const ttsParamsEl = document.getElementById("ttsParams");
const pipelinePickerEl = document.getElementById("pipelinePicker");
const pipelineSelect = document.getElementById("pipelineSelect");
const providerPickerEl = document.getElementById("providerPicker");

// --- state ---
let ws = null;
let audioCtx = null;
let micStream = null;
let sourceNode = null;
let processorNode = null;
let callActive = false;

let nextPlayTime = 0;
let scheduledSources = [];
let currentAgentBubble = null;
let currentFillerBubble = null;

function setStatus(text) {
  statusEl.textContent = text;
}

function addOption(select, value, label) {
  const opt = document.createElement("option");
  opt.value = value;
  opt.textContent = label;
  select.appendChild(opt);
}

function addBubble(kind, text) {
  const el = document.createElement("div");
  el.className = `bubble ${kind}`;
  el.textContent = text;
  transcriptEl.appendChild(el);
  transcriptEl.scrollTop = transcriptEl.scrollHeight;
  return el;
}

// --- mic capture: downsample to 16kHz mono PCM16, stream as binary frames ---

function downsampleTo16k(float32In, inRate) {
  if (inRate === MIC_SAMPLE_RATE) return float32In;
  const ratio = inRate / MIC_SAMPLE_RATE;
  const outLength = Math.round(float32In.length / ratio);
  const out = new Float32Array(outLength);
  for (let i = 0; i < outLength; i++) {
    const srcPos = i * ratio;
    const i0 = Math.floor(srcPos);
    const i1 = Math.min(i0 + 1, float32In.length - 1);
    const frac = srcPos - i0;
    out[i] = float32In[i0] * (1 - frac) + float32In[i1] * frac;
  }
  return out;
}

function floatTo16BitPCM(float32) {
  const out = new Int16Array(float32.length);
  for (let i = 0; i < float32.length; i++) {
    const s = Math.max(-1, Math.min(1, float32[i]));
    out[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
  }
  return out;
}

async function startCapture() {
  micStream = await navigator.mediaDevices.getUserMedia({
    audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
  });
  sourceNode = audioCtx.createMediaStreamSource(micStream);
  processorNode = audioCtx.createScriptProcessor(CAPTURE_BUFFER_SIZE, 1, 1);
  processorNode.onaudioprocess = (event) => {
    if (!callActive || !ws || ws.readyState !== WebSocket.OPEN) return;
    const input = event.inputBuffer.getChannelData(0);
    const down = downsampleTo16k(input, audioCtx.sampleRate);
    const pcm16 = floatTo16BitPCM(down);
    ws.send(pcm16.buffer);
  };
  sourceNode.connect(processorNode);
  // ScriptProcessorNode must be connected to a destination to fire in some browsers;
  // route through a zero-gain node so we never actually hear raw mic input.
  const silentGain = audioCtx.createGain();
  silentGain.gain.value = 0;
  processorNode.connect(silentGain);
  silentGain.connect(audioCtx.destination);
}

function stopCapture() {
  if (processorNode) { processorNode.disconnect(); processorNode = null; }
  if (sourceNode) { sourceNode.disconnect(); sourceNode = null; }
  if (micStream) { micStream.getTracks().forEach((t) => t.stop()); micStream = null; }
}

// --- playback: gapless scheduling, instantly stoppable on interrupt ---

function schedulePlayback(int16Buffer, sampleRate) {
  const int16 = new Int16Array(int16Buffer);
  const float32 = new Float32Array(int16.length);
  for (let i = 0; i < int16.length; i++) float32[i] = int16[i] / 0x8000;

  const audioBuffer = audioCtx.createBuffer(1, float32.length, sampleRate);
  audioBuffer.copyToChannel(float32, 0);

  const source = audioCtx.createBufferSource();
  source.buffer = audioBuffer;
  source.connect(audioCtx.destination);

  const startAt = Math.max(nextPlayTime, audioCtx.currentTime);
  source.start(startAt);
  nextPlayTime = startAt + audioBuffer.duration;

  scheduledSources.push(source);
  source.onended = () => {
    scheduledSources = scheduledSources.filter((s) => s !== source);
  };
}

function stopAllPlayback() {
  for (const source of scheduledSources) {
    try { source.onended = null; source.stop(); } catch (_) { /* already stopped */ }
  }
  scheduledSources = [];
  nextPlayTime = audioCtx.currentTime;
}

// --- pipeline selection (custom STT/LLM/TTS vs. the Gemini Live API) ---
// The "live" pipeline drives its own audio in/out natively and never looks
// at the STT/TTS provider selection at all (see server/app/live_session.py)
// - the provider dropdowns are hidden while it's selected so the UI never
// implies they do anything.

const PIPELINE_LABELS = { custom: "Custom (STT + LLM + TTS)", live: "Gemini Live API" };

function currentPipeline() {
  // ?pipeline= in this page's own URL always wins, same override
  // loadProviderOptions/connect already honored before this selector
  // existed - lets a shared/bookmarked link force a specific pipeline
  // regardless of what's saved locally.
  return new URLSearchParams(location.search).get("pipeline") || pipelineSelect.value || "custom";
}

function updateProviderPickerVisibility() {
  providerPickerEl.hidden = currentPipeline() === "live";
}

// --- provider selection (STT/TTS dropdowns, applied to the next call) ---

let providerData = null; // full /providers response: { pipeline: {...}, stt: {...}, tts: {...} }

async function loadProviderOptions() {
  const res = await fetch("/providers");
  providerData = await res.json();

  const fill = (select, group, storageKey, paramsEl, kind) => {
    select.innerHTML = "";
    for (const name of group.available) {
      addOption(select, name, name);
    }
    const saved = localStorage.getItem(storageKey);
    select.value = saved && group.available.includes(saved) ? saved : group.default;
    select.addEventListener("change", () => {
      localStorage.setItem(storageKey, select.value);
      renderParamPanel(paramsEl, kind, select.value);
    });
  };

  fill(sttSelect, providerData.stt, "sttProvider", sttParamsEl, "stt");
  fill(ttsSelect, providerData.tts, "ttsProvider", ttsParamsEl, "tts");
  renderParamPanel(sttParamsEl, "stt", sttSelect.value);
  renderParamPanel(ttsParamsEl, "tts", ttsSelect.value);

  // Defensive fallback for a /providers response from an older server
  // (before the "pipeline" field existed) - degrade to "custom only"
  // instead of throwing and leaving the rest of this function (including
  // the stt/tts dropdowns already filled above) in a half-set-up state.
  const pipelines = providerData.pipeline || { available: ["custom"], default: "custom" };
  pipelineSelect.innerHTML = "";
  for (const name of pipelines.available) {
    addOption(pipelineSelect, name, PIPELINE_LABELS[name] || name);
  }
  const savedPipeline = localStorage.getItem("pipeline");
  pipelineSelect.value = savedPipeline && pipelines.available.includes(savedPipeline)
    ? savedPipeline
    : pipelines.default;
  pipelineSelect.addEventListener("change", () => {
    localStorage.setItem("pipeline", pipelineSelect.value);
    updateProviderPickerVisibility();
  });
  // Nothing to choose (e.g. AGENT_RUNTIME=agent_engine, where "live" isn't
  // available at all) - don't show a single-option dropdown.
  pipelinePickerEl.hidden = pipelines.available.length < 2;
  updateProviderPickerVisibility();
}

function setProviderPickersEnabled(enabled) {
  pipelineSelect.disabled = !enabled;
  sttSelect.disabled = !enabled;
  ttsSelect.disabled = !enabled;
  document.querySelectorAll(".param-group input, .param-group select").forEach((el) => {
    el.disabled = !enabled;
  });
}

// --- per-provider settings panel: rendered from the ParamSpec list the
// server sends in /providers, so a new provider or a new tunable knob never
// needs any provider-specific UI code here - just a schema change server-side.

function paramStorageKey(kind, providerName) {
  return `${kind}Params:${providerName}`;
}

function savedParamValues(kind, providerName) {
  try {
    return JSON.parse(localStorage.getItem(paramStorageKey(kind, providerName)) || "{}");
  } catch (_) {
    return {};
  }
}

function saveParamValue(kind, providerName, key, value) {
  const saved = savedParamValues(kind, providerName);
  saved[key] = value;
  localStorage.setItem(paramStorageKey(kind, providerName), JSON.stringify(saved));
}

// The values actually sent to /ws/call for the currently selected provider:
// saved override if present, else the server's declared default.
function currentParamValues(kind, providerName) {
  const specs = providerData?.[kind]?.params?.[providerName] || [];
  const saved = savedParamValues(kind, providerName);
  const out = {};
  for (const spec of specs) out[spec.key] = saved[spec.key] ?? spec.default;
  return out;
}

function renderParamPanel(container, kind, providerName) {
  container.innerHTML = "";
  const specs = providerData?.[kind]?.params?.[providerName] || [];
  if (specs.length === 0) return;

  const saved = savedParamValues(kind, providerName);
  const details = document.createElement("details");
  details.className = "param-panel";
  const summary = document.createElement("summary");
  summary.textContent = "Voice settings";
  details.appendChild(summary);

  const fields = document.createElement("div");
  fields.className = "param-fields";

  for (const spec of specs) {
    const value = saved[spec.key] ?? spec.default;
    const field = document.createElement("label");
    field.className = spec.kind === "toggle" ? "param-field toggle" : "param-field";

    if (spec.kind === "select") {
      const labelSpan = document.createElement("span");
      labelSpan.textContent = spec.label;
      const input = document.createElement("select");
      input.dataset.key = spec.key;
      for (const opt of spec.options) {
        addOption(input, opt.value, opt.label);
      }
      input.value = value;
      input.disabled = callActive;
      input.addEventListener("change", () => saveParamValue(kind, providerName, spec.key, input.value));
      field.append(labelSpan, input);
    } else if (spec.kind === "range") {
      const labelSpan = document.createElement("span");
      const out = document.createElement("output");
      out.textContent = value;
      labelSpan.append(`${spec.label}: `, out);
      const input = document.createElement("input");
      input.type = "range";
      input.min = spec.min;
      input.max = spec.max;
      input.step = spec.step;
      input.value = value;
      input.dataset.key = spec.key;
      input.disabled = callActive;
      input.addEventListener("input", () => { out.textContent = input.value; });
      input.addEventListener("change", () => saveParamValue(kind, providerName, spec.key, input.value));
      field.append(labelSpan, input);
    } else if (spec.kind === "toggle") {
      const input = document.createElement("input");
      input.type = "checkbox";
      input.dataset.key = spec.key;
      input.checked = value === true || value === "true";
      input.disabled = callActive;
      input.addEventListener("change", () =>
        saveParamValue(kind, providerName, spec.key, String(input.checked))
      );
      const labelSpan = document.createElement("span");
      labelSpan.textContent = spec.label;
      field.append(input, labelSpan);
    }
    fields.appendChild(field);
  }

  details.appendChild(fields);
  container.appendChild(details);
}

// --- websocket + protocol handling ---

let pendingAudioKind = null;

function connect() {
  const protocol = location.protocol === "https:" ? "wss" : "ws";
  const pipeline = currentPipeline();
  const params = new URLSearchParams({ pipeline });
  // The "live" pipeline never looks at stt/tts (see live_session.py) -
  // leave these off entirely rather than sending values the server would
  // just ignore.
  if (pipeline !== "live") {
    params.set("stt", sttSelect.value);
    params.set("tts", ttsSelect.value);
    for (const [key, value] of Object.entries(currentParamValues("stt", sttSelect.value))) {
      params.set(`stt_${key}`, value);
    }
    for (const [key, value] of Object.entries(currentParamValues("tts", ttsSelect.value))) {
      params.set(`tts_${key}`, value);
    }
  }
  // Passed straight through from this page's own URL (e.g.
  // ?shop_id=shop-00001) to /ws/call - only meaningful for an agent that
  // keys real data off caller identity (see server/app/agent/wings_agent.py).
  // Ignored server-side (falls back to a random per-call id) for any
  // other agent, so this is a no-op unless you're testing the Wings POC.
  const shopId = new URLSearchParams(location.search).get("shop_id");
  if (shopId) {
    params.set("shop_id", shopId);
  }
  ws = new WebSocket(`${protocol}://${location.host}/ws/call?${params}`);
  ws.binaryType = "arraybuffer";

  ws.onopen = () => setStatus("Listening…");

  ws.onmessage = (event) => {
    if (typeof event.data === "string") {
      handleServerEvent(JSON.parse(event.data));
    } else {
      handleServerAudio(event.data);
    }
  };

  ws.onclose = () => {
    if (callActive) endCall();
  };

  ws.onerror = () => setStatus("Connection error");
}

// The server always tells us the sample rate in audio_start; binary audio
// frames carry no metadata of their own, so remember the rate to use for
// whichever kind of audio is currently in flight.
let pendingAudioSampleRate = 24000;

function handleServerEvent(msg) {
  switch (msg.type) {
    case "final_transcript":
      addBubble("user", msg.text);
      currentAgentBubble = null;
      setStatus("Thinking…");
      break;
    case "agent_text_delta":
      if (!currentAgentBubble) {
        currentAgentBubble = addBubble("agent", "");
      }
      currentAgentBubble.textContent += msg.text;
      transcriptEl.scrollTop = transcriptEl.scrollHeight;
      break;
    case "audio_start":
      pendingAudioKind = msg.kind;
      pendingAudioSampleRate = msg.sample_rate;
      if (msg.kind === "filler") {
        currentFillerBubble = addBubble("filler", "…");
      }
      setStatus(msg.kind === "filler" ? "Thinking…" : "Speaking…");
      break;
    case "audio_end":
      if (msg.kind === "response") setStatus("Listening…");
      break;
    case "interrupt":
      stopAllPlayback();
      if (currentFillerBubble) { currentFillerBubble.remove(); currentFillerBubble = null; }
      currentAgentBubble = null;
      setStatus("Listening…");
      break;
    case "error":
      setStatus(`Error: ${msg.message}`);
      break;
  }
}

function handleServerAudio(arrayBuffer) {
  // Filler and response audio both arrive as raw PCM16 mono; only the
  // sample rate (told to us via the preceding audio_start) matters for
  // playback, the "kind" only drives the UI.
  schedulePlayback(arrayBuffer, pendingAudioSampleRate);
}

// --- call lifecycle ---

async function startCall() {
  audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  nextPlayTime = 0;
  connect();
  await startCapture();
  callActive = true;
  micButton.setAttribute("aria-pressed", "true");
  setProviderPickersEnabled(false);
  transcriptEl.innerHTML = "";
}

function endCall() {
  callActive = false;
  micButton.setAttribute("aria-pressed", "false");
  setProviderPickersEnabled(true);
  stopCapture();
  stopAllPlayback();
  if (ws) {
    if (ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "call_end" }));
    }
    ws.close();
    ws = null;
  }
  if (audioCtx) {
    audioCtx.close();
    audioCtx = null;
  }
  setStatus("Press to start a call");
}

loadProviderOptions().catch((err) => {
  console.error("Failed to load provider options", err);
  setStatus("Failed to load provider options");
});

micButton.addEventListener("click", async () => {
  if (callActive) {
    endCall();
  } else {
    try {
      await startCall();
    } catch (err) {
      console.error(err);
      setStatus("Microphone access denied");
    }
  }
});
