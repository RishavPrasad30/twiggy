const state = {
  token: localStorage.getItem("twiggy_token"),
  activeOrder: null,
  orderStream: null,
  orderStreamOrder: null,
  fallbackTimer: null,
  lastOrderStatus: null,
  traces: new Map(),
};
let authMode = "login";

const $ = (selector) => document.querySelector(selector);

async function api(path, options = {}) {
  const headers = { "Content-Type": "application/json", ...(options.headers || {}) };
  if (state.token) headers.Authorization = `Bearer ${state.token}`;
  const response = await fetch(path, { ...options, headers });
  if (!response.ok) {
    const body = await response.json().catch(() => ({ detail: "Request failed" }));
    const error = new Error(body.detail || "Request failed");
    error.status = response.status;
    throw error;
  }
  return response.status === 204 ? null : response.json();
}

function setProfile(profile) {
  $("#profile-actions").innerHTML = `
    <button class="badge" data-edit-profile>${profile.diet} · ${profile.allergens.join(", ") || "no allergens"}</button>
    <button class="badge" id="logout">Log out</button>`;
  $("#profile-actions").querySelector("[data-edit-profile]").onclick = () => openProfile(profile);
  $("#logout").onclick = () => { localStorage.removeItem("twiggy_token"); state.token = null; location.reload(); };
}

function showLoginButton() {
  $("#profile-actions").innerHTML = '<button class="login-button" id="login-button">Log in</button>';
  $("#login-button").onclick = () => openAuth("login");
}

function showReconnectButton() {
  $("#profile-actions").innerHTML = '<button class="badge" id="reconnect-button">Reconnect</button>';
  $("#reconnect-button").onclick = loadMe;
}

async function loadMe() {
  if (!state.token) return;
  try {
    const profile = await api("/api/me");
    setProfile(profile);
    try {
      const active = await api("/api/orders/current");
      if (active) {
        renderTracker(active);
        startOrderEvents(active.order_id);
      }
    } catch (error) {
      console.warn("Could not refresh the active order:", error);
      showReconnectButton();
    }
  } catch (error) {
    if (error.status === 401) {
      localStorage.removeItem("twiggy_token");
      state.token = null;
      showLoginButton();
    } else {
      console.warn("Could not refresh the profile:", error);
      showReconnectButton();
    }
  }
}

async function refreshCart() {
  if (!state.token) return;
  try {
    const cart = await api("/api/cart");
    $("#cart-count").textContent = `${cart.items.length} item${cart.items.length === 1 ? "" : "s"}`;
    $("#cart-items").innerHTML = cart.items.length ? cart.items.map(item => `
      <div class="cart-row">
        <strong>${escapeHtml(item.name)}</strong>
        <div class="audit-badges">${(item.audit_badges || []).map(badge =>
          `<span class="audit-badge">${escapeHtml(badge)}</span>`).join("")}</div>
        <div class="quantity">
          <button data-remove="${item.id}">−</button><span>${item.quantity}</span>
          <button data-add="${item.id}">+</button>
        </div>
      </div>`).join("") : '<p class="empty">Nothing here yet.</p>';
    $("#totals").innerHTML = `
      <div class="total-row"><span>Subtotal</span><span>₹${cart.subtotal}</span></div>
      <div class="total-row"><span>Taxes</span><span>₹${cart.tax}</span></div>
      <div class="total-row"><span>Delivery</span><span>₹${cart.delivery_fee}</span></div>
      <div class="total-row grand"><span>Total · ${cart.eta_minutes} min</span><span>₹${cart.total}</span></div>`;
    document.querySelectorAll("[data-add]").forEach(button =>
      button.onclick = () => api("/api/cart/items", { method: "POST", body: JSON.stringify({ dish_id: button.dataset.add, quantity: 1 }) }).then(refreshCart));
    document.querySelectorAll("[data-remove]").forEach(button =>
      button.onclick = () => api(`/api/cart/items/${button.dataset.remove}/remove`, { method: "POST", body: JSON.stringify({ quantity: 1 }) }).then(refreshCart));
  } catch (error) { console.warn(error); }
}

function escapeHtml(value) {
  const node = document.createElement("div");
  node.textContent = value;
  return node.innerHTML;
}

function addMessage(text, role = "assistant", trace = null) {
  const messages = $("#messages");
  if (trace) {
    renderTrace(trace);
    return;
  }
  const row = document.createElement("div");
  row.className = `message ${role}`;
  let badge = "";
  const blockedAllergen = text.match(/allergen:\s*([^.,]+)/i);
  if (role === "assistant" && blockedAllergen) {
    badge = `<span class="audit-badge blocked">blocked: ${escapeHtml(blockedAllergen[1].trim())}</span>`;
  } else if (role === "assistant" && /does not match your .* diet/i.test(text)) {
    badge = '<span class="audit-badge blocked">blocked: diet</span>';
  } else if (role === "assistant" && /restaurant is closed/i.test(text)) {
    badge = '<span class="audit-badge blocked">blocked: restaurant closed</span>';
  }
  row.innerHTML = `<div class="avatar">${role === "user" ? "Y" : "G"}</div><div><div class="bubble">${escapeHtml(text)}</div>${badge}</div>`;
  messages.appendChild(row);
  messages.scrollTop = messages.scrollHeight;
}

function renderTrace(trace) {
  const messages = $("#messages");
  const id = trace.call_id || `legacy-${Date.now()}-${Math.random()}`;
  let details = state.traces.get(id);
  if (!details) {
    details = document.createElement("details");
    details.className = "trace";
    state.traces.set(id, details);
    messages.appendChild(details);
  }
  const status = trace.status || "completed";
  const duration = Number.isFinite(trace.duration_ms)
    ? `${trace.duration_ms} ms`
    : status === "running" ? "…" : "—";
  details.innerHTML = `
    <summary><span>${escapeHtml(trace.tool || "tool")}</span>
      <span class="trace-state ${escapeHtml(status)}">${escapeHtml(status)}</span>
      <span class="trace-duration">${escapeHtml(duration)}</span></summary>
    <code>${escapeHtml(trace.detail || trace.dish_id || trace.restaurant_id || "Twiggy commerce tool")}</code>`;
  messages.scrollTop = messages.scrollHeight;
}

$("#chat-form").onsubmit = async (event) => {
  event.preventDefault();
  if (isFinalizingVoice) {
    setVoiceStatus("Finishing your transcript…");
    return;
  }
  if (isStartingVoice) {
    setVoiceStatus("Microphone is starting…");
    return;
  }
  if (isRecording) {
    stopVoiceRecording();
    setVoiceStatus("Recording stopped. Review your text, then send it.");
    return;
  }
  const input = $("#chat-input");
  const message = input.value.trim();
  if (!message) return;
  if (!state.token) { openAuth("login"); return; }
  addMessage(message, "user");
  input.value = "";
  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: `Bearer ${state.token}` },
      body: JSON.stringify({ message }),
    });
    if (!response.ok) {
      const error = await response.json().catch(() => ({ detail: "Chat request failed" }));
      throw new Error(error.detail || "Chat request failed");
    }
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let reply = "";
    while (true) {
      const { value, done } = await reader.read();
      if (value) buffer += decoder.decode(value, { stream: !done });
      if (done) buffer += "\n\n";
      let boundary;
      while ((boundary = buffer.indexOf("\n\n")) !== -1) {
        const frame = buffer.slice(0, boundary);
        buffer = buffer.slice(boundary + 2);
        if (!frame.startsWith("event:")) continue;
        const event = frame.match(/^event:\s*(.+)$/m)?.[1];
        const dataLine = frame.match(/^data:\s*(.+)$/m)?.[1];
        if (!dataLine) continue;
        const data = JSON.parse(dataLine);
        if (event === "trace") {
          renderTrace(data);
        }
        if (event === "order") state.activeOrder = data.order_id;
        if (event === "token") reply += (typeof data === "string" ? data : JSON.stringify(data));
      }
      if (done) break;
    }
    if (reply) addMessage(reply);
    refreshCart();
    if (state.activeOrder) {
      const order = await api(`/api/orders/${state.activeOrder}`);
      renderTracker(order);
      startOrderEvents(state.activeOrder);
    }
  } catch (error) { addMessage(`I couldn’t complete that: ${error.message}`); }
};

function openAuth(mode) {
  authMode = mode;
  $("#auth-title").textContent = mode === "signup" ? "Create account" : "Log in";
  $("#auth-submit").textContent = mode === "signup" ? "Create account" : "Log in";
  $("#signup-fields").hidden = mode !== "signup";
  $("#account-fields").hidden = mode === "profile";
  $("#profile-fields").hidden = mode === "login";
  $("#auth-switch").hidden = mode === "profile";
  $("#auth-modal").showModal();
}

function openProfile(profile) {
  openAuth("profile");
  const form = $("#auth-form");
  form.elements.city.value = profile.city || "";
  form.elements.diet.value = profile.diet || "veg";
  form.elements.allergens.value = (profile.allergens || []).join(", ");
  form.elements.budget.value = profile.budget ?? 500;
}

$("#auth-form").onsubmit = async (event) => {
  event.preventDefault();
  const form = new FormData(event.currentTarget);
  const allergens = (form.get("allergens") || "").split(",").map(v => v.trim()).filter(Boolean);
  const profile = {
    name: form.get("name") || "", address: form.get("address") || "",
    email: form.get("email"), password: form.get("password"),
    city: form.get("city"), diet: form.get("diet"),
    allergens, budget: Number(form.get("budget") || 500),
  };
  try {
    if (authMode === "profile") {
      await api("/api/me", { method: "PUT", body: JSON.stringify(profile) });
    } else {
      const path = authMode === "signup" ? "/api/auth/signup" : "/api/auth/login";
      const body = authMode === "signup" ? profile : { email: profile.email, password: profile.password };
      const result = await api(path, { method: "POST", body: JSON.stringify(body) });
      state.token = result.token;
      localStorage.setItem("twiggy_token", result.token);
    }
    $("#auth-modal").close();
    await loadMe();
    await refreshCart();
  } catch (error) { $("#auth-error").textContent = error.message; }
};

$("#auth-switch").onclick = () => openAuth(authMode === "login" ? "signup" : "login");

const micButton = $("#mic");
const voiceStatus = $("#voice-status");
const canRecordVoice = Boolean(
  window.MediaRecorder && navigator.mediaDevices && navigator.mediaDevices.getUserMedia
);
const VOICE_CHUNK_INTERVAL_MS = 3500;
const MAX_VOICE_DURATION_MS = 45000;
const VOICE_RETRY_DELAY_MS = 700;
let mediaRecorder = null;
let microphoneStream = null;
let voiceChunks = [];
let isRecording = false;
let isStartingVoice = false;
let isFinalizingVoice = false;
let voiceBaseText = "";
let voiceFinalText = "";
let voiceSessionId = 0;
let voiceRequestInFlight = false;
let voiceUpdatePending = false;
let voiceFinalPending = false;
let voiceSequence = 0;
let latestVoiceResponse = 0;
let voiceMimeType = "audio/webm";
let voiceStopError = "";
let voiceLimitTimer = null;

function setVoiceStatus(message, listening = false) {
  voiceStatus.classList.toggle("listening", listening);
  voiceStatus.lastChild.textContent = ` ${message}`;
}

function setMicButtonListening(listening) {
  micButton.classList.toggle("recording", listening);
  micButton.setAttribute("aria-pressed", String(listening));
  micButton.setAttribute("aria-label", listening ? "Stop and save voice input" : "Start voice input");
  micButton.title = listening ? "Stop and save voice input" : "Start voice input";
  micButton.innerHTML = listening
    ? '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="7" y="7" width="10" height="10" rx="1"></rect></svg>'
    : '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="9" y="3" width="6" height="12" rx="3"></rect><path d="M5 11a7 7 0 0 0 14 0M12 18v3m-4 0h8"></path></svg>';
}

function updateVoiceInput() {
  const spokenText = voiceFinalText.trim();
  const separator = voiceBaseText && spokenText && !/\s$/.test(voiceBaseText) ? " " : "";
  const input = $("#chat-input");
  input.value = `${voiceBaseText}${separator}${spokenText}`;
  input.scrollLeft = input.scrollWidth;
}

function stopMicrophoneTracks() {
  microphoneStream?.getTracks().forEach(track => track.stop());
  microphoneStream = null;
}

function finishVoiceRecording(message, sessionId = voiceSessionId) {
  if (sessionId !== voiceSessionId) return;
  voiceSessionId += 1;
  if (voiceLimitTimer) clearTimeout(voiceLimitTimer);
  voiceLimitTimer = null;
  isStartingVoice = false;
  isRecording = false;
  isFinalizingVoice = false;
  $("#chat-input").readOnly = false;
  micButton.disabled = !canRecordVoice;
  setMicButtonListening(false);
  mediaRecorder = null;
  stopMicrophoneTracks();
  setVoiceStatus(message);
}

function stopVoiceRecording() {
  if (isStartingVoice && !mediaRecorder) {
    finishVoiceRecording("Voice input stopped.");
    return;
  }
  if (!isRecording || !mediaRecorder || mediaRecorder.state === "inactive") return;
  setVoiceStatus("Saving your recording…", true);
  mediaRecorder.stop();
}

function failVoiceRecording(message, sessionId) {
  if (sessionId !== voiceSessionId) return;
  voiceStopError = message;
  if (mediaRecorder && mediaRecorder.state !== "inactive") {
    mediaRecorder.stop();
  } else {
    finishVoiceRecording(message, sessionId);
  }
}

async function sendVoiceSnapshot(body, sessionId) {
  const options = {
    method: "POST",
    headers: { Authorization: `Bearer ${state.token}` },
    body,
  };
  try {
    return await fetch("/api/voice/transcribe", options);
  } catch (error) {
    if (!(error instanceof TypeError)) throw error;
    console.warn("Voice request was interrupted; retrying once.", error);
    setVoiceStatus("Reconnecting to voice service…", isRecording);
    await new Promise(resolve => setTimeout(resolve, VOICE_RETRY_DELAY_MS));
    if (sessionId !== voiceSessionId) throw new Error("Voice input stopped.");
    return fetch("/api/voice/transcribe", options);
  }
}

async function drainVoiceTranscriptions(sessionId) {
  voiceRequestInFlight = true;
  try {
    while (sessionId === voiceSessionId && (voiceUpdatePending || voiceFinalPending)) {
      const isFinal = voiceFinalPending;
      voiceUpdatePending = false;
      voiceFinalPending = false;
      const mimeType = voiceMimeType.split(";", 1)[0];
      const recording = new Blob(voiceChunks, { type: voiceMimeType });
      if (!recording.size) {
        if (isFinal) finishVoiceRecording("No audio was captured. Try again.", sessionId);
        continue;
      }

      const sequence = ++voiceSequence;
      const body = new FormData();
      const extension = mimeType.includes("mp4") ? "mp4" : mimeType.includes("ogg") ? "ogg" : "webm";
      body.append("audio", recording, `voice.${extension}`);
      body.append("language", "en-IN");
      const response = await sendVoiceSnapshot(body, sessionId);
      const result = await response.json().catch(() => ({ detail: "Transcription request failed." }));
      if (!response.ok) throw new Error(result.detail || "Transcription request failed.");
      if (sessionId !== voiceSessionId) return;
      if (sequence >= latestVoiceResponse && result.text.trim()) {
        latestVoiceResponse = sequence;
        voiceFinalText = result.text.trim();
        updateVoiceInput();
      }
      if (isFinal && !voiceUpdatePending && !voiceFinalPending) {
        finishVoiceRecording(
          voiceFinalText ? "Transcript saved in the message box" : "No speech recognized. Try again.",
          sessionId,
        );
      }
    }
  } catch (error) {
    const message = error instanceof TypeError
      ? "Couldn't reach Twiggy's voice service. Reload and try again."
      : error.message;
    failVoiceRecording(message, sessionId);
  } finally {
    voiceRequestInFlight = false;
    if (sessionId === voiceSessionId && (voiceUpdatePending || voiceFinalPending)) {
      drainVoiceTranscriptions(sessionId);
    }
  }
}

function queueVoiceTranscription(sessionId, final = false) {
  if (sessionId !== voiceSessionId) return;
  if (final) voiceFinalPending = true;
  else voiceUpdatePending = true;
  if (!voiceRequestInFlight) drainVoiceTranscriptions(sessionId);
}

function supportedRecorderType() {
  if (!MediaRecorder.isTypeSupported) return "";
  return ["audio/webm;codecs=opus", "audio/mp4", "audio/ogg;codecs=opus"]
    .find(type => MediaRecorder.isTypeSupported(type)) || "";
}

async function startVoiceRecording() {
  if (!canRecordVoice || isRecording || isStartingVoice || isFinalizingVoice) return;
  if (!state.token) {
    setVoiceStatus("Log in to use voice input.");
    openAuth("login");
    return;
  }

  const sessionId = ++voiceSessionId;
  voiceBaseText = $("#chat-input").value;
  voiceFinalText = "";
  voiceChunks = [];
  voiceStopError = "";
  voiceUpdatePending = false;
  voiceFinalPending = false;
  latestVoiceResponse = 0;
  isStartingVoice = true;
  $("#chat-input").readOnly = true;
  micButton.disabled = false;
  setMicButtonListening(true);
  setVoiceStatus("Requesting microphone…", true);

  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    if (sessionId !== voiceSessionId) {
      stream.getTracks().forEach(track => track.stop());
      return;
    }
    microphoneStream = stream;
    const mimeType = supportedRecorderType();
    mediaRecorder = mimeType
      ? new MediaRecorder(stream, { mimeType })
      : new MediaRecorder(stream);
    voiceMimeType = mediaRecorder.mimeType || mimeType || "audio/webm";
    mediaRecorder.ondataavailable = event => {
      if (sessionId !== voiceSessionId || !event.data.size) return;
      voiceChunks.push(event.data);
      if (mediaRecorder?.state === "recording") queueVoiceTranscription(sessionId);
    };
    mediaRecorder.onerror = () => failVoiceRecording(
      "Microphone recording failed. Check browser permission and try again.",
      sessionId,
    );
    mediaRecorder.onstop = () => {
      if (sessionId !== voiceSessionId) return;
      isRecording = false;
      isStartingVoice = false;
      stopMicrophoneTracks();
      mediaRecorder = null;
      if (voiceStopError) {
        finishVoiceRecording(voiceStopError, sessionId);
        voiceStopError = "";
        return;
      }
      isFinalizingVoice = true;
      micButton.disabled = true;
      setMicButtonListening(false);
      setVoiceStatus("Transcribing final words…");
      queueVoiceTranscription(sessionId, true);
    };
    mediaRecorder.start(VOICE_CHUNK_INTERVAL_MS);
    isStartingVoice = false;
    isRecording = true;
    setVoiceStatus("Listening… up to 45 seconds", true);
    voiceLimitTimer = setTimeout(() => {
      if (sessionId === voiceSessionId && isRecording) stopVoiceRecording();
    }, MAX_VOICE_DURATION_MS);
  } catch (error) {
    const messages = {
      NotAllowedError: "Allow microphone access in your browser, then try again.",
      NotFoundError: "No microphone was found. Check that one is connected.",
      NotReadableError: "The microphone is busy in another app.",
      SecurityError: "Microphone access requires HTTPS or localhost.",
    };
    finishVoiceRecording(messages[error.name] || "Could not start microphone recording.", sessionId);
  }
}

if (!canRecordVoice) {
  micButton.disabled = true;
  micButton.title = "Voice input needs browser microphone recording support.";
  micButton.setAttribute("aria-label", "Voice input unavailable");
  setVoiceStatus("Voice input unavailable");
} else {
  micButton.title = "Start voice input. Audio is sent to Gemini for transcription.";
  micButton.onclick = () => {
    if (isRecording || isStartingVoice) stopVoiceRecording();
    else if (!isFinalizingVoice) startVoiceRecording();
    else setVoiceStatus("Finishing your transcript…");
  };
}

window.addEventListener("pagehide", () => {
  if (voiceLimitTimer) clearTimeout(voiceLimitTimer);
  voiceSessionId += 1;
  if (mediaRecorder && mediaRecorder.state !== "inactive") {
    mediaRecorder.stop();
  }
  stopMicrophoneTracks();
});

$("#refresh-order").onclick = async () => {
  if (!state.activeOrder) return;
  try {
    const order = await api(`/api/orders/${state.activeOrder}`);
    renderTracker(order);
  } catch (error) { console.warn(error); }
};

async function startOrderEvents(orderId) {
  if (state.orderStreamOrder !== orderId) state.lastOrderStatus = null;
  state.orderStreamOrder = orderId;
  if (state.orderStream) state.orderStream.abort();
  if (state.fallbackTimer) clearInterval(state.fallbackTimer);
  state.orderStream = new AbortController();
  try {
    const response = await fetch(`/api/orders/${encodeURIComponent(orderId)}/events`, {
      headers: { Authorization: `Bearer ${state.token}` },
      signal: state.orderStream.signal,
    });
    if (!response.ok) throw new Error(`Order updates returned ${response.status}`);
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    while (true) {
      const { value, done } = await reader.read();
      if (value) buffer += decoder.decode(value, { stream: !done });
      if (done) buffer += "\n\n";
      let boundary;
      while ((boundary = buffer.indexOf("\n\n")) !== -1) {
        const frame = buffer.slice(0, boundary);
        buffer = buffer.slice(boundary + 2);
        if (frame.startsWith("event: error")) throw new Error("The order update stream could not find this order.");
        if (!frame.startsWith("event: status")) continue;
        const dataLine = frame.match(/^data:\s*(.+)$/m)?.[1];
        if (!dataLine) continue;
        const order = JSON.parse(dataLine);
        updateOrderStatus(order);
      }
      if (done) {
        if (["DELIVERED", "CANCELLED"].includes(state.lastOrderStatus)) return;
        throw new Error("The live order stream ended before delivery.");
      }
    }
  } catch (error) {
    if (error.name === "AbortError") return;
    console.warn("Live order updates unavailable; using tracking fallback:", error);
    if (state.fallbackTimer) clearInterval(state.fallbackTimer);
    state.fallbackTimer = setInterval(async () => {
      try {
        const order = await api(`/api/orders/${encodeURIComponent(orderId)}`);
        updateOrderStatus(order);
        if (order.status === "DELIVERED" || order.status === "CANCELLED") {
          clearInterval(state.fallbackTimer);
          state.fallbackTimer = null;
        }
      } catch (pollError) { console.warn(pollError); }
    }, 15000);
  }
}

function updateOrderStatus(order) {
  renderTracker(order);
  if (state.lastOrderStatus !== order.status) {
    state.lastOrderStatus = order.status;
    addMessage(`Order ${order.order_id}: ${order.status.replaceAll("_", " ").toLowerCase()}.`);
  }
}

function renderTracker(order) {
  state.activeOrder = order.order_id;
  const current = order.status === "CANCELLED" ? -1 : order.steps.indexOf(order.status);
  $("#tracker").innerHTML = order.steps.map((step, index) => `
    <div class="step ${index < current ? "done" : ""} ${index === current ? "current" : ""}">
      <i></i><span>${step.replaceAll("_", " ")}</span>
    </div>`).join("");
}

if (!state.token) {
  showLoginButton();
} else {
  loadMe().then(refreshCart);
}
