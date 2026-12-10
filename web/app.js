// Browser client for the voice agent.
// Streams microphone PCM to the backend over a WebSocket and plays the PCM it sends back.

const $ = (id) => document.getElementById(id);
const el = {
  modelStatus: $('modelStatus'), notice: $('notice'), callBtn: $('callBtn'),
  stateLabel: $('stateLabel'), stateHint: $('stateHint'),
  muteBtn: $('muteBtn'), stopBtn: $('stopBtn'), hangupBtn: $('hangupBtn'), bargeIn: $('bargeIn'),
  languageSelect: $('languageSelect'), voiceSelect: $('voiceSelect'), voiceDesc: $('voiceDesc'), ttsTemp: $('ttsTemp'),
  transcript: $('transcript'), emptyState: $('emptyState'), suggestions: $('suggestions'),
  textForm: $('textForm'), textInput: $('textInput'), textSend: $('textSend'), metrics: $('metrics'),
  customerSelect: $('customerSelect'), customerCard: $('customerCard'),
  cases: $('cases'), resetBtn: $('resetBtn'),
};

const SUGGESTIONS = [
  '“My headphones arrived with a crackling sound. I want to log a complaint.”',
  '“What is the status of my complaint?”',
  '“My parcel was marked delivered but I never got it.”',
  '“Can you check case 7101 for me?”',
];

const STATE_TEXT = {
  idle: ['Start a call', 'Click the microphone and talk to Bree, Theobroma’s assistant.'],
  connecting: ['Connecting…', 'Setting up the call.'],
  listening: ['Listening', 'Go ahead, I’m listening.'],
  user_speaking: ['Hearing you…', 'Pause when you’re done.'],
  thinking: ['Thinking…', 'Working on it.'],
  speaking: ['Speaking', 'Start talking to interrupt.'],
  muted: ['Muted', 'Your microphone is muted.'],
};

const call = {
  active: false, ws: null, stream: null, micCtx: null, playCtx: null, micNode: null, player: null,
  muted: false, state: 'idle', micLevel: 0, playLevel: 0, hasMic: false,
  assistantBubble: null, userBubbles: new Map(), toolCards: new Map(), knownCases: null,
};

// ---------------------------------------------------------------- helpers

function setState(state) {
  call.state = state;
  const shown = call.muted && state === 'listening' ? 'muted' : state;
  el.callBtn.dataset.state = state;
  const [label, hint] = STATE_TEXT[shown] || STATE_TEXT.idle;
  el.stateLabel.textContent = label;
  el.stateHint.textContent = !call.hasMic && call.active && state === 'listening' ? 'No microphone: type a message below.' : hint;
}

function showNotice(html) {
  el.notice.innerHTML = html;
  el.notice.hidden = !html;
}

function addNode(node) {
  el.emptyState.hidden = true;
  const atBottom = el.transcript.scrollHeight - el.transcript.scrollTop - el.transcript.clientHeight < 80;
  el.transcript.appendChild(node);
  if (atBottom) el.transcript.scrollTop = el.transcript.scrollHeight;
  return node;
}

function bubble(kind, text) {
  const div = document.createElement('div');
  div.className = `msg ${kind}`;
  div.textContent = text;
  return addNode(div);
}

function scrollDown() {
  el.transcript.scrollTop = el.transcript.scrollHeight;
}

// ---------------------------------------------------------------- account panel

async function api(path, options) {
  const response = await fetch(path, options);
  if (!response.ok) throw new Error(`${path}: ${response.status}`);
  return response.json();
}

const STATUS_LABEL = {
  open: 'Open', in_progress: 'In progress', resolved: 'Resolved',
};

function renderAccount(account) {
  const c = account.customer;
  el.customerCard.innerHTML = '';
  const name = document.createElement('div');
  name.className = 'name';
  name.textContent = c.name;
  el.customerCard.appendChild(name);
  for (const [k, v] of [['Individual ID', c.individual_id], ['Biz org ID', c.biz_org_id]]) {
    if (v == null || v === '') continue;
    const row = document.createElement('div');
    row.className = 'row';
    row.innerHTML = '<span></span><b></b>';
    row.firstChild.textContent = k;
    row.lastChild.textContent = v;
    el.customerCard.appendChild(row);
  }

  const previous = call.knownCases;
  const current = new Map(account.cases.map((k) => [k.case_id, k.status]));
  el.cases.innerHTML = '';
  for (const k of account.cases) {
    const div = document.createElement('div');
    div.className = 'case';
    if (previous && previous.get(k.case_id) !== current.get(k.case_id)) div.classList.add('flash');
    div.innerHTML = `
      <div class="case-top"><span class="case-id">Case ${k.case_id}</span><span class="chip ${k.status}"></span></div>
      <div class="case-text"></div>
      <div class="case-meta"><span></span></div>`;
    div.querySelector('.chip').textContent = k.label || STATUS_LABEL[k.status] || k.status;
    div.querySelector('.case-text').textContent = k.complaint;
    div.querySelector('.case-meta span').textContent = `Logged ${k.logged}`;
    el.cases.appendChild(div);
  }
  call.knownCases = current;
  if (!account.cases.length) {
    const empty = document.createElement('div');
    empty.className = 'muted';
    empty.textContent = 'No complaints this call.';
    el.cases.appendChild(empty);
  }
}

async function loadAccount() {
  call.knownCases = null;
  renderAccount(await api(`/api/account/${el.customerSelect.value}`));
}

async function loadVoices() {
  call.voiceList = await api('/api/voices');
  fillVoices();
}

function fillVoices() {
  const picked = el.languageSelect.value;
  const lang = picked === 'auto' ? 'en' : picked;
  const voices = (call.voiceList || []).filter((v) => v.language === lang);
  el.voiceSelect.innerHTML = '';
  el.voiceSelect.disabled = el.voiceDesc.disabled = voices.length === 0;
  if (!voices.length) {
    const option = document.createElement('option');
    option.value = '';
    option.textContent = 'Pick a language first';
    el.voiceSelect.appendChild(option);
    el.voiceDesc.value = '';
    return;
  }
  for (const v of voices) {
    const option = document.createElement('option');
    option.value = v.speaker;
    option.textContent = v.default ? `${v.speaker} (default)` : v.speaker;
    el.voiceSelect.appendChild(option);
  }
  const current = voices.find((v) => v.speaker === el.voiceSelect.value) || voices.find((v) => v.default) || voices[0];
  el.voiceSelect.value = current.speaker;
  el.voiceDesc.value = current.description;
}

function voicePayload() {
  const temperature = Number(el.ttsTemp.value);
  const payload = { tts_temperature: Number.isFinite(temperature) ? temperature : 0 };
  if (!el.voiceSelect.value) return { ...payload, voice: null, description: null };
  return { ...payload, voice: el.voiceSelect.value, description: el.voiceDesc.value.trim() };
}

async function checkHealth() {
  try {
    const health = await api('/api/health');
    const ready = health.model_server === 'ready';
    const names = { stt: 'speech-to-text', llm: 'LLM', tts: 'text-to-speech' };
    const down = Object.entries(health.services || {}).filter(([, v]) => v !== 'ready').map(([k]) => names[k] || k);
    el.modelStatus.className = `pill ${ready ? 'pill-ok' : 'pill-wait'}`;
    el.modelStatus.textContent = ready ? 'Models ready' : `Not ready: ${down.join(', ') || 'models'}`;
    return ready;
  } catch {
    el.modelStatus.className = 'pill pill-bad';
    el.modelStatus.textContent = 'Backend unreachable';
    return false;
  }
}

// ---------------------------------------------------------------- transcript events

function onEvent(ev) {
  switch (ev.type) {
    case 'language':
      if (ev.language && el.languageSelect.value !== ev.language) {
        el.languageSelect.value = ev.language;
        fillVoices();
      }
      break;
    case 'session.ready':
      el.textInput.disabled = el.textSend.disabled = false;
      break;
    case 'state':
      setState(ev.state);
      el.stopBtn.disabled = !(ev.state === 'speaking' || ev.state === 'thinking');
      break;
    case 'user.speech_stopped': {
      const b = bubble('user pending', '…');
      call.userBubbles.set(ev.turn_id, b);
      call.assistantBubble = null;
      break;
    }
    case 'user.transcript': {
      let b = call.userBubbles.get(ev.turn_id);
      if (!b) {
        b = bubble('user', ev.text);
        call.userBubbles.set(ev.turn_id, b);
        call.assistantBubble = null;
      }
      b.textContent = ev.text || '(inaudible)';
      if (ev.language) b.dataset.lang = ev.language;
      b.classList.remove('pending');
      break;
    }
    case 'assistant.text.delta':
      if (!call.assistantBubble) call.assistantBubble = bubble('assistant', '');
      call.assistantBubble.textContent += ev.delta;
      scrollDown();
      break;
    case 'assistant.audio.start':
      el.metrics.textContent = `First audio ${(ev.latency_ms / 1000).toFixed(1)} s after you stopped speaking`;
      break;
    case 'assistant.interrupted':
      call.player?.port.postMessage({ type: 'flush' });
      if (call.assistantBubble) call.assistantBubble.classList.add('cut');
      call.assistantBubble = null;
      break;
    case 'assistant.done': {
      if (call.autoSay) {   // test hook: ?autostart=1&say=...
        send({ type: 'text', text: call.autoSay });
        call.autoSay = null;
      }
      call.player?.port.postMessage({ type: 'end' });
      call.assistantBubble = null;
      const m = ev.metrics || {};
      const parts = [];
      const s = (ms) => `${(ms / 1000).toFixed(2)} s`;
      if (m.stt_ms != null) parts.push(`STT ${s(m.stt_ms)}`);
      if (m.llm_first_token_ms != null) parts.push(`first LLM token ${s(m.llm_first_token_ms)}`);
      if (m.first_audio_ms != null) parts.push(`first audio ${s(m.first_audio_ms)}`);
      if (ev.audio_ms) parts.push(`${(ev.audio_ms / 1000).toFixed(1)} s of speech generated in ${(m.generation_ms / 1000).toFixed(1)} s`);
      if (ev.tools?.length) parts.push(`tools: ${ev.tools.join(', ')}`);
      el.metrics.textContent = parts.join(' · ');
      break;
    }
    case 'tool.call': {
      call.assistantBubble = null;
      const card = document.createElement('details');
      card.className = 'tool';
      card.innerHTML = '<summary><span class="dot"></span><span class="tool-name"></span><span class="tool-args"></span></summary><pre></pre>';
      card.querySelector('.tool-name').textContent = ev.name;
      const args = typeof ev.arguments === 'string' ? ev.arguments : JSON.stringify(ev.arguments);
      card.querySelector('.tool-args').textContent = args === '{}' ? '' : args;
      card.querySelector('pre').textContent = 'running…';
      call.toolCards.set(ev.call_id, addNode(card));
      break;
    }
    case 'tool.result': {
      const card = call.toolCards.get(ev.call_id);
      if (card) {
        card.classList.add(ev.result && ev.result.error ? 'fail' : 'ok');
        card.querySelector('pre').textContent = JSON.stringify(ev.result, null, 2);
      }
      break;
    }
    case 'account.updated':
      if (String(ev.account.customer.id) === el.customerSelect.value) renderAccount(ev.account);
      break;
    case 'error':
      bubble('error', ev.message);
      break;
  }
}

// ---------------------------------------------------------------- call lifecycle

function int16ToFloat32(buffer) {
  const pcm = new Int16Array(buffer);
  const out = new Float32Array(pcm.length);
  for (let i = 0; i < pcm.length; i++) out[i] = pcm[i] / 32768;
  return out;
}

async function startCall() {
  if (call.active) return;
  call.active = true;
  setState('connecting');
  showNotice('');
  el.callBtn.setAttribute('aria-label', 'End call');
  el.customerSelect.disabled = true;

  // Speaker: a 24 kHz context so the browser resamples the model's audio for us.
  call.playCtx = new AudioContext({ sampleRate: 24000, latencyHint: 'interactive' });
  await call.playCtx.audioWorklet.addModule('/static/worklets.js');
  call.player = new AudioWorkletNode(call.playCtx, 'pcm-player', { numberOfInputs: 0, outputChannelCount: [1] });
  call.player.connect(call.playCtx.destination);
  call.player.port.onmessage = (e) => { call.playLevel = e.data.playing ? e.data.level : 0; };
  await call.playCtx.resume();

  // Microphone (needs a secure page: https or localhost).
  let sampleRate = 16000;
  call.hasMic = false;
  if (navigator.mediaDevices?.getUserMedia) {
    try {
      call.stream = await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      });
      call.micCtx = new AudioContext({ latencyHint: 'interactive' });
      await call.micCtx.audioWorklet.addModule('/static/worklets.js');
      const source = call.micCtx.createMediaStreamSource(call.stream);
      call.micNode = new AudioWorkletNode(call.micCtx, 'mic-capture', { numberOfOutputs: 1 });
      const silent = call.micCtx.createGain();
      silent.gain.value = 0;
      source.connect(call.micNode).connect(silent).connect(call.micCtx.destination);
      sampleRate = call.micCtx.sampleRate;
      call.hasMic = true;
    } catch (err) {
      showNotice(`Microphone unavailable (${err.name}). You can still type messages and hear the replies.`);
    }
  } else {
    const secure = `https://${location.hostname}:8443/`;
    showNotice(`This page is not secure, so the browser blocks the microphone. Open <a href="${secure}">${secure}</a> instead (accept the certificate warning). You can still type messages here.`);
  }

  const scheme = location.protocol === 'https:' ? 'wss' : 'ws';
  const ws = new WebSocket(`${scheme}://${location.host}/ws/voice`);
  ws.binaryType = 'arraybuffer';
  call.ws = ws;

  ws.onopen = () => {
    ws.send(JSON.stringify({
      type: 'session.start',
      customer_id: Number(el.customerSelect.value),
      sample_rate: sampleRate,
      barge_in: el.bargeIn.checked,
      language: el.languageSelect.value,
      ...voicePayload(),
      greet: true,
    }));
    if (call.micNode) {
      call.micNode.port.onmessage = (e) => {
        call.micLevel = call.muted ? 0 : e.data.level;
        if (!call.muted && ws.readyState === WebSocket.OPEN) ws.send(e.data.pcm);
      };
    }
    el.muteBtn.disabled = !call.hasMic;
    el.hangupBtn.disabled = false;
  };
  ws.onmessage = (e) => {
    if (typeof e.data === 'string') {
      onEvent(JSON.parse(e.data));
    } else {
      const samples = int16ToFloat32(e.data);
      call.player.port.postMessage({ type: 'pcm', samples: samples.buffer }, [samples.buffer]);
    }
  };
  ws.onclose = () => { if (call.active) endCall('The call ended.'); };
  ws.onerror = () => { if (call.active) endCall('Lost the connection to the backend.'); };
}

function endCall(message) {
  if (!call.active) return;
  call.active = false;
  try { call.ws?.close(); } catch {}
  call.stream?.getTracks().forEach((t) => t.stop());
  call.micCtx?.close();
  call.playCtx?.close();
  Object.assign(call, { ws: null, stream: null, micCtx: null, playCtx: null, micNode: null, player: null, muted: false, micLevel: 0, playLevel: 0, assistantBubble: null });
  el.muteBtn.disabled = el.stopBtn.disabled = el.hangupBtn.disabled = true;
  el.muteBtn.textContent = 'Mute';
  el.muteBtn.classList.remove('active');
  el.textInput.disabled = el.textSend.disabled = true;
  el.customerSelect.disabled = false;
  el.callBtn.setAttribute('aria-label', 'Start call');
  setState('idle');
  if (message) bubble('system', message);
  loadAccount().catch(() => {});
}

function send(obj) {
  if (call.ws?.readyState === WebSocket.OPEN) call.ws.send(JSON.stringify(obj));
}

// ---------------------------------------------------------------- wiring

el.callBtn.addEventListener('click', () => {
  if (call.active) endCall('Call ended.');
  else startCall().catch((err) => { endCall(`Could not start the call: ${err.message}`); });
});
el.hangupBtn.addEventListener('click', () => endCall('Call ended.'));
el.stopBtn.addEventListener('click', () => send({ type: 'interrupt' }));
el.muteBtn.addEventListener('click', () => {
  call.muted = !call.muted;
  el.muteBtn.textContent = call.muted ? 'Unmute' : 'Mute';
  el.muteBtn.classList.toggle('active', call.muted);
  send({ type: 'set', muted: call.muted });
  setState(call.state);
});
el.bargeIn.addEventListener('change', () => send({ type: 'set', barge_in: el.bargeIn.checked }));
el.languageSelect.addEventListener('change', () => {
  fillVoices();
  send({ type: 'set', language: el.languageSelect.value, ...voicePayload() });
});
el.voiceSelect.addEventListener('change', () => {
  const v = (call.voiceList || []).find((row) => row.speaker === el.voiceSelect.value);
  if (v) el.voiceDesc.value = v.description;
  send({ type: 'set', ...voicePayload() });
});
el.voiceDesc.addEventListener('change', () => send({ type: 'set', ...voicePayload() }));
el.ttsTemp.addEventListener('change', () => send({ type: 'set', ...voicePayload() }));
el.textForm.addEventListener('submit', (e) => {
  e.preventDefault();
  const text = el.textInput.value.trim();
  if (!text) return;
  send({ type: 'text', text });
  el.textInput.value = '';
});
el.customerSelect.addEventListener('change', () => loadAccount().catch(() => {}));
el.resetBtn.addEventListener('click', async () => {
  if (call.active) endCall('Call ended.');
  await api('/api/reset', { method: 'POST' });
  await loadAccount();
  bubble('system', 'Demo data restored.');
});

// Orb animation: follows the mic while you talk and the speaker while the assistant talks.
(function animate() {
  const level = call.state === 'speaking' ? call.playLevel * 4 : call.micLevel * 6;
  el.callBtn.style.setProperty('--level', Math.min(1, level).toFixed(3));
  requestAnimationFrame(animate);
})();

(async function init() {
  for (const s of SUGGESTIONS) {
    const li = document.createElement('li');
    li.textContent = s;
    el.suggestions.appendChild(li);
  }
  setState('idle');
  try {
    const customers = await api('/api/customers');
    for (const c of customers) {
      const option = document.createElement('option');
      option.value = c.id;
      option.textContent = c.name;
      el.customerSelect.appendChild(option);
    }
    await loadAccount();
  } catch {
    showNotice('Could not load store data from the backend.');
  }
  await loadVoices().catch(() => { el.voiceDesc.value = 'Could not load voices.'; });
  await checkHealth();
  setInterval(checkHealth, 5000);

  // Test hook: /?autostart=1&say=What+is+my+complaint+status starts a call on load and
  // types one message after the greeting. Browsers normally block audio until
  // the page is clicked, so this is only useful for automated checks.
  const params = new URLSearchParams(location.search);
  if (params.has('autostart')) {
    call.autoSay = params.get('say');
    startCall().catch((err) => endCall(`Could not start the call: ${err.message}`));
  }
})();
