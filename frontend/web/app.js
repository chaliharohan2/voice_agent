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
  orders: $('orders'), tickets: $('tickets'), resetBtn: $('resetBtn'),
  sttSelect: $('sttSelect'), compareSelect: $('compareSelect'), sttList: $('sttList'), sttMemory: $('sttMemory'), sttNote: $('sttNote'),
  countrySelect: $('countrySelect'), homeField: $('homeField'), homeSelect: $('homeSelect'), descField: $('descField'), tempField: $('tempField'), ttsList: $('ttsList'), ttsNote: $('ttsNote'),
};

const STATE_TEXT = {
  idle: ['Start a call', 'Click the microphone and talk to Juno, the store’s assistant.'],
  connecting: ['Connecting…', 'Setting up the call.'],
  listening: ['Listening', 'Go ahead, I’m listening.'],
  user_speaking: ['Hearing you…', 'Pause when you’re done.'],
  thinking: ['Thinking…', 'Working on it.'],
  speaking: ['Speaking', 'Start talking to interrupt.'],
  muted: ['Muted', 'Your microphone is muted.'],
};

const call = {
  active: false, ws: null, stream: null, micCtx: null, playCtx: null, micNode: null, player: null,
  session: null, reviews: new Map(), muted: false, state: 'idle', micLevel: 0, playLevel: 0, hasMic: false,
  assistantBubble: null, userBubbles: new Map(), toolCards: new Map(), knownOrders: null,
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
  if (kind.includes('user') || kind.includes('assistant')) {
    const body = document.createElement('span');
    body.className = 'msg-text';
    body.dir = 'auto';                     // Arabic runs right to left, also with English words in it
    body.textContent = text;
    div.appendChild(body);
  } else {
    div.textContent = text;
  }
  return addNode(div);
}

function setText(node, text) {
  const body = node.querySelector('.msg-text');
  if (body) body.textContent = text;
  else node.textContent = text;
}

function clock(ms) {
  return new Date(ms).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
}

// Clock on the bubble. The agent's line also shows how long after the user's message it started.
function stamp(node, ms) {
  let time = node.querySelector('time');
  if (!time) {
    time = document.createElement('time');
    node.appendChild(time);
  }
  const when = new Date(ms);
  time.dateTime = when.toISOString();
  const gap = node.classList.contains('assistant') && call.userAt ? ` · ${((ms - call.userAt) / 1000).toFixed(1)}s` : '';
  time.textContent = clock(ms) + gap;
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
  processing: 'Processing', shipped: 'Shipped', out_for_delivery: 'Out for delivery',
  delivered: 'Delivered', cancelled: 'Cancelled',
};

function renderAccount(account) {
  const c = account.customer;
  el.customerCard.innerHTML = '';
  const name = document.createElement('div');
  name.className = 'name';
  name.textContent = c.name;
  el.customerCard.appendChild(name);
  for (const [k, v] of [['Loyalty', `${c.tier} · ${c.points.toLocaleString()} pts`], ['Card on file', c.card], ['Store credit', c.store_credit]]) {
    const row = document.createElement('div');
    row.className = 'row';
    row.innerHTML = '<span></span><b></b>';
    row.firstChild.textContent = k;
    row.lastChild.textContent = v;
    el.customerCard.appendChild(row);
  }

  const signature = (o) => `${o.status}|${o.returns.map((r) => r.status).join(',')}`;
  const previous = call.knownOrders;
  const current = new Map(account.orders.map((o) => [o.order_id, signature(o)]));
  el.orders.innerHTML = '';
  for (const o of account.orders) {
    const div = document.createElement('div');
    div.className = 'order';
    if (previous && previous.get(o.order_id) !== current.get(o.order_id)) div.classList.add('flash');
    const when = o.status === 'delivered' ? `Delivered ${o.eta}` : o.status === 'cancelled' ? '' : `Arriving ${o.eta}`;
    div.innerHTML = `
      <div class="order-top"><span class="order-id">Order ${o.order_id}</span><span class="chip ${o.status}"></span></div>
      <div class="order-items"></div>
      <div class="order-meta"><span></span><span></span></div>`;
    div.querySelector('.chip').textContent = STATUS_LABEL[o.status] || o.status;
    div.querySelector('.order-items').textContent = o.items.join(', ');
    const meta = div.querySelectorAll('.order-meta span');
    meta[0].textContent = when;
    meta[1].textContent = o.total;
    if (o.delayed) {
      const note = document.createElement('div');
      note.className = 'subnote';
      note.textContent = 'Delayed in transit';
      div.appendChild(note);
    }
    for (const r of o.returns) {
      const note = document.createElement('div');
      note.className = 'subnote';
      note.textContent = `Return: ${r.item} (${r.status})`;
      div.appendChild(note);
    }
    el.orders.appendChild(div);
  }
  call.knownOrders = current;

  el.tickets.innerHTML = '';
  for (const t of account.tickets) {
    const div = document.createElement('div');
    div.textContent = `Ticket ${t.ticket_id}: ${t.subject}${t.priority === 'urgent' ? ' (urgent)' : ''}`;
    el.tickets.appendChild(div);
  }
}

async function loadAccount() {
  call.knownOrders = null;
  renderAccount(await api(`/api/account/${el.customerSelect.value}`));
}

// India: Parler's speakers, filtered by the selected language. Elsewhere: the voices of the loaded voice model, which speak
// every language of the country.
async function loadVoices() {
  call.voiceList = await api('/api/voices');
  fillVoices();
}

function fillVoices() {
  const india = country.key === 'in';
  const model = currentTts();
  el.descField.hidden = !india;
  el.tempField.hidden = !india && model?.temperature == null;
  if (!india) {
    const picked = el.voiceSelect.value;
    const voices = model?.voices || [];
    el.voiceSelect.innerHTML = '';
    el.voiceSelect.disabled = !voices.length;
    if (!voices.length) el.voiceSelect.append(option('', 'Load a voice model first'));
    for (const v of voices) el.voiceSelect.append(option(v.name, v.label));
    el.voiceSelect.value = (voices.find((v) => v.name === picked) || voices.find((v) => v.default) || { name: '' }).name;
    return;
  }
  const picked = el.languageSelect.value;
  const lang = picked === 'auto' ? 'en' : picked;   // Auto-detect shows the English voices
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
  if (country.key !== 'in') return { ...payload, voice: el.voiceSelect.value };
  return { ...payload, voice: el.voiceSelect.value, description: el.voiceDesc.value.trim() };
}

async function checkHealth() {
  try {
    const health = await api(`/api/health?country=${country.key}`);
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

// ---------------------------------------------------------------- speech models

let LANGS = {};   // of the selected country
const langNames = new Intl.DisplayNames(['en'], { type: 'language' });   // Whisper can detect any of 99 languages
const langName = (code) => (code ? LANGS[code] || langNames.of(code) : 'none');
const stt = { models: [], busy: new Set() };
const tts = { models: [], busy: new Set() };
const country = { key: 'in', list: [] };
const here = (m) => m.countries.includes(country.key);
const currentTts = () => tts.models.find((m) => here(m) && (m.status === 'ready' || m.status === 'loading'));
const remember = (name) => (country.key === 'in' ? name : `${name}2.${country.key}`);   // India keeps its old saved choices
const modelLabel = (key) => stt.models.find((m) => m.key === key)?.label || key;

function make(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text != null) node.textContent = text;
  return node;
}

function option(value, text) {
  const o = make('option', '', text);
  o.value = value;
  return o;
}

// Everything that depends on the country: languages, model choices, things to try.
function setCountry(key) {
  const group = country.list.filter((x) => x.group === key);       // "za": the call language used last time
  if (group.length) key = localStorage.getItem(`home.${key}`) || group[0].key;
  const c = country.list.find((x) => x.key === key) || country.list[0];
  country.key = c.key;
  localStorage.setItem('country', c.key);
  // South Africa is one country on the page with one entry per call language (za-zu ...); the second list picks it.
  el.countrySelect.value = c.group || c.key;
  el.homeField.hidden = !c.group;
  if (c.group) {
    localStorage.setItem(`home.${c.group}`, c.key);
    el.homeSelect.innerHTML = '';
    el.homeSelect.append(...country.list.filter((x) => x.group === c.group).map((x) => option(x.key, x.languages[0].name)));
    el.homeSelect.value = c.key;
  }
  LANGS = Object.fromEntries(c.languages.map((l) => [l.code, l.name]));
  el.languageSelect.innerHTML = '';
  const auto = c.group ? `Auto (${c.languages.map((l) => l.name).join(' or ')})` : 'Auto-detect';
  if (c.languages.length > 1) el.languageSelect.append(option('auto', auto));
  el.languageSelect.append(...c.languages.map((l) => option(l.code, l.name)));
  el.suggestions.innerHTML = '';
  for (const text of c.suggestions) {
    const [, said, meaning] = text.match(/^(.*?)(\s+\([^)]*\))?$/s);     // "what to say" (what it means)
    const item = make('li'), words = make('bdi', '', said.replace(/^“|”$/g, ''));
    item.append('“', words, '”', meaning || '');
    el.suggestions.append(item);
  }
  fillSttChoices(c);
  renderStt();
  renderTts();
  fillVoices();
  checkHealth();
}

function fillSttChoices(c) {
  const models = stt.models.filter(here);
  el.sttSelect.innerHTML = el.compareSelect.innerHTML = '';
  el.compareSelect.append(option('', 'Off'));
  for (const m of models) {
    el.sttSelect.append(option(m.key, m.label));
    el.compareSelect.append(option(m.key, m.label));
  }
  el.sttSelect.value = localStorage.getItem(remember('stt')) || c.stt;
  el.compareSelect.value = localStorage.getItem(remember('compare')) ?? c.compare;
  if (!el.sttSelect.value) el.sttSelect.value = c.stt;
}

// "Thailand, South Africa (isiZulu, English)": the countries of a model, South Africa with its call languages.
function usedFor(keys) {
  const out = new Map();
  for (const k of keys) {
    const c = country.list.find((x) => x.key === k);
    if (!c) continue;
    if (!out.has(c.label)) out.set(c.label, []);
    if (c.group) out.get(c.label).push(c.languages[0].name);
  }
  return [...out].map(([label, langs]) => (langs.length ? `${label} (${langs.join(', ')})` : label)).join(', ');
}

// One model: its name, what it runs on, whether it is for evaluation only, its state and a load/unload button.
function modelRow(m, kind, busy, loadText) {
  const row = make('div', `stt-row ${m.status}`);
  const name = make('div', 'stt-name');
  name.append(make('span', '', m.label));
  if (m.eval_only) name.append(' ', make('span', 'chip eval', 'Evaluation only'));
  const runs = `Runs on ${m.engine}`;
  const elsewhere = here(m) ? '' : ` · used for ${usedFor(m.countries)}`;
  const about = make('div', 'stt-engine', runs + elsewhere + (m.note && here(m) ? `. ${m.note}` : ''));
  row.append(name, make('span', 'stt-status', { off: 'Not loaded', loading: 'Loading…', ready: 'Ready', failed: 'Stopped' }[m.status]));
  if (m.external) { row.append(make('span'), about); return row; }   // started on its own (serving/ctl.sh); nothing to load or unload here
  const on = m.status === 'ready' || m.status === 'loading';
  const button = make('button', 'link', on ? 'Unload' : loadText);
  button.disabled = busy.size > 0 && (kind === 'tts' || busy.has(m.key));
  button.addEventListener('click', () => switchModel(kind, m.key, on ? 'unload' : 'load'));
  row.append(button, about);
  return row;
}

function renderStt(snapshot) {
  if (snapshot) {
    stt.models = snapshot.models;
    el.sttMemory.textContent = `${snapshot.usable_gb} GB free to use`;
  }
  // Models of other countries are listed only while they take up memory.
  const shown = [...stt.models.filter(here), ...stt.models.filter((m) => !here(m) && (m.status === 'ready' || m.status === 'loading'))];
  el.sttList.replaceChildren(...shown.map((m) => modelRow(m, 'stt', stt.busy, `Load (${m.need_gb} GB)`)));
  for (const o of [...el.sttSelect.options, ...el.compareSelect.options]) {
    const m = stt.models.find((x) => x.key === o.value);
    if (m) o.textContent = m.status === 'ready' ? m.label : `${m.label}, not loaded`;
  }
}

function renderTts(snapshot) {
  const before = currentTts()?.key;
  if (snapshot) tts.models = snapshot.models;
  const loaded = tts.models.find((m) => m.status === 'ready' || m.status === 'loading');
  const shown = [...tts.models.filter(here), ...(loaded && !here(loaded) ? [loaded] : [])];
  el.ttsList.replaceChildren(...shown.map((m) => modelRow(m, 'tts', tts.busy, `${loaded ? 'Switch' : 'Load'} (${m.need_gb} GB)`)));
  const now = currentTts();
  if (now?.key !== before) {
    if (now?.temperature != null) el.ttsTemp.value = now.temperature;
    fillVoices();
    send({ type: 'set', ...voicePayload() });
  }
}

async function refreshModels() {
  const [a, b] = await Promise.all([api('/api/stt'), api('/api/tts')]);
  renderStt(a);
  renderTts(b);
}

async function switchModel(kind, key, action) {
  const busy = kind === 'tts' ? tts.busy : stt.busy;
  const note = kind === 'tts' ? el.ttsNote : el.sttNote;
  busy.add(key);
  note.hidden = true;
  renderStt();
  renderTts();
  try {
    const response = await fetch(`/api/${kind}/${key}/${action}`, { method: 'POST' });
    if (!response.ok) {
      note.textContent = (await response.json()).detail || 'That did not work.';
      note.hidden = false;
    }
  } finally {
    busy.delete(key);
    await refreshModels().catch(() => {});
  }
}

// Choosing Thailand, Malaysia, the Gulf or a South African call language sets and loads its default models (and the one
// shown side by side, where the country has one). India is loaded by hand, as before.
async function loadDefaults() {
  const c = country.list.find((x) => x.key === country.key);
  if (!c?.tts) return;
  el.sttSelect.value = c.stt;
  localStorage.setItem(remember('stt'), c.stt);
  if (c.compare) {
    el.compareSelect.value = c.compare;
    localStorage.setItem(remember('compare'), c.compare);
  }
  await refreshModels().catch(() => {});
  const off = (list, key) => !list.some((m) => m.key === key && (m.status === 'ready' || m.status === 'loading'));
  const jobs = [];
  if (off(tts.models, c.tts)) jobs.push(switchModel('tts', c.tts, 'load'));
  if (off(stt.models, c.stt)) jobs.push(switchModel('stt', c.stt, 'load'));
  if (c.compare && off(stt.models, c.compare)) jobs.push(switchModel('stt', c.compare, 'load'));
  await Promise.all(jobs);
}

function sttPayload() {
  return { stt_model: el.sttSelect.value || null, compare_model: el.compareSelect.value || null };
}

// ---------------------------------------------------------------- marks for one turn

// One card per spoken turn: each model's transcript with its languages and a correct/wrong mark, then the right
// transcript. Every change is saved at once.
function reviewFor(turnId) {
  let review = call.reviews.get(turnId);
  if (review) return review;
  const card = make('div', 'review');
  const columns = make('div', 'review-models');
  const form = make('details', 'review-form');
  form.append(make('summary', '', 'Add the right transcript'));
  const reference = make('textarea');
  reference.rows = 2;
  reference.placeholder = 'What was really said, English words in English letters';
  reference.setAttribute('aria-label', 'Right transcript');
  const pick = (label) => {
    const wrap = make('label', 'field');
    const select = make('select');
    for (const [code, name] of Object.entries(LANGS)) select.appendChild(option(code, name));
    select.prepend(option('', 'Not set'));
    select.value = '';
    wrap.append(make('span', '', label), select);
    return [wrap, select];
  };
  const [langWrap, language] = pick('Main language spoken');
  const [replyWrap, reply] = pick('Reply should be in');
  const noiseWrap = make('label', 'toggle');
  const noise = make('input');
  noise.type = 'checkbox';
  noiseWrap.append(noise, make('span', '', 'Background noise or TV'));
  form.append(reference, langWrap, replyWrap, noiseWrap);
  const saved = make('span', 'review-saved');
  saved.setAttribute('role', 'status');
  card.append(columns, form, saved);
  review = { card, columns, marks: {}, session: call.session, models: new Map(), language, reply };
  const save = async () => {
    saved.textContent = 'Saving…';
    try {
      await api('/api/feedback', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          session: review.session, turn_id: turnId, marks: review.marks, reference: reference.value.trim(),
          language: language.value || null, right_reply_language: reply.value || null, noise: noise.checked,
        }),
      });
      saved.textContent = 'Saved';
    } catch {
      saved.textContent = 'Not saved. Change something to try again.';
    }
  };
  review.save = save;
  for (const input of [reference, language, reply, noise]) input.addEventListener('change', save);
  call.reviews.set(turnId, review);
  addNode(card);
  return review;
}

function showResult(turnId, key, ev) {
  const review = reviewFor(turnId);
  const column = make('div', 'review-model');
  column.append(make('div', 'review-name', modelLabel(key)));
  const text = make('div', 'review-text', ev.error ? ev.error : ev.text || '(heard nothing)');
  text.dir = 'auto';
  if (ev.raw_text) text.title = `Before the loop guard: ${ev.raw_text}`;
  const meta = make('div', 'review-meta');
  column.append(text, meta);
  const entry = { column, meta, detected: ev.language, reported: ev.language_reported !== false, reply: ev.reply_language, ms: ev.stt_ms };
  review.models.set(key, entry);
  renderMeta(entry);
  if (!ev.error) {
    const marks = make('div', 'review-marks');
    for (const mark of ['correct', 'wrong']) {
      const button = make('button', `mark ${mark}`, mark === 'correct' ? 'Correct' : 'Wrong');
      button.type = 'button';
      button.setAttribute('aria-pressed', 'false');
      button.addEventListener('click', () => {
        if (review.marks[key] === mark) delete review.marks[key];
        else review.marks[key] = mark;
        for (const b of marks.children) b.setAttribute('aria-pressed', String(b.classList.contains(review.marks[key] || '-')));
        if (review.marks[key] === 'wrong') review.card.querySelector('details').open = true;
        review.save();
      });
      marks.append(button);
    }
    column.append(marks);
  }
  review.columns.appendChild(column);
  scrollDown();
}

function renderMeta(entry) {
  const parts = [entry.reported || entry.detected ? `detected ${langName(entry.detected)}` : 'language not reported by the model'];
  if (entry.reply) parts.push(`reply in ${langName(entry.reply)}`);
  if (entry.ms != null) parts.push(`${entry.ms} ms`);
  entry.meta.textContent = parts.join(' · ');
}

// ---------------------------------------------------------------- transcript events

function onEvent(ev) {
  switch (ev.type) {
    case 'session.ready':
      call.session = ev.session;
      call.reviews = new Map();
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
      setText(b, ev.text || '(inaudible)');
      if (ev.source === 'speech') showResult(ev.turn_id, ev.model, ev);
      if (ev.language) b.dataset.lang = ev.language;
      b.classList.remove('pending');
      call.userAt = Date.now();
      stamp(b, call.userAt);
      break;
    }
    case 'user.compare':
      showResult(ev.turn_id, ev.model, ev);
      break;
    case 'user.reply_language': {
      const review = call.reviews.get(ev.turn_id);
      const entry = review && [...review.models.values()][0];   // the selected model always answers first
      if (entry) {
        entry.reply = ev.language;
        renderMeta(entry);
      }
      break;
    }
    case 'assistant.text.delta':
      if (!call.assistantBubble) {
        call.assistantBubble = bubble('assistant', '');
        stamp(call.assistantBubble, Date.now());
      }
      setText(call.assistantBubble, call.assistantBubble.querySelector('.msg-text').textContent + ev.delta);
      scrollDown();
      break;
    case 'assistant.voice': {   // which voice model speaks this reply (the single-language voices hold one model per language)
      const target = call.assistantBubble;
      if (target) {
        let tag = target.querySelector('.voice-tag');
        if (!tag) { tag = make('div', 'voice-tag'); target.append(tag); }
        tag.textContent = ev.speaker && ev.speaker !== ev.model ? `Voice: ${ev.speaker} (${ev.model})` : `Voice: ${ev.model}`;
      }
      break;
    }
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
  el.customerSelect.disabled = el.countrySelect.disabled = true;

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
      country: country.key,
      customer_id: Number(el.customerSelect.value),
      sample_rate: sampleRate,
      barge_in: el.bargeIn.checked,
      language: el.languageSelect.value,
      ...voicePayload(),
      ...sttPayload(),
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
  el.customerSelect.disabled = el.countrySelect.disabled = false;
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
el.countrySelect.addEventListener('change', () => {
  const v = el.countrySelect.value, group = country.list.filter((x) => x.group === v);
  setCountry(group.length ? localStorage.getItem(`home.${v}`) || group[0].key : v);
  loadDefaults();
});
el.homeSelect.addEventListener('change', () => {
  setCountry(el.homeSelect.value);
  loadDefaults();
});
el.languageSelect.addEventListener('change', () => {
  fillVoices();
  send({ type: 'set', language: el.languageSelect.value, ...voicePayload() });
});
el.voiceSelect.addEventListener('change', () => {
  const v = country.key === 'in' && (call.voiceList || []).find((row) => row.speaker === el.voiceSelect.value);
  if (v) el.voiceDesc.value = v.description;
  send({ type: 'set', ...voicePayload() });
});
el.sttSelect.addEventListener('change', () => {
  localStorage.setItem(remember('stt'), el.sttSelect.value);
  send({ type: 'set', ...sttPayload() });
});
el.compareSelect.addEventListener('change', () => {
  localStorage.setItem(remember('compare'), el.compareSelect.value);
  send({ type: 'set', ...sttPayload() });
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
  const params = new URLSearchParams(location.search);
  try {
    country.list = await api('/api/countries');
    const seen = new Set();   // one entry per country: South Africa's call languages share one
    el.countrySelect.append(...country.list.filter((c) => !seen.has(c.group || c.key) && seen.add(c.group || c.key))
      .map((c) => option(c.group || c.key, c.label)));
    await refreshModels();
    setCountry(params.get('country') || localStorage.getItem('country') || 'in');
  } catch {
    showNotice('Could not load the countries and models from the backend.');
  }
  await loadVoices().catch(() => { el.voiceDesc.value = 'Could not load voices.'; });
  setInterval(() => refreshModels().catch(() => {}), 4000);
  await checkHealth();
  setInterval(checkHealth, 5000);

  // Test hook: /?autostart=1&say=Where+is+my+order starts a call on load and
  // types one message after the greeting. Browsers normally block audio until
  // the page is clicked, so this is only useful for automated checks.
  if (params.has('autostart')) {
    call.autoSay = params.get('say');
    startCall().catch((err) => endCall(`Could not start the call: ${err.message}`));
  }
})();
