// Audio worklets for the voice agent UI.
//
//   mic-capture : microphone -> 40 ms chunks of 16-bit PCM (at the context's sample rate)
//   pcm-player  : queued PCM from the server -> speakers, with a small jitter buffer

class MicCapture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.chunk = Math.round(sampleRate * 0.04);
    this.buf = new Int16Array(this.chunk);
    this.n = 0;
    this.sumSq = 0;
  }

  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true;
    for (let i = 0; i < ch.length; i++) {
      const s = Math.max(-1, Math.min(1, ch[i]));
      this.buf[this.n++] = s < 0 ? s * 0x8000 : s * 0x7fff;
      this.sumSq += s * s;
      if (this.n === this.chunk) {
        const level = Math.sqrt(this.sumSq / this.chunk);
        this.port.postMessage({ pcm: this.buf.buffer, level }, [this.buf.buffer]);
        this.buf = new Int16Array(this.chunk);
        this.n = 0;
        this.sumSq = 0;
      }
    }
    return true;
  }
}

class PcmPlayer extends AudioWorkletProcessor {
  constructor() {
    super();
    this.queue = [];
    this.offset = 0;
    this.queued = 0;                              // samples waiting to be played
    this.buffering = true;                        // hold playback until a little audio is queued
    this.ended = false;                           // no more audio is coming for this reply
    this.minStart = Math.round(sampleRate * 0.12);
    this.active = false;
    this.sinceReport = 0;
    this.sumSq = 0;
    this.port.onmessage = (e) => {
      const m = e.data;
      if (m.type === 'pcm') {
        const chunk = new Float32Array(m.samples);
        this.queue.push(chunk);
        this.queued += chunk.length;
        this.ended = false;
      } else if (m.type === 'end') {
        this.ended = true;
      } else if (m.type === 'flush') {
        this.queue = [];
        this.offset = 0;
        this.queued = 0;
        this.buffering = true;
        this.ended = false;
      }
    };
  }

  process(_inputs, outputs) {
    const out = outputs[0][0];
    if (this.buffering && (this.queued >= this.minStart || (this.ended && this.queued > 0))) {
      this.buffering = false;
    }
    let i = 0;
    if (!this.buffering) {
      while (i < out.length && this.queue.length) {
        const cur = this.queue[0];
        const n = Math.min(out.length - i, cur.length - this.offset);
        out.set(cur.subarray(this.offset, this.offset + n), i);
        i += n;
        this.offset += n;
        this.queued -= n;
        if (this.offset >= cur.length) {
          this.queue.shift();
          this.offset = 0;
        }
      }
      if (!this.queue.length) this.buffering = true;   // ran dry: re-buffer before resuming
    }
    for (let k = 0; k < i; k++) this.sumSq += out[k] * out[k];

    const nowActive = i > 0;
    this.sinceReport += out.length;
    if (nowActive !== this.active || this.sinceReport >= sampleRate / 20) {
      const level = Math.sqrt(this.sumSq / Math.max(1, this.sinceReport));
      this.port.postMessage({ playing: nowActive, level });
      this.active = nowActive;
      this.sinceReport = 0;
      this.sumSq = 0;
    }
    return true;
  }
}

registerProcessor('mic-capture', MicCapture);
registerProcessor('pcm-player', PcmPlayer);
