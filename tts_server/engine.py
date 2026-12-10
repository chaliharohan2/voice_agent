"""Batched streaming inference for Indic Parler-TTS on one GPU.

Parler-TTS is a T5 text encoder (reads the voice description), a 24-layer
decoder that predicts 9 DAC codebooks per audio frame (86 frames per second,
codebook k delayed by k frames), and the DAC codec that turns codes into
44.1 kHz audio.

This module drives the same weights with:

- the description's cross-attention keys and values computed once per voice
  and cached, and copied into the slot's row when an utterance is admitted;
- a static self-attention KV cache with one row per slot, so up to
  `max_batch` utterances are decoded in the same forward pass (continuous
  batching: a finished utterance frees its slot for the next request);
- the per-step decoder pass captured as CUDA graphs, one per context-length
  bucket, always over all slots (empty slots are masked and ignored, which
  keeps the number of graphs small);
- sampling (temperature + top-k, the model's defaults) inside the graph;
- windowed DAC decoding per utterance, so each audio chunk costs the same
  however long the sentence is.

Only the decoder math is reimplemented; it calls the original modules' weights,
so there is no conversion step. Every slot has its own cache row, mask,
temperature, delay-pattern state and codes buffer, so one utterance never
reads another's data. `ParlerEngine.reference()` runs the stock `generate()`
for comparison.

Driving the engine: `admit()` prefills a free slot and returns an `Utterance`;
`step()` advances every live slot by one decoder step; `poll()` reads the
EOS/frame status (one GPU sync); `service()` decides which audio windows are
ready; `decode()` turns a window into samples; `release()` frees the slot.
`stream()` / `synthesize()` wrap the same calls for a single utterance.
"""

from __future__ import annotations

import logging
import math
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Iterator, NamedTuple

import numpy as np
import torch
import torch.nn.functional as F

logger = logging.getLogger("tts.engine")

BOS = 1025          # decoder start / delay-pattern filler
EOS = 1024          # also the pad token
CODEBOOK_SIZE = 1024

Window = tuple[int, int, int]   # (start, end, right_end) in audio frames


@dataclass
class Voice:
    description: str
    cross_kv: list[tuple[torch.Tensor, torch.Tensor]]   # per layer, each [1, H, Ld, D], padded to max_desc
    cross_mask: torch.Tensor                              # [1, 1, 1, max_desc] additive


class Cancelled(Exception):
    pass


class Status(NamedTuple):
    """Per-slot device state read by `ParlerEngine.poll()`, indexed by slot."""
    eos: np.ndarray     # bool: codebook 0 has produced EOS
    end: np.ndarray     # int: decoder step of that EOS
    frame: np.ndarray   # int: decoder step the slot is at


@dataclass
class Utterance:
    """Host-side state of one utterance that occupies a slot."""
    slot: int
    text: str
    prompt_len: int
    chunk_frames: int
    first_chunk_frames: int
    left_context: int
    lookahead: int
    frame: int = 1            # decoder step of the next token (mirrors the device s_frame)
    pos: int = 0              # cache index of that token: prompt_len + frame
    end: int | None = None    # decoder step of EOS, once seen
    length_hit: bool = False  # stopped at the cache length limit
    emitted: int = 0          # audio frames already decoded
    next_emit: int = 0


class ParlerEngine:
    def __init__(
        self,
        model_id: str = "ai4bharat/indic-parler-tts",
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        max_prompt_tokens: int = 320,
        max_audio_s: float = 24.0,
        max_desc_tokens: int = 96,
        buckets: tuple[int, ...] = (384, 640, 1024, 1536, 2400),
        use_graphs: bool = True,
        max_batch: int = 16,
        greedy: bool = False,   # argmax instead of sampling; for tests (fixed output to compare against)
    ) -> None:
        from parler_tts import ParlerTTSForConditionalGeneration
        from transformers import AutoTokenizer

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        self.device = torch.device(device)
        self.dtype = dtype
        t0 = time.time()
        self.model = ParlerTTSForConditionalGeneration.from_pretrained(model_id, torch_dtype=dtype).to(self.device).eval()
        self.prompt_tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.desc_tokenizer = AutoTokenizer.from_pretrained(self.model.config.text_encoder._name_or_path)
        logger.info("loaded %s in %.1fs", model_id, time.time() - t0)

        dec = self.model.decoder.model.decoder
        self.dec = dec
        self.layers = list(dec.layers)
        self.n_layers = len(self.layers)
        self.n_cb = dec.num_codebooks
        self.hidden = dec.d_model
        self.n_heads = self.layers[0].self_attn.num_heads
        self.head_dim = self.hidden // self.n_heads
        self.vocab = self.model.decoder.vocab_size
        self.sample_rate = self.model.config.sampling_rate        # 44100
        self.frame_rate = self.model.audio_encoder.config.frame_rate   # 86
        self.hop = int(self.model.audio_encoder.config.hop_length)        # 512 samples per frame
        self.max_desc = max_desc_tokens
        self.max_prompt = max_prompt_tokens
        self.max_frames = int(max_audio_s * self.frame_rate) + self.n_cb + 2
        self.max_len = max_prompt_tokens + 1 + self.max_frames
        self.buckets = tuple(sorted(b for b in buckets if b < self.max_len)) + (self.max_len,)
        self.check_every = 4
        self.greedy = greedy

        # Fused QKV for self-attention (one matmul instead of three).
        self.qkv_w = [
            torch.cat([l.self_attn.q_proj.weight, l.self_attn.k_proj.weight, l.self_attn.v_proj.weight], 0)
            for l in self.layers
        ]
        for l in self.layers:
            assert l.self_attn.q_proj.bias is None and l.fc1.bias is None

        S, H, D = max_batch, self.n_heads, self.head_dim
        self.max_batch = S
        # Self-attention KV cache: one row per slot.
        self.k_cache = torch.zeros(self.n_layers, S, H, self.max_len, D, device=self.device, dtype=dtype)
        self.v_cache = torch.zeros_like(self.k_cache)
        self.positions = dec.embed_positions.weights.to(device=self.device, dtype=dtype)   # [4096, hidden]
        self.lm_w = self.model.decoder.lm_heads.weight      # [n_cb*vocab, hidden]
        self.ar = torch.arange(S, device=self.device)
        self.ar_all = torch.arange(self.max_len, device=self.device)

        # Per-slot static buffers read by the captured decode step.
        self.s_tokens = torch.full((S, self.n_cb), BOS, dtype=torch.long, device=self.device)   # input tokens
        self.s_pos = torch.zeros(S, dtype=torch.long, device=self.device)      # cache index of the input token
        self.s_frame = torch.zeros(S, dtype=torch.long, device=self.device)    # decoder step of the input token
        self.s_active = torch.zeros(S, dtype=torch.bool, device=self.device)   # slot holds a live utterance
        self.s_eos = torch.zeros(S, dtype=torch.bool, device=self.device)      # codebook 0 has ended
        self.s_end = torch.zeros(S, dtype=torch.long, device=self.device)      # decoder step of that EOS
        self.s_temp = torch.ones(S, dtype=torch.float32, device=self.device)
        self.s_cross_k = [torch.zeros(S, H, max_desc_tokens, D, device=self.device, dtype=dtype) for _ in self.layers]
        self.s_cross_v = [torch.zeros_like(k) for k in self.s_cross_k]
        self.s_cross_mask = torch.zeros(S, 1, 1, max_desc_tokens, device=self.device, dtype=dtype)
        self.s_codes = torch.full((S, self.n_cb, self.max_len + 1), BOS, dtype=torch.long, device=self.device)
        self.cb_idx = torch.arange(self.n_cb, device=self.device)
        self.top_k = 50
        self.vocab_mask = torch.zeros(self.n_cb, self.vocab, device=self.device, dtype=torch.float32)
        self.vocab_mask[:, CODEBOOK_SIZE + 1 :] = -math.inf      # BOS and unused ids are never real audio
        self.vocab_mask[1:, EOS] = -math.inf                     # only codebook 0 decides when speech ends

        self.slots: list[Utterance | None] = [None] * S
        self.voices: OrderedDict[str, Voice] = OrderedDict()
        self.graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.use_graphs = use_graphs
        if use_graphs:
            self._capture()

    # ------------------------------------------------------------------ #
    # Voice (description) handling                                        #
    # ------------------------------------------------------------------ #

    @torch.inference_mode()
    def voice(self, description: str) -> Voice:
        if description in self.voices:
            self.voices.move_to_end(description)
            return self.voices[description]
        enc = self.desc_tokenizer(description, return_tensors="pt", truncation=True, max_length=self.max_desc).to(self.device)
        states = self.model.text_encoder(input_ids=enc.input_ids, attention_mask=enc.attention_mask).last_hidden_state
        if hasattr(self.model, "enc_to_dec_proj"):
            states = self.model.enc_to_dec_proj(states)
        n = states.shape[1]
        H, D = self.n_heads, self.head_dim
        cross_kv = []
        for layer in self.layers:
            attn = layer.encoder_attn
            k = attn.k_proj(states).view(1, n, H, D).transpose(1, 2)
            v = attn.v_proj(states).view(1, n, H, D).transpose(1, 2)
            kp = torch.zeros(1, H, self.max_desc, D, device=self.device, dtype=self.dtype)
            vp = torch.zeros_like(kp)
            kp[:, :, :n] = k
            vp[:, :, :n] = v
            cross_kv.append((kp, vp))
        mask = torch.full((1, 1, 1, self.max_desc), -math.inf, device=self.device, dtype=self.dtype)
        mask[..., :n] = 0
        voice = Voice(description, cross_kv, mask)
        self.voices[description] = voice
        while len(self.voices) > 16:
            self.voices.popitem(last=False)
        return voice

    # ------------------------------------------------------------------ #
    # Decoder                                                             #
    # ------------------------------------------------------------------ #

    def _layer_prefill(self, i: int, h: torch.Tensor, slot: int, n: int) -> torch.Tensor:
        """One decoder layer over a whole prompt for one slot. Fills cache[slot, :, :n]."""
        layer = self.layers[i]
        H, D = self.n_heads, self.head_dim
        x = layer.self_attn_layer_norm(h)
        qkv = F.linear(x, self.qkv_w[i]).view(1, n, 3, H, D)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        self.k_cache[i, slot, :, :n] = k[0]
        self.v_cache[i, slot, :, :n] = v[0]
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        h = h + layer.self_attn.out_proj(a.transpose(1, 2).reshape(1, n, self.hidden))

        x = layer.encoder_attn_layer_norm(h)
        q = layer.encoder_attn.q_proj(x).view(1, n, H, D).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, self.s_cross_k[i][slot:slot + 1], self.s_cross_v[i][slot:slot + 1],
                                           attn_mask=self.s_cross_mask[slot:slot + 1])
        h = h + layer.encoder_attn.out_proj(a.transpose(1, 2).reshape(1, n, self.hidden))

        x = layer.final_layer_norm(h)
        return h + layer.fc2(F.gelu(layer.fc1(x)))

    def _layer_decode(self, i: int, h: torch.Tensor, ctx: int, mask: torch.Tensor) -> torch.Tensor:
        """One decoder layer for one new token in every slot. Slot b writes cache[b, :, s_pos[b]]."""
        layer = self.layers[i]
        S, H, D = self.max_batch, self.n_heads, self.head_dim
        x = layer.self_attn_layer_norm(h)
        qkv = F.linear(x, self.qkv_w[i]).view(S, 1, 3, H, D)
        q = qkv[:, :, 0].transpose(1, 2)      # [S, H, 1, D]
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        kc, vc = self.k_cache[i], self.v_cache[i]          # [S, H, L, D]
        kc[self.ar, :, self.s_pos] = k[:, :, 0]            # each slot at its own position
        vc[self.ar, :, self.s_pos] = v[:, :, 0]
        a = F.scaled_dot_product_attention(q, kc[:, :, :ctx], vc[:, :, :ctx], attn_mask=mask)
        h = h + layer.self_attn.out_proj(a.transpose(1, 2).reshape(S, 1, self.hidden))

        x = layer.encoder_attn_layer_norm(h)
        q = layer.encoder_attn.q_proj(x).view(S, 1, H, D).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, self.s_cross_k[i], self.s_cross_v[i], attn_mask=self.s_cross_mask)
        h = h + layer.encoder_attn.out_proj(a.transpose(1, 2).reshape(S, 1, self.hidden))

        x = layer.final_layer_norm(h)
        return h + layer.fc2(F.gelu(layer.fc1(x)))

    def _embed_codes(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens [B, n_cb] -> [B, hidden], sum of the per-codebook embeddings."""
        emb = self.dec.embed_tokens
        out = emb[0](tokens[:, 0])
        for c in range(1, self.n_cb):
            out = out + emb[c](tokens[:, c])
        return out

    def _logits(self, h_last: torch.Tensor) -> torch.Tensor:
        """[B, hidden] -> [B, n_cb, vocab] float logits."""
        h = self.dec.layer_norm(h_last)
        return F.linear(h, self.lm_w).view(h.shape[0], self.n_cb, self.vocab).float()

    def _sample(self, logits: torch.Tensor, temp: torch.Tensor) -> torch.Tensor:
        """Temperature + top-k sampling (Gumbel-max), graph-safe. [B, n_cb, V], temp [B] -> [B, n_cb]."""
        logits = logits + self.vocab_mask
        if self.greedy:
            return torch.argmax(logits, dim=-1)
        logits = logits / temp.view(-1, 1, 1)
        kth = torch.topk(logits, self.top_k, dim=-1).values[..., -1:]
        logits = torch.where(logits < kth, -math.inf, logits)
        u = torch.rand_like(logits).clamp_(1e-10, 1.0)
        return torch.argmax(logits - torch.log(-torch.log(u)), dim=-1)

    def _step(self, ctx: int) -> None:
        """One decode step for all slots on the static buffers (this is what gets captured).

        Inactive slots run too (the batch shape is fixed) but change nothing: their
        position, frame and EOS state are gated by s_active and their output is ignored.
        """
        S = self.max_batch
        act = self.s_active
        mask = torch.where(self.ar_all[:ctx][None, :] <= self.s_pos[:, None], 0.0, -math.inf)
        mask = mask.to(self.dtype).view(S, 1, 1, ctx)
        h = (self._embed_codes(self.s_tokens) + self.positions.index_select(0, self.s_pos)).view(S, 1, self.hidden)
        for i in range(self.n_layers):
            h = self._layer_decode(i, h, ctx, mask)
        nxt = self._sample(self._logits(h[:, -1]), self.s_temp)              # [S, n_cb]
        # Delay pattern: codebook k is BOS for the first k+1 decoder steps.
        nxt = torch.where(self.cb_idx[None] >= (self.s_frame + 1)[:, None], BOS, nxt)
        # After codebook 0 has ended, it stays at EOS/pad.
        nxt0 = torch.where(self.s_eos, EOS, nxt[:, 0])
        nxt = torch.cat([nxt0[:, None], nxt[:, 1:]], dim=1)
        hit = act & (nxt0 == EOS)
        self.s_end.copy_(torch.where(hit & ~self.s_eos, self.s_frame + 1, self.s_end))
        self.s_eos.copy_(self.s_eos | hit)
        self.s_codes[self.ar, :, self.s_frame] = nxt       # codes index = decoder step - 1 of the output
        self.s_tokens.copy_(nxt)
        self.s_pos.add_(act.long())
        self.s_frame.add_(act.long())

    @torch.inference_mode()
    def _capture(self) -> None:
        t0 = time.time()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            torch.cuda.set_sync_debug_mode("error")   # any host sync in the step would break capture
            try:
                self._step(self.buckets[0])
            finally:
                torch.cuda.set_sync_debug_mode("default")
            for _ in range(2):
                for ctx in self.buckets:
                    self._step(ctx)
        torch.cuda.current_stream().wait_stream(stream)
        pool = None
        for ctx in reversed(self.buckets):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=pool):
                self._step(ctx)
            pool = g.pool()
            self.graphs[ctx] = g
        torch.cuda.synchronize()
        logger.info("captured %d decode graphs (batch %d) in %.1fs", len(self.graphs), self.max_batch, time.time() - t0)

    # ------------------------------------------------------------------ #
    # Codec                                                               #
    # ------------------------------------------------------------------ #

    def _dac(self, codes: torch.Tensor) -> torch.Tensor:
        """codes [n_cb, T] -> float audio [T*hop] at 44.1 kHz."""
        dac = self.model.audio_encoder
        z = dac.quantizer.from_codes(codes[None])[0]
        return dac.decoder(z).reshape(-1)

    def _frames(self, codes: torch.Tensor, start: int, end: int) -> torch.Tensor:
        """Undo the delay pattern: frame f, codebook k is at codes[k, f + k]."""
        idx = torch.arange(start, end, device=self.device)[None] + self.cb_idx[:, None]
        out = torch.gather(codes, 1, idx)
        return out.clamp_(max=CODEBOOK_SIZE - 1)

    # ------------------------------------------------------------------ #
    # Slots                                                               #
    # ------------------------------------------------------------------ #

    def free_slot(self) -> int | None:
        return next((i for i, u in enumerate(self.slots) if u is None), None)

    def prompt_ids(self, text: str) -> torch.Tensor:
        ids = self.prompt_tokenizer(text, return_tensors="pt").input_ids[0]
        if ids.numel() > self.max_prompt:
            raise ValueError(f"text too long for one utterance ({ids.numel()} tokens, max {self.max_prompt})")
        return ids.to(self.device)

    @torch.inference_mode()
    def admit(self, text: str, description: str, *, temperature: float = 1.0, chunk_frames: int = 16,
              first_chunk_frames: int = 8, left_context: int = 16, lookahead: int = 8) -> Utterance:
        """Prefill a free slot with `text` and return its Utterance. Raises if no slot is free."""
        slot = self.free_slot()
        if slot is None:
            raise RuntimeError("no free slot")
        prompt = self.prompt_ids(text)
        P = prompt.numel()
        voice = self.voice(description)
        for i, (k, v) in enumerate(voice.cross_kv):
            self.s_cross_k[i][slot].copy_(k[0])
            self.s_cross_v[i][slot].copy_(v[0])
        self.s_cross_mask[slot].copy_(voice.cross_mask[0])
        self.s_temp[slot].fill_(temperature)

        # Prefill: prompt embeddings followed by the all-BOS first frame.
        bos = torch.full((1, self.n_cb), BOS, dtype=torch.long, device=self.device)
        x = torch.cat([self.model.embed_prompts(prompt)[None], self._embed_codes(bos)[:, None]], dim=1)
        n = P + 1
        h = x + self.positions[:n][None]
        for i in range(self.n_layers):
            h = self._layer_prefill(i, h, slot, n)
        nxt = self._sample(self._logits(h[:, -1]), self.s_temp[slot:slot + 1])[0]     # [n_cb]
        nxt = torch.where(self.cb_idx >= 1, BOS, nxt)
        eos = int(nxt[0].item()) == EOS

        self.s_tokens[slot].copy_(nxt)
        self.s_codes[slot, :, 0].copy_(nxt)
        self.s_pos[slot].fill_(n)
        self.s_frame[slot].fill_(1)
        self.s_eos[slot].fill_(eos)
        self.s_end[slot].fill_(1 if eos else 0)
        self.s_active[slot].fill_(True)
        u = Utterance(slot, text, P, chunk_frames, first_chunk_frames, left_context, lookahead,
                      frame=1, pos=n, next_emit=first_chunk_frames)
        self.slots[slot] = u
        return u

    @torch.inference_mode()
    def release(self, u: Utterance) -> None:
        """Free the utterance's slot. Its cache row is overwritten by the next occupant's prefill."""
        if self.slots[u.slot] is u:
            self.slots[u.slot] = None
        self.s_active[u.slot].fill_(False)
        self.s_pos[u.slot].fill_(0)

    # ------------------------------------------------------------------ #
    # Stepping                                                            #
    # ------------------------------------------------------------------ #

    @torch.inference_mode()
    def step(self) -> None:
        """Advance every live slot by one decoder step, in one batched pass."""
        live: list[Utterance] = []
        for u in self.slots:
            if u is None or u.length_hit:
                continue
            if u.pos >= self.max_len - 1:
                u.length_hit = True
                self.s_active[u.slot].fill_(False)
                logger.warning("utterance hit the length limit: %r", u.text[:60])
                continue
            live.append(u)
        if not live:
            return
        ctx = next(b for b in self.buckets if b > max(u.pos for u in live))
        if self.use_graphs:
            self.graphs[ctx].replay()
        else:
            self._step(ctx)
        for u in live:
            u.pos += 1
            u.frame += 1

    @torch.inference_mode()
    def poll(self) -> Status:
        """Read EOS/end/frame of every slot (one GPU sync)."""
        m = torch.stack([self.s_eos.long(), self.s_end, self.s_frame]).cpu().numpy()
        return Status(m[0].astype(bool), m[1], m[2])

    def service(self, u: Utterance, status: Status) -> tuple[list[Window], bool]:
        """Work out which audio windows of `u` are ready. Returns (windows, done).

        Call right after `poll()`. A window (start, end, right_end) covers audio frames
        [start, end), decoded with codec context up to right_end.
        """
        if int(status.frame[u.slot]) != u.frame:
            raise RuntimeError(f"slot {u.slot}: host frame {u.frame} != device frame {int(status.frame[u.slot])}")
        if u.end is None and bool(status.eos[u.slot]):
            u.end = int(status.end[u.slot])

        if u.length_hit:
            total, done = max(0, u.frame - self.n_cb), True
        elif u.end is not None:
            total, done = u.end - 1, u.frame >= u.end + self.n_cb - 1
        else:
            total, done = None, False

        windows: list[Window] = []
        if not done:
            # frames 0..ready-1 have all their codebooks
            ready = u.frame - self.n_cb
            if u.end is not None:
                ready = min(ready, u.end - 1)
            if ready - u.lookahead >= u.next_emit:
                upto = ready - u.lookahead
                windows.append((u.emitted, upto, ready))
                u.emitted = upto
                u.next_emit = upto + u.chunk_frames
            return windows, False
        if total > u.emitted:
            windows.append((u.emitted, total, total))
            u.emitted = total
        return windows, True

    @torch.inference_mode()
    def decode(self, u: Utterance, start: int, end: int, right_end: int) -> np.ndarray:
        """Audio for frames [start, end) of `u`, with codec context on both sides (up to right_end)."""
        codes = self.s_codes[u.slot]
        ctx_start = max(0, start - u.left_context)
        audio = self._dac(self._frames(codes, ctx_start, max(end, right_end)))
        audio = audio[(start - ctx_start) * self.hop : (end - ctx_start) * self.hop]
        return audio.float().cpu().numpy()

    # ------------------------------------------------------------------ #
    # Single-utterance helpers                                            #
    # ------------------------------------------------------------------ #

    def stream(
        self,
        text: str,
        description: str,
        *,
        temperature: float = 1.0,
        chunk_frames: int = 16,
        first_chunk_frames: int = 8,
        left_context: int = 16,
        lookahead: int = 8,
        cancelled=lambda: False,
        seed: int | None = None,
    ) -> Iterator[np.ndarray]:
        """Yield float32 audio chunks (44.1 kHz) for one utterance, as they are generated.

        `seed` seeds the global RNG, so it only gives repeatable audio when this is
        the only utterance running (the server batches requests, so it does not use it).
        """
        if seed is not None:
            torch.manual_seed(seed)
        u = self.admit(text, description, temperature=temperature, chunk_frames=chunk_frames,
                       first_chunk_frames=first_chunk_frames, left_context=left_context, lookahead=lookahead)
        try:
            n = 0
            while True:
                self.step()
                n += 1
                if n % self.check_every and not u.length_hit:
                    continue
                windows, done = self.service(u, self.poll())
                for w in windows:
                    yield self.decode(u, *w)
                if cancelled():
                    raise Cancelled()
                if done:
                    break
        finally:
            self.release(u)

    def synthesize(self, text: str, description: str, **kw) -> np.ndarray:
        chunks = list(self.stream(text, description, **kw))
        return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)

    @torch.inference_mode()
    def reference(self, text: str, description: str, **kw) -> np.ndarray:
        """Stock parler_tts generate(), for comparison."""
        d = self.desc_tokenizer(description, return_tensors="pt").to(self.device)
        p = self.prompt_tokenizer(text, return_tensors="pt").to(self.device)
        audio = self.model.generate(input_ids=d.input_ids, attention_mask=d.attention_mask,
                                    prompt_input_ids=p.input_ids, prompt_attention_mask=p.attention_mask, **kw)
        return audio.float().cpu().numpy().squeeze()
