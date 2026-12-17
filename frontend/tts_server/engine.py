"""Fast streaming inference for Indic Parler-TTS on one GPU.

Parler-TTS is a T5 text encoder (reads the voice description), a 24-layer
decoder that predicts 9 DAC codebooks per audio frame (86 frames per second,
codebook k delayed by k frames), and the DAC codec that turns codes into
44.1 kHz audio. `parler_tts.generate()` works, but it is slow for live use:
a dynamic KV cache, ~500 kernel launches per step, and its streamer re-decodes
the whole utterance every chunk.

This module drives the same weights with:

- the description's cross-attention keys and values computed once per voice
  and cached (the voice description never changes during a call);
- a static self-attention KV cache and the per-step decoder pass captured as
  CUDA graphs, one per context-length bucket so short sentences do not pay for
  attention over the full cache;
- sampling (temperature + top-k, the model's defaults) inside the graph;
- windowed DAC decoding, so each audio chunk costs the same however long the
  sentence is.

Only the decoder math is reimplemented; it calls the original modules' weights,
so there is no conversion step. `ParlerEngine.reference()` runs the stock
`generate()` for comparison.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable, Iterator

import numpy as np
import torch
import torch.nn.functional as F

logger = logging.getLogger("tts.engine")

BOS = 1025          # decoder start / delay-pattern filler
EOS = 1024          # also the pad token
CODEBOOK_SIZE = 1024


@dataclass
class Voice:
    description: str
    cross_kv: list[tuple[torch.Tensor, torch.Tensor]]   # per layer, each [1, H, Ld, D], padded to max_desc
    cross_mask: torch.Tensor                              # [1, 1, 1, max_desc] additive


class Cancelled(Exception):
    pass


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
        self.lock = threading.Lock()

        # Fused QKV for self-attention (one matmul instead of three).
        self.qkv_w = [
            torch.cat([l.self_attn.q_proj.weight, l.self_attn.k_proj.weight, l.self_attn.v_proj.weight], 0)
            for l in self.layers
        ]
        for l in self.layers:
            assert l.self_attn.q_proj.bias is None and l.fc1.bias is None

        H, D = self.n_heads, self.head_dim
        self.k_cache = torch.zeros(self.n_layers, 1, H, self.max_len, D, device=self.device, dtype=dtype)
        self.v_cache = torch.zeros_like(self.k_cache)
        self.positions = dec.embed_positions.weights.to(device=self.device, dtype=dtype)   # [4096, hidden]
        self.lm_w = self.model.decoder.lm_heads.weight      # [n_cb*vocab, hidden]

        # Static buffers read by the captured decode step.
        self.s_tokens = torch.full((self.n_cb,), BOS, dtype=torch.long, device=self.device)
        self.s_pos = torch.zeros((), dtype=torch.long, device=self.device)        # cache index of the input token
        self.s_frame = torch.zeros((), dtype=torch.long, device=self.device)      # decoder step of the input token
        self.s_temp = torch.ones((), dtype=torch.float32, device=self.device)
        self.s_cross_k = [torch.zeros(1, H, max_desc_tokens, D, device=self.device, dtype=dtype) for _ in self.layers]
        self.s_cross_v = [torch.zeros_like(k) for k in self.s_cross_k]
        self.s_cross_mask = torch.zeros(1, 1, 1, max_desc_tokens, device=self.device, dtype=dtype)
        self.s_eos_seen = torch.zeros((), dtype=torch.bool, device=self.device)
        self.s_out = torch.zeros((self.n_cb,), dtype=torch.long, device=self.device)
        self.cb_idx = torch.arange(self.n_cb, device=self.device)
        self.top_k = 50
        self.vocab_mask = torch.zeros(self.n_cb, self.vocab, device=self.device, dtype=torch.float32)
        self.vocab_mask[:, CODEBOOK_SIZE + 1 :] = -math.inf      # BOS and unused ids are never real audio
        self.vocab_mask[1:, EOS] = -math.inf                     # only codebook 0 decides when speech ends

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

    def _load_voice(self, voice: Voice) -> None:
        for i, (k, v) in enumerate(voice.cross_kv):
            self.s_cross_k[i].copy_(k)
            self.s_cross_v[i].copy_(v)
        self.s_cross_mask.copy_(voice.cross_mask)

    # ------------------------------------------------------------------ #
    # Decoder                                                             #
    # ------------------------------------------------------------------ #

    def _layer(self, i: int, h: torch.Tensor, pos0, n_new: int, ctx: int, causal_prefill: bool) -> torch.Tensor:
        """One decoder layer. Writes the new keys/values at cache[pos0 : pos0+n_new], attends over cache[:ctx]."""
        layer = self.layers[i]
        H, D = self.n_heads, self.head_dim
        x = layer.self_attn_layer_norm(h)
        qkv = F.linear(x, self.qkv_w[i]).view(1, n_new, 3, H, D)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        if causal_prefill:
            self.k_cache[i, :, :, :n_new] = k
            self.v_cache[i, :, :, :n_new] = v
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            # decode: pos0 is a 0-d tensor (graph-safe index_copy)
            self.k_cache[i].index_copy_(2, pos0.view(1), k)
            self.v_cache[i].index_copy_(2, pos0.view(1), v)
            kc = self.k_cache[i, :, :, :ctx]
            vc = self.v_cache[i, :, :, :ctx]
            mask = torch.where(torch.arange(ctx, device=self.device) <= pos0, 0.0, -math.inf).to(self.dtype)
            a = F.scaled_dot_product_attention(q, kc, vc, attn_mask=mask.view(1, 1, 1, ctx))
        h = h + layer.self_attn.out_proj(a.transpose(1, 2).reshape(1, n_new, self.hidden))

        x = layer.encoder_attn_layer_norm(h)
        q = layer.encoder_attn.q_proj(x).view(1, n_new, H, D).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, self.s_cross_k[i], self.s_cross_v[i], attn_mask=self.s_cross_mask)
        h = h + layer.encoder_attn.out_proj(a.transpose(1, 2).reshape(1, n_new, self.hidden))

        x = layer.final_layer_norm(h)
        h = h + layer.fc2(F.gelu(layer.fc1(x)))
        return h

    def _embed_codes(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens [n_cb] -> [1, 1, hidden], sum of the per-codebook embeddings."""
        emb = self.dec.embed_tokens
        out = emb[0](tokens[0:1])
        for c in range(1, self.n_cb):
            out = out + emb[c](tokens[c : c + 1])
        return out.view(1, 1, self.hidden)

    def _logits(self, h_last: torch.Tensor) -> torch.Tensor:
        h = self.dec.layer_norm(h_last)
        return F.linear(h, self.lm_w).view(self.n_cb, self.vocab).float()

    def _sample(self, logits: torch.Tensor) -> torch.Tensor:
        """Temperature + top-k sampling (Gumbel-max), graph-safe. Returns [n_cb] token ids."""
        logits = logits + self.vocab_mask
        logits = logits / self.s_temp
        kth = torch.topk(logits, self.top_k, dim=-1).values[:, -1:]
        logits = torch.where(logits < kth, -math.inf, logits)
        u = torch.rand_like(logits).clamp_(1e-10, 1.0)
        return torch.argmax(logits - torch.log(-torch.log(u)), dim=-1)

    def _step(self, ctx: int) -> None:
        """One decode step on the static buffers (this is what gets captured)."""
        h = self._embed_codes(self.s_tokens) + self.positions.index_select(0, self.s_pos.view(1)).view(1, 1, self.hidden)
        for i in range(self.n_layers):
            h = self._layer(i, h, self.s_pos, 1, ctx, False)
        nxt = self._sample(self._logits(h[:, -1]))
        # Delay pattern: codebook k is BOS for the first k+1 decoder steps.
        next_frame = self.s_frame + 1
        nxt = torch.where(self.cb_idx >= next_frame, BOS, nxt)
        # After codebook 0 has ended, it stays at EOS/pad.
        nxt[0] = torch.where(self.s_eos_seen, EOS, nxt[0])
        self.s_eos_seen.copy_(self.s_eos_seen | (nxt[0] == EOS))
        self.s_out.copy_(nxt)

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
        logger.info("captured %d decode graphs in %.1fs", len(self.graphs), time.time() - t0)

    def _run_step(self, pos: int) -> None:
        ctx = next(b for b in self.buckets if b > pos)
        if self.use_graphs:
            self.graphs[ctx].replay()
        else:
            self._step(ctx)

    # ------------------------------------------------------------------ #
    # Codec                                                               #
    # ------------------------------------------------------------------ #

    def _dac(self, codes: torch.Tensor) -> torch.Tensor:
        """codes [n_cb, T] -> float audio [T*hop] at 44.1 kHz."""
        dac = self.model.audio_encoder
        z = dac.quantizer.from_codes(codes[None])[0]
        return dac.decoder(z).reshape(-1)

    # ------------------------------------------------------------------ #
    # Public API                                                          #
    # ------------------------------------------------------------------ #

    def prompt_ids(self, text: str) -> torch.Tensor:
        ids = self.prompt_tokenizer(text, return_tensors="pt").input_ids[0]
        if ids.numel() > self.max_prompt:
            raise ValueError(f"text too long for one utterance ({ids.numel()} tokens, max {self.max_prompt})")
        return ids.to(self.device)

    @torch.inference_mode()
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
        cancelled: Callable[[], bool] = lambda: False,
        seed: int | None = None,
    ) -> Iterator[np.ndarray]:
        """Yield float32 audio chunks (44.1 kHz) as they are generated."""
        with self.lock:
            yield from self._stream(text, description, temperature, chunk_frames, first_chunk_frames,
                                    left_context, lookahead, cancelled, seed)

    def _stream(self, text, description, temperature, chunk_frames, first_chunk_frames, left_context, lookahead,
                cancelled, seed):
        if seed is not None:
            torch.manual_seed(seed)
        voice = self.voice(description)
        self._load_voice(voice)
        prompt = self.prompt_ids(text)
        P = prompt.numel()

        # Prefill: prompt embeddings followed by the all-BOS first frame.
        bos = torch.full((self.n_cb,), BOS, dtype=torch.long, device=self.device)
        x = torch.cat([self.model.embed_prompts(prompt)[None], self._embed_codes(bos)], dim=1)
        n = P + 1
        h = x + self.positions[:n][None]
        for i in range(self.n_layers):
            h = self._layer(i, h, 0, n, n, True)
        nxt = self._sample(self._logits(h[:, -1]))
        nxt = torch.where(self.cb_idx >= 1, BOS, nxt)
        self.s_eos_seen.fill_(bool(nxt[0].item() == EOS))
        self.s_temp.fill_(temperature)

        max_steps = self.max_len - n
        codes = torch.full((self.n_cb, max_steps + 1), BOS, dtype=torch.long, device=self.device)
        codes[:, 0] = nxt      # codes[:, s] = tokens at decoder step s+1
        cur = nxt
        frames_emitted = 0     # audio frames already yielded
        end_step = None        # decoder step at which codebook 0 produced EOS
        step = 1               # decoder step of `cur`
        next_emit = first_chunk_frames
        check_every = 4
        while True:
            pos = P + step     # cache index of `cur`
            if pos >= self.max_len - 1:
                logger.warning("utterance hit the length limit: %r", text[:60])
                end_step = end_step or step
                break
            self.s_tokens.copy_(cur)
            self.s_pos.fill_(pos)
            self.s_frame.fill_(step)
            self._run_step(pos)
            cur = self.s_out.clone()
            codes[:, step] = cur
            step += 1

            # frames complete so far: frame f needs codebook k at step f+1+k, i.e. step >= f+1+n_cb-1
            if step % check_every == 0 or end_step is not None:
                if end_step is None and bool(self.s_eos_seen):
                    first0 = codes[0, :step]
                    end_step = int((first0 == EOS).nonzero()[0].item()) + 1   # decoder step of the EOS
                if end_step is not None and step >= end_step + self.n_cb - 1:
                    break
                ready = step - self.n_cb      # frames 0..ready-1 have all codebooks
                if end_step is not None:
                    ready = min(ready, end_step - 1)
                if ready - lookahead >= next_emit:
                    upto = ready - lookahead
                    yield self._decode_window(codes, frames_emitted, upto, left_context, ready)
                    frames_emitted = upto
                    next_emit = upto + chunk_frames
                if cancelled():
                    raise Cancelled()

        total = (end_step - 1) if end_step is not None else step - self.n_cb
        self.last_codes = self._frames(codes, 0, total) if total > 0 else None
        if total > frames_emitted:
            yield self._decode_window(codes, frames_emitted, total, left_context, total)

    def _frames(self, codes: torch.Tensor, start: int, end: int) -> torch.Tensor:
        """Undo the delay pattern: frame f, codebook k is at codes[k, f + k] (codes[:, s] is step s+1)."""
        idx = torch.arange(start, end, device=self.device)[None] + self.cb_idx[:, None]
        out = torch.gather(codes, 1, idx)
        return out.clamp_(max=CODEBOOK_SIZE - 1)

    def _decode_window(self, codes, start: int, end: int, left_context: int, right_end: int) -> np.ndarray:
        """Audio for frames [start, end), decoded with codec context on both sides (up to right_end)."""
        ctx_start = max(0, start - left_context)
        audio = self._dac(self._frames(codes, ctx_start, max(end, right_end)))
        audio = audio[(start - ctx_start) * self.hop : (end - ctx_start) * self.hop]
        return audio.float().cpu().numpy()

    def synthesize(self, text: str, description: str, **kw) -> np.ndarray:
        chunks = list(self.stream(text, description, **kw))
        return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)

    @torch.inference_mode()
    def reference(self, text: str, description: str, **kw) -> np.ndarray:
        """Stock parler_tts generate(), for comparison."""
        d = self.desc_tokenizer(description, return_tensors="pt").to(self.device)
        p = self.prompt_tokenizer(text, return_tensors="pt").to(self.device)
        with self.lock:
            audio = self.model.generate(input_ids=d.input_ids, attention_mask=d.attention_mask,
                                        prompt_input_ids=p.input_ids, prompt_attention_mask=p.attention_mask, **kw)
        return audio.float().cpu().numpy().squeeze()
