> Written on 18 December 2026 with the evaluation scripts of the test project, which are not in this repository; paths below refer to that project.

# South Africa: speech models for the Juniper voice agent

18 December 2026. The page has South Africa as a country with a **Call language** choice: isiZulu, isiXhosa, Sesotho, Setswana,
Xitsonga, Afrikaans or English (Tshivenda and isiNdebele were left out, the user's decision). Each call language works like
Thailand: the agent greets and answers in that language and switches to English and back, so code-switching stays allowed.
The LLM is the same remote Qwen as for the other countries. Latency has not been measured yet (the GPU was needed elsewhere);
see "Not done yet".

## Default models (user's choice, 18 December)

| Call language | Speech-to-text | Side by side | Voice |
|---|---|---|---|
| isiZulu, isiXhosa, English | Phase 6 Whisper (ours) | SunflowerASR-51 | OmniVoice |
| Sesotho | SunflowerASR-51 | Phase 6 | Single-language voices (Simba-TTS-sot) |
| Setswana | SunflowerASR-51 | Phase 6 | OmniVoice |
| Xitsonga | DSFSI Xitsonga Whisper | Phase 6 | Single-language voices (MMS-TTS-tso) |
| Afrikaans | SunflowerASR-51 | Fluister | OmniVoice |

Why: Phase 6 was the best model on our own call audio in the October survey (isiZulu and English), but much the weakest
on read Sesotho, Setswana and Xitsonga; elsewhere the best read-speech model is first. The voice is the one the speech
models understood best; Sesotho and Xitsonga are spoken only by the single-language voices. Both default voices are
**evaluation only**; Sema (Apache 2.0, built on OpenF5-TTS) is the one voice usable commercially, a little less clear.
Change the defaults in `frontend/agent/markets.py` (`ZA_DEFAULTS`).

## The models

Memory: loaded / peak while loading or working, measured alone on this machine. "Evaluation only" as marked on the page.

| Model | Runs on | Languages | Memory | Evaluation only | Note |
|---|---|---|---|---|---|
| Phase 6 Whisper turbo (ours) | vLLM | zu, xh, st, tn, ts, en | 5.8 / 6.0 GB | | Our call-centre fine-tune, reused from `whisper_inference_bundle`. Its own language tokens need `intl/serving/whisper_vllm.py` |
| SunflowerASR-51 | vLLM | zu, xh, st, tn, af, en | 7.5 / 7.7 GB | | Reused from the October survey. No Xitsonga |
| DSFSI multilingual Whisper turbo | vLLM | zu, xh, st, tn, ts | 5.9 / 6.2 GB | | Takes no language. Needed Whisper turbo's tokenizer added (`models_local/`) |
| DSFSI isiZulu / Sesotho / Setswana / Xitsonga Whisper turbo | vLLM | one each | 5.9 / 6.1 GB | | |
| Fluister turbo | vLLM | af, en | 5.8 / 6.0 GB | | |
| BuzzASR Afrikaans / isiZulu / isiXhosa | vLLM | one each | 7.3 / 8.2 GB | | |
| Omnilingual ASR LLM-7B v2 | Ray Serve (Transformers) | zu, xh, tn, ts, af, en | 18.0 / 32.3 GB | | Reused from the October survey. No Sesotho |
| Simba-S | Ray Serve (Transformers) | zu, xh, st, tn, ts, af | 7.0 / 9.5 GB | yes | Base SeamlessM4T v2 is non-commercial |
| Simba-M | Ray Serve (Transformers) | zu, xh, st, tn, ts, af | 5.8 / 8.2 GB | yes | Base MMS-1b-all is non-commercial |
| OmniVoice | vLLM-Omni | zu, xh, tn, af, en | 8.7 / 9.9 GB | yes | Clones the synthetic reference voice |
| Sema Afro TTS | Ray Serve (f5-tts) | zu, xh, af, en | 3.1 / 7.7 GB | | Apache 2.0. Clones the synthetic reference voice |
| Single-language voices | Ray Serve (Transformers VITS) | st, tn, xh, af, ts, en | 2.7 / 3.9 GB | yes | One small model per language, counted as one voice: Sesotho Simba-TTS-sot, Setswana Simba-TTS-tsn, isiXhosa Simba-TTS-xho, Afrikaans Simba-TTS-afr, Xitsonga MMS-TTS-tso, English MMS-TTS-eng. Each reply on the page is labelled with the model that spoke it |

Not used: `guymandude/South-African-TTS-11-Vits` (gated, no access; the model list said to avoid it anyway).
The voice: a synthetic South African woman made with VoxCPM2 in English and cloned into isiZulu, isiXhosa, Setswana and
Afrikaans with OmniVoice, each candidate checked by transcribing it back (`intl/za_voices.py`, `intl/voices/za/`).

## Speech-to-text accuracy (read speech)

Word error rate / character error rate in %, lower is better. 200 clips per set. Each model got the language the agent
sends it in a call in that language. NCHLT (CC BY 3.0) clips are **two to four words** read from a prompt list, so one
wrong word costs 25–50% WER, and some references have typos: compare models on NCHLT by the character rate. FLEURS
(CC BY 4.0) has full sentences, for isiZulu, isiXhosa, Afrikaans and English only. No call audio.

| Model | NCHLT zu | FLEURS zu | NCHLT xh | FLEURS xh | NCHLT st | NCHLT tn | NCHLT ts | NCHLT af | FLEURS af | NCHLT en | FLEURS en |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Phase 6 (ours) | 32.0 / 5.9 | 36.1 / 7.6 | 35.2 / 6.8 | 45.1 / 9.8 | 43.7 / 11.0 | 33.9 / 8.2 | 34.9 / 6.7 | – | – | 9.4 / 2.7 | **7.6** / 4.6 |
| SunflowerASR-51 | 23.3 / 4.0 | 18.8 / **4.1** | 28.8 / 4.8 | 28.3 / 5.7 | 27.9 / 8.2 | 16.6 / 4.4 | – | 40.7 / 6.3 | 15.9 / 6.3 | 18.6 / 6.3 | 10.8 / 5.8 |
| DSFSI multilingual | 27.9 / 4.2 | 28.0 / 6.0 | 31.4 / 5.2 | 35.8 / 7.8 | 28.8 / 10.4 | 17.6 / 5.3 | 33.4 / 13.1 | – | – | – | – |
| DSFSI single-language | 24.8 / 4.0 | 32.9 / 6.5 | – | – | 25.9 / 10.4 | 22.4 / 7.6 | 17.1 / 3.0 | – | – | – | – |
| Fluister | – | – | – | – | – | – | – | 21.3 / 2.9 | 22.1 / 8.4 | **4.5 / 1.3** | 8.0 / 4.7 |
| BuzzASR | 54.9 / 11.3 | 49.8 / 12.3 | 58.2 / 14.0 | 57.7 / 15.5 | – | – | – | 41.0 / 6.7 | 19.6 / 7.1 | – | – |
| Omnilingual LLM-7B | 21.8 / **3.1** | **16.5** / 4.3 | 22.4 / **3.9** | **23.4 / 4.7** | – | 22.1 / 11.1 | 16.3 / 3.4 | 27.5 / 3.5 | **14.1** / 6.3 | 12.7 / 3.2 | 16.8 / 13.7 |
| Simba-S † | 21.5 / 3.9 | 39.7 / 9.1 | 29.0 / 5.2 | 53.8 / 12.7 | **18.8 / 5.7** | **11.5 / 3.1** | **16.0** / 3.3 | **11.2 / 1.7** | 19.8 / 8.5 | – | – |
| Simba-M † | 27.0 / 3.7 | 41.8 / 8.9 | 33.6 / 4.6 | 45.9 / 9.8 | 26.8 / 6.5 | 22.7 / 4.9 | 23.9 / 4.1 | 24.9 / 3.2 | 57.3 / 12.9 | – | – |

† Simba is very good on NCHLT and weak on FLEURS: it was most likely trained on NCHLT, so its NCHLT numbers flatter it.

**On our own call audio** (October survey, `../qa_voice_agent/zero_shot_asr_eval/REPORT.md`, 757 windows of real 8 kHz
calls, WER %): Phase 6 38.6 overall (English 19.7, isiZulu incl. code-switched 52.1, isiXhosa 65.8, other Bantu 52.1);
SunflowerASR 44.7 (30.1, 56.0, 64.6, 52.7); Omnilingual LLM-7B 47.7; DSFSI multilingual 54.4; DSFSI isiZulu 62.8;
BuzzASR isiZulu 66.6; Simba-S 102. **Read speech and calls rank the models differently**: Phase 6 is last on read
speech but first on calls. Callers on the page use a browser microphone, closer to read speech in sound quality but
not in style; native-speaker calls will show which matters.

Findings:
- **Sesotho, Setswana, Xitsonga:** Phase 6 is 10–25 points worse than the best open model, hence the defaults above.
- **Omnilingual LLM-7B sometimes keeps going after the speech ends**, repeating or inventing words (on a few clips, but
  with many words each: the high character rates on Setswana and FLEURS English). In a call those words would reach
  the agent. Also the biggest model: 18 GB, 32 GB while loading.
- **BuzzASR** is clearly the weakest in isiZulu and isiXhosa.
- **Fluister** is the best on English and good on Afrikaans; as the Afrikaans side-by-side it shows how English words
  in Afrikaans speech come out.

## Voices: how well they are understood

Each voice said five sentences per language, written as the agent writes them (digits and prices spelled out); every
speech model of that language transcribed them. Character error rate %, best listener / typical (median) listener:

| Voice | isiZulu | isiXhosa | Sesotho | Setswana | Xitsonga | Afrikaans | English |
|---|---|---|---|---|---|---|---|
| OmniVoice | **3.9** / 7.3 | **9.8** / 12.8 | – | **5.3** / 13.5 | – | **0.4** / 8.1 | 0.5 / 1.1 |
| Sema Afro TTS | 13.0 / 17.3 | 10.9 / 15.1 | – | – | – | 21.6 / 24.5 | 3.2 / 5.2 |
| Single-language voices | – | 18.1 / 21.9 | 26.8 / 39.8 | 20.6 / 30.9 | 8.2 / 12.7 | 18.0 / 26.5 | 0.5 / 1.4 |

- **The Sesotho voice (Simba-TTS-sot) is poorly understood by every model** (best 27%). That, not the speech models,
  is why the first spoken Sesotho test failed. It is still the only voice that speaks Sesotho.
- Setswana: OmniVoice is far clearer than Simba-TTS-tsn, so it is now the default.
- Xitsonga (MMS-TTS-tso) is understood fairly well.
- Sema is Apache 2.0 but less clear than OmniVoice, and weak in Afrikaans, as its card says.

## The agent (typed and spoken tests)

- Typed requests in all seven languages (`intl/checks/tools.py`, za markets): every reply in the right language.
  **Qwen sometimes answers without looking anything up in Sesotho and isiZulu** (once it invented a refund amount);
  in Xitsonga it once used the wrong tool. isiXhosa, Setswana, Afrikaans and English looked things up reliably.
- Spoken calls with the defaults (`frontend/tests/za_call.py`, the agent's own voices as caller): Setswana, isiXhosa,
  Afrikaans and English work end to end; returns work in all of them. "Where are my headphones" is misheard in Sesotho
  and Xitsonga (synthetic voice) and isiZulu ("asekuphi" → "amiyasekhuphi", answered without a lookup).
- All wording on the page (greetings, suggestions, "one moment" phrases) was written by Claude and needs native-speaker review.

## Not done yet

- **Latency** (stopped before it started, 18 December: the GPU was needed). Ready to run: `python3 intl/za_latency.py`
  (page stopped first; resumable; about two hours). Caller lines for its whole-call test are made (`data/intl/calls/za-*`).
  Also to redo: the Thai/Malay/Gulf timings taken while another vLLM program shared the GPU (Cohere Arabic,
  Audar Flash, VoxCPM2 in all three countries).
- Native-speaker calls; code-switching (later, as agreed).

Scores: `results/intl/za/scores.json`; outputs: `results/intl/za/stt/`, voice clips: `results/intl/za/tts/`; memory:
`results/intl/za/memory.json`. Scripts: `intl/za_eval.py`, `intl/za_score.py`, `intl/za_latency.py`, `intl/za_make_calls.py`.
