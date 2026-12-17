> Written on 16 December 2026 with the evaluation scripts of the test project, which are not in this repository; paths below refer to that project.

# Thai, Malay and Gulf Arabic on the test frontend: summary (16 December 2026)

The test page now has a country choice: India, Thailand, Malaysia and Gulf (Arabic). All 13 new models run on this machine and can be loaded from the page. India's prompts and texts are unchanged.

## Chosen default models

| Country | Speech-to-text | Voice |
|---|---|---|
| Thailand | **Paxa** (50M). Best on natural Thai and the only Thai-specific model that copes with English. Qwen3-ASR if English matters most | **VoxCPM2** |
| Malaysia | **Tiny Malaysian**. As accurate as Malaysian Whisper on the Malaysian benchmark, about four times faster, and it does not run away or translate English into Malay | **VoxCPM2** |
| Gulf | **Cohere Transcribe Arabic**. Better than Qwen3-ASR on both dialect sets, and faster | **VoxCPM2**; alternative **Audar Flash** (as fast). Audar Turbo only just keeps up with playback |

These load by default when the country is chosen (user's decision, 16 December). All other models can still be loaded from the page.

## Speech-to-text

Error rate in %, lower is better, with the 95% range. Thai counts wrong characters, the others wrong words, so countries cannot be compared. 200 clips per set, 100 for English. The caller language was on Auto-detect, as in a call.

**Thailand**

| Model | Runs on | Read Thai (FLEURS) | Talk show (TVSpeech) | Talk-show clips with English words | English (FLEURS) | Memory | Licence |
|---|---|---|---|---|---|---|---|
| Paxa PoopeyASR 50M (experimental) | Ray Serve (PyTorch, CPU) | 6.9 (5.9–8.0) | **5.5 (5.0–6.0)** | **6.1** | 19.4 | 2 GB | CC BY-SA 4.0 |
| Typhoon Qwen-ASR 1.7B | vLLM | 5.6 (4.7–6.6) | 6.6 (5.5–8.0) | 7.3 | 61.4 | 11 GB | Apache 2.0 |
| Qwen3-ASR 1.7B | vLLM | **5.5 (4.5–6.5)** | 9.9 (9.2–10.8) | 12.4 | **5.3** | 11 GB | Apache 2.0 |
| Typhoon Nemotron 0.6B | Ray Serve (NeMo) | 10.6 (9.4–11.8) | 11.0 (10.3–11.9) | 13.2 | 96.6 | 9 GB | OpenMDW 1.1 |

**Malaysia**

| Model | Runs on | Read Malay (FLEURS) | Conversation | English (FLEURS) | Memory | Licence |
|---|---|---|---|---|---|---|
| Malaysian Whisper turbo v3 | vLLM | **6.8 (5.7–8.0)** | 23.7 (20.2–28.8) | 64.7; 8.7 when set to English | 6 GB | none stated |
| Tiny Malaysian STT 42M | Ray Serve (sherpa-onnx, CPU) | 10.0 (8.6–11.3) | **21.6 (19.4–23.8)** | 19.7 | 2 GB | Apache 2.0 |
| Qwen3-ASR 1.7B | vLLM | 10.2 (8.9–11.6) | 39.6 (36.0–43.3) | **5.3** | 11 GB | Apache 2.0 |

**Gulf**

| Model | Runs on | Emirati (Casablanca) | Khaliji (SADA) | Emirati mixed with English (Mixat) | English (FLEURS) | Memory | Licence |
|---|---|---|---|---|---|---|---|
| Cohere Transcribe Arabic | vLLM | **41.0 (37.9–43.9)** | **34.0 (29.9–38.2)** | **24.5 (22.3–26.9)** | 7.5 | 10 GB | Apache 2.0 |
| Qwen3-ASR 1.7B | vLLM | 50.5 (47.5–53.7) | 41.4 (38.6–44.5) | 27.5 (25.5–29.6) | **5.3** | 11 GB | Apache 2.0 |

- **The setup is right:** on the same data the publishers report 6.9% for Typhoon Qwen (6.6 here) and 5.3% for Paxa (5.5 here) on TVSpeech. Cohere reports 37.5% and 49.7% on SADA and Casablanca over all dialects (34.0 and 41.0 here, Gulf only).
- **English from the caller is the weak point of the Thai and Malay models.** The Typhoon models write it in Thai letters or garble it. Malaysian Whisper often translates it into Malay.
- **The Arabic rates look high** partly because dialect has no fixed spelling. Both models face the same references, so the comparison holds better than the numbers themselves.

**Malaysian benchmark** (`Revolab/ASR-Benchmark-Public`, 764 clips without the songs: telephone, parliament, drama, news, street interviews and more), wrong words in %:

| Model | All | Malay only (647) | Malay mixed with English (50) | Only English (67) | English words kept in mixed clips |
|---|---|---|---|---|---|
| Tiny Malaysian STT 42M | 11.0 (10.1–11.8) | 10.0 | 15.9 (12.3–19.8) | 20.6 | 83% |
| Malaysian Whisper turbo v3 | 11.0 (9.4–13.2) | 9.1 | 14.4 (10.4–19.0) | 39.7 | 83% |
| Qwen3-ASR 1.7B | 16.8 (15.5–18.1) | 16.3 | 26.5 (21.2–33.0) | 8.1 | 80% |

- With 50 mixed clips, the gap between Tiny and Whisper there means nothing; Qwen3-ASR is clearly behind on Malay.
- Malaysian Whisper once answered "Really?" by counting from 3 to 45. That clip alone adds 0.8 points to its total.
- Qwen tagged the English words, with a few mistakes, so the split is approximate. The Tiny model's publisher reports about 10% on this benchmark with its own scoring.


## Voices

Ten sentences in the country's language and five in English per country, played back to Qwen3-ASR. The figure is the share it heard wrong, so it includes the listener's own mistakes, and it says nothing about how natural a voice sounds. With so few sentences, only large differences mean anything.

| Model | Runs on | Thai | Malay | Gulf Arabic | English | Memory | Licence |
|---|---|---|---|---|---|---|---|
| VoxCPM2 | vLLM-Omni | 5.9 | 4.2 | 16.7 | 0 | 16 GB | Apache 2.0 |
| OmniVoice, **evaluation only** | vLLM-Omni | 7.2 | 8.4 | 19.4 | 0–11 | 10 GB | CC BY-NC |
| Malaysian-TTS 1.7B, **evaluation only** | vLLM + Ray Serve (DistilCodec) | – | 12.6 | – | 0 | 17 GB | codec is CC BY-NC 4.0 |
| Audar TTS V1 Flash | vLLM + Ray Serve (NeuCodec) | – | – | 19.4 | 0 | 19 GB | Audar open licence |
| Audar TTS V1 Turbo (experimental) | vLLM + Ray Serve (NeuCodec) | – | – | 13.9 | 0 | 17 GB | Audar community licence (under 50 people and $2M revenue) |
| Emirati TTS (experimental) | Ray Serve (qwen-tts) | – | – | 51.4 | 0 | 9 GB | Apache 2.0 |

- **Arabic figures overstate the problem** for VoxCPM2 and Audar: many "errors" are English words written in Arabic letters, or spelling variants. The Emirati voice really is unclear on new sentences.
- **OmniVoice returns no sound for about 3 in 10 very short sentences** ("Baik.", "ได้ค่ะ"), at random. The agent asks again, up to five times, and shows an error if there is still nothing.
- **Voices:** VoxCPM2, OmniVoice and Audar copy synthetic or publisher-supplied female samples. Malaysian-TTS and Emirati only have their built-in voices; the Malaysian one is a real person's.

## Speed

Measured on 16 December with nothing else on the GPU and each model loaded alone. One DGX Spark, so production hardware will differ.

**Speech-to-text:** time from sending the caller's words to getting the text. 60 utterances of 1.5–10 s; several requests at once are typical times.

| Country | Model | Runs on | One at a time: typical / slowest 5% | 4 at once | 8 at once | 16 at once |
|---|---|---|---|---|---|---|
| Thailand | Typhoon Nemotron 0.6B | Ray Serve (NeMo) | 0.08 / 0.10 s | 0.30 s | 0.59 s | 1.19 s |
| Thailand | Paxa PoopeyASR 50M | Ray Serve (PyTorch, CPU) | 0.11 / 0.13 s | 0.39 s | 0.80 s | 1.59 s |
| Thailand | Qwen3-ASR 1.7B | vLLM | 1.05 / 1.59 s | 0.88 s | 0.92 s | 1.78 s |
| Thailand | Typhoon Qwen-ASR 1.7B | vLLM | 1.05 / 1.64 s | 0.91 s | 0.94 s | 1.88 s |
| Malaysia | Tiny Malaysian STT 42M | Ray Serve (sherpa-onnx, CPU) | 0.06 / 0.10 s | 0.19 s | 0.41 s | 0.83 s |
| Malaysia | Malaysian Whisper turbo v3 | vLLM | 0.23 / 0.28 s | 0.52 s | 0.97 s | 2.15 s |
| Malaysia | Qwen3-ASR 1.7B | vLLM | 0.49 / 0.80 s | 0.41 s | 0.41 s | 0.80 s |
| Gulf | Cohere Transcribe Arabic | vLLM | 0.10 / 0.15 s | 0.17 s | 0.24 s | 0.55 s |
| Gulf | Qwen3-ASR 1.7B | vLLM | 0.45 / 0.90 s | 0.38 s | 0.38 s | 0.81 s |

- The Ray Serve models handle one request at a time, so waiting grows with the number of callers. Cohere on vLLM grows much more slowly.
- Qwen3-ASR and Typhoon Qwen take about 1 s in Thai, ten times as long as Paxa.

**Voices:** a model keeps up with playback if making 1 s of speech takes less than 1 s.

| Country | Model | Runs on | First sound, one at a time | First sound, 4 / 8 at once | Time to make 1 s of speech, 1 / 4 / 8 at once | Worst first wave |
|---|---|---|---|---|---|---|
| Thailand | VoxCPM2 | vLLM-Omni | 0.25 s | 0.31 / 0.47 s | 0.32 / 0.39 / 0.52 s | 13.41 s |
| Thailand | OmniVoice | vLLM-Omni | 1.65 s | 7.20 / 18.14 s | 0.52 / 2.38 / 5.60 s | 19.07 s |
| Malaysia | VoxCPM2 | vLLM-Omni | 0.23 s | 0.29 / 0.42 s | 0.32 / 0.39 / 0.51 s | 7.12 s |
| Malaysia | OmniVoice | vLLM-Omni | 1.51 s | 6.72 / 15.75 s | 0.49 / 2.29 / 5.27 s | 16.60 s |
| Malaysia | Malaysian-TTS 1.7B | vLLM + Ray Serve (DistilCodec) | 0.70 s | 0.70 / 0.83 s | 2.08 / 1.95 / 2.30 s | 0.85 s |
| Gulf | VoxCPM2 | vLLM-Omni | 0.24 s | 0.33 / 0.42 s | 0.32 / 0.39 / 0.49 s | 1.35 s |
| Gulf | OmniVoice | vLLM-Omni | 1.51 s | 6.79 / 15.31 s | 0.48 / 2.08 / 4.88 s | 16.53 s |
| Gulf | Audar TTS V1 Flash | vLLM + Ray Serve (NeuCodec) | 0.25 s | 0.30 / 0.38 s | 0.37 / 0.42 / 0.53 s | 0.42 s |
| Gulf | Audar TTS V1 Turbo | vLLM + Ray Serve (NeuCodec) | 0.62 s | 0.63 / 0.72 s | 0.96 / 0.92 / 1.04 s | 0.73 s |
| Gulf | Emirati TTS (Qwen3-TTS) | Ray Serve (qwen-tts) | 2.91 s | 11.77 / 22.34 s | 0.74 / 2.99 / 6.01 s | 25.60 s |

- **VoxCPM2 and Audar Flash are the only ones fit for live calls**, also with 8 requests at once.
- **VoxCPM2 needs warming up:** the first time several requests arrive together after loading, it paused for up to 13 s. The other columns leave that first wave out.
- **Audar Turbo** takes about as long to make speech as to play it, so there is no margin.
- **Malaysian-TTS** takes about twice as long to make speech as to play it: expect gaps.
- **OmniVoice and the Emirati model** only send complete sentences and work on one at a time: 1.5–3 s for one caller, 15–22 s with 8 at once.

**Whole calls** with the default models, one call at a time, 15 turns per country. Counted from the moment the agent decides the caller has finished, which takes 0.6 s of silence, so callers wait about 0.6 s longer. The first sound is often "let me check" while it looks something up.

| Country | Speech-to-text | Reply language | First word from the LLM | First sound: typical | First sound: slowest of 15 |
|---|---|---|---|---|---|
| Gulf | 0.07 s | 0.35 s | 0.59 s | 0.88 s | 1.18 s |
| Malaysia | 0.04 s | 0.30 s | 0.52 s | 0.78 s | 0.90 s |
| Thailand | 0.07 s | 0.34 s | 0.56 s | 0.85 s | 1.00 s |

Most of the wait is the LLM: choosing the reply language (about 0.3 s) and the first words of the answer (about 0.2 s more).

## India, for reference (unchanged)

| Model | Runs on |
|---|---|
| Indic-Transcribe Flex, Hima ASR, Whisper turbo, Indic Parler-TTS | own PyTorch server |
| Gemma 4 E4B | vLLM |
| Hima ASR, production server | Ray Serve |

No model runs on Triton. The LLM is the same remote Qwen on vLLM for every country.

## What was checked

- Spoken calls in all four countries, including changes to English and lookups in the store. Every new voice model was used in at least one call.
- The page in a real browser: all countries, loading and switching models, a call with a typed message. No errors.
- Only one voice model stays loaded; "Switch" stops the other first. Two speech-to-text models and a voice fit easily within the 100 GB limit.
- Reply language: 78 of 78 written test turns. These cases were also used to tune the prompt, so they are not independent proof.
- Store lookups and numbers: Thai and Gulf 24 of 24 each after the last change, Malay 40 of 40 just before it. No reply contained a number the store had not given.

## Open points

1. **Speed with several whole calls at once** was not measured; only the single models were tested with up to 16 requests.
2. **Native speakers should review** the Thai, Malay and Gulf greetings, fixed phrases and replies. Nobody who speaks them has checked the wording.
3. Prices are said by our code in these countries, not by the LLM, because it once said 199 for 299 in Arabic.

Scores: `results/intl/scores.json`, memory: `results/intl/memory.json`, timings: `results/intl/latency/`. Scripts: `intl/evaluate.py`, `intl/score.py`, `intl/latency.py`, `intl/latency_table.py`.
