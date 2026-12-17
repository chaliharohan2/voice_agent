#!/usr/bin/env bash
# Downloads every model for Thai / Malay / Gulf Arabic into the normal Hugging Face cache. Safe to rerun: finished files are skipped.
cd "$(dirname "$0")"
HF=../.venv/bin/hf; [ -x $HF ] || HF=../serving/.venv/bin/hf
get() { echo "$(date +%T) $*"; for i in 1 2 3; do $HF download "$@" > /dev/null 2>> logs/download.err && { echo "  ok"; return; }; sleep 5; done; echo "  FAILED $1"; }
get Scicom-intl/Tiny-Malaysian-STT-Transducer --include "*.int8.onnx" "tokens.txt" encoder.int8.onnx decoder.int8.onnx joiner.int8.onnx "*.md"
get paxalabs/paxa-poopeyasr-50m
get typhoon-ai/typhoon-asr-streaming-nemotron-0.6b
get typhoon-ai/typhoon-asr-qwen-1.7b-ctx
get Qwen/Qwen3-ASR-1.7B
get CohereLabs/cohere-transcribe-arabic-07-2026
get mesolitica/Malaysian-whisper-large-v3-turbo-v3
get neuphonic/neucodec
get audarai/Audar-TTS-V1-Flash
get audarai/Audar-TTS-V1-Turbo
get IDEA-Emdoor/DistilCodec-v1.0 --include "model_config.json" "g_00204000" "*.md"
get mesolitica/Malaysian-TTS-1.7B-v1
get openbmb/VoxCPM2
get k2-fsa/OmniVoice
get vadimbelsky/qwen3.5-TTS-Emirati
# Audar's own sample voice (the "Female 1" choice on the page), from the model's samples folder
S=$(ls -d ~/.cache/huggingface/hub/models--audarai--Audar-TTS-V1-Flash/snapshots/*/samples 2>/dev/null | head -1)
[ -n "$S" ] && mkdir -p voices/audar && cp -n "$S/demo_female_1_source.wav" voices/audar/audar_female_1.wav
echo "$(date +%T) done"
