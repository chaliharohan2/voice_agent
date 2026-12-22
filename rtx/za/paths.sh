# Where everything the test downloads or builds goes: one folder (STORE in settings.env, default /mnt/nz-volume/za_load).
# Sourced by setup.sh and run.sh. Models (Hugging Face cache), Python environments, uv's cache and Python, vLLM / Torch /
# Triton caches, temporary files and Ray's session files all go under STORE; nothing large lands on the root disk.
# Deleting STORE removes all of it.
STORE=${STORE:-/mnt/nz-volume/za_load}
mkdir -p "$STORE"/{envs,huggingface,cache,tmp,uv} || { echo "cannot write to $STORE: set STORE in rtx/za/settings.env"; exit 1; }
export STORE
export HF_HOME=$STORE/huggingface                    # models: $STORE/huggingface/hub
export XDG_CACHE_HOME=$STORE/cache                   # vLLM, Torch, Triton, FlashInfer caches
export VLLM_CACHE_ROOT=$STORE/cache/vllm TRITON_CACHE_DIR=$STORE/cache/triton TORCHINDUCTOR_CACHE_DIR=$STORE/cache/inductor
export TMPDIR=$STORE/tmp RAY_TMPDIR=$STORE/tmp       # Ray's session files and logs
export UV_CACHE_DIR=$STORE/uv/cache UV_PYTHON_INSTALL_DIR=$STORE/uv/python UV_INSTALL_DIR=$STORE/uv/bin
export PATH="$STORE/uv/bin:$PATH"

# The Python environments live in STORE; the places the code expects them are links to there (made by setup.sh).
link_env() {   # place in the repository, folder in STORE
  mkdir -p "$(dirname "$1")" "$2"
  if [ -L "$1" ]; then return; fi
  if [ -e "$1" ]; then
    echo "$1 exists on this disk (from an earlier setup). Remove it, then run setup again:  rm -rf $1"
    exit 1
  fi
  ln -s "$2" "$1"
}
