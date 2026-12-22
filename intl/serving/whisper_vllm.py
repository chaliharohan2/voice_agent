"""`vllm serve` for a Whisper fine-tune whose language tokens are not Whisper's own (Phase 6: <|zul|>, <|xho|> ...).

    <vLLM venv>/bin/python intl/serving/whisper_vllm.py --languages zul,xho,sot,tsn,tso,nbl,ven,en -- serve <model> <vllm args>

vLLM only accepts the 99 Whisper language codes. This adds the given codes before vLLM starts, and makes them the only
ones auto-detection may pick, as the production Phase 6 server does (whisper_inference_bundle/.../vllm_closed_set_patch.py).
"""
import sys


def main() -> None:
    args = sys.argv[1:]
    split = args.index("--")
    codes = args[args.index("--languages") + 1].split(",") if "--languages" in args[:split] else []
    if codes:
        from vllm.model_executor.models import interfaces, whisper
        from transformers.models.whisper import tokenization_whisper as tw
        for code in codes:
            tw.LANGUAGES.setdefault(code, code)
            tw.TO_LANGUAGE_CODE.setdefault(code, code)
            interfaces.LANGUAGES.setdefault(code, code) if hasattr(interfaces, "LANGUAGES") else None
        whisper.WhisperForConditionalGeneration.supported_languages = {c: tw.LANGUAGES[c] for c in codes}
    sys.argv = ["vllm", *args[split + 1:]]
    from vllm.entrypoints.cli.main import main as vllm_main
    vllm_main()


if __name__ == "__main__":
    main()
