"""Write a machine-readable reproducibility record for the whole run."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import version

from . import config


def _cmd(*args: str) -> str:
    try:
        return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT).strip()
    except Exception as exc:  # noqa: BLE001
        return f"<error: {exc}>"


def build_metadata() -> dict:
    packages = {}
    for name in ("sacrebleu", "nltk", "numpy", "pandas", "matplotlib", "requests", "reportlab"):
        try:
            packages[name] = version(name)
        except Exception:  # noqa: BLE001
            packages[name] = "not installed"

    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "task": "English -> Turkish translation with a local Ollama model; BLEU/METEOR/chrF vs temperature",
        "dataset": {
            "name": "WMT16 English-Turkish news translation test set",
            "source": "sacrebleu.download_test_set('wmt16', 'en-tr')",
            "total_sentences": 3000,
            "sample_size": config.SAMPLE_SIZE,
            "sample_seed": config.SAMPLE_SEED,
            "sampling": "random.Random(42).sample(range(3000), 100), sorted by original index",
            "references_per_sentence": 1,
        },
        "model": {
            "name": config.MODEL,
            "quantization": config.MODEL_QUANTIZATION,
            "ollama_version": _cmd("ollama", "--version"),
            "ollama_show": _cmd("ollama", "show", config.MODEL),
            "thinking": config.THINK,
        },
        "generation": {
            "api": "POST http://localhost:11434/api/chat (stream=false)",
            "temperatures": config.TEMPERATURES,
            "fixed_options": config.GENERATION_OPTIONS,
            "one_sentence_per_request": True,
            "prompt": {
                "system": config.SYSTEM_PROMPT,
                "user": "<English source sentence>",
            },
        },
        "metrics": {
            "bleu": {
                "library": f"sacrebleu {version('sacrebleu')}",
                "tokenizer": config.BLEU_TOKENIZER,
                "smoothing": "exp",
                "case": "mixed",
                "effective_order": False,
                "level": "corpus",
            },
            "chrf": {
                "library": f"sacrebleu {version('sacrebleu')}",
                "char_order": config.CHRF_CHAR_ORDER,
                "word_order": config.CHRF_WORD_ORDER,
                "beta": config.CHRF_BETA,
                "level": "corpus",
            },
            "meteor": {
                "library": f"NLTK {version('nltk')}",
                "aggregation": "corpus METEOR = standard mean of sentence-level METEOR scores",
                "level": "corpus (macro-average)",
                "alpha": config.METEOR_ALPHA,
                "beta": config.METEOR_BETA,
                "gamma": config.METEOR_GAMMA,
                "note": "METEOR is defined per sentence; the corpus score is the standard average. NLTK's implementation uses English WordNet and a Porter stemmer; this is a limitation for Turkish.",
            },
            "bootstrap": {
                "rounds": config.BOOTSTRAP_ROUNDS,
                "confidence": "95% percentile interval",
                "unit": "sentence",
            },
        },
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "packages": packages,
        },
    }
    with open(config.RUN_METADATA_FILE, "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, ensure_ascii=False)
    print(f"Saved {config.RUN_METADATA_FILE}")
    return metadata


if __name__ == "__main__":
    build_metadata()
