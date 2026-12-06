"""Call the local Ollama model for every sentence at every temperature.

Design notes
------------
* One sentence per request: no cross-sentence context, so each translation is
  independent and can be matched to exactly one reference.
* The same seed is sent for every sentence and every temperature.  Ollama resets
  its sampler for every request, so this makes the whole run reproducible.
* Every run starts from an empty output file.  The JSONL file is the run's
  result record, not a cache: old translations are never read back to skip work.
"""

from __future__ import annotations

import json
import re
import time

import requests
from tqdm import tqdm

from . import config
from .data_prep import download_and_sample


def clean_translation(raw: str) -> str:
    """Light, model-agnostic output cleanup.

    The raw response is always stored, so the effect of this function is
    inspectable.  It removes chat artefacts such as a leading "Turkish:" label
    or wrapping quotation marks, but does not rewrite the translation.
    """
    text = raw.strip()
    # Remove common labels the model may add despite the instruction.
    text = re.sub(r"^(Turkish|Türkçe|Translation|Çeviri)\s*:\s*", "", text, flags=re.I)
    # Drop a trailing explanation block if the model ignored the output constraint.
    text = re.split(r"\n\s*(?:Note|Explanation|Açıklama)\s*:", text, maxsplit=1, flags=re.I)[0]
    # Keep the first non-empty line/paragraph; translations are single sentences.
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if paragraphs:
        text = paragraphs[0]
    text = text.strip().strip('"').strip("'").strip("“”").strip()
    text = re.sub(r"\s+", " ", text)
    return text


def _chat(messages: list[dict], temperature: float) -> dict:
    payload = {
        "model": config.MODEL,
        "messages": messages,
        "stream": False,
        "think": config.THINK,
        "options": {**config.GENERATION_OPTIONS, "temperature": temperature},
    }
    last_error: Exception | None = None
    for attempt in range(1, config.MAX_RETRIES + 1):
        try:
            response = requests.post(
                config.OLLAMA_URL, json=payload, timeout=config.REQUEST_TIMEOUT
            )
            response.raise_for_status()
            return response.json()
        except Exception as exc:  # noqa: BLE001 - retry any transport error
            last_error = exc
            time.sleep(2 * attempt)
    raise RuntimeError(f"Ollama request failed after {config.MAX_RETRIES} attempts") from last_error


def translate_all(
    temperatures: list[float] | None = None,
    limit: int | None = None,
    include_output_constraint: bool = True,
    output_suffix: str = "",
    show_progress: bool = True,
) -> None:
    """Translate the evaluation sample at each temperature.

    The output file is overwritten at the start of each temperature, so the run
    always produces fresh translations from scratch; no previous JSONL rows are
    reused.  ``limit`` and ``include_output_constraint`` are only used by the
    small defense experiments.
    """
    temperatures = temperatures or config.TEMPERATURES
    pairs = download_and_sample()
    if limit is not None:
        pairs = pairs[:limit]

    for temperature in temperatures:
        out_path = config.output_path(temperature)
        if output_suffix:
            out_path = out_path.with_name(
                out_path.stem + output_suffix + out_path.suffix
            )

        print(f"T={temperature:.1f}: generating {len(pairs)} translations -> {out_path.name}")
        iterator = tqdm(pairs, desc=f"T={temperature:.1f}") if show_progress else pairs
        with open(out_path, "w", encoding="utf-8") as fh:
            for pair in iterator:
                messages = config.build_messages(
                    pair["source"], include_output_constraint=include_output_constraint
                )
                start = time.perf_counter()
                response = _chat(messages, temperature)
                elapsed = time.perf_counter() - start
                raw = response.get("message", {}).get("content", "")
                row = {
                    "id": pair["id"],
                    "wmt16_index": pair["wmt16_index"],
                    "temperature": temperature,
                    "seed": config.GENERATION_OPTIONS["seed"],
                    "model": config.MODEL,
                    "source": pair["source"],
                    "reference": pair["reference"],
                    "raw_output": raw,
                    "hypothesis": clean_translation(raw),
                    "seconds": round(elapsed, 3),
                    "prompt_eval_count": response.get("prompt_eval_count"),
                    "eval_count": response.get("eval_count"),
                    "done_reason": response.get("done_reason"),
                    "think": config.THINK,
                    "include_output_constraint": include_output_constraint,
                }
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
        print(f"T={temperature:.1f}: done.")


def load_run(temperature: float, limit: int | None = None) -> list[dict]:
    path = config.output_path(temperature)
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            rows.append(json.loads(line))
    rows.sort(key=lambda r: r["id"])
    return rows[:limit] if limit else rows


if __name__ == "__main__":
    translate_all()
