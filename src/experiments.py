"""Small, reproducible experiments used to answer defense questions.

These are deliberately kept separate from the main 100-sentence run so that the
main results are not changed.  Each experiment writes its own JSONL/CSV file.

Experiments
-----------
A1  remove one prompt line: the role line and, separately, the output constraint
    (10 sentences, T=0.1)
C2  repeat the same 5 sentences at T=1.2 with three different seeds
E1  count Qwen tokens for English vs. Turkish text with Ollama prompt_eval_count
F1  add three few-shot examples to the prompt (20 sentences, T=0.7)
G1  compare qwen2.5:3b with the main qwen3.5:9b model (20 sentences, T=0.7)
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import requests
import sacrebleu

from . import config
from .data_prep import download_and_sample
from .metrics import corpus_scores
from .translate import clean_translation, load_run


def _chat(
    messages: list[dict],
    model: str = config.MODEL,
    temperature: float = 0.7,
    seed: int = 42,
    think: bool = config.THINK,
    num_predict: int = 256,
) -> dict:
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "think": think,
        "options": {
            **config.GENERATION_OPTIONS,
            "seed": seed,
            "temperature": temperature,
            "num_predict": num_predict,
        },
    }
    response = requests.post(config.OLLAMA_URL, json=payload, timeout=config.REQUEST_TIMEOUT)
    response.raise_for_status()
    return response.json()


def _generate_rows(
    pairs: list[dict],
    tag: str,
    model: str = config.MODEL,
    temperature: float = 0.7,
    seed: int = 42,
    system_prompt: str | None = None,
    include_role: bool = True,
    include_output_constraint: bool = True,
) -> list[dict]:
    out_path = config.OUTPUT_DIR / f"{tag}.jsonl"
    if out_path.exists():
        out_path.unlink()
    rows = []
    for pair in pairs:
        if system_prompt is None:
            messages = config.build_messages(
                pair["source"],
                include_output_constraint=include_output_constraint,
                include_role=include_role,
            )
        else:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": pair["source"]},
            ]
        start = time.perf_counter()
        response = _chat(messages, model=model, temperature=temperature, seed=seed)
        elapsed = time.perf_counter() - start
        raw = response.get("message", {}).get("content", "")
        row = {
            "id": pair["id"],
            "source": pair["source"],
            "reference": pair["reference"],
            "raw_output": raw,
            "hypothesis": clean_translation(raw),
            "seconds": round(elapsed, 3),
            "model": model,
            "temperature": temperature,
            "seed": seed,
            "prompt_eval_count": response.get("prompt_eval_count"),
            "eval_count": response.get("eval_count"),
            "done_reason": response.get("done_reason"),
        }
        rows.append(row)
        with open(out_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{tag}: {len(rows)} rows -> {out_path}")
    return rows


def _scores(rows: list[dict]) -> dict:
    return corpus_scores(
        [r["hypothesis"] for r in rows], [r["reference"] for r in rows]
    )


def experiment_a1_no_role() -> None:
    pairs = download_and_sample()[:10]
    ablated = _generate_rows(
        pairs,
        tag="ablation_no_role_t0.1",
        temperature=0.1,
        include_role=False,
        include_output_constraint=True,
    )
    full = [r for r in load_run(0.1) if r["id"] < 10]
    full.sort(key=lambda r: r["id"])
    ablated.sort(key=lambda r: r["id"])
    result = {
        "full_prompt": _scores(full),
        "no_role_line": _scores(ablated),
        "n": len(pairs),
        "examples": [
            {
                "id": a["id"],
                "source": a["source"],
                "reference": a["reference"],
                "full_prompt_hypothesis": f["hypothesis"],
                "no_role_hypothesis": a["hypothesis"],
                "no_role_raw": a["raw_output"],
            }
            for f, a in zip(full, ablated)
        ],
    }
    with open(config.RESULTS_DIR / "a1_prompt_ablation.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)
    print("A1:", json.dumps({k: result[k] for k in ("full_prompt", "no_role_line")}, indent=2))


def experiment_a1_no_constraint() -> None:
    """Remove the output-format line but keep the translator role."""
    pairs = download_and_sample()[:10]
    ablated = _generate_rows(
        pairs,
        tag="ablation_no_output_constraint_t0.1",
        temperature=0.1,
        include_role=True,
        include_output_constraint=False,
    )
    full = [r for r in load_run(0.1) if r["id"] < 10]
    full.sort(key=lambda r: r["id"])
    ablated.sort(key=lambda r: r["id"])

    def has_extra(raw: str) -> bool:
        low = raw.lower()
        return (
            low.strip().startswith(("turkish:", "türkçe:", "translation:", "çeviri:"))
            or "\n" in raw.strip()
            or "note:" in low
            or "açıklama:" in low
        )

    result = {
        "full_prompt": _scores(full),
        "no_output_constraint": _scores(ablated),
        "n": len(pairs),
        "n_with_extra_text": int(sum(has_extra(r["raw_output"]) for r in ablated)),
        "examples": [
            {
                "id": a["id"],
                "source": a["source"],
                "reference": a["reference"],
                "full_prompt_hypothesis": f["hypothesis"],
                "no_constraint_hypothesis": a["hypothesis"],
                "no_constraint_raw": a["raw_output"],
            }
            for f, a in zip(full, ablated)
        ],
    }
    with open(config.RESULTS_DIR / "a1_prompt_ablation_no_constraint.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)
    print("A1b:", json.dumps({k: result[k] for k in ("full_prompt", "no_output_constraint", "n_with_extra_text")}, indent=2))


def experiment_c2_repeats() -> None:
    pairs = [p for p in download_and_sample() if p["id"] in (0, 10, 20, 30, 40)]
    rows = []
    for seed in (42, 43, 44):
        rows.extend(
            _generate_rows(
                pairs,
                tag=f"repeats_t1.2_seed{seed}",
                temperature=1.2,
                seed=seed,
            )
        )
    df = pd.DataFrame(rows)
    # Exact-string repetition rate within each sentence across seeds.
    exact = df.groupby("id")["hypothesis"].nunique()
    pairwise = []
    for sid, g in df.groupby("id"):
        hyps = g["hypothesis"].tolist()
        for i in range(len(hyps)):
            for j in range(i + 1, len(hyps)):
                b = sacrebleu.sentence_bleu(hyps[i], [hyps[j]], use_effective_order=True)
                c = sacrebleu.sentence_chrf(hyps[i], [hyps[j]])
                pairwise.append(
                    {
                        "id": int(sid),
                        "pair": f"{i}-{j}",
                        "pair_bleu": float(b.score),
                        "pair_chrf": float(c.score),
                        "same_string": hyps[i] == hyps[j],
                    }
                )
    result = {
        "n_sentences": int(df["id"].nunique()),
        "n_generations": int(len(df)),
        "sentences_with_repeated_string": int((exact == 1).sum()),
        "mean_distinct_hypotheses_per_sentence": float(exact.mean()),
        "pairwise_exact_match_rate": float(np.mean([p["same_string"] for p in pairwise])),
        "mean_pairwise_bleu": float(np.mean([p["pair_bleu"] for p in pairwise])),
        "mean_pairwise_chrf": float(np.mean([p["pair_chrf"] for p in pairwise])),
        "details": pairwise,
    }
    with open(config.RESULTS_DIR / "c2_repeatability.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)
    print("C2:", json.dumps({k: v for k, v in result.items() if k != "details"}, indent=2))


def experiment_g1_model_size() -> None:
    pairs = download_and_sample()[:20]
    small = _generate_rows(
        pairs,
        tag="model_qwen2.5_3b_t0.7",
        model="qwen2.5:3b",
        temperature=0.7,
    )
    big = [r for r in load_run(0.7) if r["id"] < 20]
    big.sort(key=lambda r: r["id"])
    small.sort(key=lambda r: r["id"])
    result = {
        "n": len(pairs),
        "qwen3.5_9b": {
            **_scores(big),
            "seconds_per_sentence": float(np.mean([r["seconds"] for r in big])),
        },
        "qwen2.5_3b": {
            **_scores(small),
            "seconds_per_sentence": float(np.mean([r["seconds"] for r in small])),
        },
        "examples": [
            {
                "id": b["id"],
                "source": b["source"],
                "reference": b["reference"],
                "qwen35_9b": b["hypothesis"],
                "qwen25_3b": s["hypothesis"],
            }
            for b, s in zip(big, small)
        ],
    }
    with open(config.RESULTS_DIR / "g1_model_size.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)
    print("G1:", json.dumps({k: result[k] for k in ("qwen3.5_9b", "qwen2.5_3b")}, indent=2))


def _raw_token_count(text: str) -> int:
    """Count Qwen tokens for ``text`` through Ollama's prompt_eval_count.

    ``/api/generate`` cannot be used with this multimodal model on an 8 GB GPU
    (it tries to load the vision projector on the CPU and runs out of memory),
    so we use the chat endpoint with the same fixed system prompt for every text
    and subtract the constant prompt overhead measured on a one-token string.
    """
    messages = [
        {"role": "system", "content": config.SYSTEM_PROMPT},
        {"role": "user", "content": text},
    ]
    payload = {
        "model": config.MODEL,
        "messages": messages,
        "stream": False,
        "think": False,
        "options": {
            "num_predict": 1,
            "num_ctx": config.GENERATION_OPTIONS["num_ctx"],
            "temperature": 0.0,
            "seed": 42,
        },
    }
    response = requests.post(config.OLLAMA_URL, json=payload, timeout=config.REQUEST_TIMEOUT)
    response.raise_for_status()
    return int(response.json().get("prompt_eval_count", 0))


def _text_token_count(text: str, baseline: int) -> int:
    """Approximate text-only token count by removing the constant prompt overhead."""
    return max(1, _raw_token_count(text) - baseline + 1)


def experiment_e1_tokens() -> None:
    pairs = download_and_sample()[:20]
    rows = load_run(0.1)[:20]
    baseline = _raw_token_count("x")
    records = []
    for pair, row in zip(pairs, rows):
        records.append(
            {
                "id": pair["id"],
                "english_tokens": _text_token_count(pair["source"], baseline),
                "turkish_reference_tokens": _text_token_count(pair["reference"], baseline),
                "turkish_hypothesis_tokens": _text_token_count(row["hypothesis"], baseline),
                "english_words": len(pair["source"].split()),
                "turkish_reference_words": len(pair["reference"].split()),
            }
        )
    df = pd.DataFrame(records)
    summary = {
        "n": len(df),
        "mean_english_tokens": float(df["english_tokens"].mean()),
        "mean_turkish_reference_tokens": float(df["turkish_reference_tokens"].mean()),
        "mean_turkish_hypothesis_tokens": float(df["turkish_hypothesis_tokens"].mean()),
        "turkish_reference_to_english_token_ratio": float(
            df["turkish_reference_tokens"].mean() / df["english_tokens"].mean()
        ),
        "turkish_reference_to_english_word_ratio": float(
            df["turkish_reference_words"].mean() / df["english_words"].mean()
        ),
    }
    df.to_csv(config.RESULTS_DIR / "e1_token_counts.csv", index=False)
    with open(config.RESULTS_DIR / "e1_token_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print("E1:", json.dumps(summary, indent=2))


FEW_SHOT_SYSTEM = (
    "You are a professional English-to-Turkish translator. "
    "Translate the user's English sentence into fluent, natural Turkish. "
    "Preserve the meaning exactly. Output only the Turkish translation, with no "
    "explanations, notes, or quotation marks.\n\n"
    "Examples:\n"
    "English: The weather is nice today.\n"
    "Turkish: Bugün hava güzel.\n\n"
    "English: She bought a new book yesterday.\n"
    "Turkish: Dün yeni bir kitap aldı.\n\n"
    "English: The meeting starts at nine.\n"
    "Turkish: Toplantı dokuzda başlıyor."
)


def experiment_f1_few_shot() -> None:
    pairs = download_and_sample()[:20]
    few = _generate_rows(
        pairs,
        tag="fewshot_3examples_t0.7",
        temperature=0.7,
        system_prompt=FEW_SHOT_SYSTEM,
    )
    zero = [r for r in load_run(0.7) if r["id"] < 20]
    zero.sort(key=lambda r: r["id"])
    few.sort(key=lambda r: r["id"])
    result = {
        "n": len(pairs),
        "zero_shot": _scores(zero),
        "few_shot": _scores(few),
        "examples": [
            {
                "id": z["id"],
                "source": z["source"],
                "reference": z["reference"],
                "zero_shot": z["hypothesis"],
                "few_shot": f["hypothesis"],
            }
            for z, f in zip(zero, few)
        ],
    }
    with open(config.RESULTS_DIR / "f1_few_shot.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)
    print("F1:", json.dumps({k: result[k] for k in ("zero_shot", "few_shot")}, indent=2))


EXPERIMENTS = {
    "a1": experiment_a1_no_role,
    "a1b": experiment_a1_no_constraint,
    "c2": experiment_c2_repeats,
    "e1": experiment_e1_tokens,
    "f1": experiment_f1_few_shot,
    "g1": experiment_g1_model_size,
}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("choices", nargs="+", choices=EXPERIMENTS)
    args = parser.parse_args()
    for choice in args.choices:
        print(f"\n=== {choice.upper()} ===")
        EXPERIMENTS[choice]()
