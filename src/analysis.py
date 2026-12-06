"""Descriptive analysis: length/token statistics and disagreement candidates."""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from . import config
from .metrics import corpus_scores


def length_statistics() -> dict:
    pairs = pd.read_json(config.PAIRS_FILE, lines=True)
    all_sent = pd.read_csv(config.RESULTS_DIR / "sentence_metrics_all.csv")

    src_words = pairs["source"].str.split().str.len()
    ref_words = pairs["reference"].str.split().str.len()
    src_chars = pairs["source"].str.len()
    ref_chars = pairs["reference"].str.len()

    stats = {
        "n_pairs": int(len(pairs)),
        "english_words_per_sentence": float(src_words.mean()),
        "turkish_reference_words_per_sentence": float(ref_words.mean()),
        "turkish_reference_to_english_word_ratio": float(ref_words.mean() / src_words.mean()),
        "english_chars_per_sentence": float(src_chars.mean()),
        "turkish_reference_chars_per_sentence": float(ref_chars.mean()),
        "turkish_reference_to_english_char_ratio": float(ref_chars.mean() / src_chars.mean()),
        "english_type_token_ratio": float(
            len(set(" ".join(pairs["source"]).split())) / src_words.sum()
        ),
        "turkish_reference_type_token_ratio": float(
            len(set(" ".join(pairs["reference"]).split())) / ref_words.sum()
        ),
        "per_temperature": {},
    }
    for t, g in all_sent.groupby("temperature"):
        stats["per_temperature"][f"{t:.1f}"] = {
            "mean_hypothesis_words": float(g["hyp_words"].mean()),
            "mean_reference_words": float(g["ref_words"].mean()),
            "mean_hypothesis_chars": float(g["hyp_chars"].mean()),
            "mean_reference_chars": float(g["ref_chars"].mean()),
            "hypothesis_to_reference_word_ratio": float(g["hyp_words"].mean() / g["ref_words"].mean()),
            "mean_sentence_bleu": float(g["bleu"].mean()),
            "mean_sentence_chrf": float(g["chrf"].mean()),
            "mean_sentence_meteor": float(g["meteor"].mean()),
        }

    with open(config.RESULTS_DIR / "length_statistics.json", "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2, ensure_ascii=False)
    return stats


def build_disagreement_candidates() -> pd.DataFrame:
    """Rank sentences by metric disagreement and by likely translation errors.

    The final five examples in the report are selected manually from these
    candidates; the automatic ranking is only a starting point.
    """
    df = pd.read_csv(config.RESULTS_DIR / "sentence_metrics_all.csv")
    df["chrf_minus_bleu"] = df["chrf"] - df["bleu"]
    df["meteor_minus_bleu"] = df["meteor"] * 100 - df["bleu"]
    df["len_ratio"] = df["hyp_words"] / df["ref_words"].clip(lower=1)
    df["source_numbers"] = df["source"].map(
        lambda s: tuple(re.findall(r"\d+(?:[.,]\d+)?", s))
    )
    df["hyp_numbers"] = df["hypothesis"].map(
        lambda s: tuple(re.findall(r"\d+(?:[.,]\d+)?", s))
    )
    df["new_numbers"] = df.apply(
        lambda r: len(set(r["hyp_numbers"]) - set(r["source_numbers"])), axis=1
    )

    df.sort_values("chrf_minus_bleu", ascending=False).head(40).to_csv(
        config.RESULTS_DIR / "candidates_high_chrf_low_bleu.csv", index=False, encoding="utf-8"
    )
    df.sort_values("chrf_minus_bleu", ascending=True).head(40).to_csv(
        config.RESULTS_DIR / "candidates_high_bleu_low_chrf.csv", index=False, encoding="utf-8"
    )
    df.sort_values(["new_numbers", "len_ratio"], ascending=False).head(40).to_csv(
        config.RESULTS_DIR / "candidates_added_information.csv", index=False, encoding="utf-8"
    )
    df.sort_values("len_ratio", ascending=True).head(40).to_csv(
        config.RESULTS_DIR / "candidates_omissions.csv", index=False, encoding="utf-8"
    )
    df.to_csv(config.RESULTS_DIR / "sentence_metrics_with_diffs.csv", index=False, encoding="utf-8")
    return df


def reference_sensitivity() -> dict:
    """Score the same hypotheses against a different 'reference'.

    We do not have a second human reference, so we use the T=0.7 model output as
    a stand-in for 'another translator'.  The point is methodological: scores are
    conditional on the reference, not absolute properties of a translation.
    """
    all_sent = pd.read_csv(config.RESULTS_DIR / "sentence_metrics_all.csv")
    result = {}
    for t in config.TEMPERATURES:
        hyp = all_sent[all_sent["temperature"] == t].sort_values("id")["hypothesis"].tolist()
        human = all_sent[all_sent["temperature"] == t].sort_values("id")["reference"].tolist()
        alt = all_sent[all_sent["temperature"] == 0.7].sort_values("id")["hypothesis"].tolist()
        human_scores = corpus_scores(hyp, human)
        alt_scores = corpus_scores(hyp, alt)
        result[f"{t:.1f}"] = {
            "against_human_reference": {
                "bleu": human_scores["bleu"],
                "chrf": human_scores["chrf"],
                "meteor": human_scores["meteor"],
            },
            "against_t0.7_model_output_as_reference": {
                "bleu": alt_scores["bleu"],
                "chrf": alt_scores["chrf"],
                "meteor": alt_scores["meteor"],
            },
        }
    with open(config.RESULTS_DIR / "reference_sensitivity.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    return result


def suffix_examples() -> pd.DataFrame:
    """Find pairs where a Turkish word shares a long prefix but differs in suffix.

    These are useful for explaining why word-level BLEU can be harsh while
    character-level chrF stays relatively high.
    """
    df = pd.read_csv(config.RESULTS_DIR / "sentence_metrics_all.csv")
    rows = []
    for _, r in df.iterrows():
        ref_words = r["reference"].split()
        hyp_words = r["hypothesis"].split()
        best = None
        for rw in ref_words:
            for hw in hyp_words:
                m = 0
                for a, b in zip(rw.lower(), hw.lower()):
                    if a != b:
                        break
                    m += 1
                if m >= 5 and rw.lower() != hw.lower():
                    score = (m, rw, hw)
                    if best is None or score > best:
                        best = score
        if best:
            rows.append(
                {
                    "id": r["id"],
                    "temperature": r["temperature"],
                    "source": r["source"],
                    "reference": r["reference"],
                    "hypothesis": r["hypothesis"],
                    "shared_prefix_len": best[0],
                    "reference_word": best[1],
                    "hypothesis_word": best[2],
                    "bleu": r["bleu"],
                    "chrf": r["chrf"],
                }
            )
    out = pd.DataFrame(rows)
    out.to_csv(config.RESULTS_DIR / "suffix_candidates.csv", index=False, encoding="utf-8")
    return out


if __name__ == "__main__":
    stats = length_statistics()
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    build_disagreement_candidates()
    suffix_examples()
    reference_sensitivity()
    print("Saved analysis CSVs.")
