"""Corpus- and sentence-level evaluation with BLEU, chrF and METEOR.

Reported settings
-----------------
BLEU  : sacrebleu 2.6.0, 13a tokenizer, case-sensitive, exp smoothing, 1 reference.
chrF  : sacrebleu 2.6.0, chrF2, char_order=6, word_order=0, beta=2,
        remove_whitespace=True, 1 reference.
METEOR: NLTK 3.10.4, corpus METEOR = standard mean of sentence-level METEOR
        scores, alpha=0.9, beta=3.0, gamma=0.5, lowercased preprocessing,
        English WordNet/Porter stemmer (the only implementation shipped with NLTK).

METEOR is defined per sentence, and the standard corpus-level METEOR is the
average of those sentence scores (a macro-average).  NLTK exposes only the
sentence-level function, so we apply this standard aggregation explicitly.
Unlike BLEU/chrF, we do not pool all sentences into one segment; that would be a
different, non-standard quantity.
"""

from __future__ import annotations

import json
import random
import statistics
from pathlib import Path

import nltk
import numpy as np
import pandas as pd
import sacrebleu
from nltk import word_tokenize
from nltk.translate.meteor_score import meteor_score
from tqdm import tqdm

from . import config
from .translate import load_run

# Make sure the required NLTK resources exist even on a fresh machine.
for _resource in ("punkt", "punkt_tab", "wordnet", "omw-1.4"):
    try:
        nltk.data.find(
            {
                "punkt": "tokenizers/punkt",
                "punkt_tab": "tokenizers/punkt_tab",
                "wordnet": "corpora/wordnet",
                "omw-1.4": "corpora/omw-1.4",
            }[_resource]
        )
    except LookupError:
        nltk.download(_resource, quiet=True)


def _tokens(text: str) -> list[str]:
    return word_tokenize(text, language="english")


def sentence_meteor(hypothesis: str, reference: str) -> float:
    return float(
        meteor_score(
            [_tokens(reference)],
            _tokens(hypothesis),
            alpha=config.METEOR_ALPHA,
            beta=config.METEOR_BETA,
            gamma=config.METEOR_GAMMA,
        )
    )


def corpus_scores(hypotheses: list[str], references: list[str]) -> dict:
    bleu = sacrebleu.corpus_bleu(
        hypotheses,
        [references],
        tokenize=config.BLEU_TOKENIZER,
        lowercase=False,
        smooth_method="exp",
        use_effective_order=False,
    )
    chrf = sacrebleu.corpus_chrf(
        hypotheses,
        [references],
        char_order=config.CHRF_CHAR_ORDER,
        word_order=config.CHRF_WORD_ORDER,
        beta=config.CHRF_BETA,
        remove_whitespace=True,
        eps_smoothing=False,
    )
    meteors = [sentence_meteor(h, r) for h, r in zip(hypotheses, references)]
    return {
        "bleu": float(bleu.score),
        "bleu_precisions": bleu.precisions,
        "bleu_bp": float(bleu.bp),
        "bleu_sys_len": int(bleu.sys_len),
        "bleu_ref_len": int(bleu.ref_len),
        "chrf": float(chrf.score),
        "meteor": float(statistics.mean(meteors)),
    }


def evaluate_temperature(temperature: float, rows: list[dict] | None = None) -> tuple[dict, pd.DataFrame]:
    rows = rows or load_run(temperature)
    hyps = [r["hypothesis"] for r in rows]
    refs = [r["reference"] for r in rows]

    scores = corpus_scores(hyps, refs)
    per_sentence = []
    for r in rows:
        hyp, ref = r["hypothesis"], r["reference"]
        sb = sacrebleu.sentence_bleu(
            hyp,
            [ref],
            tokenize=config.BLEU_TOKENIZER,
            smooth_method="exp",
            use_effective_order=True,
        )
        sc = sacrebleu.sentence_chrf(
            hyp,
            [ref],
            char_order=config.CHRF_CHAR_ORDER,
            word_order=config.CHRF_WORD_ORDER,
            beta=config.CHRF_BETA,
        )
        per_sentence.append(
            {
                "id": r["id"],
                "wmt16_index": r["wmt16_index"],
                "temperature": temperature,
                "source": r["source"],
                "reference": ref,
                "hypothesis": hyp,
                "bleu": float(sb.score),
                "chrf": float(sc.score),
                "meteor": sentence_meteor(hyp, ref),
                "hyp_words": len(hyp.split()),
                "ref_words": len(ref.split()),
                "hyp_chars": len(hyp),
                "ref_chars": len(ref),
                "seconds": r["seconds"],
                "eval_count": r.get("eval_count"),
                "done_reason": r.get("done_reason"),
            }
        )
    df = pd.DataFrame(per_sentence).sort_values("id").reset_index(drop=True)
    scores["temperature"] = temperature
    scores["n"] = len(rows)
    scores["seconds_total"] = float(sum(r["seconds"] for r in rows))
    scores["seconds_per_sentence"] = float(np.mean([r["seconds"] for r in rows]))
    scores["mean_hyp_words"] = float(df["hyp_words"].mean())
    scores["mean_ref_words"] = float(df["ref_words"].mean())
    return scores, df


def bootstrap_ci(
    df: pd.DataFrame,
    rounds: int = config.BOOTSTRAP_ROUNDS,
    seed: int = 42,
    show_progress: bool = True,
) -> dict:
    """Bootstrap 95% confidence intervals for corpus BLEU/chrF and mean METEOR."""
    rng = random.Random(seed)
    hyps = df["hypothesis"].tolist()
    refs = df["reference"].tolist()
    meteors = df["meteor"].tolist()
    n = len(df)
    values = {"bleu": [], "chrf": [], "meteor": []}
    iterator = (
        tqdm(range(rounds), desc=f"bootstrap T={df['temperature'].iloc[0]:.1f}", leave=False)
        if show_progress
        else range(rounds)
    )
    for _ in iterator:
        idx = [rng.randrange(n) for _ in range(n)]
        b = sacrebleu.corpus_bleu(
            [hyps[i] for i in idx],
            [[refs[i] for i in idx]],
            tokenize=config.BLEU_TOKENIZER,
            smooth_method="exp",
        )
        c = sacrebleu.corpus_chrf(
            [hyps[i] for i in idx],
            [[refs[i] for i in idx]],
            char_order=config.CHRF_CHAR_ORDER,
            word_order=config.CHRF_WORD_ORDER,
            beta=config.CHRF_BETA,
        )
        values["bleu"].append(float(b.score))
        values["chrf"].append(float(c.score))
        values["meteor"].append(float(np.mean([meteors[i] for i in idx])))
    out = {}
    for key, vals in values.items():
        out[f"{key}_ci_low"] = float(np.percentile(vals, 2.5))
        out[f"{key}_ci_high"] = float(np.percentile(vals, 97.5))
    return out


def run_all(rounds: int = config.BOOTSTRAP_ROUNDS, show_progress: bool = True) -> pd.DataFrame:
    all_scores = []
    all_sentences = []
    for temperature in config.TEMPERATURES:
        print(f"Evaluating T={temperature:.1f}")
        scores, df = evaluate_temperature(temperature)
        scores.update(bootstrap_ci(df, rounds=rounds, show_progress=show_progress))
        all_scores.append(scores)
        all_sentences.append(df)
        df.to_csv(config.sentence_metrics_path(temperature), index=False, encoding="utf-8")
        print(
            f"  BLEU={scores['bleu']:.2f}  chrF={scores['chrf']:.2f}  "
            f"METEOR={scores['meteor']:.3f}  ({scores['seconds_per_sentence']:.2f}s/sent)"
        )

    corpus = pd.DataFrame(all_scores).sort_values("temperature").reset_index(drop=True)
    corpus.to_csv(config.CORPUS_METRICS_FILE, index=False, encoding="utf-8")
    pd.concat(all_sentences, ignore_index=True).to_csv(
        config.RESULTS_DIR / "sentence_metrics_all.csv", index=False, encoding="utf-8"
    )

    signatures = {
        "sacrebleu_version": sacrebleu.__version__,
        "nltk_version": nltk.__version__,
        "bleu_signature": (
            f"nrefs:1|case:mixed|eff:no|tok:{config.BLEU_TOKENIZER}|"
            f"smooth:exp|version:{sacrebleu.__version__}"
        ),
        "chrf_signature": (
            f"chrF{config.CHRF_BETA}|nrefs:1|case:mixed|eff:yes|nc:{config.CHRF_CHAR_ORDER}|"
            f"nw:{config.CHRF_WORD_ORDER}|space:no|version:{sacrebleu.__version__}"
        ),
        "meteor": {
            "implementation": "nltk.translate.meteor_score.meteor_score",
            "aggregation": "corpus METEOR = standard mean of sentence-level METEOR scores",
            "level": "corpus (macro-average)",
            "alpha": config.METEOR_ALPHA,
            "beta": config.METEOR_BETA,
            "gamma": config.METEOR_GAMMA,
            "preprocess": "lowercase (NLTK default)",
            "wordnet": "English WordNet 3.0 + English Porter stemmer (NLTK default)",
        },
    }
    with open(config.RESULTS_DIR / "metric_signatures.json", "w", encoding="utf-8") as fh:
        json.dump(signatures, fh, indent=2)
    print(f"Saved {config.CORPUS_METRICS_FILE}")
    return corpus


if __name__ == "__main__":
    run_all()
