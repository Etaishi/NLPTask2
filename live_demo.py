"""Interactive demo used in the video: translate sentences at chosen temperatures.

Examples
--------
# Five dataset sentences at two temperatures (metrics computed live)
python live_demo.py --ids 0 1 2 3 4 --temps 0.1 0.7

# A disagreement example
python live_demo.py --ids 4 --temps 0.7

# Three new sentences (no reference, so only the translations are printed)
python live_demo.py --new "It's raining cats and dogs." --new "The transformer model uses multi-head self-attention." --new "He killed two birds with one stone." --temps 0.1 0.7
"""

from __future__ import annotations

import argparse
import json

import sacrebleu

from src import config
from src.data_prep import download_and_sample
from src.metrics import sentence_meteor
from src.translate import _chat, clean_translation


def translate(sentence: str, temperature: float) -> str:
    response = _chat(config.build_messages(sentence), temperature)
    return clean_translation(response.get("message", {}).get("content", ""))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ids", nargs="*", type=int, default=[])
    parser.add_argument("--new", action="append", default=[])
    parser.add_argument("--temps", nargs="+", type=float, default=[0.1, 0.7])
    args = parser.parse_args()

    pairs = {p["id"]: p for p in download_and_sample()}
    items = []
    for sid in args.ids:
        p = pairs[sid]
        items.append(
            {
                "label": f"dataset id={sid}",
                "source": p["source"],
                "reference": p["reference"],
            }
        )
    for sentence in args.new:
        items.append({"label": "new sentence", "source": sentence, "reference": None})

    for item in items:
        print("\n" + "=" * 100)
        print(f"[{item['label']}]")
        print("SOURCE   :", item["source"])
        if item["reference"]:
            print("REFERENCE:", item["reference"])
        for temperature in args.temps:
            hypothesis = translate(item["source"], temperature)
            line = f"T={temperature:.1f} | {hypothesis}"
            if item["reference"]:
                bleu = sacrebleu.sentence_bleu(
                    hypothesis,
                    [item["reference"]],
                    tokenize=config.BLEU_TOKENIZER,
                    use_effective_order=True,
                ).score
                chrf = sacrebleu.sentence_chrf(
                    hypothesis,
                    [item["reference"]],
                    char_order=config.CHRF_CHAR_ORDER,
                    word_order=config.CHRF_WORD_ORDER,
                    beta=config.CHRF_BETA,
                ).score
                meteor = sentence_meteor(hypothesis, item["reference"])
                line += f"\n           BLEU={bleu:.1f}  chrF={chrf:.1f}  METEOR={meteor:.3f}"
            print(line)
    print()


if __name__ == "__main__":
    main()
