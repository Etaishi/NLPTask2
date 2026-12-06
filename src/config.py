"""Central configuration for the EN->TR translation / temperature study.

Everything that affects reproducibility is declared here and is also written
to ``results/run_metadata.json`` by the pipeline.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
RESULTS_DIR = ROOT / "results"
REPORT_DIR = ROOT / "report"
FIGURE_DIR = RESULTS_DIR / "figures"

for _d in (DATA_DIR, OUTPUT_DIR, RESULTS_DIR, REPORT_DIR, FIGURE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
# WMT16 English->Turkish news translation test set, downloaded by sacrebleu.
# We draw a fixed random sample so that the experiment is small enough to run
# on a laptop while still satisfying the >=100 pairs requirement.
DATASET_NAME = "wmt16"
LANGPAIR = "en-tr"
SAMPLE_SIZE = 100
SAMPLE_SEED = 42

SOURCE_FILE = DATA_DIR / "source.en"
REFERENCE_FILE = DATA_DIR / "reference.tr"
METADATA_FILE = DATA_DIR / "sample_metadata.csv"
PAIRS_FILE = DATA_DIR / "pairs.jsonl"

# ---------------------------------------------------------------------------
# Model / Ollama
# ---------------------------------------------------------------------------
OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "qwen3.5:9b"          # 9.0B params, Q4_K_M, thinking disabled
MODEL_QUANTIZATION = "Q4_K_M"
OLLAMA_VERSION = "0.40.19"
THINK = False                 # qwen3.5 supports a thinking mode; disabled for translation

TEMPERATURES = [0.1, 0.7, 1.2]

# All non-temperature options stay identical across runs.
GENERATION_OPTIONS = {
    "seed": 42,
    "num_ctx": 2048,
    "num_predict": 256,
    "top_p": 0.9,
    "top_k": 40,
    "repeat_penalty": 1.1,
    "presence_penalty": 1.5,
    "frequency_penalty": 0.0,
}

REQUEST_TIMEOUT = 600
MAX_RETRIES = 3

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------
ROLE_PROMPT = (
    "You are a professional English-to-Turkish translator. "
    "Translate the user's English sentence into fluent, natural Turkish. "
    "Preserve the meaning exactly."
)
OUTPUT_CONSTRAINT = (
    "Output only the Turkish translation, with no explanations, notes, or "
    "quotation marks."
)
SYSTEM_PROMPT = ROLE_PROMPT + " " + OUTPUT_CONSTRAINT


def build_messages(
    sentence: str,
    include_output_constraint: bool = True,
    include_role: bool = True,
) -> list[dict]:
    """Build the chat messages for one translation request.

    This is the single place where the prompt is assembled.  The two flags exist
    only for the defense experiment that removes one prompt line at a time.
    """
    parts = []
    if include_role:
        parts.append(ROLE_PROMPT)
    if include_output_constraint:
        parts.append(OUTPUT_CONSTRAINT)
    system = " ".join(parts) if parts else "You are a helpful assistant."
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": sentence.strip()},
    ]


def output_path(temperature: float) -> Path:
    return OUTPUT_DIR / f"translations_t{temperature:.1f}.jsonl"


def sentence_metrics_path(temperature: float) -> Path:
    return RESULTS_DIR / f"sentence_metrics_t{temperature:.1f}.csv"


# ---------------------------------------------------------------------------
# Metric settings
# ---------------------------------------------------------------------------
BLEU_TOKENIZER = "13a"
CHRF_CHAR_ORDER = 6
CHRF_WORD_ORDER = 0
CHRF_BETA = 2
METEOR_ALPHA = 0.9
METEOR_BETA = 3.0
METEOR_GAMMA = 0.5
BOOTSTRAP_ROUNDS = 1000

RUN_METADATA_FILE = RESULTS_DIR / "run_metadata.json"
CORPUS_METRICS_FILE = RESULTS_DIR / "corpus_metrics.csv"
