"""Run the complete main pipeline (data -> translations -> metrics -> figures)."""

from src.analysis import (
    build_disagreement_candidates,
    length_statistics,
    reference_sensitivity,
    suffix_examples,
)
from src.data_prep import download_and_sample
from src.metadata import build_metadata
from src.metrics import run_all
from src.plotting import make_temperature_plot
from src.translate import translate_all


def main() -> None:
    download_and_sample()
    translate_all()
    run_all()
    length_statistics()
    build_disagreement_candidates()
    suffix_examples()
    reference_sensitivity()
    make_temperature_plot()
    build_metadata()
    print("\nMain pipeline complete. See results/ and report/.")


if __name__ == "__main__":
    main()
