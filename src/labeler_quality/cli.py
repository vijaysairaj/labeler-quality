"""Command-line interface for labeler-quality.

Provides `analyze` and `benchmark` commands.
"""
from __future__ import annotations

import json
from typing import Optional, Tuple
import click

from .utils.data_loader import load_from_json, AnnotationDataset
from .models.glad import GLAD
from .models.bias_detector import BiasDetector
from .utils.logger import ProgressLogger, configure_logging


@click.group()
def labeler_quality() -> None:
    """Detect biased annotators and measure label quality."""


@labeler_quality.command()
@click.argument("input_file", type=click.Path(exists=True))
@click.option("--output", "-o", type=click.Path(), default="bias_report.json")
@click.option("--dataset-type", type=click.Choice(["default", "rlhf", "hate_speech"]))
@click.option("--ground-truth", type=click.Path(exists=False), default=None)
def analyze(input_file: str, output: str, dataset_type: Optional[str], ground_truth: Optional[str]) -> None:
    """Analyze labeler bias in a dataset.

    Example:
        labeler-quality analyze data.json --output results/report.json
    """
    logger = ProgressLogger("labeler_quality")
    logger.log(f"Loading dataset from {input_file}")
    ds = load_from_json(input_file)
    ok, warnings = ds.validate()
    if not ok:
        logger.log(f"Validation warnings: {warnings}", level="warning")

    logger.log("Fitting GLAD model...")
    model = GLAD(ds, verbose=True)
    model.fit()

    logger.log("Detecting biased annotators...")
    detector = BiasDetector(ds, model)
    report = detector.detect()

    out = detector.export_report(format="json")
    with open(output, "w", encoding="utf-8") as fh:
        fh.write(out)
    click.echo(f"Report written to {output}")


@labeler_quality.command()
@click.option("--datasets", "-d", multiple=True, default=["sbic", "civilcomments"])
@click.option("--output", "-o", type=click.Path(), default="benchmark_results/")
def benchmark(datasets: Tuple[str, ...], output: str) -> None:
    """Run benchmark on multiple datasets.

    Example:
        labeler-quality benchmark --output results/
    """
    logger = ProgressLogger("labeler_quality")
    logger.log(f"Running benchmark on: {datasets}")
    # Placeholder: real benchmarking requires datasets and plotting
    click.echo("Benchmarking not yet implemented. See notebooks for examples.")


@labeler_quality.command()
@click.option("--output", "-o", type=click.Path(), default="data/")
def download(output: str) -> None:
    """Download public datasets (placeholder)."""
    click.echo(f"Would download datasets to {output} (not implemented).")


@labeler_quality.command()
@click.argument("input_file", type=click.Path(exists=True))
def visualize(input_file: str) -> None:
    """Generate visualizations from bias report (placeholder)."""
    click.echo(f"Would visualize {input_file} (not implemented).")


if __name__ == "__main__":
    labeler_quality()
