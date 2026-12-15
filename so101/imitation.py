"""Fine-tune the GR00T N1.7 action model on the 24 bundled SO-101 demonstrations."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from huggingface_hub import snapshot_download


def run(script, *args):
    subprocess.run([sys.executable, str(script), *map(str, args)], check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=900)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("steps must be positive")
    root = Path(__file__).resolve().parent
    destination = args.output.resolve()
    destination.mkdir(parents=True, exist_ok=False)
    os.chdir(root)
    if args.base:
        base = args.base.resolve()
    else:
        base = Path(
            snapshot_download(
                "nvidia/GR00T-N1.7-3B",
                revision="373d34e2723d928870157d07dc216a19a624b5bb",
                allow_patterns=[
                    "model-*.safetensors",
                    "model.safetensors.index.json",
                    "config.json",
                    "processor_config.json",
                    "statistics.json",
                    "embodiment_id.json",
                ],
            )
        )
    cosmos = root / "nvidia/Cosmos-Reason2-2B"
    if not cosmos.exists():
        cache = snapshot_download(
            "nvidia/Cosmos-Reason2-2B",
            revision="9ce19a195e423419c349abfc86fd07178b230561",
            allow_patterns=["*.json", "*.txt", "*.safetensors", "*.jinja", "*.model"],
        )
        cosmos.parent.mkdir(exist_ok=True)
        cosmos.symlink_to(cache, target_is_directory=True)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    with tempfile.TemporaryDirectory(dir=destination) as staging:
        dataset = Path(staging) / "train"
        initial = Path(staging) / "initial"
        run("sft/make_dataset.py", "demonstrations", dataset, "sft/meta")
        run(
            "sft/prepare_n17.py",
            "--base",
            base,
            "--output",
            initial,
            "--train-data",
            dataset,
        )
        run(
            "sft/train_titan_quality.py",
            "--base-model-path",
            initial,
            "--dataset-path",
            dataset,
            "--modality-config-path",
            root / "so101_webcam_config.py",
            "--embodiment-tag",
            "new_embodiment",
            "--num-gpus",
            1,
            "--global-batch-size",
            4,
            "--tune-diffusion-model",
            "--strict-action-padding-mask",
            "True",
            "--state-dropout-prob",
            0,
            "--max-steps",
            args.steps,
            "--save-steps",
            args.steps,
            "--save-total-limit",
            1,
            "--save-only-model",
            "--learning-rate",
            0.00015,
            "--warmup-ratio",
            0.025,
            "--dataloader-num-workers",
            2,
            "--data-loader",
            "stock",
            "--num-shards-per-epoch",
            48,
            "--episode-sampling-rate",
            1,
            "--shard-size",
            90,
            "--output-dir",
            destination / "model",
        )
    if not (destination / "model/processor/processor_config.json").is_file():
        raise RuntimeError("GR00T processor was not saved.")


if __name__ == "__main__":
    main()
