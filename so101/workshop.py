"""Run development rollouts separately from the matched, held-out classroom evaluation."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    for name in ("checkpoint", "calibration", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--short", action="store_true")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(exist_ok=True, parents=True)
    if any(out.iterdir()):
        raise FileExistsError(f"出力先には新しいディレクトリを指定してください。 {out}")
    cmd = [
        sys.executable,
        str(Path(__file__).with_name("run.py")),
        "--checkpoint",
        str(args.checkpoint.resolve()),
        "--calibration",
        str(args.calibration.resolve()),
        "--group",
        "4",
        "--chunks",
        "12",
    ]
    if args.reference:
        cmd.extend(["--reference", str(args.reference.resolve())])
    if args.short:
        subprocess.run(
            cmd
            + [
                "--output",
                str(out),
                "--updates",
                "1",
                "--eval",
                "4",
                "--eval-start",
                "73100",
                "--eval-noise-start",
                "86100",
                "--learning-rate",
                "0.0005",
            ],
            check=True,
        )
        return

    def run_stage(name, *options):
        directory = out / name
        subprocess.run(cmd + ["--output", str(directory), *options], check=True)
        return json.loads((directory / "metrics.json").read_text())

    holdout = [
        "--updates",
        "0",
        "--eval",
        "32",
        "--eval-start",
        "73100",
        "--eval-noise-start",
        "86100",
    ]
    before = run_stage("before", *holdout)
    training = run_stage(
        "learn",
        "--updates",
        "12",
        "--eval",
        "4",
        "--eval-every",
        "6",
        "--eval-start",
        "51000",
        "--learning-rate",
        "0.0005",
    )
    after = run_stage("after", *holdout, "--adapter", str(out / "learn/adapter"))
    rows = [row for row in before if row["phase"] == "evaluation"]
    rows.extend(row for row in training if row["phase"] in ("train", "optimizer"))
    rows.extend(dict(row, update=12) for row in after if row["phase"] == "evaluation")
    for step, name in ((0, "before"), (12, "after")):
        trials = [
            row
            for row in rows
            if row["phase"] == "evaluation" and row["update"] == step
        ]
        if [row["seed"] for row in trials] != list(range(73100, 73132)):
            raise ValueError("評価配置の対応を確認できません。")
        print(
            f"{step}更新後の投入成功数 {sum(row['success'] for row in trials)} / {len(trials)}"
        )
        shutil.copyfile(out / name / "eval-0-0.mp4", out / f"eval-{step}-0.mp4")
    (out / "metrics.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
