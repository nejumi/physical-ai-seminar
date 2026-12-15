"""Create the one-update seminar profile from the pinned ART-Embodied recipes."""

import sys
import uuid
from pathlib import Path
import yaml
from art_embodied.config import EmbodiedExperimentConfig

root = Path.cwd()
recipes = root / "examples/embodied"
long = yaml.safe_load(
    (recipes / "pi05_libero_long_flow_sde_grpo_rlinf_reference_1024.yaml").read_text()
)
small = yaml.safe_load(
    (recipes / "pi05_libero_object_flow_sde_grpo_single_gpu.yaml").read_text()
)
# Keep the LIBERO-Long SFT policy, preprocessing, horizon and K4/noise-0.5 sampler.
# Take the sequential, single-device execution schedule from the upstream example.
long["runtime"] = small["runtime"]
long["training"] = small["training"]
long["training"].update(updates=1, optimizer_steps_per_update=1, microbatch_size=1)
long["rollout"].update(
    groups_per_update=1,
    epochs_per_update=1,
    workers=1,
    minimum_completed_attempts_per_group=4,
)
long["algorithm"].update(
    group_size=4,
    pad_fixed_horizon_examples=False,
    logprob_microbatch_size=1,
    train_logprob_microbatch_size=1,
    skip_optimizer_step_without_policy_gradient_signal=True,
)
long["environment"]["kwargs"]["reset_schedule"] = small["environment"]["kwargs"][
    "reset_schedule"
]
# Only rollout, group-relative scoring and one update are part of the short exercise.
long["evaluation"].update(
    enabled=False, evaluate_before_training=False, pre_training_success_gate=None
)
run_id = "pi05-long-" + uuid.uuid4().hex[:10]
out = root / "seminar-runs" / run_id
out.mkdir(parents=True)
long["experiment"].update(project="physical-ai-seminar", run=run_id)
long["storage"].update(
    output_dir=str(out),
    retain_checkpoint_updates=[1],
    keep_last_checkpoints=1,
    save_training_state=False,
    resume_from_checkpoint=None,
)
long["observability"] = small["observability"]
online = len(sys.argv) > 1 and sys.argv[1] == "online"
long["observability"]["wandb"].update(
    enabled=online,
    mode="online" if online else "disabled",
    project="physical-ai-seminar",
    group="libero-long-one-update",
    log_model_artifacts=False,
    log_input_model_artifact=False,
    log_evaluation_artifacts=False,
    log_evaluation_table=False,
)
long["observability"]["weave"]["enabled"] = False
long["observability"].update(videos_per_update=1, videos_per_evaluation=0)
config_path = out / "one-update.yaml"
config_path.write_text(yaml.safe_dump(long, sort_keys=False))
checked = EmbodiedExperimentConfig.from_yaml(config_path)
assert checked.environment.task == "libero_10"
assert (
    checked.algorithm.group_size
    * checked.rollout.groups_per_update
    * checked.rollout.epochs_per_update
    == 4
)
assert checked.training.updates == checked.training.optimizer_steps_per_update == 1
print(config_path)
