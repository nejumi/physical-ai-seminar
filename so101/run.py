"""Closed-loop pen placement with native GR00T-N1.7 and ART Flow-SDE sampling."""

from pathlib import Path
import argparse, json, time
import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from art_embodied.policies.gr00t_n1d7 import GR00TN17FlowPolicy
from art_embodied.policies.flow_sde import FlowSDESchedule
from so101_vla_env import JointCalibration, SO101VLAEnvironment

TASK = "Grab the pen and place it in the cup"
HORIZON = 8


def load(path):
    policy = GR00TN17FlowPolicy(
        model_id=str(path.resolve()),
        revision=None,
        checkpoint_subfolder=".",
        device="cuda:0",
        embodiment_tag="NEW_EMBODIMENT",
        execution_horizon=HORIZON,
        processor_action_horizon=16,
        model_action_horizon=40,
        action_dim=6,
        action_components=(("single_arm", 5, True, 0), ("gripper", 1, True, 1)),
        schedule=FlowSDESchedule(
            4, 0.5, noise_time="zero", deterministic_sampler="native_euler"
        ),
        disable_dropout=True,
    )
    policy.load()
    policy.model.requires_grad_(False)
    targets = r".*action_head\.model\..*attn.*(?:to_q|to_v)$"
    config = LoraConfig(r=8, lora_alpha=8, lora_dropout=0.0, target_modules=targets)
    policy.model = get_peft_model(policy.model, config)
    policy.model.eval()
    trainable = [p for p in policy.parameters() if p.requires_grad]
    for p in trainable:
        p.data = p.data.float()
    print(
        "Native N1.7 loaded. Adapter parameters:",
        sum(p.numel() for p in trainable),
        flush=True,
    )
    return policy, trainable


@torch.no_grad()
def episode(env, policy, scene_seed, noise_seed, training, movie=None):
    import imageio.v2 as io

    torch.manual_seed(noise_seed)
    obs, _ = env.reset(seed=scene_seed)
    log = []
    writer = (
        io.get_writer(str(movie), fps=env.control_hz, macro_block_size=1)
        if movie
        else None
    )
    if writer:
        writer.append_data(env.render())
        env.frame_sink = writer.append_data
    try:
        for k in range(env.max_chunks):
            native = {
                "video": {
                    key: value[None, None] for key, value in obs["video"].items()
                },
                "state": {
                    key: value[None, None] for key, value in obs["state"].items()
                },
                "language": {policy.native_policy.language_key: [[TASK]]},
            }
            if training:
                inputs = policy.prepare_flow_inputs(native)
                record = policy.sample_flow_sde(
                    inputs, selected_index=torch.randint(4, ()).item()
                )
                if env.reference is None:
                    action = policy.decode_action_transforms(record.actions, native)
                else:
                    normalized = record.actions[0, :HORIZON, :6].float().cpu().numpy()
                log.append(record.cpu())
            elif env.reference is None:
                action = policy.predict_native_action_chunk(native)
            else:
                batch = policy._collate_native_input(native)
                normalized = (
                    policy.model.get_action(**batch)["action_pred"][0, :HORIZON, :6]
                    .float()
                    .cpu()
                    .numpy()
                )
            if env.reference is None:
                command = np.concatenate(
                    [action["single_arm"][0], action["gripper"][0]], axis=-1
                )[:HORIZON]
            else:
                indices = np.minimum(
                    k * HORIZON + np.arange(HORIZON), len(env.reference) - 1
                )
                # One fixed training demonstration for every layout. No object pose or evaluation seed enters the controller.
                command = env.reference[indices] + np.tanh(normalized) * np.array(
                    [0.055, 0.045, 0.045, 0.060, 0.080, 0.040]
                )
            obs, reward, done, _, info = env.step(command)
            if done:
                break
    finally:
        env.frame_sink = None
        if writer:
            writer.close()
    return {
        "seed": scene_seed,
        "reward": float(reward),
        "success": bool(info["success"]),
        "peak_lift_m": float(info["peak_lift_m"]),
        "min_grasp_distance_m": float(env.nearest_grasp),
    }, log


def update(policy, params, optimizer, group):
    rewards = torch.tensor([row["reward"] for row, _ in group], dtype=torch.float32)
    adv = (rewards - rewards.mean()) / rewards.std().clamp_min(1e-6)
    if rewards.std().item() < 1e-6:
        return {"grad_norm": 0.0, "group_std": 0.0}
    optimizer.zero_grad(set_to_none=True)
    for (_, records), weight in zip(group, adv):
        for record in records:
            record = record.to("cuda:0")
            scores = policy.flow_sde_logprobs(record).float()
            old = record.transition.old_logprobs[:, :HORIZON, :6].float()
            ratio = torch.exp((scores - old).clamp(-12, 12))
            loss = -torch.minimum(
                ratio * weight.item(), ratio.clamp(0.8, 1.2) * weight.item()
            ).mean() / (len(group) * len(records))
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite objective")
            loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    optimizer.step()
    return {"grad_norm": float(norm), "group_std": float(rewards.std())}


def main():
    global HORIZON
    p = argparse.ArgumentParser()
    for name in ("checkpoint", "calibration", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    for name, default in [("updates", 1), ("group", 4), ("eval", 4), ("chunks", 16)]:
        p.add_argument("--" + name, type=int, default=default)
    p.add_argument("--horizon", type=int, choices=(4, 8, 16), default=8)
    p.add_argument("--adapter", type=Path)
    p.add_argument(
        "--reference",
        type=Path,
        help="Use a fixed demonstrated trajectory as an action prior",
    )
    p.add_argument("--eval-start", type=int, default=60000)
    p.add_argument("--eval-noise-start", type=int, default=90000)
    p.add_argument("--eval-every", type=int, default=1)
    p.add_argument("--learning-rate", type=float, default=5e-5)
    p.add_argument("--all-videos", action="store_true")
    args = p.parse_args()
    HORIZON = args.horizon
    if args.group < 2 or args.eval < 1 or args.chunks < 1 or args.updates < 0:
        raise ValueError("Invalid rollout sizes")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(1215)
    policy, params = load(args.checkpoint)
    if args.adapter:
        from peft.utils.save_and_load import (
            load_peft_weights,
            set_peft_model_state_dict,
        )

        set_peft_model_state_dict(
            policy.model, load_peft_weights(str(args.adapter), device="cpu")
        )
    optimizer = torch.optim.AdamW(params, lr=args.learning_rate)
    calibration = JointCalibration.load(args.calibration)
    if not (
        np.array_equal(calibration.scale, np.ones(6))
        and np.array_equal(calibration.offset, np.zeros(6))
    ):
        raise ValueError("This simulation checkpoint uses radians for all six axes")
    env = SO101VLAEnvironment(
        calibration=calibration,
        cameras={"webcam": "front_overhead"},
        chunk_size=HORIZON,
        max_chunks=args.chunks,
        control_hz=20.0,
    )
    env.reference = np.load(args.reference) if args.reference else None
    start = time.monotonic()
    rows = []

    def add(data):
        rows.append(data)
        (args.output / "metrics.json").write_text(json.dumps(rows, indent=2))
        print(data, flush=True)

    def evaluate(step):
        for idx in range(args.eval):
            result, _ = episode(
                env,
                policy,
                args.eval_start + idx,
                args.eval_noise_start + idx,
                False,
                args.output / f"eval-{step}-{idx}.mp4"
                if idx == 0 or args.all_videos
                else None,
            )
            add(dict(phase="evaluation", update=step, **result))

    try:
        evaluate(0)
        for step in range(1, args.updates + 1):
            group = []
            for j in range(args.group):
                result, records = episode(
                    env, policy, 11000 + step, 121500 + step * 100 + j, True
                )
                group.append((result, records))
                add(dict(phase="train", update=step, **result))
            before = params[-1].detach().clone()
            stats = update(policy, params, optimizer, group)
            add(
                dict(
                    phase="optimizer",
                    update=step,
                    delta=float((params[-1].detach() - before).abs().max()),
                    **stats,
                )
            )
            if step % args.eval_every == 0 or step == args.updates:
                evaluate(step)
        if args.updates:
            policy.model.save_pretrained(args.output / "adapter")
    finally:
        env.close()
    add(
        {
            "phase": "complete",
            "runtime_seconds": time.monotonic() - start,
            "peak_cuda_gib": torch.cuda.max_memory_allocated() / 2**30,
        }
    )


if __name__ == "__main__":
    main()
