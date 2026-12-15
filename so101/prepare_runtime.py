"""Make Turing precision changes in private copies of the two policy modules."""

from pathlib import Path
import argparse, shutil

p = argparse.ArgumentParser()
for key in ("isaac", "art", "out"):
    p.add_argument("--" + key, type=Path, required=True)
args = p.parse_args()
for src, rel in [
    (args.isaac / "gr00t", "policy/gr00t_policy.py"),
    (args.art / "src/art_embodied", "policies/gr00t_n1d7.py"),
]:
    dest = args.out / src.name
    shutil.copytree(
        src, dest, ignore=shutil.ignore_patterns("__pycache__"), dirs_exist_ok=True
    )
    target = dest / rel
    text = target.read_text()
    assert "dtype=torch.bfloat16" in text
    precision = "(torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16)"
    text = text.replace("dtype=torch.bfloat16", "dtype=" + precision)
    if rel == "policy/gr00t_policy.py":
        initial = "model = AutoModel.from_pretrained(model_dir)"
        assert initial in text
        text = text.replace(
            initial,
            "model = AutoModel.from_pretrained(model_dir, low_cpu_mem_usage=True, dtype="
            + precision
            + ")",
        )
    target.write_text(text)
# Native SO-101 preprocessing pads a 16 x 6 action to 40 x 132. Match the
# NVIDIA strict padding in both stochastic collection and teacher-forced scoring.
policy_file = args.out / "art_embodied/policies/gr00t_n1d7.py"
source = policy_file.read_text()
needle = "backbone_input, action_input = model.prepare_input(raw_inputs)"
assert source.count(needle) == 1
source = source.replace(
    needle,
    needle
    + """
        if model.action_head.config.strict_action_padding_mask:
            actual = action_input.action_mask
            expected = torch.zeros_like(actual)
            expected[:, :self.processor_action_horizon, :self.action_dim] = 1
            if not torch.equal(expected, actual):
                raise ValueError("Unexpected SO-101 action mask")""",
)
policy_file.write_text(source)
bridge = args.out / "art_embodied/policies/gr00t_n1d7_flow_sde.py"
source = bridge.read_text()
marker = "        action_features = self.action_head.action_encoder("
assert source.count(marker) == 1
source = source.replace(
    marker,
    """        action_mask = torch.ones_like(state)
        if self.action_head.config.strict_action_padding_mask:
            action_mask.zero_()
            action_mask[:, :16, :self.action_dim] = 1
            state = state * action_mask
"""
    + marker,
)
source = source.replace(
    "        state_action = torch.cat",
    "        token_mask = action_mask.bool().any(dim=-1)\n        action_features = action_features * token_mask.unsqueeze(-1)\n        state_action = torch.cat",
)
source = source.replace(
    '        if bool(getattr(self.action_head.config, "use_alternate_vl_dit", False)):',
    """        if self.action_head.config.strict_action_padding_mask:
            model_kwargs["hidden_attention_mask"] = torch.cat(
                (torch.ones(state_features.shape[:2], device=state.device, dtype=torch.bool), token_mask), dim=1)
        if bool(getattr(self.action_head.config, "use_alternate_vl_dit", False)):""",
)
source = source.replace(
    "return prediction[:, -int(self.action_head.config.action_horizon) :]",
    "return prediction[:, -int(self.action_head.config.action_horizon) :] * action_mask",
)
bridge.write_text(source)

# Only the 24 short RGB episodes need decoding. Use the bundled PyAV codecs
# if the system FFmpeg installation lacks a library required by TorchCodec.
try:
    from torchcodec.decoders import VideoDecoder
except (ImportError, OSError, RuntimeError):
    module = args.out / "gr00t/utils/video_utils.py"
    source = module.read_text()
    start = source.index(
        "    decoder = _build_decoder(", source.index("def get_frames_by_indices(")
    )
    end = source.index("def get_frames_by_timestamps(", start)
    source = (
        source[:start]
        + """    import av
    if (decoder_kwargs or {}).get("dimension_order", "NHWC") != "NHWC":
        raise ValueError("The SO-101 example expects NHWC video.")
    with av.open(str(video_path)) as stream:
        frames = np.stack([frame.to_ndarray(format="rgb24") for frame in stream.decode(video=0)])
    return frames[np.asarray(indices, dtype=np.int64)]


"""
        + source[end:]
    )
    module.write_text(source)
    print("Using PyAV for the short SO-101 demonstration videos.")
