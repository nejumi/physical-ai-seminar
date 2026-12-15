"""Bind the validation camera and joint statistics to the unchanged NVIDIA checkpoint."""

import json
from pathlib import Path
import runpy
from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.stats import generate_rel_stats
from gr00t.data.utils import to_json_serializable
from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import (
    EMBODIMENT_TAG_TO_PROJECTOR_INDEX,
)

import argparse

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--base", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument(
    "--train-data", type=Path, default=Path(__file__).resolve().parent / "train"
)
args = parser.parse_args()
data_dir = Path(__file__).resolve().parent
runpy.run_path(str(data_dir.parent / "so101_webcam_config.py"))
tag = EmbodimentTag.NEW_EMBODIMENT
modality = MODALITY_CONFIGS[tag.value]
src = args.base.resolve()
out = args.output.resolve()
out.mkdir(parents=True, exist_ok=False)
for f in [
    *src.glob("model-*.safetensors"),
    src / "model.safetensors.index.json",
    src / "config.json",
]:
    dest = out / f.name
    if not dest.exists():
        dest.symlink_to(f)
generate_rel_stats(args.train_data, tag)
loader = LeRobotEpisodeLoader(args.train_data, modality)
for file in ("processor_config.json", "statistics.json", "embodiment_id.json"):
    d = json.loads((src / file).read_text())
    if file == "processor_config.json":
        d["processor_kwargs"]["modality_configs"][tag.value] = to_json_serializable(
            modality
        )
    elif file == "statistics.json":
        d[tag.value] = loader.get_dataset_statistics()
    else:
        d[tag.value] = EMBODIMENT_TAG_TO_PROJECTOR_INDEX[tag.value]
    (out / file).write_text(json.dumps(d))
print(
    "Native modality, projector index and stats ready; checkpoint tensors remain the original files"
)
