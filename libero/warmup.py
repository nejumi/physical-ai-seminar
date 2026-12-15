import sys
from huggingface_hub import hf_hub_download, snapshot_download
from transformers import AutoTokenizer
from art_embodied.config import EmbodiedExperimentConfig
from art_embodied.policies.pi import _resolve_rlinf_openpi_safetensors

c = EmbodiedExperimentConfig.from_yaml(sys.argv[1])
settings = c.policy.load_kwargs
AutoTokenizer.from_pretrained("google/paligemma-3b-pt-224")
_resolve_rlinf_openpi_safetensors(model_id=c.policy.path, revision=c.policy.revision)
hf_hub_download(
    c.policy.path, settings["normalization_stats_file"], revision=c.policy.revision
)
snapshot_download(
    repo_id=settings["processor_path"],
    revision=settings["processor_revision"],
    allow_patterns=["*.json", "*.txt", "*.model", "*processor*.safetensors"],
)
print("トークナイザー、方策の重み、正規化情報、プロセッサー設定をキャッシュしました。")
