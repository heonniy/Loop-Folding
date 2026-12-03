"""Model registry: pinned checkpoints, families, native reference depth and Category-0 sweep.

Paths are resolved on the experiment host from environment variables so that no machine paths are
committed: LF_HF_HUB (HuggingFace hub cache) and LF_MODELS (directory of locally mirrored snapshots).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModelSpec:
    key: str
    hf_id: str
    revision: str
    family: str  # ouro | huginn | dory
    d_ref: int
    sweep: tuple
    variant: str  # base | thinking | instruct-reasoning
    env: str  # python env the native reference code requires
    local_name: str = ""  # mirrored under LF_MODELS (else HF hub cache)

    def path(self) -> str:
        if self.local_name:
            return os.path.join(os.environ.get("LF_MODELS", os.path.expanduser("~/lf_models")), self.local_name)
        hub = os.environ.get("LF_HF_HUB", os.path.expanduser("~/.cache/huggingface/hub"))
        return os.path.join(hub, "models--" + self.hf_id.replace("/", "--"), "snapshots", self.revision)


MODELS = {
    "huginn": ModelSpec("huginn", "tomg-group-umd/huginn-0125", "bb6621b65e90b6a4b9b29ef88dc83866d450470c",
                        "huginn", 32, (4, 8, 16, 32), "base(chat-template)", "kvp"),
    "ouro14t": ModelSpec("ouro14t", "ByteDance/Ouro-1.4B-Thinking", "3aaa2224253a92ca45cf2e3d427c360e1ef9c93d",
                         "ouro", 4, (1, 2, 4), "thinking", "kvp", "Ouro-1.4B-Thinking"),
    "ouro26t": ModelSpec("ouro26t", "ByteDance/Ouro-2.6B-Thinking", "f1edd81e7ac41355db670500ceaf204e0f73af68",
                         "ouro", 4, (1, 2, 4), "thinking", "kvp", "Ouro-2.6B-Thinking"),
    "dory": ModelSpec("dory", "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16", "ee517dd388a9b348890ae1e00dacc5eb4d0c750d",
                      "dory", 4, (1, 2, 4), "reasoning(RL)", "lf", "NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16"),
    # optional sanity comparison only (previous work used base Ouro); never mixed into headline tables
    "ouro14": ModelSpec("ouro14", "ByteDance/Ouro-1.4B", "574fa66cb8bf5abdc979642d01cf2b79b16bfab1",
                        "ouro", 4, (1, 2, 4), "base", "kvp"),
    "ouro26": ModelSpec("ouro26", "ByteDance/Ouro-2.6B", "1ed04250da1a9936042725d302e81c8fa2ab5abd",
                        "ouro", 4, (1, 2, 4), "base", "kvp"),
}
