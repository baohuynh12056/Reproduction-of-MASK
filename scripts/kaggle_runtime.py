"""Shared paths, configuration and model loading for the Kaggle notebooks.

This module uses only the standard library until model weights are loaded.
"""

import json
import os
from pathlib import Path
import shutil


CONFIG_FILES = {
    "precompute": "configs/precompute/kaggle.json",
    "train": "configs/train/phase2_cfg.json",
    "evaluation": "configs/evaluation/kaggle.json",
    "diagnostics": "configs/evaluation/kaggle.json",
}


def read_secret(name):
    """Read an environment variable or an enabled Kaggle Secret, without logging it."""
    value = os.environ.get(name, "")
    if value:
        return value
    try:
        from kaggle_secrets import UserSecretsClient

        return UserSecretsClient().get_secret(name) or ""
    except Exception:
        return ""


def prepare_runtime(source_root, phase, work_root="/kaggle/working/MASK"):
    """Stage small code/config files in writable storage; never copy raw datasets."""
    source_root = Path(source_root).resolve()
    work_root = Path(work_root).resolve()
    config_file = CONFIG_FILES[phase]
    if not (source_root / config_file).is_file():
        raise FileNotFoundError(f"Missing {source_root / config_file}")
    if source_root != work_root:
        # A fresh session reads configs from the attached project dataset.
        for name in ("scripts", "configs"):
            shutil.copytree(source_root / name, work_root / name, dirs_exist_ok=True)
    for relative in (
        "data/processed/mask_knowledge_base", "models",
        "artifacts/checkpoints", "artifacts/features", "artifacts/metrics",
        "results/figures", "results/logs",
    ):
        (work_root / relative).mkdir(parents=True, exist_ok=True)
    config = json.loads((work_root / config_file).read_text(encoding="utf-8"))
    os.environ["MASK_WORK_ROOT"] = str(work_root)
    os.environ["WINNER_CONFIG_PATH"] = str(
        work_root / "configs/precompute/winner_config.json"
    )
    key = read_secret("WANDB_API_KEY")
    if key:
        os.environ["WANDB_API_KEY"] = key
    else:
        os.environ.setdefault("WANDB_MODE", "disabled")
    return work_root, config


def input_path(config, name):
    """Allow environment variables to override dataset paths in the phase config."""
    return os.environ.get(name) or config.get("paths", {}).get(name, "")


def find_knowledge_base(config, source_root=None):
    """Prefer an explicit KB, then this run's output, then an attached Kaggle KB."""
    explicit = input_path(config, "KB_PATH")
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise FileNotFoundError(f"Configured KB_PATH does not exist: {path}")
        return str(path)
    roots = [Path(os.environ.get("MASK_WORK_ROOT", "/kaggle/working/MASK"))]
    if source_root is not None:
        roots.append(Path(source_root))
    for root in roots:
        path = root / "data/processed/mask_knowledge_base/mask_knowledge_base.pkl"
        if path.is_file():
            return str(path)
    input_root = Path(os.environ.get("MASK_INPUT_ROOT", "/kaggle/input"))
    hits = sorted(input_root.glob("**/mask_knowledge_base.pkl"))
    if len(hits) == 1:
        return str(hits[0])
    if len(hits) > 1:
        raise RuntimeError("Multiple knowledge bases found; set KB_PATH explicitly.")
    raise FileNotFoundError(
        "Attach mask_knowledge_base.pkl from precompute, or set KB_PATH."
    )


def load_model_weights(pae, frm, mtm, config, source_root=None):
    """Load the three final state dicts locally, or from an explicit W&B artifact."""
    filenames = ("pae_final.pt", "frm_final.pt", "mtm_final.pt")

    def complete(directory):
        return all((directory / name).is_file() for name in filenames)

    explicit = os.environ.get("MASK_MODEL_DIR") or config.get("model_dir", "")
    work_root = Path(os.environ.get("MASK_WORK_ROOT", "/kaggle/working/MASK"))
    directory = None
    if explicit:
        directory = Path(explicit)
        if not complete(directory):
            raise FileNotFoundError(f"Missing final model files in {directory}")
    else:
        candidates = [work_root / "models"]
        if source_root is not None:
            candidates.append(Path(source_root) / "models")
        directory = next((p for p in candidates if complete(p)), None)
        if directory is None:
            input_root = Path(os.environ.get("MASK_INPUT_ROOT", "/kaggle/input"))
            hits = sorted({p.parent for p in input_root.glob("**/pae_final.pt")
                           if complete(p.parent)})
            if len(hits) > 1:
                raise RuntimeError("Multiple model sets found; set MASK_MODEL_DIR.")
            if hits:
                directory = hits[0]

    artifact_ref = os.environ.get("MASK_MODEL_ARTIFACT") or config.get("model_artifact", "")
    if directory is None and artifact_ref:
        import wandb

        key = read_secret("WANDB_API_KEY")
        if key:
            wandb.login(key=key)
        artifact = wandb.Api().artifact(artifact_ref)
        directory = Path(artifact.download(root=str(work_root / "models")))
    if directory is None or not complete(directory):
        raise FileNotFoundError(
            "Attach pae_final.pt, frm_final.pt and mtm_final.pt from training; "
            "set MASK_MODEL_DIR, or configure MASK_MODEL_ARTIFACT for W&B."
        )

    import torch

    for model, filename in zip((pae, frm, mtm), filenames):
        try:
            state = torch.load(directory / filename, map_location="cpu", weights_only=False)
        except TypeError:  # PyTorch 1.10 has no weights_only argument.
            state = torch.load(directory / filename, map_location="cpu")
        model.load_state_dict(state)
    return str(directory)
