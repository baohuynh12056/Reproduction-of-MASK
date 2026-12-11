# Model weights

This directory stores trained MASK models. Weights are not bundled with the source code; the training notebook exports them to `/kaggle/working/MASK/models/`.

| File | Contents |
| --- | --- |
| `pae_final.pt` | Prototype-Aware Encoder state dictionary |
| `frm_final.pt` | Feature Restoration Module state dictionary |
| `mtm_final.pt` | Modality Transfer Model state dictionary |
| `metadata.pkl` | Parameter counts, vocabulary size, embedding coverage, and source checkpoint |

The models use region/latent/word dimensions of `2048 / 512 / 300`. PAE has three attention blocks followed by one LayerNorm, and `sigma_head` is a learnable layer. Weights must match the architecture defined in the notebooks and training script.

Full DDP checkpoints are stored separately at `artifacts/checkpoints/phase2_ddp_final.pt` or `phase2_ddp_step*.pt`. They contain all three state dictionaries, optimizer state, training step, and configuration. After training, run the model export cell to generate the three `*_final.pt` files used by evaluation and diagnostics. The script saves checkpoints but currently has no automatic training resume workflow.

## Loading models on Kaggle

Save the training outputs and attach the three model files to the evaluation or diagnostics notebook. The loader prioritizes `MASK_MODEL_DIR` or `model_dir` in `configs/evaluation/kaggle.json`. Otherwise, it searches the current session's `models/` directory, the source project, and attached Kaggle inputs. Specify a directory when multiple model sets are found.

```python
import os

os.environ["MASK_MODEL_DIR"] = "/kaggle/input/my-mask-models/models"
```

To download models from W&B, set `model_artifact` in the configuration or the `MASK_MODEL_ARTIFACT` environment variable to a reference such as `entity/project/mask-phase2-trained-models:latest`. When needed, the API key is read from `WANDB_API_KEY` in Kaggle Secrets or the environment. Keep it out of source code and JSON files.

## BUA detector

`bua-caffe-frcn-r101-k36.pth` contains the pretrained detector weights used for region feature extraction. Attach it as a Kaggle input and set `paths.BUA_WEIGHTS` in the configuration or the `BUA_WEIGHTS` environment variable. The detector YAML file comes from the `MILVLG/bottom-up-attention.pytorch` checkout prepared by notebook setup.

Detector weights and large model files are excluded from Git by `.gitignore`.
