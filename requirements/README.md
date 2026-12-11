# Kaggle runtime environments

The notebooks prepare their own environments. The project uses two Python environments: the Kaggle notebook kernel and a legacy environment for BUA/Detectron2. A single shared requirements file would not accurately describe both.

## Extraction environments

The current setup code specifies these versions:

| Component | Version/source |
| --- | --- |
| Python | 3.8, created with micromamba |
| PyTorch | `1.10.0+cu113` |
| torchvision | `0.11.1+cu113` |
| Detectron2 | `0.6`, wheel for CUDA 11.3 / Torch 1.10 |
| NumPy | `1.24.4` |
| Pillow | `9.5.0` |
| BUA | `MILVLG/bottom-up-attention.pytorch`, with the notebook's shims and patches |

Precompute creates `/kaggle/working/mask_env`; evaluation and diagnostics create `mask_eval_env` and `mask_diag_env`. Extraction subprocesses run through `micromamba run -p <env> python ...`.

Additional dependencies include `cython`, `opencv-python-headless`, `pycocotools`, `wandb`, `nltk`, `tqdm`, `matplotlib`, and `scipy`, depending on the notebook. Precompute also installs CUDA toolkit 11.3 and cuDNN 8.2; the other setup cells use the runtime provided by the PyTorch wheel, as specified in the current code.

Keep the shim and patch steps: they restore `FastRCNNOutputs`, patch `make_stage`, provide an Apex shim, replace BUA extensions with compatible operators, and add top-level `bua` imports. The extraction scripts require these steps in addition to installing Detectron2.

## Notebook kernel and DDP training

The training notebook also creates `mask_train_env` with Python 3.8 and PyTorch 1.10, but its DDP launcher uses **`sys.executable` from the Kaggle notebook kernel**. The saved training log records Python `3.12.13`, PyTorch `2.10.0+cu128`, CUDA `12.8`, and `world_size=2`. These versions describe an earlier run and do not pin the environment of future Kaggle kernels.

The kernel needs `torch`, `numpy`, `wandb`, and the relevant analysis libraries. Evaluation setup installs `nltk`, `open_clip_torch`, `transformers`, `psutil`, `scikit-learn`, and `umap-learn` as needed; diagnostics also uses NLTK and psutil. CLIP and t-SNE run in the notebook kernel rather than the BUA environment.

Training requires two CUDA GPUs for the NCCL backend by default. To experiment on one GPU, reduce `WORLD_SIZE` and the batch size in `configs/train/phase2_cfg.json`. This changes the effective batch size and may affect results.

## Reproducibility

Enable Internet access so setup cells can download packages, repositories, and models. Record the Kaggle image, Python, PyTorch, CUDA, and BUA commit for each run when comparing results. Auxiliary dependencies and the BUA branch are not fully pinned, so the project does not yet provide a fully reproducible environment through a lockfile.

`scripts/kaggle_runtime.py` uses only the standard library during preparation. PyTorch and W&B are imported when loading weights from the corresponding source. W&B is optional and reads its API key from Kaggle Secrets or an environment variable.
