# MASK — Kaggle Reimplementation

A reimplementation of **Multimodal Aligned Semantic Knowledge for Unpaired Image-Text Matching** by Laiguo Yin, Yixin Zhang, Yuqing Sun, and Lizhen Cui, ICLR 2026. The workflow is organized into four notebooks: knowledge base precomputation, training, evaluation, and diagnostics.

This is an independent reimplementation under validation. The results saved in the notebooks are currently below the paper's reported scores; see [Recorded results](#recorded-results) and [Differences from the paper](#differences-from-the-paper).

## Overview and scope

MASK aligns word embeddings with visual prototypes for image–text retrieval. The model learns from **region–object-label pairs in Visual Genome**, without directly training on image–caption pairs from the target retrieval dataset.

```text
Visual Genome + Faster R-CNN/BUA + GloVe
                     ↓
           Region–word knowledge base
                     ↓
           Train PAE + FRM + MTM
                     ↓
       Learned prototypes + OOD prototypes
                     ↓
        Flickr30K / COCO 2017 retrieval
                     ↓
       Recall@K, CLIP reranking, diagnostics
```

Main components:

| Component | Role |
| --- | --- |
| Faster R-CNN/BUA, ResNet-101 | Extracts 2,048-dimensional region features |
| GloVe 840B 300d | Provides 300-dimensional word embeddings |
| PAE — Prototype-Aware Encoder | Maps region features to `μ` and `σ` in a 512-dimensional space |
| FRM — Feature Restoration Module | Reconstructs region features from sampled representations |
| MTM — Modality Transfer Model | Maps visual representations into the word embedding space |
| Prototypes for out-of-distribution (OOD) words | Combines known prototypes using relationships in the word embedding space |

The total loss is `L = L_ir + λ1 × L_cm + λ2 × L_cl`, combining information retention, cross-modal alignment, and prototype consistency contrastive losses. The default weights are `λ1 = λ2 = 3`. This implementation additionally scales the KL term in `L_ir` by `BETA_KL = 0.01`.

The evaluation notebook includes unpaired retrieval, CLIP ViT-B/32 reranking, an OOD neighbor-count sweep, t-SNE, and efficiency measurements. ALBEF is not implemented in the current evaluation workflow. Completing the ablation table requires additional training runs.

## Directory structure

```text
MASK/
├── notebooks/
│   ├── mask-precompute.ipynb
│   ├── mask-train.ipynb
│   ├── mask-eval.ipynb
│   └── mask-diag.ipynb
├── scripts/
│   ├── kaggle_runtime.py
│   ├── precompute/
│   ├── train/
│   ├── evaluation/
│   └── diagnostics/
├── configs/
│   ├── precompute/
│   ├── train/
│   └── evaluation/
├── data/
│   ├── README.md
│   ├── raw/
│   │   ├── flickr30k/
│   │   ├── visual_genome/
│   │   ├── coco2017/
│   │   └── glove/
│   └── processed/
│       └── mask_knowledge_base/
├── models/
│   └── README.md
├── artifacts/
│   ├── checkpoints/
│   ├── features/
│   └── metrics/
├── results/
│   ├── figures/
│   └── logs/
├── requirements/
│   └── README.md
├── .gitignore
└── README.md
```

The notebooks coordinate the workflow and read extraction/training scripts from `scripts/`. These scripts are no longer embedded in full inside the notebooks. `scripts/kaggle_runtime.py` prepares paths, reads configuration and secrets, and locates models and knowledge bases. Python environments and the external BUA checkout are stored separately under `/kaggle/working/`.

Dataset images, GloVe vectors, detector weights, and trained models are not bundled with the source code. See [data/README.md](data/README.md), [models/README.md](models/README.md), and [requirements/README.md](requirements/README.md).

## Running on Kaggle

### 1. Prepare the project and resources

1. Upload the **entire `MASK/` folder** as a separate Kaggle Dataset, including `scripts/` and `configs/`.
2. Import the required notebook from `notebooks/` and attach the source dataset to it. Importing only the `.ipynb` file is insufficient.
3. Enable Internet access to install dependencies and download BUA, annotations, and models. Enable a GPU; training requires **GPU T4 ×2** by default.
4. Check `paths` in the configuration file for the current stage and update them to match the paths shown in Kaggle Input.

The setup cell searches common Kaggle locations for the project. If discovery fails or multiple project copies are attached, add a cell **before the setup cell**:

```python
import os

# Example: replace this with the source dataset path in your session.
os.environ["MASK_SOURCE_ROOT"] = "/kaggle/input/mask-code/MASK"
```

`MASK_SOURCE_ROOT` must contain `scripts/` and `configs/`. The project may be mounted under `/kaggle/input/datasets/<owner>/<dataset>/...`; use the actual path from your session.

Small source and configuration files are copied to **`/kaggle/working/MASK/`** for execution. Images continue to be read from `/kaggle/input/`. Each execution of the setup cell reloads configuration from the source project. Edit the source configuration before running, or modify `MASK_CONFIG` immediately after setup to experiment within the current session.

W&B is optional. To use it, create a Kaggle Secret named `WANDB_API_KEY` and grant the notebook access, or provide an environment variable with the same name. Without a key, outputs are still saved locally. Keep API keys out of JSON files and notebooks.

### 2. Precompute

Open [mask-precompute.ipynb](notebooks/mask-precompute.ipynb), configure [configs/precompute/kaggle.json](configs/precompute/kaggle.json), and run the cells in order.

Required inputs are Visual Genome's two image directories and `objects.json`, `glove.840B.300d.txt`, and the `bua-caffe-frcn-r101-k36.pth` detector weights.

The notebook creates the BUA environment, verifies imports, runs a smoke test, extracts features from **ground-truth (GT) boxes**, builds the knowledge base, and adds embeddings for multiword labels. `max_images = 0` processes all available images. Set a small limit to check the pipeline before a full extraction run.

Main output:

```text
/kaggle/working/MASK/data/processed/mask_knowledge_base/mask_knowledge_base.pkl
```

Preserve the output with **Save Version**, then attach that output or a dataset containing the knowledge base to the training notebook. Uploading through the Kaggle API is disabled by default (`publish_to_kaggle = false`). To use that cell, configure `kaggle_owner` and your Kaggle credentials.

`resume` is disabled by default. Extraction checkpoints save prototype sums and sampled features, but do not save the `image_groups` collected before an interruption. Since training requires `image_groups`, build a complete training knowledge base in an uninterrupted extraction run. `resume=true` currently does not restore the full training data.

### 3. Train

Open [mask-train.ipynb](notebooks/mask-train.ipynb) and configure [configs/train/phase2_cfg.json](configs/train/phase2_cfg.json). Attach the source project and the knowledge base from the previous stage.

The notebook validates the knowledge base, builds a subset grouped by image, checks the forward pass, losses, and gradients, launches distributed data parallel (DDP) training, and exports the final state dictionaries. Default configuration:

| Parameter | Value |
| --- | --- |
| `WORLD_SIZE` | 2 GPUs |
| `MAX_TRAIN_IMAGES` | 30,000 image groups |
| `IMAGES_PER_MICRO` / `REGIONS_PER_IMAGE` | 64 / 36 per GPU |
| `ACCUM_STEPS` | 1 |
| Nominal batch size | `64 × 36 × 1 × 2 = 4608` region slots; the number of valid regions may be lower |
| `TOTAL_OPTIM_STEPS` | 100,000 |
| Optimizer / `LR` | Adam / `1e-4` |
| `LR_WARMUP_STEPS` | 500, followed by cosine decay |
| `LAMBDA1` / `LAMBDA2` | 3 / 3 |
| `BETA_KL` / `TAU_CL` / `GRAD_CLIP` | 0.01 / 0.1 / 5 |

`PHYS_BATCH` and `EFFECTIVE_BATCH` are recalculated from the configuration at launch. Outputs include `artifacts/checkpoints/phase2_ddp_final.pt` and `models/{pae,frm,mtm}_final.pt`. Run the model export cell after DDP finishes, then save the notebook version to make the models available for evaluation.

DDP is launched with `sys.executable` from the **Kaggle notebook kernel**. Although setup creates a separate `mask_train_env`, the training workers currently use the kernel environment. See [requirements/README.md](requirements/README.md) for version details.

### 4. Evaluation

Open [mask-eval.ipynb](notebooks/mask-eval.ipynb) and configure [configs/evaluation/kaggle.json](configs/evaluation/kaggle.json). Attach the source project, knowledge base, three final model files, GloVe, detector weights, Flickr30K, and COCO 2017 if running the COCO section.

The notebook searches for model weights in the current session's `models/` directory, the source project, and attached Kaggle inputs. When multiple knowledge bases or model sets are available, specify them before the setup cell:

```python
os.environ["KB_PATH"] = "/kaggle/input/my-mask-kb/mask_knowledge_base.pkl"
os.environ["MASK_MODEL_DIR"] = "/kaggle/input/my-mask-models/models"
```

Alternatively, set `model_dir` in the configuration. For W&B, set `model_artifact` or the `MASK_MODEL_ARTIFACT` environment variable to a full reference such as `entity/project/mask-phase2-trained-models:latest`.

Run the notebook from top to bottom: load models → compute prototypes → prepare the Flickr30K test split → extract regions with the region proposal network (RPN) → compute similarities → calculate Recall@K. Later cells cover CLIP reranking, COCO evaluation, t-SNE, efficiency, and additional analyses.

Defaults are `m_neighbors = 10`, `max_boxes = 36`, and `conf_thresh = 0.2`. COCO evaluation uses **1,000 images sampled from COCO 2017 `val2017`**, with seed 42. Raising `max_coco_images` to 5,000 expands evaluation to the full `val2017` set; it does not switch to the paper's Karpathy protocol.

### 5. Diagnostics

Open [mask-diag.ipynb](notebooks/mask-diag.ipynb) after producing the knowledge base and models. It shares the evaluation configuration and also requires Visual Genome and Flickr30K. Diagnostics compare VG-GT, VG-RPN, and Flickr-RPN features; `μ` distributions; prototype matching; sensitivity to input scale and L2 normalization; and t-SNE visualizations.

## Outputs

The paths below are relative to `/kaggle/working/MASK/`:

| Location | Contents |
| --- | --- |
| `data/processed/mask_knowledge_base/` | Knowledge base and temporary extraction checkpoint |
| `models/` | `pae_final.pt`, `frm_final.pt`, `mtm_final.pt`, `metadata.pkl` |
| `artifacts/checkpoints/` | DDP checkpoints and the run's `phase2_runtime_cfg.json` |
| `artifacts/features/` | Training subset, image lists, region features, token prototypes, similarity matrices, and metadata |
| `artifacts/metrics/` | Recall metrics, efficiency measurements, and neighbor-count sweeps |
| `results/figures/` | t-SNE figures |
| `results/logs/` | Smoke test, extraction, and DDP logs |

Existing image lists, figures, and logs were preserved during the project reorganization. They reflect earlier runs and may still contain the previous runtime paths.

## Recorded results

**IR** denotes text-to-image retrieval, and **IA** denotes image-to-text retrieval. Recall values are percentages. `Rs` is the sum of all six `R@1`, `R@5`, and `R@10` values across both directions.

The table below comes from **saved outputs in the original notebook**. These experiments have not been rerun after the directory reorganization. The metrics are recorded in [historical_notebook_metrics.json](artifacts/metrics/historical_notebook_metrics.json).

| Evaluation set used by the code | Images / caption queries | IR R@1 / 5 / 10 | IA R@1 / 5 / 10 | Rs |
| --- | --- | --- | --- | --- |
| Flickr30K Karpathy test | 1,000 / 5,000 | 0.46 / 1.78 / 2.80 | 0.60 / 2.30 / 3.50 | 11.44 |
| COCO 2017 val subset | 1,000 / 5,004 | 0.98 / 3.42 / 5.40 | 0.50 / 2.50 / 4.80 | 17.59 |

Table 1 of the paper reports Rs values of **122.8** on Flickr30K and **209.5** on MSCOCO. The code's COCO evaluation uses a different dataset split and protocol, so its scores are not a direct reproduction of the paper's table. Displayed recall values are rounded and may sum to a slightly different value than Rs computed before rounding.

## Differences from the paper

| Aspect | Paper | Current implementation |
| --- | --- | --- |
| VG vocabulary | 12,385 concepts | Earlier logs report 12,608 with `min_word_freq = 6` |
| Training schedule | Batch size 4,096 for 200 epochs, then 2,048 for 200 epochs | 100,000 optimizer steps; nominal batch size 4,608; warmup and cosine decay |
| Information retention | Loss defined in the paper | Additional `BETA_KL = 0.01` scaling; normalized features in the reconstruction loss |
| Image groups for training | No corresponding cap stated in the paper's setup | Extraction retains up to 30,000 `image_groups`; raw prototype sums still accumulate across all processed images |
| MSCOCO evaluation | Public train/validation/test splits described in Appendix I.1 | COCO 2017 `val2017`, with a default sample of 1,000 images |
| Reranking | Evaluates both CLIP and ALBEF | CLIP ViT-B/32; alpha sweep is exploratory on the evaluation set |
| Loss ablations | Reports the full set of variants | Summary cell is available; missing variants require separate training and evaluation |

Training uses GT boxes, while evaluation uses RPN proposals. The diagnostics notebook investigates differences between these feature sources and possible degradation in prototype quality; these remain hypotheses requiring further validation. The recorded results do not yet establish successful reproduction of the paper or an improvement over CLIP.

## Validation and references

After reorganization, Python scripts and notebook code cells were checked for syntax, and paths, configuration, and runtime preparation were checked locally. Full training and evaluation still need to be rerun on Kaggle with the required data and GPUs.

- **Paper:** Laiguo Yin, Yixin Zhang, Yuqing Sun, Lizhen Cui. *Multimodal Aligned Semantic Knowledge for Unpaired Image-Text Matching*. ICLR 2026. Descriptions and reference scores above were checked against the PDF supplied with the original project, particularly Table 1 and Appendix I.
- [MASK repository cited in the paper](https://github.com/AndroidDevelopersTools/MASK).
- [MILVLG Bottom-Up Attention](https://github.com/MILVLG/bottom-up-attention.pytorch), the detector backend used by the notebooks.
- [GloVe — Stanford NLP](https://nlp.stanford.edu/projects/glove/), the source of the word embeddings.
