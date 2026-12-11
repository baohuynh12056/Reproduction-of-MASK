# MASK data

The `raw/` directories provide the project's data layout. On Kaggle, images, annotations, and GloVe vectors are read directly from datasets attached under `/kaggle/input/`, without copying them to `/kaggle/working/`.

## Inputs

| Dataset | Required files/directories | Used in |
| --- | --- | --- |
| Visual Genome | `VG_100K/`, `VG_100K_2/`, `objects.json` | Precompute, diagnostics |
| Flickr30K | `flickr30k_images/` image directory | Evaluation, diagnostics |
| COCO 2017 | `val2017/`, `annotations/captions_val2017.json` | COCO evaluation |
| GloVe 840B 300d | `glove.840B.300d.txt` | Precompute, evaluation |

The initial configuration uses Kaggle sources with the slugs `dannywu375/visualgenome`, `eeshawn/flickr30k`, `awsaf49/coco-2017-dataset`, and `jacksoncrow/glove-840b-300d`. Mount paths may differ across accounts and notebook sessions. Update `paths` in `configs/precompute/kaggle.json` and `configs/evaluation/kaggle.json` to match your attached inputs.

The environment variables `GLOVE_PATH`, `VG_IMAGE_DIR1`, `VG_IMAGE_DIR2`, `VG_ANNOT_FILE`, `FLICKR_IMG_DIR`, `MSCOCO_IMG_DIR`, and `MSCOCO_CAPTION` override the corresponding configuration paths. Detector weights are described in [models/README.md](../models/README.md).

The notebook downloads Flickr30K Karpathy test annotations from the `mehdidc/retrieval_annotations` release and caches them at `artifacts/features/flickr30k_test_karpathy.txt`. It checks the image count and verifies that image files exist before evaluation. The COCO section currently uses `val2017`, which differs from the paper's MSCOCO split and evaluation protocol.

## Processed knowledge base

Precompute output:

```text
/kaggle/working/MASK/data/processed/mask_knowledge_base/mask_knowledge_base.pkl
```

| Key | Contents |
| --- | --- |
| `words`, `word_to_index` | Concept labels and their word ID mapping |
| `word_embeddings` | Embedding array with shape `[K, 300]` |
| `glove_found` | Mask indicating labels with GloVe embeddings or embeddings added during postprocessing |
| `raw_prototypes` | Mean detector features with shape `[K, 2048]`, before PAE encoding |
| `prototype_count` | Number of features contributing to each concept |
| `sampled_features` | Retained regions per word; up to 100 regions per word by default |
| `image_groups` | Regions grouped by image for attention and training |
| `config` | Metadata for the extraction run |

Each `image_groups` entry contains an `image_id`, a `regions` array with shape `[N, 2048]`, and `region_word_ids`, which lists word IDs for each region. Training requires nonempty `image_groups` with word IDs that match the vocabulary. A knowledge base containing only raw prototypes is insufficient.

Precompute retains up to 30,000 image groups by default. Extraction checkpoints do not preserve image groups collected before an interruption, so resume mode currently cannot restore the complete training data. See the [main README](../README.md#2-precompute).

Preserve the knowledge base with Kaggle Save Version or create a separate dataset and attach it to the next notebook. Set `KB_PATH` when multiple knowledge base versions are attached. Raw datasets and large pickle files are excluded from Git by `.gitignore`.
