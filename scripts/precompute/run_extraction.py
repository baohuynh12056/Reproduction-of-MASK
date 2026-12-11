
import os, sys, json, pickle, time, random, gc
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from PIL import Image

GLOVE_PATH         = os.environ["GLOVE_PATH"]
VG_IMAGE_DIR1      = os.environ["VG_IMAGE_DIR1"]
VG_IMAGE_DIR2      = os.environ["VG_IMAGE_DIR2"]
VG_ANNOT_FILE      = os.environ["VG_ANNOT_FILE"]
BUA_WEIGHTS        = os.environ["BUA_WEIGHTS"]
BUA_CONFIG         = os.environ["BUA_CONFIG"]
OUTPUT_DIR         = os.environ["OUTPUT_DIR"]
REGION_DIM         = int(os.environ["REGION_DIM"])
WORD_DIM           = int(os.environ["WORD_DIM"])
MAX_FEATS_PER_WORD = int(os.environ["MAX_FEATS_PER_WORD"])
MIN_WORD_FREQ      = int(os.environ["MIN_WORD_FREQ"])
SEED               = int(os.environ["SEED"])
CHECKPOINT_EVERY   = int(os.environ["CHECKPOINT_EVERY"])
WANDB_AVAILABLE    = os.environ.get("WANDB_AVAILABLE", "0") == "1"
RESUME             = os.environ.get("RESUME", "0") == "1"
MAX_IMAGES         = int(os.environ.get("MAX_IMAGES", "0"))
SILENT_TQDM        = os.environ.get("SILENT_TQDM", "1") == "1"

MAX_IMAGE_GROUPS   = int(os.environ.get("MAX_IMAGE_GROUPS", "30000"))

with open(os.environ.get("WINNER_CONFIG_PATH", "/kaggle/working/MASK/configs/precompute/winner_config.json")) as f:
    WINNER = json.load(f)
assert WINNER["method"] == "direct_roi_heads", \
    f"winner_config.json has method={WINNER.get('method')!r}"

os.makedirs(OUTPUT_DIR, exist_ok=True)
CHECKPOINT_PATH = os.path.join(OUTPUT_DIR, "checkpoint.pkl")
KB_PATH         = os.path.join(OUTPUT_DIR, "mask_knowledge_base.pkl")

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

def log(*a):
    print(*a, file=sys.stderr, flush=True)

# ---- Patch make_stage BEFORE importing bua ----
import detectron2.modeling as _d2_m
import detectron2.modeling.backbone.resnet as _d2_r
def _patched_make_stage(block_class, num_blocks, *,
                        in_channels, out_channels, **kwargs):
    stride = kwargs.pop("first_stride", kwargs.pop("stride", 1))
    blocks = []
    for i in range(num_blocks):
        bk = kwargs.copy()
        bk["stride"] = stride if i == 0 else 1
        blocks.append(block_class(
            in_channels=in_channels if i == 0 else out_channels,
            out_channels=out_channels, **bk))
    return blocks
_d2_m.make_stage = _patched_make_stage
_d2_r.make_stage = _patched_make_stage

wandb_run = None
if WANDB_AVAILABLE:
    import wandb
    wandb_run = wandb.init(
        project="mask-reproduction", job_type="build-knowledge",
        name="vg-extract-direct-v5",
        config=dict(min_word_freq=MIN_WORD_FREQ, max_feats=MAX_FEATS_PER_WORD,
                    max_image_groups=MAX_IMAGE_GROUPS,
                    resume=RESUME, max_images=MAX_IMAGES,
                    checkpoint_every=CHECKPOINT_EVERY),
        reinit="finish_previous",
    )

from bua.config import get_cfg
from bua.modeling import build_model
from bua.checkpoint import DetectionCheckpointer
from detectron2.structures import Boxes, Instances, ImageList
import detectron2.data.transforms as T
import bua.caffe.modeling.backbone as _bua_bb
_bua_bb.make_stage = _patched_make_stage

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
log(f"Device: {DEVICE}  RESUME={RESUME}  MAX_IMAGES={MAX_IMAGES}  "
    f"MAX_IMAGE_GROUPS={MAX_IMAGE_GROUPS}  CHECKPOINT_EVERY={CHECKPOINT_EVERY}")

# ---- Parse VG annotations ----
with open(VG_ANNOT_FILE) as f:
    vg_objects = json.load(f)

def _bbox_xyxy(obj):
    if "bbox" in obj:
        b = obj["bbox"]
        if isinstance(b, (list, tuple)) and len(b) == 4:
            x, y, w, h = b
            if w > 0 and h > 0:
                return [float(x), float(y), float(x+w), float(y+h)]
    if all(k in obj for k in ("x","y","w","h")):
        x, y, w, h = obj["x"], obj["y"], obj["w"], obj["h"]
        if w > 0 and h > 0:
            return [float(x), float(y), float(x+w), float(y+h)]
    return None

image_to_objects = {}
word_to_image_count = defaultdict(set)

for img in tqdm(vg_objects, desc="Indexing VG", disable=SILENT_TQDM):
    img_id = int(img["image_id"])
    objs = []
    for obj in img.get("objects", []):
        bb = _bbox_xyxy(obj)
        if bb is None:
            continue
        names = [n.strip().lower() for n in obj.get("names", [])
                 if n.strip() and all(c.isalnum() or c.isspace() or c == '-'
                                      for c in n.strip())]
        if not names:
            continue
        objs.append({"box_xyxy": bb, "names": names})
        for n in names:
            word_to_image_count[n].add(img_id)
    if objs:
        image_to_objects[img_id] = objs

# ---- Free vg_objects (~2 GB) ----
del vg_objects
gc.collect()
log(f"Indexed {len(image_to_objects)} images with objects.")

word_to_image_count = {w: len(s) for w, s in word_to_image_count.items()
                       if len(s) >= MIN_WORD_FREQ}
words = sorted(word_to_image_count.keys())
W2I = {w: i for i, w in enumerate(words)}
NUM_WORDS = len(words)
log(f"Vocab size (freq >= {MIN_WORD_FREQ}): {NUM_WORDS}  (paper: 12,385)")

needed_image_ids = sorted(
    i for i, objs in image_to_objects.items()
    if any(n in W2I for o in objs for n in o["names"])
)
if MAX_IMAGES > 0:
    needed_image_ids = needed_image_ids[:MAX_IMAGES]
log(f"Images needed: {len(needed_image_ids)}")

def _resolve(i):
    for base in (VG_IMAGE_DIR1, VG_IMAGE_DIR2):
        for c in (f"{i}.jpg", f"{i}.JPEG", f"{i}.png"):
            p = os.path.join(base, c)
            if os.path.exists(p):
                return p
    return None

# ---- Build model ----
cfg = get_cfg()
cfg.merge_from_file(BUA_CONFIG)
cfg.MODEL.WEIGHTS = BUA_WEIGHTS
cfg.MODEL.BUA.EXTRACT_FEATS = True
cfg.MODEL.BUA.ATTRIBUTE_ON   = False
cfg.MODEL.EXTRACT_FEATS      = True
cfg.MODEL.EXTRACT_MODE       = 3
cfg.MODEL.BUA.EXTRACTOR.MODE = 3
cfg.MODEL.BUA.EXTRACTOR.MIN_BOXES   = 1
cfg.MODEL.BUA.EXTRACTOR.MAX_BOXES   = 512
cfg.MODEL.BUA.EXTRACTOR.CONF_THRESH = 0.0
cfg.TEST.DETECTIONS_PER_IMAGE       = 512
cfg.MODEL.DEVICE = DEVICE
cfg.freeze()

log("Building model...")
model = build_model(cfg)
DetectionCheckpointer(model).load(cfg.MODEL.WEIGHTS)
model.eval().to(DEVICE)

aug = T.ResizeShortestEdge(
    short_edge_length=cfg.INPUT.MIN_SIZE_TEST,
    max_size=cfg.INPUT.MAX_SIZE_TEST,
)

@torch.no_grad()
def extract(img_path, gt_boxes_orig):
    img = np.array(Image.open(img_path).convert("RGB"))[:, :, ::-1].copy()
    h0, w0 = img.shape[:2]
    tr = aug.get_transform(img).apply_image(img)
    h1, w1 = tr.shape[:2]
    im_scale = float(h1) / float(h0)
    inp = torch.as_tensor(tr.astype("float32").transpose(2, 0, 1)).to(DEVICE)

    images = ImageList.from_tensors([inp], model.backbone.size_divisibility)
    images.image_scales = [im_scale]

    features = model.backbone(images.tensor)
    if model.resnet_version == 2:
        for f in features:
            out = model.roi_heads.res5[0].norm(features[f])
            features[f] = F.relu_(out)

    gt_t = torch.from_numpy(np.asarray(gt_boxes_orig, dtype=np.float32)).to(DEVICE)
    inst = Instances((h1, w1))
    inst.proposal_boxes = Boxes(gt_t * im_scale)

    result = model.roi_heads(images, features, [inst], None)
    _, _, feats_list = result
    feats = feats_list[0]
    if feats.dim() == 4:
        feats = feats.mean(dim=[2, 3])
    elif feats.dim() == 3:
        feats = feats.mean(dim=-1)
    return feats.cpu().numpy()

# ============================================================
# Main extraction loop
# ============================================================
start_idx = 0
STATE = None

if RESUME and os.path.exists(CHECKPOINT_PATH):
    log(f"RESUME=1 -> loading checkpoint {CHECKPOINT_PATH}")
    with open(CHECKPOINT_PATH, "rb") as f:
        STATE = pickle.load(f)

    ckpt_num_words  = STATE["prototype_sum"].shape[0]
    ckpt_region_dim = STATE["prototype_sum"].shape[1]
    if ckpt_num_words != NUM_WORDS or ckpt_region_dim != REGION_DIM:
        log(f"WARNING: checkpoint shape mismatch, starting fresh.")
        STATE = None

    if STATE is not None:
        start_idx = STATE["last_index"] + 1
        log(f"Resuming from index {start_idx}/{len(needed_image_ids)}")

if STATE is None:
    if os.path.exists(CHECKPOINT_PATH):
        log(f"Fresh run - removing stale checkpoint")
        os.remove(CHECKPOINT_PATH)
    STATE = {
        "prototype_sum":   np.zeros((NUM_WORDS, REGION_DIM), dtype=np.float64),
        "prototype_count": np.zeros((NUM_WORDS,), dtype=np.int64),
        "sampled_feats":   {w: [] for w in words},
        "last_index":      -1,
    }

kept_regions = int(STATE["prototype_count"].sum())
kept_image_groups = []
cap_hit_logged = False

t0 = time.time()
processed = start_idx
pbar = tqdm(range(start_idx, len(needed_image_ids)),
            desc="Extract", total=len(needed_image_ids), initial=start_idx,
            disable=SILENT_TQDM, mininterval=30.0)

for idx in pbar:
    img_id = needed_image_ids[idx]
    p = _resolve(img_id)
    if p is None:
        processed = idx + 1
        STATE["last_index"] = idx
        continue
    vg_objs = image_to_objects.get(img_id, [])
    if not vg_objs:
        processed = idx + 1
        STATE["last_index"] = idx
        continue

    keep_boxes = []
    keep_word_lists = []
    for obj in vg_objs:
        names_kept = [n for n in obj["names"] if n in W2I]
        if names_kept:
            keep_boxes.append(obj["box_xyxy"])
            keep_word_lists.append(names_kept)
    if not keep_boxes:
        processed = idx + 1
        STATE["last_index"] = idx
        continue

    try:
        feats = extract(p, keep_boxes)
        if not isinstance(feats, np.ndarray):
            feats = np.asarray(feats)
    except Exception as e:
        log(f"[{idx}] {img_id}: extract error: {e}")
        processed = idx + 1
        STATE["last_index"] = idx
        continue

    # ---- Append to image_groups (robust: skip on mismatch) ----
    if len(kept_image_groups) < MAX_IMAGE_GROUPS:
        region_word_ids = []
        for names in keep_word_lists:
            ids = [W2I[n] for n in names if n in W2I]
            region_word_ids.append(ids)

        if len(feats) == 0:
            log(f"[WARN] img {img_id}: empty feats, skipping image_groups")
        elif len(region_word_ids) != len(feats):
            log(f"[WARN] img {img_id}: shape mismatch "
                f"({len(region_word_ids)} vs {len(feats)}), skipping")
        else:
            kept_image_groups.append({
                "image_id": img_id,
                "regions": feats.astype(np.float16),   # (N, 2048)
                "region_word_ids": region_word_ids,    # list[list[int]]
            })
    else:
        if not cap_hit_logged:
            log(f"[image_groups] cap {MAX_IMAGE_GROUPS} reached at idx={idx}")
            cap_hit_logged = True

    # ---- Accumulate prototypes / sampled feats (ALL images) ----
    n = len(feats)
    for j in range(min(n, len(keep_word_lists))):
        feat = feats[j].astype(np.float32)
        for w in set(keep_word_lists[j]):
            k = W2I[w]
            STATE["prototype_sum"][k]   += feat.astype(np.float64)
            STATE["prototype_count"][k] += 1
            if len(STATE["sampled_feats"][w]) < MAX_FEATS_PER_WORD:
                STATE["sampled_feats"][w].append(feat.astype(np.float16))
        kept_regions += 1

    processed = idx + 1
    STATE["last_index"] = idx

    if processed % 500 == 0:
        elapsed = max(time.time() - t0, 1e-6)
        rate = (processed - start_idx) / elapsed
        eta = (len(needed_image_ids) - processed) / max(rate, 1e-6) / 60
        log(f"[progress] {processed}/{len(needed_image_ids)} "
            f"({100*processed/len(needed_image_ids):.2f}%)  "
            f"kept_regions={kept_regions}  image_groups={len(kept_image_groups)}  "
            f"rate={rate:.2f} imgs/s  eta={eta:.1f} min")
        if wandb_run:
            wandb_run.log({"processed": processed, "kept": kept_regions,
                           "image_groups": len(kept_image_groups),
                           "rate_imgs_per_s": rate})

    if processed % CHECKPOINT_EVERY == 0:
        with open(CHECKPOINT_PATH, "wb") as f:
            pickle.dump(STATE, f)
        log(f"[ckpt] saved at idx={idx}")

# Final checkpoint save (safe fallback)
with open(CHECKPOINT_PATH, "wb") as f:
    pickle.dump(STATE, f)

log(f"Done. processed={processed} kept_regions={kept_regions} "
    f"image_groups={len(kept_image_groups)}")
if kept_regions == 0:
    log("FATAL: kept_regions=0")
    sys.exit(1)

# ============================================================
# Build knowledge base (MEMORY-SAFE)
# ============================================================
counts = np.maximum(STATE["prototype_count"], 1).astype(np.float64)[:, None]
raw_protos = (STATE["prototype_sum"] / counts).astype(np.float32)

prototype_count_arr = STATE["prototype_count"]

# Free prototype_sum (~200 MB) - raw_protos already has the info
del STATE["prototype_sum"]
gc.collect()

log("Loading GloVe...")
word_emb = np.zeros((NUM_WORDS, WORD_DIM), dtype=np.float32)
found = np.zeros(NUM_WORDS, dtype=bool)
gl = set(words)
with open(GLOVE_PATH, "r", encoding="utf-8") as f:
    for line in f:
        parts = line.rstrip().split(" ")
        if len(parts) != WORD_DIM + 1:
            continue
        w = parts[0]
        if w not in gl:
            continue
        word_emb[W2I[w]] = np.asarray(parts[1:], dtype=np.float32)
        found[W2I[w]] = True
log(f"GloVe coverage: {found.sum()}/{NUM_WORDS}")

# ---- Drain sampled_feats word-by-word (memory-safe) ----
log("Stacking sampled features (memory-safe drain)...")
sampled = {}
_sf = STATE["sampled_feats"]
while _sf:
    w, lst = _sf.popitem()
    if lst:
        sampled[w] = np.stack(lst, axis=0).astype(np.float16)
    del lst
del _sf
gc.collect()

# Free STATE (still holds prototype_count reference? No — prototype_count_arr kept it alive)
del STATE
gc.collect()
log(f"sampled words: {len(sampled)}")

# ---- Free large indexing structures (~1-2 GB) ----
del image_to_objects
del needed_image_ids
gc.collect()
log("Freed image_to_objects, needed_image_ids")

knowledge = {
    "words": words,
    "word_to_index": W2I,
    "word_embeddings": word_emb,
    "glove_found": found,
    "raw_prototypes": raw_protos,
    "prototype_count": prototype_count_arr,
    "sampled_features": sampled,
    "config": dict(
        region_dim=REGION_DIM, word_dim=WORD_DIM,
        max_feats_per_word=MAX_FEATS_PER_WORD,
        min_word_freq=MIN_WORD_FREQ, num_words=NUM_WORDS,
        method="direct_roi_heads",
        max_images=MAX_IMAGES,
        max_image_groups=MAX_IMAGE_GROUPS,
        n_image_groups=len(kept_image_groups),
    ),
    "image_groups": kept_image_groups,
}

# ---- Delete checkpoint BEFORE save to avoid disk peak ----
# State is fully in RAM; we no longer need the on-disk checkpoint.
if os.path.exists(CHECKPOINT_PATH):
    ckpt_gb = os.path.getsize(CHECKPOINT_PATH) / 1024**3
    os.remove(CHECKPOINT_PATH)
    log(f"Deleted checkpoint ({ckpt_gb:.2f} GB freed)")

# ---- Save KB (only ~6.3 GB used now) ----
log(f"Saving KB ({len(kept_image_groups)} image_groups, {len(sampled)} sampled words)...")
with open(KB_PATH, "wb") as f:
    pickle.dump(knowledge, f)
kb_gb = os.path.getsize(KB_PATH) / 1024**3
log(f"KB: {KB_PATH} ({kb_gb:.2f} GB)")

if wandb_run:
    art = wandb.Artifact(name="mask-knowledge-base", type="knowledge-base",
                         metadata=knowledge["config"])
    art.add_file(KB_PATH)
    wandb_run.log_artifact(art, aliases=["latest", "final"])
    wandb_run.finish()
log("OK")
