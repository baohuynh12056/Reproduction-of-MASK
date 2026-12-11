
import os, sys, json, pickle, glob, time
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

# ---- Patch make_stage (accept keyword args) ----
import detectron2.modeling as _d2_m
import detectron2.modeling.backbone.resnet as _d2_r

def _pm(block_class=None, num_blocks=None, first_stride=1, *,
        in_channels=None, out_channels=None, **kwargs):
    if block_class is None or num_blocks is None:
        raise ValueError(f"_pm needs block_class & num_blocks")
    if in_channels is None or out_channels is None:
        raise ValueError(f"_pm needs in_channels & out_channels")
    blocks = []
    for i in range(num_blocks):
        blocks.append(block_class(
            in_channels=in_channels if i == 0 else out_channels,
            out_channels=out_channels,
            stride=first_stride if i == 0 else 1,
            **kwargs,
        ))
    return blocks

_d2_m.make_stage = _pm
_d2_r.make_stage = _pm

from bua.config import get_cfg
from bua.modeling import build_model
from bua.checkpoint import DetectionCheckpointer
from detectron2.structures import Boxes, Instances, ImageList
import detectron2.data.transforms as T
import bua.caffe.modeling.backbone as _bb
_bb.make_stage = _pm

BUA_WEIGHTS = os.environ["BUA_WEIGHTS"]
BUA_CONFIG  = os.environ["BUA_CONFIG"]
IMG_DIR     = os.environ["IMG_DIR"]
IMG_LIST    = os.environ["IMG_LIST"]
OUT_PATH    = os.environ["OUT_PATH"]
MAX_BOXES   = int(os.environ.get("MAX_BOXES", "36"))
CONF_THRESH = float(os.environ.get("CONF_THRESH", "0.2"))

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

cfg = get_cfg()
cfg.merge_from_file(BUA_CONFIG)
cfg.MODEL.WEIGHTS = BUA_WEIGHTS
cfg.MODEL.BUA.EXTRACT_FEATS = True
cfg.MODEL.BUA.ATTRIBUTE_ON   = False
cfg.MODEL.EXTRACT_FEATS      = True
cfg.MODEL.EXTRACT_MODE       = 3
cfg.MODEL.BUA.EXTRACTOR.MODE = 3
cfg.MODEL.BUA.EXTRACTOR.CONF_THRESH = CONF_THRESH
cfg.TEST.DETECTIONS_PER_IMAGE       = 100
cfg.MODEL.DEVICE = DEVICE
cfg.freeze()

model = build_model(cfg)
DetectionCheckpointer(model).load(cfg.MODEL.WEIGHTS)
model.eval().to(DEVICE)
print("Model ready.", flush=True)

aug = T.ResizeShortestEdge(short_edge_length=cfg.INPUT.MIN_SIZE_TEST,
                            max_size=cfg.INPUT.MAX_SIZE_TEST)

# ---- CRITICAL: NO preprocess() — MATCH Phase 1 ----
# Phase 1 extract() fed raw [0,255] BGR to backbone, so we must do the same.
# Skipping PIXEL_MEAN subtraction ensures eval features are in same
# distribution as the KB features PAE was trained on.
# -----------------------------------------------------

with open(IMG_LIST) as f:
    img_filenames = json.load(f)
print(f"Extracting features for {len(img_filenames)} images "
      f"(MAX_BOXES={MAX_BOXES}, CONF_THRESH={CONF_THRESH})...", flush=True)

results = {}
n_ok = 0; n_empty = 0; n_path_miss = 0; n_exc = 0
error_samples = []

with torch.no_grad():
    for fname in tqdm(img_filenames, desc="Extract", file=sys.stderr):
        fpath = os.path.join(IMG_DIR, fname)
        if not os.path.exists(fpath):
            n_path_miss += 1
            continue
        try:
            img = np.array(Image.open(fpath).convert("RGB"))[:, :, ::-1].copy()
            h0, w0 = img.shape[:2]
            tr = aug.get_transform(img).apply_image(img)
            h1, w1 = tr.shape[:2]
            im_scale = float(h1) / float(h0)

            # ---- NO PREPROCESS — MATCH Phase 1 exactly ----
            inp = torch.as_tensor(
                tr.astype("float32").transpose(2, 0, 1)
            ).to(DEVICE)
            # ------------------------------------------------

            images = ImageList.from_tensors([inp], model.backbone.size_divisibility)
            images.image_scales = [im_scale]

            features = model.backbone(images.tensor)
            if model.resnet_version == 2:
                for f in features:
                    out = model.roi_heads.res5[0].norm(features[f])
                    features[f] = F.relu_(out)

            proposals, _ = model.proposal_generator(images, features, None)
            prop = proposals[0]

            # Handle 'scores' vs 'objectness_logits'
            scores = None
            if prop.has("scores"):
                scores = prop.scores
            elif prop.has("objectness_logits"):
                scores = torch.sigmoid(prop.objectness_logits)

            if scores is not None:
                keep = scores >= CONF_THRESH
                if keep.sum() == 0:
                    results[fname] = np.zeros((0, 2048), dtype=np.float32)
                    n_empty += 1
                    continue
                prop = prop[keep]
                scores = scores[keep]

            if len(prop) > MAX_BOXES:
                if scores is not None:
                    top_idx = torch.topk(scores, MAX_BOXES).indices
                else:
                    top_idx = torch.arange(MAX_BOXES, device=DEVICE)
                prop = prop[top_idx]

            result = model.roi_heads(images, features, [prop], None)
            _, _, feats_list = result
            feats = feats_list[0]
            if feats.dim() == 4:
                feats = feats.mean(dim=[2, 3])
            elif feats.dim() == 3:
                feats = feats.mean(dim=-1)
            results[fname] = feats.cpu().numpy().astype(np.float32)
            n_ok += 1
        except Exception as e:
            n_exc += 1
            if len(error_samples) < 5:
                error_samples.append(f"{fname}: {type(e).__name__}({e})")

with open(OUT_PATH, "wb") as f:
    pickle.dump(results, f)

print(f"\nExtraction stats:", flush=True)
print(f"  n_total:     {len(img_filenames)}")
print(f"  n_ok:        {n_ok}")
print(f"  n_empty:     {n_empty}")
print(f"  n_path_miss: {n_path_miss}")
print(f"  n_exc:       {n_exc}")
if error_samples:
    for s in error_samples:
        print(f"    {s}")

n_feats = [len(v) for v in results.values() if len(v) > 0]
if n_feats:
    print(f"\nRegion stats: mean={np.mean(n_feats):.1f}, "
          f"min={min(n_feats)}, max={max(n_feats)}")
