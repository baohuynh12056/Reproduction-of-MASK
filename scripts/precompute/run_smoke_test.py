
import os, sys, json
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

BUA_WEIGHTS   = os.environ["BUA_WEIGHTS"]
BUA_CONFIG    = os.environ["BUA_CONFIG"]
VG_IMAGE_DIR1 = os.environ["VG_IMAGE_DIR1"]
VG_IMAGE_DIR2 = os.environ["VG_IMAGE_DIR2"]
VG_ANNOT_FILE = os.environ["VG_ANNOT_FILE"]
REGION_DIM    = int(os.environ["REGION_DIM"])

def log(*a):
    print(*a, file=sys.stderr, flush=True)

# --- Patch make_stage BEFORE importing bua ---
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

from bua.config import get_cfg
from bua.modeling import build_model
from bua.checkpoint import DetectionCheckpointer
from detectron2.structures import Boxes, Instances, ImageList
import detectron2.data.transforms as T
import bua.caffe.modeling.backbone as _bua_bb
_bua_bb.make_stage = _patched_make_stage

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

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

def _resolve(i):
    for base in (VG_IMAGE_DIR1, VG_IMAGE_DIR2):
        for c in (f"{i}.jpg", f"{i}.JPEG", f"{i}.png"):
            p = os.path.join(base, c)
            if os.path.exists(p):
                return p
    return None

# --- Build model ---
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
def extract_direct(img_path, gt_boxes_orig):
    """Direct roi_heads call — bypasses RPN, uses GT boxes."""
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
    # GT boxes are in ORIGINAL coords -> scale to transformed coords
    inst = Instances((h1, w1))
    inst.proposal_boxes = Boxes(gt_t * im_scale)

    result = model.roi_heads(images, features, [inst], None)
    return result, im_scale

def parse_direct(result, im_scale):
    """Extractor mode 1/3 -> (boxes, probs, feats_list)."""
    if not isinstance(result, tuple) or len(result) != 3:
        raise RuntimeError(f"Unexpected result type: {type(result)}")
    boxes, probs, feats_list = result
    feats = feats_list[0]
    if feats.dim() == 4:
        feats = feats.mean(dim=[2, 3])
    elif feats.dim() == 3:
        feats = feats.mean(dim=-1)
    if isinstance(boxes, list) and len(boxes) > 0:
        b = boxes[0]
        if hasattr(b, "tensor"):
            b = b.tensor
        b = b.detach().cpu().numpy()
    elif isinstance(boxes, torch.Tensor):
        b = boxes.detach().cpu().numpy()
    else:
        b = None
    if b is not None:
        b = b / im_scale  # back to original coords
    return feats.cpu().numpy(), b

import random
random.seed(42)
sample_ids = [int(x["image_id"]) for x in random.sample(vg_objects[:3000], 3)]
id_to_objs = {int(x["image_id"]): x.get("objects", []) for x in vg_objects}

log("")
log("=" * 70)
log("SMOKE TEST — direct roi_heads call with GT boxes")
log("=" * 70)

total_regions = 0
total_ok = 0

for img_id in sample_ids:
    p = _resolve(img_id)
    if p is None:
        continue
    objs = id_to_objs.get(img_id, [])
    gt = [_bbox_xyxy(o) for o in objs]
    gt = [g for g in gt if g is not None]
    if not gt:
        continue
    gt_arr = np.asarray(gt, dtype=np.float32)

    try:
        result, im_scale = extract_direct(p, gt_arr)
        feats, boxes = parse_direct(result, im_scale)
        total_regions += len(feats)
        assert feats.shape == (len(gt_arr), REGION_DIM), \
            f"shape mismatch: {feats.shape} vs {(len(gt_arr), REGION_DIM)}"
        assert boxes is not None and len(boxes) == len(gt_arr)
        total_ok += 1
        log(f"  image {img_id}: feats={feats.shape}, boxes={boxes.shape} ✓")
    except Exception as e:
        log(f"  image {img_id}: ERROR: {e}")
        import traceback
        traceback.print_exc()

log("")
log(f"Smoke test: {total_ok}/3 images OK, {total_regions} regions extracted")

if total_ok == 0:
    log("FATAL: smoke test failed")
    sys.exit(1)

# Write winner config — always use direct roi_heads with scaled boxes
with open(os.environ.get("WINNER_CONFIG_PATH", "/kaggle/working/MASK/configs/precompute/winner_config.json"), "w") as f:
    json.dump({"method": "direct_roi_heads", "coord": "scaled"}, f)

log("Wrote winner_config.json: {method: direct_roi_heads, coord: scaled}")
log("DONE")
