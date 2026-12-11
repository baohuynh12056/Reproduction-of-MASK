
import os, sys, json, pickle, numpy as np, torch
import torch.nn.functional as F
from PIL import Image

import detectron2.modeling as _d2m
import detectron2.modeling.backbone.resnet as _d2r
def _pm(block_class=None, num_blocks=None, first_stride=1, *,
        in_channels=None, out_channels=None, **kw):
    blocks = []
    for i in range(num_blocks):
        blocks.append(block_class(
            in_channels=in_channels if i == 0 else out_channels,
            out_channels=out_channels,
            stride=first_stride if i == 0 else 1, **kw))
    return blocks
_d2m.make_stage = _pm; _d2r.make_stage = _pm

from bua.config import get_cfg
from bua.modeling import build_model
from bua.checkpoint import DetectionCheckpointer
from detectron2.structures import Boxes, Instances, ImageList
import detectron2.data.transforms as T
import bua.caffe.modeling.backbone as _bb
_bb.make_stage = _pm

BUA_WEIGHTS = os.environ["BUA_WEIGHTS"]
BUA_CONFIG  = os.environ["BUA_CONFIG"]
MODE        = os.environ["MODE"]              # "gt" or "rpn"
IMG_DIR     = os.environ["IMG_DIR"]
IMG_LIST    = os.environ["IMG_LIST"]          # JSON: list of image filenames
BOX_DIR     = os.environ.get("BOX_DIR", "")   # dir with per-image GT boxes (for GT mode)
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
print(f"[BUA] mode={MODE}  ready", flush=True)

aug = T.ResizeShortestEdge(short_edge_length=cfg.INPUT.MIN_SIZE_TEST,
                            max_size=cfg.INPUT.MAX_SIZE_TEST)

with open(IMG_LIST) as f:
    img_filenames = json.load(f)

results = {}
with torch.no_grad():
    for fname in img_filenames:
        fpath = os.path.join(IMG_DIR, fname)
        if not os.path.exists(fpath): continue
        try:
            img = np.array(Image.open(fpath).convert("RGB"))[:, :, ::-1].copy()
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
                    features[f] = F.relu_(model.roi_heads.res5[0].norm(features[f]))

            if MODE == "gt":
                # Load pre-extracted GT boxes from JSON (one per image)
                with open(os.path.join(BOX_DIR, fname.replace(".jpg", ".json"))) as f:
                    gt = np.asarray(json.load(f), dtype=np.float32)  # [K, 4]
                inst = Instances((h1, w1))
                inst.proposal_boxes = Boxes(
                    torch.from_numpy(gt).to(DEVICE) * im_scale)
                result = model.roi_heads(images, features, [inst], None)
                _, _, feats_list = result
                feats = feats_list[0]
            else:  # "rpn"
                proposals, _ = model.proposal_generator(images, features, None)
                prop = proposals[0]
                if prop.has("scores"):
                    scores = prop.scores
                elif prop.has("objectness_logits"):
                    scores = torch.sigmoid(prop.objectness_logits)
                else:
                    scores = None
                if scores is not None:
                    keep = scores >= CONF_THRESH
                    if keep.sum() == 0:
                        results[fname] = np.zeros((0, 2048), dtype=np.float32)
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
        except Exception as e:
            print(f"  {fname}: {type(e).__name__}({e})", flush=True)

with open(OUT_PATH, "wb") as f:
    pickle.dump(results, f)
print(f"[BUA] mode={MODE} done, saved {len(results)} images", flush=True)
