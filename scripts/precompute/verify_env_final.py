
import sys
import numpy as np
import torch

print(f"Python:          {sys.version.split()[0]}")
print(f"NumPy:           {np.__version__}")
print(f"PyTorch:         {torch.__version__}")
print(f"CUDA available:  {torch.cuda.is_available()}")

from PIL import Image
print(f"Pillow:          {Image.__version__}")

import detectron2
print(f"Detectron2:      {detectron2.__version__}")

from detectron2.modeling.roi_heads.fast_rcnn import FastRCNNOutputs
print(f"FastRCNNOutputs: {FastRCNNOutputs.__name__}")

from bua.caffe.modeling.layers.nms import (
    nms, batched_nms, nms_rotated, box_iou, roi_align, roi_pool,
)
print("BUA nms shim:    OK")

from bua.config import get_cfg
cfg = get_cfg()
print("bua.config:      OK")

from bua.modeling import build_model
print("bua.modeling:    OK")

from bua.checkpoint import DetectionCheckpointer
print("bua.checkpoint:  OK")

print()
print("=" * 60)
print("ENV VERIFICATION: ALL OK")
print("=" * 60)
