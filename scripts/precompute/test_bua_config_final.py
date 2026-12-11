
from bua.config import get_cfg
cfg = get_cfg(caffe=True)
assert "RPN" in cfg.MODEL.BUA, "MODEL.BUA.RPN missing"
assert "ATTRIBUTE" in cfg.MODEL.BUA, "MODEL.BUA.ATTRIBUTE missing"
assert cfg.MODEL.BUA.CAFFE is True, "caffe flag wrong"

# Test yaml merge
cfg2 = get_cfg()
cfg2.merge_from_file(
    "/kaggle/working/bottom-up-attention.pytorch/"
    "configs/caffe/test-caffe-r101-fix36.yaml"
)
assert cfg2.MODEL.META_ARCHITECTURE == "GeneralizedBUARCNN", \
    f"unexpected: {cfg2.MODEL.META_ARCHITECTURE}"
assert cfg2.MODEL.BUA.RPN.CONV_OUT_CHANNELS == 512
print("  MODEL.META_ARCHITECTURE :", cfg2.MODEL.META_ARCHITECTURE)
print("  MODEL.BUA.RPN.CONV_OUT_CHANNELS :", cfg2.MODEL.BUA.RPN.CONV_OUT_CHANNELS)
print("  TEST.DETECTIONS_PER_IMAGE :", cfg2.TEST.DETECTIONS_PER_IMAGE)
print("  ✓ get_cfg() OK, yaml merge OK")
