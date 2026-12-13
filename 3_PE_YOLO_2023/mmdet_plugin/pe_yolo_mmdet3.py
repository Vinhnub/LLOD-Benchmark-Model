from typing import Tuple
from torch import Tensor

from mmdet.models.detectors.single_stage import SingleStageDetector
from mmdet.registry import MODELS
from mmdet.utils import ConfigType, OptConfigType, OptMultiConfig


@MODELS.register_module(force=True)
class PE_YOLOV3(SingleStageDetector):
    """PE-YOLO detector (PENet pre-encoder + YOLOv3) ported cleanly to MMDetection 3.x."""

    def __init__(
        self,
        backbone: ConfigType,
        neck: ConfigType,
        bbox_head: ConfigType,
        pre_encoder: ConfigType,
        train_cfg: OptConfigType = None,
        test_cfg: OptConfigType = None,
        data_preprocessor: OptConfigType = None,
        init_cfg: OptMultiConfig = None,
    ) -> None:
        super().__init__(
            backbone=backbone,
            neck=neck,
            bbox_head=bbox_head,
            train_cfg=train_cfg,
            test_cfg=test_cfg,
            data_preprocessor=data_preprocessor,
            init_cfg=init_cfg,
        )
        self.pre_encoder = MODELS.build(pre_encoder)

    def extract_feat(self, batch_inputs: Tensor) -> Tuple[Tensor]:
        out = self.pre_encoder(batch_inputs)
        if isinstance(out, (tuple, list)):
            x = out[-1]
        else:
            x = out
        x = self.backbone(x)
        if self.with_neck:
            x = self.neck(x)
        return x
