import os
import os.path as osp
from typing import List, Union

from mmengine.fileio import list_from_file
from mmdet.datasets.xml_style import XMLDataset
from mmdet.registry import DATASETS


@DATASETS.register_module(force=True)
class ExDarkVocDataset(XMLDataset):
    """ExDark dataset in VOC XML format supporting zero-copy separate img_root and ann_root."""

    METAINFO = {
        'classes': (
            'Bicycle', 'Boat', 'Bottle', 'Bus', 'Car', 'Cat',
            'Chair', 'Cup', 'Dog', 'Motorbike', 'People', 'Table'
        ),
        'palette': [
            (220, 20, 60), (119, 11, 32), (0, 0, 142), (0, 0, 230),
            (106, 0, 228), (0, 60, 100), (0, 80, 100), (0, 0, 70),
            (0, 0, 192), (250, 170, 30), (100, 170, 30), (220, 220, 0)
        ]
    }

    def __init__(self, img_subdir: str = '', ann_subdir: str = 'Annotations', **kwargs) -> None:
        super().__init__(img_subdir=img_subdir, ann_subdir=ann_subdir, **kwargs)
        self._metainfo['dataset_type'] = None

    def load_data_list(self) -> List[dict]:
        assert self._metainfo.get('classes', None) is not None, (
            '`classes` in `ExDarkVocDataset` cannot be None.'
        )
        self.cat2label = {cat: i for i, cat in enumerate(self._metainfo['classes'])}

        ann_root = self.data_root
        img_root = self.data_prefix.get('img_path', '') or os.environ.get('EXDARK_IMG_ROOT', '')

        data_list = []
        img_ids = list_from_file(self.ann_file, backend_args=self.backend_args)
        for img_id in img_ids:
            img_id = img_id.strip()
            if not img_id:
                continue
            stem_rel = osp.splitext(img_id)[0]
            if img_root:
                file_name = osp.join(img_root, self.img_subdir, img_id) if self.img_subdir else osp.join(img_root, img_id)
            else:
                file_name = osp.join(self.img_subdir, img_id) if self.img_subdir else img_id
            xml_path = osp.join(ann_root, self.ann_subdir, f'{stem_rel}.xml')

            raw_img_info = {
                'img_id': img_id,
                'file_name': file_name,
                'xml_path': xml_path,
            }
            data_list.append(self.parse_data_info(raw_img_info))
        return data_list

    def parse_data_info(self, img_info: dict) -> Union[dict, List[dict]]:
        # Temporarily ensure sub_data_root doesn't double-prefix absolute img_path
        data_info = super().parse_data_info(img_info)
        if osp.isabs(img_info['file_name']):
            data_info['img_path'] = img_info['file_name']
        return data_info
