import csv
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from .transforms import transform

IGNORE = 255

class CamVidDataset(Dataset):
    def __init__(self, root, split, height=360, width=480, ignore_class='Void', augment=False):
        self.root = Path(root)
        self.height, self.width, self.augment = height, width, augment
        with (self.root / 'class_dict.csv').open(newline='') as f:
            rows = list(csv.DictReader(f))
        self.names = [r['name'] for r in rows if r['name'] != ignore_class]
        self.colors = [tuple(int(r[k]) for k in ('r','g','b')) for r in rows]
        self.lookup = np.full(1 << 24, -1, dtype=np.int16)
        for r, (red, green, blue) in zip(rows, self.colors):
            self.lookup[(red << 16) | (green << 8) | blue] = (
                IGNORE if r['name'] == ignore_class else self.names.index(r['name']))
        self.paths = sorted((self.root / split).glob('*.png'))
        labels = self.root / f'{split}_labels'
        self.masks = []
        for p in self.paths:
            candidates = [labels / p.name, labels / f'{p.stem}_L.png']
            match = next((q for q in candidates if q.exists()), None)
            if match is None:
                raise FileNotFoundError(f'Missing mask for {p}')
            self.masks.append(match)
        if not self.paths:
            raise ValueError(f'Empty split: {split}')

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as im, Image.open(self.masks[index]) as mask:
            x, rgb = transform(im.convert('RGB'), mask.convert('RGB'), self.height,
                               self.width, self.augment)
        rgb = rgb.astype(np.int32)
        ids = self.lookup[(rgb[...,0] << 16) | (rgb[...,1] << 8) | rgb[...,2]]
        if (ids < 0).any():
            colors, counts = np.unique(rgb[ids < 0], axis=0, return_counts=True)
            details = ', '.join(f'{tuple(int(channel) for channel in color)}: {count}'
                                for color, count in zip(colors[:10], counts[:10]))
            extra = f' (and {len(colors) - 10} more)' if len(colors) > 10 else ''
            raise ValueError(f'Unknown mask colors in {self.masks[index]}: {details}{extra}')
        return x, torch.from_numpy(ids.astype(np.int64))
