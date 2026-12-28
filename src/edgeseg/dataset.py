import csv
import warnings
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from .transforms import transform

IGNORE = 255

class CamVidDataset(Dataset):
    def __init__(self, root, split, height=360, width=480, ignore_class='Void', augment=False,
                 mask_color_tolerance=64.0):
        self.root = Path(root)
        self.height, self.width, self.augment = height, width, augment
        self.mask_color_tolerance = mask_color_tolerance
        self._reported_color_repair = False
        with (self.root / 'class_dict.csv').open(newline='') as f:
            rows = list(csv.DictReader(f))
        self.names = [r['name'] for r in rows if r['name'] != ignore_class]
        self.color_names = [r['name'] for r in rows]
        self.color_ids = [IGNORE if r['name'] == ignore_class else self.names.index(r['name'])
                          for r in rows]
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
            invalid = ids < 0
            colors, inverse, counts = np.unique(rgb[invalid], axis=0, return_inverse=True,
                                                return_counts=True)
            palette = np.asarray(self.colors, dtype=np.float32)
            distances = np.linalg.norm(colors[:, None, :].astype(np.float32) -
                                       palette[None, :, :], axis=2)
            nearest = distances.argmin(axis=1)
            nearest_distance = distances[np.arange(len(colors)), nearest]
            ambiguous = ((np.partition(distances, 1, axis=1)[:, 1] - nearest_distance) < 1e-6
                         if len(self.colors) > 1 else np.zeros(len(colors), dtype=bool))
            rejected = nearest_distance > self.mask_color_tolerance
            if rejected.any():
                details = ', '.join(
                    f'{tuple(int(channel) for channel in colors[i])}: {counts[i]}, '
                    f'nearest {self.color_names[nearest[i]]} '
                    f'{tuple(self.colors[nearest[i]])} (distance {nearest_distance[i]:.1f})'
                    for i in np.flatnonzero(rejected)[:10])
                extra = f' (and {int(rejected.sum()) - 10} more)' if rejected.sum() > 10 else ''
                raise ValueError(f'Unknown or ambiguous mask colors in {self.masks[index]}: '
                                 f'{details}{extra}')
            repaired_ids = np.asarray(self.color_ids, dtype=np.int64)[nearest[inverse]]
            repaired_ids[ambiguous[inverse]] = IGNORE
            ids[invalid] = repaired_ids
            if not self._reported_color_repair:
                warnings.warn(
                    f'Repaired {int((~ambiguous).dot(counts))} near-palette pixels and ignored '
                    f'{int(ambiguous.dot(counts))} ambiguous pixels in {self.masks[index]} '
                    f'using mask_color_tolerance={self.mask_color_tolerance:g}',
                    RuntimeWarning, stacklevel=2)
                self._reported_color_repair = True
        return x, torch.from_numpy(ids.astype(np.int64))
