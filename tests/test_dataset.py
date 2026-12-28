from PIL import Image
import pytest
from edgeseg.dataset import CamVidDataset

def test_rgb_mask(tmp_path):
    (tmp_path/'class_dict.csv').write_text('name,r,g,b\nRoad,128,0,0\nVoid,0,0,0\n')
    for name in ['train','train_labels']:
        (tmp_path/name).mkdir()
    Image.new('RGB',(2,2)).save(tmp_path/'train/a.png')
    Image.new('RGB',(2,2),(128,0,0)).save(tmp_path/'train_labels/a.png')
    ds=CamVidDataset(tmp_path,'train',2,2)
    x,y=ds[0]
    assert x.shape==(3,2,2)
    assert y.unique().tolist()==[0]

def test_configured_height_and_width_order(tmp_path):
    (tmp_path/'class_dict.csv').write_text('name,r,g,b\nRoad,128,0,0\n')
    for name in ['train','train_labels']:
        (tmp_path/name).mkdir()
    Image.new('RGB',(2,2)).save(tmp_path/'train/a.png')
    Image.new('RGB',(2,2),(128,0,0)).save(tmp_path/'train_labels/a.png')
    x,y=CamVidDataset(tmp_path,'train',height=3,width=5)[0]
    assert x.shape == (3,3,5)
    assert y.shape == (3,5)

def test_unknown_mask_color_reports_rgb_value(tmp_path):
    (tmp_path/'class_dict.csv').write_text('name,r,g,b\nRoad,128,0,0\n')
    for name in ['train','train_labels']:
        (tmp_path/name).mkdir()
    Image.new('RGB',(2,2)).save(tmp_path/'train/a.png')
    Image.new('RGB',(2,2),(1,2,3)).save(tmp_path/'train_labels/a.png')
    with pytest.raises(ValueError, match=r'\(1, 2, 3\): 4'):
        CamVidDataset(tmp_path,'train',2,2)[0]

def test_nearby_mask_color_maps_to_closest_palette_class(tmp_path):
    (tmp_path/'class_dict.csv').write_text('name,r,g,b\nRoad,128,0,0\nSidewalk,0,0,128\n')
    for name in ['train','train_labels']:
        (tmp_path/name).mkdir()
    Image.new('RGB',(2,2)).save(tmp_path/'train/a.png')
    Image.new('RGB',(2,2),(128,0,10)).save(tmp_path/'train_labels/a.png')
    with pytest.warns(RuntimeWarning, match='Repaired 4 near-palette pixels'):
        _,mask=CamVidDataset(tmp_path,'train',2,2)[0]
    assert mask.unique().tolist() == [0]

def test_ambiguous_mask_color_is_ignored(tmp_path):
    (tmp_path/'class_dict.csv').write_text('name,r,g,b\nVoid,0,0,0\nPedestrian,64,64,0\n')
    for name in ['train','train_labels']:
        (tmp_path/name).mkdir()
    Image.new('RGB',(2,2)).save(tmp_path/'train/a.png')
    Image.new('RGB',(2,2),(32,32,0)).save(tmp_path/'train_labels/a.png')
    with pytest.warns(RuntimeWarning, match='ignored 4 ambiguous pixels'):
        _,mask=CamVidDataset(tmp_path,'train',2,2)[0]
    assert mask.unique().tolist() == [255]
