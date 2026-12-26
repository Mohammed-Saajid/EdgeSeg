from PIL import Image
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
