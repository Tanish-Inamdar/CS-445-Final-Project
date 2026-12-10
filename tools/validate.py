"""Recover homographies using only A-D and score held-out E-H."""
import json
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
rows=[]
for file in sorted((ROOT/'synthetic').glob('*.json')):
    a=json.loads(file.read_text());c=a['calibration'];t=a['test']
    H,_=cv2.findHomography(np.array(c['world_points']),np.array(c['image_points']),method=0)
    pred=cv2.perspectiveTransform(np.array(t['world_points'],dtype=float)[None],H)[0]
    errors=np.linalg.norm(pred-np.array(t['image_points']),axis=1)
    assert max(errors)<.001
    P=np.array(a['ground_truth']['camera_projection_3x4'])
    hr=a['height_reference']
    for z,key in [(0,'base_pixel'),(hr['height_meters'],'top_pixel')]:
        q=P@np.array([*hr['world_base'],z,1]);assert np.allclose(q[:2]/q[2],hr[key])
    for group in ['calibration','test']:
        p=np.array(a[group]['image_points']);assert np.all(p>=0) and np.all(p[:,0]<960) and np.all(p[:,1]<720)
    mask=np.array(Image.open(ROOT/a['occlusion_mask']));assert set(np.unique(mask))=={0,255}
    rows.append(dict(scene=a['id'],mean_held_out_error_px=float(errors.mean()),max_held_out_error_px=float(errors.max())))
for a in json.loads((ROOT/'furniture/metadata.json').read_text()):
    im=Image.open(ROOT/a['image']);assert im.mode=='RGBA';alpha=np.array(im)[:,:,3];assert alpha.min()==0 and alpha.max()==255
    x,y=a['anchor_pixel'];assert 0<=x<im.width and 0<=y<im.height
report=dict(status='PASS',description='Ideal synthetic geometry check, not real-world accuracy. Fits A-D only; scores E-H.',scenes=rows)
(ROOT/'validation_report.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
