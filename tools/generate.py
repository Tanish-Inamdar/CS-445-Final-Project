"""Deterministic original synthetic assets; run from any directory."""
import json, math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import cv2
ROOT = Path(__file__).resolve().parents[1]
for p in ['synthetic','furniture','masks','previews','real/rooms','real/calibration']:
    (ROOT/p).mkdir(parents=True, exist_ok=True)
def savej(path, obj):
    (ROOT/path).write_text(json.dumps(obj, indent=2)+'\n')
def camera(eye, target, f=850):
    eye=np.array(eye,dtype=float); forward=np.array(target)-eye; forward/=np.linalg.norm(forward)
    right=np.cross(forward,[0,0,1]); right/=np.linalg.norm(right)
    down=np.cross(forward,right); R=np.array([right,down,forward])
    K=np.array([[f,0,480],[0,f,360],[0,0,1.]])
    return K@np.column_stack([R,-R@eye])
def project(P, pts):
    pts=np.asarray(pts); q=np.column_stack([pts,np.ones(len(pts))])@P.T
    return q[:,:2]/q[:,2:3]
def polygon(draw,P,pts,color):
    draw.polygon([tuple(p) for p in project(P,pts)], fill=color)
def box(draw,P,x,y,z,w,d,h,color):
    r,g,b=color
    faces=[([(x,y,z),(x+w,y,z),(x+w,y,z+h),(x,y,z+h)],.78),
           ([(x+w,y,z),(x+w,y+d,z),(x+w,y+d,z+h),(x+w,y,z+h)],.60),
           ([(x,y,z+h),(x+w,y,z+h),(x+w,y+d,z+h),(x,y+d,z+h)],1.)]
    for pts,s in faces: polygon(draw,P,pts,tuple(int(c*s) for c in color))
world=np.array([[0,0],[2,0],[2,2],[0,2],[1,1],[1.5,.5],[.4,1.4],[1.6,1.6]])
metadata=[]
for name,w,d,h,col in [('chair',.8,.75,.9,(90,145,162)),('sofa',1.9,.85,.85,(187,132,91)),('table',1.1,.65,.45,(150,109,66))]:
    P=camera([3,-5,2.7],[0,0,.4],700)
    im=Image.new('RGBA',(960,720)); dr=ImageDraw.Draw(im)
    x=-w/2;y=-d/2
    for lx in [x+.05,x+w-.10]:
        for ly in [y+.05,y+d-.10]: box(dr,P,lx,ly,0,.05,.05,.30 if name!='table' else h-.07,(65,53,44))
    if name=='table': box(dr,P,x,y,h-.07,w,d,.07,col)
    else:
        box(dr,P,x,y,.28,w,d,.17,col)
        box(dr,P,x,y+d-.14,.45,w,.14,h-.45,col)
        box(dr,P,x,y,.40,.12,d,.22,col);box(dr,P,x+w-.12,y,.40,.12,d,.22,col)
    bbox=im.getbbox(); crop=im.crop((bbox[0]-10,bbox[1]-10,bbox[2]+10,bbox[3]+10))
    anchor=project(P,[[0,0,0]])[0]-[bbox[0]-10,bbox[1]-10]
    top=project(P,[[0,0,h]])[0]-[bbox[0]-10,bbox[1]-10]
    crop.save(ROOT/f'furniture/{name}.png')
    metadata.append(dict(id=name,image=f'furniture/{name}.png',width_m=w,depth_m=d,height_m=h,dimensions_source='assumed synthetic design',anchor_pixel=anchor.tolist(),height_top_pixel=top.tolist(),height_pixels=float(anchor[1]-top[1]),anchor_definition='projection of footprint center on floor; may lie inside silhouette',view='fixed front-right elevated view; 2D rotation does not simulate a new 3D view'))
savej('furniture/metadata.json',metadata)
views=[([3,-4,2.8],[1,1,.25]),([-1.5,-4,2.4],[1,1,.25]),([1,-4,3.4],[1,1,.2]),([3.8,-3,2.2],[1,1,.3]),([-.8,-5,1.9],[1,1,.3])]
thumbs=[]
for idx,(eye,target) in enumerate(views,1):
    sid=f'room{idx:02}';P=camera(eye,target);H=P[:,[0,1,3]];H/=H[2,2]
    im=Image.new('RGB',(960,720),(226,223,215));dr=ImageDraw.Draw(im)
    polygon(dr,P,[(-3,4,0),(5,4,0),(5,4,3),(-3,4,3)],(202,213,217))
    polygon(dr,P,[(-3,-2,0),(5,-2,0),(5,4,0),(-3,4,0)],(190,169,137))
    for t in np.arange(-2,4.01,.5):
        q=project(P,[[-3,t,0],[5,t,0]]);dr.line([tuple(a) for a in q],fill=(153,136,112),width=2)
    for t in np.arange(-3,5.01,.5):
        q=project(P,[[t,-2,0],[t,4,0]]);dr.line([tuple(a) for a in q],fill=(153,136,112),width=2)
    pix=project(P,np.column_stack([world,np.zeros(len(world))]))
    for j,(u,v) in enumerate(pix):
        color=(25,87,194) if j<4 else (196,48,49)
        dr.ellipse((u-6,v-6,u+6,v+6),fill=color);dr.text((u+9,v-10),chr(65+j),fill=(15,15,15))
    base=[.1,2.25,0];top=[.1,2.25,1]
    bp,tp=project(P,[base,top]);dr.line([tuple(bp),tuple(tp)],fill=(255,232,50),width=7)
    dr.text(tuple(tp+[8,0]),'1 meter',fill=(25,25,25))
    mask=Image.new('RGB',im.size);md=ImageDraw.Draw(mask)
    # Existing foreground pedestal, with exact binary segmentation.
    box(dr,P,1.35,.25,0,.32,.32,.65,(79,106,85))
    box(md,P,1.35,.25,0,.32,.32,.65,(255,255,255))
    # Convert shaded mask to binary foreground membership.
    mask=mask.convert('L').point(lambda v:255 if v else 0);mask.save(ROOT/f'masks/{sid}_occlusion.png')
    floor=Image.new('L',im.size);polygon(ImageDraw.Draw(floor),P,[(-3,-2,0),(5,-2,0),(5,4,0),(-3,4,0)],255)
    floor=np.array(floor);floor[np.array(mask)>0]=0;Image.fromarray(floor).save(ROOT/f'masks/{sid}_floor.png')
    im.save(ROOT/f'synthetic/{sid}.png')
    ann=dict(id=sid,source='synthetic pinhole rendering, NOT a real photograph',image=f'synthetic/{sid}.png',image_width=960,image_height=720,units='meters',coordinate_system='X right along floor, Y away along floor, Z vertical; pixels u right/v down',calibration=dict(labels=list('ABCD'),world_points=world[:4].tolist(),image_points=pix[:4].tolist()),test=dict(labels=list('EFGH'),world_points=world[4:].tolist(),image_points=pix[4:].tolist()),height_reference=dict(height_meters=1.,world_base=base[:2],base_pixel=bp.tolist(),top_pixel=tp.tolist()),ground_truth=dict(camera_projection_3x4=P.tolist(),floor_homography_world_to_image=H.tolist()),occlusion_mask=f'masks/{sid}_occlusion.png',floor_mask=f'masks/{sid}_floor.png',placement=dict(world_base=[1.,1.],furniture_id='chair'))
    savej(f'synthetic/{sid}.json',ann)
    # Upright billboard demo, exact camera-derived height at chosen floor point.
    asset=metadata[0];sprite=Image.open(ROOT/asset['image']);a=np.array(asset['anchor_pixel']);height=project(P,[[1,1,0],[1,1,asset['height_m']]])
    scale=(height[0,1]-height[1,1])/asset['height_pixels'];sprite=sprite.resize((round(sprite.width*scale),round(sprite.height*scale)),Image.Resampling.LANCZOS)
    pos=tuple(np.round(height[0]-a*scale).astype(int));comp=im.convert('RGBA');comp.alpha_composite(sprite,dest=pos)
    comp=Image.composite(im.convert('RGBA'),comp,mask);comp.convert('RGB').save(ROOT/f'previews/{sid}_placement.jpg')
    thumb=comp.convert('RGB');thumb.thumbnail((480,360));ImageDraw.Draw(thumb).text((12,12),f'{sid} - SYNTHETIC',fill='black');thumbs.append(thumb)
    template=dict(id=f'real_room{idx:02}',source='real photograph - collection pending',image=f'real/rooms/room{idx:02}.jpg',image_width=None,image_height=None,calibration=dict(labels=list('ABCD'),world_points=world[:4].tolist(),image_points=[[None,None] for _ in range(4)]),test=dict(labels=list('EFGH'),world_points=world[4:].tolist(),image_points=[[None,None] for _ in range(4)]),height_reference=dict(height_meters=None,world_base=[None,None],base_pixel=[None,None],top_pixel=[None,None]),notes='World coordinates are a suggested tape layout; replace with measured coordinates. Never treat null values as annotations.')
    savej(f'real/calibration/room{idx:02}.json',template)
canvas=Image.new('RGB',(1440,720),'white')
for i,t in enumerate(thumbs):canvas.paste(t,((i%3)*480,(i//3)*360))
canvas.save(ROOT/'previews/contact_sheet.jpg')
savej('manifest.json',dict(version='1.0',synthetic_rooms=5,real_photographs=0,furniture_assets=3,calibration_points_per_scene=4,held_out_points_per_scene=4,license='CC0-1.0 for original generated images and annotations',generator='tools/generate.py',seed='deterministic; no random sampling'))
print('Generated 5 synthetic scenes, 3 transparent assets, masks, previews, and 5 unfilled real-data templates.')
