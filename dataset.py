"""COCO reader with OpenCV resize, normalization and affine bbox handling."""
import json, random
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

def affine_image_and_box(image, bbox, angle=0, scale=1.0, tx=0, ty=0):
    h,w=image.shape[:2]
    M=cv2.getRotationMatrix2D((w/2,h/2), angle, scale)
    M[0,2]+=tx; M[1,2]+=ty
    warped=cv2.warpAffine(image,M,(w,h),borderMode=cv2.BORDER_REFLECT)
    x,y,bw,bh=bbox
    corners=np.array([[x,y,1],[x+bw,y,1],[x,y+bh,1],[x+bw,y+bh,1]],dtype=np.float32)
    moved=corners @ M.T
    x1=max(0,float(moved[:,0].min())); y1=max(0,float(moved[:,1].min()))
    x2=min(float(w),float(moved[:,0].max())); y2=min(float(h),float(moved[:,1].max()))
    return warped,[x1,y1,max(0,x2-x1),max(0,y2-y1)]

class COCEDataset(Dataset):
    def __init__(self, annotation_file="data/annotations.json", image_dir="data/images",
                 image_size=128, augment=False):
        self.data=json.loads(Path(annotation_file).read_text())
        self.image_dir=Path(image_dir); self.image_size=image_size; self.augment=augment
        self.images={x["id"]:x for x in self.data["images"]}
        self.items=[a for a in self.data["annotations"] if a["bbox"][2]>0 and a["bbox"][3]>0]
        self.cat_to_idx={c["id"]:i for i,c in enumerate(self.data["categories"])}
    def __len__(self): return len(self.items)
    def __getitem__(self,index):
        ann=self.items[index]; meta=self.images[ann["image_id"]]
        img=cv2.imread(str(self.image_dir/meta["file_name"]))
        if img is None: raise FileNotFoundError(meta["file_name"])
        box=list(map(float,ann["bbox"]))
        if self.augment:
            img,box=affine_image_and_box(img,box,angle=random.uniform(-12,12),
                scale=random.uniform(.9,1.1),tx=random.uniform(-5,5),ty=random.uniform(-5,5))
        x,y,w,h=box; H,W=img.shape[:2]
        x1,y1=max(0,int(x)),max(0,int(y)); x2,y2=min(W,int(x+w)),min(H,int(y+h))
        crop=img[y1:y2,x1:x2]
        if crop.size==0: crop=img
        crop=cv2.resize(crop,(self.image_size,self.image_size))
        crop=cv2.cvtColor(crop,cv2.COLOR_BGR2RGB).astype("float32")/255.0
        crop=(crop-np.array([.485,.456,.406],dtype=np.float32))/np.array([.229,.224,.225],dtype=np.float32)
        tensor=torch.from_numpy(crop.transpose(2,0,1)).float()
        label=self.cat_to_idx[ann["category_id"]]
        return tensor,torch.tensor(label,dtype=torch.long)
