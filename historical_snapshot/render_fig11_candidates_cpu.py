#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
图11候选结果可视化（CPU版）

作用：
1. 直接读取已经生成的 /root/autodl-tmp/runs/fig49_manual_pick_pool/候选索引.csv；
2. 不重新筛201张测试图、不重新决定最终类别；
3. 使用正式A4 seed44模型仅对候选图做CPU推理，用于恢复空间结果：
   - 断股：真实分割Mask；
   - 异物/鸟巢：真实检测BBox；
   - 正常误报：显示误报结果；
   - 候选冲突：同时显示所有通过固定门控的候选；
4. 每个类别输出若干独立结果图 + 一张联系表，供人工挑选最终图11。

运行：
CPU_THREADS=16 TOPK=8 python /root/autodl-tmp/render_fig11_candidates_cpu.py
"""

from pathlib import Path
import os, math
import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

ROOT = Path('/root/autodl-tmp')
INDEX_CSV = Path(os.getenv('INDEX_CSV', str(ROOT/'runs/fig49_manual_pick_pool/候选索引.csv')))
OUT = Path(os.getenv('OUT', str(ROOT/'runs/fig11_candidate_results_cpu')))
TOPK = int(os.getenv('TOPK', '8'))
CPU_THREADS = int(os.getenv('CPU_THREADS', '16'))

SEG_WEIGHT = Path(os.getenv('SEG_WEIGHT', str(
    ROOT/'runs/stage7c_3seed_leakage_free_v3/seed_44/seg_training/seg_seed44/weights/best.pt'
)))
DET_WEIGHT = Path(os.getenv('DET_WEIGHT', str(
    ROOT/'runs/stage9b2a_matched_seed_pre_hn_baseline_training_v2/seed_44/det_training/baseline_det_seed44/weights/best.pt'
)))

THR = {'broken':0.30, 'foreign':0.25, 'bird':0.25}

CATEGORY_MAP = {
    'correct_broken':'01_正确断股',
    'correct_foreign':'02_正确异物',
    'correct_bird':'03_正确鸟巢',
    'correct_normal':'04_正常样本',
    'broken_miss':'05_断股漏检',
    'small_broken_miss':'05_断股漏检',
    'normal_fp':'06_正常结构误报',
    'normal_false_positive':'06_正常结构误报',
    'conflict':'07_候选冲突',
    'candidate_conflict':'07_候选冲突',
    'complex_bg':'08_复杂背景',
    'complex_background':'08_复杂背景',
}

NAME = {
    'broken':'Broken Strand',
    'foreign':'Foreign Object',
    'bird':'Bird Nest',
    'normal':'Normal',
    'reject':'No Accepted Anomaly',
    '':'N/A',
}

DEVICE='cpu'
torch.set_num_threads(max(1, CPU_THREADS))
try:
    torch.set_num_interop_threads(max(1, min(4, CPU_THREADS//4)))
except RuntimeError:
    pass


def norm_label(x):
    if pd.isna(x): return ''
    s=str(x).strip().lower().replace('-', '_').replace(' ', '_')
    mp={
        '0':'broken','0.0':'broken','broken':'broken','broken_strand':'broken','brokenstrand':'broken',
        '1':'foreign','1.0':'foreign','foreign':'foreign','foreign_object':'foreign','foreignobject':'foreign',
        '2':'bird','2.0':'bird','bird':'bird','bird_nest':'bird','birdnest':'bird',
        '3':'normal','3.0':'normal','normal':'normal',
        'review':'reject','reject':'reject','rejected':'reject','none':'reject','no_alarm':'reject'
    }
    return mp.get(s,s)


def font(size=20):
    for p in [
        '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc',
        '/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc',
        '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf']:
        if Path(p).is_file():
            return ImageFont.truetype(p,size=size)
    return ImageFont.load_default()


def read_rgb(p):
    a=cv2.imread(str(p),cv2.IMREAD_COLOR)
    if a is None: raise FileNotFoundError(p)
    return cv2.cvtColor(a,cv2.COLOR_BGR2RGB)


def save_rgb(p,a):
    p.parent.mkdir(parents=True,exist_ok=True)
    cv2.imwrite(str(p),cv2.cvtColor(a,cv2.COLOR_RGB2BGR))


def resolve_image(row):
    for c in ['image_path','image_path_raw','copied_path']:
        if c in row.index and pd.notna(row[c]):
            p=Path(str(row[c]))
            if p.is_file(): return p.resolve()
    return None


def stored_scores(row):
    def f(c):
        try:
            v=float(row[c]); return v if np.isfinite(v) else 0.0
        except Exception: return 0.0
    return {'broken':f('score_broken'),'foreign':f('score_foreign'),'bird':f('score_bird')}


def passed_classes(row):
    s=stored_scores(row)
    return [k for k in ['broken','foreign','bird'] if s[k]>=THR[k]]


def top_seg(result):
    boxes=getattr(result,'boxes',None)
    if boxes is None or len(boxes)==0: return None,None
    cls=boxes.cls.detach().float().cpu().numpy().astype(int)
    conf=boxes.conf.detach().float().cpu().numpy()
    ids=np.where(cls==0)[0]
    if len(ids)==0: return None,None
    j=int(ids[np.argmax(conf[ids])])
    mask=None
    if getattr(result,'masks',None) is not None and result.masks.data is not None:
        mm=result.masks.data.detach().float().cpu().numpy()
        if j < len(mm): mask=mm[j]
    return mask, boxes.xyxy[j].detach().float().cpu().numpy()


def top_box(result,cid):
    boxes=getattr(result,'boxes',None)
    if boxes is None or len(boxes)==0: return None
    cls=boxes.cls.detach().float().cpu().numpy().astype(int)
    conf=boxes.conf.detach().float().cpu().numpy()
    ids=np.where(cls==cid)[0]
    if len(ids)==0: return None
    j=int(ids[np.argmax(conf[ids])])
    return boxes.xyxy[j].detach().float().cpu().numpy()


def put_label(img,text,xy,color):
    x,y=xy
    fs=max(0.55,min(0.85,img.shape[1]/1200.0))
    cv2.putText(img,text,(x,max(24,y)),cv2.FONT_HERSHEY_SIMPLEX,fs,color,2,cv2.LINE_AA)


def render_overlay(img,seg_res,det_res,row,folder):
    out=img.copy(); h,w=out.shape[:2]
    pred=norm_label(row.get('final_pred',row.get('pred','')))
    passed=passed_classes(row)
    scores=stored_scores(row)

    # 冲突图显示全部通过门控的候选；其他图只显示最终自动接受结果。
    show = passed if folder=='07_候选冲突' else ([pred] if pred in ['broken','foreign','bird'] else [])

    if 'broken' in show:
        mask,bbox=top_seg(seg_res)
        if mask is not None:
            if mask.shape[:2]!=(h,w):
                mask=cv2.resize(mask.astype(np.float32),(w,h),interpolation=cv2.INTER_LINEAR)
            m=mask>0.5
            layer=out.copy(); layer[m]=np.array([245,75,75],dtype=np.uint8)
            out=cv2.addWeighted(layer,0.40,out,0.60,0)
            contours,_=cv2.findContours(m.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out,contours,-1,(230,35,35),2)
            ys,xs=np.where(m)
            if len(xs): put_label(out,f"Broken Strand {scores['broken']:.2f}",(int(xs.min()),int(ys.min())-8),(230,35,35))
        elif bbox is not None:
            x1,y1,x2,y2=map(int,bbox.tolist()); cv2.rectangle(out,(x1,y1),(x2,y2),(230,35,35),3)

    if 'foreign' in show:
        b=top_box(det_res,0)
        if b is not None:
            x1,y1,x2,y2=map(int,b.tolist()); cv2.rectangle(out,(x1,y1),(x2,y2),(30,180,70),3)
            put_label(out,f"Foreign Object {scores['foreign']:.2f}",(x1,y1-8),(30,180,70))

    if 'bird' in show:
        b=top_box(det_res,1)
        if b is not None:
            x1,y1,x2,y2=map(int,b.tolist()); cv2.rectangle(out,(x1,y1),(x2,y2),(230,145,20),3)
            put_label(out,f"Bird Nest {scores['bird']:.2f}",(x1,y1-8),(230,145,20))

    return out


def add_banner(img,row):
    h,w=img.shape[:2]; bh=max(72,int(0.13*h))
    canvas=np.full((h+bh,w,3),250,dtype=np.uint8); canvas[bh:]=img
    gt=norm_label(row.get('gt_name',row.get('gt','')))
    pr=norm_label(row.get('final_pred',row.get('pred','')))
    s=stored_scores(row); passed=passed_classes(row)
    ptxt=', '.join(NAME[x] for x in passed) if passed else 'None'
    l1=f"GT: {NAME.get(gt,gt)}    Decision: {NAME.get(pr,pr)}"
    l2=f"B/F/N: {s['broken']:.3f} / {s['foreign']:.3f} / {s['bird']:.3f}    Passed: {ptxt}"
    fs=max(0.48,min(0.75,w/1150.0))
    cv2.putText(canvas,l1,(14,28),cv2.FONT_HERSHEY_SIMPLEX,fs,(20,20,20),2,cv2.LINE_AA)
    cv2.putText(canvas,l2,(14,58),cv2.FONT_HERSHEY_SIMPLEX,fs,(55,55,55),1,cv2.LINE_AA)
    return canvas


def contact_sheet(paths,labels,out,title,cols=3):
    if not paths:return
    ims=[]; mw=mh=0
    for p in paths:
        im=Image.open(p).convert('RGB'); im.thumbnail((520,390)); ims.append(im); mw=max(mw,im.width); mh=max(mh,im.height)
    rows=math.ceil(len(ims)/cols); pad=20; th=60; lh=44
    W=pad+cols*(mw+pad); H=th+pad+rows*(mh+lh+pad)
    can=Image.new('RGB',(W,H),'white'); d=ImageDraw.Draw(can)
    d.text((pad,10),title,fill='black',font=font(28))
    for i,(im,lab) in enumerate(zip(ims,labels)):
        r=i//cols;c=i%cols;x=pad+c*(mw+pad);y=th+pad+r*(mh+lh+pad)
        can.paste(im,(x+(mw-im.width)//2,y+(mh-im.height)//2))
        d.text((x,y+mh+5),lab,fill='black',font=font(17))
    out.parent.mkdir(parents=True,exist_ok=True);can.save(out)


def load_index():
    if not INDEX_CSV.is_file(): raise FileNotFoundError(INDEX_CSV)
    df=pd.read_csv(INDEX_CSV,encoding='utf-8-sig')
    if 'gt_name' not in df.columns and 'gt' in df.columns: df['gt_name']=df['gt'].map(norm_label)
    else: df['gt_name']=df.get('gt_name','').map(norm_label)
    if 'final_pred' not in df.columns and 'pred' in df.columns: df['final_pred']=df['pred'].map(norm_label)
    else: df['final_pred']=df.get('final_pred','').map(norm_label)
    for c in ['score_broken','score_foreign','score_bird']:
        if c not in df.columns: df[c]=0.0
        df[c]=pd.to_numeric(df[c],errors='coerce').fillna(0.0)
    if 'rank' not in df.columns: df['rank']=df.groupby('category').cumcount()+1
    df['folder']=df['category'].astype(str).map(CATEGORY_MAP)
    df=df[df['folder'].notna()].copy()
    paths=[]
    for _,r in df.iterrows():
        p=resolve_image(r); paths.append(str(p) if p else '')
    df['resolved_image_path']=paths
    return df[df.resolved_image_path!=''].copy()


def main():
    print('='*100)
    print('FIG.11 CANDIDATE RESULT VISUALIZATION | CPU')
    print('='*100)
    print('index :',INDEX_CSV)
    print('seg   :',SEG_WEIGHT)
    print('det   :',DET_WEIGHT)
    print('topk  :',TOPK)
    print('out   :',OUT)
    if not SEG_WEIGHT.is_file(): raise FileNotFoundError(SEG_WEIGHT)
    if not DET_WEIGHT.is_file(): raise FileNotFoundError(DET_WEIGHT)

    df=load_index(); OUT.mkdir(parents=True,exist_ok=True); (OUT/'contact_sheets').mkdir(exist_ok=True)
    seg=YOLO(str(SEG_WEIGHT)); det=YOLO(str(DET_WEIGHT))
    exported=[]

    for folder in sorted(df.folder.unique()):
        sub=df[df.folder==folder].sort_values('rank').drop_duplicates('resolved_image_path').head(TOPK)
        catdir=OUT/folder;catdir.mkdir(parents=True,exist_ok=True)
        vis=[];labs=[]
        print(f'\n[{folder}] {len(sub)} candidates')
        for nr,(_,row) in enumerate(sub.iterrows(),1):
            p=Path(row.resolved_image_path); img=read_rgb(p)
            print(f'  #{nr:02d} {p.name}  GT={row.gt_name} Pred={row.final_pred}')
            sr=seg.predict(source=img,imgsz=640,conf=0.001,iou=0.70,device='cpu',half=False,verbose=False)[0]
            dr=det.predict(source=img,imgsz=960,conf=0.001,iou=0.70,device='cpu',half=False,verbose=False)[0]
            out=add_banner(render_overlay(img,sr,dr,row,folder),row)
            op=catdir/f'{nr:02d}_{p.stem}.png';save_rgb(op,out)
            vis.append(op);labs.append(f'#{nr}  GT={NAME.get(row.gt_name,row.gt_name)}  Decision={NAME.get(row.final_pred,row.final_pred)}')
            rr=row.to_dict();rr['new_rank']=nr;rr['result_image']=str(op);exported.append(rr)
        contact_sheet(vis,labs,OUT/'contact_sheets'/f'{folder}_候选结果.png',folder,3)

    pd.DataFrame(exported).to_csv(OUT/'candidate_selection.csv',index=False,encoding='utf-8-sig')
    print('\nDONE')
    print('候选独立图:',OUT)
    print('分类联系表:',OUT/'contact_sheets')
    print('索引表    :',OUT/'candidate_selection.csv')
    print('先打开 contact_sheets 下的8张图，每类挑1张。')

if __name__=='__main__': main()
