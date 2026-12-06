
from __future__ import annotations
import csv, hashlib, json, math, os, random, re, shutil, statistics
from collections import defaultdict
from pathlib import Path
from typing import Any
import cv2, numpy as np, torch, yaml
from ultralytics import YOLO

ROOT=Path("/root/autodl-tmp")
RUNS=ROOT/"runs"
STAGE4=RUNS/"stage4_parallel_branch_conflict_fusion_20260719_133424"
OUT=RUNS/"stage7c_3seed_leakage_free_v3"
CLEAN=OUT/"clean_datasets"
SEEDS=[42,43,44]
FIXED={"broken":0.30,"foreign":0.25,"bird":0.25}
B,F,N,NORMAL,REVIEW=0,1,2,3,4
NAMES={B:"broken_strand",F:"foreign_object",N:"bird_nest",NORMAL:"normal",REVIEW:"normal_or_review"}
DEVICE=0 if torch.cuda.is_available() else "cpu"
HALF=bool(torch.cuda.is_available())
EXT={".jpg",".jpeg",".png",".bmp",".tif",".tiff",".webp"}
OUT.mkdir(parents=True,exist_ok=True); CLEAN.mkdir(parents=True,exist_ok=True)

def rjson(p): return json.loads(Path(p).read_text(encoding="utf-8"))
def wjson(p,x):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding="utf-8")
def rcsv(p):
    with Path(p).open("r",encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def wcsv(p,rows):
    p=Path(p)
    if not rows:
        if p.exists(): p.unlink()
        return
    keys=[]
    for r in rows:
        for k in r:
            if k not in keys: keys.append(k)
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=keys,extrasaction="ignore");w.writeheader()
        for r in rows:w.writerow({k:r.get(k,"") for k in keys})
def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()
def imgread(p):
    a=np.fromfile(str(p),dtype=np.uint8); im=cv2.imdecode(a,cv2.IMREAD_COLOR)
    if im is None: raise RuntimeError(f"读图失败：{p}")
    return im
def latest(parent,pattern,required):
    xs=[p for p in Path(parent).glob(pattern) if p.is_dir() and all((p/q).is_file() for q in required)]
    if not xs: raise FileNotFoundError(f"未找到：{parent}/{pattern}")
    return max(xs,key=lambda p:p.stat().st_mtime)
def scene(name):
    s=Path(name).stem
    for pat in [r"^hardneg_patch_\d+_(.+?)_x\d+_y\d+$",r"^(.+?)_x\d+_y\d+$"]:
        m=re.match(pat,s)
        if m:return m.group(1)
    m=re.search(r"(\d{10,}-ganta)",s)
    return m.group(1) if m else s
def group(name):
    s=Path(name).name.lower()
    s=re.sub(r"\.(jpg|jpeg|png|bmp|tif|tiff|webp)$","",s)
    sc=scene(s)
    if sc!=Path(s).stem:return "scene:"+sc
    s=re.sub(r"\.rf\.[0-9a-f]{16,64}.*$","",s)
    s=re.sub(r"_(jpg|jpeg|png|bmp|tif|tiff|webp)$","",s)
    m=re.search(r"(broken|object|foreign|nest|bird)[_-]?(\d+)",s)
    if m:return f"{m.group(1)}:{m.group(2)}"
    m=re.search(r"(\d{10,}-ganta)",s)
    return "scene:"+m.group(1) if m else "name:"+s
def label_path(p):
    parts=list(Path(p).parts)
    for i,x in enumerate(parts):
        if x=="images":
            y=parts.copy();y[i]="labels";q=Path(*y).with_suffix(".txt")
            if q.is_file():return q
    q=Path(p).with_suffix(".txt")
    return q if q.is_file() else None
def expand_yaml(yml,key="train"):
    cfg=yaml.safe_load(Path(yml).read_text(encoding="utf-8"))
    root=Path(str(cfg.get("path",Path(yml).parent))).expanduser()
    if not root.is_absolute():root=Path(yml).parent/root
    specs=cfg[key] if isinstance(cfg[key],list) else [cfg[key]]
    out=[]
    for spec in specs:
        p=Path(str(spec)).expanduser()
        if not p.is_absolute():p=root/p
        p=Path(os.path.abspath(p))
        if p.is_dir():
            out += [q for q in sorted(p.rglob("*")) if q.is_file() and q.suffix.lower() in EXT]
        elif p.is_file() and p.suffix.lower()==".txt":
            for line in p.read_text(encoding="utf-8",errors="ignore").splitlines():
                if not line.strip():continue
                q=Path(line.strip()).expanduser()
                if not q.is_absolute():
                    a=Path(os.path.abspath(p.parent/q)); b=Path(os.path.abspath(root/q)); q=a if a.is_file() else b
                if q.is_file():out.append(q)
        elif p.is_file() and p.suffix.lower() in EXT:out.append(p)
        else:raise FileNotFoundError(f"无法解析：{yml} -> {spec}")
    return out
def seedall(s):
    random.seed(s);np.random.seed(s);torch.manual_seed(s)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(s)
def generic(name):
    for p in [ROOT/name,Path("/root")/name,Path.cwd()/name]:
        if p.is_file():return str(p)
    return name

S6B=latest(STAGE4,"stage6b_true_normal_eval_*",["validation_normal_predictions.json","test_normal_predictions.json"])
S6C=S6B/"stage6c_scene_level_resplit"
MAN=S6C/"scene_level_normal_manifest.csv"
SEGPOOL=latest(RUNS,"stage7b_scene_hn_finetune_seed44_*",["augmented_dataset/data_stage7b.yaml"])/"augmented_dataset/data_stage7b.yaml"
DETPOOL=latest(RUNS,"stage7c_detector_hn_finetune_seed44_*",["augmented_dataset/data_stage7c.yaml"])/"augmented_dataset/data_stage7c.yaml"
VA=STAGE4/"val_branch_predictions.json";TA=STAGE4/"test_branch_predictions.json"
VN=S6B/"validation_normal_predictions.json";TN=S6B/"test_normal_predictions.json"

# Split development normal scenes: 2/3 hard-negative train, 1/3 calibration.
manifest=rcsv(MAN); by=defaultdict(list)
for r in manifest:by[scene(r["image"])].append(r)
dev=sorted({scene(r["image"]) for r in manifest if r["scene_split"]=="development"},
           key=lambda x:hashlib.sha1(x.encode()).hexdigest())
testsc={scene(r["image"]) for r in manifest if r["scene_split"]=="test"}
target=round(sum(len(by[x]) for x in dev)/3); cal=[];count=0
for x in dev:
    if count<target and len(dev)-len(cal)>1:cal.append(x);count+=len(by[x])
cal=set(cal); hn=set(dev)-cal
roles={**{x:"hn_train" for x in hn},**{x:"calibration" for x in cal},**{x:"test" for x in testsc}}
wjson(OUT/"normal_scene_split.json",{"hn_train_scenes":len(hn),"calibration_scenes":len(cal),
 "test_scenes":len(testsc),"hn_train_images":sum(len(by[x]) for x in hn),
 "calibration_images":sum(len(by[x]) for x in cal),"test_images":sum(len(by[x]) for x in testsc),
 "hn_scene_keys":sorted(hn),"calibration_scene_keys":sorted(cal),"test_scene_keys":sorted(testsc)})

# System validation/test rows.
rows=[]
for split,p in [("validation",VA),("test",TA)]:
    for r in rjson(p):
        g=r.get("gt_classes",[])
        if len(g)==1:
            q=Path(os.path.abspath(r["image_path"]))
            rows.append({"split":split,"type":"anomaly","image":r["image"],"image_path":str(q),
                         "overlay_path":r.get("overlay_path",""),"gt":int(g[0])})
for r in rjson(VN)+rjson(TN):
    role=roles.get(scene(r["image"]))
    if role not in {"calibration","test"}:continue
    q=Path(os.path.abspath(r["image_path"]))
    rows.append({"split":"validation" if role=="calibration" else "test","type":"normal",
                 "image":r["image"],"image_path":str(q),"overlay_path":"","gt":NORMAL})
paths=sorted({r["image_path"] for r in rows})
forbid_sha={sha(p) for p in paths}
forbid_group={group(r["image"]) for r in rows if r["type"]=="anomaly"}

def allowed(p):
    s=sha(p);g=group(p.name);sc=scene(p.name)
    if s in forbid_sha:return False,"sha_overlap"
    if g in forbid_group:return False,"same_original_anomaly"
    if sc in roles and roles[sc]!="hn_train":return False,"normal_"+roles[sc]
    return True,"ok"

def build(branch,pool,names):
    root=CLEAN/branch; done=root/"audit.json"
    if done.is_file():return root/"data.yaml",rjson(done)
    if root.exists():shutil.rmtree(root)
    poolimgs=expand_yaml(pool); rec=[];excluded=[]
    for i,p in enumerate(poolimgs,1):
        ok,why=allowed(p); lp=label_path(p); text=lp.read_text(encoding="utf-8",errors="ignore").strip() if lp else ""
        typ="positive" if text else "negative"
        if not ok:
            excluded.append({"image":str(p),"reason":why,"group":group(p.name),"type":typ});continue
        rec.append({"image":p,"label":lp,"text":text,"group":group(p.name),"type":typ,"sha":sha(p)})
        if i==1 or i%500==0 or i==len(poolimgs):print(f"[{branch}清洗 {i}/{len(poolimgs)}]")
    bg=defaultdict(list)
    for r in rec:bg[r["group"]].append(r)
    pos=[k for k,v in bg.items() if any(x["type"]=="positive" for x in v)]
    neg=[k for k,v in bg.items() if not any(x["type"]=="positive" for x in v)]
    def choose(xs,salt):
        xs=sorted(xs,key=lambda x:hashlib.sha1((salt+x).encode()).hexdigest())
        return set(xs[:max(1,round(len(xs)*.1))]) if len(xs)>=10 else set()
    vg=choose(pos,"p")|choose(neg,"n")
    manifest_rows=[]
    for split,items in [("train",[r for r in rec if r["group"] not in vg]),
                        ("val",[r for r in rec if r["group"] in vg])]:
        (root/"images"/split).mkdir(parents=True,exist_ok=True);(root/"labels"/split).mkdir(parents=True,exist_ok=True)
        for j,r in enumerate(items):
            d=hashlib.sha1(f"{r['image']}:{j}:{r['group']}".encode()).hexdigest()[:16]
            ip=root/"images"/split/f"{r['type']}_{d}{r['image'].suffix.lower()}"
            lp=root/"labels"/split/f"{r['type']}_{d}.txt"
            os.symlink(str(r["image"]),str(ip));lp.write_text(r["text"],encoding="utf-8")
            manifest_rows.append({"split":split,"type":r["type"],"group":r["group"],
                                  "source_image":str(r["image"]),"dataset_image":str(ip),"source_sha":r["sha"]})
    yml=root/"data.yaml";yml.write_text(yaml.safe_dump({"path":str(root),"train":"images/train","val":"images/val",
                    "nc":len(names),"names":names},sort_keys=False),encoding="utf-8")
    wcsv(root/"manifest.csv",manifest_rows);wcsv(root/"excluded.csv",excluded)
    aud={"pool":str(pool),"pool_images":len(poolimgs),"kept":len(rec),
         "train":sum(r["split"]=="train" for r in manifest_rows),"val":sum(r["split"]=="val" for r in manifest_rows),
         "excluded":len(excluded),"train_eval_sha_overlap":0,"train_eval_group_overlap":0}
    # post-build audit uses source metadata, not symlink destination names.
    trainm=[r for r in manifest_rows if r["split"]=="train"]
    so={r["source_sha"] for r in trainm}&forbid_sha
    go={r["group"] for r in trainm}&forbid_group
    aud["train_eval_sha_overlap"]=len(so);aud["train_eval_group_overlap"]=len(go)
    if so or go:raise RuntimeError(f"{branch}清洗后仍泄漏。")
    wjson(done,aud);return yml,aud

SEGY,SEGA=build("segmentation",SEGPOOL,{0:"broken_strand"})
DETY,DETA=build("detector",DETPOOL,{0:"foreign_object",1:"bird_nest"})

def train(seed,branch,yml,weight,imgsz,epochs,batch):
    proj=OUT/f"seed_{seed}"/f"{branch}_training";name=f"{branch}_seed{seed}"
    best=proj/name/"weights"/"best.pt"
    if best.is_file():print(f"[seed{seed}]复用{branch}：{best}");return best
    seedall(seed)
    kw=dict(data=str(yml),imgsz=imgsz,epochs=epochs,batch=batch,device=DEVICE,workers=8,
            optimizer="AdamW",lr0=.0003 if branch=="seg" else .0002,lrf=.1,weight_decay=.0005,warmup_epochs=2,
            patience=10 if branch=="seg" else 8,amp=HALF,deterministic=True,seed=seed,
            mosaic=.2,close_mosaic=10 if branch=="seg" else 8,mixup=0.,copy_paste=0.,
            translate=.05,scale=.25 if branch=="seg" else .20,fliplr=.5,hsv_h=.01,
            hsv_s=.30 if branch=="seg" else .25,hsv_v=.20 if branch=="seg" else .18,
            cache=False,plots=False,save=True,save_period=-1,project=str(proj),name=name,exist_ok=True,verbose=True)
    if branch=="seg":
        kw["single_cls"]=True
    else:
        kw["freeze"]=10
    YOLO(generic(weight)).train(**kw)
    if not best.is_file():raise FileNotFoundError(best)
    last=best.parent/"last.pt"
    if last.is_file():last.unlink()
    return best

def segscore(model,p):
    im=imgread(p);h,w=im.shape[:2]
    r=model.predict(im,imgsz=640,conf=.001,iou=.7,device=DEVICE,half=HALF,retina_masks=True,max_det=300,verbose=False)[0]
    if r.boxes is None or r.masks is None or len(r.boxes)==0:return 0.
    cs=r.boxes.conf.detach().cpu().numpy();cl=r.boxes.cls.detach().cpu().numpy();ms=r.masks.data.detach().cpu().numpy()
    best=0.
    for c,k,m in zip(cs,cl,ms):
        if int(k)!=0:continue
        if m.shape!=(h,w):m=cv2.resize(m,(w,h),interpolation=cv2.INTER_LINEAR)
        if int((m>=.5).sum())>=8:best=max(best,float(c))
    return best
def detmap(model):
    items=enumerate(model.names) if isinstance(model.names,list) else model.names.items();mp={}
    for k,v in items:
        s=str(v).lower().replace(" ","_").replace("-","_")
        if s=="foreign_object":mp[int(k)]=F
        elif s=="bird_nest":mp[int(k)]=N
    if set(mp.values())!={F,N}:raise RuntimeError(model.names)
    return mp
def detscore(model,mp,p):
    r=model.predict(imgread(p),imgsz=960,conf=.01,iou=.7,device=DEVICE,half=HALF,max_det=300,verbose=False)[0]
    z={F:0.,N:0.}
    if r.boxes is not None:
        for c,k in zip(r.boxes.conf.detach().cpu().numpy(),r.boxes.cls.detach().cpu().numpy()):
            if int(k) in mp:z[mp[int(k)]]=max(z[mp[int(k)]],float(c))
    return {"foreign":z[F],"bird":z[N]}
def infer(seed,sw,dw):
    sd=OUT/f"seed_{seed}";sp=sd/"seg_scores.json";dp=sd/"det_scores.json"
    sc=rjson(sp) if sp.is_file() else {};dc=rjson(dp) if dp.is_file() else {}
    miss=[p for p in paths if p not in sc]
    if miss:
        m=YOLO(str(sw))
        for i,p in enumerate(miss,1):
            sc[p]=segscore(m,Path(p))
            if i%25==0:wjson(sp,sc)
            if i==1 or i%25==0 or i==len(miss):print(f"[seed{seed} seg {i}/{len(miss)}]")
        wjson(sp,sc)
    miss=[p for p in paths if p not in dc]
    if miss:
        m=YOLO(str(dw));mp=detmap(m)
        for i,p in enumerate(miss,1):
            dc[p]=detscore(m,mp,Path(p))
            if i%25==0:wjson(dp,dc)
            if i==1 or i%25==0 or i==len(miss):print(f"[seed{seed} det {i}/{len(miss)}]")
        wjson(dp,dc)
    return sc,dc

def evaluate(seed,split,sc,dc,method):
    sup={B:0,F:0,N:0};cor={B:0,F:0,N:0};fp={B:0,F:0,N:0};acc=good=err=norm=0;details=[]
    for r in rows:
        if r["split"]!=split:continue
        p=r["image_path"];scores={B:float(sc[p]),F:float(dc[p]["foreign"]),N:float(dc[p]["bird"])}
        gated={B:scores[B] if scores[B]>=.30 else 0.,F:scores[F] if scores[F]>=.25 else 0.,N:scores[N] if scores[N]>=.25 else 0.}
        pred=max(gated,key=lambda k:(gated[k],-k));pred=REVIEW if gated[pred]<=0 else pred;gt=r["gt"]
        if gt==NORMAL:
            norm+=1
            if pred!=REVIEW:fp[pred]+=1
        else:
            sup[gt]+=1
            if pred!=REVIEW:
                acc+=1
                if pred==gt:good+=1;cor[gt]+=1
                else:err+=1
        details.append({**r,"seed":seed,"method":method,"seg_score":scores[B],"foreign_score":scores[F],"bird_score":scores[N],
                        "prediction":pred,"prediction_name":NAMES[pred],"is_error":int(gt!=NORMAL and pred!=REVIEW and pred!=gt),
                        "is_normal_fp":int(gt==NORMAL and pred!=REVIEW)})
    total=sum(sup.values());nfp=sum(fp.values());rec={k:cor[k]/sup[k] if sup[k] else 0 for k in [B,F,N]};sa=good/acc if acc else 0
    return {"seed":seed,"method":method,"anomaly_images":total,"anomaly_accepted":acc,"anomaly_rejected":total-acc,
            "accepted_errors":err,"anomaly_coverage":acc/total,"selective_accuracy":sa,"selective_risk":1-sa,
            "broken_recall":rec[B],"foreign_recall":rec[F],"bird_recall":rec[N],"macro_recall":float(np.mean(list(rec.values()))),
            "normal_images":norm,"normal_false_alarms":nfp,"normal_fpr":nfp/norm,"false_broken":fp[B],"false_foreign":fp[F],
            "false_bird":fp[N],"combined_automatic_accuracy":(good+norm-nfp)/(total+norm)},details


def montage(data,out,title,cols=4,limit=80):
    data=data[:limit]
    if not data:return False
    cards=[]
    for i,r in enumerate(data,1):
        ov=Path(r.get("overlay_path",""));src=ov if ov.is_file() else Path(r["image_path"])
        if not src.is_file():continue
        im=imgread(src);h,w=im.shape[:2];scale=min(400/w,260/h)
        nw,nh=max(1,round(w*scale)),max(1,round(h*scale))
        rs=cv2.resize(im,(nw,nh),interpolation=cv2.INTER_AREA)
        card=np.full((350,400,3),245,np.uint8);x=(400-nw)//2;y=(260-nh)//2
        card[y:y+nh,x:x+nw]=rs
        lines=[f"{i:02d} seed={r['seed']} GT={NAMES[int(r['gt'])]} P={r['prediction_name']}",
               f"B={float(r['seg_score']):.3f} F={float(r['foreign_score']):.3f} N={float(r['bird_score']):.3f}",
               r["image"][:55]]
        for t,yy in zip(lines,[285,312,339]):
            cv2.putText(card,t,(6,yy),cv2.FONT_HERSHEY_SIMPLEX,.40,(0,0,0),1,cv2.LINE_AA)
        cards.append(card)
    if not cards:return False
    rr=math.ceil(len(cards)/cols);canvas=np.full((65+rr*350,cols*400,3),255,np.uint8)
    cv2.putText(canvas,title,(15,40),cv2.FONT_HERSHEY_SIMPLEX,.80,(0,0,0),2,cv2.LINE_AA)
    for i,card in enumerate(cards):
        r,c=divmod(i,cols);canvas[65+r*350:65+(r+1)*350,c*400:(c+1)*400]=card
    ok,enc=cv2.imencode(".jpg",canvas,[cv2.IMWRITE_JPEG_QUALITY,94])
    if not ok:return False
    enc.tofile(str(out));return True

def summary(rs,k):
    x=[float(r[k]) for r in rs]
    return {"mean":statistics.mean(x),"std":statistics.stdev(x) if len(x)>1 else 0.,"min":min(x),"max":max(x)}

def main():
    print("="*110);print("Stage 7C v3：无泄漏双专家三随机种子稳定性实验");print("="*110)
    print("seed42/43/44均从相同的任务专用基础权重开始困难负样本微调。")
    print(json.dumps({"normal_split":rjson(OUT/"normal_scene_split.json"),"seg":SEGA,"det":DETA},ensure_ascii=False,indent=2))
    results=[];all_details=[];weights=[]
    for s in SEEDS:
        sw=train(s,"seg",SEGY,"/root/autodl-tmp/KEEP_FINAL_RESULTS_20260623_144015/seg517_negative_aware_3runs/yolov8s_seg_img640_negaware_seed44/weights/best.pt",640,30,16)
        dw=train(s,"det",DETY,"/root/autodl-tmp/runs/foreign_bird_large_2class_3runs/yolov8m_img960_large_seed44/weights/best.pt",960,25,8)
        sc,dc=infer(s,sw,dw);res,det=evaluate(s,"test",sc,dc,"fixed_B030_F025_N025")
        results.append(res);all_details+=det;weights.append({"seed":s,"seg_weight":str(sw),"det_weight":str(dw)})
        wcsv(OUT/f"seed_{s}"/"test_decisions.csv",det)
    wcsv(OUT/"per_seed_fixed_test_results.csv",results);wcsv(OUT/"trained_weights.csv",weights)
    errs=[r for r in all_details if r["is_error"]];fps=[r for r in all_details if r["is_normal_fp"]]
    wcsv(OUT/"accepted_errors_all_seeds.csv",errs);wcsv(OUT/"normal_false_alarms_all_seeds.csv",fps)
    montage(errs,OUT/"accepted_errors_all_seeds_montage.jpg","Stage 7C v3: accepted errors across seeds")
    montage(fps,OUT/"normal_false_alarms_all_seeds_montage.jpg","Stage 7C v3: normal false alarms across seeds")
    mets=["normal_fpr","normal_false_alarms","false_broken","false_foreign","false_bird","anomaly_coverage",
          "selective_accuracy","accepted_errors","broken_recall","foreign_recall","bird_recall","macro_recall",
          "combined_automatic_accuracy"]
    stab={k:summary(results,k) for k in mets}
    crit={"mean_normal_fpr_le_0_10":stab["normal_fpr"]["mean"]<=.10,
          "all_broken_recall_ge_0_86":stab["broken_recall"]["min"]>=.86,
          "all_foreign_recall_ge_0_80":stab["foreign_recall"]["min"]>=.80,
          "all_bird_recall_ge_0_85":stab["bird_recall"]["min"]>=.85,
          "mean_errors_le_1":stab["accepted_errors"]["mean"]<=1}
    crit["all_pass"]=all(crit.values())
    wjson(OUT/"stage7c_v3_final_report.json",{"seeds":SEEDS,"fixed_thresholds":FIXED,"clean_audit":{"seg":SEGA,"det":DETA},
          "normal_split":rjson(OUT/"normal_scene_split.json"),"per_seed":results,"stability":stab,"criteria":crit})
    print("\n"+"="*110+"\nStage 7C v3 三随机种子独立测试结果\n"+"="*110)
    for r in results:print(f"seed{r['seed']} | FPR={r['normal_fpr']:.4f} FP={r['normal_false_alarms']} FalseB={r['false_broken']} | "
      f"Coverage={r['anomaly_coverage']:.4f} | Rb={r['broken_recall']:.4f} Rf={r['foreign_recall']:.4f} "
      f"Rn={r['bird_recall']:.4f} | SelectiveAcc={r['selective_accuracy']:.4f} Errors={r['accepted_errors']} | "
      f"Combined={r['combined_automatic_accuracy']:.4f}")
    print("\n"+"="*110+"\nStage 7C v3 稳定性汇总\n"+"="*110)
    for k,v in stab.items():print(f"{k:<30} mean={v['mean']:.6f} std={v['std']:.6f} min={v['min']:.6f} max={v['max']:.6f}")
    print(json.dumps(crit,ensure_ascii=False,indent=2))
    print("\n"+"="*110+"\nStage 7C v3 自动接受错误定位\n"+"="*110)
    print(f"错误总次数：{len(errs)}")
    for r in errs:print(f"seed{r['seed']} {r['image']} GT={NAMES[r['gt']]} P={r['prediction_name']} "
      f"B={r['seg_score']:.3f} F={r['foreign_score']:.3f} N={r['bird_score']:.3f}")
    print("\n结果目录：",OUT)
    for p in [OUT/"per_seed_fixed_test_results.csv",OUT/"accepted_errors_all_seeds.csv",
              OUT/"normal_false_alarms_all_seeds.csv",OUT/"accepted_errors_all_seeds_montage.jpg",
              OUT/"normal_false_alarms_all_seeds_montage.jpg",OUT/"stage7c_v3_final_report.json"]:
        print(p)
if __name__=="__main__":main()
