from pathlib import Path
import os, re, json, math
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from ultralytics import YOLO

VERSION = "stage11a2_v3_20260809"
ROOT = Path("/root/autodl-tmp")
SRC = ROOT/"runs"/"stage9b2b_matched_seed_system_ablation_evaluation_v2"
OUT = ROOT/"runs"/"stage11a2_reinference_risk_coverage"

FIXED = SRC/"fixed_system_test_manifest.csv"
WEIGHTS = SRC/"matched_seed_weight_manifest.csv"
CONFUSION = SRC/"confusion_counts_all_variants.csv"
REF = SRC/"per_seed_matched_ablation_metrics.csv"
ERR1 = SRC/"accepted_error_cases.csv"
ERR2 = SRC/"normal_false_alarm_cases.csv"

SEEDS = [42,43,44]
VARIANTS = ["A3","A4","A5","A7"]
VKEY = {
    "A3": ("baseline_seg","baseline_det"),
    "A4": ("hn_seg","baseline_det"),
    "A5": ("baseline_seg","hn_det"),
    "A7": ("hn_seg","hn_det"),
}
TAU = {"broken":0.30,"foreign":0.25,"bird":0.25}
DEVICE = os.getenv("DEVICE","0")
SEG_IMGSZ = int(os.getenv("SEG_IMGSZ","640"))
DET_IMGSZ = int(os.getenv("DET_IMGSZ","960"))
SEG_BATCH = int(os.getenv("SEG_BATCH","16"))
DET_BATCH = int(os.getenv("DET_BATCH","8"))
CONF = float(os.getenv("PREDICT_CONF","0.001"))
IOU = float(os.getenv("PREDICT_IOU","0.70"))
BMIN = float(os.getenv("BUFFER_MIN","0.00"))
BMAX = float(os.getenv("BUFFER_MAX","0.60"))
BSTEP = float(os.getenv("BUFFER_STEP","0.01"))
CLASSES = ["broken","foreign","bird"]

def cname(x):
    s = str(x).strip().lower().replace("-","_").replace(" ","_")
    mp = {
        "broken":"broken","broken_strand":"broken","brokenstrand":"broken","strand":"broken","断股":"broken",
        "foreign":"foreign","foreign_object":"foreign","foreignobject":"foreign","异物":"foreign",
        "bird":"bird","bird_nest":"bird","birdnest":"bird","nest":"bird","鸟巢":"bird",
        "normal":"normal","negative":"normal","background":"normal","none":"normal","正常":"normal",
        "review":"review","uncertain":"review",
    }
    return mp.get(s,s)

def names_map(model):
    n = model.names
    if isinstance(n, dict):
        return {int(k):cname(v) for k,v in n.items()}
    return {i:cname(v) for i,v in enumerate(n)}

def read_inputs():
    for p in [FIXED,WEIGHTS,CONFUSION,REF]:
        if not p.is_file():
            raise FileNotFoundError(p)
    fixed = pd.read_csv(FIXED)
    weights = pd.read_csv(WEIGHTS)
    conf = pd.read_csv(CONFUSION)
    if len(fixed) != 201:
        raise RuntimeError(f"固定测试集应为201张，当前{len(fixed)}")
    return fixed,weights,conf

def prepare_fixed(fixed, conf):
    mp = {}
    for _,r in conf[["gt","gt_name"]].drop_duplicates().iterrows():
        k = str(r["gt"]).strip()
        v = cname(r["gt_name"])
        if k in mp and mp[k] != v:
            raise RuntimeError(f"gt={k}映射不唯一")
        mp[k] = v
    out = fixed.copy()
    out["gt_key"] = out["gt"].astype(str).str.strip()
    out["gt_name"] = out["gt_key"].map(mp)
    if out["gt_name"].isna().any():
        out[out["gt_name"].isna()].to_csv(OUT/"unresolved_gt.csv",index=False)
        raise RuntimeError("有gt无法映射，见 unresolved_gt.csv")
    missing = [p for p in out["image_path"].astype(str) if not Path(p).is_file()]
    if missing:
        pd.DataFrame({"missing":missing}).to_csv(OUT/"missing_images.csv",index=False)
        raise FileNotFoundError("有固定测试图片不存在，见 missing_images.csv")
    vc = out["gt_name"].value_counts().to_dict()
    if vc.get("normal",0) != 115 or sum(vc.get(k,0) for k in CLASSES) != 86:
        raise RuntimeError(f"固定集类别计数异常：{vc}")
    return out

def weight_row(weights, seed):
    x = weights[weights["seed"].astype(int)==seed]
    if len(x)!=1:
        raise RuntimeError(f"seed={seed}权重清单不是1行")
    return x.iloc[0]

def infer_seg(weight, paths):
    model = YOLO(str(weight))
    scores = np.zeros(len(paths),float)
    count = 0
    for i,res in enumerate(model.predict(
        source=paths,imgsz=SEG_IMGSZ,batch=SEG_BATCH,conf=CONF,iou=IOU,
        device=DEVICE,half=True,save=False,verbose=False,stream=True
    )):
        count += 1
        if res.boxes is not None and len(res.boxes):
            scores[i] = float(res.boxes.conf.detach().float().cpu().numpy().max())
    if count != len(paths):
        raise RuntimeError("SEG推理数量不一致")
    del model
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    return scores

def infer_det(weight, paths):
    model = YOLO(str(weight))
    nm = names_map(model)
    ids = {}
    for i,n in nm.items():
        if n in {"foreign","bird"}:
            ids[n]=i
    if set(ids)!={"foreign","bird"}:
        raise RuntimeError(f"检测类别名无法识别：{nm}")
    fs = np.zeros(len(paths),float)
    bs = np.zeros(len(paths),float)
    count = 0
    for i,res in enumerate(model.predict(
        source=paths,imgsz=DET_IMGSZ,batch=DET_BATCH,conf=CONF,iou=IOU,
        device=DEVICE,half=True,save=False,verbose=False,stream=True
    )):
        count += 1
        if res.boxes is None or not len(res.boxes):
            continue
        c = res.boxes.conf.detach().float().cpu().numpy()
        y = res.boxes.cls.detach().long().cpu().numpy()
        m = y==ids["foreign"]
        if m.any(): fs[i]=float(c[m].max())
        m = y==ids["bird"]
        if m.any(): bs[i]=float(c[m].max())
    if count != len(paths):
        raise RuntimeError("DET推理数量不一致")
    del model
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    return fs,bs

def branch_scores(seed,key,weight,fixed):
    cache = OUT/"score_cache"/f"seed{seed}_{key}.csv"
    cache.parent.mkdir(parents=True,exist_ok=True)
    if cache.is_file():
        x = pd.read_csv(cache)
        if len(x)==len(fixed):
            print(f"复用缓存 seed={seed} {key}: {cache}")
            return x
    paths = fixed["image_path"].astype(str).tolist()
    print(f"推理 seed={seed} {key}: {weight}")
    if key.endswith("_seg"):
        x = pd.DataFrame({"image_path":paths,"broken_score":infer_seg(weight,paths)})
    else:
        f,b = infer_det(weight,paths)
        x = pd.DataFrame({"image_path":paths,"foreign_score":f,"bird_score":b})
    x.to_csv(cache,index=False,encoding="utf-8-sig")
    return x

def build_scores(fixed,weights):
    all_rows=[]
    for seed in SEEDS:
        wr = weight_row(weights,seed)
        branches={}
        for key in ["baseline_seg","baseline_det","hn_seg","hn_det"]:
            p = Path(str(wr[key]))
            if not p.is_file(): raise FileNotFoundError(p)
            branches[key]=branch_scores(seed,key,p,fixed)
        for v in VARIANTS:
            sk,dk = VKEY[v]
            x = fixed[["image","image_path","gt","gt_name","type"]].copy()
            x.insert(0,"variant_id",v)
            x.insert(0,"seed",seed)
            x=x.merge(branches[sk],on="image_path",validate="one_to_one")
            x=x.merge(branches[dk],on="image_path",validate="one_to_one")
            all_rows.append(x)
    z=pd.concat(all_rows,ignore_index=True)
    z["margin_broken"]=(z["broken_score"]-TAU["broken"])/(1-TAU["broken"])
    z["margin_foreign"]=(z["foreign_score"]-TAU["foreign"])/(1-TAU["foreign"])
    z["margin_bird"]=(z["bird_score"]-TAU["bird"])/(1-TAU["bird"])
    return z

def predict_row(r,buf,rule):
    s={"broken":r["broken_score"],"foreign":r["foreign_score"],"bird":r["bird_score"]}
    m={"broken":r["margin_broken"],"foreign":r["margin_foreign"],"bird":r["margin_bird"]}
    eligible=[k for k in CLASSES if m[k]>=buf]
    if not eligible: return "review"
    if rule=="raw": return max(eligible,key=lambda k:s[k])
    return max(eligible,key=lambda k:m[k])

def audit_rule(scores):
    frames=[]
    for p in [ERR1,ERR2]:
        if p.is_file(): frames.append(pd.read_csv(p))
    if not frames:
        return "raw"
    old=pd.concat(frames,ignore_index=True)
    need={"variant_id","seed","image_path","prediction_name"}
    if not need.issubset(old.columns):
        return "raw"
    old=old[
        old["variant_id"].astype(str).str.upper().isin(VARIANTS)
        & old["seed"].astype(int).isin(SEEDS)
    ].copy()
    old["variant_id"]=old["variant_id"].astype(str).str.upper()
    old["saved_pred"]=old["prediction_name"].map(cname)

    # The historical error-case tables already contain broken_score /
    # foreign_score / bird_score.  Keeping those columns during merge would
    # create pandas suffixes (_x/_y), so predict_row() could no longer find
    # the canonical score columns.  For policy reconstruction we need only
    # the saved identity + saved prediction from the historical tables;
    # all scores must come from the fresh complete 201-image reinference.
    old=old[
        ["variant_id","seed","image_path","saved_pred"]
    ].copy()

    j=old.merge(
        scores,
        on=["seed","variant_id","image_path"],
        how="inner",
        validate="many_to_one"
    )
    if j.empty: return "raw"
    counts={}
    rows=[]
    for rule in ["raw","margin"]:
        pred=[predict_row(r,0.0,"raw" if rule=="raw" else "margin") for _,r in j.iterrows()]
        bad=np.asarray(pred,dtype=object)!=j["saved_pred"].to_numpy(dtype=object)
        counts[rule]=int(bad.sum())
        for i,b in enumerate(bad):
            if b:
                rows.append({
                    "rule":rule,"seed":int(j.iloc[i]["seed"]),"variant_id":j.iloc[i]["variant_id"],
                    "image_path":j.iloc[i]["image_path"],"saved_pred":j.iloc[i]["saved_pred"],
                    "reconstructed":pred[i],"broken_score":j.iloc[i]["broken_score"],
                    "foreign_score":j.iloc[i]["foreign_score"],"bird_score":j.iloc[i]["bird_score"],
                })
    pd.DataFrame(rows).to_csv(OUT/"winner_rule_audit_mismatches.csv",index=False,encoding="utf-8-sig")
    print("winner rule案例审计：",counts)
    if counts["raw"]==0 and counts["margin"]!=0: return "raw"
    if counts["margin"]==0 and counts["raw"]!=0: return "margin"
    if counts["raw"]==0 and counts["margin"]==0:
        print("两种规则在已保存错误案例上都一致，先用raw，并由完整基线计数继续审计。")
        return "raw"
    raise RuntimeError("两种winner rule都无法复现旧错误案例，请看 winner_rule_audit_mismatches.csv")

def metrics(scores,buf,rule):
    x=scores.copy()
    x["prediction"]=[predict_row(r,buf,rule) for _,r in x.iterrows()]
    rows=[]
    for (seed,v),g in x.groupby(["seed","variant_id"]):
        t=g["gt_name"].to_numpy(object); p=g["prediction"].to_numpy(object)
        normal=t=="normal"; anomaly=~normal
        accepted=anomaly&(p!="review")
        correct=accepted&(p==t)
        na=int(anomaly.sum()); nn=int(normal.sum())
        aa=int(accepted.sum()); ar=na-aa; ac=int(correct.sum()); ae=aa-ac
        nfa_mask=normal&(p!="review"); nfa=int(nfa_mask.sum())
        rec={}
        for c in CLASSES:
            m=t==c; d=int(m.sum())
            rec[c]=int(np.sum(m&(p==c)))/d if d else math.nan
        rows.append({
            "seed":int(seed),"variant_id":v,"safety_buffer":float(buf),"winner_rule":rule,
            "anomaly_images":na,"normal_images":nn,"anomaly_accepted":aa,"anomaly_reviewed":ar,
            "anomaly_correct":ac,"accepted_errors":ae,"anomaly_coverage":aa/na,"review_rate":ar/na,
            "selective_accuracy":ac/aa if aa else math.nan,"selective_risk":ae/aa if aa else math.nan,
            "broken_recall":rec["broken"],"foreign_recall":rec["foreign"],"bird_recall":rec["bird"],
            "macro_recall":float(np.mean(list(rec.values()))),
            "normal_false_alarms":nfa,"normal_fpr":nfa/nn,
            "false_broken":int(np.sum(nfa_mask&(p=="broken"))),
            "false_foreign":int(np.sum(nfa_mask&(p=="foreign"))),
            "false_bird":int(np.sum(nfa_mask&(p=="bird"))),
            "combined_automatic_accuracy":(ac+(nn-nfa))/(na+nn),
            "overall_review_rate":float(np.mean(p=="review")),
            "overall_coverage":float(np.mean(p!="review")),
        })
    return pd.DataFrame(rows)

def exact_audit(base):
    ref=pd.read_csv(REF)
    ref["variant_id"]=ref["variant_id"].astype(str).str.upper()
    ref=ref[ref["variant_id"].isin(VARIANTS)&ref["seed"].astype(int).isin(SEEDS)].copy()
    ref["seed"]=ref["seed"].astype(int)
    cols=["anomaly_images","normal_images","anomaly_accepted","anomaly_reviewed",
          "anomaly_correct","accepted_errors","normal_false_alarms",
          "false_broken","false_foreign","false_bird"]
    m=ref.merge(base,on=["seed","variant_id"],suffixes=("_ref","_new"),validate="one_to_one")
    rows=[]; ok=True
    for _,r in m.iterrows():
        q={"seed":int(r["seed"]),"variant_id":r["variant_id"]}
        for c in cols:
            a=int(r[f"{c}_ref"]); b=int(r[f"{c}_new"])
            q[c+"_ref"]=a; q[c+"_new"]=b; q[c+"_match"]=a==b
            ok &= a==b
        rows.append(q)
    pd.DataFrame(rows).to_csv(OUT/"base_policy_exact_count_audit.csv",index=False,encoding="utf-8-sig")
    if not ok:
        raise RuntimeError("基线计数未精确复现，禁止继续画曲线；见 base_policy_exact_count_audit.csv")
    print("基线审计通过：12个seed×variant组合的关键整数计数全部精确复现。")

def aggregate(per):
    mets=["anomaly_coverage","review_rate","selective_accuracy","selective_risk",
          "accepted_errors","normal_fpr","normal_false_alarms","broken_recall",
          "foreign_recall","bird_recall","macro_recall","combined_automatic_accuracy",
          "overall_review_rate","overall_coverage"]
    rows=[]
    for (v,b),g in per.groupby(["variant_id","safety_buffer"]):
        r={"variant_id":v,"safety_buffer":float(b),"n_seeds":g["seed"].nunique()}
        for c in mets:
            vals=pd.to_numeric(g[c],errors="coerce")
            r[c+"_mean"]=float(vals.mean()); r[c+"_std"]=float(vals.std(ddof=1))
        rows.append(r)
    return pd.DataFrame(rows).sort_values(["variant_id","safety_buffer"])

def plot(summary,x,y,xlab,ylab,title,name):
    fig,ax=plt.subplots(figsize=(7.5,5.3))
    for v in VARIANTS:
        d=summary[summary["variant_id"]==v].sort_values(x)
        ax.plot(d[x],d[y],linewidth=1.7,label=v)
    ax.set_xlabel(xlab); ax.set_ylabel(ylab); ax.set_title(title)
    ax.grid(True,alpha=.25); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(OUT/name,dpi=300,bbox_inches="tight"); plt.close(fig)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    print("="*110)
    print("Stage 11A-2 只读重推 + 风险-覆盖率分析")
    print("="*110)
    print("版本：",VERSION)
    print("不训练、不改权重、不重新选择B/F/N阈值；先精确复现Stage9B-2B。")

    fixed,weights,conf=read_inputs()
    fixed=prepare_fixed(fixed,conf)
    scores=build_scores(fixed,weights)
    scores.to_csv(OUT/"all_per_image_raw_scores.csv",index=False,encoding="utf-8-sig")

    rule=audit_rule(scores)
    print("winner rule =",rule)

    base=metrics(scores,0.0,rule)
    exact_audit(base)
    base.to_csv(OUT/"base_policy_per_seed_metrics.csv",index=False,encoding="utf-8-sig")

    xb=scores.copy()
    xb["prediction"]=[predict_row(r,0.0,rule) for _,r in xb.iterrows()]
    xb.to_csv(OUT/"base_policy_per_image_predictions.csv",index=False,encoding="utf-8-sig")

    frames=[]
    for b in np.arange(BMIN,BMAX+BSTEP/2,BSTEP):
        frames.append(metrics(scores,float(b),rule))
    per=pd.concat(frames,ignore_index=True)
    summ=aggregate(per)
    per.to_csv(OUT/"risk_coverage_per_seed.csv",index=False,encoding="utf-8-sig")
    summ.to_csv(OUT/"risk_coverage_summary_mean_std.csv",index=False,encoding="utf-8-sig")

    plot(summ,"anomaly_coverage_mean","selective_accuracy_mean",
         "Anomaly Coverage","Selective Accuracy","Coverage–Selective Accuracy",
         "fig_coverage_vs_selective_accuracy.png")
    plot(summ,"anomaly_coverage_mean","selective_risk_mean",
         "Anomaly Coverage","Selective Risk","Coverage–Selective Risk",
         "fig_coverage_vs_selective_risk.png")
    plot(summ,"overall_review_rate_mean","normal_fpr_mean",
         "Overall Review Rate","Normal FPR","Review Rate–Normal FPR",
         "fig_review_rate_vs_normal_fpr.png")
    plot(summ,"safety_buffer","accepted_errors_mean",
         "Post-hoc Safety Buffer","Accepted Errors","Safety Buffer–Accepted Errors",
         "fig_buffer_vs_accepted_errors.png")
    plot(summ,"anomaly_coverage_mean","combined_automatic_accuracy_mean",
         "Anomaly Coverage","Combined Automatic Accuracy","Coverage–Combined Accuracy",
         "fig_coverage_vs_combined_accuracy.png")

    meta={
        "version":VERSION,"fixed_test_images":len(fixed),"seeds":SEEDS,"variants":VARIANTS,
        "thresholds":TAU,"winner_rule":rule,"training_performed":False,
        "weights_modified":False,"class_thresholds_retuned":False,
        "base_policy_exactly_reproduced":True,
        "interpretation":"Safety-buffer sweep is descriptive only; do not select a new deployed threshold from the fixed test set."
    }
    (OUT/"stage11a2_metadata.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding="utf-8")

    print("\n原固定工作点：")
    for v in VARIANTS:
        g=base[base["variant_id"]==v]
        print(
            f"{v} | Coverage={g.anomaly_coverage.mean():.6f}±{g.anomaly_coverage.std(ddof=1):.6f} | "
            f"SelAcc={g.selective_accuracy.mean():.6f}±{g.selective_accuracy.std(ddof=1):.6f} | "
            f"AcceptedErrors={g.accepted_errors.mean():.3f}±{g.accepted_errors.std(ddof=1):.3f} | "
            f"NormalFPR={g.normal_fpr.mean():.6f}±{g.normal_fpr.std(ddof=1):.6f} | "
            f"Combined={g.combined_automatic_accuracy.mean():.6f}±{g.combined_automatic_accuracy.std(ddof=1):.6f}"
        )
    print("\n结果目录：",OUT)

if __name__=="__main__":
    main()
