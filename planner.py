"""Frozen, three-arm campaign policy comparison on randomized historical outcomes."""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import urllib.request
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

URL = "https://hillstorm1.s3.us-east-2.amazonaws.com/hillstorm_no_indices.csv.gz"
SHA = "00a6a868e05a9ffe7382da51629f6d6dce88c5acfc945e79d314ebc78fd3a2c0"
ARMS = ["No E-Mail", "Mens E-Mail", "Womens E-Mail"]
FEATURES = ["recency", "history", "mens", "womens", "zip_code", "newbie", "channel"]
SEED = 208
BUDGET = .2
TARGET = .10

def load(path):
    blob = gzip.decompress(Path(path).read_bytes())
    if hashlib.sha256(blob).hexdigest() != SHA:
        raise ValueError("Source digest does not match frozen dataset")
    f = pd.read_csv(io.BytesIO(blob))
    if len(f) != 64000 or set(f.segment) != set(ARMS) or f[FEATURES+["spend"]].isna().any().any():
        raise ValueError("Source schema mismatch")
    return f

def split(n):
    order = np.random.default_rng(SEED).permutation(n)
    return order[:n//2], order[n//2:3*n//4], order[3*n//4:]

def encode(f, columns=None):
    x = f[FEATURES].copy()
    x["history"] = np.log1p(x.history)
    # Avoid high-cardinality identifiers; all features pre-date treatment.
    x = pd.get_dummies(x, columns=["zip_code", "channel"], dtype=float)
    if columns is not None:
        x = x.reindex(columns=columns, fill_value=0)
    return x

def allocate(scores, arms, ids):
    scores, arms, ids = np.asarray(scores), np.asarray(arms), np.asarray(ids)
    if not (len(scores)==len(arms)==len(ids)) or not np.isfinite(scores).all() or not np.isin(arms,[1,2]).all():
        raise ValueError("Invalid scores or email arms")
    chosen = np.lexsort((ids,-scores))[:int(BUDGET*len(ids))]
    out = np.zeros(len(ids), dtype=int)
    out[chosen] = arms[chosen]
    return out

def best_arm_policy(pred, ids):
    gains = pred[:,1:] - pred[:,[0]]
    return allocate(gains.max(axis=1), 1+gains.argmax(axis=1), ids)

def pseudo(policy, observed, y, nuisance=None):
    matched = policy == observed
    if nuisance is None:
        return 3*matched*y
    ix = np.arange(len(y))
    return nuisance[ix,policy] + 3*matched*(y-nuisance[ix,observed])

def stats(v, bootstrap=False):
    v = np.asarray(v)
    mean = float(v.mean())
    se = float(v.std(ddof=1)/np.sqrt(len(v)))
    out = {"mean":mean,"ci95":[mean-1.96*se,mean+1.96*se],"n":len(v)}
    if bootstrap:
        rng = np.random.default_rng(194)
        boot = [float(v[rng.integers(0,len(v),len(v))].mean()) for _ in range(2000)]
        out["bootstrap_ci95"] = np.quantile(boot,[.025,.975]).tolist()
    return out

def fit_models(x, a, y, kind):
    models=[]
    for k in range(3):
        mask = a==k
        if kind=="ridge":
            model=Ridge(alpha=50)
        else:
            model=HistGradientBoostingRegressor(max_iter=120,max_leaf_nodes=kind,min_samples_leaf=100,l2_regularization=10,random_state=SEED)
        models.append(model.fit(x[mask],y[mask]))
    return models

def predict(models,x):
    return np.maximum(np.column_stack([m.predict(x) for m in models]),0)

def affinity(f):
    return np.where(f.mens>f.womens,1,np.where(f.womens>f.mens,2,0))

def segment_keys(f):
    return list(zip(np.asarray(f.recency<=3,dtype=int),affinity(f),np.asarray(f.history>=200,dtype=int)))

def fit_segments(f,a,y):
    keys=segment_keys(f); global_means=np.array([y[a==k].mean() for k in range(3)])
    table={}
    for key in sorted(set(keys)):
        is_key=np.array([v==key for v in keys])
        means=[]
        for k in range(3):
            mask=is_key&(a==k)
            means.append((y[mask].sum()+100*global_means[k])/(mask.sum()+100))
        table[key]=means
    return table, global_means

def policies(f, ids, predictions, segment_fit, best_global):
    n=len(f)
    direct=np.full(n,best_global)
    aff=affinity(f); aff=np.where(aff==0,best_global,aff)
    rng=np.random.default_rng(330)
    ranks={
        "random_best_email": (rng.random(n), direct),
        "recent_best_email": (-f.recency.to_numpy(),direct),
        "high_spend_best_email":(f.history.to_numpy(),direct),
        "rfm_affinity":(np.log1p(f.history.to_numpy())/(f.recency.to_numpy()+1),aff),
        "recent_affinity":(-f.recency.to_numpy(),aff)
    }
    out={k:allocate(score,arms,ids) for k,(score,arms) in ranks.items()}
    table,global_means=segment_fit
    out["segment_uplift"]=best_arm_policy(np.array([table.get(k,global_means) for k in segment_keys(f)]),ids)
    for name,pred in predictions.items():
        out[name]=best_arm_policy(pred,ids)
    return out

def run(f):
    train,val,test=split(len(f)); a=pd.Categorical(f.segment,categories=ARMS).codes
    y=f.spend.to_numpy(); tx=encode(f.iloc[train]); columns=tx.columns
    scaler=StandardScaler().fit(tx)
    def xx(idx): return scaler.transform(encode(f.iloc[idx],columns))
    xtr=xx(train)
    types={"ridge_uplift":"ridge","tree_small":7,"tree_medium":15}
    models={name:fit_models(xtr,a[train],y[train],kind) for name,kind in types.items()}
    nuisance_models=fit_models(xtr,a[train],y[train],"ridge")
    cap=float(np.quantile(y[train],.995))
    capped_models=fit_models(xtr,a[train],np.minimum(y[train],cap),"ridge")
    seg=fit_segments(f.iloc[train],a[train],y[train]); best_global=int(1+np.argmax(seg[1][1:]))
    bases=["random_best_email","recent_best_email","high_spend_best_email","rfm_affinity","recent_affinity","segment_uplift"]
    vx=xx(val)
    vp=policies(f.iloc[val],val,{k:predict(v,vx) for k,v in models.items()},seg,best_global)
    vn=predict(nuisance_models,vx)
    val_scores={k:float(pseudo(p,a[val],y[val],vn).mean()) for k,p in vp.items()}
    baseline=max(bases,key=lambda k:val_scores[k]); challenger=max(types,key=lambda k:val_scores[k])
    # No test performance used for policy or baseline selection.
    xt=xx(test)
    pred={k:predict(v,xt) for k,v in models.items()}
    tp=policies(f.iloc[test],test,pred,seg,best_global)
    tn=predict(nuisance_models,xt); cn=predict(capped_models,xt)
    b,c=tp[baseline],tp[challenger]
    all_none=np.zeros(len(test),dtype=int)
    yd=y[test]; ad=a[test]
    estimates={}
    for label,p in [(baseline,b),(challenger,c),("no_email",all_none)]:
        estimates[label]={"dr":stats(pseudo(p,ad,yd,tn)), "ipw":stats(pseudo(p,ad,yd)),
                          "incremental_dr_vs_none":stats(pseudo(p,ad,yd,tn)-pseudo(all_none,ad,yd,tn)),
                          "contacts_by_arm":np.bincount(p,minlength=3).tolist(),
                          "observed_matches":int(np.sum(p==ad))}
    delta=pseudo(c,ad,yd,tn)-pseudo(b,ad,yd,tn)
    paired={"dr":stats(delta,True),"ipw":stats(pseudo(c,ad,yd)-pseudo(b,ad,yd),True),
            "capped_spend_dr":stats(pseudo(c,ad,np.minimum(yd,cap),cn)-pseudo(b,ad,np.minimum(yd,cap),cn),True)}
    segments=[]
    # Group is determined only from covariates and the already-frozen policy.
    for arm in (1,2):
        for recent in (False, True):
            mask=(c==arm)&((f.iloc[test].recency.to_numpy()<=3)==recent)
            counts=np.bincount(ad[mask],minlength=3).tolist()
            if mask.sum()>0:
                z=pseudo(c,ad,yd,tn)-pseudo(all_none,ad,yd,tn)
                segments.append({"email":ARMS[arm],"recency":"<=3 months" if recent else ">3 months",
                                 "eligible":int(mask.sum()),"randomized_counts":counts,
                                 "incremental_spend_dr":stats(z[mask]) if mask.sum()>1 else None,
                                 "adequate_support":min(counts[0],counts[arm])>=100})
    result={"dataset":{"rows":len(f),"sha256_uncompressed":SHA,"source":URL,"randomized_counts":np.bincount(a,minlength=3).tolist(),
                       "splits":[len(train),len(val),len(test)],"seed":SEED,"arm_order":ARMS},
            "validation_dr":val_scores,"selected_baseline":baseline,"selected_challenger":challenger,
            "holdout":estimates,"paired_challenger_minus_baseline":paired,"train_spend_cap_99_5":cap,
            "holdout_positive_spend":int((yd>0).sum()),"holdout_max_spend":float(yd.max()),
            "target":TARGET,"contact_budget":BUDGET,
            "gate_met":bool(paired["dr"]["mean"]>=TARGET and paired["dr"]["bootstrap_ci95"][0]>0),
            "segments_challenger":segments}
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",default=".local/hillstrom.csv.gz")
    p.add_argument("--output",default="results/benchmark.json")
    p.add_argument("--download",action="store_true")
    args=p.parse_args()
    if args.download:
        dest=Path(args.data);dest.parent.mkdir(parents=True,exist_ok=True)
        with urllib.request.urlopen(URL,timeout=60) as r: dest.write_bytes(r.read())
    result=run(load(args.data))
    Path(args.output).parent.mkdir(parents=True,exist_ok=True)
    Path(args.output).write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    print(json.dumps(result["paired_challenger_minus_baseline"],indent=2))
    print("Selected",result["selected_baseline"],result["selected_challenger"],"Gate met:",result["gate_met"])

if __name__=="__main__": main()
