"""Research only. Inputs are precomputed before the start. No changes to D."""
from pathlib import Path
from functools import lru_cache
import json
import numpy as np
import pandas as pd

@lru_cache(maxsize=1)
def models():
    return json.loads(Path(__file__).with_name("agi_v01.json").read_text(encoding="utf-8"))

def predict(frame):
    m=models()
    x=frame[m["columns"]].to_numpy(float)
    result=np.full(len(x),np.nan)
    for surface in ("芝","ダ"):
        ix=np.flatnonzero(frame["芝・ダ"].eq(surface))
        if not len(ix):continue
        initial,trees=m[surface]
        score=np.full(len(ix),initial)
        for tree in trees:
            nodes=np.asarray(tree)
            index=np.zeros(len(ix),dtype=int)
            while True:
                idx=np.flatnonzero(nodes[index,3])
                if not len(idx):break
                p=nodes[index[idx]]
                values=x[ix[idx],p[:,0].astype(int)]
                left=np.where(np.isnan(values),p[:,2]!=0,values<=p[:,1])
                index[idx]=np.where(left,p[:,3],p[:,4]).astype(int)
            score+=nodes[index,5]
        result[ix]=1/(1+np.exp(-score))
    if not np.isfinite(result).all():raise ValueError("Unsupported surface")
    return pd.Series(result,index=frame.index)

def candidates(runners):
    """Input one or more complete cards with precomputed AGI, distances and D ranks."""
    g=runners.copy()
    if g.duplicated(["race_key","馬番"]).any():raise ValueError("Duplicate runner")
    if not g.groupby("race_key").馬番.transform("size").eq(g.頭数).all():raise ValueError("Incomplete field")
    for k in ["冠","速","B1","コース○"]:
        if not pd.api.types.is_bool_dtype(g[k]) or g[k].isna().any():raise ValueError(k)
    for k in ["AGI","D位置","D上がり","D複順"]:
        if not np.isfinite(g[k]).all():raise ValueError(k)
    for k in ["ssec","dsec","AGI","D上がり"]:
        g[k+"3"]=g[k].round(9).groupby(g.race_key).rank(method="min",ascending=k in ["ssec","dsec"]).le(3)
    z=g.loc[g.冠,["race_key","馬番","D位置"]].rename(columns={"馬番":"軸","D位置":"軸位置"}).merge(g,on="race_key")
    z=z[z.軸!=z.馬番].sort_values(["race_key","軸","D複順","馬番"])
    out=[]
    for label,mask in [("冠×冠・同距離",z.冠&z.dsec3),("坂最速異型・D上がり",z.速&(z.軸位置.ge(.5)!=z.D位置.ge(.5))&z.D上がり3),("コース○・平均・AGI",z["コース○"]&z.ssec3&z.AGI3)]:
        v=z[mask]
        if label!="冠×冠・同距離":
            v=v.drop_duplicates(["race_key","軸"])
            v=v[~v.B1]
        out.append(v[["race_key","軸","馬番"]].assign(条件=label))
    return pd.concat(out,ignore_index=True)

def cr_shadow(card):
    """One race with C-R and opponent probabilities already attached. No replacement."""
    if card.empty or not (card["芝・ダ"].eq("ダ") & card["距離"].eq(1800) & card["クラスコード"].eq(23)).all():
        return None
    if card.race_key.nunique()!=1 or card.horse.duplicated().any() or not card.頭数.eq(len(card)).all():
        raise ValueError("Incomplete or duplicate race card")
    a=card.dropna(subset=["baseline","rival_raw"]).copy()
    if len(a)<3:return None
    if not a[["baseline","rival_raw"]].apply(lambda x:x.between(0,1)).all().all():
        raise ValueError("Invalid probability")
    first=a.sort_values(["baseline","horse"],ascending=[False,True]).iloc[0]
    ranked=a.sort_values(["rival_raw","horse"],ascending=[False,True])
    challenger=ranked.iloc[0]
    switch=(challenger.rival_raw-first.rival_raw>=.05 and pd.notna(challenger.prior_starts)
            and challenger.prior_starts>=5)
    return dict(original=first.horse,opponent=challenger.horse,
                gated=challenger.horse if switch else first.horse,
                partners=ranked[ranked.horse!=first.horse].horse.head(2).tolist(),
                scored=len(a),total=len(card))
