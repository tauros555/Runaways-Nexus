"""Nexus D_all v0.2. Past-only numerical features and saved logistic models."""
from __future__ import annotations
from functools import lru_cache
from pathlib import Path
import json
import re
import unicodedata
import pandas as pd
import numpy as np
from scipy.special import ndtr, expit

COLS = ["race_key", "date", "year", "場所", "芝・ダ", "距離", "頭数", "馬番", "枠番", "血統登録番号", "馬名", "確定着順", "クラスコード", "年齢", "斤量", "異常コード", "通過順位1角", "通過順位2角", "通過順位3角", "通過順位4角", "上がり3Fタイム", "-3F差", "Ave-3F", "走破タイム(秒)", "トラックコード"]
CLASS_ORDER={7:0,15:0,23:1,43:2,67:3,115:4,131:4,147:4,163:5,179:6,195:7}
SURFACE={"芝":"turf", "ダ":"dirt"}

FEATURE_BASE=[
  "prior_n", "recent_form3", "recent_form5", "recent_place3", "recent_win5",
  "recent_class3", "recent_late_rel3", "same_surf_late_rel3", "recent_front3",
  "same_surf_form3", "same_surf_n", "recent_gap3", "recent_ave3",
  "prev_dist_delta", "days_since", "same_surface_last", "field_n",
  "distance", "age", "carried_weight", "draw_frac", "rival_front_pressure",
  "rival_aggressive_frac", "recent_course_switch",
]
FEATURE_CR=["forecast_position_frac", "projected_reach_margin", "projected_reach_probability", "late_rel_uncertainty", "prior_position_gain3", "relative_late_needed"]
FEATURE_OPP=["prior_rival_level3", "prior_beaten_quality3", "prior_field_level3", "prior_opponent_known3"]
CATS=["venue","class_cat"]
VARIANTS={"A_ability_pace":FEATURE_BASE,
          "B_plus_CR_style":FEATURE_BASE+FEATURE_CR,
          "C_plus_opponents":FEATURE_BASE+FEATURE_OPP,
          "D_all":FEATURE_BASE+FEATURE_CR+FEATURE_OPP}


def lag_index_codes(groups:np.ndarray, max_lag:int=5)->np.ndarray:
    """Array of strictly earlier positions in chronological order within each group."""
    n=len(groups)
    order=np.argsort(groups,kind="stable")  # input d is date sorted; stable preserves chronology
    code=groups[order]
    out=np.full((max_lag,n),-1,dtype=np.int32)
    for k in range(1,max_lag+1):
        match=code[k:]==code[:-k]
        out[k-1,order[k:][match]]=order[:-k][match]
    return out


def lag_rolling(d:pd.DataFrame,col:str,span:int,by:list[str]|str="horse") -> pd.Series:
    idx=d.attrs["lag_surf" if isinstance(by,list) else "lag_all"][:span]
    a=d[col].to_numpy(dtype=np.float64,copy=False)
    v=a[np.maximum(idx,0)]
    v=np.where(idx>=0,v,np.nan)
    counts=np.isfinite(v).sum(axis=0)
    total=np.nansum(v,axis=0)
    return pd.Series(np.divide(total,counts,out=np.full(len(d),np.nan),where=counts>0),index=d.index,dtype="float32")


def lag_std(d:pd.DataFrame,col:str,span:int=4)->pd.Series:
    idx=d.attrs["lag_all"][:span]
    a=d[col].to_numpy(dtype=np.float64,copy=False)
    v=np.where(idx>=0,a[np.maximum(idx,0)],np.nan)
    counts=np.isfinite(v).sum(axis=0)
    avg=np.divide(np.nansum(v,axis=0),counts,out=np.zeros(len(d)),where=counts>0)
    sq=np.nansum(np.where(np.isfinite(v),(v-avg)**2,0),axis=0)
    return pd.Series(np.sqrt(np.divide(sq,counts-1,out=np.full(len(d),np.nan),where=counts>1)),index=d.index,dtype="float32")


def build_features(d):
    for c in ["date","year","距離","頭数","馬番","枠番","確定着順","クラスコード","年齢","斤量","異常コード","上がり3Fタイム","-3F差","Ave-3F","走破タイム(秒)","トラックコード","通過順位1角","通過順位2角","通過順位3角","通過順位4角"]:
        d[c]=pd.to_numeric(d[c],errors="coerce")
    d=d[d["芝・ダ"].isin(SURFACE)&d["距離"].between(1000,3600)&d["race_key"].notna()&d["馬番"].between(1,28)&(((d["芝・ダ"]=="芝")&d["トラックコード"].isin([0,8]))|((d["芝・ダ"]=="ダ")&d["トラックコード"].eq(1)))].copy()
    d["horse"]=d["血統登録番号"].astype(str)
    d=d.sort_values(["date","race_key","馬番"],kind="stable").reset_index(drop=True)
    horse_codes=pd.factorize(d["horse"],sort=False)[0].astype(np.int32)
    surf_codes=pd.factorize(d["horse"].astype(str)+"_"+d["芝・ダ"].astype(str),sort=False)[0].astype(np.int32)
    d.attrs["lag_all"]=lag_index_codes(horse_codes,5)
    d.attrs["lag_surf"]=lag_index_codes(surf_codes,5)
    # Result columns are used only to construct *historical* statistics that are shifted.
    valid=d["確定着順"].gt(0)&d["異常コード"].fillna(0).eq(0)
    d["label_win"]=(valid & d["確定着順"].eq(1)).astype("int8")
    d["label_place"]=(valid & d["確定着順"].between(1,3)).astype("int8")
    n=d["頭数"].clip(lower=2)
    d["field_n"]=n.astype("float32")
    d["past_perf"]=np.where(valid,(n-d["確定着順"])/(n-1),np.nan).astype("float32")
    d["past_class_ord"]=d["クラスコード"].map(CLASS_ORDER).astype("float32")
    d["past_place"]=np.where(valid,d["確定着順"].le(3).astype(float),np.nan).astype("float32")
    d["past_win"]=np.where(valid,d["確定着順"].eq(1).astype(float),np.nan).astype("float32")
    d["past_late_sec"]=d["上がり3Fタイム"].where(d["上がり3Fタイム"].between(25,55)&valid).astype("float32")
    # A past race's actual median may be used at future race dates.
    late_median=d.groupby("race_key",sort=False)["past_late_sec"].transform("median")
    d["past_late_rel"]=(late_median-d["past_late_sec"]).clip(-7,7).astype("float32")
    # Track first available turn (some one-turn courses lack 1C/2C), zero means unavailable.
    corners=d[["通過順位1角","通過順位2角","通過順位3角","通過順位4角"]].where(lambda x:x.gt(0))
    first=corners.bfill(axis=1).iloc[:,0]
    last=corners.ffill(axis=1).iloc[:,-1]
    d["past_front"]=(1-(first-1)/(n-1)).where(valid&first.notna()).clip(0,1).astype("float32")
    d["past_pos_gain"]=((first-last)/(n-1)).where(valid&last.notna()).clip(-1,1).astype("float32")
    d["past_gap"]=d["-3F差"].where(d["-3F差"].between(-4,10)&valid).astype("float32")
    d["past_ave"]=d["Ave-3F"].where(d["Ave-3F"].between(20,65)&valid).astype("float32")

    d["prior_n"]=d.groupby("horse",sort=False).cumcount().astype("float32")

    d["recent_form3"]=lag_rolling(d,"past_perf",3)
    d["recent_form5"]=lag_rolling(d,"past_perf",5)
    d["recent_place3"]=lag_rolling(d,"past_place",3)
    d["recent_win5"]=lag_rolling(d,"past_win",5)
    d["recent_class3"]=lag_rolling(d,"past_class_ord",3)
    d["recent_late_rel3"]=lag_rolling(d,"past_late_rel",3)
    d["recent_front3"]=lag_rolling(d,"past_front",3)
    d["recent_gap3"]=lag_rolling(d,"past_gap",3)
    d["recent_ave3"]=lag_rolling(d,"past_ave",3)
    d["prior_position_gain3"]=lag_rolling(d,"past_pos_gain",3)
    # Same-surface quality/late after strictly prior starts.
    d["same_surf_late_rel3"]=lag_rolling(d,"past_late_rel",3,["horse","芝・ダ"])
    d["same_surf_form3"]=lag_rolling(d,"past_perf",3,["horse","芝・ダ"])
    d["same_surf_n"]=d.groupby(["horse","芝・ダ"],sort=False).cumcount().astype("float32")
    d["recent_course_switch"]=(d.groupby("horse",sort=False)["芝・ダ"].shift().ne(d["芝・ダ"]).fillna(False)).astype("float32")
    prev_dist=d.groupby("horse",sort=False)["距離"].shift()
    d["prev_dist_delta"]=(d["距離"]-prev_dist).clip(-1400,1400).astype("float32")/200.
    d["same_surface_last"]=(d["recent_course_switch"].eq(0)&d["prior_n"].gt(0)).astype("float32")
    prevdate=d.groupby("horse",sort=False)["date"].shift()
    today=pd.to_datetime(d["date"].astype(int).astype(str),format="%Y%m%d",errors="coerce")
    yesterday=pd.to_datetime(prevdate.astype("Int64").astype(str),format="%Y%m%d",errors="coerce")
    d["days_since"]=(today-yesterday).dt.days.clip(0,800).astype("float32")

    # PAST-OPPONENTS: a race-relative measure computed from opponents' pre-race data.
    # Critically, a target race's race-level opponent quality is only used on that horse's NEXT race.
    known=d["recent_form3"].notna()
    quality=(d["recent_form3"].fillna(.5)+.045*d["recent_class3"].fillna(1)).clip(0,1.5)
    g=d.groupby("race_key",sort=False)
    field_sum=quality.groupby(d["race_key"],sort=False).transform("sum")
    d["historical_field_quality"]=(field_sum-quality)/(g["horse"].transform("size")-1).clip(lower=1)
    d["historical_opponent_known"]=(known.groupby(d["race_key"],sort=False).transform("sum")-known.astype(int))/(g["horse"].transform("size")-1).clip(lower=1)
    d["historical_rival_level"]=d["historical_field_quality"]
    # Actual prior opponents the horse finished ahead of, measured by their pre-race strength.
    passed=(d["確定着順"].where(valid).fillna(999)).astype(float)
    t=d[["race_key"]].copy()
    t["ix"]=np.arange(len(d));t["order"]=passed;t["quality"]=quality
    t=t.sort_values(["race_key","order","ix"],ascending=[True,False,True],kind="stable")
    t["cum_opp_quality"]=t.groupby("race_key",sort=False)["quality"].cumsum()-t["quality"]
    t["beaten_count"]=t.groupby("race_key",sort=False).cumcount()
    # Cumsum (later finishers) is valid for normal finish>0. For 0 finishes, mark missing.
    t["beaten_quality"]=(t["cum_opp_quality"]/t["beaten_count"].replace(0,np.nan)).where(t["order"].ne(999))
    d["historical_beaten_quality"]=t.sort_values("ix")["beaten_quality"].to_numpy(dtype="float32")
    d["prior_rival_level3"]=lag_rolling(d,"historical_rival_level",3)
    d["prior_beaten_quality3"]=lag_rolling(d,"historical_beaten_quality",3)
    d["prior_field_level3"]=lag_rolling(d,"historical_field_quality",3)
    d["prior_opponent_known3"]=lag_rolling(d,"historical_opponent_known",3)

    # Race-card forecast from each opponent's past-only position data.
    front=d["recent_front3"].fillna(.50).clip(0,1)
    front_sum=front.groupby(d["race_key"],sort=False).transform("sum")
    d["rival_front_pressure"]=(front_sum-front)/(g["horse"].transform("size")-1).clip(lower=1)
    high=front.ge(.70).astype(float)
    high_sum=high.groupby(d["race_key"],sort=False).transform("sum")
    d["rival_aggressive_frac"]=(high_sum-high)/(g["horse"].transform("size")-1).clip(lower=1)

    # CR-INSPIRED FORECAST for ANY COURSE, NOT the original fixed D1800 model C.
    d["forecast_position_frac"]=(front-.18*(d["rival_front_pressure"]-.5)).clip(0,1)
    predlate=(.65*d["same_surf_late_rel3"]+.35*d["recent_late_rel3"]).where(d["same_surf_late_rel3"].notna(),d["recent_late_rel3"]).fillna(0).clip(-5,5)
    # Need-late is defined within each *current* field using only the entrants' pre-race forecasts.
    # Fastest (high) race-relative speed gives better finish prospect; 3rd-highest sets threshold.
    latesd=lag_std(d,"past_late_rel",4)
    d.attrs.clear()  # lag-index arrays must not propagate into Series.attrs
    d["pre_pred_late_rel"]=predlate.astype("float32")
    # Select each field's third largest (or last for fields of one or two) in one pass.
    ordered=d[["race_key","pre_pred_late_rel"]].sort_values("pre_pred_late_rel",ascending=False,kind="stable")
    best3=ordered.groupby("race_key",sort=False).head(3)
    third=d["race_key"].map(best3.drop_duplicates("race_key",keep="last").set_index("race_key")["pre_pred_late_rel"])
    d["relative_late_needed"]=third.astype("float32")
    pos_adv=.70*(d["forecast_position_frac"]-.5)
    d["projected_reach_margin"]=(predlate-third+pos_adv).clip(-6,6).astype("float32")
    d["late_rel_uncertainty"]=latesd.clip(.25,3).fillna(1.1).astype("float32")
    d["projected_reach_probability"]=ndtr((d["projected_reach_margin"]/(d["late_rel_uncertainty"]+.35)).to_numpy())

    d["venue"]=d["場所"].astype(str)
    d["class_cat"]=d["クラスコード"].fillna(-1).astype(int).astype(str)
    d["age"]=d["年齢"].astype("float32")
    d["carried_weight"]=d["斤量"].astype("float32")
    d["distance"]=d["距離"].astype("float32")
    d["draw_frac"]=(d["枠番"].clip(1,8)-1)/7
    d["surf"]=d["芝・ダ"].map(SURFACE)
    d["finish"]=d["確定着順"]
    # keep these only for evaluation, never use as feature.
    cols=["race_key","date","year","horse","馬番","馬名","venue","surf","distance","class_cat","pre_pred_late_rel","finish","label_win","label_place"]+list(dict.fromkeys(FEATURE_BASE+FEATURE_CR+FEATURE_OPP+CATS))
    out=d[list(dict.fromkeys(cols))].copy()
    return out


def normalize_probabilities(pred:pd.DataFrame,raw_win:str,raw_place:str)->pd.DataFrame:
    """Race-wise sum to 1 win / 3 places. Vectorized monotone water-filling."""
    z=pred.copy()
    codes,_=pd.factorize(z["race_key"],sort=False)
    nr=int(codes.max()+1)
    a=np.asarray(z[raw_win],float).clip(1e-8,.999)
    b=np.asarray(z[raw_place],float).clip(1e-8,.999)
    win=a/np.maximum(np.bincount(codes,weights=a,minlength=nr)[codes],1e-9)
    counts=np.bincount(codes,minlength=nr)
    wanted=np.minimum(3,counts)
    lo=np.zeros(nr,dtype=float)
    hi=np.ones(nr,dtype=float)*1e6
    for _ in range(40):
        mid=(hi+lo)/2
        s=np.bincount(codes,weights=np.minimum(1,b*mid[codes]),minlength=nr)
        hi=np.where(s>=wanted,mid,hi)
        lo=np.where(s<wanted,mid,lo)
    place=np.minimum(1,b*((lo+hi)/2)[codes])
    # Very rare numerical / model inconsistency: enforce p_win <= p_place.
    if np.any(win>place):
        place=np.maximum(win,place)
        over=np.bincount(codes,weights=place,minlength=nr)-wanted
        avail=place-win
        denom=np.bincount(codes,weights=avail,minlength=nr)
        frac=np.divide(over,denom,out=np.zeros_like(over),where=denom>0)
        place-=avail*frac[codes]
    z["p_win"]=win
    z["p_place"]=place
    return z


def add_prediction_ranks(df:pd.DataFrame)->pd.DataFrame:
    out=df.copy()
    for k,prob in [("win_rank","p_win"),("place_rank","p_place")]:
        idx=out.sort_values(["race_key",prob,"馬番"],ascending=[True,False,True],kind="stable").index
        ranked=out.loc[idx].groupby("race_key",sort=False).cumcount()+1
        out.loc[idx,k]=ranked.to_numpy(dtype=np.int16)
    out["win_rank"]=out["win_rank"].astype(np.int16)
    out["place_rank"]=out["place_rank"].astype(np.int16)
    return out



EXTRA=Path(__file__).resolve().parents[1]/"data"/"rd"/"d_history_extra.csv.gz"
KEYS=["race_key","馬番","血統登録番号"]
SUP=["クラスコード","異常コード","-3F差","Ave-3F"]
CLASSES={0:"不明",7:"未勝利",15:"新馬",23:"1勝",43:"2勝",67:"3勝",115:"L",131:"OP",147:"重賞",163:"G3",179:"G2",195:"G1"}


def infer_class(card):
    if "クラスコード" in card:
        c=pd.to_numeric(card["クラスコード"],errors="coerce").dropna()
        if len(c) and int(c.iloc[0]) in CLASSES:
            return int(c.iloc[0])
    name=unicodedata.normalize("NFKC",str(card.iloc[0].get("レース名",""))).upper()
    for k,s in [(15,"新馬"),(7,"未勝利"),(23,"1勝"),(43,"2勝"),(67,"3勝"),
                (195,"G1"),(179,"G2"),(163,"G3"),(115,"(L)"),(131,"OP")]:
        if s in name:
            return k
    return 0


@lru_cache(maxsize=1)
def _supplement(stamp):
    return pd.read_csv(EXTRA).set_index(KEYS,verify_integrity=True)


@lru_cache(maxsize=1)
def _models():
    return json.loads(Path(__file__).with_suffix(".json").read_text(encoding="utf-8"))


def predict_raw(df,model):
    # Frozen pipeline: median imputation, standardization, one-hot, logistic.
    values=df[VARIANTS["D_all"]].to_numpy(dtype=float)
    values=np.where(np.isnan(values),model["fill"],values)
    values=(values-model["mean"])/model["scale"]
    cats=[df[k].to_numpy()[:,None]==np.array(v) for k,v in zip(CATS,model["cats"])]
    return expit(np.column_stack([values,*cats]) @ np.array(model["coef"])+model["bias"])


def predict_card(card,history):
    """Run on a single race. No current results enter the feature builder."""
    x=card.copy().reset_index(drop=True)
    if len(x)<3 or not {"馬番","馬名","血統登録番号","場所","距離","芝・ダ"}.issubset(x):
        raise ValueError("出馬表の必須列または頭数が不足")
    x["date"]=pd.to_numeric(x["年月日"] if "年月日" in x else x["date"])
    for k in ["date","場所","距離","芝・ダ","R","race_key","クラスコード"]:
        if k in x and x[k].nunique(dropna=False)!=1:
            raise ValueError(f"{k} が混在")
    day=int(x.date.iloc[0])
    surf=x["芝・ダ"].iloc[0]
    cls=infer_class(x)
    if day<=20251231 or surf not in SURFACE or cls==15 or "新馬" in str(x.iloc[0].get("レース名","")):
        raise ValueError("D対象外（新馬・平地外・2025年以前）")
    if "頭数" in x and not pd.to_numeric(x.頭数).eq(len(x)).all():
        raise ValueError("宣言頭数と出走表が不一致")
    x["頭数"]=len(x)
    for k in ["血統登録番号","馬番"]:
        vals=pd.to_numeric(x[k],errors="coerce")
        if vals.isna().any() or not vals.mod(1).eq(0).all():
            raise ValueError(f"{k} 欠損または不正")
        x[k]=vals.astype("int64")
    ids=x.血統登録番号
    x["血統登録番号"]=ids.where(~ids.between(10000000,99999999),ids+2000000000)
    if x.血統登録番号.duplicated().any() or x.馬番.duplicated().any() or not x.血統登録番号.between(1900000000,2099999999).all():
        raise ValueError("馬番・血統登録番号の重複または不正")
    x["race_key"]=day*100000000+99999999
    x["year"]=day//10000
    x["クラスコード"]=cls or np.nan
    x["トラックコード"]=0 if surf=="芝" else 1
    x["年齢"]=x.year-x.血統登録番号//1000000
    if not x.年齢.between(2,20).all():
        raise ValueError("生年を確認してください")
    warnings=[]
    if not cls:
        warnings.append("クラス不明")
    x["枠番"]=pd.to_numeric(x.get("枠番",x.get("枠",np.nan)),errors="coerce")
    x["斤量"]=pd.to_numeric(x.get("斤量",np.nan),errors="coerce")
    for k,low,high in [("斤量",35,80),("枠番",1,8)]:
        x[k]=x[k].where(x[k].between(low,high))
        if x[k].isna().any():
            warnings.append(f"{k}未入力分は学習中央値")
    for k in ["確定着順","異常コード","上がり3Fタイム","-3F差","Ave-3F","走破タイム(秒)",*[f"通過順位{i}角" for i in range(1,5)]]:
        x[k]=np.nan
    # Include all starts of runners and of all their past opponents.
    # Their own form/class lags determine the runners' opponent features.
    prev=pd.to_numeric(history.date)<day
    if not prev.any():
        raise ValueError("過去履歴なし")
    last=int(history.loc[prev,"date"].max())
    runners=pd.to_numeric(history.血統登録番号,errors="coerce")
    races=history.loc[prev&runners.isin(x.血統登録番号),"race_key"]
    peers=runners[prev&history.race_key.isin(races)]
    h=history.loc[prev&runners.isin(peers)].reindex(columns=COLS).copy()
    for k in KEYS:
        h[k]=pd.to_numeric(h[k])
    if h.duplicated(["race_key","馬番"]).any():
        raise ValueError("履歴馬番に重複")
    if h[SUP].isna().any().any() and EXTRA.exists():
        extra=_supplement(EXTRA.stat().st_mtime_ns).reindex(pd.MultiIndex.from_frame(h[KEYS]))
        for k in SUP:
            h[k]=h[k].fillna(pd.Series(extra[k].values,index=h.index))
    if h["クラスコード"].isna().any() or h["Ave-3F"].isna().all():
        warnings.append("履歴の拡張列に不足あり・参考値")
    if not len(races):
        raise ValueError("出走馬の過去履歴を照合できません")
    data=pd.concat([h,x[COLS]],ignore_index=True)
    for k in ["race_key","血統登録番号"]:
        data[k]=data[k].astype("int64").astype("string")
    feat=build_features(data)
    take=feat[feat.date.eq(day)].copy().reset_index(drop=True)
    if len(take)!=len(x):
        raise ValueError("全頭のD特徴量が揃いません")
    for task in ("win","place"):
        take["raw_"+task]=predict_raw(take,_models()[f"{SURFACE[surf]}_D_all_{task}"])
    out=add_prediction_ranks(normalize_probabilities(take,"raw_win","raw_place"))
    if not np.isfinite(out[["p_win","p_place"]]).all().all():
        raise ValueError("D確率が不正")
    pressure=float(out.rival_front_pressure.mean())
    level="低" if pressure<=0.5054404236021496 else ("中" if pressure<=0.5811784438837587 else "高")
    fields={"p_win":"D勝率","p_place":"D複勝率","win_rank":"D勝順","place_rank":"D複順",
            "forecast_position_frac":"D位置","pre_pred_late_rel":"D上がり","projected_reach_margin":"D余力"}
    return out[["馬番",*fields]].rename(columns=fields),dict(engine="D_all",pressure=pressure,level=level,last=last,notes=warnings)
