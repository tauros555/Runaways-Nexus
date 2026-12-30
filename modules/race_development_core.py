from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from modules.nexus_d import predict_card
from modules.nexus_link import cached
from threadpoolctl import threadpool_limits
from rd_modules.feature_engine import build_features
from rd_modules.simulator_engine import predict, assign_grade
from rd_modules.scenario_engine import predict_scenario, scenario_adjustment
from rd_modules.monte_carlo import simulate_race
from rd_modules.route_bias import assign_route_positions

BASE = Path(__file__).resolve().parents[1]
RD_DATA = BASE / "data" / "rd"
HISTORY_FILE = RD_DATA / "history_seed_2020_2026.csv.gz"
COURSE_FILE = RD_DATA / "course_structure.csv"
THRESHOLD_FILE = RD_DATA / "scenario_thresholds.csv"

MANUAL_SCENARIOS={"S":"SLOW","M":"EVEN","H":"HIGH","上がり勝負":"SPRINT_FINISH","ロンスパ":"LONG_SPURT",
                  "SLOW":"SLOW","EVEN":"EVEN","HIGH":"HIGH","SPRINT_FINISH":"SPRINT_FINISH","LONG_SPURT":"LONG_SPURT"}
STYLE_TARGETS={
    "逃げ":(.92,.82,.76),
    "先行":(.78,.72,.68),
    "中団":(.52,.52,.50),
    "後方":(.25,.30,.32),
}

def _read_csv_any(path: Path) -> pd.DataFrame:
    last=None
    for enc in ("utf-8-sig","cp932","utf-8"):
        try:return pd.read_csv(path,encoding=enc,low_memory=False)
        except Exception as e:last=e
    raise RuntimeError(f"CSV読込失敗: {path.name}: {last}")

def load_rd_data():
    last=None; hist=None
    for enc in ("cp932","utf-8-sig","utf-8"):
        try:
            hist=pd.read_csv(HISTORY_FILE,compression="gzip",encoding=enc,low_memory=False); break
        except Exception as e:last=e
    if hist is None: raise RuntimeError(f"Race Development履歴読込失敗: {last}")
    return hist,_read_csv_any(COURSE_FILE),_read_csv_any(THRESHOLD_FILE)

def course_row(course: pd.DataFrame, place: str, surface: str, distance: float) -> dict:
    surf="芝" if str(surface).strip()=="芝" else "ダート"
    z=course[(course["場所"].astype(str)==str(place))&(course["芝・ダート"].astype(str)==surf)&
             (pd.to_numeric(course["距離"],errors="coerce")==float(distance))]
    return z.iloc[0].to_dict() if len(z) else {}

def _apply_manual_queue(pred: pd.DataFrame, manual_leaders=None, manual_positions=None):
    z=pred.copy()
    manual_leaders={int(v) for v in (manual_leaders or [])}
    manual_positions=manual_positions or {}
    if manual_leaders:
        nos=pd.to_numeric(z["馬番"],errors="coerce").fillna(-1).astype(int)
        z["LeadProb_Jockey"]=np.where(nos.isin(manual_leaders),.72,np.minimum(pd.to_numeric(z["LeadProb_Jockey"],errors="coerce").fillna(.08),.20))
    for no,style in manual_positions.items():
        hit=pd.to_numeric(z["馬番"],errors="coerce").eq(float(no))
        if not hit.any() or style not in STYLE_TARGETS: continue
        f,t,q=STYLE_TARGETS[style]
        z.loc[hit,"FirstPred_Jockey"]=f
        if "ThreePred" in z.columns: z.loc[hit,"ThreePred"]=t
        z.loc[hit,"FourPred_Jockey"]=q
        if style=="逃げ": z.loc[hit,"LeadProb_Jockey"]=max(.72,float(pd.to_numeric(z.loc[hit,"LeadProb_Jockey"],errors="coerce").iloc[0]))
    # recompute pressure-dependent fields
    lci=float(np.clip(.55*pd.to_numeric(z["LeadProb_Jockey"],errors="coerce").mean()
                      +.30*(pd.to_numeric(z["FirstPred_Jockey"],errors="coerce")>=.65).mean()
                      +.15*float(pd.to_numeric(z["FirstTurnPressure"],errors="coerce").iloc[0]),0,1))
    z["LeadCompetitionIndex_v2"]=lci
    z["FrontExposure"]=z["FourPred_Jockey"]*lci*z["FirstTurnPressure"]
    z["ClosingRelief"]=(1-z["FourPred_Jockey"])*z["ClosingOpportunity"]*lci
    z["FrontCloseTension"]=z["FourPred_Jockey"]*z["ClosingOpportunity"]*lci
    z["LeadPressure"]=z["LeadProb_Jockey"]*lci
    if manual_positions:
        z["PredFirstRank"]=z["FirstPred_Jockey"].rank(method="first",ascending=False).astype(int)
    if "ThreePred" in z.columns: z["Pred3Rank"]=z["ThreePred"].rank(method="first",ascending=False).astype(int)
    z["Pred4Rank"]=z["FourPred_Jockey"].rank(method="first",ascending=False).astype(int)
    return z,lci

def prepare_current_inputs(current):
    """実頭数と利用できる枠番を隊列モデルへ渡す。入力の原本は変更しない。"""
    x=current.copy()
    if len(x)<2:
        raise ValueError("シミュレーションには2頭以上の出走表が必要です。")
    if "頭数" not in x.columns:
        x["頭数"]=len(x)
    else:
        heads=pd.to_numeric(x["頭数"],errors="coerce").fillna(len(x))
        if not (heads.between(2,28)&heads.eq(heads.round())).all():
            raise ValueError("頭数は2〜28の整数で指定してください。")
        x["頭数"]=heads.astype(int)
    frames=pd.to_numeric(x.get("枠番",pd.Series(index=x.index,dtype=float)),errors="coerce")
    if "枠" in x.columns:
        frames=frames.fillna(pd.to_numeric(x["枠"],errors="coerce"))
    valid=frames.between(1,8)&frames.eq(frames.round())
    x["枠番"]=frames.where(valid)
    return x

def run_race_development(current, history, course, thresholds, n_sims=10000, route_bias="フラット",
                         manual_scenario=None, manual_leaders=None, manual_positions=None):
    x=prepare_current_inputs(current)
    surface=str(x["芝・ダ"].iloc[0]); place=str(x["場所"].iloc[0])
    distance=float(pd.to_numeric(x["距離"],errors="coerce").iloc[0])
    date=int(pd.to_numeric(x["年月日"],errors="coerce").iloc[0]); year=int(str(date)[:4])
    cr=course_row(course,place,surface,distance)
    feat=build_features(x,history,cr)
    # The small field benefits from single-threaded tree inference.
    with threadpool_limits(limits=1, user_api="openmp"):
        pred,raceinfo=predict(feat)
    pred=assign_grade(pred,thresholds,year,surface)

    auto_scen,pred=predict_scenario(pred,raceinfo)
    manual=bool(manual_scenario or manual_leaders or manual_positions)
    if manual:
        pred,lci=_apply_manual_queue(pred,manual_leaders,manual_positions)
        raceinfo=dict(raceinfo)
        raceinfo["LeadCompetitionIndex_v2"]=lci
        raceinfo["先行圧力"]="LOW" if lci<.55 else ("MID" if lci<.65 else "HIGH")
    active=MANUAL_SCENARIOS.get(str(manual_scenario),auto_scen["PredictedScenario"]) if manual_scenario else auto_scen["PredictedScenario"]
    scen=dict(auto_scen); scen["PredictedScenario"]=active; scen["Mode"]="MANUAL" if manual else "AUTO"

    pred=scenario_adjustment(pred,active)
    if "Move_First_to_4" not in pred.columns: pred["Move_First_to_4"]=0.0
    pred=assign_route_positions(pred,cr,route_bias)

    mc_mode=active if manual_scenario else "AUTO"
    reason="手動展開" if manual else ""
    if not manual:
        try:
            result,meta=cached(x,history) or predict_card(x,history)
        except (ValueError,KeyError,TypeError,OSError) as exc:
            reason=str(exc) or type(exc).__name__
    if reason:
        mc,meta=simulate_race(pred,scen,n_sims=n_sims,mode=mc_mode,seed=5601)
        meta={**meta,"engine":"MC","fallback":reason}
        result=mc[["馬番","MC勝率","MC連対率","MC複勝率","MC逃げ率","MC平均4角順位"]]
    else:
        # Compatibility aliases for Nexus score and partner modules.
        result=result.assign(MC勝率=result.D勝率,MC複勝率=result.D複勝率)

    cols=[c for c in ["馬番","馬名","FullWinProb","ScenarioFullWinProb","展開評価","今回想定脚質",
        "PredFirstRank","Pred3Rank","Pred4ScenarioRank","初角ゾーン","最終角ゾーン","初角進路","最終角進路",
        "進路バイアス評価","LeadProb_Jockey","LeadPressure","FirstPred_Jockey","FourPred_Jockey",
        "HorseFinishPast5","PositionValue","距離変化区分","距離変化_補正ソース","距離変化_Lead補正","距離変化_初角補正","距離変化_勝率補正"]
        if c in pred.columns]
    out=pred[cols].copy().merge(result,on="馬番",how="left",validate="one_to_one")
    if out["MC勝率"].isna().any():
        raise ValueError("シミュレーションの馬番照合に失敗")
    out["race_development_prob"]=pd.to_numeric(out["MC勝率"],errors="coerce").fillna(pd.to_numeric(out.get("ScenarioFullWinProb"),errors="coerce")).fillna(0)
    return out,raceinfo,{**scen,**meta}
