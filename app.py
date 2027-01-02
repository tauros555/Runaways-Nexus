import os
os.environ.setdefault("OMP_NUM_THREADS","1")
from pathlib import Path
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import streamlit as st

from modules.training_radar import load_training
from modules.finishup_research import attach as attach_finishup_research
from modules.pedigree_core import load_masters, evaluate_pedigree_core
from modules.partner_compatibility import anchor_candidates, rank_partners
from modules.nexus_partner_v4 import build_partner_recommendations
from modules.race_development_core import load_rd_data, run_race_development
from modules.nexus_probability import add_training_features
from modules.odds import fetch_win_odds
from modules.value import add_value_metrics
from modules.jra_track import fetch_jra_track_conditions
from modules.m_bloodline import FILES as M_BLOODLINE_FILES, load_m_bundle, evaluate_m, attach_m_signature, add_distance_m
from modules.m_autogen import ensure_current_horses
from modules.data_refresh import dataset_status, dataset_signature, sync_inbox
from modules.day_before_training import load_day_before_bundle, attach_day_before_training
from modules.crown_rules import add_crown_flags
from modules.trainer_rules_v26 import apply_trainer_rules
from modules.course_judgement_v29 import apply_course_judgement
from rd_modules.route_bias import render_route_grid

BASE=Path(__file__).resolve().parent
DATA=BASE/"data"/"training_current.csv"
A3_HISTORY=BASE/"data"/"a3_history.csv"
from modules.nexus_link import link_cards,attach_links,cached,FIELDS,HISTORY
from modules.nexus_d import EXTRA
from modules.d_partner import recommend
from modules import nexus_s, nexus_policy
from modules.crown_rules import num

st.set_page_config(page_title="Runaway's Nexus",page_icon="🏇",layout="wide")

st.markdown("""
<style>
.stApp{background:#061525;color:#eef6ff}
[data-testid='stSidebar']{background:#081c30}
.n-title{font-size:34px;font-weight:900;color:#f6fbff;margin-bottom:0}
.n-sub{color:#7fd7f5;margin-top:0}
.pick{border:1px solid #2e95b8;border-radius:14px;padding:14px 16px;margin:8px 0;background:#08233a}
.pick-hot{border-color:#49b889}
.tag{display:inline-block;padding:3px 8px;border-radius:8px;margin:2px 4px 2px 0;background:#0d3a4e;border:1px solid #2e95b8;font-size:12px}
.tag-good{background:#103c32;border-color:#3ab67f}
.tag-warn{background:#3d2d10;border-color:#d99f34}
.tag-bad{background:#3c1720;border-color:#d35e70}
.tag-crown{background:#4a3a08;border-color:#e3bd43;color:#fff4b0;font-weight:900}
.crown-mark{font-size:20px;font-weight:900;color:#ffd75e;margin-right:6px}
.small{font-size:12px;opacity:.78}
[data-testid='stMetric']{background:#08233a;border:1px solid #1f7ea5;border-radius:12px;padding:8px}
div.stButton>button{border:1px solid #2e95b8;border-radius:10px;background:#0b2941;color:#f5fbff;font-weight:700}
[data-testid='stImage'] img{border-radius:14px;border:1px solid #1f7ea5}
</style>
""",unsafe_allow_html=True)

st.title("Runaway's Nexus")

def _positive(v):
    s=str(v).strip().lower()
    return s in {"1","true","yes","有","あり","〇","○","◎","★"}

def _file_signature(path: Path) -> str:
    """
    canonical CSVの更新を確実に検知するための軽量シグネチャ。
    mtime_ns + size を使用。ファイルが無い場合も状態をキー化する。
    """
    try:
        stt=path.stat()
        return f"{path.name}:{stt.st_mtime_ns}:{stt.st_size}"
    except FileNotFoundError:
        return f"{path.name}:missing"

def _training_signature() -> str:
    return "|".join([
        _file_signature(DATA),
        _file_signature(A3_HISTORY),
    ])

@st.cache_data(show_spinner=False)
def get_training(signature=None):
    # signature は Streamlit のキャッシュキーに含める。
    # 引数名を "_" で始めると Streamlit がハッシュ対象から除外するため、
    # 更新済みCSVを読まず古いDataFrameが残る。
    rows=load_training(DATA,A3_HISTORY)
    # Legacy exports lack D data. Build once and retain only the small card table in this cache.
    need=[]
    for _,g in rows.groupby(["年月日","場所","R"]):
        if "取込D状態" not in g or g["取込D状態"].isna().any():
            need.extend(g.index)
        elif g["取込D勝順"].notna().any() and cached(g) is None:
            need.extend(g.index)
    if need:
        h,_,_=get_rd(_file_signature(HISTORY))
        sub=rows.loc[need].copy()
        sub=attach_links(sub,link_cards(sub,h))
        rows=sub if len(need)==len(rows) else pd.concat([rows.drop(index=need),sub],sort=False).sort_index()
    for c in FIELDS:
        if c in rows and c not in ("取込Mコース","取込D状態","取込照合"):
            rows[c]=pd.to_numeric(rows[c],errors="coerce")
    return rows

@st.cache_data(show_spinner="M血統マスタ読込中...")
def get_m(signature=None):
    # generated_runner_m.csv 等の更新時も自動でキャッシュを切り替える。
    return load_m_bundle()

@st.cache_data(show_spinner="血統マスタ読込中...")
def get_pedigree():
    return load_masters()

@st.cache_resource(show_spinner="Race Simulator履歴読込中...",max_entries=1)
def get_rd(signature=None):
    # history_seed 等の更新時も自動でキャッシュを切り替える。
    return load_rd_data()

@st.cache_data(ttl=60,show_spinner=False,max_entries=100)
def get_pick_win_odds(date,place,race_no,horse_signature):
    # 注目レース欄だけ短時間キャッシュする。馬番・馬名の変更もキーへ反映。
    horses=[{"horse_no":no,"horse_name":name} for no,name in horse_signature]
    return fetch_win_odds(date,place,race_no,horses,force_update=False)

def race_selector(df,key="race_select"):
    x=df[["年月日","場所","R","レース名","芝・ダ","距離"]].copy()
    x["年月日"]=pd.to_numeric(x["年月日"],errors="coerce")
    x["R"]=pd.to_numeric(x["R"],errors="coerce")
    x["距離"]=pd.to_numeric(x["距離"],errors="coerce")
    x=x[x["年月日"].between(20000101,20991231)&x["R"].between(1,12)]
    x=x.groupby(["年月日","場所","R"],as_index=False).agg(
        {"レース名":"first","芝・ダ":"first","距離":"first"}
    ).sort_values(["年月日","場所","R"],ascending=[False,True,True])
    opts=[]; labels={}
    for _,r in x.iterrows():
        o=(int(r["年月日"]),str(r["場所"]),int(r["R"]))
        opts.append(o)
        ds=str(o[0]); d=f"{ds[:4]}/{ds[4:6]}/{ds[6:]}"
        labels[o]=f"{d} {o[1]}{o[2]}R {r['芝・ダ']}{int(r['距離'])}m {r['レース名']}"
    if not opts:
        return None,None,None,df.iloc[:0]
    sel=st.selectbox("レース選択",opts,format_func=lambda z:labels[z],key=key)
    d,p,r=sel
    cur=df[(pd.to_numeric(df["年月日"],errors="coerce")==d)&
           (df["場所"].astype(str)==p)&(pd.to_numeric(df["R"],errors="coerce")==r)].copy().sort_values("馬番")
    return d,p,r,cur

def training_flags(r):
    """通常A3と高勝率A3を独立した判定として保持する。"""
    return {
        "通常A3":_positive(r.get("A3LAP判定","")),
        "高勝率A3":_positive(r.get("A3高勝率Lap","")),
        "調教師判定":_positive(r.get("調教師判定","")),
        "調教コース":bool(r.get("course_badge",False)),
        "B3":bool(r.get("b3_badge",False)),
        "地雷":bool(r.get("jirai_badge",False)),
    }

def training_mark(r):
    f=training_flags(r)
    if f["地雷"]: return "×"
    if f["高勝率A3"] and f["調教師判定"]: return "◎"
    if f["高勝率A3"]: return "高A3"
    if f["調教師判定"]: return "調◎"
    if f["通常A3"]: return "A3"
    if f["B3"] or f["調教コース"]: return "○"
    return "－"

def hill_1f_top_marks(race_df):
    """当週水・木の坂路1Fから、レース内最速馬（同タイム含む）を表示する。"""
    laps=[]
    for col in (" 坂 水 LAP1", " 坂 木 LAP1"):
        if col in race_df.columns:
            sec=pd.to_numeric(race_df[col],errors="coerce")
            laps.append(sec.where(sec.between(8,25)))
    marks=pd.Series("",index=race_df.index,dtype=object)
    if not laps:
        return marks
    fastest=pd.concat(laps,axis=1).min(axis=1)
    if fastest.notna().any():
        leaders=fastest.eq(fastest.min())
        marks.loc[leaders]=fastest.loc[leaders].map(lambda sec:f"🥇 {sec:.1f}")
    return marks

def detail_training(r):
    f=training_flags(r); tags=[]
    if f["調教師判定"]: tags.append("調教師◎")
    if f["高勝率A3"]: tags.append("高勝率A3")
    if f["通常A3"]: tags.append("通常A3")
    if f["B3"]: tags.append("B3")
    if f["調教コース"]: tags.append("調教コース◎")
    if f["地雷"]: tags.append("地雷×")
    return " / ".join(tags) if tags else "－"

def scenario_jp(code):
    return {"SLOW":"S","EVEN":"M","HIGH":"H","SPRINT_FINISH":"上がり勝負","LONG_SPURT":"ロンスパ"}.get(str(code),str(code))

def unadjusted_scores(merged, engine):
    # Only the selected engine supplies probabilities. MC still needs the flags for partner selection.
    use_d = engine == "D_all"
    out = merged.copy() if use_d else add_training_features(merged)
    col = "D勝率" if use_d else "MC勝率"
    p = pd.to_numeric(out[col], errors="coerce")
    if not p.between(0, 1).all() or (use_d and abs(float(p.sum()) - 1) > .0002):
        raise ValueError(f"{col}に欠損または異常があります。出馬表と予測データを確認してください。")
    out["final_nexus_prob"] = p
    if use_d:
        out["MC勝率"] = p
        out["MC複勝率"] = out["D複勝率"]
    return out

def expected_market(odds):
    o=pd.to_numeric(odds,errors="coerce")
    inv=1/o
    return inv/inv.sum() if inv.notna().any() else pd.Series(np.nan,index=o.index)

@st.cache_data(show_spinner=False,max_entries=8)
def get_today_pick_cards(pick_date,source_signature,_day):
    # The inputs prefixed with "_" are large data objects. Their file signatures
    # are included in source_signature so only updated data rebuilds the cards.
    race_cards={}
    if _day.empty:
        return race_cards
    for (place,rno),g in _day.groupby(["場所","R"],sort=True):
        surface=str(g["芝・ダ"].iloc[0]); distance=int(pd.to_numeric(g["距離"],errors="coerce").iloc[0])
        race_name=str(g["レース名"].iloc[0])
        gg=apply_trainer_rules(g)
        gg=add_crown_flags(gg)
        horses=[]
        for _,r in gg.iterrows():
            crown_reasons=[z.strip() for z in str(r.get("crown_reasons","")).split(" / ") if z.strip()]
            reasons=[]
            if _positive(r.get("A3高勝率Lap","")):
                reasons.append("高勝率A3")
            if r["研究"]:reasons.append(r["研究"])
            if r["警戒"] and r["crown_flag"]:reasons.append(r["警戒"])
            if num(r.get("取込D勝順")) and r["crown_flag"]:
                reasons.append(f"D勝{int(r['取込D勝順'])}位・複{int(r['取込D複順'])}位")
            if _positive(r.get("調教師判定_正式",r.get("調教師判定",""))):
                reasons.append("調教師判定○")
            reasons=list(dict.fromkeys(reasons))
            if crown_reasons or reasons:
                idx_value=num(r.get("調教判定指数"))
                if 1 <= idx_value <= 100:
                    idx_grade=str(r.get("調教評価","")).strip()
                    idx_rank=int(num(r.get("調教順位")))
                    if idx_grade in ("S","A","B","C"):
                        reasons.append(f"調教指数 {int(idx_value)}（{idx_grade}）" + (f"・{idx_rank}位" if idx_rank else ""))
                horses.append({
                    "row":r,
                    "reasons":reasons,
                    "crown_reasons":crown_reasons,
                    "crown_mark":str(r.get("crown_mark","") or ""),
                })
        if horses:
            race_cards[(str(place),int(rno))]={
                "place":str(place),"rno":int(rno),"race_name":race_name,
                "surface":surface,"distance":distance,"horses":horses
            }
    return race_cards

# ---------------------------------------------------------
# DATA
# ---------------------------------------------------------
# Existing external updater can overwrite canonical files directly.
# If it drops newer files into data/inbox, import them automatically at app startup.
auto_import_messages=sync_inbox()

# sync_inbox() 後のファイル状態でシグネチャを作る。
# training_current.csv / a3_history.csv は専用シグネチャで即時更新を検知。
data_sig=dataset_signature()
training_sig=_training_signature()+"|"+_file_signature(HISTORY)+"|"+_file_signature(EXTRA)

df=get_training(training_sig)
df=attach_finishup_research(df,BASE/'data'/'finishup_research_current.csv')
db_current,db_master=load_day_before_bundle()

# ---------------------------------------------------------
# 0. DATA UPDATE STATUS / AUTO RELOAD
# ---------------------------------------------------------
st.markdown("## データ更新状況")
if auto_import_messages:
    for _msg in auto_import_messages:
        if "取込完了" in _msg:
            st.success("自動取込: " + _msg)
ds=dataset_status()
c1,c2=st.columns([4,1])
with c1:
    st.dataframe(ds[["データ","状態","更新日時","経過時間","サイズMB"]],use_container_width=True,hide_index=True)
with c2:
    st.metric("読込可能",f"{int((ds['状態']=='OK').sum())}/{len(ds)}")
    if st.button("🔄 更新確認・再読込",use_container_width=True,key="data_refresh"):
        msgs=sync_inbox()

        # canonical CSV更新後にメモリ上のDataFrameを強制破棄。
        get_training.clear()
        get_m.clear()
        get_pedigree.clear()
        get_rd.clear()

        if msgs:
            for msg in msgs:
                st.caption(msg)

        # rerun後は新しいファイルシグネチャで必ず再読込される。
        st.rerun()
st.caption("canonical CSVの更新時刻・サイズをキャッシュキーとして監視します。UPDATE_NEXUS後はアプリ再起動不要で、画面rerunまたは「更新確認・再読込」で最新CSVへ切り替わります。data/inbox への新ファイル投入にも対応します。")
st.divider()

# ---------------------------------------------------------
# 1. TODAY'S NEXUS PICK
# ---------------------------------------------------------
st.markdown("## TODAY’S NEXUS PICK / 注目レース")
dates=sorted(pd.to_numeric(df["年月日"],errors="coerce").dropna().astype(int).unique(),reverse=True)
pick_date=st.selectbox("注目開催日",dates,index=0,key="pick_date") if dates else None
day=df[pd.to_numeric(df["年月日"],errors="coerce").eq(pick_date)].copy() if pick_date else df.iloc[:0].copy()

if "正式王冠" in day:
    with st.expander("中間金～月 ｜ 正式判定と旧土日の比較"):
        st.caption("厩舎・クラウンに金～月を採用。一般コースの拡張と画像条件は参考。前週と当週は水木。Wは5F以上の終い1F。時計の0は記録なし。")
        show_all=st.checkbox("全馬を表示",key="midweek_all")
        sub_mid=day if show_all else day[day["判定差分"].fillna("").astype(str).str.strip().ne("")]
        cols_mid=["場所","R","馬番","馬名","調教師","判定差分","画像該当","旧王冠","正式王冠","旧調教師","正式調教師","旧コース","参考コース","土日坂4F","金～月坂4F","金～月W5F","前週坂4F","当週坂4F","前週W終1F","当週W終1F","旧厩舎冠","正式厩舎冠","旧コース冠","正式コース冠","中間坂LAP1","中間坂終2区間"]
        if sub_mid.empty:
            st.caption("差分・画像条件の該当なし")
        else:
            st.dataframe(sub_mid[[c for c in cols_mid if c in sub_mid]].sort_values(["場所","R","馬番"]),hide_index=True)
# 1レース=1カード。判定とオッズは別々にキャッシュする。
pick_sources=[DATA,A3_HISTORY,BASE/"data"/"finishup_research_current.csv",
              BASE/"data"/"day_before_training_current.csv",
              BASE/"data"/"day_before_training_effect_master.csv"]
pick_sources += list(M_BLOODLINE_FILES.values())
pick_sources.append(BASE/"data"/"nexus_m"/"generated_runner_m.csv")
pick_signature=training_sig+"|"+"|".join(_file_signature(p) for p in pick_sources)
live_pick=st.checkbox("PICKの単勝オッズをオンライン取得",value=False)
for (p,n),g in day.groupby(["場所","R"]):
    state_key=f"odds_data_{pick_date}_{p}_{n}_{training_sig}"
    odds=st.session_state.get(state_key,{})
    if live_pick:
        sig=tuple((int(z["馬番"]),str(z["馬名"])) for _,z in g.iterrows())
        try:
            odds,_=get_pick_win_odds(pick_date,p,int(n),sig)
        except Exception:
            continue
        if odds:st.session_state[state_key]=odds
    if isinstance(odds,dict) and odds:
        for idx,r in g.iterrows():
            entry=odds.get(int(r["馬番"])) or {}
            if isinstance(entry,dict) and num(entry.get("odds"))>=1:
                day.at[idx,"取込単勝"]=float(entry["odds"])
                df.at[idx,"取込単勝"]=float(entry["odds"])
pick_signature+=str(day["取込単勝"].tolist()) if "取込単勝" in day else ""
if "取込D勝順" in day:
    st.caption(f"D計算済み {day['取込D勝順'].notna().sum()} / {len(day)}頭 ｜ 単勝未取得時は3倍未満の条件を保留")

race_cards=get_today_pick_cards(pick_date,pick_signature,day)

if "取込D状態" in day:
    with st.expander("Dの計算状況と未取得項目"):
        progress=day.groupby(["場所","R","取込D状態"],dropna=False).size().rename("頭数").reset_index()
        st.dataframe(progress,use_container_width=True,hide_index=True)
        st.caption("Dの複順は3着以内確率の順位。前走の調教記録がない場合は、なごり判定を保留します。")
if not race_cards:
    st.info("この開催日に正式採用済みの注目条件該当馬はありません。")
else:
    for (place,rno),card in race_cards.items():
        pick_key=nexus_policy.course(place,card['surface'],card['distance'])
        pick_note=nexus_policy.notice(pick_key)
        horse_html=[]

        for item in card["horses"]:
            r=item["row"]; reasons=item["reasons"]
            crown_reasons=item.get("crown_reasons",[])
            crown_mark=item.get("crown_mark","") or ("👑" if crown_reasons else "")
            od=num(r.get("取込単勝")) or None
            odds_text=f"{float(od):.1f}倍" if od is not None else "未取得"
            # 追加クラウン理由側に既に👑が含まれる場合も二重表示しない。
            crown_labels=[str(z).lstrip("👑").strip() for z in crown_reasons]
            crown_tags="".join(f"<span class='tag tag-crown'>👑 {z}</span>" for z in crown_labels)
            tags="".join(f"<span class='tag tag-good'>{z}</span>" for z in reasons)
            trainer_name=str(r.get("調教師","") or "").strip()
            jockey_name=str(r.get("騎手","") or "").strip()
            trainer_name="" if trainer_name in {"nan","None","<NA>","0"} else trainer_name
            jockey_name="" if jockey_name in {"nan","None","<NA>","0"} else jockey_name

            training_reason=any(
                z in reasons
                for z in ["高勝率A3","通常A3","調教師判定○","調教師◎","調教コース◎","B3"]
            )
            person_parts=[]
            if (crown_reasons or training_reason) and trainer_name:
                person_parts.append(f"調教師 {trainer_name}")
            if jockey_name:
                person_parts.append(f"騎手 {jockey_name}")
            people=f"<span class='small'>{' ｜ '.join(person_parts)}</span><br>" if person_parts else ""

            horse_html.append(
                f"<div style='padding:8px 0;border-top:1px solid rgba(127,215,245,.18)'>"
                f"<span class='crown-mark'>{crown_mark}</span>"
                f"<span style='font-size:18px;font-weight:900'>{int(r['馬番'])} {r['馬名']}</span> "
                f"<span class='small'>単勝 {odds_text}</span><br>"
                f"{people}{crown_tags}{tags}</div>"
            )
        st.markdown(
            f"<div class='pick pick-hot'><b>{place}{rno}R {card['race_name']}</b> "
            f"<span class='small'>{card['surface']}{card['distance']}m｜{len(card['horses'])}頭該当</span>"
            + (f"<div style='margin:8px 0;padding:9px 12px;background:#fff1cc;color:#773500;border-left:4px solid #df8200;font-weight:800'>{pick_note}</div>" if pick_note else "")
            + "".join(horse_html) + "</div>",
            unsafe_allow_html=True
        )

st.caption("👑 クラウン ｜ 🔥 単勝型・強化 ｜ 💣 短距離強化 ｜ 📝 継続研究 ｜ ☠️ 警戒。一般の調教師判定○と高勝率A3も区別して表示。")
st.divider()

# ---------------------------------------------------------
# 2. ALL RACE SELECTOR
# ---------------------------------------------------------
st.markdown("## 全レース選択")
d,venue,race_no,current=race_selector(df,"main_race")
if current.empty:
    st.warning("レースデータがありません。")
    st.stop()

race_name=str(current["レース名"].iloc[0])
surface=str(current["芝・ダ"].iloc[0]).strip()
distance=int(pd.to_numeric(current["距離"],errors="coerce").iloc[0])
race_key=f"{d}_{venue}_{race_no}"

# ---------------------------------------------------------
# 3. RACE INFO + TRACK
# ---------------------------------------------------------
st.markdown(f"## {venue}{race_no}R {race_name}")
st.markdown(f"**{surface}{distance}m** ｜ {len(current)}頭")

now=datetime.now(ZoneInfo("Asia/Tokyo"))
today=int(now.strftime("%Y%m%d"))
yesterday=int((now-timedelta(days=1)).strftime("%Y%m%d"))

valid_dates=pd.to_numeric(df["年月日"],errors="coerce")
valid_dates=valid_dates[(valid_dates>=20000101)&(valid_dates<=20991231)]
latest_loaded_date=int(valid_dates.max()) if not valid_dates.empty else int(d)

# 0:00〜7:59は、最新取込日が前日なら前開催日のJRA情報を自動参照する。
rollover_previous_day=(
    now.hour < 8
    and int(d)==yesterday
    and int(d)==latest_loaded_date
)
is_live=(int(d)==today or rollover_previous_day)

official={}; jra_errors=[]
if is_live:
    rc1,rc2=st.columns([1,4],vertical_alignment="center")
    with rc1:
        if st.button("🔄 JRA再取得",use_container_width=True,key=f"jra_refresh_{race_key}"):
            fetch_jra_track_conditions.clear()
            for k in [
                f"going_init_{race_key}",
                f"cush_init_{race_key}",
                f"moist_init_{race_key}",
                f"weather_init_{race_key}",
            ]:
                st.session_state.pop(k,None)
            st.rerun()
    with rc2:
        if rollover_previous_day:
            st.caption("JRA公式馬場情報を自動取得（早朝の前開催日ロールオーバー）。")
        else:
            st.caption("JRA公式馬場情報を自動取得。")

    with st.spinner("JRA馬場情報取得中..."):
        cond,jra_errors=fetch_jra_track_conditions()
        official=cond.get(venue,{})
else:
    st.caption("過去日レースのためJRA現在値は自動適用しません。")

if official:
    op=[]
    if official.get("turf_going"): op.append(f'芝 {official["turf_going"]}')
    if official.get("cushion") is not None: op.append(f'Cushion {float(official["cushion"]):.1f}')
    if official.get("dirt_going"): op.append(f'ダ {official["dirt_going"]}')
    if official.get("dirt_moisture") is not None: op.append(f'ダ含水率 {float(official["dirt_moisture"]):.1f}%')
    if official.get("weather"): op.append(f'天候 {official["weather"]}')
    st.success("JRA公式 ｜ "+" / ".join(op))
elif is_live:
    st.warning("JRA公式値を取得できませんでした。手動入力で分析できます。")
    if jra_errors:
        with st.expander("JRA自動取得エラー",expanded=False):
            for err in jra_errors[-8:]:
                st.code(err)

st.markdown("### 馬場情報")
going_opts=["良","稍重","重","不良"]

if surface=="芝":
    official_going=official.get("turf_going") if official else None
    official_cush=official.get("cushion") if official else None
    official_weather=official.get("weather") if official else None

    going_key=f"going_{race_key}"
    if not st.session_state.get(f"going_init_{race_key}",False):
        st.session_state[going_key]=official_going if official_going in going_opts else "良"
        st.session_state[f"going_init_{race_key}"]=True

    cush_key=f"cush_{race_key}"
    if not st.session_state.get(f"cush_init_{race_key}",False):
        st.session_state[cush_key]=f"{float(official_cush):.1f}" if official_cush is not None else ""
        st.session_state[f"cush_init_{race_key}"]=True

    weather_key=f"weather_{race_key}"
    if not st.session_state.get(f"weather_init_{race_key}",False):
        st.session_state[weather_key]=str(official_weather or "晴")
        st.session_state[f"weather_init_{race_key}"]=True

    c1,c2,c3=st.columns(3)
    going=c1.selectbox("馬場状態",going_opts,key=going_key)
    cushion_text=c2.text_input("クッション値",key=cush_key,placeholder="未取得なら手動入力")
    weather=c3.text_input("天候",key=weather_key)

    try:
        cushion=float(cushion_text) if str(cushion_text).strip() else None
    except ValueError:
        cushion=None
        c2.warning("クッション値は数値で入力してください。")
    moisture=None

else:
    official_going=official.get("dirt_going") if official else None
    official_moisture=official.get("dirt_moisture") if official else None
    official_weather=official.get("weather") if official else None

    going_key=f"going_{race_key}"
    if not st.session_state.get(f"going_init_{race_key}",False):
        st.session_state[going_key]=official_going if official_going in going_opts else "良"
        st.session_state[f"going_init_{race_key}"]=True

    moist_key=f"moist_{race_key}"
    if not st.session_state.get(f"moist_init_{race_key}",False):
        st.session_state[moist_key]=f"{float(official_moisture):.1f}" if official_moisture is not None else ""
        st.session_state[f"moist_init_{race_key}"]=True

    weather_key=f"weather_{race_key}"
    if not st.session_state.get(f"weather_init_{race_key}",False):
        st.session_state[weather_key]=str(official_weather or "晴")
        st.session_state[f"weather_init_{race_key}"]=True

    c1,c2,c3=st.columns(3)
    going=c1.selectbox("馬場状態",going_opts,key=going_key)
    moisture_text=c2.text_input("含水率",key=moist_key,placeholder="未取得なら手動入力（例 5.8）")
    weather=c3.text_input("天候",key=weather_key)

    try:
        moisture=float(moisture_text) if str(moisture_text).strip() else None
    except ValueError:
        moisture=None
        c2.warning("含水率は数値で入力してください。")
    cushion=None

# M auto-generation / unresolved queue
m_status,m_queue,m_generated=ensure_current_horses(current)
# 自動生成マスタのファイル更新をキャッシュキーに反映する。
# 毎回 get_m.clear() すると画面操作ごとに全M血統マスタを読み直すため廃止。
_m_generated_sig=_file_signature(BASE/"data"/"nexus_m"/"generated_runner_m.csv")
mb=get_m(dataset_signature()+"|generated|"+_m_generated_sig)
if not m_generated.empty:
    base_runner=mb.get("runner",pd.DataFrame())
    mb["runner"]=pd.concat([base_runner,m_generated],ignore_index=True,sort=False).drop_duplicates("血統登録番号",keep="last")
m_eval=evaluate_m(current,venue,distance,surface,going=going,cushion=cushion,moisture=moisture,bundle=mb)
m_eval=m_eval.merge(m_status[["馬番","M付与状態","M自動生成","M補完待ち"]],on="馬番",how="left")
m_eval["M表示"]=np.where(m_eval["M補完待ち"].fillna(False),"未",m_eval["M評価"].fillna("－"))
cur=current.merge(m_eval,on="馬番",how="left")
cur=attach_day_before_training(cur,db_current,db_master)
cur=apply_trainer_rules(cur)
cur=apply_course_judgement(cur)
cur=add_crown_flags(cur)

# ---------------------------------------------------------
# 4. MAIN STARTING TABLE (pre-analysis)
# ---------------------------------------------------------
st.markdown("### 出馬表")
pre=cur.copy()
pre["調教"]=pre.apply(training_mark,axis=1)
pre["前日追い"]=pre["前日追い表示"].fillna("")
pre["M血統"]=pre["M表示"].fillna("－")
pre["展開"]="－"
pre["単勝"]=pre.get("取込単勝","－")
pre["王冠"]=pre["crown_mark"].fillna("")
pre["厩舎"]=pre["厩舎タイプ"].fillna("")
pre["コース"]=pre["コース調教役割"].fillna("")
precols=[c for c in ["馬番","馬名","王冠","警戒","研究","騎手","調教師","所属","調教","調教判定指数","調教評価","調教順位","厩舎","コース","前日追い","M血統","展開","単勝"] if c in pre.columns]
st.dataframe(pre[precols],use_container_width=True,hide_index=True)
st.caption("M血統：◎=正式採用級のプラス条件（現馬場で強い逆風があれば○へ） / ○=プラス適性 / △=中立・保留 / ×=再現性あるマイナス / －=今回参照条件なし / 未=M未付与")

# ---------------------------------------------------------
# 5. ANALYZE / AUTO-MANUAL SIMULATOR
# ---------------------------------------------------------
from modules.nexus_d import CLASSES, infer_class
st.markdown("### Race Simulator D")
st.caption("AUTO は平地の非新馬戦で D_all を使用。MANUAL は従来の MC で展開を再計算します。")
with st.expander("Dの入力確認・斤量の補足"):
    cls0=infer_class(cur)
    cls=st.selectbox("クラス（不明時は選択）",list(CLASSES),index=list(CLASSES).index(cls0),
                     format_func=CLASSES.get,key=f"d_class_{race_key}")
    weights=cur[["馬番","馬名"]].copy()
    weights["斤量"]=pd.to_numeric(cur.get("斤量",np.nan),errors="coerce").astype(float) if "斤量" in cur else np.nan
    weights=st.data_editor(weights,hide_index=True,disabled=["馬番","馬名"],
        column_config={"斤量":st.column_config.NumberColumn("斤量",min_value=35.,max_value=80.,step=0.5)},
        key=f"d_kg_{race_key}_{training_sig}")
    st.caption("空欄の斤量は学習時中央値を使用。入力後は分析を実行してください。")
d_card=cur.copy()
d_card["クラスコード"]=cls or np.nan
d_card["斤量"]=weights["斤量"].to_numpy()
mode=st.segmented_control("展開モード",["AUTO","MANUAL"],default="AUTO",key=f"sim_mode_{race_key}")
manual_scenario=None; manual_leaders=[]; manual_positions={}
if mode=="MANUAL":
    manual_scenario=st.selectbox("想定ペース",["S","M","H","上がり勝負","ロンスパ"],index=1,key=f"pace_{race_key}")
    horse_opts={f"{int(r['馬番'])} {r['馬名']}":int(r["馬番"]) for _,r in cur.iterrows()}
    leader_labels=st.multiselect("逃げ馬（追加・削除・指定）",list(horse_opts),key=f"leaders_{race_key}")
    manual_leaders=[horse_opts[z] for z in leader_labels]
    with st.expander("各馬の想定位置を修正",expanded=False):
        for _,r in cur.iterrows():
            no=int(r["馬番"])
            val=st.selectbox(f"{no} {r['馬名']}",["AUTO","逃げ","先行","中団","後方"],
                             key=f"pos_{race_key}_{no}")
            if val!="AUTO": manual_positions[no]=val

d_signature=("agi_s_v1",data_sig,training_sig,_file_signature(EXTRA),cls,tuple(weights["斤量"].fillna(-1)),mode,
             str(manual_scenario),str(manual_positions),str(manual_leaders))
run_label="再シミュレーション" if mode=="MANUAL" else "Nexus分析を実行"
if st.button(f"▶ {run_label}",type="primary",use_container_width=True,key=f"run_{race_key}"):
    with st.spinner("Race Simulator / Nexus計算中..."):
        hist,rd_course,thresholds=get_rd(_file_signature(HISTORY))
        rd,raceinfo,scenario=run_race_development(
            d_card,hist,rd_course,thresholds,n_sims=10000,route_bias="フラット",
            manual_scenario=manual_scenario if mode=="MANUAL" else None,
            manual_leaders=manual_leaders if mode=="MANUAL" else None,
            manual_positions=manual_positions if mode=="MANUAL" else None,
        )
        # Pedigree labels are needed for legacy MC partner compatibility only.
        inputs=cur
        if scenario.get("engine")!="D_all":
            turf,dirt,ped_course=get_pedigree()
            ped=evaluate_pedigree_core(cur,turf,dirt,ped_course)
            inputs=cur.merge(ped,on="馬番",how="left",validate="one_to_one")
        merged=inputs.merge(rd,on=["馬番","馬名"],how="left",validate="one_to_one")
        merged=attach_m_signature(merged,mb)
        merged=add_distance_m(merged,mb)
        nexus=unadjusted_scores(merged,scenario.get("engine"))
        if scenario.get('engine')=='D_all':
            scenario['notes']=list(scenario.get('notes') or [])
            try:
                nexus=nexus_s.attach(nexus,d_card,hist,rd,scenario['notes'])
            except Exception as exc:
                scenario['notes'].append('AGI算出保留 '+str(exc))
        st.session_state[f"nexus_{race_key}"]=nexus
        st.session_state[f"raceinfo_{race_key}"]=raceinfo
        st.session_state[f"scenario_{race_key}"]=scenario
        st.session_state[f"simstate_{race_key}"]=mode
        st.session_state[f"d_signature_{race_key}"]=d_signature

if st.button("自動予測に戻す",use_container_width=False,key=f"reset_auto_{race_key}",on_click=lambda:st.session_state.update({f"sim_mode_{race_key}":"AUTO"})):
    st.rerun()

nexus=st.session_state.get(f"nexus_{race_key}")
if st.session_state.get(f"d_signature_{race_key}")!=d_signature:
    nexus=None
if nexus is None:
    st.info("Nexus分析を実行すると、勝率・相手・隊列を表示します。")
    st.stop()

raceinfo=st.session_state.get(f"raceinfo_{race_key}",{})
scenario=st.session_state.get(f"scenario_{race_key}",{})
simstate=st.session_state.get(f"simstate_{race_key}","AUTO")

m1,m2,m3,m4=st.columns(4)
if scenario.get("engine")=="D_all":
    st.caption(f"D_all v0.2 ｜ 参照履歴 {scenario['last']} まで ｜ D先行圧 {scenario['level']} ({scenario['pressure']:.3f}) ｜ Dの予測値をそのまま表示。複勝率は頭数にかかわらず3着以内の確率。")
    if scenario.get("precomputed"): st.caption("出馬表と照合済みのD事前計算を使用")
    if scenario["notes"]:
        st.warning("D入力補完　" + " / ".join(scenario["notes"]))
else:
    st.info("従来MCを使用　" + scenario.get("fallback",""))
m1.metric("展開",simstate+" / "+scenario.get("engine","MC"))
m2.metric("想定ペース",scenario_jp(scenario.get("PredictedScenario","-")))
m3.metric("LeadPressure",raceinfo.get("先行圧力","-"))
m4.metric("LeadCompetition",f"{float(raceinfo.get('LeadCompetitionIndex_v2',0)):.3f}")

# ---------------------------------------------------------
# Use the unmodified simulator output for the market comparison and all displays.
final=nexus.copy()
final=final.merge(m_eval[["馬番","M評価","M表示","M付与状態","M補完待ち","M×コース","M_STRICT_110","M_STRICT_REASON"]],on="馬番",how="left",suffixes=("","_m"))

# ---------------------------------------------------------
# 6. ODDS + PROBABILITY / VALUE
# ---------------------------------------------------------
st.markdown("### 単勝オッズ")

# IMPORTANT:
# オッズ保存用session_stateと更新ボタンのkeyを完全分離する。
# 旧版では同一keyを使っていたため、buttonのbool値がodds辞書を上書きして
# AttributeError: 'bool' object has no attribute 'get' が発生していた。
odds_key=f"odds_data_{race_key}_{training_sig}"
odds_refresh_key=f"odds_refresh_{race_key}"

refresh=st.button(
    "🔄 単勝オッズ取得 / 更新",
    use_container_width=True,
    key=odds_refresh_key,
)

cached_odds=st.session_state.get(odds_key,{})
if not isinstance(cached_odds,dict):
    cached_odds={}
    st.session_state[odds_key]={}

if refresh:
    horses=[
        {"horse_no":int(r["馬番"]),"horse_name":str(r["馬名"])}
        for _,r in current.iterrows()
        if pd.notna(r.get("馬番"))
    ]
    data,errs=fetch_win_odds(
        d,venue,race_no,horses,
        force_update=refresh
    )
    if refresh:
        get_pick_win_odds.clear()
    st.session_state[odds_key]=data if isinstance(data,dict) else {}
    st.session_state[f"odds_err_{race_key}"]=errs
    cached_odds=st.session_state[odds_key]
    st.rerun()

odds_data=cached_odds if isinstance(cached_odds,dict) else {}

def _odds_item(horse_no):
    if pd.isna(horse_no):
        return {}
    item=odds_data.get(int(horse_no),{})
    return item if isinstance(item,dict) else {}

val=final.copy()
val["単勝オッズ"]=val["馬番"].map(lambda n:_odds_item(n).get("odds"))
if "取込単勝" in val:
    val["単勝オッズ"]=pd.to_numeric(val["単勝オッズ"],errors="coerce").fillna(pd.to_numeric(val["取込単勝"],errors="coerce"))
val=add_crown_flags(val,use_link=False)
val["人気"]=val["馬番"].map(lambda n:_odds_item(n).get("popularity"))
val=add_value_metrics(val,odds_col="単勝オッズ",prob_col="final_nexus_prob")
is_d=scenario.get("engine")=="D_all" and "D勝順" in val
val["シミュ勝率"]=(val["final_nexus_prob"]*100).round(1)
val["複勝圏確率"]=(pd.to_numeric(val["MC複勝率"],errors="coerce")*100).round(1)
market=expected_market(val["単勝オッズ"])
val["市場期待"]=(market*100).round(1)
val["差pt"]=((val["final_nexus_prob"]-market)*100).round(1)
probcols=[c for c in ["馬番","馬名","D勝順","シミュ勝率","D複順","複勝圏確率","市場期待","差pt","単勝オッズ","Nexus適正オッズ","VALUE"] if c in val.columns]
source="D" if is_d else "MC"
with st.expander("市場オッズと"+source+"勝率を比較"):
    st.caption("勝率・複勝率はシミュレーション出力。適正オッズは勝率の逆数、VALUEは勝率×単勝オッズ。")
    display_cols={"シミュ勝率":source+"勝率%","複勝圏確率":source+"複勝率%","Nexus適正オッズ":source+"適正オッズ","市場期待":"市場期待%"}
    shown=val.sort_values("D勝順") if is_d else val.sort_values("final_nexus_prob",ascending=False)
    st.dataframe(shown[probcols].rename(columns=display_cols),use_container_width=True,hide_index=True)

# ---------------------------------------------------------
# 7. MAIN TABLE UPDATED
# ---------------------------------------------------------
policy_key=nexus_policy.course(cur.場所.iloc[0],cur["芝・ダ"].iloc[0],cur.距離.iloc[0])
policy_note=nexus_policy.notice(policy_key)
st.markdown("### 新・出馬表")
if policy_note:st.warning(policy_note)
main=val.copy()
main["調教"]=main.apply(training_mark,axis=1)
finishup_current=cur.set_index("馬番")
main["仕上げ点"]=main["馬番"].map(finishup_current["仕上げ点"])
main["仕上げ状態"]=main["馬番"].map(finishup_current["仕上げ状態"]).fillna("未生成")
main["仕上げ指数"]=main.apply(lambda r:f"{int(r['仕上げ点'])}/7" if pd.notna(r.get('仕上げ点')) else str(r.get('仕上げ状態','未生成')),axis=1)
main["B1警告"]=main["馬番"].map(finishup_current["B1警告"]).fillna(False).astype(bool).map(lambda b:'⚠️B1' if b else '')
hill_1f_marks=hill_1f_top_marks(cur)
main["坂路1F"]=main["馬番"].map(pd.Series(hill_1f_marks.to_numpy(),index=cur["馬番"])).fillna("")
main["前日追い"]=main["前日追い表示"].fillna("")
main["M血統"]=main["M表示"].fillna("－")
main["展開"]=main["展開評価"].fillna("－")
main["シミュ勝率"]=main["シミュ勝率"].map(lambda z:f"{z:.1f}%" if pd.notna(z) else "－")
main["単勝"]=pd.to_numeric(main["単勝オッズ"],errors="coerce").map(lambda z:f"{z:.1f}" if pd.notna(z) else "－")
main["王冠"]=main["crown_mark"].fillna("")
main["厩舎"]=main["厩舎タイプ"].fillna("")
main["コース"]=main["コース調教役割"].fillna("")
is_d=scenario.get("engine")=="D_all" and "D勝順" in main
if is_d:
    main=recommend(main)
    main["D勝率%"]=main["D勝率"].mul(100).round(1)
    main["D3着内%"]=main["D複勝率"].mul(100).round(1)
    main["D脚質"]=np.where(main["D位置"].isna(),"－",np.where(main["D位置"]>=.5,"前","後"))
    main["B1警告"]=np.where(main.partner_b1,"⚠️B1",main["B1警告"])
main_view=main.copy()
main_view["冠の理由"]=main_view["crown_reasons"]
if is_d:
    for label,pct,rank in [("D勝率","D勝率%","D勝順"),("D複勝率","D3着内%","D複順"),("AGI","AGI%","AGI順")]:
        if pct in main and rank in main:
            main_view[label]=[f"{p:.1f}%{chr(9311+int(r))}" if pd.notna(p) and pd.notna(r) and 1<=r<=20 else "－" for p,r in zip(main[pct],main[rank])]
    st.caption("丸数字はレース内順位。D複勝率は3着以内、AGIは上がり3Fが3位以内の予測確率。")
    metrics=["D勝率","D複勝率","AGI","AGI注目","D脚質"]
else:
    metrics=["シミュ勝率"]
main_cols=["馬番","馬名","王冠","警戒",*metrics,"調教","調教判定指数","調教評価","調教順位","坂路1F","仕上げ指数","厩舎","コース","前日追い","M血統","展開","単勝"]
main_view=main_view.reindex(columns=main_cols,fill_value="－").rename(columns={"厩舎":"厩舎判定","コース":"コース判定"})
st.dataframe(main_view,use_container_width=True,hide_index=True)
st.caption("坂路1F🥇＝当週水・木の坂路終い1Fがこのレースで最速。同タイムは全頭表示。")
with st.expander("出走馬・クラウン・警戒の詳細"):
    info=main.assign(冠の理由=main.crown_reasons)
    st.dataframe(info[[k for k in ["馬番","馬名","騎手","調教師","所属","王冠","冠の理由","研究","警戒","B1警告"] if k in info]],hide_index=True,use_container_width=True)
if is_d:
    with st.expander("D・AGIの詳細と同距離の上がり時計"):
        numeric=["馬番","馬名","D勝順","D勝率%","D複順","D3着内%","AGI順","AGI%","同距離上がり順","平均秒","対象走","D位置","D上がり","D余力"]
        detail=main[[k for k in numeric if k in main]].round(3)
        st.dataframe(detail,hide_index=True,use_container_width=True)

# 8. RECOMMENDED PARTNERS
# ---------------------------------------------------------
st.markdown("### クラウンの相手判定")
if is_d:
    plan=nexus_policy.select(main,policy_key)
    if policy_note:
        st.caption("馬連・ワイドを見送るため、相手推奨は表示しません。")
    elif plan["判定"]=="対象外":
        st.info("固定条件の対象外　"+plan["理由"])
    else:
        st.markdown("**"+plan["判定"]+"　"+plan["軸"]+" → "+plan["相手"]+"**")
        st.caption(plan["理由"]+" ｜ 複数冠はD複最上位を軸に固定")
        if plan["注意"]:st.info(plan["注意"])
    tracking=pd.DataFrame([dict(開催日=str(cur["年月日"].iloc[0]),レース=int(cur["R"].iloc[0]),**plan)])
    st.download_button("判定記録を保存（CSV）",tracking.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"Nexus_{race_key}.csv",mime="text/csv",key=f"policy_{race_key}")
    if not policy_note:
        with st.expander("参考比較｜従来の本線と穴相手・軸の変更（固定判定には反映しません）"):
            ordered=main.sort_values(["crown_flag","D複順","馬番"],ascending=[False,True,True])
            crown_pairs=ordered.loc[ordered.crown_flag,["馬番","馬名","王冠","本線","穴相手","展開相性","本線理由","穴理由"]].copy()
            if not crown_pairs.empty:
                crown_pairs[["本線","穴相手"]]=crown_pairs[["本線","穴相手"]].replace("","該当なし")
                st.dataframe(crown_pairs,hide_index=True,use_container_width=True)
            labels={int(r["馬番"]):f"{r['crown_mark']} {int(r['馬番'])} {r['馬名']}" for _,r in ordered.iterrows()}
            anchor_no=st.selectbox("軸馬（全馬から変更可）",list(labels),format_func=labels.get,key=f"d_anchor_{race_key}")
            ax=main.loc[main.馬番.eq(anchor_no)].iloc[0]
            a,b=st.columns(2)
            a.markdown("**本線　"+(ax["本線"] or "該当なし")+"**")
            a.caption(ax["本線理由"])
            b.markdown("**穴相手　"+(ax["穴相手"] or "該当なし")+"**")
            b.caption(ax["穴理由"]+"　"+ax["展開相性"])
            st.caption("本線は予測位置を前後に二分し、同型内のD複最上位が全体3位以内。B1は繰り上げなし。穴は坂路最速の異型でD勝2～6位。M×は除外せず、相手のB1と併せて確認。")
        if 'AGI' in main:
            st.caption("AGIは上がり3Fが3位以内になる予測確率。AGI上位3頭のうちD複上位3頭と前方型（D位置0.5以上）を表示。同距離上がり順は同じ芝ダ・距離の直近最大3走の平均時計順。同タイムを含みます。")
            st.markdown("#### 📝 研究用の組み合わせ")
            st.caption("全クラウンが対象。従来の本線・穴相手には反映しません。")
            try:
                pairs=nexus_s.research(main)
                if pairs.empty:st.caption("該当なし")
                else:st.dataframe(pairs,hide_index=True,use_container_width=True)
            except Exception as exc:st.warning("研究判定保留 "+str(exc))
            try:
                cr=nexus_s.cr_view(d_card,main)
                if cr is not None:
                    st.markdown("#### 📝 ダ1800m・1勝クラス")
                    st.caption(cr[0])
                    if cr[1] is not None:st.dataframe(cr[1],hide_index=True,use_container_width=True)
            except Exception as exc:st.warning("C-R照合保留 "+str(exc))
    partners=main[["馬番","馬名","D勝順","D複順","D位置","D上がり","D余力","坂路1F","B1警告","M血統","警戒"]].sort_values("D複順")
elif policy_note:
    partners=pd.DataFrame()
    st.caption("馬連・ワイドを見送るため、従来の相手候補も非表示です。")
else:
    st.caption("D対象外または手動モード。従来の相手候補を表示中。")
    anchors=anchor_candidates(val)
    anchor_labels=[]; amap={}
    for _,r in anchors.iterrows():
        no=int(r["馬番"])
        lab=f"{no} {r['馬名']} {'◎候補' if bool(r.get('partner_anchor_eligible',False)) else ''}"
        anchor_labels.append(lab); amap[lab]=no
    anchor_label=st.selectbox("本命・注目馬",anchor_labels,key=f"anchor_{race_key}")
    anchor_no=amap[anchor_label]
    partners=rank_partners(val,anchor_no,exclude_jirai=True)
    recs=build_partner_recommendations(main,partners,anchor_no,odds_data,max_total=5)
    st.caption("相手の優先表示：坂路1F最速（同タイム全頭） → レース全体のシミュレーター勝率1位。人気は参考情報。")
    mc_win_order=main.assign(_mc_win=pd.to_numeric(main["MC勝率"],errors="coerce")).dropna(subset=["_mc_win"]).sort_values(["_mc_win","馬番"],ascending=[False,True])
    if not mc_win_order.empty and int(mc_win_order.iloc[0]["馬番"])==anchor_no:
        st.caption("勝率1位は選択中の軸馬自身です。勝率1位相手の馬連は購入対象外です。")
    if recs.empty:
        st.info("相手候補がありません。")
    else:
        for _,r in recs.iterrows():
            pop=f"{int(r['人気'])}人気" if pd.notna(r["人気"]) else "人気不明"
            odds=f"{float(r['単勝オッズ']):.1f}倍" if pd.notna(r["単勝オッズ"]) else "オッズ未取得"
            st.markdown(
                f"<div class='pick'><b>{int(r['馬番'])} {r['馬名']}</b> "
                f"<span class='tag'>{r['区分']}</span><br>{r['理由']}<br>"
                f"<span class='small'>{pop} / {odds}</span></div>",unsafe_allow_html=True
            )

# ---------------------------------------------------------
# 9. ROUTE / SIMULATOR DETAILS
# ---------------------------------------------------------
st.markdown("### 隊列予想図")
st.caption("1コーナーと最終コーナーを必ず表示。MANUAL変更後は再シミュレーション結果を表示します。")
route=val.copy()
needed={"PredFirstRank","Pred4ScenarioRank","初角ゾーン","最終角ゾーン","初角進路","最終角進路"}
if needed.issubset(route.columns):
    st.markdown(render_route_grid(route,"初角","Nexus"),unsafe_allow_html=True)
    st.markdown(render_route_grid(route,"最終","Nexus"),unsafe_allow_html=True)
else:
    st.info("隊列表示列が不足しています。再シミュレーションしてください。")

# ---------------------------------------------------------
# 11. DETAILS / COLLAPSIBLE
# ---------------------------------------------------------
st.markdown("### 詳細分析")
with st.expander("🐎 厩舎仕上げ指数（研究表示）",expanded=False):
    view=cur.copy()
    view['仕上げ指数']=view.apply(lambda r:f"{int(r['仕上げ点'])}/7" if pd.notna(r.get('仕上げ点')) else str(r.get('仕上げ状態','未生成')),axis=1)
    view['B1警告']=view['B1警告'].map(lambda b:'⚠️B1' if b else '')
    view['調教データ']=view['CSV補完'].map(lambda b:'h/w原票補完' if b else '判定CSV')
    cols=[c for c in ['馬番','馬名','調教師','仕上げ指数','B1警告','前週土日調教','調教データ'] if c in view.columns]
    st.dataframe(view[cols],use_container_width=True,hide_index=True)
    if view['CSV調教師判定要確認'].any():
        st.warning('調教師判定CSVに計算エラーの馬がいます。該当馬の調教師判定○と最低5点の適用を確認してください。')
    st.caption('判定CSVの時計が欠ける場合は同じ馬・厩舎・日付のh/w原票で補います。勝率への加点はありません。B1は警告を表示し点数を制限しません。函館・札幌と障害は対象外です。')
with st.expander("👑 クラウンルール該当詳細",expanded=False):
    crown_view=val.copy()
    crown_view=crown_view[pd.to_numeric(crown_view.get("crown_count",0),errors="coerce").fillna(0)>0]
    if crown_view.empty:
        st.info("このレースにクラウンルール該当馬はいません。")
    else:
        show=crown_view[[c for c in ["馬番","馬名","crown_mark","crown_count","crown_reasons"] if c in crown_view.columns]].rename(columns={
            "crown_mark":"王冠","crown_count":"該当数","crown_reasons":"王冠理由",
        })
        st.dataframe(show,use_container_width=True,hide_index=True)

with st.expander("前日追い判定詳細",expanded=False):
    dd=cur.copy()
    dd=dd[dd["前日坂路あり"].fillna(False)]
    if dd.empty:
        st.info("このレースに前日坂路追い該当馬はいません。")
    else:
        show_cols=[c for c in ["馬番","馬名","調教師","芝・ダ","前日追い表示","前日追いタイプ","前日追い正式採用","前日追い備考"] if c in dd.columns]
        st.dataframe(dd[show_cols],use_container_width=True,hide_index=True)
    st.caption("時計は内部保持のみ。前日追い判定は本体スコアへ固定加点しません。")

with st.expander("厩舎判定詳細",expanded=False):
    td=cur.copy()
    show_cols=[c for c in ["馬番","馬名","調教師","調教師判定_正式","厩舎タイプ","厩舎信頼度","厩舎理由","厩舎統計"] if c in td.columns]
    st.dataframe(td[show_cols],use_container_width=True,hide_index=True)
    st.caption("厩舎タイプは馬券用途の説明情報です。シミュレーションの勝率には加点しません。")

with st.expander("コース判定詳細",expanded=False):
    cd=cur.copy()
    show_cols=[c for c in ["馬番","馬名","コース判定","コース調教役割","コース判定理由","crown_reasons"] if c in cd.columns]
    st.dataframe(cd[show_cols],use_container_width=True,hide_index=True)
    st.caption("ver2.9表示：単🔥=頭型 / 軸=軸型 / 紐=相手型 / 補=監視。複合表記（単🔥・軸、紐・補）あり。コース役割は固定加点せず、単勝妙味はオッズ確認後に別判定します。")

with st.expander("調教詳細",expanded=False):
    td=current.copy()
    td["通常A3"]=td.apply(lambda r:"○" if training_flags(r)["通常A3"] else "－",axis=1)
    td["高勝率A3"]=td.apply(lambda r:"○" if training_flags(r)["高勝率A3"] else "－",axis=1)
    td["調教師判定表示"]=td.apply(lambda r:"○" if training_flags(r)["調教師判定"] else "－",axis=1)
    td["B3表示"]=td.apply(lambda r:"○" if training_flags(r)["B3"] else "－",axis=1)
    td["調教コース表示"]=td.apply(lambda r:"○" if training_flags(r)["調教コース"] else "－",axis=1)
    td["地雷表示"]=td.apply(lambda r:"×" if training_flags(r)["地雷"] else "－",axis=1)
    td["調教表示"]=td.apply(detail_training,axis=1)
    st.dataframe(td[["馬番","馬名","通常A3","高勝率A3","調教師判定表示","B3表示","調教コース表示","地雷表示","調教表示"]],use_container_width=True,hide_index=True)

with st.expander("調教判定データ監査",expanded=False):
    audit_cols=["A3LAP判定","A3高勝率Lap","調教師判定","B3LAP判定","コース判定","地雷ラップ判定"]
    missing=[c for c in audit_cols if c not in current.columns]
    if missing: st.error("調教元データに不足列があります: "+", ".join(missing))
    else:
        st.success("通常A3と高勝率A3を別列として認識しています。")
        st.dataframe(current[["馬番","馬名"]+audit_cols],use_container_width=True,hide_index=True)

with st.expander("M血統未付与管理 / 自動補完",expanded=False):
    st.caption("M未付与馬は減点せず『未』表示。父・母父・母母父の3種牡馬がM種牡馬マスタに揃えば自動生成します。")
    st.dataframe(m_status[["馬番","馬名","M付与状態","M自動生成","M補完待ち"]],use_container_width=True,hide_index=True)
    if not m_queue.empty:
        st.warning(f"補完待ち {len(m_queue)}頭")
        st.dataframe(m_queue[["馬名","父","母父","母母父","不足項目","状態"]],use_container_width=True,hide_index=True)
    else:
        st.success("このレースにM補完待ちはありません。")

with st.expander("M血統詳細",expanded=False):
    md=m_eval.copy()
    st.dataframe(md[[c for c in ["馬番","M付与状態","M表示","M評価","M9","M×コース","M×馬場状態","M物理帯","M×クッション値","M×含水率","M×馬場物理複合","Mプラス根拠","Mマイナス根拠","M評価根拠","M×距離","M×坂","M×芝ダ"] if c in md.columns]],
                 use_container_width=True,hide_index=True)

with st.expander("Simulator内部値",expanded=False):
    scols=[c for c in ["馬番","馬名","今回想定脚質","LeadProb_Jockey","LeadPressure","PredFirstRank","Pred3Rank",
                       "Pred4ScenarioRank","MC逃げ率","MC平均4角順位","PositionValue","展開評価"] if c in val.columns]
    st.dataframe(val[scols],use_container_width=True,hide_index=True)

with st.expander("相手評価の詳細",expanded=False):
    st.dataframe(partners,use_container_width=True,hide_index=True)

st.caption("M血統・調教・展開はUI上で分離表示。M◎だから勝率へ固定加点する設計にはしていません。")
