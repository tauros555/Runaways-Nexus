"""Bridge between UPDATE_NEXUS, Excel and Streamlit. No result fields from today's runners."""
from pathlib import Path
import hashlib
import pandas as pd
import numpy as np
from modules.nexus_d import infer_class,predict_card
from modules.crown_rules import num

ROOT=Path(__file__).resolve().parents[1]
HISTORY=ROOT/'data/rd/history_seed_2020_2026.csv.gz'
A3=ROOT/'data/a3_history.csv'
KEY=['年月日','場所','R','馬番','血統登録番号']
D='D勝率 D複勝率 D勝順 D複順 D位置 D上がり D余力'.split()
FIELDS=['前走日','前走A3','クラスコード',*['取込'+k for k in D],'取込D差pt','取込D先行圧','取込D履歴日','取込D状態','取込Mコース','取込照合']
LINK=KEY+FIELDS

def stamp(card):
    data=[]
    for row in card.sort_values('馬番',key=lambda v:pd.to_numeric(v)).to_dict('records'):
        data.append([int(num(row.get(k))) for k in ('年月日','R','馬番','距離')]+[
          str(row['場所']).strip(),str(row['芝・ダ']).strip(),int(num(row['血統登録番号']))%100000000,
          int(num(row.get('頭数'),len(card))),num(row.get('斤量')),num(row.get('枠番',row.get('枠')))])
    return 'D02x'+hashlib.sha256(str((infer_class(card),data)).encode()).hexdigest()[:16]

def cached(card,history=None):
    if not set(FIELDS).issubset(card) or not card['取込照合'].eq(stamp(card)).all():
        return None
    until=int(num(card['取込D履歴日'].iloc[0]))
    day=int(card['年月日'].iloc[0])
    if not 0<until<day or not pd.to_numeric(card["取込D履歴日"],errors="coerce").eq(until).all():return None
    if history is not None and history.loc[history.date<day,'date'].max()!=until:return None
    pred=card[['馬番',*['取込'+c for c in D]]].copy()
    pred.columns=['馬番',*D]
    pred=pred.apply(pd.to_numeric,errors='coerce')
    if pred.馬番.duplicated().any():return None
    for k,total,rank in [('D勝率',1,'D勝順'),('D複勝率',3,'D複順')]:
        if not pred[k].between(0,1).all() or abs(pred[k].sum()-total)>0.0002:return None
        if sorted(pred[rank])!=list(range(1,len(card)+1)):return None
    pressure=num(card['取込D先行圧'].iloc[0])
    level='低' if pressure<=0.5054404236021496 else ('中' if pressure<=0.5811784438837587 else '高')
    note=str(card['取込D状態'].iloc[0])
    return pred,dict(engine='D_all',pressure=pressure,level=level,last=until,notes=[] if note=='OK' else [note],precomputed=True)

def link_cards(cards,history,a3_path=A3):
    cards=cards.reset_index(drop=True).copy()
    output=cards[KEY].copy()
    for k in FIELDS:output[k]=pd.Series(index=cards.index,dtype=object)
    flags={}
    recorded={}
    if a3_path.exists():
        old=pd.read_csv(a3_path,encoding='utf-8-sig',low_memory=False)
        if 'horse_id' not in old:
            old['horse_id']=None
        for date,hid,flag in old[['race_date','horse_id','a3']].itertuples(index=False,name=None):
            if num(hid) and pd.notna(flag):
                recorded.setdefault(int(num(hid))%100000000,[]).append(int(num(date)))
                flags[(int(num(date)),int(num(hid))%100000000)]=int(str(flag).lower() in ('true','1','1.0','○','〇'))
    prev=history.loc[pd.to_numeric(history['単勝オッズ'],errors='coerce').gt(0),['date','血統登録番号']].copy()
    prev['id']=pd.to_numeric(prev['血統登録番号'],errors='coerce')%100000000
    for day,part in cards.groupby('年月日'):
        day=int(day)
        last=prev.loc[prev.date<day].groupby('id').date.max()
        for i,hid in part['血統登録番号'].items():
            hid=int(num(hid))%100000000
            known=max((int(last.get(hid,0)),max((d for d in recorded.get(hid,[]) if d<day),default=0)))
            if known:
                output.at[i,'前走日']=known
                output.at[i,'前走A3']=flags.get((known,hid))
        for _,g in part.groupby(['場所','R']):
            ix=g.index
            output.loc[ix,'クラスコード']=infer_class(g) or None
            try:
                pred,info=predict_card(g,history)
            except (ValueError,KeyError,TypeError,OSError) as e:
                output.loc[ix,'取込D状態']='対象外・'+str(e)
                continue
            pred=pred.set_index('馬番').loc[pd.to_numeric(g.馬番)]
            for k in D:output.loc[ix,'取込'+k]=pred[k].to_numpy()
            top=pred.D勝率.nlargest(2).tolist()
            output.loc[ix,'取込D差pt']=round((top[0]-top[1])*100,9)
            output.loc[ix,'取込D先行圧']=info['pressure']
            output.loc[ix,'取込D履歴日']=info['last']
            output.loc[ix,'取込D状態']='・'.join(info['notes']) or 'OK'
            output.loc[ix,'取込照合']=stamp(g)
    return output

def attach_links(cards,link):
    out=cards.copy()
    for k in FIELDS:out[k]=link[k].to_numpy()
    curr=pd.to_datetime(out['年月日'].astype(str),format='%Y%m%d',errors='coerce')
    prior=pd.to_datetime(pd.to_numeric(out['前走日'],errors='coerce').astype('Int64').astype(str),format='%Y%m%d',errors='coerce')
    out['前走間隔日']=(curr-prior).dt.days
    return out
