"""Run once per DE file, before recalculating Excel."""
import sys,argparse
from pathlib import Path
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from modules.nexus_link import link_cards, HISTORY, KEY

def read_de(path):
    for enc in ['utf-8-sig','cp932']:
        try:
            src=pd.read_csv(path,encoding=enc,dtype=str)
            break
        except UnicodeDecodeError:
            if enc=='cp932':raise
    if src.shape[1]!=44 or not 1<=len(src)<=649:raise ValueError('出馬表は44列・見出し以外1～649行')
    x=src.iloc[:,[0,1,2,3,4,5,6,7,9,11,22,18,26,30]].copy()
    x.columns='年月日 場所 R 馬番 レース名 芝・ダ 距離 馬名 年齢 斤量 枠 血統登録番号 頭数 取込単勝'.split()
    for k in ['年月日','R','馬番','距離','年齢','斤量','枠','血統登録番号','頭数','取込単勝']:
        x[k]=pd.to_numeric(x[k],errors='coerce')
    x['年月日']=x['年月日'].where(x['年月日']>999999,x['年月日']+20000000)
    if x[KEY].isna().any().any() or x.duplicated(KEY[:4]).any():raise ValueError('DEのレース・馬番・登録番号を確認')
    return x

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--de',required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    card=read_de(args.de)
    h=pd.read_csv(HISTORY,low_memory=False)
    result=link_cards(card,h)
    try:
        from modules.m_bloodline import load_m_bundle,evaluate_m
        bundle=load_m_bundle()
        runners=bundle.get("runner")
        if runners is not None and "血統登録番号" in runners:
            keep=pd.to_numeric(runners["血統登録番号"],errors="coerce").mod(100000000).isin(card["血統登録番号"].mod(100000000))
            bundle["runner"]=runners.loc[keep].copy()
        for (_,place,_),g in card.groupby(['年月日','場所','R']):
            me=evaluate_m(g,place,int(g.距離.iloc[0]),g['芝・ダ'].iloc[0],bundle=bundle)
            result.loc[g.index,'取込Mコース']=g.馬番.map(me.set_index('馬番')['M×コース'])
    except (ImportError,FileNotFoundError,ValueError,KeyError,TypeError) as exc:
        print('Mコースは出馬表で判定',exc)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    result.to_csv(args.out,index=False,encoding='utf-8-sig')
    print('D',result['取込D勝順'].notna().sum(),'/',len(result),result['取込D状態'].value_counts().to_dict())

if __name__=='__main__':main()
