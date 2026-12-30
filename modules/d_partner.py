"""Pre-race picks only. No filtering on results, price or popularity."""
import pandas as pd
from modules.crown_rules import num

def recommend(df):
    rows=df.to_dict('records')
    for r in rows:
        r['本線']=r['穴相手']=r['展開相性']=r['本線理由']=r['穴理由']=''
        r['本線馬番']=r['穴馬番']=0
    def label(r):return f"{int(r['馬番'])} {r['馬名']}"
    def key(r):return num(r.get('D複順'),99),int(r['馬番'])
    def front(r):return float(r['D位置'])>=.5
    fastest=min((r['hill_last'] for r in rows if r['hill_last']>0),default=-1)
    for a in rows:
        if not 0<=num(a.get('D位置'),-1)<=1:continue
        others=sorted([r for r in rows if r['馬番']!=a['馬番']],key=key)
        same=next((r for r in others if key(r)[0]<=3 and pd.notna(r['D位置']) and front(a)==front(r)),None)
        if same is None:a['本線理由']='同型のD複3位以内なし'
        elif same['partner_b1']:
            a['本線']='見送り・B1'
            a['本線理由']=label(same)+' はB1。繰り上げなし'
        else:
            a['本線']=label(same)
            a['本線馬番']=int(same['馬番'])
            a['本線理由']=f"同型・D複{int(same['D複順'])}位"
        b=next((r for r in others if r['hill_last']==fastest),None)
        if b is None:a['穴理由']='最速馬が軸のみ、または時計なし'
        elif pd.isna(b['D位置']) or front(a)==front(b) or not 2<=num(b['D勝順'])<=6:
            a['穴理由']=label(b)+' は異型かつD勝2～6位に該当せず'
        else:
            a['穴相手']=label(b)
            a['穴馬番']=int(b['馬番'])
            a['穴理由']=f"異型・坂路最速{fastest:.1f}秒・D勝{int(b['D勝順'])}位"+('・B1注意' if b['partner_b1'] else '')
            rear,lead=(b,a) if front(a) else (a,b)
            if lead['D位置']-rear['D位置']>=.4 and num(rear.get('D上がり'),-999)>num(lead.get('D上がり'),999):
                a['展開相性']='後方の上がり優位'
    return pd.DataFrame(rows,index=df.index)
