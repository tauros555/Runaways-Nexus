"""Fixed policy for prospective evaluation. No probability adjustments."""
import json
from pathlib import Path
import pandas as pd
WATCH=json.loads(Path(__file__).with_name('pick_watch.json').read_text('utf-8'))

def course(place,surface,distance):
    s=str(surface).strip()[:1]
    return f'{str(place).strip()}{s}{int(distance)}'

def notice(key):
    if key in WATCH:return f'⚠️ 馬連・ワイド見｜{key}　単勝は判定対象外。馬連・ワイド合算で{WATCH[key]}'
    return ''

def select(main,key):
    result={'コース':key,'判定':'見' if key in WATCH else '対象外','理由':WATCH.get(key,''),'軸':'','相手':'','相手番号':'','注意':''}
    if 'D複順' not in main:return result
    order=main.sort_values(['D複順','馬番'])
    crowns=order.loc[order.crown_flag]
    if crowns.empty:
        if not result['理由']:result['理由']='クラウンなし'
        return result
    a=crowns.iloc[0]
    label=lambda r:f"{int(r['馬番'])} {r['馬名']}"
    result['軸']=label(a)
    if key in WATCH:return result
    if not a['本線馬番']:
        result['理由']=a['本線理由'] or '同型本線なし'
        return result
    others=order[order.馬番!=a.馬番]
    turf=key[2:3]=='芝' and int(key[3:])>=1900
    picks=others[others.D複順.between(4,6)] if turf else others[others.馬番==a.本線馬番]
    if picks.empty:
        picks=others[others.馬番==a.本線馬番]
        turf=False
    if picks.empty:
        result['理由']='相手の馬番照合不可'
        return result
    result.update(判定='芝流し' if turf else '同型本線',
                  理由='芝1900m以上・D複4〜6位、軸を除く' if turf else a['本線理由'],
                  相手=' ／ '.join(label(r) for _,r in picks.iterrows()),
                  相手番号=' '.join(str(int(i)) for i in picks.馬番))
    warnings=[]
    for _,r in picks.iterrows():
        if r.partner_b1:warnings.append(label(r)+' B1')
    if key.endswith('ダ1800') and order.D上がり.rank(ascending=False,method='min').loc[picks.index].le(3).any():
        warnings.append('📝 本線相手のD予測上がり3位以内')
    result['注意']=' ／ '.join(warnings)
    return result
