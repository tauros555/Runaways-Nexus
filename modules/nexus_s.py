"""Race-local AGI. Never read a current finish or re-rank D."""
from .nexus_s_shadow import predict, candidates, cr_shadow
from . import nexus_d as D
import pandas as pd
import numpy as np
from pathlib import Path
from functools import lru_cache

@lru_cache(1)
def times():
    return pd.read_csv(Path(__file__).with_name('s_times.csv.gz'),index_col=0).race3

def features(card,hist,rd,notes):
    x=card.reset_index(drop=True)
    day=int(x.get('年月日',x.get('date')).iloc[0])
    loc=x.場所.iloc[0]
    surface=x['芝・ダ'].iloc[0]
    dist=int(x.距離.iloc[0])
    ids=pd.to_numeric(x.血統登録番号).astype('int64')%100000000+2000000000
    if ids.duplicated().any() or len(x)<3:raise ValueError('馬ID・頭数')
    prior=pd.to_numeric(hist.date)<day
    hh=pd.to_numeric(hist.血統登録番号,errors='coerce')
    races=hist.loc[prior&hh.isin(ids),'race_key']
    h=hist.loc[prior&hist.race_key.isin(races)].reset_index(drop=True)
    for col in set(D.COLS+['レース上り3F','単勝オッズ'])-{'場所','芝・ダ','馬名'}:
        h[col]=pd.to_numeric(h.get(col,np.nan),errors='coerce')
    if h.単勝オッズ.notna().any():h=h[h.単勝オッズ.gt(0)]
    h=h[h['芝・ダ'].isin(['芝','ダ'])].sort_values(['date','race_key','馬番']).copy()
    if h.empty or h.duplicated(['race_key','馬番']).any():raise ValueError('履歴不足・重複')
    if D.EXTRA.exists() and h[D.SUP].isna().any().any():
        ext=D._supplement(D.EXTRA.stat().st_mtime_ns).reindex(pd.MultiIndex.from_frame(h[D.KEYS]))
        for k in D.SUP:h[k]=h[k].fillna(pd.Series(ext[k].values,index=h.index))
    sec=h['上がり3Fタイム']
    rk=h.race_key
    n=(h.頭数-1).replace(0,np.nan)
    fin=h.確定着順
    valid=fin.gt(0)&h.異常コード.fillna(0).eq(0)
    late=sec.where(valid&sec.between(25,55)).astype('float32')
    h['late']=(late.groupby(rk).transform('median')-late).clip(-7,7)
    c=h[[f'通過順位{i}角' for i in range(1,5)]].where(lambda t:t>0)
    first=c.bfill(axis=1).iloc[:,0]
    h['front']=(1-(first-1)/n).where(valid).clip(0,1).astype('float32')
    h['gain']=((first-c.ffill(axis=1).iloc[:,-1])/n).where(valid).clip(-1,1).astype('float32')
    h['sec']=sec.where(sec.between(28,60))
    h['rank']=h.sec.groupby(rk).rank(method='min')
    h['prank']=(h['rank']-1)/n
    h['target']=h['rank'].le(3).astype(float).where(h.sec.notna())
    h['pos4']=((h.頭数-h.通過順位4角)/n).where(h.通過順位4角.gt(0))
    h['gain4']=((h.通過順位4角-fin)/n).where(h.pos4.notna()&fin.gt(0))
    h['form']=((h.頭数-fin)/n).where(fin.gt(0))
    h['rdelta']=h['レース上り3F'].fillna(rk.map(times()))-h.sec
    h['mdelta']=h.sec.groupby(rk).transform('median')-h.sec
    speed=h.距離/h['走破タイム(秒)'].where(h['走破タイム(秒)']>0)
    h['speed_rel']=speed-speed.groupby(rk).transform('median')
    h['late_rec']=h['-3F差'].where(h['-3F差'].between(-5,10))
    h=h[h.血統登録番号.isin(ids)]
    if (h.sec.notna()&h.rdelta.isna()).any() or h.late_rec.isna().all():notes.append('AGI 履歴のレース上りまたは3F差に欠測')
    z=pd.DataFrame(index=pd.Index(ids,name='horse'))
    def group(f):return f.groupby('血統登録番号',sort=False)
    def last(f,k):return group(group(f).tail(k))
    for k in ["front","gain","late"]:h[k]=h[k].astype(float)
    v=last(h,3)
    z['recent_front3']=v.front.mean()
    z['recent_late_rel3']=v.late.mean()
    z['G']=v.gain.mean()
    z['S']=last(h,4).late.std().clip(.25,3).reindex(z.index).fillna(1.1)
    for k in ["recent_front3","recent_late_rel3","G","S"]:z[k]=z[k].astype("float32")
    z['days']=(pd.Timestamp(str(day))-pd.to_datetime(group(h).date.max().astype(int).astype(str))).dt.days
    same=h[h['芝・ダ']==surface]
    near=same[same.距離==dist]
    for pre,t in [('s',same),('d',near),('c',near[near.場所==loc])]:
        g=last(t,3)
        z[pre+'n']=g.sec.count().reindex(z.index,fill_value=0)
        cols='sec rank prank rdelta mdelta target pos4 gain4 form 距離 speed_rel late_rec'.split() if pre=='s' else ['sec','mdelta']
        seq=group(t).cumcount(ascending=False)
        for k in cols:
            mat=pd.concat([t.loc[seq.eq(i)].set_index('血統登録番号')[k].reindex(z.index) for i in range(3)],axis=1)
            z[pre+k]=mat.mean(axis=1)
            if pre=='s' and k=='sec':z['sstd']=mat.std(axis=1)
        if pre=='s':
            z['sbest']=g.sec.min()

            z=z.join(group(t).tail(1).set_index('血統登録番号')[['sec','mdelta','prank','form','距離','pos4']].add_prefix('last_'))
    z['distchange']=dist-z.last_距離
    z['馬番']=pd.to_numeric(x.馬番).to_numpy()
    z['頭数']=len(z)
    z['距離']=dist
    z['芝・ダ']=surface
    z['年齢']=day//10000-z.index//1000000
    z['斤量']=pd.to_numeric(x['斤量'],errors='coerce').to_numpy()
    z['クラスコード']=D.infer_class(x) or np.nan
    z['rel枠']=z.馬番/len(z)
    z['venue']='中京 中山 京都 函館 小倉 新潟 札幌 東京 福島 阪神'.split().index(loc)
    track=pd.to_numeric(x.iloc[0].get('トラックコード'),errors='coerce')
    z['外']=int(track==8)
    if surface=='芝' and track not in (0,8):notes.append('AGI 内外不明のため通常コース扱い')
    front=z.recent_front3.fillna(.5)
    high=front.ge(.7).astype(float)
    z['Q']=(front.groupby(lambda _:1).transform("sum")-front)/(len(z)-1)
    z['H']=(high.sum()-high)/(len(z)-1)
    z['pressure']=z.Q.groupby(lambda _:1).transform("mean")
    for k,name in zip('PLM',['D位置','D上がり','D余力']):
        z[k]=z.馬番.map(rd.set_index('馬番')[name])
        if not np.isfinite(z[k]).all():raise ValueError(name)
    for k in 'ssec sbest sprank srdelta smdelta starget sform L P'.split():
        z[k+'_rel']=z[k]-z[k].groupby(lambda _:1).transform("mean")
    return z

def attach(main,card,hist,rd,notes):
    z=features(card,hist,rd,notes)
    z['AGI']=predict(z)
    z['AGI%']=(100*z.AGI).round(1)
    z['AGI順']=z.AGI.round(9).rank(method='min',ascending=False).astype(int)
    z['同距離上がり順']=z.dsec.round(9).rank(method='min').astype('Int64')
    z['平均秒']=z.dsec.round(2)
    z['対象走']=z.dn.astype(int)
    out=main.merge(z[['馬番','AGI','AGI%','AGI順','同距離上がり順','平均秒','対象走','ssec','dsec']],on='馬番',validate='1:1',how='left')
    if out.AGI.isna().any():raise ValueError('馬番不一致')
    out['AGI注目']=['・'.join(s for s,flag in [('D複3',d<=3),('前方',p>=.5)] if flag) if a<=3 else '' for a,d,p in zip(out.AGI順,out.D複順,out.D位置)]
    return out

def research(m):
    f=m.copy()
    f['頭数']=len(f)
    f['race_key']=1
    f['冠']=f.crown_flag.astype(bool)
    f['速']=f.hill_last.eq(f.hill_last.where(f.hill_last.gt(0)).min())
    f['B1']=f.partner_b1.astype(bool)
    f['コース○']=f['コース判定_bool'].eq(True).fillna(False).astype(bool)
    pairs=candidates(f)
    tags={}
    for _,r in f[f.冠].iterrows():
        for k,t in [('本線馬番','本線'),('穴馬番','穴')]:
            if r[k]:tags.setdefault(tuple(sorted([int(r.馬番),int(r[k])])),set()).add(t)
    names=f.set_index('馬番').馬名.to_dict()
    records={}
    for _,r in pairs.iterrows():
        a,b=int(r.軸),int(r.馬番)
        key=tuple(sorted([a,b]))
        rec=records.setdefault(key,{'組み合わせ':f'{a} {names[a]} × {b} {names[b]}','既存推奨':'・'.join(sorted(tags.get(key,[]))) or '追加','📝 研究条件':[]})
        label=r.条件+f'（該当馬 {b}）'
        rec['📝 研究条件'].append(label)
    for rec in records.values():rec['📝 研究条件']=' / '.join(rec['📝 研究条件'])
    return pd.DataFrame(records.values())

CR_FILE=Path(__file__).resolve().parents[1]/'data'/'cr_pre_race_probs.csv'
def cr_view(card,m,path=CR_FILE):
    if card['芝・ダ'].iloc[0]!='ダ' or int(card.距離.iloc[0])!=1800 or D.infer_class(card)!=23:return None
    if not path.is_file():path=Path(__file__).with_name('cr_2026.csv')
    v=pd.read_csv(path,encoding='utf-8-sig',dtype={'race':str})
    place='札幌 函館 福島 新潟 東京 中山 中京 京都 阪神 小倉'.split().index(card.場所.iloc[0])+1
    prefix=f'{int(card.年月日.iloc[0])}{place:02d}'
    suffix=f'{int(card.R.iloc[0]):02d}'
    v=v[v.race.str.fullmatch(prefix+'[0-9]{4}'+suffix,na=False)].copy()
    if v.empty:return '当該レースのC-R事前値なし',None
    if v.race.nunique()!=1:raise ValueError('複数レース一致')
    z=card[['馬番','馬名','芝・ダ','距離']].copy()
    z['頭数']=len(z)
    z['距離']=1800
    z['クラスコード']=23
    z['race_key']=v.race.iloc[0]
    z['horse']=pd.to_numeric(card.血統登録番号)%100000000+2000000000
    v['horse']=pd.to_numeric(v.horse)%100000000+2000000000
    if not v.horse.isin(z.horse).all():raise ValueError('出走馬不一致')
    z=z.merge(v[['horse','baseline','rival_raw','prior_starts']],on='horse',how='left',validate='1:1')
    a=cr_shadow(z)
    if a is None:return 'C-R評価が3頭未満',None
    z=z.merge(m[['馬番','D勝順','D複順','AGI順']],on='馬番',validate='1:1')
    ok=z.baseline.notna()&z.rival_raw.notna()
    for k,name in [('baseline','元C-R順'),('rival_raw','相手強度順')]:
        z[name]=z[k].where(ok).rank(method='min',ascending=False).astype('Int64')
    z['注目']=['・'.join(t for t,b in [('勝1一致',w==1 and h==a['opponent']),('3指標上位',d<=3 and g<=3 and pd.notna(r) and r<=3)] if b) if valid else '未評価' for w,h,d,g,r,valid in zip(z.D勝順,z.horse,z.D複順,z.AGI順,z.相手強度順,ok)]
    return f"C-R評価 {a['scored']}/{len(z)}頭。未評価馬は順位対象外",z[['馬番','馬名','D勝順','D複順','AGI順','元C-R順','相手強度順','注目']].sort_values('相手強度順')
