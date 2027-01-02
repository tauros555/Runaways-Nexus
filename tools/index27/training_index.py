"""Nexus 調教判定指数 1.0"""
from pathlib import Path
import pandas as pd
import numpy as np
import argparse,json
def read(path,**kw):
    enc='utf-8-sig'
    try:
        with open(path,'rb') as f:f.readline().decode(enc)
    except UnicodeDecodeError:enc='cp932'
    return pd.read_csv(path,encoding=enc,encoding_errors='replace',**kw)
def extract(card,hill,wood):
    d=card.reset_index(drop=True).copy()
    dt=pd.to_datetime(d.date.astype(str),format='%Y%m%d')
    sat=dt-pd.to_timedelta((dt.dt.weekday-5)%7,unit='D')
    keys={i:pd.to_numeric(d.血統登録番号).astype('int64')*100000000+((sat if i else dt)-pd.Timedelta(days=i or 1)).dt.strftime('%Y%m%d').astype('int64') for i in [10,9,8,7,6,5,3,2,0]}
    out={}
    for kind,paths,t in [('坂',hill,'Time1'),('W',wood,'5F')]:
        cols=['血統登録番号','年月日','場所','Lap1','Lap2',t]+(['4F','6F'] if kind=='W' else [])
        pieces=[]
        for path in paths:
            opts={}
            head=read(path,nrows=0)
            if '血統登録番号' not in head.columns:
                if not str(head.columns[0]).isdigit():raise ValueError('想定外のヘッダー '+str(path))
                labels=('血統登録番号 場所 年月日 曜日 時刻 馬名 C 性別 年齢 調教師 Time1 Time2 Time3 Time4 Lap4 Lap3 Lap2 Lap1' if kind=='坂' else '血統登録番号 場所 コース 年月日 曜日 時刻 馬名 C 性別 年齢 調教師 6F 5F 4F 3F 2F 1F Lap6 Lap5 Lap4 Lap3 Lap2 Lap1').split()
                if len(head.columns)<len(labels):raise ValueError('列数不足 '+str(path))
                opts=dict(header=None,names=labels+['extra'+str(i) for i in range(len(head.columns)-len(labels))])
            for x in read(path,usecols=cols,chunksize=100000,**opts):
                x=x[pd.to_numeric(x.年月日,errors='coerce').between(int((dt.min()-pd.Timedelta(days=16)).strftime('%Y%m%d')),int(dt.max().strftime('%Y%m%d')))].copy()
                if x.empty:continue
                for c in cols:
                    if c!='場所':x[c]=pd.to_numeric(x[c],errors='coerce')
                x.loc[x.血統登録番号.between(1,99999999),'血統登録番号']+=2000000000
                pieces.append(x.dropna(subset=['血統登録番号','年月日']))
        if not pieces:raise ValueError(kind+'の対象日付がありません。CSVの期間をご確認ください')
        x=pd.concat(pieces,ignore_index=True)
        x=x[x[t].between(1,998)].sort_values([t,'Lap1','Lap2'],kind='stable')
        x.index=x.血統登録番号.astype('int64')*100000000+x.年月日.astype('int64')
        x=x[~x.index.duplicated()]
        for k,days in [('前',[10,9]),('中',[8,7,6,5]),('当',[3,2]),('前日',[0])]:
            y=pd.concat([x.reindex(keys[i]).set_axis(d.index) for i in days]).sort_values([t,'Lap1','Lap2'])
            y=y[~y.index.duplicated()].reindex(d.index)
            for c in cols[2:]:
                out[k+kind+c]=y[c] if c=='場所' else y[c].where(y[c].between(1,998))
        del x,pieces
    return pd.concat([d,pd.DataFrame(out)],axis=1)
def band(x,limits):
    return pd.cut(x,[-np.inf]+limits+[np.inf],right=False).astype(str).where(x.notna(),'無')
def features(x):
    z={}
    for k in ['前','中','当','前日']:
        h=x[k+'坂Time1'];w=x[k+'W5F']
        z[k+'_種']=pd.Series(np.select([h.notna()&w.notna(),h.notna(),w.notna()],['併','坂','W'],'無'),index=x.index)
        z[k+'_坂']=band(h,[52,54,55,56,57,58,60,63,65,68,70])
        z[k+'_W']=band(w,[64,66,67,68,69,70,72,75])
        for typ in ['坂','W']:
            a=x[k+typ+'Lap1'];b=x[k+typ+'Lap2']
            lap=pd.Series(np.select([a<b,a>b,a==b],['加','減','平'],'無'),index=x.index)
            z[k+'_'+typ+'終']=band(a,[11.6,12,12.5,13,14])
            z[k+'_'+typ+'型']=z[k+'_'+typ+'終']+lap
            z[k+'_'+typ+'場時計']=x[k+typ+'場所'].fillna('無')+z[k+'_'+typ]
        for c,lim in [('4F',[50,51,52,53,54,55,57]),('6F',[80,82,84,86,88,90])]:
            z[k+'_W'+c]=band(x[k+'W'+c],lim)
    z['組_経路']=z['前_種']+z['中_種']+z['当_種']
    z['組_前当']=z['前_種']+z['当_種']
    z['組_中当']=z['中_坂']+z['当_種']
    z['組_W連続']=z['前_W終']+z['当_W終']
    z['組_坂連続']=z['前_坂型']+z['当_坂型']
    z['組_前W当坂']=z['前_W終']+z['当_坂型']
    z['組_前坂当W']=z['前_坂型']+z['当_W終']
    course=x.場所+x.馬場+x.距離.astype(int).astype(str)
    for k,v in {'種':z['当_種'],'中坂':band(x.中坂Time1,[57]),'W終':band(x.当WLap1,[12]),'W5':band(x.当W5F,[68]),'前日':z['前日_種'],'坂型':z['当_坂型']}.items():
        z['場_'+k]=course+v
    return pd.DataFrame(z)
def eligible(x,z):
    return z[['前_種','中_種','当_種','前日_種']].ne('無').any(axis=1)&x.馬場.isin(['芝','ダ'])&~pd.to_datetime(x.date.astype(str)).dt.dayofweek.isin([2,3])
def predict(x,model=None):
    if model is None:model=json.loads(Path(__file__).with_name('training_index.json').read_text(encoding='utf8'))
    z=features(x)
    valid=eligible(x,z)
    out=x[['date','場所','レース番号','馬番','馬名','血統登録番号']].copy()
    out['調教判定指数']=pd.Series(pd.NA,index=x.index,dtype='Int64')
    out['評価']='対象外'
    out['経路']=z.組_経路
    out['前日']=z.前日_種
    out['段階数']=z[['前_種','中_種','当_種','前日_種']].ne('無').sum(axis=1)
    for s,m in model.items():
        i=valid & x.馬場.eq(s)
        v=z[i]
        if v.empty:continue
        raw=pd.Series(0.,index=v.index)
        for group in ['前','中','当','前日','組','場']:
            part=sum((v[k].map(w).fillna(0.) for k,w in m['weights'].items() if k.startswith(group+'_')),start=pd.Series(0.,index=v.index))
            raw+=part
            out.loc[i,group+'寄与pt']=(part*100).round(3)
        score=np.searchsorted(m['cuts'],raw,side='right')+1
        out.loc[i,'調教判定指数']=score
        out.loc[i,'評価']=np.select([score>=91,score>=71,score>=31],['S','A','B'],'C')
    out['レース内順位']=out.groupby(['date','場所','レース番号']).調教判定指数.rank(ascending=False,method='min').astype('Int64')
    return out
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for c in ['card','hill','wood','out']:ap.add_argument('--'+c,required=True)
    a=ap.parse_args()
    x=read(a.card).rename(columns={'芝・ダ':'馬場'})
    x['馬場']=x.馬場.replace({'ダート':'ダ'})
    if x.duplicated(['date','場所','レース番号','馬番']).any():raise ValueError('馬番重複')
    predict(extract(x,[a.hill],[a.wood])).to_csv(a.out,index=False,encoding='utf-8-sig')
