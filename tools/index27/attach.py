from training_index import *
def load_de(path):
    cols=['date','場所','レース番号','馬番','芝・ダ','距離','馬名','血統登録番号']
    x=read(path,header=None,usecols=[0,1,2,3,5,6,7,18],dtype=str)
    x.columns=cols
    if x.date.iloc[0]=='年月日':x=x.iloc[1:].copy()
    for c in ['date','レース番号','馬番','距離','血統登録番号']:
        x[c]=pd.to_numeric(x[c]).astype('int64')
    x.loc[x.date<1000000,'date']+=20000000
    x.loc[x.血統登録番号<100000000,'血統登録番号']+=2000000000
    x['馬場']=x['芝・ダ'].str.strip().replace({'ダート':'ダ'})
    x['場所']=x.場所.str.strip()
    if x.duplicated(['date','場所','レース番号','馬番']).any():raise ValueError('馬番重複')
    if not x.馬場.isin(['芝','ダ']).any():raise ValueError('DEの列順を確認してください')
    return x.reset_index(drop=True)
def attach(data,card,hill,wood):
    x=read(data,dtype=str,keep_default_na=False)
    work=extract(load_de(card),[hill],[wood])
    o=predict(work).rename(columns={'date':'年月日','レース番号':'R','評価':'調教評価','レース内順位':'調教順位'})
    clocks=['中坂Time1','中坂Lap2','中坂Lap1','当坂Lap2','当坂Lap1']
    for col in clocks:o['指数用'+col]=work[col]
    def keys(f):
        def num(k):return pd.to_numeric(f[k]).astype('int64').astype(str)
        return num('年月日')+'-'+f.場所.str.strip()+'-'+num('R')+'-'+num('馬番')
    k=keys(x)
    o.index=keys(o)
    if k.duplicated().any() or not k.isin(o.index).all():raise ValueError('出馬表のキー不一致')
    if '血統登録番号' in x:
        ids=pd.to_numeric(x.血統登録番号,errors='coerce')
        if ((ids.notna()) & (ids%100000000!=o.loc[k,'血統登録番号'].to_numpy()%100000000)).any():raise ValueError('登録番号不一致')
    for col in ['調教判定指数','調教評価','調教順位']+['指数用'+c for c in clocks]:x[col]=o.loc[k,col].to_numpy()
    tmp=Path(data).with_suffix('.index.tmp')
    x.to_csv(tmp,index=False,encoding='utf-8-sig')
    tmp.replace(data)
    print('調教指数',x.調教判定指数.count(),'/',len(x))
if __name__=='__main__':
    import sys
    attach(*sys.argv[1:])
