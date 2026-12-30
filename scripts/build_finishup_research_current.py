"""Generate the separate 0–7 trainer finishing research display at update time."""
from __future__ import annotations
import argparse
import io
import sys
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from modules.finishup_research import features,score,hydrate_missing_workouts
from modules.trainer_rules_v26 import apply_trainer_rules,formal_trainer_rule,norm,NEW_SURFACE_TRAINERS
from scripts.update_history_seed import RACE_HEADERS

def read_any(path,**kw):
    for enc in ('utf-8-sig','cp932','utf-8'):
        try:return pd.read_csv(path,encoding=enc,low_memory=False,**kw)
        except UnicodeDecodeError:pass
    raise ValueError(f'CSVを読めません: {path}')

def read_hill(path,**kw):
    try:
        return read_any(path,**kw)
    except ValueError as exc:
        if not str(exc).startswith('CSVを読めません: '):
            raise

    # TARGET may truncate a half-width horse name after a lone CP932 lead
    # byte. Repair only that final byte in the horse-name column, in memory.
    # Any malformed byte elsewhere (or anywhere else in the name) remains fatal.
    original=Path(path).read_bytes()
    repaired=[]
    count=0
    cp932_lead=range(0x81,0xA0)
    cp932_lead2=range(0xE0,0xFD)

    for line_no,row in enumerate(original.splitlines(keepends=True),start=1):
        body=row
        ending=b''
        if body.endswith(b'\r\n'):
            body,ending=body[:-2],b'\r\n'
        elif body.endswith((b'\r',b'\n')):
            body,ending=body[:-1],body[-1:]

        try:
            body.decode('cp932')
            repaired.append(row)
            continue
        except UnicodeDecodeError:
            pass

        fields=body.split(b',',6)
        if len(fields)!=7:
            raise ValueError(
                f'CSVを読めません: {path}（{line_no}行目の列構造が不正です）'
            )

        # The horse name is the sixth field (zero-based index 5).
        name=fields[5]
        is_trailing_lead=(
            len(name)>=1
            and (name[-1] in cp932_lead or name[-1] in cp932_lead2)
        )
        if not is_trailing_lead:
            raise ValueError(
                f'CSVを読めません: {path}（{line_no}行目に馬名末尾以外の破損があります）'
            )

        try:
            for index,field in enumerate(fields):
                (field[:-1] if index==5 else field).decode('cp932')
        except UnicodeDecodeError:
            raise ValueError(
                f'CSVを読めません: {path}（{line_no}行目に馬名末尾以外の破損があります）'
            ) from None

        fields[5]=name[:-1]
        repaired.append(b','.join(fields)+ending)
        count+=1

    fixed=b''.join(repaired)
    try:
        fixed.decode('cp932')
    except UnicodeDecodeError as exc:
        raise ValueError(
            f'CSVを読めません: {path}（補正後もCP932として不正なバイトがあります）'
        ) from exc

    if count==0:
        raise ValueError(f'CSVを読めません: {path}（補正対象の破損を特定できません）')

    print(f'h.csv: 馬名末尾の不完全なCP932文字 {count} 件を読み込み時に補正')
    return pd.read_csv(io.BytesIO(fixed),encoding='cp932',low_memory=False,**kw)

def main():
    a=argparse.ArgumentParser()
    for name in ['training','hill','wood','model','out']:a.add_argument('--'+name,required=True,type=Path)
    a.add_argument('--race',type=Path)
    opt=a.parse_args()
    training=read_any(opt.training,dtype=str)
    # Match the app's official judgment on the exported CSV.  Reconstructed
    # clocks may feed the research model, but must not silently change ○.
    training['_formal_trainer_ok']=apply_trainer_rules(training)['調教師判定_正式'].astype(bool)
    hill=read_hill(opt.hill,dtype=str)
    wood=read_any(opt.wood,dtype=str)
    hill_required={'血統登録番号','調教師','年月日','Time1','Lap1','Lap2','Lap3','Lap4'}
    if not hill_required.issubset(hill):raise ValueError('h.csvに不足列: '+str(sorted(hill_required-set(hill))))
    required={'血統登録番号','調教師','年月日','5F','4F','Lap1','Lap2'}
    if not required.issubset(wood):raise ValueError('w.csvに不足列: '+str(sorted(required-set(wood))))
    race=pd.DataFrame(columns=['年月日','場所','R','クラスコード'])
    if opt.race and opt.race.exists():
        race=read_any(opt.race,dtype=str,header=None)
        if race.shape[1]==82:race=race.iloc[:,:len(RACE_HEADERS)].copy()
        if race.shape[1]!=len(RACE_HEADERS):raise ValueError(f'レースデータの列数: {race.shape[1]} / 想定: {len(RACE_HEADERS)}')
        race.columns=RACE_HEADERS
        yy=pd.to_numeric(race['年'],errors='coerce');yy=yy.where(yy>=1000,yy+2000)
        mm=pd.to_numeric(race['月'],errors='coerce');dd=pd.to_numeric(race['日'],errors='coerce')
        race['年月日']=(yy*10000+mm*100+dd).astype('Int64').astype(str)
    training=hydrate_missing_workouts(training,hill,wood)
    # The three new surface-specific rules must see the same dated h.csv clock
    # when Excel exported "なし".  Preserve all other formal judgments from CSV.
    selected=training['調教師'].map(norm).isin(NEW_SURFACE_TRAINERS)
    training['_new_trainer_condition']=False
    if selected.any():
        training.loc[selected,'_new_trainer_condition']=training.loc[selected].apply(formal_trainer_rule,axis=1).astype(bool)
        training.loc[selected,'_formal_trainer_ok']=training.loc[selected,'_new_trainer_condition']
    x=features(training,wood,race)
    out=score(x,opt.model)
    opt.out.parent.mkdir(parents=True,exist_ok=True)
    out.to_csv(opt.out,index=False,encoding='utf-8-sig')
    print('研究指数',len(out),'算出',int(out.status.eq('算出').sum()),'B1',int(out['B1警告'].sum()))
    print('未算出内訳',out.loc[out.status.ne('算出'),'status'].value_counts().to_dict())

if __name__=='__main__':main()

