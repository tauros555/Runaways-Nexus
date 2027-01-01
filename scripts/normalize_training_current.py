from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

HEADERS = [
"年月日","場所","R","馬番","レース名","芝・ダ","距離","馬名","性別","騎手","調教師","所属","父","芝・ダ","コースID","所属",
"日にち判定","前日判定","水曜日判定","木曜日判定","先週の土曜日判定","先週の日曜日判定","2w前の土曜日判定","2w前の日曜日判定",
"坂2w前 土 TIME1","坂2w前 土 LAP1","坂2w前 土 LAP2","坂2w前 日 TIME1","坂2w前 日 LAP1","坂2w前 日 LAP2",
"坂1w前 土 TIME1","坂1w前 土 LAP1","坂1w前 土 LAP2","坂1w前 日 TIME1","坂1w前 日 LAP1","坂1w前 日 LAP2",
" 坂 水 TIME1"," 坂 水 LAP1"," 坂 水 LAP2"," 坂 水 LAP3"," 坂 水 LAP4"," 坂 木 TIME1"," 坂 木 LAP1"," 坂 木 LAP2"," 坂 木 LAP3"," 坂 木 LAP4"," 坂 前日 TIME1",
"ウ2w前 土 １F","ウ2w前 日 １F","ウ1w前 土 １F","ウ1w前 土 5F","ウ1w前 日 １F","ウ1w前 日 5F",
"ウ 水 1F","ウ 水 4F","ウ 水 5F","ウ 水 6F","ウ 木 1F","ウ 木 4F","ウ 木 5F","ウ 木 6F","調教師判定",
"ウ 水1F","ウ 木1F","ウ 1F判定","ウ 前日 5F","水曜日A3","木曜日A3","A3LAP判定","水曜日B3","木曜日B3","B3LAP判定",
"前日坂路時計","前日坂路TIME１判定","水曜坂路爆速","木曜坂路爆速","坂路爆速判定","水曜地雷ラップ","木曜地雷ラップ","地雷ラップ判定",
"コース判定","A3高勝率Lap","本命候補判定","相手候補判定","ZI","脚質","枠","レースID","血統登録番号"
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    df = pd.read_csv(args.raw, encoding="utf-8-sig", header=None, dtype=object, low_memory=False)
    if df.shape[1] < len(HEADERS):
        raise ValueError(f"メイン判定の出力列が不足しています: {df.shape[1]} < {len(HEADERS)}")
    expected=['王冠', '件数', '厩舎', '独立', 'コース', 'なごり', 'シミュ', '研究', '警戒', '斤量', '頭数', '年齢', '取込単勝', '前走間隔日', '前走日', '前走A3', 'クラスコード', '取込D勝率', '取込D複勝率', '取込D勝順', '取込D複順', '取込D位置', '取込D上がり', '取込D余力', '取込D差pt', '取込D先行圧', '取込D履歴日', '取込D状態', '取込Mコース', '取込照合', '当週加速A3']
    shadow = None
    if df.shape[1] == 147:
        names = ['開催基準土曜', '土日坂4F', '金～月坂4F', '金～月W5F', '前週坂4F', '当週坂4F', '前週W終1F', '当週W終1F', '連続坂57未満', '連続W12未満', '正式厩舎冠', '正式コース冠', '正式調教師', '参考コース', '画像該当', '正式王冠', '判定差分', '旧王冠', '旧調教師', '旧コース', '旧厩舎冠', '旧コース冠', '中間坂LAP1', '中間坂終2区間']
        if list(df.iloc[0,123:]) != names:
            raise ValueError("比較列の順序不一致")
        shadow=df.iloc[1:,123:].copy()
        shadow.columns=names
        if shadow.fillna("").astype(str).apply(lambda s:s.str.startswith("#")).any().any():
            raise ValueError("比較列にExcelエラーがあります")
        df=df.iloc[:,:123].copy()
    if df.shape[1] == 123:
        if list(df.iloc[0,92:]) != expected:
            raise ValueError("連携列の順序または見出しが不正")
        ext=df.iloc[1:,92:].copy()
        ext.columns=expected
        checks=ext[expected[:9]].copy()
        ext=ext[expected[9:]]
    elif df.shape[1]==89:
        ext=None
    else:
        raise ValueError("判定表のバージョンを確認してください")
    df = df.iloc[:, :len(HEADERS)].copy()
    # Excel側の1行目は判定表の見出しなので捨て、Nexus正本ヘッダーへ置換。
    df = df.iloc[1:].copy()
    df.columns = HEADERS
    if ext is not None:
        df=pd.concat([df,ext],axis=1)

    date = pd.to_numeric(df["年月日"], errors="coerce")
    race = pd.to_numeric(df["R"], errors="coerce")
    horse = pd.to_numeric(df["馬番"], errors="coerce")
    valid = date.between(20000101, 20991231, inclusive="both") & race.between(1, 12, inclusive="both") & horse.between(1, 28, inclusive="both")
    df = df[valid].copy()
    if df.empty or df.duplicated(["年月日","場所","R","馬番"]).any():
        raise ValueError("判定が空または出走馬の重複があります")
    if ext is not None and (df["取込D状態"].isna() | df["取込D状態"].str.startswith("#")).any():
        raise ValueError("Nexus連携の照合または計算に失敗。出馬表とD取込の順序を確認してください")
    for k in ["年月日","R","馬番"]:
        df[k]=pd.to_numeric(df[k],errors="raise").astype(int)
    df = df.sort_values(["年月日", "場所", "R", "馬番"], kind="stable")

    if shadow is not None:
        sh=shadow.loc[df.index].copy()
        dates=pd.to_datetime(df["年月日"].astype(str),format="%Y%m%d")
        target=(dates-pd.to_timedelta((dates.dt.weekday-5)%7,unit="D")).dt.strftime("%Y%m%d")
        if not sh["開催基準土曜"].eq(target).all():
            raise ValueError("比較列の開催基準日不一致")
        df=pd.concat([df,sh],axis=1)
    if ext is not None:
        import sys
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
        from modules.crown_rules import classify
        # Match on intermediate values, before live odds or manual changes.
        compare=df.loc[:,~df.columns.duplicated()].copy()
        mismatches=[]
        for index,row in compare.iterrows():
            result=classify(row)
            excel=checks.loc[index]
            fields=[k for k in ["厩舎","独立","コース","なごり","シミュ","研究","警戒"]
                    if str(excel.fillna("").get(k,"")).replace(" ＋ "," ")!=result[k].replace(" ＋ "," ")]
            if str(excel["件数"]) not in (str(result["crown_count"]),str(float(result["crown_count"]))):
                fields.append("件数")
            if fields:
                mismatches.append([row[k] for k in ["年月日","場所","R","馬番","馬名"]]+["・".join(fields)])
        print("Excel / Nexus crown check",len(df),"rows, differences",len(mismatches))
        if mismatches:
            report=args.raw.with_name("nexus_crown_differences_"+pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")+".csv")
            pd.DataFrame(mismatches,columns=["年月日","場所","R","馬番","馬名","差異"]).to_csv(report,index=False,encoding="utf-8-sig")
            print("警告 判定差分を確認してください",report)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False, encoding="utf-8-sig")
    print(f"training_current updated: {len(df):,} rows / latest={int(pd.to_numeric(df['年月日'], errors='coerce').max())}")


if __name__ == "__main__":
    main()
