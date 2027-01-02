"""Nexus 2027 • same tests as the Excel crown columns. All times in seconds."""
import math
import pandas as pd

TRAINERS=['加藤士津', '友道康夫', '吉岡辰弥', '四位洋文', '寺島良', '岡田稲男', '斎藤誠', '杉山晴紀', '松永幹夫', '森秀行', '牧浦充徳', '田島俊明', '稲垣幸雄', '竹内正洋', '辻野泰之', '鹿戸雄一', '上原佑紀']
ALIASES={'斉藤誠': '斎藤誠', '加藤志津': '加藤士津', '加藤士津八': '加藤士津', '加藤志津八': '加藤士津', '久保田貴士': '久保田貴'}

def normalize_trainer(name):
    t=str(name).replace("　","").replace(" ","")
    return ALIASES.get(t,t)

def num(value, default=0):
    try:
        value=float(value)
        return value if math.isfinite(value) else default
    except (TypeError,ValueError):
        return default

def fastest(*values):
    return min((t for t in values if t>0),default=0)

def classify(row, gap=None, use_link=True):
    trainer=normalize_trainer(row.get("調教師"))
    venue=str(row.get("場所","")).strip()
    surface=str(row.get("芝・ダ","")).strip()[:1]
    area=str(row.get("所属","")).strip()[:1]
    dist=num(row.get("距離"))
    days=num(row.get("前走間隔日",row.get("nagori_days")))
    prior=str(row.get("前走A3",row.get("prev_race_a3"))).lower() in ("true","1","1.0","〇","○")
    rank=num(row.get("D勝順",row.get("取込D勝順") if use_link else None))
    if gap is None:
        gap=num(row.get("取込D差pt"),-1) if use_link else -1
    odds=num(row.get("単勝オッズ")) or num(row.get("取込単勝"))
    bad=str(row.get("M×コース",row.get("取込Mコース",""))).strip().endswith("×")
    absent=str(row.get(" 坂 前日 TIME1",row.get("坂 前日 TIME1",""))).strip()=="なし"
    AE=num(row.get("坂1w前 土 TIME1",row.get("坂1w前 土 TIME1")))
    AF=num(row.get("坂1w前 土 LAP1",row.get("坂1w前 土 LAP1")))
    AG=num(row.get("坂1w前 土 LAP2",row.get("坂1w前 土 LAP2")))
    AH=num(row.get("坂1w前 日 TIME1",row.get("坂1w前 日 TIME1")))
    AI=num(row.get("坂1w前 日 LAP1",row.get("坂1w前 日 LAP1")))
    AJ=num(row.get("坂1w前 日 LAP2",row.get("坂1w前 日 LAP2")))
    AK=num(row.get(" 坂 水 TIME1",row.get("坂 水 TIME1")))
    AL=num(row.get(" 坂 水 LAP1",row.get("坂 水 LAP1")))
    AM=num(row.get(" 坂 水 LAP2",row.get("坂 水 LAP2")))
    AP=num(row.get(" 坂 木 TIME1",row.get("坂 木 TIME1")))
    AQ=num(row.get(" 坂 木 LAP1",row.get("坂 木 LAP1")))
    AR=num(row.get(" 坂 木 LAP2",row.get("坂 木 LAP2")))
    AU=num(row.get(" 坂 前日 TIME1",row.get("坂 前日 TIME1")))
    AY=num(row.get("ウ1w前 土 5F",row.get("ウ1w前 土 5F")))
    BA=num(row.get("ウ1w前 日 5F",row.get("ウ1w前 日 5F")))
    BB=num(row.get("ウ 水 1F",row.get("ウ 水 1F")))
    BC=num(row.get("ウ 水 4F",row.get("ウ 水 4F")))
    BD=num(row.get("ウ 水 5F",row.get("ウ 水 5F")))
    BF=num(row.get("ウ 木 1F",row.get("ウ 木 1F")))
    BG=num(row.get("ウ 木 4F",row.get("ウ 木 4F")))
    BH=num(row.get("ウ 木 5F",row.get("ウ 木 5F")))
    BN=num(row.get("ウ 前日 5F",row.get("ウ 前日 5F")))
    h=fastest(AK,AP)
    p=fastest(AE,AH)
    q=fastest(AF,AI)
    last=fastest(AF,AG,AI,AJ)
    w=fastest(BD,BH)
    v=fastest(BC,BG)
    u=fastest(BB,BF)
    pw=fastest(AY,BA)
    if "正式王冠" in row:
        p=fastest(p,num(row.get("金～月坂4F")))
        q=fastest(q,num(row.get("中間坂LAP1")))
        last=fastest(last,num(row.get("中間坂終2区間")))
        pw=fastest(pw,num(row.get("金～月W5F")))
    turf=surface=="芝"
    dirt=surface=="ダ"
    west=area=="栗"
    east=area=="美"
    tokyo=venue=="東京" or venue=="中山"
    kyoto=venue=="京都" or venue=="阪神"
    home=(east and tokyo) or (west and kyoto)
    away=(east and kyoto) or (west and tokyo)
    accel=(35<=AK<=130 and 8<=AL<AM<=25) or (35<=AP<=130 and 8<=AQ<AR<=25)
    strict=(35<=AK<=130 and 11<=AL<12 and AL<AM<=25) or (35<=AP<=130 and 11<=AQ<12 and AQ<AR<=25)
    b1=(35<=AK<=130 and 12<AM<13 and 13<=AL<=25) or (35<=AP<=130 and 12<AR<13 and 13<=AQ<=25)
    nag=prior and 61<=days<=90 and accel
    a1=(0<AL<13 and AM>=13) or (0<AQ<13 and AR>=13)
    a3=11<=AL<12 or 11<=AQ<12
    only=AU>0 and h>0 and w==0
    hits=[]
    result={}
    reasons=[]
    if trainer=="辻野泰之" and (turf and (12<=AL<AM<13 or 12<=AQ<AR<13)):
        label="辻野泰之 芝・厳密A2"
        reasons.append(label)
    if trainer=="鹿戸雄一" and (0<last<13 and 0<w<70):
        label="鹿戸雄一 前週坂終い2区間いずれか13未満＋W5F70未満"
        if 68<=w<69:
            label+="🔥"
        reasons.append(label)
    if trainer=="竹内正洋" and ((turf and 0<w<66) or (dirt and 0<w<68)):
        label="竹内正洋 芝W5F66未満・ダW5F68未満"
        if 52<=v<53:
            label+="🔥"
            if 0<dist<=1400:
                label+="💣"
        reasons.append(label)
    if trainer=="寺島良" and (dirt and 0<q<13.2 and 0<v<53):
        label="寺島良 ダ・前週坂終い13.2未満＋W4F53未満"
        if 67<=w<68:
            label+="🔥"
        reasons.append(label)
    if trainer=="牧浦充徳" and ((52<=AK<58 and 0<AL<13) or (52<=AP<58 and 0<AQ<13)):
        label="牧浦充徳 坂52以上58未満＋同日終い13未満"
        if (52<=AK<58 and 12.5<=AL<=12.7) or (52<=AP<58 and 12.5<=AQ<=12.7):
            label+="🔥"
            if 0<dist<=1400:
                label+="💣"
        reasons.append(label)
    if trainer=="加藤士津" and ((turf or (dirt and 0<AU<66)) and ((0<AK<56 and 0<AL<13.2) or (0<AP<56 and 0<AQ<13.2))):
        label="加藤士津 芝かダ前坂66未満・坂56未満＋同日終い13.2未満"
        if 0<AU<=66 and h>54:
            label+="🔥"
        reasons.append(label)
    if trainer=="杉山晴紀" and (0<AL<=12.2 or 0<AQ<=12.2):
        label="杉山晴紀 坂終い12.2以下"
        reasons.append(label)
    if trainer=="友道康夫" and (west and turf and a1):
        label="友道康夫 栗東・芝・坂終い13未満＋直前13以上"
        reasons.append(label)
    if trainer=="森秀行" and ((0<AK<54 and 0<AL<13 and AL<AM) or (0<AP<54 and 0<AQ<13 and AQ<AR)):
        label="森秀行 坂54未満＋同日終い13未満加速"
        reasons.append(label)
    if trainer=="吉岡辰弥" and (0<AU<=65 and (0<p<=52 or 0<pw<=72)):
        label="吉岡辰弥 前坂65以下＋前週坂52以下か前週W5F72以下"
        reasons.append(label)
    if trainer=="四位洋文" and (p>0 and 0<pw<74):
        label="四位洋文 前週坂＋前週W5F74未満"
        reasons.append(label)
    if trainer=="斎藤誠" and (dirt and AU>0 and 0<p<62 and 0<h<56):
        label="斎藤誠 ダ・前坂＋前週坂62未満＋坂56未満"
        reasons.append(label)
    if trainer=="斎藤誠" and (AU>0 and 0<w<=68):
        label="斎藤誠 前坂＋W5F68以下"
        if True:
            label+="🔥"
        reasons.append(label)
    if trainer=="稲垣幸雄" and (BN>0):
        label="稲垣幸雄 前日ウッド5F以上"
        reasons.append(label)
    if trainer=="岡田稲男" and (only):
        label="岡田稲男 前坂＋当週坂のみ"
        reasons.append(label)
    if trainer=="松永幹夫" and (0<AU<=66 and 0<h<=55):
        label="松永幹夫 前坂66以下＋坂55以下"
        if True:
            label+="🔥"
        reasons.append(label)
    if trainer=="田島俊明" and (only):
        label="田島俊明 前坂＋当週坂のみ"
        if True:
            label+="🔥"
        reasons.append(label)
    if trainer=="上原佑紀" and 11 <= num(row.get("前週W終1F")) < 12 and 11 <= num(row.get("当週W終1F")) < 12:
        reasons.append("上原佑紀 2週連続W11秒台")
    result["厩舎"]=" ＋ ".join(reasons)
    tc=bool(reasons)
    if reasons: hits.append(result["厩舎"])
    reasons=[]
    if (trainer=="藤原英昭" or trainer=="佐藤悠太" or (trainer=="斉藤崇史" and turf)) and (11<=AL<=12 or 11<=AQ<=12):
        label="独立A3"
        reasons.append(label)
    result["独立"]=" ＋ ".join(reasons)
    if reasons: hits.append(result["独立"])
    reasons=[]
    if venue=="中山" and turf and dist==1200 and west and 0<p<60 and (a1 or a3):
        label="中山芝1200 栗東坂路"
        reasons.append(label)
    if venue=="中山" and turf and dist==1200 and east and 0<pw<70 and u>0:
        label="中山芝1200 美浦W"
        reasons.append(label)
    if venue=="東京" and dirt and dist==1400 and west and 0<w<70 and 0<v<54 and 0<u<=12.4:
        label="東京ダ1400 栗東W"
        if True:
            label+="🔥"
        reasons.append(label)
    result["コース"]=" ＋ ".join(reasons)
    if reasons: hits.append(result["コース"])
    reasons=[]
    if nag and strict:
        label="連続A3"
        if True:
            label+="🔥"
        reasons.append(label)
    if nag and west and not strict:
        label="栗東なごり加速"
        reasons.append(label)
    result["なごり"]=" ＋ ".join(reasons)
    if reasons: hits.append(result["なごり"])
    reasons=[]
    if rank==1 and strict:
        label="D1位×加速A3"
        if True:
            label+="🔥"
        reasons.append(label)
    if tc and home and AU>0 and rank==1:
        label="厩舎×地元×前坂×D1位"
        reasons.append(label)
    if tc and home and AU>0 and 2<=rank<=3:
        label="厩舎×地元×前坂×D2～3位"
        reasons.append(label)
    if tc and 1<=rank<=3 and 1<=odds<3:
        label="厩舎×D上位3×3倍未満"
        reasons.append(label)
    result["シミュ"]=" ＋ ".join(reasons)
    hits.extend(reasons)
    reasons=[]
    if trainer=="久保田貴" and (only and AU<=66):
        label="📝久保田貴 前坂66以下＋坂のみ"
        reasons.append(label)
    if trainer=="畑端省吾" and (AU>66):
        label="📝畑端省吾 前坂66超"
        reasons.append(label)
    if trainer=="武市康男" and (AU>66):
        label="📝武市康男 前坂66超"
        reasons.append(label)
    if trainer=="上原佑紀" and (AU>0):
        label="📝上原佑紀 前坂"
        reasons.append(label)
    if trainer=="大竹正博" and (AU>66 and h==0 and w>0):
        label="📝大竹正博 前坂66超＋ウッドのみ"
        reasons.append(label)
    result["研究"]=" ＋ ".join(reasons)
    reasons=[]
    if rank==1 and bad:
        label="☠️D1・Mコース×"
        reasons.append(label)
    if rank==1 and b1:
        label="☠️D1・B1"
        reasons.append(label)
    if rank==1 and 0<=gap<2:
        label="☠️D勝差2pt未満"
        reasons.append(label)
    if tc and 1<=rank<=3 and away:
        label="☠️厩舎D上位・遠征"
        reasons.append(label)
    if tc and 1<=rank<=3 and home and absent:
        label="☠️厩舎D上位・地元前坂なし"
        reasons.append(label)
    result["警戒"]=" ＋ ".join(reasons)
    # Training index v1.1: only pre-existing hits qualify for promotion
    if 91 <= num(row.get("調教判定指数")) <= 100:
        if hits and not any("🔥" in h for h in hits):
            hits[0]+=" 🔥調教S昇格"
        if surface=="芝" and (venue,dist) in {("小倉",1800),("京都",1400)}:
            label=f"{venue}芝{int(dist)}・調教S"
            hits.append(label)
            result["コース"]=" ＋ ".join(filter(None,[result.get("コース"),label]))
    # Kyoto turf 1400 independent hill double acceleration
    if venue=="京都" and surface=="芝" and dist==1400:
        mid4,mid2,mid1,now2,now1=(num(row.get("指数用"+c)) for c in
            ("中坂Time1","中坂Lap2","中坂Lap1","当坂Lap2","当坂Lap1"))
        if 0<mid4<57 and 0<mid1<mid2 and 0<now1<now2:
            label="京都芝1400・中間坂57未満加速＋当週坂加速🔥"
            hits.append(label)
            result["コース"]=" ＋ ".join(filter(None,[result.get("コース"),label]))
    result.update(crown_reasons=" / ".join(hits),crown_count=len(hits),crown_flag=bool(hits),
                  crown_mark=("👑"+("×"+str(len(hits)) if len(hits)>1 else "")+
                              ("🔥" if any("🔥" in h for h in hits) else "")+
                              ("💣" if any("💣" in h for h in hits) else "")) if hits else "",
                  strict_a3=strict,partner_b1=b1,hill_last=fastest(*[v for v in (AL,AQ) if 8<=v<=25]))
    return result

def add_crown_flags(df,use_link=True):
    """One race. Probabilities are fractions. Compare the top two before display rounding."""
    out=df.copy()
    gap=None
    if "D勝率" in out:
        top=pd.to_numeric(out.D勝率,errors="coerce").dropna().nlargest(2).tolist()
        gap=round(100*(top[0]-top[1]),9) if len(top)==2 else -1
    records=[classify(row,gap,use_link) for row in out.to_dict("records")]
    for k in records[0] if records else []:
        out["冠"+k if k in ("厩舎","独立","コース","なごり","シミュ") else k]=[r[k] for r in records]
    return out
