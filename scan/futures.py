"""期貨換月處理：用個別合約自建「依成交量換月 + 回溯調整」的連續月。

問題(2026-12 發現):Yahoo 的 ZC=F 等連續代號要等合約到期才換到下一個合約，
到期月內抓到的是幾乎沒成交的舊合約(玉米 12 月合約一天只剩 162 口),
換過去的那一天又直接跳到新合約價格(ZC 431.75 → 444、ZW 541 → 560.25),
造成假突破/假跌破、假量縮。

做法:
1. 下載該品種接下來幾個合約(例如 ZCZ26.CBT、ZCH27.CBT、ZCK27.CBT)的日K。
2. 主力合約 = 成交量最大的合約，只往後換、不往回換。
3. 主力第一次不是 Yahoo 連續代號所在的合約時，從那天起改用個別合約資料;
   之前的歷史仍用 Yahoo 連續代號。
4. 每個換月點用「換月前一天兩個合約收盤價差」把之前所有的 OHLC 加上去(回溯調整，Panama),
   消除換月跳空。成交量用當天主力合約的量。
Yahoo 沒有個別合約資料的品種(目前 BZ=F 布蘭特)維持原樣並在 meta 標示。
"""
from __future__ import annotations

import logging
from datetime import date, timedelta

import pandas as pd

log = logging.getLogger(__name__)

MONTH_CODES = "FGHJKMNQUVXZ"

# Yahoo 連續代號 → (合約代號前綴, 交易所後綴, 交易月份)
ROOTS: dict[str, tuple[str, str, str]] = {
    "NQ=F": ("NQ", "CME", "HMUZ"),
    "ES=F": ("ES", "CME", "HMUZ"),
    "YM=F": ("YM", "CBT", "HMUZ"),
    "GC=F": ("GC", "CMX", "GJMQVZ"),
    "SI=F": ("SI", "CMX", "HKNUZ"),
    "HG=F": ("HG", "CMX", "HKNUZ"),
    "PL=F": ("PL", "NYM", "FJNV"),
    "CL=F": ("CL", "NYM", MONTH_CODES),
    "NG=F": ("NG", "NYM", MONTH_CODES),
    "ZS=F": ("ZS", "CBT", "FHKNQUX"),
    "ZC=F": ("ZC", "CBT", "HKNUZ"),
    "ZW=F": ("ZW", "CBT", "HKNUZ"),
    "KC=F": ("KC", "NYB", "HKNUZ"),
    "SB=F": ("SB", "NYB", "HKNV"),
    "CC=F": ("CC", "NYB", "HKNUZ"),
}
# Yahoo 查無個別合約(已測 BZF27.NYM 無資料)
NO_CONTRACTS = {"BZ=F"}

OHLC = ["Open", "High", "Low", "Close"]
MAX_LOOKBACK = 30  # 交易日;每月都有合約的品種(原油、天然氣)換月較密，用 10


def contract_symbols(cont: str, today: date, n: int = 3) -> list[str]:
    """從本月起(含)依序列出 n 個合約代號，到期順序由近到遠。"""
    root, ex, cycle = ROOTS[cont]
    out, y, m = [], today.year, today.month
    while len(out) < n:
        code = MONTH_CODES[m - 1]
        if code in cycle:
            out.append(f"{root}{code}{y % 100:02d}.{ex}")
        m += 1
        if m > 12:
            m, y = 1, y + 1
    return out


def _same_contract(a: pd.Series, b: pd.Series) -> bool:
    return abs(float(a["Close"]) - float(b["Close"])) < 1e-9 and float(a["Volume"]) == float(b["Volume"])


def build_continuous(base: pd.DataFrame, contracts: dict[str, pd.DataFrame],
                     lookback: int = MAX_LOOKBACK) -> tuple[pd.DataFrame, dict]:
    """把 Yahoo 連續代號(base)與個別合約(依到期順序的 dict)接成依成交量換月、回溯調整的連續月。

    回傳 (新 DataFrame, info)。info["rolls"] 為換月紀錄；沒有換月時回傳 base 原樣。
    """
    names = [k for k, v in contracts.items() if v is not None and len(v)]
    info: dict = {"method": "volume_roll_back_adjusted", "contracts": names, "rolls": [], "active": None}
    if base is None or base.empty or not names:
        info["method"] = "yahoo_continuous"
        return base, info

    vol = pd.DataFrame({k: contracts[k]["Volume"] for k in names}).fillna(0)
    close = pd.DataFrame({k: contracts[k]["Close"] for k in names})
    dates = vol.index.intersection(base.index).sort_values()

    # T:連續代號第一次和清單中某個合約一致的日子(Yahoo 換到這個合約的那天)。
    # 清單只有尚未到期的合約，所以 T 之前連續代號都在已到期合約上，只能接在 T 附近。
    t_day, t_idx = None, None
    for d in dates:
        for i, k in enumerate(names):
            if d in contracts[k].index and _same_contract(contracts[k].loc[d], base.loc[d]):
                t_day, t_idx = d, i
                break
        if t_day is not None:
            break
    if t_day is None:
        info["method"] = "yahoo_continuous"
        info["note"] = "連續代號與個別合約對不上，維持 Yahoo 連續代號"
        return base, info

    # 在 T 之前 MAX_LOOKBACK 個交易日內，找該合約成交量第一次超過連續代號的日子(真正的換月日)。
    # 量至少要有連續代號近 20 日中位量的 20%,避免假日/半天的小量誤判。
    base_vol = base["Volume"].astype(float)
    base_med = base_vol.rolling(20, min_periods=5).median()
    k0 = names[t_idx]
    pos = dates.get_loc(t_day)
    start = t_day
    for d in dates[max(0, pos - lookback):pos]:
        v = float(vol.at[d, k0])
        med = base_med.get(d)
        if v > float(base_vol.get(d, 0)) and (pd.isna(med) or v >= 0.2 * float(med)):
            start = d
            break
    cur = t_idx

    # 之後每天:下一個合約(只看相鄰的下一個)成交量超過目前合約就換月，只往後換
    pick: dict = {}
    for d in vol.index[vol.index >= start]:
        nxt = cur + 1
        if pd.isna(close.at[d, names[cur]]):
            # 目前合約已到期沒有報價
            if nxt >= len(names) or pd.isna(close.at[d, names[nxt]]):
                continue
            cur = nxt
        elif nxt < len(names) and not pd.isna(close.at[d, names[nxt]]) and vol.at[d, names[nxt]] > vol.at[d, names[cur]]:
            cur = nxt
        pick[d] = cur
    if start == dates[0] and all(i == t_idx for i in pick.values()) and t_day == dates[0]:
        info["method"] = "yahoo_continuous"
        info["active"] = names[t_idx]
        return base, info

    # 組合：換月前用連續代號，之後用每天的主力合約
    rows, src = [], []
    for d, i in pick.items():
        r = contracts[names[i]].loc[d, OHLC + ["Volume"]].astype(float)
        r.name = d
        rows.append(r)
        src.append(names[i])
    tail = pd.DataFrame(rows)
    tail["_src"] = src
    head = base[base.index < start][OHLC + ["Volume"]].astype(float).copy()
    head["_src"] = "yahoo_continuous"
    out = pd.concat([head, tail]).sort_index()
    raw = out.copy()

    # 回溯調整：每個換月點，換月前一天「新合約收盤 − 舊來源收盤」加到之前所有的 OHLC
    for k in range(1, len(raw)):
        old_s, new_s = raw["_src"].iat[k - 1], raw["_src"].iat[k]
        if old_s == new_s:
            continue
        d, prev = raw.index[k], raw.index[k - 1]
        nc = contracts[new_s]
        if prev in nc.index and not pd.isna(nc.at[prev, "Close"]):
            spread = float(nc.at[prev, "Close"]) - float(raw["Close"].iat[k - 1])
        else:
            spread = 0.0
            log.warning("no overlap price for roll %s -> %s on %s", old_s, new_s, prev)
        out.loc[out.index < d, OHLC] = out.loc[out.index < d, OHLC] + spread
        info["rolls"].append({"date": str(pd.Timestamp(d).date()), "from": old_s, "to": new_s,
                              "spread": round(spread, 6)})
    out = out.drop(columns="_src")
    out.index.name = base.index.name or "Date"
    out["Volume"] = out["Volume"].astype(float)
    info["active"] = src[-1]
    info["roll_dates"] = [r["date"] for r in info["rolls"]]
    return out, info


def _session_date(idx: pd.DatetimeIndex) -> pd.Index:
    """60 分K 的交易日：芝加哥時間 17:00 開始算下一個交易日。"""
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    ct = idx.tz_convert("America/Chicago")
    return pd.Index([(t + timedelta(hours=7)).date() for t in ct])


def splice_intraday(contracts_60m: dict[str, pd.DataFrame], info: dict,
                    base_60m: pd.DataFrame | None = None) -> pd.DataFrame | None:
    """60 分K:用目前主力合約；最近一次換月若在資料範圍內，換月前改用舊來源並加上日K 換月價差。"""
    if info.get("method") != "volume_roll_back_adjusted":
        return base_60m
    act = contracts_60m.get(info["active"])
    if act is None or act.empty:
        return base_60m
    if not info["rolls"]:
        return act
    last = info["rolls"][-1]
    roll_day = date.fromisoformat(last["date"])
    sd = _session_date(pd.DatetimeIndex(act.index))
    if roll_day > min(sd):  # 最近一次換月在 60 分K 範圍內
        old = contracts_60m.get(last["from"]) if last["from"] != "yahoo_continuous" else base_60m
        if old is None or old.empty:
            return act
        osd = _session_date(pd.DatetimeIndex(old.index))
        before = old[[x < roll_day for x in osd]].copy()
        before[OHLC] = before[OHLC] + last["spread"]
        out = pd.concat([before, act[[x >= roll_day for x in sd]]]).sort_index()
        return out[~out.index.duplicated(keep="last")]
    return act


def apply_daily(daily: dict[str, pd.DataFrame], downloader, today: date,
                period: str = "2y") -> dict[str, dict]:
    """就地把 daily 裡的期貨連續代號換成自建連續月，回傳 {代號: info}。"""
    infos: dict[str, dict] = {}
    targets = [s for s in daily if s in ROOTS]
    for s in daily:
        if s in NO_CONTRACTS:
            infos[s] = {"method": "yahoo_continuous", "note": "Yahoo 無個別合約資料，換月跳空未處理"}
    if not targets:
        return infos
    want = {s: contract_symbols(s, today) for s in targets}
    syms = sorted({c for v in want.values() for c in v})
    got, failed = downloader(syms, period=period, interval="1d")
    for s in targets:
        cs = {c: got.get(c) for c in want[s]}
        try:
            lb = 10 if len(ROOTS[s][2]) == 12 else MAX_LOOKBACK
            new, info = build_continuous(daily[s], cs, lookback=lb)
        except Exception as e:  # noqa: BLE001
            log.warning("futures roll failed for %s: %s", s, e)
            infos[s] = {"method": "yahoo_continuous", "error": str(e)}
            continue
        info["failed_contracts"] = [c for c in want[s] if c in failed]
        daily[s] = new
        infos[s] = info
    return infos


def apply_intraday(intraday: dict[str, pd.DataFrame], infos: dict[str, dict], downloader) -> None:
    """就地處理 60 分K。"""
    need = {}
    for s in list(intraday) + [s for s in infos if s not in intraday]:
        info = infos.get(s)
        if not info or info.get("method") != "volume_roll_back_adjusted":
            continue
        cs = [info["active"]] + [r["from"] for r in info["rolls"][-1:] if r["from"] != "yahoo_continuous"]
        need[s] = cs
    if not need:
        return
    syms = sorted({c for v in need.values() for c in v})
    got, _ = downloader(syms, period="60d", interval="60m")
    for s, cs in need.items():
        try:
            out = splice_intraday({c: got.get(c) for c in cs}, infos[s], intraday.get(s))
        except Exception as e:  # noqa: BLE001
            log.warning("futures 60m splice failed for %s: %s", s, e)
            continue
        if out is not None and len(out):
            intraday[s] = out
