"""用證交所 / 櫃買中心官方 OpenAPI 補上 Yahoo 尚未更新的台股最新一日 K 棒。"""
from __future__ import annotations

import logging
import re
from datetime import date

import pandas as pd

from .universe import _get_json

log = logging.getLogger(__name__)


def parse_date(s) -> date | None:
    s = str(s or "").strip()
    digits = re.sub(r"\D", "", s)
    try:
        if len(digits) == 8:  # 20261116
            return date(int(digits[:4]), int(digits[4:6]), int(digits[6:]))
        if len(digits) == 7:  # 民國 1151116
            return date(int(digits[:3]) + 1911, int(digits[3:5]), int(digits[5:]))
        if "/" in s:  # 115/11/16
            y, m, d = (int(x) for x in s.split("/"))
            return date(y + 1911 if y < 1000 else y, m, d)
    except ValueError:
        return None
    return None


def _num(x):
    try:
        v = float(str(x).replace(",", "").strip())
        return v
    except (TypeError, ValueError):
        return None


def _key(row: dict, *cands: str):
    low = {k.lower(): k for k in row}
    for c in cands:
        for lk, k in low.items():
            if lk == c.lower():
                return k
    for c in cands:
        for lk, k in low.items():
            if c.lower() in lk:
                return k
    return None


def _market_date() -> date | None:
    """證交所每日市場成交資訊的最後一筆日期(STOCK_DAY_ALL 沒附日期時用)。"""
    try:
        rows = _get_json("https://openapi.twse.com.tw/v1/exchangeReport/FMTQIK")
        k = _key(rows[-1], "Date")
        return parse_date(rows[-1][k]) if k else None
    except Exception as e:  # noqa: BLE001
        log.warning("FMTQIK failed: %s", e)
        return None


def _rows_to_bars(rows, suffix: str, fallback_date: date | None,
                  names: dict | None = None, values: dict | None = None) -> dict[str, tuple[date, dict]]:
    out = {}
    if not rows:
        return out
    r0 = rows[0]
    kc = _key(r0, "Code", "SecuritiesCompanyCode")
    ko, kh, kl = _key(r0, "OpeningPrice", "Open"), _key(r0, "HighestPrice", "High"), _key(r0, "LowestPrice", "Low")
    kcl = _key(r0, "ClosingPrice", "Close")
    kv = _key(r0, "TradeVolume", "TradingShares")
    kd = _key(r0, "Date")
    kn = _key(r0, "Name")
    ka = _key(r0, "TradeValue", "Amount")
    if not all([kc, ko, kh, kl, kcl, kv]):
        log.warning("unexpected fields: %s", list(r0))
        return out
    for r in rows:
        d = parse_date(r.get(kd)) if kd else fallback_date
        if d is None:
            continue
        o, h, l, c, v = (_num(r.get(k)) for k in (ko, kh, kl, kcl, kv))
        if None in (o, h, l, c, v) or c <= 0:
            continue  # 當日無成交
        sym = f"{str(r[kc]).strip()}{suffix}"
        out[sym] = (d, {"Open": o, "High": h, "Low": l, "Close": c, "Volume": v})
        if names is not None and kn:
            names[sym] = str(r.get(kn) or "").strip()
        if values is not None:
            amt = _num(r.get(ka)) if ka else None
            values[sym] = amt if amt else (c or 0) * (v or 0)
    return out


def latest_official_bars() -> tuple[dict[str, tuple[date, dict]], str, dict[str, str], dict[str, float]]:
    """回傳 (K 棒, 說明, 名稱, 成交值)。成交值供上櫃觀察池逾時時補排名，不寫進 K 棒。"""
    bars, notes, names, values = {}, [], {}, {}
    try:
        rows = _get_json("https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL")
        need_date = rows and not _key(rows[0], "Date")
        b = _rows_to_bars(rows, ".TW", _market_date() if need_date else None, names, values)
        bars.update(b)
        notes.append(f"TWSE {len(b)} 檔")
    except Exception as e:  # noqa: BLE001
        notes.append(f"TWSE 失敗: {e}")
    try:
        rows = _get_json("https://www.tpex.org.tw/openapi/v1/tpex_mainboard_quotes")
        b = _rows_to_bars(rows, ".TWO", None, names, values)
        bars.update(b)
        notes.append(f"TPEx {len(b)} 檔")
    except Exception as e:  # noqa: BLE001
        notes.append(f"TPEx 失敗: {e}")
    return bars, ";".join(notes), names, values


def patch(daily: dict[str, pd.DataFrame], bars) -> list[str]:
    """若官方資料日期比 Yahoo 最後一根新，就補上(或覆蓋同日不完整的 K 棒)。回傳被補的代號。"""
    patched = []
    for sym, df in daily.items():
        if sym not in bars:
            continue
        d, ohlcv = bars[sym]
        ts = pd.Timestamp(d)
        last = df.index[-1].normalize()
        if ts > last:
            daily[sym] = pd.concat([df, pd.DataFrame([ohlcv], index=pd.DatetimeIndex([ts], name="Date"))])
            patched.append(sym)
        elif ts == last:
            df.loc[df.index[-1], ["Open", "High", "Low", "Close", "Volume"]] = [ohlcv[k] for k in
                                                                              ("Open", "High", "Low", "Close", "Volume")]
    return patched
