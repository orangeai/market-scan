"""台股籌碼：三大法人買賣超、融資融券餘額(證交所 / 櫃買中心，每日全市場一次抓)。

資料公布時間：法人約 15:00–16:30、融資融券約 21:00 後，因此由獨立排程
(台北 21:40，23:20 補跑)更新 data/chips/tw_chips.csv；14:30 的掃描使用到「前一交易日」為止的籌碼。

單一來源逾時不會把整天丟掉。失敗的日期記在 data/chips/retry_dates.txt，下次先補洞，
避免較新的日期先寫入後把洞跳過；有抓取失敗時以非 0 結束。

用法：
  python -m scan.chips --update                # 補到今天(從檔案最後日期往後)；來源失敗時以非 0 結束
  python -m scan.chips --backfill-days 500     # 往回補抓(只抓檔案裡沒有的日期)
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from .universe import HEADERS

log = logging.getLogger(__name__)
TPE = ZoneInfo("Asia/Taipei")
ROOT = Path(__file__).resolve().parents[1]
CHIPS_CSV = ROOT / "data" / "chips" / "tw_chips.csv"
COLS = ["date", "symbol", "foreign", "trust", "dealer", "total", "margin_bal", "margin_chg", "short_bal", "short_chg"]
TWSE_SLEEP = 4.0   # 證交所請求間隔(秒),太快會被暫時封鎖
TPEX_SLEEP = 1.5


def _n(x) -> float | None:
    try:
        return float(str(x).replace(",", "").strip())
    except (TypeError, ValueError):
        return None


def _get(url: str, retries: int = 4, sleep: float = 2.0, timeout: int = 90):
    last = None
    for i in range(retries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=timeout)
            if r.headers.get("content-type", "").startswith("text/html"):
                raise RuntimeError("HTML 回應(可能被限流)")
            return r.json()
        except Exception as e:  # noqa: BLE001
            last = e
            log.warning("GET %s failed (%d/%d): %s", url, i + 1, retries, e)
            if i < retries - 1:
                time.sleep(sleep * (i + 2) * 3)
    raise RuntimeError(f"{url}: {last}")


def _retry_path() -> Path:
    return CHIPS_CSV.parent / "retry_dates.txt"


def load_retry() -> set[str]:
    path = _retry_path()
    if not path.exists():
        return set()
    out = set()
    for ln in path.read_text().splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            date.fromisoformat(ln)
        except ValueError:
            continue
        out.add(ln)
    return out


def save_retry(dates: set[str]) -> None:
    path = _retry_path()
    if not dates:
        if path.exists():
            path.unlink()
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(sorted(dates)) + "\n")


def _dates_in(hist: pd.DataFrame) -> set[str]:
    if hist.empty:
        return set()
    return set(hist.date.astype(str).str[:10])


def incomplete_dates(hist: pd.DataFrame) -> set[str]:
    """已寫入、但上市或上櫃三大法人整側是空的日期。只在檔案裡兩種市場都有出現時才判斷。"""
    if hist.empty or "symbol" not in hist.columns or "total" not in hist.columns:
        return set()
    syms = hist.symbol.astype(str)
    tracked = [suf for suf in (".TW", ".TWO") if syms.str.endswith(suf).any()]
    if len(tracked) < 2:
        return set()
    bad: set[str] = set()
    for ds, g in hist.groupby(hist.date.astype(str).str[:10]):
        gs = g.symbol.astype(str)
        for suf in tracked:
            sub = g[gs.str.endswith(suf)]
            if sub.empty or sub["total"].isna().all():
                bad.add(str(ds)[:10])
                break
    return bad


def _idx(fields: list[str], *keys: str) -> int | None:
    """依欄位名稱找索引(全部關鍵字都要出現)。"""
    for i, f in enumerate(fields):
        if all(k in f for k in keys):
            return i
    return None


def twse_inst(d: date) -> pd.DataFrame:
    j = _get(f"https://www.twse.com.tw/rwd/zh/fund/T86?date={d:%Y%m%d}&selectType=ALLBUT0999&response=json")
    if j.get("stat") != "OK" or not j.get("data"):
        return pd.DataFrame()
    f = j["fields"]
    i_code = 0
    i_fx = _idx(f, "外陸資買賣超", "不含")
    i_fd = _idx(f, "外資自營商買賣超")
    i_tr = _idx(f, "投信買賣超")
    i_dl = next(i for i, x in enumerate(f) if x.startswith("自營商買賣超"))
    i_tot = _idx(f, "三大法人買賣超")
    rows = []
    for r in j["data"]:
        fx = (_n(r[i_fx]) or 0) + ((_n(r[i_fd]) or 0) if i_fd is not None else 0)
        rows.append({"symbol": f"{r[i_code].strip()}.TW", "foreign": fx, "trust": _n(r[i_tr]),
                     "dealer": _n(r[i_dl]), "total": _n(r[i_tot])})
    return pd.DataFrame(rows)


def twse_margin(d: date) -> pd.DataFrame:
    j = _get(f"https://www.twse.com.tw/rwd/zh/marginTrading/MI_MARGN?date={d:%Y%m%d}&selectType=ALL&response=json")
    if j.get("stat") != "OK":
        return pd.DataFrame()
    t = next((t for t in j.get("tables", []) if t.get("fields") and t["fields"][0] == "代號"), None)
    if not t or not t.get("data"):
        return pd.DataFrame()
    # 欄位：代號 名稱 | 融資 買進 賣出 現金償還 前日餘額 今日餘額 限額 | 融券 買進 賣出 現券償還 前日餘額 今日餘額 限額 | 資券互抵
    rows = []
    for r in t["data"]:
        mp, mb, sp, sb = _n(r[5]), _n(r[6]), _n(r[11]), _n(r[12])
        rows.append({"symbol": f"{r[0].strip()}.TW", "margin_bal": mb, "margin_chg": (mb - mp) if None not in (mb, mp) else None,
                     "short_bal": sb, "short_chg": (sb - sp) if None not in (sb, sp) else None})
    return pd.DataFrame(rows)


def tpex_inst(d: date) -> pd.DataFrame:
    j = _get(f"https://www.tpex.org.tw/www/zh-tw/insti/dailyTrade?type=Daily&sect=EW&date={d:%Y/%m/%d}&response=json")
    t = (j.get("tables") or [{}])[0]
    if j.get("stat") != "ok" or not t.get("data"):
        return pd.DataFrame()
    # 代號 名稱 | 外資(不含自營) 買 賣 超 | 外資自營 買 賣 超 | 外資合計 買 賣 超 | 投信 買 賣 超 |
    # 自營(自行) 買 賣 超 | 自營(避險) 買 賣 超 | 自營合計 買 賣 超 | 三大法人合計
    rows = [{"symbol": f"{r[0].strip()}.TWO", "foreign": _n(r[10]), "trust": _n(r[13]), "dealer": _n(r[22]),
             "total": _n(r[23])} for r in t["data"] if len(r) >= 24]
    return pd.DataFrame(rows)


def tpex_margin(d: date) -> pd.DataFrame:
    j = _get(f"https://www.tpex.org.tw/www/zh-tw/margin/balance?date={d:%Y/%m/%d}&response=json")
    t = (j.get("tables") or [{}])[0]
    if j.get("stat") != "ok" or not t.get("data"):
        return pd.DataFrame()
    # 代號 名稱 前資餘額 資買 資賣 現償 資餘額 資屬證金 資使用率 資限額 前券餘額 券賣 券買 券償 券餘額 ...
    rows = []
    for r in t["data"]:
        mp, mb, sp, sb = _n(r[2]), _n(r[6]), _n(r[10]), _n(r[14])
        rows.append({"symbol": f"{r[0].strip()}.TWO", "margin_bal": mb, "margin_chg": (mb - mp) if None not in (mb, mp) else None,
                     "short_bal": sb, "short_chg": (sb - sp) if None not in (sb, sp) else None})
    return pd.DataFrame(rows)


def fetch_day_detail(d: date, keep: set[str] | None = None) -> tuple[pd.DataFrame | None, list[str]]:
    """抓一天全市場籌碼。

    回傳 (表, 失敗的來源名稱)。兩邊三大法人都正常回空、且沒有例外時，表為 None（非交易日或尚未公布）。
    單一來源例外不會讓其他來源跟著被跳過。
    """
    errors: list[str] = []

    def one(fn):
        try:
            return fn(d)
        except Exception as e:  # noqa: BLE001
            log.warning("%s %s failed: %s", fn.__name__, d, e)
            errors.append(fn.__name__)
            return pd.DataFrame()

    ti = one(twse_inst); time.sleep(TWSE_SLEEP)
    tm = one(twse_margin); time.sleep(TWSE_SLEEP)
    oi = one(tpex_inst); time.sleep(TPEX_SLEEP)
    om = one(tpex_margin); time.sleep(TPEX_SLEEP)
    if not errors and ti.empty and oi.empty:
        return None, []
    parts = []
    for inst, marg in ((ti, tm), (oi, om)):
        if inst.empty and marg.empty:
            continue
        if inst.empty:
            parts.append(marg)
        elif marg.empty:
            parts.append(inst)
        else:
            parts.append(inst.merge(marg, on="symbol", how="outer"))
    if not parts:
        return pd.DataFrame(columns=COLS), errors
    df = pd.concat(parts, ignore_index=True)
    if keep is not None:
        df = df[df.symbol.isin(keep)]
    df.insert(0, "date", d.isoformat())
    return df.reindex(columns=COLS), errors


def fetch_day(d: date, keep: set[str] | None = None) -> pd.DataFrame | None:
    """抓一天全市場籌碼;非交易日回傳 None。keep 指定只保留的代號。"""
    df, _errors = fetch_day_detail(d, keep)
    return df


def load(path: Path | None = None) -> pd.DataFrame:
    path = CHIPS_CSV if path is None else path
    if not path.exists():
        return pd.DataFrame(columns=COLS)
    return pd.read_csv(path, dtype={"symbol": str})


def save(df: pd.DataFrame, path: Path | None = None) -> None:
    path = CHIPS_CSV if path is None else path
    path.parent.mkdir(parents=True, exist_ok=True)
    df = df.drop_duplicates(["date", "symbol"], keep="last").sort_values(["date", "symbol"])
    df.to_csv(path, index=False, float_format="%.0f")


def pool_symbols() -> set[str]:
    """籌碼保留範圍：目前觀察池裡的台股 + 檔案裡已有的代號。"""
    syms: set[str] = set()
    sa = ROOT / "data" / "latest" / "screen_all.csv"
    if sa.exists():
        s = pd.read_csv(sa, usecols=["symbol"]).symbol
        syms |= {x for x in s if str(x).endswith((".TW", ".TWO"))}
    if not syms:
        from . import universe
        uni, _ = universe.build_universe()
        syms |= {x for x in uni.symbol if str(x).endswith((".TW", ".TWO"))}
    return syms


def update(days: list[date], keep: set[str], max_minutes: float = 300) -> tuple[int, list[date]]:
    """補抓缺少的日期。回傳 (新寫入的交易日數, 來源失敗的日期)。

    失敗日期會留在 retry_dates.txt。已寫入但缺一整側法人的日期也會重抓並覆蓋，
    所以較新的一天先成功不會把前一天的洞永久跳過。
    """
    hist = load()
    pending = load_retry() | incomplete_dates(hist)
    if pending:
        log.info("chips dates to retry: %s", ", ".join(sorted(pending)))
    wanted = set(days)
    for iso in list(pending):
        try:
            wanted.add(date.fromisoformat(iso))
        except ValueError:
            pending.discard(iso)
    new, t0, failed = [], time.time(), []
    for d in sorted(wanted):
        iso = d.isoformat()
        if d.weekday() >= 5:
            pending.discard(iso)
            continue
        if iso in _dates_in(hist) and iso not in pending:
            continue
        if (time.time() - t0) / 60 > max_minutes:
            log.warning("time budget reached at %s", d)
            break
        try:
            known = set(hist.symbol.unique()) if len(hist) else set()
            df, errors = fetch_day_detail(d, keep | known)
        except Exception as e:  # noqa: BLE001
            log.warning("chips %s failed: %s", d, e)
            failed.append(d)
            pending.add(iso)
            continue
        # 沒有例外、兩邊法人都是空的：休市，或當天資料還沒公布（例如中午去抓當天）。
        if df is None and not errors:
            log.info("chips %s: 非交易日", d)
            pending.discard(iso)
            continue
        # 法人已公布、融資融券尚未公布：先不要寫入，否則這天會被當成已完成、之後不再補資券。
        recent = d >= datetime.now(TPE).date() - timedelta(days=1)
        if df is not None and not df.empty and df.margin_bal.isna().all() and recent and not errors:
            log.info("chips %s: 融資融券尚未公布，稍後再補", d)
            pending.discard(iso)
            continue
        if errors:
            log.warning("chips %s failed: %s", d, ", ".join(errors))
            failed.append(d)
            pending.add(iso)
        else:
            pending.discard(iso)
        if df is None or df.empty:
            continue
        if len(hist):
            hist = hist[hist.date.astype(str).str[:10] != iso]
        log.info("chips %s: %d 檔", d, len(df))
        new.append(df)
        if len(new) % 20 == 0:  # 長時間補抓時定期存檔
            save(pd.concat([hist] + new, ignore_index=True))
            save_retry(pending)
    if new:
        save(pd.concat([hist] + new, ignore_index=True))
    save_retry(pending)
    return len(new), failed


def features(hist: pd.DataFrame, symbol: str, avg_vol_shares: float | None, asof: str | None = None) -> dict | None:
    """單一代號的籌碼摘要(張 = 1000 股)。asof:只用此日期(含)以前的資料。"""
    h = hist[hist.symbol == symbol]
    if asof:
        h = h[h.date <= asof]
    if h.empty:
        return None
    h = h.sort_values("date")
    last = h.iloc[-1]
    t5 = h.tail(5)

    def streak(col):
        s, sign = 0, 0
        for v in reversed(h[col].fillna(0).tolist()):
            cur = 1 if v > 0 else -1 if v < 0 else 0
            if cur == 0 or (sign and cur != sign):
                break
            sign = cur; s += 1
        return s * sign

    def pct_vol(x):
        return round(x / (avg_vol_shares * len(t5)) * 100, 2) if avg_vol_shares else None

    mb = h.margin_bal.dropna()
    m5 = round((mb.iloc[-1] / mb.iloc[-6] - 1) * 100, 2) if len(mb) >= 6 and mb.iloc[-6] else None
    return {
        "date": last.date,
        "foreign_lots": round((last.foreign or 0) / 1000), "trust_lots": round((last.trust or 0) / 1000),
        "dealer_lots": round((last.dealer or 0) / 1000),
        "foreign_streak": streak("foreign"), "trust_streak": streak("trust"),
        "foreign_5d_pct_vol": pct_vol(t5.foreign.fillna(0).sum()), "trust_5d_pct_vol": pct_vol(t5.trust.fillna(0).sum()),
        "inst_5d_pct_vol": pct_vol(t5.total.fillna(0).sum()),
        "margin_bal": None if pd.isna(last.margin_bal) else int(last.margin_bal),
        "margin_5d_chg_pct": m5,
        "short_margin_ratio_pct": round(last.short_bal / last.margin_bal * 100, 2)
        if last.margin_bal and not pd.isna(last.short_bal) else None,
    }


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--update", action="store_true", help="從檔案最後日期補到今天(最多 30 天)")
    ap.add_argument("--backfill-days", type=int, default=0, help="往回補抓的日曆天數")
    ap.add_argument("--max-minutes", type=float, default=300)
    a = ap.parse_args()
    today = datetime.now(TPE).date()
    keep = pool_symbols()
    hist = load()
    if a.backfill_days:
        days = [today - timedelta(days=i) for i in range(a.backfill_days, -1, -1)]
    else:
        start = (date.fromisoformat(hist.date.max()) + timedelta(days=1)) if len(hist) else today - timedelta(days=10)
        start = max(start, today - timedelta(days=30))
        days = [start + timedelta(days=i) for i in range((today - start).days + 1)]
    n, failed = update(days, keep, a.max_minutes)
    log.info("added %d trading days; pool %d symbols", n, len(keep))
    if failed:
        log.error("chips fetch failed for %s", ", ".join(d.isoformat() for d in failed))
        sys.exit(1)


if __name__ == "__main__":
    main()
