"""用合成數據測試程式邏輯能正確執行(只測程式，不產生任何市場數據)。"""
import logging
import sys
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from scan import indicators, screens


def make(n=400, drift=0.001, seed=0, vol=True):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2024-06-01", periods=n)
    c = 100 * np.exp(np.cumsum(drift + rng.normal(0, 0.015, n)))
    h = c * (1 + rng.uniform(0, 0.01, n))
    l = c * (1 - rng.uniform(0, 0.01, n))
    o = (h + l) / 2
    v = rng.integers(1e5, 5e5, n).astype(float) if vol else np.zeros(n)
    return pd.DataFrame({"Open": o, "High": h, "Low": l, "Close": c, "Volume": v}, index=idx)


def test_indicators_ranges():
    e = indicators.add_all(make())
    assert e["RSI14"].dropna().between(0, 100).all()
    assert e["K9"].dropna().between(0, 100).all()
    assert e["D9"].dropna().between(0, 100).all()
    w = indicators.to_weekly(make())
    assert (w.index.dayofweek == 4).all()


def test_rsi_known():
    # 單調上漲 → RSI 100
    s = pd.Series(np.arange(1, 50, dtype=float))
    assert indicators.rsi(s).iloc[-1] == 100


def test_analyse_runs_all_regimes():
    for drift, vol in ((0.002, True), (-0.002, True), (0.0, False)):
        r = screens.analyse(indicators.add_all(make(drift=drift, vol=vol)))
        assert r["direction"] in ("多", "空", "無")
        assert "score" in r


def test_short_history():
    r = screens.analyse(indicators.add_all(make(n=100)))
    assert r["trend_long"]["mode"].startswith("簡化版")


def test_twse_parse_and_patch():
    from datetime import date
    from scan import twse
    assert twse.parse_date("1151116") == date(2026, 11, 16)
    assert twse.parse_date("115/11/16") == date(2026, 11, 16)
    assert twse.parse_date("20261116") == date(2026, 11, 16)
    df = make(n=100)
    nxt = df.index[-1] + pd.Timedelta(days=3)
    d = {"2330.TW": df}
    patched = twse.patch(d, {"2330.TW": (nxt.date(), {"Open": 1, "High": 2, "Low": 0.5, "Close": 1.5, "Volume": 9})})
    assert patched == ["2330.TW"] and d["2330.TW"]["Close"].iloc[-1] == 1.5 and len(d["2330.TW"]) == 101


def test_rs_lead_and_rails():
    df = indicators.add_all(make(drift=0.002))
    bench = make(drift=0.0, seed=1)["Close"]
    lead = screens.rs_lead(df, bench)
    assert lead is not None and lead.dtype == bool and len(lead) == len(df)
    # RS 領先當根，股價不可同時創 20 日新高
    hh = df["High"].shift(1).rolling(20).max()
    assert not (lead & (df["High"] >= hh)).any()
    assert screens.rs_lead(df, None) is None
    rails = screens.extreme_rails(df)
    assert rails["lower"] < rails["m23"] < rails["upper"]
    r = screens.analyse(df, bench)
    assert "rs_lead_recent" in r and "extreme_rails" in r and "breakout_failed" in r


def test_breakout_failed():
    df = indicators.add_all(make(n=300))
    lvl = float(df["Close"].iloc[-3])
    assert screens.breakout_failed(df, {"found": True, "bars_ago": 2, "level": df["Close"].iloc[-1:].max() + 1}, "long")
    assert not screens.breakout_failed(df, {"found": True, "bars_ago": 0, "level": lvl}, "long")
    assert not screens.breakout_failed(df, {"found": False}, "long")


def test_chips_parse_and_features(monkeypatch, tmp_path):
    import json
    from datetime import date
    from pathlib import Path
    from scan import chips
    fx = Path(__file__).parent / "fixtures"
    m = {"T86": "twse_t86", "MI_MARGN": "twse_marg", "dailyTrade": "tpex_inst", "balance": "tpex_marg"}
    monkeypatch.setattr(chips, "_get", lambda url, **k: json.load(open(fx / (next(v for kk, v in m.items() if kk in url) + ".json"))))
    monkeypatch.setattr(chips, "TWSE_SLEEP", 0)
    monkeypatch.setattr(chips, "TPEX_SLEEP", 0)
    df = chips.fetch_day(date(2026, 11, 16))
    assert list(df.columns) == chips.COLS
    r = df.set_index("symbol").loc["2891.TW"]
    assert r.total == 5781191 and r.foreign == 6100235 and r.trust == -4075000 and r.margin_bal == 2018
    r = df.set_index("symbol").loc["3324.TWO"]
    assert r.total == 734142 and r.margin_chg == -366
    # features:連續天數與融資 5 日變化
    rows = []
    for i, d in enumerate(pd.bdate_range("2026-10-01", periods=8)):
        rows.append({"date": d.strftime("%Y-%m-%d"), "symbol": "X.TW", "foreign": -1, "trust": 1000 if i >= 5 else -5,
                     "dealer": 0, "total": 1, "margin_bal": 100 + i * 10, "margin_chg": 10, "short_bal": 5, "short_chg": 0})
    h = pd.DataFrame(rows)
    f = chips.features(h, "X.TW", 1000.0)
    assert f["trust_streak"] == 3 and f["foreign_streak"] == -8
    assert f["margin_5d_chg_pct"] == round((170 / 120 - 1) * 100, 2)
    p = tmp_path / "c.csv"
    chips.save(h, p)
    assert len(chips.load(p)) == 8
    assert chips.features(h, "X.TW", 1000.0, asof="2026-10-05")["trust_streak"] == -3


def _freeze_chips_now(monkeypatch, chips, y=2026, m=12, d=1, hh=22, mm=0):
    real = datetime

    class Frozen(real):
        @classmethod
        def now(cls, tz=None):
            return real(y, m, d, hh, mm, tzinfo=tz)

    monkeypatch.setattr(chips, "datetime", Frozen)


def _use_tmp_chips(monkeypatch, chips, tmp_path):
    monkeypatch.setattr(chips, "CHIPS_CSV", tmp_path / "tw_chips.csv")
    monkeypatch.setattr(chips, "TWSE_SLEEP", 0)
    monkeypatch.setattr(chips, "TPEX_SLEEP", 0)
    _freeze_chips_now(monkeypatch, chips)


def test_get_json_retries_then_succeeds(monkeypatch):
    from scan import universe
    calls = {"n": 0, "timeout": None}

    class Fake:
        def raise_for_status(self):
            return None

        def json(self):
            return [{"ok": True}]

    def fake_get(*_a, **k):
        calls["n"] += 1
        calls["timeout"] = k.get("timeout")
        if calls["n"] < 3:
            raise universe.requests.exceptions.ReadTimeout("Read timed out")
        return Fake()

    monkeypatch.setattr(universe.requests, "get", fake_get)
    monkeypatch.setattr(universe.time, "sleep", lambda *_a, **_k: None)
    assert universe._get_json("http://example.invalid") == [{"ok": True}]
    assert calls["n"] == 3
    assert calls["timeout"] == 60


def test_get_json_gives_up(monkeypatch):
    from scan import universe
    sleeps = []

    def fake_get(*_a, **_k):
        raise universe.requests.exceptions.ReadTimeout("Read timed out")

    monkeypatch.setattr(universe.requests, "get", fake_get)
    monkeypatch.setattr(universe.time, "sleep", lambda s: sleeps.append(s))
    with pytest.raises(universe.requests.exceptions.ReadTimeout):
        universe._get_json("http://example.invalid", retries=2, backoff=2.0)
    assert sleeps == [2.0]


def test_chips_get_retries_then_succeeds(monkeypatch):
    from scan import chips
    calls = {"n": 0, "timeout": None}

    class Fake:
        headers = {"content-type": "application/json"}

        def json(self):
            return {"stat": "OK"}

    def fake_get(*_a, **k):
        calls["n"] += 1
        calls["timeout"] = k.get("timeout")
        if calls["n"] < 4:
            raise chips.requests.exceptions.ReadTimeout("Read timed out")
        return Fake()

    monkeypatch.setattr(chips.requests, "get", fake_get)
    monkeypatch.setattr(chips.time, "sleep", lambda *_a, **_k: None)
    assert chips._get("https://example.invalid/T86")["stat"] == "OK"
    assert calls["n"] == 4
    assert calls["timeout"] == 90


def test_chips_get_stops_after_last_attempt(monkeypatch):
    from scan import chips
    sleeps = []

    def fake_get(*_a, **_k):
        raise chips.requests.exceptions.ReadTimeout("Read timed out")

    monkeypatch.setattr(chips.requests, "get", fake_get)
    monkeypatch.setattr(chips.time, "sleep", lambda *_a, **_k: sleeps.append(_a[0] if _a else None))
    with pytest.raises(RuntimeError, match="example.invalid"):
        chips._get("https://example.invalid/T86", retries=3, sleep=2.0)
    assert sleeps == [12.0, 18.0]


def test_fetch_day_keeps_other_sources_when_twse_inst_fails(monkeypatch):
    import json
    from scan import chips
    fx = Path(__file__).parent / "fixtures"
    mapping = {"T86": "twse_t86", "MI_MARGN": "twse_marg", "dailyTrade": "tpex_inst", "balance": "tpex_marg"}

    def fake_get(url, **_k):
        name = next(v for key, v in mapping.items() if key in url)
        return json.loads((fx / f"{name}.json").read_text())

    def twse_inst(_d):
        raise RuntimeError("Read timed out")

    monkeypatch.setattr(chips, "_get", fake_get)
    monkeypatch.setattr(chips, "twse_inst", twse_inst)
    monkeypatch.setattr(chips, "TWSE_SLEEP", 0)
    monkeypatch.setattr(chips, "TPEX_SLEEP", 0)
    out, errors = chips.fetch_day_detail(date(2026, 11, 16))
    assert errors == ["twse_inst"]
    assert out is not None
    symbols = set(out.symbol)
    assert "3324.TWO" in symbols
    assert "2891.TW" in symbols
    row = out.set_index("symbol").loc["2891.TW"]
    assert row.margin_bal == 2018
    assert pd.isna(row.total)
    assert chips.fetch_day(date(2026, 11, 16)) is not None


def test_fetch_day_detail_empty_is_holiday(monkeypatch):
    from scan import chips
    monkeypatch.setattr(chips, "TWSE_SLEEP", 0)
    monkeypatch.setattr(chips, "TPEX_SLEEP", 0)
    empty = pd.DataFrame()
    for name in ("twse_inst", "twse_margin", "tpex_inst", "tpex_margin"):
        monkeypatch.setattr(chips, name, lambda _d: empty)
    df, errors = chips.fetch_day_detail(date(2026, 12, 1))
    assert df is None and errors == []


def test_incomplete_dates_only_when_both_markets_are_tracked():
    from scan import chips
    partial = pd.DataFrame([
        {"date": "2026-11-27", "symbol": "2330.TW", "total": 1},
        {"date": "2026-11-27", "symbol": "3324.TWO", "total": 1},
        {"date": "2026-11-30", "symbol": "2330.TW", "total": None},
        {"date": "2026-11-30", "symbol": "3324.TWO", "total": 4},
    ])
    assert chips.incomplete_dates(partial) == {"2026-11-30"}
    listed_only = pd.DataFrame([{"date": "2026-11-30", "symbol": "2330.TW", "total": 1}])
    assert chips.incomplete_dates(listed_only) == set()
    assert chips.incomplete_dates(pd.DataFrame()) == set()


def _inst(sym, total):
    return {"symbol": sym, "foreign": total, "trust": 0, "dealer": 0, "total": total}


def _marg(sym, bal=10):
    return {"symbol": sym, "margin_bal": bal, "margin_chg": 1, "short_bal": 0, "short_chg": 0}


def test_update_saves_partial_and_retries_without_retry_file(monkeypatch, tmp_path):
    from scan import chips
    _use_tmp_chips(monkeypatch, chips, tmp_path)
    state = {"fail": True}
    seen = []

    def twse_inst(d):
        seen.append(d)
        if state["fail"] and d == date(2026, 11, 30):
            raise RuntimeError("Read timed out")
        return pd.DataFrame([_inst("2330.TW", 12)])

    def twse_margin(_d):
        return pd.DataFrame([_marg("2330.TW", 5)])

    def tpex_inst(_d):
        return pd.DataFrame([_inst("3324.TWO", 4)])

    def tpex_margin(_d):
        return pd.DataFrame([_marg("3324.TWO", 8)])

    for name, fn in (("twse_inst", twse_inst), ("twse_margin", twse_margin),
                     ("tpex_inst", tpex_inst), ("tpex_margin", tpex_margin)):
        monkeypatch.setattr(chips, name, fn)
    keep = {"2330.TW", "3324.TWO"}
    n, failed = chips.update([date(2026, 11, 30)], keep)
    assert n == 1 and failed == [date(2026, 11, 30)]
    hist = chips.load()
    day = hist[hist.date == "2026-11-30"].set_index("symbol")
    assert pd.isna(day.loc["2330.TW", "total"])
    assert day.loc["3324.TWO", "total"] == 4
    assert day.loc["2330.TW", "margin_bal"] == 5
    retry = tmp_path / "retry_dates.txt"
    assert retry.read_text().strip() == "2026-11-30"

    retry.unlink()
    state["fail"] = False
    seen.clear()
    n, failed = chips.update([date(2026, 12, 1)], keep)
    assert failed == []
    assert date(2026, 11, 30) in seen  # 半套日期即使 retry 檔被刪也會重抓
    hist = chips.load()
    nov = hist[hist.date == "2026-11-30"]
    assert len(nov[nov.symbol == "2330.TW"]) == 1
    assert nov.set_index("symbol").loc["2330.TW", "total"] == 12
    assert "2026-12-01" in set(hist.date)
    assert not retry.exists()


def test_update_later_success_does_not_drop_failed_day(monkeypatch, tmp_path, caplog):
    from scan import chips
    _use_tmp_chips(monkeypatch, chips, tmp_path)
    caplog.set_level(logging.INFO, logger="scan.chips")
    bad = {date(2026, 11, 30)}

    def twse_inst(d):
        if d in bad:
            raise RuntimeError("Read timed out")
        return pd.DataFrame([_inst("2330.TW", 3)])

    def twse_margin(d):
        if d in bad:
            raise RuntimeError("Read timed out")
        return pd.DataFrame([_marg("2330.TW")])

    def tpex_inst(d):
        if d in bad:
            raise RuntimeError("Read timed out")
        return pd.DataFrame([_inst("3324.TWO", 4)])

    def tpex_margin(d):
        if d in bad:
            raise RuntimeError("Read timed out")
        return pd.DataFrame([_marg("3324.TWO")])

    for name, fn in (("twse_inst", twse_inst), ("twse_margin", twse_margin),
                     ("tpex_inst", tpex_inst), ("tpex_margin", tpex_margin)):
        monkeypatch.setattr(chips, name, fn)
    keep = {"2330.TW", "3324.TWO"}
    n, failed = chips.update([date(2026, 11, 30), date(2026, 12, 1)], keep)
    assert n == 1 and failed == [date(2026, 11, 30)]
    assert set(chips.load().date) == {"2026-12-01"}
    assert "2026-11-30" in (tmp_path / "retry_dates.txt").read_text()
    assert "chips 2026-11-30: 非交易日" not in caplog.text

    bad.clear()
    seen = []
    real_inst = twse_inst

    def tracing(d):
        seen.append(d)
        return real_inst(d)

    monkeypatch.setattr(chips, "twse_inst", tracing)
    n, failed = chips.update([date(2026, 12, 1)], keep)
    assert failed == [] and n == 1
    assert seen == [date(2026, 11, 30)]
    assert set(chips.load().date) == {"2026-11-30", "2026-12-01"}
    assert not (tmp_path / "retry_dates.txt").exists()


def test_update_holiday_and_unpublished_margin_are_not_failures(monkeypatch, tmp_path, caplog):
    from scan import chips
    _use_tmp_chips(monkeypatch, chips, tmp_path)
    caplog.set_level(logging.INFO, logger="scan.chips")
    empty = pd.DataFrame()
    for name in ("twse_inst", "twse_margin", "tpex_inst", "tpex_margin"):
        monkeypatch.setattr(chips, name, lambda _d: empty)
    n, failed = chips.update([date(2026, 12, 1)], {"2330.TW"})
    assert (n, failed) == (0, [])
    assert not chips.CHIPS_CSV.exists()
    assert "非交易日" in caplog.text

    def twse_inst(_d):
        return pd.DataFrame([_inst("2330.TW", 3)])

    def tpex_inst(_d):
        return pd.DataFrame([_inst("3324.TWO", 4)])

    monkeypatch.setattr(chips, "twse_inst", twse_inst)
    monkeypatch.setattr(chips, "tpex_inst", tpex_inst)
    n, failed = chips.update([date(2026, 12, 1)], {"2330.TW", "3324.TWO"})
    assert (n, failed) == (0, [])
    assert not chips.CHIPS_CSV.exists()
    assert "融資融券尚未公布" in caplog.text


def test_chips_main_exit_code_follows_fetch_failures(monkeypatch):
    from scan import chips
    monkeypatch.setattr(chips, "pool_symbols", lambda: {"2330.TW"})
    monkeypatch.setattr(chips, "load", lambda path=None: pd.DataFrame({"date": ["2026-11-27"]}))
    monkeypatch.setattr(chips, "update", lambda days, keep, max_minutes=300: (0, [date(2026, 11, 30)]))
    monkeypatch.setattr(sys, "argv", ["scan.chips", "--update"])
    with pytest.raises(SystemExit) as exc:
        chips.main()
    assert exc.value.code == 1

    monkeypatch.setattr(chips, "update", lambda days, keep, max_minutes=300: (1, []))
    chips.main()


def test_stale_warning_flags_skipped_universe_and_chips_lag():
    from scan import run
    stale = run.build_stale_warning(
        sources={
            "tw_otc": "略過(TPEx 取得失敗: Read timed out.)",
            "tw_listed": "TWSE OpenAPI STOCK_DAY_ALL",
            "us": "Wikipedia S&P 500 成分股",
        },
        last_dates={"台股": "2026-12-01", "美股": "2026-11-30"},
        exp={"台股": "2026-12-01", "美股": "2026-11-30"},
        chip_date="2026-11-27",
        exp_chips="2026-11-30",
    )
    assert "台股" not in stale and "美股" not in stale
    assert "上櫃觀察池" in stale["tw_otc"] and "略過" in stale["tw_otc"]
    assert stale["chips"] == "籌碼最後日期 2026-11-27 早於預期 2026-11-30（已落後應公布資料）"
    ok = run.build_stale_warning(
        sources={"tw_otc": "TPEx OpenAPI mainboard_quotes", "tw_listed": "TWSE OpenAPI STOCK_DAY_ALL", "us": "Wikipedia"},
        last_dates={"台股": "2026-12-01", "美股": "2026-11-30"},
        exp={"台股": "2026-12-01", "美股": "2026-11-30"},
        chip_date="2026-11-30",
        exp_chips="2026-11-30",
    )
    assert ok == {}
    assert run.build_stale_warning({}, {}, {}, None, "2026-11-30")["chips"] == "無籌碼資料"
    fb = run.build_stale_warning(
        {"tw_listed": "備用清單(TWSE 取得失敗: timeout)", "tw_otc": "TPEx OpenAPI mainboard_quotes", "us": "Wikipedia"},
        {"台股": "2026-12-01", "美股": "2026-11-30"},
        {"台股": "2026-12-01", "美股": "2026-11-30"},
        "2026-11-30",
        "2026-11-30",
    )
    assert "上市觀察池" in fb["tw_listed"] and "tw_otc" not in fb


def test_expected_chips_date_follows_publish_time():
    from scan import run
    tpe = ZoneInfo("Asia/Taipei")
    # 14:30 掃描只預期前一交易日；21:00 後才預期當天。週一中午退回週五。
    assert run.expected_session_date(datetime(2026, 12, 1, 14, 30, tzinfo=tpe), (21, 0)) == "2026-11-30"
    assert run.expected_session_date(datetime(2026, 12, 1, 21, 0, tzinfo=tpe), (21, 0)) == "2026-12-01"
    assert run.expected_session_date(datetime(2026, 12, 1, 14, 30, tzinfo=tpe), (13, 45)) == "2026-12-01"
    assert run.expected_session_date(datetime(2026, 11, 30, 14, 30, tzinfo=tpe), (21, 0)) == "2026-11-27"
    assert run.expected_session_date(datetime(2026, 11, 28, 22, 0, tzinfo=tpe), (21, 0)) == "2026-11-27"


def test_recover_skipped_otc_ranks_by_trade_value(monkeypatch):
    from scan import run, twse
    calls = []

    def fake_download(tickers, **_k):
        calls.append(list(tickers))
        idx = pd.bdate_range("2024-01-02", periods=90)
        frames = {s: pd.DataFrame({"Open": 1.0, "High": 1.0, "Low": 1.0, "Close": 1.0, "Volume": 1.0}, index=idx)
                  for s in tickers}
        return frames, []

    monkeypatch.setattr(run.fetch, "download", fake_download)
    rows = [
        {"Code": "3105", "Name": "穩懋", "OpeningPrice": "10", "HighestPrice": "11", "LowestPrice": "9",
         "ClosingPrice": "10", "TradeVolume": "1", "TradeValue": "9000", "Date": "20261201"},
        {"Code": "3205", "Name": "乙", "OpeningPrice": "10", "HighestPrice": "11", "LowestPrice": "9",
         "ClosingPrice": "10", "TradeVolume": "1", "TradeValue": "100", "Date": "20261201"},
        {"Code": "0050", "Name": "元大", "OpeningPrice": "10", "HighestPrice": "11", "LowestPrice": "9",
         "ClosingPrice": "10", "TradeVolume": "1", "TradeValue": "999999", "Date": "20261201"},
    ]
    names, values = {}, {}
    bars = twse._rows_to_bars(rows, ".TWO", None, names, values)
    assert names["3105.TWO"] == "穩懋" and values["3105.TWO"] == 9000
    assert "0050.TWO" in bars
    sources = {"tw_otc": "略過(TPEx 取得失敗: Read timed out.)"}
    daily, failed = {}, []
    uni = pd.DataFrame([{"symbol": "2330.TW", "name": "台積電", "group": "台股"}])
    meta = uni.set_index("symbol").to_dict("index")
    out = run.recover_skipped_otc(sources, daily, failed, uni, meta, bars, names, values)
    assert calls == [["3105.TWO", "3205.TWO"]]
    assert "0050.TWO" not in daily and "3105.TWO" in daily
    assert meta["3105.TWO"]["name"] == "穩懋" and meta["3105.TWO"]["group"] == "台股"
    assert list(out.symbol) == ["2330.TW", "3105.TWO", "3205.TWO"]
    assert sources["tw_otc"].startswith("略過") and "補 2 檔" in sources["tw_otc"]
    stale = run.build_stale_warning(sources, {"台股": "2026-12-01"}, {"台股": "2026-12-01"}, "2026-11-30", "2026-11-30")
    assert "略過" in stale["tw_otc"] and "補 2 檔" in stale["tw_otc"]

    calls.clear()
    official, values = {}, {}
    for i in range(61):
        sym = f"{1000 + i}.TWO"
        official[sym] = (date(2026, 12, 1), {"Open": 1, "High": 1, "Low": 1, "Close": 1, "Volume": 1})
        values[sym] = i + 1
    sources = {"tw_otc": "略過(TPEx 取得失敗)"}
    run.recover_skipped_otc(sources, {}, [], uni, {}, official, {}, values)
    assert len(calls[0]) == 60
    assert "1000.TWO" not in calls[0] and "1060.TWO" in calls[0]


def test_recover_skipped_otc_noop_when_listed(monkeypatch):
    from scan import run
    calls = []
    monkeypatch.setattr(run.fetch, "download", lambda *a, **k: calls.append(a) or ({}, []))
    sources = {"tw_otc": "TPEx OpenAPI mainboard_quotes"}
    uni = pd.DataFrame([{"symbol": "2330.TW", "name": "台積電", "group": "台股"}])
    official = {"3105.TWO": (date(2026, 12, 1), {"Open": 1, "High": 1, "Low": 1, "Close": 10, "Volume": 100})}
    out = run.recover_skipped_otc(sources, {}, [], uni, {}, official, {"3105.TWO": "穩懋"}, {"3105.TWO": 9000})
    assert calls == [] and out is uni and "補" not in sources["tw_otc"]
    skipped = {"tw_otc": "略過(TPEx 取得失敗)"}
    run.recover_skipped_otc(skipped, {}, [], uni, {}, {"2330.TW": official["3105.TWO"]}, {}, {})
    assert calls == [] and skipped["tw_otc"] == "略過(TPEx 取得失敗)"


def test_chips_workflow_catchup_and_visible_failure():
    text = (Path(__file__).resolve().parents[1] / ".github" / "workflows" / "chips.yml").read_text()
    assert 'cron: "20 15 * * 1-5"' in text
    assert "continue-on-error: true" in text
    assert "steps.fetch.outcome == 'failure'" in text
    assert "git add data/chips" in text
