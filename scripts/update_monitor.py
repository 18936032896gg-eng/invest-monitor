"""
个人四维投资信号 & 组合风控雷达 — V2 策略引擎（每日自动更新 + 分级 Bark 推送）

V2 六大核心升级：
1. 真自动日更：yfinance .info 动态更新 PE/PB/股息率并按5年分位锚重算百分位 + 自建透明 A股/黄金恐贪公式 + 国内国债/期货现货容错拉取
2. 流动性总阀接入定投引擎：DXY 40% + US10Y 35% + VIX 25% + DXY 20日均线拐头开关 + 流动性/巴菲特刹车系数
3. 腾讯 3 级可执行减持阶梯（L1 仅减新归属 / L2 估值修复减超配 1/3 / L3 偏热压回目标上限）
4. 右侧企稳确认：顶底(75,20,15) 叠加 MA10/MA20，区分「左侧钝化防接飞刀」vs「右侧企稳买点」与「高位警戒」vs「右侧确认止盈」
5. 巴菲特指标动态计算相对 10 年+ 趋势线的标准差偏离 (σ)
6. 状态切换检测（反告警疲劳）：对比 prev_state，有状态切换才高优响铃 (timeSensitive)，无变化静默推送 (passive)

隐私边界：本脚本仅处理公开市场数据，绝不读取或上传任何本地个人持仓！
"""

import io
import json
import os
import re
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List

import numpy as np
import pandas as pd
import requests
import yfinance as yf

try:
    import akshare as ak
except ImportError:
    ak = None

ROOT = Path(__file__).resolve().parent.parent
SNAPSHOT_JS = ROOT / "data" / "snapshot.js"
BJT = timezone(timedelta(hours=8))
PAGE_URL = "https://18936032896gg-eng.github.io/invest-monitor/"


# ==========================================
# 一、核心数学指标引擎
# ==========================================

def tdx_sma(series: pd.Series, n: int, m: int = 1) -> pd.Series:
    """通达信同款 SMA(X, N, M)"""
    return series.ewm(alpha=m / float(n), adjust=False).mean()


def calc_dingdi_75_20_15(df: pd.DataFrame) -> pd.Series:
    """同事看板同款「顶底线(75, 20, 15)」：100 - (3*K - 2*D)，高=超卖底，低=超买顶"""
    low75 = df["Low"].rolling(75, min_periods=20).min()
    high75 = df["High"].rolling(75, min_periods=20).max()
    denom = (high75 - low75).replace(0, np.nan)
    rsv = (df["Close"] - low75) / denom * 100.0
    k = tdx_sma(rsv.ffill().fillna(50.0), 20, 1)
    d = tdx_sma(k, 15, 1)
    return (100.0 - (3.0 * k - 2.0 * d)).round(1)


def calc_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    up = delta.clip(lower=0.0)
    dn = (-delta).clip(lower=0.0)
    avg_up = tdx_sma(up, period, 1)
    avg_dn = tdx_sma(dn, period, 1).replace(0, 1e-6)
    return (avg_up / (avg_up + avg_dn) * 100.0).round(1)


def calc_synthetic_sentiment(df: pd.DataFrame) -> int:
    """
    自建透明恐贪情绪分（0-100，永不依赖易挂爬虫，用于 A股/黄金兜底）：
    40% RSI(14) + 35% 收盘距 MA120 偏离度归一化 + 25% 20日涨跌幅归一化
    """
    close = df["Close"]
    rsi14 = float(calc_rsi(close, 14).iloc[-1])
    ma120 = close.rolling(120, min_periods=30).mean().iloc[-1]
    dev_ma = ((close.iloc[-1] / ma120) - 1.0) * 100.0 if ma120 > 0 else 0.0
    s_dev = float(np.clip((dev_ma + 15.0) / 30.0 * 100.0, 0.0, 100.0))
    ret20 = ((close.iloc[-1] / close.iloc[-21]) - 1.0) * 100.0 if len(close) > 21 else 0.0
    s_mom = float(np.clip((ret20 + 12.0) / 24.0 * 100.0, 0.0, 100.0))
    return int(round(0.40 * rsi14 + 0.35 * s_dev + 0.25 * s_mom))


def eval_right_side_phase(df: pd.DataFrame, dd_series: pd.Series, rsi_series: pd.Series,
                          div_yield: Optional[float] = None, div_warn: Optional[float] = None) -> Dict[str, Any]:
    """
    V2 核心升级：顶底(75,20,15) + MA10/MA20 右侧企稳确认，防周期股接飞刀、防主升浪卖飞
    """
    close = df["Close"]
    c_now = float(close.iloc[-1])
    ma10 = float(close.rolling(10, min_periods=5).mean().iloc[-1])
    ma20 = float(close.rolling(20, min_periods=10).mean().iloc[-1])
    dd_now = float(dd_series.iloc[-1])
    dd_prev = float(dd_series.iloc[-2]) if len(dd_series) >= 2 else dd_now
    dd_max10 = float(dd_series.tail(10).max())
    dd_min10 = float(dd_series.tail(10).min())
    rsi_now = float(rsi_series.iloc[-1])

    div_too_low = (div_yield is not None and div_warn is not None and div_yield < div_warn)

    if (dd_min10 <= 10.0 or div_too_low) and c_now < ma20:
        phase, lvl, code = "🔥 右侧确认止盈(破MA20)", "danger", "SELL_CONFIRMED"
    elif dd_now <= 10.0 or (rsi_now >= 72.0 and dd_now <= 20.0) or div_too_low:
        phase, lvl, code = "⚠️ 高位警戒(紧盯MA20)", "warn", "SELL_WATCH"
    elif dd_max10 >= 92.0 and c_now >= ma10 and dd_now < dd_prev:
        phase, lvl, code = "✅ 右侧企稳买点(站MA10)", "good", "BUY_CONFIRMED"
    elif dd_now >= 95.0 and c_now < ma10:
        phase, lvl, code = "⏳ 左侧超卖钝化(等MA10防接飞刀)", "warn", "BUY_OVERSOLD_WAIT"
    elif dd_now >= 82.0:
        phase, lvl, code = "👀 偏低关注区", "neutral", "LOW_WATCH"
    else:
        phase, lvl, code = "中性震荡", "neutral", "NEUTRAL"

    return {
        "phase": phase,
        "phase_level": lvl,
        "phase_code": code,
        "ma10": round(ma10, 2),
        "ma20": round(ma20, 2),
        "above_ma10": c_now >= ma10,
        "above_ma20": c_now >= ma20,
    }


def interpolate_percentile(val: float, anchors: Dict[str, float]) -> int:
    """用已校准的近5年 [P10, P25, P50, P75, P90] 分位锚动态插值当前百分位"""
    pts = [
        (anchors["p10"] * 0.85, 0),
        (anchors["p10"], 10),
        (anchors["p25"], 25),
        (anchors["p50"], 50),
        (anchors["p75"], 75),
        (anchors["p90"], 90),
        (anchors["p90"] * 1.15, 100),
    ]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return int(round(float(np.interp(val, xs, ys))))


def val_status_label(pct: int) -> str:
    if pct < 20:
        return "极度低估"
    if pct < 40:
        return "偏低估"
    if pct <= 60:
        return "合理"
    if pct <= 80:
        return "偏高估"
    return "极度高估"


def map_sentiment_tier(score: int) -> Tuple[str, int, str, str]:
    if score <= 10:
        return "全力", 4, "极度恐惧", "good"
    if score <= 20:
        return "强力", 3, "极度恐惧", "good"
    if score < 30:
        return "进攻", 2, "恐惧", "good"
    if score < 60:
        return "普通", 1, "适中", "neutral"
    return "谨慎", 0, "贪婪", "warn"


def dingdi_label(val: float) -> str:
    if val >= 100:
        return "超卖买区"
    if val >= 80:
        return "偏低关注"
    if val >= 20:
        return "中性"
    if val > 0:
        return "偏高谨慎"
    return "超买卖区"


def calc_liquidity_score(dxy: float, dxy_ma20: float, us10y: float, vix: float) -> Dict[str, Any]:
    """
    全球流动性总阀评分（0=极度紧缩，100=极度宽松）
    核心权重：美元指数 DXY 40% + US10Y 35% + VIX 25%
    """
    def norm_inv(val: float, lo: float, hi: float) -> float:
        return float(np.clip((hi - val) / (hi - lo) * 100.0, 0.0, 100.0))

    s_dxy = norm_inv(dxy, 92.0, 108.0)
    s_tnx = norm_inv(us10y, 3.2, 5.2)
    s_vix = norm_inv(vix, 12.0, 38.0)
    score = round(0.40 * s_dxy + 0.35 * s_tnx + 0.25 * s_vix)

    dxy_above_ma20 = dxy >= dxy_ma20
    if dxy >= 104.0 and dxy_above_ma20:
        dxy_trend = "强美元抽水(站稳MA20，开启刹车)"
        brake_active = True
    elif not dxy_above_ma20 and dxy < 104.0:
        dxy_trend = "美元转弱(跌破MA20，顺风解锁)"
        brake_active = False
    elif not dxy_above_ma20:
        dxy_trend = "美元高位拐头(破MA20，观察确认)"
        brake_active = False
    else:
        dxy_trend = "美元震荡偏强(MA20上方)"
        brake_active = (score < 35)

    if score >= 68:
        regime, lvl = "宽松顺风（利好港股/资源/成长）", "good"
    elif score >= 40:
        regime, lvl = "中性偏紧（警惕美债与美元压制）", "warn"
    else:
        regime, lvl = "显著紧缩（逆风刹车、留足短债现金）", "danger"

    return {
        "score": score,
        "regime": regime,
        "regime_level": lvl,
        "dxy_ma20": round(dxy_ma20, 2),
        "dxy_above_ma20": dxy_above_ma20,
        "dxy_trend": dxy_trend,
        "brake_active": brake_active,
    }


# ==========================================
# 二、外部数据拉取（全部带容错兜底）
# ==========================================

def fetch_yf_hist(ticker: str, period: str = "1y") -> Optional[pd.DataFrame]:
    try:
        df = yf.download(ticker, period=period, interval="1d", progress=False, auto_adjust=False)
        if df is None or df.empty:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [c[0] for c in df.columns]
        return df.dropna(subset=["Close", "High", "Low"])
    except Exception as e:
        print(f"[WARN] yfinance 日线拉取 {ticker} 失败: {e}")
        return None


def fetch_yf_fundamentals(ticker: str) -> Dict[str, Optional[float]]:
    """安全拉取 yfinance 的实时 PE / PB / 股息率（带脏数据范围校验）"""
    out = {"pe": None, "pb": None, "div_yield": None}
    try:
        info = yf.Ticker(ticker).info or {}
        pe = info.get("trailingPE")
        pb = info.get("priceToBook")
        dy = info.get("dividendYield")
        if isinstance(pe, (int, float)) and 1.0 < pe < 150.0:
            out["pe"] = round(float(pe), 2)
        if isinstance(pb, (int, float)) and 0.1 < pb < 50.0:
            out["pb"] = round(float(pb), 2)
        if isinstance(dy, (int, float)) and dy > 0:
            # yfinance 新版有时直接返回百分数 (如 6.5)，旧版返回小数 (如 0.065)
            dy_pct = float(dy * 100.0) if dy < 0.25 else float(dy)
            if 0.1 <= dy_pct <= 18.0:
                out["div_yield"] = round(dy_pct, 2)
    except Exception as e:
        print(f"[WARN] yfinance 基本面 {ticker} 拉取失败: {e}")
    return out


def fetch_buffett_with_sigma() -> Optional[Dict[str, Any]]:
    """
    V2 升级：用 12 年历史序列计算巴菲特指标 + 相对长期趋势线的 σ 偏离度，避免时代漂移误判
    """
    try:
        wdf = None
        for sym in ("^FTW5000", "^W5000"):
            wdf = fetch_yf_hist(sym, "15y")
            if wdf is not None and len(wdf) > 200:
                break
        if wdf is None:
            return None

        r2 = requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv?id=GDP", timeout=12)
        if r2.status_code != 200 or "DATE" not in r2.text[:60].upper():
            return None
        gdf = pd.read_csv(io.StringIO(r2.text))
        gdf.columns = ["date", "gdp"]
        gdf["date"] = pd.to_datetime(gdf["date"], errors="coerce")
        gdf["gdp"] = pd.to_numeric(gdf["gdp"], errors="coerce")
        gdf = gdf.dropna().set_index("date").resample("ME").ffill()

        w_m = wdf["Close"].resample("ME").last().to_frame("w")
        if w_m.index.tz is not None:
            w_m.index = w_m.index.tz_localize(None)
        joined = w_m.join(gdf, how="inner").dropna()
        joined = joined.tail(132)  # 近 11 年
        if len(joined) < 36:
            return None

        # Wilshire 5000 点位 × 1.05 ≈ 美国股市总市值（十亿美元）
        ratio = joined["w"] * 1.05 / joined["gdp"] * 100.0
        t = np.arange(len(ratio), dtype=float)
        slope, intercept = np.polyfit(t, ratio.values, 1)
        trend = slope * t + intercept
        resid = ratio.values - trend
        std = float(np.std(resid)) if float(np.std(resid)) > 1.0 else 15.0

        cur = round(float(ratio.iloc[-1]), 1)
        cur_trend = round(float(trend[-1]), 1)
        sigma = round(float((cur - cur_trend) / std), 2)

        # 按年度采样更新折线图
        annual = ratio.resample("YE").last().tail(11)
        years = [str(d.year) for d in annual.index]
        vals = [round(float(v), 1) for v in annual.values]

        if sigma >= 1.5 or cur >= 185:
            status, lvl = f"高位警戒 (+{sigma}σ，限速定投)", "danger"
        elif sigma >= 0.5:
            status, lvl = f"偏贵区间 (+{sigma}σ，常规定投)", "warn"
        else:
            status, lvl = f"合理/低估 ({sigma:+.1f}σ，可加码)", "good"

        return {
            "current_pct": cur,
            "hist_trend_pct": cur_trend,
            "std_above_trend": sigma,
            "status": status,
            "level": lvl,
            "series_years": years,
            "series_values": vals,
        }
    except Exception as e:
        print(f"[WARN] 巴菲特指标 σ 序列计算失败（保留基线）: {e}")
        return None


def fetch_cnn_fng() -> Optional[int]:
    try:
        url = "https://production.dataviz.cnn.io/index/fearandgreed/graphdata"
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
        r = requests.get(url, headers=headers, timeout=10).json()
        score = r.get("fear_and_greed", {}).get("score")
        if score is not None:
            return int(round(float(score)))
    except Exception as e:
        print(f"[WARN] CNN 恐贪拉取失败: {e}")
    return None


def fetch_btc_fng() -> Optional[int]:
    try:
        r = requests.get("https://api.alternative.me/fng/?limit=1", timeout=10).json()
        return int(r["data"][0]["value"])
    except Exception as e:
        print(f"[WARN] BTC 恐贪拉取失败: {e}")
    return None


def fetch_cn10y_yield() -> Optional[float]:
    if ak is None:
        return None
    try:
        fn = getattr(ak, "bond_zh_us_yield_em", None) or getattr(ak, "bond_zh_us_rate", None)
        if fn is None:
            return None
        df = fn()
        if df is not None and not df.empty:
            for col in df.columns:
                if "中国国债收益率10年" in str(col):
                    val = pd.to_numeric(df[col], errors="coerce").dropna().iloc[-1]
                    return round(float(val), 2)
    except Exception as e:
        print(f"[WARN] AKShare 中国10年国债拉取失败: {e}")
    return None


def fetch_cn_future_latest(symbol: str) -> Optional[float]:
    """容错尝试拉取国内期货主力日线最新价（如 AL0 沪铝、CU0 沪铜）"""
    if ak is None:
        return None
    try:
        df = ak.futures_zh_daily_sina(symbol=symbol)
        if df is not None and not df.empty:
            col = "close" if "close" in df.columns else df.columns[-2]
            return round(float(pd.to_numeric(df[col], errors="coerce").dropna().iloc[-1]), 0)
    except Exception:
        return None
    return None


def load_existing_snapshot() -> Dict[str, Any]:
    text = SNAPSHOT_JS.read_text(encoding="utf-8")
    m = re.search(r"window\.MONITOR_DATA\s*=\s*(\{.*\})\s*;?\s*$", text, re.S)
    if not m:
        raise RuntimeError("无法解析现有 data/snapshot.js")
    return json.loads(m.group(1))


def save_snapshot(data: Dict[str, Any]) -> None:
    header = (
        "// 自动生成的公开市场监测快照（V2 引擎，不含任何个人持仓隐私数据）\n"
        f"// 自动更新于：{data['meta']['updated_at']}\n"
        "window.MONITOR_DATA = "
    )
    SNAPSHOT_JS.write_text(header + json.dumps(data, ensure_ascii=False, indent=2) + ";\n", encoding="utf-8")


# ==========================================
# 三、分级通知推送（状态切换才响铃，无变化静默！）
# ==========================================

def parse_bark_target(raw_item: str) -> Optional[Tuple[str, str]]:
    """
    兼容用户可能填进 Secret 的各种格式，统一解析为 (server_base, device_key)：
    - curl -X GET 'https://api.day.app/AbCdEf/这里改成你自己的推送内容'
    - https://api.day.app/AbCdEf/这里改成你自己的推送内容
    - https://api.day.app/AbCdEf
    - api.day.app/AbCdEf/...
    - AbCdEf (纯 Key)
    """
    u = raw_item.strip().strip('"').strip("'")
    if not u:
        return None
    u = re.sub(r"^BARK_URLS?\s*=\s*", "", u, flags=re.I).strip()
    # 优先从任意文本（包括整段 curl 命令）中提取 https://.../KEY
    m = re.search(r"(https?://[^/\s'\"]+)/([^/\s'\"?#]+)", u)
    if m:
        return m.group(1).rstrip("/"), m.group(2).strip()
    if "/" in u:
        parts = [p for p in re.split(r"[\s/]+", u) if p]
        for idx, p in enumerate(parts):
            if "." in p and idx + 1 < len(parts):
                return "https://" + p.strip("'\""), parts[idx + 1].strip("'\"")
        return "https://api.day.app", parts[0].strip("'\"")
    return "https://api.day.app", u


def send_bark_alert(data: Dict[str, Any], changes: List[str], alerts: List[str]) -> None:
    raw = os.environ.get("BARK_URLS", "").strip() or os.environ.get("BARK_URL", "").strip()
    if not raw:
        print("[INFO] 未设置 BARK_URLS / BARK_URL，跳过 iPhone Bark 推送。")
        return

    targets = []
    for x in re.split(r"[,;\n]+", raw):
        parsed = parse_bark_target(x)
        if parsed:
            targets.append(parsed)

    liq = data["liquidity"]
    bf = data["buffett_indicator"]
    tx = data["tencent"]
    has_change = len(changes) > 0
    is_manual = os.environ.get("GITHUB_EVENT_NAME", "") == "workflow_dispatch"

    if has_change:
        title = f"🆕 状态切换({len(changes)}) | 流动性{liq['score']} | DXY {liq['items'][0]['value']}"
        level = "timeSensitive"
    elif is_manual:
        title = f"🧭 投资早报(测试送达) | 流动性{liq['score']} | DXY {liq['items'][0]['value']}"
        level = "active"
    else:
        title = f"🧭 例行早报(无切换) | 流动性{liq['score']} | DXY {liq['items'][0]['value']}"
        level = "passive"

    idx_brief = " / ".join(
        f"{x['name'].split(' ')[0]}:{x['action']}{x['units']}份"
        for x in data["indices"][:5]
    )
    lines = []
    if has_change:
        lines.append("【🆕 今日新发生切换】")
        lines.extend(changes[:4])
        lines.append("— 今日快照 —")
    lines.extend([
        f"🌊 流动性 {liq['score']}/100 ({liq.get('dxy_trend', '')})",
        f"🇺🇸 巴菲特 {bf['current_pct']}% ({bf['std_above_trend']:+.1f}σ)",
        f"🎯 腾讯 HK${tx['price']} | PE {tx['pe']['current']} | 阶梯 {tx.get('ladder_level', 'L1')} | 顶底 {tx['dingdi']['current']}",
        f"🌍 定投: {idx_brief}",
    ])
    if not has_change and alerts:
        lines.append("📌 持续关注: " + "；".join(alerts[:2]))

    for i, (server, key) in enumerate(targets, 1):
        payload = {
            "device_key": key,
            "title": title,
            "body": "\n".join(lines),
            "url": PAGE_URL,
            "group": "投资信号雷达",
            "level": level,
        }
        try:
            resp = requests.post(f"{server}/push", json=payload, timeout=12)
            msg = ""
            try:
                msg = str(resp.json().get("message", ""))
            except Exception:
                msg = resp.text[:80]
            print(f"[INFO] Bark 推送设备 #{i} (level={level}) 状态: {resp.status_code} {msg}")
        except Exception as e:
            print(f"[WARN] Bark 推送设备 #{i} 失败: {e}")


def send_wecom_alert(data: Dict[str, Any], changes: List[str], alerts: List[str]) -> None:
    webhook = os.environ.get("WECOM_WEBHOOK", "").strip()
    if not webhook:
        return
    liq = data["liquidity"]
    tx = data["tencent"]
    change_md = "\n".join(f"> {c}" for c in changes) if changes else "> 今日无状态切换（静默持有）"
    md = (
        f"### 🧭 V2 每日投资早报 ({data['meta']['updated_at']})\n"
        f"**🆕 状态切换**：\n{change_md}\n\n"
        f"**🌊 流动性**：**{liq['score']}/100** ｜ DXY `{liq['items'][0]['value']}` ({liq.get('dxy_trend', '')}) ｜ US10Y `{liq['items'][1]['value']}%`\n"
        f"**🎯 腾讯**：`HK${tx['price']}` ｜ PE `{tx['pe']['current']}` ｜ 阶梯 `{tx.get('ladder_level', 'L1')}` ｜ 顶底 `{tx['dingdi']['current']}`"
    )
    try:
        requests.post(webhook, json={"msgtype": "markdown", "markdown": {"content": md}}, timeout=10)
    except Exception as e:
        print(f"[WARN] 企微推送失败: {e}")


# ==========================================
# 四、主流程（V2 完整联动引擎）
# ==========================================

def main() -> None:
    data = load_existing_snapshot()
    prev_state = data.get("prev_state", {})
    today_state: Dict[str, Any] = {}
    changes: List[str] = []
    alerts: List[str] = []

    now_bjt = datetime.now(BJT)
    data["meta"]["updated_at"] = now_bjt.strftime("%Y-%m-%d %H:%M (北京时间)")
    data["meta"]["mode"] = "V2 自动化联动引擎（流动性刹车 + 右侧确认 + 切换降噪）"

    # ---------- 1. 全球流动性总阀（高权重 DXY + MA20 拐头） ----------
    dxy_df = fetch_yf_hist("DX-Y.NYB", "6mo")
    tnx_df = fetch_yf_hist("^TNX", "6mo")
    vix_df = fetch_yf_hist("^VIX", "6mo")

    if dxy_df is not None and len(dxy_df) >= 20:
        dxy_val = round(float(dxy_df["Close"].iloc[-1]), 2)
        dxy_ma20 = float(dxy_df["Close"].rolling(20).mean().iloc[-1])
    else:
        dxy_val = data["liquidity"]["items"][0]["value"]
        dxy_ma20 = dxy_val

    tnx_val = round(float(tnx_df["Close"].iloc[-1]), 3) if tnx_df is not None else data["liquidity"]["items"][1]["value"]
    vix_val = round(float(vix_df["Close"].iloc[-1]), 2) if vix_df is not None else data["liquidity"]["items"][2]["value"]

    data["liquidity"]["items"][0]["value"] = dxy_val
    data["liquidity"]["items"][0]["status"] = f"{'MA20上方' if dxy_val >= dxy_ma20 else '破MA20转弱'} (MA20:{dxy_ma20:.1f})"
    data["liquidity"]["items"][0]["level"] = "danger" if dxy_val >= 104 else ("warn" if dxy_val >= 100 else "good")
    data["liquidity"]["items"][1]["value"] = tnx_val
    data["liquidity"]["items"][1]["level"] = "danger" if tnx_val >= 4.8 else ("warn" if tnx_val >= 4.3 else "good")
    data["liquidity"]["items"][2]["value"] = vix_val

    cn10y = fetch_cn10y_yield()
    if cn10y is not None:
        data["liquidity"]["items"][3]["value"] = cn10y
    cn10y_val = data["liquidity"]["items"][3]["value"]

    liq_res = calc_liquidity_score(dxy_val, dxy_ma20, tnx_val, vix_val)
    data["liquidity"].update(liq_res)
    today_state["dxy_above_ma20"] = liq_res["dxy_above_ma20"]
    today_state["liq_level"] = liq_res["regime_level"]

    if "dxy_above_ma20" in prev_state and prev_state["dxy_above_ma20"] != today_state["dxy_above_ma20"]:
        if not today_state["dxy_above_ma20"]:
            changes.append(f"🌊 美元指数 DXY({dxy_val}) 跌破 MA20({dxy_ma20:.1f})：港股/腾讯/有色流动性顺风解锁！")
        else:
            changes.append(f"🌊 美元指数 DXY({dxy_val}) 重新站上 MA20({dxy_ma20:.1f})：强美元抽水重启，开启刹车！")
    if liq_res["brake_active"]:
        alerts.append(f"🌊 流动性刹车生效（评分{liq_res['score']} / DXY {dxy_val} / US10Y {tnx_val}%）")

    # 现货商品更新
    gc_df = fetch_yf_hist("GC=F", "1y")
    cl_df = fetch_yf_hist("CL=F", "3mo")
    if gc_df is not None:
        data["liquidity"]["commodities"][2]["value"] = f"${float(gc_df['Close'].iloc[-1]):,.0f}/oz"
    if cl_df is not None:
        data["liquidity"]["commodities"][3]["value"] = f"${float(cl_df['Close'].iloc[-1]):.2f}/桶"
    al_price = fetch_cn_future_latest("AL0")
    if al_price is not None and 12000 < al_price < 35000:
        data["liquidity"]["commodities"][0]["value"] = f"{int(al_price):,} 元/吨"

    # ---------- 2. 巴菲特指标（动态 σ 偏离） ----------
    bf_res = fetch_buffett_with_sigma()
    if bf_res is not None:
        data["buffett_indicator"].update(bf_res)
    bf_sigma = float(data["buffett_indicator"].get("std_above_trend", 1.9))

    # ---------- 3. 腾讯减持雷达（动态估值 + 3 级阶梯 + 右侧确认） ----------
    tx_df = fetch_yf_hist("0700.HK", "1y")
    tx_fund = fetch_yf_fundamentals("0700.HK")
    tx = data["tencent"]
    if tx_fund["pe"] is not None:
        tx["pe"]["current"] = tx_fund["pe"]
        tx["pe"]["pct"] = interpolate_percentile(tx_fund["pe"], tx["pe"])
        tx["pe"]["status"] = val_status_label(tx["pe"]["pct"])
    if tx_fund["pb"] is not None:
        tx["pb"]["current"] = tx_fund["pb"]
        tx["pb"]["pct"] = interpolate_percentile(tx_fund["pb"], tx["pb"])
        tx["pb"]["status"] = val_status_label(tx["pb"]["pct"])
    if tx_fund["div_yield"] is not None:
        tx["shareholder_yield"]["dividend"] = tx_fund["div_yield"]
        tx["shareholder_yield"]["total"] = round(tx_fund["div_yield"] + tx["shareholder_yield"]["buyback"], 2)

    if tx_df is not None and len(tx_df) >= 80:
        tx_dd_s = calc_dingdi_75_20_15(tx_df)
        tx_rsi_s = calc_rsi(tx_df["Close"], 14)
        tx_price = round(float(tx_df["Close"].iloc[-1]), 2)
        tx_dd = float(tx_dd_s.iloc[-1])
        tx_rsi = float(tx_rsi_s.iloc[-1])
        tx_date = str(tx_df.index[-1].date())
        tx_phase = eval_right_side_phase(tx_df, tx_dd_s, tx_rsi_s)

        tx["price"] = tx_price
        tx["date"] = tx_date
        tx["dingdi"]["current"] = tx_dd
        tx["dingdi"]["rsi14"] = tx_rsi
        tx["dingdi"]["status"] = dingdi_label(tx_dd)
        tx["tech_phase"] = tx_phase

        # 计算 3 级可执行减持阶梯 (L1 / L2 / L3)
        pe_cur = tx["pe"]["current"]
        if pe_cur >= 20.0 or (tx_dd <= 0 and tx_rsi >= 75):
            ladder = "L3"
            ladder_text = "L3 偏热/超买：开窗直接减至目标上限 ≤20%"
        elif pe_cur >= 16.0 or (tx_dd <= 15 and tx_rsi >= 68):
            ladder = "L2"
            ladder_text = "L2 估值修复/波段高点：开窗卖出超出上限部分的 1/3"
        else:
            ladder = "L1"
            ladder_text = "L1 极冷底线：存量不动，仅强制卖出每次新归属 RSU 的 50%–100%"
        tx["ladder_level"] = ladder
        tx["ladder_text"] = ladder_text
        today_state["tx_ladder"] = ladder

        if "tx_ladder" in prev_state and prev_state["tx_ladder"] != ladder:
            changes.append(f"🎯 腾讯减持阶梯切换：{prev_state['tx_ladder']} → {ladder}（{ladder_text}）")

        ym = tx_date[:7]
        if tx["series"]["dates"][-1] == ym:
            tx["series"]["price"][-1] = tx_price
            tx["series"]["pe"][-1] = pe_cur
            tx["series"]["dingdi"][-1] = tx_dd
            tx["series"]["rsi14"][-1] = tx_rsi
        else:
            tx["series"]["dates"].append(ym)
            tx["series"]["price"].append(tx_price)
            tx["series"]["pe"].append(pe_cur)
            tx["series"]["pcf"].append(tx["pcf"]["current"])
            tx["series"]["dingdi"].append(tx_dd)
            tx["series"]["rsi14"].append(tx_rsi)

    # ---------- 4. 宽基定投矩阵（接入流动性刹车 + 自建情绪 + 右侧确认） ----------
    etf_map = {
        "spy": "SPY", "qqq": "QQQ", "hs300": "510300.SS",
        "hstech": "3032.HK", "cyb": "159915.SZ", "gold": "518880.SS", "btc": "BTC-USD",
    }
    us_fng = fetch_cnn_fng()
    btc_fng = fetch_btc_fng()
    cn_df_ref = fetch_yf_hist("510300.SS", "1y")
    cn_fng = calc_synthetic_sentiment(cn_df_ref) if (cn_df_ref is not None and len(cn_df_ref) >= 60) else None
    gold_fng = calc_synthetic_sentiment(gc_df) if (gc_df is not None and len(gc_df) >= 60) else None

    for idx in data["indices"]:
        sym = etf_map.get(idx["id"])
        df = fetch_yf_hist(sym, "1y") if sym else None

        # 更新动态 PE & 风险溢价
        if idx["id"] in ("spy", "qqq"):
            f_info = fetch_yf_fundamentals(sym)
            if f_info["pe"] is not None:
                idx["pe"] = f_info["pe"]
                idx["erp"] = round(100.0 / f_info["pe"] - tnx_val, 2)

        # 更新对应市场情绪
        if idx["market"] == "US" and us_fng is not None:
            idx["sentiment"] = us_fng
        elif idx["market"] in ("CN", "HK") and cn_fng is not None:
            idx["sentiment"] = cn_fng
        elif idx["id"] == "gold" and gold_fng is not None:
            idx["sentiment"] = gold_fng
        elif idx["id"] == "btc" and btc_fng is not None:
            idx["sentiment"] = btc_fng

        # 原始情绪档位 → 叠加 V2 流动性/巴菲特刹车系数
        raw_act, raw_units, stxt, lvl = map_sentiment_tier(int(idx["sentiment"]))
        final_units = raw_units
        brake_note = ""

        if idx["market"] == "US" and liq_res["brake_active"] and bf_sigma >= 1.5 and idx["sentiment"] > 15:
            if final_units > 1:
                final_units = 1
                brake_note = f"流动性+巴菲特({bf_sigma:+.1f}σ)刹车：原{raw_units}份→限速1份"
            else:
                brake_note = f"流动性+巴菲特({bf_sigma:+.1f}σ)偏贵：维持1份不追高"
        elif idx["market"] in ("HK", "CN") and liq_res["brake_active"] and idx["sentiment"] > 15:
            if final_units >= 2:
                brake_note = f"强美元(DXY {dxy_val})逆风：放慢节奏，破MA20再加速"

        idx["raw_units"] = raw_units
        idx["units"] = final_units
        idx["action"] = raw_act if final_units == raw_units else f"{raw_act}(限速)"
        idx["sentiment_text"] = stxt
        idx["level"] = lvl
        idx["brake_note"] = brake_note

        if df is not None and len(df) >= 80:
            dd_s = calc_dingdi_75_20_15(df)
            rsi_s = calc_rsi(df["Close"], 14)
            dd = float(dd_s.iloc[-1])
            rsi = float(rsi_s.iloc[-1])
            ph = eval_right_side_phase(df, dd_s, rsi_s)
            idx["dingdi"] = dd
            idx["dingdi_text"] = dingdi_label(dd)
            idx["rsi14"] = rsi
            idx["tech_phase"] = ph
            idx["date"] = str(df.index[-1].date())
            idx["series"]["dingdi"][-1] = dd

            if ph["phase_code"] in ("BUY_CONFIRMED", "SELL_CONFIRMED"):
                alerts.append(f"{idx['name']}：{ph['phase']} (顶底{dd}/RSI{rsi})")

        k_u = f"idx_{idx['id']}_units"
        today_state[k_u] = final_units
        if k_u in prev_state and prev_state[k_u] != final_units:
            changes.append(f"🌍 {idx['name']} 定投档位切换：{prev_state[k_u]}份 → {final_units}份（情绪{idx['sentiment']}）")

    # ---------- 5. 周期资源 & 高股息个股（动态 PB/股息率 + 右侧确认） ----------
    for grp_key in ("cyclical_stocks", "dividend_stocks"):
        for s in data[grp_key]:
            yf_code = s["code"].replace(".SH", ".SS")
            if yf_code.endswith(".HK"):
                yf_code = yf_code.lstrip("0").zfill(7)

            f_info = fetch_yf_fundamentals(yf_code)
            if f_info["pb"] is not None:
                s["pb"] = f_info["pb"]
            if f_info["div_yield"] is not None:
                s["div_yield"] = f_info["div_yield"]

            df = fetch_yf_hist(yf_code, "1y")
            if df is not None and len(df) >= 80:
                dd_s = calc_dingdi_75_20_15(df)
                rsi_s = calc_rsi(df["Close"], 14)
                s["price"] = round(float(df["Close"].iloc[-1]), 2)
                s["dingdi"] = float(dd_s.iloc[-1])
                s["rsi14"] = float(rsi_s.iloc[-1])
                ph = eval_right_side_phase(
                    df, dd_s, rsi_s,
                    div_yield=s.get("div_yield"),
                    div_warn=s.get("target_low"),
                )
                s["tech_phase"] = ph

                k_p = f"stk_{s['code']}_phase"
                today_state[k_p] = ph["phase_code"]
                if k_p in prev_state and prev_state[k_p] != ph["phase_code"]:
                    if ph["phase_code"] in ("BUY_CONFIRMED", "SELL_CONFIRMED", "SELL_WATCH"):
                        changes.append(f"📌 {s['name']}({s['code']}) 信号切换 → {ph['phase']}")
                if ph["phase_code"] == "SELL_CONFIRMED":
                    alerts.append(f"🔥 {s['name']} 右侧确认止盈(破MA20)")

    # 记录今日切换日志与最新状态（供明日对比降噪）
    data["state_changes"] = changes
    data["prev_state"] = today_state

    save_snapshot(data)
    print(f"[OK] V2 snapshot.js 已更新（{data['meta']['updated_at']}）| 状态切换={len(changes)} | 持续关注={len(alerts)}")
    for c in changes:
        print(f"  [CHANGE] {c}")
    send_bark_alert(data, changes, alerts)
    send_wecom_alert(data, changes, alerts)


if __name__ == "__main__":
    main()
