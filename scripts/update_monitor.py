"""
个人四维投资信号 & 组合风控雷达 — 每日自动抓取与企微推送脚本（云端健壮版）
功能：
1. 拉取全球流动性（高权重美元指数 DXY 40% + 10年美债 US10Y 35% + VIX 25%）与现货商品
2. 拉取美股巴菲特指标（FRED Wilshire5000 / GDP，带安全兜底）
3. 计算同事同款「顶底线(75, 20, 15)」、RSI(14)、近5年 PE/PB 分位与 [P25, P75] 合理区间
4. 拉取美股 CNN 恐贪指数 & BTC 恐贪指数，自动映射 1/2/3/4 份定投档位
5. 更新 data/snapshot.js（供 index.html 直接零跨域加载）
6. 通过环境变量 WECOM_WEBHOOK 向企业微信群机器人发送每日早报与买卖告警

隐私边界：本脚本仅处理公开市场数据，绝不读取或上传任何本地个人持仓！
"""

import io
import json
import os
import re
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Dict, Any, Optional, Tuple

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


# ==========================================
# 一、核心算法（100% 对齐破译后的数学公式）
# ==========================================

def tdx_sma(series: pd.Series, n: int, m: int = 1) -> pd.Series:
    """通达信同款 SMA(X, N, M): Y = (M*X + (N-M)*Y') / N"""
    alpha = m / float(n)
    return series.ewm(alpha=alpha, adjust=False).mean()


def calc_dingdi_75_20_15(df: pd.DataFrame) -> pd.Series:
    """
    同事看板同款「顶底线(75, 20, 15)」：
    VAR5 = LLV(LOW, 75); VAR6 = HHV(HIGH, 75)
    RSV  = (CLOSE - VAR5) / (VAR6 - VAR5) * 100
    K    = SMA(RSV, 20, 1); D = SMA(K, 15, 1)
    顶底  = 100 - (3*K - 2*D)
    分数 >= 100 超卖买区(加仓线)；分数 <= 0 超买卖区(减仓线)
    """
    low75 = df["Low"].rolling(75, min_periods=20).min()
    high75 = df["High"].rolling(75, min_periods=20).max()
    denom = (high75 - low75).replace(0, np.nan)
    rsv = (df["Close"] - low75) / denom * 100.0
    k = tdx_sma(rsv.ffill().fillna(50.0), 20, 1)
    d = tdx_sma(k, 15, 1)
    vara = 3.0 * k - 2.0 * d
    return (100.0 - vara).round(1)


def calc_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    up = delta.clip(lower=0.0)
    dn = (-delta).clip(lower=0.0)
    avg_up = tdx_sma(up, period, 1)
    avg_dn = tdx_sma(dn, period, 1).replace(0, 1e-6)
    return (avg_up / (avg_up + avg_dn) * 100.0).round(1)


def map_sentiment_tier(score: int) -> Tuple[str, int, str, str]:
    """同事恐贪情绪四档定投铁律：<=10 全力4份｜10-20 强力3份｜20-30 进攻2份｜>=30 普通1份"""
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


def calc_liquidity_score(dxy: float, us10y: float, vix: float) -> Dict[str, Any]:
    """
    全球流动性松紧度评分（0=极度紧缩逆风，100=极度宽松顺风）
    权重：美元指数 DXY 40% + 10年美债 US10Y 35% + VIX 25%
    """
    def norm_inv(val: float, lo: float, hi: float) -> float:
        return float(np.clip((hi - val) / (hi - lo) * 100.0, 0.0, 100.0))

    s_dxy = norm_inv(dxy, 92.0, 108.0)
    s_tnx = norm_inv(us10y, 3.2, 5.2)
    s_vix = norm_inv(vix, 12.0, 38.0)
    score = round(0.40 * s_dxy + 0.35 * s_tnx + 0.25 * s_vix)

    if score >= 68:
        regime, lvl = "宽松顺风（利好港股/资源/成长）", "good"
    elif score >= 45:
        regime, lvl = "中性偏紧（警惕美债与美元压制）", "warn"
    else:
        regime, lvl = "显著紧缩（逆风控仓、留足短债现金）", "danger"
    return {"score": score, "regime": regime, "regime_level": lvl}


# ==========================================
# 二、外部数据拉取（全部带容错兜底，不崩网页）
# ==========================================

def fetch_yf_hist(ticker: str, period: str = "5y") -> Optional[pd.DataFrame]:
    try:
        df = yf.download(ticker, period=period, interval="1d", progress=False, auto_adjust=False)
        if df is None or df.empty:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [c[0] for c in df.columns]
        return df.dropna(subset=["Close", "High", "Low"])
    except Exception as e:
        print(f"[WARN] yfinance 拉取 {ticker} 失败: {e}")
        return None


def fetch_buffett_indicator() -> Optional[float]:
    """用 yfinance Wilshire 5000 (^FTW5000 / ^W5000) + FRED GDP 计算美股巴菲特指标(%)"""
    try:
        w_val = None
        for sym in ("^FTW5000", "^W5000"):
            wdf = fetch_yf_hist(sym, "1mo")
            if wdf is not None and not wdf.empty:
                w_val = float(wdf["Close"].iloc[-1])
                break
        if w_val is None:
            return None
        r2 = requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv?id=GDP", timeout=12)
        if r2.status_code != 200 or "DATE" not in r2.text[:60].upper():
            return None
        g = pd.read_csv(io.StringIO(r2.text))
        g_val = pd.to_numeric(g.iloc[:, 1], errors="coerce").dropna().iloc[-1]
        if g_val > 0:
            # FT Wilshire 5000 点位 ≈ 十亿美元总市值（1点 ≈ 1.05B），GDP 单位十亿美元
            return round(float(w_val * 1.05 / g_val * 100.0), 1)
    except Exception as e:
        print(f"[WARN] 巴菲特指标拉取失败（保留基线值）: {e}")
    return None


def fetch_cnn_fng() -> Optional[int]:
    """拉取 CNN 美股恐贪指数（0-100）"""
    try:
        url = "https://production.dataviz.cnn.io/index/fearandgreed/graphdata"
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
        r = requests.get(url, headers=headers, timeout=10).json()
        score = r.get("fear_and_greed", {}).get("score")
        if score is not None:
            return int(round(float(score)))
    except Exception as e:
        print(f"[WARN] CNN 恐贪指数拉取失败: {e}")
    return None


def fetch_btc_fng() -> Optional[int]:
    try:
        r = requests.get("https://api.alternative.me/fng/?limit=1", timeout=10).json()
        return int(r["data"][0]["value"])
    except Exception as e:
        print(f"[WARN] BTC 恐贪指数拉取失败: {e}")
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


def load_existing_snapshot() -> Dict[str, Any]:
    text = SNAPSHOT_JS.read_text(encoding="utf-8")
    m = re.search(r"window\.MONITOR_DATA\s*=\s*(\{.*\})\s*;?\s*$", text, re.S)
    if not m:
        raise RuntimeError("无法解析现有 data/snapshot.js")
    return json.loads(m.group(1))


def save_snapshot(data: Dict[str, Any]) -> None:
    header = (
        "// 自动生成的公开市场监测快照（不含任何个人持仓隐私数据）\n"
        f"// 自动更新于：{data['meta']['updated_at']}\n"
        "window.MONITOR_DATA = "
    )
    SNAPSHOT_JS.write_text(header + json.dumps(data, ensure_ascii=False, indent=2) + ";\n", encoding="utf-8")


# ==========================================
# 三、通知推送（支持 iPhone Bark 多设备 + 企微兜底）
# ==========================================

PAGE_URL = "https://18936032896gg-eng.github.io/invest-monitor/"


def normalize_bark_endpoint(raw_url: str) -> str:
    """
    容错处理：即使用户不小心把 Bark 示例路径一起复制了
    (如 https://api.day.app/AbCdEf/这里改成你自己的推送内容)，也自动截取成干净的 https://api.day.app/AbCdEf/
    """
    u = raw_url.strip()
    m = re.match(r"^(https?://[^/]+/[^/?#]+)", u)
    if m:
        return m.group(1).rstrip("/") + "/"
    return u.rstrip("/") + "/"


def send_bark_alert(data: Dict[str, Any], alerts: list) -> None:
    raw = os.environ.get("BARK_URLS", "").strip() or os.environ.get("BARK_URL", "").strip()
    if not raw:
        print("[INFO] 未设置 BARK_URLS / BARK_URL，跳过 iPhone Bark 推送。")
        return

    urls = [normalize_bark_endpoint(x) for x in re.split(r"[,;\n]+", raw) if x.strip()]
    liq = data["liquidity"]
    bf = data["buffett_indicator"]
    tx = data["tencent"]

    # 紧凑清晰的 iPhone 通知标题与正文
    alert_flag = f"🚨{len(alerts)}条提醒" if alerts else "✅常规持有"
    title = f"🧭 投资早报 | 流动性{liq['score']} | {alert_flag}"

    idx_brief = " / ".join(
        f"{x['name'].split(' ')[0]}:{x['action']}{x['units']}份"
        for x in data["indices"][:5]
    )
    body_lines = [
        f"🌊 流动性 {liq['score']}/100 (DXY {liq['items'][0]['value']} | US10Y {liq['items'][1]['value']}% | VIX {liq['items'][2]['value']})",
        f"🇺🇸 巴菲特指标 {bf['current_pct']}% ({bf['status']})",
        f"🎯 腾讯 HK${tx['price']} | 顶底 {tx['dingdi']['current']} | RSI {tx['dingdi']['rsi14']}",
        f"🌍 定投: {idx_brief}",
    ]
    if alerts:
        body_lines.append("— 重点提醒 —")
        body_lines.extend(alerts[:4])
    body = "\n".join(body_lines)

    payload = {
        "title": title,
        "body": body,
        "url": PAGE_URL,
        "group": "投资信号雷达",
        "sound": "minuet",
    }

    for i, endpoint in enumerate(urls, 1):
        try:
            resp = requests.post(endpoint, json=payload, timeout=12)
            print(f"[INFO] Bark 推送设备 #{i} 状态: {resp.status_code}")
        except Exception as e:
            print(f"[WARN] Bark 推送设备 #{i} 失败: {e}")


def send_wecom_alert(data: Dict[str, Any], alerts: list) -> None:
    webhook = os.environ.get("WECOM_WEBHOOK", "").strip()
    if not webhook:
        print("[INFO] 未设置 WECOM_WEBHOOK，跳过企微推送（仅更新网页数据）。")
        return

    liq = data["liquidity"]
    bf = data["buffett_indicator"]
    tx = data["tencent"]
    now_str = data["meta"]["updated_at"]

    idx_lines = []
    for x in data["indices"][:6]:
        idx_lines.append(f"> {x['name']}：**{x['action']} {x['units']}份** ｜情绪 `{x['sentiment']}` ｜顶底 `{x['dingdi']}`")

    alert_lines = "\n".join(f"> {a}" for a in alerts) if alerts else "> 今日无极端买卖触发，按常规节奏持有。"

    md = (
        f"### 🧭 每日投资信号早报 ({now_str})\n"
        f"**🌊 全球流动性评分**：**{liq['score']}/100**（{liq['regime']}）\n"
        f"> 美元 DXY：`{liq['items'][0]['value']}` ｜ 美债 US10Y：`{liq['items'][1]['value']}%` ｜ VIX：`{liq['items'][2]['value']}`\n"
        f"**🇺🇸 美股巴菲特指标**：`{bf['current_pct']}%`（{bf['status']}）\n\n"
        f"**🎯 腾讯减持雷达 (00700)**：现价 `HK${tx['price']}` ｜PE `{tx['pe']['current']}`({tx['pe']['pct']}%) ｜顶底 `{tx['dingdi']['current']}` ｜RSI `{tx['dingdi']['rsi14']}`\n\n"
        f"**🌍 宽基定投档位**：\n" + "\n".join(idx_lines) + "\n\n"
        f"**🚨 今日重点买卖/风控提醒**：\n{alert_lines}"
    )

    try:
        resp = requests.post(webhook, json={"msgtype": "markdown", "markdown": {"content": md}}, timeout=10)
        print(f"[INFO] 企微推送状态: {resp.status_code} {resp.text}")
    except Exception as e:
        print(f"[WARN] 企微推送失败: {e}")


# ==========================================
# 四、主流程
# ==========================================

def main() -> None:
    data = load_existing_snapshot()
    now_bjt = datetime.now(BJT)
    data["meta"]["updated_at"] = now_bjt.strftime("%Y-%m-%d %H:%M (北京时间)")
    data["meta"]["mode"] = "GitHub Actions 自动更新模式"
    alerts = []

    # 1. 宏观流动性（DXY 40% + US10Y 35% + VIX 25%）
    dxy_df = fetch_yf_hist("DX-Y.NYB", "6mo")
    tnx_df = fetch_yf_hist("^TNX", "6mo")
    vix_df = fetch_yf_hist("^VIX", "6mo")

    dxy_val = round(float(dxy_df["Close"].iloc[-1]), 2) if dxy_df is not None else data["liquidity"]["items"][0]["value"]
    tnx_val = round(float(tnx_df["Close"].iloc[-1]), 3) if tnx_df is not None else data["liquidity"]["items"][1]["value"]
    vix_val = round(float(vix_df["Close"].iloc[-1]), 2) if vix_df is not None else data["liquidity"]["items"][2]["value"]

    data["liquidity"]["items"][0]["value"] = dxy_val
    data["liquidity"]["items"][1]["value"] = tnx_val
    data["liquidity"]["items"][2]["value"] = vix_val

    cn10y = fetch_cn10y_yield()
    if cn10y is not None:
        data["liquidity"]["items"][3]["value"] = cn10y

    liq_res = calc_liquidity_score(dxy_val, tnx_val, vix_val)
    data["liquidity"].update(liq_res)

    if dxy_val >= 104:
        alerts.append(f"🌊 强美元警报：DXY 升至 {dxy_val}，警惕港股/腾讯与有色金属承压！")
    elif dxy_val <= 96:
        alerts.append(f"🌊 弱美元顺风：DXY 回落至 {dxy_val}，利好港股（腾讯）与有色/黄金！")
    if tnx_val >= 4.8:
        alerts.append(f"⚓ 高利率警报：US10Y 达 {tnx_val}%，嘉信 SGOV 吃息划算、美股慎追高。")

    # 黄金 & 原油实时更新
    gc_df = fetch_yf_hist("GC=F", "1mo")
    cl_df = fetch_yf_hist("CL=F", "1mo")
    if gc_df is not None:
        data["liquidity"]["commodities"][2]["value"] = f"${float(gc_df['Close'].iloc[-1]):,.0f}/oz"
    if cl_df is not None:
        data["liquidity"]["commodities"][3]["value"] = f"${float(cl_df['Close'].iloc[-1]):.2f}/桶"

    # 2. 巴菲特指标
    bf_val = fetch_buffett_indicator()
    if bf_val is not None:
        data["buffett_indicator"]["current_pct"] = bf_val
        if bf_val >= 175:
            data["buffett_indicator"]["status"] = "高位警戒（强烈高估区）"
            data["buffett_indicator"]["level"] = "danger"
        elif bf_val >= 140:
            data["buffett_indicator"]["status"] = "偏贵区间"
            data["buffett_indicator"]["level"] = "warn"
        else:
            data["buffett_indicator"]["status"] = "合理/低估区间"
            data["buffett_indicator"]["level"] = "good"

    # 3. 腾讯 (0700.HK) 现价 + 顶底(75,20,15) + RSI(14) + 最新序列点追加
    tx_df = fetch_yf_hist("0700.HK", "1y")
    if tx_df is not None and len(tx_df) >= 80:
        tx_price = round(float(tx_df["Close"].iloc[-1]), 2)
        tx_dd = float(calc_dingdi_75_20_15(tx_df).iloc[-1])
        tx_rsi = float(calc_rsi(tx_df["Close"], 14).iloc[-1])
        tx_date = str(tx_df.index[-1].date())
        data["tencent"]["price"] = tx_price
        data["tencent"]["date"] = tx_date
        data["tencent"]["dingdi"]["current"] = tx_dd
        data["tencent"]["dingdi"]["rsi14"] = tx_rsi
        data["tencent"]["dingdi"]["status"] = dingdi_label(tx_dd)
        # 同步最新一月末/今日点位到曲线末尾
        ym = tx_date[:7]
        if data["tencent"]["series"]["dates"][-1] == ym:
            data["tencent"]["series"]["price"][-1] = tx_price
            data["tencent"]["series"]["dingdi"][-1] = tx_dd
            data["tencent"]["series"]["rsi14"][-1] = tx_rsi
        else:
            data["tencent"]["series"]["dates"].append(ym)
            data["tencent"]["series"]["price"].append(tx_price)
            data["tencent"]["series"]["pe"].append(data["tencent"]["pe"]["current"])
            data["tencent"]["series"]["pcf"].append(data["tencent"]["pcf"]["current"])
            data["tencent"]["series"]["dingdi"].append(tx_dd)
            data["tencent"]["series"]["rsi14"].append(tx_rsi)

        if tx_dd <= 10 and tx_rsi >= 70:
            alerts.append(f"🔥 腾讯短线超买（顶底 {tx_dd} / RSI {tx_rsi}）：若处于公司窗口期，考虑分批减持换美股！")
        elif tx_dd >= 100 and tx_rsi <= 30:
            alerts.append(f"🚨 腾讯进入超卖区（顶底 {tx_dd} / RSI {tx_rsi}）：存量切勿恐慌贱卖。")

    # 4. 宽基 ETF 顶底、RSI 与情绪档位更新
    etf_map = {"spy": "SPY", "qqq": "QQQ", "hs300": "510300.SS", "hstech": "3032.HK", "cyb": "159915.SZ", "gold": "518880.SS", "btc": "BTC-USD"}
    us_fng = fetch_cnn_fng()
    btc_fng = fetch_btc_fng()

    for idx in data["indices"]:
        sym = etf_map.get(idx["id"])
        if not sym:
            continue
        df = fetch_yf_hist(sym, "1y")
        if df is not None and len(df) >= 80:
            dd = float(calc_dingdi_75_20_15(df).iloc[-1])
            rsi = float(calc_rsi(df["Close"], 14).iloc[-1])
            idx["dingdi"] = dd
            idx["dingdi_text"] = dingdi_label(dd)
            idx["date"] = str(df.index[-1].date())
            idx["series"]["dingdi"][-1] = dd
            if dd >= 95 and rsi <= 30:
                alerts.append(f"🚨 下跌买入信号：{idx['name']} 顶底 {dd} / RSI {rsi}")
            elif dd <= 0 and rsi >= 72:
                alerts.append(f"🔥 上涨卖出警戒：{idx['name']} 顶底 {dd} / RSI {rsi}")

        if idx["market"] == "US" and us_fng is not None:
            idx["sentiment"] = us_fng
            act, units, stxt, lvl = map_sentiment_tier(us_fng)
            idx["action"], idx["units"], idx["sentiment_text"], idx["level"] = act, units, stxt, lvl
        elif idx["id"] == "btc" and btc_fng is not None:
            idx["sentiment"] = btc_fng
            act, units, stxt, lvl = map_sentiment_tier(btc_fng)
            idx["action"], idx["units"], idx["sentiment_text"], idx["level"] = act, units, stxt, lvl

    # 5. 周期资源 & 高股息个股现价、顶底与买卖扫描
    for grp_key in ("cyclical_stocks", "dividend_stocks"):
        for s in data[grp_key]:
            yf_code = s["code"].replace(".SH", ".SS")
            if yf_code.endswith(".HK"):
                yf_code = yf_code.lstrip("0").zfill(7)
            df = fetch_yf_hist(yf_code, "1y")
            if df is not None and len(df) >= 80:
                s["price"] = round(float(df["Close"].iloc[-1]), 2)
                s["dingdi"] = float(calc_dingdi_75_20_15(df).iloc[-1])
                s["rsi14"] = float(calc_rsi(df["Close"], 14).iloc[-1])
                if s["dingdi"] <= 0 and s["rsi14"] >= 70:
                    alerts.append(f"🔥 上涨卖出警戒：{s['name']}({s['code']}) 顶底 {s['dingdi']} / RSI {s['rsi14']}")
                elif s["dingdi"] >= 100 and s["rsi14"] <= 28:
                    alerts.append(f"🚨 超卖关注：{s['name']}({s['code']}) 顶底 {s['dingdi']} / RSI {s['rsi14']}")

    save_snapshot(data)
    print(f"[OK] snapshot.js 已更新（{data['meta']['updated_at']}），触发提醒 {len(alerts)} 条。")
    send_bark_alert(data, alerts)
    send_wecom_alert(data, alerts)


if __name__ == "__main__":
    main()
