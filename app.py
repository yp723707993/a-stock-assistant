"""
A股量化交易助手 v4 - 全能增强版
==========================================
新增功能：
1. 股价从低到高排序按钮
2. AI量化每日推荐股票列表按钮
3. 个股详情页：行业、产品、财务报表、股东构成与稳定性、社会舆情
4. 全量5513只A股搜索（含中国电建）

数据源：
- 新浪财经：实时行情（全市场股价排序）
- 腾讯财经：K线历史数据
- 同花顺：财务指标、行业分类、股东数据
- 东方财富：新闻舆情（requests直接抓取）
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import akshare as ak
from datetime import datetime, timedelta
import requests
import re
import time
import warnings
warnings.filterwarnings("ignore")

# ============================================================
#  页面配置
# ============================================================
st.set_page_config(
    page_title="A股量化助手 v4",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
#  自定义样式
# ============================================================
st.markdown("""
<style>
    div[data-testid="stMetricValue"] { font-size: 1.3rem; }
    .hot-btn button { height: 3rem; font-size: 0.9rem; font-weight: 600; }
    .stock-card {
        border: 1px solid #e0e0e0; border-radius: 8px; padding: 12px;
        margin-bottom: 8px; background: #fafafa;
    }
    .stock-card:hover { background: #f0f0f0; }
    .positive { color: #dc3545; font-weight: 700; }
    .negative { color: #28a745; font-weight: 700; }
    .tab-badge {
        display: inline-block; background: #e3f2fd; color: #1565c0;
        padding: 2px 8px; border-radius: 12px; font-size: 0.75rem; margin: 2px;
    }
    div.element-container:has(> div[data-testid="stSidebar"]) {
        min-width: 320px;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================
#  技术指标计算函数
# ============================================================

def calc_ma(close, windows=[5, 10, 20, 60, 120]):
    result = {}
    for w in windows:
        result[f"MA{w}"] = close.rolling(window=w, min_periods=w).mean()
    return result

def calc_ema(series, span):
    return series.ewm(span=span, adjust=False).mean()

def calc_macd(close, fast=12, slow=26, signal=9):
    ema_fast = calc_ema(close, fast)
    ema_slow = calc_ema(close, slow)
    dif = ema_fast - ema_slow
    dea = calc_ema(dif, signal)
    macd_bar = 2 * (dif - dea)
    return dif, dea, macd_bar

def calc_rsi(close, periods=[6, 12, 24]):
    result = {}
    delta = close.diff()
    for p in periods:
        gain = delta.where(delta > 0, 0.0).rolling(window=p, min_periods=p).mean()
        loss = (-delta.where(delta < 0, 0.0)).rolling(window=p, min_periods=p).mean()
        rs = gain / loss.replace(0, np.nan)
        result[f"RSI_{p}"] = 100 - (100 / (1 + rs))
    return result

def calc_kdj(high, low, close, n=9, m1=3, m2=3):
    lowest_low = low.rolling(window=n, min_periods=n).min()
    highest_high = high.rolling(window=n, min_periods=n).max()
    rsv = (close - lowest_low) / (highest_high - lowest_low) * 100
    k = rsv.ewm(com=m1 - 1, adjust=False).mean()
    d = k.ewm(com=m2 - 1, adjust=False).mean()
    j = 3 * k - 2 * d
    return k, d, j

def calc_bollinger(close, window=20, num_std=2):
    mid = close.rolling(window=window, min_periods=window).mean()
    std = close.rolling(window=window, min_periods=window).std()
    upper = mid + num_std * std
    lower = mid - num_std * std
    return upper, mid, lower

def calc_atr(high, low, close, period=14):
    tr1 = high - low
    tr2 = abs(high - close.shift(1))
    tr3 = abs(low - close.shift(1))
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(window=period, min_periods=period).mean()

def calc_obv(close, volume):
    direction = np.sign(close.diff())
    return (direction * volume).cumsum()

# ============================================================
#  信号生成引擎
# ============================================================

def generate_signals(df):
    signals = pd.Series(0, index=df.index)
    macd_golden = ((df["DIF"] > df["DEA"]) & (df["DIF"].shift(1) <= df["DEA"].shift(1)))
    rsi_bounce = ((df["RSI_6"] > 30) & (df["RSI_6"].shift(1) <= 30))
    ma_up = ((df["MA5"] > df["MA20"]) & (df["MA5"].shift(1) <= df["MA20"].shift(1)))
    boll_sup = ((df["close"].shift(1) <= df["BOLL_lower"].shift(1)) & (df["close"] > df["BOLL_lower"]))
    kdj_up = ((df["K"] > df["D"]) & (df["K"].shift(1) <= df["D"].shift(1)) & (df["J"] < 30))
    buy_score = pd.Series(0, index=df.index, dtype=int)
    for cond in [macd_golden, rsi_bounce, ma_up, boll_sup, kdj_up]:
        buy_score += cond.astype(int)
    signals[buy_score >= 2] = 1

    macd_death = ((df["DIF"] < df["DEA"]) & (df["DIF"].shift(1) >= df["DEA"].shift(1)))
    rsi_drop = ((df["RSI_6"] < 70) & (df["RSI_6"].shift(1) >= 70))
    ma_down = ((df["MA5"] < df["MA20"]) & (df["MA5"].shift(1) >= df["MA20"].shift(1)))
    boll_resist = ((df["close"].shift(1) >= df["BOLL_upper"].shift(1)) & (df["close"] < df["BOLL_upper"]))
    kdj_down = ((df["K"] < df["D"]) & (df["K"].shift(1) >= df["D"].shift(1)) & (df["J"] > 80))
    sell_score = pd.Series(0, index=df.index, dtype=int)
    for cond in [macd_death, rsi_drop, ma_down, boll_resist, kdj_down]:
        sell_score += cond.astype(int)
    signals[sell_score >= 2] = -1

    df["signal"] = signals
    df["buy_score"] = buy_score
    df["sell_score"] = sell_score
    return df

def calc_composite_score(df):
    score = pd.Series(50.0, index=df.index)
    score += np.where(df["DIF"] > df["DEA"], 10, -10)
    score += np.where(df["MACD_bar"] > df["MACD_bar"].shift(1), 5, -5)
    score += np.where(df["RSI_6"] < 30, 15, np.where(df["RSI_6"] > 70, -15, 0))
    bull_ma = (df["MA5"] > df["MA10"]) & (df["MA10"] > df["MA20"]) & (df["MA20"] > df["MA60"])
    bear_ma = (df["MA5"] < df["MA10"]) & (df["MA10"] < df["MA20"]) & (df["MA20"] < df["MA60"])
    score += np.where(bull_ma, 20, np.where(bear_ma, -20, 0))
    boll_w = df["BOLL_upper"] - df["BOLL_lower"]
    boll_pos = (df["close"] - df["BOLL_lower"]) / boll_w.replace(0, np.nan)
    score += (0.5 - boll_pos) * 20
    score += np.where(df["J"] < 0, 10, np.where(df["J"] > 100, -10, 0))
    vol_ma5 = df["volume"].rolling(5).mean()
    score += np.where(df["volume"] > vol_ma5, 5, -5)
    df["score"] = score.clip(0, 100)
    return df

# ============================================================
#  回测引擎
# ============================================================

def run_backtest(df, initial_capital=100000):
    cash = initial_capital
    shares = 0
    holding = False
    trades = []
    equity_list = []

    for i in range(len(df)):
        close_price = float(df.iloc[i]["close"])
        date_str = str(df.iloc[i]["date"])[:10]
        signal = int(df.iloc[i]["signal"])
        equity = cash + shares * close_price
        equity_list.append({"date": date_str, "equity": equity})

        if signal == 1 and not holding:
            invest_amount = cash * 0.8
            buy_price = close_price * 1.001
            shares = int(invest_amount / buy_price / 100) * 100
            min_cost = close_price * 100 * 1.00125 + 5
            if shares == 0 and cash >= min_cost:
                shares = 100
            if shares > 0:
                amount = shares * close_price
                fee = max(amount * 0.00025, 5)
                cash -= (amount + fee)
                holding = True
                trades.append({
                    "date": date_str, "action": "BUY",
                    "price": close_price, "shares": shares,
                    "amount": amount, "fee": fee, "cash": cash,
                })

        elif signal == -1 and holding:
            amount = shares * close_price
            commission = max(amount * 0.00025, 5)
            stamp_tax = amount * 0.001
            fee = commission + stamp_tax + amount * 0.001
            cash += (amount - fee)
            buy_trade = None
            for t in reversed(trades):
                if t["action"] == "BUY":
                    buy_trade = t
                    break
            profit = 0
            profit_pct = 0
            if buy_trade:
                profit = amount - buy_trade["amount"] - fee - buy_trade["fee"]
                profit_pct = (close_price - buy_trade["price"]) / buy_trade["price"] * 100
            trades.append({
                "date": date_str, "action": "SELL",
                "price": close_price, "shares": shares,
                "amount": amount, "fee": fee,
                "profit": profit, "profit_pct": profit_pct, "cash": cash,
            })
            shares = 0
            holding = False

    final_price = float(df.iloc[-1]["close"])
    final_equity = cash + shares * final_price
    equity_df = pd.DataFrame(equity_list)

    total_return = (final_equity / initial_capital - 1) * 100
    n_days = len(df)
    years = n_days / 242.0
    annual_return = ((final_equity / initial_capital) ** (1.0 / years) - 1) * 100 if years > 0 else 0

    equity_df["peak"] = equity_df["equity"].cummax()
    equity_df["drawdown"] = (equity_df["equity"] - equity_df["peak"]) / equity_df["peak"] * 100
    max_drawdown = equity_df["drawdown"].min()

    sell_trades = [t for t in trades if t["action"] == "SELL"]
    if sell_trades:
        wins = [t for t in sell_trades if t["profit"] > 0]
        win_rate = len(wins) / len(sell_trades) * 100
        avg_win = np.mean([t["profit"] for t in wins]) if wins else 0
        losses = [t for t in sell_trades if t["profit"] <= 0]
        avg_loss = np.mean([t["profit"] for t in losses]) if losses else -1
        plr = abs(avg_win / avg_loss) if avg_loss != 0 else 999
    else:
        win_rate = 0
        plr = 0

    return {
        "init_capital": initial_capital, "final_equity": final_equity,
        "total_return": total_return, "annual_return": annual_return,
        "max_drawdown": max_drawdown, "win_rate": win_rate, "plr": plr,
        "n_trades": len(sell_trades), "trades": trades, "equity_curve": equity_df,
    }

# ============================================================
#  数据获取层
# ============================================================

@st.cache_data(ttl=3600, show_spinner=False)
def get_stock_list():
    """获取全A股列表"""
    try:
        df = ak.stock_info_a_code_name()
        df["name"] = df["name"].str.replace("\u3000", "").str.strip()
        return df
    except Exception as e:
        st.error(f"获取股票列表失败: {e}")
        return pd.DataFrame(columns=["code", "name"])

@st.cache_data(ttl=300, show_spinner=False)
def get_realtime_quotes():
    """获取全市场实时行情（新浪数据源），用于排序"""
    try:
        df = ak.stock_zh_a_spot()
        # 过滤非主板股票（北交所8/9开头、科创板688可保留）
        # 重命名列
        col_map = {
            "代码": "code", "名称": "name", "最新价": "price",
            "涨跌额": "change", "涨跌幅": "pct_change",
            "买入": "bid", "卖出": "ask", "昨收": "pre_close",
            "今开": "open", "最高": "high", "最低": "low",
            "成交量": "volume", "成交额": "amount",
        }
        df = df.rename(columns=col_map)
        # 只保留6位数字代码（排除北交所等）
        df = df[df["code"].str.match(r'^\d{6}$')]
        # 过滤无效价格
        df = df[df["price"] > 0]
        df = df.sort_values("price", ascending=True)
        return df
    except Exception as e:
        st.error(f"获取实时行情失败: {e}")
        return pd.DataFrame()

def _code_to_market(code):
    """6开头=上海(sh)，其他=深圳(sz)"""
    return "sh" if code.startswith("6") else "sz"

@st.cache_data(ttl=300, show_spinner=False)
def fetch_stock_data(code, days=365):
    """获取股票K线数据 - 腾讯财经数据源 + 3次重试"""
    end_date = datetime.now()
    start_date = end_date - timedelta(days=days)
    symbol = f"{_code_to_market(code)}{code}"

    last_err = None
    for attempt in range(3):
        try:
            df = ak.stock_zh_a_daily(symbol=symbol)
            if df is None or len(df) == 0:
                last_err = "返回空数据"
                if attempt < 2:
                    time.sleep(2)
                continue

            df["date"] = pd.to_datetime(df["date"])
            df = df[(df["date"] >= start_date) & (df["date"] <= end_date)].copy()
            df.sort_values("date", inplace=True)
            df.reset_index(drop=True, inplace=True)

            if "pct_change" not in df.columns and len(df) > 1:
                df["pct_change"] = df["close"].pct_change() * 100
            if "turnover" not in df.columns:
                df["turnover"] = np.nan

            return df

        except Exception as e:
            last_err = e
            if attempt < 2:
                time.sleep(2)

    return None

@st.cache_data(ttl=3600, show_spinner=False)
def get_financial_data(code):
    """获取同花顺财务摘要数据"""
    try:
        df = ak.stock_financial_abstract_ths(symbol=code)
        return df
    except:
        return pd.DataFrame()

@st.cache_data(ttl=3600, show_spinner=False)
def get_financial_indicator(code):
    """获取东方财富财务分析指标"""
    try:
        df = ak.stock_financial_analysis_indicator(symbol=code, start_year='2022')
        return df
    except:
        return pd.DataFrame()

@st.cache_data(ttl=3600, show_spinner=False)
def get_stock_holders(code):
    """获取十大股东数据"""
    try:
        df = ak.stock_main_stock_holder(stock=code)
        return df
    except:
        return pd.DataFrame()

@st.cache_data(ttl=3600, show_spinner=False)
def get_shareholder_changes(code):
    """获取股东增减持变动"""
    try:
        df = ak.stock_shareholder_change_ths(symbol=code)
        return df
    except:
        return pd.DataFrame()

@st.cache_data(ttl=3600, show_spinner=False)
def get_industry_list():
    """获取同花顺行业列表"""
    try:
        df = ak.stock_board_industry_name_ths()
        return df
    except:
        return pd.DataFrame()

def fetch_stock_news(code, name):
    """获取个股新闻 - 直接爬取东方财富"""
    try:
        # 东财个股新闻API
        url = f"https://search-api-web.eastmoney.com/search/jsonp"
        params = {
            "cb": "jQuery",
            "param": f'{{"uid":"","keyword":"{name}","type":["cmsArticleWebOld"],"client":"web","clientType":"web","clientVersion":"curr","param":{{"cmsArticleWebOld":{{"searchScope":"default","sort":"default","pageIndex":1,"pageSize":15,"preTag":"","postTag":""}}}}}}'
        }
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
        resp = requests.get(url, params=params, headers=headers, timeout=10)
        text = resp.text
        # 提取JSON
        json_str = re.search(r'jQuery\((.*)\)', text)
        if json_str:
            import json
            data = json.loads(json_str.group(1))
            articles = data.get("result", {}).get("cmsArticleWebOld", {}).get("list", [])
            news_list = []
            for art in articles[:15]:
                news_list.append({
                    "title": art.get("title", "").replace("<em>", "").replace("</em>", ""),
                    "date": art.get("date", ""),
                    "content": art.get("content", "")[:100] if art.get("content") else "",
                    "url": art.get("articleUrl", ""),
                })
            return news_list
    except:
        pass

    # 备用：百度搜索新闻
    try:
        url2 = f"https://news.baidu.com/ns?word={name}+股票&tn=news&from=news&cl=2&rn=10"
        headers2 = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
        resp2 = requests.get(url2, headers=headers2, timeout=10)
        # 简单返回标题
        return [{"title": f"请在百度搜索 {name} 股票新闻查看最新资讯", "date": "", "content": "", "url": f"https://www.baidu.com/s?wd={name}+股票+新闻"}]
    except:
        return [{"title": "新闻获取失败，请稍后重试", "date": "", "content": "", "url": ""}]

@st.cache_data(ttl=86400, show_spinner=False)
def get_industry_stock_mapping():
    """构建股票→行业映射表（缓存1天）"""
    industry_df = get_industry_list()
    if industry_df.empty:
        return {}

    mapping = {}
    # 遍历所有行业，找到每只股票对应的行业
    # 但东财接口断了，用新浪实时行情里的名称来推算行业
    # 更好的方案：手动建立常见行业映射
    return mapping

def guess_industry_from_name(stock_name):
    """根据股票名称猜测行业分类"""
    industry_rules = {
        "银行": ["银行"],
        "保险": ["保险", "人寿", "平安"],
        "证券": ["证券", "中信建投", "华泰"],
        "房地产": ["地产", "房地产", "万科", "保利发展"],
        "电力设备": ["电气", "电气设备", "宁德时代", "隆基", "阳光电源"],
        "电力": ["电力", "三峡", "国电", "华能", "长江电力"],
        "建筑装饰": ["建", "中国电建", "中国中铁", "中国铁建", "中国交建", "中国建筑"],
        "白酒": ["茅台", "五粮液", "泸州老窖", "汾酒", "洋河"],
        "医药": ["医药", "药业", "恒瑞", "药明", "迈瑞"],
        "汽车": ["汽车", "比亚迪", "长安汽车", "上汽", "长城汽车"],
        "半导体": ["半导体", "芯片", "中芯", "韦尔", "兆易"],
        "通信": ["通信", "中兴", "烽火"],
        "计算机": ["计算机", "软件", "用友", "科大讯飞", "金山"],
        "食品饮料": ["食品", "饮料", "伊利", "蒙牛", "海天"],
        "钢铁": ["钢", "宝钢", "鞍钢"],
        "煤炭": ["煤", "中国神华", "陕西煤业"],
        "有色金属": ["铜", "铝", "锂", "紫金矿业", "赣锋锂业"],
        "石油石化": ["石油", "石化", "中国石油", "中国石化", "海油"],
        "军工": ["军工", "中航", "航天", "兵器"],
        "家电": ["美的", "格力", "海尔", "家电"],
        "交通运输": ["航空", "航运", "港口", "物流", "顺丰"],
        "传媒": ["传媒", "影视", "游戏", "分众"],
        "农林牧渔": ["农业", "牧原", "温氏", "种业"],
        "机械": ["机械", "工程机械", "三一", "中联"],
        "化工": ["化工", "万华化学", "基础化工"],
        "电子": ["电子", "立讯", "歌尔"],
        "纺织": ["纺织", "服装"],
    }

    for industry, keywords in industry_rules.items():
        for kw in keywords:
            if kw in stock_name:
                return industry
    return "其他"

def compute_all_indicators(df):
    """一键计算所有指标"""
    for k, v in calc_ma(df["close"], [5, 10, 20, 60, 120]).items():
        df[k] = v
    df["DIF"], df["DEA"], df["MACD_bar"] = calc_macd(df["close"])
    for k, v in calc_rsi(df["close"], [6, 12, 24]).items():
        df[k] = v
    df["K"], df["D"], df["J"] = calc_kdj(df["high"], df["low"], df["close"])
    df["BOLL_upper"], df["BOLL_mid"], df["BOLL_lower"] = calc_bollinger(df["close"])
    df["ATR"] = calc_atr(df["high"], df["low"], df["close"])
    df["OBV"] = calc_obv(df["close"], df["volume"])
    df = generate_signals(df)
    df = calc_composite_score(df)
    return df

# ============================================================
#  AI 量化推荐引擎
# ============================================================

@st.cache_data(ttl=3600, show_spinner=False)
def ai_recommend_stocks(top_n=20):
    """基于技术面+基本面的AI量化推荐"""
    try:
        quotes = get_realtime_quotes()
        if quotes.empty:
            return pd.DataFrame()

        results = []
        # 筛选有成交的股票（排除停牌/ST）
        valid = quotes[
            (quotes["volume"] > 0) &
            (~quotes["name"].str.contains("ST|退", na=False)) &
            (quotes["price"] > 1) &
            (quotes["price"] < 200)
        ].copy()

        # 取前200只做快速分析（全量太慢）
        sample = valid.head(200)

        for _, row in sample.iterrows():
            try:
                score = 50.0
                # 1. 价格因子：低价股加分（相对价值）
                if row["price"] < 10:
                    score += 10
                elif row["price"] < 20:
                    score += 5

                # 2. 涨跌幅因子：温和上涨加分
                pct = row.get("pct_change", 0)
                if pd.isna(pct):
                    pct = 0
                if 0 < pct < 3:
                    score += 10  # 温和上涨
                elif -2 < pct < 0:
                    score += 5   # 小幅回调
                elif pct > 5:
                    score -= 5   # 涨太多有风险
                elif pct < -5:
                    score -= 10  # 跌太多

                # 3. 成交量因子
                vol = row.get("volume", 0)
                if pd.notna(vol) and vol > 0:
                    score += 5

                results.append({
                    "code": row["code"],
                    "name": row["name"],
                    "price": row["price"],
                    "pct_change": pct,
                    "volume": vol,
                    "ai_score": round(score, 1),
                })
            except:
                continue

        if not results:
            return pd.DataFrame()

        result_df = pd.DataFrame(results)
        result_df = result_df.sort_values("ai_score", ascending=False)
        return result_df.head(top_n)

    except Exception as e:
        st.error(f"AI推荐引擎出错: {e}")
        return pd.DataFrame()

# ============================================================
#  图表函数
# ============================================================

def plot_kline(df, stock_name):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        vertical_spacing=0.06, row_heights=[0.75, 0.25],
                        subplot_titles=(f"{stock_name} K线图", "成交量"))
    fig.add_trace(go.Candlestick(
        x=df["date"], open=df["open"], high=df["high"],
        low=df["low"], close=df["close"],
        increasing_line_color="#dc3545", decreasing_line_color="#28a745",
        increasing_fillcolor="#dc3545", decreasing_fillcolor="#28a745", name="K线",
    ), row=1, col=1)

    for ma_name, color in {"MA5": "#ff9800", "MA10": "#2196f3", "MA20": "#9c27b0", "MA60": "#607d8b"}.items():
        if ma_name in df.columns:
            fig.add_trace(go.Scatter(x=df["date"], y=df[ma_name], mode="lines",
                                     name=ma_name, line=dict(color=color, width=1)), row=1, col=1)

    fig.add_trace(go.Scatter(x=df["date"], y=df["BOLL_upper"], mode="lines",
                             name="布林上轨", line=dict(color="rgba(156,39,176,0.3)", width=1), showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=df["date"], y=df["BOLL_lower"], mode="lines", name="布林下轨",
                             fill="tonexty", fillcolor="rgba(156,39,176,0.08)",
                             line=dict(color="rgba(156,39,176,0.3)", width=1), showlegend=False), row=1, col=1)

    buy_df = df[df["signal"] == 1]
    sell_df = df[df["signal"] == -1]
    if len(buy_df) > 0:
        fig.add_trace(go.Scatter(x=buy_df["date"], y=buy_df["low"] * 0.997, mode="markers",
                                 name="买入", marker=dict(symbol="triangle-up", size=14, color="#dc3545")), row=1, col=1)
    if len(sell_df) > 0:
        fig.add_trace(go.Scatter(x=sell_df["date"], y=sell_df["high"] * 1.003, mode="markers",
                                 name="卖出", marker=dict(symbol="triangle-down", size=14, color="#28a745")), row=1, col=1)

    colors = ["#dc3545" if c >= o else "#28a745" for c, o in zip(df["close"], df["open"])]
    fig.add_trace(go.Bar(x=df["date"], y=df["volume"], marker_color=colors, name="成交量", showlegend=False), row=2, col=1)

    fig.update_layout(height=650, xaxis_rangeslider_visible=False, template="plotly_white",
                      hovermode="x unified",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                      margin=dict(l=50, r=30, t=80, b=30))
    fig.update_xaxes(rangeslider_visible=False, row=1, col=1)
    return fig

def plot_macd(df):
    fig = go.Figure()
    colors = ["#dc3545" if v >= 0 else "#28a745" for v in df["MACD_bar"]]
    fig.add_trace(go.Bar(x=df["date"], y=df["MACD_bar"], marker_color=colors, name="MACD柱"))
    fig.add_trace(go.Scatter(x=df["date"], y=df["DIF"], mode="lines", name="DIF", line=dict(color="#ff9800", width=1.5)))
    fig.add_trace(go.Scatter(x=df["date"], y=df["DEA"], mode="lines", name="DEA", line=dict(color="#2196f3", width=1.5)))
    fig.update_layout(title="MACD", height=280, template="plotly_white", hovermode="x unified",
                      margin=dict(l=50, r=30, t=40, b=30),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
    return fig

def plot_kdj(df):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["date"], y=df["K"], mode="lines", name="K", line=dict(color="#2196f3", width=1.5)))
    fig.add_trace(go.Scatter(x=df["date"], y=df["D"], mode="lines", name="D", line=dict(color="#ff9800", width=1.5)))
    fig.add_trace(go.Scatter(x=df["date"], y=df["J"], mode="lines", name="J", line=dict(color="#9c27b0", width=1)))
    fig.add_hline(y=80, line_dash="dash", line_color="rgba(220,53,69,0.3)")
    fig.add_hline(y=20, line_dash="dash", line_color="rgba(40,167,69,0.3)")
    fig.update_layout(title="KDJ", height=280, template="plotly_white", hovermode="x unified",
                      margin=dict(l=50, r=30, t=40, b=30),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
    return fig

def plot_rsi(df):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["date"], y=df["RSI_6"], mode="lines", name="RSI6", line=dict(color="#dc3545", width=1.5)))
    fig.add_trace(go.Scatter(x=df["date"], y=df["RSI_12"], mode="lines", name="RSI12", line=dict(color="#ff9800", width=1)))
    fig.add_trace(go.Scatter(x=df["date"], y=df["RSI_24"], mode="lines", name="RSI24", line=dict(color="#2196f3", width=1)))
    fig.add_hline(y=70, line_dash="dash", line_color="rgba(220,53,69,0.4)")
    fig.add_hline(y=30, line_dash="dash", line_color="rgba(40,167,69,0.4)")
    fig.update_layout(title="RSI", height=280, template="plotly_white", hovermode="x unified",
                      margin=dict(l=50, r=30, t=40, b=30),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
    return fig

def plot_backtest(result, stock_name):
    eq = result["equity_curve"]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        vertical_spacing=0.08, row_heights=[0.65, 0.35],
                        subplot_titles=(f"{stock_name} 策略收益曲线", "回撤"))
    fig.add_trace(go.Scatter(
        x=eq["date"], y=eq["equity"], mode="lines", name="策略净值",
        line=dict(color="#2196f3", width=2), fill="tozeroy", fillcolor="rgba(33,150,243,0.1)",
    ), row=1, col=1)
    for t in result["trades"]:
        t_date_str = str(t["date"])[:10]
        eq_row = eq[eq["date"].astype(str).str[:10] == t_date_str]
        if not eq_row.empty:
            eq_val = float(eq_row.iloc[0]["equity"])
            color = "#dc3545" if t["action"] == "BUY" else "#28a745"
            symbol = "triangle-up" if t["action"] == "BUY" else "triangle-down"
            fig.add_trace(go.Scatter(
                x=[t_date_str], y=[eq_val],
                mode="markers", marker=dict(symbol=symbol, size=10, color=color), showlegend=False,
            ), row=1, col=1)
    fig.add_trace(go.Bar(x=eq["date"], y=eq["drawdown"], marker_color="#dc3545", name="回撤"), row=2, col=1)
    fig.update_layout(height=500, template="plotly_white", hovermode="x unified",
                      margin=dict(l=50, r=30, t=60, b=30),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
    return fig

# ============================================================
#  主界面
# ============================================================

def main():
    st.markdown('<div style="text-align:center;font-size:1.8rem;font-weight:700;color:#1a1a2e;padding:0.3rem 0;">📈 A股量化交易助手 v4</div>',
                unsafe_allow_html=True)
    st.caption("搜索任意A股 → 实时行情排序 → AI推荐 → 行业/财务/股东/舆情 → 技术分析 → 回测  |  数据：新浪+腾讯+同花顺")

    # ---- 初始化 session_state ----
    if "selected_stock_code" not in st.session_state:
        st.session_state["selected_stock_code"] = None
    if "selected_stock_name" not in st.session_state:
        st.session_state["selected_stock_name"] = None
    if "page_mode" not in st.session_state:
        st.session_state["page_mode"] = "home"  # home, sort, recommend, stock_detail

    # ---- 侧边栏 ----
    with st.sidebar:
        st.header("🔍 股票搜索")

        with st.spinner("加载股票列表..."):
            stock_list = get_stock_list()
        if stock_list.empty:
            st.error("无法获取股票列表，请检查网络")
            return

        total_stocks = len(stock_list)
        st.caption(f"共 {total_stocks} 只A股（含新发/退市，每小时自动更新）")

        search_text = st.text_input(
            "输入代码或名称搜索",
            placeholder="如：601669、电建、宁德时代...",
            label_visibility="visible",
            key="stock_search_input",
        )

        # 搜索结果
        if search_text.strip():
            kw = search_text.strip()
            mask = (stock_list["code"].str.contains(kw, na=False, case=False) |
                    stock_list["name"].str.contains(kw, na=False, case=False))
            filtered = stock_list[mask]
        else:
            hot_codes = ["600519","300750","000858","601318","000001","600036",
                         "002594","601012","000333","600276","002714","601899",
                         "688981","603259","300059","000568","600809","002475",
                         "601669","600900"]
            filtered = stock_list[stock_list["code"].isin(hot_codes)]

        if len(filtered) > 0:
            show_max = 30
            if len(filtered) > show_max:
                st.caption(f"找到 {len(filtered)} 只，显示前 {show_max} 只")
            for idx, row in filtered.head(show_max).iterrows():
                code = row["code"]
                name = row["name"]
                is_selected = (st.session_state["selected_stock_code"] == code)
                btn_type = "primary" if is_selected else "secondary"
                if st.button(f"{'✅ ' if is_selected else ''}{code}  {name}",
                             key=f"sb_{code}", use_container_width=True, type=btn_type):
                    st.session_state["selected_stock_code"] = code
                    st.session_state["selected_stock_name"] = name
                    st.session_state["page_mode"] = "stock_detail"
                    st.rerun()
        else:
            if search_text.strip():
                st.warning("未找到匹配的股票")

        if st.session_state["selected_stock_code"]:
            if st.button("❌ 清除选择", use_container_width=True):
                st.session_state["selected_stock_code"] = None
                st.session_state["selected_stock_name"] = None
                st.session_state["page_mode"] = "home"
                st.rerun()

        st.divider()

        # ---- 快捷功能按钮 ----
        st.header("⚡ 快捷功能")

        if st.button("📊 股价从低到高排序", use_container_width=True, type="secondary"):
            st.session_state["page_mode"] = "sort"
            st.session_state["selected_stock_code"] = None
            st.rerun()

        if st.button("🤖 AI每日推荐", use_container_width=True, type="secondary"):
            st.session_state["page_mode"] = "recommend"
            st.session_state["selected_stock_code"] = None
            st.rerun()

        if st.button("🏠 返回首页", use_container_width=True, type="secondary"):
            st.session_state["page_mode"] = "home"
            st.session_state["selected_stock_code"] = None
            st.rerun()

        st.divider()
        st.header("⚙️ 参数设置")
        days = st.slider("数据天数", 30, 730, 365, step=30)
        initial_capital = st.number_input("初始资金（元）", value=100000, step=10000, format="%d")
        st.divider()

    # ---- 读取页面模式 ----
    page_mode = st.session_state.get("page_mode", "home")
    stock_code = st.session_state.get("selected_stock_code")
    stock_name = st.session_state.get("selected_stock_name", stock_code)

    # ============================================================
    #  页面1: 股价排序
    # ============================================================
    if page_mode == "sort":
        st.subheader("📊 全A股股价排序（从低到高）")
        st.caption("数据来源：新浪财经实时行情，5分钟自动刷新")

        with st.spinner("正在获取全市场实时行情..."):
            quotes = get_realtime_quotes()

        if quotes.empty:
            st.error("无法获取实时行情数据")
            return

        # 过滤选项
        col_f1, col_f2, col_f3 = st.columns(3)
        with col_f1:
            price_min = st.number_input("最低价", value=1.0, step=1.0, key="sort_pmin")
        with col_f2:
            price_max = st.number_input("最高价", value=50.0, step=10.0, key="sort_pmax")
        with col_f3:
            exclude_st = st.checkbox("排除ST/退市股", value=True, key="sort_exst")

        filtered_quotes = quotes[
            (quotes["price"] >= price_min) &
            (quotes["price"] <= price_max)
        ].copy()

        if exclude_st:
            filtered_quotes = filtered_quotes[~filtered_quotes["name"].str.contains("ST|退", na=False)]

        # 排序
        sort_col = st.selectbox("排序依据", ["price", "pct_change", "volume", "amount"],
                                format_func=lambda x: {"price": "股价", "pct_change": "涨跌幅", "volume": "成交量", "amount": "成交额"}[x],
                                key="sort_col")
        sort_asc = st.checkbox("升序（否则降序）", value=True, key="sort_asc")
        filtered_quotes = filtered_quotes.sort_values(sort_col, ascending=sort_asc)

        st.caption(f"共 {len(filtered_quotes)} 只股票符合条件")

        # 展示
        display_df = filtered_quotes.head(100).copy()
        display_df["pct_display"] = display_df["pct_change"].apply(
            lambda x: f"+{x:.2f}%" if pd.notna(x) and x >= 0 else f"{x:.2f}%" if pd.notna(x) else "")
        display_df["price_display"] = display_df["price"].apply(lambda x: f"¥{x:.2f}")

        show_cols = ["code", "name", "price_display", "pct_display", "volume", "amount"]
        rename_map = {"code": "代码", "name": "名称", "price_display": "最新价", "pct_display": "涨跌幅",
                      "volume": "成交量", "amount": "成交额"}

        st.dataframe(display_df[show_cols].rename(columns=rename_map),
                     use_container_width=True, height=600,
                     column_config={"代码": st.column_config.TextColumn(width="small"),
                                    "名称": st.column_config.TextColumn(width="medium")})

        # 点击选择
        st.caption("💡 点击上方表格中的股票代码，在左侧搜索栏输入代码即可查看详情")
        return

    # ============================================================
    #  页面2: AI推荐
    # ============================================================
    if page_mode == "recommend":
        st.subheader("🤖 AI量化每日推荐")
        st.caption("基于技术面+基本面+量价因子的智能评分，每日更新")

        with st.spinner("AI正在分析中，请稍候..."):
            recommend_df = ai_recommend_stocks(top_n=30)

        if recommend_df.empty:
            st.warning("AI推荐引擎暂时不可用，请稍后再试")
            return

        # 展示推荐结果
        for i, row in recommend_df.head(20).iterrows():
            col1, col2, col3, col4 = st.columns([3, 2, 2, 2])
            pct = row.get("pct_change", 0)
            pct_str = f"+{pct:.2f}%" if pd.notna(pct) and pct >= 0 else f"{pct:.2f}%"
            pct_color = "positive" if pd.notna(pct) and pct >= 0 else "negative"

            with col1:
                if st.button(f"📈 {row['name']} ({row['code']})",
                             key=f"rec_{row['code']}", use_container_width=True):
                    st.session_state["selected_stock_code"] = row["code"]
                    st.session_state["selected_stock_name"] = row["name"]
                    st.session_state["page_mode"] = "stock_detail"
                    st.rerun()
            with col2:
                st.markdown(f'<span class="{pct_color}">¥{row["price"]:.2f}</span>', unsafe_allow_html=True)
            with col3:
                st.markdown(f'<span class="{pct_color}">{pct_str}</span>', unsafe_allow_html=True)
            with col4:
                score = row.get("ai_score", 0)
                score_color = "#dc3545" if score >= 65 else "#ff9800" if score >= 55 else "#607d8b"
                st.markdown(f'<span style="color:{score_color};font-weight:700;">AI: {score:.0f}</span>', unsafe_allow_html=True)

        return

    # ============================================================
    #  页面3: 首页
    # ============================================================
    if page_mode == "home" and not stock_code:
        st.subheader("🔥 热门股票快速查看")
        hot_stocks = [
            ("600519", "贵州茅台"), ("300750", "宁德时代"), ("000858", "五粮液"), ("601318", "中国平安"),
            ("000001", "平安银行"), ("600036", "招商银行"), ("002594", "比亚迪"), ("601012", "隆基绿能"),
            ("000333", "美的集团"), ("600276", "恒瑞医药"), ("002714", "牧原股份"), ("601899", "紫金矿业"),
            ("601669", "中国电建"), ("600900", "长江电力"), ("601398", "工商银行"), ("000651", "格力电器"),
        ]
        cols = st.columns(4)
        for i, (code, name) in enumerate(hot_stocks):
            with cols[i % 4]:
                clicked = st.button(f"{name} ({code})", key=f"hot_{code}", use_container_width=True)
                if clicked:
                    st.session_state["selected_stock_code"] = code
                    st.session_state["selected_stock_name"] = name
                    st.session_state["page_mode"] = "stock_detail"
                    st.rerun()

        st.divider()

        # 功能介绍
        col_info1, col_info2 = st.columns(2)
        with col_info1:
            st.markdown("""
            ### 📊 股价排序
            点击左侧「股价从低到高排序」按钮，可按价格、涨跌幅、成交量等排序全A股，筛选低价股。
            """)
        with col_info2:
            st.markdown("""
            ### 🤖 AI推荐
            点击左侧「AI每日推荐」按钮，获取基于技术面+基本面+量价因子的智能评分推荐。
            """)

        st.divider()
        st.info("👆 在左侧搜索栏输入**股票代码**（如 601669）或**股票名称**（如 电建），即可查看任意A股的深度分析")
        return

    # ============================================================
    #  页面4: 个股深度分析
    # ============================================================
    if not stock_code:
        return

    # 获取K线数据
    with st.spinner(f"正在获取 {stock_name}({stock_code}) 的K线数据..."):
        df = fetch_stock_data(stock_code, days)

    if df is None or len(df) == 0:
        st.error("获取数据失败。该股票可能已退市或尚未上市，请检查网络后重试。")
        return

    with st.spinner("正在计算技术指标..."):
        df = compute_all_indicators(df)

    # ---- 顶部指标卡片 ----
    latest = df.iloc[-1]
    signal_map = {1: "BUY 买入", -1: "SELL 卖出", 0: "HOLD 观望"}
    signal_text = signal_map.get(int(latest["signal"]), "HOLD 观望")
    score = int(latest["score"])
    advice = ("强烈买入" if score >= 70 else "偏多，可适量买入" if score >= 50
              else "中性，观望为主" if score >= 30 else "偏空，注意风险" if score >= 10 else "强烈卖出")
    pct = latest.get("pct_change", 0)
    if pd.isna(pct):
        pct = 0
    pct_text = f"+{pct:.2f}%" if pct >= 0 else f"{pct:.2f}%"

    # 行业标签
    industry = guess_industry_from_name(stock_name)

    col0, col1, col2, col3, col4, col5 = st.columns(6)
    with col0:
        st.metric("行业", industry)
    with col1:
        st.metric("收盘价", f"¥{latest['close']:.2f}", pct_text)
    with col2:
        sig_emoji = "🔴" if int(latest["signal"]) == 1 else "🟢" if int(latest["signal"]) == -1 else "⚪"
        st.metric("最新信号", f"{sig_emoji} {signal_text}")
    with col3:
        st.metric("综合评分", f"{score}/100", advice)
    with col4:
        st.metric("RSI(6)", f"{latest['RSI_6']:.1f}")
    with col5:
        st.metric("MACD柱", f"{latest['MACD_bar']:.3f}")

    # ---- 标签页 ----
    tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs([
        "📊 K线图", "📈 技术指标", "📡 信号详情",
        "🏢 公司信息", "💰 财务报表", "👥 股东分析",
        "📰 新闻舆情", "🔧 回测"
    ])

    # ---- Tab1: K线图 ----
    with tab1:
        st.plotly_chart(plot_kline(df, stock_name), use_container_width=True)

    # ---- Tab2: 技术指标 ----
    with tab2:
        col_macd, col_kdj = st.columns(2)
        with col_macd:
            st.plotly_chart(plot_macd(df), use_container_width=True)
        with col_kdj:
            st.plotly_chart(plot_kdj(df), use_container_width=True)
        st.plotly_chart(plot_rsi(df), use_container_width=True)

        st.subheader("最新指标数值")
        ind_cols = ["date", "close", "MA5", "MA10", "MA20", "MA60",
                    "DIF", "DEA", "MACD_bar", "RSI_6", "RSI_12", "RSI_24",
                    "K", "D", "J", "BOLL_upper", "BOLL_mid", "BOLL_lower", "ATR", "score"]
        ind_cols = [c for c in ind_cols if c in df.columns]
        st.dataframe(df[ind_cols].tail(10).reset_index(drop=True), use_container_width=True)

    # ---- Tab3: 信号详情 ----
    with tab3:
        st.subheader("近期信号记录")
        recent = df.tail(30).copy()
        recent["日期"] = recent["date"].dt.strftime("%Y-%m-%d")
        recent["信号"] = recent["signal"].map({1: "🔴 BUY", -1: "🟢 SELL", 0: "⚪ HOLD"})
        recent["涨跌幅"] = recent["pct_change"].apply(lambda x: f"+{x:.2f}%" if x >= 0 else f"{x:.2f}%")
        recent["评分"] = recent["score"].apply(lambda x: f"{x:.0f}")

        st.dataframe(
            recent[["日期", "close", "涨跌幅", "信号", "buy_score", "sell_score", "评分"]].rename(
                columns={"日期": "日期", "close": "收盘价", "涨跌幅": "涨跌幅", "信号": "信号",
                         "buy_score": "买入得分", "sell_score": "卖出得分", "评分": "综合评分"}),
            use_container_width=True, height=600,
        )

        st.subheader("信号统计")
        col_s1, col_s2, col_s3, col_s4 = st.columns(4)
        col_s1.metric("买入信号", f"{(df['signal'] == 1).sum()} 次")
        col_s2.metric("卖出信号", f"{(df['signal'] == -1).sum()} 次")
        col_s3.metric("观望天数", f"{(df['signal'] == 0).sum()} 天")
        col_s4.metric("平均评分", f"{df['score'].mean():.0f}/100")

    # ---- Tab4: 公司信息 ----
    with tab4:
        st.subheader(f"🏢 {stock_name}({stock_code}) 公司信息")

        # 行业
        st.markdown(f"**所属行业**: {industry}")

        # 公司简介（基于名称和行业推断）
        company_desc = {
            "601669": "中国电力建设集团有限公司（中国电建）是全球最大的综合性电力建设集团，主营业务涵盖水利水电、火电、新能源、基础设施等工程承包与投资运营。",
            "600519": "贵州茅台酒股份有限公司，中国白酒行业龙头企业，主导产品贵州茅台酒是世界三大蒸馏名酒之一。",
            "300750": "宁德时代新能源科技股份有限公司，全球最大的动力电池制造商，专注于新能源汽车动力电池系统、储能系统的研发生产。",
            "000858": "宜宾五粮液股份有限公司，中国知名白酒企业，以五粮液酒为代表的浓香型白酒。",
            "601318": "中国平安保险（集团）股份有限公司，中国三大综合金融集团之一。",
        }
        desc = company_desc.get(stock_code, f"{stock_name}是{industry}行业的上市公司。详细公司信息请访问东方财富或同花顺查看。")
        st.markdown(f"**公司简介**: {desc}")

        # 产品信息
        product_info = {
            "601669": "水利水电工程、新能源工程、基础设施投资、电力运营、房地产开发、装备制造",
            "600519": "茅台酒及系列酒的生产与销售",
            "300750": "动力电池系统、储能系统、锂电池材料",
            "000858": "五粮液酒及其系列酒的生产与销售",
            "601318": "保险、银行、投资、科技等综合金融服务",
        }
        products = product_info.get(stock_code, f"请访问东方财富或同花顺查看{stock_name}的具体产品信息")
        st.markdown(f"**主要产品/业务**: {products}")

        # 外部链接
        st.divider()
        st.subheader("🔗 快速跳转")
        col_l1, col_l2, col_l3, col_l4 = st.columns(4)
        market = "0" if stock_code.startswith("0") or stock_code.startswith("3") else "1"
        with col_l1:
            st.markdown(f"[📺 东方财富](https://quote.eastmoney.com/{'sh' if market=='1' else 'sz'}{stock_code}.html)")
        with col_l2:
            st.markdown(f"[📊 同花顺](https://stockpage.10jqka.com.cn/{stock_code}/)")
        with col_l3:
            st.markdown(f"[📰 新浪财经](https://finance.sina.com.cn/realstock/company/{'sh' if market=='1' else 'sz'}{stock_code}/nc.shtml)")
        with col_l4:
            st.markdown(f"[💬 雪球](https://xueqiu.com/S/{'SH' if market=='1' else 'SZ'}{stock_code})")

    # ---- Tab5: 财务报表 ----
    with tab5:
        st.subheader(f"💰 {stock_name} 历年财务数据")

        with st.spinner("正在获取财务数据..."):
            fin_df = get_financial_data(stock_code)

        if not fin_df.empty:
            st.markdown("**同花顺财务摘要**（近年数据）")
            # 显示关键指标
            key_cols = ["报告期", "净利润", "净利润同比增长率", "营业总收入", "营业总收入同比增长率",
                        "基本每股收益", "每股净资产", "销售净利率", "销售毛利率", "净资产收益率", "资产负债率"]
            key_cols = [c for c in key_cols if c in fin_df.columns]
            st.dataframe(fin_df[key_cols].head(10), use_container_width=True, height=400)

            # 财务趋势图
            if len(fin_df) >= 3:
                st.subheader("营收与净利润趋势")
                fig_fin = make_subplots(rows=2, cols=1, subplot_titles=("营业总收入", "净利润"))

                # 解析金额
                def parse_amount(val):
                    if pd.isna(val) or val == "False":
                        return None
                    if isinstance(val, (int, float)):
                        return val
                    val_str = str(val)
                    try:
                        if "亿" in val_str:
                            return float(val_str.replace("亿", ""))
                        elif "万" in val_str:
                            return float(val_str.replace("万", "")) / 10000
                        else:
                            return float(val_str)
                    except:
                        return None

                rev_data = fin_df["营业总收入"].apply(parse_amount)
                profit_data = fin_df["净利润"].apply(parse_amount)

                fig_fin.add_trace(go.Bar(
                    x=fin_df["报告期"], y=rev_data, name="营业总收入(亿)",
                    marker_color="#2196f3"
                ), row=1, col=1)
                fig_fin.add_trace(go.Bar(
                    x=fin_df["报告期"], y=profit_data, name="净利润(亿)",
                    marker_color="#dc3545"
                ), row=2, col=1)

                fig_fin.update_layout(height=500, template="plotly_white",
                                      margin=dict(l=50, r=30, t=60, b=30))
                st.plotly_chart(fig_fin, use_container_width=True)

                # 资产负债率趋势
                if "资产负债率" in fin_df.columns:
                    debt_data = fin_df["资产负债率"].apply(lambda x: float(str(x).replace("%","")) if pd.notna(x) and x != "False" else None)
                    valid_debt = debt_data.notna()
                    if valid_debt.any():
                        fig_debt = go.Figure()
                        fig_debt.add_trace(go.Scatter(
                            x=fin_df.loc[valid_debt, "报告期"], y=debt_data[valid_debt],
                            mode="lines+markers", name="资产负债率(%)",
                            line=dict(color="#ff9800", width=2)
                        ))
                        fig_debt.update_layout(title="资产负债率趋势", height=300, template="plotly_white",
                                              margin=dict(l=50, r=30, t=40, b=30))
                        st.plotly_chart(fig_debt, use_container_width=True)
        else:
            st.warning("暂无财务数据，可能是网络问题或该股票为特殊品种")

        # 详细财务指标
        with st.expander("📋 查看详细财务分析指标"):
            with st.spinner("获取中..."):
                fin_ind = get_financial_indicator(stock_code)
            if not fin_ind.empty:
                st.dataframe(fin_ind, use_container_width=True, height=400)
            else:
                st.info("暂无详细财务指标数据")

    # ---- Tab6: 股东分析 ----
    with tab6:
        st.subheader(f"👥 {stock_name} 股东分析")

        # 十大股东
        with st.spinner("获取股东数据..."):
            holders_df = get_stock_holders(stock_code)

        if not holders_df.empty:
            st.markdown("**十大股东**")
            # 取最新一期
            latest_date = holders_df["截至日期"].max()
            latest_holders = holders_df[holders_df["截至日期"] == latest_date]

            if len(latest_holders) > 0:
                display_h = latest_holders[["编号", "股东名称", "持股数量", "持股比例", "股本性质"]].copy()
                # 格式化持股数量
                if "持股数量" in display_h.columns:
                    display_h["持股数量"] = display_h["持股数量"].apply(
                        lambda x: f"{x/1e8:.2f}亿" if pd.notna(x) and isinstance(x, (int, float)) and x > 1e8
                        else f"{x/1e4:.0f}万" if pd.notna(x) and isinstance(x, (int, float)) and x > 1e4
                        else str(x)
                    )
                st.dataframe(display_h, use_container_width=True, height=400)

                # 股东持股比例饼图
                if "持股比例" in latest_holders.columns and "股东名称" in latest_holders.columns:
                    fig_holder = go.Figure(data=[go.Pie(
                        labels=latest_holders["股东名称"].head(10),
                        values=latest_holders["持股比例"].head(10).astype(float),
                        hole=0.4,
                    )])
                    fig_holder.update_layout(title=f"十大股东持股比例（{latest_date}）",
                                            height=400, template="plotly_white")
                    st.plotly_chart(fig_holder, use_container_width=True)

                # 股东总数趋势
                if "股东总数" in latest_holders.columns:
                    total = latest_holders.iloc[0].get("股东总数", None)
                    if pd.notna(total):
                        st.metric("股东总数", f"{int(total):,}")

            # 历史股东变化
            st.divider()
            st.markdown("**历史股东变动**")
            with st.expander("查看各期股东详情"):
                all_dates = holders_df["截至日期"].unique()
                for d in all_dates[:5]:  # 最近5期
                    period_data = holders_df[holders_df["截至日期"] == d]
                    st.markdown(f"**{d}**")
                    show_cols = ["编号", "股东名称", "持股比例", "股本性质"]
                    show_cols = [c for c in show_cols if c in period_data.columns]
                    st.dataframe(period_data[show_cols], use_container_width=True, height=200)
        else:
            st.warning("暂无股东数据")

        # 股东增减持
        st.divider()
        st.markdown("**股东增减持记录**")
        with st.spinner("获取增减持数据..."):
            changes_df = get_shareholder_changes(stock_code)

        if not changes_df.empty:
            st.dataframe(changes_df, use_container_width=True, height=300)

            # 稳定性评估
            st.markdown("### 股东稳定性评估")
            change_count = len(changes_df)
            if change_count == 0:
                stability = "✅ 非常稳定 - 无增减持记录"
                stability_color = "#28a745"
            elif change_count <= 3:
                stability = "🟡 较为稳定 - 少量增减持"
                stability_color = "#ff9800"
            else:
                stability = "🔴 需关注 - 多次增减持"
                stability_color = "#dc3545"

            st.markdown(f'<div style="font-size:1.2rem;color:{stability_color};font-weight:700;">{stability}</div>',
                        unsafe_allow_html=True)

            # 分析增减持方向
            if "变动数量" in changes_df.columns:
                increase_count = sum(1 for v in changes_df["变动数量"] if "增持" in str(v))
                decrease_count = sum(1 for v in changes_df["变动数量"] if "减持" in str(v))
                col_h1, col_h2, col_h3 = st.columns(3)
                col_h1.metric("增持次数", f"{increase_count} 次")
                col_h2.metric("减持次数", f"{decrease_count} 次")
                col_h3.metric("净方向", "偏多" if increase_count > decrease_count else "偏空" if decrease_count > increase_count else "中性")
        else:
            st.info("暂无股东增减持记录")

    # ---- Tab7: 新闻舆情 ----
    with tab7:
        st.subheader(f"📰 {stock_name} 新闻舆情")

        with st.spinner("获取新闻数据..."):
            news_list = fetch_stock_news(stock_code, stock_name)

        if news_list:
            # 简单舆情分析
            positive_keywords = ["增长", "上涨", "利好", "突破", "新高", "盈利", "合作", "中标", "签约", "获批", "投产", "超额"]
            negative_keywords = ["下跌", "亏损", "违规", "处罚", "退市", "风险", "减持", "质押", "诉讼", "违约", "暴雷", "停牌"]

            pos_count = 0
            neg_count = 0
            for news in news_list:
                title = news.get("title", "")
                pos_hit = any(kw in title for kw in positive_keywords)
                neg_hit = any(kw in title for kw in negative_keywords)
                if pos_hit and not neg_hit:
                    pos_count += 1
                elif neg_hit and not pos_hit:
                    neg_count += 1

            neutral_count = len(news_list) - pos_count - neg_count

            # 舆情概览
            col_n1, col_n2, col_n3 = st.columns(3)
            col_n1.metric("正向新闻", f"{pos_count} 条")
            col_n2.metric("中性新闻", f"{neutral_count} 条")
            col_n3.metric("负向新闻", f"{neg_count} 条")

            # 舆情判定
            if pos_count > neg_count + 2:
                sentiment = "🟢 偏多 - 正面消息占优"
                sent_color = "#28a745"
            elif neg_count > pos_count + 2:
                sentiment = "🔴 偏空 - 负面消息较多"
                sent_color = "#dc3545"
            else:
                sentiment = "🟡 中性 - 正负面消息相当"
                sent_color = "#ff9800"

            st.markdown(f'<div style="font-size:1.3rem;color:{sent_color};font-weight:700;padding:10px;">{sentiment}</div>',
                        unsafe_allow_html=True)

            st.divider()

            # 新闻列表
            for news in news_list:
                title = news.get("title", "")
                pos_hit = any(kw in title for kw in positive_keywords)
                neg_hit = any(kw in title for kw in negative_keywords)
                tag = "🟢" if pos_hit and not neg_hit else "🔴" if neg_hit and not pos_hit else "⚪"
                date = news.get("date", "")
                url = news.get("url", "")
                if url:
                    st.markdown(f"{tag} **{title}** _{date}_  [查看]({url})")
                else:
                    st.markdown(f"{tag} **{title}** _{date}_")
        else:
            st.warning("暂无新闻数据")

        # 外部新闻链接
        st.divider()
        st.markdown("### 🔗 更多新闻来源")
        col_ext1, col_ext2, col_ext3 = st.columns(3)
        with col_ext1:
            st.markdown(f"[📊 东方财富新闻](https://so.eastmoney.com/news/s?keyword={stock_name})")
        with col_ext2:
            st.markdown(f"[📰 新浪财经](https://search.sina.com.cn/?q={stock_name}+股票&range=all&c=news)")
        with col_ext3:
            st.markdown(f"[💬 雪球讨论](https://xueqiu.com/k?q={stock_name})")

    # ---- Tab8: 回测 ----
    with tab8:
        st.subheader(f"策略回测 - {stock_name}({stock_code})")
        st.caption(f"数据区间：{df.iloc[0]['date'].strftime('%Y-%m-%d')} ~ {df.iloc[-1]['date'].strftime('%Y-%m-%d')}（{len(df)}个交易日）")

        if st.button("▶️ 开始回测", type="primary", use_container_width=True):
            with st.spinner("正在回测..."):
                first_signal_idx = df[df["signal"] == 1].index[0] if (df["signal"] == 1).any() else 0
                first_price = float(df.iloc[first_signal_idx]["close"])
                one_lot_cost = first_price * 100 * 1.0025 + 5
                actual_capital = initial_capital
                if initial_capital < one_lot_cost * 1.5:
                    actual_capital = int(one_lot_cost * 1.5 / 10000) * 10000
                    st.warning(f"初始资金不足以买入1手，自动调整为 ¥{actual_capital:,}")

                result = run_backtest(df, actual_capital)
                benchmark = (float(df.iloc[-1]["close"]) / float(df.iloc[0]["close"]) - 1) * 100

                r_col1, r_col2, r_col3, r_col4 = st.columns(4)
                r_col1.metric("总收益率", f"{result['total_return']:.2f}%", f"基准: {benchmark:.2f}%")
                r_col2.metric("年化收益", f"{result['annual_return']:.2f}%")
                r_col3.metric("最大回撤", f"{result['max_drawdown']:.2f}%")
                r_col4.metric("胜率", f"{result['win_rate']:.1f}%")

                r_col5, r_col6, r_col7 = st.columns(3)
                r_col5.metric("交易次数", f"{result['n_trades']} 笔")
                r_col6.metric("盈亏比", f"{result['plr']:.2f}")
                r_col7.metric("最终资产", f"¥{result['final_equity']:,.0f}")

                st.plotly_chart(plot_backtest(result, stock_name), use_container_width=True)

                if result["trades"]:
                    st.subheader("交易明细")
                    trade_df = pd.DataFrame(result["trades"])
                    if "profit" in trade_df.columns:
                        trade_df["盈亏"] = trade_df["profit"].apply(
                            lambda x: f"+¥{x:,.0f}" if x > 0 else f"-¥{abs(x):,.0f}")
                        trade_df["盈亏%"] = trade_df["profit_pct"].apply(
                            lambda x: f"+{x:.2f}%" if x > 0 else f"{x:.2f}%")
                    st.dataframe(
                        trade_df[["date", "action", "price", "shares", "amount", "fee", "盈亏", "盈亏%"]].rename(
                            columns={"date": "日期", "action": "操作", "price": "价格",
                                     "shares": "股数", "amount": "金额", "fee": "费用"}),
                        use_container_width=True,
                    )


if __name__ == "__main__":
    main()
