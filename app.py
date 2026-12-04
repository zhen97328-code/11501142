from datetime import datetime, timedelta
import os
import subprocess
import warnings
import xml.etree.ElementTree as ET

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import requests
import yfinance as yf


def setup_chinese_font():
    """設定圖表字型；部署環境若沒有中文字型，仍可正常繪圖。"""
    matplotlib.rcParams["font.sans-serif"] = [
        "Microsoft JhengHei", "Noto Sans CJK TC",
        "Arial Unicode MS", "DejaVu Sans"
    ]
    matplotlib.rcParams["axes.unicode_minus"] = False


def clean_rss_title(raw_title: str) -> str:
  """清理 Google News RSS 標題尾端的媒體來源後綴"""
  if not raw_title:
    return "無標題"
  if " - " in raw_title:
    return raw_title.rsplit(" - ", 1)[0].strip()
  return raw_title.strip()


def fetch_and_summarize_news(stock_code: str, limit: int = 6) -> dict:
  """透過 Google News RSS 抓取新聞，並做基礎多空關鍵字統計"""
  rss_url = (
      f"https://news.google.com/rss/search?q={stock_code}+股票"
      "&hl=zh-TW&gl=TW&ceid=TW:zh-Hant"
  )
  headers = {
      "User-Agent": (
          "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
      )
  }

  positive_keywords = [
      "獲利",
      "營收創高",
      "買超",
      "利多",
      "看好",
      "突破",
      "擴產",
      "漲",
      "大單",
      "創高",
  ]
  negative_keywords = [
      "跌",
      "衰退",
      "利空",
      "賣超",
      "下修",
      "警告",
      "壓力",
      "回檔",
      "虧損",
      "走弱",
  ]

  news_list = []
  pos_count = 0
  neg_count = 0
  error_msg = None

  try:
    response = requests.get(rss_url, headers=headers, timeout=5)
    response.raise_for_status()
    root = ET.fromstring(response.content)

    for item in root.findall(".//item")[:limit]:
      title_elem = item.find("title")
      link_elem = item.find("link")
      pub_date_elem = item.find("pubDate")

      title = clean_rss_title(
          title_elem.text if title_elem is not None else ""
      )
      link = (
          link_elem.text.strip()
          if link_elem is not None and link_elem.text
          else "#"
      )
      pub_date = (
          pub_date_elem.text[:16].strip()
          if pub_date_elem is not None and pub_date_elem.text
          else "近期"
      )

      if any(k in title for k in positive_keywords):
        pos_count += 1
      if any(k in title for k in negative_keywords):
        neg_count += 1

      news_list.append({"title": title, "link": link, "date": pub_date})
  except Exception as e:
    error_msg = str(e)

  if pos_count > neg_count:
    sentiment = "🟢 偏向多方 / 利多居多"
  elif pos_count < neg_count:
    sentiment = "🔴 偏向空方 / 需留意利空"
  else:
    sentiment = "⚖️ 多空交雜 / 訊息中性"

  return {
      "items": news_list,
      "pos_count": pos_count,
      "neg_count": neg_count,
      "sentiment": sentiment,
      "error": error_msg,
  }


def fetch_tw_stock_df(
    stock_code: str, start_date: str
) -> tuple[pd.DataFrame, str | None]:
  """抓取上市 (.TW) 或上櫃 (.TWO) 歷史股價，結束日期加 1 天以涵蓋當日最新資料"""
  clean_code = stock_code.strip().upper()
  end_date = (datetime.today() + timedelta(days=1)).strftime("%Y-%m-%d")

  candidates = (
      [clean_code]
      if (clean_code.endswith(".TW") or clean_code.endswith(".TWO"))
      else [f"{clean_code}.TW", f"{clean_code}.TWO"]
  )

  for symbol in candidates:
    df = yf.Ticker(symbol).history(start=start_date, end=end_date)
    if not df.empty:
      if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
      return df, symbol

  return pd.DataFrame(), None


def compute_technical_analysis(
    df: pd.DataFrame, vol_multiplier: float = 2.0, recent_days: int = 30
) -> dict:
  """計算均線、近一月大買量訊號、動態支撐壓力進場價與停損參考價"""
  data = df.copy()
  data["MA5"] = data["Close"].rolling(window=5).mean()
  data["MA20"] = data["Close"].rolling(window=20).mean()
  data["Vol_MA20"] = data["Volume"].rolling(window=20).mean()

  data["Large_Buy"] = (data["Volume"] > (data["Vol_MA20"] * vol_multiplier)) & (
      data["Close"] > data["Open"]
  )

  cutoff = pd.Timestamp(datetime.today() - timedelta(days=recent_days))
  if data.index.tz is not None:
    cutoff = cutoff.tz_localize(data.index.tz)

  recent_large_buy = data[data["Large_Buy"] & (data.index >= cutoff)]

  latest = data.iloc[-1]
  latest_close = float(latest["Close"])
  latest_open = float(latest["Open"])
  latest_ma5 = (
      float(latest["MA5"]) if pd.notna(latest["MA5"]) else latest_close
  )
  latest_ma20 = (
      float(latest["MA20"]) if pd.notna(latest["MA20"]) else latest_close
  )
  latest_vol = float(latest["Volume"])
  latest_vol_ma20 = (
      float(latest["Vol_MA20"])
      if pd.notna(latest["Vol_MA20"]) and latest["Vol_MA20"] > 0
      else 0.0
  )

  today_vol_ratio = (
      (latest_vol / latest_vol_ma20) if latest_vol_ma20 > 0 else 0.0
  )
  is_today_large_buy = bool(
      latest_vol_ma20 > 0
      and (latest_vol > latest_vol_ma20 * vol_multiplier)
      and (latest_close > latest_open)
  )

  short_trend = "偏多" if latest_close > latest_ma5 else "偏空"
  mid_trend = "多頭排列" if latest_ma5 > latest_ma20 else "空頭排列/盤整"

  if len(data) >= 11:
    prev_10_high = float(data["High"].iloc[-11:-1].max())
    prev_10_low = float(data["Low"].iloc[-11:-1].min())
  else:
    prev_10_high = float(data["High"].max())
    prev_10_low = float(data["Low"].min())

  support_price = round(latest_ma20, 2)
  pullback_price = round(max(prev_10_low, latest_ma20 * 0.98), 2)
  breakout_price = round(max(prev_10_high * 1.005, latest_close * 1.005), 2)

  stop_support = round(latest_ma20 * 0.97, 2)
  stop_pullback = round(min(prev_10_low, latest_ma20) * 0.98, 2)
  stop_breakout = round(max(prev_10_high * 0.98, latest_close * 0.96), 2)

  advice = []
  if latest_close > latest_ma20 and latest_ma5 > latest_ma20:
    advice.append(
        "🚀 技術面偏多：股價處於 20 日均線上方且短期均線向上，多方力道較強。"
    )
  elif latest_close < latest_ma20:
    advice.append(
        "⚠️ 技術面偏弱：股價跌破 20 日均線，短線需注意回檔風險或尋求底部支撐。"
    )
  else:
    advice.append("⚖️ 技術面盤整：目前多空膠著，建議觀望或等待明確突破訊號。")

  if is_today_large_buy:
    advice.append("🔥 盤勢亮點：今日成交量大增且帶紅K，主力資金積極進駐！")

  return {
      "df": data,
      "recent_large_buy": recent_large_buy,
      "latest_date": data.index[-1].strftime("%Y-%m-%d"),
      "latest_close": latest_close,
      "latest_vol": latest_vol,
      "latest_vol_ma20": latest_vol_ma20,
      "today_vol_ratio": today_vol_ratio,
      "is_today_large_buy": is_today_large_buy,
      "short_trend": short_trend,
      "mid_trend": mid_trend,
      "prev_10_high": round(prev_10_high, 2),
      "prev_10_low": round(prev_10_low, 2),
      "support_price": support_price,
      "pullback_price": pullback_price,
      "breakout_price": breakout_price,
      "stop_support": stop_support,
      "stop_pullback": stop_pullback,
      "stop_breakout": stop_breakout,
      "advice": advice,
  }


def plot_stock_chart(
    symbol: str, analysis: dict, vol_multiplier: float = 2.0
) -> None:
  """繪製乾淨的中文技術圖表，僅以紅色三角形標記近一個月大買量訊號"""
  df = analysis["df"]
  recent_large_buy = analysis["recent_large_buy"]

  fig, (ax1, ax2) = plt.subplots(
      2, 1, figsize=(14, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
  )

  ax1.plot(
      df.index,
      df["Close"],
      label="收盤價 (Close)",
      color="black",
      alpha=0.65,
      lw=1.1,
  )
  ax1.plot(
      df.index, df["MA5"], label="5日均線 (MA5)", color="darkorange", lw=1.2
  )
  ax1.plot(
      df.index, df["MA20"], label="20日均線 (MA20)", color="royalblue", lw=1.3
  )

  if not recent_large_buy.empty:
    ax1.scatter(
        recent_large_buy.index,
        recent_large_buy["Close"],
        color="red",
        marker="^",
        s=130,
        label=f"近一月大買量訊號 (>{vol_multiplier}倍均量)",
        zorder=5,
    )

  ax1.set_title(
      f"[{symbol}] 股價技術走勢與近一月大買量標記", fontsize=14, pad=10
  )
  ax1.set_ylabel("股價 (TWD)", fontsize=11)
  ax1.legend(loc="upper left", fontsize=10)
  ax1.grid(True, linestyle="--", alpha=0.4)

  colors = [
      "red" if c > o else "green" for c, o in zip(df["Close"], df["Open"])
  ]
  ax2.bar(
      df.index, df["Volume"] / 1000, color=colors, alpha=0.4, label="成交量 (千張)"
  )
  ax2.plot(
      df.index,
      df["Vol_MA20"] / 1000,
      color="purple",
      lw=1.5,
      label="近一月均量 (Vol MA20)",
  )
  ax2.set_ylabel("成交量 (千張)", fontsize=11)
  ax2.set_xlabel("日期", fontsize=11)
  ax2.legend(loc="upper left", fontsize=10)
  ax2.grid(True, linestyle="--", alpha=0.4)

  plt.tight_layout()
  return fig


def print_report(
    symbol: str, analysis: dict, news: dict, vol_multiplier: float
) -> None:
  """輸出文字分析報告、動態進場/停損參考與新聞統整"""
  print("=" * 65)
  print(f"【{symbol} 技術分析、量能評估與進場/停損策略】")
  print(f"• 最新交易日：{analysis['latest_date']}")
  print(f"• 最新收盤價：{analysis['latest_close']:.2f} TWD")
  print(
      f"• 近10日高低區間：{analysis['prev_10_low']:.2f} ~ "
      f"{analysis['prev_10_high']:.2f} TWD"
  )
  print(f"• 短期趨勢 (MA5)：{analysis['short_trend']}")
  print(f"• 中期趨勢 (MA20)：{analysis['mid_trend']}")
  print("-" * 65)
  print("📊 【今日買量與近一月量能評估】")
  print(f"  - 今日成交量：{int(analysis['latest_vol']):,} 股")
  print(f"  - 近一月平均成交量 (Vol MA20)：{int(analysis['latest_vol_ma20']):,} 股")
  print(
      f"  - 量能對比：今日成交量是近一月均量的 {analysis['today_vol_ratio']:.2f} 倍"
  )

  if analysis["is_today_large_buy"]:
    print(
        f"  🔥 【焦點評估】今日出現顯著「大買量」爆量上攻訊號"
        f"（超越 {vol_multiplier} 倍門檻且收紅）"
    )
  elif analysis["today_vol_ratio"] > 1.2:
    print("  📈 【焦點評估】今日量能溫和放大，高於近一月平均水準。")
  else:
    print("  📉 【焦點評估】今日量能平緩或量縮，未達爆量標準。")

  print("-" * 65)
  print("🎯 【動態入場與停損價格參考（僅供技術面參考）】")
  print(
      f"  1. 均線支撐進場：約 {analysis['support_price']} TWD"
      f"  ｜ 參考停損：{analysis['stop_support']} TWD"
  )
  print(
      f"  2. 區間/均線回檔：約 {analysis['pullback_price']} TWD"
      f"  ｜ 參考停損：{analysis['stop_pullback']} TWD"
  )
  print(
      f"  3. 突破前高確認：約 {analysis['breakout_price']} TWD"
      f"  ｜ 參考停損：{analysis['stop_breakout']} TWD"
  )

  print("\n【綜合建議】")
  for adv in analysis["advice"]:
    print(f"  - {adv}")
  print("=" * 65)

  print(f"\n📰 【{symbol} 財經新聞重點統整與市場風向】")
  if news["error"]:
    print(f"  ⚠️ 新聞取得過程發生錯誤：{news['error']}")
  elif news["items"]:
    print(f"• 媒體輿情風向評估：{news['sentiment']}")
    print(
        f"• 標題情感統計：偏多報導 {news['pos_count']} 則 | "
        f"偏空報導 {news['neg_count']} 則"
    )
    print("-" * 40)
    print("📌 【近期核心新聞摘要列表】")
    for i, item in enumerate(news["items"], 1):
      print(f"  {i}. [{item['date']}] {item['title']}")
      print(f"     🔗 {item['link']}")
  else:
    print("  目前未搜到相關新聞。")

  print("=" * 65)
  recent_count = len(analysis["recent_large_buy"])
  print(f"✅ 在「近一個月內」共檢測出 {recent_count} 個大買量訊號。")



# =========================
# Streamlit 網頁介面
# =========================
import streamlit as st

st.set_page_config(
    page_title="台股 AI 技術分析系統",
    page_icon="📈",
    layout="wide"
)

setup_chinese_font()

st.title("📈 台股技術分析系統")
st.caption("股價走勢・均線分析・成交量訊號・財經新聞")

with st.sidebar:
    st.header("查詢設定")
    stock_code = st.text_input(
        "股票代號",
        value="2330",
        placeholder="例如：2330、2454、2317"
    ).strip().upper()
    vol_multiplier = st.slider(
        "爆量判斷倍數",
        min_value=0.5,
        max_value=10.0,
        value=2.0,
        step=0.1
    )
    start_date = st.date_input(
        "資料起始日期",
        value=datetime(2025, 1, 1)
    )
    run_analysis = st.button("🔍 開始分析", type="primary", use_container_width=True)

st.info("請在左側輸入台股代號與分析條件，再按「開始分析」。")

if run_analysis:
    if not stock_code:
        st.error("請先輸入股票代號。")
        st.stop()

    with st.spinner(f"正在取得 {stock_code} 的股價與新聞資料，請稍候..."):
        try:
            df, symbol = fetch_tw_stock_df(
                stock_code,
                start_date=start_date.strftime("%Y-%m-%d")
            )

            if df.empty or not symbol:
                st.error(f"找不到股票代號 {stock_code} 的資料，請確認代號是否正確。")
                st.stop()

            analysis = compute_technical_analysis(
                df,
                vol_multiplier=float(vol_multiplier),
                recent_days=30
            )
            news = fetch_and_summarize_news(stock_code, limit=6)

        except Exception as exc:
            st.error(f"分析時發生錯誤：{exc}")
            st.stop()

    st.success(f"已完成 {symbol} 的分析")
    st.subheader(f"{symbol}｜市場概況")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("最新收盤價", f"{analysis['latest_close']:.2f} 元")
    c2.metric("短期趨勢", analysis["short_trend"])
    c3.metric("中期趨勢", analysis["mid_trend"])
    c4.metric("今日量能 / 月均量", f"{analysis['today_vol_ratio']:.2f} 倍")

    st.divider()
    st.subheader("📊 股價與成交量走勢")
    fig = plot_stock_chart(symbol, analysis, vol_multiplier=float(vol_multiplier))
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.subheader("🎯 進場與停損參考")
    p1, p2, p3 = st.columns(3)
    p1.metric("均線支撐參考", f"{analysis['support_price']:.2f} 元")
    p1.caption(f"參考停損：{analysis['stop_support']:.2f} 元")
    p2.metric("區間回檔參考", f"{analysis['pullback_price']:.2f} 元")
    p2.caption(f"參考停損：{analysis['stop_pullback']:.2f} 元")
    p3.metric("突破前高參考", f"{analysis['breakout_price']:.2f} 元")
    p3.caption(f"參考停損：{analysis['stop_breakout']:.2f} 元")

    st.subheader("🧭 技術面綜合觀察")
    for item in analysis["advice"]:
        st.write("• " + item)

    st.subheader("📦 近期大買量訊號")
    recent = analysis["recent_large_buy"]
    if recent.empty:
        st.write("近一個月沒有符合目前爆量條件的訊號。")
    else:
        show_cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in recent.columns]
        st.dataframe(recent[show_cols].sort_index(ascending=False), use_container_width=True)

    st.divider()
    st.subheader("📰 財經新聞與市場風向")
    if news["error"]:
        st.warning(f"新聞取得失敗：{news['error']}")
    elif news["items"]:
        st.write(f"**新聞風向：** {news['sentiment']}")
        st.write(f"偏多關鍵字報導：{news['pos_count']} 則｜偏空關鍵字報導：{news['neg_count']} 則")
        for i, item in enumerate(news["items"], 1):
            st.markdown(f"{i}. [{item['title']}]({item['link']})")
            st.caption(item["date"])
    else:
        st.info("目前沒有取得相關新聞。")

    st.caption(
        "提醒：本工具以歷史資料與簡化關鍵字進行技術觀察，"
        "不構成投資建議；進出場及停損價格僅供研究參考。"
    )
