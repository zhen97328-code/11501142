from datetime import datetime, timedelta
import json
import os
import subprocess
import warnings
import xml.etree.ElementTree as ET

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

import ipywidgets as widgets
from IPython.display import clear_output, display
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import requests
import yfinance as yf

# 常見股票備援對照表（API 無法連線時使用）
FALLBACK_NAME_TO_CODE = {
    "台積電": "2330",
    "聯發科": "2454",
    "鴻海": "2317",
    "國巨": "2327",
    "廣達": "2382",
    "台達電": "2308",
    "聯電": "2303",
    "中華電": "2412",
    "富邦金": "2881",
    "國泰金": "2882",
    "玉山金": "2884",
    "中信金": "2891",
    "長榮": "2603",
    "陽明": "2609",
    "萬海": "2615",
    "元大台灣50": "0050",
    "元大高股息": "0056",
}

_STOCK_MAP_CACHE: dict[str, tuple[str, str]] | None = None


def setup_chinese_font():
  """跨平台設定繁體中文圖表字型"""
  if os.name != "nt":
    try:
      subprocess.run(["apt-get", "-qq", "update"], check=False)
      subprocess.run(
          ["apt-get", "-qq", "install", "-y", "fonts-wqy-zenhei"], check=False
      )
      cache_dir = matplotlib.get_cachedir()
      if os.path.exists(cache_dir):
        for f in os.listdir(cache_dir):
          if "fontlist" in f:
            os.remove(os.path.join(cache_dir, f))
      matplotlib.rcParams["font.sans-serif"] = [
          "WenQuanYi Zen Hei",
          "Arial Unicode MS",
          "DejaVu Sans",
      ]
    except Exception:
      matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans"]
  else:
    matplotlib.rcParams["font.sans-serif"] = [
        "Microsoft JhengHei",
        "Arial Unicode MS",
        "SimHei",
        "DejaVu Sans",
    ]
  matplotlib.rcParams["axes.unicode_minus"] = False


def get_tw_stock_directory(
    cache_file: str = "tw_stock_map_cache.json",
) -> dict[str, tuple[str, str]]:
  """
    取得台股上市/上櫃「代號 <-> 名稱」對照表。
    回傳格式：{ "2330": ("2330", "台積電"), ... }（同時支援以名稱反查）
    """
  global _STOCK_MAP_CACHE
  if _STOCK_MAP_CACHE is not None:
    return _STOCK_MAP_CACHE

  today_str = datetime.today().strftime("%Y-%m-%d")

  # 1. 優先讀取當日本地快取
  if os.path.exists(cache_file):
    try:
      with open(cache_file, "r", encoding="utf-8") as f:
        cached = json.load(f)
      if cached.get("date") == today_str and cached.get("mapping"):
        _STOCK_MAP_CACHE = {
            k: tuple(v) for k, v in cached["mapping"].items()
        }
        return _STOCK_MAP_CACHE
    except Exception:
      pass

  mapping: dict[str, tuple[str, str]] = {}
  headers = {
      "User-Agent": (
          "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
      )
  }

  # 2. 抓取證交所上市股票清單 (TWSE OpenAPI)
  try:
    twse_url = "https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL"
    resp = requests.get(twse_url, headers=headers, timeout=6)
    resp.raise_for_status()
    for row in resp.json():
      code = str(row.get("Code", "")).strip()
      name = str(row.get("Name", "")).strip()
      if code and name:
        mapping[code] = (code, name)
  except Exception:
    pass

  # 3. 抓取櫃買中心上櫃股票清單 (TPEx OpenAPI)
  try:
    tpex_url = (
        "https://www.tpex.org.tw/openapi/v1/tpex_mainboard_quotes"
    )
    resp = requests.get(tpex_url, headers=headers, timeout=6)
    resp.raise_for_status()
    for row in resp.json():
      code = str(
          row.get("SecuritiesCompanyCode") or row.get("Code") or ""
      ).strip()
      name = str(
          row.get("CompanyName") or row.get("Name") or ""
      ).strip()
      if code and name:
        mapping.setdefault(code, (code, name))
  except Exception:
    pass

  # 4. 補上備援字典
  for name, code in FALLBACK_NAME_TO_CODE.items():
    mapping.setdefault(code, (code, name))

  # 寫入當日快取
  if mapping:
    try:
      with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(
            {
                "date": today_str,
                "mapping": {k: list(v) for k, v in mapping.items()},
            },
            f,
            ensure_ascii=False,
        )
    except Exception:
      pass

  _STOCK_MAP_CACHE = mapping
  return mapping


def resolve_stock_query(
    user_query: str,
) -> tuple[str | None, str | None, list[tuple[str, str]]]:
  """
    將使用者輸入的「股票名稱」或「股票代號」解析為 (stock_code, stock_name, suggestions)。
    - 若輸入是代號（如 2330 或 2330.TW），直接回傳代號與對應名稱（若有）。
    - 若輸入是名稱（如 台積電），先找完全相符，找不到再找包含關鍵字的候選清單。
    """
  q = user_query.strip()
  if not q:
    return None, None, []

  # 去除可能的 .TW / .TWO 後綴方便比對代碼
  upper_q = q.upper()
  base_code = (
      upper_q[:-4]
      if upper_q.endswith(".TWO")
      else (upper_q[:-3] if upper_q.endswith(".TW") else upper_q)
  )

  stock_map = get_tw_stock_directory()

  # 情況 A：使用者輸入代號
  if base_code in stock_map:
    code, name = stock_map[base_code]
    return code, name, []

  # 若輸入看起來像純數字/英數代號但不在清單中，仍交由 yfinance 嘗試
  if base_code.isalnum() and any(ch.isdigit() for ch in base_code):
    return upper_q, None, []

  # 情況 B：使用者輸入股票名稱 -> 1. 完全相符
  for code, name in stock_map.values():
    if name == q:
      return code, name, []

  # 情況 C：部分相符（模糊搜尋）
  matches = [
      (code, name)
      for code, name in stock_map.values()
      if q in name
  ]
  if len(matches) == 1:
    return matches[0][0], matches[0][1], []
  elif len(matches) > 1:
    # 若有完全前綴相符者優先排前面
    matches.sort(key=lambda x: (0 if x[1].startswith(q) else 1, len(x[1])))
    return None, None, matches[:10]

  return None, None, []


def clean_rss_title(raw_title: str) -> str:
  """清理 Google News RSS 標題尾端的媒體來源後綴"""
  if not raw_title:
    return "無標題"
  if " - " in raw_title:
    return raw_title.rsplit(" - ", 1)[0].strip()
  return raw_title.strip()


def fetch_and_summarize_news(
    stock_code: str, stock_name: str | None = None, limit: int = 6
) -> dict:
  """透過 Google News RSS 抓取新聞，並做基礎多空關鍵字統計"""
  query_term = f"{stock_name} {stock_code}" if stock_name else stock_code
  rss_url = (
      f"https://news.google.com/rss/search?q={query_term}+股票"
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
    symbol: str,
    analysis: dict,
    vol_multiplier: float = 2.0,
    stock_name: str | None = None,
) -> None:
  """繪製乾淨的中文技術圖表，僅以紅色三角形標記近一個月大買量訊號"""
  df = analysis["df"]
  recent_large_buy = analysis["recent_large_buy"]
  display_label = f"{stock_name} ({symbol})" if stock_name else symbol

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
      f"[{display_label}] 股價技術走勢與近一月大買量標記",
      fontsize=14,
      pad=10,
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
  plt.show()


def print_report(
    symbol: str,
    analysis: dict,
    news: dict,
    vol_multiplier: float,
    stock_name: str | None = None,
) -> None:
  """輸出文字分析報告、動態進場/停損參考與新聞統整"""
  display_label = f"{stock_name} ({symbol})" if stock_name else symbol
  print("=" * 65)
  print(f"【{display_label} 技術分析、量能評估與進場/停損策略】")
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

  print(f"\n📰 【{display_label} 財經新聞重點統整與市場風向】")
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


def launch_notebook_ui(
    default_query: str = "台積電",
    default_multiplier: float = 2.0,
    start_date: str = "2025-01-01",
):
  """在 Notebook / Colab 中顯示可輸入股票名稱或代號的互動面板"""
  setup_chinese_font()

  query_input = widgets.Text(
      value=default_query,
      description="股票名稱/代號:",
      placeholder="例如 台積電、聯發科 或 2330",
      continuous_update=False,
      style={"description_width": "initial"},
  )
  mult_input = widgets.BoundedFloatText(
      value=default_multiplier,
      min=0.1,
      max=20.0,
      step=0.1,
      description="爆量倍數:",
      style={"description_width": "initial"},
  )
  run_button = widgets.Button(
      description="立即查詢", button_style="primary", icon="search"
  )
  output_area = widgets.Output()

  def on_trigger(_=None):
    raw_query = query_input.value.strip()
    multiplier = float(mult_input.value or 2.0)
    with output_area:
      clear_output(wait=True)
      if not raw_query:
        print("⚠️ 請先輸入股票名稱或股票代號。")
        return

      stock_code, stock_name, suggestions = resolve_stock_query(raw_query)

      if not stock_code:
        if suggestions:
          print(f"🔍 找不到完全相符的「{raw_query}」，請改輸入以下代號或完整名稱：")
          for c, n in suggestions:
            print(f"  • {n}（{c}）")
        else:
          print(f"❌ 找不到與「{raw_query}」相符的台股名稱或代號。")
        return

      query_end_display = datetime.today().strftime("%Y-%m-%d")
      label = f"{stock_name} ({stock_code})" if stock_name else stock_code
      print(
          f"正在獲取 [{label}] 從 {start_date} 到今天 "
          f"({query_end_display}) 的歷史資料..."
      )
      df, symbol = fetch_tw_stock_df(stock_code, start_date=start_date)
      if df.empty or not symbol:
        print(
            f"❌ 錯誤：找不到 [{label}] 的歷史股價資料，請確認代號是否正確。"
        )
        return

      analysis = compute_technical_analysis(
          df, vol_multiplier=multiplier, recent_days=30
      )
      news = fetch_and_summarize_news(
          stock_code, stock_name=stock_name, limit=6
      )
      print_report(
          symbol, analysis, news, multiplier, stock_name=stock_name
      )
      plot_stock_chart(
          symbol,
          analysis,
          vol_multiplier=multiplier,
          stock_name=stock_name,
      )

  query_input.on_submit(on_trigger)
  run_button.on_click(on_trigger)

  display(widgets.HBox([query_input, mult_input, run_button]), output_area)
  on_trigger()


if __name__ == "__main__":
  launch_notebook_ui()
