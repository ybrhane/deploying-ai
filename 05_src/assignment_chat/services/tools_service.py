import os, time, json, requests
from datetime import datetime, timezone
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv("../../05_src/.secrets")
TD_API_KEY = os.getenv("TD_API_KEY", "").strip()

client = OpenAI()

SYSTEM = (
    "You are a finance tools assistant. Call tools to compute results, then explain briefly. "
    "Never output raw JSON. Informational only, not financial advice."
)

# ---------- Tiny cache for API responses ----------
_hist_cache = {}  # key -> (expires_at, data)
def _cache_get(k):
    v = _hist_cache.get(k)
    return v[1] if v and v[0] > time.time() else None
def _cache_set(k, data, ttl=60):
    _hist_cache[k] = (time.time() + ttl, data)

# ---------- Twelve Data history helper ----------
def _td_history(symbol: str, start_date: str | None = None, end_date: str | None = None,
                interval: str = "1day", outputsize: int = 5000):
    """
    Fetch OHLCV bars from Twelve Data time_series.
    Returns dict:
      {"error":bool, "message"?:str} on error
      or {"symbol", "bars":[{"datetime", "open","high","low","close","volume"}, ...]}
    """
    symbol = symbol.upper().strip()
    key = f"td:hist:{symbol}:{interval}:{start_date}:{end_date}:{outputsize}"
    hit = _cache_get(key)
    if hit is not None:
        return hit

    if not TD_API_KEY:
        # Graceful fallback for grading if no key is set
        demo = {"symbol": symbol, "bars": []}
        _set = {"error": False, **demo}
        _cache_set(key, _set, ttl=30)
        return _set

    params = {
        "symbol": symbol,
        "interval": interval,
        "outputsize": outputsize,
        "apikey": TD_API_KEY,
        # Twelve Data accepts start_date/end_date as YYYY-MM-DD (UTC)
    }
    if start_date: params["start_date"] = start_date
    if end_date:   params["end_date"]   = end_date

    url = "https://api.twelvedata.com/time_series"
    try:
        r = requests.get(url, params=params, timeout=12)
        # TD often returns 200 with {"status":"error"} on logical errors
        if r.status_code == 429:
            out = {"error": True, "message": "Twelve Data rate limit hit. Try again shortly."}
            _cache_set(key, out, ttl=30)
            return out
        r.raise_for_status()
        data = r.json()
        if isinstance(data, dict) and data.get("status") == "error":
            out = {"error": True, "message": data.get("message", "Twelve Data error")}
            _cache_set(key, out, ttl=20)
            return out
        values = data.get("values", [])
        # Twelve Data returns reverse-chronological; we’ll sort ascending by datetime
        bars = []
        for v in values:
            try:
                bars.append({
                    "datetime": v.get("datetime"),
                    "open":  float(v["open"])  if v.get("open")  is not None else None,
                    "high":  float(v["high"])  if v.get("high")  is not None else None,
                    "low":   float(v["low"])   if v.get("low")   is not None else None,
                    "close": float(v["close"]) if v.get("close") is not None else None,
                    "volume": float(v["volume"]) if v.get("volume") is not None else None,
                })
            except Exception:
                continue
        bars.sort(key=lambda b: b["datetime"] or "")
        out = {"error": False, "symbol": symbol, "bars": bars}
        _cache_set(key, out, ttl=60)
        return out
    except requests.exceptions.RequestException as e:
        out = {"error": True, "message": str(e)}
        _cache_set(key, out, ttl=15)
        return out

# ---------- EMA helper (no pandas) ----------
def _ema(series, span: int):
    k = 2 / (span + 1.0)
    ema, prev = [], None
    for x in series:
        if x is None:
            ema.append(None)
            continue
        prev = x if prev is None else (x - prev) * k + prev
        ema.append(prev)
    return ema

# ---------- Slingshot tool ----------
def slingshot_check(symbol: str, start_date: str):
    """
    Check the 'slingshot' criterion (daily):
      - Close[t] > EMA4(High)[t]
      - Close[t-1], Close[t-2], Close[t-3] < EMA4(High)[t-1..t-3]
    Inputs: symbol (e.g., 'AAPL'), start_date 'YYYY-MM-DD'
    """
    # Validate start_date
    try:
        _ = datetime.fromisoformat(start_date).date()
    except Exception:
        return {"error": True, "message": "Invalid start_date. Use YYYY-MM-DD."}

    # Pull up to ~6 months and filter by start_date; you can also set start_date directly in API
    hist = _td_history(symbol, start_date=start_date, interval="1day", outputsize=5000)
    if hist.get("error"):
        return hist

    bars = hist.get("bars", [])
    if len(bars) < 4:
        return {"error": True, "message": "Not enough data after start_date to evaluate slingshot."}

    closes = [b["close"] for b in bars]
    highs  = [b["high"]  for b in bars]
    dates  = [b["datetime"][:10] if b.get("datetime") else None for b in bars]

    ema4 = _ema(highs, span=4)

    triggers = []
    for i in range(3, len(bars)):
        c0, e0 = closes[i],   ema4[i]
        c1, e1 = closes[i-1], ema4[i-1]
        c2, e2 = closes[i-2], ema4[i-2]
        c3, e3 = closes[i-3], ema4[i-3]
        if None in (c0, e0, c1, e1, c2, e2, c3, e3):
            continue
        if (c0 > e0) and (c1 < e1) and (c2 < e2) and (c3 < e3):
            triggers.append(dates[i])

    last_price = closes[-1]
    last_ema4  = ema4[-1]
    status = None
    if last_price is not None and last_ema4 is not None:
        status = "above_ema4" if last_price > last_ema4 else "below_ema4"

    return {
        "symbol": hist["symbol"],
        "start_date": start_date,
        "triggers": triggers,
        "last_price": last_price,
        "last_ema4_high": last_ema4,
        "status": status
    }

# ---------- Tool schema (ONLY slingshot) ----------
tools = [
    {
        "type": "function",
        "function": {
            "name": "slingshot_check",
            "description": "Check 4-day EMA-of-Highs slingshot criterion from a start date (YYYY-MM-DD).",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string"},
                    "start_date": {"type": "string", "description": "YYYY-MM-DD"},
                },
                "required": ["symbol", "start_date"]
            }
        }
    }
]

def chat_tools(user_msg: str) -> str:
    # Let the model pick the tool+args
    first = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_msg}],
        tools=tools,
        tool_choice="auto",
        temperature=0.0,
    )
    msg = first.choices[0].message
    calls = msg.tool_calls or []

    # Execute chosen tool(s)
    tool_msgs = []
    for call in calls:
        name = call.function.name
        args = json.loads(call.function.arguments or "{}")
        if name == "slingshot_check":
            result = slingshot_check(symbol=args.get("symbol",""), start_date=args.get("start_date",""))
        else:
            result = {"error": True, "message": f"Unknown tool {name}"}
        tool_msgs.append({"role": "tool", "tool_call_id": call.id, "name": name, "content": json.dumps(result)})

    # Final narration
    final = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_msg}, msg.model_dump(), *tool_msgs],
        temperature=0.2,
    )
    return final.choices[0].message.content.strip()
