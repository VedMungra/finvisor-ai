"""Tools for live market data: prices, charts, fundamentals, news and a DCF estimate.

A tool returns an error as text, never as an exception, so that the model can explain the problem
or try something else.
"""
import io
import json
import logging
import os
import re
import time
import uuid
from typing import Any, Optional

import numexpr
import redis
import yfinance as yf
from langchain_core.tools import tool
from matplotlib.figure import Figure

logger = logging.getLogger("MarketTools")


@tool
def calculator(expression: str) -> str:
    """
    Evaluates a mathematical expression using numexpr.
    Useful for calculating percentages, margins, or basic arithmetic based on financial data.
    Input must be a valid mathematical string (e.g., '119.6 / 117.2 - 1').
    """
    logger.info(f"Calculating: {expression}")
    # Accept the way people write numbers. "^" matters most: numexpr reads it as XOR, so
    # "2^10" silently came back as 8.
    original = expression
    expression = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", str(expression)).replace("^", "**")
    expression = re.sub(r"[$€£₹]", "", expression)
    expression = re.sub(r"(\d+(?:\.\d+)?)\s*%(?!\s*[\d(.])", r"(\1/100)", expression)
    try:
        result = numexpr.evaluate(expression, local_dict={}, global_dict={}).item()
        if isinstance(result, bool):
            # numexpr happily evaluates comparisons, so prose like "this is not math" comes
            # back as True rather than an error. A boolean is never a useful answer here.
            return (f"Error: '{original}' is a comparison, not a numeric expression. "
                    f"Provide arithmetic such as '119.6 / 117.2 - 1'.")
        return str(result)
    except Exception as e:
        return f"Error evaluating expression: {e}"


# --- Cache (optional: the tools work without Redis) ---

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")
REDIS_TIMEOUT_SECONDS = float(os.getenv("REDIS_TIMEOUT_SECONDS", "1.0"))
_REDIS_RETRY_COOLDOWN_SECONDS = 60.0

_redis_client = None
_redis_last_failure_at = 0.0


def get_redis_client():
    """Returns a live Redis client, or None if the cache is unavailable. Never raises."""
    global _redis_client, _redis_last_failure_at
    if _redis_client is not None:
        return _redis_client
    if _redis_last_failure_at and (time.monotonic() - _redis_last_failure_at) < _REDIS_RETRY_COOLDOWN_SECONDS:
        return None
    try:
        client = redis.Redis.from_url(
            REDIS_URL,
            decode_responses=True,
            socket_connect_timeout=REDIS_TIMEOUT_SECONDS,
            socket_timeout=REDIS_TIMEOUT_SECONDS,
        )
        client.ping()
        _redis_client = client
        logger.info(f"Connected to Redis at {REDIS_URL} (cache enabled).")
        return _redis_client
    except Exception as e:
        _redis_last_failure_at = time.monotonic()
        logger.warning(f"Could not connect to Redis: {e}. Continuing without cache.")
        return None


def _cache_get(key: str) -> Optional[str]:
    client = get_redis_client()
    if client is None:
        return None
    try:
        return client.get(key)
    except Exception as e:
        logger.warning(f"Redis cache error reading '{key}': {e}")
        return None


def _cache_set(key: str, value: str, ttl_seconds: int = 600) -> None:
    client = get_redis_client()
    if client is None:
        return
    try:
        client.setex(key, ttl_seconds, value)
    except Exception as e:
        logger.warning(f"Failed to write to Redis cache key '{key}': {e}")


def _cache_delete(key: str) -> None:
    client = get_redis_client()
    if client is None:
        return
    try:
        client.delete(key)
    except Exception as e:
        logger.warning(f"Failed to delete Redis cache key '{key}': {e}")


# --- Yahoo Finance helpers ---

def _safe_ticker_info(ticker: str) -> dict:
    """Fetches yfinance's .info dict, returning {} instead of raising."""
    try:
        info = yf.Ticker(ticker).info
    except Exception as e:
        logger.warning(f"yfinance .info lookup failed for '{ticker}': {e}")
        return {}
    return info if isinstance(info, dict) else {}


def _extract_close_series(hist):
    """Pulls a usable closing-price series out of a yfinance history frame, or None."""
    if hist is None:
        return None
    try:
        if getattr(hist.columns, "nlevels", 1) > 1:
            hist = hist.droplevel(-1, axis=1)
        columns = list(hist.columns)
    except Exception:
        return None
    for name in ("Close", "Adj Close", "close", "adjclose"):
        if name in columns:
            try:
                series = hist[name].dropna()
            except Exception:
                continue
            if len(series) > 0:
                return series
    return None


def _news_item_fields(item: Any) -> tuple:
    """Returns (title, summary) for a yfinance news item across its various shapes."""
    if not isinstance(item, dict):
        return "", ""
    title = ""
    summary = ""
    content = item.get("content")
    if isinstance(content, dict):
        title = content.get("title") or ""
        summary = content.get("summary") or content.get("description") or ""
    if not title:
        title = item.get("title") or ""
    if not summary:
        summary = item.get("summary") or item.get("description") or ""
    return str(title).strip(), str(summary).strip()


# Exchanges that quote prices in a hundredth of the main currency.
_MINOR_CURRENCIES = {"GBp": ("GBP", 100), "ZAc": ("ZAR", 100), "ILA": ("ILS", 100)}
_CURRENCY_SYMBOLS = {"USD": "$", "INR": "₹", "EUR": "€", "GBP": "£", "JPY": "¥"}


def _money(value: float, currency: Optional[str]) -> str:
    """Formats an amount in its own currency. An unknown currency gets no symbol, because a wrong
    "$" is worse than none."""
    symbol = _CURRENCY_SYMBOLS.get(currency or "")
    if symbol:
        return f"{symbol}{value:,.2f}"
    return f"{currency} {value:,.2f}" if currency else f"{value:,.2f}"


def _fx_rate(source: str, target: str) -> Optional[float]:
    """Latest exchange rate, or None if it can't be fetched."""
    if source == target:
        return 1.0
    try:
        closes = _extract_close_series(yf.Ticker(f"{source}{target}=X").history(period="5d"))
        return float(closes.iloc[-1]) if closes is not None else None
    except Exception as e:
        logger.warning(f"Could not fetch the {source}/{target} exchange rate: {e}")
        return None


def _summarize_price_series(ticker: str, period: str, closes, currency: Optional[str] = None) -> str:
    """Condenses a closing-price series into the handful of numbers an analyst would quote."""
    try:
        first = float(closes.iloc[0])
        last = float(closes.iloc[-1])
        high = float(closes.max())
        low = float(closes.min())
        change_pct = ((last - first) / first * 100) if first else 0.0
        start_date = str(closes.index[0])[:10]
        end_date = str(closes.index[-1])[:10]
        return (
            f"Price data underlying the chart ({ticker.upper()}, {period}, "
            f"{start_date} to {end_date}, {len(closes)} sessions):\n"
            f"- Starting close: {_money(first, currency)}\n"
            f"- Latest close: {_money(last, currency)}\n"
            f"- Change over period: {change_pct:+.2f}%\n"
            f"- Highest close: {_money(high, currency)}\n"
            f"- Lowest close: {_money(low, currency)}\n"
        )
    except Exception as e:
        logger.warning(f"Could not summarize price series for {ticker} ({period}): {e}")
        return ""


# --- Tools ---

def _chart_success_message(chart_id: str, price_summary: str = "") -> str:
    return (
        f"Chart successfully generated (chart id: {chart_id}).\n"
        f"{price_summary}"
        f"Your final answer MUST contain BOTH of the following:\n"
        f"  1. A full written analysis in prose, using the actual figures above -- quote the "
        f"start and latest close, the percentage move, and the highest and lowest close, then "
        f"describe the trend. Only give a reason for a move if a tool or the retrieved context "
        f"supports it. Several sentences at minimum, and do NOT hedge with 'if the chart shows...' -- you have the "
        f"numbers, state what they say.\n"
        f"  2. This exact tag, copied verbatim, on its own line at the end: <chart>{chart_id}</chart>\n"
        f"Returning the tag on its own (or with only a one-line caption) is NOT an acceptable "
        f"answer -- the tag is stripped before the user sees the reply, so a tag-only response "
        f"reaches them as a blank message. Never mention the tag itself to the user."
    )


def _chart_still_exists(chart_id: str) -> bool:
    """True if the cached chart id still resolves to a stored chart."""
    try:
        import mongo_storage
        checker = getattr(mongo_storage, "chart_exists", None)
        if callable(checker):
            return bool(checker(chart_id))
        return mongo_storage.load_chart(chart_id) is not None
    except Exception as e:
        logger.warning(f"Could not verify cached chart '{chart_id}' in MongoDB: {e}")
        return False


_VALID_CHART_PERIODS = ("1d", "5d", "1mo", "3mo", "6mo", "1y", "2y", "5y", "10y", "ytd", "max")


@tool
def plot_stock_chart(ticker: str, period: str = "1mo") -> str:
    """
    Fetches historical stock prices using yfinance and generates a matplotlib chart. The
    chart is built in memory and stored in MongoDB (see mongo_storage.save_chart) rather
    than written to local disk -- see mongo_storage.py's module docstring for why.
    Period options: 1d, 5d, 1mo, 3mo, 6mo, 1y, 2y, 5y, 10y, ytd, max.
    """
    logger.info(f"Plotting chart for {ticker} ({period})...")

    if not ticker or not str(ticker).strip():
        return "Error: a ticker symbol is required to plot a chart."
    ticker = str(ticker).strip()
    period = (period or "1mo").strip().lower()
    if period not in _VALID_CHART_PERIODS:
        return (f"Error: '{period}' is not a supported period. "
                f"Valid options are: {', '.join(_VALID_CHART_PERIODS)}.")

    cache_key = f"chart_{ticker.upper()}_{period}"
    cached = _cache_get(cache_key)
    if cached:
        # Entries are JSON {"chart_id": ..., "price_summary": ...}. A bare string is an entry
        # written by an older build still inside its TTL -- treat it as the chart id alone.
        try:
            payload = json.loads(cached)
            cached_chart_id = payload.get("chart_id")
            cached_summary = payload.get("price_summary", "")
        except (ValueError, AttributeError):
            cached_chart_id, cached_summary = cached, ""

        if cached_chart_id and _chart_still_exists(cached_chart_id):
            logger.info(f"Serving chart for {ticker} ({period}) from Redis cache.")
            return _chart_success_message(cached_chart_id, cached_summary)
        logger.warning(
            f"Cached chart id '{cached_chart_id}' is no longer in MongoDB (stale cache entry); "
            f"dropping it and regenerating."
        )
        _cache_delete(cache_key)

    try:
        stock = yf.Ticker(ticker)
        hist = stock.history(period=period)
        if hist is None or hist.empty:
            return (f"Error: No price history found for ticker {ticker} with period {period}. "
                    f"The symbol may be wrong, delisted, or the data provider may be rate-limiting.")

        closes = _extract_close_series(hist)
        if closes is None:
            return (f"Error: price history for {ticker} came back without a usable closing-price "
                    f"column (got: {list(getattr(hist, 'columns', []))}).")

        try:
            currency = (stock.history_metadata or {}).get("currency")
        except Exception:
            currency = None

        # Figure() rather than pyplot: pyplot keeps global state that isn't thread-safe, and
        # charts are drawn on several request threads.
        fig = Figure(figsize=(10, 5))
        ax = fig.subplots()
        ax.plot(closes.index, closes.values, marker='', color='blue', linewidth=2)
        ax.set_title(f"{ticker.upper()} Stock Price - Last {period}")
        ax.set_xlabel("Date")
        ax.set_ylabel(f"Closing Price ({currency})" if currency else "Closing Price")
        ax.grid(True)

        buf = io.BytesIO()
        fig.savefig(buf, format="png")
        buf.seek(0)

        chart_id = f"{ticker.lower()}_{uuid.uuid4().hex[:8]}"
        from mongo_storage import save_chart
        save_chart(chart_id, buf.getvalue())

        price_summary = _summarize_price_series(ticker, period, closes, currency)
        _cache_set(cache_key, json.dumps({"chart_id": chart_id, "price_summary": price_summary}), ttl_seconds=600)

        return _chart_success_message(chart_id, price_summary)
    except Exception as e:
        logger.warning(f"Chart generation failed for {ticker} ({period}): {e}")
        return f"Error generating chart for {ticker}: {e}"


@tool
def get_stock_fundamentals(ticker: str) -> str:
    """
    Fetches fundamental financial metrics for a given stock ticker using yfinance.
    Useful for answering questions about a company's valuation, profitability, and risk.
    """
    logger.info(f"Fetching fundamentals for {ticker}...")

    if not ticker or not str(ticker).strip():
        return "Error: a ticker symbol is required to fetch fundamentals."
    ticker = str(ticker).strip()

    cache_key = f"fundamentals_{ticker.upper()}"
    cached_data = _cache_get(cache_key)
    if cached_data:
        logger.info(f"Serving fundamentals for {ticker} from Redis cache.")
        return cached_data

    try:
        info = _safe_ticker_info(ticker)

        if not info or ('regularMarketPrice' not in info and 'previousClose' not in info):
            return (f"Error: Could not retrieve fundamental data for ticker {ticker}. "
                    f"The symbol may be invalid, or the data provider may be rate-limiting.")

        metrics = {
            "Currency": info.get("currency", "N/A"),
            "Current Price": info.get("currentPrice", info.get("previousClose", "N/A")),
            "Beta (Volatility vs Market)": info.get("beta", "N/A"),
            "Trailing P/E Ratio": info.get("trailingPE", "N/A"),
            "Forward P/E Ratio": info.get("forwardPE", "N/A"),
            "Debt-to-Equity Ratio": info.get("debtToEquity", "N/A"),
            "52-Week High": info.get("fiftyTwoWeekHigh", "N/A"),
            "52-Week Low": info.get("fiftyTwoWeekLow", "N/A"),
            "50-Day Moving Avg": info.get("fiftyDayAverage", "N/A"),
            "200-Day Moving Avg": info.get("twoHundredDayAverage", "N/A"),
            "Profit Margin": info.get("profitMargins", "N/A"),
            "Short Ratio": info.get("shortRatio", "N/A")
        }

        report = f"Fundamental Risk Metrics for {ticker.upper()}:\n"
        for key, value in metrics.items():
            report += f"- {key}: {value}\n"

        _cache_set(cache_key, report, ttl_seconds=600)

        return report
    except Exception as e:
        return f"Error fetching stock fundamentals: {e}"


@tool
def compare_stocks(ticker1: str, ticker2: str) -> str:
    """
    Fetches fundamental metrics for two stock tickers and formats them side-by-side for comparison.
    Useful for determining which of two companies is a better investment or fundamentally stronger.
    """
    logger.info(f"Comparing fundamentals for {ticker1} vs {ticker2}...")
    try:
        if not ticker1 or not ticker2:
            return "Error: two ticker symbols are required for a comparison."

        def get_metrics(ticker):
            info = _safe_ticker_info(ticker)
            if not info or ('currentPrice' not in info and 'previousClose' not in info):
                return None
            return {
                "Currency": info.get("currency", "N/A"),
                "Price": info.get("currentPrice", info.get("previousClose", "N/A")),
                "Beta": info.get("beta", "N/A"),
                "P/E Ratio": info.get("trailingPE", "N/A"),
                "Forward P/E": info.get("forwardPE", "N/A"),
                "Debt-to-Equity": info.get("debtToEquity", "N/A"),
                "Profit Margin": info.get("profitMargins", "N/A"),
                "Revenue Growth": info.get("revenueGrowth", "N/A"),
                "Return on Equity": info.get("returnOnEquity", "N/A")
            }

        data1 = get_metrics(ticker1)
        data2 = get_metrics(ticker2)

        if not data1: return f"Error: Could not retrieve data for {ticker1}."
        if not data2: return f"Error: Could not retrieve data for {ticker2}."

        report = f"Comparison: {ticker1.upper()} vs {ticker2.upper()}\n"
        report += "-" * 40 + "\n"
        for key in data1.keys():
            report += f"{key}: {ticker1.upper()}={data1[key]} | {ticker2.upper()}={data2[key]}\n"

        return report
    except Exception as e:
        return f"Error comparing stocks: {e}"


@tool
def get_news_sentiment(ticker: str) -> str:
    """
    Fetches the most recent news headlines for a given stock ticker.
    Use this to determine if the current media sentiment is bullish or bearish.
    """
    logger.info(f"Fetching recent news for {ticker}...")
    try:
        if not ticker or not str(ticker).strip():
            return "Error: a ticker symbol is required to fetch news."

        ticker_obj = yf.Ticker(str(ticker).strip())
        try:
            # `.news` is a live fetch on attribute access and can raise on rate limits.
            news = ticker_obj.news
        except Exception as e:
            logger.warning(f"yfinance .news lookup failed for '{ticker}': {e}")
            return f"Error: could not retrieve news for {ticker} ({e})."

        if not news:
            return f"No recent news found for {ticker}."

        headlines = []
        for item in news[:10]:
            title, summary = _news_item_fields(item)
            if title:
                headlines.append(f"- {title}: {summary}" if summary else f"- {title}")

        if not headlines:
            return (f"News was returned for {ticker} but none of the items had a readable "
                    f"headline (the data provider's response shape may have changed).")

        return f"Recent News for {ticker.upper()}:\n" + "\n".join(headlines)
    except Exception as e:
        return f"Error fetching news for {ticker}: {e}"


@tool
def calculate_intrinsic_value(ticker: str, growth_rate: float = 0.10, discount_rate: float = 0.10, terminal_growth_rate: float = 0.025) -> str:
    """
    Estimates a stock's value with a simple Discounted Cash Flow (DCF) model and returns a range.
    The defaults (10% growth, 10% discount rate, 2.5% terminal growth) are placeholders, not
    forecasts: pass rates that fit the company when the user or the context gives them.
    Rates are decimals (0.10 == 10%). The discount rate must exceed the terminal growth rate.
    """
    logger.info(f"Calculating DCF Intrinsic Value for {ticker}...")
    try:
        if not ticker or not str(ticker).strip():
            return "Error: a ticker symbol is required to run a DCF."

        try:
            growth_rate = float(growth_rate)
            discount_rate = float(discount_rate)
            terminal_growth_rate = float(terminal_growth_rate)
        except (TypeError, ValueError):
            return ("Error: growth_rate, discount_rate and terminal_growth_rate must all be "
                    "numbers expressed as decimals (e.g. 0.10 for 10%).")

        if discount_rate <= 0:
            return f"Error: discount_rate must be greater than 0 (got {discount_rate}). Rates are decimals, e.g. 0.10 for 10%."
        if terminal_growth_rate < 0:
            return f"Error: terminal_growth_rate cannot be negative (got {terminal_growth_rate})."
        if discount_rate <= terminal_growth_rate:
            return (f"Error: a DCF requires discount_rate ({discount_rate}) to be strictly greater than "
                    f"terminal_growth_rate ({terminal_growth_rate}). Otherwise the terminal value is "
                    f"infinite or negative and the result is meaningless. Try a higher discount rate "
                    f"(e.g. 0.10) or a lower terminal growth rate (e.g. 0.025).")

        info = _safe_ticker_info(ticker)
        if not info:
            return (f"Error: Could not retrieve financial data for {ticker}. The symbol may be "
                    f"invalid, or the data provider may be rate-limiting.")

        fcf = info.get("freeCashflow")
        shares = info.get("sharesOutstanding")
        current_price = info.get("currentPrice", info.get("previousClose"))

        if not fcf or not shares:
            return f"Error: Free Cash Flow or Shares Outstanding data not available for {ticker}. Cannot run DCF."

        try:
            fcf = float(fcf)
            shares = float(shares)
        except (TypeError, ValueError):
            return f"Error: Free Cash Flow or Shares Outstanding for {ticker} were not numeric. Cannot run DCF."

        if shares <= 0:
            return f"Error: Shares Outstanding for {ticker} is not positive ({shares}). Cannot run DCF."
        if fcf <= 0:
            return (f"Error: {ticker.upper()} reports negative or zero free cash flow ({fcf:,.0f}). "
                    f"A standard DCF cannot value a company with no positive cash flow to discount.")

        # Cash flow is reported in the company's currency and the price in the exchange's. They
        # differ for most foreign listings (TSM reports in TWD and trades in USD), and mixing
        # them produces a confident, wildly wrong number.
        quote_currency = info.get("currency")
        report_currency = info.get("financialCurrency") or quote_currency
        currency, units = _MINOR_CURRENCIES.get(quote_currency, (quote_currency, 1))
        fx_note = ""
        if report_currency and currency and report_currency != currency:
            rate = _fx_rate(report_currency, currency)
            if not rate:
                return (f"Error: {ticker.upper()} reports in {report_currency} but trades in {currency}, "
                        f"and the exchange rate is unavailable. Cannot run a reliable DCF.")
            fcf *= rate
            fx_note = f"Cash flow converted from {report_currency} at {rate:.6g} {currency}.\n"

        def value_per_share(growth: float, discount: float) -> float:
            total, cash = 0.0, fcf
            for year in range(1, 6):
                cash *= 1 + growth
                total += cash / (1 + discount) ** year
            terminal = cash * (1 + terminal_growth_rate) / (discount - terminal_growth_rate)
            return (total + terminal / (1 + discount) ** 5) / shares

        base = value_per_share(growth_rate, discount_rate)
        low = value_per_share(growth_rate - 0.05, discount_rate + 0.01)
        easier = discount_rate - 0.01
        high = value_per_share(
            growth_rate + 0.05, easier if easier > terminal_growth_rate else discount_rate
        )

        try:
            price = float(current_price) / units
            price_line = (f"Current price: {_money(price, currency)} "
                          f"(the base estimate is {(base / price - 1) * 100:+.0f}% from it)\n")
        except (TypeError, ValueError, ZeroDivisionError):
            price_line = "Current price: unavailable\n"

        return (f"DCF estimate for {ticker.upper()}:\n"
                f"{price_line}"
                f"Base estimate: {_money(base, currency)} per share\n"
                f"Range: {_money(low, currency)} (growth 5 points lower, discount rate 1 point higher) "
                f"to {_money(high, currency)} (the reverse)\n"
                f"{fx_note}"
                f"Assumptions: {growth_rate:.1%} growth for 5 years, {discount_rate:.1%} discount rate, "
                f"{terminal_growth_rate:.1%} growth after that.\n"
                f"When you report this, give the range and the assumptions, and say that the result "
                f"depends mostly on them. Do not call the stock undervalued or overvalued from this alone.")
    except Exception as e:
        return f"Error calculating DCF for {ticker}: {str(e)}"
