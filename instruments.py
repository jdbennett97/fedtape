"""The one list of instruments. Everything downstream loops over it and never names a symbol."""
INSTRUMENTS = {"TLT": "iex_hist"}  # later: "IEF": "iex_hist", "SPY": "iex_hist", "BTC-USD": "kraken", "ZT": "databento"
# deferred (user decision 2026-09-24): Alpaca SIP as a private reference lane

# Plain-words descriptions for the replay page; a symbol without one is shown by its ticker alone.
ABOUT = {
    "TLT": "iShares 20+ Year Treasury Bond ETF: a fund of long-term US government bonds",
    "IEF": "iShares 7-10 Year Treasury Bond ETF: a fund of mid-term US government bonds",
}
