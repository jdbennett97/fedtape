"""The one list of instruments. Everything downstream loops over it and never names a symbol."""
INSTRUMENTS = {"TLT": "iex_hist"}  # later: "IEF": "iex_hist", "SPY": "iex_hist", "BTC-USD": "kraken", "ZT": "databento"
# deferred (user decision 2026-09-24): Alpaca SIP as a private reference lane
