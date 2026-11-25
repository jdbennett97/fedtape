"""The one list of instruments. Everything downstream loops over it and never names a symbol."""
# SHY, TIP, LQD, HYG added 2026-11-25 (user decision): the short end of the curve, inflation-protected Treasuries and
# corporate credit, all from the same IEX TOPS file. Later: "BTC-USD": "kraken", "ZT": "databento"
INSTRUMENTS = {"TLT": "iex_hist", "IEF": "iex_hist", "SHY": "iex_hist", "TIP": "iex_hist", "LQD": "iex_hist",
               "HYG": "iex_hist"}
# deferred (user decision 2026-09-24): Alpaca SIP as a private reference lane

# Plain-words descriptions for the replay page; a symbol without one is shown by its ticker alone.
ABOUT = {
    "TLT": "iShares 20+ Year Treasury Bond ETF: a fund of long-term US government bonds",
    "IEF": "iShares 7-10 Year Treasury Bond ETF: a fund of mid-term US government bonds",
    "SHY": "iShares 1-3 Year Treasury Bond ETF: a fund of short-term US government bonds",
    "TIP": "iShares TIPS Bond ETF: a fund of inflation-protected US government bonds",
    "LQD": "iShares iBoxx $ Investment Grade Corporate Bond ETF: a fund of high-quality company bonds",
    "HYG": "iShares iBoxx $ High Yield Corporate Bond ETF: a fund of lower-rated (high-yield) company bonds",
}
