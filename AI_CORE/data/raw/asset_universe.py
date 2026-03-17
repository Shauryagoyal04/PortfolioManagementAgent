"""
Asset universe — Indian NSE stocks grouped by sector.
"""

# Large-cap growth (IT + Reliance)
# Banking & Finance
# Defensive / Stable (FMCG, Pharma, Utilities)

ASSETS = [
    # Large-cap Growth
    "RELIANCE.NS",     # Reliance Industries
    "INFY.NS",         # Infosys
    "WIPRO.NS",        # Wipro
    "LT.NS",           # Larsen & Toubro
    "BHARTIARTL.NS",   # Bharti Airtel

    # Banking & Finance
    "HDFCBANK.NS",     # HDFC Bank
    "ICICIBANK.NS",    # ICICI Bank
    "SBIN.NS",         # State Bank of India
    "KOTAKBANK.NS",    # Kotak Mahindra Bank
    "AXISBANK.NS",     # Axis Bank

    # Defensive / Stable
    "ITC.NS",          # ITC (FMCG)
    "HINDUNILVR.NS",   # Hindustan Unilever
    "SUNPHARMA.NS",    # Sun Pharma
    "TITAN.NS",        # Titan Company
    "MARUTI.NS",       # Maruti Suzuki
]

# Sector tags for regime-based weight generation
ASSET_SECTOR = {
    "RELIANCE.NS": "growth",
    "INFY.NS": "growth",
    "WIPRO.NS": "growth",
    "LT.NS": "growth",
    "BHARTIARTL.NS": "growth",

    "HDFCBANK.NS": "banking",
    "ICICIBANK.NS": "banking",
    "SBIN.NS": "banking",
    "KOTAKBANK.NS": "banking",
    "AXISBANK.NS": "banking",

    "ITC.NS": "defensive",
    "HINDUNILVR.NS": "defensive",
    "SUNPHARMA.NS": "defensive",
    "TITAN.NS": "defensive",
    "MARUTI.NS": "defensive",
}
