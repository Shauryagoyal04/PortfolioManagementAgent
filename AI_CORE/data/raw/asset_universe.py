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
# banking  → banks, NBFCs, insurance, AMCs, HFCs, capital markets
# defensive → FMCG, pharma/healthcare, utilities/power, gas distribution
# growth   → IT, auto, metals, cement, industrials, real estate, telecom,
#             consumer discretionary, logistics, media, chemicals, defence mfg
ASSET_SECTOR = {
    # ── BANKING (42) ─────────────────────────────────────────────────────────
    "HDFCBANK.NS":    "banking",
    "ICICIBANK.NS":   "banking",
    "SBIN.NS":        "banking",
    "KOTAKBANK.NS":   "banking",
    "AXISBANK.NS":    "banking",
    "BAJFINANCE.NS":  "banking",
    "BAJAJFINSV.NS":  "banking",
    "INDUSINDBK.NS":  "banking",
    "SBILIFE.NS":     "banking",
    "HDFCLIFE.NS":    "banking",
    "BANKBARODA.NS":  "banking",
    "CHOLAFIN.NS":    "banking",
    "MUTHOOTFIN.NS":  "banking",
    "PNB.NS":         "banking",
    "RECLTD.NS":      "banking",
    "ABCAPITAL.NS":   "banking",
    "BANDHANBNK.NS":  "banking",
    "FEDERALBNK.NS":  "banking",
    "IDFCFIRSTB.NS":  "banking",
    "LICHSGFIN.NS":   "banking",
    "MANAPPURAM.NS":  "banking",
    "RBLBANK.NS":     "banking",
    "SUNDARMFIN.NS":  "banking",
    "UJJIVANSFB.NS":  "banking",
    "DCBBANK.NS":     "banking",
    "JMFINANCIL.NS":  "banking",
    "MOTILALOFS.NS":  "banking",
    "EDELWEISS.NS":   "banking",
    "SHRIRAMFIN.NS":  "banking",
    "PNBHOUSING.NS":  "banking",
    "AAVAS.NS":       "banking",
    "PFC.NS":         "banking",
    "CANFINHOME.NS":  "banking",
    "HDFCAMC.NS":     "banking",
    "ICICIPRULI.NS":  "banking",
    "ICICIGI.NS":     "banking",
    "GICRE.NS":       "banking",
    "NIACL.NS":       "banking",
    "POONAWALLA.NS":  "banking",
    "CSBBANK.NS":     "banking",
    "IIFL.NS":        "banking",
    "UNIONBANK.NS":   "banking",

    # ── DEFENSIVE — FMCG / Consumer Staples (20) ─────────────────────────────
    "ITC.NS":         "defensive",
    "HINDUNILVR.NS":  "defensive",
    "NESTLEIND.NS":   "defensive",
    "TATACONSUM.NS":  "defensive",
    "BRITANNIA.NS":   "defensive",
    "MARICO.NS":      "defensive",
    "COLPAL.NS":      "defensive",
    "DABUR.NS":       "defensive",
    "GODREJCP.NS":    "defensive",
    "EMAMILTD.NS":    "defensive",
    "PAGEIND.NS":     "defensive",
    "BATAINDIA.NS":   "defensive",
    "GILLETTE.NS":    "defensive",
    "PGHH.NS":        "defensive",
    "ZYDUSWELL.NS":   "defensive",
    "RELAXO.NS":      "defensive",
    "RAJESHEXPO.NS":  "defensive",
    "KRBL.NS":        "defensive",
    "RUPA.NS":        "defensive",
    "AVANTIFEED.NS":  "defensive",

    # ── DEFENSIVE — Pharma / Healthcare (24) ─────────────────────────────────
    "SUNPHARMA.NS":   "defensive",
    "CIPLA.NS":       "defensive",
    "DIVISLAB.NS":    "defensive",
    "DRREDDY.NS":     "defensive",
    "LUPIN.NS":       "defensive",
    "BIOCON.NS":      "defensive",
    "APOLLOHOSP.NS":  "defensive",
    "TORNTPHARM.NS":  "defensive",
    "ZYDUSLIFE.NS":   "defensive",
    "AJANTPHARM.NS":  "defensive",
    "ALKEM.NS":       "defensive",
    "AUROPHARMA.NS":  "defensive",
    "LALPATHLAB.NS":  "defensive",
    "LAURUSLABS.NS":  "defensive",
    "NATCOPHARM.NS":  "defensive",
    "PFIZER.NS":      "defensive",
    "SYNGENE.NS":     "defensive",
    "WOCKPHARMA.NS":  "defensive",
    "GLAXO.NS":       "defensive",
    "ABBOTINDIA.NS":  "defensive",
    "SANOFI.NS":      "defensive",
    "CAPLIPOINT.NS":  "defensive",
    "METROPOLIS.NS":  "defensive",
    "FORTIS.NS":      "defensive",

    # ── DEFENSIVE — Utilities / Power / Gas (16) ──────────────────────────────
    "NTPC.NS":        "defensive",
    "POWERGRID.NS":   "defensive",
    "NHPC.NS":        "defensive",
    "RPOWER.NS":      "defensive",
    "SJVN.NS":        "defensive",
    "JSWENERGY.NS":   "defensive",
    "INOXWIND.NS":    "defensive",
    "TATAPOWER.NS":   "defensive",
    "TORNTPOWER.NS":  "defensive",
    "CESC.NS":        "defensive",
    "GAIL.NS":        "defensive",
    "PETRONET.NS":    "defensive",
    "IGL.NS":         "defensive",
    "ATGL.NS":        "defensive",
    "MGL.NS":         "defensive",
    "GSPL.NS":        "defensive",

    # ── GROWTH — IT / Technology (14) ────────────────────────────────────────
    "RELIANCE.NS":    "growth",
    "TCS.NS":         "growth",
    "INFY.NS":        "growth",
    "WIPRO.NS":       "growth",
    "HCLTECH.NS":     "growth",
    "TECHM.NS":       "growth",
    "LTTS.NS":        "growth",
    "MPHASIS.NS":     "growth",
    "OFSS.NS":        "growth",
    "PERSISTENT.NS":  "growth",
    "COFORGE.NS":     "growth",
    "TATAELXSI.NS":   "growth",
    "KPITTECH.NS":    "growth",
    "TANLA.NS":       "growth",

    # ── GROWTH — Telecom / Internet / Media / Aviation (7) ──────────────────
    "BHARTIARTL.NS":  "growth",
    "INDIGO.NS":      "growth",
    "INDUSTOWER.NS":  "growth",
    "TATACOMM.NS":    "growth",
    "ZEEL.NS":        "growth",
    "INDIAMART.NS":   "growth",
    "NAUKRI.NS":      "growth",

    # ── GROWTH — Auto & Auto Ancillaries (13) ────────────────────────────────
    "MARUTI.NS":      "growth",
    "M&M.NS":         "growth",
    "BAJAJ-AUTO.NS":  "growth",
    "EICHERMOT.NS":   "growth",
    "HEROMOTOCO.NS":  "growth",
    "TVSMOTOR.NS":    "growth",
    "MOTHERSON.NS":   "growth",
    "BHARATFORG.NS":  "growth",
    "APOLLOTYRE.NS":  "growth",
    "ASHOKLEY.NS":    "growth",
    "CEATLTD.NS":     "growth",
    "ENDURANCE.NS":   "growth",
    "MRF.NS":         "growth",

    # ── GROWTH — Metals & Mining (11) ────────────────────────────────────────
    "TATASTEEL.NS":   "growth",
    "JSWSTEEL.NS":    "growth",
    "HINDALCO.NS":    "growth",
    "VEDL.NS":        "growth",
    "SAIL.NS":        "growth",
    "NMDC.NS":        "growth",
    "HINDZINC.NS":    "growth",
    "NATIONALUM.NS":  "growth",
    "MOIL.NS":        "growth",
    "HINDCOPPER.NS":  "growth",
    "KIOCL.NS":       "growth",

    # ── GROWTH — Cement & Building Materials (9) ──────────────────────────────
    "ULTRACEMCO.NS":  "growth",
    "GRASIM.NS":      "growth",
    "AMBUJACEM.NS":   "growth",
    "ACC.NS":         "growth",
    "SHREECEM.NS":    "growth",
    "RAMCOCEM.NS":    "growth",
    "JKCEMENT.NS":    "growth",
    "JKLAKSHMI.NS":   "growth",
    "KAJARIACER.NS":  "growth",

    # ── GROWTH — Capital Goods / Industrials / Engineering (20) ──────────────
    "LT.NS":          "growth",
    "SIEMENS.NS":     "growth",
    "ABB.NS":         "growth",
    "BHEL.NS":        "growth",
    "CUMMINSIND.NS":  "growth",
    "THERMAX.NS":     "growth",
    "HAVELLS.NS":     "growth",
    "POLYCAB.NS":     "growth",
    "KEI.NS":         "growth",
    "VGUARD.NS":      "growth",
    "CROMPTON.NS":    "growth",
    "VOLTAS.NS":      "growth",
    "BLUESTARCO.NS":  "growth",
    "SCHAEFFLER.NS":  "growth",
    "SKFINDIA.NS":    "growth",
    "TIMKEN.NS":      "growth",
    "GRINDWELL.NS":   "growth",
    "BOSCHLTD.NS":    "growth",
    "HONAUT.NS":      "growth",
    "EXIDEIND.NS":    "growth",

    # ── GROWTH — Defence / PSU Manufacturing (7) ──────────────────────────────
    "HAL.NS":         "growth",
    "BEL.NS":         "growth",
    "BEML.NS":        "growth",
    "COCHINSHIP.NS":  "growth",
    "GRSE.NS":        "growth",
    "MIDHANI.NS":     "growth",
    "BHEL.NS":        "growth",   # also in capital goods; no-op duplicate

    # ── GROWTH — Oil & Gas / Energy (7) ───────────────────────────────────────
    "ONGC.NS":        "growth",
    "COALINDIA.NS":   "growth",
    "BPCL.NS":        "growth",
    "IOC.NS":         "growth",
    "OIL.NS":         "growth",
    "HINDPETRO.NS":   "growth",
    "MRPL.NS":        "growth",

    # ── GROWTH — Real Estate (7) ──────────────────────────────────────────────
    "DLF.NS":         "growth",
    "GODREJPROP.NS":  "growth",
    "OBEROIRLTY.NS":  "growth",
    "BRIGADE.NS":     "growth",
    "PHOENIXLTD.NS":  "growth",
    "CHALET.NS":      "growth",
    "NBCC.NS":        "growth",

    # ── GROWTH — Consumer Discretionary / Retail (11) ────────────────────────
    "TITAN.NS":       "growth",   # jewellery — cyclical, high-beta
    "DMART.NS":       "growth",
    "TRENT.NS":       "growth",
    "ABFRL.NS":       "growth",
    "JUBLFOOD.NS":    "growth",
    "WESTLIFE.NS":    "growth",
    "SHOPERSTOP.NS":  "growth",
    "MHRIL.NS":       "growth",
    "INDHOTEL.NS":    "growth",
    "EIHOTEL.NS":     "growth",
    "IRCTC.NS":       "growth",

    # ── GROWTH — Chemicals & Speciality (10) ──────────────────────────────────
    "PIDILITIND.NS":  "growth",
    "ASIANPAINT.NS":  "growth",
    "BERGEPAINT.NS":  "growth",
    "SRF.NS":         "growth",
    "DEEPAKNTR.NS":   "growth",
    "NAVINFLUOR.NS":  "growth",
    "AARTIIND.NS":    "growth",
    "BASF.NS":        "growth",
    "FINEORG.NS":     "growth",
    "BALAMINES.NS":   "growth",

    # ── GROWTH — Fertilisers / Agro (3) ───────────────────────────────────────
    "UPL.NS":         "growth",
    "CHAMBLFERT.NS":  "growth",
    "DEEPAKFERT.NS":  "growth",

    # ── GROWTH — Logistics / Infrastructure (8) ───────────────────────────────
    "ADANIPORTS.NS":  "growth",
    "CONCOR.NS":      "growth",
    "BLUEDART.NS":    "growth",
    "TCIEXP.NS":      "growth",
    "GPPL.NS":        "growth",
    "KNRCON.NS":      "growth",
    "HGINFRA.NS":     "growth",
    "IRB.NS":         "growth",

    # ── GROWTH — Diversified Conglomerates / Other (14) ──────────────────────
    "ADANIENT.NS":    "growth",
    "ADANIGREEN.NS":  "growth",
    "TATACHEM.NS":    "growth",
    "GODREJIND.NS":   "growth",
    "BAJAJHLDNG.NS":  "growth",
    "ESCORTS.NS":     "growth",
    "FORCEMOT.NS":    "growth",
    "NCC.NS":         "growth",
    "IRCON.NS":       "growth",
    "RITES.NS":       "growth",
    "GABRIEL.NS":     "growth",
    "JTEKTINDIA.NS":  "growth",
    "JINDALSAW.NS":   "growth",
    "WELCORP.NS":     "growth",

    # ── GROWTH — Pipes / Building Products (5) ────────────────────────────────
    "ASTRAL.NS":      "growth",
    "APLAPOLLO.NS":   "growth",
    "SUPREMEIND.NS":  "growth",
    "PRINCEPIPE.NS":  "growth",
    "APOLLOPIPE.NS":  "growth",

    # ── GROWTH — Paints / Wood / Consumer Goods (4) ───────────────────────────
    "CENTURYPLY.NS":  "growth",
    "GREENPANEL.NS":  "growth",
    "SAFARI.NS":      "growth",
    "AMBER.NS":       "growth",

    # ── GROWTH — Fintech / Capital Markets / Misc Financial (4) ──────────────
    "CDSL.NS":        "growth",
    "GRANULES.NS":    "growth",  # pharma mfg (bulk) — more cyclical than branded
    "DELTACORP.NS":   "growth",
    "GALAXYSURF.NS":  "growth",

    # ── GROWTH — IT Services / Niche Tech (3) ────────────────────────────────
    "INTELLECT.NS":   "growth",
    "SONATSOFTW.NS":  "growth",
    "AFFLE.NS":       "growth",

    # ── GROWTH — Misc (4) ────────────────────────────────────────────────────
    "BALKRISIND.NS":  "growth",
    "GUJGASLTD.NS":   "growth",  # city gas dist — but private/growth segment
    "JUSTDIAL.NS":    "growth",
    "SUZLON.NS":      "growth",
}
