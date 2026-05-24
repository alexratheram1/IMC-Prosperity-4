from datamodel import OrderDepth, TradingState, Order
from typing import List, Dict, Any
import json
import math
import numpy as np

# ─────────────────────────────────────────────────────────────
#  LOGGER
# ─────────────────────────────────────────────────────────────

class Logger:
    def __init__(self) -> None:
        self.logs = ""
        self.max_log_length = 3750
    def print(self, *objects, sep=" ", end="\n"):
        self.logs += sep.join(map(str, objects)) + end
    def flush(self, state, orders, conversions, trader_data):
        base = len(self.to_json([self.compress_state(state,""),self.compress_orders(orders),conversions,"",""]))
        ml = (self.max_log_length - base) // 3
        print(self.to_json([self.compress_state(state,self.truncate(state.traderData,ml)),
            self.compress_orders(orders),conversions,self.truncate(trader_data,ml),self.truncate(self.logs,ml)]))
        self.logs = ""
    def compress_state(self, state, td):
        return [state.timestamp,td,[[l.symbol,l.product,l.denomination] for l in state.listings.values()],
            [[s,o.buy_orders,o.sell_orders] for s,o in state.order_depths.items()],
            [[t.symbol,t.price,t.quantity,t.buyer,t.seller,t.timestamp] for a in state.own_trades.values() for t in a],
            [[t.symbol,t.price,t.quantity,t.buyer,t.seller,t.timestamp] for a in state.market_trades.values() for t in a],
            state.position,self.compress_obs(state.observations)]
    def compress_obs(self, obs):
        co={}
        for p,o in obs.conversionObservations.items():
            co[p]=[o.bidPrice,o.askPrice,o.transportFees,o.exportTariff,o.importTariff,o.sunlight,o.humidity]
        return [obs.plainValueObservations,co]
    def compress_orders(self, o): return [[x.symbol,x.price,x.quantity] for a in o.values() for x in a]
    def to_json(self, v): return json.dumps(v,cls=ProsperityEncoder,separators=(",",":"))
    def truncate(self, v, m): return v if len(v)<=m else v[:m-3]+"..."

class ProsperityEncoder(json.JSONEncoder):
    def default(self, o): return list(o)

logger = Logger()


# ─────────────────────────────────────────────────────────────
#  CONFIGURATION
#
#  Intelligence summary (from data analysis):
#
#  HYDROGEL_PACK:
#    Hurst=0.47, mean reverting around floating mid
#    Bot MM sits at mid±8 (spread=16, perfectly stable across all 3 days)
#    → Penny-jump at mid±7, take mispriced >1 tick, skew_factor=5
#
#  VELVETFRUIT_EXTRACT:
#    Hurst=0.48, mean reverting, bot spread=5
#    Mark 67 = informed buyer only, 76% win@t+1000, +2.24 delta, n=165
#    Signal decays: 59% @t+5000, 54% @t+10000 — window must be short
#    → MM + widen ask for 5000 ts after Mark 67 buy
#    → No aggressive taking (spread too wide to profit on taker side)
#
#  VEV_4000:  deep ITM, bot spread=21 (bot at ±10.5) → quote ±8, take <fv-2
#  VEV_4500:  ITM,      bot spread=16 (bot at ±8)    → quote ±7, take <fv-2
#  VEV_5000:  near ATM, bot spread=6  (bot at ±3)    → quote ±2, take <fv-1
#  VEV_5100:  near ATM, bot spread=4  (bot at ±2)    → quote ±1 (marginal)
#  VEV_5200+: spreads 1-3, gamma risk near expiry → skip
# ─────────────────────────────────────────────────────────────

# Position limits
LIMITS = {
    "RAINFOREST_RESIN": 50, "KELP": 50, "SQUID_INK": 50,
    "EMERALDS": 50, "TOMATOES": 50,
    "ASH_COATED_OSMIUM": 80, "INTARIAN_PEPPER_ROOT": 80,
    "HYDROGEL_PACK": 200, "VELVETFRUIT_EXTRACT": 200,
}
for k in [4000,4500,5000,5100,5200,5300,5400,5500,6000,6500]:
    LIMITS[f"VEV_{k}"] = 300

# Strategy dispatch
STRATEGIES = {
    "RAINFOREST_RESIN":      "stable",
    "KELP":                  "trending",
    "SQUID_INK":             "stable",
    "EMERALDS":              "stable",
    "TOMATOES":              "random_walk",
    "ASH_COATED_OSMIUM":     "stable",
    "INTARIAN_PEPPER_ROOT":  "pepper",
    "HYDROGEL_PACK":         "hydrogel",
    "VELVETFRUIT_EXTRACT":   "ve",
    # VEVs handled below with per-product config
}

STABLE_FV = {
    "RAINFOREST_RESIN": 10000, "SQUID_INK": 10000,
    "EMERALDS": 10000, "ASH_COATED_OSMIUM": 10000,
}

# ── HYDROGEL params (bot confirmed at mid±8 all 3 days) ──
HP_SPREAD  = 7    # penny-jump inside bot's ±8
HP_PASSIVE = 20   # quote size per side
HP_SKEW    = 5    # inventory skew factor

# ── VE params ──
VE_PASSIVE    = 10
VE_SKEW       = 25   # was 8 — needs to be strong enough to actually slow accumulation
                      # at pos=60, lim=200: skew=25*(60/200)=7.5 ticks → bid at fv-9.5
VE_SPREAD     = 2
VE_MAX_POS    = 60   # hard cap: stop quoting accumulating side above this

# ── Mark 67 signal ──
MARK67_NAME         = "Mark 67"
# FIX: was 500 — signal peaks at t+1000 (76% win) and stays useful to t+5000 (59%)
MARK67_ASK_WINDOW   = 5000   # widen ask for this many ts after Mark 67 buys
MARK67_ASK_WIDEN    = 8      # extra ticks added to ask spread when signal is live

# ── VEV config: (strike, quote_spread, take_edge, passive_size, skew_factor) ──
# Only include VEVs where BSM calibration is <1 tick error.
# Deep ITM options: time value ≈ 0, BSM ≈ intrinsic → vol sensitivity low → safe.
# Near-ATM (VEV_5000+): vol sensitivity high, BSM overprices by 4+ ticks → skip.
VEV_CONFIG = {
    # bot spread=21, bot at ±10.5 → quote ±8 (BSM error <0.1 tick)
    "VEV_4000": {"K": 4000, "spread": 8, "take_edge": 2, "passive": 8, "skew": 2},
    # bot spread=16, bot at ±8    → quote ±7 (BSM error <0.1 tick)
    "VEV_4500": {"K": 4500, "spread": 7, "take_edge": 2, "passive": 8, "skew": 2},
}

# Realized vol calibrated from VE price data (annualised)
REALIZED_VOL = 0.345

# ── Older product params ──
FLATTEN_THRESH = 30
POSITION_FRAC  = 0.8
OLIVIA_QTY     = 15
OLIVIA_PRODUCTS = {"SQUID_INK", "KELP", "CROISSANTS"}

# ── Time config ──
TS_PER_DAY        = 1_000_000
COMPETITION_ROUND = 4
IS_BACKTEST       = False   # ← FALSE for live submission
LIVE_TTE_START    = {3: 5, 4: 4, 5: 3}


# ─────────────────────────────────────────────────────────────
#  BLACK-SCHOLES
# ─────────────────────────────────────────────────────────────

def norm_cdf(x): return 0.5*(1+math.erf(x/math.sqrt(2)))

def bs_call(S, K, T, sig):
    if T <= 0:   return max(S-K, 0.0)
    if sig <= 0 or S <= 0: return max(S-K, 0.0)
    d1 = (math.log(S/K) + 0.5*sig**2*T) / (sig*math.sqrt(T))
    d2 = d1 - sig*math.sqrt(T)
    return S*norm_cdf(d1) - K*norm_cdf(d2)


# ─────────────────────────────────────────────────────────────
#  TRADER
# ─────────────────────────────────────────────────────────────

class Trader:

    def __init__(self):
        self.olivia_signal      = {}
        self.daily_min          = {}
        self.daily_max          = {}
        self.last_day           = -999
        self.pepper_recent_high = {}
        self.trend_prices       = {}
        self.ve_price           = 5250.0

        # Mark 67 — persisted via traderData so it survives ticks
        self.mark67_last_ts     = None  # timestamp of most recent Mark 67 buy
        # (no direction flag needed — we derive it from mark67_last_ts freshness)

    # ─────────────────────────────────────────────────────────
    #  MAIN LOOP
    # ─────────────────────────────────────────────────────────

    def run(self, state: TradingState):
        result = {}

        self._load_state(state)

        day = state.timestamp // TS_PER_DAY
        if day != self.last_day:
            self.daily_min          = {}
            self.daily_max          = {}
            self.olivia_signal      = {}
            self.pepper_recent_high = {}
            self.mark67_last_ts     = None   # reset signal each day
            self.last_day           = day

        self._update_olivia(state)
        self._update_mark67(state)

        for product, depth in state.order_depths.items():
            pos = state.position.get(product, 0)
            orders = []

            if not depth.buy_orders or not depth.sell_orders:
                result[product] = orders
                continue

            bb  = max(depth.buy_orders)
            ba  = min(depth.sell_orders)
            wb  = min(depth.buy_orders)
            wa  = max(depth.sell_orders)
            mid = (bb + ba) / 2
            lim = LIMITS.get(product, 50)

            self.daily_min[product] = min(self.daily_min.get(product, mid), mid)
            self.daily_max[product] = max(self.daily_max.get(product, mid), mid)

            strategy = STRATEGIES.get(product)

            if strategy == "stable":
                fv = STABLE_FV[product]
                ps = 40 if lim == 80 else 8
                orders += self._take(product, depth, fv, pos, lim)
                pos = state.position.get(product, 0)
                orders += self._flatten_at_fv(product, depth, fv, pos, lim)
                pos = state.position.get(product, 0)
                orders += self._penny_jump(product, depth, fv, pos, lim, ps, 1)

            elif strategy == "random_walk":
                fv = (wb + wa) / 2
                orders += self._take(product, depth, fv, pos, lim)
                pos = state.position.get(product, 0)
                orders += self._passive_quote(product, fv, pos, lim, 7, 5, 2)

            elif strategy == "trending":
                fv = (wb + wa) / 2
                orders += self._trending(product, depth, fv, pos, lim, 15, 5, 2)

            elif strategy == "pepper":
                fv = (wb + wa) / 2
                orders += self._pepper(product, depth, fv, pos, lim, mid)

            elif strategy == "hydrogel":
                orders += self._hydrogel(product, depth, mid, pos, lim)

            elif strategy == "ve":
                # CRITICAL FIX: use best_mid (bb+ba)/2, NOT worst_mid (wb+wa)/2.
                # With worst_mid on a 3-level book: wb=5292, wa=5302 → fv=5297
                # → _take fires at best_ask=5295, we cross the spread EVERY TICK.
                # With best_mid: bb=5295, ba=5298 → fv=5296.5 → no take. Correct.
                fv = (bb + ba) / 2
                orders += self._ve(product, depth, fv, mid, pos, lim, state.timestamp)

            # VEVs handled below
            elif product in VEV_CONFIG:
                orders += self._vev_mm(product, depth, pos, lim, state)

            result[product] = orders

        td = self._save_state()
        logger.flush(state, result, 0, td)
        return result, 0, td

    # ─────────────────────────────────────────────────────────
    #  STATE PERSISTENCE
    # ─────────────────────────────────────────────────────────

    def _load_state(self, state):
        if state.traderData:
            try:
                d = json.loads(state.traderData)
                self.mark67_last_ts = d.get("m67")
            except:
                pass

    def _save_state(self):
        return json.dumps({"m67": self.mark67_last_ts})

    # ─────────────────────────────────────────────────────────
    #  MARK 67 SIGNAL
    #
    #  Data analysis (n=165 trades across 3 days):
    #    t+1000:  76% win rate, +2.24 mean delta  ← peak
    #    t+5000:  59% win rate, +1.92 mean delta
    #    t+10000: 54% win rate, +1.48 mean delta  ← fades to noise
    #
    #  Decision: widen ask for MARK67_ASK_WINDOW=5000 ts after buy.
    #  No aggressive taking — VE spread of 5 means crossing it eats
    #  all the edge. Let the signal work through passive inventory.
    # ─────────────────────────────────────────────────────────

    def _update_mark67(self, state):
        if "VELVETFRUIT_EXTRACT" not in state.market_trades:
            return
        for t in state.market_trades["VELVETFRUIT_EXTRACT"]:
            if getattr(t, 'buyer', None) == MARK67_NAME:
                self.mark67_last_ts = t.timestamp

    def _ve(self, product, depth, fv, mid, pos, lim, current_ts):
        orders = []

        # Determine signal freshness
        signal_age = (current_ts - self.mark67_last_ts) if self.mark67_last_ts is not None else float('inf')
        signal_live = signal_age <= MARK67_ASK_WINDOW

        # Take mispriced (using best-mid FV so we only cross obvious mispricings)
        for ap in sorted(depth.sell_orders):
            if ap <= fv:
                q = min(abs(depth.sell_orders[ap]), lim - pos)
                if q > 0:
                    orders.append(Order(product, ap, q))
                    pos += q
        for bp in sorted(depth.buy_orders, reverse=True):
            if bp > fv:
                q = min(abs(depth.buy_orders[bp]), lim + pos)
                if q > 0:
                    orders.append(Order(product, bp, -q))
                    pos -= q

        # Passive quote with inventory skew
        # When Mark 67 signal is live: widen ask to hold long inventory
        ir = pos / lim
        sk = ir * VE_SKEW

        bid_sp = VE_SPREAD
        ask_sp = VE_SPREAD + (MARK67_ASK_WIDEN if signal_live and pos > 0 else 0)

        bid_px = round(fv - bid_sp - sk)
        ask_px = round(fv + ask_sp - sk)

        # Hard cap: stop quoting the accumulating side if already at position limit
        long_capped  = pos >=  VE_MAX_POS
        short_capped = pos <= -VE_MAX_POS

        bq = 0 if long_capped  else min(VE_PASSIVE, lim - pos)
        sq = 0 if short_capped else min(VE_PASSIVE, lim + pos)

        if bq > 0: orders.append(Order(product, bid_px,  bq))
        if sq > 0: orders.append(Order(product, ask_px, -sq))

        return orders

    # ─────────────────────────────────────────────────────────
    #  HYDROGEL MM
    #  Bot confirmed at mid±8 across all 3 days (spread=16 stable)
    #  Penny-jump at mid±7
    # ─────────────────────────────────────────────────────────

    def _hydrogel(self, product, depth, mid, pos, lim):
        orders = []
        fv = mid

        # Take anything >1 tick below/above fair value
        for ap in sorted(depth.sell_orders):
            if ap >= fv - 1: break
            q = min(abs(depth.sell_orders[ap]), lim - pos)
            if q > 0:
                orders.append(Order(product, ap, q))
                pos += q
        for bp in sorted(depth.buy_orders, reverse=True):
            if bp <= fv + 1: break
            q = min(abs(depth.buy_orders[bp]), lim + pos)
            if q > 0:
                orders.append(Order(product, bp, -q))
                pos -= q

        # Penny-jump the bot with inventory skew
        ir = pos / lim
        sk = ir * HP_SKEW
        bid_px = round(fv - HP_SPREAD - sk)
        ask_px = round(fv + HP_SPREAD - sk)

        bq = min(HP_PASSIVE, lim - pos)
        sq = min(HP_PASSIVE, lim + pos)
        if bq > 0: orders.append(Order(product, bid_px,  bq))
        if sq > 0: orders.append(Order(product, ask_px, -sq))

        return orders

    # ─────────────────────────────────────────────────────────
    #  VEV BSM MARKET MAKING
    #
    #  Each VEV has its own spread/edge config (VEV_CONFIG).
    #  Inventory skew added to prevent one-sided accumulation.
    # ─────────────────────────────────────────────────────────

    def _vev_mm(self, product, depth, pos, lim, state):
        orders = []
        cfg = VEV_CONFIG[product]
        K        = cfg["K"]
        spread   = cfg["spread"]
        take_edge = cfg["take_edge"]
        passive  = cfg["passive"]
        skew_f   = cfg["skew"]

        ve  = self._get_ve(state)
        tte = self._get_tte(state)
        fv  = bs_call(ve, K, tte, REALIZED_VOL)

        if fv < 1:
            return orders

        # Take when mispriced by more than take_edge ticks
        for a in sorted(depth.sell_orders):
            if a >= fv - take_edge: break
            q = min(abs(depth.sell_orders[a]), lim - pos)
            if q > 0: orders.append(Order(product, a, q)); pos += q

        for b in sorted(depth.buy_orders, reverse=True):
            if b <= fv + take_edge: break
            q = min(abs(depth.buy_orders[b]), lim + pos)
            if q > 0: orders.append(Order(product, b, -q)); pos -= q

        # Passive quote with inventory skew
        # FIX: was quoting symmetrically regardless of position
        ir = pos / lim
        sk = ir * skew_f

        bp = max(1, round(fv - spread - sk))
        ap = max(bp + 1, round(fv + spread - sk))

        bq = min(passive, lim - pos)
        sq = min(passive, lim + pos)
        if bq > 0: orders.append(Order(product, bp,  bq))
        if sq > 0: orders.append(Order(product, ap, -sq))

        return orders

    # ─────────────────────────────────────────────────────────
    #  VEV HELPERS
    # ─────────────────────────────────────────────────────────

    def _get_tte(self, state):
        # FIX: IS_BACKTEST=True was live-submitted before.
        # With IS_BACKTEST=False, TTE counts down from LIVE_TTE_START correctly.
        if IS_BACKTEST:
            d  = state.timestamp // TS_PER_DAY
            tf = (state.timestamp % TS_PER_DAY) / TS_PER_DAY
            return max(0.01, 4.0 - d - tf) / 365.0
        start = LIVE_TTE_START.get(COMPETITION_ROUND, 4)
        return max(0.01, start - state.timestamp / TS_PER_DAY) / 365.0

    def _get_ve(self, state):
        if "VELVETFRUIT_EXTRACT" not in state.order_depths:
            return self.ve_price
        d = state.order_depths["VELVETFRUIT_EXTRACT"]
        if not d.buy_orders or not d.sell_orders:
            return self.ve_price
        self.ve_price = (max(d.buy_orders) + min(d.sell_orders)) / 2.0
        return self.ve_price

    # ─────────────────────────────────────────────────────────
    #  OLIVIA DETECTION (older rounds)
    # ─────────────────────────────────────────────────────────

    def _update_olivia(self, state):
        for prod, trs in state.market_trades.items():
            if prod not in OLIVIA_PRODUCTS: continue
            dmin = self.daily_min.get(prod)
            dmax = self.daily_max.get(prod)
            for t in trs:
                q = abs(t.quantity); p = t.price
                if getattr(t, 'buyer', None)  == 'Olivia': self.olivia_signal[prod] = 'BUY';  continue
                if getattr(t, 'seller', None) == 'Olivia': self.olivia_signal[prod] = 'SELL'; continue
                if q != OLIVIA_QTY: continue
                if dmin is not None and p <= dmin: self.olivia_signal[prod] = 'BUY'
                elif dmax is not None and p >= dmax: self.olivia_signal[prod] = 'SELL'

    # ─────────────────────────────────────────────────────────
    #  CORE BUILDING BLOCKS
    # ─────────────────────────────────────────────────────────

    def _take(self, product, depth, fv, pos, lim):
        orders = []
        for ap in sorted(depth.sell_orders):
            if ap <= fv:
                q = min(abs(depth.sell_orders[ap]), lim - pos)
                if q > 0: orders.append(Order(product, ap, q)); pos += q
        for bp in sorted(depth.buy_orders, reverse=True):
            if bp > fv:
                q = min(abs(depth.buy_orders[bp]), lim + pos)
                if q > 0: orders.append(Order(product, bp, -q)); pos -= q
        return orders

    def _flatten_at_fv(self, product, depth, fv, pos, lim):
        orders = []
        if abs(pos) <= FLATTEN_THRESH: return orders
        fi = round(fv)
        if pos > FLATTEN_THRESH and fi in depth.buy_orders:
            q = min(abs(depth.buy_orders[fi]), pos - FLATTEN_THRESH)
            if q > 0:
                orders.append(Order(product, fi,     -q))
                orders.append(Order(product, fi + 3, -q))
        elif pos < -FLATTEN_THRESH and fi in depth.sell_orders:
            q = min(abs(depth.sell_orders[fi]), abs(pos) - FLATTEN_THRESH)
            if q > 0:
                orders.append(Order(product, fi,     q))
                orders.append(Order(product, fi - 3, q))
        return orders

    def _penny_jump(self, product, depth, fv, pos, lim, ps, sf):
        ir = pos / lim; sk = ir * sf
        bp = round(fv - 7 - sk); ap = round(fv + 7 - sk)
        bq = min(ps, lim - pos); sq = min(ps, lim + pos)
        orders = []
        if bq > 0: orders.append(Order(product, bp,  bq))
        if sq > 0: orders.append(Order(product, ap, -sq))
        return orders

    def _passive_quote(self, product, fv, pos, lim, ps, sf, sp):
        ir = pos / lim; sk = ir * sf
        bp = round(fv - sp - sk); ap = round(fv + sp - sk)
        bq = min(ps, lim - pos); sq = min(ps, lim + pos)
        orders = []
        if bq > 0: orders.append(Order(product, bp,  bq))
        if sq > 0: orders.append(Order(product, ap, -sq))
        return orders

    def _trending(self, product, depth, fv, pos, lim, ps, sf, sp):
        orders = []
        if product not in self.trend_prices:
            self.trend_prices[product] = []
        self.trend_prices[product].append(fv)
        prices = self.trend_prices[product]

        if len(prices) < 10:
            return self._passive_quote(product, fv, pos, lim, ps, sf, sp)

        mom = prices[-1] - prices[-10]
        ir = pos / lim; sk = ir * sf

        if mom > 0:
            bq = min(ps, lim - pos)
            if bq > 0: orders.append(Order(product, round(fv - sp - sk), bq))
            for ap in sorted(depth.sell_orders):
                if ap < fv:
                    q = min(abs(depth.sell_orders[ap]), lim - pos)
                    if q > 0: orders.append(Order(product, ap, q)); pos += q
        elif mom < 0:
            sq = min(ps, lim + pos)
            if sq > 0: orders.append(Order(product, round(fv + sp - sk), -sq))
            for bp in sorted(depth.buy_orders, reverse=True):
                if bp > fv:
                    q = min(abs(depth.buy_orders[bp]), lim + pos)
                    if q > 0: orders.append(Order(product, bp, -q)); pos -= q

        if abs(pos) / lim > POSITION_FRAC:
            orders += self._passive_quote(product, fv, pos, lim, ps, sf, sp)
        return orders

    def _pepper(self, product, depth, fv, pos, lim, mid):
        orders = []
        if product not in self.pepper_recent_high:
            self.pepper_recent_high[product] = mid
        if mid > self.pepper_recent_high[product]:
            self.pepper_recent_high[product] = mid

        dd = self.pepper_recent_high[product] - mid
        if dd < 25:
            q = lim - pos
            if q > 0 and depth.sell_orders:
                ba = min(depth.sell_orders)
                tq = min(q, abs(depth.sell_orders[ba]))
                if tq > 0: orders.append(Order(product, ba, tq))
        else:
            if pos > 0:
                q = min(pos, abs(depth.buy_orders.get(max(depth.buy_orders), 0)))
                if q > 0: orders.append(Order(product, max(depth.buy_orders), -q))
            orders += self._trending(product, depth, fv, pos, lim, 12, 3, 2)
        return orders