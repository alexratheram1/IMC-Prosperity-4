from datamodel import OrderDepth, TradingState, Order
from typing import List, Dict, Any
import json
import math
import numpy as np

# ─────────────────────────────────────────────────────────────
#  LOGGER (compressed — standard Prosperity format)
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
#    Bot MM sits at mid±8 (spread=16, mode=16, very stable)
#    Mark 14 captures 12.7 edge per trade penny-jumping
#    → Penny-jump at mid±7, take mispriced, strong skew
#
#  VELVETFRUIT_EXTRACT:
#    Hurst=0.48, mean reverting, spread=5
#    Mark 67 = informed buyer (only buys, 76% win rate, +2.24 ret@1k)
#    Mark 55 = neutral MM, Mark 49 = victim seller
#    → Random walk MM + Frankfurt-style signal (5-tick window, pos cap 40)
#
#  VEV_4000:
#    Deep ITM call, 21-tick spread, Mark 14/38 alternate
#    → BSM MM with realized vol
#
#  VEV_5200-5400:
#    Market IV >> realized vol, but gamma risk destroys PnL near expiry
#    → Skip (backtested negative)
# ─────────────────────────────────────────────────────────────

# Position limits
LIMITS = {
    "RAINFOREST_RESIN": 50, "KELP": 50, "SQUID_INK": 50,
    "EMERALDS": 50, "TOMATOES": 50,
    "ASH_COATED_OSMIUM": 80, "INTARIAN_PEPPER_ROOT": 80,
    "HYDROGEL_PACK": 200, "VELVETFRUIT_EXTRACT": 200,
}
# All VEVs have limit 300
for k in [4000,4500,5000,5100,5200,5300,5400,5500,6000,6500]:
    LIMITS[f"VEV_{k}"] = 300

# Products to actively trade and their strategy type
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
    "VEV_4000":              "vev_mm",
}
# Everything else (VEV_4500-6500) → skip

# Stable product FVs
STABLE_FV = {
    "RAINFOREST_RESIN": 10000, "SQUID_INK": 10000,
    "EMERALDS": 10000, "ASH_COATED_OSMIUM": 10000,
}

# ── HYDROGEL params ──
HP_SPREAD      = 8 #7    # penny-jump offset (bot at ±8)
HP_PASSIVE     = 10 #20   # quote size
HP_SKEW        = 8 #5    # inventory skew factor

# ── VE params ──
VE_PASSIVE     = 15 #10
VE_SKEW        = 4 #8
VE_SPREAD      = 3 #2

# ── Mark 67 signal params (Frankfurt style) ──
MARK67_NAME         = "Mark 67"
MARK67_FRESH_WINDOW = 500    # timestamps — lift ask aggressively
MARK67_POS_CAP      = 0      # no aggressive taking (bias-only is more profitable)

# ── VEV params ──
VEV_STRIKES    = {"VEV_4000":4000}  # only MM on 4000
REALIZED_VOL   = 0.345
VEV_SPREAD     = 10 #10
VEV_PASSIVE    = 4 #4

# ── Older product params ──
FLATTEN_THRESH = 30
POSITION_FRAC  = 0.8

# ── Time config ──
TS_PER_DAY     = 1_000_000
COMPETITION_ROUND = 4
IS_BACKTEST    = False
LIVE_TTE_START = {3:5, 4:4, 5:3}

# ── Olivia (older rounds) ──
OLIVIA_QTY     = 15
OLIVIA_PRODUCTS = {"SQUID_INK", "KELP", "CROISSANTS"}


# ─────────────────────────────────────────────────────────────
#  BLACK-SCHOLES
# ─────────────────────────────────────────────────────────────

def norm_cdf(x): return 0.5*(1+math.erf(x/math.sqrt(2)))

def bs_call(S,K,T,sig):
    if T<=0: return max(S-K,0.0)
    if sig<=0 or S<=0: return max(S-K,0.0)
    d1=(math.log(S/K)+0.5*sig**2*T)/(sig*math.sqrt(T))
    d2=d1-sig*math.sqrt(T)
    return S*norm_cdf(d1)-K*math.exp(-0*T)*norm_cdf(d2)


# ─────────────────────────────────────────────────────────────
#  TRADER
# ─────────────────────────────────────────────────────────────

class Trader:

    def __init__(self):
        # Persistent state (also backed by traderData for safety)
        self.olivia_signal  = {}
        self.daily_min      = {}
        self.daily_max      = {}
        self.last_day       = -999
        self.pepper_recent_high = {}
        self.trend_prices   = {}
        self.price_history  = {}
        self.ve_price       = 5250.0

        # Mark 67 signal — persisted via traderData (Frankfurt method)
        self.mark67_bought_ts = None  # last timestamp Mark 67 bought
        self.mark67_direction = 0     # 1=LONG, 0=NEUTRAL

    def bid(self): return 5002

    def run(self, state: TradingState):
        result = {}

        # ── Load persisted state from traderData ──
        self._load_trader_data(state)

        # ── Daily reset ──
        day = state.timestamp // TS_PER_DAY
        if day != self.last_day:
            self.daily_min = {}
            self.daily_max = {}
            self.olivia_signal = {}
            self.pepper_recent_high = {}
            self.mark67_bought_ts = None
            self.mark67_direction = 0
            self.last_day = day

        # ── Update signals from market trades ──
        self._update_olivia(state)
        self._update_mark67(state)

        # ── Trade each product ──
        for product, depth in state.order_depths.items():
            pos = state.position.get(product, 0)
            orders = []

            if not depth.buy_orders or not depth.sell_orders:
                result[product] = orders
                continue

            bb = max(depth.buy_orders)
            ba = min(depth.sell_orders)
            wb = min(depth.buy_orders)
            wa = max(depth.sell_orders)
            mid = (bb + ba) / 2
            lim = LIMITS.get(product, 50)

            self.daily_min[product] = min(self.daily_min.get(product, mid), mid)
            self.daily_max[product] = max(self.daily_max.get(product, mid), mid)

            strategy = STRATEGIES.get(product)
            if strategy is None:
                result[product] = orders
                continue

            # ── STABLE (Resin, Emeralds, Osmium) ──
            if strategy == "stable":
                fv = STABLE_FV[product]
                ps = 40 if lim == 80 else 8
                orders += self._take(product, depth, fv, pos, lim)
                pos = state.position.get(product, 0)
                orders += self._flatten_at_fv(product, depth, fv, pos, lim)
                pos = state.position.get(product, 0)
                orders += self._penny_jump(product, depth, fv, pos, lim, ps, 1)

            # ── RANDOM WALK (Tomatoes) ──
            elif strategy == "random_walk":
                fv = (wb + wa) / 2
                orders += self._take(product, depth, fv, pos, lim)
                pos = state.position.get(product, 0)
                orders += self._passive_quote(product, fv, pos, lim, 7, 5, 2)

            # ── TRENDING (Kelp) ──
            elif strategy == "trending":
                fv = (wb + wa) / 2
                orders += self._trending(product, depth, fv, pos, lim, 15, 5, 2)

            # ── PEPPER ROOT ──
            elif strategy == "pepper":
                fv = (wb + wa) / 2
                orders += self._pepper(product, depth, fv, pos, lim, mid)

            # ── HYDROGEL — penny-jump the bot ──
            elif strategy == "hydrogel":
                orders += self._hydrogel(product, depth, mid, pos, lim)

            # ── VE — random walk MM + Mark 67 signal ──
            elif strategy == "ve":
                fv = (wb + wa) / 2
                orders += self._ve_strategy(product, depth, fv, pos, lim, state)

            # ── VEV_4000 — BSM market making ──
            elif strategy == "vev_mm":
                orders += self._vev_mm(product, depth, pos, lim, state)

            result[product] = orders

        # ── Persist state via traderData ──
        td = self._save_trader_data()

        logger.flush(state, result, 0, td)
        return result, 0, td

    # ─────────────────────────────────────────────────────────
    #  STATE PERSISTENCE (Frankfurt method)
    #  Survives across ticks — critical for signal tracking
    # ─────────────────────────────────────────────────────────

    def _load_trader_data(self, state):
        if state.traderData:
            try:
                data = json.loads(state.traderData)
                self.mark67_bought_ts = data.get("m67b")
                self.mark67_direction = data.get("m67d", 0)
            except:
                pass

    def _save_trader_data(self):
        data = {
            "m67b": self.mark67_bought_ts,
            "m67d": self.mark67_direction,
        }
        return json.dumps(data)

    # ─────────────────────────────────────────────────────────
    #  MARK 67 DETECTION (Frankfurt-style)
    #
    #  Mark 67 = informed buyer on VE:
    #    - Only buys, never sells
    #    - 76% hit rate, +2.24 avg return at 1000 timestamps
    #    - Always lifts the ask (aggressive taker)
    #
    #  Strategy (from Frankfurt + backtesting):
    #    - DON'T take aggressively (spread too wide, loses money)
    #    - When direction LONG: widen ask by +8 (hold long, don't sell)
    #    - This preserves inventory gains from Mark 67's prediction
    #    - Always run MM underneath for natural position management
    # ─────────────────────────────────────────────────────────

    def _update_mark67(self, state):
        if "VELVETFRUIT_EXTRACT" not in state.market_trades:
            return
        for trade in state.market_trades["VELVETFRUIT_EXTRACT"]:
            if hasattr(trade, 'buyer') and trade.buyer == MARK67_NAME:
                self.mark67_bought_ts = trade.timestamp
                self.mark67_direction = 1  # LONG

    def _ve_strategy(self, product, depth, fv, pos, lim, state):
        orders = []
        bb = max(depth.buy_orders)
        ba = min(depth.sell_orders)

        # ── Check if Mark 67 signal is fresh ──
        signal_fresh = (
            self.mark67_bought_ts is not None and
            self.mark67_bought_ts + MARK67_FRESH_WINDOW >= state.timestamp
        )

        if signal_fresh and pos < MARK67_POS_CAP:
            # Frankfurt Kelp method: lift the ask aggressively
            buy_qty = min(MARK67_POS_CAP - pos, lim - pos)
            if buy_qty > 0:
                # Take all available asks
                for ask_price in sorted(depth.sell_orders):
                    tq = min(abs(depth.sell_orders[ask_price]), buy_qty)
                    if tq > 0:
                        orders.append(Order(product, ask_price, tq))
                        buy_qty -= tq
                        pos += tq
                    if buy_qty <= 0:
                        break

        # ── Always run MM underneath ──
        # When direction is LONG: widen ask slightly (don't sell eagerly)
        # This preserves our long from the signal
        spread = VE_SPREAD
        skew_factor = VE_SKEW

        if self.mark67_direction == 1 and pos > 0:
            # Bias: don't sell at tight spread when we believe price is going up
            ask_spread = spread + 8  # much wider ask — hold long position
            bid_spread = spread      # normal bid
        else:
            ask_spread = spread
            bid_spread = spread

        # Take mispriced
        for ask_price in sorted(depth.sell_orders):
            if ask_price <= fv:
                qty = min(abs(depth.sell_orders[ask_price]), lim - pos)
                if qty > 0:
                    orders.append(Order(product, ask_price, qty))
                    pos += qty
        for bid_price in sorted(depth.buy_orders, reverse=True):
            if bid_price > fv:
                qty = min(abs(depth.buy_orders[bid_price]), lim + pos)
                if qty > 0:
                    orders.append(Order(product, bid_price, -qty))
                    pos -= qty

        # Passive quote with inventory skew
        inv_ratio = pos / lim
        skew = inv_ratio * skew_factor

        bid_px = round(fv - bid_spread - skew)
        ask_px = round(fv + ask_spread - skew)

        buy_qty = min(VE_PASSIVE, lim - pos)
        sell_qty = min(VE_PASSIVE, lim + pos)

        if buy_qty > 0:
            orders.append(Order(product, bid_px, buy_qty))
        if sell_qty > 0:
            orders.append(Order(product, ask_px, -sell_qty))

        return orders

    # ─────────────────────────────────────────────────────────
    #  HYDROGEL MM
    #  Bot at mid±8, we penny-jump at mid±7
    #  Take anything mispriced vs mid
    # ─────────────────────────────────────────────────────────

    def _hydrogel(self, product, depth, mid, pos, lim):
        orders = []
        fv = mid

        # Take mispriced (>1 tick edge)
        for ap in sorted(depth.sell_orders):
            if ap < fv - 1:
                q = min(abs(depth.sell_orders[ap]), lim - pos)
                if q > 0:
                    orders.append(Order(product, ap, q))
                    pos += q
        for bp in sorted(depth.buy_orders, reverse=True):
            if bp > fv + 1:
                q = min(abs(depth.buy_orders[bp]), lim + pos)
                if q > 0:
                    orders.append(Order(product, bp, -q))
                    pos -= q

        # Penny-jump with skew
        ir = pos / lim
        sk = ir * HP_SKEW
        bid_px = round(fv - HP_SPREAD - sk)
        ask_px = round(fv + HP_SPREAD - sk)
        bq = min(HP_PASSIVE, lim - pos)
        sq = min(HP_PASSIVE, lim + pos)
        if bq > 0: orders.append(Order(product, bid_px, bq))
        if sq > 0: orders.append(Order(product, ask_px, -sq))
        return orders

    # ─────────────────────────────────────────────────────────
    #  VEV_4000 — BSM market making with realized vol
    # ─────────────────────────────────────────────────────────

    def _vev_mm(self, product, depth, pos, lim, state):
        orders = []
        K = VEV_STRIKES.get(product, 4000)
        ve = self._get_ve(state)
        tte = self._get_tte(state)
        fv = bs_call(ve, K, tte, REALIZED_VOL)
        if fv < 1:
            return orders

        # Take mispriced
        for a in sorted(depth.sell_orders):
            if a >= fv - 2: break
            q = min(abs(depth.sell_orders[a]), lim - pos)
            if q > 0: orders.append(Order(product, a, q)); pos += q
        for b in sorted(depth.buy_orders, reverse=True):
            if b <= fv + 2: break
            q = min(abs(depth.buy_orders[b]), lim + pos)
            if q > 0: orders.append(Order(product, b, -q)); pos -= q

        # Passive quote
        bp = max(1, round(fv - VEV_SPREAD))
        ap = round(fv + VEV_SPREAD)
        bq = min(VEV_PASSIVE, lim - pos)
        sq = min(VEV_PASSIVE, lim + pos)
        if bq > 0: orders.append(Order(product, bp, bq))
        if sq > 0: orders.append(Order(product, ap, -sq))
        return orders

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
                if hasattr(t, 'buyer') and t.buyer == 'Olivia':
                    self.olivia_signal[prod] = 'BUY'; continue
                if hasattr(t, 'seller') and t.seller == 'Olivia':
                    self.olivia_signal[prod] = 'SELL'; continue
                if q != OLIVIA_QTY: continue
                if dmin is not None and p <= dmin:
                    self.olivia_signal[prod] = 'BUY'
                elif dmax is not None and p >= dmax:
                    self.olivia_signal[prod] = 'SELL'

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
                orders.append(Order(product, fi, -q))
                orders.append(Order(product, fi + 3, -q))
        elif pos < -FLATTEN_THRESH and fi in depth.sell_orders:
            q = min(abs(depth.sell_orders[fi]), abs(pos) - FLATTEN_THRESH)
            if q > 0:
                orders.append(Order(product, fi, q))
                orders.append(Order(product, fi - 3, q))
        return orders

    def _penny_jump(self, product, depth, fv, pos, lim, ps, sf):
        orders = []
        ir = pos / lim
        sk = ir * sf
        bp = round(fv - 7 - sk)
        ap = round(fv + 7 - sk)
        bq = min(ps, lim - pos)
        sq = min(ps, lim + pos)
        if bq > 0: orders.append(Order(product, bp, bq))
        if sq > 0: orders.append(Order(product, ap, -sq))
        return orders

    def _passive_quote(self, product, fv, pos, lim, ps, sf, sp):
        orders = []
        ir = pos / lim
        sk = ir * sf
        bp = round(fv - sp - sk)
        ap = round(fv + sp - sk)
        bq = min(ps, lim - pos)
        sq = min(ps, lim + pos)
        if bq > 0: orders.append(Order(product, bp, bq))
        if sq > 0: orders.append(Order(product, ap, -sq))
        return orders

    def _trending(self, product, depth, fv, pos, lim, ps, sf, sp):
        orders = []
        if product not in self.trend_prices:
            self.trend_prices[product] = []
        self.trend_prices[product].append(fv)
        prices = self.trend_prices[product]

        if len(prices) < 10:
            orders += self._passive_quote(product, fv, pos, lim, ps, sf, sp)
            return orders

        mom = prices[-1] - prices[-10]
        ir = pos / lim
        sk = ir * sf

        if mom > 0:
            bp = round(fv - sp - sk)
            bq = min(ps, lim - pos)
            if bq > 0: orders.append(Order(product, bp, bq))
            for ap in sorted(depth.sell_orders):
                if ap < fv:
                    q = min(abs(depth.sell_orders[ap]), lim - pos)
                    if q > 0: orders.append(Order(product, ap, q)); pos += q
        elif mom < 0:
            ap = round(fv + sp - sk)
            sq = min(ps, lim + pos)
            if sq > 0: orders.append(Order(product, ap, -sq))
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

    # ─────────────────────────────────────────────────────────
    #  VEV HELPERS
    # ─────────────────────────────────────────────────────────

    def _get_tte(self, state):
        if IS_BACKTEST:
            d = state.timestamp // TS_PER_DAY
            tf = (state.timestamp % TS_PER_DAY) / TS_PER_DAY
            return max(0.01, 4.0 - d - tf) / 365.0
        st = LIVE_TTE_START.get(COMPETITION_ROUND, 4)
        return max(0.01, st - state.timestamp / TS_PER_DAY) / 365.0

    def _get_ve(self, state):
        if "VELVETFRUIT_EXTRACT" not in state.order_depths:
            return self.ve_price
        d = state.order_depths["VELVETFRUIT_EXTRACT"]
        if not d.buy_orders or not d.sell_orders:
            return self.ve_price
        self.ve_price = (max(d.buy_orders) + min(d.sell_orders)) / 2.0
        return self.ve_price