from datamodel import OrderDepth, TradingState, Order
from typing import List, Dict, Any
import json

class Logger:
    def __init__(self):
        self.logs = ""; self.max_log_length = 3750
    def print(self, *o, sep=" ", end="\n"): self.logs += sep.join(map(str,o))+end
    def flush(self, state, orders, conv, td):
        base = len(self.to_json([self.compress_state(state,""),self.compress_orders(orders),conv,"",""]))
        ml = (self.max_log_length-base)//3
        print(self.to_json([self.compress_state(state,self.truncate(state.traderData,ml)),
            self.compress_orders(orders),conv,self.truncate(td,ml),self.truncate(self.logs,ml)]))
        self.logs = ""
    def compress_state(self,state,td):
        return [state.timestamp,td,
            [[l.symbol,l.product,l.denomination] for l in state.listings.values()],
            [[s,o.buy_orders,o.sell_orders] for s,o in state.order_depths.items()],
            [[t.symbol,t.price,t.quantity,t.buyer,t.seller,t.timestamp] for a in state.own_trades.values() for t in a],
            [[t.symbol,t.price,t.quantity,t.buyer,t.seller,t.timestamp] for a in state.market_trades.values() for t in a],
            state.position,self.compress_obs(state.observations)]
    def compress_obs(self,obs):
        co={}
        for p,o in obs.conversionObservations.items():
            co[p]=[o.bidPrice,o.askPrice,o.transportFees,o.exportTariff,o.importTariff,o.sunlight,o.humidity]
        return [obs.plainValueObservations,co]
    def compress_orders(self,o): return [[x.symbol,x.price,x.quantity] for a in o.values() for x in a]
    def to_json(self,v): return json.dumps(v,cls=ProsperityEncoder,separators=(",",":"))
    def truncate(self,v,m): return v if len(v)<=m else v[:m-3]+"..."

class ProsperityEncoder(json.JSONEncoder):
    def default(self,o): return list(o)

logger = Logger()

# ─────────────────────────────────────────────────────────────
#  ROUND 5 — CONFIGURATION
#
#  THE ONLY EDGE: SNACKPACK_CHOCOLATE / SNACKPACK_VANILLA pairs
#  ─────────────────────────────────────────────────────────────
#
#  Discovery: CHOC + VAN = 19,941 ± 76 (cv=0.004, ADF p=0.048)
#  This is a structural pricing identity — the SUM is stationary.
#  The DIFFERENCE (spread = CHOC_mid - VAN_mid) mean-reverts.
#
#  Measured statistics from days 2-4:
#    Spread mean (mu)  = -254
#    Spread std (σ)    =  372
#
#  Entry thresholds (k=0.75):
#    SELL CHOC + BUY VAN  when spread > mu + 0.75σ = +25
#    BUY CHOC  + SELL VAN when spread < mu - 0.75σ = -533
#    EXIT position        when |spread - mu| < 0.10σ = 37
#
#  Backtest result: +43,240 over 3 days, 41 trades (k=0.75, ef=0.10)
#
#  All other 48 products:
#    Pure random walk at tick level (ACF ≈ 0)
#    Adverse selection dominates: -11 ticks/fill vs +6 ticks edge
#    Passive MM is negative EV → very conservative, tiny size only
#
#  Position limit = 10 for ALL products
# ─────────────────────────────────────────────────────────────

LIMIT = 10

# ── SNACKPACK CHOC/VAN spread parameters (calibrated from days 2-4) ──
# CHOC - VAN spread statistics
SPREAD_MU    = -254.0   # historical mean of CHOC - VAN
SPREAD_SIG   =  372.0   # historical std of CHOC - VAN
K_ENTRY      =   0.75   # entry at |spread - mu| > K_ENTRY * SPREAD_SIG
EXIT_FRAC    =   0.10   # exit at |spread - mu| < EXIT_FRAC * SPREAD_SIG

# Derived entry thresholds
ENTRY_HIGH   = SPREAD_MU + K_ENTRY * SPREAD_SIG   # = +25: sell CHOC, buy VAN
ENTRY_LOW    = SPREAD_MU - K_ENTRY * SPREAD_SIG   # = -533: buy CHOC, sell VAN
EXIT_BAND    = EXIT_FRAC * SPREAD_SIG              # = 37: exit when within this of mean

# ── Conservative MM for other products ──
MM_SKEW_F  = 8   # strong inventory skew to stay flat
MM_SIZE    = 2   # tiny size to limit adverse selection exposure

# Bot half-spreads per category (measured from price data)
BOT_HALF = {
    "GALAXY_SOUNDS": 7, "UV_VISOR": 7, "SLEEP_POD": 5,
    "TRANSLATOR": 4, "PANEL": 5, "OXYGEN_SHAKE": 6,
    "MICROCHIP": 4, "ROBOT": 3, "PEBBLES": 5, "SNACKPACK": 8,
}


class Trader:

    def run(self, state: TradingState):
        result = {}

        # Get SNACKPACK mids for pairs spread calculation
        choc_mid = self._mid(state, "SNACKPACK_CHOCOLATE")
        van_mid  = self._mid(state, "SNACKPACK_VANILLA")

        for product, depth in state.order_depths.items():
            pos = state.position.get(product, 0)

            if not depth.buy_orders or not depth.sell_orders:
                result[product] = []
                continue

            bb  = max(depth.buy_orders)
            ba  = min(depth.sell_orders)

            if product == "SNACKPACK_CHOCOLATE":
                result[product] = self._pairs_choc(depth, bb, ba, pos, choc_mid, van_mid)

            elif product == "SNACKPACK_VANILLA":
                result[product] = self._pairs_van(depth, bb, ba, pos, choc_mid, van_mid)

            else:
                half = BOT_HALF.get(
                    next((c for c in BOT_HALF if product.startswith(c)), ""), 5
                )
                result[product] = self._mm(product, depth, bb, ba, pos, half)

        logger.flush(state, result, 0, "")
        return result, 0, ""

    # ─────────────────────────────────────────────────────────
    #  SNACKPACK PAIRS — CHOCOLATE
    #
    #  Signal: spread = CHOC_mid - VAN_mid
    #
    #  When spread > ENTRY_HIGH (+25):
    #    CHOC is expensive relative to VAN → sell CHOC, buy VAN
    #  When spread < ENTRY_LOW (-533):
    #    VAN is expensive relative to CHOC → buy CHOC, sell VAN
    #  When |spread - SPREAD_MU| < EXIT_BAND (37):
    #    Spread has reverted to mean → exit
    # ─────────────────────────────────────────────────────────

    def _pairs_choc(self, depth, bb, ba, pos, choc_mid, van_mid) -> List[Order]:
        orders = []

        if choc_mid is None or van_mid is None:
            return orders

        spread = choc_mid - van_mid

        if spread > ENTRY_HIGH:
            # Sell CHOC (expensive): hit bid
            if pos > -LIMIT:
                qty = LIMIT + pos
                if qty > 0:
                    orders.append(Order("SNACKPACK_CHOCOLATE", bb, -qty))

        elif spread < ENTRY_LOW:
            # Buy CHOC (cheap): lift ask
            if pos < LIMIT:
                qty = LIMIT - pos
                if qty > 0:
                    orders.append(Order("SNACKPACK_CHOCOLATE", ba, qty))

        elif abs(spread - SPREAD_MU) < EXIT_BAND:
            # Exit: unwind position at best available price
            if pos > 0:
                orders.append(Order("SNACKPACK_CHOCOLATE", bb, -pos))
            elif pos < 0:
                orders.append(Order("SNACKPACK_CHOCOLATE", ba, -pos))

        return orders

    # ─────────────────────────────────────────────────────────
    #  SNACKPACK PAIRS — VANILLA
    #
    #  Symmetric to CHOC but with inverted position logic:
    #  When spread > ENTRY_HIGH: CHOC expensive → BUY VAN
    #  When spread < ENTRY_LOW:  VAN expensive  → SELL VAN
    # ─────────────────────────────────────────────────────────

    def _pairs_van(self, depth, bb, ba, pos, choc_mid, van_mid) -> List[Order]:
        orders = []

        if choc_mid is None or van_mid is None:
            return orders

        spread = choc_mid - van_mid

        if spread > ENTRY_HIGH:
            # Buy VAN (cheap when CHOC is expensive): lift ask
            if pos < LIMIT:
                qty = LIMIT - pos
                if qty > 0:
                    orders.append(Order("SNACKPACK_VANILLA", ba, qty))

        elif spread < ENTRY_LOW:
            # Sell VAN (expensive when CHOC is cheap): hit bid
            if pos > -LIMIT:
                qty = LIMIT + pos
                if qty > 0:
                    orders.append(Order("SNACKPACK_VANILLA", bb, -qty))

        elif abs(spread - SPREAD_MU) < EXIT_BAND:
            # Exit: unwind position
            if pos > 0:
                orders.append(Order("SNACKPACK_VANILLA", bb, -pos))
            elif pos < 0:
                orders.append(Order("SNACKPACK_VANILLA", ba, -pos))

        return orders

    # ─────────────────────────────────────────────────────────
    #  CONSERVATIVE MM — all other 48 products
    #
    #  Passive only. Size=2. Heavy skew. Hard cap near limit.
    #  Purpose: avoid losing much. The adverse selection is real
    #  (-11 ticks/fill vs +6 tick edge) so we minimise trading.
    # ─────────────────────────────────────────────────────────

    def _mm(self, product, depth, bb, ba, pos, half) -> List[Order]:
        orders = []

        ir   = pos / LIMIT
        skew = ir * MM_SKEW_F

        bid_px = round(bb + 1 - skew)   # penny-jump bot's bid
        ask_px = round(ba - 1 - skew)   # penny-jump bot's ask

        at_long_cap  = pos >= LIMIT - 2
        at_short_cap = pos <= -LIMIT + 2

        bq = 0 if at_long_cap  else min(MM_SIZE, LIMIT - pos)
        sq = 0 if at_short_cap else min(MM_SIZE, LIMIT + pos)

        if bq > 0 and bid_px >= 1 and bid_px < ask_px:
            orders.append(Order(product, bid_px,  bq))
        if sq > 0 and ask_px > bid_px:
            orders.append(Order(product, ask_px, -sq))

        return orders

    def _mid(self, state, product):
        d = state.order_depths.get(product)
        if not d or not d.buy_orders or not d.sell_orders:
            return None
        return (max(d.buy_orders) + min(d.sell_orders)) / 2.0