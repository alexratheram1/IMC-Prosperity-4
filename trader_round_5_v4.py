from datamodel import OrderDepth, TradingState, Order
from typing import List, Dict, Any
from collections import deque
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

# ═════════════════════════════════════════════════════════════════
#  ROUND 5 — V4
#
#  V4 = V1 (proven 11,485) + ONE addition: RASP/STRAW pair with rolling σ.
#
#  History:
#    V1: 11,485   simple MM + CHOC/VAN pair only
#    V2:  9,138   added basket arb on PEBBLES → killed by XL drift
#    V3:  9,538   reverted basket, added trend brake → brake too aggressive
#    V4:          drop trend brake, keep RASP/STRAW (which earned +2861)
#
#  Why dropping the trend brake matters:
#    Threshold 25 ticks / 50 ts triggered on 70-90% of timestamps because
#    typical 50-tick momentum is 30-150 ticks. The brake was effectively
#    blocking ~50% of all simple-MM fills (median trade count 18 → 10).
#
#  Why keeping RASP/STRAW matters:
#    V3 logs prove it works: 16 trades of size 10, +1,886 vs V1's -326.
#    V1 was treating RASP as simple MM and got adversely selected.
#
#  Position limit = 10
# ═════════════════════════════════════════════════════════════════

LIMIT = 10

# ── CHOC/VAN pair (V1 winner, unchanged) ──────────────────────
CV_MU       = -254.0
CV_SIG      =  372.0
CV_K_IN     =   0.75
CV_K_OUT    =   0.10
CV_HIGH     = CV_MU + CV_K_IN  * CV_SIG
CV_LOW      = CV_MU - CV_K_IN  * CV_SIG
CV_EXIT     = CV_K_OUT * CV_SIG

# ── RASP/STRAW pair: rolling σ (V3 winner, retained) ──────────
RS_WINDOW   = 1000
RS_MIN_OBS  = 200
RS_K_IN     = 0.75
RS_K_OUT    = 0.10
RS_FALLBACK_MU  = -629.0
RS_FALLBACK_SIG = 200.0

# ── Conservative MM (V1, unchanged) ───────────────────────────
MM_SKEW_F   = 8
MM_SIZE     = 2

BOT_HALF = {
    "GALAXY_SOUNDS": 7, "UV_VISOR": 7, "SLEEP_POD": 5,
    "TRANSLATOR": 4, "PANEL": 5, "OXYGEN_SHAKE": 6,
    "MICROCHIP": 4, "ROBOT": 3, "PEBBLES": 5, "SNACKPACK": 8,
}


class Trader:

    def __init__(self):
        self.rs_spreads: deque = deque(maxlen=RS_WINDOW)
        self.rs_sum  = 0.0
        self.rs_sum2 = 0.0

    def run(self, state: TradingState):
        result = {}

        choc_mid  = self._mid(state, "SNACKPACK_CHOCOLATE")
        van_mid   = self._mid(state, "SNACKPACK_VANILLA")
        rasp_mid  = self._mid(state, "SNACKPACK_RASPBERRY")
        straw_mid = self._mid(state, "SNACKPACK_STRAWBERRY")

        if rasp_mid is not None and straw_mid is not None:
            new_spread = rasp_mid - straw_mid
            if len(self.rs_spreads) == RS_WINDOW:
                old = self.rs_spreads[0]
                self.rs_sum  -= old
                self.rs_sum2 -= old * old
            self.rs_spreads.append(new_spread)
            self.rs_sum  += new_spread
            self.rs_sum2 += new_spread * new_spread

        for product, depth in state.order_depths.items():
            pos = state.position.get(product, 0)

            if not depth.buy_orders or not depth.sell_orders:
                result[product] = []
                continue

            bb = max(depth.buy_orders)
            ba = min(depth.sell_orders)

            if product == "SNACKPACK_CHOCOLATE":
                result[product] = self._pair_leg(
                    product, bb, ba, pos, choc_mid, van_mid,
                    CV_MU, CV_HIGH, CV_LOW, CV_EXIT, is_a=True,
                )

            elif product == "SNACKPACK_VANILLA":
                result[product] = self._pair_leg(
                    product, bb, ba, pos, choc_mid, van_mid,
                    CV_MU, CV_HIGH, CV_LOW, CV_EXIT, is_a=False,
                )

            elif product == "SNACKPACK_RASPBERRY":
                mu, hi, lo, exit_b = self._rs_thresholds()
                result[product] = self._pair_leg(
                    product, bb, ba, pos, rasp_mid, straw_mid,
                    mu, hi, lo, exit_b, is_a=True,
                )

            elif product == "SNACKPACK_STRAWBERRY":
                mu, hi, lo, exit_b = self._rs_thresholds()
                result[product] = self._pair_leg(
                    product, bb, ba, pos, rasp_mid, straw_mid,
                    mu, hi, lo, exit_b, is_a=False,
                )

            else:
                cluster = next((c for c in BOT_HALF if product.startswith(c)), "")
                half = BOT_HALF.get(cluster, 5)
                result[product] = self._mm(product, depth, bb, ba, pos, half)

        logger.flush(state, result, 0, "")
        return result, 0, ""

    def _rs_thresholds(self):
        n = len(self.rs_spreads)
        if n < RS_MIN_OBS:
            mu, sig = RS_FALLBACK_MU, RS_FALLBACK_SIG
        else:
            mu  = self.rs_sum / n
            var = max(self.rs_sum2 / n - mu * mu, 1.0)
            sig = var ** 0.5
        return (mu, mu + RS_K_IN * sig, mu - RS_K_IN * sig, RS_K_OUT * sig)

    def _pair_leg(self, product, bb, ba, pos, mid_a, mid_b,
                  mu, entry_high, entry_low, exit_band, is_a) -> List[Order]:
        orders = []
        if mid_a is None or mid_b is None:
            return orders

        spread = mid_a - mid_b

        if spread > entry_high:
            if is_a:
                if pos > -LIMIT:
                    qty = LIMIT + pos
                    if qty > 0:
                        orders.append(Order(product, bb, -qty))
            else:
                if pos < LIMIT:
                    qty = LIMIT - pos
                    if qty > 0:
                        orders.append(Order(product, ba, qty))

        elif spread < entry_low:
            if is_a:
                if pos < LIMIT:
                    qty = LIMIT - pos
                    if qty > 0:
                        orders.append(Order(product, ba, qty))
            else:
                if pos > -LIMIT:
                    qty = LIMIT + pos
                    if qty > 0:
                        orders.append(Order(product, bb, -qty))

        elif abs(spread - mu) < exit_band:
            if pos > 0:
                orders.append(Order(product, bb, -pos))
            elif pos < 0:
                orders.append(Order(product, ba, -pos))

        return orders

    # ─────────────────────────────────────────────────────────
    #  CONSERVATIVE MM — V1's original logic, NO trend brake
    # ─────────────────────────────────────────────────────────

    def _mm(self, product, depth, bb, ba, pos, half) -> List[Order]:
        orders = []

        ir   = pos / LIMIT
        skew = ir * MM_SKEW_F

        bid_px = round(bb + 1 - skew)
        ask_px = round(ba - 1 - skew)

        at_long_cap  = pos >=  LIMIT - 2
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
