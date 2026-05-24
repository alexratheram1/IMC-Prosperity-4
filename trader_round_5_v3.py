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
#  ROUND 5 — V3
#
#  V1 (baseline 11,485) + surgical additions only.
#  V2 lost 1,348 vs V1 because basket arb fought trends on PEBBLES.
#  V3 reverts that and adds:
#    - RASP/STRAW pair using ROLLING σ (adapts to live regime)
#    - Trend brake: pause quotes on adverse side during fast moves
#
#  Position limit = 10 for all products (confirmed)
# ═════════════════════════════════════════════════════════════════

LIMIT = 10

# ── CHOC/VAN pair (verified +4400 in V1) ──────────────────────
# Day 5 actual: μ=-243, σ=155 — but V1 thresholds (-254, 372) worked
# Keeping V1 thresholds exactly. They produced 41 trades and won.
CV_MU       = -254.0
CV_SIG      =  372.0
CV_K_IN     =   0.75
CV_K_OUT    =   0.10

CV_HIGH     = CV_MU + CV_K_IN  * CV_SIG   # +25
CV_LOW      = CV_MU - CV_K_IN  * CV_SIG   # -533
CV_EXIT     = CV_K_OUT * CV_SIG           # 37

# ── RASP/STRAW pair: ROLLING σ instead of static ──────────────
# Training σ=461 was way too wide; day 5 actual σ=121.
# Use online rolling stats over recent window so thresholds adapt
# to the actual current regime.
RS_WINDOW   = 1000      # ticks of history for rolling stats
RS_MIN_OBS  = 200       # don't trade until we have this much
RS_K_IN     = 0.75
RS_K_OUT    = 0.10
RS_FALLBACK_MU  = -629.0
RS_FALLBACK_SIG = 200.0  # conservative fallback (day 5 actual 121)

# ── Conservative MM for other products ────────────────────────
MM_SKEW_F   = 8
MM_SIZE     = 2

# ── Trend brake: pause quotes on adverse side during fast moves ─
TREND_WINDOW    = 50    # ticks for momentum calculation
TREND_THRESH    = 25    # ticks of move within window = "trending fast"

BOT_HALF = {
    "GALAXY_SOUNDS": 7, "UV_VISOR": 7, "SLEEP_POD": 5,
    "TRANSLATOR": 4, "PANEL": 5, "OXYGEN_SHAKE": 6,
    "MICROCHIP": 4, "ROBOT": 3, "PEBBLES": 5, "SNACKPACK": 8,
}


class Trader:

    def __init__(self):
        # Rolling buffer of (CHOC-VAN, RASP-STRAW) spreads for online stats
        self.rs_spreads: deque = deque(maxlen=RS_WINDOW)
        # Rolling sum for online mean/var (avoid recomputing over full window)
        self.rs_sum  = 0.0
        self.rs_sum2 = 0.0

        # Rolling mid-price history per product for trend brake
        self.mid_history: Dict[str, deque] = {}

    def run(self, state: TradingState):
        result = {}

        # Compute mids and update history
        choc_mid = self._mid(state, "SNACKPACK_CHOCOLATE")
        van_mid  = self._mid(state, "SNACKPACK_VANILLA")
        rasp_mid = self._mid(state, "SNACKPACK_RASPBERRY")
        straw_mid = self._mid(state, "SNACKPACK_STRAWBERRY")

        # Update RASP/STRAW rolling spread stats
        if rasp_mid is not None and straw_mid is not None:
            new_spread = rasp_mid - straw_mid
            if len(self.rs_spreads) == RS_WINDOW:
                # evict oldest from running sums
                old = self.rs_spreads[0]
                self.rs_sum  -= old
                self.rs_sum2 -= old * old
            self.rs_spreads.append(new_spread)
            self.rs_sum  += new_spread
            self.rs_sum2 += new_spread * new_spread

        # Update mid history for all products (for trend brake)
        for product, depth in state.order_depths.items():
            if not depth.buy_orders or not depth.sell_orders:
                continue
            mid = (max(depth.buy_orders) + min(depth.sell_orders)) / 2.0
            if product not in self.mid_history:
                self.mid_history[product] = deque(maxlen=TREND_WINDOW)
            self.mid_history[product].append(mid)

        # ── Per-product strategy ──
        for product, depth in state.order_depths.items():
            pos = state.position.get(product, 0)

            if not depth.buy_orders or not depth.sell_orders:
                result[product] = []
                continue

            bb = max(depth.buy_orders)
            ba = min(depth.sell_orders)

            # CHOC/VAN pair (V1 logic preserved)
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

            # RASP/STRAW pair with rolling stats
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

            # Conservative MM for everything else
            else:
                cluster = next((c for c in BOT_HALF if product.startswith(c)), "")
                half = BOT_HALF.get(cluster, 5)
                result[product] = self._mm(product, depth, bb, ba, pos, half)

        logger.flush(state, result, 0, "")
        return result, 0, ""

    # ─────────────────────────────────────────────────────────
    #  ROLLING STATS for RASP/STRAW thresholds
    # ─────────────────────────────────────────────────────────

    def _rs_thresholds(self):
        """Return (mu, entry_high, entry_low, exit_band) using rolling stats."""
        n = len(self.rs_spreads)
        if n < RS_MIN_OBS:
            mu  = RS_FALLBACK_MU
            sig = RS_FALLBACK_SIG
        else:
            mu  = self.rs_sum / n
            var = max(self.rs_sum2 / n - mu * mu, 1.0)
            sig = var ** 0.5
        return (
            mu,
            mu + RS_K_IN  * sig,   # entry_high
            mu - RS_K_IN  * sig,   # entry_low
            RS_K_OUT * sig,        # exit_band
        )

    # ─────────────────────────────────────────────────────────
    #  PAIR LEG — generic for CHOC/VAN and RASP/STRAW
    #
    #  is_a=True  → product is the FIRST leg (e.g. CHOC, RASP)
    #  is_a=False → product is the SECOND leg (e.g. VAN, STRAW)
    #  spread = mid_a - mid_b (higher means a is rich vs b)
    # ─────────────────────────────────────────────────────────

    def _pair_leg(self, product, bb, ba, pos, mid_a, mid_b,
                  mu, entry_high, entry_low, exit_band, is_a) -> List[Order]:
        orders = []

        if mid_a is None or mid_b is None:
            return orders

        spread = mid_a - mid_b

        if spread > entry_high:
            # a is expensive vs b
            # is_a leg: SELL a    /    not is_a leg: BUY b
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
            # a is cheap vs b
            # is_a leg: BUY a    /    not is_a leg: SELL b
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
            # Exit: unwind
            if pos > 0:
                orders.append(Order(product, bb, -pos))
            elif pos < 0:
                orders.append(Order(product, ba, -pos))

        return orders

    # ─────────────────────────────────────────────────────────
    #  CONSERVATIVE MM (V1 logic + trend brake)
    #
    #  Trend brake: when 50-tick mid drift exceeds threshold,
    #  PAUSE quote on the side we'd be filled adversely.
    #  Strong upward trend → pause our bid (don't buy into rally
    #  that's already mid-flight).
    #  Strong downward trend → pause our ask.
    # ─────────────────────────────────────────────────────────

    def _mm(self, product, depth, bb, ba, pos, half) -> List[Order]:
        orders = []

        # Trend brake
        skip_bid = False
        skip_ask = False
        hist = self.mid_history.get(product)
        if hist and len(hist) >= TREND_WINDOW:
            momentum = hist[-1] - hist[0]
            if momentum > TREND_THRESH:
                # Rising fast — don't buy
                skip_bid = True
            elif momentum < -TREND_THRESH:
                # Falling fast — don't sell
                skip_ask = True

        ir   = pos / LIMIT
        skew = ir * MM_SKEW_F

        bid_px = round(bb + 1 - skew)
        ask_px = round(ba - 1 - skew)

        at_long_cap  = pos >=  LIMIT - 2
        at_short_cap = pos <= -LIMIT + 2

        bq = 0 if (at_long_cap  or skip_bid) else min(MM_SIZE, LIMIT - pos)
        sq = 0 if (at_short_cap or skip_ask) else min(MM_SIZE, LIMIT + pos)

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
