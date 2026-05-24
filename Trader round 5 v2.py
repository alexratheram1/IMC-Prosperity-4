from datamodel import OrderDepth, TradingState, Order
from typing import List, Dict
import json

# ─────────────────────────────────────────────────────────────
#  LOGGER  (same compressed format as before)
# ─────────────────────────────────────────────────────────────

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
#  ROUND 5 — STRATEGY ARCHITECTURE
# ═════════════════════════════════════════════════════════════════
#
#  Three strategies, applied per product based on cluster structure:
#
#  ┌─────────────────────────────┬──────────────────────┬───────────────────┐
#  │ Strategy                    │ Products             │ Why               │
#  ├─────────────────────────────┼──────────────────────┼───────────────────┤
#  │ 1. CONSTRAINT BASKET ARB    │ PEBBLES (all 5)      │ XS+S+M+L+XL=50000 │
#  │                             │                      │ R²=1.00, σ=2.80   │
#  ├─────────────────────────────┼──────────────────────┼───────────────────┤
#  │ 2. PAIR MEAN REVERSION      │ CHOC/VAN, RASP/STRAW │ corr ≈ -0.92      │
#  │                             │                      │ stationary spread │
#  ├─────────────────────────────┼──────────────────────┼───────────────────┤
#  │ 3. CONSERVATIVE MM          │ All 38 others        │ no exploitable    │
#  │                             │                      │ structure found   │
#  └─────────────────────────────┴──────────────────────┴───────────────────┘
#
#  Skipped (intentionally):
#    MICROCHIP, UV_VISOR, ROBOT — basket structure exists (R² 0.7-0.9)
#    but residual σ is 250-450, ~100× the PEBBLES residual.
#    Adverse selection risk too high for time budget.
#
# ═════════════════════════════════════════════════════════════════

LIMIT = 10  # per-product position limit (round 5 assumption)


# ── 1. PEBBLES constraint identity ────────────────────────────
PEBBLES_PRODUCTS = [f"PEBBLES_{s}" for s in ['XS', 'S', 'M', 'L', 'XL']]
PEBBLES_TOTAL    = 50000   # exact constant: XS+S+M+L+XL
PEB_TAKE_EDGE    = 2       # take when |fair - market| ≥ 2 (residual σ = 2.8)
PEB_HALF_SPREAD  = 2       # passive quote: fair ± 2
PEB_SKEW_F       = 4       # inventory skew (rotates quote off-fair)
PEB_PASSIVE_SIZE = 3


# ── 2. SNACKPACK pair definitions ─────────────────────────────
# Stats measured from round 5 days 2-4. Spread = mid(A) - mid(B).
# k_in: enter when |spread - mu| > k_in × sig
# k_out: exit when |spread - mu| < k_out × sig
PAIR_PARAMS = {
    "CHOC_VAN": {
        "a":     "SNACKPACK_CHOCOLATE",
        "b":     "SNACKPACK_VANILLA",
        "mu":    -254.0,
        "sig":    372.0,
        "k_in":   0.75,
        "k_out":  0.10,
    },
    "RASP_STRAW": {
        "a":     "SNACKPACK_RASPBERRY",
        "b":     "SNACKPACK_STRAWBERRY",
        "mu":    -629.0,   # measured: -628.8
        "sig":    461.0,   # measured: 460.5
        "k_in":   0.75,
        "k_out":  0.10,
    },
}


# ── 3. Conservative MM (unchanged from your version) ──────────
BOT_HALF = {
    "GALAXY_SOUNDS": 7, "UV_VISOR": 7, "SLEEP_POD": 5,
    "TRANSLATOR": 4, "PANEL": 5, "OXYGEN_SHAKE": 6,
    "MICROCHIP": 4, "ROBOT": 3, "PEBBLES": 5, "SNACKPACK": 8,
}
MM_SKEW_F = 8
MM_SIZE   = 2


# ═════════════════════════════════════════════════════════════════
#  TRADER
# ═════════════════════════════════════════════════════════════════

class Trader:

    def run(self, state: TradingState):
        result: Dict[str, List[Order]] = {}
        handled = set()

        # ── Compute all mids upfront ──────────────────────────
        mids: Dict[str, float] = {}
        for product, depth in state.order_depths.items():
            if depth.buy_orders and depth.sell_orders:
                mids[product] = (max(depth.buy_orders) + min(depth.sell_orders)) / 2.0

        # ═══════════════════════════════════════════════════
        #  STRATEGY 1: PEBBLES BASKET CONSTRAINT
        # ═══════════════════════════════════════════════════
        if all(p in mids for p in PEBBLES_PRODUCTS):
            total = sum(mids[p] for p in PEBBLES_PRODUCTS)
            for product in PEBBLES_PRODUCTS:
                # fair = constant minus sum of OTHER 4 mids
                fair = PEBBLES_TOTAL - (total - mids[product])
                pos = state.position.get(product, 0)
                result[product] = self._constraint_trade(
                    product, state.order_depths[product], pos, fair
                )
                handled.add(product)

        # ═══════════════════════════════════════════════════
        #  STRATEGY 2: SNACKPACK PAIRS
        # ═══════════════════════════════════════════════════
        for pair_name, p in PAIR_PARAMS.items():
            a, b = p["a"], p["b"]
            if a not in mids or b not in mids:
                continue
            spread = mids[a] - mids[b]

            a_orders, b_orders = self._pair_trade(
                a, b,
                state.order_depths[a], state.order_depths[b],
                state.position.get(a, 0), state.position.get(b, 0),
                spread, p,
            )
            result[a] = a_orders
            result[b] = b_orders
            handled.add(a); handled.add(b)

        # ═══════════════════════════════════════════════════
        #  STRATEGY 3: CONSERVATIVE MM (everything else)
        # ═══════════════════════════════════════════════════
        for product, depth in state.order_depths.items():
            if product in handled:
                continue
            if not depth.buy_orders or not depth.sell_orders:
                result[product] = []
                continue

            cluster = next((c for c in BOT_HALF if product.startswith(c)), "")
            half = BOT_HALF.get(cluster, 5)
            pos = state.position.get(product, 0)
            bb = max(depth.buy_orders)
            ba = min(depth.sell_orders)
            result[product] = self._mm(product, depth, bb, ba, pos, half)

        logger.flush(state, result, 0, "")
        return result, 0, ""

    # ─────────────────────────────────────────────────────────
    #  STRATEGY 1: CONSTRAINT BASKET TRADE
    #
    #  fair = constant - sum(other_mids) is recomputed every tick.
    #  Treat exactly like a stable product:
    #    1. Take asks ≤ fair - edge   (bid-side mispricing)
    #    2. Take bids ≥ fair + edge   (ask-side mispricing)
    #    3. Quote passively at fair ± half_spread, skewed by inventory
    # ─────────────────────────────────────────────────────────

    def _constraint_trade(self, product, depth, pos, fair) -> List[Order]:
        orders = []

        # Take favorable asks
        for ask_px in sorted(depth.sell_orders):
            if ask_px <= fair - PEB_TAKE_EDGE:
                qty = min(abs(depth.sell_orders[ask_px]), LIMIT - pos)
                if qty > 0:
                    orders.append(Order(product, ask_px, qty))
                    pos += qty
            else:
                break  # asks ascending; further ones are worse

        # Take favorable bids
        for bid_px in sorted(depth.buy_orders, reverse=True):
            if bid_px >= fair + PEB_TAKE_EDGE:
                qty = min(abs(depth.buy_orders[bid_px]), LIMIT + pos)
                if qty > 0:
                    orders.append(Order(product, bid_px, -qty))
                    pos -= qty
            else:
                break

        # Passive quotes around fair, with inventory skew
        ir   = pos / LIMIT
        skew = ir * PEB_SKEW_F
        bid_px = round(fair - PEB_HALF_SPREAD - skew)
        ask_px = round(fair + PEB_HALF_SPREAD - skew)

        if bid_px >= ask_px:
            ask_px = bid_px + 1

        bq = min(PEB_PASSIVE_SIZE, LIMIT - pos)
        sq = min(PEB_PASSIVE_SIZE, LIMIT + pos)

        if bq > 0 and bid_px >= 1:
            orders.append(Order(product, bid_px, bq))
        if sq > 0:
            orders.append(Order(product, ask_px, -sq))

        return orders

    # ─────────────────────────────────────────────────────────
    #  STRATEGY 2: PAIR MEAN REVERSION
    #
    #  spread = mid(a) - mid(b)
    #  Enter when |spread - mu| > k_in × sig
    #  Exit  when |spread - mu| < k_out × sig
    #
    #  spread > mu + k_in*sig  →  a is rich, b is cheap  →  sell a, buy b
    #  spread < mu - k_in*sig  →  a is cheap, b is rich  →  buy a, sell b
    # ─────────────────────────────────────────────────────────

    def _pair_trade(self, prod_a, prod_b, depth_a, depth_b,
                    pos_a, pos_b, spread, params):
        a_orders = []
        b_orders = []

        mu       = params["mu"]
        sig      = params["sig"]
        in_high  = mu + params["k_in"]  * sig
        in_low   = mu - params["k_in"]  * sig
        out_band = params["k_out"] * sig

        a_bb = max(depth_a.buy_orders);  a_ba = min(depth_a.sell_orders)
        b_bb = max(depth_b.buy_orders);  b_ba = min(depth_b.sell_orders)

        if spread > in_high:
            # a is expensive: SHORT a, LONG b
            qa = LIMIT + pos_a
            if qa > 0:
                a_orders.append(Order(prod_a, a_bb, -qa))
            qb = LIMIT - pos_b
            if qb > 0:
                b_orders.append(Order(prod_b, b_ba, qb))

        elif spread < in_low:
            # a is cheap: LONG a, SHORT b
            qa = LIMIT - pos_a
            if qa > 0:
                a_orders.append(Order(prod_a, a_ba, qa))
            qb = LIMIT + pos_b
            if qb > 0:
                b_orders.append(Order(prod_b, b_bb, -qb))

        elif abs(spread - mu) < out_band:
            # Spread reverted: unwind both legs
            if pos_a > 0:
                a_orders.append(Order(prod_a, a_bb, -pos_a))
            elif pos_a < 0:
                a_orders.append(Order(prod_a, a_ba, -pos_a))

            if pos_b > 0:
                b_orders.append(Order(prod_b, b_bb, -pos_b))
            elif pos_b < 0:
                b_orders.append(Order(prod_b, b_ba, -pos_b))

        return a_orders, b_orders

    # ─────────────────────────────────────────────────────────
    #  STRATEGY 3: CONSERVATIVE MM
    #
    #  Penny-jump the bot's spread by 1 tick on each side.
    #  Tiny size (2), strong inventory skew (8), hard cap.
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