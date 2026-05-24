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

    def print(self, *objects: Any, sep: str = " ", end: str = "\n") -> None:
        self.logs += sep.join(map(str, objects)) + end

    def flush(self, state: TradingState, orders: dict, conversions: int, trader_data: str) -> None:
        base_length = len(
            self.to_json([
                self.compress_state(state, ""),
                self.compress_orders(orders),
                conversions, "", "",
            ])
        )
        max_item_length = (self.max_log_length - base_length) // 3
        print(self.to_json([
            self.compress_state(state, self.truncate(state.traderData, max_item_length)),
            self.compress_orders(orders),
            conversions,
            self.truncate(trader_data, max_item_length),
            self.truncate(self.logs, max_item_length),
        ]))
        self.logs = ""

    def compress_state(self, state: TradingState, trader_data: str) -> list:
        return [
            state.timestamp, trader_data,
            self.compress_listings(state.listings),
            self.compress_order_depths(state.order_depths),
            self.compress_trades(state.own_trades),
            self.compress_trades(state.market_trades),
            state.position,
            self.compress_observations(state.observations),
        ]

    def compress_listings(self, listings: dict) -> list:
        return [[l.symbol, l.product, l.denomination] for l in listings.values()]

    def compress_order_depths(self, order_depths: dict) -> list:
        return [[s, od.buy_orders, od.sell_orders] for s, od in order_depths.items()]

    def compress_trades(self, trades: dict) -> list:
        return [
            [t.symbol, t.price, t.quantity, t.buyer, t.seller, t.timestamp]
            for arr in trades.values() for t in arr
        ]

    def compress_observations(self, observations) -> list:
        co = {}
        for p, o in observations.conversionObservations.items():
            co[p] = [
                o.bidPrice, o.askPrice, o.transportFees,
                o.exportTariff, o.importTariff, o.sunlight, o.humidity,
            ]
        return [observations.plainValueObservations, co]

    def compress_orders(self, orders: dict) -> list:
        return [[o.symbol, o.price, o.quantity] for arr in orders.values() for o in arr]

    def to_json(self, value: Any) -> str:
        return json.dumps(value, cls=ProsperityEncoder, separators=(",", ":"))

    def truncate(self, value: str, max_length: int) -> str:
        return value if len(value) <= max_length else value[:max_length - 3] + "..."


class ProsperityEncoder(json.JSONEncoder):
    def default(self, obj):
        return list(obj)


logger = Logger()


# ─────────────────────────────────────────────────────────────
#  PRODUCT PARAMETERS
#  type:  "stable"      → fixed FV, penny jump, flatten at FV
#         "random_walk" → worst bid/ask FV, passive quote
#         "volatile"    → Olivia detection + spike mean reversion
#         "trending"    → momentum directional
# ─────────────────────────────────────────────────────────────

PRODUCT_PARAMS = {
    # ── Round 1/2 products (kept for backtest compatibility) ──
    "RAINFOREST_RESIN": {"type": "stable", "fv": 10000, "limit": 50,
                         "passive_size": 8, "skew_factor": 1, "spread": 1},
    "KELP": {"type": "trending", "fv": None, "limit": 50,
             "passive_size": 15, "skew_factor": 5, "spread": 2},
    "SQUID_INK": {"type": "stable", "fv": 10000, "limit": 50,
                  "passive_size": 20, "skew_factor": 1, "spread": 1},
    "EMERALDS": {"type": "stable", "fv": 10000, "limit": 50,
                 "passive_size": 8, "skew_factor": 1, "spread": 1},
    "TOMATOES": {"type": "random_walk", "fv": None, "limit": 50,
                 "passive_size": 7, "skew_factor": 5, "spread": 2},
    "ASH_COATED_OSMIUM": {"type": "stable", "fv": 10000, "limit": 80,
                          "passive_size": 40, "skew_factor": 1, "spread": 1},
    "INTARIAN_PEPPER_ROOT": {"type": "pepper_root_hybrid", "fv": None,
                             "limit": 80, "passive_size": 12, "skew_factor": 3, "spread": 2},

    # ── Round 3 products ──
    "HYDROGEL_PACK": {
        "type":         "hydrogel_conservative",
        "fv":           None,
        "limit":        200,
        "passive_size": 1,    # was 3 — minimal size
        "skew_factor":  100,  # was 50 — extreme flatten
        "spread":       4,    # was 2 — wider quote
    },
    "VELVETFRUIT_EXTRACT": {
        "type":         "random_walk",
        "fv":           None,
        "limit":        200,
        "passive_size": 10,
        "skew_factor":  8,   # was 5 — much stronger to flatten faster
        "spread":       2,
    },
    # All VEVs use type "vev" — handled separately with BSM
    "VEV_4000": {"type": "vev", "fv": None, "limit": 300,
                 "passive_size": 10, "skew_factor": 0, "spread": 2},
    "VEV_4500": {"type": "vev", "fv": None, "limit": 300,
                 "passive_size": 10, "skew_factor": 0, "spread": 2},
    "VEV_5000": {"type": "vev", "fv": None, "limit": 300,
                 "passive_size": 10, "skew_factor": 0, "spread": 2},
    "VEV_5100": {"type": "vev", "fv": None, "limit": 300,
                 "passive_size": 10, "skew_factor": 0, "spread": 2},
    "VEV_5200": {"type": "vev", "fv": None, "limit": 300,
                 "passive_size": 10, "skew_factor": 0, "spread": 2},
    "VEV_5300": {"type": "vev", "fv": None, "limit": 300,
                 "passive_size": 10, "skew_factor": 0, "spread": 2},
    "VEV_5400": {"type": "vev", "fv": None, "limit": 300,
                 "passive_size": 10, "skew_factor": 0, "spread": 2},
    "VEV_5500": {"type": "vev", "fv": None, "limit": 300,
                 "passive_size": 10, "skew_factor": 0, "spread": 2},
    "VEV_6000": {"type": "vev", "fv": None, "limit": 300,
                 "passive_size": 10, "skew_factor": 0, "spread": 2},
    "VEV_6500": {"type": "vev", "fv": None, "limit": 300,
                 "passive_size": 10, "skew_factor": 0, "spread": 2},
}

# ── VEV options config ──
VEV_STRIKES = {
    "VEV_4000": 4000, "VEV_4500": 4500, "VEV_5000": 5000,
    "VEV_5100": 5100, "VEV_5200": 5200, "VEV_5300": 5300,
    "VEV_5400": 5400, "VEV_5500": 5500, "VEV_6000": 6000, "VEV_6500": 6500,
}

# Skip the consistently losing/zero-priced VEVs
SKIP_VEVS = {"VEV_5200", "VEV_5400", "VEV_5500", "VEV_6000", "VEV_6500"}

VEV_EDGE_THRESHOLD = 3.0
VEV_MAX_DEVIATION  = 5.0

# Competition round config
COMPETITION_ROUND  = 3
IS_BACKTEST        = True   # set False for live submission
LIVE_TTE_START     = {3: 5, 4: 4, 5: 3}
TIMESTAMPS_PER_DAY = 1_000_000
DEFAULT_IV         = 0.25

# ─────────────────────────────────────────────────────────────
#  CONSTANTS
# ─────────────────────────────────────────────────────────────

POSITION_FRAC    = 0.8   # safety valve threshold
FLATTEN_THRESH   = 30    # flatten stable product position at FV if |pos| > this

# Olivia detection — Frankfurt's method
OLIVIA_QTY       = 15    # signature trade size (confirmed qty=15 in P3)
OLIVIA_PRODUCTS  = {     # products to watch for Olivia signal
    "SQUID_INK", "KELP", "CROISSANTS",
    # add new products here if regime detect shows volatile/informed
}

# Spike detection — Alpha Animals' shorter window (10 vs Princeton's 50)
SPIKE_WINDOW     = 10    # rolling window for volatility spike detection
SPIKE_THRESH     = 3.0   # standard deviations for spike entry


# ─────────────────────────────────────────────────────────────
#  BLACK-SCHOLES (pure Python)
# ─────────────────────────────────────────────────────────────

def norm_cdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))

def bs_call(S, K, T, sigma, r=0):
    if T <= 0:
        return max(S - K, 0.0)
    if sigma <= 0 or S <= 0:
        return max(S - K, 0.0)
    d1 = (math.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return S * norm_cdf(d1) - K * math.exp(-r * T) * norm_cdf(d2)

def implied_vol(S, K, T, market_price, r=0):
    if T <= 0:
        return None
    intrinsic = max(S - K, 0.0)
    if market_price <= intrinsic + 0.01:
        return None
    sigma = 0.25
    for _ in range(50):
        price = bs_call(S, K, T, sigma, r)
        diff = price - market_price
        if abs(diff) < 0.001:
            return sigma
        d1 = (math.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*math.sqrt(T))
        vega = S * math.sqrt(T) * math.exp(-0.5*d1**2) / math.sqrt(2*math.pi)
        if vega < 1e-10:
            break
        sigma -= diff / vega
        sigma = max(0.001, min(sigma, 10.0))
    return sigma


# ─────────────────────────────────────────────────────────────
#  TRADER
# ─────────────────────────────────────────────────────────────

class Trader:

    def __init__(self):
        # price history per product for spike detection
        self.price_history:  Dict[str, List[float]] = {}

        # Olivia signal per product: 'BUY', 'SELL', or None
        self.olivia_signal:  Dict[str, str]          = {}

        # daily min/max tracking for Frankfurt's anonymous Olivia detection
        self.daily_min:      Dict[str, float]        = {}
        self.daily_max:      Dict[str, float]        = {}
        self.last_day:       int                     = -999
        #pepper fallback
        self.pepper_last_mid = {}
        self.pepper_down_count = {}
        self.pepper_reversal_detected = {}
        self.pepper_recent_high = {}

        # VEV options state
        self.current_iv      = DEFAULT_IV
        self.ve_price        = 5250.0
        self.smile_coeffs    = None  # (a, b, c) for smile fit

    def bid(self):
        return 5002  # seashells

    def run(self, state: TradingState):
        result = {}

        # ── Reset daily min/max at start of each new day ─────
        current_day = state.timestamp // 1_000_000
        if current_day != self.last_day:
            self.daily_min  = {}
            self.daily_max  = {}
            self.olivia_signal = {}
            self.pepper_recent_high = {}  # ← ADD THIS
            self.last_day   = current_day
        # ── Update Olivia signal from market trades ───────────
        self._update_olivia(state)

        for product, depth in state.order_depths.items():

            pos    = state.position.get(product, 0)
            orders: List[Order] = []

            if not depth.buy_orders or not depth.sell_orders:
                continue

            best_bid  = max(depth.buy_orders)
            best_ask  = min(depth.sell_orders)
            worst_bid = min(depth.buy_orders)
            worst_ask = max(depth.sell_orders)
            mid       = (best_bid + best_ask) / 2

            # update daily min/max for Olivia detection
            self.daily_min[product] = min(self.daily_min.get(product, mid), mid)
            self.daily_max[product] = max(self.daily_max.get(product, mid), mid)

            params = PRODUCT_PARAMS.get(product, {
                "type":         "random_walk",
                "fv":           None,
                "limit":        50,
                "passive_size": 5,
                "skew_factor":  8,
                "spread":       1,
            })

            ptype        = params["type"]
            limit        = params["limit"]
            passive_size = params["passive_size"]
            skew_factor  = params["skew_factor"]
            spread       = params["spread"]

            # ── STABLE (Resin / Emeralds) ────────────────────────────
            if ptype == "stable":
                fv = params["fv"]
                orders += self._take(product, depth, fv, pos, limit)
                pos = state.position.get(product, 0)
                orders += self._flatten_at_fv(product, depth, fv, pos, limit)
                pos = state.position.get(product, 0)
                orders += self._penny_jump(
                    product, depth, fv, pos, limit, passive_size, skew_factor
                )
            # ── RANDOM WALK (Kelp / Tomatoes) ────────────────────────
            elif ptype == "random_walk":
                fv = (worst_bid + worst_ask) / 2
                orders += self._take(product, depth, fv, pos, limit)
                pos = state.position.get(product, 0)
                orders += self._passive_quote(
                    product, fv, pos, limit, passive_size, skew_factor, spread
                )

            # ── VOLATILE (Squid Ink equivalent) ─────────────────────
            elif ptype == "volatile":
                fv = (worst_bid + worst_ask) / 2
                orders += self._volatile_strategy(
                    product, depth, fv, pos, limit, passive_size, skew_factor, spread, mid
                )

            # ── TRENDING ─────────────────────────────────────────────
            elif ptype == "trending":
                fv = (worst_bid + worst_ask) / 2
                orders += self._trending_quote(
                    product, depth, fv, pos, limit, passive_size, skew_factor, spread
                )
            elif ptype == "pepper_root_hybrid":
                fv = (worst_bid + worst_ask) / 2
                orders += self._pepper_root_hybrid(
                    product, depth, fv, pos, limit, passive_size, skew_factor, spread, mid
                )

            # ── HYDROGEL CONSERVATIVE — tiny size, strong skew, no taking ──
            elif ptype == "hydrogel_conservative":
                fv = (worst_bid + worst_ask) / 2
                orders += self._hydrogel_conservative(
                    product, depth, fv, pos, limit, passive_size, skew_factor, spread
                )

            # ── VEV OPTIONS — handled separately, see below ──
            elif ptype == "vev":
                pass  # processed below

            result[product] = orders

        # ── VEV OPTIONS — process all VEVs after main loop ──
        # Need VE price first, then fit smile, then price each VEV
        ve_price = self._get_ve_price(state)
        self.ve_price = ve_price
        tte = self._get_tte(state)

        if tte > 0:
            self.smile_coeffs, atm_iv = self._fit_smile(state, ve_price, tte)
            self.current_iv = atm_iv

            for product in VEV_STRIKES:
                if product in SKIP_VEVS:
                    continue
                if product not in state.order_depths:
                    continue
                depth = state.order_depths[product]
                if not depth.buy_orders or not depth.sell_orders:
                    continue

                pos = state.position.get(product, 0)
                limit = PRODUCT_PARAMS[product]["limit"]
                passive_size = PRODUCT_PARAMS[product]["passive_size"]
                spread = PRODUCT_PARAMS[product]["spread"]

                vev_orders = self._trade_vev(
                    product, depth, pos, limit, ve_price, tte,
                    self.current_iv, passive_size, spread
                )
                if vev_orders:
                    result[product] = vev_orders

        logger.flush(state, result, 0, "")
        return result, 0, ""

    # ─────────────────────────────────────────────────────────
    #  OLIVIA DETECTION  — Frankfurt's anonymous method
    #  Tracks daily min/max, flags qty=15 trades at extremes
    #  Works without knowing trader names (Rounds 1-4)
    #  In Round 5 when names revealed, also check buyer/seller
    # ─────────────────────────────────────────────────────────

    def _update_olivia(self, state: TradingState):
        for product, trades in state.market_trades.items():
            if product not in OLIVIA_PRODUCTS:
                continue

            daily_min = self.daily_min.get(product, None)
            daily_max = self.daily_max.get(product, None)

            for trade in trades:
                qty   = abs(trade.quantity)
                price = trade.price

                # Round 5+ named detection
                if hasattr(trade, 'buyer') and trade.buyer == 'Olivia':
                    self.olivia_signal[product] = 'BUY'
                    continue
                if hasattr(trade, 'seller') and trade.seller == 'Olivia':
                    self.olivia_signal[product] = 'SELL'
                    continue

                # Anonymous detection (Rounds 1-4)
                # Frankfurt's method: qty=15 at daily extremes
                if qty != OLIVIA_QTY:
                    continue

                if daily_min is not None and price <= daily_min:
                    # buying at daily low — bullish signal
                    self.olivia_signal[product] = 'BUY'

                elif daily_max is not None and price >= daily_max:
                    # selling at daily high — bearish signal
                    self.olivia_signal[product] = 'SELL'

    # ─────────────────────────────────────────────────────────
    #  VOLATILE STRATEGY
    #  Combines: Olivia signal + Alpha Animals spike detection
    #  Falls back to basic market making when no signal
    # ─────────────────────────────────────────────────────────

    def _volatile_strategy(self, product, depth, fv, pos, limit,
                           passive_size, skew_factor, spread, mid) -> List[Order]:
        orders = []

        # update price history
        if product not in self.price_history:
            self.price_history[product] = []
        self.price_history[product].append(mid)
        prices = self.price_history[product]

        # ── Olivia signal takes priority ──────────────────────
        signal = self.olivia_signal.get(product)

        if signal == 'BUY':
            # go long aggressively
            qty = limit - pos
            if qty > 0:
                best_ask = min(depth.sell_orders)
                orders.append(Order(product, best_ask, qty))
            return orders

        elif signal == 'SELL':
            # go short aggressively
            qty = limit + pos
            if qty > 0:
                best_bid = max(depth.buy_orders)
                orders.append(Order(product, best_bid, -qty))
            return orders

        # ── No Olivia signal — spike detection ───────────────
        if len(prices) >= SPIKE_WINDOW + 1:
            window      = prices[-(SPIKE_WINDOW + 1):-1]
            mean        = np.mean(window)
            std         = np.std(window)
            last_move   = prices[-1] - prices[-2]

            if std > 0 and abs(last_move) > SPIKE_THRESH * std:
                # spike detected — bet on mean reversion
                if last_move > 0:
                    # price spiked up → sell
                    qty = min(passive_size * 3, limit + pos)
                    if qty > 0:
                        best_bid = max(depth.buy_orders)
                        orders.append(Order(product, best_bid, -qty))
                else:
                    # price crashed down → buy
                    qty = min(passive_size * 3, limit - pos)
                    if qty > 0:
                        best_ask = min(depth.sell_orders)
                        orders.append(Order(product, best_ask, qty))
                return orders

        # ── No signal — fall back to basic market making ─────
        orders += self._take(product, depth, fv, pos, limit)
        pos_after = pos + sum(o.quantity for o in orders)
        orders += self._passive_quote(
            product, fv, pos_after, limit, passive_size, skew_factor, spread
        )
        return orders

    # ─────────────────────────────────────────────────────────
    #  FLATTEN AT FV
    #  When stable product position > FLATTEN_THRESH,
    #  trade at exactly FV to reduce risk with zero edge cost
    #  Frankfurt + Princeton both do this explicitly
    # ─────────────────────────────────────────────────────────

    def _flatten_at_fv(self, product, depth, fv, pos, limit) -> List[Order]:
        orders = []

        if abs(pos) <= FLATTEN_THRESH:
            return orders

        fv_int = round(fv)

        if pos > FLATTEN_THRESH:
            # long and want to reduce
            if fv_int in depth.buy_orders:
                qty = min(abs(depth.buy_orders[fv_int]), pos - FLATTEN_THRESH)
                if qty > 0:
                    # take the FV bid (zero edge, reduces position)
                    orders.append(Order(product, fv_int, -qty))
                    # immediately repost at FV+3 to catch incoming taker
                    orders.append(Order(product, fv_int + 3, -qty))

        elif pos < -FLATTEN_THRESH:
            # short and want to reduce
            if fv_int in depth.sell_orders:
                qty = min(abs(depth.sell_orders[fv_int]), abs(pos) - FLATTEN_THRESH)
                if qty > 0:
                    # take the FV ask (zero edge, reduces position)
                    orders.append(Order(product, fv_int, qty))
                    # immediately repost at FV-3 to catch incoming taker
                    orders.append(Order(product, fv_int - 3, qty))

        return orders

    # ─────────────────────────────────────────────────────────
    #  TAKING
    # ─────────────────────────────────────────────────────────

    def _take(self, product, depth, fv, pos, limit) -> List[Order]:
        orders = []

        for ask_price in sorted(depth.sell_orders):
            if ask_price <= fv:
                qty = min(abs(depth.sell_orders[ask_price]), limit - pos)
                if qty > 0:
                    orders.append(Order(product, ask_price, qty))
                    pos += qty

        for bid_price in sorted(depth.buy_orders, reverse=True):
            if bid_price > fv:
                qty = min(abs(depth.buy_orders[bid_price]), limit + pos)
                if qty > 0:
                    orders.append(Order(product, bid_price, -qty))
                    pos -= qty

        return orders

    # ─────────────────────────────────────────────────────────
    #  PENNY JUMPING  — hardcoded FV±7 (bot at FV±8)
    # ─────────────────────────────────────────────────────────

    def _penny_jump(self, product, depth, fv, pos, limit, passive_size, skew_factor) -> List[Order]:
        orders    = []
        inv_ratio = pos / limit
        skew      = inv_ratio * skew_factor

        bid_px = round(fv - 7 - skew)
        ask_px = round(fv + 7 - skew)

        buy_qty  = min(passive_size, limit - pos)
        sell_qty = min(passive_size, limit + pos)

        if buy_qty  > 0: orders.append(Order(product, bid_px,  buy_qty))
        if sell_qty > 0: orders.append(Order(product, ask_px, -sell_qty))

        return orders

    # ─────────────────────────────────────────────────────────
    #  PASSIVE QUOTING
    # ─────────────────────────────────────────────────────────

    def _passive_quote(self, product, fv, pos, limit, passive_size, skew_factor, spread) -> List[Order]:
        orders    = []
        inv_ratio = pos / limit
        skew      = inv_ratio * skew_factor

        bid_px = round(fv - spread - skew)
        ask_px = round(fv + spread - skew)

        buy_qty  = min(passive_size, limit - pos)
        sell_qty = min(passive_size, limit + pos)

        if buy_qty > 0:
            orders.append(Order(product, bid_px,  buy_qty))
        if sell_qty > 0:
            orders.append(Order(product, ask_px, -sell_qty))

        return orders

    # ─────────────────────────────────────────────────────────
    #  TRENDING
    # ─────────────────────────────────────────────────────────

    def _trending_quote(self, product, depth, fv, pos, limit, passive_size, skew_factor, spread) -> List[Order]:
        orders = []

        if not hasattr(self, 'trend_prices'):
            self.trend_prices = {}
        if product not in self.trend_prices:
            self.trend_prices[product] = []

        self.trend_prices[product].append(fv)
        prices = self.trend_prices[product]

        if len(prices) < 10:
            orders += self._passive_quote(product, fv, pos, limit, passive_size, skew_factor, spread)
            return orders

        momentum  = prices[-1] - prices[-10]
        inv_ratio = pos / limit
        skew      = inv_ratio * skew_factor

        if momentum > 0:
            bid_px  = round(fv - spread - skew)
            buy_qty = min(passive_size, limit - pos)
            if buy_qty > 0:
                orders.append(Order(product, bid_px, buy_qty))
            for ask_price in sorted(depth.sell_orders):
                if ask_price < fv:
                    qty = min(abs(depth.sell_orders[ask_price]), limit - pos)
                    if qty > 0:
                        orders.append(Order(product, ask_price, qty))
                        pos += qty

        elif momentum < 0:
            ask_px   = round(fv + spread - skew)
            sell_qty = min(passive_size, limit + pos)
            if sell_qty > 0:
                orders.append(Order(product, ask_px, -sell_qty))
            for bid_price in sorted(depth.buy_orders, reverse=True):
                if bid_price > fv:
                    qty = min(abs(depth.buy_orders[bid_price]), limit + pos)
                    if qty > 0:
                        orders.append(Order(product, bid_price, -qty))
                        pos -= qty

        if abs(pos) / limit > POSITION_FRAC:
            orders += self._passive_quote(product, fv, pos, limit, passive_size, skew_factor, spread)
        return orders
    def _pepper_root_hybrid(self, product, depth, fv, pos, limit,
                            passive_size, skew_factor, spread, mid) -> List[Order]:
        orders = []

        # update recent high
        if product not in self.pepper_recent_high:
            self.pepper_recent_high[product] = mid
        if mid > self.pepper_recent_high[product]:
            self.pepper_recent_high[product] = mid

        drawdown = self.pepper_recent_high[product] - mid

        if drawdown < 25:
            qty = limit - pos
            if qty > 0 and depth.sell_orders:
                best_ask = min(depth.sell_orders)
                take_qty = min(qty, abs(depth.sell_orders[best_ask]))
                if take_qty > 0:
                    orders.append(Order(product, best_ask, take_qty))

        else:
        # significant drawdown — unwind long position first
            if pos > 0:
                qty = min(pos, abs(depth.buy_orders.get(max(depth.buy_orders), 0)))
                if qty > 0:
                    orders.append(Order(product, max(depth.buy_orders), -qty))
            # then fall back to trending
            orders += self._trending_quote(
                product, depth, fv, pos, limit, passive_size, skew_factor, spread
            )
        return orders
    # ─────────────────────────────────────────────────────────
    #  HYDROGEL CONSERVATIVE
    #  Hurst 0.974 trending but unpredictable direction
    #  Tiny size, very strong skew, no aggressive taking
    # ─────────────────────────────────────────────────────────

    def _hydrogel_conservative(self, product, depth, fv, pos, limit,
                                passive_size, skew_factor, spread) -> List[Order]:
        orders = []
        max_pos = 20  # hard cap much smaller than 200 limit

        # NO taking — only passive quoting
        # very strong inventory skew to flatten quickly
        inv_ratio = pos / max_pos if max_pos > 0 else 0
        skew = inv_ratio * skew_factor

        bid_px = round(fv - spread - skew)
        ask_px = round(fv + spread - skew)

        # only quote if not at hard position cap
        if pos < max_pos:
            buy_qty = min(passive_size, max_pos - pos)
            if buy_qty > 0:
                orders.append(Order(product, bid_px, buy_qty))

        if pos > -max_pos:
            sell_qty = min(passive_size, max_pos + pos)
            if sell_qty > 0:
                orders.append(Order(product, ask_px, -sell_qty))

        return orders

    # ─────────────────────────────────────────────────────────
    #  VEV OPTIONS — BSM market making with smile fit
    # ─────────────────────────────────────────────────────────

    def _get_tte(self, state: TradingState) -> float:
        """TTE in years."""
        if IS_BACKTEST:
            day = state.timestamp // TIMESTAMPS_PER_DAY
            t_frac = (state.timestamp % TIMESTAMPS_PER_DAY) / TIMESTAMPS_PER_DAY
            tte_days = max(0.0, 8.0 - day - t_frac)
        else:
            start_tte = LIVE_TTE_START.get(COMPETITION_ROUND, 5)
            t_frac = state.timestamp / TIMESTAMPS_PER_DAY
            tte_days = max(0.0, start_tte - t_frac)
        return tte_days / 365.0

    def _get_ve_price(self, state: TradingState) -> float:
        """Get current Velvetfruit Extract mid price."""
        if "VELVETFRUIT_EXTRACT" not in state.order_depths:
            return self.ve_price
        depth = state.order_depths["VELVETFRUIT_EXTRACT"]
        if not depth.buy_orders or not depth.sell_orders:
            return self.ve_price
        return (max(depth.buy_orders) + min(depth.sell_orders)) / 2.0

    def _fit_smile(self, state: TradingState, ve_price: float, tte: float):
        """
        Fit parabola to (moneyness, IV) across all strikes.
        Returns ((a, b, c), atm_iv) or (None, current_iv).
        """
        if tte <= 0:
            return None, self.current_iv

        data = []
        for product, K in VEV_STRIKES.items():
            if product in SKIP_VEVS:
                continue
            if product not in state.order_depths:
                continue
            depth = state.order_depths[product]
            if not depth.buy_orders or not depth.sell_orders:
                continue

            mid = (max(depth.buy_orders) + min(depth.sell_orders)) / 2.0
            iv = implied_vol(ve_price, K, tte, mid)
            if iv is None or iv < 0.05 or iv > 1.0:
                continue
            try:
                m = math.log(K / ve_price) / math.sqrt(tte)
                data.append((m, iv))
            except:
                continue

        if len(data) < 3:
            return None, self.current_iv

        # Cramer's rule for least squares parabola fit
        n = len(data)
        sm0 = n
        sm1 = sum(m for m, _ in data)
        sm2 = sum(m*m for m, _ in data)
        sm3 = sum(m**3 for m, _ in data)
        sm4 = sum(m**4 for m, _ in data)
        sy = sum(iv for _, iv in data)
        smy = sum(m*iv for m, iv in data)
        sm2y = sum(m*m*iv for m, iv in data)

        try:
            A = [[sm4, sm3, sm2],
                 [sm3, sm2, sm1],
                 [sm2, sm1, sm0]]
            B = [sm2y, smy, sy]

            def det3(m):
                return (m[0][0]*(m[1][1]*m[2][2] - m[1][2]*m[2][1]) -
                        m[0][1]*(m[1][0]*m[2][2] - m[1][2]*m[2][0]) +
                        m[0][2]*(m[1][0]*m[2][1] - m[1][1]*m[2][0]))

            d = det3(A)
            if abs(d) < 1e-10:
                return None, self.current_iv

            Aa = [[B[i], A[i][1], A[i][2]] for i in range(3)]
            Ab = [[A[i][0], B[i], A[i][2]] for i in range(3)]
            Ac = [[A[i][0], A[i][1], B[i]] for i in range(3)]

            a = det3(Aa) / d
            b = det3(Ab) / d
            c = det3(Ac) / d
            smoothed_iv = 0.7 * self.current_iv + 0.3 * c
            return (a, b, c), c
        except:
            return None, self.current_iv

    def _trade_vev(self, product, depth, pos, limit, S, T, atm_iv, passive_size, spread):
        """Use smile fit for per-strike fair IV, then BSM price."""
        orders = []
        K = VEV_STRIKES[product]

        # determine fair IV using smile
        if self.smile_coeffs is not None and T > 0:
            a, b, c = self.smile_coeffs
            try:
                m = math.log(K / S) / math.sqrt(T)
                fair_iv = a*m*m + b*m + c
                if fair_iv < 0.05 or fair_iv > 1.0:
                    fair_iv = atm_iv
            except:
                fair_iv = atm_iv
        else:
            fair_iv = atm_iv

        fv = bs_call(S, K, T, fair_iv)

        best_bid = max(depth.buy_orders)
        best_ask = min(depth.sell_orders)
        mid = (best_bid + best_ask) / 2.0

        # GUARD: skip if BSM and market disagree wildly
        if abs(fv - mid) > VEV_MAX_DEVIATION:
            return orders

        if fv < 1.0:
            return orders

        # taking when significantly mispriced
        for ask in sorted(depth.sell_orders):
            if ask > fv - VEV_EDGE_THRESHOLD:
                break
            qty = min(abs(depth.sell_orders[ask]), limit - pos)
            if qty > 0:
                orders.append(Order(product, ask, qty))
                pos += qty

        for bid in sorted(depth.buy_orders, reverse=True):
            if bid < fv + VEV_EDGE_THRESHOLD:
                break
            qty = min(abs(depth.buy_orders[bid]), limit + pos)
            if qty > 0:
                orders.append(Order(product, bid, -qty))
                pos -= qty

        # passive quoting around BSM
        bid_px = max(1, round(fv - spread))
        ask_px = max(bid_px + 1, round(fv + spread))

        bq = min(passive_size, limit - pos)
        sq = min(passive_size, limit + pos)
        if bq > 0: orders.append(Order(product, bid_px, bq))
        if sq > 0: orders.append(Order(product, ask_px, -sq))

        return orders