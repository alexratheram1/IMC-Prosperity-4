from datamodel import OrderDepth, TradingState, Order
from typing import List, Dict, Any
import json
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
    "RAINFOREST_RESIN": {
        "type":         "stable",
        "fv":           10000,
        "limit":        50,
        "passive_size": 8,
        "skew_factor":  1,
        "spread":       1,
    },
    "KELP": {
        "type":         "trending",
        "fv":           None,
        "limit":        50,
        "passive_size": 15,
        "skew_factor":  5,
        "spread":       2,
    },
    "SQUID_INK": {
        "type":         "stable",
        "fv":           10000,
        "limit":        50,
        "passive_size": 20,
        "skew_factor":  1,
        "spread":       1,
    },
    "EMERALDS": {
        "type":         "stable",
        "fv":           10000,
        "limit":        50,
        "passive_size": 8,
        "skew_factor":  1,
        "spread":       1,
    },
    "TOMATOES": {
        "type":         "random_walk",
        "fv":           None,
        "limit":        50,
        "passive_size": 7,
        "skew_factor":  5,
        "spread":       2,
    },
    "ASH_COATED_OSMIUM": {
        "type":         "stable",
        "fv":           10000,
        "limit":        80,   # updated
        "passive_size": 40,   # increased
        "skew_factor":  1,
        "spread":       1,
    },
    "INTARIAN_PEPPER_ROOT": {
        "type":         "pepper_root_hybrid",
        "fv":           None,
        "limit":        80,   # updated
        "passive_size": 12,
        "skew_factor":  3,
        "spread":       2,
    },
}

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
            result[product] = orders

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