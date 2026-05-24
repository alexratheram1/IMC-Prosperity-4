from datamodel import OrderDepth, TradingState, Order
from typing import List, Dict, Any
import json
import numpy as np
import math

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
#  type:  "stable"      → fixed FV, penny jump, full capacity
#         "random_walk" → worst bid/ask FV, penny jump, full capacity
#         "volatile"    → Olivia detection + spike mean reversion
# ─────────────────────────────────────────────────────────────

PRODUCT_PARAMS = {
    "RAINFOREST_RESIN": {
        "type":        "stable",
        "fv":          10000,
        "limit":       50,
        "skew_factor": 1,
        "default_bid": 9996,   # fallback when no other MM present
        "default_ask": 10004,
    },
    "KELP": {
        "type":        "random_walk",
        "fv":          None,
        "limit":       50,
        "skew_factor": 5,
        "spread":      2, #2      # fallback spread when no other MM
    },
    "SQUID_INK": {
        "type":        "random_walk",
        "fv":          None,
        "limit":       50,
        "skew_factor": 5,
        "spread":      2,
    },
    "EMERALDS": {
        "type":        "stable",
        "fv":          10000,
        "limit":       50,
        "skew_factor": 1,
        "default_bid": 9996,
        "default_ask": 10004,
    },
    "TOMATOES": {
        "type":        "random_walk",
        "fv":          None,
        "limit":       50,
        "skew_factor": 5,
        "spread":      2,
    },
}

# ─────────────────────────────────────────────────────────────
#  CONSTANTS
# ─────────────────────────────────────────────────────────────

POSITION_FRAC  = 0.8
FLATTEN_THRESH = 35

# Olivia detection
OLIVIA_QTY      = 15
OLIVIA_PRODUCTS = {"SQUID_INK", "KELP", "CROISSANTS"}

# Squid ink spike detection
SPIKE_WINDOW = 50
SPIKE_THRESH = 2.0


# ─────────────────────────────────────────────────────────────
#  TRADER
# ─────────────────────────────────────────────────────────────

class Trader:

    def __init__(self):
        # within-timestamp order tracking per product
        # KEY FIX: tracks how much we've already ordered this timestamp
        # so taking + passive quoting never exceeds position limits
        self.buy_orders:  Dict[str, int] = {}
        self.sell_orders: Dict[str, int] = {}
        self.positions:   Dict[str, int] = {}

        # price history for spike detection
        self.price_history:     Dict[str, List[float]] = {}
        self.price_diffs:       Dict[str, List[float]] = {}
        self.prev_vol:          Dict[str, float]       = {}
        self.prev_price:        Dict[str, float]       = {}

        # Olivia signal
        self.olivia_signal: Dict[str, str]  = {}
        self.daily_min:     Dict[str, float] = {}
        self.daily_max:     Dict[str, float] = {}
        self.last_day:      int              = -999

    def _reset(self, state: TradingState):
        """Reset within-timestamp order counters. Called at start of each run()."""
        self.buy_orders  = {}
        self.sell_orders = {}
        self.positions   = {}

        for product in state.order_depths:
            self.buy_orders[product]  = 0
            self.sell_orders[product] = 0
            self.positions[product]   = state.position.get(product, 0)

    def _max_buy(self, product, limit) -> int:
        return limit - self.positions[product] - self.buy_orders[product]

    def _max_sell(self, product, limit) -> int:
        return self.positions[product] + limit - self.sell_orders[product]

    def _send_buy(self, product, price, qty) -> Order:
        self.buy_orders[product] += qty
        return Order(product, int(price), qty)

    def _send_sell(self, product, price, qty) -> Order:
        self.sell_orders[product] += qty
        return Order(product, int(price), -qty)

    def run(self, state: TradingState):
        self._reset(state)
        result = {}

        # reset daily tracking
        current_day = state.timestamp // 1_000_000
        if current_day != self.last_day:
            self.daily_min     = {}
            self.daily_max     = {}
            self.olivia_signal = {}
            self.last_day      = current_day

        # update Olivia signal from market trades
        self._update_olivia(state)

        for product, depth in state.order_depths.items():
            if not depth.buy_orders or not depth.sell_orders:
                continue

            orders: List[Order] = []

            params = PRODUCT_PARAMS.get(product, {
                "type": "random_walk", "fv": None,
                "limit": 50, "skew_factor": 8, "spread": 2,
            })

            ptype  = params["type"]
            limit  = params["limit"]

            # update daily min/max
            best_bid  = max(depth.buy_orders)
            best_ask  = min(depth.sell_orders)
            worst_bid = min(depth.buy_orders)
            worst_ask = max(depth.sell_orders)
            mid       = (best_bid + best_ask) / 2

            self.daily_min[product] = min(self.daily_min.get(product, mid), mid)
            self.daily_max[product] = max(self.daily_max.get(product, mid), mid)

            if ptype == "stable":
                orders = self._trade_stable(product, depth, params, state)

            elif ptype == "random_walk":
                orders = self._trade_random_walk(product, depth, params, mid)

            elif ptype == "volatile":
                orders = self._trade_volatile(product, depth, params, mid)

            result[product] = orders

        logger.flush(state, result, 0, "")
        return result, 0, ""

    # ─────────────────────────────────────────────────────────
    #  STABLE — Resin / Emeralds
    #  Full capacity quoting with within-timestamp tracking
    #  Dynamic penny jumping with fallback to 9996/10004
    # ─────────────────────────────────────────────────────────

    def _trade_stable(self, product, depth, params, state) -> List[Order]:
        orders  = []
        fv      = params["fv"]
        limit   = params["limit"]
        sf      = params["skew_factor"]
        def_bid = params.get("default_bid", fv - 4)
        def_ask = params.get("default_ask", fv + 4)

        # ── 1. Take anything mispriced ────────────────────────
        for ask in sorted(depth.sell_orders):
            if ask >= fv:
                break
            qty = min(abs(depth.sell_orders[ask]), self._max_buy(product, limit))
            if qty > 0:
                orders.append(self._send_buy(product, ask, qty))

        for bid in sorted(depth.buy_orders, reverse=True):
            if bid <= fv:
                break
            qty = min(abs(depth.buy_orders[bid]), self._max_sell(product, limit))
            if qty > 0:
                orders.append(self._send_sell(product, bid, qty))

        # ── 2. Position reducing at FV ────────────────────────
        pos    = self.positions[product]
        fv_int = round(fv)

        if pos > FLATTEN_THRESH and fv_int in depth.buy_orders:
            qty = min(abs(depth.buy_orders[fv_int]), self._max_sell(product, limit))
            if qty > 0:
                orders.append(self._send_sell(product, fv_int, qty))

        elif pos < -FLATTEN_THRESH and fv_int in depth.sell_orders:
            qty = min(abs(depth.sell_orders[fv_int]), self._max_buy(product, limit))
            if qty > 0:
                orders.append(self._send_buy(product, fv_int, qty))

        # ── 3. Dynamic penny jump — full remaining capacity ───
        # find best bid/ask from OTHER market makers (not the wall bot)
        other_bid = None
        other_ask = None

        for bid in sorted(depth.buy_orders, reverse=True):
            if bid < fv:  # only look below FV
                other_bid = bid
                break

        for ask in sorted(depth.sell_orders):
            if ask > fv:  # only look above FV
                other_ask = ask
                break

        # penny jump inside them, or fall back to defaults
        if other_bid is not None and other_ask is not None:
            buy_px  = other_bid + 1
            sell_px = other_ask - 1
        else:
            buy_px  = def_bid
            sell_px = def_ask

        # never cross FV
        buy_px  = min(buy_px,  fv - 1)
        sell_px = max(sell_px, fv + 1)

        # inventory skew
        pos_after = self.positions[product] + self.buy_orders[product] - self.sell_orders[product]
        skew      = (pos_after / limit) * sf
        buy_px    = round(buy_px  - skew)
        sell_px   = round(sell_px - skew)

        max_b = self._max_buy(product, limit)
        max_s = self._max_sell(product, limit)

        # quote full remaining capacity
        if max_b > 0:
            orders.append(self._send_buy(product, buy_px, max_b))
        if max_s > 0:
            orders.append(self._send_sell(product, sell_px, max_s))

        return orders

    # ─────────────────────────────────────────────────────────
    #  RANDOM WALK — Kelp / Tomatoes
    #  Worst bid/ask FV, dynamic penny jump, full capacity
    # ─────────────────────────────────────────────────────────

    def _trade_random_walk(self, product, depth, params, mid) -> List[Order]:
        orders  = []
        limit   = params["limit"]
        sf      = params["skew_factor"]
        spread  = params.get("spread", 2)

        worst_bid = min(depth.buy_orders)
        worst_ask = max(depth.sell_orders)
        fv        = (worst_bid + worst_ask) / 2

        # ── 1. Take mispriced ────────────────────────────────
        for ask in sorted(depth.sell_orders):
            if ask >= fv:
                break
            qty = min(abs(depth.sell_orders[ask]), self._max_buy(product, limit))
            if qty > 0:
                orders.append(self._send_buy(product, ask, qty))

        for bid in sorted(depth.buy_orders, reverse=True):
            if bid <= fv:
                break
            qty = min(abs(depth.buy_orders[bid]), self._max_sell(product, limit))
            if qty > 0:
                orders.append(self._send_sell(product, bid, qty))

        # ── 2. Dynamic penny jump or fixed spread ─────────────
        fv_int    = round(fv)
        other_bid = None
        other_ask = None

        for bid in sorted(depth.buy_orders, reverse=True):
            if bid < fv_int:
                other_bid = bid
                break

        for ask in sorted(depth.sell_orders):
            if ask > fv_int:
                other_ask = ask
                break

        if other_bid is not None and other_ask is not None:
            buy_px  = other_bid + 1
            sell_px = other_ask - 1
            # don't cross FV
            buy_px  = min(buy_px,  math.floor(fv))
            sell_px = max(sell_px, math.ceil(fv))
        else:
            buy_px  = math.floor(fv) - spread
            sell_px = math.ceil(fv)  + spread

        # inventory skew
        pos_after = self.positions[product] + self.buy_orders[product] - self.sell_orders[product]
        skew      = (pos_after / limit) * sf

        # don't buy at FV if already long, don't sell at FV if already short
        pos = self.positions[product]
        if not (pos > 0 and float(buy_px) == fv):
            buy_px_skewed = round(buy_px - skew)
            max_b = self._max_buy(product, limit)
            if max_b > 0:
                orders.append(self._send_buy(product, buy_px_skewed, max_b))

        if not (pos < 0 and float(sell_px) == fv):
            sell_px_skewed = round(sell_px - skew)
            max_s = self._max_sell(product, limit)
            if max_s > 0:
                orders.append(self._send_sell(product, sell_px_skewed, max_s))

        return orders

    # ─────────────────────────────────────────────────────────
    #  VOLATILE — Squid Ink equivalent
    #  Olivia signal priority + spike detection fallback
    # ─────────────────────────────────────────────────────────

    def _trade_volatile(self, product, depth, params, mid) -> List[Order]:
        orders = []
        limit  = params["limit"]
        sf     = params["skew_factor"]
        spread = params.get("spread", 2)

        worst_bid = min(depth.buy_orders)
        worst_ask = max(depth.sell_orders)
        fv        = (worst_bid + worst_ask) / 2

        # update price history
        if product not in self.price_history:
            self.price_history[product] = []
            self.price_diffs[product]   = []
            self.prev_vol[product]      = 0.0
            self.prev_price[product]    = mid

        hist = self.price_history[product]
        hist.append(mid)
        if len(hist) > 1:
            self.price_diffs[product].append(mid - hist[-2])

        # ── Olivia signal takes priority ─────────────────────
        signal = self.olivia_signal.get(product)

        if signal == 'BUY':
            qty = self._max_buy(product, limit)
            if qty > 0:
                orders.append(self._send_buy(product, min(depth.sell_orders), qty))
            self.prev_price[product] = mid
            return orders

        elif signal == 'SELL':
            qty = self._max_sell(product, limit)
            if qty > 0:
                orders.append(self._send_sell(product, max(depth.buy_orders), qty))
            self.prev_price[product] = mid
            return orders

        # ── Spike / BANANA ZONE detection ────────────────────
        diffs = self.price_diffs[product]
        if len(diffs) >= SPIKE_WINDOW:
            volatility = np.std(diffs[-SPIKE_WINDOW:])
            prev_vol   = self.prev_vol[product]
            delta_vol  = abs(volatility - prev_vol)
            self.prev_vol[product] = volatility

            if delta_vol > SPIKE_THRESH:
                if self.prev_price[product] > fv:
                    # price crashed — buy
                    for ask in sorted(depth.sell_orders)[:3]:
                        qty = min(abs(depth.sell_orders[ask]), self._max_buy(product, limit))
                        if qty > 0:
                            orders.append(self._send_buy(product, ask, qty))
                else:
                    # price spiked — sell
                    for bid in sorted(depth.buy_orders, reverse=True)[:3]:
                        qty = min(abs(depth.buy_orders[bid]), self._max_sell(product, limit))
                        if qty > 0:
                            orders.append(self._send_sell(product, bid, qty))

                self.prev_price[product] = mid
                return orders

        # ── No signal — fall back to random walk ─────────────
        orders += self._trade_random_walk(product, depth, params, mid)
        self.prev_price[product] = mid
        return orders

    # ─────────────────────────────────────────────────────────
    #  OLIVIA DETECTION
    # ─────────────────────────────────────────────────────────

    def _update_olivia(self, state: TradingState):
        for product, trades in state.market_trades.items():
            if product not in OLIVIA_PRODUCTS:
                continue

            daily_min = self.daily_min.get(product)
            daily_max = self.daily_max.get(product)

            for trade in trades:
                qty   = abs(trade.quantity)
                price = trade.price

                # Round 5 named detection
                if hasattr(trade, 'buyer') and trade.buyer == 'Olivia':
                    self.olivia_signal[product] = 'BUY'
                    continue
                if hasattr(trade, 'seller') and trade.seller == 'Olivia':
                    self.olivia_signal[product] = 'SELL'
                    continue

                # Anonymous detection — qty=15 at daily extremes
                if qty != OLIVIA_QTY:
                    continue
                if daily_min is not None and price <= daily_min:
                    self.olivia_signal[product] = 'BUY'
                elif daily_max is not None and price >= daily_max:
                    self.olivia_signal[product] = 'SELL'