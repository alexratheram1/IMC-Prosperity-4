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
        base_length = len(self.to_json([
            self.compress_state(state, ""), self.compress_orders(orders),
            conversions, "", "",
        ]))
        max_item_length = (self.max_log_length - base_length) // 3
        print(self.to_json([
            self.compress_state(state, self.truncate(state.traderData, max_item_length)),
            self.compress_orders(orders), conversions,
            self.truncate(trader_data, max_item_length),
            self.truncate(self.logs, max_item_length),
        ]))
        self.logs = ""

    def compress_state(self, state, td):
        return [state.timestamp, td, self.compress_listings(state.listings),
                self.compress_order_depths(state.order_depths),
                self.compress_trades(state.own_trades),
                self.compress_trades(state.market_trades),
                state.position, self.compress_observations(state.observations)]
    def compress_listings(self, l): return [[v.symbol,v.product,v.denomination] for v in l.values()]
    def compress_order_depths(self, od): return [[s,o.buy_orders,o.sell_orders] for s,o in od.items()]
    def compress_trades(self, t): return [[x.symbol,x.price,x.quantity,x.buyer,x.seller,x.timestamp] for a in t.values() for x in a]
    def compress_observations(self, obs):
        co={}
        for p,o in obs.conversionObservations.items():
            co[p]=[o.bidPrice,o.askPrice,o.transportFees,o.exportTariff,o.importTariff,o.sunlight,o.humidity]
        return [obs.plainValueObservations, co]
    def compress_orders(self, o): return [[x.symbol,x.price,x.quantity] for a in o.values() for x in a]
    def to_json(self, v): return json.dumps(v, cls=ProsperityEncoder, separators=(",",":"))
    def truncate(self, v, m): return v if len(v)<=m else v[:m-3]+"..."

class ProsperityEncoder(json.JSONEncoder):
    def default(self, o): return list(o)

logger = Logger()

# ─────────────────────────────────────────────────────────────
#  PRODUCT PARAMETERS
# ─────────────────────────────────────────────────────────────

PRODUCT_PARAMS = {
    "RAINFOREST_RESIN":      {"type":"stable","fv":10000,"limit":50,"passive_size":8,"skew_factor":1,"spread":1},
    "KELP":                  {"type":"trending","fv":None,"limit":50,"passive_size":15,"skew_factor":5,"spread":2},
    "SQUID_INK":             {"type":"stable","fv":10000,"limit":50,"passive_size":20,"skew_factor":1,"spread":1},
    "EMERALDS":              {"type":"stable","fv":10000,"limit":50,"passive_size":8,"skew_factor":1,"spread":1},
    "TOMATOES":              {"type":"random_walk","fv":None,"limit":50,"passive_size":7,"skew_factor":5,"spread":2},
    "ASH_COATED_OSMIUM":     {"type":"stable","fv":10000,"limit":80,"passive_size":40,"skew_factor":1,"spread":1},
    "INTARIAN_PEPPER_ROOT":  {"type":"pepper_root_hybrid","fv":None,"limit":80,"passive_size":12,"skew_factor":3,"spread":2},
    # ── Round 3/4 ──
    "HYDROGEL_PACK":         {"type":"hydrogel_mm","fv":None,"limit":200,"passive_size":10,"skew_factor":3,"spread":8},
    "VELVETFRUIT_EXTRACT":   {"type":"random_walk","fv":None,"limit":200,"passive_size":15,"skew_factor":4,"spread":3},
    # VEVs
    "VEV_4000": {"type":"vev_mm","fv":None,"limit":300,"passive_size":4,"skew_factor":0,"spread":10},
    "VEV_4500": {"type":"vev_skip","fv":None,"limit":300,"passive_size":0,"skew_factor":0,"spread":0},
    "VEV_5000": {"type":"vev_skip","fv":None,"limit":300,"passive_size":0,"skew_factor":0,"spread":0},
    "VEV_5100": {"type":"vev_skip","fv":None,"limit":300,"passive_size":0,"skew_factor":0,"spread":0},
    "VEV_5200": {"type":"vev_skip","fv":None,"limit":300,"passive_size":10,"skew_factor":0,"spread":1},
    "VEV_5300": {"type":"vev_skip","fv":None,"limit":300,"passive_size":10,"skew_factor":0,"spread":1},
    "VEV_5400": {"type":"vev_skip","fv":None,"limit":300,"passive_size":10,"skew_factor":0,"spread":1},
    "VEV_5500": {"type":"vev_skip","fv":None,"limit":300,"passive_size":0,"skew_factor":0,"spread":0},
    "VEV_6000": {"type":"vev_skip","fv":None,"limit":300,"passive_size":0,"skew_factor":0,"spread":0},
    "VEV_6500": {"type":"vev_skip","fv":None,"limit":300,"passive_size":0,"skew_factor":0,"spread":0},
}

VEV_STRIKES = {"VEV_4000":4000,"VEV_4500":4500,"VEV_5000":5000,"VEV_5100":5100,
               "VEV_5200":5200,"VEV_5300":5300,"VEV_5400":5400,"VEV_5500":5500,
               "VEV_6000":6000,"VEV_6500":6500}

REALIZED_VOL     = 0.345
COMPETITION_ROUND= 4
IS_BACKTEST      = True
LIVE_TTE_START   = {3:5, 4:4, 5:3}
TS_PER_DAY       = 1_000_000

POSITION_FRAC    = 0.8
FLATTEN_THRESH   = 30
MARK67_NAME      = "Mark 67"
MARK67_DECAY     = 15
OLIVIA_QTY       = 15
OLIVIA_PRODUCTS  = {"SQUID_INK","KELP","CROISSANTS"}
SPIKE_WINDOW     = 10
SPIKE_THRESH     = 3.0

# ─────────────────────────────────────────────────────────────
#  BLACK-SCHOLES
# ─────────────────────────────────────────────────────────────
def norm_cdf(x): return 0.5*(1+math.erf(x/math.sqrt(2)))
def bs_call(S,K,T,sig,r=0):
    if T<=0: return max(S-K,0.0)
    if sig<=0 or S<=0: return max(S-K,0.0)
    d1=(math.log(S/K)+(r+0.5*sig**2)*T)/(sig*math.sqrt(T))
    d2=d1-sig*math.sqrt(T)
    return S*norm_cdf(d1)-K*math.exp(-r*T)*norm_cdf(d2)

# ─────────────────────────────────────────────────────────────
#  TRADER
# ─────────────────────────────────────────────────────────────
class Trader:
    def __init__(self):
        self.price_history={}
        self.olivia_signal={}
        self.daily_min={}
        self.daily_max={}
        self.last_day=-999
        self.pepper_recent_high={}
        self.mark67_signal=False
        self.mark67_age=0
        self.ve_price=5250.0

    def bid(self): return 5002

    def run(self, state: TradingState):
        result={}
        day=state.timestamp//TS_PER_DAY
        if day!=self.last_day:
            self.daily_min={}; self.daily_max={}; self.olivia_signal={}
            self.pepper_recent_high={}; self.mark67_signal=False; self.mark67_age=0
            self.last_day=day

        self._update_olivia(state)
        self._update_mark67(state)

        for product,depth in state.order_depths.items():
            pos=state.position.get(product,0)
            orders=[]
            if not depth.buy_orders or not depth.sell_orders:
                result[product]=orders; continue

            bb=max(depth.buy_orders); ba=min(depth.sell_orders)
            wb=min(depth.buy_orders); wa=max(depth.sell_orders)
            mid=(bb+ba)/2
            self.daily_min[product]=min(self.daily_min.get(product,mid),mid)
            self.daily_max[product]=max(self.daily_max.get(product,mid),mid)

            p=PRODUCT_PARAMS.get(product,{"type":"random_walk","fv":None,"limit":50,"passive_size":5,"skew_factor":8,"spread":1})
            pt=p["type"]; lim=p["limit"]; ps=p["passive_size"]; sf=p["skew_factor"]; sp=p["spread"]

            if pt=="stable":
                fv=p["fv"]
                orders+=self._take(product,depth,fv,pos,lim)
                pos=state.position.get(product,0)
                orders+=self._flatten_at_fv(product,depth,fv,pos,lim)
                pos=state.position.get(product,0)
                orders+=self._penny_jump(product,depth,fv,pos,lim,ps,sf)
            elif pt=="random_walk":
                fv=(wb+wa)/2
                orders+=self._take(product,depth,fv,pos,lim)
                pos=state.position.get(product,0)
                orders+=self._passive_quote(product,fv,pos,lim,ps,sf,sp)
            elif pt=="volatile":
                fv=(wb+wa)/2
                orders+=self._volatile(product,depth,fv,pos,lim,ps,sf,sp,mid)
            elif pt=="trending":
                fv=(wb+wa)/2
                orders+=self._trending(product,depth,fv,pos,lim,ps,sf,sp)
            elif pt=="pepper_root_hybrid":
                fv=(wb+wa)/2
                orders+=self._pepper(product,depth,fv,pos,lim,ps,sf,sp,mid)
            elif pt=="hydrogel_mm":
                orders+=self._hydrogel_mm(product,depth,mid,pos,lim,ps,sf,sp)
            elif pt=="ve_signal":
                fv=(wb+wa)/2
                orders+=self._ve_signal(product,depth,fv,pos,lim,ps,sf,sp,mid)
            elif pt=="vev_mm":
                orders+=self._vev_mm(product,depth,pos,lim,ps,sp,state)
            elif pt=="vev_sell":
                orders+=self._vev_sell(product,depth,pos,lim,ps,sp,state)

            result[product]=orders

        logger.flush(state,result,0,"")
        return result,0,""

    # ── MARK 67 DETECTION ──
    def _update_mark67(self, state):
        if self.mark67_signal:
            self.mark67_age+=1
            if self.mark67_age>MARK67_DECAY:
                self.mark67_signal=False; self.mark67_age=0
        if "VELVETFRUIT_EXTRACT" not in state.market_trades: return
        for t in state.market_trades["VELVETFRUIT_EXTRACT"]:
            if hasattr(t,'buyer') and t.buyer==MARK67_NAME:
                self.mark67_signal=True; self.mark67_age=0

    # ── VE SIGNAL STRATEGY ──
    # Mark 67: 76% hit rate, +2.24 avg ret at 1000 ticks
    # Key fix: don't go to full limit (200), cap signal position at 50
    # Always run MM underneath so skew unwinds position naturally
    def _ve_signal(self, product, depth, fv, pos, lim, ps, sf, sp, mid):
        orders=[]
        SIGNAL_MAX_POS = 50  # don't overcommit on signal
        if self.mark67_signal and pos < SIGNAL_MAX_POS:
            take_qty = min(SIGNAL_MAX_POS - pos, 20)  # take up to 20 per tick
            if take_qty > 0:
                for ap in sorted(depth.sell_orders):
                    tq=min(abs(depth.sell_orders[ap]), take_qty)
                    if tq>0: orders.append(Order(product,ap,tq)); take_qty-=tq; pos+=tq
                    if take_qty<=0: break
        # Always run MM — this unwinds signal positions via skew
        orders+=self._take(product,depth,fv,pos,lim)
        pa=pos+sum(o.quantity for o in orders)
        orders+=self._passive_quote(product,fv,pa,lim,ps,sf,sp)
        return orders

    # ── HYDROGEL MM ──
    def _hydrogel_mm(self, product, depth, mid, pos, lim, ps, sf, sp):
        orders=[]; fv=mid
        for ap in sorted(depth.sell_orders):
            if ap<fv-1:
                q=min(abs(depth.sell_orders[ap]),lim-pos)
                if q>0: orders.append(Order(product,ap,q)); pos+=q
        for bp in sorted(depth.buy_orders,reverse=True):
            if bp>fv+1:
                q=min(abs(depth.buy_orders[bp]),lim+pos)
                if q>0: orders.append(Order(product,bp,-q)); pos-=q
        ir=pos/lim; sk=ir*sf
        bidp=round(fv-sp-sk); askp=round(fv+sp-sk)
        bq=min(ps,lim-pos); sq=min(ps,lim+pos)
        if bq>0: orders.append(Order(product,bidp,bq))
        if sq>0: orders.append(Order(product,askp,-sq))
        return orders

    # ── VEV MM (deep ITM, e.g. VEV_4000) ──
    def _vev_mm(self, product, depth, pos, lim, ps, sp, state):
        orders=[]; K=VEV_STRIKES.get(product,4000)
        ve=self._get_ve(state); tte=self._get_tte(state)
        fv=bs_call(ve,K,tte,REALIZED_VOL)
        if fv<1: return orders
        for a in sorted(depth.sell_orders):
            if a>=fv-2: break
            q=min(abs(depth.sell_orders[a]),lim-pos)
            if q>0: orders.append(Order(product,a,q)); pos+=q
        for b in sorted(depth.buy_orders,reverse=True):
            if b<=fv+2: break
            q=min(abs(depth.buy_orders[b]),lim+pos)
            if q>0: orders.append(Order(product,b,-q)); pos-=q
        bp=max(1,round(fv-sp)); ap=round(fv+sp)
        bq=min(ps,lim-pos); sq=min(ps,lim+pos)
        if bq>0: orders.append(Order(product,bp,bq))
        if sq>0: orders.append(Order(product,ap,-sq))
        return orders

    # ── VEV SELL (OTM options overpriced by market) ──
    # Cap short at 100 (not 300), stop selling when TTE < 1 day
    def _vev_sell(self, product, depth, pos, lim, ps, sp, state):
        orders=[]; K=VEV_STRIKES.get(product)
        if K is None: return orders
        ve=self._get_ve(state); tte=self._get_tte(state)
        fv=bs_call(ve,K,tte,REALIZED_VOL)
        if fv<0.5: return orders
        MAX_SHORT = 100  # don't go beyond -100
        # Don't sell options near expiry — gamma risk too high
        tte_days = tte * 365.0
        if tte_days < 1.0:
            # Near expiry: only flatten existing positions
            if pos < 0:
                # Buy back to flatten
                for a in sorted(depth.sell_orders):
                    if a > fv + 2: break
                    q = min(abs(depth.sell_orders[a]), abs(pos))
                    if q > 0: orders.append(Order(product, a, q)); pos += q
            return orders
        # Take cheap buys
        for a in sorted(depth.sell_orders):
            if a>=fv-2: break
            q=min(abs(depth.sell_orders[a]),lim-pos)
            if q>0: orders.append(Order(product,a,q)); pos+=q
        # Sell overpriced (main edge) — respect MAX_SHORT
        sell_room = MAX_SHORT + pos  # pos is negative when short
        if sell_room > 0:
            for b in sorted(depth.buy_orders,reverse=True):
                if b<=fv+1: break
                q=min(abs(depth.buy_orders[b]), sell_room, lim+pos)
                if q>0: orders.append(Order(product,b,-q)); pos-=q; sell_room-=q
        # Passive with sell bias — respect MAX_SHORT
        bp=max(1,round(fv-sp-1)); ap=max(bp+1,round(fv+sp))
        bq=min(ps//2,lim-pos); sq=min(ps, MAX_SHORT+pos, lim+pos)
        if bq>0: orders.append(Order(product,bp,bq))
        if sq>0: orders.append(Order(product,ap,-sq))
        return orders

    # ── OLIVIA ──
    def _update_olivia(self, state):
        for prod,trs in state.market_trades.items():
            if prod not in OLIVIA_PRODUCTS: continue
            dmin=self.daily_min.get(prod); dmax=self.daily_max.get(prod)
            for t in trs:
                q=abs(t.quantity); p=t.price
                if hasattr(t,'buyer') and t.buyer=='Olivia': self.olivia_signal[prod]='BUY'; continue
                if hasattr(t,'seller') and t.seller=='Olivia': self.olivia_signal[prod]='SELL'; continue
                if q!=OLIVIA_QTY: continue
                if dmin is not None and p<=dmin: self.olivia_signal[prod]='BUY'
                elif dmax is not None and p>=dmax: self.olivia_signal[prod]='SELL'

    # ── VOLATILE ──
    def _volatile(self, product, depth, fv, pos, lim, ps, sf, sp, mid):
        orders=[]
        if product not in self.price_history: self.price_history[product]=[]
        self.price_history[product].append(mid); prices=self.price_history[product]
        sig=self.olivia_signal.get(product)
        if sig=='BUY':
            q=lim-pos
            if q>0: orders.append(Order(product,min(depth.sell_orders),q))
            return orders
        elif sig=='SELL':
            q=lim+pos
            if q>0: orders.append(Order(product,max(depth.buy_orders),-q))
            return orders
        if len(prices)>=SPIKE_WINDOW+1:
            w=prices[-(SPIKE_WINDOW+1):-1]; s=np.std(w); lm=prices[-1]-prices[-2]
            if s>0 and abs(lm)>SPIKE_THRESH*s:
                if lm>0:
                    q=min(ps*3,lim+pos)
                    if q>0: orders.append(Order(product,max(depth.buy_orders),-q))
                else:
                    q=min(ps*3,lim-pos)
                    if q>0: orders.append(Order(product,min(depth.sell_orders),q))
                return orders
        orders+=self._take(product,depth,fv,pos,lim)
        pa=pos+sum(o.quantity for o in orders)
        orders+=self._passive_quote(product,fv,pa,lim,ps,sf,sp)
        return orders

    # ── FLATTEN AT FV ──
    def _flatten_at_fv(self, product, depth, fv, pos, lim):
        orders=[]
        if abs(pos)<=FLATTEN_THRESH: return orders
        fi=round(fv)
        if pos>FLATTEN_THRESH and fi in depth.buy_orders:
            q=min(abs(depth.buy_orders[fi]),pos-FLATTEN_THRESH)
            if q>0: orders.append(Order(product,fi,-q)); orders.append(Order(product,fi+3,-q))
        elif pos<-FLATTEN_THRESH and fi in depth.sell_orders:
            q=min(abs(depth.sell_orders[fi]),abs(pos)-FLATTEN_THRESH)
            if q>0: orders.append(Order(product,fi,q)); orders.append(Order(product,fi-3,q))
        return orders

    # ── TAKE ──
    def _take(self, product, depth, fv, pos, lim):
        orders=[]
        for ap in sorted(depth.sell_orders):
            if ap<=fv:
                q=min(abs(depth.sell_orders[ap]),lim-pos)
                if q>0: orders.append(Order(product,ap,q)); pos+=q
        for bp in sorted(depth.buy_orders,reverse=True):
            if bp>fv:
                q=min(abs(depth.buy_orders[bp]),lim+pos)
                if q>0: orders.append(Order(product,bp,-q)); pos-=q
        return orders

    # ── PENNY JUMP ──
    def _penny_jump(self, product, depth, fv, pos, lim, ps, sf):
        orders=[]; ir=pos/lim; sk=ir*sf
        bp=round(fv-7-sk); ap=round(fv+7-sk)
        bq=min(ps,lim-pos); sq=min(ps,lim+pos)
        if bq>0: orders.append(Order(product,bp,bq))
        if sq>0: orders.append(Order(product,ap,-sq))
        return orders

    # ── PASSIVE QUOTE ──
    def _passive_quote(self, product, fv, pos, lim, ps, sf, sp):
        orders=[]; ir=pos/lim; sk=ir*sf
        bp=round(fv-sp-sk); ap=round(fv+sp-sk)
        bq=min(ps,lim-pos); sq=min(ps,lim+pos)
        if bq>0: orders.append(Order(product,bp,bq))
        if sq>0: orders.append(Order(product,ap,-sq))
        return orders

    # ── TRENDING ──
    def _trending(self, product, depth, fv, pos, lim, ps, sf, sp):
        orders=[]
        if not hasattr(self,'trend_prices'): self.trend_prices={}
        if product not in self.trend_prices: self.trend_prices[product]=[]
        self.trend_prices[product].append(fv); prices=self.trend_prices[product]
        if len(prices)<10:
            orders+=self._passive_quote(product,fv,pos,lim,ps,sf,sp); return orders
        mom=prices[-1]-prices[-10]; ir=pos/lim; sk=ir*sf
        if mom>0:
            bp=round(fv-sp-sk); bq=min(ps,lim-pos)
            if bq>0: orders.append(Order(product,bp,bq))
            for ap in sorted(depth.sell_orders):
                if ap<fv:
                    q=min(abs(depth.sell_orders[ap]),lim-pos)
                    if q>0: orders.append(Order(product,ap,q)); pos+=q
        elif mom<0:
            ap=round(fv+sp-sk); sq=min(ps,lim+pos)
            if sq>0: orders.append(Order(product,ap,-sq))
            for bp in sorted(depth.buy_orders,reverse=True):
                if bp>fv:
                    q=min(abs(depth.buy_orders[bp]),lim+pos)
                    if q>0: orders.append(Order(product,bp,-q)); pos-=q
        if abs(pos)/lim>POSITION_FRAC:
            orders+=self._passive_quote(product,fv,pos,lim,ps,sf,sp)
        return orders

    # ── PEPPER ROOT ──
    def _pepper(self, product, depth, fv, pos, lim, ps, sf, sp, mid):
        orders=[]
        if product not in self.pepper_recent_high: self.pepper_recent_high[product]=mid
        if mid>self.pepper_recent_high[product]: self.pepper_recent_high[product]=mid
        dd=self.pepper_recent_high[product]-mid
        if dd<25:
            q=lim-pos
            if q>0 and depth.sell_orders:
                ba=min(depth.sell_orders); tq=min(q,abs(depth.sell_orders[ba]))
                if tq>0: orders.append(Order(product,ba,tq))
        else:
            if pos>0:
                q=min(pos,abs(depth.buy_orders.get(max(depth.buy_orders),0)))
                if q>0: orders.append(Order(product,max(depth.buy_orders),-q))
            orders+=self._trending(product,depth,fv,pos,lim,ps,sf,sp)
        return orders

    # ── VEV HELPERS ──
    def _get_tte(self, state):
        if IS_BACKTEST:
            d=state.timestamp//TS_PER_DAY; tf=(state.timestamp%TS_PER_DAY)/TS_PER_DAY
            return max(0.01,4.0-d-tf)/365.0
        st=LIVE_TTE_START.get(COMPETITION_ROUND,4)
        return max(0.01,st-state.timestamp/TS_PER_DAY)/365.0

    def _get_ve(self, state):
        if "VELVETFRUIT_EXTRACT" not in state.order_depths: return self.ve_price
        d=state.order_depths["VELVETFRUIT_EXTRACT"]
        if not d.buy_orders or not d.sell_orders: return self.ve_price
        self.ve_price=(max(d.buy_orders)+min(d.sell_orders))/2.0
        return self.ve_price