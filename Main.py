# ============================================================
# Main.py — cTrader Open API R_100 ML bot (COMPLETE)
# ============================================================
import os, time, pickle, threading
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from colorama import Fore, init
init(autoreset=True)

from dotenv import load_dotenv
load_dotenv()

# ---------- Config ----------
CLIENT_ID     = os.environ["CTRADER_CLIENT_ID"]
CLIENT_SECRET = os.environ["CTRADER_CLIENT_SECRET"]
ACCESS_TOKEN  = os.environ["CTRADER_ACCESS_TOKEN"]
CTID          = int(os.environ["CTRADER_CTID"])
ENV           = os.environ.get("CTRADER_ENV", "demo").lower()

SYMBOL_ID     = int(os.environ.get("SYMBOL_ID", "2436"))
VOLUME        = int(os.environ.get("VOLUME", "100"))
MODEL_PATH    = os.environ.get("MODEL_PATH", "MODELS/R_100/model.pkl")

SL  = float(os.environ.get("SL", "2"))
TP1 = float(os.environ.get("TP1", "2"))
TP2 = float(os.environ.get("TP2", "4"))
TP4 = float(os.environ.get("TP4", "8"))

ENABLE_TRADING = os.environ.get("ENABLE_TRADING", "true").lower() == "true"
DRY_RUN        = os.environ.get("DRY_RUN", "false").lower() == "true"
WARMUP_BARS    = int(os.environ.get("WARMUP_BARS", "500"))
PORT           = int(os.environ.get("PORT", "10000"))

PRICE_SCALE = 100000

# ---------- cTrader Open API imports ----------
from ctrader_open_api import Client, EndPoints, TcpProtocol
from ctrader_open_api.messages.OpenApiCommonMessages_pb2 import *
from ctrader_open_api.messages.OpenApiMessages_pb2 import *
from ctrader_open_api.messages.OpenApiModelMessages_pb2 import *
from twisted.internet import reactor
from google.protobuf.message import DecodeError

HOST = EndPoints.PROTOBUF_DEMO_HOST if ENV == "demo" else EndPoints.PROTOBUF_LIVE_HOST


# ============================================================
# Shared state
# ============================================================
class BotState:
    def __init__(self):
        self.lock = threading.Lock()
        self.balance = 0.0
        self.currency = "USD"
        self.symbol_meta = {}
        self.position = None
        self.closed_bars = []
        self.forming_bar = None
        self.last_bar_time = None
        self.trades = []
        self.stats = {"wins": 0, "losses": 0, "total_pnl": 0.0}
        self.last_signal = None
        self.last_prob = None
        self.last_regime = None
        self.model_loaded = False
        self.trading_enabled = ENABLE_TRADING
        self.last_event_time = None
        self.last_price = None
        self.history_ready = False
        self.connected = False

STATE = BotState()


# ============================================================
# Payload decoder
# ============================================================
PAYLOAD_MAP = {
    ProtoOASymbolByIdRes().payloadType:                  ProtoOASymbolByIdRes,
    ProtoOAGetAccountListByAccessTokenRes().payloadType: ProtoOAGetAccountListByAccessTokenRes,
    ProtoOAGetTrendbarsRes().payloadType:                ProtoOAGetTrendbarsRes,
    ProtoOAReconcileRes().payloadType:                   ProtoOAReconcileRes,
    ProtoOASubscribeLiveTrendbarRes().payloadType:       ProtoOASubscribeLiveTrendbarRes,
    ProtoOASubscribeSpotsRes().payloadType:              ProtoOASubscribeSpotsRes,
    ProtoOAAccountAuthRes().payloadType:                 ProtoOAAccountAuthRes,
    ProtoOAApplicationAuthRes().payloadType:             ProtoOAApplicationAuthRes,
    ProtoOASpotEvent().payloadType:                      ProtoOASpotEvent,
    ProtoOAExecutionEvent().payloadType:                 ProtoOAExecutionEvent,
    ProtoOAAccountDisconnectEvent().payloadType:         ProtoOAAccountDisconnectEvent,
    ProtoHeartbeatEvent().payloadType:                   ProtoHeartbeatEvent,
    ProtoOAErrorRes().payloadType:                       ProtoOAErrorRes,
    ProtoOATraderRes().payloadType:                      ProtoOATraderRes,
}

def decode_payload(res):
    ptype = getattr(res, "payloadType", None)
    payload = getattr(res, "payload", None)
    if ptype is None or payload is None:
        return res
    cls = PAYLOAD_MAP.get(ptype)
    if cls is None:
        print(Fore.YELLOW + f"⚠️ unknown payloadType={ptype}")
        return None
    inner = cls()
    try:
        inner.ParseFromString(payload)
        return inner
    except DecodeError as e:
        print(Fore.RED + f"⚠️ decode error payloadType={ptype}: {e}")
        return None


# ============================================================
# Model loading
# ============================================================
def load_model(path):
    with open(path, "rb") as f:
        b = pickle.load(f)
    print(Fore.GREEN + f"✅ Model loaded: {path}")
    print(f"   GOOD={b['GOOD']} TH={b['TH']} SL={b['SL']} TP1={b['TP1']} TP2={b['TP2']} TP4={b['TP4']}")
    return b

try:
    MODEL = load_model(MODEL_PATH)
    STATE.model_loaded = True
except Exception as e:
    print(Fore.RED + f"❌ Model load failed: {e}")
    MODEL = None


# ============================================================
# Feature engine
# ============================================================
def rsi(c, p):
    d = np.diff(c, prepend=c[0])
    up = np.where(d > 0, d, 0)
    dn = np.where(d < 0, -d, 0)
    a1 = pd.Series(up).ewm(span=p, adjust=False).mean().values
    a2 = pd.Series(dn).ewm(span=p, adjust=False).mean().values
    return 100 - (100 / (1 + a1 / (a2 + 1e-9)))


def compute_features(df):
    close = df["close"].values
    high  = df["high"].values
    low   = df["low"].values

    ema20 = pd.Series(close).ewm(span=20, adjust=False).mean().values
    ema50 = pd.Series(close).ewm(span=50, adjust=False).mean().values

    buy  = np.append(False, (ema20[:-1] <= ema50[:-1]) & (ema20[1:] > ema50[1:]))
    sell = np.append(False, (ema20[:-1] >= ema50[:-1]) & (ema20[1:] < ema50[1:]))

    ret = pd.Series(close).pct_change().fillna(0).values
    vol = pd.Series(ret).ewm(span=20, adjust=False).std().values / (
          pd.Series(ret).ewm(span=100, adjust=False).std().values + 1e-9)
    atr = pd.Series(high - low).ewm(span=20, adjust=False).mean().values
    z100 = (close - pd.Series(close).rolling(100).mean().values) / (
           pd.Series(close).rolling(100).std().values + 1e-9)
    ac  = pd.Series(ret).rolling(20).corr(pd.Series(ret).shift(1)).fillna(0).values
    rsi14 = rsi(close, 14)

    feat5 = np.nan_to_num(np.column_stack([vol, atr, z100, ac, rsi14]))
    X_all = MODEL["scaler_u"].transform(feat5)
    km = MODEL["kmeans"]
    k_all = km.predict(X_all)
    dists = np.linalg.norm(X_all[:, None, :] - km.cluster_centers_[None, :, :], axis=2)

    i = len(close) - 1
    return {
        "ema20": ema20[i], "ema50": ema50[i],
        "buy": bool(buy[i]), "sell": bool(sell[i]),
        "atr": atr[i], "vol": vol[i], "z100": z100[i], "ac": ac[i], "rsi14": rsi14[i],
        "k": int(k_all[i]), "dists": dists[i].tolist(),
        "base13": [ema20[i] - ema50[i], atr[i], vol[i], z100[i], rsi14[i]] + dists[i].tolist(),
        "close": close[i],
    }


def predict(feat):
    if feat["k"] not in MODEL["GOOD"]:
        return 0.0, False
    Xs = MODEL["scaler_rf"].transform(np.array([feat["base13"]]))
    return float(MODEL["rf"].predict_proba(Xs)[0, 1]), True


# ============================================================
# Twisted client + auth
# ============================================================
client = Client(HOST, EndPoints.PROTOBUF_PORT, TcpProtocol)

def _err(f):
    print(Fore.RED + f"ERROR: {f}")
    return None

def connected(_):
    with STATE.lock:
        STATE.connected = True
    print(Fore.CYAN + "🔌 Connected to cTrader")
    req = ProtoOAApplicationAuthReq()
    req.clientId = CLIENT_ID
    req.clientSecret = CLIENT_SECRET
    client.send(req).addCallbacks(on_app_auth, _err)

def on_app_auth(res):
    print(Fore.GREEN + "✅ App Auth OK")
    req = ProtoOAAccountAuthReq()
    req.ctidTraderAccountId = CTID
    req.accessToken = ACCESS_TOKEN
    client.send(req).addCallbacks(on_account_auth, _err)

def on_account_auth(res):
    print(Fore.GREEN + f"✅ Account Auth OK (ctid={CTID})")
    req = ProtoOASymbolByIdReq()
    req.ctidTraderAccountId = CTID
    req.symbolId.append(SYMBOL_ID)
    client.send(req).addCallbacks(on_symbol_meta, _err)

def on_symbol_meta(res):
    inner = decode_payload(res)
    if inner is None:
        print(Fore.RED + "⚠️ symbol meta: could not decode")
    else:
        try:
            s = inner.symbol[0]
            meta = {
                "symbolId": s.symbolId,
                "digits": s.digits,
                "pipPosition": s.pipPosition,
                "lotSize": getattr(s, "lotSize", None),
                "minVolume": s.minVolume,
                "stepVolume": s.stepVolume,
                "maxVolume": s.maxVolume,
                "tradingMode": s.tradingMode,
            }
            print(Fore.YELLOW + "\n📊 SYMBOL METADATA:")
            for k, v in meta.items():
                print(f"   {k}: {v}")
            with STATE.lock:
                STATE.symbol_meta = meta
        except Exception as e:
            print(Fore.RED + f"⚠️ symbol meta error: {e}")

    req2 = ProtoOAGetAccountListByAccessTokenReq()
    req2.accessToken = ACCESS_TOKEN
    client.send(req2).addCallbacks(on_accounts, _err)

def on_accounts(res):
    inner = decode_payload(res)
    if inner is None:
        print(Fore.RED + "⚠️ accounts: could not decode")
    else:
        try:
            for acc in inner.ctidTraderAccount:
                if acc.ctidTraderAccountId == CTID:
                    print(Fore.GREEN + f"💰 Account found: ctid={acc.ctidTraderAccountId}")
        except Exception as e:
            print(Fore.YELLOW + f"⚠️ accounts parse: {e}")

    trader_req = ProtoOATraderReq()
    trader_req.ctidTraderAccountId = CTID
    client.send(trader_req).addCallbacks(on_trader_res, _err)

def on_trader_res(res):
    inner = decode_payload(res)
    if inner is None:
        print(Fore.RED + "⚠️ trader: could not decode")
    else:
        try:
            trader = inner.trader
            digits = getattr(trader, "moneyDigits", 2)
            bal = trader.balance / (10 ** digits)
            cur = getattr(trader, "depositCurrency", "USD")
            print(Fore.GREEN + f"💰 Balance={bal:.2f} {cur} (moneyDigits={digits})")
            with STATE.lock:
                STATE.balance = bal
                STATE.currency = cur
        except Exception as e:
            print(Fore.RED + f"⚠️ trader parse: {e}")
    warmup()

def warmup():
    req = ProtoOAGetTrendbarsReq()
    req.ctidTraderAccountId = CTID
    req.symbolId = SYMBOL_ID
    req.period = ProtoOATrendbarPeriod.M1
    req.count = WARMUP_BARS
    now_ms = int(time.time() * 1000)
    req.fromTimestamp = now_ms - WARMUP_BARS * 60 * 1000
    req.toTimestamp = now_ms
    client.send(req).addCallbacks(on_trendbars_res, _err)

def _tb_to_bar(tb):
    return {
        "time": tb.utcTimestampInMinutes * 60,
        "open": (tb.low + tb.deltaOpen) / PRICE_SCALE,
        "high": (tb.low + tb.deltaHigh) / PRICE_SCALE,
        "low":  tb.low / PRICE_SCALE,
        "close": (tb.low + tb.deltaClose) / PRICE_SCALE,
    }

def on_trendbars_res(res):
    inner = decode_payload(res)
    if inner is None:
        print(Fore.RED + "⚠️ trendbars: could not decode")
        return
    try:
        bars = sorted([_tb_to_bar(tb) for tb in inner.trendbar], key=lambda b: b["time"])
    except Exception as e:
        print(Fore.RED + f"⚠️ trendbars parse: {e}")
        return
    with STATE.lock:
        STATE.closed_bars = bars
        STATE.history_ready = True
        if bars:
            STATE.last_bar_time = bars[-1]["time"]
    print(Fore.GREEN + f"✅ Warmup loaded {len(bars)} M1 bars, last close={bars[-1]['close']:.4f}")

    try:
        f = compute_features(pd.DataFrame(bars))
        print(Fore.CYAN + f"🔎 Self-test: k={f['k']} buy={f['buy']} sell={f['sell']} "
                          f"ema20-50={f['ema20']-f['ema50']:.4f} rsi14={f['rsi14']:.2f}")
    except Exception as e:
        print(Fore.RED + f"⚠️ self-test: {e}")

    req2 = ProtoOASubscribeSpotsReq()
    req2.ctidTraderAccountId = CTID
    req2.symbolId.append(SYMBOL_ID)
    client.send(req2).addCallbacks(lambda r: print(Fore.GREEN + "✅ Subscribed spots"), _err)

    req = ProtoOASubscribeLiveTrendbarReq()
    req.ctidTraderAccountId = CTID
    req.symbolId = SYMBOL_ID
    req.period = ProtoOATrendbarPeriod.M1
    client.send(req).addCallbacks(lambda r: print(Fore.GREEN + "✅ Subscribed live M1"), _err)

    req3 = ProtoOAReconcileReq()
    req3.ctidTraderAccountId = CTID
    client.send(req3).addCallbacks(on_reconcile, _err)

def on_reconcile(res):
    inner = decode_payload(res)
    if inner is None:
        print(Fore.RED + "⚠️ reconcile: could not decode")
        return
    try:
        for pos in inner.position:
            side = "BUY" if pos.tradeData.tradeSide == ProtoOATradeSide.BUY else "SELL"
            entry = pos.price / PRICE_SCALE
            with STATE.lock:
                STATE.position = {
                    "positionId": pos.positionId,
                    "side": side,
                    "entry": entry,
                    "volume": pos.volume,
                    "sl": pos.stopLoss / PRICE_SCALE if pos.stopLoss else None,
                    "stage": 0,
                    "open_time": time.time(),
                }
            print(Fore.GREEN + f"🔄 Reconciled open position {side} @ {entry:.4f}")
    except Exception as e:
        print(Fore.YELLOW + f"⚠️ reconcile: {e}")


# ============================================================
# Unified message handler
# ============================================================
def on_message_received(_client, message):
    try:
        inner = decode_payload(message)
        if inner is None:
            return
        ptype = inner.payloadType

        if ptype == ProtoOASpotEvent().payloadType:
            for tb in inner.trendbar:
                bar = _tb_to_bar(tb)
                on_trendbar_event(bar)
            if inner.HasField("bid") and inner.HasField("ask"):
                with STATE.lock:
                    STATE.last_price = (inner.bid / PRICE_SCALE,
                                        inner.ask / PRICE_SCALE)

        elif ptype == ProtoOAExecutionEvent().payloadType:
            on_execution_event(inner)

        elif ptype == ProtoOAAccountDisconnectEvent().payloadType:
            on_account_disconnect(inner)

        elif ptype == ProtoOAErrorRes().payloadType:
            print(Fore.RED + f"❌ API Error: {inner.errorCode} - {inner.description}")

        elif ptype == ProtoHeartbeatEvent().payloadType:
            pass

    except Exception as e:
        print(Fore.RED + f"⚠️ message handler error: {e}")


def on_trendbar_event(bar):
    with STATE.lock:
        prev = STATE.forming_bar
        STATE.forming_bar = bar
        STATE.last_event_time = datetime.now(timezone.utc).isoformat()
        if prev is None or bar["time"] == prev["time"]:
            return
        closed = prev
        STATE.closed_bars.append(closed)
        STATE.last_bar_time = closed["time"]
        if len(STATE.closed_bars) > WARMUP_BARS + 100:
            STATE.closed_bars = STATE.closed_bars[-(WARMUP_BARS + 100):]

    ts = datetime.fromtimestamp(closed['time'], tz=timezone.utc).isoformat()
    print(Fore.WHITE + f"\n🕯️ Closed {ts} "
                      f"O={closed['open']:.4f} H={closed['high']:.4f} L={closed['low']:.4f} C={closed['close']:.4f}")
    process_closed_bar()


def on_execution_event(res):
    try:
        pos = getattr(res, "position", None)
        if pos and getattr(pos, "positionId", 0):
            side = "BUY" if pos.tradeData.tradeSide == ProtoOATradeSide.BUY else "SELL"
            entry = pos.price / PRICE_SCALE
            with STATE.lock:
                if STATE.position is None:
                    STATE.position = {
                        "positionId": pos.positionId,
                        "side": side,
                        "entry": entry,
                        "volume": pos.volume,
                        "sl": None,
                        "stage": 0,
                        "open_time": time.time(),
                    }
                    print(Fore.GREEN + f"✅ POSITION OPENED {side} @ {entry:.4f}")
    except Exception as e:
        print(Fore.RED + f"⚠️ exec event parse: {e}")


def on_account_disconnect(res):
    print(Fore.RED + "⚠️ Account disconnected — re-auth in 5s")
    reactor.callLater(5, _reauth)


def _reauth():
    req = ProtoOAAccountAuthReq()
    req.ctidTraderAccountId = CTID
    req.accessToken = ACCESS_TOKEN
    client.send(req).addCallbacks(on_account_auth, _err)


def on_disconnect(_, reason):
    print(Fore.RED + f"❌ Disconnected: {reason} — reconnecting in 5s")
    with STATE.lock:
        STATE.connected = False
    reactor.callLater(5, lambda: client.startService())


# ============================================================
# Order management
# ============================================================
def place_market(side):
    if DRY_RUN or not STATE.trading_enabled:
        print(Fore.YELLOW + f"🧪 DRY_RUN/trading off — would place {side} market")
        return
    order = ProtoOANewOrderReq()
    order.ctidTraderAccountId = CTID
    order.symbolId = SYMBOL_ID
    order.orderType = ProtoOAOrderType.MARKET
    order.tradeSide = ProtoOATradeSide.BUY if side == "BUY" else ProtoOATradeSide.SELL
    order.volume = VOLUME
    order.relativeStopLoss = int(SL * PRICE_SCALE)
    order.comment = f"R100 ML {side} SL={SL}"
    print(Fore.CYAN + f"📤 Sending {side} MARKET (vol={VOLUME}, relSL={order.relativeStopLoss})")
    client.send(order).addCallbacks(
        lambda r: print(Fore.GREEN + f"📤 Order ack payloadType={r.payloadType}"), _err)


def amend_sl(position_id, new_sl):
    if DRY_RUN:
        print(Fore.YELLOW + f"🧪 DRY_RUN — amend SL pos={position_id} -> {new_sl:.4f}")
        return
    req = ProtoOAAmendPositionSLTPReq()
    req.ctidTraderAccountId = CTID
    req.positionId = position_id
    req.stopLoss = int(round(new_sl * PRICE_SCALE))
    client.send(req).addCallbacks(
        lambda r: print(Fore.GREEN + f"📤 Amend SL ack -> {new_sl:.4f}"), _err)


def close_position(position_id, volume):
    if DRY_RUN:
        print(Fore.YELLOW + f"🧪 DRY_RUN — close pos={position_id}")
        return
    req = ProtoOAClosePositionReq()
    req.ctidTraderAccountId = CTID
    req.positionId = position_id
    req.volume = volume
    client.send(req).addCallbacks(
        lambda r: print(Fore.GREEN + f"📤 Close ack pos={position_id}"), _err)


# ============================================================
# Closed-bar processing
# ============================================================
def process_closed_bar():
    with STATE.lock:
        bars = list(STATE.closed_bars)
        pos = dict(STATE.position) if STATE.position else None
        trading_on = STATE.trading_enabled

    if len(bars) < 250:
        print(Fore.YELLOW + f"⏳ warmup {len(bars)}/250 bars")
        return

    if pos is not None:
        last = bars[-1]
        entry, stage, side = pos["entry"], pos["stage"], pos["side"]

        if side == "BUY":
            hit_tp1 = last["high"] >= entry + TP1
            hit_tp2 = last["high"] >= entry + TP2
            hit_tp4 = last["high"] >= entry + TP4
            sl_level = entry - SL if stage == 0 else (entry if stage == 1 else entry + TP1)
            hit_sl = last["low"] <= sl_level
        else:
            hit_tp1 = last["low"] <= entry - TP1
            hit_tp2 = last["low"] <= entry - TP2
            hit_tp4 = last["low"] <= entry - TP4
            sl_level = entry + SL if stage == 0 else (entry if stage == 1 else entry - TP1)
            hit_sl = last["high"] >= sl_level

        if hit_sl:
            pnl = {0: -SL, 1: 0.0, 2: TP1}[stage]
            _record_trade(pos, f"SL_STAGE{stage}", pnl)
            with STATE.lock:
                STATE.position = None
            return

        if stage == 0 and hit_tp1:
            amend_sl(pos["positionId"], entry)
            with STATE.lock:
                STATE.position["stage"] = 1
                STATE.position["sl"] = entry
            print(Fore.GREEN + f"🪜 Stage 0→1 SL->BE {entry:.4f}")
        elif stage == 1 and hit_tp2:
            new_sl = entry + TP1 if side == "BUY" else entry - TP1
            amend_sl(pos["positionId"], new_sl)
            with STATE.lock:
                STATE.position["stage"] = 2
                STATE.position["sl"] = new_sl
            print(Fore.GREEN + f"🪜 Stage 1→2 SL->{new_sl:.4f}")
        elif stage == 2 and hit_tp4:
            close_position(pos["positionId"], pos["volume"])
            _record_trade(pos, "WIN_TP4", TP4)
            with STATE.lock:
                STATE.position = None
            print(Fore.GREEN + f"🏆 TP4 hit — closed +{TP4}")
            return
        return

    if not trading_on:
        return

    try:
        feat = compute_features(pd.DataFrame(bars))
    except Exception as e:
        print(Fore.RED + f"⚠️ feature error: {e}")
        return

    prob, allowed = predict(feat)
    with STATE.lock:
        STATE.last_prob = prob
        STATE.last_regime = feat["k"]
        STATE.last_signal = "BUY" if feat["buy"] else "SELL" if feat["sell"] else None

    print(Fore.CYAN + f"📊 k={feat['k']} allowed={allowed} prob={prob:.3f} "
                      f"buy={feat['buy']} sell={feat['sell']}")
    if not allowed or not (feat["buy"] or feat["sell"]) or prob <= MODEL["TH"]:
        return
    place_market("BUY" if feat["buy"] else "SELL")


def _record_trade(pos, result, pnl):
    rec = {
        "time": datetime.now(timezone.utc).strftime("%H:%M:%S"),
        "side": pos["side"],
        "entry": pos["entry"],
        "result": result,
        "pnl": pnl,
        "stage": pos["stage"],
    }
    with STATE.lock:
        STATE.trades.insert(0, rec)
        STATE.trades = STATE.trades[:50]
        if pnl > 0:
            STATE.stats["wins"] += 1
        else:
            STATE.stats["losses"] += 1
        STATE.stats["total_pnl"] += pnl
    color = Fore.GREEN if pnl > 0 else Fore.RED
    print(color + f"\n📌 TRADE CLOSED: {rec}")


# ============================================================
# Twisted thread bootstrap
# ============================================================
def start_twisted():
    client.setConnectedCallback(connected)
    client.setDisconnectedCallback(on_disconnect)
    client.setMessageReceivedCallback(on_message_received)
    client.startService()
    reactor.run(installSignalHandlers=False)


# ============================================================
# FastAPI dashboard
# ============================================================
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
import uvicorn

app = FastAPI(title="cTrader ML Bot")

# ---------- Force no-cache on every response ----------
@app.middleware("http")
async def no_cache(request, call_next):
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response

@app.get("/health")
async def health():
    return {"status": "ok"}

@app.get("/status")
async def status():
    with STATE.lock:
        return {
            "connected": STATE.connected,
            "history_ready": STATE.history_ready,
            "model_loaded": STATE.model_loaded,
            "trading_enabled": STATE.trading_enabled,
            "dry_run": DRY_RUN,
            "balance": f"{STATE.currency} {STATE.balance:.2f}",
            "symbol_id": SYMBOL_ID,
            "symbol_meta": dict(STATE.symbol_meta),
            "last_bar_time": datetime.fromtimestamp(STATE.last_bar_time, tz=timezone.utc).isoformat() if STATE.last_bar_time else None,
            "last_price": STATE.last_price,
            "last_signal": STATE.last_signal,
            "last_prob": STATE.last_prob,
            "last_regime": STATE.last_regime,
            "position": dict(STATE.position) if STATE.position else None,
            "stats": dict(STATE.stats),
            "recent_trades": list(STATE.trades[:10]),
        }

@app.post("/toggle_trading")
async def toggle_trading():
    with STATE.lock:
        STATE.trading_enabled = not STATE.trading_enabled
        on = STATE.trading_enabled
    print(Fore.YELLOW + f"🔄 Trading {'ENABLED' if on else 'DISABLED'}")
    return {"trading_enabled": on}

@app.post("/stop")
async def stop_bot():
    reactor.callFromThread(reactor.stop)
    return {"message": "stopping"}

@app.get("/", response_class=HTMLResponse)
async def home():
    with STATE.lock:
        pos = dict(STATE.position) if STATE.position else None
        bal = STATE.balance
        cur = STATE.currency
        stats = dict(STATE.stats)
        trades = list(STATE.trades[:15])
        last_bar = STATE.last_bar_time
        last_sig = STATE.last_signal
        last_prob = STATE.last_prob
        last_regime = STATE.last_regime
        trading_on = STATE.trading_enabled
        connected = STATE.connected
        history_ready = STATE.history_ready
        model_loaded = STATE.model_loaded

    total = stats["wins"] + stats["losses"]
    win_rate = f"{(stats['wins']/total*100):.1f}%" if total else "0%"
    status_badge = "success" if connected else "danger"
    status_text = "CONNECTED" if connected else "DISCONNECTED"
    trading_text = "ENABLED" if trading_on else "DISABLED"
    trading_badge = "success" if trading_on else "secondary"

    if pos:
        pos_html = f"""
        <div class="card bg-secondary bg-opacity-25 border-warning mb-3">
          <div class="card-body">
            <h5 class="card-title text-warning">📈 Open Position</h5>
            <p><b>Side:</b> {pos['side']} &nbsp; <b>Entry:</b> {pos['entry']:.4f}
               &nbsp; <b>Volume:</b> {pos['volume']} &nbsp; <b>Stage:</b> {pos['stage']}
               &nbsp; <b>SL:</b> {pos.get('sl')}</p>
          </div>
        </div>"""
    else:
        pos_html = '<div class="card bg-secondary bg-opacity-25 mb-3"><div class="card-body"><h5 class="card-title text-muted">No open position</h5></div></div>'

    trade_rows = ""
    for t in trades:
        cls = "success" if t["pnl"] > 0 else "danger"
        trade_rows += (
            f"<tr><td>{'✅' if t['pnl']>0 else '❌'}</td><td>{t['side']}</td>"
            f"<td>{t['entry']:.4f}</td><td>{t['result']}</td>"
            f"<td class='text-{cls}'>${t['pnl']:.2f}</td><td>{t['time']}</td></tr>"
        )
    if not trade_rows:
        trade_rows = '<tr><td colspan="6" class="text-center text-muted">No trades yet</td></tr>'

    last_bar_str = datetime.fromtimestamp(last_bar, tz=timezone.utc).strftime('%H:%M:%S') if last_bar else "N/A"

    html = f"""<!DOCTYPE html>
<html><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>cTrader ML Bot</title>
<link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
</head><body class="bg-dark text-light">
<div class="container py-4">
  <h1 class="text-center text-success mb-3">🔴 cTrader R_100 ML Bot</h1>
  <div class="text-center mb-3">
    <span class="badge bg-{status_badge} p-2">{status_text}</span>
    <span class="badge bg-{trading_badge} p-2">{trading_text}</span>
    <span class="badge bg-info p-2">DRY_RUN={DRY_RUN}</span>
    <span class="text-muted mx-2">|</span>
    <span class="text-muted">Model: {'✅' if model_loaded else '❌'}</span>
    <span class="text-muted mx-2">|</span>
    <span class="text-muted">History: {'✅' if history_ready else '⏳'}</span>
  </div>
  <div class="row g-3 mb-4">
    <div class="col-md-3"><div class="card bg-secondary bg-opacity-25 border-success"><div class="card-body">
      <h6 class="text-muted">💰 Balance</h6><h3 class="text-success">{cur} {bal:.2f}</h3>
    </div></div></div>
    <div class="col-md-3"><div class="card bg-secondary bg-opacity-25 border-primary"><div class="card-body">
      <h6 class="text-muted">📊 Trades</h6><h3 class="text-primary">{total}</h3>
      <p class="small text-muted">W:{stats['wins']} L:{stats['losses']}</p>
    </div></div></div>
    <div class="col-md-3"><div class="card bg-secondary bg-opacity-25 border-warning"><div class="card-body">
      <h6 class="text-muted">📈 Win Rate</h6><h3 class="text-warning">{win_rate}</h3>
      <p class="small text-muted">P&L: ${stats['total_pnl']:.2f}</p>
    </div></div></div>
    <div class="col-md-3"><div class="card bg-secondary bg-opacity-25 border-info"><div class="card-body">
      <h6 class="text-muted">📡 Last Signal</h6>
      <h3 class="text-info">{last_sig or '—'}</h3>
      <p class="small text-muted" id="prob-k">prob={f'{last_prob:.2f}' if last_prob is not None else '—'} k={last_regime}</p>
    </div></div></div>
  </div>
  {pos_html}
  <p class="text-muted small">Last bar: <span id="last-bar">{last_bar_str}</span></p>
  <h2 class="text-success h4 mt-4 mb-3">📋 Recent Trades</h2>
  <table class="table table-dark table-striped">
    <thead><tr><th></th><th>Side</th><th>Entry</th><th>Result</th><th>P&L</th><th>Time</th></tr></thead>
    <tbody>{trade_rows}</tbody>
  </table>
  <p class="text-center text-muted small mt-4">Server time: <span id="t"></span></p>
</div>
<script>
  function upd(){{ document.getElementById('t').textContent = new Date().toLocaleString(); }}
  setInterval(upd, 1000); upd();

  // Live-update prob/k and last-bar from /status every 10s without full reload
  async function refreshStatus() {{
    try {{
      const r = await fetch('/status', {{cache: 'no-store'}});
      if (!r.ok) return;
      const s = await r.json();
      const pk = document.getElementById('prob-k');
      if (pk) {{
        const p = (s.last_prob !== null && s.last_prob !== undefined)
          ? Number(s.last_prob).toFixed(2) : '—';
        const k = (s.last_regime !== null && s.last_regime !== undefined)
          ? s.last_regime : 'None';
        pk.textContent = `prob=${{p}} k=${{k}}`;
      }}
      const lb = document.getElementById('last-bar');
      if (lb && s.last_bar_time) {{
        const d = new Date(s.last_bar_time);
        lb.textContent = d.toISOString().substring(11, 19);
      }}
    }} catch (e) {{ /* ignore */ }}
  }}
  setInterval(refreshStatus, 10000);

  // Full reload every 60s to refresh trades/position/balance
  setTimeout(()=>location.reload(), 60000);
</script>
</body></html>"""
    return HTMLResponse(content=html)


# ============================================================
if __name__ == "__main__":
    print(Fore.GREEN + f"\n🚀 Starting cTrader ML Bot on port {PORT}")
    print(Fore.YELLOW + f"   ENV={ENV}  ENABLE_TRADING={ENABLE_TRADING}  DRY_RUN={DRY_RUN}")
    threading.Thread(target=start_twisted, daemon=True, name="TwistedLoop").start()
    uvicorn.run(app, host="0.0.0.0", port=PORT)