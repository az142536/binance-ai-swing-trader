"""
全市場空倉智能波段輪動交易引擎 (Smart Wave Rotation Trader - Hardened Version)
核心哲學：【持倉時專注吃滿波段，空倉時自動切換至全市場最強龍頭幣，逆風時嚴守本金】
"""

import os
import time
import json
from datetime import datetime, timezone
from typing import Dict, Any, Optional, List, Tuple

from config import Config, DATA_DIR, MODEL_DIR
from binance_client import BinanceClient
from features import extract_features, create_swing_wave_labels
from ai_model import AISwingModel
from strategy import AISwingStrategy, SwingPosition
from scanner import DEFAULT_WATCHLIST, SymbolScanner
from risk_controls import DailyRiskGuard
from dashboard_control import load_control_state
from candle_utils import select_closed_candles

DAILY_LOSS_LIMIT = 0.04
MAX_CONSECUTIVE_LOSSES = 3
STOP_LOSS_COOLDOWN_SEC = 7200


def _calculate_net_pnl(
    entry_price: float,
    exit_price: float,
    quantity: float,
    fee_rate: float,
) -> Tuple[float, float]:
    entry_notional = entry_price * quantity
    entry_fee = entry_notional * fee_rate
    exit_fee = exit_price * quantity * fee_rate
    net_pnl = (exit_price - entry_price) * quantity - entry_fee - exit_fee
    return net_pnl, (net_pnl / entry_notional) * 100.0


class SmartRotationTrader:
    def __init__(
        self,
        watchlist: Optional[List[str]] = None,
        interval: str = Config.DEFAULT_INTERVAL,
        mode: str = Config.SWING_MODE,
        capital: Optional[float] = None,
    ):
        self.watchlist = watchlist or DEFAULT_WATCHLIST
        self.interval = interval
        self.mode = mode

        self.client = BinanceClient()
        self.strategy = AISwingStrategy(mode=mode)

        self.default_capital = capital if capital is not None else Config.INITIAL_CAPITAL
        self.balance_usdt: float = self.default_capital
        self.has_position: bool = False
        self.active_symbol: Optional[str] = None
        self.position: Optional[SwingPosition] = None
        self.trade_logs: List[Dict[str, Any]] = []
        self.cooldown_until: Dict[str, float] = {}
        self.daily_risk = DailyRiskGuard(
            daily_loss_limit=DAILY_LOSS_LIMIT,
            max_consecutive_losses=MAX_CONSECUTIVE_LOSSES,
        )

        self.models: Dict[str, AISwingModel] = {}
        self.last_trained_time: Dict[str, float] = {}

        self.state_file = DATA_DIR / "rotation_state.json"
        self._load_state()

    def _load_state(self):
        """從硬碟載入輪動交易狀態"""
        if self.state_file.exists():
            try:
                with open(self.state_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self.balance_usdt = float(data.get("balance_usdt", self.default_capital))
                self.has_position = bool(data.get("has_position", False))
                self.active_symbol = data.get("active_symbol")
                pos_data = data.get("position")
                if pos_data and self.has_position:
                    self.position = SwingPosition(
                        entry_price=pos_data["entry_price"],
                        quantity=pos_data["quantity"],
                        entry_time=pos_data["entry_time"],
                        initial_stop=pos_data["stop_loss"],
                        take_profit=pos_data["take_profit"],
                    )
                    self.position.highest_price = pos_data.get("highest_price", pos_data["entry_price"])
                    self.position.is_trailing_active = pos_data.get("is_trailing_active", False)
                    self.position.is_breakeven_active = pos_data.get("is_breakeven_active", False)
                    self.position.is_partial_tp_taken = pos_data.get("is_partial_tp_taken", False)
                self.trade_logs = data.get("trade_logs", [])
                self.daily_risk = DailyRiskGuard(
                    daily_loss_limit=DAILY_LOSS_LIMIT,
                    max_consecutive_losses=MAX_CONSECUTIVE_LOSSES,
                    state=data.get("daily_risk"),
                )
                raw_cds = data.get("cooldowns", {})
                now_ts = time.time()
                self.cooldown_until = {
                    sym: float(ts) for sym, ts in raw_cds.items() if float(ts) > now_ts
                }
            except Exception as e:
                print(f"[提示] 載入輪動模擬狀態異常，將以全新狀態啟動: {e}")

    def _save_state(self):
        """使用原子化寫入 (Temp + Replace) 持久化狀態，防止中斷時帳本損毀"""
        now_ts = time.time()
        data = {
            "balance_usdt": round(self.balance_usdt, 2),
            "has_position": self.has_position,
            "active_symbol": self.active_symbol,
            "position": None
            if self.position is None
            else {
                "entry_price": self.position.entry_price,
                "quantity": self.position.quantity,
                "entry_time": self.position.entry_time,
                "stop_loss": self.position.stop_loss,
                "take_profit": self.position.take_profit,
                "highest_price": self.position.highest_price,
                "is_trailing_active": self.position.is_trailing_active,
                "is_breakeven_active": getattr(self.position, "is_breakeven_active", False),
                "is_partial_tp_taken": getattr(self.position, "is_partial_tp_taken", False),
            },
            "cooldowns": {
                sym: round(ts, 1) for sym, ts in self.cooldown_until.items() if ts > now_ts
            },
            "trade_logs": self.trade_logs[-1000:],
            "daily_risk": self.daily_risk.to_dict(),
            "last_updated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        tmp_file = self.state_file.with_suffix(".tmp")
        with open(tmp_file, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_file, self.state_file)

    def _get_or_train_model(self, symbol: str) -> AISwingModel:
        """獲取或自動訓練指定幣種的專屬 AI 模型 (滿 24 小時自動滾動重訓進化)"""
        now = time.time()
        model_path = MODEL_DIR / f"model_{symbol}_{self.interval}.json"

        needs_retrain = False
        if symbol not in self.models:
            if not model_path.exists() or (now - model_path.stat().st_mtime) > 86400:
                needs_retrain = True
        elif (now - self.last_trained_time.get(symbol, 0)) > 86400:
            needs_retrain = True

        if needs_retrain:
            print(
                f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] 🧠 [AI 自動進化] 正在為 【{symbol}】 抓取最新行情並重訓模型..."
            )
            scanner = SymbolScanner(interval=self.interval)
            bars = scanner.get_symbol_klines(symbol, bars_count=2400)
            closed_bars = select_closed_candles(bars, self.interval)
            feat_bars = closed_bars if len(closed_bars) >= 500 else bars
            X, ind = extract_features(feat_bars)
            y = create_swing_wave_labels(feat_bars, ind)
            model = AISwingModel()
            metrics = model.train(X, y)
            model.save(model_path)
            self.models[symbol] = model
            self.last_trained_time[symbol] = now
            print(
                f"   └─ 【{symbol}】訓練完成 | 驗證精準度: {metrics.get('val_precision', 0)}% | F1: {metrics.get('val_f1', 0)}"
            )
            return model

        if symbol in self.models:
            return self.models[symbol]

        model = AISwingModel()
        model.load(model_path)
        self.models[symbol] = model
        self.last_trained_time[symbol] = model_path.stat().st_mtime
        return model

    def _get_symbol_bars(self, symbol: str, total_bars: int = 250) -> List[Dict[str, float]]:
        """獲取指定幣種最新 K 線 (優先從幣安下載，異常則從本機快取備援)"""
        try:
            bars = self.client.download_historical_klines(symbol, interval=self.interval, total_bars=total_bars)
            if bars and len(bars) >= 100:
                return bars
        except Exception:
            pass

        data_file = DATA_DIR / f"{symbol}_{self.interval}.json"
        if data_file.exists():
            from sample_data import load_klines_from_json
            return load_klines_from_json(data_file)[-total_bars:]

        scanner = SymbolScanner(interval=self.interval)
        return scanner.get_symbol_klines(symbol, bars_count=total_bars)

    def check_btc_regime(self) -> Dict[str, Any]:
        """
        比特幣雙層大盤天氣過濾器 (BTC Dual-Layer Market Regime Filter)：
        1. 宏觀疲軟：BTC 跌破 50 EMA 且動能轉弱。
        2. 短線急跌破位：BTC 跌破 21 EMA、MACD 負柱擴大且 RSI < 45，防止山寨幣逆風接刀。
        """
        if not Config.BTC_FILTER_ENABLED:
            return {"is_bullish": True, "reason": "BTC 濾網已關閉"}

        try:
            bars = self._get_symbol_bars("BTCUSDT", total_bars=250)
            if not bars:
                return {"is_bullish": True, "reason": "BTC 行情不足，略過大盤過濾"}

            live_close = bars[-1]["close"]
            closed_bars = select_closed_candles(bars, self.interval)
            if len(closed_bars) < 60:
                return {"is_bullish": True, "reason": "BTC 歷史 K 線不足，略過大盤過濾"}

            _, indicators_cache = extract_features(closed_bars)
            last_idx = len(closed_bars) - 1
            ema50 = indicators_cache["ema50"][last_idx]
            ema21 = indicators_cache["ema21"][last_idx]
            rsi = indicators_cache["rsi"][last_idx]
            macd_hist = indicators_cache["macd_hist"][last_idx]
            prev_macd_hist = indicators_cache["macd_hist"][last_idx - 1] if last_idx > 0 else 0.0

            macro_bearish = (live_close < ema50) and (macd_hist < 0 or live_close < ema21)
            short_breakdown = (
                (live_close < ema21)
                and (macd_hist < 0)
                and (macd_hist < prev_macd_hist)
                and (rsi < 45.0)
            )

            if macro_bearish or short_breakdown:
                tag = "宏觀轉弱" if macro_bearish else "短線急跌破位"
                return {
                    "is_bullish": False,
                    "close": live_close,
                    "ema50": ema50,
                    "reason": f"BTC {tag} (${live_close:,.1f}, EMA21: ${ema21:,.1f}, EMA50: ${ema50:,.1f}, RSI: {rsi:.1f})",
                }
            return {
                "is_bullish": True,
                "close": live_close,
                "ema50": ema50,
                "reason": f"BTC 大盤結構健康 (${live_close:,.1f})",
            }
        except Exception as e:
            return {"is_bullish": True, "reason": f"BTC 檢測異常略過: {e}"}

    def run_cycle(self) -> Dict[str, Any]:
        """執行單一輪次的輪動決策引擎"""
        now_utc = datetime.now(timezone.utc)
        now_str = now_utc.strftime("%Y-%m-%d %H:%M:%S")

        if self.has_position and self.active_symbol and self.position is not None:
            symbol = self.active_symbol
            bars = self._get_symbol_bars(symbol, total_bars=250)
            live_bar = bars[-1]
            close = live_bar["close"]

            closed_bars = select_closed_candles(bars, self.interval)
            feat_bars = closed_bars if len(closed_bars) >= 60 else bars
            X, indicators_cache = extract_features(feat_bars)
            last_idx = len(feat_bars) - 1
            atr = indicators_cache["atr"][last_idx]

            model = self._get_or_train_model(symbol)
            ai_prob = float(model.predict_bullish_prob(X[last_idx : last_idx + 1])[0])

            exit_check = self.strategy.evaluate_exit(self.position, live_bar, atr, ai_prob, is_live=True)
            floating_pnl_pct = (close - self.position.entry_price) / self.position.entry_price * 100.0
            total_equity = self.balance_usdt + (close * self.position.quantity)
            self.daily_risk.start_day(now_utc.date(), total_equity)

            if exit_check["should_sell"]:
                is_partial = exit_check.get("is_partial", False)
                exit_price = exit_check["exit_price"]

                if is_partial:
                    sell_ratio = exit_check.get("sell_ratio", 0.5)
                    sell_qty = self.position.quantity * sell_ratio
                    proceeds = exit_price * sell_qty
                    fees = proceeds * Config.FEE_RATE
                    net_proceeds = proceeds - fees
                    realized_pnl, realized_pnl_pct = _calculate_net_pnl(
                        self.position.entry_price,
                        exit_price,
                        sell_qty,
                        Config.FEE_RATE,
                    )
                    breaker_triggered = self.daily_risk.record_exit(realized_pnl, is_partial=True)

                    self.balance_usdt += net_proceeds
                    self.position.quantity -= sell_qty
                    self.position.is_partial_tp_taken = True
                    self.position.is_breakeven_active = True
                    breakeven_stop = self.position.entry_price * 1.0025
                    if breakeven_stop > self.position.stop_loss:
                        self.position.stop_loss = breakeven_stop

                    self.trade_logs.append({
                        "symbol": symbol,
                        "action": "SELL (PARTIAL 50%)",
                        "time": now_str,
                        "price": exit_price,
                        "quantity": sell_qty,
                        "pnl_usd": round(realized_pnl, 2),
                        "pnl_pct": round(realized_pnl_pct, 2),
                        "reason": exit_check["reason"],
                        "balance": round(self.balance_usdt, 2),
                    })
                    self._save_state()
                    if breaker_triggered:
                        self._send_risk_alert(breaker_triggered)

                    total_equity = self.balance_usdt + (close * self.position.quantity)
                    return {
                        "timestamp": now_str,
                        "phase": "PARTIAL_TP",
                        "symbol": symbol,
                        "close_price": close,
                        "detail": f"💰 第一階段階梯止盈！賣出 50% 鎖定 +{realized_pnl_pct:.2f}% 現金利潤 (+${realized_pnl:,.2f} USDT)！剩餘部位保本續抱！",
                        "total_equity": total_equity,
                        "has_position": True,
                    }
                else:
                    proceeds = exit_price * self.position.quantity
                    fees = proceeds * Config.FEE_RATE
                    net_proceeds = proceeds - fees
                    realized_pnl, realized_pnl_pct = _calculate_net_pnl(
                        self.position.entry_price,
                        exit_price,
                        self.position.quantity,
                        Config.FEE_RATE,
                    )
                    breaker_triggered = self.daily_risk.record_exit(realized_pnl)

                    self.balance_usdt += net_proceeds
                    self.has_position = False
                    exited_sym = symbol
                    self.active_symbol = None

                    if "止損" in exit_check["reason"] and realized_pnl < 0:
                        self.cooldown_until[exited_sym] = time.time() + STOP_LOSS_COOLDOWN_SEC

                    self.trade_logs.append({
                        "symbol": symbol,
                        "action": "SELL",
                        "time": now_str,
                        "price": exit_price,
                        "quantity": self.position.quantity,
                        "pnl_usd": round(realized_pnl, 2),
                        "pnl_pct": round(realized_pnl_pct, 2),
                        "reason": exit_check["reason"],
                        "balance": round(self.balance_usdt, 2),
                    })
                    self.position = None
                    self._save_state()
                    if breaker_triggered:
                        self._send_risk_alert(breaker_triggered)

                    return {
                        "timestamp": now_str,
                        "phase": "EXIT",
                        "symbol": symbol,
                        "close_price": close,
                        "detail": f"🏆 波段平倉！{exit_check['reason']} | 賣出價: ${exit_price:,.4f} | 盈虧: {realized_pnl_pct:+.2f}% (${realized_pnl:+,.2f} USDT)",
                        "total_equity": self.balance_usdt,
                        "has_position": False,
                    }
            else:
                self._save_state()
                if self.position.is_trailing_active:
                    trail_desc = f"移動止盈線: ${self.position.stop_loss:,.4f}"
                elif getattr(self.position, "is_breakeven_active", False):
                    trail_desc = f"保本防護線: ${self.position.stop_loss:,.4f}"
                else:
                    trail_desc = f"保護止損線: ${self.position.stop_loss:,.4f}"

                partial_tag = " [已落袋50%現金]" if getattr(self.position, "is_partial_tp_taken", False) else ""
                return {
                    "timestamp": now_str,
                    "phase": "HOLD",
                    "symbol": symbol,
                    "close_price": close,
                    "ai_bullish_prob": ai_prob,
                    "detail": f"持倉抱牢中{partial_tag} (進場: ${self.position.entry_price:,.4f}, 浮盈: {floating_pnl_pct:+.2f}%, {trail_desc})",
                    "total_equity": total_equity,
                    "has_position": True,
                }

        now_ts = time.time()
        self.daily_risk.start_day(now_utc.date(), self.balance_usdt)
        if self.daily_risk.pause_reason:
            self._save_state()
            return {
                "timestamp": now_str,
                "phase": "WAIT",
                "symbol": "ALL",
                "close_price": 0.0,
                "ai_bullish_prob": 0.0,
                "detail": f"🛑 每日風控熔斷：{self.daily_risk.pause_reason}；暫停今日新進場，既有持倉出場管理照常。",
                "total_equity": self.balance_usdt,
                "has_position": False,
            }

        if load_control_state()["pause_new_entries"]:
            self._save_state()
            return {
                "timestamp": now_str,
                "phase": "WAIT",
                "symbol": "ALL",
                "close_price": 0.0,
                "ai_bullish_prob": 0.0,
                "detail": "網頁控制台已暫停新進場；目前空倉，等待恢復。",
                "total_equity": self.balance_usdt,
                "has_position": False,
            }

        min_notional = getattr(Config, "MIN_ORDER_NOTIONAL", 10.0)
        if self.balance_usdt < min_notional * 1.15:
            self._save_state()
            return {
                "timestamp": now_str,
                "phase": "WAIT",
                "symbol": "ALL",
                "close_price": 0.0,
                "ai_bullish_prob": 0.0,
                "detail": f"⚠️ 可用餘額 (${self.balance_usdt:.2f} USDT) 低於安全開倉門檻，暫停開新倉。",
                "total_equity": self.balance_usdt,
                "has_position": False,
            }

        candidates = []
        highest_prob = 0.0
        highest_prob_symbol = ""
        highest_block_reason = ""

        btc_regime = self.check_btc_regime()
        if not btc_regime["is_bullish"]:
            active_cds = [
                f"{s}({int((t - now_ts) / 60)}分)"
                for s, t in self.cooldown_until.items()
                if t > now_ts
            ]
            cd_note = f" [防雙巴冷卻: {', '.join(active_cds)}]" if active_cds else ""
            detail = f"🛡️ 【大盤天氣過濾】{btc_regime['reason']}！全網 100% USDT 空倉防守避開假突破！{cd_note}"
            self._save_state()
            return {
                "timestamp": now_str,
                "phase": "WAIT",
                "symbol": "BTCUSDT",
                "close_price": btc_regime.get("close", 0.0),
                "ai_bullish_prob": 0.0,
                "detail": detail,
                "total_equity": self.balance_usdt,
                "has_position": False,
            }

        for sym in self.watchlist:
            if sym in self.cooldown_until and now_ts < self.cooldown_until[sym]:
                rem_min = int((self.cooldown_until[sym] - now_ts) / 60)
                if not highest_block_reason:
                    highest_block_reason = f"{sym} 剛止損，防雙巴冷卻中 (剩餘 {rem_min} 分鐘)"
                continue

            try:
                bars = self._get_symbol_bars(sym, total_bars=250)
                if not bars:
                    continue
                live_bar = bars[-1]
                current_price = live_bar["close"]
                signal_bars = select_closed_candles(bars, self.interval)
                if len(signal_bars) < 220:
                    continue

                X, indicators_cache = extract_features(signal_bars)
                last_idx = len(signal_bars) - 1
                atr = indicators_cache["atr"][last_idx]
                last_closed_price = signal_bars[last_idx]["close"]

                model = self._get_or_train_model(sym)
                ai_prob = float(model.predict_bullish_prob(X[last_idx : last_idx + 1])[0])

                is_new_top = ai_prob > highest_prob
                if is_new_top:
                    highest_prob = ai_prob
                    highest_prob_symbol = sym

                if atr > 0 and (current_price - last_closed_price) > 1.2 * atr:
                    if is_new_top:
                        highest_block_reason = "盤中單根急拉過猛 (>1.2x ATR)，略過防追高"
                    continue

                curr_ind = {
                    "high": max(live_bar["high"], signal_bars[last_idx]["high"]),
                    "ema21": indicators_cache["ema21"][last_idx],
                    "ema50": indicators_cache["ema50"][last_idx],
                    "ema200": indicators_cache["ema200"][last_idx],
                    "adx": indicators_cache["adx"][last_idx],
                    "plus_di": indicators_cache["plus_di"][last_idx],
                    "minus_di": indicators_cache["minus_di"][last_idx],
                    "rsi": indicators_cache["rsi"][last_idx],
                    "atr": atr,
                    "macd_hist": indicators_cache["macd_hist"][last_idx],
                    "prev_macd_hist": indicators_cache["macd_hist"][last_idx - 1] if last_idx > 0 else 0.0,
                }

                entry_check = self.strategy.evaluate_entry(ai_prob, current_price, curr_ind)
                if entry_check["should_buy"]:
                    adx_val = indicators_cache["adx"][last_idx]
                    macd_val = indicators_cache["macd_hist"][last_idx]
                    momentum_score = (ai_prob * 60.0) + (min(adx_val, 50.0) * 0.5) + (15.0 if macd_val > 0 else 0.0)
                    candidates.append({
                        "symbol": sym,
                        "ai_prob": ai_prob,
                        "score": momentum_score,
                        "close": current_price,
                        "atr": atr,
                        "reason": entry_check["reason"],
                    })
                elif is_new_top:
                    highest_block_reason = entry_check.get("reason", "風控保護過濾中")
            except Exception:
                pass

        if candidates:
            if load_control_state()["pause_new_entries"]:
                self._save_state()
                return {
                    "timestamp": now_str,
                    "phase": "WAIT",
                    "symbol": "ALL",
                    "close_price": 0.0,
                    "ai_bullish_prob": 0.0,
                    "detail": "網頁控制台已暫停新進場；本輪略過進場。",
                    "total_equity": self.balance_usdt,
                    "has_position": False,
                }

            candidates.sort(key=lambda x: x["score"], reverse=True)
            winner = candidates[0]
            win_sym = winner["symbol"]
            win_price = winner["close"] * (1.0 + Config.SLIPPAGE_RATE)
            win_atr = winner["atr"]

            risk_mult = self.daily_risk.get_risk_multiplier()
            risk_amount = self.balance_usdt * Config.RISK_PER_TRADE * risk_mult
            stop_dist = win_atr * Config.STOP_LOSS_ATR_MULT
            calculated_qty = risk_amount / max(stop_dist, 1e-6)
            max_qty = (self.balance_usdt * Config.MAX_POSITION_RATIO) / win_price
            min_qty = min_notional / win_price if self.balance_usdt >= min_notional * 1.15 else 0.0
            qty = min(max(min(calculated_qty, max_qty), min_qty), max_qty)

            cost = win_price * qty
            fee = cost * Config.FEE_RATE
            self.balance_usdt -= cost + fee

            initial_stop = win_price - stop_dist
            target_tp = win_price + (win_atr * Config.TAKE_PROFIT_ATR_MULT)

            self.position = SwingPosition(
                entry_price=win_price,
                quantity=qty,
                entry_time=now_str,
                initial_stop=initial_stop,
                take_profit=target_tp,
            )
            self.has_position = True
            self.active_symbol = win_sym

            risk_tag = f" [逆風縮倉 {int(risk_mult * 100)}%]" if risk_mult < 1.0 else ""
            self.trade_logs.append({
                "symbol": win_sym,
                "action": "BUY",
                "time": now_str,
                "price": win_price,
                "quantity": qty,
                "stop_loss": initial_stop,
                "take_profit": target_tp,
                "reason": winner["reason"] + risk_tag,
                "balance": round(self.balance_usdt, 2),
            })
            self._save_state()

            return {
                "timestamp": now_str,
                "phase": "BUY",
                "symbol": win_sym,
                "close_price": win_price,
                "ai_bullish_prob": winner["ai_prob"],
                "detail": f"🚀 鎖定全市場起漲冠軍！【{win_sym}】買入建倉{risk_tag}！(AI信心: {winner['ai_prob']:.1%}, 止損: ${initial_stop:,.4f}, 目標: ${target_tp:,.4f})",
                "total_equity": self.balance_usdt + cost,
                "has_position": True,
            }

        active_cds = [
            f"{s}({int((t - now_ts) / 60)}分)"
            for s, t in self.cooldown_until.items()
            if t > now_ts
        ]
        cd_note = f" [防雙巴冷卻: {', '.join(active_cds)}]" if active_cds else ""

        if highest_prob >= Config.AI_CONFIDENCE_THRESHOLD:
            detail = f"全市場掃描完畢：【{highest_prob_symbol}】AI信心高達 {highest_prob:.1%}，但風控保護等待最佳切入點 ({highest_block_reason})，100% USDT 耐心伏擊！{cd_note}"
        else:
            detail = f"全市場掃描完畢：8大主流幣目前無合適起漲點 (最高信心: {highest_prob_symbol} {highest_prob:.1%} < {Config.AI_CONFIDENCE_THRESHOLD:.0%})，100% USDT 空倉觀望保護本金！{cd_note}"

        return {
            "timestamp": now_str,
            "phase": "WAIT",
            "symbol": highest_prob_symbol or "ALL",
            "close_price": 0.0,
            "ai_bullish_prob": highest_prob,
            "detail": detail,
            "total_equity": self.balance_usdt,
            "has_position": False,
        }

    @staticmethod
    def _send_risk_alert(reason: str) -> None:
        try:
            from telegram_report import send_telegram_message

            send_telegram_message(
                f"🛑 模擬交易風控熔斷\n{reason}\n"
                "今日暫停新進場；既有持倉出場管理照常，UTC 午夜重設。"
            )
        except Exception as exc:
            print(f"[警告] Telegram 風控告警未送出：{exc}")
