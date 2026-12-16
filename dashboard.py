"""Private, mobile-friendly control panel for the rotation paper trader."""

import argparse
import json
import os
import re
import secrets
import signal
import subprocess
import sys
import threading
import time
from collections import deque
import csv,io
from datetime import datetime, timedelta, timezone
from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, urlsplit

from dotenv import dotenv_values

from config import BASE_DIR, DATA_DIR
from dashboard_control import load_control_state, set_new_entries_paused

STATE_FILE = DATA_DIR / "rotation_state.json"
PID_FILE = DATA_DIR / "dashboard_rotation.pid"
ROBOT_LOG = DATA_DIR / "dashboard_rotation.log"
ACTION_LOG = DATA_DIR / "dashboard_actions.jsonl"
PASSWORD_FILE = Path.home() / ".config" / "binance-ai-swing-trader" / "dashboard.env"
SESSION_SECONDS = 12 * 60 * 60
TOKEN_PATTERN = re.compile(r"(?<!\w)\d{8,12}:[A-Za-z0-9_-]{30,}")

PAGE = r"""<!doctype html>
<html lang="zh-Hant">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
  <meta name="theme-color" content="#0b0e14">
  <title>AI 波段量化控制台</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #0b0e14; --surface: #131822; --surface-2: #19202e; --surface-3: #0f141d;
      --border: #232d3f; --border-light: #2e3b52; --text: #eaecef; --muted: #848e9c;
      --gold: #f0b90b; --gold-dim: rgba(240, 185, 11, 0.14);
      --green: #0ecb81; --green-dim: rgba(14, 203, 129, 0.14);
      --red: #f6465d; --red-dim: rgba(246, 70, 93, 0.14);
      --blue-dim: rgba(59, 130, 246, 0.15); --radius: 16px;
      --font-sans: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans TC", sans-serif;
      --font-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0; color: var(--text); font-family: var(--font-sans);
      background: radial-gradient(900px 380px at 50% -120px, rgba(240,185,11,.08), transparent 70%), var(--bg);
      padding: 18px 14px calc(44px + env(safe-area-inset-bottom));
    }
    .container { max-width: 980px; margin: 0 auto; }
    .num { font-variant-numeric: tabular-nums; }
    .hidden { display: none !important; }
    #login {
      max-width: 420px; margin: 12vh auto 0; background: var(--surface);
      border: 1px solid var(--border); border-radius: 20px; padding: 28px 24px;
      box-shadow: 0 24px 60px rgba(0,0,0,.55);
    }
    .brand-badge {
      display: inline-flex; align-items: center; gap: 8px; padding: 5px 11px;
      border-radius: 999px; background: var(--gold-dim); color: var(--gold);
      font-size: .78rem; font-weight: 700; margin-bottom: 12px;
    }
    #login h1 { font-size: 1.5rem; margin: 0 0 8px; }
    #login p { color: var(--muted); font-size: .9rem; line-height: 1.55; margin: 0 0 20px; }
    label { display: block; font-size: .84rem; color: var(--muted); margin-bottom: 8px; font-weight: 600; }
    .input-wrap { position: relative; }
    input[type="password"], input[type="text"] {
      width: 100%; height: 48px; border: 1px solid var(--border-light); border-radius: 12px;
      padding: 0 46px 0 14px; background: var(--surface-3); color: var(--text); font: inherit; outline: none;
    }
    input:focus { border-color: var(--gold); box-shadow: 0 0 0 3px rgba(240,185,11,.15); }
    .eye-btn {
      position: absolute; right: 6px; top: 50%; transform: translateY(-50%);
      background: transparent; border: 0; color: var(--muted); min-height: 36px; padding: 6px 10px; font-size: .82rem;
    }
    .error { color: var(--red); font-size: .86rem; min-height: 1.4em; margin-top: 10px; }
    .header { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 16px; }
    .title-group { display: flex; flex-direction: column; gap: 4px; }
    .title-row { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
    .title-row h1 { font-size: 1.38rem; margin: 0; }
    .status-pill {
      display: inline-flex; align-items: center; gap: 7px; padding: 4px 11px;
      border-radius: 999px; font-size: .78rem; font-weight: 700; background: var(--surface-2); border: 1px solid var(--border);
    }
    .status-pill.live { background: var(--green-dim); color: var(--green); border-color: rgba(14,203,129,.3); }
    .status-pill.paused { background: var(--gold-dim); color: var(--gold); border-color: rgba(240,185,11,.3); }
    .status-pill.stopped { background: var(--red-dim); color: var(--red); border-color: rgba(246,70,93,.3); }
    .dot { width: 8px; height: 8px; border-radius: 50%; background: currentColor; }
    .status-pill.live .dot { animation: pulse 1.8s infinite; }
    @keyframes pulse { 0% { box-shadow: 0 0 0 0 rgba(14,203,129,.7); } 70% { box-shadow: 0 0 0 7px rgba(14,203,129,0); } 100% { box-shadow: 0 0 0 0 rgba(14,203,129,0); } }
    .sub-meta { color: var(--muted); font-size: .82rem; }
    .header-actions { display: flex; gap: 8px; }
    .card { background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius); padding: 18px; margin-bottom: 14px; }
    .card-header { display: flex; justify-content: space-between; align-items: center; gap: 10px; margin-bottom: 14px; flex-wrap: wrap; }
    .card-title { font-size: .96rem; font-weight: 700; margin: 0; }
    .card-sub { font-size: .8rem; color: var(--muted); }
    .kpi-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; margin-bottom: 14px; }
    @media (min-width: 720px) { .kpi-grid { grid-template-columns: repeat(4, minmax(0, 1fr)); } }
    .kpi { background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius); padding: 15px 16px; display: flex; flex-direction: column; gap: 6px; }
    .kpi-label { font-size: .8rem; color: var(--muted); }
    .kpi-val { font-size: 1.25rem; font-weight: 750; overflow-wrap: anywhere; }
    .kpi-foot { font-size: .78rem; color: var(--muted); }
    .pos { color: var(--green); } .neg { color: var(--red); } .warn-text { color: var(--gold); }
    .pos-active { background: linear-gradient(135deg, rgba(240,185,11,.06), rgba(19,24,34,.95)); border-color: rgba(240,185,11,.35); }
    .symbol-header { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; margin-bottom: 14px; }
    .symbol-badge { display: inline-flex; align-items: center; gap: 10px; }
    .symbol-name { font-size: 1.25rem; font-weight: 800; }
    .tag { display: inline-flex; align-items: center; padding: 3px 9px; border-radius: 6px; font-size: .75rem; font-weight: 700; }
    .tag-long { background: var(--green-dim); color: var(--green); }
    .tag-trail { background: var(--blue-dim); color: #60a5fa; }
    .tag-be { background: var(--gold-dim); color: var(--gold); }
    .tag-neutral { background: var(--surface-2); color: var(--muted); }
    .pos-stats { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px; background: var(--surface-3); border: 1px solid var(--border); border-radius: 12px; padding: 12px; margin-bottom: 14px; }
    .pos-stat-item .lbl { font-size: .76rem; color: var(--muted); margin-bottom: 4px; }
    .pos-stat-item .val { font-size: .98rem; font-weight: 700; }
    .rr-labels { display: flex; justify-content: space-between; font-size: .78rem; margin-bottom: 6px; gap: 8px; }
    .rr-track { position: relative; height: 10px; border-radius: 999px; background: linear-gradient(90deg, rgba(246,70,93,.35) 0%, rgba(132,142,156,.25) 36%, rgba(14,203,129,.4) 100%); border: 1px solid var(--border-light); }
    .rr-entry-pin { position: absolute; top: -4px; width: 4px; height: 16px; background: var(--gold); border-radius: 2px; box-shadow: 0 0 8px rgba(240,185,11,.8); }
    .empty-radar { display: flex; align-items: center; justify-content: space-between; gap: 12px; padding: 12px 14px; background: var(--surface-3); border: 1px dashed var(--border-light); border-radius: 12px; color: var(--muted); font-size: .88rem; }
    .control-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }
    @media (min-width: 680px) { .control-grid { grid-template-columns: repeat(4, minmax(0, 1fr)); } }
    button { border: 1px solid transparent; border-radius: 12px; padding: 11px 14px; min-height: 44px; font: inherit; font-size: .88rem; font-weight: 700; cursor: pointer; display: inline-flex; align-items: center; justify-content: center; gap: 6px; }
    button:disabled { opacity: .38; cursor: not-allowed; }
    .btn-primary { background: var(--gold); color: #0b0e14; }
    .btn-green { background: var(--green-dim); color: var(--green); border-color: rgba(14,203,129,.35); }
    .btn-amber { background: var(--gold-dim); color: var(--gold); border-color: rgba(240,185,11,.35); }
    .btn-danger { background: var(--red-dim); color: var(--red); border-color: rgba(246,70,93,.35); }
    .btn-ghost { background: var(--surface-2); color: var(--text); border-color: var(--border); }
    .btn-sm { min-height: 36px; padding: 6px 12px; font-size: .82rem; border-radius: 10px; }
    .notice-bar { margin-top: 12px; padding: 10px 12px; border-radius: 10px; background: var(--surface-3); border: 1px solid var(--border); font-size: .83rem; color: var(--muted); line-height: 1.5; }
    .trade-list { display: flex; flex-direction: column; gap: 8px; max-height: 360px; overflow-y: auto; }
    .trade-row { display: flex; justify-content: space-between; align-items: center; gap: 12px; padding: 11px 13px; border-radius: 12px; background: var(--surface-3); border: 1px solid var(--border); }
    .trade-left { display: flex; flex-direction: column; gap: 4px; min-width: 0; }
    .trade-top { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
    .trade-sym { font-weight: 750; font-size: .94rem; }
    .trade-time { font-size: .76rem; color: var(--muted); }
    .trade-reason { font-size: .82rem; color: var(--muted); overflow-wrap: anywhere; }
    .trade-pnl { font-weight: 750; font-size: .95rem; white-space: nowrap; }
    .tabs { display: inline-flex; background: var(--surface-3); border: 1px solid var(--border); border-radius: 10px; padding: 3px; gap: 4px; }
    .tab-btn { min-height: 32px; padding: 5px 12px; font-size: .82rem; border-radius: 8px; background: transparent; color: var(--muted); }
    .tab-btn.active { background: var(--surface-2); color: var(--text); border-color: var(--border-light); }
    .log-tools { margin-bottom: 10px; }
    .log-search { height: 36px !important; font-size: .84rem !important; padding: 0 12px !important; border-radius: 9px !important; }
    .terminal { background: #080b10; border: 1px solid var(--border); border-radius: 12px; padding: 12px; max-height: 360px; overflow-y: auto; font-family: var(--font-mono); font-size: .8rem; line-height: 1.55; }
    .log-line { padding: 4px 0; border-bottom: 1px solid rgba(35,45,63,.45); white-space: pre-wrap; overflow-wrap: anywhere; color: #c7d1de; }
    .log-line.is-err { color: var(--red); } .log-line.is-buy { color: var(--green); } .log-line.is-warn { color: var(--gold); }
    .empty-msg { color: var(--muted); font-size: .86rem; padding: 14px 4px; text-align: center; }
  </style>
</head>
<body>
  <section id="login">
    <div class="brand-badge">⚡ BINANCE AI SWING TRADER</div>
    <h1>模擬交易控制台</h1>
    <p>私有安全監控面板（僅控制模擬盤，不提供實盤下單）。請輸入控制台密碼解鎖。</p>
    <form id="login-form">
      <label for="password">控制台密碼</label>
      <div class="input-wrap">
        <input id="password" type="password" autocomplete="current-password" placeholder="請輸入至少 16 位密碼" required>
        <button type="button" id="toggle-pw" class="eye-btn">顯示</button>
      </div>
      <button type="submit" class="btn-primary" style="width:100%; margin-top:14px;">解鎖控制台</button>
      <div id="login-error" class="error" role="status"></div>
    </form>
  </section>
  <main id="app" class="container hidden">
    <header class="header">
      <div class="title-group">
        <div class="title-row">
          <h1>AI 波段交易控制台</h1>
          <span id="status-pill" class="status-pill"><span class="dot"></span><span id="status-text">連線中</span></span>
        </div>
        <div id="updated" class="sub-meta num">正在同步帳本狀態…</div>
      </div>
      <div class="header-actions">
        <button id="refresh-now" class="btn-ghost btn-sm">↻ 立即刷新</button>
        <button id="logout" class="btn-ghost btn-sm">登出</button>
      </div>
    </header>
    <section class="kpi-grid">
      <div class="kpi"><div class="kpi-label">可用現金餘額 (USDT)</div><div id="kpi-cash" class="kpi-val num">—</div><div class="kpi-foot">不含持倉浮動市值</div></div>
      <div class="kpi"><div class="kpi-label">當日已實現損益</div><div id="kpi-pnl" class="kpi-val num">—</div><div id="kpi-pnl-sub" class="kpi-foot">當日結算統計</div></div>
      <div class="kpi"><div class="kpi-label">新進場開關</div><div id="kpi-entry" class="kpi-val">—</div><div class="kpi-foot">現有持倉皆持續監控</div></div>
      <div class="kpi"><div class="kpi-label">風控熔斷與程序</div><div id="kpi-risk" class="kpi-val">—</div><div id="kpi-pid" class="kpi-foot num">PID: —</div></div>
    </section>
    <section id="pos-card" class="card"><div class="card-header"><h2 class="card-title">🎯 即時持倉戰情</h2><span id="pos-badges"></span></div><div id="pos-body"></div></section>
    <section class="card">
      <div class="card-header"><h2 class="card-title">🎛️ 策略與程序控制</h2><span class="card-sub">安全操作區</span></div>
      <div class="control-grid">
        <button id="pause" class="btn-amber">⏸ 暫停新進場</button>
        <button id="resume" class="btn-green">▶ 恢復新進場</button>
        <button id="start" class="btn-primary">🚀 啟動機器人</button>
        <button id="stop" class="btn-danger">⏹ 停止機器人</button>
      </div>
      <div id="message" class="notice-bar" role="status">提示：「暫停新進場」僅停止開新倉，現有持倉的移動止盈與止損仍會照常守護。</div>
    </section>
    <section class="card"><div class="card-header"><h2 class="card-title">📜 最近交易紀錄</h2><div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;"><span id="trade-count" class="card-sub num" style="margin-right:4px;">0 筆</span><button type="button" class="btn-ghost btn-sm" data-export="1d">⬇ 1天</button><button type="button" class="btn-ghost btn-sm" data-export="7d">⬇ 1禮拜</button><button type="button" class="btn-ghost btn-sm" data-export="30d">⬇ 1個月</button></div></div><div id="trades" class="trade-list"></div></section>
    <section class="card">
      <div class="card-header">
        <div class="tabs"><button type="button" class="tab-btn active" data-tab="events">執行輸出日誌</button><button type="button" class="tab-btn" data-tab="actions">控制台操作紀錄</button></div>
        <button type="button" id="copy-logs" class="btn-ghost btn-sm">複製目前日誌</button>
      </div>
      <div id="pane-events"><div class="log-tools"><input id="log-filter" class="log-search" type="text" placeholder="輸入關鍵字篩選日誌…"></div><div id="events" class="terminal"></div></div>
      <div id="pane-actions" class="hidden"><div id="actions" class="terminal"></div></div>
    </section>
  </main>
  <script>
    let csrfToken = "", cachedEvents = [], cachedActions = [], activeTab = "events";
    const $ = (id) => document.getElementById(id);
    function fmtPrice(v) {
      const n = Number(v);
      if (!Number.isFinite(n)) return "—";
      if (n >= 1000) return n.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
      return n >= 1 ? n.toFixed(4) : n.toFixed(6);
    }
    async function request(path, body) {
      const options = { method: body === undefined ? "GET" : "POST", credentials: "same-origin", headers: {} };
      if (body !== undefined) {
        options.headers["Content-Type"] = "application/json";
        options.headers["X-Dashboard-CSRF"] = csrfToken;
        options.body = JSON.stringify(body);
      }
      const response = await fetch(path, options);
      const data = await response.json();
      if (!response.ok) { const e = new Error(data.error || `HTTP ${response.status}`); e.status = response.status; throw e; }
      return data;
    }
    function renderPosition(s) {
      const card = $("pos-card"), body = $("pos-body"), badges = $("pos-badges");
      body.replaceChildren(); badges.replaceChildren();
      if (!s.has_position || !s.position) {
        card.classList.remove("pos-active");
        const empty = document.createElement("div"); empty.className = "empty-radar";
        empty.innerHTML = '<span>目前為空倉狀態，AI 掃描器正在持續監控強勢波段標的…</span><span class="tag tag-neutral">空倉待機</span>';
        body.appendChild(empty); return;
      }
      card.classList.add("pos-active");
      const p = s.position, entry = Number(p.entry_price), sl = Number(p.stop_loss), tp = Number(p.take_profit), qty = Number(p.quantity);
      if (p.is_trailing_active) badges.innerHTML = '<span class="tag tag-trail">移動止盈啟動中</span>';
      else if (p.is_breakeven_active) badges.innerHTML = '<span class="tag tag-be">已鎖定保本線</span>';
      const header = document.createElement("div"); header.className = "symbol-header";
      const symWrap = document.createElement("div"); symWrap.className = "symbol-badge";
      const sym = document.createElement("span"); sym.className = "symbol-name"; sym.textContent = s.active_symbol || "未知幣種";
      const dir = document.createElement("span"); dir.className = "tag tag-long"; dir.textContent = "波段做多 LONG";
      symWrap.append(sym, dir);
      const notional = (Number.isFinite(entry) && Number.isFinite(qty)) ? (entry * qty).toFixed(2) : "—";
      const sizeInfo = document.createElement("span"); sizeInfo.className = "card-sub num";
      sizeInfo.textContent = `數量: ${p.quantity ?? "?"} · 成本約 ${notional} USDT`;
      header.append(symWrap, sizeInfo);
      const stats = document.createElement("div"); stats.className = "pos-stats";
      const slPct = (entry > 0 && Number.isFinite(sl)) ? (((sl - entry) / entry) * 100).toFixed(2) + "%" : "";
      const tpPct = (entry > 0 && Number.isFinite(tp)) ? ("+" + (((tp - entry) / entry) * 100).toFixed(2) + "%") : "";
      [["防守止損價 (SL)", `${fmtPrice(sl)} ${slPct ? `(${slPct})` : ""}`, sl >= entry ? "pos" : "neg"],
       ["開倉均價 (Entry)", fmtPrice(entry), "warn-text"],
       ["波段目標價 (TP)", `${fmtPrice(tp)} ${tpPct ? `(${tpPct})` : ""}`, "pos"]].forEach(([lbl, val, cls]) => {
        const item = document.createElement("div"); item.className = "pos-stat-item";
        const l = document.createElement("div"); l.className = "lbl"; l.textContent = lbl;
        const v = document.createElement("div"); v.className = `val num ${cls}`; v.textContent = val;
        item.append(l, v); stats.appendChild(item);
      });
      body.append(header, stats);
      if (Number.isFinite(entry) && Number.isFinite(sl) && Number.isFinite(tp) && tp > sl) {
        const ratio = Math.min(92, Math.max(8, ((entry - sl) / (tp - sl)) * 100));
        const rr = document.createElement("div");
        const labels = document.createElement("div"); labels.className = "rr-labels num";
        const l1 = document.createElement("span"); l1.className = "neg"; l1.textContent = `止損 ${fmtPrice(sl)}`;
        const l2 = document.createElement("span"); l2.className = "warn-text"; l2.textContent = `進場 ${fmtPrice(entry)}`;
        const l3 = document.createElement("span"); l3.className = "pos"; l3.textContent = `目標 ${fmtPrice(tp)}`;
        labels.append(l1, l2, l3);
        const track = document.createElement("div"); track.className = "rr-track";
        const pin = document.createElement("div"); pin.className = "rr-entry-pin"; pin.style.left = `${ratio}%`;
        track.appendChild(pin); rr.append(labels, track); body.appendChild(rr);
      }
    }
    function renderTrades(logs) {
      const node = $("trades"); node.replaceChildren();
      const list = (logs || []).slice().reverse();
      $("trade-count").textContent = `${list.length} 筆`;
      if (!list.length) { node.innerHTML = '<div class="empty-msg">目前尚無成交紀錄。</div>'; return; }
      list.forEach((t) => {
        const row = document.createElement("div"); row.className = "trade-row";
        const left = document.createElement("div"); left.className = "trade-left";
        const top = document.createElement("div"); top.className = "trade-top";
        const sym = document.createElement("span"); sym.className = "trade-sym"; sym.textContent = t.symbol || "—";
        const act = document.createElement("span"); const actText = String(t.action || "紀錄");
        act.className = `tag ${/buy|買|進場/i.test(actText) ? "tag-long" : "tag-be"}`; act.textContent = actText;
        const tm = document.createElement("span"); tm.className = "trade-time num"; tm.textContent = t.time || "";
        top.append(sym, act, tm); left.appendChild(top);
        if (t.reason) { const r = document.createElement("div"); r.className = "trade-reason"; r.textContent = t.reason; left.appendChild(r); }
        const right = document.createElement("div"); right.className = "trade-pnl num";
        if (t.pnl_usd == null) { right.style.color = "var(--muted)"; right.textContent = "開倉建倉"; }
        else { const pnl = Number(t.pnl_usd); right.classList.add(pnl >= 0 ? "pos" : "neg"); right.textContent = `${pnl >= 0 ? "+" : ""}${pnl.toFixed(2)} USDT`; }
        row.append(left, right); node.appendChild(row);
      });
    }
    function renderLogs() {
      const kw = $("log-filter").value.trim().toLowerCase();
      const evNode = $("events"); evNode.replaceChildren();
      const filtered = cachedEvents.slice().reverse().filter((l) => !kw || l.toLowerCase().includes(kw));
      if (!filtered.length) evNode.innerHTML = `<div class="empty-msg">${kw ? "沒有符合關鍵字的日誌。" : "目前沒有執行輸出紀錄。"}</div>`;
      else filtered.forEach((line) => {
        const div = document.createElement("div"); div.className = "log-line";
        if (/error|exception|traceback|失敗|虧損|止損/i.test(line)) div.classList.add("is-err");
        else if (/buy|買入|進場|止盈|獲利/i.test(line)) div.classList.add("is-buy");
        else if (/warn|暫停|熔斷/i.test(line)) div.classList.add("is-warn");
        div.textContent = line; evNode.appendChild(div);
      });
      const actNode = $("actions"); actNode.replaceChildren();
      const acts = cachedActions.slice().reverse();
      if (!acts.length) actNode.innerHTML = '<div class="empty-msg">目前沒有控制台操作紀錄。</div>';
      else acts.forEach((a) => { const d = document.createElement("div"); d.className = "log-line"; d.textContent = `[${a.time}] ${a.action} → ${a.result}`; actNode.appendChild(d); });
    }
    async function refresh() {
      try {
        const data = await request("/api/status");
        if (data.csrf_token) csrfToken = data.csrf_token;
        const s = data.state || {}, risk = s.daily_risk || {}, running = data.process.running, paused = data.control.pause_new_entries;
        $("status-pill").className = "status-pill " + (!running ? "stopped" : (paused ? "paused" : "live"));
        $("status-text").textContent = !running ? "機器人已停止" : (paused ? "運行中 · 暫停開新倉" : (data.process.managed ? "自動運行中" : "外部程序運行中"));
        $("updated").textContent = `最後同步：${data.generated_at}`;
        $("kpi-cash").textContent = s.balance_usdt == null ? "尚無帳本" : `${Number(s.balance_usdt).toFixed(2)} USDT`;
        const pnlEl = $("kpi-pnl");
        if (risk.realized_pnl == null) { pnlEl.textContent = "0.00 USDT"; pnlEl.className = "kpi-val num"; }
        else { const rp = Number(risk.realized_pnl); pnlEl.textContent = `${rp >= 0 ? "+" : ""}${rp.toFixed(2)} USDT`; pnlEl.className = `kpi-val num ${rp > 0 ? "pos" : (rp < 0 ? "neg" : "")}`; }
        const losses = risk.consecutive_losses || 0;
        $("kpi-pnl-sub").textContent = losses > 0 ? `當日連虧 ${losses} 筆` : "無連續虧損紀錄";
        $("kpi-entry").textContent = paused ? "已暫停開倉" : "允許新進場";
        $("kpi-entry").className = `kpi-val ${paused ? "warn-text" : "pos"}`;
        $("kpi-risk").textContent = risk.pause_reason || "風控正常";
        $("kpi-risk").className = `kpi-val ${risk.pause_reason ? "neg" : "pos"}`;
        $("kpi-pid").textContent = data.process.pid ? `PID: ${data.process.pid}` : "無執行程序";
        renderPosition(s); renderTrades(s.trade_logs); cachedEvents = data.robot_events || []; cachedActions = data.actions || []; renderLogs();
        $("pause").disabled = paused || data.process.external; $("resume").disabled = !paused || data.process.external;
        $("start").disabled = running; $("stop").disabled = !data.process.managed;
        $("message").textContent = data.process.external ? "⚠️ 偵測到非控制台啟動的輪動程序，請先停止舊程序再由本面板啟動。" : (running ? "提示：「暫停新進場」僅停止開新倉，現有持倉的移動止盈與止損仍會照常守護。" : "目前機器人已停止，點擊「啟動機器人」即可恢復掃描。");
      } catch (e) { if (e.status === 401) { $("app").classList.add("hidden"); $("login").classList.remove("hidden"); } else $("message").textContent = `同步異常：${e.message}`; }
    }
    $("toggle-pw").addEventListener("click", () => { const i = $("password"), show = i.type === "password"; i.type = show ? "text" : "password"; $("toggle-pw").textContent = show ? "隱藏" : "顯示"; });
    $("login-form").addEventListener("submit", async (e) => {
      e.preventDefault(); $("login-error").textContent = "";
      try { const r = await request("/api/login", { password: $("password").value }); csrfToken = r.csrf_token; $("password").value = ""; $("login").classList.add("hidden"); $("app").classList.remove("hidden"); await refresh(); }
      catch (err) { $("login-error").textContent = err.message; }
    });
    async function act(action, confirmText) {
      if (confirmText && !window.confirm(confirmText)) return;
      $("message").textContent = "指令送出中…";
      try { await request(`/api/${action}`, {}); await refresh(); } catch (e) { $("message").textContent = `操作失敗：${e.message}`; }
    }
    $("pause").addEventListener("click", () => act("pause")); $("resume").addEventListener("click", () => act("resume"));
    $("start").addEventListener("click", () => act("start")); $("stop").addEventListener("click", () => act("stop", "確定要停止整個模擬機器人嗎？"));
    async function dlTrades(r){$("message").textContent="正在匯出交易 CSV…";try{const res=await fetch(`/api/export?range=${encodeURIComponent(r)}`,{credentials:"same-origin"});if(!res.ok){let m=`HTTP ${res.status}`;try{const d=await res.json();if(d.error)m=d.error;}catch(_){}throw new Error(m);}const b=await res.blob(),u=URL.createObjectURL(b),a=document.createElement("a");a.href=u;a.download=`trades_${r}_${new Date().toISOString().slice(0,10)}.csv`;document.body.appendChild(a);a.click();a.remove();URL.revokeObjectURL(u);$("message").textContent=`✅ 已下載 ${r} 交易紀錄。`;}catch(e){$("message").textContent=`下載失敗：${e.message}`;}}
    document.querySelectorAll("[data-export]").forEach(b=>b.addEventListener("click",()=>dlTrades(b.dataset.export)));
    $("refresh-now").addEventListener("click", () => refresh());
    $("logout").addEventListener("click", async () => { try { await request("/api/logout", {}); csrfToken = ""; $("app").classList.add("hidden"); $("login").classList.remove("hidden"); } catch (e) { $("message").textContent = e.message; } });
    document.querySelectorAll(".tab-btn").forEach((btn) => btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active")); btn.classList.add("active"); activeTab = btn.dataset.tab;
      $("pane-events").classList.toggle("hidden", activeTab !== "events"); $("pane-actions").classList.toggle("hidden", activeTab !== "actions");
    }));
    $("log-filter").addEventListener("input", () => renderLogs());
    $("copy-logs").addEventListener("click", async () => {
      const text = activeTab === "events" ? cachedEvents.join("\n") : cachedActions.map((a) => `[${a.time}] ${a.action} -> ${a.result}`).join("\n");
      try { await navigator.clipboard.writeText(text || "無紀錄"); $("copy-logs").textContent = "✓ 已複製"; setTimeout(() => { $("copy-logs").textContent = "複製目前日誌"; }, 1500); } catch (_) {}
    });
    request("/api/status").then((d) => { if (d.csrf_token) csrfToken = d.csrf_token; $("login").classList.add("hidden"); $("app").classList.remove("hidden"); refresh(); }).catch(() => {});
    setInterval(() => { if (!$("app").classList.contains("hidden")) refresh(); }, 10000);
  </script>
</body>
</html>"""


def _process_matches_rotation(pid: int) -> bool:
    proc_dir = Path("/proc") / str(pid)
    try:
        command = (proc_dir / "cmdline").read_bytes().decode(errors="replace").split("\0")
        cwd = (proc_dir / "cwd").resolve()
    except (OSError, RuntimeError):
        return False
    return cwd == BASE_DIR and any(Path(a).name == "main.py" for a in command) and "rotate" in command


def find_rotation_processes() -> List[int]:
    proc_root = Path("/proc")
    if not proc_root.exists():
        return []
    return sorted(int(e.name) for e in proc_root.iterdir() if e.name.isdigit() and _process_matches_rotation(int(e.name)))


def redact_log_line(line: str) -> str:
    return TOKEN_PATTERN.sub("[REDACTED_TELEGRAM_TOKEN]", line.rstrip())


def _read_tail(path: Path, limit: int = 80) -> List[str]:
    if not path.exists():
        return []
    with path.open("rb") as f:
        f.seek(0, os.SEEK_END)
        f.seek(max(0, f.tell() - 65536), os.SEEK_SET)
        content = f.read().decode("utf-8", errors="replace")
    return [redact_log_line(line) for line in deque(content.splitlines(), maxlen=limit)]


def _append_json_line(path: Path, record: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600)
    os.fchmod(fd, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as out:
        out.write(json.dumps(record, ensure_ascii=False) + "\n")


def _read_actions(limit: int = 40) -> List[Dict[str, Any]]:
    actions = []
    for line in _read_tail(ACTION_LOG, limit):
        try:
            actions.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return actions


def rotation_command() -> List[str]:
    return [sys.executable, "-u", str(BASE_DIR / "main.py"), "rotate", "--interval", "1h", "--mode", "active", "--sleep", "60"]


def _read_rotation_state() -> Optional[Dict[str, Any]]:
    if not STATE_FILE.exists():
        return None
    with STATE_FILE.open(encoding="utf-8") as f:
        state = json.load(f)
    if not isinstance(state, dict):
        raise ValueError("輪動帳本格式無效")
    trade_logs = state.get("trade_logs", [])
    if not isinstance(trade_logs, list):
        raise ValueError("輪動交易紀錄格式無效")
    return {
        "balance_usdt": state.get("balance_usdt"), "has_position": bool(state.get("has_position", False)),
        "active_symbol": state.get("active_symbol"), "position": state.get("position"),
        "daily_risk": state.get("daily_risk", {}), "trade_logs": trade_logs[-30:], "last_updated": state.get("last_updated"),
    }


class RotationProcessManager:
    def __init__(self) -> None:
        self.lock = threading.Lock()

    def _managed_pid(self) -> Optional[int]:
        try:
            pid = int(PID_FILE.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            return None
        if _process_matches_rotation(pid):
            return pid
        PID_FILE.unlink(missing_ok=True)
        return None

    def status(self) -> Dict[str, Any]:
        with self.lock:
            pids = find_rotation_processes()
            managed_pid = self._managed_pid()
            return {
                "running": bool(pids),
                "managed": managed_pid is not None and managed_pid in pids,
                "external": bool(pids) and managed_pid not in pids,
                "pid": managed_pid or (pids[0] if pids else None),
            }

    def start(self) -> Dict[str, Any]:
        with self.lock:
            existing = find_rotation_processes()
            managed_pid = self._managed_pid()
            if existing:
                if managed_pid is not None and managed_pid in existing:
                    return {"started": False, "pid": managed_pid, "already_running": True}
                raise RuntimeError("偵測到外部啟動的輪動程序；為避免重複交易，請先安全遷移。")
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            if ROBOT_LOG.exists() and ROBOT_LOG.stat().st_size > 5_000_000:
                os.replace(ROBOT_LOG, ROBOT_LOG.with_suffix(".log.1"))
            log_fd = os.open(ROBOT_LOG, os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600)
            os.fchmod(log_fd, 0o600)
            try:
                proc = subprocess.Popen(rotation_command(), cwd=BASE_DIR, stdin=subprocess.DEVNULL, stdout=log_fd, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
            finally:
                os.close(log_fd)
            pid_temp = PID_FILE.with_suffix(".tmp")
            pid_fd = os.open(pid_temp, os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o600)
            try:
                with os.fdopen(pid_fd, "w", encoding="utf-8") as f:
                    f.write(f"{proc.pid}\n")
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(pid_temp, PID_FILE)
            except OSError:
                os.kill(proc.pid, signal.SIGTERM)
                raise
            time.sleep(0.25)
            if proc.poll() is not None:
                PID_FILE.unlink(missing_ok=True)
                raise RuntimeError("機器人啟動失敗，請查看最近執行輸出。")
            return {"started": True, "pid": proc.pid}

    def stop(self) -> Dict[str, Any]:
        with self.lock:
            pid = self._managed_pid()
            if pid is None:
                if find_rotation_processes():
                    raise RuntimeError("此程序不是由控制台啟動；控制台不會強制終止外部程序。")
                return {"stopped": False, "already_stopped": True}
            os.kill(pid, signal.SIGTERM)
            return {"stopping": True, "pid": pid}


def dashboard_snapshot(manager: RotationProcessManager) -> Dict[str, Any]:
    return {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "process": manager.status(),
        "control": load_control_state(),
        "state": _read_rotation_state(),
        "robot_events": _read_tail(ROBOT_LOG),
        "actions": _read_actions(),
    }


class DashboardHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple, password: str, manager: RotationProcessManager):
        super().__init__(address, DashboardRequestHandler)
        self.dashboard_password = password
        self.manager = manager
        self.sessions: Dict[str, Dict[str, Any]] = {}
        self.login_failures: Dict[str, tuple] = {}
        self.auth_lock = threading.Lock()
        self.control_lock = threading.Lock()


class DashboardRequestHandler(BaseHTTPRequestHandler):
    server: DashboardHTTPServer
    server_version = "PaperDashboard"

    def log_message(self, _format: str, *_args: Any) -> None:
        return

    def _send_headers(self, status: int, content_type: str, length: int, cookie: Optional[str] = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'")
        if cookie:
            self.send_header("Set-Cookie", cookie)
        self.end_headers()

    def _json(self, status: int, data: Dict[str, Any], cookie: Optional[str] = None) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self._send_headers(status, "application/json; charset=utf-8", len(body), cookie)
        self.wfile.write(body)

    def _body(self) -> Dict[str, Any]:
        if self.headers.get_content_type() != "application/json":
            raise ValueError("Content-Type 必須是 application/json")
        length = int(self.headers.get("Content-Length", "0"))
        if length < 2 or length > 4096:
            raise ValueError("請求內容大小無效")
        data = json.loads(self.rfile.read(length))
        if not isinstance(data, dict):
            raise ValueError("請求內容必須是 JSON 物件")
        return data

    def _get_session(self, require_csrf: bool) -> Optional[Dict[str, Any]]:
        cookie = SimpleCookie()
        try:
            cookie.load(self.headers.get("Cookie", ""))
        except CookieError:
            return None
        morsel = cookie.get("dashboard_session")
        if morsel is None:
            return None
        sid = morsel.value
        with self.server.auth_lock:
            s = self.server.sessions.get(sid)
            if not s or s["expires"] < time.time():
                self.server.sessions.pop(sid, None)
                return None
            if require_csrf and not secrets.compare_digest(self.headers.get("X-Dashboard-CSRF", ""), s["csrf"]):
                return None
            return {"id": sid, "csrf": s["csrf"]}

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path in ("/", "/index.html"):
            body = PAGE.encode("utf-8")
            self._send_headers(200, "text/html; charset=utf-8", len(body))
            self.wfile.write(body)
            return
        if path == "/api/export":
            if self._get_session(require_csrf=False) is None:
                self._json(401, {"error": "登入已逾期，請重新登入。"}); return
            rng=(parse_qs(urlsplit(self.path).query).get("range") or ["7d"])[0]
            dm={"1d":1,"7d":7,"30d":30}
            if rng not in dm:
                self._json(400, {"error": "不支援的時間區間"}); return
            cut=datetime.now(timezone.utc)-timedelta(days=dm[rng])
            raw=json.loads(STATE_FILE.read_text("utf-8")) if STATE_FILE.exists() else {}
            logs=raw.get("trade_logs",[]) if isinstance(raw,dict) else []
            buf=io.StringIO(); buf.write("\ufeff"); w=csv.writer(buf)
            w.writerow(["時間(UTC)","交易對","方向","成交價","數量","已實現損益(USDT)","報酬率(%)","止損價","目標價","結算後餘額(USDT)","觸發原因"])
            for t in logs:
                ts=str(t.get("time",""))
                try:
                    if datetime.strptime(ts[:19],"%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)<cut: continue
                except ValueError: pass
                w.writerow([ts,t.get("symbol",""),t.get("action",""),t.get("price",""),t.get("quantity",""),"" if t.get("pnl_usd") is None else t.get("pnl_usd"),"" if t.get("pnl_pct") is None else t.get("pnl_pct"),t.get("stop_loss",""),t.get("take_profit",""),t.get("balance",""),t.get("reason","")])
            cb=buf.getvalue().encode("utf-8")
            self.send_response(200); self.send_header("Content-Type","text/csv; charset=utf-8"); self.send_header("Content-Disposition",f'attachment; filename="trades_{rng}.csv"'); self.send_header("Content-Length",str(len(cb))); self.send_header("Cache-Control","no-store"); self.end_headers(); self.wfile.write(cb); return
        if path != "/api/status":
            self._json(404, {"error": "找不到此路徑"})
            return
        session = self._get_session(require_csrf=False)
        if session is None:
            self._json(401, {"error": "Unauthorized"})
            return
        try:
            payload = dashboard_snapshot(self.server.manager)
            payload["csrf_token"] = session["csrf"]
            self._json(200, payload)
        except (OSError, ValueError, json.JSONDecodeError, RuntimeError) as exc:
            self._json(500, {"error": f"讀取儀表板狀態失敗：{type(exc).__name__}"})

    def do_POST(self) -> None:
        path = urlsplit(self.path).path
        try:
            body = self._body()
        except (ValueError, json.JSONDecodeError) as exc:
            self._json(400, {"error": str(exc)})
            return
        if path == "/api/login":
            self._login(body)
            return
        session = self._get_session(require_csrf=True)
        if session is None:
            self._json(401, {"error": "登入已逾期或請求驗證失敗，請重新登入。"})
            return
        try:
            if path == "/api/logout":
                with self.server.auth_lock:
                    self.server.sessions.pop(session["id"], None)
                self._json(200, {"ok": True}, "dashboard_session=; Path=/; Max-Age=0; HttpOnly; Secure; SameSite=Strict")
            elif path == "/api/pause":
                with self.server.control_lock:
                    state = set_new_entries_paused(True)
                self._record_action("暫停新進場", "已設定；持倉管理照常")
                self._json(200, {"ok": True, "control": state})
            elif path == "/api/resume":
                with self.server.control_lock:
                    state = set_new_entries_paused(False)
                self._record_action("恢復新進場", "已設定")
                self._json(200, {"ok": True, "control": state})
            elif path == "/api/start":
                res = self.server.manager.start()
                self._record_action("啟動模擬機器人", f"PID {res.get('pid')}")
                self._json(200, {"ok": True, **res})
            elif path == "/api/stop":
                res = self.server.manager.stop()
                self._record_action("停止模擬機器人", f"停止中 PID {res.get('pid', '—')}")
                self._json(200, {"ok": True, **res})
            else:
                self._json(404, {"error": "找不到此操作"})
        except (OSError, RuntimeError) as exc:
            self._json(409, {"error": str(exc)})

    def _login(self, body: Dict[str, Any]) -> None:
        addr = self.client_address[0]
        now = time.time()
        with self.server.auth_lock:
            failures, blocked_until = self.server.login_failures.get(addr, (0, 0.0))
            if blocked_until > now:
                self._json(429, {"error": "登入嘗試過多，請稍後再試。"})
                return
            supplied = body.get("password", "")
            if not isinstance(supplied, str) or not secrets.compare_digest(supplied, self.server.dashboard_password):
                failures += 1
                self.server.login_failures[addr] = (failures, now + 900 if failures >= 5 else 0.0)
                self._json(401, {"error": "密碼錯誤。"})
                return
            self.server.login_failures.pop(addr, None)
            self.server.sessions = {k: v for k, v in self.server.sessions.items() if v["expires"] >= now}
            sid, csrf = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
            self.server.sessions[sid] = {"csrf": csrf, "expires": now + SESSION_SECONDS}
        self._json(200, {"ok": True, "csrf_token": csrf}, f"dashboard_session={sid}; Path=/; Max-Age={SESSION_SECONDS}; HttpOnly; Secure; SameSite=Strict")

    def _record_action(self, action: str, result: str) -> None:
        _append_json_line(ACTION_LOG, {"time": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"), "action": action, "result": result})


def load_dashboard_password() -> str:
    if PASSWORD_FILE.exists() and os.name == "posix" and PASSWORD_FILE.stat().st_mode & 0o077:
        raise RuntimeError(f"{PASSWORD_FILE} 權限過寬，請設為 600。")
    pw = dotenv_values(PASSWORD_FILE).get("DASHBOARD_PASSWORD") or os.environ.get("DASHBOARD_PASSWORD", "")
    if len(pw) < 16:
        raise RuntimeError("請在私密 dashboard.env 設定至少 16 個字元的 DASHBOARD_PASSWORD。")
    return pw


def main() -> None:
    parser = argparse.ArgumentParser(description="模擬交易手機控制台")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if args.host != "127.0.0.1":
        raise SystemExit("控制台只允許綁定 127.0.0.1。")
    server = DashboardHTTPServer((args.host, args.port), load_dashboard_password(), RotationProcessManager())
    print(f"模擬交易控制台已啟動於 http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n控制台停止。")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
