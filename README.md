# 幣安 AI 趨勢波段自動交易系統 (Binance AI Swing Trader)

一套專為幣安 (Binance) 現貨設計的 **AI 趨勢波段量化交易系統**。本系統採用**三重屏障法 (Triple-Barrier Method)** 與 **向量化機器學習 (GBDT / 漸進提升決策樹)**，依多維技術特徵產生多頭交易訊號，並配合 **ATR 動態移動止盈止損 (Trailing Stop)** 與倉位風控。策略與回測不保證獲利，實際表現會受市場、費用、滑點及執行方式影響。

---

## 🌟 核心特色與交易哲學

1. **為什麼不直接預測下一根 K 線的漲跌？**
   - 幣圈短期 1 分鐘或 5 分鐘的隨機抖動大多是無效雜訊 (Noise)。
   - 本系統聚焦在 **1小時 (1h) 或 4小時 (4h) 的實質趨勢波段 (Swing Waves)**，利用 AI 識別「具有爆發潛力且不易被打止損」的大行情體制 (Market Regime)。
2. **三重屏障標註法 (Triple-Barrier Forward Labeling)**
   - 每一根歷史 K 線向前檢驗 24 根：價格是否先觸及目標止盈屏障 ($+3.0\times\text{ATR}$) 且未打到底部止損屏障 ($-1.8\times\text{ATR}$)。
   - 這是模型訓練標籤，不代表訊號有相同的實際勝率或獲利能力。
3. **19 維多週期特徵工程**
   - **趨勢排列**：EMA (9, 21, 50, 200) 多頭排列評分、EMA 50 斜率、價格相對距離。
   - **趨勢強度**：ADX 指標、+DI / -DI 方向差，過濾橫盤無效震盪 (避免頻繁洗盤摩擦損耗)。
   - **動能震盪**：MACD 直方圖加速度、RSI 相對強弱超買過濾。
   - **波動與爆發**：ATR 波動比率、布林通道帶寬壓縮 (Squeeze) 與 %B 突破。
   - **成交量共振**：成交量相對均線放大倍數、K 線實體強度。
4. **波段進出場與吊燈移動止盈 (Chandelier Trailing Stop)**
   - **active 模式**：價格需接近 EMA21，並以 MACD、RSI 及模型分數篩選進場。
   - **sniper 模式**：另外要求價格與 EMA50 位於 EMA200 之上，並檢查 ADX、DI 與 MACD。
   - **模型分數門檻**：由 `AI_CONFIDENCE_THRESHOLD` 設定；這個分數未必是經校準的真實勝率。
   - **吊燈動態移動止盈**：
     - 初始防守止損設定在 $1.8\times\text{ATR}$（給予充足波動空間）。
     - 波段浮盈超過 $2.0\times\text{ATR}$ 時啟動移動止盈，止損線緊隨在最高價 $-2.0\times\text{ATR}$。
     - 目標波段止盈設定在 $+3.0\times\text{ATR}$。策略參數本身不代表任何特定勝率或獲利因子。
5. **多層級安全防護**
   - 單筆風險控管：預設每筆交易最多僅承擔總資產 2% 風險。
   - 零依賴運作：採用純 NumPy 向量化演算法，免除繁重的外部 C 依賴編譯問題，開箱即用。
   - 預設測試網 (Testnet) 與模擬盤 (Paper Trading)，提供 100% 零資金風險的驗證環境。
6. **回測限制**
   - 歷史 K 線若同時觸及止損與止盈，回測採較保守的止損優先假設；移動止損以該根 K 線結束後才更新。
   - 回測會估算手續費與滑點，但單幣回測不等於 `rotate` 的全市場輪動模擬，也不能保證未來結果。
7. **輪動模擬監控保護**
   - UTC 當日已實現損失達日初權益 4%，或連續 3 筆完整平倉虧損時，暫停當日新進場；持倉出場管理照常，UTC 午夜重設。
   - 熔斷狀態保存於 `data/rotation_state.json`，觸發時嘗試傳送 Telegram 提醒。
8. **輪動進場只用已收盤 K 線**
   - AI 特徵與 BTC 大盤濾網以已收盤 K 線計算；進場時仍用最新價確認價格條件與模擬成交。
   - 持倉期間仍以最新行情管理出場。這是需以模擬前向資料驗證的策略變更，不代表已證實能改善報酬。

---

## 📁 專案架構目錄

```text
binance-ai-swing-trader/
├── config.py             # 核心配置與參數 (資金比例、ATR倍數、AI閥值)
├── .env.example          # API 金鑰與設定檔範本
├── binance_client.py     # 幣安原生 REST API 用戶端 (HMAC-SHA256 簽名)
├── indicators.py         # 向量化技術指標 (EMA, MACD, RSI, ATR, 布林, ADX)
├── features.py           # 19維特徵工程與三重屏障標註
├── ai_model.py           # AI 漸進提升樹 (GBDT) 與機率校準
├── strategy.py           # 波段策略邏輯與移動止盈止損執行
├── backtester.py         # 撮合回測引擎 (含滑點、手續費、夏普、MDD)
├── paper_trader.py       # 實時模擬盤引擎 (虛擬持倉與資產追蹤)
├── trader.py             # 實盤/測試網下單執行器
├── sample_data.py        # 離線真實加密貨幣 K 線模擬生成器
├── main.py               # 統一命令行入口 (CLI)
└── requirements.txt      # 輕量相依套件清單
```

---

## 🚀 快速上手教學

### 步驟 1：安裝相依套件

本系統核心僅需 `numpy`、`requests`、`tabulate` 與 `python-dotenv`：

```bash
pip install -r requirements.txt
```

### 步驟 2：一鍵全流程驗證 (Demo)

無需連網或 API Key，立即進行「**數據生成 -> AI訓練 -> 歷史回測 -> 模擬盤下單**」全流程測試：

```bash
python main.py demo
```

*(執行後終端機將輸出清晰的回測績效表、AI 技術指標重要性權重以及最近 10 筆波段交易明細)*

---

## 🛠️ 完整 CLI 命令使用指南

### 3. 全市場自動掃描與冠軍幣種自動訓練 (全新功能)
自動遍歷監控多個熱門現貨幣種（BTC, ETH, SOL, DOGE, AVAX, SUI 等），運算波段潛力天梯榜，並一鍵自動訓練最佳標的：
```bash
# 僅查看全市場潛力排行榜 (Leaderboard)
python main.py scan --interval 1h

# 全自動掃描 + 自動鎖定最佳幣種 + 自動訓練與回測
python main.py autoscan --interval 1h
```

### 4. 雙重策略風格模式 (全新升級)
系統支援兩種波段風格，可依照個人偏好自由切換：
- **`active` (敏捷波段模式，預設)**：只要 AI 信心 $\ge 65\%$ 且短線動能（21 EMA + MACD 擴張）確認，**立即進場開單做波段**，絕不被慢速 200 EMA 綁死，隨時捕捉爆發轉折波段！
- **`sniper` (穩健狙擊模式)**：嚴格要求站在 200 EMA 宏觀多頭上方，專打大牛市主升浪。

```bash
# 敏捷波段模式 (推薦：訊號一到立即開單做波段)
python main.py paper --symbol SUIUSDT --mode active

# 穩健狙擊模式
python main.py paper --symbol BTCUSDT --mode sniper
```
針對指定的幣種與週期提取特徵並訓練模型：
```bash
python main.py train --symbol BTCUSDT --interval 1h
```
*訓練完成後，AI 權重與校準參數將保存於 `models/model_BTCUSDT_1h.json`。*

### 2. 執行策略真實回測
使用歷史資料進行帶手續費 (0.075%) 與滑點 (0.05%) 的真實條件回測：
```bash
python main.py backtest --symbol BTCUSDT --interval 1h
```

### 3. 從幣安下載實時最新歷史行情
從幣安交易所下載指定數量的歷史 K 線並快取至本機：
```bash
python main.py download --symbol BTCUSDT --interval 1h --bars 2000
```

### 4. 啟動即時模擬盤 (Paper Trading)
完全不需要真實金錢，每隔 60 秒監控一次行情，驗證 AI 訊號與模擬下單：
```bash
python main.py paper --symbol BTCUSDT --interval 1h --sleep 60
```

### 5. 檢查連線狀態與資產餘額
```bash
python main.py status
```

### 6. 啟動實盤/測試網自動交易 (Live Trading)
```bash
python main.py live --symbol BTCUSDT --interval 1h --sleep 60
```

### 7. 傳送每日模擬交易摘要到 Telegram
1. 在 Telegram 的 `@BotFather` 建立私人 Bot，並在 Bot 對話中按「Start」。
2. 將 `TELEGRAM_BOT_TOKEN` 與自己的 `TELEGRAM_CHAT_ID` 放在 VM 使用者家目錄的私密設定檔 `~/.config/binance-ai-swing-trader/telegram.env`，並將檔案權限設為 `600`。不要把 Bot Token 貼到聊天或提交到 Git。
3. 確認 VM 的 `telegram.env` 設定完成後，可手動執行 `python3 telegram_report.py` 測試；程式會傳送當日 UTC 成交摘要。
4. 可使用 cron 每日執行 `python3 telegram_report.py`。例如 UTC 每日 00:05：
   `5 0 * * * cd /path/to/binance-ai-swing-trader && /usr/bin/python3 telegram_report.py`
   摘要列出可用現金與當日已實現損益；若仍有持倉，現金不含持倉市值。

### 8. 手機模擬交易控制台

`dashboard.py` 提供手機友善的私有網頁，可查看輪動機器人狀態、持倉與止損／目標、最近交易與執行輸出，並可暫停／恢復新進場或啟停**模擬**輪動程序。它不提供實盤下單或策略參數修改。

暫停新進場不會停止現有持倉的出場管理；停止整個程序則會中斷持倉監控。啟動按鈕使用固定的 `rotate --mode active` 模擬命令。控制台會拒絕重複啟動已由 CLI 執行的輪動程序。

安全要求：

- 控制台只綁定 `127.0.0.1`，不可直接公開 VM 埠，也不可使用 Tailscale Funnel。
- 從手機透過 Tailscale 私有網路與 Tailscale Serve 的 HTTPS 網址存取；手機和 VM 必須登入同一個 Tailnet。
- 另設至少 16 字元控制台密碼，存在 `~/.config/binance-ai-swing-trader/dashboard.env`，檔案權限設為 `600`。不要將密碼或 API 金鑰提交至 Git。
- 若 VM 上已經有手動啟動的輪動程序，先安全停止舊程序，再由控制台啟動新版；不可同時跑兩個輪動程序。

在 VM 設定私密密碼檔（密碼不要貼到聊天或 Git）：

```bash
install -d -m 700 ~/.config/binance-ai-swing-trader
nano ~/.config/binance-ai-swing-trader/dashboard.env
chmod 600 ~/.config/binance-ai-swing-trader/dashboard.env
```

檔案內容只需一行 `DASHBOARD_PASSWORD=` 後接一組至少 16 字元的密碼。設定好後，可在專案目錄直接啟動控制台：

```bash
python3 dashboard.py
```

若要讓控制台在 VM 登出後繼續執行，可安裝範例 user service：

```bash
mkdir -p ~/.config/systemd/user
cp deploy/binance-ai-dashboard.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now binance-ai-dashboard.service
```

若要在 VM 登出後或重新開機後仍執行 user service，管理者需為該 Linux 帳號啟用 linger。另一個 VM 終端機將本機 8765 埠透過 Tailscale Serve 提供給 Tailnet：

```bash
tailscale serve --bg 8765
```

使用 Tailscale 顯示的 HTTPS 網址在手機瀏覽器開啟。Tailscale Serve 需在 Tailnet 啟用 HTTPS 憑證；請勿改用公開 Funnel。停止該 systemd service 會一併停止它啟動的模擬機器人；日常操作請優先使用網頁按鈕。

---

## 🔑 幣安 API 設定與安全建議

### 1. 建立 `.env` 檔案
將 `.env.example` 複製為 `.env`：
```bash
cp .env.example .env
```
並填入您的 API 資訊：
```ini
BINANCE_API_KEY=你的幣安API_Key
BINANCE_API_SECRET=你的幣安API_Secret
USE_TESTNET=true
```

### 2. 強烈建議：先在測試網 (Testnet) 運行
幣安提供完全免費的現貨測試網：
1. 前往 [幣安測試網 (Binance Vision Testnet)](https://testnet.binance.vision/)
2. 登入 GitHub 即可免費領取虛擬 USDT 測試資產與專屬 API Key。
3. 將金鑰填入 `.env`，並確保 `USE_TESTNET=true`。

### 3. 實盤帳戶安全三大黃金法則：
1. **千萬不要開啟「提現 (Withdrawal)」權限**：量化交易程式只需要「讀取 (Read)」與「現貨交易 (Spot Trading)」權限。
2. **綁定 IP 白名單**：在幣安後台設定只允許您的電腦或專用 VPS IP 進行 API 請求。
3. **資金隔離**：切勿將所有身家放在同一個交易帳戶中，僅放入計劃用於波段量化的資金。

