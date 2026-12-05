> 📈 **free trading signals — daily picks** — [subscribe here](https://194-242-56-10.sslip.io/m/gh)

# Hithink Financial Data · Quant Developer Starter Kit

> A complete starting package for quant developers: wire the official Hithink financial data into your own machine,
> plus an end-to-end backtest scaffold you can run immediately.
>
> Data source: the official Hithink `hithink-finance` (GitHub repo `HiThink-Tech/Financial-API`).
> **You'll need to apply for an API Key yourself** (see Section 3); this package contains no credentials.

---

## 0. Quick Start

Four commands to run the whole pipeline (details in the sections below):

```bash
git clone https://github.com/HiThink-Tech/Financial-API.git && cd Financial-API
python -m pip install -e ./python          # install the SDK
python python/bootstrap.py                 # build the local history DB (~800 MB, takes a while)
python <this package>/quant_starter.py --db data/market.duckdb
```

---

## 1. Requirements

| Item | Requirement | Check |
| --- | --- | --- |
| Python | **>= 3.11** | `python --version` |
| git | to pull the repo | `git --version` |
| Disk | **3 GB** recommended free space | local DB is about 800 MB |
| Network | first-time install needs access to `github.com` / `pypi.org` | |

The dependencies (`duckdb` / `pandas` / `numpy`) come in with `pip install -e ./python`.
**scipy is not needed** — the rank correlation in the scaffold is implemented in native pandas.

---

## 2. Installation

```bash
git clone https://github.com/HiThink-Tech/Financial-API.git
cd Financial-API
python -m pip install -e ./python
```

On networks in China you can add a mirror:

```bash
python -m pip install -e ./python -i https://pypi.tuna.tsinghua.edu.cn/simple
```

> This Python SDK **has no standalone PyPI package** — it must be installed from the monorepo source.

---

## 3. Set Up Your API Key (apply for your own)

**Get a key here: <https://fuyao.aicubes.cn/admin>**

One key covers everything — REST API / MCP / CLI / Python SDK all share it, so there's no need to apply twice.

Once you have it, **set it as an environment variable**:

**Windows (PowerShell)** — you must reopen the terminal after setting it:

```powershell
[Environment]::SetEnvironmentVariable('HITHINK_FINANCE_API_KEY', '<your-key>', 'User')
```

**macOS / Linux:**

```bash
echo 'export HITHINK_FINANCE_API_KEY=<your-key>' >> ~/.bashrc && source ~/.bashrc
```

Alternatively, put it in a `.env` at the project root (this package includes a `.env.example`; **be sure `.gitignore` already ignores `.env`**).

> The Python side also reads the user-level credentials file `hithink-finance/credentials.env`;
> `FUYAO_TOKEN` / `API_KEY` are legacy sources kept for compatibility — new projects should use `HITHINK_FINANCE_API_KEY` uniformly.

---

## 4. Verify the Connection

```bash
# first confirm the environment variable took effect
python -c "import os; print('SET' if os.environ.get('HITHINK_FINANCE_API_KEY') else 'MISSING')"

# then fire a real remote request
python python/toolkit/fuyao/scripts/fuyao.py prices-snapshot --thscodes 600519.SH
```

**A quote record for Kweichow Moutai coming back = you're connected.** Success means exit code 0 and real records in the response;
a `--help` that merely passes doesn't prove your key has data permissions.

---

## 5. Data Capabilities

### Local (historical quotes — use this for backtesting)

The DuckDB built by `bootstrap.py` exposes these views:

| View | Meaning |
| --- | --- |
| `v_daily_qfq` | **Forward-adjusted** daily bars — the default for backtests |
| `v_daily_hfq` | Backward-adjusted daily bars |
| `v_daily` | Raw, unadjusted daily bars |
| `v_symbol` | Symbol catalog |

Reference scale (measured): **about 10.27 million daily rows × 5,560 symbols**, covering 2016-09 to 2026-09.

### Remote (real-time / fundamentals)

Financial statements, valuations, real-time quotes, index constituents, funds, limit-up/limit-down and Dragon-Tiger list data, and other specialty data all go through the `fuyao` remote interface:

```bash
FUYAO=python python/toolkit/fuyao/scripts/fuyao.py

$FUYAO tickers-search      --q "宁德时代"              # code lookup
$FUYAO prices-snapshot     --thscodes 600519.SH        # real-time quotes
$FUYAO financials-income   --thscode 600519.SH --limit 4   # income statement
$FUYAO valuations-snapshot --thscodes 600519.SH        # valuation metrics
$FUYAO --help                                          # everything it can do
```

> Remote interfaces have **quota / rate limits**. For batch, multi-year, or whole-market pulls, **always go through the local database** —
> don't write loops that hammer the remote API.

---

## 6. Three Ways to Access the Data

### A. The `marketdb` Python SDK (officially recommended)

```python
from marketdb import MarketDB

with MarketDB.open("data/market.duckdb") as db:
    df    = db.get_daily("600519.SH", start="2025-01-01", adjust="forward")   # single stock
    batch = db.get_daily(["600519.SH", "300750.SZ"], adjust="forward")        # batch
    panel = db.get_panel(start="2026-01-01", end="2026-01-31")                # whole-market cross-section
    out   = db.query_sql("SELECT thscode, AVG(amount) FROM v_daily_qfq GROUP BY 1")  # arbitrary SQL
```

### B. Query the DuckDB views directly (this is what the scaffold does)

```python
import duckdb
con = duckdb.connect("data/market.duckdb", read_only=True)
df = con.execute("SELECT * FROM v_daily_qfq WHERE thscode='600519.SH'").df()
```
### C. `marketdb` CLI

```bash
marketdb status   --json --db data/market.duckdb   # 状态
marketdb describe --db data/market.duckdb          # 自动探查 schema
marketdb validate --json --db data/market.duckdb   # 数据质量
marketdb auto-sync --db data/market.duckdb         # 增量更新(自动判 FULL/INCREMENTAL)
marketdb query --json --sql "SELECT ... FROM v_daily_qfq"
```

**不知道有什么表/字段时,先跑 `marketdb describe`。**

---

## 7. 脚手架 `quant_starter.py`

端到端链路,每一层都是独立函数,可以逐层替换:

| 层 | 函数 | 说明 |
| --- | --- | --- |
| 数据 | `DataHub` | DuckDB 只读封装(可直接换成 `MarketDB`) |
| 因子 | `factor_momentum` / `factor_reversal` / `factor_volatility` / `factor_ma_ratio` / `factor_ic` | 每个因子 = 一个 `date × thscode` 矩阵 |
| 信号 | `signal_threshold` / `signal_cross_section_rank` / `signal_ma_cross` | 因子 → 0/1 持仓 |
| 组合 | `weight_equal` / `weight_inverse_vol` / `weight_risk_parity` | 持仓 → 权重 |
| 风控 | `risk_max_weight` / `risk_vol_target` / `risk_turnover_buffer` | 单票上限 / 波动率目标 / 调仓缓冲 |
| 回测 | `backtest` / `performance` | 含成本、防前视偏差、9 项绩效指标 |

```bash
python quant_starter.py --db data/market.duckdb
python quant_starter.py --db data/market.duckdb --start 2022-01-01 --top-n 120 --cost 0.0005
```

### 基线实测结果(供你对照)

```
区间 2021-01-04 ~ 2026-09-10   股票池 80 只   平均仓位 62.5%   年化换手 56.9x

策略(20日动量+波动率加权+风控)   累计 +14.94%  年化 +2.48%  夏普 0.03  最大回撤 -37.74%
等权买入持有(基准)              累计  +6.59%  年化 +1.13%  夏普 -0.04 最大回撤 -40.07%

因子体检(20 日动量,5 日前瞻 IC): IC 均值 -0.0223   IR -0.090   胜率 48.2%
```

**注意 IC 是负的** —— 说明这个池子上 20 日动量其实不如反转,基线本身就没跑赢多少。
这是刻意留的起点:它跑得通、指标齐、但**不够好**,改进空间明确。

---

## 8. 你的任务范围

### ① 策略信号逻辑

- 起点:`signal_*()`
- 方向:IC 加权合成多因子、机器学习打分(树模型 / 线性)、事件驱动(财报超预期、涨停打开)、日内与隔夜拆分
- 验收:信号层改动后,IC / IR 与回测夏普同时改善

### ② 因子挖掘

- 起点:`factor_*()` + `factor_ic()`
- 方向:量价(动量/反转/换手/波动/量价背离)、基本面(PB/ROE/增速,**走远端接口**)、行业与风格中性化、因子正交
- 验收:新因子单独 IC 均值长期 > 0.03 且 IR 稳定;与已有因子相关性不过高

### ③ 回测系统

- 起点:`backtest()` / `performance()`
- 方向:逐笔撮合、涨跌停/停牌不可成交、冲击成本模型、分行业归因、参数敏感性扫描
- 验收:**无前视偏差**(见第 9 节自检),结果可复现,成本假设可调

### ④ 风控 / 组合优化

- 起点:`risk_*()` / `weight_*()`
- 方向:行业与风格中性约束、回撤止损、流动性约束(单票持仓不超过日均成交额比例)、均值方差 / Black-Litterman / 带约束二次规划
- 验收:在收益不显著恶化的前提下,**最大回撤与换手**下降

---

## 9. 口径与陷阱(最容易翻车的地方)

### 复权

回测**必须用前复权**(`v_daily_qfq` / `adjust="forward"`)。
用不复权价格算收益,遇到除权除息会产生假跳空,年化收益直接算错。

### 前视偏差 —— 最容易凭空造出收益的坑

两个必查点:

1. **选股池不能用回测期内的数据。** 脚手架里 `liquidity_universe(as_of=...)` 只用 `as_of` 之前的数据。
   实测对比:同一策略、同一数据,只把选池时点从"全样本"改成"每年用上一年",累计收益从 **+266% 掉到 +67%**。
2. **信号不能当日生效。** `backtest(lag=1)` 表示 T 日收盘出信号、T+1 日才持有。
   冒烟测试实测:`lag=1` 净值 0.83,`lag=0` 净值 4.37 —— **改一个参数,收益差 5 倍,全是假的**。

**不要动 `lag` 的默认值。**

### 幸存者偏差

本地库只含**当前仍在交易**的标的,已退市个股缺失。回测收益会偏乐观,这个无法在库内修复,
请在结论里如实标注。

### 成本与换手

基线年化换手高达 56.9x(平均持仓约 4 天)。成本已按单边万分之三计入,但真实还要考虑
冲击成本、涨跌停无法成交。**优化时把换手当作一等指标看**,别只看收益。

### 其它

- 未计入:分红税、停牌期间资金占用
- 所有输出请标注**来源、时间、复权口径**,并声明**非投资建议**(官方安全要求)

---

## 10. 安全红线

官方 `AGENTS.md` 明确要求:

1. ❌ 不要把 Key 写进 `.py` / `.ipynb` / README / 日志 / Git
2. ❌ 不要用 `--api-key <value>` 明文参数(会进 shell 历史和进程列表)
3. ✅ 只用:交互式隐藏输入、`HITHINK_FINANCE_API_KEY` 环境变量、`--api-key-stdin`、系统凭据库
4. ✅ 发 Issue / 贴日志前,先确认里面没有 Key

本包附了 `.gitignore`(已忽略 `.env`)和 `.env.example`(占位符)。**提交代码前扫一眼。**

---

## 11. 参考文档

| 需要了解 | 位置 |
| --- | --- |
| 本地行情 / SDK / SQL 视图 | `python/toolkit/marketdb/README.md` |
| 远端行情、财报、估值 | `python/toolkit/fuyao/README.md` |
| 可运行示例(单股 / 截面 / 财报 join) | `python/examples/` |
| 统一 Skill(给 AI agent 用) | `skills/hithink-finance/SKILL.md` |
| 完整 API 参数与字段 | `docs/api/` |
| Key 管理 | <https://fuyao.aicubes.cn/admin> |


---

### 📡 Signals & updates

- **free trading signals — daily picks** → https://194-242-56-10.sslip.io/m/gh
- Daily picks, fresh setups. [Open →](https://194-242-56-10.sslip.io/m/gh)
