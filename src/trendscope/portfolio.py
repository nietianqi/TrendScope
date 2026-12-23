"""收盘生成计划，下个交易日开盘模拟。仅做无杠杆、多头、整手组合。"""
from __future__ import annotations

import math
import pandas as pd

from .analysis import Analysis
from .picks import historical_shortlist
from .fundamentals import IMPROVING, WEAKENING
from .risk import Account, Position, budget
from .trend import Stage
from .validation import WARMUP


def simulate(a: Analysis, initial: float, start=None, end=None, hold=20):
    if not math.isfinite(initial) or initial <= 0 or hold < 1:
        raise ValueError("初始资金和最长持有期必须为正")
    cal = a.data.calendar[WARMUP:]
    if start:
        cal = cal[cal >= pd.Timestamp(start)]
    if end:
        cal = cal[cal <= pd.Timestamp(end)]
    if len(cal) < 2:
        raise ValueError("组合回测需要至少两个预热后的交易日")
    p = a.data.stocks
    candidates = (historical_shortlist(a) & a.screen.trigger).loc[cal]
    candidates.loc[a.market_block.loc[cal].ne("")] = False
    cfg = a.config.risk
    fee = a.config.validate_.cost_bps / 10000
    cash = peak = previous = initial
    positions, since, basis, marks, bands = {}, {}, {}, {}, {}
    curve, trades = [], []
    pending, exits = [], {}
    costs = 0.0
    halted = False

    def tradable(sym, day):
        return p.open.at[day, sym] > 0 and p.volume.at[day, sym] > 0

    def sell(sym, price, reason):
        nonlocal cash, costs
        qty = positions.pop(sym).shares
        proceeds = price * qty * (1 - fee)
        cash += proceeds
        costs += price * qty * fee
        trades.append([d, sym, "卖", qty, price, reason, proceeds - basis.pop(sym), bands.pop(sym)])
        since.pop(sym)
        marks.pop(sym)
        exits.pop(sym, None)

    for i, d in enumerate(cal):
        # 前一收盘决定退出，停牌时延至有成交的交易日。
        for sym, reason in list(exits.items()):
            if tradable(sym, d):
                sell(sym, p.open.at[d, sym], reason)

        for sym, qty, stop, limit in pending:
            if not tradable(sym, d):
                continue
            price = p.open.at[d, sym]
            # 只接受失效价和计划收盘价之间的开盘成交，跳空追价会突破预留预算。
            if not stop < price <= limit or price * qty * (1 + fee) > cash:
                continue
            basis[sym] = price * qty * (1 + fee)
            cash -= basis[sym]
            costs += price * qty * fee
            since[sym] = i
            bands[sym] = a.regime.band.at[cal[i-1]]
            positions[sym] = Position(shares=qty, stop=stop)
            marks[sym] = price
            trades.append([d, sym, "买", qty, price, "前日精选", None, bands[sym]])

        stale = False
        for sym, pos in list(positions.items()):
            if not tradable(sym, d):
                stale = True
                continue
            op, low, close = p.open.at[d, sym], p.low.at[d, sym], p.close.at[d, sym]
            if op <= pos.stop or 0 < low <= pos.stop:
                sell(sym, min(op, pos.stop), "止损")
                continue
            if not (close > 0 and low > 0):
                stale = True
                continue
            marks[sym] = close
            if i - since[sym] + 1 >= hold:
                exits[sym] = "到期"
            elif a.trend.stage.at[d, sym] in (Stage.BREAKDOWN, Stage.DOWNTREND):
                exits[sym] = "趋势退出"
            elif not a.screen.layers["sector_ok"].at[d, sym]:
                exits[sym] = "行业转弱"

        gross = sum(marks[s] * pos.shares for s, pos in positions.items())
        nav = cash + gross
        peak = max(peak, nav)
        halted |= nav <= peak * (1 - cfg.max_drawdown)
        if halted or nav <= previous * (1 - cfg.max_day_loss):
            exits.update(dict.fromkeys(positions, "熔断"))
        elif gross > nav * a.regime.cap.at[d] or a.market_block.at[d]:
            exits.update(dict.fromkeys(positions, "市场限制或超仓"))
        curve.append([d, nav, cash, gross, len(positions), nav / peak - 1, costs, stale, halted])
        pending = []
        if not stale and not halted and not exits and candidates.loc[d].any() and i + 1 < len(cal):
            acct = Account(as_of=d.date(), equity=nav, previous=previous, peak=peak, positions=positions)
            b = budget(a, d, acct)
            # 使用与日报相同的精选顺序进行资金预留。
            names = candidates.columns[candidates.loc[d]]
            state = a.fundamentals.state.loc[d, names]
            order = sorted(names, key=lambda s: ({IMPROVING: 0, WEAKENING: 2}.get(state[s], 1),
                                                  -a.screen.score.at[d, s]))
            for sym in order:
                limit = p.close.at[d, sym]
                stop = a.screen.invalid_price.at[d, sym]
                qty, _ = b.size(a, sym, limit, stop, nav - b.gross)
                if qty:
                    pending.append((sym, qty, stop, limit))
        previous = nav

    equity = pd.DataFrame(curve, columns=["日期", "净值", "现金", "持仓市值", "持仓数", "回撤", "累计成本", "沿用旧价", "回撤熔断"])
    proxy = a.data.topix.loc[cal, "close"].to_numpy()
    equity["基准净值"] = initial * proxy / proxy[0]
    ledger = pd.DataFrame(trades, columns=["日期", "代码", "方向", "股数", "成交价", "原因", "已实现盈亏", "信号日环境"])
    return equity, ledger


def summarize(a, curve, ledger, hold):
    realized = ledger["已实现盈亏"].dropna()
    first, last = curve.iloc[0], curve.iloc[-1]
    annual = (last["净值"] / first["净值"]) ** (365.25 / (last["日期"] - first["日期"]).days) - 1
    lines = [f"# 组合模拟 · {first['日期'].date()} 至 {last['日期'].date()}",
             f"最长持有 {hold} 个交易日。收盘计划，次日开盘仅在失效价以上、计划价以内模拟买入。",
             f"期初 {first['净值']:,.0f} 日元，期末 {last['净值']:,.0f} 日元，区间回报 {last['净值']/first['净值']-1:+.2%}",
             f"组合年化 {annual:+.2%}，平均仓位 {(curve['持仓市值']/curve['净值']).mean():.1%}。"
             f"同期 1306 代理全仓持有 {last['基准净值']/first['基准净值']-1:+.2%}（未扣成本，风险敞口不同）。",
             f"最大回撤 {curve['回撤'].min():.2%}，单边成本 {a.config.validate_.cost_bps:g} bp，累计成本 {last['累计成本']:,.0f} 日元",
             f"平仓 {len(realized)} 笔，期末持仓 {last['持仓数']} 只，沿用旧价 {curve['沿用旧价'].sum()} 天"]
    if len(realized):
        lines.append(f"已平仓胜率 {(realized>0).mean():.1%}，每笔平均净盈亏 {realized.mean():+,.0f} 日元")
        lines.append("## 按入场信号日环境统计已平仓交易")
        for band, group in ledger[ledger["方向"] == "卖"].groupby("信号日环境"):
            pnl = group["已实现盈亏"]
            lines.append(f"{band}共 {len(group)} 笔，胜率 {(pnl>0).mean():.1%}，净盈亏 {pnl.sum():+,.0f} 日元。")
    if last["回撤熔断"]:
        lines.append("已触发回撤熔断，此后停止新增。")
    if a.config.fundamental.availability == "estimated":
        lines.append("⚠️ 财报按估计日期生效，可能包含事后信息。")
    if a.data.synthetic:
        lines.insert(1, "**合成演示**")
    lines.append("期末按市值计，不强制平仓。现存股票池有幸存者偏差，复权价格和日线成交假设会影响模拟结果。")
    return "\n\n".join(lines)
