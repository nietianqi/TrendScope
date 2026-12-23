"""选股日报 / 周报 / 月报 / 验证报告（Markdown）。"""
from __future__ import annotations

import pandas as pd

from .analysis import Analysis
from .data import Panel
from .early import candidates, evaluate
from .indicators import ret
from .macro import cycle_at
from .picks import historical_shortlist, StockCard, concentration, pick_table, shortlist, stock_card
from .regime import rally_quality
from .screener import EARLY, FOCUS, WATCH
from .trend import STAGE_INFO, Stage, compute_trend
from .validation import Validator, item_diagnostics, score_forward_returns

KINDS = ("daily", "weekly", "monthly")
TITLES = {"daily": "选股日报", "weekly": "选股周报", "monthly": "选股月报"}
PCT = lambda x: "—" if pd.isna(x) else f"{x:+.1%}"
NAMES = {"sp500": "标普500", "nasdaq": "纳斯达克", "sox": "费城半导体", "vix": "VIX", "us10y": "美国10年债(%)",
         "usdjpy": "USD/JPY", "oil": "原油", "copper": "铜", "gold": "黄金", "nikkei225": "日经225",
         "nikkei_vi": "日经VI"}


def md_table(df: pd.DataFrame, fmt: dict | None = None, index: str | None = None) -> str:
    if df.empty:
        return "_无_"
    d = df.copy()
    for c, f in (fmt or {}).items():
        if c in d:
            d[c] = [f(v) for v in d[c]]
    d = d.astype(object).where(d.notna(), "—")
    if index is not None:
        d.insert(0, index, d.index)
    esc = lambda v: str(v).replace("|", "\\|")
    rows = ["| " + " | ".join(map(esc, d.columns)) + " |", "|" + "---|" * len(d.columns)]
    rows += ["| " + " | ".join(esc(v) for v in r) + " |" for r in d.itertuples(index=False)]
    return "\n".join(rows)


def early_section(a, rows):
    cfg = a.config.early
    fmt = {c: (lambda x: "—" if pd.isna(x) else f"{x:+.2%}")
           for c in ("1日涨幅", "5日涨幅", "20日涨幅", "60日涨幅", "EPS修正", "距20日低收")}
    fmt.update({"收盘": lambda x: f"{x:,.2f}", "量比": lambda x: f"{x:.2f}",
                "前10日高点": lambda x: f"{x:,.2f}", "MA20": lambda x: f"{x:,.2f}",
                "行业过筛": lambda x: "是" if x else "否"})
    return [f"## 启动初期预警（新增 {len(rows)} 只）",
            f"只观察。近 {cfg.cooldown} 日不重复提醒，排除同期或当日已进入重点的股票。"
            f"1、5、20、60 日涨幅上限依次为 {cfg.max_day:.0%}、{cfg.max_5d:.0%}、"
            f"{cfg.max_20d:.0%}、{cfg.max_60d:.0%}。",
            f"临近突破关注前 10 日高点。初次放量突破要求收盘越过该高点，量比至少 {cfg.min_volume_ratio:g} 倍。"
            "跌回 MA20 下方时重新评估。行业、基本面与市场准入单独核对。",
            md_table(rows.drop(columns=["日期", "状态"]), fmt, "代码") if len(rows) else "当日无新增预警。"]


def early_report(a, d, rows, validate=False, start=None):
    label = "合成数据演示 · " if a.data.synthetic else ""
    out = [f"# {label}启动初期观察 · {d.date()}",
           f"大势 {a.regime.score.at[d]:.0f} 分。{a.market_block.at[d] or '市场初筛通过'}。预警不产生订单。"]
    out += early_section(a, rows)
    if validate:
        stats = evaluate(a, end=d, start=start)
        out += [f"## 20 日历史跟踪 · {start or '预热后'} 至 {d.date()}",
                "转为重点指随后 20 个交易日内首次达到原策略重点条件，含市场准入。中位天数只统计成功转换的预警。"
                "从次日开盘到第 21 个交易日开盘计算收益，缺少有效成交的样本不计收益。"
                "超额先减同日流动性股票池均值，再按预警日等权平均。未扣成本，存在幸存者偏差，样本有重叠。",
                md_table(stats, {"转为重点比例": PCT, "期末亏损比例": PCT,
                                 "日均分组超额": lambda x: "—" if pd.isna(x) else f"{x:+.2%}"})]
    return "\n\n".join(out) + "\n"


def build_report(a: Analysis, kind: str = "daily", date=None) -> str:
    if kind not in KINDS:
        raise ValueError(f"未知报告类型 {kind}")
    d = a.resolve(date)
    out = [f"# {TITLES[kind]} · 数据截至 {d.date()} 收盘"]
    if a.config.fundamental.availability == "estimated":
        out.append("> ⚠️ 使用估计财报日期，历史结果可能包含事后信息。")
    if a.data.synthetic:
        out.append("> ⚠️ **合成数据演示**，不对应任何真实行情。")
    q = a.data.issues
    if len(q):
        recent = q[(q["date"] <= d) & (q["date"] > d - pd.Timedelta(days=90))]
        out += [f"> 数据提示：{r.date.date()} {r.issue}" for r in recent.itertuples()]
    n = {"daily": 1, "weekly": 5, "monthly": 21}[kind]
    if kind == "daily":
        out += _regime(a, d) + early_section(a, candidates(a, d))
        out += _picks(a, d) + _pool_changes(a, d, n) + _internals(a, d) + _sectors(a, d)
        out += _external(a, d, n) + _falsify(a, d)
    else:
        out += _regime(a, d) + _changes(a, d, n) + _rotation(a, d) + _picks(a, d, cards=0) + _pool_changes(a, d, n)
        out += _breadth_trend(a, d) + _external(a, d, n) + _falsify(a, d)
        if kind == "monthly":
            out += _cycle(a, d)
    return "\n\n".join(out) + "\n"


def _regime(a, d):
    r = a.regime
    out = ["## 市场环境",
           f"**评分 {r.score.at[d]:.0f} / 100 · {r.band.at[d]}** · {r.state.at[d]} · 风险状态：{r.risk_state.at[d]} · "
           f"文档参考仓位上限 {r.cap.at[d]:.0%}"]
    style = next(b.style for b in r.cfg.bands if b.name == r.band.at[d])
    out.append(f"思路：{style}")
    block = a.market_block.at[d]
    out.append(f"**仅观察 · {block}**" if block else "**允许进入个股初筛，仍需核对持仓和账户风险。**")
    missing = r.table(d).loc[r.items.loc[d].isna(), "判断条件"].tolist()
    if missing:
        out.append("缺失指标：" + "、".join(missing) + f"。当前可得满分 {100*r.coverage.at[d]:.0f}。")
    if r.coverage.at[d] < 1:
        how = "缺失项按 0 分计，评分偏保守" if r.cfg.missing == "conservative" else "已按可得满分折算"
        out.append(f"> 数据覆盖 {r.coverage.at[d]:.0%}，{how}。" + ("" if r.reliable(d) else " **覆盖不足，评分不可靠。**"))
    out.append(md_table(r.table(d)))
    if "foreign_net_buy" in a.data.flows:
        flow = a.data.flows.loc[:d, "foreign_net_buy"].dropna()
        if len(flow) and pd.notna(r.items.at[d, "foreign_net_buying"]):
            out.append(f"外资近四周净买入 {flow.tail(4).sum()/1e8:+,.1f} 亿日元（可用日 {flow.index[-1].date()}）。")
    if {"margin_long", "margin_short"} <= set(a.data.flows):
        margin = a.data.flows.loc[:d, ["margin_long", "margin_short"]].dropna()
        if len(margin):
            long, short = margin.iloc[-1]
            ratio = f"{long / short:.2f} 倍" if short > 0 else "未知"
            out.append(f"信用余额（可用日 {margin.index[-1].date()}）买残 {long:,.0f} 股，卖残 {short:,.0f} 股，信用倍率 {ratio}。")
    return out


def _external(a, d, n=1):
    rows = {}
    for tbl in ("overseas", "domestic"):
        for c in getattr(a.data, tbl).columns:
            s = a.data.aligned(tbl, c)
            chg = s.diff(n).at[d] if c == "us10y" else ret(s, n).at[d]
            rows[NAMES.get(c, c)] = {"最新": "—" if pd.isna(s.at[d]) else f"{s.at[d]:,.2f}",
                                     f"{n}日变化": ("—" if pd.isna(chg) else f"{chg:+.2f}pp" if c == "us10y" else PCT(chg))}
    return [f"## 外部与指数环境（{n} 日）", md_table(pd.DataFrame(rows).T, index="指标")]


def _internals(a, d):
    b, t = a.regime.breadth.loc[d], a.data.topix
    nk = a.data.aligned("domestic", "nikkei225")
    turn = a.data.stocks.turnover.sum(axis=1)
    r_t, r_n = ret(t["close"], 1).at[d], ret(nk, 1).at[d]
    adv = b.advancers / max(b.advancers + b.decliners, 1)
    up = (a.sectors.returns[1].loc[d] > 0).mean()
    chg = (turn / turn.rolling(20).mean().shift(1) - 1).at[d]
    txt = rally_quality(r_t if pd.isna(r_n) else r_n, r_t, adv, up, chg)
    return ["## 市场内部结构",
            f"- 日经225 {PCT(r_n)}，TOPIX {PCT(r_t)}\n- 上涨占比 {adv:.0%}（{b.advancers:.0f} 涨 / {b.decliners:.0f} 跌），"
            f"上涨行业 {up:.0%}\n- 站上 MA20 {b.above_ma20:.0%}，20 日新高 {b.new_highs:.0f} / 新低 {b.new_lows:.0f}\n"
            f"- 成交额较 20 日均值 {PCT(chg)}\n- 判断：**{txt}**\n\n_广度基于股票池，不是全市场统计。_"]


def _changes(a, d, n):
    i = a.data.calendar.get_loc(d)
    if i < n:
        return []
    p = a.data.calendar[i - n]
    s = a.regime.score
    return [f"## 判断变化（对比 {p.date()}）", f"评分 {s.at[p]:.0f} → {s.at[d]:.0f}", md_table(a.regime.flips(d, p))]


def _sectors(a, d, head=None):
    t = a.sectors.table(d)
    n = len(t)
    if head:
        t = t.head(head)
    fmt = {f"{h}日": PCT for h in (1, 5, 20, 60)} | {"成交额变化": PCT, "龙头超额": PCT,
                                                    "站上MA20占比": lambda v: f"{v:.0%}"}
    return [f"## 行业强弱（{'前 ' + str(head) + ' / ' if head else ''}{n}）", md_table(t, fmt, "行业")]


def _rotation(a, d):
    h = a.sectors.rank_history(d)
    return ["## 行业排名变化（近 5 周）", "**上升最快**", md_table(h.head(6), index="行业"),
            "**下降最快**", md_table(h.tail(6).iloc[::-1], index="行业")]


def sector_section(a, d):
    return _sectors(a, d) + _rotation(a, d)


def _breadth_trend(a, d):
    b = a.regime.breadth.loc[:d].iloc[-21::5][["above_ma20", "new_highs", "new_lows"]]
    b.index = b.index.strftime("%m-%d")
    b.columns = ["站上MA20占比", "20日新高", "20日新低"]
    f0 = lambda v: f"{v:.0f}"
    return ["## 市场广度走势", md_table(b, {"站上MA20占比": lambda v: f"{v:.0%}", "20日新高": f0, "20日新低": f0}, "日期")]


_YN = lambda v: "✓" if v else ""
PICK_FMT = {"评分": lambda v: f"{v:.0f}", "收盘": lambda v: f"{v:,.1f}", "失效价": lambda v: f"{v:,.1f}", "RS20": PCT,
            "RS60": PCT, "跑赢行业": PCT, "抗跌": _YN, "悄悄上涨": _YN,
            "改善项": lambda v: "—" if pd.isna(v) else f"{v:.0%}", "预期修正": PCT, "共振": _YN}
TOP = 25
SHORT_COLS = ["开仓初筛", "名称", "行业", "评分", "收盘", "阶段", "RS20", "RS60", "跑赢行业", "抗跌", "悄悄上涨", "在池天数", "买点", "失效价", "基本面",
              "预期修正", "共振"]


def _picks(a, d, cards=5):
    t, best = pick_table(a, d), shortlist(a, d)
    out = [f"## 今日精选（{len(best)}）",
           f"通过开仓初筛 {best['层级'].eq(FOCUS).sum()} 只。买点仅描述技术形态，账户限制另行检查。"]
    out.append(md_table(best[["层级", *SHORT_COLS]], PICK_FMT, "代码"))
    bets, themes = concentration(a, best.index, d)
    if len(best) > 1:
        out.append(f"名单 {len(best)} 只，近 120 日有效独立风险约 **{bets:.1f}** 个。")
    out += [f"> ⚠️ 主题「{k}」占名单 {v:.0%}：表面分散、实际集中。" for k, v in themes.items()
            if v > a.config.screen.theme_warn]
    if cards and len(best):
        out.append("### 入选理由与证伪条件")
        out += [render_card(stock_card(a, s, d)) for s in best.index[:cards]]
    notes = {FOCUS: "四层全部通过，且当日出现买点", WATCH: "已入池，等待买点或市场恢复", EARLY: "行业刚转强、个股刚跑赢，条件尚未齐全"}
    for tier, note in notes.items():
        x = t[t["层级"] == tier]
        out += [f"### {tier}（{len(x)}）— {note}", md_table(x[SHORT_COLS].head(TOP), PICK_FMT, "代码")]
        if len(x) > TOP:
            out.append(f"_仅显示前 {TOP} 只，完整名单见同名日期的 picks CSV。_")
    return out


def render_card(c: StockCard) -> str:
    mark = {True: "✓", False: "✗", None: "？"}
    lines = [f"**{c.symbol} {c.name} → {c.conclusion}**", ""]
    lines += [f"- {mark[s.passed]} {s.question} {s.detail}" for s in c.steps]
    names = {"rs20": "RS20", "rs60": "RS60", "sector": "行业", "near_high": "接近新高"}
    lines += [f"- 量价：{c.volume_price}",
              "- 评分构成（分位）：" + "，".join(f"{names[k]} {v:.0%}" for k, v in c.score_parts.items()),
              "- 证伪条件：" + "；".join(c.invalidation)]
    return "\n".join(lines)


def _pool_changes(a, d, n):
    i = a.data.calendar.get_loc(d)
    if i < n:
        return []
    p = a.data.calendar[i - n]
    new, gone = a.screen.changes(d, p)
    nm = lambda s: f"{s} {a.data.universe.at[s, 'name']}"
    return [f"## 股票池变化（对比 {p.date()}）", f"**新进入（{len(new)}）**：" + ("、".join(map(nm, new)) or "无"),
            f"**移出（{len(gone)}）**：" + ("、".join(f"{nm(s)}（{w}不再满足）" for s, w in gone.items()) or "无")]


def _falsify(a, d):
    """明天出现什么情况需要改变判断：列出 TOPIX 关键均线距离及对应分值。"""
    c, w = a.data.topix["close"].loc[:d], a.config.regime.weights
    rows = []
    for n in (20, 60, 200):
        if len(c) >= n:
            m = c.tail(n).mean()
            verb, sign = ("跌破", -1) if c.iloc[-1] > m else ("站上", 1)
            rows.append({"条件": f"TOPIX {verb} MA{n}", "价位": f"{m:,.1f}", "距离": PCT(m / c.iloc[-1] - 1),
                         "评分影响": f"{sign * w[f'topix_above_ma{n}']:+.0f}"})
    return ["## 证伪条件：什么情况需要改变判断", md_table(pd.DataFrame(rows))]


def _cycle(a, d):
    c = cycle_at(a.data, d)
    t = a.data.topix
    one = Panel(*(t[[f]].set_axis(["TOPIX"], axis=1) for f in ("open", "high", "low", "close", "volume")))
    v = compute_trend(one, a.config.trend)
    st = STAGE_INFO[Stage(v.stage.at[d, "TOPIX"])][0]
    return ["## 周期定位", f"- 经济周期：**{c.name}**（潜在受益：{c.beneficiaries}）\n- 市场周期：**{a.regime.state.at[d]}**，"
            f"TOPIX 处于「{st}」，价格结构为{v.structure.at[d, 'TOPIX']}",
            "## 需要人工回答", "- [ ] 未来三至六个月有哪些重要变化？市场已经反映了多少？\n- [ ] 原来的投资逻辑有没有被证伪？"]


def build_validation(a: Analysis, start=None, end=None) -> str:
    i = a.data.calendar
    lo = max(i[0], pd.Timestamp(start)) if start else i[0]
    hi = min(i[-1], pd.Timestamp(end)) if end else i[-1]
    out = [f"# 选股信号验证 · 区间 {lo.date()} ～ {hi.date()}",
           "入场和退出均须有开盘价和成交量，退出不得晚于区间末日。精选包含观察股，初筛未计账户约束。",
           "财报按首次可见日生效。" if a.config.fundamental.availability == "observed" else
           "⚠️ 使用估计披露日期，可能含事后信息。"]
    if a.data.synthetic:
        out.append("> ⚠️ **合成数据**：只能证明程序跑通，数字没有意义。")
    else:
        out.append("> 股票池由当前仍上市的公司构成，存在**幸存者偏差**；超额收益未扣交易成本；t 值为 Newey-West 调整，|t| < 2 视为没有统计证据。"
                   "同时检验的条件很多，个别 t 值偏高也可能只是运气。")
    p1, n0, n2 = PCT, (lambda v: "—" if pd.isna(v) else f"{v:,.0f}"), (lambda v: "—" if pd.isna(v) else f"{v:.2f}")
    p2 = lambda v: "—" if pd.isna(v) else f"{v:+.2%}"
    f = {"选股日数": n0, "日均只数": lambda v: "—" if pd.isna(v) else f"{v:.1f}", "超额(对股票池)": p2, "超额(对TOPIX)": p2,
         "跑赢比例": lambda v: "—" if pd.isna(v) else f"{v:.1%}", "约独立样本": n0, "t值": n2}

    ics = {}
    best = historical_shortlist(a)
    for h in a.config.validate_.horizons:
        v = Validator(a, h, start, end, best)
        if not len(v.fund_days):
            out.append(f"> {h} 日持有期没有足够的当时可见财报，无法检验基本面分组。")
        ics[f"{h}日"] = v.rank_ic()
        out += [f"## 持有 {h} 日", f"信号日 {v.idx[0].date()} 至 {v.idx[-1].date()}。", "### 逐层漏斗", md_table(v.funnel(), f, "条件"),
                "### 去掉一层", md_table(v.leave_one_out(), f, "条件"),
                "### 评分五分组（Q5 最高）", md_table(v.score_quintiles(), f, "分组"),
                "### 趋势阶段", md_table(v.by_stage(), f, "阶段"),
                "### 基本面（全部流动股票；只用过半股票有财报评级的日期）", md_table(v.by_fundamental(), f, "基本面")]
    ic = pd.DataFrame(ics)
    out += ["## 评分与未来收益的秩相关（IC）", md_table(ic, dict.fromkeys(ic, lambda v: "—" if pd.isna(v) else f"{v:+.3f}"), "因子")]
    diag, dup = item_diagnostics(a, start=start, end=end)
    pc = lambda v: f"{v:.0%}"
    out += ["## 大势评分与 TOPIX 未来 20 日", md_table(score_forward_returns(a, start=start, end=end), {
        "平均收益": p1, "最差": p1, "上涨概率": pc, "天数": n0}, "档位"),
            "### 单项条件", md_table(diag, {"成立天数占比": pc, "成立后": p1, "不成立后": p1, "差值": p1}, "条件"),
            "### 高度重复的条件（相关系数 ≥ 0.6）", md_table(dup, {"相关系数": n2})]
    return "\n\n".join(out) + "\n"
