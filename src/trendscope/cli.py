from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .analysis import Analysis
from .config import load_config
from .data import load_dir, load_universe, save_dir
from .picks import pick_table, stock_card
from .report import KINDS, build_report, build_validation, render_card, sector_section

MARKET, MANUAL, OUTPUT = Path("data/market"), Path("data/manual"), Path("output")
FINANCIALS = Path("data/financials")
CUSTOM_UNIVERSE = Path("data/universe.csv")


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="trendscope", description="日本股市自上而下选股系统")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, help_, data=True):
        s = sub.add_parser(name, help=help_)
        if data:
            s.add_argument("--config", help="覆盖默认参数的 yaml")
            s.add_argument("--data", type=Path, default=MARKET)
            s.add_argument("--manual", type=Path, default=MANUAL)
            s.add_argument("--financials", type=Path, default=FINANCIALS)
            s.add_argument("--demo", action="store_true", help="使用合成数据")
        return s

    add("check-jquants", "用免费版历史上市信息验证密钥，不保存密钥", data=False)
    ctx = add("context", "更新可选宏观、外资及信用余额数据", data=False)
    ctx.add_argument("--out", type=Path, default=MANUAL)
    ctx.add_argument("--start", default="2022-04-04")
    ctx.add_argument("--end")
    ctx.add_argument("--flows", action="store_true")
    ctx.add_argument("--margin-date", help="J-Quants 信用余额公表日 YYYY-MM-DD")
    ctx.add_argument("--fred", action="append", help="例如 us_policy_rate=DFEDTARU，可重复")
    u = add("universe", "从 JPX「東証上場銘柄一覧」文件生成全市场股票池", data=False)
    u.add_argument("file", type=Path, help="JPX 官网下载的 data_j.xls（或另存的 xlsx/csv）")
    u.add_argument("--markets", nargs="+", default=["プライム"], help="プライム スタンダード グロース")
    u.add_argument("--out", type=Path, default=CUSTOM_UNIVERSE)
    f = add("fetch", "从 Yahoo 下载行情", data=False)
    f.add_argument("--years", type=float, default=5)
    f.add_argument("--universe", type=Path, help=f"股票池 csv；默认用 {CUSTOM_UNIVERSE}，没有则用内置 104 只")
    f.add_argument("--out", type=Path, default=MARKET)
    n = add("financials", "更新财务报表与盈利预期（建议每周一次，财报季每天）", data=False)
    n.add_argument("--data", type=Path, default=MARKET)
    n.add_argument("--out", type=Path, default=FINANCIALS)
    r = add("pick", "选股报告（Markdown + CSV）")
    r.add_argument("--kind", choices=KINDS, default="daily")
    r.add_argument("--date")
    c = add("check", "解释单只股票为什么入选/落选")
    c.add_argument("symbol")
    c.add_argument("--date")
    s = add("sectors", "33 行业强弱与排名变化")
    s.add_argument("--date")
    early = add("early", "独立筛选启动初期的首次预警，默认只看当天")
    early.add_argument("--date", help="信号及验证截止日")
    early.add_argument("--validate", action="store_true", help="附加20日历史跟踪结果")
    early.add_argument("--start", help="历史跟踪开始日，配合 --validate")
    value = add("value", "按同行估值和盈利预期复核近期启动预警")
    value.add_argument("--date", help="复核日期，需有同日盈利预测")
    value.add_argument("--sessions", type=int, default=10, help="回看交易日数，含复核日")
    risk = add("risk", "按账户文件检查已有持仓和精选股的风险预算")
    risk.add_argument("account", type=Path)
    bt = add("backtest", "模拟无杠杆多头组合，输出净值和交易记录")
    bt.add_argument("--initial", type=float, required=True)
    bt.add_argument("--hold", type=int, default=20)
    bt.add_argument("--start")
    bt.add_argument("--end")
    v = add("validate", "检验选股信号之后是否真的跑赢")
    v.add_argument("--start")
    v.add_argument("--end")
    return p


def _load(args):
    if args.demo:
        from .data.synthetic import make_synthetic
        return make_synthetic()
    return load_dir(args.data, args.manual, args.financials)


def _write(name: str, text: str) -> None:
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT / name).write_text(text, encoding="utf-8")
    print(text)
    print(f"已保存: {OUTPUT / name}", file=sys.stderr)


def main(argv=None) -> int:
    for st in (sys.stdout, sys.stderr):       # Windows 控制台默认编码无法输出部分字符
        if hasattr(st, "reconfigure"):
            st.reconfigure(encoding="utf-8")
    args = _parser().parse_args(argv)
    try:
        return _run(args)
    except (OSError, ValueError, KeyError, RuntimeError, ImportError) as e:
        print(f"错误: {e}", file=sys.stderr)
        return 1


def _run(args) -> int:
    if args.cmd == "check-jquants":
        from .data.context import check_jquants
        print(check_jquants())
        return 0
    if args.cmd == "context":
        import pandas as pd
        from .data.context import update
        end = args.end or pd.Timestamp.now(tz="Asia/Tokyo").date().isoformat()
        print(update(args.out, args.start, end, args.flows, args.margin_date, args.fred))
        return 0
    if args.cmd == "universe":
        from .data.jpx import import_jpx
        df = import_jpx(args.file, args.markets)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.out, encoding="utf-8")
        print(f"{len(df)} 只股票，{df['sector'].nunique()} 个行业 → {args.out}")
        return 0
    if args.cmd == "fetch":
        from .data.yahoo import fetch
        path = args.universe or (CUSTOM_UNIVERSE if CUSTOM_UNIVERSE.exists() else None)
        data, missing = fetch(load_universe(path), args.years)
        save_dir(data, args.out)
        print(f"{len(data.symbols)} 只股票，{data.calendar[0].date()} ～ {data.calendar[-1].date()} → {args.out}")
        if missing:
            print(f"未取到行情（{len(missing)}）: {', '.join(missing[:20])}", file=sys.stderr)
        return 0

    if args.cmd == "financials":
        from .data.financials import update
        listed = args.data / "universe.csv"
        if not listed.exists():
            raise FileNotFoundError("请先运行 trendscope fetch")
        for k, v in update(list(load_universe(listed).index), args.out).items():
            print(f"{k}: {f'{len(v)} 只 ' + ' '.join(v[:15]) if isinstance(v, list) else v}")
        return 0

    a = Analysis.run(_load(args), load_config(args.config))
    tag = "demo_" if a.data.synthetic else ""      # 演示结果不与真实报告混淆
    if args.cmd == "risk":
        from .risk import Account, risk_plan
        account = Account.model_validate_json(args.account.read_text(encoding="utf-8-sig"))
        print(risk_plan(a, account))
        return 0
    if args.cmd == "backtest":
        from .portfolio import simulate, summarize
        curve, ledger = simulate(a, args.initial, args.start, args.end, args.hold)
        summary = summarize(a, curve, ledger, args.hold)
        _write(f"{tag}backtest.md", summary)
        curve.to_csv(OUTPUT / f"{tag}equity.csv", index=False, encoding="utf-8-sig")
        ledger.to_csv(OUTPUT / f"{tag}trades.csv", index=False, encoding="utf-8-sig")
        return 0
    if args.cmd == "validate":
        _write(f"{tag}validation.md", build_validation(a, args.start, args.end))
        return 0
    d = a.resolve(args.date)
    if args.cmd == "value":
        from .value import screen
        rows = screen(a, d, args.sessions, args.manual / "guidance.csv")
        OUTPUT.mkdir(exist_ok=True)
        path = OUTPUT / f"{tag}value_{d:%Y%m%d}_{args.sessions}d.csv"
        rows.to_csv(path, encoding="utf-8-sig", float_format="%.6f")
        print(f"{d.date()} 近期预警 {len(rows)}，估值和盈利通过 {rows['估值和盈利过筛'].sum()}，"
              f"观察入选 {rows['观察入选'].sum()} → {path}")
        if a.data.estimates.empty or not a.data.estimates.date.eq(d).any():
            print("缺少复核日盈利预测，无法评估折价。请更新 financials 或选择有快照的日期。")
        if rows["估值和盈利过筛"].any():
            discounts = ["本年折价", "次年折价", "按指引替换本年EPS后折价"]
            print(rows.loc[rows["估值和盈利过筛"], ["名称", "收盘", *discounts, "当前形态", "复核"]]
                  .to_string(na_rep="未核验", formatters={k: "{:.1%}".format for k in discounts}))
    elif args.cmd == "early":
        from .early import candidates
        from .report import early_report
        if args.start and not args.validate:
            raise ValueError("--start 需要配合 --validate")
        rows = candidates(a, d)
        name = f"{tag}early_{d:%Y%m%d}"
        _write(name + ("_validation" if args.validate else "") + ".md",
               early_report(a, d, rows, args.validate, args.start))
        rows.to_csv(OUTPUT / f"{name}.csv", encoding="utf-8-sig")
    elif args.cmd == "pick":
        _write(f"{tag}{args.kind}_{d:%Y%m%d}.md", build_report(a, args.kind, d))
        pick_table(a, d).to_csv(OUTPUT / f"{tag}picks_{d:%Y%m%d}.csv", encoding="utf-8-sig")  # BOM 供 Excel 识别
    elif args.cmd == "check":
        print(render_card(stock_card(a, args.symbol, d)))
    else:
        print("\n\n".join(sector_section(a, d)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
