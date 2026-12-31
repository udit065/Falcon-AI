"""The pages. Started by `python -m falcon.dashboard`, which says which database to read.

Everything shown comes from `read` and `views`. The words are for someone who trades but
does not write code.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from datetime import datetime, timedelta

import altair as alt
import pandas as pd
import streamlit as st
from streamlit import config as streamlit_config

from falcon.contracts import Bias, Decision, Signal
from falcon.core.clock import now as clock_now
from falcon.core.config import load_env, secret
from falcon.core.db import make_engine
from falcon.core.safety import LIVE_TRADING, SafetyViolation, assert_paper_only
from falcon.dashboard import look, outside, views
from falcon.dashboard.read import Reader, Scan, made_up
from falcon.global_markets.__main__ import NOTICE  # the credit that the sources ask for
from falcon.learning import Report

DATABASE = "FALCON_DASHBOARD_DATABASE"  # set by the launcher for the demonstration only
BADGE = {
    Decision.BUY_CE: ("green", "▲"), Decision.BUY_PE: ("red", "▼"), Decision.HOLD: ("blue", "■"),
    Decision.EXIT: ("orange", "✕"), Decision.WATCH: ("orange", "◉"),
    Decision.NO_TRADE: ("gray", "–"),
}  # fmt: skip
NUMBERS = {
    "Score": st.column_config.ProgressColumn(
        "Score", min_value=0, max_value=100, format="%.0f",
        help="Ranks the evidence out of 100. It is not a chance of profit.",
    ),
    "Data": st.column_config.NumberColumn(
        "Data %", format="%.0f%%", help="How much of the evidence had usable data."
    ),
    "Strength": st.column_config.ProgressColumn(
        "Strength", min_value=0, max_value=100, format="%.0f"
    ),
    "Why": st.column_config.TextColumn("Why", width="large"),
    **{
        name: st.column_config.NumberColumn(name, format="%.2f")
        for name in (
            "Entry", "Entry up to", "Stop", "Target 1", "From", "To", "Price now", "CE price",
            "PE price", "Price change %", "OI change %", "Volume (x usual)", "Basis %",
            "Rollover %", "Against NIFTY, long %", "Against NIFTY, recent %",
            "Change in quarter", "Average R", "Best R while held",
        )
    },
    **{
        name: st.column_config.NumberColumn(name, format="%,.0f")
        for name in (
            "CE OI", "CE OI today", "CE volume", "PE OI", "PE OI today", "PE volume",
            "Profit or loss", "Already booked", "Effect on the account",
            "Average result, one lot", "Quantity", "Examples", "Past cases",
        )
    },
    **{
        name: st.column_config.NumberColumn(name, format="%.1f")
        for name in (
            "Institutions own %", "Promoters own %", "Promoter shares pledged %",
            "Big deals, net ₹ crore", "Sales growth %", "Profit growth %", "Profit margin %",
            "Share price since %", "Days held",
        )
    },
    **{
        name: st.column_config.NumberColumn(name, format="%.0f%%")
        for name in (
            "Reaches target 1 %", "Reaches target 2 %", "Hits the stop %", "Won %",
            "False signals %",
        )
    },
    **{
        name: st.column_config.TextColumn(name, width="large")
        for name in ("Headline", "What the models say", "Note", "Test")
    },
    "Link": st.column_config.LinkColumn("Link", display_text="Open"),
    "CE IV %": st.column_config.NumberColumn("CE IV %", format="%.1f"),
    "PE IV %": st.column_config.NumberColumn("PE IV %", format="%.1f"),
}  # fmt: skip


@st.cache_resource
def reader() -> Reader:
    return Reader(make_engine(os.environ.get(DATABASE)))


@st.cache_data(ttl=20, show_spinner="Reading the latest scan")
def scan() -> Scan | None:
    return reader().scan() if reader().ready() else None


def demo() -> bool:
    return DATABASE in os.environ


def now() -> datetime:
    """The made-up market stands still just after its scan, so that it can be looked at."""
    found = scan()
    return found.as_of + timedelta(minutes=1) if demo() and found else clock_now()


def theme() -> str:
    return look.LIGHT if st.get_option("theme.base") == look.LIGHT else look.DARK


def theme_button() -> None:
    """The theme belongs to the whole dashboard, which only its owner opens."""
    other = look.LIGHT if theme() == look.DARK else look.DARK
    icon = "☀️" if other == look.LIGHT else "🌙"
    # As wide as its words: in a column they were cut off in a narrow window.
    with st.container(horizontal=True, horizontal_alignment="right"):
        pressed = st.button(
            f"{icon} {other.capitalize()}", key="theme", help=f"Use the {other} theme",
            width="content",
        )  # fmt: skip
    if pressed:
        look.choose(other)
        for name, value in look.options(other).items():
            streamlit_config.set_option(name, value)
        st.rerun()  # The page gets its colours when a run starts.


def table(frame: pd.DataFrame, empty: str, **options):
    if frame.empty:
        st.info(empty)
        return None
    return st.dataframe(
        frame, hide_index=True, width="stretch", placeholder="–",
        column_config={k: v for k, v in NUMBERS.items() if k in frame}, **options,
    )  # fmt: skip


def badge(decision: Decision) -> str:
    colour, icon = BADGE[decision]
    return f":{colour}-badge[{icon} {decision.value}]"


def bullets(lines: Sequence[str], limit: int = 6) -> None:
    lines = [_plain(views.readable(x)) for x in lines]
    st.markdown("\n".join(f"- {x}" for x in lines[:limit]))
    if len(lines) > limit:
        with st.expander(f"{len(lines) - limit} more"):
            st.markdown("\n".join(f"- {x}" for x in lines[limit:]))


def _plain(text: str) -> str:
    """Stored text is shown as it is, never as Markdown."""
    for mark in "\\`*_[]<>$~:#|":
        text = text.replace(mark, f"\\{mark}")
    return text


def nothing(found: Scan, text: str) -> None:
    normal = not views.old_news(s.reasons for s in found.signals)
    why = "That is a normal result." if normal else "But its news was too old, as said above."
    st.info(f"{text} {why}")


def score_note() -> None:
    st.caption("The score ranks the evidence out of 100. It is not a chance of profit.")


# Pages


def overview(found: Scan) -> None:
    st.title("Market overview")
    signals, moment = found.signals, now()
    counts = views.counts(signals)
    buys = counts[Decision.BUY_CE] + counts[Decision.BUY_PE]
    boxes = st.columns(4)
    boxes[0].metric("Stocks scanned", len(signals))
    boxes[1].metric("BUY signals", buys)
    boxes[2].metric("On watch", counts[Decision.WATCH])
    boxes[3].metric("No trade", counts[Decision.NO_TRADE])

    left, right = st.columns(2)
    with left, st.container(border=True):
        st.subheader("Market direction")
        regime = views.market(signals)
        if regime is None:
            st.markdown("**UNKNOWN**")
            st.caption("There is no usable NIFTY data in this scan.")
        else:
            st.markdown(f"**{', '.join(regime.metrics.get('labels') or [regime.bias.value])}**")
            bullets(regime.reasons)
            if regime.warnings:
                with st.expander("What is missing or uncertain"):
                    bullets(regime.warnings, 20)
    with right, st.container(border=True):
        st.subheader("Stock trends")
        lean = views.leaning(signals)
        frame = pd.DataFrame(
            {"Trend": [b.value.capitalize() for b in (Bias.BULLISH, Bias.BEARISH, Bias.NEUTRAL)],
             "Stocks": [lean[b] for b in (Bias.BULLISH, Bias.BEARISH, Bias.NEUTRAL)]}
        )  # fmt: skip
        bars = alt.Chart(frame).encode(
            x=alt.X("Stocks:Q", axis=None),
            y=alt.Y("Trend:N", sort=None, title=None),
            tooltip=["Trend", "Stocks"],
        )
        st.altair_chart(
            (
                bars.mark_bar(color=look.CALL[theme()], size=18, cornerRadiusEnd=4)
                + bars.mark_text(align="left", dx=5, color="gray").encode(text="Stocks:Q")
            ).properties(height=130)
        )
        unread = len(signals) - sum(lean.values())
        if unread:
            st.caption(f"Stocks without usable price data: {unread}.")

    st.subheader("Top of the list")
    top = [s for s in views.ranked(signals) if s.decision is not Decision.NO_TRADE][:5]
    if not top:
        nothing(found, "No stock is worth watching in this scan.")
    for signal in top:
        idea(signal, moment, short=True)
    score_note()


def scanner(found: Scan) -> None:
    st.title("Stock scanner")
    left, right = st.columns([2, 3])
    name = left.text_input("Find a stock", placeholder="Type part of a name").strip().upper()
    kinds = right.pills(
        "Show", ["BUY", "WATCH", "NO TRADE"], selection_mode="multi",
        default=["BUY", "WATCH", "NO TRADE"],
    )  # fmt: skip
    shown = [
        s for s in views.ranked(found.signals)
        if name in s.symbol and any(s.decision.value.startswith(k) for k in kinds)
    ]  # fmt: skip
    st.caption("Click the box at the left of a row to open that stock.")
    event = table(
        views.scanner(shown, now()), "No stock matches.", on_select="rerun",
        selection_mode="single-row", height="content" if len(shown) < 20 else 720,
    )  # fmt: skip
    if event and event.selection.rows:
        st.session_state["stock"] = shown[event.selection.rows[0]].symbol
        st.switch_page(PAGES["stock"])
    score_note()


def idea(signal: Signal, moment: datetime, short: bool = False, opened: bool = False) -> None:
    """One option setup, with the fields of the Telegram alert. `opened`: on its own page."""
    plan = signal.plan
    with st.container(border=True):
        head, button = st.columns([5, 1], vertical_alignment="center")
        option = f" · {plan.contract.strike:g} {plan.contract.kind}" if plan else ""
        head.markdown(f"#### {_plain(signal.symbol)}{option} &nbsp; {badge(signal.decision)}")
        if not opened and button.button("Details", key=f"open-{signal.id}"):
            st.session_state["stock"] = signal.symbol
            st.switch_page(PAGES["stock"])
        if signal.expires_at <= moment:
            st.warning(f"Expired at {views.when(signal.expires_at)}. Do not use these old prices.")
        if plan:
            boxes = st.columns(6)
            for box, (label, value) in zip(
                boxes,
                (
                    ("Entry", f"{plan.entry_low:.2f} – {plan.entry_high:.2f}"),
                    ("Stop", f"{plan.stop_loss:.2f}"), ("Target 1", f"{plan.target1:.2f}"),
                    ("Target 2", f"{plan.target2:.2f}"), ("Target 3", f"{plan.target3:.2f}"),
                    ("Score", f"{signal.score:.0f} / 100"),
                ),
                strict=True,
            ):  # fmt: skip
                box.markdown(f":gray[{label}]  \n**{value}**")
            c = plan.contract
            st.caption(
                f"Option prices in rupees. Expiry {c.expiry:%d %b %Y}, lot size {c.lot_size}, "
                f"one lot costs about {views.rupees(plan.entry * c.lot_size)} and loses about "
                f"{views.rupees((plan.entry - plan.stop_loss) * c.lot_size)} if the stop is hit. "
                f"Hold {plan.expected_holding}."
            )
        if short:
            return
        if signal.decision is Decision.WATCH:
            st.markdown("**Why it is not a BUY yet**")
            bullets(views.missing_for_buy(signal))
        chance = signal.probability
        if chance and chance.calibrated:
            st.markdown(
                f"Chance of target 1: **{chance.target1:.0%}**, "
                f"target 2: **{chance.target2:.0%}**, "
                f"stop: **{chance.stop_loss:.0%}** (from {chance.sample_size} past cases). "
                f"Average result for one lot: **{views.rupees(chance.expected_pnl_per_lot)}**."
            )
        else:
            st.markdown("Chance of reaching the targets: **UNKNOWN**, no tested model yet.")


def best(found: Scan) -> None:
    st.title("Best ideas")
    st.caption(
        "BUY signals come first. **WATCH is not a buy signal**: it is a setup that still "
        "misses something, and the card says what."
    )
    for tab, kind in zip(st.tabs(["CE (price going up)", "PE (price going down)"]), ("CE", "PE"),
                         strict=True):  # fmt: skip
        with tab:
            chosen = views.ideas(found.signals, kind)
            if not chosen:
                nothing(found, f"No {kind} setup passed the checks in this scan.")
            for signal in chosen[:10]:
                idea(signal, now())
            if len(chosen) > 10:
                st.caption(f"{len(chosen) - 10} more are in the scanner.")
    score_note()


def pick(signals: Sequence[Signal]) -> Signal:
    """The stock chosen here, on another page, or else the first in the ranking."""
    names = [s.symbol for s in views.ranked(signals)]
    chosen = st.session_state.get("stock")
    place = names.index(chosen) if chosen in names else 0
    name = st.selectbox("Stock", names, index=place)
    st.session_state["stock"] = name
    return next(s for s in signals if s.symbol == name)


def stock(found: Scan) -> None:
    st.title("Stock details")
    signal = pick(found.signals)
    if signal.plan:
        idea(signal, now(), opened=True)
    else:
        st.markdown(f"### {badge(signal.decision)}")
    left, right = st.columns(2)
    with left:
        st.subheader("Reasons")
        bullets(signal.reasons)
    with right:
        st.subheader("Risks and warnings")
        bullets(views.risks(signal) or ("None recorded.",))
    if signal.invalidation:
        st.subheader("Forget this idea if")
        bullets(signal.invalidation)

    st.subheader("How the score is made")
    table(views.points(signal), "No evidence is stored.")
    st.caption(f"{signal.coverage:.0f} of 100 points had usable data. Missing data adds nothing.")

    prices = reader().prices(signal.symbol, signal.as_of)
    if prices:
        st.subheader("Stock price, last five trading days")
        price_chart(prices)
    past = reader().history(signal.symbol)
    if len(past) > 1:
        with st.expander("Earlier scans of this stock"):
            table(
                pd.DataFrame(
                    [{"Time": views.when(t), "Result": d, "Score": x} for t, d, x in past]
                ), "",
            )  # fmt: skip


def price_chart(prices) -> None:
    blue = look.CALL[theme()]
    # Numbered bars, so that nights and weekends leave no holes.
    frame = pd.DataFrame(
        {"bar": range(len(prices)), "Time": [views.when(p.data_ts) for p in prices],
         "Price": [p.close for p in prices]}
    )  # fmt: skip
    days = {p.start.date(): i for i, p in reversed(list(enumerate(prices)))}
    labels = " : ".join(f"datum.value == {i} ? '{d:%d %b}'" for d, i in days.items()) + " : ''"
    hover = alt.selection_point(fields=["bar"], nearest=True, on="pointermove", empty=False)
    base = alt.Chart(frame).encode(
        x=alt.X("bar:Q", title=None, axis=alt.Axis(
            values=list(days.values()), labelExpr=labels, grid=False)),
        y=alt.Y("Price:Q", title=None, scale=alt.Scale(zero=False)),
        tooltip=["Time", alt.Tooltip("Price:Q", format=".2f")],
    )  # fmt: skip
    points = base.mark_point(size=70, filled=True, color=blue).encode(
        opacity=alt.condition(hover, alt.value(1), alt.value(0))
    )
    chart = base.mark_line(color=blue, strokeWidth=2) + points.add_params(hover)
    st.altair_chart(chart.properties(height=280))


def smc(found: Scan) -> None:
    st.title("SMC radar")
    st.caption("Smart money concepts: breaks of structure, liquidity sweeps, gaps, order blocks.")
    table(views.smc(found.signals), "No stock had usable SMC data in this scan.")
    st.subheader("Price zones")
    table(views.zones(pick(found.signals)), "This stock has no open zones.")


def option_chain(found: Scan) -> None:
    st.title("Option chain")
    signal = pick(found.signals)
    details = views.chain(signal)
    if not details:
        st.info("This stock had no usable option chain in this scan.")
        return
    iv, rank = details.get("atm_iv"), details.get("iv_percentile")
    pcr = details.get("pcr_oi")
    boxes = st.columns(5)
    boxes[0].metric("Stock price", f"{details['spot']:.2f}")
    boxes[1].metric("Put/call ratio (OI)", views.UNKNOWN if pcr is None else f"{pcr:.2f}")
    boxes[2].metric("IV near the price", views.UNKNOWN if iv is None else f"{iv:.1%}")
    boxes[3].metric(
        "IV percentile", views.UNKNOWN if rank is None else f"{rank:.0f}",
        help="100 means options are the most expensive of the stored period.",
    )  # fmt: skip
    boxes[4].metric("Expiry", f"{datetime.fromisoformat(details['expiry']):%d %b}")
    frame = views.strikes(details)
    if not frame.empty:
        st.subheader("Open interest by strike")
        long = frame.melt("Strike", ["CE OI", "PE OI"], "Type", "Open interest")
        long["Type"] = long["Type"].map({"CE OI": "Calls (CE)", "PE OI": "Puts (PE)"})
        st.altair_chart(
            alt.Chart(long)
            .mark_bar(cornerRadiusEnd=4)
            .encode(
                x=alt.X("Strike:O", axis=alt.Axis(labelAngle=0)),
                xOffset="Type:N",
                y=alt.Y("Open interest:Q", title=None, axis=alt.Axis(format="~s")),
                color=alt.Color(
                    "Type:N",
                    scale=alt.Scale(range=[look.CALL[theme()], look.PUT[theme()]]),
                    legend=alt.Legend(orient="top", title=None),
                ),
                tooltip=["Type", "Strike", alt.Tooltip("Open interest:Q", format=",.0f")],
            )  # fmt: skip
            .properties(height=300)
        )
        table(frame, "")
    st.caption(
        f"Largest call OI at {details.get('largest_ce_oi_strike')}, "
        f"largest put OI at {details.get('largest_pe_oi_strike')}."
    )


def futures(found: Scan) -> None:
    st.title("Futures")
    st.caption(
        "Long buildup: price and open interest (OI) rise. Short buildup: price falls, OI rises. "
        "Short covering: price rises, OI falls. Long unwinding: both fall."
    )
    table(views.futures(found.signals), "No stock had usable futures data in this scan.")


def sector_page(found: Scan) -> None:
    st.title("Sector rotation")
    st.caption(
        "Money tends to move from improving to leading, then weakening, then lagging sectors."
    )
    table(views.sectors(found.signals), "No sector could be read in this scan.")


def trades(found: Scan | None) -> None:
    st.title("Paper trades")
    st.caption("Practice trades with pretend money. Falcon never places a real order.")
    positions = [] if found is None else reader().positions()
    if not positions:
        st.info(
            "There are no paper trades yet. They start by themselves when a scan finds a BUY "
            "while `python -m falcon.pipeline trade` is running."
        )
        refused()
        return
    result = views.performance(positions)
    boxes = st.columns(4)
    boxes[0].metric("Closed trades", result["trades"])
    boxes[1].metric("Total profit or loss", views.rupees(result["total"]))
    rate, factor = result["win_rate"], result["profit_factor"]
    boxes[2].metric("Trades in profit", "–" if rate is None else f"{rate:.0%}")
    boxes[3].metric(
        "Profit factor", "–" if factor is None else f"{factor:.2f}",
        help="Rupees won for each rupee lost.",
    )  # fmt: skip
    st.subheader("Open now")
    table(views.open_trades(positions), "No open positions.")
    refused()
    st.subheader("HOLD and EXIT updates")
    updates = reader().decided((Decision.HOLD, Decision.EXIT), now() - timedelta(days=1))
    if not updates:
        st.info("No updates in the last day.")
    newest = {signal.symbol: signal for signal in updates}  # they come oldest first
    for signal in sorted(newest.values(), key=lambda s: s.as_of, reverse=True):
        st.markdown(
            f"{badge(signal.decision)} **{_plain(signal.symbol)}**, "
            f"{views.when(signal.as_of)}: {_plain(signal.reasons[0])}"
        )
    st.subheader("Trade journal")
    table(views.journal(positions), "No closed trades yet.")


def refused() -> None:
    skipped = views.entries(reader().entries() if reader().ready() else ())
    if not skipped.empty:
        st.subheader("BUY signals without a trade")
        table(skipped, "")


def risk_page(found: Scan | None) -> None:
    st.title("Portfolio risk")
    st.caption("The pretend account. Its limits are in config/risk.yaml.")
    if found is None:
        st.info("Nothing is stored yet.")
        return
    why = reader().stopped()
    if why:
        st.error(f"**Emergency stop is ON:** no new trades. Reason: {_plain(why)}", icon="⛔")
    risk = reader().risk()
    if risk is None:
        st.info("The account has not been checked yet. This page fills in when trades start.")
        return
    st.caption(f"Checked {views.when(risk.as_of)}.")
    boxes = st.columns(4)
    boxes[0].metric("Account value", views.rupees(risk.equity))
    boxes[1].metric("Today", views.rupees(risk.day_pnl))
    boxes[2].metric("Money in options", views.rupees(risk.premium_deployed))
    boxes[3].metric(
        "Lost if every stop is hit", views.rupees(risk.premium_at_risk),
        help="A price gap can cost more than this.",
    )  # fmt: skip
    fall = views.UNKNOWN if risk.drawdown_pct is None else f"{risk.drawdown_pct:.1f}%"
    st.markdown(
        f"Started with **{views.rupees(risk.capital)}**. Open positions: "
        f"**{risk.open_positions}**. Below the highest value: **{fall}**."
    )
    if risk.warnings:
        bullets(risk.warnings)
    if risk.open_positions:
        st.subheader("If this happened now")
        table(views.scenarios(risk), "No scenario could be worked out.")


def investors(found: Scan) -> None:
    st.title("Big investors")
    st.caption(
        "What foreign funds (FIIs), Indian funds (DIIs) and companies' owners disclosed. "
        "Most of it is published a day or more later."
    )
    if unread(found, "institutional"):
        return
    flows = outside.flows(found.signals)
    boxes = st.columns(4)
    for box, name, label in (
        (boxes[0], "fii_cash", "FIIs"), (boxes[1], "dii_cash", "DIIs"),
    ):  # fmt: skip
        net = flows[name].get("net_crore")
        if net is None:
            box.metric(label, views.UNKNOWN, help=flows[name]["why"])
            continue
        verb = "bought" if net >= 0 else "sold"
        box.metric(
            f"{label} {verb}, {flows[name]['sessions']} days",
            f"₹{abs(net):,.0f} cr",
            help="Shares, in crore rupees. Net of buying and selling, whole market.",
        )
    for box, name, label in (
        (boxes[2], "fii_futures", "FII stock futures"),
        (boxes[3], "fii_index_futures", "FII index futures"),
    ):
        share = flows[name].get("long_pct")
        if share is None:
            box.metric(label, views.UNKNOWN, help=flows[name]["why"])
        else:
            box.metric(
                f"{label} betting on a rise", f"{share:.0f}%",
                f"{flows[name]['change_points']:+.1f} points",
            )  # fmt: skip
    st.subheader("By stock")
    table(outside.holdings(found.signals), "No stock could be read.")
    st.caption(
        "The view mixes the whole market's buying with what is known about the stock itself. "
        "The last column is only a guess: nobody disclosed it, and it does not count in the score."
    )


def results(found: Scan) -> None:
    st.title("Results calendar")
    st.subheader("Coming up")
    table(outside.due(found.signals), "No results date is known, and no deadline is near.")
    st.caption("Upstox does not give the dates of results, so mostly only the deadline is known.")
    st.subheader("Newest results")
    frame = outside.results(found.signals)
    if frame.empty:
        unread(found, "fundamentals")
    else:
        table(frame, "")
        st.caption("Growth is against the same quarter a year before.")


def announcements(found: Scan) -> None:
    st.title("Company announcements")
    st.subheader("Coming up")
    table(
        outside.upcoming(found.signals),
        "No coming event is stored. That does not prove that there is none.",
    )
    st.subheader("Last days")
    recent = outside.announced(found.signals)
    if recent.empty:
        unread(found, "events") or st.info("No company event was found.")
    else:
        table(recent, "")
        st.caption(
            "Unverified means that only a headline says so. It counts half, and only after the "
            "price moved the same way."
        )


def world(found: Scan) -> None:
    st.title("World news and markets")
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Foreign markets")
        markets = outside.world_markets(found.signals)
        if markets.empty:
            unread(found, "global_markets")
        else:
            table(markets, "")
    with right:
        st.subheader("Interest rates and inflation")
        rates, missing = outside.policy(found.signals)
        for name, value in rates.items():
            st.markdown(f"{name}: **{value}**")
        if missing:
            with st.expander("Not known"):
                bullets(missing, 20)
    st.subheader("World events")
    events, news = outside.world_news(found.signals), outside.company_news(found.signals)
    if not (events.empty and news.empty and unread(found, "news")):
        table(events, "No fresh world event that matters for these stocks was found.")
        st.subheader("News about the scanned stocks")
        table(news, "No fresh company news was found.")
    st.caption(
        "Falcon sorts headlines by the words in them and can misread one. Open the link before "
        "you rely on it."
    )
    st.caption(f"World headlines: [The GDELT Project](https://www.gdeltproject.org). {NOTICE}")


def unread(found: Scan, engine: str) -> bool:
    """Says why a part could not be read for any stock. False when it could."""
    why = outside.problem(found.signals, engine)
    if why:
        st.info(f"**UNKNOWN.** {_plain(why)}")
    return bool(why)


def ai(found: Scan | None) -> None:
    st.title("AI and chances")
    st.caption(
        "A model is used only after it passed tests on days it had not seen, and after you "
        "approved it. Until then the answer is UNKNOWN."
    )
    signals = found.signals if found else ()
    st.subheader("Chance of reaching the targets")
    table(
        outside.chances(signals),
        "UNKNOWN. There is no tested probability model yet, or no option setup in this scan.",
    )
    st.subheader("What the AI models expect")
    expected = outside.predictions(signals)
    if expected.empty:
        st.info(f"**UNKNOWN.** {_plain(outside.problem(signals, 'ai') or '')}")
    else:
        table(expected, "")
    st.subheader("Trained models")
    table(
        outside.models(reader().models() if found else ()),
        "No model is trained yet. Training needs months of stored real prices.",
    )


@st.cache_data(ttl=600, show_spinner="Studying the closed trades")
def report(until: datetime) -> Report | str:
    """The learning report, or why there is none. `until` is part of the cache's key."""
    try:
        return reader().learned(until, prices=not demo())
    except (ValueError, SafetyViolation) as error:
        return str(error)


def learning(found: Scan | None) -> None:
    st.title("What the trades teach")
    st.caption("Falcon studies its closed paper trades. It suggests; it never changes a rule.")
    if found is None:
        st.info("Nothing is stored yet.")
        return
    said = report(found.as_of)
    if isinstance(said, str):
        st.error(f"The stored trades cannot be studied: {_plain(said)}")
        return
    if not said.enough:
        st.info("**Too early to conclude anything.** " + _plain(" ".join(said.against)))
    if not said.trades:
        return
    o = said.overall
    boxes = st.columns(4)
    boxes[0].metric("Trades studied", said.trades)
    boxes[1].metric(
        "Average result", f"{said.summary.average_r:+.2f} R",
        help="1 R is the money that a trade planned to risk. After charges.",
    )  # fmt: skip
    boxes[2].metric("Lost without reaching target 1", said.false_signals)
    if o:
        verdict = "Yes" if o.low > 0 else "No" if o.high < 0 else "Not clear"
        boxes[3].metric(
            "Is it really profitable?", verdict,
            help=f"The true average is likely between {o.low:+.2f} R and {o.high:+.2f} R.",
        )  # fmt: skip
    if said.enough:
        st.subheader("Suggestions")
        if not said.suggestions:
            st.info("None. No difference is clear enough to act on.")
        for x in said.suggestions:
            st.markdown(f"**{_plain(views.readable_label(x.subject))}**  \n{_plain(x.finding)}")
            st.caption(_plain(x.test))
    for title, groups in said.groups.items():
        if groups:
            st.subheader(title)
            table(views.learned(groups, said.enough), "")
    st.subheader("How trades ended")
    table(views.endings(said.exits), "")


def health(found: Scan | None) -> None:
    st.title("System health")
    rows = [("Real orders", "ON" if LIVE_TRADING else "Off. Falcon cannot place orders.", True)]
    if found is None:
        rows.append(("Last scan", "No scan is stored yet.", False))
    else:
        age = now() - found.as_of
        rows.append(("Last scan", views.when(found.as_of), age < timedelta(minutes=20)))
        if found.waiting:
            rows.append(
                ("Newest scan", f"{found.waiting} stocks are not in it (yet).", False)
            )  # fmt: skip
        listed = reader().stock_list()
        rows.append(
            ("Stock list", f"{listed.eligible} F&O stocks, from {listed.on:%d %b %Y}", True)
            if listed
            else ("Stock list", "Not downloaded yet.", False)
        )
    token = bool(secret("UPSTOX_ANALYTICS_TOKEN"))
    rows.append(("Upstox token", "Added" if token else "Not added: no real prices yet.", token))
    chat = bool(secret("TELEGRAM_BOT_TOKEN") and secret("TELEGRAM_CHAT_ID"))
    rows.append(("Telegram", "Set up" if chat else "Not set up: no alerts are sent.", chat))
    for name, text, good in rows:
        st.markdown(f"{'✅' if good else '⚠️'} **{name}:** {_plain(text)}")
    if found is None:
        return
    st.subheader("What each check could read")
    table(views.gaps(found.signals), "Nothing is stored.")
    st.subheader("Data used in this scan")
    table(views.freshness(found.signals), "No data was used.")
    st.subheader("Data problems in the last 24 hours")
    problems = [
        {"Problem": i, "Source": s, "Times": n, "Last": views.when(t)}
        for i, s, n, t in reader().data_problems()
    ]
    table(pd.DataFrame(problems), "None recorded.")


def page(show, title: str, icon: str, path: str, needs_scan: bool = True) -> st.Page:
    def run() -> None:
        theme_button()
        found = scan()
        banner(found)
        if found is None and needs_scan:
            st.title(title)
            st.info("No scan is stored yet.")
        else:
            show(found)

    return st.Page(run, title=title, icon=icon, url_path=path, default=path == "overview")


def banner(found: Scan | None) -> None:
    if demo() or (found and made_up(found.signals)):
        st.error(
            "**Demonstration: every stock and price here is made up.** "
            "Do not trade on anything you see.",
            icon="🧪",
        )
    elif found and now() - found.as_of > timedelta(minutes=20):
        st.warning(f"The last scan is from {views.when(found.as_of)}. Prices have moved since.")
    if found and (blocked := views.old_news(s.reasons for s in found.signals)):
        st.warning(
            f"**This scan is not complete: its news was too old.** Falcon blocked {blocked} "
            f"{'stock' if blocked == 1 else 'stocks'} because the news was looked up too long "
            "ago, so good setups may be missing here.",
            icon="⚠️",
        )


@st.fragment(run_every=30)
def follow() -> None:
    """Shows a new scan by itself. The check is one small query."""
    if demo():
        return
    newest = reader().newest() if reader().ready() else None
    if st.session_state.setdefault("newest", newest) != newest:
        st.session_state["newest"] = newest
        scan.clear()
        st.rerun()


PAGES = {
    "overview": page(overview, "Market overview", "🏠", "overview"),
    "scanner": page(scanner, "Stock scanner", "🔎", "scanner"),
    "best": page(best, "Best ideas", "⭐", "ideas"),
    "stock": page(stock, "Stock details", "📄", "stock"),
    "smc": page(smc, "SMC radar", "🎯", "smc"),
    "chain": page(option_chain, "Option chain", "⛓️", "chain"),
    "futures": page(futures, "Futures", "📈", "futures"),
    "sectors": page(sector_page, "Sector rotation", "🔄", "sectors"),
    "investors": page(investors, "Big investors", "🏦", "investors"),
    "results": page(results, "Results calendar", "📅", "results"),
    "announcements": page(announcements, "Company announcements", "📣", "announcements"),
    "world": page(world, "World news and markets", "🌍", "world"),
    "ai": page(ai, "AI and chances", "🤖", "ai", needs_scan=False),
    "learning": page(learning, "What the trades teach", "🎓", "learning", needs_scan=False),
    "trades": page(trades, "Paper trades", "📒", "trades", needs_scan=False),
    "risk": page(risk_page, "Portfolio risk", "🛡️", "risk", needs_scan=False),
    "health": page(health, "System health", "🩺", "health", needs_scan=False),
}


def main() -> None:
    load_env()
    assert_paper_only()
    st.set_page_config(page_title="Falcon AI", page_icon="🦅", layout="wide")
    p = PAGES
    chosen = st.navigation(
        {
            "Today": [p["overview"], p["scanner"], p["best"], p["stock"]],
            "Analysis": [p["smc"], p["chain"], p["futures"], p["sectors"]],
            "News and companies": [
                p["investors"],
                p["results"],
                p["announcements"],
                p["world"],
                p["ai"],
            ],
            "Trades": [p["trades"], p["risk"], p["learning"]],
            "System": [p["health"]],
        },
        expanded=True,
    )
    with st.sidebar:
        found = scan()
        if found:
            st.caption(f"Last scan: {views.when(found.as_of)}")
        st.caption("Paper trading only. Falcon never places real orders.")
        follow()
    chosen.run()


if __name__ == "__main__":  # Streamlit runs this file as the main program.
    main()
