"""Serving — monitoring page: latency, refusals, cost, cited articles and user feedback.

Reads the usage log through the API, so the UI container needs no access to the data. The
log holds no questions or answers (see pipeline/request_log.py).
"""

from __future__ import annotations

import math

import altair as alt
import pandas as pd
import streamlit as st

from ui.api_client import ApiError, fetch_metrics

# Readable on both the light and the dark Streamlit theme. One series per chart, one colour.
_SERIES_COLOR = "#338ced"
_CHART_HEIGHT = 220
# Bars take this share of their slot, so they keep a gap on narrow screens too.
_BAR_SHARE = 0.7
_TOP_ARTICLES = 10
_TICKS = 4
_PERIODS = {"Son 7 gün": 7, "Son 30 gün": 30, "Son 90 gün": 90}
_TIMEZONE = "Europe/Istanbul"


def to_frame(rows: list[dict]) -> pd.DataFrame:
    """Turn the usage log into a table with the local day of each request."""
    frame = pd.DataFrame(rows)
    local = pd.to_datetime(frame["created_at"], utc=True).dt.tz_convert(_TIMEZONE)
    frame["day"] = local.dt.strftime("%Y-%m-%d")
    return frame


def daily(frame: pd.DataFrame) -> pd.DataFrame:
    """Summarise each day, including days without questions.

    Failed requests count as questions but not in latency or refusals.
    """
    completed = frame[frame["outcome"] != "error"]
    by_day = completed.groupby("day")
    summary = pd.DataFrame(
        {
            "questions": frame.groupby("day").size(),
            "latency": by_day["latency_seconds"].median(),
            "refusal_rate": by_day["outcome"].agg(lambda outcome: (outcome == "refused").mean()),
            "cost": frame.groupby("day")["cost_usd"].sum(),
        }
    )
    all_days = pd.date_range(frame["day"].min(), frame["day"].max()).strftime("%Y-%m-%d")
    summary = summary.reindex(all_days).rename_axis("day").reset_index()
    return summary.fillna({"questions": 0, "cost": 0.0}).astype({"questions": int})


def top_articles(frame: pd.DataFrame) -> pd.DataFrame:
    """Count how many answers cite each article, most cited first."""
    counts = frame["sources"].explode().dropna().value_counts().head(_TOP_ARTICLES)
    return counts.rename_axis("article").reset_index(name="answers")


def _show_headline(frame: pd.DataFrame) -> None:
    """Show the period's totals."""
    completed = frame[frame["outcome"] != "error"]
    votes = frame["helpful"].dropna()
    refusals = (completed["outcome"] == "refused").mean() if len(completed) else None
    waits = completed["latency_seconds"]
    tiles = [
        ("Soru", f"{len(frame)}"),
        ("Hata", f"{len(frame) - len(completed)}"),
        ("Ret oranı", "–" if refusals is None else f"%{100 * refusals:.0f}"),
        ("Medyan süre", f"{waits.median():.1f} sn" if len(waits) else "–"),
        ("Tahmini maliyet", f"${frame['cost_usd'].sum():.4f}"),
        ("Yararlı oyu", f"{int(votes.sum())} / {len(votes)}" if len(votes) else "–"),
    ]
    # Two rows of three: six tiles side by side cut their labels off.
    for start in (0, 3):
        for column, (label, value) in zip(st.columns(3), tiles[start : start + 3]):
            column.metric(label, value)


def count_ticks(highest: int) -> list[int]:
    """Whole-number axis ticks from zero.

    The chart library also places ticks between whole numbers; rounded for display, a day with
    two questions got an axis reading 0, 1, 1, 2, 2.
    """
    step = max(1, math.ceil(highest / _TICKS))
    return list(range(0, highest + 1, step))


def _daily_chart(days: pd.DataFrame, field: str, title: str, number_format: str) -> alt.Chart:
    """One measure per day as bars, starting at zero so that heights can be compared."""
    axis = alt.Axis(format=number_format, tickCount=_TICKS)
    if number_format == "d":
        axis = alt.Axis(format=number_format, values=count_ticks(int(days[field].max())))
    return (
        alt.Chart(days, title=title, height=_CHART_HEIGHT)
        .mark_bar(
            color=_SERIES_COLOR, cornerRadiusEnd=2, width=alt.RelativeBandSize(_BAR_SHARE)
        )
        .encode(
            x=alt.X("day:O", title=None, axis=alt.Axis(labelAngle=-45, labelOverlap=True)),
            y=alt.Y(f"{field}:Q", title=None, axis=axis),
            tooltip=[
                alt.Tooltip("day:O", title="Gün"),
                alt.Tooltip(f"{field}:Q", title=title, format=number_format),
                alt.Tooltip("questions:Q", title="Soru sayısı"),
            ],
        )
    )


def _articles_chart(articles: pd.DataFrame) -> alt.Chart:
    """Ranked bars of the most cited articles."""
    axis = alt.Axis(format="d", values=count_ticks(int(articles["answers"].max())))
    return (
        alt.Chart(articles, title="En çok kaynak gösterilen maddeler")
        .mark_bar(color=_SERIES_COLOR, cornerRadiusEnd=4, size=14)
        .encode(
            x=alt.X("answers:Q", title="Cevap sayısı", axis=axis),
            y=alt.Y("article:N", title=None, sort="-x"),
            tooltip=[
                alt.Tooltip("article:N", title="Madde"),
                alt.Tooltip("answers:Q", title="Cevap sayısı"),
            ],
        )
    )


def render() -> None:
    """Render the monitoring page."""
    st.set_page_config(page_title="InsuranceIQ — İzleme", page_icon="📊")
    st.title("İzleme paneli")
    st.caption("Soru ve cevap metinleri kaydedilmez; yalnızca süre, sonuç, kaynak ve maliyet.")
    period = st.selectbox("Dönem", list(_PERIODS), index=1)

    try:
        rows = fetch_metrics(_PERIODS[period])
    except ApiError as exc:
        st.error(str(exc))
        return
    if not rows:
        st.info("Bu dönemde soru sorulmamış.")
        return

    frame = to_frame(rows)
    days = daily(frame)
    _show_headline(frame)
    for field, title, number_format in (
        ("questions", "Günlük soru sayısı", "d"),
        ("latency", "Medyan yanıt süresi (saniye)", ".1f"),
        ("refusal_rate", "Ret oranı", ".0%"),
        ("cost", "Tahmini maliyet (USD)", "$.4f"),
    ):
        st.altair_chart(_daily_chart(days, field, title, number_format), use_container_width=True)

    articles = top_articles(frame)
    if not articles.empty:
        st.altair_chart(_articles_chart(articles), use_container_width=True)

    with st.expander("Günlük değerleri tablo olarak göster"):
        columns = {
            "day": "Gün", "questions": "Soru", "latency": "Medyan süre (sn)",
            "refusal_rate": "Ret oranı", "cost": "Maliyet (USD)",
        }
        st.dataframe(days.rename(columns=columns), hide_index=True)
