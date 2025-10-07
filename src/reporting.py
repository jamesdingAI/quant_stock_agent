import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go


def _ensure_datetime_index(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure the DataFrame has a DatetimeIndex.
    - If index is MultiIndex, try to use the 'date' level, otherwise use the first level.
    - If index is not datetime-like, coerce with pd.to_datetime.
    """
    if isinstance(df.index, pd.MultiIndex):
        names = list(df.index.names or [])
        try:
            if "date" in names:
                d = df.index.get_level_values("date")
            else:
                d = df.index.get_level_values(0)
        except Exception:
            # fallback: convert entire index to strings and parse first element if tuple
            d = [x[0] if isinstance(x, tuple) and len(x) > 0 else x for x in df.index]
        df = df.copy()
        df["__date__"] = d
        df.set_index(pd.to_datetime(df["__date__"]), inplace=True)
        df.drop(columns=["__date__"], inplace=True)
    else:
        df = df.copy()
        idx = df.index
        # 处理 Index 中元素是 tuple 的情况（例如从某些聚合或联结产生的结构）
        if len(idx) > 0 and isinstance(idx[0], tuple):
            safe_idx = [x[0] if isinstance(x, tuple) and len(x) > 0 else x for x in idx]
            df.index = pd.to_datetime(safe_idx)
        else:
            try:
                df.index = pd.to_datetime(idx)
            except Exception:
                # 兜底：逐个元素转换，必要时从 tuple 中提取首元素
                safe_idx = [x[0] if isinstance(x, tuple) and len(x) > 0 else x for x in idx]
                df.index = pd.to_datetime(safe_idx)
    return df


def compute_metrics(nav: pd.Series, risk_free: float = 0.0) -> dict:
    nav = nav.dropna()
    daily_ret = nav.pct_change().dropna()

    cum_return = float(nav.iloc[-1] / nav.iloc[0] - 1)
    mean = float(daily_ret.mean())
    vol = float(daily_ret.std())
    ann_return = (1 + mean) ** 252 - 1
    ann_vol = vol * np.sqrt(252)
    sharpe = (ann_return - risk_free) / ann_vol if ann_vol > 1e-9 else np.nan

    # 最大回撤
    roll_max = nav.cummax()
    drawdown = nav / roll_max - 1
    mdd = float(drawdown.min())

    return {
        "cum_return": cum_return,
        "ann_return": ann_return,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "max_drawdown": mdd,
    }


def plot_nav(nav: pd.Series):
    fig = px.line(nav, title="组合净值")
    fig.update_layout(margin=dict(l=10, r=10, t=40, b=10))
    return fig


def plot_drawdown(nav: pd.Series):
    roll_max = nav.cummax()
    drawdown = nav / roll_max - 1
    fig = px.line(drawdown, title="回撤曲线")
    fig.update_layout(margin=dict(l=10, r=10, t=40, b=10))
    return fig


def plot_monthly_heatmap(nav: pd.Series):
    nav = nav.dropna()
    df = nav.to_frame("nav")
    df = _ensure_datetime_index(df)
    df["ret"] = df["nav"].pct_change()
    df["year"] = df.index.year
    df["month"] = df.index.month
    monthly = df.groupby(["year", "month"])["ret"].apply(lambda x: (1 + x).prod() - 1).reset_index()
    pivot = monthly.pivot(index="year", columns="month", values="ret").sort_index()

    fig = go.Figure(data=go.Heatmap(
        z=pivot.values,
        x=[f"{m:02d}" for m in pivot.columns.tolist()],
        y=pivot.index.tolist(),
        colorscale="RdYlGn",
        zmin=-pivot.abs().max().max(),
        zmax=pivot.abs().max().max(),
        colorbar=dict(title="月收益")
    ))
    fig.update_layout(title="月度收益热力图", xaxis_title="月份", yaxis_title="年份", margin=dict(l=10, r=10, t=40, b=10))
    return fig