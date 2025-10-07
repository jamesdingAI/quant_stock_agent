import os
import sys
import datetime as dt
import streamlit as st
import pandas as pd
import numpy as np
import logging
import hashlib
import json

# Allow importing from src/
BASE_DIR = os.path.dirname(__file__)
SRC_DIR = os.path.join(BASE_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.append(SRC_DIR)

# 兼容处理：若从 Git 安装 pyqlib，在部分环境中 setuptools_scm 运行期版本检测会失败
# 预设一个版本以避免导入时异常（不影响功能使用）
os.environ.setdefault("SETUPTOOLS_SCM_PRETEND_VERSION_FOR_PYQLIB", "0.9.8")
# 进一步保险：同时设置全局变量与可能的包名变体
os.environ.setdefault("SETUPTOOLS_SCM_PRETEND_VERSION", "0.9.8")
os.environ.setdefault("SETUPTOOLS_SCM_PRETEND_VERSION_FOR_QLIB", "0.9.8")

from qlib_pipeline import QlibEngine
from reporting import compute_metrics, plot_nav, plot_drawdown, plot_monthly_heatmap

# Optional RD-Agent integration
try:
    from agent.rd_agent import RDAgent
    RD_AVAILABLE = True
except Exception:
    RD_AVAILABLE = False
    RDAgent = None


st.set_page_config(page_title="基于Qlib开发量化因子模型窗口版", layout="wide")
st.title("基于Qlib开发量化因子模型窗口版")
st.caption("使用 Qlib 构建投资组合并生成绩效报告。配置采用六步分栏：数据/特征/标签/模型/策略/评估。")

# 配置终端日志输出
logger = logging.getLogger("quant_app")
if not logger.handlers:
    handler = logging.StreamHandler(stream=sys.stdout)
    formatter = logging.Formatter("[%(asctime)s][%(levelname)s] %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
logger.setLevel(logging.INFO)
# 将引擎持久化到 SessionState，避免每次交互重跑导致对象重建
if "engine" not in st.session_state:
    st.session_state.engine = QlibEngine()
engine = st.session_state.engine

# 缓存与刷新辅助：根据配置生成唯一键值
def _make_config_key(cfg: dict) -> str:
    try:
        s = json.dumps(cfg, sort_keys=True, default=str)
    except Exception:
        s = str(cfg)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()

# 使用 Streamlit 缓存数据函数缓存一次运行结果，避免重复计算
@st.cache_data(show_spinner=False, max_entries=20)
def run_pipeline_cached(config_key: str, cfg: dict):
    # config_key 参与缓存键，确保不同配置生成不同缓存条目
    return engine.run(cfg)

with st.sidebar:
    st.header("数据准备与工具")
    provider_uri = st.text_input(
        "Qlib 数据路径 (provider_uri)", value=os.path.expanduser("~/.qlib/qlib_data/cn_data")
    )
    use_rd_agent = st.checkbox(
        "启用 RD-Agent 自动建议配置", value=False, help="如果检测到 rd-agent，可让智能体给出参数建议。"
    )
    if use_rd_agent and not RD_AVAILABLE:
        st.info("未检测到 rd-agent，使用默认配置。您可在 src/agent/rd_agent.py 中实现并安装 rd-agent。")

    init_clicked = st.button("检查/初始化 Qlib 数据")
    sample_clicked = st.button("展示 Qlib 自带数据样例")

# 初始化默认 SessionState（便于 UI 共享）
defaults = {
    "region": "cn",
    "instruments": "csi300",
    "train_start": dt.date(2012, 1, 1),
    "train_end": dt.date(2017, 12, 31),
    "valid_start": dt.date(2018, 1, 1),
    "valid_end": dt.date(2018, 12, 31),
    "start_date": dt.date(2019, 1, 1),
    "end_date": dt.date(2019, 9, 25),
    "features_type": "Alpha158",
    "features_custom": "$close,$volume",
    "label_horizon": 5,
    "task_type": "回归",
    "model_type": "LightGBM",
    "lgb_num_leaves": 31,
    "lgb_learning_rate": 0.05,
    "lgb_n_estimators": 500,
    "lgb_subsample": 0.8,
    "lgb_colsample_bytree": 0.8,
    # XGBoost 默认超参
    "xgb_max_depth": 6,
    "xgb_learning_rate": 0.05,
    "xgb_n_estimators": 500,
    "xgb_subsample": 0.8,
    "xgb_colsample_bytree": 0.8,
    # 线性模型默认超参
    "linear_estimator": "ols",
    "linear_alpha": 0.0,
    "linear_fit_intercept": False,
    "top_k": 10,
    "hold_days": 5,
    "weighting": "等权",
    "fallback_rule": True,
    "risk_free_eval": 0.02,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# 六步分栏 UI
tab_titles = ["数据", "特征", "标签", "模型", "策略", "评估"]
tabs = st.tabs(tab_titles)

with tabs[0]:
    st.subheader("1. 数据：股票池与时间范围")
    st.selectbox("市场 (Region)", ["cn"], index=0, key="region")
    col1, col2 = st.columns(2)
    with col1:
        st.selectbox("股票池", ["csi300", "csi500", "all"], index=["csi300", "csi500", "all"].index(st.session_state["instruments"]) if st.session_state.get("instruments") in ["csi300", "csi500", "all"] else 0, key="instruments")
    with col2:
        st.caption("建议：首次使用可选 csi300；若数据完整可选 csi500 或 all。")
    st.write("训练/验证/测试时间段：")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.date_input("训练开始", value=st.session_state["train_start"], key="train_start")
        st.date_input("训练结束", value=st.session_state["train_end"], key="train_end")
    with c2:
        st.date_input("验证开始", value=st.session_state["valid_start"], key="valid_start")
        st.date_input("验证结束", value=st.session_state["valid_end"], key="valid_end")
    with c3:
        st.date_input("测试开始", value=st.session_state["start_date"], key="start_date")
        st.date_input("测试结束", value=st.session_state["end_date"], key="end_date")

with tabs[1]:
    st.subheader("2. 特征：输入指标 (Features)")
    st.radio("特征来源", ["Alpha158", "自定义"], index=0 if st.session_state["features_type"] == "Alpha158" else 1, key="features_type")
    if st.session_state["features_type"] == "自定义":
        st.text_area("自定义特征表达式（逗号分隔）", value=st.session_state["features_custom"], key="features_custom")
        st.caption("示例：$close,$volume, rolling($close, 5) 等。注：表达式需与当前 pyqlib 版本兼容。")
    else:
        st.caption("使用 Qlib 内置 Alpha158 特征集。")

with tabs[2]:
    st.subheader("3. 标签：预测目标 (Label)")
    st.number_input("预测天数 (next-N)", min_value=1, max_value=60, value=st.session_state["label_horizon"], key="label_horizon")
    st.radio("任务类型", ["回归", "排序"], index=0 if st.session_state["task_type"] == "回归" else 1, key="task_type")
    st.caption("默认：回归，标签表达式 ret_next_N = close.shift(-N)/close - 1")

with tabs[3]:
    st.subheader("4. 模型：算法与超参")
    st.selectbox("算法", ["LightGBM", "XGBoost", "线性模型"], index=["LightGBM", "XGBoost", "线性模型"].index(st.session_state.get("model_type", "LightGBM")) if st.session_state.get("model_type") in ["LightGBM", "XGBoost", "线性模型"] else 0, key="model_type")
    if st.session_state["model_type"] == "LightGBM":
        st.caption("当前选择 LightGBM。")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.number_input("num_leaves", min_value=4, max_value=1024, value=st.session_state["lgb_num_leaves"], step=1, key="lgb_num_leaves")
            st.number_input("n_estimators", min_value=50, max_value=5000, value=st.session_state["lgb_n_estimators"], step=50, key="lgb_n_estimators")
        with c2:
            st.number_input("learning_rate", min_value=0.001, max_value=0.5, value=st.session_state["lgb_learning_rate"], step=0.01, key="lgb_learning_rate")
            st.number_input("subsample", min_value=0.1, max_value=1.0, value=st.session_state["lgb_subsample"], step=0.05, key="lgb_subsample")
        with c3:
            st.number_input("colsample_bytree", min_value=0.1, max_value=1.0, value=st.session_state["lgb_colsample_bytree"], step=0.05, key="lgb_colsample_bytree")
    elif st.session_state["model_type"] == "XGBoost":
        st.caption("当前选择 XGBoost。")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.number_input("max_depth", min_value=1, max_value=32, value=st.session_state["xgb_max_depth"], step=1, key="xgb_max_depth")
            st.number_input("n_estimators", min_value=50, max_value=5000, value=st.session_state["xgb_n_estimators"], step=50, key="xgb_n_estimators")
        with c2:
            st.number_input("learning_rate (eta)", min_value=0.001, max_value=0.5, value=st.session_state["xgb_learning_rate"], step=0.01, key="xgb_learning_rate")
            st.number_input("subsample", min_value=0.1, max_value=1.0, value=st.session_state["xgb_subsample"], step=0.05, key="xgb_subsample")
        with c3:
            st.number_input("colsample_bytree", min_value=0.1, max_value=1.0, value=st.session_state["xgb_colsample_bytree"], step=0.05, key="xgb_colsample_bytree")
    else:
        st.caption("当前选择 线性模型（OLS/Ridge/Lasso/NNLS）。")
        c1, c2 = st.columns(2)
        with c1:
            st.radio("估计器", ["ols", "ridge", "lasso", "nnls"], index=["ols", "ridge", "lasso", "nnls"].index(st.session_state["linear_estimator"]) if st.session_state.get("linear_estimator") in ["ols", "ridge", "lasso", "nnls"] else 0, key="linear_estimator")
            st.checkbox("fit_intercept", value=st.session_state["linear_fit_intercept"], key="linear_fit_intercept")
        with c2:
            st.number_input("alpha (仅 ridge/lasso 有效)", min_value=0.0, max_value=10.0, value=st.session_state["linear_alpha"], step=0.1, key="linear_alpha")

with tabs[4]:
    st.subheader("5. 策略：组合构建方式")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.slider("Top-K", min_value=1, max_value=100, value=st.session_state["top_k"], step=1, key="top_k")
    with c2:
        st.slider("持有天数", min_value=1, max_value=60, value=st.session_state["hold_days"], step=1, key="hold_days")
    with c3:
        st.radio("权重方式", ["等权", "分数加权"], index=0 if st.session_state["weighting"] == "等权" else 1, key="weighting")
    st.checkbox("模型失败时回退到规则驱动动量选股", value=st.session_state["fallback_rule"], key="fallback_rule")

with tabs[5]:
    st.subheader("6. 评估：绩效指标")
    st.number_input("无风险利率(年化)", value=st.session_state["risk_free_eval"], step=0.01, key="risk_free_eval")
    st.caption("用于计算夏普比率等指标。")

run_clicked = st.button("运行：生成投资组合与绩效报告")
refresh_clicked = st.button("刷新并重新运行（清空缓存）")


# Session state for results
if "nav" not in st.session_state:
    st.session_state.nav = None
if "positions" not in st.session_state:
    st.session_state.positions = None
if "last_reason" not in st.session_state:
    st.session_state.last_reason = None


if init_clicked:
    logger.info(f"开始初始化 Qlib，provider_uri={provider_uri}")
    with st.spinner("正在初始化 Qlib 数据，请稍候..."):
        ok, msg = engine.init(provider_uri=provider_uri, region="cn")
    logger.info(msg)
    if ok:
        st.success(msg)
    else:
        st.warning(msg)
        st.markdown(
            "- 如果首次使用 Qlib，可参考 README 中的数据准备步骤。\n"
            "- 否则也可直接运行演示模式（会生成模拟数据以便预览界面与报告）。"
        )


def build_config():
    # 从 SessionState 读取六步配置，带回退到旧侧边栏的默认值
    config = {
        "provider_uri": provider_uri,
        "region": st.session_state.get("region", "cn"),
        "instruments": st.session_state.get("instruments", "csi300"),
        "model": st.session_state.get("model_type", "LightGBM"),
        "top_k": int(st.session_state.get("top_k", 10)),
        "hold_days": int(st.session_state.get("hold_days", 5)),
        "weighting": st.session_state.get("weighting", "等权"),
        "risk_free": float(st.session_state.get("risk_free_eval", 0.02)),
        "start_date": str(st.session_state.get("start_date", dt.date(2019, 1, 1))),
        "end_date": str(st.session_state.get("end_date", dt.date(2019, 9, 25))),
        "train_start": str(st.session_state.get("train_start", dt.date(2012, 1, 1))),
        "train_end": str(st.session_state.get("train_end", dt.date(2017, 12, 31))),
        "valid_start": str(st.session_state.get("valid_start", dt.date(2018, 1, 1))),
        "valid_end": str(st.session_state.get("valid_end", dt.date(2018, 12, 31))),
        # 特征与标签配置（后端兼容 Alpha158；自定义特征暂留作扩展）
        "features_type": st.session_state.get("features_type", "Alpha158"),
        "features_custom": st.session_state.get("features_custom", "$close,$volume"),
        "label_horizon": int(st.session_state.get("label_horizon", 5)),
        "task_type": st.session_state.get("task_type", "回归"),
        "fallback_rule": bool(st.session_state.get("fallback_rule", True)),
        # 根据模型类型设置超参
        "model_params": {},
    }
    # 按模型类型填充 model_params
    mtype = config["model"]
    if mtype == "LightGBM":
        config["model_params"] = {
            "num_leaves": int(st.session_state.get("lgb_num_leaves", 31)),
            "learning_rate": float(st.session_state.get("lgb_learning_rate", 0.05)),
            "n_estimators": int(st.session_state.get("lgb_n_estimators", 500)),
            "subsample": float(st.session_state.get("lgb_subsample", 0.8)),
            "colsample_bytree": float(st.session_state.get("lgb_colsample_bytree", 0.8)),
            # 训练相关
            "early_stopping_rounds": 50,
        }
    elif mtype == "XGBoost":
        config["model_params"] = {
            # booster params
            "max_depth": int(st.session_state.get("xgb_max_depth", 6)),
            "eta": float(st.session_state.get("xgb_learning_rate", 0.05)),
            "subsample": float(st.session_state.get("xgb_subsample", 0.8)),
            "colsample_bytree": float(st.session_state.get("xgb_colsample_bytree", 0.8)),
            "objective": "reg:squarederror",
            # fit params
            "num_boost_round": int(st.session_state.get("xgb_n_estimators", 500)),
            "early_stopping_rounds": 50,
        }
    else:
        config["model_params"] = {
            "estimator": str(st.session_state.get("linear_estimator", "ols")),
            "alpha": float(st.session_state.get("linear_alpha", 0.0)),
            "fit_intercept": bool(st.session_state.get("linear_fit_intercept", False)),
            "include_valid": False,
        }
    if use_rd_agent and RD_AVAILABLE:
        try:
            agent = RDAgent()
            config = agent.suggest_config(config)
            st.info("RD-Agent 已根据当前配置给出建议并自动调整参数。")
        except Exception as e:
            st.warning(f"RD-Agent 调用失败，使用原始配置。原因: {e}")
    return config


if run_clicked or refresh_clicked:
    config = build_config()
    config_key = _make_config_key(config)
    logger.info(f"开始生成投资组合：market={config['region']}, instruments={config.get('instruments')}, model={config['model']}, top_k={config['top_k']}, hold_days={config['hold_days']}, period={config['start_date']}~{config['end_date']}")
    if refresh_clicked:
        # 清除缓存以确保完全重新运行
        run_pipeline_cached.clear()
        st.info("已清空缓存，开始重新运行...")
    with st.spinner("正在生成投资组合与绩效报告，请稍候..."):
        result = run_pipeline_cached(config_key, config)
    logger.info("投资组合生成完成")
    st.session_state.nav = result.get("nav")
    st.session_state.positions = result.get("positions")
    st.session_state.last_reason = result.get("reason")
    st.session_state.last_config_key = config_key

    if st.session_state.last_reason:
        st.caption(f"运行说明: {st.session_state.last_reason}")


# 展示结果
nav = st.session_state.nav
positions = st.session_state.positions

# 检测配置是否变化，若变化则清空旧结果并提示需要重新运行
try:
    preview_cfg = build_config()
    preview_key = _make_config_key(preview_cfg)
    if st.session_state.get("last_config_key") and st.session_state["last_config_key"] != preview_key:
        st.session_state.nav = None
        st.session_state.positions = None
        st.session_state.last_reason = None
        nav = None
        positions = None
        st.info("检测到配置已改变（股票池/日期/预测天数等），请点击‘运行’或‘刷新并重新运行’生成新的结果。")
except Exception:
    pass

if sample_clicked:
    st.subheader("Qlib 自带数据集样例查看")
    if engine.qlib_ready:
        from qlib.data import D
        # 先做日频数据可用性检查，避免不清晰的异常
        try:
            _cal = D.calendar(freq="day")
        except Exception as ce:
            logger.exception("日频(day)日历检查失败")
            st.warning("当前 provider_uri 下未发现日频(day)数据或目录结构不完整，无法展示自带数据样例。")
            st.markdown(
                "- 请确认路径下存在 cn_data，并包含 calendars/day、features/stock/day 等子目录。\n"
                "- 可使用 Qlib 的数据下载脚本获取日频数据：`python -m qlib.run.get_data qlib_data --name cn_data --region cn`。\n"
                "- 或在侧边栏调整 provider_uri 指向正确的 cn_data 根目录。"
            )
        else:
            try:
                logger.info("开始读取 Qlib 自带数据样例：csi300 基础行情字段")
                with st.spinner("正在读取 Qlib 数据样例..."):
                    instruments = D.instruments(st.session_state.get("instruments", "csi300"))
                    fields = ["$close", "$volume", "$high", "$low"]
                    df_feat = D.features(
                        instruments=instruments,
                        fields=fields,
                        start_time=str(st.session_state.get("start_date", dt.date(2019, 1, 1))),
                        end_time=str(st.session_state.get("end_date", dt.date(2019, 9, 25))),
                    )
                logger.info(f"读取完成：instruments={len(instruments)}，样例行数={len(df_feat)}")
                df_feat = df_feat.reset_index().rename(columns={"datetime": "date", "instrument": "symbol"})
                st.caption("展示字段：$close, $volume, $high, $low（部分行）")
                st.dataframe(df_feat.head(200), use_container_width=True)
            except Exception as e:
                logger.exception("读取 Qlib 数据样例时发生异常")
                st.warning(f"读取 Qlib 数据失败，请检查 provider_uri 或数据是否已下载。错误：{e}")
                st.markdown(
                    "- 请点击侧边栏‘检查/初始化 Qlib 数据’，并确认路径下已存在 cn_data。\n"
                    "- 若为首次使用，请先下载日频数据（cn_data）。"
                )
    else:
        st.info("Qlib 尚未初始化。请先在侧边栏点击‘检查/初始化 Qlib 数据’。")

if nav is not None:
    # 使用评估步骤中的无风险利率配置，默认 0.02（年化）
    metrics = compute_metrics(nav, risk_free=float(st.session_state.get("risk_free_eval", 0.02)))

    st.subheader("关键指标")
    colm = st.columns(4)
    colm[0].metric("累计收益", f"{metrics['cum_return']:.2%}")
    colm[1].metric("年化收益", f"{metrics['ann_return']:.2%}")
    colm[2].metric("年化波动", f"{metrics['ann_vol']:.2%}")
    colm[3].metric("夏普比率", f"{metrics['sharpe']:.2f}")

    st.subheader("净值曲线")
    fig_nav = plot_nav(nav)
    st.plotly_chart(fig_nav, use_container_width=True)

    st.subheader("回撤曲线")
    fig_dd = plot_drawdown(nav)
    st.plotly_chart(fig_dd, use_container_width=True)

    st.subheader("月度收益热力图")
    fig_heat = plot_monthly_heatmap(nav)
    st.plotly_chart(fig_heat, use_container_width=True)

    st.subheader("持仓示例（最近一期）")
    if positions is not None and not positions.empty:
        last_df = positions.sort_values("date").groupby("date").tail(1)
        st.dataframe(last_df, use_container_width=True)

    st.download_button(
        label="导出净值为 CSV",
        data=nav.to_frame("nav").to_csv(index=True).encode("utf-8"),
        file_name="portfolio_nav.csv",
        mime="text/csv",
    )
else:
    st.info("请先点击上方的‘运行：生成投资组合与绩效报告’按钮来运行一次。")