import os
import pandas as pd
import numpy as np
import logging
import traceback
from typing import Dict, Any


class QlibEngine:
    """
    统一封装 Qlib 初始化与运行流程。
    在 Qlib 数据未准备好或运行失败时，提供演示数据的安全回退以便预览 UI。
    """

    def __init__(self) -> None:
        self.qlib_ready = False
        self._qlib = None
        self.logger = logging.getLogger("quant_app")

    def init(self, provider_uri: str, region: str = "cn"):
        try:
            # 尝试导入 qlib；若因 setuptools_scm 版本检测失败，则设置环境变量并重试
            try:
                import qlib
            except Exception as ie:
                msg = str(ie)
                if ("setuptools-scm was unable to detect version" in msg) or ("setuptools_scm" in msg):
                    # 兼容：从 Git 安装 pyqlib 在 Python 3.13 环境下，运行期版本检测可能失败
                    os.environ.setdefault("SETUPTOOLS_SCM_PRETEND_VERSION_FOR_PYQLIB", "0.9.8")
                    os.environ.setdefault("SETUPTOOLS_SCM_PRETEND_VERSION", "0.9.8")
                    os.environ.setdefault("SETUPTOOLS_SCM_PRETEND_VERSION_FOR_QLIB", "0.9.8")
                    self.logger.warning(
                        "检测到 setuptools_scm 版本获取失败，已设置 SETUPTOOLS_SCM_PRETEND_VERSION_FOR_PYQLIB=0.9.8 并重试导入"
                    )
                    import importlib
                    # 防止半初始化模块残留
                    import sys as _sys
                    if "qlib" in _sys.modules:
                        del _sys.modules["qlib"]
                    qlib = importlib.import_module("qlib")
                else:
                    raise

            qlib.init(provider_uri=provider_uri, region=region, verbose=False)
            self.qlib_ready = True
            self._qlib = qlib
            self.logger.info(f"Qlib 初始化成功，provider_uri={provider_uri}, region={region}")
            return True, f"Qlib 初始化成功，数据路径: {provider_uri}"
        except Exception as e:
            self.qlib_ready = False
            self.logger.error(f"Qlib 初始化失败: {e}")
            return False, f"Qlib 初始化失败: {e}"

    def run(self, config: Dict[str, Any]) -> Dict[str, Any]:
        self.logger.info(
            f"开始运行工作流: model={config.get('model')}, top_k={config.get('top_k')}, hold_days={config.get('hold_days')}, period={config.get('start_date')}~{config.get('end_date')}"
        )
        # 若尚未初始化，则尝试根据当前配置自动初始化一次
        if not self.qlib_ready:
            try:
                ok, msg = self.init(provider_uri=config.get("provider_uri", os.path.expanduser("~/.qlib/qlib_data/cn_data")),
                                    region=str(config.get("region", "cn")))
                self.logger.info(f"自动初始化 Qlib：{msg}")
            except Exception as _e:
                self.logger.warning(f"自动初始化 Qlib 失败，进入演示模式: {_e}")

        if self.qlib_ready:
            try:
                res = self._run_with_qlib(config)
                self.logger.info("工作流结束：Qlib 真实数据运行完成")
                return res
            except Exception as e:
                self.logger.error(f"Qlib 运行失败，尝试使用规则驱动的真实数据回退: {e}\n{traceback.format_exc()}")
                # 尝试使用 Qlib 数据进行规则驱动（不训练模型）的回退
                try:
                    res_rb = self._run_rule_based(config)
                    self.logger.info("工作流结束：Qlib 规则驱动运行完成")
                    return res_rb
                except Exception as e2:
                    self.logger.error(f"规则驱动也失败，将回退到演示模式: {e2}\n{traceback.format_exc()}")
                    return self._run_fallback(config, reason=f"Qlib 运行失败，进入演示模式: {e}")
        else:
            self.logger.warning("Qlib 未准备好，进入演示模式")
            return self._run_fallback(config, reason="Qlib 未准备好，使用演示数据")

    # 尝试真实使用 Qlib 的简单工作流（可能因数据或环境而失败，失败会回退）
    def _run_with_qlib(self, config: Dict[str, Any]) -> Dict[str, Any]:
        # 这里提供最小示例；不同版本 Qlib API 可能差异较大
        # 若发生异常，将在上层被捕获并回退
        from qlib.data.dataset import DatasetH
        from qlib.contrib.data.handler import Alpha158
        from qlib.data import D

        # 兼容 Alpha158 的拟合区间参数：部分版本要求提供 fit_start_time 与 fit_end_time
        fit_start_time = config.get("train_start") or config.get("start_date")
        # 若未显式提供 train_end，则优先使用 valid_end，其次 end_date
        fit_end_time = (
            config.get("train_end")
            or config.get("valid_end")
            or config.get("end_date")
        )

        handler_kwargs = {
            "instruments": str(config.get("instruments", "csi300")),
            "start_time": config["start_date"],
            "end_time": config["end_date"],
            # 供 Alpha158 在归一化/拟合阶段使用的时间窗口
            "fit_start_time": fit_start_time,
            "fit_end_time": fit_end_time,
            "infer_processors": [
                {"class": "RobustZScoreNorm", "kwargs": {"fields_group": "feature"}},
                {"class": "Fillna", "kwargs": {"fields_group": "feature"}},
            ],
            "learn_processors": [
                {"class": "DropnaLabel"},
                {"class": "CSRankNorm", "kwargs": {"fields_group": "label"}},
            ],
            # 标签: 未来 N 天收益率（由 UI 的 label_horizon 控制，默认 5）
            "label": [f"Ref($close, -{int(config.get('label_horizon', 5))})/$close - 1"],
        }

        segments = {
            "train": (config["train_start"], config["train_end"]),
            "valid": (config["valid_start"], config["valid_end"]),
            "test": (config["start_date"], config["end_date"]),
        }

        # 预检测：根据本地交易日历检查区间是否可能为空；若为空则自动调整为可用区间
        try:
            cal = D.calendar(freq="day")
            if len(cal) >= 100:
                cal_start = str(cal[0].date())
                cal_end = str(cal[-1].date())
                # 若配置区间超界或为空，自动用交易日历划分 70%/10%/20%
                def _auto_segments_from_calendar():
                    n = len(cal)
                    t_end = int(n * 0.7) - 1
                    v_end = int(n * 0.8) - 1
                    train_seg = (str(cal[0].date()), str(cal[t_end].date()))
                    valid_seg = (str(cal[t_end + 1].date()), str(cal[v_end].date()))
                    test_seg = (str(cal[v_end + 1].date()), str(cal[-1].date()))
                    return {"train": train_seg, "valid": valid_seg, "test": test_seg}

                def _seg_is_invalid(seg):
                    try:
                        s, e = seg
                        return (s is None) or (e is None) or (s > e) or (e < cal_start) or (s > cal_end)
                    except Exception:
                        return True

                invalid = any(_seg_is_invalid(segments[k]) for k in ["train", "valid", "test"])
                if invalid:
                    self.logger.warning(
                        f"检测到配置区间与交易日历不匹配，自动调整区间（cal: {cal_start}~{cal_end}）"
                    )
                    segments = _auto_segments_from_calendar()
        except Exception as _e:
            # 日历检测失败不影响主流程，继续使用用户提供区间
            self.logger.warning(f"交易日历检测失败，继续使用用户区间: {_e}")

        self.logger.info(f"构建 Alpha158 数据处理器与数据集，instruments={handler_kwargs['instruments']}")
        handler = Alpha158(**handler_kwargs)
        dataset = DatasetH(handler=handler, segments=segments)

        # 数据充足性检查；若为空则尝试自动调整区间后重建数据集
        try:
            ds_train = dataset.prepare("train")
            has_train = ds_train.get_label().shape[0] > 0
            ds_test = dataset.prepare("test")
            has_test = ds_test.get_label().shape[0] > 0
        except Exception as _e:
            self.logger.warning(f"数据准备阶段报错，尝试自动调整区间: {_e}")
            has_train = False
            has_test = False

        if (not has_train) or (not has_test):
            try:
                cal = D.calendar(freq="day")
                n = len(cal)
                if n >= 100:
                    t_end = int(n * 0.7) - 1
                    v_end = int(n * 0.8) - 1
                    segments = {
                        "train": (str(cal[0].date()), str(cal[t_end].date())),
                        "valid": (str(cal[t_end + 1].date()), str(cal[v_end].date())),
                        "test": (str(cal[v_end + 1].date()), str(cal[-1].date())),
                    }
                    self.logger.info(f"因数据为空，已自动调整区间为: {segments}")
                    dataset = DatasetH(handler=handler, segments=segments)
                else:
                    self.logger.warning("交易日数量过少，保持原始区间")
            except Exception as _e:
                self.logger.warning(f"自动区间调整失败，保持原始区间: {_e}")

        # 根据模型类型训练
        mtype = str(config.get("model", "LightGBM"))
        params = dict(config.get("model_params", {}))
        self.logger.info(f"开始训练模型：{mtype}")
        if mtype == "LightGBM":
            from qlib.contrib.model.gbdt import LGBModel
            early_stopping_rounds = int(params.pop("early_stopping_rounds", 50))
            num_boost_round = int(params.pop("n_estimators", 500))
            # 其余参数直接传入 LightGBM（如 num_leaves, learning_rate, subsample, colsample_bytree 等）
            model = LGBModel(loss="mse", early_stopping_rounds=early_stopping_rounds, num_boost_round=num_boost_round, **params)
            model.fit(dataset)
        elif mtype == "XGBoost":
            # XGBoost 通过 _params 传入 booster 参数；训练轮数与早停通过 fit 参数传入
            from qlib.contrib.model.xgboost import XGBModel
            num_boost_round = int(params.pop("num_boost_round", params.pop("n_estimators", 500)))
            early_stopping_rounds = int(params.pop("early_stopping_rounds", 50))
            model = XGBModel(**params)
            model.fit(dataset, num_boost_round=num_boost_round, early_stopping_rounds=early_stopping_rounds, verbose_eval=20)
        else:
            # 线性模型（OLS/Ridge/Lasso/NNLS）
            from qlib.contrib.model.linear import LinearModel
            estimator = str(params.pop("estimator", "ols"))
            alpha = float(params.pop("alpha", 0.0))
            fit_intercept = bool(params.pop("fit_intercept", False))
            include_valid = bool(params.pop("include_valid", False))
            model = LinearModel(estimator=estimator, alpha=alpha, fit_intercept=fit_intercept, include_valid=include_valid)
            model.fit(dataset)
        self.logger.info("模型训练完成")

        # 预测分数（用于排序选股）
        self.logger.info("开始预测测试集分数")
        pred = model.predict(dataset, segment="test")  # MultiIndex: [datetime, instrument]
        pred = pred.rename("score").to_frame()
        self.logger.info(f"预测完成：shape={pred.shape}")

        # 提取标签（真实收益）用于回测
        self.logger.info("提取测试集标签（真实收益）")
        label = dataset.prepare("test").get_label()  # 同样 MultiIndex
        label = label.rename("label").to_frame()
        self.logger.info(f"标签提取完成：shape={label.shape}")

        df = pred.join(label, how="inner").reset_index()
        df.rename(columns={"datetime": "date", "instrument": "symbol"}, inplace=True)
        self.logger.info(f"预测与标签合并完成：shape={df.shape}")

        # 配置：权重方式与持有期
        top_k = int(config.get("top_k", 10))
        hold_days = int(config.get("hold_days", 5))
        weighting = str(config.get("weighting", "等权"))

        # 为了更合理的日收益累计，使用实际下一交易日收益 ret1 = close.shift(-1)/close - 1
        # 从 Qlib 读取测试区间的 close 并计算 ret1 宽表
        try:
            from qlib.data import D as _D
            _instruments = _D.instruments(handler_kwargs["instruments"])  # e.g. csi300 / csi500
            _ret_close = _D.features(
                instruments=_instruments,
                fields=["$close"],
                start_time=segments["test"][0],
                end_time=segments["test"][1],
            ).rename(columns={"$close": "close"}).dropna()

            def _ret1(s: pd.Series) -> pd.Series:
                return s.shift(-1) / s - 1

            ret1_series = _ret_close.groupby(level=1)["close"].apply(_ret1).rename("ret1")
            ret1_wide = ret1_series.unstack(level=1)
            self.logger.info(f"已计算测试区间 ret1 宽表：shape={ret1_wide.shape}")
        except Exception as _e:
            self.logger.warning(f"计算 ret1 失败，回退使用标签值作为当日收益（可能偏差较大）: {_e}")
            ret1_wide = None

        df.sort_values(["date", "score"], ascending=[True, False], inplace=True)

        # 生成持仓（简单示例：每日根据分数取前 top_k 等权，持有 hold_days）
        positions = []
        nav = []
        cash_nav = 1.0
        current_hold = {}

        for date, ddf in df.groupby("date"):
            # 轮换：卖出过期持仓
            for sym in list(current_hold.keys()):
                current_hold[sym]["days_left"] -= 1
                if current_hold[sym]["days_left"] <= 0:
                    del current_hold[sym]

            # 买入当日 top-k（权重方式：等权/分数加权）
            top = ddf.head(top_k)
            if len(top) > 0:
                if weighting == "分数加权":
                    # 将分数按当日 top 的相对值归一化为权重；若分数全相等或无效，回退至等权
                    scores = top["score"].astype(float)
                    # 移动到非负区间，避免负权重（简单稳定处理）
                    scores_adj = scores - scores.min()
                    total = float(scores_adj.sum())
                    if total <= 1e-12:
                        weights_map = {sym: 1.0 / len(top) for sym in top["symbol"].tolist()}
                    else:
                        weights_map = {sym: float(w) / total for sym, w in zip(top["symbol"], scores_adj)}
                else:
                    weights_map = {sym: 1.0 / len(top) for sym in top["symbol"].tolist()}

                for _, row in top.iterrows():
                    sym = row["symbol"]
                    if sym not in current_hold:
                        current_hold[sym] = {"weight": weights_map.get(sym, 0.0), "days_left": hold_days}

            # 当日收益：等权汇总当前持仓的标签收益
            if len(current_hold) == 0:
                day_ret = 0.0
            else:
                # 优先使用 ret1_wide 的实际下一交易日收益；若不可用则回退标签
                weights = pd.Series({s: v["weight"] for s, v in current_hold.items()})
                if ret1_wide is not None and (date in ret1_wide.index):
                    ret_today = ret1_wide.loc[date].reindex(weights.index).fillna(0)
                    day_ret = float((weights * ret_today).sum())
                else:
                    joined_label = ddf.set_index("symbol")["label"]
                    aligned = weights.reindex(joined_label.index).fillna(0)
                    day_ret = float((aligned * joined_label).sum())

            cash_nav *= (1 + day_ret)
            nav.append({"date": date, "nav": cash_nav})

            # 记录持仓示例（当日）
            for s, v in current_hold.items():
                positions.append({"date": date, "symbol": s, "weight": v["weight"]})

        nav_df = pd.DataFrame(nav).sort_values("date")
        nav_df.set_index("date", inplace=True)
        pos_df = pd.DataFrame(positions)

        self.logger.info(
            f"运行完成：交易日数={len(nav_df)}, 持仓记录数={len(pos_df)}, 期末净值={nav_df['nav'].iloc[-1]:.4f}"
        )

        return {
            "nav": nav_df["nav"],
            "positions": pos_df,
            "reason": "使用 Qlib 真实数据与模型生成结果",
        }

    def _run_rule_based(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """
        使用 Qlib 数据进行简单规则驱动的选股与回测：
        - 规则：动量分数 = 过去20个交易日的收益率（close/close.shift(20) - 1）
        - 每日根据上一交易日的动量分数排序，选取 top_k 等权，持有 hold_days
        """
        from qlib.data import D

        top_k = int(config.get("top_k", 10))
        hold_days = int(config.get("hold_days", 5))
        start_date = str(config["start_date"])  # 测试区间起始
        end_date = str(config["end_date"])      # 测试区间结束

        # 获取标的与特征（包含测试区间之前的缓冲期以便计算动量）
        instruments_pool = str(config.get("instruments", "csi300"))
        instruments = D.instruments(instruments_pool)
        cal = D.calendar(freq="day")
        # 缓冲期：在 start_date 前追溯 40 个交易日，确保能计算 20 日动量
        try:
            # 找到 start_date 在交易日历中的索引
            idx_start = np.searchsorted(cal.values, pd.Timestamp(start_date))
            idx_buf = max(0, idx_start - 40)
            calc_start = str(cal[idx_buf].date())
        except Exception:
            calc_start = start_date

        self.logger.info(f"规则驱动：读取 close 特征，区间 {calc_start}~{end_date}")
        df = D.features(instruments=instruments, fields=["$close"], start_time=calc_start, end_time=end_date)
        df = df.rename(columns={"$close": "close"}).dropna()

        # 计算 20 日动量分数（上一交易日的动量用于当天排序，避免未来函数）
        def _momentum(s: pd.Series) -> pd.Series:
            return s / s.shift(20) - 1

        mom = df.groupby(level=1)["close"].apply(_momentum).rename("mom")
        # 实际收益：次日收益率（用于净值计算）
        ret_next = df.groupby(level=1)["close"].apply(lambda s: s.shift(-1) / s - 1).rename("ret1")

        # 透视为宽表：index=date, columns=symbol
        mom_wide = mom.unstack(level=1)
        ret_wide = ret_next.unstack(level=1)

        # 对齐日期范围并去除缺失
        common_dates = mom_wide.index.intersection(ret_wide.index)
        mom_wide = mom_wide.loc[common_dates]
        ret_wide = ret_wide.loc[common_dates]

        # 每日选股与净值计算（按行处理）
        nav = []
        positions = []
        cash_nav = 1.0
        current_hold = {}

        for date in common_dates:
            # 卖出到期持仓
            for sym in list(current_hold.keys()):
                current_hold[sym]["days_left"] -= 1
                if current_hold[sym]["days_left"] <= 0:
                    del current_hold[sym]

            # 用上一交易日的动量决定当日买入
            mom_today = mom_wide.loc[date]
            mom_sorted = mom_today.sort_values(ascending=False).dropna()
            top_syms = mom_sorted.index.tolist()[:top_k]
            weight = 1.0 / max(len(top_syms), 1)
            for sym in top_syms:
                if sym not in current_hold:
                    current_hold[sym] = {"weight": weight, "days_left": hold_days}

            # 当日收益：持仓等权收益（使用 ret_wide 的当日收益）
            if len(current_hold) == 0:
                day_ret = 0.0
            else:
                weights = pd.Series({s: v["weight"] for s, v in current_hold.items()})
                ret_today = ret_wide.loc[date].reindex(weights.index).fillna(0)
                day_ret = float((weights * ret_today).sum())

            cash_nav *= (1 + day_ret)
            nav.append({"date": date, "nav": cash_nav})

            for s, v in current_hold.items():
                positions.append({"date": date, "symbol": s, "weight": v["weight"]})

        nav_df = pd.DataFrame(nav).sort_values("date")
        nav_df.set_index("date", inplace=True)
        pos_df = pd.DataFrame(positions)

        self.logger.info(
            f"规则驱动运行完成：交易日数={len(nav_df)}, 持仓记录数={len(pos_df)}, 期末净值={nav_df['nav'].iloc[-1]:.4f}"
        )

        return {
            "nav": nav_df["nav"],
            "positions": pos_df,
            "reason": "使用 Qlib 真实数据（规则驱动动量选股）",
        }

    # 回退：生成可视化演示用的合成净值与持仓
    def _run_fallback(self, config: Dict[str, Any], reason: str) -> Dict[str, Any]:
        self.logger.info("进入演示模式，生成合成净值与持仓")
        rng = np.random.default_rng(42)
        dates = pd.date_range(config["start_date"], config["end_date"], freq="B")
        mu = 0.0003  # 日均收益约 0.03%
        sigma = 0.01 # 日波动约 1%
        rets = rng.normal(mu, sigma, size=len(dates))
        nav = pd.Series(np.cumprod(1 + rets), index=dates, name="nav")

        # 生成假持仓
        symbols = [f"FAKE{i:03d}" for i in range(1, 51)]
        positions = []
        top_k = int(config.get("top_k", 10))
        for d in dates:
            pick = rng.choice(symbols, size=top_k, replace=False)
            w = 1.0 / top_k
            for s in pick:
                positions.append({"date": d, "symbol": s, "weight": w})
        pos_df = pd.DataFrame(positions)

        self.logger.info(
            f"演示数据生成完成：交易日数={len(nav)}, 持仓记录数={len(pos_df)}"
        )
        return {"nav": nav, "positions": pos_df, "reason": reason}