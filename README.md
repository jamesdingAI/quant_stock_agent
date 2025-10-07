# 量化组合与绩效系统 (Qlib + Streamlit)

本项目使用 Qlib 构建基础的量化研究与回测流程，通过 Streamlit 提供交互式配置与结果展示，并预留 RD-Agent 的集成接口以实现智能参数建议。

功能概述：
- 侧边栏对话框配置（模型、Top-K、持有期、起止日期、无风险利率等）。
- 一键检查/初始化 Qlib 数据，若数据未就绪则提供演示模式回退。
- 生成投资组合并输出关键指标（累计收益、年化收益、年化波动、夏普、最大回撤）。
- 展示净值曲线、回撤曲线、月度收益热力图、持仓示例。
- 可选集成 RD-Agent 以自动建议配置参数。

目录结构：
- `app.py`：Streamlit 应用入口。
- `src/qlib_pipeline.py`：Qlib 初始化与运行工作流，包含真实运行与演示回退。
- `src/reporting.py`：指标计算与图表绘制。
- `src/agent/rd_agent.py`：RD-Agent 占位与接口示例。
- `requirements.txt`：依赖列表。

环境准备（Windows）：
1. Python 3.10+ 建议使用虚拟环境。
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. 安装依赖：
   ```powershell
   pip install -r requirements.txt
   ```
3. 准备 Qlib 的内置数据集（中国市场示例）：
   - 安装 Qlib 后，建议使用官方脚本下载数据到默认路径：`~/.qlib/qlib_data/cn_data`
   - 常见方法（参考 Qlib 官方文档）：
     ```powershell
     # 如果未有 qlib 仓库，可先克隆
     git clone https://github.com/microsoft/qlib.git
     cd qlib
     # 运行数据下载脚本（需要 Git 与 Python 环境）
     python scripts/get_data.py qlib_data_cn --target_dir %USERPROFILE%\.qlib\qlib_data\cn_data
     ```
   - 若下载成功，Streamlit 侧边栏中 provider_uri 填写为：`%USERPROFILE%\.qlib\qlib_data\cn_data` 或保留默认 `~/.qlib/qlib_data/cn_data`。
   - 如果暂未准备好数据，应用仍可运行在“演示模式”以便预览界面。

4. 启动应用：
   ```powershell
   streamlit run app.py
   ```

RD-Agent 集成：
- 若已有 rd-agent 包或实现，您可以：
  - 将其安装到环境中，并在 `src/agent/rd_agent.py` 中引入与适配接口；或
  - 直接将实现替换 `RDAgent.suggest_config` 的逻辑，以根据历史绩效/规则/模型自动建议配置参数。

说明：
- 当前 `src/qlib_pipeline.py` 中的 Qlib 工作流为最小示例，可能随 Qlib 版本差异存在接口变化；若运行失败，系统会自动回退到演示数据以保证 UI 预览与报告生成。
- 完整的策略评估/交易成本/滑点建模等可在后续迭代中接入 Qlib 的评估组件或自定义模块。