import os
from docx import Document
from docx.shared import Pt
from docx.oxml.ns import qn
from docx.enum.text import WD_ALIGN_PARAGRAPH


def main():
    os.makedirs("scripts", exist_ok=True)

    doc = Document()

    # Set default font to a Chinese-friendly font
    style = doc.styles["Normal"]
    style.font.name = "微软雅黑"
    style._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
    style.font.size = Pt(11)

    # Title
    title = doc.add_heading("基于Qlib开发量化因子模型窗口版 - 项目说明", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # 1. 项目概述
    doc.add_heading("1. 项目概述", level=1)
    doc.add_paragraph("本项目基于 Qlib 与 Streamlit 构建量化因子模型的窗口化应用，提供端到端的回测与可视化报告。界面采用六步分栏：数据、特征、标签、模型、策略、评估。")
    for item in [
        "端到端管线：QlibEngine 统一管理数据加载、特征与标签构建、模型训练与预测、组合回测与可视化。",
        "收益计算修正：回测路径采用次日真实收益 ret1 进行净值累积，避免同日收益的未来函数问题。",
        "权重方式：支持 等权 与 分数加权 两种组合建仓方式。",
        "缓存与刷新：引入 st.cache_data；配置变化自动提示清空结果，并提供‘刷新并重新运行’按钮。",
        "模型选项：内置 LightGBM、XGBoost、线性模型（OLS/Ridge/Lasso/NNLS），并暴露关键超参数以便调优。",
        "报告视图：净值曲线、回撤曲线、月度收益热力图、持仓示例，支持导出净值 CSV。",
    ]:
        doc.add_paragraph(item, style="List Bullet")

    # 2. 如何应用 Qlib 进行开发与测试
    doc.add_heading("2. 如何应用 Qlib 进行开发与测试", level=1)
    doc.add_paragraph("应用通过侧边栏初始化 Qlib 数据，并在主界面配置股票池与时间区间、特征与标签、模型与策略后，一键生成组合与绩效报告。")
    for item in [
        "数据初始化：在侧边栏设置 provider_uri（默认 ~/.qlib/qlib_data/cn_data），点击‘检查/初始化 Qlib 数据’。",
        "数据样例：若 Qlib 就绪，可查看 csi300 的 $close/$volume 等基础行情字段样例。",
        "时间与股票池：支持训练/验证/测试三段时间与 csi300/csi500/all 股票池配置。",
        "标签构建：默认回归任务，ret_next_N = close.shift(-N)/close - 1；回测采用 ret1 作为次日真实收益。",
        "模型训练：根据选择的模型（LightGBM/XGBoost/线性）与超参进行 fit；失败时可回退到规则驱动动量选股（演示模式）。",
        "组合与权重：Top-K 与持有天数可调，权重支持等权或分数加权。",
        "运行与缓存：点击‘运行’生成结果；不同配置通过键值哈希分开缓存；‘刷新并重新运行’可清空缓存。",
        "验证建议：更换股票池、权重方式、预测天数，观察净值与热力图差异，进行端到端回归验证。",
    ]:
        doc.add_paragraph(item, style="List Bullet")

    # 3. 为成功运行 Qlib 的 Python 环境调整
    doc.add_heading("3. 为成功运行 Qlib 的 Python 环境调整", level=1)
    doc.add_paragraph("为避免在部分环境中 setuptools_scm 的运行期版本检测导致导入异常，本项目在 app.py 顶部设置了以下环境变量：")
    code_lines = [
        "os.environ.setdefault(\"SETUPTOOLS_SCM_PRETEND_VERSION_FOR_PYQLIB\", \"0.9.8\")",
        "os.environ.setdefault(\"SETUPTOOLS_SCM_PRETEND_VERSION\", \"0.9.8\")",
        "os.environ.setdefault(\"SETUPTOOLS_SCM_PRETEND_VERSION_FOR_QLIB\", \"0.9.8\")",
    ]
    for line in code_lines:
        p = doc.add_paragraph()
        run = p.add_run(line)
        run.font.name = "Consolas"
        run._element.rPr.rFonts.set(qn("w:eastAsia"), "Consolas")
        run.font.size = Pt(10)
    for item in [
        "路径设置：将 src 目录加入 sys.path 以便导入本地模块。",
        "依赖要求：pyqlib、streamlit、pandas、numpy、plotly、scikit-learn、scipy、lightgbm、xgboost 等。",
        "Windows 注意事项：确保虚拟环境可用，端口未被占用（如 8501/8502/8503），文件路径使用绝对路径。",
    ]:
        doc.add_paragraph(item, style="List Bullet")

    # 4. 是否调整了 Qlib 库
    doc.add_heading("4. 是否调整了 Qlib 库", level=1)
    doc.add_paragraph("未对 Qlib 源码进行改动。本项目通过设置环境变量规避版本检测问题，按官方接口使用贡献模型（contrib model）与数据访问（D.features/D.instruments）。若依赖缺失导致模型导入失败，应用会提示并在需要时回退到规则驱动演示模式，不影响 Qlib 库本身。")

    # 5. 运行方式
    doc.add_heading("5. 运行方式", level=1)
    for item in [
        "在项目根目录执行：streamlit run app.py",
        "浏览器访问提示的本地地址（如 http://localhost:8503/），按界面六步配置并点击‘运行’。",
        "若需清空缓存，请点击‘刷新并重新运行（清空缓存）’按钮。",
        "可在‘评估’页导出净值 CSV 并查看各类图表。",
    ]:
        doc.add_paragraph(item, style="List Bullet")

    # 6. 后续扩展建议
    doc.add_heading("6. 后续扩展建议", level=1)
    for item in [
        "增加 CatBoost、MLP、LSTM 等模型支持，并在 UI 中暴露关键超参数。",
        "加入一键并行对比多个配置（股票池/模型/预测期/权重方式），输出对比报告。",
        "扩展再平衡逻辑：持仓期间按权重每日再归一化或按周期滚动再平衡。",
    ]:
        doc.add_paragraph(item, style="List Bullet")

    out_path = os.path.join("scripts", "项目说明.docx")
    doc.save(out_path)
    print(f"说明文档已生成：{out_path}")


if __name__ == "__main__":
    main()