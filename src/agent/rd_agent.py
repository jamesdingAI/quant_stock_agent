"""
RD-Agent 集成占位示例。

如果您有现成的 rd-agent 包或实现，可将其安装并在此适配接口：
- 提供 RDAgent.suggest_config(config) 方法，根据当前状态或历史绩效自动调整参数。
"""

from typing import Dict, Any


class RDAgent:
    def __init__(self) -> None:
        # 这里可初始化您的智能体，如加载策略、模型、规则等
        pass

    def suggest_config(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """
        输入当前配置，输出建议配置。这里给出简单示例：
        - 若持有天数过短则适度调大；
        - 根据 Top-K 初值进行轻微微调；
        您可以替换为真实的智能体逻辑。
        """
        new_cfg = dict(config)
        hold_days = int(new_cfg.get("hold_days", 5))
        top_k = int(new_cfg.get("top_k", 10))

        # 简单规则示例
        if hold_days < 3:
            new_cfg["hold_days"] = 5
        if top_k < 8:
            new_cfg["top_k"] = 8
        elif top_k > 30:
            new_cfg["top_k"] = 30

        return new_cfg