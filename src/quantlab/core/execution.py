# src/quantlab/core/execution.py
from dataclasses import dataclass

@dataclass
class ExecutionConfig:
    fill_on: str = "next_open"   # "next_open" | "close"
    fee_bps: float = 5.0         # 편도 수수료 (bps)
    slippage_bps: float = 5.0    # 슬리피지 (bps)

    @property
    def fee_frac(self) -> float:
        return self.fee_bps / 10_000.0

    @property
    def slip_frac(self) -> float:
        return self.slippage_bps / 10_000.0

    @property
    def total_cost_frac(self) -> float:
        return self.fee_frac + self.slip_frac
