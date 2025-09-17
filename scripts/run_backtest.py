# scripts/run_backtest.py
import argparse
import sys

from quantlab.core.config import load_config
from quantlab.core.registry import get_strategy, get_provider, get_metric
from quantlab.core.engine import PortfolioEngine
from quantlab.core.execution import ExecutionConfig

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cfgs", nargs="+",
        default=[
            "configs/base.yaml",
            "configs/strat/xs_mom_topn.yaml",
            "configs/local.yaml"
        ],
        help="적용할 YAML 파일 리스트 (앞에서부터 순서대로 merge)"
    )
    args = parser.parse_args()

    # 1) 설정 로딩 (여러 yaml merge)
    cfg = load_config(*args.cfgs)

    # 2) 데이터 가져오기
    ProviderCls = get_provider(cfg["run"]["provider"])
    provider = ProviderCls()
    prices = provider.get_prices(
        cfg["universe"]["tickers"],
        cfg["run"]["start"],
        cfg["run"]["end"],
    )

    # 3) 전략 인스턴스 생성
    StratCls = get_strategy(cfg["run"]["strategy"])
    strat = StratCls(**(cfg.get("strategy_params") or {}), cfg_all=cfg)

    # 4) 타겟 비중 계산
    W = strat.build_weights(prices)

    # 5) 포트폴리오 시뮬레이션 실행
    exec_cfg = ExecutionConfig(**cfg["run"]["exec"])
    engine = PortfolioEngine(prices, exec_cfg, init_cash=cfg["run"]["init_cash"])
    result = engine.simulate(W)

    # 6) 지표 계산 & 저장
    for metric_name in cfg["run"]["metrics"]:
        MetricCls = get_metric(metric_name)
        metric = MetricCls()
        series = metric.series(result)
        out_path = f"reports/{metric_name}.csv"
        series.to_csv(out_path, encoding="utf-8-sig")
        print(f"Saved metric: {out_path}")

if __name__ == "__main__":
    sys.exit(main())
