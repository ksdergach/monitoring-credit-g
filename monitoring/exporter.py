"""Экспортёр метрик модели для Prometheus.

Отдаёт метрики выбранного сценария из artifacts/metrics.json (их считает ноутбук)
на http://127.0.0.1:8000/metrics. Сценарий хранится в monitoring/scenario.txt.

Запуск сервера:
    python monitoring/exporter.py serve
Переключение сценария (control, age_plus_5, bad_60, both):
    python monitoring/exporter.py set bad_60
"""
import argparse
import json
import re
import time
from pathlib import Path

from prometheus_client import start_http_server
from prometheus_client.core import REGISTRY, GaugeMetricFamily

HERE = Path(__file__).resolve().parent
METRICS_FILE = HERE.parent / "artifacts" / "metrics.json"
CONFIG_FILE = HERE.parent / "artifacts" / "config.json"
RULES_FILE = HERE / "prometheus" / "rules.yml"
SCENARIO_FILE = HERE / "scenario.txt"
DEFAULT_SCENARIO = "control"


def load_metrics():
    return json.loads(METRICS_FILE.read_text(encoding="utf-8"))


def current_scenario():
    return SCENARIO_FILE.read_text(encoding="utf-8").strip() if SCENARIO_FILE.exists() else DEFAULT_SCENARIO


class ModelCollector:
    """Метрики читаются при каждом запросе Prometheus, поэтому смена сценария видна сразу."""

    def collect(self):
        metrics = load_metrics()
        scenario = current_scenario()
        m = metrics[scenario]

        info = GaugeMetricFamily("model_scenario", "Активный сценарий (1 — включён)", labels=["scenario"])
        for name in metrics:
            info.add_metric([name], 1.0 if name == scenario else 0.0)
        yield info

        yield GaugeMetricFamily("model_f1", "F1 по классу good в окне мониторинга", value=m["f1_good"])

        psi = GaugeMetricFamily("model_feature_psi", "PSI признака относительно эталона, 10 интервалов", labels=["feature"])
        for feature, value in m["feature_psi"].items():
            psi.add_metric([feature], value)
        yield psi

        yield GaugeMetricFamily(
            "model_prediction_drift_pvalue",
            "p-value теста Колмогорова-Смирнова: вероятности модели против эталона",
            value=m["proba_pvalue"],
        )


def check_thresholds():
    """Пороги в rules.yml должны совпадать с теми, что обоснованы в ноутбуке (config.json)."""
    config = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
    rules = RULES_FILE.read_text(encoding="utf-8")
    expected = {r"model_feature_psi >= ([0-9.]+)": config["psi_warning"], r"model_f1 < ([0-9.]+)": config["f1_critical"]}
    for pattern, value in expected.items():
        found = re.search(pattern, rules)
        actual = float(found.group(1)) if found else None
        status = "совпадает" if actual == value else f"НЕ СОВПАДАЕТ с rules.yml ({actual})"
        print(f"порог {pattern.split()[0]}: {value} из config.json — {status}")


def serve(port):
    check_thresholds()
    REGISTRY.register(ModelCollector())
    start_http_server(port, addr="127.0.0.1")
    print(f"экспортёр: http://127.0.0.1:{port}/metrics, сценарий: {current_scenario()}")
    while True:
        time.sleep(3600)


def set_scenario(name):
    names = list(load_metrics())
    if name not in names:
        raise SystemExit(f"неизвестный сценарий {name!r}, доступны: {', '.join(names)}")
    SCENARIO_FILE.write_text(name + "\n", encoding="utf-8")
    print(f"сценарий: {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    serve_cmd = sub.add_parser("serve", help="запустить экспортёр")
    serve_cmd.add_argument("--port", type=int, default=8000)
    set_cmd = sub.add_parser("set", help="переключить сценарий")
    set_cmd.add_argument("scenario")
    args = parser.parse_args()
    if args.command == "serve":
        serve(args.port)
    else:
        set_scenario(args.scenario)
