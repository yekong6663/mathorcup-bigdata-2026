"""第一问入口：数据准备、嵌套交叉验证与新样本预测。"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXPECTED_ENV = ROOT / "代码/.conda/envs/mathorcup2026"
if Path(sys.prefix).resolve() != EXPECTED_ENV.resolve():
    raise RuntimeError("请使用本仓库专属Conda环境，不使用系统Python或base")
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "代码/.conda/cache/matplotlib"))

from 数据处理.准备数据 import prepare
from 评分预测.基线流程 import predict, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "train", "predict"])
    parser.add_argument("--config", type=Path)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    default_name = "第一问稳健配置.json" if args.command == "predict" else "第一问配置.json"
    config_path = (args.config or ROOT / "代码/A题/配置" / default_name).resolve()
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    output = ROOT / config["output_dir"]
    if args.command == "predict":
        if args.input is None or args.output is None:
            parser.error("predict必须指定--input及--output")
        for source in (ROOT / config["data_dir"]).iterdir():
            if args.output.resolve() == source.resolve():
                raise ValueError("不能覆盖原始附件")
        predict(output / "感官预测模型.joblib", args.input.resolve(), args.output.resolve())
    else:
        if args.command == "train" and (output / "实验运行记录.json").exists():
            raise FileExistsError("已有实验版本不得覆盖，请建立新配置与输出版本")
        data = prepare(config, output)
        print(json.dumps(data["summary"], ensure_ascii=False, indent=2), flush=True)
        if args.command == "train":
            train(data, config, config_path, output)


if __name__ == "__main__":
    main()
