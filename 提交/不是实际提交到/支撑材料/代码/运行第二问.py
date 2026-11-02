"""第二问：节点/图、条件稳定性、折外诊断和逐项化学证据。"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if Path(sys.prefix).resolve() != (ROOT / "代码/.conda/envs/mathorcup2026").resolve():
    raise RuntimeError("必须使用本仓库专属Conda环境")
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "代码/.conda/cache/matplotlib"))
from 数据处理.准备数据 import prepare, sha256, dump_json, git_head
from 图解释.身份与图 import build_identity_graph
from 图解释.关键因素 import run_statistics

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "代码/A题/配置/第二问配置.json")
    parser.add_argument("--graph-only", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    output = ROOT / config["output_dir"]
    if (output / "第二问运行记录.json").exists():
        raise FileExistsError("已完成版本不可覆盖；仅重绘请使用汇总脚本")
    output.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    sources = {p.relative_to(ROOT).as_posix(): sha256(p) for p in (ROOT / config["data_dir"]).iterdir() if p.is_file()}
    # 单独核对数据，不改第一问的历史产物。
    q1_config = json.loads((ROOT / config["q1_config"]).read_text(encoding="utf-8"))
    data = prepare(q1_config, output / "数据核对")
    graph = build_identity_graph(config, data["features"], data["x_frame"], output)
    print(f"节点映射完成：{len(graph['nodes'])}；主图边数：{graph['graph'].number_of_edges()}", flush=True)
    if args.graph_only:
        return
    statistics = run_statistics(data, graph, config, output)
    for relative, digest in sources.items():
        assert sha256(ROOT / relative) == digest, f"原始附件变化：{relative}"
    dump_json(output / "第二问运行记录.json", {
        "version": config["version"], "date": "2026-10-24", "seconds": time.perf_counter() - start,
        "git_head_at_start": git_head(), "config": config, "config_sha256": sha256(args.config),
        "features": data["features"], "targets": data["targets"], "eligible_compounds": statistics["eligible_count"],
        "reference_spec": statistics["reference_spec"], "q1_oof_reconstruction": statistics["q1_oof_reconstruction"],
        "source_hashes": sources, "q1_model_sha256": sha256(ROOT / config["q1_dir"] / "感官预测模型.joblib"),
        "code_hashes": {p.relative_to(ROOT).as_posix(): sha256(p) for p in (ROOT / "代码/A题").rglob("*.py")},
        "artifacts": {p.relative_to(output).as_posix(): sha256(p) for p in output.rglob("*") if p.is_file()},
    })
    print(f"第二问统计计算完成，用时{time.perf_counter() - start:.1f}秒", flush=True)

if __name__ == "__main__":
    main()
