"""当前真实量表预测入口：校验输入、冻结模型及输出契约，不重新训练。"""
from pathlib import Path
import argparse
import csv
import json
import sys

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT, sha256
from 评分预测.原始量表建模 import CFG, grade


def predict(input_path, output_path):
    if Path(sys.prefix).resolve() != (ROOT/'代码/.conda/envs/mathorcup2026').resolve():
        raise RuntimeError('必须使用仓库专属Conda环境')
    input_path, output_path = Path(input_path).resolve(), Path(output_path).resolve()
    sidecar = output_path.with_suffix('.json')
    if not output_path.is_relative_to((ROOT/'结果/A题').resolve()):
        raise ValueError('预测产物必须放在结果/A题下')
    if output_path.suffix.lower() != '.csv':
        raise ValueError('输出须为CSV文件')
    if input_path in [output_path, sidecar] or output_path.exists() or sidecar.exists():
        raise FileExistsError('禁止覆盖输入、已有CSV或同名JSON')
    cfg = json.loads(CFG.read_text(encoding='utf-8'))
    model_dir = ROOT/cfg['output_dir']
    manifest = json.loads((model_dir/'运行记录.json').read_text(encoding='utf-8'))
    model_path = model_dir/'真实量表感官预测模型.joblib'
    if sha256(model_path) != manifest['artifacts'][model_path.name]:
        raise ValueError('模型哈希与冻结运行记录不一致')
    if not json.loads((model_dir/'独立核验.json').read_text(encoding='utf-8'))['passed']:
        raise ValueError('模型尚未通过独立核验')
    # 仅载入仓库内已核对的自有模型；不接受外部joblib路径。
    bundle = joblib.load(model_path)
    before = sha256(input_path)
    with input_path.open(encoding='utf-8-sig', newline='') as f:
        header = next(csv.reader(f), [])
    if not header or len(header) != len(set(header)):
        raise ValueError('输入为空或包含重复列名')
    if any(not h or h != h.strip() for h in header):
        raise ValueError('列名不能为空或包含首尾空白')
    frame = pd.read_csv(input_path, dtype={'beer': str})
    if frame.empty or 'beer' not in frame:
        raise ValueError('需要非空样本及beer列')
    if frame.beer.isna().any() or frame.beer.str.strip().eq('').any() or not frame.beer.is_unique:
        raise ValueError('beer须非空且唯一')
    features, targets = bundle['features'], bundle['targets']
    extra = sorted(set(frame)-set(features)-{'beer', 'beer_id', 'tasting_category_fine'})
    if extra:
        raise ValueError(f'未知列名，请先核对字段映射：{extra}')
    X = frame.reindex(columns=features).apply(pd.to_numeric, errors='raise').to_numpy(float)
    if np.isinf(X).any() or np.isnan(X).all(axis=1).any():
        raise ValueError('拒绝无穷值或全部特征缺失的样本')
    original_path = ROOT/'赛题/A题/附件/1.csv'
    if sha256(original_path) != manifest['source_x_sha256']:
        raise ValueError('训练输入已变化，无法可靠判断训练样本身份')
    original = pd.read_csv(original_path, dtype={'beer': str}).set_index('beer')
    reference = original[features].to_numpy(float)
    missing = np.isnan(X).mean(axis=1)
    outside = ((X < np.nanmin(reference, axis=0)) | (X > np.nanmax(reference, axis=0))).sum(axis=1)
    kinds = []
    for i, beer in enumerate(frame.beer):
        if beer not in original.index:
            kinds.append('new_input_prediction')
        elif np.array_equal(original.loc[beer, features].to_numpy(float), X[i], equal_nan=True):
            kinds.append('training_sample_fitted_not_oof')
        else:
            kinds.append('modified_known_sample_prediction')
    with threadpool_limits(limits=1):
        P = np.clip(bundle['pipeline'].predict(X), 0, 6)
    if not np.isfinite(P).all() or P.shape != (len(frame), len(targets)):
        raise ValueError('模型输出非有限值或维度不匹配')
    # 20%仅为当前压力测试覆盖边界；此标记不是置信概率或拒绝阈值。
    result = pd.DataFrame({
        'beer': np.repeat(frame.beer.to_numpy(), len(targets)),
        'target': np.tile(targets, len(frame)), 'prediction_0_6': P.ravel(),
        'prediction_grade_0_6': grade(P).ravel(), 'raw_scale_verified': True,
        'prediction_kind': np.repeat(kinds, len(targets)),
        'missing_feature_fraction': np.repeat(missing, len(targets)),
        'outside_training_range_count': np.repeat(outside, len(targets)),
        'beyond_random_missing_stress_rate': np.repeat(missing > .2, len(targets)),
        'input_quality_warning': np.repeat((missing > .2) | (outside > 0), len(targets)),
    })
    if sha256(input_path) != before:
        raise ValueError('处理期间输入发生变化')
    record = {
        'model_sha256': sha256(model_path), 'input_sha256': before,
        'code_sha256': sha256(Path(__file__)), 'prediction_rows': len(result),
        'score_scale': 'predicted_panel_mean_0_6',
        'grade_semantics': 'nearest_integer_half_up_of_predicted_panel_mean',
        'missing_columns': [f for f in features if f not in frame],
        'missing_targets': ['A_acetaldehyde_unmapped', 'F_acetaldehyde_unmapped'],
        'quality_flags_are_not_confidence_or_physical_validation': True,
        'partial_missingness_does_not_imply_mechanism_covered_by_random_stress_test': True,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    created = []
    try:
        with output_path.open('x', encoding='utf-8-sig', newline='') as f:
            created.append(output_path)
            result.to_csv(f, index=False)
        record['output_sha256'] = sha256(output_path)
        with sidecar.open('x', encoding='utf-8') as f:
            created.append(sidecar)
            json.dump(record, f, ensure_ascii=False, indent=2, allow_nan=False)
    except Exception:
        # 仅清理本次独占创建的两个文件，不删除目录或用户已有文件。
        for path in created:
            path.unlink()
        raise
    return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(predict(args.input, args.output), ensure_ascii=False, indent=2))
