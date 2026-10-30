"""汇集A题现有代码、配置和代表性结果，不复制赛题原始数据。"""
from pathlib import Path
import hashlib
import json
import shutil

ROOT = Path(__file__).resolve().parents[3]
DEST = ROOT / '提交/不是实际提交到/支撑材料'

# 保持仓库相对路径，以便识别内部依赖；不声称该子集已完成独立复现。
code_dirs = ['数据处理', '评分预测', '图解释', '生成迁移', '配置', '环境']
entries = []
for name in code_dirs:
    source = ROOT / '代码/A题' / name
    for path in source.rglob('*'):
        if not path.is_file() or '__pycache__' in path.parts or path.suffix.lower() not in {'.py', '.json', '.yml', '.txt', '.md'}:
            continue
        entries.append(path)
entries.extend([ROOT/'代码/A题/README.md', ROOT/'代码/A题/运行第一问.py', ROOT/'代码/A题/运行第二问.py'])
for rel in [
    '结果/A题/01_感官评分/缺失与尾部改进_v1/场景汇总.csv',
    '结果/A题/01_感官评分/缺失与尾部改进_v1/逐等级指标.csv',
    '结果/A题/01_感官评分/缺失与尾部改进_v1/逐折指标.csv',
    '结果/A题/01_感官评分/缺失与尾部改进_v1/全量训练选择.json',
    '结果/A题/02_化合物风味分析/关联_v1/逐维Top3统计候选.csv',
    '结果/A题/02_化合物风味分析/关联_v1/逐维Top3与化学证据卡.csv',
    '结果/A题/02_化合物风味分析/关联_v1/逐维集合稳定性.csv',
    '结果/A题/02_化合物风味分析/关联_v1/共表达图边.csv',
    '结果/A题/02_化合物风味分析/当前同规格证据视图_v1/当前固定Ridge证据_唯一口径.csv',
    '结果/A题/03_生成迁移/竞争风格收益预算_v1/逐源结果.csv',
    '结果/A题/03_生成迁移/竞争风格收益预算_v1/方法汇总.csv',
    '结果/A题/03_生成迁移/竞争风格收益预算_v1/采用方案110项条件账本.csv',
    '结果/A题/03_生成迁移/竞争风格收益预算_v1/候选与画像.npz',
    '结果/A题/03_生成迁移/竞争风格收益预算_v1/全量11款交付/11款化合物谱.csv',
    '结果/A题/03_生成迁移/竞争风格收益预算_v1/全量11款交付/11款50维预测画像.csv',
    '结果/A题/03_生成迁移/竞争风格收益预算_v1/全量11款交付/谱与画像对应索引.csv',
    '结果/A题/03_生成迁移/竞争风格收益预算_v1/全量11款交付/55项缺陷条件账本.csv',
    '结果/A题/03_生成迁移/最小改动酸类对照_v1/带外修正交付/候选谱.npz',
    '结果/A题/03_生成迁移/最小改动酸类对照_v1/带外修正交付/修正谱原量表预测.npz',
    '结果/A题/03_生成迁移/最小改动酸类对照_v1/带外修正交付/谱与画像对应索引.csv',
]:
    entries.append(ROOT/rel)
assert all(p.is_file() for p in entries), [str(p) for p in entries if not p.is_file()]
DEST.mkdir(parents=True, exist_ok=True)
manifest = []
for path in entries:
    rel = path.relative_to(ROOT)
    target = DEST / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, target)
    manifest.append(dict(path=rel.as_posix(), bytes=target.stat().st_size,
                         sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
(DEST/'文件清单.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')
(DEST/'使用说明.txt').write_text('A题支撑材料\n\n代码、配置和结果保留仓库相对路径。赛题原始数据未包含，运行前需按代码中的路径提供原始附件及必要的补充数据。结果文件为既有实验产物，训练拟合、留出评价和全量展示不可混用。依赖见代码/A题/环境；本材料未通过独立干净环境的完整复现验证。\n第三问候选为统计模型结果，完整物理条件与感官效果仍需核实。\n文件清单.json记录每个复制文件的大小和SHA-256。\n',encoding='utf8')
print('files',len(manifest),'bytes',sum(x['bytes'] for x in manifest))
