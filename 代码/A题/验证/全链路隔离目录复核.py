"""只读冻结研究，在独立目录核验；沿用现有Conda，不声称全新环境。"""
from pathlib import Path
import sys,json,shutil,subprocess,importlib.metadata,time
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,sha256,dump_json,write_csv

OUT=ROOT/'结果/A题/00_审查修正/系统性自查_v3'
COPY=ROOT/'代码/.conda/cache/系统性自查_v3_隔离副本'

def main():
    assert Path(sys.prefix).resolve()==(ROOT/'代码/.conda/envs/mathorcup2026').resolve()
    OUT.mkdir(parents=True,exist_ok=True)
    resume='--summarize' in sys.argv
    if COPY.exists() and not resume:raise FileExistsError('独立目录已存在，不覆盖')
    folders=['代码/A题','结果/A题/01_感官评分/原始量表_v1','结果/A题/01_感官评分/原始评分来源_v4',
      '结果/A题/03_生成迁移/原量表与迁移_v1','结果/A题/03_生成迁移/延续创新_v2',
      '结果/A题/00_审查修正/联合审查落实_v2']
    files=set()
    for rel in folders:
        files.update(p for p in (ROOT/rel).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    files.update(ROOT/rel for rel in ['赛题/A题/附件/1.csv','赛题/A题/附件/4.csv','赛题/A题/附件/8.xlsx',
      '学习/A题原始数据核验/2026_v4原始品评/Raw sensory data anonymized.csv','结果/A题/00_数据审计/目标字段映射.csv'])
    # 清单引用形成显式依赖闭包，只复制存在且位于本仓库的文件。
    for manifest in [ROOT/'结果/A题/00_审查修正/联合审查落实_v2/运行记录.json',ROOT/'结果/A题/03_生成迁移/延续创新_v2/运行记录.json']:
        obj=json.loads(manifest.read_text(encoding='utf8'))
        for key in ['inputs','source_hashes']:
            files.update(ROOT/rel for rel in obj.get(key,{}))
    snapshot={p.relative_to(ROOT).as_posix():sha256(p) for p in sorted(files)}
    if not resume:
        for p in sorted(files):
            dest=COPY/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
            assert sha256(dest)==snapshot[p.relative_to(ROOT).as_posix()]
        runs=[]
        for name in ['核验原始量表.py','核验第三问延续创新.py','核验联合审查落实.py']:
            start=time.perf_counter()
            p=subprocess.run([sys.executable,'-X','utf8',str(COPY/'代码/A题/验证'/name)],cwd=COPY,capture_output=True,text=True,encoding='utf8')
            (OUT/(name+'.log')).write_text(p.stdout+'\n'+p.stderr,encoding='utf8')
            runs.append(dict(checker=name,exit_code=p.returncode,seconds=time.perf_counter()-start))
            print(name,p.returncode,flush=True)
    else:
        runs=pd.read_csv(OUT/'隔离复核执行记录.csv').to_dict('records')
        # 汇总阶段文件名修正后续跑，先证明所有输入与代码仍与隔离副本一致。
        outputs={'独立核验.json','凸优化独立核验.csv','数据与指标独立核验.csv','评估器留出误差.csv'}
        for p in files:
            if p==Path(__file__) or p.name in outputs:continue
            assert sha256(COPY/p.relative_to(ROOT))==sha256(p),str(p)
    for name in ['核验原始量表.py','核验第三问延续创新.py','核验联合审查落实.py']:
        log=OUT/(name+'.log')
        if log.exists():(OUT/(name+'_日志.txt')).write_bytes(log.read_bytes())
    assert snapshot=={p.relative_to(ROOT).as_posix():sha256(p) for p in sorted(files)},'原研究被修改'
    write_csv(pd.DataFrame(runs),OUT/'隔离复核执行记录.csv')
    # 第二问与生成阶段只读产物完整性；不冒充本轮完整重训练。
    manifests=['结果/A题/02_化合物风味分析/关联_v1/第二问运行记录.json',
        '结果/A题/02_化合物风味分析/稳定性深化_v1/运行记录.json',
        '结果/A题/02_化合物风味分析/因果证据补强_v2/运行记录.json',
        '结果/A题/03_生成迁移/有界对照_v2/运行记录.json']
    integrity=[]
    for rel in manifests:
        p=ROOT/rel;obj=json.loads(p.read_text(encoding='utf8'))
        for name,digest in obj.get('artifacts',{}).items():
            target=p.parent/name
            integrity.append(dict(manifest=rel,artifact=name,exists=target.is_file(),hash_match=target.is_file() and sha256(target)==digest))
    write_csv(pd.DataFrame(integrity),OUT/'前序产物完整性.csv')
    # 直接复核1000次候选频率和集合稳定性；各轮记录来自现有数组。
    stable=ROOT/'结果/A题/02_化合物风味分析/稳定性深化_v1'
    a=np.load(stable/'千次重采样记录.npz')
    dump_json(OUT/'第二问数组结构.json',{k:list(a[k].shape) for k in a.files})
    dump_json(OUT/'隔离复核结果.json',dict(passed=all(r['exit_code']==0 for r in runs) and all(r['hash_match'] for r in integrity),
        scope='separate_working_directory_existing_conda_not_clean_environment_or_full_retraining',
        copied_files=len(files),copied_bytes=sum(p.stat().st_size for p in files),original_files_unchanged=True,
        runs=runs,artifact_checks=len(integrity),artifact_failures=[r for r in integrity if not r['hash_match']],
        source_hashes=snapshot,versions={n:importlib.metadata.version(n) for n in ['numpy','pandas','scipy','scikit-learn','joblib']},
        interpreter=sys.executable,isolated_root=str(COPY),script_sha256=sha256(Path(__file__))))

if __name__=='__main__':main()
