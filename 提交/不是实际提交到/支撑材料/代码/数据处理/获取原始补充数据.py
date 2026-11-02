"""恢复Git忽略的作者公开数据依赖；固定来源、大小及SHA-256，拒绝替换不匹配文件。"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[3]


def validate(path, record):
    if path.stat().st_size != record['bytes']:
        raise ValueError('原始补充数据大小不匹配')
    if hashlib.sha256(path.read_bytes()).hexdigest() != record['sha256']:
        raise ValueError('原始补充数据SHA-256不匹配')
    with path.open('rb') as stream:
        if stream.read(4) != b'PK\x03\x04':
            raise ValueError('原始补充数据不是预期的XLSX容器')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-download', action='store_true', help='已有文件正确时也独立下载验证，不覆盖原文件')
    args = parser.parse_args()
    if Path(sys.prefix).resolve() != (ROOT/'代码/.conda/envs/mathorcup2026').resolve():
        raise RuntimeError('必须使用本仓库专属Conda环境')
    folder = ROOT/'学习/A题原始数据核验'
    record_path = folder/'来源记录.json'
    record = json.loads(record_path.read_text(encoding='utf-8'))
    target = folder/'2024_原始补充数据.xlsx'
    existed = target.exists()
    if existed:
        validate(target, record)
    downloaded = False
    if not existed or args.verify_download:
        temp_dir = ROOT/'代码/.conda/tmp'
        temp_dir.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(prefix='mathorcup_source_', suffix='.xlsx', dir=temp_dir)
        temp_path = Path(name)
        try:
            request = urllib.request.Request(record['source_url'], headers={'User-Agent': 'MathorCup-reproducibility/1.0'})
            with os.fdopen(fd, 'wb') as dest, urllib.request.urlopen(request, timeout=40) as response:
                total = 0
                while chunk := response.read(256*1024):
                    total += len(chunk)
                    if total > record['bytes']:
                        raise ValueError('远程文件超过固定大小，停止写入')
                    dest.write(chunk)
            validate(temp_path, record)
            downloaded = True
            if not existed:
                # 排他创建；即使文件在下载期间出现，也不会覆盖。
                with target.open('xb') as dest, temp_path.open('rb') as source:
                    shutil.copyfileobj(source, dest)
                validate(target, record)
        finally:
            if temp_path.exists():
                temp_path.unlink()
    out = ROOT/'结果/A题/00_审查修正'
    out.mkdir(parents=True, exist_ok=True)
    result = {'passed': True, 'target': target.relative_to(ROOT).as_posix(),
              'source_url': record['source_url'], 'bytes': record['bytes'], 'sha256': record['sha256'],
              'existing_file_verified': existed, 'independent_download_verified': downloaded,
              'existing_file_overwritten': False,
              'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'source_record_sha256': hashlib.sha256(record_path.read_bytes()).hexdigest()}
    (out/'复现依赖核验.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
