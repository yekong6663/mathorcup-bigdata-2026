"""固定下载原作者v4新增匿名原始评分，不读取或执行其建模代码。"""
from pathlib import Path
from urllib.request import urlopen, Request
import hashlib
import json

ROOT = Path(__file__).resolve().parents[3]
URL = 'https://zenodo.org/records/23624915/files/Raw%20sensory%20data%20anonymized.csv?download=1'
MD5 = 'a8f911d8c0061e096abf3b087678e164'


def main():
    folder = ROOT / '学习/A题原始数据核验/2026_v4原始品评'
    folder.mkdir(exist_ok=True)
    target = folder / 'Raw sensory data anonymized.csv'
    used_url = URL
    if target.exists():
        data = target.read_bytes()
    else:
        for used_url in [URL, 'https://zenodo.org/api/records/23624915/files/Raw%20sensory%20data%20anonymized.csv/content']:
            try:
                data = urlopen(Request(used_url, headers={'User-Agent': 'MathorCup-provenance/1.0'}), timeout=40).read()
                break
            except (TimeoutError, OSError):
                if '/api/' in used_url:
                    raise
    assert hashlib.md5(data).hexdigest() == MD5, '下载内容不符，禁止使用'
    if not target.exists():
        target.write_bytes(data)
    record = {'record': 'https://zenodo.org/records/23624915', 'source_url': URL,
              'published': '2026-10-24', 'downloaded': '2026-10-25', 'md5': MD5,
              'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data),
              'purpose': '仅提取原始品评标签及核实标准化；不采用作者建模代码'}
    (folder / '来源记录.json').write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(record, ensure_ascii=False))


if __name__ == '__main__':
    main()
