"""下载2024年原作者公开补充表，仅用于原始评分/尺度元数据核查。"""
from __future__ import annotations

import hashlib
import http.client
import json
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[3]
URL = "https://zenodo.org/records/10653704/files/Supplemental%20Files%20and%20Figure%20source%20files.xlsx?download=1"
EXPECTED_MD5 = "52645e38d90aafda272532e19e2fea1c"


def main():
    cache = ROOT / "代码/.conda/downloads/原始补充数据.partial"
    cache.parent.mkdir(parents=True, exist_ok=True)
    output = ROOT / "学习/A题原始数据核验/2024_原始补充数据.xlsx"
    for attempt in range(5):
        offset = cache.stat().st_size if cache.exists() else 0
        headers = {"User-Agent": "MathorCup-data-provenance/1.0"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        try:
            with urlopen(Request(URL, headers=headers), timeout=30) as response:
                append = offset > 0 and response.status == 206
                with cache.open("ab" if append else "wb") as stream:
                    while True:
                        try:
                            chunk = response.read(65536)
                        except http.client.IncompleteRead as exc:
                            stream.write(exc.partial)
                            break
                        if not chunk:
                            break
                        stream.write(chunk)
            data = cache.read_bytes()
            if hashlib.md5(data).hexdigest() == EXPECTED_MD5:
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_bytes(data)
                metadata = {"source_url": URL, "record": "https://zenodo.org/records/10653704",
                            "article": "https://doi.org/10.1038/s41467-024-46346-0", "published_year": 2024,
                            "downloaded_at": "2026-10-24", "bytes": len(data), "md5": EXPECTED_MD5,
                            "sha256": hashlib.sha256(data).hexdigest(),
                            "purpose": "仅核查原始感官评分及标准化元数据，不使用作者模型代码",
                            "rights": "原始数据权利归原作者；来源许可以Zenodo记录为准；不另加开源许可"}
                (output.parent / "来源记录.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
                print(json.dumps(metadata, ensure_ascii=False), flush=True)
                return
            print(f"第{attempt + 1}次传输尚未通过校验，缓存{len(data)}字节", flush=True)
        except (OSError, http.client.HTTPException) as exc:
            print(f"第{attempt + 1}次来源传输中断：{exc}", flush=True)
    raise RuntimeError("来源下载未通过校验，不得将本地不完整文件当作原始数据证据")


if __name__ == "__main__":
    main()
