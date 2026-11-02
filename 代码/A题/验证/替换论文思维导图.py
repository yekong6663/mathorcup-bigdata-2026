"""保留论文版式，仅替换与旧导图字节匹配的图片资源。"""
from pathlib import Path
import hashlib
import json
import zipfile
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT/'结果/A题/05_论文交付/排版修订_v4'
OUT = ROOT/'结果/A题/05_论文交付/思维导图更新_v1'
SOURCE = BASE/'A2603529_排版修订稿.docx'
OLD = BASE/'思维导图/A题整体思维导图.png'
NEW = BASE/'思维导图/论文对应版/A题整体思维导图.png'
DEST = OUT/'A2603529_思维导图更新稿.docx'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    assert Image.open(OLD).size == Image.open(NEW).size == (3816, 2988)
    before = SOURCE.read_bytes()
    old, new = OLD.read_bytes(), NEW.read_bytes()
    with zipfile.ZipFile(SOURCE) as zin:
        assert zin.testzip() is None
        targets = [i.filename for i in zin.infolist() if i.filename.startswith('word/media/') and sha(zin.read(i)) == sha(old)]
        assert len(targets) == 1, targets
        OUT.mkdir(parents=True)
        with zipfile.ZipFile(DEST, 'w') as zout:
            for entry in zin.infolist():
                zout.writestr(entry, new if entry.filename == targets[0] else zin.read(entry))
    with zipfile.ZipFile(SOURCE) as a, zipfile.ZipFile(DEST) as b:
        assert b.testzip() is None
        assert a.namelist() == b.namelist()
        changed = [name for name in a.namelist() if a.read(name) != b.read(name)]
        assert changed == targets
        assert sha(b.read(targets[0])) == sha(new)
    assert SOURCE.read_bytes() == before
    result = dict(source=str(SOURCE.relative_to(ROOT)), source_sha256=sha(before),
        output=str(DEST.relative_to(ROOT)), output_sha256=sha(DEST.read_bytes()),
        replaced_part=targets[0], changed_package_parts=changed, image_pixels=[3816, 2988],
        new_image_sha256=sha(new), source_unchanged=True, document_xml_unchanged=True)
    (OUT/'导图替换核验.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf8')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
