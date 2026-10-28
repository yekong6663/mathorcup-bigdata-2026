"""直接读取PDF图像矩形与图题坐标核验版面，不栅格化页面、不生成预览。"""
from pathlib import Path
import json
import pymupdf as fitz
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'结果/A题/05_论文交付/排版修订_v4'


def main():
    before={p.name:(p.stat().st_size,p.stat().st_mtime_ns) for p in OUT.glob('*.png')}
    d=fitz.open(OUT/'A2603529_排版修订稿.pdf');found={}
    for i,page in enumerate(d):
        for label in ['等级混淆图','重要性一致图','生成质量对比图','风格画像对照图']:
            rects=page.search_for(label)
            if not rects:continue
            assert len(rects)==1
            cap=rects[0];above=[a for a in page.get_image_info() if 0<=cap.y0-a['bbox'][3]<=40]
            assert len(above)==1,(label,i+1)
            rect=fitz.Rect(above[0]['bbox'])
            assert rect.x0>=60 and rect.x1<=page.rect.width-60 and rect.y0>=50 and rect.y1<cap.y0
            found[label]=dict(physical_page=i+1,image_rectangle_pt=list(rect),caption_same_page=True)
    assert len(found)==4
    assert before=={p.name:(p.stat().st_size,p.stat().st_mtime_ns) for p in OUT.glob('*.png')}
    result=dict(passed=True,pages=len(d),body_pages=len(d)-2,figures=found,preview_images_generated=False)
    (OUT/'新增结果图版面核验.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
