"""Word保存可能回填本机作者；导出后清除身份元数据，不改变正文。"""
from pathlib import Path
from docx import Document
import pymupdf as fitz
ROOT=Path(__file__).resolve().parents[3]
p=ROOT/'结果/A题/05_论文交付/排版_v1/A题_论文排版稿_待队号.docx'
doc=Document(p);doc.core_properties.author='';doc.core_properties.last_modified_by='';doc.core_properties.comments='';doc.save(p)
pdf=p.with_suffix('.pdf');d=fitz.open(pdf);metadata=d.metadata;metadata['author']='';d.set_metadata(metadata);d.saveIncr();d.close()
