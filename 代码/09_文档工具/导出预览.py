"""用独立的隐藏Word实例只读打开文档并导出PDF，不接管用户实例。"""
from pathlib import Path
import argparse
import win32com.client

parser = argparse.ArgumentParser()
parser.add_argument('input_docx', type=Path)
parser.add_argument('output_pdf', type=Path)
args = parser.parse_args()
source = args.input_docx.resolve(strict=True)
target = args.output_pdf.resolve()
app = win32com.client.DispatchEx('Word.Application')
opened = None
try:
    app.Visible = False
    app.DisplayAlerts = 0
    opened = app.Documents.Open(str(source), ReadOnly=True, AddToRecentFiles=False)
    opened.Repaginate()
    opened.ExportAsFixedFormat(str(target), 17)
    print('Word导出成功，页数：', opened.ComputeStatistics(2))
finally:
    if opened is not None:
        opened.Close(False)
    app.Quit()
