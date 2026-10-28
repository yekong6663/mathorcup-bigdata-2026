"""按宋体/Times New Roman实际字宽分配固定版心，超宽表优先减少行高及换行单元格。"""
import ctypes as C
from ctypes import wintypes as W
from functools import lru_cache
import math


class Size(C.Structure):
    _fields_=[('cx',C.c_long),('cy',C.c_long)]


class Measurer:
    def __init__(self,points=9.5):
        self.g=C.windll.gdi32
        self.g.CreateCompatibleDC.argtypes=[W.HDC];self.g.CreateCompatibleDC.restype=W.HDC
        self.g.CreateFontW.argtypes=[C.c_int]*5+[W.DWORD]*8+[W.LPCWSTR];self.g.CreateFontW.restype=W.HFONT
        self.g.SelectObject.argtypes=[W.HDC,W.HGDIOBJ];self.g.SelectObject.restype=W.HGDIOBJ
        self.g.GetTextExtentPoint32W.argtypes=[W.HDC,W.LPCWSTR,C.c_int,C.POINTER(Size)]
        self.g.DeleteObject.argtypes=[W.HGDIOBJ];self.g.DeleteDC.argtypes=[W.HDC]
        self.dc=self.g.CreateCompatibleDC(None);self.fonts={}
        for bold in [False,True]:
            for chinese in [False,True]:
                self.fonts[bold,chinese]=self.g.CreateFontW(-round(points*10),0,0,0,700 if bold else 400,
                    0,0,0,1,0,0,0,0,'SimSun' if chinese else 'Times New Roman')
        self.old=self.g.SelectObject(self.dc,self.fonts[False,False])

    @lru_cache(None)
    def char_width(self,char,bold):
        self.g.SelectObject(self.dc,self.fonts[bold,ord(char)>=0x2e80]);size=Size()
        assert self.g.GetTextExtentPoint32W(self.dc,char,1,C.byref(size))
        return size.cx/10

    def close(self):
        self.g.SelectObject(self.dc,self.old)
        for font in self.fonts.values():self.g.DeleteObject(font)
        self.g.DeleteDC(self.dc)


def text(cell):
    return ''.join(cell._tc.xpath('.//w:t/text()|.//m:t/text()'))


def estimate_lines(characters,width):
    # Conservative glyph packing. Actual Word line counts are audited after pagination.
    usable=max(width-8,1.);lines=1;occupied=0.
    for char,advance in characters:
        if char in ['\n','\r']:
            lines+=1;occupied=0.;continue
        if occupied+advance>usable+1e-9:
            lines+=1;occupied=0.
        occupied+=advance
    return lines


def allocate(table,total_twips=9072):
    measure=Measurer();cells=[];n=len(table.columns)
    try:
        for i,row in enumerate(table.rows):
            cells.append([[(c,measure.char_width(c,i==0)) for c in text(cell)] for cell in row.cells])
        required=[max(sum(w for _,w in row[j])+8 for row in cells) for j in range(n)]
        wanted=[math.ceil(w*20) for w in required]
        if sum(wanted)<=total_twips:
            extra=total_twips-sum(wanted)
            widths=[w+math.floor(extra*r/sum(required)) for w,r in zip(wanted,required)]
            widths[-1]+=total_twips-sum(widths)
        else:
            widths=wanted.copy()
            def score(ws):
                lines=[[estimate_lines(cell,ws[j]/20) for j,cell in enumerate(row)] for row in cells]
                return (100*sum(max(row) for row in lines)+
                        10*sum(v>1 for row in lines for v in row)+
                        3*sum(v-1 for row in lines for v in row))
            # Shrink in 1pt steps where the estimated cost is smallest; preserve content and type size.
            while sum(widths)>total_twips:
                step=min(20,sum(widths)-total_twips);choices=[]
                for j in range(n):
                    if widths[j]-step<300:continue
                    candidate=widths.copy();candidate[j]-=step
                    choices.append((score(candidate),-widths[j],j))
                assert choices
                chosen=min(choices)[2];widths[chosen]-=step
        assert sum(widths)==total_twips
        return widths,dict(longest_content_widths_pt=required,assigned_widths_pt=[w/20 for w in widths],
            all_columns_single_line_fit_possible=sum(wanted)<=total_twips,
            predicted_wrapped_cells=sum(estimate_lines(cell,widths[j]/20)>1 for row in cells for j,cell in enumerate(row)),
            unchanged_font_pt=9.5,cell_padding_each_side_pt=2,measurement_safety_pt=4)
    finally:measure.close()
