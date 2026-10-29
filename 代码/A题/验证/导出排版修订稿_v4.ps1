param([double]$AbstractLineHeight=21.5)
$ErrorActionPreference='Stop'
if (-not $PSBoundParameters.ContainsKey('AbstractLineHeight')) { $AbstractLineHeight=25.5 }
$repoRoot=(Resolve-Path (Join-Path $PSScriptRoot '../../..')).Path
$folder=Join-Path $repoRoot '结果/A题/05_论文交付/排版修订_v4'
$docPath=Join-Path $folder 'A2603529_排版修订稿.docx'
$pdfPath=[IO.Path]::ChangeExtension($docPath,'.pdf')
$word=New-Object -ComObject Word.Application
$word.Visible=$false
$word.DisplayAlerts=0
$doc=$null
try {
    $doc=$word.Documents.Open($docPath,$false,$false)
    $doc.Content.Font.NameAscii='Times New Roman'
    $doc.Content.Font.NameOther='Times New Roman'
    foreach($styleId in @(-20,-21)) {
        $sty=$doc.Styles.Item($styleId)
        $sty.Font.NameAscii='Times New Roman'
        $sty.Font.NameOther='Times New Roman'
        $sty.Font.NameFarEast='宋体'
        $sty.Font.Size=9
        $sty.ParagraphFormat.SpaceBefore=0
        $sty.ParagraphFormat.SpaceAfter=0
        $sty.ParagraphFormat.LineSpacingRule=4
        $sty.ParagraphFormat.LineSpacing=13.5
        $sty.ParagraphFormat.KeepWithNext=0
    }
    $inAbstract=$false
    foreach($p in $doc.Paragraphs) {
        $txt=$p.Range.Text.Trim()
        if($txt -eq '摘要') {$inAbstract=$true;continue}
        if($txt.StartsWith('关键词')) {$inAbstract=$false;break}
        if($inAbstract) {
            $p.Format.LineSpacingRule=4
            $p.Format.LineSpacing=$AbstractLineHeight
        }
    }
    $doc.Fields.Update() | Out-Null
    foreach($toc in $doc.TablesOfContents) {
        $toc.UpperHeadingLevel=1
        $toc.LowerHeadingLevel=2
        $toc.UseHeadingStyles=$true
        $toc.Update()
        $toc.Range.Font.NameAscii='Times New Roman'
        $toc.Range.Font.NameOther='Times New Roman'
        $toc.Range.Font.Size=9
    }
    foreach($table in $doc.Tables) {
        if ($table.Cell(1,1).Range.Text.StartsWith('队伍编号')) {
            $table.Rows.Alignment=1
            continue
        }
        $table.AllowAutoFit=$false
        $table.PreferredWidthType=2
        $table.PreferredWidth=100
        $table.Rows.Alignment=1
        $table.Rows.LeftIndent=0
    }
    $doc.Repaginate()
    foreach($toc in $doc.TablesOfContents){$toc.UpdatePageNumbers()}
    $doc.Save()
    $doc.ExportAsFixedFormat($pdfPath,17)
    $result=[ordered]@{pages=$doc.ComputeStatistics(2);abstract_line_height_pt=$AbstractLineHeight;tables=$doc.Tables.Count;status='rendered'}
    $result | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $folder 'Word导出记录.json') -Encoding UTF8
    $result | ConvertTo-Json
    $doc.Close(0)
    $doc=$null
} finally {
    if($null -ne $doc){$doc.Close(0)}
    $word.Quit()
}
