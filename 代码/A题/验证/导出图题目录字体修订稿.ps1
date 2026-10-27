param([string]$ConfigPath='代码/A题/配置/图题目录字体修订_v2.json')
$ErrorActionPreference='Stop'
$repoRoot=(Resolve-Path (Join-Path $PSScriptRoot '../../..')).Path
$cfg=Get-Content -LiteralPath (Join-Path $repoRoot $ConfigPath) -Encoding UTF8 -Raw | ConvertFrom-Json
$docPath=Join-Path (Join-Path $repoRoot $cfg.output_dir) ($cfg.output_name+'.docx')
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
        $sty.Font.Size=[double]$cfg.toc_font_size_pt
        $sty.ParagraphFormat.SpaceBefore=0
        $sty.ParagraphFormat.SpaceAfter=0
        $sty.ParagraphFormat.LineSpacingRule=4
        $sty.ParagraphFormat.LineSpacing=[double]$cfg.toc_line_height_pt
        $sty.ParagraphFormat.KeepWithNext=0
    }
    $doc.Fields.Update() | Out-Null
    foreach($toc in $doc.TablesOfContents) {
        $toc.UpperHeadingLevel=1
        $toc.LowerHeadingLevel=2
        $toc.UseHeadingStyles=$true
        $toc.Update()
        $toc.Range.Font.NameAscii='Times New Roman'
        $toc.Range.Font.NameOther='Times New Roman'
        $toc.Range.Font.Size=[double]$cfg.toc_font_size_pt
    }
    $doc.Repaginate()
    foreach($toc in $doc.TablesOfContents){$toc.UpdatePageNumbers()}
    $doc.Save()
    $doc.ExportAsFixedFormat($pdfPath,17)
    Write-Output ('Pages: '+$doc.ComputeStatistics(2))
    $doc.Close(0)
    $doc=$null
} finally {
    if($null -ne $doc){$doc.Close(0)}
    $word.Quit()
}
