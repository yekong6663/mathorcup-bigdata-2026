$ErrorActionPreference='Stop'
$repoRoot=(Resolve-Path (Join-Path $PSScriptRoot '../../..')).Path
$docPath=Join-Path $repoRoot '结果/A题/05_论文交付/排版_v1/A题_论文排版稿_待队号.docx'
$pdfPath=[IO.Path]::ChangeExtension($docPath,'.pdf')
$word=New-Object -ComObject Word.Application
$word.Visible=$false
$word.DisplayAlerts=0
try {
    $doc=$word.Documents.Open($docPath)
    $doc.Fields.Update() | Out-Null
    foreach($toc in $doc.TablesOfContents){ $toc.Update() }
    $doc.Repaginate()
    $doc.Save()
    $doc.ExportAsFixedFormat($pdfPath,17)
    Write-Output ('Pages: '+$doc.ComputeStatistics(2))
    $doc.Close(0)
} finally { $word.Quit() }
& (Join-Path $repoRoot '代码/.conda/envs/mathorcup2026-docs/python.exe') -s -X utf8 (Join-Path $PSScriptRoot '清理论文身份元数据.py')
