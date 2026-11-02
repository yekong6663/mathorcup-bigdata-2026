$ErrorActionPreference='Stop'
$repoRoot=(Resolve-Path (Join-Path $PSScriptRoot '../../..')).Path
$folder=Join-Path $repoRoot '结果/A题/05_论文交付/思维导图更新_v1'
$docPath=Join-Path $folder 'A2603529_思维导图更新稿.docx'
$pdfPath=Join-Path $folder 'A2603529_思维导图更新稿.pdf'
$word=New-Object -ComObject Word.Application
$word.Visible=$false
$word.DisplayAlerts=0
$doc=$null
try {
    $doc=$word.Documents.Open($docPath,$false,$true)
    $pages=$doc.ComputeStatistics(2)
    $doc.ExportAsFixedFormat($pdfPath,17)
    $result=[ordered]@{pages=$pages;status='rendered';document_saved=$false}
    $result | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $folder 'Word导出记录.json') -Encoding UTF8
    $result | ConvertTo-Json
} finally {
    if($null -ne $doc){$doc.Close(0)}
    $word.Quit()
}
