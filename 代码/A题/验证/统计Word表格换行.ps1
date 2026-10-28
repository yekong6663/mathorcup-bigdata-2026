param([ValidateSet('before','after')][string]$Stage='before')
$ErrorActionPreference='Stop'
$repoRoot=(Resolve-Path (Join-Path $PSScriptRoot '../../..')).Path
$folder=Join-Path $repoRoot '结果/A题/05_论文交付/排版修订_v4'
$docPath=Join-Path $folder 'A2603529_排版修订稿.docx'
$word=New-Object -ComObject Word.Application
$word.Visible=$false
$word.DisplayAlerts=0
$doc=$null
try {
    $doc=$word.Documents.Open($docPath,$false,$true)
    $doc.Repaginate()
    $tables=@()
    for($ti=1;$ti -le $doc.Tables.Count;$ti++) {
        $table=$doc.Tables.Item($ti)
        $cells=@()
        for($ri=1;$ri -le $table.Rows.Count;$ri++) {
            for($ci=1;$ci -le $table.Columns.Count;$ci++) {
                $cell=$table.Cell($ri,$ci)
                $range=$cell.Range.Duplicate
                $range.End=$range.End-1
                $text=$range.Text.Trim([char[]]@(7,13))
                $cells += [ordered]@{row=$ri;column=$ci;text=$text;lines=$range.ComputeStatistics(1);width_pt=$cell.Width}
            }
        }
        $tables += [ordered]@{table=$ti;rows=$table.Rows.Count;columns=$table.Columns.Count;cells=$cells}
    }
    $result=[ordered]@{stage=$Stage;pages=$doc.ComputeStatistics(2);tables=$tables;preview_images_generated=$false}
    $path=Join-Path $folder ('table_line_counts_'+$Stage+'.json')
    [IO.File]::WriteAllText($path,($result|ConvertTo-Json -Depth 8),[Text.UTF8Encoding]::new($false))
    [ordered]@{stage=$Stage;tables=$tables.Count;cells=($tables|ForEach-Object{$_.cells.Count}|Measure-Object -Sum).Sum}|ConvertTo-Json
    $doc.Close(0)
    $doc=$null
} finally {
    if($null -ne $doc){$doc.Close(0)}
    $word.Quit()
}
