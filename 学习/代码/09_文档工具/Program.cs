// Markdown → Word；排版采用minimax-docx Modern Corporate配方及CJK字体映射。
// 所有正文、表格、标题和来源链接保留；不替换官方赛事模板。
using System.Text.RegularExpressions;
using DocumentFormat.OpenXml;
using DocumentFormat.OpenXml.Packaging;
using DocumentFormat.OpenXml.Validation;
using DocumentFormat.OpenXml.Wordprocessing;

if (args.Length != 2) throw new ArgumentException("参数：输入Markdown 输出docx");
var input = Path.GetFullPath(args[0]);
var output = Path.GetFullPath(args[1]);
MainDocumentPart? currentMain=null;
using (var doc = WordprocessingDocument.Create(output, WordprocessingDocumentType.Document))
{
    var main = doc.AddMainDocumentPart();
    currentMain=main;
    main.Document = new Document(new Body());
    var body = main.Document.Body!;
    var sp = main.AddNewPart<StyleDefinitionsPart>();
    sp.Styles = new Styles(new DocDefaults(
        new RunPropertiesDefault(new RunPropertiesBaseStyle(
            new RunFonts { Ascii="Calibri", HighAnsi="Calibri", EastAsia="SimSun" },
            new Color { Val="333333" }, new FontSize { Val="22" },
            new Languages { Val="en-US", EastAsia="zh-CN" })),
        new ParagraphPropertiesDefault(new ParagraphPropertiesBaseStyle(
            new SpacingBetweenLines { Line="276", LineRule=LineSpacingRuleValues.Auto, After="160" }))));
    sp.Styles.Append(new Style(new StyleName { Val="Normal" })
        { Type=StyleValues.Paragraph, StyleId="Normal", Default=true });
    for (int level=1;level<=4;level++)
    {
        sp.Styles.Append(new Style(
            new StyleName { Val=$"heading {level}" }, new BasedOn { Val="Normal" },
            new NextParagraphStyle { Val="Normal" }, new PrimaryStyle(),
            new StyleParagraphProperties(new KeepNext(), new KeepLines(),
                new SpacingBetweenLines { Before=level==1?"480":"240", After="120" },
                new OutlineLevel { Val=level-1 }),
            new StyleRunProperties(new RunFonts { Ascii="Calibri", HighAnsi="Calibri", EastAsia="Microsoft YaHei" },
                new Bold(), new Color { Val="1F3864" },
                new FontSize { Val=level==1?"40":level==2?"32":"26" }))
            { Type=StyleValues.Paragraph, StyleId=$"Heading{level}" });
    }
    sp.Styles.Append(new Style(new StyleName { Val="Table Text" },new BasedOn { Val="Normal" },
        new StyleParagraphProperties(new SpacingBetweenLines { Line="240", After="80" }),
        new StyleRunProperties(new FontSize { Val="21" }))
        {Type=StyleValues.Paragraph, StyleId="TableText"});
    // 真正的项目符号定义，避免用装饰字符伪装列表。
    var np=main.AddNewPart<NumberingDefinitionsPart>();
    np.Numbering=new Numbering(
        new AbstractNum(new Level(new StartNumberingValue {Val=1},
            new NumberingFormat {Val=NumberFormatValues.Bullet},new LevelText {Val="•"},
            new PreviousParagraphProperties(new Indentation {Left="360",Hanging="240"})) {LevelIndex=0}) {AbstractNumberId=1},
        new NumberingInstance(new AbstractNumId {Val=1}) {NumberID=1});

    var lines=File.ReadAllLines(input);
    for(int i=0;i<lines.Length;i++)
    {
        var line=lines[i].Trim();
        if(line.Length==0) continue;
        if(line.StartsWith('|'))
        {
            var rows=new List<string[]>();
            while(i<lines.Length && lines[i].Trim().StartsWith('|'))
            {
                var cells=lines[i].Trim().Trim('|').Split('|').Select(x=>x.Trim()).ToArray();
                if(!cells.All(x=>Regex.IsMatch(x,@"^:?-{3,}:?$"))) rows.Add(cells);
                i++;
            }
            i--;
            int n=rows[0].Length, total=9026;
            // 多列表格给长内容更大空间；各列网格与单元格宽度保持一致。
            int[] widths=n==5 ? new[]{1400,1700,2100,1726,2100} : Enumerable.Repeat(total/n,n).ToArray();
            widths[^1]+=total-widths.Sum();
            var table=new Table(new TableProperties(
                new TableWidth {Width=total.ToString(),Type=TableWidthUnitValues.Dxa},
                new TableBorders(new TopBorder {Val=BorderValues.Single,Size=6},
                    new LeftBorder {Val=BorderValues.Nil},new BottomBorder {Val=BorderValues.Single,Size=6},
                    new RightBorder {Val=BorderValues.Nil},new InsideHorizontalBorder {Val=BorderValues.Single,Size=4,Color="D9D9D9"},
                    new InsideVerticalBorder {Val=BorderValues.Nil}),
                new TableLayout {Type=TableLayoutValues.Fixed}),
                new TableGrid(widths.Select(w=>new GridColumn {Width=w.ToString()})));
            for(int r=0;r<rows.Count;r++)
            {
                if(rows[r].Length!=n) throw new InvalidDataException($"表格列数不一致：第{i+1}行");
                var row=new TableRow(new TableRowProperties(new CantSplit()));
                if(r==0) row.GetFirstChild<TableRowProperties>()!.Append(new TableHeader());
                for(int c=0;c<n;c++)
                {
                    var cp=new TableCellProperties(new TableCellWidth {Width=widths[c].ToString(),Type=TableWidthUnitValues.Dxa});
                    if(r==0) cp.Append(new Shading {Val=ShadingPatternValues.Clear,Fill="E8EDF4"});
                    var cell=new TableCell(cp);
                    var cpText=Para(rows[r][c],"TableText",r==0);
                    if(r==0) cpText.ParagraphProperties!.Append(new KeepNext());
                    cell.Append(cpText);
                    row.Append(cell);
                }
                table.Append(row);
            }
            body.Append(table);
            continue;
        }
        var heading=Regex.Match(line,@"^(#{1,4})\s+(.+)$");
        if(heading.Success) body.Append(Para(heading.Groups[2].Value,"Heading"+heading.Groups[1].Length));
        else if(line.StartsWith("- "))
        {
            var p=Para(line[2..]);
            p.ParagraphProperties!.Append(new NumberingProperties(new NumberingLevelReference {Val=0},new NumberingId {Val=1}));
            body.Append(p);
        }
        else body.Append(Para(line));
    }
    var foot=main.AddNewPart<FooterPart>();
    foot.Footer=new Footer(new Paragraph(new ParagraphProperties(new Justification {Val=JustificationValues.Center}),
        new SimpleField(new Run(new Text("1"))) {Instruction=" PAGE "}));
    body.Append(new SectionProperties(new FooterReference {Type=HeaderFooterValues.Default,Id=main.GetIdOfPart(foot)},
        new PageSize {Width=11906,Height=16838},
        new PageMargin {Top=1440,Right=1440,Bottom=1440,Left=1440,Header=720,Footer=720,Gutter=0}));
    main.Document.Save();
    sp.Styles.Save();
    var errors=new OpenXmlValidator().Validate(doc).ToList();
    foreach(var e in errors) Console.Error.WriteLine(e.Description+" "+e.Path?.XPath);
    if(errors.Count>0) throw new InvalidDataException($"OpenXML校验失败：{errors.Count}");
    Console.WriteLine($"生成成功：{Path.GetFileName(output)}；表格{body.Elements<Table>().Count()}；OpenXML错误0");
}

Paragraph Para(string value,string style="Normal",bool bold=false)
{
    var p=new Paragraph(new ParagraphProperties(new ParagraphStyleId {Val=style}));
    // 保留Markdown链接的目标地址（可核查），同时转换本地相对路径为可点击关系。
    var tokens=Regex.Split(value,@"(\[[^\]]+\]\([^)]+\)|\*\*[^*]+\*\*|\*[^*]+\*)");
    foreach(var token in tokens.Where(x=>x.Length>0))
    {
        var link=Regex.Match(token,@"^\[([^\]]+)\]\(([^)]+)\)$");
        if(link.Success)
        {
            var target=link.Groups[2].Value;
            var uri=target.StartsWith("http")? new Uri(target):new Uri(Path.GetFullPath(Path.Combine(Path.GetDirectoryName(input)!,target.Split('#')[0])));
            var rel=currentMain!.AddHyperlinkRelationship(uri,true);
            var run=new Run(new RunProperties(new Color {Val="1F3864"},new Underline {Val=UnderlineValues.Single}),new Text(link.Groups[1].Value));
            p.Append(new Hyperlink(run) {Id=rel.Id});
            if(target.StartsWith("http")) p.Append(new Run(new Text("（"+target+"）")));
        }
        else
        {
            var rp=new RunProperties();
            if(bold || token.StartsWith("**")) rp.Append(new Bold());
            if(token.StartsWith('*')&&!token.StartsWith("**")) rp.Append(new Italic());
            var text=token.Trim('*').Replace("`","");
            p.Append(new Run(rp,new Text(text) {Space=SpaceProcessingModeValues.Preserve}));
        }
    }
    return p;
}
