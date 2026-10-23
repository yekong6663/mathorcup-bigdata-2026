# 写作规范与Word工具

输入：`学习/10_论文写作风格模型/`的Markdown。输出：对应Word及可选PDF；保留表格、标题、列表与核查链接。`.docx`用于阅读和填稿，不替代当届官方模板。

依赖：.NET 8+、DocumentFormat.OpenXml 3.5.1；PDF预览另需本机Microsoft Word、Python与pywin32。`NuGet.Config`仅作用于本项目，避免机器配置中不存在的备用包目录。

```powershell
dotnet restore 代码/09_文档工具/WritingDocs.csproj --configfile 代码/09_文档工具/NuGet.Config
dotnet run --project 代码/09_文档工具/WritingDocs.csproj --no-restore -- 学习/10_论文写作风格模型/写作规范.md 学习/10_论文写作风格模型/MathorCup论文写作规范.docx
python 代码/09_文档工具/导出预览.py 学习/10_论文写作风格模型/MathorCup论文写作规范.docx 学习/10_论文写作风格模型/MathorCup论文写作规范.pdf
```

生成器内置OpenXML结构校验，表格列数不一致会失败；标题含大纲层级，表头跨页重复。排版依据minimax-docx的Modern Corporate配方（11pt、1.15倍、1英寸边距）与CJK宋体/微软雅黑映射；不宣称该排版是APA或赛事强制格式。发布前另做内容覆盖、页边界和人工预览核查。

校验命令：`python 代码/09_文档工具/校验写作资料.py`，需要pypdf、pypdfium2，校验Word逐块保留、表格数量、PDF字符覆盖和物理页面越界。PDF文字覆盖不等于阅读顺序完全一致，须配合人工抽页。SDK OpenXmlValidator用于结构校验；skill附带的简化XSD因关系属性声明缺失无法加载，已改用SDK校验、业务检查和Word实际导出。业务检查器将隐式关联的styles/numbering报作孤立关系警告，不是缺失引用。
