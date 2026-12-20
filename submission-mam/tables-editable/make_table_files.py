"""Write each table of ../main.tex as a standalone LaTeX file in this folder.

  python tables-editable/make_table_files.py     (run from submission-mam/)
"""
import re
from pathlib import Path
here = Path(__file__).parent
src = (here.parent / "main.tex").read_text()
pre = r"""\documentclass[11pt]{article}
\usepackage[margin=0.8in,landscape]{geometry}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{amsmath,amssymb}
\usepackage{booktabs}
\usepackage{float}
\usepackage{caption}
\usepackage{setspace}
\pagestyle{empty}
\begin{document}
"""
for old in here.glob("table-*.tex"):
    old.unlink()
n_main = 0
for m in re.finditer(r"\\begin\{table(\*?)\}.*?\\end\{table\1\}", src, flags=re.S):
    body = m.group(0)
    s = re.search(r"Supplementary Table (S\d+)", body)
    if s:
        name = s.group(1)
    else:
        n_main += 1; name = str(n_main)
    body = re.sub(r"\\begin\{table\*?\}(\[[^\]]*\])?", r"\\begin{table}[H]", body).replace(r"\end{table*}", r"\end{table}")
    body = re.sub(r"\\label\{[^}]*\}", "", body)
    body = re.sub(r"(Fig\.|Table|Section|Eq\.)~\\ref\{[^}]*\}", r"\1 [see article]", body)
    (here / f"table-{name}.tex").write_text(pre + body + "\n\\end{document}\n")
    print("table-" + name + ".tex")
