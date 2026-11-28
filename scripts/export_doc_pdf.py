#!/usr/bin/env python3
"""把开发/连续物体方案说明.md 导出为带图片的 PDF（pandoc + xelatex + CJK 字体）。

用法：
    /opt/conda/envs/smw/bin/python scripts/export_doc_pdf.py [输入.md] [输出.pdf]

依赖：pypandoc_binary（pip install pypandoc_binary）、系统 xelatex、
中文字体 WenQuanYi Zen Hei、DejaVu Sans / DejaVu Sans Mono。
"""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_SRC = _ROOT / "开发" / "连续物体方案说明.md"


def main() -> None:
    src = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else DEFAULT_SRC
    out = (
        Path(sys.argv[2]).resolve() if len(sys.argv) > 2
        else src.with_suffix(".pdf")
    )
    import pypandoc

    pypandoc.convert_file(
        str(src), "pdf", outputfile=str(out),
        extra_args=[
            "--pdf-engine=xelatex",
            f"--resource-path={src.parent}",
            "-V", "CJKmainfont=WenQuanYi Zen Hei",
            "-V", "mainfont=DejaVu Sans",
            "-V", "monofont=DejaVu Sans Mono",
            "-V", "geometry:margin=2cm",
            "-V", "fontsize=11pt",
            "--toc",
            # underscore 宏：长路径/缓存名可在下划线处断行（防表格列重叠）；
            # emergencystretch：疏通中文 justification
            "-V", ("header-includes=\\usepackage[strings]{underscore}"
                   "\\setlength{\\emergencystretch}{3em}"
                   "\\renewcommand{\\arraystretch}{1.25}"),
        ],
    )
    print(f"PDF → {out}")


if __name__ == "__main__":
    main()
