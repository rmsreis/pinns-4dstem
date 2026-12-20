"""Minimal PlotNeuralNet compatibility layer used by paper/Fig/src/siren_arch.py.

This local module avoids an external dependency on the original PlotNeuralNet
repository while preserving the same function names used by the script.
"""


def to_head(projectpath: str) -> str:
    # Keep signature compatible with PlotNeuralNet. projectpath is not used here.
    _ = projectpath
    return r"""\documentclass[tikz,border=4pt]{standalone}
\usepackage{tikz}
\usetikzlibrary{arrows.meta,positioning,calc}

\tikzset{
  block/.style={
    draw,
    very thick,
    rounded corners=2pt,
    minimum height=10mm,
    minimum width=6mm,
    align=center
  }
}
"""


def to_cor() -> str:
    # The original function includes color definitions; callers can append custom colors.
    return ""


def to_begin() -> str:
    return "\\begin{document}\n\\begin{tikzpicture}[x=1cm,y=1cm,z=1cm]\n"


def to_end() -> str:
    return "\\end{tikzpicture}\n\\end{document}\n"


def to_Conv(name: str, s_filer: str, n_filer, offset: str, to: str, width, height, depth, caption: str) -> str:
    # Keep unused args for compatibility with the upstream API.
    _ = (s_filer, width, height, depth)
    label = str(n_filer) if n_filer != "" else ""
    return (
        f"\\node[block, fill=\\ConvColor] ({name}) at $({to}+{offset})$"
        + " {"
        + f"{label}"
        + "};\n"
        + f"\\node[above=2pt of {name}] {{{caption}}};\n"
        + f"\\coordinate ({name}-west) at ({name}.west);\n"
        + f"\\coordinate ({name}-east) at ({name}.east);\n"
        + f"\\coordinate ({name}-south) at ({name}.south);\n"
    )


def to_connection(of: str, to: str) -> str:
    return f"\\draw[-Stealth, ultra thick] ({of}-east) -- ({to}-west);\n"


def to_generate(arch, pathname: str) -> None:
    with open(pathname, "w", encoding="utf-8") as f:
        for block in arch:
            f.write(str(block))
            if not str(block).endswith("\n"):
                f.write("\n")
