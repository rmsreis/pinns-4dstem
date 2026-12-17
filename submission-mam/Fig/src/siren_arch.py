import sys
sys.path.append('../')
from pycore.tikzeng import *

# -------------------------------------------------------------------------
# Custom colors
# -------------------------------------------------------------------------
custom_colors = r"""
\def\SirenColor{rgb:cyan,5;blue,3;white,4}
\def\HeadColor{rgb:black,1;white,7}
\def\SkipColor{rgb:orange,5;red,2;white,2}
\def\IOColor{rgb:blue,2;white,8}
"""

# -------------------------------------------------------------------------
# Layout
# -------------------------------------------------------------------------
N_LAYERS = 5
LAYER_W = 3
LAYER_H = 16
LAYER_D = 18
GAP = "(1.8,0,0)"

arch = [
    to_head('..'),
    r"\usetikzlibrary{calc,positioning}",
    to_cor(),
    custom_colors,
    to_begin(),

    # ---------------------------------------------------------------------
    # Input
    # ---------------------------------------------------------------------
    r"""
    \node[align=center] (input) at (-2.6,0,0)
    {\Large $(x,y)$\\[2pt]\small$\in[0,1]^2$};
    """,

    r"""
    \draw[-Stealth, ultra thick, draw=\SirenColor]
        (-1.6,0,0) -- (-0.3,0,0);
    """,
]

# -------------------------------------------------------------------------
# Five SIREN hidden layers
# -------------------------------------------------------------------------
prev = None

for i in range(1, N_LAYERS + 1):

    name = f"l{i}"

    to_str = "(0,0,0)" if prev is None else f"({prev}-east)"
    offset = "(0,0,0)" if prev is None else GAP

    arch.append(
        to_Conv(
            name,
            s_filer="",
            n_filer=128,
            offset=offset,
            to=to_str,
            width=LAYER_W,
            height=LAYER_H,
            depth=LAYER_D,
            caption=f"L{i}"
        )
    )

    # recolor layer
    arch[-1] = arch[-1].replace(
        r"fill=\ConvColor",
        r"fill=\SirenColor"
    )

    # ---------------------------------------------------------------------
    # Connections
    #
    # Use the normal PlotNeuralNet connection everywhere except between
    # Layer 4 and Layer 5, where we draw our own arrow to avoid the "+"
    # node inserted by some versions of to_connection().
    # ---------------------------------------------------------------------
    if prev is not None:

        if prev == "l4" and name == "l5":

            arch.append(r"""
\draw[-Stealth, ultra thick]
    (l4-east) -- (l5-west);
""")

        else:

            arch.append(to_connection(prev, name))

    prev = name
# -------------------------------------------------------------------------
# Linear output head
# -------------------------------------------------------------------------
arch.append(
    to_Conv(
        "head",
        s_filer="",
        n_filer=4,
        offset=GAP,
        to="(l5-east)",
        width=1.4,
        height=10,
        depth=10,
        caption="linear head",
    )
)

arch[-1] = arch[-1].replace(
    r"fill=\ConvColor",
    r"fill=\HeadColor"
)

arch.append(to_connection("l5", "head"))

# -------------------------------------------------------------------------
# Outputs
# -------------------------------------------------------------------------
outputs = [
    r"$\hat{\varepsilon}_{xx}$",
    r"$\hat{\varepsilon}_{yy}$",
    r"$\hat{\varepsilon}_{xy}$",
    r"$\hat{\theta}$",
]

arch.append(
    r"""
\node[align=center] (outlabel)
at ($(head-east)+(2.2,0,0)$)
{"""
    + r"\\[4pt]".join(outputs)
    + r"""};
"""
)

arch.append(
    r"""
\draw[-Stealth, ultra thick, draw=\HeadColor]
    (head-east) -- (outlabel.west);
"""
)

# -------------------------------------------------------------------------
# Annotations
# -------------------------------------------------------------------------
arch.append(
    r"""
\node[
    align=center,
    below=2.6cm of l3-south
]
{
\footnotesize
$\sin(\omega_0(\mathbf{W}\mathbf{h}+\mathbf{b}))$,
$\omega_0=30$,
128 neurons per hidden layer
};
"""
)

arch.append(
    r"""
\node[
    align=center,
    below=0.1cm of input,
    text width=3.6cm
]
{
\tiny
Initialization:\\
Layer 1:
$\mathcal{U}(-1/n,1/n)$\\
Hidden:
$\mathcal{U}(\pm\sqrt{6/n}/\omega_0)$
};
"""
)

arch.append(
    r"""
\node[
    align=center,
    above=0.5cm of input,
    text width=4.5cm
]
{
\footnotesize
Training target:
$(\varepsilon_{xx},
\varepsilon_{yy},
\varepsilon_{xy})$
computed from CBED diffraction
patterns via Bragg-disk fitting.
};
"""
)

arch.append(to_end())


# -------------------------------------------------------------------------
# Generate
# -------------------------------------------------------------------------
def main():
    namefile = str(sys.argv[0]).split('.')[0]
    to_generate(arch, namefile + ".tex")


if __name__ == "__main__":
    main()