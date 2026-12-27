"""Style of the paper's figures: one IEEE column wide, serif text at 7 pt, and the colors of Fig. 5.

Times New Roman is the text font of the paper. Where it is not installed, matplotlib takes the next serif font of
the list; STIX, a Times-like font that ships with matplotlib, is always available.
"""
import matplotlib

# The colors of the paper's diagrams (Figs. 2-4): the student has the yellow of its block, its global descriptor the
# periwinkle of the NetVLAD branch, and the frozen teacher is gray.
TEACHER_COLOR = "#6e6e76"
STUDENT_COLOR = "#bea32b"
NETVLAD_COLOR = "#828add"
INK = "#303030"
GRID_COLOR = "#e6e6e6"

RC_PARAMS = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Nimbus Roman", "Times", "Liberation Serif", "STIXGeneral"],
    "mathtext.fontset": "stix",
    "font.size": 7,
    "pdf.fonttype": 42,          # TrueType fonts embedded in the PDF
}

# Without a creation date the PDF bytes depend only on the figure.
PDF_METADATA = {"CreationDate": None}


def pyplot():
    """``matplotlib.pyplot`` with the non-interactive backend and the paper's style."""
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update(RC_PARAMS)
    return plt
