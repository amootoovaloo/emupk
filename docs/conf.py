"""Configuration of the documentation.

Build it with ``sphinx-build -W docs docs/_build``.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

project = "emupk"
author = "Arrykrishna Mootoovaloo"
copyright = f"2020-2026, {author}"

extensions = [
    "myst_nb",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx_copybutton",
    "sphinx_design",
]
exclude_patterns = ["_build", "**/.ipynb_checkpoints"]

# tutorials are run at every build, so they always match the code
nb_execution_mode = "force"
nb_execution_timeout = 600
nb_execution_raise_on_error = True
nb_execution_excludepatterns = []
myst_enable_extensions = ["amsmath", "colon_fence", "dollarmath", "substitution"]
myst_heading_anchors = 3

autodoc_mock_imports = ["classy"]
autodoc_member_order = "bysource"
autodoc_typehints = "none"
napoleon_use_ivar = True
napoleon_attr_annotations = False  # describe the attributes without their types
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
}

html_theme = "furo"
html_title = "emupk"
html_baseurl = "https://amootoovaloo.github.io/emupk/"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_favicon = "_static/logo.svg"
pygments_style = "friendly"
pygments_dark_style = "github-dark"
html_copy_source = False
html_show_sourcelink = False

FONTS = {
    "font-stack": "Inter, system-ui, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif",
    "font-stack--monospace": "'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace",
}
html_theme_options = {
    "light_logo": "logo.svg",
    "dark_logo": "logo.svg",
    "source_repository": "https://github.com/amootoovaloo/emupk/",
    "source_branch": "main",
    "source_directory": "docs/",
    # the colours of amootoovaloo.github.io
    "light_css_variables": {
        **FONTS,
        "color-brand-primary": "#1f5eb8",
        "color-brand-content": "#1f5eb8",
        "color-brand-visited": "#1f5eb8",
        "color-background-primary": "#f7f8fa",
        "color-background-secondary": "#eef1f5",
        "color-background-border": "#dce1e8",
        "color-foreground-primary": "#16191f",
        "color-foreground-secondary": "#414a5a",
        "color-api-name": "#1f5eb8",
        "color-api-pre-name": "#626b7d",
    },
    "dark_css_variables": {
        **FONTS,
        "color-brand-primary": "#80b1f5",
        "color-brand-content": "#80b1f5",
        "color-brand-visited": "#80b1f5",
        "color-background-primary": "#0e1116",
        "color-background-secondary": "#161a21",
        "color-background-border": "#272d38",
        "color-foreground-primary": "#e8ebf0",
        "color-foreground-secondary": "#bcc3cf",
        "color-api-name": "#80b1f5",
        "color-api-pre-name": "#8d96a7",
    },
}


def setup(app):
    """Call the attributes of a class "Attributes" instead of "Variables"."""
    from sphinx.domains.python import PyObject

    for field in PyObject.doc_field_types:
        if field.name == "variable":
            field.label = "Attributes"
