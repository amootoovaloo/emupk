"""Shows the arguments, attributes and exceptions of the API as tables.

The default values move from the signature to a column of the table.
"""

from docutils import nodes
from sphinx import addnodes

# first word of a field, as written by napoleon: title and columns of its table
TABLES = {
    "param": ("Parameters", ("Name", "Description", "Default")),
    "ivar": ("Attributes", ("Name", "Description")),
    "returns": ("Returns", ("Description",)),
    "raises": ("Raises", ("Exception", "Description")),
}


def take_defaults(signature) -> dict[str, str]:
    """Removes the default values from a signature, and returns them by name."""
    defaults = {}
    for parameter in signature.findall(addnodes.desc_parameter):
        name, _, value = parameter.astext().partition("=")
        if value:
            defaults[name] = value.replace("'", '"')
            parameter.children = parameter.children[:1]
    return defaults


def make_table(columns, rows) -> nodes.table:
    """A table from lists of cells, with a header if it has more than one column. Its widths are in custom.css."""
    group = nodes.tgroup(cols=len(columns))
    group += [nodes.colspec(colwidth=1) for _ in columns]

    def row(cells):
        return nodes.row("", *(nodes.entry("", *cell) for cell in cells))

    if len(columns) > 1:
        group += nodes.thead("", row([[nodes.paragraph(text=name)] for name in columns]))
    group += nodes.tbody("", *(row(cells) for cells in rows))
    return nodes.table("", group, classes=["api-table", f"columns-{len(columns)}"])


def transform(app, domain, objtype, content):
    """Replaces the lists of fields of one object by tables."""
    defaults = {}
    for signature in content.parent.findall(addnodes.desc_signature):
        if signature.parent is content.parent:
            defaults |= take_defaults(signature)
    for fields in [node for node in content.children if isinstance(node, nodes.field_list)]:
        rows = {kind: [] for kind in TABLES}
        for field in fields:
            kind, _, name = field[0].astext().partition(" ")
            cells = [[nodes.paragraph("", "", nodes.literal(text=name))]] if name else []
            cells.append(field[1].children)
            if kind == "param":
                value = nodes.literal(text=defaults[name]) if name in defaults else nodes.emphasis(text="required")
                cells.append([nodes.paragraph("", "", value)])
            rows[kind].append(cells)
        new = []
        for kind, (title, columns) in TABLES.items():
            if rows[kind]:
                new += [nodes.paragraph(text=title, classes=["api-title"]), make_table(columns, rows[kind])]
        fields.replace_self(new)


def setup(app):
    """Registers the extension."""
    app.connect("object-description-transform", transform)
    return {"version": "1", "parallel_read_safe": True, "parallel_write_safe": True}
