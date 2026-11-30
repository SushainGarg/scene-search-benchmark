"""v1 query text builders: turn label constraints into a query sentence."""

from .models import SemQuery
from .templates import QUERY_TEMPLATES
from .templates import default_template

class SemanticQueryBuilderV1:
    """Builds a query sentence from {field: values} using the per-field templates."""

    @classmethod
    def build(cls, meta):
        """Query for the given label constraints."""
        parts = []
        for col, vals in meta.items():
            for val in vals:
                formatter = QUERY_TEMPLATES.get(col, lambda x: default_template(col, x))
                parts.append(formatter(val))
        return SemQuery(data=" and ".join(parts), meta=meta)
    
class CategoryQueryBuilderV1:
    """Builds the text for a single (possibly ``|``-joined) label value."""
    @classmethod
    def build(cls, vals: str):
        """Text for one label value."""
        if len(vals.split('|')) > 1:
            return vals.strip().replace('|' , " ")
        if len(vals.split("_")) > 1:
            return vals.strip().replace('_' , " ")
        return vals
    