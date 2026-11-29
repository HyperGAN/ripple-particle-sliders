"""Exact weighted native Ripple projection banks on a shared frozen base."""
from particle_slider_merging.projections import routed_raw_provider


_native = routed_raw_provider("ripple-llm", ('ripple_native', 'ripple_native0101', 'ripple-particle-sliders'))


def merge(request):
    if request["model"] not in ('ripple-llm', 'ripple', 'ripple-particle-sliders'):
        raise ValueError("Unknown ripple-llm product")
    return _native(dict(request, model="ripple-llm"))


merge.open_inference = _native.open_inference
