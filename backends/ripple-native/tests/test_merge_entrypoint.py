"""The public loader forwards one unchanged text request for a merge."""
from pathlib import Path
from unittest.mock import patch
import pytest


def test_merged_text_uses_native_render_and_original_request(tmp_path):
    pytest.importorskip("particle_slider_merging.union")
    from ripple_native_public.text_api import _open_original
    from ripple_native_public.merge import merge

    artifact = Path(tmp_path) / "union.safetensors"
    request = {"ids": [13], "max_new_tokens": 4}
    with (patch("particle_slider_merging.union.is_union", return_value=True),
          patch.object(merge, "open_inference", return_value="attached") as attach):
        assert _open_original(artifact, options={"device": "cpu"},
                              strength=.75, native_request=request) == "attached"
    attach.assert_called_once_with(artifact, operation="render", options={"device": "cpu"},
                                   strength=.75, output_type="text", native_request=request)
