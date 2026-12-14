"""Triton Python backend for title encoding and FAISS top-five retrieval."""

import os
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import triton_python_backend_utils as pb_utils

from similar_questions.search import SearchEngine


class TritonPythonModel:
    """Serve the same search pipeline used by the local Python client."""

    def initialize(self, args: dict[str, str]) -> None:
        """Load artifacts and the pinned encoder once per model instance."""
        self.engine = SearchEngine(
            Path(os.environ.get("SEARCH_INDEX_DIR", "/artifacts")),
            device="cpu",
        )

    def execute(self, requests: list[Any]) -> list[Any]:
        """Return one response per request, isolating errors between requests."""
        responses = []
        for request in requests:
            try:
                tensor = pb_utils.get_input_tensor_by_name(request, "QUERY")
                if tensor is None:
                    raise ValueError("Missing QUERY tensor")
                values = tensor.as_numpy()
                if values.ndim != 1 or values.size == 0:
                    raise ValueError("QUERY must be a non-empty one-dimensional tensor")
                queries = []
                for value in values:
                    if isinstance(value, bytes):
                        value = value.decode("utf-8")
                    if not isinstance(value, str):
                        raise ValueError("QUERY must contain UTF-8 strings")
                    queries.append(value)
                result = self.engine.search(queries)
                # Object arrays of bytes preserve UTF-8 and trailing zero bytes.
                titles = np.array(
                    [[title.encode("utf-8") for title in row] for row in result.titles],
                    dtype=object,
                )
                responses.append(
                    pb_utils.InferenceResponse(
                        output_tensors=[
                            pb_utils.Tensor("IDS", result.ids),
                            pb_utils.Tensor("TITLES", titles),
                            pb_utils.Tensor("SCORES", result.scores),
                        ]
                    )
                )
            except (ValueError, UnicodeError) as error:
                responses.append(
                    pb_utils.InferenceResponse(
                        error=pb_utils.TritonError(
                            str(error), pb_utils.TritonError.INVALID_ARG
                        )
                    )
                )
            except Exception:
                pb_utils.Logger.log_error(traceback.format_exc())
                responses.append(
                    pb_utils.InferenceResponse(
                        error=pb_utils.TritonError("Search failed; see server logs")
                    )
                )
        return responses
