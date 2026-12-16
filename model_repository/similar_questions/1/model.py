"""Triton Python backend for exact FAISS search over question embeddings."""

from __future__ import annotations

import json
import os
import traceback
from pathlib import Path

import numpy as np
import triton_python_backend_utils as pb_utils

from similar_questions.search import TOP_K, load_index


class TritonPythonModel:
    """Load one CPU index per instance and serve nearest-neighbor IDs."""

    def initialize(self, args: dict[str, str]) -> None:
        """Check the persisted index against Triton's input and output shapes."""
        self.index = load_index(Path(os.environ.get("SEARCH_INDEX_DIR", "/artifacts")))
        config = json.loads(args["model_config"])
        input_dims = config["input"][0]["dims"]
        output_dims = config["output"][0]["dims"]
        if input_dims != [self.index.d] or output_dims != [TOP_K]:
            raise ValueError("Search dimensions do not match the Triton configuration")

    def execute(
        self, requests: list[pb_utils.InferenceRequest]
    ) -> list[pb_utils.InferenceResponse]:
        """Return one response per request, isolating errors between requests."""
        responses = []
        for request in requests:
            try:
                tensor = pb_utils.get_input_tensor_by_name(request, "EMBEDDING")
                if tensor is None:
                    raise ValueError("Missing EMBEDDING tensor")
                vector = tensor.as_numpy()
                if vector.shape != (self.index.d,) or vector.dtype != np.float32:
                    raise ValueError(f"Expected EMBEDDING FP32[{self.index.d}]")
                if not np.isfinite(vector).all() or not vector.any():
                    raise ValueError("Expected a finite nonzero embedding")
                _, ids = self.index.search(vector[np.newaxis, :], TOP_K)
                output = pb_utils.Tensor("NEIGHBOR_IDS", ids[0])
                responses.append(pb_utils.InferenceResponse(output_tensors=[output]))
            except ValueError as error:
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
