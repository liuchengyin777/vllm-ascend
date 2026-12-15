"""HiSparse CPU Cover (Scheme A: Host Dynamic UBDMA) for vLLM-Ascend 0.34."""
from vllm_ascend.hisparse.cpu_cover.worker import (
    AsyncHostUbdmaDecodeWorker,
    AsyncUbdma034Manager,
)

__all__ = ["AsyncHostUbdmaDecodeWorker", "AsyncUbdma034Manager"]
