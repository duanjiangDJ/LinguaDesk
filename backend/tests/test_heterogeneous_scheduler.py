from __future__ import annotations

import threading
import time

from backend.app.pipeline.heterogeneous import GpuMicroBatcher, HardwareDeviceMap
from backend.app.pipeline.nmt_hymt import HyMtOpenVinoTranslator


class _MockBatchTranslator:
    def __init__(self) -> None:
        self.batch_sizes: list[int] = []
        self.device = "GPU"
        self.available = True
        self._lock = threading.Lock()

    def translate_batch(self, items, *, context_history=None):
        time.sleep(0.01)
        with self._lock:
            self.batch_sizes.append(len(items))
        return [f"[{src}->{tgt}] {text}" for (text, src, tgt, _gh) in items]

    def translate(self, text, src_lang=None, tgt_lang=None, glossary_hints=None, context_history=None):
        return f"[{src_lang}->{tgt_lang}] {text}"


def test_hardware_device_map_detects_roles():
    hw = HardwareDeviceMap()
    summary = hw.to_dict()
    assert "devices" in summary
    assert summary["roles"]["asr"]["device"] == "CPU"
    assert summary["roles"]["nmt_final"]["device"] in {"GPU", "CPU"}


def test_gpu_micro_batcher_preserves_order_and_batches_concurrent_requests():
    mock = _MockBatchTranslator()
    batcher = GpuMicroBatcher(mock, max_batch=4, window_ms=25.0)
    try:
        futures = [batcher.submit(f"sentence {i}", "en", "zh") for i in range(6)]
        results = [f.result(timeout=3.0) for f in futures]
    finally:
        batcher.close()
    assert results == [f"[en->zh] sentence {i}" for i in range(6)]
    assert any(sz >= 2 for sz in mock.batch_sizes), f"Expected micro-batching, saw {mock.batch_sizes}"


def test_hymt_prompt_includes_sentinel_and_blocks_context_snowball():
    tr = HyMtOpenVinoTranslator(model_dir="__nonexistent__")
    prompt = tr.build_prompt(
        "我们需要用<T0>实现<T1>。",
        "zh",
        "en",
        glossary_hints=["翻译记忆=Translation Memory"],
        context_history=[("上一句讨论架构。", "The previous sentence discussed architecture.")],
    )
    assert "<T0>" in prompt
    assert "Previous context" not in prompt
    assert " -> " not in prompt
    assert "Use these exact terms" in prompt
    assert prompt.endswith("我们需要用<T0>实现<T1>。")
