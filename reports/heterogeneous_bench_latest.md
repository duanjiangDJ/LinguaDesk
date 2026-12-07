# Heterogeneous CPU + Intel Arc 140T GPU Benchmark

- Audio workload: **10 public ZH+EN clips (89.7s total)**
- NMT GPU device: **GPU** (`KV_CACHE_PRECISION=u8`, persistent `CACHE_DIR`, XMX `batch=4`)

## 1. Serial CPU-Only vs Heterogeneous CPU + Arc 140T GPU Overlap

| Mode | Wall Time (s) | Throughput (utt/s) | RTF | Eff. CPU Cores | NMT Device | Speedup |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| Serial CPU-Only (batch=1) | 15.60 | 0.64 | 0.1738 | 5.72 | CPU | 1.00× |
| **Heterogeneous CPU + Arc GPU (XMX batch=4)** | **7.43** | **1.35** | **0.0827** | **2.36** | **GPU** | **2.10×** |

## 2. Multi-Turn Meeting Dialogue Translation Quality

| Model | chrF2 | BLEU-4 | Completeness |
| --- | ---: | ---: | ---: |
| Opus-MT 77M (CT2 INT8) | 49.56 | 29.67 | 1.0 |
| HY-MT1.5-1.8B Isolated (Arc GPU) | 60.5 | 39.2 | 1.0 |
| **HY-MT1.5-1.8B Context-Aware (Arc GPU)** | **66.87** | **46.3** | **0.987** |
