# Expanded 18-Speaker Multi-Corpus Diarization Evaluation

Pool: **18 distinct real public human voices across 8 corpora** (LibriSpeech, VoxCeleb, 3D-Speaker, CN-Celeb, AISHELL-1, THCHS-30, FunASR SeACo, SenseVoice Multilingual).

| Scenario | Evaluated Turns | Speaker Accuracy | Clusters | 9th+10th Overflow |
| --- | ---: | ---: | :---: | :---: |
| 1. Pool A: 8-Spk Multi-Turn (24t) | 16 | **100.0%** | 8/8 | 2/2 (100%) |
| 2. Pool B: Disjoint 8-Spk (24t) | 16 | **75.0%** | 8/8 | 1/2 (50%) |
| 3. Imbalanced (6 active + 2 rare) | 14 | **100.0%** | 8/8 | 2/2 (100%) |
| 4. Short Turns (1.0s) | 8 | **100.0%** | 8/8 | 2/2 (100%) |
| 5. Ultra-Short Interjections (0.75s) | 8 | **100.0%** | 8/8 | 2/2 (100%) |
| 6. Noisy 15 dB Meeting | 16 | **100.0%** | 8/8 | 2/2 (100%) |
| 7. Noisy 8 dB Meeting | 8 | **100.0%** | 8/8 | 2/2 (100%) |
| 8. Extreme 3 dB Noisy Meeting | 8 | **100.0%** | 8/8 | 2/2 (100%) |
| 9. Cross-Recording Same-Speaker (4 corpora) | 4 | **100.0%** | 8/8 | N/A |
| 10a. Zero-Pause Switch (8 pairs, 16 speakers) | 8 | **75.0%** (exact single split) | — | — |
| 10b. 3-Speaker Zero-Pause Continuous Chain | 2 splits | **100.0%** (`[3300.0, 6000.0]`) | — | — |
| 10c. Human Relabel Feedback Follow-Through | 1 | **100.0%** | — | — |
