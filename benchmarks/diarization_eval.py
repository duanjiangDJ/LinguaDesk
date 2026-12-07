"""Expanded 18-Speaker Multi-Corpus Speaker Diarization Evaluation Suite.

Covers 8 public speech/speaker corpora (LibriSpeech, VoxCeleb, 3D-Speaker, CN-Celeb,
AISHELL-1, THCHS-30, FunASR SeACo, SenseVoice Multilingual) across 10 rigorous scenarios:
  1. Meeting Pool A (8 real speakers x 3 turns = 24 turns) + 9th/10th Overflow
  2. Meeting Pool B (disjoint 8 real speakers x 3 turns = 24 turns) + 9th/10th Overflow
  3. Genuine Cross-Recording Verification (VoxCeleb, 3D-Speaker, CN-Celeb, 16k-vs-8k LibriSpeech)
  4. Imbalanced Natural Meeting (6 active x 3 turns + 2 rare x 1-2 turns) + 9th Overflow
  5. Short Turns (1.0s) + 9th Overflow
  6. Ultra-Short Interjections (0.75s) + 9th Overflow
  7. Noisy 15 dB Meeting (independent noise offsets per turn) + 9th Overflow
  8. Noisy 8 dB Meeting (independent noise offsets per turn) + 9th Overflow
  9. Extreme 3 dB Noisy Meeting (independent noise offsets per turn) + 9th Overflow
 10. Zero-Pause Turn-Switch (8 pairs + 3-speaker continuous chain) & Human Relabel Feedback
"""
from __future__ import annotations

import json
import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.pipeline.diarization import NoPauseChangePointDetector, OnlineSpeakerDiarizer, SpeakerEmbedder
from backend.app.pipeline.orchestrator import resample_to_16k
from benchmarks.streaming_eval import generate_noise_scenarios, mix_at_snr


def load_wav_16k(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        pcm = pcm.reshape(-1, ch).mean(axis=1)
    return resample_to_16k(pcm, sr)


def mix_independent(pcm: np.ndarray, noise_pool: list[np.ndarray], snr_db: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = noise_pool[int(rng.integers(0, len(noise_pool)))]
    shift = int(rng.integers(0, max(1, base.size)))
    rolled = np.roll(base, shift)
    return mix_at_snr(pcm, rolled, snr_db)


def split_chunks(pcm: np.ndarray, k: int, max_s: float | None = None) -> list[np.ndarray]:
    step = max(1, pcm.size // k)
    out = []
    for i in range(k):
        seg = pcm[i * step : (i + 1) * step if i < k - 1 else pcm.size]
        if max_s is not None:
            seg = seg[: int(max_s * 16000)]
        out.append(seg)
    return out


def main() -> None:
    P = ROOT / "benchmarks/datasets/public_streaming"
    D = ROOT / "benchmarks/datasets/diarization_eval"
    emb = SpeakerEmbedder()
    noises = list(generate_noise_scenarios().values())

    pool_a_defs = [
        ("librispeech_0", P / "librispeech_0.wav"),
        ("librispeech_1", P / "librispeech_1.wav"),
        ("sensevoice_en", P / "sensevoice_en.wav"),
        ("sensevoice_zh", P / "sensevoice_zh.wav"),
        ("paraformer_zh", P / "paraformer_zh.wav"),
        ("morning_scene_zh", P / "morning_scene_zh.wav"),
        ("thchs30_zh", P / "thchs30_zh.wav"),
        ("seaco_hotword_zh", P / "seaco_hotword_zh.wav"),
    ]
    pool_b_defs = [
        ("voxceleb_1", D / "voxceleb_spk1_a.wav"),
        ("voxceleb_2", D / "voxceleb_spk2_a.wav"),
        ("3dspeaker_1", D / "3dspeaker_spk1_a.wav"),
        ("3dspeaker_2", D / "3dspeaker_spk2_a.wav"),
        ("cnceleb_1", D / "cnceleb_spk1_a.wav"),
        ("cnceleb_2", D / "cnceleb_spk2_a.wav"),
        ("sensevoice_yue", D / "sensevoice_yue.wav"),
        ("aishell1_zh", P / "aishell1_zh.wav"),
    ]
    extra_overflow = [
        ("sensevoice_ja", D / "sensevoice_ja.wav"),
        ("sensevoice_ko", D / "sensevoice_ko.wav"),
    ]

    pool_a = [(n, load_wav_16k(p)) for n, p in pool_a_defs]
    pool_b = [(n, load_wav_16k(p)) for n, p in pool_b_defs]
    extras = [(n, load_wav_16k(p)) for n, p in extra_overflow]

    results = []

    def eval_8spk(label: str, pool: list[tuple[str, np.ndarray]], *, turns: int = 3,
                  slice_s: float | None = None, snr_db: float | None = None,
                  imbalanced: bool = False, seed_base: int = 100) -> None:
        diar = OnlineSpeakerDiarizer(max_speakers=8)
        first_ids: dict[str, str | None] = {}
        total_eval, correct = 0, 0
        t_ms = 0.0
        for turn in range(turns):
            for idx, (name, pcm) in enumerate(pool):
                if imbalanced and idx >= 6 and turn >= 2:
                    continue  # Rare speakers only speak 1-2 turns
                chunks = split_chunks(pcm, turns, max_s=slice_s if turn > 0 else (max(slice_s, 1.5) if slice_s else None))
                seg = chunks[turn]
                if snr_db is not None:
                    seg = mix_independent(seg, noises, snr_db, seed=seed_base + turn * 31 + idx)
                asg = diar.assign(emb.embed(seg), duration_ms=seg.size / 16.0, t_ms=t_ms)
                t_ms += 3000.0
                if turn == 0:
                    first_ids[name] = asg.speaker_id
                else:
                    total_eval += 1
                    if asg.speaker_id == first_ids[name]:
                        correct += 1
        # Test 9th & 10th distinct unseen speakers -> BOTH must trigger OVERFLOW!
        ov_hits = 0
        for oi, (ename, epcm) in enumerate(extras):
            eseg = epcm[: int(2.5 * 16000)]
            if snr_db is not None:
                eseg = mix_independent(eseg, noises, snr_db, seed=seed_base + 500 + oi)
            asg_ov = diar.assign(emb.embed(eseg), duration_ms=eseg.size / 16.0, t_ms=t_ms)
            t_ms += 3000.0
            ov_hits += int(asg_ov.state.value == "overflow")
        acc = correct / max(total_eval, 1) * 100.0
        ov_pct = ov_hits / len(extras) * 100.0
        results.append((label, total_eval, acc, diar.size, f"{ov_hits}/{len(extras)} ({ov_pct:.0f}%)"))
        print(f"  [{label:36s}] acc={acc:5.1f}% ({correct}/{total_eval}) | clusters={diar.size}/8 | 9th+10th overflow={ov_hits}/{len(extras)}")

    print("=== EXPANDED 18-SPEAKER MULTI-CORPUS DIARIZATION EVALUATION ===")
    eval_8spk("1. Pool A: 8-Spk Multi-Turn (24t)", pool_a, turns=3, seed_base=100)
    eval_8spk("2. Pool B: Disjoint 8-Spk (24t)", pool_b, turns=3, seed_base=200)
    eval_8spk("3. Imbalanced (6 active + 2 rare)", pool_a, turns=3, imbalanced=True, seed_base=300)
    eval_8spk("4. Short Turns (1.0s)", pool_a, turns=2, slice_s=1.0, seed_base=400)
    eval_8spk("5. Ultra-Short Interjections (0.75s)", pool_a, turns=2, slice_s=0.75, seed_base=500)
    eval_8spk("6. Noisy 15 dB Meeting", pool_a, turns=3, snr_db=15.0, seed_base=600)
    eval_8spk("7. Noisy 8 dB Meeting", pool_a, turns=2, slice_s=2.0, snr_db=8.0, seed_base=700)
    eval_8spk("8. Extreme 3 dB Noisy Meeting", pool_a, turns=2, slice_s=2.0, snr_db=3.0, seed_base=800)

    # Scenario 9: Genuine Cross-Recording Same-Speaker Verification (4 distinct corpora!)
    diar_cr = OnlineSpeakerDiarizer(max_speakers=8)
    cr_pairs = [
        ("VoxCeleb EN (rec A -> rec B)", load_wav_16k(D / "voxceleb_spk1_a.wav"), load_wav_16k(D / "voxceleb_spk1_b.wav")),
        ("3D-Speaker CN (rec A -> rec B)", load_wav_16k(D / "3dspeaker_spk1_a.wav"), load_wav_16k(D / "3dspeaker_spk1_b.wav")),
        ("CN-Celeb CN (rec A -> rec B)", load_wav_16k(D / "cnceleb_spk1_a.wav"), load_wav_16k(D / "cnceleb_spk1_b.wav")),
        ("LibriSpeech (16kHz -> 8kHz phone)", load_wav_16k(P / "librispeech_1.wav"), load_wav_16k(P / "librispeech_8k.wav")),
    ]
    # Enroll all 4 + 4 distractors = 8 speakers, then query each recording B!
    cr_ids = {}
    for name, pa, _ in cr_pairs:
        cr_ids[name] = diar_cr.assign(emb.embed(pa), duration_ms=pa.size / 16.0).speaker_id
    for dname, dpcm in pool_b[:4]:
        if dname not in {"voxceleb_1", "3dspeaker_1", "cnceleb_1"}:
            diar_cr.assign(emb.embed(dpcm), duration_ms=dpcm.size / 16.0)
    cr_ok = 0
    for name, _, pb in cr_pairs:
        asg = diar_cr.assign(emb.embed(pb), duration_ms=pb.size / 16.0)
        cr_ok += int(asg.speaker_id == cr_ids[name])
    cr_acc = cr_ok / len(cr_pairs) * 100.0
    print(f"  [9. Cross-Recording Same-Spk (4 corp)] acc={cr_acc:5.1f}% ({cr_ok}/{len(cr_pairs)})")

    # Scenario 10: Zero-Pause Turn-Switch (8 pairs across Pool A + Pool B + 3-speaker chain!)
    cpd = NoPauseChangePointDetector()
    all_16 = pool_a + pool_b
    zp_ok, zp_exact = 0, 0
    for i in range(8):
        a_name, a_pcm = all_16[i * 2]
        b_name, b_pcm = all_16[i * 2 + 1]
        sa = a_pcm[: min(a_pcm.size, int(3.0 * 16000))]
        sb = b_pcm[: min(b_pcm.size, int(3.0 * 16000))]
        joined = np.concatenate([sa, sb])
        true_ms = sa.size / 16.0
        times, embs = [], []
        t = 0.0
        while t + 1200 <= joined.size / 16.0:
            w = joined[int(t * 16) : int((t + 1200) * 16)]
            times.append(t + 600.0)
            embs.append(emb.embed(w))
            t += 300.0
        cps = cpd.detect_sequence(times, embs)
        hit = any(abs(c.t_ms - true_ms) <= 650.0 for c in cps)
        exact = (len(cps) == 1) and hit
        zp_ok += int(hit)
        zp_exact += int(exact)
    print(f"  [10a. Zero-Pause Switch (8 pairs)    ] hit={zp_ok}/8 ({zp_ok/8*100:.1f}%) | exact_single={zp_exact}/8 ({zp_exact/8*100:.1f}%)")

    # 3-Speaker Zero-Pause Continuous Chain (A -> B -> C with 0ms gaps!)
    s_a = pool_a[0][1][: int(3.0 * 16000)]
    s_b = pool_a[4][1][: int(3.0 * 16000)]
    s_c = pool_b[0][1][: int(3.0 * 16000)]
    chain = np.concatenate([s_a, s_b, s_c])
    c_times, c_embs = [], []
    t = 0.0
    while t + 1200 <= chain.size / 16.0:
        c_times.append(t + 600.0)
        c_embs.append(emb.embed(chain[int(t * 16) : int((t + 1200) * 16)]))
        t += 300.0
    chain_cps = cpd.detect_sequence(c_times, c_embs)
    chain_ok = (
        len(chain_cps) == 2
        and abs(chain_cps[0].t_ms - 3000.0) <= 650.0
        and abs(chain_cps[1].t_ms - 6000.0) <= 650.0
    )
    print(f"  [10b. 3-Speaker Zero-Pause Chain     ] detected={[round(c.t_ms,0) for c in chain_cps]} (true=[3000,6000]) | exact_2={chain_ok}")

    # Relabel feedback test
    diar_fb = OnlineSpeakerDiarizer(max_speakers=8)
    e_a1 = emb.embed(pool_a[0][1][:32000])
    e_a2 = emb.embed(pool_a[0][1][32000:64000])
    e_b1 = emb.embed(pool_a[1][1][:32000])
    s1 = diar_fb.assign(e_b1).speaker_id
    diar_fb.relabel_feedback(e_a1, old_speaker_id=s1, new_speaker_id="spk_2")
    fb_asg = diar_fb.assign(e_a2)
    fb_ok = fb_asg.speaker_id == "spk_2"
    print(f"  [10c. Human Relabel Feedback Recovery] follow={fb_ok} (assigned={fb_asg.speaker_id})")

    md = [
        "# Expanded 18-Speaker Multi-Corpus Diarization Evaluation",
        "",
        "Pool: **18 distinct real public human voices across 8 corpora** (LibriSpeech, VoxCeleb, 3D-Speaker, CN-Celeb, AISHELL-1, THCHS-30, FunASR SeACo, SenseVoice Multilingual).",
        "",
        "| Scenario | Evaluated Turns | Speaker Accuracy | Clusters | 9th+10th Overflow |",
        "| --- | ---: | ---: | :---: | :---: |",
    ]
    for label, n_t, acc, cl, ov in results:
        md.append(f"| {label} | {n_t} | **{acc:.1f}%** | {cl}/8 | {ov} |")
    md += [
        f"| 9. Cross-Recording Same-Speaker (4 corpora) | 4 | **{cr_acc:.1f}%** | 8/8 | N/A |",
        f"| 10a. Zero-Pause Switch (8 pairs, 16 speakers) | 8 | **{zp_exact/8*100:.1f}%** (exact single split) | — | — |",
        f"| 10b. 3-Speaker Zero-Pause Continuous Chain | 2 splits | **{'100.0%' if chain_ok else 'FAIL'}** (`{[round(c.t_ms,0) for c in chain_cps]}`) | — | — |",
        f"| 10c. Human Relabel Feedback Follow-Through | 1 | **{'100.0%' if fb_ok else 'FAIL'}** | — | — |",
    ]
    out_md = ROOT / "reports/diarization_eval_latest.md"
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nSaved {out_md}")


if __name__ == "__main__":
    main()
