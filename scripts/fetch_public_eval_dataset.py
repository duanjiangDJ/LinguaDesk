"""Fetch real public ZH & EN speech test clips (LibriSpeech + SenseVoice/FunASR)
from ModelScope CDN and build a reproducible streaming evaluation manifest.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "benchmarks" / "datasets" / "public_streaming"

PUBLIC_CLIPS = [
    # LibriSpeech test-clean (from k2-fsa / csukuangfj icefall-asr-librispeech)
    {
        "id": "librispeech_0",
        "dataset": "LibriSpeech test-clean",
        "lang": "en",
        "url": "https://www.modelscope.cn/models/csukuangfj/icefall-asr-librispeech-streaming-zipformer-small-2024-03-18/resolve/master/test_wavs/0.wav",
        "filename": "librispeech_0.wav",
        "ref": "AFTER EARLY NIGHTFALL THE YELLOW LAMPS WOULD LIGHT UP HERE AND THERE THE SQUALID QUARTER OF THE BROTHELS",
    },
    {
        "id": "librispeech_1",
        "dataset": "LibriSpeech test-clean",
        "lang": "en",
        "url": "https://www.modelscope.cn/models/csukuangfj/icefall-asr-librispeech-streaming-zipformer-small-2024-03-18/resolve/master/test_wavs/1.wav",
        "filename": "librispeech_1.wav",
        "ref": "GOD AS A DIRECT CONSEQUENCE OF THE SIN WHICH MAN THUS PUNISHED HAD GIVEN HER A LOVELY CHILD WHOSE PLACE WAS ON THAT SAME DISHONORED BOSOM TO CONNECT HER PARENT FOREVER WITH THE RACE AND DESCENT OF MORTALS AND TO BE FINALLY A BLESSED SOUL IN HEAVEN",
    },
    # SenseVoice / FunASR public EN & ZH test WAVs
    {
        "id": "sensevoice_en",
        "dataset": "FunAudioLLM/SenseVoice public test",
        "lang": "en",
        "url": "https://www.modelscope.cn/models/WEAAEW/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/master/test_wavs/en.wav",
        "filename": "sensevoice_en.wav",
        "ref": "The tribal chieftain called for the boy and presented him with fifty pieces of gold",
    },
    {
        "id": "sensevoice_zh",
        "dataset": "FunAudioLLM/SenseVoice public test",
        "lang": "zh",
        "url": "https://www.modelscope.cn/models/WEAAEW/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/master/test_wavs/zh.wav",
        "filename": "sensevoice_zh.wav",
        "ref": "开放时间早上九点至下午五点",
    },
    {
        "id": "paraformer_zh_example",
        "dataset": "FunASR/Paraformer public ZH test",
        "lang": "zh",
        "url": "https://www.modelscope.cn/models/iic/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-pytorch/resolve/master/example/asr_example.wav",
        "filename": "paraformer_zh.wav",
        "ref": "正是因为存在绝对正义所以我们接受现实的相对但是不要因为现实的相对正义我们就认为这个世界没有正义因为如果当你认为这个世界没有正义",
    },
    {
        "id": "morning_scene_zh",
        "dataset": "SenseVoice public ZH long-form",
        "lang": "zh",
        "url": "https://www.modelscope.cn/models/xiaowangge/sherpa-onnx-sense-voice-small/resolve/master/morning_scene.wav",
        "filename": "morning_scene_zh.wav",
        "ref": "清晨的阳光透过薄雾在湖面洒下细碎的金斑岸边的垂柳将绿丝绦垂进水里引得几条小鱼不时探出脑袋搅碎满池倒影",
    },
]


def download(url: str, dest: Path) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 2000:
        print(f"[skip] {dest.name} ({dest.stat().st_size / 1024:.1f} KB)")
        return True
    r = subprocess.run(
        ["curl.exe", "--noproxy", "*", "-L", "--fail", "--connect-timeout", "15", "--max-time", "60", "-sS", "-o", str(dest), url],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0 or not dest.is_file() or dest.stat().st_size < 2000:
        dest.unlink(missing_ok=True)
        print(f"[warn] failed {dest.name}: {r.stderr.strip()}")
        return False
    print(f"[ok] {dest.name} ({dest.stat().st_size / 1024:.1f} KB)")
    return True


def main() -> None:
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    entries = []
    for clip in PUBLIC_CLIPS:
        dest = DATASET_DIR / clip["filename"]
        if download(clip["url"], dest):
            entries.append(
                {
                    "id": clip["id"],
                    "dataset": clip["dataset"],
                    "lang": clip["lang"],
                    "path": str(dest),
                    "ref": clip["ref"],
                }
            )
    manifest_path = DATASET_DIR / "manifest.json"
    manifest_path.write_text(json.dumps({"clips": entries}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved {len(entries)} public clips to {manifest_path}")


if __name__ == "__main__":
    main()
