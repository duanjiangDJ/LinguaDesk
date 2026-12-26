/**
 * Real-time 16 kHz mono Int16 PCM microphone capture using WebAudio API.
 */
export class MicStreamer {
  private ctx: AudioContext | null = null;
  private streams: MediaStream[] = [];
  private processor: ScriptProcessorNode | null = null;
  private sources: MediaStreamAudioSourceNode[] = [];
  private active = false;
  private generation = 0;

  async start(onPcmChunk: (int16Bytes: ArrayBuffer, rms: number) => void): Promise<void> {
    if (this.active) return;
    const gen = ++this.generation;
    const acquired: MediaStream[] = [];

    try {
      const micStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
          channelCount: 1,
        },
      });
      acquired.push(micStream);

      if (gen !== this.generation) {
        acquired.forEach((s) => s.getTracks().forEach((t) => t.stop()));
        return;
      }

      const AudioCtx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
      if (!AudioCtx) {
        throw new Error('当前浏览器不支持 WebAudio');
      }
      let ctx: AudioContext;
      try {
        ctx = new AudioCtx({ sampleRate: 16000 });
      } catch {
        ctx = new AudioCtx();
      }
      await ctx.resume();
      if (gen !== this.generation) {
        acquired.forEach((s) => s.getTracks().forEach((t) => t.stop()));
        void ctx.close();
        return;
      }

      this.streams = acquired;
      this.ctx = ctx;

      const mixer = ctx.createGain();
      mixer.gain.value = 1.0;

      const sources: MediaStreamAudioSourceNode[] = [];
      for (const s of acquired) {
        const audioOnly = new MediaStream(s.getAudioTracks());
        const srcNode = ctx.createMediaStreamSource(audioOnly);
        srcNode.connect(mixer);
        sources.push(srcNode);
      }
      this.sources = sources;

      this.processor = ctx.createScriptProcessor(4096, 1, 1);
      const inputRate = ctx.sampleRate;
      const targetRate = 16000;

      this.processor.onaudioprocess = (ev) => {
        if (!this.active || gen !== this.generation) return;
        const input = ev.inputBuffer.getChannelData(0);
        let sumSq = 0;
        for (let i = 0; i < input.length; i++) sumSq += input[i] * input[i];
        const rms = Math.sqrt(sumSq / input.length);

        const resampled = downsampleLinear(input, inputRate, targetRate);
        const pcm16 = new Int16Array(resampled.length);
        for (let i = 0; i < resampled.length; i++) {
          const s = Math.max(-1, Math.min(1, resampled[i]));
          pcm16[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
        }
        onPcmChunk(pcm16.buffer, rms);
      };

      const muteGain = ctx.createGain();
      muteGain.gain.value = 0.0;
      mixer.connect(this.processor);
      this.processor.connect(muteGain);
      muteGain.connect(ctx.destination);
      this.active = true;
    } catch (err) {
      acquired.forEach((s) => s.getTracks().forEach((t) => t.stop()));
      throw err;
    }
  }

  stop(): void {
    this.generation += 1;
    this.active = false;
    this.processor?.disconnect();
    this.sources.forEach((s) => s.disconnect());
    this.streams.forEach((s) => s.getTracks().forEach((t) => t.stop()));
    void this.ctx?.close();
    this.processor = null;
    this.sources = [];
    this.streams = [];
    this.ctx = null;
  }
}

function downsampleLinear(buf: Float32Array, fromRate: number, toRate: number): Float32Array {
  if (fromRate === toRate) return buf;
  const ratio = fromRate / toRate;
  const outLen = Math.floor(buf.length / ratio);
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const a = buf[idx] ?? 0;
    const b = buf[Math.min(idx + 1, buf.length - 1)] ?? a;
    out[i] = a + (b - a) * frac;
  }
  return out;
}
