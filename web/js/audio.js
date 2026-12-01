// Âm thanh phía trình duyệt: micro, đổi tần số về 16 kHz, mã hoá WAV, tách đoạn có tiếng nói (VAD).
export const SR = 16000;
export const MIC_CONSTRAINTS = { audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: 1 } };

export const dbfs = (x) => { let s = 0; for (let i = 0; i < x.length; i++) s += x[i] * x[i]; const r = Math.sqrt(s / Math.max(1, x.length)); return r > 1e-6 ? 20 * Math.log10(r) : -120; };

/** Đổi tần số lấy mẫu bằng OfflineAudioContext (có lọc chống chồng phổ). */
export async function resampleTo(x, rate, target = SR) {
  if (rate === target) return x;
  const n = Math.max(1, Math.round((x.length * target) / rate));
  const ctx = new OfflineAudioContext(1, n, target);
  const buf = ctx.createBuffer(1, x.length, rate); buf.copyToChannel(x, 0);
  const src = ctx.createBufferSource(); src.buffer = buf; src.connect(ctx.destination); src.start();
  return (await ctx.startRendering()).getChannelData(0);
}

/** WAV PCM 16 bit, mono. */
export function encodeWav(x, rate = SR) {
  const b = new ArrayBuffer(44 + x.length * 2), v = new DataView(b);
  const w = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  w(0, 'RIFF'); v.setUint32(4, 36 + x.length * 2, true); w(8, 'WAVE'); w(12, 'fmt ');
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true); v.setUint32(24, rate, true);
  v.setUint32(28, rate * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true); w(36, 'data'); v.setUint32(40, x.length * 2, true);
  for (let i = 0; i < x.length; i++) v.setInt16(44 + i * 2, Math.max(-1, Math.min(1, x[i])) * 0x7fff, true);
  return new Blob([b], { type: 'audio/wav' });
}

/**
 * Micro liên tục: gọi onBlock(samples, rate) cho từng khối ~43 ms.
 * Dùng ScriptProcessor vì chạy được ở mọi trình duyệt (kể cả Safari iPhone).
 */
export class Mic {
  constructor(onBlock) { this.onBlock = onBlock; this.ctx = null; this.stream = null; }
  async start() {
    this.stream = await navigator.mediaDevices.getUserMedia(MIC_CONSTRAINTS);
    this.ctx = new AudioContext();
    await this.ctx.resume();
    const src = this.ctx.createMediaStreamSource(this.stream);
    const proc = this.ctx.createScriptProcessor(2048, 1, 1);
    proc.onaudioprocess = (e) => this.onBlock(new Float32Array(e.inputBuffer.getChannelData(0)), this.ctx.sampleRate);
    const mute = this.ctx.createGain(); mute.gain.value = 0;
    src.connect(proc); proc.connect(mute); mute.connect(this.ctx.destination);
    return this.ctx.sampleRate;
  }
  stop() { this.stream?.getTracks().forEach((t) => t.stop()); this.ctx?.close(); this.stream = this.ctx = null; }
}

/**
 * Tách từng câu nói từ luồng micro (VAD theo năng lượng, ngưỡng tự thích nghi với tiếng nền).
 * onUtterance(samples, rate): một câu nói (kèm 0,2 s trước và sau).
 */
export class UtteranceDetector {
  constructor(onUtterance, { minMs = 150, maxMs = 1600, silenceMs = 300, riseDb = 14, minDb = -48 } = {}) {
    Object.assign(this, { onUtterance, minMs, maxMs, silenceMs, riseDb, minDb });
    this.floor = -60; this.buf = []; this.speaking = false; this.quiet = 0; this.pre = [];
  }
  push(x, rate) {
    const db = dbfs(x), ms = (x.length / rate) * 1000;
    const thr = Math.max(this.minDb, this.floor + this.riseDb);
    if (!this.speaking) {
      this.floor = db < this.floor + 6 ? this.floor * 0.95 + db * 0.05 : this.floor;   // tiếng nền thay đổi chậm
      this.pre.push(x); while (this.pre.length * ms > 250) this.pre.shift();
      if (db > thr) { this.speaking = true; this.buf = [...this.pre, x]; this.quiet = 0; }
    } else {
      this.buf.push(x);
      this.quiet = db < thr - 4 ? this.quiet + ms : 0;
      const dur = this.buf.length * ms;
      if (this.quiet >= this.silenceMs || dur >= this.maxMs) {
        this.speaking = false; this.pre = [];
        if (dur - this.quiet >= this.minMs && dur < this.maxMs + 200) {
          const out = new Float32Array(this.buf.reduce((n, b) => n + b.length, 0));
          let o = 0; for (const b of this.buf) { out.set(b, o); o += b.length; }
          this.onUtterance(out, rate);
        }
        this.buf = [];
      }
    }
    return { db, threshold: thr, speaking: this.speaking };
  }
}

/** Vẽ dạng sóng lên canvas. */
export function drawWave(canvas, x, color = '#4cd471') {
  const c = canvas.getContext('2d'), W = (canvas.width = canvas.clientWidth * devicePixelRatio), H = (canvas.height = canvas.clientHeight * devicePixelRatio);
  c.clearRect(0, 0, W, H); c.strokeStyle = color; c.lineWidth = devicePixelRatio;
  const step = Math.max(1, Math.floor(x.length / W));
  c.beginPath();
  for (let i = 0; i < W; i++) {
    let mn = 1, mx = -1;
    for (let k = i * step; k < Math.min(x.length, (i + 1) * step); k++) { mn = Math.min(mn, x[k]); mx = Math.max(mx, x[k]); }
    c.moveTo(i, H / 2 - mx * H / 2); c.lineTo(i, H / 2 - mn * H / 2);
  }
  c.stroke();
}
