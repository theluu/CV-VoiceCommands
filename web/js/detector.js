// Nhận lệnh thời gian thực trong trình duyệt bằng MediaPipe Audio Classifier (tasks-audio) với mô hình tự train.
import { Mic, dbfs } from './audio.js';

const VERSION = '1.2.3';
const BUNDLE = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-audio@${VERSION}/audio_bundle.mjs`;
const WASM = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-audio@${VERSION}/wasm`;
let fileset = null;

export class CommandDetector {
  /**
   * modelUrl: file .tflite (có metadata); labels: [{id, name, kind}];
   * onScores(scores, info): mỗi lần chấm (~4 lần/giây); onCommand({id, name, score}): khi nhận được lệnh.
   */
  constructor({ modelUrl, labels, threshold = 0.6, cooldownMs = 1200, hopMs = 250, minDb = -50, onScores, onCommand }) {
    Object.assign(this, { modelUrl, labels, threshold, cooldownMs, hopMs, minDb, onScores, onCommand });
    this.commands = new Set(labels.filter((l) => l.kind === 'command').map((l) => l.id));
    this.names = Object.fromEntries(labels.map((l) => [l.id, l.name]));
    this.clf = null; this.mic = null; this.prev = null; this.lastFire = 0; this.lastLabel = null; this.streak = 0;
  }

  async load() {
    const audio = await import(BUNDLE);
    fileset = fileset || (await audio.FilesetResolver.forAudioTasks(WASM));
    this.clf = await audio.AudioClassifier.createFromOptions(fileset, { baseOptions: { modelAssetPath: this.modelUrl }, maxResults: -1 });
    return this;
  }

  /** Chấm một đoạn (đúng ~0,975 s) — dùng chung cho micro và cho kiểm thử. */
  classify(samples, rate) {
    const t0 = performance.now();
    const res = this.clf.classify(samples, rate);
    const cats = res?.[0]?.classifications?.[0]?.categories || [];
    const scores = Object.fromEntries(cats.map((c) => [c.categoryName, c.score]));
    return { scores, ms: performance.now() - t0 };
  }

  /** Quyết định có phát lệnh không: làm mượt 2 lần chấm, cần đạt ngưỡng, có thời gian chờ. */
  decide(scores, now = performance.now()) {
    const avg = this.prev ? Object.fromEntries(Object.keys(scores).map((k) => [k, (scores[k] + (this.prev[k] || 0)) / 2])) : scores;
    this.prev = scores;
    const top = Object.keys(avg).reduce((a, b) => (avg[a] > avg[b] ? a : b));
    if (!this.commands.has(top) || avg[top] < this.threshold) { this.lastLabel = null; return { top, avg, fired: null }; }
    if (now - this.lastFire < this.cooldownMs) return { top, avg, fired: null };
    this.lastFire = now; this.lastLabel = top;
    return { top, avg, fired: { id: top, name: this.names[top] || top, score: avg[top] } };
  }

  async start() {
    if (!this.clf) await this.load();
    let ring = null, pos = 0, since = 0, rate = 0;
    this.mic = new Mic((x, r) => {
      if (!ring) { rate = r; ring = new Float32Array(Math.round(0.975 * r)); }
      for (let i = 0; i < x.length; i++) { ring[pos] = x[i]; pos = (pos + 1) % ring.length; }
      since += (x.length / r) * 1000;
      if (since < this.hopMs) return;
      since = 0;
      const win = new Float32Array(ring.length);
      win.set(ring.subarray(pos)); win.set(ring.subarray(0, pos), ring.length - pos);
      const level = dbfs(win);
      if (level < this.minDb) {                      // quá im lặng: không chấm, coi như tiếng nền
        this.prev = null;
        this.onScores?.(null, { level, ms: 0, silent: true });
        return;
      }
      const { scores, ms } = this.classify(win, rate);
      const d = this.decide(scores);
      this.onScores?.(d.avg, { level, ms, top: d.top });
      if (d.fired) this.onCommand?.(d.fired);
    });
    await this.mic.start();
  }

  stop() { this.mic?.stop(); this.mic = null; }
  close() { this.stop(); this.clf?.close(); this.clf = null; }
}
