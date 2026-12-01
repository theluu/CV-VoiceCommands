import { api } from '../api.js';
import { CommandDetector } from '../detector.js';
import { esc, toast, biasWarning } from '../util.js';

// Đồng hồ bấm giờ điều khiển bằng giọng nói: bắt đầu / dừng lại / tiếp tục / kết thúc.
let det = null, raf = 0;
export function cleanup() { det?.close(); det = null; cancelAnimationFrame(raf); }

const fmt = (ms) => { const s = Math.floor(ms / 1000); return `${String(Math.floor(s / 60)).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}.${String(Math.floor((ms % 1000) / 10)).padStart(2, '0')}`; };

export async function render(el) {
  const { active } = await api.models();
  if (!active) { el.innerHTML = '<h1>Demo</h1><div class="card"><p>Chưa có mô hình. <a href="#/train">Huấn luyện trước →</a></p></div>'; return; }
  const model = await api.model(active);
  const { labels } = model;
  const ACTIONS = { bat_dau: 'start', tiep_tuc: 'resume', dung_lai: 'pause', ket_thuc: 'stop' };
  const usable = labels.filter((l) => ACTIONS[l.id]);
  el.innerHTML = `<h1>⏱️ Đồng hồ bấm giờ bằng giọng nói</h1>
    <p class="sub">Rảnh tay hoàn toàn: nói lệnh để điều khiển. Hợp cho tập thể dục, nấu ăn, thuyết trình…</p>${biasWarning(model)}
    <div class="card" style="padding:34px 18px">
      <div class="stopwatch" id="time">00:00.00</div>
      <div class="state" id="state">Bấm “Bật micro” rồi nói <b>“bắt đầu”</b></div>
      <div class="cmds" style="margin:22px 0">${usable.map((l) => `<span data-l="${l.id}">${esc(l.name)}</span>`).join('')}</div>
      <div class="row" style="justify-content:center"><button class="primary" id="mic">🎙️ Bật micro</button></div>
      <div class="events" id="laps" style="max-width:420px;margin:18px auto 0"></div>
    </div>
    ${usable.length < 4 ? '<p class="muted">Gợi ý: demo dùng 4 lệnh mặc định bắt đầu / dừng lại / tiếp tục / kết thúc.</p>' : ''}`;
  const $ = (id) => el.querySelector('#' + id);
  let state = 'idle', t0 = 0, acc = 0;
  const now = () => acc + (state === 'running' ? performance.now() - t0 : 0);
  const tick = () => { $('time').textContent = fmt(now()); raf = requestAnimationFrame(tick); };
  tick();
  const STATE_TXT = { idle: 'Sẵn sàng — nói “bắt đầu”', running: '▶ Đang chạy — nói “dừng lại” hoặc “kết thúc”', paused: '⏸ Tạm dừng — nói “tiếp tục” hoặc “kết thúc”' };
  function apply(id) {
    const a = ACTIONS[id]; if (!a) return;
    if ((a === 'start' && state !== 'running') || (a === 'resume' && state === 'paused')) {
      if (a === 'start' && state === 'idle') acc = 0;
      state = 'running'; t0 = performance.now();
    } else if (a === 'pause' && state === 'running') { acc = now(); state = 'paused'; }
    else if (a === 'stop' && state !== 'idle') {
      const total = now(); state = 'idle'; acc = total;
      $('laps').insertAdjacentHTML('afterbegin', `<div><b>${fmt(total)}</b><span class="muted">${new Date().toLocaleTimeString('vi-VN')}</span></div>`);
    } else return;
    $('state').textContent = STATE_TXT[state];
    const chip = el.querySelector(`.cmds [data-l="${id}"]`);
    chip?.classList.add('hit'); setTimeout(() => chip?.classList.remove('hit'), 700);
  }
  $('mic').onclick = async () => {
    if (det) { cleanup(); tick(); $('mic').textContent = '🎙️ Bật micro'; return; }
    $('mic').disabled = true; $('mic').textContent = 'Đang nạp…';
    try {
      det = new CommandDetector({ modelUrl: location.origin + api.modelUrl(active), labels, threshold: 0.6, onCommand: (c) => apply(c.id) });
      await det.start(); $('mic').textContent = '⏹️ Tắt micro'; $('state').textContent = STATE_TXT[state];
    } catch (err) { toast('Lỗi: ' + err.message, 'bad'); det = null; $('mic').textContent = '🎙️ Bật micro'; }
    $('mic').disabled = false;
  };
}
