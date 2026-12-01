import { api } from '../api.js';
import { CommandDetector } from '../detector.js';
import { esc, toast, biasWarning } from '../util.js';

let det = null;
export function cleanup() { det?.close(); det = null; }

export async function render(el) {
  const { active } = await api.models();
  if (!active) { el.innerHTML = '<h1>Thử nghiệm</h1><div class="card"><p>Chưa có mô hình. <a href="#/train">Huấn luyện trước →</a></p></div>'; return; }
  const model = await api.model(active);
  const labels = model.labels;
  el.innerHTML = `<h1>Thử nghiệm</h1>
    <p class="sub">Mô hình <b>${esc(active)}</b> chạy <b>ngay trong trình duyệt</b> bằng MediaPipe Audio Classifier (WebAssembly) — âm thanh không rời máy bạn.</p>${biasWarning(model)}
    <div class="grid g2" style="align-items:start">
      <div class="card">
        <div class="row"><h2 style="margin:0">🎙️ Nghe trực tiếp</h2><span class="spacer"></span><span class="muted" id="perf"></span></div>
        <div class="heard" id="heard" style="margin:16px 0">—</div>
        <div class="scores" id="scores">${labels.map((l) => `<div class="score ${l.kind === 'command' ? 'cmd' : 'sys'}" data-l="${l.id}"><span>${esc(l.name)}</span><div class="bar"><i></i></div><span class="v">0%</span></div>`).join('')}</div>
        <div class="row" style="margin-top:16px">
          <button class="primary" id="start">▶️ Bắt đầu nghe</button>
          <label class="field" style="flex-direction:row;align-items:center">Ngưỡng <input type="range" id="thr" min="0.3" max="0.95" step="0.05" value="0.6"> <b id="thrV">0.60</b></label>
        </div>
      </div>
      <div class="grid">
        <div class="card"><h2>Lệnh đã nhận</h2><div class="events" id="events"><p class="muted">Chưa có.</p></div></div>
        <div class="card"><h2>📄 Thử bằng file <small>chạy trên server (MediaPipe Python)</small></h2>
          <p class="muted" style="font-size:13px;margin-top:0">Tải lên đoạn ghi âm dài (wav/mp3/m4a…) có nhiều lệnh, xem lệnh được tìm thấy ở giây nào.</p>
          <input type="file" id="file" accept="audio/*"><div id="fileRes"></div></div>
      </div>
    </div>`;
  const $ = (id) => el.querySelector('#' + id);
  const names = Object.fromEntries(labels.map((l) => [l.id, l.name]));
  $('thr').oninput = () => { $('thrV').textContent = (+$('thr').value).toFixed(2); if (det) det.threshold = +$('thr').value; };

  const show = (scores) => {
    const top = scores && Object.keys(scores).reduce((a, b) => (scores[a] > scores[b] ? a : b));
    el.querySelectorAll('.score').forEach((r) => {
      const v = scores ? scores[r.dataset.l] || 0 : r.dataset.l === '_background_' ? 1 : 0;
      r.querySelector('i').style.width = (v * 100).toFixed(0) + '%';
      r.querySelector('.v').textContent = (v * 100).toFixed(0) + '%';
      r.classList.toggle('top', scores ? r.dataset.l === top : r.dataset.l === '_background_');
    });
  };
  let first = true;
  $('start').onclick = async () => {
    if (det) { cleanup(); $('start').textContent = '▶️ Bắt đầu nghe'; show(null); return; }
    $('start').disabled = true; $('start').textContent = 'Đang nạp MediaPipe…';
    try {
      det = new CommandDetector({
        modelUrl: location.origin + api.modelUrl(active), labels, threshold: +$('thr').value,
        onScores: (s, info) => { show(s); $('perf').textContent = info.silent ? `im lặng (${info.level.toFixed(0)} dB)` : `${info.ms.toFixed(0)} ms / lần · ${info.level.toFixed(0)} dB`; },
        onCommand: (c) => {
          const h = $('heard'); h.textContent = '“' + c.name + '”'; h.classList.remove('flash'); void h.offsetWidth; h.classList.add('flash');
          if (first) { $('events').innerHTML = ''; first = false; }
          $('events').insertAdjacentHTML('afterbegin', `<div><b>${esc(c.name)}</b><span class="muted">${(c.score * 100).toFixed(0)}% · ${new Date().toLocaleTimeString('vi-VN')}</span></div>`);
        },
      });
      await det.start();
      $('start').textContent = '⏹️ Dừng';
    } catch (err) { console.error(err); toast('Lỗi: ' + err.message, 'bad'); det = null; $('start').textContent = '▶️ Bắt đầu nghe'; }
    $('start').disabled = false;
  };

  $('file').onchange = async (e) => {
    const f = e.target.files[0]; if (!f) return;
    $('fileRes').innerHTML = '<p class="muted">Đang nhận dạng…</p>';
    try {
      const r = await api.predict(f, { threshold: +$('thr').value });
      $('fileRes').innerHTML = `<p>${r.seconds}s · ${r.windows.length} cửa sổ · tìm thấy <b>${r.detections.length}</b> lệnh</p>
        <div class="timeline">${r.detections.map((d) => `<div class="ev" style="left:${(d.start / r.seconds) * 100}%;width:${((d.end - d.start) / r.seconds) * 100}%" title="${(d.top.score * 100).toFixed(0)}%">${esc(d.top.name)}</div>`).join('')}</div>
        <div class="events" style="margin-top:8px">${r.detections.map((d) => `<div><b>${esc(d.top.name)}</b><span class="muted">${d.start.toFixed(2)}–${d.end.toFixed(2)} s · ${(d.top.score * 100).toFixed(0)}%</span></div>`).join('') || '<p class="muted">Không thấy lệnh nào.</p>'}</div>`;
    } catch (err) { $('fileRes').innerHTML = `<p class="muted">${esc(err.message)}</p>`; }
  };
}
