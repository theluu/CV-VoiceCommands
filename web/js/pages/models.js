import { api } from '../api.js';
import { confusionTable, lineChart } from '../charts.js';
import { esc, pct, toast } from '../util.js';

const mb = (b) => (b / 1e6).toFixed(2) + ' MB';

export async function render(el) {
  const { active, models } = await api.models();
  el.innerHTML = `<h1>Mô hình</h1>
    <p class="sub">Mỗi lần huấn luyện tạo một phiên bản. File <code>.tflite</code> tải về dùng trực tiếp với <b>MediaPipe Audio Classifier</b> (web, Python, Android, iOS) — nhãn và tần số lấy mẫu đã nằm sẵn trong metadata.</p>
    <div class="card" style="overflow:auto">${models.length ? `<table><thead><tr><th>Phiên bản</th><th>Kiểu</th><th>Độ chính xác</th><th>Nhận lệnh</th><th>Nhận nhầm</th><th>MediaPipe</th><th title="Độ chính xác chỉ trên mẫu thu âm/tải lên trong tập kiểm định">Giọng thật</th><th>Mẫu train / kđ</th><th>Kích thước</th><th></th></tr></thead><tbody>
      ${models.map((m) => `<tr class="${m.version === active ? 'active' : ''}"><td><b>${esc(m.version)}</b> ${m.version === active ? '<span class="tag ok">đang dùng</span>' : ''}</td>
        <td>${esc(m.params?.model_type || '')}</td><td>${pct(m.metrics?.accuracy)}</td><td>${pct(m.metrics?.command_recall)}</td><td>${pct(m.metrics?.false_accept_rate)}</td><td>${pct(m.metrics?.mediapipe_accuracy)}</td><td>${m.metrics?.real_accuracy == null ? '–' : pct(m.metrics.real_accuracy) + ` <small class="muted">(${m.metrics.real_val_samples})</small>`}</td>
        <td>${m.dataset?.train ?? ''} / ${m.dataset?.val ?? ''}</td><td>${mb(m.size_bytes)}</td>
        <td class="row" style="flex-wrap:nowrap"><button class="small" data-view="${m.version}">Chi tiết</button>${m.version !== active ? `<button class="small" data-act="${m.version}">Dùng</button>` : ''}
          <a class="btn small" href="${api.modelUrl(m.version)}" download>⬇️ .tflite</a>${m.version !== active ? `<button class="small danger" data-del="${m.version}">✕</button>` : ''}</td></tr>`).join('')}
      </tbody></table>` : '<p class="muted">Chưa có mô hình. <a href="#/train">Huấn luyện ngay →</a></p>'}</div>
    <div id="detail" style="margin-top:16px"></div>`;

  async function detail(v) {
    const m = await api.model(v);
    const per = Object.entries(m.metrics?.per_class || {});
    const names = Object.fromEntries(m.labels.map((l) => [l.id, l.name]));
    el.querySelector('#detail').innerHTML = `<div class="grid g2">
      <div class="card"><h2>${esc(v)} <small>${new Date(m.created * 1000).toLocaleString('vi-VN')} · ${m.train_seconds}s</small></h2>
        <table><thead><tr><th>Nhãn</th><th>Precision</th><th>Recall</th><th>F1</th><th>Số mẫu</th></tr></thead><tbody>
        ${per.map(([k, p]) => `<tr><td>${esc(names[k] || k)}</td><td>${pct(p.precision)}</td><td>${pct(p.recall)}</td><td>${pct(p.f1)}</td><td>${p.support}</td></tr>`).join('')}</tbody></table>
        <p class="muted" style="font-size:13px">Chia kiểm định: ${esc(m.dataset?.split)} · tham số: ${esc(JSON.stringify(m.params))}</p></div>
      <div class="card"><h2>Ma trận nhầm lẫn <small>tập kiểm định</small></h2><div style="overflow:auto">${m.confusion ? confusionTable(m.labels, m.confusion) : '–'}</div>
        <h2 style="margin-top:16px">Quá trình học</h2><div id="hist"></div></div></div>`;
    const h = m.history || [];
    lineChart(el.querySelector('#hist'), [{ name: 'acc', color: '#5aa9ff', values: h.map((x) => x.accuracy) }, { name: 'val acc', color: '#4cd471', values: h.map((x) => x.val_accuracy), dash: true }], { yMax: 1, height: 150, xLabel: 'epoch' });
    el.querySelector('#detail').scrollIntoView({ behavior: 'smooth' });
  }

  el.onclick = async (e) => {
    const b = e.target.closest('button'); if (!b) return;
    try {
      if (b.dataset.view) return detail(b.dataset.view);
      if (b.dataset.act) { await api.activate(b.dataset.act); toast('Đã chuyển sang ' + b.dataset.act, 'ok'); }
      if (b.dataset.del) { if (!confirm('Xoá mô hình ' + b.dataset.del + '?')) return; await api.deleteModel(b.dataset.del); }
      render(el);
    } catch (err) { toast(err.message, 'bad'); }
  };
  if (active) detail(active);
}
