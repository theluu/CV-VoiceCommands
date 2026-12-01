// Tiện ích dùng chung cho các trang.
export function toast(msg, kind = '') {
  const t = document.getElementById('toast');
  t.textContent = msg; t.className = 'toast ' + kind;
  clearTimeout(toast.timer); toast.timer = setTimeout(() => t.classList.add('hidden'), 3500);
}
export const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
export const pct = (v) => (v == null ? '–' : (v * 100).toFixed(1) + '%');

export function biasWarning(model) {
  const rc = model?.dataset?.real_counts;
  if (!rc || !Object.values(rc).some((n) => n > 0)) return '';
  const lacking = model.labels.filter((l) => (rc[l.id] || 0) < 5).map((l) => l.name);
  return lacking.length ? `<div class="card" style="border-color:#ffc44d66;margin-bottom:16px">⚠️ Mô hình này mới có giọng thật của bạn cho một số nhãn — còn thiếu: <b>${lacking.map(esc).join(', ')}</b>. Có thể bị nhận nhầm sang lệnh đã có giọng thật. <a href="#/data">Thu thêm ≥ 20 mẫu mỗi nhãn</a> rồi huấn luyện lại.</div>` : '';
}
