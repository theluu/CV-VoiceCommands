import { api } from '../api.js';
import { esc, pct } from '../util.js';

export async function render(el) {
  const [info, labels, stats, models] = await Promise.all([api.info(), api.labels(), api.stats(), api.models()]);
  const cmds = labels.filter((l) => l.kind === 'command');
  const active = models.models.find((m) => m.version === models.active);
  const ready = cmds.filter((l) => stats.labels[l.id]?.total >= 3).length;
  const recorded = Object.values(stats.labels).reduce((n, d) => n + (d.record || 0) + (d.upload || 0), 0);
  const acc = active?.metrics?.accuracy;
  const steps = [
    [cmds.length > 0, `Khai báo lệnh (hiện có ${cmds.length}: ${cmds.map((c) => esc(c.name)).join(', ')})`, '#/data'],
    [stats.total > 0, info.tts_available ? 'Tạo dữ liệu nhanh bằng giọng đọc tổng hợp (giọng Linh của macOS)' : 'Thu âm mẫu cho từng lệnh', '#/data'],
    [recorded >= 10, 'Thu âm giọng của bạn (mỗi lệnh 10–20 lần) để nhận tốt giọng thật', '#/data'],
    [!!active, 'Huấn luyện mô hình (1–3 phút)', '#/train'],
    [false, 'Thử nghiệm bằng micro ngay trên trình duyệt (MediaPipe)', '#/test'],
  ];
  el.innerHTML = `
    <h1>Nhận lệnh giọng nói tiếng Việt</h1>
    <p class="sub">Tự huấn luyện bộ nhận lệnh cho giọng của bạn: thu âm → huấn luyện (YAMNet + CNN) → xuất mô hình <b>TFLite cho MediaPipe Audio Classifier</b> → chạy ngay trong trình duyệt, không gửi âm thanh lên mạng.</p>
    <div class="grid g3">
      <div class="card kpi"><b>${stats.total}</b><span>mẫu âm thanh (${recorded} thu âm / tải lên)</span></div>
      <div class="card kpi ${ready === cmds.length && cmds.length ? 'good' : 'warn'}"><b>${ready}/${cmds.length}</b><span>lệnh đủ dữ liệu (≥ 3 mẫu)</span></div>
      <div class="card kpi ${acc == null ? '' : acc >= 0.9 ? 'good' : acc >= 0.75 ? 'warn' : 'bad'}"><b>${active ? pct(acc) : '–'}</b><span>${active ? 'độ chính xác mô hình ' + esc(active.version.slice(0, 4)) : 'chưa có mô hình'}</span></div>
    </div>
    <div class="grid g2" style="margin-top:16px">
      <div class="card"><h2>Các bước</h2><ol class="steps">${steps.map(([done, t, href]) => `<li class="${done ? 'done' : ''}"><a href="${href}" style="color:inherit;text-decoration:none">${t}</a></li>`).join('')}</ol></div>
      <div class="card"><h2>Cách hoạt động</h2>
        <p class="muted" style="line-height:1.6;margin:0">
        • Âm thanh được cắt thành cửa sổ <b>0,975 giây</b> (16 kHz) — đúng đầu vào của YAMNet.<br>
        • YAMNet (Google, học trên AudioSet) biến âm thanh thành phổ log-mel; một <b>CNN nhỏ</b> (~24 nghìn tham số) học phân biệt các lệnh của bạn với “từ khác” và “tiếng nền”.<br>
        • Mô hình được xuất thành một file <code>.tflite</code> có metadata, chạy được bằng MediaPipe trên web, Python, Android, iOS.<br>
        • Khi nghe liên tục, cửa sổ trượt mỗi 0,25 s; lệnh chỉ được phát khi điểm ≥ ngưỡng và có thời gian chờ để không lặp.</p>
      </div>
    </div>`;
}
