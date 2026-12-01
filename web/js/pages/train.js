import { api, followJob } from '../api.js';
import { lineChart } from '../charts.js';
import { esc, pct, toast } from '../util.js';

const STAGES = [['data', 'Dữ liệu'], ['features', 'Đặc trưng YAMNet'], ['train', 'Huấn luyện'], ['evaluate', 'Đánh giá'], ['export', 'Xuất TFLite'], ['save', 'Lưu']];
let stop = null;
export function cleanup() { stop?.(); stop = null; }

export async function render(el) {
  el.innerHTML = `
    <h1>Huấn luyện</h1>
    <p class="sub">Mô hình = YAMNet (đóng băng) + CNN nhỏ học trên phổ log-mel. Dữ liệu được tăng cường (nhanh/chậm, lệch thời gian, to/nhỏ, trộn tiếng nền) và chia tập kiểm định theo <b>phiên thu</b> để đánh giá trung thực.</p>
    <div class="grid" style="grid-template-columns: minmax(260px, 320px) 1fr; align-items:start">
      <form class="card grid" id="form" style="gap:12px">
        <h2 style="margin:0">Tham số</h2>
        <label class="field">Kiểu mô hình<select name="model_type"><option value="cnn">CNN trên log-mel (chính xác)</option><option value="embedding">Embedding YAMNet (nhanh)</option></select></label>
        <label class="field">Số epoch<input name="epochs" type="number" value="80" min="5" max="500"></label>
        <label class="field">Bản tăng cường / mẫu<input name="augment_per_sample" type="number" value="4" min="0" max="20"></label>
        <label class="field">Tỉ lệ kiểm định<input name="val_fraction" type="number" value="0.2" step="any" min="0.05" max="0.5"></label>
        <label class="field">Learning rate<input name="learning_rate" type="number" value="0.002" step="any" min="0.0001" max="0.1"></label>
        <label class="row"><input type="checkbox" name="use_synth" checked> Dùng dữ liệu tổng hợp</label>
        <label class="row"><input type="checkbox" name="quantize"> Lượng tử hoá (file nhỏ hơn)</label>
        <div class="row"><button class="primary" id="go">🧠 Bắt đầu</button><button type="button" id="cancel" class="danger hidden">Huỷ</button></div>
      </form>
      <div class="grid">
        <div class="card">
          <div class="stages" id="stages">${STAGES.map(([k, n]) => `<span class="stage" data-s="${k}">${n}</span>`).join('')}</div>
          <div class="row" style="margin:12px 0 6px"><b id="msg">Chưa chạy</b><span class="spacer"></span><span class="muted" id="elapsed"></span></div>
          <div class="bar"><i id="prog"></i></div>
        </div>
        <div class="grid g2">
          <div class="card"><h2>Loss</h2><div id="cLoss"></div></div>
          <div class="card"><h2>Độ chính xác</h2><div id="cAcc"></div></div>
        </div>
        <div class="card hidden" id="result"></div>
        <div class="card"><h2>Nhật ký</h2><div class="log" id="log"></div></div>
      </div>
    </div>`;
  const $ = (id) => el.querySelector('#' + id);
  let hist = [];
  const draw = () => {
    lineChart($('cLoss'), [{ name: 'train', color: '#5aa9ff', values: hist.map((h) => h.loss) }, { name: 'kiểm định', color: '#ffc44d', values: hist.map((h) => h.val_loss), dash: true }], { xLabel: 'epoch' });
    lineChart($('cAcc'), [{ name: 'train', color: '#5aa9ff', values: hist.map((h) => h.accuracy) }, { name: 'kiểm định', color: '#4cd471', values: hist.map((h) => h.val_accuracy), dash: true }], { yMax: 1, xLabel: 'epoch' });
  };
  draw();
  const log = (s) => { $('log').textContent += s + '\n'; $('log').scrollTop = 1e9; };
  const setStage = (s) => {
    let passed = true;
    el.querySelectorAll('.stage').forEach((n) => { const on = n.dataset.s === s; if (on) passed = false; n.className = 'stage' + (on ? ' on' : passed ? ' done' : ''); });
  };
  const running = (on) => { $('go').disabled = on; $('cancel').classList.toggle('hidden', !on); };

  function showResult(res) {
    const m = res.metrics || {};
    $('result').classList.remove('hidden');
    $('result').innerHTML = `<h2>✓ Mô hình ${esc(res.version)} <small>${res.train_seconds}s · đã kích hoạt</small></h2>
      <div class="grid g3">
        <div class="kpi ${m.accuracy >= 0.9 ? 'good' : 'warn'}"><b>${pct(m.accuracy)}</b><span>độ chính xác (tập kiểm định)</span></div>
        <div class="kpi ${m.command_recall >= 0.9 ? 'good' : 'warn'}"><b>${pct(m.command_recall)}</b><span>lệnh được nhận (điểm ≥ ${m.threshold})</span></div>
        <div class="kpi ${m.false_accept_rate <= 0.05 ? 'good' : 'bad'}"><b>${pct(m.false_accept_rate)}</b><span>nhận nhầm từ khác / tiếng nền thành lệnh</span></div>
        <div class="kpi ${m.mediapipe_accuracy >= 0.9 ? 'good' : 'warn'}"><b>${pct(m.mediapipe_accuracy)}</b><span>kiểm tra lại bằng MediaPipe</span></div>
      </div>
      <div class="row" style="margin-top:14px"><a class="btn" href="#/models">📦 Xem chi tiết</a><a class="btn" href="#/test">🧪 Thử bằng micro</a></div>`;
  }

  function attach(since = 0) {
    running(true);
    const t0 = Date.now();
    stop = followJob((ev) => {
      if (ev.message && ev.type !== 'epoch') $('msg').textContent = ev.message;
      if (ev.progress != null) $('prog').style.width = (ev.progress * 100).toFixed(1) + '%';
      $('elapsed').textContent = ev.t != null ? ev.t.toFixed(0) + ' s' : '';
      if (ev.type === 'stage') { setStage(ev.stage); log(`[${ev.t}s] ${ev.message}`); }
      if (ev.type === 'log') log(`[${ev.t}s] ${ev.message}`);
      if (ev.type === 'epoch') {
        hist.push(ev); $('msg').textContent = `${ev.message} · acc ${pct(ev.accuracy)} · val ${pct(ev.val_accuracy)}`;
        if (ev.epoch % 5 === 0 || hist.length < 3) draw();
      }
      if (ev.type === 'end') {
        draw(); running(false); stop = null;
        if (ev.state === 'done' && ev.result) { setStage('__'); showResult(ev.result); toast('✓ Huấn luyện xong', 'ok'); }
        else { $('msg').textContent = ev.state === 'cancelled' ? 'Đã huỷ' : 'Lỗi: ' + (ev.error || ''); log('✗ ' + (ev.error || ev.state)); }
      }
    }, since);
  }

  $('form').onsubmit = async (e) => {
    e.preventDefault();
    const f = new FormData($('form'));
    const body = { model_type: f.get('model_type'), epochs: +f.get('epochs'), augment_per_sample: +f.get('augment_per_sample'), val_fraction: +f.get('val_fraction'),
      learning_rate: +f.get('learning_rate'), use_synth: f.has('use_synth'), quantize: f.has('quantize') };
    try {
      await api.train(body);
      hist = []; $('log').textContent = ''; $('result').classList.add('hidden'); draw();
      attach(0);
    } catch (err) { toast(err.message, 'bad'); }
  };
  $('cancel').onclick = () => api.cancelJob();

  // đang có job huấn luyện chạy (vd mở lại trang): theo dõi tiếp từ đầu
  const j = await api.job();
  if (j.state === 'running' && j.kind === 'train') attach(0);
}
