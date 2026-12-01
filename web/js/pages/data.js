import { api } from '../api.js';
import { Mic, UtteranceDetector, resampleTo, encodeWav, drawWave, dbfs, SR } from '../audio.js';
import { esc, toast } from '../util.js';

let mic = null;
const session = 'rec-' + new Date().toISOString().slice(0, 16).replace(/[-:T]/g, '');

export function cleanup() { mic?.stop(); mic = null; }

export async function render(el) {
  const info = await api.info();
  let labels = [], stats = null, sel = null;
  el.innerHTML = `
    <h1>Lệnh &amp; dữ liệu</h1>
    <p class="sub">Chọn một nhãn rồi bấm micro và đọc lệnh nhiều lần, nghỉ ~1 giây giữa các lần — mỗi lần nói được tự cắt thành một mẫu. Nên thu ở vài nơi / vài thời điểm khác nhau (mỗi lần mở trang là một “phiên thu”).</p>
    <div class="grid" style="grid-template-columns: minmax(260px, 340px) 1fr; align-items:start">
      <div class="card">
        <h2>Nhãn</h2>
        <div class="labels" id="labels"></div>
        <form id="addForm" class="row" style="margin-top:12px"><input id="newName" placeholder="Lệnh mới, vd: bật đèn" style="flex:1" maxlength="40"><button>Thêm</button></form>
        <hr style="border-color:#ffffff12;margin:16px 0">
        <h2>Dữ liệu tổng hợp</h2>
        <p class="muted" style="font-size:13px;margin-top:0">${info.tts_available ? `Sinh nhanh mẫu bằng giọng đọc “${esc(info.tts_voice)}” của macOS với nhiều tốc độ đọc. Giúp có mô hình chạy được ngay; giọng thật của bạn vẫn quan trọng nhất.` : 'Cần macOS (lệnh say) để sinh giọng đọc tổng hợp.'}</p>
        <div class="row"><label class="field">Mẫu / nhãn<input id="perLabel" type="number" value="30" min="5" max="200" style="width:90px"></label><button id="synthBtn" ${info.tts_available ? '' : 'disabled'}>🗣️ Tạo dữ liệu</button></div>
        <div class="bar hidden" id="synthBar" style="margin-top:10px"><i></i></div>
      </div>
      <div class="grid">
        <div class="card hidden" id="warn" style="border-color:#ffc44d66"></div>
        <div class="card"><div class="recorder">
          <div class="prompt" id="prompt">Chọn một nhãn</div>
          <button class="mic-btn" id="micBtn" title="Bắt đầu / dừng thu">🎙️</button>
          <div class="bar meter"><i id="lvl"></i><span class="th" id="thr"></span></div>
          <canvas class="wave" id="wave"></canvas>
          <div class="row"><span class="muted" id="recInfo">Phiên thu: ${session}</span>
            <label class="btn small">⬆️ Tải file lên<input type="file" id="fileIn" accept="audio/*" multiple hidden></label></div>
        </div></div>
        <div class="card"><div class="row"><h2 id="sTitle" style="margin:0">Mẫu</h2><span class="spacer"></span><span class="muted" id="sCount"></span></div><div class="samples" id="samples" style="margin-top:12px"></div></div>
      </div>
    </div>`;
  const $ = (id) => el.querySelector('#' + id);

  async function refresh() {
    [labels, stats] = await Promise.all([api.labels(), api.stats()]);
    if (!sel || !labels.find((l) => l.id === sel)) sel = labels.find((l) => l.kind === 'command')?.id || labels[0]?.id;
    $('labels').innerHTML = labels.map((l) => {
      const d = stats.labels[l.id] || { total: 0, record: 0, synth: 0, upload: 0 };
      const goal = l.kind === 'command' ? 30 : 20;
      return `<div class="label-item ${l.id === sel ? 'sel' : ''}" data-id="${l.id}">
        <span class="name">${esc(l.name)} ${l.kind !== 'command' ? `<span class="tag">${l.kind === 'unknown' ? 'hệ thống' : 'hệ thống'}</span>` : ''}</span>
        <span class="count">${d.total} <small>(${d.record + (d.upload || 0)} thật · ${d.synth} tổng hợp)</small>
          ${l.kind === 'command' ? `<button class="small danger" data-del="${l.id}" title="Xoá lệnh">✕</button>` : ''}</span>
        <div class="bar"><i style="width:${Math.min(100, (d.total / goal) * 100)}%"></i></div></div>`;
    }).join('');
    const anyReal = labels.some((l) => (stats.labels[l.id]?.record || 0) + (stats.labels[l.id]?.upload || 0) > 0);
    const lacking = labels.filter((l) => (stats.labels[l.id]?.record || 0) + (stats.labels[l.id]?.upload || 0) < 5);
    $('warn').classList.toggle('hidden', !anyReal || !lacking.length);
    $('warn').innerHTML = `⚠️ <b>Nên thu giọng thật cho mọi nhãn</b> (≥ 5 mẫu mỗi nhãn). Còn thiếu: ${lacking.map((l) => esc(l.name)).join(', ')}.<br><span class="muted">Nếu chỉ một lệnh có giọng thật, mô hình dễ học nhầm “giọng người thật = lệnh đó”.</span>`;
    await showSamples();
    updatePrompt();
  }

  const selLabel = () => labels.find((l) => l.id === sel);
  function updatePrompt() {
    const l = selLabel(); if (!l) return;
    $('prompt').innerHTML = l.kind === 'command' ? `Hãy nói: <b>“${esc(l.name)}”</b>`
      : l.kind === 'unknown' ? `Nói câu <b>bất kỳ</b> không phải lệnh<br><small class="muted" style="font-size:14px">vd: ${l.phrases.slice(0, 4).map(esc).join(', ')}…</small>`
      : 'Ghi <b>tiếng nền</b>: im lặng, gõ phím, quạt, nhạc nhỏ… (tự cắt mỗi giây)';
  }

  async function showSamples() {
    const items = (await api.samples(sel)).sort((a, b) => b.created - a.created);
    $('sTitle').textContent = 'Mẫu · ' + (selLabel()?.name || '');
    $('sCount').textContent = items.length + ' mẫu';
    $('samples').innerHTML = items.slice(0, 120).map((s) => `<div class="sample"><audio controls preload="none" src="${api.audioUrl(s.id)}"></audio>
      <div class="row"><span class="tag ${s.source === 'synth' ? '' : 'blue'}">${s.source === 'synth' ? 'tổng hợp' : s.source === 'record' ? 'thu âm' : 'tải lên'}</span><span class="muted">${s.peak_dbfs.toFixed(0)} dB</span><span class="spacer"></span><button class="small danger" data-sdel="${s.id}">✕</button></div></div>`).join('') || '<p class="muted">Chưa có mẫu nào.</p>';
  }

  async function save(x, rate, source = 'record') {
    const y = await resampleTo(x, rate, SR);
    drawWave($('wave'), y);
    try {
      await api.upload(sel, encodeWav(y), { session, source });
      toast('✓ Đã lưu mẫu', 'ok');
      refresh();
    } catch (e) { toast(e.message, 'bad'); }
  }

  el.addEventListener('click', async (e) => {
    const t = e.target.closest('[data-del],[data-sdel],.label-item');
    if (!t) return;
    if (t.dataset.del) {
      e.stopPropagation();
      if (!confirm('Xoá lệnh này và toàn bộ mẫu của nó?')) return;
      try { await api.deleteLabel(t.dataset.del); toast('Đã xoá'); } catch (err) { toast(err.message, 'bad'); }
      return refresh();
    }
    if (t.dataset.sdel) { await api.deleteSample(t.dataset.sdel); return refresh(); }
    if (t.dataset.id && !mic) { sel = t.dataset.id; refresh(); }
  });
  $('addForm').onsubmit = async (e) => {
    e.preventDefault();
    const name = $('newName').value.trim(); if (!name) return;
    try { const l = await api.addLabel(name); sel = l.id; $('newName').value = ''; toast('Đã thêm lệnh “' + name + '”', 'ok'); refresh(); } catch (err) { toast(err.message, 'bad'); }
  };
  $('fileIn').onchange = async (e) => {
    for (const f of e.target.files) {
      try { await api.upload(sel, f, { session: 'upload-' + session, source: 'upload', filename: f.name }); } catch (err) { toast(`${f.name}: ${err.message}`, 'bad'); }
    }
    e.target.value = ''; refresh();
  };

  $('micBtn').onclick = async () => {
    if (mic) { cleanup(); $('micBtn').classList.remove('on'); return; }
    const kind = selLabel()?.kind;
    let bg = [], bgLen = 0;
    const vad = new UtteranceDetector((x, r) => save(x, r));
    mic = new Mic((x, r) => {
      const st = vad.push(x, r);
      $('lvl').style.width = Math.max(0, Math.min(100, (st.db + 70) / 70 * 100)) + '%';
      $('thr').style.left = Math.max(0, Math.min(100, (st.threshold + 70) / 70 * 100)) + '%';
      if (kind === 'background') {                // tiếng nền: lưu từng đoạn 1 giây
        bg.push(x); bgLen += x.length;
        if (bgLen >= r) {
          const out = new Float32Array(bgLen); let o = 0; for (const b of bg) { out.set(b, o); o += b.length; }
          bg = []; bgLen = 0; save(out, r);
        }
      }
    });
    try { await mic.start(); $('micBtn').classList.add('on'); } catch (err) { mic = null; toast('Không mở được micro: ' + err.message, 'bad'); }
  };

  $('synthBtn').onclick = async () => {
    try {
      await api.synth({ per_label: +$('perLabel').value, replace: true });
      $('synthBtn').disabled = true; $('synthBar').classList.remove('hidden');
      const timer = setInterval(async () => {
        const j = await api.job();
        $('synthBar').firstElementChild.style.width = (j.progress * 100).toFixed(0) + '%';
        if (j.state !== 'running') {
          clearInterval(timer); $('synthBtn').disabled = false; $('synthBar').classList.add('hidden');
          toast(j.state === 'done' ? `✓ Đã tạo ${j.result?.created ?? ''} mẫu` : 'Tạo dữ liệu: ' + (j.error || j.state), j.state === 'done' ? 'ok' : 'bad');
          refresh();
        }
      }, 700);
    } catch (err) { toast(err.message, 'bad'); }
  };
  await refresh();
}
