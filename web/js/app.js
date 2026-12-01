// Điều hướng giữa các trang (hash router) + thông báo + huy hiệu việc đang chạy.
import { api } from './api.js';
import { esc } from './util.js';
import * as home from './pages/home.js';
import * as data from './pages/data.js';
import * as train from './pages/train.js';
import * as models from './pages/models.js';
import * as test from './pages/test.js';
import * as demo from './pages/demo.js';

const PAGES = { '': home, data, train, models, test, demo };
const main = document.getElementById('main');
let current = null;


async function route() {
  const name = location.hash.replace(/^#\/?/, '').split('?')[0];
  const page = PAGES[name] || home;
  try { current?.cleanup?.(); } catch (e) { console.warn(e); }
  document.querySelectorAll('nav a').forEach((a) => a.classList.toggle('active', a.dataset.page === (name || 'home')));
  main.innerHTML = '<p class="muted">Đang tải…</p>';
  current = page;
  try { await page.render(main); } catch (e) { console.error(e); main.innerHTML = `<div class="card"><h2>Lỗi</h2><p>${esc(e.message)}</p></div>`; }
}

// huy hiệu "đang chạy" ở thanh bên (kiểm tra mỗi 2 giây)
async function pollJob() {
  try {
    const j = await api.job();
    const b = document.getElementById('jobBadge');
    if (j.state === 'running') {
      b.classList.remove('hidden');
      b.innerHTML = `<b>${j.kind === 'train' ? '🧠 Đang huấn luyện' : '🗣️ Đang tạo dữ liệu'}</b><div class="muted">${esc(j.message)}</div><div class="bar"><i style="width:${(j.progress * 100).toFixed(0)}%"></i></div>`;
    } else b.classList.add('hidden');
  } catch { /* server tạm không phản hồi */ }
}
setInterval(pollJob, 2000); pollJob();

window.addEventListener('hashchange', route);
route();
