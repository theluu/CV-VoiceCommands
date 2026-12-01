// Gọi API FastAPI; lỗi trả về {detail} được ném ra thành Error với thông báo tiếng Việt.
async function req(method, url, body, isForm) {
  const opt = { method, headers: {} };
  if (body !== undefined) {
    if (isForm) opt.body = body;
    else { opt.body = JSON.stringify(body); opt.headers['Content-Type'] = 'application/json'; }
  }
  const r = await fetch('/api' + url, opt);
  const text = await r.text();
  const data = text ? (() => { try { return JSON.parse(text); } catch { return text; } })() : null;
  if (!r.ok) {
    const d = data && data.detail;
    throw new Error(typeof d === 'string' ? d : Array.isArray(d) ? d.map((x) => x.msg).join('; ') : `Lỗi ${r.status}`);
  }
  return data;
}

export const api = {
  info: () => req('GET', '/info'),
  labels: () => req('GET', '/labels'),
  addLabel: (name) => req('POST', '/labels', { name }),
  deleteLabel: (id) => req('DELETE', `/labels/${id}`),
  samples: (label) => req('GET', '/samples' + (label ? `?label=${encodeURIComponent(label)}` : '')),
  stats: () => req('GET', '/dataset/stats'),
  upload: (label, blob, { session = 'default', source = 'record', filename = 'clip.wav' } = {}) => {
    const f = new FormData();
    f.append('label', label); f.append('session', session); f.append('source', source); f.append('file', blob, filename);
    return req('POST', '/samples', f, true);
  },
  deleteSample: (id) => req('DELETE', `/samples/${id}`),
  audioUrl: (id) => `/api/samples/${id}/audio`,
  synth: (body) => req('POST', '/synth', body),
  train: (body) => req('POST', '/train', body),
  job: () => req('GET', '/jobs/current'),
  cancelJob: () => req('POST', '/jobs/cancel'),
  models: () => req('GET', '/models'),
  model: (v) => req('GET', `/models/${v}`),
  activate: (v) => req('POST', `/models/${v}/activate`),
  deleteModel: (v) => req('DELETE', `/models/${v}`),
  modelUrl: (v) => `/api/models/${v}/model.tflite`,
  predict: (blob, { threshold = 0.6 } = {}) => {
    const f = new FormData(); f.append('file', blob, 'test.wav'); f.append('threshold', threshold);
    return req('POST', '/predict', f, true);
  },
};

/** Theo dõi job qua Server-Sent Events. onEvent(ev) cho từng sự kiện; trả về hàm huỷ theo dõi. */
export function followJob(onEvent, since = 0) {
  const es = new EventSource(`/api/jobs/events?since=${since}`);
  es.onmessage = (m) => { const ev = JSON.parse(m.data); onEvent(ev); if (ev.type === 'end') es.close(); };
  es.addEventListener('idle', () => es.close());
  es.onerror = () => es.close();
  return () => es.close();
}
