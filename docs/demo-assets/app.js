const API_BASE = (window.MUSIC_DEMO_API || '').replace(/\/$/, '');
const periods = ['Medieval','Renaissance','Baroque','Classical','Romantic','20th century'];
const moods = ['Joyful','Tense','Sad','Calm'];
let catalog = [];
const $ = (id) => document.getElementById(id);

async function loadCatalog() {
  try {
    const response = await fetch('catalog.json');
    if (!response.ok) throw new Error('catalog unavailable');
    catalog = await response.json();
    $('recommend-status').textContent = `${catalog.length.toLocaleString()} pieces ready to explore.`;
    $('collection-count').textContent = `${catalog.length.toLocaleString()} pieces in the collection`;
    recommend('');
    renderCatalog();
  } catch (_) {
    $('recommend-status').textContent = 'The collection is not available yet. Rebuild the Pages catalog with the project export script.';
  }
}

function parseQuery(text) {
  const t = text.toLowerCase();
  const moodWords = {Joyful:['happy','joyful','joy','upbeat','energetic','cheerful','lively'],Tense:['tense','agitated','angry','intense','dramatic','anxious','stormy'],Sad:['sad','melancholic','melancholy','sorrowful','gloomy'],Calm:['calm','peaceful','relaxing','relaxed','soothing','gentle']};
  const periodWords = {'20th century':['modern','20th century','20th-century','contemporary']};
  const q = {mood:null,period:null};
  for (const m of moods) if (moodWords[m].some(w => new RegExp(`\\b${w}\\b`).test(t))) { q.mood=m; break; }
  for (const p of periods) {
    const words = periodWords[p] || [p.toLowerCase()];
    if (words.some(w => t.includes(w))) { q.period=p; break; }
  }
  return q;
}

function recommend(text) {
  if (!catalog.length) return;
  const q = parseQuery(text);
  const exact = catalog.filter(x => (!q.mood || x.pred_mood === q.mood) && (!q.period || x.pred_period === q.period));
  let pool = exact;
  let note = '';
  if (pool.length < 5 && q.mood) { pool = catalog.filter(x => x.pred_mood === q.mood); note = 'Showing nearest mood matches because few pieces matched every filter.'; }
  if (pool.length < 5) { pool = catalog; note = 'Showing pieces from across the collection.'; }
  // Match the Python recommender: cosine similarity to the matching-pool centroid,
  // blended with classifier confidence when the query specifies a mood.
  const confCol = q.mood ? `p_${q.mood}` : null;
  const centroidSource = exact.length ? exact : pool;
  const dim = centroidSource[0]?.embedding?.length || 0;
  const centroid = Array.from({length:dim}, (_,j) => centroidSource.reduce((sum,p) => sum + Number(p.embedding?.[j]||0), 0) / centroidSource.length);
  const norm = Math.hypot(...centroid) || 1;
  for (let j=0;j<centroid.length;j++) centroid[j] /= norm;
  pool = pool.map(p => {
    const similarity = p.embedding?.reduce((sum,v,j) => sum + Number(v)*centroid[j],0) || 0;
    const confidence = confCol ? Number(p[confCol]||0) : 0;
    return {...p, _score: .7*similarity + .3*confidence};
  }).sort((a,b) => b._score-a._score);
  $('recommend-status').textContent = text.trim()
    ? `${note || `${exact.length.toLocaleString()} pieces match your description.`} Ranked by musical similarity and model confidence.`
    : `Explore all ${pool.length.toLocaleString()} pieces below, or enter a query to narrow the recommendations.`;
  $('results').innerHTML = pool.slice(0,6).map((p,i) => `<article class="piece-card"><div><div class="piece-top"><span class="piece-number">MATCH 0${i+1}</span><span class="feedback" aria-label="Recommendation feedback"><button data-vote="up" data-id="${escapeHtml(p.piece_id)}" title="Recommend more like this">↑</button><button data-vote="down" data-id="${escapeHtml(p.piece_id)}" title="Recommend fewer like this">↓</button></span></div><h3 class="piece-title">${escapeHtml(p.title || 'Untitled')}</h3><div class="piece-composer">${escapeHtml(p.composer || 'Composer unknown')}</div></div><div class="tags"><span class="tag">${escapeHtml(p.pred_mood || 'Unclassified')}</span><span class="tag">${escapeHtml(p.pred_period || 'Period unknown')}</span></div><div class="preview-slot">${p.preview ? `<button class="preview-play" data-id="${escapeHtml(p.piece_id)}">▶ Play 15 s sample</button>` : '<span class="preview-missing">Sample unavailable</span>'}</div></article>`).join('');
  installPreviewButtons($('results'));
  document.querySelectorAll('.feedback button').forEach(b => b.addEventListener('click', () => {
    const votes = JSON.parse(localStorage.getItem('music-demo-feedback') || '{}');
    votes[b.dataset.id] = b.dataset.vote; localStorage.setItem('music-demo-feedback', JSON.stringify(votes));
    b.parentElement.querySelectorAll('button').forEach(v => v.classList.toggle('selected', v === b));
  }));
}
function escapeHtml(value) { return String(value).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])); }

function installPreviewButtons(container) {
  container.querySelectorAll('.preview-play').forEach(button => {
    if (button.dataset.bound) return;
    button.dataset.bound = '1';
    button.addEventListener('click', () => {
    const piece = catalog.find(x => x.piece_id === button.dataset.id);
    if (!piece?.preview) return;
    const player = document.createElement('midi-player');
    player.setAttribute('sound-font', '');
    player.src = `data:audio/midi;base64,${piece.preview}`;
    button.replaceWith(player);
    player.addEventListener('load', () => player.start(), {once:true});
    });
  });
}

let filteredCatalog = [];
let currentPage = 1;
function renderCatalog(reset=true) {
  if (!catalog.length) return;
  if (reset) {
    const term = $('catalog-filter').value.trim().toLowerCase();
    filteredCatalog = catalog.filter(p => !term || [p.title,p.composer,p.pred_mood,p.pred_period].some(v => String(v||'').toLowerCase().includes(term)))
      .slice().sort((a,b) => String(a.title||'').localeCompare(String(b.title||'')) || String(a.composer||'').localeCompare(String(b.composer||'')));
    currentPage = 1;
  }
  const pageSize = Number($('catalog-page-size').value) || 10;
  const total = filteredCatalog.length;
  const pageCount = Math.max(1, Math.ceil(total / pageSize));
  currentPage = Math.min(Math.max(currentPage, 1), pageCount);
  const start = (currentPage - 1) * pageSize;
  const pageItems = filteredCatalog.slice(start, start + pageSize);
  $('catalog-list').innerHTML = pageItems.map(p => `<article class="catalog-row"><div><strong>${escapeHtml(p.title || 'Untitled')}</strong><span>${escapeHtml(p.composer || 'Composer unknown')}</span></div><div class="tags"><span class="tag">${escapeHtml(p.pred_mood || 'Unclassified')}</span><span class="tag">${escapeHtml(p.pred_period || 'Period unknown')}</span></div><div class="preview-slot">${p.preview ? `<button class="preview-play" data-id="${escapeHtml(p.piece_id)}">▶ Play 15 s sample</button>` : '<span class="preview-missing">Sample unavailable</span>'}</div></article>`).join('');
  const shownFrom = total ? start + 1 : 0;
  const shownTo = Math.min(start + pageItems.length, total);
  $('catalog-status').textContent = `Showing ${shownFrom.toLocaleString()}–${shownTo.toLocaleString()} of ${total.toLocaleString()} pieces`;
  renderPagination(pageCount);
  installPreviewButtons($('catalog-list'));
}

function renderPagination(pageCount) {
  const pages = new Set([1, pageCount]);
  for (let n = Math.max(1, currentPage - 2); n <= Math.min(pageCount, currentPage + 2); n++) pages.add(n);
  const ordered = [...pages].sort((a,b) => a-b);
  const controls = [`<button class="page-button" data-page="${currentPage-1}" ${currentPage===1?'disabled':''} aria-label="Previous page">‹</button>`];
  let previous = 0;
  ordered.forEach(n => {
    if (n - previous > 1) controls.push('<span class="page-ellipsis" aria-hidden="true">…</span>');
    controls.push(`<button class="page-button${n===currentPage?' active':''}" data-page="${n}" ${n===currentPage?'aria-current="page"':''}>${n}</button>`);
    previous = n;
  });
  controls.push(`<button class="page-button" data-page="${currentPage+1}" ${currentPage===pageCount?'disabled':''} aria-label="Next page">›</button>`);
  $('catalog-pagination').innerHTML = controls.join('');
  $('catalog-pagination').querySelectorAll('[data-page]').forEach(button => button.addEventListener('click', () => {
    if (button.disabled) return;
    currentPage = Number(button.dataset.page);
    renderCatalog(false);
    $('catalog-browser').scrollIntoView({behavior:'smooth',block:'start'});
  }));
}

$('query-form').addEventListener('submit', e => { e.preventDefault(); recommend($('query').value); });
document.querySelectorAll('[data-query]').forEach(b => b.addEventListener('click', () => { $('query').value=b.dataset.query; recommend(b.dataset.query); }));
$('browse-toggle').addEventListener('click', () => {
  const panel = $('catalog-browser'); panel.hidden = !panel.hidden;
  $('browse-toggle').textContent = panel.hidden ? 'Browse all pieces' : 'Hide collection index';
  if (!panel.hidden) { renderCatalog(); panel.scrollIntoView({behavior:'smooth',block:'start'}); }
});
$('catalog-filter').addEventListener('input', () => renderCatalog());
$('catalog-page-size').addEventListener('change', () => renderCatalog());
$('piece-file').addEventListener('change', () => { $('file-label').textContent = $('piece-file').files[0]?.name || 'Choose a score file'; });
$('api-hint').textContent = API_BASE ? 'Your score will be sent to the project classification service for analysis.' : 'Upload classification is not connected in this preview. It needs the project’s Python model service deployed online. Recommendations, the collection index, and audio samples work without that service.';
$('upload-form').addEventListener('submit', async e => {
  e.preventDefault(); const file = $('piece-file').files[0]; if (!file) return;
  if (!API_BASE) { $('upload-status').textContent = 'The classification service is not connected yet. The recommendation demo is ready above.'; return; }
  const form = new FormData(); form.append('file',file); form.append('is_folk',$('folk').checked ? 'true' : 'false');
  $('upload-status').textContent = 'Analyzing the score…'; $('classification').innerHTML='';
  try {
    const res = await fetch(`${API_BASE}/classify`,{method:'POST',body:form});
    const body = await res.json(); if (!res.ok) throw new Error(body.detail || 'Classification failed');
    $('upload-status').textContent = 'Analysis complete. Predictions are model estimates.';
    $('classification').innerHTML = `<div class="prediction"><div><small>Predicted mood</small><strong>${escapeHtml(body.pred_mood || 'Unavailable')}</strong></div><div><small>Predicted period</small><strong>${escapeHtml(body.pred_period || 'Unavailable')}</strong></div>${$('folk').checked ? '<div><small>Collection tag</small><strong>Folk</strong></div>' : ''}</div>`;
  } catch (err) { $('upload-status').textContent = `Could not analyze this file: ${err.message}`; }
});
loadCatalog();
