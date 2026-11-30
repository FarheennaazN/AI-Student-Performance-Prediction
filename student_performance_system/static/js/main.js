const PALETTE = {Excellent: '#2eb872', Good: '#4a90e2', Average: '#f5b83d', Poor: '#e04f5f'};
const CATS = ['Excellent', 'Good', 'Average', 'Poor'];
const $ = id => document.getElementById(id);

// Mobile sidebar toggle
document.addEventListener('DOMContentLoaded', () => {
  const btn = $('menuBtn'), sb = $('sidebar');
  if (btn && sb) {
    btn.addEventListener('click', e => { e.stopPropagation(); sb.classList.toggle('open'); });
    document.addEventListener('click', e => { if (!sb.contains(e.target)) sb.classList.remove('open'); });
  }
});

const getAnalytics = () => fetch('/api/analytics').then(r => r.json());

function pie(id, cats) {
  new Chart($(id), {type: 'doughnut',
    data: {labels: CATS, datasets: [{data: CATS.map(c => cats[c]), backgroundColor: CATS.map(c => PALETTE[c])}]},
    options: {plugins: {legend: {position: 'bottom'}}}});
}

async function initDashboard() {
  const d = await getAnalytics();
  pie('catPie', d.categories);
  const a = d.averages;
  new Chart($('avgChart'), {type: 'bar',
    data: {labels: ['Attendance', 'Internal', 'Assignments', 'Previous Sem', 'Predicted Score'],
      datasets: [{label: 'Class average', data: [a.attendance, a.internal_marks, a.assignment_score, a.previous_result, a.predicted_score],
        backgroundColor: ['#9cc4ff', '#8ab4f8', '#a995ff', '#8c6bff', '#6c4cf1'], borderRadius: 8}]},
    options: {plugins: {legend: {display: false}}, scales: {y: {beginAtZero: true, max: 100}}}});
}

async function initAnalytics() {
  const d = await getAnalytics();
  pie('catPie', d.categories);
  new Chart($('catBar'), {type: 'bar',
    data: {labels: CATS, datasets: [{label: 'Students', data: CATS.map(c => d.categories[c]),
      backgroundColor: CATS.map(c => PALETTE[c]), borderRadius: 8}]},
    options: {plugins: {legend: {display: false}}, scales: {y: {beginAtZero: true, ticks: {precision: 0}}}}});
  new Chart($('scatter'), {type: 'scatter',
    data: {datasets: CATS.map(c => ({label: c, backgroundColor: PALETTE[c],
      data: d.students.filter(s => s.category === c).map(s => ({x: s.attendance, y: s.score, name: s.name}))}))},
    options: {scales: {x: {title: {display: true, text: 'Attendance (%)'}}, y: {title: {display: true, text: 'Predicted score'}, min: 0, max: 100}},
      plugins: {tooltip: {callbacks: {label: c => `${c.raw.name}: ${c.raw.x}% attendance, score ${c.raw.y}`}}}}});
  new Chart($('semChart'), {type: 'bar',
    data: {labels: Object.keys(d.semesters).map(s => 'Sem ' + s),
      datasets: [{label: 'Avg predicted score', data: Object.values(d.semesters), backgroundColor: '#8c6bff', borderRadius: 8}]},
    options: {scales: {y: {beginAtZero: true, max: 100}}}});
  $('studentBarWrap').style.width = Math.max(600, d.students.length * 55) + 'px';
  new Chart($('studentBar'), {type: 'bar',
    data: {labels: d.students.map(s => s.name),
      datasets: [{label: 'Predicted score', data: d.students.map(s => s.score),
        backgroundColor: d.students.map(s => PALETTE[s.category]), borderRadius: 6},
        {label: 'Internal marks', data: d.students.map(s => s.internal), backgroundColor: '#cfe3ff', borderRadius: 6}]},
    options: {scales: {y: {beginAtZero: true, max: 100}}}});
}

function initStudentChart() {
  const c = $('studentChart');
  new Chart(c, {type: 'bar',
    data: {labels: ['Attendance', 'Internal', 'Assignments', 'Previous Sem', 'Predicted Score'],
      datasets: [{data: JSON.parse(c.dataset.values), backgroundColor: ['#9cc4ff', '#8ab4f8', '#a995ff', '#8c6bff', '#6c4cf1'], borderRadius: 8}]},
    options: {plugins: {legend: {display: false}}, scales: {y: {beginAtZero: true, max: 100}}}});
}

function initLivePredict() {
  const inputs = [...document.querySelectorAll('.calc')];
  let timer;
  const run = async () => {
    const body = {};
    for (const i of inputs) { if (i.value === '') return; body[i.name] = i.value; }
    const r = await fetch('/api/predict', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
    if (!r.ok) return;
    const d = await r.json();
    $('liveHint').classList.add('d-none');
    $('liveResult').classList.remove('d-none');
    $('liveScore').textContent = d.score.toFixed(1);
    $('liveCat').textContent = d.category;
    $('liveCat').className = 'cat cat-' + d.category;
    $('liveRisk').classList.toggle('d-none', !d.at_risk);
    $('liveTips').innerHTML = d.tips.map(t => `<li class="mb-1">${t.replace(/[<>&]/g, '')}</li>`).join('');
  };
  inputs.forEach(i => i.addEventListener('input', () => { clearTimeout(timer); timer = setTimeout(run, 300); }));
  run();
}
