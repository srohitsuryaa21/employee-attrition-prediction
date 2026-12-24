import {$, get, num, pct, bars, range, group, showTip, hideTip} from './kit.js';
import {employee, predict, reasons} from './model.js';

const data = await get('data.json');
const FIELDS = [
  ['Age','Age',18,60], ['MonthlyIncome','Monthly income',1000,20000,500], ['OverTime_Enc','Works overtime',0,1], ['YearsAtCompany','Years at the company',0,30],
  ['TotalWorkingYears','Years worked in total',0,40], ['JobSatisfaction','Job satisfaction, 1 to 4',1,4], ['EnvironmentSatisfaction','Workplace satisfaction, 1 to 4',1,4],
  ['DistanceFromHome','Distance from home',1,29], ['StockOptionLevel','Stock options, 0 to 3',0,3]];
const PEOPLE = {
  typical:['Typical', {}],
  new:['New and stretched', {Age:24, MonthlyIncome:2500, OverTime_Enc:1, YearsAtCompany:1, TotalWorkingYears:2, JobSatisfaction:2, EnvironmentSatisfaction:2, DistanceFromHome:20, StockOptionLevel:0, JobLevel:1}],
  settled:['Settled', {Age:45, MonthlyIncome:11000, OverTime_Enc:0, YearsAtCompany:12, TotalWorkingYears:22, JobSatisfaction:4, EnvironmentSatisfaction:4, DistanceFromHome:3, StockOptionLevel:1, JobLevel:3}]};
let who = 'typical', set = {};
$('#controls').innerHTML = FIELDS.map(([k, l, a, b, s]) => `<label class="f">${l}<output></output><input type="range" id="${k}" min="${a}" max="${b}" step="${s ?? 1}"></label>`).join('');

function choose(k) {
  who = k; set = {...PEOPLE[k][1]};
  group($('#who'), Object.entries(PEOPLE).map(([v, [l]]) => [v, l]), who, choose);
  const e = employee(data, set);
  for (const [id] of FIELDS) { $('#' + id).value = e[id]; range('#' + id, v => { set[id] = v; if (id === 'YearsAtCompany' && v > +$('#TotalWorkingYears').value) { set.TotalWorkingYears = v; $('#TotalWorkingYears').value = v; $('#TotalWorkingYears').previousElementSibling.value = v; }
    if (id === 'TotalWorkingYears' && v < +$('#YearsAtCompany').value) { set.YearsAtCompany = v; $('#YearsAtCompany').value = v; $('#YearsAtCompany').previousElementSibling.value = v; } draw(); },
    v => id === 'OverTime_Enc' ? (v ? 'Yes' : 'No') : id === 'MonthlyIncome' ? '$' + num(v) : num(v)); }
  draw();
}
function draw() {
  const e = employee(data, set), p = predict(data, e), r = p / .1612;
  $('#risk').textContent = pct(p); $('#fill').style.width = p * 100 + '%';
  $('#say').textContent = `The model estimates ${pct(p)} for this person, ${r > 1.15 ? num(r, 1) + ' times the average' : r < .87 ? 'below the average' : 'close to the average'}.`;
  const why = reasons(data, e).slice(0, 8), top = Math.max(1, ...why.map(w => Math.abs(w[1])));
  bars($('#why'), why.length ? why.map(([l, v]) => ({label:l, v, text:(v > 0 ? '+' : '−') + num(Math.abs(v), 2), color:v > 0 ? 'var(--s2)' : 'var(--s1)'})) : [], {max:top, label:190});
  if (!why.length) $('#why').innerHTML = '<p>Nothing yet. Move a slider on the left, or pick “New and stretched”.</p>';
}
$('#grid').innerHTML = data.test.map(([p, y]) => `<i data-p="${p}" data-y="${y}" style="width:13px;height:13px;border-radius:4px;background:${y ? 'var(--s2)' : '#5b5850'}"></i>`).join('');
$('#grid').onpointermove = e => e.target.dataset.p ? showTip(e, `Estimated ${pct(+e.target.dataset.p)}<br>${e.target.dataset.y === '1' ? 'Left' : 'Stayed'}`) : hideTip();
$('#grid').onpointerleave = hideTip;
range('#cut', v => {
  let flag = 0, hit = 0, left = 0;
  for (const i of $('#grid').children) { const on = +i.dataset.p >= v / 100; i.style.outline = on ? '2px solid var(--text)' : ''; i.style.opacity = on ? 1 : .55; flag += on; hit += on && i.dataset.y === '1'; left += i.dataset.y === '1'; }
  $('#cutsay').textContent = `Of ${data.test.length} people the model never saw, this flags ${flag}. ${hit} of them really left. It misses ${left - hit}.`;
}, v => v + '%').oninput();
choose('typical');
