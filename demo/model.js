// The notebook's logistic regression, with its derived features rebuilt from the inputs.
export function employee(data, set) {
  const e = {...data.median, ...set};
  e.TotalWorkingYears = Math.max(e.TotalWorkingYears, e.YearsAtCompany);
  for (const k of ['YearsInCurrentRole', 'YearsWithCurrManager', 'YearsSinceLastPromotion']) if (!(k in set)) e[k] = Math.min(e[k], e.YearsAtCompany);
  return derive(e);
}
export function derive(e) {
  e.SatisfactionScore = (e.JobSatisfaction + e.EnvironmentSatisfaction + e.RelationshipSatisfaction) / 3;
  e.PromotionGap = e.YearsAtCompany - e.YearsSinceLastPromotion;
  e.LoyaltyIndex = e.YearsWithCurrManager / (e.NumCompaniesWorked + 1);
  e.TenureToAge = e.YearsAtCompany / (e.Age || 1);
  return e;
}
const logit = (d, x) => d.features.reduce((s, f, i) => s + (x[f] - d.mean[i]) / d.scale[i] * d.coef[i], d.intercept);
export const predict = (d, x) => 1 / (1 + Math.exp(-logit(d, x)));

// Several columns describe the same thing (tenure appears in five). Add those together so the reasons make sense.
const GROUPS = {'Time at the company':['YearsAtCompany','YearsInCurrentRole','YearsWithCurrManager','YearsSinceLastPromotion','PromotionGap','LoyaltyIndex','TenureToAge'],
  'Satisfaction':['JobSatisfaction','EnvironmentSatisfaction','RelationshipSatisfaction','SatisfactionScore'], 'Overtime':['OverTime_Enc'], 'Monthly income':['MonthlyIncome'],
  'Experience':['TotalWorkingYears'], 'Distance from home':['DistanceFromHome'], 'Stock options':['StockOptionLevel'], 'Job level':['JobLevel'], 'Age':['Age']};
export function reasons(d, x) {
  const base = employee(d, {});
  return Object.entries(GROUPS).map(([l, fs]) => [l, fs.reduce((s, f) => { const i = d.features.indexOf(f); return s + (x[f] - base[f]) / d.scale[i] * d.coef[i]; }, 0)])
    .filter(r => Math.abs(r[1]) > .005).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
}
