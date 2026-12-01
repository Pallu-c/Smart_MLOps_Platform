const $=x=>document.querySelector(x), $$=x=>document.querySelectorAll(x);
const esc=x=>String(x??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const stages=["Data","Preparation","EDA","Features","Training","Evaluation","Deployment","Monitoring","Retraining"];
$$("nav button").forEach(b=>b.onclick=()=>go(b.dataset.s));
function go(s){$$("section").forEach(x=>x.classList.remove("active"));$("#"+s).classList.add("active");$$("nav button").forEach(x=>x.classList.toggle("active",x.dataset.s===s));$("#title").textContent={"overview":"Lifecycle Overview","data":"Data Intelligence","models":"Model Center","monitor":"Monitoring","iot":"IoT Gateway","alerts":"Alerts","history":"History","guide":"Feature Guide"}[s]}
let toastTimer=null;
function toast(x,persistent=false){
 clearTimeout(toastTimer);
 $("#toast").textContent=x;$("#toast").style.display="block";
 if(!persistent)toastTimer=setTimeout(()=>$("#toast").style.display="none",3000);
}
function lifecycle(m){$("#life").innerHTML=stages.map((s,i)=>`<div class="stage ${m?.[s.toLowerCase()]==="complete"?"done":""}"><small>0${i+1}</small><b>${s}</b><span>${m?.[s.toLowerCase()]||"waiting"}</span></div>`).join("");$("#lifecycleTrend").innerHTML=lifecycleLine(m||{});}
function num(x){return x==null?"—":typeof x==="number"?Number(x.toFixed(3)):x}
function pct(x){return x==null?"—":(Number(x)*100).toFixed(1)+"%"}
function healthBadge(h){return h?`<span class="health ${String(h.status).toLowerCase()}">${h.status}${h.score==null?"":" • "+num(h.score)+"%"}</span>`:"—"}
function bars(items, valueKey="importance", labelKey="feature", scale=1){
  if(!items?.length) return '<p>No measured importance/drift data available yet.</p>';
  return `<div class="table"><table><thead><tr><th>Feature</th><th>Measured value</th></tr></thead><tbody>${items.map(x=>`<tr><td>${esc(x[labelKey])}</td><td>${num(Math.abs(Number(x[valueKey]||0))*scale)}</td></tr>`).join("")}</tbody></table></div>`;
}
function renderUnlabeled(a){
 const cats=a.top_categories||{}, corr=a.strongest_correlations||[], u=a.unsupervised||{};
 return `<div class="card" style="margin-top:15px"><h3>Unsupervised data intelligence</h3><p>${esc(a.note||"No target column was detected; supervised training was skipped safely.")}</p><div class="analysis-kpis"><div class="analysis-kpi"><span>Rows analyzed</span><b>${num(a.rows_analyzed)}</b></div><div class="analysis-kpi"><span>Numeric features</span><b>${num(a.numeric_feature_count)}</b></div><div class="analysis-kpi"><span>Categorical features</span><b>${num(a.categorical_feature_count)}</b></div></div><h3>Most common categories</h3>${Object.keys(cats).length?Object.entries(cats).map(([col,items])=>`<h4>${esc(col)}</h4><div class="table"><table><thead><tr><th>Value</th><th>Count</th><th>Share</th></tr></thead><tbody>${items.map(x=>`<tr><td>${esc(x.value)}</td><td>${num(x.count)}</td><td>${pct(x.share)}</td></tr>`).join("")}</tbody></table></div>`).join(""):'<p>No categorical columns were available for frequency analysis.</p>'}<h3>Strongest numeric correlations</h3><div class="table"><table><thead><tr><th>Feature A</th><th>Feature B</th><th>Correlation</th></tr></thead><tbody>${corr.map(x=>`<tr><td>${esc(x.feature_a)}</td><td>${esc(x.feature_b)}</td><td>${num(x.correlation)}</td></tr>`).join("")||'<tr><td colspan="3">At least two usable numeric columns are needed.</td></tr>'}</tbody></table></div><h3>Clustering and anomaly detection</h3>${u.status==="complete"?`<p><b>${esc(u.method)}</b> • ${num(u.sample_rows)} sampled rows • ${num(u.cluster_count)} clusters • ${num(u.anomaly_count)} potential anomalies (${pct(u.anomaly_share)})</p><div class="table"><table><thead><tr><th>Cluster</th><th>Rows in sample</th></tr></thead><tbody>${(u.clusters||[]).map(x=>`<tr><td>${num(x.cluster)}</td><td>${num(x.rows)}</td></tr>`).join("")}</tbody></table></div><p>${esc(u.note||"")}</p>`:`<p>${esc(u.reason||"Unsupervised analysis was not applicable to this dataset.")}</p>`}</div></div>`;
}
function graphBars(items, labelKey, valueKey, title, suffix=""){
 if(!items?.length)return `<div class="chart-empty">No applicable observed values for ${esc(title.toLowerCase())}.</div>`;
 return `<div class="table"><table><thead><tr><th>${esc(title)}</th><th>Observed value</th></tr></thead><tbody>${items.map(x=>`<tr><td>${esc(x[labelKey])}</td><td>${num(Number(x[valueKey]||0))}${suffix}</td></tr>`).join("")}</tbody></table></div>`;
}
function lifecycleLine(m){
 const labels=["Data","Preparation","EDA","Features","Training","Evaluation","Deployment","Monitoring","Retraining"];
 const stateScore={complete:100,ready:85,pending:45,waiting:0,blocked:0,not_required:100,not_applicable:100};
 const vals=labels.map(label=>{const raw=m?.[label.toLowerCase()]||"waiting";return {label,status:raw,value:stateScore[raw]===undefined?0:stateScore[raw]};});
 const W=760,H=230,L=42,R=18,T=24,B=52,plotW=W-L-R,plotH=H-T-B;
 const pts=vals.map((x,i)=>({...x,x:L+i*plotW/(vals.length-1),y:T+(100-x.value)*plotH/100}));
 const grid=[0,25,50,75,100].map(v=>{const y=T+(100-v)*plotH/100;return `<line x1="${L}" y1="${y}" x2="${W-R}" y2="${y}" stroke="currentColor" opacity=".12"/><text x="${L-8}" y="${y+4}" text-anchor="end" font-size="10" fill="currentColor">${v}</text>`}).join("");
 return `<article class="card chart-card lifecycle-line"><h3>Lifecycle stage progress</h3><p>Status-derived workflow progress across every lifecycle stage (complete 100, ready 85, pending 45, waiting/blocked 0). This is workflow progress, not model accuracy.</p><div class="line-chart-wrap"><svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Line chart showing lifecycle stage progress">${grid}<polyline points="${pts.map(p=>`${p.x},${p.y}`).join(" ")}" fill="none" stroke="#397bd8" stroke-width="3" stroke-linejoin="round" stroke-linecap="round"/>${pts.map(p=>`<circle cx="${p.x}" cy="${p.y}" r="4" fill="#397bd8"><title>${esc(p.label)}: ${esc(p.status)} (${p.value}%)</title></circle><text x="${p.x}" y="${H-25}" text-anchor="middle" font-size="10" fill="currentColor">${esc(p.label)}</text>`).join("")}</svg></div></article>`;
}
function renderDatasetCharts(p, model, analysis){
 const quality=[{label:"Completeness",value:Math.max(0,100-(p.missing_values/Math.max(1,p.rows*p.columns))*100)},{label:"No duplicate rows",value:Math.max(0,100-(p.duplicate_rows/Math.max(1,p.rows))*100)},{label:"Overall data quality",value:Number(p.quality_score||0)}];
 const numeric=(p.numeric_histograms||[]).map(h=>`<article class="card chart-card"><h3>${esc(h.feature)} — value distribution</h3><p>${num(h.observed_values)} valid numeric values; histogram counts are computed from the full uploaded column.</p>${graphBars(h.bins,"label","count","numeric distribution")}</article>`).join("");
 const cats=(p.category_frequencies||[]).map(h=>`<article class="card chart-card"><h3>${esc(h.feature)} — most common values</h3><p>Top observed values from ${num(h.observed_values)} non-empty records.</p>${graphBars(h.items,"label","count","category frequency")}</article>`).join("");
 const miss=(p.missing_by_column||[]).filter(x=>x.missing>0).sort((a,b)=>b.missing-a.missing).slice(0,15);
 const metrics=model?Object.entries(model.metrics||{}).filter(([k,v])=>Number.isFinite(Number(v))).map(([k,v])=>({label:k,value:Number(v)*( ["accuracy","precision","recall","f1"].includes(k)?100:1),display:["accuracy","precision","recall","f1"].includes(k)?(Number(v)*100).toFixed(1)+"%":num(v)})):[];
 const metricGraph=metrics.length?`<article class="card chart-card"><h3>Measured model evaluation</h3><p>Metrics from the trained model's evaluation result. Percent metrics are displayed as percentages; other metrics retain their native scale.</p>${graphBars(metrics,"label","value","model evaluation")}</article>`:"";
 const basket=(analysis?.analysis_type==="market_basket_association_rules")?`<article class="card chart-card"><h3>Most frequent basket items</h3><p>Counts calculated from uploaded transactions.</p>${graphBars((analysis.top_items||[]).slice(0,10),"item","count","basket item frequency")}</article>`:"";
 const missingGraph=`<article class="card chart-card"><h3>Missing values by column</h3><p>Only columns with missing values are shown (up to 15 columns).</p>${miss.length?graphBars(miss,"feature","missing","missing value count"):'<div class="chart-empty">No missing values were found in the uploaded dataset.</div>'}</article>`;
 $("#datasetCharts").innerHTML=`<div class="chart-heading"><h3>Uploaded dataset — overall performance</h3><p>${esc(p.profile_scope||"Metrics are calculated from the uploaded data.")}</p></div><div class="chart-grid"><article class="card chart-card"><h3>Dataset quality overview</h3><p>Measured across the uploaded dataset.</p>${graphBars(quality,"label","value","dataset quality","%")}</article>${missingGraph}${metricGraph}${basket}${numeric}${cats}</div>`;
}
function renderIoTCharts(sensor){
 const readings=sensor?.readings||[];
 if(!readings.length){$("#iotCharts").innerHTML='<div class="chart-empty">No real IoT readings have been stored yet. Connect a device or post real telemetry to /api/iot/ingest.</div>';$("#iotQuality").innerHTML='Waiting for real sensor readings.';return;}
 const keys=[...new Set(readings.flatMap(r=>Object.entries(r.payload||{}).filter(([k,v])=>!['device_id','timestamp'].includes(k)&&typeof v==='number'&&Number.isFinite(v)).map(([k])=>k)))].slice(0,6);
 const cards=keys.map(key=>{
  const vals=readings.map(r=>({r,v:r.payload?.[key]})).filter(x=>typeof x.v==='number'&&Number.isFinite(x.v));
  if(!vals.length)return '';
  const W=640,H=190,pad=28,lo=Math.min(...vals.map(x=>x.v)),hi=Math.max(...vals.map(x=>x.v)),span=hi-lo||1;
  const points=vals.map((x,i)=>`${pad+(i/Math.max(1,vals.length-1))*(W-2*pad)},${H-pad-((x.v-lo)/span)*(H-2*pad)}`).join(' ');
  const last=vals[vals.length-1].v,mean=vals.reduce((a,x)=>a+x.v,0)/vals.length;
  return `<article class="card chart-card"><h3>${esc(key)} over time</h3><p>${vals.length} real readings • min ${num(lo)} • max ${num(hi)} • average ${num(mean)} • latest ${num(last)}</p><div class="line-chart-wrap"><svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(key)} actual sensor readings over time"><line x1="${pad}" y1="${pad}" x2="${pad}" y2="${H-pad}" stroke="currentColor" opacity=".2"/><line x1="${pad}" y1="${H-pad}" x2="${W-pad}" y2="${H-pad}" stroke="currentColor" opacity=".2"/><polyline points="${points}" fill="none" stroke="#397bd8" stroke-width="3" stroke-linejoin="round" stroke-linecap="round"/> <text x="${pad}" y="16" font-size="11" fill="currentColor">${num(hi)}</text><text x="${pad}" y="${H-5}" font-size="11" fill="currentColor">${num(lo)}</text></svg></div></article>`;
 }).join('');
 $("#iotCharts").innerHTML=cards||'<div class="chart-empty">Stored IoT readings contain no numeric sensor fields to graph.</div>';
 const count=readings.length, uniqueDevices=new Set(readings.map(r=>r.device_id)).size, invalid=readings.filter(r=>!r.timestamp||!r.device_id||!r.payload||typeof r.payload!=='object').length;
 $("#iotQuality").innerHTML=`<div class="stats"><article><span>Stored readings shown</span><b>${count}</b></article><article><span>Devices observed</span><b>${uniqueDevices}</b></article><article><span>Malformed stored records</span><b>${invalid}</b></article><article><span>Numeric sensor fields</span><b>${keys.length}</b></article></div><p>Only the latest ${count} stored real readings are graphed; no synthetic sensor data is added.</p>`;
}
function renderData(r){
  let p=r.profile;
  renderDatasetCharts(p,r.model,r.analysis);
  $("#rows").textContent=p.rows;$("#cols").textContent=p.columns;$("#quality").textContent=p.quality_score+"%";
  $("#problem").textContent=r.model?.problem_type||(r.analysis?.analysis_type==="market_basket_association_rules"?"Market basket":r.analysis?.analysis_type==="unsupervised_profile"?"Unsupervised analysis":"—");
  if(!r.model) $("#best").textContent=r.analysis?.analysis_type==="market_basket_association_rules"?"Association rules":r.analysis?.analysis_type==="unsupervised_profile"?"Unsupervised analysis":"—";
  $("#dataPanel").innerHTML=`
  <div class="stats"><article><span>Shape</span><b>${p.shape.join(" × ")}</b></article>
  <article><span>Missing</span><b>${p.missing_values}</b></article>
  <article><span>Duplicates</span><b>${p.duplicate_rows}</b></article>
  <article><span>Target</span><b>${r.analysis?.analysis_type==="market_basket_association_rules"?"Not required":esc(r.target_used||"Not detected")}</b></article></div>
  <div class="card"><h3>Data Contract Guard</h3><p>Read-only checks on the uploaded data. The original file is not silently changed.</p>${(r.contract_checks||[]).length?(r.contract_checks||[]).map(c=>`<div class="alert"><b>${esc(c.severity.toUpperCase())} • ${esc(c.code)}</b><br>${esc(c.message)}</div>`).join(""):'<p>No schema warnings detected by the current checks.</p>'}</div>
  ${r.file?.sha256?`<div class="card"><h3>Dataset Fingerprint</h3><p>SHA-256 of the original uploaded file (for run traceability).</p><code style="overflow-wrap:anywhere">${esc(r.file.sha256)}</code></div>`:""}
  <div class="two"><article class="card"><h3>Automatic Target Detection</h3><p><b>${r.analysis?.analysis_type==="market_basket_association_rules"?"Not required for association analysis":esc(r.target_used||"No target selected")}</b></p><p>Heuristic score: <b>${pct(r.target_detection?.confidence)}</b> <small>(not a calibrated probability)</small></p><p>${esc(r.target_detection?.reason||"Target selection is based on column-name heuristics.")}</p>${r.target_detection?.candidates?.length>1?`<p><b>Possible targets:</b> ${r.target_detection.candidates.map(esc).join(", ")}. Choose the intended target below.</p>`:""}<p>Problem type: <b>${r.model?.problem_type||(r.analysis?.analysis_type==="market_basket_association_rules"?"Market basket association analysis":r.analysis?.analysis_type==="unsupervised_profile"?"Unsupervised analysis":"Not trained")}</b></p>${r.model?.problem_detection?.review_recommended?`<div class="alert"><b>Task-type confirmation recommended.</b> This numeric target has ${num(r.model.problem_detection.unique_target_values)} distinct values. Confirm classification or regression using the meaning of the target, not just its data type.</div>`:""}</article>
  <article class="card"><h3>Data Quality Score</h3><div class="health ${p.quality_score>=80?'healthy':p.quality_score>=60?'warning':'critical'}">${p.quality_score}%</div><p>Missing values and duplicates are measured from the uploaded file; preprocessing handles them before training.</p></article></div>
  <div class="table"><table><thead><tr><th>Column</th><th>Type</th><th>Kind</th></tr></thead><tbody>${p.column_names.map(c=>`<tr><td>${esc(c)}</td><td>${esc(p.dtypes[c])}</td><td>${p.numeric_columns.includes(c)?"Numerical":"Categorical"}</td></tr>`).join("")}</tbody></table></div>
  ${r.training_note?`<div class="alert"><b>${r.analysis?.analysis_type==="market_basket_association_rules"?"Market-basket analysis completed":"Profiling completed; model training was skipped."}</b><br>${esc(r.training_note)}${!r.analysis?"<br>For supervised training, choose a non-empty target column with enough labelled examples.":""}</div>`:""}${r.analysis?.analysis_type==="market_basket_association_rules"?renderBasket(r.analysis):r.analysis?.analysis_type==="unsupervised_profile"?renderUnlabeled(r.analysis):""}<div class="table"><table><thead><tr><th>Feature</th><th>Mean</th><th>Median</th><th>Std</th><th>Min</th><th>Max</th></tr></thead><tbody>${Object.entries(p.numeric_stats).map(([k,v])=>`<tr><td>${k}</td><td>${num(v.mean)}</td><td>${num(v.median)}</td><td>${num(v.std)}</td><td>${num(v.min)}</td><td>${num(v.max)}</td></tr>`).join("")}</tbody></table></div>`;
}
function renderBasket(a){
 const items=a.top_items||[], rules=a.association_rules||[];
 return `<div class="card" style="margin-top:15px"><h3>🛍️ Market Basket Insights</h3><p>Specialized association analysis for transaction data — no target column is needed.</p>
 <div class="analysis-kpis"><div class="analysis-kpi"><span>Transactions</span><b>${num(a.transaction_count)}</b></div><div class="analysis-kpi"><span>Unique items</span><b>${num(a.unique_items)}</b></div><div class="analysis-kpi"><span>Rules shown</span><b>${num(rules.length)}</b></div></div>
 <h3>Most frequent items</h3><div class="analysis-table table"><table><thead><tr><th>Item</th><th>Transactions</th><th>Support</th></tr></thead><tbody>${items.map(x=>`<tr><td>${esc(x.item)}</td><td>${num(x.count)}</td><td>${pct(x.support)}</td></tr>`).join("")}</tbody></table></div>
 <h3 style="margin-top:20px">Association rules</h3><p>Support = transactions containing both items; confidence = likelihood of consequent given antecedent; lift above 1 indicates a positive association.</p>
 <div class="analysis-table table"><table><thead><tr><th>If basket contains</th><th>Then often contains</th><th>Support</th><th>Confidence</th><th>Lift</th></tr></thead><tbody>${rules.map(x=>`<tr><td>${esc(x.antecedent)}</td><td>${esc(x.consequent)}</td><td>${pct(x.support)}</td><td>${pct(x.confidence)}</td><td>${num(x.lift)}</td></tr>`).join("")||'<tr><td colspan="5">No item pairs met the minimum support threshold.</td></tr>'}</tbody></table></div>
 <div class="status-note">${esc(a.note||"")}</div></div>`;
}
function renderModel(m){
  if(!m)return;
  $("#best").textContent=m.model_name;$("#problem").textContent=m.problem_type;
  const xai=m.explainability||[];
  const comparison=m.model_comparison||[];
  const isClass=m.problem_type==="classification";
  const comparisonGraph=isClass
    ? `<article class="card chart-card"><h3>Validation macro-F1 comparison</h3><p>Candidate models are ranked on validation macro-F1. The final selected model's test metrics above come from a separate untouched test split; higher validation macro-F1 is better.</p><div class="chart-bars">${comparison.map(x=>{const v=Number(x.selection_score||0)*100;return `<div class="chart-row"><span title="${esc(x.model)}">${esc(x.model)}</span><div class="chart-track"><i style="width:${Math.max(0,Math.min(100,v))}%"></i></div><b>${v.toFixed(1)}%</b></div>`}).join("")}</div></article>`
    : `<article class="card chart-card"><h3>Regression model comparison</h3><p>Regression does not have classification accuracy. Compare R² (higher is better) and MAE/RMSE (lower is better) in the table below.</p></article>`;
  const rows=comparison.length?comparison.map(x=>isClass
    ? `<tr><td>${esc(x.model)}</td><td><b>${pct(x.accuracy)}</b></td><td>${pct(x.precision)}</td><td>${pct(x.recall)}</td><td>${pct(x.f1)}</td></tr>`
    : `<tr><td>${esc(x.model)}</td><td>${num(x.r2)}</td><td>${num(x.mae)}</td><td>${num(x.rmse)}</td></tr>`).join("")
    : (m.ranking||[]).map(x=>`<tr><td>${esc(x[0])}</td><td colspan="${isClass?4:3}">${isClass?pct(x[1]):num(x[1])}</td></tr>`).join("");
  $("#modelPanel").innerHTML=`
  <div class="two"><article class="card"><h3>🏆 Best Model: ${esc(m.model_name)}</h3>
    <p><b>${esc(m.problem_type)}</b> • Target: <b>${esc(m.target)}</b> • Auto-detected</p>
    <p>${healthBadge(m.model_health)}</p>
    ${Object.entries(m.metrics||{}).filter(([k,v])=>typeof v==="number"&&Number.isFinite(v)).map(([k,v])=>`<span class="metric"><small>${esc(k.replaceAll("_"," "))}</small><b>${["accuracy","precision","recall","f1","macro_f1","weighted_f1","roc_auc","pr_auc"].includes(k)?pct(v):num(v)}</b></span>`).join("")}
  </article>
  <article class="card"><h3>Why this model?</h3><p>${esc(m.selection_reason||"Highest measured validation score among the trained candidates.")}</p>
    <p>Task inference: <b>${esc(m.problem_detection?.reason||"Automatically inferred")}</b></p><p>Problem confidence: <b>${pct(m.problem_detection?.confidence)}</b></p>${m.problem_detection?.review_recommended?"<p class=\"alert\">Review recommended: this numeric target has 3–20 unique values. If these are category codes, re-upload with Classification selected.</p>":""}
    <p>Target confidence: <b>${pct(m.target_confidence)}</b></p>
    <p>Version: <b>${esc(m.version||"v1.0")} • ${esc(m.status||"ACTIVE")}</b></p>
  </article></div>
  <div class="card" style="margin-top:15px"><h3>Candidate model comparison</h3><p>Candidate scores are validation-only and are used for selection. Final metrics above are measured once on the untouched test split. Failed candidates are not assigned scores.</p>${comparisonGraph}<div class="table"><table><thead><tr>${isClass?'<th>Model</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1 score</th>':'<th>Model</th><th>R²</th><th>MAE</th><th>RMSE</th>'}</tr></thead><tbody>${rows||`<tr><td colspan="${isClass?5:4}">No successful model comparisons were returned.</td></tr>`}</tbody></table></div></div>
  <div class="card" style="margin-top:15px"><h3>Missing-value handling report</h3><p>Missing feature values are imputed inside the training pipeline. Target rows with missing labels are dropped. Features with 90% or more missing values are excluded and listed below; the original uploaded file is not modified.</p><p>Rows with missing target labels dropped: <b>${num(m.missing_target_rows_dropped||0)}</b></p><div class="table"><table><thead><tr><th>Feature</th><th>Missing values</th><th>Missing %</th><th>Action</th></tr></thead><tbody>${(m.missing_value_report||[]).filter(x=>x.missing_count>0||x.action.includes("excluded")).map(x=>`<tr><td>${esc(x.feature)}</td><td>${num(x.missing_count)}</td><td>${num(x.missing_pct)}%</td><td>${esc(x.action)}</td></tr>`).join("")||'<tr><td colspan="4">No missing feature values were found.</td></tr>'}</tbody></table></div></div>
  <div class="card" style="margin-top:15px"><h3>🧠 Explainable AI — Feature Importance</h3><p>Measured with permutation importance on the held-out test set. Higher values indicate a stronger effect on model performance.</p>${bars(xai)}</div>`;
}
let lastUploadedFile=null;
async function uploadDataset(f, targetOverride=null){
 if(!f)return;
 const maxClientBytes=300*1024*1024;
 if(f.size>maxClientBytes){toast(`File is ${(f.size/1024/1024).toFixed(1)} MiB. The dashboard limit is 300 MiB; increase MAX_UPLOAD_MB to allow larger files.`);return;}
 let fd=new FormData();fd.append("file",f);fd.append("problem_type",$("#taskType")?.value||"auto");
 if(targetOverride)fd.append("target",targetOverride);
 const sizeMiB=(f.size/1024/1024).toFixed(1);
 toast(`Uploading ${f.name} (${sizeMiB} MiB)…`,true);
 try{
  const d=await new Promise((resolve,reject)=>{
   const xhr=new XMLHttpRequest();
   xhr.open("POST","/api/upload");
   xhr.upload.onprogress=e=>{
    if(e.lengthComputable)toast(`Uploading ${f.name}: ${Math.round(e.loaded/e.total*100)}% (${sizeMiB} MiB total)…`,true);
   };
   xhr.onload=()=>{
    let body;
    try{body=JSON.parse(xhr.responseText||"{}");}
    catch(_){reject(new Error(`Server returned HTTP ${xhr.status} without a readable JSON response. Check the backend terminal.`));return;}
    if(xhr.status<200||xhr.status>=300){toast(body.error||`Upload failed (HTTP ${xhr.status}).`);resolve(null);return;}
    toast("Upload complete. Parsing the dataset and running analysis…",true);
    resolve(body);
   };
   xhr.onerror=()=>reject(new Error("Network error during upload. Check that the backend is running and that no proxy is blocking the file."));
   xhr.onabort=()=>reject(new Error("Upload was cancelled."));
   xhr.send(fd);
  });
  if(!d)return;
  renderData(d);
  if(d.model){renderModel(d.model);}
  else if(d.analysis?.analysis_type==="market_basket_association_rules"){$("#modelPanel").innerHTML=`<div class="status-note"><h3>Market-basket analysis — no supervised model required</h3><p>This dataset contains transactions rather than a labelled prediction target. Association rules are the appropriate method; no target column is fabricated.</p><div class="analysis-kpis"><div class="analysis-kpi"><span>Transactions</span><b>${num(d.analysis.transaction_count)}</b></div><div class="analysis-kpi"><span>Unique items</span><b>${num(d.analysis.unique_items)}</b></div><div class="analysis-kpi"><span>Rules found</span><b>${num((d.analysis.association_rules||[]).length)}</b></div></div><p>Open Data Intelligence for the full item-frequency table and association-rule details.</p>${renderBasket(d.analysis)}</div>`;}
  else if(d.analysis?.analysis_type==="unsupervised_profile"){$("#modelPanel").innerHTML=renderUnlabeled(d.analysis);}
  else{$("#modelPanel").innerHTML=`<div class="status-note"><h3>Training not completed</h3><p>${esc(d.training_note||"No model was produced for this dataset.")}</p><p>Review Data Intelligence. A target is required for supervised training; target-free data still receives profiling and applicable unsupervised analysis.</p></div>`;}
  const cols=d.profile?.column_names||[];
  if(cols.length){
   const select=$("#targetColumn");
   const prior=targetOverride||d.target_used||"";
   select.innerHTML='<option value="">Auto-detect / no target</option>'+cols.map(c=>`<option value="${esc(c)}">${esc(c)}</option>`).join("");
   select.value=cols.includes(prior)?prior:"";
   $("#targetControls").style.display=d.analysis?.analysis_type==="market_basket_association_rules"?"none":"flex";
  }
  lifecycle(d.lifecycle);if(d.analysis)go("data");
  toast(d.model?"Analysis and model training complete.":d.analysis?.analysis_type==="market_basket_association_rules"?"Market-basket analysis complete.":d.analysis?.analysis_type==="unsupervised_profile"?"Unsupervised data analysis complete.":"Profiling complete; supervised training was skipped.");refresh();
 }catch(err){toast("Upload failed: "+err.message);console.error("Upload pipeline error:",err)}
}
$("#file").onchange=e=>{const f=e.target.files[0];if(!f)return;lastUploadedFile=f;uploadDataset(f);};
$("#rerunTarget").onclick=()=>{if(!lastUploadedFile){toast("Upload a dataset first.");return;}const target=$("#targetColumn").value;if(!target){toast("Choose a target column or upload again for automatic detection.");return;}uploadDataset(lastUploadedFile,target);};

async function refresh(){
 try{
  let r=await fetch("/api/status"),d=await r.json(),s=d.sensor||{};
  $("#mini").innerHTML=s.latest?Object.entries(s.latest.payload).filter(x=>!["device_id","timestamp"].includes(x[0])).map(x=>`<span class="metric"><small>${x[0]}</small><b>${num(x[1])}</b></span>`).join(""):`No real device data yet.`;
  $("#iotPanel").innerHTML=s.latest?JSON.stringify(s.latest,null,2):"No real sensor connected yet.";
  renderIoTCharts(s);
  let h=d.model_health;
  $("#monitorPanel").innerHTML=`
   <div class="stats"><article><span>Model</span><b>${d.model?.model_name||"—"}</b></article><article><span>${esc(d.model?.metric_name||"Offline test metric")}</span><b>${d.model?(String(d.model.metric_name||"").toLowerCase().includes("r2")?num(d.model.metric_value):pct(d.model.metric_value)):"—"}</b></article><article><span>Production Health</span><b>${h&&h.score!=null?num(h.score)+"%":(h?.status||"WAITING")}</b></article><article><span>Telemetry</span><b>${s.count||0}</b></article></div>
   <div class="two"><article class="card"><h3>🩺 Model Health</h3><div class="health ${String(h?.status||"waiting").toLowerCase()}">${h?.status||"WAITING"}${h&&h.score!=null?" • "+num(h.score)+"%":""}</div><p>${h?.reason||"Train a model to begin health monitoring."}</p></article>
   <article class="card"><h3>Drift Status</h3><div class="health ${String(d.drift?.status||"waiting").toLowerCase()}">${d.drift?.status||"WAITING"}</div><p>${d.drift?.message||""}</p></article></div>
   <div class="card" style="margin-top:15px"><h3>📉 Feature Drift Visualization</h3><p>Only real IoT telemetry is used. No random/simulated readings are generated.</p>${driftBars(d.drift?.features||{})}</div>`;
  $("#alertsPanel").innerHTML=(d.alerts||[]).length?d.alerts.map(a=>`<div class="alert"><b>${a.severity}</b> ${a.category} — ${a.message}</div>`).join(""):"No alerts yet.";
  $('#runHistory').innerHTML=(d.lifecycle_history||[]).map(x=>`<div class="alert"><b>#${x.id} ${x.dataset_name}</b><br>${x.source} • ${new Date(x.created_at).toLocaleString()}</div>`).join('')||'No runs yet.';
  $('#retrainHistory').innerHTML=(d.retraining_history||[]).map(x=>`<div class="alert"><b>${x.reason}</b><br>${x.previous_model||'—'} → ${x.new_model||'—'} • ${x.status}</div>`).join('')||'No retraining events yet.';
 }catch(e){console.warn(e)}
}
function driftBars(features){
 const arr=Object.entries(features).map(([k,v])=>({feature:k,shift:Number(v.relative_shift||0),status:v.status,current:v.current_mean,reference:v.reference_mean})).sort((a,b)=>b.shift-a.shift);
 if(!arr.length)return '<p>Waiting for at least 10 real telemetry samples for each monitored feature.</p>';
 const mx=Math.max(...arr.map(x=>x.shift),3);
 return `<div class="bars">${arr.map(x=>{let w=Math.max(4,Math.min(100,x.shift/mx*100));return `<div class="barrow driftrow"><span>${x.feature}<small>${x.status}</small></span><div class="bartrack"><i style="width:${w}%"></i></div><b>${num(x.shift)}σ</b></div><div class="driftdetail">${num(x.reference)} → ${num(x.current)}</div>`}).join("")}</div>`;
}
setInterval(()=>$("#clock").textContent=new Date().toLocaleTimeString(),1000);setInterval(refresh,5000);lifecycle({});refresh();
