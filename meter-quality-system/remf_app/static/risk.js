'use strict';
let riskState={source:null,baselineValues:null,baseline:null,current:null,seq:0,timer:null};
function markRiskStale(message){const panel=$('#risk-result');if(panel){panel.classList.add('stale-result');const label=$('#risk-calculating');if(label)label.textContent=message||'参数已变更，下方为上次结果';}const save=$('#risk-save');if(save)save.disabled=true;}
const riskLabel=k=>({any:'任一检测异常',metering:'计量误差超限',communication:'通信检测异常',display:'显示缺段异常'}[k]);
function riskValues(){const form=$('#risk-form');if(!form)return null;const obj={};for(const f of state.schema.groups.slice(0,4).flatMap(g=>g.fields)){const input=form.elements.namedItem(f.key);if(input.value.trim()===''||!Number.isFinite(Number(input.value)))return null;obj[f.key]=Number(input.value);}return obj;}
function riskCards(){const a=riskState.baseline,b=riskState.current||a;if(!b)return '<div class="empty-list">填写完整制造参数后，即可计算检测前风险。<br>无需填写任何出厂检测结果。</div>';return `<div class="risk-cards">${b.risks.map((r,i)=>{const before=a?.risks[i].probability;const delta=before===undefined?0:(r.probability-before)*100;return `<div class="risk-card ${i===0?'overall':''}"><div class="risk-card-label">${esc(r.name)}${i===0?'<span class="tag">总体</span>':''}</div><div class="risk-number">${(r.probability*100).toFixed(2)}<small>%</small></div><div class="risk-bar"><div style="width:${r.probability*100}%"></div></div><div class="risk-compare"><span>基线 ${before===undefined?'—':(before*100).toFixed(2)+'%'}</span><b class="${delta>0.005?'rise':delta<-.005?'fall':''}">${delta>0?'+':''}${delta!==0&&Math.abs(delta)<.01?delta.toPrecision(2):delta.toFixed(2)} 个百分点</b></div></div>`;}).join('')}</div>`;}
function riskResultHTML(){const r=riskState.current;const values=riskValues()||riskState.baselineValues||{};const changed=Object.entries(values).filter(([k,v])=>riskState.baselineValues&&v!==riskState.baselineValues[k]);return `<div class="panel-head"><h2>风险概率对比</h2><span class="tag neutral">实验演示 · 非放行依据</span></div><div class="panel-body"><div class="section-title"><small>基线 → 当前参数试算</small><span id="risk-calculating" class="hint-inline">${r?'已计算 · 待保存':'等待参数'}</span></div>${riskCards()}<div id="rule-status">${ruleStatus(values)}</div>${riskExplanation(changed,r)}<div class="notice">三种故障可以同时发生，分项概率不要求合计 100%。总体概率表示任一种检测异常。这里预测故障类型；检测后的具体原因由 跨工艺证据网络 分析。</div>${r?.out_of_range.length?`<div class="notice warn">${r.out_of_range.length} 项参数超出训练数据范围，当前属于外推：${esc(r.out_of_range.map(pretty).join('、'))}。概率变化的可靠性不足。</div>`:r?.tail_features.length?`<div class="notice warn">${r.tail_features.length} 项位于训练数据的边缘区间，试算结果需谨慎解释。</div>`:''}<div class="mini-heading">本次修改 · ${changed.length} 项</div>${changed.length?`<table class="data-table"><thead><tr><th>制造 / 元件参数</th><th>基线</th><th>当前</th><th>训练范围</th></tr></thead><tbody>${changed.map(([k,v])=>`<tr><td>${esc(pretty(state.schema.groups.flatMap(g=>g.fields).find(f=>f.key===k).label))}</td><td>${fmt(riskState.baselineValues[k])}</td><td>${fmt(v)}</td><td>${riskRange(k,v)}</td></tr>`).join('')}</tbody></table>`:'<p class="hint-inline">尚未修改参数，可先调整来料裕量、焊接或清洁记录。</p>'}<div class="notice">半合成留出组的任一异常 AUC 为 0.628。试算展示模型敏感性，不证明修改工艺能够降低真实故障率。</div><div class="analysis-foot"><span>${r?esc(r.device)+' · '+fmt(r.elapsed_ms)+' ms':'跨工艺网络检前分支'}</span><div class="actions"><button class="btn small" id="risk-save" ${r?'':'disabled'}>保存本次试算</button><a class="btn text" href="#risk-model">模型评价 →</a></div></div></div>`;}
async function computeRisk(establish=false){const values=riskValues();if(!values){markRiskStale('参数不完整，下方为上次结果');$('#risk-error').innerHTML='<div class="notice warn">请补齐全部 36 项制造参数，再运行试算；无需检测结果。</div>';return;}
 const seq=++riskState.seq;$('#risk-error').innerHTML='';if($('#risk-calculating'))$('#risk-calculating').innerHTML='<span class="spinner"></span>正在重算';
 try{const r=await post('/api/risk/predict',{values});if(seq!==riskState.seq||state.page!=='risk')return;if(establish||!riskState.baseline){riskState.baseline=r;riskState.baselineValues={...values};}riskState.current=r;$('#risk-result').innerHTML=riskResultHTML();$('#risk-result').classList.remove('stale-result');}catch(e){if(seq===riskState.seq&&state.page==='risk'){$('#risk-error').innerHTML=`<div class="alert-error">${esc(e.message)}</div>`;markRiskStale('试算失败，下方为上次结果');}}
}
function riskFormHTML(values){return `<form id="risk-form">${state.schema.groups.slice(0,4).map((g,i)=>`<details class="risk-input-section" ${i===3||!Object.keys(values).length?'open':''}><summary><span class="section-no">${String(i+1).padStart(2,'0')}</span> ${esc(g.name)} <small>${g.fields.length} 项</small></summary><div class="input-grid">${g.fields.map(f=>`<label class="field" title="${esc(f.key)}">${esc(pretty(f.label))}<input type="number" step="any" name="${esc(f.key)}" value="${values[f.key]===undefined?'':values[f.key]}" required><small class="training-range">训练观测范围 ${fmt(f.training_min)} ～ ${fmt(f.training_max)}</small></label>`).join('')}</div></details>`).join('')}<div id="risk-error"></div><div class="input-actions"><button class="btn" id="risk-reset" type="button">恢复基线参数</button><button class="btn primary" type="submit">计算当前风险</button></div></form>`;}
async function loadRiskSource(sid){clearTimeout(riskState.timer);riskState.seq++;const loadSeq=riskState.seq;markRiskStale('正在读取新基线，下方为上次结果');const r=await api(($('#risk-source-type').value==='capture'?'/api/risk/capture?sample_id=':'/api/risk/record/')+encodeURIComponent(sid));if(loadSeq!==riskState.seq||state.page!=='risk')return;riskState.source=r;resetRule();riskState.baseline=null;riskState.current=null;riskState.baselineValues={...r.values};$('#risk-fields').innerHTML=riskFormHTML(r.values);$('#risk-source-note').textContent=`${r.sample_id} · ${r.batch_id} · ${originName(r.origin)}；仅提取 36 项制造数据。修改只用于试算，不覆盖原记录。`;$('#risk-result').innerHTML=riskResultHTML();await computeRisk(true);}
async function riskPage(){riskState.seq++;
 const useCapture=state.schema.workspace_mode==='enterprise'||riskFromCapture;
 riskFromCapture=false;
 const originalId=useCapture?captureState.detail?.sample_id:state.selected;$('#app').innerHTML=heading('PRE-INSPECTION / PARAMETER STUDY','检测前风险试算','在出厂检测前，利用元件与制造记录预测可能的故障；对比参数修改前后的模型概率。',`<a class="btn" href="#workbench">检测后根因分析 ${icon('arrow',14)}</a>`)+`<div class="risk-banner"><div>${icon('process',20)} <b>36 项制造与元件数据</b><span>→</span>${icon('chip',20)} <b>制造风险模型</b><span>→</span><b>计量 / 通信 / 显示风险</b></div><span class="tag">不使用出厂检测结果</span></div><div class="risk-layout"><section class="panel"><div class="panel-head"><h2>参数试算台</h2><label class="hint-inline"><input type="checkbox" id="risk-auto" checked> 修改后自动重算</label></div><div class="panel-body"><form class="risk-source" id="risk-load-form">${capSelect("来源","source",[["records","检测工作台"],["capture","采集档案"]],useCapture?"capture":"records").replace("<select ","<select id=\"risk-source-type\" ")}<label class="field">读取已有电表的制造记录<input id="risk-source-id" value="${esc(originalId||'')}" placeholder="电表编号" required></label><button class="btn" type="submit">加载为基线</button><button class="btn text" id="risk-blank" type="button">空白录入</button></form><p class="notice" id="risk-source-note" style="margin:12px 0 19px">正在读取制造记录…</p>${ruleEditor()}<div id="risk-fields"></div></div></section><section class="panel risk-sticky" id="risk-result"><div class="loading">正在计算基线风险…</div></section></div>`;if(originalId){try{await loadRiskSource(originalId);}catch(e){blankRisk();toast(e.message);}}else blankRisk();}
async function riskModelPage(){const m=await api('/api/risk/model');$('#app').innerHTML=heading('PRE-INSPECTION MODEL','检测前预测模型评价','制造数据能提供多少预测信息，以留出测试结果为准。',`<a class="btn primary" href="#risk">返回参数试算</a>`)+`<section class="panel"><div class="panel-head"><h2>跨工艺网络检前分支 · 三种子集成</h2><span class="tag neutral">仅制造输入</span></div><div class="panel-body"><div class="notice" style="margin:0 0 20px">训练、验证、测试分别为 10000、2500、2500 台。36 项制造输入与两项计量派生量进入检前分支。三个种子的联合概率平均后独立温度缩放，再计算各分项。</div><table class="data-table"><thead><tr><th>预测目标</th><th>测试异常数</th><th>ROC AUC</th><th>前 20% 捕获数</th><th>Brier ↓</th><th>训练频率常数 Brier ↓</th></tr></thead><tbody>${m.metrics.filter(r=>r.cohort==="test").map(r=>`<tr><td>${riskLabel(r.event)}</td><td>${r.events} / ${r.n}</td><td>${Number(r.auc).toFixed(3)}</td><td>${r.top_fifth_events}</td><td>${Number(r.brier).toFixed(4)}</td><td>${Number(r.constant_brier).toFixed(4)}</td></tr>`).join('')}</tbody></table><div class="notice warn">固定预算按各目标独立排序。2,500 台测试表中，任一异常最高的 500 台捕获 217/662 台。其余产品仍需完成规定首检，严禁以试算结果决定放行。</div><div class="mini-heading">怎样解释参数变化？</div><p style="font-size:12px;color:var(--muted)">手动改动输入后，模型重新计算概率。变化可能来自数据相关性、有限样本拟合或外推，不能直接解释为“改这个参数会改善质量”。字段超出训练范围时系统会提示；不会额外添加人为规则来放大概率变化。</p><div class="notice">设备反馈约束的半合成样本。样本异常比例不可作为企业真实不良率。</div></div></section>`;}
document.addEventListener('input',e=>{if(!e.target.closest('#risk-form')||!e.target.matches('input'))return;riskState.seq++;clearTimeout(riskState.timer);markRiskStale();if($('#risk-auto')?.checked)riskState.timer=setTimeout(()=>computeRisk(),650);else if($('#risk-calculating'))$('#risk-calculating').textContent='参数已修改，等待重新计算';});
document.addEventListener('submit',async e=>{try{if(e.target.id==='risk-form'){e.preventDefault();clearTimeout(riskState.timer);await computeRisk();}if(e.target.id==='risk-load-form'){e.preventDefault();await loadRiskSource($('#risk-source-id').value.trim());}}catch(ex){toast(ex.message);}});
document.addEventListener('click',async e=>{try{if(e.target.closest('#risk-reset')){clearTimeout(riskState.timer);riskState.seq++;if(!riskState.baselineValues)return;$('#risk-fields').innerHTML=riskFormHTML(riskState.baselineValues);riskState.current=riskState.baseline;$('#risk-result').innerHTML=riskResultHTML();$('#risk-result').classList.remove('stale-result');toast('已恢复基线参数');}if(e.target.closest('#risk-blank')){resetRule();clearTimeout(riskState.timer);riskState={source:null,baselineValues:null,baseline:null,current:null,seq:riskState.seq+1,timer:null};$('#risk-fields').innerHTML=riskFormHTML({});$('#risk-source-note').textContent='新制造参数试算：无需录入检测值。首次完整计算建立比较基线，后续修改与该基线对比。';$('#risk-result').innerHTML=riskResultHTML();}}catch(ex){toast(ex.message);}});

document.addEventListener('click',async e=>{const btn=e.target.closest('#risk-save');if(!btn||btn.disabled)return;btn.disabled=true;try{const current=riskValues();if(!current||!riskState.baselineValues)throw Error('请先完成有效试算');const rule=readRule();if(rule?.invalid)throw Error('请补齐规程依据及有效上下限，或选择不启用');
 const r=await post('/api/risk/scenario',{sample_id:riskState.source?.sample_id||null,source:riskState.source?.source||'records',revision:riskState.source?.revision,name:$('#risk-name').value,rule,baseline:riskState.baselineValues,current});
 if(btn.isConnected&&!$('#risk-result').classList.contains('stale-result')&&JSON.stringify(readRule())===JSON.stringify(rule))$('#risk-calculating').textContent='已保存 SC-'+r.id;
 toast('试算 SC-'+r.id+' 已保存，可在推理记录中导出');}catch(ex){toast(ex.message);}finally{if(!$('#risk-result')?.classList.contains('stale-result'))btn.disabled=false;}});

function blankRisk(){resetRule();riskState={source:null,baselineValues:null,baseline:null,current:null,seq:riskState.seq+1,timer:null};$('#risk-fields').innerHTML=riskFormHTML({});$('#risk-source-note').textContent='当前没有选定电表。可加载已有模型记录，或填写参数进行情景试算；企业实测请在企业数据采集中登记，缺项也可以保存。';$('#risk-result').innerHTML=riskResultHTML();}

let riskFromCapture=false;
document.addEventListener('change',e=>{
 if(e.target.id==='risk-source-type'){
    $('#risk-source-id').value='';
    blankRisk();
 }
});
const mfgFields=()=>state.schema.groups.slice(0,4).flatMap(g=>g.fields);
function ruleEditor(){
 return `<div class="scenario-meta">
 <label class="field">试算方案名称<input id="risk-name" maxlength="60" placeholder="例如 方案一 · 仅调整来料裕量"></label>
 <details><summary>选填 · 按工艺规程单独核查一项参数</summary>
 <p class="hint-inline">仅适用于本次试算。上下限与输入同单位，请以企业批准的规程为准。未填时不作工艺判定。</p>
 <form id="rule-form" class="input-grid">
 ${capSelect('核查参数','field',[['','不启用'],...mfgFields().map(f=>[f.key,f.label])])}
 ${capField('规程编号 / 版本','reference','','maxlength="100"')}
 ${capField('下限','lower','','type="number" step="any"')}
 ${capField('上限','upper','','type="number" step="any"')}</form></details></div>`;
}
function resetRule(){$('#rule-form')?.reset();if($('#risk-name'))$('#risk-name').value='';}
function readRule(){
 const form=$('#rule-form');if(!form)return null;
 const r=Object.fromEntries(new FormData(form));
 if(!r.field)return null;
 if(!r.reference.trim()||r.lower===''||r.upper===''||Number(r.lower)>Number(r.upper))return {invalid:true};
 return r;
}
function ruleStatus(values){
 const r=readRule();if(!r)return '';
 if(r.invalid||values[r.field]===undefined)return '<div class="notice warn">规程暂未核算，请补齐参数、上下限及依据。</div>';
 const out=values[r.field]<Number(r.lower)||values[r.field]>Number(r.upper);
 return `<div class="notice ${out?'warn':''}"><b>${out?'工艺越界 · 请单独复核':'处于所填规程范围'}</b> · ${esc(r.reference)}<br>${esc(mfgFields().find(f=>f.key===r.field).label)}　${fmt(values[r.field])}，范围 ${esc(r.lower)} ～ ${esc(r.upper)}。该核查独立于模型概率。</div>`;
}
function riskRange(k,v){
 const f=mfgFields().find(f=>f.key===k);
 return fmt(f.training_min)+' ～ '+fmt(f.training_max)+(v<f.training_min||v>f.training_max?' · 外推':'');
}
function riskExplanation(changed,r){
 if(!r||!changed.length)return '';
 const delta=r.risks.map((v,i)=>Math.abs(v.probability-riskState.baseline.risks[i].probability)*100);
 const largest=Math.max(...delta);
 const speed=changed.some(([k])=>k==='conveyor_scenario_cm_min');
 return '<div class="notice"><b>四项风险中变化最大的一项为'+esc(r.risks[delta.indexOf(largest)].name)+'</b>，绝对变化 '+Number(largest.toPrecision(3))+' 个百分点。'+
 (largest<.1?'本组修改下模型响应较小，仍须独立核对工艺限值。':'')+
 (speed?'这里只改变链速输入，未按新速度重选设备记录或重算过板窗口。':'')+'</div>';
}
document.addEventListener('input',e=>{
 if(e.target.closest('#rule-form,#risk-form,#risk-name')){
  if($('#rule-status'))$('#rule-status').innerHTML=ruleStatus(riskValues()||{});
  if($('#risk-calculating')?.textContent.startsWith('已保存'))$('#risk-calculating').textContent='已修改 · 待保存';
 }
});
document.addEventListener('click',e=>{
 if(e.target.closest('#cap-scenario')){riskFromCapture=true;location.hash='risk';}
});
