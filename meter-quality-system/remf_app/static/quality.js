'use strict';
const workQueue={source:'',batch:'',filter_by:'priority',page:1,seq:0};
function unitPreview(u){
  if(!u.unit_count)return '';
  return '<div class="notice warn"><b>请核对 '+fmt(u.unit_count)+' 个百分比单元格</b> · 最多展示 10 项。误差换算为百分点，比例保留 0～1。<br>'+
    u.unit_examples.map(e=>esc(e.row+' · '+e.label+'　Excel 底数 '+e.raw+' → '+e.parsed+' '+e.unit)).join('<br>')+'</div>';
}
function reviewCallout(result){
  const ref=result.review_baseline;
  if(!ref||ref.probabilities?.length!==state.schema.causes.length||(!result.candidates&&result.probabilities?.length!==state.schema.causes.length))return '<div class="notice warn">本记录没有独立复核结果，请人工核查。</div>';
  const top=ps=>ps.map((v,i)=>({...state.schema.causes[i],probability:v})).sort((a,b)=>b.probability-a.probability)[0];
  const a=result.candidates?.[0]||top(result.probabilities), b=top(ref.probabilities);
  if(a.code===b.code)return '<div class="notice">两个模型首位一致 · 仍须核对实物与复测证据，不能据此确认原因或放行。</div>';
  return '<section class="review-warning" role="status"><h3>首位分歧 · 优先人工复核</h3><div class="review-pair">'+
    [a,b].map((c,i)=>'<div><small>'+['主模型 · 制造与首检','独立复核 · 仅首检 LightGBM'][i]+'</small><b>'+esc(c.name)+'　'+pct(c.probability)+'%</b><p>'+esc(c.check)+'</p></div>').join('')+
    '</div><small>两组分数分别计算。请记录核查动作及复测值，若未定位请扩大排查。</small></section>';
}
function domainRate(d,total){
  return '<b>'+d.failed+' / '+d.valid+'</b>　'+(d.valid?(100*d.failed/d.valid).toFixed(1)+'%':'—')+
     '<span class="subtext">未判定 '+(total-d.valid)+' 台</span>';
}
async function qualityPage(){
  const seq=++workQueue.seq;
  const demo=state.schema.workspace_mode==='demo',ent=state.schema.workspace_mode==='enterprise';
  const source=workQueue.source||(ent?'capture':'records');
  const origin=demo?'synthetic':ent?'enterprise':workQueue.origin||(source==='capture'?'enterprise':'synthetic');
  const opts={source,origin,batch:workQueue.batch,filter_by:workQueue.filter_by,page:workQueue.page};
  const data=await api('/api/quality?'+new URLSearchParams(opts));
  if(seq!==workQueue.seq||state.page!=='quality')return;
  const c=data.counts;
  const filters=[['priority','优先处理'],['disagreement','首位分歧'],['pending','待首检'],['all','全部电表']];
  if(source==='capture')filters.push(['retest','待复测'],['incomplete','待补录 / 判定'],['closed','已结案']);
  $('#app').innerHTML=heading('BATCH REVIEW / 首检分层','批次质量与复核','同一表号只统计一次。按来源、生产批次与首检规程分别计算，复测不会改写首检。',
    '<a class="btn" href="#'+(source==='capture'?'capture':'workbench')+'">返回单台档案</a>')+
  '<form id="quality-search" class="panel quality-tools">'+
    capSelect('档案范围','source',[['capture','采集档案'],['records',ent?'旧版模型记录':'检测工作台']],source)+
    (ent||demo?'<b>'+originName(origin)+'</b>':capSelect('数据来源','origin',[['synthetic','模拟样本'],['enterprise','企业录入']],origin))+
    capField('精确批次','batch',opts.batch,'placeholder="留空查看所有批次"')+
    capSelect('待办筛选','filter_by',filters,opts.filter_by)+'<button class="btn primary">查询</button></form>'+
  '<div class="stats">'+[['在册电表',c.total,'已登记首检 '+c.inspected+' 台'],['首检异常',c.abnormal,'企业不合格或协议分项超限'],['分歧待核',c.disagreement,'仅计已推理且未结案记录'],[source==='capture'?'人工结案':'待首检',source==='capture'?c.closed:c.pending,source==='capture'?'结案不表示产品放行':'独立保留待检记录']].map(([n,v,t],i)=>
     '<div class="stat '+(i===2?'accent':'')+'"><div class="stat-label">'+n+'</div><div class="stat-number">'+fmt(v)+'<small>台</small></div><div class="stat-note">'+t+'</div></div>').join('')+'</div>'+
  '<section class="panel"><div class="panel-head"><h2>复核名单 · '+fmt(data.total)+' 台</h2><small>模型分歧优先 · 点击表号进入档案</small></div><div class="cap-table-scroll"><table class="data-table"><thead><tr><th>电表编号</th><th>生产批次</th><th>超限项目</th><th>跟进状态</th><th>模型意见</th></tr></thead><tbody>'+
  data.items.map(x=>'<tr><td><button class="btn text" data-quality-id="'+esc(x.sample_id)+'" data-source="'+source+'">'+esc(x.sample_id)+'</button></td><td>'+esc(x.batch||'未登记')+'</td><td>'+esc(x.domains.join(' / ')||'—')+'</td><td>'+esc(x.stage)+'</td><td>'+(x.disagreement?'<span class="tag bad">首位分歧</span>':'—')+'</td></tr>').join('')+
  '</tbody></table></div>'+(data.items.length?'':'<p class="empty-list">当前范围内暂无匹配的电表。</p>')+
  '<div class="pager"><span>第 '+data.page+' / '+data.pages+' 页</span><div class="actions"><button class="btn" data-queue="-1" '+(data.page<=1?'disabled':'')+'>上一页</button><button class="btn" data-queue="1" '+(data.page>=data.pages?'disabled':'')+'>下一页</button></div></div></section>'+
  '<section class="panel batch-matrix"><div class="panel-head"><h2>首检分项 · 超限台数 / 有效台数</h2><small>全批统计，不随待办筛选变化</small></div><p class="hint-inline">仅按 V7.3 计算。计量须齐备 10 项，通信和显示分别核算。缺测、协议不符或未核实项不进入对应分母。— 表示无有效值。</p><div class="cap-table-scroll"><table class="data-table"><thead><tr><th>批次</th><th>规程</th><th>在册</th><th>计量</th><th>通信</th><th>显示</th></tr></thead><tbody>'+
  data.batches.map(g=>'<tr><td>'+esc(g.batch||'未登记')+'</td><td>'+esc(g.protocol||'待核对')+'</td><td>'+g.total+'</td>'+Object.values(g.domains).map(d=>'<td>'+domainRate(d,g.total)+'</td>').join('')+'</tr>').join('')+'</tbody></table></div></section>';
}
document.addEventListener('submit',e=>{
  if(e.target.id!=='quality-search')return;
  e.preventDefault();
  const opts=Object.fromEntries(new FormData(e.target));
  if(opts.source==='records'&&['closed','incomplete','retest'].includes(opts.filter_by))opts.filter_by='priority';
  Object.assign(workQueue,opts,{page:1,batch:opts.batch.trim()});
  qualityPage().catch(ex=>toast(ex.message));
});
document.addEventListener('click',async e=>{
  const link=e.target.closest('[data-quality-id]'),pager=e.target.closest('[data-queue]');
  try{
    if(pager){workQueue.page+=Number(pager.dataset.queue);await qualityPage();}
    if(!link)return;
    const sid=link.dataset.qualityId;
    if(link.dataset.source==='capture'){
      const detail=await api(capURL(sid));
      if(state.page!=='quality')return;
      Object.assign(captureState,{detail,q:sid,page:1});
      location.hash='capture';
    }else{
      Object.assign(state,{selected:sid,q:sid,pageNo:1,origin:'all',status:'all',tab:'analysis'});
      location.hash='workbench';
    }
  }catch(ex){toast(ex.message);}
});
function runComparison(w){
  const first=w.first;
  if(!first.inspection_id)return '';
  const fields=captureState.schema.fields.filter(f=>f.stage==='first_inspection');
  const show=(run,f)=>run.values[f.key]===undefined?'—':fmt(run.values[f.key])+' '+esc(f.unit);
  return w.retests.map((run,i)=>'<details '+(i===0?'open':'')+'><summary>首检 '+esc(first.inspection_id)+' → 复测 '+esc(run.inspection_id)+' · '+esc(run.time||'时间待核对')+'</summary><p class="hint-inline">仅比较同规程、同项目有效值。缺项不会沿用首检值。规程 '+esc(first.protocol||'待核')+' → '+esc(run.protocol||'待核')+'</p><div class="cap-table-scroll"><table class="data-table"><thead><tr><th>项目</th><th>首检</th><th>复测</th><th>V7.3 复核</th></tr></thead><tbody>'+
    fields.map((f,j)=>{
      const domain=j<10?'计量':j===10?'通信':'显示';
      const a=first.values[f.key],b=run.values[f.key];
      let status='待核对规程';
      if(b===undefined)status='无有效复测';
      else if(first.protocol==='V7.3'&&run.protocol==='V7.3'&&!first.incompatible.includes(domain)&&!run.incompatible.includes(domain)){
        status=Math.abs(b)>f.limit?'复测超限':a===undefined?'首检缺项':Math.abs(a)>f.limit?'恢复至限内':'限内';
      }
      return '<tr><td>'+esc(f.label)+'</td><td>'+show(first,f)+'</td><td>'+show(run,f)+'</td><td><span class="tag '+(status==='复测超限'?'bad':status==='恢复至限内'?'':'neutral')+'">'+status+'</span></td></tr>';
    }).join('')+'</tbody></table></div></details>').join('');
}
function workflowHTML(d){
  const w=d.workflow;
  const diagnosis=d.predictions.find(p=>p.task==='diagnosis');
  return '<section class="cap-flow"><h3>跟进状态　<span class="tag '+(w.disagreement&&w.stage!=='已结案'?'bad':'neutral')+'">'+esc(w.stage)+'</span></h3>'+
    (w.stage==='已结案'?'<p class="notice">处置已人工结案，首检及历史模型意见保留在下方。</p>':w.stale?'<div class="notice warn">原推理的输入记录已更新或版本待核对，请重新分析。</div>':diagnosis?reviewCallout(diagnosis.output.result):'')+
    '<div class="actions">'+['manufacturing','first_inspection','repair','retest','confirmation','closure'].map(k=>'<button type="button" class="btn small" data-step="'+k+'">'+esc(captureState.schema.event_types[k])+'</button>').join('')+'</div>'+
    '<p class="hint-inline">按实际发生的事件登记。复测不覆盖首检，模型不会自动确认原因，人工结案不等同于出厂放行。</p>'+runComparison(w)+'</section>';
}

function capMeasureLabel(key){
  const f=captureState.schema.fields.find(f=>f.key===key);
  if(!f)return '参数编码';
  return f.label+(f.limit==null?'':' · V7.3 '+(f.unit==='%'?'±':'≤')+f.limit+f.unit);
}
function expandStageFields(){
  const stage=$('#cap-event').elements.event_type.value;
  const fields=captureState.schema.fields.filter(f=>f.stage===(stage==='retest'?'first_inspection':stage));
  if(!fields.length){toast('此阶段可使用自定义参数或直接记录动作及证据。');return;}
  const holder=$('#cap-measurements');
  for(const row of holder.querySelectorAll('.cap-measurement')){
    if(![...row.querySelectorAll('input')].some(i=>i.value))row.remove();
  }
  const existing=[...holder.querySelectorAll('[name=parameter]')].map(i=>i.value);
  for(const f of fields){
    if(!existing.includes(f.key))holder.insertAdjacentHTML('beforeend',measurementRow(f.key,{unit:f.unit}));
  }
}
function mayLeaveEditor(except){
  if(document.querySelector('form[data-saving]')){toast('保存中，请稍候再切换。');return false;}
  const dirty=[...document.querySelectorAll('form[data-dirty]')].filter(f=>f!==except);
  if(!dirty.length)return true;
  if(!confirm('当前记录尚未保存。确定放弃修改并继续？取消可返回继续填写。'))return false;
  return true;
}
document.addEventListener('input',e=>{
  const f=e.target.closest('#cap-profile,#cap-event,#cap-mapping,#inspection-form,#manual-form,#profile-run');
  if(f)f.dataset.dirty='1';
});
window.addEventListener('beforeunload',e=>{
  if(document.querySelector('form[data-dirty],form[data-saving]')){e.preventDefault();e.returnValue='';}
});

function issueDownload(p){
 if(!p.errors?.length)return '';
 return '<button type="button" data-error-export="'+(p.id?'capture':'demo')+'" class="btn small">导出本页 '+p.errors.length+' 条问题</button>';
}
document.addEventListener('click',e=>{
 const trigger=e.target.closest('[data-error-export]');if(!trigger)return;
 const p=trigger.dataset.errorExport==='capture'?captureState.upload:state.preview;
 const csvField=x=>'"'+String(x).replace(/^([\s]*[=+@-])/,"'$1").replaceAll('"','""')+'"';
 const lines=['位置,校验说明',...p.errors.map(x=>[x.row,x.message].map(csvField).join(','))];
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob(['\uFEFF'+lines.join('\r\n')],{type:'text/csv;charset=utf-8'}));
 a.download='导入校验问题.csv';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),5000);
});
