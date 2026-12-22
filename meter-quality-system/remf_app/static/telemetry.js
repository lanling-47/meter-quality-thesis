'use strict';
let telemetryState={list:null,detail:null};
const telemetryFlags={invalid_time:'时间无效',future_time:'时间晚于当前',timezone_assumed_Asia_Shanghai:'无时区，按北京时间',source_time_backwards:'原行序时间倒退',conflicting_timestamp:'同秒不同读数',repeated_timestamp:'重复时间与读数'};
const telemetryFlagName=f=>telemetryFlags[f]||(f.startsWith('missing_')?'缺测 '+f.slice(8):f.startsWith('invalid_')?'无效 '+f.slice(8):f);
function telemetryError(error){const box=$('#telemetry-error');if(box){box.textContent=error.message;box.hidden=false;}else toast(error.message);}

async function telemetryPage(){
 if(boardFile){URL.revokeObjectURL(boardFile);boardFile=null;}probeMarks={};
 reports=await api('/api/telemetry/process');
 telemetryState.list=await api('/api/telemetry/uploads');
 if(state.page!=='telemetry')return;
 const origin=state.schema?.workspace_mode==='demo'?'synthetic':'enterprise';
 $('#app').innerHTML=heading('DEVICE TELEMETRY / 设备观测','回流焊设备采集','按原文件保存四测点温度与时间。不具备单板身份时，先建立设备资料档案。',`<a class="btn" href="#capture">返回产品采集</a><a class="btn" href="/api/telemetry/export">导出设备采集包</a>`)+
 `<div id="telemetry-error" class="alert-error" hidden></div><div class="notice">${esc(telemetryState.list.scope)} 当前${origin==='synthetic'?'模拟演示':'企业资料'}工作区。单位、测量对象和设备身份可以标为待核对。</div>
 ${processForm()}<section class="panel"><div class="panel-head"><h2>四路设备反馈 · 归档与质量预览</h2><small>原值保留 · 不补缺测 · 不自动关联产品</small></div><div class="panel-body"><form id="telemetry-upload">
 <div class="input-grid">${capField('归档记录人','operator','','required')}${capField('设备编号（未知可留空）','device_id')}${capField('产线','line_id')}${capField('轨道 / 通道','lane_id')}
 ${capSelect('温度单位','unit',[['unverified','单位待核对'],['degC','已确认摄氏度']],'unverified')}${capSelect('测量对象','sensor_object',[['unknown','尚未确认'],['fixed_environment','固定测点热环境'],['equipment_feedback','设备反馈测温'],['board_thermocouple','随板热电偶']])}
 ${capField('工作表名（默认 SQL Results 或唯一工作表）','sheet')}${capField('布局图 / 配方依据','layout_ref')}${capField('更正旧文件编号（可选）','supersedes','','type="number" min="1"')}
 <label class="field">四测点原文件（.xlsx / UTF-8 .csv，最大 30 MB）<input type="file" name="file" accept=".xlsx,.csv" required></label></div>
 <p class="hint-inline">支持表头 SJ、测试点1至4，或 observed_at、point_1至4。附加列、原始行号和原文件均保存。无时区时间按北京时间解析并标记。</p><button class="btn primary">归档并生成质量预览</button></form></div></section>
 <section class="panel" style="margin-top:22px"><div class="panel-head"><h2>设备文件 · ${telemetryState.list.total} 份</h2><small>最近 100 份</small></div><div class="panel-body">${telemetryState.list.items.map(x=>`<div class="kv"><span><b>#${x.id} ${esc(x.name)}</b><br><small>${esc(x.metadata.device_id||'设备待核对')} · ${esc(x.status)} · ${x.audit.rows||0} 行</small></span><button class="btn" data-telemetry-detail="${x.id}">查看质量与原行</button></div>`).join('')||'<p>尚无设备温度文件。</p>'}</div></section>
 <div id="telemetry-detail">${telemetryState.detail?telemetryDetailHTML(telemetryState.detail):''}</div>`;
}

function telemetryDetailHTML(item){const a=item.audit;const p=item.metadata;return `<section class="panel" style="margin-top:22px"><div class="panel-head"><h2>文件 #${item.id} · ${esc(item.name)}</h2><a class="btn" href="/api/telemetry/upload/${item.id}/original">下载原始文件</a></div><div class="panel-body">
 <p class="hint-inline">${esc(item.status)} · ${esc(item.created)} · ${esc(item.operator)}<br>SHA-256 ${esc(item.sha256)}</p>
 <p class="notice">待核对字段 ${esc((a.unverified_metadata||[]).join('、')||'已填写')}。填写身份信息不等同于已核验产品关联，当前始终为未配对设备观测。</p>
 ${a.error?`<div class="alert-error">${esc(a.error)}。原件已保存，可修正后重新上传并引用本文件编号。</div>`:`<div class="cap-table-scroll"><table class="data-table"><thead><tr><th>记录行</th><th>有记录日期</th><th>缺测 / 无效数值行</th><th>原行序时间倒退</th><th>同秒不同读数组</th><th>排序后间隔中位数</th></tr></thead><tbody><tr><td>${a.rows}</td><td>${a.date_count}</td><td>${a.missing_any_rows}</td><td>${a.source_time_backwards}</td><td>${a.conflicting_time_groups}</td><td>${a.median_sorted_interval_seconds??'—'} 秒</td></tr></tbody></table></div>
 <p class="hint-inline">${esc(a.start||'时间待核对')} 至 ${esc(a.end||'时间待核对')}。${esc(a.note)}</p>
 <div class="cap-table-scroll"><table class="data-table"><thead><tr><th>测点</th><th>有效数值</th><th>缺测</th><th>非法数值</th><th>最小 / 中位 / 最大</th></tr></thead><tbody>${Object.entries(a.channels||{}).map(([key,v])=>`<tr><td>${esc(key)}</td><td>${v.valid_count}</td><td>${v.missing_count}</td><td>${v.invalid_count}</td><td>${v.minimum??'—'} / ${v.median??'—'} / ${v.maximum??'—'} ${p.unit==='degC'?'℃':'（单位待核对）'}</td></tr>`).join('')}</tbody></table></div>
 ${item.status==='staged'?`<button class="btn primary" data-telemetry-commit="${item.id}">确认作为设备观测归档</button>`:''}
 <h3 style="margin-top:20px">原始行序预览 · 第 ${item.page} 页</h3><div class="cap-table-scroll"><table class="data-table"><thead><tr><th>原表行</th><th>解析时间</th><th>测点1</th><th>测点2</th><th>测点3</th><th>测点4</th><th>质量标志</th></tr></thead><tbody>${item.preview.map(r=>`<tr><td>${r.source_row}</td><td>${esc(r.observed_at||'无效时间')}</td>${[1,2,3,4].map(k=>`<td>${r['point_'+k]??'—'}</td>`).join('')}<td>${esc(r.flags.map(telemetryFlagName).join('、')||'未见上述问题')}</td></tr>`).join('')}</tbody></table></div><div class="actions"><button class="btn" data-telemetry-page="${Math.max(1,item.page-1)}" ${item.page<=1?'disabled':''}>上一页</button><button class="btn" data-telemetry-page="${item.page+1}" ${item.page*50>=a.rows?'disabled':''}>下一页</button></div>`}
 <p class="hint-inline">设备资料和产品履历分别导出。实际设备观测须先核实过板时刻和表号关联。未完成配对时不会自动填入36项制造快照。</p></div></section>`;}

document.addEventListener('submit',async e=>{if(e.target.id!=='telemetry-upload')return;e.preventDefault();if(!mayLeaveEditor())return;const button=e.target.querySelector('button');button.disabled=true;button.textContent='正在解析，请等待…';try{const form=new FormData(e.target);form.set('origin',state.schema?.workspace_mode==='demo'?'synthetic':'enterprise');telemetryState.detail=await api('/api/telemetry/upload',{method:'POST',body:form});await telemetryPage();$('#telemetry-detail').scrollIntoView({block:'start'});}catch(error){telemetryError(error);}finally{if(button.isConnected){button.disabled=false;button.textContent='归档并生成质量预览';}}});
document.addEventListener('click',async e=>{try{const detail=e.target.closest('[data-telemetry-detail]');const commit=e.target.closest('[data-telemetry-commit]');const page=e.target.closest('[data-telemetry-page]');if(detail){telemetryState.detail=await api('/api/telemetry/upload/'+detail.dataset.telemetryDetail);$('#telemetry-detail').innerHTML=telemetryDetailHTML(telemetryState.detail);$('#telemetry-detail').scrollIntoView({block:'start'});}if(commit){if(!mayLeaveEditor())return;commit.disabled=true;await post('/api/telemetry/upload/'+commit.dataset.telemetryCommit+'/commit',{});telemetryState.detail=await api('/api/telemetry/upload/'+commit.dataset.telemetryCommit);await telemetryPage();toast('设备观测已归档，产品履历未变更');}if(page){telemetryState.detail=await api('/api/telemetry/upload/'+telemetryState.detail.id+'?page='+page.dataset.telemetryPage);$('#telemetry-detail').innerHTML=telemetryDetailHTML(telemetryState.detail);}}catch(error){telemetryError(error);}});
