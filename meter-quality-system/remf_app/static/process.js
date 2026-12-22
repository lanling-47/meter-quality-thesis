'use strict';
const zoneKeys={upper_sp:'上层 SP',upper_pv:'上层 PV',lower_sp:'下层 SP',lower_pv:'下层 PV'};
const probeKeys={rise_25_150_s:'25–150℃ 升温 / s',soak_100_180_s:'100–180℃ / s',reflow_217_s:'≥217℃ / s',peak_degC:'峰值 / ℃'};
let boardFile=null, probeMarks={}, reports=[];
function processInputs(fields,n,heading,values=null){
 return '<div class="cap-table-scroll"><table class="data-table process-table"><thead><tr><th>'+heading+'</th>'+Object.values(fields).map(k=>'<th>'+k+'</th>').join('')+'</tr></thead><tbody>'+
 Array.from({length:n},(_,i)=>'<tr><td>'+(i+1)+'</td>'+Object.entries(fields).map(([k,title])=>'<td>'+(values?(values[i][k]??'—'):
 '<input type="number" step="any" aria-label="'+heading+(i+1)+' '+title+'" name="'+k+i+'" placeholder="—">')+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';
}
function processForm(){
 return '<section class="panel profile-panel"><div class="panel-head"><h2>十温区与随板测温</h2><small>独立试验记录 · 不映射至单台电表</small></div><div class="panel-body">'+
 '<details id="new-run"><summary>新增配方、监控读数或测试板报告</summary><form id="profile-run"><div class="input-grid">'+
 capField('记录人','operator','','required')+capField('配方版本','recipe','','required')+capField('原始依据 / 报告编号','source_ref','','required')+
 capField('设备编号','device_id')+capField('轨道','lane_id')+capField('测试板 / 试验编号','board_id')+capField('测温时间（北京时间）','observed_at','','type="datetime-local" step="1"')+
 capField('实测链速（cm/min，未知留空）','speed_cm_min','','type="number" step="any"')+capField('备注 / 更正依据','notes')+
 '</div><h3>温区记录 · ℃</h3><p class="hint-inline">SP 为设定值，PV 为设备显示值。缺测留空，禁止用设定值代替反馈。</p>'+
 processInputs(zoneKeys,10,'温区')+'<h3>随板测试仪 · 分段统计</h3>'+processInputs(probeKeys,6,'探头')+
 '<p class="hint-inline">可上传已获授权的脱敏布点图，选择探头编号后点击图片标注位置。原图随设备资料导出。</p>'+
 '<div class="actions"><input type="file" aria-label="测试板布点图" accept="image/png,image/jpeg" id="board-file"><select id="probe-number" aria-label="探头编号">'+[1,2,3,4,5,6].map(n=>'<option value="'+n+'">探头 '+n+'</option>').join('')+
 '</select><button type="button" class="btn small" id="clear-marks">清空标记</button></div><div id="new-board"></div><button class="btn primary" type="submit">保存独立试验</button></form></details>'+
 (reports.length?'<div class="actions run-select"><label for="process-id">最近 50 次试验</label><select id="process-id">'+reports.map(r=>'<option value="'+r.id+'">#'+r.id+' · '+esc(r.recipe)+' · '+esc(r.board_id||r.device_id||'无板号')+'</option>').join('')+'</select></div><div id="run-view">'+processView(reports[0])+'</div>':'<p class="hint-inline">暂无独立试验。已有四路设备反馈仍从下方单独导入。</p>')+'</div></section>';
}
function boardView(src,marks,edit=false){
 return '<div class="probe-photo '+(edit?'editable':'')+'"><img alt="测试板布点" src="'+esc(src)+'">'+Object.entries(marks).map(([k,[x,y]])=>'<span style="left:'+x*100+'%;top:'+y*100+'%">'+esc(k)+'</span>').join('')+'</div>';
}
function zoneChart(rows){
 const colors=['#177c72','#df853a','#365a93','#8b648e'];
 const nums=rows.flatMap(r=>Object.values(r)).filter(v=>v!==null);
 if(!nums.length)return '';
 const low=Math.floor(Math.min(...nums)/10)*10-5,high=Math.ceil(Math.max(...nums)/10)*10+5;
 const X=i=>55+i*72,Y=v=>166-(v-low)/(high-low)*144;
 let svg='<svg role="img" aria-label="温区设定与设备显示温度对比" viewBox="0 0 752 225" class="zone-chart">';
 for(let i=0;i<=4;i++){
   const v=low+(high-low)*i/4;
   svg+='<path d="M46 '+Y(v)+'H726" stroke="#e0ebe8"/><text x="3" y="'+(Y(v)+4)+'">'+fmt(v)+'</text>';
 }
 rows.forEach((_,i)=>svg+='<text x="'+(X(i)-6)+'" y="186">'+(i+1)+' 区</text>');
 Object.keys(zoneKeys).forEach((k,j)=>{
   svg+='<text x="'+(55+j*174)+'" y="216" style="fill:'+colors[j]+'">● '+zoneKeys[k]+(rows.some(row=>row[k]!==null)?' / ℃':' · 无读数')+'</text>';
   rows.forEach((r,i)=>{
     if(r[k]===null)return;
     if(i&&rows[i-1][k]!==null)svg+='<line x1="'+X(i-1)+'" x2="'+X(i)+'" y1="'+Y(rows[i-1][k])+'" y2="'+Y(r[k])+'" stroke="'+colors[j]+'" stroke-width="2" '+(j>=2?'stroke-dasharray="5 4"':'')+'/>';
     svg+='<circle cx="'+X(i)+'" cy="'+Y(r[k])+'" r="'+(j>=2?2.5:4)+'" fill="'+colors[j]+'"><title>'+zoneKeys[k]+' '+r[k]+'℃</title></circle>';
   });
 });
 return svg+'</svg>';
}
function processView(r){
 const peaks=r.probes.map(p=>p.peak_degC).filter(v=>v!==null);
 return '<p class="notice">'+esc([r.device_id||'设备待核对',r.lane_id||'轨道待核对',r.observed_at||'时间待核对',r.speed_cm_min==null?'链速待核对':r.speed_cm_min+' cm/min',r.source_ref,r.operator,r.notes].filter(Boolean).join(' · '))+'</p>'+
 zoneChart(r.zones)+'<details><summary>查看温区原值（℃）</summary>'+processInputs(zoneKeys,10,'温区',r.zones)+'</details>'+
 (peaks.length?'<p class="hint-inline">已登记 '+peaks.length+' 路峰值，范围 '+Math.min(...peaks)+' 至 '+Math.max(...peaks)+' ℃。探头共用一次试验，不折算电表不良率。</p>':'')+
 processInputs(probeKeys,6,'探头',r.probes)+(r.image_sha256?boardView('/api/telemetry/process/'+r.id+'/board',r.marks):'');
}
document.addEventListener('change',e=>{
 if(e.target.id==='process-id')$('#run-view').innerHTML=processView(reports.find(r=>r.id===Number(e.target.value)));
 if(e.target.id==='board-file'){
  const file=e.target.files[0];probeMarks={};$('#new-board').innerHTML='';
  if(boardFile)URL.revokeObjectURL(boardFile);
  if(!file)return;
  if(file.size>5*1024*1024||!['image/png','image/jpeg'].includes(file.type)){e.target.value='';toast('请选择不超过 5 MB 的 JPEG 或 PNG 文件');return;}
  boardFile=URL.createObjectURL(file);$('#new-board').innerHTML=boardView(boardFile,{},true);
 }
});
document.addEventListener('click',e=>{
 if(e.target.closest('#clear-marks')){probeMarks={};if($('#board-file').files.length)$('#new-board').innerHTML=boardView(boardFile,{},true);}
 const photo=e.target.closest('.probe-photo.editable');if(!photo)return;
 const rect=photo.getBoundingClientRect(),n=Number($('#probe-number').value);
 probeMarks[n]=[(e.clientX-rect.x)/rect.width,(e.clientY-rect.y)/rect.height];
 $('#new-board').innerHTML=boardView(boardFile,probeMarks,true);$('#probe-number').value=n%6+1;
});
document.addEventListener('submit',async e=>{
 if(e.target.id!=='profile-run')return;
 e.preventDefault();
 const form=e.target,fd=new FormData(form),btn=form.querySelector('[type=submit]');
 btn.disabled=true;form.dataset.saving='1';
 try{
  const report={origin:state.schema.workspace_mode==='demo'?'synthetic':'enterprise',marks:$('#board-file').files.length?probeMarks:{}};
  for(const k of ['operator','recipe','source_ref','device_id','lane_id','board_id','observed_at','speed_cm_min','notes'])report[k]=fd.get(k);
  const rows=(keys,n)=>Array.from({length:n},(_,i)=>Object.fromEntries(Object.keys(keys).map(k=>[k,fd.get(k+i)])));
  report.zones=rows(zoneKeys,10);report.probes=rows(probeKeys,6);
  const data=new FormData();data.append('report',JSON.stringify(report));
  if($('#board-file').files.length)data.append('image',$('#board-file').files[0]);
  const saved=await api('/api/telemetry/process',{method:'POST',body:data});
  delete form.dataset.dirty;
  await telemetryPage();toast('试验 #'+saved.id+' 已保存，未修改电表履历。');
 }catch(ex){toast(ex.message);}finally{delete form.dataset.saving;btn.disabled=false;}
});
