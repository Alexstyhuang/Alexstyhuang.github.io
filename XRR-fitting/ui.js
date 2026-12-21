const $=id=>document.getElementById(id),el=(tag,text)=>{let a=document.createElement(tag);if(text!=null)a.textContent=text;return a}
let worker,cfg,last,file,waiting,busy=false,prefix=''
function status(t,err=false){$('status').textContent=t;$('status').className=err?'error':''}
function task(data){
 if(!worker){
 worker=new Worker('worker.js')
 worker.onmessage=({data})=>{
 if(data.progress)return status(prefix+data.progress)
 if(data.error)waiting.reject(Error(data.error))
 else waiting.resolve(data.result)}
 worker.onerror=e=>waiting.reject(Error(e.message||'计算组件加载失败，请检查网络'))
 }
 return new Promise((resolve,reject)=>{waiting={resolve,reject};worker.postMessage(data)})
}
async function lock(fn){
 if(busy)return
 busy=true;$('panel').disabled=true;$('stop').disabled=false
 try{await fn()}catch(e){status(e.message,true);worker?.terminate();worker=null}
 finally{busy=false;$('panel').disabled=!cfg;$('stop').disabled=true;prefix='';if(!cfg){$('stop').disabled=false;$('stop').textContent='重新加载'}}
}
$('stop').onclick=()=>{if(!busy)return location.reload();worker?.terminate();worker=null;waiting.reject(Error('已停止计算'))}
function num(x){return Number.isFinite(x)?+x.toPrecision(7):'—'}
function field(box,label,obj,k,flags,flag,min=0,max=1e12){
 let l=el('label'),v=el('input')
 if(flags){let c=el('input');c.type='checkbox';c.checked=flags[flag];c.onchange=()=>flags[flag]=c.checked;c.setAttribute('aria-label','拟合'+label);l.append(c)}
 l.append(label);v.type='number';v.step='any';v.min=min;v.max=max;v.required=true;v.value=num(obj[k]);v.oninput=()=>{obj[k]=v.valueAsNumber;if(k==="t")drawStack()};l.append(v);box.append(l)
}
function drawFields(){
 const scan=$('scan');scan.replaceChildren()
 field(scan,'起始 2θ (°)',cfg.window,0,null,null,-180,180);field(scan,'截止 2θ (°)',cfg.window,1,null,null,-180,180)
 field(scan,'波长 (Å)',cfg,'lam',null,null,.001,99);field(scan,'系统误差比例',cfg,'sys',null,null,0,1)
 drawStack();$('layers').replaceChildren()
 ;[...cfg.layers,cfg.sub].forEach((l,i)=>{
 const sub=l===cfg.sub,d=el('div'),row=el('div'),select=el('select'),fields=el('div')
 row.className='row';d.className='layer';fields.className='fields'
 for(let name of Object.keys(last.materials))select.add(new Option(name,name))
 select.value=l.name;select.onchange=()=>{l.name=select.value;[l.rho,l.mass,l.nelec]=last.materials[l.name];drawFields()}
 row.append(sub?'衬底':'膜层 '+(i+1),select)
 if(!sub&&cfg.layers.length>1){let rm=el('button','移除');rm.onclick=()=>{cfg.layers.splice(i,1);drawFields();dirty()};row.append(rm)}
 if(!sub)field(fields,'厚度 (nm)',l,'t',l,'free_t',.2,2000)
 field(fields,'密度 (g/cm³)',l,'rho',sub?null:l,'free_rho',.001,100)
 field(fields,'粗糙度 σ (nm)',l,'sigma',sub?cfg:l,sub?'freeSub':'free_sigma',.02,5)
 if(l.name==='自定义'){field(fields,'摩尔质量',l,'mass',null,null,.01);field(fields,'电子数',l,'nelec',null,null,.01)}
 if(!sub){let b=el('input'),lab=el('label');b.type='checkbox';b.checked=l.grad;b.onchange=()=>{l.grad=b.checked;drawFields()};lab.append(b,'底部渐变');fields.append(lab)
 if(l.grad){field(fields,'底部比例',l,'gfac',l,'free_grad',.4,1.05);field(fields,'渐变厚度 (nm)',l,'gdep',l,'free_gdep',.15,1700)}}
 d.append(row,fields);$('layers').append(d)
 })
 $('add').disabled=cfg.layers.length>=3
 $('inst').replaceChildren()
 for(let [key,label,min,max] of [['S','强度 S',.001],['tf','全照射 2θ (°)',.2,1.6],['bg','本底'],['smear','角度展宽 (°)',0,.1],['offset','零点偏移 (°)',-.15,.15],['fpow','足印指数',.3,3],['tailA','漫散射幅度'],['tailn','漫散射指数',.5,6]])field($('inst'),label,cfg.inst,key,key==='tailn'?null:cfg.free,key,min,max)
 $('tail').checked=cfg.tail
}
function dirty(){status('设置已更改，当前图表仍为上次结果。请预览模型或开始拟合。')}
$('panel').oninput=e=>{if(e.target.type!=='file')dirty()}
$('tail').onchange=e=>cfg.tail=e.target.checked
$('add').onclick=()=>{if(cfg.layers.length<3)cfg.layers.push({...cfg.layers.at(-1),t:10});drawFields();dirty()}
function chart(r){
 const c=$('plot').getContext('2d');c.fillStyle='white';c.fillRect(0,0,1440,1300)
 function panel(x,y,top,h,title,axis,model,band){
 const x0=x[0],x1=x.at(-1),X=t=>124+1260*(t-x0)/(x1-x0)
 let lo=Infinity,hi=-Infinity
 for(let values of [y,model||[]])for(let v of values){lo=Math.min(lo,v);hi=Math.max(hi,v)}
 if(band){hi=Math.max(3,Math.abs(lo),hi);lo=-hi}
 let pad=(hi-lo||1)*.07;lo-=pad;hi+=pad
 const Y=t=>top+h-h*(t-lo)/(hi-lo)
 c.fillStyle='#213d53';c.textAlign='left';c.font='bold 28px Arial';c.fillText(title,28,top-23)
 c.font='24px Arial';c.textAlign='right';c.fillText(axis,1386,top-23)
 if(band){c.fillStyle='#d9f3ea';c.fillRect(124,Y(2),1260,Y(-2)-Y(2))}
 for(let i=0;i<=4;i++){let v=lo+i*(hi-lo)/4;c.fillStyle='#dbe4eb';c.fillRect(124,Y(v),1260,2);c.fillStyle='#415768';c.fillText(+v.toFixed(2),110,Y(v)+7,105)}
 c.textAlign='center'
 for(let i=0;i<=6;i++){let v=x0+(x1-x0)*i/6;c.fillText(+v.toFixed(3),X(v),top+h+33,108)}
 function line(values,color){c.beginPath();values.forEach((v,i)=>c.lineTo(X(x[i]),Y(v)));c.lineWidth=3;c.strokeStyle=color;c.stroke()}
 if(model){c.fillStyle='#167498';y.forEach((v,i)=>{c.beginPath();c.arc(X(x[i]),Y(v),3.8,0,Math.PI*2);c.fill()});line(model,'#d25c29')}
 else line(y,band?'#235c82':'#00796c')
 }
 let log=v=>Math.log10(Math.max(v,1e-9))
 panel(r.x,r.y.map(log),68,474,'反射曲线 · log₁₀(counts)','2θ (°)',r.model.map(log))
 panel(r.x,r.resid,666,218,'标准化残差 · ±2σ','2θ (°)',null,true)
 panel(r.z,r.sld,1005,235,'SLD · 10⁻⁶ Å⁻²','深度 (nm)')
}
function render(r){
 last=r;cfg=structuredClone(r.cfg);drawFields();chart(r)
 $('name').textContent=file?.name||'SiO₂ / Si · 合成示例'
 $('info').textContent=r.info+' · FFT 初值 '+num(r.est)+' nm'
 $('meta').textContent=r.meta;$('summary').textContent=r.params?'约化 χ² = '+num(r.chi)+'　'+r.cfg.layers.map(l=>num(l.t)+' nm').join(' / '):'模型预览'
 $('source').textContent=r.x.length+' 个有效点'
 $('warnings').textContent=(r.warnings||[]).join('\n').replace(/\b(?:rho[1-3]|sig[1-3]|sig_sub|[tdg][1-3]|tf|fpow|bg|smear|offset|tailA|tailn|S)\b/g,key=>parameterLabel(key,r.cfg)+' ['+key+']')
 $('params').disabled=!r.params
 let rows=[['参数','结果','标准误差','状态'],...(r.params||[]).map(([key,v,e,free,hit])=>[parameterLabel(key,r.cfg)+' · '+key,num(v),free?num(e):'—',free?hit?'触及边界':'拟合':'固定'])]
 $('table').replaceChildren(...rows.map((row,i)=>{let tr=el('tr');for(let t of row)tr.append(el(i?'td':'th',t));return tr}))
 status(r.params?'计算完成，参数已回填。请检查残差和诊断信息。':'已生成模型预览。请核对初值和结构后开始拟合。')
}
function valid(){for(let a of document.querySelectorAll('input[type=number]'))if(!a.reportValidity())return false;return true}
function openFile(f){lock(async()=>{if(f)status('读取 '+f.name);let r=await task({file:f});file=f;render(r)})}
$('drop').onclick=()=>$('file').click()
$('file').onchange=e=>{if(e.target.files[0])openFile(e.target.files[0]);e.target.value=''}
window.ondragover=e=>e.preventDefault();window.ondrop=e=>{e.preventDefault();if(e.dataTransfer.files.length)openFile(e.dataTransfer.files[0])}
$('demo').onclick=()=>openFile(null)
for(let k of ['fit','preview'])$(k).onclick=()=>{if(valid())lock(async()=>{status('正在计算…');render(await task({cfg,file,fit:k==='fit',global:$('global').checked}))})}
function save(name,data){let a=el('a');a.href=URL.createObjectURL(data instanceof Blob?data:new Blob([data]));a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),30000)}
function csv(name,rows){save(name+'.csv','\ufeff'+rows.map(row=>row.map(v=>'"'+(typeof v==='string'&&/^[=+@-]/.test(v)?"'":'')+String(v).replaceAll('"','""')+'"').join(',')).join('\r\n'))}
$('save').onclick=()=>{if(valid())save('XRR.json',JSON.stringify(cfg,null,2))}
$('load').onclick=()=>$('recipe').click()
$('recipe').onchange=e=>{let f=e.target.files[0];e.target.value='';if(f)lock(async()=>{
 let c=JSON.parse(await f.text())
 if(!Array.isArray(c.layers)||!c.layers.length||c.layers.length>3||![c.sub,...c.layers].every(l=>Object.hasOwn(last.materials,l.name)))throw Error('请使用网页版导出的配方')
 render(await task({cfg:c,file}))
})}
$('png').onclick=()=>$('plot').toBlob(b=>save($('name').textContent+'-XRR.png',b))
$('csv').onclick=()=>csv($('name').textContent+'-XRR',[['2theta_deg','counts','model','standardized_residual'],...last.x.map((x,i)=>[x,last.y[i],last.model[i],last.resid[i]])])
$('params').onclick=()=>csv('XRR-parameters',[['中文参数','name','value','stderr','free','bound'],...last.params.map(p=>[parameterLabel(p[0],last.cfg),...p]),['约化 χ²','chi2_red',last.chi,'','','']])
$('metadata').onclick=()=>save($('name').textContent+'_meta.txt',last.info+'\n'+last.meta)
$('batch').onclick=()=>{if(valid())$('multi').click()}
$('multi').onchange=e=>{let files=[...e.target.files];e.target.value='';if(files.length)lock(async()=>{
 let rows=[['file','chi2_red','中文参数','parameter','value','stderr','free','bound','notes']]
 for(let [i,f] of files.entries()){
 prefix=(i+1)+' / '+files.length+'　'+f.name+'　';status(prefix)
 try{let r=await task({file:f,cfg,batch:true,fit:true,global:$('global').checked});for(let p of r.params)rows.push([f.name,r.chi,parameterLabel(p[0],r.cfg),...p,r.warnings.join(' ')])}
 catch(e){rows.push([f.name,'','','','','','','',e.message])}}
 csv('XRR-batch',rows);status('批量处理结束，请在 CSV 的 notes 列查看诊断或错误。')
})}
openFile(null)

$('plot').onclick=()=>document.fullscreenElement?document.exitFullscreen():$('plot').requestFullscreen?.()
