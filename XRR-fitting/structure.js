function parameterLabel(key,model){
 const instrument={
   S:'强度系数 (counts)',tf:'全照射角 2θ (°)',bg:'本底 (counts)',smear:'角度展宽 (°)',
   offset:'零点偏移 (°)',fpow:'足印指数',tailA:'漫散射幅度 (counts)',tailn:'漫散射指数',
   sig_sub:'衬底 '+model.sub.name+' 上界面粗糙度 (nm)',chi2_red:'约化 χ²'
 }
 const m=/^(rho|sig|t|d|g)([1-3])$/.exec(key)
 if(!m)return instrument[key]||key
 const fields={rho:'密度 (g/cm³)',sig:'上界面粗糙度 (nm)',t:'厚度 (nm)',g:'底部密度比',d:'渐变区厚度 (nm)'}
 return '第'+m[2]+'层 '+model.layers[+m[2]-1].name+' '+fields[m[1]]
}
function drawStack(){
 const box=document.getElementById('stack')
 const colors={Au:'#f5c354',Si:'#39536f',SiO2:'#b5e1f2',Al2O3:'#c6b9ef',Cu:'#ee9a68',Al:'#c6d4df',Pt:'#abbed0',Ti:'#9db9ca'}
 const layers=[...cfg.layers,cfg.sub]
 const parts=layers.map((l,i)=>{
   const sub=i===layers.length-1
   const block=el('div');block.className='slice'
   const tone=colors[l.name]||['#86d8c3','#d8b9ef','#f2bb95','#475c74'][i]
   block.style.setProperty('--tone',tone)
   block.style.color=l.name==='Si'||(!colors[l.name]&&i===3)?'#fff':'#152e41'
   if(!sub&&l.grad)block.classList.add('graded')
   const title=el('b',l.name.replace(/[0-9]/g,d=>'₀₁₂₃₄₅₆₇₈₉'[d]))
   const note=sub?'衬底':'第'+(i+1)+'层 · '+(Number.isFinite(l.t)?+l.t.toFixed(3)+' nm':'待输入')+(l.grad?' · 渐变':'')
   block.append(title,el('span',note))
   return block
 })
 box.replaceChildren(...parts)
}
