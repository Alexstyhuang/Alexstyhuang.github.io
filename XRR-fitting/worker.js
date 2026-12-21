self.notifyProgress=progress=>postMessage({progress})
async function boot(){
 importScripts('runtime/pyodide.js')
 const remote='https://cdn.jsdelivr.net/pyodide/v0.27.7/full/'
 const request=self.fetch.bind(self)
 self.fetch=(url,options)=>{
 const name=String(url).split('/').pop()
 return request(['python_stdlib.zip','openblas-0.3.26.zip'].includes(name)?remote+name:url,options)
 }
 const py=await loadPyodide({indexURL:new URL('runtime/',location.href).href,stdLibURL:remote+'python_stdlib.zip'})
 notifyProgress('加载 NumPy、SciPy 和 OpenBLAS…')
 await py.loadPackage(['numpy','scipy'])
 if(!py.runPython('import scipy.optimize, scipy.ndimage; True')) throw Error('SciPy 加载失败')
 for(const url of ['core.py','bridge.py']){
  let r=await fetch(url);if(!r.ok)throw Error(url+' 加载失败')
  py.runPython(await r.text())
 }
 return py
}
let ready
onmessage=async({data})=>{
 let py
 try{
 py=await (ready??=boot())
 if(data.file){
 data.path='input.'+data.file.name.split('.').pop().toLowerCase().replace(/[^a-z0-9]/g,'')
 py.FS.writeFile(data.path,new Uint8Array(await data.file.arrayBuffer()))
 delete data.file
 }
 py.globals.set('request_json',JSON.stringify(data))
 postMessage({result:JSON.parse(py.runPython('run_web(request_json)'))})
 }catch(e){postMessage({error:String(e.message||e).trim().split('\n').pop()})}
 finally{if(py&&data.path)py.FS.unlink(data.path)}
}


