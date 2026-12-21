(()=>{
 const nav=document.querySelector('.tools-nav'),btn=nav.querySelector('button'),links=nav.querySelector('div')
 function open(show){links.hidden=!show;btn.setAttribute('aria-expanded',String(show))}
 nav.onpointerenter=e=>{if(e.pointerType==='mouse')open(true)}
 nav.onpointerleave=e=>{if(e.pointerType==='mouse'&&!links.contains(document.activeElement))open(false)}
 btn.onclick=e=>open(e.pointerType==='mouse'||links.hidden)
 nav.onfocusout=e=>{if(!nav.contains(e.relatedTarget))open(false)}
 nav.onkeydown=e=>{if(e.key==='Escape'){open(false);btn.focus()}if(e.key==='ArrowDown'){open(true);links.firstElementChild.focus();e.preventDefault()}}
 document.addEventListener('pointerdown',e=>{if(!nav.contains(e.target))open(false)})
})()
