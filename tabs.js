const editions=['webgpu','classic'];
const $=id=>document.getElementById(id);
const frame=edition=>$(`lab-${edition}`);
const tab=edition=>$(`tab-${edition}`);
const panel=edition=>$(`panel-${edition}`);
const message='Each lab keeps its own weights and checkpoints. Switching tabs pauses training; click Start training to resume.';
let active='webgpu';
function setLabActive(edition,value){const fn=frame(edition).contentWindow?.labSetActive;return typeof fn!=='function'||fn(value)!==false;}
function activate(edition){if(edition===active)return true;
  if(!setLabActive(active,false)){$('tab-status').textContent='Wait for the current CPU/GPU benchmark to finish before switching labs.';return false;}
  active=edition;
  for(const e of editions){const selected=e===active;tab(e).setAttribute('aria-selected',String(selected));tab(e).tabIndex=selected?0:-1;panel(e).hidden=!selected;}
  const f=frame(active);if(!f.getAttribute('src'))f.setAttribute('src',f.dataset.src);else setLabActive(active,true);
  $('tab-status').textContent=message;return true;
}
for(const e of editions){tab(e).addEventListener('click',()=>activate(e));frame(e).addEventListener('load',()=>setLabActive(e,e===active));tab(e).addEventListener('keydown',event=>{if(!['ArrowLeft','ArrowRight','Home','End'].includes(event.key))return;event.preventDefault();const next=event.key==='Home'?'webgpu':event.key==='End'?'classic':editions[1-editions.indexOf(e)];if(activate(next))tab(next).focus();});}
