import loadMujoco from '@mujoco/mujoco';
import wasmURL from '@mujoco/mujoco/mujoco.wasm?url';
import modelXML from './sku1.xml?raw';
import localContract from './sku1-stand.json';
import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {unzipSync} from 'fflate';
import {PPO,ARCHITECTURES,clamp,reward} from './ppo.js';
import {geometryTransforms} from './transforms.js';
import {drawRewardChart,POLICY_DT,MAX_EPISODE_STEPS,MAX_EPISODE_SECONDS} from './reward-chart.js';
import {actorFromArchive} from './policy-adapter.js';
import {SCALE,BROWSER_DECODER,readState,observe,resetPhysics,advancePhysics} from './rollout-core.js';
import {RolloutPool,combineRollouts} from './worker-pool.js';
const $=id=>document.getElementById(id), status=s=>$('status').textContent=s, log=s=>{$('log').textContent=s;console.error(s)};
const POLICY='https://raw.githubusercontent.com/mangdangroboticsclub/mini-pupper-4-rl/main/mp4_rl/skills/getup/policies/sku1/';
const aw={u:5,h:30,f:.5,a:.1,b:10};const fields=[['u','Upright',0,10,.5],['h','Height',0,60,5],['f','Fallen tax',0,2,.1],['a','Smoothness',0,1,.05],['b','Success bonus',0,20,1]];
let mj,m,d,renderer,scene,camera,orbit,meshes=[],actor=null,ppo=new PPO(),mode='pause',lastAction=Array(12).fill(0),hold=0,ret=0,step=0,terms={},rewardHistory=[],episodeHistory=[],batch=0,contract,stand,standJ,scale,previous,acc=0,lastTime=0;
const sessions=new Map([['small',{ppo,history:episodeHistory}]]);
function updateArchitectureUI(){const spec=ARCHITECTURES[ppo.architecture];$('architecture').value=ppo.architecture;$('actorArch').textContent=ppo.actor.sizes.join(' → ');$('criticArch').textContent=ppo.critic.sizes.join(' → ');$('actorCount').textContent=`Actor · ${ppo.actor.count.toLocaleString()} parameters`;$('criticCount').textContent=`Critic · ${ppo.critic.count.toLocaleString()} parameters`;$('policy').querySelector('[value="learned"]').textContent=`Browser actor (${spec.label})`;$('flowActor').textContent='Actor '+ppo.actor.sizes.join('–');$('flowCritic').textContent='Reward + critic '+ppo.critic.sizes.join('–');$('architectureNote').textContent=ppo.architecture==='large'?'Large network: ~25× as many parameters; expect slower CPU training.':'Compact network: recommended for quick classroom experiments.';}
function selectArchitecture(key,replacement=null){if(!Object.hasOwn(ARCHITECTURES,key))throw Error('Unknown network architecture');if(mode==='train')throw Error('Stop training before switching architectures');mode='pause';ppo.cancelUpdate();batch=0;if(replacement)sessions.set(key,{ppo:replacement,history:[]});if(!sessions.has(key))sessions.set(key,{ppo:new PPO(key),history:[]});const next=sessions.get(key);ppo=next.ppo;episodeHistory=next.history;lastChartLength=-1;$('policy').value='learned';updateArchitectureUI();reset();syncButtons();show();}
const DT=POLICY_DT, names=['upright','height','fallen','stand','smooth','velocity','success'];
function configure(){for(let [key,label,min,max,inc] of fields){let row=document.createElement('label');row.className='weight';row.innerHTML=`<span>${label}</span><input type="range" min="${min}" max="${max}" step="${inc}" value="${aw[key]}"><output>${aw[key]}</output>`;row.children[1].oninput=e=>{aw[key]=+e.target.value;row.children[2].textContent=aw[key]};$('weights').append(row)}for(let key of names){let row=document.createElement('div');row.className='term';row.innerHTML=`<span>${key}</span><b id="term-${key}">0.000</b>`;$('terms').append(row)}controls(false);updateArchitectureUI();const cores=navigator.hardwareConcurrency||2;$('cores').textContent=cores+' logical processors reported';$('workers').value=String(cores>=6?4:cores>=3?2:1);$('workers').onchange=updateBatchLabel;$('episodesWorker').onchange=updateBatchLabel;updateBatchLabel()}
function updateBatchLabel(){$('batchSize').textContent=`${+$('workers').value * +$('episodesWorker').value} episodes per PPO update`; }
function controls(on){for(let id of ['pose','policy','reset','run','step','train','clear','save','load','architecture','workers','episodesWorker'])$(id).disabled=!on;for(let el of $('weights').querySelectorAll('input'))el.disabled=!on}
async function get(url,type='text'){let r=await fetch(url);if(!r.ok)throw Error(`${r.status}: ${url}`);return await r[type]()}
async function loadActor(){const zip=unzipSync(new Uint8Array(await get(POLICY+'policy.npz','arrayBuffer')));return actorFromArchive(zip)}
// Read the MuJoCo model once. The same actual physics transforms drive both renderers.
let canvas2d=null,canvasCtx=null,viewAngle=-.85,viewElevation=.62,viewZoom=1,drag=null,viewKind='WebGL',viewWarning='';
function collectGeoms(){
  meshes=[];
  const type=Array.from(m.geom_type),size=Array.from(m.geom_size),color=Array.from(m.geom_rgba),body=Array.from(m.geom_bodyid),lp=Array.from(m.geom_pos),lq=Array.from(m.geom_quat);
  for(let i=0;i<m.ngeom;i++){
    const t=type[i]; if(t===0)continue; // floor is represented by the grid
    if(![2,3,5,6].includes(t))continue;
    const item={id:i,type:t,size:size.slice(3*i,3*i+3),color:color.slice(4*i,4*i+4),body:body[i],lp:lp.slice(3*i,3*i+3),lq:lq.slice(4*i,4*i+4)};
    if(!Number.isInteger(item.body)||![...item.size,...item.color,...item.lp,...item.lq].every(Number.isFinite))throw Error('Invalid model geometry '+i);
    meshes.push(item);
  }
  if(!meshes.length)throw Error('Model has no supported robot geometries');
}
function initScene(){
  collectGeoms();
  try{
    scene=new THREE.Scene();scene.background=new THREE.Color(0x101c2b);
    camera=new THREE.PerspectiveCamera(42,1,.005,20);camera.up.set(0,0,1);camera.position.set(.32,-.42,.30);
    renderer=new THREE.WebGLRenderer({antialias:true});renderer.setPixelRatio(Math.min(window.devicePixelRatio||1,2));$('view').replaceChildren(renderer.domElement);
    orbit=new OrbitControls(camera,renderer.domElement);orbit.target.set(0,0,.055);orbit.enableDamping=true;
    scene.add(new THREE.HemisphereLight(0xf0f5ff,0x596579,2.2));let light=new THREE.DirectionalLight(0xffffff,2.4);light.position.set(.2,-.3,.8);scene.add(light);
    let grid=new THREE.GridHelper(.8,32,0x4c6074,0x293b4f);grid.rotation.x=Math.PI/2;grid.position.z=-.001;scene.add(grid);
    for(let item of meshes){let {type:t,size:s,color:c}=item,g;
      if(t===2)g=new THREE.SphereGeometry(s[0],16,12);
      else if(t===3){g=new THREE.CapsuleGeometry(s[0],2*s[1],5,12);g.rotateX(Math.PI/2)}
      else if(t===5){g=new THREE.CylinderGeometry(s[0],s[0],2*s[1],18);g.rotateX(Math.PI/2)}
      else g=new THREE.BoxGeometry(...s.map(x=>2*x));
      item.mesh=new THREE.Mesh(g,new THREE.MeshStandardMaterial({color:new THREE.Color(c[0],c[1],c[2]),roughness:.65}));scene.add(item.mesh);
    }
    resizeView();new ResizeObserver(resizeView).observe($('view'));
    renderer.domElement.addEventListener('webglcontextlost',e=>{e.preventDefault();activateFallback('WebGL context lost')});
  }catch(e){activateFallback(e.message||String(e))}
}
function resizeView(){if(!renderer||canvas2d)return;let v=$('view'),w=Math.max(1,v.clientWidth),h=Math.max(1,v.clientHeight);renderer.setSize(w,h,false);camera.aspect=w/h;camera.updateProjectionMatrix()}
function activateFallback(reason){
  if(canvas2d)return;viewKind='Canvas projection';viewWarning='WebGL fallback: '+reason;
  console.warn(viewWarning);$('view').replaceChildren();canvas2d=document.createElement('canvas');$('view').append(canvas2d);canvasCtx=canvas2d.getContext('2d');if(!canvasCtx)throw Error('Neither WebGL nor Canvas 2D is available');
  $('viewMode').textContent=viewKind;$('viewMode').title=viewWarning;
  canvas2d.addEventListener('pointerdown',e=>{drag=[e.clientX,e.clientY];canvas2d.setPointerCapture(e.pointerId)});
  canvas2d.addEventListener('pointermove',e=>{if(drag){viewAngle+=(e.clientX-drag[0])*.012;viewElevation=clamp(viewElevation+(e.clientY-drag[1])*.009,.15,1.4);drag=[e.clientX,e.clientY]}});
  for(const event of ['pointerup','pointercancel'])canvas2d.addEventListener(event,()=>drag=null);
  canvas2d.addEventListener('wheel',e=>{e.preventDefault();viewZoom=clamp(viewZoom*Math.exp(-e.deltaY*.001),.4,3)},{passive:false});
}
function render(){
  const transforms=geometryTransforms(d,meshes);
  if(!canvas2d){try{for(let i=0;i<meshes.length;i++){let mesh=meshes[i].mesh,{pos,mat:r}=transforms[i];mesh.position.set(...pos);mesh.quaternion.setFromRotationMatrix(new THREE.Matrix4().set(r[0],r[1],r[2],0,r[3],r[4],r[5],0,r[6],r[7],r[8],0,0,0,0,1));}orbit.update();renderer.render(scene,camera);return}catch(e){activateFallback(e.message||String(e))}}
  drawProjection(transforms);
}
// Orthographic fallback renders actual geom transforms, not a scripted recovery animation.
function drawProjection(transforms){
  const c=canvas2d,ctx=canvasCtx,w=Math.max(1,$('view').clientWidth),h=Math.max(1,$('view').clientHeight),pixel=Math.min(window.devicePixelRatio||1,2);
  if(c.width!==Math.round(w*pixel)||c.height!==Math.round(h*pixel)){c.width=Math.round(w*pixel);c.height=Math.round(h*pixel)}ctx.setTransform(pixel,0,0,pixel,0,0);ctx.fillStyle='#101c2b';ctx.fillRect(0,0,w,h);
  const ca=Math.cos(viewAngle),sa=Math.sin(viewAngle),ce=Math.cos(viewElevation),se=Math.sin(viewElevation),k=Math.min(w,h)*2.8*viewZoom;
  const project=([x,y,z])=>[w/2+k*(-sa*x+ca*y),h*.57-k*(-se*(ca*x+sa*y)+ce*z),ce*(ca*x+sa*y)+se*z];
  const line=(a,b)=>{ctx.beginPath();ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);ctx.stroke()};ctx.strokeStyle='#34465a';ctx.lineWidth=.7;
  for(let i=-8;i<=8;i++){let a=i*.035;line(project([a,-.28,0]),project([a,.28,0]));line(project([-.28,a,0]),project([.28,a,0]))}
  const color=(c,light=1)=>`rgb(${c.slice(0,3).map(x=>Math.round(clamp(x*light,0,1)*255)).join(',')})`;
  const pieces=[];
  for(let i=0;i<meshes.length;i++){let g=meshes[i],{pos,mat:r}=transforms[i],s=g.size;const world=(x,y,z)=>[pos[0]+r[0]*x+r[1]*y+r[2]*z,pos[1]+r[3]*x+r[4]*y+r[5]*z,pos[2]+r[6]*x+r[7]*y+r[8]*z];
    if(g.type===6){let vertices=[];for(let a of [-1,1])for(let b of [-1,1])for(let c of [-1,1])vertices.push(project(world(a*s[0],b*s[1],c*s[2])));for(let [j,face] of [[0,[0,1,3,2]],[1,[4,5,7,6]],[2,[0,1,5,4]],[3,[2,3,7,6]],[4,[0,2,6,4]],[5,[1,3,7,5]]]){let pts=face.map(v=>vertices[v]);pieces.push({depth:pts.reduce((a,b)=>a+b[2],0)/4,draw:()=>{ctx.fillStyle=color(g.color,[.68,.95,.8,1,.72,1.06][j]);ctx.strokeStyle='#26313b';ctx.lineWidth=.6;ctx.beginPath();pts.forEach((p,i)=>i?ctx.lineTo(p[0],p[1]):ctx.moveTo(p[0],p[1]));ctx.closePath();ctx.fill();ctx.stroke()}})}}else{let a=project(world(0,0,g.type===2?0:-s[1])),b=project(world(0,0,g.type===2?0:s[1]));pieces.push({depth:(a[2]+b[2])/2,draw:()=>{ctx.strokeStyle=color(g.color);ctx.fillStyle=color(g.color,1.12);ctx.lineWidth=Math.max(2,s[0]*2*k);ctx.lineCap=g.type===5?'butt':'round';if(g.type===2){ctx.beginPath();ctx.arc(a[0],a[1],Math.max(1,s[0]*k),0,2*Math.PI);ctx.fill()}else line(a,b)}})}
  }pieces.sort((a,b)=>a.depth-b.depth).forEach(p=>p.draw());ctx.fillStyle='#a0b2c7';ctx.font='11px system-ui';ctx.fillText('Live MuJoCo geometry · Canvas projection',10,h-10);
}
function state(){return readState(d,stand)}
function obs(){return observe(d,previous,step,lastAction,($('policy').value==='official'&&actor?.meta.getup_phase_s)||4)}
function reset(pose=$('pose').value){$('previewPose').textContent='Interactive simulation';const activeScale=$('policy').value==='official'&&actor?actor.scale:scale;({previous,lastAction}=resetPhysics(mj,m,d,stand,standJ,pose,$('trainingStart').checked,activeScale));step=0;hold=0;ret=0;terms={};rewardHistory=[];acc=0;}
function tick(){const o=obs(),policy=$('policy').value,official=policy==='official'&&actor,raw=policy==='learned'?ppo.act(o,false).a:official?actor.forward(o):Array(12).fill(0);const r=advancePhysics(mj,m,d,stand,official?actor.scale:scale,official?actor.meta:BROWSER_DECODER,raw,lastAction,previous,hold,step,aw);step++;hold=r.hold;terms=r.terms;ret+=r.reward;rewardHistory.push([r.reward,ret]);previous=r.current;lastAction=r.action;if(r.done){mode='pause';status(r.ok?'Recovery criterion met':r.bad?'Physics invalid — reset':'Episode ended');syncButtons()}return r.done}
let pool=null,trainToken=0,trainPhase='',trainStart=0,completedSteps=0,progressSteps=[],activeWorkers=0,batchEpisodes=0,rolloutRate=0,overallRate=0,rolloutStart=0,lastPaint=0,lastMonitor=0,lastChartLength=-1,lastChartArchitecture='';
function stopParallel(){trainToken++;pool?.close();pool=null;activeWorkers=0;trainPhase='';mode='pause';ppo.cancelUpdate();batch=0;syncButtons();}
function previewWorker(v){if(!v||!$('livePreview').checked)return;d.qpos.set(v.qpos);d.qvel.set(v.qvel);d.ctrl.set(v.ctrl);mj.mj_forward(m,d);step=v.step;ret=v.ret;hold=v.hold;terms=v.terms;rewardHistory=v.history;previous=state();$('previewPose').textContent=v.pose==='nose'?'Worker 1 · nose down':`Worker 1 · initial tilt ${v.pose}°`;}
function setParallelStats(){const current=progressSteps.reduce((a,b)=>a+b,0),seconds=Math.max(.001,(performance.now()-trainStart)/1000);if(mode==='train'){overallRate=(completedSteps+current)/seconds;if(trainPhase==='rollout')rolloutRate=current/Math.max(.001,(performance.now()-rolloutStart)/1000)}$('throughput').textContent=overallRate?Math.round(overallRate).toLocaleString():'—';$('rolloutRate').textContent=rolloutRate?Math.round(rolloutRate).toLocaleString():'—';$('workerStatus').textContent=mode==='train'?`${activeWorkers} workers · ${trainPhase} · ${batchEpisodes} episodes/update`:'Idle';$('samples').textContent=(completedSteps+current).toLocaleString();}
function nextFrame(){return new Promise(resolve=>setTimeout(resolve,0))}
async function startParallel(){const token=++trainToken;mode='train';$('policy').value='learned';trainStart=performance.now();completedSteps=0;progressSteps=[];rolloutRate=0;overallRate=0;activeWorkers=+$('workers').value;batchEpisodes=activeWorkers*+$('episodesWorker').value;trainPhase='initializing';syncButtons();status('Starting headless MuJoCo workers');try{pool=new RolloutPool(activeWorkers);await pool.ready();if(token!==trainToken)return;while(token===trainToken&&mode==='train'){
    if(!$('livePreview').checked)$('previewPose').textContent='Preview paused · all workers headless';const options={checkpoint:ppo.export(),episodes:+$('episodesWorker').value,curriculum:$('curriculum').value,randomized:$('trainingStart').checked,weights:{...aw},preview:$('livePreview').checked};progressSteps=Array(activeWorkers).fill(0);rolloutStart=performance.now();trainPhase='rollout';status(`Collecting ${batchEpisodes} episodes · ${activeWorkers} workers`);
    const results=await pool.collect(options,(report,i)=>{if(token!==trainToken)return;progressSteps[i]=report.steps;if(i===0)previewWorker(report.preview)});if(token!==trainToken)return;
    const combined=combineRollouts(results);rolloutRate=combined.steps/Math.max(.001,(performance.now()-rolloutStart)/1000);completedSteps+=combined.steps;progressSteps=[];episodeHistory.push(...combined.episodes);ppo.rows=combined.rows;trainPhase='optimizing';status('PPO optimization · synchronized batch');ppo.beginUpdate(+$('lr').value);
    while(ppo.job&&token===trainToken){const end=performance.now()+24;do{ppo.advanceUpdate()}while(ppo.job&&performance.now()<end);await nextFrame()}
    if(token!==trainToken)return;await nextFrame();
  }}catch(e){if(token!==trainToken)return;stopParallel();status('Parallel training failed');log(String(e.stack||e));$('startup').hidden=false;$('startup').textContent='Worker training failed: '+String(e.message||e)+' — try fewer workers or inspect the console.';}}
function show(){let s=state();$('tilt').textContent=(Math.acos(s.cos)*180/Math.PI).toFixed(1)+'°';$('poseReward').textContent=((1+s.cos)/2).toFixed(3);$('height').textContent=(s.z*100).toFixed(1)+' cm';$('total').textContent=ret.toFixed(2);$('simTime').textContent=`${(step*DT).toFixed(2)} / ${MAX_EPISODE_SECONDS.toFixed(0)} s`;$('policyStep').textContent=`${step} / ${MAX_EPISODE_STEPS}`;for(let n of names)$('term-'+n).textContent=(terms[n]||0).toFixed(3);$('episodes').textContent=episodeHistory.length;$('updates').textContent=ppo.updates;$('actorLoss').textContent=ppo.stats?ppo.stats.actorLoss.toFixed(3):'—';$('criticLoss').textContent=ppo.stats?ppo.stats.criticLoss.toFixed(3):'—';$('updateProgress').textContent=ppo.progress?`Optimizing minibatches ${ppo.progress.count}/${ppo.progress.total}${ppo.progress.processed?` · next batch ${ppo.progress.processed}/${ppo.progress.batchSize}`:""}`:`Completed minibatches: ${ppo.minibatches}`;let hist=episodeHistory.slice(-20);$('mean').textContent=hist.length?(hist.reduce((a,b)=>a+b.ret,0)/hist.length).toFixed(2):'—';$('success').textContent=hist.length?Math.round(100*hist.filter(x=>x.ok).length/hist.length)+'%':'—';drawRewardChart($('rewardChart'),rewardHistory);if(lastChartLength!==episodeHistory.length||lastChartArchitecture!==ppo.architecture){lastChartLength=episodeHistory.length;lastChartArchitecture=ppo.architecture;const recent=episodeHistory.slice(-500);chart($('trainChart'),[recent.map(r=>r.ret),recent.map((r,i)=>{let h=recent.slice(Math.max(0,i-9),i+1);return h.reduce((s,x)=>s+x.ret,0)/h.length})],['#60768e','#57d6ba'],'Episode return / rolling mean · last 500')}setParallelStats()}
function chart(c,series,colors,label){if(!c)return;let ctx=c.getContext('2d');if(!ctx)return;let W=c.width,H=c.height,all=series.flat(),lo=all.reduce((a,b)=>Math.min(a,b),0),hi=all.reduce((a,b)=>Math.max(a,b),1),x0=45,y0=H-23;ctx.clearRect(0,0,W,H);ctx.font='12px system-ui';ctx.fillStyle='#a0b2c7';ctx.fillText(label,8,14);for(let i=0;i<3;i++){let y=24+(y0-24)*i/2;ctx.strokeStyle='#34465a';ctx.beginPath();ctx.moveTo(x0,y);ctx.lineTo(W-8,y);ctx.stroke();ctx.fillText((hi-(hi-lo)*i/2).toFixed(1),2,y+4)}for(let [i,a] of series.entries()){ctx.strokeStyle=colors[i];ctx.lineWidth=2;ctx.beginPath();a.forEach((v,j)=>{let x=x0+(W-x0-10)*j/Math.max(1,a.length-1),y=y0-(y0-24)*(v-lo)/(hi-lo);j?ctx.lineTo(x,y):ctx.moveTo(x,y)});ctx.stroke()}}
function syncButtons(){$('run').textContent=mode==='run'?'Pause':'Run get-up';$('train').textContent=mode==='train'?'Stop training':'Start training';for(let id of ['pose','reset','step','run','clear'])$(id).disabled=mode==='train';$('policy').disabled=false;$('trainingStart').disabled=mode==='train';$('lr').disabled=mode==='train';$('curriculum').disabled=mode==='train';$('architecture').disabled=mode==='train';$('workers').disabled=mode==='train';$('episodesWorker').disabled=mode==='train';$('load').disabled=mode==='train';$('save').disabled=mode==='train';for(let el of $('weights').querySelectorAll('input'))el.disabled=mode==='train'}
function frame(t){let elapsed=Math.min(.1,(t-lastTime)/1000||0);lastTime=t;try{if(mode==='run'){acc+=elapsed*+$('speed').value;while(acc>=DT&&mode==='run'){acc-=DT;tick()}}if(mode!=='train'||(t-lastPaint>=100&&$('livePreview').checked)){render();lastPaint=t}if(mode!=='train'||t-lastMonitor>=200){show();lastMonitor=t}}catch(e){if(mode==='train')stopParallel();mode='pause';syncButtons();status('Simulation error');log(String(e.stack||e));$('startup').hidden=false;$('startup').textContent=String(e.message||e);$('reset').disabled=false;}requestAnimationFrame(frame)}
async function init(){configure();let stage='loading MuJoCo WebAssembly';try{
 status(stage);mj=await loadMujoco({locateFile:(name,prefix)=>name.endsWith('.wasm')?wasmURL:prefix+name});
 stage='compiling bundled SKU1 model';status(stage);contract=localContract;stand=contract.stand_policy_rad;standJ=contract.stand_joint_rad;scale=SCALE;
 m=mj.MjModel.from_xml_string(modelXML);if(!m)throw Error('Model compiler returned null');
 stage='creating simulation data';status(stage);d=new mj.MjData(m);if(m.nu!==12||m.nq!==19)throw Error(`Unexpected model dimensions: nq=${m.nq}, nu=${m.nu}`);
 stage='creating WebGL renderer';status(stage);initScene();
 stage='resetting robot physics';status(stage);reset();
 stage='drawing robot';status(stage);render();$('viewMode').textContent=viewKind;show();
 controls(true);$('policy').value='learned';$('policy').options[0].disabled=true;
 status('MuJoCo ready · '+viewKind+' · loading actor');$('startup').hidden=true;
 requestAnimationFrame(frame);
 loadActor().then(a=>{actor=a;$('policy').options[0].disabled=false;if(mode==='pause')status('MuJoCo ready · browser MLP selected by default');$('actorCheck').textContent=`Official actor: ${a.fixtureCount} reference inputs verified (max error ${a.maxError.toExponential(2)}). Recovery remains experimental.`}).catch(e=>{if(mode==='pause')status('MuJoCo ready · browser MLP');console.warn('Optional actor download failed:',e);$('actorCheck').textContent='Optional official actor unavailable. Browser training and playback do not depend on it.'});
 }catch(e){status('Initialization failed: '+stage);log(String(e.stack||e));$('startup').hidden=false;$('startup').textContent=stage+': '+String(e.message||e)+' — open browser console for details.';return}
 $('architecture').onchange=()=>{try{selectArchitecture($('architecture').value);status('Browser '+ARCHITECTURES[ppo.architecture].label+' selected · ready to train or run')}catch(e){updateArchitectureUI();status('Architecture switch failed');log(String(e))}};
 $('policy').onchange=()=>{
 const selected=$('policy').value;
 if(selected==='official'&&!actor){$('policy').value='stand';status('Official actor unavailable');return;}
 if(mode==='train')stopParallel();
 mode='pause';reset();syncButtons();
 status(selected==='official'?'Official actor selected · press Run get-up':selected==='learned'?'Browser PPO actor selected · press Run get-up':'Stand baseline selected · press Run get-up');
 };
 $('trainingStart').onchange=()=>{if(mode==='train')stopParallel();mode='pause';reset();syncButtons()};$('pose').onchange=()=>{mode='pause';reset();syncButtons()};$('reset').onclick=()=>{mode='pause';reset();status('Pose reset');syncButtons()};$('run').onclick=()=>{if(step>=MAX_EPISODE_STEPS||hold>=25)reset();mode=mode==='run'?'pause':'run';status(mode==='run'?'Running get-up':'Paused');syncButtons()};$('step').onclick=()=>{mode='pause';if(step<MAX_EPISODE_STEPS&&hold<25)tick();syncButtons();show()};$('train').onclick=()=>{if(mode==='train'){stopParallel();reset();status('Training paused · completed minibatch changes kept')}else{startParallel()}};$('clear').onclick=()=>{selectArchitecture(ppo.architecture,new PPO(ppo.architecture));status('Selected network training reset')};$('save').onclick=()=>{let blob=new Blob([JSON.stringify(ppo.export())],{type:'application/json'}),url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download=`mini-pupper-ppo-${ppo.architecture}-checkpoint.json`;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)};$('load').onclick=()=>$('checkpointFile').click();$('checkpointFile').onchange=async e=>{const f=e.target.files[0];if(!f)return;try{const next=PPO.from(JSON.parse(await f.text()));if(mode==='train')throw Error('Stop training before loading a checkpoint');selectArchitecture(next.architecture,next);status(ARCHITECTURES[next.architecture].label+' checkpoint loaded · press Run get-up or Start training')}catch(err){status('Checkpoint rejected');log(String(err))}finally{e.target.value=''}};syncButtons()}
init();
