import assert from 'node:assert/strict';
import {PPO,MLP,reward,ACTOR,CRITIC} from './ppo.js';
const w={u:5,h:30,f:.5,a:.1,b:10},z=Array(12).fill(0),s={cos:-1,z:.03,rms:0,gyro:0,jv2:0};
let r=reward(s,{...s,cos:0},z,z,0,w);assert.equal(r.t.upright,5);assert.ok(r.r>0);assert.equal(r.done,false);
r=reward(s,{...s,cos:1,z:.073},z,z,24,w);assert.equal(r.done,true);assert.equal(r.t.success,10);
// Architecture, finite-difference gradients and actor/critic updates at every layer.
let p=new PPO();assert.deepEqual(p.actor.sizes,ACTOR);assert.deepEqual(p.critic.sizes,CRITIC);assert.equal(p.actor.count,7884);assert.equal(p.critic.count,7169);
const x=Float64Array.from({length:45},(_,i)=>Math.sin(i)*.2);
for(const net of [p.actor,p.critic]){const c=net.forward(x),dy=Float64Array.from(c.y,(_,i)=>.1+i*.03),g=net.grads();net.backward(c,dy,g);const objective=()=>net.forward(x).y.reduce((a,y,i)=>a+y*dy[i],0);for(let i=0;i<net.layers.length;i++){let l=net.layers[i];for(let j of [0,Math.floor(l.p.length/2),l.p.length-1]){let orig=l.p[j],eps=1e-5;l.p[j]=orig+eps;let hi=objective();l.p[j]=orig-eps;let lo=objective();l.p[j]=orig;assert.ok(Math.abs(g[i][j]-(hi-lo)/(2*eps))<1e-6,'backprop gradient mismatch')}}}
const before=[p.actor,p.critic].map(n=>n.export());for(let e=0;e<4;e++)for(let t=0;t<30;t++){let obs=Array.from({length:45},(_,i)=>Math.sin(i+t));let a=p.act(obs,true);assert.equal(a.a.length,12);p.add(a,t%3-1,t===29)}assert.ok(p.beginUpdate(.0003));assert.equal(p.updates,0);assert.ok(p.advanceUpdate());while(p.advanceUpdate()){}assert.equal(p.updates,1);assert.equal(p.rows.length,0);assert.equal(p.actorAdam.t,8);assert.equal(p.criticAdam.t,8);for(let [i,net] of [p.actor,p.critic].entries())for(let [j,l] of net.layers.entries()){assert.ok(l.p.every(Number.isFinite));assert.ok(l.p.some((x,k)=>x!==before[i].layers[j][k]),'layer unchanged')};assert.ok(Number.isFinite(p.stats.actorLoss));assert.ok(Number.isFinite(p.stats.criticLoss));let restored=PPO.from(JSON.parse(JSON.stringify(p.export())));assert.deepEqual(restored.act(x,false).a,p.act(x,false).a);assert.equal(restored.act(x,false).v,p.act(x,false).v);assert.throws(()=>PPO.from({format:'old'}),/compatible/);assert.equal(restored.actorAdam.t,0);console.log('MLP shapes, parameter counts, backprop finite differences, Adam, all-layer PPO updates and checkpoint round-trip passed');

// A local geom displaced along +X on a body rotated 180 degrees about X.
import {compose,geometryTransforms} from './transforms.js';
const identity=[1,0,0,0,1,0,0,0,1],flip=[1,0,0,0,-1,0,0,0,-1];
assert.deepEqual(compose([0,0,.04],flip,[.02,.01,.01],[1,0,0,0]).pos,[.02,-.01,.03]);
let tr=compose([0,0,0],identity,[0,0,0],[0,1,0,0]);assert.deepEqual(tr.mat,flip);
let item={id:1,body:1,lp:[0,0,.01],lq:[1,0,0,0]};
let [t]=geometryTransforms({xpos:new Float64Array([0,0,0,0,0,.04]),xmat:new Float64Array([...identity,...flip])},[item]);assert.ok(Math.abs(t.pos[2]-.03)<1e-10);assert.deepEqual(t.mat,flip);
let [fallback]=geometryTransforms({geom_xpos:new Float64Array([0,0,0,.1,.2,.3]),geom_xmat:new Float64Array([...identity,...flip])},[item]);assert.deepEqual(fallback.pos,[.1,.2,.3]);assert.deepEqual(fallback.mat,flip);
assert.throws(()=>geometryTransforms({},[item]),/Invalid world transform/);
console.log('Body/local geometry transform and direct-transform fallback tests passed');

// Policy decoder: metadata-defined bounds, coupled knee and 20-degree slew.
const {decodeTarget,npy}=await import('./policy-adapter.js');
const scales=Array(12).fill(1);
let dec=decodeTarget(Array(12).fill(1),z,z,scales,{action_filter_alpha:0});
assert.ok(dec.target.every(x=>Math.abs(x-Math.PI/9)<1e-12));
const bounds={lo:Array(12).fill(-.1),hi:Array(12).fill(.1),tendon_coefs:Array.from({length:4},()=>[-1,1]),calf_range:Array.from({length:4},()=>[0,.05])};
dec=decodeTarget(Array(12).fill(1),z,z,scales,{action_filter_alpha:0,bounds});
assert.ok(dec.target.every(x=>x<=.1&&x>=-.1));
assert.ok(Math.abs(dec.target[2]+.05)<1e-12);
// NPY scalar Unicode metadata format used by numpy.savez.
const str='{"kind":"getup"}', hdr=new TextEncoder().encode(`{'descr': '<U${str.length}', 'fortran_order': False, 'shape': (), }\n`), buf=new Uint8Array(10+hdr.length+str.length*4);
buf.set([147,78,85,77,80,89,1,0]);new DataView(buf.buffer).setUint16(8,hdr.length,true);buf.set(hdr,10);for(let i=0;i<str.length;i++)new DataView(buf.buffer).setUint32(10+hdr.length+4*i,str.charCodeAt(i),true);
assert.equal(npy(buf).a,str);
console.log('Policy metadata, bounds and action decoder tests passed');

// Both selectable architectures, full-network training and compatible checkpoints.
const {ARCHITECTURES}=await import('./ppo.js');
const big=new PPO('large');
assert.deepEqual(big.actor.sizes,[45,512,256,128,12]);
assert.deepEqual(big.critic.sizes,[45,512,256,128,1]);
assert.equal(big.actor.count,189324);assert.equal(big.critic.count,187905);
for(const net of [big.actor,big.critic]){
  const c=net.forward(x),dy=Float64Array.from(c.y,(_,i)=>.1+i*.03),g=net.grads();net.backward(c,dy,g);
  const objective=()=>net.forward(x).y.reduce((a,y,i)=>a+y*dy[i],0);
  for(let i=0;i<net.layers.length;i++){
    const l=net.layers[i];for(const j of [0,Math.floor(l.p.length/2),l.p.length-1]){
      const orig=l.p[j],eps=1e-5;l.p[j]=orig+eps;const hi=objective();l.p[j]=orig-eps;const lo=objective();l.p[j]=orig;
      assert.ok(Math.abs(g[i][j]-(hi-lo)/(2*eps))<1e-6,'large-network gradient mismatch');
    }
  }
}
const bBefore=[big.actor,big.critic].map(n=>n.layers.map(l=>l.p.slice()));
for(let e=0;e<2;e++)for(let t=0;t<8;t++){const o=Array.from({length:45},(_,i)=>Math.sin(i+t+e));big.add(big.act(o,true),t%3-1,t===7)}
assert.ok(big.beginUpdate(.0003));assert.ok(big.advanceUpdate());assert.equal(big.progress.processed,8);assert.equal(big.actorAdam.t,0);while(big.advanceUpdate()){}
assert.equal(big.updates,1);assert.equal(big.actorAdam.t,4);assert.equal(big.criticAdam.t,4);
for(const [i,net] of [big.actor,big.critic].entries())for(const [j,l] of net.layers.entries()){assert.ok(l.p.every(Number.isFinite));assert.ok(l.p.some((v,k)=>v!==bBefore[i][j][k]),'large layer unchanged')}
const bCheckpoint=JSON.parse(JSON.stringify(big.export()));const bRestored=PPO.from(bCheckpoint);assert.equal(bRestored.architecture,'large');assert.deepEqual(bRestored.act(x,false).a,big.act(x,false).a);assert.equal(bRestored.act(x,false).v,big.act(x,false).v);assert.equal(bRestored.actorAdam.t,0);
assert.throws(()=>PPO.from({...bCheckpoint,architecture:'small'}),/architecture/);assert.throws(()=>PPO.from({...bCheckpoint,critic:p.critic.export()}),/architecture/);assert.throws(()=>new PPO('bad'),/Unsupported/);
const legacy=p.export();delete legacy.architecture;assert.equal(PPO.from(legacy).architecture,'small');assert.equal(p.architecture,'small');assert.equal(ARCHITECTURES.small.actor[1],64);
console.log('Large architecture: parameter counts, finite-difference gradients, incremental PPO, every-layer updates, checkpoint compatibility and legacy import passed');

// Reward plot must retain the same x-axis for all episode lengths.
const {drawRewardChart,POLICY_DT,MAX_EPISODE_STEPS,MAX_EPISODE_SECONDS}=await import('./reward-chart.js');
assert.equal(POLICY_DT,0.02);assert.equal(MAX_EPISODE_STEPS,400);assert.equal(MAX_EPISODE_SECONDS,8);
const calls={labels:[],dots:[],points:[]};
const ctx={clearRect(){},fillText(t,x,y){calls.labels.push([t,x,y])},beginPath(){},moveTo(){},lineTo(x,y){calls.points.push([x,y])},stroke(){},arc(x,y){calls.dots.push([x,y])},fill(){}};
const fake={width:560,height:210,getContext:()=>ctx};
for(const n of [0,100,175,400]){
  calls.labels=[];calls.dots=[];calls.points=[];
  drawRewardChart(fake,Array.from({length:n},(_,i)=>[.01,(i+1)*.01]));
  assert.deepEqual(calls.labels.filter(x=>x[2]===184).map(x=>x[0]),['0','2','4','6','8']);
  assert.equal(calls.dots.at(-1)[0],48+(544-48)*n/400);
}
console.log('Fixed reward time axis: reset, 2-second labels, partial and full episode endpoints passed');

// Test the parallel orchestration without a browser or WASM. Fake workers return
// deliberately staggered complete episodes; the pool must preserve order.
const {RolloutPool,combineRollouts}=await import('./worker-pool.js');
const {choosePose,observe,readState}=await import('./rollout-core.js');
let workerId=0,requests=[];
class FakeWorker {
 constructor(){this.i=workerId++;this.closed=false;}
 postMessage(msg){requests.push({i:this.i,msg});const emit=data=>{if(!this.closed)this.onmessage({data})};if(msg.type==='init'){queueMicrotask(()=>emit({type:'ready'}));return;}
  setTimeout(()=>{const rows=[{reward:1,done:false},{reward:2,done:true}];emit({type:'progress',id:msg.id,steps:2});emit({type:'result',id:msg.id,steps:2,rows,episodes:[{ret:3,ok:true,worker:this.i}]});},(3-this.i)*2);}
 terminate(){this.closed=true;}
}
const pool=new RolloutPool(3,()=>new FakeWorker());await pool.ready();const snapshot={format:'test',version:42};let reports=0;const results=await pool.collect({checkpoint:snapshot,episodes:1,preview:true},()=>reports++);const merged=combineRollouts(results);assert.equal(reports,3);assert.equal(merged.steps,6);assert.deepEqual(merged.episodes.map(e=>e.worker),[0,1,2]);assert.deepEqual(merged.rows.map(r=>r.done),[false,true,false,true,false,true]);assert.equal(requests.filter(r=>r.msg.type==='rollout'&&r.msg.preview).length,1);assert.ok(requests.filter(r=>r.msg.type==='rollout').every(r=>r.msg.checkpoint===snapshot));assert.throws(()=>combineRollouts([{rows:[{done:false}],steps:1,episodes:[]}]),/Incomplete/);pool.close();assert.ok(pool.slots.every(s=>s.w.closed));
const cancelPool=new RolloutPool(1,()=>new FakeWorker());await cancelPool.ready();const pending=cancelPool.collect({checkpoint:snapshot,episodes:1,preview:false});cancelPool.close();await assert.rejects(pending,/stopped/);
for(let i=0;i<100;i++)assert.ok(['15','-15','30','-30','45'].includes(choosePose('warmup')));
const fakeData={qpos:Float64Array.from([0,0,.07,1,0,0,0]),qvel:new Float64Array(18),xmat:Float64Array.from([1,0,0,0,1,0,0,0,1,1,0,0,0,1,0,0,0,1]),actuator_length:new Float64Array(12),actuator_velocity:new Float64Array(12)};const st=readState(fakeData,new Array(12).fill(0));assert.equal(st.cos,1);const ob=observe(fakeData,st,100,new Array(12).fill(0));assert.equal(ob.length,45);assert.equal(ob[6],.5);assert.equal(ob[5],-1);
console.log('Parallel worker pool (mock workers): same policy snapshot, progress, ordered episode merge, cancellation, warm-up poses and shared observation layout passed');

// Fast workload configuration must still update both networks and use complete episodes.
const fast=new PPO();
for(let i=0;i<260;i++)fast.add(fast.act(Array.from({length:45},(_,j)=>Math.sin(i+j)*.1),true),i%3-1,i===259);
assert.throws(()=>fast.beginUpdate(.0003,{epochs:3,minibatch:128}),/workload/);
assert.ok(fast.beginUpdate(.0003,{epochs:2,minibatch:128}));
assert.equal(fast.progress.total,6);
while(fast.advanceUpdate()){}
assert.equal(fast.updates,1);assert.equal(fast.actorAdam.t,6);assert.equal(fast.criticAdam.t,6);
assert.ok(Number.isFinite(fast.stats.actorLoss));assert.ok(Number.isFinite(fast.stats.criticLoss));
const fastPool=new RolloutPool(4,()=>new FakeWorker());await fastPool.ready();
let offset=requests.length;await fastPool.collect({checkpoint:snapshot,episodes:1,preview:true,previewWorkers:2,previewIntervalMs:500});
let sent=requests.slice(offset);assert.equal(sent.filter(r=>r.msg.preview).length,2);assert.ok(sent.every(r=>r.msg.previewIntervalMs===500));
offset=requests.length;await fastPool.collect({checkpoint:snapshot,episodes:1,preview:false});assert.ok(requests.slice(offset).every(r=>!r.msg.preview));fastPool.close();
console.log('Fast workload (2 epochs, 128 samples), both Adam updates, preview selection, and headless messaging passed');

// In headless mode, only worker 1 sends reward histories; no pose arrays are sent.
const monitorPool=new RolloutPool(3,()=>new FakeWorker());await monitorPool.ready();
offset=requests.length;await monitorPool.collect({checkpoint:snapshot,episodes:1,preview:false});
assert.deepEqual(requests.slice(offset).map(r=>[r.msg.rewardMonitor,r.msg.preview]),[[true,false],[false,false],[false,false]]);monitorPool.close();
// Exercise the actual worker message handler with deterministic mock physics.
const {readFileSync}=await import('node:fs');const vm=await import('node:vm');
const workerCode=readFileSync(new URL('./simulation-worker.js',import.meta.url),'utf8').replace(/^import .*;\s*$/gm,'');
const messages=[];let clock=0;
const sandbox={self:{postMessage:m=>messages.push(structuredClone(m))},performance:{now:()=>clock+=260},loadMujoco:async()=>({MjModel:{from_xml_string:()=>({nq:19,nu:12})},MjData:class{}}),wasmURL:'',modelXML:'',contract:{stand_policy_rad:[],stand_joint_rad:[]},PPO:{from:()=>({architecture:'small',act:()=>({a:[]})})},SCALE:[],BROWSER_DECODER:{},observe:()=>[],choosePose:()=> '45',resetPhysics:()=>({previous:{cos:0,z:.03},lastAction:[]}),advancePhysics:(mj,m,d,stand,scale,dec,a,last,prev,hold,step)=>({current:{cos:.5,z:.06},action:[],hold:0,terms:{upright:1},reward:1,done:step===3,ok:step===3,bad:false})};
vm.runInNewContext(workerCode,sandbox);await sandbox.self.onmessage({data:{type:'rollout',id:1,workerIndex:0,checkpoint:{architecture:'small'},episodes:1,preview:false,rewardMonitor:true,weights:{}}});
const telemetry=messages.filter(m=>m.rewardMonitor);assert.ok(telemetry.length>=2);assert.ok(messages.every(m=>!m.preview));assert.deepEqual(telemetry.at(-1).rewardMonitor.history,[[1,1],[1,2],[1,3],[1,4]]);assert.equal(telemetry.at(-1).rewardMonitor.step,4);assert.equal(telemetry.at(-1).rewardMonitor.ret,4);assert.equal(telemetry.at(-1).rewardMonitor.ok,true);assert.ok(telemetry[0].rewardMonitor.step<4);assert.equal(messages.at(-1).type,'result');
console.log('Headless reward telemetry: worker 1 only, partial and terminal histories, no geometry payloads passed');
