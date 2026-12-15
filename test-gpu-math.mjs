// Test tensor PPO against original JS PPO on TF's CPU backend. This verifies math,
// not the browser WebGPU driver. Run after npm install: npm run test:gpu-math
import * as tf from '@tensorflow/tfjs';
import assert from 'node:assert/strict';
import {PPO} from './ppo.js';
import {GpuPPO} from './gpu-ppo.js';
await tf.setBackend('cpu');await tf.ready();
for(const architecture of ['small','large']){
 const initial=new PPO(architecture),ck=initial.export(),cpu=PPO.from(ck),rows=[];
 for(let i=0;i<64;i++){
  const o=Array.from({length:45},(_,j)=>.3*Math.sin((i+1)*(j+1)*.19)),r=initial.act(o,false);
  r.a=r.a.map((a,j)=>a+.12*Math.cos(i+j));r.old=initial.logp(r.a,initial.actor.forward(r.x).y);
  rows.push({...r,reward:.15*Math.cos(i*.4),done:(i+1)%16===0});
 }
 cpu.rows=rows.map(r=>({...r}));cpu.update(.0003,{epochs:1,minibatch:64});
 const trainer=new GpuPPO(tf,PPO.from(ck),.0003);
 try{
  const result=await trainer.update(rows.map(r=>({...r})),{epochs:1,minibatch:64});assert.equal(result.minibatches,1);
  for(const key of ['actor','critic']){const actual=result[key].layers,expected=cpu[key].export().layers,orig=ck[key].layers;for(let i=0;i<actual.length;i++){let err=0,move=0;for(let j=0;j<actual[i].length;j++){err=Math.max(err,Math.abs(actual[i][j]-expected[i][j]));move=Math.max(move,Math.abs(actual[i][j]-orig[i][j]));}assert.ok(move>0,`${architecture} ${key} layer ${i} did not update`);assert.ok(err<3e-4,`${architecture} ${key} layer ${i}: CPU vs tensor error ${err}`)}}
  assert.ok(Math.abs(result.stats.actorLoss-cpu.stats.actorLoss)<1e-4);assert.ok(Math.abs(result.stats.criticLoss-cpu.stats.criticLoss)<1e-4);
  assert.equal(await trainer.update(rows,{isCurrent:()=>false}),null);
 }finally{trainer.dispose()}
 console.log(`${architecture}: TF tensor PPO matches CPU math for one minibatch; cancellation passed`);
}
