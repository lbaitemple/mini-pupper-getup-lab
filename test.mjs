import assert from 'node:assert/strict';
import {PPO,reward} from './ppo.js';
const w={u:5,h:30,f:.5,a:.1,b:10},z=Array(12).fill(0),s={cos:-1,z:.03,rms:0,gyro:0,jv2:0};
let r=reward(s,{...s,cos:0},z,z,0,w);assert.equal(r.t.upright,5);assert.ok(r.r>0);assert.equal(r.done,false);
r=reward(s,{...s,cos:1,z:.073},z,z,24,w);assert.equal(r.done,true);assert.equal(r.t.success,10);
let p=new PPO(),before=Array.from(p.w);for(let e=0;e<4;e++)for(let t=0;t<30;t++){let obs=Array.from({length:45},(_,i)=>Math.sin(i+t));let a=p.act(obs,true);assert.equal(a.a.length,12);p.add(a,t%3-1,t===29)}p.update(.001);assert.equal(p.updates,1);assert.equal(p.rows.length,0);assert.ok(p.w.every(Number.isFinite));assert.ok(p.w.some((x,i)=>x!==before[i]));console.log('Reward and PPO update tests passed');
