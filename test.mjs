import assert from 'node:assert/strict';
import {PPO,reward} from './ppo.js';
const w={u:5,h:30,f:.5,a:.1,b:10},z=Array(12).fill(0),s={cos:-1,z:.03,rms:0,gyro:0,jv2:0};
let r=reward(s,{...s,cos:0},z,z,0,w);assert.equal(r.t.upright,5);assert.ok(r.r>0);assert.equal(r.done,false);
r=reward(s,{...s,cos:1,z:.073},z,z,24,w);assert.equal(r.done,true);assert.equal(r.t.success,10);
let p=new PPO(),before=Array.from(p.w);for(let e=0;e<4;e++)for(let t=0;t<30;t++){let obs=Array.from({length:45},(_,i)=>Math.sin(i+t));let a=p.act(obs,true);assert.equal(a.a.length,12);p.add(a,t%3-1,t===29)}p.update(.001);assert.equal(p.updates,1);assert.equal(p.rows.length,0);assert.ok(p.w.every(Number.isFinite));assert.ok(p.w.some((x,i)=>x!==before[i]));console.log('Reward and PPO update tests passed');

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
