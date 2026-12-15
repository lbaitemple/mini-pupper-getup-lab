// Batched PPO on TensorFlow.js WebGPU. CPU rollouts/checkpoints retain the original layout.
import {prepareAdvantages} from './ppo.js';
let tfPromise;
export async function loadWebGPU(){
 if(!globalThis.navigator?.gpu)throw Error('WebGPU is unavailable (use HTTPS or localhost in a supported browser)');
 if(!tfPromise)tfPromise=(async()=>{const tf=await import('@tensorflow/tfjs');await import('@tensorflow/tfjs-backend-webgpu');if(!await tf.setBackend('webgpu'))throw Error('Could not activate TensorFlow.js WebGPU');await tf.ready();if(tf.getBackend()!=='webgpu')throw Error('WebGPU backend not active');const t=tf.tidy(()=>tf.matMul(tf.ones([2,2]),tf.ones([2,2])));try{const v=await t.data();if(v[0]!==2)throw Error('WebGPU smoke test failed')}finally{t.dispose()}return tf})().catch(e=>{tfPromise=null;throw e});
 return tfPromise;
}
// Native checkpoint is output-major. TF uses input-major matrices.
function makeNet(tf,net){return net.layers.map(({n,out,p})=>tf.tidy(()=>({w:tf.variable(tf.tensor2d(Float32Array.from(p.subarray(0,n*out)),[out,n]).transpose()),b:tf.variable(tf.tensor1d(Float32Array.from(p.subarray(n*out))))})));}
function forward(tf,net,x){const a=[x];for(let i=0;i<net.length;i++){const {w,b}=net[i],z=tf.matMul(a.at(-1),w).add(b);a.push(i===net.length-1?z:tf.elu(z))}return a}
function backward(tf,net,activations,dy){const g={};for(let i=net.length-1;i>=0;i--){const {w,b}=net[i],y=activations[i+1];if(i<net.length-1)dy=dy.mul(tf.where(y.less(0),y.add(1),tf.onesLike(y)));g[w.name]=tf.matMul(activations[i],dy,true,false);g[b.name]=dy.sum(0);if(i)dy=tf.matMul(dy,w,false,true)}return g}
function applyClipped(tf,opt,g){const norm=tf.sqrt(tf.addN(Object.values(g).map(x=>x.square().sum()))),factor=tf.minimum(1,tf.scalar(.5).div(norm.add(1e-12)));const clipped={};for(const [key,value] of Object.entries(g))clipped[key]=value.mul(factor);opt.applyGradients(clipped)}
function batch(tf,session,rows){return tf.tidy(()=>{
 const n=rows.length,x=tf.tensor2d(rows.map(r=>Array.from(r.x)),[n,45]),action=tf.tensor2d(rows.map(r=>Array.from(r.a)),[n,12]),old=tf.tensor1d(rows.map(r=>r.old)),adv=tf.tensor1d(rows.map(r=>r.adv)),target=tf.tensor1d(rows.map(r=>r.ret));
 const aa=forward(tf,session.actor,x),vv=forward(tf,session.critic,x),mu=aa.at(-1),v=vv.at(-1).reshape([n]),diff=action.sub(mu),variance=session.std**2;
 const logp=diff.square().sum(1).mul(-.5/variance).sub(12*Math.log(session.std*Math.sqrt(2*Math.PI))),ratio=tf.exp(tf.clipByValue(logp.sub(old),-20,20));
 const clipped=tf.clipByValue(ratio,.8,1.2),actorLoss=tf.minimum(ratio.mul(adv),clipped.mul(adv)).mean().neg(),err=v.sub(target),criticLoss=err.square().mean().mul(.5);
 // Exactly the CPU trainer's clipped surrogate derivative (including its ratio cap convention).
 const inactive=tf.logicalOr(tf.logicalAnd(adv.greater(0),ratio.greater(1.2)),tf.logicalAnd(adv.less(0),ratio.less(.8))),dy=diff.mul(tf.where(inactive,tf.zerosLike(adv),ratio.mul(adv)).reshape([n,1])).mul(-1/(variance*n));
 applyClipped(tf,session.actorOpt,backward(tf,session.actor,aa,dy));applyClipped(tf,session.criticOpt,backward(tf,session.critic,vv,err.reshape([n,1]).div(n)));
 return tf.stack([actorLoss,criticLoss]);
})}
async function readNet(tf,net,sizes){const layers=[];for(const {w,b} of net){const transposed=w.transpose();try{const [ww,bb]=await Promise.all([transposed.data(),b.data()]);layers.push([...ww,...bb])}finally{transposed.dispose()}}if(!layers.every(a=>a.every(Number.isFinite)))throw Error('WebGPU produced nonfinite weights');return {sizes:[...sizes],layers}}
export class GpuPPO {
 constructor(tf,ppo,lr){this.tf=tf;this.std=ppo.std;this.actorSizes=ppo.actor.sizes;this.criticSizes=ppo.critic.sizes;this.actor=[];this.critic=[];try{this.actor=makeNet(tf,ppo.actor);this.critic=makeNet(tf,ppo.critic);this.actorOpt=tf.train.adam(lr,.9,.999,1e-8);this.criticOpt=tf.train.adam(lr,.9,.999,1e-8)}catch(e){this.dispose();throw e}}
 async update(rows,{epochs=4,minibatch=256,isCurrent=()=>true,onProgress=()=>{}}={}){
  if(!rows.length||!rows.at(-1).done)throw Error('GPU PPO requires complete episodes');prepareAdvantages(rows);const total=epochs*Math.ceil(rows.length/minibatch);let count=0,seen=0,lossA=0,lossV=0,pending=[];
  const flush=async()=>{const group=pending;pending=[];try{for(const {t,n} of group){const [a,v]=await t.data();if(!Number.isFinite(a)||!Number.isFinite(v))throw Error('Nonfinite WebGPU PPO loss');lossA+=a*n;lossV+=v*n;seen+=n}}finally{for(const {t} of group)t.dispose()}};
  try{for(let e=0;e<epochs;e++){const order=rows.map((_,i)=>i);for(let i=order.length-1;i>0;i--){let j=Math.floor(Math.random()*(i+1));[order[i],order[j]]=[order[j],order[i]]}for(let start=0;start<order.length;start+=minibatch){if(!isCurrent())return null;const ids=order.slice(start,start+minibatch),t=batch(this.tf,this,ids.map(i=>rows[i]));pending.push({t,n:ids.length});count++;if(pending.length>=4||count===total){await flush();if(!isCurrent())return null;onProgress({count,total});await new Promise(r=>setTimeout(r,0))}}}
  const [actor,critic]=await Promise.all([readNet(this.tf,this.actor,this.actorSizes),readNet(this.tf,this.critic,this.criticSizes)]);if(!isCurrent())return null;return {actor,critic,stats:{actorLoss:lossA/seen,criticLoss:lossV/seen},minibatches:count};
  }finally{for(const {t} of pending)t.dispose()}
 }
 dispose(){for(const {w,b} of [...this.actor,...this.critic]){w.dispose();b.dispose()}this.actorOpt?.dispose();this.criticOpt?.dispose();}
}
