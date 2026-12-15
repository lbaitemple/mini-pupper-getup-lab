export const N=45,A=12;
export const ACTOR=[45,64,64,12],CRITIC=[45,64,64,1];
export const ARCHITECTURES=Object.freeze({
 small:Object.freeze({actor:Object.freeze([...ACTOR]),critic:Object.freeze([...CRITIC]),label:'64–64'}),
 large:Object.freeze({actor:Object.freeze([45,512,256,128,12]),critic:Object.freeze([45,512,256,128,1]),label:'512–256–128'})
});
const sameSizes=(a,b)=>Array.isArray(a)&&a.length===b.length&&a.every((v,i)=>v===b[i]);
export const clamp=(x,a,b)=>Math.max(a,Math.min(b,x));
export function normal(){return Math.sqrt(-2*Math.log(Math.max(1e-12,Math.random())))*Math.cos(2*Math.PI*Math.random())}
export function features(obs){if(obs.length!==N||!Array.from(obs).every(Number.isFinite))throw Error('Expected 45 finite observations');return Float64Array.from(obs,(x,i)=>clamp(i<3?x*.2:i>=21&&i<33?x*.1:x,-3,3))}
// Dense layers: output-major weights followed by biases. Hidden ELU; output linear.
export class MLP {
 constructor(sizes){this.sizes=[...sizes];this.layers=sizes.slice(1).map((out,i)=>{let n=sizes[i],p=new Float64Array(out*n+out),gain=i===sizes.length-2?(out===1?.5:.01):1;for(let j=0;j<out*n;j++)p[j]=normal()*gain*Math.sqrt(2/(n+out));return {n,out,p}})}
 forward(x){let activations=[x];for(let i=0;i<this.layers.length;i++){let {n,out,p}=this.layers[i],y=new Float64Array(out),hidden=i<this.layers.length-1;for(let j=0;j<out;j++){let v=p[n*out+j],k=j*n;for(let t=0;t<n;t++)v+=p[k+t]*x[t];y[j]=hidden&&v<0?Math.expm1(v):v}activations.push(y);x=y}return {y:x,activations}}
 grads(){return this.layers.map(l=>new Float64Array(l.p.length))}
 backward(cache,dy,g,needInputGrad=true){let a=cache.activations;for(let i=this.layers.length-1;i>=0;i--){let {n,out,p}=this.layers[i],x=a[i],y=a[i+1],dx=new Float64Array(n),gg=g[i];for(let j=0;j<out;j++){let v=dy[j]*(i<this.layers.length-1&&y[j]<0?y[j]+1:1),off=j*n;gg[n*out+j]+=v;for(let k=0;k<n;k++){gg[off+k]+=v*x[k];if(i!==0||needInputGrad)dx[k]+=p[off+k]*v}}dy=dx}return dy}
 get count(){return this.layers.reduce((s,l)=>s+l.p.length,0)}
 export(){return {sizes:[...this.sizes],layers:this.layers.map(l=>Array.from(l.p))}}
 load(data){if(JSON.stringify(data?.sizes)!==JSON.stringify(this.sizes)||data.layers?.length!==this.layers.length||!this.layers.every((l,i)=>Array.isArray(data.layers[i])&&data.layers[i].length===l.p.length&&data.layers[i].every(Number.isFinite)))throw Error('Incompatible network weights');this.layers.forEach((l,i)=>l.p.set(data.layers[i]));}
}
export class Adam {
 constructor(net){this.m=net.grads();this.v=net.grads();this.t=0}
 step(net,g,lr,batch){let sum=0;for(let row of g)for(let x of row)sum+=(x/batch)**2;const factor=Math.min(1,.5/(Math.sqrt(sum)+1e-12))/batch;this.t++;const c1=1-.9**this.t,c2=1-.999**this.t;for(let i=0;i<g.length;i++){let p=net.layers[i].p,m=this.m[i],v=this.v[i];for(let j=0;j<p.length;j++){let x=g[i][j]*factor;m[j]=.9*m[j]+.1*x;v[j]=.999*v[j]+.001*x*x;p[j]-=lr*(m[j]/c1)/(Math.sqrt(v[j]/c2)+1e-8)}}}
}
export function prepareAdvantages(rows){let gae=0,next=0;for(let i=rows.length-1;i>=0;i--){let r=rows[i],keep=r.done?0:1;gae=r.reward+.99*next*keep-r.v+.99*.95*keep*gae;r.adv=gae;r.ret=gae+r.v;next=r.v}let mean=rows.reduce((s,r)=>s+r.adv,0)/rows.length,sd=Math.sqrt(rows.reduce((s,r)=>s+(r.adv-mean)**2,0)/rows.length+1e-8);for(let r of rows)r.adv=(r.adv-mean)/sd;}
export class PPO {
 constructor(architecture="small"){if(!Object.hasOwn(ARCHITECTURES,architecture))throw Error("Unsupported architecture");this.architecture=architecture;const spec=ARCHITECTURES[architecture];this.actor=new MLP(spec.actor);this.critic=new MLP(spec.critic);this.actorAdam=new Adam(this.actor);this.criticAdam=new Adam(this.critic);this.std=.45;this.rows=[];this.updates=0;this.minibatches=0;this.job=null;this.progress=null;this.stats=null}
 logp(a,m){let s=0;for(let i=0;i<A;i++)s-=.5*((a[i]-m[i])/this.std)**2+Math.log(this.std*Math.sqrt(2*Math.PI));return s}
 act(obs,explore=false){let x=features(obs),m=this.actor.forward(x).y,a=Array.from(m,v=>v+(explore?this.std*normal():0));return {x,a,old:this.logp(a,m),v:this.critic.forward(x).y[0]}}
 add(t,reward,done){if(!Number.isFinite(reward))throw Error('Nonfinite reward');this.rows.push({...t,reward,done})}
 *optimize(rows,lr,epochs=4,minibatch=64){prepareAdvantages(rows);
 let count=0,lossA=0,lossV=0,seen=0,total=epochs*Math.ceil(rows.length/minibatch);for(let epoch=0;epoch<epochs;epoch++){let order=rows.map((_,i)=>i);for(let i=order.length-1;i>0;i--){let j=Math.floor(Math.random()*(i+1));[order[i],order[j]]=[order[j],order[i]]}for(let start=0;start<order.length;start+=minibatch){let ids=order.slice(start,start+minibatch),ga=this.actor.grads(),gv=this.critic.grads();let processed=0;for(let id of ids){let r=rows[id],ac=this.actor.forward(r.x),vc=this.critic.forward(r.x),ratio=Math.exp(clamp(this.logp(r.a,ac.y)-r.old,-20,20)),active=!(r.adv>0&&ratio>1.2)&&!(r.adv<0&&ratio<.8);let dy=Float64Array.from(ac.y,(v,j)=>active?-ratio*r.adv*(r.a[j]-v)/(this.std*this.std):0);if(active)this.actor.backward(ac,dy,ga,false);let err=vc.y[0]-r.ret;this.critic.backward(vc,[err],gv,false);lossA-=Math.min(ratio*r.adv,clamp(ratio,.8,1.2)*r.adv);lossV+=.5*err*err;seen++;processed++;if(this.architecture==='large'&&processed%8===0&&processed<ids.length){this.progress={count,total,processed,batchSize:ids.length};yield this.progress}}this.actorAdam.step(this.actor,ga,lr,ids.length);this.criticAdam.step(this.critic,gv,lr,ids.length);this.minibatches++;count++;this.stats={actorLoss:lossA/seen,criticLoss:lossV/seen};this.progress={count,total};yield this.progress}}
 this.updates++;
 }
 beginUpdate(lr,{epochs=4,minibatch=64}={}){if(this.job||!this.rows.length)return false;if(!Number.isFinite(lr)||lr<=0)throw Error('Invalid learning rate');if(![1,2,4].includes(epochs)||![64,128,256,512].includes(minibatch))throw Error('Invalid PPO workload');if(!this.rows.at(-1).done)throw Error('PPO requires complete episodes');let rows=this.rows;this.rows=[];this.progress={count:0,total:epochs*Math.ceil(rows.length/minibatch)};this.job=this.optimize(rows,lr,epochs,minibatch);return true}
 advanceUpdate(){if(!this.job)return false;let n=this.job.next();if(n.done){this.job=null;this.progress=null;return false}return true}
 cancelUpdate(){this.rows=[];this.job=null;this.progress=null} // completed minibatch changes are kept
 update(lr,options){this.beginUpdate(lr,options);while(this.advanceUpdate()){} }
 export(){return {format:'mini-pupper-ppo-mlp-v1',architecture:this.architecture,algorithm:'PPO-Gaussian-Adam',observations:N,actions:A,activation:'ELU',std:this.std,updates:this.updates,actor:this.actor.export(),critic:this.critic.export(),featureScaling:'gyro*.2; velocity*.1; clip[-3,3]'}}
 static from(data){if(data?.format!=='mini-pupper-ppo-mlp-v1'||data.std!==.45||data.activation!=='ELU')throw Error('Not a compatible PPO checkpoint');const architecture=Object.keys(ARCHITECTURES).find(k=>sameSizes(data.actor?.sizes,ARCHITECTURES[k].actor)&&sameSizes(data.critic?.sizes,ARCHITECTURES[k].critic));if(!architecture||(data.architecture!==undefined&&data.architecture!==architecture))throw Error('Incompatible actor/critic architecture');let p=new PPO(architecture);p.actor.load(data.actor);p.critic.load(data.critic);p.updates=Number.isSafeInteger(data.updates)&&data.updates>=0?data.updates:0;return p}
}
export function reward(prev,cur,action,last,hold,aw,dt=.02){let fallen=cur.cos<Math.cos(25*Math.PI/180)||cur.z<.048,stable=cur.cos>Math.cos(12*Math.PI/180)&&cur.z>.05&&cur.rms<10*Math.PI/180&&cur.gyro<.8;let h=stable?hold+1:0,done=h>=25;let t={upright:aw.u*(cur.cos-prev.cos),height:aw.h*(Math.min(cur.z,.0724)-Math.min(prev.z,.0724)),fallen:fallen?-aw.f*dt:0,stand:!fallen?Math.exp(-(cur.rms**2)/.1)*dt:0,smooth:-aw.a*action.reduce((s,x,i)=>s+(x-last[i])**2,0)*dt,velocity:-.0005*cur.jv2*dt,success:done?aw.b:0};return {t,r:Object.values(t).reduce((s,x)=>s+x,0),hold:h,done}}
