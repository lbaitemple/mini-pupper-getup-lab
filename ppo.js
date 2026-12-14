export const N=45,A=12;
export const clamp=(x,a,b)=>Math.max(a,Math.min(b,x));
export function normal(){return Math.sqrt(-2*Math.log(Math.max(1e-12,Math.random())))*Math.cos(2*Math.PI*Math.random())}
export const dot=(w,x,offset=0)=>x.reduce((s,v,i)=>s+w[offset+i]*v,0);
export class PPO {
 constructor(){this.w=Float64Array.from({length:A*(N+1)},()=>.005*normal());this.v=new Float64Array(N+1);this.std=.45;this.rows=[];this.updates=0}
 features(obs){return [...obs.map((x,i)=>clamp(i<3?x*.2:i>=21&&i<33?x*.1:x,-3,3)),1]}
 mean(x){return Array.from({length:A},(_,a)=>dot(this.w,x,a*(N+1)))}
 logp(a,m){return a.reduce((s,x,i)=>s-.5*((x-m[i])/this.std)**2-Math.log(this.std*Math.sqrt(2*Math.PI)),0)}
 act(obs,explore){let x=this.features(obs),m=this.mean(x),a=m.map(v=>v+(explore?this.std*normal():0));return {x,a,old:this.logp(a,m),v:dot(this.v,x)}}
 add(t,reward,done){this.rows.push({...t,reward,done})}
 update(lr){let rows=this.rows;if(!rows.length)return;let gae=0,next=0;for(let i=rows.length-1;i>=0;i--){let r=rows[i],keep=r.done?0:1;gae=r.reward+.99*next*keep-r.v+.99*.95*keep*gae;r.adv=gae;r.ret=gae+r.v;next=r.v}let mean=rows.reduce((s,r)=>s+r.adv,0)/rows.length,sd=Math.sqrt(rows.reduce((s,r)=>s+(r.adv-mean)**2,0)/rows.length+1e-8);for(let r of rows)r.adv=(r.adv-mean)/sd;
 for(let epoch=0;epoch<4;epoch++){let order=rows.map((_,i)=>i);for(let i=order.length-1;i>0;i--){let j=Math.floor(Math.random()*(i+1));[order[i],order[j]]=[order[j],order[i]]}for(let start=0;start<order.length;start+=64){let ids=order.slice(start,start+64),gw=new Float64Array(this.w.length),gv=new Float64Array(this.v.length);for(let id of ids){let r=rows[id],m=this.mean(r.x),ratio=Math.exp(clamp(this.logp(r.a,m)-r.old,-12,12)),active=!(r.adv>0&&ratio>1.2)&&!(r.adv<0&&ratio<.8);if(active)for(let a=0;a<A;a++){let c=ratio*r.adv*(r.a[a]-m[a])/(this.std**2);for(let j=0;j<=N;j++)gw[a*(N+1)+j]+=c*r.x[j]}let err=clamp(r.ret-dot(this.v,r.x),-10,10);for(let j=0;j<=N;j++)gv[j]+=err*r.x[j]}for(let j=0;j<this.w.length;j++)this.w[j]+=lr*clamp(gw[j]/ids.length,-1,1);for(let j=0;j<this.v.length;j++)this.v[j]+=lr*clamp(gv[j]/ids.length,-1,1)}}this.rows=[];this.updates++}
}
export function reward(prev,cur,action,last,hold,aw,dt=.02){let fallen=cur.cos<Math.cos(25*Math.PI/180)||cur.z<.048,stable=cur.cos>Math.cos(12*Math.PI/180)&&cur.z>.05&&cur.rms<10*Math.PI/180&&cur.gyro<.8;let h=stable?hold+1:0,done=h>=25;let t={upright:aw.u*(cur.cos-prev.cos),height:aw.h*(Math.min(cur.z,.0724)-Math.min(prev.z,.0724)),fallen:fallen?-aw.f*dt:0,stand:!fallen?Math.exp(-(cur.rms**2)/.1)*dt:0,smooth:-aw.a*action.reduce((s,x,i)=>s+(x-last[i])**2,0)*dt,velocity:-.0005*cur.jv2*dt,success:done?aw.b:0};return {t,r:Object.values(t).reduce((s,x)=>s+x,0),hold:h,done}}
