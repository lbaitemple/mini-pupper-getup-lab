// Physics helpers shared by the interactive viewer and headless training workers.
import {clamp,reward} from './ppo.js';
import {decodeTarget} from './policy-adapter.js';
import {POLICY_DT,MAX_EPISODE_STEPS} from './reward-chart.js';
export const SCALE=Array.from({length:12},(_,i)=>i%3===0?1.57:Math.PI);
export const BROWSER_DECODER={action_filter_alpha:.75,bounds:{lo:[-.3979,-2.7,-2.7,-.4677,-2.7,-2.7,-.5288,-2.7,-2.7,-.3857,-2.7,-2.7],hi:[.4381,2.7,2.7,.3142,2.7,2.7,.3944,2.7,2.7,.4869,2.7,2.7],tendon_coefs:[[-1,1],[1,-1],[-1,1],[1,-1]],calf_range:[[-1.4405,1.0954],[-1.0954,1.4405],[-1.5697,1.0954],[-1.0954,1.5697]]}};
export function readState(d,stand){const q=d.qpos,v=d.qvel,r=d.xmat;const pos=Array.from(d.actuator_length,(x,i)=>x-stand[i]),vel=Array.from(d.actuator_velocity);return {cos:clamp(r[17],-1,1),z:q[2],rms:Math.sqrt(pos.reduce((s,x)=>s+x*x,0)/12),gyro:Math.hypot(...v.slice(3,6)),jv2:Array.from(v.slice(6)).reduce((s,x)=>s+x*x,0),pos,vel};}
export function observe(d,s,step,lastAction,phase=4){const r=d.xmat,phi=Math.min(step*POLICY_DT/phase,1);return [...d.qvel.slice(3,6),-r[15],-r[16],-r[17],phi,Math.sin(2*Math.PI*phi),Math.cos(2*Math.PI*phi),...s.pos,...s.vel,...lastAction];}
export function resetPhysics(mj,m,d,stand,standJ,pose,randomized,scale=SCALE){
  mj.mj_resetData(m,d);d.qpos.set([0,0,.08,1,0,0,0,...standJ]);
  if(randomized&&pose!=='0'){const limits=[[-.3979,.4381],null,[-1.4405,1.0954],[-.4677,.3142],null,[-1.0954,1.4405],[-.5288,.3944],null,[-1.5697,1.0954],[-.3857,.4869],null,[-1.0954,1.5697]];for(let i=0;i<12;i++){const span=i%3===0?.18:.45;const q=standJ[i]+(Math.random()*2-1)*span;d.qpos[7+i]=limits[i]?clamp(q,...limits[i]):q;}}
  const angle=(pose==='nose'?75:+pose)*Math.PI/180;d.qpos.set([Math.cos(angle/2),pose==='nose'?0:Math.sin(angle/2),pose==='nose'?Math.sin(angle/2):0,0],3);d.ctrl.set(stand);mj.mj_forward(m,d);
  let bottom=Infinity;const types=m.geom_type,sizes=m.geom_size,ct=m.geom_contype,ca=m.geom_conaffinity,mat=d.geom_xmat,positions=d.geom_xpos;
  for(let i=0;i<m.ngeom;i++){const type=types[i];if(type===0||(!ct[i]&&!ca[i]))continue;let [a,b,c]=sizes.slice(3*i,3*i+3),j=9*i,rx=mat[j+6],ry=mat[j+7],rz=mat[j+8],extent=type===2?a:type===3?a+b*Math.abs(rz):type===5?a*Math.hypot(rx,ry)+b*Math.abs(rz):type===6?a*Math.abs(rx)+b*Math.abs(ry)+c*Math.abs(rz):0;bottom=Math.min(bottom,positions[3*i+2]-extent);}
  if(Number.isFinite(bottom))d.qpos[2]+=.002-bottom;if(randomized&&pose!=='0')d.qpos[2]=Math.max(d.qpos[2],.08);mj.mj_forward(m,d);const previous=readState(d,stand);d.ctrl.set(Array.from(d.actuator_length));return {previous,lastAction:previous.pos.map((v,i)=>v/scale[i])};
}
export function advancePhysics(mj,m,d,stand,scale,meta,raw,lastAction,previous,hold,step,aw){
  const decoded=decodeTarget(raw,lastAction,stand,scale,meta);d.ctrl.set(decoded.target);for(let j=0;j<20;j++)mj.mj_step(m,d);mj.mj_forward(m,d);
  const current=readState(d,stand),bad=![current.z,current.cos,current.rms,current.gyro,current.jv2,...current.pos,...current.vel].every(Number.isFinite)||Math.abs(current.z)>2;
  const rr=bad?{t:{},r:-10,hold:0,done:false}:reward(previous,current,decoded.action,lastAction,hold,aw);
  return {current,action:decoded.action,hold:rr.hold,terms:rr.t,reward:rr.r,done:rr.done||step+1>=MAX_EPISODE_STEPS||bad,ok:rr.done&&!bad,bad};
}
export function choosePose(curriculum){const a=curriculum==='back'?['180']:curriculum==='easy'?['45','90','-90']:curriculum==='warmup'?['15','-15','30','-30','45']:['45','90','-90','135','180','nose'];return a[Math.floor(Math.random()*a.length)];}
