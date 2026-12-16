import loadMujoco from '@mujoco/mujoco';
import wasmURL from '@mujoco/mujoco/mujoco.wasm?url';
import modelXML from './sku1.xml?raw';
import contract from './sku1-stand.json';
import {PPO} from './ppo.js';
import {SCALE,BROWSER_DECODER,observe,resetPhysics,advancePhysics,choosePose} from './rollout-core.js';
let mj,m,d,policy;
const stand=contract.stand_policy_rad,standJ=contract.stand_joint_rad;
let initializing;
async function init(){if(!initializing)initializing=(async()=>{mj=await loadMujoco({locateFile:(name,prefix)=>name.endsWith('.wasm')?wasmURL:prefix+name});m=mj.MjModel.from_xml_string(modelXML);d=new mj.MjData(m);if(m.nq!==19||m.nu!==12)throw Error('Unexpected worker model dimensions')})();await initializing;}
self.onmessage=async({data:msg})=>{try{
  await init();if(msg.type==='init'){self.postMessage({type:'ready'});return;}
  if(msg.type!=='rollout')throw Error('Unknown worker request');
  if(!policy||policy.architecture!==msg.checkpoint.architecture)policy=PPO.from(msg.checkpoint);else{policy.actor.load(msg.checkpoint.actor);policy.critic.load(msg.checkpoint.critic);}
  const p=policy,episodes=[],rows=[];let steps=0,lastReport=performance.now(),lastRewardReport=lastReport,previewInterval=Math.max(50,msg.previewIntervalMs||150);
  for(let e=0;e<msg.episodes;e++){
    const pose=choosePose(msg.curriculum);let {previous,lastAction}=resetPhysics(mj,m,d,stand,standJ,pose,msg.randomized),hold=0,ret=0,history=[],terms={};
    for(let step=0;;step++){
      const rec=p.act(observe(d,previous,step,lastAction),true),r=advancePhysics(mj,m,d,stand,SCALE,BROWSER_DECODER,rec.a,lastAction,previous,hold,step,msg.weights);rows.push({...rec,reward:r.reward,done:r.done});steps++;ret+=r.reward;previous=r.current;lastAction=r.action;hold=r.hold;terms=r.terms;if(msg.rewardMonitor)history.push([r.reward,ret]);
      const now=performance.now();
      const sendReward=msg.rewardMonitor&&(now-lastRewardReport>=500||r.done);
      if(now-lastReport>=(msg.preview?previewInterval:500)||sendReward||r.done){
        lastReport=now;
        const report={type:'progress',id:msg.id,steps,completed:e+(r.done?1:0),workerIndex:msg.workerIndex};
        if(sendReward){lastRewardReport=now;report.rewardMonitor={episode:e+1,pose,cos:Number.isFinite(previous.cos)?previous.cos:null,z:Number.isFinite(previous.z)?previous.z:null,step:step+1,ret,terms,history,done:r.done,ok:r.ok,bad:r.bad};}
        if(msg.preview&&!r.bad)report.preview={workerIndex:msg.workerIndex,pose,qpos:Array.from(d.qpos),qvel:Array.from(d.qvel),ctrl:Array.from(d.ctrl),step:step+1,ret,hold,terms,done:r.done,ok:r.ok};
        self.postMessage(report);
      }
      if(r.done){episodes.push({ret,ok:r.ok,pose,steps:step+1,bad:r.bad});break;}
    }
  }
  self.postMessage({type:'result',id:msg.id,rows,episodes,steps});
}catch(e){self.postMessage({type:'error',id:msg.id,message:String(e.stack||e)});}};
