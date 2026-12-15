// One independent WASM instance per worker. Each batch uses one immutable policy snapshot.
export class RolloutPool {
  constructor(n,makeWorker=()=>new Worker(new URL('./simulation-worker.js',import.meta.url),{type:'module'})){
    this.slots=[];this.closed=false;this.sequence=0;
    try{for(let i=0;i<n;i++){const w=makeWorker();const slot={w,pending:null};this.slots.push(slot);w.onmessage=({data})=>{const p=slot.pending;if(!p)return;if(data.type==='progress'&&data.id===p.id){p.progress?.(data,i);return}if(data.type==='error'&&(data.id===p.id||p.id===undefined)){slot.pending=null;p.reject(Error(data.message));return}if((data.type==='ready'&&p.id===undefined)||(data.type==='result'&&data.id===p.id)){slot.pending=null;p.resolve(data)}};w.onerror=e=>{const p=slot.pending;slot.pending=null;p?.reject(Error(e.message||'Worker failed'))};w.onmessageerror=()=>{const p=slot.pending;slot.pending=null;p?.reject(Error('Worker message decoding failed'))};}}catch(e){this.close();throw e}
  }
  request(slot,msg,progress){return new Promise((resolve,reject)=>{if(this.closed)return reject(Error('Worker pool closed'));if(slot.pending)return reject(Error('Worker already busy'));slot.pending={id:msg.id,resolve,reject,progress};try{slot.w.postMessage(msg)}catch(e){slot.pending=null;reject(e)}})}
  async ready(){await Promise.all(this.slots.map(s=>this.request(s,{type:'init'})))}
  async collect(options,progress){const id=++this.sequence;return Promise.all(this.slots.map((s,i)=>this.request(s,{...options,type:'rollout',id,workerIndex:i,rewardMonitor:i===0,preview:!!options.preview&&i<(options.previewWorkers||1),previewIntervalMs:options.previewIntervalMs||150},progress)))}
  close(){this.closed=true;for(const s of this.slots){s.w.terminate();s.pending?.reject(Error('Training stopped'));s.pending=null;}}
}
// GAE resets at every episode boundary; never interleave workers' transitions.
export function combineRollouts(results){const rows=[],episodes=[];let steps=0;for(const r of results){if(r.rows.length!==r.steps||!r.rows.at(-1)?.done||r.rows.filter(x=>x.done).length!==r.episodes.length)throw Error('Incomplete worker rollout');rows.push(...r.rows);episodes.push(...r.episodes);steps+=r.steps;}return {rows,episodes,steps};}
