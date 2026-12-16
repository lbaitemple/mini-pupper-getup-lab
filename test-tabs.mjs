import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {PPO as Classic} from './classic/ppo.js';
import {PPO as Latest} from './webgpu/ppo.js';
import {checkpointPayload,checkpointFilename,readEditionCheckpoint} from './edition-checkpoint.js';
for(const arch of ['small','large']){
 const classic=new Classic(arch),latest=new Latest(arch), c=checkpointPayload(classic.export(),'classic'), w=checkpointPayload(latest.export(),'webgpu');
 assert.deepEqual(Classic.from(readEditionCheckpoint(c,'classic')).actor.export(),classic.actor.export());
 assert.deepEqual(Latest.from(readEditionCheckpoint(w,'webgpu')).critic.export(),latest.critic.export());
 assert.throws(()=>readEditionCheckpoint(w,'classic'),/matching tab/);
 assert.throws(()=>readEditionCheckpoint(c,'webgpu'),/matching tab/);
 assert.equal(readEditionCheckpoint(classic.export(),'webgpu').architecture,arch);
 assert.notEqual(checkpointFilename('classic',arch,100),checkpointFilename('webgpu',arch,100));
}
for(const edition of ['classic','webgpu']){
 const s=readFileSync(new URL(`./${edition}/main.js`,import.meta.url),'utf8');
 assert.match(s,/window\.labSetActive/);assert.match(s,/if\(!labTabActive\)/);assert.match(s,/checkpointPayload\(ppo\.export\(\),EDITION\)/);
}
console.log('Both architectures: edition-specific checkpoint round-trip, cross-edition rejection, legacy import, filename isolation, and tab lifecycle hooks passed');

// Exercise the real tab controller without the WASM or a browser driver.
import vm from 'node:vm';
const elements=new Map(), calls=[];
for(const e of ['webgpu','classic']){
 const mk=()=>({handlers:{},attrs:{},addEventListener(k,fn){this.handlers[k]=fn},setAttribute(k,v){this.attrs[k]=v},getAttribute(k){return this.attrs[k]??null},focus(){this.focused=true}});
 elements.set('tab-'+e,mk());elements.set('panel-'+e,mk());const f=mk();f.dataset={src:`./${e}/index.html`};f.contentWindow={labSetActive(v){calls.push([e,v]);return true}};elements.set('lab-'+e,f);
}
elements.set('tab-status',{textContent:''});elements.get('lab-webgpu').attrs.src='./webgpu/index.html';
vm.runInNewContext(readFileSync(new URL('./tabs.js',import.meta.url),'utf8'),{document:{getElementById(id){return elements.get(id)}}});
const click=e=>elements.get('tab-'+e).handlers.click();
click('classic');assert.deepEqual(calls.pop(),['webgpu',false]);assert.equal(elements.get('lab-classic').attrs.src,'./classic/index.html');assert.equal(elements.get('panel-webgpu').hidden,true);elements.get('lab-classic').handlers.load();assert.deepEqual(calls.pop(),['classic',true]);
click('webgpu');assert.deepEqual(calls.slice(-2),[['classic',false],['webgpu',true]]);assert.equal(elements.get('panel-classic').hidden,true);assert.equal(elements.get('lab-classic').attrs.src,'./classic/index.html');
elements.get('lab-webgpu').contentWindow.labSetActive=()=>false;click('classic');assert.equal(elements.get('panel-webgpu').hidden,false);assert.match(elements.get('tab-status').textContent,/benchmark/);
console.log('Tab controller: lazy loading, retained frame, pause on switch, and benchmark guard passed');
