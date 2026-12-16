// MuJoCo matrices are row-major; quaternions are scalar-first (w,x,y,z).
export function quatMatrix(q){
  const [w,x,y,z]=q, n=Math.hypot(w,x,y,z);
  if(!Number.isFinite(n)||n<1e-12)throw Error('Invalid local geometry quaternion');
  const a=w/n,b=x/n,c=y/n,d=z/n;
  return [1-2*(c*c+d*d),2*(b*c-a*d),2*(b*d+a*c),2*(b*c+a*d),1-2*(b*b+d*d),2*(c*d-a*b),2*(b*d-a*c),2*(c*d+a*b),1-2*(b*b+c*c)];
}
export function compose(p,r,lp,lq){
  const l=quatMatrix(lq),pos=Array.from({length:3},(_,i)=>p[i]+r[3*i]*lp[0]+r[3*i+1]*lp[1]+r[3*i+2]*lp[2]);
  const mat=Array.from({length:9},(_,k)=>{let i=Math.floor(k/3),j=k%3;return r[3*i]*l[j]+r[3*i+1]*l[3+j]+r[3*i+2]*l[6+j]});
  if(![...pos,...mat].every(Number.isFinite))throw Error('Nonfinite geometry transform');
  return {pos,mat};
}
export function geometryTransforms(d,items){
  const bp=d.xpos,br=d.xmat;
  // Read all WASM buffers as ordinary arrays before touching rendering APIs.
  const p=bp&&Array.from(bp),r=br&&Array.from(br);
  if(p&&r){try{return items.map(g=>compose(p.slice(3*g.body,3*g.body+3),r.slice(9*g.body,9*g.body+9),g.lp,g.lq))}catch(e){console.warn('Body transform path failed; trying geom world transforms:',e.message)}}
  const gp=Array.from(d.geom_xpos||[]),gr=Array.from(d.geom_xmat||[]);
  return items.map(g=>{let pos=gp.slice(3*g.id,3*g.id+3),mat=gr.slice(9*g.id,9*g.id+9);if(pos.length!==3||mat.length!==9||![...pos,...mat].every(Number.isFinite))throw Error('Invalid world transform for geom '+g.id);return {pos,mat}});
}
