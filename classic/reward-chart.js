// Simulation clock: one policy decision every 20 ms; a maximum of 400 decisions.
export const POLICY_DT = 0.02;
export const MAX_EPISODE_STEPS = 400;
export const MAX_EPISODE_SECONDS = POLICY_DT * MAX_EPISODE_STEPS;
export function drawRewardChart(canvas, history) {
  const ctx = canvas?.getContext('2d'); if (!ctx) return;
  const W = canvas.width, H = canvas.height;
  const left = 48, right = W-16, top = 28, bottom = H-42;
  const values = [0, ...history.slice(0, MAX_EPISODE_STEPS).map(row => row[1])];
  const lo = Math.min(0, ...values), hi = Math.max(1, ...values);
  const x = step => left + (right-left)*step/MAX_EPISODE_STEPS;
  const y = value => bottom - (bottom-top)*(value-lo)/(hi-lo);
  ctx.clearRect(0,0,W,H);
  ctx.font = '12px system-ui'; ctx.fillStyle = '#a0b2c7';
  ctx.textAlign = 'left'; ctx.fillText('Cumulative reward',8,15);
  ctx.strokeStyle = '#34465a'; ctx.lineWidth = 1;
  for(let i=0;i<=4;i++){
    const t=lo+(hi-lo)*i/4, py=y(t);
    ctx.beginPath();ctx.moveTo(left,py);ctx.lineTo(right,py);ctx.stroke();
    ctx.textAlign='right';ctx.fillText(t.toFixed(1),left-7,py+4);
  }
  for(let s=0;s<=MAX_EPISODE_STEPS;s+=100){
    const px=x(s);ctx.beginPath();ctx.moveTo(px,top);ctx.lineTo(px,bottom);ctx.stroke();
    ctx.textAlign='center';ctx.fillText(String(s*POLICY_DT),px,bottom+16);
  }
  ctx.fillText('Simulation time (s)',(left+right)/2,H-7);
  ctx.strokeStyle='#57d6ba';ctx.fillStyle='#57d6ba';ctx.lineWidth=2;
  ctx.beginPath();values.forEach((v,s)=>s?ctx.lineTo(x(s),y(v)):ctx.moveTo(x(s),y(v)));ctx.stroke();
  const end=values.length-1;ctx.beginPath();ctx.arc(x(end),y(values[end]),3,0,2*Math.PI);ctx.fill();
  ctx.textAlign='left';
}
