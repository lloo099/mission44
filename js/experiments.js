const experiments=(()=>{
  'use strict';
  const TAU=2*Math.PI;
  // Characteristic fringe spacing in microarcseconds, for 1.3 mm and a projected baseline in km.
  function angle(km) {
    return 1.3e-3/(km*1e3)*(180/Math.PI)*3600*1e6;
  }

  // A deliberately simple, asymmetric ring. Each knot is blurred with a circular
  // Gaussian. All coordinates are in microarcseconds, frequencies in cycles/µas.
  const sigma=3.4;
  const ring = Array.from({length:96},(_,j)=>{
    const a=TAU*j/96;
    return {x:21*Math.cos(a),y:21*Math.sin(a),brightness:1+.42*Math.sin(a)-.16*Math.cos(a)};
  });
  function sky(size) {
    const frame=new Float32Array(size*size);
    for (const p of ring) {
      const radius=Math.ceil(4*sigma*size/120);
      const x0=Math.round((p.x/120+.5)*size),y0=Math.round((p.y/120+.5)*size);
      for(let y=Math.max(0,y0-radius);y<Math.min(size,y0+radius+1);y++){
        for(let x=Math.max(0,x0-radius);x<Math.min(size,x0+radius+1);x++){
          const r2=(((x+.5)/size-.5)*120-p.x)**2+(((y+.5)/size-.5)*120-p.y)**2;
          frame[y*size+x]+=p.brightness*Math.exp(-r2/(2*sigma*sigma));
        }
      }
    }
    return frame;
  }
  // Sample Fourier visibilities along uniformly spaced spokes. Sum both conjugates
  // using a real projection table, with a radial weight for polar integration.
  // This produces a dirty image, without deconvolution or any image prior.
  function dirtyImage(km,directions,size) {
    const frame=new Float32Array(size*size);
    const radial=16;
    const maxFrequency=1/angle(km);
    const half=400; // +/-100 µas, at quarter-microarcsecond spacing
    for (let k=0;k<directions;k++){
      const phi=(k+.15)*Math.PI/directions;
      const u=Math.cos(phi),v=Math.sin(phi);
      const stripe=new Float64Array(2*half+1);
      for(let j=1;j<=radial;j++){
        const omega=TAU*maxFrequency*j/radial;
        const weight=j*Math.exp(-.5*(omega*sigma)**2);
        let re=0,im=0;
        for(const p of ring){
          const phase=omega*(u*p.x+v*p.y);
          re+=p.brightness*Math.cos(phase);
          im-=p.brightness*Math.sin(phase);
        }
        for(let t=0;t<stripe.length;t++){
          const a=omega*(t-half)/4;
          stripe[t]+=weight*(re*Math.cos(a)-im*Math.sin(a));
        }
      }
      for(let y=0;y<size;y++){
        const offset=half+480*((y+.5)/size-.5)*v;
        for(let x=0;x<size;x++){
          const t=offset+480*((x+.5)/size-.5)*u;
          const i=Math.floor(t);
          frame[y*size+x]+=stripe[i]+(t-i)*(stripe[i+1]-stripe[i]);
        }
      }
    }
    return frame;
  }
  function loadProfile(count,duty,sync) {
    const mean = Math.round(count*duty/100);
    const bins = Array.from({length:100},(_,i)=>sync?(i<duty?count:0):mean);
    return {mean,peak:Math.max(...bins),bins};
  }
  // Fixed classroom examples, not a forecast or a sample from GenCast.
  const speeds = [25,38,31,27,34,30,18,27,44,19,33,21,34,13,38,26,42,28,17,22,32,18,35,28,12,
    29,30,23,21,36,19,25,41,32,27,28,45,30,38,24,26,10,14,37,32,17,24,27,26,31];
  function exceedance(threshold) {
    const hits=speeds.filter(value=>value>=threshold).length;
    return {hits,percent:100*hits/speeds.length};
  }
  return {angle,sky,dirtyImage,loadProfile,speeds,exceedance};
})();
