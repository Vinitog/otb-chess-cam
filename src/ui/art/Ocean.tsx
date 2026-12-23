import { useEffect, useRef } from 'react';

/**
 * The water behind everything. A small WebGL shader draws light shafts, surface ripples and drifting
 * plankton for a given depth; the CSS gradient underneath is the fallback when WebGL is missing.
 *
 * It must never compete with the vision engine for the phone's time, so it renders at a fraction of
 * the screen's resolution, is capped at 30 fps, stops while the page is hidden, and with `still` set
 * draws only while the depth is changing.
 */

const VERT = 'attribute vec2 p;void main(){gl_Position=vec4(p,0.,1.);}';

const FRAG = `
#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif
uniform vec2 res;
uniform float t;
uniform float depth;

float hash(vec2 p){p=fract(p*vec2(123.34,345.45));p+=dot(p,p+34.345);return fract(p.x*p.y);}
float noise(float x){float i=floor(x);float f=fract(x);f=f*f*(3.-2.*f);
  return mix(hash(vec2(i,7.)),hash(vec2(i+1.,7.)),f);}

vec3 ramp(float d,vec3 a,vec3 b,vec3 c,vec3 e){
  return d<.33?mix(a,b,d/.33):d<.66?mix(b,c,(d-.33)/.33):mix(c,e,(d-.66)/.34);}

float caustic(vec2 p){
  vec2 i=p;float c=1.;
  for(int k=0;k<4;k++){
    float s=t*.35*(1.-3.5/float(k+3));
    i=p+vec2(cos(s-i.x)+sin(s+i.y),sin(s-i.y)+cos(s+i.x));
    c+=1./length(vec2(p.x/(sin(i.x+s)/.045),p.y/(cos(i.y+s)/.045)));
  }
  c=1.17-pow(c/4.,1.4);
  return min(pow(abs(c),8.),1.);
}

float plankton(vec2 uv,float scale,float speed,float seed){
  vec2 g=uv*scale;g.y-=t*speed;g.x+=sin(t*.25+g.y*.6+seed)*.35;
  vec2 id=floor(g);vec2 f=fract(g)-.5;
  float h=hash(id+seed);
  if(h<.72)return 0.;
  vec2 o=vec2(hash(id+seed+1.3),hash(id+seed+2.7))*.6-.3;
  float tw=.55+.45*sin(t*(1.+h*2.)+h*40.);
  return smoothstep(.13*h,0.,length(f-o))*tw;
}

void main(){
  vec2 uv=gl_FragCoord.xy/res;
  float asp=res.x/res.y;
  vec2 q=vec2((uv.x-.5)*asp,uv.y);

  vec3 top=ramp(depth,vec3(.07,.58,.62),vec3(.035,.40,.49),vec3(.02,.20,.29),vec3(.01,.075,.11));
  vec3 bot=ramp(depth,vec3(.025,.31,.38),vec3(.015,.19,.26),vec3(.008,.085,.13),vec3(.003,.025,.04));
  vec3 col=mix(bot,top,pow(uv.y,1.25));

  float sun=1.-smoothstep(.1,.72,depth);

  // Light shafts fanning out from above the frame
  vec2 src=q-vec2(.28*asp,1.5);
  float a=src.x/max(.2,-src.y)*9.;
  float r=noise(a+t*.10)*.6+noise(a*2.3-t*.14)*.4;
  col+=vec3(.55,.95,.85)*pow(r,2.6)*sun*smoothstep(.05,1.,uv.y)*.42;

  // Ripples of the surface, only near the top
  if(sun>.01){
    vec2 cp=mod(vec2(q.x*6.,(1.-uv.y)*15.),6.2831)-31.;
    col+=vec3(.75,1.,.92)*caustic(cp)*sun*smoothstep(.45,1.,uv.y)*.30;
  }

  // Plankton: dust in the light above, its own light below
  float glow=smoothstep(.45,1.,depth);
  float pk=plankton(q,9.,.10,1.)+plankton(q,15.,.07,5.)*.7+plankton(q,5.,.13,9.)*.9;
  col+=mix(vec3(.6,.9,.85)*.20,vec3(.35,1.,.82)*.85,glow)*pk;

  col+=(hash(uv+fract(t))-.5)*.012;
  gl_FragColor=vec4(col,1.);
}`;

const FRAME_MS = 1000 / 30;

export interface OceanProps {
  /** 0 = sunlit surface, 1 = the abyss. */
  depth: number;
  /** Hold the picture still (during a game, or while the camera is being read). */
  still?: boolean;
}

interface OceanGlState {
  program: WebGLProgram;
  buffer: WebGLBuffer | null;
  uRes: WebGLUniformLocation | null;
  uTime: WebGLUniformLocation | null;
  uDepth: WebGLUniformLocation | null;
}

function clampDepth(depth: number): number {
  return Number.isFinite(depth) ? Math.min(1, Math.max(0, depth)) : 0;
}

function compile(gl: WebGLRenderingContext): WebGLProgram | null {
  const program = gl.createProgram();
  if (!program) return null;
  const shaders: WebGLShader[] = [];
  for (const [type, src] of [
    [gl.VERTEX_SHADER, VERT],
    [gl.FRAGMENT_SHADER, FRAG],
  ] as const) {
    const shader = gl.createShader(type);
    if (!shader) {
      for (const s of shaders) gl.deleteShader(s);
      gl.deleteProgram(program);
      return null;
    }
    gl.shaderSource(shader, src);
    gl.compileShader(shader);
    gl.attachShader(program, shader);
    shaders.push(shader);
  }
  gl.linkProgram(program);
  const linked = Boolean(gl.getProgramParameter(program, gl.LINK_STATUS));
  for (const s of shaders) {
    gl.detachShader(program, s);
    gl.deleteShader(s);
  }
  if (!linked) {
    gl.deleteProgram(program);
    return null;
  }
  return program;
}

function initGl(gl: WebGLRenderingContext): OceanGlState | null {
  const program = compile(gl);
  if (!program) return null;
  const buffer = gl.createBuffer();
  gl.useProgram(program);
  gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  const loc = gl.getAttribLocation(program, 'p');
  gl.enableVertexAttribArray(loc);
  gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
  return {
    program,
    buffer,
    uRes: gl.getUniformLocation(program, 'res'),
    uTime: gl.getUniformLocation(program, 't'),
    uDepth: gl.getUniformLocation(program, 'depth'),
  };
}

export function Ocean({ depth, still = false }: OceanProps) {
  const clampedDepth = clampDepth(depth);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const targetRef = useRef(clampedDepth);
  const stillRef = useRef(still);
  const wakeRef = useRef<() => void>(() => {});
  targetRef.current = clampedDepth;
  stillRef.current = still;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const gl = canvas.getContext('webgl', {
      alpha: false,
      antialias: false,
      depth: false,
      powerPreference: 'low-power',
    });
    if (!gl) return;
    let glState = initGl(gl);
    if (!glState) return;

    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)');
    let raf = 0;
    let last = 0;
    let time = 12;
    let shown = targetRef.current;
    let contextLost = false;

    const draw = () => {
      if (!glState || contextLost || gl.isContextLost()) return;
      gl.uniform2f(glState.uRes, canvas.width, canvas.height);
      gl.uniform1f(glState.uTime, time);
      gl.uniform1f(glState.uDepth, shown);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    };

    const frame = (now: number) => {
      raf = 0;
      if (document.hidden || contextLost || !glState || gl.isContextLost()) return;
      const dt = now - last;
      if (dt < FRAME_MS - 4) {
        raf = requestAnimationFrame(frame);
        return;
      }
      last = now;
      const step = Math.min(dt, 100) / 1000;
      const gap = targetRef.current - shown;
      const settled = Math.abs(gap) < 0.002;
      shown = settled || reduced.matches ? targetRef.current : shown + gap * Math.min(1, step * 4);
      // Sinking makes the water rush past
      time += step * (1 + Math.min(4, Math.abs(gap) * 12));
      draw();
      canvas.dataset.ready = 'true';
      if (!(settled && stillRef.current) && !reduced.matches) raf = requestAnimationFrame(frame);
    };

    const wake = () => {
      if (!raf && !document.hidden && !contextLost && glState && !gl.isContextLost()) {
        raf = requestAnimationFrame(frame);
      }
    };
    wakeRef.current = wake;

    const resize = () => {
      if (contextLost || !glState || gl.isContextLost()) return;
      // Soft light needs few pixels; the browser's upscaling does the rest
      const scale = Math.min(1, 520 / Math.max(window.innerWidth, 1));
      canvas.width = Math.max(1, Math.round(window.innerWidth * scale));
      canvas.height = Math.max(1, Math.round(window.innerHeight * scale));
      gl.viewport(0, 0, canvas.width, canvas.height);
      wake();
    };
    const lost = (e: Event) => {
      e.preventDefault();
      contextLost = true;
      glState = null;
      delete canvas.dataset.ready;
      cancelAnimationFrame(raf);
      raf = 0;
    };
    const restored = () => {
      contextLost = false;
      glState = initGl(gl);
      if (glState) {
        last = 0;
        resize();
      }
    };

    resize();
    window.addEventListener('resize', resize);
    document.addEventListener('visibilitychange', wake);
    reduced.addEventListener('change', wake);
    canvas.addEventListener('webglcontextlost', lost);
    canvas.addEventListener('webglcontextrestored', restored);
    return () => {
      wakeRef.current = () => {};
      cancelAnimationFrame(raf);
      raf = 0;
      window.removeEventListener('resize', resize);
      document.removeEventListener('visibilitychange', wake);
      reduced.removeEventListener('change', wake);
      canvas.removeEventListener('webglcontextlost', lost);
      canvas.removeEventListener('webglcontextrestored', restored);
      if (glState && !gl.isContextLost()) {
        gl.deleteBuffer(glState.buffer);
        gl.deleteProgram(glState.program);
      }
      glState = null;
    };
  }, []);

  useEffect(() => wakeRef.current(), [clampedDepth, still]);

  return (
    <div className="ocean" aria-hidden="true">
      <canvas ref={canvasRef} />
    </div>
  );
}
