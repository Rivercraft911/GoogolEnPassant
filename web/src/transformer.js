// Inference for the two-pass Rev 2 Echo checkpoints, using the same layout
// as benchmarks/training/split_qkv.py. Arrays are row-major float32.
import { squares } from './encoder.js'

export const floats = n => new Float32Array(n)
export const silu = x => x/(1+Math.exp(-x))
const add = (a,b) => a.map((x,i)=>x+b[i])
export const gelu = x => {
  // Gaussian CDF via the five-term approximation to erf.
  const y=Math.abs(x)/Math.SQRT2, t=1/(1+.3275911*y)
  const p=(((((1.061405429*t-1.453152027)*t+1.421413741)*t-.284496736)*t+.254829592)*t)
  return x*.5*(1+Math.sign(x)*(1-p*Math.exp(-y*y)))
}

export function dot(a, i, b, j, n) {
  let sum=0
  for(let k=0;k<n;k++) sum+=a[i+k]*b[j+k]
  return sum
}

export function softmax(a, start=0, count=a.length) {
  let peak=-Infinity, total=0
  for(let i=start;i<start+count;i++) peak=Math.max(peak,a[i])
  for(let i=start;i<start+count;i++) total+=a[i]=Math.exp(a[i]-peak)
  for(let i=start;i<start+count;i++) a[i]/=total
  return a
}

function normalize(x, t, name) {
  const w=t[name+'.weight'], bias=t[name+'.bias'], n=w.length
  const y=floats(x.length)
  for (let at=0; at<x.length; at+=n) {
    let mean=0, sum=0
    if(bias) {
      for(let j=0;j<n;j++) mean+=x[at+j]
      mean/=n
    }
    for(let j=0;j<n;j++) sum+=(x[at+j]-mean)**2
    const scale=1/Math.sqrt(sum/n+(bias?1e-5:2**-23))
    for(let j=0;j<n;j++) y[at+j]=(x[at+j]-mean)*scale*w[j]+(bias?bias[j]:0)
  }
  return y
}

function geometry(net, board, input, path) {
  const {tensors:t,linear,spec:{dim,heads}}=net
  const pool=floats(256), count=dim/4
  for(let i=0;i<pool.length;i++) {
    let sum=0
    for(let j=0;j<count;j++) sum+=input[i*count+j]
    pool[i]=sum/count
  }
  const compress=normalize(linear(path+'compress',pool,1).map(gelu),t,path+'norm1')
  const mix=normalize(linear(path+'mix',compress,1).map(gelu),t,path+'norm2')
  const templates=floats(heads*16)
  for(let h=0;h<heads;h++) templates.set(mix.subarray(h*20,h*20+16),h*16)
  const learned=linear('templates',templates,heads)
  const bias=floats(heads*4096)
  for(let h=0;h<heads;h++) for(let z=0;z<4096;z++){
    const lane=board.lane[z]
    bias[h*4096+z]=learned[h*225+board.relative[z]]+(lane<0?0:mix[h*20+16+lane])
  }
  return {mix,bias}
}

function block(net, board, input, index) {
  const {tensors:t,linear,spec:{dim,heads,hidden}}=net
  const d=dim/heads, path='blocks.'+(index%4)+'.'
  const norm1=normalize(input,t,path+'n1')
  const qkv=linear(path+'qkv',norm1)
  const layer=n=>{
    const part=floats(dim*64)
    for(const r of squares) part.set(qkv.subarray((r*3+n)*dim,(r*3+n+1)*dim),r*dim)
    return part
  }
  const q=normalize(layer(0),t,path+'qn'), k=normalize(layer(1),t,path+'kn'), v=layer(2)
  const {bias,mix}=geometry(net,board,norm1,path+'gab.')
  const attention=floats(heads*4096), joined=floats(dim*64)
  const scale=1/Math.sqrt(d)
  for(let h=0;h<heads;h++){
    for(let i=0;i<64;i++){
      const at=h*4096+i*64, qi=i*dim+h*d
      for(let j=0;j<64;j++) attention[at+j]=dot(q,qi,k,j*dim+h*d,d)*scale + bias[at+j]
      softmax(attention,at,64)
      for(let j=0;j<64;j++){
        const a=attention[at+j], vj=j*dim+h*d
        for(let c=0;c<d;c++) joined[qi+c]+=a*v[vj+c]
      }
    }
  }
  const projected=linear(path+'proj',joined)
  const residual=add(input,projected), norm2=normalize(residual,t,path+'n2')
  const up=linear(path+'up',norm2), gated=floats(64*hidden)
  for(let r=0;r<64;r++) for(let j=0;j<hidden;j++){
    const offset=r*2*hidden+j
    gated[r*hidden+j]=silu(up[offset])*up[offset+hidden]
  }
  const down=linear(path+'down',gated)
  return {input,norm1,q,k,v,mix,bias,attention,joined,projected,residual,norm2,gated,down,output:add(residual,down)}
}

export function transform(net, board) {
  const {tensors:t,spec:{dim}}=net
  const {pieces,castle,ep}=board
  const input=floats(64*dim)
  for(const i of squares) for(let c=0;c<dim;c++){
    input[i*dim+c]=Math.fround(t['piece.weight'][pieces[i]*dim+c]+t.square[i*dim+c])+
      Math.fround(t['castle.weight'][castle*dim+c]+t['ep.weight'][ep*dim+c])
  }
  const blocks=[]
  let x=input
  for(let index=0;index<8;index++){
    const state=block(net,board,x,index)
    blocks.push(state)
    x=state.output
  }
  return {input,blocks,normalized:normalize(x,t,'norm')}
}
