// Every display axis follows a1..h8, including when Black is moving.
// Quantization applies only to the signed volumes for the 3D view.
import {squares} from './encoder.js'
import {dot,gelu} from './transformer.js'

function rows(x,order,width=x.length/64,start=0,n=width) {
  return order.map(i=>Array.from(x.subarray(i*width+start,i*width+start+n)))
}
const rms=row=>Math.sqrt(row.reduce((s,x)=>s+x*x,0)/row.length)

function volume(matrix) {
  const scale=[], values=[]
  for(const r of matrix) {
    const unit=Math.max(...r.map(Math.abs))/127 || 1
    scale.push(unit)
    for(const v of r) values.push(Math.round(v/unit)&255)
  }
  let str=''
  for(let i=0;i<values.length;i+=4096) str+=String.fromCharCode(...values.slice(i,i+4096))
  return {data:btoa(str),scale}
}

function state(x,order) {
  const matrix=rows(x,order)
  return {rms:matrix.map(rms),sample:matrix.map(r=>r.slice(0,8)),activations:volume(matrix)}
}

const visit=i=>({pass:1+(i>>2),layer:1+i%4})
const info=({board,net:{spec}})=>({fen:board.fen,size:spec.size,width:spec.dim,heads:spec.heads,hidden:spec.hidden})

export function trace(run) {
  const {board,net,moves,slotReads}=run
  const {order,pieces,castle,ep,turn}=board
  const {spec,tensors:t,counts,linear}=net
  const focus=moves[0].from, source=order[focus]
  const input=state(run.input,order)
  input.pieces=rows(t['piece.weight'],order.map(i=>pieces[i]),spec.dim,0,8)
  input.coordinates=rows(t.square,order,spec.dim,0,8)
  input.parts={piece:input.pieces[focus],square:input.coordinates[focus],
    castle:rows(t['castle.weight'],[castle],spec.dim,0,8)[0],ep:rows(t['ep.weight'],[ep],spec.dim,0,8)[0]}
  const heads=Array.from({length:spec.heads},(_,i)=>i)
  const blocks=run.blocks.map(({input,output,attention,mix},i)=>({
    ...visit(i),...state(output,order),
    change:rows(output.map((x,j)=>x-input[j]),order).map(rms),
    attention:heads.map(h=>order.map(j=>attention[h*4096+source*64+j])),
    lanes:rows(mix,heads,20,16,4)
  }))
  const v1=linear('v1',run.normalized).map(gelu), v2=linear('v2',v1,1).map(gelu)
  const value={squares:rows(v1,order),hidden:Array.from(v2),raw:linear('v3',v2,1)[0]}
  return {...info(run),turn,counts,params:spec.params,layers:4,passes:2,slots:4,castle,ep,
    pieces:order.map(i=>pieces[i]),focus,input,blocks,normalized:state(run.normalized,order),
    moves,slotReads,value}
}

export function detail(run, blockIndex, headIndex) {
  const {width,heads}=info(run)
  const b=run.blocks[blockIndex], d=width/heads, {order}=run.board
  if (!b || !Number.isInteger(headIndex) || headIndex<0 || headIndex>=heads) throw Error('Unknown block or head.')
  const col=headIndex*d, start=headIndex*4096
  const part=arr=>rows(arr,order,width,col,d)
  const squareMatrix=arr=>order.map(i=>order.map(j=>arr[start+i*64+j]))
  const q=part(b.q), k=part(b.k), bias=squareMatrix(b.bias), attention=squareMatrix(b.attention)
  const peak=attention.map(r=>r.indexOf(Math.max(...r)))
  const out={...info(run),...visit(blockIndex),blockIndex,headIndex,
    q:volume(q),k:volume(k),v:volume(part(b.v)),read:volume(part(b.joined)),
    attention,bias:volume(bias),peak,
    dot:squares.map(i=>dot(q[i],0,k[peak[i]],0,d)/Math.sqrt(d)),
    offset:squares.map(i=>bias[i][peak[i]])}
  for(const name of ['input','norm1','joined','projected','residual','norm2','gated','down','output'])
    out[name]=volume(rows(b[name],order))
  return out
}
