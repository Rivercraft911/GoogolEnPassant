import {encode} from './encoder.js'
import {dot, floats, silu, softmax, transform} from './transformer.js'

const scale=1/Math.sqrt(32)
const row=(array,n,i)=>array.subarray(i*n,(i+1)*n)
const copy=(array,n,i)=>Array.from(row(array,n,i))

// Both queries read from the same 64 values. Only the second read can
// also attend to the four board summaries shared by every candidate.
function read(q, keys, values, count, slots) {
  const probs=floats(count*2*slots), summary=floats(count*64)
  for(let i=0;i<count*2;i++){
    const h=i&1, at=i*slots
    for(let j=0;j<slots;j++) probs[at+j]=scale*dot(q,i*32,keys,j*64+h*32,32)
    softmax(probs,at,slots)
    for(let j=0;j<slots;j++) {
      const alpha=probs[at+j], start=j*64+h*32
      for(let c=0;c<32;c++) summary[i*32+c]+=alpha*values[start+c]
    }
  }
  return {probs,summary}
}

function echo(net, board, x) {
  const {linear,tensors:t,spec:{dim}}=net
  const n=board.moves.length, pairs=floats(n*2*dim)
  board.moves.forEach(({from,to},i)=>{
    pairs.set(row(x,dim,board.order[from]),2*i*dim)
    pairs.set(row(x,dim,board.order[to]),(2*i+1)*dim)
  })
  const pq=linear('pq',x), pk=linear('pk',x)
  const q=floats((n+4)*64), keys=floats(68*64), values=floats(68*64)
  q.set(linear('query',pairs,n))
  q.set(t.slots,n*64)
  keys.set(linear('key',x))
  const content=linear('content',x)
  for(let i=0;i<128;i++) values.set(row(content,32,i>>1),i*32)
  const first=read(q,keys,values,n+4,64)
  const swap=floats(q.length)
  for(let i=0;i<2*(n+4);i++) swap.set(row(first.summary,32,i^1),i*32)
  const exchange=linear('exchange',swap,2*(n+4))
  for(let i=0;i<q.length;i++) q[i]+=exchange[i]
  keys.set(q.subarray(n*64),64*64)
  values.set(first.summary.subarray(n*64),64*64)
  const second=read(q,keys,values,n,68)
  const evidence=floats(n*128)
  for(let i=0;i<2*n;i++){
    evidence.set(row(q,32,i),i*64)
    evidence.set(row(second.summary,32,i),i*64+32)
  }
  const hidden=linear('judge',evidence,n).map(silu)
  const delta=linear('delta',hidden,n)
  const logits=board.moves.map((m,i)=>{
    const from=board.order[m.from], to=board.order[m.to]
    const direct=scale*dot(pq,from*32,pk,to*32,32)
    return {...m,i,direct,delta:delta[i],logit:direct+delta[i]}
  })
  const p=softmax(logits.map(x=>x.logit))
  if(!p.every(Number.isFinite)) throw Error('Non-finite move probabilities.')
  const moves=logits.sort((a,b)=>b.logit-a.logit).map(({i,...m},rank)=>{
    m.p=p[i]
    if(rank<6){
      m.first=[0,1].map(h=>board.order.map(j=>first.probs[(2*i+h)*64+j]))
      m.second=[0,1].map(h=>[...board.order,64,65,66,67].map(j=>second.probs[(2*i+h)*68+j]))
      m.q=copy(pq,32,board.order[m.from])
      m.k=copy(pk,32,board.order[m.to])
      m.hidden=copy(hidden,32,i)
      m.exchange=[0,1].map(h=>copy(exchange,32,2*i+h))
    }
    return m
  })
  const slotReads=[0,1].map(h=>[0,1,2,3].map(i=>board.order.map(j=>first.probs[(2*(n+i)+h)*64+j])))
  return {moves,slotReads}
}

export function forward(net, fen) {
  const board=encode(fen)
  const features=transform(net,board)
  const {moves,slotReads}=echo(net,board,features.normalized)
  return {net,board,...features,moves,slotReads}
}
