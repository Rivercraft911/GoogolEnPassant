// One worker shares verified model files across play, comparison and inspection.
import specs from '../models.json'
import {weights} from './weights.js'
import {forward} from './echo.js'
import {trace,detail} from './display.js'

const networks=new Map()
const engine=(async()=>{
  try{
    const response=await fetch(WASM_URL)
    if(response.ok)return await WebAssembly.compile(await response.arrayBuffer())
  }catch{} // No SIMD support. Use the float32 implementation.
  return null
})()
async function download(model) {
  const spec=specs[model]
  postMessage({loading:model})
  const controller=new AbortController()
  const timer=setTimeout(()=>controller.abort(),180000)
  try {
    const response=await fetch('weights/'+spec.file,{signal:controller.signal})
    if(!response.ok)throw Error('Missing model file')
    return await weights(await response.arrayBuffer(),spec,await engine)
  }catch(error){
    networks.delete(model)
    throw Error('Could not load and verify '+spec.file+'. Check your connection and retry.')
  }finally{
    clearTimeout(timer)
    postMessage({loaded:model})
  }
}

let previous
async function run(model,fen){
  if(!Object.hasOwn(specs,model)) throw Error('Unknown model.')
  if(!networks.has(model))networks.set(model,download(model))
  const net=await networks.get(model)
  if(previous?.model!==model||previous.fen!==fen) previous={model,fen,result:forward(net,fen)}
  return previous.result
}

const shortlist=({moves})=>moves.slice(0,3).map(({uci,san,p})=>({uci,san,p}))
async function evaluate({model,fen,explain,probe}){
  if(model==='all'){
    const players=await Promise.all(Object.keys(specs).map(async key=>({
      model:key,moves:shortlist(await run(key,fen))
    })))
    return {model,fen,players}
  }
  const output=await run(model,fen)
  if(probe)return {model,fen,detail:detail(output,probe.block,probe.head)}
  return {model,fen,moves:shortlist(output),trace:explain?trace(output):null}
}
self.onmessage=async({data})=>{
  const {id}=data
  try { postMessage({id,value:await evaluate(data)}) }
  catch(error){postMessage({id,error:error.message})}
}
