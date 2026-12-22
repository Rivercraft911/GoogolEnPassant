let worker, sequence=0
const pending=new Map()
const loading=new Set()
const events=new EventTarget()
let current=[]
export const downloads=()=>current
export function subscribe(listener){
  events.addEventListener('change',listener)
  return ()=>events.removeEventListener('change',listener)
}
function update(){
  current=Array.from(loading)
  events.dispatchEvent(new Event('change'))
}
function start(){
  worker=new Worker(WORKER_URL)
  worker.onmessage=({data})=>{
    if(data.loading||data.loaded){
      if(data.loading)loading.add(data.loading)
      else loading.delete(data.loaded)
      update()
    }else{
      pending.get(data.id)?.(data)
    }
  }
  worker.onerror=worker.onmessageerror=()=>{
    worker.terminate()
    worker=null
    loading.clear()
    update()
    for(const finish of pending.values())finish({error:'The chess worker stopped. Please retry.'})
  }
}

export function decide(model,fen,explain,signal,probe=null){
  return new Promise((resolve,reject)=>{
    if(signal?.aborted)return reject(signal.reason)
    if(!worker)start()
    const id=++sequence
    const abort=()=>finish({error:signal.reason})
    function finish({error,value}){
      pending.delete(id)
      signal?.removeEventListener('abort',abort)
      if(error)return reject(error instanceof Error?error:Error(error))
      if(value.model!==model||value.fen!==fen)return reject(Error('The board changed. Please retry.'))
      resolve(value)
    }
    signal?.addEventListener('abort',abort,{once:true})
    pending.set(id,finish)
    worker.postMessage({id,model,fen,explain,probe})
  })
}
