import React,{useState,useEffect} from 'react'
import {featured,fullName,decide} from './chess-client.js'
import Network from './Network.jsx'
import Lens from './Lens.jsx'
import Walkthrough from './Walkthrough.jsx'
import {Icon} from './TableControls.jsx'
import './inside.css'

export default function Inside({examples,lesson,choice,latest}){
  const current=choice?.fen?{title:'Your board',...choice}:null
  const live=latest&&{...latest,title:'Last model move'}
  const sources=[current,live&&live.fen!==current?.fen&&live,...examples].filter(Boolean)
  const getFen=p=>p.fen||p.trace.fen
  const positions=sources.filter((p,i)=>sources.findIndex(x=>getFen(x)===getFen(p))===i)
  const [index,setIndex]=useState(()=>Math.max(0,positions.findIndex(p=>p.model===choice?.model&&(!choice?.fen||choice.fen===getFen(p)))))
  const [change,setChange]=useState(choice?.model||null)
  const [values,numerical]=useState(false)
  const [retry,setRetry]=useState(0)
  const item=positions[index]||positions[0]
  const model=change||item.model
  const fen=item.fen||item.trace.fen
  const [remote,setRemote]=useState(null)
  const [error,setError]=useState('')
  const fixed=sources.find(p=>p.trace&&p.model===model&&p.trace.fen===fen)
  const trace=fixed?.trace||(remote?.model===model&&remote?.fen===fen?remote.trace:null)
  useEffect(()=>{
    setError('')
    if(trace)return
    const ctl=new AbortController()
    decide(model,fen,true,ctl.signal).then(r=>{if(!ctl.signal.aborted)setRemote(r)})
      .catch(e=>{if(!ctl.signal.aborted)setError(e.message)})
    return ()=>ctl.abort()
  },[model,fen,trace,retry])
  return <>
    <section className="inside-screen" aria-labelledby="inside-title">
      <div className="inside-pick">
        <h1 id="inside-title" className="sr-only">How the model works</h1>
        <nav><button aria-pressed={!values} onClick={()=>numerical(false)}>3D network</button>
          <button aria-pressed={values} onClick={()=>numerical(true)}>Calculations</button></nav>
        <div>
          <label>
            <select aria-label="Position to explain" value={index} onChange={e=>{setIndex(+e.target.value)}}>
              {positions.map(({title},i)=><option key={i} value={i}>{title}</option>)}
            </select><Icon type="down"/>
          </label>
          <label>
            <select aria-label="Model to explain" value={model} onChange={e=>setChange(e.target.value)}>
              {featured.map(k=><option key={k} value={k}>{fullName(k)}</option>)}
            </select><Icon type="down"/>
          </label>
        </div>
      </div>
      {trace?values?<Lens name={fullName(model)} trace={trace} fen={fen}/>:
       <Network key={model+fen} model={model} trace={trace} onValues={()=>numerical(true)}/>:
       <p className="inside-loading" role="status">{error?<>{error} <button onClick={()=>setRetry(i=>i+1)}>Retry</button></>:'Reading the model…'}</p>}
      {values&&<div className="inside-foot">
        <p>{trace&&<>{trace.params.toLocaleString('en-US')} parameters · {trace.moves.length} scored {trace.moves.length===1?'move':'moves'} · No search</>}</p>
        <button onClick={()=>document.querySelector('.wt')?.scrollIntoView({behavior:matchMedia('(prefers-reduced-motion: reduce)').matches?'instant':'smooth'})}>Explore the architecture <Icon type="down"/></button>
      </div>}
    </section>
    {trace&&<Walkthrough name={fullName(model)} model={model} lesson={lesson} trace={trace} fen={fen}/>}
  </>
}
