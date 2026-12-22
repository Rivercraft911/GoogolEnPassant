import specs from '../models.json'
import React,{useEffect,useRef,useState} from 'react'
import {roster,featured,fullName,starts,canTrace,plyNumber,pct,decide} from './chess-client.js'

const paths={
  next:'M4 12h15m-6-6 6 6-6 6',prev:'M20 12H5m6-6-6 6 6 6',
  undo:'M10 5 4 11l6 6 M4 11h10a6 6 0 0 1 6 6v1',
  end:'M5 5l7 7-7 7M18 5v14',start:'M19 5l-7 7 7 7M6 5v14',
  flip:'M4 9h14l-4-4M20 15H6l4 4',
  down:'M6 9l6 6 6-6',save:'M5 16v4h14v-4M12 3v12m-5-5 5 5 5-5',
  play:'M6 4v16l14-8z',pause:'M8 5v14 M16 5v14'
}
export function Icon({type}){
  return <svg aria-hidden="true" width="21" height="21" viewBox="0 0 24 24" fill="none" stroke="currentColor"
    strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round"><path d={paths[type]}/></svg>
}
export function Tool({name,icon,children,...props}){
  return <button className="ct-tool" type="button" title={name} aria-label={name} {...props}>
    <Icon type={icon}/>{children}</button>
}

function PlayerSelect({label,value,change}){
  return <label className="ct-player">
    <span>{fullName(value)}</span><Icon type="down"/>
    <select aria-label={label} value={value} onChange={e=>change(e.target.value)}>
      {featured.map(k=><option key={k} value={k}>{fullName(k)}</option>)}
    </select>
  </label>
}

export function Opening({name,set}){
  return <label className="ct-opening">
    <span>{name}</span><Icon type="down"/>
    <select value={name} onChange={e=>set(e.target.value)} aria-label="Starting position">
      {starts.map(t=><option key={t}>{t}</option>)}
    </select>
  </label>
}

export function Setup({model,change,banner,begin,watch,puzzles,opening,setOpening,inside}){
  const m=roster[model]
  return <div className="ct-setup">
    <div className="ct-emblem gep-knights" aria-hidden="true" style={{backgroundImage:'url('+banner+')'}}/>
    <section className="ct-selection">
      <div className="ct-families" role="group" aria-label="Choose your opponent">
        {featured.map(id=><button key={id} aria-pressed={m.name===roster[id].name}
          onClick={()=>change(id)}>{roster[id].name}</button>)}
      </div>
      <div className="ct-selected" aria-live="polite">
        {m.budget} training positions <span>·</span> {m.params.toLocaleString('en-US')} parameters
      </div>
    </section>
    <div className="ct-actions">
      <button className="ct-primary" onClick={()=>begin('w')}>Play as White</button>
      <button onClick={()=>begin('b')}>Play as Black</button>
    </div>
    <div className="ct-shortcuts">
      <button onClick={inside}>{'See inside '+m.name} <Icon type="next"/></button>
      <button onClick={watch}>Watch</button>
      <button onClick={puzzles}>Puzzles</button>
    </div>
    <div className="ct-options"><Opening name={opening} set={setOpening}/>
      <span className="ct-weight">{(specs[model].bytes / 1e6).toFixed(1)} MB on first play</span>
    </div>
  </div>
}

export function WatchSetup({white,black,setWhite,setBlack,opening,setOpening,begin,back}){
  return <section className="ct-watch">
    <h2>Watch a game</h2>
    <div><span>White</span><PlayerSelect label="White model" value={white} change={setWhite}/></div>
    <div><span>Black</span><PlayerSelect label="Black model" value={black} change={setBlack}/></div>
    <div><span>Opening</span><Opening name={opening} set={setOpening}/></div>
    <p>Both models play their highest-ranked legal move. Changing the opening gives them a different game.</p>
    <div className="ct-actions"><button className="ct-primary" onClick={begin}>Start game</button>
      <button onClick={back}>Back</button></div>
  </section>
}

export function History({history,ply,goto}){
  const host=useRef()
  useEffect(()=>{
    const node=host.current,selected=node?.querySelector('[aria-current]')
    if(!selected)return
    const y=selected.offsetTop
    if(y<node.scrollTop||y+selected.offsetHeight>node.scrollTop+node.clientHeight){
      node.scrollTop=Math.max(0,y-node.clientHeight/2)
    }
  },[history,ply])
  if(!history.length)return null
  return <div className="ct-list" aria-label="Game moves" ref={host}>
    {history.map((move,i)=><React.Fragment key={i}>
      {(!i||move.color==='w')&&<span>{move.before.split(' ')[5]}.</span>}
      {!i&&move.color==='b'&&<span>…</span>}
      <button onClick={()=>goto(i+1)} aria-label={plyNumber(move)+' '+move.san}
        aria-current={i+1===ply?'step':undefined}>{move.san}</button>
    </React.Fragment>)}
  </div>
}

export function CompareMoves({fen,arrow,setArrow,show}){
  const [result,setResult]=useState(null)
  const [error,setError]=useState('')
  const [retry,setRetry]=useState(0)
  useEffect(()=>{
    const ctl=new AbortController()
    setResult(null);setError('');setArrow(null)
    decide('all',fen,false,ctl.signal).then(data=>{
      if(!ctl.signal.aborted){setResult(data);setArrow(data.players[0].moves[0].uci)}
    }).catch(e=>{if(!ctl.signal.aborted)setError(e.message)})
    return ()=>ctl.abort()
  },[fen,retry])
  if(error)return <p role="alert">{error} <button className="ct-line" onClick={()=>setRetry(x=>x+1)}>Retry</button></p>
  if(!result||result.fen!==fen)return <p role="status">Comparing moves…</p>
  return <div className="ct-compare">
    <div className="ct-bar"><p>Moves for {fen.split(' ')[1]==='w'?'White':'Black'}</p></div>
    <div className="ct-prefs" role="group" aria-label="Model moves">
      <span/><span>First</span><span>Second</span><span>Third</span>
      {result.players.map(({model,moves})=><React.Fragment key={model}>
        {canTrace(model)?<button className="ct-trace-link" aria-label={'Trace '+fullName(model)}
          onClick={()=>show(model)}>{fullName(model)} <Icon type="next"/></button>:<strong>{fullName(model)}</strong>}
        {[0,1,2].map(i=>moves[i]?<button key={i} aria-pressed={arrow===moves[i].uci} className="ct-preference"
          onClick={()=>setArrow(moves[i].uci)}>{moves[i].san}<small>{pct(moves[i].p)}</small></button>:<span key={i}>—</span>)}
      </React.Fragment>)}
    </div>
    <p>Percentages show how the model splits its preference among legal moves. Choose a model name to inspect its calculation.</p>
  </div>
}
