import React,{useEffect,useMemo,useState,useRef} from 'react'
import LiveNetwork from './LiveNetwork.jsx'
import Board from './Board.jsx'
import Puzzles from './Puzzles.jsx'
import Lens from './Lens.jsx'
import {Tool, Icon, Setup, WatchSetup, History, CompareMoves} from './TableControls.jsx'
import {defaultModel, fullName, side, opposite, plyNumber, pct, decide, canTrace,
        starts, fenFor, replay, outcome, saveGame, fromUci} from './chess-client.js'
import './arena.css'

const store='gep-public-v65'
function resume(){
  try{
    const data=JSON.parse(sessionStorage.getItem(store))
    if(!data||![data.w,data.b].every(k=>k==='you'||canTrace(k))||
      !canTrace(data.model)||!starts.includes(data.opening)||data.line.length>1000)return null
    replay(data.fen,data.line)
    return data
  }catch{return null}
}
function usePageVisibility(){
  const [visible,set]=useState(!document.hidden)
  useEffect(()=>{
    const changed=()=>set(!document.hidden)
    document.addEventListener('visibilitychange',changed)
    return ()=>document.removeEventListener('visibilitychange',changed)
  },[])
  return visible
}

function MovePanel({session,history,game,ply,goto,status,watch,running,run,ended,reply,pending}){
  const m=history[ply-1]
  const last=reply?.trace?.fen===m?.before&&reply?.moves?.[0]?.uci===m?.lan
  return <>
    <div className="ct-status" role="status">
      <h2>{status}</h2>
      {m?<p>{fullName(session[m.color])} played <b>{plyNumber(m)} {m.san}</b>
        {last&&<> · {pct(reply.moves[0].p)} of legal move probability</>}</p>
        :<p>{session.opening}</p>}
    </div>
    <History history={history} ply={ply} goto={goto}/>
    <div className="ct-bar ct-transport">
      <Tool icon="start" name="Start of game" disabled={!ply} onClick={()=>goto(0)}/>
      <Tool icon="prev" name="Previous move" disabled={!ply} onClick={()=>goto(ply-1)}/>
      {watch&&<button className="ct-line" onClick={()=>run(!running)} disabled={ended}>
        {running?'Pause':'Resume'}</button>}
      <Tool icon="next" name="Next move" disabled={ply===history.length} onClick={()=>goto(ply+1)}/>
      <Tool icon="end" name="Latest move" disabled={ply===history.length} onClick={()=>goto(history.length)}/>
    </div>
  </>
}

function InsideMove({detail,active,open,model,fen,finish,onFrame,visual,setVisual,fetchError,retry}){
  if(!detail?.trace){
    const k=canTrace(model)?model:defaultModel
    return <div className="ct-wait"><h2>Inside the model</h2>
      {fetchError?<p role="alert">{fetchError} <button className="ct-line" onClick={retry}>Retry</button></p>:
       canTrace(model)?<p>The replay appears after {fullName(k)} moves.</p>:
        <p>Blunder, Book and Holy Hell support replays. Compare their moves with {fullName(model)} on this board.</p>}
      <button onClick={()=>open(k,fen)} className="ct-line">{fen?'Inspect '+fullName(k):'See an example'} <Icon type="next"/></button>
    </div>
  }
  const t=detail.trace
  return <div className="ct-live">
    <div className="ct-trace-bar">
      <span>{t.fen.split(' ')[5]}{t.turn==='w'?'.':'…'} {detail.moves[0].san}</span>
      <button aria-pressed={visual} onClick={()=>setVisual(true)}>3D</button>
      <button aria-pressed={!visual} onClick={()=>setVisual(false)}>Values</button>
      <button className="ct-line" onClick={()=>open(detail.model,t.fen)}>Expand <Icon type="next"/></button>
    </div>
    {visual?<LiveNetwork key={t.fen} trace={t} active={active} onFrame={onFrame} finish={finish} onFail={()=>setVisual(false)}/>:
      <Lens trace={t} name={fullName(detail.model)} fen={t.fen} compact active={active} onFrame={onFrame} finish={finish}/>}
  </div>
}

export default function Arena({data,active,inspect,onTrace,requested,puzzle,openPuzzle}){
  const puzzleIndex=data.puzzles.findIndex(p=>p.id===puzzle)
  const solving=puzzleIndex>=0
  const [session,setSession]=useState(resume)
  const [mode,setMode]=useState('setup')
  const [model,change]=useState(session?.model||defaultModel)
  const [opponent,setOpponent]=useState('blunder10')
  const [opening,setOpening]=useState(session?.opening||starts[0])
  const [rotation,setRotation]=useState(false)
  const [cursor,setCursor]=useState(null)
  const [running,run]=useState(false)
  const [tab,setTab]=useState('moves')
  const [reply,setReply]=useState(null)
  const [visual,setVisual]=useState(true)
  const [frame,setFrame]=useState(null)
  const [restoreIssue,report]=useState('')
  const [attempt,refresh]=useState(0)
  const finish=useRef(null)
  const [error,setError]=useState(null)
  const [arrow,setArrow]=useState(null)
  const visible=usePageVisibility()
  const [interval,setInterval]=useState(1400)
  const cadence=useRef(interval)
  const reschedule=useRef(null)
  useEffect(()=>{
    cadence.current=interval
    reschedule.current?.()
  },[interval])
  const [switchTo,setSwitch]=useState(null)
  useEffect(()=>{
    if(active&&!solving&&canTrace(requested)){
      if(session&&session.model!==requested)setSwitch(requested)
      else if(!session){setMode('setup');change(requested)}
    }else setSwitch(null)
  },[active,requested,solving])
  const {game:final,history}=useMemo(()=>session?replay(session.fen,session.line):replay(fenFor(opening),[]),[session,opening])
  const ply=Math.min(history.length,cursor??Infinity)
  const viewing=ply<history.length
  const game=useMemo(()=>viewing?replay(session.fen,session.line,ply).game:final,[session,final,ply,viewing])
  const turn=game.turn()
  const fen=game.fen()
  const current=session?.[turn]
  const watch=session&&session.w!=='you'&&session.b!=='you'
  const end=session&&(outcome(final)||(watch&&history.length>=320?'Stopped after 320 half-moves':null))
  const last=history.at(-1)
  const currentTrace=reply?.trace&&reply.trace.fen===last?.before&&!viewing?reply:null
  // Mounting WebGL and the first visibility notification can take longer
  // than the shortest Watch interval. Hold the game until the new clock
  // is ready, even if the previous replay was already at its last frame.
  const cue=tab==='inside'&&currentTrace
  const currentFrame=cue&&frame?.fen===cue.fen?frame:null
  const awaitingFrame=!!cue&&!currentFrame
  const inspecting=!!cue&&(currentFrame
    ?!currentFrame.ended&&(currentFrame.playing||currentFrame.started)
    :!matchMedia('(prefers-reduced-motion: reduce)').matches)
  const before=useMemo(()=>currentTrace?replay(currentTrace.fen,[]).game:null,[currentTrace])
  const canRespond=!!session&&!end&&!viewing&&current!=='you'&&(!watch||running&&!inspecting&&!awaitingFrame)
  const playing=active&&visible&&!solving
  const label=viewing?(ply?'Reviewing '+plyNumber(history[ply-1])+' '+history[ply-1].san:session.opening):
    inspecting?'Replaying '+plyNumber(last)+' '+last.san:end||(watch&&!running?'Paused':current==='you'?
    (game.inCheck()?'You’re in check':'Your move'):current?fullName(current)+' to play':'')
  const flip=!!rotation!==!!(session&&session.b==='you')

  useEffect(()=>{
    try{
      if(!session)sessionStorage.removeItem(store)
      else sessionStorage.setItem(store,JSON.stringify(session))
    }catch{}
  },[session])
  useEffect(()=>{
    if(!playing&&watch)run(false)
  },[playing,watch])
  useEffect(()=>{
    if(!canRespond||!playing||error)return
    const ctl=new AbortController()
    const start=performance.now()
    let id
    decide(current,fen,canTrace(current),ctl.signal).then(result=>{
      if(ctl.signal.aborted)return
      const pick=result.moves[0]
      const probe=replay(fen,[]).game.move(fromUci(pick.uci))
      if(probe.san!==pick.san)throw Error('The move did not match the board.')
      const present=()=>{
        if(ctl.signal.aborted)return
        reschedule.current=null
        setReply(result)
        if(result.trace)onTrace(result)
        setSession({...session,line:[...session.line,pick.uci]})
        setArrow(null)
      }
      const schedule=()=>{
        clearTimeout(id)
        const delay=watch?cadence.current:320
        id=setTimeout(present,Math.max(0,delay-(performance.now()-start)))
      }
      reschedule.current=schedule
      schedule()
    }).catch(e=>{if(!ctl.signal.aborted){setError(e.message);if(watch)run(false)}})
    return ()=>{ctl.abort();clearTimeout(id);reschedule.current=null}
  },[playing,current,session,fen,canRespond,error,watch,onTrace])

  // On reload restore only the last trace, using the actual pre-move FEN
  // and its recorded player. The transcript itself stays in sessionStorage.
  useEffect(()=>{
    if(!playing||tab!=='inside'||!last||reply||!session||viewing)return
    const key=session[last.color]
    if(!canTrace(key))return
    const ctl=new AbortController()
    report('')
    decide(key,last.before,true,ctl.signal).then(r=>{
      if(ctl.signal.aborted)return
      if(r.moves[0].uci!==last.lan)throw Error('The saved move differs from this checkpoint.')
      setReply(r);onTrace(r)
    }).catch(e=>{if(!ctl.signal.aborted)report(e.message)})
    return ()=>ctl.abort()
  },[playing,tab,session,viewing,last,reply,attempt,onTrace])
  function start(w,b,line=[]){
    setFrame(null);report('')
    if(matchMedia('(max-width:780px)').matches)window.scrollTo(0,0)
    setSession({model,opening,fen:fenFor(opening),w,b,line})
    setCursor(null);setRotation(false);setError(null);setReply(null)
    setArrow(null);setTab('moves');run(w!=='you'&&b!=='you')
  }
  function begin(color){
    if(color==='w')start('you',model)
    else start(model,'you')
  }
  function reset(){
    setSwitch(null);setSession(null);setRotation(false);setCursor(null);setMode('setup')
    setFrame(null);setReply(null);setError(null);setTab('moves');setArrow(null);run(false)
  }
  function move(uci){
    if(!session){start('you',model,[uci]);return}
    setSession({...session,line:[...session.line,uci]})
    setArrow(null);setCursor(null);setReply(null);setError(null)
  }
  function goto(i){
    setArrow(null);setCursor(i===history.length?null:i);run(false)
    if(tab==='inside')setTab('moves')
  }
  function undo(){
    const i=history.findLastIndex(m=>session[m.color]==='you')
    if(i<0)return
    setSession({...session,line:session.line.slice(0,i)})
    setCursor(null);setReply(null);setArrow(null);setError(null)
  }
  function switchTab(next){
    setTab(next);setArrow(null);report('')
    if(next==='compare'&&watch)run(false)
    if(next==='inside'&&viewing)setCursor(null)
  }
  function resumeWatch(value){
    run(value);setCursor(null)
    if(value)setError(null)
  }
  const mayPlay=active&&!inspecting&&(!session?mode==='setup':!end&&!viewing&&current==='you')
  const canCompare=!game.isGameOver()
  const tracePlayer=canTrace(current)?current:canTrace(model)?model:null
  useEffect(()=>{if(tab==='compare'&&!canCompare)setTab('moves')},[tab,canCompare])
  const openingInfo={opening,setOpening}
  const compareActive=tab==='compare'&&canCompare
  const inspectCurrent=(key,position=fen)=>inspect(key,position)
  return <>
    <h1 className="sr-only">{solving?'Chess puzzle':'Play chess against a model'}</h1>
    {!solving&&switchTo&&<div className="ct-bar ct-switch">
      <span>Start a new game with {fullName(switchTo)}?</span>
      <div><button className="ct-line" onClick={()=>{change(switchTo);reset()}}>New game</button>
      <button className="ct-line" onClick={()=>setSwitch(null)}>Keep playing</button></div></div>}
    <div className={'ct-table'+(solving?' in-puzzles':session?' in-game':'')}>
      {solving?<Puzzles items={data.puzzles} index={puzzleIndex} open={openPuzzle} active={active} explain={inspectCurrent}/>:<>
        <Board active={active} game={inspecting?before:game} last={inspecting?null:history[ply-1]}
          play={mayPlay?move:null} flip={flip} frame={inspecting?currentFrame:null}
          arrow={inspecting&&currentFrame?.chapter>=2?currentFrame.move.uci:compareActive?arrow:null}/>
        <div className={'ct-side'+(tab==='inside'?' ct-show-lens':'')}>
          {!session?mode==='watch'?
            <WatchSetup white={model} black={opponent} setWhite={change} setBlack={setOpponent} {...openingInfo}
              begin={()=>start(model,opponent)} back={reset}/>:
            <Setup model={model} change={change} banner={data.banner} begin={begin} watch={()=>{if(opponent===model)setOpponent(model===defaultModel?'blunder10':defaultModel);setMode('watch')}}
              puzzles={()=>openPuzzle(data.puzzles[0].id)} {...openingInfo}
              inside={()=>inspect(canTrace(model)?model:defaultModel,fen)}/>:
            <>
              <header className="ct-bar ct-players">
                <span>{fullName(session.w)} <em>vs</em> {fullName(session.b)}</span>
                <button className="ct-line" onClick={reset}>New game</button>
              </header>
              <nav className="ct-modes" aria-label="Game view">
                {Object.entries({moves:'Moves',inside:'Inside',compare:'Compare'}).map(([k,v])=>
                  <button key={k} aria-pressed={tab===k} onClick={()=>switchTab(k)} disabled={k==='compare'&&!canCompare}>{v}</button>)}
              </nav>
              {error&&<div role="alert" className="ct-notice">{error} <button className="ct-line" onClick={()=>resumeWatch(true)}>Retry</button></div>}
              {tab==='inside'?<InsideMove detail={currentTrace} active={playing} model={currentTrace?.model||model}
                fen={canCompare?fen:null} open={inspectCurrent} finish={finish} onFrame={setFrame}
                visual={visual} setVisual={setVisual} fetchError={restoreIssue} retry={()=>refresh(x=>x+1)}/>:
                compareActive?<CompareMoves fen={fen} arrow={arrow} setArrow={setArrow} show={inspectCurrent}/>:
                  <MovePanel session={session} history={history} game={game} ply={ply} goto={goto} status={label}
                     watch={watch} running={running} run={resumeWatch} ended={!!end} reply={reply}/>}
              {tab!=='moves'&&<div role="status" className="ct-bar ct-small">
                <span>{label}</span>
                {inspecting&&<button className="ct-line" onClick={()=>finish.current?.()}>Skip replay</button>}
                {viewing&&<button className="ct-line" onClick={()=>goto(history.length)}>Latest move</button>}
                {!end&&watch&&tab==='inside'&&<button className="ct-line" onClick={()=>resumeWatch(!running)}>{running?'Pause':'Resume'}</button>}
              </div>}
              <div className="ct-bar ct-tools">
                {!watch?<Tool icon="undo" name="Take back" disabled={viewing||!history.some(m=>session[m.color]==='you')} onClick={undo}>Undo</Tool>
                 :<label className="ct-watch-speed"><select value={interval} aria-label="Watch speed" onChange={e=>setInterval(Number(e.target.value))}>
                    <option value="2800">Slow</option><option value="1400">Normal</option><option value="550">Fast</option></select></label>}
                <Tool icon="flip" name="Flip board" onClick={()=>setRotation(r=>!r)}>Flip</Tool>
                <Tool icon="save" name="Download PGN" disabled={!history.length} onClick={()=>saveGame(session,final)}>PGN</Tool>
                {viewing&&canCompare&&tracePlayer&&<button className="ct-line" onClick={()=>inspectCurrent(tracePlayer)}>Trace</button>}
                {!viewing&&end&&<button className="ct-line" onClick={()=>start(session.b,session.w)}>Rematch</button>}
              </div>
            </>}
        </div>
      </>}
    </div>
  </>
}
