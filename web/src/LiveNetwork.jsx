import React,{useRef,useState} from 'react'
import {Graph} from './Network.jsx'
import {usePlayback,useBoardFrame} from './Lens.jsx'
import {Icon} from './TableControls.jsx'
import {pct} from './chess-client.js'
import {squareName as sq} from './tensor-mesh.js'

// The short replay shares its clock with the calculation view. The model
// already chose a move. Nothing in playback changes the actual game.
export default function LiveNetwork({trace:t,active,onFrame,finish,onFail}){
  const [option,select]=useState(0)
  const host=useRef(null),api=useRef(null)
  const clock=usePlayback(host,active,true,finish)
  const {chapter,fraction:f,seek,jump,running,playing,speed,time,length}=clock
  const ended=time>=length
  const move=t.moves[chapter>=2?option:0]
  const progress=[f*2,2+8*f,10+2*f,12+3*f,15+f][chapter]
  const block=Math.min(7,Math.floor(f*8))
  const q=f<.25||f>=.5&&f<.75?0:1,round=f<.5?0:1
  const weights=chapter===1?t.blocks[block].attention[0]:chapter===3?move[round?'second':'first'][q]:null
  const top=weights?.indexOf(Math.max(...(weights||[])))
  const key=top==null?'':top<64?sq(top):'slot '+(top-63)
  const caption=[
    'Embedding · '+sq(t.focus)+' · '+t.width+' channels',
    'Head 1 · '+sq(t.focus)+' → '+key+' · '+pct(weights?.[top]||0),
    'Direct score · '+move.san+' · '+move.direct.toFixed(3),
    'Read '+(round+1)+' · Query '+(q+1)+' · '+key+' · '+pct(weights?.[top]||0),
    'Policy · '+move.san+' · '+pct(move.p)
  ][chapter]
  useBoardFrame({onFrame,active,trace:t,player:clock,move,weights,peek:top,block,head:0,query:q,round,slot:null})
  function display(i){seek(6+10*(i+.25)/8)}
  function view(i){
    if(i===0)jump(0)
    else if(i>=2&&i<10)display(i-2)
    else jump(2)
    api.current?.command('fit')
  }
  function toggle(){api.current?.command('fit');clock.toggle()}
  return <div className="nx nx-mini" ref={host}>
    <Graph api={api} trace={t} detail={null} time={progress} option={chapter>=2?option:0}
      follow={false} view={()=>{}} pause={clock.pause} fail={onFail} pick={view}
      inspect={display} outputs={()=>jump(2)} selectMove={i=>{select(i);jump(4)}}/>
    <div className="nx-live-read">{caption}</div>
    <div className="nx-controls">
      <button type="button" aria-label={(ended?'Replay':playing?'Pause':'Play')+' forward pass'} onClick={toggle}>
        <Icon type={playing?'pause':'play'}/>
      </button>
      <input aria-label="Trace timeline" type="range" min={0} max={length} step=".02" className="nx-range"
        value={time} style={{'--done':(time/length*100)+'%'}} aria-valuetext={caption}
        onChange={e=>seek(+e.target.value)}
        onKeyDown={e=>{
          if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();jump(chapter+(e.key==='ArrowRight'?1:-1))}
        }}/>
      <select aria-label="Trace speed" value={speed} onChange={e=>clock.setSpeed(+e.target.value)}>
        {[.25,.5,1,1.5,2].map(x=><option key={x} value={x}>{x}×</option>)}
      </select>
    </div>
  </div>
}
