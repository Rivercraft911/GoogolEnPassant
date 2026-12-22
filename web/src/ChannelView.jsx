import React,{useEffect,useRef,useMemo,useState,useLayoutEffect} from 'react'
import {channelData,channelStack} from './channels.js'
import {view3d} from './view3d.js'
import {squares,squareName} from './tensor-mesh.js'
import {Icon} from './TableControls.jsx'

function Inspector({data,api,close,fail,onQuery}){
  const host=useRef(null)
  const [channel,set]=useState(data.initial)
  const [square,focus]=useState(data.focus)
  useLayoutEffect(()=>{
    if(data.key==='attention'||data.key==='bias')onQuery(channel)
  },[data,channel,onQuery])
  const c=channel
  const value=data.at(square,c)
  const typical=data.exact?'':'≈ '
  const choose=c=>{
    set(c)
    if(data.percentage||data.key==='bias')focus(data.strongest(c))
  }
  useEffect(()=>{
    const graph=channelStack(data)
    try{
      const controller=view3d(host.current,graph,{
        pause:()=>{},view:()=>{},error:fail,
        pick:(i,f,hit)=>hit.square==null?choose(hit.channel):focus(hit.square)
      })
      api.current=controller
      return ()=>{api.current=null;controller.dispose()}
    }catch(e){graph.dispose();console.error(e);fail()}
  },[data])
  useEffect(()=>{api.current?.command('slice',[channel,square])},[data,channel,square])
  return <>
    <div className="nx-viewport nx-stack" ref={host}>
      <span data-canvas={'3D '+data.name+'. Select a slice or choose a square on the separate board. Arrow keys orbit.'}/>
      <div className="nx-annotations"/>
      <div className="nx-tip" hidden/>
      <span className="nx-size">{data.name} <span>8 × 8 × {data.d}</span></span>
      <div className="nx-signed"><i/> {data.percentage?'Weight':'Positive'} {!data.percentage&&<><i/>Negative</>}</div>
    </div>
    <div className="nx-slice">
      <div className="nx-channel">
        <button type="button" aria-label="Previous slice" onClick={()=>choose(c-1)} disabled={c===0}><Icon type="prev"/></button>
        <span>{data.title} <b>{data.label(c)}</b></span>
        <button type="button" aria-label="Next slice" onClick={()=>choose(c+1)} disabled={c===data.d-1}><Icon type="next"/></button>
      </div>
      <input aria-label={data.title+' slice'} className="nx-range" type="range" min={0} max={data.d-1} step={1}
         aria-valuetext={data.label(c)} value={c} onChange={e=>choose(+e.target.value)} style={{'--done':100*c/(data.d-1)+'%'}}/>
      <div className="nx-single">
        <select aria-label="Square in slice" value={square} onChange={e=>focus(+e.target.value)}>
          {squares.map(s=><option value={s} key={s}>{squareName(s)}</option>)}
        </select>
        <output data-warm={value<0}>{typical+data.format(value)}</output>
      </div>
    </div>
    <div className="nx-slice-info">
      {data.extra?'The four extra summary slots receive '+data.format(data.extra(c))+' combined. ':
       data.percentage?'Brighter squares receive more weight. ':
       <>Color intensity follows absolute magnitude up to {data.format(data.maximum).replace('+','')}. </>}
      {data.exact?'':'The display rounds each channel to eight bits. '}
      <button onClick={close}>Close slice</button>
    </div>
  </>
}

export default function ChannelView({fields,focus,api,close,fail,preferred,onQuery}){
  const [choice,pick]=useState(preferred||fields[0].key)
  const item=fields.find(r=>r.key===choice)||fields[0]
  const data=useMemo(()=>channelData(item,focus),[item.volume,item.key,focus])
  return <div className="nx-cutaway">
    {fields.length>1&&<div className="nx-fields" role="group" aria-label="Layer output">
      {fields.map(r=><button key={r.key} type="button" aria-pressed={item.key===r.key} onClick={()=>pick(r.key)}>{r.label}</button>)}
    </div>}
    <Inspector key={item.key} {...{data,api,close,fail,onQuery}}/>
  </div>
}
