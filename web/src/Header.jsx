import React, { useLayoutEffect, useRef, useState } from 'react';

function Route({ to, onPage, params, children, ...attrs }) {
  const query = new URLSearchParams(params).toString();
  return <a {...attrs} href={'#' + to + (query ? '?' + query : '')} onClick={e => {
    if (e.ctrlKey || e.metaKey || e.shiftKey || e.altKey || e.button) return;
    e.preventDefault();
    onPage(to, params);
  }}>{children}</a>;
}

export const pageNames={overview:'Play',models:'Models',inside:'How it works',results:'Results',scale:'Scale'}
export function Header({page,onPage,data}){
  const [open,setOpen]=useState(false)
  const button=useRef(null)
  const destinations=Object.entries(pageNames)
  useLayoutEffect(()=>setOpen(false),[page])
  const header=useRef(null)
  useLayoutEffect(()=>{
    if(!open)return
    const dismiss=e=>{if(!header.current?.contains(e.target))setOpen(false)}
    const key=e=>{
      if(e.key==='Escape'){
        setOpen(false)
        button.current?.focus()
      }
    }
    document.addEventListener('pointerdown',dismiss)
    document.addEventListener('keydown',key)
    return ()=>{
      document.removeEventListener('pointerdown',dismiss)
      document.removeEventListener('keydown',key)
    }
  },[open])
  return <header className="gep-header" ref={header} onBlur={e=>{if(!e.currentTarget.contains(e.relatedTarget))setOpen(false)}}>
    <div className="frame">
      <Route className="gep-wordmark" to="overview" onPage={onPage} aria-label="Googol En Passant">
        <span className="gep-name" style={{backgroundImage:'url('+data.banner+')'}} aria-hidden="true"/>
      </Route>
      <button ref={button} className="gep-menu" onClick={()=>setOpen(!open)}
       aria-controls="site-nav" aria-expanded={open}>{open?'Close':'Menu'}
       <svg aria-hidden="true" width="20" height="20" viewBox="0 0 20 20" stroke="currentColor" strokeWidth="1.6" fill="none">
         <path d={open?'M4 4l12 12M4 16L16 4':'M1 7H19 M1 13H19'}/>
       </svg>
      </button>
      <nav id="site-nav" className="gep-nav" data-open={open} aria-label="Main navigation">
        {destinations.map(([id,name]) => <Route key={id} onPage={(...args)=>{setOpen(false);onPage(...args)}} to={id}
           aria-current={page===id?'page':undefined}>{name}</Route>)}
        <a href="https://github.com/Rivercraft911/GoogolEnPassant" target="_blank" rel="noreferrer">GitHub ↗</a>
      </nav>
    </div>
  </header>
}
