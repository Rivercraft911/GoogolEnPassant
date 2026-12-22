import React,{useEffect,useState} from "react";
import {createRoot} from "react-dom/client";
import "./fonts.css";
import "./theme.css";
import {Header,pageNames} from "./Header.jsx"
import Models from "./Models.jsx"
import Arena from "./Arena.jsx"
import Inside from "./Inside.jsx"
import Benchmarks from "./Benchmarks.jsx"
import Scale from './Scale.jsx'
import Loading from './Loading.jsx'
import {canTrace,defaultModel} from './chess-client.js'
import snapshot from '../records/study.json'

const data={...snapshot,banner:'./banner.jpg'}
const readRoute=()=>{
 const [page,q]=location.hash.substring(1).split("?");
 return {page:Object.hasOwn(pageNames,page)?page:"overview",params:Object.fromEntries(new URLSearchParams(q))};
};
function go(page,params={}){
 const q=new URLSearchParams(params).toString(), hash="#"+page+(q?"?"+q:"");
 if(location.hash!==hash) location.hash=hash;
 else window.scrollTo(0,0);
}
function App(){
 const [route,setRoute]=useState(readRoute);
 const {page,params}=route;
 const [selected,select]=useState(null)
 const [latest,record]=useState(null)
 const puzzle=page==='inside'&&data.puzzles.find(p=>p.id===params.puzzle)
 const requested=puzzle&&{
   fen:puzzle.fen, model:canTrace(params.model)?params.model:defaultModel,
   title:data.examples.find(x=>x.fen===puzzle.fen)?.title||'Puzzle '+puzzle.id
 }
 function inspect(model,fen){
   select({model,fen})
   go('inside')
 }
 useEffect(()=>{if(page!=='inside')select(null)},[page])
 useEffect(()=>{
  const routeChanged=()=>{setRoute(readRoute());window.scrollTo(0,0);document.querySelector("main")?.focus({preventScroll:true})};
  window.addEventListener("hashchange",routeChanged);
  return ()=>window.removeEventListener("hashchange",routeChanged);
 },[]);
 useEffect(()=>{document.title=pageNames[page]+" · Googol En Passant"},[page]);
 return <div className={page==='overview'?'is-table':'is-study'}>
  <a className="jump" href="#main" onClick={e=>{e.preventDefault();document.querySelector("main").focus()}}>Skip to content</a>
  <Header page={page} data={data} onPage={go}/>
  <Loading/>
  <main tabIndex="-1" id="main" className="frame">
   <div hidden={page!=="overview"}><Arena data={data} active={page==='overview'} inspect={inspect} onTrace={record} requested={params.model}
     puzzle={params.puzzle} openPuzzle={id=>go('overview',id?{puzzle:id}:{})}/></div>
   {page==='models'&&<Models data={data} inspect={inspect}/>}
   {page==='inside'&&<Inside key={requested?requested.fen+requested.model:"board"} examples={data.examples} lesson={data.lesson} choice={requested||selected} latest={latest}/>}
   {page==='results'&&<Benchmarks data={data} params={params}/>}
   {page==='scale'&&<Scale run={data.pretrain}/>}
  </main>
  <footer className="frame foot">
   <a href="https://rivercraft911.github.io/">River Dowdy</a>
   <nav aria-label="Sources">
    <a href="https://github.com/Rivercraft911/GoogolEnPassant/releases/tag/checkpoints-v65">Model files ↗</a>
    <a href="https://github.com/Rivercraft911/GoogolEnPassant/blob/main/docs/results/v65.md">Match report ↗</a>
    <a href="./licenses.txt">Credits</a>
   </nav>
  </footer>
 </div>
}
createRoot(document.getElementById("app")).render(<App/>)
