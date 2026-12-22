import React,{useMemo,useState} from 'react'
import Board from './Board.jsx'
import {Tool,Icon} from './TableControls.jsx'
import {replay,side,fromUci,fullName,plyNumber,defaultModel} from './chess-client.js'

function Puzzle({row,number,total,advance,close,explain,active}){
  const {fen,line,note,players}=row
  const [ply,setPly]=useState(0)
  const [review,setReview]=useState(false)
  const [message,tell]=useState('')
  const [arrow,setArrow]=useState(null)
  const [alternate,setAlternate]=useState(null)
  const solution=useMemo(()=>alternate?[...line.slice(0,-1),alternate]:line,[line,alternate])
  const {game}=useMemo(()=>replay(fen,solution,ply),[fen,solution,ply])
  const {history}=useMemo(()=>replay(fen,solution),[fen,solution])
  const turn=fen.split(' ')[1],moves=(line.length+1)/2
  const remaining=moves-ply/2
  const solved=ply===line.length
  const example=Math.min(moves-1,Math.floor(ply/2))
  function inspect(i){
    setPly(i);setReview(true);setArrow(null);tell('')
  }
  function tryMove(move){
    const proposed=replay(fen,line,ply).game
    const choice=proposed.move(fromUci(move))
    const mate=proposed.isCheckmate()
    if(move===line[ply]||mate&&ply===line.length-1){
      if(move!==line[ply])setAlternate(move)
      setPly(Math.min(ply+2,line.length))
      if(mate){
        tell('Checkmate. You solved it.');setReview(true)
      }else tell(choice.san+' is right. '+(turn==='w'?'Black':'White')+' plays '+history[ply+1].san+'.')
    }else tell(choice.san+' differs from the puzzle line. Try another move.')
    setArrow(null)
  }
  const next=()=>advance(1)
  return <>
    <Board game={game} flip={turn==='b'} active={active} last={history[ply-1]} arrow={arrow} play={!review?tryMove:null}/>
    <section className="ct-side ct-puzzle" aria-label="ChessBench puzzles">
      <div className="ct-bar">
        <button className="ct-small" onClick={close}><Icon type="prev"/> Play</button>
        <div><Tool icon="prev" name="Previous puzzle" onClick={()=>advance(-1)}/>
          <span>{number} of {total}</span><Tool icon="next" name="Next puzzle" onClick={next}/></div>
      </div>
      <div>
        <h2>{review?'Mate in '+moves:side(turn)+' to move'}</h2>
        {!review&&<p>Find mate in {remaining} {remaining===1?'move':'moves'}.</p>}
        {message&&<p role="status" className="ct-notice">{message}</p>}
      </div>
      {review?<div className="ct-review">
        <div className="ct-line-review" aria-label="Puzzle line">
          <Tool name="Start of puzzle" icon="start" onClick={()=>inspect(0)}/>
          {history.map((m,i)=><button aria-current={ply===i+1?'step':undefined} key={i} onClick={()=>inspect(i+1)}>
            {(m.color==='w'||!i)&&<small>{plyNumber(m)} </small>}{m.san}</button>)}
        </div>
        <p>{note}</p>
        <div className="ct-puzzle-grades">
          <span>Model</span><span>Choice {example+1} of {moves}</span><span>Full line</span>
          {Object.entries(players).map(([id,v])=>{
            const m=v.choices[example]
            return <React.Fragment key={id}>
              <span>{fullName(id)}</span>
              <button className="ct-puzzle-choice" aria-pressed={arrow===m.uci&&ply===example*2}
                onClick={()=>{inspect(example*2);setArrow(m.uci)}}>{m.san}</button>
              <span className={v.solved?'solved':''}>{v.solved?'Solved':'Missed'}</span>
            </React.Fragment>
          })}
        </div>
        <div className="ct-alt">
          <button className="ct-line" onClick={()=>{setPly(0);setReview(false);setAlternate(null);setArrow(null);tell('')}}>Try again</button>
          <button className="ct-line" onClick={()=>explain(defaultModel,history[example*2].before)}>Trace Book’s move</button>
          <button className="ct-line" onClick={next}>Next puzzle</button>
        </div>
      </div>:<>
        <div className="ct-actions">
          <button onClick={()=>inspect(ply)}>Show solution</button>
          <button onClick={()=>setArrow(line[ply])}>Show next move</button>
        </div>
        <p className="ct-small">After you finish, compare the moves each model played.</p>
      </>}
      <p className="ct-citation">ChessBench · <a href={'https://lichess.org/training/'+row.id} target="_blank" rel="noreferrer">Lichess {row.id} ↗</a></p>
    </section>
  </>
}

export default function Puzzles({items,index,open,...props}){
  return <Puzzle key={items[index].id} {...props} number={index+1} total={items.length} row={items[index]}
    close={()=>open()} advance={d=>open(items[(index+d+items.length)%items.length].id)}/>
}
