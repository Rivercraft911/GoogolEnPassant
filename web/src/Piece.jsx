import React from 'react'

// The play board and model diagrams use the same six silhouettes.
// Keep them legible down to a single square in a small attention map.
const INK = '#081935'
const IVORY = '#fff4d9'

// Small engraved cuts echo the original knight illustration. The lower-
// resolution diagrams share the contours and omit these fine strokes.
const cuts={
  P:'M32 11 Q23 13 25 21 M28 16 Q27 17 27 19 M26 28h10 M29 34 Q29 40 24 45 M27 43l5 1 M28 41l6 1 M29 39l5 1 M29 37l6 1 M29 35l6 1 M21 52h16',
  N:'M26 10l1 3 M17 24l-2 3 M27 42 Q40 34 38 26 M30 42 Q42 33 40 28 M33 42 Q42 36 42 31 M36 42l4-3 M24 47 Q34 46 44 47 M18 53h19',
  B:'M30 15 Q22 21 22 28 M27 22 Q25 24 25 27 M24 30h13 M23 47h15 M19 53h17',
  R:'M16 13v6 M31 13v6 M46 13v6 M22 32v5 M25 32v5 M22 43h15 M22 47h21 M17 53h22',
  Q:'M22 27 L16 23 M26 25l-2-5 M31 23v-5 M38 24l2-4 M44 27l4-4 M23 47h15 M19 53h17',
  K:'M16 27 Q13 21 19 21 Q22 21 24 23 M23 47h15 M19 53h17'
}
function Engraving({type,white}){
  const mirror=white&&type!=='N'
  return <g fill="none" opacity={white?.82:.92} stroke={white?INK:IVORY} strokeWidth="1.12"
    transform={mirror?'translate(64 0) scale(-1 1)':undefined}>
    <path d={cuts[type]}/>
    {['K','Q','B'].includes(type)&&<path d="M25 37 Q26 40 24 42 M25 37h8 M25 39h6 M25 41h4"/>}
    {type==='R'&&<path d="M26 32h8 M26 34h6 M26 36h4 M26 38h3"/>}
  </g>
}
function Base({detail,wide}) {
  return <>
    <path d={wide ? 'M17 46 Q32 43 47 46 Q54 49 54 56 H10 Q10 49 17 46Z'
              :'M19 46 Q32 43 45 46 Q51 49 51 56 H13 Q13 49 19 46Z'}/>
    <path fill="none" stroke={detail} strokeWidth="1.8" d={wide?'M16 51 Q32 48 48 51':'M19 51 Q32 48 45 51'}/>
  </>
}
function Collar({detail}) {
  return <>
    <path d="M20 34 C24 38 22 42 17 46 Q32 43 47 46 C42 42 40 38 44 34 Q32 30 20 34Z"/>
    <path d="M20 34 Q32 31 44 34" stroke={detail} strokeWidth="2" fill="none"/>
  </>
}
function Shape({type,detail}) {
  switch(type) {
    case 'P':return <>
      <path d="M16 54 C16 48 18 46 22 43 Q27 39 26 32 L23 32 Q21 31 22 28 L26 25
        A9.5 9.5 0 1 1 38 25 L42 28 Q43 31 41 32 H38 Q37 39 42 43 Q48 47 48 54Z"/>
      <path fill="none" stroke={detail} strokeWidth="2" d="M26 31 H38 M20 49 Q32 47 44 49"/>
    </>
    case 'N':return <>
      <path d="M18 48 C18 39 25 37 29 33 Q33 29 33 26 L24 29 L16 35
        Q10 36 8 29 L19 15 L23 13 L23 5 Q27 6 31 10 C46 9 56 22 51 46Z"/>
      <path fill="none" stroke={detail} strokeWidth="2" d="M18 31 L23 26 Q33 24 34 20 M23 43 C25 37 39 33 35 23
        M34 13 Q50 23 46 42 M39 18 L42 17 M43 24 L47 22 M46 30 L49 29 M46 36 L49 36"/>
      <path fill={detail} stroke="none" d="M21 20 Q23 16 28 16 Q26 21 21 20Z M12 29 l4 -2 -2 4Z"/>
      <Base detail={detail} wide/>
    </>
    case 'B':return <>
      <path d="M23 36 Q7 24 32 9 Q57 24 41 36Z"/>
      <circle r="3.4" cx="32" cy="8"/>
      <path stroke={detail} strokeWidth="3" d="M38 15 L31 25"/>
      <Collar detail={detail}/>
      <Base detail={detail}/>
    </>
    case 'R':return <>
      <path d="M13 10 H21 V18 H28 V10 H36 V18 H43 V10 H51 V23 L45 29
        V40 L49 46 Q32 44 15 46 L19 40 V29 L13 23Z"/>
      <path stroke={detail} strokeWidth="2" fill="none" d="M15 23 H49 M19 29 H45 M19 40 H45"/>
      <Base detail={detail} wide/>
    </>
    case 'Q':return <>
      <path d="M20 35 L8 16 L22 25 L19 11 L28 22 L32 7 L36 22 L45 11 L42 25 L56 16 L44 35 Q32 30 20 35Z"/>
      {[[8,16],[19,11],[32,7],[45,11],[56,16]].map(([x,y])=>
       <circle key={x} cx={x} cy={y} r="3.1" strokeWidth="inherit"/>)}
      <path fill="none" stroke={detail} strokeWidth="1.8" d="M20 30 Q32 26 44 30"/>
      <Collar detail={detail}/>
      <Base detail={detail} wide/>
    </>
    case 'K':return <>
      <path fill="none" strokeWidth="inherit" d="M32 5 V16 M26 10 H38"/>
      <path d="M32 30 C20 15 30 14 32 14 C34 14 44 15 32 30Z"/>
      <path d="M20 37 C1 23 15 9 32 26 C49 9 63 23 44 37 Q32 32 20 37Z"/>
      <path fill="none" stroke={detail} strokeWidth="2" d="M19 31 Q32 27 45 31 M32 26 V29"/>
      <Collar detail={detail}/>
      <Base detail={detail} wide/>
    </>
    default:return null
  }
}
export default React.memo(function Piece({code,className,style,outlined}) {
  if (!code) return null
  const white=code[0]==='w'
  return <svg aria-hidden="true" focusable="false" className={className} style={style}
    xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" width="100%" height="100%"
    stroke={INK} fill={white?IVORY:INK} strokeWidth="2.65" strokeLinejoin="round" strokeLinecap="round">
    {outlined&&!white&&<g stroke={IVORY} fill={IVORY} strokeWidth="5.1"><Shape type={code[1]} detail={IVORY}/></g>}
    <Shape type={code[1]} detail={white?INK:IVORY}/>
    {outlined&&<Engraving type={code[1]} white={white}/>}
  </svg>
})
