import {Chess, DEFAULT_POSITION} from 'chess.js'

export const roster={
  book180:{name:'Book',budget:'180M',params:982214},
  book60:{name:'Book',budget:'60M',params:982214},
  book30:{name:'Book',budget:'30M',params:982214},
  book10:{name:'Book',budget:'10M',params:982214},
  blunder10:{name:'Blunder',budget:'10M',params:469142},
  holy1:{name:'Holy Hell',budget:'1M',params:9882134},
  book1:{name:'Book',budget:'1M',params:982214},
  blunder1:{name:'Blunder',budget:'1M',params:469142},
  blunder61:{name:'Blunder',budget:'61M',params:469142,legacy:true},
  book30v1:{name:'Book',budget:'30M',params:982214,legacy:true},
  holy1v1:{name:'Holy Hell',budget:'1M',params:9882134,legacy:true},
  pawn:{name:'Pawn',params:942057},
  l1:{name:'L1-long',params:981889}
}
export const featured=['blunder10','book180','holy1']
export const defaultModel=featured[1]
export const families=[
  {key:'blunder',main:featured[0],trial:'blunder1',width:96,heads:4,hidden:192},
  {key:'book',main:featured[1],trial:'book1',width:144,heads:6,hidden:304},
  {key:'holyhell',main:featured[2],trial:'holy1',width:480,heads:20,hidden:1024}
]
export const canTrace=k=>featured.includes(k)
export const fullName=k=>k==='you'?'You':roster[k].name+(roster[k].budget?' '+roster[k].budget:'')+(roster[k].legacy?' · V1':'')
export const opposite=c=>c==='w'?'b':'w'
export const side=c=>c==='w'?'White':'Black'
export const plyNumber=m=>m.before.split(' ')[5]+(m.color==='w'?'.':'…')
export const pct=x=>+(100*x).toFixed(1)+'%'
export const initialFen=DEFAULT_POSITION

export const openings={
  'Starting position':[],
  'Ruy López':['e4','e5','Nf3','Nc6','Bb5','a6'],
  'Sicilian Defense':['e4','c5'],
  'Queen’s Gambit':['d4','d5','c4','e6'],
  'King’s Indian Defense':['d4','Nf6','c4','g6','Nc3','Bg7','e4','d6'],
  'French Defense':['e4','e6','d4','d5'],
  'English Opening':['c4','e5']
}
export const starts=Object.keys(openings)
export function fenFor(name){
  const game=new Chess()
  for(const san of openings[name])game.move(san)
  return game.fen()
}
export const fromUci=move=>({from:move.slice(0,2),to:move.slice(2,4),promotion:move[4]})
export function replay(fen,line,stop=line.length){
  const game=new Chess(fen)
  const history=[]
  for(let i=0;i<stop;i++)history.push(game.move(fromUci(line[i])))
  return {game,history}
}
export function outcome(game){
  if(game.isCheckmate())return side(opposite(game.turn()))+' wins by mate'
  if(game.isStalemate())return 'Draw by stalemate'
  if(game.isThreefoldRepetition())return 'Draw by repetition'
  if(game.isInsufficientMaterial())return 'Draw by insufficient material'
  if(game.isDrawByFiftyMoves())return 'Draw by the 50-move rule'
  return null
}

export {decide} from './inference.js'

export function saveGame(session,game){
  const end=outcome(game)
  game.setHeader('Event','Googol En Passant')
  game.setHeader('Site','https://rivercraft911.github.io/GoogolEnPassant/')
  game.setHeader('White',fullName(session.w))
  game.setHeader('Black',fullName(session.b))
  game.setHeader('Result',!end?'*':game.isCheckmate()?(game.turn()==='b'?'1-0':'0-1'):'1/2-1/2')
  if(session.fen!==initialFen){game.setHeader('SetUp','1');game.setHeader('FEN',session.fen)}
  const file=URL.createObjectURL(new Blob([game.pgn({maxWidth:76})+'\n'],{type:'application/x-chess-pgn'}))
  const link=document.createElement('a')
  link.download='googol-en-passant.pgn';link.href=file;link.click()
  setTimeout(()=>URL.revokeObjectURL(file),30000)
}
