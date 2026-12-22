// The mover looks up the board. Public square indices stay in chess
// coordinates, so a1 is always zero in the viewer and in PGN exports.
import { Chess } from 'chess.js'

export const squares = Array.from({length:64}, (_,i) => i)
const sq = s => (s.charCodeAt(0)-97) + 8*(Number(s[1])-1)
const relative = new Uint16Array(4096)
const rays = []
for (const i of squares) for (const j of squares) {
  const dx=(i&7)-(j&7), dy=(i>>3)-(j>>3)
  relative[i*64+j] = (dy+7)*15+dx+7
  if (i===j || (dx && dy && Math.abs(dx)!==Math.abs(dy))) continue
  const stride = Math.sign(dx)+8*Math.sign(dy)
  rays.push({i,j,stride,kind:dx&&dy?1:0})
}

export function encode(fen) {
  const game = new Chess(fen)
  const [,turn,rights,ep] = fen.split(' ')
  const flip = turn==='w' ? 0 : 56
  const order = squares.map(i => i^flip)
  const pieces = new Uint8Array(64)
  for (const cell of game.board().flat()) {
    if (!cell) continue
    pieces[sq(cell.square)^flip] = 1 + 'pnbrqk'.indexOf(cell.type) + (cell.color===turn?0:6)
  }
  const castle = [...(flip?'kqKQ':'KQkq')].reduce((c,bit,i) => c | (Number(rights.includes(bit))<<i),0)
  const moves = game.moves({verbose:true}).filter(m=>!m.promotion || m.promotion==='q')
    .map(m=>({uci:m.lan,san:m.san,from:sq(m.from),to:sq(m.to)}))
  if (!moves.length) throw Error('This position has no legal moves.')
  // For each pair of aligned squares the four visibility lanes represent
  // straight, diagonal, and the same directions with one intervening piece.
  const lane = new Int8Array(4096).fill(-1)
  for (const {i,j,stride,kind} of rays) {
    let n=0
    for(let p=j+stride;p!==i;p+=stride) if(pieces[p]) n++
    if(n<2) lane[64*i+j]=kind+2*n
  }
  return {fen,turn,order,pieces,castle,ep:ep==='-'?0:ep.charCodeAt(0)-96,moves,lane,relative}
}
