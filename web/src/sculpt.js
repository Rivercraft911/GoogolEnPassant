import {
  BoxGeometry, BufferGeometry, CircleGeometry, Color, ExtrudeGeometry, Float32BufferAttribute,
  Group, InstancedMesh, LatheGeometry, Matrix4, MeshBasicMaterial, MeshLambertMaterial,
  MeshPhysicalMaterial, Shape, SphereGeometry, Vector2
} from 'three'
import {mergeGeometries} from 'three/addons/utils/BufferGeometryUtils.js'

const tau = 2*Math.PI
const names = {p:'Pawn', n:'Knight', b:'Bishop', r:'Rook', q:'Queen', k:'King'}
const foot = {p:.306, n:.366, b:.353, r:.37, q:.387, k:.399}
const size = .90
const shadeRadius = 1.56, shadeShift = .09

// The small grooves in the turning profiles retain some shade even under a
// hemispheric fill. The two players share the same mesh, tinted per instance.
function shaded(mesh, value=1) {
  const n=mesh.getAttribute('position').count
  const color=new Float32Array(n*3)
  for(let i=0;i<n;i++){
    const v=typeof value==='function'?value(i):value
    color[3*i]=color[3*i+1]=color[3*i+2]=v
  }
  mesh.deleteAttribute('uv')
  if(!mesh.index)mesh.setIndex(Array.from({length:n},(_,i)=>i))
  mesh.setAttribute('color',new Float32BufferAttribute(color,3))
  return mesh
}

function turn(profile,sides=34) {
  const mesh=new LatheGeometry(profile.map(([r,y])=>new Vector2(r,y)),sides)
  return shaded(mesh,i=>profile[i%profile.length][2]??1)
}

// Connect corresponding points in cross sections of a carved surface.
function loft(rows,steps,section,{open=false,shade=1}={}) {
  const p=[],faces=[]
  const count=open?steps+1:steps
  for(let i=0;i<rows.length;i++){
    for(let j=0;j<count;j++){
      p.push(...section(rows[i],j/steps))
      if(i===0||j===steps)continue
      const a=(i-1)*count+j,b=(i-1)*count+(j+1)%count
      faces.push(a,a+count,b,b,a+count,b+count)
    }
  }
  const mesh=new BufferGeometry()
  mesh.setAttribute('position',new Float32BufferAttribute(p,3))
  mesh.setIndex(faces)
  mesh.computeVertexNormals()
  return shaded(mesh,shade)
}

function orb(x,y,z,rx,ry=rx,rz=rx,shade=1,segments=16) {
  return shaded(new SphereGeometry(1,segments,Math.ceil(segments*.7))
    .scale(rx,ry,rz).translate(x,y,z),shade)
}

function carved(shape,depth,edge=.007) {
  const g=new ExtrudeGeometry(shape,{depth,bevelEnabled:true,bevelSize:edge,
    bevelThickness:edge,bevelSegments:1,curveSegments:4})
  return shaded(g)
}

function base(type) {
  const r=foot[type],scale=type==='p' ? .82 : 1
  return [
    [0,.006,.45],[r*.90,.006,.48],[r*.96,.022,.72],[r,.046],[r,.085],
    [r*.99,.100],[r*.96,.114],[r*.89,.127,.63],[r*.88,.138,.32],
    [r*.915,.146,.87],[r*.918,.163],[r*.89,.177],
    [r*.77,.211],[r*.72,.237,.78],[r*.72,.25,.34],[r*.76,.259],
    [r*.76,.274],[r*.71,.289],[r*.65,.295]
  ].map(([x,y,k])=>[x,y*scale,k])
}

function collar(y,r) {
  return [
    [r*.64,y-.044,.65],[r*.9,y-.027],[r,y-.006],[r,y+.025],
    [r*.95,y+.035],[r*.7,y+.056,.7],[r*.66,y+.075,.6],
    [r*.82,y+.08],[r*.83,y+.104],[r*.77,y+.116],[r*.6,y+.123,.7]
  ]
}

function pawn() {
  return [turn([...base('p'),[.161,.258],[.132,.305],[.106,.382],
    [.098,.47],[.108,.53],[.127,.547,.6],[.179,.56],
    [.191,.578],[.189,.602],[.173,.614],[.10,.642,.74],[0,.646]],24),
    orb(0,.766,0,.184,.189,.184,1,24)]
}

function rook() {
  const pieces=[turn([...base('r'),[.244,.315],[.221,.36],[.203,.57],
    [.205,.72],[.219,.749,.64],[.26,.762],[.268,.789],
    [.266,.804],[.244,.816,.57],[.282,.853],[.315,.877],[.315,.974],
    [.307,.985],[.225,.985],[.22,.978],[.22,.925,.5],[0,.925,.65]],36)]
  const shape=new Shape()
  const a=tau/19
  shape.absarc(0,0,.307,-a,a,false)
  shape.absarc(0,0,.227,a,-a,true)
  shape.closePath()
  const tooth=carved(shape,.143).rotateX(-Math.PI/2).translate(0,.974,0)
  for(let i=0;i<6;i++)pieces.push(tooth.clone().rotateY(i*tau/6))
  return pieces
}

function bishop() {
  // The diagonal notch actually cuts all the way through the mitre.
  const neck=turn([...base('b'),[.206,.313],[.162,.378],[.12,.489],
    [.106,.625],[.111,.728],[.132,.79],...collar(.834,.228),
    [.145,.975],[.18,1.01],[.194,1.055],[.196,1.075]],40)
  const cut=[[.196,1.073],[.195,1.09],[.188,1.115],[.17,1.155],[.139,1.201],
    [.109,1.238],[.08,1.275],[.058,1.304],[.039,1.33],[0,1.339]]
  const parts=[neck,orb(0,1.373,0,.068)]
  const plane=(r,y,side)=>Math.max(-r,Math.min(r,(y-1.121)*.99+side*.032))
  for(const side of [-1,1]){
    const outline=cut.slice()
    // Insert the exact intersection of the bevel with the tapered top.
    for(let i=1;i<outline.length;i++){
      const [r0,y0]=outline[i-1],[r1,y1]=outline[i]
      if(plane(r1,y1,side)<r1)continue
      const t=(r0-(y0-1.121)*.99-side*.032)/(r0-r1+.99*(y1-y0))
      outline.splice(i,0,[r0+t*(r1-r0),y0+t*(y1-y0)])
      if(side===1)outline.splice(i+1)
      break
    }
    parts.push(loft(outline,26,([r,y],t)=>{
      const limit=r?Math.acos(plane(r,y,side)/r):0
      const a=side===1?(t*2-1)*limit:limit+t*(tau-2*limit)
      return [r*Math.cos(a),y,r*Math.sin(a)]
    },{open:true}))
    parts.push(loft(outline,1,([r,y],t)=>{
      const x=plane(r,y,side)
      return [x,y,-side*(2*t-1)*Math.sqrt(Math.max(0,r*r-x*x))]
    },{open:true,shade:.45}))
  }
  parts.push(shaded(new CircleGeometry(.196,40).rotateX(-Math.PI/2).translate(0,1.075,0),.5))
  return parts
}

function queen() {
  const body=turn([...base('q'),[.207,.324],[.164,.405],[.126,.54],
    [.114,.735],[.125,.905],[.154,1.008],...collar(1.055,.259),
    [.148,1.195],[.189,1.237],[.207,1.269],[.204,1.292,.64],[.16,1.32],
    [.155,1.368],[.142,1.403],[.097,1.443],[.04,1.454],[0,1.454]])
  const crown=loft([[.18,1.269,0],[.22,1.312,.14],[.256,1.365,1],
    [.226,1.365,1],[.187,1.312,.14],[.157,1.279,0]],64,([r,y,k],t)=>{
      const a=tau*t, peak=Math.pow((1+Math.cos(a*8))/2,1.8)
      const radius=r+.024*k*peak
      return [radius*Math.cos(a),y+.137*k*peak,radius*Math.sin(a)]
    })
  const parts=[body,crown,orb(0,1.505,0,.081)]
  for(let i=0;i<8;i++){
    const a=tau*i/8
    parts.push(orb(.27*Math.cos(a),1.504,.27*Math.sin(a),.034,.034,.034,1,10))
  }
  return parts
}

function king() {
  const body=turn([...base('k'),[.233,.325],[.185,.425],[.154,.58],[.143,.785],
    [.151,.97],[.18,1.07],...collar(1.118,.277),
    [.18,1.279],[.222,1.324],[.254,1.397],[.263,1.459],
    [.252,1.485],[.228,1.494,.62],[.224,1.51],[.246,1.522],
    [.246,1.545],[.207,1.563],[.116,1.584],[.073,1.6],[0,1.6]],32)
  const cross=new Shape()
  const path=[[-.032,0],[.032,0],[.032,.122],[.136,.122],[.136,.182],
    [.032,.182],[.032,.275],[-.032,.275],[-.032,.182],[-.136,.182],
    [-.136,.122],[-.032,.122]]
  cross.moveTo(...path[0])
  for(const v of path.slice(1))cross.lineTo(...v)
  cross.closePath()
  return [body,carved(cross,.066,.008).translate(0,1.578,-.033)]
}

function knight() {
  // Elliptical sections along the S-shaped neck, with the muzzle lofted
  // along its own axis. The ears, mane and nostrils are modelled in relief.
  const horizontal=([y,left,right,width,z=0],t)=>[
    (left+right+(right-left)*Math.cos(tau*t))/2,y,z+width*Math.sin(tau*t)]
  const plinth=turn([...base('n'),[.244,.31],[.239,.328],[0,.328]])
  const neck=loft([
    [.30,-.233,.229,.224],[.355,-.242,.249,.218],[.427,-.236,.277,.201],
    [.51,-.191,.297,.184],[.58,-.12,.304,.17],[.657,-.038,.305,.149],
    [.739,.01,.294,.138],[.82,.026,.278,.137],[.89,.005,.262,.144],
    [.97,-.058,.222,.15],[1.056,-.111,.172,.15],
    [1.124,-.14,.112,.136],[1.19,-.123,.06,.103],[1.213,-.09,0,.066],
    [1.219,-.06,-.06,.001]
  ],28,horizontal)
  const head=loft([
    [.097,1.074,.062,.08],[.052,1.094,.112,.125],[.006,1.084,.159,.157],
    [-.055,1.055,.18,.168],[-.109,1.025,.163,.153],[-.168,.984,.137,.128],
    [-.231,.939,.105,.097],[-.306,.883,.094,.09],[-.347,.851,.1,.102],
    [-.386,.826,.103,.1],[-.417,.8,.077,.086],[-.438,.786,.048,.064],
    [-.446,.782,0,0]
  ],28,([x,y,h,w],t)=>[x-.56*h*Math.cos(tau*t),y+.828*h*Math.cos(tau*t),w*Math.sin(tau*t)])
  const crest=[
    [.32,.17,.234,.047],[.422,.197,.296,.064],[.574,.232,.356,.079],
    [.735,.221,.371,.084],[.842,.208,.369,.082],[.957,.173,.328,.081],
    [1.04,.135,.291,.078],[1.127,.032,.223,.078],[1.202,-.063,.124,.067],
    [1.239,-.088,.05,.047],[1.244,-.087,-.06,.01]
  ]
  const locks=[]
  for(let i=0;i<crest.length-1;i++){
    const a=crest[i],b=crest[i+1]
    for(const t of [0,.26,.58,.84]){
      const [y,x0,x1,w]=a.map((v,j)=>v+t*(b[j]-v))
      const ridge=Math.sin(t*Math.PI)
      locks.push([y,x0,x1+.015*ridge,w*(1+.22*ridge)])
    }
  }
  locks.push(crest.at(-1))
  const mane=loft(locks,14,horizontal,{shade:i=>[.38,.68,.86,.62][Math.floor(i/14)%4]})
  const parts=[plinth,neck,head,mane]
  for(const sign of [-1,1]){
    parts.push(loft([
      [1.129,-.145,-.037,.046,.082*sign],[1.204,-.152,-.049,.047,.083*sign],
      [1.26,-.16+sign*.01,-.066+sign*.01,.038,.091*sign],
      [1.312,-.158+sign*.024,-.102+sign*.024,.025,.104*sign],
      [1.35,-.161+sign*.028,-.161+sign*.028,0,.131*sign]
    ],12,horizontal))
    parts.push(orb(0,0,.13*sign,.035,.015,.011,.074,12)
      .rotateZ(.26).translate(-.162,1.067,0))
    parts.push(orb(-.397,.863,.087*sign,.023,.014,.01,.12,10))
    parts.push(orb(0,0,.087*sign,.068,.007,.009,.21,10)
      .rotateZ(.44).translate(-.356,.806,0))
  }
  return parts
}

function square(i) {
  return [(i&7)-3.5,3.5-(i>>3)]
}

function placement(fen) {
  const rows=fen.split(' ')[0].split('/')
  if(rows.length!==8)throw new Error('Expected eight ranks')
  const pieces=[]
  for(let r=0;r<8;r++){
    let file=0
    for(const c of rows[r]){
      if(/[1-8]/.test(c)){file+=Number(c);continue}
      const type=c.toLowerCase()
      if(!names[type])throw new Error('Unrecognized chess piece')
      pieces.push({type,id:(7-r)*8+file,black:c===type})
      file++
    }
    if(file!==8)throw new Error('Expected eight files')
  }
  return pieces
}

function shadows() {
  // Radial contact shade with a short tail away from the key light.
  const profile=[[0,.76],[.9,.71],[1,.51],[1.12,.29],[1.34,.1],[shadeRadius,0]]
  const g=loft(profile,28,([r],t)=>[
    r*(Math.cos(tau*t)+shadeShift),.003,-r*(Math.sin(tau*t)+shadeShift)])
  const rgba=profile.flatMap(([,a])=>Array.from({length:28},()=>[1,1,1,a])).flat()
  g.setAttribute('color',new Float32BufferAttribute(rgba,4))
  return g
}

/** Board plane y=0. Each tile instance ID is a standard square index, a1=0. */
export function chessboard(fen,focus=null) {
  const pieces=placement(fen)
  const group=new Group()
  group.name='Position'
  const matrix=new Matrix4()
  function instance(name,geometry,material,n) {
    const obj=new InstancedMesh(geometry,material,n)
    obj.name=name
    group.add(obj)
    return obj
  }
  const deck=new MeshLambertMaterial()
  const tile=instance('Squares',new BoxGeometry(1,.0625,1),deck,64)
  const light=new Color(0xe6d2b2),dark=new Color(0x314466),orange=new Color(0xff8d16)
  for(let i=0;i<64;i++){
    const [x,z]=square(i)
    tile.setMatrixAt(i,matrix.makeTranslation(x,-.03125,z))
    tile.setColorAt(i,i===focus?orange:((i&7)+(i>>3))%2?light:dark)
  }
  const edge=instance('Inlaid edge',new BoxGeometry(),deck,3)
  const sections=[
    [8,-.104,.083,0xdeb98a],[7.97,-.154,.017,0x906232],[7.96,-.1975,.07,0xe4c9a1]
  ]
  sections.forEach(([span,y,h,color],i)=>{
    edge.setMatrixAt(i,matrix.makeScale(span,h,span).setPosition(0,y,0))
    edge.setColorAt(i,new Color(color))
  })
  if(!pieces.length)return group
  const shade=instance('Contact shade',shadows(),new MeshBasicMaterial({
    transparent:true,depthWrite:false,vertexColors:true,color:0x0a1529
  }),pieces.length)
  // Keep the radial fade just inside the plinth, including float32 rounding.
  const radius=(r,t)=>Math.min(r,(3.999-t)/(shadeRadius*(1+shadeShift)),
    (3.999+t)/(shadeRadius*(1-shadeShift)))
  pieces.forEach(({id,type},i)=>{
    const [x,z]=square(id),r=foot[type]*size
    shade.setMatrixAt(i,matrix.makeScale(radius(r,x),1,radius(r,-z)).setPosition(x,0,z))
  })
  const white=new Color(0xffeece),black=new Color(0x061631)
  // A restrained blue rim keeps the ebony men visible against the dark page.
  const material=new MeshPhysicalMaterial({roughness:.31,metalness:.05,vertexColors:true,
    sheen:.64,sheenColor:0x77a0d5,sheenRoughness:.44})
  const make={p:pawn,n:knight,b:bishop,r:rook,q:queen,k:king}
  for(const [type,build] of Object.entries(make)){
    const men=pieces.filter(p=>p.type===type)
    if(!men.length)continue
    const mesh=instance(names[type],mergeGeometries(build()).scale(size,size,size),material,men.length)
    mesh.userData.squares=men.map(p=>p.id)
    men.forEach(({id,black:opponent},i)=>{
      const [x,z]=square(id)
      const angle=type==='n'?(opponent?Math.PI:0)+.23:0
      mesh.setMatrixAt(i,matrix.makeRotationY(angle).setPosition(x,0,z))
      mesh.setColorAt(i,opponent?black:white)
    })
  }
  return group
}
