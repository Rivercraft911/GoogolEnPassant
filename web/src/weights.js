// Parse the original MLX exports. Browsers verify the entire file before
// interpreting shapes. The data section can begin at an unaligned offset.
const group = key => key.split('.')[0]
const large = /^blocks\.\d+\.(qkv|proj|up|down)\.weight$/
const bufferSize = 1024 * 1024

export async function weights(file, spec, wasm) {
  const bytes = new Uint8Array(await crypto.subtle.digest('SHA-256', file))
  const hash = Array.from(bytes, x => x.toString(16).padStart(2, '0')).join('')
  if (file.byteLength !== spec.bytes || hash !== spec.sha256) {
    throw Error('Incomplete model download. Refresh the page to try again.')
  }
  const length = Number(new DataView(file).getBigUint64(0, true))
  const index = JSON.parse(new TextDecoder().decode(new Uint8Array(file, 8, length)))
  delete index.__metadata__
  const sizes = {}, tensors = Object.create(null), packed = new Map()
  let offset = bufferSize
  const memory = wasm && new WebAssembly.Memory({initial: Math.ceil((spec.bytes + offset)/65536)})
  const engine = wasm && new WebAssembly.Instance(wasm, {js: {memory}}).exports
  for (const [key, {dtype, shape, data_offsets: [start, end]}] of Object.entries(index)) {
    const n = shape.reduce((a,b) => a*b, 1)
    if (dtype !== 'F32' || end - start !== n*4) throw Error('Unrecognized parameter type.')
    const data = new Float32Array(file.slice(8 + length + start, 8 + length + end))
    sizes[group(key)] = (sizes[group(key)] || 0) + data.length
    if (engine && large.test(key)) {
      const [out, inner] = shape
      if (out % 16 || 64*(out + inner)*4 > bufferSize) throw Error('Unexpected projection size.')
      const w = new Float32Array(memory.buffer, offset, n)
      // Store one group of 16 output channels for each input channel.
      let at = 0
      for (let j = 0; j < out; j += 16)
        for (let k = 0; k < inner; k++)
          for (let i = 0; i < 16; i++) w[at++] = data[(j+i)*inner+k]
      packed.set(key, {offset, out, inner})
      offset += 4*n
    } else {
      tensors[key] = data
    }
  }
  const sum = keys => keys.split(' ').reduce((n,k) => n + sizes[k], 0)
  const counts = {
    embedding: sum('piece square castle ep'), block: sizes.blocks/4,
    templates: sizes.templates, norm: sizes.norm, direct: sum('pq pk'),
    echo: sum('query key content slots exchange judge delta'), value: sum('v1 v2 v3')
  }
  if (Object.values(counts).reduce((a,b) => a+b, 0) + counts.block*3 !== spec.params)
    throw Error('Unexpected model size.')

  function linear(name, x, rows = 64) {
    const key = name + '.weight'
    if (packed.has(key)) {
      const {offset, out, inner} = packed.get(key)
      if (rows !== 64 || x.length !== 64*inner) throw Error('Unexpected matrix dimensions.')
      new Float32Array(memory.buffer, 0, x.length).set(x)
      engine.linear(0, offset, x.byteLength, inner*4, out*4)
      return new Float32Array(memory.buffer, x.byteLength, 64*out).slice()
    }
    const w = tensors[key], bias = tensors[name + '.bias']
    const k = x.length / rows, n = w.length / k
    const y = new Float32Array(rows*n)
    for (let r = 0; r < rows; r++) {
      for (let j = 0; j < n; j++) {
        let value = 0
        for (let i = 0; i < k; i++) value += x[r*k+i]*w[j*k+i]
        y[r*n+j] = bias ? value + bias[j] : value
      }
    }
    return y
  }
  return {spec, counts, tensors, linear}
}
