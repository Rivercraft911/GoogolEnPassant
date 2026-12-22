// Generate a single WebAssembly function for the four large linear maps in
// each block. The 4 x 16 tile keeps the 16 partial vectors in registers.
import wabt from 'wabt'

const four = fn => Array.from({length: 4}, (_, i) => fn(i)).join('\n')
const tile = fn => four(i => four(j => fn(i, j)))
const zero = '(v128.const i32x4 0 0 0 0)'
export async function kernel() {
  const wat = `(module
    (import "js" "memory" (memory 1))
    (func (export "linear") (param $x i32) (param $w i32) (param $y i32)
          (param $k i32) (param $n i32)
      (local $row i32) (local $col i32) (local $a i32) (local $b i32)
      (local $end i32) (local $s v128)
      ${four(j => `(local $b${j} v128)`)}
      ${tile((i,j) => `(local $v${i}${j} v128)`)}
      (loop $rows
        (local.set $col (i32.const 0))
        (local.set $b (local.get $w))
        (loop $columns
          ${tile((i,j) => `(local.set $v${i}${j} ${zero})`)}
          (local.set $a (local.get $x))
          (local.set $end (i32.add (local.get $a) (local.get $k)))
          (loop $dot
            ${four(j => `(local.set $b${j} (v128.load offset=${j*16} (local.get $b)))`)}
            ${four(i => `(local.set $s (v128.load32_splat
                    (i32.add (local.get $a) (i32.mul (local.get $k) (i32.const ${i})))))
              ${four(j => `(local.set $v${i}${j} (f32x4.add (local.get $v${i}${j})
                     (f32x4.mul (local.get $s) (local.get $b${j}))))`)}`)}
            (local.set $b (i32.add (local.get $b) (i32.const 64)))
            (local.set $a (i32.add (local.get $a) (i32.const 4)))
            (br_if $dot (i32.lt_u (local.get $a) (local.get $end))))
          ${tile((i,j) => `(v128.store offset=${j*16}
             (i32.add (i32.add (local.get $y) (local.get $col))
               (i32.mul (local.get $n) (i32.const ${i}))) (local.get $v${i}${j}))`)}
          (local.set $col (i32.add (local.get $col) (i32.const 64)))
          (br_if $columns (i32.lt_u (local.get $col) (local.get $n))))
        (local.set $x (i32.add (local.get $x) (i32.shl (local.get $k) (i32.const 2))))
        (local.set $y (i32.add (local.get $y) (i32.shl (local.get $n) (i32.const 2))))
        (local.set $row (i32.add (local.get $row) (i32.const 4)))
        (br_if $rows (i32.lt_u (local.get $row) (i32.const 64))))))`
  const tools = await wabt()
  const module = tools.parseWat('echo.wat', wat, {simd: true})
  try {
    module.validate()
    return module.toBinary({write_debug_names: false}).buffer
  } finally { module.destroy() }
}
