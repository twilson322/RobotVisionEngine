/* The same as fingerprint.cpp, for the browser's version of the engine. */
import { readFileSync } from "node:fs";

const [WIDTH, HEIGHT] = [640, 480];
const [program, model] = process.argv.slice(2).map(name => readFileSync(name));

function madeUpPhoto() {
  const photo = new Uint8Array(WIDTH * HEIGHT * 4);
  for (let y = 0, at = 0; y < HEIGHT; y++)
    for (let x = 0; x < WIDTH; x++)
      for (let c = 0; c < 4; c++) photo[at++] = ((x * (c + 1)) ^ (y * 3)) + Math.floor((x * y) / 97);
  return photo;
}

const nothing = () => 0;
const system = new Proxy({}, { get: () => nothing });
const { instance } = await WebAssembly.instantiate(program, { env: system, wasi_snapshot_preview1: system });
const engine = instance.exports;
engine._initialize?.();

const memory = (type, at, count) => new type(engine.memory.buffer, at, count);
function place(bytes) {
  const at = engine.malloc(bytes.length);
  memory(Uint8Array, at, bytes.length).set(bytes);
  return at;
}

const open = engine.rve_open(place(model), model.length, 0, 0, 1, 1, 0);
const image = engine.malloc(416 * 416 * 3 + 64);
engine.rve_place_photo(open, place(madeUpPhoto()), WIDTH, HEIGHT, image);
engine.rve_run(open, image);
let hash = 0xcbf29ce484222325n;
const sizes = engine.malloc(12);
for (let k = 0; k < 9; k++) {
  const values = engine.rve_output(open, k, sizes, sizes + 4, sizes + 8);
  const count = memory(Int32Array, sizes, 3).reduce((product, size) => product * size, 1);
  for (const byte of memory(Uint8Array, values, 4 * count)) hash = ((hash ^ BigInt(byte)) * 0x100000001b3n) & 0xffffffffffffffffn;
}
console.log(hash.toString(16).padStart(16, "0"), " WebAssembly SIMD");
const begin = performance.now();
for (let k = 0; k < 20; k++) engine.rve_run(open, image);
console.log(`${((performance.now() - begin) / 20).toFixed(1)} ms for each photo`);
