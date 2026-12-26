// Minimal scalar-Wasm smoke test: instantiate module, check exports, memory,
// buffer bounds and init/reset ABI behavior. Does not load model weights.
// Run from repo root: deno run --allow-read scripts/smoke_wasm.mjs web/pocket.wasm

import { readFileSync } from "node:fs";
import process from "node:process";

const wasmPath = process.argv[2] ?? "web/pocket.wasm";
const WEIGHT_BYTES = 103668480;
const FOOTPRINT_BYTES = 115754496;
const MEMORY_PAGES = 1768;
const MEMORY_BYTES = MEMORY_PAGES * 65536;
const VOCAB_SIZE = 49152;
const MAX_SEQ_LEN = 256;

function assert(condition, message) {
    if (!condition) {
        throw new Error(message);
    }
}

const bytes = readFileSync(wasmPath);
assert(WebAssembly.validate(bytes), "WebAssembly.validate returned false");

const module = new WebAssembly.Module(bytes);
const imports = WebAssembly.Module.imports(module);
assert(imports.length === 0, `expected zero imports, got ${imports.length}`);

const wasmExports = WebAssembly.Module.exports(module);
const expectedExports = new Map([
    ["memory", "memory"],
    ["pocket_get_weights_buf", "function"],
    ["pocket_init", "function"],
    ["pocket_eval_token", "function"],
    ["pocket_get_logits", "function"],
    ["pocket_reset_kv", "function"],
    ["pocket_get_memory_footprint", "function"],
]);
assert(
    wasmExports.length === expectedExports.size,
    `export count mismatch: got ${wasmExports.length}, expected ${expectedExports.size}`,
);
for (const [name, kind] of expectedExports) {
    const found = wasmExports.find((entry) => entry.name === name);
    assert(found !== undefined, `missing export: ${name}`);
    assert(found.kind === kind, `export ${name} has kind ${found.kind}, expected ${kind}`);
}

const instance = new WebAssembly.Instance(module, {});
const api = instance.exports;

assert(api.memory instanceof WebAssembly.Memory, "memory export is not WebAssembly.Memory");
assert(
    api.memory.buffer.byteLength === MEMORY_BYTES,
    `memory size mismatch: got ${api.memory.buffer.byteLength}, expected ${MEMORY_BYTES}`,
);

let growRefused = false;
try {
    const previousPages = api.memory.grow(1);
    growRefused = previousPages === -1;
} catch (error) {
    growRefused = error instanceof RangeError;
}
assert(growRefused, "memory.grow(1) was accepted despite initial == max");
assert(
    api.memory.buffer.byteLength === MEMORY_BYTES,
    "memory buffer changed size after refused grow",
);

const footprint = api.pocket_get_memory_footprint() >>> 0;
assert(
    footprint === FOOTPRINT_BYTES,
    `footprint mismatch: got ${footprint}, expected ${FOOTPRINT_BYTES}`,
);
assert(footprint <= 128 * 1024 * 1024, "footprint exceeds 128 MiB budget");
assert(footprint < MEMORY_BYTES, "static footprint does not fit in fixed linear memory");

for (const badSize of [0, WEIGHT_BYTES - 1, WEIGHT_BYTES + 1, 0xffffffff]) {
    assert(
        api.pocket_get_weights_buf(badSize) === 0,
        `pocket_get_weights_buf(${badSize}) should return NULL`,
    );
}
const weightsPtr = api.pocket_get_weights_buf(WEIGHT_BYTES) >>> 0;
assert(weightsPtr !== 0, "pocket_get_weights_buf(exact size) returned NULL");
assert(weightsPtr % 64 === 0, `weights buffer not 64-byte aligned: ${weightsPtr}`);
assert(
    weightsPtr + WEIGHT_BYTES <= MEMORY_BYTES,
    "weights buffer extends past linear memory",
);

const logitsPtr = api.pocket_get_logits() >>> 0;
assert(logitsPtr !== 0, "pocket_get_logits returned NULL");
assert(logitsPtr % 4 === 0, `logits buffer not 4-byte aligned: ${logitsPtr}`);
assert(
    logitsPtr + VOCAB_SIZE * 4 <= MEMORY_BYTES,
    "logits buffer extends past linear memory",
);

const memoryBytes = new Uint8Array(api.memory.buffer);
memoryBytes[weightsPtr] = 0xa5;
memoryBytes[weightsPtr + WEIGHT_BYTES - 1] = 0x5a;
assert(memoryBytes[weightsPtr] === 0xa5, "weights first byte write failed");
assert(
    memoryBytes[weightsPtr + WEIGHT_BYTES - 1] === 0x5a,
    "weights last byte write failed",
);

api.pocket_reset_kv();
assert(api.pocket_eval_token(0, 0) !== 0, "eval before init should fail");

for (const badInit of [-1, 0, MAX_SEQ_LEN + 1]) {
    assert(api.pocket_init(badInit) !== 0, `pocket_init(${badInit}) should fail`);
}
assert(api.pocket_init(MAX_SEQ_LEN) === 0, "pocket_init(256) should succeed");
assert(api.pocket_eval_token(-1, 0) !== 0, "negative token should fail");
assert(api.pocket_eval_token(VOCAB_SIZE, 0) !== 0, "out-of-range token should fail");
assert(api.pocket_eval_token(0, -1) !== 0, "negative position should fail");
assert(api.pocket_eval_token(0, MAX_SEQ_LEN) !== 0, "out-of-range position should fail");

api.pocket_reset_kv();
api.pocket_reset_kv();

console.log(`PASS validate: ${bytes.byteLength} byte wasm`);
console.log("PASS imports: 0");
console.log("PASS exports: memory + 6 functions");
console.log(
    `PASS memory: initial=max=${MEMORY_PAGES} pages (${MEMORY_BYTES} bytes), grow refused`,
);
console.log(
    `PASS footprint: ${footprint} bytes (${(footprint / (1024 * 1024)).toFixed(2)} MiB), ` +
        `headroom=${MEMORY_BYTES - footprint} bytes`,
);
console.log(
    `PASS weights buffer: ptr=${weightsPtr}, size=${WEIGHT_BYTES}, wrong sizes=NULL`,
);
console.log(`PASS logits buffer: ptr=${logitsPtr}, size=${VOCAB_SIZE * 4}`);
console.log("PASS init bounds: invalid rejected, 256 accepted");
console.log("PASS reset: safe before/after init; eval bounds rejected");
console.log("SMOKE RESULT: ALL PASS");
