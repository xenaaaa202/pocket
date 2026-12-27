// Headless Deno parity gate: load artifacts/pocket.bin into web/pocket.wasm and
// verify greedy 16-token output against the Slice 2 reference for both prompts.
// Run from repo root: deno run --allow-read scripts/parity_wasm.mjs

import { readFileSync } from "node:fs";
import process from "node:process";

const wasmPath = process.argv[2] || "web/pocket.wasm";
const weightsPath = process.argv[3] || "artifacts/pocket.bin";
const promptsHeaderPath = process.argv[4] || "src/test_prompts.h";
const referenceHeaderPath = process.argv[5] || "src/reference_expected.h";

const WEIGHT_BYTES = 103668480;
const VOCAB_SIZE = 49152;
const MAX_SEQ_LEN = 256;
const N_GENERATE = 16;
const TOP5_TOLERANCE = 0.25;

function assert(condition, message) {
    if (!condition) {
        throw new Error(message);
    }
}

function parseIntArray(text, label) {
    const values = text.split(",").map((value) => value.trim()).filter((value) => value.length > 0);
    return values.map((value) => {
        const parsed = Number.parseInt(value, 10);
        assert(Number.isInteger(parsed), `${label}: invalid integer ${value}`);
        return parsed;
    });
}

function parsePromptsHeader(text) {
    const prompts = [];
    const arrayPattern = /static const int POCKET_TEST_PROMPT_(\d+)_IDS\[(\d+)\]\s*=\s*\{([^}]*)\};/g;
    let match;
    while ((match = arrayPattern.exec(text)) !== null) {
        const index = Number.parseInt(match[1], 10);
        const declared = Number.parseInt(match[2], 10);
        const ids = parseIntArray(match[3], `prompt ${index}`);
        assert(ids.length === declared, `prompt ${index}: declared ${declared} ids, got ${ids.length}`);
        prompts[index] = ids;
    }
    const labels = {};
    const tablePattern = /\{\s*"([^"]+)",\s*POCKET_TEST_PROMPT_(\d+)_IDS,\s*(\d+)\s*\}/g;
    while ((match = tablePattern.exec(text)) !== null) {
        labels[Number.parseInt(match[2], 10)] = match[1];
    }
    return { prompts, labels };
}

function parseReferenceHeader(text) {
    const expected = {};
    const arrayPattern = /static const (?:int|float) POCKET_REFERENCE_(\d+)_([A-Z0-9_]+)\[(\d+)\]\s*=\s*\{([^}]*)\};/g;
    let match;
    while ((match = arrayPattern.exec(text)) !== null) {
        const index = Number.parseInt(match[1], 10);
        const name = match[2];
        const declared = Number.parseInt(match[3], 10);
        const body = match[4];
        let values;
        if (name === "TOP5_LOGITS") {
            values = body
                .split(",")
                .map((value) => value.trim())
                .filter((value) => value.length > 0)
                .map((value) => Number.parseFloat(value.replace(/f$/, "")));
        } else {
            values = parseIntArray(body, `reference ${index} ${name}`);
        }
        assert(values.length === declared, `reference ${index} ${name}: declared ${declared}, got ${values.length}`);
        if (!expected[index]) {
            expected[index] = {};
        }
        expected[index][name] = values;
    }
    return expected;
}

function top5Logits(logits) {
    const ranked = [];
    for (let index = 0; index < logits.length; index += 1) {
        const value = logits[index];
        if (!Number.isFinite(value)) {
            throw new Error(`non-finite logit at index ${index}: ${value}`);
        }
        if (ranked.length < 5) {
            ranked.push({ id: index, value });
            ranked.sort((a, b) => b.value - a.value || a.id - b.id);
        } else if (value > ranked[4].value) {
            ranked[4] = { id: index, value };
            ranked.sort((a, b) => b.value - a.value || a.id - b.id);
        }
    }
    return ranked;
}

function argmax(logits) {
    let bestId = 0;
    let bestValue = logits[0];
    for (let index = 1; index < logits.length; index += 1) {
        if (logits[index] > bestValue) {
            bestValue = logits[index];
            bestId = index;
        }
    }
    return bestId;
}

assert(Number.isInteger(WEIGHT_BYTES) && WEIGHT_BYTES === 103668480, "weight size constant mismatch");

const wasmBytes = readFileSync(wasmPath);
assert(WebAssembly.validate(wasmBytes), "web/pocket.wasm failed WebAssembly.validate");
const module = new WebAssembly.Module(wasmBytes);
assert(WebAssembly.Module.imports(module).length === 0, "expected zero Wasm imports");
const instance = new WebAssembly.Instance(module, {});
const api = instance.exports;
const memory = api.memory;
assert(memory instanceof WebAssembly.Memory, "missing exported memory");
assert(memory.buffer.byteLength === 1768 * 65536, "unexpected linear memory size");

const weights = readFileSync(weightsPath);
assert(weights.byteLength === WEIGHT_BYTES, `weights size mismatch: ${weights.byteLength}`);

const weightsPtr = api.pocket_get_weights_buf(WEIGHT_BYTES) >>> 0;
assert(weightsPtr !== 0, "pocket_get_weights_buf returned NULL");
const weightsView = new Uint8Array(memory.buffer, weightsPtr, WEIGHT_BYTES);
weightsView.set(weights);
console.log(`Loaded ${weights.byteLength} weight bytes directly into Wasm memory at offset ${weightsPtr}`);

const logitsPtr = api.pocket_get_logits() >>> 0;
assert(logitsPtr !== 0, "pocket_get_logits returned NULL");
const logits = new Float32Array(memory.buffer, logitsPtr, VOCAB_SIZE);

const promptDoc = parsePromptsHeader(readFileSync(promptsHeaderPath, "utf8"));
const expectedDoc = parseReferenceHeader(readFileSync(referenceHeaderPath, "utf8"));
const promptIds = promptDoc.prompts.filter((value) => value !== undefined);
assert(promptIds.length === 2, `expected 2 prompts, got ${promptIds.length}`);

let failed = false;
for (let promptIndex = 0; promptIndex < promptIds.length; promptIndex += 1) {
    const index = promptIndex + 1;
    const ids = promptDoc.prompts[index];
    const expected = expectedDoc[index];
    assert(ids !== undefined && expected !== undefined, `missing fixture for prompt ${index}`);
    assert(ids.length + N_GENERATE <= MAX_SEQ_LEN, `prompt ${index} too long`);
    assert(api.pocket_init(MAX_SEQ_LEN) === 0, `pocket_init failed for prompt ${index}`);

    let pos = 0;
    for (let i = 0; i < ids.length; i += 1) {
        const rc = api.pocket_eval_token(ids[i], pos);
        assert(rc === 0, `prompt ${index} prefill eval failed at pos ${pos}: ${rc}`);
        pos += 1;
    }

    const firstTop = top5Logits(logits);
    const expectedTopIds = expected.TOP5_IDS;
    const expectedTopLogits = expected.TOP5_LOGITS;
    let maxDiff = 0;
    for (let rank = 0; rank < 5; rank += 1) {
        assert(
            firstTop[rank].id === expectedTopIds[rank],
            `prompt ${index} top5 id mismatch at rank ${rank}: got ${firstTop[rank].id}, expected ${expectedTopIds[rank]}`,
        );
        const diff = Math.abs(firstTop[rank].value - expectedTopLogits[rank]);
        if (diff > maxDiff) {
            maxDiff = diff;
        }
    }
    assert(maxDiff <= TOP5_TOLERANCE, `prompt ${index} top5 logit diff ${maxDiff} > ${TOP5_TOLERANCE}`);

    const generated = [];
    for (let step = 0; step < N_GENERATE; step += 1) {
        const nextId = argmax(logits);
        generated.push(nextId);
        if (step < N_GENERATE - 1) {
            const rc = api.pocket_eval_token(nextId, pos);
            assert(rc === 0, `prompt ${index} decode eval failed at pos ${pos}: ${rc}`);
            pos += 1;
        }
    }

    const expectedIds = expected.GENERATED_IDS;
    assert(generated.length === expectedIds.length, `prompt ${index} generated length mismatch`);
    let allMatch = true;
    for (let i = 0; i < expectedIds.length; i += 1) {
        if (generated[i] !== expectedIds[i]) {
            allMatch = false;
        }
    }

    console.log(`prompt ${index} (${promptDoc.labels[index] || `prompt ${index}`}):`);
    console.log(`  top5 IDs:     ${firstTop.map((entry) => `${entry.id}(${entry.value.toFixed(4)})`).join(" ")}`);
    console.log(`  max top5 diff vs reference: ${maxDiff.toPrecision(6)}`);
    console.log(`  generated IDs: ${generated.join(" ")}`);
    console.log(`  reference IDs: ${expectedIds.join(" ")}`);
    if (!allMatch) {
        failed = true;
        console.error(`FAIL prompt ${index}: greedy 16-token output differs from Slice 2 reference`);
    } else {
        console.log(`PASS prompt ${index}: exact 16/16 greedy token parity`);
    }
}

if (failed) {
    process.exit(1);
}
console.log("PARITY RESULT: ALL PASS (2/2 prompts, 16/16 tokens each)");
