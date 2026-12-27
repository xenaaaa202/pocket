// Slice 4 static/unit tests for the PWA tokenizer, loader and generation loop.
// Run from repo root: deno test --allow-read scripts/test_pwa.mjs

import { readFileSync } from "node:fs";
import process from "node:process";
import "../web/app.js";

const App = globalThis.PocketApp;
let failures = 0;
let passes = 0;

function assert(condition, message) {
    if (!condition) {
        throw new Error(message);
    }
}

function assertEqual(actual, expected, label) {
    if (actual !== expected) {
        throw new Error(`${label}: expected ${JSON.stringify(expected)}, got ${JSON.stringify(actual)}`);
    }
}

function assertArrayEqual(actual, expected, label) {
    assert(Array.isArray(actual) || ArrayBuffer.isView(actual), `${label}: actual is not array-like`);
    assertEqual(actual.length, expected.length, `${label} length`);
    for (let index = 0; index < expected.length; index += 1) {
        if (Array.isArray(expected[index])) {
            assertEqual(JSON.stringify(actual[index]), JSON.stringify(expected[index]), `${label}[${index}]`);
        } else {
            assertEqual(actual[index], expected[index], `${label}[${index}]`);
        }
    }
}

async function test(name, fn) {
    try {
        await fn();
        passes += 1;
        console.log(`PASS ${name}`);
    } catch (error) {
        failures += 1;
        console.error(`FAIL ${name}: ${error && error.message ? error.message : String(error)}`);
    }
}

function parsePromptHeader(path) {
    const text = readFileSync(path, "utf8");
    const prompts = [];
    const pattern = /static const int POCKET_TEST_PROMPT_(\d+)_IDS\[(\d+)\]\s*=\s*\{([^}]*)\};/g;
    let match;
    while ((match = pattern.exec(text)) !== null) {
        const index = parseInt(match[1], 10);
        const ids = match[3]
            .split(",")
            .map((value) => value.trim())
            .filter((value) => value.length > 0)
            .map((value) => parseInt(value, 10));
        assertEqual(ids.length, parseInt(match[2], 10), `prompt ${index} count`);
        prompts[index] = ids;
    }
    return prompts;
}

function createFakeResponse(chunks, contentLength) {
    let cursor = 0;
    const body = new ReadableStream({
        pull(controller) {
            if (cursor < chunks.length) {
                controller.enqueue(chunks[cursor]);
                cursor += 1;
            } else {
                controller.close();
            }
        },
    });
    return {
        ok: true,
        headers: {
            get(name) {
                if (name.toLowerCase() === "content-length") {
                    return contentLength === undefined ? null : String(contentLength);
                }
                return null;
            },
        },
        body,
        // Deliberately no arrayBuffer()/json(): the loader must stream, not buffer.
    };
}

function createFakeApi() {
    const buffer = new ArrayBuffer(64);
    const returnedPointers = [];
    const api = {
        memory: { buffer },
        pocket_get_weights_buf(size) {
            returnedPointers.push(size);
            return 16;
        },
    };
    return { api, buffer, returnedPointers };
}

function setLogits(view, values) {
    for (let i = 0; i < view.length; i += 1) {
        view[i] = values[i];
    }
}

async function main() {
    await test("app.js exposes PocketApp global", async () => {
        assert(App && typeof App === "object", "PocketApp missing");
        assertEqual(typeof App.buildChatMLPrompt, "function", "buildChatMLPrompt");
        assertEqual(typeof App.createTokenizer, "function", "createTokenizer");
        assertEqual(typeof App.loadWeightsFromResponse, "function", "loadWeightsFromResponse");
        assertEqual(App.MAX_SEQ_LEN, 256, "MAX_SEQ_LEN");
        assertEqual(App.DEFAULT_MAX_NEW_TOKENS, 128, "DEFAULT_MAX_NEW_TOKENS");
        assertEqual(App.EOS_TOKEN_ID, 2, "EOS_TOKEN_ID");
    });

    await test("token budget defaults to 128 and clamps to 256-token context", async () => {
        assertEqual(typeof App.maxNewTokensForPrompt, "function", "maxNewTokensForPrompt");
        assertEqual(App.maxNewTokensForPrompt(1), 128, "short prompt");
        assertEqual(App.maxNewTokensForPrompt(129), 128, "129-token prompt");
        assertEqual(App.maxNewTokensForPrompt(200), 57, "200-token prompt");
        assertEqual(App.maxNewTokensForPrompt(256), 1, "256-token prompt");
    });

    await test("minimal POCKET markup has only prompt, status, stop and output controls", async () => {
        const html = readFileSync("web/index.html", "utf8");
        for (const id of [
            "status",
            "status-text",
            "thinking-dots",
            "status-progress",
            "prompt-form",
            "prompt-input",
            "stop-button",
            "output",
        ]) {
            assert(html.indexOf(`id="${id}"`) !== -1, `missing id ${id}`);
        }
        assert(html.indexOf("load-button") === -1, "load-button must be removed");
        assert(html.indexOf("generate-button") === -1, "generate-button must be removed");
        const statusTag = html.match(/<[^>]*id="status"[^>]*>/);
        const stopTag = html.match(/<[^>]*id="stop-button"[^>]*>/);
        assert(statusTag && /\bhidden\b/.test(statusTag[0]), "status must start hidden");
        assert(stopTag && /\bhidden\b/.test(stopTag[0]), "stop must start hidden");
    });

    const tokenizerDoc = JSON.parse(readFileSync("artifacts/tokenizer.json", "utf8"));
    const promptIds = parsePromptHeader("src/test_prompts.h");
    let tokenizer = null;

    await test("ChatML prompt framing matches Slice 2/4 template", async () => {
        assertEqual(
            App.buildChatMLPrompt("2 + 2 ="),
            "<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n" +
                "<|im_start|>user\n2 + 2 =<|im_end|>\n<|im_start|>assistant\n",
            "ChatML prompt",
        );
    });

    await test("SmolLM tokenizer reproduces Slice 2 prompt token IDs", async () => {
        tokenizer = App.createTokenizer(tokenizerDoc);
        assertArrayEqual(
            tokenizer.encode(App.buildChatMLPrompt("2 + 2 =")),
            promptIds[1],
            "prompt 1",
        );
        assertArrayEqual(
            tokenizer.encode(App.buildChatMLPrompt("What happens when water reaches 100 C?")),
            promptIds[2],
            "prompt 2",
        );
    });

    const sampleCases = [
        ["Hello, world!", [19556, 28, 905, 17]],
        ["What happens when water reaches 100 C?", [1780, 4283, 645, 913, 9732, 216, 33, 32, 32, 340, 47]],
        ["2 + 2 = 4", [34, 1232, 216, 34, 446, 216, 36]],
        ["Café naïve — 日本語", [51, 1939, 2756, 15486, 46494, 1841, 17097, 241, 115, 40993, 179, 120, 248]],
        ["I'm sure it's 2026 and 12345.", [57, 5248, 2090, 357, 506, 216, 34, 32, 34, 38, 284, 216, 33, 34, 35, 36, 37, 30]],
        ["file_name _ test   spaced", [2153, 79, 1245, 2483, 1028, 256, 23861]],
        ["  leading and trailing  ", [216, 2899, 284, 35079, 256]],
        ["multiple     spaces", [30404, 289, 5600]],
        ["line1\nline2\n\nline3", [1311, 33, 198, 1311, 34, 198, 198, 1311, 35]],
        ["emoji 😀 test", [391, 33777, 40303, 218, 1028]],
        ["3.14159", [35, 30, 33, 36, 33, 37, 41]],
        ["don't can't we're I've I'm they'll they'd", [12420, 982, 416, 982, 392, 2316, 339, 3543, 339, 5248, 502, 3060, 502, 6737]],
        ["<|im_start|>user\nHello there<|im_end|>\n", [1, 4093, 198, 19556, 665, 2, 198]],
    ];

    await test("SmolLM BPE/digit-splitting parity on varied text", async () => {
        for (const [text, expectedIds] of sampleCases) {
            assertArrayEqual(tokenizer.encode(text), expectedIds, `encode ${JSON.stringify(text)}`);
            assertEqual(tokenizer.decode(expectedIds), text, `decode ${JSON.stringify(text)}`);
        }
    });

    await test("tokenizer decodes Slice 2 generated text and stops before EOS", async () => {
        assertEqual(
            tokenizer.decode([10539, 28, 216, 34, 1232, 216, 34, 16473, 216, 36, 30]),
            "Yes, 2 + 2 equals 4.",
            "prompt 1 display text",
        );
        assertEqual(
            tokenizer.decode([2427, 913, 9732, 216, 33, 32, 32, 4742, 51, 28, 357, 29177, 253, 980, 1217, 46594]),
            "When water reaches 100°C, it undergoes a process called sublim",
            "prompt 2 display text",
        );
    });

    await test("weights loader streams chunks directly into one Wasm-memory buffer", async () => {
        const fake = createFakeApi();
        const progress = [];
        const response = createFakeResponse(
            [new Uint8Array([1, 2, 3]), new Uint8Array([4, 5]), new Uint8Array([6, 7, 8])],
            8,
        );
        const ptr = await App.loadWeightsFromResponse(response, fake.api, 8, {
            onProgress(done, total) {
                progress.push([done, total]);
            },
        });
        assertEqual(ptr, 16, "returned weights pointer");
        assertArrayEqual(fake.returnedPointers, [8], "requested buffer size");
        assertArrayEqual(new Uint8Array(fake.buffer, 16, 8), [1, 2, 3, 4, 5, 6, 7, 8], "copied weights");
        assertArrayEqual(progress.map((item) => item[0]), [3, 5, 8], "progress counts");
        assertArrayEqual(progress.map((item) => item[1]), [8, 8, 8], "progress totals");
    });

    await test("weights loader rejects bad Content-Length, truncated and oversized streams", async () => {
        const fake = createFakeApi();
        let rejected = false;
        try {
            await App.loadWeightsFromResponse(createFakeResponse([new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8])], 7), fake.api, 8);
        } catch (error) {
            rejected = /content-length/i.test(error.message);
        }
        assert(rejected, "content-length mismatch must reject");

        rejected = false;
        try {
            await App.loadWeightsFromResponse(createFakeResponse([new Uint8Array([1, 2, 3, 4, 5, 6, 7])]), fake.api, 8);
        } catch (error) {
            rejected = /size mismatch/i.test(error.message);
        }
        assert(rejected, "truncated stream must reject");

        rejected = false;
        try {
            await App.loadWeightsFromResponse(createFakeResponse([new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8, 9])]), fake.api, 8);
        } catch (error) {
            rejected = /exceeds|size/i.test(error.message);
        }
        assert(rejected, "oversized stream must reject");
    });

    await test("generation stops on EOS token 2 without emitting it", async () => {
        const fake = createFakeApi();
        const logits = new Float32Array(fake.buffer, 0, 4);
        const calls = [];
        const api = {
            memory: fake.api.memory,
            pocket_get_logits() {
                return 0;
            },
            pocket_reset_kv() {
                calls.push(["reset"]);
            },
            pocket_eval_token(tokenId, pos) {
                calls.push([tokenId, pos]);
                if (tokenId === 10) {
                    setLogits(logits, [0, 0, 0, 0]);
                } else if (tokenId === 11) {
                    setLogits(logits, [0, 2, 0, 0]);
                } else if (tokenId === 1) {
                    setLogits(logits, [0, 0, 3, 0]);
                } else {
                    throw new Error(`unexpected eval ${tokenId} at ${pos}`);
                }
                return 0;
            },
        };
        const emitted = [];
        const prefills = [];
        const result = await App.generate({
            api,
            promptIds: [10, 11],
            eosId: 2,
            vocabSize: 4,
            maxNewTokens: 8,
            logits,
            yieldControl() {
                return Promise.resolve();
            },
            onPrefill(done, total) {
                prefills.push([done, total]);
            },
            onToken(id) {
                emitted.push(id);
            },
        });
        assertArrayEqual(emitted, [1], "emitted tokens");
        assertArrayEqual(result.generated, [1], "result.generated");
        assertEqual(result.stopReason, "eos", "stopReason");
        assertEqual(result.cancelled, false, "cancelled");
        assertArrayEqual(
            calls,
            [["reset"], [10, 0], [11, 1], [1, 2]],
            "eval call sequence",
        );
        assertArrayEqual(prefills, [[1, 2], [2, 2]], "prefill progress");
    });

    await test("generation cancellation stops before the next Wasm eval", async () => {
        const fake = createFakeApi();
        const logits = new Float32Array(fake.buffer, 0, 4);
        const calls = [];
        let cancelled = false;
        const api = {
            memory: fake.api.memory,
            pocket_get_logits() {
                return 0;
            },
            pocket_reset_kv() {},
            pocket_eval_token(tokenId, pos) {
                calls.push([tokenId, pos]);
                if (tokenId === 10) {
                    setLogits(logits, [0, 2, 0, 0]);
                } else if (tokenId === 1) {
                    setLogits(logits, [0, 0, 3, 0]);
                }
                return 0;
            },
        };
        const emitted = [];
        const result = await App.generate({
            api,
            promptIds: [10],
            eosId: 2,
            vocabSize: 4,
            maxNewTokens: 5,
            logits,
            isCancelled() {
                return cancelled;
            },
            yieldControl() {
                return Promise.resolve();
            },
            onToken(id) {
                emitted.push(id);
                cancelled = true;
            },
        });
        assertArrayEqual(emitted, [1], "emitted before cancel");
        assertArrayEqual(result.generated, [1], "result.generated");
        assertEqual(result.cancelled, true, "cancelled");
        assertEqual(result.stopReason, "cancelled", "stopReason");
        assertArrayEqual(calls, [[10, 0]], "no decode eval after cancel");
    });

    await test("generation cancellation during prompt prefill stops before next token", async () => {
        const fake = createFakeApi();
        const logits = new Float32Array(fake.buffer, 0, 4);
        const calls = [];
        let cancelled = false;
        const api = {
            memory: fake.api.memory,
            pocket_get_logits() {
                return 0;
            },
            pocket_reset_kv() {},
            pocket_eval_token(tokenId, pos) {
                calls.push([tokenId, pos]);
                setLogits(logits, [0, 2, 0, 0]);
                return 0;
            },
        };
        const result = await App.generate({
            api,
            promptIds: [10, 11, 12],
            eosId: 2,
            vocabSize: 4,
            maxNewTokens: 5,
            logits,
            isCancelled() {
                return cancelled;
            },
            yieldControl() {
                return Promise.resolve();
            },
            onPrefill(done) {
                if (done === 1) {
                    cancelled = true;
                }
            },
        });
        assertEqual(result.cancelled, true, "cancelled");
        assertEqual(result.stopReason, "cancelled", "stopReason");
        assertEqual(result.generated.length, 0, "no generated tokens");
        assertArrayEqual(calls, [[10, 0]], "only first prefill token evaluated");
    });

    await test("generation enforces maxNewTokens cap", async () => {
        const fake = createFakeApi();
        const logits = new Float32Array(fake.buffer, 0, 4);
        const calls = [];
        const api = {
            memory: fake.api.memory,
            pocket_get_logits() {
                return 0;
            },
            pocket_reset_kv() {},
            pocket_eval_token(tokenId, pos) {
                calls.push([tokenId, pos]);
                setLogits(logits, [0, 2, 0, 0]);
                return 0;
            },
        };
        const result = await App.generate({
            api,
            promptIds: [10],
            eosId: 2,
            vocabSize: 4,
            maxNewTokens: 3,
            logits,
            yieldControl() {
                return Promise.resolve();
            },
        });
        assertArrayEqual(result.generated, [1, 1, 1], "generated capped");
        assertEqual(result.stopReason, "max_tokens", "stopReason");
        assertArrayEqual(calls, [[10, 0], [1, 1], [1, 2]], "evals stop before last token");
    });

    console.log(`PWA TEST SUMMARY: ${passes} passed, ${failures} failed`);
    if (failures > 0) {
        process.exit(1);
    }
}

main().catch((error) => {
    console.error(error && error.stack ? error.stack : String(error));
    process.exit(1);
});
