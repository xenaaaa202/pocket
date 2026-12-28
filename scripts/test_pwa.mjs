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

function createError(name, message) {
    const error = new Error(message || name);
    error.name = name;
    return error;
}

function cloneIdbEntry(record) {
    const copy = { id: record.id };
    if (record.chunk) {
        copy.chunk = new Uint8Array(record.chunk);
        copy.total_bytes = record.total_bytes;
    }
    if (record.manifest) {
        copy.manifest = JSON.parse(JSON.stringify(record.manifest));
    }
    return copy;
}

function createFakeIndexedDB(options = {}) {
    const databases = new Map();
    const onPut = typeof options.onPut === "function" ? options.onPut : null;

    function createTransaction(db, storeNames, mode) {
        const tx = {
            error: null,
            oncomplete: null,
            onerror: null,
            onabort: null,
            _active: true,
            _pending: 0,
            _scheduled: false,
        };

        tx._maybeComplete = function () {
            if (!tx._active || tx._pending > 0 || tx._scheduled) {
                return;
            }
            tx._scheduled = true;
            queueMicrotask(function () {
                tx._scheduled = false;
                if (!tx._active || tx._pending > 0) {
                    return;
                }
                tx._active = false;
                if (typeof tx.oncomplete === "function") {
                    tx.oncomplete({ target: tx });
                }
            });
        };

        tx._abortWith = function (error) {
            if (!tx._active) {
                return;
            }
            tx._active = false;
            tx.error = error;
            queueMicrotask(function () {
                if (typeof tx.onerror === "function") {
                    tx.onerror({ target: tx });
                }
                if (typeof tx.onabort === "function") {
                    tx.onabort({ target: tx });
                }
            });
        };

        tx._request = function (execute) {
            const req = {
                result: undefined,
                error: null,
                onsuccess: null,
                onerror: null,
            };
            tx._pending += 1;
            queueMicrotask(function () {
                if (!tx._active) {
                    tx._pending -= 1;
                    return;
                }
                let error = null;
                let result;
                try {
                    result = execute();
                } catch (caught) {
                    error = caught;
                }
                tx._pending -= 1;
                if (error) {
                    req.error = error;
                    if (typeof req.onerror === "function") {
                        req.onerror({ target: req });
                    }
                    tx._abortWith(error);
                    return;
                }
                req.result = result;
                if (typeof req.onsuccess === "function") {
                    req.onsuccess({ target: req });
                }
                tx._maybeComplete();
            });
            return req;
        };

        tx.objectStore = function (storeName) {
            if (!db.stores.has(storeName)) {
                throw createError("NotFoundError", "No store " + storeName);
            }
            const map = db.stores.get(storeName);
            return {
                get(key) {
                    return tx._request(function () {
                        const entry = map.get(key);
                        return entry === undefined ? undefined : cloneIdbEntry(entry);
                    });
                },
                count() {
                    return tx._request(function () {
                        return map.size;
                    });
                },
                put(record) {
                    return tx._request(function () {
                        if (onPut) {
                            onPut(storeName, record);
                        }
                        map.set(record.id, cloneIdbEntry(record));
                        return record.id;
                    });
                },
                clear() {
                    return tx._request(function () {
                        map.clear();
                    });
                },
            };
        };

        queueMicrotask(function () {
            tx._maybeComplete();
        });
        return tx;
    }

    function createDbRecord(name) {
        const stores = new Map();
        return {
            name: name,
            version: 0,
            stores: stores,
            objectStoreNames: {
                contains(storeName) {
                    return stores.has(storeName);
                },
            },
            createObjectStore(storeName) {
                if (!stores.has(storeName)) {
                    stores.set(storeName, new Map());
                }
                return {};
            },
            transaction(storeNames, mode) {
                for (const storeName of storeNames) {
                    if (!stores.has(storeName)) {
                        throw createError("NotFoundError", "No store " + storeName);
                    }
                }
                return createTransaction(this, storeNames, mode);
            },
            close() {},
            onversionchange: null,
        };
    }

    const indexedDB = {
        open(name, version) {
            const req = {
                result: null,
                error: null,
                oldVersion: 0,
                transaction: null,
                onsuccess: null,
                onerror: null,
                onupgradeneeded: null,
                onblocked: null,
            };
            queueMicrotask(function () {
                let db = databases.get(name);
                const oldVersion = db ? db.version : 0;
                if (!db) {
                    db = createDbRecord(name);
                    databases.set(name, db);
                }
                if (db._seeded) {
                    delete db._seeded;
                    db.transaction = function (storeNames, mode) {
                        for (const storeName of storeNames) {
                            if (!db.stores.has(storeName)) {
                                throw createError("NotFoundError", "No store " + storeName);
                            }
                        }
                        return createTransaction(db, storeNames, mode);
                    };
                }
                req.result = db;
                req.oldVersion = oldVersion;
                if (version > db.version) {
                    db.version = version;
                    const upgradeDb = db;
                    req.transaction = {
                        objectStore(storeName) {
                            const map = upgradeDb.stores.get(storeName);
                            if (!map) {
                                throw createError("NotFoundError", "No store " + storeName);
                            }
                            return {
                                clear() {
                                    map.clear();
                                },
                            };
                        },
                    };
                    if (typeof req.onupgradeneeded === "function") {
                        req.onupgradeneeded({ target: req });
                    }
                    req.transaction = null;
                }
                if (typeof req.onsuccess === "function") {
                    req.onsuccess({ target: req });
                }
            });
            return req;
        },
    };

    return { indexedDB, databases };
}

function seedFakeDatabase(fake, name, version, seedStores) {
    const stores = new Map();
    for (const [storeName, entries] of Object.entries(seedStores)) {
        const map = new Map();
        for (const [key, value] of entries) {
            map.set(key, value);
        }
        stores.set(storeName, map);
    }
    fake.databases.set(name, {
        name: name,
        version: version,
        stores: stores,
        _seeded: true,
        objectStoreNames: {
            contains(storeName) {
                return stores.has(storeName);
            },
        },
        createObjectStore(storeName) {
            if (!stores.has(storeName)) {
                stores.set(storeName, new Map());
            }
            return {};
        },
        transaction() {
            throw new Error("seeded transaction not used");
        },
        close() {},
        onversionchange: null,
    });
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

function checksumsForChunks(chunks) {
    const checksums = chunks.map((chunk) => App.weightChecksum(chunk));
    let total = App.FNV_OFFSET;
    for (const checksum of checksums) {
        total = App.combineChunkChecksum(total, checksum);
    }
    return { checksums, total };
}

function manifestForChunks(totalBytes, chunkSize, chunks) {
    const computed = checksumsForChunks(chunks);
    return App.buildWeightManifest(totalBytes, chunkSize, computed.checksums, computed.total);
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
        assertEqual(App.APP_VERSION, "v8", "APP_VERSION");
        assertEqual(App.SHELL_CACHE_NAME, "pocket-shell-v8", "SHELL_CACHE_NAME");
        assertEqual(typeof App.weightChecksum, "function", "weightChecksum");
        assertEqual(typeof App.formatLoadDiagnostic, "function", "formatLoadDiagnostic");
    });

    await test("token budget defaults to 128 and clamps to 256-token context", async () => {
        assertEqual(typeof App.maxNewTokensForPrompt, "function", "maxNewTokensForPrompt");
        assertEqual(App.maxNewTokensForPrompt(1), 128, "short prompt");
        assertEqual(App.maxNewTokensForPrompt(129), 128, "129-token prompt");
        assertEqual(App.maxNewTokensForPrompt(200), 57, "200-token prompt");
        assertEqual(App.maxNewTokensForPrompt(256), 1, "256-token prompt");
    });

    await test("minimal POCKET markup has prompt, status, stop, storage controls and output", async () => {
        const html = readFileSync("web/index.html", "utf8");
        for (const id of [
            "status",
            "status-text",
            "thinking-dots",
            "status-progress",
            "prompt-form",
            "prompt-input",
            "stop-button",
            "storage-status",
            "download-model-button",
            "clear-button",
            "file-input",
            "reload-app-button",
            "app-version",
            "load-diagnostic",
            "output",
        ]) {
            assert(html.indexOf(`id="${id}"`) !== -1, `missing id ${id}`);
        }
        assert(html.indexOf("load-button") === -1, "load-button must be removed");
        assert(html.indexOf("generate-button") === -1, "generate-button must be removed");
        const fileTag = html.match(/<input[^>]*id="file-input"[^>]*>/);
        assert(fileTag && /type="file"/.test(fileTag[0]), "file-input must be type=file");
        assert(fileTag && /accept="[^"]*\.bin/.test(fileTag[0]), "file-input must accept .bin");
        const statusTag = html.match(/<[^>]*id="status"[^>]*>/);
        const stopTag = html.match(/<[^>]*id="stop-button"[^>]*>/);
        assert(statusTag && /\bhidden\b/.test(statusTag[0]), "status must start hidden");
        assert(stopTag && /\bhidden\b/.test(stopTag[0]), "stop must start hidden");
    });

    const tokenizerDoc = JSON.parse(readFileSync("tests/fixtures/tokenizer.json", "utf8"));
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

    await test("weight chunk plan splits 103,668,480 bytes into 25 chunks (24 x 4 MiB + final 3,005,184 bytes)", async () => {
        const manifest = App.buildWeightManifest(103668480, App.IDB_CHUNK_SIZE);
        assertEqual(App.IDB_CHUNK_SIZE, 4194304, "4 MiB chunk size");
        assertEqual(manifest.totalBytes, 103668480, "manifest totalBytes");
        assertEqual(manifest.chunkSize, 4194304, "manifest chunkSize");
        assertEqual(manifest.chunkCount, 25, "manifest chunkCount");
        assertEqual(manifest.version, 2, "manifest version");
        assertEqual(manifest.chunkChecksums.length, 25, "manifest chunk checksum count");
        assertEqual(manifest.totalChecksum, 0, "default placeholder total checksum");
        assertEqual(App.validateStoredManifest(manifest, 103668480), null, "manifest valid");
        const plan = App.planWeightChunks(103668480, 4194304);
        assertEqual(plan.length, 25, "plan length");
        for (let i = 0; i < 24; i += 1) {
            assertEqual(plan[i].index, i, `plan[${i}].index`);
            assertEqual(plan[i].offset, i * 4194304, `plan[${i}].offset`);
            assertEqual(plan[i].length, 4194304, `plan[${i}].length`);
        }
        assertEqual(plan[24].offset, 24 * 4194304, "final chunk offset");
        assertEqual(plan[24].length, 103668480 - 24 * 4194304, "final chunk length");
        assertEqual(plan[24].length, 3005184, "final chunk exact bytes");
        let sum = 0;
        for (const chunk of plan) {
            sum += chunk.length;
        }
        assertEqual(sum, 103668480, "chunk length sum");
        assertEqual(
            App.formatStorageStatus({ status: "local", manifest }),
            "Storage: Local (103.7 MB, 25 chunks)",
            "local storage label",
        );
        assert(
            App.validateStoredManifest(
                { totalBytes: 103668480, chunkSize: 4194304, chunkCount: 26, version: 2 },
                103668480,
            ) !== null,
            "wrong chunkCount must be invalid",
        );
        assert(
            App.validateStoredManifest(
                { totalBytes: 103668480, chunkSize: 4194304, chunkCount: 25, version: 2 },
                103668480,
            ) === "manifest chunkChecksums missing",
            "missing checksums must be invalid",
        );
        assert(
            App.validateStoredManifest(
                { totalBytes: 103668480, chunkSize: 4194304, chunkCount: 25, version: 1 },
                103668480,
            ) !== null,
            "old manifest version must be invalid",
        );
    });

    await test("IndexedDB writer streams 4 MB buckets, stores manifest, and reloads byte-exact", async () => {
        const fake = createFakeIndexedDB();
        globalThis.indexedDB = fake.indexedDB;
        try {
            const writer = App.createWeightWriter(10, 4, {});
            const startState = await writer.start();
            assertEqual(startState.status, "partial", "start not yet complete");
            const incoming = [
                new Uint8Array([1, 2, 3]),
                new Uint8Array([4, 5, 6]),
                new Uint8Array([7, 8]),
                new Uint8Array([9, 10]),
            ];
            for (const chunk of incoming) {
                await writer.push(new Uint8Array(chunk));
            }
            const state = await writer.finish();
            assertEqual(state.status, "local", "finish state");
            assertEqual(state.storedChunkCount, 3, "stored chunk count");
            assertEqual(state.storedBytes, 10, "stored byte sum");

            const checked = await App.idbCheckWeights(10);
            assertEqual(checked.status, "local", "check state");
            assertEqual(checked.storedChunkCount, 3, "checked chunk count");
            assertEqual(checked.storedBytes, 10, "checked byte sum");
            assertEqual(checked.manifest.chunkCount, 3, "checked manifest");

            const memory = new ArrayBuffer(64);
            const loaded = await App.idbLoadWeightsInto(memory, 8, 10, {});
            assertEqual(loaded.status, "local", "load state");
            assertEqual(loaded.storedBytes, 10, "loaded byte sum");
            assertArrayEqual(
                new Uint8Array(memory, 8, 10),
                [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
                "reloaded weight bytes",
            );

            const db = fake.databases.get("POCKET");
            const weights = db.stores.get("weights");
            assertEqual(weights.get(0).chunk.byteLength, 4, "bucket 0 length");
            assertEqual(weights.get(1).chunk.byteLength, 4, "bucket 1 length");
            assertEqual(weights.get(2).chunk.byteLength, 2, "bucket 2 length");
            const meta = db.stores.get("meta");
            assertEqual(meta.get("manifest").manifest.chunkCount, 3, "stored manifest chunkCount");
        } finally {
            delete globalThis.indexedDB;
        }
    });

    await test("partial and corrupt IndexedDB stores are detected, wiped, and reported", async () => {
        const fake = createFakeIndexedDB();
        globalThis.indexedDB = fake.indexedDB;
        try {
            const manifest = App.buildWeightManifest(10, 4);
            const validManifest = manifestForChunks(10, 4, [
                new Uint8Array([1, 2, 3, 4]),
                new Uint8Array([5, 6, 7, 8]),
                new Uint8Array([8, 9]),
            ]);
            await App.idbWipeWeights();
            const db = fake.databases.get("POCKET");
            const weights = db.stores.get("weights");
            const meta = db.stores.get("meta");

            weights.set(0, { id: 0, chunk: new Uint8Array([1, 2, 3, 4]), total_bytes: 10 });
            const missingManifest = await App.idbCheckWeights(10);
            assertEqual(missingManifest.status, "partial", "missing manifest state");
            assert(/missing manifest/.test(missingManifest.reason), "missing manifest reason");
            assertEqual(missingManifest.wiped, true, "missing manifest wiped");
            assertEqual(weights.size, 0, "orphan chunks cleared");
            assertEqual(meta.size, 0, "meta cleared");

            meta.set("manifest", { id: "manifest", manifest });
            weights.set(0, { id: 0, chunk: new Uint8Array([1, 2, 3, 4]), total_bytes: 10 });
            const partial = await App.idbCheckWeights(10);
            assertEqual(partial.status, "partial", "partial state");
            assert(/chunk count 1 != 3/.test(partial.reason), "partial reason");
            assertEqual(partial.wiped, true, "partial wiped");
            assertEqual(weights.size, 0, "partial chunks cleared");
            assertEqual(meta.size, 0, "partial meta cleared");

            meta.set("manifest", { id: "manifest", manifest: validManifest });
            weights.set(0, { id: 0, chunk: new Uint8Array([1, 2, 3, 4]), total_bytes: 10 });
            weights.set(1, { id: 1, chunk: new Uint8Array([5, 6, 7]), total_bytes: 10 });
            weights.set(2, { id: 2, chunk: new Uint8Array([8, 9]), total_bytes: 10 });
            const corrupt = await App.idbCheckWeights(10);
            assertEqual(corrupt.status, "partial", "corrupt length state");
            assert(/chunk 1 length 3 != 4/.test(corrupt.reason), "corrupt length reason");
            assertEqual(corrupt.wiped, true, "corrupt wiped");
            assertEqual(weights.size, 0, "corrupt chunks cleared");

            meta.set("manifest", { id: "manifest", manifest: validManifest });
            weights.set(0, { id: 0, chunk: new Uint8Array([1, 2, 3, 4]), total_bytes: 10 });
            weights.set(1, { id: 1, chunk: new Uint8Array([5, 6, 7]), total_bytes: 10 });
            weights.set(2, { id: 2, chunk: new Uint8Array([8, 9]), total_bytes: 10 });
            const memory = new ArrayBuffer(64);
            const load = await App.idbLoadWeightsInto(memory, 8, 10, {});
            assertEqual(load.status, "partial", "load corrupt state");
            assert(/corrupt chunk 1/.test(load.reason), "load corrupt reason");
            assertEqual(load.wiped, true, "load corrupt wiped");
            assertEqual(weights.size, 0, "load corrupt chunks cleared");
            assertEqual(meta.size, 0, "load corrupt meta cleared");
        } finally {
            delete globalThis.indexedDB;
        }
    });

    await test("same-length corrupt IndexedDB chunk fails checksum, is wiped, and reported", async () => {
        const fake = createFakeIndexedDB();
        globalThis.indexedDB = fake.indexedDB;
        try {
            const data = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
            async function writeValid() {
                const writer = App.createWeightWriter(10, 4, {});
                await writer.start();
                for (const chunk of [data.subarray(0, 4), data.subarray(4, 8), data.subarray(8, 10)]) {
                    await writer.push(chunk);
                }
                const state = await writer.finish();
                assertEqual(state.status, "local", "writer state");
                const computed = checksumsForChunks([
                    data.subarray(0, 4),
                    data.subarray(4, 8),
                    data.subarray(8, 10),
                ]);
                assertArrayEqual(state.manifest.chunkChecksums, computed.checksums, "chunk checksums");
                assertEqual(state.manifest.totalChecksum, computed.total, "total checksum");
            }
            await writeValid();
            let checked = await App.idbCheckWeights(10);
            assertEqual(checked.status, "local", "valid checksum store is local");

            let db = fake.databases.get("POCKET");
            let weights = db.stores.get("weights");
            weights.get(1).chunk[0] = 99;
            const corruptCheck = await App.idbCheckWeights(10);
            assertEqual(corruptCheck.status, "partial", "checksum corrupt check state");
            assert(/chunk 1 checksum mismatch/.test(corruptCheck.reason), "checksum mismatch reason");
            assertEqual(corruptCheck.wiped, true, "checksum corrupt wiped");
            assertEqual(weights.size, 0, "checksum corrupt chunks cleared");
            assertEqual(db.stores.get("meta").size, 0, "checksum corrupt meta cleared");

            await writeValid();
            db = fake.databases.get("POCKET");
            weights = db.stores.get("weights");
            weights.get(1).chunk[0] = 99;
            const memory = new ArrayBuffer(64);
            const load = await App.idbLoadWeightsInto(memory, 8, 10, {});
            assertEqual(load.status, "partial", "checksum corrupt load state");
            assert(/chunk 1 checksum mismatch/.test(load.reason), "checksum corrupt load reason");
            assertEqual(load.wiped, true, "checksum corrupt load wiped");
            assertEqual(weights.size, 0, "checksum corrupt load chunks cleared");
            assertEqual(db.stores.get("meta").size, 0, "checksum corrupt load meta cleared");

            await writeValid();
            db = fake.databases.get("POCKET");
            const meta = db.stores.get("meta");
            const manifest = meta.get("manifest").manifest;
            meta.get("manifest").manifest = {
                totalBytes: manifest.totalBytes,
                chunkSize: manifest.chunkSize,
                chunkCount: manifest.chunkCount,
                version: manifest.version,
                chunkChecksums: manifest.chunkChecksums.slice(),
                totalChecksum: (manifest.totalChecksum + 1) >>> 0,
            };
            const totalBad = await App.idbCheckWeights(10);
            assertEqual(totalBad.status, "partial", "total checksum state");
            assert(/total checksum mismatch/.test(totalBad.reason), "total checksum reason");
            assertEqual(totalBad.wiped, true, "total checksum wiped");
        } finally {
            delete globalThis.indexedDB;
        }
    });

    await test("load diagnostic reports path, pointer, first4 hex and nonzero bytes", async () => {
        const buffer = new ArrayBuffer(32);
        const view = new Uint8Array(buffer, 8, 12);
        view.set([0x32, 0x19, 0xd6, 0x0d, 0, 0, 1, 2, 3, 4, 5, 6]);
        assertEqual(
            App.formatLoadDiagnostic("idb", 8, buffer, 12),
            "Load: path=idb ptr=8 first4=3219d60d nz=10/12",
            "diagnostic line",
        );
        const zeroBuffer = new ArrayBuffer(16);
        assertEqual(
            App.formatLoadDiagnostic("net", 4, zeroBuffer, 8),
            "Load: path=net ptr=4 first4=00000000 nz=0/8",
            "zero diagnostic line",
        );
    });

    await test("UI exposes build tag, reload action and diagnostic; clear/resync reset state and write memory", async () => {
        const html = readFileSync("web/index.html", "utf8");
        assert(html.indexOf('id="app-version"') !== -1, "app-version element");
        assert(html.indexOf('id="load-diagnostic"') !== -1, "load-diagnostic element");
        assert(html.indexOf('id="reload-app-button"') !== -1, "reload-app-button element");
        const source = readFileSync("web/app.js", "utf8");
        assert(source.indexOf("pumpWeightsResponse") === -1, "old IDB-only pump must be removed");
        assert(source.indexOf('APP_VERSION = "v8"') !== -1, "APP_VERSION v8");
        assert(source.indexOf('SHELL_CACHE_NAME = "pocket-shell-v8"') !== -1, "shell cache name");
        assert(source.indexOf("SW disabled (need HTTPS)") !== -1, "runtime shows HTTP SW disabled warning");
        assert(source.indexOf("navigator.serviceWorker.controller") !== -1, "runtime shows SW controller state");
        const clearBlock = source.slice(
            source.indexOf('clearButton.addEventListener("click"'),
            source.indexOf('if (reloadAppButton)', source.indexOf('clearButton.addEventListener("click"')),
        );
        assert(clearBlock.indexOf("clearLoadedState") !== -1, "clear resets loaded state");
        const resyncBlock = source.slice(
            source.indexOf("async function resyncWeightsOnly()"),
            source.indexOf("async function runGeneration("),
        );
        assert(resyncBlock.indexOf("loadWeightsFromResponse") !== -1, "resync writes Wasm memory");
        assert(resyncBlock.indexOf("pocket_init") !== -1, "resync re-runs pocket_init");
        assert(resyncBlock.indexOf("clearLoadedState") !== -1, "failed resync invalidates memory");
        assert(resyncBlock.indexOf("showLoadDiagnostic") !== -1, "resync reports diagnostic");
        const downloadTag = html.match(/<a[^>]*id="download-model-button"[^>]*>/);
        assert(downloadTag, "download-model-button must be a downloadable anchor");
        assert(/href="\.\/model\/pocket\.bin"/.test(downloadTag[0]), "download link targets pocket.bin");
        assert(/download="pocket\.bin"/.test(downloadTag[0]), "download link carries download attribute");
        const downloadBlock = source.slice(
            source.indexOf('downloadButton.addEventListener("click"'),
            source.indexOf('clearButton.addEventListener("click"'),
        );
        assert(downloadBlock.indexOf("loading || generating") !== -1, "download blocked while busy");
        assert(downloadBlock.indexOf("showMessage") !== -1, "download click shows save-to-Files hint");
        const fileBranch = source.slice(
            source.indexOf("if (options.file) {"),
            source.indexOf("} else {", source.indexOf("if (options.file) {")),
        );
        assert(fileBranch.indexOf("loadWeightsFromFile") !== -1, "file load reads Files");
        assert(fileBranch.indexOf("createWeightWriter") === -1, "file load must not copy model into IDB");
        assert(source.indexOf('status: "file"') !== -1, "file storage state shown");
        const httpsServer = readFileSync("scripts/serve_lan_https.py", "utf8");
        assert(httpsServer.indexOf("Content-Disposition") !== -1, "HTTPS server attachment header");
        assert(httpsServer.indexOf("attachment; filename=") !== -1, "HTTPS server attachment filename");
        assert(httpsServer.indexOf("application/octet-stream") !== -1, "HTTPS server octet-stream type");
        const httpServer = readFileSync("scripts/serve_lan_http.py", "utf8");
        assert(httpServer.indexOf("Content-Disposition") !== -1, "HTTP server attachment header");
        assert(httpServer.indexOf("attachment; filename=") !== -1, "HTTP server attachment filename");
    });

    await test("QuotaExceededError surfaces RAM-only status and wipes partial writes", async () => {
        const fake = createFakeIndexedDB({
            onPut(storeName, record) {
                if (storeName === "weights" && record.id === 1) {
                    throw createError("QuotaExceededError", "quota exceeded");
                }
            },
        });
        globalThis.indexedDB = fake.indexedDB;
        try {
            const writer = App.createWeightWriter(10000000, App.IDB_CHUNK_SIZE, {});
            await writer.start();
            await writer.push(new Uint8Array(4194304));
            await writer.push(new Uint8Array(4194304));
            const state = await writer.getState();
            assertEqual(state.status, "ram-only", "quota state");
            assertEqual(state.errorName, "QuotaExceededError", "quota error name");
            assertEqual(state.storedBytes, 4194304, "bytes stored before quota failure");
            assertEqual(
                App.formatStorageStatus(state),
                "Storage: RAM-only (IDB failed: QuotaExceededError at 4.2/10.0 MB)",
                "quota UI status text",
            );
            const db = fake.databases.get("POCKET");
            assertEqual(db.stores.get("weights").size, 0, "partial chunks wiped on quota error");
            assertEqual(db.stores.get("meta").size, 0, "meta wiped on quota error");
            const after = await App.idbCheckWeights(10000000);
            assertEqual(after.status, "missing", "store clean after quota error");
        } finally {
            delete globalThis.indexedDB;
        }
    });

    await test("old v1 IndexedDB schema without manifest is upgraded and stale chunks wiped", async () => {
        const fake = createFakeIndexedDB();
        seedFakeDatabase(fake, "POCKET", 1, {
            weights: [[0, { id: 0, chunk: new Uint8Array([1, 2, 3, 4]), total_bytes: 10 }]],
        });
        globalThis.indexedDB = fake.indexedDB;
        try {
            const state = await App.idbCheckWeights(10);
            assertEqual(state.status, "missing", "upgraded store is empty");
            const db = fake.databases.get("POCKET");
            assertEqual(db.version, 2, "database version upgraded");
            assert(db.stores.has("meta"), "meta store created");
            assertEqual(db.stores.get("weights").size, 0, "old chunks cleared on upgrade");
        } finally {
            delete globalThis.indexedDB;
        }
    });

    await test("missing IndexedDB surfaces RAM-only NotSupportedError", async () => {
        delete globalThis.indexedDB;
        const writer = App.createWeightWriter(10, 4, {});
        const state = await writer.start();
        assertEqual(state.status, "ram-only", "no-IDB state");
        assertEqual(state.errorName, "NotSupportedError", "no-IDB error name");
        assert(
            App.formatStorageStatus(state).indexOf("Storage: RAM-only (IDB failed: NotSupportedError") === 0,
            "no-IDB status label",
        );
    });

    await test("weights loader forwards each chunk to async onChunk", async () => {
        const fake = createFakeApi();
        const seen = [];
        const chunks = [new Uint8Array([1, 2, 3]), new Uint8Array([4, 5, 6, 7, 8])];
        await App.loadWeightsFromResponse(createFakeResponse(chunks, 8), fake.api, 8, {
            onChunk(chunk) {
                return Promise.resolve().then(function () {
                    seen.push(Array.from(chunk));
                });
            },
        });
        assertArrayEqual(seen, [[1, 2, 3], [4, 5, 6, 7, 8]], "forwarded chunks");
    });

    await test("network load path fills Wasm memory and persists the same bytes to IDB", async () => {
        const fakeIdb = createFakeIndexedDB();
        globalThis.indexedDB = fakeIdb.indexedDB;
        try {
            const memory = new ArrayBuffer(64);
            const api = {
                memory: { buffer: memory },
                pocket_get_weights_buf(size) {
                    assertEqual(size, 12, "requested weights size");
                    return 16;
                },
            };
            const data = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
            const response = createFakeResponse(
                [data.subarray(0, 5), data.subarray(5, 12)],
                12,
            );
            const writer = App.createWeightWriter(12, 4, {});
            await writer.start();
            await App.loadWeightsFromResponse(response, api, 12, {
                onChunk(chunk) {
                    return writer.push(chunk);
                },
            });
            const state = await writer.finish();
            assertEqual(state.status, "local", "writer state");
            assertArrayEqual(
                new Uint8Array(memory, 16, 12),
                Array.from(data),
                "weights copied into Wasm memory",
            );
            const checked = await App.idbCheckWeights(12);
            assertEqual(checked.status, "local", "persisted store valid");
            const reloadMemory = new ArrayBuffer(64);
            const loaded = await App.idbLoadWeightsInto(reloadMemory, 8, 12, {});
            assertEqual(loaded.status, "local", "reload state");
            assertArrayEqual(
                new Uint8Array(reloadMemory, 8, 12),
                Array.from(data),
                "reloaded bytes match network stream",
            );
        } finally {
            delete globalThis.indexedDB;
        }
    });

    await test("service worker caches shell only and never pocket.bin", async () => {
        const sw = readFileSync("web/sw.js", "utf8");
        const shellList = sw.match(/var SHELL_FILES = \[([\s\S]*?)\];/);
        assert(shellList, "SHELL_FILES missing");
        assert(shellList[1].indexOf("pocket.wasm") !== -1, "pocket.wasm must be cached");
        assert(shellList[1].indexOf("app.js") !== -1, "app.js must be cached");
        assert(shellList[1].indexOf("pocket.bin") === -1, "pocket.bin must NOT be in SHELL_FILES");
        assert(/CACHE_NAME = "pocket-shell-v8"/.test(sw), "cache version bumped to v8");
        assert(sw.indexOf('"' + App.SHELL_CACHE_NAME + '"') !== -1, "sw matches app shell cache name");
        assert(/index\.html/.test(sw), "index.html cached");
        assert(/\/pocket\.bin|slice\(-10\) === "pocket\.bin"/.test(sw), "pocket.bin bypass present");
        assert(/caches\.match\(event\.request\)[\s\S]*fetch\(event\.request\)/.test(sw), "cache-first shell with background refresh");
        assert(/\.catch\(function \(\) \{\s*return cachedFallback\(\);/.test(sw), "offline cached fallback present");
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
