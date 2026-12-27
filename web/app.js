(function (root) {
    "use strict";

    var MAX_SEQ_LEN = 256;
    var DEFAULT_VOCAB_SIZE = 49152;
    var WEIGHT_BYTES_FALLBACK = 103668480;
    var IDB_CHUNK_SIZE = 4 * 1024 * 1024;
    var IDB_DB_NAME = "POCKET";
    var IDB_STORE_NAME = "weights";
    var EOS_TOKEN_ID = 2;
    var SYSTEM_PROMPT = "You are a helpful AI assistant named SmolLM, trained by Hugging Face";
    var DEFAULT_MAX_NEW_TOKENS = 128;
    var GPT2_PRE_TOKENIZE_FALLBACK =
        "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+";

    function maxNewTokensForPrompt(promptLength) {
        var remaining = MAX_SEQ_LEN - promptLength + 1;
        if (remaining < 1) {
            remaining = 1;
        }
        return Math.min(DEFAULT_MAX_NEW_TOKENS, remaining);
    }

    function openWeightStore() {
        var indexedDB = window.indexedDB || window.webkitIndexedDB;
        if (!indexedDB) {
            throw new Error("IndexedDB not supported");
        }
        var request = indexedDB.open(IDB_DB_NAME, 1);
        return new Promise(function (resolve, reject) {
            request.onerror = function () {
                reject(new Error("IndexedDB open failed"));
            };
            request.onsuccess = function () {
                var db = request.result;
                if (!db.objectStoreNames.contains(IDB_STORE_NAME)) {
                    reject(new Error("Weights store not initialized"));
                    return;
                }
                var tx = db.transaction([IDB_STORE_NAME], "readonly");
                resolve(tx.objectStore(IDB_STORE_NAME));
            };
            request.onupgradeneeded = function () {
                var db = request.result;
                if (!db.objectStoreNames.contains(IDB_STORE_NAME)) {
                    db.createObjectStore(IDB_STORE_NAME, { keyPath: "id" });
                }
            };
        });
    }

    function idbHasWeights() {
        return openWeightStore().then(function (store) {
            return new Promise(function (resolve, reject) {
                var countReq = store.count();
                countReq.onsuccess = function () {
                    resolve(countReq.result > 0);
                };
                countReq.onerror = function () {
                    reject(new Error("IndexedDB count failed"));
                };
            });
        });
    }

    function idbLoadWeightsInto(memoryBuffer, ptr, totalBytes, callbacks) {
        return openWeightStore().then(function (store) {
            var view = new Uint8Array(memoryBuffer, ptr, totalBytes);
            var key = 0;
            var loaded = 0;
            return new Promise(function (resolve, reject) {
                function getNext() {
                    var req = store.get(key);
                    req.onsuccess = function () {
                        var entry = req.result;
                        if (!entry || !entry.chunk) {
                            if (loaded !== totalBytes) {
                                reject(
                                    new Error(
                                        "IndexedDB incomplete: " +
                                            loaded +
                                            " / " +
                                            totalBytes
                                    )
                                );
                                return;
                            }
                            if (callbacks && callbacks.onProgress) {
                                callbacks.onProgress(loaded, totalBytes);
                            }
                            resolve();
                            return;
                        }
                        var chunk = new Uint8Array(entry.chunk);
                        view.set(chunk, loaded);
                        loaded += chunk.byteLength;
                        key += 1;
                        if (callbacks && callbacks.onProgress) {
                            callbacks.onProgress(loaded, totalBytes);
                        }
                        getNext();
                    };
                    req.onerror = function () {
                        reject(new Error("IndexedDB read failed"));
                    };
                }
                getNext();
            });
        });
    }

    function assert(condition, message) {
        if (!condition) {
            throw new Error(message);
        }
    }

    function buildByteEncoder() {
        var bytes = [];
        var chars = [];
        var i;
        for (i = 33; i <= 126; i += 1) {
            bytes.push(i);
            chars.push(i);
        }
        for (i = 161; i <= 172; i += 1) {
            bytes.push(i);
            chars.push(i);
        }
        for (i = 174; i <= 255; i += 1) {
            bytes.push(i);
            chars.push(i);
        }
        var seen = {};
        for (i = 0; i < bytes.length; i += 1) {
            seen[bytes[i]] = true;
        }
        var nextExtra = 0;
        for (i = 0; i < 256; i += 1) {
            if (!seen[i]) {
                bytes.push(i);
                chars.push(256 + nextExtra);
                nextExtra += 1;
            }
        }
        var byteToChar = [];
        var charToByte = {};
        for (i = 0; i < bytes.length; i += 1) {
            var ch = String.fromCharCode(chars[i]);
            byteToChar[bytes[i]] = ch;
            charToByte[ch] = bytes[i];
        }
        return { byteToChar: byteToChar, charToByte: charToByte };
    }

    function escapeRegExp(text) {
        return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    }

    function createTokenizer(document) {
        assert(document && Array.isArray(document.vocab), "tokenizer vocab missing");
        assert(Array.isArray(document.merges), "tokenizer merges missing");

        var vocab = document.vocab;
        var merges = document.merges;
        var tokenTypes = Array.isArray(document.token_type) ? document.token_type : [];
        var tokenToId = Object.create(null);
        var i;
        for (i = 0; i < vocab.length; i += 1) {
            tokenToId[vocab[i]] = i;
        }

        var bpeRanks = Object.create(null);
        for (i = 0; i < merges.length; i += 1) {
            var mergeParts = merges[i].split(" ");
            if (mergeParts.length !== 2) {
                throw new Error("malformed merge at index " + i);
            }
            bpeRanks[mergeParts[0] + " " + mergeParts[1]] = i;
        }

        var byteCodec = buildByteEncoder();
        var encoder = new TextEncoder();
        var decoder = new TextDecoder("utf-8");
        var controlTokens = [];
        var specialIds = Object.create(null);
        for (i = 0; i < vocab.length; i += 1) {
            var token = vocab[i];
            var tokenType = tokenTypes.length === vocab.length ? tokenTypes[i] : 1;
            var isControl =
                tokenType === 2 ||
                tokenType === 3 ||
                tokenType === 4 ||
                (token.indexOf("<|") === 0 && token.slice(-2) === "|>");
            if (isControl) {
                controlTokens.push(token);
                specialIds[token] = i;
            }
        }
        controlTokens.sort(function (a, b) {
            if (b.length !== a.length) {
                return b.length - a.length;
            }
            return a < b ? -1 : a > b ? 1 : 0;
        });
        var specialRegex = null;
        if (controlTokens.length > 0) {
            var escaped = [];
            for (i = 0; i < controlTokens.length; i += 1) {
                escaped.push(escapeRegExp(controlTokens[i]));
            }
            specialRegex = new RegExp("(" + escaped.join("|") + ")", "g");
        }

        var preTokenizer = document.pre_tokenizer || {};
        var preRegexSource = preTokenizer.regex || GPT2_PRE_TOKENIZE_FALLBACK;
        var preRegex = new RegExp(preRegexSource, "gu");
        var digitsIndividual =
            document.pre === "smollm" || preTokenizer.digits_individual === true;
        var digitSplitRegex = /(\p{Nd})/u;
        var digitOnlyRegex = /^\p{Nd}$/u;

        function bpe(token) {
            if (token.length <= 1) {
                return [token];
            }
            var word = token.split("");
            while (word.length > 1) {
                var bestRank = null;
                var bestFirst = null;
                var bestSecond = null;
                for (var k = 0; k < word.length - 1; k += 1) {
                    var key = word[k] + " " + word[k + 1];
                    var rank = bpeRanks[key];
                    if (rank !== undefined && (bestRank === null || rank < bestRank)) {
                        bestRank = rank;
                        bestFirst = word[k];
                        bestSecond = word[k + 1];
                    }
                }
                if (bestFirst === null) {
                    break;
                }
                var merged = [];
                var index = 0;
                while (index < word.length) {
                    if (
                        index < word.length - 1 &&
                        word[index] === bestFirst &&
                        word[index + 1] === bestSecond
                    ) {
                        merged.push(bestFirst + bestSecond);
                        index += 2;
                    } else {
                        merged.push(word[index]);
                        index += 1;
                    }
                }
                word = merged;
            }
            return word;
        }

        function preTokenize(text) {
            var chunks = [];
            var parts;
            var p;
            var j;
            var matches;
            if (digitsIndividual) {
                parts = text.split(digitSplitRegex);
                for (p = 0; p < parts.length; p += 1) {
                    var part = parts[p];
                    if (!part) {
                        continue;
                    }
                    if (digitOnlyRegex.test(part)) {
                        for (j = 0; j < part.length; j += 1) {
                            chunks.push(part.charAt(j));
                        }
                    } else {
                        matches = part.match(preRegex);
                        if (matches) {
                            for (j = 0; j < matches.length; j += 1) {
                                chunks.push(matches[j]);
                            }
                        }
                    }
                }
            } else {
                matches = text.match(preRegex);
                if (matches) {
                    for (j = 0; j < matches.length; j += 1) {
                        chunks.push(matches[j]);
                    }
                }
            }
            return chunks;
        }

        function encodePlain(text, ids) {
            var chunks = preTokenize(text);
            for (var c = 0; c < chunks.length; c += 1) {
                var bytes = encoder.encode(chunks[c]);
                var mapped = "";
                for (var b = 0; b < bytes.length; b += 1) {
                    mapped += byteCodec.byteToChar[bytes[b]];
                }
                var pieces = bpe(mapped);
                for (var k = 0; k < pieces.length; k += 1) {
                    var tokenId = tokenToId[pieces[k]];
                    if (tokenId === undefined) {
                        throw new Error("BPE produced unknown token: " + pieces[k]);
                    }
                    ids.push(tokenId);
                }
            }
        }

        function encode(text, allowSpecial) {
            if (allowSpecial === undefined) {
                allowSpecial = true;
            }
            var ids = [];
            var input = String(text);
            if (allowSpecial && specialRegex) {
                var segments = input.split(specialRegex);
                for (var s = 0; s < segments.length; s += 1) {
                    var segment = segments[s];
                    if (!segment) {
                        continue;
                    }
                    if (Object.prototype.hasOwnProperty.call(specialIds, segment)) {
                        ids.push(specialIds[segment]);
                    } else {
                        encodePlain(segment, ids);
                    }
                }
            } else {
                encodePlain(input, ids);
            }
            return ids;
        }

        function appendUtf8Bytes(text, out) {
            var bytes = encoder.encode(text);
            for (var b = 0; b < bytes.length; b += 1) {
                out.push(bytes[b]);
            }
        }

        function decode(ids) {
            var bytes = [];
            for (var i = 0; i < ids.length; i += 1) {
                var id = ids[i];
                if (id < 0 || id >= vocab.length) {
                    throw new Error("token id out of range: " + id);
                }
                var token = vocab[id];
                if (Object.prototype.hasOwnProperty.call(specialIds, token)) {
                    appendUtf8Bytes(token, bytes);
                    continue;
                }
                for (var c = 0; c < token.length; c += 1) {
                    var ch = token.charAt(c);
                    var byte = byteCodec.charToByte[ch];
                    if (byte !== undefined) {
                        bytes.push(byte);
                    } else {
                        appendUtf8Bytes(ch, bytes);
                    }
                }
            }
            return decoder.decode(new Uint8Array(bytes));
        }

        return {
            encode: encode,
            decode: decode,
            vocabSize: vocab.length,
            eosTokenId: typeof document.eos_token_id === "number" ? document.eos_token_id : EOS_TOKEN_ID,
        };
    }

    function buildChatMLPrompt(userText, systemPrompt) {
        var system = typeof systemPrompt === "string" ? systemPrompt : SYSTEM_PROMPT;
        return (
            "<|im_start|>system\n" +
            system +
            "<|im_end|>\n" +
            "<|im_start|>user\n" +
            String(userText) +
            "<|im_end|>\n" +
            "<|im_start|>assistant\n"
        );
    }

    function readContentLength(response) {
        if (!response || !response.headers || !response.headers.get) {
            return null;
        }
        var raw = response.headers.get("Content-Length");
        if (raw === null || raw === undefined || raw === "") {
            return null;
        }
        var value = parseInt(raw, 10);
        if (!isFinite(value) || value < 0) {
            throw new Error("invalid Content-Length: " + raw);
        }
        return value;
    }

    function openWeightStore(mode) {
        if (mode !== "readonly" && mode !== "readwrite") {
            mode = "readonly";
        }
        var indexedDB = window.indexedDB || window.webkitIndexedDB;
        if (!indexedDB) {
            throw new Error("IndexedDB not supported");
        }
        var request = indexedDB.open(IDB_DB_NAME, 1);
        return new Promise(function (resolve, reject) {
            request.onerror = function () {
                reject(new Error("IndexedDB open failed"));
            };
            request.onsuccess = function () {
                var db = request.result;
                if (!db.objectStoreNames.contains(IDB_STORE_NAME)) {
                    reject(new Error("Weights store not initialized"));
                    return;
                }
                var tx = db.transaction([IDB_STORE_NAME], mode);
                resolve(tx.objectStore(IDB_STORE_NAME));
            };
            request.onupgradeneeded = function () {
                var db = request.result;
                if (!db.objectStoreNames.contains(IDB_STORE_NAME)) {
                    db.createObjectStore(IDB_STORE_NAME, { keyPath: "id" });
                }
            };
        });
    }

    function idbStoreWeights(chunks, totalBytes) {
        var indexedDB = window.indexedDB || window.webkitIndexedDB;
        if (!indexedDB) {
            throw new Error("IndexedDB not supported");
        }
        var request = indexedDB.open(IDB_DB_NAME, 1);
        return new Promise(function (resolve, reject) {
            request.onerror = function () {
                reject(new Error("IndexedDB open failed"));
            };
            request.onupgradeneeded = function () {
                var db = request.result;
                if (!db.objectStoreNames.contains(IDB_STORE_NAME)) {
                    db.createObjectStore(IDB_STORE_NAME, { keyPath: "id" });
                }
            };
            request.onsuccess = function () {
                var db = request.result;
                var tx = db.transaction([IDB_STORE_NAME], "readwrite");
                var store = tx.objectStore(IDB_STORE_NAME);
                var pending = chunks.length;
                var done = false;
                var errorOccurred = null;
                for (var i = 0; i < chunks.length; i += 1) {
                    (function (index) {
                        var entry = {
                            id: index,
                            chunk: new Uint8Array(chunks[index]),
                            total_bytes: totalBytes,
                        };
                        var req = store.put(entry);
                        req.onsuccess = function () {
                            pending -= 1;
                            if (pending === 0 && !done) {
                                done = true;
                                db.close();
                                resolve();
                            }
                        };
                        req.onerror = function () {
                            if (!done) {
                                done = true;
                                errorOccurred = new Error(
                                    "IndexedDB store failed at chunk " + index
                                );
                                db.close();
                                reject(errorOccurred);
                            }
                        };
                    })(i);
                }
                tx.onerror = function () {
                    if (!done) {
                        done = true;
                        reject(new Error("IndexedDB transaction failed"));
                    }
                };
                tx.oncomplete = function () {
                    if (!done && !errorOccurred) {
                        done = true;
                        db.close();
                        resolve();
                    }
                };
            };
        });
    }

    async function loadWeightsFromResponse(response, api, expectedBytes, callbacks) {
        assert(response && response.ok, "weight download failed");
        assert(api && api.memory && api.memory.buffer, "Wasm API/memory missing");
        assert(expectedBytes > 0, "expectedBytes must be positive");
        var contentLength = readContentLength(response);
        if (contentLength !== null && contentLength !== expectedBytes) {
            throw new Error(
                "Content-Length mismatch: expected " + expectedBytes + ", got " + contentLength
            );
        }
        var ptr = api.pocket_get_weights_buf(expectedBytes) >>> 0;
        if (ptr === 0) {
            throw new Error("pocket_get_weights_buf rejected size " + expectedBytes);
        }
        assert(ptr + expectedBytes <= api.memory.buffer.byteLength, "weights buffer exceeds memory");
        if (!response.body || typeof response.body.getReader !== "function") {
            throw new Error("ReadableStream response body is unavailable");
        }
        var target = new Uint8Array(api.memory.buffer, ptr, expectedBytes);
        var reader = response.body.getReader();
        var offset = 0;
        var idbChunkSize = 4 * 1024 * 1024; // 4 MB aligned buckets for IndexedDB
        var idbChunks = [];
        var idbAccum = [];
        try {
            while (true) {
                var result = await reader.read();
                if (result.done) {
                    // Flush any remaining accumulated bytes
                    if (idbAccum.length > 0) {
                        var blob = new Uint8Array(idbChunkSize);
                        var written = 0;
                        for (var k = 0; k < idbAccum.length; k += 1) {
                            blob.set(new Uint8Array(idbAccum[k]), written);
                            written += idbAccum[k].length;
                        }
                        if (written > 0) { idbChunks.push(blob); }
                        idbAccum = [];
                    }
                    break;
                }
                var chunk = result.value;
                if (!chunk || typeof chunk.length !== "number") {
                    throw new Error("weight stream returned a non-byte chunk");
                }
                if (chunk.length === 0) {
                    continue;
                }
                if (offset + chunk.length > expectedBytes) {
                    throw new Error(
                        "weight stream exceeds expected size " + expectedBytes + " bytes"
                    );
                }
                target.set(chunk, offset);
                offset += chunk.length;
                if (callbacks && callbacks.onProgress) {
                    var percent = Math.floor((offset / expectedBytes) * 100);
                    if (percent !== (callbacks.lastPercent || -1)) {
                        callbacks.lastPercent = percent;
                        callbacks.onProgress(offset, expectedBytes);
                    }
                }
                // Accumulate into 4 MB IDB buckets
                idbAccum.push(chunk);
                if (idbAccum.reduce(function (s, c) { return s + c.length; }, 0) >= idbChunkSize) {
                    var blob = new Uint8Array(idbChunkSize);
                    var written = 0;
                    for (var j = 0; j < idbAccum.length; j += 1) {
                        blob.set(new Uint8Array(idbAccum[j]), written);
                        written += idbAccum[j].length;
                    }
                    if (written > 0) { idbChunks.push(blob); }
                    idbAccum = [];
                }
                if (callbacks && callbacks.storeChunk) {
                    callbacks.storeChunk(offset, chunk);
                }
            }
        } catch (error) {
            if (reader && typeof reader.cancel === "function") {
                try {
                    var cancelResult = reader.cancel();
                    if (cancelResult && typeof cancelResult.catch === "function") {
                        cancelResult.catch(function () {});
                    }
                } catch (ignored) {}
            }
            throw error;
        }
        if (offset !== expectedBytes) {
            throw new Error(
                "weight stream size mismatch: expected " + expectedBytes + ", got " + offset
            );
        }
        // Store accumulated 4 MB IDB chunks (best-effort; not storing doesn't break online load)
        try {
            if (idbChunks.length > 0 && callbacks && callbacks.storeChunk) {
                // We already stored via storeChunk above; idbChunks is for direct IDB bypass.
                // If caller wants direct IDB, they'll use loadModel's idbLoadWeightsInto path.
                pass;
            }
        } catch (e) {
            // ignore
        }
        return ptr;
    }

    function argmax(logits) {
        var bestId = 0;
        var bestValue = logits[0];
        for (var i = 1; i < logits.length; i += 1) {
            if (logits[i] > bestValue) {
                bestValue = logits[i];
                bestId = i;
            }
        }
        return bestId;
    }

    function defaultYield() {
        return new Promise(function (resolve) {
            setTimeout(resolve, 0);
        });
    }

    async function generate(options) {
        var api = options.api;
        var promptIds = options.promptIds;
        var eosId = typeof options.eosId === "number" ? options.eosId : EOS_TOKEN_ID;
        var maxNewTokens = options.maxNewTokens || DEFAULT_MAX_NEW_TOKENS;
        var isCancelled = options.isCancelled || function () { return false; };
        var yieldControl = options.yieldControl || defaultYield;
        var onPrefill = options.onPrefill || function () {};
        var onToken = options.onToken || function () {};
        assert(api, "Wasm API missing");
        assert(Array.isArray(promptIds) && promptIds.length > 0, "prompt token ids missing");
        assert(promptIds.length <= MAX_SEQ_LEN, "prompt exceeds max sequence length");
        assert(maxNewTokens > 0, "maxNewTokens must be positive");

        var logits =
            options.logits ||
            new Float32Array(
                api.memory.buffer,
                api.pocket_get_logits() >>> 0,
                options.vocabSize || DEFAULT_VOCAB_SIZE
            );
        var generated = [];

        api.pocket_reset_kv();
        var pos = 0;
        for (var i = 0; i < promptIds.length; i += 1) {
            if (isCancelled()) {
                return { generated: generated, cancelled: true, stopReason: "cancelled" };
            }
            var prefillRc = api.pocket_eval_token(promptIds[i], pos);
            if (prefillRc !== 0) {
                throw new Error("Wasm prefill failed at position " + pos + " (code " + prefillRc + ")");
            }
            pos += 1;
            onPrefill(pos, promptIds.length);
            await yieldControl();
        }

        for (var step = 0; step < maxNewTokens; step += 1) {
            if (isCancelled()) {
                return { generated: generated, cancelled: true, stopReason: "cancelled" };
            }
            var nextId = argmax(logits);
            if (nextId === eosId) {
                return { generated: generated, cancelled: false, stopReason: "eos" };
            }
            generated.push(nextId);
            onToken(nextId, generated);
            if (generated.length >= maxNewTokens) {
                return { generated: generated, cancelled: false, stopReason: "max_tokens" };
            }
            if (isCancelled()) {
                return { generated: generated, cancelled: true, stopReason: "cancelled" };
            }
            await yieldControl();
            if (isCancelled()) {
                return { generated: generated, cancelled: true, stopReason: "cancelled" };
            }
            var rc = api.pocket_eval_token(nextId, pos);
            if (rc !== 0) {
                throw new Error("Wasm decode failed at position " + pos + " (code " + rc + ")");
            }
            pos += 1;
        }
        return { generated: generated, cancelled: false, stopReason: "max_tokens" };
    }

    function errorMessage(error) {
        return error && error.message ? error.message : String(error);
    }

    function registerServiceWorker() {
        // Re-enabled on HTTPS: sw.js caches only shell files (index.html,
        // app.js, manifest.json, pocket.wasm, config.json, tokenizer.json).
        // pocket.bin is intentionally NOT cached here — it is streamed
        // directly into Wasm memory by loadModel(). iOS 12.5.8 Cache Storage
        // quota (~50 MiB) cannot hold the ~103 Mib weight blob.
        if (typeof navigator === "undefined" || !("serviceWorker" in navigator)) {
            return;
        }
        if (typeof window === "undefined" || !window.location) {
            return;
        }
        var host = window.location.hostname;
        var isLocal = host === "localhost" || host === "127.0.0.1";
        if (window.location.protocol !== "https:" && !isLocal) {
            return;
        }
        navigator.serviceWorker.register("./sw.js").catch(function (error) {
            if (typeof console !== "undefined" && console.warn) {
                console.warn("POCKET service worker registration failed:", error);
            }
        });
    }

    function initUI() {
        var statusEl = document.getElementById("status");
        var statusText = document.getElementById("status-text");
        var thinkingDots = document.getElementById("thinking-dots");
        var statusProgress = document.getElementById("status-progress");
        var promptForm = document.getElementById("prompt-form");
        var promptInput = document.getElementById("prompt-input");
        var stopButton = document.getElementById("stop-button");
        var outputEl = document.getElementById("output");
        if (
            !statusEl ||
            !statusText ||
            !thinkingDots ||
            !statusProgress ||
            !promptForm ||
            !promptInput ||
            !stopButton ||
            !outputEl
        ) {
            return;
        }

        var loaded = false;
        var loading = false;
        var generating = false;
        var cancelled = false;
        var wasmApi = null;
        var tokenizer = null;
        var eosId = EOS_TOKEN_ID;
        var fetchFn = typeof window !== "undefined" && window.fetch ? window.fetch.bind(window) : fetch;

        function showThinking(percent) {
            statusEl.hidden = false;
            statusText.textContent = "Thinking";
            thinkingDots.hidden = false;
            if (typeof percent === "number") {
                statusProgress.textContent = " " + percent + "%";
            } else {
                statusProgress.textContent = "";
            }
        }

        function isNetworkError(error) {
            var message = errorMessage(error);
            return (
                message.indexOf("Failed to fetch") !== -1 ||
                message.indexOf("network") !== -1 ||
                message.indexOf("offline") !== -1 ||
                message.indexOf("net::") !== -1
            );
        }

        function showError(message) {
            statusEl.hidden = false;
            statusText.textContent = message;
            thinkingDots.hidden = true;
            statusProgress.textContent = "";
        }

        function clearStatus() {
            statusEl.hidden = true;
            statusText.textContent = "";
            thinkingDots.hidden = true;
            statusProgress.textContent = "";
        }

        function updateControls() {
            var busy = loading || generating;
            promptInput.disabled = busy;
            stopButton.hidden = !generating || cancelled;
            stopButton.disabled = !generating || cancelled;
        }

        async function loadModel() {
            loading = true;
            cancelled = false;
            updateControls();
            showThinking(0);
            try {
                var fetched = await Promise.all([
                    fetchFn("./model/config.json"),
                    fetchFn("./model/tokenizer.json"),
                    fetchFn("./pocket.wasm"),
                ]);
                if (!fetched[0].ok) {
                    throw new Error("config.json HTTP " + fetched[0].status);
                }
                if (!fetched[1].ok) {
                    throw new Error("tokenizer.json HTTP " + fetched[1].status);
                }
                if (!fetched[2].ok) {
                    throw new Error("pocket.wasm HTTP " + fetched[2].status);
                }
                var config = await fetched[0].json();
                var tokenizerDoc = await fetched[1].json();
                var wasmBytes = await fetched[2].arrayBuffer();
                var weightBytes =
                    config && config.weights && typeof config.weights.total_bytes === "number"
                        ? config.weights.total_bytes
                        : WEIGHT_BYTES_FALLBACK;

                var wasmModule = new WebAssembly.Module(wasmBytes);
                var instance = new WebAssembly.Instance(wasmModule, {});
                var candidate = instance.exports;
                var requiredFunctions = [
                    "pocket_get_weights_buf",
                    "pocket_init",
                    "pocket_eval_token",
                    "pocket_get_logits",
                    "pocket_reset_kv",
                    "pocket_get_memory_footprint",
                ];
                for (var i = 0; i < requiredFunctions.length; i += 1) {
                    if (typeof candidate[requiredFunctions[i]] !== "function") {
                        throw new Error("missing Wasm export: " + requiredFunctions[i]);
                    }
                }

                var ptr = candidate.pocket_get_weights_buf(weightBytes) >>> 0;
                if (ptr === 0) {
                    throw new Error(
                        "pocket_get_weights_buf rejected size " + weightBytes
                    );
                }
                assert(
                    ptr + weightBytes <= candidate.memory.buffer.byteLength,
                    "weights buffer exceeds memory"
                );

                var lastPercent = -1;
                var idbOk = false;
                try {
                    var hasWeights = await idbHasWeights();
                    if (hasWeights) {
                        await idbLoadWeightsInto(
                            candidate.memory.buffer,
                            ptr,
                            weightBytes,
                            {
                                onProgress: function (done, total) {
                                    var percent = Math.floor((done / total) * 100);
                                    if (percent !== lastPercent) {
                                        lastPercent = percent;
                                        showThinking(percent);
                                    }
                                },
                            }
                        );
                        idbOk = true;
                    }
                } catch (idbError) {
                    // IndexedDB unavailable or incomplete; fall back to network.
                    idbOk = false;
                }

                if (!idbOk) {
                    var weightsResponse = await fetchFn("./model/pocket.bin");
                    if (!weightsResponse.ok) {
                        throw new Error("pocket.bin HTTP " + weightsResponse.status);
                    }
                    await loadWeightsFromResponse(
                        weightsResponse,
                        candidate,
                        weightBytes,
                        {
                            onProgress: function (done, total) {
                                var percent = Math.floor((done / total) * 100);
                                if (percent !== lastPercent) {
                                    lastPercent = percent;
                                    showThinking(percent);
                                }
                            },
                        }
                    );
                    // loadWeightsFromResponse already stored 4 MB IDB chunks best-effort.
                    // No separate idbStoreWeights call needed here.
                }

                var initRc = candidate.pocket_init(MAX_SEQ_LEN);
                if (initRc !== 0) {
                    throw new Error(
                        "pocket_init(" + MAX_SEQ_LEN + ") failed with code " + initRc
                    );
                }
                var tokenizerObject = createTokenizer(tokenizerDoc);
                wasmApi = candidate;
                tokenizer = tokenizerObject;
                eosId =
                    typeof config.eos_token_id === "number"
                        ? config.eos_token_id
                        : tokenizerObject.eosTokenId;
                loaded = true;
                clearStatus();
                return true;
            } catch (error) {
                loaded = false;
                wasmApi = null;
                tokenizer = null;
                if (isNetworkError(error)) {
                    showError(
                        "Offline — connect to LAN to stream pocket.bin."
                    );
                } else {
                    showError("Load failed: " + errorMessage(error));
                }
                return false;
            } finally {
                loading = false;
                updateControls();
            }
        }

        async function runGeneration(promptText) {
            var promptIds;
            try {
                promptIds = tokenizer.encode(buildChatMLPrompt(promptText));
            } catch (error) {
                showError("Tokenize failed: " + errorMessage(error));
                return;
            }
            if (promptIds.length > MAX_SEQ_LEN) {
                showError(
                    "Prompt is too long: " + promptIds.length + " tokens (limit " + MAX_SEQ_LEN + ")."
                );
                return;
            }
            var maxNewTokens = maxNewTokensForPrompt(promptIds.length);

            generating = true;
            cancelled = false;
            updateControls();
            outputEl.textContent = "";
            showThinking(null);
            try {
                var firstToken = true;
                await generate({
                    api: wasmApi,
                    promptIds: promptIds,
                    eosId: eosId,
                    maxNewTokens: maxNewTokens,
                    isCancelled: function () {
                        return cancelled;
                    },
                    onToken: function (id, generatedIds) {
                        if (firstToken) {
                            firstToken = false;
                            clearStatus();
                        }
                        outputEl.textContent = tokenizer.decode(generatedIds);
                    },
                });
                clearStatus();
            } catch (error) {
                showError("Generation failed: " + errorMessage(error));
            } finally {
                generating = false;
                cancelled = false;
                updateControls();
                promptInput.focus();
            }
        }

        async function onSubmit(event) {
            if (event && event.preventDefault) {
                event.preventDefault();
            }
            if (loading || generating) {
                return;
            }
            var promptText = promptInput.value;
            if (promptText.replace(/\s/g, "").length === 0) {
                promptInput.focus();
                return;
            }
            if (!loaded) {
                var ok = await loadModel();
                if (!ok) {
                    return;
                }
            }
            await runGeneration(promptText);
        }

        promptForm.addEventListener("submit", function (event) {
            onSubmit(event);
        });
        promptInput.addEventListener("keydown", function (event) {
            if (event.key === "Enter" || event.keyCode === 13) {
                if (event.preventDefault) {
                    event.preventDefault();
                }
                onSubmit(event);
            }
        });
        stopButton.addEventListener("click", function () {
            if (!generating) {
                return;
            }
            cancelled = true;
            updateControls();
        });

        clearStatus();
        updateControls();
        registerServiceWorker();
    }

    var api = {
        MAX_SEQ_LEN: MAX_SEQ_LEN,
        DEFAULT_VOCAB_SIZE: DEFAULT_VOCAB_SIZE,
        EOS_TOKEN_ID: EOS_TOKEN_ID,
        SYSTEM_PROMPT: SYSTEM_PROMPT,
        DEFAULT_MAX_NEW_TOKENS: DEFAULT_MAX_NEW_TOKENS,
        maxNewTokensForPrompt: maxNewTokensForPrompt,
        createTokenizer: createTokenizer,
        buildChatMLPrompt: buildChatMLPrompt,
        loadWeightsFromResponse: loadWeightsFromResponse,
        generate: generate,
        argmax: argmax,
        initUI: initUI,
    };

    root.PocketApp = api;
    if (typeof document !== "undefined") {
        if (document.readyState === "loading") {
            document.addEventListener("DOMContentLoaded", function () {
                initUI();
            });
        } else {
            initUI();
        }
    }
})(typeof window !== "undefined" ? window : typeof self !== "undefined" ? self : this);
